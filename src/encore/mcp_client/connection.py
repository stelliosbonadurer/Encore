"""A synchronous handle on one stdio MCP server.

The MCP Python SDK is async, but Encore's agent loop is synchronous. This class
runs the SDK's ``ClientSession`` on a dedicated background thread with its own
event loop. The loop thread submits each request there and waits with a hard
timeout. stdio has no timeout of its own, so without this a hung server would
hang Encore.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, PaginatedRequestParams, Tool

# The pinned server. ``npm ci`` in this directory reproduces the exact install
# from package-lock.json, and Encore runs its entry point with node directly.
SETLIST_PACKAGE = "setlist-mcp"
SETLIST_PINNED_VERSION = "1.2.0"
SETLIST_ENTRY = Path("node_modules") / SETLIST_PACKAGE / "dist" / "index.js"


class McpConnectionError(RuntimeError):
    """The server could not be started, or the connection is no longer usable."""


class McpCallTimeout(TimeoutError):
    """A request exceeded the client-side deadline and was cancelled."""


@dataclass(frozen=True)
class ServerInfo:
    """Identity negotiated during ``initialize``; recorded in every MCP trace event."""

    name: str
    version: str
    protocol_version: str


def setlist_server_parameters(
    api_key: str,
    server_dir: Path,
    *,
    node: str = "node",
) -> StdioServerParameters:
    """Build the launch parameters for the pinned setlist-mcp install.

    The child environment is explicit. The SDK adds only its safe default set
    (HOME, LOGNAME, PATH, SHELL, TERM, USER), and we add exactly the key and the
    fetchproxy kill switch. Encore's other secrets (OpenRouter, ListenBrainz)
    never reach this third-party process. ``SETLIST_SESSION_COOKIE`` is never set,
    and ``SETLIST_DISABLE_FETCHPROXY=1`` stops the server from lifting a
    setlist.fm session cookie from the browser. That path exists only for the
    attendance write tools, which Encore does not allow anyway.

    ``cwd`` is the pin directory, and the server's own ``.env`` lookup is
    relative to its package directory, so it never reads Encore's ``.env``.
    """
    entry = server_dir / SETLIST_ENTRY
    if not entry.is_file():
        raise McpConnectionError(
            f"{SETLIST_PACKAGE} is not installed; run `npm ci` in {server_dir.name}/."
        )
    return StdioServerParameters(
        command=node,
        args=[str(entry)],
        env={"SETLIST_API_KEY": api_key, "SETLIST_DISABLE_FETCHPROXY": "1"},
        cwd=str(server_dir),
    )


class McpConnection:
    """Own one server process and session for the lifetime of an Encore session."""

    def __init__(
        self,
        params: StdioServerParameters,
        *,
        startup_timeout_s: float = 30.0,
        call_timeout_s: float = 15.0,
        errlog: IO[str] | None = None,
    ) -> None:
        if startup_timeout_s <= 0 or call_timeout_s <= 0:
            raise ValueError("timeouts must be positive")
        self._params = params
        self._startup_timeout_s = startup_timeout_s
        self._call_timeout_s = call_timeout_s
        # The server prints a banner and diagnostics on stderr. Keep them out of
        # the user's terminal by default; the subprocess needs a real file handle.
        self._errlog = errlog
        self._owned_errlog: IO[str] | None = None
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._session: ClientSession | None = None
        self._stop: asyncio.Event | None = None
        self._ready = threading.Event()
        self._startup_error: BaseException | None = None
        self._finished = threading.Event()
        self.info: ServerInfo | None = None

    @property
    def alive(self) -> bool:
        """True while the session is initialized and its thread is still serving."""
        return (
            self._session is not None
            and self._loop is not None
            and not self._finished.is_set()
        )

    def start(self) -> ServerInfo:
        """Launch the server and run ``initialize``; raise on any failure."""
        if self._thread is not None:
            raise McpConnectionError("connection already started")
        if self._errlog is None:
            self._owned_errlog = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
            self._errlog = self._owned_errlog
        self._thread = threading.Thread(
            target=self._thread_main, name="encore-mcp", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(self._startup_timeout_s):
            self.close()
            raise McpConnectionError("server did not finish initialize in time")
        if self._startup_error is not None or self.info is None:
            error = self._startup_error
            self.close()
            name = type(error).__name__ if error is not None else "unknown"
            raise McpConnectionError(f"server failed to start ({name})") from error
        return self.info

    def _thread_main(self) -> None:
        """Run the session's event loop until ``close`` or a crash ends it."""
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._serve())
        except BaseException as exc:  # noqa: BLE001 - recorded, never re-raised
            if not self._ready.is_set():
                self._startup_error = exc
        finally:
            self._finished.set()
            # Unblock a caller still waiting in ``start``.
            self._ready.set()
            loop.close()

    async def _serve(self) -> None:
        """Open stdio, initialize, then hold the session open until stopped."""
        self._stop = asyncio.Event()
        assert self._errlog is not None
        async with stdio_client(self._params, errlog=self._errlog) as (read, write):
            async with ClientSession(read, write) as session:
                result = await session.initialize()
                self.info = ServerInfo(
                    name=result.serverInfo.name,
                    version=result.serverInfo.version,
                    protocol_version=str(result.protocolVersion),
                )
                self._session = session
                self._ready.set()
                await self._stop.wait()

    def _submit(self, coroutine: Any) -> Any:
        """Run one coroutine on the session loop with the client-side deadline."""
        if not self.alive:
            coroutine.close()
            raise McpConnectionError("MCP server is not connected")
        assert self._loop is not None
        future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        try:
            return future.result(timeout=self._call_timeout_s)
        except concurrent.futures.TimeoutError as exc:
            # Cancel the in-flight request so a late reply is discarded.
            future.cancel()
            raise McpCallTimeout(
                f"MCP request exceeded {self._call_timeout_s:g}s and was cancelled"
            ) from exc

    def list_tools(self) -> list[Tool]:
        """Return every tool the server advertises, following pagination cursors."""
        tools: list[Tool] = []
        cursor: str | None = None
        # A bound on pages protects against a server that never stops paginating.
        for _ in range(20):
            session = self._session
            if session is None:
                raise McpConnectionError("MCP server is not connected")
            page = self._submit(
                session.list_tools(params=PaginatedRequestParams(cursor=cursor))
                if cursor
                else session.list_tools()
            )
            tools.extend(page.tools)
            cursor = page.nextCursor
            if not cursor:
                break
        return tools

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> CallToolResult:
        """Call one tool. Raises McpCallTimeout, McpError, or a transport error."""
        session = self._session
        if session is None:
            raise McpConnectionError("MCP server is not connected")
        return self._submit(session.call_tool(name, dict(arguments)))

    def close(self) -> None:
        """Stop the session and the server process; repeated calls are harmless."""
        loop, stop = self._loop, self._stop
        if loop is not None and stop is not None and not self._finished.is_set():
            try:
                loop.call_soon_threadsafe(stop.set)
            except RuntimeError:
                pass  # The loop already closed after a crash.
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._session = None
        if self._owned_errlog is not None:
            self._owned_errlog.close()
            self._owned_errlog = None
