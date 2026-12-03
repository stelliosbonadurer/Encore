"""Compose the MCP connection, allowlist, and result mapping into Encore tools.

``McpToolset.start()`` runs the whole lifecycle: initialize, tools/list, then
discovery. It never raises. If the server cannot start, the session gets
*unavailable* stand-ins for the allowlisted tool names. Each stand-in returns a
fatal ToolResult, so the loop stops and tells the user the feature is
unavailable instead of building a playlist from model knowledge.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from mcp.types import CallToolResult, Tool

from encore.contracts import ToolResult, fail
from encore.mcp_client.allowlist import SETLIST_ALLOWLIST, AllowedTool
from encore.mcp_client.connection import (
    McpConnection,
    McpConnectionError,
    ServerInfo,
    setlist_server_parameters,
)
from encore.mcp_client.discovery import MCP_READ_RETRIES, discover
from encore.mcp_client.results import map_call_result, map_exception
from encore.tool_catalog import ToolSpec
from encore.tracing import TraceWriter

UNAVAILABLE_MESSAGE = (
    "The setlist.fm feature is unavailable: the MCP server did not start or has "
    "disconnected. Tell the user; do not substitute other data for setlists."
)


class Connection(Protocol):
    """The subset of ``McpConnection`` the toolset uses (fakes implement it in tests)."""

    info: ServerInfo | None

    def start(self) -> ServerInfo: ...
    def list_tools(self) -> list[Tool]: ...
    def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult: ...
    def close(self) -> None: ...


class McpToolset:
    """Executor handlers and ToolSpecs for one MCP server's allowlisted tools."""

    def __init__(
        self,
        connection: Connection,
        allowlist: tuple[AllowedTool, ...],
        *,
        trace: TraceWriter | None = None,
        transport: str = "stdio",
        crash_after: int | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        result_sink: Callable[[str, dict[str, Any], Any], None] | None = None,
    ) -> None:
        self._connection = connection
        self._allowlist = allowlist
        self._policy = {allowed.name: allowed for allowed in allowlist}
        self._trace = trace
        self._transport = transport
        # Fault injection (Part 3.5): disconnect after this many tools/call requests.
        self._crash_after = crash_after
        self._monotonic = monotonic
        # Session-only store for projected results (never a memory store).
        self._result_sink = result_sink
        self._calls = 0
        self._specs: tuple[ToolSpec, ...] = ()
        self._available = False
        self.info: ServerInfo | None = None

    @property
    def available(self) -> bool:
        return self._available

    @property
    def specs(self) -> tuple[ToolSpec, ...]:
        return self._specs

    def _identity(self) -> dict[str, Any]:
        info = self.info
        return {
            "mcp_server": info.name if info else None,
            "mcp_server_version": info.version if info else None,
            "mcp_protocol_version": info.protocol_version if info else None,
        }

    def _write(self, event: str, **fields: Any) -> None:
        if self._trace is not None:
            self._trace.write(event, **fields)  # type: ignore[arg-type]

    def start(self) -> None:
        """Initialize and discover. A failure leaves unavailable stand-ins."""
        started = self._monotonic()
        try:
            self.info = self._connection.start()
        except Exception as exc:  # noqa: BLE001 - degrade instead of crashing Encore
            self._write(
                "mcp_init",
                transport=self._transport,
                success=False,
                error=type(exc).__name__,
                latency_ms=round((self._monotonic() - started) * 1000, 3),
            )
            self._use_unavailable_standins()
            return
        self._write(
            "mcp_init",
            **self._identity(),
            transport=self._transport,
            success=True,
            latency_ms=round((self._monotonic() - started) * 1000, 3),
        )
        try:
            report = discover(self._connection.list_tools(), self._allowlist)
        except Exception as exc:  # noqa: BLE001
            self._write(
                "mcp_init",
                **self._identity(),
                transport=self._transport,
                success=False,
                error=f"tools/list failed ({type(exc).__name__})",
            )
            self._connection.close()
            self._use_unavailable_standins()
            return
        self._write(
            "mcp_list",
            **self._identity(),
            discovered_count=report.discovered_count,
            allowed=report.allowed,
            filtered_count=len(report.filtered),
            missing=report.missing,
        )
        self._specs = report.specs
        self._available = bool(report.specs)
        if not report.specs:
            self._use_unavailable_standins()

    def _use_unavailable_standins(self) -> None:
        """Expose the allowlisted names so a request fails loudly, not silently."""
        self._available = False
        self._specs = tuple(
            ToolSpec(
                name=allowed.name,
                domain="live",
                description=(
                    "setlist.fm concert setlists. UNAVAILABLE this session because "
                    "the MCP server did not start; calling it reports the outage."
                ),
                parameters={"type": "object", "properties": {}, "additionalProperties": True},
                max_retries=0,
            )
            for allowed in self._allowlist
        )

    def registry(self) -> dict[str, Callable[..., ToolResult]]:
        """Return one executor handler per exposed spec."""
        return {spec.name: self._handler(spec.name) for spec in self._specs}

    def _handler(self, name: str) -> Callable[..., ToolResult]:
        def handle(**arguments: Any) -> ToolResult:
            return self.call(name, arguments)

        handle.__name__ = name
        return handle

    def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Run one allowlisted tool call, map it, and write the ``mcp_call`` audit event."""
        started = self._monotonic()
        policy = self._policy.get(name)
        if policy is None:
            result = fail("input", f"{name} is not an allowed MCP tool.")
        elif not self._available:
            result = fail("fatal", UNAVAILABLE_MESSAGE)
        else:
            self._calls += 1
            if self._crash_after is not None and self._calls > self._crash_after:
                # Injected fault: drop the connection, then let the call fail for real.
                self._connection.close()
            sent = {**arguments, **policy.fixed_arguments}
            try:
                raw = self._connection.call_tool(name, sent)
                sink = self._result_sink
                result = map_call_result(
                    raw,
                    policy.project,
                    None if sink is None else lambda data: sink(name, arguments, data),
                    policy.render,
                )
            except BaseException as exc:  # noqa: BLE001 - every failure is a ToolResult
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                result = map_exception(exc)
            if result.error_category == "fatal":
                # After a crash or disconnect, later calls fail fast as unavailable.
                self._available = False
        self._write(
            "mcp_call",
            **self._identity(),
            tool=name,
            args=arguments,
            success=result.success,
            error_category=result.error_category,
            message=result.error,
            elapsed_ms=round((self._monotonic() - started) * 1000, 3),
        )
        return result

    def close(self) -> None:
        self._connection.close()


class _UnstartableConnection:
    """Stands in when the server cannot even be launched (no key, not installed)."""

    info: ServerInfo | None = None

    def __init__(self, reason: str) -> None:
        self._reason = reason

    def start(self) -> ServerInfo:
        raise McpConnectionError(self._reason)

    def list_tools(self) -> list[Tool]:
        raise McpConnectionError(self._reason)

    def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        raise McpConnectionError(self._reason)

    def close(self) -> None:
        return None


def build_setlist_toolset(
    api_key: str | None,
    server_dir: Path,
    *,
    trace: TraceWriter | None = None,
    crash_after: int | None = None,
    call_timeout_s: float = 15.0,
    result_sink: Callable[[str, dict[str, Any], Any], None] | None = None,
) -> McpToolset:
    """Compose the setlist.fm toolset. Call ``start()`` on the result to connect."""
    connection: Connection
    if not api_key:
        connection = _UnstartableConnection("SETLIST_API_KEY is not configured")
    else:
        try:
            params = setlist_server_parameters(api_key, server_dir)
        except McpConnectionError as exc:
            connection = _UnstartableConnection(str(exc))
        else:
            connection = McpConnection(params, call_timeout_s=call_timeout_s)
    return McpToolset(
        connection,
        SETLIST_ALLOWLIST,
        trace=trace,
        crash_after=crash_after,
        result_sink=result_sink,
    )


__all__ = [
    "MCP_READ_RETRIES",
    "McpToolset",
    "UNAVAILABLE_MESSAGE",
    "build_setlist_toolset",
]
