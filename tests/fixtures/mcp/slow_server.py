"""Tiny local stdio MCP server for testing McpConnection timeouts and crashes.

Not third-party code: it exists only so tests can exercise the real SDK
transport without network access or the setlist-mcp install.
"""

import asyncio
import os

from mcp.server.fastmcp import FastMCP

server = FastMCP("encore-test-server")


@server.tool()
async def echo(text: str) -> str:
    """Return the text unchanged."""
    return text


@server.tool()
async def slow(seconds: float) -> str:
    """Sleep, then answer; used to trigger the client-side timeout."""
    await asyncio.sleep(seconds)
    return "done"


@server.tool()
async def crash() -> str:
    """Exit the process abruptly, as a crashed server would."""
    os._exit(1)


if __name__ == "__main__":
    server.run("stdio")
