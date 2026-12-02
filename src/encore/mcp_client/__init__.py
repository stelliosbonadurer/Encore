"""Encore as an MCP client (final project, Part 3).

Encore connects to one third-party MCP server, setlist-mcp (pinned in
``mcp_servers/setlist-mcp``), discovers its tools at startup, exposes only an
explicit allowlist to the model, and turns every response into a midterm
``ToolResult``.

Modules:

- ``connection``: runs the SDK's async ``ClientSession`` on a background thread
  so Encore's synchronous loop can call it with a hard timeout.
- ``allowlist``: which server tools Encore may use, with each tool's "do not use
  this when" sentence, fixed arguments, and output projection.
- ``discovery``: converts discovered MCP tools into Encore ``ToolSpec``s.
- ``results``: maps MCP responses and failures to ``ToolResult`` categories and
  wraps successful output as untrusted data.
- ``toolset``: composes the above into executor handlers and audit trace events.
"""
