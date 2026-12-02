"""Convert tools discovered at runtime into Encore ToolSpecs.

There is no hard-coded copy of the server's schemas. Each allowed tool's input
schema is taken from ``tools/list`` and adjusted in three ways. The draft
``$schema`` marker is dropped, which some providers reject. Arguments Encore
fixes are removed, so the model cannot override them. The object is closed with
``additionalProperties: false``, as every Encore tool schema is. That last step
only tightens the server's schema; it never loosens it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import jsonschema
from mcp.types import Tool

from encore.mcp_client.allowlist import AllowedTool
from encore.tool_catalog import ToolSpec

# Part 3.3: retry an MCP read once with backoff.
MCP_READ_RETRIES = 1


class DiscoveryError(ValueError):
    """A discovered tool's schema cannot be used safely."""


@dataclass(frozen=True)
class DiscoveryReport:
    """The usable specs plus the evidence for the ``mcp_list`` trace event."""

    specs: tuple[ToolSpec, ...]
    discovered_count: int
    allowed: tuple[str, ...]
    filtered: tuple[str, ...]
    missing: tuple[str, ...]


def model_schema(tool: Tool, allowed: AllowedTool) -> dict[str, Any]:
    """Derive the model-visible parameter schema from the server's inputSchema."""
    schema = copy.deepcopy(dict(tool.inputSchema or {}))
    if schema.get("type") != "object":
        raise DiscoveryError(f"{tool.name} input schema is not an object")
    schema.pop("$schema", None)
    properties = dict(schema.get("properties") or {})
    for name in allowed.fixed_arguments:
        properties.pop(name, None)
    schema["properties"] = properties
    required = [name for name in schema.get("required", []) if name in properties]
    schema["required"] = required
    schema["additionalProperties"] = False
    try:
        jsonschema.Draft202012Validator.check_schema(schema)
    except jsonschema.SchemaError as exc:
        raise DiscoveryError(f"{tool.name} has an invalid input schema") from exc
    return schema


def to_tool_spec(tool: Tool, allowed: AllowedTool) -> ToolSpec:
    """Build one ``live``-domain ToolSpec from a discovered tool and its policy."""
    description = " ".join(
        part.strip() for part in (tool.description or "", allowed.do_not_use) if part
    )
    return ToolSpec(
        name=tool.name,
        domain="live",
        description=description,
        parameters=model_schema(tool, allowed),
        requires_approval=False,
        max_retries=MCP_READ_RETRIES,
    )


def discover(
    tools: list[Tool], allowlist: tuple[AllowedTool, ...]
) -> DiscoveryReport:
    """Keep only allowlisted tools, in allowlist order; record what was dropped."""
    by_name = {tool.name: tool for tool in tools}
    specs = []
    for allowed in allowlist:
        tool = by_name.get(allowed.name)
        if tool is not None:
            specs.append(to_tool_spec(tool, allowed))
    allowed_names = {allowed.name for allowed in allowlist}
    return DiscoveryReport(
        specs=tuple(specs),
        discovered_count=len(tools),
        allowed=tuple(spec.name for spec in specs),
        filtered=tuple(sorted(name for name in by_name if name not in allowed_names)),
        missing=tuple(a.name for a in allowlist if a.name not in by_name),
    )
