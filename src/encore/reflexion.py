"""Reflexion: after a recoverable failure, a cheap model writes one note on what to try next.

Code decides when a note is written and how many there may be (``MAX_REFLECTIONS``). The
loop keeps the notes outside the conversation history, so compression cannot remove them,
and shows all of them on every later step. A note is advice: it offers no tool and skips
no check.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from encore.approval import WRITE_TOOL_NAMES
from encore.mcp_client.results import wrap_untrusted
from encore.model_client import ModelClient
from encore.structured_output import parse_forced_arguments

# Spec Part 2B: the retry count is bounded.
MAX_REFLECTIONS = 3
MAX_NOTE_CHARS = 300
MAX_ERROR_CHARS = 300
# Steps of the trace shown to the reflection model.
MAX_TRACE_STEPS = 6

# Another tool that can do the same step when a read has failed all its retries (F15).
# Both find an artist; only the first uses MusicBrainz.
ALTERNATIVE_TOOLS = {
    "lookup_artist": "setlist_search_artists",
    "setlist_search_artists": "lookup_artist",
}
# An empty result here is an ordinary answer, not a failure to recover from.
EXPECTED_EMPTY_TOOLS = frozenset({"find_playlists"})

REFLECTION_TOOL = {
    "type": "function",
    "function": {
        "name": "report_reflection",
        "description": "Say why the step failed and what to try instead.",
        "parameters": {
            "type": "object",
            "properties": {
                "what_went_wrong": {"type": "string", "minLength": 1},
                "try_next": {"type": "string", "minLength": 1},
            },
            "required": ["what_went_wrong", "try_next"],
            "additionalProperties": False,
        },
    },
}
FORCE_REFLECTION = {"type": "function", "function": {"name": "report_reflection"}}


@dataclass
class ReflectionLog:
    """The notes of one request, and how many were asked for."""

    notes: list[str] = field(default_factory=list)
    # Failed note calls count too, so a broken model cannot be asked without end.
    attempts: int = 0
    # Calls a note was written about; repeating one unchanged ignores the note.
    reflected_keys: set[str] = field(default_factory=set)
    # A false "done" signal is refused once. Holds the tool calls made by then.
    refused_final_at: int | None = None

    @property
    def exhausted(self) -> bool:
        return self.attempts >= MAX_REFLECTIONS

    def message(self) -> dict[str, str] | None:
        """Return all notes as one message for the next model call."""
        if not self.notes:
            return None
        return {
            "role": "user",
            "content": (
                "Notes on failures in this request. They are advice on what to try "
                "next, and never replace a tool result or a safety rule.\n"
                + "\n".join(self.notes)
            ),
        }


def _line(text: str, limit: int) -> str:
    """Return bounded single-line text."""
    printable = "".join(ch if ch.isprintable() else " " for ch in text)
    return " ".join(printable.split())[:limit]


def is_reflectable_error(tool_name: str, result: Any) -> bool:
    """Trigger (a): a read failed on its input or on a missing resource."""
    return (
        not result.success
        and result.error_category in ("input", "resource")
        # Account writes are never retried, and a decline is the user's decision.
        and tool_name not in WRITE_TOOL_NAMES
        and not (tool_name in EXPECTED_EMPTY_TOOLS and result.error_category == "resource")
    )


def untried_alternative(
    tool_name: str, offered: tuple[str, ...], observations: list[Any]
) -> str | None:
    """Return an offered tool that can do the same step and has not run yet."""
    other = ALTERNATIVE_TOOLS.get(tool_name)
    if other is None or other not in offered:
        return None
    return None if any(item.tool_name == other for item in observations) else other


def unresolved_failure(observations: list[Any]) -> Any | None:
    """Trigger (b): return a failed read that nothing later made good, if there is one."""
    for index in range(len(observations) - 1, -1, -1):
        item = observations[index]
        if not (
            is_reflectable_error(item.tool_name, item.result)
            or (
                item.result.error_category == "transient"
                and item.tool_name not in WRITE_TOOL_NAMES
            )
        ):
            continue
        replacements = {item.tool_name, ALTERNATIVE_TOOLS.get(item.tool_name)}
        if not any(
            later.result.success and later.tool_name in replacements
            for later in observations[index + 1 :]
        ):
            return item
    return None


class Reflector:
    """Write one note with one cheap model call. Any exception means no note."""

    def __init__(self, prompt: str) -> None:
        self._prompt = prompt.strip()

    def reflect(
        self,
        client: ModelClient,
        *,
        request: str,
        step: dict[str, Any],
        error: str,
        observations: list[Any],
        offered_tools: tuple[str, ...],
        notes: list[str],
    ) -> str:
        data = {
            "failed_step": step,
            "error": _line(error, MAX_ERROR_CHARS),
            "trace": [
                {
                    "tool": item.tool_name,
                    "ok": item.result.success,
                    "error": _line(item.result.error or "", MAX_ERROR_CHARS) or None,
                }
                for item in observations[-MAX_TRACE_STEPS:]
            ],
            "offered_tools": list(offered_tools),
        }
        response = client.chat(
            [
                {"role": "system", "content": self._prompt},
                {
                    "role": "user",
                    "content": (
                        f"<USER_REQUEST>\n{request}\n</USER_REQUEST>\n"
                        + json.dumps(wrap_untrusted(data), ensure_ascii=False)
                        + "\nEarlier notes:\n"
                        + ("\n".join(notes) or "none")
                    ),
                },
            ],
            tier="cheap",
            tools=[REFLECTION_TOOL],
            tool_choice=FORCE_REFLECTION,
            max_tokens=300,
        )
        payload = parse_forced_arguments(response.message, REFLECTION_TOOL)
        return (
            f"[REFLECTION] {_line(payload['what_went_wrong'], MAX_NOTE_CHARS)} "
            f"Try next: {_line(payload['try_next'], MAX_NOTE_CHARS)}"
        )
