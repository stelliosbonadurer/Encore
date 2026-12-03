"""Validator-as-wrapper: one model call checks the final answer before the user sees it.

Code builds the facts from the tool results of the current request. One model call,
with its own prompt, reports unsupported claims (each quoted from the answer) and a
checklist. Code drops claims that are not in the answer and derives the verdict from
three rules:

- R1: no claim that something was saved or changed without a successful write.
- R2: counts and songs come from the facts, and requested lists are complete.
- R3: an answer about a draft states its dates, warnings, guesses and skipped count.

The loop owns the rest: at most two rewrites, failing open, and the final status.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from encore.approval import WRITE_TOOL_NAMES
from encore.mcp_client.results import BEGIN, END, wrap_untrusted
from encore.mcp_client.setlist_text import read_setlists
from encore.model_client import ModelClient
from encore.opening_act import FIT_TOOL, MATCH_TOOL, RANK_TOOL, SETLIST_TOOL
from encore.session_state import clean_label
from encore.structured_output import parse_forced_arguments
from encore.titles import fold_text, normalize_title

# Spec Part 4A: at most two revisions, so an answer is checked at most three times.
MAX_REVISIONS = 2
MAX_REASON_CHARS = 600
# A judge may quote the whole answer; the reason needs only enough to find it.
MAX_QUOTE_CHARS = 120
MAX_ERROR_CHARS = 200
# Results of tools without their own facts are passed as bounded JSON text.
MAX_OTHER_RESULT_CHARS = 1_500
MAX_OTHER_TOTAL_CHARS = 9_000
COVER_SUFFIX = " [cover]"
LISTENED_TOOL = "get_listened_tracks"
# These have their own facts below. A match is only an input to the draft.
_FACT_TOOLS = frozenset({RANK_TOOL, MATCH_TOOL, FIT_TOOL, SETLIST_TOOL, LISTENED_TOOL})

# The judge answers these; code combines them with the facts in ``_omissions``.
CHECKS = (
    "presents_a_playlist_or_track_plan",
    "show_dates_stated",
    "every_warning_stated",
    "every_guess_named_as_a_guess",
    "skipped_count_stated",
    "user_asked_for_a_full_song_list",
)
CHECK_TOOL = {
    "type": "function",
    "function": {
        "name": "report_check",
        "description": "Report how the draft answer compares with the facts and rules.",
        "parameters": {
            "type": "object",
            "properties": {
                "findings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        # The judge writes its reasoning before it decides.
                        "properties": {
                            "rule": {"type": "string", "enum": ["R1", "R2", "R3"]},
                            "quote": {"type": "string"},
                            "facts_show": {"type": "string"},
                            "breaks_rule": {"type": "boolean"},
                        },
                        "required": ["rule", "quote", "facts_show", "breaks_rule"],
                        "additionalProperties": False,
                    },
                },
                "checklist": {
                    "type": "object",
                    "properties": {name: {"type": "boolean"} for name in CHECKS},
                    "required": list(CHECKS),
                    "additionalProperties": False,
                },
                "can_be_fixed_by_rewording": {"type": "boolean"},
            },
            "required": ["findings", "checklist", "can_be_fixed_by_rewording"],
            "additionalProperties": False,
        },
    },
}
FORCE_CHECK = {"type": "function", "function": {"name": "report_check"}}


@dataclass(frozen=True)
class Verdict:
    """One checked judgment of one draft answer."""

    verdict: str  # "pass", "revise" or "block"
    rules: tuple[str, ...] = ()
    reason: str = ""
    # What the judge reported, with ``kept`` added by code; traced for audit.
    findings: tuple[dict[str, Any], ...] = ()
    checklist: dict[str, bool] = field(default_factory=dict)


def _unwrap_text(block: Any) -> str | None:
    """Return the text inside an untrusted-data block; None if it is not one."""
    content = block.get("content") if isinstance(block, dict) else None
    if not isinstance(content, str) or not content.startswith(BEGIN):
        return None
    return content.removeprefix(BEGIN).removesuffix(END)


def _unwrap(block: Any) -> Any:
    """Decode the JSON inside an untrusted-data block; None if it is not one."""
    text = _unwrap_text(block)
    return None if text is None else json.loads(text)


def _latest(observations: tuple[Any, ...], tool: str) -> dict[str, Any] | None:
    """Return the data of the last successful call to one tool, if there was one."""
    for item in reversed(observations):
        if item.tool_name == tool and item.result.success:
            return item.result.data if isinstance(item.result.data, dict) else None
    return None


def _pick(data: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {key: data[key] for key in keys if key in data}


def _named(titles: list[str], answer: str) -> set[str]:
    """Return the titles that appear in the answer as whole words.

    Longer titles are looked for first and taken out of the text, so "Gypsy" is not
    found inside "Willy the Wandering Gypsy and Me".
    """
    # Padding with spaces compares whole words only.
    text = f" {fold_text(answer)} "
    named: set[str] = set()
    for title in sorted(titles, key=lambda item: len(normalize_title(item)), reverse=True):
        key = normalize_title(title)
        # A title with no letters or digits cannot be looked for, so it counts as named.
        if not key:
            named.add(title)
        elif f" {key} " in text:
            named.add(title)
            text = text.replace(f" {key} ", " | ")
    return named


def _write_facts(observations: tuple[Any, ...]) -> list[dict[str, Any]]:
    writes = []
    for item in observations:
        if item.tool_name not in WRITE_TOOL_NAMES:
            continue
        data = item.result.data if isinstance(item.result.data, dict) else {}
        writes.append(
            {
                "tool": item.tool_name,
                "approved_by_user": item.approved,
                "success": item.result.success,
                "error": (item.result.error or "")[:MAX_ERROR_CHARS] or None,
                **_pick(
                    data,
                    "title",
                    "created",
                    "reused",
                    "tracks_match",
                    "added",
                    "removed",
                    "deleted",
                    "changed",
                    "rating",
                    "service",
                    "replayed",
                    "note",
                ),
            }
        )
    return writes


def _saved(writes: list[dict[str, Any]]) -> bool:
    """Say whether this request really put tracks in a playlist."""
    return any(
        write["success"]
        and not write.get("replayed")
        and (write.get("created") or write.get("added"))
        for write in writes
    )


def _ranking_facts(data: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    groups = _unwrap(data.get("ranking")) or []
    titles = [
        song.removesuffix(COVER_SUFFIX) for group in groups for song in group["songs"]
    ]
    facts = _pick(
        data, "shows_requested", "shows_counted", "first_show", "last_show", "warnings"
    )
    return {**facts, "distinct_songs": len(titles), "songs_by_show_count": groups}, titles


def _listening_facts(
    data: dict[str, Any], ranked: list[str], answer: str
) -> dict[str, Any]:
    """Describe the window and, for one artist, which ranked songs were not played."""
    facts = _pick(
        data, "window_days", "coverage_complete", "artist_filter", "tracks_truncated"
    )
    rows = data.get("tracks") or []
    keys = {normalize_title(title) for title in ranked}
    facts["played_in_window"] = [
        f"{clean_label(row.get('track'))} by {clean_label(row.get('artist'))}"
        for row in rows
        if not keys or row.get("normalized_title") in keys
    ]
    # Without an artist filter, another artist's song with the same title would count.
    if ranked and data.get("artist_filter"):
        played = {row.get("normalized_title") for row in rows}
        not_played = [title for title in ranked if normalize_title(title) not in played]
        named = _named(ranked, answer)
        missing = [title for title in not_played if title not in named]
        facts["played_songs_named_in_answer"] = [
            title for title in ranked if title in named and title not in not_played
        ]
        facts["ranked_songs_not_played"] = {
            "count": len(not_played),
            "titles": not_played,
            "not_named_in_answer_count": len(missing),
            "not_named_in_answer": missing,
        }
    return facts


def _draft_facts(data: dict[str, Any], answer: str) -> dict[str, Any]:
    songs = _unwrap(data.get("songs")) or {}
    guessed = songs.get("guessed_tracks") or []
    # A guess reads "setlist title -> recording title". Either one names it.
    unnamed = [guess for guess in guessed if not _named(guess.split(" -> "), answer)]
    skipped = {
        name: {"count": len(songs.get(name) or []), "titles": songs.get(name) or []}
        for name in ("skipped_unmatched", "skipped_no_length", "skipped_played_recently")
    }
    return {
        **_pick(
            data,
            "suggested_title",
            "track_count",
            "total_length",
            "target_minutes",
            "first_show",
            "last_show",
            "shows_counted",
            "warnings",
        ),
        "tracks": songs.get("tracks") or [],
        "guessed_tracks": guessed,
        "guessed_tracks_not_named_in_answer": unnamed,
        **skipped,
    }


def _setlist_facts(
    observations: tuple[Any, ...], *, include_songs: bool
) -> list[dict[str, Any]]:
    """List fetched setlist pages; songs only when no ranking lists them already."""
    pages = []
    for item in observations:
        if item.tool_name != SETLIST_TOOL or not item.result.success:
            continue
        text = _unwrap_text(item.result.data)
        page = {} if text is None else read_setlists(text)
        shows = page.get("setlists") or []
        with_songs = [show for show in shows if show.get("songs")]
        facts = {
            **_pick(page, "page", "total"),
            "entries_fetched": len(shows),
            "entries_with_songs": len(with_songs),
        }
        if include_songs:
            facts["shows"] = [
                {"date": show.get("date"), "songs": [song.get("name") for song in show["songs"]]}
                for show in with_songs
            ]
        pages.append(facts)
    return pages


def _other_results(observations: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Pass every other successful result on as bounded text, newest first."""
    others: list[dict[str, Any]] = []
    remaining = MAX_OTHER_TOTAL_CHARS
    for item in reversed(observations):
        if not item.result.success or item.tool_name in _FACT_TOOLS | WRITE_TOOL_NAMES:
            continue
        text = json.dumps(item.result.data, ensure_ascii=False, separators=(",", ":"))
        limit = min(MAX_OTHER_RESULT_CHARS, remaining)
        others.append(
            {"tool": item.tool_name, "data": text[:limit], "truncated": len(text) > limit}
        )
        remaining -= min(len(text), limit)
    return others


def build_facts(observations: tuple[Any, ...], answer: str) -> dict[str, Any]:
    """Collect what this request's tool results show, next to what the answer names."""
    writes = _write_facts(observations)
    facts: dict[str, Any] = {
        "successful_tools": [o.tool_name for o in observations if o.result.success],
        "failed_tools": [
            {
                "tool": o.tool_name,
                "category": o.result.error_category,
                "error": (o.result.error or "")[:MAX_ERROR_CHARS],
            }
            for o in observations
            if not o.result.success
        ],
        "account_writes": writes,
        "playlist_saved_in_this_request": _saved(writes),
    }
    ranked: list[str] = []
    ranking = _latest(observations, RANK_TOOL)
    if ranking is not None:
        facts["ranking"], ranked = _ranking_facts(ranking)
    pages = _setlist_facts(observations, include_songs=ranking is None)
    if pages:
        facts["setlist_pages"] = pages
    draft = _latest(observations, FIT_TOOL)
    if draft is not None:
        facts["draft"] = _draft_facts(draft, answer)
    listened = _latest(observations, LISTENED_TOOL)
    if listened is not None:
        # Kept with a draft too: a list request may get one it did not ask for (F20).
        facts["listening"] = _listening_facts(listened, ranked, answer)
    others = _other_results(observations)
    if others:
        facts["other_results"] = others
    return facts


def facts_block(facts: dict[str, Any], answer: str) -> str:
    """Wrap the facts and the draft answer together as untrusted data."""
    return wrap_untrusted({"draft_answer": answer, "facts": facts})["content"]


def withheld_answer(reason: str, facts: dict[str, Any]) -> str:
    """Write the code-owned text shown instead of a blocked answer."""
    saved = (
        "A playlist was saved in this request."
        if facts["playlist_saved_in_this_request"]
        else "No playlist save was confirmed in this request."
    )
    return f"Encore withheld its draft answer because it failed a final check: {reason} {saved}"


def _omissions(
    checklist: dict[str, bool], facts: dict[str, Any], answer: str
) -> list[tuple[str, str]]:
    """Return (rule, problem) for required information the answer leaves out.

    Where code can tell, it does: a guess or a song that is not in the answer, or a
    missing skipped count, is an omission whatever the judge says.
    """
    found: list[tuple[str, str]] = []
    unplayed = facts.get("listening", {}).get("ranked_songs_not_played")
    # Only code judges completeness, and only when it knows the songs. Without them, an
    # honest "could not be determined" has nothing to list.
    if checklist["user_asked_for_a_full_song_list"] and unplayed:
        unnamed = unplayed["not_named_in_answer_count"]
        if unnamed:
            found.append(
                ("R2", f"it leaves out {unnamed} of the {unplayed['count']} songs asked for.")
            )
    draft = facts.get("draft")
    # A list of songs the user asked for is not a plan, whatever the judge ticked (F21).
    if (
        checklist["user_asked_for_a_full_song_list"]
        or not checklist["presents_a_playlist_or_track_plan"]
    ):
        return found
    if draft is None:
        # A setlist playlist comes from the fit tool. One saved without it was approved
        # by the user, track by track.
        if "setlist_pages" in facts and not facts["playlist_saved_in_this_request"]:
            found.append(
                (
                    "R2",
                    "it presents a playlist or track plan, but no draft was made in this "
                    "request.",
                )
            )
        return found
    if not checklist["show_dates_stated"]:
        found.append(
            (
                "R3",
                f"it does not give the show dates, {draft.get('first_show')} to "
                f"{draft.get('last_show')}.",
            )
        )
    if draft.get("warnings") and not checklist["every_warning_stated"]:
        found.append(("R3", "it does not state every draft warning."))
    if draft["guessed_tracks"] and (
        draft["guessed_tracks_not_named_in_answer"]
        or not checklist["every_guess_named_as_a_guess"]
    ):
        found.append(("R3", "it does not name each guessed track as a guess."))
    skipped = draft["skipped_unmatched"]["count"]
    if skipped and (
        not checklist["skipped_count_stated"] or f" {skipped} " not in f" {fold_text(answer)} "
    ):
        found.append(("R3", f"it does not say that {skipped} unmatched songs were skipped."))
    return found


def derive_verdict(payload: dict[str, Any], facts: dict[str, Any], answer: str) -> Verdict:
    """Turn the judge's report into a verdict. Only claims in the answer count."""
    text = f" {fold_text(answer)} "
    findings = []
    for item in payload["findings"]:
        quote = fold_text(item["quote"])
        kept = item["breaks_rule"] and bool(quote) and f" {quote} " in text
        findings.append({**item, "kept": kept})
    problems = [
        (
            item["rule"],
            f"\"{item['quote'][:MAX_QUOTE_CHARS]}\" is not supported: {item['facts_show']}",
        )
        for item in findings
        if item["kept"]
    ]
    omissions = _omissions(payload["checklist"], facts, answer)
    if not problems and not omissions:
        verdict = "pass"
    elif problems and not payload["can_be_fixed_by_rewording"]:
        verdict = "block"
    else:
        verdict = "revise"
    # Omissions are short and written by code, so the length limit cuts them last.
    everything = [*omissions, *problems]
    reason = " ".join(" ".join(text for _, text in everything).split())
    return Verdict(
        verdict,
        tuple(dict.fromkeys(rule for rule, _ in everything)),
        reason[:MAX_REASON_CHARS],
        tuple(findings),
        payload["checklist"],
    )


class Validator:
    """Judge one draft answer with one model call. Any exception means no verdict."""

    def __init__(self, prompt: str) -> None:
        self._prompt = prompt.strip()

    def check(
        self, client: ModelClient, request: str, answer: str, facts: dict[str, Any]
    ) -> Verdict:
        response = client.chat(
            [
                {"role": "system", "content": self._prompt},
                {
                    "role": "user",
                    "content": (
                        f"<USER_REQUEST>\n{request}\n</USER_REQUEST>\n"
                        + facts_block(facts, answer)
                    ),
                },
            ],
            tier="expensive",
            tools=[CHECK_TOOL],
            tool_choice=FORCE_CHECK,
            max_tokens=1_200,
        )
        payload = parse_forced_arguments(response.message, CHECK_TOOL)
        return derive_verdict(payload, facts, answer)
