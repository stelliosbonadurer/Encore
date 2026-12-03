"""Show a page of setlists to the model as short text, and read it back.

The JSON page costs about 4,400 tokens, mostly keys, URLs and escaping. The session
store keeps the full page for counting and matching, so the model only needs one line
per show:

    2026-11-14 | First Avenue, Minneapolis | Cabin Pressure; L.A. Woman [The Doors]

setlist.fm text is written by its users. The characters that give a line its structure
are replaced in that text, so a title or note cannot fake a show, a song or a cover.
"""

from __future__ import annotations

import re
from typing import Any

NO_SONGS = "(no songs listed)"
_STRUCTURE = str.maketrans({"|": "/", ";": ",", "[": "(", "]": ")"})
_HEADER = re.compile(r"page (\d+) \| total shows (\d+) \|")


def _clean(value: Any) -> str:
    """Return one line of text without the characters used as separators."""
    # ``split`` also removes line breaks, including the Unicode ones.
    return " ".join(str(value or "").translate(_STRUCTURE).split())


def _song(song: dict[str, Any]) -> str:
    marks = [_clean(song["cover_of"])] if song.get("cover_of") else []
    if song.get("tape"):
        marks.append("tape")
    return _clean(song["name"]) + (f" [{', '.join(marks)}]" if marks else "")


def render_setlists(page: dict[str, Any]) -> str:
    """Write a projected setlist page as a header and one line per show."""
    shows = page.get("setlists") or []
    lines = [
        f"page {_clean(page.get('page'))} | total shows {_clean(page.get('total'))} | "
        "each line: date | place | songs in order [cover artist]"
    ]
    for show in shows:
        place = ", ".join(_clean(show[key]) for key in ("venue", "city") if show.get(key))
        songs = "; ".join(_song(song) for song in show.get("songs") or [])
        parts = [_clean(show.get("date")) or "no date", place, songs or NO_SONGS]
        # Notes and tour names are optional, so they are labelled.
        parts += [f"{key}: {_clean(show[key])}" for key in ("tour", "note") if show.get(key)]
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def read_setlists(text: str) -> dict[str, Any]:
    """Read ``render_setlists`` text back: page, total, and each show's date and titles."""
    header, *lines = text.strip().split("\n")
    found = _HEADER.match(header)
    page: dict[str, Any] = (
        {"page": int(found[1]), "total": int(found[2])} if found else {}
    )
    page["setlists"] = []
    for line in lines:
        date, _, songs = line.split(" | ")[:3]
        titles = [] if songs == NO_SONGS else songs.split("; ")
        page["setlists"].append(
            {"date": date, "songs": [{"name": title.split(" [")[0]} for title in titles]}
        )
    return page
