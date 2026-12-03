"""Capability scoping for the setlist.fm MCP server.

setlist-mcp 1.2.0 advertises 20 tools. Encore allows exactly two read tools.
Everything else, including the two attendance write tools that can touch the
user's setlist.fm account, is filtered out before the model sees the catalog.

The *input* schema of each allowed tool still comes from the server at runtime
(see ``discovery.py``). This module only adds Encore-side policy: a "do not use
this when…" sentence, arguments Encore fixes and hides from the model, and an
output projection that trims setlist.fm's verbose payload to what the next
decision needs. One page of 20 setlists is about 44 KB raw.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from encore.mcp_client.setlist_text import render_setlists

# Bound untrusted free text (setlist notes) carried into the prompt.
MAX_NOTE_CHARS = 200
MAX_ARTIST_MATCHES = 5

Projection = Callable[[Any], Any]
Renderer = Callable[[Any], str]


@dataclass(frozen=True)
class AllowedTool:
    """Encore's policy for one server tool it is permitted to call."""

    name: str
    # Appended to the server's own description in the model-visible spec.
    do_not_use: str
    # Arguments Encore always sends. They are removed from the model's schema,
    # so the model cannot change them.
    fixed_arguments: Mapping[str, Any] = field(default_factory=dict)
    # Turns the server's parsed JSON into a compact, decision-ready shape.
    project: Projection = lambda data: data
    # Writes the projected data as short text for the model; None sends it as JSON.
    render: Renderer | None = None


def _text(value: Any, limit: int = 120) -> str | None:
    """Return a bounded string, or None for missing/empty values."""
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    return value if len(value) <= limit else value[:limit] + "…"


def project_artist_search(data: Any) -> dict[str, Any]:
    """Keep each candidate's name, MBID, disambiguation, and setlist.fm URL."""
    artists = data.get("artist", []) if isinstance(data, dict) else []
    matches = []
    for artist in artists[:MAX_ARTIST_MATCHES]:
        if not isinstance(artist, dict):
            continue
        matches.append(
            {
                "name": _text(artist.get("name")),
                "mbid": artist.get("mbid"),
                "disambiguation": _text(artist.get("disambiguation")),
                "url": artist.get("url"),
            }
        )
    total = data.get("total") if isinstance(data, dict) else None
    return {"total": total, "artists": matches}


def _project_song(song: Any) -> dict[str, Any] | None:
    """Keep the title plus the flags that change whether a song counts.

    ``tape`` marks recorded music played over the PA, not a performance. ``cover``
    names the original artist, which matters when matching to MusicBrainz.
    Segue markers and other per-song notes are dropped.
    """
    if not isinstance(song, dict):
        return None
    name = _text(song.get("name"))
    if name is None:
        return None
    projected: dict[str, Any] = {"name": name}
    cover = song.get("cover")
    if isinstance(cover, dict) and _text(cover.get("name")):
        projected["cover_of"] = _text(cover.get("name"))
    if song.get("tape") is True:
        projected["tape"] = True
    return projected


def project_artist_setlists(data: Any) -> dict[str, Any]:
    """Flatten each setlist to date, place, tour, URL, and its ordered songs."""
    if not isinstance(data, dict):
        return {"setlists": []}
    setlists = []
    for item in data.get("setlist", []) or []:
        if not isinstance(item, dict):
            continue
        venue = item.get("venue") if isinstance(item.get("venue"), dict) else {}
        city = venue.get("city") if isinstance(venue.get("city"), dict) else {}
        country = city.get("country") if isinstance(city.get("country"), dict) else {}
        tour = item.get("tour") if isinstance(item.get("tour"), dict) else {}
        songs: list[dict[str, Any]] = []
        sets = item.get("sets") if isinstance(item.get("sets"), dict) else {}
        for set_ in sets.get("set", []) or []:
            if not isinstance(set_, dict):
                continue
            for song in set_.get("song", []) or []:
                projected = _project_song(song)
                if projected is not None:
                    songs.append(projected)
        entry: dict[str, Any] = {
            "id": item.get("id"),
            "date": item.get("eventDate"),
            "venue": _text(venue.get("name")),
            "city": _text(city.get("name")),
            "country": country.get("code"),
            "tour": _text(tour.get("name")),
            "url": item.get("url"),
            "song_count": len(songs),
            "songs": songs,
        }
        # Setlist notes are free text written by setlist.fm users. They stay in
        # (bounded) because they are part of the record, but the whole result is
        # wrapped as untrusted data before the model sees it.
        note = _text(item.get("info"), MAX_NOTE_CHARS)
        if note:
            entry["note"] = note
        setlists.append(entry)
    return {
        "page": data.get("page"),
        "items_per_page": data.get("itemsPerPage"),
        "total": data.get("total"),
        "setlists": setlists,
    }


SETLIST_ALLOWLIST: tuple[AllowedTool, ...] = (
    AllowedTool(
        name="setlist_search_artists",
        do_not_use=(
            "Do not use this to find songs or recordings (use search_recordings), "
            "and skip it when you already have the artist's MusicBrainz ID."
        ),
        fixed_arguments={"view": "compact", "sort": "relevance"},
        project=project_artist_search,
    ),
    AllowedTool(
        name="setlist_get_artist_setlists",
        do_not_use=(
            "Do not use this for the user's own listening history or for album "
            "tracklists; it returns only concert setlists, and every song it lists "
            "still needs MusicBrainz matching and verify_recordings before any "
            "playlist write."
        ),
        fixed_arguments={"view": "compact"},
        project=project_artist_setlists,
        render=render_setlists,
    ),
)
