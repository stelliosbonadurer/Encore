"""Opening Act: a warm-up playlist from the songs an artist is playing live.

The model decides when to call each tool. The work inside a tool is ordinary
Python: counting songs over setlists, matching titles to MusicBrainz recordings,
dropping recently played songs, and fitting a target length.

Data passes between tools through ``OpeningActStore``, so the model never copies
a list of titles. The store lives in memory for one session. Nothing in it is
written to a memory store, because setlist data is untrusted.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from encore.api_client import MB_API, SLOW_READ_TIMEOUT_S, ApiClient
from encore.contracts import ToolResult, classify_status, fail, ok
from encore.mcp_client.results import wrap_untrusted
from encore.session_state import clean_label
from encore.titles import normalize_title
from encore.tool_catalog import ToolSpec
from encore.tracing import TraceWriter

DEFAULT_SHOWS = 10
MAX_SHOWS = 20
DEFAULT_TARGET_MINUTES = 45
MAX_TARGET_MINUTES = 120
TOLERANCE_MINUTES = 3
DEFAULT_EXCLUDE_DAYS = 14
MAX_EXCLUDE_DAYS = 30
DAY_S = 86_400
# MusicBrainz browse pages hold at most 100 recordings.
CATALOGUE_PAGE_SIZE = 100
MAX_CATALOGUE_PAGES = 10
# verify_recordings accepts at most 25 MBIDs, so a draft never exceeds that.
MAX_DRAFT_TRACKS = 25
# Close-title matching: measured 2026-12-02 on one artist, true variants scored
# 0.846 or more ("Wind Bitten" / "Wind Bitten (VII)") and the best wrong one 0.700.
FUZZY_THRESHOLD = 0.80
SETLIST_TOOL = "setlist_get_artist_setlists"
RANK_TOOL = "rank_setlist_songs"
MATCH_TOOL = "match_setlist_songs"
FIT_TOOL = "fit_warmup_playlist"
SOURCE_LABEL = "setlist.fm (via setlist-mcp) and MusicBrainz"


@dataclass(frozen=True)
class RankedSong:
    """One song and the number of counted shows it was played at."""

    key: str
    title: str
    shows: int
    last_played: str
    is_cover: bool


@dataclass(frozen=True)
class Ranking:
    """Songs in weight order, plus the exact shows they were counted over."""

    songs: tuple[RankedSong, ...]
    shows_requested: int
    show_dates: tuple[str, ...]  # newest first


@dataclass(frozen=True)
class MatchedSong:
    """A ranked song and the one recording chosen for it."""

    song: RankedSong
    recording_mbid: str
    recording_title: str
    disambiguation: str
    is_live: bool
    length_s: int  # 0 means MusicBrainz has no length
    # True when the titles are only similar. Guesses are always listed for the user.
    is_guess: bool = False


@dataclass(frozen=True)
class MatchReport:
    artist_name: str
    matched: tuple[MatchedSong, ...]
    unmatched: tuple[RankedSong, ...]
    recordings_read: int
    catalogue_total: int


@dataclass
class OpeningActStore:
    """In-process, session-only evidence shared by the Opening Act tools."""

    # artist MBID -> page number -> projected setlists from that page
    setlist_pages: dict[str, dict[int, list[dict[str, Any]]]] = field(default_factory=dict)
    rankings: dict[str, Ranking] = field(default_factory=dict)
    # (artist MBID, offset) -> MusicBrainz response body, kept across retries
    catalogue_pages: dict[tuple[str, int], dict[str, Any]] = field(default_factory=dict)
    matches: dict[str, MatchReport] = field(default_factory=dict)
    # Saved get_listened_tracks results, newest last, with untruncated rows.
    histories: list[dict[str, Any]] = field(default_factory=list)

    def save_mcp_result(self, tool: str, arguments: dict[str, Any], projected: Any) -> None:
        """Keep one page of setlists. Any other MCP result is ignored."""
        if tool != SETLIST_TOOL or not isinstance(projected, dict):
            return
        artist = str(arguments.get("mbid") or "").casefold()
        if not artist:
            return
        page = projected.get("page")
        if not isinstance(page, int):
            page = arguments.get("p", 1)
        self.setlist_pages.setdefault(artist, {})[page] = list(
            projected.get("setlists") or []
        )
        # Anything computed from older setlists is now out of date.
        self.rankings.pop(artist, None)
        self.matches.pop(artist, None)

    def save_history(self, history: dict[str, Any]) -> None:
        """Keep one listening window with all of its rows."""
        self.histories.append(history)

    def snapshot(self) -> dict[str, Any]:
        """Return the fetched data as JSON; rankings are recomputed from it."""
        return {
            "setlist_pages": {
                artist: {str(number): page for number, page in pages.items()}
                for artist, pages in self.setlist_pages.items()
            },
            "rankings": {
                artist: ranking.shows_requested for artist, ranking in self.rankings.items()
            },
            "histories": self.histories,
        }

    def restore(self, snapshot: dict[str, Any]) -> None:
        """Load a snapshot. Matches are dropped, because only a later stage uses them."""
        self.setlist_pages = {
            artist: {int(number): page for number, page in pages.items()}
            for artist, pages in snapshot["setlist_pages"].items()
        }
        self.rankings = {
            artist: rank_songs(self.recent_setlists(artist), shows)
            for artist, shows in snapshot["rankings"].items()
        }
        self.catalogue_pages = {}
        self.matches = {}
        self.histories = list(snapshot["histories"])

    def recent_setlists(self, artist: str) -> list[dict[str, Any]]:
        """Return setlists with songs, newest first, from consecutive pages.

        Page 2 without page 1 would skip the newest shows, so counting stops at
        the first missing page.
        """
        pages = self.setlist_pages.get(artist, {})
        found: list[dict[str, Any]] = []
        number = 1
        while number in pages:
            found.extend(pages[number])
            number += 1
        with_songs = [
            item
            for item in found
            if isinstance(item.get("date"), str) and _performed_songs(item)
        ]
        return sorted(with_songs, key=lambda item: item["date"], reverse=True)


def _performed_songs(setlist: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the songs the artist played; tape songs came over the PA."""
    return [song for song in setlist.get("songs") or [] if not song.get("tape")]


def rank_songs(setlists: list[dict[str, Any]], shows: int) -> Ranking:
    """Count each song once per show over the ``shows`` most recent setlists.

    ``setlists`` must be newest first. Songs are ordered by number of shows, then
    by most recent play, then by title.
    """
    window = setlists[:shows]
    counts: dict[str, int] = {}
    newest: dict[str, tuple[str, str]] = {}  # key -> (title, date), newest first
    covers: set[str] = set()
    for setlist in window:
        seen: set[str] = set()
        for song in _performed_songs(setlist):
            title = clean_label(song.get("name"))
            key = normalize_title(title) or title.casefold()
            if not key:
                continue
            newest.setdefault(key, (title, setlist["date"]))
            if song.get("cover_of"):
                covers.add(key)
            # A reprise in the same show does not count twice.
            if key not in seen:
                seen.add(key)
                counts[key] = counts.get(key, 0) + 1
    songs = [
        RankedSong(key, newest[key][0], count, newest[key][1], key in covers)
        for key, count in counts.items()
    ]
    # Python's sort is stable, so sort by the least important rule first.
    songs.sort(key=lambda song: song.title.casefold())
    songs.sort(key=lambda song: song.last_played, reverse=True)
    songs.sort(key=lambda song: song.shows, reverse=True)
    return Ranking(tuple(songs), shows, tuple(item["date"] for item in window))


def _is_live(title: str, disambiguation: str, key: str) -> bool:
    """Detect a live take, but not a song whose own title contains "live"."""
    if re.search(r"\blive\b", disambiguation, re.IGNORECASE):
        return True
    return bool(re.search(r"\blive\b", title, re.IGNORECASE)) and "live" not in key.split()


def _credits_artist(recording: dict[str, Any], artist_mbid: str) -> bool:
    """Confirm that the artist is in the recording's credit."""
    return any(
        (credit.get("artist") or {}).get("id") == artist_mbid
        for credit in recording.get("artist-credit") or []
        if isinstance(credit, dict)
    )


def choose_recording(
    song: RankedSong, candidates: list[dict[str, Any]]
) -> MatchedSong | None:
    """Pick one recording: known length, then studio, then earliest, then MBID."""
    usable = [item for item in candidates if not item.get("video")]
    if not usable:
        return None

    def describe(item: dict[str, Any]) -> MatchedSong:
        title = clean_label(item.get("title"))
        note = clean_label(item.get("disambiguation"))
        return MatchedSong(
            song,
            item["id"],
            title,
            note,
            _is_live(title, note, song.key),
            (item.get("length") or 0) // 1000,
        )

    def preference(item: dict[str, Any]) -> tuple[bool, bool, str, str]:
        match = describe(item)
        return (
            match.length_s == 0,
            match.is_live,
            item.get("first-release-date") or "9999",
            match.recording_mbid,
        )

    return describe(min(usable, key=preference))


def _similar_key(key: str, catalogue: dict[str, Any]) -> str | None:
    """Return the only catalogue title similar enough to ``key``, if there is one."""
    similar = [
        other
        for other in catalogue
        if difflib.SequenceMatcher(None, key, other).ratio() >= FUZZY_THRESHOLD
    ]
    return similar[0] if len(similar) == 1 else None


def match_songs(
    ranking: Ranking, recordings: list[dict[str, Any]], artist_mbid: str
) -> tuple[list[MatchedSong], list[RankedSong]]:
    """Match ranked songs to the artist's recordings by normalized title.

    Equal titles match. Otherwise the one title similar enough is taken as a
    guess; if two are similar enough, the song stays unmatched.
    """
    by_key: dict[str, list[dict[str, Any]]] = {}
    for item in recordings:
        if not _valid_mbid(item.get("id")) or not _credits_artist(item, artist_mbid):
            continue
        title = clean_label(item.get("title"))
        by_key.setdefault(normalize_title(title) or title.casefold(), []).append(item)
    matched: list[MatchedSong] = []
    unmatched: list[RankedSong] = []
    for song in ranking.songs:
        chosen = choose_recording(song, by_key.get(song.key, []))
        if chosen is None:
            similar = _similar_key(song.key, by_key)
            if similar is not None:
                guess = choose_recording(song, by_key[similar])
                chosen = replace(guess, is_guess=True) if guess else None
        if chosen is None:
            unmatched.append(song)
        else:
            matched.append(chosen)
    return matched, unmatched


def split_recent(
    matched: tuple[MatchedSong, ...],
    history: dict[str, Any],
    artist_name: str,
    days: int,
) -> tuple[list[MatchedSong], list[MatchedSong]]:
    """Split songs into (not played, played) within the last ``days`` days.

    A play counts when the recording MBID is the same, or when the artist and
    the normalized title are the same. The title may be the setlist's or the
    chosen recording's ("Cabin Pressure" or "Cabin Pressure (IV)").
    """
    cutoff = history["window_end"] - days * DAY_S
    rows = [row for row in history["tracks"] if row["last_played"] >= cutoff]
    mbids = {row["recording_mbid"] for row in rows if row.get("recording_mbid")}
    name = artist_name.casefold()
    titles = {row["normalized_title"] for row in rows if name in row["artist"].casefold()}
    fresh: list[MatchedSong] = []
    recent: list[MatchedSong] = []
    for match in matched:
        names = {match.song.key, normalize_title(match.recording_title)}
        played = match.recording_mbid in mbids or bool(names & titles)
        (recent if played else fresh).append(match)
    return fresh, recent


def fit_duration(songs: list[MatchedSong], target_minutes: int) -> list[MatchedSong]:
    """Fill greedily in weight order, staying within the tolerance of the target."""
    low = (target_minutes - TOLERANCE_MINUTES) * 60
    high = (target_minutes + TOLERANCE_MINUTES) * 60
    chosen: list[MatchedSong] = []
    total = 0
    for song in songs:
        if total >= low or len(chosen) == MAX_DRAFT_TRACKS:
            break
        # A guess may point at a recording another song already matched.
        repeated = any(song.recording_mbid == item.recording_mbid for item in chosen)
        if not repeated and total + song.length_s <= high:
            chosen.append(song)
            total += song.length_s
    return chosen


def _valid_mbid(value: Any) -> bool:
    try:
        UUID(value)
    except (ValueError, AttributeError, TypeError):
        return False
    return True


def _wrap(data: Any) -> dict[str, Any]:
    """Wrap output that contains third-party titles as untrusted data."""
    return {**wrap_untrusted(data), "source": SOURCE_LABEL}


def _mmss(seconds: int) -> str:
    return f"{seconds // 60}:{seconds % 60:02d}"


class OpeningActTools:
    """Executor handlers for the three Opening Act tools."""

    def __init__(
        self,
        client: ApiClient,
        store: OpeningActStore,
        *,
        trace: TraceWriter | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._client = client
        self._store = store
        self._trace = trace
        self._now = now

    def rank_setlist_songs(
        self, artist_mbid: str, shows: int = DEFAULT_SHOWS
    ) -> ToolResult:
        """Count songs over the artist's most recent shows that have songs."""
        if not _valid_mbid(artist_mbid):
            return fail("input", "artist_mbid must be a UUID.")
        if isinstance(shows, bool) or not 1 <= shows <= MAX_SHOWS:
            return fail("input", f"shows must be between 1 and {MAX_SHOWS}; got {shows}.")
        artist = artist_mbid.casefold()
        if 1 not in self._store.setlist_pages.get(artist, {}):
            return fail(
                "input",
                f"No setlists are saved for this artist. Call {SETLIST_TOOL} with this "
                f"MBID (page 1) first, then call {RANK_TOOL} again.",
            )
        setlists = self._store.recent_setlists(artist)
        if not setlists:
            return fail("resource", "None of this artist's fetched setlists has songs yet.")
        ranking = rank_songs(setlists, shows)
        self._store.rankings[artist] = ranking
        self._store.matches.pop(artist, None)

        # Grouping by count states every tie and keeps the result small.
        groups: list[dict[str, Any]] = []
        for song in ranking.songs:
            if not groups or groups[-1]["shows"] != song.shows:
                groups.append({"shows": song.shows, "songs": []})
            groups[-1]["songs"].append(song.title + (" [cover]" if song.is_cover else ""))
        for group in groups:
            group["tied_songs"] = len(group["songs"])
        counted = len(ranking.show_dates)
        return ok(
            {
                "shows_requested": shows,
                "shows_counted": counted,
                "first_show": ranking.show_dates[-1],
                "last_show": ranking.show_dates[0],
                "distinct_songs": len(ranking.songs),
                "note": (
                    "Counts are the number of shows, one per show, over the shows "
                    "above only. Songs in one group are tied. Say so if a requested "
                    "cut falls inside a group."
                ),
                "warnings": (
                    [f"Only {counted} fetched shows have songs; {shows} were requested."]
                    if counted < shows
                    else []
                ),
                "ranking": _wrap(groups),
            }
        )

    def _read_catalogue(
        self, artist: str
    ) -> tuple[ToolResult | None, list[dict[str, Any]], int]:
        """Read the artist's recordings, resuming from pages already read.

        Every missing page is tried before a transient failure is reported, so
        each executor retry only repeats the pages that failed.
        """
        total = 0
        failed: list[int] = []
        pages: list[dict[str, Any]] = []
        offsets = [0]
        position = 0
        while position < len(offsets):
            offset = offsets[position]
            position += 1
            body = self._store.catalogue_pages.get((artist, offset))
            if body is None:
                status, body, _ = self._client.request(
                    "GET",
                    f"{MB_API}/recording",
                    params={
                        "artist": artist,
                        "inc": "artist-credits",
                        "limit": CATALOGUE_PAGE_SIZE,
                        "offset": offset,
                    },
                    timeout=SLOW_READ_TIMEOUT_S,
                )
                category = classify_status(status) if status != 200 else None
                if category == "transient":
                    failed.append(offset)
                    continue
                if category is not None:
                    return (
                        fail(category, f"MusicBrainz catalogue request failed (HTTP {status})."),
                        [],
                        0,
                    )
                if not isinstance(body, dict) or not isinstance(body.get("recordings"), list):
                    return (
                        fail("fatal", "MusicBrainz catalogue had an unexpected shape."),
                        [],
                        0,
                    )
                self._store.catalogue_pages[(artist, offset)] = body
            pages.append(body)
            if offset == 0:
                # The first page says how many pages there are to read.
                total = int(body.get("recording-count") or len(body["recordings"]))
                last = min(total, CATALOGUE_PAGE_SIZE * MAX_CATALOGUE_PAGES)
                offsets.extend(range(CATALOGUE_PAGE_SIZE, last, CATALOGUE_PAGE_SIZE))
        if failed:
            return (
                fail(
                    "transient",
                    f"MusicBrainz was unavailable for {len(failed)} of {len(offsets)} "
                    "catalogue pages.",
                ),
                [],
                0,
            )
        return None, [item for page in pages for item in page["recordings"]], total

    def match_setlist_songs(self, artist_mbid: str) -> ToolResult:
        """Match every ranked song to one of the artist's own recordings."""
        if not _valid_mbid(artist_mbid):
            return fail("input", "artist_mbid must be a UUID.")
        artist = artist_mbid.casefold()
        ranking = self._store.rankings.get(artist)
        if ranking is None:
            return fail(
                "input",
                f"No ranking is saved for this artist. Call {RANK_TOOL} first, then call "
                f"{MATCH_TOOL} again.",
            )
        error, recordings, total = self._read_catalogue(artist)
        if error is not None:
            return error
        if not recordings:
            return fail("resource", "MusicBrainz lists no recordings for this artist.")
        matched, unmatched = match_songs(ranking, recordings, artist)
        report = MatchReport(
            _artist_name(recordings, artist),
            tuple(matched),
            tuple(unmatched),
            len(recordings),
            total,
        )
        self._store.matches[artist] = report
        warnings = []
        if total > len(recordings):
            warnings.append(
                f"Only the first {len(recordings)} of {total} recordings were read. "
                "Report unmatched songs as not found in those, not as missing."
            )
        return ok(
            {
                "matched_count": len(matched),
                "guessed_count": sum(match.is_guess for match in matched),
                "unmatched_count": len(unmatched),
                "recordings_read": len(recordings),
                "warnings": warnings,
                "next_action": (
                    f"Guessed songs matched a similar title only; name them as guesses. "
                    f"Call {FIT_TOOL}. It needs get_listened_tracks to have been called "
                    "for the days to exclude. Report unmatched songs as skipped: no "
                    "MusicBrainz recording by this artist was found, and some may be "
                    "unreleased songs played only live."
                ),
                "songs": _wrap(
                    {
                        "matched": [
                            f"{match.song.title} ({match.song.shows} shows, "
                            + (_mmss(match.length_s) if match.length_s else "no length")
                            + (", live)" if match.is_live else ")")
                            for match in matched
                            if not match.is_guess
                        ],
                        "guessed": [
                            f"{match.song.title} -> {match.recording_title}"
                            for match in matched
                            if match.is_guess
                        ],
                        "unmatched": [song.title for song in unmatched],
                    }
                ),
            }
        )

    def _history_for(self, artist_name: str, days: int) -> dict[str, Any] | None:
        """Return the newest saved history that covers these days and this artist."""
        name = artist_name.casefold()
        for history in reversed(self._store.histories):
            wanted = (history.get("artist_filter") or "").casefold()
            if history["window_days"] >= days and wanted in name:
                return history
        return None

    def fit_warmup_playlist(
        self,
        artist_mbid: str,
        target_minutes: int = DEFAULT_TARGET_MINUTES,
        exclude_days: int = DEFAULT_EXCLUDE_DAYS,
    ) -> ToolResult:
        """Drop recent plays and choose the tracks for the target length."""
        if not _valid_mbid(artist_mbid):
            return fail("input", "artist_mbid must be a UUID.")
        if isinstance(target_minutes, bool) or not 10 <= target_minutes <= MAX_TARGET_MINUTES:
            return fail(
                "input", f"target_minutes must be between 10 and {MAX_TARGET_MINUTES}."
            )
        if isinstance(exclude_days, bool) or not 0 <= exclude_days <= MAX_EXCLUDE_DAYS:
            return fail("input", f"exclude_days must be between 0 and {MAX_EXCLUDE_DAYS}.")
        artist = artist_mbid.casefold()
        report = self._store.matches.get(artist)
        ranking = self._store.rankings.get(artist)
        if report is None or ranking is None:
            return fail(
                "input",
                f"No matched songs are saved for this artist. Call {MATCH_TOOL} first, "
                f"then call {FIT_TOOL} again.",
            )
        warnings: list[str] = []
        fresh, recent = list(report.matched), []
        coverage_complete: bool | None = None
        if exclude_days:
            history = self._history_for(report.artist_name, exclude_days)
            if history is None:
                return fail(
                    "input",
                    f"No listening history covering {exclude_days} days is saved. Call "
                    f"get_listened_tracks with days={exclude_days} for this artist "
                    f"(get_recent_listens is not enough), then call {FIT_TOOL} again.",
                )
            fresh, recent = split_recent(
                report.matched, history, report.artist_name, exclude_days
            )
            cutoff = history["window_end"] - exclude_days * DAY_S
            coverage_complete = bool(history["coverage_complete"]) or (
                history["covered_back_to"] <= cutoff
            )
            if not coverage_complete:
                covered = (history["window_end"] - history["covered_back_to"]) / DAY_S
                warnings.append(
                    f"The listening history covers only the last {covered:.1f} of "
                    f"{exclude_days} days, so some recent plays may not be excluded."
                )
        no_length = [song for song in fresh if song.length_s == 0]
        chosen = fit_duration([song for song in fresh if song.length_s], target_minutes)
        if not chosen:
            return fail("resource", "No matched song is left for this playlist.")
        total_s = sum(song.length_s for song in chosen)
        if total_s < (target_minutes - TOLERANCE_MINUTES) * 60:
            limit = (
                f"a draft holds at most {MAX_DRAFT_TRACKS} tracks"
                if len(chosen) == MAX_DRAFT_TRACKS
                else "no other matched song fits"
            )
            warnings.append(
                f"The draft is {_mmss(total_s)}, short of {target_minutes} minutes: {limit}."
            )
        if report.catalogue_total > report.recordings_read:
            warnings.append(
                f"Only {report.recordings_read} of {report.catalogue_total} MusicBrainz "
                "recordings were searched."
            )
        if len(ranking.show_dates) < ranking.shows_requested:
            warnings.append(
                f"Only {len(ranking.show_dates)} of {ranking.shows_requested} requested "
                "shows were counted."
            )
        guesses = [song for song in chosen if song.is_guess]
        if guesses:
            warnings.append(
                f"{len(guesses)} of {len(chosen)} tracks are guesses from similar titles; "
                "list each one (see guessed_tracks)."
            )
        # The clock is UTC; the user expects their own calendar date in the title.
        today = self._now().astimezone().date().isoformat()
        title = f"{report.artist_name} warm-up {today}"
        if self._trace is not None:
            self._trace.write(
                "draft",
                artist_mbid=artist,
                title=title,
                target_minutes=target_minutes,
                total_s=total_s,
                first_show=ranking.show_dates[-1],
                last_show=ranking.show_dates[0],
                shows_counted=len(ranking.show_dates),
                tracks=[
                    {
                        "recording_mbid": song.recording_mbid,
                        "song": song.song.title,
                        "shows": song.song.shows,
                        "length_s": song.length_s,
                        "recording_title": song.recording_title,
                        "is_guess": song.is_guess,
                    }
                    for song in chosen
                ],
                recent_excluded=[song.song.title for song in recent],
                unmatched_count=len(report.unmatched),
                no_length_count=len(no_length),
                exclude_days=exclude_days,
                coverage_complete=coverage_complete,
                warnings=warnings,
            )
        return ok(
            {
                "suggested_title": title,
                "recording_mbids": [song.recording_mbid for song in chosen],
                "track_count": len(chosen),
                "total_length": _mmss(total_s),
                "target_minutes": target_minutes,
                "first_show": ranking.show_dates[-1],
                "last_show": ranking.show_dates[0],
                "shows_counted": len(ranking.show_dates),
                "warnings": warnings,
                "next_action": (
                    "Nothing is saved yet. Call verify_recordings with exactly these "
                    "recording_mbids, then find_playlists, then create_playlist with the "
                    "same list and suggested_title. State every warning in the answer."
                ),
                "songs": _wrap(
                    {
                        "tracks": [
                            f"{song.recording_title} ({song.song.shows} shows, "
                            f"{_mmss(song.length_s)})"
                            for song in chosen
                        ],
                        "guessed_tracks": [
                            f"{song.song.title} -> {song.recording_title}"
                            for song in guesses
                        ],
                        "skipped_played_recently": [song.song.title for song in recent],
                        "skipped_no_length": [song.song.title for song in no_length],
                        "skipped_unmatched": [song.title for song in report.unmatched],
                    }
                ),
            }
        )

    def registry(self) -> dict[str, Callable[..., ToolResult]]:
        return {spec.name: getattr(self, spec.name) for spec in OPENING_ACT_SPECS}


def _artist_name(recordings: list[dict[str, Any]], artist_mbid: str) -> str:
    """Return the artist's own MusicBrainz name from a recording credit."""
    for item in recordings:
        for credit in item.get("artist-credit") or []:
            artist = credit.get("artist") or {} if isinstance(credit, dict) else {}
            if artist.get("id") == artist_mbid and artist.get("name"):
                return clean_label(artist["name"])
    return "Artist"


def _schema(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"artist_mbid": {"type": "string", "format": "uuid"}, **properties},
        "required": ["artist_mbid"],
        "additionalProperties": False,
    }


# Added to the session catalog only when the MCP server is in use, so a session
# started with --no-mcp has exactly the midterm tools.
OPENING_ACT_SPECS = (
    ToolSpec(
        RANK_TOOL,
        "live",
        "Count how many recent shows each song was played at, from setlists already "
        f"fetched with {SETLIST_TOOL}. Pass the artist MBID and optionally shows "
        f"(1 to {MAX_SHOWS}, default {DEFAULT_SHOWS}). Use this for every setlist count "
        "or ranking; never count by hand. Do not use this before fetching setlists.",
        _schema({"shows": {"type": "integer", "minimum": 1, "maximum": MAX_SHOWS}}),
    ),
    ToolSpec(
        MATCH_TOOL,
        "live",
        "Match all songs from the latest ranking to the artist's own MusicBrainz "
        "recordings in one call. Pass the artist MBID. Prefer this for setlist songs. "
        "Do not use this for other songs, and do not search setlist songs one at a "
        "time; use search_recordings only for a single song the user names.",
        _schema({}),
    ),
    ToolSpec(
        FIT_TOOL,
        "live",
        "Drop recently played songs and choose the matched songs that fit a length. "
        "Pass the artist MBID, target_minutes (default 45) and exclude_days (default "
        "14; 0 keeps recent plays). Needs matched songs and get_listened_tracks for "
        "those days. Do not use this to save a playlist; it only returns a draft.",
        _schema(
            {
                "target_minutes": {
                    "type": "integer",
                    "minimum": 10,
                    "maximum": MAX_TARGET_MINUTES,
                },
                "exclude_days": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_EXCLUDE_DAYS,
                },
            }
        ),
    ),
)
