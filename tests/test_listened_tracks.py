"""Tests for get_listened_tracks and title normalization (final project)."""

from __future__ import annotations

import pytest

from encore.titles import normalize_title
from encore.tools import ReadTools

NOW = 1_800_000_000
DAY = 86_400


class QueueClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return self.responses.pop(0)


def listen(ts, artist, track, mbid=None):
    return {
        "listened_at": ts,
        "track_metadata": {
            "artist_name": artist,
            "track_name": track,
            "mbid_mapping": {"recording_mbid": mbid} if mbid else None,
        },
    }


def page(*listens):
    return 200, {"payload": {"listens": list(listens)}}, {}


def tools(*responses):
    client = QueueClient(*responses)
    return ReadTools(client, "student", now=lambda: NOW), client


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Timebomb - Live", "timebomb"),
        ("Timebomb (Live at Red Rocks)", "timebomb"),
        ("Hemlock - 2021 Remaster", "hemlock"),
        ("Drowning (... Again)", "drowning again"),
        ("Feelin' Alright?", "feelin alright"),
        ("Béla's Tune [Acoustic Version]", "belas tune"),
        ("Live Oak", "live oak"),
        ("", ""),
    ],
)
def test_normalize_title(raw, expected):
    assert normalize_title(raw) == expected


def test_live_suffix_matches_setlist_title():
    assert normalize_title("Timebomb - Live") == normalize_title("Timebomb")


def test_window_pages_back_until_covered_and_dedupes():
    first = page(
        listen(NOW - 1 * DAY, "Kitchen Dwellers", "Timebomb - Live", "m1"),
        listen(NOW - 2 * DAY, "Kitchen Dwellers", "Timebomb"),
        listen(NOW - 3 * DAY, "Other Artist", "Song"),
    )
    second = page(
        listen(NOW - 10 * DAY, "Kitchen Dwellers", "Hemlock"),
        listen(NOW - 20 * DAY, "Kitchen Dwellers", "Too Old"),
    )
    read, client = tools(first, second)
    result = read.get_listened_tracks(14)
    assert result.success
    data = result.data
    assert data["coverage_complete"] is True
    assert data["listen_count"] == 4
    names = {row["normalized_title"]: row for row in data["tracks"]}
    assert names["timebomb"]["plays"] == 2
    assert "too old" not in names
    # Second page continues strictly before the oldest listen of the first.
    assert client.calls[1][2]["params"]["max_ts"] == NOW - 3 * DAY
    assert data["covered_back_to"] == NOW - 14 * DAY


def test_artist_filter_keeps_only_that_artist():
    read, _ = tools(
        page(
            listen(NOW - DAY, "Kitchen Dwellers", "Comet"),
            listen(NOW - DAY, "Someone Else", "Comet"),
            listen(NOW - 30 * DAY, "Kitchen Dwellers", "Old"),
        )
    )
    data = read.get_listened_tracks(7, artist="kitchen dwellers").data
    assert [row["artist"] for row in data["tracks"]] == ["Kitchen Dwellers"]
    assert data["listen_count"] == 1


def test_empty_history_is_complete_not_an_error():
    read, _ = tools(page())
    data = read.get_listened_tracks(14).data
    assert data["coverage_complete"] is True and data["tracks"] == []


def test_page_cap_reports_incomplete_coverage():
    pages = [page(listen(NOW - 60 - i, "A", f"S{i}")) for i in range(10)]
    read, client = tools(*pages)
    data = read.get_listened_tracks(14).data
    assert data["coverage_complete"] is False
    assert len(client.calls) == 10


@pytest.mark.parametrize("days", [0, 31, True])
def test_invalid_days_is_input_error_without_network(days):
    read, client = tools()
    result = read.get_listened_tracks(days)
    assert result.error_category == "input" and client.calls == []


def test_http_failure_maps_to_category():
    read, _ = tools((429, {}, {}))
    assert read.get_listened_tracks(14).error_category == "transient"
