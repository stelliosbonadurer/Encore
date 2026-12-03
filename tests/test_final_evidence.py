"""Offline tests for the tool evidence the final model call receives."""

from __future__ import annotations

import json

from encore.agent_loop import AgentLoop, ToolObservation
from encore.contracts import fail, ok
from encore.mcp_client.allowlist import SETLIST_ALLOWLIST
from encore.mcp_client.toolset import McpToolset
from tests.test_mcp_client import KD_MBID, FixtureConnection, _result
from tests.test_opening_act import KD, fixture_setlists, history, played, setup


def seen(tool, result):
    return ToolObservation(tool, result, 1, (), False, False)


def evidence(*observations, **kwargs):
    content = AgentLoop._final_evidence_message(tuple(observations), **kwargs)["content"]
    return json.loads(content.split("\n")[1])


def test_a_long_early_result_no_longer_hides_a_later_one():
    items = evidence(seen("setlists", ok("x" * 5_000)), seen("fit", ok({"draft": 1})), character_limit=1_000)
    assert [item["tool"] for item in items] == ["setlists", "fit"]
    assert items[0]["result"]["truncated"] is True
    assert items[1]["result"]["data"] == {"draft": 1}


def test_results_are_shown_in_the_order_they_ran():
    items = evidence(*(seen(f"t{i}", ok(i)) for i in range(5)))
    assert [item["tool"] for item in items] == ["t0", "t1", "t2", "t3", "t4"]


def test_a_result_with_no_space_left_keeps_its_outcome_and_error():
    items = evidence(
        seen("verify", fail("transient", "4 of 10 unavailable.")),
        seen("search", ok("a")),
        seen("setlists", ok("x" * 5_000)),
        character_limit=1_000,
    )
    assert [item["tool"] for item in items] == ["verify", "search", "setlists"]
    assert items[0]["result"] == {
        "success": False,
        "data_preview": "",
        "error": "4 of 10 unavailable.",
        "truncated": True,
    }
    assert items[1]["result"]["success"] is True and items[1]["result"]["data_preview"] == ""


def test_result_text_stays_within_the_limit_and_the_window_is_eight():
    items = evidence(*(seen(f"t{i}", ok("x" * 400)) for i in range(12)), character_limit=1_000)
    assert [item["tool"] for item in items] == [f"t{i}" for i in range(4, 12)]
    whole = [i["result"] for i in items if not i["result"].get("truncated")]
    cut = [i["result"]["data_preview"] for i in items if i["result"].get("truncated")]
    size = sum(len(json.dumps(r, separators=(",", ":"))) for r in whole) + sum(map(len, cut))
    assert size <= 1_000


def test_the_g03_evidence_holds_every_result_whole():
    """The F18 path: the listening result used to be left out."""
    recorded = {
        "setlist_search_artists": _result("search_artists_kitchen_dwellers"),
        "setlist_get_artist_setlists": _result("artist_setlists_kitchen_dwellers_p1"),
    }
    toolset = McpToolset(FixtureConnection(recorded), SETLIST_ALLOWLIST)
    toolset.start()
    tools, _, _ = setup(setlists=fixture_setlists()["setlists"])
    items = evidence(
        seen("setlist_search_artists", toolset.call("setlist_search_artists", {"artistName": "Kitchen Dwellers"})),
        seen("setlist_get_artist_setlists", toolset.call("setlist_get_artist_setlists", {"mbid": KD_MBID})),
        seen("rank_setlist_songs", tools.rank_setlist_songs(KD)),
        seen("get_listened_tracks", ok(history(played("timebomb")))),
    )
    assert len(items) == 4 and not any(i["result"].get("truncated") for i in items)
