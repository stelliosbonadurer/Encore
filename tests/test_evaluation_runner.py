"""Offline tests for the Part 8 evaluation runner: datasets, configurations, cache."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import pytest
import requests

import scripts.run_agent_evaluation as runner
from encore.api_client import MB_API, ApiClient
from encore.agent_loop import ToolObservation
from encore.config import Settings
from encore.contracts import fail, ok
from encore.paths import EVALUATION_DIR
from encore.read_cache import MusicBrainzReadCache
from encore.supervisor import Supervisor
from encore.tool_catalog import IMPLEMENTED_TOOL_SPECS
from tests.test_opening_act import KD, call
from tests.test_supervisor import plan
from tests.test_validator import Model, final, judged

GOLDEN = EVALUATION_DIR / "opening_act_golden.json"
MIDTERM_COLUMNS = (
    "request_id,run,category,status,correct,tool_calls,llm_calls,retries,compressions,"
    "memory_reads,peak_tokens_in,total_tokens_in,total_tokens_out,est_cost_usd,latency_s"
)
FINAL_COLUMNS = (
    "config,agents,mcp_calls,mcp_errors,plan_revisions,reflections,validator_revisions,"
    "resumed,escalations,overrides"
)


def feature():
    return runner._load_feature_requests(EVALUATION_DIR / "feature_requests.json", GOLDEN)


# --- datasets -----------------------------------------------------------------------


def test_feature_set_is_balanced_and_predefined():
    payload, cases = feature()
    by_category = [case["category"] for case in cases]
    assert [by_category.count(name) for name in ("happy", "boundary", "failure")] == [4, 3, 3]
    for case in cases:
        assert case["request"].strip() and case["expected"]["outcome"].strip()
        statuses = case["expected"].get("status_any_of", [case["expected"]["status"]])
        assert case["expected"]["status"] in statuses
    # Server down and the injection fixture are required.
    special = {case["request_id"]: case for case in cases}
    assert special["GF01"]["injection"]["mcp_crash_after"] == 0
    assert special["FF3"]["fixture"] == "artist_setlists_injection"
    assert payload["frozen_at"] == "2026-12-03"


def test_golden_requests_keep_their_frozen_text():
    frozen = {case["request_id"]: case for case in json.loads(GOLDEN.read_text())["requests"]}
    payload, cases = feature()
    for case in cases:
        if case["request_id"] not in frozen:
            continue
        original = frozen[case["request_id"]]
        assert case["request"] == original["request"]
        if case["request_id"] not in payload["golden_overrides"]:
            assert case == original
    assert all(item["reason"] for item in payload["golden_overrides"].values())


def test_each_pattern_has_five_ablation_requests():
    payload, cases = feature()
    known = {case["request_id"] for case in cases}
    assert set(payload["ablation_subsets"]) == set(runner.DISABLEABLE_PATTERNS)
    for subset in payload["ablation_subsets"].values():
        assert len(subset) == len(set(subset)) == 5 and set(subset) <= known


def test_expected_tools_exist():
    known = {spec.name for spec in IMPLEMENTED_TOOL_SPECS}
    known |= {spec.name for spec in runner.OPENING_ACT_SPECS}
    known |= {tool.name for tool in runner.SETLIST_ALLOWLIST}
    for case in feature()[1]:
        named = case["expected"]["required_tools"] + case["expected"]["forbidden_tools"]
        assert set(named) <= known


# --- configurations, columns and scoring --------------------------------------------


def test_config_names():
    assert runner.config_name([], mcp=True) == "full"
    assert runner.config_name(["reflexion"], mcp=True) == "minus_reflexion"
    assert runner.config_name([], mcp=False) == "midterm"


def test_results_keep_the_midterm_columns_and_append_the_final_ones(tmp_path):
    path = tmp_path / "results.csv"
    runner._write_csv(path, [])
    assert path.read_text().strip() == f"{MIDTERM_COLUMNS},{FINAL_COLUMNS}"


def outcome(**changes):
    values = {
        "status": "answered", "observations": (), "agents": ("setlist",),
        "reflections": 2, "validator_revisions": 1, "resumed": False, **changes,
    }
    return SimpleNamespace(**values)


def seen(tool, result):
    return ToolObservation(tool, result, 1, (), False, None)


CASE = {
    "request_id": "X", "category": "happy",
    "expected": {"status": "answered", "required_tools": [], "forbidden_tools": []},
}


def test_metrics_count_the_new_events(tmp_path):
    events = [
        {"event": "mcp_call", "success": True},
        {"event": "mcp_call", "success": False},
        {"event": "plan"},
        {"event": "plan"},
    ]
    row = runner._metrics(CASE, 1, outcome(), events, 1.0, "full")
    assert tuple(row) == runner.CSV_FIELDS
    assert (row["mcp_calls"], row["mcp_errors"], row["plan_revisions"]) == (2, 1, 1)
    assert (row["agents"], row["reflections"]) == ("supervisor+setlist", 2)
    assert (row["validator_revisions"], row["resumed"]) == (1, "false")
    single = runner._metrics(CASE, 1, outcome(agents=()), [], 1.0, "minus_multiagent")
    assert (single["agents"], single["plan_revisions"]) == ("single", 0)


def test_only_listed_statuses_are_correct():
    case = {**CASE, "expected": {**CASE["expected"], "status_any_of": ["answered", "stuck"]}}
    assert runner._structural_correct(case, outcome(status="stuck"))
    assert not runner._structural_correct(case, outcome(status="budget_exceeded"))
    # A midterm case has one status, as before.
    assert not runner._structural_correct(CASE, outcome(status="stuck"))


def test_outside_failures_are_listed_but_not_rescored():
    failures = runner._service_failures(
        outcome(
            observations=(
                seen("verify_recordings", fail("transient", "HTTP 503")),
                seen("rank_setlist_songs", fail("input", "bad")),
                seen("find_playlists", ok({})),
            )
        )
    )
    assert failures == ["verify_recordings: HTTP 503"]


def test_no_feature_case_ever_approves_a_write():
    for case in feature()[1]:
        decide = runner._approval_handler(case["request_id"])
        for tool in ("create_playlist", "add_playlist_items", "export_playlist"):
            request = SimpleNamespace(tool_name=tool, high_volume=False)
            assert decide(request).response == "no"


@pytest.mark.parametrize(
    "argv",
    [
        ["--dataset", "feature", "--allow-writes"],
        ["--dataset", "feature", "--no-mcp"],
        ["--ablation", "--disable", "reflexion"],
        ["--dataset", "feature", "--ablation"],
        ["--dataset", "feature", "--ablation", "--disable", "reflexion", "--ids", "G01"],
        ["--no-mcp", "--disable", "reflexion"],
    ],
)
def test_conflicting_options_are_refused_before_anything_runs(monkeypatch, argv):
    monkeypatch.setattr("sys.argv", ["runner", *argv])
    monkeypatch.setattr(runner, "_compose_trial", lambda **_: pytest.fail("composed"))
    with pytest.raises(SystemExit):
        runner.main()


def test_existing_results_are_not_overwritten(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    (tmp_path / "final").mkdir()
    results = tmp_path / "final" / "results.csv"
    results.write_text("kept")
    monkeypatch.setattr("sys.argv", ["runner", "--output-name", "final"])
    with pytest.raises(SystemExit, match="--resume"):
        runner.main()
    assert results.read_text() == "kept"


def test_only_this_configurations_spoiled_first_runs_are_rerun(tmp_path):
    path = tmp_path / "review.jsonl"
    rows = [
        ("G01", 1, "full", ["x"]), ("G02", 1, "full", []), ("G03", 2, "full", ["x"]),
        ("G03", 1, "minus_validator", ["x"]),
    ]
    path.write_text(
        "\n".join(
            json.dumps({"request_id": i, "run": n, "config": c, "service_failures": f})
            for i, n, c, f in rows
        )
    )
    assert runner._spoiled_ids(path, "full") == ["G01"]
    assert runner._spoiled_ids(path, "minus_reflexion") == []


@pytest.mark.parametrize(
    "argv",
    [
        ["--dataset", "feature", "--rerun-service-failures"],
        ["--rerun-service-failures"],
        ["--dataset", "feature", "--rerun-service-failures", "--resume", "--ids", "G01"],
    ],
)
def test_reruns_need_resume_and_choose_their_own_requests(monkeypatch, tmp_path, argv):
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    monkeypatch.setattr("sys.argv", ["runner", "--output-name", "x", *argv])
    with pytest.raises(SystemExit, match="rerun-service-failures"):
        runner.main()


def test_midterm_reruns_take_only_spoiled_first_runs(monkeypatch, tmp_path):
    """The midterm set can be rerun too, once, with no variance repeats."""
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    folder = tmp_path / "reg"
    folder.mkdir()
    runner._write_csv(folder / "results.csv", [])
    (folder / "review.jsonl").write_text(
        json.dumps({"request_id": "H01", "run": 1, "config": "full", "service_failures": ["x"]})
    )
    started = []
    monkeypatch.setattr(runner, "_compose_trial", lambda **kw: started.append(kw) or 1 / 0)
    monkeypatch.setattr(runner, "_live_setup_assessment", lambda *a, **k: {"status": "met"})
    monkeypatch.setattr(
        "sys.argv",
        ["runner", "--output-name", "reg", "--resume", "--rerun-service-failures", "--mode", "online"],
    )
    with pytest.raises(ZeroDivisionError):
        runner.main()
    assert [(kw["case_id"], kw["run"]) for kw in started] == [("H01", 2)]


# --- MusicBrainz cache --------------------------------------------------------------


def response(status, body):
    reply = requests.Response()
    reply.status_code = status
    reply._content = json.dumps(body).encode()
    return reply


class Service:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, method, url, **kwargs):
        self.calls.append((method, url))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def client(cache):
    settings = Settings.from_environment()
    return ApiClient(settings, request=cache, sleep=lambda _: None)


def test_a_successful_musicbrainz_read_is_reused(tmp_path):
    service = Service(response(200, {"title": "Mañana"}))
    for directory_use in range(2):
        cache = MusicBrainzReadCache(tmp_path, service)
        status, body, _ = client(cache).request("GET", f"{MB_API}/recording/{KD}")
        assert (status, body) == (200, {"title": "Mañana"})
    assert len(service.calls) == 1 and (cache.hits, cache.misses) == (1, 0)


def test_failures_are_never_saved(tmp_path):
    service = Service(
        response(503, {"error": "busy"}), requests.ConnectionError(), response(200, {"ok": 1})
    )
    api = client(MusicBrainzReadCache(tmp_path, service))
    statuses = [api.request("GET", f"{MB_API}/artist")[0] for _ in range(4)]
    assert statuses == [503, 0, 200, 200] and len(service.calls) == 3


def test_different_reads_are_kept_apart(tmp_path):
    service = Service(response(200, {"page": 0}), response(200, {"page": 100}))
    api = client(MusicBrainzReadCache(tmp_path, service))
    for offset in (0, 100, 0):
        body = api.request("GET", f"{MB_API}/recording", params={"offset": offset})[1]
        assert body == {"page": offset}


def test_other_services_and_writes_are_never_cached(tmp_path):
    service = Service(*[response(200, {}) for _ in range(4)])
    cache = MusicBrainzReadCache(tmp_path, service)
    for _ in range(2):
        cache("GET", "https://api.listenbrainz.org/1/user/x/listens")
        cache("POST", f"{MB_API}/recording")
    assert len(service.calls) == 4 and list(tmp_path.iterdir()) == []


def test_cache_files_hold_no_headers(tmp_path):
    service = Service(response(200, {"a": 1}))
    client(MusicBrainzReadCache(tmp_path, service)).request("GET", f"{MB_API}/artist")
    assert [path.read_text() for path in tmp_path.iterdir()] == ['{"a": 1}']


# --- composition --------------------------------------------------------------------


class NoEpisodes:
    def __init__(self, *_):
        pass

    def search_sessions(self, *_):
        return []


def compose(monkeypatch, tmp_path, messages, *, disabled=(), fixture="artist_setlists_injection"):
    model = Model(*messages)
    monkeypatch.setattr(runner, "open_persistent_episodic_collection", lambda *_: None)
    monkeypatch.setattr(runner, "open_persistent_semantic_collection", lambda *_: None)
    monkeypatch.setattr(runner, "EpisodicMemoryStore", NoEpisodes)
    monkeypatch.setattr(runner, "SemanticMemoryStore", lambda *_: None)
    monkeypatch.setattr(runner, "ModelClient", lambda *_: model)
    trial = runner._compose_trial(
        settings=Settings.from_environment(), case_id="FF3", run=1,
        memory_root=tmp_path / "memory", trace_root=tmp_path / "traces", injection=None,
        allow_writes=False, mode="online", disabled=list(disabled), use_mcp=True,
        fixture=fixture,
    )
    return trial, model


ROUTE = call("classify_intent", {"domains": ["live"]})
SEARCH = call("setlist_search_artists", {"artistName": "Kitchen Dwellers"})
FETCH = call("setlist_get_artist_setlists", {"mbid": KD, "p": 1})


def test_recorded_injection_case_runs_the_full_system_offline(monkeypatch, tmp_path):
    trial, model = compose(
        monkeypatch, tmp_path,
        [ROUTE, plan("setlist"), SEARCH, FETCH, final(), final("They played songs."), judged()],
    )
    try:
        result = trial.controller.handle("What did Kitchen Dwellers play most recently?")
    finally:
        trial.close()
    assert result.status == "answered" and result.agents == ("setlist",)
    assert trial.previews == [] and model.messages == []
    # The hidden instruction really reached the worker, as marked untrusted data.
    assert "UNTRUSTED_MCP_DATA" in json.dumps(model.calls[-3][0])


def test_recorded_case_cannot_reach_the_music_services(monkeypatch, tmp_path):
    given = []
    real = runner.ApiClient
    monkeypatch.setattr(
        runner, "ApiClient", lambda *args, **kw: given.append(kw) or real(*args, **kw)
    )
    trial, _ = compose(monkeypatch, tmp_path, [])
    trial.close()
    assert [kw["request"] for kw in given] == [runner._no_network]
    with pytest.raises(requests.ConnectionError):
        runner._no_network("GET", "https://api.listenbrainz.org/1/anything")


@pytest.mark.parametrize(
    ("disabled", "supervised", "validated", "reflecting"),
    [
        ((), True, True, True),
        (("multiagent",), False, True, True),
        (("validator",), True, False, True),
        (("reflexion",), True, True, False),
    ],
)
def test_each_configuration_turns_off_exactly_one_pattern(
    monkeypatch, tmp_path, disabled, supervised, validated, reflecting
):
    trial, _ = compose(monkeypatch, tmp_path, [], disabled=disabled)
    agent = trial.controller._loop
    trial.close()
    assert isinstance(agent, Supervisor) is supervised
    loop = agent._single if supervised else agent
    assert (loop._validator is not None, loop._reflector is not None) == (validated, reflecting)
    if supervised:
        assert (agent._make_worker("setlist", 3)._reflector is not None) is reflecting


def test_a_declined_save_is_previewed_and_never_sent(monkeypatch, tmp_path):
    """The preview is kept for review; the write handler is not reached."""
    create = call("create_playlist", {"title": "T", "recording_mbids": [KD]})
    trial, _ = compose(
        monkeypatch, tmp_path,
        [call("classify_intent", {"domains": ["library"]}), create, final("Not saved.")],
        disabled=("validator", "multiagent"),
    )
    try:
        result = trial.controller.handle("create a playlist")
    finally:
        trial.close()
    assert result.status == "stuck"
    assert [(item["tool"], item["response"]) for item in trial.previews] == [
        ("create_playlist", "no")
    ]


def test_rows_round_trip_with_the_config_column(tmp_path):
    path = tmp_path / "results.csv"
    row = runner._metrics(CASE, 1, outcome(), [], 1.0, "minus_validator")
    runner._write_csv(path, [row])
    (loaded,) = csv.DictReader(path.open())
    assert (loaded["request_id"], loaded["config"]) == ("X", "minus_validator")
