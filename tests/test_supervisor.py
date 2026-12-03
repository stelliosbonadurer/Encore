"""Offline tests for the supervisor, its workers, messages and checkpoints (Part 5)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from encore.agent_loop import AgentLoop, ToolObservation
from encore.agent_messages import (
    REQUIRED_WORKERS,
    WORKER_ORDER,
    WORKER_TOOLS,
    MessageError,
    ToolOutcome,
    WorkerReport,
    WorkerTask,
    receive,
    send,
)
from encore.approval import WRITE_TOOL_NAMES
from encore.checkpoints import Checkpoint, CheckpointError, CheckpointStore, SupervisorPlan
from encore.cli import parse_args
from encore.contracts import fail, ok
from encore.mcp_client.allowlist import SETLIST_ALLOWLIST
from encore.opening_act import OPENING_ACT_SPECS, SETLIST_TOOL, OpeningActStore
from encore.paths import SUPERVISOR_PROMPT, WORKER_PROMPTS
from encore.reflexion import Reflector
from encore.router import RouteDecision
from encore.supervisor import RUN_STEPS, Supervisor, check_plan
from encore.tool_catalog import IMPLEMENTED_TOOL_SPECS, ToolSpec
from encore.tool_executor import ExecutionReport
from encore.tracing import TraceWriter
from tests.test_opening_act import KD, call, fixture_setlists, history
from tests.test_validator import Executor, Model, final

REQUEST = "Make me a warm-up playlist and save it."
RUN_ID = "11111111-1111-4111-8111-111111111111"
MCP_SPECS = tuple(
    ToolSpec(name, "live", "test", {"type": "object", "properties": {}})
    for name in ("setlist_search_artists", SETLIST_TOOL)
)
SPECS = (*IMPLEMENTED_TOOL_SPECS, *MCP_SPECS, *OPENING_ACT_SPECS)

SEARCH = call("setlist_search_artists", {"artistName": "KD"})
FETCH = call(SETLIST_TOOL, {"mbid": KD, "p": 1})
RANK = call("rank_setlist_songs", {"artist_mbid": KD})
LISTENED = call("get_listened_tracks", {"days": 14})
MATCH = call("match_setlist_songs", {"artist_mbid": KD})
FIT = call("fit_warmup_playlist", {"artist_mbid": KD})
VERIFY = call("verify_recordings", {"recording_mbids": [KD]})
CREATE = call("create_playlist", {"title": "T", "recording_mbids": [KD]})
DONE = final()

GOOD = ExecutionReport(ok({}), 1, ())
DOWN = ExecutionReport(fail("transient", "Service failed (HTTP 503)."), 3, ())
CREATED = ExecutionReport(ok({"playlist_mbid": KD}), 1, (), True, True)
DECLINED = ExecutionReport(
    fail("resource", "User declined the proposed account write."), 0, (), True, False
)


def plan(*workers, save=False, in_scope=True, **tasks):
    return call(
        "submit_plan",
        {
            "in_scope": in_scope,
            "save": save,
            **{
                f"{name}_task": tasks.get(name, f"Do {name}." if name in workers else "")
                for name in WORKER_ORDER
            },
        },
    )


FULL = plan(*WORKER_ORDER, save=True)
SETLIST_STEPS = ((SEARCH, GOOD), (FETCH, GOOD), (RANK, GOOD))
LISTENING_STEPS = ((LISTENED, GOOD),)
SAVE_STEPS = ((MATCH, GOOD), (FIT, GOOD), (VERIFY, GOOD), (CREATE, CREATED))


class Harness:
    """A supervisor over scripted model messages and tool reports."""

    def __init__(
        self, tmp_path, messages, reports, *, domains=("live", "listening"), trace=None,
        resume=None, total_steps=RUN_STEPS, reflect=False, now=None, specs=SPECS,
    ):
        self.model = Model(*messages)
        self.executor = Executor(*reports)
        self.store = OpeningActStore()
        self.output = []
        self.trace = trace
        self.checkpoints = CheckpointStore(
            tmp_path / "checkpoints", "listener",
            now=now or (lambda: datetime(2026, 12, 3, 12, tzinfo=timezone.utc)),
        )
        self.workers_built = []
        single = self.loop("SINGLE", 12, reflect)

        def make_worker(name, max_steps):
            self.workers_built.append((name, max_steps))
            return self.loop(f"WORKER {name}", max_steps, reflect)

        single._route = lambda *_: RouteDecision(domains, specs=specs)
        self.supervisor = Supervisor(
            single, make_worker, self.model, "PLANNER", self.store, self.checkpoints,
            specs, trace=trace, total_steps=total_steps, resume=resume,
            output=self.output.append,
        )

    def loop(self, prompt, max_steps, reflect):
        return AgentLoop(
            self.model, self.executor, prompt, max_steps=max_steps, trace=self.trace,
            reflector=Reflector("NOTE") if reflect else None,
        )

    def run(self, request=REQUEST, **kwargs):
        return self.supervisor.run(request, **kwargs)

    def files(self):
        return sorted(self.checkpoints._directory.glob("*.json"))


def script(*stages):
    """Flatten (message, report) stages, each ended by the worker's done signal."""
    messages, reports = [], []
    for steps in stages:
        for message, report in steps:
            messages.append(message)
            reports.append(report)
        messages.append(DONE)
    return messages, reports


def full(*stages, answer="Saved."):
    messages, reports = script(*stages)
    return [FULL, *messages, final(answer)], reports


def read(trace):
    return [json.loads(line) for line in trace.path.read_text().splitlines()]


def events(trace, name):
    return [line for line in read(trace) if line["event"] == name]


# --- roles, tools and topology ------------------------------------------------------


def test_only_the_playlist_worker_has_write_tools():
    assert [n for n, tools in WORKER_TOOLS.items() if tools & WRITE_TOOL_NAMES] == ["playlist"]
    # F2: no worker can rate a track. F5: one listening tool, not two.
    assert not any("set_feedback" in tools for tools in WORKER_TOOLS.values())
    assert WORKER_TOOLS["listening"] == {"get_listened_tracks"}
    assert "export_playlist" not in WORKER_TOOLS["playlist"]
    assert "delete_playlist" not in WORKER_TOOLS["playlist"]


def test_worker_tools_exist_in_the_session_catalog():
    known = {spec.name for spec in (*IMPLEMENTED_TOOL_SPECS, *OPENING_ACT_SPECS)}
    known |= {tool.name for tool in SETLIST_ALLOWLIST}
    assert set().union(*WORKER_TOOLS.values()) <= known


def test_each_worker_is_offered_only_its_own_tools(tmp_path):
    h = Harness(tmp_path, *full(SETLIST_STEPS, LISTENING_STEPS, SAVE_STEPS))
    h.run()
    offered = {}
    for messages, kwargs in h.model.calls:
        system = messages[0]["content"]
        if system.startswith("WORKER"):
            names = {schema["function"]["name"] for schema in kwargs["tools"]}
            offered.setdefault(system.split()[1], set()).update(names - {"final_answer"})
    assert offered == {name: set(tools) for name, tools in WORKER_TOOLS.items()}


def test_a_worker_call_to_a_foreign_tool_is_never_executed(tmp_path):
    feedback = call("set_feedback", {"recording_mbid": KD, "rating": "hate"})
    h = Harness(
        tmp_path,
        [plan("setlist"), feedback, SEARCH, FETCH, DONE, final("Ok.")],
        [GOOD, GOOD],
    )
    result = h.run("Top songs?")
    assert result.tool_calls == 2 and h.executor.reports == []


def test_full_run_saves_after_approval(tmp_path):
    with TraceWriter(tmp_path, "listener") as trace:
        h = Harness(tmp_path, *full(SETLIST_STEPS, LISTENING_STEPS, SAVE_STEPS), trace=trace)
        result = h.run()
    assert (result.status, result.answer) == ("answered", "Saved.")
    assert result.agents == WORKER_ORDER
    assert result.tool_calls == 8 and result.steps == 11
    assert h.model.messages == []
    # Finished, so the listening data does not stay on disk.
    assert h.files() == []


def test_supervisor_makes_no_tool_call(tmp_path):
    with TraceWriter(tmp_path, "listener") as trace:
        Harness(tmp_path, *full(SETLIST_STEPS, LISTENING_STEPS, SAVE_STEPS), trace=trace).run()
    assert "supervisor" not in {e["agent"] for e in events(trace, "tool_call")}
    # One agent asks for approval.
    assert {e["agent"] for e in events(trace, "approval")} == {"playlist"}


def test_every_event_carries_run_id_and_agent(tmp_path):
    with TraceWriter(tmp_path, "listener") as trace:
        Harness(tmp_path, *full(SETLIST_STEPS, LISTENING_STEPS, SAVE_STEPS), trace=trace).run()
    lines = read(trace)
    assert len({line["run_id"] for line in lines}) == 1
    assert len({line["request_id"] for line in lines}) == 1
    assert {line["agent"] for line in lines} == {"supervisor", *WORKER_ORDER}


def test_messages_flow_only_between_supervisor_and_workers(tmp_path):
    with TraceWriter(tmp_path, "listener") as trace:
        Harness(tmp_path, *full(SETLIST_STEPS, LISTENING_STEPS, SAVE_STEPS), trace=trace).run()
    flow = [(e["kind"], e["sender"], e["recipient"]) for e in events(trace, "agent_msg")]
    assert flow == [
        item
        for name in WORKER_ORDER
        for item in (("task", "supervisor", name), ("report", name, "supervisor"))
    ]


class EchoMemory:
    """Show the retrieved memories to the model, and never compress."""

    def frontload(self, objective, history, *, retrieved_memories=()):
        return [{"role": "user", "content": json.dumps(retrieved_memories)}, *history]

    def apply_observation(self, *_, **__):
        return {}

    def record_tool_result(self):
        pass

    def maybe_compress(self, history, **_):
        return SimpleNamespace(model_calls=0, error=None, compressed=False)


def test_workers_get_no_past_session_memories(tmp_path):
    h = Harness(tmp_path, *full(SETLIST_STEPS, LISTENING_STEPS, SAVE_STEPS))
    build = h.supervisor._make_worker

    def with_memory(name, steps):
        worker = build(name, steps)
        worker._working_memory = EchoMemory()
        return worker

    h.supervisor._make_worker = with_memory
    h.run(retrieved_memories=({"summary": "OLD-COUNTS"},))
    workers = [m for m, _ in h.model.calls if m[0]["content"].startswith("WORKER")]
    assert workers and "OLD-COUNTS" not in json.dumps(workers)


def test_playlist_worker_gets_the_fetched_artist(tmp_path):
    h = Harness(tmp_path, *full(SETLIST_STEPS, LISTENING_STEPS, SAVE_STEPS))
    execute = h.executor.execute

    def fetch(tool, *args):
        if tool == SETLIST_TOOL:
            h.store.save_mcp_result(tool, {"mbid": KD}, {"page": 1, "setlists": []})
        return execute(tool, *args)

    h.executor.execute = fetch
    h.run()
    texts = [json.dumps(m) for m, _ in h.model.calls if m[0]["content"] == "WORKER playlist"]
    assert KD in texts[0]


# --- planning -----------------------------------------------------------------------


def args(message):
    return json.loads(message["tool_calls"][0]["function"]["arguments"])


@pytest.mark.parametrize(
    ("proposal", "reason"),
    [
        (plan("playlist", "listening"), "setlist"),
        (plan("setlist", save=True), "saving needs"),
        (plan(), "no worker"),
        (plan("setlist", setlist="  "), "no worker"),
    ],
)
def test_bad_plans_are_rejected_by_code(proposal, reason):
    with pytest.raises(ValueError, match=reason):
        check_plan(args(proposal))


def test_a_worker_without_a_task_is_not_chosen():
    """Live G03 (F20): the planner left the unwanted playlist task empty."""
    proposal = plan("setlist", "listening", "playlist", playlist=" ")
    assert check_plan(args(proposal)).workers == ["setlist", "listening"]


def test_code_fixes_the_order_and_adds_listening_to_a_playlist():
    accepted = check_plan(args(plan("playlist", "setlist")))
    assert accepted.workers == list(WORKER_ORDER)
    assert "14 days" in accepted.tasks["listening"]


def test_plan_is_retried_once_with_the_reason(tmp_path):
    with TraceWriter(tmp_path, "listener") as trace:
        messages, reports = script(SETLIST_STEPS)
        h = Harness(
            tmp_path, [plan("playlist"), plan("setlist"), *messages, final()], reports,
            trace=trace,
        )
        assert h.run("Top songs?").status == "answered"
    assert [e["accepted"] for e in events(trace, "plan")] == [False, True]
    assert "needs the setlist worker" in json.dumps(h.model.calls[1][0])


@pytest.mark.parametrize(
    "planner",
    [
        [plan(in_scope=False)],
        [plan("playlist"), plan("playlist")],
        [RuntimeError("provider")],
        [{"role": "assistant", "content": "no"}, {"role": "assistant", "content": "no"}],
    ],
)
def test_requests_without_a_plan_go_to_the_single_agent(tmp_path, planner):
    h = Harness(tmp_path, [*planner, LISTENED, DONE, final("Single.")], [GOOD])
    result = h.run("Export my playlist")
    assert result.answer == "Single." and result.agents == ()
    assert h.workers_built == [] and h.files() == []


def test_requests_outside_live_are_not_planned(tmp_path):
    h = Harness(tmp_path, [LISTENED, DONE, final("Single.")], [GOOD], domains=("listening",))
    assert h.run("What did I play?").answer == "Single."


def test_delegated_run_is_not_labelled_as_multi_agent(tmp_path):
    with TraceWriter(tmp_path, "listener") as trace:
        h = Harness(
            tmp_path, [plan(in_scope=False), LISTENED, DONE, final()], [GOOD], trace=trace
        )
        h.run("Export")
    assert "run_id" not in events(trace, "final")[0]
    assert "agent" not in events(trace, "tool_call")[0]


# --- fault tolerance ----------------------------------------------------------------


def test_policy_names_required_and_optional_workers():
    assert REQUIRED_WORKERS == {"setlist", "playlist"}


def test_required_worker_failure_ends_the_run_with_a_structured_error(tmp_path):
    with TraceWriter(tmp_path, "listener") as trace:
        h = Harness(tmp_path, [FULL, SEARCH, final("Down.")], [DOWN], trace=trace)
        result = h.run()
    assert result.status == "stuck" and result.agents == ("setlist",)
    error = [e for e in events(trace, "agent_msg") if e["kind"] == "error"][0]
    assert error["status"] == "required_agent_failed" and "503" in error["error"]
    assert [name for name, _ in h.workers_built] == ["setlist"]


NO_LISTENING = (
    [FULL, SEARCH, FETCH, RANK, DONE, LISTENED, MATCH, FIT, DONE, final("Draft.")],
    [GOOD, GOOD, GOOD, DOWN, GOOD, GOOD],
)


def test_listening_failure_gives_a_draft_and_blocks_saving(tmp_path):
    with TraceWriter(tmp_path, "listener") as trace:
        h = Harness(tmp_path, *NO_LISTENING, trace=trace)
        result = h.run()
    assert result.status == "answered_low_confidence" and result.confidence == "low"
    offered = [
        {schema["function"]["name"] for schema in kwargs["tools"]}
        for messages, kwargs in h.model.calls
        if messages[0]["content"] == "WORKER playlist"
    ]
    assert offered and not any(names & WRITE_TOOL_NAMES for names in offered)
    last = json.dumps(h.model.calls[-1][0])
    assert "Saving was blocked" in last and "listening: failed" in last
    assert any(
        "optional agent failed" in (e["error"] or "") for e in events(trace, "agent_msg")
    )


def test_a_write_proposed_after_listening_failed_is_not_executed(tmp_path):
    messages, reports = NO_LISTENING
    h = Harness(tmp_path, [*messages[:-2], CREATE, DONE, messages[-1]], reports)
    result = h.run()
    assert "create_playlist" not in {item.tool_name for item in result.observations}


def test_a_draft_request_never_offers_write_tools(tmp_path):
    messages, reports = script(SETLIST_STEPS, LISTENING_STEPS, SAVE_STEPS[:2])
    h = Harness(tmp_path, [plan(*WORKER_ORDER), *messages, final()], reports)
    assert h.run("Show me a draft").status == "answered"
    for sent, kwargs in h.model.calls:
        if sent[0]["content"] == "WORKER playlist":
            names = {schema["function"]["name"] for schema in kwargs["tools"]}
            assert not names & WRITE_TOOL_NAMES


def test_unsaved_playlist_when_a_save_was_asked_is_stuck(tmp_path):
    h = Harness(tmp_path, *full(SETLIST_STEPS, LISTENING_STEPS, SAVE_STEPS[:2]))
    assert h.run().status == "stuck"


@pytest.mark.parametrize(
    ("tracks_match", "status"), [(True, "answered"), (False, "stuck"), (None, "stuck")]
)
def test_a_reused_playlist_counts_as_saved_only_with_the_same_tracks(
    tmp_path, tracks_match, status
):
    reused = ExecutionReport(
        ok({"playlist_mbid": KD, "reused": True, "tracks_match": tracks_match}),
        1, (), True, True,
    )
    h = Harness(
        tmp_path,
        *full(SETLIST_STEPS, LISTENING_STEPS, (*SAVE_STEPS[:3], (CREATE, reused))),
    )
    assert h.run().status == status


def test_declined_save_is_stuck_and_finished(tmp_path):
    messages, reports = script(SETLIST_STEPS, LISTENING_STEPS)
    h = Harness(
        tmp_path,
        [FULL, *messages, MATCH, FIT, CREATE, final("Not saved.")],
        [*reports, GOOD, GOOD, DECLINED],
    )
    assert h.run().status == "stuck"
    assert h.files() == []


def test_a_worker_that_raises_is_a_worker_that_did_not_report(tmp_path):
    h = Harness(tmp_path, [plan("setlist"), final("Failed.")], [])
    h.supervisor._make_worker = lambda *_: (_ for _ in ()).throw(RuntimeError("boom"))
    result = h.run("Top songs?")
    assert result.status == "stuck"
    assert "setlist: failed (the worker stopped (RuntimeError))" in json.dumps(
        h.model.calls[-1][0]
    )


# --- run budget ---------------------------------------------------------------------


def test_workers_share_one_budget(tmp_path):
    h = Harness(tmp_path, *full(SETLIST_STEPS, LISTENING_STEPS, SAVE_STEPS))
    h.run()
    assert h.workers_built == [("setlist", 18), ("listening", 14), ("playlist", 12)]


def test_exhausted_budget_stops_the_run_without_starting_more_workers(tmp_path):
    messages, reports = script(SETLIST_STEPS)
    h = Harness(tmp_path, [FULL, *messages, final("Out.")], reports, total_steps=4)
    result = h.run()
    assert result.status == "budget_exceeded"
    assert [name for name, _ in h.workers_built] == ["setlist"]


def test_budget_exhausted_inside_a_worker(tmp_path):
    h = Harness(tmp_path, [FULL, SEARCH, final("Out.")], [GOOD], total_steps=1)
    assert h.run().status == "budget_exceeded"


def test_continuing_after_the_limit_skips_finished_workers(tmp_path):
    first, first_reports = script(SETLIST_STEPS)
    second, second_reports = script(LISTENING_STEPS, SAVE_STEPS)
    h = Harness(
        tmp_path,
        [FULL, *first, final("Out."), *second, final("Saved.")],
        [*first_reports, *second_reports],
        total_steps=8,
    )
    h.supervisor._total_steps = 4
    assert h.run().status == "budget_exceeded"
    h.supervisor._total_steps = 8
    result = h.run(
        "The user approved another bounded reasoning segment. Continue the same objective "
        "using progress already present in this session:\n" + REQUEST
    )
    assert result.status == "answered" and result.resumed
    assert [name for name, _ in h.workers_built] == list(WORKER_ORDER)


# --- messages -----------------------------------------------------------------------


def task(**changes):
    values = {
        "run_id": RUN_ID, "recipient": "setlist", "task": "Do it.", "request": "R",
        "step_budget": 3, **changes,
    }
    return WorkerTask(**values)


def report(**changes):
    values = {
        "run_id": RUN_ID, "sender": "listening", "status": "ok", "steps": 1,
        "model_calls": 1, "tool_calls": 1, "reflections": 0,
        "outcomes": [ToolOutcome(tool="get_listened_tracks", success=True, attempts=1)],
        **changes,
    }
    return WorkerReport(**values)


def test_messages_survive_the_boundary():
    assert receive(WorkerTask, send(task()), run_id=RUN_ID).task == "Do it."
    assert receive(WorkerReport, send(report()), run_id=RUN_ID).outcomes[0].success


def test_tool_outcomes_round_trip_to_observations():
    item = ToolObservation("get_listened_tracks", fail("input", "x"), 2, (0.5,), False, None)
    assert ToolOutcome.from_observation(item).to_observation() == item


@pytest.mark.parametrize(
    "change",
    [
        {"version": 2},
        {"recipient": "mallory"},
        {"recipient": "supervisor"},
        {"sender": "setlist"},
        {"extra": 1},
        {"step_budget": "3"},
        {"task": ""},
    ],
)
def test_malformed_tasks_are_rejected_on_receipt(change):
    body = {**json.loads(send(task())), **change}
    with pytest.raises(MessageError):
        receive(WorkerTask, json.dumps(body), run_id=RUN_ID)


def test_a_message_from_another_run_is_rejected():
    with pytest.raises(MessageError, match="another run"):
        receive(WorkerTask, send(task()), run_id="22222222-2222-4222-8222-222222222222")


def test_a_worker_cannot_report_a_tool_it_does_not_have():
    with pytest.raises(ValidationError):
        report(outcomes=[ToolOutcome(tool="create_playlist", success=True, attempts=1)])


def test_only_the_playlist_worker_may_be_allowed_to_write():
    with pytest.raises(ValidationError):
        task(may_write=True)


def test_non_portable_numbers_are_rejected_on_send():
    bad = report(
        outcomes=[
            ToolOutcome(
                tool="get_listened_tracks", success=True, attempts=1, data={"x": float("nan")}
            )
        ]
    )
    # Pydantic writes NaN as null, so the receiver never sees a non-portable number.
    assert "NaN" not in send(bad)


def test_rejected_message_is_logged_and_the_worker_counts_as_failed(tmp_path):
    with TraceWriter(tmp_path, "listener") as trace:
        messages, reports = script(SETLIST_STEPS)
        h = Harness(tmp_path, [plan("setlist"), *messages, final("Bad.")], reports, trace=trace)
        build = h.supervisor._work

        def forged(work):
            return build(work).model_copy(update={"sender": "listening"})

        h.supervisor._work = forged
        result = h.run("Top songs?")
    assert result.status == "stuck"
    assert [e["valid"] for e in events(trace, "agent_msg")][:2] == [True, False]


# --- checkpoints and resume ---------------------------------------------------------


def interrupted(tmp_path, trace=None):
    """Run until the playlist worker is killed; return the harness."""
    messages, reports = script(SETLIST_STEPS, LISTENING_STEPS)
    h = Harness(tmp_path, [FULL, *messages, MATCH, KeyboardInterrupt()], [*reports, GOOD],
                trace=trace)
    execute = h.executor.execute

    def fetch(tool, *rest):
        if tool == SETLIST_TOOL:
            h.store.save_mcp_result(
                tool, {"mbid": KD}, {**fixture_setlists(), "page": 1}
            )
        if tool == "get_listened_tracks":
            h.store.save_history(history())
        return execute(tool, *rest)

    h.executor.execute = fetch
    chat = h.model.chat

    def killable(messages, **kwargs):
        if h.model.messages and isinstance(h.model.messages[0], KeyboardInterrupt):
            h.model.messages.pop(0)
            raise KeyboardInterrupt
        return chat(messages, **kwargs)

    h.model.chat = killable
    with pytest.raises(KeyboardInterrupt):
        h.run()
    return h


def test_killed_run_keeps_its_finished_stages_in_a_private_file(tmp_path):
    h = interrupted(tmp_path)
    (path,) = h.files()
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert oct(path.parent.stat().st_mode & 0o777) == "0o700"
    saved = h.checkpoints.load(path.stem)
    assert set(saved.stages) == {"setlist", "listening"}
    assert saved.steps_used == 6 and saved.request == REQUEST


def test_resume_never_replays_a_finished_stage(tmp_path):
    first = interrupted(tmp_path)
    run_id = first.files()[0].stem
    messages, reports = script(SAVE_STEPS)
    with TraceWriter(tmp_path, "listener") as trace:
        h = Harness(
            tmp_path, [*messages, final("Saved.")], reports, trace=trace,
            resume=first.checkpoints.load(run_id),
        )
        result = h.run()
    assert result.status == "answered" and result.resumed
    assert [name for name, _ in h.workers_built] == ["playlist"]
    # No planner or router call, and the budget goes on from where it was.
    assert h.workers_built[0][1] == RUN_STEPS - 6
    assert events(trace, "resume")[0]["skipped"] == ["listening", "setlist"]
    assert {line["run_id"] for line in read(trace)} == {run_id}
    # The restored data is the data the first process fetched.
    assert h.store.setlist_pages == first.store.setlist_pages
    assert h.store.histories == first.store.histories
    # The answer still rests on the results of the finished stages.
    assert "rank_setlist_songs" in {item.tool_name for item in result.observations}
    assert h.files() == []


def test_resume_is_ignored_for_another_request(tmp_path):
    first = interrupted(tmp_path)
    saved = first.checkpoints.load(first.files()[0].stem)
    messages, reports = script(SETLIST_STEPS)
    h = Harness(
        tmp_path, [plan("setlist"), *messages, final("Other.")], reports, resume=saved
    )
    result = h.run("Top songs?")
    assert result.answer == "Other." and not result.resumed


def test_failed_stage_is_run_again_on_resume(tmp_path):
    h = Harness(tmp_path, *full(SETLIST_STEPS, LISTENING_STEPS, SAVE_STEPS[:2]))
    h.run()
    saved = h.checkpoints.load(h.files()[0].stem)
    assert set(saved.stages) == {"setlist", "listening"}


def test_draft_made_without_listening_is_redone_on_resume(tmp_path):
    h = Harness(tmp_path, *NO_LISTENING)
    h.run()
    assert set(h.checkpoints.load(h.files()[0].stem).stages) == {"setlist"}


def test_restored_store_recomputes_the_ranking(tmp_path):
    store = OpeningActStore()
    store.save_mcp_result(SETLIST_TOOL, {"mbid": KD}, {**fixture_setlists(), "page": 1})
    from encore.opening_act import rank_songs

    store.rankings[KD.casefold()] = rank_songs(store.recent_setlists(KD.casefold()), 10)
    copy = OpeningActStore()
    copy.restore(json.loads(json.dumps(store.snapshot())))
    assert copy.rankings == store.rankings and copy.setlist_pages == store.setlist_pages


def test_a_run_starts_with_an_empty_store(tmp_path):
    messages, reports = script(SETLIST_STEPS)
    h = Harness(tmp_path, [plan("setlist"), *messages, final()], reports)
    h.store.save_history(history())
    h.run("Top songs?")
    assert h.store.histories == []


def make(store, **changes):
    values = {
        "run_id": RUN_ID, "started_on": store.today(), "request": "R",
        "plan": SupervisorPlan(workers=["setlist"], tasks={"setlist": "t"}, save=False),
        **changes,
    }
    return Checkpoint(**values)


def test_checkpoint_load_refusals(tmp_path):
    clock = [datetime(2026, 12, 3, 12, tzinfo=timezone.utc)]
    store = CheckpointStore(tmp_path, "listener", now=lambda: clock[0])
    with pytest.raises(CheckpointError, match="UUID"):
        store.load("../../etc/passwd")
    with pytest.raises(CheckpointError, match="no saved run"):
        store.load(RUN_ID)
    store.save(make(store))
    assert store.load(RUN_ID).request == "R"
    with pytest.raises(CheckpointError, match="no saved run"):
        CheckpointStore(tmp_path, "someone else", now=lambda: clock[0]).load(RUN_ID)
    clock[0] += timedelta(days=1)
    with pytest.raises(CheckpointError, match="another day"):
        store.load(RUN_ID)
    next(tmp_path.rglob("*.json")).write_text('{"version": 9}')
    with pytest.raises(CheckpointError, match="could not be read"):
        store.load(RUN_ID)


def test_forget_deletes_only_that_users_runs(tmp_path):
    mine = CheckpointStore(tmp_path, "listener")
    other = CheckpointStore(tmp_path, "other")
    assert mine.forget_user() == 0
    mine.save(make(mine))
    other.save(make(other))
    assert mine.forget_user() == 1 and mine.forget_user() == 0
    assert other.load(RUN_ID).request == "R"


# --- composition --------------------------------------------------------------------


def test_cli_flags():
    assert parse_args(["online", "--chat", "--resume", RUN_ID]).resume == RUN_ID
    assert parse_args(["online", "--disable", "multiagent"]).disable == ["multiagent"]
    for bad in (
        ["online", "--resume", RUN_ID],
        ["online", "--chat", "--no-mcp", "--resume", RUN_ID],
        ["online", "--chat", "--disable", "multiagent", "--resume", RUN_ID],
    ):
        with pytest.raises(SystemExit):
            parse_args(bad)


def test_prompts_are_short_and_state_the_data_rule():
    assert set(WORKER_PROMPTS) == set(WORKER_ORDER)
    for path in (SUPERVISOR_PROMPT, *WORKER_PROMPTS.values()):
        text = path.read_text()
        assert len(text.split()) < 350
        assert "data" in text
