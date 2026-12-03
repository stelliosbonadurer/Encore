"""Supervisor-worker: plan a setlist request, run focused workers, write one answer.

The supervisor has no tools. One model call proposes a plan; code checks it, fixes the
order and runs the workers one at a time. Each worker is the ordinary agent loop with its
own prompt and tool set, stopped before its final answer. Code builds its report from the
tool results, so a worker cannot report a count it did not get from a tool.

Requests outside the plan's scope go to the single agent unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from typing import Any
from uuid import uuid4

import jsonschema

from encore.agent_loop import AgentLoop, AgentResult, TerminationStatus, ToolObservation
from encore.agent_messages import (
    LISTENED_TOOL,
    REQUIRED_WORKERS,
    SUPERVISOR,
    WORKER_ORDER,
    WORKER_TOOLS,
    WRITER,
    MessageError,
    RunError,
    ToolOutcome,
    WorkerReport,
    WorkerTask,
    receive,
    send,
)
from encore.approval import WRITE_TOOL_NAMES
from encore.checkpoints import Checkpoint, CheckpointStore, SupervisorPlan
from encore.model_client import ModelClient
from encore.opening_act import FIT_TOOL, SETLIST_TOOL, OpeningActStore
from encore.reflexion import ReflectionLog
from encore.router import RouteDecision, active_domains
from encore.structured_output import parse_forced_arguments
from encore.tool_catalog import ToolSpec
from encore.tracing import TraceWriteError, TraceWriter, TracingModelClient

# One step budget for the whole run, shared by every worker.
RUN_STEPS = 18
MAX_PLAN_ATTEMPTS = 2
MAX_TASK_CHARS = 600

PLAN_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_plan",
        "description": "Choose the workers for this request and give each a task.",
        "parameters": {
            "type": "object",
            "properties": {
                "in_scope": {"type": "boolean"},
                # A worker is chosen by giving it a task; there is no second list that
                # could disagree with the tasks (F20).
                "setlist_task": {"type": "string"},
                "listening_task": {"type": "string"},
                "playlist_task": {"type": "string"},
                "save": {"type": "boolean"},
            },
            "required": [
                "in_scope",
                "setlist_task",
                "listening_task",
                "playlist_task",
                "save",
            ],
            "additionalProperties": False,
        },
    },
}
FORCE_PLAN = {"type": "function", "function": {"name": "submit_plan"}}

LISTENING_FAILED = (
    "Listening history could not be read. Call fit_warmup_playlist with exclude_days 0. "
    "Saving is not available."
)

EMPTY_STORE: dict[str, Any] = {"setlist_pages": {}, "rankings": {}, "histories": []}

# Builds one worker's loop for its name and step limit.
WorkerFactory = Callable[[str, int], AgentLoop]


@dataclass
class RunBudget:
    """The run's one step counter. Steps are charged after each worker."""

    total: int
    used: int = 0

    @property
    def left(self) -> int:
        return max(0, self.total - self.used)


@dataclass
class _Run:
    """The state of one run while it is executing."""

    run_id: str
    request: str
    plan: SupervisorPlan
    budget: RunBudget
    started_on: str
    reports: dict[str, WorkerReport] = field(default_factory=dict)
    # Stages that are finished for good; only these are saved.
    completed: set[str] = field(default_factory=set)
    forced: TerminationStatus | None = None
    resumed: bool = False
    model_calls: int = 0

    @property
    def listening_failed(self) -> bool:
        report = self.reports.get("listening")
        return report is not None and report.status == "failed"


def check_plan(arguments: dict[str, Any]) -> SupervisorPlan:
    """Turn the model's proposal into an accepted plan, or raise ValueError."""
    proposed = {
        name: arguments[f"{name}_task"].strip()[:MAX_TASK_CHARS] for name in WORKER_ORDER
    }
    tasks = {name: task for name, task in proposed.items() if task}
    chosen = set(tasks)
    if not chosen:
        raise ValueError("no worker was chosen")
    if "setlist" not in chosen:
        raise ValueError("every request in scope needs the setlist worker")
    if arguments["save"] and WRITER not in chosen:
        raise ValueError("saving needs the playlist worker")
    if WRITER in chosen and "listening" not in chosen:
        # The draft leaves out recent plays by default, so it always needs them.
        chosen.add("listening")
        tasks["listening"] = "Read what the user played from this artist in the last 14 days."
    workers = [name for name in WORKER_ORDER if name in chosen]
    return SupervisorPlan(workers=workers, tasks=tasks, save=arguments["save"])


def _declined(report: WorkerReport) -> bool:
    return any(item.approval_requested and not item.approved for item in report.outcomes)


def _saved(item: ToolOutcome) -> bool:
    """Say whether a write left the approved tracks in a playlist."""
    if item.tool not in WRITE_TOOL_NAMES or not item.success:
        return False
    data = item.data if isinstance(item.data, dict) else {}
    # A reused playlist with other tracks, or unchecked ones, saved nothing.
    return not data.get("reused") or data.get("tracks_match") is True


def goal_reached(worker: str, outcomes: list[ToolOutcome], *, may_write: bool) -> bool:
    """Say from tool results alone whether a worker did its job."""
    done = {item.tool for item in outcomes if item.success}
    if worker == "setlist":
        return SETLIST_TOOL in done
    if worker == "listening":
        return LISTENED_TOOL in done
    if FIT_TOOL not in done:
        return False
    # A declined save is the user's decision, so the work is finished.
    return (
        not may_write
        or any(_saved(item) for item in outcomes)
        or any(item.approval_requested and not item.approved for item in outcomes)
    )


class Supervisor:
    """Drop-in for ``AgentLoop`` that runs setlist requests with several agents."""

    def __init__(
        self,
        single: AgentLoop,
        make_worker: WorkerFactory,
        client: ModelClient,
        planner_prompt: str,
        store: OpeningActStore,
        checkpoints: CheckpointStore,
        specs: tuple[ToolSpec, ...],
        *,
        trace: TraceWriter | None = None,
        total_steps: int = RUN_STEPS,
        resume: Checkpoint | None = None,
        output: Callable[[str], None] = print,
    ) -> None:
        if total_steps < 1:
            raise ValueError("total_steps must be positive")
        self._single = single
        self._make_worker = make_worker
        self._client = TracingModelClient(client, trace) if trace is not None else client
        self._planner_prompt = planner_prompt.strip()
        self._store = store
        self._checkpoints = checkpoints
        self._specs = specs
        self._trace = trace
        self._total_steps = total_steps
        self._resume = resume
        self._output = output

    @property
    def max_steps(self) -> int:
        return self._total_steps

    def _write_trace(self, event: str, **fields: Any) -> None:
        if self._trace is not None:
            self._trace.write(event, **fields)

    def run(
        self,
        request: str,
        *,
        retrieved_memories: tuple[dict[str, Any], ...] = (),
        prior_conversation: tuple[dict[str, Any], ...] = (),
        request_id: str | None = None,
    ) -> AgentResult:
        """Run one request with workers, or hand it to the single agent."""
        if self._trace is not None:
            request_id = self._trace.start_request(request_id)
        resume, self._resume = self._resume, None
        # Continuing after the step limit repeats the request after a fixed sentence.
        if resume is not None and request.endswith(resume.request):
            with self._context(resume.run_id, SUPERVISOR):
                run = self._restore(resume)
                return self._execute(run, None, retrieved_memories, prior_conversation)

        run_id = str(uuid4())
        with self._context(run_id, SUPERVISOR):
            # Routing and planning belong to this run even if it ends up delegated.
            route = self._single.route(request, prior_conversation)
            plan, plan_calls = None, 0
            if "live" in route.domains and not route.used_fallback:
                if not AgentLoop._bulk_delete_forbidden(request):
                    plan, plan_calls = self._plan(request, prior_conversation)
            if plan is not None:
                self._write_trace(
                    "route",
                    domains=route.domains,
                    tools=route.tools,
                    used_fallback=route.used_fallback,
                )
                # A run uses only what it fetches itself.
                self._store.restore(EMPTY_STORE)
                run = _Run(
                    run_id,
                    request,
                    plan,
                    RunBudget(self._total_steps),
                    self._checkpoints.today(),
                    # The router call and the planner calls.
                    model_calls=1 + plan_calls,
                )
                return self._execute(run, route, retrieved_memories, prior_conversation)
        result = self._single.run(
            request,
            retrieved_memories=retrieved_memories,
            prior_conversation=prior_conversation,
            request_id=request_id,
            route=route,
        )
        return replace(result, model_calls=result.model_calls + 1 + plan_calls)

    def _context(self, run_id: str, agent: str) -> AbstractContextManager[None]:
        if self._trace is None:
            return nullcontext()
        return self._trace.agent_context(run_id, agent)

    # --- planning --------------------------------------------------------------------

    def _plan(
        self, request: str, prior_conversation: tuple[dict[str, Any], ...]
    ) -> tuple[SupervisorPlan | None, int]:
        """Propose and check a plan. None means: use the single agent."""
        messages = [
            {"role": "system", "content": self._planner_prompt},
            {
                "role": "user",
                "content": AgentLoop._routing_request(request, prior_conversation),
            },
        ]
        for attempt in range(1, MAX_PLAN_ATTEMPTS + 1):
            event: dict[str, Any] = {
                "attempt": attempt,
                "in_scope": None,
                "workers": None,
                "save": None,
            }
            try:
                response = self._client.chat(
                    messages,
                    tier="cheap",
                    tools=[PLAN_TOOL],
                    tool_choice=FORCE_PLAN,
                    max_tokens=600,
                )
                arguments = parse_forced_arguments(response.message, PLAN_TOOL)
                event["in_scope"] = arguments["in_scope"]
                event["save"] = arguments["save"]
                event["workers"] = [
                    name for name in WORKER_ORDER if arguments[f"{name}_task"].strip()
                ]
                if not arguments["in_scope"]:
                    self._write_trace("plan", **event, accepted=False, reason="out of scope")
                    return None, attempt
                plan = check_plan(arguments)
            except TraceWriteError:
                raise
            except (ValueError, jsonschema.ValidationError) as exc:
                reason = (
                    str(exc) if type(exc) is ValueError else "the plan did not fit its schema"
                )
                self._write_trace("plan", **event, accepted=False, reason=reason)
                messages.append(
                    {"role": "user", "content": f"The plan was rejected: {reason}. Try again."}
                )
                continue
            except Exception as exc:
                # A provider failure; the single agent can still try.
                self._write_trace(
                    "plan", **event, accepted=False, reason=type(exc).__name__
                )
                return None, attempt
            event["workers"] = plan.workers
            self._write_trace("plan", **event, accepted=True, reason=None)
            return plan, attempt
        return None, MAX_PLAN_ATTEMPTS

    # --- running ---------------------------------------------------------------------

    def _execute(
        self,
        run: _Run,
        route: RouteDecision | None,
        retrieved_memories: tuple[dict[str, Any], ...],
        prior_conversation: tuple[dict[str, Any], ...],
    ) -> AgentResult:
        self._output(f"[run] {run.run_id}: " + " -> ".join(run.plan.workers))
        if not run.resumed:
            self._save(run, stage=None)
        for worker in run.plan.workers:
            if worker in run.completed:
                continue
            if run.budget.left == 0:
                run.forced = "budget_exceeded"
                break
            report = self._run_worker(run, worker)
            run.reports[worker] = report
            run.budget.used += report.steps
            run.model_calls += report.model_calls
            if not self._after_worker(run, worker, report):
                break
        return self._synthesize(run, route, retrieved_memories, prior_conversation)

    def _after_worker(self, run: _Run, worker: str, report: WorkerReport) -> bool:
        """Apply the fault-tolerance policy. False ends the run."""
        if report.stopped == "policy_halt":
            run.forced = "policy_halt"
            return False
        if report.status == "ok":
            # A draft made without listening data is not final: a resume redoes it.
            if not (worker == WRITER and run.listening_failed):
                run.completed.add(worker)
                self._save(run, stage=worker)
            if _declined(report):
                run.forced = "stuck"
                return False
            return True
        if report.stopped == "budget_exceeded":
            run.forced = "budget_exceeded"
            return False
        if worker in REQUIRED_WORKERS:
            run.forced = "stuck"
            error = RunError(
                run_id=run.run_id,
                agent=worker,
                detail=report.error or "the worker did not finish its task",
            )
            self._trace_message(error, valid=True, error=error.detail, status=error.code)
            self._output(f"[run] required agent failed: {worker}. {error.detail}")
            return False
        self._trace_message(
            report, valid=True, error="optional agent failed; continuing without it"
        )
        return True

    def _run_worker(self, run: _Run, worker: str) -> WorkerReport:
        """Send one task, run the worker, and receive its report.

        Workers get no past-session memories, so they cannot use one as evidence.
        """
        may_write = worker == WRITER and run.plan.save and not run.listening_failed
        notes = [LISTENING_FAILED] if worker == WRITER and run.listening_failed else []
        if worker == WRITER and not may_write and not notes:
            notes.append("Do not save anything. The draft is the result.")
        try:
            task = self._deliver(
                WorkerTask,
                WorkerTask(
                    run_id=run.run_id,
                    recipient=worker,
                    task=run.plan.tasks[worker],
                    request=run.request,
                    artist_mbids=sorted(self._store.setlist_pages),
                    notes=notes,
                    step_budget=run.budget.left,
                    may_write=may_write,
                ),
                run.run_id,
            )
            outcome = self._work(task)
            return self._deliver(WorkerReport, outcome, run.run_id)
        except TraceWriteError:
            raise
        except MessageError as exc:
            error = str(exc)
        except Exception as exc:
            # A worker that raises is a worker that did not report.
            error = f"the worker stopped ({type(exc).__name__})"
        return WorkerReport(
            run_id=run.run_id,
            sender=worker,
            status="failed",
            outcomes=[],
            steps=0,
            model_calls=0,
            tool_calls=0,
            reflections=0,
            error=error,
        )

    def _work(self, task: WorkerTask) -> WorkerReport:
        """Run one worker's loop and build its report from the tool results."""
        worker = task.recipient
        allowed = WORKER_TOOLS[worker]
        if not task.may_write:
            allowed = allowed - WRITE_TOOL_NAMES
        specs = tuple(spec for spec in self._specs if spec.name in allowed)
        with self._context(task.run_id, worker):
            result = self._make_worker(worker, task.step_budget).run(
                self._task_text(task),
                # A worker's events keep the request they belong to.
                request_id=None if self._trace is None else self._trace.request_id,
                route=RouteDecision(active_domains(specs), specs=specs),
                action_only=True,
            )
        outcomes = [ToolOutcome.from_observation(item) for item in result.observations]
        reached = goal_reached(worker, outcomes, may_write=task.may_write)
        last_error = next(
            (item.error for item in reversed(outcomes) if not item.success), None
        )
        return WorkerReport(
            run_id=task.run_id,
            sender=worker,
            status="ok" if reached else "failed",
            outcomes=outcomes,
            steps=result.steps,
            model_calls=result.model_calls,
            tool_calls=result.tool_calls,
            reflections=result.reflections,
            stopped=result.status if result.status != "answered" else None,
            error=None if reached else last_error or "no tool result reached the goal",
        )

    @staticmethod
    def _task_text(task: WorkerTask) -> str:
        lines = [f"Task: {task.task}"]
        if task.artist_mbids:
            lines.append("Artist MBIDs with fetched setlists: " + ", ".join(task.artist_mbids))
        lines += [f"Note: {note}" for note in task.notes]
        if task.recipient == WRITER and task.may_write:
            lines.append("Note: the user asked to save the playlist.")
        lines.append(f"The user's full request, for context: {task.request}")
        return "\n".join(lines)

    def _deliver(self, kind: type[Any], message: Any, run_id: str) -> Any:
        """Pass one message across an agent boundary, checked on both sides."""
        try:
            received = receive(kind, send(message), run_id=run_id)
        except MessageError as exc:
            self._trace_message(message, valid=False, error=str(exc))
            raise
        self._trace_message(
            received,
            valid=True,
            status=getattr(received, "status", None),
            steps=getattr(received, "steps", None),
            error=getattr(received, "error", None),
        )
        return received

    def _trace_message(self, message: Any, *, valid: bool, **fields: Any) -> None:
        self._write_trace(
            "agent_msg",
            kind=message.kind,
            sender=message.sender,
            recipient=message.recipient,
            message_id=message.message_id,
            valid=valid,
            **fields,
        )

    # --- checkpoints -----------------------------------------------------------------

    def _save(self, run: _Run, *, stage: str | None) -> None:
        steps = sum(run.reports[name].steps for name in run.completed)
        self._checkpoints.save(
            Checkpoint(
                run_id=run.run_id,
                started_on=run.started_on,
                request=run.request,
                plan=run.plan,
                stages={name: run.reports[name] for name in run.completed},
                steps_used=steps,
                store=self._store.snapshot(),
            )
        )
        self._write_trace(
            "checkpoint", stage=stage or "plan", operation="save", steps_used=steps
        )

    def _restore(self, saved: Checkpoint) -> _Run:
        self._store.restore(saved.store)
        self._write_trace(
            "resume", skipped=sorted(saved.stages), steps_used=saved.steps_used
        )
        return _Run(
            saved.run_id,
            saved.request,
            saved.plan,
            RunBudget(self._total_steps, saved.steps_used),
            saved.started_on,
            reports=dict(saved.stages),
            completed=set(saved.stages),
            resumed=True,
        )

    # --- synthesis -------------------------------------------------------------------

    def _synthesize(
        self,
        run: _Run,
        route: RouteDecision | None,
        retrieved_memories: tuple[dict[str, Any], ...],
        prior_conversation: tuple[dict[str, Any], ...],
    ) -> AgentResult:
        """Check that every expected worker reported, then write the answer."""
        statuses: list[str] = []
        for worker in run.plan.workers:
            report = run.reports.get(worker)
            if report is None:
                statuses.append(f"{worker}: did not run")
            elif report.status == "ok":
                statuses.append(f"{worker}: done")
            else:
                statuses.append(f"{worker}: failed ({report.error})")
        note = "Worker reports, from code: " + "; ".join(statuses) + "."
        if run.listening_failed:
            note += (
                " The user's listening history could not be read. Say so, and do not say "
                "what they have or have not played."
            )
            if WRITER in run.plan.workers:
                note += " The draft leaves nothing out for being recent; say so."
            if run.plan.save:
                note += " Saving was blocked for that reason; say that nothing was saved."
        observations: list[ToolObservation] = [
            item.to_observation()
            for worker in run.plan.workers
            if worker in run.reports
            for item in run.reports[worker].outcomes
        ]
        result = self._single.finish(
            run.request,
            route=route or RouteDecision(active_domains(self._specs), specs=self._specs),
            history=[{"role": "user", "content": run.request}],
            observations=observations,
            forced_status=run.forced,
            retrieved_memories=retrieved_memories,
            prior_conversation=prior_conversation,
            steps=run.budget.used,
            model_calls=run.model_calls,
            tool_calls=sum(report.tool_calls for report in run.reports.values()),
            # Workers keep their own notes; only the count is carried over.
            reflections=ReflectionLog(
                attempts=sum(report.reflections for report in run.reports.values())
            ),
            note=note,
            lower_confidence=run.listening_failed,
            agents=tuple(run.reports),
            resumed=run.resumed,
        )
        if run.completed >= set(run.plan.workers):
            # Nothing is left to resume, so the listening history need not stay on disk.
            self._checkpoints.delete(run.run_id)
            self._write_trace(
                "checkpoint", stage="run", operation="delete", steps_used=run.budget.used
            )
        else:
            self._output(f"[run] not finished. To continue today: --resume {run.run_id}")
            if run.forced == "budget_exceeded":
                # If the user approves another segment, it starts after the last
                # completed stage, with a new step budget.
                saved = self._checkpoints.load(run.run_id)
                self._resume = saved.model_copy(update={"steps_used": 0})
        return result
