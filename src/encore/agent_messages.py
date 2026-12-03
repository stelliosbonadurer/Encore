"""Typed, versioned messages between the supervisor and its workers (Part 5.1).

Every message is checked when it is sent and again when it is received. The topology is
fixed here: the supervisor sends tasks to workers, and workers report only to it.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Literal, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from encore.agent_loop import ToolObservation
from encore.approval import WRITE_TOOL_NAMES
from encore.contracts import ToolResult
from encore.opening_act import FIT_TOOL, MATCH_TOOL, RANK_TOOL, SETLIST_TOOL

MESSAGE_VERSION = 1
SUPERVISOR = "supervisor"
WorkerName = Literal["setlist", "listening", "playlist"]
# Canonical order: the playlist worker needs the data the first two collect.
WORKER_ORDER: tuple[WorkerName, ...] = ("setlist", "listening", "playlist")
LISTENED_TOOL = "get_listened_tracks"

# Each worker's whole tool set. Only the playlist worker can propose a write.
WORKER_TOOLS: dict[str, frozenset[str]] = {
    "setlist": frozenset({"setlist_search_artists", SETLIST_TOOL, RANK_TOOL}),
    "listening": frozenset({LISTENED_TOOL}),
    "playlist": frozenset(
        {
            MATCH_TOOL,
            FIT_TOOL,
            "verify_recordings",
            "find_playlists",
            "create_playlist",
            "add_playlist_items",
        }
    ),
}
WRITER: WorkerName = "playlist"
assert all(
    name == WRITER or not tools & WRITE_TOOL_NAMES for name, tools in WORKER_TOOLS.items()
)

# The fault-tolerance policy: a required agent's failure ends the run, an optional one's
# gives a partial result and a logged error.
REQUIRED_WORKERS: frozenset[str] = frozenset({"setlist", "playlist"})


class MessageError(ValueError):
    """A message was rejected at an agent boundary."""


class _Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    version: Literal[1] = MESSAGE_VERSION
    run_id: str = Field(pattern=r"^[0-9a-f-]{36}$")
    message_id: str = Field(
        default_factory=lambda: str(uuid4()), pattern=r"^[0-9a-f-]{36}$"
    )


class WorkerTask(_Message):
    """Supervisor to one worker."""

    kind: Literal["task"] = "task"
    sender: Literal["supervisor"] = SUPERVISOR
    recipient: WorkerName
    task: str = Field(min_length=1, max_length=600)
    request: str = Field(min_length=1)
    # Artists whose setlists were fetched; code-owned, for later workers.
    artist_mbids: list[str] = Field(default_factory=list)
    # Code-written constraints, such as a failed optional worker.
    notes: list[str] = Field(default_factory=list)
    step_budget: int = Field(ge=1)
    may_write: bool = False

    @model_validator(mode="after")
    def _only_the_writer_may_write(self) -> WorkerTask:
        if self.may_write and self.recipient != WRITER:
            raise ValueError("only the playlist worker may write")
        return self


class ToolOutcome(BaseModel):
    """One tool result, exactly as the executor returned it."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    tool: str
    success: bool
    data: Any = None
    error: str | None = None
    error_category: Literal["input", "resource", "transient", "fatal"] | None = None
    attempts: int
    retry_delays_s: list[float] = Field(default_factory=list)
    approval_requested: bool = False
    approved: bool | None = None

    @classmethod
    def from_observation(cls, item: ToolObservation) -> ToolOutcome:
        return cls(
            tool=item.tool_name,
            **asdict(item.result),
            attempts=item.attempts,
            retry_delays_s=list(item.retry_delays_s),
            approval_requested=item.approval_requested,
            approved=item.approved,
        )

    def to_observation(self) -> ToolObservation:
        result = ToolResult(self.success, self.data, self.error, self.error_category)
        return ToolObservation(
            self.tool,
            result,
            self.attempts,
            tuple(self.retry_delays_s),
            self.approval_requested,
            self.approved,
        )


class WorkerReport(_Message):
    """One worker to the supervisor. Code builds it from the tool results."""

    kind: Literal["report"] = "report"
    sender: WorkerName
    recipient: Literal["supervisor"] = SUPERVISOR
    status: Literal["ok", "failed"]
    outcomes: list[ToolOutcome]
    steps: int = Field(ge=0)
    model_calls: int = Field(ge=0)
    tool_calls: int = Field(ge=0)
    reflections: int = Field(ge=0)
    # The status that stopped the worker's loop, if one did.
    stopped: Literal["stuck", "policy_halt", "budget_exceeded"] | None = None
    error: str | None = None

    @model_validator(mode="after")
    def _only_its_own_tools(self) -> WorkerReport:
        foreign = {item.tool for item in self.outcomes} - WORKER_TOOLS[self.sender]
        if foreign:
            raise ValueError(f"{self.sender} reported tools it does not have")
        return self


class RunError(_Message):
    """The structured error that ends a run when a required agent fails."""

    kind: Literal["error"] = "error"
    sender: Literal["supervisor"] = SUPERVISOR
    recipient: Literal["user"] = "user"
    agent: WorkerName
    code: Literal["required_agent_failed"] = "required_agent_failed"
    detail: str


MessageT = TypeVar("MessageT", bound=_Message)


def send(message: _Message) -> str:
    """Check a message and return it as JSON text."""
    try:
        text = message.model_dump_json()
        type(message).model_validate_json(text)
    except (ValidationError, ValueError, TypeError) as exc:
        raise MessageError(f"invalid outgoing message ({type(exc).__name__})") from exc
    return text


def receive(kind: type[MessageT], text: str, *, run_id: str) -> MessageT:
    """Check received text and return the typed message."""
    try:
        message = kind.model_validate_json(text)
    except ValidationError as exc:
        # The location only, never the received value.
        where = ".".join(str(part) for part in exc.errors()[0]["loc"]) or "top level"
        raise MessageError(f"malformed {kind.__name__} at {where}") from exc
    if message.run_id != run_id:
        raise MessageError(f"{kind.__name__} belongs to another run")
    return message
