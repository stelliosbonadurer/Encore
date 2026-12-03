"""Durable stage results of multi-agent runs, for ``--resume`` (Part 5.1).

One private JSON file per run, keyed by run ID and, inside it, by stage. A file holds
setlist data and the user's listening history, so it is deleted when its run completes,
and ``--forget`` deletes the rest. A run can be resumed only on the day it started:
later, its listening window would be old and its playlist title would carry another date.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from encore.agent_messages import WORKER_ORDER, WorkerName, WorkerReport


class CheckpointError(ValueError):
    """A run cannot be resumed; the message says why."""


class SupervisorPlan(BaseModel):
    """A plan that code has accepted."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    workers: list[WorkerName] = Field(min_length=1)
    tasks: dict[WorkerName, str]
    save: bool

    @model_validator(mode="after")
    def _in_order(self) -> SupervisorPlan:
        if self.workers != [name for name in WORKER_ORDER if name in self.workers]:
            raise ValueError("workers must be unique and in order")
        if set(self.tasks) != set(self.workers):
            raise ValueError("every worker needs a task")
        if "playlist" in self.workers and "setlist" not in self.workers:
            raise ValueError("playlist needs setlist")
        return self


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal[1] = 1
    run_id: str
    # The user's calendar date on which the run started.
    started_on: str
    request: str
    plan: SupervisorPlan
    # Completed stages only. A completed stage is never run again.
    stages: dict[WorkerName, WorkerReport] = Field(default_factory=dict)
    # Steps used by the completed stages; the run budget continues from here.
    steps_used: int = 0
    store: dict[str, Any] = Field(default_factory=dict)


def local_date(now: datetime) -> str:
    return now.astimezone().date().isoformat()


class CheckpointStore:
    def __init__(
        self, root: Path, user_id: str, *, now: Callable[[], datetime] = datetime.now
    ) -> None:
        if not user_id.strip():
            raise ValueError("user_id must not be empty")
        key = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16]
        self._directory = Path(root) / key
        self._now = now

    def today(self) -> str:
        return local_date(self._now())

    def _path(self, run_id: str) -> Path:
        # A parsed UUID cannot contain a path.
        return self._directory / f"{UUID(run_id)}.json"

    def save(self, checkpoint: Checkpoint) -> None:
        """Replace the run's file in one step, so a crash leaves the old one."""
        for directory in (self._directory.parent, self._directory):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self._path(checkpoint.run_id)
        temporary = path.with_suffix(".tmp")
        temporary.unlink(missing_ok=True)
        descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(checkpoint.model_dump_json())
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)

    def load(self, run_id: str) -> Checkpoint:
        try:
            path = self._path(run_id)
        except ValueError:
            raise CheckpointError("the run ID is not a UUID") from None
        try:
            checkpoint = Checkpoint.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise CheckpointError(
                "no saved run has that ID (a completed run keeps no checkpoint)"
            ) from None
        except (OSError, UnicodeDecodeError, ValidationError):
            raise CheckpointError("the saved run could not be read") from None
        if checkpoint.run_id != str(UUID(run_id)):
            raise CheckpointError("the saved run could not be read")
        if checkpoint.started_on != self.today():
            raise CheckpointError("the run started on another day; start it again")
        return checkpoint

    def delete(self, run_id: str) -> None:
        self._path(run_id).unlink(missing_ok=True)

    def forget_user(self) -> int:
        """Delete all of the user's saved runs and return how many there were."""
        count = 0
        for path in self._directory.glob("*"):
            path.unlink()
            count += path.suffix == ".json"
        return count
