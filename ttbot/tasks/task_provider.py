"""TaskProvider: the source of ToonTasks the runner works through.

A provider hands the runner one :class:`~task_reader.Task` at a time.  The
runner polls in IDLE; when a task arrives it is stored on the runner and
surfaced in status (resolving a Task into mission legs is a separate wave-1
concern -- see task_resolver, owned by the task-pipeline agent).

Contract (:class:`TaskProvider`):
  * ``poll() -> Task | None`` - the next task to work on, or None.  Polling is
    idempotent: the same task keeps being returned until it is acked, so a
    provider never loses a task if the runner is busy when it first appears.
  * ``ack(task) -> None`` - the runner consumed ``task``; do not deliver it
    again (advance to the next one).
  * **A provider is always TRUTHY.**  Callers select one with
    ``provider or NullTaskProvider()`` (``MissionRunner.__init__`` does), so a
    provider that defines ``__len__`` and happens to be holding nothing is
    thrown away as if it had never been passed -- which is exactly what
    happened live on 2026-08-10, when a ``ScriptedTaskProvider`` that had not
    yet read its file was replaced by a Null one and the injected task replayed
    for the whole run.  Any provider with a ``__len__`` MUST therefore also
    define ``__bool__``; ``__len__`` means queue depth and nothing else.

Only trivial implementations live here.  The live End-key reader provider and
the scripted-JSON provider are the task-pipeline agent's files.

``task_reader`` is imported lazily / under TYPE_CHECKING only: constructing a
provider must not drag in cv2/PIL (and never paddle), so headless callers and
the dashboard stay light.
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ttbot.tasks.task_reader import Task


@runtime_checkable
class TaskProvider(Protocol):
    """Where the runner gets its next Task (see module docstring)."""

    def poll(self) -> "Optional[Task]":
        """Return the next task without consuming it, or None."""
        ...

    def ack(self, task: "Task") -> None:
        """Mark ``task`` consumed so it is not delivered again."""
        ...


class NullTaskProvider:
    """Never supplies a task (the default: the runner drives fixed missions)."""

    def poll(self) -> "Optional[Task]":
        return None

    def ack(self, task: "Task") -> None:
        return None


class StaticTaskProvider:
    """In-memory FIFO of pre-built Tasks, for tests and scripted runs.

    ``poll`` returns the head without removing it; ``ack`` drops the head
    (only if it matches, so a stale ack is a no-op).  ``add`` appends more.
    """

    def __init__(self, tasks: "Optional[list[Task]]" = None) -> None:
        self._queue: deque = deque(tasks or [])

    def add(self, task: "Task") -> None:
        self._queue.append(task)

    def poll(self) -> "Optional[Task]":
        return self._queue[0] if self._queue else None

    def ack(self, task: "Task") -> None:
        if self._queue and self._queue[0] is task:
            self._queue.popleft()

    def __bool__(self) -> bool:
        """Truthy however empty -- see the module docstring's contract note."""
        return True

    def __len__(self) -> int:
        return len(self._queue)
