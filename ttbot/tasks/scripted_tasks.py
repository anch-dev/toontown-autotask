"""Scripted task injection: a file-watching :class:`TaskProvider`.

``ScriptedTaskProvider`` watches a JSON file on disk.  When the file appears
(or its contents change), the tasks in it are parsed into
:class:`~task_reader.Task` objects and handed to the runner one at a time
through the :class:`~task_provider.TaskProvider` contract (``poll`` / ``ack``).
This is how a human (or a test) injects a task without the game running: drop
a JSON file at the watched path and the IDLE runner picks it up on its next
poll.

The JSON schema mirrors the ``Task`` / ``Location`` dataclasses.  ``task_to_json``
and ``task_from_json`` are exact round-trip helpers, so a task read live off the
End-key panel can be dumped to JSON and later re-injected verbatim (useful for
capturing a hard case and replaying it offline).

JSON schema
-----------
A file may hold any of:

* a single task object ``{ ... }``
* a list of task objects ``[ { ... }, ... ]``
* ``{"tasks": [ { ... }, ... ]}``

A task object (every field optional except ``kind``; omitted fields take the
``Task`` dataclass defaults)::

    {
      "kind": "DEFEAT_COG",          # VISIT | DEFEAT_COG | RECOVER |
                                     #   DEFEAT_BUILDING | COMPLETE
      "npc": null,
      "cog": "Bloodsucker",          # canonical cog / generic 'Cogs' / dept
      "item": null,
      "activity": null,           # RECOVER_ACTIVITY only ("Fishing")
      "summary": null,
      "count": 6,
      "min_level": null,           # cog LEVEL floor ("Level 5+ Cogs"); a
                                   #   floor only, there is no exact-level form
      "stories": null,
      "dept": null,                # cog TYPE: Sellbot|Cashbot|Lawbot|Bossbot,
                                   #   load-bearing only beside a GENERIC cog
                                   #   word (a department plural in `cog`, or a
                                   #   named cog, already says it)
      "progress": [2, 6],            # [n, m] or null
      "location": {                  # any subset; omitted -> defaults
        "building": null,
        "street": "Loopy Lane",
        "playground": null,
        "anywhere": false,
        "any_street": false,
        "any_neighborhood": false,
        "toon_hq": false
      },
      "slot": 1,
      "supported": true,
      "confidence": 1.0,
      "field_confidence": {},
      "raw_lines": [],
      "raw_fields": []               # list on disk; a set on the Task
    }

That field list is CLOSED and an unknown key is DROPPED -- a hand-written
``"level"`` or ``"type"`` parses without complaint and does nothing, which is
how a hunt gets injected meaning neither.  ``scenarios/
example_injected_task.json`` is the worked example of the two that were meant
(``min_level`` / ``dept``).  It is no longer dropped in SILENCE: every unknown
key is named on the console (``unknown_keys``), because a field that does
nothing and a field that does something look identical in a JSON file.  Keys
beginning with ``_`` are exempt and are the comment convention -- ``_about`` /
``_run`` in the shipped scenarios -- since JSON has no comments.

File lifecycle
--------------
* ``poll()`` (re)loads the file only when its mtime changes, then returns the
  head task WITHOUT consuming it (idempotent: the same task keeps coming back
  until acked, so a task is never lost while the runner is busy).
* ``ack(task)`` drops the head.  When the queue drains, the backing file is
  renamed to ``<path>.consumed`` (numbered if that already exists) so it is not
  reloaded; dropping a fresh file at the same path (new mtime) is picked up.
* A file that fails to parse is renamed to ``<path>.invalid`` and ``poll``
  returns None (a bad drop never wedges the provider).
* Rewriting the file (new mtime) while un-acked tasks remain REPLACES the
  queue with the new contents.

**THE RENAME IS A CONVENIENCE; MEMORY IS THE AUTHORITY.**  An acked task is
recorded in ``_RETIRED_BY_PATH`` and filtered out of every later load, so a
task served and acked can never be served again in the same run -- whether or
not the file was successfully renamed, and whether or not something touched its
mtime.  The record is per PATH and per PROCESS, not per provider object,
because a live run reads one file through two providers (the driving one and
the throwaway the picker lists with).  The rename only decides what the NEXT
run sees; ``forget_retired_tasks`` is the way back for a caller that means it.
That split exists because the old code had it exactly backwards: retirement
lived entirely in the rename, ``_quarantine`` returned None on ``OSError``
without a word, and the caller then cleared ``_loaded_mtime_ns`` regardless --
forcing a reload of the very file it had just failed to retire.  A failed
rename now keeps the loaded mtime pinned (nothing is re-read) and SAYS SO.

A provider is also **always truthy**, however empty its queue is; see
:meth:`ScriptedTaskProvider.__bool__`, which is the 2026-08-10 live bug.

Import discipline: ``task_reader`` (which drags in cv2/PIL) is imported lazily
inside the parsing helpers, so merely constructing the provider stays light and
never touches paddle/torch.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from ttbot.tasks.task_reader import Location, Task

# Location boolean flags with a default of False (emitted only when True).
_LOCATION_FLAGS = ("anywhere", "any_street", "any_neighborhood", "toon_hq")

# The CLOSED field lists, kept beside the readers that consume them so a schema
# change cannot leave the "you wrote a key that does nothing" check behind.
_TASK_FIELDS = frozenset({
    "kind", "npc", "cog", "item", "activity", "summary", "count", "min_level",
    "stories", "dept", "progress", "location", "slot", "supported",
    "confidence", "field_confidence", "raw_lines", "raw_fields",
})
_LOCATION_FIELDS = frozenset({"building", "street", "playground",
                              *_LOCATION_FLAGS})

# Tasks finished in THIS PROCESS, keyed on the resolved injection path.
#
# Process-wide rather than per-provider because a live run has TWO providers
# over one file and always has: `navigate_mission` builds a fresh throwaway
# `ScriptedTaskProvider` in `_json_tasks()` on every INIT survey purely to LIST
# the file for the picker, while a second, long-lived one drives and is the
# only one anybody acks.  A retirement the driving provider kept to itself
# would therefore be invisible to the thing that decides what to offer, and the
# card would go on being offered for as long as the file survived on disk --
# which is the failure this whole module was re-read for.  The run is the
# scope: a new process starts with nothing retired, which is what makes
# `<file>.consumed` (and renaming it back) still mean what it says.
_RETIRED_BY_PATH: "dict[Path, list[tuple]]" = {}


def forget_retired_tasks(path: "str | Path | None" = None) -> None:
    """Drop the retirement record (all of it, or one path's).

    For tests and for any caller that deliberately wants to re-serve a task it
    has already finished in this process.
    """
    if path is None:
        _RETIRED_BY_PATH.clear()
    else:
        _RETIRED_BY_PATH.pop(_retirement_key(path), None)


def _retirement_key(path: "str | Path") -> Path:
    try:
        return Path(path).resolve()
    except OSError:                       # pragma: no cover - defensive
        return Path(path).absolute()


def unknown_keys(data: Any, *, prefix: str = "") -> list[str]:
    """Keys in a task object that this module reads for nothing.

    The schema is closed and unknown keys are dropped, which is the right
    behaviour and a terrible thing to do quietly: ``"level": 3`` next to a
    ``count`` looks exactly like the ``min_level`` that was meant, and the
    injected hunt then carries no floor at all.  ``_``-prefixed keys are the
    comment convention (``_about`` / ``_run``) and are not reported.
    """
    if not isinstance(data, dict):
        return []
    out = [
        f"{prefix}{key}" for key in data
        if not str(key).startswith("_") and key not in _TASK_FIELDS
    ]
    location = data.get("location")
    if isinstance(location, dict):
        out += [
            f"{prefix}location.{key}" for key in location
            if not str(key).startswith("_") and key not in _LOCATION_FIELDS
        ]
    return sorted(out)


# ---------------------------------------------------------------------------
# Round-trip serialisation
# ---------------------------------------------------------------------------

def location_to_json(loc: "Location") -> dict[str, Any]:
    """Serialise a Location, omitting fields left at their default."""
    out: dict[str, Any] = {}
    for name in ("building", "street", "playground"):
        value = getattr(loc, name)
        if value is not None:
            out[name] = value
    for name in _LOCATION_FLAGS:
        if getattr(loc, name):
            out[name] = True
    return out


def location_from_json(data: dict[str, Any] | None) -> "Location":
    from ttbot.tasks.task_reader import Location
    data = data or {}
    return Location(
        building=data.get("building"),
        street=data.get("street"),
        playground=data.get("playground"),
        anywhere=bool(data.get("anywhere", False)),
        any_street=bool(data.get("any_street", False)),
        any_neighborhood=bool(data.get("any_neighborhood", False)),
        toon_hq=bool(data.get("toon_hq", False)),
    )


def task_to_json(task: "Task") -> dict[str, Any]:
    """Serialise a Task to a JSON-safe dict, omitting None / default fields.

    Round-trips exactly through :func:`task_from_json`.
    """
    out: dict[str, Any] = {"kind": task.kind}
    for name in ("npc", "cog", "item", "activity", "summary", "count",
                 "min_level", "stories", "dept", "slot"):
        value = getattr(task, name)
        if value is not None:
            out[name] = value
    if task.progress is not None:
        out["progress"] = [int(task.progress[0]), int(task.progress[1])]
    loc = location_to_json(task.location)
    if loc:
        out["location"] = loc
    if not task.supported:
        out["supported"] = False
    if task.confidence:
        out["confidence"] = float(task.confidence)
    if task.field_confidence:
        out["field_confidence"] = {k: float(v)
                                   for k, v in task.field_confidence.items()}
    if task.raw_lines:
        out["raw_lines"] = list(task.raw_lines)
    if task.raw_fields:
        out["raw_fields"] = sorted(task.raw_fields)
    return out


def task_from_json(data: dict[str, Any]) -> "Task":
    """Build a Task from a schema dict (see the module docstring)."""
    from ttbot.tasks.task_reader import Task
    if "kind" not in data:
        raise ValueError("injected task is missing required field 'kind'")
    progress = data.get("progress")
    if progress is not None:
        progress = (int(progress[0]), int(progress[1]))
    return Task(
        kind=str(data["kind"]),
        npc=data.get("npc"),
        cog=data.get("cog"),
        item=data.get("item"),
        activity=data.get("activity"),
        summary=data.get("summary"),
        count=data.get("count"),
        min_level=data.get("min_level"),
        stories=data.get("stories"),
        dept=data.get("dept"),
        progress=progress,
        location=location_from_json(data.get("location")),
        slot=data.get("slot"),
        supported=bool(data.get("supported", True)),
        confidence=float(data.get("confidence", 0.0)),
        field_confidence=dict(data.get("field_confidence", {}) or {}),
        raw_lines=list(data.get("raw_lines", []) or []),
        raw_fields=set(data.get("raw_fields", []) or []),
    )


def tasks_from_document(
    doc: Any, *, warn: Optional[Callable[[str], None]] = None
) -> "list[Task]":
    """Parse a whole injection document (object / list / {'tasks': [...]}).

    ``warn`` is an optional ``str -> None`` for anything survivable -- a
    document that parsed but is probably not what was meant.  It exists
    because ``navigate_mission`` ALREADY PASSES IT: the startup validation
    behind "a bad --inject-task path is invisible" calls
    ``tasks_from_document(doc, warn=...)``, so without the parameter EVERY
    ``--inject-task`` run died with a TypeError before it reached the game.
    Optional, so ``ScriptedTaskProvider._load`` and every existing test are
    unchanged.

    It reports the two things this function can honestly see, and they were
    written on two different branches, which is why both are here.  A document
    with **no ``tasks`` key** was read as a SINGLE task: legal -- it is the
    one-task shorthand -- and also exactly what a mistyped ``"task": [...]``
    looks like, which parses to one task with no recognised fields instead of
    the several that were meant.  And a task carrying **keys this schema does
    not read** (see :func:`unknown_keys`), one call per task; those parse
    either way, which is the whole problem with them.
    """
    if isinstance(doc, dict) and "tasks" in doc:
        entries = doc["tasks"]
    elif isinstance(doc, list):
        entries = doc
    else:
        entries = [doc]
        if warn is not None and isinstance(doc, dict):
            warn("no 'tasks' key -- reading the whole document as ONE task "
                 f"(keys: {', '.join(sorted(map(str, doc))) or 'none'})")
    if not isinstance(entries, list):
        raise ValueError("injection document 'tasks' must be a list")
    if warn is not None:
        for index, entry in enumerate(entries):
            stray = unknown_keys(entry)
            if stray:
                warn(f"task {index}: unknown field(s) {', '.join(stray)} "
                     f"- ignored (see scripted_tasks' JSON schema)")
    return [task_from_json(entry) for entry in entries]


# ---------------------------------------------------------------------------
# File-watching provider
# ---------------------------------------------------------------------------

class ScriptedTaskProvider:
    """A :class:`TaskProvider` that reads injected tasks from a JSON file.

    See the module docstring for the file lifecycle and JSON schema.
    """

    def __init__(self, path: str | Path,
                 log: Callable[..., None] = print) -> None:
        self.path = Path(path)
        self.log = log
        self._queue: "deque[Task]" = deque()
        self._loaded_mtime_ns: int | None = None
        # Identity of every task SERVED and acked for this path in this run --
        # process-wide (see _RETIRED_BY_PATH), because the picker reads the
        # same file through a provider of its own.
        self._retired: "list[tuple]" = _RETIRED_BY_PATH.setdefault(
            _retirement_key(path), []
        )
        # Why the last _quarantine returned None: None = there was nothing to
        # move, a string = the rename raised and this is what it said.
        self._quarantine_error: str | None = None

    def __bool__(self) -> bool:
        """A provider is a provider even with nothing queued yet.

        **This is the whole of the 2026-08-10 "an injected task replays for
        ever" bug and it is worth being specific.**  ``MissionRunner.__init__``
        stores its provider as ``task_provider or NullTaskProvider()``, and a
        freshly constructed ``ScriptedTaskProvider`` has an EMPTY queue -- the
        file is not read until the first ``poll()`` -- so ``__len__`` returned
        0, the ``or`` took it for "no provider given", and the runner silently
        drove the whole run against a ``NullTaskProvider``.

        Nothing then ever polled the injected file, so this provider's queue
        stayed empty for the run; ``ack`` (which the executor DOES call on the
        real provider) hit its empty-queue guard and did nothing at all -- no
        pop, no rename, not one word on the console -- while the picker kept
        re-reading the untouched file through a second, throwaway provider and
        offering the same card, lap after lap.

        So truthiness must describe *what this object is*, never how much work
        it happens to be holding.  ``__len__`` stays as the queue depth, which
        is what its callers actually want.
        """
        return True

    # -- internal ----------------------------------------------------------
    def _current_mtime_ns(self) -> int | None:
        try:
            return self.path.stat().st_mtime_ns
        except OSError:
            return None

    def _reload(self) -> None:
        """Re-read the backing file.  EVERY outcome says so on the console.

        A load that fails is the one thing an injected run cannot notice for
        itself: the queue simply stays empty, the picker offers the book's
        tasks instead, and the run looks like a normal one that ignored the
        flag -- which is exactly how a mistyped path reads (user, 2026-08-07:
        ``--inject-task inject_10_cogs_punchline.json`` for a file that lives
        in ``scenarios/``).  There is no such thing as a quiet miss here.
        """
        if not self.path.exists() and self._retired:
            # Absent because WE retired it, not because the path was wrong.
            # ``poll`` never reaches here (a missing file returns early), but
            # the picker's throwaway provider calls _reload directly on every
            # survey, and telling it "could not read" once per lap for the
            # rest of the run reads like a failure. It knows the difference
            # because the retirement record is per PATH, not per provider.
            self.log(f"inject: {self.path.name} was finished earlier this run "
                     "- nothing left to offer")
            self._queue.clear()
            self._loaded_mtime_ns = None
            return
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            tasks = tasks_from_document(
                doc, warn=lambda msg: self.log(f"inject: {self.path}: {msg}")
            )
        except (OSError, ValueError) as exc:
            moved = self._quarantine(".invalid", exc)
            if moved is not None:
                tail = f"; moved to {moved.name}"
            elif self._quarantine_error is not None:
                tail = (f"; AND could not move it aside "
                        f"({self._quarantine_error})")
            else:
                tail = ""
            self.log(f"inject: could not read {self.path} - {exc!r}{tail}")
            self._queue.clear()
            self._loaded_mtime_ns = None
            return
        # A task already acked in this run may not come back, however it got
        # here -- the file never renamed, an editor touching the mtime, a
        # deliberate re-drop of the same document. Retirement is remembered,
        # not inferred from the filesystem.
        fresh = [task for task in tasks if not self._is_retired(task)]
        self._queue = deque(fresh)
        self._loaded_mtime_ns = self._current_mtime_ns()
        retired = len(tasks) - len(fresh)
        self.log(f"inject: loaded {len(fresh)} task(s) from {self.path}"
                 + (f" ({retired} already finished this run and were NOT "
                    "re-served)" if retired else ""))

    def _quarantine(self, suffix: str, reason: object | None = None) -> Path | None:
        """Rename the backing file out of the way (consumed / invalid).

        Returns the new path, or None -- and ``_quarantine_error`` is what
        separates the two ways of getting None: it stays None when there was
        simply nothing to move, and carries the exception when the rename was
        REFUSED (a file held open, a read-only directory).  Callers must say
        which happened; a silent failure here is what let an injected task
        replay for a whole live run.
        """
        self._quarantine_error = None
        if not self.path.exists():
            return None
        target = self.path.with_name(self.path.name + suffix)
        counter = 1
        while target.exists():
            target = self.path.with_name(f"{self.path.name}{suffix}.{counter}")
            counter += 1
        try:
            self.path.replace(target)
        except OSError as exc:
            self._quarantine_error = repr(exc)
            return None
        return target

    # Fields that NAME an injected task, as opposed to describing how well it
    # was read. Confidence / raw_lines / raw_fields are deliberately absent:
    # the acked instance has usually been rebuilt by the picker round trip and
    # carries different ones (the same reason _same_task exists).
    _IDENTITY_FIELDS = ("kind", "location", "npc", "cog", "item", "activity",
                        "count", "min_level", "dept")

    @classmethod
    def _signature(cls, task: "Task") -> tuple:
        return tuple(getattr(task, name, None) for name in cls._IDENTITY_FIELDS)

    def _is_retired(self, task: "Task") -> bool:
        signature = self._signature(task)
        return any(signature == known for known in self._retired)

    def _retire_file(self) -> None:
        """The queue has drained: put the backing file beyond reload.

        Never fatal and never silent.  A successful rename clears the loaded
        mtime, which is what lets a genuinely FRESH drop at the same path be
        picked up.  A failed one deliberately does NOT: re-reading a file we
        could not retire is precisely the infinite replay this method exists
        to end, and ``_retired`` has the task recorded anyway, so the reload
        would serve nothing.
        """
        if not self.path.exists():
            # Already gone -- a hand-edit, or a previous retire. Nothing owed.
            self._loaded_mtime_ns = None
            return
        moved = self._quarantine(".consumed")
        if moved is not None:
            self.log(f"inject: {self.path.name} is finished - renamed to "
                     f"{moved.name} (rename it back to run it again)")
            self._loaded_mtime_ns = None
            return
        self.log(
            f"inject: {self.path.name} is finished but could NOT be renamed "
            f"({self._quarantine_error or 'unknown error'}); it stays on disk "
            "and will not be served again this run - delete or edit it before "
            "the next run"
        )

    # -- TaskProvider ------------------------------------------------------
    def poll(self) -> "Optional[Task]":
        mtime = self._current_mtime_ns()
        if mtime is None:
            # File not present: keep serving whatever is still queued (a file
            # consumed down to a partial queue lives on in memory).
            return self._queue[0] if self._queue else None
        if mtime != self._loaded_mtime_ns:
            self._reload()
        return self._queue[0] if self._queue else None

    @staticmethod
    def _same_task(left: "Task", right: "Task") -> bool:
        """Is this the same injected task, allowing for a rebuilt instance?

        Identity and ``==`` both fail across a reload or a dashboard round
        trip: the option the picker started was rebuilt by
        ``tasks_from_document`` (or carries a confidence the original did
        not), so the acked object is a different one describing the same job.
        Kind plus destination is what actually names an injected task.
        """
        if left is right or left == right:
            return True
        if getattr(left, "kind", None) != getattr(right, "kind", None):
            return False
        return getattr(left, "location", None) == getattr(right, "location", None)

    def ack(self, task: "Task") -> None:
        """Consume the acked task.  The queue ALWAYS advances.

        The old version popped only on ``is`` or ``==`` against the head and
        silently did nothing otherwise, which is how an injected VISIT looped:
        the executor completed it, the ack matched nothing, the file was never
        retired, and the next INIT survey offered the very same task again --
        three times, until ``--auto``'s repeat guard stood the run down.  A
        provider that cannot be told a task is finished is a provider that can
        only ever serve one task.

        So: match the head, else match anywhere in the queue, else pop the
        head if the KIND at least agrees -- a rebuilt instance of the same
        kind of job is the case that was looping.  A task of a different kind
        entirely is still a no-op, which is the older guarantee and worth
        keeping: that one really is a foreign ack.

        **Every no-op says so.**  An ack this provider cannot act on used to
        return in silence, and on 2026-08-10 that silence WAS the bug: the
        runner had been handed a ``NullTaskProvider`` instead of this one (see
        ``__bool__``), so the queue was empty, every ack fell straight out of
        the guard below, and an injected VISIT ran three times without one
        line of console to say the provider had never been asked for it.
        """
        if not self._queue:
            self.log(
                f"inject: ack of {getattr(task, 'kind', '?')} with an empty "
                f"queue - {self.path.name} was never served by this provider, "
                "so there is nothing to retire"
            )
            return
        if self._same_task(self._queue[0], task):
            done = self._queue.popleft()
        else:
            for index, queued in enumerate(self._queue):
                if self._same_task(queued, task):
                    done = queued
                    del self._queue[index]
                    break
            else:
                head = self._queue[0]
                if getattr(head, "kind", None) == getattr(task, "kind", None):
                    done = self._queue.popleft()
                else:
                    self.log(
                        f"inject: ack of {getattr(task, 'kind', '?')} matches "
                        f"nothing queued (head is "
                        f"{getattr(head, 'kind', '?')}) - ignored"
                    )
                    return
        # Remember what was SERVED, not what was handed back: the ack may be a
        # rebuilt instance, and the kind-only fallback above can pop a head the
        # acked object only loosely resembles.
        self._retired.append(self._signature(done))
        if not self._queue:
            self._retire_file()

    def pending(self) -> "list[Task]":
        """Every un-acked task, without consuming any (dashboard listing).

        ``poll`` only ever exposes the head; INIT needs the whole file so each
        injected task can be offered in the dropdown.
        """
        return list(self._queue)

    def __len__(self) -> int:
        return len(self._queue)
