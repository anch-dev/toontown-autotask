"""Integration contracts for the MissionRunner FSM (wave-2 seam).

This module is the shared vocabulary the recovery / watchdog / dashboard
agents code against.  It defines the small dataclasses and protocols that
cross the MissionRunner boundary and NOTHING that pulls a heavy dependency:
only the standard library plus ``ControlCommand`` from :mod:`navigation`
(networkx/numpy, already a test dependency).  In particular it never imports
torch, paddle, dxcam or the cog detector, so a wave-2 unit test can import
the contracts in isolation.

The pieces, and who uses them:

  * :class:`TickSnapshot` - the per-tick perception bundle MissionRunner
    hands to detectors and handlers (frame, pose-or-None, state, leg, time).
  * :class:`AnomalyKind` / :class:`AnomalyEvent` / :data:`ANOMALY_TARGET_STATE`
    - an anomaly detector reports one of these; the kind maps to the FSM
    state MissionRunner will switch into.
  * :class:`AnomalyDetector` - ``check(snapshot) -> AnomalyEvent | None``.
    MissionRunner polls every registered detector once per DRIVING tick.
  * :class:`HandlerResult` / :class:`StateHandler` / :class:`BaseStateHandler`
    - a recovery state's body is delegated to an injected handler whose
    ``step(snapshot) -> HandlerResult`` says "still busy" / "done, resume the
    leg" / "escalate to RESET".  Wave-2 subclasses :class:`BaseStateHandler`.
  * The default stub handlers (:class:`EscalateHandler`, :class:`NoOpHandler`,
    :class:`StopHandler`) implement the safe no-behavior fallbacks.
  * :class:`BotStatus` - the read-only snapshot the dashboard renders.

See INTEGRATION.md for the state diagram, the tick order, and the
file-ownership map.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional, Protocol, runtime_checkable

from navigation import ControlCommand, Point

if TYPE_CHECKING:  # import kept out of runtime: task_reader pulls cv2/PIL
    import numpy as np

    from task_reader import Task


# ---------------------------------------------------------------------------
# FSM state names (mirrored as MissionRunner class constants; duplicated here
# so a detector/handler module can name a target state without importing the
# runner and its heavy transitive dependencies).
# ---------------------------------------------------------------------------

IDLE = "IDLE"
ACQUIRING = "ACQUIRING"
DRIVING = "DRIVING"
ENTERING_TUNNEL = "ENTERING TUNNEL"
TRANSITION = "TRANSITION"
BATTLE = "BATTLE"
RECOVER_DOOR = "RECOVER DOOR"
RESET = "RESET"
# A PLANNED book teleport: the active leg carries a ``teleport_to`` shortcut and
# the runner drives the RESET handler to take it. No anomaly maps here and it is
# not a recovery state -- see MissionRunner.RETURNING.
RETURNING = "RETURNING"
DONE = "DONE"
FAILED = "FAILED"


# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------

class AnomalyKind(Enum):
    """Something the runner should react to, spotted while DRIVING."""

    BATTLE_ENTERED = "BATTLE_ENTERED"
    WRONG_INTERIOR = "WRONG_INTERIOR"
    STALLED = "STALLED"
    COORDS_LOST = "COORDS_LOST"
    LOW_LAFF = "LOW_LAFF"


# Which FSM state each anomaly drives the runner into.  LOW_LAFF resets and
# then parks in IDLE with controls off (handled by the RESET completion rule
# in MissionRunner, not by a second mapping here).
ANOMALY_TARGET_STATE: dict[AnomalyKind, str] = {
    AnomalyKind.BATTLE_ENTERED: BATTLE,
    AnomalyKind.WRONG_INTERIOR: RECOVER_DOOR,
    AnomalyKind.STALLED: RESET,
    AnomalyKind.COORDS_LOST: RESET,
    AnomalyKind.LOW_LAFF: RESET,
}


@dataclass(frozen=True)
class AnomalyEvent:
    """A detector's verdict for one tick.

    ``detail`` is a human-readable reason surfaced in status/telemetry;
    ``data`` is an additive free-form bag (e.g. a laff value or cog count)
    the target handler may consult.  Keep new well-known keys documented in
    INTEGRATION.md.
    """

    kind: AnomalyKind
    detail: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def target_state(self) -> str:
        return ANOMALY_TARGET_STATE[self.kind]


@dataclass
class TickSnapshot:
    """Everything a detector or handler plausibly needs for one tick.

    Additive-extensible: append new fields with defaults, never reorder or
    remove.  ``position``/``heading`` are None while coordinates are lost;
    ``frame`` is the RAW captured BGR frame (what the cog detector consumes)
    or None in headless tests.  ``leg_index``/``leg_description`` describe the
    leg the runner is currently servicing.
    """

    now: float
    state: str
    leg_index: int
    leg_description: str
    frame: "Optional[np.ndarray]" = None
    position: Optional[Point] = None
    heading: Optional[float] = None
    coordinates_ready: bool = False
    black_screen: bool = False
    battle: bool = False


@runtime_checkable
class AnomalyDetector(Protocol):
    """Poll hook: inspect a tick and optionally raise an anomaly.

    MissionRunner calls :meth:`check` once per DRIVING tick on every
    registered detector, in registration order, and acts on the first
    non-None event.  Detectors MUST be cheap and side-effect free; return
    None to stay silent.
    """

    def check(self, snapshot: TickSnapshot) -> Optional[AnomalyEvent]:
        ...


# ---------------------------------------------------------------------------
# State handlers (delegated bodies of BATTLE / RECOVER_DOOR / RESET)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HandlerResult:
    """What a state handler wants to happen after its ``step``.

    ``status`` is one of :data:`BUSY` / :data:`DONE` / :data:`ESCALATE`:
      * BUSY     - remain in the state; apply ``command`` (or ``hold_forward``
                   / ``release_keys``) this tick.
      * DONE     - the state finished successfully; MissionRunner resumes the
                   current leg (re-acquire + replan).  A RESET that reports
                   DONE parks the bot in IDLE with controls off instead.
      * ESCALATE - the state could not recover; MissionRunner escalates to
                   RESET (or to FAILED if it was already RESETTING).

    ``command`` lets a handler steer (e.g. door-recovery's 180 + walk
    forward); when None the runner falls back to ``release_keys`` /
    ``hold_forward``.

    ``reset_graph`` is consulted only on a RESET->DONE result: a
    return-to-playground handler (book_reset) sets it to the graphs.json key
    of the playground the toon landed in (e.g. ``"ttc"``).  MissionRunner then
    switches the active leg onto that graph before parking in IDLE, so a later
    resume localizes against the playground graph instead of the stale street
    graph (FM-10).  Leave it None to park in IDLE without swapping graphs (the
    safe fallback when the destination playground is unknown or ungraphed).

    ``reset_area`` (additive, 2026-07-24) is the human-readable name of the
    playground the reset landed in (e.g. ``"Toontown Central"``), read from the
    book's "You are in:" text.  It is the ground-truth CurrentArea name and is
    reported even when ``reset_graph`` is None (an ungraphed playground still
    has a known name), so the dashboard can show "area: <name> (ungraphed)"
    instead of lying about which graph the toon is standing in.
    """

    BUSY = "BUSY"
    DONE = "DONE"
    ESCALATE = "ESCALATE"

    status: str = BUSY
    release_keys: bool = True
    hold_forward: bool = False
    command: Optional[ControlCommand] = None
    detail: str = ""
    reset_graph: Optional[str] = None
    reset_area: Optional[str] = None

    @classmethod
    def busy(
        cls,
        *,
        release_keys: bool = True,
        hold_forward: bool = False,
        command: Optional[ControlCommand] = None,
        detail: str = "",
    ) -> "HandlerResult":
        return cls(cls.BUSY, release_keys, hold_forward, command, detail)

    @classmethod
    def done(
        cls,
        detail: str = "",
        *,
        reset_graph: Optional[str] = None,
        reset_area: Optional[str] = None,
    ) -> "HandlerResult":
        return cls(
            cls.DONE,
            release_keys=True,
            detail=detail,
            reset_graph=reset_graph,
            reset_area=reset_area,
        )

    @classmethod
    def escalate(cls, detail: str = "") -> "HandlerResult":
        return cls(cls.ESCALATE, release_keys=True, detail=detail)


@runtime_checkable
class StateHandler(Protocol):
    """The delegated body of a recovery state.

    Required: ``step(snapshot) -> HandlerResult``, called once per tick while
    the runner is in the handler's state.  Optional lifecycle hooks
    ``enter(snapshot)`` / ``exit(snapshot)`` are called on the transition in
    and out; :class:`BaseStateHandler` supplies no-op defaults so subclasses
    need only override ``step``.
    """

    def step(self, snapshot: TickSnapshot) -> HandlerResult:
        ...


class BaseStateHandler:
    """Convenience base with no-op ``enter``/``exit`` for wave-2 handlers."""

    def enter(self, snapshot: TickSnapshot) -> None:  # noqa: D401
        """Called once when the runner enters this handler's state."""

    def step(self, snapshot: TickSnapshot) -> HandlerResult:
        raise NotImplementedError

    def exit(self, snapshot: TickSnapshot) -> None:  # noqa: D401
        """Called once when the runner leaves this handler's state."""


class EscalateHandler(BaseStateHandler):
    """Default for BATTLE/RECOVER_DOOR: give up immediately -> RESET.

    A safe no-behavior stub: it never touches the game, it just asks the
    runner to escalate.  Wave-2 replaces it with a handler that actually
    fights / re-enters the door.
    """

    def step(self, snapshot: TickSnapshot) -> HandlerResult:
        return HandlerResult.escalate("no handler registered")


class NoOpHandler(BaseStateHandler):
    """Sit still with keys released forever (a benign hold; never resolves).

    Not a default anywhere by itself; offered for tests and for a handler
    that wants to freeze the bot without failing the mission.
    """

    def step(self, snapshot: TickSnapshot) -> HandlerResult:
        return HandlerResult.busy(release_keys=True)


class StopHandler(BaseStateHandler):
    """Default for RESET: 'just stop' -> the runner parks in IDLE (no keys).

    The real return-to-playground handler (book_reset-driven) replaces this.
    """

    def step(self, snapshot: TickSnapshot) -> HandlerResult:
        return HandlerResult.done("reset stub: stopping")


# Default handler used when a recovery state is entered with nothing
# registered for it.  BATTLE is deliberately ABSENT: with no registered
# battle handler MissionRunner keeps its built-in inline BATTLE behavior
# (release keys, wait for the battle to end) for backward compatibility.
DEFAULT_HANDLERS: dict[str, StateHandler] = {
    RECOVER_DOOR: EscalateHandler(),
    RESET: StopHandler(),
}


# ---------------------------------------------------------------------------
# Dashboard status
# ---------------------------------------------------------------------------

def summarize_task(task: "Optional[Task]") -> Optional[str]:
    """One-line human summary of a Task (duck-typed; None-safe)."""
    if task is None:
        return None
    kind = getattr(task, "kind", "") or "TASK"
    subject = (
        getattr(task, "cog", None)
        or getattr(task, "item", None)
        or getattr(task, "npc", None)
        or getattr(task, "summary", None)
    )
    count = getattr(task, "count", None)
    parts = [kind]
    if count:
        parts.append(str(count))
    if subject:
        parts.append(str(subject))
    return " ".join(parts)


@dataclass
class BotStatus:
    """Read-only snapshot for the dashboard (dashboard agent renders this).

    Additive-extensible.  Unknown-today fields are None: ``battle_info`` and
    ``laff`` are placeholders the battle-recovery and watchdog agents fill in
    once their readers exist.

    ``area_*`` (additive, 2026-07-24) mirror the runner's ground-truth
    :class:`CurrentArea` — where the toon *is*, decoupled from which mission leg
    is active: ``area_name`` (human-readable, e.g. "Toontown Central"),
    ``area_graph`` (graphs.json key or None when the area is ungraphed/unknown),
    ``area_source`` (how it was last established: "start"/"transition"/"reset"),
    and ``area_age`` (seconds since it was last established, or None).  The
    dashboard follows ``area_graph`` for the displayed graph and renders an
    "AREA:" status line from these fields.
    """

    state: str
    controls_enabled: bool
    task_summary: Optional[str] = None
    target_description: Optional[str] = None
    battle_info: Optional[str] = None
    laff: Optional[int] = None
    last_anomaly: Optional[str] = None
    leg_index: int = 0
    leg_count: int = 0
    leg_progress: Optional[float] = None
    area_name: Optional[str] = None
    area_graph: Optional[str] = None
    area_source: Optional[str] = None
    area_age: Optional[float] = None
