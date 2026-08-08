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
from math import cos, pi
from typing import TYPE_CHECKING, Any, Optional, Protocol, runtime_checkable

from ttbot.navigation.navigation import ControlCommand, Point

if TYPE_CHECKING:  # import kept out of runtime: task_reader pulls cv2/PIL
    import numpy as np

    from ttbot.tasks.task_reader import Task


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
# The route planner refused the toon's position (it is further from the
# navigation graph than GraphPlanner.maximum_start_distance). Distinct from
# RESET because the cheap explanation -- a misread coordinate -- is testable
# in place, and only a position that survives the test deserves a teleport.
RECOVER_LOCALIZATION = "RECOVER LOCALIZATION"
# The laff dial has been below the floor for several reads. Distinct from RESET
# because a reset does not heal a toon: only TIME in a playground does, so the
# recovery is to stand still there (see laff_recovery, FM-34).
RECOVER_LAFF = "RECOVER LAFF"
# Route progress dried up while the coordinates kept reading -- the toon is
# wedged on street geometry. Distinct from RESET because the cheap answer is to
# WIGGLE OUT (jump + forward + a growing turn) where the toon stands, and the
# expensive one -- walking it back to the playground and re-planning the whole
# leg -- costs a minute of the run. See unstick_recovery; escalating is how the
# return-to-playground policy still gets its turn.
RECOVER_STUCK = "RECOVER STUCK"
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
    # The route planner rejected the toon's position as too far off-graph.
    # Carries ``distance``/``maximum``/``graph``/``error`` in ``data``.
    PLAN_FAILED = "PLAN_FAILED"


# Which FSM state each anomaly drives the runner into.  LOW_LAFF used to map
# straight to RESET; it now goes to RECOVER_LAFF, whose handler waits out the
# healing and escalates to that same RESET only when the toon is somewhere a
# playground teleport would actually help (FM-34).  STALLED went the same way
# and for the same reason: a wedged toon is usually one jump and a turn away
# from free, and the reset is the answer to the case where it is not.  With no
# handler registered the defaults below escalate immediately, which reproduces
# the old mapping for both -- the STALLED -> RESET behaviour every existing test
# asserts is what an unregistered RECOVER_STUCK still does.
#
# COORDS_LOST is the one that has NOT moved, and the reason is worth writing
# down because the case for moving it is strong.  On a STREET a lost lock is
# usually A WEDGE -- the pinned frames say so every time: the toon is jammed
# against a building and the camera has clipped *inside* the wall, so the F1
# thought bubble is off screen and the panel reads nothing (live 2026-08-05:
# four times in an hour on Silly Street, twice more on Punchline Place, always
# with the position frozen for the whole window).  StallDetector cannot fire
# there, because it needs poses and there are none, so the 10 s coords watchdog
# wins the race and spends ~40 s on a teleport plus a re-plan to fix what a jump
# and an arc fix in three (measured the same night: unstick freed the toon on
# all six STALLED entries, 3-6 rounds each).  Pointing this at RECOVER_STUCK
# would be safe on its own terms -- the ESCALATE is the same reset one handler
# later, and ``unstick_recovery`` degrades correctly with no pose at all, since
# ``_moved`` returns None without ``coordinates_ready``.
#
# What stopped it is the SUITE, not the runner: 21 tests use COORDS_LOST as
# their way IN to RESET, and it is the only anomaly that targets RESET, so
# rerouting it leaves no anomaly that reaches the state those tests are about.
# That is a redesign of how the suite enters RESET rather than a one-line
# mapping change, and it is a throughput fix, not a correctness one.  See
# FM-72 and CLAUDE.md "next steps" item 0.
ANOMALY_TARGET_STATE: dict[AnomalyKind, str] = {
    AnomalyKind.BATTLE_ENTERED: BATTLE,
    AnomalyKind.WRONG_INTERIOR: RECOVER_DOOR,
    AnomalyKind.STALLED: RECOVER_STUCK,
    AnomalyKind.COORDS_LOST: RESET,
    AnomalyKind.LOW_LAFF: RECOVER_LAFF,
    AnomalyKind.PLAN_FAILED: RECOVER_LOCALIZATION,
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


@dataclass(frozen=True)
class PlanFailure:
    """A route planner's refusal to plan from the toon's current position.

    Raised in the live loop as a ``ValueError`` out of ``GraphPlanner.plan``
    and reified here so it can cross the detector seam like any other
    observation.  The overwhelmingly common cause is the off-graph guard
    (``maximum_start_distance``): either the OCR misread the F1 panel, or the
    toon really has walked somewhere the graph does not cover.  Those want
    different answers, which is precisely why this is an anomaly and not an
    immediate failure.

    ``distance``/``maximum`` are the snap distance and the limit when the
    guard is what fired, else None (a graph with no edges, or no route to the
    target, also arrive here).  ``position`` is the pose the attempt used, so
    a handler can tell whether a later reading actually moved.
    """

    message: str
    graph: str
    leg_index: int
    position: Optional[Point] = None
    distance: Optional[float] = None
    maximum: Optional[float] = None

    @property
    def off_graph(self) -> bool:
        """True when the off-graph distance guard is what refused the plan."""
        return self.distance is not None and self.maximum is not None

    def describe(self) -> str:
        return f"cannot plan on {self.graph}: {self.message}"


@dataclass
class TickSnapshot:
    """Everything a detector or handler plausibly needs for one tick.

    Additive-extensible: append new fields with defaults, never reorder or
    remove.  ``position``/``heading`` are None while coordinates are lost;
    ``frame`` is the RAW captured BGR frame (what the cog detector consumes)
    or None in headless tests.  ``leg_index``/``leg_description`` describe the
    leg the runner is currently servicing.

    ``plan_failure`` (additive) is the route planner's refusal from the most
    recent attempt, or None when the last attempt succeeded / none was made.
    It is what makes an off-graph position detectable at this seam instead of
    only as an exception in the live loop -- see :class:`PlanFailure`.

    ``dead_reckoned`` (additive) says the pose was ESTIMATED from the keys the
    bot is holding rather than read off the screen (see :mod:`dead_reckoning`).
    ``coordinates_ready`` is True on those ticks on purpose -- the bridge
    exists so the run keeps driving -- so a detector that would draw a
    conclusion from the pose *moving* must consult this flag: a stuck toon
    reckons forward at full walking speed, and measured over the recordings
    that is where the estimate is wrong by tens of units (2026-07-28).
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
    plan_failure: "Optional[PlanFailure]" = None
    dead_reckoned: bool = False
    # ``CurrentArea.graph_key`` -- which graph the runner believes the toon is
    # standing in (None when the area is ungraphed or unknown).  Additive, and
    # a BELIEF rather than a reading: it is here so a handler can ask whether
    # what it just observed AGREES with it.  Wrong-door recovery is the case
    # it was added for -- a black screen is a door and a tunnel alike, and the
    # difference is whether the zone on the far side is still this one.
    area_graph: Optional[str] = None
    # WHERE THIS LEG IS DRIVING TO, in the zone's own coordinates -- the same
    # point the follower seeds its field at (``navigate_mission._target_point``,
    # so an extracted approach in preference to a hand-placed graph node).
    # Additive, and here for one question: a black screen is only the
    # transition the leg meant if the toon was standing at the leg's own
    # entrance when it happened (see :mod:`ttbot.mission.entry_check`).
    target_point: Optional[Point] = None
    # Does ARRIVING on this leg mean crossing into another zone?  The leg's own
    # ``drive_through`` flag rather than a sniff of its description: a detector
    # that has to parse "(drive through)" out of a string is one rename away
    # from silently exempting every tunnel leg there is.
    drive_through: bool = False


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
# Motor primitives
#
# The wiggle -- a forward pulse with a left/right sweep layered on -- is the
# bot's one way of asking the game "does anything change if I move a little?".
# It was written for FM-3 (a post-zone-entry camera leaves the F1 info bubble
# too big for the OCR ROI) and lives in MissionRunner, but the *shape* is not
# specific to that: any recovery that wants to disturb a stuck perception
# reading wants exactly this.  Both halves are pure functions of a clock, so a
# handler can emit the same motion without duplicating the duty cycle or
# holding wall-clock state of its own (see HandlerResult.wiggle_forward).
# ---------------------------------------------------------------------------

def wiggle_pulse(elapsed: float, *, on: float, off: float) -> bool:
    """True during the ON phase of an ``on``/``off`` duty cycle.

    ``elapsed`` is seconds since the wiggle became due (already past any
    start delay); negative means not yet due.  A non-positive period is
    treated as "always off" so a zeroed config cannot divide by zero.
    """
    if elapsed < 0:
        return False
    period = on + off
    if period <= 0:
        return False
    return (elapsed % period) < on


def sprint_tap(
    elapsed: float, *, tap: float, gap: float, hold: float, period: float
) -> bool:
    """True while forward should be DOWN for a sprint DOUBLE-TAP.

    The wiggle above asks "does anything change if I move?".  This asks the
    one specific question that clears FM-16: Toontown leaves the camera in its
    zoomed-out *sprinting* pose when a battle the toon was joining ends before
    it gets in, and the ONLY input that puts the camera back is a sprint --
    tap forward, release, hold forward.  A single long pulse is not a sprint,
    which is exactly why the FM-3 wiggle cannot cure it and the run walks the
    escalation ladder to a book reset instead.

    Expressed as a level function of the clock, like both wiggle primitives,
    so the caller holds no state: within each ``period`` the key is down for
    ``tap``, up for ``gap``, then down for ``hold``.  ``gap`` must span at
    least one tick or the two taps arrive as one press -- at 30 Hz (33 ms) the
    shipped 0.12 s is three ticks of margin.

    Measured live 2026-08-04 on a shifted camera: one double-tap took the
    coordinate bubble from 112x118 px at y=153 back to 182x178 at y=60 -- its
    calibrated geometry -- and the shipped OCR ROI went from 0 rows parsed to
    all 4.
    """
    if elapsed < 0 or period <= 0:
        return False
    phase = elapsed % period
    if phase < tap:
        return True
    return tap + gap <= phase < tap + gap + hold


def wiggle_sweep(now: float, *, period: float) -> int:
    """Left/right sweep direction for the forward pulse.

    The sign of ``cos(2*pi*now/period)``: +1 steers LEFT, -1 steers RIGHT
    (repo convention: positive = left).  It flips every ``period``/2 seconds,
    so the toon sweeps side to side instead of only lurching straight ahead.
    Derived purely from the caller's clock, so it is deterministic and adds no
    wall-clock state.  A non-positive period means "no sweep" (0).
    """
    if period <= 0:
        return 0
    return 1 if cos(2.0 * pi * now / period) >= 0 else -1


# ---------------------------------------------------------------------------
# State handlers (delegated bodies of BATTLE / RECOVER_DOOR / RESET)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HandlerResult:
    """What a state handler wants to happen after its ``step``.

    ``status`` is one of :data:`BUSY` / :data:`DONE` / :data:`ESCALATE` /
    :data:`DEFER`:
      * BUSY     - remain in the state; apply ``command`` (or ``hold_forward``
                   / ``release_keys``) this tick.
      * DONE     - the state finished successfully; MissionRunner resumes the
                   current leg (re-acquire + replan).  A RESET that reports
                   DONE parks the bot in IDLE with controls off instead.
      * ESCALATE - the state could not recover; MissionRunner escalates to
                   RESET (or to FAILED if it was already RESETTING).
      * DEFER    - the recovery could not even START, and nothing has been
                   consumed: give the tick back.  MissionRunner restores the
                   state the run was in before the anomaly fired, WITHOUT
                   restamping its clocks, and the detector is free to ask
                   again.

    DEFER exists because a recovery whose only tool is blocked by its own
    trigger is not a recovery -- it is a way of dropping out of the loop.  The
    book reset is the case that forced it: the game hides the Shticker book
    icon exactly while a battle is forming, a transition is running or the
    reward screen is up, so the reset held indefinitely at its OPEN stage --
    and it held in a state where ``_poll_detectors`` does not run (detectors
    are polled only in DRIVING) and ``BATTLE_ENTRY_STATES`` excludes RESET.
    A fight that started during that hold was therefore never fought: the toon
    stood with its keys released until it went sad.  Deferring returns the run
    to DRIVING, which is the only state that can observe -- and because
    ``_battle_ticks`` accumulates above the state dispatch, a battle already
    confirmed during the churn is entered on the very next tick.

    Two rules bound it, and both are load-bearing:

      * **Only before the handler has touched anything.**  A reset that has
        already opened the book must keep holding: the book covers the F1
        panel, so returning to DRIVING there drives blind.  DEFER means "no
        state was changed", not "I would rather not".
      * **A defer is not an attempt.**  It emits no ``handler_outcome`` and no
        ``reset`` event, so every budget keyed on those (``max_resets``,
        the executor's reset accounting) is untouched -- spending a recovery
        budget on a recovery that never ran is how this becomes a slower
        version of the bug it fixes.

    ``command`` lets a handler steer (e.g. door-recovery's 180 + walk
    forward); when None the runner falls back to ``release_keys`` /
    ``hold_forward``.

    ``wiggle_forward`` / ``wiggle_turn`` are the motor primitive above,
    offered so a handler can pulse-and-sweep without rebuilding it out of
    ``command``.  They are honoured on a BUSY result and suppress that tick's
    key release (the ON phase must not be stopped the moment it starts); a
    handler produces the OFF phase by simply not setting them.  Use
    :func:`wiggle_pulse` / :func:`wiggle_sweep` to compute them.

    ``jump`` holds Toontown's JUMP key (Ctrl) for the tick.  It is the one
    control the bot has that is not steering: it lifts the toon off whatever
    it is caught on, which is why :mod:`unstick_recovery` layers it over the
    ``command``.  Deliberately NOT part of ``ControlCommand`` -- that dataclass
    is the follower/avoidance seam, whose every producer and consumer means
    "where do I steer", and the recorder/replay/visualizer read its shape.  It
    travels beside the command instead: honoured on a BUSY result, released the
    moment a result stops asking for it.

    ``reset_graph`` / ``reset_area`` say WHERE a DONE result left the toon:

      * On a **RESET** DONE (the return-to-playground handler, book_reset)
        MissionRunner switches the active leg onto that graph before parking
        in IDLE, so a later resume localizes against the playground graph
        instead of the stale street graph (FM-10).
      * On a **RETURNING** DONE the planned teleport landed; the read beats
        the leg's expectation.
      * On any **other** handler state's DONE the runner records the area as
        ground truth and lets ACQUIRING's leg/area reconciliation follow it.
        This is how a recovery says "recovered, but somewhere else" -- the
        outcome that otherwise forces a false choice between DONE (resume in
        a coordinate frame the toon has left) and ESCALATE (a full book reset
        to reach a place it may already be standing in).

    Leave both None when the handler does not know where the toon ended up
    (the safe fallback: a RESET parks in IDLE without swapping graphs, and any
    other state resumes on the graph it was already using).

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
    DEFER = "DEFER"

    status: str = BUSY
    release_keys: bool = True
    hold_forward: bool = False
    command: Optional[ControlCommand] = None
    detail: str = ""
    reset_graph: Optional[str] = None
    reset_area: Optional[str] = None
    wiggle_forward: bool = False
    wiggle_turn: int = 0
    jump: bool = False

    @classmethod
    def busy(
        cls,
        *,
        release_keys: bool = True,
        hold_forward: bool = False,
        command: Optional[ControlCommand] = None,
        detail: str = "",
        wiggle_forward: bool = False,
        wiggle_turn: int = 0,
        jump: bool = False,
    ) -> "HandlerResult":
        return cls(
            cls.BUSY,
            release_keys,
            hold_forward,
            command,
            detail,
            wiggle_forward=wiggle_forward,
            wiggle_turn=wiggle_turn,
            jump=jump,
        )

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

    @classmethod
    def defer(cls, detail: str = "") -> "HandlerResult":
        """"I cannot start and I have changed nothing -- give the tick back."

        Only legal before the handler has touched the game (see the class
        docstring).  Keys are released for this one tick: the FSM did nothing,
        and the restored state drives normally from the next tick on.
        """
        return cls(cls.DEFER, release_keys=True, detail=detail)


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
    RECOVER_LOCALIZATION: EscalateHandler(),
    # Unregistered, a low-laff run escalates straight to RESET -- byte-for-byte
    # the pre-FM-34 behaviour, and the right fallback: a caller that wired no
    # laff handler has no dial reader either, so it cannot know when to resume.
    RECOVER_LAFF: EscalateHandler(),
    # Likewise: unregistered, a stall escalates straight to RESET, which is
    # byte-for-byte the pre-unstick behaviour (STALLED -> return to playground).
    RECOVER_STUCK: EscalateHandler(),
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
