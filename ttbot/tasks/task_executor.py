"""The task -> legs executor: make START actually drive an injected task.

The MissionRunner FSM drives ONE mission (a fixed list of legs).  The
:class:`TaskExecutor` sits one level above it and drives a *stream of tasks*:
it resolves the runner's ``current_task`` into a mission, loads it into the
runner, watches the run to completion, acks the task, polls the next one, and
parks in IDLE when the provider is empty.  A task that cannot be resolved /
routed, or a run that escalates all the way to a return-to-playground RESET, is
NOT acked -- the executor parks with a dashboard reason and a re-START retries
the same task.

Where it plugs in (see ``navigate_mission.main``): the live loop calls
:meth:`pre_update` once before ``runner.update`` (so a mission swap lands before
the tick is planned) and :meth:`post_update` once after (so it can observe the
runner's outcome and, while a visit is parked inside a building, own the tick
with the controls off).  Everything here is pure control flow over a duck-typed
runner + provider + callbacks, so it unit-tests with fakes and no game / GPU.

Phases of a single task
-----------------------
* **RUN** -- the runner is driving the task's mission.
    - a VISIT mission is non-cycling and reaches DONE once the toon is inside
      the target building; the executor then switches to INSIDE.
    - a COG mission cycles forever; the executor counts won battles (a
      BATTLE -> ACQUIRING edge while the cog leg is active) and *believes* the
      task done once ``defeat_count`` is reached.  A won battle only counts if
      the cog it was fought against satisfies the task's own homing spec: the
      BATTLE handler publishes a ``battle_report.BattleReport`` carrying the
      levels its plates read, and ``hunt_verdict`` rejects a fight whose cog was
      READ below the task's level floor (FM-20).  It stays lenient by design --
      an unread plate counts, a name is not checked at all yet (that needs the
      info-panel click, COMBAT.md TODO 1b) -- so the belief is still checked
      against the book before the ack (VERIFY below).
      The tally does NOT start at zero: it is seeded from the card's own "N of
      M" (:meth:`TaskExecutor._banked_on_the_card`), because a task picked up
      mid-flight has already banked N.  Starting from 0 showed "0 / 6" on the
      dashboard for a book that read 4 of 6 and hunted six more cogs.
* **VERIFY** (COG only) -- the bot believes the task is done, so it stands
  still and reads the ToonTasks page.  The book's "N of M defeated" is the
  game's own ground truth and OVERRIDES the executor: N becomes the defeat
  count and M the requirement, so a hunt that over- or under-counted
  re-calibrates instead of acking a task the game still considers open.  Only
  a book that agrees (N >= M) acks; a book that disagrees drops back to RUN and
  keeps hunting.  A read that cannot be made (no verifier, an injected task
  that is not in the book at all, an OCR failure, the timeout) falls back to
  trusting the bot's own count -- refusing to ack on a failed *read* would
  strand a finished task forever.

  A **RECOVER** task has no N/M to read: the card prints no count, because the
  item drops at random.  Its plan is therefore ``count_known=False`` -- the
  tally is not evidence and may never ack on its own, ``defeat_count`` is 1
  only so that every won fight comes back here -- and the book answers a
  coarser question instead: is the task's card still on the page
  (``ProgressReading.pending``)?  A finished task is not ticked, it is
  REPLACED by its turn-in card, so the card being gone IS the completion.
  Still there means keep hunting, for free; an unreadable page also means keep
  hunting, but spends a verify round, so a reader that never works parks the
  run rather than acking a task the toon may not have finished.
* **INSIDE** (VISIT only) -- the mission has reached DONE on the doormat (its
  last leg drives THROUGH the door, so DONE is the entry blackout's first
  frame) and :class:`indoor_visit.IndoorVisit` takes over for the whole indoor
  half: fix the camera, work out which building this is from the toon's first
  pose, walk to the NPC, wait out the user's dialogue, walk back out.  What is
  left for the user is **the dialogue and nothing else**.

  Two rules the executor adds on top of that machine, both about not throwing
  away a task the toon has already travelled to and stepped inside:

    - **The tick is handed BACK to the loop only while an indoor mission is
      actually being driven**, and never on a terminal state -- the loop ends
      the run on an unclaimed DONE, and both indoor missions reach DONE before
      the visit is over.  Every other tick the executor owns with the controls
      OFF, so the toon cannot wander while the user clicks.
    - **A FAILED indoor mission does not fail the task.**  Nor does one that
      will not build, nor an interior that cannot be identified, nor a
      coordinate panel that never comes back.  Each of them falls back to the
      pre-interiors behaviour -- park with the controls off and wait for the
      USER to walk out -- which the exit watcher inside the machine is running
      the whole time to catch.  **But the park is no longer forever** (the
      indoor recovery pipeline, 2026-08-02): once such a park has stood for
      ``indoor_give_up_s`` with no evidence of progress -- and in particular
      when the mission reported "complete" but the expected NPC UI never
      appeared, which is what entering the WRONG door looks like -- the
      machine raises :data:`indoor_visit.ESCALATE` and the executor asks the
      runner for the same book return-to-playground RESET every watchdog
      escalates into.  The reset parks in IDLE and :meth:`_after_reset`
      resumes the task from the playground, bounded by ``max_resets`` exactly
      like any other reset.  One refinement: an exit route that failed AFTER a
      finished conversation means the visit is complete bar the walk-out, so
      there the reset IS the walk-out and the task is acked from the
      playground instead of resumed.

  Either way the visit is over on the confirmed exit blackout, never before.

* **FISHING / SELLING** (a RECOVER_ACTIVITY / Fishing task) -- the same shape
  as INSIDE, one storey down.  The dock mission ends by ARRIVING on the boards
  (a dock is a place to stand, not a door to cross), and
  :class:`fishing_session.FishingSession` then owns every tick with the
  controls off: cast, dismiss the catch cards, and click the red X when the
  bucket is full or the jellybeans run out.  SELLING walks to the fisherman --
  the tick is handed back for that, it is an ordinary planned mission -- and
  :class:`fishing_session.SellStop` clicks *Sell All*, which both empties the
  bucket and refills the beans the casting spent.  Then the book decides,
  through the same VERIFY phase a RECOVER hunt uses and for the same reason:
  what drops is random, so the bot's own count is not evidence and only the
  page can say the task is over.  A book that says "not yet" walks the toon
  back to the dock (:meth:`TaskExecutor._back_to_the_dock`), bounded by
  ``max_fishing_rounds`` because nothing else bounds it.

  *Entering the building is not completing the task, and neither is reaching
  the NPC.*  The executor used to drive a
  :class:`~door_recovery.DoorRecoveryHandler` straight back out of the door and
  ack, so a Toon HQ task was "complete" the moment the toon stepped inside --
  before the NPC had said a word, and with the bot walking the toon out from
  under the user.  The indoor leg walks the toon TO the NPC and then stops; the
  conversation still has to happen, and the walk out waits on it.  A visit is never verified against the book (a visit
  card carries no progress bar, and a finished one is usually *replaced* by the
  next stage of the chain), so the honest signal is the task list itself: on the
  way out the run parks and the caller re-reads the tasks (``on_finished``).

A mission FAILED is first answered with the same return-to-playground reset
(``runner.request_reset``) rather than by parking where the toon stands: the
playground is the one place every task can be re-planned from, so the retry
budget (``max_resets``) is spent on retries instead of on a user pressing
START.  Only when the reset chain is unavailable, already failed (a FAILED
that FOLLOWS a RESET must not request another), or out of budget does the
FAILED park the task un-acked as before.  An IDLE reached via a *completed*
RESET is NOT a failure: the toon is standing in the playground, a perfectly
startable place, so the executor re-plans from there and carries on with the
same task (``max_resets`` times; see :meth:`TaskExecutor._after_reset`).  Any
other IDLE is a user STOP -> abort quietly (no ack), so a later START retries.

``auto_next`` decides what a finished task does: chain straight into the
provider's next one (the ``--task-mission`` dev flag) or park in IDLE and let
the user press START again (the dashboard, today).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import math

from ttbot.combat import battle_report
from ttbot.indoor.building_exit import BuildingExitWatcher
from ttbot.fishing import fishing_session
from ttbot.indoor import indoor_visit
from ttbot.indoor import npc_interaction
from ttbot.mission.mission_contracts import TickSnapshot
from ttbot.navigation.navigation import ControlCommand
from ttbot.mission import task_missions
from ttbot.tasks import task_resolver
# Runner state names (duck-typed; kept as literals so this module never needs
# to import the heavy MissionRunner just for its constants).
_IDLE = "IDLE"
_ACQUIRING = "ACQUIRING"
_BATTLE = "BATTLE"
_RESET = "RESET"
_DONE = "DONE"
_FAILED = "FAILED"
_RECOVER_DOOR = "RECOVER DOOR"
_RETURNING = "RETURNING"
_RECOVER_LAFF = "RECOVER LAFF"
_RECOVER_STUCK = "RECOVER STUCK"
# States with a handler driving the toon. None of them can be verified through:
# the book must not be opened while a fight, a book reset, a door walk-out or a
# planned book teleport is in flight (both book states drive the book
# themselves), and a read taken during one is worthless anyway. RECOVER_LAFF is
# here for a gentler reason -- the toon is standing still healing, so the check
# loses nothing by waiting, and the open book would cover the laff dial the
# handler is watching. RECOVER_STUCK is the opposite gentle reason: the toon is
# being jumped and driven around, which is the worst moment to ask it to stand
# still and read a book.
_HANDLER_STATES = (
    _BATTLE, _RESET, _RECOVER_DOOR, _RETURNING, _RECOVER_LAFF, _RECOVER_STUCK
)


@dataclass
class ProgressReading:
    """What a :class:`ProgressVerifier` read back off the ToonTasks page.

    ``progress`` is the book's own ``(N, M)`` for the running task, or None
    when the page could not be reached / the task's card carried no progress
    bar -- an inconclusive read, not a "not done" one.

    ``pending`` is the coarser signal underneath it: is the task's own card
    still on the page at all?  None means the read could not tell (the page was
    not reached, or came back empty -- which is indistinguishable from a failed
    read).  It is the ONLY evidence a RECOVER task has: a recover card carries
    no progress bar, because the item drops at random, and a finished one is
    not ticked but REPLACED by its turn-in card.
    """

    progress: Optional[tuple] = None
    pending: Optional[bool] = None
    error: Optional[str] = None


class ProgressVerifier:
    """Duck-typed protocol the executor checks a believed-complete task against.

    Implemented live by navigate_mission's book probe (a worker-thread read of
    the ToonTasks page) and by fakes in the tests.  Split into three calls so
    the executor never blocks the loop:

    * ``can_verify(task)`` -- is this task checkable AT ALL?  False for an
      injected task (it is not in the book, so any card the read matches is
      some unrelated real task) and whenever no reader is wired up.
    * ``start(task)`` -- kick off a read; False means "busy, ask again next
      tick", NOT a refusal.
    * ``poll()`` -- the finished :class:`ProgressReading`, once, or None while
      the read is still running.
    """

    def can_verify(self, task: Any) -> bool: ...      # pragma: no cover
    def start(self, task: Any) -> bool: ...           # pragma: no cover
    def poll(self) -> Optional[ProgressReading]: ...  # pragma: no cover


@dataclass
class ExecutorTick:
    """What the live loop should do about control this tick.

    ``handled`` True means the executor owns the tick entirely: the loop applies
    the command/hold/release below and skips its own driving + DONE/FAILED
    handling.  ``handled`` False means "carry on as a normal driving tick".

    ``tap`` is ``(key, times)`` for a one-shot press -- the indoor camera
    change, and nothing else so far.  It is applied INDEPENDENTLY of
    ``controls_enabled``, because the camera is fixed while the bot is parked
    with the controls deliberately off so the toon cannot wander while the NPC
    panel is worked (see :func:`street_runtime.tap_key`).

    ``ui_action`` is one of `npc_interaction`'s NPC-UI actions or
    `fishing_session`'s, relayed for the loop to perform -- clicking a speech
    balloon, picking a task card, buying gags, dismissing a catch card, casting
    a line.  It is relayed rather than done here for the same reason the camera
    and the indoor missions are: this class owns no mouse, and keeping it that
    way is what lets the whole executor be tested with no cv2 and no game.
    ``ui_point`` carries the click for :data:`npc_interaction.ADVANCE_DIALOGUE`.

    ``back_up`` asks the loop to hold the BACK key for this tick -- reversing
    out of an NPC that answered the bump with nothing
    (:data:`indoor_visit.BACK_OFF`).  Like ``tap`` it is applied INDEPENDENTLY
    of ``controls_enabled``, which stays off: the toon must not steer, it must
    only walk backwards a little, and the key goes out through
    :class:`street_runtime.HeldKey` rather than the KeyController for exactly
    the reason the camera tap does.

    ``wiggle`` is its sibling and asks for the TURN key on the same terms --
    LOCATING has never read a pose, so the toon rotates on the spot to shake
    the F1 bubble back into the OCR's ROI (:data:`indoor_visit.WIGGLE`).  A
    separate flag rather than a direction on ``back_up`` because the two are
    different keys with different bounds, and because a turn moves the toon
    nowhere, which is the only reason it is allowed to run during LOCATING at
    all.

    ``ui_point2`` and ``ui_label`` are additive, for the one action that is not
    a click: a cast is a DRAG, so it needs a release point as well as a press
    point (:data:`fishing_session.CAST`).  Two nullable fields rather than a
    tuple or a new dataclass, because the relay in `navigate_mission.main` is
    three lines and every consumer of the old shape keeps working untouched.
    """

    handled: bool = False
    command: Optional[ControlCommand] = None
    hold_forward: bool = False
    release_keys: bool = False
    controls_enabled: bool = True
    tap: Optional[tuple[str, int]] = None
    ui_action: Optional[str] = None
    ui_point: Optional[tuple[int, int]] = None
    ui_point2: Optional[tuple[int, int]] = None
    ui_label: str = ""
    back_up: bool = False
    wiggle: bool = False


def _xy(position: Any) -> Optional[tuple]:
    """``(x, y)`` out of whatever the loop calls a position, or None.

    This module handles positions OPAQUELY on purpose -- it never needs to know
    what one is, which is what lets it test with no graphs and no game. The one
    exception is FM-57's "did something move the toon off the dock", which is a
    distance and nothing else, so the unpacking is tolerant and failure is None
    (the caller then simply does not make that claim).
    """
    if position is None:
        return None
    if isinstance(position, (tuple, list)) and len(position) >= 2:
        try:
            return (float(position[0]), float(position[1]))
        except (TypeError, ValueError):
            return None
    x, y = getattr(position, "x", None), getattr(position, "y", None)
    try:
        return None if x is None or y is None else (float(x), float(y))
    except (TypeError, ValueError):
        return None


def _moved(a: Optional[tuple], b: Optional[tuple]) -> Optional[float]:
    """Distance between two ``_xy`` results, or None if either is unknown."""
    if a is None or b is None:
        return None
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _forward_command() -> ControlCommand:
    return ControlCommand(
        forward=True, left=False, right=False, arrived=False,
        heading_error=0.0, lookahead_point=(0.0, 0.0),
        distance_to_target=0.0, segment_index=0,
    )


class TaskExecutor:
    """Drive a stream of injected tasks through one MissionRunner."""

    RUN = "RUN"
    VERIFY = "VERIFY"
    INSIDE = "INSIDE"
    # The two stops of a fishing trip. FISHING is the dock (parked, controls
    # off, `fishing_session.FishingSession` driving); SELLING is the walk to
    # the fisherman and the Sell All click. Both mirror INSIDE exactly: a pure
    # machine decides, the executor relays, and the tick is handed back to the
    # loop only while a mission this phase asked for is really being driven.
    FISHING = "FISHING"
    SELLING = "SELLING"

    # How far the toon may be from where the dock leg left it before "the UI
    # never appeared" stops meaning "standing on the spot already" and starts
    # meaning "something pushed me off it" (FM-57).  The controls are off for
    # the whole phase, so this is movement the toon did not choose.  1.5 sits
    # above the arrival radius the leg drives to (`STAND_ARRIVAL_RADIUS` 1.25)
    # and well under the 2.9 units measured live when another player's
    # collision ejected the toon off the pod.
    DOCK_DISPLACED_UNITS = 1.5

    def __init__(
        self,
        runner: Any,
        *,
        provider: Any,
        on_load: Callable[[Any], None],
        graph_path: Path | str = task_resolver.GRAPHS_JSON,
        planner_for: Optional[Callable[[str], Any]] = None,
        resolve_fn: Callable[..., Any] = task_resolver.resolve,
        auto_start: bool = False,
        auto_next: bool = True,
        on_finished: Optional[Callable[[Any], None]] = None,
        exit_confirm_s: float = 1.5,
        max_resets: int = 3,
        reset_budget_refills_after: float = 300.0,
        verifier: Optional[Any] = None,
        verify_timeout: float = 45.0,
        max_verify_rounds: int = 6,
        read_ui: Optional[Callable[[Optional[str]], Any]] = None,
        indoor_give_up_s: Optional[float] = indoor_visit.DEFAULT_GIVE_UP_S,
        indoor_npc_retries: int = indoor_visit.DEFAULT_MAX_NPC_RETRIES,
        indoor_camera: bool = True,
        scripted_visit_dwell_s: Optional[float] = None,
        wrong_door_dwell_s: Optional[float] = None,
        wrong_door_interiors: Optional[Callable[[str], Any]] = None,
        wrong_door_ready: Optional[Callable[[], bool]] = None,
        max_wrong_door_visits: int = 3,
        door_check: Optional[Callable[[Any, Any], Optional[str]]] = None,
        read_fishing: Optional[Callable[[], Any]] = None,
        max_fishing_rounds: int = 12,
        log: Callable[..., None] = print,
    ) -> None:
        self.runner = runner
        self.provider = provider
        self.on_load = on_load
        self.graph_path = Path(graph_path)
        self.planner_for = planner_for
        self.resolve_fn = resolve_fn
        self.auto_start = auto_start
        self.auto_next = auto_next
        self.on_finished = on_finished
        self.exit_confirm_s = exit_confirm_s
        self.max_resets = max_resets
        # A reset budget that only ever counts DOWN is a clock on the task, not
        # a guard against a doomed one. ``max_resets`` exists to stop a task
        # walking the same broken route forever -- three resets in a row, one
        # after another, with nothing achieved in between. A task that resets,
        # then hunts happily for five minutes, then gets wedged somewhere else
        # entirely has not done that, and on a long unattended hunt the old
        # rule failed it on the third unrelated stumble of the night. So the
        # budget REFILLS after this much productive time since the last reset,
        # the same shape `LocalizationRecovery.budget_reset_after` and
        # `unstick_recovery`'s quiet-minute rule already use. None disables it.
        self.reset_budget_refills_after = reset_budget_refills_after
        self._last_reset_at: Optional[float] = None
        self._now: Optional[float] = None
        self.verifier = verifier
        self.verify_timeout = verify_timeout
        # How many times the book may CONTRADICT the tally before the run is
        # parked. Deferred checks (a battle, a reset) do not count against it.
        self.max_verify_rounds = max_verify_rounds
        # ``read_ui(expect) -> indoor_ui.UiReading | None`` -- the loop's
        # throttled look at the NPC's screen. None (no reader wired, or a tick
        # it chose to skip) means "I did not look", which `npc_interaction`
        # treats quite differently from "nothing was there". Without one the
        # indoor half falls back to the coordinate-panel watcher exactly as it
        # did before this seam existed.
        self.read_ui = read_ui
        # How long a hopeless indoor park stands before the visit escalates to
        # the return-to-playground reset (see indoor_visit.ESCALATE). Gated on
        # a wired UI reader in _begin_inside: without one, "no UI ever seen" is
        # not evidence -- the bot never looked -- and the old wait-for-the-user
        # behaviour is the only honest option. None disables it outright.
        self.indoor_give_up_s = indoor_give_up_s
        # How many times a silent NPC is BUMPED AGAIN -- reverse out of it and
        # walk back in -- before the give-up clock above is even started. The
        # cheap explanation for a screen that never appears is an NPC serving
        # another toon, and a bump costs seconds where the escalation costs a
        # reset and the walk back. 0 restores the old park-and-wait.
        self.indoor_npc_retries = indoor_npc_retries
        # Does a building visit press Tab at all (the run's ``--no-tab``)?
        # Handed to `indoor_visit.IndoorVisit`, which turns off both ends of
        # the cycle together -- including `camera_owed`, so the reset teardown
        # below (`_camera_owed` / `_camera_restore_tap`) has nothing to pay
        # back either. False loses the indoor angle the F1 panel reads best
        # from, which is LOCATING's evidence.
        self.indoor_camera = indoor_camera
        # Set (to a dwell in seconds) only for INJECTED tasks: see
        # ``indoor_visit.IndoorVisit.auto_leave_s``.  A scripted VISIT has no
        # NPC dialogue to wait for -- the game never gave the toon this task --
        # so the INSIDE phase would park until the give-up clock escalated it
        # into a book reset, and the run would read as a navigation failure
        # when navigation had in fact just succeeded.
        self.scripted_visit_dwell_s = scripted_visit_dwell_s
        # A WRONG door is a visit to a building nobody chose, so it has
        # exactly the shape of a scripted one: nothing to say to the NPC,
        # and reaching it is all the bot was ever going to prove. Set (to
        # a dwell in seconds) to drive the wrong-door walk-out through the
        # same `indoor_visit` machinery an injected VISIT uses -- walk to
        # the NPC, dwell, walk back out -- instead of the blind 180 the
        # RECOVER_DOOR handler does. None keeps the handler's behaviour.
        self.wrong_door_dwell_s = wrong_door_dwell_s
        # `(outside graph key) -> {interior key: spawn}`: which layouts a
        # door on this street could have led to. The plan's own
        # `interiors` cannot answer -- it is keyed on the door the mission
        # MEANT to enter, and this door was an accident -- so the pool is
        # every unnamed drivable interior, which is what `match_interior`
        # is built to choose between.
        self.wrong_door_interiors = wrong_door_interiors
        # ``() -> bool``: has the door recovery confirmed this really is a DOOR
        # (as opposed to a tunnel into another zone)?  None = no verdict
        # available = permissive, which is the behaviour before the book was
        # asked at all.
        self.wrong_door_ready = wrong_door_ready
        self.max_wrong_door_visits = max_wrong_door_visits
        # ``(position, target_door_node) -> reason | None``: did the toon cross
        # at a DIFFERENT door?  (``task_missions.wrong_door_reason``, wired with
        # the current street's door table.)  Injected because this module is
        # deliberately graph-free; None disables the check entirely.
        self.door_check = door_check
        self._last_outdoor_position = None
        # Has this RECOVER_DOOR episode already been taken over?  Replaces the
        # old ``_prev_state`` entry edge: the takeover now waits for a verdict,
        # so it can no longer be tied to the tick the state changed on.
        self._wrong_door_taken = False
        # How many times THIS task has walked into a building nobody chose.
        # The walk-out is calm and cheap, and that is exactly what makes it
        # dangerous: it replans the same leg from the same street and rebuilds
        # the approach that went wrong, so without a bound the toon walks in
        # and out of one shop for the rest of the night. Live 2026-08-08 the
        # same nameless Loopy Lane door took it twice in ninety seconds at a
        # pose identical to the decimal.
        self._wrong_door_visits = 0
        # Is the running `_indoor` machine a wrong-door walk-out rather
        # than the task's own visit? Its DONE must RESUME the leg, never
        # ack the task: the toon has not been where the task wanted it.
        self._wrong_door_visit = False
        # ``read_fishing() -> fishing_vision.FishingReading | None`` -- the
        # loop's throttled look at the fishing UI. None (no reader wired, or a
        # tick it chose to skip) means "I did not look", which `fishing_session`
        # treats quite differently from "nothing was there". Without one a
        # fishing task cannot run at all, and the FISHING phase says so and
        # escalates rather than standing on a dock forever.
        self.read_fishing = read_fishing
        # How many dock -> sell -> book laps before the trip is parked for a
        # human. The book alone decides when a fishing task is done (the item
        # drops at random, so there is no tally), which means nothing else
        # bounds the loop -- exactly the shape `preflight.RestockTrip.max_rounds`
        # exists for.
        self.max_fishing_rounds = max_fishing_rounds
        self.log = log

        self.active = False
        self.phase: Optional[str] = None
        self.task: Any = None
        self.plan: Optional[task_missions.TaskMissionPlan] = None
        self.defeats = 0
        # How many defeats the task needs. Seeded from the plan, but the book
        # overrides it during VERIFY -- the game's M beats the resolver's.
        self.required: Optional[int] = None
        self.verify_rounds = 0
        # The last count the BOOK printed for this task: a book that goes UP
        # refills the verify budget (see _step_verify).
        self._last_banked: Optional[int] = None
        self._verify_started = False
        self._verify_since: Optional[float] = None
        # A battle interrupted the book check and the toon is on its way back to
        # the playground (see :meth:`_step_verify`): when the reset lands, go
        # straight back to VERIFY there instead of resuming the hunt.
        self._verify_after_reset = False
        # The visit's conversation finished but its exit route would not build,
        # so the reset now in flight IS the walk-out: when it lands, ack the
        # task from the playground instead of resuming it (see _step_indoor).
        self._complete_after_reset = False
        self.resets = 0
        self.failure_reason: Optional[str] = None
        self.phase_text: Optional[str] = None
        self._prev_state: Optional[str] = None
        self._pending: Optional[tuple] = None
        self._last_position: Any = None
        self._offered: Optional[task_missions.TaskMissionPlan] = None
        # The ResolvedDestination behind ``_offered``, kept only so a plan with
        # no task behind it can be re-planned after a reset (see offer_plan).
        self._destination: Any = None
        # The task this executor is FINISHED with -- acked, or given up on.
        # ``runner.current_task`` outlives both (it is the runner's display /
        # queue slot, not the executor's bookkeeping: see :meth:`hold`), so
        # without this ``_activate`` reads the just-acked task straight back off
        # the runner and re-plans it one tick after parking. Live 2026-07-27
        # that made a completed hunt restart three times, and a parked FAILURE
        # re-enter ACQUIRING every 15 s forever (FM-22).
        self._done_with: Any = None
        # Set while something else owns the runner's mission (the gag-shop
        # detour). See :meth:`hold`.
        self._held_reason: Optional[str] = None
        # Armed when a VISIT mission parks the toon inside its building; counts
        # the door blackout back out (INSIDE phase). Used only for a building
        # whose interior is NOT graphed -- when it is, ``_indoor`` owns the
        # phase and holds an exit watcher of its own.
        self._exit_watcher: Optional[BuildingExitWatcher] = None
        # The indoor half of a visit into a GRAPHED interior: parked at the
        # NPC, watching for the UI to close, then driving back to the door.
        self._indoor: Optional[indoor_visit.IndoorVisit] = None
        # Is a BACK_OFF reverse in progress? Console-only: the machine raises
        # its action on every tick of the reverse, and the log line belongs on
        # the rising edge.
        self._npc_backing_off = False
        # ...and the same for the LOCATING turn (indoor_visit.WIGGLE), which
        # pulses on and off, so an un-edged log line would print several times
        # a second for as long as the panel stays blind.
        self._locating_wiggling = False
        # The indoor camera debt. A visit switches to the indoor camera
        # (Tab x5) and pays it back (Tab x3, completing the 8-cycle) on the
        # door crossing out -- but a RESET teleports the toon out without ever
        # crossing the door, so any reset-driven teardown of ``_indoor`` lifts
        # the machine's ``camera_owed`` onto this flag. It is paid on the tick
        # the reset's IDLE lands, AFTER the teleport blackout has cleared and
        # settled (``_camera_restore_tap``): the reset machine reports DONE
        # the moment the blackout BEGINS, and keys pressed into a load screen
        # are dropped -- which would leave the camera an odd number of steps
        # round the 8-cycle, the exact hazard indoor_visit's entry settle
        # exists for.
        self._camera_owed = False
        self._awaiting_camera = False
        self._camera_clear_since: Optional[float] = None
        # The fishing trip: the dock machine, the fisherman machine, whether
        # the walk to the fisherman has landed, and how many laps have been
        # made. ``fishing_rounds`` survives a reset on purpose -- a trip that
        # resets away and resumes has still spent the lap.
        self._fishing: Optional[fishing_session.FishingSession] = None
        self._sell: Optional[fishing_session.SellStop] = None
        self._at_fisherman = False
        self.fishing_rounds = 0
        # Fish this executor has watched land and not yet seen sold. The one
        # thing that may say the bucket is EMPTY, so a lap that caught nothing
        # does not walk to the fisherman and wait out a panel he will not open
        # (FM-60). Strict by design: an unread counter never sets it.
        self._unsold_catches = 0
        # One walk-off-and-back-on per lap, to re-trigger the dock (FM-54).
        self._dock_reentry_tried = False
        # Where the dock leg left the toon, for FM-57's displacement test.
        self._dock_arrival_pos = None

    # ------------------------------------------------------------------
    # Pre-update: activation + deferred mission swaps (must precede update)
    # ------------------------------------------------------------------

    @property
    def held(self) -> bool:
        return self._held_reason is not None

    @property
    def hides_coordinate_panel(self) -> bool:
        """Is a UI the bot is deliberately parked at covering the F1 readout?

        The loop folds this into its ``panel_blocked`` term, which rebases every
        clock that punishes a missing coordinate lock -- the same treatment the
        three book readers get, and for the identical reason: the coordinates
        are unreadable BY DESIGN and failing the mission for them blames the bot
        for a panel it is standing in front of on purpose (FM-22, FM-52).

        True only at the fisherman, because that is the one place the runner is
        still in a DRIVING state while a full-screen panel is up: the dock's
        fishing UI leaves the F1 bubble alone, and every indoor UI is worked
        from a mission that has already reached its terminal DONE.
        """
        return self.phase == self.SELLING and self._at_fisherman

    def hold(self, reason: str) -> None:
        """Stay dormant: another mission owns the runner right now.

        The gag-shop detour drives a mission that is NOT the task's, while the
        task itself is still queued on the runner (``current_task``) so the
        dashboard keeps showing it.  Without this the executor read that queued
        task on the very next ``pre_update``, resolved it, and loaded the TASK's
        mission straight over the detour -- the toon drove to the task and the
        restock never happened, which is exactly what a low-gag START looked
        like live (2026-07-27).
        """
        self._held_reason = reason

    def release(self) -> None:
        """The detour is over (finished, cancelled or failed) -- resume duty."""
        self._held_reason = None

    def resume_from_detour(self, position: Any = None) -> bool:
        """A mid-run gag-shop detour is over -- re-plan the SAME task from here.

        The mid-run twin of :meth:`_after_reset`'s resume (same task, fresh
        plan, tally preserved via the ``"resume"`` pending), without spending
        a reset: the toon is standing outside the shop it just restocked at,
        which is a perfectly startable place, and the detour was the bot's own
        idea rather than a recovery.  False = there was nothing to resume (the
        executor was never suspended mid-task) or the re-plan failed, which
        parks with the reason exactly as a failed post-reset re-plan does.
        """
        self.release()
        if not self.active or self.task is None:
            return False
        if position is None:
            position = self._last_position
        try:
            plan = self._plan_task(self.task, position)
        except Exception as exc:
            self._park_failed(f"cannot re-plan after the gag shop: {exc}")
            return False
        self.log(f"executor: restocked -- resuming {plan.describe}")
        # Applied IMMEDIATELY, not left for the next pre_update: the runner is
        # still parked on the shop trip's terminal DONE, and a post_update on
        # this very tick would read that DONE as the TASK arriving (a COG plan
        # acks on it). _start_plan loads the fresh mission, which re-enters
        # ACQUIRING before anything else can look.
        self._pending = ("resume", plan)
        self._apply_pending(position)
        return True

    def pre_update(self, position: Any = None) -> None:
        self._last_position = position
        if self.held and not self.active:
            # Held BEFORE activation is the whole point; a hold placed on an
            # already-running task is not a thing today, so it does not try to
            # interrupt one.
            return
        if self._pending is not None:
            self._apply_pending(position)
            return
        if self.active:
            return
        # Activate on an explicit START (runner left IDLE with a task queued),
        # or immediately when auto_start (the --task-mission dev flag).
        left_idle_with_task = (
            self.runner.state != _IDLE and self.runner.current_task is not None
        )
        # An offered plan counts on its own: the Toon HQ pickup option has no
        # Task behind it, and it still needs the executor to park the bot in
        # IDLE when it finishes instead of ending the process.
        if self.auto_start or left_idle_with_task or self._offered is not None:
            self._activate(position)

    def offer_plan(self, task: Any, plan: "task_missions.TaskMissionPlan",
                   destination: Any = None) -> None:
        """Adopt a plan the dashboard's START already built AND loaded.

        START does its own resolve-and-load so it can refuse on the dashboard
        before the toon moves.  Without this hand-off the executor would
        re-resolve the very same task on its next ``pre_update`` and load a
        second mission over the top -- and a resolver hiccup there would park a
        run the user had just started.

        ``destination`` is how a plan with **no task behind it** survives a
        reset.  "Pick up a task from Toon HQ" is a synthetic option --
        `bot_init.hq_pickup_option` carries `task=None`, because there is no
        card for "go and get a card" -- so `self.task` is legitimately None
        while the plan is real.  Re-planning by re-resolving the task then
        means resolving None, which is where a live run died with
        ``'NoneType' object has no attribute 'kind'`` (FM-65). Keeping the
        destination the caller already resolved makes the re-plan possible;
        without one, `_plan_task` refuses in the ordinary way instead of
        raising.
        """
        self.task = task
        self._offered = plan
        self._destination = destination

    def _activate(self, position: Any) -> None:
        if self._offered is not None:
            plan, self._offered = self._offered, None
            # Already loaded by START; adopt it without reloading.
            self._start_plan(plan, load=False)
            return
        task = getattr(self.runner, "current_task", None) or self.provider.poll()
        if task is None or task is self._done_with:
            # Already acked (or already given up on). The runner keeps carrying
            # it so the dashboard can still name what it just ran; picking it up
            # again here is how a finished task restarted itself.
            return
        self._begin_task(task, position)

    def _begin_task(self, task: Any, position: Any) -> None:
        self.task = task
        try:
            plan = self._plan_task(task, position)
        except task_missions.UnsupportedTaskError as exc:
            self._park_failed(str(exc))
            return
        except Exception as exc:  # pragma: no cover - defensive
            self._park_failed(f"resolve error: {exc!r}")
            return
        self._start_plan(plan)

    def _start_plan(
        self, plan: "task_missions.TaskMissionPlan", *, load: bool = True
    ) -> None:
        self.plan = plan
        self.active = True
        self.phase = self.RUN
        self.required = plan.defeat_count
        self.defeats = self._banked_on_the_card()
        self.verify_rounds = 0
        self._last_banked = None
        self._verify_started = False
        self._verify_since = None
        self._verify_after_reset = False
        self._complete_after_reset = False
        # The wait-for-the-blackout latch is per-landing; the DEBT survives a
        # new plan -- an unpaid camera is 5 steps off default however the next
        # task started, and the next reset landing is still the place to fix it.
        self._awaiting_camera = False
        self._camera_clear_since = None
        self._fishing = None
        self._sell = None
        self._at_fisherman = False
        self.fishing_rounds = 0
        self._unsold_catches = 0
        self._dock_reentry_tried = False
        self._dock_arrival_pos = None
        self.resets = 0
        self._last_reset_at = None
        self._wrong_door_visits = 0
        self.failure_reason = None
        self._prev_state = None
        self.runner.current_task = self.task
        self.phase_text = self._run_phase_text()
        self.log(f"executor: starting task {plan.kind} -- {plan.describe}")
        if self.defeats:
            self.log(
                f"executor: the card already banks {self.defeats} of "
                f"{self.required} -- starting the tally there"
            )
        if load:
            self.on_load(plan.mission)

    def _banked_on_the_card(self) -> int:
        """The ``N`` of the task card's own "N of M" -- what is ALREADY done.

        A task is rarely picked up at zero: the toon has usually beaten some of
        the cogs already, and the card says exactly how many.  Starting every
        plan at 0 made the dashboard read "0 / 6" for a hunt the book showed as
        4 of 6, and sent the toon after six MORE cogs -- VERIFY only corrects
        the tally once the tally is full, so nothing looked at the card's N
        until four surplus fights later.

        This is the same reading VERIFY trusts (:meth:`_step_verify` sets
        ``defeats = banked`` straight off the book), taken at activation from
        the card INIT already read.  It is a seed, not a commitment: an N read
        too high just reaches VERIFY early, and the book overrides it there.

        Only for a plan whose count is evidence.  A RECOVER's ``defeat_count``
        is 1 regardless of what its bar says (the item drops at random, so the
        1 exists only to bring every won fight back to the book) -- seeding
        that tally from the card would ack the task on its first fight.
        """
        if not self._count_is_evidence():
            return 0
        progress = getattr(self.task, "progress", None)
        try:
            banked = int(progress[0])
        except (TypeError, ValueError, IndexError, KeyError):
            return 0
        # A card that claims more than the plan requires is a misread bar, not
        # a nearly-finished task; trust neither number and start clean.
        if banked < 0 or (self.required is not None and banked > self.required):
            return 0
        return banked

    def _apply_pending(self, position: Any) -> None:
        pending, self._pending = self._pending, None
        kind = pending[0]
        if kind == "load":
            self._start_plan(pending[1])
        elif kind in ("park_done", "park_finished"):
            self.phase_text = (
                "all tasks complete" if kind == "park_done"
                else "task finished - press START for the next"
            )
            self.active = False
            self.phase = None
            self._exit_watcher = None
            self._indoor = None
            self._fishing = None
            self._sell = None
            self.runner.park()
            self._notify_finished(pending[1] if len(pending) > 1 else None)
        elif kind == "park_fail":
            self._park_failed(pending[1])
        elif kind == "resume":
            # Same task, fresh plan, defeats so far preserved (see _after_reset)
            # along with anything a book verification already calibrated.
            defeats, resets = self.defeats, self.resets
            # WHEN the last reset was is part of the budget, not part of the
            # plan: _start_plan clears it (a new task starts clean) and the
            # resume has to put it back, or the refill window restarts on every
            # resume and can never elapse.
            last_reset_at = self._last_reset_at
            required, rounds = self.required, self.verify_rounds
            last_banked = self._last_banked
            # A fishing lap already spent is still spent: a trip that reset
            # away and came back must not get its whole budget again, or the
            # bound the budget exists to be is not one.
            laps = self.fishing_rounds
            # ...and so is a building walked into by mistake. The resume is
            # literally what the wrong-door walk-out ends with, so a counter
            # cleared here would be cleared by the very thing it counts.
            blunders = self._wrong_door_visits
            verify_next = self._verify_after_reset
            self._start_plan(pending[1])
            self.defeats, self.resets = defeats, resets
            self._last_reset_at = last_reset_at
            self.required, self.verify_rounds = required, rounds
            self._last_banked = last_banked
            self.fishing_rounds = laps
            self._wrong_door_visits = blunders
            if verify_next:
                # The reset was the way OUT of a battle that interrupted the
                # book check, so the check is what still has to happen -- not
                # the hunt. The fresh plan is loaded and ready underneath, so a
                # book that disagrees just drops into RUN and drives it from the
                # playground; a book that agrees acks and the plan never runs.
                self._verify_after_reset = False
                self.phase = self.VERIFY
                self._verify_started = False
                self._verify_since = None
                self.phase_text = "re-checking the book from the playground"
                self.log(
                    "executor: back in the playground -- retrying the book check"
                )
                return
            self.phase_text = self._run_phase_text()

    # ------------------------------------------------------------------
    # Post-update: observe the runner + drive the exit phase
    # ------------------------------------------------------------------

    def post_update(
        self, directive: Any, snapshot: Optional[TickSnapshot], position: Any = None
    ) -> ExecutorTick:
        if position is not None:
            self._last_position = position
            if not getattr(snapshot, "black_screen", False):
                # WHERE THE TOON WAS WHEN IT CROSSED THE THRESHOLD. Kept apart
                # from `_last_position` because a door blackout loses the
                # coordinates, so by the time the mission reports DONE the only
                # honest answer to "which door was that" is the last pose read
                # while the street was still on screen.
                self._last_outdoor_position = position
        now = getattr(snapshot, "now", None)
        if now is not None:
            self._now = now
        if not self.active:
            return ExecutorTick(handled=False)
        if self.held:
            # A mid-run detour (the gag-shop restock) owns the runner: the
            # mission being driven is NOT this task's, so observing it would
            # mis-count its DONE as the task's arrival (a VISIT would begin
            # its INSIDE phase at the gag shop). Stay inert -- tally, phase
            # and _prev_state frozen -- until resume_from_detour re-plans.
            return ExecutorTick(handled=False)
        state = getattr(directive, "state", None)
        if self.phase == self.INSIDE:
            tick = self._step_inside(directive, snapshot, position)
        elif self.phase == self.FISHING:
            tick = self._step_fishing(directive, snapshot, position)
        elif self.phase == self.SELLING:
            tick = self._step_selling(directive, snapshot, position)
        elif self.phase == self.VERIFY:
            tick = self._step_verify(directive, snapshot, position)
        else:
            tick = self._step_run(directive, snapshot, position)
        if state != _RECOVER_DOOR:
            # The wrong-door takeover is once per EPISODE, and this is where
            # the episode ends. It cannot live beside the takeover itself:
            # once that fires the executor is in INSIDE, whose branch above
            # returns long before _step_run is reached again.
            self._wrong_door_taken = False
        self._prev_state = state
        return tick

    def _battle_report(self) -> Any:
        """The structured result the BATTLE handler published for this fight.

        Duck-typed through the runner (``runner.handlers[BATTLE]``) rather than
        injected, because the handler is a wave-2 seam registration that may not
        exist at all: ``--no-battle``, a stub handler, or any of the executor's
        own fakes leave this None and the tally falls back to its old
        count-every-win behaviour.
        """
        handlers = getattr(self.runner, "handlers", None) or {}
        try:
            handler = handlers.get(_BATTLE)
        except AttributeError:          # pragma: no cover - exotic fake
            return None
        return getattr(handler, "last_battle_report", None)

    def _battle_handler(self) -> Any:
        """The registered BATTLE handler, or None.

        Same duck-typed reach through the runner as :meth:`_battle_report`, and
        for the same reason: the handler is a wave-2 seam registration that
        ``--no-battle``, a stub, or any of this module's fakes may not provide.
        """
        handlers = getattr(self.runner, "handlers", None) or {}
        try:
            return handlers.get(_BATTLE)
        except AttributeError:          # pragma: no cover - exotic fake
            return None

    def _return_to_playground(self, reason: str, snapshot: Any) -> bool:
        """Ask the runner for the book's return-to-playground RESET chain.

        The indoor recovery pipeline's teeth: a FAILED mission or a hopeless
        indoor park is answered with the same reset every watchdog escalates
        into, after which :meth:`_after_reset` resumes (or, flagged, acks) the
        task from the playground.  Best-effort by design -- False means the
        caller should fall back to parking exactly as it did before this
        existed.  Three refusals:

        * no ``request_reset`` on the runner (older runner, every fake);
        * the previous directive was already RESET -- the chain itself just
          failed, and asking again is a loop, not a recovery;
        * the reset budget is spent (``_after_reset`` would park anyway, so
          spend nothing getting there).
        """
        request = getattr(self.runner, "request_reset", None)
        if not callable(request):
            return False
        if self._prev_state == _RESET:
            self.log(
                "executor: the reset chain itself failed -- not asking again"
            )
            return False
        self._refill_reset_budget()
        if self.resets >= self.max_resets:
            return False
        self.log(f"executor: {reason} -- returning to the playground")
        try:
            request(reason, snapshot)
        except Exception as exc:      # pragma: no cover - defensive
            self.log(f"executor: could not request a reset ({exc!r})")
            return False
        return True

    def _camera_restore_tap(self, snapshot: Any) -> Optional[tuple[str, int]]:
        """The owed CAMERA_OUT presses, once the screen can take them.

        None means "not yet".  The reset machine reports DONE the moment the
        teleport blackout BEGINS (``book_reset`` confirms the blackout, not
        the arrival), so the first IDLE ticks land mid-load-screen -- where a
        key press is simply dropped, and a dropped press does not just lose
        the angle, it leaves the camera an odd number of steps round the
        8-cycle so the NEXT visit's restore lands somewhere else again.  So:
        wait out any blackout, then the same settle the entry camera uses,
        then pay.  A snapshot with no clock (a fake) pays immediately --
        eventually-wrong beats never.
        """
        now = getattr(snapshot, "now", None)
        if now is None:
            return (indoor_visit.CAMERA_KEY, indoor_visit.CAMERA_OUT_PRESSES)
        if bool(getattr(snapshot, "black_screen", False)):
            self._camera_clear_since = None
            return None
        if self._camera_clear_since is None:
            self._camera_clear_since = now
            return None
        if now - self._camera_clear_since < indoor_visit.DEFAULT_CAMERA_SETTLE_S:
            return None
        return (indoor_visit.CAMERA_KEY, indoor_visit.CAMERA_OUT_PRESSES)

    def _request_flee(self, reason: str) -> bool:
        """Ask the BATTLE handler to run from this fight rather than win it.

        Best-effort by design: with no handler (or an older one without the
        hook) the fight simply proceeds as it always did, which is the previous
        behaviour and is never worse than not asking.
        """
        request = getattr(self._battle_handler(), "request_flee", None)
        if not callable(request):
            return False
        request(reason)
        return True

    def _active_leg(self) -> Any:
        """The runner's active leg, or None (parked runner, exotic fake).

        ``MissionRunner.leg`` indexes into the loaded mission, so a runner with
        no mission raises through the property -- swallowed here because "no
        leg" is an answer, not an error, for every question this feeds.
        """
        try:
            return getattr(self.runner, "leg", None)
        except Exception:
            return None

    def _defeat_counts(self) -> tuple[int, str]:
        """Does the fight that just ended count toward this hunt? (FM-20)

        The tally used to increment on the BATTLE -> ACQUIRING edge alone, so a
        "defeat 3 level 3+ Cogs" task banked whatever cog happened to bump into
        the toon.  The plan already carries the spec that decides it -- the
        ``HomeTarget`` the cog leg was armed with -- and the battle UI already
        read the cog's level, so the judgment is just a matter of asking.

        Leniently, though: ``battle_report.hunt_verdict`` only rejects on
        evidence actually READ, the same asymmetry the homing lock uses
        (FM-18).  With no report, no spec, or an unread plate the defeat counts
        exactly as it always did -- and VERIFY is still there to catch a
        systematic overcount by trusting the book's N/M over this tally.

        Returns HOW MANY defeats to bank, not whether to bank one.  Battle UI
        v2 fights multi-cog battles instead of running from them, so a single
        won fight can legitimately finish two, three or four cogs, and it is the
        only thing that can say which; a v1 report has no defeat list and
        ``hunt_verdict`` answers 1 for it exactly as before.
        """
        report = self._battle_report()
        if report is None:
            return 1, ""
        home = getattr(self.plan, "home_target", None)
        verdict = battle_report.hunt_verdict(
            report,
            min_level=getattr(home, "min_level", None),
            allowed_names=getattr(home, "names", ()) or (),
        )
        if not verdict.counts:
            return 0, verdict.reason
        return max(1, int(getattr(verdict, "count", 1) or 1)), verdict.reason

    def _step_run(
        self, directive: Any, snapshot: Optional[TickSnapshot], position: Any
    ) -> ExecutorTick:
        state = getattr(directive, "state", None)

        # THE TOON WALKED INTO A BUILDING IT WAS NEVER SENT TO.
        #
        # RECOVER_DOOR's own handler answers this by turning 180 on the
        # spot and holding forward, and over the recordings that escalated
        # into the ~40 s book reset 22 times out of 25. The frames say why
        # it cannot work blind: in recordings/20260806-141358 the heading
        # never moved off 3.601 for the whole 13 s -- the turn simply did
        # not happen -- and the forward hold then walked the toon from
        # y 9.2 to y 17.1, DEEPER into the shop, where it wedged against
        # the counter until the escalation.
        #
        # A wrong door is a VISIT nobody asked for, and the bot already
        # knows how to do a visit with no conversation in it: walk to the
        # NPC, dwell, walk back out (`indoor_visit`'s `auto_leave_s`, what
        # an injected VISIT task uses). It drives GRAPHED routes both ways
        # instead of guessing a heading, which is why it is the reliable
        # one -- and the same episode is evidence the geometry is right:
        # the toon blundered to (-5.6, 17.1) and indoor0's npc node is at
        # (-0.2, 16.6). It had the right idea and no target.
        #
        # Once per RECOVER_DOOR episode, and only with a dwell configured --
        # without one the RECOVER_DOOR handler keeps the tick and behaves as
        # before.
        #
        # NOT on the entry edge any more, because A BLACK SCREEN IS A DOOR AND
        # A TUNNEL ALIKE and a tunnel leads to another zone entirely, where
        # there is no building to visit and no doormat to walk back out of.
        # ``wrong_door_ready`` is the door-recovery handler's verdict, read off
        # the Shticker book's map page: it holds this off for the second or two
        # that takes, and answers False for ever on a tunnel, where the handler
        # resolves the episode itself by telling the runner where the toon
        # actually is. Unwired, it is permissive and this is the old edge.
        if (state == _RECOVER_DOOR
                and not self._wrong_door_taken
                and self.wrong_door_dwell_s is not None
                and self._indoor is None
                and self._wrong_door_is_a_door()):
            self._wrong_door_taken = True
            if not self._wrong_door_budget_left(snapshot):
                return ExecutorTick(handled=True, release_keys=True)
            self.log("executor: wrong door -- taking the visit over from "
                     "the 180-and-walk recovery")
            return self._begin_inside(directive, snapshot, position,
                                      wrong_door=True)

        # The fight that interrupted a book check ended on the street instead of
        # in the playground: the flee never took (the RUN roll failed, or no
        # handler honoured the request) and the toon won it where it stood. No
        # reset is coming, so drop the pending "verify from the playground" --
        # otherwise a later, unrelated reset would inherit it.
        if self._prev_state == _BATTLE and state not in (_BATTLE, _RESET):
            self._verify_after_reset = False

        # A cog interrupted the trip BACK to the playground: the active leg is
        # finished by the Shticker book's Back to Playground, so nothing on
        # this street is still wanted. Winning would spend rounds (and laff) on
        # a fight the task gets nothing from, while RUN drops the toon in the
        # very playground the leg is headed for -- so ask for the flee and let
        # the handler's existing ran-away escalation carry the toon home
        # through the RESET chain, from which the resume replans in the
        # playground. Edge-triggered like every flee (the request belongs to
        # ONE fight), and best-effort: with no handler, or an older one without
        # the hook, the fight simply proceeds as it always did.
        if state == _BATTLE and self._prev_state != _BATTLE:
            if getattr(self._active_leg(), "teleport_to", None) is not None:
                self._request_flee("the toon was returning to the playground")

        # A won battle (BATTLE -> ACQUIRING) while hunting counts one defeat --
        # but only if it was a cog this task actually wants (see _defeat_counts).
        if (
            self.plan is not None
            and self.plan.kind == "COG"
            and self._prev_state == _BATTLE
            and state == _ACQUIRING
        ):
            counts, reason = self._defeat_counts()
            if not counts:
                self.log(f"executor: battle done but it does not count -- {reason}")
                self.phase_text = self._run_phase_text()
                return ExecutorTick(handled=False)
            self.defeats += counts
            banked = f" (+{counts})" if counts != 1 else ""
            note = f" -- {reason}" if reason else ""
            self.log(
                f"executor: battle done, defeats {self.defeats}/{self.required}"
                f"{banked}{note}"
            )
            self.phase_text = self._run_phase_text()
            if self.defeats >= (self.required or 1):
                # Believed done -- check the belief against the book before
                # acking anything.
                return self._begin_verify(snapshot, position)

        if state == _DONE:
            if self.plan is not None and self.plan.kind == "VISIT":
                # Through the door: the toon is inside and the rest of the visit
                # (the NPC) is the user's. Wait for them to walk back out.
                #
                # ...unless it was the WRONG door, which is the one thing that
                # cannot be found out from in here. A street's buildings share a
                # handful of interior layouts, so a neighbouring door drops the
                # toon on the same spawn in the same graph and
                # `indoor_visit.match_interior` names it happily -- it is
                # answering "which LAYOUT", and no answer to that names a
                # building. The visit then walks to an NPC that is not the one
                # the card asked for, and acks. So the question is asked
                # OUTSIDE, where it is ordinary street geometry, on the last
                # pose read before the blackout.
                mistake = self._crossed_at_the_wrong_door()
                if mistake is not None:
                    self.log(f"executor: this is not the building the task "
                             f"named -- {mistake}")
                    if not self._wrong_door_budget_left(snapshot):
                        return ExecutorTick(handled=True, release_keys=True)
                    return self._begin_inside(directive, snapshot, position,
                                              wrong_door=True)
                return self._begin_inside(directive, snapshot, position)
            if self.plan is not None and self.plan.kind == "FISH":
                # Standing on the dock. The fishing UI comes up by itself and
                # the rest of the lap is the fishing machine's.
                return self._begin_fishing(directive, snapshot, position)
            # A cycling COG mission should not reach DONE; treat it as complete.
            self._complete_task(position)
            return ExecutorTick(handled=True, release_keys=True)

        if state == _FAILED:
            failure = getattr(directive, "failure", None) or "mission failed"
            if self._return_to_playground(
                f"mission failed ({failure})", snapshot
            ):
                self.phase_text = "mission failed - returning to the playground"
                return ExecutorTick(handled=True, release_keys=True)
            self._park_failed(failure)
            return ExecutorTick(handled=True, release_keys=True)

        if state == _IDLE:
            if self._prev_state == _RESET and self._camera_owed:
                # The reset that just landed tore down an indoor visit, so
                # the Tab presses the visit's walk-out would have paid are
                # still owed -- and the toon is now in the playground with
                # the camera 5 steps round the 8-cycle. Latch, and pay below
                # once the teleport blackout has cleared: the resume waits
                # behind the payment on purpose, because the next mission
                # starts by reading the F1 panel through whatever angle the
                # camera is left at.
                self._awaiting_camera = True
                self._camera_clear_since = None
                self.phase_text = "back from the reset - restoring the camera"
                self.log(
                    "executor: the reset interrupted an indoor visit -- "
                    "restoring the street camera before resuming"
                )
            if self._awaiting_camera:
                tap = self._camera_restore_tap(snapshot)
                if tap is None:
                    # Mid-teleport, or just out of it: keys pressed into a
                    # load screen are dropped, and a dropped press leaves the
                    # camera an ODD number of steps round the 8-cycle.
                    return ExecutorTick(handled=True, release_keys=True)
                self._awaiting_camera = False
                self._camera_owed = False
                self.log(
                    f"executor: camera restored ({tap[0]} x{tap[1]}) -- "
                    "carrying on"
                )
                self._after_reset(position)
                return ExecutorTick(handled=True, release_keys=True, tap=tap)
            if self._prev_state == _RESET:
                self._after_reset(position)
            else:
                # User pressed STOP: abort quietly, keep the task for a re-START.
                self.log("executor: aborted by user STOP (task kept, re-START to retry)")
                self.phase_text = "aborted (press START to retry)"
                self.active = False
                self.phase = None
            return ExecutorTick(handled=True, release_keys=True)

        # Still driving: let the loop run its normal driving tick.
        self.phase_text = self._run_phase_text()
        return ExecutorTick(handled=False)

    # ------------------------------------------------------------------
    # Verification: the book decides, not the executor's own tally
    # ------------------------------------------------------------------

    def _begin_verify(
        self, snapshot: Optional[TickSnapshot], position: Any
    ) -> ExecutorTick:
        """Believed done -> enter VERIFY, or ack now if nothing can verify.

        Nothing to verify against means nothing to wait for, even for a
        countless hunt whose tally means nothing: an injected RECOVER task is
        not in the book, so it acks after one fight and always will.  The live
        path always has a verifier.
        """
        if self.verifier is None or not self.verifier.can_verify(self.task):
            # SAY SO. This is the shortcut the docstring describes and it is
            # the commonest way a test run reports a completion it never
            # earned: under --inject-task the fishing trip sells its first
            # bucket and acks, having caught whatever it caught, and the
            # console reads exactly like a task that finished properly. The
            # sibling warning on the "card is off the page" branch never fires
            # for these, because `can_verify` short-circuits above it.
            self.log(
                "executor: WARNING -- nothing can verify this task against "
                "the book, so it is being acked UNVERIFIED (injected task?). "
                "The completion means only that the trip ran."
            )
            self._complete_task(position)
            return ExecutorTick(handled=True, release_keys=True)
        self.phase = self.VERIFY
        self._verify_started = False
        self._verify_since = getattr(snapshot, "now", None)
        # A countless hunt has no tally to print -- a fishing trip's
        # ``required`` is None outright -- and "(0/None)" on the dashboard
        # reads as a bug rather than as a book check.
        self.phase_text = (
            f"checking the book ({self.defeats}/{self.required})"
            if self._count_is_evidence() else "checking the book"
        )
        self.log("executor: believed done -- verifying against the book")
        return ExecutorTick(handled=True, release_keys=True)

    def _step_verify(
        self, directive: Any, snapshot: Optional[TickSnapshot], position: Any
    ) -> ExecutorTick:
        state = getattr(directive, "state", None)
        now = getattr(snapshot, "now", None)

        if state in _HANDLER_STATES:
            # A cog walked into the toon, or a watchdog escalated, while the
            # book was open. Whatever the read comes back with was taken over
            # somebody else's screen -- and a book RESET must never race a book
            # read. Drop the check and let the handler run.
            self.log(f"executor: {state} during verification -- deferring the check")
            if state == _BATTLE:
                # Don't fight it: the tally already says this task is done, so
                # winning buys a defeat nobody needs and several minutes of
                # clicking, and the fight is happening on a street the toon has
                # no further business on. RUN drops the toon straight into the
                # playground -- a better place to re-open the book than the spot
                # the cog picked -- so ask for the flee and come back to VERIFY
                # once the recovery chain has parked.
                self._request_flee("the task is believed done")
                self._verify_after_reset = True
            self._resume_run()
            return ExecutorTick(handled=False)
        if state == _FAILED:
            failure = getattr(directive, "failure", None) or "mission failed"
            if self._return_to_playground(
                f"mission failed during the book check ({failure})", snapshot
            ):
                # The check is still what has to happen -- from the playground.
                # Drop back to RUN for the reset's duration (its ticks route
                # through _step_run like any watchdog reset's); the flag brings
                # the resume back to VERIFY.
                self._verify_after_reset = True
                self._resume_run()
                self.phase_text = "returning to the playground to re-check"
                return ExecutorTick(handled=True, release_keys=True)
            self._park_failed(failure)
            return ExecutorTick(handled=True, release_keys=True)
        if state == _IDLE:
            # STOP / a reset landed mid-check: hand back to the RUN handling,
            # which knows the difference. The task is not acked either way.
            self._resume_run()
            return self._step_run(directive, snapshot, position)

        if not self._verify_started:
            # False means the reader is busy (an abandoned earlier read is still
            # finishing), not a refusal -- ask again next tick.
            self._verify_started = bool(self.verifier.start(self.task))
            if not self._verify_started:
                return self._verify_wait(now, position)

        reading = self.verifier.poll()
        if reading is None:
            return self._verify_wait(now, position)
        if reading.progress is None:
            # No N/M -- fall back to the coarser question the book can always
            # answer: is the card still there? A finished task is not ticked,
            # it is REPLACED by its turn-in card, so its absence is a real
            # completion signal (and the only one a RECOVER has).
            if reading.pending is False:
                # A task the book NEVER LISTED cannot be completed by its card
                # going away (user, 2026-08-04).  `task_on_page` answers False
                # for "no matching card, but other cards are there", which is
                # the completion signal for a real card and is also, exactly,
                # what an --inject-task task looks like on its FIRST verify --
                # so an injected countless hunt acks having caught nothing, and
                # reports the loop closing, which is the one outcome nobody
                # re-checks.  `raw_lines` is the discriminator: it is populated
                # for anything parsed off a poster and empty for anything
                # asserted from JSON.  Only a warning, because injection is a
                # deliberate testing path and silently refusing to ack would
                # strand it; what matters is that the console never claims a
                # completion this quietly.
                if not getattr(self.task, "raw_lines", None):
                    self.log(
                        "executor: WARNING -- acking on an ABSENT card for a "
                        "task the book never listed (no raw_lines: injected?). "
                        "This proves nothing about the task; a real completion "
                        "needs a card that was read off the page first."
                    )
                self.log("executor: the task is off the book's page -- complete")
                self._complete_task(position)
            elif reading.pending is True and not self._count_is_evidence():
                # The expected answer while a countless hunt is still running:
                # keep going, and do NOT spend a verify round on it.
                self.log("executor: the book still lists the task -- back to hunting")
                self._resume_after_book()
            else:
                self._verify_inconclusive(
                    reading.error
                    or "the book showed no progress for this task",
                    position,
                )
            return ExecutorTick(handled=True, release_keys=True)

        banked, needed = int(reading.progress[0]), int(reading.progress[1])
        if needed > 0 and needed != self.required:
            self.log(
                f"executor: the book wants {needed}, not {self.required} "
                "-- calibrating"
            )
            self.required = needed
        if banked != self.defeats:
            self.log(
                f"executor: counted {self.defeats}, the book says {banked} "
                "-- the book wins"
            )
        # THE BOOK WENT UP: the hunt is working, so forget the earlier
        # disagreements. ``max_verify_rounds`` is there to catch a tally that is
        # counting the WRONG THING systematically -- defeating cog after cog
        # that the card does not want -- and the evidence for that is the book
        # standing still, not the bot having been wrong before. Live 2026-08-05:
        # a 4x Pencil Pusher hunt on Silly Street fights whatever bumps into it,
        # so most wins are the wrong suit and the book advances every few
        # fights; without this the sixth wrong cog of the night parks a hunt
        # that was making steady progress. Same shape as the reset budget's
        # refill and `LocalizationRecovery.budget_reset_after`.
        if (
            self._last_banked is not None
            and banked > self._last_banked
            and self.verify_rounds
        ):
            self.log(
                f"executor: the book went {self._last_banked} -> {banked} "
                f"-- the hunt is working, clearing {self.verify_rounds} "
                "disagreement(s)"
            )
            self.verify_rounds = 0
        self._last_banked = banked
        self.defeats = banked

        if self.defeats >= (self.required or 1):
            self.log(f"executor: book confirms {banked}/{needed} -- task complete")
            self._complete_task(position)
            return ExecutorTick(handled=True, release_keys=True)

        # Counted only here, on an actual disagreement -- a check deferred by a
        # battle or a reset must not spend one.
        #
        # And only when the count IS evidence. For a countless hunt -- a
        # RECOVER, a fishing trip -- "not done yet" is the expected answer on
        # every lap rather than a disagreement, because the bot's own tally
        # never claimed otherwise: it came here to ASK. Spending a round on
        # that parks a perfectly healthy fishing run six buckets in, and those
        # laps are bounded by ``max_fishing_rounds`` instead.
        if self._count_is_evidence():
            self.verify_rounds += 1
            if self.verify_rounds >= self.max_verify_rounds:
                # The tally and the book have now disagreed this many times, so
                # the count is wrong systematically (defeating the wrong cog for
                # a WANTED task looks exactly like this) -- stop and say so.
                self._park_failed(
                    f"the book still reads {banked}/{needed} after "
                    f"{self.verify_rounds} checks -- the defeats are not counting"
                )
                return ExecutorTick(handled=True, release_keys=True)

        self.log(f"executor: not done ({banked}/{needed}) -- back to work")
        self._resume_after_book()
        return ExecutorTick(handled=True, release_keys=True)

    def _verify_wait(self, now: Optional[float], position: Any) -> ExecutorTick:
        """Stand still while the read runs -- unless it has run too long."""
        if self._verify_since is None:
            # VERIFY was entered from somewhere with no clock to start it from
            # (the post-reset re-check runs off a pending action, not a tick),
            # so start it on the first tick that has one. Without this the
            # timeout below can never fire and a read that never lands parks
            # nothing -- it just waits forever.
            self._verify_since = now
        if (
            now is not None
            and self._verify_since is not None
            and now - self._verify_since >= self.verify_timeout
        ):
            self._verify_inconclusive(
                f"the read did not finish in {self.verify_timeout:.0f}s", position
            )
        return ExecutorTick(handled=True, release_keys=True)

    def _count_is_evidence(self) -> bool:
        """Does reaching the tally say anything about this task being done?

        True for a card that printed its own requirement, False for a RECOVER
        (see :attr:`task_missions.TaskMissionPlan.count_known`) -- there the
        count is 1 only so that every won fight triggers a book check, and
        acking on it would end the task after the first cog.
        """
        return bool(getattr(self.plan, "count_known", True))

    def _verify_inconclusive(self, why: str, position: Any) -> None:
        """No usable read.

        Normally: trust the tally rather than strand a done task.  But a
        countless hunt has no tally worth trusting, so an unreadable book means
        *carry on* -- and each unreadable read spends a round, so a reader that
        never works parks the run instead of silently acking a task the toon may
        not have finished.
        """
        if not self._count_is_evidence():
            self.verify_rounds += 1
            if self.verify_rounds >= self.max_verify_rounds:
                self._park_failed(
                    f"the book could not confirm the task after "
                    f"{self.verify_rounds} checks ({why})"
                )
                return
            self.log(
                f"executor: verification inconclusive ({why}) -- "
                "nothing to trust but the book, back to hunting"
            )
            self._resume_after_book()
            return
        self.log(f"executor: verification inconclusive ({why}) -- trusting my count")
        self._complete_task(position)

    def _resume_run(self) -> None:
        self.phase = self.RUN
        self._verify_started = False
        self._verify_since = None
        self.phase_text = self._run_phase_text()

    def _resume_after_book(self) -> None:
        """Back to work because the BOOK said not yet -- not because of a STOP.

        Distinct from :meth:`_resume_run`, which the deferrals (a battle, a
        reset, an IDLE mid-check) use: those must leave the mission alone,
        because something else is driving the toon and ``_after_reset`` will
        re-plan.  This one is the book's verdict, and for a fishing trip the
        verdict means "go and fish another bucket", which needs a mission
        loading.  A cog hunt's mission is still cycling underneath, so for it
        the two are the same thing.
        """
        self._resume_run()
        if self.plan is not None and self.plan.kind == "FISH":
            self._back_to_the_dock()

    # ------------------------------------------------------------------
    # Inside the building: the user's half of a visit
    # ------------------------------------------------------------------

    def _crossed_at_the_wrong_door(self) -> Optional[str]:
        """Did this visit enter a door the task did not name?  Why, or None.

        Silence for every kind of not-knowing -- no checker wired, no pose
        before the blackout, no door node on the plan, or the checker raising.
        A false positive here turns a real visit into a walk in and straight
        back out, which costs the task; a false negative costs one wasted
        round trip and the book still refuses to tick the card.
        """
        if self.door_check is None or self.plan is None:
            return None
        # The extracted APPROACH point, never the graph node: the table this
        # is asked against is the extracted world, and the two sources
        # disagree by up to 7.1 units where they both know a door.
        target = getattr(self.plan, "door_point", None)
        if target is None or self._last_outdoor_position is None:
            return None
        try:
            return self.door_check(self._last_outdoor_position, target) or None
        except Exception:                 # pragma: no cover - defensive
            return None

    def _wrong_door_budget_left(self, snapshot: Any) -> bool:
        """May this task walk out of one more building nobody chose?

        The walk-in-and-out is a good recovery and a terrible loop.  It ends
        by replanning the very leg that went wrong, from the very street it
        went wrong on, so on a door the route genuinely brushes it reproduces
        itself indefinitely -- and every lap looks healthy from the outside.

        The run's own steering learns from each one
        (``NavigationResources.avoid_entrance`` prices the door up in the
        field), so this bound is the backstop for when that is not enough:
        return to the playground, replan the whole task from there, and when
        the reset budget is spent, fail loudly rather than pace the doorway.
        """
        self._wrong_door_visits += 1
        if self._wrong_door_visits <= self.max_wrong_door_visits:
            return True
        reason = (
            f"walked into the wrong building {self._wrong_door_visits} times"
        )
        self.log(f"executor: {reason} -- the route keeps brushing it")
        if self._return_to_playground(reason, snapshot):
            self.phase_text = "wrong building again - returning to the playground"
            return False
        self._park_failed(
            f"{reason} and the return to the playground was refused"
        )
        return False

    def _wrong_door_is_a_door(self) -> bool:
        """May the wrong-door visit start -- is this a building at all?

        Permissive when nothing is wired (no verdict channel means no reason to
        wait), and a raise counts as permission for the same reason: this
        decides whether a RECOVERY runs, and failing to run one is worse than
        running the wrong one.
        """
        if self.wrong_door_ready is None:
            return True
        try:
            return bool(self.wrong_door_ready())
        except Exception:                 # pragma: no cover - defensive
            return True

    def _begin_inside(
        self, directive: Any, snapshot: Optional[TickSnapshot], position: Any,
        *, wrong_door: bool = False,
    ) -> ExecutorTick:
        """Through the door: hand the tick to the indoor machine.

        The mission ends on the DOORMAT -- its DONE is the entry blackout's
        first frame -- so everything from here is
        :class:`indoor_visit.IndoorVisit`: fix the camera, work out which
        building this is, walk to the NPC, wait out the user's dialogue, walk
        back out.  It is armed even for a door with no graphed interior at all
        (an empty ``interiors`` table): the camera still needs fixing and
        putting back, and the user's own walk out still has to be spotted.
        """
        self.phase = self.INSIDE
        self._exit_watcher = None
        self._npc_backing_off = False
        self._wrong_door_visit = wrong_door
        interiors = getattr(self.plan, "interiors", None)
        if wrong_door:
            outside = self._outside_graph()
            try:
                interiors = (self.wrong_door_interiors(outside)
                             if self.wrong_door_interiors else None)
            except Exception as exc:      # pragma: no cover - defensive
                self.log(f"executor: cannot list interiors ({exc!r})")
                interiors = None
        self._indoor = indoor_visit.IndoorVisit(
            interiors,
            outside_graph=self._outside_graph(),
            exit_confirm_s=self.exit_confirm_s,
            # A wrong door has no conversation to expect: the toon was
            # never sent here, so no NPC is waiting for it and the UI
            # reader has nothing to look for.
            expect_ui=(None if wrong_door else
                       npc_interaction.expectation_for(
                           getattr(self.task, "kind", None)
                       )),
            # The give-up escalation needs the UI reader: without one, "no UI
            # ever seen" is not evidence of a wrong room -- the bot never
            # looked -- so the visit keeps the old wait-for-the-user parks.
            give_up_s=(
                self.indoor_give_up_s if self.read_ui is not None else None
            ),
            auto_leave_s=(self.wrong_door_dwell_s if wrong_door
                          else self.scripted_visit_dwell_s),
            max_npc_retries=self.indoor_npc_retries,
            camera=self.indoor_camera,
        )
        # Fresh visit, fresh console edges: both of these gate a one-per-episode
        # line and live on the executor rather than on the machine, so a second
        # visit would otherwise inherit the first one's silence.
        self._locating_wiggling = False
        self._npc_backing_off = False
        self.phase_text = self._indoor.describe()
        # Name the candidate table on the way in. Which layout the toon walked
        # into is decided from ONE number against this list, so when the answer
        # is "I could not place it" the list is half of what has to be checked
        # -- and an empty one (a door with nothing graphed behind it) otherwise
        # looks identical to a coordinate panel that never read.
        # A value is a point, or SEVERAL for a room the game opens more than
        # one door into (`indoor_visit.Spawns` -- Toon HQ), so every doorway is
        # named: which one the toon came in through is exactly what a refusal
        # here would be about.
        offered = ", ".join(
            f"{key} at "
            + " or ".join(f"({x:.1f}, {y:.1f})"
                          for x, y in indoor_visit.spawn_points(spawn))
            for key, spawn in sorted(self._indoor.candidates.items())
        )
        self.log(
            "executor: through the door -- taking over indoors; "
            f"could be {offered or 'nothing graphed for this door'}"
        )
        return self._step_inside(directive, snapshot, position)

    def _step_inside(
        self, directive: Any, snapshot: Optional[TickSnapshot], position: Any
    ) -> ExecutorTick:
        state = getattr(directive, "state", None)
        if state == _RESET:
            # A watchdog escalated into the book reset while the toon was
            # indoors (coords lost on an indoor drive, a stall on interior
            # geometry). Tear the visit down NOW rather than keep feeding it:
            # the teleport out never crosses the door, but its blackout is
            # indistinguishable from the door crossing to the exit watcher,
            # so a live machine would confirm a walk-out that never happened
            # -- and ack a task the toon never finished. The camera debt is
            # lifted onto the executor first; the reset's landing pays it.
            self._abandon_visit_for_reset()
            return self._step_run(directive, snapshot, position)
        if state == _IDLE:
            if self._prev_state == _RESET:
                # A reset ran while the toon was inside and its RESET ticks
                # never reached this phase (a stub handler that parks in one
                # step): same teardown, debt and all, before the RUN handling
                # resumes from the playground.
                self._abandon_visit_for_reset()
            else:
                # User pressed STOP while the toon was inside: hand back to
                # the RUN handling, which knows what a STOP means. Not acked.
                self.phase = self.RUN
                self._exit_watcher = None
                self._indoor = None
            return self._step_run(directive, snapshot, position)
        if self._indoor is not None:
            return self._step_indoor(directive, snapshot, position)
        if state == _FAILED:
            self._park_failed(
                getattr(directive, "failure", None) or "mission failed"
            )
            return ExecutorTick(handled=True, release_keys=True)
        now = getattr(snapshot, "now", None)
        if now is not None and self._exit_watcher is not None:
            black = bool(getattr(snapshot, "black_screen", False))
            if self._exit_watcher.update(now, black):
                self._exit_watcher = None
                self.log("executor: back outside -- the visit is over")
                self._complete_task(position)
        # Controls stay OFF the whole time: the user is driving the toon indoors.
        return ExecutorTick(
            handled=True, release_keys=True, controls_enabled=False
        )

    def _abandon_visit_for_reset(self) -> None:
        """A reset is carrying the toon out of the building: drop the visit.

        The teleport ends the visit without the door crossing that would have
        paid the camera back (:data:`indoor_visit.CAMERA_OUT` only fires from
        the exit blackout), so the machine's ``camera_owed`` is lifted onto
        ``_camera_owed`` before the machine goes -- ``_step_run``'s IDLE
        handling pays it once the reset lands and the load screen has cleared.
        """
        if self._indoor is not None and self._indoor.camera_owed:
            self._camera_owed = True
        if self._indoor is not None or self._exit_watcher is not None:
            self.log(
                "executor: a reset took over while the toon was indoors -- "
                "abandoning the visit, resuming from the playground"
            )
        self.phase = self.RUN
        self._exit_watcher = None
        self._indoor = None

    def _outside_graph(self) -> Optional[str]:
        """The graph the toon walks back out ONTO -- the door leg's graph.

        The visit's own mission is the authority, and its last leg IS the door
        leg: the mission stops on the doormat, and the indoor missions are
        loaded later over the top of it.
        """
        legs = getattr(getattr(self.plan, "mission", None), "legs", ())
        if not legs:
            return None
        return legs[-1].graph_name

    def _adopt_area(self, graph_key: Optional[str]) -> None:
        """Tell the runner which coordinate frame the toon is standing in.

        Called at BOTH ends of the indoor half, and for the same reason: the
        door leg is the last leg of the visit, so walking in ends the mission
        in DONE rather than in another leg and the runner's own transition
        never fires.  Going in, the frame is the interior the spawn match just
        named; coming out, the graph the door was on.

        Duck-typed through the runner because the executor's fakes -- and any
        stub runner -- need not implement it; nothing here depends on the
        write landing, it only keeps the next mission planning in the frame it
        will run in.
        """
        adopt = getattr(self.runner, "adopt_area", None)
        if graph_key is None or not callable(adopt):
            return
        try:
            adopt(graph_key, None, source="transition")
        except Exception as exc:      # pragma: no cover - defensive
            self.log(f"executor: could not adopt area {graph_key!r}: {exc!r}")

    def _step_indoor(
        self, directive: Any, snapshot: Optional[TickSnapshot], position: Any
    ) -> ExecutorTick:
        """One tick of the indoor half.  See :mod:`indoor_visit` for the order.

        Ownership of the tick flips with the phase, and both halves matter:

        * **Parked** (settling, camera, locating, at the NPC) -- the executor
          owns it with the controls OFF, so the toon cannot wander and the
          user's clicking is never fought over.
        * **Driving** (to the NPC, back to the door) -- the executor gives the
          tick BACK so the loop plans and steers those missions normally; there
          is no second follower here.  The exception is a TERMINAL state, which
          it must keep claiming: the loop ends the run on an unclaimed DONE,
          and both indoor missions reach DONE well before this machine is
          finished with them -- the exit one on the blackout's first frame, a
          good second before the toon is really back on the street.
        * **The tick that LOADS one** is parked, not handed back, and that is
          the same rule seen from the other side: the directive it would be
          handed back with describes the mission just REPLACED, and both loads
          happen on a terminal one -- the doormat's DONE when the walk to the
          NPC goes in, the approach mission's DONE (parked at the counter) when
          the walk out does.  Handing either back printed "Mission complete."
          and ended the run on the very tick the bot decided to drive.  Nothing
          is lost by waiting: the loop drives the new mission from the next
          tick, when the directive finally describes it.

        A FAILED indoor mission does NOT fail the task.  It means one route
        would not build; the user is standing right there, and their own walk
        out still ends the visit.  Escalating it would throw away a task the
        toon has already travelled to and stepped inside.
        """
        indoor = self._indoor
        assert indoor is not None
        state = getattr(directive, "state", None)
        now = getattr(snapshot, "now", None)
        if now is None:
            # No clock (a fake tick in the tests): hold still rather than guess.
            return self._parked_inside()

        if state == _FAILED and indoor.driving:
            failure = getattr(directive, "failure", None) or "the route failed"
            if indoor.approaching:
                indoor.abandon_approach()
                self.log(
                    f"executor: could not walk to the NPC ({failure}) -- "
                    "over to you, I'll spot you leaving"
                )
            else:
                indoor.abandon_exit()
                self.log(
                    f"executor: could not walk back out ({failure}) -- "
                    "walk out and I'll pick it up"
                )
            self.phase_text = indoor.describe()
            return self._parked_inside()

        black = bool(getattr(snapshot, "black_screen", False))
        # The SCREEN's answer, never the dead-reckoning bridge's: the bridge
        # reports a pose precisely while the panel is unreadable, which is the
        # signal the NPC watcher is reading (see indoor_visit's module docs).
        ready = bool(getattr(snapshot, "coordinates_ready", False)) and not bool(
            getattr(snapshot, "dead_reckoned", False)
        )
        where = position if position is not None else getattr(
            snapshot, "position", None
        )
        action = indoor.update(
            now,
            coords_ready=ready,
            black_screen=black,
            position=where,
            mission_done=(state == _DONE),
            reading=self._ui_reading(indoor),
        )
        self.phase_text = indoor.describe()
        if indoor.phase_changed:
            # Say it on the console, not only on the dashboard. Every give-up
            # route through this machine parks quietly -- an unplaceable spawn
            # most of all, which is the one that ends with the toon standing
            # still in a room the bot could have driven -- and a bot that stops
            # without a reason reads as a hang.
            self.log(f"executor: indoors -- {indoor.describe()}")

        if action == indoor_visit.ESCALATE:
            # The park is hopeless and has been for the machine's give-up
            # window: the expected UI never appeared (the wrong door's
            # "mission complete"), the interior could not be driven at all, or
            # the exit route died. Ask for the return-to-playground reset; the
            # resume (or, exit-route case, the ack) happens in _after_reset.
            why = indoor.reason or "the indoor visit cannot continue"
            if self._return_to_playground(f"indoor visit stuck ({why})",
                                          snapshot):
                self._complete_after_reset = (
                    indoor.exit_route_failed and indoor.conversation_over
                )
                if self._complete_after_reset:
                    self.log(
                        "executor: the conversation DID finish -- the reset "
                        "is the walk-out, acking once it lands"
                    )
                # The reset leaves the building without the door crossing
                # that pays the camera back: take the debt before dropping
                # the machine, so the landing can settle it (Tab x3).
                if indoor.camera_owed:
                    self._camera_owed = True
                self._indoor = None
                self.phase = self.RUN
                self.phase_text = "returning to the playground"
                return ExecutorTick(handled=True, release_keys=True)
            # No reset available -- the budget is spent, or the chain itself
            # just failed. The machine has LATCHED its one ESCALATE, so parking
            # here is parking forever: the visit prints nothing more, `--auto`
            # never gets its tick back, and the supervisor's stand-down watchdog
            # has no string to match on. That is the "stuck at MISSION COMPLETE
            # with no recovery" this whole path exists to end, so fail the task
            # instead -- loudly, in the same words the reset budget uses when it
            # runs out on its own.
            self._park_failed(
                f"the indoor visit could not be recovered ({why}) and no "
                "reset is left"
            )
            return ExecutorTick(handled=True, release_keys=True)

        if action == indoor_visit.WIGGLE:
            # LOCATING has never read a pose. Turn on the spot -- the toon does
            # not move, so the spawn the match depends on is untouched -- until
            # the F1 bubble comes back into the ROI. One line per episode, on
            # the rising edge of the LATCH rather than of the pulse: the action
            # cycles on/off about once a second.
            if not self._locating_wiggling:
                self._locating_wiggling = True
                self.log(
                    "executor: no coordinates indoors -- turning on the spot "
                    "to shake the F1 panel loose"
                )
            return self._parked_inside(wiggle=True)

        if action == indoor_visit.BACK_OFF:
            # The NPC answered the bump with nothing -- it is serving another
            # toon. Reverse out of it; the machine raises APPROACH when the
            # reverse is done and the walk-in happens all over again. One line
            # per attempt, on the RISING edge: this repeats every tick.
            if not self._npc_backing_off:
                self._npc_backing_off = True
                self.log(
                    "executor: the NPC is not answering (busy with another "
                    f"toon?) -- backing off to try again "
                    f"({indoor.npc_retries + 1}/{indoor.max_npc_retries})"
                )
            return self._parked_inside(back_up=True)
        self._npc_backing_off = False

        if action in indoor_visit.UI_ACTIONS:
            # Working the NPC's own screen. Parked, controls off, and the click
            # itself is the loop's -- see :class:`ExecutorTick`.
            return self._parked_inside(
                ui_action=action, ui_point=indoor.click_point
            )

        if action == indoor_visit.CAMERA_IN:
            self.log("executor: switching to the indoor camera")
            return self._parked_inside(
                tap=(indoor_visit.CAMERA_KEY, indoor_visit.CAMERA_IN_PRESSES)
            )

        if action == indoor_visit.APPROACH:
            self.log(f"executor: {indoor.reason} -- walking to the NPC")
            # Tell the runner where the toon IS before handing it a mission
            # that only plans there. The visit's door leg was the LAST leg, so
            # it ended in DONE rather than in another leg and nothing moved
            # CurrentArea off the street/playground the door was on -- which is
            # only knowable HERE, because which interior this is comes from the
            # spawn match. Left alone the runner reconciles the interior
            # mission against an area it has no leg for and parks in IDLE.
            self._adopt_area(indoor.interior)
            self._load_indoor(
                task_missions.build_approach_mission(indoor.interior),
                indoor.abandon_approach,
                "walk to the NPC",
            )
            return self._parked_inside()

        if action == indoor_visit.LEAVE:
            self.log("executor: the NPC panel closed -- walking back out")
            self._load_indoor(
                task_missions.build_exit_mission(indoor.interior),
                indoor.abandon_exit,
                "walk back out",
            )
            return self._parked_inside()

        if action == indoor_visit.CAMERA_OUT:
            self.log("executor: back outside -- restoring the camera")
            return self._parked_inside(
                tap=(indoor_visit.CAMERA_KEY, indoor_visit.CAMERA_OUT_PRESSES)
            )

        if action == indoor_visit.DONE:
            self._adopt_area(indoor.outside_graph)
            self._indoor = None
            if self._wrong_door_visit:
                # NOT the task arriving. The toon walked into a building
                # nobody chose and has now walked back out of it, so the
                # leg it was driving is still owed -- acking here would
                # finish a task on the strength of an accident.
                self._wrong_door_visit = False
                self.log("executor: out of the wrong building -- "
                         "resuming the task")
                if not self.resume_from_detour(position):
                    self._park_failed(
                        "walked out of the wrong building but the task "
                        "would not re-plan"
                    )
                return ExecutorTick(handled=True, release_keys=True)
            self.log("executor: back outside -- the visit is over")
            self._complete_task(position)
            return ExecutorTick(handled=True, release_keys=True)

        # WAIT. Hand the tick back only while a mission this machine asked for
        # is actually being driven -- never on a terminal state (see above).
        if indoor.driving and state not in (_DONE, _FAILED):
            return ExecutorTick(handled=False)
        return self._parked_inside()

    def _ui_reading(self, indoor: Any) -> Any:
        """This frame's read of the NPC's screen, or None for "did not look".

        Asked only while the indoor machine says it is worth asking
        (:attr:`indoor_visit.IndoorVisit.wants_ui`) -- the scan walks every
        white blob in the frame, and the answer means nothing anywhere but
        parked at an NPC.  A reader that raises is treated as a skipped look
        rather than as an empty screen: a broken scan must not be allowed to
        end a conversation.
        """
        if self.read_ui is None or not indoor.wants_ui:
            return None
        try:
            return self.read_ui(indoor.expect_ui)
        except Exception as exc:              # pragma: no cover - defensive
            self.log(f"executor: could not read the NPC screen ({exc!r})")
            return None

    def _parked_inside(
        self, *, tap: Optional[tuple[str, int]] = None,
        ui_action: Optional[str] = None,
        ui_point: Optional[tuple[int, int]] = None,
        ui_point2: Optional[tuple[int, int]] = None,
        ui_label: str = "",
        back_up: bool = False,
        wiggle: bool = False,
    ) -> ExecutorTick:
        """Stand still indoors: keys released, controls off, optional tap."""
        return ExecutorTick(
            handled=True, release_keys=True, controls_enabled=False, tap=tap,
            ui_action=ui_action, ui_point=ui_point, ui_point2=ui_point2,
            ui_label=ui_label, back_up=back_up, wiggle=wiggle,
        )

    # The same tick, somewhere that is not indoors: parked on a fishing dock or
    # up against the fisherman. One implementation, two names, because "parked
    # inside" is what every existing caller and test calls it and a dock is
    # emphatically not inside.
    _parked = _parked_inside

    def _load_indoor(
        self, mission: Any, on_failure: Callable[[], None], what: str
    ) -> None:
        """Load an indoor mission, falling back if it will not build.

        Not a task failure for the same reason a FAILED indoor mission is not:
        the visit can still be finished by the user walking out, and the exit
        watcher is running the whole time to catch it.  Which is why the caller
        does the same thing either way -- park for this tick -- and this reports
        the outcome by calling ``on_failure`` rather than by returning it.
        """
        try:
            self.on_load(mission)
        except Exception as exc:
            on_failure()
            self.log(f"executor: cannot {what} ({exc!r}) -- over to you")
            self.phase_text = (
                self._indoor.describe() if self._indoor is not None else what
            )

    # A mission loaded over the task's own, for a phase that needs one leg of
    # walking in the middle of a wait: the indoor approach/exit, and both legs
    # of a fishing trip. Same fallback contract -- report the failure by
    # calling ``on_failure``, never by raising -- so the phase decides what a
    # dead route means rather than the loader.
    _load_side_mission = _load_indoor

    # ------------------------------------------------------------------
    # Fishing: the dock, the fisherman, and back round again
    # ------------------------------------------------------------------

    def _begin_fishing(
        self, directive: Any, snapshot: Optional[TickSnapshot], position: Any
    ) -> ExecutorTick:
        """On the dock: hand the tick to :class:`fishing_session.FishingSession`.

        The mission ends by ARRIVING (the dock leg is not drive-through -- a
        dock is a place to stand, not a door to cross), so its DONE is the toon
        on the boards with the fishing UI about to appear.  Everything from
        here is parked with the controls off: the fishing UI pins the toon in
        place anyway, and a key pressed into it would only fight the game.
        """
        self.phase = self.FISHING
        self.fishing_rounds += 1
        self._fishing = fishing_session.FishingSession()
        self._sell = None
        self._at_fisherman = False
        # A new lap gets a fresh unblock budget: the previous one is what
        # emptied the bucket, so a dock that still will not fish is new news.
        self._dock_reentry_tried = False
        # WHERE THE LEG PUT THE TOON, kept so a dock that will not fish can say
        # WHICH of the two reasons it is (FM-57). The controls are off from
        # here, so the toon cannot move itself; if it is somewhere else by the
        # time the UI times out, something moved it -- and the something is
        # another player standing on the one graphed pod, whose collision
        # ejects ours off the spot. No graph is needed for that, only the two
        # positions, which is why the test lives here and not in the session.
        self._dock_arrival_pos = _xy(position)
        self.phase_text = self._fishing.describe()
        self.log(
            f"executor: on the dock -- fishing (lap {self.fishing_rounds}"
            f"/{self.max_fishing_rounds})"
        )
        if self.read_fishing is None:
            # Nothing can read the pond, so nothing here can drive it. Say so
            # rather than park on a dock waiting for a reading that is never
            # coming -- the same honesty `indoor_visit` owes an ungraphed room.
            self.log(
                "executor: no fishing reader is wired -- I cannot fish; "
                "cast by hand or restart with fishing available"
            )
        return self._step_fishing(directive, snapshot, position)

    def _step_fishing(
        self, directive: Any, snapshot: Optional[TickSnapshot], position: Any
    ) -> ExecutorTick:
        """One tick on the dock.  Every tick is CLAIMED, and that is the point.

        The dock mission is parked on its terminal DONE for the whole bucket,
        and the live loop ends the run on an unclaimed DONE -- so handing a
        tick back here would print "Mission complete." somewhere in the middle
        of the second cast.  Same rule, same reason, as the indoor phase
        (FM-32).
        """
        state = getattr(directive, "state", None)
        if state == _RESET:
            self._abandon_fishing_for_reset()
            return self._step_run(directive, snapshot, position)
        if state == _IDLE:
            if self._prev_state == _RESET:
                self._abandon_fishing_for_reset()
            else:
                self.log(
                    "executor: STOP while fishing -- the toon may still be in "
                    "the fishing UI; click its red X before the next START"
                )
                self.phase = self.RUN
                self._fishing = None
            return self._step_run(directive, snapshot, position)
        session = self._fishing
        now = getattr(snapshot, "now", None)
        if session is None or now is None:
            # No clock (a fake tick in the tests): hold still rather than guess.
            return self._parked()

        action = session.update(now, self._fishing_reading())
        self._note_bucket(session)
        self.phase_text = session.describe()
        if session.phase_changed:
            self.log(f"executor: fishing -- {session.describe()}")

        if action == fishing_session.ESCALATE:
            why = session.reason or "the dock cannot be fished"
            # A dock that never served a UI AT ALL is not a broken dock: it
            # is almost always a toon already standing on it.  The fishing UI
            # fires on WALKING ON, so a trip that ended without moving -- the
            # red X, a crash, a watchdog reset -- leaves the toon parked on the
            # boards with no way to ask for it again.  The fix is to step off
            # and walk back; a RESET is the one thing that cannot fix it, since
            # it returns the toon to the same spot it is already standing on
            # (live 2026-08-04, three identical laps, FM-54).
            #
            # The sell trip IS that walk, and it is reused rather than given a
            # phase of its own because it does both jobs at once: it leaves the
            # dock, it empties a bucket that may also be full (the other thing
            # that stops a dock fishing), and `_back_to_the_dock` walks the
            # toon back on afterwards, which is the re-entry. Once per lap, so
            # the recovery cannot become its own loop.
            if session.never_fished and not self._dock_reentry_tried:
                # WHICH of the two reasons is it?  The remedy above only fits
                # one of them, and asserting the wrong one is FM-57: the toon
                # arrived on the spot (0.694 units off the node), was ejected
                # 2.2 units in a single 16 ms tick by ANOTHER PLAYER standing
                # on the one graphed pod, and sat there for the whole timeout
                # -- while the give-up said "the toon may be standing on the
                # dock already", the opposite of what had happened. Stepping
                # off and walking back on cannot free a spot somebody else is
                # occupying, so the lap sold an empty bucket and went round.
                # The controls are OFF for this whole phase, so any movement
                # since arrival is something the game did to the toon.
                drift = _moved(self._dock_arrival_pos, _xy(position))
                if drift is not None and drift >= self.DOCK_DISPLACED_UNITS:
                    # ...and the remedy has to follow the diagnosis, which it
                    # did not until 2026-08-05 (FM-60).  This branch named the
                    # cause correctly and then took the OTHER branch's cure
                    # anyway: it walked to the fisherman, where an empty bucket
                    # buys the greeting line instead of the sell panel, hung
                    # for `appear_timeout_s`, and reset -- twice in one run.
                    # A spot somebody else is standing on is freed by time, and
                    # the reset chain is the only thing here that spends any:
                    # it teleports to the playground and re-drives the whole
                    # approach, by which point the other player has usually
                    # moved.
                    self.log(
                        f"executor: the dock will not fish and the toon is "
                        f"{drift:.1f} units from where the leg left it -- it "
                        f"was pushed off the spot (another toon on the pod?), "
                        f"so re-approaching rather than stepping off"
                    )
                    self._dock_reentry_tried = True
                    if self._return_to_playground(
                        "the pod is occupied - re-approaching the dock",
                        snapshot,
                    ):
                        self._fishing = None
                        self.phase = self.RUN
                        self.phase_text = "returning to the playground"
                        return ExecutorTick(handled=True, release_keys=True)
                    return self._parked()
                else:
                    self.log(
                        "executor: the dock will not fish -- stepping off it "
                        "and walking back on (selling the bucket on the way)"
                    )
                self._dock_reentry_tried = True
                return self._begin_selling("the dock would not serve a UI")
            if self._return_to_playground(f"fishing stuck ({why})", snapshot):
                self._fishing = None
                self.phase = self.RUN
                self.phase_text = "returning to the playground"
                return ExecutorTick(handled=True, release_keys=True)
            # No reset available: the machine has latched its one ESCALATE, so
            # this parks exactly as an un-recovered indoor visit does.
            return self._parked()
        if action == fishing_session.CAST:
            return self._parked(
                ui_action=action,
                ui_point=session.press_point,
                ui_point2=session.release_point,
                ui_label="cast",
            )
        if action == fishing_session.CLICK:
            return self._parked(
                ui_action=action,
                ui_point=session.click_point,
                ui_label=session.click_label,
            )
        if action == fishing_session.DONE:
            return self._begin_selling(session.reason)
        return self._parked()

    def _abandon_fishing_for_reset(self) -> None:
        """A reset is teleporting the toon off the dock: drop the machines.

        Nothing is owed on the way out -- unlike an indoor visit, fishing never
        touched the camera -- and the teleport closes the fishing UI with the
        zone change, so there is no click to pay back either.
        """
        if self._fishing is not None or self._sell is not None:
            self.log(
                "executor: a reset took over during the fishing trip -- "
                "resuming from the playground"
            )
        self.phase = self.RUN
        self._fishing = None
        self._sell = None
        self._at_fisherman = False

    def _begin_selling(self, why: str) -> ExecutorTick:
        """The bucket is done: walk to the fisherman and sell it.

        Unless there is nothing in it.  The fisherman answers an EMPTY bucket
        with his greeting line -- "Come back here to sell fish to the Pet Shop
        for jellybeans" -- and no panel, so `SellStop` waits out its whole
        `appear_timeout_s` and escalates into a reset for a trip that was never
        going to sell anything (FM-60, twice in one run).  The walk itself is
        still made: it is also FM-54's step-off-and-back-on, which is the only
        way to ask a dock the toon is already standing on for a UI again.
        What is skipped is the WAIT.

        "Nothing in it" is judged the strict way the rest of this stack judges
        a reader.  Two things count as fish and BOTH are positive readings: a
        catch card this executor watched land, and a bucket counter actually
        read above zero.  An unread counter is not evidence of an empty bucket
        any more than an unread gag badge is evidence of an empty pouch
        (FM-40), so it says nothing and the trip goes ahead.  The asymmetry is
        cheap in one direction and not the other: a needless walk to the
        fisherman costs a walk, a skipped sale costs the whole bucket.
        """
        self._note_bucket(self._fishing)
        self.log(f"executor: off the dock ({why}) -- walking to the fisherman")
        self._fishing = None
        self.phase = self.SELLING
        self._sell = (
            fishing_session.SellStop() if self._unsold_catches
            else None
        )
        if self._sell is None:
            self.log(
                "executor: nothing in the bucket -- walking to the fisherman "
                "to step off the dock, but not waiting for a sell panel"
            )
        self._at_fisherman = False
        self.phase_text = "walking to the fisherman"
        plan = self.plan
        self._load_side_mission(
            task_missions.build_fisherman_mission(
                getattr(plan, "playground_graph", None),
                getattr(plan, "fisherman_node", None),
                getattr(plan, "fisherman_point", None),
            ),
            self._abandon_sell,
            "walk to the fisherman",
        )
        return self._parked()

    def _note_bucket(self, session: Any) -> None:
        """Remember, as a HIGH-WATER MARK, that there is something to sell.

        Every tick of the lap rather than once at the end, because the
        session's ``bucket`` is the LAST reading and the readings that end a
        bucket are taken while the UI is going away -- so by the time the
        trip is decided the counter has often gone stale or come back 0/20.
        A maximum cannot be undone by that, and it is the right shape anyway:
        fish do not leave the bucket except by being sold.
        """
        if session is None:
            return
        caught = int(getattr(session, "catches", 0) or 0)
        bucket = getattr(session, "bucket", None)
        counted = int(bucket[0]) if bucket is not None else 0
        self._unsold_catches = max(self._unsold_catches, caught, counted)

    def _abandon_sell(self) -> None:
        """The walk to the fisherman would not build.

        Not a task failure by itself -- the bucket is still in the toon's hand
        and the book is what ends the task -- but it IS a dead end: an unsold
        bucket fills and then every cast is refused.  So the machine is told to
        give up, which routes through the ordinary escalation on the next tick.
        """
        if self._sell is not None:
            self._sell.gave_up = True
            self._sell.reason = "no route to the fisherman"

    def _step_selling(
        self, directive: Any, snapshot: Optional[TickSnapshot], position: Any
    ) -> ExecutorTick:
        """Walk to the fisherman, then click *Sell All*.

        The tick is handed BACK while the walk is being driven -- it is an
        ordinary planned mission and there is no second follower here -- and
        claimed from the moment it arrives, for the same terminal-DONE reason
        the dock claims every tick.
        """
        state = getattr(directive, "state", None)
        if state == _RESET:
            self._abandon_fishing_for_reset()
            return self._step_run(directive, snapshot, position)
        if state == _IDLE:
            if self._prev_state == _RESET:
                self._abandon_fishing_for_reset()
            else:
                self.phase = self.RUN
                self._sell = None
                self._at_fisherman = False
            return self._step_run(directive, snapshot, position)
        # ONE read per tick, and it is taken BEFORE the arrival test because
        # the panel is now part of that test (FM-52).
        reading = self._fishing_reading()
        if state == _FAILED and not self._at_fisherman:
            failure = getattr(directive, "failure", None) or "the route failed"
            self._abandon_sell()
            self.log(f"executor: could not walk to the fisherman ({failure})")
        elif not self._at_fisherman:
            # THE PANEL IS THE ARRIVAL. The fisherman's sell panel opens on
            # PROXIMITY -- measured live 2026-08-04, ~2 s of walking before
            # the leg's 2.5-unit radius -- and it covers the F1 coordinate
            # readout: over the recorded walk the coordinates were readable on
            # 1 of 283 panel frames against 30 of 55 without it. So waiting for
            # the mission's own DONE waits on a pose the panel is hiding, the
            # leg can never arrive, and the COORDS_LOST watchdog escalates into
            # a book reset the same panel also blocks (FM-52). `building_exit`
            # carries this lesson already, in the same words: never make the
            # coordinate lock the test for something the screen answers
            # outright, because waiting for one deadlocks.
            if state != _DONE and getattr(reading, "sell_dialogue", None) is None:
                return ExecutorTick(handled=False)      # the loop is driving
            self._at_fisherman = True
            self.log(
                "executor: at the fisherman -- selling the bucket"
                if self._sell is not None else
                "executor: at the fisherman -- nothing to sell, back to the dock"
            )

        sell = self._sell
        now = getattr(snapshot, "now", None)
        if sell is None:
            # An empty-bucket trip: the walk WAS the errand (see
            # `_begin_selling`).  Arriving finishes it, and the dock is where
            # the lap goes on -- never `_begin_verify`, which would ask the
            # book about a bucket that was never fished.
            self._at_fisherman = False
            self._resume_run()
            self._back_to_the_dock()
            return self._parked()
        if now is None:
            return self._parked()
        action = sell.update(now, reading)
        self.phase_text = sell.describe()
        if sell.phase_changed:
            self.log(f"executor: fisherman -- {sell.describe()}")

        if action == fishing_session.ESCALATE or sell.gave_up:
            why = sell.reason or "the bucket could not be sold"
            if self._return_to_playground(f"selling stuck ({why})", snapshot):
                self._sell = None
                self.phase = self.RUN
                self.phase_text = "returning to the playground"
                return ExecutorTick(handled=True, release_keys=True)
            return self._parked()
        if action == fishing_session.CLICK:
            return self._parked(
                ui_action=action, ui_point=sell.click_point,
                ui_label=sell.click_label,
            )
        if action == fishing_session.DONE:
            self._sell = None
            self._unsold_catches = 0
            self.log("executor: bucket sold -- asking the book")
            return self._begin_verify(snapshot, position)
        return self._parked()

    def _back_to_the_dock(self) -> None:
        """The book says the item has not dropped: fish another bucket.

        A fishing task has no tally worth trusting -- what drops is random --
        so this is the loop the book closes, and ``max_fishing_rounds`` is the
        only thing that bounds it.  Past the budget the run parks with the
        count in the reason, because a pond that never yields the item is
        something a human has to look at (the wrong pond, the wrong fish, a
        card the reader mis-parsed), not something more laps will fix.
        """
        plan = self.plan
        if plan is None:
            return
        if self.fishing_rounds >= self.max_fishing_rounds:
            self._park_failed(
                f"fished {self.fishing_rounds} bucket(s) and the book still "
                "lists the task"
            )
            return
        self.phase_text = "back to the fishing dock"
        self._load_side_mission(
            task_missions.build_dock_mission(
                getattr(plan, "playground_graph", None),
                getattr(plan, "dock_node", None),
                getattr(plan, "dock_point", None),
            ),
            self._park_no_dock,
            "walk back to the dock",
        )

    def _park_no_dock(self) -> None:
        self._park_failed("no route back to the fishing dock")

    def _fishing_reading(self) -> Any:
        """This frame's read of the fishing UI, or None for "did not look".

        One reader for both stops of the trip: the fisherman's sell panel is a
        field on the same reading the dock is read from, so a second reader
        would only mean a second throttle and a second copy of the None rule.
        A reader that raises is treated as a skipped look rather than as an
        empty screen -- a broken scan must not be allowed to end a bucket.
        """
        if self.read_fishing is None:
            return None
        try:
            return self.read_fishing()
        except Exception as exc:              # pragma: no cover - defensive
            self.log(f"executor: could not read the fishing UI ({exc!r})")
            return None

    # ------------------------------------------------------------------
    # Task lifecycle
    # ------------------------------------------------------------------

    def _complete_task(self, position: Any) -> None:
        """Ack the current task and queue the next one (or a park)."""
        self.log(f"executor: task complete -- {self.plan.describe if self.plan else ''}")
        self.provider.ack(self.task)
        finished = self.task
        self._done_with = finished
        if not self.auto_next:
            # One task per START, which is the dashboard flow today: park and
            # let the caller re-read the task list. That read is the only honest
            # check a visit gets -- a finished one is usually REPLACED by the
            # next stage of the chain rather than ticked off.
            self._pending = ("park_finished", finished)
            return
        nxt = self.provider.poll()
        if nxt is None:
            self._pending = ("park_done", finished)
            return
        self.task = nxt
        try:
            plan = self._plan_task(nxt, position)
        except task_missions.UnsupportedTaskError as exc:
            # Do NOT ack the next task: park with its reason for the user.
            self._pending = ("park_fail", str(exc))
            return
        except Exception as exc:  # pragma: no cover - defensive
            self._pending = ("park_fail", f"resolve error: {exc!r}")
            return
        self._pending = ("load", plan)

    def _landed_somewhere_unworkable(self) -> Optional[str]:
        """The place the toon is in, if the run cannot route there.  Else None.

        Asked of ``CurrentArea`` rather than of a graph, because the question
        is *where does the toon say it is*.  An area with neither name nor key
        is "I do not know", which is the state a resume is FOR -- silence there
        keeps every existing retry exactly as it was.

        **A KEY IS NO LONGER TAKEN AS PROOF.**  This used to reason that a key
        we have is workable by construction, since the resolver would not have
        planned there otherwise -- true of the six graphed zones and false of a
        Cog HQ courtyard, which has a key, a region and no outbound tunnel in
        the game at all.  The single answer to "can the run continue from here"
        is :func:`task_missions.area_is_workable`, and asking it here is what
        stops this method and the loop's START gate disagreeing about the same
        toon: live 2026-08-09 (``recordings/20260809-114724-flight``) they
        disagreed about Donald's Dock, which has no ``graphs.json`` entry and a
        perfectly good ``data/world/donaldsdock.json``, and the run parked in a
        playground it had just driven for 350 s.

        The import is local for this module's usual reason -- it is on the
        task-planning path -- and a raise is treated as "I do not know", which
        is the pre-existing behaviour for a key.
        """
        area = getattr(self.runner, "current_area", None)
        if area is None:
            return None
        key = getattr(area, "graph_key", None)
        name = getattr(area, "name", None) or None
        if not key:
            return name
        try:
            from ttbot.mission.task_missions import area_is_workable
            workable = area_is_workable(key)
        except Exception:                        # pragma: no cover - defensive
            return None
        return None if workable else (name or key)

    def _after_reset(self, position: Any) -> None:
        """A reset put the toon back in the playground -- retry, don't give up.

        A completed return-to-playground reset leaves the toon in a known,
        perfectly startable place, so abandoning the task there is needlessly
        final: an 8-cog hunt cannot survive a single wrong turn if one stall
        ends the run.  The plan is rebuilt from where the toon NOW is (the
        playground), so the retry drives out through the tunnel again.

        Bounded by ``max_resets`` so a task that resets every time fails loudly
        instead of walking the same doomed route forever.
        """
        if self._complete_after_reset:
            # The reset WAS the walk-out: the visit's conversation had already
            # finished when its exit route died, so the toon has done
            # everything the task wanted and is now parked in the playground.
            # Ack from here rather than drive back to a building with nothing
            # left in it. Does not spend a reset -- nothing is being retried.
            self._complete_after_reset = False
            self.log(
                "executor: back in the playground -- the visit was already "
                "complete, acking"
            )
            self._complete_task(position)
            return
        where = self._landed_somewhere_unworkable()
        if where is not None:
            # THE BOOK CANNOT LEAVE A NEIGHBOURHOOD. "Back to Playground" goes
            # to the playground of the hood the toon is IN, so once a wrong
            # tunnel has dropped it in another one the teleport lands it in
            # that hood's playground and the run still cannot route a step.
            # Live 2026-08-08 (recordings/20260808-154249-flight): a Punchline
            # Place cog hunt took the Donald's Dock tunnel, the escape
            # teleported Barnacle Boulevard -> Donald's Dock Playground, and
            # THIS METHOD then resumed the Punchline Place hunt there -- its
            # `load_mission` cancelling the second escape the loop had just
            # asked for on the same tick, so the run drove on in a hood it has
            # no graph for instead of standing down.
            #
            # Resuming is the thing to refuse. Parking prints the line the
            # supervisor's stand-down watchdog matches, and the honest end of a
            # run that has left the neighbourhood is a human or the map-page
            # teleport nobody has built yet (CLAUDE.md, "next steps" 00).
            self._park_failed(
                f"the reset landed in {where}, which the run cannot route in "
                "-- Back to Playground cannot leave a neighbourhood"
            )
            return
        self._refill_reset_budget()
        self.resets += 1
        self._last_reset_at = self._now
        if self.resets > self.max_resets:
            self._park_failed(
                f"gave up after {self.max_resets} resets back to the playground"
            )
            return
        try:
            plan = self._plan_task(self.task, position)
        except Exception as exc:
            self._park_failed(f"cannot re-plan after reset: {exc}")
            return
        # Carry the progress already made: the defeats counted so far are real.
        self.log(
            f"executor: reset {self.resets}/{self.max_resets} -- resuming "
            f"{plan.describe} from the playground"
        )
        self.phase_text = f"resuming after reset ({self.resets}/{self.max_resets})"
        self._pending = ("resume", plan)

    def _refill_reset_budget(self) -> None:
        """Forget earlier resets once the task has run cleanly for a while.

        See ``reset_budget_refills_after``. Silent when there is nothing to
        forget; loud when there is, because "the budget you thought was spent
        is not" is exactly the kind of thing that should never be inferred from
        a console that says nothing.
        """
        window = self.reset_budget_refills_after
        if not window or not self.resets:
            return
        if self._now is None or self._last_reset_at is None:
            return
        if self._now - self._last_reset_at < window:
            return
        self.log(
            f"executor: {self._now - self._last_reset_at:.0f}s of clean running "
            f"since the last reset -- refilling the reset budget "
            f"(was {self.resets}/{self.max_resets})"
        )
        self.resets = 0

    def _notify_finished(self, task: Any) -> None:
        """Tell the caller a task just finished, with the toon parked.

        The dashboard hangs a fresh task survey off this: the book is the only
        place a finished visit shows up (as a DIFFERENT card), and reading it
        with the runner already parked keeps the book off a moving toon.
        """
        if self.on_finished is None:
            return
        try:
            self.on_finished(task)
        except Exception as exc:      # pragma: no cover - defensive
            self.log(f"executor: on_finished callback failed: {exc!r}")

    def _park_failed(self, reason: str) -> None:
        self.failure_reason = reason
        self.phase_text = f"failed: {reason}"
        self.active = False
        self.phase = None
        self._pending = None
        # Parked means parked: without this, ``auto_start`` re-activates on the
        # task still sitting in ``runner.current_task`` and the run oscillates
        # FAILED -> park -> ACQUIRING -> FAILED forever. A deliberate retry
        # comes through ``offer_plan``, which _activate honours first.
        self._done_with = self.task
        self.log(f"executor: task NOT acked -- {reason}")
        self.runner.park()

    # ------------------------------------------------------------------
    # Resolution + localization
    # ------------------------------------------------------------------

    def _plan_task(self, task: Any, position: Any) -> "task_missions.TaskMissionPlan":
        if task is None:
            # A plan with no task behind it (the synthetic Toon HQ pickup):
            # re-plan from the destination START resolved, or refuse the way
            # every other unplannable case refuses. Handing None to the
            # resolver is what crashed the run (FM-65) -- and a crash here does
            # not just fail the task, it fails it with a Python message on the
            # dashboard and burns the auto repeat guard on the way past.
            dest = self._destination
            if dest is None:
                raise task_missions.UnsupportedTaskError(
                    "no task and no destination to re-plan from"
                )
        else:
            dest = self.resolve_fn(task, self.graph_path)
        if not getattr(dest, "resolvable", False):
            raise task_missions.UnsupportedTaskError(
                dest.reason or "task could not be resolved"
            )
        current_graph = self._current_graph()
        if current_graph is not None:
            # The runner knows which graph the toon is standing in; that decides
            # the approach legs outright (a toon on the wrong street gets walked
            # back through the playground instead of planned in the wrong frame).
            return task_missions.build_task_mission(
                dest, current_graph=current_graph
            )
        on_street = self._start_on_street(dest, position)
        return task_missions.build_task_mission(dest, start_on_street=on_street)

    def _current_graph(self) -> Optional[str]:
        """graphs.json key of the runner's CurrentArea, when it has one."""
        area = getattr(self.runner, "current_area", None)
        return getattr(area, "graph_key", None)

    def _start_on_street(self, dest: Any, position: Any) -> bool:
        """True if the toon is already standing on the destination street.

        Tried first (the task's suggested localization): plan from the current
        position to a probe node on the street graph; success means the toon is
        on that street, so the playground approach leg is dropped.  A missing
        position / planner defaults to False (assume the playground).
        """
        if self.planner_for is None or position is None:
            return False
        try:
            planner = self.planner_for(dest.street)
            planner.plan(position, target_id=self._probe_target(dest, planner))
            return True
        except Exception:
            return False

    @staticmethod
    def _probe_target(dest: Any, planner: Any) -> Any:
        if dest.target_kind == task_resolver.DOOR:
            return dest.door_node
        from ttbot.mission.navigate_mission import adjacent_waypoint
        # A cog hunt probes its first shuttle waypoint, so the label has to come
        # from the destination street's own graph -- hard-coding Loopy Lane's
        # made this raise (-> "not on the street") on every other street.
        labels = task_missions.shuttle_labels(dest.street)
        if not labels:
            raise ValueError(f"{dest.street} has no labelled tunnel to probe")
        return adjacent_waypoint(planner.graph, labels[0])

    # ------------------------------------------------------------------
    # Dashboard text
    # ------------------------------------------------------------------

    def _run_phase_text(self) -> str:
        plan = self.plan
        if plan is None:
            return "starting"
        if plan.kind == "VISIT":
            return f"driving to {plan.building or 'door'}"
        if plan.kind == "FISH":
            return (
                f"heading for the fishing dock "
                f"(lap {max(1, self.fishing_rounds)}/{self.max_fishing_rounds})"
            )
        who = plan.home_target.name if plan.home_target else None
        if not self._count_is_evidence():
            # No requirement to count towards -- say what the toon is doing,
            # not "1/1", which reads as one fight away from done and is not.
            return f"hunting {who or 'cogs'} ({self.defeats} beaten so far)"
        return f"hunting {self.defeats}/{self.required} {who or 'cogs'}"
