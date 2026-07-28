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
* **INSIDE** (VISIT only) -- the runner is parked in DONE inside the building
  and the executor holds still with the controls off, because **the indoor half
  is the user's**: walking to the NPC and clicking through the dialogue is what
  actually completes a visit, and the bot cannot do either yet.  It waits for
  the user to walk back OUT (``building_exit.BuildingExitWatcher``, one door
  blackout in, one out) and only then treats the visit as over.

  *Entering the building is not completing the task.*  The executor used to
  drive a :class:`~door_recovery.DoorRecoveryHandler` straight back out of the
  door and ack, so a Toon HQ task was "complete" the moment the toon stepped
  inside -- before the NPC had said a word, and with the bot walking the toon
  out from under the user.  A visit is never verified against the book (a visit
  card carries no progress bar, and a finished one is usually *replaced* by the
  next stage of the chain), so the honest signal is the task list itself: on the
  way out the run parks and the caller re-reads the tasks (``on_finished``).

A mission FAILED fails the task (no ack).  An IDLE reached via a *completed*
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

import battle_report
from building_exit import BuildingExitWatcher
from mission_contracts import TickSnapshot
from navigation import ControlCommand
import task_missions
import task_resolver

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
# States with a handler driving the toon. None of them can be verified through:
# the book must not be opened while a fight, a book reset, a door walk-out or a
# planned book teleport is in flight (both book states drive the book
# themselves), and a read taken during one is worthless anyway.
_HANDLER_STATES = (_BATTLE, _RESET, _RECOVER_DOOR, _RETURNING)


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
    """

    handled: bool = False
    command: Optional[ControlCommand] = None
    hold_forward: bool = False
    release_keys: bool = False
    controls_enabled: bool = True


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
        verifier: Optional[Any] = None,
        verify_timeout: float = 45.0,
        max_verify_rounds: int = 6,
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
        self.verifier = verifier
        self.verify_timeout = verify_timeout
        # How many times the book may CONTRADICT the tally before the run is
        # parked. Deferred checks (a battle, a reset) do not count against it.
        self.max_verify_rounds = max_verify_rounds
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
        self._verify_started = False
        self._verify_since: Optional[float] = None
        self.resets = 0
        self.failure_reason: Optional[str] = None
        self.phase_text: Optional[str] = None
        self._prev_state: Optional[str] = None
        self._pending: Optional[tuple] = None
        self._last_position: Any = None
        self._offered: Optional[task_missions.TaskMissionPlan] = None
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
        # the door blackout back out (INSIDE phase).
        self._exit_watcher: Optional[BuildingExitWatcher] = None

    # ------------------------------------------------------------------
    # Pre-update: activation + deferred mission swaps (must precede update)
    # ------------------------------------------------------------------

    @property
    def held(self) -> bool:
        return self._held_reason is not None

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

    def offer_plan(self, task: Any, plan: "task_missions.TaskMissionPlan") -> None:
        """Adopt a plan the dashboard's START already built AND loaded.

        START does its own resolve-and-load so it can refuse on the dashboard
        before the toon moves.  Without this hand-off the executor would
        re-resolve the very same task on its next ``pre_update`` and load a
        second mission over the top -- and a resolver hiccup there would park a
        run the user had just started.
        """
        self.task = task
        self._offered = plan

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
        self.defeats = 0
        self.required = plan.defeat_count
        self.verify_rounds = 0
        self._verify_started = False
        self._verify_since = None
        self.resets = 0
        self.failure_reason = None
        self._prev_state = None
        self.runner.current_task = self.task
        self.phase_text = self._run_phase_text()
        self.log(f"executor: starting task {plan.kind} -- {plan.describe}")
        if load:
            self.on_load(plan.mission)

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
            self.runner.park()
            self._notify_finished(pending[1] if len(pending) > 1 else None)
        elif kind == "park_fail":
            self._park_failed(pending[1])
        elif kind == "resume":
            # Same task, fresh plan, defeats so far preserved (see _after_reset)
            # along with anything a book verification already calibrated.
            defeats, resets = self.defeats, self.resets
            required, rounds = self.required, self.verify_rounds
            self._start_plan(pending[1])
            self.defeats, self.resets = defeats, resets
            self.required, self.verify_rounds = required, rounds
            self.phase_text = self._run_phase_text()

    # ------------------------------------------------------------------
    # Post-update: observe the runner + drive the exit phase
    # ------------------------------------------------------------------

    def post_update(
        self, directive: Any, snapshot: Optional[TickSnapshot], position: Any = None
    ) -> ExecutorTick:
        if position is not None:
            self._last_position = position
        if not self.active:
            return ExecutorTick(handled=False)
        state = getattr(directive, "state", None)
        if self.phase == self.INSIDE:
            tick = self._step_inside(directive, snapshot, position)
        elif self.phase == self.VERIFY:
            tick = self._step_verify(directive, snapshot, position)
        else:
            tick = self._step_run(directive, snapshot, position)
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

    def _defeat_counts(self) -> tuple[bool, str]:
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
        """
        report = self._battle_report()
        if report is None:
            return True, ""
        home = getattr(self.plan, "home_target", None)
        verdict = battle_report.hunt_verdict(
            report,
            min_level=getattr(home, "min_level", None),
            allowed_names=getattr(home, "names", ()) or (),
        )
        return bool(verdict.counts), verdict.reason

    def _step_run(
        self, directive: Any, snapshot: Optional[TickSnapshot], position: Any
    ) -> ExecutorTick:
        state = getattr(directive, "state", None)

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
            self.defeats += 1
            self.log(
                f"executor: battle done, defeats {self.defeats}/{self.required}"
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
                return self._begin_inside(directive, snapshot, position)
            # A cycling COG mission should not reach DONE; treat it as complete.
            self._complete_task(position)
            return ExecutorTick(handled=True, release_keys=True)

        if state == _FAILED:
            self._park_failed(getattr(directive, "failure", None) or "mission failed")
            return ExecutorTick(handled=True, release_keys=True)

        if state == _IDLE:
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
            self._complete_task(position)
            return ExecutorTick(handled=True, release_keys=True)
        self.phase = self.VERIFY
        self._verify_started = False
        self._verify_since = getattr(snapshot, "now", None)
        self.phase_text = f"checking the book ({self.defeats}/{self.required})"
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
            # read. Drop the check and let the handler run; a won battle
            # re-triggers it, and a completed reset resumes the hunt.
            self.log(f"executor: {state} during verification -- deferring the check")
            self._resume_run()
            return ExecutorTick(handled=False)
        if state == _FAILED:
            self._park_failed(getattr(directive, "failure", None) or "mission failed")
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
                self.log("executor: the task is off the book's page -- complete")
                self._complete_task(position)
            elif reading.pending is True and not self._count_is_evidence():
                # The expected answer while a countless hunt is still running:
                # keep going, and do NOT spend a verify round on it.
                self.log("executor: the book still lists the task -- back to hunting")
                self._resume_run()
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
        self.defeats = banked

        if self.defeats >= (self.required or 1):
            self.log(f"executor: book confirms {banked}/{needed} -- task complete")
            self._complete_task(position)
            return ExecutorTick(handled=True, release_keys=True)

        # Counted only here, on an actual disagreement -- a check deferred by a
        # battle or a reset must not spend one.
        self.verify_rounds += 1
        if self.verify_rounds >= self.max_verify_rounds:
            # The tally and the book have now disagreed this many times, so the
            # count is wrong systematically (defeating the wrong cog for a
            # WANTED task looks exactly like this) -- stop and say so.
            self._park_failed(
                f"the book still reads {banked}/{needed} after "
                f"{self.verify_rounds} checks -- the defeats are not counting"
            )
            return ExecutorTick(handled=True, release_keys=True)

        self.log(f"executor: not done ({banked}/{needed}) -- back to hunting")
        self._resume_run()
        return ExecutorTick(handled=True, release_keys=True)

    def _verify_wait(self, now: Optional[float], position: Any) -> ExecutorTick:
        """Stand still while the read runs -- unless it has run too long."""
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
            self._resume_run()
            return
        self.log(f"executor: verification inconclusive ({why}) -- trusting my count")
        self._complete_task(position)

    def _resume_run(self) -> None:
        self.phase = self.RUN
        self._verify_started = False
        self._verify_since = None
        self.phase_text = self._run_phase_text()

    # ------------------------------------------------------------------
    # Inside the building: the user's half of a visit
    # ------------------------------------------------------------------

    def _begin_inside(
        self, directive: Any, snapshot: Optional[TickSnapshot], position: Any
    ) -> ExecutorTick:
        """Park inside the building and start watching for the walk back out."""
        self.phase = self.INSIDE
        self.phase_text = "inside - talk to the NPC, I'll wait"
        # Armed mid-entry-blackout: DONE lands on the entry blackout's FIRST
        # frame, so that blackout is already on screen and must not be counted
        # as the way out.
        self._exit_watcher = BuildingExitWatcher(
            confirm_s=self.exit_confirm_s, entering=True
        )
        self.log(
            "executor: inside the building -- waiting for you to come back out"
        )
        return self._step_inside(directive, snapshot, position)

    def _step_inside(
        self, directive: Any, snapshot: Optional[TickSnapshot], position: Any
    ) -> ExecutorTick:
        state = getattr(directive, "state", None)
        if state == _FAILED:
            self._park_failed(
                getattr(directive, "failure", None) or "mission failed"
            )
            return ExecutorTick(handled=True, release_keys=True)
        if state == _IDLE:
            # STOP (or a reset) while the toon was inside: hand back to the RUN
            # handling, which knows the difference. Not acked either way.
            self.phase = self.RUN
            self._exit_watcher = None
            return self._step_run(directive, snapshot, position)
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
        self.resets += 1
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
        from navigate_mission import adjacent_waypoint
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
        who = plan.home_target.name if plan.home_target else None
        if not self._count_is_evidence():
            # No requirement to count towards -- say what the toon is doing,
            # not "1/1", which reads as one fight away from done and is not.
            return f"hunting {who or 'cogs'} ({self.defeats} beaten so far)"
        return f"hunting {self.defeats}/{self.required} {who or 'cogs'}"
