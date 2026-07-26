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
runner's outcome and, during the visit-exit phase, steer directly).  Everything
here is pure control flow over a duck-typed runner + provider + callbacks, so it
unit-tests with fakes and no game / GPU.

Phases of a single task
-----------------------
* **RUN** -- the runner is driving the task's mission.
    - a VISIT mission is non-cycling and reaches DONE once the toon is inside
      the target building; the executor then switches to EXIT.
    - a COG mission cycles forever; the executor counts won battles (a
      BATTLE -> ACQUIRING edge while the cog leg is active) and completes the
      task once ``defeat_count`` is reached.  *Identity is NOT verified* -- any
      won battle during the hunt counts, whichever cog it was (a documented
      gap; the homing spec only biases which cog the toon walks into).
* **EXIT** (VISIT only) -- the runner is parked in DONE inside the building; the
  executor drives a :class:`~door_recovery.DoorRecoveryHandler` directly (turn
  180, walk back out the same door, reacquire the street) to finish the visit.
  This assumes the exit is the same door that was entered.

A mission FAILED fails the task (no ack).  An IDLE reached via a *completed*
RESET is NOT a failure: the toon is standing in the playground, a perfectly
startable place, so the executor re-plans from there and carries on with the
same task (``max_resets`` times; see :meth:`TaskExecutor._after_reset`).  Any
other IDLE is a user STOP -> abort quietly (no ack), so a later START retries.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from mission_contracts import HandlerResult, TickSnapshot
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
    EXIT = "EXIT"

    def __init__(
        self,
        runner: Any,
        *,
        provider: Any,
        on_load: Callable[[Any], None],
        exit_handler: Any,
        graph_path: Path | str = task_resolver.GRAPHS_JSON,
        planner_for: Optional[Callable[[str], Any]] = None,
        resolve_fn: Callable[..., Any] = task_resolver.resolve,
        auto_start: bool = False,
        max_resets: int = 3,
        log: Callable[..., None] = print,
    ) -> None:
        self.runner = runner
        self.provider = provider
        self.on_load = on_load
        self.exit_handler = exit_handler
        self.graph_path = Path(graph_path)
        self.planner_for = planner_for
        self.resolve_fn = resolve_fn
        self.auto_start = auto_start
        self.max_resets = max_resets
        self.log = log

        self.active = False
        self.phase: Optional[str] = None
        self.task: Any = None
        self.plan: Optional[task_missions.TaskMissionPlan] = None
        self.defeats = 0
        self.resets = 0
        self.failure_reason: Optional[str] = None
        self.phase_text: Optional[str] = None
        self._prev_state: Optional[str] = None
        self._pending: Optional[tuple] = None
        self._last_position: Any = None
        self._offered: Optional[task_missions.TaskMissionPlan] = None

    # ------------------------------------------------------------------
    # Pre-update: activation + deferred mission swaps (must precede update)
    # ------------------------------------------------------------------

    def pre_update(self, position: Any = None) -> None:
        self._last_position = position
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
        if task is None:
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
        elif kind == "park_done":
            self.phase_text = "all tasks complete"
            self.active = False
            self.phase = None
            self.runner.park()
        elif kind == "park_fail":
            self._park_failed(pending[1])
        elif kind == "resume":
            # Same task, fresh plan, defeats so far preserved (see _after_reset).
            defeats, resets = self.defeats, self.resets
            self._start_plan(pending[1])
            self.defeats, self.resets = defeats, resets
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
        if self.phase == self.EXIT:
            tick = self._step_exit(snapshot, position)
        else:
            tick = self._step_run(directive, snapshot, position)
        self._prev_state = state
        return tick

    def _step_run(
        self, directive: Any, snapshot: Optional[TickSnapshot], position: Any
    ) -> ExecutorTick:
        state = getattr(directive, "state", None)

        # A won battle (BATTLE -> ACQUIRING) while hunting counts one defeat.
        if (
            self.plan is not None
            and self.plan.kind == "COG"
            and self._prev_state == _BATTLE
            and state == _ACQUIRING
        ):
            self.defeats += 1
            self.log(
                f"executor: battle done, defeats {self.defeats}/"
                f"{self.plan.defeat_count}"
            )
            self.phase_text = self._run_phase_text()
            if self.defeats >= (self.plan.defeat_count or 1):
                self._complete_task(position)
                return ExecutorTick(handled=True, release_keys=True)

        if state == _DONE:
            if self.plan is not None and self.plan.kind == "VISIT":
                # Inside the building: hand off to the exit phase.
                self.phase = self.EXIT
                self.phase_text = "exiting building"
                if snapshot is not None:
                    self.exit_handler.enter(snapshot)
                return self._step_exit(snapshot, position)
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

    def _step_exit(
        self, snapshot: Optional[TickSnapshot], position: Any
    ) -> ExecutorTick:
        if snapshot is None:
            # No perception context (only reachable from a direct caller); wait.
            return ExecutorTick(handled=True, release_keys=True)
        result = self.exit_handler.step(snapshot)
        if result.status == HandlerResult.DONE:
            self.log("executor: exited building")
            self._complete_task(position)
            return ExecutorTick(handled=True, release_keys=True)
        if result.status == HandlerResult.ESCALATE:
            self._park_failed(
                "exit failed: " + (result.detail or "could not leave building")
            )
            return ExecutorTick(handled=True, release_keys=True)
        # BUSY: mirror the runner's handler-command application precedence.
        self.phase_text = "exiting building"
        return ExecutorTick(
            handled=True,
            command=result.command,
            hold_forward=result.hold_forward,
            release_keys=result.release_keys,
            controls_enabled=True,
        )

    # ------------------------------------------------------------------
    # Task lifecycle
    # ------------------------------------------------------------------

    def _complete_task(self, position: Any) -> None:
        """Ack the current task and queue the next one (or a park)."""
        self.log(f"executor: task complete -- {self.plan.describe if self.plan else ''}")
        self.provider.ack(self.task)
        nxt = self.provider.poll()
        if nxt is None:
            self._pending = ("park_done",)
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

    def _park_failed(self, reason: str) -> None:
        self.failure_reason = reason
        self.phase_text = f"failed: {reason}"
        self.active = False
        self.phase = None
        self._pending = None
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
        return adjacent_waypoint(planner.graph, task_missions._SHUTTLE_A)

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
        return f"hunting {self.defeats}/{plan.defeat_count} {who or 'cogs'}"
