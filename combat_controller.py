"""Battle controller loop: vision -> policy -> clicks, round by round.

Flow per battle:

    wait for stable CHOOSING (multi-frame agreement)
        -> policy.choose(state)
        -> execute clicks (gag [+ target], or pass/run/sos)
        -> wait for the phase to leave CHOOSING (round movie plays)
    ... repeat until NOT_IN_BATTLE stays stable for a couple of seconds.

Battle reading is turn-based, so the loop favors robustness over speed:
phases must agree across consecutive reads before they are acted on.  The
one exception is the turn timer -- when it is readable and low the
controller acts on the current single read rather than deliberate into a
timeout.

Escape is the emergency stop, consistent with the rest of the repo
(``street_runtime.escape_pressed``; imported lazily so game-free tests can
inject their own).

Entry point for later orchestration::

    summary = run_battle(capture, policy, dry_run=True)

CLI (needs the game window)::

    .\\venv\\Scripts\\python.exe combat_controller.py [--live] [--window NAME]
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field

from combat_vision import (
    BattleState, CombatVision, CHOOSING, IN_BATTLE_WAITING, NOT_IN_BATTLE,
)
from combat_actions import CombatActions
from combat_policy import CombatAction, CombatPolicy, SimpleTTCPolicy


def _default_escape_pressed() -> bool:
    from street_runtime import escape_pressed      # lazy: pulls in win32
    return escape_pressed()


class PhaseTracker:
    """Multi-frame phase agreement: a phase is only trusted after it has
    been seen ``agreement`` times in a row."""

    def __init__(self, agreement: int = 2) -> None:
        self.agreement = max(1, agreement)
        self._last: str | None = None
        self._run = 0
        self.stable: str | None = None

    def update(self, phase: str) -> str | None:
        if phase == self._last:
            self._run += 1
        else:
            self._last = phase
            self._run = 1
        if self._run >= self.agreement:
            self.stable = phase
        return self.stable


@dataclass
class BattleSummary:
    rounds: int = 0
    actions: list[str] = field(default_factory=list)
    outcome: str = "unknown"       # "exited" | "escape" | "max-rounds"
    last_state: BattleState | None = None


def run_battle(
    capture,
    policy: CombatPolicy | None = None,
    actions: CombatActions | None = None,
    *,
    vision: CombatVision | None = None,
    dry_run: bool = True,
    agreement: int = 2,
    tick: float = 0.4,
    exit_stable_s: float = 2.0,
    act_below_timer: int = 6,
    max_rounds: int = 60,
    max_wait_ticks: int = 150,
    escape_fn=None,
    log=print,
) -> BattleSummary:
    """Run one battle to completion.  Returns a :class:`BattleSummary`.

    ``capture`` needs ``get_screenshot() -> BGR ndarray`` (DXCamCapture
    compatible).  All collaborators are injectable for tests.
    """
    policy = policy or SimpleTTCPolicy()
    vision = vision or CombatVision()
    if actions is None:
        frame = capture.get_screenshot()
        fh, fw = frame.shape[:2]
        offset = (getattr(capture, "offset_x", 0),
                  getattr(capture, "offset_y", 0))
        actions = CombatActions(frame_size=(fw, fh), offset=offset,
                                dry_run=dry_run, log=log)
    escape_fn = escape_fn or _default_escape_pressed

    summary = BattleSummary()
    tracker = PhaseTracker(agreement)
    not_in_battle_since: float | None = None
    waiting_for_phase_change = False
    idle_ticks = 0

    while True:
        if escape_fn():
            log("combat: escape pressed, stopping")
            summary.outcome = "escape"
            return summary

        frame = capture.get_screenshot()
        state = vision.analyze(frame)
        summary.last_state = state
        stable = tracker.update(state.phase)

        # --- battle exit: NOT_IN_BATTLE stable for a couple of seconds
        if stable == NOT_IN_BATTLE and state.phase == NOT_IN_BATTLE:
            if not_in_battle_since is None:
                not_in_battle_since = time.monotonic()
            elif time.monotonic() - not_in_battle_since >= exit_stable_s:
                summary.outcome = "exited"
                log(f"combat: battle over after {summary.rounds} round(s)")
                return summary
        else:
            not_in_battle_since = None

        # --- act?
        timer_urgent = (
            state.phase == CHOOSING
            and state.timer_seconds is not None
            and state.timer_confidence >= 0.6
            and state.timer_seconds <= act_below_timer)
        if state.phase == CHOOSING and (stable == CHOOSING or timer_urgent):
            if not waiting_for_phase_change:
                if timer_urgent and stable != CHOOSING:
                    log(f"combat: timer at {state.timer_seconds}s -- acting "
                        "without full phase agreement")
                actions.set_panel_bbox(state.panel_bbox)
                action = policy.choose(state)
                log(f"combat: round {summary.rounds + 1}: "
                    f"{action.describe()}")
                _execute(action, state, actions)
                summary.rounds += 1
                summary.actions.append(action.describe())
                waiting_for_phase_change = True
                idle_ticks = 0
                if summary.rounds >= max_rounds:
                    summary.outcome = "max-rounds"
                    return summary
        elif state.phase != CHOOSING:
            waiting_for_phase_change = False

        idle_ticks += 1
        if idle_ticks > max_wait_ticks:
            log("combat: no phase progress, giving up")
            summary.outcome = "stalled"
            return summary
        if tick > 0:
            time.sleep(tick)


def _execute(action: CombatAction, state: BattleState,
             actions: CombatActions) -> None:
    if action.kind == "gag":
        actions.click_gag(action.track, action.slot)
        if action.target is not None:
            # UNVERIFIED target-selection UI -- see combat_actions
            plate = None
            if 0 <= action.target < len(state.cogs):
                plate = state.cogs[action.target].plate_bbox
            actions.click_cog_target(action.target, plate)
    elif action.kind == "pass":
        actions.click_pass()
    elif action.kind == "run":
        actions.click_run()
    elif action.kind == "sos":
        actions.click_sos()
    else:
        raise ValueError(f"unknown action kind {action.kind!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the combat loop")
    ap.add_argument("--live", action="store_true",
                    help="actually click (default is dry-run logging)")
    ap.add_argument("--window", default="Toontown Rewritten")
    args = ap.parse_args()
    from dxcam_capture import DXCamCapture
    capture = DXCamCapture(args.window)
    summary = run_battle(capture, SimpleTTCPolicy(),
                         dry_run=not args.live)
    print(f"outcome={summary.outcome} rounds={summary.rounds}")
    for a in summary.actions:
        print(" ", a)


if __name__ == "__main__":
    main()
