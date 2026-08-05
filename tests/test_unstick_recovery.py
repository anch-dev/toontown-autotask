"""Tests for the RECOVER_STUCK handler (unstick_recovery.py) and its wiring.

Synthetic snapshots over an injected clock, so nothing here needs the game, a
GPU or cv2.  Three groups:

  * the manoeuvre itself -- the growing, alternating turn, the surge, the jump
    duty cycle, and what counts as having broken free;
  * the FSM wiring -- STALLED reaches RECOVER_STUCK, an exhausted handler still
    ends up in RESET, and with NO handler registered a stall reaches RESET as
    it always did;
  * the key seam -- ``HandlerResult.jump`` reaching ``KeyController`` as a real
    Ctrl press, and never being left held.
"""

from __future__ import annotations

import unittest

from ttbot.mission.mission_contracts import (
    DRIVING,
    RECOVER_STUCK,
    AnomalyEvent,
    AnomalyKind,
    HandlerResult,
    TickSnapshot,
)
from ttbot.recovery.unstick_recovery import SURGE, TURN, UnstickRecovery


def snap(
    now: float,
    *,
    state: str = RECOVER_STUCK,
    position=(0.0, 0.0),
    coordinates_ready: bool = True,
    dead_reckoned: bool = False,
) -> TickSnapshot:
    return TickSnapshot(
        now=now,
        state=state,
        leg_index=0,
        leg_description="leg",
        frame="frame",
        position=position,
        heading=0.0,
        coordinates_ready=coordinates_ready,
        dead_reckoned=dead_reckoned,
    )


def handler(**kwargs) -> UnstickRecovery:
    kwargs.setdefault("log", lambda *_: None)
    return UnstickRecovery(**kwargs)


def enter(h: UnstickRecovery, now: float = 0.0, **kwargs) -> None:
    h.enter(snap(now, **kwargs))


class ManoeuvreTests(unittest.TestCase):
    def test_first_round_drives_forward_and_turns_left(self) -> None:
        h = handler()
        enter(h)
        result = h.step(snap(0.0))
        self.assertEqual(result.status, HandlerResult.BUSY)
        self.assertTrue(result.command.forward)
        self.assertTrue(result.command.left)
        self.assertFalse(result.command.right)
        # Keys must NOT be released on a tick that also issues a command, or
        # the live loop stops them and re-presses them every tick.
        self.assertFalse(result.release_keys)

    def test_the_turn_grows_and_alternates(self) -> None:
        h = handler(turn_seconds=0.4, turn_max_seconds=2.0)
        enter(h)
        lengths, directions = [], []
        for round_index in range(1, 6):
            h.round = round_index
            lengths.append(h._turn_length())
            directions.append(h._turn_direction())
        for measured, expected in zip(lengths, [0.4, 0.8, 1.2, 1.6, 2.0]):
            self.assertAlmostEqual(measured, expected)
        self.assertEqual(directions, [1, -1, 1, -1, 1])

    def test_the_turn_is_capped(self) -> None:
        h = handler(turn_seconds=0.4, turn_max_seconds=1.0)
        h.round = 9
        self.assertEqual(h._turn_length(), 1.0)

    def test_turn_gives_way_to_a_straight_surge(self) -> None:
        h = handler(turn_seconds=0.5, surge_seconds=1.0)
        enter(h)
        h.step(snap(0.4))
        self.assertEqual(h._phase, TURN)
        result = h.step(snap(0.6))
        self.assertEqual(h._phase, SURGE)
        self.assertTrue(result.command.forward)
        self.assertFalse(result.command.left)
        self.assertFalse(result.command.right)

    def test_a_completed_attempt_escalates_the_next_turn(self) -> None:
        h = handler(turn_seconds=0.5, surge_seconds=1.0)
        enter(h)
        h.step(snap(0.6))                 # -> SURGE
        result = h.step(snap(1.7))        # surge over -> round 2, turning right
        self.assertEqual(h.round, 2)
        self.assertEqual(h._phase, TURN)
        self.assertTrue(result.command.right)

    def test_jump_pulses_rather_than_staying_down(self) -> None:
        h = handler(jump_on=0.3, jump_off=0.2, turn_seconds=2.0)
        enter(h)
        jumps = [h.step(snap(t / 10.0)).jump for t in range(10)]
        self.assertIn(True, jumps)
        self.assertIn(False, jumps)
        # ON first: the first tick of a manoeuvre is a jump.
        self.assertTrue(jumps[0])


class EscapeTests(unittest.TestCase):
    def test_moving_clear_reports_done(self) -> None:
        h = handler(escape_units=8.0)
        enter(h, position=(100.0, 100.0))
        self.assertEqual(
            h.step(snap(0.5, position=(104.0, 100.0))).status,
            HandlerResult.BUSY,
        )
        result = h.step(snap(1.0, position=(110.0, 100.0)))
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertIn("unstuck", result.detail)

    def test_a_reckoned_pose_never_counts_as_escape(self) -> None:
        # The bridge integrates the keys THIS handler is holding: it reports a
        # toon walking forward at 20 units/s into the wall that stopped it.
        h = handler(escape_units=8.0)
        enter(h, position=(0.0, 0.0))
        result = h.step(snap(1.0, position=(60.0, 0.0), dead_reckoned=True))
        self.assertEqual(result.status, HandlerResult.BUSY)

    def test_a_lost_lock_never_counts_as_escape(self) -> None:
        h = handler(escape_units=8.0)
        enter(h, position=(0.0, 0.0))
        result = h.step(
            snap(1.0, position=(60.0, 0.0), coordinates_ready=False)
        )
        self.assertEqual(result.status, HandlerResult.BUSY)

    def test_progress_is_measured_from_the_ENTRY_pose(self) -> None:
        # A toon shuffling back and forth against the geometry covers ground
        # every round and gets nowhere: every round is measured against where
        # the recovery started, not against the previous tick.
        h = handler(escape_units=8.0, max_rounds=3,
                    turn_seconds=0.2, surge_seconds=0.2)
        enter(h, position=(0.0, 0.0))
        now = 0.0
        result = h.step(snap(now, position=(0.0, 0.0)))
        for step in range(20):
            now += 0.25
            x = 4.0 if step % 2 else -4.0     # 8 units travelled per pair...
            result = h.step(snap(now, position=(x, 0.0)))
            if result.status != HandlerResult.BUSY:
                break
        self.assertEqual(result.status, HandlerResult.ESCALATE)  # ...0 gained


class BudgetTests(unittest.TestCase):
    def _burn(self, h: UnstickRecovery, start: float = 0.0) -> HandlerResult:
        """Run rounds until the handler stops reporting BUSY."""
        now = start
        result = h.step(snap(now))
        while result.status == HandlerResult.BUSY and now < start + 60.0:
            now += 0.25
            result = h.step(snap(now))
        return result

    def test_a_spent_budget_escalates_to_the_reset(self) -> None:
        h = handler(max_rounds=3, turn_seconds=0.2, surge_seconds=0.3)
        enter(h)
        result = self._burn(h)
        self.assertEqual(result.status, HandlerResult.ESCALATE)
        self.assertIn("3 unstick rounds", result.detail)

    def test_the_entry_clock_is_a_backstop(self) -> None:
        h = handler(max_rounds=99, max_entry_seconds=2.0,
                    turn_seconds=0.2, surge_seconds=0.3)
        enter(h)
        result = self._burn(h)
        self.assertEqual(result.status, HandlerResult.ESCALATE)
        self.assertIn("without breaking free", result.detail)

    def test_rounds_carry_across_a_re_entry(self) -> None:
        # Broke free, drove four seconds, wedged again: resume at the next turn
        # size up rather than re-trying the nudge that already failed.
        h = handler(turn_seconds=0.4, surge_seconds=0.4)
        enter(h, 0.0)
        h.step(snap(0.5))            # -> SURGE
        h.step(snap(1.0))            # -> round 2
        h.exit(snap(1.0))
        enter(h, 5.0)
        self.assertEqual(h.round, 3)

    def test_a_quiet_gap_clears_the_budget(self) -> None:
        h = handler(budget_reset_after=60.0)
        enter(h, 0.0)
        h.exit(snap(1.0))
        enter(h, 200.0)
        self.assertEqual(h.round, 1)

    def test_escalating_clears_the_budget(self) -> None:
        # The reset relocates the toon, so whatever it was caught on is no
        # longer its problem: the next stall gets the cheap nudge again.
        h = handler(max_rounds=2, turn_seconds=0.2, surge_seconds=0.2)
        enter(h)
        self._burn(h)
        self.assertEqual(h.round, 0)


# ---------------------------------------------------------------------------
# FSM wiring
# ---------------------------------------------------------------------------

class _OneShotStall:
    """Fires STALLED on the first DRIVING tick it sees, then never again."""

    def __init__(self) -> None:
        self.fired = False

    def check(self, snapshot):
        if self.fired or snapshot.state != DRIVING:
            return None
        self.fired = True
        return AnomalyEvent(AnomalyKind.STALLED, detail="soft stall")


class StuckFlowTests(unittest.TestCase):
    def _runner(self, handler_for=None):
        from ttbot.mission.navigate_mission import (
            LabelTarget,
            Leg,
            Mission,
            MissionRunner,
            Observation,
        )

        handlers = (
            {} if handler_for is None
            else {MissionRunner.RECOVER_STUCK: handler_for}
        )
        mission = Mission(
            name="t", legs=(Leg("loopylane", LabelTarget("mml-tunnel")),)
        )
        runner = MissionRunner(
            mission, detectors=[_OneShotStall()], handlers=handlers
        )
        return runner, MissionRunner, Observation

    @staticmethod
    def _tick(runner, Observation, now, position=(0.0, 0.0)):
        return runner.update(
            Observation(now=now, coordinates_ready=True),
            snap(now, state=runner.state, position=position),
        )

    def test_the_state_is_dispatched_and_has_a_status_line(self) -> None:
        from ttbot.mission.navigate_mission import MissionRunner

        self.assertIn(MissionRunner.RECOVER_STUCK, MissionRunner.HANDLER_STATES)
        self.assertIn(MissionRunner.RECOVER_STUCK, MissionRunner.STATUS)

    def test_a_stall_wiggles_free_and_resumes_the_leg(self) -> None:
        runner, MissionRunner, Observation = self._runner(
            handler(escape_units=8.0)
        )
        self._tick(runner, Observation, 0.0)
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        self._tick(runner, Observation, 1.0)
        self.assertEqual(runner.state, MissionRunner.RECOVER_STUCK)
        directive = self._tick(runner, Observation, 1.1)
        self.assertEqual(runner.state, MissionRunner.RECOVER_STUCK)
        # The manoeuvre reaches the keys: a steering command, a jump, and no
        # key release.
        self.assertIsNotNone(directive.handler_command)
        self.assertTrue(directive.handler_command.forward)
        self.assertTrue(directive.jump)
        self.assertFalse(directive.release_keys)
        self.assertIn("UNSTICKING", directive.status)
        # Broke free: back to ACQUIRING to re-plan, never near the reset.
        directive = self._tick(runner, Observation, 1.4, position=(40.0, 0.0))
        self.assertEqual(runner.state, MissionRunner.ACQUIRING)
        self.assertFalse(directive.jump)

    def test_an_exhausted_unstick_still_reaches_the_reset(self) -> None:
        runner, MissionRunner, Observation = self._runner(
            handler(max_rounds=1, turn_seconds=0.2, surge_seconds=0.2)
        )
        self._tick(runner, Observation, 0.0)
        self._tick(runner, Observation, 1.0)
        self.assertEqual(runner.state, MissionRunner.RECOVER_STUCK)
        now = 1.0
        while runner.state == MissionRunner.RECOVER_STUCK and now < 10.0:
            now += 0.25
            self._tick(runner, Observation, now)
        # No RESET handler registered, so the stub reports DONE -> parked in
        # IDLE with controls off: the return-to-playground policy's own tail.
        self.assertIn(
            runner.state, (MissionRunner.RESET, MissionRunner.IDLE)
        )

    def test_without_a_handler_a_stall_resets_as_it_always_did(self) -> None:
        # The default stub escalates on its first step, so --no-unstick (and
        # every caller that registers nothing) keeps the pre-unstick behaviour.
        runner, MissionRunner, Observation = self._runner()
        self._tick(runner, Observation, 0.0)
        self._tick(runner, Observation, 1.0)
        self.assertEqual(runner.state, MissionRunner.RECOVER_STUCK)
        self._tick(runner, Observation, 1.1)
        self.assertIn(runner.state, (MissionRunner.RESET, MissionRunner.IDLE))


# ---------------------------------------------------------------------------
# The key seam: HandlerResult.jump -> KeyController -> Ctrl
# ---------------------------------------------------------------------------

class _FakePg:
    def __init__(self) -> None:
        self.events = []

    def keyDown(self, key) -> None:
        self.events.append(("down", key))

    def keyUp(self, key) -> None:
        self.events.append(("up", key))


class JumpKeyTests(unittest.TestCase):
    def setUp(self) -> None:
        from ttbot.mission import street_runtime
        self.module = street_runtime
        self.pg = _FakePg()
        self._real_pg = street_runtime.pg
        street_runtime.pg = self.pg
        self.controller = street_runtime.KeyController(enabled=True)

    def tearDown(self) -> None:
        self.module.pg = self._real_pg

    def test_jump_presses_and_releases_ctrl(self) -> None:
        self.controller.set_jump(True)
        self.assertIn(("down", "ctrl"), self.pg.events)
        self.pg.events.clear()
        self.controller.set_jump(False)
        self.assertEqual(self.pg.events, [("up", "ctrl")])

    def test_stopping_releases_the_jump(self) -> None:
        self.controller.set_jump(True)
        self.pg.events.clear()
        self.controller.stop()
        self.assertIn(("up", "ctrl"), self.pg.events)
        self.assertFalse(self.controller.jump)

    def test_disabling_output_releases_the_jump(self) -> None:
        self.controller.set_jump(True)
        self.controller.set_enabled(False)
        self.assertFalse(self.controller.jump)
        self.pg.events.clear()
        self.controller.set_jump(True)
        self.assertEqual(self.pg.events, [])   # gated off, nothing sent

    def test_steering_does_not_touch_the_jump_key(self) -> None:
        from ttbot.navigation.navigation import ControlCommand

        self.controller.apply(
            ControlCommand(
                forward=True,
                left=False,
                right=False,
                arrived=False,
                heading_error=0.0,
                lookahead_point=(0.0, 0.0),
                distance_to_target=0.0,
                segment_index=0,
            )
        )
        self.assertNotIn(("down", "ctrl"), self.pg.events)

    def test_the_jump_key_stays_out_of_dead_reckoning(self) -> None:
        # ``motion`` is what the reckoner integrates into a pose; a jump moves
        # the toon up, not along.
        self.controller.set_jump(True)
        self.assertEqual(set(self.controller.motion), {"up", "left", "right"})


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
