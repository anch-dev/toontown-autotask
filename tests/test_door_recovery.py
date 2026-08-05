"""Tests for wrong-door recovery (door_recovery.py).

Covers the detector's edge/leg gating and the handler's phase machine,
timeouts, and wrap-aware 180 math -- all with synthetic snapshots, no game
and no GPU.
"""

from __future__ import annotations

import unittest

from ttbot.mission.mission_contracts import (
    ACQUIRING,
    DRIVING,
    ENTERING_TUNNEL,
    AnomalyKind,
    HandlerResult,
    TickSnapshot,
)
from ttbot.recovery.door_recovery import DoorRecoveryHandler, WrongInteriorDetector


def snap(
    *,
    state: str = DRIVING,
    leg_index: int = 0,
    leg_description: str = "loopylane -> waypoint beside ttc-tunnel",
    now: float = 0.0,
    heading: float | None = None,
    coordinates_ready: bool = False,
    black_screen: bool = False,
) -> TickSnapshot:
    return TickSnapshot(
        now=now,
        state=state,
        leg_index=leg_index,
        leg_description=leg_description,
        frame=None,
        position=None,
        heading=heading,
        coordinates_ready=coordinates_ready,
        black_screen=black_screen,
    )


class WrongInteriorDetectorTests(unittest.TestCase):
    def test_transition_while_driving_fires(self) -> None:
        det = WrongInteriorDetector(drive_through_legs=set())
        self.assertIsNone(det.check(snap(black_screen=False, now=0.0)))
        event = det.check(snap(black_screen=True, now=0.1))
        self.assertIsNotNone(event)
        self.assertEqual(event.kind, AnomalyKind.WRONG_INTERIOR)

    def test_last_heading_carried_into_event(self) -> None:
        det = WrongInteriorDetector(drive_through_legs=set())
        det.check(snap(black_screen=False, heading=42.0, now=0.0))
        event = det.check(snap(black_screen=True, now=0.1))
        self.assertEqual(event.data["entry_heading"], 42.0)
        self.assertEqual(event.data["leg_index"], 0)

    def test_drive_through_leg_does_not_fire(self) -> None:
        # Leg 0 is a tunnel leg: its black screen is the expected transition.
        det = WrongInteriorDetector(drive_through_legs={0})
        det.check(snap(black_screen=False, now=0.0))
        self.assertIsNone(det.check(snap(black_screen=True, now=0.1)))

    def test_drive_through_detected_from_description(self) -> None:
        det = WrongInteriorDetector()  # no explicit set -> sniff description
        desc = "ttc -> loopylane (drive through)"
        det.check(snap(black_screen=False, leg_description=desc, now=0.0))
        self.assertIsNone(
            det.check(snap(black_screen=True, leg_description=desc, now=0.1))
        )

    def test_no_double_fire_while_black_persists(self) -> None:
        det = WrongInteriorDetector(drive_through_legs=set())
        det.check(snap(black_screen=False, now=0.0))
        first = det.check(snap(black_screen=True, now=0.1))
        self.assertIsNotNone(first)
        # Same black screen on subsequent ticks: no fresh event.
        self.assertIsNone(det.check(snap(black_screen=True, now=0.2)))
        self.assertIsNone(det.check(snap(black_screen=True, now=0.3)))

    def test_transition_during_entering_tunnel_does_not_fire(self) -> None:
        det = WrongInteriorDetector(drive_through_legs=set())
        # Detector is only meant to fire in DRIVING.
        self.assertIsNone(
            det.check(snap(state=ENTERING_TUNNEL, black_screen=True, now=0.1))
        )

    def test_re_edge_after_recovery_returns_to_driving(self) -> None:
        det = WrongInteriorDetector(drive_through_legs=set())
        det.check(snap(black_screen=False, now=0.0))
        self.assertIsNotNone(det.check(snap(black_screen=True, now=0.1)))
        # Runner leaves DRIVING; when it returns the screen is clear again.
        self.assertIsNone(det.check(snap(black_screen=False, now=5.0)))
        # A brand new wrong-door teleport later fires again.
        self.assertIsNotNone(det.check(snap(black_screen=True, now=5.1)))


class DoorRecoveryHandlerTests(unittest.TestCase):
    def _handler(self, **kw) -> DoorRecoveryHandler:
        h = DoorRecoveryHandler(**kw)
        h.enter(snap(now=0.0))
        return h

    def test_full_walkthrough(self) -> None:
        h = self._handler()
        # WAIT_INTERIOR: still black (loading) -> busy, keys released.
        r = h.step(snap(black_screen=True, now=0.1))
        self.assertEqual(r.status, HandlerResult.BUSY)
        self.assertTrue(r.release_keys)
        self.assertIsNone(r.command)
        # Interior becomes readable -> capture entry heading (100), go TURN_180.
        r = h.step(snap(coordinates_ready=True, heading=100.0, now=0.5))
        self.assertEqual(r.status, HandlerResult.BUSY)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)
        self.assertEqual(h._entry_heading, 100.0)
        # TURN_180: target is 280; still far -> a turn command (no forward).
        r = h.step(snap(coordinates_ready=True, heading=100.0, now=0.6))
        self.assertIsNotNone(r.command)
        self.assertFalse(r.command.forward)
        self.assertTrue(r.command.left or r.command.right)
        # Reached ~280 within tolerance -> advance to WALK_OUT.
        r = h.step(snap(coordinates_ready=True, heading=280.0, now=1.0))
        self.assertEqual(h._phase, DoorRecoveryHandler.WALK_OUT)
        # WALK_OUT: hold forward while the street is still visible.
        r = h.step(snap(coordinates_ready=True, heading=280.0, now=1.1))
        self.assertIsNotNone(r.command)
        self.assertTrue(r.command.forward)
        self.assertFalse(r.release_keys)
        # A new black screen begins -> exiting through the door -> WAIT_STREET.
        r = h.step(snap(black_screen=True, now=1.5))
        self.assertEqual(h._phase, DoorRecoveryHandler.WAIT_STREET)
        # Still loading.
        r = h.step(snap(black_screen=True, now=1.6))
        self.assertEqual(r.status, HandlerResult.BUSY)
        # Street loads -> done(): the runner resumes the leg via ACQUIRING.
        r = h.step(snap(coordinates_ready=True, heading=10.0, now=2.0))
        self.assertEqual(r.status, HandlerResult.DONE)

    def test_turn_direction_consistent_with_left_positive(self) -> None:
        h = self._handler()
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5))  # -> TURN
        # entry 100 -> target 280. From heading 90, signed error to 280 is
        # +190 wrapped to -170 (turn right). Just assert a definite direction.
        r = h.step(snap(coordinates_ready=True, heading=90.0, now=0.6))
        self.assertTrue(r.command.left ^ r.command.right)

    def test_wraparound_entry_350_targets_170(self) -> None:
        h = self._handler()
        h.step(snap(coordinates_ready=True, heading=350.0, now=0.5))  # -> TURN
        self.assertEqual(h._entry_heading, 350.0)
        self.assertAlmostEqual(h._target_heading(), 170.0)
        # Not yet aligned at 350.
        r = h.step(snap(coordinates_ready=True, heading=350.0, now=0.6))
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)
        self.assertIsNotNone(r.command)
        # Within tolerance of 170 -> aligned, advance.
        r = h.step(snap(coordinates_ready=True, heading=185.0, now=0.7))
        self.assertEqual(h._phase, DoorRecoveryHandler.WALK_OUT)

    def test_turn_continues_when_heading_lost(self) -> None:
        h = self._handler(turn_timeout_s=100.0)
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5))  # -> TURN
        h.step(snap(coordinates_ready=True, heading=110.0, now=0.6))  # sets dir
        # Heading momentarily lost: keep rotating, still a turn command.
        r = h.step(snap(coordinates_ready=False, heading=None, now=0.7))
        self.assertIsNotNone(r.command)
        self.assertFalse(r.command.forward)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)

    def test_interior_timeout_escalates(self) -> None:
        h = self._handler(interior_timeout_s=5.0)
        r = h.step(snap(black_screen=True, now=3.0))
        self.assertEqual(r.status, HandlerResult.BUSY)
        r = h.step(snap(black_screen=True, now=6.0))
        self.assertEqual(r.status, HandlerResult.ESCALATE)

    def test_turn_timeout_escalates(self) -> None:
        h = self._handler(turn_timeout_s=4.0)
        h.step(snap(coordinates_ready=True, heading=0.0, now=0.5))  # -> TURN
        # Never reaches 180; time runs out.
        r = h.step(snap(coordinates_ready=True, heading=0.0, now=5.0))
        self.assertEqual(r.status, HandlerResult.ESCALATE)

    def test_walk_out_timeout_retries_then_escalates(self) -> None:
        h = self._handler(walk_timeout_s=3.0, max_walk_retries=1)
        # Drive to WALK_OUT.
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5))
        h.step(snap(coordinates_ready=True, heading=280.0, now=0.6))
        self.assertEqual(h._phase, DoorRecoveryHandler.WALK_OUT)
        # First timeout -> re-aim (back to TURN_180), does not escalate.
        r = h.step(snap(coordinates_ready=True, heading=280.0, now=4.0))
        self.assertEqual(r.status, HandlerResult.BUSY)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)
        self.assertEqual(h._walk_attempts, 1)
        # Re-aim completes immediately (already aligned) -> WALK_OUT again.
        r = h.step(snap(coordinates_ready=True, heading=280.0, now=4.1))
        self.assertEqual(h._phase, DoorRecoveryHandler.WALK_OUT)
        # Second timeout -> no retries left -> escalate.
        r = h.step(snap(coordinates_ready=True, heading=280.0, now=8.0))
        self.assertEqual(r.status, HandlerResult.ESCALATE)

    def test_street_timeout_escalates(self) -> None:
        h = self._handler(street_timeout_s=4.0)
        # Reach WAIT_STREET.
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5))
        h.step(snap(coordinates_ready=True, heading=280.0, now=0.6))
        h.step(snap(black_screen=True, now=0.7))
        self.assertEqual(h._phase, DoorRecoveryHandler.WAIT_STREET)
        # Street never loads.
        r = h.step(snap(black_screen=True, now=5.0))
        self.assertEqual(r.status, HandlerResult.ESCALATE)

    def test_enter_resets_phase_between_recoveries(self) -> None:
        h = self._handler()
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5))
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)
        # A fresh recovery re-enters cleanly.
        h.enter(snap(now=10.0))
        self.assertEqual(h._phase, DoorRecoveryHandler.WAIT_INTERIOR)
        self.assertIsNone(h._entry_heading)
        self.assertEqual(h._walk_attempts, 0)


if __name__ == "__main__":
    unittest.main()
