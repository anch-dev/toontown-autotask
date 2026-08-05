"""Tests for the dead-reckoning bridge and the perception seam it plugs into.

Three layers, in the order a tick sees them:

1. :class:`dead_reckoning.DeadReckoner` on its own -- when it arms, what it
   integrates, and that it gets out of the way after ``max_seconds``.
2. ``street_runtime.KeyController.motion`` -- the key state the reckoner is
   allowed to believe.
3. ``street_runtime.Perception._bridge`` -- the substitution that lets every
   steering consumer keep driving without knowing the bridge exists, and the
   ``real_ready`` escape hatch for the two that must not be fooled.

Pure throughout: no capture, no game, no GPU.
"""

from __future__ import annotations

import math
import unittest

from ttbot.perception.dead_reckoning import (
    MAX_BLIND_SECONDS,
    TELEPORT_SLACK_UNITS,
    TELEPORT_SPEED_UNITS_S,
    DeadReckoner,
    MotionModel,
    WALK_SPEED_UNITS_S,
)


# A model with no response lag, so a test asserting "one second of walking is
# 20.5 units" is asserting the geometry rather than re-deriving the ramp.
INSTANT = MotionModel(response_time=0.0)

FORWARD = {"up": True, "left": False, "right": False}
LEFT = {"up": False, "left": True, "right": False}
RIGHT = {"up": False, "left": False, "right": True}
STILL = {"up": False, "left": False, "right": False}


def lock(reckoner: DeadReckoner, *, at: float = 0.0, position=(0.0, 0.0),
         heading: float = 270.0, keys=STILL):
    """Feed one real fix (game heading 270 deg is math 0 deg, i.e. +X)."""
    return reckoner.update(
        ready=True, position=position, heading=heading, now=at, keys=keys
    )


def blind(reckoner: DeadReckoner, *, at: float, keys=STILL):
    return reckoner.update(
        ready=False, position=None, heading=None, now=at, keys=keys
    )


class DeadReckonerArmingTests(unittest.TestCase):
    def test_never_locked_reckons_nothing(self):
        """Without a lock there is no pose to reckon from -- say so."""
        reckoner = DeadReckoner()
        self.assertIsNone(blind(reckoner, at=0.0, keys=FORWARD))
        self.assertIsNone(blind(reckoner, at=0.1, keys=FORWARD))
        self.assertFalse(reckoner.active)

    def test_a_real_fix_returns_none(self):
        """The bridge only ever stands in; a real fix is never overridden."""
        self.assertIsNone(lock(DeadReckoner(), at=0.0))

    def test_reset_disarms(self):
        """A zone transition invalidates the frame, not just the sample."""
        reckoner = DeadReckoner()
        lock(reckoner, at=0.0)
        reckoner.reset()
        self.assertIsNone(blind(reckoner, at=0.1, keys=FORWARD))


class DeadReckonerIntegrationTests(unittest.TestCase):
    def test_walks_forward_along_the_heading(self):
        reckoner = DeadReckoner(model=INSTANT)
        lock(reckoner, at=0.0, heading=270.0, keys=FORWARD)
        estimate = blind(reckoner, at=1.0, keys=FORWARD)
        self.assertAlmostEqual(estimate.position[0], WALK_SPEED_UNITS_S, places=3)
        self.assertAlmostEqual(estimate.position[1], 0.0, places=3)
        self.assertAlmostEqual(estimate.heading, 270.0, places=3)
        self.assertAlmostEqual(estimate.elapsed, 1.0, places=3)
        self.assertAlmostEqual(estimate.distance, WALK_SPEED_UNITS_S, places=3)

    def test_heading_90_walks_along_plus_y(self):
        """Game heading 0 is +Y: the +90 convention, asserted once."""
        reckoner = DeadReckoner(model=INSTANT)
        lock(reckoner, at=0.0, heading=0.0, keys=FORWARD)
        estimate = blind(reckoner, at=1.0, keys=FORWARD)
        self.assertAlmostEqual(estimate.position[0], 0.0, places=3)
        self.assertAlmostEqual(estimate.position[1], WALK_SPEED_UNITS_S, places=3)

    def test_left_key_increases_heading(self):
        """Positive heading is LEFT -- the bot's convention, end to end."""
        reckoner = DeadReckoner(model=INSTANT)
        lock(reckoner, at=0.0, heading=100.0, keys=LEFT)
        estimate = blind(reckoner, at=0.5, keys=LEFT)
        self.assertAlmostEqual(estimate.heading, 100.0 + 91.5 * 0.5, places=3)
        # Turning in place moves nothing.
        self.assertAlmostEqual(estimate.position[0], 0.0, places=6)
        self.assertAlmostEqual(estimate.position[1], 0.0, places=6)

    def test_right_key_decreases_heading_and_wraps(self):
        reckoner = DeadReckoner(model=INSTANT)
        lock(reckoner, at=0.0, heading=10.0, keys=RIGHT)
        estimate = blind(reckoner, at=0.2, keys=RIGHT)
        self.assertAlmostEqual(estimate.heading, (10.0 - 91.5 * 0.2) % 360.0,
                               places=3)

    def test_no_keys_holds_the_last_pose(self):
        """A parked bot that loses the panel has not moved; do not invent it."""
        reckoner = DeadReckoner(model=INSTANT)
        lock(reckoner, at=0.0, position=(12.0, -7.0), heading=45.0)
        estimate = blind(reckoner, at=2.0, keys=STILL)
        self.assertEqual(estimate.position, (12.0, -7.0))
        self.assertAlmostEqual(estimate.heading, 45.0)
        self.assertEqual(estimate.distance, 0.0)

    def test_turning_walk_curves_rather_than_running_off_the_tangent(self):
        """A forward+turn arc must stay inside the straight-line projection."""
        reckoner = DeadReckoner(model=INSTANT)
        lock(reckoner, at=0.0, heading=270.0, keys={"up": True, "left": True,
                                                    "right": False})
        keys = {"up": True, "left": True, "right": False}
        now = 0.0
        estimate = None
        while now < 1.0 - 1e-9:
            now = round(now + 0.05, 4)
            estimate = blind(reckoner, at=now, keys=keys)
        # 91.5 deg/s for a second: the toon ends up a quarter-turn round, so
        # the chord is well short of the 20.5 units it walked.
        self.assertAlmostEqual(estimate.distance, WALK_SPEED_UNITS_S, places=1)
        chord = math.hypot(*estimate.position)
        self.assertLess(chord, WALK_SPEED_UNITS_S * 0.95)
        self.assertGreater(chord, WALK_SPEED_UNITS_S * 0.5)
        self.assertAlmostEqual(estimate.heading, (270.0 + 91.5) % 360.0, places=1)

    def test_steps_accumulate_incrementally_not_from_the_lock(self):
        """Keys change mid-window, so each tick integrates its own interval."""
        reckoner = DeadReckoner(model=INSTANT)
        lock(reckoner, at=0.0, heading=270.0, keys=FORWARD)
        blind(reckoner, at=0.5, keys=FORWARD)
        estimate = blind(reckoner, at=1.0, keys=STILL)
        # Half a second of walking, then half a second parked.
        self.assertAlmostEqual(estimate.position[0], WALK_SPEED_UNITS_S * 0.5,
                               places=3)


class ResponseLagTests(unittest.TestCase):
    def test_a_standing_start_undershoots_full_speed(self):
        """The measured ~0.2 s dead time: do not bill a fresh press as 20.5."""
        reckoner = DeadReckoner()
        lock(reckoner, at=0.0, heading=270.0, keys=STILL)
        estimate = blind(reckoner, at=0.1, keys=FORWARD)
        self.assertLess(estimate.position[0], WALK_SPEED_UNITS_S * 0.1)
        self.assertGreater(estimate.position[0], 0.0)

    def test_speed_state_survives_the_real_ticks_before_the_loss(self):
        """A toon already at full speed does not restart its ramp mid-walk.

        This is why the model is advanced on ready ticks too: the loss happens
        seconds into a walk, and treating it as a standing start would lose
        several units on the very first blind tick.
        """
        reckoner = DeadReckoner()
        now = 0.0
        while now < 1.5 - 1e-9:
            now = round(now + 0.05, 4)
            lock(reckoner, at=now, heading=270.0, keys=FORWARD)
        estimate = blind(reckoner, at=now + 0.05, keys=FORWARD)
        self.assertAlmostEqual(
            estimate.position[0], WALK_SPEED_UNITS_S * 0.05, places=2
        )


class BlindWindowTests(unittest.TestCase):
    def test_expires_after_max_seconds_and_disarms(self):
        reckoner = DeadReckoner(max_seconds=3.0, model=INSTANT)
        lock(reckoner, at=0.0, heading=270.0, keys=FORWARD)
        self.assertIsNotNone(blind(reckoner, at=2.9, keys=FORWARD))
        self.assertIsNone(blind(reckoner, at=3.1, keys=FORWARD))
        self.assertFalse(reckoner.active)
        # Still disarmed on the next tick: the usual recovery owns it now.
        self.assertIsNone(blind(reckoner, at=3.2, keys=FORWARD))

    def test_elapsed_is_measured_from_the_last_real_fix(self):
        reckoner = DeadReckoner(model=INSTANT)
        lock(reckoner, at=10.0)
        self.assertAlmostEqual(blind(reckoner, at=11.25).elapsed, 1.25, places=3)

    def test_a_real_fix_rearms_the_full_window(self):
        """Flicker is fine: only a genuine 5-sample re-lock reports ready."""
        reckoner = DeadReckoner(max_seconds=3.0, model=INSTANT)
        lock(reckoner, at=0.0, heading=270.0, keys=FORWARD)
        blind(reckoner, at=2.5, keys=FORWARD)
        lock(reckoner, at=2.6, position=(99.0, 0.0), heading=270.0, keys=FORWARD)
        estimate = blind(reckoner, at=5.0, keys=FORWARD)
        self.assertIsNotNone(estimate)
        self.assertAlmostEqual(estimate.elapsed, 2.4, places=3)
        # And it reckons from the NEW fix, not the pre-flicker one.
        self.assertGreater(estimate.position[0], 99.0)

    def test_default_window_is_three_seconds(self):
        self.assertEqual(MAX_BLIND_SECONDS, 3.0)
        self.assertEqual(DeadReckoner().max_seconds, 3.0)


class TeleportRejectionTests(unittest.TestCase):
    """A reported pose no amount of walking explains is refused, not believed.

    The smoother cannot make this call on its own: its reference is the
    previous accepted SAMPLE, and it drops that reference after LOST_AFTER, so
    a misread that persists re-locks the window with nothing to contradict it.
    The reckoner is the only thing still holding the last real pose.
    """

    def test_a_huge_jump_is_refused_and_bridged(self):
        """FM-7's ~440-unit misread, arriving as a perfectly ready fix."""
        reckoner = DeadReckoner(model=INSTANT)
        lock(reckoner, at=0.0, position=(-458.0, -119.0), heading=270.0,
             keys=FORWARD)
        estimate = lock(reckoner, at=0.1, position=(-18.0, -119.0),
                        heading=270.0, keys=FORWARD)
        self.assertIsNotNone(estimate)
        self.assertTrue(estimate.rejected)
        self.assertEqual(reckoner.teleports_rejected, 1)
        # Reckoned on from where the toon really was, not jumped to the misread.
        self.assertAlmostEqual(
            estimate.position[0], -458.0 + WALK_SPEED_UNITS_S * 0.1, places=3
        )

    def test_refusing_does_not_restart_the_runway(self):
        """A misread that persists must expire the bridge, not renew it."""
        reckoner = DeadReckoner(max_seconds=3.0, model=INSTANT)
        lock(reckoner, at=0.0, position=(0.0, 0.0), heading=270.0)
        now = 0.0
        while now < 2.9 - 1e-9:
            now = round(now + 0.1, 4)
            self.assertIsNotNone(lock(reckoner, at=now, position=(9000.0, 0.0)))
        # Out of runway: the screen wins, however implausible it looked.
        self.assertIsNone(lock(reckoner, at=3.1, position=(9000.0, 0.0)))
        self.assertFalse(reckoner.active)
        # And the next tick re-anchors there rather than refusing forever.
        self.assertIsNone(lock(reckoner, at=3.2, position=(9000.0, 0.0)))

    def test_ordinary_walking_is_never_refused(self):
        reckoner = DeadReckoner(model=INSTANT)
        position = (0.0, 0.0)
        now = 0.0
        while now < 5.0 - 1e-9:
            now = round(now + 0.05, 4)
            position = (position[0] + WALK_SPEED_UNITS_S * 0.05, 0.0)
            self.assertIsNone(
                lock(reckoner, at=now, position=position, heading=270.0,
                     keys=FORWARD)
            )
        self.assertEqual(reckoner.teleports_rejected, 0)

    def test_the_budget_grows_with_the_blind_window(self):
        """The test is a speed, so a long gap legitimately covers more ground."""
        reckoner = DeadReckoner(model=INSTANT)
        lock(reckoner, at=0.0, position=(0.0, 0.0), heading=270.0)
        far = TELEPORT_SLACK_UNITS + TELEPORT_SPEED_UNITS_S * 1.0 + 1.0
        # Too far for one tick...
        self.assertIsNotNone(lock(reckoner, at=0.05, position=(far, 0.0)))
        # ...but the same distance after a second of walking is fine.
        reckoner = DeadReckoner(model=INSTANT)
        lock(reckoner, at=0.0, position=(0.0, 0.0), heading=270.0)
        self.assertIsNone(lock(reckoner, at=1.0, position=(far - 2.0, 0.0)))

    def test_a_wedged_toon_is_believed_when_the_panel_returns(self):
        """Why the check is anchored on the last fix, not on the estimate.

        The bot holds forward against street geometry: the estimate runs 60
        units up the street while the toon has not moved. Measured against the
        estimate, the truth coming back would look like a 60-unit teleport --
        and refusing it would strand the run on a pose it invented.
        """
        reckoner = DeadReckoner(max_seconds=3.0, model=INSTANT)
        lock(reckoner, at=0.0, position=(0.0, 0.0), heading=270.0, keys=FORWARD)
        estimate = blind(reckoner, at=2.9, keys=FORWARD)
        self.assertGreater(estimate.position[0], 55.0)
        self.assertIsNone(
            lock(reckoner, at=2.95, position=(0.0, 0.0), heading=270.0,
                 keys=FORWARD)
        )
        self.assertEqual(reckoner.teleports_rejected, 0)

    def test_the_first_fix_is_always_believed(self):
        reckoner = DeadReckoner(model=INSTANT)
        self.assertIsNone(lock(reckoner, at=0.0, position=(9999.0, -9999.0)))

    def test_reset_drops_the_anchor_so_a_new_frame_locks(self):
        """A tunnel IS a relocation; judging it against the old frame refuses
        every coordinate the new one reports."""
        reckoner = DeadReckoner(model=INSTANT)
        lock(reckoner, at=0.0, position=(0.0, 0.0))
        reckoner.reset()
        self.assertIsNone(lock(reckoner, at=0.1, position=(4000.0, 4000.0)))
        self.assertEqual(reckoner.teleports_rejected, 0)


class KeyControllerMotionTests(unittest.TestCase):
    """``motion`` is what the reckoner believes; ``state`` is only intent."""

    def controller(self, *, enabled: bool):
        from ttbot.mission.street_runtime import KeyController

        controller = KeyController(enabled=enabled)
        controller.state.update({"up": True, "left": True, "right": False})
        return controller

    def test_reports_held_keys_when_output_is_live(self):
        self.assertEqual(
            self.controller(enabled=True).motion,
            {"up": True, "left": True, "right": False},
        )

    def test_reports_nothing_when_output_is_off(self):
        """A dry run presses nothing, so it may not reckon any motion."""
        self.assertEqual(
            self.controller(enabled=False).motion,
            {"up": False, "left": False, "right": False},
        )

    def test_motion_is_a_copy(self):
        controller = self.controller(enabled=True)
        controller.motion["up"] = False
        self.assertTrue(controller.state["up"])


class PerceptionBridgeTests(unittest.TestCase):
    """``Perception._bridge`` substitutes a reckoned pose for a lost fix."""

    def setUp(self):
        from ttbot.mission.street_runtime import CoordinateFix, Perception

        from unittest.mock import Mock

        self.CoordinateFix = CoordinateFix
        self.perception = Perception.__new__(Perception)
        # Only the bridge is under test here, so the object is built bare --
        # but reset() also hands the panel ROI back (FM-59), so the reader has
        # to exist even though nothing in these tests reads through it.
        self.perception.reader = Mock()
        self.perception.dead_reckoning = DeadReckoner(model=INSTANT)
        self.keys = dict(FORWARD)
        self.perception.key_state = lambda: self.keys

    def fix(self, **overrides):
        values = dict(
            raw={},
            coordinate={},
            used_cached_heading=False,
            status="COORDINATES LOST",
            lost=True,
            ready=False,
            position=None,
            heading=None,
            smoothed=None,
        )
        values.update(overrides)
        return self.CoordinateFix(**values)

    def locked(self, now: float, position=(0.0, 0.0), heading=270.0):
        return self.perception._bridge(
            self.fix(
                status="ACQUIRING COORDINATES",
                lost=False,
                ready=True,
                position=position,
                heading=heading,
                smoothed={"x": position[0], "y": position[1], "h": heading},
            ),
            now,
        )

    def test_a_real_fix_passes_through_untouched(self):
        fix = self.locked(0.0)
        self.assertFalse(fix.dead_reckoned)
        self.assertTrue(fix.real_ready)
        self.assertEqual(fix.blind_seconds, 0.0)

    def test_a_lost_fix_becomes_a_ready_reckoned_one(self):
        self.locked(0.0)
        fix = self.perception._bridge(self.fix(), 1.0)
        self.assertTrue(fix.ready)
        self.assertFalse(fix.lost)  # what stops the keys being released
        self.assertTrue(fix.dead_reckoned)
        self.assertFalse(fix.real_ready)
        self.assertAlmostEqual(fix.blind_seconds, 1.0, places=3)
        self.assertAlmostEqual(fix.position[0], WALK_SPEED_UNITS_S, places=3)
        self.assertAlmostEqual(fix.smoothed["x"], fix.position[0], places=6)
        self.assertAlmostEqual(fix.smoothed["h"], fix.heading, places=6)
        self.assertIn("DEAD RECKONING", fix.status)

    def test_the_bridge_expires_back_to_the_honest_loss(self):
        self.locked(0.0)
        fix = self.perception._bridge(self.fix(), 4.0)
        self.assertFalse(fix.ready)
        self.assertTrue(fix.lost)
        self.assertFalse(fix.dead_reckoned)
        self.assertEqual(fix.status, "COORDINATES LOST")

    def test_a_teleport_read_is_bridged_like_any_other_loss(self):
        """FM-7's misread jump reaches here as ready=False; same treatment."""
        self.locked(0.0, position=(-458.0, -119.0))
        fix = self.perception._bridge(
            self.fix(status="COORDINATE OUTLIER", lost=False), 0.5
        )
        self.assertTrue(fix.dead_reckoned)
        self.assertAlmostEqual(fix.position[0], -458.0 + WALK_SPEED_UNITS_S * 0.5,
                               places=3)

    def test_a_smoother_outlier_bridges_instead_of_freezing_the_median(self):
        """``ready`` survives a rejection -- but the pose behind it does not.

        The window is still full, so the smoother keeps publishing the median
        from BEFORE the misread. Re-anchoring on that every tick would hold the
        follower on a stale pose and restart the runway, so the blind window
        would not even begin until the smoother gave up 0.25 s later.
        """
        self.locked(0.0, position=(10.0, 0.0))
        fix = self.perception._bridge(
            self.fix(
                status="COORDINATE OUTLIER",
                lost=False,
                ready=True,
                position=(10.0, 0.0),      # the frozen median
                heading=270.0,
                smoothed={"x": 10.0, "y": 0.0, "h": 270.0},
                teleported=True,
            ),
            0.5,
        )
        self.assertTrue(fix.dead_reckoned)
        self.assertTrue(fix.teleported)
        self.assertIn("(teleport)", fix.status)
        self.assertAlmostEqual(
            fix.position[0], 10.0 + WALK_SPEED_UNITS_S * 0.5, places=3
        )

    def test_a_relocked_teleport_is_refused_at_the_bridge(self):
        """The hole the smoother cannot see: it cleared its own reference.

        After LOST_AFTER the sample window is dropped and ``_last_accepted``
        with it, so five teleported reads re-lock and arrive here as a
        perfectly ordinary ready fix. The reckoner still remembers the truth.
        """
        self.locked(0.0, position=(-458.0, -119.0))
        fix = self.perception._bridge(
            self.fix(
                status="ACQUIRING COORDINATES",
                lost=False,
                ready=True,
                position=(-18.0, -119.0),
                heading=270.0,
                smoothed={"x": -18.0, "y": -119.0, "h": 270.0},
            ),
            0.4,
        )
        self.assertTrue(fix.dead_reckoned)
        self.assertTrue(fix.teleported)
        self.assertFalse(fix.real_ready)
        self.assertAlmostEqual(
            fix.position[0], -458.0 + WALK_SPEED_UNITS_S * 0.4, places=3
        )

    def test_no_reckoner_configured_is_the_old_behaviour(self):
        self.perception.dead_reckoning = None
        self.assertFalse(self.perception._bridge(self.fix(), 1.0).ready)

    def test_no_key_source_holds_position_rather_than_inventing_motion(self):
        self.perception.key_state = None
        self.locked(0.0, position=(5.0, 6.0))
        fix = self.perception._bridge(self.fix(), 1.0)
        self.assertTrue(fix.dead_reckoned)
        self.assertEqual(fix.position, (5.0, 6.0))

    def test_keys_that_are_not_landing_do_not_move_the_estimate(self):
        """Alt-tabbed: the toon is standing still, so the estimate must too."""
        self.locked(0.0, position=(5.0, 6.0))
        fix = self.perception._bridge(self.fix(), 1.0, keys_landing=False)
        self.assertTrue(fix.dead_reckoned)
        self.assertEqual(fix.position, (5.0, 6.0))

    def test_reset_drops_the_bridge_with_the_smoother(self):
        from unittest.mock import Mock

        self.locked(0.0)
        self.perception.smoother = Mock()
        self.perception.reset()
        self.assertFalse(self.perception._bridge(self.fix(), 0.5).dead_reckoned)


class FixRecordTests(unittest.TestCase):
    """Telemetry stays additive: new keys, no changed ones."""

    def test_record_carries_the_reckoning_flags(self):
        from ttbot.mission.street_runtime import CoordinateFix, fix_record

        record = fix_record(
            CoordinateFix(
                raw={},
                coordinate={},
                used_cached_heading=False,
                status="DEAD RECKONING 1.2s",
                lost=False,
                ready=True,
                position=(1.0, 2.0),
                heading=3.0,
                smoothed={"x": 1.0, "y": 2.0, "h": 3.0},
                dead_reckoned=True,
                blind_seconds=1.2,
            )
        )
        self.assertTrue(record["dead_reckoned"])
        self.assertAlmostEqual(record["blind_seconds"], 1.2)
        self.assertTrue(record["ready"])


if __name__ == "__main__":
    unittest.main()
