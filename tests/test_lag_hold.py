"""The deferral clock: a recovery that cannot START has to have an end.

Pure, so this needs no cv2, no numpy and no game -- the same shape as
`test_world_freeze`.
"""

from __future__ import annotations

import unittest

from ttbot.recovery.lag_hold import GIVE_UP_SECONDS, DeferralWatch


class DeferralWatchTests(unittest.TestCase):
    def test_a_short_bounce_is_free(self):
        """The states that hide the book icon are the ones that clear on their
        own -- a battle forming, a door fade, the reward screen. Deferring
        through them is the point of DEFER and must cost nothing."""
        watch = DeferralWatch()
        for t in (0.0, 1.0, 2.0, 30.0):
            self.assertFalse(
                watch.deferred(t, kind="COORDS_LOST").give_up)

    def test_it_gives_up_once_the_bounce_is_minutes_long(self):
        watch = DeferralWatch()
        watch.deferred(0.0, kind="COORDS_LOST")
        verdict = watch.deferred(GIVE_UP_SECONDS, kind="COORDS_LOST",
                                 detail="the book icon is not in its corner")
        self.assertTrue(verdict.give_up)
        self.assertIn("COORDS_LOST", verdict.describe())
        self.assertIn("corner", verdict.describe())

    def test_a_recovery_that_RAN_ends_the_episode(self):
        """``clear`` is called on any non-DEFER outcome: the next deferral is a
        fresh incident, not the tail of an old one."""
        watch = DeferralWatch()
        watch.deferred(0.0, kind="COORDS_LOST")
        watch.clear()
        self.assertFalse(
            watch.deferred(GIVE_UP_SECONDS, kind="COORDS_LOST").give_up)

    def test_a_different_anomaly_starts_a_new_episode(self):
        """Two causes taking turns are two incidents, and neither has been
        bouncing for minutes."""
        watch = DeferralWatch()
        watch.deferred(0.0, kind="COORDS_LOST")
        verdict = watch.deferred(GIVE_UP_SECONDS, kind="STALLED")
        self.assertFalse(verdict.give_up)
        self.assertEqual(verdict.seconds, 0.0)

    def test_zero_disables_it(self):
        """``--lag-hold 0`` restores the unbounded bounce."""
        watch = DeferralWatch(give_up_s=0.0)
        watch.deferred(0.0, kind="COORDS_LOST")
        self.assertFalse(watch.deferred(1e6, kind="COORDS_LOST").give_up)

    def test_it_does_not_give_up_before_the_supervisor_would_act(self):
        """`world_freeze` restarts the CLIENT at the same threshold.

        Parking sooner would stand a run down that was about to be rescued by
        the restart it is waiting for.
        """
        from ttbot.recovery.world_freeze import FREEZE_SECONDS

        self.assertGreaterEqual(GIVE_UP_SECONDS, FREEZE_SECONDS)


if __name__ == "__main__":                       # pragma: no cover
    unittest.main()
