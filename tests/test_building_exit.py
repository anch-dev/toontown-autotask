"""Tests for the door-crossing watcher both building flows share."""

from __future__ import annotations

import unittest

from ttbot.indoor import building_exit
from ttbot.indoor.building_exit import BuildingExitWatcher


class BuildingExitWatcherTests(unittest.TestCase):
    """It counts door blackouts. Nothing else is evidence of anything."""

    def _armed(self):
        """As both flows arm it: at the door, mid-entry-blackout."""
        watcher = BuildingExitWatcher(confirm_s=1.0, settle_s=0.5)
        watcher.arm()
        return watcher

    def _crossing(self, watcher, t):
        """One door crossing: the blackout, then the loading screen ending."""
        watcher.update(t, True)
        watcher.update(t + 1.0, False)        # first clear frame
        return watcher.update(t + 3.0, False)  # held past confirm_s

    def test_the_interior_is_not_the_street(self):
        """The reason this is blackout-based rather than lock-based.

        Shop and NPC interiors have their own readable coordinate frame, so a
        coordinate lock returns seconds after the toon walks IN -- which the
        first version read as the exit.
        """
        watcher = self._armed()
        self.assertFalse(watcher.update(0.0, True))     # entry blackout
        self.assertFalse(watcher.update(1.0, False))    # loading done
        for t in (2.0, 5.0, 30.0, 90.0, 600.0):         # inside, indefinitely
            self.assertFalse(watcher.update(t, False))
        self.assertEqual(watcher.phase, building_exit.INSIDE)

    def test_the_second_blackout_is_the_way_out(self):
        watcher = self._armed()
        self._crossing(watcher, 0.0)                    # in
        watcher.update(20.0, True)                      # out: blackout
        self.assertFalse(watcher.update(21.0, False))   # not settled yet
        self.assertTrue(watcher.update(22.5, False))    # settled -> exited

    def test_the_exit_does_not_wait_for_a_coordinate_lock(self):
        """Issue 1, and it was a deadlock, not a delay.

        After a zone change the F1 panel only comes back once the runner's
        wiggle-forward recovery runs -- and that recovery never runs while the
        bot is parked at a door waiting. So a watcher that waits for a lock
        waits for something that cannot arrive until it stops waiting. The
        blackout ending is the whole signal; whatever runs next re-locks.
        """
        watcher = self._armed()
        self._crossing(watcher, 0.0)
        watcher.update(20.0, True)
        watcher.update(21.0, False)
        # No coordinates are ever fed here -- there is no such input any more.
        self.assertTrue(watcher.update(22.5, False))

    def test_a_flicker_inside_the_loading_screen_is_not_a_crossing(self):
        watcher = self._armed()
        watcher.update(0.0, True)
        watcher.update(0.1, False)                      # one clear frame
        watcher.update(0.2, True)                       # still loading
        watcher.update(1.0, False)
        self.assertFalse(watcher.update(1.6, False))
        self.assertEqual(watcher.phase, building_exit.INSIDE)

    def test_a_flicker_in_the_exit_blackout_does_not_confirm_early(self):
        watcher = self._armed()
        self._crossing(watcher, 0.0)
        watcher.update(20.0, True)
        self.assertFalse(watcher.update(20.6, False))   # a clear frame
        self.assertFalse(watcher.update(20.7, True))    # still loading
        self.assertFalse(watcher.update(21.0, False))   # clock restarted
        self.assertTrue(watcher.update(22.5, False))

    def test_stays_exited_once_confirmed(self):
        watcher = self._armed()
        self._crossing(watcher, 0.0)
        self.assertTrue(self._crossing(watcher, 20.0))
        self.assertTrue(watcher.update(30.0, True))     # latched

    def test_reset_rearms_standing_outside(self):
        """Re-armed after a confirmed exit, the NEXT blackout is the way IN."""
        watcher = self._armed()
        self._crossing(watcher, 0.0)
        self.assertTrue(self._crossing(watcher, 20.0))
        watcher.reset()
        self.assertFalse(watcher.exited)
        self.assertEqual(watcher.phase, building_exit.OUTSIDE)
        self.assertFalse(watcher.update(30.0, False))   # still outside
        self.assertFalse(self._crossing(watcher, 40.0))  # walks back IN
        self.assertTrue(self._crossing(watcher, 60.0))   # and back out

    def test_an_unarmed_watcher_ignores_a_lone_clear_screen(self):
        watcher = BuildingExitWatcher(confirm_s=1.0)
        for t in (0.0, 1.0, 5.0, 50.0):
            self.assertFalse(watcher.update(t, False))


if __name__ == "__main__":
    unittest.main()
