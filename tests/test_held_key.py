"""Tests for ``street_runtime.HeldKey`` -- a key held OUTSIDE the drive gate.

The one caller is :data:`indoor_visit.BACK_OFF`: reversing out of an NPC that
answered the bump with nothing, which happens while the bot is parked at that
NPC with ``controls_enabled`` deliberately off.  A tap will not do (the toon
has to walk) and the KeyController will not do (its gate is exactly what is
off), so this is the same seam ``tap_key`` occupies.

What is worth asserting is that it cannot leave a movement key down: a stuck
back key is a toon that walks away from wherever the run stopped.
"""
from __future__ import annotations

import unittest

from tests.fake_input import FakeInput
from ttbot.mission.street_runtime import HeldKey


class HeldKeyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.input = FakeInput()
        self.key = HeldKey("down", max_hold_s=3.0, input=self.input)

    def test_it_presses_once_and_re_asserts_every_tick(self) -> None:
        """The re-assert is not noise: an F1 refresh can clear the game's
        held-key state, and Panda3D drops every held button on WM_KILLFOCUS."""
        self.assertTrue(self.key.set(True, now=0.0))
        self.assertTrue(self.key.set(True, now=0.03))
        self.assertTrue(self.key.set(True, now=0.06))
        self.assertEqual(self.input.events, [("down", "down")] * 3)
        self.assertTrue(self.key.pressed)

    def test_no_longer_asking_is_how_it_is_released(self) -> None:
        self.key.set(True, now=0.0)
        self.input.events.clear()
        self.assertFalse(self.key.set(False, now=0.1))
        self.assertEqual(self.input.events, [("up", "down")])
        self.assertFalse(self.key.pressed)

    def test_releasing_is_idempotent(self) -> None:
        self.key.set(False, now=0.0)
        self.key.release()
        self.key.release()
        self.assertEqual(self.input.events, [])

    def test_a_hold_that_outlives_its_ceiling_lets_go_by_itself(self) -> None:
        """The backstop.  The caller is a relay in a loop full of
        ``continue``s, and the machine that asks for this bounds its own
        reverse several times over -- but a movement key left down is the one
        failure that walks the toon out of the room."""
        self.key.set(True, now=100.0)
        self.assertTrue(self.key.set(True, now=102.9))
        self.input.events.clear()
        self.assertFalse(self.key.set(True, now=103.1))
        self.assertEqual(self.input.events, [("up", "down")])
        # ...and it stays let go while the caller keeps asking.
        self.input.events.clear()
        for tick in range(5):
            self.assertFalse(self.key.set(True, now=104.0 + tick))
        self.assertEqual(self.input.events, [])

    def test_a_released_key_can_be_asked_for_again(self) -> None:
        """A second bump is a fresh hold, expired ceiling or not."""
        self.key.set(True, now=0.0)
        self.key.set(True, now=9.0)          # past the ceiling -> released
        self.key.set(False, now=9.1)         # the caller stops asking
        self.input.events.clear()
        self.assertTrue(self.key.set(True, now=20.0))
        self.assertEqual(self.input.events, [("down", "down")])

    def test_a_dry_run_sends_nothing_and_still_keeps_time(self) -> None:
        self.assertTrue(self.key.set(True, now=0.0, dry_run=True))
        self.assertTrue(self.key.set(True, now=1.0, dry_run=True))
        self.assertFalse(self.key.set(True, now=4.0, dry_run=True))
        self.assertEqual(self.input.events, [])
        self.assertFalse(self.key.pressed)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
