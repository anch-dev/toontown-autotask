"""Tests for live_task_reader.LiveTaskProvider with fake callables.

Uses the real 800x600 reference panel (slot 1 = a COMPLETE task) so the read
path is exercised end-to-end, and a rendered-line reader so no PaddleOCR /
torch is needed.
"""

from __future__ import annotations

import unittest

from ttbot.paths import REFERENCE_UI
from pathlib import Path

import cv2 as cv
import numpy as np

from ttbot.tasks import task_reader as tr
from ttbot.tasks.live_task_reader import LiveTaskProvider

FIXTURE_4SLOT = (REFERENCE_UI / "tasks"
                 / "ttrealms-screenshot-2026-07-22-00-10-48-75326.png")


class FakeClock:
    """Deterministic clock: sleep advances it, clock reads it."""

    def __init__(self):
        self.t = 0.0

    def sleep(self, seconds):
        self.t += seconds

    def now(self):
        return self.t


class FakeGame:
    """End toggles the panel; capture returns panel-or-blank accordingly."""

    def __init__(self, panel, blank):
        self.panel = panel
        self.blank = blank
        self.open = False
        self.presses = 0

    def press(self, key):
        self.presses += 1
        if key == "end":
            self.open = not self.open

    def capture(self):
        return self.panel.copy() if self.open else self.blank.copy()


def _render_reader():
    return tr.CompositeReader(tr.RenderedLineReader())


class TestLiveTaskProvider(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = cv.imread(str(FIXTURE_4SLOT))
        assert cls.panel is not None, FIXTURE_4SLOT
        cls.blank = np.zeros_like(cls.panel)

    def _provider(self, game, clock):
        return LiveTaskProvider(
            game.capture, game.press, sleep_fn=clock.sleep,
            clock_fn=clock.now, reader=_render_reader(), read_cooldown=3.0)

    def test_reads_first_occupied_task(self):
        game = FakeGame(self.panel, self.blank)
        clock = FakeClock()
        p = self._provider(game, clock)
        task = p.poll()
        self.assertIsNotNone(task)
        self.assertEqual(task.kind, "COMPLETE")
        self.assertTrue(p.last_read_ok)
        # opened and closed: an even number of End presses, panel left closed
        self.assertFalse(game.open)
        self.assertEqual(game.presses % 2, 0)
        # all four slot readings exposed
        self.assertEqual([r.slot for r in p.last_slots], [1, 2, 3, 4])

    def test_poll_idempotent_without_reopening(self):
        game = FakeGame(self.panel, self.blank)
        clock = FakeClock()
        p = self._provider(game, clock)
        p.poll()
        presses = game.presses
        again = p.poll()                       # cached, no key presses
        self.assertEqual(game.presses, presses)
        self.assertEqual(again.kind, "COMPLETE")

    def test_ack_then_cooldown_blocks_reread(self):
        game = FakeGame(self.panel, self.blank)
        clock = FakeClock()
        p = self._provider(game, clock)
        task = p.poll()
        p.ack(task)
        # within cooldown -> no read, no presses
        presses = game.presses
        self.assertIsNone(p.poll())
        self.assertEqual(game.presses, presses)
        # advance past cooldown -> reads again
        clock.t += 5.0
        self.assertIsNotNone(p.poll())
        self.assertGreater(game.presses, presses)

    def test_never_presses_at_construction(self):
        game = FakeGame(self.panel, self.blank)
        clock = FakeClock()
        self._provider(game, clock)
        self.assertEqual(game.presses, 0)

    def test_timeout_returns_none(self):
        # capture never shows the panel -> await times out (with one retry)
        game = FakeGame(self.blank, self.blank)
        clock = FakeClock()
        p = LiveTaskProvider(
            game.capture, game.press, sleep_fn=clock.sleep, clock_fn=clock.now,
            reader=_render_reader(), panel_timeout=0.5, poll_interval=0.1)
        self.assertIsNone(p.poll())
        self.assertFalse(p.last_read_ok)


if __name__ == "__main__":
    unittest.main()
