"""Golden tests for the Shticker-book ToonTasks page reader.

References, both captured live at 800x600:

* ``reference_ui/tasks_book/toontasks_1_visit.png`` (2026-07-26) -- one VISIT
  card ("Honey Haha", The Laughin' Place, Silly Street, Toontown Central) with
  three empty slots.
* ``reference_ui/tasks_book/toontasks_1_complete.png`` (2026-07-27) -- the same
  page holding a FINISHED task: the poster is pale GREEN, headed COMPLETE, and
  says to return to an HQ Officer at Toon HQ.

Why this reader exists: pressing End was verified live to do NOTHING in TTR
(the overlay `detect_slot_markers` targets is a Realms feature), and that
marker hunt keys on a red circled digit which is the item-QUANTITY badge --
present on RECOVER tasks, absent on VISIT ones. Locating the poster instead is
task-kind independent.
"""

from __future__ import annotations

import unittest
from pathlib import Path

_BOOK_DIR = Path(__file__).with_name("reference_ui") / "tasks_book"
REFERENCE = _BOOK_DIR / "toontasks_1_visit.png"
COMPLETE_REFERENCE = _BOOK_DIR / "toontasks_1_complete.png"


def _load(path: Path = REFERENCE):
    import cv2 as cv

    return cv.imread(str(path))


@unittest.skipUnless(REFERENCE.exists(), "ToonTasks page capture missing")
class DetectTaskCardsTests(unittest.TestCase):
    def setUp(self):
        self.frame = _load()
        self.assertIsNotNone(self.frame)

    def test_finds_exactly_the_one_card(self):
        import task_reader as tr

        self.assertEqual(len(tr.detect_task_cards(self.frame)), 1)

    def test_card_box_matches_the_measured_poster(self):
        import task_reader as tr

        (x0, y0, x1, y1) = tr.detect_task_cards(self.frame)[0]
        self.assertAlmostEqual(x0, 142, delta=8)
        self.assertAlmostEqual(y0, 105, delta=8)
        self.assertAlmostEqual(x1 - x0, 244, delta=12)
        self.assertAlmostEqual(y1 - y0, 172, delta=12)

    def test_the_old_red_badge_locator_finds_nothing_here(self):
        """Why this module exists: a VISIT card carries no quantity badge."""
        import task_reader as tr

        self.assertEqual(len(tr.detect_slot_markers(self.frame)), 0)

    def test_empty_and_none_frames_are_safe(self):
        import numpy as np

        import task_reader as tr

        self.assertEqual(tr.detect_task_cards(None), [])
        self.assertEqual(
            tr.detect_task_cards(np.zeros((600, 800, 3), np.uint8)), []
        )

    def test_a_page_with_no_cards_yields_none(self):
        """The map page is a picture, not posters."""
        import cv2 as cv

        import task_reader as tr

        other = (
            Path(__file__).with_name("reference_ui") / "return_to_pg"
            / "map_page_in_playground.png"
        )
        if not other.exists():
            self.skipTest("map capture missing")
        self.assertEqual(tr.detect_task_cards(cv.imread(str(other))), [])


@unittest.skipUnless(REFERENCE.exists(), "ToonTasks page capture missing")
class ReadTaskPageTests(unittest.TestCase):
    """The EXISTING parser, driven by the new locator."""

    @classmethod
    def setUpClass(cls):
        import task_reader as tr

        try:
            cls.slots = tr.read_task_page(_load())
        except Exception as exc:                # no OCR backend installed
            raise unittest.SkipTest(f"task OCR unavailable: {exc!r}")

    def test_one_occupied_slot(self):
        self.assertEqual(len(self.slots), 1)
        self.assertTrue(self.slots[0].occupied)

    def test_kind_is_visit_not_defeat(self):
        """Regression: a rect derived from CARD_SIZE misread the header."""
        self.assertEqual(self.slots[0].task.kind, "VISIT")

    def test_npc_and_building_parse(self):
        task = self.slots[0].task
        self.assertEqual(task.npc, "Honey Haha")
        self.assertEqual(task.location.building, "The Laughin' Place")

    def test_location_parses(self):
        loc = self.slots[0].task.location
        self.assertEqual(loc.street, "Silly Street")
        self.assertEqual(loc.playground, "Toontown Central")

    def test_every_card_line_was_separated(self):
        self.assertEqual(
            self.slots[0].task.raw_lines,
            ["VISIT", "Honey Haha", "The Laughin' Place", "Silly Street",
             "Toontown Central"],
        )


@unittest.skipUnless(COMPLETE_REFERENCE.exists(), "COMPLETE page capture missing")
class CompletedTaskCardTests(unittest.TestCase):
    """A finished task's poster is pale GREEN, not parchment.

    Keying the locator on cream alone made a completed task invisible, and
    because "is this the tasks page?" was "can I see a poster?", the bot then
    decided it had never reached the page at all and clicked the tab until its
    retries ran out -- for the one board state it most needs to read.
    """

    def setUp(self):
        self.frame = _load(COMPLETE_REFERENCE)
        self.assertIsNotNone(self.frame)

    def test_the_green_poster_is_found(self):
        import task_reader as tr

        boxes = tr.detect_task_cards(self.frame)
        self.assertEqual(len(boxes), 1)
        (x0, y0, x1, y1) = boxes[0]
        self.assertAlmostEqual(x0, 142, delta=8)
        self.assertAlmostEqual(y0, 105, delta=8)
        self.assertAlmostEqual(x1 - x0, 244, delta=12)
        self.assertAlmostEqual(y1 - y0, 172, delta=12)

    def test_the_page_is_recognised_as_the_tasks_page(self):
        from live_task_reader import is_tasks_page

        self.assertTrue(is_tasks_page(self.frame))

    def test_the_card_reads_as_a_completed_task(self):
        import task_reader as tr

        try:
            slots = tr.read_task_page(self.frame)
        except Exception as exc:                # no OCR backend installed
            self.skipTest(f"task OCR unavailable: {exc!r}")
        self.assertEqual(len(slots), 1)
        self.assertTrue(slots[0].occupied)
        task = slots[0].task
        self.assertEqual(task.kind, "COMPLETE")
        self.assertTrue(task.location.toon_hq)


class TasksPagePredicateTests(unittest.TestCase):
    def test_is_tasks_page_is_false_on_a_blank_frame(self):
        import numpy as np

        from live_task_reader import is_tasks_page

        self.assertFalse(is_tasks_page(None))
        self.assertFalse(is_tasks_page(np.zeros((600, 800, 3), np.uint8)))

    @unittest.skipUnless(REFERENCE.exists(), "ToonTasks page capture missing")
    def test_is_tasks_page_is_true_on_the_real_page(self):
        from live_task_reader import is_tasks_page

        self.assertTrue(is_tasks_page(_load()))

    def test_other_book_pages_are_rejected(self):
        """The predicate must not let _click_until stop on the wrong page."""
        import cv2 as cv

        from live_task_reader import is_tasks_page

        ui = Path(__file__).with_name("reference_ui")
        others = [
            ui / "gag_page_schticker_book.png",
            ui / "return_to_pg" / "map_page_in_playground.png",
            ui / "return_to_pg" / "ttr-screenshot-Fri-Jul-24-06-16-40-2026-26467.png",
        ]
        checked = 0
        for path in others:
            if not path.exists():
                continue
            checked += 1
            self.assertFalse(is_tasks_page(cv.imread(str(path))), str(path))
        if not checked:
            self.skipTest("no other book-page captures")


if __name__ == "__main__":
    unittest.main()
