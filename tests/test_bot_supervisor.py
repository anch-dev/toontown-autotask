"""Tests for tools/run_bot_supervised.py -- the unattended-run watchdog.

Two halves, and they fail in different ways, so they are tested separately:

* the SCREEN classifier, against the committed captures of the modals and the
  toon picker.  A false positive here kills a healthy run, so the goldens
  include the in-world and map-page frames it must never claim;
* the STAND-DOWN test, which reads the bot's own log.  Its first version was
  dead code -- it looked for the console line that CAUSED the park, and a
  parked bot writes a status line every tick, so nine minutes of standing
  still put 254 kB between the marker and the end of the file.  The regression
  is pinned with a synthetic log of exactly that shape.
"""

import tempfile
import unittest
from pathlib import Path

from ttbot.paths import REFERENCE_UI

try:
    import cv2 as cv
    HAVE_CV2 = True
except ImportError:                                # pragma: no cover
    HAVE_CV2 = False

import importlib.util

_SPEC = importlib.util.spec_from_file_location(
    "run_bot_supervised",
    Path(__file__).resolve().parents[1] / "tools" / "run_bot_supervised.py",
)
try:
    sup = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(sup)
    HAVE_SUP = True
except Exception:                                  # pragma: no cover - no cv2/win32
    sup = None
    HAVE_SUP = False

REF = Path(str(REFERENCE_UI))
RECONNECT = REF / "reconnect"


def _load(path: Path):
    frame = cv.imread(str(path))
    if frame is None:                              # pragma: no cover
        raise unittest.SkipTest(f"missing capture {path}")
    return frame


@unittest.skipUnless(HAVE_CV2 and HAVE_SUP, "cv2 / supervisor unavailable")
class ScreenClassifierTests(unittest.TestCase):
    def test_the_disconnect_modal_is_recognised_and_located(self) -> None:
        path = RECONNECT / "connection_broken_dialog.png"
        if not path.exists():
            self.skipTest("no disconnect capture")
        frame = _load(path)
        self.assertTrue(sup.is_disconnect_dialog(frame))
        point = sup.dialog_ok_point(frame)
        self.assertIsNotNone(point)
        # The OK disc, not a remembered fraction: within a few percent of the
        # measured live click point.
        self.assertAlmostEqual(point[0], 0.4588, delta=0.03)
        self.assertAlmostEqual(point[1], 0.6550, delta=0.03)

    def test_the_toon_picker_is_recognised(self) -> None:
        """Every real picker on disk, whatever the roster.

        The rule used to be "the MIDDLE card is GREEN", which held only
        because one account's only toon sat in slot 2. All three captures
        differ in roster and hover state; none may be missed, because a
        reconnect that cannot see the picker ends the night.
        """
        seen = 0
        for name in ("toon_picker.png", "toon_picker_two_toons.png",
                     "toon_picker_hover.png"):
            path = RECONNECT / name
            if not path.exists():
                continue
            seen += 1
            with self.subTest(capture=name):
                frame = _load(path)
                self.assertTrue(sup.is_toon_picker(frame))
                self.assertEqual(sup.classify(frame), "picker")
        if not seen:
            self.skipTest("no picker capture")

    def test_the_picker_click_lands_on_the_bots_own_toon(self) -> None:
        """Slot 1, top left -- not "a card".

        The shipped fraction was the middle of the top row, so an unattended
        reconnect logged in as slot 2 and the bot drove a toon with no tasks,
        no gags and no book (live 2026-08-05).  The picker is a 3x2 grid, so
        the click must land in the LEFT third and the TOP half of it.
        """
        x, y = sup.TOON_CARD_FRAC
        self.assertLess(x, 1 / 3, "the click is not in the left column")
        self.assertLess(y, 0.5, "the click is not in the top row")
        path = RECONNECT / "toon_picker.png"
        if not path.exists():
            self.skipTest("no picker capture")
        frame = _load(path)
        h, w = frame.shape[:2]
        # The card is a saturated colour block; the sheet behind it is not.
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        self.assertGreater(
            int(hsv[round(y * h), round(x * w)][1]), 90,
            "the click point is not on a toon card at all")

    def test_a_lit_world_is_never_a_modal_or_a_picker(self) -> None:
        """The whole safety: a cream UI over a LIT street is not a dialog.

        The map page is the sharpest case -- a big pale panel dead centre --
        and the street capture is the ordinary one.
        """
        candidates = [
            REF / "return_to_pg" / "map_page_on_silly_street.png",
            REF / "return_to_pg" / "map_page_in_playground.png",
            REF / "return_to_pg"
            / "ttr-screenshot-Thu-Jul-16-23-27-35-2026-136370.png",
            REF / "indoor_ui" / "task_panel_return_just_for_fun.png",
            REF / "indoor_ui" / "gag_selection_ui.png",
        ]
        for path in candidates:
            if not path.exists():
                continue
            with self.subTest(path.name):
                frame = _load(path)
                self.assertFalse(sup.is_disconnect_dialog(frame))
                self.assertFalse(sup.is_toon_picker(frame))


@unittest.skipUnless(HAVE_SUP, "supervisor unavailable")
class StandDownTests(unittest.TestCase):
    def _bot(self, text: str):
        directory = Path(tempfile.mkdtemp())
        bot = sup.Bot([], directory, log=lambda _msg: None)
        bot.runs = 1
        bot._path = directory / "bot.log"
        bot._path.write_text(text, encoding="utf-8")
        return bot

    def test_a_parked_run_is_seen_however_long_it_has_been_parked(self) -> None:
        """The regression. The CAUSE scrolls away; the STATE does not."""
        parked = (
            "auto: standing down -- nothing runnable\n"
            + "[1/1 IDLE - WAITING TO START] pos=(36.0, 10.5) heading=134.0\n"
            * 6000
        )
        self.assertGreater(len(parked), 250_000, "not the shape that broke it")
        self.assertTrue(self._bot(parked).stood_down())

    def test_a_driving_run_is_not_standing_down(self) -> None:
        driving = "[1/3 DRIVING] pos=(1,2) heading=3 error=4 remaining=5\n" * 400
        self.assertFalse(self._bot(driving).stood_down())

    def test_a_park_with_no_status_line_is_still_seen(self) -> None:
        self.assertTrue(self._bot(
            "noise\n" * 50 + "executor: task NOT acked -- gave up\n"
        ).stood_down())

    def test_no_log_yet_is_not_a_stand_down(self) -> None:
        bot = self._bot("")
        bot._path.unlink()
        self.assertFalse(bot.stood_down())


if __name__ == "__main__":                          # pragma: no cover
    unittest.main()
