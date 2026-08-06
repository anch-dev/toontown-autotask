"""Tests for tools/run_bot_supervised.py -- the unattended-run watchdog.

Three halves, and they fail in different ways, so they are tested separately:

* the SCREEN classifier, against the committed captures of the modals and the
  toon picker.  A false positive here kills a healthy run, so the goldens
  include the in-world and map-page frames it must never claim;
* the STAND-DOWN test, which reads the bot's own log.  Its first version was
  dead code -- it looked for the console line that CAUSED the park, and a
  parked bot writes a status line every tick, so nine minutes of standing
  still put 254 kB between the marker and the end of the file.  The regression
  is pinned with a synthetic log of exactly that shape;
* the TELEMETRY TAIL, which feeds the frozen-world watchdog.  The DECISION it
  feeds is tested separately and against real recordings
  (``tests/test_world_freeze.py``); what is tested here is the plumbing --
  finding the run's recording from its own console output, and reading a file
  that is being appended to while it is read.
"""

import json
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


@unittest.skipUnless(HAVE_SUP, "supervisor unavailable")
class TelemetryTailTests(unittest.TestCase):
    """Where the frozen-world watchdog's poses come from."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.recording = self.root / "recordings" / "20260806-061228"
        self.recording.mkdir(parents=True)
        self.telemetry = self.recording / "telemetry.jsonl"
        self.telemetry.touch()

    def _bot(self, console: str):
        bot = sup.Bot([], self.root, log=lambda _msg: None)
        bot.runs = 1
        bot._path = self.root / "bot.log"
        bot._path.write_text(console, encoding="utf-8")
        return bot

    def _console(self) -> str:
        # Verbatim shape of what street_runtime.build_recorder prints, with
        # the startup noise it lands in the middle of.
        return (
            "Loading graphs...\n"
            f"Flight recording to {self.recording} (telemetry + events every "
            "tick, ~120 s frame ring in memory, 1 keyframe / 5 s to disk). "
            "--no-flight-record disables it; --record gives full frames.\n"
            "Mission: ttc -> Toon HQ\n"
        )

    def _append(self, rows) -> None:
        with open(self.telemetry, "a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")

    @staticmethod
    def _row(t_ms, x=1.5, y=-2.25, heading=134.0, state="RESET"):
        return {
            "t_ms": t_ms,
            "position": None if x is None else [x, y],
            "heading": heading,
            "mission_state": state,
        }

    def test_the_recording_is_found_in_the_runs_own_console_output(self) -> None:
        """No flag to pass and nothing to agree on: the bot announces it."""
        tail = sup.TelemetryTail(log=lambda _m: None)
        bot = self._bot(self._console())
        self._append([self._row(1000.0)])
        samples = tail.samples(bot)
        self.assertEqual(tail.directory, self.recording)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].pose, (1.5, -2.25, 134.0))
        self.assertEqual(samples[0].state, "RESET")

    def test_a_full_record_run_is_found_too(self) -> None:
        bot = self._bot(
            f"Recording to {self.recording} (frames at <= 15 fps, telemetry "
            "every tick).\n"
        )
        tail = sup.TelemetryTail(log=lambda _m: None)
        self._append([self._row(1000.0)])
        self.assertEqual(len(tail.samples(bot)), 1)

    def test_a_run_that_is_not_recording_yields_nothing(self) -> None:
        """--no-flight-record: no watchdog, and nothing that pretends."""
        tail = sup.TelemetryTail(log=lambda _m: None)
        bot = self._bot("Loading graphs...\nMission: ttc -> Toon HQ\n")
        self.assertEqual(tail.samples(bot), [])
        self.assertIsNone(tail.directory)

    def test_only_new_rows_come_back_on_each_poll(self) -> None:
        tail = sup.TelemetryTail(log=lambda _m: None)
        bot = self._bot(self._console())
        self._append([self._row(1000.0), self._row(1100.0)])
        self.assertEqual(len(tail.samples(bot)), 2)
        self.assertEqual(tail.samples(bot), [])
        self._append([self._row(1200.0)])
        self.assertEqual(len(tail.samples(bot)), 1)

    def test_a_half_written_line_is_held_back_and_then_completed(self) -> None:
        """The writer flushes every 50 ticks; a poll can land mid-line."""
        tail = sup.TelemetryTail(log=lambda _m: None)
        bot = self._bot(self._console())
        whole = json.dumps(self._row(1000.0))
        with open(self.telemetry, "a", encoding="utf-8") as handle:
            handle.write(whole + "\n" + whole[:20])
        self.assertEqual(len(tail.samples(bot)), 1)
        with open(self.telemetry, "a", encoding="utf-8") as handle:
            handle.write(whole[20:] + "\n")
        samples = tail.samples(bot)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].t, 1.0)

    def test_a_new_bot_run_starts_the_tail_over(self) -> None:
        """A restart writes a new log AND a new recording; nothing may leak."""
        tail = sup.TelemetryTail(log=lambda _m: None)
        bot = self._bot(self._console())
        self._append([self._row(1000.0)])
        self.assertEqual(len(tail.samples(bot)), 1)
        second = self.root / "recordings" / "20260806-070000"
        second.mkdir()
        (second / "telemetry.jsonl").write_text(
            json.dumps(self._row(50.0)) + "\n", encoding="utf-8")
        bot._path = self.root / "bot-2.log"
        bot._path.write_text(
            f"Flight recording to {second} (telemetry + events every tick, "
            "~120 s ring).\n", encoding="utf-8")
        samples = tail.samples(bot)
        self.assertEqual(tail.directory, second)
        self.assertEqual([s.t for s in samples], [0.05])

    def test_the_tail_and_the_watch_agree_on_a_frozen_run(self) -> None:
        """End to end over the plumbing, with the real decision on top."""
        from ttbot.recovery.world_freeze import WorldFreezeWatch

        tail = sup.TelemetryTail(log=lambda _m: None)
        watch = WorldFreezeWatch()
        bot = self._bot(self._console())
        # Three minutes of driving: nothing fires.
        self._append([self._row(i * 100.0, x=1.5 + i, state="DRIVING")
                      for i in range(1800)])
        self.assertFalse(watch.feed_all(tail.samples(bot)).fire)
        # Then the world stops, in RESET, exactly as 20260806-061228 did.
        self._append([self._row(180_000.0 + i * 100.0) for i in range(2000)])
        verdict = watch.feed_all(tail.samples(bot))
        self.assertTrue(verdict.fire)
        self.assertEqual(verdict.state, "RESET")


if __name__ == "__main__":                          # pragma: no cover
    unittest.main()
