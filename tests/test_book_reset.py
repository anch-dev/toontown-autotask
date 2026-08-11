"""Tests for book_reset.py -- the Shticker-book reset + location sensor.

Goldens run on the two 800x600 reference captures in
``reference_ui/return_to_pg/``; the action/handler tests use synthetic frames
and a scripted fake game so they need neither the game nor a GPU.  The single
end-to-end OCR golden is skipped when PaddleOCR is unavailable.
"""

import os
import unittest

from ttbot.paths import REFERENCE_UI
from unittest import mock

import numpy as np

from ttbot.recovery import book_reset as br
from ttbot.mission.mission_contracts import (
    BaseStateHandler, HandlerResult, StateHandler, TickSnapshot,
)

REF_DIR = os.path.join(str(REFERENCE_UI), "return_to_pg")
MAP_IMG = os.path.join(REF_DIR, "ttr-screenshot-Fri-Jul-24-06-16-40-2026-26467.png")
STREET_IMG = os.path.join(REF_DIR, "ttr-screenshot-Thu-Jul-16-23-27-35-2026-136370.png")
# Two captures of the book open on the GAG page -- the page the discriminator
# used to mistake for the map page (see GagPageIsNotTheMapPage below).
GAG_IMG = os.path.join(str(REFERENCE_UI),
                       "gag_page_schticker_book.png")
GAG_IMG_2 = os.path.join(REF_DIR, "map_button_highlighted.png")
# The map page as seen FROM the playground: only "Go Home" is drawn, because
# there is nowhere to go back to. Captured live 2026-07-26.
PLAYGROUND_MAP_IMG = os.path.join(REF_DIR, "map_page_in_playground.png")
# The map page on SILLY STREET, recorded live 2026-08-05 -- the frame that
# showed the reader had never read a street whose line has a single descender
# (FM-63).  Its "Silly Street" scored 0.311 and eighth against a 0.60 accept;
# the read was refused, the reset localized nowhere, and the run spent the rest
# of its life planning against a street the toon had left.
SILLY_MAP_IMG = os.path.join(REF_DIR, "map_page_on_silly_street.png")
# The same page at the ESTATE ("You are at / your estate"), from the Go Home
# detour of the same run.  Not in any vocabulary and MUST stay refused -- the
# fix widened the scale search, and a wider search is exactly how a matcher
# starts finding words that are not there.
ESTATE_MAP_IMG = os.path.join(REF_DIR, "map_page_at_the_estate.png")
# A street battle forming around the toon (recorded live 2026-07-31): the
# book icon is gone and the Options phone occupies its corner slot -- the
# frame whose corner click opened Settings (FM-43).
BATTLE_WAIT_IMG = os.path.join(REF_DIR, "battle_wait_options_in_corner.png")
# The Settings panel itself -- FM-43's aftermath, where a confused run parks
# once something HAS clicked the phone.  Two tabs, because the close X the
# dismissal clicks is panel chrome shared by all of them: the GAMEPLAY capture
# the template was harvested from, and an AUDIO-tab frame recorded live
# (recordings/20260731-080415).
SETTINGS_IMG = os.path.join(str(REFERENCE_UI),
                            "settings_page.png")
SETTINGS_AUDIO_IMG = os.path.join(REF_DIR, "settings_page_audio_tab.png")
# The book icon in both corner states (template sources), and the estate
# frame whose low-contrast icon (green book on green grass) the old unmasked
# matcher scored 0.35 -- the live "failed to read the shticker book" case the
# masked matcher exists for.
SHTICKER_CLOSED_IMG = os.path.join(str(REFERENCE_UI),
                                   "shticker_closed.png")
SHTICKER_HOVER_IMG = os.path.join(str(REFERENCE_UI),
                                  "shticker_mouse_hovering.png")
SHTICKER_ESTATE_IMG = os.path.join(str(REFERENCE_UI),
                                   "bot_failed_read_shticker.png")

try:
    import cv2 as _cv2  # noqa: F401  (the options-icon detector needs it)
    HAVE_CV2 = True
except ImportError:
    HAVE_CV2 = False


# --------------------------------------------------------------------------
# Synthetic frame builders (BGR, matching the live capture convention)
# --------------------------------------------------------------------------

# The yellow the in-playground map page draws: "Go Home" only, i.e. the part
# of BUTTON_BAND_FRAC left of the Back-to-Playground button.
GO_HOME_ONLY_BAND = (405 / 800, 445 / 600, 480 / 800, 475 / 600)


def make_frame(*, is_open: bool, is_map: bool,
               has_back: bool = True) -> np.ndarray:
    """Build a fake 800x600 BGR frame with the requested book cues.

    The backdrop is deliberately LIGHTER than ``br.LOCATION_INK_LEVEL`` so it
    cannot be mistaken for the "You are in:" text; a map frame paints real ink
    bars into the location box, because the map page now needs both a yellow
    button AND location text (see br.detect_book_state).

    ``has_back=False`` is the map page as seen FROM a playground: only the
    "Go Home" button is drawn, so the band is yellow but the Back-to-Playground
    button's own strip is not.
    """
    f = np.full((600, 800, 3), 140, np.uint8)     # neutral grey backdrop
    if is_open:
        sage = (130, 164, 134)                     # BGR sage-green rail
        for frac in (br.LEFT_BORDER_FRAC, br.RIGHT_BORDER_FRAC):
            x0, y0, x1, y1 = frac
            f[round(y0 * 600):round(y1 * 600),
              round(x0 * 800):round(x1 * 800)] = sage
    else:
        # A CLOSED book draws its icon in the corner, and the corner click is
        # now gated on positively matching it (corner_serves_book) -- paste
        # the real template pixels where the harvest took them from, so a
        # synthetic closed-book frame is clickable exactly like a real one.
        # Skipped without cv2, where the gate degrades to the old negative
        # rule and needs no icon.
        icon = br._get_template(br._BOOK_ICON_CLOSED_TEMPLATE_PATH)
        if icon is not None:
            f[536:536 + icon.shape[0], 744:744 + icon.shape[1]] = icon
    if is_map:
        x0, y0, x1, y1 = (br.BUTTON_BAND_FRAC if has_back
                          else GO_HOME_ONLY_BAND)
        f[round(y0 * 600):round(y1 * 600),
          round(x0 * 800):round(x1 * 800)] = (60, 190, 225)   # BGR yellow
        # "You are in: ..." ink: two dark bars covering ~1/3 of the box.
        lx, ly, lw, lh = br.LOCATION_ROI_FRAC
        x, y = round(lx * 800), round(ly * 600)
        w, h = round(lw * 800), round(lh * 600)
        f[y + h // 6:y + h // 3, x:x + w] = 0
        f[y + h // 2:y + 2 * h // 3, x:x + w] = 0
    return f


def black_frame() -> np.ndarray:
    return np.zeros((600, 800, 3), np.uint8)


class FakeOcr:
    """Stand-in location OCR that returns preset lines."""

    def __init__(self, lines):
        self.lines = list(lines)

    def read_lines(self, roi):
        return list(self.lines)


class ScriptedOcr:
    """Location OCR that returns a different line set per call, last repeating.

    The Go Home detour re-reads the map page at the ESTATE, which names no
    playground; this is how a test can tell whether the pre-detour reading was
    kept.
    """

    def __init__(self, *line_sets):
        self.line_sets = [list(ls) for ls in line_sets]
        self.calls = 0

    def read_lines(self, roi):
        lines = self.line_sets[min(self.calls, len(self.line_sets) - 1)]
        self.calls += 1
        return list(lines)


class FakeGame:
    """A tiny state machine that reacts to clicks like the real book UI.

    ``in_playground`` draws the map page WITHOUT its Back-to-Playground button
    (there is nowhere to go back to) and makes that button's click a no-op,
    which is exactly what the live game does; "Go Home" then teleports to the
    estate -- a loading blackout of ``load_frames`` captures -- where the button
    exists again.
    """

    def __init__(self, in_playground=False, load_frames=3):
        self.state = "closed"      # closed / other / map / black
        self.in_playground = in_playground
        self.load_frames = load_frames
        self.clicks = []
        self.went_home = False
        self._black_left = 0
        self._after_black = None

    def capture(self):
        if self.state == "black":
            if self._black_left > 0:
                self._black_left -= 1
                return black_frame()
            if self._after_black is None:
                return black_frame()          # terminal (the real reset ends)
            self.state, self._after_black = self._after_black, None
        return make_frame(is_open=self.state in ("other", "map"),
                          is_map=self.state == "map",
                          has_back=not self.in_playground)

    def click(self, sx, sy):
        self.clicks.append((sx, sy))
        # classify by nearest calibrated fraction (frame == screen here)
        near = lambda frac, tol=40: (abs(sx - frac[0] * 800) < tol
                                     and abs(sy - frac[1] * 600) < tol)
        if near(br.BOOK_TOGGLE_FRAC):
            self.state = "closed" if self.state != "closed" else "other"
        elif near(br.MAP_TAB_FRAC) and self.state in ("other", "map"):
            self.state = "map"
        elif near(br.GO_HOME_FRAC) and self.state == "map":
            # Teleport to the estate: the book closes and the zone loads.
            self.went_home = True
            self.in_playground = False
            self.state = "black"
            self._black_left = self.load_frames
            self._after_black = "closed"
        elif near(br.BACK_TO_PLAYGROUND_FRAC) and self.state == "map":
            if self.in_playground:
                return                        # no button there: nothing happens
            # The teleport: a loading blackout, then the DESTINATION -- book
            # closed, and the toon standing in a playground, so the map page
            # there draws no Back-to-Playground button. This used to be a
            # terminal black frame, because the machine finished at the moment
            # the blackout began; it now reads the destination's own map page
            # to find out where it landed, so the double has to have one.
            self.state = "black"
            self._black_left = self.load_frames
            self._after_black = "closed"
            self.in_playground = True


# --------------------------------------------------------------------------
# Detector goldens
# --------------------------------------------------------------------------

class TestDetectorGoldens(unittest.TestCase):
    def test_map_image_is_open_map_page(self):
        frame = br._load_frame(MAP_IMG)
        state = br.detect_book_state(frame)
        self.assertTrue(state.is_open)
        self.assertEqual(state.page, br.PAGE_MAP)
        self.assertTrue(state.is_map)
        self.assertGreater(state.border_score, br.BORDER_OPEN_THRESHOLD)
        self.assertGreater(state.button_score, br.BUTTON_YELLOW_THRESHOLD)

    def test_street_image_is_closed(self):
        frame = br._load_frame(STREET_IMG)
        state = br.detect_book_state(frame)
        self.assertFalse(state.is_open)
        self.assertEqual(state.page, br.PAGE_NONE)
        self.assertLess(state.border_score, br.BORDER_OPEN_THRESHOLD)

    def test_none_and_empty_frames(self):
        self.assertFalse(br.detect_book_state(None).is_open)
        self.assertFalse(
            br.detect_book_state(np.zeros((0, 0, 3), np.uint8)).is_open)

    def test_black_screen_detection(self):
        self.assertTrue(br.is_black_screen(black_frame()))
        self.assertFalse(br.is_black_screen(br._load_frame(MAP_IMG)))
        self.assertFalse(br.is_black_screen(br._load_frame(STREET_IMG)))

    def test_synthetic_states_round_trip(self):
        self.assertEqual(
            br.detect_book_state(make_frame(is_open=False, is_map=False)).page,
            br.PAGE_NONE)
        self.assertEqual(
            br.detect_book_state(make_frame(is_open=True, is_map=False)).page,
            br.PAGE_OTHER)
        self.assertEqual(
            br.detect_book_state(make_frame(is_open=True, is_map=True)).page,
            br.PAGE_MAP)


class TestGeometrySanity(unittest.TestCase):
    def test_map_tab_in_right_column_upper_half(self):
        x, y = br.MAP_TAB_FRAC
        self.assertGreater(x, 0.8)              # right edge tab column
        self.assertLess(y, 0.35)               # upper part of the book

    def test_back_to_playground_right_of_go_home_in_bottom_band(self):
        self.assertGreater(br.BACK_TO_PLAYGROUND_FRAC[0], br.GO_HOME_FRAC[0])
        for frac in (br.GO_HOME_FRAC, br.BACK_TO_PLAYGROUND_FRAC):
            self.assertGreater(frac[1], 0.7)   # bottom of the page
            self.assertLess(frac[1], 0.85)

    def test_toggle_icon_in_bottom_right_corner(self):
        x, y = br.BOOK_TOGGLE_FRAC
        self.assertGreater(x, 0.9)
        self.assertGreater(y, 0.9)

    def test_click_point_scales_with_frame_size(self):
        clicks = []
        acts = br.BookResetActions(
            capture_fn=lambda: make_frame(is_open=True, is_map=True),
            click_fn=lambda x, y: clicks.append((x, y)),
            frame_size=(1600, 1200), offset=(10, 20), dry_run=False,
            click_delay=0, retries=1, sleep_fn=lambda s: None, log=lambda *a: None)
        acts._click(br.BACK_TO_PLAYGROUND_FRAC, "test")
        # 0.7*1600 + 10 = 1130 ; 0.765*1200 + 20 = 938
        self.assertEqual(clicks[0], (1130, 938))


# --------------------------------------------------------------------------
# Location parsing (no OCR backend needed)
# --------------------------------------------------------------------------

class TestLocationParsing(unittest.TestCase):
    def test_toontown_central_punchline(self):
        loc = br.parse_location_lines(
            ["You are in: Toontown Central", "Punchline Place"])
        self.assertEqual(loc.playground, "Toontown Central")
        self.assertEqual(loc.street, "Punchline Place")
        self.assertTrue(loc.resolved)

    def test_other_playground_street(self):
        loc = br.parse_location_lines(["You are in: The Brrrgh", "Polar Place"])
        self.assertEqual(loc.playground, "The Brrrgh")
        self.assertEqual(loc.street, "Polar Place")

    def test_ocr_noise_still_snaps(self):
        loc = br.parse_location_lines(
            ["You are in: Toontown Centrai", "Punchtine Place"])
        self.assertEqual(loc.playground, "Toontown Central")
        self.assertEqual(loc.street, "Punchline Place")

    def test_prefix_only_playground(self):
        loc = br.parse_location_lines(["You are in: Daisy Gardens"])
        self.assertEqual(loc.playground, "Daisy Gardens")

    def test_read_location_without_ocr_returns_none(self):
        frame = make_frame(is_open=True, is_map=True)

        class NoBackend:
            def read_lines(self, roi):
                return []
        reading = br.read_location(frame, ocr=NoBackend())
        self.assertIsNotNone(reading)
        self.assertIsNone(reading.playground)


class TestLocationOcrSharesTaskReaderEngine(unittest.TestCase):
    """The location fallback must ride task_reader's engine, not build a
    second identical one -- each build costs many seconds (paid inside an
    open-book blind window when lazy) plus its own model memory, and the
    startup warm-up only covers the shared engine."""

    def test_read_lines_routes_through_shared_predict(self):
        from ttbot.tasks import task_reader as tr
        fake_results = [{
            "rec_texts": ["Punchline Place", "You are in: Toontown Central"],
            "rec_scores": [0.9, 0.9],
            "rec_boxes": np.array([[0, 50, 10, 60], [0, 10, 10, 20]]),
        }]
        roi = np.full((40, 200, 3), 200, np.uint8)
        with mock.patch.object(tr.PaddleOcrReader, "shared_predict",
                               return_value=fake_results) as shared:
            lines = br.PaddleLocationOcr().read_lines(roi)
        self.assertEqual(shared.call_count, 1)
        # Rows come back sorted by y: the "You are in:" line first.
        self.assertEqual(lines, ["You are in: Toontown Central",
                                 "Punchline Place"])

    def test_get_engine_delegates_to_task_reader(self):
        from ttbot.tasks import task_reader as tr
        sentinel = object()
        with mock.patch.object(tr.PaddleOcrReader, "_get_engine",
                               return_value=sentinel), \
             mock.patch.object(br.PaddleLocationOcr, "_engine", None):
            self.assertIs(br.PaddleLocationOcr._get_engine(), sentinel)


@unittest.skipUnless(br.PaddleLocationOcr.available(),
                     "PaddleOCR not available in this process")
class TestLocationOcrGolden(unittest.TestCase):
    def test_read_map_image_location(self):
        frame = br._load_frame(MAP_IMG)
        loc = br.read_location(frame)
        self.assertIsNotNone(loc)
        self.assertEqual(loc.playground, "Toontown Central")
        self.assertEqual(loc.street, "Punchline Place")


@unittest.skipUnless(HAVE_CV2 and os.path.exists(MAP_IMG),
                     "cv2 or map capture missing")
class TestLocationTemplates(unittest.TestCase):
    """The template matcher that replaced OCR as the location's primary read.

    The "You are in:" box is a closed vocabulary in a rendered font, so it is
    matched like a task card's body line (task_reader.RenderedLineReader)
    instead of OCR'd: milliseconds against PaddleOCR's seconds-plus-engine
    build.  OCR remains the fallback for whatever the templates refuse.
    """

    def test_street_map_reads_by_template(self):
        loc = br.read_location_by_template(br._load_frame(MAP_IMG))
        self.assertIsNotNone(loc)
        self.assertEqual(loc.playground, "Toontown Central")
        self.assertEqual(loc.street, "Punchline Place")
        self.assertFalse(loc.in_playground)
        self.assertGreater(loc.confidence, 0.0)

    def test_playground_map_reads_in_playground(self):
        if not os.path.exists(PLAYGROUND_MAP_IMG):
            self.skipTest("playground map capture missing")
        loc = br.read_location_by_template(br._load_frame(PLAYGROUND_MAP_IMG))
        self.assertIsNotNone(loc)
        self.assertEqual(loc.playground, "Toontown Central")
        self.assertIsNone(loc.street)
        self.assertTrue(loc.in_playground)

    def test_a_street_line_with_one_descender_still_reads(self):
        """FM-63: the band splitter cuts a line with too little descender ink.

        "Playground" has two descenders and keeps its full 16-row band;
        "Silly Street" has one 'y', whose rows carry 0.008-0.016 of the ROI
        width against the splitter's 0.02 floor, so the band comes back 12 rows
        and every template is rendered a third too small.  Scaling the
        candidates to the strip's WIDTH instead of its height is the fix
        (:func:`book_reset._scaled_line_score`) -- the strip is cropped to its
        ink columns, so its width is trustworthy where its height is not.
        """
        if not os.path.exists(SILLY_MAP_IMG):
            self.skipTest("Silly Street map capture missing")
        loc = br.read_location_by_template(br._load_frame(SILLY_MAP_IMG))
        self.assertIsNotNone(loc)
        self.assertEqual(loc.playground, "Toontown Central")
        self.assertEqual(loc.street, "Silly Street")
        self.assertFalse(loc.in_playground)

    def test_the_estate_page_is_still_refused(self):
        """"your estate" is in no vocabulary: a guess teleports the wrong way."""
        if not os.path.exists(ESTATE_MAP_IMG):
            self.skipTest("estate map capture missing")
        self.assertIsNone(
            br.read_location_by_template(br._load_frame(ESTATE_MAP_IMG)))

    def test_non_map_pages_are_refused_not_guessed(self):
        """A refusal hands over to OCR; a guess would teleport the wrong way."""
        for path in (GAG_IMG, GAG_IMG_2, STREET_IMG):
            if not os.path.exists(path):
                continue
            self.assertIsNone(
                br.read_location_by_template(br._load_frame(path)), path)

    def test_read_location_prefers_templates_over_ocr(self):
        """On a readable map page the OCR backend must never be consulted."""

        class MustNotBeCalled:
            def read_lines(self, roi):
                raise AssertionError("OCR ran despite a template read")

        loc = br.read_location(br._load_frame(MAP_IMG), ocr=MustNotBeCalled())
        self.assertIsNotNone(loc)
        self.assertEqual(loc.playground, "Toontown Central")

    def test_none_and_empty_frames_are_safe(self):
        self.assertIsNone(br.read_location_by_template(None))
        self.assertIsNone(
            br.read_location_by_template(np.zeros((0, 0, 3), np.uint8)))


# --------------------------------------------------------------------------
# Action sequences
# --------------------------------------------------------------------------

class TestActionsDryRun(unittest.TestCase):
    def _dry_actions(self, capture_frame, lines=("You are in: Toontown Central",
                                                 "Punchline Place")):
        self.logs = []
        return br.BookResetActions(
            capture_fn=lambda: capture_frame,
            ocr=FakeOcr(lines), dry_run=True, click_delay=0,
            log=self.logs.append)

    def test_run_book_reset_sequence_from_closed(self):
        acts = self._dry_actions(make_frame(is_open=False, is_map=False))
        result = acts.run_book_reset()
        self.assertTrue(result.book_opened)
        self.assertTrue(result.teleport_initiated)
        self.assertEqual(result.location.playground, "Toontown Central")
        clicks = [m for m in self.logs if "click" in m]
        joined = " | ".join(clicks)
        self.assertIn("open book", joined)
        self.assertIn("goto map page", joined)
        self.assertIn("Back to Playground", joined)
        # Back to Playground must be the LAST click issued.
        self.assertIn("Back to Playground", clicks[-1])

    def test_read_location_via_book_does_not_teleport(self):
        acts = self._dry_actions(make_frame(is_open=True, is_map=True))
        loc = acts.read_location_via_book()
        self.assertEqual(loc.street, "Punchline Place")
        joined = " | ".join(m for m in self.logs if "click" in m)
        self.assertNotIn("Back to Playground", joined)
        self.assertIn("close book", joined)


class TestActionsFakeGame(unittest.TestCase):
    def test_full_reset_against_fake_game(self):
        game = FakeGame()
        acts = br.BookResetActions(
            capture_fn=game.capture, click_fn=game.click,
            ocr=FakeOcr(["You are in: Toontown Central", "Punchline Place"]),
            dry_run=False, click_delay=0, poll_interval=0,
            sleep_fn=lambda s: None, log=lambda *a: None)
        result = acts.run_book_reset()
        self.assertTrue(result.teleport_initiated)
        self.assertEqual(game.state, "black")
        self.assertEqual(result.location.playground, "Toontown Central")

    def test_blocking_reset_goes_home_first_in_the_playground(self):
        game = FakeGame(in_playground=True)
        acts = br.BookResetActions(
            capture_fn=game.capture, click_fn=game.click,
            ocr=FakeOcr(["You are in: Toontown Central", "Playground"]),
            dry_run=False, click_delay=0, poll_interval=0, home_settle=0.0,
            sleep_fn=lambda s: None, log=lambda *a: None)
        result = acts.run_book_reset()
        self.assertTrue(result.teleport_initiated)
        self.assertTrue(game.went_home)
        self.assertEqual(result.location.playground, "Toontown Central")

    def test_open_failure_reports_not_opened(self):
        # A game whose clicks never open the book (capture stuck on grey).
        stuck = make_frame(is_open=False, is_map=False)
        t = {"v": 0.0}

        def clock():
            t["v"] += 0.2
            return t["v"]
        acts = br.BookResetActions(
            capture_fn=lambda: stuck, click_fn=lambda x, y: None,
            dry_run=False, click_delay=0, poll_interval=0, retries=2,
            step_timeout=0.5, sleep_fn=lambda s: None, time_fn=clock,
            log=lambda *a: None)
        result = acts.run_book_reset()
        self.assertFalse(result.book_opened)
        self.assertFalse(result.teleport_initiated)


class TestResetPathNeverBuildsDefaultOcr(unittest.TestCase):
    """The return-to-PG flow must never construct the shared paddle engine.

    Live, ``BookResetActions`` is built with NO ocr injected
    (navigate_mission's reset_actions), and the reset's location read is
    template matching alone: an unreadable box parks the toon unlocalized
    (FM-10), which is exactly what a paddle-less install always did, so
    seconds of OCR mid-recovery bought nothing.  An EXPLICITLY injected
    backend (every other test in this file) is still honoured -- and the
    location-first callers (survey_book, the CLI) keep the default fallback.
    """

    def _forbid_default_ocr(self):
        return mock.patch.object(
            br, "get_default_ocr",
            side_effect=AssertionError("the reset path built the paddle engine"))

    def _actions(self, game, **kwargs):
        return br.BookResetActions(
            capture_fn=game.capture, click_fn=game.click,
            dry_run=False, click_delay=0, poll_interval=0,
            sleep_fn=lambda s: None, log=lambda *a: None, **kwargs)

    def test_blocking_reset_completes_ocr_free(self):
        game = FakeGame()
        with self._forbid_default_ocr():
            result = self._actions(game).run_book_reset()
        self.assertTrue(result.teleport_initiated)
        # Synthetic frames carry no readable text: unresolved, never a failure.
        self.assertTrue(result.location is None
                        or not result.location.resolved)

    def test_machine_reset_completes_ocr_free(self):
        # The playground detour includes the estate RE-read -- the frame that
        # used to cost seconds of OCR only to snap onto nothing.
        game = FakeGame(in_playground=True)
        machine = br.BookResetMachine(self._actions(game, home_settle=0.0))
        with self._forbid_default_ocr():
            for _ in range(60):
                if machine.advance() == br.BookResetMachine.DONE:
                    break
            else:
                raise AssertionError("machine never finished")
        self.assertTrue(machine.result.teleport_initiated)

    def test_read_location_via_book_is_ocr_free_too(self):
        game = FakeGame()
        game.state = "map"
        with self._forbid_default_ocr():
            self._actions(game).read_location_via_book()

    def test_location_first_callers_keep_the_default_fallback(self):
        # survey_book / the CLI still reach for the shared engine when the
        # templates refuse: their whole OUTPUT is the location.
        consulted = []
        frame = make_frame(is_open=True, is_map=True)
        with mock.patch.object(
                br, "get_default_ocr",
                side_effect=lambda: consulted.append(True) or None):
            self.assertIsNone(br.read_location(frame))
        self.assertEqual(consulted, [True])

    def test_use_default_ocr_false_without_a_backend_refuses(self):
        frame = make_frame(is_open=True, is_map=True)
        self.assertIsNone(br.read_location(frame, use_default_ocr=False))


# --------------------------------------------------------------------------
# Handler protocol conformance
# --------------------------------------------------------------------------

def drive_reset(handler, snap, limit=20):
    """Tick a tick-based RESET handler until it returns a non-BUSY result.

    BookResetHandler.step now advances a BookResetMachine one stage-step per
    call (returning BUSY in between), so tests drive it the way the mission loop
    does -- call step() every tick until DONE/ESCALATE.
    """
    for _ in range(limit):
        result = handler.step(snap)
        if result.status != HandlerResult.BUSY:
            return result
    raise AssertionError("reset handler never resolved (stuck BUSY)")


class TestBookResetHandler(unittest.TestCase):
    def _handler(self, capture_frame, dry_run=True):
        acts = br.BookResetActions(
            capture_fn=lambda: capture_frame,
            ocr=FakeOcr(["You are in: Toontown Central", "Punchline Place"]),
            dry_run=dry_run, click_delay=0, sleep_fn=lambda s: None,
            log=lambda *a: None)
        return br.BookResetHandler(acts, log=lambda *a: None)

    def _snap(self):
        return TickSnapshot(now=0.0, state="RESET", leg_index=0,
                            leg_description="leg")

    # -- the cause has cleared before anything was clicked -----------------

    def _coords_lost_handler(self, log=None):
        handler = self._handler(make_frame(is_open=True, is_map=True))
        if log is not None:
            handler.log = log
        handler.reset_context_fn = lambda: "anomaly:COORDS_LOST"
        handler.enter(self._snap())
        return handler

    def _snap_with(self, now=0.0, **kwargs):
        return TickSnapshot(now=now, state="RESET", leg_index=0,
                            leg_description="leg", **kwargs)

    def _past_the_recheck(self, handler):
        """Tick until the re-check window has elapsed with the lock still lost."""
        after = br.BookResetHandler.COORDS_RECHECK_S + 0.1
        handler.step(self._snap_with(now=0.0))
        return handler.step(self._snap_with(now=after))

    def test_a_returning_panel_stands_a_coords_lost_reset_down(self):
        """The ending of a connection stall must not cost a teleport.

        A stall blanks the coordinate readout and hides the book icon
        together; the reset bounces off the missing corner until the client
        comes back, and then both return on nearly the same tick. Whichever
        the bot sees first used to win -- and seeing the icon first meant a
        toon mid-street was walked home for a stall that had already ended.
        """
        handler = self._coords_lost_handler()
        result = handler.step(self._snap_with(coordinates_ready=True))
        self.assertEqual(result.status, HandlerResult.DEFER)
        self.assertIn("came back", result.detail)

    def test_the_bridge_is_not_a_returning_panel(self):
        """Dead reckoning reports ready precisely so driving does not notice.

        Standing a reset down on an ESTIMATE would abandon it on no evidence
        at all -- the same rule the battle detector and the stall watchdog
        apply to the bridge.
        """
        handler = self._coords_lost_handler()
        result = handler.step(self._snap_with(coordinates_ready=True,
                                              dead_reckoned=True))
        self.assertNotEqual(result.status, HandlerResult.DEFER)

    def test_other_causes_are_not_disproved_by_the_panel(self):
        """A wedge is just as wedged with the coordinates back."""
        handler = self._handler(make_frame(is_open=True, is_map=True))
        handler.reset_context_fn = lambda: "escalated:RECOVER STUCK"
        handler.enter(self._snap())
        result = handler.step(self._snap_with(coordinates_ready=True))
        self.assertNotEqual(result.status, HandlerResult.DEFER)

    def test_a_reset_that_has_clicked_something_is_never_abandoned(self):
        """Past the first click the reset owns screen state the runner cannot see."""
        handler = self._coords_lost_handler()
        self._past_the_recheck(handler)          # opens the book
        self.assertFalse(handler._book_untouched())
        result = handler.step(self._snap_with(coordinates_ready=True))
        self.assertNotEqual(result.status, HandlerResult.DEFER)

    def test_a_coords_lost_reset_watches_the_loss_before_it_clicks(self):
        """The icon comes back before the panel, so the icon must not decide.

        The book corner is a template match on static chrome; the coordinate
        panel needs an F1 press, an OCR pass and five smoother samples. At the
        end of a stall the corner is therefore ready first, and clicking on
        that tick is how a toon mid-street gets walked home for a stall that
        had already ended.
        """
        handler = self._coords_lost_handler()
        for t in (0.0, 1.0, 2.0, 2.9):
            result = handler.step(self._snap_with(now=t))
            self.assertEqual(result.status, HandlerResult.BUSY)
            self.assertTrue(handler._book_untouched(), f"clicked at t={t}")
        # ...and the window is a window, not a hold: a loss that persists is
        # still answered with the teleport it always was.
        handler.step(self._snap_with(now=3.1))
        self.assertFalse(handler._book_untouched())

    def test_the_window_says_it_is_waiting_exactly_once(self):
        """Three silent seconds in RESET look like a reset that has wedged."""
        lines: list = []
        handler = self._coords_lost_handler(log=lines.append)
        for t in (0.0, 0.5, 1.0, 2.0):
            handler.step(self._snap_with(now=t))
        watching = [line for line in lines if "watching the coordinate loss" in line]
        self.assertEqual(len(watching), 1, lines)

    def test_a_fight_inside_the_window_still_escapes(self):
        """FM-58's hazard, re-checked because the window makes RESET longer.

        RESET polls no detectors and BATTLE_ENTRY_STATES excludes it, so the
        only way a fight that forms during these three seconds gets fought is
        the battle branch at the very top of `step` handing the tick back. The
        window sits BELOW that branch on purpose; this is the test that keeps
        it there.
        """
        handler = self._coords_lost_handler()
        handler.step(self._snap_with(now=0.0))       # window opens
        result = handler.step(self._snap_with(now=1.0, battle=True))
        self.assertEqual(result.status, HandlerResult.DEFER)
        self.assertIn("battle", result.detail)
        self.assertTrue(handler._book_untouched(), "clicked during a fight")

    def test_the_window_is_only_spent_on_a_coords_lost_reset(self):
        """A wedge escalation must not pay for a race it cannot be in."""
        handler = self._handler(make_frame(is_open=True, is_map=True))
        handler.reset_context_fn = lambda: "escalated:RECOVER STUCK"
        handler.enter(self._snap())
        handler.step(self._snap_with(now=0.0))
        self.assertFalse(handler._book_untouched())

    def test_a_returning_leg_is_not_delayed_or_stood_down(self):
        """RETURNING borrows this handler, and it is not a recovery.

        A leg carrying `teleport_to` uses the book as a SHORTCUT -- the whole
        point is that it needs no coordinate lock and no route. Making it wait
        three seconds, or standing it down because the panel is readable (it
        usually is!), would break the one non-recovery state that comes
        through here.
        """
        for context in ("returning", "escalated:RETURNING"):
            handler = self._handler(make_frame(is_open=True, is_map=True))
            handler.reset_context_fn = lambda c=context: c
            handler.enter(self._snap())
            handler.step(self._snap_with(now=0.0, coordinates_ready=True))
            self.assertFalse(handler._book_untouched(),
                             f"{context} was made to wait")

    def test_a_failure_message_mentioning_lost_coordinates_is_not_the_anomaly(self):
        """`requested:mission failed (coordinates lost for 45s ...)` is a
        REQUESTED reset, not the COORDS_LOST anomaly, and must not get the
        window. Matching on MissionRunner's own `anomaly:` stamp rather than on
        free text is what keeps a reworded failure message out of here.
        """
        handler = self._handler(make_frame(is_open=True, is_map=True))
        handler.reset_context_fn = lambda: (
            "requested:mission failed (coordinates lost for 45s while driving)")
        handler.enter(self._snap())
        handler.step(self._snap_with(now=0.0, coordinates_ready=True))
        self.assertFalse(handler._book_untouched())

    def test_conforms_to_state_handler_protocol(self):
        handler = self._handler(make_frame(is_open=True, is_map=True))
        self.assertIsInstance(handler, StateHandler)
        self.assertIsInstance(handler, BaseStateHandler)

    def test_step_done_on_successful_reset(self):
        handler = self._handler(make_frame(is_open=True, is_map=True))
        snap = self._snap()
        handler.enter(snap)
        result = drive_reset(handler, snap)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertIn("Toontown Central", result.detail)
        self.assertTrue(handler.last_result.teleport_initiated)

    def test_step_returns_busy_before_resolving(self):
        # The reset genuinely spans multiple ticks (never blocks to completion).
        handler = self._handler(make_frame(is_open=True, is_map=True))
        snap = self._snap()
        handler.enter(snap)
        self.assertEqual(handler.step(snap).status, HandlerResult.BUSY)

    def test_step_escalates_when_book_wont_open(self):
        stuck = make_frame(is_open=False, is_map=False)
        t = {"v": 0.0}

        def clock():
            t["v"] += 0.3
            return t["v"]
        acts = br.BookResetActions(
            capture_fn=lambda: stuck, click_fn=lambda x, y: None,
            dry_run=False, click_delay=0, poll_interval=0, retries=1,
            step_timeout=0.5, sleep_fn=lambda s: None, time_fn=clock,
            log=lambda *a: None)
        handler = br.BookResetHandler(acts, log=lambda *a: None)
        snap = self._snap()
        handler.enter(snap)
        result = drive_reset(handler, snap)
        self.assertEqual(result.status, HandlerResult.ESCALATE)

    # -- FM-55: the bot must never be unaware it is at its estate -----------

    class _EstateResult:
        """A machine whose reset ends with the toon still at the estate."""

        BUSY = br.BookResetMachine.BUSY
        DONE = br.BookResetMachine.DONE

        def __init__(self, *a, **k):
            self.result = br.BookResetResult(
                False, False, True, None,
                "clicked Back to Playground; blackout not confirmed",
                at_estate=True,
            )

        def advance(self):
            return self.DONE

    def _estate_handler(self):
        handler = self._handler(make_frame(is_open=True, is_map=True))
        handler._machine_cls = self._EstateResult
        return handler

    def test_a_reset_that_leaves_the_toon_at_the_estate_retries_from_there(self):
        """Escalating hands a lost toon back to the mission layer (FM-55)."""
        handler = self._estate_handler()
        snap = self._snap()
        handler.enter(snap)
        handler._machine = self._EstateResult()
        result = handler.step(snap)
        self.assertEqual(result.status, HandlerResult.BUSY)
        self.assertEqual(handler._estate_retries, 1)

    def test_the_estate_retry_is_bounded_and_says_where_the_toon_is(self):
        handler = self._estate_handler()
        snap = self._snap()
        handler.enter(snap)
        for _ in range(br.BookResetHandler.MAX_ESTATE_RETRIES + 1):
            handler._machine = self._EstateResult()
            result = handler.step(snap)
        self.assertEqual(result.status, HandlerResult.ESCALATE)
        self.assertIn("ESTATE", result.detail)
        self.assertIn("at home", result.detail)

    def test_an_ordinary_failure_still_escalates_at_once(self):
        """`at_estate` is the discriminator; nothing else changed."""
        handler = self._handler(make_frame(is_open=True, is_map=True))
        snap = self._snap()
        handler.enter(snap)

        class _PlainFailure(self._EstateResult):
            def __init__(self, *a, **k):
                self.result = br.BookResetResult(
                    False, False, True, None, "could not reach map page")

        handler._machine = _PlainFailure()
        result = handler.step(snap)
        self.assertEqual(result.status, HandlerResult.ESCALATE)
        self.assertEqual(handler._estate_retries, 0)

    def test_a_confirmed_teleport_out_of_the_estate_is_not_at_estate(self):
        """Going home and then leaving is the detour WORKING, not a failure."""
        machine = br.BookResetMachine(
            br.BookResetActions(
                capture_fn=lambda: make_frame(is_open=True, is_map=True),
                dry_run=True, click_delay=0, sleep_fn=lambda s: None,
                log=lambda *a: None))
        machine._went_home = True
        machine._finish(br.BookResetResult(True, True, True, None, "teleported"))
        self.assertFalse(machine.result.at_estate)
        machine._went_home = True
        machine._finish(br.BookResetResult(False, False, True, None, "nope"))
        self.assertTrue(machine.result.at_estate)

    def _handler_with(self, ocr_lines, *, available_graphs):
        acts = br.BookResetActions(
            capture_fn=lambda: make_frame(is_open=True, is_map=True),
            ocr=FakeOcr(ocr_lines), dry_run=True, click_delay=0,
            sleep_fn=lambda s: None, log=lambda *a: None)
        return br.BookResetHandler(
            acts, log=lambda *a: None, available_graphs=available_graphs)

    def test_reset_graph_resolves_ttc_when_graphed(self):
        # The location reads Toontown Central and ttc is a graphs.json key:
        # the DONE result carries reset_graph="ttc" so the runner localizes
        # against the playground graph (FM-10).
        handler = self._handler_with(
            ["You are in: Toontown Central", "Punchline Place"],
            available_graphs={"ttc", "loopylane"})
        snap = self._snap()
        handler.enter(snap)
        result = drive_reset(handler, snap)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertEqual(result.reset_graph, "ttc")

    def test_reset_graph_none_when_playground_is_ungraphed(self):
        # Toontown Central maps to "ttc", but graphs.json has no such key:
        # no swap (reset_graph=None) -> the runner parks in IDLE, no failure.
        handler = self._handler_with(
            ["You are in: Toontown Central", "Punchline Place"],
            available_graphs={"loopylane"})
        snap = self._snap()
        handler.enter(snap)
        result = drive_reset(handler, snap)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertIsNone(result.reset_graph)

    def test_reset_graph_none_when_location_unreadable(self):
        # OCR produced nothing snappable: the playground is unknown, so no
        # graph swap is attempted (still DONE -> park in IDLE).
        handler = self._handler_with(
            ["!!!"], available_graphs={"ttc"})
        snap = self._snap()
        handler.enter(snap)
        result = drive_reset(handler, snap)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertIsNone(result.reset_graph)

    # -- reset_context gating of the in-place completion (2026-08-03) -------

    def _playground_handler(self, context):
        """Handler over a fake game standing IN the playground."""
        game = FakeGame(in_playground=True)
        acts = br.BookResetActions(
            capture_fn=game.capture, click_fn=game.click,
            ocr=FakeOcr(["You are in: Toontown Central", "Playground"]),
            dry_run=False, click_delay=0, poll_interval=0, home_settle=0.0,
            sleep_fn=lambda s: None, log=lambda *a: None)
        handler = br.BookResetHandler(
            acts, log=lambda *a: None, available_graphs={"ttc"},
            reset_context_fn=lambda: context)
        return handler, game

    def test_battle_escalation_context_finishes_in_place(self):
        # A fled battle's RUN already teleported the toon to the playground:
        # the reset that follows must localize (reset_graph) WITHOUT the
        # Go Home -> estate -> Back to Playground round trip.
        handler, game = self._playground_handler("escalated:BATTLE")
        snap = self._snap()
        handler.enter(snap)
        result = drive_reset(handler, snap, limit=60)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertEqual(result.reset_graph, "ttc")
        self.assertFalse(game.went_home)
        self.assertTrue(handler.last_result.in_place)

    def test_wedge_context_still_takes_the_teleport(self):
        # A stall-chain escalation NEEDS the physical teleport (an in-place
        # completion would leave the toon wedged and loop the watchdog).
        handler, game = self._playground_handler("escalated:RECOVER STUCK")
        snap = self._snap()
        handler.enter(snap)
        result = drive_reset(handler, snap, limit=200)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertTrue(game.went_home)
        self.assertFalse(handler.last_result.in_place)

    def test_no_context_fn_means_the_old_behaviour(self):
        # Handlers built without reset_context_fn (every existing caller and
        # test) keep the Go Home detour unconditionally.
        game = FakeGame(in_playground=True)
        acts = br.BookResetActions(
            capture_fn=game.capture, click_fn=game.click,
            ocr=FakeOcr(["You are in: Toontown Central", "Playground"]),
            dry_run=False, click_delay=0, poll_interval=0, home_settle=0.0,
            sleep_fn=lambda s: None, log=lambda *a: None)
        handler = br.BookResetHandler(
            acts, log=lambda *a: None, available_graphs={"ttc"})
        snap = self._snap()
        handler.enter(snap)
        result = drive_reset(handler, snap, limit=200)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertTrue(game.went_home)


# --------------------------------------------------------------------------
# Tick-based reset machine + explicit MAP-tab click stage (Part B1 / FM-13)
# --------------------------------------------------------------------------

class TestBookResetMachine(unittest.TestCase):
    def _actions(self, game, ocr=None, **kwargs):
        return br.BookResetActions(
            capture_fn=game.capture, click_fn=game.click,
            ocr=ocr or FakeOcr(["You are in: Toontown Central",
                                "Punchline Place"]),
            dry_run=False, click_delay=0, poll_interval=0,
            sleep_fn=lambda s: None, log=lambda *a: None, **kwargs)

    def _drive(self, machine, limit=40):
        for _ in range(limit):
            if machine.advance() == br.BookResetMachine.DONE:
                return machine.result
        raise AssertionError("machine never finished")

    def test_opens_clicks_map_tab_then_confirms_map(self):
        # The book opens on a NON-map page ("other"); the machine must click the
        # 3rd tab (MAP) before reading, and end on the map page.
        game = FakeGame()
        machine = br.BookResetMachine(self._actions(game))
        result = self._drive(machine)
        self.assertTrue(result.teleport_initiated)
        # A MAP-tab click was actually issued (open landed on a non-map page).
        near = lambda frac: any(
            abs(x - frac[0] * 800) < 40 and abs(y - frac[1] * 600) < 40
            for x, y in game.clicks)
        self.assertTrue(near(br.MAP_TAB_FRAC), "map tab was never clicked")

    def test_skips_map_tab_click_when_already_on_map(self):
        # The book opens directly on the map page -> the map-tab click is
        # skipped (page detection), but the reset still proceeds.
        #
        # Only the clicks BEFORE the teleport are the subject: the landing pass
        # re-opens the book on the far side, and the book there opens on
        # whatever page it likes, so a map-tab click after the button is the
        # page detection working rather than failing.
        game = FakeGame()
        game.state = "map"          # already open on the map page
        machine = br.BookResetMachine(self._actions(game))
        result = self._drive(machine)
        self.assertTrue(result.teleport_initiated)
        near = lambda frac, click: (abs(click[0] - frac[0] * 800) < 40
                                    and abs(click[1] - frac[1] * 600) < 40)
        before = []
        for click in game.clicks:
            if near(br.BACK_TO_PLAYGROUND_FRAC, click):
                break
            before.append(click)
        self.assertEqual(
            [c for c in before if near(br.MAP_TAB_FRAC, c)], [],
            "map tab should not be clicked when the book opens on it")

    def test_in_the_playground_it_goes_home_before_going_back(self):
        # The live bug: in the playground the map page draws no "Back to
        # Playground" button, so that click hits empty page and the reset
        # silently never happens. Go Home first, then reset from the estate.
        game = FakeGame(in_playground=True)
        machine = br.BookResetMachine(self._actions(game, home_settle=0.0))
        result = self._drive(machine)
        self.assertTrue(result.teleport_initiated)
        self.assertTrue(game.went_home)
        order = [self._label(x, y) for x, y in game.clicks]
        self.assertIn("go-home", order)
        self.assertIn("back", order)
        self.assertLess(order.index("go-home"), order.index("back"))
        # The book was re-opened and re-paged at the estate.
        self.assertGreater(order.count("map-tab"), 1)

    def test_the_pre_detour_location_survives_the_trip_home(self):
        # The reading taken at the estate names no playground; the one taken
        # before Go Home is what the runner localizes against (FM-10).
        game = FakeGame(in_playground=True)
        ocr = ScriptedOcr(["You are in: Toontown Central", "Playground"],
                          ["You are in: Estate"])
        machine = br.BookResetMachine(
            self._actions(game, ocr=ocr, home_settle=0.0))
        result = self._drive(machine)
        self.assertTrue(result.teleport_initiated)
        self.assertEqual(result.location.playground, "Toontown Central")

    def test_on_a_street_it_never_clicks_go_home(self):
        # The detour is for the playground only: a street map page has the
        # button, so the reset stays the one-click flow it has always been.
        game = FakeGame()
        machine = br.BookResetMachine(self._actions(game))
        result = self._drive(machine)
        self.assertTrue(result.teleport_initiated)
        self.assertFalse(game.went_home)
        self.assertNotIn("go-home", [self._label(x, y) for x, y in game.clicks])

    def test_force_go_home_takes_the_estate_route_despite_the_button(self):
        """FM-66: "Back to Playground" means the playground of THIS zone.

        In a zone the bot cannot work from -- Goofy Speedway, live 2026-08-05
        -- that button is drawn and does nothing useful: it lands the toon in
        the Speedway hub it is already standing in, and every survey after
        that reads `area=unknown` forever. Go Home reaches the estate, and the
        ordinary reset from there returns the toon to its OWN playground; it
        is the only route out that needs no graph.
        """
        game = FakeGame()                      # street map page: button drawn
        machine = br.BookResetMachine(
            self._actions(game, home_settle=0.0), force_go_home=True)
        self._drive(machine)
        self.assertTrue(game.went_home, "never took the estate route")
        self.assertIn("go-home", [self._label(x, y) for x, y in game.clicks])

    def test_the_context_marker_arms_it_on_the_handler(self):
        handler = br.BookResetHandler(
            actions=None,
            reset_context_fn=lambda: "requested:survey named no graphed playground",
            log=lambda *a: None,
        )
        handler.enter(TickSnapshot(now=0.0, state="RESET", leg_index=0,
                                   leg_description="leg"))
        self.assertTrue(handler._force_go_home)
        self.assertFalse(handler._allow_in_place)

    def test_an_ordinary_cause_does_not_arm_it(self):
        handler = br.BookResetHandler(
            actions=None,
            reset_context_fn=lambda: "anomaly:COORDS_LOST",
            log=lambda *a: None,
        )
        handler.enter(TickSnapshot(now=0.0, state="RESET", leg_index=0,
                                   leg_description="leg"))
        self.assertFalse(handler._force_go_home)

    def test_a_go_home_that_never_teleports_gives_up_instead_of_looping(self):
        # The detour is one-shot by construction: a Go Home whose blackout
        # never comes ends the reset (ESCALATE upstream) rather than cycling
        # between the map page and the estate forever.
        class NoGoHomeGame(FakeGame):
            def click(self, sx, sy):
                if (abs(sx - br.GO_HOME_FRAC[0] * 800) < 40
                        and abs(sy - br.GO_HOME_FRAC[1] * 600) < 40):
                    self.clicks.append((sx, sy))   # swallowed by the game
                    return
                super().click(sx, sy)

        game = NoGoHomeGame(in_playground=True)
        t = {"v": 0.0}

        def clock():
            t["v"] += 0.5
            return t["v"]
        acts = br.BookResetActions(
            capture_fn=game.capture, click_fn=game.click,
            ocr=FakeOcr(["You are in: Toontown Central", "Playground"]),
            dry_run=False, click_delay=0, poll_interval=0, retries=2,
            step_timeout=1.0, home_settle=0.0, time_fn=clock,
            sleep_fn=lambda s: None, log=lambda *a: None)
        machine = br.BookResetMachine(acts)
        result = self._drive(machine, limit=200)
        self.assertFalse(result.teleport_initiated)
        self.assertIn("Go Home", result.detail)
        go_homes = [1 for x, y in game.clicks if self._label(x, y) == "go-home"]
        self.assertEqual(sum(go_homes), 1, "Go Home must be one-shot")

    def _label(self, sx, sy, tol=40):
        for frac, name in ((br.BOOK_TOGGLE_FRAC, "toggle"),
                           (br.MAP_TAB_FRAC, "map-tab"),
                           (br.GO_HOME_FRAC, "go-home"),
                           (br.BACK_TO_PLAYGROUND_FRAC, "back")):
            if (abs(sx - frac[0] * 800) < tol and abs(sy - frac[1] * 600) < tol):
                return name
        return "?"

    # -- in-place completion (the post-battle-RUN reset, 2026-08-03) --------

    _PLAYGROUND_LINES = ["You are in: Toontown Central", "Playground"]

    def test_in_place_when_armed_and_the_read_names_the_playground(self):
        # The post-RUN reset: a fled battle already dropped the toon in the
        # playground, so a machine armed with allow_in_place closes the book
        # instead of round-tripping Go Home -> estate -> Back to Playground.
        game = FakeGame(in_playground=True)
        machine = br.BookResetMachine(
            self._actions(game, ocr=FakeOcr(self._PLAYGROUND_LINES),
                          home_settle=0.0),
            allow_in_place=True)
        result = self._drive(machine)
        self.assertTrue(result.success)
        self.assertTrue(result.in_place)
        self.assertFalse(result.teleport_initiated)
        self.assertFalse(game.went_home)
        self.assertEqual(game.state, "closed", "the book must end closed")
        self.assertEqual(result.location.playground, "Toontown Central")

    def test_in_place_needs_the_flag_not_just_the_read(self):
        # A DEFAULT machine keeps the Go Home detour even when the read says
        # playground: an in-place "reset" moves nothing physical, and the
        # wedge/coords-lost causes need the teleport.
        game = FakeGame(in_playground=True)
        machine = br.BookResetMachine(
            self._actions(game, ocr=FakeOcr(self._PLAYGROUND_LINES),
                          home_settle=0.0))
        result = self._drive(machine)
        self.assertTrue(result.teleport_initiated)
        self.assertFalse(result.in_place)
        self.assertTrue(game.went_home)

    def test_in_place_needs_a_positive_playground_read(self):
        # allow_in_place + an unresolved read = the old detour. The missing
        # button alone is not proof of a playground -- a misdetected button
        # must degrade to the round trip, not to a closed book and no reset.
        game = FakeGame(in_playground=True)
        machine = br.BookResetMachine(
            self._actions(game, ocr=FakeOcr(["!!!"]), home_settle=0.0),
            allow_in_place=True)
        result = self._drive(machine)
        self.assertTrue(result.teleport_initiated)
        self.assertFalse(result.in_place)
        self.assertTrue(game.went_home)

    def test_in_place_refused_when_the_read_names_a_street(self):
        # Button missing but the location line reads a STREET: the two
        # channels contradict each other, so take the detour rather than
        # guess which one lied.
        game = FakeGame(in_playground=True)
        machine = br.BookResetMachine(
            self._actions(game, ocr=FakeOcr(["You are in: Toontown Central",
                                             "Punchline Place"]),
                          home_settle=0.0),
            allow_in_place=True)
        result = self._drive(machine)
        self.assertTrue(result.teleport_initiated)
        self.assertFalse(result.in_place)
        self.assertTrue(game.went_home)

    def test_in_place_never_fires_on_a_street(self):
        # On a street the Back-to-Playground button exists, so an armed
        # machine still takes the ordinary one-click teleport.
        game = FakeGame()
        machine = br.BookResetMachine(self._actions(game),
                                      allow_in_place=True)
        result = self._drive(machine)
        self.assertTrue(result.teleport_initiated)
        self.assertFalse(result.in_place)
        self.assertFalse(game.went_home)

    def test_advance_does_one_stage_per_call(self):
        # A single advance() never runs the whole flow: it returns BUSY for the
        # early stages and only DONE at the end.
        game = FakeGame()
        machine = br.BookResetMachine(self._actions(game))
        first = machine.advance()
        self.assertEqual(first, br.BookResetMachine.BUSY)


# --------------------------------------------------------------------------
# FM-43: the Options phone squats in the book's corner while a battle forms,
# and the reset's open-book click used to open Settings instead.
# --------------------------------------------------------------------------


class FakeClock:
    """Injectable monotonic clock whose sleep() advances it."""

    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(seconds, 0.05)


class TestOptionsIconGuard(unittest.TestCase):
    """The corner guard: never click the book toggle at the Options phone."""

    def _battle_frame(self):
        return br._load_frame(BATTLE_WAIT_IMG)

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(BATTLE_WAIT_IMG),
                         "cv2 or the battle-wait capture missing")
    def test_battle_wait_golden_is_detected(self):
        frame = self._battle_frame()
        self.assertGreaterEqual(br.options_icon_score(frame), 0.9)
        self.assertTrue(br.detect_options_icon(frame))

    @unittest.skipUnless(HAVE_CV2, "cv2 missing")
    def test_book_corners_are_not_the_icon(self):
        # Every reference corner that shows the BOOK (open or closed, street
        # or playground) must stay clear of the threshold: a guard that fires
        # on the book itself would deadlock every ordinary reset.
        for path in (MAP_IMG, STREET_IMG, GAG_IMG, PLAYGROUND_MAP_IMG):
            if not os.path.exists(path):
                continue
            score = br.options_icon_score(br._load_frame(path))
            self.assertLess(score, br.OPTIONS_ICON_MATCH_THRESHOLD, path)

    def test_empty_and_synthetic_frames_are_not_the_icon(self):
        # Also the safe degrade: with no frame (or, on machines without cv2,
        # no matcher at all) the detector answers False and the reset behaves
        # exactly as it did before the guard existed.
        self.assertFalse(br.detect_options_icon(None))
        self.assertFalse(br.detect_options_icon(np.zeros((0, 0, 3), np.uint8)))
        self.assertFalse(br.detect_options_icon(
            make_frame(is_open=False, is_map=False)))

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(BATTLE_WAIT_IMG),
                         "cv2 or the battle-wait capture missing")
    def test_machine_defers_instead_of_clicking_the_phone(self):
        frame = self._battle_frame()
        clicks = []
        clock = FakeClock()
        acts = br.BookResetActions(
            capture_fn=lambda: frame,
            click_fn=lambda x, y: clicks.append((x, y)),
            dry_run=False, click_delay=0, poll_interval=0,
            sleep_fn=lambda s: None, time_fn=clock, log=lambda *a: None)
        machine = br.BookResetMachine(acts)
        for _ in range(5):
            self.assertEqual(machine.advance(), br.BookResetMachine.DEFER)
            clock.t += 1.0
        self.assertEqual(clicks, [], "clicked the corner at the Options phone")

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(BATTLE_WAIT_IMG),
                         "cv2 or the battle-wait capture missing")
    def test_machine_defers_forever_while_the_corner_is_unserved(self):
        # Never escalates and never clicks, however long the corner stays
        # unserved: the game hides the icon exactly while something another
        # detector owns is happening (battle forming, door or tunnel
        # transition), and a timer here would fire at the moments patience
        # fixes for free.  What CHANGED is where the waiting happens -- DEFER
        # hands the tick back to the runner instead of holding inside RESET,
        # where no detector is polled and no battle can be entered.
        frame = self._battle_frame()
        clicks = []
        clock = FakeClock()
        acts = br.BookResetActions(
            capture_fn=lambda: frame,
            click_fn=lambda x, y: clicks.append((x, y)),
            dry_run=False, click_delay=0, poll_interval=0,
            options_wait_timeout=10.0,
            sleep_fn=lambda s: None, time_fn=clock, log=lambda *a: None)
        machine = br.BookResetMachine(acts)
        for _ in range(10):
            self.assertEqual(machine.advance(), br.BookResetMachine.DEFER)
            clock.t += 120.0                       # far past any old timeout
        self.assertIsNone(machine.result, "escalated instead of waiting")
        self.assertEqual(clicks, [], "clicked an unconfirmed corner")

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(BATTLE_WAIT_IMG),
                         "cv2 or the battle-wait capture missing")
    def test_a_machine_that_has_clicked_holds_rather_than_defers(self):
        # DEFER's precondition is "nothing has been touched".  Once a corner
        # click is out and awaiting confirmation, the machine owns screen
        # state that the runner cannot see, so an icon that vanishes now must
        # HOLD -- handing the tick back could leave an opened book over the F1
        # panel with nobody expecting it.
        frame = self._battle_frame()
        good = make_frame(is_open=False, is_map=False)
        state = {"served": True}
        clock = FakeClock()
        acts = br.BookResetActions(
            capture_fn=lambda: good if state["served"] else frame,
            click_fn=lambda x, y: None,
            dry_run=False, click_delay=0, poll_interval=0,
            sleep_fn=lambda s: None, time_fn=clock, log=lambda *a: None)
        machine = br.BookResetMachine(acts)
        machine.advance()                       # clicks "open book"
        self.assertFalse(machine.untouched, "no click was issued")
        state["served"] = False
        clock.t += 120.0
        self.assertEqual(machine.advance(), br.BookResetMachine.BUSY)

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(BATTLE_WAIT_IMG),
                         "cv2 or the battle-wait capture missing")
    def test_machine_resumes_when_the_icon_clears(self):
        # A battle that resolves gives the corner back to the book; the held
        # reset must then run to completion, not stay parked.
        battle = self._battle_frame()
        game = FakeGame()
        state = {"battle": True}
        acts = br.BookResetActions(
            capture_fn=lambda: battle if state["battle"] else game.capture(),
            click_fn=game.click,
            ocr=FakeOcr(["You are in: Toontown Central", "Punchline Place"]),
            dry_run=False, click_delay=0, poll_interval=0,
            sleep_fn=lambda s: None, log=lambda *a: None)
        machine = br.BookResetMachine(acts)
        for _ in range(3):
            self.assertEqual(machine.advance(), br.BookResetMachine.DEFER)
        self.assertEqual(game.clicks, [])
        state["battle"] = False
        for _ in range(40):
            if machine.advance() == br.BookResetMachine.DONE:
                break
        else:
            self.fail("machine never finished after the icon cleared")
        self.assertTrue(machine.result.teleport_initiated)
        self.assertTrue(game.clicks, "the book was never clicked open")

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(BATTLE_WAIT_IMG),
                         "cv2 or the battle-wait capture missing")
    def test_blocking_open_book_waits_out_the_icon(self):
        battle = self._battle_frame()
        game = FakeGame()
        state = {"battle_captures": 3}

        def capture():
            if state["battle_captures"] > 0:
                state["battle_captures"] -= 1
                return battle
            return game.capture()

        clock = FakeClock()
        acts = br.BookResetActions(
            capture_fn=capture, click_fn=game.click,
            dry_run=False, click_delay=0, poll_interval=0.25,
            sleep_fn=clock.sleep, time_fn=clock, log=lambda *a: None)
        self.assertTrue(acts.open_book())
        self.assertTrue(game.clicks)

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(BATTLE_WAIT_IMG),
                         "cv2 or the battle-wait capture missing")
    def test_blocking_open_book_gives_up_on_a_stuck_icon(self):
        battle = self._battle_frame()
        clicks = []
        clock = FakeClock()
        acts = br.BookResetActions(
            capture_fn=lambda: battle,
            click_fn=lambda x, y: clicks.append((x, y)),
            dry_run=False, click_delay=0, poll_interval=0.25,
            options_wait_timeout=2.0,
            sleep_fn=clock.sleep, time_fn=clock, log=lambda *a: None)
        self.assertFalse(acts.open_book())
        self.assertEqual(clicks, [], "gave up but still clicked the phone")

    def test_handler_defers_while_a_battle_is_on_screen(self):
        # snapshot.battle (the red gag panel) preempts the reset: battle entry
        # does not preempt RESET at the FSM level, so the handler itself must
        # respect a fight the guard's corner check cannot see (mid-battle the
        # phone rides ABOVE the timer, outside the corner window).
        #
        # With the book not yet opened it DEFERS rather than holding: holding
        # here is what left the toon standing in a fight nothing was fighting
        # (RESET polls no detectors and BATTLE_ENTRY_STATES excludes it), so
        # the tick goes back to the runner, which can enter BATTLE.
        acts = br.BookResetActions(
            capture_fn=lambda: make_frame(is_open=True, is_map=True),
            ocr=FakeOcr(["You are in: Toontown Central", "Punchline Place"]),
            dry_run=True, click_delay=0, sleep_fn=lambda s: None,
            log=lambda *a: None)
        handler = br.BookResetHandler(acts, log=lambda *a: None)
        snap_battle = TickSnapshot(now=0.0, state="RESET", leg_index=0,
                                   leg_description="leg", battle=True)
        handler.enter(snap_battle)
        for _ in range(3):
            self.assertEqual(handler.step(snap_battle).status,
                             HandlerResult.DEFER)
        self.assertIsNone(handler._machine, "the reset ran during a battle")
        snap_clear = TickSnapshot(now=1.0, state="RESET", leg_index=0,
                                  leg_description="leg", battle=False)
        result = drive_reset(handler, snap_clear)
        self.assertEqual(result.status, HandlerResult.DONE)


# --------------------------------------------------------------------------
# The positive book-icon gate: the corner is clicked only once the book icon
# itself template-matches there (closed or hover state).  Anything else --
# the Options phone, a transition fade, a UI no capture has shown -- holds,
# because an unconfirmed corner click is how Settings gets opened (FM-43).
# --------------------------------------------------------------------------


class TestBookIconGate(unittest.TestCase):
    """Confirm the icon before clicking; wait indefinitely otherwise."""

    @unittest.skipUnless(HAVE_CV2, "cv2 missing")
    def test_icon_goldens_are_detected(self):
        # Both corner states, plus the low-contrast estate frame the live bot
        # failed on (green book on green grass: 0.35 unmasked, 0.9456 masked)
        # and the plain street capture.
        for path in (SHTICKER_CLOSED_IMG, SHTICKER_HOVER_IMG,
                     SHTICKER_ESTATE_IMG, STREET_IMG):
            if not os.path.exists(path):
                continue
            frame = br._load_frame(path)
            self.assertGreaterEqual(br.book_icon_score(frame),
                                    br.BOOK_ICON_MATCH_THRESHOLD, path)
            self.assertTrue(br.detect_book_icon(frame), path)
            self.assertTrue(br.corner_serves_book(frame), path)

    @unittest.skipUnless(HAVE_CV2, "cv2 missing")
    def test_impostor_corners_are_not_the_icon(self):
        # The corners that must never be clicked: the Options phone (0.805
        # here; its worst measured stand-in, an indoor phone, reached 0.882
        # against the 0.90 threshold) and the Settings panel's own frames.
        for path in (BATTLE_WAIT_IMG, SETTINGS_IMG, SETTINGS_AUDIO_IMG):
            if not os.path.exists(path):
                continue
            frame = br._load_frame(path)
            self.assertLess(br.book_icon_score(frame),
                            br.BOOK_ICON_MATCH_THRESHOLD, path)
            self.assertFalse(br.corner_serves_book(frame), path)

    def test_empty_frames_are_not_the_icon(self):
        self.assertFalse(br.detect_book_icon(None))
        self.assertFalse(br.detect_book_icon(np.zeros((0, 0, 3), np.uint8)))

    @unittest.skipUnless(HAVE_CV2, "cv2 missing")
    def test_synthetic_closed_frame_passes_the_gate(self):
        # make_frame pastes the real template pixels into the corner, so the
        # scripted FakeGame flows stay clickable under the positive gate.
        self.assertTrue(br.corner_serves_book(
            make_frame(is_open=False, is_map=False)))

    def test_gate_degrades_without_templates(self):
        # No cv2 / assets -> the gate falls back to the old negative rule
        # ("no Options phone detected") instead of refusing every reset.
        blank = np.full((600, 800, 3), 140, np.uint8)
        with mock.patch.object(br, "_book_icon_pairs", []):
            self.assertTrue(br.corner_serves_book(blank))
            with mock.patch.object(br, "detect_options_icon",
                                   return_value=True):
                self.assertFalse(br.corner_serves_book(blank))

    @unittest.skipUnless(HAVE_CV2, "cv2 missing")
    def test_machine_defers_on_an_unconfirmed_corner(self):
        # A corner showing neither icon state nor the phone (a fade, an
        # unknown UI) is not clicked and not escalated: the machine hands the
        # tick back and lets whatever hid the icon resolve through its own
        # channel.
        blank = np.full((600, 800, 3), 140, np.uint8)
        clicks = []
        clock = FakeClock()
        acts = br.BookResetActions(
            capture_fn=lambda: blank,
            click_fn=lambda x, y: clicks.append((x, y)),
            dry_run=False, click_delay=0, poll_interval=0,
            sleep_fn=lambda s: None, time_fn=clock, log=lambda *a: None)
        machine = br.BookResetMachine(acts)
        for _ in range(8):
            self.assertEqual(machine.advance(), br.BookResetMachine.DEFER)
            clock.t += 300.0
        self.assertIsNone(machine.result, "escalated instead of waiting")
        self.assertEqual(clicks, [], "clicked an unconfirmed corner")


# --------------------------------------------------------------------------
# The Settings panel guard: a confused run's last resort.  Once something HAS
# clicked the Options phone (FM-43's aftermath -- a killed run, a pre-guard
# reset, the user), the panel covers the screen, swallows every book click
# under it and never clears on its own; recovery must click its blue close X.
# --------------------------------------------------------------------------


class TestSettingsPageGuard(unittest.TestCase):
    """Detect the Settings panel and click its X before touching the book."""

    def _settings_frame(self):
        return br._load_frame(SETTINGS_IMG)

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(SETTINGS_IMG),
                         "cv2 or the settings capture missing")
    def test_settings_goldens_are_detected(self):
        # Both tabs: the X is panel chrome, identical wherever the panel opens.
        for path in (SETTINGS_IMG, SETTINGS_AUDIO_IMG):
            if not os.path.exists(path):
                continue
            frame = br._load_frame(path)
            self.assertGreaterEqual(br.settings_page_score(frame), 0.95, path)
            self.assertTrue(br.detect_settings_page(frame), path)

    @unittest.skipUnless(HAVE_CV2, "cv2 missing")
    def test_book_frames_are_not_the_settings_page(self):
        # Every ordinary reference frame -- book open or closed, battle
        # forming -- must stay clear of the threshold: a guard that fires on
        # a normal frame would click mid-screen on every reset.  Measured
        # worst non-settings frame over reference_ui + ~2 900 sampled
        # recording frames: 0.61 against the 0.80 threshold.
        for path in (MAP_IMG, STREET_IMG, GAG_IMG, PLAYGROUND_MAP_IMG,
                     BATTLE_WAIT_IMG):
            if not os.path.exists(path):
                continue
            score = br.settings_page_score(br._load_frame(path))
            self.assertLess(score, br.SETTINGS_X_MATCH_THRESHOLD, path)

    def test_empty_and_synthetic_frames_are_not_the_settings_page(self):
        # The safe degrade: no frame (or no cv2) answers False and the reset
        # behaves exactly as it did before the guard existed.
        self.assertFalse(br.detect_settings_page(None))
        self.assertFalse(br.detect_settings_page(np.zeros((0, 0, 3), np.uint8)))
        self.assertFalse(br.detect_settings_page(
            make_frame(is_open=False, is_map=False)))

    @staticmethod
    def _near_x(sx, sy, tol=20):
        return (abs(sx - br.SETTINGS_CLOSE_FRAC[0] * 800) < tol
                and abs(sy - br.SETTINGS_CLOSE_FRAC[1] * 600) < tol)

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(SETTINGS_IMG),
                         "cv2 or the settings capture missing")
    def test_machine_clicks_the_x_then_completes_the_reset(self):
        # Settings up -> the machine's first click is the panel's X, and once
        # the panel closes the ordinary open/map/read/back flow runs to DONE.
        settings = self._settings_frame()
        game = FakeGame()
        state = {"settings": True}

        def capture():
            return settings if state["settings"] else game.capture()

        def click(sx, sy):
            if state["settings"] and self._near_x(sx, sy):
                state["settings"] = False
                return
            game.click(sx, sy)

        acts = br.BookResetActions(
            capture_fn=capture, click_fn=click,
            ocr=FakeOcr(["You are in: Toontown Central", "Punchline Place"]),
            dry_run=False, click_delay=0, poll_interval=0,
            sleep_fn=lambda s: None, log=lambda *a: None)
        machine = br.BookResetMachine(acts)
        for _ in range(40):
            if machine.advance() == br.BookResetMachine.DONE:
                break
        else:
            self.fail("machine never finished after the panel closed")
        self.assertTrue(machine.result.teleport_initiated)
        self.assertFalse(state["settings"], "the X was never clicked")
        self.assertTrue(game.clicks, "the book was never clicked open")
        # No book click may land before the panel was dismissed.
        self.assertTrue(all(not self._near_x(x, y) for x, y in game.clicks))

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(SETTINGS_IMG),
                         "cv2 or the settings capture missing")
    def test_machine_gives_up_when_the_panel_never_closes(self):
        # Bounded like every click stage: retries exhausted -> escalate, and
        # every click it did spend was on the X, never on the book toggle.
        settings = self._settings_frame()
        clicks = []
        clock = FakeClock()
        acts = br.BookResetActions(
            capture_fn=lambda: settings,
            click_fn=lambda x, y: clicks.append((x, y)),
            dry_run=False, click_delay=0, poll_interval=0,
            sleep_fn=lambda s: None, time_fn=clock, log=lambda *a: None)
        machine = br.BookResetMachine(acts)
        for _ in range(20):
            if machine.advance() == br.BookResetMachine.DONE:
                break
            clock.t += acts.step_timeout + 1.0
        else:
            self.fail("machine never gave up on a stuck Settings panel")
        self.assertFalse(machine.result.success)
        self.assertIn("Settings", machine.result.detail)
        self.assertTrue(clicks, "gave up without ever trying the X")
        self.assertTrue(all(self._near_x(x, y) for x, y in clicks),
                        "clicked something other than the X under Settings")

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(SETTINGS_IMG),
                         "cv2 or the settings capture missing")
    def test_blocking_open_book_dismisses_settings_first(self):
        # The blocking flow (survey_book / INIT) takes the same detour.
        settings = self._settings_frame()
        game = FakeGame()
        state = {"settings": True}

        def capture():
            return settings if state["settings"] else game.capture()

        def click(sx, sy):
            if state["settings"] and self._near_x(sx, sy):
                state["settings"] = False
                return
            game.click(sx, sy)

        clock = FakeClock()
        acts = br.BookResetActions(
            capture_fn=capture, click_fn=click,
            dry_run=False, click_delay=0, poll_interval=0.25,
            sleep_fn=clock.sleep, time_fn=clock, log=lambda *a: None)
        self.assertTrue(acts.open_book())
        self.assertFalse(state["settings"])
        self.assertTrue(game.clicks)


if __name__ == "__main__":
    unittest.main()


class GagPageIsNotTheMapPage(unittest.TestCase):
    """Regression: the book remembers its last page.

    ``BUTTON_BAND_FRAC`` used to span x 405..640, which overlapped the GAG
    page's yellow sticky note (x 382..478). The note scored 0.313 against a
    0.15 threshold, so a gag page classified as ``PAGE_MAP``. Because
    ``_click_until`` returns immediately when its predicate already passes,
    ``goto_map_page`` then never clicked the MAP tab at all: the reset OCR'd
    the gag page for "You are in:", found nothing, and clicked
    Back-to-Playground on empty space. The universal reset silently depended
    on which page the book was last left on.
    """

    def _state(self, path):
        import cv2 as cv

        frame = cv.imread(path)
        self.assertIsNotNone(frame, f"missing capture: {path}")
        return br.detect_book_state(frame)

    @unittest.skipUnless(os.path.exists(GAG_IMG), "gag capture missing")
    def test_gag_page_is_open_but_not_the_map(self):
        state = self._state(GAG_IMG)
        self.assertTrue(state.is_open)
        self.assertEqual(state.page, br.PAGE_OTHER)
        self.assertFalse(state.is_map)

    @unittest.skipUnless(os.path.exists(GAG_IMG_2), "second gag capture missing")
    def test_second_gag_capture_agrees(self):
        state = self._state(GAG_IMG_2)
        self.assertTrue(state.is_open)
        self.assertFalse(state.is_map)

    @unittest.skipUnless(os.path.exists(MAP_IMG), "map capture missing")
    def test_the_real_map_page_still_reads_as_the_map(self):
        state = self._state(MAP_IMG)
        self.assertTrue(state.is_open)
        self.assertTrue(state.is_map)

    @unittest.skipUnless(
        os.path.exists(MAP_IMG) and os.path.exists(GAG_IMG),
        "captures missing",
    )
    def test_location_ink_separates_the_pages_by_an_order_of_magnitude(self):
        """The ink gate does the real work; it must not be marginal.

        Yellow alone cannot decide this: the gag page's sticky note (0.313)
        outscores an in-playground map page (0.200), so the button test is only
        a "some button exists" sanity check.
        """
        gag = self._state(GAG_IMG).location_score
        mp = self._state(MAP_IMG).location_score
        self.assertGreaterEqual(mp, br.LOCATION_TEXT_THRESHOLD * 2)
        self.assertLessEqual(gag, br.LOCATION_TEXT_THRESHOLD * 0.5)
        self.assertGreater(mp, gag * 10)

    @unittest.skipUnless(
        os.path.exists(PLAYGROUND_MAP_IMG), "in-playground map capture missing"
    )
    def test_map_page_in_the_playground_is_still_the_map_page(self):
        """Regression: in the playground there is no Back-to-Playground button.

        Narrowing the yellow band to that button (the first fix for the gag
        false positive) rejected every in-playground map page -- caught live,
        where the reset clicked the MAP tab three times, landed on the map, and
        still reported PAGE_OTHER because only "Go Home" was drawn.
        """
        state = self._state(PLAYGROUND_MAP_IMG)
        self.assertTrue(state.is_open)
        self.assertTrue(state.is_map)
        self.assertLess(state.button_score, 0.30)   # one button, not two

    @unittest.skipUnless(
        os.path.exists(PLAYGROUND_MAP_IMG) and os.path.exists(MAP_IMG),
        "map captures missing",
    )
    def test_the_back_to_playground_button_is_seen_only_on_a_street(self):
        """The narrow band answers what the wide one cannot: is it DRAWN?

        In the playground there is no Back-to-Playground button, so clicking
        where it would be does nothing and the reset never happens -- the whole
        reason for the Go Home detour. Measured 0.575 (street) vs exactly 0.000
        (playground), so this is not a marginal call.
        """
        street = self._state(MAP_IMG)
        playground = self._state(PLAYGROUND_MAP_IMG)
        self.assertTrue(street.has_back_to_playground)
        self.assertFalse(playground.has_back_to_playground)
        self.assertEqual(playground.back_button_score, 0.0)
        self.assertGreaterEqual(street.back_button_score,
                                br.BACK_BUTTON_YELLOW_THRESHOLD * 2)

    def test_map_tab_is_the_third_and_gag_the_fourth(self):
        self.assertEqual(br.MAP_TAB_FRAC, br._tab_frac(3))
        self.assertEqual(br.GAG_TAB_FRAC, br._tab_frac(4))
        self.assertEqual(br.TASKS_TAB_FRAC, br._tab_frac(5))

    @unittest.skipUnless(os.path.exists(GAG_IMG), "gag capture missing")
    def test_goto_map_page_actually_clicks_when_starting_on_gags(self):
        """The end-to-end symptom: from the gag page the MAP tab gets clicked."""
        import cv2 as cv

        gag = cv.imread(GAG_IMG)
        map_frame = cv.imread(MAP_IMG)
        clicks = []
        frames = [gag, gag]          # book already open, on the gag page

        def capture():
            return frames[-1]

        def click(x, y):
            clicks.append((x, y))
            frames.append(map_frame)  # the click lands us on the map page

        actions = br.BookResetActions(
            capture_fn=capture, frame_size=(800, 600), click_fn=click,
            sleep_fn=lambda *_: None, click_delay=0,
        )
        self.assertTrue(actions.goto_map_page())
        self.assertTrue(clicks, "MAP tab was never clicked")


def _door_recovery_can_identify() -> bool:
    """Does `DoorRecoveryHandler` have the IDENTIFY phase yet?

    A CAPABILITY probe, not a version check, so the one test below un-skips
    itself the moment the `entry-check` branch (FM-86) merges. That branch owns
    `door_recovery.py`; the `lag-hold` branch owns the book reader the test
    drives INTO it, so the end-to-end can only run where both exist. Skipping
    silently is how a regression turns into nothing at all (WORKTREE_SPLIT.md's
    warning about the fm68 captures), so the reason names the branch.
    """
    try:
        import inspect

        from ttbot.recovery.door_recovery import DoorRecoveryHandler
    except Exception:                            # pragma: no cover - defensive
        return False
    return "identify_fn" in inspect.signature(DoorRecoveryHandler).parameters


class TestThePlaygroundArbitratesTheStreet(unittest.TestCase):
    """FM-83: a confidently-read playground was thrown away over its street.

    Both goldens are live frames from `20260807-161643` / `-162210`, the runs
    where the toon tunnelled into Donald's Dock and nothing in the bot ever
    found out.
    """

    DOCK = os.path.join(REF_DIR, "fm83_donalds_dock_barnacle_boulevard.png")
    CONTROL = os.path.join(REF_DIR, "fm83_ttc_playground_control.png")

    def test_the_live_frame_that_read_as_nothing_now_reads(self) -> None:
        # Line 2 against all twenty streets picks "Baritone Boulevard" (0.711)
        # over the true "Barnacle Boulevard" (0.610) -- at HUD size they are
        # near-anagrams -- and Baritone belongs to Minnie's Melodyland, so the
        # lines "disagreed" and the whole reading was refused. Line 1 had read
        # Donald's Dock at 0.762 against a 0.453 runner-up.
        reading = br.read_location_by_template(br._load_frame(self.DOCK))
        self.assertIsNotNone(reading, "the map page still reads as nothing")
        self.assertEqual(reading.playground, "Donald's Dock")
        self.assertEqual(reading.street, "Barnacle Boulevard")

    def test_the_street_is_matched_against_that_playgrounds_streets_only(self):
        # The mechanism, stated directly: unrestricted, the wrong answer wins.
        from ttbot.tasks import task_vocab as vocab

        reader = br._get_line_reader()
        strips = br._location_line_strips(br._load_frame(self.DOCK))
        (_open_score, wide), _ = br._best_two(
            reader, strips[1],
            list(vocab.ALL_STREETS) + [br.PLAYGROUND_WORD])
        self.assertEqual(wide, "Baritone Boulevard")
        (_narrow_score, narrow), _ = br._best_two(
            reader, strips[1],
            list(vocab.STREETS["Donald's Dock"]) + [br.PLAYGROUND_WORD])
        self.assertEqual(narrow, "Barnacle Boulevard")

    def test_the_playground_control_is_unchanged(self) -> None:
        reading = br.read_location_by_template(br._load_frame(self.CONTROL))
        self.assertEqual(reading.playground, "Toontown Central")
        self.assertTrue(reading.in_playground)
        self.assertIsNone(reading.street)

    def test_every_other_map_page_on_disk_is_unchanged(self) -> None:
        for path, expected in (
            (os.path.join(REF_DIR, "map_page_in_playground.png"),
             "Toontown Central / Playground"),
            (os.path.join(REF_DIR, "map_page_on_silly_street.png"),
             "Toontown Central / Silly Street"),
            (MAP_IMG, "Toontown Central / Punchline Place"),
        ):
            with self.subTest(path=os.path.basename(path)):
                reading = br.read_location_by_template(br._load_frame(path))
                self.assertIsNotNone(reading)
                self.assertEqual(reading.where, expected)

    def test_the_estate_still_refuses(self) -> None:
        # In no vocabulary, and it MUST stay that way: a wrong playground
        # teleports a later reset the wrong way.
        self.assertIsNone(br.read_location_by_template(
            br._load_frame(os.path.join(REF_DIR, "map_page_at_the_estate.png"))))

    @unittest.skipUnless(
        _door_recovery_can_identify(),
        "needs DoorRecoveryHandler(identify_fn=...) -- the IDENTIFY phase is "
        "the `entry-check` branch's (FM-86) and is deliberately not carried "
        "here; this un-skips itself the moment that branch merges")
    def test_the_whole_chain_calls_the_live_frame_a_TUNNEL(self) -> None:
        """The live failure, end to end, on the pixels that produced it.

        `20260807-161643`: the toon tunnelled from Punchline Place to Barnacle
        Boulevard, the map page above was read as nothing, door recovery fell
        through to its 180 and escalated into a book reset -- with
        `current_area` still saying `punchlineplace` for all 369 ticks.
        Reader -> graph key -> verdict, no stubs in between.
        """
        from ttbot.mission.mission_contracts import TickSnapshot
        from ttbot.recovery.door_recovery import DoorRecoveryHandler
        from ttbot.tasks import bot_init, task_resolver

        frame = br._load_frame(self.DOCK)

        class Machine:
            """The read_only book machine, already finished on this frame."""
            result = br.BookResetResult(
                True, False, True, None, "read the map page",
                landing=br.read_location_by_template(frame))

            def advance(self):
                return br.BookResetMachine.DONE

        handler = DoorRecoveryHandler(
            identify_fn=Machine,
            area_key_fn=lambda loc: bot_init.location_graph_key(
                loc, task_resolver.GRAPHS_JSON, strict=True),
            hand_over_fn=lambda: True,
        )

        def snap(now):
            return TickSnapshot(
                now=now, state="RECOVER DOOR", leg_index=0,
                leg_description="punchlineplace -> waypoint",
                coordinates_ready=True, heading=180.0,
                area_graph="punchlineplace")

        handler.enter(snap(0.0))
        handler.step(snap(0.5))                       # WAIT_INTERIOR -> IDENTIFY
        result = handler.step(snap(0.6))              # the read lands
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertEqual(handler.zone_verdict, DoorRecoveryHandler.TUNNEL)
        self.assertIn("Donald's Dock", result.reset_area)
        # And it now HAS a key. Barnacle Boulevard is extracted, so the reading
        # names a coordinate frame the bot can plan in and the run replans
        # there instead of teleporting out and standing down
        # (docs/CROSS_TOONTOWN.md §3). Before 2026-08-08 this was None, which
        # is what the loop's workable-area gate turned into the escape.
        self.assertEqual(result.reset_graph, "barnacleboulevard")


# --------------------------------------------------------------------------
# The landing read: where the teleport ACTUALLY went (2026-08-07)
# --------------------------------------------------------------------------

class TestLandingRead(unittest.TestCase):
    """The map page on the far side of the teleport, not a prediction.

    Before this the reset finished the moment the blackout began and the
    destination was inferred from the reading taken BEFORE the click, on the
    rule "Back to Playground goes to the playground of the zone you are in".
    True for a graphed street; false for the Go Home detour, which is taken
    precisely because that rule does not hold (FM-66); and false for a toon
    that arrived somewhere nobody planned.
    """

    def _actions(self, game, ocr, **kwargs):
        return br.BookResetActions(
            capture_fn=game.capture, click_fn=game.click, ocr=ocr,
            dry_run=False, click_delay=0, poll_interval=0, home_settle=0.0,
            sleep_fn=lambda s: None, log=lambda *a: None, **kwargs)

    def _drive(self, machine, limit=60):
        for _ in range(limit):
            if machine.advance() == br.BookResetMachine.DONE:
                return machine.result
        raise AssertionError("machine never finished")

    def test_landing_is_read_on_the_far_side(self):
        # Origin reads a STREET; the destination's own map page reads the
        # playground hub. Both are kept, and they mean different things.
        game = FakeGame()
        ocr = ScriptedOcr(
            ["You are in: Toontown Central", "Punchline Place"],
            ["You are in: Toontown Central", "Playground"],
        )
        result = self._drive(br.BookResetMachine(self._actions(game, ocr)))
        self.assertTrue(result.teleport_initiated)
        self.assertEqual(result.location.street, "Punchline Place")
        self.assertIsNotNone(result.landing)
        self.assertTrue(result.landing.in_playground)
        self.assertEqual(result.landing.playground, "Toontown Central")

    def test_the_book_is_shut_again_afterwards(self):
        # An open book covers the F1 panel and the runner parks on this DONE
        # expecting to see coordinates: the read is not over until it is shut.
        game = FakeGame()
        ocr = ScriptedOcr(["You are in: Toontown Central", "Playground"])
        self._drive(br.BookResetMachine(self._actions(game, ocr)))
        self.assertEqual(game.state, "closed")

    def test_an_unreadable_landing_is_not_a_failed_reset(self):
        # THE TELEPORT ALREADY HAPPENED. A landing that will not read costs the
        # confirmation and nothing else -- reporting failure here would send the
        # runner into _fail("reset failed") over an optional extra.
        game = FakeGame()
        ocr = ScriptedOcr(
            ["You are in: Toontown Central", "Punchline Place"],
            ["nothing that snaps onto anything"],
        )
        result = self._drive(br.BookResetMachine(self._actions(game, ocr)))
        self.assertTrue(result.success)
        self.assertTrue(result.teleport_initiated)
        self.assertIsNone(result.landing)
        self.assertEqual(result.location.street, "Punchline Place")

    def test_a_destination_that_never_draws_gives_up_and_still_succeeds(self):
        # The blackout that never clears: bounded by zone_load_timeout, and the
        # reset is still a reset.
        clock = [0.0]
        game = FakeGame()
        acts = self._actions(
            game, FakeOcr(["You are in: Toontown Central", "Playground"]),
            time_fn=lambda: clock[0], zone_load_timeout=5.0)
        machine = br.BookResetMachine(acts)
        for _ in range(60):
            if machine.advance() == br.BookResetMachine.DONE:
                break
            if machine._stage == br.BookResetMachine.LAND_LOAD:
                # Freeze the game mid-blackout and run the clock out.
                game._black_left = 99
                clock[0] += 1.0
        self.assertIsNotNone(machine.result)
        self.assertTrue(machine.result.teleport_initiated)
        self.assertIsNone(machine.result.landing)

    def test_verify_landing_off_restores_the_old_finish(self):
        game = FakeGame()
        ocr = FakeOcr(["You are in: Toontown Central", "Punchline Place"])
        result = self._drive(br.BookResetMachine(
            self._actions(game, ocr), verify_landing=False))
        self.assertTrue(result.teleport_initiated)
        self.assertIsNone(result.landing)

    def test_read_only_reads_without_teleporting(self):
        # The identify errand: which zone is this, without giving up where the
        # toon is in order to find out.
        game = FakeGame()
        ocr = FakeOcr(["You are in: Toontown Central", "Silly Street"])
        result = self._drive(br.BookResetMachine(
            self._actions(game, ocr), read_only=True))
        self.assertTrue(result.success)
        self.assertFalse(result.teleport_initiated)
        self.assertEqual(result.landing.street, "Silly Street")
        self.assertEqual(game.state, "closed")
        back = [c for c in game.clicks
                if abs(c[0] - br.BACK_TO_PLAYGROUND_FRAC[0] * 800) < 40
                and abs(c[1] - br.BACK_TO_PLAYGROUND_FRAC[1] * 600) < 40]
        self.assertEqual(back, [], "read_only must never click the button")


class TestHandlerPrefersTheLanding(unittest.TestCase):
    """The handler reports where the toon IS, not where it predicted it would be."""

    def _snap(self):
        return TickSnapshot(now=0.0, state="RESET", leg_index=0,
                            leg_description="leg")

    def _handler(self, game, ocr, **kwargs):
        acts = br.BookResetActions(
            capture_fn=game.capture, click_fn=game.click, ocr=ocr,
            dry_run=False, click_delay=0, poll_interval=0, home_settle=0.0,
            sleep_fn=lambda s: None, log=lambda *a: None)
        kwargs.setdefault("available_graphs", {"ttc"})
        return br.BookResetHandler(acts, log=lambda *a: None, **kwargs)

    def test_the_landing_beats_the_pre_teleport_reading(self):
        # The origin names a playground the bot cannot work from; the landing
        # names one it can. The area reported is the LANDING.
        game = FakeGame()
        ocr = ScriptedOcr(
            ["You are in: Donald's Dock", "Barnacle Boulevard"],
            ["You are in: Toontown Central", "Playground"],
        )
        handler = self._handler(game, ocr)
        snap = self._snap()
        handler.enter(snap)
        result = drive_reset(handler, snap, limit=200)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertEqual(result.reset_graph, "ttc")
        self.assertIn("Toontown Central", result.reset_area)

    def test_an_unread_landing_falls_back_to_the_prediction(self):
        # AND the prediction keeps its PLAYGROUND-only rule. The reading names
        # the street the toon was on; what happened next was a teleport off it,
        # so resolving it street-first would hand the runner `punchlineplace`
        # for a toon standing in the playground -- the FM-10 off-graph failure,
        # reintroduced by a landing read that could not read.
        game = FakeGame()
        ocr = ScriptedOcr(
            ["You are in: Toontown Central", "Punchline Place"],
            ["unreadable"],
        )
        handler = self._handler(
            game, ocr,
            available_graphs={"ttc", "punchlineplace"},
            graph_key_fn=lambda loc: (
                "punchlineplace" if loc.street == "Punchline Place" else "ttc"),
        )
        snap = self._snap()
        handler.enter(snap)
        result = drive_reset(handler, snap, limit=200)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertEqual(result.reset_graph, "ttc")

    def test_an_observed_landing_is_resolved_street_first(self):
        # The other half of the same rule: what an OBSERVED reading names is
        # the frame the toon is standing in, whatever kind of place it is.
        game = FakeGame()
        ocr = ScriptedOcr(
            ["You are in: Toontown Central", "Punchline Place"],
            ["You are in: Toontown Central", "Silly Street"],
        )
        handler = self._handler(
            game, ocr,
            available_graphs={"ttc", "sillystreet"},
            graph_key_fn=lambda loc: (
                "sillystreet" if loc.street == "Silly Street" else "ttc"),
        )
        snap = self._snap()
        handler.enter(snap)
        result = drive_reset(handler, snap, limit=200)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertEqual(result.reset_graph, "sillystreet")

    def test_an_ungraphed_landing_reports_the_name_and_no_graph(self):
        # The toon landed somewhere real the bot has no graph for: the NAME is
        # the honest answer and the key is None, which is what the loop's
        # workable-area gate keys on.
        game = FakeGame()
        ocr = ScriptedOcr(
            ["You are in: Toontown Central", "Punchline Place"],
            ["You are in: Donald's Dock", "Playground"],
        )
        handler = self._handler(game, ocr)
        snap = self._snap()
        handler.enter(snap)
        result = drive_reset(handler, snap, limit=200)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertIsNone(result.reset_graph)
        self.assertIn("Donald's Dock", result.reset_area)


# --------------------------------------------------------------------------
# The Go Home detour must survive its own teleport (live 2026-08-09)
# --------------------------------------------------------------------------

class _NoCornerGame(FakeGame):
    """A playground Go Home whose teleport blackout arrives LATE.

    Two things ``FakeGame`` gets wrong for this bug, and the bug needed both.
    It blacks out on the CLICK, where the live game takes 5.67 / 5.70 / 5.69 s
    to start the fade (three separate runs of 2026-08-09); and its closed-book
    frame always draws the corner icon, where a client mid-teleport draws no
    icon at all -- which is what ``corner_serves_book`` refuses and what the
    reset used to hand the tick back for.
    """

    def __init__(self, clock, delay, **kw):
        super().__init__(in_playground=True, **kw)
        self._clock = clock
        self._delay = delay
        self._home_at = None

    def capture(self):
        if self._home_at is not None:
            if self._clock() - self._home_at >= self._delay:
                self._home_at = None
                self.state = "black"
                self._black_left = self.load_frames
                self._after_black = "closed"
            else:
                # Teleporting: the world is still drawn and the corner serves
                # nothing.  Plain backdrop -- no book rails, no corner icon.
                return np.full((600, 800, 3), 140, np.uint8)
        return super().capture()

    def click(self, sx, sy):
        near = (abs(sx - br.GO_HOME_FRAC[0] * 800) < 40
                and abs(sy - br.GO_HOME_FRAC[1] * 600) < 40)
        if near and self.state == "map":
            self.clicks.append((sx, sy))
            self.went_home = True
            self.in_playground = False        # the estate has the button
            self.state = "closed"
            self._home_at = self._clock()
            return
        super().click(sx, sy)


class TheGoHomeDetourSurvivesItsOwnTeleport(unittest.TestCase):
    """A reset that has clicked Go Home may not be handed back or restarted.

    Live 2026-08-09, four runs.  The toon wedged in the Donald's Dock
    playground, the reset correctly took the Go Home detour, and then:
    ``GO_HOME`` timed out 60 ms before the teleport blackout it was waiting
    for, ``_finish`` reported ``at_estate``, the handler's estate retry dropped
    the machine, the REBUILT machine called itself untouched, and its corner
    guard DEFERred the tick back to DRIVING mid-teleport.  The runner then
    consumed the estate blackout as the door leg's arrival and drove a
    Donald's Dock plan on the player estate for the rest of the run.
    """

    def _snap(self, now=0.0):
        return TickSnapshot(now=now, state="RESET", leg_index=0,
                            leg_description="leg")

    def _plain_actions(self, clock):
        """Actions over a frame that is neither black nor serving the book."""
        return br.BookResetActions(
            capture_fn=lambda: np.full((600, 800, 3), 140, np.uint8),
            click_fn=lambda x, y: None, dry_run=False, click_delay=0,
            poll_interval=0, sleep_fn=lambda s: None, time_fn=clock,
            log=lambda *a: None)

    def _handler(self, game, clock, **kwargs):
        acts = br.BookResetActions(
            capture_fn=game.capture, click_fn=game.click,
            ocr=FakeOcr(["You are in: Donald's Dock", "Playground"]),
            dry_run=False, click_delay=0, poll_interval=0, home_settle=0.0,
            sleep_fn=lambda s: None, time_fn=clock, log=lambda *a: None)
        kwargs.setdefault("available_graphs", {"donaldsdock"})
        return br.BookResetHandler(acts, log=lambda *a: None, **kwargs)

    def _drive(self, handler, clock, *, dt=0.1, limit=4000):
        """Tick like the mission loop until a non-BUSY verdict."""
        for _ in range(limit):
            result = handler.step(self._snap(clock.t))
            if result.status != HandlerResult.BUSY:
                return result
            clock.t += dt
        raise AssertionError("reset handler never resolved (stuck BUSY)")

    # -- the budget --------------------------------------------------------

    def test_the_go_home_budget_covers_the_measured_teleport(self):
        """A ZONE TELEPORT is not a click settling, and 6.0 s was a coin flip.

        The blackout arrives 5.67-5.70 s after the last frame of the map page
        over the three Go Home detours on disk, from a click that lands a tick
        or more later still, on a loop whose perf line reports a worst tick of
        466 ms.
        """
        self.assertGreater(br.BookResetMachine.GO_HOME_BLACKOUT_S, 5.70 * 2)

    def test_a_slow_teleport_no_longer_gives_the_tick_back(self):
        """5.7 s is the MEASURED wait and 6.0 s was the budget, so which of the
        two won was decided by where one tick fell.  Both delays here are the
        same client behaviour: the measurement, and the measurement plus the
        loop's own worst tick (466 ms) and change.
        """
        for delay in (5.7, 6.5):
            with self.subTest(delay=delay):
                clock = FakeClock()
                game = _NoCornerGame(clock, delay=delay)
                handler = self._handler(game, clock)
                handler.enter(self._snap())
                result = self._drive(handler, clock)
                self.assertEqual(result.status, HandlerResult.DONE)
                self.assertTrue(game.went_home)
                # It got OUT of the estate rather than being abandoned in it,
                # and spent no estate retry on a teleport that worked.
                self.assertTrue(handler.last_result.teleport_initiated)
                self.assertFalse(handler.last_result.at_estate)
                self.assertEqual(handler._estate_retries, 0)

    # -- the guard, independent of the budget ------------------------------

    def test_the_guard_holds_even_when_the_budget_is_lost(self):
        """Belt AND braces: with the old budget the run still survives.

        The budget stops the detour failing for no reason; this is what stops
        a detour that fails ANYWAY from killing the run.  Same slow teleport,
        a budget too short for it: the machine gives up, the handler retries
        from the estate, and not one tick is handed back to DRIVING.
        """
        clock = FakeClock()
        game = _NoCornerGame(clock, delay=5.7)
        handler = self._handler(game, clock)
        handler.enter(self._snap())
        with mock.patch.object(br.BookResetMachine, "GO_HOME_BLACKOUT_S", 5.0):
            result = self._drive(handler, clock)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertGreaterEqual(handler._estate_retries, 1)

    def test_a_machine_rebuilt_at_the_estate_is_not_untouched(self):
        acts = br.BookResetActions(
            capture_fn=lambda: make_frame(is_open=False, is_map=False),
            dry_run=True, click_delay=0, sleep_fn=lambda s: None,
            log=lambda *a: None)
        self.assertTrue(br.BookResetMachine(acts).untouched)
        self.assertFalse(br.BookResetMachine(acts, at_estate=True).untouched)

    def test_a_machine_that_went_home_never_defers_off_the_corner(self):
        """The corner guard's own rule, asked of the JOURNEY not the object."""
        clock = FakeClock()
        machine = br.BookResetMachine(self._plain_actions(clock),
                                      at_estate=True)
        for _ in range(5):
            self.assertEqual(machine.advance(), br.BookResetMachine.BUSY)
            clock.t += 0.1

    def test_the_estate_retry_hands_the_next_machine_the_estate(self):
        """The handler's memory outlives the machine it dropped."""
        clock = FakeClock()
        game = _NoCornerGame(clock, delay=5.7)
        handler = self._handler(game, clock)
        handler.enter(self._snap())
        handler._machine = None
        handler._went_home = True
        self.assertFalse(handler._book_untouched())
        handler.step(self._snap(clock.t))
        self.assertTrue(handler._machine._went_home)

    def test_a_defer_from_a_machine_is_refused_once_the_episode_moved(self):
        """The belt: a machine that cannot answer must not abandon the toon."""
        class _AlwaysDefer:
            untouched = True

            def advance(self):
                return br.BookResetMachine.DEFER

        clock = FakeClock()
        game = _NoCornerGame(clock, delay=5.7)
        handler = self._handler(game, clock)
        handler.enter(self._snap())
        handler._went_home = True
        handler._machine = _AlwaysDefer()
        result = handler.step(self._snap(clock.t))
        self.assertEqual(result.status, HandlerResult.BUSY)

    # -- FM-58 must not regress -------------------------------------------

    def test_a_reset_that_has_touched_nothing_still_defers(self):
        """The whole reason DEFER exists: a corner that will not serve the
        book BEFORE anything is clicked hands the tick back, so a battle
        forming around the toon can be fought."""
        clock = FakeClock()
        acts = self._plain_actions(clock)
        self.assertEqual(br.BookResetMachine(acts).advance(),
                         br.BookResetMachine.DEFER)
        handler = br.BookResetHandler(acts, log=lambda *a: None)
        handler.enter(self._snap())
        self.assertEqual(handler.step(self._snap()).status,
                         HandlerResult.DEFER)

    # -- and the hold is bounded ------------------------------------------

    def test_the_estate_hold_gives_up_and_says_where_the_toon_is(self):
        """A hold with nothing to hand back to must still end.

        Nothing else counts these seconds: the runner's deferral watch only
        sees deferrals, and a toon at its estate has no leg to drive.  So the
        machine gives up on the corner after ESTATE_BUDGET_S and reports the
        one fact that matters.
        """
        clock = FakeClock()
        machine = br.BookResetMachine(self._plain_actions(clock),
                                      at_estate=True)
        self.assertEqual(machine.advance(), br.BookResetMachine.BUSY)
        clock.t += br.BookResetMachine.ESTATE_BUDGET_S + 0.1
        self.assertEqual(machine.advance(), br.BookResetMachine.DONE)
        self.assertTrue(machine.result.at_estate)
        self.assertFalse(machine.result.success)
        self.assertIn("estate", machine.result.detail)

    def test_the_whole_detour_is_bounded_when_the_corner_never_returns(self):
        """End to end: MAX_ESTATE_RETRIES + 1 goes, then ESCALATE."""
        clock = FakeClock()
        handler = br.BookResetHandler(self._plain_actions(clock),
                                      log=lambda *a: None)
        handler.enter(self._snap())
        handler._went_home = True
        result = self._drive(handler, clock, dt=1.0)
        self.assertEqual(result.status, HandlerResult.ESCALATE)
        self.assertIn("ESTATE", result.detail)
        self.assertIn("at home", result.detail)
        self.assertEqual(handler._estate_retries,
                         br.BookResetHandler.MAX_ESTATE_RETRIES + 1)


# --------------------------------------------------------------------------
# FM-92: a screen over the corner is DISMISSED, not waited out
# --------------------------------------------------------------------------

PANEL_PET_SHOP_IMG = os.path.join(str(REFERENCE_UI), "indoor_ui",
                                  "npc_panel_pet_shop_doodle.png")
PANEL_PARTY_IMG = os.path.join(str(REFERENCE_UI), "indoor_ui",
                               "npc_panel_party_gate.png")
PANEL_CLOTHING_IMG = os.path.join(str(REFERENCE_UI), "indoor_ui",
                                  "npc_panel_clothing_shop.png")
# The CLIENT's own modal, which draws the identical red disc and whose Cancel
# quits to the launcher.  It belongs to `tools/run_bot_supervised`, which
# answers it by clicking the blue OK.
CONNECTION_MODAL_IMG = os.path.join(str(REFERENCE_UI), "reconnect",
                                    "connection_broken_dialog.png")


class TestDismissableScreenGuard(unittest.TestCase):
    """The Settings panel's lesson, one screen over.

    Live 2026-08-09, four reproductions: the Daisy Gardens Party Planner
    gazebo dialog (worst case a 135 s stall), the Pet Shop's "Adopt a Doodle"
    panel (6 991 consecutive ticks) and the Clothing Shop's dressing screen.
    Each covers the HUD including the book's corner slot, so
    ``corner_serves_book`` refuses (FM-43, rightly), the machine DEFERs
    (FM-58, rightly), the anomaly re-fires, and ``DeferralWatch`` parks the
    run three minutes later calling it LAG.  A connection stall ends on its
    own; a panel does not.
    """

    def _snap(self, now=0.0):
        return TickSnapshot(now=now, state="RESET", leg_index=0,
                            leg_description="leg")

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(PANEL_PET_SHOP_IMG),
                         "cv2 or the FM-92 captures missing")
    def test_the_live_panels_offer_a_click_and_the_others_do_not(self):
        for path in (PANEL_PET_SHOP_IMG, PANEL_PARTY_IMG):
            with self.subTest(os.path.basename(path)):
                self.assertIsNotNone(
                    br.dismissable_screen(br._load_frame(path)), path)
        # The dressing screen is the KNOWN GAP -- no control the capture can
        # see -- and every ordinary frame must stay clear too, or a reset that
        # was working would start clicking mid-screen.
        for path in (PANEL_CLOTHING_IMG, MAP_IMG, STREET_IMG, GAG_IMG,
                     PLAYGROUND_MAP_IMG, BATTLE_WAIT_IMG, SETTINGS_IMG):
            if not os.path.exists(path):
                continue
            with self.subTest(os.path.basename(path)):
                self.assertIsNone(
                    br.dismissable_screen(br._load_frame(path)), path)

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(CONNECTION_MODAL_IMG),
                         "cv2 or the reconnect capture missing")
    def test_the_clients_own_modal_is_never_clicked(self):
        """The one screen where clicking the red disc is actively harmful.

        *Your internet connection ... has been unexpectedly broken* offers OK
        and **Cancel**, drawn in the same artwork as the doodle panel's close
        button -- and Cancel there quits to the launcher.  It belongs to the
        supervisor, which answers it by clicking the blue OK.  Nothing about
        the disc separates the two; what does is that a client modal is drawn
        over a world that is gone, so the HUD went with it and the Options
        phone is not in the corner (0.059 here against 0.70-0.95 on all three
        NPC panels, threshold 0.65).
        """
        frame = br._load_frame(CONNECTION_MODAL_IMG)
        self.assertLess(br.options_icon_score(frame),
                        br.OPTIONS_ICON_MATCH_THRESHOLD)
        self.assertIsNone(br.dismissable_screen(frame))
        # ...and the reader itself is NOT what refuses it -- the disc is real.
        # Stated so that nobody later "fixes" indoor_ui to reject it and
        # deletes the gate that is actually doing the work.
        from ttbot.indoor import indoor_ui
        self.assertTrue(indoor_ui.detect_cancel_button(frame).present)

    def test_a_missing_reader_degrades_to_the_old_behaviour(self):
        """No frame, no cv2, no asset: answer None and wait exactly as before.

        The whole feature is a refinement on a guard that already worked, so
        it may never turn a reset that would have waited into one that fails.
        """
        self.assertIsNone(br.dismissable_screen(None))
        self.assertIsNone(br.dismissable_screen(np.zeros((0, 0, 3), np.uint8)))

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(PANEL_PET_SHOP_IMG),
                         "cv2 or the FM-92 captures missing")
    def test_the_machine_clicks_the_disc_instead_of_deferring(self):
        """The live loop: panel up -> click its cancel -> corner serves the
        book again -> the ordinary reset runs to DONE."""
        panel = br._load_frame(PANEL_PET_SHOP_IMG)
        game = FakeGame()
        state = {"panel": True}

        def capture():
            return panel if state["panel"] else game.capture()

        def click(sx, sy):
            if state["panel"]:
                # Only the disc closes it; anything else lands on the panel.
                if abs(sx - 308) < 12 and abs(sy - 337) < 12:
                    state["panel"] = False
                return
            game.click(sx, sy)

        acts = br.BookResetActions(
            capture_fn=capture, click_fn=click,
            ocr=FakeOcr(["You are in: Toontown Central", "Punchline Place"]),
            dry_run=False, click_delay=0, poll_interval=0,
            sleep_fn=lambda s: None, log=lambda *a: None)
        machine = br.BookResetMachine(acts)
        # It must NOT hand the tick back on the first look: there is something
        # actionable on screen and deferring is what looped for three minutes.
        self.assertEqual(machine.advance(), br.BookResetMachine.BUSY)
        for _ in range(60):
            if machine.advance() == br.BookResetMachine.DONE:
                break
        else:
            self.fail("the machine never finished after the panel closed")
        self.assertFalse(state["panel"], "the cancel disc was never clicked")
        self.assertTrue(machine.result.teleport_initiated)
        self.assertEqual(machine.dismissals, 1)

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(PANEL_PET_SHOP_IMG),
                         "cv2 or the FM-92 captures missing")
    def test_a_screen_that_will_not_close_falls_back_to_the_old_wait(self):
        """A disc that does not dismiss anything is not a failed reset.

        Unlike the Settings X -- fixed, certain chrome -- this one might be a
        false positive, so the machine spends its bound and then behaves
        EXACTLY as it did before FM-92: DEFER, hand the tick back, let the
        state that can observe do the observing.
        """
        panel = br._load_frame(PANEL_PET_SHOP_IMG)
        clock = FakeClock()
        acts = br.BookResetActions(
            capture_fn=lambda: panel, click_fn=lambda x, y: None,
            dry_run=False, click_delay=0, poll_interval=0,
            sleep_fn=lambda s: None, time_fn=clock, log=lambda *a: None)
        machine = br.BookResetMachine(acts)
        for _ in range(400):
            status = machine.advance()
            if status == br.BookResetMachine.DEFER:
                break
            self.assertNotEqual(status, br.BookResetMachine.DONE,
                                "a stubborn screen must not fail the reset")
            clock.t += 1.0
        else:
            self.fail("the machine never went back to deferring")
        self.assertEqual(machine.dismissals,
                         br.BookResetMachine.MAX_DISMISSALS)
        self.assertTrue(machine.untouched,
                        "a spent dismiss must leave the machine deferrable")

    @unittest.skipUnless(HAVE_CV2 and os.path.exists(PANEL_PET_SHOP_IMG),
                         "cv2 or the FM-92 captures missing")
    def test_the_bound_survives_the_handler_dropping_the_machine(self):
        """The bound has to be a property of the EPISODE, not of the object.

        ``BookResetHandler`` drops its machine on every DEFER so the next lap
        starts clean -- which is right, and which would make a per-machine
        counter reset once a second and bound nothing at all.  Same reasoning
        as ``at_estate``: ask the journey.
        """
        panel = br._load_frame(PANEL_PET_SHOP_IMG)
        clock = FakeClock()
        acts = br.BookResetActions(
            capture_fn=lambda: panel, click_fn=lambda x, y: None,
            dry_run=False, click_delay=0, poll_interval=0,
            sleep_fn=lambda s: None, time_fn=clock, log=lambda *a: None)
        handler = br.BookResetHandler(acts, log=lambda *a: None)
        handler.enter(self._snap())
        for _ in range(600):
            handler.step(self._snap(clock.t))
            clock.t += 1.0
            if handler._dismissals >= br.BookResetMachine.MAX_DISMISSALS:
                break
        self.assertEqual(handler._dismissals,
                         br.BookResetMachine.MAX_DISMISSALS)
        # ...and it stays there however many laps the handler runs.
        for _ in range(200):
            handler.step(self._snap(clock.t))
            clock.t += 1.0
        self.assertEqual(handler._dismissals,
                         br.BookResetMachine.MAX_DISMISSALS)

    def test_a_corner_that_serves_the_book_never_asks_the_question(self):
        """Cost and safety in one: the reader only ever runs on a frame the
        reset is already stuck on, so it costs nothing on the happy path and
        its false positives can only ever be drawn from that population."""
        asked = []
        game = FakeGame()
        real = br.dismissable_screen

        def spy(frame):
            asked.append(True)
            return real(frame)

        acts = br.BookResetActions(
            capture_fn=game.capture, click_fn=game.click,
            ocr=FakeOcr(["You are in: Toontown Central", "Punchline Place"]),
            dry_run=False, click_delay=0, poll_interval=0,
            sleep_fn=lambda s: None, log=lambda *a: None)
        machine = br.BookResetMachine(acts)
        br.dismissable_screen = spy
        try:
            for _ in range(40):
                if machine.advance() == br.BookResetMachine.DONE:
                    break
        finally:
            br.dismissable_screen = real
        self.assertTrue(machine.result.teleport_initiated)
        self.assertEqual(asked, [], "the reader ran on a healthy corner")
