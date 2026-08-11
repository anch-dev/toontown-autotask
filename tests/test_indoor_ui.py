"""Tests for the indoor NPC UIs: reading them (`indoor_ui`) and clicking them
(`indoor_ui_actions`).

Two halves, deliberately different in kind:

* the **golden** tests run the real detectors over the real reference captures
  in ``reference_ui/`` -- including the frames that must NOT match, since the
  Shticker book's gag page is the one thing in the game that looks like a gag
  shop and every false positive found while building this module was a book
  page;
* the **click** tests use a scripted fake screen, so the buy/choose logic is
  exercised with no game, no clicks and no OCR.  The fake is a *state machine*
  rather than a still: `buy` verifies by re-reading, so a static frame would
  test nothing about the retry rules.

Card PARSING is not tested here.  It is `task_reader`'s, it needs PaddleOCR,
and this module's contribution to it is the crop -- which the golden tests
cover by checking the card boxes land where the cards are.
"""

import unittest

from ttbot.paths import REFERENCE_UI
from pathlib import Path

import numpy as np

from ttbot.indoor import indoor_ui as ui
from ttbot.indoor import indoor_ui_actions as actions
REF = REFERENCE_UI
INDOOR = REF / "indoor_ui"

_HAVE_CV = True
try:
    import cv2 as cv
except Exception:                                    # pragma: no cover
    _HAVE_CV = False


def _load(path: Path):
    frame = cv.imread(str(path))
    if frame is None:
        raise unittest.SkipTest(f"missing reference capture: {path}")
    return frame


needs_refs = unittest.skipUnless(
    _HAVE_CV and INDOOR.is_dir(), "reference captures / cv2 unavailable")


# ---------------------------------------------------------------------------
# Golden: identification
# ---------------------------------------------------------------------------

@needs_refs
class IdentificationTests(unittest.TestCase):
    """Every reference frame must be named correctly, or named NONE."""

    def test_gag_shop_capture_is_the_gag_shop(self) -> None:
        reading = ui.identify(_load(INDOOR / "gag_selection_ui.png"))
        self.assertEqual(reading.kind, ui.UI_GAG_SHOP)
        self.assertEqual(reading.confidence, 1.0)

    def test_task_selection_capture_is_a_choice_panel(self) -> None:
        reading = ui.identify(_load(INDOOR / "task_selection_screen.png"))
        self.assertEqual(reading.kind, ui.UI_TASK_PANEL)
        self.assertIsNotNone(reading.task_panel)
        self.assertEqual(reading.task_panel.kind, ui.TASK_CHOICE)

    def test_return_capture_is_a_return_panel(self) -> None:
        reading = ui.identify(_load(INDOOR / "return_task_screen.png"))
        self.assertEqual(reading.kind, ui.UI_TASK_PANEL)
        self.assertEqual(reading.task_panel.kind, ui.TASK_RETURN)

    def test_expectation_never_decides_the_answer(self) -> None:
        """A wrong ``expect`` reorders the tests and nothing else."""
        frame = _load(INDOOR / "task_selection_screen.png")
        reading = ui.identify(frame, expect=ui.UI_GAG_SHOP)
        self.assertEqual(reading.kind, ui.UI_TASK_PANEL)

    def test_the_shticker_gag_page_is_not_the_gag_shop(self) -> None:
        """The book's gag page has the same seven track bars as the shop.

        It scored 0.71 on the bars alone -- comfortably over the accept
        threshold -- and only the confirm tick tells them apart.
        """
        frame = _load(REF / "gag_page_schticker_book.png")
        self.assertEqual(ui.identify(frame).kind, ui.UI_NONE)
        self.assertLess(ui.confirm_tick_score(frame), ui.CONFIRM_MIN_FRAC)

    def test_no_reference_frame_without_a_ui_matches_one(self) -> None:
        quiet = sorted((REF / "interior").glob("*.png")) \
            + sorted((REF / "return_to_pg").glob("*.png")) \
            + sorted((REF / "tasks").glob("*.png"))
        if not quiet:
            self.skipTest("no non-UI reference frames present")
        for path in quiet:
            frame = cv.imread(str(path))
            if frame is None:
                continue
            with self.subTest(path.name):
                self.assertEqual(ui.identify(frame).kind, ui.UI_NONE)

    def test_every_dialogue_capture_is_dialogue(self) -> None:
        for name in ("dialogue_bubble_example.png",
                     "dialogue_bubble_with_coord_bubble.png",
                     "dialogue_bubble_dim_arrow.png",
                     "dialogue_bubble_close_button.png",
                     "dialogue_bubble_close_hover.png",
                     "dialogue_bubble_three_lines.png",
                     "dialogue_bubble_short_line.png",
                     "dialogue_bubble_one_word.png"):
            with self.subTest(name):
                reading = ui.identify(_load(INDOOR / name))
                self.assertEqual(reading.kind, ui.UI_DIALOGUE)
                self.assertIsNotNone(reading.dialogue)
                self.assertIsNotNone(reading.dialogue.click_point)


# ---------------------------------------------------------------------------
# Golden: the dialogue balloon
# ---------------------------------------------------------------------------

@needs_refs
class DialogueReadingTests(unittest.TestCase):
    """The balloon, the arrow, and the thing that looks exactly like both."""

    def test_the_button_lands_inside_the_balloon(self) -> None:
        for name in ("dialogue_bubble_example.png",
                     "dialogue_bubble_with_coord_bubble.png",
                     "dialogue_bubble_dim_arrow.png",
                     "dialogue_bubble_close_button.png",
                     "dialogue_bubble_close_hover.png",
                     "dialogue_bubble_three_lines.png",
                     "dialogue_bubble_short_line.png",
                     "dialogue_bubble_one_word.png"):
            with self.subTest(name):
                state = ui.detect_dialogue(_load(INDOOR / name))
                self.assertTrue(state.present)
                self.assertTrue(state.has_button)
                x0, y0, x1, y1 = state.box
                ax, ay = state.button_point
                self.assertTrue(x0 <= ax <= x1 and y0 <= ay <= y1)
                # Low on the right: that is what the button IS, and the two
                # nametag false positives both failed on this and nothing else.
                # The x floor is the module's own, not a rounder number, because
                # the fraction shrinks with the balloon -- 0.93 on a 212 px one
                # and 0.583 on "Bye!" at 60 px (see BALLOON_BUTTON_MIN_X_FRAC).
                self.assertGreater((ax - x0) / (x1 - x0),
                                   ui.BALLOON_BUTTON_MIN_X_FRAC)
                self.assertGreater((ay - y0) / (y1 - y0), 0.4)

    def test_the_last_line_of_a_conversation_carries_a_CLOSE_cross(self) -> None:
        """The glyph the module did not know about, and what it cost.

        ``dialogue_bubble_close_button.png`` is the live frame the bot gave up
        on: "Have fun in Toontown!" with a red cross where an arrow would be.
        With only the blue band calibrated it read as a balloon with nothing to
        click, so the quiet clock ran out under it, the bot declared the
        conversation over, and the balloon it never dismissed went on hiding
        the coordinate panel that the walk-out leg then failed for.
        """
        state = ui.detect_dialogue(_load(INDOOR / "dialogue_bubble_close_button.png"))
        self.assertTrue(state.has_button, state.describe())
        self.assertEqual(state.button_kind, ui.BUTTON_CLOSE)
        self.assertTrue(state.closes_conversation)
        # Measured on that capture; the bot has to hit a ~10x9 px glyph.
        self.assertEqual(state.click_point, (625, 152))

    def test_the_dim_phase_of_the_forward_arrow_is_still_an_arrow(self) -> None:
        """The arrow PULSES, and the old band's floor sat inside the pulse.

        Same balloon, same pixel, two hues: 103 on the bright phase and 94 on
        the dim one.  A floor at 95 therefore made the reading a coin flip per
        tick -- 52% of 1069 measured glyphs across the recording -- which is how
        one missed click could end a conversation that was still going.
        """
        state = ui.detect_dialogue(_load(INDOOR / "dialogue_bubble_dim_arrow.png"))
        self.assertTrue(state.has_button, state.describe())
        self.assertEqual(state.button_kind, ui.BUTTON_FORWARD)
        self.assertFalse(state.closes_conversation)
        self.assertEqual(state.click_point, (591, 152))

    def test_a_three_line_balloon_is_still_a_balloon(self) -> None:
        """The tall case the aspect floor was guessed for, now measured.

        ``dialogue_bubble_three_lines.png`` is a live capture of the stuck
        state: three lines of text, so 213x108 and aspect 1.97 against the
        four one- and two-line captures' 1.89..3.21.  The floor is 1.35, so
        this does not move it -- but it is the first real evidence that a
        multi-line balloon lands where the floor assumed it would.
        """
        state = ui.detect_dialogue(_load(INDOOR / "dialogue_bubble_three_lines.png"))
        self.assertTrue(state.present)
        self.assertEqual(state.box, (427, 70, 640, 178))
        self.assertEqual(state.button_kind, ui.BUTTON_FORWARD)
        self.assertEqual(state.click_point, (625, 152))

    def test_a_short_line_makes_a_nametag_sized_balloon(self) -> None:
        """The smallest balloon seen, and it used to be invisible.

        "Good luck!" is 106x65 px -- 0.0098 of the frame and 0.133 of its width
        -- against old floors of 0.012 and 0.18 set to keep nametags out.  It
        failed BOTH, so the balloon was never a candidate and the CLOSE cross
        in it was never reachable: the bot stood in front of a conversation it
        could not see, on a frame where a human dismissed it in one click.
        """
        frame = _load(INDOOR / "dialogue_bubble_short_line.png")
        state = ui.detect_dialogue(frame)
        self.assertTrue(state.present, state.describe())
        self.assertEqual(state.box, (420, 112, 526, 177))
        x0, y0, x1, y1 = state.box
        self.assertLess((x1 - x0) / 800.0, 0.18)     # under the OLD width floor
        self.assertEqual(state.button_kind, ui.BUTTON_CLOSE)
        self.assertEqual(state.click_point, (513, 152))
        self.assertEqual(ui.identify(frame).kind, ui.UI_DIALOGUE)

    def test_a_one_word_balloon_is_taller_than_it_is_wide(self) -> None:
        """FM-41's first half: the aspect rule is false for a short balloon.

        "Bye!" -- the line every conversation in ``recordings/20260729-142437``
        signs off with -- is 60x63 px, aspect **0.95**.  The post-FM-36 floors
        (0.0075 area, 0.11 width, 1.35 aspect) rejected it three times over, so
        the balloon carrying the CLOSE cross was never even a candidate and the
        run stood in front of it until the quiet clock ran out.  The game wraps
        balloon text at a fixed width but does not pad it out to one, so there
        is no lower bound on width beyond the button and its margins.
        """
        frame = _load(INDOOR / "dialogue_bubble_one_word.png")
        state = ui.detect_dialogue(frame)
        self.assertTrue(state.present, state.describe())
        self.assertEqual(state.box, (418, 112, 478, 175))
        x0, y0, x1, y1 = state.box
        self.assertLess((x1 - x0) / float(y1 - y0), 1.0)   # taller than wide
        self.assertEqual(state.button_kind, ui.BUTTON_CLOSE)
        self.assertEqual(state.click_point, (453, 151))
        self.assertEqual(ui.identify(frame).kind, ui.UI_DIALOGUE)

    def test_the_close_cross_turns_gold_under_the_mouse_pointer(self) -> None:
        """FM-41's second half, and the bot does it to itself.

        The cross has a rollover image -- gold disc, hue 23, against the resting
        red's 178 -- and the pointer that triggers it is the bot's own, left
        wherever the click layer last pressed.  A forward arrow on one page and
        the close cross on the next sit on the same row a few pixels apart, so
        paging through a conversation is precisely the way to arrive at a cross
        the reader cannot see.  Measured in ``recordings/20260729-143306``: the
        bot clicked a forward arrow at (623, 151), the cross came up 6 px away
        and stayed gold for 1533 consecutive frames -- the whole time the run
        was stuck.
        """
        frame = _load(INDOOR / "dialogue_bubble_close_hover.png")
        state = ui.detect_dialogue(frame)
        self.assertTrue(state.has_button, state.describe())
        self.assertEqual(state.button_kind, ui.BUTTON_CLOSE)
        self.assertTrue(state.closes_conversation)
        self.assertEqual(state.click_point, (618, 152))
        # ...and it really is the gold state, not a red one read loosely.
        hsv = cv.cvtColor(frame[147:157, 613:623], cv.COLOR_BGR2HSV)
        self.assertLess(int(np.median(hsv[:, :, 0])), 40)
        self.assertEqual(ui.identify(frame).kind, ui.UI_DIALOGUE)

    def test_the_size_floors_still_sit_below_every_measured_balloon(self) -> None:
        """A floor above the smallest real balloon is invisible until it bites.

        This is the guard on the constants themselves: raise any of them back
        toward its old value and "Bye!" silently stops being a balloon again,
        which is exactly how the failure presented -- as a bot that had nothing
        to say for itself.  Both smallest-known balloons are pinned, because
        each cost its own live run.
        """
        for (x0, y0, x1, y1) in ((420, 112, 526, 177),    # "Good luck!"
                                 (418, 112, 478, 175)):   # "Bye!"
            w, h = x1 - x0, y1 - y0
            with self.subTest(size=(w, h)):
                self.assertLess(ui.BALLOON_MIN_AREA_FRAC,
                                w * h / (800.0 * 600.0))
                self.assertLess(ui.BALLOON_MIN_W_FRAC, w / 800.0)
                self.assertLess(ui.BALLOON_MIN_H_FRAC, h / 600.0)
                self.assertLess(ui.BALLOON_MIN_ASPECT, w / float(h))

    def test_the_subtitle_box_is_not_a_balloon(self) -> None:
        """The same capture carries a second arrow, and it must be ignored.

        Toontown repeats the NPC's line in a subtitle box low-centre, and that
        box has its own little page arrow -- a second, wrong thing to click on
        a frame where the balloon is the right one.  What keeps it out is that
        it is GREY, not paper white: medians sat 49 / val 168 against a
        BALLOON_VAL_MIN of 215, so none of it passes the white mask and it is
        never a candidate.  Size does NOT keep it out -- at 110 px wide it is
        a width fraction of 0.138, over both the old 0.18 floor's replacement
        and the new one -- which is exactly why this is worth pinning.
        """
        for name in ("dialogue_bubble_three_lines.png",
                     "dialogue_bubble_short_line.png"):
            with self.subTest(name):
                frame = _load(INDOOR / name)
                state = ui.detect_dialogue(frame)
                # Only ONE balloon is reported, and it is the one over the
                # NPC's head -- the subtitle box lives below y 480.
                self.assertLess(state.box[3], 200, state.describe())
                self.assertLess(state.click_point[1], 200)
                hsv = cv.cvtColor(frame[490:560, 470:600], cv.COLOR_BGR2HSV)
                paper = ((hsv[:, :, 1] < ui.BALLOON_SAT_MAX)
                         & (hsv[:, :, 2] > ui.BALLOON_VAL_MIN))
                self.assertEqual(int(paper.sum()), 0)

    def test_a_balloon_beside_a_task_panel_has_no_button(self) -> None:
        """The NPC talks while its panel is up, and that balloon is inert.

        Both task captures show one ("Choose a ToonTask.", "Got a ToonTask to
        turn in?").  Clicking it does nothing -- the panel is the thing to act
        on -- so the button is what must separate them, not mere presence.
        """
        for name in ("task_selection_screen.png", "return_task_screen.png"):
            with self.subTest(name):
                state = ui.detect_dialogue(_load(INDOOR / name))
                self.assertFalse(state.has_button, state.describe())

    def test_a_just_for_fun_card_is_still_handed_in(self) -> None:
        """The marker means "do not ACCEPT this", never "do not HAND IT BACK".

        Live 2026-08-05, Toon HQ: "COMPLETE / Return to: 4 Pencil Pushers /
        HQ Officer, Reward: 40 jellybeans" -- a finished, pale-green card that
        also carries the blue "Just for fun!" scrawl, on a correctly identified
        RETURN panel. Every trip refused the only card there was, walked out,
        and came back to an unchanged task list until `--auto` parked the run.
        """
        frame = _load(INDOOR / "task_panel_return_just_for_fun.png")
        panel = ui.detect_task_panel(frame)
        self.assertEqual(panel.kind, ui.TASK_RETURN, panel.describe())
        self.assertEqual(len(panel.offers), 1, panel.describe())
        self.assertTrue(panel.offers[0].just_for_fun, panel.describe())
        self.assertEqual([o.index for o in panel.selectable], [0],
                         "a hand-in was refused for being just-for-fun")

    def test_a_just_for_fun_card_is_still_refused_when_OFFERED(self) -> None:
        """...and the CHOICE side of that asymmetry must not move."""
        frame = _load(INDOOR / "task_selection_screen.png")
        panel = ui.detect_task_panel(frame)
        self.assertEqual(panel.kind, ui.TASK_CHOICE, panel.describe())
        marked = [o for o in panel.offers if o.just_for_fun]
        self.assertTrue(marked, "the choice capture has no marked card")
        for offer in marked:
            self.assertNotIn(offer, panel.selectable, panel.describe())

    def test_the_task_panel_outranks_the_balloon_beside_it(self) -> None:
        reading = ui.identify(_load(INDOOR / "return_task_screen.png"))
        self.assertEqual(reading.kind, ui.UI_TASK_PANEL)

    def test_the_coordinate_panel_is_not_a_speech_balloon(self) -> None:
        """The F1 thought bubble is the one real impostor.

        White, black-outlined, dark-texted, and it MOVES -- it is anchored over
        the toon's head, so no fixed exclusion zone can reject it.  These three
        captures have it in three different places.  Scored 0.715 / 0.846 /
        0.895 against 0.000 for every speech balloon.
        """
        thought = [
            (INDOOR / "dialogue_bubble_with_coord_bubble.png", (0, 0, 167, 239)),
            (REF / "return_to_pg" /
             "ttr-screenshot-Thu-Jul-16-23-27-35-2026-136370.png",
             (412, 56, 634, 254)),
            (REF / "combat" / "ttr_waiting_for_other_toons.png",
             (408, 430, 540, 557)),
        ]
        for path, box in thought:
            frame = cv.imread(str(path))
            if frame is None:
                continue
            with self.subTest(path.name):
                score = ui.coordinate_panel_score(frame, box)
                self.assertGreaterEqual(score, ui.COORD_PANEL_MIN_CONFIDENCE)

    def test_a_speech_balloon_scores_nothing_as_a_coordinate_panel(self) -> None:
        for name, box in (("dialogue_bubble_example.png", (427, 112, 639, 178)),
                          ("dialogue_bubble_with_coord_bubble.png",
                           (428, 57, 655, 177))):
            with self.subTest(name):
                score = ui.coordinate_panel_score(_load(INDOOR / name), box)
                self.assertLess(score, ui.COORD_PANEL_MIN_CONFIDENCE)

    def test_the_frame_with_a_visible_coordinate_panel_still_finds_the_balloon(
            self) -> None:
        """The capture that motivated the whole module.

        The coordinate panel is FULLY READABLE beside the balloon here, which
        is why `indoor_visit`'s old "the panel went away" signal could never
        see a dialogue at all.
        """
        state = ui.detect_dialogue(
            _load(INDOOR / "dialogue_bubble_with_coord_bubble.png"))
        self.assertTrue(state.present)
        self.assertLess(state.coord_confidence,
                        ui.COORD_PANEL_MIN_CONFIDENCE)

    def test_nothing_is_read_out_of_an_empty_frame(self) -> None:
        self.assertFalse(ui.detect_dialogue(None).present)
        blank = np.zeros((600, 800, 3), dtype=np.uint8)
        self.assertFalse(ui.detect_dialogue(blank).present)
        white = np.full((600, 800, 3), 255, dtype=np.uint8)
        self.assertFalse(ui.detect_dialogue(white).present)


# ---------------------------------------------------------------------------
# The two page-button hue bands, on their own
# ---------------------------------------------------------------------------

class ButtonHueBandTests(unittest.TestCase):
    """No frame needed: the hue is the whole difference between the two.

    Every number below is a measured median from a real glyph, quoted with
    where it came from, because the band edges are the entire fix and a silent
    re-narrowing of either one reproduces the live failure exactly.
    """

    def test_both_phases_of_the_forward_arrow_read_as_FORWARD(self) -> None:
        # 103 = bright phase (all four reference balloons); 94 = dim phase,
        # 221 of 1069 glyphs measured across recordings/20260729-111100 and
        # the one the old 95..125 band dropped.
        for hue in (94, 102, 103):
            with self.subTest(hue=hue):
                self.assertEqual(ui.button_kind_for_hue(hue), ui.BUTTON_FORWARD)

    def test_the_close_cross_reads_as_CLOSE_on_both_sides_of_the_origin(self) -> None:
        """Red wraps: the cross measures 177..179 with a skirt down into 1..5."""
        for hue in (170, 177, 178, 179, 0, 3, 6):
            with self.subTest(hue=hue):
                self.assertEqual(ui.button_kind_for_hue(hue), ui.BUTTON_CLOSE)

    def test_the_rollover_cross_is_the_same_button(self) -> None:
        """Gold is the cross with the pointer on it -- one button, two states.

        Measured hue 23 on every one of the 1534 gold samples in
        ``recordings/20260729-143306``.  It reports CLOSE rather than a third
        kind because nothing downstream should care which image the game
        happened to be drawing when the bot looked (FM-41).
        """
        for hue in (19, 23, 30):
            with self.subTest(hue=hue):
                self.assertEqual(ui.button_kind_for_hue(hue), ui.BUTTON_CLOSE)

    def test_scenery_hues_are_neither(self) -> None:
        """The one blob that ever survived the geometry gates by mistake.

        Over 2806 recorded street and playground frames exactly one small,
        low-right blob inside a "balloon" cleared every size and position gate:
        green scenery (hue 60) caught in a notch of the F1 thought bubble's
        filled outline.  The interior wood the balloons here sit against is
        hue 10..18, which is what keeps the gold rollover band off 18 -- the
        two are only one degree apart, and the band's low edge is the only
        thing between them.
        """
        for hue in (10, 18, 35, 45, 60, 75, 140, 160):
            with self.subTest(hue=hue):
                self.assertIsNone(ui.button_kind_for_hue(hue))


# ---------------------------------------------------------------------------
# Golden: the cancel disc (FM-92)
# ---------------------------------------------------------------------------

@needs_refs
class CancelButtonTests(unittest.TestCase):
    """Three live screens nothing can name, and the one control they share.

    Live 2026-08-09: Daisy Gardens' Party Planner gazebo dialog (four
    occurrences, the worst a 135 s stall), the Pet Shop's "Adopt a Doodle"
    panel (6 991 consecutive ticks, ending in a `lag_hold` give-up) and the
    Clothing Shop's dressing screen.  Each covers the HUD including the
    Shticker book's corner, so `book_reset.corner_serves_book` refuses, the
    reset DEFERs, and nothing ever clears the screen.

    What this asks is deliberately NOT "which screen is this".  It is "is
    there a way out", and the answer is a click point.
    """

    WITH_A_DISC = ("npc_panel_party_gate.png",
                   "npc_panel_pet_shop_doodle.png",
                   "npc_panel_pet_shop_doodle_2.png")

    def test_the_panels_that_carry_a_cancel_disc_are_dismissable(self) -> None:
        for name in self.WITH_A_DISC:
            with self.subTest(name):
                frame = _load(INDOOR / name)
                state = ui.detect_cancel_button(frame)
                self.assertTrue(state.present, state.describe())
                self.assertGreaterEqual(state.score,
                                        ui.CANCEL_MATCH_THRESHOLD)
                reading = ui.identify(frame)
                self.assertEqual(reading.kind, ui.UI_DISMISSABLE)
                self.assertEqual(reading.click_point, state.point)

    def test_the_click_lands_on_the_disc_the_eye_reads(self) -> None:
        """Hand-read off the captures: the doodle panel's close button sits at
        (308, 337) and the party dialog's "No" at (433, 372), 800x600."""
        for name, want in (("npc_panel_pet_shop_doodle.png", (308, 337)),
                           ("npc_panel_pet_shop_doodle_2.png", (308, 337)),
                           ("npc_panel_party_gate.png", (433, 372))):
            with self.subTest(name):
                point = ui.detect_cancel_button(_load(INDOOR / name)).point
                self.assertIsNotNone(point)
                self.assertLess(abs(point[0] - want[0]), 4, point)
                self.assertLess(abs(point[1] - want[1]), 4, point)

    def test_the_clothing_shop_dressing_screen_has_no_way_out_on_it(self) -> None:
        """The KNOWN GAP, pinned so it cannot be mistaken for a regression.

        ``npc_panel_clothing_shop.png`` is the third live screen and it draws
        no cancel disc anywhere the capture can see -- an opaque grey slab over
        the right quarter of the frame, the book corner inside it, and no
        control on it at all.  So this one is not closed by anything here and
        wants a live run (or a capture of the dressing GUI's own buttons)
        before it can be.  Asserted so that a future widening of the bands has
        to come back and change this line on purpose.
        """
        frame = _load(INDOOR / "npc_panel_clothing_shop.png")
        self.assertFalse(ui.detect_cancel_button(frame).present)
        self.assertEqual(ui.identify(frame).kind, ui.UI_NONE)

    def test_the_toons_own_laff_meter_is_not_a_cancel_disc(self) -> None:
        """The impostor that decided CANCEL_MAX_W_FRAC.

        The laff meter is a red circle with white in the middle of it, it is on
        EVERY frame in the game, and it passes every shape gate here --
        roundness 1.01-1.04, red share 0.76, pale fraction 0.17-0.19, against
        the doodle disc's 1.01 / 0.76 / 0.27.  Only the size separates them, so
        the meter must be absent from the candidate list of the very frames the
        real discs are found on.
        """
        for name in self.WITH_A_DISC:
            with self.subTest(name):
                frame = _load(INDOOR / name)
                h, w = frame.shape[:2]
                for x, y, bw, bh, _pale in ui._cancel_candidates(frame):
                    self.assertFalse(
                        x < 0.15 * w and y > 0.85 * h,
                        f"the laff meter got through at ({x},{y},{bw},{bh})")

    def test_the_letter_O_is_not_a_cancel_disc(self) -> None:
        """The impostor that set CANCEL_TEMPLATE_MASK_FRAC and the threshold.

        The game's red slab display font draws an **O** as a red ring with a
        pale hole in it, and it clears every shape gate this detector has.
        ``cancel_impostor_red_letters.png`` is the Daisy Gardens gazebo's own
        "COME ON IN!" sign -- the very scene FM-92 happens in, so this is not a
        hypothetical -- and the second is the same font elsewhere.  The dark
        RIM is what separates them, which is why the template mask is the whole
        inscribed circle rather than the disc alone: over the 43 716-frame
        sweep the O's top out at 0.8461 and the worst real disc scores 0.8802.
        """
        for name in ("cancel_impostor_red_letters.png",
                     "cancel_impostor_red_letters_2.png"):
            with self.subTest(name):
                frame = _load(INDOOR / name)
                self.assertFalse(ui.detect_cancel_button(frame).present)
                # ...and the SHAPE gates let them through, which is the point:
                # the template is doing this work, not the colour geometry.
                self.assertTrue(ui._cancel_candidates(frame))

    def test_no_other_reference_capture_carries_one(self) -> None:
        """The negative goldens: every UI the module CAN name, plus the book
        pages, the Settings panel and the coordinate captures.  A disc found
        here would be a click into a screen that has its own reader."""
        quiet = [INDOOR / n for n in (
            "gag_selection_ui.png", "task_selection_screen.png",
            "return_task_screen.png", "dialogue_bubble_example.png",
            "dialogue_bubble_close_button.png",
            "dialogue_bubble_close_hover.png",
            "dialogue_bubble_with_coord_bubble.png",
            "dialogue_bubble_three_lines.png", "dialogue_bubble_one_word.png",
        )]
        quiet += sorted((REF / "return_to_pg").glob("*.png"))
        quiet += sorted((REF / "interior").glob("*.png"))
        quiet += sorted((REF / "coords").glob("*.png"))
        quiet += [REF / "settings_page.png", REF / "gag_page_schticker_book.png"]
        seen = 0
        for path in quiet:
            frame = cv.imread(str(path))
            if frame is None:
                continue
            seen += 1
            with self.subTest(path.name):
                self.assertFalse(ui.detect_cancel_button(frame).present, path)
        self.assertGreater(seen, 10, "the negative set did not load")

    def test_bad_frames_answer_absent_rather_than_raising(self) -> None:
        self.assertFalse(ui.detect_cancel_button(None).present)
        self.assertFalse(ui.detect_cancel_button(
            np.zeros((0, 0, 3), np.uint8)).present)
        self.assertFalse(ui.detect_cancel_button(
            np.zeros((600, 800, 3), np.uint8)).present)

    def test_want_cancel_false_turns_the_whole_thing_off(self) -> None:
        frame = _load(INDOOR / "npc_panel_pet_shop_doodle.png")
        self.assertEqual(ui.identify(frame, want_cancel=False).kind,
                         ui.UI_NONE)


# ---------------------------------------------------------------------------
# Golden: the gag shop
# ---------------------------------------------------------------------------

@needs_refs
class GagShopReadingTests(unittest.TestCase):
    """The reference capture shows THROW 1-3 and SQUIRT 1-3, 40 jellybeans."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.frame = _load(INDOOR / "gag_selection_ui.png")
        cls.state = ui.read_gag_shop(cls.frame)

    def test_the_shop_is_present(self) -> None:
        self.assertTrue(self.state.present)

    def test_exactly_the_six_stocked_cells_are_unlocked(self) -> None:
        got = {(c.track, c.level) for c in self.state.unlocked()}
        self.assertEqual(got, {("THROW", 1), ("THROW", 2), ("THROW", 3),
                               ("SQUIRT", 1), ("SQUIRT", 2), ("SQUIRT", 3)})

    def test_the_blue_sound_bar_does_not_read_as_unlocked(self) -> None:
        """SOUND's own track bar is blue, which a naive tile test believes.

        Measured before the fix: all seven locked SOUND cells returned a 1.00
        blue fraction.  This is the regression that guards it.
        """
        for level in range(1, ui.GAG_LEVELS + 1):
            with self.subTest(level=level):
                self.assertFalse(self.state.cell("SOUND", level).unlocked)

    def test_every_grid_cell_is_reported(self) -> None:
        self.assertEqual(len(self.state.cells),
                         len(ui.GAG_TRACKS) * ui.GAG_LEVELS)

    def test_cell_click_points_land_inside_their_cells(self) -> None:
        for cell in self.state.cells.values():
            x0, y0, x1, y1 = cell.box
            with self.subTest(cell.key):
                self.assertTrue(x0 <= cell.centre[0] <= x1)
                self.assertTrue(y0 <= cell.centre[1] <= y1)

    def test_the_jellybean_balance_reads_forty(self) -> None:
        self.assertEqual(self.state.jellybeans, 40)

    def test_an_empty_cart_reads_as_zero_or_abstains(self) -> None:
        """Nothing is in the cart, so no badge may claim otherwise.

        Abstention (None) is allowed and expected -- the glyph is ~6 px -- but
        a confident WRONG count is what would make `buy` misbehave.
        """
        for cell in self.state.unlocked():
            with self.subTest(cell.key):
                self.assertIn(cell.cart, (0, None))

    def test_controls_have_click_points(self) -> None:
        self.assertIsNotNone(self.state.confirm_point)
        self.assertIsNotNone(self.state.discard_point)


# ---------------------------------------------------------------------------
# Golden: the task panel
# ---------------------------------------------------------------------------

@needs_refs
class TaskPanelReadingTests(unittest.TestCase):

    def test_three_offers_are_found(self) -> None:
        panel = ui.detect_task_panel(_load(INDOOR / "task_selection_screen.png"))
        self.assertTrue(panel.present)
        self.assertEqual(len(panel.offers), 3)
        self.assertIsNotNone(panel.cancel_point)

    def test_offers_come_back_top_to_bottom(self) -> None:
        panel = ui.detect_task_panel(_load(INDOOR / "task_selection_screen.png"))
        ys = [o.choose_point[1] for o in panel.offers]
        self.assertEqual(ys, sorted(ys))

    def test_only_the_marked_card_is_just_for_fun(self) -> None:
        panel = ui.detect_task_panel(_load(INDOOR / "task_selection_screen.png"))
        self.assertEqual([o.just_for_fun for o in panel.offers],
                         [True, False, False])

    def test_the_just_for_fun_card_is_not_selectable(self) -> None:
        panel = ui.detect_task_panel(_load(INDOOR / "task_selection_screen.png"))
        self.assertEqual([o.index for o in panel.selectable], [1, 2])

    def test_the_marker_separates_by_a_wide_margin(self) -> None:
        """63 blue pixels against 0 -- the threshold is not on a knife edge."""
        panel = ui.detect_task_panel(_load(INDOOR / "task_selection_screen.png"))
        marked = [o for o in panel.offers if o.just_for_fun][0]
        others = [o for o in panel.offers if not o.just_for_fun]
        self.assertGreater(marked.blue_pixels, 3 * ui.JFF_MIN_PIXELS)
        for offer in others:
            self.assertEqual(offer.blue_pixels, 0)

    def test_card_boxes_stay_inside_the_frame(self) -> None:
        frame = _load(INDOOR / "task_selection_screen.png")
        h, w = frame.shape[:2]
        for offer in ui.detect_task_panel(frame).offers:
            x0, y0, x1, y1 = offer.card_box
            with self.subTest(offer.index):
                self.assertTrue(0 <= x0 < x1 <= w)
                self.assertTrue(0 <= y0 < y1 <= h)

    def test_card_boxes_contain_their_choose_buttons(self) -> None:
        frame = _load(INDOOR / "task_selection_screen.png")
        for offer in ui.detect_task_panel(frame).offers:
            x0, y0, x1, y1 = offer.card_box
            cx, cy = offer.choose_point
            with self.subTest(offer.index):
                self.assertTrue(x0 <= cx <= x1 and y0 <= cy <= y1)

    def test_the_return_card_is_a_green_complete_poster(self) -> None:
        panel = ui.detect_task_panel(_load(INDOOR / "return_task_screen.png"))
        self.assertEqual(len(panel.offers), 1)
        self.assertTrue(panel.offers[0].complete_card)
        self.assertFalse(panel.offers[0].just_for_fun)


# ---------------------------------------------------------------------------
# Degenerate input
# ---------------------------------------------------------------------------

class BadInputTests(unittest.TestCase):
    """Nothing here may raise on a frame the capture layer hiccuped on."""

    def test_none_frame(self) -> None:
        self.assertEqual(ui.identify(None).kind, ui.UI_NONE)
        self.assertEqual(ui.detect_gag_shop(None), 0.0)
        self.assertFalse(ui.detect_task_panel(None).present)
        self.assertFalse(ui.read_gag_shop(None).present)

    @unittest.skipUnless(_HAVE_CV, "cv2 unavailable")
    def test_empty_and_flat_frames(self) -> None:
        for frame in (np.zeros((0, 0, 3), np.uint8),
                      np.zeros((600, 800, 3), np.uint8),
                      np.full((600, 800, 3), 255, np.uint8)):
            with self.subTest(shape=frame.shape):
                self.assertEqual(ui.identify(frame).kind, ui.UI_NONE)


# ---------------------------------------------------------------------------
# Golden: the grey-out
# ---------------------------------------------------------------------------

# Read off the two captures by eye. A MAXED cell is the same tile and icon
# rendered dark; a LOCKED one has no tile at all; an open one is bright blue.
# The whole restock policy rests on `read_gag_shop` telling maxed from open,
# because that is the only answer anywhere to "how many more of these fit".
GREY_OUT_GOLDENS = {
    "gag_shop_filled_example.png": {
        ("THROW", 3): True, ("THROW", 4): False,     # 5 carried; 5 and MAXED
        ("SQUIRT", 3): True, ("SQUIRT", 4): False,
        ("THROW", 5): False,                          # never unlocked
    },
    "gag_shop_filled_example2.png": {
        ("THROW", 3): True, ("THROW", 4): False,      # level 4 MAXED at 5
        ("SQUIRT", 2): True, ("SQUIRT", 4): True,     # 12 carried, and 2 of 5
        ("SOUND", 1): False,                          # MAXED at 5
    },
}


@needs_refs
class GreyOutTests(unittest.TestCase):
    """A maxed cell must read as unavailable, or the fill never stops.

    The user reported the behaviour ("the level 4 gags cannot be picked up any
    further ... when the gag pouch as a whole is full, all gags become greyed
    out like that") and supplied these two captures for it.
    """

    def test_maxed_cells_read_as_unavailable(self) -> None:
        for name, cells in GREY_OUT_GOLDENS.items():
            state = ui.read_gag_shop(_load(REF / name))
            self.assertTrue(state.present, name)
            for key, open_ in cells.items():
                with self.subTest(f"{name} {key}"):
                    self.assertEqual(state.cell(*key).unlocked, open_)

    def test_the_signal_is_nowhere_near_the_threshold(self) -> None:
        """0.000 against 0.645, with the floor at 0.30.

        Worth pinning: the maxed tile is a DARKENED version of the same blue
        tile, so "it happens to fail the hue test" would be a fragile thing to
        build a policy on if the margin were thin. It is not thin.
        """
        import numpy as np

        frame = _load(REF / "gag_shop_filled_example.png")
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        state = ui.read_gag_shop(frame)

        def tile_fraction(key):
            x0, y0, x1, y1 = state.cell(*key).box
            sub = hsv[y0:y1, x0:x1]
            return float((((sub[:, :, 0] >= ui.TILE_HUE[0])
                           & (sub[:, :, 0] <= ui.TILE_HUE[1])
                           & (sub[:, :, 1] > ui.TILE_MIN_SAT))).mean())

        self.assertGreater(tile_fraction(("THROW", 3)), 0.60)
        self.assertLess(tile_fraction(("THROW", 4)), 0.01)


# ---------------------------------------------------------------------------
# The click layer, against a scripted fake screen
# ---------------------------------------------------------------------------

class FakeShop:
    """A gag shop that responds to clicks, so retry logic can be tested.

    Only the parts `buy` touches are modelled: a cart per cell, a per-cell
    cap, and whether each badge is legible.  ``illegible`` is the interesting
    knob -- it is what turns a cell into the "the badge abstains" case that
    must NOT trigger a re-click.
    """

    def __init__(self, *, unlocked=(("THROW", 3), ("SQUIRT", 3)),
                 caps=None, illegible=(), jellybeans=40, pouch=None) -> None:
        self.unlocked = set(unlocked)
        self.caps = dict(caps or {})
        # A full POUCH greys every cell at once, where a carry cap greys only
        # its own; the user reported both, and `buy` must not need to tell them
        # apart -- either way the answer is "no more of these fit".
        self.pouch = pouch
        self.illegible = set(illegible)
        self.jellybeans = jellybeans
        self.cart = {key: 0 for key in self.unlocked}
        self.clicks = []
        self.confirmed = 0
        self.discarded = 0
        self.present = True

    @property
    def full(self) -> bool:
        """Is the pouch full?  Then every cell is greyed, not just one."""
        return (self.pouch is not None
                and sum(self.cart.values()) >= self.pouch)

    # -- the geometry the actions layer asks for ---------------------------

    def _cell(self, track, level):
        key = (track, level)
        # THE GREY-OUT: a cell at its cap is drawn the same way a cell the toon
        # has not unlocked is, because both mean "you may not add one of these".
        cap = self.caps.get(key)
        unlocked = key in self.unlocked and not (
            cap is not None and self.cart.get(key, 0) >= cap) and not self.full
        cart = self.cart.get(key)
        if key in self.illegible:
            cart = None
        return ui.GagCell(
            track=track, level=level, unlocked=unlocked,
            centre=(300 + 47 * (level - 1), 180 + 35 * ui.GAG_TRACKS.index(track)),
            box=(0, 0, 1, 1),
            cart=cart if unlocked else None,
            cart_confidence=0.0 if cart is None else 0.9,
        )

    def state(self, read_counts=True):
        if not self.present:
            return ui.GagShopState(present=False, score=0.0)
        cells = {(t, l): self._cell(t, l)
                 for t in ui.GAG_TRACKS for l in range(1, ui.GAG_LEVELS + 1)}
        return ui.GagShopState(
            present=True, score=1.0, cells=cells,
            jellybeans=self.jellybeans if read_counts else None,
            confirm_point=(687, 380), discard_point=(112, 382))

    # -- the click sink ----------------------------------------------------

    def click(self, sx, sy):
        self.clicks.append((sx, sy))
        if (sx, sy) == (687, 380):
            self.confirmed += 1
            return
        if (sx, sy) == (112, 382):
            self.discarded += 1
            self.cart = {k: 0 for k in self.cart}
            return
        for key in self.unlocked:
            cell = self._cell(*key)
            if cell.centre == (sx, sy):
                cap = self.caps.get(key)
                if cap is None or self.cart[key] < cap:
                    self.cart[key] += 1
                return


class FakeVision:
    """The `indoor_ui` surface `IndoorUiActions` uses, backed by a FakeShop."""

    def __init__(self, shop: FakeShop) -> None:
        self.shop = shop

    def read_gag_shop(self, frame, read_counts=True):
        return self.shop.state(read_counts=read_counts)


def _wire(shop, **kwargs):
    """An IndoorUiActions whose screen IS ``shop``."""
    return actions.IndoorUiActions(
        capture_fn=lambda: np.zeros((600, 800, 3), np.uint8),
        click_fn=shop.click,
        vision=FakeVision(shop),
        log=lambda *_: None,
        click_delay=0.0, settle_s=0.0,
        sleep_fn=lambda _s: None,
        **kwargs)


class BuyTests(unittest.TestCase):

    def test_five_gags_is_five_clicks(self) -> None:
        shop = FakeShop()
        self.act = _wire(shop)
        result = self.act.buy({("THROW", 3): 5})
        self.assertTrue(result.ok)
        self.assertEqual(result.clicked[("THROW", 3)], 5)
        self.assertEqual(shop.cart[("THROW", 3)], 5)
        self.assertTrue(result.confirmed)
        self.assertEqual(shop.confirmed, 1)

    def test_two_tracks_are_both_filled(self) -> None:
        shop = FakeShop()
        self.act = _wire(shop)
        self.act.buy({("THROW", 3): 5, ("SQUIRT", 3): 4})
        self.assertEqual(shop.cart[("THROW", 3)], 5)
        self.assertEqual(shop.cart[("SQUIRT", 3)], 4)

    def test_a_locked_cell_is_reported_not_clicked(self) -> None:
        """A cell greyed before the trip and one greyed during it are one list.

        The game draws "you may not add another of these" the same way whether
        the toon never unlocked the gag, is at its carry cap, or has a full
        pouch -- so `buy` answers it in one place, ``full``.
        """
        shop = FakeShop(unlocked=(("THROW", 3),))
        self.act = _wire(shop)
        result = self.act.buy({("THROW", 3): 2, ("SQUIRT", 3): 2})
        self.assertIn(("SQUIRT", 3), result.full)
        self.assertNotIn(("SQUIRT", 3), result.clicked)
        self.assertEqual(shop.cart[("THROW", 3)], 2)

    def test_a_dropped_click_is_topped_up(self) -> None:
        """The badge reads low, so the shortfall is real and is re-clicked."""
        shop = FakeShop(caps={("THROW", 3): 5})
        self.act = _wire(shop)
        # Swallow the third click, so only 4 of 5 land the first time round.
        real_click = shop.click
        state = {"n": 0}

        def lossy(sx, sy):
            state["n"] += 1
            if state["n"] == 3:
                return
            real_click(sx, sy)

        self.act._click_fn = lossy
        result = self.act.buy({("THROW", 3): 5})
        self.assertEqual(shop.cart[("THROW", 3)], 5)
        self.assertGreater(result.clicked[("THROW", 3)], 5)

    def test_an_unreadable_badge_is_never_re_clicked(self) -> None:
        """The whole point: abstention must not look like a shortfall.

        The cart really does hold 5, but the badge cannot be read.  A verifier
        that treated None as 0 would click five more and double-buy.
        """
        shop = FakeShop(illegible={("THROW", 3)})
        self.act = _wire(shop)
        result = self.act.buy({("THROW", 3): 5})
        self.assertEqual(shop.cart[("THROW", 3)], 5)
        self.assertEqual(result.clicked[("THROW", 3)], 5)
        self.assertIsNone(result.verified.get(("THROW", 3)))

    def test_a_cap_stops_the_retry_loop(self) -> None:
        """Clicks that do not move the badge mean the shop is refusing."""
        shop = FakeShop(caps={("THROW", 3): 2})
        self.act = _wire(shop)
        result = self.act.buy({("THROW", 3): 5}, max_rounds=3)
        self.assertEqual(shop.cart[("THROW", 3)], 2)
        # It gave up rather than spending every round on a full cell.
        self.assertLess(result.clicked[("THROW", 3)], 15)

    def test_a_cell_that_greys_out_is_finished(self) -> None:
        """The grey-out is the game's own "no more of these fit".

        Nothing else on the screen answers that question -- the carry limit is
        not printed and the pouch's free room is not printed -- so an order that
        asks for more than fits must stop here and nowhere else.
        """
        shop = FakeShop(caps={("THROW", 3): 3})
        self.act = _wire(shop)
        result = self.act.buy({("THROW", 3): 10})
        self.assertEqual(shop.cart[("THROW", 3)], 3)
        self.assertEqual(result.clicked[("THROW", 3)], 3)
        self.assertIn(("THROW", 3), result.full)
        self.assertIn("maxed: T3", result.describe())

    def test_the_tracks_fill_evenly_and_throw_clicks_first(self) -> None:
        """One click per cell per pass, in the order's own order.

        `restock_order` interleaves the tracks; this is what turns that into
        alternating clicks rather than one track's whole column before the
        other's -- so a pouch that fills mid-order leaves the two tracks level
        instead of leaving SQUIRT empty.
        """
        shop = FakeShop()
        self.act = _wire(shop)
        self.act.buy({("THROW", 3): 3, ("SQUIRT", 3): 3})
        throw = shop._cell("THROW", 3).centre
        squirt = shop._cell("SQUIRT", 3).centre
        gags = [c for c in shop.clicks if c in (throw, squirt)]
        self.assertEqual(gags, [throw, squirt] * 3)

    def test_a_pouch_that_fills_mid_order_leaves_the_tracks_level(self) -> None:
        """Five clicks' worth of room, ten asked for, two tracks."""
        shop = FakeShop(caps={("THROW", 3): 3, ("SQUIRT", 3): 2})
        self.act = _wire(shop)
        self.act.buy({("THROW", 3): 10, ("SQUIRT", 3): 10})
        self.assertEqual(shop.cart[("THROW", 3)], 3)
        self.assertEqual(shop.cart[("SQUIRT", 3)], 2)

    def test_a_rank_is_finished_before_the_next_one_starts(self) -> None:
        """The policy: max out the best gag of each track, THEN the next.

        Both level-4 cells cap at 2, so the order's remaining ask has to roll
        down to level 3 rather than being lost -- and not one level-3 click may
        go out before level 4 has greyed.
        """
        shop = FakeShop(
            unlocked=(("THROW", 4), ("SQUIRT", 4), ("THROW", 3), ("SQUIRT", 3)),
            caps={("THROW", 4): 2, ("SQUIRT", 4): 2})
        self.act = _wire(shop)
        order = {("THROW", 4): 8, ("SQUIRT", 4): 8,
                 ("THROW", 3): 8, ("SQUIRT", 3): 8}
        result = self.act.buy(order)
        self.assertEqual(shop.cart[("THROW", 4)], 2)
        self.assertEqual(shop.cart[("SQUIRT", 4)], 2)
        self.assertEqual(shop.cart[("THROW", 3)], 8)
        self.assertEqual(shop.cart[("SQUIRT", 3)], 8)
        centres = {shop._cell(*k).centre: k for k in order}
        clicked = [centres[c] for c in shop.clicks if c in centres]
        top = [i for i, k in enumerate(clicked) if k[1] == 4]
        rest = [i for i, k in enumerate(clicked) if k[1] == 3]
        self.assertLess(max(top), min(rest))
        # Level 4 is where the alternation shows: T, S, T, S.
        self.assertEqual([k[0] for k in clicked[:4]],
                         ["THROW", "SQUIRT", "THROW", "SQUIRT"])
        self.assertEqual(sorted(result.full),
                         [("SQUIRT", 4), ("THROW", 4)])

    def test_a_rank_is_LEVELLED_before_it_is_raised(self) -> None:
        """5 and 1 must become 6 and 5, never 10 and 6.

        The user's own numbers (2026-08-07). Clicking every cell of a rank the
        same number of times preserves whatever gap the toon walked in with,
        which is the opposite of "distribute the remaining pouch".
        """
        shop = FakeShop()
        shop.cart[("THROW", 3)] = 5          # the badge is what the toon HAS
        shop.cart[("SQUIRT", 3)] = 1
        self.act = _wire(shop)
        # What `restock_order` would build: both cells asked up to 11.
        self.act.buy({("THROW", 3): 6, ("SQUIRT", 3): 10}, max_rounds=4)
        # The first pass is pure catch-up -- four clicks into SQUIRT, none into
        # THROW -- so after it the rank is level and rises together.
        throw = shop._cell("THROW", 3).centre
        squirt = shop._cell("SQUIRT", 3).centre
        self.assertEqual([c for c in shop.clicks if c in (throw, squirt)][:4],
                         [squirt] * 4)
        self.assertEqual(shop.cart[("THROW", 3)] - shop.cart[("SQUIRT", 3)], 0)

    def test_a_levelled_rank_still_alternates_throw_first(self) -> None:
        shop = FakeShop()
        self.act = _wire(shop)
        self.act.buy({("THROW", 3): 3, ("SQUIRT", 3): 3})
        throw = shop._cell("THROW", 3).centre
        squirt = shop._cell("SQUIRT", 3).centre
        self.assertEqual([c for c in shop.clicks if c in (throw, squirt)],
                         [throw, squirt] * 3)

    def test_a_pouch_that_fills_greys_the_ranks_below_it(self) -> None:
        """When the pouch fills, everything greys -- the run ends itself.

        No arithmetic anywhere: the lower ranks are simply never clicked,
        because the screen says they cannot be.
        """
        shop = FakeShop(
            unlocked=(("THROW", 4), ("SQUIRT", 4), ("THROW", 3), ("SQUIRT", 3)),
            caps={("THROW", 4): 2, ("SQUIRT", 4): 2}, pouch=4)
        self.act = _wire(shop)
        self.act.buy({("THROW", 4): 8, ("SQUIRT", 4): 8,
                      ("THROW", 3): 8, ("SQUIRT", 3): 8})
        self.assertEqual(shop.cart[("THROW", 4)], 2)
        self.assertEqual(shop.cart[("SQUIRT", 4)], 2)
        self.assertEqual(shop.cart[("THROW", 3)], 0)
        self.assertEqual(shop.cart[("SQUIRT", 3)], 0)

    def test_buy_refuses_when_the_shop_is_not_up(self) -> None:
        shop = FakeShop()
        shop.present = False
        self.act = _wire(shop)
        result = self.act.buy({("THROW", 3): 5})
        self.assertFalse(result.ok)
        self.assertEqual(shop.clicks, [])

    def test_confirm_can_be_withheld(self) -> None:
        shop = FakeShop()
        self.act = _wire(shop)
        result = self.act.buy({("THROW", 3): 1}, confirm=False)
        self.assertFalse(result.confirmed)
        self.assertEqual(shop.confirmed, 0)

    def test_dry_run_issues_no_clicks(self) -> None:
        shop = FakeShop()
        self.act = _wire(shop, dry_run=True)
        result = self.act.buy({("THROW", 3): 5})
        self.assertTrue(result.ok)
        self.assertEqual(shop.clicks, [])
        self.assertEqual(shop.cart[("THROW", 3)], 0)


class RestockOrderTests(unittest.TestCase):

    def test_without_a_stock_everything_is_ordered_in_full(self) -> None:
        self.assertEqual(restock := actions.restock_order(target=5),
                         {("THROW", 3): 5, ("SQUIRT", 3): 5})
        self.assertEqual(sum(restock.values()), 10)

    def test_a_stock_is_topped_up_not_refilled(self) -> None:
        """What the toon already carries is subtracted from the ask."""
        from ttbot.tasks.gag_stock import stock_from_pairs
        stock = stock_from_pairs(throw={3: 4}, squirt={3: 0}, pouch=20)
        self.assertEqual(actions.restock_order(stock),
                         {("THROW", 3): 16, ("SQUIRT", 3): 20})

    def test_the_ask_is_generous_because_the_screen_refuses(self) -> None:
        """Nothing here knows the carry limits, so it asks for too many.

        The order is not a prediction of what will fit -- it is a sequence, and
        `buy` stops each cell on the game's own grey-out.
        """
        from ttbot.tasks.gag_stock import stock_from_pairs
        stock = stock_from_pairs(throw={3: 10}, squirt={3: 10}, pouch=40)
        self.assertEqual(actions.restock_order(stock),
                         {("THROW", 3): 30, ("SQUIRT", 3): 30})


# ---------------------------------------------------------------------------
# The click layer: task panels
# ---------------------------------------------------------------------------

def _offer(index, *, just_for_fun=False, kind=None, green=0.0):
    task = None
    if kind is not None:
        task = type("T", (), {"kind": kind, "cog": None, "item": None,
                              "npc": None, "summary": None, "count": None})()
    return ui.TaskOffer(
        index=index, choose_point=(231, 34 + 157 * index),
        card_box=(33, 22 + 157 * index, 264, 188 + 157 * index),
        just_for_fun=just_for_fun, blue_pixels=63 if just_for_fun else 0,
        green_frac=green, task=task)


def _panel(*offers, kind=ui.TASK_CHOICE):
    return ui.TaskPanelState(present=True, kind=kind, panel_box=(7, 10, 296, 580),
                             offers=list(offers), cancel_point=(195, 538))


class ChooseTaskTests(unittest.TestCase):

    def setUp(self) -> None:
        self.clicks = []
        self.act = actions.IndoorUiActions(
            capture_fn=lambda: np.zeros((600, 800, 3), np.uint8),
            click_fn=lambda x, y: self.clicks.append((x, y)),
            log=lambda *_: None, click_delay=0.0, settle_s=0.0,
            sleep_fn=lambda _s: None)

    def test_choosing_clicks_that_cards_button(self) -> None:
        panel = _panel(_offer(0), _offer(1))
        result = self.act.choose_task(panel, 1)
        self.assertTrue(result.ok)
        self.assertEqual(self.clicks, [(231, 191)])
        self.assertTrue(result.dialogue_pending)

    def test_a_just_for_fun_card_is_refused(self) -> None:
        panel = _panel(_offer(0, just_for_fun=True))
        result = self.act.choose_task(panel, 0)
        self.assertFalse(result.ok)
        self.assertEqual(self.clicks, [])
        self.assertIn("fun", result.reason)

    def test_pick_skips_the_just_for_fun_card(self) -> None:
        panel = _panel(_offer(0, just_for_fun=True), _offer(1), _offer(2))
        result = self.act.pick_task(panel=panel)
        self.assertTrue(result.ok)
        self.assertEqual(result.index, 1)
        self.assertEqual(self.clicks, [(231, 191)])

    def test_a_loose_predicate_still_cannot_reach_a_fun_card(self) -> None:
        """Filtering happens before the predicate, not inside it."""
        panel = _panel(_offer(0, just_for_fun=True, kind="VISIT"),
                       _offer(1, kind="DEFEAT_COG"))
        result = self.act.pick_task(lambda o: True, panel=panel)
        self.assertEqual(result.index, 1)

    def test_a_predicate_can_hold_out_for_a_kind(self) -> None:
        panel = _panel(_offer(0, kind="VISIT"), _offer(1, kind="DEFEAT_COG"))
        result = self.act.pick_task(
            lambda o: o.task.kind == "DEFEAT_COG", panel=panel)
        self.assertEqual(result.index, 1)

    def test_no_match_chooses_nothing(self) -> None:
        panel = _panel(_offer(0, kind="VISIT"))
        result = self.act.pick_task(lambda o: o.task.kind == "DEFEAT_COG",
                                    panel=panel)
        self.assertFalse(result.ok)
        self.assertEqual(self.clicks, [])

    def test_an_all_fun_panel_reports_why(self) -> None:
        panel = _panel(_offer(0, just_for_fun=True), _offer(1, just_for_fun=True))
        result = self.act.pick_task(panel=panel)
        self.assertFalse(result.ok)
        self.assertIn("just-for-fun", result.reason)
        self.assertEqual(self.clicks, [])

    def test_a_return_panel_picks_its_hand_in(self) -> None:
        panel = _panel(_offer(0, kind="COMPLETE", green=0.74),
                       kind=ui.TASK_RETURN)
        result = self.act.pick_task(panel=panel)
        self.assertTrue(result.ok)
        self.assertEqual(self.clicks, [(231, 34)])

    def test_cancel_clicks_cancel(self) -> None:
        panel = _panel(_offer(0))
        self.assertTrue(self.act.cancel_task_panel(panel))
        self.assertEqual(self.clicks, [(195, 538)])

    def test_absent_panel_is_a_no_op(self) -> None:
        panel = ui.TaskPanelState(present=False)
        self.assertFalse(self.act.choose_task(panel, 0).ok)
        self.assertFalse(self.act.cancel_task_panel(panel))
        self.assertEqual(self.clicks, [])


class ClickPointTests(unittest.TestCase):

    def test_frame_points_are_offset_into_screen_points(self) -> None:
        seen = []
        act = actions.IndoorUiActions(
            capture_fn=lambda: None,
            click_fn=lambda x, y: seen.append((x, y)),
            offset=(40, 60), log=lambda *_: None,
            click_delay=0.0, sleep_fn=lambda _s: None)
        act.click_point((100, 200), "test")
        self.assertEqual(seen, [(140, 260)])


class PointerParkingTests(unittest.TestCase):
    """FM-46: the pointer left on a click point hides the next page's button."""

    def _actions(self, moved, clicked=None, cursor=None, **kwargs):
        return actions.IndoorUiActions(
            capture_fn=lambda: None,
            click_fn=(lambda x, y: clicked.append((x, y)))
            if clicked is not None else lambda x, y: None,
            move_fn=lambda x, y: moved.append((x, y)),
            cursor_fn=cursor,
            offset=(10, 20), log=lambda *_: None,
            click_delay=0.0, sleep_fn=lambda _s: None, **kwargs)

    def test_a_dialogue_click_parks_the_pointer_afterwards(self) -> None:
        """The next page draws its button on the same pixels the click used."""
        moved, clicked = [], []
        act = self._actions(moved, clicked)
        self.assertTrue(act.advance_dialogue(point=(619, 152)))
        self.assertEqual(clicked, [(629, 172)])
        park_x = int(800 * actions.PARK_POINT_FRAC[0]) + 10
        park_y = int(600 * actions.PARK_POINT_FRAC[1]) + 20
        self.assertEqual(moved, [(park_x, park_y)],
                         "the pointer must leave the button it clicked")

    def test_no_click_means_no_park(self) -> None:
        moved = []
        act = self._actions(moved)
        self.assertFalse(
            act.advance_dialogue(ui.DialogueState(present=True)))
        self.assertEqual(moved, [])

    def test_dry_run_parks_nothing_but_says_so(self) -> None:
        lines = []
        act = actions.IndoorUiActions(
            capture_fn=lambda: None, dry_run=True,
            move_fn=lambda x, y: self.fail("dry-run must not move the mouse"),
            log=lines.append, click_delay=0.0, sleep_fn=lambda _s: None)
        act.park_pointer("test")
        self.assertTrue(any("park pointer" in ln for ln in lines))

    def test_pointer_in_box_is_answered_in_frame_coordinates(self) -> None:
        act = self._actions([], cursor=lambda: (629, 172))   # frame (619, 152)
        self.assertTrue(act.pointer_in_box((600, 140, 650, 170)))
        self.assertFalse(act.pointer_in_box((0, 0, 100, 100)))

    def test_an_unknowable_pointer_is_never_inside(self) -> None:
        """dry-run with no injected cursor: a guess must not move the mouse."""
        act = actions.IndoorUiActions(
            capture_fn=lambda: None, dry_run=True, log=lambda *_: None,
            click_delay=0.0, sleep_fn=lambda _s: None)
        self.assertFalse(act.pointer_in_box((0, 0, 800, 600)))


# ---------------------------------------------------------------------------
# The live loop's session: throttled reads, and the action relay
# ---------------------------------------------------------------------------

class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _ScriptedVision:
    """Just enough of `indoor_ui` for the session, recording what was asked."""

    def __init__(self, kind="NONE") -> None:
        self.kind = kind
        self.asked = []

    def identify(self, frame, expect=None):
        self.asked.append(expect)
        return ui.UiReading(kind=self.kind)

    def read_gag_shop(self, frame, read_counts=True):
        return ui.GagShopState(present=False, score=0.0)


class NpcUiSessionTests(unittest.TestCase):

    def _session(self, vision=None, **kwargs):
        clock = _Clock()
        shop = FakeShop()
        session = actions.NpcUiSession(
            _wire(shop),
            vision=vision if vision is not None else _ScriptedVision(),
            log=lambda *_: None,
            time_fn=clock,
            **kwargs)
        return session, clock

    def test_a_throttled_tick_returns_none_not_an_empty_screen(self) -> None:
        """The distinction `npc_interaction` is built on.

        None means "I did not look".  Reporting an empty screen instead would
        end conversations at the throttle rate rather than at the NPC's.
        """
        session, clock = self._session(scan_interval_s=0.3)
        frame = np.zeros((600, 800, 3), np.uint8)
        self.assertIsNotNone(session.read(frame))
        clock.now = 0.1
        self.assertIsNone(session.read(frame))
        clock.now = 0.2
        self.assertIsNone(session.read(frame))
        clock.now = 0.5
        self.assertIsNotNone(session.read(frame))
        self.assertEqual(session.scans, 2)

    def test_no_frame_is_never_a_reading(self) -> None:
        session, _ = self._session()
        self.assertIsNone(session.read(None))
        self.assertEqual(session.scans, 0)

    # -- FM-46: a button-less balloon under the bot's own pointer ----------

    def _balloon_session(self, *, has_button, cursor, moved):
        """A session whose screen is one bare balloon, pointer injectable."""

        class _BalloonVision:
            def identify(self, frame, expect=None):
                d = ui.DialogueState(
                    present=True, box=(430, 15, 650, 180),
                    has_button=has_button,
                    button_point=(620, 150) if has_button else None,
                    button_kind=ui.BUTTON_FORWARD if has_button else None)
                kind = ui.UI_DIALOGUE if has_button else ui.UI_NONE
                return ui.UiReading(kind=kind, dialogue=d)

        session = actions.NpcUiSession(
            actions.IndoorUiActions(
                capture_fn=lambda: None,
                move_fn=lambda x, y: moved.append((x, y)),
                cursor_fn=cursor,
                log=lambda *_: None,
                click_delay=0.0, sleep_fn=lambda _s: None),
            vision=_BalloonVision(),
            log=lambda *_: None)
        return session

    def test_a_buttonless_balloon_under_the_pointer_parks_it(self) -> None:
        """The pointer is the only thing that can hide a button from us."""
        moved = []
        session = self._balloon_session(
            has_button=False, cursor=lambda: (620, 150), moved=moved)
        session.read(np.zeros((600, 800, 3), np.uint8))
        self.assertEqual(len(moved), 1, "the pointer should have been parked")

    def test_a_buttonless_balloon_with_the_pointer_elsewhere_is_left_alone(
            self) -> None:
        """Pointer off the balloon: the button really is absent -- an NPC
        talking at a panel -- and moving the mouse would fix nothing."""
        moved = []
        session = self._balloon_session(
            has_button=False, cursor=lambda: (30, 560), moved=moved)
        session.read(np.zeros((600, 800, 3), np.uint8))
        self.assertEqual(moved, [])

    def test_an_actionable_balloon_never_triggers_the_heal(self) -> None:
        moved = []
        session = self._balloon_session(
            has_button=True, cursor=lambda: (620, 150), moved=moved)
        session.read(np.zeros((600, 800, 3), np.uint8))
        self.assertEqual(moved, [])

    def test_the_expectation_is_passed_through_to_the_detector(self) -> None:
        vision = _ScriptedVision()
        session, _ = self._session(vision=vision)
        session.read(np.zeros((600, 800, 3), np.uint8), ui.UI_TASK_PANEL)
        self.assertEqual(vision.asked, [ui.UI_TASK_PANEL])

    def test_advancing_dialogue_clicks_the_point_it_was_given(self) -> None:
        seen = []
        session = actions.NpcUiSession(
            actions.IndoorUiActions(
                capture_fn=lambda: None,
                click_fn=lambda x, y: seen.append((x, y)),
                offset=(10, 20), log=lambda *_: None,
                click_delay=0.0, sleep_fn=lambda _s: None),
            log=lambda *_: None)
        session.perform("ADVANCE_DIALOGUE", (600, 150))
        self.assertEqual(seen, [(610, 170)])

    def test_an_empty_gag_order_still_closes_the_counter(self) -> None:
        """The shop's Done button is what puts the coordinate readout back.

        Walking away without pressing it leaves the counter up, and the rest of
        the run reads a missing readout as a lost toon.
        """
        shop = FakeShop()
        session = actions.NpcUiSession(
            _wire(shop), order_fn=lambda: {},
            log=lambda *_: None)
        line = session.perform("BUY_GAGS")
        self.assertIn("closed the counter", line)
        self.assertTrue(shop.confirmed)

    def test_a_failing_action_returns_a_line_rather_than_raising(self) -> None:
        """A tick body must not die over a click."""
        def boom():
            raise RuntimeError("no capture")
        session = actions.NpcUiSession(
            actions.IndoorUiActions(capture_fn=boom, log=lambda *_: None),
            order_fn=boom, log=lambda *_: None)
        self.assertIn("failed", session.perform("BUY_GAGS"))

    def test_an_unknown_action_is_reported_not_obeyed(self) -> None:
        session, _ = self._session()
        self.assertIn("unknown", session.perform("DEFENESTRATE"))

    # -- picking a card: opposite leniencies for the same chrome -----------

    def _panel_session(self, kind, *, task=None, predicate=None):
        """A session whose screen is one task panel of ``kind``."""
        offer = ui.TaskOffer(index=0, choose_point=(200, 100),
                             card_box=(10, 10, 200, 150))
        offer.task = task
        panel = ui.TaskPanelState(present=True, kind=kind, offers=[offer])
        parsed = []

        class _Vision:
            def read_task_panel(self, frame, parse=True, reader=None):
                parsed.append(parse)
                return panel

        clicked = []
        session = actions.NpcUiSession(
            actions.IndoorUiActions(
                capture_fn=lambda: None,
                click_fn=lambda x, y: clicked.append((x, y)),
                vision=_Vision(), log=lambda *_: None,
                click_delay=0.0, sleep_fn=lambda _s: None),
            choose_predicate=predicate, log=lambda *_: None)
        return session, clicked, parsed

    def test_a_hand_in_is_taken_without_asking_the_predicate(self) -> None:
        """A RETURN panel is the task the toon already has, finished.

        Refusing it -- because OCR was unavailable, say -- would strand the bot
        in front of the NPC it walked across town to reach.  So it is taken
        unparsed and unjudged, which is the opposite of how a new task is
        accepted.
        """
        session, clicked, parsed = self._panel_session(
            ui.TASK_RETURN, predicate=lambda offer: False)
        line = session.perform("CHOOSE_TASK")
        self.assertEqual(clicked, [(200, 100)])
        self.assertNotIn(True, parsed, "a hand-in should not pay for OCR")
        self.assertIn("chose", line)

    def test_a_new_task_is_refused_unless_the_predicate_accepts(self) -> None:
        """A CHOICE panel is a commitment the game will not take back."""
        session, clicked, _ = self._panel_session(
            ui.TASK_CHOICE, predicate=lambda offer: False)
        session.perform("CHOOSE_TASK")
        self.assertEqual(clicked, [])

    def test_a_panel_that_closed_first_is_reported_not_clicked(self) -> None:
        clicked = []

        class _Gone:
            def read_task_panel(self, frame, parse=True, reader=None):
                return ui.TaskPanelState(present=False)

        session = actions.NpcUiSession(
            actions.IndoorUiActions(
                capture_fn=lambda: None,
                click_fn=lambda x, y: clicked.append((x, y)),
                vision=_Gone(), log=lambda *_: None,
                click_delay=0.0, sleep_fn=lambda _s: None),
            log=lambda *_: None)
        self.assertIn("closed", session.perform("CHOOSE_TASK"))
        self.assertEqual(clicked, [])


if __name__ == "__main__":
    unittest.main()
