"""Tests for the Tk dashboard shell.

The pure formatters run everywhere; the widget tests need a display and skip
without one, so the suite stays headless-safe.
"""

from __future__ import annotations

import unittest

from ttbot.paths import GRAPHS_JSON

from ttbot.dashboard.dashboard_ui import (
    ACCENT,
    place_beside,
    DANGER,
    FG,
    MUTED,
    WARN,
    area_line,
    gags_line,
    laff_line,
    progress_line,
    state_line,
)
from ttbot.tasks.gag_stock import stock_from_pairs
from ttbot.mission.mission_contracts import BotStatus


def _has_display() -> bool:
    try:
        import tkinter

        root = tkinter.Tk()
        root.destroy()
        return True
    except Exception:
        return False


HAS_DISPLAY = _has_display()


class LaffLineTests(unittest.TestCase):
    def test_reads_current_over_maximum(self):
        reading = type("L", (), {"current": 42, "maximum": 45})()
        self.assertEqual(laff_line(reading), ("42 / 45", FG))

    def test_below_floor_is_flagged_danger(self):
        reading = type("L", (), {"current": 7, "maximum": 45})()
        text, colour = laff_line(reading, floor=10)
        self.assertIn("LOW", text)
        self.assertEqual(colour, DANGER)

    def test_at_the_floor_is_not_flagged(self):
        reading = type("L", (), {"current": 10, "maximum": 45})()
        self.assertEqual(laff_line(reading, floor=10)[1], FG)

    def test_missing_reading_is_unknown(self):
        self.assertEqual(laff_line(None), ("unknown", MUTED))

    def test_no_maximum_shows_just_the_value(self):
        reading = type("L", (), {"current": 30, "maximum": None})()
        self.assertEqual(laff_line(reading)[0], "30")


class GagsLineTests(unittest.TestCase):
    def test_unknown_when_no_reader(self):
        self.assertEqual(gags_line(None), ("unknown", MUTED))

    def test_sufficient_stock_reads_plain(self):
        text, colour = gags_line(stock_from_pairs(throw={3: 5}, squirt={3: 5}))
        self.assertEqual(text, "T3:5 S3:5")
        self.assertEqual(colour, FG)

    def test_insufficient_stock_is_flagged(self):
        text, colour = gags_line(stock_from_pairs(throw={3: 0}, squirt={3: 1}))
        self.assertIn("LOW", text)
        self.assertEqual(colour, WARN)


class ProgressLineTests(unittest.TestCase):
    def test_none_is_a_dash(self):
        self.assertEqual(progress_line(None), ("-", MUTED))

    def test_partial_progress(self):
        self.assertEqual(progress_line((2, 5)), ("2 / 5", FG))

    def test_complete_progress_is_accented(self):
        self.assertEqual(progress_line((5, 5))[1], ACCENT)


class StateAndAreaLineTests(unittest.TestCase):
    def test_driving_is_accented(self):
        status = BotStatus(state="DRIVING", controls_enabled=True)
        self.assertEqual(state_line(status), ("DRIVING", ACCENT))

    def test_failed_is_danger(self):
        status = BotStatus(state="FAILED", controls_enabled=False)
        self.assertEqual(state_line(status)[1], DANGER)

    def test_recovery_states_are_warnings(self):
        for state in ("BATTLE", "RESET", "RECOVER DOOR"):
            status = BotStatus(state=state, controls_enabled=True)
            self.assertEqual(state_line(status)[1], WARN, state)

    def test_idle_is_muted(self):
        status = BotStatus(state="IDLE", controls_enabled=False)
        self.assertEqual(state_line(status)[1], MUTED)

    def test_area_shows_name_and_graph(self):
        status = BotStatus(state="IDLE", controls_enabled=False,
                           area_name="Toontown Central", area_graph="ttc",
                           area_source="init")
        text, colour = area_line(status)
        self.assertIn("Toontown Central", text)
        self.assertIn("[ttc]", text)
        self.assertEqual(colour, FG)

    def test_an_area_with_no_source_is_not_presented_as_known(self):
        """No source = nothing observed it, so it must not read as a reading."""
        status = BotStatus(state="IDLE", controls_enabled=False,
                           area_name="Toontown Central", area_graph="ttc")
        self.assertEqual(area_line(status)[1], MUTED)

    def test_ungraphed_area_is_flagged(self):
        status = BotStatus(state="IDLE", controls_enabled=False,
                           area_name="Donald's Dock", area_graph=None)
        text, colour = area_line(status)
        self.assertIn("ungraphed", text)
        self.assertEqual(colour, WARN)

    def test_no_status_is_muted(self):
        self.assertEqual(state_line(None)[1], MUTED)
        self.assertEqual(area_line(None)[1], MUTED)


@unittest.skipUnless(HAS_DISPLAY, "no display available for Tk")
class BotWindowTests(unittest.TestCase):
    def setUp(self):
        from ttbot.dashboard.dashboard_ui import BotWindow

        self.events = []
        # view_width=0 -> the view follows the pane, which is the live default.
        self.window = BotWindow(
            title="test", view_width=0,
            on_init=lambda: self.events.append("init"),
            on_start=lambda: self.events.append("start"),
            on_stop=lambda: self.events.append("stop"),
            on_select=lambda o: self.events.append(("select", o.key)),
        )
        self.addCleanup(self.window.destroy)

    def _options(self):
        from ttbot.tasks import bot_init
        return bot_init.build_task_options(
            slots=[type("S", (), {"slot": 0, "occupied": False, "task": None})()],
            playground_graph="ttc", playground_name="Toontown Central",
        )

    def test_set_options_populates_and_selects_the_first(self):
        options = self._options()
        self.window.set_options(options)
        self.assertEqual(self.window.selected_option().key, options[0].key)
        self.assertIn(("select", options[0].key), self.events)

    def test_select_option_moves_the_dropdown_like_a_user(self):
        """--auto's pick has to BE the dropdown's pick; START reads it back."""
        from ttbot.tasks import bot_init
        options = self._options()
        extra = bot_init.hq_pickup_option(None, str(GRAPHS_JSON))
        options = options + [extra]
        self.window.set_options(options)
        self.assertTrue(self.window.select_option(options[-1]))
        self.assertIs(self.window.selected_option(), options[-1])

    def test_selecting_something_not_on_the_list_changes_nothing(self):
        options = self._options()
        self.window.set_options(options)
        outsider = type("O", (), {"label": "nope", "key": "nope"})()
        self.assertFalse(self.window.select_option(outsider))
        self.assertIs(self.window.selected_option(), options[0])

    def test_init_button_fires_its_callback(self):
        self.window.init_button.invoke()
        self.assertIn("init", self.events)

    def test_start_button_fires_start_then_stop_as_state_flips(self):
        self.window.start_button.invoke()
        self.assertIn("start", self.events)
        self.window.set_status(BotStatus(state="DRIVING", controls_enabled=True))
        self.window.start_button.invoke()
        self.assertIn("stop", self.events)

    def test_busy_disables_init(self):
        self.window.set_busy(True, "working")
        self.assertEqual(str(self.window.init_button["state"]), "disabled")
        self.window.set_busy(False)
        self.assertEqual(str(self.window.init_button["state"]), "normal")

    def test_set_image_accepts_a_bgr_frame(self):
        import numpy as np

        frame = np.zeros((360, 800, 3), dtype=np.uint8)
        self.window.set_image(frame, force=True)
        self.window.pump()

    def test_image_is_rate_limited(self):
        import numpy as np

        # Pin the period rather than leaning on the default: the default is now
        # 30 fps (a 33 ms window) and a slow test machine can outrun it.
        self.window.image_period = 5.0
        frame = np.zeros((360, 800, 3), dtype=np.uint8)
        self.window.set_image(frame, force=True)
        first = self.window._last_image_at
        self.assertFalse(self.window.image_due())
        self.window.set_image(frame)          # immediately after: skipped
        self.assertEqual(self.window._last_image_at, first)

    def test_the_view_area_is_capped_so_a_big_window_cannot_starve_the_loop(self):
        """Handing pixels to Tk costs ~10.6 ms/Mpx ON THE CONTROL THREAD."""
        self.window.fixed_view_width = False
        self.window.max_view_pixels = 640_000
        self.window._view_size = (3000, 1600)          # maximised on a big screen
        w, h = self.window._target_size(1840, 720)
        self.assertLessEqual(w * h, 640_000)
        self.assertAlmostEqual(w / h, 1840 / 720, places=1)

    def test_the_view_is_never_upscaled(self):
        """Upscaling adds no detail and costs repaint time in proportion."""
        self.window.fixed_view_width = False
        self.window.max_view_pixels = 0                # cap off: only the 1:1 rule
        self.window._view_size = (4000, 4000)
        self.assertEqual(self.window._target_size(1840, 720), (1840, 720))

    def test_repeat_blits_reuse_one_photoimage(self):
        """The paste path is the single biggest saving in the tick.

        Building a fresh ``ImageTk.PhotoImage`` and re-``configure``-ing the
        label costs 8.5 ms more per painted frame than pasting into the
        existing Tk image (measured 2026-07-26 at 1274x498), because
        ``configure`` re-propagates the label's geometry every time. If this
        ever regresses to a new PhotoImage per frame, the dashboard has to
        drop back to half the loop rate.
        """
        import numpy as np

        self.window.fixed_view_width = True
        self.window.view_width = 400
        frame = np.zeros((360, 800, 3), dtype=np.uint8)
        self.window.set_image(frame, force=True)
        first = self.window._photo
        self.assertIsNotNone(first)
        for value in (40, 90, 160):
            frame[:] = value
            self.window.set_image(frame, force=True)
            self.assertIs(self.window._photo, first)

    def test_a_size_change_rebuilds_the_photoimage(self):
        """``paste`` cannot reshape a Tk image, so a resize must rebuild it."""
        import numpy as np

        self.window.fixed_view_width = True
        self.window.view_width = 400
        frame = np.zeros((360, 800, 3), dtype=np.uint8)
        self.window.set_image(frame, force=True)
        first = self.window._photo
        self.window.view_width = 300               # drag-resize the pane
        self.window.set_image(frame, force=True)
        self.assertIsNot(self.window._photo, first)
        self.assertEqual(self.window._photo.width(), 300)

    def test_image_fits_both_dimensions_of_the_pane(self):
        """No growing grey border: the fit is bounded by width AND height."""
        self.window._view_size = (1840, 400)      # short, wide pane
        w, h = self.window._target_size(1840, 720)
        self.assertLessEqual(h, 400)
        self.assertLessEqual(w, 1840)
        self.assertAlmostEqual(w / h, 1840 / 720, places=1)   # aspect kept

    def test_image_grows_when_the_pane_grows(self):
        self.window._view_size = (900, 900)
        small = self.window._target_size(1840, 720)
        self.window._view_size = (1800, 900)
        large = self.window._target_size(1840, 720)
        self.assertGreater(large[0], small[0])

    def test_a_pinned_view_width_ignores_the_pane(self):
        from ttbot.dashboard.dashboard_ui import BotWindow

        pinned = BotWindow(title="pinned", view_width=640)
        self.addCleanup(pinned.destroy)
        pinned._view_size = (1800, 900)
        self.assertEqual(pinned._target_size(1840, 720)[0], 640)

    def test_upscaling_is_capped(self):
        self.window._view_size = (10000, 10000)
        w, _h = self.window._target_size(400, 200)
        self.assertLessEqual(w, 800)          # 2x cap

    def test_degenerate_pane_size_is_survived(self):
        self.window._view_size = (0, 0)
        self.assertEqual(self.window._target_size(1840, 720), (1840, 720))

    def test_resize_event_updates_the_tracked_pane(self):
        event = type("E", (), {"width": 1234, "height": 567})()
        self.window._on_view_resize(event)
        self.assertEqual(self.window._view_size, (1234, 567))

    def test_status_updates_every_row(self):
        status = BotStatus(state="DRIVING", controls_enabled=True,
                           area_name="Toontown Central", area_graph="ttc")
        reading = type("L", (), {"current": 42, "maximum": 45})()
        self.window.set_status(status, laff=reading, progress=(2, 5),
                               phase="hunting")
        self.assertEqual(self.window.rows["laff"].value["text"], "42 / 45")
        self.assertEqual(self.window.rows["progress"].value["text"], "2 / 5")
        self.assertEqual(self.window.rows["phase"].value["text"], "hunting")
        self.assertIn("Toontown Central", self.window.rows["area"].value["text"])

    def test_unresolvable_selection_explains_itself(self):
        from ttbot.tasks import bot_init
        option = bot_init.hq_pickup_option(None)
        self.window.set_options([option])
        self.assertIn("cannot run", self.window.message["text"])


    def test_control_panel_survives_a_narrow_window(self):
        """Regression: the expanding view used to squeeze the sidebar away.

        place_beside produces windows as narrow as ~900px when it tucks the
        dashboard beside the game. With the view packed first, the whole
        control panel (INIT / dropdown / START) vanished at that width --
        indistinguishable from "the INIT button does nothing".
        """
        for width in (900, 1000, 1400):
            self.window.root.geometry(f"{width}x900+0+0")
            self.window.pump()
            self.window.pump()
            self.assertTrue(self.window.init_button.winfo_ismapped(),
                            f"INIT not mapped at {width}px")
            self.assertTrue(self.window.start_button.winfo_ismapped(),
                            f"START not mapped at {width}px")
            self.assertGreater(self.window.init_button.winfo_width(), 100)

    def test_closing_marks_the_window_closed(self):
        self.assertFalse(self.window.closed)
        self.window._on_close()
        self.assertTrue(self.window.closed)


class PlaceBesideTests(unittest.TestCase):
    """The dashboard must never cover the game.

    Regression: a centred 92%-of-screen window covered a windowed Toontown
    completely. dxcam captures that screen REGION, so every reader saw
    dashboard pixels and every synthetic click landed on the dashboard --
    INIT read nothing and clicked nothing, which looked like broken detectors.
    """

    GAME = (773, 529, 1573, 1129)
    SCREEN = (2560, 1600)

    @staticmethod
    def overlaps(box, avoid):
        w, h, x, y = box
        return (x < avoid[2] and x + w > avoid[0]
                and y < avoid[3] and y + h > avoid[1])

    def test_does_not_cover_the_game(self):
        box = place_beside(self.SCREEN, self.GAME)
        self.assertFalse(self.overlaps(box, self.GAME))

    def test_uses_the_largest_free_gap(self):
        """Game left-of-centre -> the dashboard belongs on the right."""
        w, _h, x, _y = place_beside(self.SCREEN, (0, 0, 800, 600))
        self.assertGreaterEqual(x, 800)

    def test_no_game_window_centres_as_before(self):
        w, h, x, y = place_beside(self.SCREEN, None, fraction=0.92)
        self.assertEqual((w, h), (int(2560 * 0.92), int(1600 * 0.92)))
        self.assertGreater(x, 0)

    def test_stays_on_screen(self):
        w, h, x, y = place_beside(self.SCREEN, self.GAME)
        self.assertGreaterEqual(x, 0)
        self.assertGreaterEqual(y, 0)
        self.assertLessEqual(x + w, self.SCREEN[0])
        self.assertLessEqual(y + h, self.SCREEN[1])

    def test_falls_back_when_no_gap_is_usable(self):
        """Better a working centred layout than an unusable sliver."""
        box = place_beside((1280, 800), (200, 100, 1000, 700))
        self.assertGreaterEqual(box[0], 900)

    def test_never_smaller_than_the_minimum(self):
        w, h, _x, _y = place_beside(self.SCREEN, self.GAME, min_size=(900, 560))
        self.assertGreaterEqual(w, 900)
        self.assertGreaterEqual(h, 560)


class AreaSourceTests(unittest.TestCase):
    """A guess must not look like a book reading."""

    def status(self, source):
        return BotStatus(state="IDLE", controls_enabled=False,
                         area_name="Toontown Central", area_graph="ttc",
                         area_source=source)

    def test_source_is_shown(self):
        text, _ = area_line(self.status("init"))
        self.assertIn("init", text)

    def test_a_mission_guess_is_dimmed(self):
        _text, colour = area_line(self.status("start"))
        self.assertEqual(colour, MUTED)

    def test_an_observation_is_not_dimmed(self):
        for source in ("init", "reset", "transition"):
            _text, colour = area_line(self.status(source))
            self.assertEqual(colour, FG, source)

    def test_ungraphed_still_wins_the_colour(self):
        st = BotStatus(state="IDLE", controls_enabled=False,
                       area_name="Donald's Dock", area_graph=None,
                       area_source="reset")
        text, colour = area_line(st)
        self.assertEqual(colour, WARN)
        self.assertIn("ungraphed", text)


if __name__ == "__main__":
    unittest.main()
