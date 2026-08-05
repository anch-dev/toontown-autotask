"""Tests for the OpenCV dashboard shell.

Everything here is headless: the layout and the panel drawing are pure, and
``CvBotWindow(create_window=False)`` builds the whole state machine with no
HighGUI window, so the suite needs no display at all.
"""

from __future__ import annotations

import unittest
import unittest.mock

import cv2 as cv
import numpy as np

from ttbot.dashboard.dashboard_cv import (
    MAX_TASK_ROWS,
    PANEL_WIDTH,
    CvBotWindow,
    PanelState,
    ascii_text,
    draw_control_panel,
    hex_to_bgr,
    hit_test,
    panel_layout,
)
from ttbot.dashboard.dashboard_ui import ACCENT, FG, MUTED


class Option:
    """Stand-in for bot_init.TaskOption."""

    def __init__(self, label, progress=None, destination=None):
        self.label = label
        self.progress = progress
        self.destination = destination


class Status:
    def __init__(self, state="DRIVING", controls_enabled=False):
        self.state = state
        self.controls_enabled = controls_enabled
        self.area_name = "Silly Street"
        self.area_graph = "sillystreet"
        self.area_source = "book"


def click(window, x, y):
    window._on_mouse(cv.EVENT_LBUTTONDOWN, x, y, 0, None)


class AsciiTextTests(unittest.TestCase):
    def test_em_dash_becomes_a_hyphen(self):
        # Hershey cannot draw it; untranslated it renders as literal "???".
        self.assertEqual(ascii_text("—"), "-")

    def test_middle_dot_and_ellipsis_are_folded(self):
        self.assertEqual(ascii_text("a · b …"), "a - b ...")

    def test_unknown_characters_degrade_to_one_question_mark(self):
        self.assertEqual(ascii_text("café"), "caf?")

    def test_plain_ascii_is_untouched(self):
        self.assertEqual(ascii_text("VISIT: Silly Street"), "VISIT: Silly Street")


class HexToBgrTests(unittest.TestCase):
    def test_channel_order_is_swapped(self):
        self.assertEqual(hex_to_bgr("#112233"), (0x33, 0x22, 0x11))

    def test_accepts_the_tk_palette(self):
        self.assertEqual(hex_to_bgr(FG), hex_to_bgr("#e8ebef"))

    def test_malformed_colour_falls_back_to_light_grey(self):
        self.assertEqual(hex_to_bgr("nonsense"), (235, 235, 235))


class PanelLayoutTests(unittest.TestCase):
    def test_is_deterministic(self):
        self.assertEqual(panel_layout(360, 720, 3), panel_layout(360, 720, 3))

    def test_one_row_per_task(self):
        self.assertEqual(len(panel_layout(360, 720, 3).task_rows), 3)

    def test_task_rows_are_clamped_and_the_remainder_reported(self):
        layout = panel_layout(360, 720, MAX_TASK_ROWS + 4)
        self.assertEqual(len(layout.task_rows), MAX_TASK_ROWS)
        self.assertEqual(layout.overflow, 4)

    def test_no_tasks_leaves_no_rows(self):
        layout = panel_layout(360, 720, 0)
        self.assertEqual(layout.task_rows, ())
        self.assertEqual(layout.overflow, 0)

    def test_every_control_sits_inside_the_panel(self):
        layout = panel_layout(360, 720, 4)
        rects = [layout.init_button, layout.start_button, *layout.task_rows]
        for x0, y0, x1, y1 in rects:
            self.assertGreaterEqual(x0, 0)
            self.assertLessEqual(x1, 360)
            self.assertGreaterEqual(y0, 0)
            self.assertLessEqual(y1, 720)

    def test_controls_do_not_overlap(self):
        layout = panel_layout(360, 720, 4)
        rects = [layout.init_button, *layout.task_rows, layout.start_button]
        for first, second in zip(rects, rects[1:]):
            self.assertLess(first[3], second[1], f"{first} overlaps {second}")

    def test_start_button_is_anchored_to_the_bottom(self):
        for height in (460, 720, 1400):
            layout = panel_layout(360, height, 2)
            self.assertGreater(layout.start_button[1], height - 60)

    def test_task_rows_follow_the_panel_height_independently(self):
        # The list is top-anchored, so a taller window must not move it.
        short = panel_layout(360, 460, 2)
        tall = panel_layout(360, 1400, 2)
        self.assertEqual(short.task_rows, tall.task_rows)


class HitTestTests(unittest.TestCase):
    def setUp(self):
        self.layout = panel_layout(360, 720, 3)

    def test_finds_the_init_button(self):
        x0, y0, x1, y1 = self.layout.init_button
        self.assertEqual(hit_test(self.layout, ((x0 + x1) // 2, (y0 + y1) // 2)),
                         "init")

    def test_finds_the_start_button(self):
        x0, y0, x1, y1 = self.layout.start_button
        self.assertEqual(hit_test(self.layout, ((x0 + x1) // 2, (y0 + y1) // 2)),
                         "start")

    def test_finds_each_task_row(self):
        for index, (x0, y0, x1, y1) in enumerate(self.layout.task_rows):
            self.assertEqual(
                hit_test(self.layout, ((x0 + x1) // 2, (y0 + y1) // 2)),
                ("task", index),
            )

    def test_dead_space_hits_nothing(self):
        self.assertIsNone(hit_test(self.layout, (180, self.layout.detail_top + 40)))

    def test_no_layout_hits_nothing(self):
        self.assertIsNone(hit_test(None, (10, 10)))


class DrawControlPanelTests(unittest.TestCase):
    def test_returns_the_same_layout_the_hit_test_uses(self):
        canvas = np.zeros((720, PANEL_WIDTH, 3), np.uint8)
        state = PanelState(options=[Option("a"), Option("b")], selected=0)
        self.assertEqual(
            draw_control_panel(canvas, state), panel_layout(PANEL_WIDTH, 720, 2)
        )

    def test_actually_draws_something(self):
        canvas = np.zeros((720, PANEL_WIDTH, 3), np.uint8)
        draw_control_panel(canvas, PanelState())
        self.assertGreater(int(canvas.max()), 0)

    def test_survives_an_unpopulated_state(self):
        canvas = np.zeros((720, PANEL_WIDTH, 3), np.uint8)
        draw_control_panel(canvas, PanelState())          # must not raise

    def test_start_button_turns_red_when_running(self):
        def button_pixel(running):
            canvas = np.zeros((720, PANEL_WIDTH, 3), np.uint8)
            layout = draw_control_panel(canvas, PanelState(running=running))
            x0, y0, x1, y1 = layout.start_button
            return tuple(int(v) for v in canvas[(y0 + y1) // 2, x0 + 4])

        stopped, running = button_pixel(False), button_pixel(True)
        self.assertNotEqual(stopped, running)
        self.assertGreater(running[2], running[1])        # red channel dominates
        self.assertGreater(stopped[1], stopped[2])        # green channel dominates

    def test_long_labels_are_truncated_not_overflowed(self):
        canvas = np.zeros((720, PANEL_WIDTH, 3), np.uint8)
        state = PanelState(options=[Option("X" * 400)], selected=0)
        draw_control_panel(canvas, state)                 # must not raise


class CompositeTests(unittest.TestCase):
    """The whole point of the column: the render is never drawn over."""

    def setUp(self):
        self.window = CvBotWindow(create_window=False)
        self.frame = np.random.randint(
            0, 255, (720, 1840, 3), dtype=np.uint8
        )

    def test_composite_is_the_render_plus_a_panel(self):
        self.window.set_image(self.frame, force=True)
        self.assertEqual(self.window._composite.shape, (720, 1840 + PANEL_WIDTH, 3))

    def test_the_rendered_view_is_copied_through_byte_identically(self):
        self.window.set_options([Option("a"), Option("b")])
        self.window.set_status(Status(), phase="approach")
        self.window.set_message("running")
        self.window.set_image(self.frame, force=True)
        np.testing.assert_array_equal(
            self.window._composite[:, :1840], self.frame
        )

    def test_the_panel_column_is_not_blank(self):
        self.window.set_image(self.frame, force=True)
        panel = self.window._composite[:, 1840:]
        self.assertGreater(int(panel.max()), 0)

    def test_a_resized_render_reallocates_the_composite(self):
        self.window.set_image(self.frame, force=True)
        smaller = np.zeros((400, 900, 3), np.uint8)
        self.window.set_image(smaller, force=True)
        self.assertEqual(self.window._composite.shape, (400, 900 + PANEL_WIDTH, 3))
        self.assertEqual(self.window._render_width, 900)

    def test_none_frame_is_ignored(self):
        self.window.set_image(None, force=True)
        self.assertIsNone(self.window._composite)


class RateLimitTests(unittest.TestCase):
    def test_image_due_is_true_when_unlimited(self):
        self.assertTrue(CvBotWindow(image_fps=0, create_window=False).image_due())

    def test_set_image_honours_the_period(self):
        window = CvBotWindow(image_fps=1.0, create_window=False)
        first = np.zeros((10, 10, 3), np.uint8)
        second = np.full((10, 10, 3), 255, np.uint8)
        window.set_image(first, force=True)
        window.set_image(second)                          # inside the period
        np.testing.assert_array_equal(window._composite[:, :10], first)

    def test_force_bypasses_the_period(self):
        window = CvBotWindow(image_fps=1.0, create_window=False)
        first = np.zeros((10, 10, 3), np.uint8)
        second = np.full((10, 10, 3), 255, np.uint8)
        window.set_image(first, force=True)
        window.set_image(second, force=True)
        np.testing.assert_array_equal(window._composite[:, :10], second)

    def test_image_due_is_false_once_closed(self):
        window = CvBotWindow(create_window=False)
        window._closed = True
        self.assertFalse(window.image_due())


class OptionTests(unittest.TestCase):
    def setUp(self):
        self.chosen = []
        self.window = CvBotWindow(
            create_window=False, on_select=self.chosen.append
        )

    def test_set_options_selects_the_first_and_announces_it(self):
        options = [Option("a"), Option("b")]
        self.window.set_options(options)
        self.assertIs(self.window.selected_option(), options[0])
        self.assertEqual(self.chosen, [options[0]])

    def test_no_options_means_no_selection(self):
        self.window.set_options([])
        self.assertIsNone(self.window.selected_option())
        self.assertEqual(self.chosen, [])

    def test_progress_row_follows_the_selected_task(self):
        self.window.set_options([Option("a", progress=(2, 3))])
        self.assertEqual(self.window.state.rows["progress"][0], "2 / 3")

    def test_select_option_moves_the_selection_like_a_click(self):
        """--auto picks the first RUNNABLE task, which is not always the first."""
        options = [Option("a"), Option("b"), Option("c")]
        self.window.set_options(options)
        self.assertTrue(self.window.select_option(options[2]))
        self.assertIs(self.window.selected_option(), options[2])
        self.assertEqual(self.chosen, [options[0], options[2]])

    def test_selecting_something_not_on_the_list_changes_nothing(self):
        options = [Option("a"), Option("b")]
        self.window.set_options(options)
        self.assertFalse(self.window.select_option(Option("a")))
        self.assertIs(self.window.selected_option(), options[0])


class MouseTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.window = CvBotWindow(
            create_window=False,
            on_init=lambda: self.events.append("init"),
            on_start=lambda: self.events.append("start"),
            on_stop=lambda: self.events.append("stop"),
            on_select=lambda o: self.events.append(("select", o.label)),
        )
        self.window.set_options([Option("a"), Option("b"), Option("c")])
        self.events.clear()
        self.window.set_image(np.zeros((720, 1840, 3), np.uint8), force=True)
        self.layout = self.window._layout

    def _panel_point(self, rect):
        """Rect centre in COMPOSITE coordinates (panel-local + render width)."""
        x0, y0, x1, y1 = rect
        return self.window._render_width + (x0 + x1) // 2, (y0 + y1) // 2

    def test_clicking_init_fires_on_init(self):
        click(self.window, *self._panel_point(self.layout.init_button))
        self.assertEqual(self.events, ["init"])

    def test_init_is_inert_while_busy(self):
        self.window.set_busy(True, "surveying")
        click(self.window, *self._panel_point(self.layout.init_button))
        self.assertEqual(self.events, [])

    def test_clicking_start_fires_on_start(self):
        click(self.window, *self._panel_point(self.layout.start_button))
        self.assertEqual(self.events, ["start"])

    def test_clicking_start_while_running_fires_on_stop(self):
        self.window.set_status(Status(controls_enabled=True))
        click(self.window, *self._panel_point(self.layout.start_button))
        self.assertEqual(self.events, ["stop"])

    def test_clicking_a_task_selects_it(self):
        click(self.window, *self._panel_point(self.layout.task_rows[2]))
        self.assertEqual(self.window.state.selected, 2)
        self.assertEqual(self.window.selected_option().label, "c")
        self.assertIn(("select", "c"), self.events)

    def test_clicking_the_rendered_view_hits_nothing(self):
        # A click on the graph must never reach a button: the panel is offset by
        # the render width, and the callback gets COMPOSITE coordinates.
        x0, y0, x1, y1 = self.layout.init_button
        click(self.window, (x0 + x1) // 2, (y0 + y1) // 2)
        self.assertEqual(self.events, [])

    def test_a_click_repaints_immediately_rather_than_next_tick(self):
        # The callback is dispatched from inside cv.waitKey, so a click that
        # only marked state dirty would not reach the screen until the next
        # tick's paint -- which is what "no green highlight until you click
        # back on the game" looks like.
        click(self.window, *self._panel_point(self.layout.task_rows[2]))
        self.assertFalse(self.window._dirty)
        self.assertEqual(self.window.state.selected, 2)

    def test_the_repainted_panel_shows_the_new_selection(self):
        before = self.window._composite[:, self.window._render_width:].copy()
        click(self.window, *self._panel_point(self.layout.task_rows[2]))
        after = self.window._composite[:, self.window._render_width:]
        self.assertFalse(np.array_equal(before, after))

    def test_a_click_on_dead_space_leaves_the_panel_alone(self):
        before = self.window._composite.copy()
        click(self.window, self.window._render_width + 180,
              self.layout.detail_top + 40)
        np.testing.assert_array_equal(self.window._composite, before)

    def test_non_click_events_are_ignored(self):
        x, y = self._panel_point(self.layout.init_button)
        self.window._on_mouse(cv.EVENT_MOUSEMOVE, x, y, 0, None)
        self.assertEqual(self.events, [])

    def test_a_click_before_the_first_paint_is_safe(self):
        window = CvBotWindow(create_window=False, on_init=lambda: None)
        click(window, 10, 10)                             # no layout yet


class DirtyTests(unittest.TestCase):
    """pump() repaints on state change so messages appear without a new frame."""

    def setUp(self):
        self.window = CvBotWindow(create_window=False)
        self.window.set_image(np.zeros((720, 1840, 3), np.uint8), force=True)

    def test_painting_clears_the_dirty_flag(self):
        self.assertFalse(self.window._dirty)

    def test_a_new_message_marks_it_dirty(self):
        self.window.set_message("something happened")
        self.assertTrue(self.window._dirty)

    def test_an_identical_message_does_not(self):
        self.window.set_message("same")
        self.window.set_image(np.zeros((720, 1840, 3), np.uint8), force=True)
        self.window.set_message("same")
        self.assertFalse(self.window._dirty)

    def test_an_unchanged_status_does_not(self):
        status = Status()
        self.window.set_status(status, phase="approach")
        self.window.set_image(np.zeros((720, 1840, 3), np.uint8), force=True)
        self.window.set_status(status, phase="approach")
        self.assertFalse(self.window._dirty)

    def test_a_state_change_does(self):
        self.window.set_status(Status(state="DRIVING"))
        self.window.set_image(np.zeros((720, 1840, 3), np.uint8), force=True)
        self.window.set_status(Status(state="BATTLE"))
        self.assertTrue(self.window._dirty)

    def test_state_row_colour_tracks_the_fsm(self):
        self.window.set_status(Status(state="DRIVING"))
        self.assertEqual(self.window.state.rows["state"], ("DRIVING", ACCENT))
        self.window.set_status(Status(state="IDLE"))
        self.assertEqual(self.window.state.rows["state"], ("IDLE", MUTED))


class FlushTests(unittest.TestCase):
    """flush() forces WM_PAINT; without it the per-tick F1 press starves it."""

    def test_is_a_no_op_without_a_window(self):
        CvBotWindow(create_window=False).flush()       # must not raise

    def test_is_a_no_op_once_closed(self):
        window = CvBotWindow(create_window=False)
        window._has_window = True
        window._closed = True
        window.flush()
        self.assertEqual(window._hwnd, 0)

    def test_a_repaint_flushes_the_window(self):
        window = CvBotWindow(create_window=False)
        window.set_image(np.zeros((80, 120, 3), np.uint8), force=True)
        flushed = []
        window.flush = lambda: flushed.append(True)
        window._has_window = True
        with unittest.mock.patch.object(cv, "imshow"):
            window.set_message("something changed")
            window._repaint_if_dirty()
        self.assertEqual(flushed, [True])


class HeadlessLifecycleTests(unittest.TestCase):
    """Every window call must be a no-op when there is no window."""

    def test_pump_and_destroy_are_safe(self):
        window = CvBotWindow(create_window=False)
        window.pump()
        window.destroy()
        self.assertTrue(window.closed)

    def test_closed_is_false_before_destroy(self):
        self.assertFalse(CvBotWindow(create_window=False).closed)

    def test_overlaps_game_defaults_to_false(self):
        self.assertFalse(CvBotWindow(create_window=False).overlaps_game)


if __name__ == "__main__":
    unittest.main()
