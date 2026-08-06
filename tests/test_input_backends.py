"""Unit tests for the synthetic-input backends.

The posted backend is tested by intercepting ``PostMessageW``: what matters is
the exact message, wParam and lParam that reach the window, because Panda3D
decodes all three and a wrong bit is a key the game silently ignores.  The
live half -- that the game acts on them at all -- is
``tools/probe_input_backends.py``.
"""
import unittest
from unittest.mock import Mock, patch

import win32con

from ttbot.input import backends as input_backends
from ttbot.input.backends import BACKENDS, DEFAULT_BACKEND, create_input
from ttbot.input.foreground_input import ForegroundInput
from ttbot.input.posted_input import PostedInput, UnknownKey

WM_KEYDOWN, WM_KEYUP = 0x0100, 0x0101
WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP = 0x0200, 0x0201, 0x0202
MK_LBUTTON = 0x0001
HWND = 4242


class PostedRecorder:
    """Captures the posts and stands in for the Win32 calls they need."""

    def __init__(self):
        self.posts = []

    def __enter__(self):
        self._patchers = [
            patch("ttbot.input.posted_input.ctypes.windll.user32.PostMessageW",
                  side_effect=lambda h, m, w, l: self.posts.append((h, m, w, l))),
            patch("ttbot.input.posted_input.ctypes.windll.user32.MapVirtualKeyW",
                  return_value=0x11),
            # client == screen - (10, 20), so the conversion is visible
            patch("ttbot.input.posted_input.win32gui.ScreenToClient",
                  side_effect=lambda h, p: (p[0] - 10, p[1] - 20)),
            patch("ttbot.input.posted_input.win32gui.ClientToScreen",
                  side_effect=lambda h, p: (p[0] + 10, p[1] + 20)),
            patch("ttbot.input.posted_input.time.sleep"),
        ]
        for p in self._patchers:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self._patchers:
            p.stop()

    def of(self, message):
        return [p for p in self.posts if p[1] == message]


def lparam_of(post):
    return post[3]


class PostedKeyTests(unittest.TestCase):
    def test_a_key_down_posts_wm_keydown_with_the_virtual_key(self):
        with PostedRecorder() as rec:
            PostedInput(HWND).key_down("up")
        (hwnd, message, wparam, _), = rec.posts
        self.assertEqual(hwnd, HWND)
        self.assertEqual(message, WM_KEYDOWN)
        self.assertEqual(wparam, win32con.VK_UP)

    def test_arrows_carry_the_extended_flag(self):
        """The arrows are the whole steering vocabulary; without KF_EXTENDED
        Panda3D's MapVirtualKey round trip is ambiguous."""
        with PostedRecorder() as rec:
            backend = PostedInput(HWND)
            backend.key_down("left")
            backend.key_down("ctrl")
        left, ctrl = rec.posts
        self.assertTrue(lparam_of(left) & (1 << 24))
        self.assertFalse(lparam_of(ctrl) & (1 << 24))

    def test_a_key_up_sets_the_was_down_and_transition_bits(self):
        with PostedRecorder() as rec:
            PostedInput(HWND).key_up("up")
        (_, message, _, lparam), = rec.posts
        self.assertEqual(message, WM_KEYUP)
        self.assertTrue(lparam & (1 << 30))
        self.assertTrue(lparam & (1 << 31))

    def test_a_repeat_is_marked_as_one(self):
        """KeyController re-sends a held key every tick; it should look like
        auto-repeat rather than a fresh press."""
        with PostedRecorder() as rec:
            backend = PostedInput(HWND)
            backend.key_down("up")
            backend.key_down("up", repeat=True)
        first, repeat = rec.posts
        self.assertFalse(lparam_of(first) & (1 << 30))
        self.assertTrue(lparam_of(repeat) & (1 << 30))

    def test_press_sends_a_down_then_an_up_and_reports_true(self):
        with PostedRecorder() as rec:
            self.assertTrue(PostedInput(HWND).press("f1"))
        self.assertEqual([p[1] for p in rec.posts], [WM_KEYDOWN, WM_KEYUP])
        self.assertEqual(rec.posts[0][2], win32con.VK_F1)

    def test_an_unknown_key_is_loud(self):
        """A silently dropped key on the driving path is a toon that stands
        still while every watchdog blames something else."""
        with PostedRecorder():
            with self.assertRaises(UnknownKey):
                PostedInput(HWND).key_down("hyperspace")

    def test_dry_run_posts_nothing(self):
        with PostedRecorder() as rec:
            backend = PostedInput(HWND, dry_run=True)
            backend.key_down("up")
            backend.press("f1")
            backend.click(5, 5)
        self.assertEqual(rec.posts, [])


class PostedMouseTests(unittest.TestCase):
    def test_a_click_moves_first_then_presses_and_releases(self):
        """Panda3D's mouse watcher takes its position from the message, so a
        DirectGUI region has to see the pointer arrive before the button."""
        with PostedRecorder() as rec:
            self.assertTrue(PostedInput(HWND).click(110, 220))
        kinds = [p[1] for p in rec.posts]
        self.assertEqual(kinds[-2:], [WM_LBUTTONDOWN, WM_LBUTTONUP])
        self.assertTrue(all(k == WM_MOUSEMOVE for k in kinds[:-2]))
        self.assertGreaterEqual(len(rec.of(WM_MOUSEMOVE)), 1)

    def test_screen_coordinates_are_converted_to_client(self):
        """Call sites keep passing what pyautogui wanted; the last step is the
        backend's, so nothing above had to change how it converts a frame
        point."""
        with PostedRecorder() as rec:
            PostedInput(HWND).click(110, 220)
        down, = rec.of(WM_LBUTTONDOWN)
        self.assertEqual(down[3] & 0xFFFF, 100)          # 110 - 10
        self.assertEqual((down[3] >> 16) & 0xFFFF, 200)  # 220 - 20

    def test_the_button_goes_down_with_mk_lbutton(self):
        with PostedRecorder() as rec:
            PostedInput(HWND).click(110, 220)
        down, = rec.of(WM_LBUTTONDOWN)
        up, = rec.of(WM_LBUTTONUP)
        self.assertEqual(down[2], MK_LBUTTON)
        self.assertEqual(up[2], 0)

    def test_the_drag_verbs_go_to_the_REAL_device(self):
        """The cast drag is the one gesture posting cannot do.

        Measured live in order: posted moves alone never move the game's
        pointer; posted moves with the button held are the same 0.000 no-op;
        and borrowing the real cursor while posting the buttons makes the mouse
        visibly move to Cast with no click landing, because genuine motion then
        interferes with the posted messages. Real motion and a real button have
        to arrive together, which only the device can do.
        """
        with PostedRecorder() as rec:
            backend = PostedInput(HWND)
            device = Mock()
            backend._device_backend = device
            backend.move_to(110, 220)
            rec.posts.clear()
            backend.mouse_down()
            backend.drag_move(150, 260)
            backend.mouse_up()

        self.assertEqual(rec.posts, [], "the drag must not post messages")
        device.mouse_down.assert_called_once()
        device.mouse_up.assert_called_once()
        device.move_to.assert_any_call(150, 260)

    def test_a_drag_restores_the_users_cursor_when_the_button_comes_up(self):
        """A cast is ~0.6 s of the mouse not being yours; it has to go back."""
        with PostedRecorder() as rec,                 patch("ttbot.input.posted_input.win32api.GetCursorPos",
                      return_value=(1234, 567)) as get_pos,                 patch("ttbot.input.posted_input.win32api.SetCursorPos") as set_pos:
            backend = PostedInput(HWND)
            backend._device_backend = Mock()
            backend.drag_move(150, 260)
            backend.drag_move(160, 270)
            backend.mouse_up()

        get_pos.assert_called_once()          # only the first borrow records it
        set_pos.assert_called_once_with((1234, 567))

    def test_position_reports_the_posted_pointer_in_screen_space(self):
        """Not the physical cursor: this backend never moves that one, and the
        game is following the pointer it only imagines."""
        with PostedRecorder():
            backend = PostedInput(HWND)
            backend.move_to(110, 220)
            self.assertEqual(backend.position(), (110, 220))


class ForegroundBackendTests(unittest.TestCase):
    def test_it_declares_that_it_needs_the_foreground(self):
        self.assertTrue(ForegroundInput().needs_foreground)

    def test_the_posted_backend_does_not(self):
        self.assertFalse(PostedInput(HWND).needs_foreground)

    def test_dry_run_touches_nothing(self):
        backend = ForegroundInput(dry_run=True)
        pg = Mock()
        backend._pg = lambda: pg
        backend.key_down("up")
        backend.click(1, 2)
        backend.move_to(3, 4)
        pg.keyDown.assert_not_called()
        pg.click.assert_not_called()
        pg.moveTo.assert_not_called()

    def test_the_global_pause_is_disabled(self):
        """PAUSE defaults to 0.1s AFTER every call, which on a 30 Hz loop is a
        third of the tick budget per keypress."""
        pg = Mock()
        with patch.dict("sys.modules", {"pyautogui": pg}):
            ForegroundInput()._pg()
        self.assertEqual(pg.PAUSE, 0)


class FactoryTests(unittest.TestCase):
    def tearDown(self):
        input_backends.reset()

    def test_posted_is_the_default(self):
        self.assertEqual(DEFAULT_BACKEND, "posted")
        self.assertIn("foreground", BACKENDS)

    def test_an_unknown_backend_fails_loudly(self):
        with self.assertRaises(ValueError):
            create_input("postmessage", HWND)

    def test_posted_needs_a_window(self):
        """Whole-desktop capture has no HWND to post at, and silently falling
        back to pyautogui would mean a run that thinks it is in the background
        and is not."""
        with self.assertRaises(ValueError):
            create_input("posted", None)

    def test_each_name_builds_its_own_class(self):
        self.assertIsInstance(create_input("posted", HWND), PostedInput)
        self.assertIsInstance(create_input("foreground", HWND), ForegroundInput)

    def test_current_falls_back_to_the_foreground_backend(self):
        """Every tool and test that never installs one must behave exactly as
        it did before this module existed."""
        input_backends.reset()
        self.assertIsInstance(input_backends.current(), ForegroundInput)

    def test_install_replaces_it_for_the_process(self):
        backend = PostedInput(HWND)
        input_backends.install(backend)
        self.assertIs(input_backends.current(), backend)


if __name__ == "__main__":
    unittest.main()


class DefaultBackendReachabilityTests(unittest.TestCase):
    """Every action layer must reach the backend with NOTHING injected.

    Live 2026-08-06: ``fishing_actions`` named ``input_backends`` without
    importing it, and the cast died with ``NameError`` the moment the toon
    reached the dock. Nothing caught it because every existing test of that
    class injects ``click_fn`` / ``move_fn`` / ``mouse_down_fn``, so the
    default path -- the only one a real run takes -- was never executed.
    """

    def tearDown(self):
        input_backends.reset()

    def _fake(self):
        from tests.fake_input import FakeInput

        backend = FakeInput()
        input_backends.install(backend)
        return backend

    def test_a_fishing_cast_drag_reaches_the_backend(self):
        from ttbot.fishing.fishing_actions import FishingActions

        backend = self._fake()
        actions = FishingActions(frame_size=(800, 600), offset=(0, 0),
                                 sleep_fn=lambda s: None, log=lambda *a: None)
        actions.cast_drag((400, 300), (380, 380))

        kinds = [event[0] for event in backend.events]
        self.assertIn("mouse_down", kinds)
        self.assertIn("drag", kinds)          # moves carry the held button
        self.assertIn("mouse_up", kinds)
        self.assertLess(kinds.index("mouse_down"), kinds.index("drag"))
        self.assertLess(kinds.index("drag"), kinds.index("mouse_up"))

    def test_a_fishing_click_reaches_the_backend(self):
        from ttbot.fishing.fishing_actions import FishingActions

        backend = self._fake()
        actions = FishingActions(frame_size=(800, 600), offset=(10, 20),
                                 sleep_fn=lambda s: None, log=lambda *a: None)
        actions.click_point((100, 200), "test")

        self.assertIn(("click", 110, 220), backend.events)

    def test_a_combat_click_reaches_the_backend(self):
        from ttbot.combat.combat_actions import CombatActions

        backend = self._fake()
        CombatActions(frame_size=(800, 600), offset=(10, 20),
                      click_delay=0.0, log=lambda *a: None).click_pass()

        self.assertEqual([e[0] for e in backend.events], ["click"])

    def test_a_book_click_reaches_the_backend(self):
        from ttbot.recovery.book_reset import BookResetActions, BOOK_TOGGLE_FRAC

        backend = self._fake()
        actions = BookResetActions(
            capture_fn=lambda: None, frame_size=(800, 600), offset=(10, 20),
            click_delay=0.0, sleep_fn=lambda s: None, log=lambda *a: None)
        actions._click(BOOK_TOGGLE_FRAC, "open book")

        self.assertEqual([e[0] for e in backend.events], ["click"])


class FishingGateTests(unittest.TestCase):
    """A fishing task is refused while input is posted.

    Refusing beats driving: the toon otherwise walks to the pond, casts twelve
    times at nothing and walks back, which reads as a working feature.
    """

    def tearDown(self):
        input_backends.reset()

    def test_posted_input_refuses_a_dock_task(self):
        from ttbot.mission.task_missions import (
            UnsupportedTaskError, _refuse_unverified_cast)

        input_backends.install(PostedInput(HWND))
        with self.assertRaises(UnsupportedTaskError) as caught:
            _refuse_unverified_cast()
        self.assertIn("--input-backend foreground", str(caught.exception))

    def test_the_foreground_backend_still_fishes(self):
        from ttbot.mission.task_missions import _refuse_unverified_cast

        input_backends.install(ForegroundInput())
        self.assertIsNone(_refuse_unverified_cast())
