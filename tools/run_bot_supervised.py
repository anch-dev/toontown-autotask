"""Run navigate_mission.py and put the game back when the SERVER drops it.

Overnight, the thing that ends an unattended run is not the bot: it is
Toontown deciding the connection broke.  The client then draws

    Your internet connection to the servers has been unexpectedly broken.
    Try to connect again?    [OK] [Cancel]

and waits forever -- and sometimes, a few minutes later, *Uh oh! ... failed to
reconnect*, whose OK quits the client to the launcher.  The bot handles this
correctly as far as it can -- ``--auto`` parks, because no task can be resolved
from a playground it cannot read -- but nothing gets the toon back, and a
parked bot is the rest of the night gone.  Both happened on 2026-08-05 inside
five minutes.

So: supervise.  Run the bot, watch the client every few seconds, and when it is
no longer in the world stop the bot (a dead client is no place to be pressing
keys), drive whatever screen is up back to a toon standing in a playground, and
start the bot again -- which IS the INIT, since there is no IPC into the
dashboard.

Three things about the detection, because a false positive here kills a healthy
run:

* it is about the SHAPE of a modal, not about which modal: a big cream box in
  the middle of a dark, washed-out screen with a blue OK disc low inside it,
  and the click goes to the disc that was found.  Keying on the backdrop was
  the first attempt and it was wrong -- the backdrop is the faded world, so the
  same dialog is dark green in one capture and dark grey in another;
* it is CONFIRMED over consecutive polls before anything is clicked;
* it was SWEPT over every frame in ``recordings/`` -- 25 888 of them -- and the
  only frames it claims are modals and pickers that really are there: 128
  disconnect frames, 801 frames of *Your Toon got sleepy and went to bed* (the
  AFK kick, in two earlier runs), and 2 toon pickers.  Nothing else.

The sleepy kick is worth naming, because it is the failure this is most likely
to meet: any time the bot stands down -- `--auto` parking, a preflight refusal,
a recovery giving up -- the toon stops moving, and a toon that stops moving is
eventually put to bed and dropped to the picker.  It draws the same modal, so
it takes the same route back.

``ensure_playable`` is a classifier LOOP rather than a script, because the
order of screens is the part no capture pins down: retry-dialog, failed-dialog,
launcher, title screen, picker, and a minute of black in between, in whatever
order the client feels like.  Every branch is idempotent.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def _make_dpi_aware() -> None:
    """Ask Windows for PHYSICAL pixels, or every rect here is a lie.

    On a 150% display an unaware process reads the game's 822x656 window as
    548x437, so the client crop is two thirds of the frame and every detector
    fails on a screen that is perfectly fine.  ``dxcam`` does this on import,
    which is why the bot never had to -- and why the first version of this
    file, which only imports PIL, silently measured the wrong window.
    """
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)   # per-monitor
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:                          # pragma: no cover - not Windows
        pass


_make_dpi_aware()

WINDOW_TITLE = "Toontown Rewritten"
# Client-area inset inside the window rect. Same numbers DXCamCapture uses.
BORDER_PX = 11
TITLEBAR_PX = 45
# Where the dialog's OK button and the toon card sit, as fractions of the
# 800x600 client -- measured on the live captures of 2026-08-05.
OK_BUTTON_FRAC = (0.4588, 0.6550)
# WHICH card, not just "a card".  The picker is a 3x2 grid and this clicked the
# MIDDLE of the top row, which is slot 2 -- so an unattended reconnect logged in
# as the wrong toon (live 2026-08-05: it picked King McDuck, a fresh toon still
# in the tutorial, and the bot spent the next lap driving a toon with no tasks,
# no gags and no book).  The bot's toon is **slot 1, top left**, and its card
# spans x 0.048-0.315 / y 0.137-0.500 of the 800x600 client, so this is its
# middle.  Change it if the toon moves slots; there is no way to read a name off
# the card cheaply enough to make this self-correcting.
TOON_CARD_FRAC = (0.1813, 0.3417)
LAUNCHER_TITLE = "Toontown Rewritten Launcher"
# The launcher's GO, as a fraction of ITS window (900x680 live).
GO_BUTTON_FRAC = (0.8733, 0.5588)
# The disconnect-modal rule (see dialog_ok_point, and the module docstring
# for the sweep). Fractions of the frame / of the frame width.
DIALOG_BOX_AREA = (0.06, 0.35)
DIALOG_BOX_WIDTH = (0.30, 0.80)
# Only DARKNESS. Saturation says nothing here: the same modal measured
# backdrop saturation 209.7 on the green capture and 7.1 on the grey one,
# because the backdrop is whatever the world behind it faded to.
DIALOG_BACKDROP_MAX_V = 100.0
DIALOG_CONFIRM_POLLS = 2
# How many blind key presses an unrecognised screen may get (see
# ensure_playable's "other" branch). The title screen needs one.
MAX_TITLE_KEYS = 2
# WHAT A PARKED BOT PRINTS, every tick, forever. This -- not the "auto:
# standing down" line that caused it -- is how a stand-down is recognised.
#
# The first version looked for the CAUSE in the tail of the log and it never
# fired once: a parked run keeps writing its per-tick status line, so nine
# minutes of standing still put 254 kB between the marker and the end of the
# file (measured, 2026-08-05, run bot-20260805-070452-002). Only the game's own
# AFK kick was recovering the run, by luck. A directive status is a STATE
# rather than a memory of an event, so it cannot scroll away.
STAND_DOWN_STATUS = (
    "IDLE - WAITING TO START",
)
# ...kept as a second channel for the stand-downs that happen to be recent, and
# for anything that parks without a per-tick status line.
STAND_DOWN_MARKERS = (
    "auto: standing down",
    "executor: task NOT acked",
    "Parking in IDLE:",
)
# How long a stand-down must PERSIST before the bot is restarted. Generous
# because IDLE is also a legitimate one-tick state between tasks; the test runs
# every poll and the clock resets the moment the run picks up again.
STAND_DOWN_GRACE_S = 420.0
# A bot run shorter than this counts as a crash rather than a lap, and the
# restart backs off (doubling from CRASH_BACKOFF_S up to MAX_CRASH_BACKOFF_S)
# instead of hammering. A healthy run resets it.
CRASH_LOOP_SECONDS = 60.0
CRASH_BACKOFF_S = 15.0
MAX_CRASH_BACKOFF_S = 120.0


def _win():
    import win32gui

    hwnd = win32gui.FindWindow(None, WINDOW_TITLE)
    return hwnd or None


def client_rect():
    """(left, top, right, bottom) of the game's client area on screen."""
    import win32gui

    hwnd = _win()
    if hwnd is None:
        return None
    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    return (left + BORDER_PX, top + TITLEBAR_PX,
            right - BORDER_PX, bottom - BORDER_PX)


def grab():
    """The client area as BGR, or None when the window is gone."""
    from PIL import ImageGrab

    rect = client_rect()
    if rect is None or rect[2] <= rect[0] or rect[3] <= rect[1]:
        return None
    shot = np.array(ImageGrab.grab(bbox=rect))
    if shot.size == 0:
        return None
    return shot[:, :, ::-1].copy()                 # RGB -> BGR


def dialog_ok_point(frame):
    """(fx, fy) of a disconnect modal's blue OK, or None if no modal is up.

    NOT keyed on the backdrop and NOT on which modal it is.  The first
    version had a rule per screen -- "green backdrop, OK+Cancel" for
    *Your internet connection ... has been unexpectedly broken* and "grey
    backdrop, one OK" for *Uh oh! ... failed to reconnect* -- and the
    backdrop turned out to be neither: it is the faded world behind the
    dialog, so the SAME modal was recorded on flat green (2026-08-05) and on
    flat dark grey (2026-08-04).  What every one of them does have is a big
    cream box in the middle of a dark, washed-out screen with a blue OK disc
    low inside it, so that is what is looked for, and the click goes to the
    disc that was actually found rather than to a remembered fraction.
    """
    if frame is None or frame.size == 0:
        return None
    fh, fw = frame.shape[:2]
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    cream = ((h > 20) & (h < 35) & (s > 40) & (s < 160)
             & (v > 200)).astype(np.uint8)
    count, _, stats, _ = cv.connectedComponentsWithStats(cream, 8)
    if count < 2:
        return None
    idx = 1 + int(np.argmax(stats[1:, cv.CC_STAT_AREA]))
    x, y, w, bh, area = (int(stats[idx, k]) for k in (
        cv.CC_STAT_LEFT, cv.CC_STAT_TOP, cv.CC_STAT_WIDTH,
        cv.CC_STAT_HEIGHT, cv.CC_STAT_AREA))
    if not (DIALOG_BOX_AREA[0] <= area / (fh * fw) <= DIALOG_BOX_AREA[1]):
        return None
    if not (DIALOG_BOX_WIDTH[0] <= w / fw <= DIALOG_BOX_WIDTH[1]):
        return None
    cx, cy = (x + w / 2) / fw, (y + bh / 2) / fh
    if not (0.3 < cx < 0.7 and 0.3 < cy < 0.7):
        return None
    # The backdrop: everything outside the box must be DARK. This is the whole
    # safety. Every cream UI the game draws in the world -- a task poster, the
    # gag shop's notepad, a dialogue balloon -- has a lit street behind it.
    outside = np.ones((fh, fw), bool)
    outside[y:y + bh, x:x + w] = False
    if v[outside].mean() > DIALOG_BACKDROP_MAX_V:
        return None
    blue = ((h > 100) & (h < 130) & (s > 90) & (v > 90)).astype(np.uint8)
    sub = blue[y:y + bh, x:x + w]
    n2, _, st2, cent2 = cv.connectedComponentsWithStats(sub, 8)
    best, best_area = None, 0
    for j in range(1, n2):
        a = int(st2[j, cv.CC_STAT_AREA])
        # Low in the box: the buttons sit under the text.
        if a < 60 or a > 4000 or cent2[j][1] < bh * 0.45:
            continue
        if a > best_area:
            best, best_area = cent2[j], a
    if best is None:
        return None
    return float((x + best[0]) / fw), float((y + best[1]) / fh)


def is_disconnect_dialog(frame) -> bool:
    """Any of the client's "you are not connected" modals."""
    return dialog_ok_point(frame) is not None


# The picker's 3x2 grid of cards, as fractions of the client, and the half-size
# of the box sampled at each centre.  Measured on all three real captures.
PICKER_CARD_CENTRES = tuple(
    (cx, cy) for cy in (0.34, 0.72) for cx in (0.18, 0.51, 0.83)
)
PICKER_CARD_HALF = (0.09, 0.09)
PICKER_MIN_CARD_SATURATION = 0.60
PICKER_MIN_BLUE = 0.30


def is_toon_picker(frame) -> bool:
    """"PICK A TOON TO PLAY": SIX saturated cards in a 3x2 grid, on blue.

    The first version asked whether the MIDDLE card of the top row was GREEN,
    which is a fact about one account's roster rather than about the picker --
    it happened to hold because that account's only toon sat in slot 2, and it
    would fail the day that slot emptied or the toon moved.  A reconnect that
    cannot recognise the picker ends the night, so it is asked structurally
    instead: every one of the six grid cells is a big saturated colour block
    (an occupied card or a "MAKE A TOON" placeholder, both), on the flat TTR
    blue sheet.

    Measured over all 137 806 recorded frames, the weakest of the six cells:
    the three real pickers on disk score **0.739 / 0.745 / 0.828** (blue 0.52)
    and every other frame scores **<= 0.43** -- the closest is a blue-tiled
    Cog HQ interior at 0.406.  The threshold sits in that gap.  (Two of those
    three "false positives" in the sweep turned out to BE pickers: one from a
    previous session's reconnect and one showing the PLAY THIS TOON rollover.)
    """
    if frame is None or frame.size == 0:
        return False
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    fh, fw = frame.shape[:2]
    saturated = (s > 120) & (v > 120)
    weakest = 1.0
    for cx, cy in PICKER_CARD_CENTRES:
        x0 = round((cx - PICKER_CARD_HALF[0]) * fw)
        x1 = round((cx + PICKER_CARD_HALF[0]) * fw)
        y0 = round((cy - PICKER_CARD_HALF[1]) * fh)
        y1 = round((cy + PICKER_CARD_HALF[1]) * fh)
        box = saturated[max(0, y0):y1, max(0, x0):x1]
        weakest = min(weakest, float(box.mean()) if box.size else 0.0)
        if weakest < PICKER_MIN_CARD_SATURATION:
            return False
    blue = ((h > 95) & (h < 115) & (s > 90) & (v > 90)).mean()
    return bool(blue > PICKER_MIN_BLUE)


def is_black(frame, threshold: float = 0.9) -> bool:
    if frame is None or frame.size == 0:
        return True
    return bool((frame.max(axis=-1) < 24).mean() > threshold)


def in_world(frame) -> bool:
    """Is the toon standing in the game? The Shticker book icon says so.

    Reusing ``book_reset.detect_book_icon`` rather than inventing a signal:
    it is the masked template the reset already trusts, it is drawn only in
    the world, and it is calibrated (0.926-1.0 real vs 0.882 worst fake).
    A missed icon only costs another poll.
    """
    if frame is None or frame.size == 0:
        return False
    try:
        from ttbot.recovery import book_reset

        return bool(book_reset.detect_book_icon(frame))
    except Exception:
        return False


def click_frac(frac_x: float, frac_y: float, *, log=print) -> bool:
    import pyautogui as pg
    import win32gui

    pg.FAILSAFE = False
    rect = client_rect()
    hwnd = _win()
    if rect is None or hwnd is None:
        return False
    try:
        win32gui.SetForegroundWindow(hwnd)
    except Exception as exc:
        log(f"supervisor: could not focus the game ({exc!r})")
    time.sleep(0.4)
    x = rect[0] + round(frac_x * (rect[2] - rect[0]))
    y = rect[1] + round(frac_y * (rect[3] - rect[1]))
    pg.click(x, y)
    return True


def _wait_for(predicate, timeout: float, poll: float = 1.0):
    """Poll ``predicate(frame)`` until true; returns the frame or None."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        frame = grab()
        if frame is not None and predicate(frame):
            return frame
        time.sleep(poll)
    return None


def launcher_hwnd():
    import win32gui

    hwnd = win32gui.FindWindow(None, LAUNCHER_TITLE)
    return hwnd or None


CRASH_DIALOG_TITLE = "Gadzooks!"


def dismiss_launcher_crash_dialog(log=print) -> bool:
    """Answer the launcher's "Toontown Rewritten crashed ... log in again?" box.

    A client that DIES rather than quitting -- a real crash, or the supervisor
    killing it -- leaves the launcher showing a native modal, and the modal sits
    on top of GO.  Clicking the remembered GO fraction then lands on a disabled
    window forever, which reads exactly like "the launcher is up and the client
    just will not start" (met by hand, 2026-08-05).

    It is a Win32 message box rather than anything drawn by the game, so it is
    answered the Win32 way: find the dialog by title, find its Yes button by
    text, and post the click to the button.  No mouse, no coordinates, nothing
    to re-measure if the launcher window moves.
    """
    import win32con
    import win32gui

    hwnd = win32gui.FindWindow(None, CRASH_DIALOG_TITLE)
    if not hwnd:
        return False
    found = []

    def _child(child, _param):
        try:
            text = win32gui.GetWindowText(child).replace("&", "").strip()
        except Exception:                          # pragma: no cover - defensive
            return True
        if text.lower() in ("yes", "ok"):
            found.append(child)
        return True

    try:
        win32gui.EnumChildWindows(hwnd, _child, None)
    except Exception as exc:                       # pragma: no cover - defensive
        log(f"supervisor: could not read the crash dialog ({exc!r})")
        return False
    if not found:
        log("supervisor: crash dialog is up but has no Yes button")
        return False
    win32gui.SendMessage(found[0], win32con.BM_CLICK, 0, 0)
    log("supervisor: answered the launcher's crash dialog (log in again)")
    return True


def click_launcher_go(log=print) -> bool:
    """The launcher's big red GO. Credentials are remembered by the client."""
    import pyautogui as pg
    import win32gui

    pg.FAILSAFE = False
    hwnd = launcher_hwnd()
    if hwnd is None:
        return False
    # Nothing can be clicked on the launcher while its own modal is up, and the
    # modal is what a killed client leaves behind.
    if dismiss_launcher_crash_dialog(log=log):
        time.sleep(3.0)
    rect = win32gui.GetWindowRect(hwnd)
    try:
        win32gui.SetForegroundWindow(hwnd)
    except Exception as exc:
        log(f"supervisor: could not focus the launcher ({exc!r})")
    time.sleep(0.6)
    x = rect[0] + round(GO_BUTTON_FRAC[0] * (rect[2] - rect[0]))
    y = rect[1] + round(GO_BUTTON_FRAC[1] * (rect[3] - rect[1]))
    pg.click(x, y)
    log("supervisor: clicked the launcher's GO")
    return True


def press_any_key(log=print) -> bool:
    import pyautogui as pg
    import win32gui

    pg.FAILSAFE = False
    hwnd = _win()
    if hwnd is None:
        return False
    try:
        win32gui.SetForegroundWindow(hwnd)
    except Exception:
        pass
    time.sleep(0.5)
    pg.press("space")
    return True


def classify(frame) -> str:
    """One word for what the client is showing (see ensure_playable)."""
    if frame is None:
        return "no-window"
    if in_world(frame):
        return "world"
    if is_disconnect_dialog(frame):
        return "dialog"
    if is_toon_picker(frame):
        return "picker"
    if is_black(frame):
        return "loading"
    return "other"


def ensure_playable(log=print, timeout: float = 420.0) -> bool:
    """Drive whatever is on screen back to a toon standing in the world.

    A CLASSIFIER LOOP, not a script: the client has at least two disconnect
    modals and they do different things (one retries, one quits to the
    launcher), the title screen appears only sometimes, and a relaunch adds a
    minute of black.  Every branch is idempotent, so an unexpected order costs
    a poll rather than the run -- which is the point, because the ORDER is the
    part no capture pins down.
    """
    deadline = time.time() + timeout
    last = None
    keys_sent = 0
    while time.time() < deadline:
        frame = grab()
        what = classify(frame)
        if what != last:
            log(f"supervisor: client shows {what}")
            last = what
        if what == "world":
            time.sleep(3.0)                        # let the HUD settle
            return True
        if what == "dialog":
            # Whichever modal it is: click the OK disc that was FOUND. One of
            # them retries the connection and one quits to the launcher, and
            # the loop copes with either because the launcher is a branch here
            # too.
            point = dialog_ok_point(frame) or OK_BUTTON_FRAC
            click_frac(*point, log=log)
            time.sleep(6.0)
        elif what == "picker":
            click_frac(*TOON_CARD_FRAC, log=log)
            time.sleep(8.0)
        elif what == "no-window":
            if launcher_hwnd() is not None:
                click_launcher_go(log=log)
                time.sleep(20.0)
            else:
                log("supervisor: no game AND no launcher - a human is needed")
                time.sleep(20.0)
        elif what == "other":
            # "PRESS ANY KEY TO ENTER" is what this is meant to be, and a
            # space bar clears it. But a SPARE space bar does NOT cost nothing,
            # which is what the first version assumed: pressed into the world
            # it is the jump key and it opens whatever the toon is standing on
            # -- live 2026-08-05 it opened the Toontown Party Planner, whose
            # panel hides the book icon, so `in_world` stayed false and the
            # loop pressed space at it for six minutes. Two presses is one more
            # than the title screen needs; after that, an unrecognised screen is
            # treated as PLAYABLE and handed back to the bot, which is a far
            # better judge of a world with a UI up than this loop is. If it
            # really is not playable, the main watch will see the modal again
            # and come back here.
            if keys_sent >= MAX_TITLE_KEYS:
                log("supervisor: unrecognised screen but the client is up -- "
                    "handing it to the bot")
                return True
            keys_sent += 1
            press_any_key(log=log)
            time.sleep(3.0)
        else:                                       # loading
            time.sleep(3.0)
    log(f"supervisor: gave up getting back in-world after {timeout:.0f}s")
    return False


class Bot:
    """The navigate_mission subprocess, with its stdout tee'd to a file."""

    def __init__(self, args: list[str], log_dir: Path, log=print) -> None:
        self.args = args
        self.log_dir = log_dir
        self.log = log
        self.proc: subprocess.Popen | None = None
        self.handle = None
        self._path: Path | None = None
        self.started_at = 0.0
        self.runs = 0

    def start(self) -> None:
        self.runs += 1
        self.log_dir.mkdir(parents=True, exist_ok=True)
        # Timestamped, because a supervisor that is itself restarted would
        # otherwise reopen bot-001.log and erase the run you wanted to read.
        self._path = self.log_dir / (
            f"bot-{time.strftime('%Y%m%d-%H%M%S')}-{self.runs:03d}.log"
        )
        path = self._path
        self.handle = open(path, "w", encoding="utf-8", errors="replace")
        # -u: an unbuffered child is the difference between a log you can
        # follow live and one that arrives when the process dies.
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "navigate_mission.py", *self.args],
            stdout=self.handle, stderr=subprocess.STDOUT,
        )
        self.started_at = time.time()
        self.log(f"supervisor: bot run {self.runs} started (log {path})")

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def tail(self, size: int = 6000) -> str:
        """The end of the current run's log, for the stand-down watch."""
        path = getattr(self, "_path", None)
        if path is None:
            return ""
        try:
            with open(path, "rb") as handle:
                handle.seek(0, 2)
                handle.seek(max(0, handle.tell() - size))
                return handle.read().decode("utf-8", "replace")
        except OSError:
            return ""

    def stood_down(self) -> bool:
        """Has the run stopped doing anything of its own accord?

        Two channels, because they fail in opposite directions. The per-tick
        STATUS is the reliable one -- a parked bot writes "IDLE - WAITING TO
        START" every tick and a driving one does not, so the last line of the
        log answers the question outright and nothing can push it out of view.
        The cause MARKERS are the fallback for a park that prints no status
        line at all; they only work while still near the end of the file, which
        is exactly the failure that made the first version of this dead code.
        """
        tail = self.tail()
        if not tail:
            return False
        lines = [line for line in tail.splitlines() if line.strip()]
        if lines and any(s in lines[-1] for s in STAND_DOWN_STATUS):
            return True
        return any(m in tail for m in STAND_DOWN_MARKERS)

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if self.handle is not None:
            self.handle.close()
            self.handle = None
        self.proc = None
        # RELEASE THE KEYS, and only once the bot is gone (it would press them
        # straight back). `terminate` is TerminateProcess on Windows: no
        # atexit, no KeyboardInterrupt, no `KeyController.stop()` -- so a bot
        # killed mid-drive leaves "up" (and maybe ctrl) held down at the OS
        # level, and the toon runs into scenery through the whole reconnect and
        # on into the next run. Releasing a key that was never held is free.
        try:
            import pyautogui as pg

            pg.FAILSAFE = False
            for key in ("up", "left", "right", "ctrl"):
                pg.keyUp(key)
        except Exception as exc:              # pragma: no cover - defensive
            self.log(f"supervisor: could not release the movement keys ({exc!r})")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the bot and reconnect the game when the server drops it."
    )
    parser.add_argument("--poll", type=float, default=5.0,
                        help="seconds between client checks (default 5)")
    parser.add_argument("--log-dir", default="runs/supervised",
                        help="where per-run bot logs are written")
    parser.add_argument("bot_args", nargs=argparse.REMAINDER,
                        help="arguments passed through to navigate_mission.py")
    args = parser.parse_args(argv)
    passthrough = [a for a in args.bot_args if a != "--"]

    def log(message: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    bot = Bot(passthrough, Path(args.log_dir), log=log)
    # Start from a KNOWN screen. A bot launched at a sleepy-kick modal spends
    # its whole INIT clicking a book that is not there and then parks.
    if classify(grab()) != "world":
        ensure_playable(log=log)
    bot.start()
    dialog_polls = 0
    stand_down_since = None
    crash_backoff = 0.0
    try:
        while True:
            time.sleep(args.poll)
            if not bot.alive():
                code = bot.proc.returncode if bot.proc else "?"
                ran_for = time.time() - bot.started_at
                log(f"supervisor: the bot exited ({code}) after "
                    f"{ran_for:.0f}s")
                bot.stop()
                stand_down_since = None
                # BACK OFF ON A CRASH LOOP, and fix the CLIENT first. Live
                # 2026-08-05: the game client closed itself, so every restart
                # died in `DXCamCapture` with "Window not found: Toontown
                # Rewritten" -- and the supervisor relaunched it every four
                # seconds, forever, learning nothing. A bot that cannot even
                # start is a client problem until proven otherwise, so hand the
                # screen to `ensure_playable` (which knows the launcher's GO
                # button) and slow down while it keeps failing.
                if ran_for < CRASH_LOOP_SECONDS:
                    crash_backoff = min(
                        MAX_CRASH_BACKOFF_S,
                        max(CRASH_BACKOFF_S, crash_backoff * 2),
                    )
                    log(f"supervisor: that was a crash loop - checking the "
                        f"client, then waiting {crash_backoff:.0f}s")
                    ensure_playable(log=log)
                    time.sleep(crash_backoff)
                else:
                    crash_backoff = 0.0
                    time.sleep(3.0)
                bot.start()
                continue
            frame = grab()
            dropped = (
                frame is None
                or is_disconnect_dialog(frame)
                or is_toon_picker(frame)
            )
            if not dropped:
                dialog_polls = 0
                # THE OTHER WAY A NIGHT ENDS: the bot is alive, the client is
                # fine, and the run has stood down -- `--auto` out of runnable
                # options, a task parked with a reason, the repeat guard
                # tripped. Nothing inside the process ever un-parks it, and a
                # parked toon is put to bed by the game anyway; restarting is
                # both the retry and the thing that keeps the toon awake.
                standing_down = bot.stood_down()
                if not standing_down:
                    stand_down_since = None
                elif stand_down_since is None:
                    stand_down_since = time.time()
                elif time.time() - stand_down_since >= STAND_DOWN_GRACE_S:
                    log(f"supervisor: the run has been stood down for "
                        f"{STAND_DOWN_GRACE_S / 60:.0f} min - restarting it")
                    stand_down_since = None
                    bot.stop()
                    if classify(grab()) != "world":
                        ensure_playable(log=log)
                    time.sleep(2.0)
                    bot.start()
                continue
            # CONFIRM before acting. A false positive here kills a healthy run,
            # and a second look costs one poll.
            dialog_polls += 1
            if dialog_polls < DIALOG_CONFIRM_POLLS:
                continue
            dialog_polls = 0
            stand_down_since = None
            log("supervisor: the client is not in the world - stopping the bot")
            # A dead client is no place to be pressing keys, and the bot owns
            # the mouse while it runs.
            bot.stop()
            if ensure_playable(log=log):
                bot.start()
            else:
                log("supervisor: could not get back in-world - waiting 60s")
                time.sleep(60.0)
    except KeyboardInterrupt:
        log("supervisor: interrupted - stopping the bot")
        bot.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
