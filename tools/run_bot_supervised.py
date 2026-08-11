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

THE THIRD WAY A NIGHT ENDS is a client that is still drawing the world and has
simply STOPPED SERVING IT.  No modal, no picker, no stand-down: the bot is
alive, the toon is where it was, and the FSM is in RESET waiting for a
Shticker book icon the frozen client is not drawing -- which is the one thing
that can never resolve, because the conditions that freeze the toon are the
conditions that hide the icon.  ``recordings/20260805-084029-flight`` spent
**3.98 hours** like that, 97% of its ticks in RESET, and only a restart could
have fixed it.  So the supervisor watches the pose too: see
:mod:`ttbot.recovery.world_freeze` for the rule and the numbers behind it, and
:class:`TelemetryTail` for where the poses come from.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ttbot import live_lock                       # noqa: E402
from ttbot.live_lock import guard                 # noqa: E402
from ttbot.recovery.world_freeze import (         # noqa: E402
    FREEZE_SECONDS,
    WorldFreezeWatch,
    sample_from_record,
)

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
# Where the launcher lives, so a supervisor that has closed it can put it back
# (see :func:`start_launcher`).  ``TTR_LAUNCHER`` overrides for an install
# somewhere else; the list is tried in order and the first that exists wins.
LAUNCHER_EXES = (
    r"C:\Program Files (x86)\Toontown Rewritten\Launcher.exe",
    r"C:\Program Files\Toontown Rewritten\Launcher.exe",
)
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
# WHERE THE POSES COME FROM. navigate_mission flight-records BY DEFAULT, one
# telemetry row per tick carrying position, heading and mission_state -- the
# exact stream `world_freeze` is written against and the exact stream the
# recordings are made of, so the shipped rule and its tests read the same
# thing. It announces the directory on stdout, which the supervisor already
# tees to the run's log, so there is nothing to pass and nothing to agree on.
RECORDING_LINE = re.compile(r"^(?:Flight r|R)ecording to (.+?) \(", re.M)
# The announcement lands during startup, well inside this.
LOG_HEAD_BYTES = 512_000
# A poll that finds more than this waiting has fallen behind something worse
# than telemetry; skip forward rather than parsing gigabytes on the watch
# thread. At ~1 kB/tick and 20-30 Hz an ordinary 5 s poll reads ~150 kB, so
# this is twenty minutes of arrears -- deliberately far more than the freeze
# threshold, because SKIPPING IS THROWING THE EVIDENCE AWAY and a cap tight
# enough to bite would silently reset the clock every time it did. It is
# affordable: 8 MB of real telemetry parses in ~80 ms, measured.
MAX_CATCHUP_BYTES = 64_000_000
# How long to let the client close politely before it is terminated. A frozen
# client is not processing messages, so this usually just expires.
CLIENT_CLOSE_WAIT_S = 8.0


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

    It is not anything drawn by the game, so it is answered the Win32 way:
    find the dialog by title, find its Yes button by text, and post the click
    to the button.  No mouse, no coordinates, nothing to re-measure if the
    launcher window moves.

    **IT IS A QT DIALOG, NOT A MESSAGE BOX, AND IT HAS NO BUTTON TO FIND**
    (2026-08-10, measured on the live dialog).  The comment above used to say
    "a Win32 message box"; it is class ``Qt5152QWindowIcon`` and
    ``EnumChildWindows`` returns **zero** children, because Qt PAINTS its
    buttons instead of giving each one an HWND.  So the button search can never
    succeed, and what it did instead was log ``crash dialog is up but has no
    Yes button`` and return False -- every poll, for the whole
    ``ensure_playable`` timeout, while the modal went on disabling GO.  Met
    live twice on 2026-08-10, the second time costing the full 420 s.

    The fallback is ``WM_CLOSE`` posted at the dialog, which does clear it.
    What it also does -- and this is the half that has to be handled rather
    than discovered -- is **take the launcher with it**: the dialog is OWNED by
    the launcher window, and after the post both HWNDs are gone.  So this
    reports success and :func:`ensure_playable` puts the launcher back
    (:func:`start_launcher`), which is why "no game AND no launcher" is no
    longer a dead end there.

    The button path is kept ahead of it and costs one enumeration: it is the
    right answer if TTR ever ships a native box, and unlike ``WM_CLOSE`` it
    does not cost a launcher restart.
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
        found = []
    if found:
        win32gui.SendMessage(found[0], win32con.BM_CLICK, 0, 0)
        log("supervisor: answered the launcher's crash dialog (log in again)")
        return True

    win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
    time.sleep(2.0)
    if win32gui.FindWindow(None, CRASH_DIALOG_TITLE):
        log("supervisor: the crash dialog ignored WM_CLOSE -- a human is needed")
        return False
    log("supervisor: closed the launcher's crash dialog (no button to click; "
        "Qt paints them)")
    return True


def launcher_exe() -> str | None:
    """The Launcher.exe to start, or None if this machine hides it somewhere."""
    for path in (os.environ.get("TTR_LAUNCHER"), *LAUNCHER_EXES):
        if path and os.path.isfile(path):
            return path
    return None


def start_launcher(log=print, timeout: float = 60.0) -> bool:
    """Start the launcher and wait for its window.

    Needed because the only way to clear the crash dialog closes the launcher
    too (:func:`dismiss_launcher_crash_dialog`), which used to leave
    :func:`ensure_playable` in its one branch with nothing to do -- "no game
    AND no launcher - a human is needed", polled every 20 s until the timeout.
    A supervisor that can kill the client but not start the thing that starts
    it is a supervisor that gives up on the failure it exists for.
    """
    exe = launcher_exe()
    if exe is None:
        log("supervisor: cannot find Launcher.exe (set TTR_LAUNCHER) - "
            "a human is needed")
        return False
    try:
        subprocess.Popen([exe], cwd=os.path.dirname(exe))
    except Exception as exc:                       # pragma: no cover - defensive
        log(f"supervisor: could not start the launcher ({exc!r})")
        return False
    log(f"supervisor: started {exe}")
    deadline = time.time() + timeout
    while time.time() < deadline:
        if launcher_hwnd() is not None:
            # The window exists well before it is ready to be clicked.
            time.sleep(5.0)
            return True
        time.sleep(1.0)
    log(f"supervisor: the launcher did not appear within {timeout:.0f}s")
    return False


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
    # **RE-FIND THE WINDOW AFTER DISMISSING, AND TOLERATE IT BEING GONE.**
    # Clearing the crash dialog is what CLOSES the launcher (the dialog owns
    # it), so the handle read above is stale by the time we get here -- live
    # 2026-08-10 this raised ``(1400, 'GetWindowRect', 'Invalid window
    # handle')`` straight out of ``ensure_playable``.  More generally a window
    # found is not a window still there: never carry an HWND across a sleep
    # without re-checking it.  Returning False lets the caller's next lap take
    # the "no launcher" branch, which starts one.
    hwnd = launcher_hwnd()
    if hwnd is None:
        return False
    try:
        rect = win32gui.GetWindowRect(hwnd)
    except Exception as exc:
        log(f"supervisor: the launcher window went away ({exc!r})")
        return False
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


def kill_client(log=print, wait: float = CLIENT_CLOSE_WAIT_S) -> bool:
    """Close the game, forcibly if it will not go.  Returns True if it is gone.

    Asked politely FIRST, because a client that is merely disconnected does
    quit on WM_CLOSE and leaves the launcher in a clean state.  A client that
    has stopped serving the world is usually not pumping messages either, so
    that expires and it is terminated -- which is what leaves the launcher's
    *Gadzooks! ... crashed ... log in again?* box on top of GO, and
    ``click_launcher_go`` already dismisses that before clicking.
    """
    import win32con
    import win32gui

    hwnd = _win()
    if hwnd is None:
        return True
    pid = None
    try:
        import win32process

        _thread, pid = win32process.GetWindowThreadProcessId(hwnd)
    except Exception as exc:                       # pragma: no cover - defensive
        log(f"supervisor: could not read the client's pid ({exc!r})")
    try:
        win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
    except Exception:                              # pragma: no cover - defensive
        pass
    deadline = time.time() + wait
    while time.time() < deadline:
        if _win() is None:
            log("supervisor: the client closed")
            return True
        time.sleep(0.5)
    if pid:
        log(f"supervisor: the client will not close - terminating pid {pid}")
        try:
            import win32api

            handle = win32api.OpenProcess(win32con.PROCESS_TERMINATE, 0, pid)
            win32api.TerminateProcess(handle, 1)
            win32api.CloseHandle(handle)
        except Exception as exc:                   # pragma: no cover - defensive
            log(f"supervisor: TerminateProcess failed ({exc!r}) - taskkill")
            subprocess.run(["taskkill", "/PID", str(pid), "/F"],
                           capture_output=True)
    for _ in range(20):
        if _win() is None:
            return True
        time.sleep(0.5)
    log("supervisor: the client window is STILL there after a kill")
    return False


class TelemetryTail:
    """The running bot's own per-tick telemetry, as poses, incrementally.

    The supervisor owns capture and could read the F1 panel itself, and that
    was the other option.  This is better for one reason that outweighs the
    rest: the freeze rule is TESTED against ``telemetry.jsonl`` from the
    recordings, so reading the same file live means the shipped watchdog and
    its regression suite consume byte-identical input.  It also brings
    ``mission_state`` -- which the panel cannot say and the rule cannot do
    without -- and costs no capture, no OCR and no second opinion that could
    disagree with the bot's own.

    The cost is a dependency on the run recording at all.  Flight recording is
    on by default in navigate_mission, so the ordinary case needs nothing; a
    run started with ``--no-flight-record`` simply has no freeze watchdog, and
    says so once.
    """

    def __init__(self, log=print) -> None:
        self.log = log
        self.directory: Path | None = None
        self._log_path: Path | None = None
        self._offset = 0
        self._buffer = ""
        self._gave_up = False

    def forget(self) -> None:
        """Start again from nothing (a new bot run, or after a restart)."""
        self.directory = None
        self._log_path = None
        self._offset = 0
        self._buffer = ""
        self._gave_up = False

    def _find_directory(self, bot: "Bot") -> Path | None:
        """Read the recording directory off the run's own console output."""
        path = getattr(bot, "_path", None)
        if path is None:
            return None
        try:
            with open(path, "rb") as handle:
                head = handle.read(LOG_HEAD_BYTES).decode("utf-8", "replace")
        except OSError:
            return None
        match = RECORDING_LINE.search(head)
        if match is None:
            # The announcement lands during startup; a log this long without
            # one means the run is not recording at all. Stop re-reading it.
            if len(head) >= LOG_HEAD_BYTES:
                self._gave_up = True
                self.log("supervisor: this run is not recording - the "
                         "frozen-world watchdog is off for it")
            return None
        directory = Path(match.group(1).strip())
        if not directory.is_absolute():
            directory = Path(__file__).resolve().parents[1] / directory
        return directory

    def samples(self, bot: "Bot"):
        """Every telemetry row written since the last call, as PoseSamples."""
        log_path = getattr(bot, "_path", None)
        if log_path != self._log_path:
            self.forget()
            self._log_path = log_path
        if self.directory is None:
            if self._gave_up:
                return []
            self.directory = self._find_directory(bot)
            if self.directory is None:
                return []
            self.log(f"supervisor: watching {self.directory / 'telemetry.jsonl'}"
                     " for a frozen world")
        path = self.directory / "telemetry.jsonl"
        try:
            size = path.stat().st_size
        except OSError:
            return []
        if size < self._offset:                    # rotated or truncated
            self._offset, self._buffer = 0, ""
        if size - self._offset > MAX_CATCHUP_BYTES:
            self.log("supervisor: telemetry ran far ahead - skipping forward")
            self._offset, self._buffer = size - MAX_CATCHUP_BYTES, ""
        try:
            with open(path, "rb") as handle:
                handle.seek(self._offset)
                chunk = handle.read()
        except OSError:
            return []
        self._offset += len(chunk)
        text = self._buffer + chunk.decode("utf-8", "replace")
        lines = text.split("\n")
        # The last piece is whatever the writer is mid-line on.
        self._buffer = lines.pop()
        out = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            sample = sample_from_record(record)
            if sample is not None:
                out.append(sample)
        return out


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
            elif dismiss_launcher_crash_dialog(log=log):
                # The dialog outlives its launcher: closing it is what took the
                # launcher away, so the next lap starts one.
                time.sleep(2.0)
            elif start_launcher(log=log):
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
        # **CHECK FOR A RIVAL EVERY TIME, NOT ONLY AT STARTUP** (2026-08-09).
        # ``guard()`` runs once, before the first ``ensure_playable``; a second
        # run started during the minutes this one spends between bot runs --
        # driving the launcher, waiting out a crash backoff -- is invisible to
        # it, and from then on two bots drive one toon and each reads the
        # other's steering as its own.  Live that day it happened twice.  This
        # is the cheap half of the fix (``live_lock.acquire`` is the other, and
        # it is the one that cannot be raced); the run is ABANDONED rather than
        # paused, because a supervisor that waits is a supervisor that will
        # start a third bot later.
        rivals = live_lock.running_bots()
        if rivals:
            pid, cmd = rivals[0]
            self.log(f"supervisor: REFUSING to start a bot -- pid {pid} is "
                     f"already driving: {cmd[:120]}")
            raise SystemExit(2)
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
    parser.add_argument("--freeze-seconds", type=float,
                        default=FREEZE_SECONDS,
                        help=("restart the client after this many seconds of "
                              "bit-identical pose, heading and mission state "
                              "in a driving state (0 disables; default "
                              "%(default)s)"))
    parser.add_argument("bot_args", nargs=argparse.REMAINDER,
                        help="arguments passed through to navigate_mission.py")
    args = parser.parse_args(argv)
    passthrough = [a for a in args.bot_args if a != "--"]

    # **THE SUPERVISOR TEES ITS OWN LINES TOO** (2026-08-09).  It already gives
    # the BOT a file, and its own commentary -- which bot run this is, why the
    # client was restarted, whether a stand-down was seen -- went to stdout
    # alone.  That is fine at a terminal and useless everywhere else: one
    # ``| tail`` swallowed ten minutes of a live run whole, because the pipe
    # buffers until the process ends and this process is meant not to end.
    # A file is also the only copy that survives the shell that launched it.
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    own_log = log_dir / f"supervisor-{time.strftime('%Y%m%d-%H%M%S')}.log"
    own_handle = open(own_log, "w", encoding="utf-8", errors="replace")

    def log(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        try:
            own_handle.write(line + "\n")
            own_handle.flush()
        except Exception:                     # pragma: no cover - defensive
            pass

    log(f"supervisor: logging to {own_log}")

    # One agent drives the client at a time (docs/LIVE_TESTING.md), and this
    # script is the loudest thing in the repo: it KILLS the client and drives
    # the launcher back in.  Checked before ensure_playable for that reason --
    # a relaunch under somebody else's run ends their session, not just ours.
    guard("run_bot_supervised.py " + " ".join(passthrough), log=log)

    bot = Bot(passthrough, Path(args.log_dir), log=log)
    # Start from a KNOWN screen. A bot launched at a sleepy-kick modal spends
    # its whole INIT clicking a book that is not there and then parks.
    if classify(grab()) != "world":
        ensure_playable(log=log)
    bot.start()
    dialog_polls = 0
    stand_down_since = None
    crash_backoff = 0.0
    tail = TelemetryTail(log=log)
    watch = (
        WorldFreezeWatch(freeze_seconds=args.freeze_seconds)
        if args.freeze_seconds > 0
        else None
    )
    if watch is None:
        log("supervisor: the frozen-world watchdog is off (--freeze-seconds 0)")
    freezes = 0

    def restart_everything(why: str) -> None:
        """Bot AND client, in that order.  The only escape from a dead world."""
        log(f"supervisor: {why} - restarting the bot and the client")
        bot.stop()
        kill_client(log=log)
        if watch is not None:
            watch.reset()
        tail.forget()
        time.sleep(3.0)
        if ensure_playable(log=log):
            bot.start()
        else:
            log("supervisor: could not get back in-world - waiting 60s")
            time.sleep(60.0)
            bot.start()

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
                if watch is not None:
                    watch.reset()
                tail.forget()
                # BACK OFF ON A CRASH LOOP, and fix the CLIENT first. Live
                # 2026-08-05: the game client closed itself, so every restart
                # died in `DXCamCapture` with "Window not found: Toontown
                # Rewritten" -- and the supervisor relaunched it every four
                # seconds, forever, learning nothing. A bot that cannot even
                # start is a client problem until proven otherwise, so hand the
                # screen to `ensure_playable` (which knows the launcher's GO
                # button) and slow down while it keeps failing.
                #
                # **EXIT CODE 0 IS NOT A CRASH**, and reading it as one costs
                # two minutes and a relogin (2026-08-09, live).  A bot that
                # refuses to START -- the dashboard-overlap pause, a preflight
                # REFUSE, an injected file that would not load -- closes its own
                # window and returns 0 within seconds, which this branch read as
                # "the client must be broken": ``ensure_playable`` then drove
                # the launcher, logged the toon back in and spent 94 s on a
                # client that had never stopped being playable, while the real
                # fault was still there for run 2 to hit.  A crash is a NON-ZERO
                # code (an unhandled traceback, or a capture that cannot find
                # the window), and only that buys the client check.  The BACKOFF
                # is kept either way: whatever it was, restarting instantly is
                # how a supervisor spins.
                if ran_for < CRASH_LOOP_SECONDS:
                    crash_backoff = min(
                        MAX_CRASH_BACKOFF_S,
                        max(CRASH_BACKOFF_S, crash_backoff * 2),
                    )
                    if code != 0:
                        log(f"supervisor: that was a crash loop - checking the "
                            f"client, then waiting {crash_backoff:.0f}s")
                        ensure_playable(log=log)
                    else:
                        log(f"supervisor: it exited CLEANLY after "
                            f"{ran_for:.0f}s, so the client is not the suspect "
                            f"- waiting {crash_backoff:.0f}s "
                            f"(check the bot log for why it stood down)")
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
                # THE WORLD ITSELF. Checked before the stand-down test because
                # they are disjoint -- a frozen run sits in RESET, never in
                # IDLE -- and because this one is the more expensive failure:
                # a stand-down wastes the rest of the night, a frozen world
                # wasted 3.98 hours in one sitting and would have gone on.
                if watch is not None:
                    verdict = watch.feed_all(tail.samples(bot))
                    if verdict.fire:
                        freezes += 1
                        stand_down_since = None
                        restart_everything(
                            f"the world has stopped ({verdict.describe()}; "
                            f"freeze {freezes} this session)")
                        continue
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
                    if watch is not None:
                        watch.reset()
                    tail.forget()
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
            if watch is not None:
                watch.reset()
            tail.forget()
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
