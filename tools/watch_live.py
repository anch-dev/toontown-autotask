"""Watch a LIVE run and say, in one line, what state it is in.

    python -m tools.watch_live                     # newest recording, follow it
    python -m tools.watch_live --replay <dir>      # score a finished run offline

The problem this solves is not detection, it is NOTICING.  Every dead-client
incident of 2026-08-09 reported itself to the console as ordinary navigation
trouble -- ``no coordinate lock within 15s``, ``RESET has been unable to start
for 180s``, ``soft stall: 2.9 units moved in 15s`` -- while the screen was
black.  One run produced 6 752 telemetry ticks in ``seaweedstreet`` with no
world behind them.  A log line cannot be trusted to raise the alarm because it
looks identical whether the bot is wedged on a fence, blocked by a modal, or
driving a corpse; and a single ``tools.peek`` frame cannot separate a door
blackout from a dead client.  So this is a SIDECAR: it reads the run's own
``telemetry.jsonl`` and recorded frames -- no game imports, no second capture,
nothing to steal from the loop -- and prints ONE line per state change, which
is what a Monitor turns into a push notification within seconds.

The four states, and why each test is shaped the way it is:

``MODAL``
    A big pale box centred on a dark screen: the disconnect dialog, the sad
    dialog, the launcher's dialogs.  Checked FIRST because it explains every
    other symptom and is the only one with a cheap unambiguous signature.
``WORLD-DEAD``
    The bot is holding keys and the pose has not changed AND the scene is not
    changing.  **All three clauses are load-bearing.**  CLAUDE.md records the
    measured trap: scene-quiet alone is not a liveness test, because a blind
    bot RELEASES ITS KEYS and the world goes still for a reason that has
    nothing to do with the client -- blind-but-live frames median 0.22 against
    a frozen client's 0.11, which is nothing like a separation.  Conjoined
    with "and we are still pressing forward" it is decisive.
``WEDGED``
    Keys held, pose frozen, but the scene IS moving -- a toon pressed into a
    fence with the camera still swinging.  This is the ordinary case the stall
    watchdog already handles, so it is reported once and not escalated.
``BLIND``
    No real coordinate read for a while, with the world alive.  The panel is
    the bot's only sense of place, and this is the state that precedes most
    bad decisions.

Anything else is ``OK``, and OK is printed once on entry and then not again --
silence is the point.  A state that persists is re-announced every
``--repeat`` seconds so a Monitor cannot mistake a stuck run for a quiet one.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ttbot.paths import REPO_ROOT  # noqa: E402

RECORDINGS = os.path.join(REPO_ROOT, "recordings")

# A pose whose spread over the window is under this is "the same place".
# 3.0 is `StallDetector`'s own soft-stall floor, and it is the right number
# for the same reason: a wedge is not motionless, it SHUFFLES -- the unstick
# rounds move the toon several units and put it straight back.  At 1.0 the
# 68-second hedge-maze wedge of 20260809-222333 scored OK in every window.
STILL_UNITS = 3.0
# Consecutive-frame mean abs difference at 100x75 grey below which the scene
# is "not changing".  0.11 was measured on a frozen client, 0.22 on a live but
# blind one, so the line sits between them and the keys clause carries the
# rest.
SCENE_QUIET = 0.16
DRIVING_STATES = ("DRIVING", "ACQUIRING", "ENTERING TUNNEL", "TRANSITION",
                  "RECOVER STUCK", "RETURNING", "RESET")


def _rows(path: str, since_ms: float = 0.0) -> list[dict]:
    out = []
    try:
        with open(path, "r") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("t_ms", 0) > since_ms:
                    out.append(r)
    except OSError:
        pass
    return out


def _frames(rec: str, count: int) -> list[str]:
    fs = sorted(glob.glob(os.path.join(rec, "rec_*.jpg")))
    return fs[-count:]


def _scene_motion(rec: str) -> float | None:
    """Mean abs difference between the last two recorded frames."""
    fs = _frames(rec, 2)
    if len(fs) < 2:
        return None
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    a, b = (cv2.imread(f) for f in fs)
    if a is None or b is None:
        return None
    ga, gb = (cv2.cvtColor(cv2.resize(x, (100, 75)), cv2.COLOR_BGR2GRAY)
              .astype(float) for x in (a, b))
    return float(np.abs(ga - gb).mean())


def _is_modal(rec: str) -> bool:
    """A big pale box centred on a dark screen."""
    fs = _frames(rec, 1)
    if not fs:
        return False
    try:
        import cv2
    except ImportError:
        return False
    im = cv2.imread(fs[0])
    if im is None:
        return False
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    dark = float(((hsv[:, :, 2] < 70)).mean())
    h, w = im.shape[:2]
    mid = hsv[int(h * 0.3):int(h * 0.75), int(w * 0.2):int(w * 0.8)]
    pale = float(((mid[:, :, 1] < 80) & (mid[:, :, 2] > 190)).mean())
    return dark > 0.45 and pale > 0.20


def _frames_at(rec: str, at_ms: float) -> tuple[float | None, bool]:
    """(scene motion, modal) from the two recorded frames nearest ``at_ms``."""
    stamps = []
    for p in glob.glob(os.path.join(rec, "rec_*.jpg")):
        try:
            stamps.append((int(os.path.basename(p)[4:-4]), p))
        except ValueError:
            continue
    stamps.sort()
    upto = [p for t, p in stamps if t <= at_ms]
    if not upto:
        return None, False
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None, False
    im = cv2.imread(upto[-1])
    if im is None:
        return None, False
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h, w = im.shape[:2]
    mid = hsv[int(h * 0.3):int(h * 0.75), int(w * 0.2):int(w * 0.8)]
    modal = (float((hsv[:, :, 2] < 70).mean()) > 0.45
             and float(((mid[:, :, 1] < 80) & (mid[:, :, 2] > 190)).mean()) > 0.20)
    if len(upto) < 2:
        return None, modal
    prev = cv2.imread(upto[-2])
    if prev is None:
        return None, modal
    ga, gb = (cv2.cvtColor(cv2.resize(x, (100, 75)), cv2.COLOR_BGR2GRAY)
              .astype(float) for x in (prev, im))
    return float(np.abs(ga - gb).mean()), modal


def classify(rows: list[dict], motion: float | None, modal: bool) -> tuple[str, str]:
    """(state, one-line detail) from the last window of telemetry."""
    if modal:
        return "MODAL", "a dialog is up -- the run cannot see past it"
    if not rows:
        return "NO-DATA", "no telemetry in the window"
    last = rows[-1]
    state = last.get("mission_state") or "?"
    keys = last.get("keys") or {}
    holding = bool(keys.get("up") or keys.get("left") or keys.get("right"))
    poses = [r.get("position") for r in rows if r.get("position")]
    # "the SCREEN reported a pose", which is `ready` and NOT the dead-reckoning
    # bridge -- the bridge exists to report a pose while the panel is
    # unreadable, so counting it here would hide exactly the blindness this
    # is looking for.  (There is no `real_ready` field; the shape is
    # ready / lost / dead_reckoned / blind_seconds.)
    real = [r for r in rows
            if isinstance(r.get("fix"), dict)
            and r["fix"].get("ready") and not r["fix"].get("dead_reckoned")]
    span = 0.0
    if len(poses) >= 2:
        xs = [p[0] for p in poses]
        ys = [p[1] for p in poses]
        span = max(max(xs) - min(xs), max(ys) - min(ys))
    secs = (rows[-1]["t_ms"] - rows[0]["t_ms"]) / 1000.0

    if holding and span < STILL_UNITS and state in DRIVING_STATES:
        if motion is not None and motion < SCENE_QUIET:
            return ("WORLD-DEAD",
                    "keys held, pose frozen %.0fs AND the scene is still "
                    "(motion %.2f) -- the client is not serving the world"
                    % (secs, motion))
        return ("WEDGED",
                "keys held, pose frozen %.0fs at (%.1f, %.1f) in %s"
                % (secs, poses[-1][0], poses[-1][1], state))
    # A wedge is not always a freeze.  The hedge-maze episode of
    # 20260809-222333 shuffled 20 units back and forth for 68 seconds --
    # unstick frees the toon, the follower drives it into the same hedge, over
    # and over -- so window SPREAD never looked still and only the
    # gross-against-net shape gives it away.  This is the "circle in the
    # yellow trail" a storyboard shows at a glance and telemetry never does.
    if len(poses) >= 3 and state in DRIVING_STATES and secs > 8.0:
        gross = sum(abs(b[0] - a[0]) + abs(b[1] - a[1])
                    for a, b in zip(poses, poses[1:]))
        net = abs(poses[-1][0] - poses[0][0]) + abs(poses[-1][1] - poses[0][1])
        if gross > 25.0 and net < 6.0:
            return ("LOOPING",
                    "%.0f units walked, %.0f units of progress in %.0fs "
                    "near (%.1f, %.1f) -- driving at the same obstacle"
                    % (gross, net, secs, poses[-1][0], poses[-1][1]))
    if not real and state in DRIVING_STATES and secs > 8.0:
        return "BLIND", "no real coordinate read for %.0fs in %s" % (secs, state)
    return "OK", "%s, %.1f units of travel in %.0fs" % (state, span, secs)


def newest_recording() -> str | None:
    dirs = [d for d in glob.glob(os.path.join(RECORDINGS, "2026*"))
            if os.path.exists(os.path.join(d, "telemetry.jsonl"))]
    return max(dirs, key=os.path.getmtime) if dirs else None


def roll_sheet(rec: str, at_ms: float, span: int) -> str | None:
    """Render the last `span` seconds to a FIXED path.

    A peek shows an instant; the question is always about an interval, which
    is why one Read of this beats three peeks.  Rendered on state change (and
    on a slow timer) rather than continuously, because `watch_incident` takes
    seconds and there is nothing to look at while everything is fine.
    """
    out = os.path.join(rec, "watch", "live")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "tools.watch_incident", rec,
             "--around-ms", str(int(at_ms)), "--span", str(span), "--map"],
            cwd=REPO_ROOT, capture_output=True, timeout=300, text=True)
        made = sorted(glob.glob(os.path.join(
            rec, "watch", "around-%dms" % int(at_ms), "sheet_*.jpg")))
        if not made:
            return None
        os.makedirs(out, exist_ok=True)
        import shutil
        dest = os.path.join(out, "latest.jpg")
        shutil.copyfile(made[-1], dest)
        return dest
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", default=None)
    ap.add_argument("--replay", default=None,
                    help="score a finished recording instead of following one")
    ap.add_argument("--window", type=float, default=15.0,
                    help="seconds of telemetry each verdict is based on")
    ap.add_argument("--poll", type=float, default=3.0)
    ap.add_argument("--repeat", type=float, default=60.0,
                    help="re-announce a persisting non-OK state this often")
    ap.add_argument("--span", type=int, default=60,
                    help="seconds of run the rolling sheet covers")
    ap.add_argument("--no-sheet", action="store_true")
    args = ap.parse_args()

    rec = args.replay or args.recording or newest_recording()
    if not rec:
        print("watch: no recording to follow", flush=True)
        return 1
    print("watch: following %s" % os.path.basename(rec), flush=True)

    if args.replay:
        rows = _rows(os.path.join(rec, "telemetry.jsonl"))
        if not rows:
            print("watch: no telemetry", flush=True)
            return 1
        t0, tend = rows[0]["t_ms"], rows[-1]["t_ms"]
        last = None
        step = args.window * 1000.0
        at = t0 + step
        while at <= tend:
            win = [r for r in rows if at - step < r.get("t_ms", 0) <= at]
            # Replay must look at the FRAMES too, or WORLD-DEAD is
            # unreachable offline and the one classifier that matters most
            # can never be validated against a run known to be dead.
            motion, modal = _frames_at(rec, at)
            state, detail = classify(win, motion, modal)
            if state != last:
                print("watch: %-11s +%.0fs  %s"
                      % (state, (at - t0) / 1000.0, detail), flush=True)
                last = state
            at += step
        return 0

    telemetry = os.path.join(rec, "telemetry.jsonl")
    last_state, last_said = None, 0.0
    while True:
        rows = _rows(telemetry)
        if rows:
            now_ms = rows[-1]["t_ms"]
            win = [r for r in rows
                   if r.get("t_ms", 0) > now_ms - args.window * 1000.0]
            modal = _is_modal(rec)
            motion = None if modal else _scene_motion(rec)
            state, detail = classify(win, motion, modal)
            changed = state != last_state
            stale = (state != "OK"
                     and time.time() - last_said > args.repeat)
            if changed or stale:
                line = "watch: %s -- %s" % (state, detail)
                if state != "OK" and not args.no_sheet:
                    sheet = roll_sheet(rec, now_ms, args.span)
                    if sheet:
                        line += "  |  last %ds: %s" % (args.span, sheet)
                print(line, flush=True)
                last_state, last_said = state, time.time()
        time.sleep(args.poll)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
