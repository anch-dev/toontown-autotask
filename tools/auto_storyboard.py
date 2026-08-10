"""Generate the watch storyboard for any recording that has not got one.

Wired to a Claude Code hook (async, non-blocking) so that a run which has
finished is storyboarded without anyone remembering to ask.  The failure it
exists to prevent is scoring a run off ``telemetry.jsonl`` alone: the frames
are the ground truth, and a verdict published from telemetry that no one
looked at is how "6 traverses climbed" gets reported for traverses that never
touched a ramp.

    python -m tools.auto_storyboard [--all] [--max N]

Rules, each of which is a way this could go wrong unattended:

* **A recording still being written is skipped.**  ``QUIET_S`` of no new
  frames means the bot has stopped adding to it; storyboarding a live run
  produces a sheet that is out of date the moment it is written, and doubles
  the disk churn while the loop is trying to hit 30 fps.
* **One recording per invocation** by default.  A big run takes minutes and
  this runs off a tool hook; the next invocation picks up the next one, so a
  backlog drains over a few tool calls instead of stalling one.
* **A lock file makes it single-flight.**  The hook fires on every Bash call,
  which is far faster than a storyboard takes to render.
* **It never fails loudly.**  Exit 0 whatever happens: a hook that breaks the
  session because matplotlib hiccuped is worse than a missing sheet.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time

# A recording directory is `YYYYMMDD-HHMMSS[-flight]`.
RUN_NAME = re.compile(r"^\d{8}-\d{6}")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORDINGS = os.path.join(ROOT, "recordings")
LOCK = os.path.join(RECORDINGS, ".auto_storyboard.lock")
QUIET_S = 90.0
LOCK_STALE_S = 1800.0
# Only runs from the last day are storyboarded automatically.  The corpus is
# 300+ recordings deep and the hook fires on every tool call: draining the
# whole history in the background would grind the machine for hours to
# produce sheets nobody is about to read.  `--all` is the way to go back.
RECENT_S = 24 * 3600.0


def _python() -> str:
    venv = os.path.join(ROOT, "venv", "Scripts", "python.exe")
    return venv if os.path.exists(venv) else sys.executable


def pending(limit: int, recent_only: bool = True) -> list[str]:
    """Recordings with telemetry, no storyboard, and no recent frames."""
    if not os.path.isdir(RECORDINGS):
        return []
    now = time.time()
    out = []
    for name in sorted(os.listdir(RECORDINGS)):
        path = os.path.join(RECORDINGS, name)
        if not os.path.isdir(path):
            continue
        # Only real runs.  `ab_*` and friends are harness output directories
        # that happen to carry telemetry; a storyboard of one means nothing.
        if not RUN_NAME.match(name):
            continue
        telemetry = os.path.join(path, "telemetry.jsonl")
        if not os.path.exists(telemetry):
            continue
        if os.path.exists(os.path.join(path, "watch", "storyboard", "run.md")):
            continue
        age = now - os.path.getmtime(telemetry)
        if age < QUIET_S:
            continue          # still recording
        if recent_only and age > RECENT_S:
            continue          # history; use --all
        out.append(name)
        if len(out) >= limit:
            break
    return out


def take_lock() -> bool:
    try:
        if os.path.exists(LOCK):
            if time.time() - os.path.getmtime(LOCK) < LOCK_STALE_S:
                return False
            os.remove(LOCK)
        with open(LOCK, "w") as fh:
            fh.write(str(os.getpid()))
        return True
    except OSError:
        return False


def drop_lock() -> None:
    try:
        os.remove(LOCK)
    except OSError:
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="drain the whole backlog rather than one recording")
    ap.add_argument("--max", type=int, default=1)
    ap.add_argument("--list", action="store_true",
                    help="print what is pending and exit")
    args = ap.parse_args()

    # --list reports the whole backlog; the work path takes one at a time.
    limit = 10_000 if (args.all or args.list) else max(1, args.max)
    todo = pending(limit, recent_only=not args.all)
    if args.list:
        print("\n".join(todo) if todo else "(nothing pending)")
        return 0
    if not todo or not take_lock():
        return 0
    try:
        for name in todo:
            subprocess.run(
                [_python(), "-m", "tools.watch_incident",
                 os.path.join("recordings", name), "--storyboard"],
                cwd=ROOT, capture_output=True, timeout=900,
            )
            print("storyboarded %s" % name)
    except Exception as exc:                     # never break the session
        print("auto_storyboard: %s" % exc, file=sys.stderr)
    finally:
        drop_lock()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        sys.exit(0)
