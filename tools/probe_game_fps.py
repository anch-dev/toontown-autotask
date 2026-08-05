"""Measure the game's real present rate via desktop duplication timestamps.

PERF_HANDOFF.md section 4.5: the game's own frame rate is the one thing no
offline harness models. This counts distinct desktop-update timestamps whose
pixels changed inside the Toontown window region -- run it in a SECOND
terminal beside a live bot run (and again with the bot stopped) to see what
the bot costs the game.

Usage: probe_game_fps.py [seconds] [target_fps]

Interferes with nothing: read-only duplication, no clicks, no keys. Note it
opens its own duplication session; the absolute numbers include that
session's overhead, so always compare bot-running vs bot-stopped pairs
measured the same way rather than trusting a single absolute reading.
"""
import sys
import time

import numpy as np
import win32gui
import dxcam

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
TARGET = int(sys.argv[2]) if len(sys.argv) > 2 else 120

hwnd = win32gui.FindWindow(None, "Toontown Rewritten")
if not hwnd:
    raise SystemExit("game window not found")
left, top, right, bottom = win32gui.GetWindowRect(hwnd)
# skip borders/titlebar, clamp to the primary output
region = (
    max(0, left + 11),
    max(0, top + 45),
    min(2560, right - 11),
    min(1600, bottom - 11),
)
print(f"game region: {region}")

camera = dxcam.create(output_color="BGR")
camera.start(region=region, target_fps=TARGET, video_mode=False)
time.sleep(0.3)

seen = set()
changed = 0
last_sig = None
t_end = time.perf_counter() + SECONDS
while time.perf_counter() < t_end:
    latest = camera.get_latest_frame(copy=False, with_timestamp=True)
    if latest is None:
        continue
    pixels, ts = latest
    if ts in seen:
        time.sleep(0.001)
        continue
    seen.add(ts)
    # cheap change signature over a sparse pixel grid
    sig = pixels[::41, ::37].sum(dtype=np.int64)
    if last_sig is not None and sig != last_sig:
        changed += 1
    last_sig = sig

camera.stop()
print(
    f"{SECONDS:.0f}s: desktop updates touching the region: {len(seen)} "
    f"({len(seen) / SECONDS:.1f}/s) | frames where game pixels changed: "
    f"{changed} ({changed / SECONDS:.1f} fps)"
)
