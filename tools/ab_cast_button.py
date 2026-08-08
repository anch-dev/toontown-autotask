"""Score `detect_cast_button` over every recorded fishing dock frame.

The Cast disc is the fishing UI's presence test AND the point every cast is
pressed at, so getting it wrong does not look like a reader failure -- it looks
like a bot that fishes for twenty minutes and catches nothing.  That is exactly
what happened: with a toon whose arms and shoes are salmon, the disc merged
with the arm crossing it, the shape gates rejected the merged blob, and the
toon's SHOE won the search band on 283 of 1 998 recorded dock frames across
three live sessions (2026-08-06 and 2026-08-08).  Nothing in the run said so.

So this harness exists for the same reason `ab_coordinate_detector` does: the
question "which point does the reader return" has a right answer that can be
scored offline, over frames the bot itself recorded, against the sessions that
worked as well as the ones that did not.

    .\\venv\\Scripts\\python.exe -m tools.ab_cast_button
    .\\venv\\Scripts\\python.exe -m tools.ab_cast_button --negatives 4000

**The truth is a POSITION, and it is the same one everywhere.**  The disc is
drawn on the screen rather than on the avatar: (399.6, 440.1) on the reference
captures, (399.8-400.7, 439.9-441.0) over one session's 386 dock frames, and
the same point again on later sessions with a different toon.  A frame is
scored ON-DISC when the reader lands within :data:`TOLERANCE` of it, WRONG when
it returns something else, and NONE when it abstains -- and an abstention is
not a failure here: the disc renders GREEN under a held mouse, so every frame
the bot captured mid-drag legitimately has no red disc on it.  What must be 0
is WRONG, because a wrong point is a drag from somewhere that is not the Cast
button and there is no channel that reports it.

``--old`` re-runs the pre-2026-08-08 rule (the wide band, one saturation floor)
beside the shipped one, which is what makes a number here a comparison rather
than a reading.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2 as cv
import numpy as np

from ttbot.fishing import fishing_vision as fv
from ttbot.paths import REPO_ROOT, REFERENCE_UI

#: Where the disc is, in the 800x600 reference frame, and how far off the
#: reader may land before the drag would miss it.  A cast presses this point;
#: the disc itself is 27 px across.
TRUTH = (400.0, 440.0)
TOLERANCE = 12.0

#: The rule this replaced: the band that admitted the toon's shoe, and the
#: single saturation floor that let a red arm merge into the disc.
OLD_SEARCH_FRAC = (0.35, 0.60, 0.65, 0.87)


def _dock_frames(recording: str) -> List[str]:
    """Every frame the run spent in the executor's FISHING phase.

    Taken from the recording's own event stream rather than by looking for a
    disc, which would be scoring the reader against itself.
    """
    events = os.path.join(recording, "events.jsonl")
    if not os.path.isfile(events):
        return []
    spans: List[Tuple[float, float]] = []
    start: Optional[float] = None
    last = 0.0
    with open(events, encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            last = row.get("t_ms", last)
            if row.get("kind") != "executor":
                continue
            phase = (row.get("data") or {}).get("phase")
            if phase == "FISHING" and start is None:
                start = row["t_ms"]
            elif phase != "FISHING" and start is not None:
                spans.append((start, row["t_ms"]))
                start = None
    if start is not None:
        spans.append((start, last))
    if not spans:
        return []
    out = []
    for path in sorted(glob.glob(os.path.join(recording, "rec_*.jpg"))):
        stamp = re.search(r"rec_(\d+)", os.path.basename(path))
        if stamp and any(a <= int(stamp.group(1)) <= b for a, b in spans):
            out.append(path)
    return out


def _detect_old(frame: np.ndarray) -> Optional[Tuple[int, int]]:
    """`detect_cast_button` as it stood before 2026-08-08.

    Reproduced here rather than kept behind a flag in the module: it is a
    baseline for a measurement, not a mode anyone should be able to run.
    """
    if not fv._usable(frame):
        return None
    x0, y0, x1, y1 = fv._box(frame, OLD_SEARCH_FRAC)
    if x1 <= x0 or y1 <= y0:
        return None
    frame_area = float(frame.shape[0] * frame.shape[1])
    dialogues = [p for p in fv._panels(frame)
                 if p[2] * p[3] >= fv.CAST_PANEL_MIN_AREA_FRAC * frame_area]
    hsv = fv._hsv(frame[y0:y1, x0:x1])
    n, _labels, stats, centroids = cv.connectedComponentsWithStats(
        fv._red_mask(hsv, fv.CAST_MIN_SAT))
    best = None
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not (fv.CAST_AREA_FRAC[0] * frame_area <= area
                <= fv.CAST_AREA_FRAC[1] * frame_area):
            continue
        if h <= 0 or not fv.CAST_ASPECT[0] <= w / h <= fv.CAST_ASPECT[1]:
            continue
        if area / float(w * h) < fv.CAST_MIN_FILL:
            continue
        cx = int(round(centroids[i][0])) + x0
        cy = int(round(centroids[i][1])) + y0
        if any(px <= cx <= px + pw and py <= cy <= py + ph
               for px, py, pw, ph, _ in dialogues):
            continue
        if best is None or area > best[0]:
            best = (float(area), (cx, cy))
    return None if best is None else best[1]


READERS = {"shipped": fv.detect_cast_button, "old": _detect_old}


def _score(files: Sequence[str], readers: Iterable[str]) -> dict:
    tally = {name: [0, 0, 0] for name in readers}     # on-disc, wrong, none
    for path in files:
        frame = cv.imread(str(path))
        if frame is None:
            continue
        scale = frame.shape[1] / 800.0
        tx, ty = TRUTH[0] * scale, TRUTH[1] * (frame.shape[0] / 600.0)
        for name in tally:
            point = READERS[name](frame)
            if point is None:
                tally[name][2] += 1
            elif math.hypot(point[0] - tx, point[1] - ty) <= TOLERANCE * scale:
                tally[name][0] += 1
            else:
                tally[name][1] += 1
    return tally


def _report(label: str, count: int, tally: dict, *, positives: bool) -> None:
    print(f"-- {label}: {count} frames")
    for name, (hit, wrong, none) in tally.items():
        if positives:
            print(f"   {name:8s} on-disc {hit:5d}   WRONG {wrong:5d}   "
                  f"none {none:5d}")
        else:
            rate = 100.0 * (hit + wrong) / max(1, count)
            print(f"   {name:8s} reported a disc {hit + wrong:5d}   "
                  f"({rate:5.2f}% false positives)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", default=str(REPO_ROOT / "recordings"))
    parser.add_argument("--negatives", type=int, default=2000,
                        help="how many non-fishing frames to sweep for false "
                             "positives (0 to skip)")
    parser.add_argument("--stride", type=int, default=3,
                        help="take every Nth dock frame")
    parser.add_argument("--readers", default="shipped,old")
    args = parser.parse_args()
    readers = [r for r in args.readers.split(",") if r in READERS]

    refs = sorted(glob.glob(str(REFERENCE_UI / "fishing" / "*.png")))
    if refs:
        _report("reference captures", len(refs), _score(refs, readers),
                positives=True)

    total = {name: [0, 0, 0] for name in readers}
    fished = set()
    for recording in sorted(glob.glob(os.path.join(args.recordings,
                                                   "*-flight"))):
        frames = _dock_frames(recording)[::max(1, args.stride)]
        if not frames:
            continue
        fished.add(os.path.basename(recording))
        tally = _score(frames, readers)
        _report(os.path.basename(recording), len(frames), tally,
                positives=True)
        for name, row in tally.items():
            for i in range(3):
                total[name][i] += row[i]
    if fished:
        print("-- every dock frame")
        for name, (hit, wrong, none) in total.items():
            print(f"   {name:8s} on-disc {hit:5d}   WRONG {wrong:5d}   "
                  f"none {none:5d}")

    if args.negatives > 0:
        pool: List[str] = []
        for recording in sorted(glob.glob(os.path.join(args.recordings,
                                                       "*-flight"))):
            if os.path.basename(recording) in fished:
                continue          # a fishing run has dock frames all through it
            pool += sorted(glob.glob(os.path.join(recording, "rec_*.jpg")))
        random.seed(7)            # a fixed sample, so two runs compare
        random.shuffle(pool)
        pool = pool[:args.negatives]
        if pool:
            _report("frames from runs that never fished", len(pool),
                    _score(pool, readers), positives=False)


if __name__ == "__main__":
    main()
