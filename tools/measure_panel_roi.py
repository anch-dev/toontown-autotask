"""Where is the F1 coordinate bubble, and does the calibrated ROI still see it?

FM-16's diagnostic. The shipped OCR window is a FIXED rectangle, but the panel
is a billboard over the toon's head: a shifted camera moves and rescales it,
and the symptom downstream is only ever "coordinates lost", which looks like an
OCR problem and is not one. This prints, per recording:

  * the bubble's paper box, so a shifted camera is visible as a number
    (measured 2026-08-04: normal (410, 60, 182, 178), shifted
    (406, 153, 112, 118));
  * how many coordinate rows the CALIBRATED ROI parses versus how many the
    same detector parses when pointed at the bubble it actually found.

A large gap between those two columns is the signature: the panel is legible
and the window is in the wrong place.

    .\\venv\\Scripts\\python.exe measure_panel_roi.py recordings\\<dir> [...]
    .\\venv\\Scripts\\python.exe measure_panel_roi.py --boxes recordings\\<dir>

Note the flight recorder writes JPEG-85 and these glyphs are ~9 px tall on a
shifted camera, so a recording UNDERSTATES what the live reader gets: the same
frame that reads four rows as PNG can read two, with a wrong digit, at q85.
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import cv2 as cv
import numpy as np

from ttbot.perception.coordinate_detector import CoordinateDetector, find_panel_candidates

CALIBRATED_ROI = (411, 78, 537, 175)
KEYS = ("x", "y", "z", "h")


def bubble_bbox(image: np.ndarray) -> tuple[int, int, int, int] | None:
    """The biggest coordinate-bubble-shaped white blob, or None."""
    boxes = find_panel_candidates(image)
    return boxes[0] if boxes else None


def frames_of(recording: Path) -> list[Path]:
    return sorted(recording.glob("rec_*.jpg")) + sorted(recording.glob("rec_*.png"))


def load(path: Path) -> np.ndarray | None:
    image = cv.imread(str(path))
    if image is None:
        return None
    if image.shape[:2] != (600, 800):
        image = cv.resize(image, (800, 600), interpolation=cv.INTER_AREA)
    return image


def rows(result) -> int:
    return sum(1 for key in KEYS if key in result.coordinates)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="+")
    parser.add_argument(
        "--boxes",
        action="store_true",
        help="also print the commonest bubble boxes (the camera fingerprint)",
    )
    args = parser.parse_args()
    detector = CoordinateDetector()
    for name in args.recordings:
        recording = Path(name)
        frames = frames_of(recording)
        fixed_rows = located_rows = fixed_ok = located_ok = missing = 0
        seen: collections.Counter = collections.Counter()
        for path in frames:
            image = load(path)
            if image is None:
                continue
            found = rows(detector.detect(image, CALIBRATED_ROI))
            fixed_rows += found
            fixed_ok += 1 if found >= 3 else 0
            box = bubble_bbox(image)
            if box is None:
                missing += 1
                continue
            seen[(box[0], box[1], box[2] - box[0], box[3] - box[1])] += 1
            found = rows(detector.detect(image, box))
            located_rows += found
            located_ok += 1 if found >= 3 else 0
        print(f"{recording.name}: {len(frames)} frames, {missing} with no bubble")
        print(f"  calibrated ROI: {fixed_rows:5d} rows, {fixed_ok:4d} frames with >=3")
        print(f"  located    ROI: {located_rows:5d} rows, {located_ok:4d} frames with >=3")
        if args.boxes:
            for box, count in seen.most_common(5):
                print(f"    box(x,y,w,h)={box} x{count}")


if __name__ == "__main__":
    main()
