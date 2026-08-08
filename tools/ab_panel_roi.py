"""A/B where the reader LOOKS for the coordinate bubble, offline.

    python -m tools.ab_panel_roi replay [recordings/... ...]
    python -m tools.ab_panel_roi sheet recordings/<dir> --out sheet.png

``replay`` walks each recording's frames in time order and drives three ways
of choosing the ROI over exactly the same pixels:

``fixed``     the calibrated rectangle out of ``filters.json`` and nothing
              else -- the fast path every tick takes today.
``search``    the calibrated rectangle, plus ``find_panel_candidates`` on
              every frame the rectangle fails.  This is the SHIPPED rescue
              with its cost removed: live it needs ten consecutive misses and
              then runs at most once a second, so the real thing is strictly
              worse than what is measured here.
``track``     :class:`~ttbot.perception.panel_locator.PanelLocator` -- refit
              the bubble around where it was last frame, scan when that
              fails, and fall back to the calibrated rectangle.

Two numbers decide it and they are not the same question.  **pose** counts
frames delivering x, y and h together, which is what ``CoordinateSmoother``
turns into a position a quarter of a second later; rows parsed on their own
is not that.  **jumps** counts consecutive readings that move the toon further
than it could possibly have walked, which is the only correctness signal
available without hand-reading every frame: a method that reads more rows AND
jumps more has bought its recall with wrong poses, so read both columns or
neither.

The test is :mod:`ttbot.perception.dead_reckoning`'s own -- ``8 units +
3 x 20.5 units/s x elapsed`` -- and the corrections around it matter as much
as the rule.  The ring recorder keeps roughly one frame a second but DROPS
them under load, so consecutive frames can be eight seconds apart and a fixed
distance threshold calls an ordinary walk a teleport.  A pair that straddles a
ZONE CHANGE is two different coordinate frames, where a 452-unit "jump" is the
street ending and the interior beginning.  And the recording's own zone label
LAGS the toon through a door, so the telemetry alone does not catch those --
hence ``JUMP_MAX_GAP_S``.  Without all three the column is mostly noise: over
the ``--no-tab`` recordings a flat 60-unit rule reports jumps of which the
large majority are one artefact or the other, and what survives is one real
misread that every method makes on the CALIBRATED window.

Frames whose recording never localised at all (a fresh boot, a book left open)
contribute nothing to either column, which is why the totals are per-recording
and printed that way.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from ttbot.paths import REPO_ROOT
from ttbot.perception.coordinate_detector import (
    COORD_DETECTOR_PROFILES,
    DEFAULT_COORD_PROFILE,
    detector_for_profile,
    find_panel_candidates,
)
from ttbot.perception.panel_locator import PanelLocator

RECORDINGS = REPO_ROOT / "recordings"
FRAME_SIZE = (800, 600)
KEYS = ("x", "y", "z", "h")
# The calibrated window, hard-coded rather than read through FilterApplier so
# this tool has no dependency on a live filter config.
DEFAULT_ROI = (411, 78, 537, 175)
METHODS = ("fixed", "search", "track")


def _load(path: Path) -> np.ndarray | None:
    image = cv.imread(str(path), cv.IMREAD_COLOR)
    if image is None:
        return None
    if image.shape[:2] != (FRAME_SIZE[1], FRAME_SIZE[0]):
        image = cv.resize(image, FRAME_SIZE, interpolation=cv.INTER_AREA)
    return image


def _stamp(path: Path) -> int:
    """The frame's capture time in ms -- the recorder names files with it."""
    try:
        return int(path.stem.split("_")[1])
    except (IndexError, ValueError):
        return 0


def _frames(directory: Path) -> list[Path]:
    """The recording's frames, in the order they were captured."""
    return sorted(directory.glob("rec_*.jpg"), key=_stamp)


def _zones(directory: Path) -> dict[str, str]:
    """frame name -> the coordinate frame it was read in.

    A pair of readings either side of a zone change is two different origins,
    so the distance between them is not a distance at all.
    """
    telemetry = directory / "telemetry.jsonl"
    if not telemetry.is_file():
        return {}
    out: dict[str, str] = {}
    with telemetry.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            frame = row.get("frame")
            if frame:
                out[frame] = str(row.get("graph_name"))
    return out


# The reckoner's teleport rule, which is the bot's own answer to "could the
# toon have got there": 20.5 units/s measured, x3 for camera-relative sprints
# and sampling slop, plus a fixed 8 for read noise at a standstill.
WALK_UNITS_PER_SECOND = 20.5
JUMP_SLACK_UNITS = 8.0

# Pairs further apart than this in TIME are not judged at all, and the reason
# is not the distance budget -- it is that `graph_name` LAGS.  The recording's
# own zone label is the planner's leg, which is still the street for a second
# or two after the toon has walked through a door, so a door crossing looks
# like one zone with a 450-unit step in it.  The recorder also drops frames
# hardest during exactly those loading screens, which is what makes the gap a
# usable proxy: over the eight `--no-tab` recordings every surviving
# door-crossing pair sits at 3.1-6.2 s and the one genuine misread (a sign
# flip, `-147.310` read as `47.310` on the calibrated window) at 0.09 s.
JUMP_MAX_GAP_S = 2.5


def _too_far(here, there, seconds: float) -> bool:
    if seconds > JUMP_MAX_GAP_S:
        return False
    moved = float(np.hypot(here[0] - there[0], here[1] - there[1]))
    return moved > JUMP_SLACK_UNITS + 3.0 * WALK_UNITS_PER_SECOND * max(
        seconds, 0.0
    )


class Track:
    """`track`, and it is the SHIPPED reader rather than a copy of it.

    This used to be a re-implementation of `CoordinateReader`'s locator path,
    which is the classic way to measure one thing and ship another -- the
    reader learned to HOLD a tracked box whose values were refused, and the
    copy went on flip-flopping back to the calibrated window, so the harness
    could not have seen the change it was built to measure.  Driving the real
    class costs one fake clock.

    **THE CORPUS CANNOT MEASURE PATIENCE, SO THE PATIENCE IS SPENT.**  The
    reader waits `RELOCATE_AFTER` (10) ticks and `RELOCATE_EVERY_S` (1.0)
    before it searches again -- a third of a second at 30 Hz.  The ring
    recorder keeps about one frame a SECOND, so by the time the next kept
    frame exists a live run has had ~30 ticks and a whole second, and both
    budgets are long gone.  Counting frames as ticks would therefore model a
    reader thirty times lazier than the one that ships: measured, it turns
    1 219 pose-complete frames into 797, all of it invented latency.  So the
    two limits are zeroed here and `--patient` puts them back for anyone who
    wants to see that difference.

    What stays unfaithful is the one direction that flatters nothing: the
    bubble moves a full second's worth between consecutive frames, where live
    it moves a thirtieth of that.  Tracking is measured on the hardest
    sequence the corpus can offer.
    """

    def __init__(self, detector, locator: PanelLocator, adopt_rows: int = 3,
                 strict: bool = False, patient: bool = False):
        from ttbot.mission.street_runtime import CoordinateReader

        self.now = 0.0
        self.reader = CoordinateReader(
            clock=lambda: self.now,
            profile=detector_profile_of(detector),
            locator=locator,
        )
        if not patient:
            self.reader.RELOCATE_AFTER = 0
            self.reader.RELOCATE_EVERY_S = 0.0
            self.reader.ACQUIRE_EVERY_S = 0.0
        self._last_relocations = 0

    def advance(self, seconds: float) -> None:
        self.now += max(0.0, seconds)

    @property
    def box(self):
        return self.reader._tracked

    def read(self, frame):
        result = self.reader.read(frame)[1]
        if self.reader.relocations != self._last_relocations:
            self._last_relocations = self.reader.relocations
            source = "scan"
        elif result.roi is not None and result.roi != self.reader.default_roi:
            source = "track"
        else:
            source = "fixed"
        return result, source


def detector_profile_of(detector) -> str:
    """Which profile name built this detector (the reader takes a name)."""
    for name, settings in COORD_DETECTOR_PROFILES.items():
        if (
            settings.get("matcher") == detector.matcher
            and tuple(settings.get("decimal_aspect")) == tuple(detector.decimal_aspect)
            and bool(settings.get("verify_row_keys")) == detector.verify_row_keys
            and bool(settings.get("scaled_geometry")) == detector.scaled_geometry
        ):
            return name
    return DEFAULT_COORD_PROFILE


def command_replay(args) -> int:
    paths = [Path(p) for p in args.recordings] or sorted(
        p for p in RECORDINGS.iterdir() if p.is_dir()
    )
    detector = detector_for_profile(args.profile)
    totals = {name: Counter() for name in METHODS}
    cost = Counter()
    per_recording = []

    for directory in paths:
        frames = _frames(directory)
        if not frames:
            continue
        if args.limit and len(frames) > args.limit:
            # A CONTIGUOUS window, because `track` is a sequential method and
            # sampling every Nth frame would measure a locator that is handed
            # a jump-cut.  Starting part-way in keeps the sample off the run's
            # opening seconds, which are IDLE and ACQUIRING in every recording.
            start = int((len(frames) - args.limit) * args.from_frac)
            frames = frames[start: start + args.limit]
        tally = {name: Counter() for name in METHODS}
        previous = {name: None for name in METHODS}
        zones = _zones(directory)
        tracker = Track(detector, PanelLocator(), strict=args.strict,
                        patient=args.patient)
        previous_stamp = _stamp(frames[0])
        for path in frames:
            image = _load(path)
            if image is None:
                continue
            readings = {}

            start = time.perf_counter()
            fixed = detector.detect(image, DEFAULT_ROI)
            cost["fixed"] += time.perf_counter() - start
            readings["fixed"] = fixed.coordinates

            start = time.perf_counter()
            best = fixed
            if len(best.coordinates) < 3:
                for box in find_panel_candidates(image):
                    attempt = detector.detect(image, box)
                    if len(attempt.coordinates) > len(best.coordinates):
                        best = attempt
            cost["search"] += time.perf_counter() - start
            readings["search"] = best.coordinates

            start = time.perf_counter()
            tracker.advance((_stamp(path) - previous_stamp) / 1000.0)
            previous_stamp = _stamp(path)
            tracked, source = tracker.read(image)
            cost["track"] += time.perf_counter() - start
            cost[f"track_{source}"] += 1
            readings["track"] = tracked.coordinates

            for name, coordinates in readings.items():
                counter = tally[name]
                counter["frames"] += 1
                counter["rows"] += len(coordinates)
                if len(coordinates) >= 3:
                    counter["3rows"] += 1
                if {"x", "y", "h"} <= set(coordinates):
                    counter["pose"] += 1
                if "x" in coordinates and "y" in coordinates:
                    here = (coordinates["x"], coordinates["y"])
                    there = previous[name]
                    zone = zones.get(path.name)
                    if (
                        there is not None
                        and (zone is None or there[2] is None or zone == there[2])
                        and _too_far(
                            here, there[:2], (_stamp(path) - there[3]) / 1000.0
                        )
                    ):
                        counter["jumps"] += 1
                    previous[name] = (here[0], here[1], zone, _stamp(path))
        if tally["fixed"]["frames"]:
            per_recording.append((directory.name, tally))
            for name in METHODS:
                totals[name].update(tally[name])

    header = f"{'':10s} {'frames':>7s} {'>=3 rows':>9s} {'pose':>7s} {'jumps':>6s}"
    if args.per_recording:
        for name, tally in per_recording:
            print(name)
            for method in METHODS:
                counter = tally[method]
                print(
                    f"  {method:8s} {counter['frames']:>7d} {counter['3rows']:>9d} "
                    f"{counter['pose']:>7d} {counter['jumps']:>6d}"
                )
    print(f"\nTOTAL over {len(per_recording)} recordings, profile {args.profile}")
    print(header)
    for method in METHODS:
        counter = totals[method]
        print(
            f"{method:10s} {counter['frames']:>7d} {counter['3rows']:>9d} "
            f"{counter['pose']:>7d} {counter['jumps']:>6d}"
        )
    frames = max(1, totals["fixed"]["frames"])
    print("\nms/frame (detect included)")
    for method in METHODS:
        print(f"  {method:8s} {1000 * cost[method] / frames:6.2f}")
    print(
        "  track took its box from: "
        + ", ".join(
            f"{source} {cost['track_' + source]}"
            for source in ("track", "fixed", "scan")
        )
    )
    return 0


def command_sheet(args) -> int:
    """Contact sheet of what `track` chose, for reading by eye."""
    detector = detector_for_profile(args.profile)
    tracker = Track(detector, PanelLocator(), strict=getattr(args, "strict", False))
    tiles = []
    for path in _frames(Path(args.recording))[: args.limit or None]:
        image = _load(path)
        if image is None:
            continue
        tracker.advance(1.0)
        result, source = tracker.read(image)
        if args.only == "read" and len(result.coordinates) < 3:
            continue
        if args.only == "missed" and len(result.coordinates) >= 3:
            continue
        box = result.roi or DEFAULT_ROI
        crop = image[box[1]: box[3], box[0]: box[2]]
        if crop.size == 0:
            continue
        scale = min(args.cell / crop.shape[1], args.cell / crop.shape[0], 2.5)
        crop = cv.resize(
            crop,
            (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))),
        )
        canvas = np.full((args.cell + 30, args.cell, 3), 35, np.uint8)
        canvas[26: 26 + crop.shape[0], : crop.shape[1]] = crop
        cv.putText(canvas, f"{path.stem[4:]} {source}", (2, 11),
                   cv.FONT_HERSHEY_SIMPLEX, 0.34, (200, 200, 200), 1)
        cv.putText(canvas, " ".join(result.lines) or "-", (2, 23),
                   cv.FONT_HERSHEY_SIMPLEX, 0.34, (120, 255, 120), 1)
        tiles.append(canvas)
        if len(tiles) >= args.n:
            break
    if not tiles:
        print("no tiles")
        return 1
    columns = args.columns
    rows = (len(tiles) + columns - 1) // columns
    sheet = np.full(
        (rows * (args.cell + 30), columns * args.cell, 3), 35, np.uint8
    )
    for index, tile in enumerate(tiles):
        r, c = divmod(index, columns)
        sheet[r * (args.cell + 30): (r + 1) * (args.cell + 30),
              c * args.cell: (c + 1) * args.cell] = tile
    cv.imwrite(args.out, sheet)
    print(f"wrote {args.out} ({len(tiles)} tiles)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=DEFAULT_COORD_PROFILE)
    sub = parser.add_subparsers(dest="command", required=True)

    replay = sub.add_parser("replay")
    replay.add_argument("recordings", nargs="*")
    replay.add_argument("--limit", type=int, default=0, help="frames per recording")
    replay.add_argument("--from-frac", type=float, default=0.35)
    replay.add_argument(
        "--patient",
        action="store_true",
        help="leave RELOCATE_AFTER / RELOCATE_EVERY_S at their shipped values "
        "instead of zeroing them. Models a reader that only gets one tick per "
        "recorded frame, which is thirty times lazier than the real one -- see "
        "the Track docstring",
    )
    replay.add_argument("--per-recording", action="store_true")
    replay.add_argument(
        "--strict",
        action="store_true",
        help="track: publish a located box only when the panel's own "
             "( or ) keyed the rows",
    )
    replay.set_defaults(func=command_replay)

    sheet = sub.add_parser("sheet")
    sheet.add_argument("recording")
    sheet.add_argument("--out", required=True)
    sheet.add_argument("--n", type=int, default=24)
    sheet.add_argument("--columns", type=int, default=4)
    sheet.add_argument("--cell", type=int, default=300)
    sheet.add_argument("--limit", type=int, default=0)
    sheet.add_argument("--only", choices=("all", "read", "missed"), default="all")
    sheet.add_argument("--strict", action="store_true")
    sheet.set_defaults(func=command_sheet)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
