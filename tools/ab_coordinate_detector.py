"""A/B the two coordinate-panel glyph matchers over recordings, offline.

    python -m tools.ab_coordinate_detector truth
    python -m tools.ab_coordinate_detector replay [recordings/... ...]
    python -m tools.ab_coordinate_detector calibrate

Three questions, three subcommands, and they answer different halves of the
same decision -- do NOT read one of them as the whole result.

``truth``      Scores both matchers against ``eval/coordinate_ground_truth.json``,
               53 hand-read frames.  This is the only measurement of whether a
               row that got READ is RIGHT, and it is the one that matters:
               reading more rows is worthless -- worse than worthless -- if the
               extra rows carry wrong numbers.  The sample is stratified (see
               the file's own ``about``), so read the per-stratum lines and not
               a pooled percentage.

``replay``     Replays every recorded frame at the ROI the run itself used and
               counts what each matcher would have delivered: rows parsed, and
               how often the three fields a POSE needs (x, y and h -- z is not
               required, the heading cache can stand in for h) all arrived.
               That last number is the one that decides whether the run keeps
               driving, since an incomplete pose is what ``CoordinateSmoother``
               turns into COORDINATES LOST after a quarter of a second.  This
               is a population measure and cannot say who is RIGHT; pair it
               with ``truth``.

``calibrate``  Dumps the score and margin distributions the two matchers put on
               glyphs, split by whether they agreed, which is where
               ``glyph_matcher.MIN_SCORE`` / ``MIN_MARGIN`` come from.

Frames are sampled from ``recordings/*/telemetry.jsonl`` -- the ring recorder
keeps roughly one frame a second, so ``replay`` is a sample of the run rather
than every tick, and ``--limit`` bounds it further.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from ttbot.paths import REPO_ROOT
from ttbot.perception.coordinate_detector import (
    DECIMAL_ASPECT,
    DECIMAL_ASPECT_TOLERANT,
    CoordinateDetector,
)

KEYS = ("x", "y", "z", "h")
FRAME_SIZE = (800, 600)
GROUND_TRUTH = REPO_ROOT / "eval" / "coordinate_ground_truth.json"
RECORDINGS = REPO_ROOT / "recordings"


def _load(path: Path) -> np.ndarray | None:
    image = cv.imread(str(path), cv.IMREAD_COLOR)
    if image is None:
        return None
    if image.shape[:2] != (FRAME_SIZE[1], FRAME_SIZE[0]):
        image = cv.resize(image, FRAME_SIZE, interpolation=cv.INTER_AREA)
    return image


def _detectors(args) -> tuple[CoordinateDetector, CoordinateDetector]:
    """The shipped reader and the one under test.

    ``--isolate`` moves ONE knob instead of the whole profile, which is how a
    result gets attributed: the grey matcher and the tolerant decimal anchor
    fix different failures (a refused row against a DROPPED one) and a
    combined number cannot say which did what.
    """
    baseline = CoordinateDetector(matcher="binary", decimal_aspect=DECIMAL_ASPECT)
    candidate = CoordinateDetector(
        matcher="binary" if args.isolate == "anchor" else "grey",
        decimal_aspect=(
            DECIMAL_ASPECT if args.isolate == "matcher" else DECIMAL_ASPECT_TOLERANT
        ),
        minimum_score=args.grey_score,
        minimum_margin=args.grey_margin,
    )
    return baseline, candidate


def _values(result) -> list[float | None]:
    """Row values in x/y/z/h order, None for a row that did not parse."""
    out: list[float | None] = []
    for index in range(4):
        line = result.lines[index] if index < len(result.lines) else ""
        if not line:
            out.append(None)
            continue
        try:
            out.append(float(line))
        except ValueError:
            out.append(None)
    return out


def _frames(paths: list[Path], limit: int, seed: int):
    """(directory, frame path, roi) for recorded frames with a known ROI."""
    random.seed(seed)
    directories = [p for p in paths if p.is_dir()]
    random.shuffle(directories)
    out = []
    for directory in directories:
        telemetry = directory / "telemetry.jsonl"
        if not telemetry.is_file():
            continue
        rows = []
        with telemetry.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                coords = row.get("coords") or {}
                if row.get("frame") and coords.get("roi"):
                    rows.append((row["frame"], tuple(int(v) for v in coords["roi"])))
        random.shuffle(rows)
        for name, roi in rows:
            path = directory / name
            if path.is_file():
                out.append((directory.name, path, roi))
            if limit and len(out) >= limit:
                return out
    return out


# -- truth ------------------------------------------------------------------
def command_truth(args) -> int:
    document = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
    baseline, candidate = _detectors(args)
    tally: dict[str, Counter] = {
        "binary": Counter(),
        "grey": Counter(),
    }
    by_stratum: dict[str, dict[str, Counter]] = {}
    mistakes: dict[str, list[str]] = {"binary": [], "grey": []}

    for entry in document["frames"]:
        image = _load(REPO_ROOT / entry["frame"])
        if image is None:
            print(f"  (missing frame {entry['frame']})")
            continue
        roi = tuple(entry["roi"])
        truth = entry["values"]
        stratum = entry.get("stratum", "?")
        by_stratum.setdefault(stratum, {"binary": Counter(), "grey": Counter()})
        for name, detector in (("binary", baseline), ("grey", candidate)):
            read = _values(detector.detect(image, roi))
            for key, expected, got in zip(KEYS, truth, read):
                if expected is None:
                    # Not legible in this crop: reading anything at all is a
                    # row invented out of a clipped panel, and that is worse
                    # than the abstention.  Counted, never credited.
                    if got is not None:
                        tally[name]["invented"] += 1
                        by_stratum[stratum][name]["invented"] += 1
                        mistakes[name].append(
                            f"{entry['tag']}.{key}: read {got} from an "
                            f"illegible row"
                        )
                    continue
                for counter in (tally[name], by_stratum[stratum][name]):
                    counter["legible"] += 1
                if got is None:
                    tally[name]["abstained"] += 1
                    by_stratum[stratum][name]["abstained"] += 1
                elif abs(got - expected) < 5e-4:
                    tally[name]["correct"] += 1
                    by_stratum[stratum][name]["correct"] += 1
                else:
                    tally[name]["wrong"] += 1
                    by_stratum[stratum][name]["wrong"] += 1
                    mistakes[name].append(
                        f"{entry['tag']}.{key}: read {got} for {expected}"
                    )

    print(f"ground truth: {GROUND_TRUTH.relative_to(REPO_ROOT)}")
    print(f"{len(document['frames'])} frames, {tally['binary']['legible']} "
          f"legible rows\n")
    header = f"{'':10s} {'read':>6s} {'WRONG':>6s} {'abstained':>10s} {'invented':>9s}"
    print(header)
    for name in ("binary", "grey"):
        counter = tally[name]
        print(f"{name:10s} {counter['correct']:>6d} {counter['wrong']:>6d} "
              f"{counter['abstained']:>10d} {counter['invented']:>9d}")
    print("\nby stratum (A: grey recovers a refused row, B: they disagree, "
          "C: they agree)")
    for stratum in sorted(by_stratum):
        print(f"  {stratum}")
        for name in ("binary", "grey"):
            counter = by_stratum[stratum][name]
            print(f"    {name:8s} correct {counter['correct']:>4d}/"
                  f"{counter['legible']:<4d} wrong {counter['wrong']:>3d} "
                  f"abstained {counter['abstained']:>3d} "
                  f"invented {counter['invented']:>3d}")
    for name in ("binary", "grey"):
        if mistakes[name]:
            print(f"\n{name} mistakes:")
            for line in mistakes[name][: args.show]:
                print(f"   {line}")
            if len(mistakes[name]) > args.show:
                print(f"   ... and {len(mistakes[name]) - args.show} more")
    return 0


# -- replay -----------------------------------------------------------------
def command_replay(args) -> int:
    paths = [Path(p) for p in args.recordings] or sorted(
        p for p in RECORDINGS.iterdir() if p.is_dir()
    )
    frames = _frames(paths, args.limit, args.seed)
    baseline, candidate = _detectors(args)
    tally = {"binary": Counter(), "grey": Counter()}
    changed: list[str] = []

    for _, path, roi in frames:
        image = _load(path)
        if image is None:
            continue
        results = {}
        for name, detector in (("binary", baseline), ("grey", candidate)):
            values = _values(detector.detect(image, roi))
            results[name] = values
            counter = tally[name]
            counter["frames"] += 1
            counter["rows"] += sum(1 for v in values if v is not None)
            # What the smoother needs to publish a pose: x, y and a heading.
            if values[0] is not None and values[1] is not None:
                counter["xy"] += 1
                if values[3] is not None:
                    counter["pose"] += 1
        a, b = results["binary"], results["grey"]
        for key, first, second in zip(KEYS, a, b):
            if first is None and second is not None:
                tally["grey"][f"recovered_{key}"] += 1
            elif first is not None and second is None:
                tally["grey"][f"lost_{key}"] += 1
            elif first is not None and second is not None and first != second:
                tally["grey"][f"disagree_{key}"] += 1
                if len(changed) < args.show:
                    changed.append(f"{path}: {key} binary={first} grey={second}")

    total = tally["binary"]["frames"]
    print(f"{total} recorded frames replayed at the ROI the run used\n")
    print(f"{'':10s} {'rows parsed':>12s} {'x+y':>8s} {'x+y+h (pose)':>14s}")
    for name in ("binary", "grey"):
        counter = tally[name]
        print(f"{name:10s} {counter['rows']:>12d} "
              f"{counter['xy']:>8d} {counter['pose']:>14d}")
    if total:
        gain = tally["grey"]["pose"] - tally["binary"]["pose"]
        print(f"\npose-complete frames: {tally['binary']['pose']} -> "
              f"{tally['grey']['pose']} ({gain:+d}, "
              f"{100 * tally['binary']['pose'] / total:.1f}% -> "
              f"{100 * tally['grey']['pose'] / total:.1f}%)")
    print("\nper-row movement (grey relative to binary)")
    for key in KEYS:
        counter = tally["grey"]
        print(f"  {key}: recovered {counter[f'recovered_{key}']:>6d}  "
              f"lost {counter[f'lost_{key}']:>5d}  "
              f"disagree {counter[f'disagree_{key}']:>5d}")
    if changed:
        print("\ndisagreements (hand-check these -- the frame is ground truth):")
        for line in changed:
            print(f"   {line}")
    return 0


# -- calibrate --------------------------------------------------------------
def command_calibrate(args) -> int:
    paths = [Path(p) for p in args.recordings] or sorted(
        p for p in RECORDINGS.iterdir() if p.is_dir()
    )
    frames = _frames(paths, args.limit, args.seed)
    baseline, candidate = _detectors(args)
    agree_scores: list[float] = []
    agree_margins: list[float] = []
    differ_scores: list[float] = []
    differ_margins: list[float] = []

    for _, path, roi in frames:
        image = _load(path)
        if image is None:
            continue
        first = baseline.detect(image, roi)
        second = candidate.detect(image, roi)
        by_box = {match.bbox: match for match in first.glyphs}
        for match in second.glyphs:
            other = by_box.get(match.bbox)
            if other is None:
                continue
            if other.character == match.character:
                agree_scores.append(match.score)
                agree_margins.append(match.margin)
            else:
                differ_scores.append(match.score)
                differ_margins.append(match.margin)

    def report(label: str, values: list[float]) -> None:
        if not values:
            print(f"  {label}: none")
            return
        array = np.asarray(values)
        print(f"  {label}: n={array.size} min={array.min():.3f} "
              f"p1={np.percentile(array, 1):.3f} "
              f"p5={np.percentile(array, 5):.3f} "
              f"median={np.median(array):.3f} max={array.max():.3f}")

    print("grey-matcher glyph statistics, split by whether the shipped binary "
          "matcher named the same digit\n")
    print("agreeing glyphs (the population the floors must not refuse)")
    report("score ", agree_scores)
    report("margin", agree_margins)
    print("\ndisagreeing glyphs (one of the two is wrong -- hand-check before "
          "reading anything into these)")
    report("score ", differ_scores)
    report("margin", differ_margins)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grey-score", type=float, default=None,
                        help="override glyph_matcher.MIN_SCORE")
    parser.add_argument("--grey-margin", type=float, default=None,
                        help="override glyph_matcher.MIN_MARGIN")
    parser.add_argument("--show", type=int, default=25,
                        help="how many example lines to print")
    parser.add_argument("--isolate", choices=("matcher", "anchor"), default=None,
                        help="move one knob instead of the whole v2 profile: "
                        "'matcher' = grey glyphs only, 'anchor' = tolerant "
                        "decimal only (default: both, i.e. --coord-detector v2)")
    sub = parser.add_subparsers(dest="command", required=True)

    truth = sub.add_parser("truth", help="score both against the hand-read set")
    truth.set_defaults(func=command_truth)

    for name, function in (("replay", command_replay),
                           ("calibrate", command_calibrate)):
        parsed = sub.add_parser(name)
        parsed.add_argument("recordings", nargs="*",
                            help="recording directories (default: all)")
        parsed.add_argument("--limit", type=int, default=1500,
                            help="stop after this many frames (0 = no limit)")
        parsed.add_argument("--seed", type=int, default=17)
        parsed.set_defaults(func=function)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
