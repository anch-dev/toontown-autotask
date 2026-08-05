"""Measure the dead-reckoning bridge against recorded ground truth.

The bridge cannot be checked by a unit test: those prove the integration is
self-consistent, not that a toon really walks 20.5 units a second.  This
replays the telemetry in ``recordings/`` -- which logs the smoothed pose and
the held keys on the same tick -- and asks the only question that matters:

    if the coordinate panel had gone dark HERE for N seconds, how far from the
    toon would the estimate have been when it came back?

Two modes:

``--evaluate`` (default)
    Slide a synthetic blackout over every recording and report the error
    distribution.  Windows that contain a real teleport or a zone change are
    dropped -- no motion model can reckon through a loading screen, and the
    live loop resets the bridge on exactly those events -- and windows where
    the toon never moved are reported separately, because they are the case
    where the bridge is *most* wrong and the reason a reckoned pose is not
    allowed to re-arm the stall watchdog.

``--calibrate``
    Re-derive ``WALK_SPEED_UNITS_S`` / ``TURN_RATE_DEG_S`` from the same
    recordings: steady-state speed and turn rate over every constant-key run,
    with the response ramp trimmed off the front.  This is where the constants
    in :mod:`dead_reckoning` came from (2026-07-28).

Both modes are offline: no game, no GPU, no capture.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import statistics
from pathlib import Path

from ttbot.perception.dead_reckoning import DeadReckoner, MotionModel


# The smoother's own outlier gate. A ground-truth step above it is a teleport,
# not motion, so a window containing one is unreckonable by construction.
TELEPORT_SPEED = 100.0
# Below this much ground-truth travel the window is a parked / wedged toon
# rather than a drive; reported separately (see the module docstring).
MOVING_UNITS = 5.0
# Ticks of real fixes fed before the blackout, so the response state is warm.
WARMUP_TICKS = 10
# Stride between blackout start points. Every tick would just re-measure the
# same window 30 times over.
STRIDE = 7


def _quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(fraction * len(ordered)))
    return ordered[index]


def load_ticks(path: Path) -> list:
    """(t, position, heading, keys, graph) per tick; None where unusable.

    The Nones are kept in place rather than filtered out so a window can tell
    "the recording has a gap here" from "these ticks are adjacent".
    """
    rows = []
    for line in path.open():
        tick = json.loads(line)
        usable = (
            tick.get("position") is not None
            and tick.get("heading") is not None
            and tick.get("keys")
            and tick.get("mission_state") in (None, "DRIVING")
        )
        rows.append(
            (
                tick["t_ms"] / 1000.0,
                tuple(tick["position"]),
                float(tick["heading"]),
                tick["keys"],
                tick.get("graph_name"),
            )
            if usable
            else None
        )
    return rows


def clean_windows(rows: list, window: float):
    """Yield (start, end) index pairs spanning ``window`` s of honest driving."""
    for start in range(0, max(0, len(rows) - 1), STRIDE):
        if rows[start] is None:
            continue
        began, _, _, _, graph = rows[start]
        end = start
        while (
            end + 1 < len(rows)
            and rows[end + 1] is not None
            and rows[end + 1][0] - began < window
        ):
            end += 1
        if rows[end] is None or rows[end][0] - began < window * 0.9:
            continue
        travel = 0.0
        teleported = False
        for index in range(start, end):
            now, here, _, _, _ = rows[index]
            later, there, _, _, next_graph = rows[index + 1]
            step = math.dist(here, there)
            travel += step
            gap = later - now
            if (gap > 0 and step / gap > TELEPORT_SPEED) or next_graph != graph:
                teleported = True
                break
        if teleported:
            continue
        yield start, end, travel


def reckon(rows: list, start: int, end: int, model: MotionModel, window: float):
    """Dead-reckon from ``start`` to ``end``; return the final estimate."""
    reckoner = DeadReckoner(max_seconds=window + 1.0, model=model)
    for index in range(max(0, start - WARMUP_TICKS), start + 1):
        if rows[index] is None:
            continue
        now, position, heading, keys, _ = rows[index]
        reckoner.update(
            ready=True, position=position, heading=heading, now=now, keys=keys
        )
    estimate = None
    for index in range(start + 1, end + 1):
        # The keys held over [index-1, index] are the ones recorded at
        # index-1: the live loop reads coordinates before it steers.
        estimate = reckoner.update(
            ready=False,
            position=None,
            heading=None,
            now=rows[index][0],
            keys=rows[index - 1][3],
        )
    return estimate


def evaluate(paths: list[Path], windows: list[float], model: MotionModel) -> None:
    for window in windows:
        moving: list[tuple[float, float]] = []
        parked: list[float] = []
        for path in paths:
            rows = load_ticks(path)
            for start, end, travel in clean_windows(rows, window):
                estimate = reckon(rows, start, end, model, window)
                if estimate is None:
                    continue
                truth_position, truth_heading = rows[end][1], rows[end][2]
                error = math.dist(estimate.position, truth_position)
                if travel < MOVING_UNITS:
                    parked.append(error)
                    continue
                heading_error = abs(
                    (estimate.heading - truth_heading + 180.0) % 360.0 - 180.0
                )
                moving.append((error, heading_error))
        if not moving:
            print(f"{window:.1f}s blind: no usable windows")
            continue
        errors = [item[0] for item in moving]
        headings = [item[1] for item in moving]
        print(
            f"{window:.1f}s blind, {len(moving)} driving windows: "
            f"position off by {statistics.median(errors):.2f} units median, "
            f"{_quantile(errors, 0.9):.2f} p90, "
            f"{_quantile(errors, 0.99):.2f} p99 | heading "
            f"{statistics.median(headings):.1f} deg median, "
            f"{_quantile(headings, 0.9):.1f} p90"
        )
        if parked:
            # The bridge's worst case: the bot held forward, the toon did not
            # move, and the estimate walked off on its own.
            print(
                f"    ...and {len(parked)} windows where the toon did NOT move: "
                f"{statistics.median(parked):.2f} units median, "
                f"{_quantile(parked, 0.9):.2f} p90 -- this is why a reckoned "
                f"pose may not re-arm the stall watchdog"
            )


def calibrate(paths: list[Path]) -> None:
    """Re-derive the motion constants from constant-key runs."""
    speeds: list[float] = []
    turns: list[float] = []
    for path in paths:
        rows = load_ticks(path)
        run: list = []
        held = None
        for row in rows + [None]:
            keys = None if row is None else (
                bool(row[3].get("up")),
                bool(row[3].get("left")),
                bool(row[3].get("right")),
            )
            if keys != held:
                if held is not None and run:
                    began = run[0][0]
                    # Drop the ramp: only steady state calibrates a steady rate.
                    inner = [item for item in run if item[0] - began >= 0.25]
                    span = inner[-1][0] - inner[0][0] if len(inner) >= 4 else 0.0
                    if span >= 0.6:
                        distance = sum(
                            math.dist(a[1], b[1])
                            for a, b in zip(inner, inner[1:])
                        )
                        rotation = sum(
                            abs((b[2] - a[2] + 180.0) % 360.0 - 180.0)
                            for a, b in zip(inner, inner[1:])
                        )
                        if held[0] and not held[1] and not held[2]:
                            speeds.append(distance / span)
                        if held[1] or held[2]:
                            turns.append(rotation / span)
                held, run = keys, []
            if row is not None:
                run.append(row)
    if speeds:
        print(
            f"walk speed: {statistics.median(speeds):.2f} units/s "
            f"(p10 {_quantile(speeds, 0.1):.2f}, p90 {_quantile(speeds, 0.9):.2f}, "
            f"{len(speeds)} runs)"
        )
    if turns:
        print(
            f"turn rate:  {statistics.median(turns):.2f} deg/s "
            f"(p10 {_quantile(turns, 0.1):.2f}, p90 {_quantile(turns, 0.9):.2f}, "
            f"{len(turns)} runs)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recordings",
        nargs="*",
        help="recording directories (default: every one under recordings/)",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="re-derive the motion constants instead of scoring the model",
    )
    parser.add_argument(
        "--window",
        type=float,
        action="append",
        metavar="SECONDS",
        help="blackout length to score (repeatable; default 0.5 1 2 3)",
    )
    args = parser.parse_args()

    if args.recordings:
        paths = [Path(item) / "telemetry.jsonl" for item in args.recordings]
    else:
        paths = [Path(item) for item in sorted(glob.glob("recordings/*/telemetry.jsonl"))]
    paths = [path for path in paths if path.is_file()]
    if not paths:
        parser.error("no telemetry found; pass recording directories explicitly")
    print(f"{len(paths)} recording(s)")

    if args.calibrate:
        calibrate(paths)
        return
    evaluate(paths, args.window or [0.5, 1.0, 2.0, 3.0], MotionModel())


if __name__ == "__main__":
    main()
