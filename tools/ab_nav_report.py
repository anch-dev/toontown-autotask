"""Score live runs of the two navigators against each other.

    python -m tools.ab_nav_report recordings/ab_graph_1 recordings/ab_model_1 ...

Arms are read from each recording's ``manifest.json`` (``--nav model`` or the
default graph), so the command line is just a list of runs.

**The headline metric is battles entered per 100 units DRIVEN**, which is the
cog-collision proxy: a battle the bot did not choose is a cog it walked into.
Per unit driven rather than per run, because the two navigators do not drive
the same distance -- the field uses the whole street and the graph follows one
polyline, and a route that is 10% longer would otherwise look 10% safer.

Battles are RARE, though, so a single tour per arm is nearly all noise.  The
dense signal is beside it: how close cogs got, every driving tick, from the
detector's own ``height_fraction`` (apparent nametag size -- bigger is nearer;
``far_height_fraction`` 0.045 is the screenshot-calibrated "far" line) and how
often the avoider had to do something about one.  Those distributions separate
on hundreds of samples where the battle count needs dozens of runs.

Distance is summed over consecutive DRIVING ticks in the same zone with a
per-tick cap: a book teleport or a zone change is a jump of hundreds of units
and would otherwise dwarf the walking.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 20.5 units/s measured (evaluate_dead_reckoning) at ~30 Hz is 0.7 units a
# tick; 5 allows a slow loop and still rejects every teleport.
MAX_STEP = 5.0
DRIVING_STATES = ("DRIVING", "ENTERING TUNNEL")


def _percentile(values, q):
    if not values:
        return float("nan")
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo = int(math.floor(k))
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def arm_of(directory):
    """'model' or 'graph', from the run's own argv, else from its name.

    The manifest is written when the recorder STOPS, so a run killed by the
    harness -- which is every arm of a timed A/B -- does not have one.  The
    directory name is the fallback, which is why the arms are named for their
    navigator.
    """
    path = os.path.join(directory, "manifest.json")
    try:
        argv = json.load(open(path, encoding="utf-8")).get("argv", [])
    except (OSError, ValueError):
        argv = []
    for i, token in enumerate(argv):
        if token == "--nav" and i + 1 < len(argv):
            return argv[i + 1]
        if token.startswith("--nav="):
            return token.split("=", 1)[1]
    name = os.path.basename(os.path.normpath(directory)).lower()
    if "model" in name:
        return "model"
    if "graph" in name:
        return "graph"
    return "graph" if argv else "unknown"


def score(directory):
    """Per-run totals.  Pure counting -- no game, no model, no cv2."""
    out = {
        "ticks": 0, "driving_ticks": 0, "seconds": 0.0, "driving_seconds": 0.0,
        "units": 0.0, "battles": 0, "resets": 0, "plan_failures": 0,
        "threat_ticks": 0, "blocking_ticks": 0, "engaged_ticks": 0,
        "nearest": [], "zones": defaultdict(float),
    }
    prev = None
    prev_state = None
    first_t = last_t = None
    for line in open(os.path.join(directory, "telemetry.jsonl"), encoding="utf-8"):
        try:
            row = json.loads(line)
        except ValueError:
            # A run still being written ends in a partial line; so does a
            # process killed mid-flush.  Neither is a reason to refuse a report.
            continue
        out["ticks"] += 1
        if first_t is None:
            first_t = row.get("t_ms")
        last_t = row.get("t_ms", last_t)
        state = row.get("mission_state")
        # A battle is an EDGE, not a state: the runner sits in BATTLE for
        # hundreds of ticks and counting them counts the fight's length.
        if state == "BATTLE" and prev_state != "BATTLE":
            out["battles"] += 1
        if state == "RESET" and prev_state != "RESET":
            out["resets"] += 1
        prev_state = state
        if state not in DRIVING_STATES:
            prev = None
            continue
        out["driving_ticks"] += 1
        position = row.get("position")
        zone = row.get("graph_name")
        if position and prev and prev[1] == zone:
            step = math.dist(position, prev[0])
            if step <= MAX_STEP:
                out["units"] += step
                out["zones"][zone] += step
        prev = (position, zone) if position else None

        threats = row.get("threats") or []
        if threats:
            out["threat_ticks"] += 1
            out["nearest"].append(max(float(t.get("height_fraction") or 0.0)
                                      for t in threats))
            if any(t.get("blocking") for t in threats):
                out["blocking_ticks"] += 1
        avoidance = row.get("avoidance") or {}
        if avoidance.get("engaged"):
            out["engaged_ticks"] += 1

    if first_t is not None and last_t is not None:
        out["seconds"] = (last_t - first_t) / 1000.0
    return out


def combine(runs):
    total = {k: 0 for k in ("ticks", "driving_ticks", "battles", "resets",
                            "threat_ticks", "blocking_ticks", "engaged_ticks")}
    total["units"] = 0.0
    total["seconds"] = 0.0
    total["nearest"] = []
    for run in runs:
        for key in total:
            if key == "nearest":
                total["nearest"].extend(run["nearest"])
            else:
                total[key] += run[key]
    return total


def report(directories):
    by_arm = defaultdict(list)
    for directory in directories:
        run = score(directory)
        arm = arm_of(directory)
        by_arm[arm].append(run)
        print(f"{os.path.basename(directory):28s} {arm:6s} "
              f"{run['units']:8.0f} units  {run['battles']} battle(s)  "
              f"{run['resets']} reset(s)  {run['driving_ticks']:6d} driving ticks")

    print()
    header = (f"{'arm':7s} {'runs':>4s} {'units':>9s} {'battles':>8s} "
              f"{'per 100u':>9s} {'threat%':>8s} {'block%':>7s} {'avoid%':>7s} "
              f"{'near p50':>9s} {'near p90':>9s} {'near max':>9s}")
    print(header)
    print("-" * len(header))
    for arm, runs in sorted(by_arm.items()):
        t = combine(runs)
        driving = max(t["driving_ticks"], 1)
        units = max(t["units"], 1e-9)
        print(f"{arm:7s} {len(runs):4d} {t['units']:9.0f} {t['battles']:8d} "
              f"{100.0 * t['battles'] / units:9.3f} "
              f"{100.0 * t['threat_ticks'] / driving:7.1f}% "
              f"{100.0 * t['blocking_ticks'] / driving:6.1f}% "
              f"{100.0 * t['engaged_ticks'] / driving:6.1f}% "
              f"{_percentile(t['nearest'], 0.50):9.4f} "
              f"{_percentile(t['nearest'], 0.90):9.4f} "
              f"{max(t['nearest']) if t['nearest'] else float('nan'):9.4f}")
    print("\nnear* = the nearest cog's nametag height as a fraction of the frame;"
          "\n0.045 is the follower's calibrated 'far' line, so bigger is closer.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", nargs="+")
    args = ap.parse_args(argv)
    report(args.recordings)


if __name__ == "__main__":
    main()
