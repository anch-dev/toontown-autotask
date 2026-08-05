"""Measure battle-exit signals on locally recorded battles.

Dev tool for the battle-exit rule (run manually; recordings are local-only
and never committed).

Two measurements:

* default — legacy no-evidence windows.  Per span, the longest run of frames
  where ALL battle evidence is absent (toon panels + gag panel + verified cog
  plates).  Retained for provenance; this drove the OLD 4 s `exit_stable_s`
  rule (worst window was 1 frame across 658 frames, 2026-07-24).  That rule
  was the FM-11 live false-exit and is no longer the exit trigger.

* ``--coords`` — the CURRENT rule.  Runs `street_runtime.CoordinateReader`
  (the F1-panel OCR) across battle-span frames and adjacent street frames and
  reports how often a position is read.  The exit rule is coordinate-based
  (`combat_controller.run_battle`'s `coords_probe`): the game hides the F1
  panel for the whole battle, so a read means the battle is over.

  2026-07-24 baseline: **0 of 656 battle frames** read a position, while
  genuine street frames read 60–100% — a zero-false-positive exit signal.

Usage:  .\\venv\\Scripts\\python.exe measure_battle_exit.py [--coords]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv

from ttbot.combat.combat_vision import (
    CombatVision,
    find_panel,
    read_cogs,
    toon_panels_present,
)

# (recording, first_frame_idx, last_frame_idx) of the battle span over
# sorted(rec_*.png) at FULL stride — derived 2026-07-24 from contiguous
# toon-panel presence (each recording's battle is its tail).  Extend as new
# battle recordings appear.
SPANS = [
    ("20260722-022934", 693, 738),
    ("20260722-025914", 591, 648),
    ("20260722-034922", 296, 319),
    ("20260722-110813", 618, 816),
    ("20260722-113012", 622, 720),
    ("20260722-122253", 648, 732),
    ("20260722-170506", 1210, 1287),
    ("20260723-231716", 484, 497),
    ("20260724-011748", 1071, 1125),
]

REC_ROOT = Path(__file__).resolve().parent.parent / "recordings"


def frame_ms(path: Path) -> int:
    return int(path.stem.split("_")[1])


def main() -> None:
    vision = CombatVision()
    worst_s = 0.0
    total = 0
    for name, first, last in SPANS:
        rec = REC_ROOT / name
        frames = sorted(rec.glob("rec_*.png"))
        if not frames:
            print(f"{name}: not present locally, skipped")
            continue
        span = frames[max(0, first): min(len(frames), last + 1)]
        blind: list[Path] = []
        worst: list[Path] = []
        for fp in span:
            frame = cv.imread(str(fp))
            if frame is None:
                continue
            total += 1
            evidence = (
                toon_panels_present(frame)
                or find_panel(frame) is not None
                or any(
                    c.level is not None
                    for c in read_cogs(
                        frame, vision.suit_reader, vision.ui_reader
                    )
                )
            )
            if evidence:
                if len(blind) > len(worst):
                    worst = blind
                blind = []
            else:
                blind.append(fp)
        if len(blind) > len(worst):
            worst = blind
        secs = (
            (frame_ms(worst[-1]) - frame_ms(worst[0])) / 1000.0
            if len(worst) >= 2
            else 0.0
        )
        worst_s = max(worst_s, secs)
        print(
            f"{name}: span={len(span)} frames, "
            f"longest all-evidence-blind={len(worst)} frames / {secs:.1f}s"
        )
    print(f"\n{total} battle frames; worst blind window {worst_s:.1f}s.")
    print("(legacy no-evidence rule; the live exit is now coordinate-based --"
          " run with --coords.)")


def coords_main() -> None:
    """The current coordinate-based exit signal: F1-panel read rate."""
    from ttbot.mission.street_runtime import CoordinateReader

    reader = CoordinateReader()

    def reads(frame) -> bool:
        try:
            _, result = reader.read(frame)
        except Exception:
            return False
        c = result.coordinates
        return "x" in c and "y" in c

    tot_batt = tot_batt_fire = 0
    tot_street = tot_street_fire = 0
    for name, first, last in SPANS:
        rec = REC_ROOT / name
        frames = sorted(rec.glob("rec_*.png"))
        if not frames:
            print(f"{name}: not present locally, skipped")
            continue
        span = frames[max(0, first): min(len(frames), last + 1)]
        # Street context: the 40 frames of driving just before the battle.
        street = frames[max(0, first - 40): first]
        b_fire = sum(reads(cv.imread(str(f))) for f in span)
        s_fire = sum(reads(cv.imread(str(f))) for f in street)
        tot_batt += len(span); tot_batt_fire += b_fire
        tot_street += len(street); tot_street_fire += s_fire
        print(f"{name}: battle {b_fire}/{len(span)} read a position | "
              f"pre-battle street {s_fire}/{len(street)}")
    print(f"\nbattle: {tot_batt_fire}/{tot_batt} frames read a position "
          "(want ~0 -> zero false exits).")
    print(f"street: {tot_street_fire}/{tot_street} frames read a position "
          "(the exit fires here, once back roaming).")
    print("run_battle exits after exit_coords_reads consecutive reads "
          "(currently 8).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coords", action="store_true",
                    help="measure the coordinate-based exit signal (current)")
    args = ap.parse_args()
    if args.coords:
        coords_main()
    else:
        main()
