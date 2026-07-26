"""Evaluate ``TTCNametagClassifier`` — cog NAME vs level DIGIT, reported apart.

The YOLO nametag *detector* is reliable; the *classifier* (which cog, what
level) is suspected weak, and the user's specific hypothesis is that the
level digit is where it fails while the name is usually right. This script
measures that as honestly as the available data allows, keeping the two
fields strictly separate.

Data reality (read before trusting any number here)
----------------------------------------------------
There is **no independent hand-labelled ground truth** for either field.
What exists:

* ``labels_out/crops/<dept>_<name>/`` — tag crops sorted into per-cog folders
  by ``label_nametags.py``. That labeller is the SAME template-matching family
  the classifier uses, so folder == a *proxy* label: agreement with it is an
  upper bound / self-consistency check, not true accuracy. It is also the
  labeller's *accepted* set only (tag_h >= 30, high band score) — the easy,
  close, unoccluded subset. The hard cases (distant < 30 px tags, info-bubble
  occlusion) were discarded and carry no label at all.
* Level digits are **never** in a folder name and were only ever produced by
  the same razor-thin template match. So level has neither ground truth nor a
  usable proxy — only a *review sheet* for the user to label can measure it.

Consequently the honest deliverables are:

1. NAME: agreement vs the proxy folder label, per tag-height bin, plus the
   NAME-margin vs LEVEL-margin **signal separation** contrast (needs no
   ground truth and is the real diagnosis of where confidence collapses).
2. LEVEL: abstain rate + margin distribution (a signal-strength diagnostic),
   and an HTML contact sheet for the user to eyeball / label.
3. review mode: run over a recording's stored detections and dump a contact
   sheet for user labelling of the in-the-wild (incl. hard) cases.

Everything runs torch-free on CPU (cv2 template matching only), so it works
offline with no GPU / no YOLO runtime.

Usage
-----
    python evaluate_nametag_classifier.py                 # crops mode
    python evaluate_nametag_classifier.py crops --sheet
    python evaluate_nametag_classifier.py review recordings/20260722-042637

Outputs land in ``eval_out/`` (git-ignored); nothing is committed.
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

from generate_nametags import COGS
from nametag_classifier import TTCNametagClassifier, TTC_COG_NAMES


OUT_DIR = Path("eval_out")
CROP_PAD = 3  # label_nametags.py saves tag crops with this much border


def _slug(name: str, dept: str) -> str:
    return f"{dept.lower()}_{name.lower().replace(' ', '-').replace('&', 'and')}"


def _slug_to_name() -> dict[str, str]:
    return {
        _slug(name, dept): name
        for dept, names in COGS.items()
        for name in names
    }


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    idx90 = min(len(ordered) - 1, int(0.9 * len(ordered)))
    return {
        "n": len(ordered),
        "min": ordered[0],
        "p50": statistics.median(ordered),
        "mean": statistics.mean(ordered),
        "p90": ordered[idx90],
        "max": ordered[-1],
    }


def _fmt(stats: dict[str, float]) -> str:
    if stats.get("n", 0) == 0:
        return "n=0"
    return (
        f"n={stats['n']} min={stats['min']:.4f} p50={stats['p50']:.4f} "
        f"mean={stats['mean']:.4f} p90={stats['p90']:.4f} max={stats['max']:.4f}"
    )


def _crop_box(shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """The tag box inside a saved crop (border trimmed by ``CROP_PAD``)."""
    h, w = shape[:2]
    return (CROP_PAD, CROP_PAD, w - CROP_PAD, h - CROP_PAD)


def _png_data_uri(image: np.ndarray, scale: int = 2) -> str:
    if scale != 1:
        image = cv.resize(
            image,
            (image.shape[1] * scale, image.shape[0] * scale),
            interpolation=cv.INTER_NEAREST,
        )
    ok, buffer = cv.imencode(".png", image)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buffer).decode("ascii")


# --------------------------------------------------------------------------
# HTML contact sheet
# --------------------------------------------------------------------------


def _write_sheet(path: Path, title: str, intro: str, cards: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = [
        "<!doctype html><meta charset='utf-8'>",
        f"<title>{title}</title>",
        "<style>",
        "body{font-family:system-ui,sans-serif;background:#111;color:#eee;",
        "margin:16px}",
        "h1{font-size:18px}.intro{color:#aaa;max-width:60em;font-size:13px}",
        ".grid{display:flex;flex-wrap:wrap;gap:10px;margin-top:14px}",
        ".card{background:#1c1c1c;border:1px solid #333;border-radius:6px;",
        "padding:8px;width:180px}",
        ".card img{image-rendering:pixelated;display:block;margin:0 auto 6px;",
        "background:#000}",
        ".k{color:#8ab4f8}.ok{color:#6ee787}.bad{color:#ff6b6b}",
        ".warn{color:#f0b}.dim{color:#888}.m{font-size:12px;line-height:1.5}",
        "</style>",
        f"<h1>{title}</h1><div class='intro'>{intro}</div><div class='grid'>",
    ]
    for card in cards:
        parts.append("<div class='card'>")
        parts.append(f"<img src='{card['img']}'>")
        parts.append(f"<div class='m'>{card['html']}</div>")
        parts.append("</div>")
    parts.append("</div>")
    path.write_text("".join(parts), encoding="utf-8")


# --------------------------------------------------------------------------
# crops mode
# --------------------------------------------------------------------------


def evaluate_crops(crops_dir: Path, write_sheet: bool) -> None:
    slug2name = _slug_to_name()
    info = {
        name: (dept, tier)
        for dept, names in COGS.items()
        for tier, name in enumerate(names, start=1)
    }
    classifier = TTCNametagClassifier(read_levels=True)

    total = correct = abstain = wrong = 0
    by_bin: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    name_margins: list[float] = []
    level_margins: list[float] = []
    level_produced = level_abstain = 0
    cards: list[dict] = []

    folders = sorted(
        p for p in glob.glob(str(crops_dir / "*")) if os.path.isdir(p)
    )
    for folder in folders:
        slug = os.path.basename(os.path.normpath(folder))
        true = slug2name.get(slug)
        if true is None or true not in TTC_COG_NAMES:
            # Non-TTC folder (labeller can emit any dept); skip — the
            # classifier only knows the ten TTC cogs.
            continue
        for crop_path in sorted(glob.glob(os.path.join(folder, "*_tag.png"))):
            image = cv.imread(crop_path)
            if image is None:
                continue
            height = image.shape[0]
            identity = classifier.classify(image, _crop_box(image.shape))
            total += 1
            bin_key = (height // 10) * 10
            by_bin[bin_key][0] += 1

            if identity.name is None:
                abstain += 1
                by_bin[bin_key][2] += 1
                verdict = ("abstain", "warn")
            elif identity.name == true:
                correct += 1
                by_bin[bin_key][1] += 1
                name_margins.append(identity.margin)
                verdict = ("correct", "ok")
            else:
                wrong += 1
                by_bin[bin_key][3] += 1
                verdict = (f"WRONG (said {identity.name})", "bad")

            if identity.level is None:
                level_abstain += 1
            else:
                level_produced += 1
                level_margins.append(identity.level_margin)

            if write_sheet:
                cards.append(
                    {
                        "img": _png_data_uri(image, scale=2),
                        "html": (
                            f"<span class='k'>truth</span> {true}<br>"
                            f"<span class='{verdict[1]}'>{verdict[0]}</span>"
                            f" ({identity.score:.2f}/±{identity.margin:.2f})<br>"
                            f"<span class='k'>level</span> "
                            f"{identity.level if identity.level is not None else '—'}"
                            f" (±{identity.level_margin:.3f})<br>"
                            f"<span class='dim'>h={height}px</span>"
                        ),
                    }
                )

    print("=" * 72)
    print("CROPS AGREEMENT EVAL (labels_out/crops)")
    print("=" * 72)
    print(
        "CAVEAT: folder labels are template-derived (same matcher family as\n"
        "the classifier) and cover only the labeller's ACCEPTED set (close,\n"
        "unoccluded, tag_h>=30). These numbers are self-consistency / an\n"
        "upper bound on the EASY subset, not independent accuracy. There is\n"
        "no level ground truth at all.\n"
    )
    if total == 0:
        print("No TTC crops found.")
        return
    print(
        f"NAME vs proxy folder label: n={total} "
        f"correct={correct} ({100 * correct / total:.1f}%) "
        f"abstain={abstain} ({100 * abstain / total:.1f}%) "
        f"WRONG={wrong} ({100 * wrong / total:.1f}%)"
    )
    print("\nBy tag-height bin (proximity proxy):")
    for bin_key in sorted(by_bin):
        n, cc, ab, wr = by_bin[bin_key]
        print(
            f"  {bin_key:>3}-{bin_key + 9}px: n={n:>3} "
            f"correct={100 * cc / n:3.0f}% "
            f"abstain={100 * ab / n:3.0f}% wrong={100 * wr / n:3.0f}%"
        )

    print("\nLEVEL (no ground truth — signal-strength diagnostic only):")
    lvl_total = level_produced + level_abstain
    print(
        f"  produced a level: {level_produced}/{lvl_total} "
        f"({100 * level_produced / lvl_total:.1f}%); "
        f"abstained (None): {level_abstain} "
        f"({100 * level_abstain / lvl_total:.1f}%)"
    )

    print("\nSIGNAL SEPARATION — the real diagnosis (winner vs runner-up margin):")
    print(f"  NAME  margin: {_fmt(_stats(name_margins))}")
    print(f"  LEVEL margin: {_fmt(_stats(level_margins))}")
    name_p50 = statistics.median(name_margins) if name_margins else 0.0
    level_p50 = statistics.median(level_margins) if level_margins else 0.0
    if level_p50 > 0:
        print(
            f"  -> the level digit separates its 5 candidates ~"
            f"{name_p50 / level_p50:.0f}x more weakly than the name separates "
            "its 10:\n     the digit signal sits at the noise floor "
            "(accept threshold is only 0.008)."
        )

    if write_sheet:
        sheet = OUT_DIR / "crops_review.html"
        _write_sheet(
            sheet,
            "Nametag classifier — crops review",
            "Proxy folder label vs classifier prediction. Green=agrees, "
            "red=disagrees, magenta=abstained. Level column has NO ground "
            "truth: eyeball the digit against the predicted level to sanity "
            "check it.",
            cards,
        )
        print(f"\nContact sheet: {sheet}  ({len(cards)} crops)")


# --------------------------------------------------------------------------
# review mode (recording detections -> contact sheet, no ground truth)
# --------------------------------------------------------------------------


def evaluate_review(recording: Path, limit: int) -> None:
    telemetry = recording / "telemetry.jsonl"
    if not telemetry.exists():
        raise SystemExit(f"no telemetry.jsonl in {recording}")
    classifier = TTCNametagClassifier(read_levels=True)

    cards: list[dict] = []
    n_det = 0
    name_hist: dict[str, int] = defaultdict(int)
    level_produced = level_abstain = 0
    for line in telemetry.read_text(encoding="utf-8").splitlines():
        tick = json.loads(line)
        frame_name = tick.get("frame")
        detections = tick.get("detections")
        if not frame_name or not detections:
            continue
        frame_path = recording / frame_name
        if not frame_path.exists():
            continue
        frame = cv.imread(str(frame_path))
        if frame is None:
            continue
        for det in detections:
            x0, y0, x1, y1 = det[0], det[1], det[2], det[3]
            conf = det[4] if len(det) > 4 else 0.0
            identity = classifier.classify(frame, (x0, y0, x1, y1))
            n_det += 1
            name_hist[identity.name or "—"] += 1
            if identity.level is None:
                level_abstain += 1
            else:
                level_produced += 1
            if limit and len(cards) >= limit:
                continue
            ix0 = max(0, int(x0) - 4)
            iy0 = max(0, int(y0) - 4)
            ix1 = min(frame.shape[1], int(x1) + 4)
            iy1 = min(frame.shape[0], int(y1) + 4)
            crop = frame[iy0:iy1, ix0:ix1]
            name_cls = "ok" if identity.name else "warn"
            cards.append(
                {
                    "img": _png_data_uri(crop, scale=2),
                    "html": (
                        f"<span class='{name_cls}'>"
                        f"{identity.name or 'abstain'}</span>"
                        f" ({identity.score:.2f}/±{identity.margin:.2f})<br>"
                        f"<span class='k'>level</span> "
                        f"{identity.level if identity.level is not None else '—'}"
                        f" (±{identity.level_margin:.3f})<br>"
                        f"<span class='dim'>{frame_name} conf={conf:.2f}"
                        f" h={iy1 - iy0}px</span>"
                    ),
                }
            )

    print("=" * 72)
    print(f"REVIEW EVAL (recording {recording.name})")
    print("=" * 72)
    print(
        "No ground truth: this is a review sheet for the user to label.\n"
        "Detections come from the recorded telemetry (real in-the-wild tags,\n"
        "including the hard distant/occluded cases the crops set discards).\n"
    )
    if n_det == 0:
        print("No detections with saved frames found in this recording.")
        return
    print(f"classified {n_det} detections across saved frames")
    lvl_total = level_produced + level_abstain
    print(
        f"NAME predicted: {n_det - name_hist['—']}/{n_det} "
        f"({100 * (n_det - name_hist['—']) / n_det:.1f}%), "
        f"abstained: {name_hist['—']}"
    )
    print(
        f"LEVEL produced: {level_produced}/{lvl_total} "
        f"({100 * level_produced / lvl_total:.1f}%), "
        f"abstained: {level_abstain}"
    )
    print("name distribution:")
    for name, count in sorted(name_hist.items(), key=lambda kv: -kv[1]):
        print(f"  {name:>18}: {count}")

    sheet = OUT_DIR / f"review_{recording.name}.html"
    _write_sheet(
        sheet,
        f"Nametag classifier — review {recording.name}",
        "Classifier predictions on recorded detections. NO ground truth — "
        "read the tag yourself and confirm name + level. These include the "
        "hard distant/occluded cases the crops agreement set never contains.",
        cards,
    )
    print(f"\nContact sheet: {sheet}  ({len(cards)} crops shown)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode")

    crops = sub.add_parser("crops", help="agreement + separation on crops")
    crops.add_argument("--crops-dir", default="labels_out/crops", type=Path)
    crops.add_argument(
        "--sheet", action="store_true", help="also write an HTML contact sheet"
    )

    review = sub.add_parser("review", help="contact sheet from a recording")
    review.add_argument("recording", type=Path)
    review.add_argument(
        "--limit", type=int, default=400, help="max crops in the sheet"
    )

    args = parser.parse_args()
    if args.mode == "review":
        evaluate_review(args.recording, args.limit)
    else:
        # Default (no subcommand) == crops without a sheet.
        crops_dir = getattr(args, "crops_dir", Path("labels_out/crops"))
        evaluate_crops(crops_dir, getattr(args, "sheet", False))


if __name__ == "__main__":
    main()
