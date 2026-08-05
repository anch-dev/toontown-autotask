"""Evaluate ``TTCNametagClassifier`` — cog NAME vs level DIGIT, reported apart.

The YOLO nametag *detector* is reliable; the *classifier* (which cog, what
level) is suspected weak, and the user's specific hypothesis is that the
level digit is where it fails while the name is usually right. This script
measures that as honestly as the available data allows, keeping the two
fields strictly separate.

Data reality (read before trusting any number here)
----------------------------------------------------
Three sources, only one of which is real ground truth:

* ``nametag_ground_truth.json`` — **the one that matters.** 144 recorded
  detections, stratified by tag height, with the cog name and level READ BY
  EYE off rendered contact sheets (2026-07-27). Independent of the matcher,
  and uniquely it also labels the detections that are *not cog tags at all*
  (the F1 coordinate thought-bubble, toon nametags, the off-screen edge
  indicator), which is the only way to measure false identification. Use
  ``labelled`` mode. Note the frames live under ``recordings/``, which is
  local-only and never committed.
* ``labels_out/crops/<dept>_<name>/`` — tag crops sorted into per-cog folders
  by ``label_nametags.py``. That labeller is the SAME template-matching family
  the classifier uses, so folder == a *proxy* label: agreement with it is an
  upper bound / self-consistency check, not true accuracy. It is also the
  labeller's *accepted* set only (tag_h >= 30, high band score) — the easy,
  close, unoccluded subset. The hard cases (distant < 30 px tags, info-bubble
  occlusion) were discarded and carry no label at all. Treat a perfect score
  here as "no regression", never as evidence of field accuracy: the previous
  classifier scored 246/248 on it while getting 15 of 42 in-the-wild names
  WRONG.
* Recorded detections with no labels — a review sheet to eyeball, nothing more.

Deliverables:

1. labelled mode: NAME recall / wrong / precision, false-ID rate on non-cog
   detections, and LEVEL accuracy — all against real ground truth.
2. crops mode: agreement vs the proxy folder label per tag-height bin, plus
   the NAME-margin vs LEVEL-margin **signal separation** contrast.
3. review mode: contact sheet from a recording for labelling more cases.

Everything runs torch-free on CPU (cv2 template matching only), so it works
offline with no GPU / no YOLO runtime.

Usage
-----
    python evaluate_nametag_classifier.py                 # labelled mode
    python evaluate_nametag_classifier.py labelled --sheet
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

from ttbot.perception.generate_nametags import COGS
from ttbot.perception.nametag_classifier import TTCNametagClassifier, TTC_COG_NAMES


OUT_DIR = Path("eval_out")
CROP_PAD = 3  # label_nametags.py saves tag crops with this much border
GROUND_TRUTH = Path(__file__).resolve().parent.parent / "eval" / "nametag_ground_truth.json"
# Ground-truth labels that mean "this detection is not a cog nametag": naming
# any of them is a FALSE IDENTIFICATION, and abstaining is the right answer.
NON_COG_LABELS = {"bubble", "toon", "edge"}
UNREADABLE = "?"  # a real tag whose name line no human could read either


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
# labelled mode — the only real accuracy measurement
# --------------------------------------------------------------------------


def evaluate_labelled(path: Path, write_sheet: bool, **classifier_kwargs) -> None:
    """Score the classifier against hand-read labels.

    Four numbers, none of which the crops set can produce:

    ``recall``    of the readable cog tags, how many got the right name.
    ``wrong``     of the readable cog tags, how many got a DIFFERENT name.
                  This is the number the proxy-labelled crops set reported as
                  zero while the true value was 15/42.
    ``false-ID``  of the detections that are not cog tags at all, how many
                  were named anyway. Abstaining on these is correct, so they
                  belong in precision, not in recall's denominator.
    ``level``     accuracy over correctly-named tags whose level was legible.
    """
    if not path.exists():
        raise SystemExit(f"no ground-truth file at {path}")
    truth = json.loads(path.read_text(encoding="utf-8"))
    classifier = TTCNametagClassifier(read_levels=True, **classifier_kwargs)

    correct = wrong = abstain = 0
    false_id = non_cog = 0
    unreadable = missing = 0
    level_ok = level_wrong = level_abstain = 0
    by_bin: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])
    mistakes: list[str] = []
    cards: list[dict] = []

    for entry in truth["detections"]:
        frame_path = Path("recordings") / entry["recording"] / entry["frame"]
        frame = cv.imread(str(frame_path)) if frame_path.exists() else None
        if frame is None:
            missing += 1
            continue
        box = tuple(entry["box"])
        identity = classifier.classify(frame, box)
        label = entry["name"]

        if label in NON_COG_LABELS:
            non_cog += 1
            if identity.name is not None:
                false_id += 1
                mistakes.append(
                    f"  #{entry['id']:>3} {label:>6} -> named "
                    f"{identity.name} ({identity.score:.2f})"
                )
            verdict = ("abstained (correct)", "ok")
            if identity.name is not None:
                verdict = (f"FALSE ID: {identity.name}", "bad")
        elif label == UNREADABLE:
            unreadable += 1
            continue
        else:
            bin_key = (int(entry["tag_height"]) // 10) * 10
            by_bin[bin_key][0] += 1
            if identity.name is None:
                abstain += 1
                by_bin[bin_key][2] += 1
                verdict = ("abstain", "warn")
            elif identity.name == label:
                correct += 1
                by_bin[bin_key][1] += 1
                verdict = ("correct", "ok")
            else:
                wrong += 1
                mistakes.append(
                    f"  #{entry['id']:>3} {label} -> {identity.name} "
                    f"({identity.score:.2f}/±{identity.margin:.2f})"
                )
                verdict = (f"WRONG (said {identity.name})", "bad")

            if entry.get("level") is not None and identity.name == label:
                if identity.level is None:
                    level_abstain += 1
                elif identity.level == entry["level"]:
                    level_ok += 1
                else:
                    level_wrong += 1

        if write_sheet:
            x0, y0, x1, y1 = (int(v) for v in box)
            crop = frame[
                max(0, y0 - 4) : min(frame.shape[0], y1 + 4),
                max(0, x0 - 4) : min(frame.shape[1], x1 + 4),
            ]
            cards.append(
                {
                    "img": _png_data_uri(crop, scale=2),
                    "html": (
                        f"<span class='k'>truth</span> {label}"
                        f"{'' if entry.get('level') is None else ' L' + str(entry['level'])}"
                        f"<br><span class='{verdict[1]}'>{verdict[0]}</span><br>"
                        f"<span class='k'>level</span> "
                        f"{identity.level if identity.level is not None else '—'}"
                        f"<br><span class='dim'>#{entry['id']} "
                        f"h={entry['tag_height']:.0f}px</span>"
                    ),
                }
            )

    print("=" * 72)
    print("LABELLED EVAL (nametag_ground_truth.json) — real ground truth")
    print("=" * 72)
    if missing:
        print(
            f"NOTE: {missing} entries skipped — their recording frames are "
            "not on this machine\n(recordings/ is local-only and never "
            "committed).\n"
        )
    total = correct + wrong + abstain
    if total == 0:
        print("No labelled detections resolved. Nothing to report.")
        return
    print(
        f"NAME over {total} readable cog tags: "
        f"correct={correct} ({100 * correct / total:.0f}%) "
        f"wrong={wrong} ({100 * wrong / total:.0f}%) "
        f"abstain={abstain} ({100 * abstain / total:.0f}%)"
    )
    produced = correct + wrong
    if produced:
        print(
            f"  precision (of the names it DID produce): "
            f"{100 * correct / produced:.0f}%"
        )
    if non_cog:
        print(
            f"FALSE ID over {non_cog} non-cog detections "
            f"(bubble / toon / edge): {false_id} "
            f"({100 * false_id / non_cog:.0f}%) — abstaining is correct here"
        )
    if unreadable:
        print(f"({unreadable} tags excluded: unreadable by a human either)")

    print("\nBy tag-height bin (proximity proxy):")
    for bin_key in sorted(by_bin):
        n, cc, ab = by_bin[bin_key]
        print(
            f"  {bin_key:>3}-{bin_key + 9}px: n={n:>3} "
            f"correct={100 * cc / n:3.0f}% abstain={100 * ab / n:3.0f}% "
            f"wrong={100 * (n - cc - ab) / n:3.0f}%"
        )

    level_total = level_ok + level_wrong + level_abstain
    if level_total:
        print(
            f"\nLEVEL over {level_total} correctly-named tags with a legible "
            f"level:\n  correct={level_ok} ({100 * level_ok / level_total:.0f}%) "
            f"wrong={level_wrong} abstain={level_abstain}"
        )

    if mistakes:
        print("\nMistakes:")
        for line in mistakes:
            print(line)

    if write_sheet:
        sheet = OUT_DIR / "labelled_review.html"
        _write_sheet(
            sheet,
            "Nametag classifier — hand-labelled ground truth",
            "Hand-read labels vs classifier prediction. Green=correct or a "
            "correct abstention on a non-cog detection, red=wrong name or a "
            "false ID, magenta=abstained on a real tag.",
            cards,
        )
        print(f"\nContact sheet: {sheet}  ({len(cards)} detections)")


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
    level_produced = level_abstain = level_deduced = 0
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
                # An infinite margin means the level was DEDUCED from the
                # spawn table (a tier-3 cog on a 1-3 street can only be L3),
                # not read off pixels. Keep it out of a distribution that is
                # meant to describe pixel evidence.
                if identity.level_margin != float("inf"):
                    level_margins.append(identity.level_margin)
                else:
                    level_deduced += 1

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
        "upper bound on the EASY subset, not independent accuracy -- the\n"
        "previous classifier scored 246/248 here while getting 15 of 42\n"
        "in-the-wild names WRONG. For real accuracy use `labelled` mode.\n"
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

    classifier_ref = TTCNametagClassifier()
    print("\nLEVEL (this set has no level labels — see `labelled` mode):")
    lvl_total = level_produced + level_abstain
    print(
        f"  produced a level: {level_produced}/{lvl_total} "
        f"({100 * level_produced / lvl_total:.1f}%); "
        f"abstained (None): {level_abstain} "
        f"({100 * level_abstain / lvl_total:.1f}%)"
    )
    if level_deduced:
        print(
            f"  of those, {level_deduced} were DEDUCED from the spawn table "
            "rather than read:\n    a tier-3 cog on a levels-1-3 street has "
            "only one possible level, so naming it\n    settles the level too."
        )

    print("\nSIGNAL SEPARATION — where confidence collapses (winner vs runner-up):")
    print(f"  NAME  margin: {_fmt(_stats(name_margins))}")
    print(f"  LEVEL margin: {_fmt(_stats(level_margins))}  (deduced levels excluded)")
    name_p50 = statistics.median(name_margins) if name_margins else 0.0
    level_p50 = statistics.median(level_margins) if level_margins else 0.0
    if level_p50 > 0:
        print(
            f"  -> the level digit separates its <= "
            f"{len(range(*classifier_ref.level_range)) + 1} candidates ~"
            f"{name_p50 / level_p50:.0f}x more weakly than the name separates "
            f"its {len(classifier_ref.cogs)}:\n     the digit is still the "
            f"weak field (accept threshold {classifier_ref.level_margin})."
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

    labelled = sub.add_parser(
        "labelled", help="accuracy vs hand-read ground truth (the real one)"
    )
    labelled.add_argument("--truth", default=GROUND_TRUTH, type=Path)
    labelled.add_argument(
        "--sheet", action="store_true", help="also write an HTML contact sheet"
    )
    labelled.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=None,
        help="scale multipliers to sweep (default: the classifier's own)",
    )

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
    elif args.mode == "crops":
        evaluate_crops(args.crops_dir, args.sheet)
    else:
        # Default (no subcommand) == labelled mode: the only real accuracy.
        kwargs = {}
        if getattr(args, "scales", None):
            kwargs["scales"] = tuple(args.scales)
        evaluate_labelled(
            getattr(args, "truth", GROUND_TRUTH),
            getattr(args, "sheet", False),
            **kwargs,
        )


if __name__ == "__main__":
    main()
