"""Bubble-occlusion augmentation for the nametag YOLO dataset (FM-2 fix).

The game renders a large white coordinate "info bubble" attached to the toon
which partially occludes cog nametags exactly when a cog is close and
near-center. The template-matching labeler only ever labeled fully visible
tags, so the detector never learned partial occlusion and detection dies in
fatal approach windows.

This module has two subcommands:

``harvest``
    Segment real info-bubble patches (BGRA, alpha = bubble mask including the
    black scalloped outline) out of recorded frames under ``recordings/*``.
    Frames are only used when the recording telemetry shows no live nametag
    detection near the bubble in a +/-600 ms neighbourhood, so patches do not
    smuggle in unlabeled tag fragments.

``build``
    Take the base dataset produced by ``prepare_nametag_yolo.py`` and write an
    augmented copy: all original images/labels are kept, and for every train
    frame with labels extra variants are generated with a harvested bubble
    composited so that a randomly chosen tag is partially occluded. Label
    boxes are kept unchanged for occluded tags up to ``--max-occlusion``
    coverage (default 0.70); labels covered more than that are dropped.
    Random enlarged bubbles emulate the squished-camera case. An occluded
    variant of the validation split is also produced (``images/val_occl``)
    with its own yaml for measuring occlusion robustness; the primary
    ``data.yaml`` keeps the original validation split so mAP stays comparable
    with the old model.

    Zoom-crop variants are also generated: the template-matching labeler only
    ever produced one tag scale (~105x50 px), which left the detector blind
    to the larger tags rendered by close cogs — exactly the fatal-approach
    geometry (confirmed by paste experiments: a close-range tag becomes
    detectable once shrunk to ~105 px wide). Each zoom variant crops a
    sub-window around a labeled tag and resizes it back to full frame,
    scaling tags by 1.25-2.1x; half the zoom variants get a bubble occlusion
    on top. Off-screen-indicator boxes (from ``labels_out/labels.json``) must
    stay outside the crop window so unlabeled indicator tags are never moved
    into mid-frame as false negatives.

Typical usage::

    .\\venv\\Scripts\\python.exe augment_bubble_occlusion.py harvest
    .\\venv\\Scripts\\python.exe augment_bubble_occlusion.py build
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np


# ---------------------------------------------------------------------------
# harvest
# ---------------------------------------------------------------------------

# The bubble floats above/right of the toon; search a generous region so the
# enlarged squished-camera bubble is captured too.
SEARCH_X0, SEARCH_Y0, SEARCH_X1, SEARCH_Y1 = 300, 5, 730, 370


def load_frame_detections(recording: Path) -> dict[str, list[list[float]]] | None:
    """Map frame name -> union of detection boxes within +/-600 ms."""
    telemetry = recording / "telemetry.jsonl"
    if not telemetry.exists():
        return None
    ticks: list[tuple[float, str | None, list[list[float]]]] = []
    with telemetry.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            detections = record.get("detections") or []
            boxes = [d[:4] for d in detections]
            ticks.append((record["t_ms"], record.get("frame"), boxes))
    result: dict[str, list[list[float]]] = {}
    times = [t for t, _, _ in ticks]
    for index, (t_ms, frame, _) in enumerate(ticks):
        if not frame:
            continue
        nearby: list[list[float]] = []
        for jndex in range(index, -1, -1):
            if t_ms - times[jndex] > 600:
                break
            nearby.extend(ticks[jndex][2])
        for jndex in range(index + 1, len(ticks)):
            if times[jndex] - t_ms > 600:
                break
            nearby.extend(ticks[jndex][2])
        result[frame] = nearby
    return result


def segment_bubble(frame: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Find the info bubble; return (alpha mask, xywh bbox) in frame coords."""
    height, width = frame.shape[:2]
    x0, y0 = SEARCH_X0, SEARCH_Y0
    x1, y1 = min(SEARCH_X1, width), min(SEARCH_Y1, height)
    roi = frame[y0:y1, x0:x1]
    channel_min = roi.min(axis=2)
    channel_max = roi.max(axis=2)
    white = ((channel_min > 190) & (channel_max.astype(int) - channel_min < 40)).astype(
        np.uint8
    ) * 255
    white = cv.morphologyEx(
        white, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    )
    count, labels, stats, _ = cv.connectedComponentsWithStats(white, connectivity=8)
    best = None
    for index in range(1, count):
        area = stats[index, cv.CC_STAT_AREA]
        if area < 6000:
            continue
        if best is None or area > stats[best, cv.CC_STAT_AREA]:
            best = index
    if best is None:
        return None

    component = (labels == best).astype(np.uint8) * 255
    contours, _ = cv.findContours(component, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv.contourArea)
    filled = np.zeros_like(component)
    cv.drawContours(filled, [contour], -1, 255, cv.FILLED)

    bx, by, bw, bh = cv.boundingRect(contour)
    if not (120 <= bw <= 430 and 100 <= bh <= 365):
        return None
    # Touching the ROI border means the bubble is clipped; skip partial crops
    # except at the very top of the screen (bubble can legitimately clip there,
    # but such a crop would have a straight synthetic edge — skip those too).
    if bx <= 1 or by <= 1 or bx + bw >= (x1 - x0) - 1 or by + bh >= (y1 - y0) - 1:
        return None

    inside = filled > 0
    filled_area = int(inside.sum())
    if filled_area < 9000:
        return None
    gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
    dark_fraction = float(((gray < 90) & inside).sum()) / filled_area
    white_fraction = float((white > 0)[inside].sum()) / filled_area
    solidity = filled_area / max(1.0, cv.contourArea(cv.convexHull(contour)))
    # Real bubbles: mostly white, some black text/outline pixels, scalloped but
    # convex-ish outline. Clouds have no dark interior; signs are not white.
    if not (0.015 <= dark_fraction <= 0.30):
        return None
    if white_fraction < 0.60 or solidity < 0.80:
        return None

    # Grow the mask to take in the black scalloped outline, then feather.
    alpha = cv.dilate(
        filled, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)), iterations=1
    )
    full_alpha = np.zeros((height, width), dtype=np.uint8)
    full_alpha[y0:y1, x0:x1] = alpha
    ax, ay, aw, ah = cv.boundingRect(alpha)
    return full_alpha, (x0 + ax, y0 + ay, aw, ah)


def boxes_intersect(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def harvest(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    total_saved = 0
    for recording in sorted(args.recordings.iterdir()):
        if not recording.is_dir():
            continue
        detections_by_frame = load_frame_detections(recording)
        if detections_by_frame is None:
            continue
        frames = sorted(recording.glob("rec_*.png"))
        rng.shuffle(frames)
        saved = 0
        for frame_path in frames:
            if saved >= args.per_recording:
                break
            frame = cv.imread(str(frame_path), cv.IMREAD_COLOR)
            if frame is None:
                continue
            found = segment_bubble(frame)
            if found is None:
                continue
            alpha, (bx, by, bw, bh) = found
            guard = (bx - 40, by - 40, bx + bw + 40, by + bh + 40)
            nearby = detections_by_frame.get(frame_path.name)
            if nearby is None:
                continue  # frame not in telemetry; cannot verify it is tag-free
            if any(boxes_intersect(guard, tuple(box)) for box in nearby):
                continue
            patch = np.dstack(
                [frame[by : by + bh, bx : bx + bw], alpha[by : by + bh, bx : bx + bw]]
            )
            name = f"{recording.name}_{frame_path.stem}.png"
            cv.imwrite(str(args.output / name), patch)
            manifest.append(
                {"patch": name, "source": str(frame_path), "bbox": [bx, by, bw, bh]}
            )
            saved += 1
            total_saved += 1
        print(f"{recording.name}: saved {saved} bubble patches")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"total: {total_saved} patches -> {args.output}")


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def read_yolo_labels(path: Path, width: int, height: int) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    if not path.exists():
        return boxes
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        _, cx, cy, w, h = (float(value) for value in parts)
        boxes.append(
            (
                (cx - w / 2) * width,
                (cy - h / 2) * height,
                (cx + w / 2) * width,
                (cy + h / 2) * height,
            )
        )
    return boxes


def yolo_lines(boxes: list[tuple[float, float, float, float]], width: int, height: int) -> str:
    lines = []
    for x0, y0, x1, y1 in boxes:
        lines.append(
            f"0 {(x0 + x1) / (2 * width):.6f} {(y0 + y1) / (2 * height):.6f} "
            f"{(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def link_or_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


class BubbleBank:
    def __init__(self, directory: Path) -> None:
        self.patches: list[np.ndarray] = []
        for path in sorted(directory.glob("*.png")):
            patch = cv.imread(str(path), cv.IMREAD_UNCHANGED)
            if patch is not None and patch.ndim == 3 and patch.shape[2] == 4:
                self.patches.append(patch)
        if not self.patches:
            raise SystemExit(f"no BGRA bubble patches found in {directory}")

    def sample(self, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
        """Return (bgr, float alpha in [0,1]) at a random realistic scale."""
        patch = self.patches[rng.randrange(len(self.patches))]
        if rng.random() < 0.25:
            scale = rng.uniform(1.35, 1.9)  # enlarged squished-camera bubble
        else:
            scale = rng.uniform(0.85, 1.35)
        if scale != 1.0:
            patch = cv.resize(
                patch,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv.INTER_LINEAR if scale > 1 else cv.INTER_AREA,
            )
        bgr = patch[:, :, :3]
        alpha = patch[:, :, 3].astype(np.float32) / 255.0
        alpha = cv.GaussianBlur(alpha, (3, 3), 0)
        return bgr, alpha


def paste(
    image: np.ndarray, bgr: np.ndarray, alpha: np.ndarray, x: int, y: int
) -> np.ndarray | None:
    """Composite the patch with its top-left at (x, y); returns the new alpha
    accumulated into a full-frame occupancy mask, or None if fully off-screen."""
    height, width = image.shape[:2]
    ph, pw = alpha.shape[:2]
    dx0, dy0 = max(0, x), max(0, y)
    dx1, dy1 = min(width, x + pw), min(height, y + ph)
    if dx1 <= dx0 or dy1 <= dy0:
        return None
    sx0, sy0 = dx0 - x, dy0 - y
    sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
    region_alpha = alpha[sy0:sy1, sx0:sx1][:, :, None]
    image[dy0:dy1, dx0:dx1] = (
        region_alpha * bgr[sy0:sy1, sx0:sx1] + (1 - region_alpha) * image[dy0:dy1, dx0:dx1]
    ).astype(np.uint8)
    occupancy = np.zeros((height, width), dtype=np.float32)
    occupancy[dy0:dy1, dx0:dx1] = alpha[sy0:sy1, sx0:sx1]
    return occupancy


def coverage(box: tuple[float, float, float, float], occupancy: np.ndarray) -> float:
    x0, y0 = int(max(0, box[0])), int(max(0, box[1]))
    x1 = int(min(occupancy.shape[1], box[2]))
    y1 = int(min(occupancy.shape[0], box[3]))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float((occupancy[y0:y1, x0:x1] > 0.5).mean())


def sample_target_coverage(rng: random.Random) -> float:
    roll = rng.random()
    if roll < 0.20:
        return rng.uniform(0.05, 0.20)
    if roll < 0.65:
        return rng.uniform(0.20, 0.50)
    if roll < 0.90:
        return rng.uniform(0.50, 0.70)
    return rng.uniform(0.70, 0.90)  # label gets dropped: tag effectively hidden


def occlusion_positions(
    rng: random.Random,
    tag: tuple[float, float, float, float],
    patch_shape: tuple[int, int],
    frame_shape: tuple[int, int],
) -> tuple[int, int]:
    """Random top-left for the patch so its bbox overlaps the tag box."""
    ph, pw = patch_shape
    height, width = frame_shape
    x = int(rng.uniform(tag[0] - pw + 8, tag[2] - 8))
    y = int(rng.uniform(tag[1] - ph + 8, tag[3] - 8))
    # Keep at least 60% of the patch on screen.
    x = max(int(-0.4 * pw), min(width - int(0.6 * pw), x))
    y = max(int(-0.4 * ph), min(height - int(0.6 * ph), y))
    return x, y


def occlude_frame(
    rng: random.Random,
    image: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    bank: BubbleBank,
    max_occlusion: float,
    stats: dict,
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]] | None:
    """Composite one tag-anchored bubble (plus optional background bubble)."""
    height, width = image.shape[:2]
    out = image.copy()
    occupancy = np.zeros((height, width), dtype=np.float32)

    if boxes:
        anchor = boxes[rng.randrange(len(boxes))]
        target = sample_target_coverage(rng)
        bgr, alpha = bank.sample(rng)
        best: tuple[float, int, int] | None = None
        for _ in range(40):
            x, y = occlusion_positions(rng, anchor, alpha.shape[:2], (height, width))
            trial = np.zeros((height, width), dtype=np.float32)
            ph, pw = alpha.shape[:2]
            dx0, dy0 = max(0, x), max(0, y)
            dx1, dy1 = min(width, x + pw), min(height, y + ph)
            if dx1 <= dx0 or dy1 <= dy0:
                continue
            trial[dy0:dy1, dx0:dx1] = alpha[dy0 - y : dy1 - y, dx0 - x : dx1 - x]
            got = coverage(anchor, trial)
            score = abs(got - target)
            if best is None or score < best[0]:
                best = (score, x, y)
                if score < 0.03:
                    break
        if best is None:
            return None
        _, x, y = best
        occ = paste(out, bgr, alpha, x, y)
        if occ is None:
            return None
        occupancy = np.maximum(occupancy, occ)

    # Occasionally add a bubble at the natural toon-attached position as pure
    # background context (must not meaningfully cover any tag).
    if rng.random() < (0.35 if boxes else 1.0):
        bgr, alpha = bank.sample(rng)
        for _ in range(20):
            x = int(rng.uniform(390, 620) - alpha.shape[1] / 2)
            y = int(rng.uniform(70, 250) - alpha.shape[0] / 2)
            trial = np.zeros((height, width), dtype=np.float32)
            ph, pw = alpha.shape[:2]
            dx0, dy0 = max(0, x), max(0, y)
            dx1, dy1 = min(width, x + pw), min(height, y + ph)
            if dx1 <= dx0 or dy1 <= dy0:
                continue
            trial[dy0:dy1, dx0:dx1] = alpha[dy0 - y : dy1 - y, dx0 - x : dx1 - x]
            if all(coverage(box, trial) < 0.05 for box in boxes):
                occ = paste(out, bgr, alpha, x, y)
                if occ is not None:
                    occupancy = np.maximum(occupancy, occ)
                break

    kept: list[tuple[float, float, float, float]] = []
    for box in boxes:
        covered = coverage(box, occupancy)
        if covered > max_occlusion:
            stats["dropped_labels"] += 1
            stats["coverage_dropped"].append(round(covered, 3))
            continue
        if covered > 0.01:
            stats["occluded_labels"] += 1
            stats["coverage_kept"].append(round(covered, 3))
        kept.append(box)
    return out, kept


def load_indicator_boxes(labels_json: Path) -> dict[str, list[tuple[float, float, float, float]]]:
    """Frame name -> xyxy boxes of off-screen edge indicators (unlabeled)."""
    result: dict[str, list[tuple[float, float, float, float]]] = {}
    if not labels_json.exists():
        return result
    data = json.loads(labels_json.read_text())
    for name, entries in data.items():
        boxes = []
        for entry in entries:
            if entry.get("edge_indicator"):
                x, y, w, h = entry["match_bbox"]
                boxes.append((float(x), float(y), float(x + w), float(y + h)))
        if boxes:
            result[name] = boxes
    return result


def zoom_crop(
    rng: random.Random,
    image: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    indicator_boxes: list[tuple[float, float, float, float]],
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]] | None:
    """Crop a window around a random tag and resize back to full frame,
    scaling tags up by 1.25-2.1x to emulate the close-range camera. The
    window must fully contain the anchor tag and exclude all indicator boxes.
    Other tags cut by the window edge are dropped when <60% remains inside."""
    height, width = image.shape[:2]
    anchor = boxes[rng.randrange(len(boxes))]
    for _ in range(40):
        zoom = rng.uniform(1.25, 2.1)
        cw, ch = width / zoom, height / zoom
        aw, ah = anchor[2] - anchor[0], anchor[3] - anchor[1]
        if aw >= cw - 8 or ah >= ch - 8:
            continue
        x0 = rng.uniform(max(0.0, anchor[2] + 4 - cw), min(width - cw, anchor[0] - 4))
        y0 = rng.uniform(max(0.0, anchor[3] + 4 - ch), min(height - ch, anchor[1] - 4))
        window = (x0, y0, x0 + cw, y0 + ch)
        if any(boxes_intersect(window, ind) for ind in indicator_boxes):
            continue
        cropped = image[int(y0) : int(y0 + ch), int(x0) : int(x0 + cw)]
        zoomed = cv.resize(cropped, (width, height), interpolation=cv.INTER_LINEAR)
        sx = width / cropped.shape[1]
        sy = height / cropped.shape[0]
        kept: list[tuple[float, float, float, float]] = []
        for box in boxes:
            ix0, iy0 = max(box[0], window[0]), max(box[1], window[1])
            ix1, iy1 = min(box[2], window[2]), min(box[3], window[3])
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inside = (ix1 - ix0) * (iy1 - iy0)
            if inside / max(1.0, (box[2] - box[0]) * (box[3] - box[1])) < 0.60:
                continue
            kept.append(
                (
                    (ix0 - int(x0)) * sx,
                    (iy0 - int(y0)) * sy,
                    (ix1 - int(x0)) * sx,
                    (iy1 - int(y0)) * sy,
                )
            )
        if not kept:
            continue
        return zoomed, kept
    return None


def build(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    bank = BubbleBank(args.patches)
    indicators = load_indicator_boxes(args.labels_json)
    print(f"loaded {len(bank.patches)} bubble patches")

    base = args.base
    out = args.output
    stats = {
        "train_original_frames": 0,
        "train_augmented_frames": 0,
        "train_zoom_frames": 0,
        "train_original_boxes": 0,
        "train_augmented_boxes": 0,
        "train_zoom_boxes": 0,
        "val_frames": 0,
        "val_boxes": 0,
        "val_occl_frames": 0,
        "val_occl_boxes": 0,
        "occluded_labels": 0,
        "dropped_labels": 0,
        "coverage_kept": [],
        "coverage_dropped": [],
    }

    for split in ("train", "val", "val_occl"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    # --- copy originals ---------------------------------------------------
    for split in ("train", "val"):
        for image_path in sorted((base / "images" / split).glob("*.png")):
            label_path = base / "labels" / split / f"{image_path.stem}.txt"
            link_or_copy(image_path, out / "images" / split / image_path.name)
            link_or_copy(label_path, out / "labels" / split / label_path.name)
            box_count = len(
                [l for l in label_path.read_text().splitlines() if l.strip()]
            )
            if split == "train":
                stats["train_original_frames"] += 1
                stats["train_original_boxes"] += box_count
            else:
                stats["val_frames"] += 1
                stats["val_boxes"] += box_count

    # --- augmented train variants ----------------------------------------
    for image_path in sorted((base / "images" / "train").glob("*.png")):
        image = cv.imread(str(image_path), cv.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"could not read {image_path}")
        height, width = image.shape[:2]
        boxes = read_yolo_labels(
            base / "labels" / "train" / f"{image_path.stem}.txt", width, height
        )
        variants = args.variants if boxes else (1 if rng.random() < 0.30 else 0)
        for index in range(variants):
            result = occlude_frame(rng, image, boxes, bank, args.max_occlusion, stats)
            if result is None:
                continue
            augmented, kept = result
            name = f"{image_path.stem}_occl{index}"
            cv.imwrite(str(out / "images" / "train" / f"{name}.png"), augmented)
            (out / "labels" / "train" / f"{name}.txt").write_text(
                yolo_lines(kept, width, height)
            )
            stats["train_augmented_frames"] += 1
            stats["train_augmented_boxes"] += len(kept)

        # Zoom-crop variants: emulate the close-range camera (larger tags).
        if boxes:
            for index in range(args.zoom_variants):
                zoomed = zoom_crop(rng, image, boxes, indicators.get(image_path.name, []))
                if zoomed is None:
                    continue
                zoom_image, zoom_boxes = zoomed
                # Half the zoom variants also get a bubble occlusion on top,
                # matching the real fatal frames (close cog + bubble).
                if rng.random() < 0.5:
                    occluded = occlude_frame(
                        rng, zoom_image, zoom_boxes, bank, args.max_occlusion, stats
                    )
                    if occluded is not None:
                        zoom_image, zoom_boxes = occluded
                name = f"{image_path.stem}_zoom{index}"
                cv.imwrite(str(out / "images" / "train" / f"{name}.png"), zoom_image)
                (out / "labels" / "train" / f"{name}.txt").write_text(
                    yolo_lines(zoom_boxes, width, height)
                )
                stats["train_zoom_frames"] += 1
                stats["train_zoom_boxes"] += len(zoom_boxes)

    # --- occluded copy of the val split (diagnostic only) ------------------
    val_rng = random.Random(args.seed + 1)
    val_stats = {
        "occluded_labels": 0,
        "dropped_labels": 0,
        "coverage_kept": [],
        "coverage_dropped": [],
    }
    for image_path in sorted((base / "images" / "val").glob("*.png")):
        image = cv.imread(str(image_path), cv.IMREAD_COLOR)
        height, width = image.shape[:2]
        boxes = read_yolo_labels(
            base / "labels" / "val" / f"{image_path.stem}.txt", width, height
        )
        if not boxes:
            continue
        result = occlude_frame(val_rng, image, boxes, bank, args.max_occlusion, val_stats)
        if result is None:
            continue
        augmented, kept = result
        cv.imwrite(str(out / "images" / "val_occl" / image_path.name), augmented)
        (out / "labels" / "val_occl" / f"{image_path.stem}.txt").write_text(
            yolo_lines(kept, width, height)
        )
        stats["val_occl_frames"] += 1
        stats["val_occl_boxes"] += len(kept)

    dataset_root = out.resolve().as_posix()
    (out / "data.yaml").write_text(
        f"path: {dataset_root}\ntrain: images/train\nval: images/val\nnames:\n  0: nametag\n"
    )
    (out / "data_val_occl.yaml").write_text(
        f"path: {dataset_root}\ntrain: images/train\nval: images/val_occl\nnames:\n  0: nametag\n"
    )

    kept_cov = stats.pop("coverage_kept")
    dropped_cov = stats.pop("coverage_dropped")
    summary = dict(stats)
    if kept_cov:
        summary["kept_coverage_mean"] = round(float(np.mean(kept_cov)), 3)
        summary["kept_coverage_hist"] = {
            "0-0.2": sum(1 for c in kept_cov if c < 0.2),
            "0.2-0.5": sum(1 for c in kept_cov if 0.2 <= c < 0.5),
            "0.5-0.7": sum(1 for c in kept_cov if c >= 0.5),
        }
    (out / "augmentation_manifest.json").write_text(
        json.dumps(
            {
                "base": str(base),
                "patches": str(args.patches),
                "seed": args.seed,
                "variants": args.variants,
                "zoom_variants": args.zoom_variants,
                "max_occlusion": args.max_occlusion,
                "stats": summary,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2))
    print(f"dataset: {out / 'data.yaml'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_harvest = sub.add_parser("harvest", help="segment bubble patches from recordings")
    p_harvest.add_argument("--recordings", type=Path, default=Path("recordings"))
    p_harvest.add_argument("--output", type=Path, default=Path("datasets/bubble_patches"))
    p_harvest.add_argument("--per-recording", type=int, default=80)
    p_harvest.add_argument("--seed", type=int, default=7)
    p_harvest.set_defaults(func=harvest)

    p_build = sub.add_parser("build", help="build the occlusion-augmented dataset")
    p_build.add_argument("--base", type=Path, default=Path("datasets/nametags_ttc"))
    p_build.add_argument("--patches", type=Path, default=Path("datasets/bubble_patches"))
    p_build.add_argument("--output", type=Path, default=Path("datasets/nametags_ttc_occl"))
    p_build.add_argument("--variants", type=int, default=2)
    p_build.add_argument("--zoom-variants", type=int, default=2)
    p_build.add_argument("--labels-json", type=Path, default=Path("labels_out/labels.json"))
    p_build.add_argument("--max-occlusion", type=float, default=0.70)
    p_build.add_argument("--seed", type=int, default=7)
    p_build.set_defaults(func=build)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
