"""Build a one-class YOLO dataset from the nametag pseudo-labels.

Accepted and unknown non-edge detections are both treated as class 0
(`nametag`). Off-screen edge indicators remain unlabelled negatives.

The split is made on recording segments, rather than individual frames, so
adjacent frames cannot leak between training and validation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import cv2 as cv


TIMESTAMP_RE = re.compile(r"(\d+)\.png$", re.IGNORECASE)


def timestamp(path: Path) -> int:
    match = TIMESTAMP_RE.search(path.name)
    if not match:
        raise ValueError(f"frame name has no millisecond timestamp: {path.name}")
    return int(match.group(1))


def recording_segments(paths: list[Path], gap_ms: int) -> list[list[Path]]:
    segments: list[list[Path]] = []
    current: list[Path] = []
    for path in sorted(paths, key=timestamp):
        if current and timestamp(path) - timestamp(current[-1]) > gap_ms:
            segments.append(current)
            current = []
        current.append(path)
    if current:
        segments.append(current)
    return segments


def link_or_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def yolo_line(box: list[int], width: int, height: int) -> str | None:
    x, y, w, h = box
    x0 = max(0, min(width, x))
    y0 = max(0, min(height, y))
    x1 = max(0, min(width, x + w))
    y1 = max(0, min(height, y + h))
    if x1 <= x0 or y1 <= y0:
        return None
    return (
        f"0 {(x0 + x1) / (2 * width):.6f} "
        f"{(y0 + y1) / (2 * height):.6f} "
        f"{(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, default=Path("debug_frames"))
    parser.add_argument("--labels", type=Path, default=Path("labels_out/labels.json"))
    parser.add_argument("--output", type=Path, default=Path("datasets/nametags_ttc"))
    parser.add_argument(
        "--segment-gap-ms",
        type=int,
        default=2000,
        help="timestamp gap that starts a new recording segment",
    )
    args = parser.parse_args()

    labels: dict[str, list[dict]] = json.loads(args.labels.read_text())
    paths = [args.frames / name for name in labels]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} source frames are missing; first: {missing[0]}")

    segments = recording_segments(paths, args.segment_gap_ms)
    if len(segments) < 2:
        raise SystemExit("need at least two recording segments for a leakage-safe split")

    validation_names = {path.name for path in segments[-1]}
    counts = {
        "train_frames": 0,
        "val_frames": 0,
        "train_boxes": 0,
        "val_boxes": 0,
        "accepted_boxes": 0,
        "unknown_boxes": 0,
        "excluded_edge_boxes": 0,
    }

    for split in ("train", "val"):
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)

    for source in paths:
        split = "val" if source.name in validation_names else "train"
        frame = cv.imread(str(source), cv.IMREAD_COLOR)
        if frame is None:
            raise SystemExit(f"could not read frame: {source}")
        height, width = frame.shape[:2]

        lines: list[str] = []
        for result in labels[source.name]:
            if result["edge_indicator"]:
                counts["excluded_edge_boxes"] += 1
                continue
            line = yolo_line(result["match_bbox"], width, height)
            if line is not None:
                lines.append(line)
                key = "accepted_boxes" if result["accepted"] else "unknown_boxes"
                counts[key] += 1

        image_out = args.output / "images" / split / source.name
        label_out = args.output / "labels" / split / f"{source.stem}.txt"
        link_or_copy(source, image_out)
        label_out.write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[f"{split}_frames"] += 1
        counts[f"{split}_boxes"] += len(lines)

    dataset_root = args.output.resolve().as_posix()
    (args.output / "data.yaml").write_text(
        f"path: {dataset_root}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: nametag\n"
    )
    (args.output / "manifest.json").write_text(
        json.dumps(
            {
                "source_labels": str(args.labels),
                "segment_gap_ms": args.segment_gap_ms,
                "segments": [
                    {
                        "frames": len(segment),
                        "first": segment[0].name,
                        "last": segment[-1].name,
                        "split": "val" if index == len(segments) - 1 else "train",
                    }
                    for index, segment in enumerate(segments)
                ],
                "counts": counts,
            },
            indent=2,
        )
        + "\n"
    )

    print(json.dumps(counts, indent=2))
    print(f"dataset: {args.output / 'data.yaml'}")


if __name__ == "__main__":
    main()
