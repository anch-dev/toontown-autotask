"""Old-vs-new nametag model comparison on the FM-2 fatal occlusion windows.

Runs two ONNX nametag models (the original ``nametag_yolo26n_ttc.onnx`` and
the occlusion-augmented ``nametag_yolo26n_ttc_occl.onnx``) over:

(a) the three recorded fatal approach windows in which the info bubble
    partially occluded the closing cog's nametag, and
(b) a control set of ordinary driving frames from the same recordings where
    the live detector reported nothing within +/-1 s (treated as cog-free).

Per window we score the *detection rate of the closing cog's tag*: a frame is
a hit when a non-edge detection at the live confidence threshold (0.25, see
``cog_tracker.CogTracker``) overlaps the expected tag region. The expected
region is interpolated from anchor boxes taken from the live telemetry ticks
where the old model DID fire, plus visually verified end-of-window anchors
(the old model stopped firing entirely near collision, so telemetry alone
cannot describe the final second).

Both models are driven through ``cog_tracker.CogTracker`` so confidence
threshold, image size and edge-indicator filtering match live behaviour.

Usage::

    .\\venv\\Scripts\\python.exe eval_occlusion_model.py
"""

from __future__ import annotations

import argparse

from ttbot.paths import MODELS
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv

from ttbot.perception.cog_tracker import CogTracker

OLD_WEIGHTS = MODELS / "nametag_yolo26n_ttc.onnx"
NEW_WEIGHTS = MODELS / "nametag_yolo26n_ttc_occl.onnx"

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Window:
    name: str
    recording: str
    t_start: float
    t_end: float
    # (t_ms, xyxy box) anchors for the closing cog's tag. Sources: live
    # telemetry detections of the tracked tag, plus manually verified boxes
    # (marked in comments) for the occluded tail where the old model was blind.
    anchors: tuple[tuple[float, Box], ...]
    note: str = ""


WINDOWS = [
    Window(
        name="042637 Short Change",
        recording="20260722-042637",
        t_start=21_186_000,
        t_end=21_189_100,
        anchors=(
            (21_185_609, (594, 244, 663, 275)),
            (21_185_687, (619, 241, 688, 272)),
            (21_186_000, (655, 233, 731, 269)),
            (21_186_203, (626, 230, 706, 267)),
            (21_186_640, (604, 222, 660, 258)),
            (21_186_718, (614, 218, 671, 258)),
            (21_187_234, (615, 207, 684, 247)),
            (21_187_593, (642, 194, 743, 241)),
            (21_187_671, (615, 198, 689, 244)),
            (21_188_187, (620, 191, 710, 236)),
            # manual: rec_21189078.png, tag clipped by bubble at top-right
            (21_189_078, (600, 140, 700, 205)),
        ),
        note="tag half-hidden behind the bubble's right edge; collision",
    ),
    Window(
        name="025914 Penny Pincher",
        recording="20260722-025914",
        t_start=15_924_100,
        t_end=15_925_000,
        anchors=(
            (15_923_781, (186, 196, 283, 238)),
            (15_923_859, (172, 196, 271, 237)),
            (15_923_953, (152, 192, 247, 232)),
            (15_924_140, (158, 183, 260, 227)),
            (15_924_234, (194, 173, 301, 216)),
            (15_924_312, (210, 166, 319, 212)),
            (15_924_593, (314, 132, 413, 185)),
            # manual: rec_15924937.png, tag clipped by bubble's left edge
            (15_924_937, (268, 65, 415, 120)),
        ),
        note="tag rises into the bubble zone; detection dies ~1 s pre-collision",
    ),
    Window(
        name="034922 Bottom Feeder",
        recording="20260722-034922",
        # Task window extends to ~18907000, but from rec_18906781 on the
        # collision has occurred and the tag is fully hidden/replaced by the
        # cog's chat bubble (visually verified) — unscoreable for any model.
        t_start=18_904_859,
        t_end=18_906_700,
        anchors=(
            (18_904_781, (84, 233, 167, 269)),
            (18_904_859, (160, 233, 243, 269)),
            (18_904_968, (143, 229, 228, 264)),
            (18_905_609, (56, 194, 164, 241)),
            (18_905_703, (145, 190, 253, 235)),
            (18_905_781, (208, 184, 320, 232)),
            (18_905_890, (230, 176, 348, 226)),
            (18_905_968, (177, 169, 296, 222)),
            (18_906_062, (128, 166, 247, 216)),
            # manual: rec_18906671.png, tag at upper left beside the bubble
            (18_906_671, (150, 82, 300, 140)),
        ),
        note="closing cog + enlarged squished-camera bubble; collision",
    ),
]

CONTROL_RECORDINGS = [
    "20260722-022934",
    "20260722-025914",
    "20260722-033228",
    "20260722-034922",
    "20260722-042637",
]


def load_ticks(recording: Path) -> list[dict]:
    ticks = []
    with (recording / "telemetry.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                ticks.append(json.loads(line))
    return ticks


def expected_box(window: Window, t_ms: float) -> Box:
    """Piecewise-linear interpolation of the anchor track (clamped ends)."""
    anchors = window.anchors
    if t_ms <= anchors[0][0]:
        return anchors[0][1]
    if t_ms >= anchors[-1][0]:
        return anchors[-1][1]
    for (t0, b0), (t1, b1) in zip(anchors, anchors[1:]):
        if t0 <= t_ms <= t1:
            f = (t_ms - t0) / (t1 - t0) if t1 > t0 else 0.0
            return tuple(a + f * (b - a) for a, b in zip(b0, b1))  # type: ignore[return-value]
    return anchors[-1][1]


def iou(a: Box, b: Box) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def matches(detection: Box, expected: Box, margin: float = 50.0) -> bool:
    """Detection counts if IoU >= 0.15 or its center lies in the inflated
    expected box (occluded tags yield small fragment boxes)."""
    if iou(detection, expected) >= 0.15:
        return True
    cx = (detection[0] + detection[2]) / 2
    cy = (detection[1] + detection[3]) / 2
    return (
        expected[0] - margin <= cx <= expected[2] + margin
        and expected[1] - margin <= cy <= expected[3] + margin
    )


def eval_window(window: Window, trackers: dict[str, CogTracker], recordings: Path) -> dict:
    recording = recordings / window.recording
    ticks = load_ticks(recording)
    frames = [
        (t["t_ms"], t["frame"])
        for t in ticks
        if t.get("frame") and window.t_start <= t["t_ms"] <= window.t_end
    ]
    result = {"window": window.name, "frames": len(frames), "note": window.note}
    per_frame: list[dict] = []
    for label, tracker in trackers.items():
        hits = 0
        confidences = []
        for t_ms, frame_name in frames:
            frame = cv.imread(str(recording / frame_name), cv.IMREAD_COLOR)
            expected = expected_box(window, t_ms)
            tracker.reset()
            detections = tracker.detect(frame)
            matched = [d for d in detections if matches(d.box, expected)]
            if matched:
                hits += 1
                confidences.append(max(d.confidence for d in matched))
            per_frame.append(
                {
                    "model": label,
                    "t_ms": t_ms,
                    "frame": frame_name,
                    "hit": bool(matched),
                    "conf": max((d.confidence for d in matched), default=None),
                }
            )
        result[label] = {
            "hits": hits,
            "rate": round(hits / len(frames), 3) if frames else None,
            "mean_conf": round(statistics.mean(confidences), 3) if confidences else None,
        }
    result["per_frame"] = per_frame
    return result


def control_frames(recordings: Path, stride: int) -> list[tuple[str, str]]:
    """Frames where the live detector saw nothing within +/-1 s."""
    selected: list[tuple[str, str]] = []
    for name in CONTROL_RECORDINGS:
        recording = recordings / name
        if not (recording / "telemetry.jsonl").exists():
            continue
        ticks = load_ticks(recording)
        det_times = [t["t_ms"] for t in ticks if t.get("detections")]
        candidates = []
        for tick in ticks:
            if not tick.get("frame") or tick.get("mission_state") != "DRIVING":
                continue
            t_ms = tick["t_ms"]
            if any(abs(t_ms - dt) <= 1000 for dt in det_times):
                continue
            candidates.append((name, tick["frame"]))
        selected.extend(candidates[::stride])
    return selected


def eval_control(
    frames: list[tuple[str, str]], trackers: dict[str, CogTracker], recordings: Path,
    dump_dir: Path | None,
) -> dict:
    result: dict = {"frames": len(frames)}
    for label, tracker in trackers.items():
        fp_frames = 0
        fp_total = 0
        confs: list[float] = []
        examples: list[dict] = []
        for rec_name, frame_name in frames:
            frame = cv.imread(str(recordings / rec_name / frame_name), cv.IMREAD_COLOR)
            tracker.reset()
            detections = tracker.detect(frame)
            if detections:
                fp_frames += 1
                fp_total += len(detections)
                confs.extend(d.confidence for d in detections)
                examples.append(
                    {
                        "recording": rec_name,
                        "frame": frame_name,
                        "boxes": [list(d.box) + [d.confidence] for d in detections],
                    }
                )
                if dump_dir is not None:
                    annotated = frame.copy()
                    for d in detections:
                        x0, y0, x1, y1 = (int(v) for v in d.box)
                        cv.rectangle(annotated, (x0, y0), (x1, y1), (0, 0, 255), 2)
                        cv.putText(
                            annotated, f"{d.confidence:.2f}", (x0, max(12, y0 - 4)),
                            cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1,
                        )
                    dump_dir.mkdir(parents=True, exist_ok=True)
                    cv.imwrite(str(dump_dir / f"{label}_{rec_name}_{frame_name}"), annotated)
        result[label] = {
            "fp_frames": fp_frames,
            "fp_detections": fp_total,
            "fp_frame_rate": round(fp_frames / len(frames), 4) if frames else None,
            "mean_conf": round(statistics.mean(confs), 3) if confs else None,
            "max_conf": round(max(confs), 3) if confs else None,
            "examples": examples,
        }
    return result


def latency_stats(tracker: CogTracker, frames: list[Path], warmup: int = 5) -> dict:
    times: list[float] = []
    for index, path in enumerate(frames):
        frame = cv.imread(str(path), cv.IMREAD_COLOR)
        tracker.reset()
        tracker.detect(frame)
        if index >= warmup and tracker.inference_ms is not None:
            times.append(tracker.inference_ms)
    times.sort()
    return {
        "frames": len(times),
        "mean_ms": round(statistics.mean(times), 2),
        "p50_ms": round(times[len(times) // 2], 2),
        "p90_ms": round(times[int(len(times) * 0.9)], 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=Path("recordings"))
    parser.add_argument("--old", type=Path, default=OLD_WEIGHTS)
    parser.add_argument("--new", type=Path, default=NEW_WEIGHTS)
    parser.add_argument("--control-stride", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent / "eval" / "eval_occlusion_results.json")
    parser.add_argument(
        "--dump-fp", type=Path, default=None,
        help="directory for annotated control-set false-positive frames",
    )
    args = parser.parse_args()

    trackers = {
        "old": CogTracker(args.old),
        "new": CogTracker(args.new),
    }

    print("== fatal windows ==")
    window_results = []
    for window in WINDOWS:
        result = eval_window(window, trackers, args.recordings)
        window_results.append(result)
        print(
            f"{result['window']:>24}: frames={result['frames']:3d}  "
            f"old={result['old']['hits']:3d} ({result['old']['rate']:.0%})  "
            f"new={result['new']['hits']:3d} ({result['new']['rate']:.0%})"
        )

    print("== control set ==")
    frames = control_frames(args.recordings, args.control_stride)
    control = eval_control(frames, trackers, args.recordings, args.dump_fp)
    for label in ("old", "new"):
        c = control[label]
        print(
            f"{label}: {c['fp_detections']} detections on {c['fp_frames']}/{control['frames']} "
            f"quiet frames (frame rate {c['fp_frame_rate']})"
        )

    print("== latency ==")
    latency_frames = [
        args.recordings / WINDOWS[0].recording / f[1]
        for f in [
            (t, name)
            for t, name in [
                (tick["t_ms"], tick.get("frame"))
                for tick in load_ticks(args.recordings / WINDOWS[0].recording)
            ]
            if name
        ][:105]
    ]
    latency = {}
    for label, tracker in trackers.items():
        latency[label] = latency_stats(tracker, latency_frames)
        print(f"{label}: {latency[label]}")

    args.output.write_text(
        json.dumps(
            {
                "old_weights": str(args.old),
                "new_weights": str(args.new),
                "windows": window_results,
                "control": control,
                "latency": latency,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"results written to {args.output}")


if __name__ == "__main__":
    main()
