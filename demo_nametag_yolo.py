"""Real-time YOLO nametag detection plus TTC template classification.

Examples:
  python demo_nametag_yolo.py --source debug_frames
  python demo_nametag_yolo.py --source live --window "Toontown Rewritten"
  python demo_nametag_yolo.py --source debug_frames --headless --limit 300
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path
from typing import Iterator

import cv2 as cv
import numpy as np

from dxcam_capture import DXCamCapture
from nametag_classifier import TTCNametagClassifier


DEFAULT_WEIGHTS = Path("models/nametag_yolo26n_ttc.onnx")


def recorded_frames(source: Path) -> Iterator[np.ndarray]:
    if source.is_dir():
        paths = sorted(
            path for path in source.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        for path in paths:
            frame = cv.imread(str(path))
            if frame is not None:
                yield frame
        return

    capture = cv.VideoCapture(str(source))
    if not capture.isOpened():
        raise SystemExit(f"could not open source: {source}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
    finally:
        capture.release()


def is_edge_indicator(box: tuple[float, float, float, float], width: int, height: int) -> bool:
    x0, _, x1, y1 = box
    side_limit = width * 0.03
    expected_bottom_inset = height * 0.05
    bottom_tolerance = height * 0.008
    bottom_inset = height - y1
    return (
        x0 <= side_limit
        or x1 >= width - side_limit
        or abs(bottom_inset - expected_bottom_inset) <= bottom_tolerance
    )


def draw_label(
    frame: np.ndarray,
    box: tuple[float, float, float, float],
    text: str,
    color: tuple[int, int, int],
) -> None:
    x0, y0, x1, y1 = (round(value) for value in box)
    cv.rectangle(frame, (x0, y0), (x1, y1), color, 2)
    (tw, th), baseline = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    top = max(0, y0 - th - baseline - 6)
    cv.rectangle(frame, (x0, top), (x0 + tw + 6, top + th + baseline + 6), color, -1)
    cv.putText(
        frame,
        text,
        (x0 + 3, top + th + 2),
        cv.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv.LINE_AA,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--source", default="debug_frames", help="directory, video, or 'live'")
    parser.add_argument("--window", default="Toontown Rewritten")
    parser.add_argument("--capture-fps", type=int, default=120)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--keep-edge", action="store_true")
    parser.add_argument("--levels", action="store_true", help="also classify level digits")
    args = parser.parse_args()

    if not args.weights.exists():
        raise SystemExit(f"weights not found: {args.weights}")
    # On hybrid-GPU laptops, initialize Desktop Duplication before the CUDA
    # inference provider. Otherwise DXCam can bind the display to the compute
    # adapter and DuplicateOutput may fail.
    live_capture = None
    if args.source.lower() == "live":
        live_capture = DXCamCapture(args.window)
        live_capture.camera.start(
            region=live_capture.region,
            target_fps=args.capture_fps,
            video_mode=True,
        )

    # These imports initialize CUDA, so they must remain after DXCam setup on
    # hybrid Intel/NVIDIA systems.
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise SystemExit("CUDA PyTorch is required for the real-time demo")

    detector = YOLO(str(args.weights), task="detect")
    classifier = TTCNametagClassifier(read_levels=args.levels)
    detector.predict(
        np.zeros((600, 800, 3), dtype=np.uint8),
        imgsz=args.imgsz,
        conf=args.conf,
        device=0,
        quantize=16,
        verbose=False,
    )

    if live_capture is not None:
        def frames() -> Iterator[np.ndarray]:
            while True:
                frame = live_capture.camera.get_latest_frame()
                if frame is not None:
                    yield np.ascontiguousarray(frame)

        source_frames = frames()
    else:
        source_frames = recorded_frames(Path(args.source))

    writer = None
    frame_times: deque[float] = deque(maxlen=120)
    inference_times: deque[float] = deque(maxlen=120)
    classification_times: deque[float] = deque(maxlen=120)
    processed = 0
    detected = 0
    started = time.perf_counter()

    try:
        for frame in source_frames:
            frame_started = time.perf_counter()
            result = detector.predict(
                frame,
                imgsz=args.imgsz,
                conf=args.conf,
                device=0,
                quantize=16,
                verbose=False,
            )[0]
            inference_times.append(result.speed["inference"])

            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            classification_started = time.perf_counter()
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            visible: list[tuple[tuple[float, float, float, float], float, str]] = []
            for raw_box, confidence in zip(boxes, confidences):
                box = tuple(float(value) for value in raw_box)
                if not args.keep_edge and is_edge_indicator(
                    box, frame.shape[1], frame.shape[0]
                ):
                    continue
                identity = classifier.classify(gray, box)
                if identity.name is None:
                    identity_text = "Unknown"
                else:
                    level = f" L{identity.level}" if identity.level is not None else ""
                    identity_text = f"{identity.name}{level}"
                text = f"{identity_text} {confidence:.2f}"
                visible.append((box, float(confidence), text))
            classification_times.append(
                (time.perf_counter() - classification_started) * 1000
            )

            for box, _, text in visible:
                draw_label(frame, box, text, (0, 220, 0))
            detected += len(visible)
            processed += 1
            frame_times.append(time.perf_counter() - frame_started)
            fps = len(frame_times) / max(1e-9, sum(frame_times))
            status = (
                f"{fps:5.1f} FPS | YOLO {np.mean(inference_times):.1f} ms | "
                f"TM {np.mean(classification_times):.2f} ms | tags {len(visible)}"
            )
            cv.putText(
                frame,
                status,
                (10, 24),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                3,
                cv.LINE_AA,
            )
            cv.putText(
                frame,
                status,
                (10, 24),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                1,
                cv.LINE_AA,
            )

            if args.save:
                if writer is None:
                    args.save.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv.VideoWriter(
                        str(args.save),
                        cv.VideoWriter_fourcc(*"mp4v"),
                        30.0,
                        (frame.shape[1], frame.shape[0]),
                    )
                writer.write(frame)

            if not args.headless:
                cv.imshow("TTC Nametag YOLO Demo", frame)
                if cv.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            if args.limit and processed >= args.limit:
                break
    finally:
        if writer is not None:
            writer.release()
        if live_capture is not None:
            live_capture.camera.release()
        cv.destroyAllWindows()

    elapsed = time.perf_counter() - started
    print(
        f"processed={processed} tags={detected} elapsed={elapsed:.2f}s "
        f"throughput={processed / max(elapsed, 1e-9):.1f} FPS "
        f"yolo={np.mean(inference_times):.2f}ms "
        f"classifier={np.mean(classification_times):.3f}ms"
    )


if __name__ == "__main__":
    main()
