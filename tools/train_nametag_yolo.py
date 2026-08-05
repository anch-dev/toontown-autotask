"""Train the one-class TTC nametag detector."""

from __future__ import annotations

from ttbot.paths import MODELS

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/nametags_ttc/data.yaml")
    parser.add_argument("--model", default=str(MODELS / "yolo26n.pt"))
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default="yolo26n_800_unknowns")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is required for this training command. Install the CUDA PyTorch "
            "wheel and verify torch.cuda.is_available() first."
        )

    model = YOLO(args.model)
    model.train(
        data=str(Path(args.data).resolve()),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        device=0,
        project=str(Path("runs/nametag_yolo").resolve()),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        patience=25,
        seed=42,
        deterministic=True,
        cache="ram",
        rect=True,
        amp=True,
        # Mirrored/upside-down text and heavily downscaled mosaic tags are not
        # representative of the game UI.
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        degrees=1.0,
        translate=0.05,
        scale=0.25,
        hsv_h=0.01,
        hsv_s=0.25,
        hsv_v=0.20,
        plots=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()
