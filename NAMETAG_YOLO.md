# TTC nametag YOLO

This is a one-class YOLO26n detector trained on both accepted and unknown
non-edge template detections. A lightweight template stage classifies detected
crops into the ten Toontown Central cog types.

## Included models

- `models/nametag_yolo26n_ttc_occl.onnx` / `.pt` — DEFAULT since
  2026-07-22: occlusion + scale augmented retrain (run
  `yolo26n_800_occl2`). Trained on the same labeled set plus
  `augment_bubble_occlusion.py` output: real info-bubble patches
  (harvested from `recordings/*`) composited over labeled tags, plus
  zoom-crop scale variants (tag widths up to ~230 px, half
  bubble-composited).
- `models/nametag_yolo26n_ttc.onnx` / `.pt` — the original model, kept
  for comparisons (`eval_occlusion_model.py` runs old-vs-new).

The ONNX model is used by default because it has lower single-frame overhead.

### Why the retrain exists (FM-2 findings, 2026-07-22)

The original labels all came from fixed-scale template matching (~105×50
px), which produced two blind spots confirmed by paste experiments and the
fatal-window evals: (1) partial occlusion by the info bubble was never
labeled, and (2) the detector was SIZE-LOCKED — fully visible tags at
≥~120 px width (exactly what close cogs render) were hard-missed at any
confidence. Occluded-val recall: old 0.445 → v2 0.891 mAP50 split.
Fatal-window frame rates (old → v2): 22%→39%, 40%→60%, 33%→57%; the
functional metric is gap length vs the 0.9 s ghost lifetime — v2's worst
detection gap across all three fatal windows is 0.55 s (old: 0.87 s).
Control-set FPs: 2.0% → 4.6% of quiet frames, mostly sub-0.4 confidence.
Latency unchanged (~9.6 ms mean). Some window frames are only reachable by
fixing the edge-indicator filter (tags in the edge band get eaten — see
FM-7's stationarity follow-up).

Reproduce: `augment_bubble_occlusion.py harvest` then `build
--zoom-variants 2`, `prepare_nametag_yolo.py`, `train_nametag_yolo.py`,
then export best.pt with ultralytics (`format='onnx', imgsz=800,
opset=20`). Evaluate with `eval_occlusion_model.py`.

## Demo

Run on the saved frames:

```powershell
.\venv\Scripts\python.exe demo_nametag_yolo.py --source debug_frames
```

Run against the live game window:

```powershell
.\venv\Scripts\python.exe demo_nametag_yolo.py --source live --window "Toontown Rewritten"
```

Press `q` or Escape to close the display. Useful options:

- `--conf 0.25` changes the YOLO threshold.
- `--imgsz 800` changes inference resolution.
- `--levels` enables the slower, less reliable level-digit matcher.
- `--keep-edge` shows detections that match the off-screen indicator geometry.
- `--headless --limit 300` runs a finite benchmark without a display.
- `--save demo_output.mp4` records the annotated output.

On the RTX 5070 Laptop GPU, the live ONNX pipeline processed 300 frames at
82.2 FPS. A 300-frame PNG sequence ran at 54.7 FPS including PNG decoding;
the overlay's pipeline-only rate was above 60 FPS.

## Dataset

Rebuild the dataset from `debug_frames` and `labels_out/labels.json`:

```powershell
.\venv\Scripts\python.exe prepare_nametag_yolo.py
```

The generated dataset contains:

- 558 training frames and 351 boxes
- 260 validation frames and 89 boxes
- 248 accepted plus 192 unknown boxes
- 1,142 edge indicators excluded from positive labels

The final recording segment is reserved for validation. Adjacent frames are
never randomly split across training and validation.

## Training

On this hybrid Intel/NVIDIA Windows laptop, install a CUDA-enabled PyTorch
wheel before Ultralytics. The model was trained with PyTorch 2.12.1 CUDA 13.0:

```powershell
.\venv\Scripts\python.exe -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe train_nametag_yolo.py
```

Training uses an 800 px input, no mirrored text or mosaic augmentation, and
early stopping. The completed run stopped at epoch 54 and selected epoch 29.

## Results

On the held-out 260-frame recording:

| Metric | Result |
|---|---:|
| Precision | 0.899 |
| Recall | 0.933 |
| mAP@0.5 | 0.940 |
| mAP@0.5–0.95 | 0.747 |

At the demo confidence threshold of 0.25, precision was 0.902 and recall was
0.933. These metrics measure agreement with template-derived pseudo-labels,
not independently hand-labelled ground truth.

The crop classifier's raw winner agreed with all 248 confident identity labels.
With uncertainty rejection enabled, it returned 245 correct identities and
three `Unknown` results, with no incorrect cog names in that set.
