# TTC nametag YOLO

This is a one-class YOLO26n detector trained on both accepted and unknown
non-edge template detections. A lightweight template stage classifies detected
crops into the ten Toontown Central cog types.

## Included models

- `models/nametag_yolo26n_ttc_occl.onnx` / `.pt` — DEFAULT since
  2026-07-22: occlusion + scale augmented retrain (run
  `yolo26n_800_occl2`). Trained on the same labeled set plus
  `tools/augment_bubble_occlusion.py` output: real info-bubble patches
  (harvested from `recordings/*`) composited over labeled tags, plus
  zoom-crop scale variants (tag widths up to ~230 px, half
  bubble-composited).
- `models/nametag_yolo26n_ttc.onnx` / `.pt` — the original model, kept
  for comparisons (`tools/eval_occlusion_model.py` runs old-vs-new).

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

Reproduce: `tools/augment_bubble_occlusion.py harvest` then `build
--zoom-variants 2`, `tools/prepare_nametag_yolo.py`, `tools/train_nametag_yolo.py`,
then export best.pt with ultralytics (`format='onnx', imgsz=800,
opset=20`). Evaluate with `tools/eval_occlusion_model.py`.

## Demo

Run on the saved frames:

```powershell
.\venv\Scripts\python.exe tools/demo_nametag_yolo.py --source debug_frames
```

Run against the live game window:

```powershell
.\venv\Scripts\python.exe tools/demo_nametag_yolo.py --source live --window "Toontown Rewritten"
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
.\venv\Scripts\python.exe tools/prepare_nametag_yolo.py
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
.\venv\Scripts\python.exe tools/train_nametag_yolo.py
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

## In-the-wild classifier evaluation (2026-07-27) — read this first

The 2026-07-24 section below concluded "the name is reliable — 0
misclassifications, it fails by abstaining". **That conclusion was wrong**,
and it was wrong because it was measured against `labels_out/crops`, whose
folder labels come from the same template-matching family as the classifier.
Circular labels cannot show a shared blind spot.

144 real detections were therefore sampled from recorded telemetry (stratified
by tag height) and **labelled by eye** — the first independent ground truth
this classifier has ever had. It is committed as `eval/nametag_ground_truth.json`
and includes the detections that are *not cog tags at all*, which is what
makes a false-identification rate measurable:

| label | n | what it is |
|---|---:|---|
| readable cog tag | 95 | a cog name a human could read |
| `bubble` | 39 | the F1 coordinate thought-bubble — a white panel, not a tag |
| `toon` | 5 | a toon / NPC nametag (coloured text) |
| `edge` | 1 | the off-screen-cog edge indicator |
| `?` | 4 | a real tag whose name line no human could read either |

### Results

| | recall (of 95) | wrong | precision | false-ID (of 45) | cost |
|---|---:|---:|---:|---:|---:|
| before | 27 (28%) | **15** | 64% | 0 | 1.65 ms |
| after | **61 (64%)** | **0** | **100%** | 0 | **0.90 ms** |

Recall more than doubled, every error was eliminated, and it got *faster*.
Three causes, none of them visible without the ground truth:

1. **The vocabulary was missing the most common cog.** `TTC_COG_NAMES` was
   hand-typed and omitted **Bloodsucker** (Lawbot tier 2) and Name Dropper
   (Sellbot tier 3). Bloodsucker alone is **31 of the 95** readable tags —
   Loopy Lane is 70% Lawbot (`street_cog_spawns.json`) — so a third of all
   cogs were unnameable by construction. The vocabulary is now *derived* from
   `COGS` and a `level_range`: a tier-t cog spans levels t..t+4, TTC streets
   roam levels 1–3, so tiers 1–3 of each department = 12 cogs. It cannot
   silently drift again (`tests/test_nametag_classifier.py::VocabularyTest`).
2. **Short templates won by free-sliding.** `matchTemplate` maximises over
   every offset, so the narrow "Yesman" template got far more chances at a
   lucky correlation than a wide one. **All 15 wrong names were "Yesman"**,
   9 of them Bloodsuckers. A real tag is centred in its detection box, so the
   search is now cropped to `search_tolerance` (0.25 × canonical height) of
   the expected position *before* matching — which is also where most of the
   speed-up comes from.
3. **The full-tag term was underweighted.** `0.25*full + 0.75*name_band`
   became `0.5/0.5`; the name band alone is the shortest, most confusable
   evidence on the tag.

An aspect-ratio prefilter (rendered width/height vs the detection box's) skips
candidates that cannot match, and is never allowed to cut the field below
`min_candidates=3` so a clipped box degrades to "less pruning", not "wrong
answer".

### Where the remaining 34 abstentions are

| | named | abstained |
|---|---:|---:|
| tags overlapping the F1 info bubble | 8 | 10 |
| clean tags | 53 | 24 |

So recall on unoccluded tags is **69%**, and the info bubble — the bot's own
coordinate readout — accounts for a third of what is left. By tag height,
recall is 25% at 10–19 px, 71–85% at 20–49 px; the large bins are *worse*
(25–50%) only because big tags in this sample are the ones the bubble covers.

### Level digit

Level had no ground truth at all before; it does now (92 labels). Knowing the
name pins the tier, and a tier-t cog only exists at levels t..t+4, so
`level_range` usually leaves 2–3 candidates instead of 5 — and for a **tier-3
cog exactly one**, which is then deduced from the spawn table rather than read
off pixels (reported with an infinite margin to say so). Pixels now only ever
break a 2- or 3-way tie.

Every wrong level led its runner-up by 0.010–0.015, so `level_margin` was
raised 0.008 → **0.02**: 22 correct levels and **0 wrong**, versus 36 correct
and 4 wrong at the old gate. Strict on purpose — the level is consumed as a
gate (`CogAvoider.set_home_target(min_level=...)`), where a confident wrong
answer is worse than none. Lower it if you want the recall back.

**Caveat:** invasions raise a whole street to levels 1–8 and a Sellbot field
office can push a stray Sellbot to 4. Under either, `level_range=(1, 3)` makes
the vocabulary too small and the classifier abstains rather than misnaming —
pass a wider `level_range` if you need those covered.

### Reproduce

```powershell
.\venv\Scripts\python.exe tools/evaluate_nametag_classifier.py labelled
.\venv\Scripts\python.exe tools/evaluate_nametag_classifier.py labelled --sheet
.\venv\Scripts\python.exe tools/evaluate_nametag_classifier.py labelled --scales 0.85 1.0 1.2 1.45
```

The 4-scale sweep buys 68% recall (still 0 wrong) for 7.2 ms/detection versus
0.90 — not worth it on the driving path, useful offline. The ground-truth
frames live under `recordings/`, which is local-only and never committed, so
this only resolves on a machine that still has those runs.

## Classifier evaluation (2026-07-24) — superseded, kept for context

> **Superseded by the section above.** Its headline claim — "zero wrong
> names" — was an artifact of circular labels; the true in-the-wild rate was
> 15 wrong out of 42 names produced. The margin/separation analysis and the
> diagnosis of *why* the level digit is weak still hold, and recommendations
> 1–4 were all acted on.

`tools/evaluate_nametag_classifier.py` measures `nametag_classifier.TTCNametagClassifier`
(the "which cog / what level" template stage) as honestly as the available
data allows, keeping the cog-NAME and level-DIGIT fields strictly separate.
It runs torch-free on CPU (cv2 template matching only) — no GPU/YOLO runtime
needed. Outputs (HTML contact sheets) land in the git-ignored `eval_out/`.

### What data is actually evaluable

There is **no independent hand-labelled ground truth** for either field.
Two evaluable sources, neither ideal:

- `labels_out/crops/<dept>_<name>/` — tag crops sorted into per-cog folders by
  `tools/label_nametags.py`. That labeller is the **same template-matching family**
  the classifier uses, so folder == a *proxy* label: agreement is a
  self-consistency / upper-bound check, not true accuracy. It is also only the
  labeller's *accepted* set (tag_h ≥ 30 px, high band score) — the easy,
  close, unoccluded subset. Level digits never appear in a folder name, so
  **level has no proxy label at all.**
- Recorded run detections (`recordings/*/telemetry.jsonl` boxes over the saved
  frames) — real in-the-wild tags including the hard distant/occluded cases the
  crops set discards, but with **no labels**, so only a review sheet for the
  user to eyeball.

### Results — cog NAME (measurable, with caveats)

`crops` mode, 248 TTC crops:

| Tag height | n | correct | abstain | wrong |
|---|---:|---:|---:|---:|
| 30–39 px | 34 | 94% | 6% | 0% |
| 40–49 px | 72 | 100% | 0% | 0% |
| 50–59 px | 142 | 100% | 0% | 0% |
| **all** | **248** | **99.2%** | **0.8%** | **0.0%** |

Zero wrong names — but this is the labeller's own accepted, close, unoccluded
subset, so read it as "name classification is robust *when the tag is clean
and ≥ ~40 px*", not as a field accuracy. On real recorded detections
(`review` mode, recording `20260722-042637`, 240 detections) the classifier
produced a name on only **31%** — it **abstained on ~69%**, almost all
distant/occluded/edge tags that never reach a confident match. So the
in-the-wild failure mode for NAME is *abstention*, not misclassification.

### Results — level DIGIT (the suspected weak field — confirmed)

Level has no ground truth, so accuracy is unmeasurable without user labelling.
What is measurable is **signal separation** — how decisively the winning
template beats the runner-up (needs no labels, and is the real diagnosis):

| Field | winner-vs-runnerup margin (p50 / mean) |
|---|---|
| cog NAME (10 candidates) | **0.185 / 0.182** |
| level DIGIT (5 candidates) | **0.021 / 0.024** |

The level digit separates its candidates **~9× more weakly** than the name,
and the accept threshold is a razor-thin **0.008** — half of all level picks
lead the runner-up by ≤ 0.02. On the *easy* crops set the level matcher still
abstains 11% and "produces" a level on 89%, but that 89% is a near-coin-flip
among the 5 valid levels; on real recorded detections it produces a level on
only **15%**. **This confirms the user's hypothesis: the name is reliable, the
level digit is where it fails.**

### Diagnosis — why level fails

The level line is a single digit occupying the bottom band of the tag (~36% of
the height, and the digit itself a small fraction of that). At the scales cogs
render (30–56 px tags here, smaller at real avoidance distance), the pixel
difference between "Level 3", "Level 4", "Level 5" is a handful of pixels, so
`TM_CCOEFF_NORMED` over the band barely separates the five level templates —
the margin lives in the noise floor (`tools/label_nametags.py` itself notes
whole-tag level rematch margins of ~0.001). The name line, by contrast, is
multiple distinct words spanning the full tag width, so its correlation
separation is an order of magnitude larger. Distance compounds it: the 30–39 px
bin is already where name abstentions appear, and level reading is gated off
entirely below `min_level_height = 30`.

### Recommendations

1. **Don't trust a single-frame level.** Aggregate the level vote across the
   frames a cog is tracked (the tracker already associates detections) and take
   the mode, only when a super-majority agrees — one confident frame is a coin
   flip.
2. **Read the level from the largest frame.** Level confidence rises sharply
   with tag size; defer the level read to the closest sighting (biggest tag)
   rather than reading it far away.
3. **Isolate + upscale the digit ROI.** Match only the tightly-cropped digit
   glyph (not the whole bottom band) upscaled to a canonical height, so the
   digit's own pixels dominate the correlation instead of the shared "Level "
   prefix that all five templates share.
4. **For NAME, the win is recall, not precision.** Misclassification is
   effectively nil; the gap is the ~69% abstention on distant/occluded tags.
   Lowering `min_score`/`min_margin` trades abstention for a few wrong names —
   acceptable for a "which cog to home on" decision that a multi-frame vote and
   the N-frame lock (see the homing planner) already smooth.
5. **Get real ground truth.** The `review` contact sheet exists so the user can
   label a few hundred real detections (name + level); only then can level
   accuracy be stated as a number rather than a signal-separation proxy.

Reproduce:

```powershell
.\venv\Scripts\python.exe tools/evaluate_nametag_classifier.py crops --sheet
.\venv\Scripts\python.exe tools/evaluate_nametag_classifier.py review recordings\20260722-042637
```
