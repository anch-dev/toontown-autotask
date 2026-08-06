# Coordinate detector

`ttbot/perception/coordinate_detector.py` reads the F1 coordinate panel without PaddleOCR. It:

1. crops the configured coordinate-panel ROI;
2. thresholds dark ImpressBT text;
3. finds the four row baselines and each row's decimal-point anchor;
4. derives three fixed fractional slots plus the contiguous integer slots;
5. splits digits that touch at small raster sizes;
6. classifies same-height slots together against templates rendered from
   `fonts/impress-bt.ttf`; and
7. returns the existing `{"x": ..., "y": ..., "z": ..., "h": ...}` mapping.

On an 800x600 live-game capture, the detector takes approximately
1.8 ms per frame rather than the previous per-glyph exhaustive sweep's 22 ms.

The existing `CoordDetectorOCR` filter now uses this detector, so
`FilterApplier("coord-detector")` and the caller in `main.py` do not need to
change.

Run it directly against a screenshot:

```powershell
.\venv\Scripts\python.exe coordinate_detector.py frame.png `
  --roi 411,78,537,169 `
  --debug-output coordinate_debug.png
```

The debug image labels every matched glyph. To run the regression tests:

```powershell
.\venv\Scripts\python.exe -m unittest tests/test_coordinate_detector.py
```

## Two readers: `--coord-detector shipped | v2`

Step 6 above — *which digit is this* — has a second implementation, off by
default, selected per run with `--coord-detector v2` on `navigate_mission` and
`navigate_street`. Everything else is shared: the ROI, the thresholding, the
row baselines, the decimal anchors, FM-42's sign window, FM-69's descent rule
and FM-59's row keying are one code path with one behaviour.

| | `shipped` (default) | `v2` |
|---|---|---|
| glyph matcher | binary mask on a 40x40 canvas, blend of correlation+IoU / aspect / fill / hole count | grey ink **and the paper around it**, template slid over the crop, Pearson correlation (`ttbot/perception/glyph_matcher.py`) |
| decimal anchor aspect | 0.45..1.8 | 0.40..2.4 |
| per detect, 800x600 | ~2.1 ms | ~2.9 ms |

### Why

**FM-76.** The blend cannot tell 0 from 6 from 9: those three share an aspect,
a fill and a hole count, so only the binary correlation separates them, and
thresholding is the step that destroys the one-pixel tail that does. A crisp
`(-390.741` had its `9` win by 0.0082 against a `minimum_margin` of 0.015, so
the whole x row was refused — with the number plainly on screen, the glyph
boxes drawn on the dashboard, and the ROI-relocation search satisfied, because
that counts `baselines` and the structure was never in doubt. 17.6% of driving
ticks that found the panel had x or y blank.

**FM-77.** A decimal point that rasterised 4x2 instead of 3x3 fell outside the
anchor's aspect band, so its row was not registered — and rows are keyed
top-down, so the row was *deleted* and every row below it moved up a key. `x`
then reports `y`. That is worse than blindness: it is a complete, plausible,
wrong pose, and nothing downstream can refuse it.

Both are in docs/FAILURE_MODES.md with the numbers.

### Measuring it

```powershell
# hand-read ground truth: is a row that got READ right?
.\venv\Scripts\python.exe -m tools.ab_coordinate_detector truth

# population: how often do x, y and h all arrive (i.e. does the run keep driving)?
.\venv\Scripts\python.exe -m tools.ab_coordinate_detector replay --limit 2500

# where the floors came from
.\venv\Scripts\python.exe -m tools.ab_coordinate_detector calibrate

# attribute a result to ONE of the two changes
.\venv\Scripts\python.exe -m tools.ab_coordinate_detector --isolate anchor truth
```

**Read both of the first two or neither.** `truth` cannot say how often a
failure happens; `replay` cannot say who is right. Measured 2026-08-06:
206 legible hand-read rows, **157 correct / 24 wrong** shipped against
**203 / 1** for `v2`; 2 500 recorded frames, pose-complete **67.8% -> 78.1%**.

`eval/coordinate_ground_truth.json` holds the 53 hand-read frames. Every value
was read by eye off a nearest-neighbour upscale of the run's own ROI, never
from either detector's output — the nametag classifier's worthless
"0 misclassifications" came from a label set the matcher itself produced. The
sample is **stratified**, not proportional: do not read an overall accuracy off
it, read the per-stratum counts.

### What is still open

- **Nothing here has run live.** The comparison is entirely offline, on
  recorded frames.
- The one remaining `v2` error on the hand-read set is a 6-vs-8 at 12 px of
  ink, worth 2 degrees of heading. Splitting that pair needs something the
  correlation does not have; hole counting was tried and rejected (17 of 68
  real `6`s count two holes at HUD sizes).
- **A panel clipped by the ROI still invents a row**, in BOTH readers: two
  frames in the hand-read set show only the panel's lower rows and both
  readers return `2111.111`-shaped junk for `x`. Unchanged by this work and
  the same family as FM-59.
