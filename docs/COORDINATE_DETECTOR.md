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
| row keys | assigned top-down, always | checked against the panel's own `(` and `)` |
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

**FM-79**, found LIVE in the first watched `v2` run. The ROI's top edge clipped
the x row on a tunnel approach, so its glyphs were dropped as border ink and
the row was deleted rather than abstained: a panel reading
`(-451.277 / 71.765 / 0.025) H: 90.000` came back `x=71.765, y=0.025, z=90.000`
for 56 consecutive ticks. Both readers do it, so it is pre-existing. The fix
reads the panel's own labels -- `(` opens x, `)` closes z, so the closing row
must sit at index 2 -- and refuses on positive evidence only. The obvious
"top-border ink" guard was measured first and thrown away: of the 4 reads it
touches, 2 are good ones (the bubble's own outline; scenery above a low panel).

All three are in docs/FAILURE_MODES.md with the numbers.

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

### Live, 2026-08-06

One watched session, `--coord-detector v2 --auto --battle-live --npc-live`
against injected tasks. **Three VISITs to Cast Iron Kites on Loopy Lane**, each
the whole door-to-door loop (through the door, camera, building identified from
the spawn at 0.0 units, walk to the NPC, balloon clicked and closed, walk out,
camera restored, task acked); the run then stood itself down on the repeat
guard, correctly, because an injected task list is never consumed. **A cog
hunt on Punchline Place** fought and won a 3-round battle with real gag clicks,
banked the defeat, took a mid-run gag-shop detour and resumed. The session
ended on a TTR server outage ("The server appears to be temporarily
unavailable"), not on anything the bot did.

The coordinate numbers, from the runs' own telemetry on driving ticks -- the
same statistic both sides, no re-detection:

| | shipped (71 912 driving ticks, all of 2026-08-06's runs) | **v2 live** (2 461) |
|---|---:|---:|
| x or y BLANK when the panel was found | 32.9% | **6.4%** |
| COORDINATES LOST with the panel on screen | 6.7% | **3.0%** |
| ticks on the dead-reckoning bridge | 14.6% | **7.2%** |

**Cost: not measurable at the loop.** 26-30 fps against the 30 cap, `bot`
6.8-10.3 ms on street legs -- the same band the shipped reader runs in, and the
predicted +0.8 ms does not surface above the tick-to-tick noise. No stall,
crash or slow first frame from the template bank on camera angles the
recordings do not contain.

### What is still open

- **One session, and it did not cover everything.** No fishing, no indoor
  interiors other than `indoor1`, and the server died before a second cog
  defeat. `shipped` is still the default.
- The one remaining `v2` error on the hand-read set is a 6-vs-8 at 12 px of
  ink, worth 2 degrees of heading. Splitting that pair needs something the
  correlation does not have; hole counting was tried and rejected (17 of 68
  real `6`s count two holes at HUD sizes).
- **A panel clipped by the ROI still invents a row**, in BOTH readers: two
  frames in the hand-read set show only the panel's lower rows and both
  readers return `2111.111`-shaped junk for `x`. Unchanged by this work and
  the same family as FM-59.
