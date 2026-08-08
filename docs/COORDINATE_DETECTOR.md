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

## Where it LOOKS: the panel is tracked, not calibrated

**Everything above starts with "crops the configured ROI", and that rectangle
is the single largest thing wrong with this reader.** The panel is not a HUD
element: it is a thought bubble billboarded over the toon's head, so it moves
with the camera and it *scales* with it. `filters.json` holds one 126x97
rectangle measured on one camera angle, and every other angle is a run
reporting the coordinates lost with the numbers plainly legible on screen.

`CoordinateReader` has had a rescue for that since FM-51 -- ten consecutive
unreadable ticks buy one `find_panel_candidates` search a second -- and the
rescue adopts *another fixed rectangle*, which the next camera movement
invalidates. Measured over `recordings/20260808-000732-flight`, the first
`--no-tab` visit tour (camera close, bubble two to three times its calibrated
size): 14 relocations and still **52.5%** of ticks with under three rows
parsed, in blind runs up to **625 ticks**.

`ttbot/perception/panel_locator.py` replaces it with tracking. Each tick the
bubble's paper is re-measured in a window around where it was last tick
(0.7 ms); the calibrated window is still tried, second, because it costs one
crop and is right whenever the camera is ordinary; and a full strided scan
(1.7 ms) runs only when tracking has lost it. Turn it off with
`--no-panel-tracking`.

| | `fixed` | `search` | `track` |
|---|---:|---:|---:|
| what | the calibrated rectangle only | + `find_panel_candidates` **with its rate limit removed** | `PanelLocator` |
| frames delivering x+y+h, 176 recordings / 8 775 frames | 3 243 | 4 087 | **4 454** |
| ...of the eight `--no-tab` recordings / 2 448 frames | 758 | 871 | **1 231** |
| implausible jumps (see below) | 5 | 7 | 5 |
| ms/frame incl. the read | 2.6 | 3.8 | 6.0 |

`search` there is **better than what actually runs**: live it needs ten
consecutive misses and then searches at most once a second. Even so, tracking
beats it by 9% overall and by 41% on the recordings where the camera is close,
at the same jump count as the calibrated window and a lower one than `search`.
The ms/frame column is the harness's, not a run's: it drives the reader with
its rate limits zeroed (see below), so it scans on every non-locking frame
where a live tick scans at most five times a second.

`python -m tools.ab_panel_roi replay` is the harness, and it drives the
**shipped `CoordinateReader`** rather than a copy of it -- which it did not, at
first, and that is how a re-implementation went on flip-flopping back to the
calibrated window for a week after the reader had stopped. What it does change
is the reader's *patience*: `RELOCATE_AFTER` and `RELOCATE_EVERY_S` are zeroed,
because the ring recorder keeps about one frame a SECOND out of a 30 Hz loop, so
by the time the next kept frame exists a live run has had ~30 ticks and a whole
second and both budgets are long gone. Counting frames as ticks models a reader
thirty times lazier than the one that ships -- measured, 797 pose-complete
frames against 1 231 -- and `--patient` puts them back for anyone who wants to
see that. Its `jumps`
column is the correctness check (the reckoner's own `8 units + 3 x 20.5 x
elapsed` teleport rule, with zone changes and long frame gaps excluded), and
of the extra jumps `track` shows, **none is a located box**: every one is a
door crossing that the recording's own zone label lags behind, or the single
sign-flip misread on the calibrated window that all three methods make.

### Between ticks, which is where it actually went wrong

The first version of this got the per-frame question right and the
*between-frames* one wrong three ways, all of which showed up the moment it was
watched: the toon still turned itself round on landing indoors, and the ROI
visibly jumped about.

**A zone crossing is not a transient miss.** `reset_roi` fires on every
crossing, and the reader then waited `RELOCATE_AFTER` (10 ticks) plus
`RELOCATE_EVERY_S` (1 s) before looking anywhere but the calibrated window --
where, indoors, the bubble is not. One of those seconds usually goes on the
loading screen, where there is nothing to find, which buys another. Two seconds
is `indoor_visit.LOCATING`'s entire patience before it starts turning the toon
to shake loose a panel that was never stuck: nobody had looked at it yet. While
nothing has LOCKED since a world change the reader now hunts -- no miss streak,
`ACQUIRE_EVERY_S` (0.2 s) between scans, which at 1.7 ms a scan is under 1% of
the tick budget and only while blind.

**A refused row does not move the window.** A tracked box whose values were
refused was handing the tick back to the calibrated rectangle and taking it
again on the next tick that read. That is FM-70's own distinction -- `baselines`
are not `coordinates` -- simply not applied one layer up. A box over three rows
of structure is in the right place, so it is held, and the miss is counted
underneath it so a hold can still buy a scan.

**What counts as progress depends on what a search costs.** Without a locator
the streak has to be `baselines`: the search ADOPTS a rectangle and must not be
started by a row FM-4 or FM-42 merely refused. With a locator the scan adopts
nothing -- it seeds a track, re-measured next tick, and only if it parses more
rows than we already have -- so the question stops being "is this window wrong"
and becomes "is there a better one", worth 1.7 ms whenever the tick did not
LOCK. This is the one that mattered most: a calibrated window clipping a
camera-close bubble sees three baselines *every tick*, so the old rule never let
the search run there at all.

**And a remeasurement is not a movement** (`STICKY_PX`). The box is the bounding
box of an anti-aliased, JPEG-blurred sheet of paper thresholded at one level, so
its edges breathe by a pixel with nothing in the world having moved: half of all
consecutive tracked pairs, median 1 px. That is not cosmetic, because the ROI's
edges are what `_components` calls border ink and what `Geometry` measures the
panel's scale from, so a one-pixel breath can add or drop a row on a toon that
is standing still. Under 3 px the held box is returned unchanged and the crop --
and therefore the read -- is bit-identical. Measured, pairs with an unchanged
box go 46.8% -> 80.5%.

Three further properties are load-bearing.

**A blob is not a verdict.** The locator shortlists white paper and ranks it;
what decides is pointing the reader at the box and seeing whether rows of
`int.ddd` come out. Speech balloons, nametags, book pages and the gag shop's
paper all look like white paper and none of them produces those rows.

**A LOCATED box must be keyed by the panel's own marks.** A crop of the whole
bubble is not a crop of four rows: it can start below `x`, so keying rows by
position publishes a complete plausible pose several hundred units out --
FM-77's failure reached through the locator. `detect(..., keys_must_be_marked=True)`
publishes nothing unless `(` or `)` said which row is which. Measured over the
`--no-tab` recordings that costs **one frame in 1 460** and buys the whole
class, which is why it is unconditional for a located box rather than a flag.

**Tracking is dropped, never stretched.** A refit that comes back pressed
against its own search window, or that reads nothing, hands the tick to the
calibrated rectangle and then to a scan. It never follows whatever white thing
is nearest, which is how a locator ends up steering by a cloud.

And one thing deliberately did NOT move: **a bare `CoordinateReader()` does not
track.** `combat_controller` builds one to ask whether the F1 panel is on
screen at all, and FM-37/FM-45 calibrated that debounce on the calibrated
window's numbers. `Perception` opts in; everyone else keeps what they had.

## Three readers: `--coord-detector v3 | v2 | shipped`

Step 6 above — *which digit is this* — has a second implementation, and since
2026-08-06 **it is the default**. `--coord-detector shipped` restores the old
reader for a run, on `navigate_mission` and `navigate_street`. Everything else
is shared: the ROI, the thresholding, the row baselines, the decimal anchors,
FM-42's sign window and FM-69's descent rule are one code path.

Two things deliberately did NOT follow the default, and both are load-bearing.
**A bare `CoordinateDetector()` is still the shipped reader** — `indoor_ui.coordinate_panel_score`
and the filter studio's `CoordDetectorOCR` build one for a question that is not
"where is the toon" (is this white blob the F1 bubble or a speech balloon?) and
were calibrated on its numbers; a profile is a property of a RUN, and quietly
recalibrating someone else's detector from a flag it cannot see is how one fix
becomes two bugs. And **`CoordinateReader` installs the run's profile
unconditionally**, not only when it differs from the default — it used to do
the latter, which was harmless while the default matched what
`CoordDetectorOCR` builds and would have become a silent lie the moment the
default moved: every run reading with the binary matcher while the flag, the
manifest and the console all said `v2`. Every test that names a profile passes
through that bug, so `ReaderInstallsItsProfileTests` names the DEFAULT.

Which reader made a recording is in its manifest as `coord_detector` (it used
to be inferable from `argv`, and stopped being so the day the flag became the
thing you pass to opt OUT).

| | `v3` (default) | `v2` | `shipped` |
|---|---|---|---|
| glyph matcher | grey ink **and the paper around it**, template slid over the crop, Pearson correlation (`ttbot/perception/glyph_matcher.py`) | same | binary mask on a 40x40 canvas, blend of correlation+IoU / aspect / fill / hole count |
| decimal anchor aspect | 0.40..2.4 | 0.40..2.4 | 0.45..1.8 |
| row keys | **keyed** by the panel's own `(` and `)` | *checked* against them | assigned top-down, always |
| pixel tolerances | scaled to the panel's own ink height (`Geometry`) | fixed at the calibrated window's 14 px | fixed |
| reads a bubble at 26-34 px of ink | yes | no | no |
| per detect, 800x600 | ~2.9 ms | ~2.9 ms | ~2.1 ms |

### `v3`: the panel has no fixed size, so no tolerance may have one

Every pixel constant in this module was measured at the calibrated window's
13-16 px of ink and then written down as a raw pixel count, which silently
encodes *and the panel is drawn this big*. It is not: 9 px when the camera has
pulled back (FM-70) and 20-34 px with it close, which is ordinary since
`--no-tab` stopped swinging it away, and it is exactly what the locator hands
over. `Geometry` turns each constant back into the ratio it came from, so at
14 px they reproduce the old numbers to the pixel and `scaled_geometry=False`
stays the shipped reader.

What the fixed constants cost is not recall, it is CORRECTNESS, and the
decimal anchor is the sharpest case. A row registers on its decimal point; a
row that does not register is not abstained, it is DELETED, and the rows below
move up a key. On `rec_284352843.jpg` (23 px of ink) the dots rasterise
**6 x 5**, the `w <= 5` test drops every one of them, only the two rows whose
dot happened to land at 5 x 5 register, and a panel reading
`(-247.795 / 49.381 / -0.500) H: 40.130` comes back as
**`x=-247.795, y=40.130`** -- x right, y the HEADING. That is FM-77 again,
reached through scale instead of through aspect.

Three smaller rules came with it, each measured:

* **The unit is the DIGITS, not the median glyph.** A located box holds the
  bubble's `Zone:` / `Ver:` / `District:` lines too, and those are mostly
  lowercase at about 0.7 of a digit's height; on `rec_286220437.jpg` the
  x-height outvotes the cap-height, the median answers 23 for digits that are
  33, the decimal ceiling comes out 8 px for dots that rasterise 8-9, and a
  panel filling a third of the screen reads nothing at all. The estimator
  takes the tallest height drawn often enough to be a line of text.
* **A speck is not a decimal point.** A 1x1 piece of JPEG noise passes every
  aspect band there is, and a located ROI has noise and overlay ink in it
  where the calibrated window had neither.
* **Ink no wider than 0.95 of its own height is one glyph.** The joined-glyph
  splitter compares a glyph with the *median* glyph, which every `1` on the
  panel drags down (6 px against 14), so Impress BT's `4` -- the widest digit
  at 0.86-0.92 of its own height -- is cut in half at some scales and the left
  half reads as a confident `1`. No single digit reaches 0.93; the narrowest
  joined pair (`71`) starts at 1.07.

`v3` is the default because the locator is: v2 can only read one size, so
tracking under it leaves most of what it finds unread (4 018 pose-complete
frames against 4 183). What the switch costs at the calibrated window is
nearly nothing -- over 4 000 random recorded frames read at the fixed ROI the
two profiles return the identical reading on **3 974**, and the 26 that differ
are single marginal rows in both directions -- and on the hand-read set they
are indistinguishable, 203 of 206 correct with one wrong apiece.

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

### Live, 2026-08-08: what the turning indoors actually was

Six sessions, `--auto --no-tab --no-npc-live` on an injected VISIT to Cast Iron
Kites (Loopy Lane), A/B'd against `--no-panel-tracking` on the same binary.

**The baseline reproduces the report exactly.** With tracking off, the toon
lands indoors and the console says `executor: no coordinates indoors --
turning on the spot to shake the F1 panel loose`, and the run never got past
it. With tracking on the same visit ran end to end: through the door, interior
identified at **0.0 units**, walk to the NPC, walk back out, task complete,
stand down on the repeat guard.

**But the wiggle still armed, and the reason is not the reader.** On the
landing frames the locator finds the bubble four ticks after the loading
screen ends and reads `y`, `z` and `h` immediately -- and refuses `x`, for 85
ticks, because indoors under `--no-tab` the camera puts the bubble so high that
**the x row is sliced in half by the top edge of the screen**
(`recordings/20260808-063132-flight/rec_9147453.jpg`: `(2.200` with its top
half missing). A pose needs x and y, so LOCATING waits, and turning the toon is
the correct remedy -- it lowers the billboard into frame, and x reappears. So
the panel was never "stuck": its first row was off the screen, and the lower
rows being crisp is exactly why it looks fine to a human.

That also explains what the paren keying is worth: the row that CLOSES is z, so
y/z/h come through under their own names instead of shifting up into x's slot.

Measured over the two runs' own telemetry:

| | `--no-panel-tracking` | tracked |
|---|---:|---:|
| blind streaks >= 60 ticks (what arms the WIGGLE) | 24 | **6** |
| longest blind streak | 684 ticks (23 s) | **177** |
| blackout -> first pose, worst | 7.7 s | **6.2 s** |
| ROI unchanged between consecutive ticks | 99.9% | 94.4% |
| calibrated <-> located flips | 0.1% | 0.5% |
| `bot` ms/tick | 4.7 | 7.3 |
| fps (cap 30) | 29.6 | 29.7 |

The ROI columns are the answer to "is it jumpy": at 30 Hz the tracked box is
**unchanged on 94.4% of ticks**, median move 0 px, p90 0 px -- and there is
nothing between 3 and 4 px in the distribution, so `STICKY_PX` is already
taking everything that is measurement noise rather than motion. The remaining
5.6% are the camera actually moving. The baseline's 99.9% is not a better
number, it is a window that was not following anything.

The cost is real and did not surface: `bot` 4.7 -> 7.3 ms of a 33 ms budget,
fps unchanged at the cap.

**Still open after this session.** The clipped-x case above is not a reader
bug and cannot be fixed by looking harder -- the pixels are not in the frame.
It wants either a camera that is not `--no-tab`, or `indoor_visit` accepting a
partial pose, and neither is this module's to decide.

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

- **The live session did not cover everything**, and `--coord-detector shipped`
  is the fallback if any of it misbehaves: no fishing (the dock's low camera),
  no indoor interior other than `indoor1`, no playground leg, and a TTR server
  outage ended the run before a second cog defeat and the book VERIFY trip.
- The one remaining `v2` error on the hand-read set is a 6-vs-8 at 12 px of
  ink, worth 2 degrees of heading. Splitting that pair needs something the
  correlation does not have; hole counting was tried and rejected (17 of 68
  real `6`s count two holes at HUD sizes).
- **A panel clipped by the ROI still invents a row**, in all three readers:
  two frames in the hand-read set show only the panel's lower rows and every
  reader returns junk for `x`. Unchanged by this work and the same family as
  FM-59. The locator's own clipped boxes are NOT this case -- those go through
  `keys_must_be_marked`, which is exactly what these two frames, read at the
  calibrated window, never see.
- **None of the tracking has been driven live.** It is measured on 164
  recordings and 8 114 frames offline; what a real run adds is a 30 Hz frame
  gap instead of the recorder's ~1 Hz, which makes tracking strictly easier
  and scans strictly rarer than anything measured here. Watch the `coord-lock`
  and `reckon %` terms in the perf line; `--no-panel-tracking` is the way back
  and `--coord-detector v2` the way back from the reader.
- **The small end is still FM-70.** The locator now offers bubbles down to
  34 px of paper and `Geometry`'s floors keep a 9 px panel merely hard to read
  rather than impossible, but nothing here was calibrated on one: that still
  wants a lossless capture with the camera pulled back.
