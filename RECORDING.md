# Run recording and offline replay

Record real loop runs (frames + per-tick telemetry), then diagnose
cog-avoidance failures offline with `replay_recording.py` — no live session
needed. Built for FM-2 in `FAILURE_MODES.md`: suspected nametag-detection
dropout when tags are partially occluded by the F1 coordinate-panel overlay,
plus possible avoidance-tuning issues.

## Recording a loop

Add `--record` to either navigator. Everything else about the run is
unchanged; without the flag the recorder does not exist.

```powershell
# Street shuttle (single leg):
.\venv\Scripts\python.exe navigate_street.py --target mml-tunnel --record

# The full mission loop (playground -> Loopy Lane -> shuttle until Escape):
.\venv\Scripts\python.exe navigate_mission.py --record

# Explicit directory and a lower frame rate:
.\venv\Scripts\python.exe navigate_mission.py --record runs\tonight --record-fps 10
```

- `--record [DIR]` — DIR defaults to `recordings/<UTC yyyymmdd-hhmmss>/`.
- `--record-fps N` — maximum saved-frame rate (default 15). Telemetry is
  written on EVERY loop tick regardless of this setting.

Stop the run normally (Escape / arrival / mission end). On exit the recorder
prints where the recording went, how many frames were written or dropped,
and the measured recording overhead (typically ~0.2–0.5 ms per tick).

### What gets written

```
recordings/20260722-183000/
  manifest.json     entry point, argv, graphs/mission, frame size, panel ROI,
                    record fps, wall times, tick/frame/drop counts, git rev
  telemetry.jsonl   one JSON object per loop tick (see below)
  rec_<ms>.png      raw captured frames (exactly what the cog detector sees),
                    lossless PNG, named by monotonic milliseconds
  rerun.jsonl       written later by replay_recording.py --rerun
```

Each telemetry tick records: monotonic + wall timestamps, saved frame name
(or null), status string, mission state/leg (mission runs), the coordinate
fix (raw + smoothed OCR, ready/lost/cached-heading flags), position/heading,
route node ids, the applied command AND the pre-bias (unbiased) command,
detections `[x0,y0,x1,y1,conf]`, per-detection threat breakdowns
(proximity/centrality/offset/height_fraction/blocking/ghost), the avoidance
summary (heading_bias, raw_bias, engaged, blocked, forward_allowed,
total_threat, away_direction, hold_turn, escaping, plus the gap-planner
keys `gaps` — free bearing intervals in degrees — and `context_used`), the
actual key state, cog inference ms, and loop ms. Any piece that does not
exist on a given tick is `null`. Since the VFH gap-planner rework,
`heading_bias` means `chosen_target_bearing - route_heading_error` (adding
it to the unbiased command's error reproduces the planner's chosen bearing)
and `escaping` is always false (kept for schema compatibility; gap
commitment replaced the escape arc). Both navigators embed
`graph_snapshots` in the manifest so `--rerun` can rebuild corridor
geometry.

Frames are saved by a background writer thread through a bounded queue: the
live loop never waits on disk. If the disk cannot keep up, frames are
dropped (telemetry is never dropped) and the drop count lands in
`manifest.json`.

### Disk expectations

At the defaults (800x600 game window, 15 fps, fast lossless PNG) each frame
is roughly 0.6–0.8 MB, so budget **~550–700 MB per minute** of recording.
Telemetry is negligible (~0.5 MB/min). Use `--record-fps 5` for long runs
where per-tick telemetry matters more than dense video.

## Diagnosing offline

All modes take the recording directory as the positional argument.

### `--analyze` (default): the diagnosis report

```powershell
.\venv\Scripts\python.exe replay_recording.py recordings\20260722-183000
```

- **Detection dropouts (FM-2 check)** — detections are associated into
  tracks (IoU / center distance); a track present before and after a tick
  but missing at it is a dropout. Each dropout is tested against the full
  info-bubble blind-spot zone (`cog_avoidance.INFO_BUBBLE_ZONE_FRACTION`,
  the white thought-bubble graphic, much larger than the coordinate-text
  ROI): the headline **"% of dropouts adjacent to the info-bubble zone"**
  is the direct measurement of the FM-2 occlusion hypothesis. High % = the
  bubble is killing detections; low % with many dropouts = a general
  detector issue. The legacy attribution against the small text ROI
  expanded by 20 px (`--panel-margin` to change) is still printed for
  comparison with older reports — it under-counted badly (0% vs 42% on the
  20260722-025914 collision recording).
- **Track continuity** — track count, mean track length, per-track
  detection rate. Fragmented, short tracks mean flickery detection even
  without full dropouts.
- **Avoidance response** — per threat episode (contiguous nonzero total
  threat): duration, peak threat, peak |bias|, whether the forward block
  engaged, and the latency from first detection to first nonzero bias.
  Long latency or "never biased" episodes point at the engage threshold /
  smoothing constants rather than the detector.
- **Steering wobble** — bias sign flips per second while engaged, plus the
  |bias| distribution. High flip rates mean the toon is see-sawing
  (smoothing/hysteresis tuning).
- **Command stream sanity** — of the ticks where avoidance was engaged, the
  fraction where the biased command actually differed from the unbiased
  one. Near 0% means avoidance "engaged" without ever changing behavior.
- **Coordinate health** — ready / lost / cached-heading percentages, to
  separate perception problems from avoidance problems.

### `--view`: interactive frame stepper

```powershell
.\venv\Scripts\python.exe replay_recording.py recordings\20260722-183000 --view
```

Renders each saved frame with the recorded detections colored by threat
(green -> red, red + DANGER when blocking — same language as the live
dashboard), the coordinate-panel ROI outlined, the bias arrow, and the
status/keys text. Space = play/pause, left/right arrows (or `,`/`.`) =
step, `q` or Escape = quit. Use it to eyeball exactly what the detector saw
on the ticks the analyzer flagged.

### `--export-annotated`: batch annotated stills

```powershell
.\venv\Scripts\python.exe replay_recording.py recordings\20260722-183000 --export-annotated
# Zoom into a collision window instead of writing every frame:
.\venv\Scripts\python.exe replay_recording.py recordings\20260722-183000 --export-annotated --start-ms 100600 --end-ms 104000
.\venv\Scripts\python.exe replay_recording.py recordings\20260722-183000 --export-annotated --limit 25
```

Writes the `--view` overlay onto COPIES of every saved frame, to
`<recording>/annotated/<same filename>`. Each image is self-contained:
threat boxes in the dashboard colors with per-box threat values, the F1
panel ROI outline, the bias arrow + steer text, the FORWARD BLOCKED banner,
the gap-planner histogram strip along the bottom edge (free gaps green,
blocked bearings red, white dead-ahead tick, amber chosen-target marker —
drawn from the recorded `gaps`/`target_bearing` keys, so pre-planner
recordings simply omit it), and, for new mission recordings, a right-side
graph panel showing corridor and node areas, the planned route, current
position, and heading. The old
multi-line debug HUD is intentionally omitted from batch exports; interactive
`--view` retains it. Older recordings without stored graph snapshots export
the game overlay alone.
Reviewable in any image viewer or directly by an AI assistant — no
interactive window needed.

**The raw `rec_<ms>.png` frames are never modified**: they are the input to
`--rerun` and to future detector retraining, so annotations only ever land
on the copies in `annotated/`. `--start-ms` / `--end-ms` select a time
window by telemetry `t_ms`; `--limit N` caps the number of files.

### `--rerun`: the tuning loop

```powershell
.\venv\Scripts\python.exe replay_recording.py recordings\20260722-183000 --rerun
.\venv\Scripts\python.exe replay_recording.py recordings\20260722-183000 --rerun --conf 0.15 --imgsz 800
```

Re-runs the CURRENT `CogTracker` + `CogAvoider` over the saved frames,
writes `rerun.jsonl` (same detection/threat/avoidance schema), and prints a
recorded-vs-rerun comparison (detection count deltas, heading-bias deltas)
plus the gap-planner counters: ticks with reconstructed SteeringContext,
forward-blocked ticks, no-gap rotation ticks, and target-outside-gap
violations (a structural invariant — must be 0). Context is rebuilt per
tick from the manifest's `graph_snapshots` + recorded pose and unbiased
heading error; recordings without snapshots degrade to cogs-only planning.
Change avoidance constants in `cog_avoidance.py` / `gap_planner.py`, or
drop retrained weights into `models/`, then `--rerun` and compare — no
live session required. Needs the YOLO runtime + CUDA; without them it
prints a clear message and exits instead of crashing.

## Tests

```powershell
.\venv\Scripts\python.exe -m unittest test_run_recording
```

Recorder, serializers, and all analyzer metrics are covered with synthetic
ticks — no game, capture, or CUDA involved.
