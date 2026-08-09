# Watching a run (for an AI agent)

`tools/watch_incident.py` is `tools/replay_recording.py --view` for an agent instead of
a human. An agent pays real tokens per image, so the deliverable is **not
video** and **not** a folder of hundreds of annotated stills: it is a small
number of montage "filmstrip" sheets with the bot's beliefs burned into
every cell, plus one markdown digest. The design target is that a whole
incident is understandable in **about three file Reads**, and a whole RUN
in about ten.

It reads recordings exactly as RECORDING.md documents them, plus the
optional `events.jsonl` described below, and it **never writes outside
`<recording>/watch/`** — the raw `rec_*.png` frames feed `--rerun` and
detector retraining and are never touched.

```powershell
.\venv\Scripts\python.exe tools/watch_incident.py recordings\20260802-223651 --storyboard
.\venv\Scripts\python.exe tools/watch_incident.py recordings\20260802-223651 --list
.\venv\Scripts\python.exe tools/watch_incident.py recordings\20260802-223651 --incident 28
```

**Which mode to reach for**: `--storyboard` to observe BEHAVIOUR (the
default first move on any "how did the run go" / "improve X" question), and
`--list` + `--incident` to investigate a specific ANOMALY. The worst
behaviour problems — a toon looping near a crate, or pressing into a fence
the model calls walkable — fire no anomaly at all: the bot is DRIVING with
coordinates locked the whole time, so the incident timeline never points at
them. Telemetry may only say WHERE to look; the conclusion must come from
the pixels.

## The three-Read workflow

1. **`--list`** (stdout, not a file). A numbered timeline of the whole run,
   one line per incident. Pick the index whose kind/summary matches the
   symptom being investigated.
2. **`watch\<id>\summary.md`** — Read this before any image. It carries the
   trigger, the events that landed in the window, the state timeline,
   coordinate health, per-second key/status changes, and which sheet covers
   which time range. Very often the answer is already here and no image is
   needed at all.
3. **`watch\<id>\sheet_<k>.jpg`** — Read the sheet whose time range brackets
   the moment `summary.md` pointed at. One sheet is 12 frames; three sheets
   is the whole window. Read them in order, and stop as soon as the picture
   answers the question.

That is the budget: one command, one markdown Read, one or two image Reads.

The storyboard workflow is the same shape one level up: `--storyboard`,
Read `watch\storyboard\run.md`, then every sheet in order. Six to ten
image Reads covers a whole run, which is cheap enough to do BEFORE forming
a hypothesis and again AFTER a change ships.

## Modes

### `--list` (default)

```
20260802-230653: 781 ticks, 48.1 s, 296 frames  (no events.jsonl -> synthesized from telemetry)
17 incident(s)

 idx       rel          t_ms  kind              summary
   0      0.0s     121325171  run_start         recording starts | IDLE | IDLE - WAITING TO START | coordinates lost for 24.7s (130 ticks) [24.7s]
   1      3.3s     121328453  gap               no telemetry for 9.8s [9.8s]
   3     22.6s     121347796  state             IDLE -> ACQUIRING | WAITING FOR COORDINATES
   5     26.8s     121351937  state             DRIVING -> ENTERING TUNNEL | ENTERING TUNNEL | FACING DOOR
   6     27.8s     121352984  status            ENTERING TUNNEL | PUSHING IN
  14     43.9s     121369062  state             DRIVING -> DONE | inside - settling
  16     48.1s     121373312  run_end           recording ends | DRIVING | DRIVING
```

`rel` is relative to the first tick; `t_ms` is the telemetry clock and is
what `--around-ms` takes. A trailing `[4.2s]` is the incident's own span
(a coordinate-loss run, a telemetry gap). `--limit N` caps the list
(default 200); `--limit 0` prints all of it.

### `--incident N` / `--around-ms T`

```powershell
# 10 s either side of incident 28 (the default window):
.\venv\Scripts\python.exe tools/watch_incident.py recordings\20260802-223651 --incident 28

# Wider, and more sheets:
.\venv\Scripts\python.exe tools/watch_incident.py recordings\... --incident 28 --pre 20 --post 5 --max-sheets 4

# A time you already know, e.g. from a console log or another tool:
.\venv\Scripts\python.exe tools/watch_incident.py recordings\... --around-ms 119638265 --span 12
```

Output lands in `<recording>\watch\incident-028\` (or
`watch\around-<T>ms\`) and consists of `summary.md` plus at most
`--max-sheets` (default 3) `sheet_<k>.jpg` files. Re-running the same
window overwrites in place and deletes the sheets a previous, longer render
left behind, so an agent never Reads a stale sheet as part of the current
incident.

Other flags: `--cols` / `--rows` (default 3x4 = 12 cells per sheet),
`--sheet-width` (default 1280), `--no-annotate` (skip the overlay),
`--map` (add the storyboard's map panel to an incident window's cells).

### `--storyboard`

```powershell
.\venv\Scripts\python.exe tools/watch_incident.py recordings\20260808-183921-flight --storyboard
```

The whole run, evenly, to `watch\storyboard\`: `run.md` plus 2x3-cell
sheets, one cell per `--cell-s` (default 10) seconds of run, capped at
`--max-sheets` (default 12) sheets. Hitting the cap stretches the spacing
and SAYS SO — in `run.md` and on stdout — never silently. A ~5 minute run
is ~6 sheets: read `run.md`, then every sheet in order. That is the whole
budget of "watching a run".

Each cell is the game frame (left, with the usual belief overlay) beside a
**map panel** (right) — see "The map panel" below. The frame is what
HAPPENED; the map is what the bot BELIEVED; a behaviour bug is usually the
two disagreeing.

`run.md` narrates the run in behavioural order: **Where the run went**
(contiguous zone visits, each with the world units actually walked during
THAT visit — teleports and telemetry gaps excluded, so "309 units in 17 s"
is real walking), the state timeline, coordinate health, an event census,
and a sheet index with each sheet's time range, zones and states.

Sampling differences from an incident window, both deliberate:

- **Events do not claim cells** (state changes still do). Anchors claim
  cells in time order, and a hundred coordinate refusals in the first
  battle would spend half the storyboard on the first minute. Event
  markers still land on whichever cell is nearest.
- **Remaining capacity fills farthest-point, not left-to-right**, so
  coverage stays even around whatever the anchors took and the END of the
  run is never starved.

## The map panel

The right half of a storyboard cell (opt-in per incident with `--map`,
off with `--no-map`). Drawn per cell from recorded telemetry plus
`data/world/<zone>.json`:

- **the extracted walkable region** — fill, boundary, holes — with doors
  (orange squares), tunnels (cyan circles) and an interior's labelled
  points in the dashboard's colours. A zone with no extracted world draws
  the manifest's **hand-graph snapshot** instead, captioned `(hand
  graph)`; a zone with neither is a captioned empty panel. Nothing here
  can raise: a map must never lose a cell.
- **the recorded route and goal** (`route_node_ids` against the graph
  snapshot; the goal ring clamps to the panel edge when it is off-map).
- **a trail of the last ~20 s of poses** (`--trail-s`), same zone only,
  BROKEN across a >20-unit jump or a >3 s gap — a segment drawn across a
  teleport would be a walk that never happened. A loop is a visible
  circle in the trail.
- **the toon** as the dashboard's own dot with a heading arrow. The dot
  is **hollow** when the pose is not a current report — a LOST tick whose
  recorded position is the carried last-known value, or a cell centred on
  a stale pose (up to 10 s old) because this tick read nothing.

Two honesty rules, both from real sheets:

- **The zone is the TOON's, not the leg's** (`current_area` over
  `graph_name`): the F1 panel reads in the frame of the zone the toon is
  standing in, and the two diverge whenever a cross-zone leg is loaded.
  When they differ a `leg: <graph>` caption says so, and the route (which
  lives in the leg's frame) is not drawn.
- **`pose off walkable - wrong zone?`** appears when the pose lands
  nowhere within 30 units of the zone's walkable area. That is what a
  coordinate-frame mismatch looks like — seen live when a reset left
  `current_area` unknown and the run kept the leg's stale graph while the
  toon stood in a playground — and without the caption an empty panel
  with a floating dot cannot be told from a viewport over bare ground.

The viewport is centred on the pose at a fixed `--map-span` (default 90)
world units — NOT fitted to the zone, which would render the follower's
whole +/-20-unit wander envelope at three pixels. A cell with no usable
pose falls back to fitting the zone. The `10u` scale bar is bottom-right;
the zone key is the caption, top-left.

`--world-dir` points the region loader somewhere else (tests, A/B of an
extraction change: render the same recording against two world dirs and
compare sheets).

## Gap lines — the machine watches between the cells

A storyboard cell every ~10 s cannot show what happened between two cells,
but the frames between them are already on disk (~1 fps keyframes in
flight mode) and the telemetry is 30 Hz. So every gap of 4 s or more is
SCANNED — up to 40 intermediate frames classified, the telemetry summed —
and the verdict lands as one caption line on the later cell:

```
>> gap 14s: 134u gross/112u net | 1 state flip | lost 4s | void 2s
!! gap 10s: scene void 6s | 1u gross/1u net | lost 10s
```

`>>` is information; `!!` is a FLAG — the machine already thinks you
should zoom, the cell gets an amber-red border, and run.md's **"Zoom
these"** section carries a ready-to-run `--around-ms` command per flag.
That section also carries RUN-LEVEL flags no single gap can see: a FAILED
stretch, a terminal state still active at the last tick past 60 s ("run
ends parked: IDLE for 221s" / "run ends in BATTLE — still active at the
last tick"), and a `battle_start`/`battle_end` imbalance ("a fight never
closed"). The caption parts:

- **`Nu gross/Mu net`** — world units walked (gross, teleports and gaps
  excluded) against straight-line displacement. Gross high with net low is
  churning in place; net far above gross means an unaccounted relocation.
- **`teleported Nu`** — the largest single-step same-zone jump past the
  walking filter. Named whenever it happens; what it FLAGS depends on
  what explains it. An `entry_crossing` event in (or just before — the
  event fires at the blackout, the pose jumps on the far side) the gap
  supplies the honest label: verdict `expected` is `crossed as planned`
  and no flag; a wrong/unknown verdict flags as `crossing: <the event's
  own sentence>`. No crossing, no RESET, no battle/tunnel state → flag
  `teleport w/o reset`, the FM-33 shape. On `20260808-183921-flight`
  these flags independently rediscovered the FM-86 tunnel-retreat
  crossings.
- **`moved w/o keys Nu`** — same-zone movement while no key was held:
  human intervention, or the game moving the toon. Flagged unless a
  battle/tunnel/RESET explains it. On the FM-86 recording it marks
  exactly the stretch CLAUDE.md records as "the user walking the toon
  into the tunnel by hand".
- **`void Ns` / `black Ns`** — scene classes from the frame scan,
  calibrated 2026-08-09 over the recorded corpus: `black` is mean
  brightness under 20; `void` is a Sobel-edge fraction under 0.30 (real
  tunnel-void frames measure 0.215–0.246 against driving-world frames at
  0.385+), which catches the camera inside geometry — wedges, tunnel
  interiors, bare-wall closeups. FLAGGED (`scene void Ns`) when a
  non-world run holds ≥ 3 s OUTSIDE ±4 s grace windows around transitions
  the game repaints the screen for (ENTERING TUNNEL, TRANSITION, BATTLE).
  **A transition into a recovery state grants no grace** — a RESET is the
  CONSEQUENCE of a bad scene, and letting it excuse the pixels that
  caused it is how the 20260809-011919 tunnel void first evaded its flag.

Flags point, they never conclude: the zoom is where the judgment happens.

Four more things the reader trials asked for and got:

- **`run.md`'s zone table is titled "Where the run believed it went"**,
  because it is built from the run's own `graph_name` and can be wrong —
  one trial run reported "barnacleboulevard for 233.7s" for a toon that
  stood in Donald's Dock the whole time. The map's `pose off walkable -
  wrong zone?` caption is the tell (suppressed for 6 s after a genuine
  zone change or tunnel/transition state, where a stale pose is normal).
- **A `## Battles` table** (from `battle_start`/`battle_end` events,
  outcomes untruncated; an unpaired start renders "never ended" — that
  row IS the finding, not a parse error).
- **Identical cells collapse**: ≥3 consecutive cells with the same pose,
  heading, state and keys become one cell captioned `unchanged for 135s
  (13 cells collapsed)`, and the freed budget is re-spent on the busy
  stretches — a run that parks for 70% of its length no longer spends
  half its sheets proving it.
- **`--frame-at <run_seconds>`** copies the nearest raw frame, untouched,
  to `watch/frames/` — for reading the F1 bubble, a sign, or a dialog at
  native resolution. Sheets show THAT something is on screen; the raw
  frame is what it says. Zoom cells also carry `[run +Ts]` beside their
  window-relative time, and `summary.md` prints the run's `t0`, so
  citations stay in one clock. Event text in `run.md`/`summary.md` is
  never truncated (`--list` still truncates; it is a terminal).

## What a cell shows

The frame is the raw capture with `replay_recording.render_tick` drawn over
it — the **same overlay** `--view` and `--export-annotated` use, from
RECORDED telemetry: threat boxes in the dashboard's green-to-red language
with DANGER on blocking ones, the F1 panel ROI outline, the FORWARD BLOCKED
banner, the steer arrow, and the gap-planner histogram strip. No YOLO and no
CUDA are involved, and nothing here imports torch or paddle.

Under it is a caption strip:

```
-0.3s  FAILED  keys:none
(-147.5, 26.4) h=181   leg ttc -> loopylane (drive through)
mission failed - returning to the playground
>> fsm_transition DRIVING -> RESET
```

- **line 1** — time relative to the incident, mission state, held keys, and
  where they apply `BATTLE`, cog count, `FWD BLOCKED`, steering bias. Keys
  are spelled out (`keys:UP+LEFT`, `keys:none`) rather than masked, because
  a caption that overflows its cell is truncated with `..` and a dotted mask
  would read as a cut-off line.
- **line 2** — position and heading, or `LOST` when the fix is not ready,
  plus `RECKONED 0.4s` when the pose came from the dead-reckoning bridge and
  `CACHED-H` when the heading did. The leg follows the pose so that a narrow
  cell truncates the leg (constant across the window) and not the
  coordinates.
- **line 3** — the status string with its `LEG n/m ...` prefix removed; the
  prefix is on line 2 already and would otherwise fill the line.
- **`>>` lines** — events landing on or near this frame, up to two, in cyan.
  The cell also gets an amber border.

## Incidents without `events.jsonl`

A recording made in parallel with the event log has one; **every recording
that already exists does not**, and the tool must be useful on those. With
no events file the timeline is SYNTHESIZED from telemetry:

| kind | meaning |
| --- | --- |
| `run_start` / `run_end` | first and last tick |
| `state` | mission-state change, e.g. `ENTERING TUNNEL -> DONE` |
| `status` | status *phase* change that held for at least 1 s |
| `coord_lost` | a run of not-ready / lost ticks over 2 s, with its span |
| `battle_start` / `battle_end` | the telemetry `battle` flag toggling |
| `gap` | over 1.5 s between consecutive ticks (the loop stalled or the process was busy elsewhere) |

Two rules keep that list readable, and both matter:

- **The status string is normalised before it is compared.** It embeds live
  counters (`DEAD RECKONING 0.4s`), so a raw comparison makes an incident of
  nearly every tick — every number becomes `#` first. On top of that a new
  reading must HOLD for a second before it counts, which keeps the one-tick
  `AVOIDING` / `HEADING CACHED` flicker out while keeping real phase changes
  like `FACING DOOR` -> `PUSHING IN`.
- **Incidents within 300 ms are one incident.** A mission-state change always
  drags a status change along with it; listing both doubles the timeline for
  no information. The merged line shows up to four summaries and counts the
  rest.

Measured on the real recordings in `recordings/`: a 48 s run yields 17
incidents and a 450 s run yields 64 — a timeline an agent can read in one
pass, not a per-tick dump.

## Frames are not evenly spaced

Never assume 15 fps PNGs. Flight recordings keyframe at roughly 1 fps in
JPEG and go dense only inside pinned windows, and even a normal recording
drops frames when the disk falls behind. So a cell is never "the frame at
time T": ideal sample times are computed evenly across the window and then
**snapped onto the nearest frame that actually exists**, with duplicates
collapsed.

**In flight mode telemetry names far more frames than exist.** A `frame` is
issued for every captured frame and `frame_mode` is `"ring"`, but the file
only reached disk if it was a keyframe or got pinned — the ring dropped the
rest. So the frame pool is **one directory listing**, not the telemetry: a
single `iterdir()` rather than a stat per candidate, because a long flight
run issues a name per tick. Selecting from telemetry alone would fill a
sheet with "frame missing" cells while real keyframes seconds away went
unused. `frame_mode` documents the mechanism but is never the test — a
full-mode frame can be dropped by a full writer queue too, so the directory
is the only honest answer. If the listing fails, the tool degrades to
trusting telemetry rather than refusing to render.

`--list`'s header says which world you are in:

```
20260804-110230-flight: 12000 ticks, 800.0 s, 812 frames on disk of 12000 issued, flight mode  (64 events from events.jsonl)
```

Other consequences worth knowing:

- A sparse window simply yields fewer cells than the grid could hold.
- Events and mission-state changes are anchors and claim up to half the
  cells first, so an interesting moment is never sampled past; the rest is
  an even sweep so the window still reads as a filmstrip.
- A window containing **no** frames falls back to the nearest frames in the
  recording (typically the two bracketing keyframes) and says so, in
  `summary.md` and on stdout. Empty is the wrong answer when there is
  footage either side.
- A frame the recorder dropped renders as a grey "frame missing" cell rather
  than losing the cell and shifting everything after it.

## `events.jsonl`

One JSON object per line, on the same monotonic clock as `telemetry.jsonl`
(RECORDING.md is the authority on the writer; this is what the reader does
with it):

```json
{"v":1,"t_ms":119638265,"wall":"2026-08-04T11:02:31.884231+00:00","kind":"fsm_transition","frame":"rec_119638265.jpg","data":{"from":"DRIVING","to":"RESET","anomaly":"STALLED"}}
```

When the file is present its events **are** the timeline; the telemetry
synthesis above is used only when it is absent or empty. Every run is
bracketed by `recorder_start` / `recorder_stop`.

Three properties of the file shape what this tool does with it:

- **It is not in `t_ms` order.** A `refusal` is coalesced across its burst
  and written when the burst *ends*, carrying the burst's **start** as its
  own `t_ms` — so it lands in the file after events that happened during it.
  `load_events` sorts by `t_ms`, without which index N in `--list` would not
  be the Nth thing that happened and an incident's cause would print after
  its effect.
- **`frame` is a hint, not a selection.** It is the most recent saved frame
  at emit time, not the nearest in either direction. Display frames are
  always chosen by `t_ms` against the frames that exist.
- **`refusal` and `pin` are stretches, not moments.** Their `data` carries
  `first_t_ms` / `last_t_ms`, so their incidents carry a span (shown as
  `[1.4s]` in `--list`) and `--incident` hangs its `--post` padding off the
  *end* of the burst. Ten seconds either side of the start of a twenty
  second burst would never show how it finished.

### One line per kind

| kind | `data` | rendered as |
| --- | --- | --- |
| `fsm_transition` | `from, to, anomaly, reason` | `DRIVING->RECOVER STUCK (STALLED): soft stall` |
| `handler_outcome` | `handler, state, outcome, reset_graph, reason` | `door_recovery/RECOVER_DOOR->DONE +reset_graph: walked back out` |
| `refusal` | `reader, reason, count, first_t_ms, last_t_ms, detail` | `coordinate_detector x50: sign unclassifiable (over 1.4s) [{"row":"x"}]` |
| `reset` | `context, result, location` | `battle escalation->in_place @ Toontown Central` |
| `battle_start` | `state_from` | `from DRIVING` |
| `battle_end` | `outcome, levels, gags_spent` | `WON levels=[1,2] gags 3` |
| `mission` | `event, leg, detail` | `leg_advance: ttc -> loopylane (drive through)` |
| `auto` | `decision, reason` | `START: task picked` |
| `executor` | `phase, task, detail` | `VERIFY Cold Callers: book says 2 of 3` |
| `pin` | `cause, causes, first_t_ms, last_t_ms, frames` | `cog standoff + still stuck (10 frames, over 1.6s)` |
| `user_mark` | `note` | `here is where it goes wrong` |
| `recorder_start` / `recorder_stop` | `mode, entry_point, ticks, ...` | `flight mode, navigate_mission, 15 fps` / `flight mode, 80 ticks, 40 frames` |

Two details worth knowing. A `pin` prefers **`causes`** over `cause`: a
re-pin *extends* the live window rather than opening a second one, so the
list is everything that fired into that stretch and `cause` is only the
first of them. And a `refusal`'s `detail` is the **first** occurrence's —
the one not yet contaminated by whatever the run did in response.

A `pin` is also the one incident kind that *guarantees* footage: the whole
point of the window is that the ring was flushed to disk around it, so a
montage there is dense rather than 1 fps.

**The vocabulary is OPEN.** An unknown kind, and any known kind whose
expected keys are absent, renders generically as `key=value` pairs; field
names are matched tolerantly besides (`from` / `prev` / `previous` / `old`,
`to` / `next` / `new`, and so on). A malformed line, a non-object line, a
missing `t_ms` and a missing file are all skipped or defaulted, never
raised.

In **cell captions** the marker uses a short label, because the full kind
name costs a fifth of the line at cell width: `fsm`, `handler`, `battle+`,
`battle-`, `rec+`, `rec-`, `mark`. Anything else keeps its own name.
`--list` has a whole column and always prints the real kind.

## Tests

```powershell
.\venv\Scripts\python.exe -m unittest test_watch_incident
```

Synthetic recordings in a temp directory — small generated frames, a few
dozen ticks, an `events.jsonl` carrying every wave-2 kind in its real data
shape (including an out-of-order refusal), plus a no-events variant, a
sparse-JPEG variant, and a flight variant whose issued frame names mostly do
not exist on disk. Covers both `--list` paths, one summary assertion per
event kind, burst spans, sheet and summary creation, cell count and
sampling, nearest-frame selection, the on-disk frame filter, event markers
landing in the right cell's caption, unknown event kinds, and that nothing
outside `watch\` is written. No game, no CUDA, no real recording needed.
