# Watching an incident (for an AI agent)

`tools/watch_incident.py` is `tools/replay_recording.py --view` for an agent instead of
a human. An agent pays real tokens per image, so the deliverable is **not
video** and **not** a folder of hundreds of annotated stills: it is a small
number of montage "filmstrip" sheets with the bot's beliefs burned into
every cell, plus one markdown digest. The design target is that a whole
incident is understandable in **about three file Reads**.

It reads recordings exactly as RECORDING.md documents them, plus the
optional `events.jsonl` described below, and it **never writes outside
`<recording>/watch/`** — the raw `rec_*.png` frames feed `--rerun` and
detector retraining and are never touched.

```powershell
.\venv\Scripts\python.exe tools/watch_incident.py recordings\20260802-223651 --list
.\venv\Scripts\python.exe tools/watch_incident.py recordings\20260802-223651 --incident 28
```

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
`--sheet-width` (default 1280), `--no-annotate` (skip the overlay).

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
