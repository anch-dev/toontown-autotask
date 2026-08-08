# Run recording and offline replay

Record real loop runs (frames + per-tick telemetry), then diagnose
cog-avoidance failures offline with `tools/replay_recording.py` — no live session
needed. Built for FM-2 in `FAILURE_MODES.md`: suspected nametag-detection
dropout when tags are partially occluded by the F1 coordinate-panel overlay,
plus possible avoidance-tuning issues.

## Recording a loop

Add `--record` to either navigator for the **full** mode: every throttled
frame written to disk as lossless PNG. Everything else about the run is
unchanged.

`ttbot/mission/navigate_mission.py` also runs the lightweight **flight recorder** by
default (telemetry + events at full rate, ~1 frame/s on disk, the last 15 s
of video in memory ready to be pinned) — see "Flight recorder" below.
`ttbot/mission/navigate_street.py` records nothing without `--record`.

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
  events.jsonl      one JSON object per structured event (see "Events")
  rec_<ms>.png      raw captured frames (exactly what the cog detector sees),
                    lossless PNG, named by monotonic milliseconds
  rerun.jsonl       written later by tools/replay_recording.py --rerun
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
exist on a given tick is `null`.

**`coords` and `fishing` — what the READERS saw, 2026-08-05.** Everything
above is what the run *concluded*; these two are what the screen actually
offered, which is a different question and an expensive one to answer
afterwards. Reconstructing it means re-running detectors over saved frames,
and the recorder keeps roughly one frame a second — so the reconstruction is
slow, sampled, and for the small-glyph readers **impossible**: measured
2026-08-04, `read_bucket` returns None on a recorded JPEG and `(3, 20)` on a
lossless capture of the same UI.

* `coords` — `lines` (the per-row text in x/y/z/h order, with an **empty
  string** for a row that produced no number), `parsed` (which rows became
  values, by name), `confidence`, `rows_found` (how many rows the detector
  found *structure* for) and `roi`. `rows_found` above `len(parsed)` is the
  FM-42/FM-45 case — the row was there and its value was refused — which is a
  different bug from a row nobody saw.
* `fishing` — `ui_present`, `cast_center`, `bucket`, `jar`, `catch_card`,
  `sell_dialogue`, `bucket_full`, `fish`. **Null means the tick did not
  look**, never "nothing was there": the scan is throttled and a recorder
  that repeated the last reading would turn every gap into a confident claim
  about the pond.

What they are for, and the column proved it on its first run. Through the
2026-08-04 sessions the fishing trip kept losing its coordinate lock on the
dock, and the diagnosis had to be reconstructed from a handful of recorded
JPEGs — which said the `z` row never parsed there. **That was wrong, and
wrong in exactly the way this column exists to prevent.** With per-tick
verdicts, sliced to ticks whose status mentions FISHING (10 496 of them):

```
x: 89.9%   y: 93.5%   z: 90.0%   h: 32.3%
```

`h` is the crippled row, `z` is fine, and the trip was running on a 3-of-4
margin that collapsed whenever anything took the spare. The JPEG sample had
mislead because the recorded frames are lossier than what the bot sees — the
same trap the note above warns about. `tools/replay_recording.py`'s **READER
VERDICTS** block now prints these rates and flags any row that NEVER parsed.
The printed rates are run-wide, so slice by `mission_state` / `status` when a
reader only fails somewhere specific, as the dock does. Since the VFH gap-planner rework,
`heading_bias` means `chosen_target_bearing - route_heading_error` (adding
it to the unbiased command's error reproduces the planner's chosen bearing)
and `escaping` is always false (kept for schema compatibility; gap
commitment replaced the escape arc). Both drivers (`navigate_street`,
`navigate_mission`) embed `graph_snapshots` in the manifest so `--rerun` can
rebuild corridor geometry.

**Which navigator drove a run is read off the manifest's `argv`**, not off a
dedicated field: `--nav model` (the default since 2026-08-06) or `--nav graph`.
`tools/ab_nav_report.py` parses it that way and falls back to the directory
name, which is why the A/B convention is to name run directories
`ab_model_1` / `ab_graph_1`.

**`--rerun` does not yet know about model nav, and it will not say so.**
`_rerun_context_builder` reconstructs the gap planner's walkable set out of
`graph_snapshots` — corridors and junction squares — because that is all a
manifest carries. A model-driven run's live walkable set was the whole zone
region, so a rerun of one silently re-plans it under the *graph's* idea of the
street: the wall wedges will be wrong and the gap choices with them. Until that
is fixed, `--rerun` is trustworthy for `--nav graph` runs and for cogs-only
questions; use `tools/ab_nav_report.py` (which reads recorded outcomes rather
than re-planning) to compare navigators, and `tools/evaluate_field_nav.py` to
exercise the field itself. docs/NAVIGATION.md.

Frames are saved by a background writer thread through a bounded queue: the
live loop never waits on disk. If the disk cannot keep up, frames are
dropped (telemetry is never dropped) and the drop count lands in
`manifest.json`.

### Disk expectations

At the defaults (800x600 game window, 15 fps, fast lossless PNG) each frame
is roughly 0.6–0.8 MB, so budget **~550–700 MB per minute** of recording.
Telemetry is negligible (~0.5 MB/min). Use `--record-fps 5` for long runs
where per-tick telemetry matters more than dense video.

That cost is why `--record` is opt-in — and why incidents happen unrecorded.
The **flight recorder** below is the always-on answer.

## `events.jsonl`: the structured event stream

Telemetry answers "what did the bot see and do on tick N". It cannot answer
"when did something go wrong", because a tick stream has no notion of
*something happening*. `events.jsonl` is that second channel: one JSON object
per event, written by both recording modes, on the **same monotonic clock** as
telemetry's `t_ms` so the two join directly.

```json
{"v": 1, "t_ms": 101500.0, "wall": "2026-08-04T11:02:31.884231+00:00",
 "kind": "fsm_transition", "frame": "rec_101500.jpg",
 "data": {"from": "DRIVING", "to": "BATTLE"}}
```

- `v` — event schema version (`street_runtime.EVENT_SCHEMA_VERSION`).
- `t_ms` — monotonic ms, the same clock and origin as `telemetry.jsonl`'s
  `t_ms`. Join on it, or on `frame`.
- `wall` — ISO-8601 UTC, for lining a run up against a screen video.
- `kind` — see below. The vocabulary is **OPEN**: a consumer that meets a kind
  it has never heard of must carry on, not fail.
- `frame` — the name of the nearest saved frame (the most recent one the
  recorder issued), or null before any frame was captured. In flight mode that
  name is only on disk if the frame was a keyframe or got pinned.
- `data` — free-form per-kind payload, `{}` when there is nothing to say.

**Reserved kinds** (`street_runtime.EVENT_KINDS`): `fsm_transition`,
`handler_outcome`, `refusal`, `reset`, `battle_start`, `battle_end`,
`mission`, `auto`, `task_panel`, `user_mark`, `pin`, plus `recorder_start` /
`recorder_stop`, which the recorder emits for itself and which bracket every
run. The list is a spelling agreement between emit sites, never a filter.

### Emit sites and their data shapes

Every emit is **edge-triggered**: it compares against a remembered previous
value and only formats a string once the edge has fired, because all of this
sits on a loop that has ~33 ms to spend. Two rules decide *where* a site
lives. `ttbot/mission/navigate_mission.py` owns them all, and the FSM ones are inside
`MissionRunner` (the runner is where a transition IS); the ones about
`task_executor`, `auto_pilot` and the readers are in the live loop, because
those modules are **pure** — stdlib-only decision layers that test with no cv2
and no game — and importing `street_runtime` into one to emit from it would
cost exactly that. So their edges are *observed* from the loop instead.

| kind | `data` | emitted at |
|---|---|---|
| `fsm_transition` | `{"from": str, "to": str, "anomaly": <AnomalyKind name>\|null, "reason": str\|null}` | `MissionRunner._emit_transition`, from `_enter` and from the four direct assignments (`start`/`stop`/`park`/`load_mission`). A re-entry into the same state is not an edge and is dropped. |
| `handler_outcome` | `{"handler": str\|null, "state": str, "outcome": "DONE"\|"ESCALATE", "reset_graph": bool (DONE only), "reason": str\|null}` | `MissionRunner._emit_handler_outcome`, off `_apply_handler_result`. **Never on a BUSY tick** — a recovery is BUSY on nearly all of them. |
| `reset` | `{"context": <reset_context>\|null, "result": "done"\|"in_place"\|"failed", "location": str\|null}` | the same place, for `RESET` and `RETURNING`. `in_place` is FM-48's "the game had already moved the toon, so closing the book WAS the reset", read off the handler's `last_result` through `getattr`. |
| `battle_start` | `{"state_from": str}` | BATTLE entry (both doors: the confirmed-signal preempt and a `BATTLE_ENTERED` detector pass through `_emit_transition`). |
| `battle_end` | `{"outcome": str, "levels": list\|null, "gags_spent": int\|null}` | the loop's `battles_resolved` edge, from `BattleReport`. The inline no-handler fallback closes its own fight (`"signal cleared"` / `"timeout"`) so a start is never left hanging. |
| `cog_seen` | `{"event": "present"\|"joined", "key": int, "level": int\|null, "name": str\|null, "index": int\|null, "hp": int\|null, "max_hp": int\|null, "at": float}` | the loop's `_drain_roster_events`, one row per cog a **battle UI v2** fight meets, drained as they turn up rather than at the end. `present` = in the roster when the fight opened; `joined` = walked in mid-fight. **This is the only place a join survives the run**: `battle_end`'s roster is the END state, where a cog that walked in and one that was always there look identical — and a join is what renumbers every roster slot, so it is the first thing to check when a tally looks wrong. `key` is stable for the length of one fight and restarts at 0 in the next. Nothing is emitted under v1, which tracks no roster. |
| `mission` | `{"event": "leg_advance"\|"done"\|"failed", "leg": int, "detail": str\|null}` | `_advance` and `_fail`. |
| `entry_crossing` | `{"verdict": "expected"\|"wrong"\|"unknown", "detail": str, "entrance": str\|null, "kind": "door"\|"tunnel"\|null, "dest_key": str\|null, "leg": str, "area": str\|null}` | the loop's `note_entry_crossing`, once per black screen the entry check judged (`ttbot/mission/entry_check.py`), edged off `WrongInteriorDetector.last_crossing`. **EXPECTED ones are emitted too, and that is the point**: this is the only channel that says the check RAN. A wrong-door line alone cannot tell "it was right every time" from "it was never wired", and never-wired is the state both live bugs were found in. A run with legitimate door/tunnel entries and no rows here has the check switched off (`--no-door-recovery`, or a zone with no extracted world). |
| `executor` | `{"phase": str, "task": str\|null, "detail": str\|null}` | the loop's `note_executor_phase`, on a `(phase, phase_text)` change. A park lands as `phase: "PARKED"` with the give-up reason. |
| `auto` | `{"decision": str, "reason": str\|null}` | the loop's `auto_tick`, once per `AutoDecision` (which is already an edge — `auto_pilot` returns None on the ticks it decides nothing). |
| `task_panel` | `{"outcome": str, "present": bool, "kind": "CHOICE"\|"RETURN"\|null, "selectable": int, "offers": [<card read>]}` | `indoor_ui_actions._emit_panel_read`, once per CHOOSE action — i.e. once per APPEARANCE of the panel, not per tick. A `<card read>` is `{"index", "just_for_fun", "kind", "npc"/"cog"/"item"/…, "supported", "raw_lines", "location": {...}}` (`navigate_mission.card_read_detail`); **`raw_lines` is the OCR's own output and is the field that matters** — every card-reading bug so far has been visible there and nowhere else. This is the only record of a panel that read NOTHING, of a RETURN panel taken unparsed, and of the card that was ACCEPTED; a refusal covers the rest. |
| `refusal` | see below | reader call sites in the loop. |

`gags_spent` is asked of the `BattleReport` first and falls back to the battle
summary's `spent_gags`: the report publishes a *stock*, not a bill, so nothing
carries the number today and `_gags_spent` is where it lands the day one does.

The file is **line-buffered and never fsynced**: each event is on disk the
moment it is written, so an agent can `tail -f` it live, and the loop thread
never waits on the disk for one.

```powershell
Get-Content recordings\20260804-110230-flight\events.jsonl -Wait -Tail 20
```

### Emitting

```python
import street_runtime

street_runtime.emit_event("fsm_transition", {"from": "DRIVING", "to": "BATTLE"})
street_runtime.emit_refusal("laff_reader", "confidence floor", {"score": 0.26})
street_runtime.pin_moment("laff dropped below floor", pre_s=10.0, post_s=10.0)
```

Those three module functions go to whatever recorder the live loop published
(`build_recorder` calls `set_active_recorder`); with nothing recording they are
no-ops costing one attribute lookup, which is what lets an emit site sit
anywhere without being handed a recorder. `RunRecorder.emit_event` /
`.emit_refusal` / `.pin` are the same API on the object.

### Refusals are coalesced

A refusal is the bot's most valuable event *and* its noisiest: a weak glyph
abstains on every tick, so an honest log of "the sign window refused" is
thousands of identical lines. `emit_refusal` therefore folds consecutive
refusals sharing `(reader, reason)` within ~2 s into ONE event:

```json
{"v": 1, "t_ms": 101500.0, "wall": "...", "kind": "refusal",
 "frame": "rec_101500.jpg",
 "data": {"reader": "coordinate_detector", "reason": "sign unclassifiable",
          "count": 50, "first_t_ms": 101500.0, "last_t_ms": 102970.0,
          "detail": {"row": "x"}}}
```

- `count` is the burst length; `first_t_ms` / `last_t_ms` are its span, and the
  event's own `t_ms` is the burst's START.
- `detail` is the **FIRST** occurrence's — it is the one not yet contaminated
  by whatever the run did in response.
- The event is written when the burst ends: a differing refusal, the window
  expiring (noticed on the next call or the next tick), or `close()`. So a
  refusal event can appear in the file after events with a later `t_ms`; sort
  by `t_ms` if order matters.

**`reason` is the coalescing key, so it names a KIND, never an instance.** No
counts, no confidences, no row names — those go in `detail`, which is only
kept from the burst's first occurrence anyway. Wired today, all from
`navigate_mission.main`:

| reader | reasons | detail |
|---|---|---|
| `coordinate_detector` | `pose refused as a teleport` / `bridged by dead reckoning` / `no rows parsed` / `incomplete rows` (`coordinate_refusal_reason`, module level so it is testable) | `{"rows": [...], "status": ...}`, built only on the edge |
| `laff_reader` | `dial unreadable` | — |
| `gag_reader` | `page read failed` / `no stock parsed` / `tracks unread` | the error, or the silent track names |
| `bot_init` | `survey failed` | the error |
| `book_reset` | `location unresolved` | — |
| `task_card` | the resolver's own reason (`building 'X' not found`, `street 'Y' is not graphed yet`, …) or `the card did not parse` / `the reader read it but marked it unsupported` | the whole card read, `card_read_detail` — **`raw_lines` above all**. From `navigate_mission._card_refusal`, one per offered card the run declined. Reason strings come straight from `ResolvedDestination.reason`, so they carry the building name and are NOT bounded coalescing keys; that is deliberate here, since a card is refused a handful of times per visit and the name IS the finding. |

**Not observable from the loop today** (future work — each needs the reader or
detector to publish its abstention, which is a change to a module the loop
does not own): the per-ROW placeholder abstentions inside `coordinate_detector`
(FM-42's sign classification — the loop sees only the assembled fix, so
"incomplete rows" is as fine-grained as it gets), `LowLaffDetector`'s dial
reads (polled *inside* `runner.update`, never handed back), the
`nametag_classifier` abstentions behind `cog_identity_log`, `indoor_ui`'s
balloon/panel non-identifications and `npc_interaction`'s "I did not look"
ticks, `combat_vision`'s plate and badge abstentions during a fight,
`indoor_visit.match_interior`'s ambiguous-spawn retries, and
`book_reset`'s template-vs-OCR disagreement (only the final None reaches a
call site).

## Flight recorder: always-on, ~1 frame/s on disk

`ttbot/mission/navigate_mission.py` records **by default** into
`recordings/<UTC yyyymmdd-hhmmss>-flight/`. Telemetry and events are written
exactly as in full mode; only the frames are cheap.

```powershell
.\venv\Scripts\python.exe navigate_mission.py                     # flight, default dir
.\venv\Scripts\python.exe navigate_mission.py --flight-record runs\tonight
.\venv\Scripts\python.exe navigate_mission.py --no-flight-record  # off
.\venv\Scripts\python.exe navigate_mission.py --record            # full mode instead
```

`--record` **supersedes** flight mode — they never run together. Only
navigate_mission opts in; `ttbot/mission/navigate_street.py` is unchanged and records
nothing without `--record`.

How the frames are handled, all on the existing background writer thread so
the live loop still never waits on disk or on encoding:

- **Ring** — every throttled frame is JPEG-encoded (quality 85, ~5 ms at
  800x600) into a bounded in-memory ring, and that is usually where it dies.
  Bounded three ways, whichever bites first: `ring_seconds` 15, a frame count
  derived from the record fps (`15 s x 15 fps + 2` = 227), and
  `ring_max_bytes` 48 MB. A real 800x600 game frame measures **~76 KB** at
  quality 85 (mean over the `reference_ui/` captures; max 86 KB), so the full
  ring costs **~17–20 MB**. The byte bound is what holds that flat when the
  content is unlike anything measured — random noise encodes at ~360 KB a
  frame, which would be 82 MB over 227 frames.
- **Keyframes** — ~1 frame per second is also written to disk continuously
  (`keyframe_interval_s` 1.0), so there is always low-rate context between
  incidents. ~76 KB/s ≈ **4.5 MB/min, ~270 MB/hour** — two orders of magnitude
  under full mode. The very first frame is always a keyframe.
- **Pins** — `pin(cause, pre_s=10.0, post_s=10.0)` flushes the ring's last
  `pre_s` seconds to disk and keeps persisting every ring frame for the next
  `post_s`, i.e. ~20 s of dense video around a moment that mattered (~150 MB/
  minute of pinned window at 15 fps, so pin incidents, not routine).
  `pin()` returns immediately — the loop thread only posts the request, the
  writer thread does the work. Pins may overlap: a re-pin inside a live window
  **extends** it rather than starting a second clip, so an incident that keeps
  firing produces one continuous stretch. When the window closes, a `pin`
  event lands:

  ```json
  {"kind": "pin", "t_ms": 102000.0,
   "data": {"cause": "cog standoff", "causes": ["cog standoff", "still stuck"],
            "first_t_ms": 101500.0, "last_t_ms": 102400.0, "frames": 10}}
  ```

  `cause` is the first cause, `causes` every cause folded into the window,
  `frames` the number of distinct frames the window claimed. A pin still live
  at `close()` is finalized and emitted there.

**What pins, and what deliberately does not.** A pinned second costs ~150x a
keyframe second on disk, so a pin marks an INCIDENT: every anomaly firing (the
pin goes out *before* the state changes, so the ~10 s that explain it are still
in the ring), every entry into a recovery state, `battle_start`, a handler
ESCALATE (which is how unstick and localization give up), a mission `failed`,
and the executor parking with a give-up reason. Routine transitions —
ACQUIRING → DRIVING, a leg advance, a completed reset parking in IDLE — pin
nothing at all, and a `request_reset` the runner ignores (a handler was already
running) pins nothing either, because an ignored request is not an incident.

**Pin budget.** `max_pinned_seconds` (default **180 s**, `None` disables it)
bounds the whole run, because the emit sites that pin are watchdogs — exactly
the things that fire over and over on a bad night — and unbounded they would
fill the disk with the least interesting incident of the run. Past the budget
`pin()` still emits its event, so the incident is still NAMED and timed:

```json
{"kind": "pin", "data": {"cause": "executor parked: ...",
                         "skipped": true, "reason": "budget"}}
```

...but nothing is persisted and the ring keeps rolling. The budget is spent in
**window seconds**, so an overlapping re-pin (which extends the live clip
rather than starting a second one) is billed only for the seconds it adds.
`manifest.json` carries `pins_skipped`, `pinned_seconds` and
`max_pinned_seconds` alongside `pins`.

Pinned and keyframe files are both `rec_<ms>.jpg` and are not distinguished by
name; telemetry and events reference names, and the `pin` event's time window
says which frames belong to which incident.

### What changes in the schemas (all ADDITIVE)

Old recordings keep replaying — nothing was removed or repurposed.

- `telemetry.jsonl` gains **`frame_mode`**: `"disk"` (full mode — the file is
  there), `"ring"` (flight mode — the frame is only on disk if it was a
  keyframe or got pinned), or null when no frame was captured that tick. The
  `frame` name is issued for every captured frame in both modes.
- `telemetry.jsonl` gains **`coords`** and **`fishing`** (2026-08-05) — the
  readers' own verdicts, described under "What gets written". Absent on every
  older recording, where they read as null; `replay_recording.reader_health`
  reports zero ticks rather than failing.
- `manifest.json` gains `mode` (`"full"` / `"flight"`), `event_schema`,
  `events_written`, `event_errors`, `frames_captured` (frames handed to the
  writer, as against `frames_written` = frames on disk), `keyframes_written`,
  `pinned_frames_written`, `pins`, `encode_errors`, `ring_evicted`,
  `ring_peak_bytes`, `ring_seconds`, `ring_max_frames`, `ring_max_bytes`,
  `keyframe_interval_s`, `jpeg_quality`, `pins_skipped`, `pinned_seconds`,
  `max_pinned_seconds`.

The old invariants all still hold: a full queue **drops** frames rather than
blocking the loop, drop counts land in `manifest.json` (and per-tick as
`frame_dropped`), telemetry is never dropped, and raw saved frames are never
modified after writing.

`tools/replay_recording.py --view` / `--export-annotated` / `--rerun` expect a frame
per telemetry tick, so they are still full-mode tools; `--annotate` says so and
declines on a flight recording. The analyzer's telemetry-only metrics work on
either.

## Diagnosing offline

All modes take the recording directory as the positional argument.

### `--analyze` (default): the diagnosis report

```powershell
.\venv\Scripts\python.exe tools/replay_recording.py recordings\20260722-183000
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
- **Reader verdicts** (2026-08-05) — the per-ROW parse rate for the
  coordinate panel (`x`/`y`/`z`/`h`), a **`<-- NEVER PARSED`** flag on any
  row that produced no number all run, the count of rows found-but-refused
  (FM-42/FM-45's "structure there, value rejected"), and the fishing
  reader's looks / UI-present / bucket / jar counts. "Coordinates degraded"
  tells you the pose was short; this tells you *which row* was missing,
  which is the question that actually leads somewhere. Reads the additive
  `coords` / `fishing` columns, so pre-2026-08-05 recordings report zero
  ticks here rather than failing.

### `--view`: interactive frame stepper

```powershell
.\venv\Scripts\python.exe tools/replay_recording.py recordings\20260722-183000 --view
```

Renders each saved frame with the recorded detections colored by threat
(green -> red, red + DANGER when blocking — same language as the live
dashboard), the coordinate-panel ROI outlined, the bias arrow, and the
status/keys text. Space = play/pause, left/right arrows (or `,`/`.`) =
step, `q` or Escape = quit. Use it to eyeball exactly what the detector saw
on the ticks the analyzer flagged.

### `--export-annotated`: batch annotated stills

```powershell
.\venv\Scripts\python.exe tools/replay_recording.py recordings\20260722-183000 --export-annotated
# Zoom into a collision window instead of writing every frame:
.\venv\Scripts\python.exe tools/replay_recording.py recordings\20260722-183000 --export-annotated --start-ms 100600 --end-ms 104000
.\venv\Scripts\python.exe tools/replay_recording.py recordings\20260722-183000 --export-annotated --limit 25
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
.\venv\Scripts\python.exe tools/replay_recording.py recordings\20260722-183000 --rerun
.\venv\Scripts\python.exe tools/replay_recording.py recordings\20260722-183000 --rerun --conf 0.15 --imgsz 800
```

Re-runs the CURRENT `CogTracker` + `CogAvoider` over the saved frames,
writes `rerun.jsonl` (same detection/threat/avoidance schema), and prints a
recorded-vs-rerun comparison (detection count deltas, heading-bias deltas)
plus the gap-planner counters: ticks with reconstructed SteeringContext,
forward-blocked ticks, no-gap rotation ticks, and target-outside-gap
violations (a structural invariant — must be 0). Context is rebuilt per
tick from the manifest's `graph_snapshots` + recorded pose and unbiased
heading error; recordings without snapshots degrade to cogs-only planning.
Change avoidance constants in `ttbot/navigation/cog_avoidance.py` / `ttbot/navigation/gap_planner.py`, or
drop retrained weights into `models/`, then `--rerun` and compare — no
live session required. Needs the YOLO runtime + CUDA; without them it
prints a clear message and exits instead of crashing.

## Tests

```powershell
.\venv\Scripts\python.exe -m unittest test_run_recording test_event_emission
```

`tests/test_event_emission.py` covers the other half: what the live run PUBLISHES.
It drives the MissionRunner FSM and the loop's observation helpers against a
fake recorder and asserts the emitted shapes (they are a contract with the
offline consumers), that handler outcomes are edges and never BUSY ticks, that
pins fire on incidents and not on routine transitions, that refusal reasons
carry no instance values, and that a whole run with no active recorder emits
nothing at all.

Recorder, event stream, flight recorder, pin budget, serializers, and all
analyzer metrics are covered with synthetic ticks and frames — no game, capture, or
CUDA involved. `RunRecorder.sync()` exists for those tests (and for
diagnostics): it blocks until the writer thread has caught up, which is what
makes ring/keyframe/pin assertions deterministic. **The live loop must never
call it.**
