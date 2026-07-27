# Development milestones

This file is the maintained goal tracker for the bot. The top unchecked
milestone is the current one. Update it as work lands.

## Target: the autonomous loop

Figure out where to go, go there, repeat — with task OCR deciding the
destination, graph navigation getting there, cog detection avoiding (or
seeking) fights, and a state machine noticing when anything goes wrong.

## Live validation log — 2026-07-26 (INIT → START, TTC playground)

First real end-to-end run of the dashboard workflow. INIT now reads the
whole toon correctly with cog detection ON:
`area=Toontown Central / Playground laff=23/23 gags=T3:5 S3:5 tasks=2`,
task resolving to `sillystreet` node 65 at fuzzy 100.

Four bugs found and fixed:

1. **PaddleOCR was silently disabled whenever cog detection was on.**
   `paddlepaddle-gpu` (nightly, cuDNN 9.9) and `torch 2.12.1+cu130` bundle
   incompatible cuDNN; whichever imports second dies with WinError 127.
   `CogPipeline(enabled=True)` imports torch at startup, so paddle lost, and
   `default_reader` fell back to the rendered-line backend WITHOUT SAYING SO
   — task cards came back as nearest-vocabulary guesses ("The Laughin' Place
   Paper Airplanes Canned Bottles") and the book location read as None.
   Fixed by swapping to CPU `paddlepaddle` 3.3.1 (nothing on the driving path
   needs paddle; `coordinate_detector` is template matching, `laff_reader` is
   pure cv2) plus `enable_mkldnn=False` — the CPU build cannot run PP-OCRv5
   detection through oneDNN and fails to EMPTY TEXT rather than to an error.
   The silent fallback now prints a loud warning. Rollback wheel URL is in
   the paddlepaddle-gpu dist-info `direct_url.json`.
   Import order still matters, just the other way: torch first, then paddle.
2. **START pressed on the dashboard left focus on the dashboard**, so every
   synthetic key was swallowed and the toon stood still until the stall
   watchdog reset it. `DXCamCapture.focus()` + a call in `request_start`.
   (Clicks are exempt — they focus their target — which is why the book
   survey worked and driving did not.)
3. **`apply_mission` swapped the runner onto the new mission before loading
   its graphs**, so an unroutable street failed halfway: the bot drove leg 1,
   transitioned, then died on leg 2 with a bare `KeyError: 'sillystreet'`.
   Graphs are now validated up front and the refusal lands on the dashboard.
4. Silly Street routing enabled (`_playground_leg(street)` steers at the
   street's own tunnel label); cog patrols gated to two-tunnel streets.

5. **A task could drive the WRONG mission entirely.** `apply_mission` swapped
   the runner onto the new mission before resolving its target nodes, so an
   unresolvable target (the ttc graph had no `sillystreet` tunnel label) threw
   inside the Tk callback, got swallowed, and left the loop driving the new
   legs against the OLD mission's `targets` — the Silly Street task walked the
   toon to Loopy Lane. Resolution now happens before `load_mission`, and the
   refusal lands on the dashboard.

**First full task executed end to end, 2026-07-26**: INIT → pick task → START
→ across the TTC playground → Silly Street tunnel → down the street (route
`0,1,2,5,6,33,32,30,9..18` → door 65) → inside The Laughin' Place, greeted by
Honey Haha → progress re-read from the book → `Mission complete.`

Open, needs the user:

- **`ttc` node 15 was an unlabelled tunnel; labelled `sillystreet` by
  inference** — it was the only unlabelled tunnel and Silly Street the only
  unaccounted-for exit (goofyspeedway/punchlineplace/loopylane were taken).
  Verified live, but worth a second look if a route ever heads the wrong way.
- **A book left open by a stopped run derails the next INIT**: `open_book`
  correctly reports "already open", but the tab clicks then fail and
  `is_tasks_page` false-positives on the world, yielding phantom tasks
  ('Freddy', 'BANK'). Starting from a closed book works every time.
- Dashboard layout: `place_beside` sizes against the full screen rather than
  the work area, so the frame hangs ~56 px under the taskbar, and START sits
  ~900 px below the last status row on a 1440p-tall panel.

## Live validation log — 2026-07-26 (cog hunt: "8 Level 2+ Cogs", TTC)

Second live session, driving a real WANTED task off the book. Four more bugs,
all found live and all reproduced offline against recordings before fixing.

6. **The bot exited the process whenever a task ended or failed.** The
   `TaskExecutor` was only constructed under `--inject-task`; the dashboard
   INIT→START path never had one, so DONE and FAILED fell through to the live
   loop's `break` and took the whole bot down ("it gave up and closed
   itself"). It is now built unconditionally — dormant with no task in flight,
   so plain `--mission` runs are unchanged — and START hands it the plan it
   already built (`offer_plan`) instead of letting it re-resolve.

7. **A toon standing on the wrong street planned in the wrong coordinate
   frame.** `bot_init` reported `area_graph` as the *playground* graph even
   when the book said the toon was on Silly Street, so a Loopy Lane cog task
   got the bare `ttc -> loopylane` approach leg and planned ttc-graph routes
   against Silly Street coordinates. `area_graph` is now the STREET graph when
   the book names a graphed street (`playground_graph` carries the playground
   for Toon HQ / the gag shop), and `task_missions._prefix` takes
   `current_graph`: on a sibling street it prepends a walk back out through the
   tunnel, so every leg runs in the frame it was planned in.

8. **"Waiting for other Toons…" was read as the gag panel.** Multi-toon street
   battles are the normal case, and after your pick the game shows a red box
   of almost exactly the gag panel's shade and aspect — `find_panel` matched
   it, `analyze` said CHOOSING, and the controller concluded its click had
   failed and re-clicked, onto the box's BACK arrow (which cancels the pick).
   Recorded, reproduced offline, and fixed two ways: `is_waiting_panel`
   (largest near-white blob ≥ 10% of the panel — 39.7% measured on the waiting
   box, ≤ 0.4% on every real gag panel) reports `IN_BATTLE_WAITING`, and
   `BattleMachine._round_clock_running` suppresses the click-confirm retry
   while the round timer is confidently counting down. Replaying the recorded
   battle: before, three THROW clicks and no second round; after, zero spurious
   clicks and the intended THROW→SQUIRT alternation.

9. **Every stall abandoned the task.** A soft stall (the toon walked into
   street geometry) escalates to a book reset, and the executor treated the
   resulting IDLE as a failure — so an 8-cog hunt could never survive one
   wrong turn. A *completed* reset now resumes: the plan is rebuilt from the
   playground the toon is standing in, banked defeats are carried, and it
   gives up only after `max_resets` (3).

Also added: `ANOMALY <kind> -> <state>: <detail>` is printed when a watchdog
diverts a run (it used to walk home silently), and a rolling `perf:` line.

**Loop cost, measured 2026-07-26** (the `loop_ms` the dashboard used to show
excluded the whole dashboard render, so it read a comfortable 20 ms while the
tick was really 43 ms):

| where | tick | bot | dashboard | fps |
|---|---|---|---|---|
| street, cog detection on, before | 43 ms | 30 | 13 | 22.5 |
| street, cog detection on, after  | 38 ms | 28 | 10 | 24.5 |
| playground, detection off        | 25 ms | 18 |  7 | 29.0 |

Two changes bought that: the dashboard image is now only RENDERED on ticks the
window will accept one (`DashboardWindow.image_due`; the blit was rate-limited
but the render above it ran every tick and was thrown away), and the Tk status
rows refresh at 5 Hz instead of 30 (`pump()` still runs every tick, so the
Start/Stop button is as responsive as before).

Remaining budget on the street: YOLO ~9 ms, the dashboard ~10 ms, and ~10 ms
that is a plain `time.sleep(f1_settle)` in `Perception.read` — the coordinate
OCR itself is only 2.4 ms/frame and the dxcam grab 0.3 ms. `--f1-settle 0`
is therefore the single biggest untested lever (~+25% ticks); it is left alone
here because the settle delay is calibration, not overhead by accident.

### The tkinter frame-rate regression (2026-07-26)

> **Status: NOT resolved live.** Everything in the next three sections is
> measured offline and the numbers hold, but after all of it the user reports
> "a mild improvement during live runs but still worse than before the latest
> commit." The offline tick is now *faster* than the pre-tkinter baseline, so
> the remaining symptom is something the replay harness does not model — the
> game process itself, the F1/capture handshake, or live frames. **Read
> PERF_HANDOFF.md before continuing**; it carries the open hypotheses and the
> live experiments that discriminate between them.


`b0ab3d1` cost a fifth of the street tick rate and halved what a human saw.
Measured by replaying 200 recorded Loopy Lane `DRIVING` frames through each
revision's per-tick work, with a real Tk window placed the way the live run
places it (game 800×600, view pane 1274 px → a 0.63 Mpx blit):

| per-tick stage (avg ms) | `0e985dc` | `b0ab3d1` | after this fix |
|---|---|---|---|
| YOLO + VFH + keys | 11.35 | 11.65 | 10.2 |
| f1 settle sleep | 10.35 | 10.35 | 0 |
| `visualizer.render` | 6.94 | 7.13 | **2.46** |
| **paint** | **2.33** `imshow` | **7.88** Tk blit | **10.60** (now every tick) |
| `is_black_screen` | 3.49 | 3.52 | 0.15 |
| OCR + smoother | 2.20 | 2.18 | 2.12 |
| `window.pump` | — | 1.04 | 1.80 |
| anomaly detectors | 0.01 | 0.81 | 0.49 |
| **whole tick** | **36.2 ms** | **48.5 ms** | **27.3 ms** |
| loop fps / repaint fps | 28 / 28 | 21 / 15 | **30 (capped) / 30** |

The harness tracks reality: it predicts 28 fps for `0e985dc` and the pre-tkinter
recordings ran 29.3 / 31.5 / 29.3 / 29.5 fps on street driving; it predicts 21
for `b0ab3d1` and the live reading was 22.5.

**70% of the regression was one call.** `Label.configure(image=)` with a fresh
`ImageTk.PhotoImage` every frame allocates a Tk image, drops the old one, and
re-propagates the label's geometry — 4.4 ms for the configure on top of 2.1 ms
to build the photo, against 1.8 ms for the `cv.imshow` + `waitKey(1)` it
replaced. `pump()` every tick added 1.0 and the wave-2 detectors 0.8 (all of it
`LowLaffDetector`'s once-a-second `read_laff`). `is_black_screen` was **not**
part of it — it is byte-identical in `0e985dc` and `b0ab3d1`; striding it is
new headroom.

That 1.8 ms corrects DASHBOARD.md's claim that `cv.waitKey(1)` cost 15.3 ms per
tick and that Tk was therefore *cheaper*. Both numbers are real: `waitKey(1)`
blocks for a full 15.6 ms timer tick when it is called with nothing to do, which
is what a tight measurement loop does, but in the mission loop there is ~28 ms
of perception and planning between paints, so its event queue is never empty and
it returns immediately. Measured in the real pipeline it is 1.77–1.80 ms across
runs — and the pre-tkinter recordings settle it independently, since a 15 ms
`waitKey` would have capped them near 20 fps and they actually ran 29–31.

Three fixes, all measured, none costing sharpness:

- **`_blit` pastes into one persistent `PhotoImage`** instead of building a new
  one per frame (rebuilt only when the target size changes, since `paste`
  cannot reshape a Tk image). −8.5 ms per painted frame, identical pixels —
  verified by screen-grabbing the view pane.
- **The corridor shading is cached** (`GraphVisualizer._shaded_base`). It is a
  full-frame `addWeighted` plus ~60 `fillPoly`s that is identical on every tick
  spent inside one segment. −2.6 ms per render, pixel-identical to a fresh draw.
- **The cog thumbnail uses `INTER_LINEAR`** — an 800×600 → 688×516 downscale
  where `INTER_AREA` costs 1.00 ms and `INTER_LINEAR` 0.34 for a mean absolute
  pixel difference of 0.36.

A painted frame went 22 ms → 13 ms, which fits inside a 33 ms tick alongside the
~16 ms bot half, so **`--dashboard-fps` now defaults to 30** and the repaint is
back at the loop's own rate. If the `perf:` line ever shows the loop under its
`--fps` cap, `--dashboard-fps 20` is the first knob.

`--view-pixels` turned out to be a weak lever *on this layout*: beside an
800×600 game the view pane is 1274 px wide, so the render already lands at
0.63 Mpx — under the 640k cap. The cap is insurance against a maximised
dashboard, not a routine tuning knob.

### Capture latency: 30 fps and still laggy (2026-07-26)

The loop rate is not the whole story. `start_stream` was started at `args.fps`,
so the dxcam capture thread and the control loop were two free-running 30 Hz
clocks — and **the frame the loop acted on was 21 ms old at the median and
36 ms at p90**, on top of the ~12 ms the tick spends between capture and
pressing a key. That is pure control latency and the `perf:` line could not
show it. Present since the first street-navigation commit, not a tkinter
regression; it only became the dominant symptom once the loop was back at 30.

| `--capture-fps` | tick | frame age median | p90 | process CPU |
|---|---|---|---|---|
| 30 (was) | 11.48 ms | 21.4 ms | 35.7 ms | 36.2% of a core |
| 60 | 11.51 | 13.2 | 21.6 | 37.1% |
| 90 | 11.32 | 11.5 | 16.4 | 38.8% |
| **120 (now)** | **11.17** | **10.5** | **15.4** | **40.1%** |

Sampling faster costs 4% of one core and does not change tick time, so
`--capture-fps` now defaults to 120 and is decoupled from `--fps`. The
`perf:` line reports **`frame age`** so this is visible next time.

Raising the repaint to 30 fps was checked for collateral damage and has none:
the dashboard costs 26% of one core at 30 fps and 25.6% at 15 (1.3% of the
machine either way), so it is not what starves the game.

### Steering lag: why it oversteers (2026-07-26)

Capture staleness was only a third of it. **`CoordinateSmoother` reports the
circular MEAN of the last 5 headings, which is a centred estimator** — it
describes the middle of its window, so the heading the follower steers on is
`(n-1)/2` frames old. Measured by replaying every recording's raw OCR
coordinates through the real smoother and finding the shift that best aligns
its output with the raw series:

| recording | tick | x/y lag | **heading lag** |
|---|---|---|---|
| 20260723-231716 | 34.6 ms | 69 ms | **104 ms** |
| 20260724-011748 | 46.7 ms | — | **93 ms** |
| 20260724-013544 | 32.5 ms | 65 ms | **65 ms** |

65–104 ms of dead time in the one signal the controller acts on. Dead time in
a proportional controller is exactly what produces overshoot and wobble, so
this is the "oversteering / strange steering" report, and it is also why
`0e985dc` had to fight wobbling with steering constants.

Four replacements were evaluated across all ten recordings for lag *and* for
misreads leaking past the outlier rejection (FM-7's squished info bubble):

| estimator | heading lag | misreads leaked |
|---|---|---|
| `median5` (was) | 65–104 ms | baseline |
| `median3` | 32–49 ms | ~1.4x |
| `latest` | 0 ms | ~3x |
| `linfit5` (least-squares "zero-lag" fit) | 0–35 ms | **5–9x — worst** |
| **`median5` + turn-rate lead (now)** | **0–49 ms** | **unchanged** |

The obvious zero-lag filter is the *worst* choice: least squares is
outlier-dominated. What works is keeping the median and cancelling its known
lag with a turn rate taken from the **smoothed output** series and reduced with
a median, clamped to ±25°. Leak counts and p99.9 step are indistinguishable
from no lead at all. Heading lag measured after: 104→35, 93→47, 65→32 ms.

Position is deliberately **not** led: same ~68 ms, but at walking speed that is
under 1.5 units — far inside corridor widths — and the position path is what
FM-7's rejection protects. Regression recordings re-run: target-outside-gap
violations still 0 on all three.

### The periodic hitch: `read_laff`'s template rescaling

~1 street tick a second blew the 33 ms budget, and the per-stage maxima put it
on the once-a-second `LowLaffDetector`. `read_laff` is 0.6 ms on frames whose
digits match per-digit, but **7.9 ms whenever it falls back to whole-number
correlation** — that path rescaled and mean-centred up to 200 templates on
*every call*, ~380 `cv.resize`es a frame. The strip is a fraction of the laff
dial and so is effectively a constant size, so the rescaled templates are now
memoised on (number, shape): **7.89 → 1.43 ms, with 0 of 320 readings changed**
across four recordings. Tick p99 39.9 → 33.6–36.1 ms.

(This is the claim PERF_HANDOFF's earlier draft got wrong: it reported
`read_laff` at 0.61 ms after the crop fix, which is the per-digit path only.
The fallback was still costing 7.9.)

### A landmine found while benchmarking

**Creating a CUDA context before `dxcam.create()` breaks DXGI desktop
duplication** on this machine — `DuplicateOutput` fails with
`DXGI_ERROR_UNSUPPORTED` and no capture is possible. `navigate_mission` gets
the order right today (the capture is built long before `CogPipeline` loads
the ONNX session), but nothing enforces it, and any refactor that hoists model
loading above capture construction will break capture with an error that looks
like a driver problem. Same family as the torch-before-paddle rule in
CLAUDE.md.

Two more, both found in the verification runs:

10. **A progress re-read could fail the mission.** The post-battle task-page
    read opens the Shticker book over the F1 panel while the runner is still
    driving, so the reacquire timer ran on coordinates the bot itself had
    hidden: `no coordinate lock within 15s`. `Observation.panel_blocked`
    (additive) now holds the toon still and rebases `state_entered` /
    `_last_progress` / `_coords_lost_since` for the duration; handler states
    (BATTLE, RESET) are excluded because the reset opens the book on purpose.

11. **A standing failure killed the process one tick after the executor
    parked.** The live loop breaks on any tick where `directive.failure` is
    set and the executor is not handling it; `runner.park()` cleared the state
    but not `failure`, so the next tick broke the loop anyway. `park()` now
    clears it (verified: run 4 exited, run 5 with the fix stayed in IDLE).

Verified live 2026-07-26, standing on Loopy Lane:
`init: area=Toontown Central / Loopy Lane` →
`Executor loaded mission task-cog-Cogs: 2 legs` →
`Leg 1/2: loopylane -> waypoint beside mml-tunnel`, start snap 8.3 units.
Before the fix that was a 3-leg mission opening with `ttc -> loopylane`,
planning a ttc-frame route against Loopy Lane coordinates.

Open, needs work:

- **No unstick recovery.** Observed twice, at `(-321.3, 20.0)` and
  `(-372.2, -118.9)` on Loopy Lane: forward held, heading frozen, zero net
  movement for 15 s. The only response is a full return-to-playground reset.
  A bounded back-up-and-turn nudge before escalating would keep the run on the
  street; it needs a new state at the `mission_contracts` seam.
- **The book can land on the Options page and the reset cannot recover.**
  Seen live: after a killed run the book reopened on Options → Video, the
  "goto map page" click hit a tab that does not exist on that page, and every
  subsequent `open_book` just toggled it. The whole run then failed with
  `book reset failed: could not open book`. This is the sharper form of the
  already-known "a book left open derails INIT" gap: the book's page is
  sticky state the bot neither reads nor normalises.
- **Cog-hunt identity is still unverified** — any won battle during the hunt
  counts, whichever cog it was.

### The live lag, continued: GPU topology measured (2026-07-26, offline)

PERF_HANDOFF.md carries the full write-up; the short version. This is a
hybrid-graphics laptop: dxcam's duplication session, DWM composition and the
displayed game window all live on the **Intel iGPU** (primary = internal
panel), while the game renders on the RTX (cross-adapter copied for display)
next to YOLO. Measured with the new `probe_gpu_engines.ps1`: **an active
duplication session makes dwm.exe burn 70–80% of the iGPU 3D engine** (vs
≤18% without), at any `--capture-fps`, with or without a dashboard-sized
window repainting. That load predates `b0ab3d1` — it is not the regression
itself, but live runs sit near compositor saturation the harness never sees.
New since: `--f1-settle auto` (timestamp handshake, PERF_HANDOFF §2) is
implemented and unit-tested but NOT default; the `perf:` line prints
`worst NN ms` to expose hitches; `probe_game_fps.py` measures the game's real
present rate during a live run. Suite: 964 tests, `OK (skipped=2)`. The three
discriminating live experiments in PERF_HANDOFF §4 are still the next move.

### The live lag SOLVED: it was the Tk shell (2026-07-27)

The `--no-visualization` experiment (PERF_HANDOFF §4.2) settled a week of
contradictory measurement in one run. Live, on one build:

| configuration | street | playground |
|---|---|---|
| Tk dashboard | **20 fps** | 26 fps |
| `--no-visualization` | **30 fps** | — |
| pre-tkinter OpenCV dashboard (`0e985dc`) | **30 fps** | — |

The Tk shell cost ~17 ms/tick live — more than the 13 ms the offline harness
attributed to a painted frame, and the harness could never see it because it
replays PNGs with no compositor under load. The dashboard that preceded it
never had the problem, so the migration, not the tick, was the regression.

**Fix: `dashboard_cv.py` — `CvBotWindow`, now the default backend.** A drop-in
for `BotWindow` (identical constructor keywords and methods), so
`navigate_mission` swaps one class name and all ~30 `window.*` call sites are
untouched. The control panel — INIT, a clickable task list, Where/Target/
Progress, Laff/Gags/Area/State/Phase, the message line and START/STOP — is
drawn into a **column composited beside the render**, never over it: the
composite's left slice is a byte-identical copy of what `render()` returned,
and there is a test asserting exactly that. Clicks arrive through
`setMouseCallback` and are hit-tested against a pure `panel_layout()`, so the
callback needs no draw pass to know where the buttons are.

Details worth remembering:

- **Both shells share one interface**, and the Tk one is kept, tested and
  reachable via `--dashboard-backend tk` — flipping the default back is one
  line if a future measurement ever favours it.
- **The row *text* still comes from `dashboard_ui`'s pure formatters**
  (`state_line`, `area_line`, ...), one source of truth for both. That import
  is free: `dashboard_ui` imports tkinter lazily inside `BotWindow.__init__`.
- **Hershey fonts are ASCII-only.** The shared formatters use em-dashes and
  middle dots, and `cv.putText` draws a literal `???` per unmappable glyph —
  caught in the first preview render. `ascii_text` folds at the drawing edge,
  not in the formatters, because the dashes are correct on the Tk side.
- **`--view-pixels` is now Tk-only** and documented as ignored on cv: it
  capped *displayed* pixels because Tk's blit scaled with them on the control
  thread. `imshow` scales in the window manager, so there is nothing to cap.
- **`MIN_WINDOW_SIZE` dropped to (700, 460)** from Tk's (900, 760). Because
  `imshow` scales the composite to any window size, a cramped screen gap now
  yields a small-but-complete dashboard instead of Tk's "grow past the gap and
  cover the game" failure — which matters because dxcam captures the game's
  screen region.
- **DPI awareness is set before the window is created** on either backend
  (shared one-shot guard in `dashboard_ui._enable_dpi_awareness`); it is
  process-wide and only applies to windows made after it.

Suite: **1019 tests, `OK (skipped=2)`** (+54 in `test_dashboard_cv.py`, all
headless via `CvBotWindow(create_window=False)`).

Not yet verified live: that the cv backend actually restores 30 fps on a
street. The render itself (~7 ms with live args) is still on the loop thread
and has grown since `0e985dc` (battle panel, cog thumbnail, corridor shading).
If it lands short, `--dashboard-fps 15` is the knob — it gates the render, not
just the blit. PERF_HANDOFF §2's `--f1-settle` A/B is untouched by any of this
and remains the top suspect for steering wobble.

## M1 — Hardened navigation + cog avoidance, stress-tested  ← CURRENT

The navigator must survive real streets before anything above it matters.

User's part (in progress): finalized graphs for each street, plus deliberately
"dangerous" graphs routed through cog-heavy areas to stress-test avoidance.
Build them with Graph Studio (`graph_studio.py`, see GRAPH_STUDIO.md).

- [x] Integrate nametag YOLO into the navigation loop (it is currently only in
      `demo_nametag_yolo.py`). Screen-space avoidance: tag height ≈ proximity,
      tag x ≈ bearing; bias steering away, stop-to-turn for large center tags.
      (`debug_frames/` recordings are for testing detectors individually, not
      for full-loop replay.)
      Landed as `cog_tracker.py` (ONNX detector, edge-indicator filter) +
      `cog_avoidance.py` (pure threat/bias logic with smoothing + hysteresis).
      Navigator flags: `--no-cog-avoidance` (detect + visualize only),
      `--no-cog-detection` (fully off), `--cog-every N` (inference every Nth
      loop). Avoidance constants live on `CogAvoider` for stress-run retuning.
      **Reworked 2026-07-24** into a VFH gap planner (`gap_planner.py`): cog
      threats + corridor walls + shop doors paint blocked bearing-wedges;
      steering picks the free gap nearest the route pull (commit hysteresis,
      sweep-through penalty, dead-ahead veto wedge for the forward key).
      `cog_avoidance.py` keeps threat assessment + ghost/blind-spot memory
      and delegates steering; FM-4/FM-8 protections are now structural.
      Constants live on `GapPlanner` + `CogAvoider`.
      **Tuned + live-validated 2026-07-24 (second round):** ghost/blind-spot
      memory now opt-in (`--ghost-danger`), far-cog cutoff calibrated from a
      user decision-boundary screenshot (`far_height_fraction` 0.045 — cogs
      smaller than ~27 px at 600 produce zero steering), and a PathFollower
      cruise progress gate ("if this facing still progresses the corridor,
      don't turn") that cut clear-street turn ticks 59%→23% in replay.
      First live runs where avoidance genuinely works: roughly 60–70%
      end-to-end street completion (eyeballed, not yet measured).
- [x] Unified bot-state dashboard: one window with state, graph + route,
      position/heading, cog detections, key states, per-channel health.
      Landed 2026-07-24 (DASHBOARD.md): status panel (FSM state, controls,
      laff, current task + resolved target, homing/door target, last
      anomaly), Start/Stop button + SPACE hotkey, battle panel replacing
      the frozen cog panel in battles, and the `--idle --inject-task`
      two-stage confirm workflow.
- [x] Graph schema v2: node `type` (tunnel/door/waypoint), `building` name,
      `avoid` flag — so the finalized graphs land in their final format.
      See GRAPH_SCHEMA.md for the format and editor controls.
- [x] Door navigation in the corridor model: an edgeless door target is
      attached virtually (`GraphPlanner._attach_target_door`) to its
      containing/nearest corridor for that route only (base graph never
      mutated); the DoorGuard whitelists the target door (`target_door`) and
      it is excluded from the gap planner's door wedges; `navigate_street
      --target-door <id>` drives it and walks the toon in. Non-target doors
      stay unavailable as transit nodes and are still hard-avoided.
- [x] Stress-test on the dangerous graphs; catalogue failure modes.
      Catalogue landed as FAILURE_MODES.md (FM-1..FM-8); the VFH rework
      made FM-4/FM-7/FM-8 protections structural, and the three fatal
      recordings replay clean under the gap planner.
- [x] Recovery: anomaly detection (BATTLE_ENTERED, COORDS_LOST,
      UNKNOWN_LOCATION), recovery escalation ending in Shticker book →
      Return to Playground.
      Landed 2026-07-24 (INTEGRATION.md): BATTLE_ENTERED (battle_handler —
      fight via ThrowSquirtPolicy, 2+ cogs run away; clicks gated behind
      `--battle-live`), WRONG_INTERIOR (door_recovery — 180° turn, walk
      out, reacquire), STALLED / COORDS_LOST / LOW_LAFF<10 (watchdogs +
      laff_reader), all escalating to book_reset (Shticker book → map →
      Back to Playground, which doubles as a "You are in:" location
      sensor) and parking in IDLE with controls off. Offline-tested only —
      **live validation is the next step** (order in CLAUDE.md).
- [ ] Iterate avoidance until it is smooth on the stress runs.
      In progress: ~60–70% street completion as of 2026-07-24; measure
      properly (per-run success logging) before tuning further.

Exit criteria: dangerous-graph runs complete or recover on their own; the
failure-mode catalogue is empty or has mitigations; avoidance looks smooth.

## M2 — Orchestrator state machine

Partially landed ahead of schedule: `navigate_mission.py` + `street_runtime.py`
(2026-07-21) provide the multi-leg MissionRunner FSM — ACQUIRING / DRIVING /
ENTERING_TUNNEL / TRANSITION with black-screen transition detection,
post-transition reacquire grace, and honest timeout fail-stops.

- [x] FSM core: NAVIGATE, TRANSITION (black screen), arrival handling,
      drive-through tunnel entry, leg cycling (MissionRunner).
- [x] Anomaly states from M1 recovery (BATTLE_ENTERED, COORDS_LOST,
      UNKNOWN_LOCATION) folded into the FSM.
      Landed 2026-07-24 via `mission_contracts.py`: IDLE / BATTLE /
      RECOVER_DOOR / RESET states, AnomalyDetector + StateHandler
      protocols, and the marked registration seam in navigate_mission
      `main()`. See INTEGRATION.md (contracts, tick order, ownership map).
- [x] Tick-based recovery handlers (2026-07-24). BATTLE and RESET no longer
      block the loop for a whole fight/reset: `BattleHandler` advances a
      `combat_controller.BattleMachine` and `BookResetHandler` a
      `book_reset.BookResetMachine`, one capture-analyze-act cycle per tick,
      returning BUSY until done. Deletes the `_ui_pump_sleep` dashboard pump
      (FM-12's root cause) and folds in four live fixes: explicit MAP page-tab
      click on reset, a cosine left/right coord-loss wiggle, resume-path
      coordinate logging, and the throw→squirt commit/click-retry fix (FM-13).
      Handler execution model is canonical in INTEGRATION.md. Offline-tested.
- [x] Ground-truth `CurrentArea` (2026-07-24). "Where the toon IS" is now an
      explicit `MissionRunner` owner, decoupled from the active leg: updated by
      the book reset's "You are in:" reading (highest priority, regardless of
      mission legs), tunnel transitions, and mission start. The dashboard's
      graph follows it (fixing "the graph didn't update to the playground on
      return"), and planning reconciles the active leg against it at ACQUIRING
      (leg-move when the mission covers the toon's area, else park in IDLE —
      the general mechanism FM-10's playground leg-search became). Additive
      `HandlerResult.reset_area`, `BotStatus.area_*`, and a `current_area`
      telemetry field. See INTEGRATION.md §8; `test_current_area.py`.
- [ ] Resume-after-reset: today every completed RESET still parks in IDLE with
      controls off. `CurrentArea` now makes the resume straightforward — the
      book reading has already established the playground graph as ground truth,
      so a resume path only needs to (a) re-resolve the task to its next
      destination, (b) build a mission leg from the **known** playground graph
      to the street tunnel, and (c) call `start()` (which preserves the
      reset-established area). The hard part — knowing which graph/frame the
      toon is in after the teleport — is solved; what remains is the leg-builder
      and the START-instead-of-park policy decision (INTEGRATION.md §7).
- [ ] Retire legacy `main.py` loop.

## M3 — Task acquisition

Task icons are fixed, so this needs no user intervention — capture the task
panel ourselves and pick a solid OCR approach for the text.

Scaffolding note (2026-07-21): TTR was down, so UI reference screenshots came
from Toontown Realms first. **Update 2026-07-24: user confirms Realms graphics
are identical to TTR** — the client-mismatch caveat is retired. Remaining
verification is about coverage only: UI states the reference set never showed.

- [x] End-key / Shticker task page OCR → structured task.
      Landed as `task_reader.py` + `task_vocab.py` (see TASK_READER.md):
      panel mode reads all 4 slots off a full End-key frame into `Task`
      objects (kind, cog, count, level, progress, Location, confidence).
      47 tests; every closed-vocab field correct on the whole reference
      set (PaddleOCR + vocabulary snapping).
- [x] Live glue. **Superseded 2026-07-26 — the End key does nothing in TTR.**
      Pressing End was verified live to produce no panel at all; that overlay
      is a Realms feature. Tasks live on the Shticker book's **ToonTasks page**
      (5th tab). `detect_slot_markers` cannot find them either: it hunts a red
      circled digit that is the item-QUANTITY badge (present on RECOVER tasks,
      absent on VISIT), so it returned 0 even on the right page.
      Landed instead: `task_reader.detect_task_cards()` (locates the parchment
      poster — task-kind independent) + `read_task_page()`, driven by
      `live_task_reader.read_tasks_via_book()`. The *parser* was never at
      fault: feeding `parse_card` the card's true bbox reads
      `VISIT / Honey Haha / The Laughin' Place / Silly Street / Toontown
      Central` correctly. `LiveTaskProvider` (End-key) is kept but dead.
      JSON injection unchanged: `scripted_tasks.py` + `--inject-task`.
- [ ] **Multi-task carrying.** Only SINGLE-task capability is implemented.
      `read_task_page` numbers cards in reading order, but the game's own slot
      grid on the book page has never been captured — every reference has one
      card, so the column/row pitch is unknown and slot numbering above one
      card is positional, not authoritative. Free capacity is inferred from the
      card COUNT against `bot_init.MAX_TASK_SLOTS` (4), because an empty slot
      draws no poster at all. To finish: capture the ToonTasks page carrying
      2–4 tasks, derive the grid, and map card position → real slot index.
- [x] Task → destination resolution (NPC building lookup / cog street choice).
      Landed as `task_resolver.py` (`ResolvedDestination`: DOOR / COG /
      TUNNEL / NONE) + `street_cog_spawns.json` (sourced TTC suit splits —
      Loopy Lane 70% Lawbot, Punchline Place 40/40 Sellbot/Cashbot).
      Streets not yet in graphs.json (Silly Street, Punchline Place)
      resolve as unresolvable-with-reason until graphed.
- [ ] "No task" → nearest Toon HQ behavior (task pickup itself needs M4
      indoor NPC interaction).

## M4 — Indoor navigation + NPC interaction

Once through a door, the toon must reach the NPC and click through dialogue.
Gates BOTH task turn-in (visit-NPC tasks) and task pickup at Toon HQ, so it
sits between task acquisition and combat. Note that the F1 coordinate panel works inside.

- [ ] Interior navigation: interiors are small standardized rooms — per-type
      micro-graph or fixed walk-to-NPC script; NPC nametags as a beacon if
      needed.
- [ ] Dialogue detection + click-through (speech panel region, next/exit
      buttons, task-choice selection at HQ).
- [ ] Exit the building reliably (door back onto the street/playground).

## M5 — Combat module, TTC level

Battle UI is a fixed layout — split the screen into regions so each button and
gag is directly clickable. No user intervention expected beyond reference
screenshots. Same coverage caveat as M3 (Realms graphics are identical to
TTR per user 2026-07-24; the risk is states the references never showed —
non-green health lights, target-selection UI, reward screen).

- [x] Battle UI detection (entry/exit, gag menu state) — combat_vision.py,
      BattleState from red-panel anchoring + Impress BT template reading.
- [x] Screen-region map for buttons/gags: combat_actions.py (fraction-based
      clicks) + the CombatPolicy plug-in contract in combat_policy.py.
- [x] Simple TTC-level strategy on top of the API (SimpleTTCPolicy) +
      combat_controller.py turn loop. See COMBAT.md TODOs — top gap: the
      target-selection UI has no reference capture; click_cog_target is an
      unverified stub until one exists.
- [ ] Laff/gag restock triggers.
      Partially landed 2026-07-24: overworld laff reader (`laff_reader.py`,
      golden-exact on all reference frames) + laff<10 → return to
      playground + controls off (`--laff-floor`). Gag restock (Gag Shop is
      indoors) and "chill until laff restores" remain.
      Also landed: `ThrowSquirtPolicy` (level-matched throw→squirt for one
      cog, RUN out of 2+) and the full run-away + cog-info-panel flows —
      the whole battle stack recalibrated on accurate TTR captures
      (2026-07-24; Realms battle layout turned out to differ).
- [ ] Live-capture coverage pass on the COMBAT.md TODO list (geometry is
      trusted; missing are states absent from the reference set:
      target-selection UI, non-green health lights, reward screen).

## M6 — Cog nametag classification improvement (may need user help)

The YOLO detector is reliable; classification of which cog is not. Needed for
find-and-defeat tasks.

- [x] Evaluate current template classifier's real accuracy on recordings.
      Done 2026-07-24 (`evaluate_nametag_classifier.py`, findings in
      NAMETAG_YOLO.md): NAME is trustworthy — 99.2% on labeled crops with
      zero misclassifications; in-the-wild failures are abstentions (69%
      of real detections). LEVEL digits sit at the template-matching noise
      floor (~9× weaker margin than names) — exactly where the user
      suspected. Review sheets for hand-labeling in local `eval_out/`.
- [x] Make classification VISIBLE so its real-world failure rate can be
      watched instead of inferred. Done 2026-07-27: `cog_identity_log.py` +
      the dashboard's COG LOG column (DASHBOARD.md "The cog log"). Every
      detection is now classified on a bounded budget — names go on the
      thumbnail boxes and the last 5 cogs into the right-hand panel with
      score/margin/read count, abstentions included and levels flagged `?`.
      Identities also land in `telemetry.jsonl` (additive `name`/`level` on
      the threat rows), so a recorded run can be scored offline against what
      the user saw. **This is the input to the improvement work below**: the
      abstention rate on a live street is now observable per cog.
- [ ] Improve (better templates, a trained classifier head, or both);
      ask the user for targeted captures if needed.

## M7 — Full loop

- [ ] Wire everything into the autonomous loop.
- [ ] Long-run stability: multi-task sessions with recovery.
