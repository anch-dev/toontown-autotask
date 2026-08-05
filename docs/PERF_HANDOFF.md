# Perf / lag handoff — RESOLVED 2026-07-27 (the dashboard shell)

**User's verdict after the fixes below (2026-07-26): "a mild improvement during
live runs but still worse than before the latest commit."**

That sentence is the ground truth for this document. Everything else here is
measurement, and where measurement disagrees with it, the measurement is wrong
or incomplete — not the user.

## 0. The answer (added 2026-07-27) — read this before §1

Step 2 of "next steps" (`--no-visualization`) was run and settled it. Measured
live by the user on one build:

| configuration | street | playground |
|---|---|---|
| Tk dashboard | **20 fps** | 26 fps |
| `--no-visualization` | **30 fps** | — |
| pre-tkinter OpenCV dashboard (`0e985dc`) | **30 fps** | — |

So the Tk shell cost ~17 ms/tick live — *more* than the 13 ms the offline
harness attributed to a painted frame, and the harness never saw the
difference because it replays PNGs with no compositor under load (§1.1/§1.5).
Removing the entire Tk surface recovered the whole gap, and the OpenCV
dashboard that preceded it had never had the problem.

**Fix: `ttbot/dashboard/dashboard_cv.py` (`CvBotWindow`), now the default `--dashboard-backend cv`.**
The control panel is drawn into a column composited beside the render and shown
with `cv.imshow`; clicks come from `setMouseCallback`. `imshow` hands a
fixed-size image to the window manager, which does any scaling itself, so
window size costs the control thread nothing. The Tk shell is kept and still
tested behind `--dashboard-backend tk` so the two can be A/B'd on one build.
See DASHBOARD.md, "Two shells, one interface".

**What is still open**, and worth doing on the next live run:

- **Confirm the fps on a street leg.** The render (~7 ms with live args) is
  still on the loop thread and has grown since `0e985dc` (battle panel, cog
  thumbnail, corridor shading). If it lands under 30, `--dashboard-fps 15` is
  the knob — it gates the *render*, not just the blit.
- **§2's `--f1-settle` A/B is unaffected by any of this.** It is about how
  *stale* the steering inputs are, not about frame rate, and fps cannot show
  it. Still the top suspect for wobble.
- **§1.1 (GPU contention) is untested.** `--cog-every 2` was never run. It
  matters for the *game's* smoothness rather than the bot's tick rate.

Everything below is the investigation as it stood on 2026-07-26. It is kept
because the measurements and the traps in §5 are still correct and still worth
reading — but §1's "central contradiction" is now explained.

## 1. The central contradiction — read this first

Offline, the current working tree is **faster than the pre-tkinter baseline**:

| | street DRIVING tick | loop fps |
|---|---|---|
| `0e985dc` (before the tkinter migration) | 36.2 ms | 28 |
| `b0ab3d1` (the commit that regressed it) | 48.5 ms | 21 |
| working tree now, repainting every tick | 28–30 ms | 30 (at the cap) |

The harness that produces those numbers is trustworthy in its own terms: it
predicted 28 fps for `0e985dc` and the pre-tkinter recordings really ran
29–31, and it predicted 21 for `b0ab3d1` against a live reading of 22.5.

And yet live it is still worse than `0e985dc`. **So the live symptom is
something the harness does not model.** Finding out what that is, is the whole
job. Do not start by re-optimising the tick — that path is measured out.

### What the harness does NOT model

Listed roughly in order of how likely each seems to matter:

1. **The game process.** Everything offline replays PNGs. Toontown's own frame
   rate, and any GPU contention between it and YOLO/Tk, is entirely absent.
   ~~GPU was never measured~~ — **measured 2026-07-26, see "GPU topology"
   below.** Headline: desktop duplication being active makes DWM eat 70–80%
   of the *Intel iGPU* (the adapter that composites the game's screen), in
   every configuration tried. That load is version-constant (0e985dc streamed
   too), so it is not itself the regression — but it means live runs sit near
   compositor saturation with almost no headroom, which offline never does.
2. **The F1 → panel-update → capture handshake.** See §2; this is the top
   single suspect and it is cheap to test.
3. **Live frames.** The recordings predate the current graphics settings and
   contain no live TTR battle UI. `BattleEnteredDetector`'s `find_panel` HSV
   prefilter is cheap on every recorded street frame, but a panel-positive
   frame costs 30–150 ms in `read_cogs`. If it false-positives on live street
   scenery it would hitch hard and invisibly.
4. **Synthetic input.** `pg.press`/`keyDown`/`keyUp` land in a real game's
   input polling. Timing was measured (~0.9 ms); *effect* was not.
5. **Window composition and occlusion.** The dashboard is a 1604×1472 Tk window
   next to the game; DWM composites both, and dxcam duplicates that desktop.

Ruled out by inspection, so don't spend time there: `capture.focus()` runs only
on START, not per tick; `keep_window_on_top` is not in the mission loop at all;
`sync_dashboard_graph`, the executor hooks and the pollers all early-return.

### GPU topology — measured 2026-07-26 (offline, game open but idle)

This is a hybrid-graphics laptop, and the split matters:

- **Device[0] = Intel UHD iGPU**, owns the **primary output** (internal
  2560×1600 @165 panel). `dxcam.create()` binds here: the duplication
  session, the region copy and the staging-map readback all run on the iGPU.
  DWM composition for the panel the game is displayed on also runs here.
- **Device[1] = RTX 5070 Laptop**, drives the external 2560×1440 monitor.
  TTREngine64 renders on it (visible as 3d + copy engine load — the copy is
  the cross-adapter transfer of game frames to the iGPU for display). YOLO's
  CUDA also lives here. Laptop power budget is shared (Dynamic Boost), so
  CPU-side load can indirectly tax the GPUs too.

Measured with `tools/probe_gpu_engines.ps1` (game open, idle, unfocused):

| state | iGPU 3D (DWM) | NVIDIA 3D (game) |
|---|---|---|
| game only, no duplication | 18% | 14% |
| + duplication session (any target_fps) | **71–82%** | 7% |
| + duplication + 830×1400 Tk-style window repainting @30 fps | 70% | ~3%* |

Three usable conclusions:

- **An active duplication session makes DWM itself burn ~3/4 of the iGPU.**
  It is the compositor's duplication path, not our process (per-process
  breakdown: dwm.exe 73%, python 2.4%). Every present the game makes goes
  through that loaded compositor.
- **`--capture-fps` 30 vs 120 makes no measurable iGPU difference** (work is
  bounded by the desktop's real update rate). 120 costs ~+8% of one CPU core
  in the capture thread and halves frame age — keep it; it is not the culprit.
- **The dashboard's dirty area added nothing measurable under duplication**,
  which weakens hypothesis 5 (window composition) as the regression's
  mechanism. *The NVIDIA numbers in the table are contaminated by TTR's
  unfocused throttling (it stops presenting when unfocused) — do not read the
  game column as a duplication effect without a focused, live re-measure.

The still-open question this leaves: duplication load is the same before and
after `b0ab3d1`, so the regression delta is NOT explained by any of it. It
does, however, explain why a modest live-side addition can produce outsized
jank that no offline replay reproduces.

## 2. Top suspect: `--f1-settle 0` may be reading a stale panel

`--f1-settle` was changed from `0.01` to `0` in this working tree, justified as
"dxcam streams continuously, so the capture already returns the newest frame
without waiting on the F1 press."

**That justification does not survive measurement.** `get_screenshot()` while
streaming calls `grab()`, which returns the newest *buffered* frame — and that
frame is 10–21 ms old (§3). It was therefore captured **before** the F1 press
returned. If the coordinate panel's numbers only refresh when F1 is pressed —
which the per-tick press and the name "`--f1-refresh`" both imply — then with
`f1_settle=0` every tick OCRs the *previous* press's numbers. That is a whole
extra tick (~33 ms) of staleness on position *and* heading, and it is invisible
to the one thing that was checked live (coord-lock stayed 100%, because the
digits are perfectly readable — just old).

Raising `--capture-fps` does **not** fix this. At 120 Hz the newest buffered
frame is ≤8 ms old, which is still pre-press. The ordering is the bug, not the
sampling rate.

**Decisive test (one live run):** compare `--f1-settle 0` against
`--f1-settle 0.02` **and `--f1-settle auto`** on the same street leg and watch
the wobble. If either non-zero variant steers noticeably better, this is it.

**The proper fix is now implemented (2026-07-26): `--f1-settle auto`.**
`DXCamCapture.wait_for_frame_after(stamp)` polls `latest_frame_time` (same QPC
clock as `perf_counter`) until the stream holds a frame presented after the F1
press, bounded at 33 ms; `Perception` uses it whenever `f1_settle == "auto"`
and the capture supports the handshake (unit-tested in tests/test_dxcam_capture.py
and tests/test_perception_settle.py). It is NOT the default — flip the default only
after a live run shows it steering better than 0.

Self-tuning, bounded, and at `--capture-fps 120` the expected wait is ~8 ms.
Budget it: the tick has ~3 ms of headroom at a 30 fps cap, so paying 8 ms means
either dropping `--dashboard-fps` to 20 or accepting ~27 fps. **Correct
steering beats repaint smoothness** — make that trade deliberately.

One honest caveat: "a frame after the press" is not "a frame after the game
*processed* the press". If the panel's digits only change on the game frame
after the keypress is polled, even `auto` can read one game-frame-old digits.
The live A/B against `0.02` is what settles whether that residual matters.

## 3. What is already fixed — do not redo this

All measured, all covered by tests, suite at **964 tests, `OK (skipped=2)`**
(953 + the 2026-07-26 handshake tests).

**The tkinter frame-rate regression** (`b0ab3d1`, 36 → 48 ms tick). 70% of it
was `Label.configure(image=)` with a fresh `ImageTk.PhotoImage` every frame:
`configure` alone is 4.4 ms because it allocates a Tk image, drops the old one,
and re-propagates the label's geometry.
- `_blit` now pastes into one persistent `PhotoImage` (rebuilt only on a size
  change; `paste` cannot reshape). −8.5 ms/painted frame, identical pixels,
  verified by screen-grabbing the view pane.
- `GraphVisualizer._shaded_base` caches the corridor shading — a full-frame
  `addWeighted` plus ~60 `fillPoly`s, identical every tick inside one segment.
  −2.6 ms/render, pixel-identical to a fresh draw.
- The cog thumbnail uses `INTER_LINEAR` (1.00 → 0.34 ms, mean abs pixel diff
  0.36 on an 800×600 → 688×516 downscale).
- A painted frame went 22 → 13 ms, so `--dashboard-fps` went back to 30.

**Capture staleness.** `start_stream` was started at `args.fps` — two
free-running 30 Hz clocks. Frame age was 21.4 ms median / 35.7 p90; at
`--capture-fps 120` (now decoupled and default) it is 10.5 / 15.4, for 4% of
one core and no change in tick time. The `perf:` line now prints **`frame
age`**.

**Steering dead time.** `CoordinateSmoother` reported the circular *mean* of 5
headings — a centred estimator, so the heading the follower steered on was
**65–104 ms stale** across all ten recordings. Now lag-compensated with a turn
rate taken from the *smoothed output*, median-reduced, clamped to ±25°:
104→35, 93→47, 65→32 ms, with misread leakage and p99.9 step unchanged.
Position is deliberately not compensated (same lag, but <1.5 units at walking
speed, and that path is what FM-7's rejection protects). Regression recordings
re-run: target-outside-gap violations still 0 on all three.

**`read_laff`'s fallback.** 0.6 ms on the per-digit path but 7.9 ms whenever it
fell back to whole-number correlation, which rescaled and mean-centred up to
200 templates *per call*. Memoised on (number, shape): 7.89 → 1.43 ms, 0 of 320
readings changed. Tick p99 39.9 → 33.6–36.1 ms.

### Also ruled out by measurement

- **Dashboard CPU is not starving the game**: 26% of one core at 30 fps repaint
  vs 25.6% at 15 — 1.3% of the machine either way. (GPU still unmeasured.)
- **Capture aliasing** recovers only ~1 fresh frame/s; the duplicate rate at
  `target_fps=30` was 8.4% and at 120 it was 7.3%. Frame *age* was the real
  effect, not duplication.
- **`--view-pixels` is a weak lever on this layout.** Beside an 800×600 game
  the view pane is 1274 px, so the render already lands at 0.63 Mpx — under the
  640k cap. It is insurance against a maximised dashboard, nothing more.
- **Threading the render was not needed.** The paste path made a painted frame
  cheap enough that the question does not arise. The module docstring's
  "threading model: **there is none**" still holds.
- **`is_black_screen` was never a regression** — byte-identical in `0e985dc`
  and `b0ab3d1`. Striding it is headroom, not a repair.

## 4. Next steps, in order

Each of the first three is **one live run** and discriminates between
hypotheses that offline work cannot separate. Do them before writing any code.

1. **`--f1-settle 0` vs `0.02` vs `auto`** on the same street leg. Tests §2;
   `auto` is implemented and ready. If a non-zero variant is visibly better,
   make `auto` the default and re-budget the tick.
2. ~~**`--no-visualization`** on a street leg.~~ **DONE 2026-07-27 — this was
   the answer; see §0.** 30 fps with the dashboard off against 20 with Tk on a
   street. The dashboard was the regression, and the fix is the cv backend.
3. **`--cog-every 2`** on a street leg. Halves YOLO's GPU duty cycle. If the
   game smooths out, §1.1 (GPU contention on the NVIDIA card, which also
   renders the game) is confirmed and the fix is budgeting GPU work, not CPU.
4. **Read the new `perf:` line** on every one of the above: `frame age` should
   be ~10 ms and `coord-lock` ~100%. A frame age much above that means the
   capture thread is not keeping up and `--capture-fps` needs revisiting. The
   line now also prints **`worst NN ms`** — a healthy run shows worst ≈ p99 ≈
   40 ms; a `worst` in the hundreds with a good average means hitching
   (§1.3's battle-gate false positive is the prime suspect; it would appear
   as periodic spikes at the gate's check interval).
5. **`tools/probe_game_fps.py` (now in the repo) during a live session**: run it in
   a second terminal with the bot driving, then with the bot stopped (toon
   standing on the same street). That directly measures what the bot costs
   the game's present rate — the one number nothing else provides. Pair it
   with `tools/probe_gpu_engines.ps1 -PerProcess` to see who is eating which GPU
   while it happens.
6. **Ask/observe what the game window size was** during the laggy sessions.
   The capture region is the game's client area; recordings and all offline
   budgets assume ~800×600. A larger game window scales duplication copy, BGR
   conversion, black-screen check, `find_panel` and the YOLO letterbox — live
   cost the harness never saw. (The game window measured 1714×1026 on
   2026-07-26 outside a bot session.)

## 5. Benchmarking traps — every one of these bit someone

- **Never time a UI call in a tight loop.** `cv.waitKey(1)` measures 15.5 ms
  with nothing between calls and 1.8 ms in the real loop, where ~28 ms of work
  keeps its event queue non-empty. DASHBOARD.md claimed Tk was *cheaper* than
  OpenCV on the strength of the tight-loop number; that claim justified the
  migration and was wrong. The same error in reverse understated the Tk blit,
  which is 9.6 ms in isolation and 15.6 ms interleaved with `pump()`.
- **Call `render` with the live argument set.** It costs 0.9 ms bare and 7.2 ms
  with the arguments the mission loop passes — the cog thumbnail (3.2 ms) and
  corridor shading (2.6 ms) only run when their arguments are present. An
  earlier draft's "the render is 3.7 ms and always was" came from a
  partially-populated call.
- **The obvious zero-lag filter made robustness worse.** Fitting a line to the
  raw sample window leaked 5–9× more misreads than the plain median, because
  least squares is outlier-dominated. Lag compensation must be driven off the
  *smoothed* series.
- **`read_laff` has two paths** (0.6 ms per-digit, 7.9 ms correlation
  fallback). An earlier draft measured only the first and declared it fixed.
- **Don't judge the baseline by its worst runs.** An earlier draft concluded
  the loop "did not halve" by comparing against the two slowest pre-tkinter
  recordings. Across all of them the pre-tkinter loop ran 29.3 / 21.4 / 31.5 /
  29.3 / 29.5 fps — normally pinned at its cap, so `b0ab3d1`'s 21–22 was a real
  ~22% loss.
- **This machine is noisy.** "Ticks over 33 ms" swung between 5 and 27 out of
  400 across identical back-to-back runs. Use p50/p90/p99, repeat runs, and
  distrust any single number.
- **Loop rate is not latency.** A solid 30 fps loop reading 21 ms old pixels
  and steering on a 100 ms old heading behaves like a slow one. This is the
  mistake that cost the most time here.

## 6. Rebuilding the measurement rig

Two pieces now live in the repo so they cannot be lost again:
`tools/probe_game_fps.py` (game present rate via duplication timestamps, §4.5) and
`tools/probe_gpu_engines.ps1` (per-adapter / per-process GPU engine sampling — the
tool behind the "GPU topology" table). The rest of the harnesses lived in the
session scratchpad and are gone. They are ~50 lines each; these are the pieces
worth recreating:

- **Whole-tick A/B/C.** Replay a recording's DRIVING frames through the real
  components (real ONNX YOLO, real `CoordinateReader`, a real `BotWindow` built
  with `avoid_rect=(0,0,816,639)` so the pane matches the live layout), timing
  each stage separately. Emulate `0e985dc` by swapping the paint for
  `cv.imshow` + `waitKey(1)`, the unstrided `black_screen_fraction`, a 10 ms
  settle sleep, and no wave-2 detectors. Report p50/p90/p99/max, not means.
- **Smoother lag.** Replay each recording's `fix.raw` through
  `CoordinateSmoother` and find the frame shift that minimises MSE between its
  output and the raw series. That is what exposed the 65–104 ms heading lag.
- **Estimator bake-off.** Same replay, but scoring candidate estimators on lag
  *and* on misreads leaked (count ticks whose implied speed exceeds 150 u/s,
  excluding ticks around a coordinate loss). Include `20260722-042637` — that
  is FM-7, the real misread recording.
- **Frame age / capture cost.** Animate a window in a **separate process** (the
  producer must be independent), stream dxcam over it at various `target_fps`,
  and compare `camera.latest_frame_time` against `perf_counter`.
- **Watch the import order.** Creating a CUDA context before `dxcam.create()`
  makes `DuplicateOutput` fail with `DXGI_ERROR_UNSUPPORTED` on this machine —
  it looks exactly like a driver fault. `navigate_mission` gets the order right
  (capture is built long before `CogPipeline`), but nothing enforces it. Same
  family as the torch-before-paddle rule in CLAUDE.md.

## 7. Constraints that still apply

- **Tests:** no pytest. `.\venv\Scripts\python.exe -m unittest discover -s tests -t . -p "test_*.py"`
  (964 tests, `OK (skipped=2)`).
- **Telemetry changes must be additive** so old recordings keep replaying.
- **`pump()` every tick is load-bearing** — it keeps Start/Stop responsive.
- **The dashboard must not cover the game window**: dxcam's capture region *is*
  the game window.
- **Don't retune steering constants** (`GapPlanner` / `CogAvoider` /
  `PathFollower` kwargs, `far_height_fraction`). Note the smoother's heading
  lead is *perception*, not a steering constant — but it changes steering
  behaviour, so re-run the FM-2/FM-4/FM-7 recordings after touching it
  (`tools/replay_recording.py <dir> --rerun`; target-outside-gap violations must
  stay 0).
- `--no-visualization` must keep working; every dashboard call site is guarded.
- A pyautogui fail-safe kills the run if the mouse reaches a screen corner —
  set `FAILSAFE = False` for measurement runs only.
