# DASHBOARD.md — the live mission dashboard

The window `navigate_mission.py` opens is the bot's cockpit: it shows what the
FSM is doing, surveys the toon, and lets you pick a task and start it.

## Two shells, one interface

`--dashboard-backend` picks the shell. Both present the **same interface** —
same constructor keywords, same methods — so `navigate_mission` swaps one class
name and every `window.*` call site is identical:

| backend | module | class | how it displays |
|---|---|---|---|
| **`cv`** (default) | `dashboard_cv.py` | `CvBotWindow` | control panel drawn into a column composited beside the render, shown with `cv.imshow`; clicks via `setMouseCallback` |
| `tk` | `dashboard_ui.py` | `BotWindow` | render blitted into a Tk `Label` via `PIL.ImageTk`, native widgets in a side panel |

**The default is `cv` because Tk was measurably slower live.** Measured by the
user 2026-07-27 on the same build: **26 fps** in a playground and **20 fps** on
a street with the Tk shell, against **30 fps** on a street with
`--no-visualization` — and 30 was also what the pre-tkinter OpenCV dashboard
delivered. `imshow` hands a fixed-size image to the window manager, which does
any scaling itself; Tk's `paste` + redraw is paid on the control thread, and
live it cost more than the offline harness ever predicted (PERF_HANDOFF.md §1
— DWM is near saturation while a duplication session is active, which offline
replay does not model).

The Tk migration was justified by a benchmark that was wrong, and the claim
cost a fifth of the street frame rate for several commits. The reasoning was
that `cv.waitKey(1)` costs 15.3 ms/tick on Windows' default 15.6 ms timer
granularity while `BotWindow.pump()` costs 0.03 ms. `waitKey(1)` really does
block a full timer tick — but only when called with nothing to do, which is what
a tight measurement loop does. In the mission loop there is ~28 ms of perception
and planning between paints, so its queue is never empty and it returns
immediately: measured in the real pipeline, `cv.imshow(1840x720)` + `waitKey(1)`
is **1.8 ms**, and the pre-tkinter recordings confirm it (they ran 29–31 fps,
which a 15 ms `waitKey` could not have allowed). **Do not re-benchmark a UI call
in a tight loop** — that is the trap this paragraph fell into.

The two things the Tk shell got right are both kept in the cv backend:

1. **Nothing is drawn over the graph.** `render()` is still called with
   `bot_status=None`; the control panel is its own composited column, not an
   overlay. (This is enforced by a test: the composite's left half must be
   byte-identical to the frame `render()` returned.)
2. **A real task picker.** An OpenCV window cannot host a `ttk.Combobox`, so
   the dropdown became a **clickable list** — every task visible at once,
   one click to select instead of two. For the 1–4 tasks a toon can hold that
   is a better control, not a compromise.

`dashboard_ui.py` is kept, tested and reachable via `--dashboard-backend tk` so
the two can be compared on one build. If a future measurement ever favours it
again, flipping the default is a one-line change.

## Layout

```
┌─ Toontown Autotask ───────────────────────────────────────────────┐
│ ┌───────────────────────────────────────┐ ┌────────────────────┐  │
│ │  graph  │ coordinates │ cogs │ COG LOG│ │ [     INIT      ]  │  │
│ │  (render() — never overlaid)          │ │ TASK               │  │
│ │                                       │ │ ▍VISIT: Laughin'…  │  │
│ │                                       │ │   DEFEAT: 3 Blood… │  │
│ │                                       │ │  Where / Target /  │  │
│ │                                       │ │  Progress          │  │
│ │                                       │ │ ─────────────────  │  │
│ │                                       │ │  Laff / Gags /     │  │
│ │                                       │ │  Area / State /    │  │
│ │                                       │ │  Phase             │  │
│ │                                       │ │  message           │  │
│ │                                       │ │ [     START     ]  │  │
│ └───────────────────────────────────────┘ └────────────────────┘  │
│ \________ GraphVisualizer.render() ____/ \___ dashboard_cv ____/   │
└───────────────────────────────────────────────────────────────────┘
```

- **View pane** (left) — four render columns: the graph the toon is currently IN
  (see "Graph follows CurrentArea"), the coordinate-detector panel, the
  cog-detector panel, and the cog log (see "The cog log" below). During a fight
  the cog column is swapped for the battle perception panel; the cog log stays.
- **Control panel** (right, `PANEL_WIDTH` = 360 px) — INIT, the task list, the
  readout rows, the message line and START/STOP. On the `cv` backend this is a
  drawn column `np.empty`-allocated once and written in place; the render is
  copied into the left slice untouched.

**Sizing.** The window opens filling `--screen-fraction` (default 0.92) of the
largest screen gap that **clears the game window** (`place_beside`) and is
freely resizable. This matters more than it looks: dxcam captures the game's
screen region, so a dashboard covering the game means every reader sees
dashboard pixels and every synthetic click lands on the dashboard. The cv
backend's `MIN_WINDOW_SIZE` is only (700, 460) — much smaller than Tk's
(900, 760) — precisely because `imshow` scales the composite to whatever size
the window has, so a cramped gap yields a small-but-complete dashboard instead
of Tk's "grow past the gap and cover the game" failure.

`--view-pixels` is **Tk-only**. It capped the *displayed* area because Tk's
blit scaled with displayed pixels on the control thread; `imshow` does its
scaling in the window manager, so there is nothing to cap and the flag is
ignored on the cv backend.

The process opts into **per-monitor DPI awareness** on Windows (shared one-shot
guard in `dashboard_ui._enable_dpi_awareness`, called before the window is
created on either backend). Without it a 2560×1440 panel at 150% scaling
reports 1707×1067, `place_beside` fits the window to a screen that is not the
real one, and Windows bitmap-upscales the result.

**Text is ASCII-folded** on the cv backend (`dashboard_cv.ascii_text`). Hershey
fonts have no glyph for the em-dashes and middle dots the shared status
formatters use, and `cv.putText` draws a literal `???` for each one. The fold
happens at the drawing edge, not in the formatters, because the same formatters
feed the Tk shell where the dashes are correct.

### Click feedback and the repaint order (cv backend)

OpenCV dispatches mouse callbacks **inside `cv.waitKey`**, which `pump()` calls
once per tick. So a click handler that only marks state dirty has already
missed that tick's paint, and the visible result waits for the next one — or
longer, because `on_init` / `on_start` run the survey and the preflight gate
*inside* the callback and can take far more than a tick. Reported live
(2026-07-27): after clicking a task the selection registered internally but the
green highlight did not appear until the game window was clicked again.

Three things now close that gap, in order of when they fire:

1. **`_on_mouse` repaints synchronously** at the end of any click that changed
   something (`_repaint_if_dirty`), from inside the callback.
2. **`pump()` repaints after `waitKey` as well as before it**, so anything a
   callback dirtied lands in the same pump.
3. The per-tick `set_image` redraws the panel from current state anyway.

Repainting is cheap when clean (one bool) and, when dirty, only redraws the
panel column's text into the existing composite — the rendered view is not
rebuilt.

### Why `flush()` exists — WM_PAINT starvation

Those three were **not sufficient**, and the reason is the most important
thing on this page if you ever touch the window code.

`cv.imshow` does not draw anything. It copies the image into the window's
buffer and calls `InvalidateRect`; the actual redraw happens when `WM_PAINT`
is dispatched. **`WM_PAINT` is the lowest-priority message Windows has** — it
is synthesized only when the window's message queue is otherwise *empty*.

The mission loop presses **F1 every tick** (`street_runtime.Perception.read`,
for the coordinate panel), and pyautogui sends it to the **focused** window.
So the moment you click the dashboard, the game loses focus and every tick
posts a key-down/key-up pair into the *dashboard's* queue. The queue is never
empty, `WM_PAINT` is never synthesized, and the window stops repainting
entirely — not just the click highlight, but the graph and cog panels too.
Tab back into the game and the queue drains and everything appears at once.

This is exactly the reported sequence: the first click after INIT painted
correctly (the game still held focus at that instant), and every click after
it needed a tab into Toontown.

`CvBotWindow.flush()` calls
`RedrawWindow(hwnd, RDW_INVALIDATE | RDW_UPDATENOW | RDW_ALLCHILDREN)`, which
sends `WM_PAINT` **straight to the window procedure**, bypassing the queue.
It runs after every `imshow`. `RDW_ALLCHILDREN` is required because HighGUI
puts the image in a child window of the titled frame. If win32gui is
unavailable or the handle cannot be found it degrades silently to the old
behaviour — it changes *when* the paint happens, never what is painted.

The Tk shell never had this problem: native controls repaint themselves from
their own window procedures, so a starved queue was invisible there.

**If the symptom ever returns**, check whether the callback is firing at all
(log inside `_on_mouse`) before suspecting the paint. A callback that never
fires is a message-dispatch fault, a different problem needing a different
fix. Both this and the ordering fix above were diagnosed from the code path
rather than reproduced — they need the game running — so live confirmation is
still outstanding.

## INIT — survey the toon before doing anything

`INIT` (`bot_init.run_init`) answers four questions **without moving the toon**:

| Question | How |
|---|---|
| Where am I? | `BookResetActions.read_location_via_book()` — book → MAP tab → read "You are in:" → close. **No teleport.** |
| How much laff? | `laff_reader.read_laff` on an overworld frame |
| What gags? | `gag_reader.read_gag_stock` — **uncalibrated**, returns None ("unknown") until reference captures exist |
| What tasks? | the End-key panel → `SlotReading`s |

The book reading is adopted as ground-truth `CurrentArea` via
`MissionRunner.adopt_area` — the same standing a completed reset's reading gets
— so the displayed graph switches to wherever the toon actually is.

The survey runs on a **worker thread** (`bot_init.InitRunner`): opening the book
and OCR'ing the task panel takes seconds, and doing it inline would freeze the
loop and the window (the FM-12 lesson). The loop keeps ticking and pumping; the
finished report is applied on the mission thread, which is the only thread that
ever touches the dashboard. This is safe because INIT only runs while parked in
IDLE — no keys held, no steering in flight, no watchdog accumulator armed.

Every reader is fault-isolated: a failed laff read costs you the laff row, not
the task list.

## The task list

On the `cv` backend the picker is a **clickable list**: one row per task, the
selected row marked with a green bar and a lighter background, click a row to
select it. Beyond `dashboard_cv.MAX_TASK_ROWS` (6) the list truncates with a
`+N more (not shown)` line — a drawn list cannot scroll, and real task counts
are 1–4. On the `tk` backend it is a `ttk.Combobox`. Either way the contents
and the selection semantics are identical.

`bot_init.build_task_options` assembles it in a fixed order:

1. **live** — tasks actually in the toon's panel.
2. **hq** — "pick up a task from Toon HQ", offered **only when a slot is free**.
   Resolves to the Toon HQ door of the current playground graph
   (`ttc` node 11) and builds a single-leg mission — no tunnel leg, since the
   toon is already in the playground (`task_missions.PLAYGROUND_GRAPHS`).
3. **json** — tasks from `--inject-task`, always offered so testing an
   arbitrary task never needs a live panel read.

Selecting one fills the Where / Target / Progress rows. An option that cannot
be resolved is still listed, labelled `UNRESOLVED`/`UNAVAILABLE`, with the
resolver's reason shown in the message line — the picker never silently hides a
task.

## START — the preflight gate

`preflight.evaluate` returns one of three verdicts:

| Verdict | When | What happens |
|---|---|---|
| `REFUSE` | laff below `--laff-floor` (default 10), or the task is unrunnable | START does nothing; the reason is shown in red |
| `GAG_SHOP` | both level-3 attack gags at or below 1 (`gag_stock.GagStock.sufficient`) | drive to the gag shop door first, wait for you to restock, then continue to the task |
| `GO` | otherwise | load the task's mission and start driving |

Checks run in refusal order — a toon too hurt to fight is never sent shopping
first. **Unknown values never block**: no gag reader means a warning and a `GO`.
`--no-gag-check` skips the gag half entirely.

The gag-shop detour routes to the `Gag Shop` door in the current playground
graph (`ttc` node 14). Coming back out is detected by
`preflight.ShopExitWatcher`: coordinates lost (inside), then a **stable** lock
for 1.5 s (the flicker during the door transition does not count). A graph
without that door reports `no 'Gag Shop' door in graph '<key>' — graph it in
Graph Studio` rather than driving somewhere wrong.

## Task progress

Progress is read from the game rather than inferred. After each **deliberate
interaction** — a won battle (`BATTLE → ACQUIRING`) or a finished building visit
— the loop re-reads the End panel on a worker thread and updates the Progress
row from the task's own "N of M" line. That closes the loop without needing cog
identity verification.

## Live laff

`LowLaffDetector.last_reading` now keeps every successful dial read, not just
the ones below the floor. The detector already polled once a second; the value
used to be discarded unless it fired, so the panel read `-` right up until the
run was ending.

## Graph follows CurrentArea (not the active leg)

The left graph column tracks **where the toon IS** — the runner's ground-truth
`CurrentArea` — rather than the active mission leg's graph. `navigate_mission`'s
per-tick `sync_dashboard_graph` calls the pure `dashboard_graph_key(current_area,
displayed_key)` and, when the area's graph key differs from what's shown, swaps
the visualizer to it (lazy-loading the graph, `planner_for`-style, if a
reset/task moved into one not yet loaded). This fixes the live complaint that
after a "Back to Playground" reset the dashboard kept showing the *street* graph
while the toon stood in the playground: a completed reset sets `CurrentArea` to
the playground the book read (even when the mission has **no** leg there), and
the dashboard now follows it.

When the area is **ungraphed/unknown** (`area_graph` is None — e.g. a reset into
a playground we have not graphed) the display is left on the last graph rather
than switching to a lie; the `AREA:` status line carries the truth instead.

The **Area row** (from `BotStatus.area_*`) reads `<name> [<graph>]` — e.g.
`Toontown Central [ttc]` — and turns amber and appends `(ungraphed)` when
there is no graph for the area. INIT's book reading sets it with source
`init`; a reset sets it with `reset`, a tunnel with `transition`.

## Start / Stop

The START button runs the preflight gate above and, on `GO`/`GAG_SHOP`, builds
the selected task's mission and starts driving. While running it turns red and
reads `STOP`; clicking it calls `runner.stop()`, which parks in `IDLE` and lets
the runner own any in-flight cleanup (safe from any handler state — the next
tick releases the keys).

Closing the window stops the run cleanly.

## The standard workflow

```
python navigate_mission.py --idle
```

1. `--idle` parks the runner in `IDLE` (controls disabled, window up).
2. Press **INIT**. The toon is surveyed; the task list fills; Area, Laff and
   Gags populate.
3. Click a task in the list. Where / Target / Progress show what was
   resolved — confirm it is what you expected.
4. Press **START**. The preflight gate decides GO / GAG_SHOP / REFUSE and the
   reason is shown either way.

Add `--inject-task <file.json>` to have JSON tasks join the list, and
`--no-gag-check` to skip the gag preflight. Add `--dashboard-backend tk` to run
the same workflow on the Tk shell (slower live — see "Two shells").

## The cog log — what the bot thinks each cog *is*

The rightmost render column (`COG_LOG_WIDTH` = 260 px, carved out of the
existing width so the composite does not grow). It answers a question the
dashboard could never answer before: the YOLO nametag detector only says
"there is a cog there", and until now `TTCNametagClassifier` ran **only** when
a named `--home-cog` spec was armed — so the panel showed boxes and threat
numbers and never once said *Flunky*.

Two places the classification now shows up:

- **On the thumbnail** — each detection box gets its identity stacked above the
  threat number, in green and outlined (`cog_identity_label`), e.g.
  `Flunky L3?` over `DANGER 0.71`. Identity and threat are deliberately
  different colours: they are unrelated judgements. Nothing is drawn when the
  cog has not been read yet or the classifier abstained — silence is the honest
  rendering of "we do not know".
- **In the log column** — the last 5 cogs seen, most recently seen first, each
  with its name (or `unidentified`), `score` / `margin`, how many reads were
  spent on it, how many frames it was tracked, its tag height fraction, and
  `on screen now` / `3.6s ago`. Live cogs sort to the top.

**Levels are rendered with a trailing `?` on purpose.** The name is reliable
because the classifier *abstains* rather than guessing; the level digits sit at
the noise floor (NAMETAG_YOLO.md, "Classifier evaluation"). The panel must not
present the two as equally trustworthy.

**Abstentions are logged, not hidden.** `unidentified` with `score 0.49
margin +0.01` tells you the read just missed the 0.52/0.04 gates; `score 0.20`
tells you it saw nothing like a nametag. That distinction is the whole
diagnostic value, so an abstention takes a log row like any other cog.

**The cost is budgeted, and shown.** Classifying one tag is ~2.3 ms (measured
2026-07-27), so classifying every detection every frame would be 7 ms of a
~33 ms tick just for a readout. `cog_identity_log.CogIdentityLog` instead
tracks detections across frames (same IoU-then-distance association the avoider
uses) and re-reads a track only when the answer could change — never read, or
abstained and the tag has since grown 25%, or named but the read is stale *and*
the tag grew — capped at 2 reads per tick, biggest tag first. Measured
2026-07-27: two static cogs over 200 ticks cost **2 classifications total**
(0.03 ms/tick amortised), a continuously closing cog **8** (0.09 ms/tick); the
log column adds 0.06 ms to a render. The footer reports the tick's actual cost
(`read 1 tag(s) this tick 2.4 ms`) so the price is never invisible.

`--no-cog-classify` turns classification off on both `navigate_mission.py` and
`navigate_street.py`; the panel then counts sightings without naming them. A
named `--home-cog` forces it back on regardless — homing cannot match a name it
never read.

The identities also flow into `AvoidanceState.threats[i].name/.level` (so
homing gets them for free) and into `telemetry.jsonl`'s threat rows as additive
`name` / `level` keys, which is what lets `replay_recording.py` label the boxes
in an annotated export exactly as the live panel does.

## The battle perception panel

The point of this panel is to show **everything battle vision parsed**, live,
so you can debug perception before building on it. It is driven by
`BattleHandler.debug_state` — a `combat_controller.BattleDebugState` that
`run_battle` republishes every loop iteration (mirrored on the handler for the
dashboard; also stored on `BattleSummary.debug`). `draw_battle_panel` reads it
defensively (every field can be `None` between rounds), so a half-parsed
snapshot never crashes the redraw. What it renders each round:

- **Header** — `BATTLE` (blue) and the `DRY-RUN`/`LIVE` flag. A finished
  `outcome` greys the body and the header reads `BATTLE (last)` so you know
  you are looking at history, not a live fight.
- **Status lines** — `phase / round / outcome`; the committed action rendered
  with track *names* (`action: round 3: SQUIRT slot 2 @L2`); and the
  **exit-probe** line: `coords: unreadable (in battle)` vs
  `coords readable 2/3`, plus the `toon-panels yes/no` telemetry flag and the
  `grid-retry N` counter (amber when non-zero — the grid read is failing).
- **Gag grid** — a 7×7 track-by-slot mini-grid, one cell per slot, colour
  coded by *parsed clickability*: **green** = clickable (stocked, count > 0,
  count drawn in the cell), **orange** = occupied but count 0, dark grey =
  empty slot, near-black = locked track, **magenta** = *unparsed* (a slot or a
  whole track the reader could not read — a failed grid read shows up
  instantly as magenta). A bright-blue border marks an `active` cell.
- **Cogs** — `COGS: N`, then per cog `#index  Llevel  colour  health%`. When
  the current tick parsed no plates (an attack movie blanks them), the panel
  falls back to the **sticky last-known roster** (`BattleDebugState.last_parsed`)
  and renders it *dimmed* with a `(last seen 3.2s ago)` cue — so the detected
  cog(s) stay on screen through the movie, and you can always tell memory from a
  live parse. A live parse always wins and shows in full colour. The amber
  `none parsed` is reserved for **never parsed anything this battle** (no live
  cogs *and* no sticky roster). Cog *names* are not shown — battle hides the
  overworld nametags and the click-the-cog info panel (`read_cog_info_panel`) is
  not wired into the fight loop, so the roster is level + health + count only.
  (The pure decision is `navigation_visualizer._sticky_cog_roster(debug,
  state) -> (cogs, sticky, age_s)`, unit-tested directly.)
- **Laff / timer / total gags** — the bottom readings, `-` when unread.

### Reading the panel to debug perception

- A **row of magenta** in a track you know is unlocked = the grid read failed
  for that track this frame; a rising `grid-retry` count = the controller is
  re-reading rather than passing (the FM-11 guard). Persistent magenta on
  THROW/SQUIRT is the thing to fix first — the policy can't choose a gag it
  can't see.
- `COGS: 0 / none parsed` while a plate is clearly on screen = the plate/level
  reader is missing it; the policy will fall back to best-guess.
- The **action** line lags the grid by design (it shows the *last committed*
  gag), so compare it against the green cells: if a green level-matched column
  exists but the action targeted elsewhere, that's a policy issue, not
  perception.
- `coords: unreadable` for the whole fight is expected — that is the exit
  probe correctly staying silent until the street returns. Watch it flip to
  `coords readable k/3` at the end; that is what ends the battle.

### How the battle panel updates each round (no pump any more)

`BattleHandler.step` is now **tick-based**: it advances a
`combat_controller.BattleMachine` by one capture-analyze-act cycle and returns
BUSY, so `runner.update()` returns promptly and the **normal render loop runs
every tick** through the whole fight. The per-tick render already forwards the
live `BattleHandler.debug_state` (`render_tick`'s `battle_debug=`), so the
perception panel refreshes each round on its own — no special path.

The old `_ui_pump_sleep` OpenCV-event pump and its `set_pump_refresh` /
`_refresh_battle_panel` redraw hook were **deleted (Part A4)**. They only
existed because the fight used to block the whole loop inside one tick (which
made Windows mark the window "not responding" and killed the Start/Stop
button); with the tick-based machine there is nothing to pump. The completed
`last_battle_summary` still shows in the status panel's `BATTLE:` line
afterward (via `MissionRunner.status().battle_info`).

## Notes / limitations

- **No annotated frame thumbnail.** `BattleState` carries bounding boxes for
  what it parsed (`panel_bbox`, per-cog `plate_bbox` / `bar_bbox`), but
  `BattleDebugState` does **not** carry the battle frame itself, so the panel
  cannot draw an annotated thumbnail — only the structured readings. Enabling
  it later needs one additive field on `BattleDebugState` (a downscaled `frame`
  thumbnail); see the combat-stack note in the integration report.
- **Laff.** `BotStatus.laff` is only populated when a `LOW_LAFF` anomaly has
  fired (that is the only path a laff value reaches the runner); otherwise it
  renders `-`. The overworld laff dial is not polled for the dashboard.
- **`leg_progress`** is `None` today (rendered without a percentage) — the
  runner has no per-tick route-distance in `status()`.

## Testable control-panel API (`dashboard_cv.py`)

All pure, all headless — no window, no display (see `test_dashboard_cv.py`,
54 tests). `CvBotWindow(create_window=False)` builds the entire state machine
with no HighGUI window, which is how the click and repaint behaviour is tested.

- `panel_layout(width, height, task_count) -> PanelLayout` — every hit-box in
  panel-local pixels, deterministic from those three numbers, so the mouse
  callback can hit-test without waiting for a draw pass (the same contract
  `start_button_rect` has always had)
- `hit_test(layout, point) -> 'init' | 'start' | ('task', i) | None`
- `draw_control_panel(canvas, state) -> PanelLayout` — draws into the panel
  region only; `canvas` may be a view into the composite
- `ascii_text(text) -> str` — Hershey-safe fold (see "Text is ASCII-folded")
- `hex_to_bgr('#rrggbb') -> (b, g, r)` — lets the shared Tk palette drive the
  drawn panel
- `screen_size() -> (w, h)`, `PanelState`, `PANEL_WIDTH`, `MAX_TASK_ROWS`

The **text** of every row still comes from `dashboard_ui`'s pure formatters
(`state_line`, `area_line`, `laff_line`, `gags_line`, `progress_line`) — one
source of truth for both shells. `dashboard_ui` imports tkinter lazily inside
`BotWindow.__init__`, so importing those formatters from the cv backend loads
no Tk.

## Testable render API (all in `navigation_visualizer.py`)

Pure functions, no cv2 window needed (see `test_dashboard.py`):

- `draw_status_panel(image, *, status, resolved_text, homing_text,
  door_target, running=None, x, y, width) -> button_rect`
- `area_status_text(status) -> str | None` — the `AREA:` line from a
  `BotStatus`'s `area_*` fields (None when no area is known; flags
  `(ungraphed)` when `area_graph` is None)
- `draw_battle_panel(image, *, x, y, width, height, summary=None,
  debug=None, dry_run=False)` — `debug` is a duck-typed `BattleDebugState`
  (the rich perception view); with `debug=None` it falls back to the
  ' | '-joined `summary` line, or a "no battle yet" placeholder.
- `draw_cog_log_panel(image, *, x, y, width, height, sightings=(), now=None,
  classify_ms=None, classify_count=None, enabled=True)` — the cog log column;
  `sightings` are duck-typed `cog_identity_log.CogSighting` values, newest
  first (exactly what `CogIdentityLog.recent()` returns)
- `cog_identity_label(threat) -> str | None` — `"Flunky L3?"` from either a
  `DetectionThreat` or a recorded threat dict; `None` when unread/abstained.
  Shared by the live thumbnail and `replay_recording.py`'s overlay
- `start_button_rect(...) -> (x0, y0, x1, y1)`, `point_in_rect(point, rect)`,
  `start_button_label(running)`
- `runner_is_running(runner)`, `toggle_runner(runner)`,
  `dashboard_click_toggles(runner, rect, event, x, y) -> handled`

`draw_status_panel` and `dashboard_click_toggles` are the **legacy overlay**
path — the status panel that used to be drawn on top of the graph column and
its click handler. They are still exported and still tested, but the live
dashboard does not use them: `render()` is called with `bot_status=None` and
the readouts live in the control panel column instead. `point_in_rect` is
shared with `dashboard_cv`.

`GraphVisualizer.render(...)` gained additive keyword args
(`bot_status`, `resolved_text`, `homing_text`, `door_target`,
`battle_active`, `battle_summary`, `battle_debug`, `battle_dry_run`,
`cog_sightings`, `cog_classify_ms`, `cog_classify_count`,
`cog_classify_enabled`) — all default to a no-op, so `navigate_street.py` /
`navigate_ttc.py` and the replay tools are unaffected. The constructor takes
`cog_log_width` (default `COG_LOG_WIDTH`); pass `0` to drop the column
entirely and give its pixels back to the cog panel.

There is no longer a blocking-fight redraw seam: the recovery handlers are
tick-based (`BattleMachine` / `BookResetMachine`), so the ordinary per-tick
render keeps running and `draw_battle_panel` is fed the live `debug_state` on
each normal tick. (The former `set_pump_refresh` / `_ui_pump_sleep` pump was
removed in Part A4.)
