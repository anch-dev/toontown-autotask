# DASHBOARD.md — the live mission dashboard

The window `navigate_mission.py` opens is the bot's cockpit: it shows what the
FSM is doing, surveys the toon, and lets you pick a task and start it.

**The shell is Tk** (`dashboard_ui.py`), not OpenCV. The rendered view is still
produced by `navigation_visualizer.py` — `GraphVisualizer.render()` returns the
same BGR ndarray it always did — but it is displayed inside a Tk `Label` via
`PIL.ImageTk`, with **native widgets in a side panel beside it**. Two reasons
for the change:

1. An OpenCV window cannot host a real dropdown, and the task picker needed to
   be a genuine `ttk.Combobox` rather than pixels drawn on the frame.
2. The old status panel was drawn **on top of** the graph column. Every field
   it carried now lives in the side panel, so nothing covers the graph.

It was **not** cheaper, and the claim here that it was cost a fifth of the
street frame rate for two commits. The original reasoning was that
`cv.waitKey(1)` costs 15.3 ms/tick on Windows' default 15.6 ms timer
granularity while `BotWindow.pump()` costs 0.03 ms. `waitKey(1)` really does
block a full timer tick — but only when called with nothing to do, which is what
a tight measurement loop does. In the mission loop there is ~28 ms of perception
and planning between paints, so its queue is never empty and it returns
immediately: measured in the real pipeline, `cv.imshow(1840x720)` + `waitKey(1)`
is **1.8 ms**, and the pre-tkinter recordings confirm it (they ran 29–31 fps,
which a 15 ms `waitKey` could not have allowed).

The Tk paint that replaced it cost **22 ms** per painted frame, which is why the
repaint was rate-limited to 15 fps. After the 2026-07-26 fixes (paste-based
`_blit`, cached corridor layer, cheaper cog thumbnail) it is **13 ms** and the
repaint is back at the loop's 30 fps. See MILESTONE.md, "The tkinter frame-rate
regression", for the per-stage measurements — and do not re-benchmark a UI call
in a tight loop, because that is the trap this paragraph fell into.

## Layout

```
┌─ Toontown Autotask ───────────────────────────────────────────────┐
│ ┌───────────────────────────────────────┐ ┌────────────────────┐  │
│ │  graph  │  coordinates  │  cogs       │ │ [ INIT ]           │  │
│ │  (render() — never overlaid)          │ │ Task  [        v ] │  │
│ │                                       │ │  Where / Target /  │  │
│ │                                       │ │  Progress          │  │
│ │                                       │ │  Laff / Gags /     │  │
│ │                                       │ │  Area / State /    │  │
│ │                                       │ │  Phase             │  │
│ │                                       │ │ [     START     ]  │  │
│ └───────────────────────────────────────┘ └────────────────────┘  │
└───────────────────────────────────────────────────────────────────┘
```

- **View pane** (left) — the three render columns unchanged: the graph the toon
  is currently IN (see "Graph follows CurrentArea"), the coordinate-detector
  panel, and the cog-detector panel. During a fight the cog column is swapped
  for the battle perception panel.
- **Control panel** (right) — INIT, the task dropdown, and the readout rows.

**Sizing.** The window opens filling `--screen-fraction` (default 0.92) of the
screen and is freely resizable. The view **scales with the window**: it fits
the pane in *both* dimensions preserving aspect ratio, so growing the window
grows the render rather than the grey border. `--view-width N` pins it to a
fixed width instead.

The process opts into **per-monitor DPI awareness** on Windows. Without it a
2560×1440 panel at 150% scaling reports 1707×1067 and Windows bitmap-upscales
the whole window, so the 1840 px render arrives blurry and smaller than the
panel can show.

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
ever touches Tk widgets. This is safe because INIT only runs while parked in
IDLE — no keys held, no steering in flight, no watchdog accumulator armed.

Every reader is fault-isolated: a failed laff read costs you the laff row, not
the task list.

## The task dropdown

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
resolver's reason shown underneath — the dropdown never silently hides a task.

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
2. Press **INIT**. The toon is surveyed; the dropdown fills; Area, Laff and
   Gags populate.
3. Pick a task from the dropdown. Where / Target / Progress show what was
   resolved — confirm it is what you expected.
4. Press **START**. The preflight gate decides GO / GAG_SHOP / REFUSE and the
   reason is shown either way.

Add `--inject-task <file.json>` to have JSON tasks join the dropdown, and
`--no-gag-check` to skip the gag preflight.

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
- `start_button_rect(...) -> (x0, y0, x1, y1)`, `point_in_rect(point, rect)`,
  `start_button_label(running)`
- `runner_is_running(runner)`, `toggle_runner(runner)`,
  `dashboard_click_toggles(runner, rect, event, x, y) -> handled`

`GraphVisualizer.render(...)` gained additive keyword args
(`bot_status`, `resolved_text`, `homing_text`, `door_target`,
`battle_active`, `battle_summary`, `battle_debug`, `battle_dry_run`) — all
default to a no-op, so `navigate_street.py` / `navigate_ttc.py` and the replay
tools are unaffected.

There is no longer a blocking-fight redraw seam: the recovery handlers are
tick-based (`BattleMachine` / `BookResetMachine`), so the ordinary per-tick
render keeps running and `draw_battle_panel` is fed the live `debug_state` on
each normal tick. (The former `set_pump_refresh` / `_ui_pump_sleep` pump was
removed in Part A4.)
