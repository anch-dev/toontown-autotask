# Combat API

Turn-based battle automation for Toontown Rewritten, in four modules:

```
frame (BGR) ──> combat_vision.analyze() ──> BattleState
                                               │
                       combat_policy.CombatPolicy.choose(state)
                                               │
                                          CombatAction
                                               │
                combat_actions.CombatActions (click layer, dry_run-able)
                                               ▲
                combat_controller.run_battle()  (the loop driving it all)
```

Battle reading is turn-based, so every stage favors robustness over speed;
a full frame analysis takes ~1s and that is fine.

## Modules

### ttbot/combat/combat_vision.py — frame → `BattleState`

Phase detection:

* `CHOOSING` — the red gag panel is on screen (red mask, largest component,
  aspect 1.9–2.9, width ≥ 0.35 frame). On TTR the panel spans the gag grid
  **and** the yellow Shticky-Notes note, bbox `(54,133,694,312)` at 800×600.
* `IN_BATTLE_WAITING` — no panel but cog status plates are visible. TTR
  replaced the Realms round health *light* with a rectangular health *bar*
  on the cog's metal plate, so a plate = a coloured horizontal bar + the
  "Level N" word just above it (`find_health_bars` → `read_cogs`).
  **The bar is the only way into a plate** — the "Level N" search band,
  `plate_bbox` and `health_fraction` are all computed from its bbox — so
  anything that loses the bar loses the whole cog, not just its health. That is
  why `find_health_bars` returns the WHOLE bar (fill + depleted remainder) and
  keys on the bar's invariant height rather than the shrinking fill; see TODO 2.
* `NOT_IN_BATTLE` — neither.

`BattleState` fields: `phase`, `panel_bbox`, `tracks` (7 × `TrackState`:
`unlocked`, `xp` (n, m), `xp_to_go`, 7 × `SlotState`: `occupied`, `count`,
`clickable`, `active` (bright-blue cell), per-slot `confidence`), `cogs`
(`CogState`: roster `index`, `level` + confidence, `health_color`,
`health_fraction`, `plate_bbox`, `bar_bbox`, `light_center` = bar center),
`own_laff` (n, m) + confidence, `party_laff` list, `buttons`
(`pass_visible`/`run_visible` — TTR's only two gag-menu buttons;
`fire_visible`/`fire_active`/`sos_visible` are legacy fields kept for API
compatibility and never populated), `timer_seconds` + confidence (alarm
clock, now **bottom**-right), `total_gags` (n, m) from the sticky note.

Three auxiliary readers outside `BattleState`:

* `read_total_gags(frame, reader)` — sticky-note "Total gags N / M".
* `read_cog_info_panel(frame, vision) -> CogInfoPanel` — the top-right
  identity panel opened by clicking a cog's face (`present`, `name` snapped
  to the `task_vocab` 32-cog list, `level`, `department`, `health_color`,
  `health_fraction`, `panel_bbox`, `close_button`). Optional
  identity-confirmation path (TTR hides the overworld nametag in battle).
* `detect_run_confirmation(frame) -> RunConfirmation` — the "Run all the way
  back to the playground?" dialog (`present`, `box_bbox`, `ok_button`,
  `cancel_button`); keys on the centered cream box **plus** both buttons so
  the yellow sticky note can't fake it.

Text reading is LOCAL and closed-vocabulary (digits, `/`, the words
"Level" / "to Go!"), template-matched against glyphs rendered from the
game's own fonts (`fonts/impress-bt.ttf` for the toon UI,
`fonts/vtRemingtonPortable.ttf` for the suit-font plate text), following
the render-hi-res-then-downscale convention of `ttbot/perception/generate_nametags.py`.
Hard-won reading rules, each earned by a concrete failure on the
reference set:

* TM_CCOEFF_NORMED degenerates toward 1.0 on flat windows → every hit
  needs window std ≥ 30 (`_window_std`).
* Narrow glyphs ('1', '/') match any vertical edge → x-overlap NMS uses
  the *max* of the two widths, and single-glyph classification rejects
  templates narrower than ~0.6 of the crop.
* Substring inflation: "7/137" verifies *better* than the true "137/137"
  → trust a cleanly-parsed assembled read first; only junk-wrapped reads
  fall back to suffix×prefix enumeration with longest-above-floor
  selection (`_pick_longest`).
* The XP bar's 3D border edges match '1' perfectly → digits are read only
  inside the bar interior (`XP_BAR_INNER_X0/X1`).
* '/' at small sizes regularly reads as '7' → an "n / m" split is also
  hypothesized at every '7' and at the widest inter-glyph gap;
  whole-string verification arbitrates.
* Gag-count badges are read from isolated white components (icons are full
  of white speckle that defeats open sliding); components merging,
  dark-ring and boundary-touch checks, and a badge zone that extends into
  the inter-cell gaps (clipping a digit's bottom row turns '5' into '1').
* Gag levels unlock in order → occupied slots must form a left-aligned
  prefix; lone "occupied" cells after an empty one are scenery bleeding
  through (a cog's white cuff over the panel read as a '4').

CLI: `.\venv\Scripts\python.exe combat_vision.py <image> [--debug-output out.png]`
prints the `BattleState` summary and writes an annotated overlay.

### ttbot/combat/combat_actions.py — region map + clicks

All click targets stored as fractions (gag cells + PASS/RUN relative to the
panel bbox; run-dialog OK/Cancel and info-panel close X relative to the
frame), calibrated from the TTR 800×600 shots. `CombatActions(frame_size,
offset, panel_bbox, dry_run)`; `from_capture(capture)` reads size/offset
from `DXCamCapture`. `dry_run=True` logs `[dry-run] click ...` instead of
touching pyautogui (imported lazily, only on a real click).
`set_panel_bbox()` lets the controller adopt the detected panel each round.

Buttons/flows: `click_pass()`, `click_run()`. Run-away:
`run_away(detect=, grab=, retries=)` clicks RUN, waits for
`detect_run_confirmation` to confirm the dialog (via `grab()` captures),
then `click_run_ok()`; `click_run_cancel()` also available. Cog identity
(OPTIONAL): `click_cog_face(cog_or_bbox)` opens the info panel,
`click_info_close(close_point=)` closes it. `click_cog_target` remains the
UNVERIFIED post-gag target-selection stub (no reference capture).

### ttbot/combat/combat_policy.py — the strategy plug-in contract

```python
class CombatPolicy:
    def choose(self, state: BattleState) -> CombatAction: ...
```

**This is the interface a future combat engine implements.** One call per
CHOOSING phase; must be a pure decision (no clicking/sleeping/capturing)
so it unit-tests on synthetic states and swaps freely.
`CombatAction(kind="gag"|"pass"|"run"|"sos", track, slot, target)`.

`SimpleTTCPolicy` (shipped placeholder): highest-damage clickable THROW or
SQUIRT gag on the lowest-health cog (health colour → level → roster order);
TOON-UP when own laff < 50% of max and other toons are present; PASS
otherwise. Deliberately dumb and readable.

`ThrowSquirtPolicy` (level-matched, for solo street cogs): **more than one
cog present → immediately RUN** (multi-cog needs the still-unverified
target-selection UI). One cog → **alternate track each round** (round 1
THROW, round 2 SQUIRT, round 3 THROW, …) of a gag whose *level* matches the
cog's level, falling back to the other track when the desired one is
depleted; within a track it picks the stocked slot nearest the level-matched
column. Mapping is `slot = cog_level + level_slot_offset` (default `-1`, i.e.
column N-1 for a level-N cog, since column index k is gag level k+1) with the
offset a constructor parameter. Alternation parity lives on the policy
(`_round`, `reset()` clears it) and persists across the attack movie because
one instance runs the whole battle.

**Commit semantics (throw-twice fix, FM-13).** `choose()` does **not** advance
the parity — it is a pure read. The controller calls `policy.commit()` only
once the phase actually leaves CHOOSING, i.e. the gag click *registered* and
the movie played. So a click that fails to register keeps the phase in
CHOOSING, is never committed, and the next `choose()` returns the **same**
track again instead of the parity skipping ahead — which is exactly the live
"throw twice in a row" bug (mechanism (a): the squirt click didn't take, the
old policy had already advanced parity in `choose`, so the re-choose came back
THROW). When the round's desired track is depleted the policy falls back to the
other track for *that* round and stamps `CombatAction.fallback_reason` with a
human-readable why (mechanism (b): the silent cross-track fallback is kept but
now logged loudly and surfaced on `BattleDebugState.fallback_reason`).
Single-cog attacks set `target=None` (no target-choice step). **PASS is never
a silent fallback:** when the panel is up but no attack gag can be read
(cog plate not parsed, or no clickable THROW/SQUIRT slot) the policy returns
`CombatAction(kind="retry")` for the controller to re-read then best-guess.
This is the FM-11 fix — the old stateless policy silently PASSed round 2
whenever the plate/grid momentarily failed to parse. The FSM wiring
(detecting battle entry, pausing navigation, running the loop, reacquiring)
is `battle_handler`'s job — this module only supplies the decision + the
clicks.

### ttbot/combat/combat_controller.py — the loop

**Tick-based `BattleMachine` (the structural core).** The fight is a
`BattleMachine` whose `advance()` does at most **one capture-analyze-act cycle**
and returns `"BUSY"` or a terminal outcome. `BattleHandler.step` advances it
**once per mission tick**, so the live loop (and dashboard) keep running through
a minute-long fight instead of freezing inside an inner `while` — the old
blocking `run_battle` loop was the root of FM-12 and the whole `_ui_pump_sleep`
dashboard pump (both now deleted). Cadence is **time-based, never call-count
based**: after a cycle the next one is due `tick` seconds later (via `time_fn`),
and an `advance()` before then is a cheap BUSY no-op that captures nothing. The
per-round click-confirm retry deadline is likewise a `time_fn` comparison. All
prior behaviour is preserved (phase agreement, the coordinate-exit debounce,
grid-retry→best-guess, the sticky `last_parsed` roster, `BattleDebugState`
publishing, the low-timer override). `run_battle(...)` remains a thin wrapper
that spins a `BattleMachine` to completion (sleeping `tick` between cycles) for
the standalone CLI and the controller tests.

**Failed-click retry (FM-13).** When a gag was clicked but the phase never left
CHOOSING within `click_confirm_s` (the click didn't register), the machine
re-issues the **same** action on the **same** track — the parity was never
committed, so this can never skip to the other track. Retries are bounded by
`max_click_retries` and recorded on `BattleDebugState.click_retries`.

`run_battle(capture, policy, actions=None, *, dry_run=True, ...)` (wrapper):

* `PhaseTracker` requires 2 (configurable) consecutive identical phase
  reads before acting — single-frame flickers are ignored.
* Timer-aware: if the turn clock is readable (confidence ≥ 0.6) and ≤ 6 s,
  it acts on the current read without waiting for agreement.
* One action per CHOOSING phase; waits for the phase to leave CHOOSING
  before re-arming.
* Battle exit = **the F1 coordinate panel is on screen again**
  (`coords_probe: frame -> bool`, injectable; default built from
  `street_runtime.CoordinateReader`). The bubble hangs over the toon's head,
  so a battle parks it outside the reader's ROI and the panel reads empty for
  the fight; it is not *hidden*, which is why the debounce below exists.
  **What counts as a read is `combat_controller.coordinate_panel_readable`:
  three of the panel's four numeric rows, whichever three (or the older
  x-and-y test, kept as an OR so no exit that fires today can regress).**
  Demanding a complete horizontal position is FM-37: a toon that won a fight
  standing at `x = -248.569` had that row rejected on a 0.0138-margin `9`
  (correctly — FM-4), and since a standing toon reads the same digits every
  frame the panel answered "still fighting" for 43 s, timed out, book-reset,
  and banked no defeat. Measured 2026-07-29 over 7 460 recorded BATTLE-state
  frames with `combat_vision.find_panel` as ground truth, scored as
  consecutive accepts at the 0.4 s cadence (worst sampling phase): on 3 913
  frames where the toon is certainly still fighting the shipped rule accepts
  17 and its longest run is **1 of the 8 needed**; on 3 547 frames where the
  toon is free it accepts 990 and fires in 3 of 16 blocks, including the 65 s
  FM-37 one the old rule never fired on. The margin *is* the debounce — do not
  read "longest run 1" as licence to lower `exit_coords_reads`.
  `run_battle` requires `exit_coords_reads` (**8**, raised from 3 on
  2026-07-28) **consecutive** reads (~3 s at the default 0.4 s tick) before
  declaring `exited`. Measured 2026-07-24 across the 9
  local battle recordings: **0 of 656 battle frames** read a position, vs
  60–100% on genuine street frames (`tools/measure_battle_exit.py --coords`
  reproduces it) — but the recordings under-sample the camera: live, the
  battle camera swings between rounds and some angles uncover the F1 panel
  for a beat, which fired the 3-read debounce mid-fight ("battle over after
  1 round(s) (coordinates readable x3)") and sent the runner off to a
  coordinate hunt while the toon was still fighting. The cost of 8 is ~2 s
  of extra idling after a genuine win. This replaced the old "sustained 4 s absence of all
  battle evidence (phase + toon panels)" rule, which was the live
  FM-11 "battle over after round 1" false-exit — a specific attack movie
  blanked the pale-green toon panels *and* the world-attached plates past
  the 4 s window mid-fight. The old evidence signals (toon panels, phase)
  are kept only as telemetry on the debug snapshot; `exit_stable_s` remains
  for API compatibility but no longer gates exit. → `BattleSummary(rounds,
  actions, outcome, last_state, debug)`. Outcomes: `exited`, `escape`,
  `max-rounds`, `stalled` (watchdog on no phase progress).
* **No silent PASS on an unreadable grid.** When the policy reports it
  could not read the gag grid (`CombatAction(kind="retry")`), the controller
  re-reads for up to `grid_retry_ticks` (8) rather than passing the turn
  away; on exhaustion it loudly logs and best-guess clicks the remembered
  gag position (`_best_guess`: the last gag that clicked, else a blind THROW
  slot 0). In dry-run the "click" only logs.
* Defense in depth: `battle_handler._exit_confirmed` re-verifies an `exited`
  outcome on a fresh frame with the **same** `coords_probe` before letting
  the mission runner resume; an unconfirmed exit re-enters the fight loop
  once, then escalates. A confirmed exit no longer *implies* a complete pose
  (three rows can be y/z/h), so the resume tick may still have to acquire —
  but it is an ordinary ACQUIRING wait, and the defeat is banked either way,
  which is the thing the strict rule threw away. What the confirmation still
  buys is the other direction: a false exit cannot send the runner into a
  doomed mid-battle coordinate hunt / book-reset cascade.
* Escape emergency stop via `street_runtime.escape_pressed` (lazily
  imported; injectable for tests).

CLI: `.\venv\Scripts\python.exe combat_controller.py [--live]`
(dry-run by default).

### `BattleDebugState` — per-tick telemetry for the dashboard

`combat_controller.BattleDebugState` is a small, read-only dataclass the
`BattleMachine` rebuilds every cycle and hands to its `debug_sink` callback.
`BattleHandler` passes `self._store_debug` as that sink, so the **latest
snapshot is always on `BattleHandler.debug_state`** (mirrors
`last_battle_summary`) for the dashboard to render — the machine is tick-based,
so the normal per-tick render already picks it up, no pump required. It is also
stored on `BattleSummary.debug`.

Fields (all additive-safe): `timestamp`, `phase`, `round` (rounds acted so
far), `chosen_track` / `chosen_slot` / `chosen_level` (this round's gag +
targeted cog level), `coords_readable` + `coords_consecutive` +
`coords_reads_needed` (the coordinate-based exit probe status),
`toon_panels_present` (legacy evidence, telemetry only), `grid_retries`
(consecutive unreadable-grid ticks), `fallback_reason` (why the throw/squirt
alternation deviated this round — desired track depleted; FM-13),
`click_retries` (how many times the last gag click had to be re-issued because
the phase never left CHOOSING; FM-13), `outcome`, `last_state` (the full parsed
`BattleState`). Dashboard code should treat a `None` `debug_state` as "no
battle yet" and read defensively (fields may be `None` between rounds).

Sticky last-known roster (added 2026-07-24, additive): `last_parsed` (the most
recent `BattleState` whose `cogs` were non-empty) and `last_parsed_ts` (its
`time.time()`). During an attack movie the plates — and the whole gag grid —
vanish, so `last_state.cogs` goes empty for most of the fight; `run_battle`
keeps the last successfully-parsed state on `last_parsed` so the dashboard can
keep showing the detected cog(s) with a staleness cue (`timestamp -
last_parsed_ts`). A live parse on `last_state` always takes precedence; this is
fallback memory only, and it changes no combat behaviour (telemetry/dashboard
only). In-battle cog *names* are still not read (battle hides the overworld
nametags; `read_cog_info_panel` is not wired into the fight loop), so the
roster carries level + health + count only — see the dashboard note.

## Calibration provenance

2026-07-24 (recalibration): the user confirmed the **TTR battle UI differs
from Realms** (task UI is unchanged; battle UI is not) and supplied
pixel-accurate TTR captures, now the calibration authority. All battle
geometry was re-measured on them; the old Realms `accurate_screenshot_...`
image was deleted.

**Calibration-grade** — the three TTR captures (all 800×600,
user-confirmed):

* `ttr_screenshot_accurate.png` — in-battle gag menu. Source of ALL stored
  battle geometry.
* `cog_info_panel.png` — the top-right identity panel (name/level/dept/health
  + close X).
* `run_back_to_pg_are_you_sure.png` — the run-away confirmation dialog.

Old Realms → new TTR constants (800×600):

* panel bbox `(94,144,615,259)` → **`(54,133,694,312)`** (`EXPECTED_PANEL_FRAC`;
  the panel now includes the yellow sticky note, aspect 2.36 → 2.22)
* gag grid `x=207+48.5k (w44), y=161+32.33r (h29)` → **`x=183+54.17k (w47),
  y=153+40.33r (h31)`** (`GRID_*`, `CELL_*`; contour-verified on every cell)
* buttons FIRE/PASS/RUN/SOS → **PASS `(600,315,47,31)`, RUN `(670,315,48,31)`
  only** — TTR's gag menu has no FIRE/SOS (gags fire on click)
* label/XP band → `LABEL_X0/LABEL_W = x[87,169]`, `XP_DY/XP_H` below the name
* text ink heights → badge ≈ 10.5 px, XP ≈ 10 px, laff ≈ 13 px, timer ≈ 26 px
* timer box → **bottom**-right (`TIMER_BOX (0.85,0.85,0.15,0.15)`; was top-right)
* health: round light (Ø≈24 px) → **rectangular health BAR** (`find_health_bars`,
  colour + `_health_fraction`); plate "Level N" ink ≈ bar height, **dark**
  UI-font text (Impress) read on the blackness map
* new: `TOTAL_GAGS_BOX` (sticky note), info-panel + run-dialog fractions

**Cross-resolution transfer only** — the two Realms widescreen examples
(`multicogs_multitoons_example.png`, `multitoons_example.png`, ~1950×1035,
renamed old `tt_realms_all_gags_buttons.png`). Their panels measure the same
~2.3 aspect, so the panel-relative **gag-grid** fractions still parse them
(`RealmsGridTransferTests` asserts phase + THROW/SQUIRT xp + counts). Their
cog lights, button layout, timer position and toon-panel geometry are
Realms-specific and are **no longer asserted** (retired).

**Font provenance**: `fonts/impress-bt.ttf` (toon UI) and
`fonts/vtRemingtonPortable.ttf` (suit font, extracted from the game's
phase_3.mf — see MEMORY notes in ttbot/perception/generate_nametags.py). Battle-UI digits and
the on-plate "Level N" are Impress BT (dark, blackness map). The info-panel
name/dept/"Level:" text is the suit font (Remington) — whole-word matched
against the `task_vocab` cog vocabulary; the higher-scoring reader wins the
"Level:" anchor.

## Known reading imperfections (accepted, documented)

* `own_laff` is only claimed when exactly one toon panel is visible; in
  multi-toon battles the reader cannot yet tell which panel is the own
  toon (party list is still complete).
* Low-res badge digits on coloured cells are ambiguous ('2' vs '4'); read
  by voting across white-core thresholds (`_read_badge_count`). Verified on
  the TTR shot (THROW 0/5/2, SQUIRT 0/0/2) but a single 800×600 example.

## TODO (ordered)

What is now **TTR-verified** on the reference set: gag-grid geometry + badge
counts + n/m XP, PASS/RUN buttons, sticky-note total gags, single-cog plate
(level + green + full health), the cog-info panel (name/level/dept/health +
close), the run-away dialog (detect + OK/Cancel), own laff, bottom-right
timer. Also verified live 2026-07-26: the **"Waiting for other Toons…" box**
(`reference_ui/combat/ttr_waiting_for_other_toons.png`). It is a red rounded
panel of nearly the gag panel's shade and aspect, so `find_panel` matches it;
`is_waiting_panel` tells them apart by the big white text box filling its
middle (largest near-white blob ≥ 10% of the panel — measured 39.7% on the
waiting box, ≤ 0.4% on every real gag panel), and `analyze` reports
`IN_BATTLE_WAITING` with no `panel_bbox`. **Multi-toon battles are the normal
case on a live street**: after you pick, the gag panel stays up for seconds
and is then replaced by this box while the other toons choose. Reading either
as CHOOSING made the controller decide its click had failed and re-click —
onto the box's BACK arrow, which cancels the pick. See also
`BattleMachine._round_clock_running`: the click-confirm retry is suppressed
while the round timer is confidently counting down.

Remaining gaps:

1. **Target-selection UI capture** — the post-gag cog-choice state (2+ cogs)
   has NO screenshot. `CombatActions.click_cog_target` is a clearly-marked
   UNVERIFIED stub and there is no vision hook. `ThrowSquirtPolicy` sidesteps
   this by running away from multi-cog battles; capture + calibrate to fight
   them. **The same missing capture blocks item 1b below**, which is the more
   valuable half.

1b. **In-battle identity confirmation → the task handler** (user-requested
   2026-07-27, FAILURE_MODES.md FM-20) — **the channel and the LEVEL half
   landed 2026-07-27; the NAME half still waits on the click.**

   What exists now: every resolved fight publishes a
   `battle_report.BattleReport` on `BattleHandler.last_battle_report`, carrying
   the levels the plates read and a `cog_names` tuple that is always `None`
   today. `task_executor._defeat_counts` runs it through
   `battle_report.hunt_verdict` against the plan's `HomeTarget`, so a cog
   **read** below the task's level floor no longer banks a defeat. Combat
   reports and the caller judges — `BattleHandler` learns nothing about tasks.
   The verdict is lenient (only evidence READ may reject), mirroring the homing
   lock, FM-18.

   The reader for the name **already exists and is TTR-verified**:
   `read_cog_info_panel` returns name / level / department / health off the
   top-right panel, snapped to the closed `task_vocab` vocabulary by whole-word
   suit-font template match. It is a much stronger identity source than the
   nametag classifier the homing path uses — rendered UI text at full size, not
   a 30 px world-space tag whose level digits sit at the noise floor
   (NAMETAG_YOLO.md). What is still missing around it:

   * **the click that raises the panel** — clicking the cog (nametag? model?
     status plate?) is unverified, and is exactly the capture item 1 needs;
     the panel's close button is already in the region map, so it can be
     opened and dismissed without disturbing the round;
   * **a hook in the battle loop** — read it at the first CHOOSING phase,
     before any gag click, while RUN is still an option. That timing is the
     remaining prize: with a name in hand the bot could RUN from a deliberate
     mismatch instead of spending gags on a cog that will not count.
   * ~~a structured verdict on the handler result~~ — **done**; filling
     `BattleReport.cog_names` is all the click has to do, and no call site
     changes.
2. ~~**Non-green health bars**~~ — **CONFIRMED AND FIXED 2026-07-27**, and it
   was not a cosmetic gap: it made the bot blind in every fight from round 2
   onward. `find_health_bars` gated the bar on the width of its *coloured
   fill*, and only a full-health bar's fill spans the whole bar — one hit takes
   a level-2 cog's 42×11 px green bar down to a 7×9 px red sliver, which failed
   both the width and the aspect gate. `read_cogs` then returned an **empty
   roster**, because the bar bbox is the loop's only entry point (level text,
   `plate_bbox` and health all derive from it). Downstream: `ThrowSquirtPolicy`
   returned `retry`, the controller burnt 8 grid-retry ticks and blind-replayed
   the previous gag — so no throw/squirt alternation, no level matching, a
   depleted cell clicked forever, and idle ticks toward the 60 s stall.
   The fill is now matched on the bar's invariant **height** and grown across
   the depleted remainder, so `find_health_bars` returns the WHOLE bar (fill +
   empty) and the plate geometry no longer moves as the cog is damaged.
   `health_fraction` comes from `_bar_fill_fraction` (coloured columns / bar
   width); `_health_fraction` is retained for `read_cog_info_panel`, whose
   `_find_bar_in` returns a fill-only bbox.
   Measured on `recordings/20260727-020833` (7 live battles): CHOOSING frames
   parsing a cog roster went **12% → 100% (650/650)**, with **zero** level-less
   or phantom entries, and false-cog rosters on 5,345 non-battle frames went
   **down** (9.07% → 8.01%). The yellow/orange/red hue bands themselves needed
   no change, and the fractions now land on exact game values: 0.17 for a
   level-2 cog after one Fruit Pie Slice (true 2/12), 0.24 for a level-3 (5/20),
   0.33 orange (4/12). Regression-tested in `DamagedHealthBarTests` off the
   golden frame (no recording needed) — including the phantom-second-cog guard,
   since an un-deduped hue sliver would make the policy RUN from a solo fight.
3. **2+ cog plate goldens** — the plate reader is written to scan 1–4
   horizontally-arranged bars, but every reference shows exactly one cog.
   No multi-cog plate golden exists (level ordering, left-to-right roster).
4. **Two-digit levels (10+)** and the **sad/exploded cog** state never appear
   in the set; `_parse_level` accepts 1–20 but only 2/3 are exercised.
5. **Reward screen** — the end-of-battle gag-XP screen is not detected as
   such; it is simply a state where the panel is covered (it lands over the
   bubble's x/y/z rows — `recordings/20260729-103054/rec_7562500.png`), so the
   coordinate-based exit correctly waits through it and only declares `exited`
   once the street (and its panel) return (see the controller
   section). It cost ~15 s of the 112 s FM-37 battle; the other 43 s were the
   exit rule, not this. Captured live 2026-07-26 as
   `reference_ui/combat/ttr_battle_reward_screen.png`; `analyze` reads it as
   NOT_IN_BATTLE (no red panel, no plate), which is the harmless outcome.
   (Note: during the run-away dialog the background cog plate is obscured, so
   `analyze` reports NOT_IN_BATTLE there too — the controller keys on
   `detect_run_confirmation` for that sub-state, not on phase.)
6. **Lure/trap state indicators** — lured/trapped cog markers are not read;
   policy cannot avoid double-luring.
7. **Own-toon panel identification** in multi-toon battles (own_laff).
8. **`active` (bright-blue cell) semantics** — on the TTR shot only THROW
   slot 1 (the cream pie) reads bright-blue while the level-matched SQUIRT
   gun does not; what the highlight actually means is unconfirmed. The field
   is informational; policy decisions use `clickable`/`count`, not `active`.
9. **Live-capture coverage pass per MILESTONE.md M5** — thresholds tuned on
   three 800×600 shots (geometry trusted); run the vision CLI on fresh live
   captures across the states above before trusting the loop unattended.

## Tests

`tests/test_combat.py` (96 tests): TTR gag-menu goldens (phase, panel bbox, track
unlock, THROW/SQUIRT xp + hand-verified counts + clickable + active, level-2
green cog + full health, own laff 20/20, PASS/RUN, timer 27, total gags
9/25); cog-plate reading through DAMAGE (`DamagedHealthBarTests`: the golden's bar
repainted to a known remaining fraction — cog still found, level still 2, bbox
still the whole bar, fraction tracks the fill, no phantom second cog);
cog-plate + cog-info-panel readers (name "Pencil Pusher", level 2,
Bossbot, close X); run-confirmation detect + OK/Cancel with sticky-note
false-positive guards; sticky-note totals; Realms cross-resolution grid
transfer; phase detection (plates-without-panel, empty scene); actions
geometry + run-away flow + info-panel open/close (all dry-run); `SimpleTTCPolicy`
and `ThrowSquirtPolicy` unit tests on synthetic states (incl. throw↔squirt
alternation across rounds, parity surviving a retry round, closest-level
fallback, and retry-not-silent-PASS); controller scripted phase sequences
(agreement, flicker rejection, low-timer override, one-action-per-phase,
escape, stall guard) plus the coordinate-based exit (consecutive-read
debounce, no-exit-while-unreadable, debug-sink snapshot) and the
unreadable-grid retry → best-guess path.
`tests/test_battle_handler.py` (31 tests) additionally covers the coords-probe exit
confirmation and the published `BattleDebugState`.

Run: `.\venv\Scripts\python.exe -m unittest test_combat`
