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
depleted. Mapping is `slot = cog_level + level_slot_offset` (default `-1`, i.e.
column N-1 for a level-N cog, since column index k is gag level k+1) with the
offset a constructor parameter.

**The level match outranks the track preference** (2026-08-07). The round used
to take the first track of `_round_order` holding anything and then search that
track alone for the nearest column — so a THROW round against a level-2 cog
with no level-2 throw threw a level-3 one while a level-2 SQUIRT sat unused.
`_best_gag` now ranks every clickable slot of **both** tracks by

    (distance from the matched column, track preference, -slot)

instead of the first two the other way round. A gag of the wrong level is the
wrong damage on every round it is used; the alternation's only job is spending
the two tracks evenly, so the alternation is the cheaper thing to bend. With
both tracks stocked at the right level the desired track still wins on the
second key, so an ordinary fight is unchanged — and the two deviations report
themselves differently in `fallback_reason` (`SQUIRT unavailable this round`
against `SQUIRT has no level-2 gag; THROW[1] matches the cog`), because they
want different fixes when you read them in a log. Alternation parity lives on the policy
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

## Battle UI v2 (`--battle-ui v2`, 2026-08-06)

**THE DEFAULT since 2026-08-07**, on the user's live runs.
`combat_controller.DEFAULT_BATTLE_UI` is the one place it is spelled;
`--battle-ui v1` restores everything described above, which is the stack every
recording on disk was made with. v2 is the same stack with four things added,
all of which hang off one capture that did not exist until now.

Note for anyone reading the tests: the round loop (phase agreement, the
click-confirm retry, grid-retry → best-guess, the empty-bag exit) is shared by
both stacks and its tests in `test_combat.py` pin `battle_ui="v1"` explicitly.
Not laziness — those fixtures script a vision that emits no v2 state, so a v2
machine would run the identity pass over fake plates whose info panel never
opens, and what they measure would quietly become "how long does identity take
to give up". v2's own loop is `tests/test_battle_ui_v2.py`.

**The capture is `reference_ui/combat/2_cogs/`** — six live 800x600 frames of a
two-cog Punchline Place battle, two of which show the post-gag **"WHICH COG?"
target-selection panel**. That is TODO 1 below, which had blocked multi-cog
fighting *and* TODO 1b (cog names) since the module was written, and it is now
closed. The set also supplies the first multi-cog plate goldens (TODO 3): the
existing reader parses them correctly with no change — `L2 green 98%` beside
`L1 orange 36%`, and a second frame reading `L3 / L3`.

### 1. Target selection — `combat_vision.detect_target_selection`

After a single-target gag is picked with 2+ cogs up, the gag panel is replaced
by a red panel carrying **one orange button per cog** in a horizontal row, a
blue BACK arrow at its left and a yellow "WHICH COG?" caption.
`TargetSelection` reports the buttons **sorted left to right**, which is the
same order `read_cogs` returns the roster in, so **button i selects roster cog
i** — that ordering is the entire contract and `CombatActions.click_target_button`
does nothing but honour it.

What is detected is the **buttons, not the panel**, for two reasons. The buttons
are what has to be clicked, so finding them *is* the answer. And the panel is
not distinctive: it measures aspect **2.93** against the gag panel's 2.13, i.e.
just outside `find_panel`'s 1.9–2.9 band, so keying on it would be keying on a
boundary.

The button's signature is **an orange box CONTAINING a blue arrow**, and both
halves are load-bearing. The panel's own BACK arrow is the same blue and
*cancels the pick*, and it is rejected only because no orange box surrounds it;
orange alone is the gag pie, the alarm clock and every sunlit wall on the
street. Measured on the capture the two real buttons are `(296,231,78,40)` and
`(426,231,77,40)` — aspect 1.95, fill 0.65 — while every other orange blob in
that frame is either near-square (the pie 0.98, the clock 0.88) or a scenery
sliver with fill under 0.05. A one-row filter (`_target_row`, the same rule and
the same reason as `_one_plate_row`) drops anything that is not in the button
line.

`analyze(..., detect_targets=True)` reports phase `CHOOSING_TARGET` and **no
gag grid** for such a frame — reading one as CHOOSING is how the controller
decides its click failed and re-clicks, which here would land on BACK and cancel
the pick (the same shape of bug `is_waiting_panel` exists to prevent). v1 never
asks, so v1 is bit-identical.

#### A GROUP gag skips this panel, and which gags those are is not a track

A group gag hits the whole roster, so TTR has nothing to ask and draws no panel.
Getting this wrong costs a round in both directions: claim a group gag is
single-target and `_target_step` waits for a panel that never comes; claim a
single-target one is a group gag and the panel comes up unanswered.

**It is a property of the GAG, not of the track** — every track except SOUND and
TOON-UP mixes the two — so `combat_policy` transcribes the game's own table
rather than reasoning about it. Source: open-toontown
`toontown/toonbase/ToontownBattleGlobals.py` (the repository
`tools/building_names.py` already takes the building titles from):

```python
def isGroup(track, level):
    return AvPropTargetCat[AvPropTarget[track]][level]
```

`_AV_PROP_TARGET` / `_AV_PROP_TARGET_CAT` are copied verbatim and
`is_group_gag` is a literal transliteration, so it can be diffed against the
source instead of re-derived. Per track, columns 0–6 (= gag levels 1–7):

| track | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| TOON-UP | S | G | S | G | S | G | G |
| TRAP | S | S | S | S | S | S | **G** (Railroad) |
| LURE | S | G | S | G | S | G | G |
| **SOUND** | **G** | **G** | **G** | **G** | **G** | **G** | **G** |
| THROW | S | S | S | S | S | S | **G** (Wedding Cake) |
| SQUIRT | S | S | S | S | S | S | **G** (Geyser) |
| DROP | S | S | S | S | S | S | **G** (Toontanic) |

`needs_cog_target(track, slot)` is the one question the controller and every
policy asks; both shipped policies null `CombatAction.target` on it. An unknown
track/slot answers "needs a target", which is the recoverable direction — a
panel that does come up gets answered, where the other way round loses the round
to the timer. `SINGLE_TARGET_TRACKS` is kept as published surface but is
superseded: it is right for THROW/SQUIRT columns 0–5, which is every gag the
shipped policies attack with, and wrong for the level-7 column of all four of
its tracks and for four of LURE's seven.

TOON-UP is the odd one: its single-target levels raise a *"which TOON?"* panel,
which nothing here reads, so `needs_cog_target` answers False for the whole
track and a policy picking a single-target toon-up in a multi-toon battle is on
its own.

**If the panel comes up anyway, the round is not thrown away.** `_target_step`
distinguishes "no gag of ours is pending" (→ BACK, which is the stray-panel
case) from "a gag is pending that asked for no target" (→ aim at cog 0). The
gag is already committed by the time this panel exists, so BACK would put it
back in the bag and lose the round; any live cog spends it. Reaching that branch
means `needs_cog_target` disagreed with the game about a gag, so it logs saying
exactly that.

### 2. Hit points — `combat_vision.cog_hit_points`

`max_hp = (level + 1) * (level + 2)` (Toontown's own table: 6 / 12 / 20 / 30 /
42 …), and `CogState.hp = max(1, round(max_hp * health_fraction))`. Nothing on
screen prints a cog's hit points, so this plus the bar's fill is the only way to
turn "the bar is a third full" into "4 hp left", which is what a policy needs to
know whether one more gag finishes a cog.

The floor at 1 is deliberate: **a plate on screen is a cog that is alive**,
whatever a 2-px fill rounds to at level 3, so this field never says "dead".
Defeat is the plate *vanishing*, and that is judged one layer up.

### 3. The roster — `ttbot/combat/cog_roster.py` (pure, stdlib-only)

One `CogRoster` per battle, fed every frame that parsed a roster. Three rules,
each of which is a bug it prevents:

* **Identity is the position in the ROW, matched — not the index.** A surviving
  cog's index SHIFTS the moment one beside it dies (index 1 of round 4 is index
  2 of round 3), so a tally keyed on the raw index counts one cog twice and
  loses another. What does not change is the left-to-right ORDER, so each
  observation is aligned to the tracked roster as a **monotone assignment**
  (`align`, a Needleman-Wunsch over two ≤4-length sequences) scored on name,
  level, hit points and bar position. A cog dying in the middle costs one gap
  instead of relabelling everything after it. A bar that came back *fuller* is
  scored against the match, because cogs do not heal — that is what a
  left-shift looks like.
* **Because the alignment is monotone, `CogRoster.alive` must be in SCREEN
  order, not insertion order** (fixed 2026-08-07, found by tracing a
  cog-joins-mid-battle scenario). `_adopt` appends, so the two orders agree only
  until a cog JOINS on the **left** of one already tracked — after which they
  disagree for the rest of the fight, every frame adopts a fresh duplicate of
  the joiner, and each previous duplicate goes missing and is banked. Measured
  on a two-cog fight whose joiner arrived from the left: **13 tracked cogs and
  13 defeats**, a six-fold inflation of the hunt tally. `alive` now sorts on
  `bar_x`.
  **A joining cog always arrives on the LEFT** (user, 2026-08-07), so this is
  the hot path for every reinforced fight and the joiner-on-the-right case —
  the one that happened to work — is the one that never occurs. Which is
  exactly why it needed a test per side rather than one.

  **The same fact broke `MultiCogPolicy(focus=LEFT)`'s premise — now fixed with
  a target LOCK.** LEFT was chosen because "the leftmost living cog" names the
  *same* cog every round with nothing else read: true while the only way the
  roster changes is a death, false once every joiner arrives on the left.
  Simulated over a bloodsucker taken to 70% before a cold caller joins:

  | round | roster (left → right) | before | after |
  |---|---|---|---|
  | 1 | Bloodsucker 56/56 | — | — |
  | 2 | **Cold Caller 12/12**, Bloodsucker 39/56 | Cold Caller | **Bloodsucker** |
  | 3 | **Cold Caller 12/12**, Bloodsucker 22/56 | Cold Caller | **Bloodsucker** |

  The default was abandoning a half-killed cog for a fresh one the moment
  reinforcements arrived — precisely the damage-spreading LEFT exists to avoid.
  The policy now locks onto a `cog_roster` **key** (`CogState.roster_key`,
  stamped by `annotate` whenever the roster knows a cog, name or no name) rather
  than a roster **index**, since the index is exactly what a joiner shifts, and
  holds it until that cog is gone from the roster. `focus` therefore decides the
  opening target and each re-target after a kill, not every round — which is
  what makes `WEAKEST`/`STRONGEST` worth trying, since they no longer flip the
  aim as two bars cross. `lock_target=False` restores the old per-round choice,
  and a frame with no key (v1, or one the roster did not annotate) falls back to
  plain `focus` rather than pretending to hold a lock it has no identity for.
* **A cog is defeated by VANISHING**, and only after `DEFEAT_AFTER` (2)
  consecutive roster-bearing observations. One miss is a camera swing.
* **An EMPTY read is ignored outright.** The plates are world-attached and leave
  the frame together during every attack movie; counting that as a wipe is the
  obvious bug.

`finish(won=True)` banks the survivors, because a Toontown battle ends when its
last cog is gone and the killing blow's movie hides the plates — so the last cog
is never *observed* to vanish. **The machine deliberately does not call it**: a
successful RUN reports `exited` exactly like a win, and only
`battle_report.report_from_summary` knows `ran_away`. It is closed there and
nowhere else.

### 4. Identity — the info-panel click, at last wired in

`read_cog_info_panel` has been TTR-verified since 2026-07-24; what never existed
was anything to *open* it. `BattleMachine._identity_step` clicks a cog's plate on
one tick and reads (and dismisses) the panel on the next — two ticks per cog,
never a blocking wait, so the mission loop keeps running at 30 fps through it.
Once per cog, not once per round: names do not change, and `identity_attempts`
bounds an unreadable plate to `identity_attempts` (2) tries and then leaves it
alone. **The roster is not fed while a panel is open** — it is drawn over the
top right, where a fourth cog's plate sits, and two frames of that in a row
would bank a defeat for a living cog.

**Naming cogs must never cost the round, and it is bounded twice** because the
two guards fail in different conditions. `identity_min_timer` (14 s) abandons
the pass once the round clock is confidently that low — the good guard, and the
one that matters in a real fight. But it can only fire while the timer is
*readable*, and with an unreadable clock plus a plate click that raises nothing,
each attempt costs `identity_timeout_s` and four cogs at two attempts is 12 s of
a ~28 s round with nothing stopping it. `identity_budget_s` (8 s) is a hard
wall-clock ceiling on the whole fight's identity work, needing nothing off the
screen. Live the entire pass cost ~1.6 s for two cogs, so neither fires on a
working panel.

**The plate click itself was the guess it always was, and it works** — live
2026-08-06 it raised the panel on the first try for both cogs. Nothing depends
on it either way: a cog that will not name is fought unnamed.

### What v2 changes downstream

* `combat_policy.MultiCogPolicy` — `ThrowSquirtPolicy` with two methods
  overridden (`_refuse_roster`, `_pick_target`, both extracted from `choose` for
  this and both keeping the v1 bodies). It **fights** a 2+ cog roster and names
  a target. Everything else is inherited unchanged: throw/squirt alternation
  with commit-on-confirm parity (FM-13), level-matched columns (matched to the
  TARGET's level), the low-laff and empty-bag exits, retry-never-a-silent-PASS.
  `focus=` picks `left` (default) / `right` / `weakest` / `strongest`.
  **Left, not weakest**, because it is the only choice that names the same cog
  every round with nothing else read — the roster is ordered, a dead cog is
  removed, survivors keep their order — and killing cogs one at a time is what
  removes attackers fastest. Aiming at the lowest health makes the target flip
  as two bars cross, which spreads damage and finishes nothing.
* **The commit gate moved from `CHOOSING` to `DECIDING_PHASES`.** BACK on the
  target panel puts the gag back in the bag, so billing on the
  CHOOSING → CHOOSING_TARGET edge would charge for a gag that may never be spent
  and advance the parity for a round that never happened — FM-13's shape, one
  step later.
* **The target is clicked from `_target_step`, not from `_execute`.** The panel
  does not exist at the moment the gag is clicked; it is the game's *response*
  to that click. A target whose button is gone (the cog died to another toon's
  gag between the two clicks) falls back to the last live button rather than
  losing the round to the timer.
* `BattleReport.cogs_defeated` — every cog this fight killed, with level, name
  and department. `hunt_verdict` judges each on its own and returns
  `count`, so `task_executor` banks `+2` for a fight that finished two cogs.
  The branch is taken on **`roster_tracked`, not on the list being non-empty**,
  and that is FM-81's last mile: a *tracked* fight that killed nothing means
  **zero**, where falling through to the legacy path would bank the phantom
  re-entry's defeat after all. **A v1 report is untracked and `count` is 1**,
  exactly as before.
* `BattleHandler._start_attempt` now **resets the policy** at the top. It never
  had to before: the defaults are constructed right there, so every attempt got
  a fresh one. An injected policy (`--battle-focus`) is one object for the whole
  run, and without this its per-battle state — the throw/squirt parity, the
  low-laff and empty-bag streaks — accumulates, so two unreadable-bag frames in
  one fight plus one in the next would add up to a RUN.
* **The dashboard's battle panel is the whole of what v2 knows**, because the
  alternative is reading it off the console. Per cog: level, **name and
  department** off the info panel, a **health bar in the game's own colour**
  with `hp/max_hp` beside it, a `>` on the cog the round is aimed at (held until
  it falls) and a `+` on one that **walked in** rather than starting the fight.
  Below them, a `DOWN:` line naming every cog this fight has killed and *why*
  (`plate gone` = seen to vanish, `battle ended` = survivor of a win), plus an
  amber note while an identity read is in flight or the "WHICH COG?" panel is
  up with its button count. The title reads `BATTLE v2` whenever a roster is
  being tracked, so which stack is driving is visible rather than inferred.
  Every field is read with `getattr` and absent under v1, where the panel
  degrades to exactly the level + health-colour rows it always showed.
* **Telemetry: one `cog_seen` row per cog the fight meets**, drained into the
  flight recording as they turn up rather than at the end —
  `{"event": "present"|"joined", key, level, name, index, hp, max_hp, at}`. A
  mid-fight join is only reconstructible from here: the roster the report
  carries is the END state, where a cog that walked in and a cog that was always
  there look identical. The console says the same thing live
  (`combat: a cog JOINED the fight at roster slot 0 -- ...`, with the roster
  after it), because a join is what renumbers every slot and so is the first
  thing to check when a tally looks wrong.

### Tests

`tests/test_battle_ui_v2.py` (46): the detector on both goldens (two buttons,
ordered, points inside their own boxes, BACK left of them) and abstaining on
every other combat reference; the phase only appearing when asked; the hit-point
table and the 1-hp floor; `align` on a middle death, a joiner and a fuller bar;
the roster ignoring empty reads, needing the streak, and banking survivors only
on a win; `MultiCogPolicy`'s four focus modes and its inherited exits;
`hunt_verdict` counting per cog with the v1 fallback at 1; and the controller
doing gag-then-target, clicking the target once, not billing the gag until the
cog is picked, backing out of a stray panel, and never entering the target state
under v1.

### Live, 2026-08-06 — the whole chain ran, and the run found two bugs

First watched run: `--battle-ui v2 --input-backend posted` on an injected
generic cog hunt on Punchline Place (`scenarios/inject_battle_v2_cogs.json`).

**Everything the feature adds worked, including the one click no capture could
confirm.** A real two-cog fight, end to end, out of the run's own log:

```
click cog face (open info panel) at screen=(327,136)
combat: cog 0 is Cold Caller (Sellbot)
click info panel close X at screen=(800,285)
click cog face (open info panel) at screen=(479,136)
combat: cog 1 is Short Change (Cashbot)
combat: round 1: gag THROW[1] -> cog 0
click gag THROW[1] at screen=(272,375)
click target cog 0 at screen=(346,297)
```

So the **plate click does raise the info panel** (TODO 1b's missing half), the
suit-font name reader works on it live, the **target panel is detected and its
button lands** — frame (335,252) is the left button's exact centre on
`recordings/20260806-233809-flight/rec_198185953.jpg` — and a cog seen to
vanish was tallied (`combat: cogs down this fight -- a cog (L2)`). Cost did not
surface: 26.7–28.9 fps against the 30 cap with `bot` 7.6–10.4 ms, the same band
the shipped stack runs in; the identity pass costs two ticks per cog, once.

**Bug 1 — a lone button is not this panel.** Over the run's 832 recorded frames
`detect_target_selection` fired 12 times: the 5 real ones all carried **two**
buttons at `(296,231,78,42)`/`(426,231,78,42)`, the reference geometry to the
pixel, and all 7 false ones were **singletons** scattered anywhere in the frame
(and the bot dutifully clicked BACK at (81,435) on three of them). The panel
exists to disambiguate *between* cogs and TTR does not raise it for one, so
`TARGET_MIN_BUTTONS` is 2. This mattered more than a stray click: `analyze`
checks this panel *above* the gag-panel branch, so a phantom button hides the
grid and the machine waits for a target nobody asked for — and two of the seven
frames did have a red panel underneath.

**Measured at scale, and two buttons alone are not enough.** Swept over **all
188 645 recorded frames** — none of which any bot could have reached the real
panel in, since v1 runs from every multi-cog battle, so *every* positive is
false:

| gate | positives | of frames |
|---|---|---|
| orange box + blue arrow, one row | 9 039 | 4.79% |
| + `TARGET_MIN_BUTTONS` 2 | 44 | 0.023% |
| + `TARGET_SIZE_AGREEMENT` on w **and** h | 19 | 0.010% |
| + `_row_is_a_hud_block` | **0** | **0%** |

Size agreement is on both dimensions because one survivor measured 88x36 beside
94x59. The last gate is the FM-68 lesson applied to this widget: the row is a
**centred HUD block**, and *where* is what scenery cannot fake — every one of
those 19 was a pair hard against a frame edge, down in the bottom strip, or
spanning the whole screen, while the real row is centred to within 0.0006 of
frame width, sits at 0.385 of frame height and spans 0.26 of it
(`TARGET_ROW_CENTRE_MAX` / `TARGET_ROW_BAND` / `TARGET_ROW_SPAN_MAX`). The two
real capture frames and the live run's five still detect unchanged.

**Bug 2 — the runner re-enters a finished fight, and every echo banked a full
roster.** The event log is unambiguous:

```
BATTLE -> ACQUIRING  battle won (rounds=1 | levels=2,2 | actions=gag THROW[1])
ACQUIRING -> BATTLE  battle signal confirmed
BATTLE -> ACQUIRING  battle won (rounds=0 | levels=2,2 | no legible gag panel)
ACQUIRING -> BATTLE  battle signal confirmed
BATTLE -> ACQUIRING  battle won (rounds=0 | levels=2,2 | no legible gag panel)
```

The battle UI stays on screen for a beat after a win, so the runner's battle
signal fires again from ACQUIRING and the *same* fight is entered two or three
more times, each echo reporting the identical roster. Eight defeats were banked
for two fights.

**This is not a v2 bug** — v1 banks one phantom defeat per echo the same way,
and only the per-cog tally made it legible. **It is still open, and it is the
most valuable thing this run found**; see FAILURE_MODES.md. What v2 does about
its own tally is `CogRoster.fought`: survivors are banked on `finish(won=True)`
only if our toon was ever offered a **turn**. Deliberately not `rounds > 0`,
which FM-68 rejected for a good reason — a real fight another toon finishes
while ours is choosing acts in no round at all, but that toon *did* have a panel
in front of it. Every echo logged "no legible gag panel in the battle".

A turn means a **gag GRID, not a red rectangle**: FM-68's orange façade matched
`find_panel`, and `read_grid` hands back its seven `TrackState`s for any bbox
you give it, so the panel bbox is geometry rather than evidence — but a track
only reads `unlocked` off real occupancy plus a real XP bar, which a wall does
not have. The flag is sticky across the fight, so one good frame out of the many
a fight gives is enough, and a fight whose grid never parses at all is exactly
the one that must not bank a roster.

The roster also only *observes* frames carrying battle UI the plates are not
part of, because `read_cogs` false-positives a roster on ~8% of ordinary street
frames and a roster fed those would tally defeats for scenery.

### Live checklist — what is still unrun

The verification run for the fixes above **did not happen, and the reason was
the game**: three further runs (two on Punchline Place, one on Loopy Lane) drove
for ~40 minutes with `threat=0.00` on every single driving tick and not one cog
on screen, and the client then put up *"The server appears to be temporarily
unavailable, still trying…"*. The district had been emptying the whole time.
Same ending as the `--coord-detector v2` session — check the game screen before
reading a quiet run as a bot failure. So:

1. ~~Does the plate click raise the info panel?~~ **Yes**, 2026-08-06.
2. ~~Does the target button land?~~ **Yes**, 2026-08-06.
3. **Does the tally now match what died on screen?** The `fought` /
   `roster_tracked` gates are unit-tested against the exact recorded shape but
   have not seen a live fight. Before them it was 8 defeats for 2 fights;
   the check is that a lap of `scenarios/inject_battle_v2_cogs.json` banks one
   defeat per cog that actually goes down. **This is the first thing to run.**
4. **Three and four cogs.** Everything here is written for 1–4 and has been seen
   with 2.
5. **A cog dying mid-fight in a 3+ roster** — the `align` monotone-assignment
   path is the part with no live exercise at all; the two-cog fights ended
   before anyone in them died separately.
6. **The identity pass under time pressure** — `identity_min_timer` (14 s)
   abandons it so a plate that will not open cannot cost the round. Unexercised:
   every live plate click so far raised its panel first try.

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

**Cross-resolution transfer — RETIRED 2026-08-07, captures and tests removed.**
The three Realms widescreen images (`multicogs_multitoons_example.png`,
`multitoons_example.png`, `tt_realms_all_gags_buttons.png`) and
`RealmsGridTransferTests` are gone. Everything about them except the
panel-relative gag-grid fractions had already been retired as Realms-specific —
cog lights, button layout, timer position, toon-panel geometry — and the TTR
captures exercise those fractions at the resolution the bot actually runs at.
What is genuinely lost is the only ~1950×1035 sample in the tree, so the
grid fractions are no longer checked at any resolution but 800×600; if a
widescreen regression is ever suspected, that is the gap.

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

1. ~~**Target-selection UI capture**~~ — **CAPTURED AND CALIBRATED 2026-08-06**,
   see "Battle UI v2" above. `reference_ui/combat/2_cogs/` holds two frames of
   the "WHICH COG?" panel; `combat_vision.detect_target_selection` reads its
   buttons and `CombatActions.click_target_button` clicks them, so
   `MultiCogPolicy` fights multi-cog battles instead of fleeing.
   `click_cog_target` survives only as the unreached pre-v2 guess.
   **Not live-verified**: `--battle-ui v2` is off by default until it has a
   watched run.

1b. **In-battle identity confirmation → the task handler** (user-requested
   2026-07-27, FAILURE_MODES.md FM-20) — **the channel and the LEVEL half
   landed 2026-07-27; the NAME half is WIRED as of 2026-08-06 under
   `--battle-ui v2` (`BattleMachine._identity_step` → `CogRoster.note_identity`
   → `BattleReport.cog_names`/`cogs_defeated`) and is the one part of v2 that
   no capture confirms — the plate CLICK that raises the panel is still the
   guess it always was, and the first live run is what settles it.** The text
   below describes the pre-v2 state.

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
3. ~~**2+ cog plate goldens**~~ — **SUPPLIED 2026-08-06**,
   `reference_ui/combat/2_cogs/`: two cogs at `L2 green 98%` / `L1 orange 36%`
   and a second battle at `L3 / L3`, both read correctly by the existing plate
   scanner with no change. Three- and four-cog goldens are still missing.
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
