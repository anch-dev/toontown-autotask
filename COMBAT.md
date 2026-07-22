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

### combat_vision.py — frame → `BattleState`

Phase detection:

* `CHOOSING` — the red gag panel is on screen (red mask, largest component,
  aspect 1.9–2.9, width ≥ 0.35 frame).
* `IN_BATTLE_WAITING` — no panel but cog status plates are visible
  (health-light blob + "Level" word confirmation below it).
* `NOT_IN_BATTLE` — neither.

`BattleState` fields: `phase`, `panel_bbox`, `tracks` (7 × `TrackState`:
`unlocked`, `xp` (n, m), `xp_to_go`, 7 × `SlotState`: `occupied`, `count`,
`clickable`, `active` (bright-blue cell), per-slot `confidence`), `cogs`
(`CogState`: roster `index`, `level` + confidence, `health_color`,
`plate_bbox`, `light_center`), `own_laff` (n, m) + confidence, `party_laff`
list, `buttons` (`fire_visible/fire_active/pass/run/sos`), `timer_seconds`
+ confidence.

Text reading is LOCAL and closed-vocabulary (digits, `/`, the words
"Level" / "to Go!"), template-matched against glyphs rendered from the
game's own fonts (`fonts/impress-bt.ttf` for the toon UI,
`fonts/vtRemingtonPortable.ttf` for the suit-font plate text), following
the render-hi-res-then-downscale convention of `generate_nametags.py`.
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

### combat_actions.py — region map + clicks

All click targets stored as fractions (gag cells and FIRE/PASS/RUN/SOS
relative to the panel bbox; the rest relative to the frame), calibrated
from the accurate 800×600 shot. `CombatActions(frame_size, offset,
panel_bbox, dry_run)`; `from_capture(capture)` reads size/offset from
`DXCamCapture`. `dry_run=True` logs `[dry-run] click ...` instead of
touching pyautogui (which is imported lazily, only on a real click).
`set_panel_bbox()` lets the controller adopt the detected panel each round.

### combat_policy.py — the strategy plug-in contract

```python
class CombatPolicy:
    def choose(self, state: BattleState) -> CombatAction: ...
```

**This is the interface a future combat engine implements.** One call per
CHOOSING phase; must be a pure decision (no clicking/sleeping/capturing)
so it unit-tests on synthetic states and swaps freely.
`CombatAction(kind="gag"|"pass"|"run"|"sos", track, slot, target)`.

`SimpleTTCPolicy` (shipped placeholder): highest-damage clickable THROW or
SQUIRT gag on the lowest-health cog (health light → level → roster order);
TOON-UP when own laff < 50% of max and other toons are present; PASS
otherwise. Deliberately dumb and readable.

### combat_controller.py — the loop

`run_battle(capture, policy, actions=None, *, dry_run=True, ...)`:

* `PhaseTracker` requires 2 (configurable) consecutive identical phase
  reads before acting — single-frame flickers are ignored.
* Timer-aware: if the turn clock is readable (confidence ≥ 0.6) and ≤ 6 s,
  it acts on the current read without waiting for agreement.
* One action per CHOOSING phase; waits for the phase to leave CHOOSING
  before re-arming.
* Battle exit = NOT_IN_BATTLE stable for 2 s → `BattleSummary(rounds,
  actions, outcome, last_state)`. Outcomes: `exited`, `escape`,
  `max-rounds`, `stalled` (watchdog on no phase progress).
* Escape emergency stop via `street_runtime.escape_pressed` (lazily
  imported; injectable for tests).

CLI: `.\venv\Scripts\python.exe combat_controller.py [--live]`
(dry-run by default).

## Calibration provenance

**Calibration-grade** — `reference_ui/combat/accurate_screenshot_all_gags_buttons.png`
(800×600, user-confirmed pixel-accurate). Source of ALL stored geometry:

* panel bbox (94, 144, 615, 259) → `EXPECTED_PANEL_FRAC`
* gag grid: columns x = 207 + 48.5k (w 44), rows y = 161 + 32.33r (h 29)
  → `GRID_*`, `CELL_*` as panel fractions (grid overlay visually verified)
* buttons FIRE (574,321,47,28), PASS (636,321), RUN (574,364), SOS (636,364)
* text ink heights (badge ≈ 9.5 px, XP ≈ 9 px, laff ≈ 12 px, timer ≈ 26 px
  at 800×600, stored as fractions)
* health-light diameter ≈ 24 px; plate "Level" ink ≈ 0.5 × light diameter

**Structure-only** — the two widescreen examples
(`multicogs_multitoons_example.png`, `multitoons_example.png`, ~1950×1035,
video-compressed). Used to *verify the fractions transfer* (their panels
measure the same 2.36 aspect; the same panel-relative grid/buttons/label
constants parse them correctly) and to develop multi-cog / multi-toon /
locked-track / greyed-FIRE / 0-count handling. Any constant that exists
*only* because of these images (dark bold plate text, dim badge digits) is
treated as a fallback path, not primary calibration.

**Font provenance**: `fonts/impress-bt.ttf` (toon UI) and
`fonts/vtRemingtonPortable.ttf` (suit font, extracted from the game's
phase_3.mf — see MEMORY notes in generate_nametags.py). Empirically the
battle UI digits are Impress BT ("137/137" whole-string score 0.83 vs 0.25
for Remington); the 800×600 plate "Level N" is Remington white-outline
(0.66 vs 0.50), while the widescreen plates use dark bold UI-font text —
both paths implemented, the higher "Level" word score wins.

## Known reading imperfections (accepted, documented)

* "N to Go!" *values* at 800×600 are 9 px on colored bars: SOUND reads
  100 instead of 500 and LURE returns None on the accurate shot (the
  ink-extent gate rejects partial reads it can detect). Unlock state and
  n/m progress values — the fields decisions depend on — are unaffected.
* `own_laff` is only claimed when exactly one toon panel is visible; in
  multi-toon battles the reader cannot yet tell which panel is the own
  toon (party list is still complete).

## TODO (ordered)

1. **Target-selection UI capture** — the post-gag cog-choice state has NO
   screenshot. `CombatActions.click_cog_target` is a clearly-marked
   UNVERIFIED stub (assumes clicking the plate/cog selects it) and a
   vision hook is absent entirely. Capture the state, calibrate, verify.
2. **Health-light semantics verification** — hue bands green/yellow/
   orange/red are encoded from standard Toontown behavior but only GREEN
   appears in the reference set; verify thresholds and the blink states on
   live TTR (`HEALTH_HUE_BANDS`, marked VERIFY-ON-TTR).
3. **Plate rendering on live TTR** — the two reference styles differ
   (white Remington vs dark bold UI font); confirm which the current
   client uses and whether the dual-path can be simplified. Two-digit
   levels (10+) never appear in the reference set.
4. **Lure/trap state indicators** — lured/trapped cog markers are not
   read at all; policy cannot avoid double-luring.
5. **Reward screen** — the end-of-battle gag-XP screen is not detected;
   battle exit is inferred from NOT_IN_BATTLE stability only.
6. **Own-toon panel identification** in multi-toon battles (own_laff).
7. **TTR re-verification per MILESTONE.md M5** — all thresholds tuned on
   3 screenshots; run the vision CLI on fresh live captures (including
   yellow/orange/red lights, sad cogs, SOS/fire states) before trusting
   the loop unattended.
8. Turn-timer font is assumed Impress BT (reads 22/19 correctly on the
   references); verify across all values on live captures.

## Tests

`test_combat.py` (56 tests, part of the 202-test repo suite):
vision against all three reference images with hand-verified ground truth
(every one of the 49 badge counts on the accurate shot was zoom-verified),
synthetic phase tests (plates without panel, empty scene), grid-geometry
tests (every click point inside the panel, its row band, and — for the
known-blue cells — on actually-blue pixels), dry-run click logging,
policy unit tests on synthetic states, and controller tests with scripted
phase sequences (agreement, flicker rejection, low-timer override,
one-action-per-phase, escape, stall guard).

Run: `.\venv\Scripts\python.exe -m unittest test_combat`
