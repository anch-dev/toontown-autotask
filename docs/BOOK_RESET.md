# Shticker-book primitive (`ttbot/recovery/book_reset.py`)

One robust vision-driven flow that does double duty:

1. **Universal reset** — the terminal escalation for every recovery failure:
   open the Shticker book → map page → click **Back to Playground** → confirm
   the zone teleport blackout.
2. **Location sensor** — ground truth for lost-position recovery: open the
   book → map page → read the "You are in: `<playground>` / `<street>`" text,
   then close the book without teleporting.

Everything is read off the screen and driven by synthetic clicks. Nothing
heavy is imported at module load — PaddleOCR (location text) and pyautogui
(real clicks) are both lazy, so `import book_reset` never pulls
paddle/torch/cv2/pyautogui into the process.

## Flow

```
detect_book_state(frame)          # open? which page?
  ├─ open_book()                  # dismiss Settings if up → confirm the book
  │                               # icon in the corner → click it, verify open
  ├─ goto_map_page()              # click the 3rd page-tab, verify map page
  ├─ read_location(frame)         # OCR "You are in:" → (playground, street)
  ├─ needs_go_home_first()        # is the Back-to-Playground button DRAWN?
  ├─ click_go_home()              # click button, verify black-screen teleport
  ├─ wait_for_zone_loaded()       # blackout cleared: the estate has drawn
  ├─ click_back_to_playground()   # click button, verify black-screen teleport
  └─ close_book()                 # click toggle again, verify closed

run_book_reset()        = open → map → read → [Go Home → map] → Back to Playground
read_location_via_book() = open → map → read → close   (no teleport)
```

Each action verifies the expected screen state via the detectors, with
retries and a per-step timeout (`step_timeout`, `poll_interval`, `retries`).
`BookResetActions` is fully dependency-injected (`capture_fn`, `click_fn`,
`ocr`, `sleep_fn`, `time_fn`) and `dry_run`-able, mirroring
`ttbot/combat/combat_actions.py`.

### The Options phone in the book's corner: never click it (FM-43, 2026-08-01)

The toon's Options phone is always on screen, hanging in the right-edge icon
column; whenever the game will **not serve the book** — a battle forming
around the toon, the reward screen, an NPC conversation, a door transition —
the book icon is hidden and the phone slides down into the book's corner
slot, exactly where `BOOK_TOGGLE_FRAC` clicks. Live 2026-07-31 a stall-fired
reset during a forming street battle clicked it and parked the run on the
Gameplay settings page (`recordings/20260731-183120`, ~t 22 393–22 408 s;
FAILURE_MODES.md FM-43 has the full chain).

The guard grew up in two stages, and the current rule is the second one.

**Stage 1 (2026-08-01), the negative rule**: the phone is **template-matched**
(`detect_options_icon` / `options_icon_score`): the phone icon
(`reference_ui/return_to_pg/options_phone_icon.png`, cropped from
`battle_wait_options_in_corner.png`, the failure recording's own frame) is
matched inside `OPTIONS_ICON_ROI_FRAC`, a tight window around the click
point. Phone-in-corner scores 0.96–1.00; the highest no-phone corner in a
~16 000-frame sweep of three recordings is the playground's green "?" book at
0.53 (open-book corners ≤ 0.40); the threshold is 0.65. Missing cv2 or a
missing template degrade the detector to "never fires".

**Stage 2 (2026-08-02), the positive rule — `corner_serves_book`**: the
negative rule can only refuse the one impostor it knows, and anything *else*
in the corner (a fade, an unseen UI state) was still clicked on hope. Now the
corner is clicked only once **the book icon itself matches** there
(`detect_book_icon` / `book_icon_score`), in either state the corner draws
it: **CLOSED** (the green "?" book, `reference_ui/shticker_closed.png`) or
**HOVER** (open white book + red page-turn arrow — the rollover the bot's own
parked cursor triggers, FM-41's lesson again;
`reference_ui/shticker_mouse_hovering.png`). The match is **masked SQDIFF**
(`1 - TM_SQDIFF_NORMED` over each template's foreground mask), NOT plain
correlation: the corner's backdrop is whatever the toon stands on, and
unmasked matching scored a real icon on estate grass at 0.35
(`reference_ui/bot_failed_read_shticker.png`, the live failure) while a
no-icon transition card scored 0.36 — inseparable. Masks are derived at load
time (closed: colour-distance from the border's sand; hover: the red arrow
only, because the white pages match any pale floor at 0.88+), or taken from
the template's own alpha channel if one is saved (hover keeps the red
restriction even then). Measured over ~5 600 sampled recording frames plus
the goldens: real closed icons 0.926 (nametag-occluded) / 0.943 (tree bark,
estate grass) / 0.961 (indoors) — 1.0; the worst fake 0.882 (the Options
phone seen indoors). Hover: real 0.95–1.0, fakes ≤ 0.84. Threshold
`BOOK_ICON_MATCH_THRESHOLD` **0.90**, and the asymmetry is deliberate: a
missed icon merely waits, an accepted fake clicks blind. If the icon
templates cannot load, the gate degrades to the stage-1 negative rule, never
to a permanent refusal.

While the corner is unconfirmed, `open_book()` waits (`options_wait_timeout`,
60 s — a blocking call must return) and the machine's OPEN stage waits
**indefinitely**, logging every ~30 s: the game hides the icon exactly while
something another detector owns is happening (battle forming, door/tunnel
transition, reward screen), and that channel is what resolves the hold —
escalating on a timer fired at precisely the moments patience fixes for free.
An already-open book skips the gate entirely (its corner draws the open-book
art, which the gate deliberately does not know).

### The Settings panel: FM-43's aftermath, and the one click recovery owes it

Once something *has* clicked the phone — a killed run, a pre-guard reset, the
user — the Settings panel covers the screen, swallows every book click under
it, and **never clears on its own**: INIT's survey and every reset stall
under it forever. It is detected by its **blue close X**, panel chrome
identical on every tab (`detect_settings_page` / `settings_page_score`;
template `reference_ui/return_to_pg/settings_close_x.png`, harvested from
`reference_ui/settings_page.png` and matched in `SETTINGS_X_ROI_FRAC`).
Measured over every reference capture and ~2 900 sampled recording frames:
true settings pages 0.9976–1.0 (GAMEPLAY, AUDIO and VIDEO tabs, four live
occurrences in the recordings), worst non-settings frame 0.607 — threshold
0.80. Both `open_book()` (`dismiss_settings_page`) and the machine (its
`SETTINGS` stage) click the X (`SETTINGS_CLOSE_FRAC`) until the panel is
gone, then retry the book; it is checked **before** the corner gate, because
dismissing the panel is actionable where waiting on the corner is not. A
panel that refuses to close exhausts retries and escalates — the game is in
a state no reset click can fix. `reference_ui/return_to_pg/settings_page_audio_tab.png`
(promoted from `recordings/20260731-080415`) is the second golden.

Mid-fight the phone rides *above* the round timer, outside the corner
window, so `BookResetHandler.step` additionally refuses to advance the
machine while `snapshot.battle` (the red gag panel) is up — battle entry
does not preempt RESET at the FSM level, so the handler is the only place
the fight can be respected. Uncapped: the screen being a battle is ground
truth, and it clears when the fight ends.

### Explicit MAP page-tab click stage (live bug, Part B1)

The book does **not** reliably open on the map page — the game reopens it on
whatever tab was last viewed. So `goto_map_page()` (and the machine's `MAP_TAB`
stage) always clicks the **3rd tab down the right edge** (`MAP_TAB_FRAC`) as its
own step, *then* verifies `detect_book_state(frame).is_map`. Page detection
makes the click idempotent: if the book already opened on the map page the click
is skipped, and if a page never reads as map after the click, retries exhaust
and the reset escalates. Before this, the reader assumed the map page and read
the "You are in:" box off a non-map page (garbage OCR, wrong-frame teleport).

### Resetting while already in the playground: Go Home first (2026-07-29)

In a playground the map page draws **only "Go Home"** — there is nowhere to go
*back* to, so the Back-to-Playground button is simply not there. Clicking where
it would be lands on empty page: no blackout, no teleport, and the reset — the
bot's terminal escalation — reports failure without having done anything. That
is not a rare corner: a toon stuck *in* the playground is exactly when a stall
watchdog fires the reset.

The fix is the round trip the button layout forces: **Go Home** (teleport to the
estate, where the map page has the button again) → wait out the loading blackout
→ re-open the book on the map page → **Back to Playground**. It is also the only
version of a reset that actually relocates a toon already standing in the
playground, which is the point of the escalation.

"Is the button drawn?" is a pixel question, not an OCR one:
`BACK_BUTTON_BAND_FRAC` is a narrow band over that button alone, and
`BookState.has_back_to_playground` gates it at 0.20 —
measured **0.575 on a street map page vs exactly 0.000 in the playground**. This
is the question the wide `BUTTON_BAND_FRAC` deliberately cannot answer (it is
sized to accept *either* layout, so it stays a page test).

Three properties are load-bearing:

* **The detour is one-shot** (`_went_home`). A second pass that still sees no
  button clicks it anyway, so a detector wrong in some unforeseen way degrades
  to the old behaviour rather than to a refusal — and a Go Home that never
  blacks out ends the reset instead of cycling.
* **The pre-detour location reading is kept.** The re-read happens at the
  *estate*, which snaps onto no playground; the reading taken before Go Home
  names the playground the toon was in — which is where the book's own Back to
  Playground returns it — and is what the runner localizes against (FM-10).
* **The zone load gets its own clock.** `zone_load_timeout` (30 s) and
  `home_settle` (1.5 s) are separate from `step_timeout`: a teleport is much
  slower than a click settling, and the estate needs a moment after the blackout
  clears before the book is usable.

### In-place completion: when the game already moved the toon (FM-48, 2026-08-03)

The round trip is the whole point for a *wedged* toon — but a toon that just
**ran away from a battle** was teleported to the playground by the game itself,
and the detour then spends ~a minute teleporting it to where it stands (the
live "Go Home → Back to Playground spam"). The machine therefore takes
`allow_in_place`: when armed, a READ that finds **no button AND a location
read positively naming the playground hub** (`LocationReading.in_playground`
— both channels must agree; an unresolved or street-naming read still
detours, because a wrong button detector must cost a round trip, not strand a
closed book as a "completed" reset) goes to the CLOSE stage instead: shut the
book, finish successfully with `BookResetResult.in_place`, no teleport. The
handler treats `in_place` like a landed teleport for localization
(`reset_graph` off the read), which is what produces the playground graph
transition a RUN never did.

Who arms it: `MissionRunner.reset_context` stamps WHY at every RESET/RETURNING
entry ("anomaly:&lt;kind&gt;", "escalated:&lt;state&gt;",
"requested:&lt;reason&gt;", "returning"); the handler's `reset_context_fn`
compares it against `IN_PLACE_CONTEXTS` — the battle escalation
("escalated:BATTLE"), the RETURNING leg ("returning") and its RESET retry.
Wedge/coords-lost/localization causes are deliberately excluded: an in-place
completion changes nothing physical, so granted to a wedged toon it would
"complete" without freeing it and loop the stall watchdog forever. A book that
will not CLOSE fails the reset rather than finishing blind — the runner parks
expecting the F1 panel back, and the escalation path re-runs a reset that
still knows how to Go Home.

### Tick-based `BookResetMachine` (the structural core)

`BookResetMachine.advance()` does **one unit of work per call** — one click OR
one capture-check — and returns `BUSY`/`DONE`, mirroring
`combat_controller.BattleMachine`. Stages, each with a per-stage `time_fn`
deadline (never a `sleep`): `OPEN` → `MAP_TAB` (the explicit tab click above)
→ `READ` (the "You are in:" OCR, and whether the Back-to-Playground button is
drawn) → `BACK` (click Back to Playground, confirm the teleport blackout) →
`LAND_LOAD` → `OPEN` → `MAP_TAB` → `READ` → `LAND_CLOSE` (the landing pass
below: read the map page on the far side and shut the book). With
no button drawn, `READ` detours through `GO_HOME` → `HOME_LOAD` and re-enters
`OPEN` at the estate (above). `run_book_reset()` remains the equivalent blocking flow for
the CLI and its direct tests; both share the same primitives and produce the
same `BookResetResult` — except that the blocking flow takes no landing read
(its result's `landing` is always None), which is why the driving path uses the
machine and the CLI's own "where am I" errand is `read_location_via_book`.

`BookResetHandler` implements the `StateHandler` protocol from
`ttbot/mission/mission_contracts.py`. Its `step()` advances a `BookResetMachine` **one
stage-step per mission tick** (tick-based — the structural fix that mirrors
`BattleHandler`), returning `HandlerResult.busy(...)` until the reset resolves
so the mission loop never freezes on the open/click/read/confirm sequence. It
returns `HandlerResult.done(..., reset_graph=...)` on a confirmed teleport
(runner parks in IDLE, localizing to the playground graph — FM-10) or
`HandlerResult.escalate(...)` on failure (from RESET → FAILED). It is wired as
the RESET handler in `navigate_mission.main` under `--watchdogs`
(INTEGRATION.md §7: book-reset supplies the primitive, watchdogs owns the
wiring).

### The landing pass: reading the far side of the teleport (FM-82, 2026-08-07)

The blackout proves a teleport **started** and nothing else. Where it **ended**
used to be inferred; it is now read.

After `BACK` confirms the blackout, the machine continues into
`LAND_LOAD` → `OPEN` → `MAP_TAB` → `READ` → `LAND_CLOSE`: wait for the
destination to draw, re-open the book over it, read "You are in:" again, and
shut the book (an open book covers the F1 panel, and the runner parks on this
`DONE` expecting to see coordinates). The reading is reported as
`BookResetResult.landing`, beside the pre-teleport `location`, which is kept —
the two mean different things and both are worth having.

The precondition was confirmed live by the user: **after a Back to Playground
the book behaves normally and the map page works exactly as it always does.**

Three properties are load-bearing.

* **It is never fatal.** The teleport has already succeeded by the time this
  runs, so every failure inside the pass — the destination never drawing, the
  book not re-opening, the page not reading, the book not closing — finishes
  *successfully* with `landing=None`, logs why, and lets the caller fall back
  to the old prediction. Reporting failure would send the runner into
  `_fail("reset failed")` over an optional extra.
* **It is bounded** (`LANDING_BUDGET_S`, 30 s). The `OPEN` stage's corner guard
  holds *indefinitely* by design (FM-43: the game hides the book icon exactly
  while something another detector owns is happening), which is right for a
  reset that has not started and wrong for a read that is only confirming one —
  holding there keeps the runner in RESET, where it polls no detectors and
  cannot enter BATTLE.
* **There is no fixed settle after the blackout.** `HOME_LOAD` pays the estate
  `home_settle` before touching the book; the landing pass deliberately does
  not, because the corner guard is a strictly better settle — it waits for
  positive evidence that the game will serve the book rather than for a
  duration somebody guessed.

`verify_landing=False` restores the old finish-at-the-blackout behaviour.

**`read_only=True` is the same machine with the button left unclicked**:
`OPEN` → `MAP_TAB` → `READ` → `LAND_CLOSE`, reporting the reading as `landing`
and never touching Back to Playground. It exists so a caller that has just been
relocated by something it did not plan can ask *where am I* without also being
teleported to a playground for the answer — `door_recovery`'s `IDENTIFY` phase
is the one user, telling a wrong door (the map page names the zone the runner
already believes) from a tunnel (it names a different one).

### Graph localization on a completed reset (FM-10)

The book's "You are in:" reading is not just logged — it decides which
navigation graph the runner localizes against after the teleport. The toon
lands in the **playground's** coordinate frame, but the mission's active leg
still names the **street** graph it was driving; without a swap the next plan
projects the playground-frame position onto the street graph and reads it as
~100–200 units off-graph, a false "MISSION FAILED" (FM-10).

**Which reading, though.** Until 2026-08-07 there was only one — the map page
read *before* the button was clicked — and turning it into a destination meant
applying the rule *"Back to Playground goes to the playground of the zone you
are in"*. The machine now takes a **second reading on the far side**
(`BookResetResult.landing`, see "The landing pass" below), and the handler
prefers it, because that rule fails in exactly the cases a reset is escaping
(FM-82). The two are resolved by deliberately different rules:

* an **observed landing** says where the toon IS, so it resolves *street-first*
  through `bot_init.location_graph_key` — whatever the second line names is the
  frame the toon stands in;
* a **predicted** one (the landing did not read) names where the toon WAS, and
  what happened next was a teleport off it, so only its playground half may be
  used. Resolving `Toontown Central / Punchline Place` street-first here would
  hand the runner the street graph for a toon standing in the playground —
  FM-10, reintroduced by a landing read that could not read.

On a confirmed teleport `BookResetHandler`:

1. maps the landing (or, failing that, the predicted playground name) to a
   graphs.json key — via the injected `graph_key_fn` for an observed landing,
   via `PLAYGROUND_GRAPHS` (`{"Toontown Central": "ttc"}` — only TTC is graphed
   today) otherwise, then
2. filters that key against the graphs actually present (injected
   `available_graphs`, or `graph_path`'s graphs.json — `navigate_mission`
   passes `graph_path=args.graph`), and
3. returns the surviving key on `HandlerResult.done(..., reset_graph=<key>)`
   (the additive `reset_graph` field).

`MissionRunner._localize_to_playground` then points the active leg at the
mission's leg on that graph (the playground approach leg) and raises the
graph/reset/replan edges — the same mechanism a tunnel transition uses — so the
live loop reloads the playground graph and drops the stale street-frame samples
**before** the runner parks in IDLE (controls off). When the playground is
unknown, ungraphed, or has no leg in the current mission (e.g. a pure street
shuttle), `reset_graph` is `None` / the swap is a no-op: the bot still parks in
IDLE with a warning, never a spurious failure. Resume-after-reset itself is
still future work — the bot parks in IDLE; the swap only makes the *later*
localization target the playground graph.

## A COORDS_LOST reset re-proves its cause before it clicks (2026-08-08, FM-87)

The Shticker book corner and the F1 coordinate panel go dark together during a
connection stall, and they come back together too — but **the corner comes back
first, every time.** It is a masked template match on static chrome; the panel
needs an F1 press, an OCR pass and five smoother samples. So "the corner serves
the book again" used to be the tick a `COORDS_LOST` reset committed its
teleport on, and nothing ever re-examined the evidence for it. A toon
mid-street was walked home for a stall that had already ended.

Two rules, both scoped to a reset stamped `anomaly:COORDS_LOST` that has
**clicked nothing yet** (`_book_untouched`):

- `COORDS_RECHECK_S` (3.0 s) — the handler returns BUSY until the loss has held
  that long. Set against what the panel needs to re-lock (~0.2 s of readable
  frames), not against the stall, and it is a rounding error next to the 10 s
  the watchdog already spent. It is what gives the next rule a window to fire
  in at all.
- `_cause_has_cleared` — a REAL coordinate read inside that window stands the
  reset down with `HandlerResult.DEFER`: the tick goes back to DRIVING with its
  clocks restored and no budget spent.

Three narrowings, each doing work. **That context only**: a readable panel
disproves a lost lock and nothing else, so a wedge, an off-graph pose or a
failed mission is still answered with the teleport it always was — widening
this would be a way of never resetting. **`untouched` only**: past the first
click the reset owns screen state the runner cannot see. **A real read only**:
`TickSnapshot.coordinates_ready` is the BRIDGED flag and dead reckoning reports
ready for its first blind seconds by design, so the check also demands
`not dead_reckoned` — standing a reset down on an estimate would abandon it on
no evidence at all.

The battle branch stays ABOVE both, unchanged: a fight is also a coordinate
loss, and one that has to be fought (FM-30).

## The location is template-matched first; OCR is the fallback (2026-08-02)

The "You are in:" box is two centred lines of the game GUI font drawn from a
closed vocabulary (7 playgrounds × ~20 street words), which is exactly the
shape `task_reader.RenderedLineReader` reads card body lines with — so
`read_location_by_template` now answers first and `read_location` only runs
PaddleOCR (seconds per read, plus a many-second first-call engine build) for
whatever the templates refuse. Measured 8–26 ms on the reference captures.

How it decides, and why in this order:

* The box is split into per-line ink strips (ink = all three channels ≤
  `LOCATION_INK_LEVEL`, the same channel-order-independent gate as
  `_location_text_score`).
* **Line 2 (the street line) outranks line 1.** Whole-line matches separate
  strongly there — `Punchline Place` 0.754 vs 0.516 runner-up, `Playground`
  0.929 vs 0.454 — and every street name belongs to exactly one playground,
  so a confidently-read street *is* the playground.
* **Line 1 is read in two steps and only decides when line 2 says
  "Playground".** Every candidate shares the "You are in:" prefix (~40% of
  the line's width), which compresses whole-line separation to nothing; the
  prefix is located on its own (0.752 on both captures), cropped off, and
  the remainder matched against the playground names alone: 0.451 vs 0.335.
  The accept/margin constants (`LOC_TMPL_*`) hug that measured separation.
* **Any miss refuses rather than guesses**: an unmatched line, a failed
  margin, or line 1 naming a different playground than line 2's street owner
  all return None, and the OCR fallback runs exactly as before. An estate
  ("…'s Estate" is in no vocabulary), a cog HQ, and every synthetic test
  frame land there. Wrongness budget: a wrong playground teleports the reset
  the wrong way, so refusal is always the cheap error.

One capture caveat, stated honestly: both real map captures are Toontown
Central, so line 1's 0.451-vs-0.335 rests on a single playground's pixels.
The street-line dominance and the OCR fallback are what make that acceptable.

**The reset flow itself never runs the OCR fallback** (same day). Every
return-to-PG location read — `BookResetMachine`'s READ stage, the blocking
`run_book_reset`, `read_location_via_book` — goes through
`BookResetActions._read_location`, which calls `read_location(...,
use_default_ocr=False)`: templates plus only an *explicitly injected* backend
(tests, the CLI), never the shared paddle engine. The reset tolerates an
unresolved location — it parks unlocalized (FM-10), exactly what a paddle-less
install always did — so seconds of OCR mid-recovery bought nothing, and the
estate re-read after Go Home *by design* names no playground, which made the
old fallback pure waste there. A refused read logs
`location: templates could not read the map page`. The default fallback
remains for the location-first callers: `survey_book` (INIT) and the CLI.

## The close affordance (finding)

The bottom-right **corner icon toggles** the book. When the book is **closed**
it shows a green closed-book with a "?" (click to open); when **open** it
shows an open-book icon (click to close). Same screen position either way —
there is no separate X button. `close_book()` therefore clicks the same
`BOOK_TOGGLE_FRAC` as `open_book()` and just verifies the opposite state.

## The map page-tab (finding)

Eleven page tabs run down the right edge of the book at a **25.5 px pitch
starting at y=73** (x=682), all 1-based via `book_reset._tab_frac(n)`:

| 1 | 2 | **3** | **4** | **5** | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|
| box | globe | **MAP** (red arrow) | **GAGS** (cupcake) | **TASKS** | film | gear | fish | building | barrel | kite |

The MAP index is confirmed by `reference_ui/return_to_pg/map_button_highlighted.png`,
which caught the hover tooltip reading "Map" pinned to the 3rd tab. Note the
bot reads tasks with the **End key**, not the tasks tab; `TASKS_TAB_FRAC`
exists for completeness.

## Calibration provenance

Both reference PNGs are **800×600 Toontown Realms** captures; the user
confirms Realms graphics are pixel-identical to TTR, so the constants are
trusted (same basis as the combat/task calibration).

| Constant (fraction of frame) | Value | Source pixels (800×600) | From capture |
|---|---|---|---|
| `MAP_TAB_FRAC` | (0.853, 0.205) | (682, 123) red-arrow tab centre | Jul-24 map |
| `GO_HOME_FRAC` | (0.554, 0.765) | (443, 459) button centre | Jul-24 map |
| `BACK_TO_PLAYGROUND_FRAC` | (0.700, 0.765) | (560, 459) button centre | Jul-24 map |
| `BOOK_TOGGLE_FRAC` | (0.953, 0.933) | (762, 560) corner icon | both |
| `LOCATION_ROI_FRAC` | (0.198, 0.737, 0.30, 0.06) | x 158–398, y 442–478 | Jul-24 map |
| `LEFT_BORDER_FRAC` / `RIGHT_BORDER_FRAC` | rails x 95–120 / 690–715, y 80–470 | green frame rails | Jul-24 map |
| `BUTTON_BAND_FRAC` | x 405–640, y 445–475 | both buttons (either layout) | Jul-24 map |
| `BACK_BUTTON_BAND_FRAC` | x 500–640, y 445–475 | Back-to-Playground button only | Jul-24 map + playground map |
| `GAG_TAB_FRAC` | (0.853, 0.249) | (682, 150) cupcake tab centre | gag captures |
| `TASKS_TAB_FRAC` | (0.853, 0.292) | (682, 175) tasks tab centre | gag captures |

**Detector thresholds** (measured separation, min of the two rails / yellow
fraction in the button band):

| Feature | MAP capture | MAP (playground) | GAG page | STREET capture | Threshold |
|---|---|---|---|---|---|
| border-green `min(L,R)` | 0.069 | — | 0.061 | 0.005 | `BORDER_OPEN_THRESHOLD` 0.03 |
| button-yellow fraction | 0.571 | 0.200 | 0.313 | 0.000 | `BUTTON_YELLOW_THRESHOLD` 0.10 |
| location-ink fraction | 0.120 | 0.120 | 0.0014 | — | `LOCATION_TEXT_THRESHOLD` 0.05 |
| back-button yellow | 0.575 | **0.000** | 0.056 | 0.000 | `BACK_BUTTON_YELLOW_THRESHOLD` 0.20 |

Note the ordering in row 2: the gag page's sticky note **outscores** a
legitimate in-playground map page, so yellow alone cannot identify the map page
in either direction — the ink row is what actually does it (~87× separation).
The back-button row is not a page test at all; it is asked only once the map
page is confirmed, and answers "which of the two map layouts is this?".

### The gag-page false positive (fixed 2026-07-26)

`BUTTON_BAND_FRAC` originally started at x=405 so it covered **Go Home** as
well. That band overlaps the **gag page's yellow sticky note** (x 382–478,
y 372–476), which scored **0.313** — twice the 0.15 threshold — so a gag page
classified as `PAGE_MAP`.

That was not cosmetic. The Shticker book *remembers its last page*, and
`_click_until` returns immediately when its predicate already passes. So
whenever the book had last been left on Gags, `goto_map_page()` **never
clicked the MAP tab at all**: it believed it was already there, OCR'd the gag
page for "You are in:", found nothing, and clicked Back-to-Playground on empty
space. The universal reset — the bot's last line of defence — silently
depended on which page you last left the book on.

The first fix narrowed the band to the **Back-to-Playground button only**, which
the sticky note cannot reach — and then the in-playground map page turned up
live, which draws no such button and so was rejected as `PAGE_OTHER` while the
reset clicked the MAP tab three times. So the band went back to covering both
buttons (x 405–640) and the real discriminator became the **"You are in:" ink**:
the map page is the only page that states your location, which is precisely what
the reset reads it for. Yellow is now only a "some button exists" sanity check.

The narrow band survives with a different job — `BACK_BUTTON_BAND_FRAC`, which
tells the two *map* layouts apart so a reset in the playground goes Home first
(above). Regression: `test_book_reset.GagPageIsNotTheMapPage`, including an
end-to-end case that starts on the gag page and asserts the MAP tab is clicked.

Colour gates compare the green channel against the max/min of the other two,
so they are **channel-order independent** — a frame may be RGB (PIL) or the
pipeline's raw BGR (dxcam). Black-screen/teleport detection uses the same
trick as `navigate_mission` (fraction of near-black pixels), thresholds
`BLACK_LEVEL` 12 / `BLACK_FRACTION_THRESHOLD` 0.85.

Location OCR reuses `task_reader`'s PaddleOCR approach (lazy, paddle-imported
before torch is blocked) and `task_vocab`'s closed vocabulary
(`PLAYGROUNDS`, `STREETS`, `ALL_STREETS`) with fuzzy snapping. On the Jul-24
capture it reads "You are in: Toontown Central" / "Punchline Place" at 0.97+
confidence and snaps to `('Toontown Central', 'Punchline Place')`.

## What the Jul-16 capture turned out to show

`ttr-screenshot-Thu-Jul-16-...png` is **not** a book page — it is a street
scene (Punch… Pet Shop) with the F1 coordinate bubble open and the book
**closed**. It serves as the negative "book-not-open" golden and as the
source of the closed-book toggle icon in the bottom-right corner.

## CLI

```
.\venv\Scripts\python.exe book_reset.py <image> [--no-ocr]
```

Prints book state (open?, page, border/button scores, black fraction) and,
on a map page, the OCR'd location. A calibration aid — offline only.

## Open gaps (states with no reference capture)

- **`BOOK_TOGGLE_FRAC` is not always the book, and `open_book` clicks it
  blind.** At (762/800, 560/600) the icon is the Shticker book in a playground,
  the teal **Options gadget** on Loopy Lane, and the **battle round-timer**
  during a fight (measured live 2026-07-27). `open_book` has no icon check — it
  clicks and then asks whether a book opened, and `_click_until` retries — so
  a reset attempted anywhere the icon is something else clicks that something
  else, repeatedly. Live consequence: a reset triggered *during a battle* (the
  book is not available there at all) opened the game's **Settings** and left
  the run sitting in it (FAILURE_MODES.md FM-15). Two things are missing: a
  positive check of the icon under the toggle before clicking, and a caller-side
  rule that a battle is never a legal moment to open the book.
- **Non-map book pages** (`PAGE_OTHER`). We have no capture of the book open
  on a different tab, so `goto_map_page()`'s "click the 3rd tab from a
  non-map page" path and the `PAGE_OTHER` classification are validated only
  synthetically. The map-tab pixel is trusted; the *other* pages' look is
  unverified.
- **Closed-icon hover / pressed states.** The toggle icon may change on
  hover; only the resting states (open-book, closed green "?" book) are
  captured.
- **Book hotkey.** Toontown may open the book with a keypress; this is an
  intentional **unknown** — clicking the corner icon is the safe, verified
  path. If a hotkey is later confirmed, it can replace the `open_book` click.
- ~~**Post-teleport landing frame.**~~ CLOSED 2026-08-07 (FM-82) — see "The
  landing pass" above. The machine no longer finishes at the blackout: it waits
  the destination out, re-opens the book over it and reads "You are in:" again.
  Reacquiring the coordinate lock is still the caller's job.
- **The estate.** `GO_HOME_FRAC` is now used (the in-playground detour above),
  but no capture shows the estate's own map page. The assumption it rests on is
  that Back to Playground is drawn there and returns the toon to the playground
  it came from. If it is not, the machine says so rather than hanging
  ("clicked Back to Playground, which was not drawn on the page"), and the
  estate's map page is the capture to take next.
- **Non-800×600 live resolution.** Geometry is fractional and scales, but the
  yellow/green thresholds are fraction-of-area and were only measured at
  800×600; a quick live sanity check at the bot's real resolution is
  advisable (same caveat as task_reader).
