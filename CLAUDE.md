# CLAUDE.md

Vision-driven bot for Toontown Rewritten on Windows. Everything is read off
the screen (WGC/dxcam capture, OCR of the F1 coordinate panel, YOLO nametag
detection, template-matched UI text) and driven by synthetic keys/clicks.
No memory reading or injection, ever.

**This file holds rules and pointers only.** The full engineering history —
every failure mode's evidence, every measured number's derivation — lives in
`docs/` (index at the bottom); anything not yet folded into a topic doc is in
`docs/CLAUDE_MD_ARCHIVE.md`, a verbatim snapshot of this file before it was
condensed (2026-08-11). When a rule below looks arbitrary, the named doc or
the archive has the measurement — check there before relaxing it.

## Environment & commands

- Python: always the venv — `.\venv\Scripts\python.exe` (PowerShell).
- **torch before paddle**: torch MUST be imported before paddle (their cuDNN
  builds clash; the loser dies with WinError 127). paddle is the CPU wheel
  (`paddlepaddle` 3.3.1) and needs `enable_mkldnn=False` (its oneDNN path
  fails to *empty text*, not to an error). Nothing on the driving path needs
  paddle at all.
- Tests: **no pytest installed** — use unittest, from the repo root:
  `.\venv\Scripts\python.exe -m unittest discover -s tests -t . -p "test_*.py"`
  (~2 650 tests in ~40 s; 16 skip without GPU/model files). Three failures are
  KNOWN-BROKEN inherited state, not regressions: `test_corridor_steering`
  (imports `corridor_geometry`, which exists only on the `corridor-field`
  branch) and two `test_navigate_street` graph assertions that predate edits
  to `graphs.json`.
- Live runs need the game + GPU and are done by the user. Claude verifies
  offline via recordings: `python -m tools.replay_recording <dir>
  [--rerun|--view|--export-annotated]`.
- **Repo layout**: everything the bot runs lives in the `ttbot` package, one
  folder per feature — `capture`, `perception`, `navigation`, `mission`,
  `recovery`, `combat`, `tasks`, `indoor`, `fishing`, `dashboard`. Imports are
  absolute, and **every `__init__.py` is a docstring and nothing else** —
  importing a subpackage must not drag in a module, or the torch-before-paddle
  order stops being something the entry point controls. Beside it: `tests/`,
  `tools/` (one-off studios/evaluators/probes; run as `python -m tools.<name>`
  from the root), `docs/`, `scenarios/` (`--inject-task` JSON), `eval/`
  (hand-read ground truth), `assets/`, `data/` (`graphs.json`,
  `street_cog_spawns.json`, `filters.json`, `world/`), `legacy/` (nothing
  imports it).
- **`ttbot/paths.py` holds every filesystem anchor** (`REPO_ROOT`, `ASSETS`,
  `MODELS`, `GRAPHS_JSON`, …). Never use `Path(__file__).parent` or a
  cwd-relative default in a reader — moving the file silently changes what it
  loads, with no import error to say so.
- The root `navigate_*.py` are **shims** onto `ttbot.mission.*`;
  `python navigate_mission.py [args]` keeps working.
- `recordings/`, `debug_frames/`, `eval_out/` are local-only — never commit.
  Do not commit anything unless asked.

## Architecture map

Perception → planning → keys, one tick at a time.

### Capture (`ttbot/capture/`)

Windows.Graphics.Capture bound to the game's HWND is the default
(`--capture-backend dxcam` restores desktop duplication). Rules:
- **Occlusion blinds dxcam, not focus loss** — TTR does not throttle when
  unfocused (contradicts docs/PERF_HANDOFF.md §1; do not trust that note).
- **A minimised window presents nothing** — frames stop dead; serving the last
  frame forever looks exactly like an OCR failure, so `_note_if_starved` says
  so once instead of letting the coords watchdog escalate.
- **DPI awareness is not optional**: frames arrive in physical pixels; dxcam
  set it as an import side effect, WGC asks for itself. Imports in
  `ttbot/capture/backends.py` stay lazy for the same reason.
- **The client crop is DERIVED** from DWM extended frame bounds (not
  `GetWindowRect` — they differ by 9 px here) and re-derived on any frame
  shape change.

### Input (`ttbot/input/`)

`WM_*` messages POSTED at the game HWND are the default (`--input-backend
foreground` restores pyautogui); TTREngine64 takes all input through the
window proc with no focus test. `backends.py` picks and HOLDS the backend per
process. Rules with teeth:
- A posted bare mouse MOVE is unreliable; a posted BUTTON is reliable (the
  press position rides in its own lParam). `click` never trusts prior moves;
  `mouse_down` re-asserts the point.
- **A posted key cancels a posted click** for up to ~1 s after release —
  `KEY_QUIET_AFTER_CLICK` (1.0 s) holds key output after every click and drag
  step. `key_up` is exempt (a skipped key-up is a movement key stuck down).
- **`PRESS_DWELL` is 0.0 and has to be** — the F1 refresh runs on the loop
  thread ~30×/s; a 20 ms dwell cost 6 fps.
- A held key is re-sent every tick (covers the F1 refresh clearing held-key
  state AND Panda3D releasing every key on WM_KILLFOCUS).
- `escape_pressed` stays a device-level read — it is the human's abort.
- The fishing cast is the bot's only DRAG and borrows the real cursor/device
  for ~0.6 s; everything else stays posted. Fishing works in the background
  (FM-88 — the old "backend gate" was measured through a broken cast-button
  reader; re-run the control before writing down a mechanism).
- **The game screen is ground truth.** The log records what a session
  COMMANDED, never what the game did. Assert nothing about the game that no
  pixel confirmed.

### Perception (`ttbot/perception/`)

docs/COORDINATE_DETECTOR.md is the reference for the coordinate reader —
where it LOOKS (`panel_locator`), which digit it reads (the three
`--coord-detector` profiles), and FM-42/69/70/76/77/79.
- `coordinate_detector.py`: **v3 is the default** (scale-aware geometry —
  every pixel constant expressed as a ratio of the digit height; the panel has
  no fixed size). The sign is CLASSIFIED, never pattern-matched; an
  unclassifiable row abstains IN PLACE (a skipped row shifts every row below
  it up a key — the worst failure class); a digit sits on the baseline; the
  panel's own `(`/`)` marks KEY the rows. A bare `CoordinateDetector()` is
  deliberately still the shipped binary matcher (`indoor_ui` and the filter
  studio calibrated against it); only `CoordinateReader` installs the run's
  profile.
- `panel_locator.py`: the F1 bubble is **TRACKED, not calibrated** — it is a
  billboard that moves and scales with the camera. A located box must be keyed
  by the panel's own marks; tracking is DROPPED, never stretched;
  `--no-panel-tracking` is the way back. Never driven live at 30 Hz.
- `dead_reckoning.py`: bridges unreadable panels forward on the keys held, and
  REFUSES teleports against its anchor (the last real position, never the
  estimate). **Five consumers must see through the bridge** — the battle
  detector (`fix.real_ready`), the perf line's `coord-lock`, `StallDetector`,
  unstick's escape test, and the tunnel-retreat entry heading. Anything that
  judges "is the toon really moving / really there" must check
  `dead_reckoned`.
- `laff_reader.py` (FM-39): the eye is a region not a rectangle, the match is
  grey not binary, templates are strings through the font's advance, and it
  refuses three ways (confidence, margin, `current <= maximum`) — this is the
  only "am I about to die" channel.
- `nametag_classifier.py`: calibrated against `eval/nametag_ground_truth.json`;
  **never trust `labels_out/crops` for accuracy** (its labels come from the
  same matcher). Vocabulary is DERIVED from `COGS` × `level_range`, never
  hand-typed. docs/NAMETAG_YOLO.md.
- `cog_tracker.py` / `cog_detector.py` (ONNX YOLO on nametags),
  `cog_identity_log.py` (when to spend a classification; feeds the COG LOG).

### Navigation (`ttbot/navigation/`, `data/world/`)

**docs/NAVIGATION.md is the full reference — read it before touching
steering.** Model-based nav is the default (`--nav graph` restores the
hand-graph path per run). The walkable region is extracted from the game's
own DNA (`tools/extract_world.py` — OFFLINE ONLY, panda3d must never reach
the driving path) into `data/world/<zone>.json`; `FlowField` runs a
clearance-shaped Dijkstra from the goal; the graph remains the fallback per
leg for any zone with no extracted world.
- `GapPlanner` consumes the region through `follower.walkable_areas()` with no
  histogram change. **Do not "improve" that seam.**
- **Water is CUT from the mask at extraction** (docs/CROSS_TOONTOWN.md §8) —
  a cost can never keep the toon dry, because the mask is what the avoider
  reads. `WATER_FLOORS` is a (model, node) name lookup, never a z threshold
  (every threshold rule was measured and thrown away). The numbers once
  published for `WATER_WEIGHT` (commit 8704c36) were **fabricated — do not
  cite them**.
- A camera baffle is not a wall (mask test, polygons only, DNA pipeline only);
  **a door is a hole in the building** (`door_throats`); prefer OUTWARD
  approaches always; a standoff may not land in a neighbour's throat;
  `resolve_approaches` prints `approach_mirrored` so a silent flip is visible.
- **Door names come from the game's own table** (`data/building_names.json`,
  joined arithmetically by zone id — never matched by sign text or position).
  An unnamed building has nobody in it. docs/DOOR_NAMES_HANDOFF.md.
- **Interiors are extracted too**; `expected-spawn` is a fixed offset from the
  door (0.01-unit accurate). An interior with a region but no `graphs.json`
  entry still cannot be routed (`apply_mission`, the door guard and the
  visualizer reach for `nav.graphs[leg.graph_name]`).
- **The whole game (30 outdoor zones) is extracted and routable**; cross-hood
  transport is WALKING, one tunnel leg per zone crossed. A zone with a region
  and no hand graph is drivable (empty `nx.Graph`, flow field to the
  extracted tunnel mouth). A cog PATROL still needs a hand graph; Cog HQ
  courtyards are one-way. **Nothing outside TTC has been driven live.**
  docs/CROSS_TOONTOWN.md.
- `data/street_cog_spawns.json` derives from the game
  (`tools/street_cog_spawns.py`; department order `c,l,m,s` — getting it
  wrong swaps two silently). The table carries LEVEL bands, so
  `_best_street_for_dept` ranks the toon's own hood first.
- Streets graphed by hand: loopylane, sillystreet, punchlineplace, ttc,
  altoavenue, seaweedstreet. Schema: docs/GRAPH_SCHEMA.md.

### Cog avoidance + homing

`gap_planner.py` (pure VFH over ±100°; a locked homing target gets a lane
cleared of **every** painter, FM-14), `cog_avoidance.py`, `door_avoidance.py`
(key-level door veto with a `target_door` whitelist). A homing spec is a
label + allow-list of classifier names; the level floor is LENIENT (only a
level actually read below it rejects) and `_update_home_lock` re-checks every
frame, dropping the lock the moment a READ contradicts it (FM-18) — a
regression to unread keeps it. `task_resolver.homing_spec` is the one
translation between the card's vocabulary and the classifier's.

### Mission FSM (`ttbot/mission/`)

**docs/INTEGRATION.md before touching the FSM.** `mission_contracts.py` is
the contract layer. **Adding a recovery is four edits**: an `AnomalyKind`, a
row in `ANOMALY_TARGET_STATE`, a state constant in `HANDLER_STATES` (what
`update()` dispatches on), and a registration at the marked `wave-2` seam in
`main()`. Handlers report BUSY / DONE / DONE-with-`reset_graph` / ESCALATE /
**DEFER** (FM-58 — "I cannot start and changed nothing"; legal only while the
handler has touched nothing, and the runner restores the pre-anomaly clocks
rather than restamping them). The tick body's steering is module-level
(`apply_directive_keys` / `drive_tick` / `plan_leg` / `steer_leg` /
`tunnel_tick`) and unit-tested; `main()` is not, so anything moved out of it
gains coverage. **Where the toon is** is `runner.current_area.graph_key` —
the STREET graph when on a graphed street, not the playground. RETURNING
finishes a `teleport_to` leg with Back to Playground and takes no stub.

### Recovery (`ttbot/recovery/`, all default-ON)

docs/FAILURE_MODES.md has each one's evidence.
- `battle_handler`: an unresolved fight re-enters the fight loop, never
  escalates mid-battle (the game won't serve the book there);
  `max_attempts` (3) guarantees exit. Real clicks gated by `--battle-live`.
- `entry_check` (FM-86): **which black screen this is, is a question about
  where the toon was STANDING** — the last read pose against the zone's
  extracted door/tunnel table. The target is an IDENTITY, not a point;
  nothing within `MAX_GAP` (20) is wrong, only UNKNOWN; polled in
  ENTERING_TUNNEL too (EXPECTED by construction there). A wrong tunnel into
  an unworkable zone → turn round and walk back through (bounded by
  `max_tunnel_retreats`; across a tunnel the entry heading must be a real
  read, not the bridge; a door is exempt). A wrong door → the executor takes
  the visit over once `zone_verdict` is published (`wrong_door_ready`); a
  VISIT's own drive-through door leg is judged against the extracted
  `world_door_points` (`WRONG_DOOR_MARGIN` 6.0, measured against an
  18.3-unit tightest pair). Confirmed wrong doors are priced up
  (`avoid_entrance`, cost only — never a mask cut) and bounded by
  `max_wrong_door_visits`. Every judged crossing emits an `entry_crossing`
  event, EXPECTED included.
- `watchdogs`: `StallDetector` counts SPREAD, never net displacement (a cog
  hunt is a shuttle, FM-29); a leg change re-bases it.
- `lag_hold` (FM-87): a COORDS_LOST reset that has clicked nothing watches
  the loss continue `COORDS_RECHECK_S` (3.0) before its first click, standing
  down on any real read (never the bridge); `DeferralWatch` (`--lag-hold`,
  180 s) is the only end for endless deferral. The "a live client keeps
  drawing" discriminator was built, measured and DELETED — a blind bot
  releases its keys, so the scene goes quiet for a reason that has nothing to
  do with the client. Do not rebuild it.
- `unstick_recovery`: STALLED → jump + forward + growing alternating turns
  before the book teleport. The escape test is the screen's pose, never the
  bridge's; the budget is per EPISODE, not per entry. Live-confirmed: six
  wedges freed in one hour, none reaching the reset.
- `localization_recovery` (FM-21): wiggle → re-plan → escalate; the cheap
  explanation (OCR misread) is tested before the expensive one.
- `laff_recovery`: stand still and heal — but only in a playground, keyed on
  the GRAPH KEY never the name (FM-34); elsewhere it buys ONE escalation into
  the reset chain and waits on the far side.
- `world_freeze` + the supervisor restart the CLIENT when the world stops
  (FM-75): bit-identical x/y/**heading** + unchanged `mission_state` for
  180 s in a state the bot is trying to MOVE in; parked states excluded; an
  unreadable pose is neutral. Reads the run's own telemetry
  (`--no-flight-record` therefore disables it).
- `book_reset` (docs/BOOK_RESET.md): open → map page → read location → Back
  to Playground; the universal reset AND the only ground-truth location
  sensor. Location is template-matched first (OCR fallback; the reset flow
  itself never builds paddle); the playground line is read FIRST and
  restricts the street line to that hood's own streets (FM-83); genuine
  disagreement still refuses. The corner is clicked only on a POSITIVE book
  icon match (FM-43, masked-SQDIFF, threshold 0.90, miss-safe); an unserved
  corner DEFERs while untouched and holds once anything was clicked; the
  Settings panel is dismissed, not waited out. In a playground the Back
  button is not drawn → Go Home detour (FM-31), unless the reset context is
  in-place (FM-48: battle-RUN etc. — missing button + a read positively
  naming the hub completes in place). **A completed reset READS where it
  landed** (FM-82): an OBSERVED landing resolves street-first, a PREDICTED
  one playground-first — getting that backwards is worse than not reading; a
  reset with no reading still localizes to the playground the current graph
  hangs off (FM-63). Every bot-driven book read must appear in the loop's
  `panel_blocked` list (FM-22); `panel_blocked` pauses clocks but the battle
  check preempts it (FM-30).

### Combat (`ttbot/combat/`)

**docs/COMBAT.md.** Battle UI v2 is the default (`--battle-ui v1` restores;
every recording on disk is v1). Load-bearing rules:
- **The health bar is the only entry point into a cog plate** — return the
  WHOLE bar, key on its invariant height (gating on the fill was the "blind
  from round 2" bug). Every reference capture shows full health; never assume
  a reader that passes them handles a damaged cog.
- `find_panel` also asks WHERE (FM-68): the battle UI is a centred HUD block
  in the middle band — an orange shopfront passed every colour/size/aspect
  test. Second layer: a fight with no battle-UI evidence (`saw_battle_ui`)
  publishes nothing.
- The target-selection panel is found by its BUTTONS (orange box CONTAINING a
  blue arrow, ≥ `TARGET_MIN_BUTTONS` 2, size agreement, centred row —
  measured to 0 false positives over 188k frames), sorted left-to-right,
  button i selects roster cog i.
- Group gags are transcribed from open-toontown's own `isGroup` table, never
  reasoned about; an unknown gag "needs a target" (the recoverable
  direction); a stray panel with no pending gag gets BACK, a pending
  no-target gag aims at cog 0.
- `cog_roster.py`: identity is a monotone alignment on the row (never an
  index); `alive` is sorted on `bar_x` — **a joining cog always arrives on
  the LEFT**; defeat needs a plate missing from 2 consecutive roster-bearing
  observations; an EMPTY read is ignored. `MultiCogPolicy` LOCKS a roster
  key, so `focus` picks the opening target and re-targets after kills only.
- `fought` (was our toon ever offered a turn) gates the tally — FM-81: the
  battle UI outlives the fight and re-entry echoes banked phantom defeats.
  **The re-entry itself is still open.**
- The battle EXIT asks whether the F1 panel is on screen: 3 of 4 rows, OR
  ≥ `EXIT_PARSED_ROWS` (2) parsed with registered baselines (FM-37/FM-45 —
  a standing toon's margin-starved digit reads the same every frame).
- `combat_policy`: the LEVEL match outranks the track preference.
- `battle_report.py` is the combat→task seam: the verdict is LENIENT (only
  evidence actually read may reject, FM-20), the gag read is STRICT, and
  stale-but-corroborated beats fresh-but-unchecked (FM-40 — an empty bag is
  not an unreadable one; every emptied cell prints a legible 0).

### Tasks (`ttbot/tasks/`)

**docs/TASK_READER.md.** Must run torch-free.
- The card's KIND comes from its icon-band label (`from:`/`to:`/`Return
  to:`/`by:`), not its heading; a pale-green poster is COMPLETE whatever it
  says. Header templates are weak — `classify` prefers candidates covering
  0.70 of the strip (FM-44) — and `parse_card` still takes the argmax with
  **no margin test** (known open).
- The WANTED target vocabulary is CLOSED: an unmatched body is a failed READ,
  `supported=False` (FM-71). A RECOVER card's unread `from:` stays a generic
  hunt — that asymmetry is deliberate and tested.
- "Playground" is a LOCATION LINE (`vocab.PLAYGROUND_SLOT`) and consuming it
  sets NOTHING. A refused card says WHY (`_task_card_is_routable`).
- Layout is read positionally; roll shadows, clipped descenders and the next
  card's ink are all known line-finder traps (FM-63/FM-78 — `_reaches_middle`,
  `_edge_sliver`).
- `task_executor`: **always constructed** (it turns terminal states into
  "park in IDLE"). VERIFY trusts the book's N/M over its own tally; one book
  trip answers verdict (poster colour first) + refresh; a battle interrupting
  VERIFY or a return leg is FLED (FM-30). RECOVER and fishing hunts are
  `count_known=False` — the card GONE is the completion; an empty read is
  "cannot tell", never "gone". A finished task is refused for re-activation
  (FM-22); `offer_plan` is how a deliberate re-run comes in.
- `task_resolver` searches extracted doors first and joins to graph nodes
  **closest-pair-first, never by name**; resolve reads are cached keyed on
  graphs.json's mtime (Graph Studio rewrites it mid-run).

### Indoors (`ttbot/indoor/`)

No new FSM state — an interior is another graph; `indoor_visit.py` is the
pure sequencer (ENTERING → CAMERA → LOCATING → APPROACHING → AT_NPC →
LEAVING → EXITED) and EMITS actions the caller performs; it never presses a
key. Camera taps go through `street_runtime.tap_key` (the KeyController gate
is off on exactly these ticks).
- The camera cycle is Tab ×5 in / ×3 out; `--no-tab` turns BOTH ends off
  together, `camera_owed` included (a half-walked cycle is the failure mode).
  A reset out of a building owes the camera back before resuming.
- LOCATING identifies the building from the spawn pose BEFORE the toon moves
  (`match_interior`): two refusal strengths — nothing within 12 units is
  FINAL; a runner-up within 2 units is ambiguity, retried then driven with
  "check me". Named-door interiors are excluded from the unnamed pool (the
  gag shop and indoor0 share a spawn point — that exclusion is load-bearing).
  A blind LOCATING wiggles — **a TURN, never a step** (a step corrupts the
  spawn match); a blind timeout with ONE candidate drives it anyway.
- Conversation end is READ from the UI (`indoor_ui.identify` +
  `npc_interaction`), never inferred from the coordinate panel alone (wrong
  for two of the three screens). Panels outrank the balloon; a balloon is
  actionable only with a page button (forward arrow / close cross / gold
  rollover — one button, three images); **park the pointer after every
  dialogue click** (FM-41/46 — the bot's own cursor triggers rollovers and
  occludes 9 px glyphs).
- One action per APPEARANCE of a UI; `reading=None` means "I did not look";
  RETURN panels are taken unparsed (refusing strands the toon), CHOICE panels
  must parse AND route; just-for-fun blocks ACCEPT, never HAND-BACK (FM-64);
  an empty gag order still clicks Done (that button restores the readout).
- An NPC that answers with nothing is bumped again (FM-80): bounded reverse
  (clock + 8 units displacement + 6 units from spawn), suspended by anything
  observed, `max_npc_retries` before the give-up clock.
- Everything degrades to "park and wait for the user" — and a HOPELESS park
  escalates into the ordinary reset after `give_up_s`, with `_after_reset`
  resuming from the playground on the `max_resets` budget.
- `building_exit.py` counts door blackouts and NOTHING else — never the
  coordinate lock (interiors have their own frame; waiting for a lock
  deadlocks). `CurrentArea` is moved by the CALLER at both ends of a visit
  (FM-32).

### Fishing (`ttbot/fishing/`)

**docs/FISHING.md.** Same vision / actions / session three-way split; the
loop performs relayed actions because it owns the mouse. `--fishing-live` is
its own flag.
- **Everything hangs off the 27 px Cast disc, drawn on the SCREEN, not the
  toon** (FM-88 — the reader spent three sessions on the toon's shoe;
  `CAST_SEARCH_FRAC` is the fix). Saturation is a LADDER (strict → pale →
  GOLD, the whole time a line is in the water — refusing gold walks the toon
  off the dock mid-catch).
- The cast aim is fitted on live (release → landing) pairs
  (`POINTER_TO_LANDING`, median error 7.3 px) — never the gold arrow. Do not
  add target-leading until per-cast catch attribution exists (the direct test
  is confounded; docs/FISHING.md "The aim, measured").
- One click per appearance, with a 2 s missed-click re-arm; the exit is
  checked BETWEEN casts, never mid-card; an unreadable jar decrements a local
  counter (stopping early costs a cast; never stopping costs the session).
  Every give-up ESCALATEs and latches.
- Pond and fisherman are graph nodes first (`fishing*` / `fisherman`
  labels), extracted props second — **the graph WINS where it has an
  answer** (different boards, not the same doorway). `HAZARD_PROPS` matches
  by prefix. All six ponds routable; none fished live.

### START gate + restock (`gag_stock.py`, `gag_reader.py`, `preflight.py`)

- Sufficiency: both attack tracks at/below 1 at `stock_level_for` (per-track,
  highest unlocked capped at 3 — a flat level is wrong for every new toon).
  **`pouch_full` answers TRUE** — a shop trip cannot improve a full pouch.
- Restock is top-down by RANK across **ALL seven tracks**; the screen's
  grey-out is the only carry-limit answer that exists; a rank is LEVELLED
  before it is raised; one click per cell per pass; the badge says how many
  clicks LANDED (an unread badge is credited, never topped up — an over-buy
  spends unrefundable jellybeans).
- **`GagStock.unlocked`, never the keys of `counts`, is what the toon HAS**
  (FM-35). A track that read NOTHING is UNKNOWN, not zero (silence is
  usually a full pouch; whole numbers >9 abstain). Badge digits are matched
  one at a time (saturation-masked at 110), a "1" by ASPECT
  (`NARROW_GLYPH_ASPECT`), and the argmax needs `MIN_DIGIT_MARGIN` 0.025
  (FM-50 — 0/6/9 are the same ring at badge size).
- Pouch capacity is read against a closed vocabulary (`POUCH_SIZES`,
  slash-anchored); the carried total is deliberately NOT read (a prefix
  template matches the tail of a longer number).
- A locked cell is not "not blue" — it is painted in its OWN row's bar
  colour, and SOUND's bar IS blue. (`is_cell_unlocked`, both in `indoor_ui`
  and `gag_reader`.)
- HEAL is a refusal TIME fixes — callers must not treat it as a failed
  attempt (FM-34). The mid-run gate (`maybe_start_midrun_restock`, FM-49)
  applies the same rule on driving ticks; it must run AFTER `post_update`
  and a started trip ends the tick. The detour `hold`s the executor —
  skipping that drove to the task anyway / exited at the shop door.
  `--restock-gags` is one-shot, cleared only once the detour is DRIVING.

### `--auto` (`ttbot/mission/auto_pilot.py`)

The default; a lap is INIT → pick → START via the same closures the dashboard
buttons call. `--idle`, `--mission`, `--task-mission`, `--no-auto` opt out;
**`--inject-task` does NOT** (it parks in IDLE, where the provider is
polled); a bad inject path is a startup `parser.error`; unknown JSON keys are
named (the schema is closed and silently drops them). The remembered list is
dropped the moment the bot moves; **one repeat guard** keyed on the option
LABEL (never the slot); the first RUNNABLE option, not the first. Every
give-up parks and says why; none ends the run. docs/DASHBOARD.md.

### Dashboard

`navigation_visualizer.py` renders (knows nothing about windows); the shell
is `--dashboard-backend` — cv is the default (Tk measured 10 fps slower
live). **The map column is the MODEL fitted to the zone**: region bounds when
a region is passed (no graph overdraw), graph bounds otherwise, no
units-per-pixel clamp. docs/DASHBOARD.md (incl. the `--idle --inject-task`
two-stage confirm).

### Supervisor (`tools/run_bot_supervised.py`)

**Unattended runs go through the supervisor, never bare navigate_mission** —
what ends a night is the CLIENT (disconnect modals, the AFK sleep kick, a
frozen world). It dismisses modals by SHAPE (cream box on a dark screen with
a blue OK disc — content varies), drives launcher → picker → playground in
any order, restarts a stood-down bot after 7 min, restarts the client on a
world freeze, and answers the launcher's Win32 crash dialog the Win32 way.
The bot's toon is picker slot 1, top-left (`TOON_CARD_FRAC` — a constant to
change when the toon moves slots); `is_toon_picker` is structural (all six
grid cells saturated). Its own DPI-awareness call is load-bearing.

## Load-bearing conventions

- Angles: positive heading error / bearing = steer LEFT. Game heading 270°
  = math 0° (+X). Camera FOV ≈ 70°.
- The avoidance↔follower seam: `heading_bias := chosen_target_bearing −
  route_heading_error`, so the merge `error = command.heading_error + bias`
  reproduces the planner target exactly. Don't break this identity; the
  recorder, replay and visualizer all depend on the `AvoidanceState` shape.
- Telemetry (`telemetry.jsonl`) schema changes must be **additive** so old
  recordings keep replaying.
- Steering constants live on `GapPlanner` / `CogAvoider` / `PathFollower`
  `__init__` kwargs. `far_height_fraction` 0.045 is screenshot-calibrated —
  don't retune casually.
- UI calibration provenance: task UI constants come from Realms captures
  (user confirms identical to TTR); the **battle** UI differed and was
  recalibrated on real TTR captures
  (`reference_ui/combat/ttr_screenshot_accurate.png` is the authority).
  Remaining risk everywhere is coverage: UI states no reference ever showed.
- FSM internals belong to the contracts layer — new recovery features plug in
  via `mission_contracts` protocols at the marked seam (docs/INTEGRATION.md).
- Regression recordings for the fatal failure modes: 20260722-025914 (FM-2),
  20260722-034922 (FM-4), 20260722-042637 (FM-7) — rerun after avoidance
  changes; "target-outside-gap violations" must stay 0.
- **docs/MILESTONE.md is the goal tracker — keep it updated.** Observation
  comes before debugging: watch the run (docs/WATCHING.md, `/observe`) before
  forming a hypothesis and again after the change.

## Current state & next steps

The full workflow runs live end to end under `--auto` + the supervisor: INIT
→ pick → drive → fight/visit/restock → verify → ack → next task. In order:

1. **Cross-Toontown first live run** (docs/CROSS_TOONTOWN.md "The first live
   run"): the whole game is extracted and routable, and not one zone outside
   TTC has been driven. First run: `--record`, TTC → Donald's Dock, three
   crossings, one ungraphed; watch for `nav: <zone> has no hand graph`;
   capture a location box per hood (§6 — the location templates are
   calibrated on TTC boxes only, and a misread is now a wrong graph key, not
   a refusal).
2. **Panel tracking has never been driven live** (FM-85,
   docs/COORDINATE_DETECTOR.md): the first watched run is a MEASUREMENT —
   `coord-lock`, `reckon %`, the tick budget (~4.1 ms tracked vs ~2.2
   calibrated), and whether a scan ever adopts a non-panel.
   `--no-panel-tracking` and `--coord-detector v2` are independent ways back.
3. **coord v2/v3 coverage** (docs/COORDINATE_DETECTOR.md): the default held
   its watched run; still uncovered — fishing's low camera, an interior
   other than indoor1, a second cog defeat + VERIFY trip, playground legs.
   `--coord-detector shipped` is the one-flag way back.
4. **Out of runnable tasks is a USER decision**: just-for-fun WANTED cards
   are parseable, completable generic hunts the bot refuses by rule; letting
   them through spends a task slot on something that doesn't advance the
   story — not a fix to apply unattended. The TTC playground doors all route
   now; the first watched run there should be a VISIT to a playground
   building. Check this before reading a quiet night as a failure.
5. **COORDS_LOST wedge → RECOVER_STUCK remap**: diagnosed (a street
   COORDS_LOST is usually a wedge and the reset costs ~40 s where unstick
   costs 3), tried, and backed out — 21 tests enter RESET through
   COORDS_LOST and it is the only anomaly that targets RESET. Give RESET its
   own test entry point FIRST, then move the mapping.
6. **Missing captures**: non-green health bars, sad state, reward screen,
   book non-map pages, gag shop straight after Done, more CLOSE-cross and
   small-balloon coverage, a forward-arrow rollover (never yet seen).
7. Standalone street tests: `navigate_street --target-door <id>`,
   `--home-cog any`.

Known deferred: FM-15 (a joined battle's blind window — the dangerous half is
fixed; what remains is waiting out an unexplained coords loss ~30 s, and
FM-68 makes "widen battle detection" more expensive than it looks), FM-16
(shifted camera needs a sprint double-tap), FM-17 (successful RUN escalating
into a full reset), FM-20's remaining info-panel hook (fills
`BattleReport.cog_names`, no call site changes), the Shticker book's sticky
page state (a book left on Options derails INIT and every reset), and
`place_beside` sizing against the full screen rather than the work area.

## Docs index

- **docs/MILESTONE.md** — the goal tracker; keep it updated.
- **docs/NAVIGATION.md** — the model-based navigator; read before touching
  steering.
- **docs/CROSS_TOONTOWN.md** — driving hoods other than TTC (built, never
  driven).
- **docs/COORDINATE_DETECTOR.md** — where the reader looks, the three
  profiles, FM-76/77/79.
- **docs/INTEGRATION.md** — FSM contracts + file ownership.
- **docs/FAILURE_MODES.md** — every FM-XX with its evidence.
- **docs/COMBAT.md**, **docs/TASK_READER.md**, **docs/BOOK_RESET.md**,
  **docs/FISHING.md**, **docs/DASHBOARD.md**, **docs/RECORDING.md**,
  **docs/GRAPH_STUDIO.md**, **docs/GRAPH_SCHEMA.md**,
  **docs/NAMETAG_YOLO.md**, **docs/DOOR_NAMES_HANDOFF.md**,
  **docs/WATCHING.md** (`tools/watch_incident.py` — observing comes before
  debugging).
- **docs/CLAUDE_MD_ARCHIVE.md** — verbatim snapshot of this file before the
  2026-08-11 condense; the deep history and measurements for everything
  above.
- Not current work: docs/PERF_HANDOFF.md (resolved; §2's `--f1-settle` A/B
  is the one live item left), docs/HANDOVER_COORD_SIGN.md (resolved as
  FM-42; cited by tests), docs/TTC_NAVIGATION.md (standalone prober, not the
  driving path).
