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
- [ ] Improve (better templates, a trained classifier head, or both);
      ask the user for targeted captures if needed.

## M7 — Full loop

- [ ] Wire everything into the autonomous loop.
- [ ] Long-run stability: multi-task sessions with recovery.
