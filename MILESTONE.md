# Development milestones

This file is the maintained goal tracker for the bot. The top unchecked
milestone is the current one. Update it as work lands.

## Target: the autonomous loop

Figure out where to go, go there, repeat — with task OCR deciding the
destination, graph navigation getting there, cog detection avoiding (or
seeking) fights, and a state machine noticing when anything goes wrong.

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
      Constants live on `GapPlanner` + `CogAvoider`. Live re-validation on a
      danger loop pending.
- [ ] Unified bot-state dashboard: one window with state, graph + route,
      position/heading, cog detections, key states, per-channel health.
- [x] Graph schema v2: node `type` (tunnel/door/waypoint), `building` name,
      `avoid` flag — so the finalized graphs land in their final format.
      See GRAPH_SCHEMA.md for the format and editor controls.
- [ ] Door navigation in the corridor model: door nodes may be placed on a
      corridor boundary without graph edges. When door targeting is enabled,
      attach the requested door virtually to its containing corridor for that
      route only; non-target doors must remain unavailable as transit nodes.
      Until then, isolated doors are ignored by backbone-connectivity
      validation and are not expected to be navigable targets.
- [ ] Stress-test on the dangerous graphs; catalogue failure modes.
- [ ] Recovery: anomaly detection (BATTLE_ENTERED, COORDS_LOST,
      UNKNOWN_LOCATION), recovery escalation ending in Shticker book →
      Return to Playground.
- [ ] Iterate avoidance until it is smooth on the stress runs.

Exit criteria: dangerous-graph runs complete or recover on their own; the
failure-mode catalogue is empty or has mitigations; avoidance looks smooth.

## M2 — Orchestrator state machine

Partially landed ahead of schedule: `navigate_mission.py` + `street_runtime.py`
(2026-07-21) provide the multi-leg MissionRunner FSM — ACQUIRING / DRIVING /
ENTERING_TUNNEL / TRANSITION with black-screen transition detection,
post-transition reacquire grace, and honest timeout fail-stops.

- [x] FSM core: NAVIGATE, TRANSITION (black screen), arrival handling,
      drive-through tunnel entry, leg cycling (MissionRunner).
- [ ] Anomaly states from M1 recovery (BATTLE_ENTERED, COORDS_LOST,
      UNKNOWN_LOCATION) folded into the FSM.
- [ ] Retire legacy `main.py` loop.

## M3 — Task acquisition

Task icons are fixed, so this needs no user intervention — capture the task
panel ourselves and pick a solid OCR approach for the text.

Scaffolding note (2026-07-21): TTR was down, so UI reference screenshots come
from Toontown Realms first. Realms is a different client — use its screenshots
to design the framework (regions, fields, parse structure, API), but every
exact ROI/threshold is a TTR-calibration TODO until verified on TTR captures
at the bot's game resolution.

- [ ] End-key / Shticker task page OCR → structured task.
- [ ] Task → destination resolution (NPC building lookup / cog street choice).
- [ ] "No task" → nearest Toon HQ behavior (task pickup itself needs M4
      indoor NPC interaction).

## M4 — Indoor navigation + NPC interaction

Once through a door, the toon must reach the NPC and click through dialogue.
Gates BOTH task turn-in (visit-NPC tasks) and task pickup at Toon HQ, so it
sits between task acquisition and combat.

- [ ] Verify the F1 coordinate panel works inside interiors (screenshot).
- [ ] Interior navigation: interiors are small standardized rooms — per-type
      micro-graph or fixed walk-to-NPC script; NPC nametags as a beacon if
      needed.
- [ ] Dialogue detection + click-through (speech panel region, next/exit
      buttons, task-choice selection at HQ).
- [ ] Exit the building reliably (door back onto the street/playground).

## M5 — Combat module, TTC level

Battle UI is a fixed layout — split the screen into regions so each button and
gag is directly clickable. No user intervention expected beyond reference
screenshots. Same Realms-vs-TTR calibration caveat as M3.

- [x] Battle UI detection (entry/exit, gag menu state) — combat_vision.py,
      BattleState from red-panel anchoring + Impress BT template reading.
- [x] Screen-region map for buttons/gags: combat_actions.py (fraction-based
      clicks) + the CombatPolicy plug-in contract in combat_policy.py.
- [x] Simple TTC-level strategy on top of the API (SimpleTTCPolicy) +
      combat_controller.py turn loop. See COMBAT.md TODOs — top gap: the
      target-selection UI has no reference capture; click_cog_target is an
      unverified stub until one exists.
- [ ] Laff/gag restock triggers.
- [ ] TTR re-verification of all Realms-calibrated regions (COMBAT.md list).

## M6 — Cog nametag classification improvement (may need user help)

The YOLO detector is reliable; classification of which cog is not. Needed for
find-and-defeat tasks.

- [ ] Evaluate current template classifier's real accuracy on recordings.
- [ ] Improve (better templates, a trained classifier head, or both);
      ask the user for targeted captures if needed.

## M7 — Full loop

- [ ] Wire everything into the autonomous loop.
- [ ] Long-run stability: multi-task sessions with recovery.
