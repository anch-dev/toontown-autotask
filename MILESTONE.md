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
- [ ] Unified bot-state dashboard: one window with state, graph + route,
      position/heading, cog detections, key states, per-channel health.
- [x] Graph schema v2: node `type` (tunnel/door/waypoint), `building` name,
      `avoid` flag — so the finalized graphs land in their final format.
      See GRAPH_SCHEMA.md for the format and editor controls.
- [ ] Stress-test on the dangerous graphs; catalogue failure modes.
- [ ] Recovery: anomaly detection (BATTLE_ENTERED, COORDS_LOST,
      UNKNOWN_LOCATION), recovery escalation ending in Shticker book →
      Return to Playground.
- [ ] Iterate avoidance until it is smooth on the stress runs.

Exit criteria: dangerous-graph runs complete or recover on their own; the
failure-mode catalogue is empty or has mitigations; avoidance looks smooth.

## M2 — Orchestrator state machine

- [ ] FSM tying it together: NAVIGATE, TRANSITION (black screen),
      ARRIVED-verification, anomaly states from M1 recovery.
- [ ] Retire legacy `main.py` loop.

## M3 — Task acquisition

Task icons are fixed, so this needs no user intervention — capture the task
panel ourselves and pick a solid OCR approach for the text.

- [ ] End-key / Shticker task page OCR → structured task.
- [ ] Task → destination resolution (NPC building lookup / cog street choice).
- [ ] "No task" → nearest Toon HQ behavior.

## M4 — Combat module, TTC level

Battle UI is a fixed layout — split the screen into regions so each button and
gag is directly clickable. No user intervention expected.

- [ ] Battle UI detection (entry/exit, gag menu state).
- [ ] Screen-region map for buttons/gags + simple gag selection and clicking.
- [ ] Laff/gag restock triggers.

## M5 — Cog nametag classification improvement (may need user help)

The YOLO detector is reliable; classification of which cog is not. Needed for
find-and-defeat tasks.

- [ ] Evaluate current template classifier's real accuracy on recordings.
- [ ] Improve (better templates, a trained classifier head, or both);
      ask the user for targeted captures if needed.

## M6 — Full loop

- [ ] Wire everything into the autonomous loop.
- [ ] Long-run stability: multi-task sessions with recovery.
