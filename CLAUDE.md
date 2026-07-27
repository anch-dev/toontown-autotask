# CLAUDE.md

Vision-driven bot for Toontown Rewritten on Windows. Everything is read off
the screen (dxcam capture, OCR of the F1 coordinate panel, YOLO nametag
detection, template-matched UI text) and driven by synthetic keys/clicks.
No memory reading or injection, ever.

## Environment & commands

- Python: always the venv — `.\venv\Scripts\python.exe` (PowerShell).
- **paddle/torch import order is load-bearing**: torch MUST be imported
  before paddle (their cuDNN builds clash; the loser dies with WinError
  127). navigate_mission gets this right because `CogPipeline` is built
  first. paddle is the CPU wheel (`paddlepaddle` 3.3.1) and needs
  `enable_mkldnn=False` — its oneDNN path cannot run PP-OCRv5 detection and
  fails to *empty text*, not to an error. Nothing on the driving path needs
  paddle at all.
- Tests: **no pytest installed** — use unittest:
  `.\venv\Scripts\python.exe -m unittest discover -p "test_*.py"`
  (~647 tests; 2 skip without GPU/model files).
- Live runs need the game + GPU and are done by the user. Claude verifies
  offline via recordings: `replay_recording.py <dir> [--rerun|--view|--export-annotated]`.
- `recordings/`, `debug_frames/`, `eval_out/` are local-only — never commit.
- Do not commit anything unless asked.

## Architecture map

Perception → planning → keys, one tick at a time:

- **Capture / perception**: `dxcam_capture.py`, `window_capture.py`;
  `coordinate_detector.py` (OCR of the F1 panel → position + heading —
  works indoors too, in the interior's own coordinate frame);
  `cog_tracker.py` + `cog_detector.py` (ONNX YOLO on cog nametags);
  `nametag_classifier.py` (**recalibrated 2026-07-27** against
  `nametag_ground_truth.json`, 144 hand-read real detections — the first
  independent ground truth it has ever had: 64% recall / 0 wrong / 0 false
  IDs at 0.9 ms, up from 28% / 15 wrong at 1.65 ms. The old "0
  misclassifications" claim came from `labels_out/crops`, whose labels are
  produced by the same matcher — **never trust that set for accuracy**. The
  cog vocabulary is now DERIVED from `COGS` × `level_range`, not hand-typed;
  the hand-typed one silently omitted Bloodsucker, a third of all cogs seen.
  See NAMETAG_YOLO.md "In-the-wild classifier evaluation"); `cog_identity_log.py` (pure — decides WHEN to
  spend a ~2.3 ms classification and remembers the verdict per track, so the
  dashboard can name cogs for ~0.03-0.09 ms/tick amortised; feeds
  `AvoidanceState.threats[i].name/.level` and the COG LOG panel);
  `laff_reader.py` (overworld laff dial, cheap, ~1 Hz).
- **Navigation**: `graphs.json` + `graph_io.py` (streets graphed so far:
  loopylane, ttc, altoavenue, seaweedstreet; schema in GRAPH_SCHEMA.md);
  `navigation.py` (GraphPlanner routes — incl. virtual attachment of
  edgeless door targets to their corridor; PathFollower steers, incl. the
  cruise progress gate).
- **Cog avoidance + homing (VFH)**: `gap_planner.py` — pure module; cogs,
  corridor walls and shop doors paint blocked bearing-wedges over ±100°,
  steering targets the free gap nearest the route pull. `cog_avoidance.py`
  keeps threat assessment, the opt-in ghost memory (`--ghost-danger`), and
  the homing mode (`set_home_target` — locked target's wedge un-painted,
  its bearing becomes the pull; `--home-cog` on navigate_street).
  `door_avoidance.py` is the key-level door veto, with a `target_door`
  whitelist for deliberate entry (`navigate_street --target-door <id>`).
- **Mission FSM / integration seams**: `mission_contracts.py`
  (AnomalyDetector/StateHandler protocols, TickSnapshot, HandlerResult,
  BotStatus, AnomalyKind→state map) — the contract layer, documented in
  **INTEGRATION.md** (read it before touching the FSM). `navigate_mission.py`
  owns the MissionRunner FSM: ACQUIRING/DRIVING/ENTERING_TUNNEL/TRANSITION
  + IDLE/BATTLE/RECOVER_DOOR/RESET; recovery modules register detectors +
  handlers ONLY in the marked `wave-2 registrations` seam in `main()`.
- **Where the toon is** is `runner.current_area.graph_key` (CurrentArea):
  seeded by the INIT book read, then by every zone transition. It is the
  STREET graph when the toon is on a graphed street, NOT the playground —
  `task_missions.build_task_mission(dest, current_graph=...)` keys the
  approach legs off it (already there / walk out of the playground / walk off
  the wrong street first), so every leg plans in the frame it runs in.
- **Recovery modules** (all default-ON flags): `battle_handler.py`
  (bump-a-cog → fight via combat stack, 2+ cogs → run away → reset chain;
  real clicks gated behind `--battle-live`, default OFF); `door_recovery.py`
  (wrong shop door → 180° turn → walk out → reacquire); `watchdogs.py`
  (stall / coords-lost / laff-floor-10 detectors → RESET); `book_reset.py`
  (Shticker book: open → map page → read "You are in:" location → Back to
  Playground; the universal reset AND a ground-truth location sensor;
  BOOK_RESET.md). Every completed RESET parks in IDLE with controls off.
- **Combat (recalibrated on real TTR captures 2026-07-24)**:
  `combat_vision.py` (BattleState: phase, gag grid, per-cog level plates +
  health bars, laff, timer, total gags; `read_cog_info_panel`,
  `detect_run_confirmation`); `combat_policy.py` (`ThrowSquirtPolicy` —
  level-matched throw→squirt for one cog, RUN for 2+); `combat_actions.py`
  (fraction-calibrated clicks incl. `run_away`, dry-run-able);
  `combat_controller.py` (`run_battle`). COMBAT.md has remaining coverage
  gaps (target-selection UI, non-green bars, sad state, reward screen).
- **Tasks**: `task_reader.py` + `task_vocab.py` (End-key frame → `Task`;
  TASK_READER.md; must run torch-free — PaddleOCR/torch cuDNN conflict);
  `task_executor.py` (task → legs → ack; **always constructed**, dormant with
  no task — it is what turns a terminal DONE/FAILED into "park in IDLE", and
  without it those states break the live loop and the process exits; a
  completed RESET resumes the task from the playground rather than failing it);
  `task_provider.py` (protocol) + `live_task_reader.py` (presses End) +
  `scripted_tasks.py` (JSON injection, `--inject-task`, round-trip
  task↔JSON) + `task_resolver.py` (Task → ResolvedDestination via
  graphs.json doors + `street_cog_spawns.json` suit splits).
- **Dashboard / tooling**: `navigation_visualizer.py` renders the view (gap
  strip, coordinate crop, cog/battle panel, and the rightmost COG LOG column —
  the last 5 cogs and how the classifier named them) as a BGR ndarray and knows
  nothing about windows. The **shell** is picked by `--dashboard-backend`: `dashboard_cv.py`
  (`CvBotWindow`, the **default** — control panel drawn as a composited column,
  `cv.imshow` + `setMouseCallback`) or `dashboard_ui.py` (`BotWindow`, Tk). They
  share one interface, so navigate_mission swaps a class name and nothing else.
  **cv is the default because Tk measured slower live**: 20 fps on a street vs
  30 with `--no-visualization` (2026-07-27). Nothing is drawn over the graph on
  either — `render(bot_status=None)`, readouts live in the panel column.
  DASHBOARD.md has the `--idle --inject-task` two-stage confirm workflow.
  `graph_studio.py` (GRAPH_STUDIO.md); `replay_recording.py`.

Docs index: MILESTONE.md (**the goal tracker — keep it updated**),
INTEGRATION.md (FSM contracts + file ownership), FAILURE_MODES.md,
RECORDING.md, COMBAT.md, TASK_READER.md, BOOK_RESET.md, DASHBOARD.md,
GRAPH_STUDIO.md, GRAPH_SCHEMA.md, NAMETAG_YOLO.md, COORDINATE_DETECTOR.md.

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
  __init__ kwargs. `far_height_fraction` 0.045 is screenshot-calibrated
  (2026-07-24) — don't retune casually.
- UI calibration provenance: task UI constants come from Realms captures
  (user confirms identical to TTR). The **battle** UI turned out to differ
  from Realms and was fully recalibrated on accurate TTR captures
  (2026-07-24, `reference_ui/combat/ttr_screenshot_accurate.png` is the
  authority). Remaining risk everywhere is coverage: UI states no
  reference ever showed.
- navigate_mission.py FSM internals belong to the contracts layer — new
  recovery features plug in via `mission_contracts` protocols at the
  marked seam; see INTEGRATION.md's ownership map.
- Regression recordings for the fatal failure modes: 20260722-025914
  (FM-2), 20260722-034922 (FM-4), 20260722-042637 (FM-7) — rerun after
  avoidance changes; "target-outside-gap violations" must stay 0.

## Current state & next steps (2026-07-26, after two live sessions)

The dashboard workflow runs live end to end: INIT → pick a task → START →
drive → fight → re-read progress. A VISIT task has been completed unattended
(Silly Street, The Laughin' Place) and a WANTED cog hunt banks defeats. Two
live sessions and nine fixed bugs are logged in **MILESTONE.md** — read that
before starting a new live run; it also carries the measured loop budget.

Next, in order:

1. **Unstick recovery** — the top blocker for an unattended cog hunt. The toon
   walks into street geometry, the stall watchdog's only answer is a full
   return-to-playground reset (the executor now resumes rather than giving up,
   but the run still loses a minute). Wants a bounded back-up-and-turn nudge
   at the `mission_contracts` seam before escalating.
2. **The live lag was the Tk shell — largely RESOLVED 2026-07-27.** The
   `--no-visualization` experiment settled it: 20 fps on a street with the Tk
   dashboard, 26 in a playground, **30 with the dashboard off** — and 30 was
   what the pre-tkinter OpenCV dashboard gave. So the dashboard *was* the
   regression, and the offline harness simply never modelled Tk's live repaint
   cost under a saturated DWM (PERF_HANDOFF.md §1). The fix is `dashboard_cv.py`,
   now the default backend. **Verify the fps on a live street leg** — the render
   itself (~7 ms with live args) is still on the loop thread and has grown since
   `0e985dc`; if it lands under 30, `--dashboard-fps 15` is the knob. Still
   worth doing: the `--f1-settle 0` vs `0.02` vs `auto` A/B (handoff §2 — it is
   about steering *staleness*, not frame rate, and fps cannot show it).
3. Missing captures: battle target-selection UI (blocks 2+-cog fighting),
   non-green health bars, sad state, book non-map pages.
4. Door targeting (`navigate_street --target-door <id>`) and homing
   (`--home-cog any`) as standalone street tests.

Known deferred: M4 interiors + NPC dialogue, Punchline Place has a graph but
no labelled tunnel (so no route back out of it), cog-hunt identity (any won
battle counts). Nametag classification was fixed 2026-07-27 (NAMETAG_YOLO.md);
what remains there is recall on tags the F1 info bubble covers — the bot's own
coordinate readout eats a third of the remaining abstentions — and the
detector's own false positives on street geometry, which is a YOLO issue, not
a classifier one.
Robustness gaps: the Shticker book's page is sticky state the bot neither
reads nor normalises — a book left open (worse, left on Options → Video) by a
killed run derails the next INIT *and* every book reset; and `place_beside`
sizes against the full screen rather than the work area.
