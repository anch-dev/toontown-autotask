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
  `dead_reckoning.py` (pure, stdlib-only — when the panel goes unreadable or
  reads a teleport, integrate the toon forward on the keys the bot is HOLDING
  instead of reporting it lost. Armed by a real lock, expires after
  `--dead-reckoning` seconds, default 3.0. Applied at ONE seam,
  `Perception._bridge`, which substitutes a `ready`/un-`lost` `CoordinateFix`
  so the follower, gap planner, door guard and FSM keep driving without knowing
  the bridge exists. The motion model is measured AND scored against the local
  recordings by `evaluate_dead_reckoning.py` — 20.5 units/s, 91 deg/s, ~2.9
  units of drift after a full 3 blind seconds of real driving. **Two consumers
  must see through it and both are wired explicitly**: `fix.real_ready` ("the
  screen reported a pose") gates the battle detector — a fight IS a coordinate
  loss, so bridging it would walk the toon into the battle screen for 3 s —
  and the perf line's `coord-lock`, whose whole job is to expose the OCR
  degradation this hides; `TickSnapshot.dead_reckoned` stops `StallDetector`
  counting a reckoned pose as progress, because a toon wedged on geometry
  reckons forward at a full 20 units/s and would re-arm the very watchdog meant
  to catch it);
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
  loopylane, sillystreet, punchlineplace, ttc, altoavenue, seaweedstreet;
  schema in GRAPH_SCHEMA.md);
  `navigation.py` (GraphPlanner routes — incl. virtual attachment of
  edgeless door targets to their corridor; PathFollower steers, incl. the
  cruise progress gate).
- **Cog avoidance + homing (VFH)**: `gap_planner.py` — pure module; cogs,
  corridor walls and shop doors paint blocked bearing-wedges over ±100°,
  steering targets the free gap nearest the route pull. A locked homing target
  gets a lane cleared of **every** painter (`_clear_home_lane`), not just its
  own cog wedge — the graphed corridor is a narrow band and cogs wander the
  whole street, so walls and doors otherwise cover the cog the bot is trying to
  walk into (FM-14, second half). `cog_avoidance.py`
  keeps threat assessment, the opt-in ghost memory (`--ghost-danger`), and
  the homing mode (`set_home_target` — locked target's wedge un-painted,
  its bearing becomes the pull; `--home-cog` on navigate_street). A homing spec
  is a *label* plus an *allow-list of classifier names* (empty = `"any"`, which
  needs no classification), and the level floor is **lenient**: only a level
  actually read below it rejects. Both because the task's word and the
  classifier's word are different vocabularies — arming the card's literal
  `"Cogs"` is FM-14, where a generic hunt avoided every cog on the street.
  `task_resolver.homing_spec` is the one translation between them. Leniency is
  what makes the **lock re-check** load-bearing: the level pass needs a ~30 px
  tag, so a cog locked at distance is locked on `level=None` and its real level
  lands seconds later — `_update_home_lock` re-runs the spec against the locked
  track every frame and drops it the moment a READ contradicts it (FM-18, the
  live "homes into a level 2 while hunting 3+"). A regression to *unread*
  contradicts nothing and keeps the lock; that asymmetry is the whole design.
  `door_avoidance.py` is the key-level door veto, with a `target_door`
  whitelist for deliberate entry (`navigate_street --target-door <id>`).
- **Mission FSM / integration seams**: `mission_contracts.py`
  (AnomalyDetector/StateHandler protocols, TickSnapshot, HandlerResult,
  PlanFailure, the `wiggle_pulse`/`wiggle_sweep` motor primitives,
  BotStatus, AnomalyKind→state map) — the contract layer, documented in
  **INTEGRATION.md** (read it before touching the FSM). `navigate_mission.py`
  owns the MissionRunner FSM: ACQUIRING/DRIVING/ENTERING_TUNNEL/TRANSITION
  + IDLE/BATTLE/RECOVER_DOOR/RECOVER_LOCALIZATION/RESET/RETURNING; recovery
  modules register detectors + handlers ONLY in the marked
  `wave-2 registrations` seam in `main()`. **Adding a recovery is four edits**:
  an `AnomalyKind`, a row in `ANOMALY_TARGET_STATE`, a state constant added to
  `HANDLER_STATES` (which is what `update()` dispatches on — a hand-written
  tuple is how RECOVER_LOCALIZATION was first added and silently never
  ticked), and a registration. What a recovery may *report* is the same four
  outcomes as every other: BUSY (optionally steering, holding forward, or
  wiggling), DONE, DONE-with-`reset_graph` ("recovered, but somewhere else"),
  or ESCALATE.
- **The live loop's own state** is `NavigationResources` (graphs / planners /
  per-leg targets) and `DrivingState` (the route, the pose, the per-tick door
  readout, a one-tick-old `plan_failure`) — in `navigate_mission.py`, and the
  reason the tick body's steering is module-level `apply_directive_keys` /
  `drive_tick` / `plan_leg` / `steer_leg` / `tunnel_tick` instead of 150 lines
  of `main()` reading a dozen closure locals. They are unit-tested
  (`test_drive_tick.py`) — `main()` itself still is not, so anything moved out
  of it gains coverage it cannot otherwise have. `DrivingState`'s three
  invalidation rules are methods (`invalidate_route` / `clear_perception` /
  `begin_tick`) precisely because they were scattered assignments that went out
  of step. **RETURNING** is the one non-recovery handler state: a leg carrying
  `teleport_to` (built by `task_missions._return_leg`) is finished with the
  Shticker book's *Back to Playground* instead of by walking the street to its
  tunnel, since everything the toon wants in the playground — Toon HQ, the gag
  shop, the tunnel to a sibling street — is on the far side of that walk. It
  borrows the RESET handler and takes NO stub (`StopHandler` would report DONE
  without touching the book), so with no handler registered the leg is simply
  driven on foot as before.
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
  (stall / coords-lost / laff-floor-10 detectors → RESET);
  `localization_recovery.py` (the planner refused the position as off-graph →
  wiggle → re-plan → escalate after 2 attempts, FM-21. The cheap explanation is
  an **OCR misread**, so it is tested before the expensive one; verification is
  the runner's own retry, not a second planner, which is why the module needs
  no graph, planner or capture and is pure state over a clock);
  `book_reset.py`
  (Shticker book: open → map page → read "You are in:" location → Back to
  Playground; the universal reset AND a ground-truth location sensor;
  BOOK_RESET.md). Every completed RESET parks in IDLE with controls off.
  **Any bot-driven book read must appear in the loop's `panel_blocked` term**
  (`progress_reader` / `gag_reread` / `init_runner`): an open book covers the F1
  panel, and a reader missing from that list makes the runner fail the mission
  for coordinates the bot itself is hiding. `init_runner` was the one that was
  missing (FM-22); FM-12 is the same lesson through a different reader.
- **Combat (recalibrated on real TTR captures 2026-07-24)**:
  `combat_vision.py` (BattleState: phase, gag grid, per-cog level plates +
  health bars, laff, timer, total gags; `read_cog_info_panel`,
  `detect_run_confirmation`). **The health bar is the only entry point into a
  cog plate** — level text, `plate_bbox` and health all derive from its bbox, so
  losing the bar loses the whole cog. `find_health_bars` therefore returns the
  WHOLE bar (fill + depleted remainder) and keys on the bar's invariant HEIGHT;
  gating on the coloured fill's width read an empty roster for every damaged cog
  and was the "blind from round 2" bug fixed 2026-07-27 (COMBAT.md TODO 2).
  Every reference capture shows a cog at FULL health — never assume a reader
  that passes them handles a damaged one; `combat_policy.py` (`ThrowSquirtPolicy` —
  level-matched throw→squirt for one cog, RUN for 2+); `combat_actions.py`
  (fraction-calibrated clicks incl. `run_away`, dry-run-able);
  `combat_controller.py` (`run_battle`). COMBAT.md has remaining coverage
  gaps (target-selection UI, non-green bars, sad state, reward screen).
- **The combat→task seam**: `battle_report.py` (pure — stdlib + `gag_stock`,
  everything else duck-typed, so it tests with no cv2 and no game). Every
  resolved fight publishes a `BattleReport` on
  `BattleHandler.last_battle_report`, and `battles_resolved` is the
  once-per-fight edge callers diff against. It carries **what was fought** (the
  last parsed roster's levels; `cog_names` is in the shape and always None until
  the info-panel click lands, COMBAT.md TODO 1b) and **what it cost** (the gag
  bag). Two consumers: `task_executor._defeat_counts` runs it through
  `hunt_verdict` against the plan's `HomeTarget` so a cog READ below the task's
  level floor no longer banks a defeat (FM-20), and the live loop folds
  `report.gags` into `init_report.gags` so the next START's preflight gates on
  post-fight reality instead of a book survey the fight invalidated.
  **Combat reports, the caller judges** — `BattleHandler` stays task-agnostic
  and stdlib-only at import. Two asymmetries are load-bearing: the verdict is
  LENIENT (only evidence actually read may reject — an unread plate counts,
  exactly as the homing lock treats an unread level, FM-18), while the gag read
  is STRICT (the panel is gone by the time the battle exits, so the last legible
  grid is decremented by the gags CONFIRMED since — and a read the sticky-note
  total contradicts publishes *nothing*, because an unread track looks empty,
  which looks low, which routes a stocked toon to the gag shop and parks the bot
  there waiting for a user).
- **Tasks**: `task_reader.py` + `task_vocab.py` (book ToonTasks page → `Task`;
  TASK_READER.md; must run torch-free — PaddleOCR/torch cuDNN conflict. Two
  page-level primitives, both fixed 2026-07-27: `detect_task_cards` takes the
  pale-GREEN poster of a *completed* task as well as the cream one, and
  "am I on the tasks page?" is `page_title_score` matching the rendered
  "ToonTasks" heading — counting posters made an empty page, a completed task
  and a tab click that never landed all look the same. **The card's KIND comes
  from its icon-band label, not its heading** (2026-07-28): `from:` = RECOVER,
  `to:` = DELIVER, `Return to:` = COMPLETE, `by:` = RECOVER_ACTIVITY (fishing —
  headed RECOVER and shaped like a cog recover, so the label is the ONLY thing
  that separates them; it is `supported=False` and the resolver refuses it,
  which is the whole point of reading it — unrecognised, it is a cog recover
  whose source snapped onto nothing, i.e. a GENERIC hunt, FM-28), and a
  pale-green poster is COMPLETE
  whatever it says. The slab-font header templates are a weak matcher (the words
  separate by hundredths; the font ships only as a Panda3D .bam, so it cannot be
  rendered like the body font) and are asked the narrowest question the rest of
  the card leaves open — one word to corroborate when the label already settled
  it, else the three `UNLABELLED_HEADERS`. Adding a sixth template (DELIVER) to
  an unrestricted vote was enough to outscore DEFEAT on the DEFEAT fixture,
  0.411 to 0.405. **DELIVER is a VISIT carrying something**: item caption on the
  left, NPC on the right, same building/street block, so it resolves, plans and
  runs down the identical DOOR path. Three card-level fixes
  2026-07-28: a RECOVER card's `from:` caption is read against
  `vocab.cog_source_candidates()` — the WANTED target language plus the article
  the game prints on the GENERIC and department forms — because the suit-name
  list alone cannot say "any cog" and snapped "The Cogs" onto "Big Wigs"
  (FM-24), and it is set **only** on an `ocr+snap`, since a guessed suit picks
  the wrong street and arms homing on the wrong name; `claim_building` — the
  body lines above the recognised locations — now runs on COMPLETE and DELIVER
  cards as well as VISIT ones, without which every task handed in anywhere but
  Toon HQ resolved to "the card names nowhere to turn it in" (FM-25); and
  DELIVER exists at all (FM-26). The icon mask is **hole-filled** — what is
  saturated is the coloured backing square and the portrait on it need not be,
  so a Cashbot's grey head dropped its whole icon; a missed icon turns the
  portrait into text INK, which merged with the `from:` label into one band too
  tall for the line finder and cost the card its kind, FM-27);
  `task_executor.py` (task → legs → **verify** → ack; **always constructed**,
  dormant with no task — it is what turns a terminal DONE/FAILED into "park in
  IDLE", and without it those states break the live loop and the process exits;
  a completed RESET resumes the task from the playground rather than failing it.
  A cog hunt does NOT ack on its own tally: reaching `defeat_count` only means
  *believed* done, and the VERIFY phase reads the ToonTasks page once and lets
  the book's N/M override both the count and the requirement — disagreement
  sends the toon back to hunting, agreement acks. The book is opened once per
  believed completion, **not** after every defeated cog, which is what it used
  to do purely to refresh a dashboard number.
  A **RECOVER** hunt has no N/M to read — the card prints no count because the
  item drops at random — so its plan is `count_known=False`: the tally may never
  ack on its own, `defeat_count=1` exists only to bring every won fight back to
  the book, and the book answers the coarser `ProgressReading.pending` instead
  (`navigate_mission.task_on_page`: a finished task is not ticked, it is
  REPLACED by its turn-in card, so the card being GONE is the completion). Still
  there = keep hunting, free. Unreadable = keep hunting and spend a verify
  round. An EMPTY read is "cannot tell", never "gone" — `read_tasks_via_book`
  returns `[]` both for a toon with no tasks and for a page it never reached.
  A **VISIT / Toon HQ task is finished by the USER walking back out**, not by
  the bot walking in: the INSIDE phase parks with controls off (the NPC
  conversation is the user's and is what actually completes the task), watches
  for the exit door blackout (`building_exit`), then acks. `auto_next=False`
  (the dashboard) then parks in IDLE and fires `on_finished`, which re-reads the
  **ToonTasks page** — a completed visit is not a ticked box, the NPC REPLACES
  the card, so a fresh task list is the only honest check. Entering used to ack
  immediately AND walk the toon back out from under the user.
  **A task the executor has finished is finished**: `_done_with` records the
  acked-or-abandoned task and `_activate` refuses it, because
  `runner.current_task` deliberately outlives the ack (it is the runner's
  display/queue slot — the gag-shop `hold` depends on that) and reading it back
  as an activation source restarted a completed hunt one tick after parking, and
  looped a parked failure through ACQUIRING forever (FM-22). Per-task, not a
  latch: `auto_next` still chains into a different queued task, and a deliberate
  re-run comes through `offer_plan`, which `_activate` honours first);
  `task_provider.py` (protocol) + `live_task_reader.py` (presses End) +
  `scripted_tasks.py` (JSON injection, `--inject-task`, round-trip
  task↔JSON) + `task_resolver.py` (Task → ResolvedDestination via
  graphs.json doors + `street_cog_spawns.json` suit splits; a **COMPLETE**
  task is not a dead end — it resolves to its turn-in, the named building or
  the playground's `Toon HQ` door, and runs as an ordinary DOOR mission).
- **Doors the user walks back out of**: `building_exit.py`
  (`BuildingExitWatcher`) — shared by the gag-shop detour and task visits.
  Counts door **blackouts and nothing else**: one in, one out, parity seeded
  by `arm()` (called mid-entry-blackout). Never look at the coordinate lock
  here — it cannot tell the two sides of a door apart (interiors have their
  own frame), and *waiting* for one deadlocks: the F1 panel only returns via
  the runner's wiggle recovery, which never runs while the bot is parked.
- **START gate + restock**: `gag_stock.py` (the sufficiency rule: both
  level-3 attack tracks at or below 1) + `gag_reader.py` (book → GAG tab) +
  `preflight.py` (`evaluate` → GO / GAG_SHOP / REFUSE, `plan_gag_shop`,
  and the whole gag-shop detour as pure state: `RestockTrip` + `restock_tick`,
  the per-tick decision the live loop applies).
  The detour drives a mission that is NOT the task's, so it **holds** the
  executor (`TaskExecutor.hold`) and disables the loop's terminal-state
  break; skipping either is how a low-gag START drove to the task anyway /
  exited the process at the shop door (DASHBOARD.md, MILESTONE.md M5).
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
   at the `mission_contracts` seam before escalating. Note the new interaction:
   a wedged toon is exactly where `dead_reckoning` is most wrong (it reckons
   forward at full speed while the toon goes nowhere), which is why a reckoned
   pose is barred from re-arming `StallDetector` — the unstick nudge inherits
   that rule rather than re-litigating it.
1b. **Dead reckoning wants a live read** (landed offline 2026-07-28,
   MILESTONE.md). Watch `reckon %` in the perf line on a real street leg: it
   says what share of ticks the bridge covered, and next to `coord-lock` it
   separates "the OCR is missing ticks" from "the bot noticed".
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

Known deferred: M4 interiors + NPC dialogue, **a battle the bot didn't start ends the
run** (FM-15: joining another toon's fight shows no gag panel, so it reads as a
lost toon, escalates to a book reset that cannot run mid-battle, and the click
opens Settings — joined battles are inevitable and fine to fight; the fix is to
wait out an *unexplained* coords loss ~30 s instead of escalating through the
blind window, and FM-16's shifted camera needs a sprint double-tap the wiggle
recovery cannot produce), cog-hunt identity by NAME (**FM-20**, now half-fixed:
the channel and the level check landed 2026-07-27 — `battle_report` above — so a
cog read below the task's level floor no longer counts, and the executor's
VERIFY phase still backstops the rest by trusting the book's count over its own.
What is left needs the click: `combat_vision.read_cog_info_panel` is
TTR-verified already, so the missing pieces are the click itself and a hook at
the first CHOOSING phase; landing them fills `BattleReport.cog_names` and no
call site changes, COMBAT.md TODO 1b) and a **successful
RUN escalating into a full playground reset** (FM-17).
A **door forward-block freezing the toon** where a cog would make it turn was
fixed 2026-07-28 (FM-19): a forward-vetoed tick now always holds a rotation key,
at both steering seams — `apply_heading_bias` when the deadband would emit
nothing, and `apply_door_guard` when its own veto takes the last key. Measured
offline over 3960 forward-vetoed door geometries: 116 key-free ticks before, 0
after, and all 116 came from the guard's veto rather than the deadband, because
its ±60° cone is far wider than the door wedge that vetoed forward.
Nametag classification was fixed 2026-07-27 (NAMETAG_YOLO.md);
what remains there is recall on tags the F1 info bubble covers — the bot's own
coordinate readout eats a third of the remaining abstentions — and the
detector's own false positives on street geometry, which is a YOLO issue, not
a classifier one.
Robustness gaps: the Shticker book's page is sticky state the bot neither
reads nor normalises — a book left open (worse, left on Options → Video) by a
killed run derails the next INIT *and* every book reset; and `place_beside`
sizes against the full screen rather than the work area.
