# Failure-mode catalogue (M1)

Observed failure modes from stress runs, with status. Add entries as runs
surface them; close them with a mitigation and how it was verified.

> **2026-07-24 — VFH gap-planner rework.** The scalar-bias steering in
> `cog_avoidance.py` (signed threat sum + smoothing + engage/release +
> block/escape state machine) was replaced by a bearing-space gap planner
> (`gap_planner.py`): cog threats, corridor walls, and shop doors paint
> blocked wedges into a ±100° histogram; the planner steers at the free gap
> closest to the route pull, with commit hysteresis and a sweep-through
> penalty. The FM-4 invariants (never turn toward the threat, never a
> key-free blocked tick) and FM-8's door awareness are now structural
> properties of the formulation rather than bolted-on overrides; the FM-2
> ghost/blind-spot memory layer survives unchanged and feeds the histogram.
> Per-FM notes below. Validation: full unit suite + `--rerun` counters on
> the recorded fatals; live re-validation pending.

## FM-8: doormat capture — doors are sticky traps — MITIGATED

**Seen:** 2026-07-22, recording 20260722-110407 (post-FM-7 live run,
36 s). A high-threat cog (0.63) forced a correct escape arc that carried
the toon ~25 units off-route into the shop frontage; the post-escape route
correction kept it hugging the storefronts and at t≈33.9 s it clipped a
doormat at (-295.7, -14.7). Doors auto-open and irreversibly pull the toon
inside: heading spun 172°→0°, position pinned, blackout, interior
re-lock, honest FAILED ("unexpected zone transition while driving").
**Mechanism:** cog escapes and route corrections are door-blind; a doormat
is a ~5–8-unit trigger zone with no exit. The graph already knows every
door's position (schema v2 door nodes).
**Fix (landed 2026-07-22, replay-validated):** door_avoidance.py DoorGuard
— culprit was door 25 "Sidesplitter's Mending" at (-296.8, -11.2); the
doormat triggered at ~3.6-4.3 units. Approach-cone veto (guard radius 13,
cone 60°) + forward-block/turn-away (inner radius 8.5, release-only
hysteresis ×1.3/+20°), target-door exemption, escape-side shaping, merged
via street_runtime.bias_and_guard (door veto applied LAST — doors are
irreversible, so it wins over cog bias). KEY DESIGN FINDING: bearings are
measured against the motion TRACK, not the OCR facing — the smoothed
heading was frozen at 172.1° through the whole fatal arc, so a
facing-based guard would never have fired. Replay: veto at 12.7 units,
forward blocked at 8.4 (~0.45 s before the real capture); healthy driving
across both recordings: one 5-tick intervention that was itself arguably
a save (closing to 7.7 units of a doormat), zero forward blocks, zero
shaping flips. Suite: 391 tests OK. Pending live confirmation.
**Gap-planner update (2026-07-24):** escape-side shaping
(`shape_away_direction`) is deleted — nearby door positions now paint
hard wedges in the planner (via SteeringContext), so the gap CHOICE avoids
shopfronts, and corridor-wall wedges keep avoidance arcs on the street
(the original off-route drift mechanism). The track-referenced key-level
`apply_door_guard` veto is unchanged and still applied last.

## FM-7: threat scorer underestimates close-but-off-center cogs — MITIGATED

**Seen:** 2026-07-22, recording 20260722-042637 (post-FM-4 live run). 32
ticks pressed a turn key toward a close cog (tag height ≥ 0.045) while
avoidance never engaged; e.g. t≈22.8 s a cog at offset +0.38, height 0.078
scored threat 0.17 (below engage) and route steering held `..R` into it.
Root cause: the centrality falloff (offset→0.45) crushed threat regardless
of proximity — physically wrong, cogs are wide. Compounding: ghost memory
only latched at threat ≥ 0.3, so exactly these underscored close cogs got
no flicker-smoothing either (the fatal Short Change flickered at 0.14–0.31
and never built a stable response).
**Fix (landed 2026-07-22, rerun-validated):** one proximity ramp
(`_lane_widening`, 0 at height 0.045 → 1 at 0.075) widens the centrality
falloff (0.45→0.90), the block lane (0.18→0.32, escape margin widened in
lockstep to keep hysteresis), and lowers the ghost threshold (0.3→0.1)
for close cogs. Plus an indicator-filter size guard (box ≥ 10% frame
height is never an indicator). Rerun of 042637: unengaged toward-turns at
close cogs 14→1 on frame ticks; t≈22.8 s engages same tick (threat 0.58);
the fatal 66–69 s window holds a continuous block + away-turn from 65.5 s.
FM-4 invariants still hold on both older recordings.
**Gap-planner update (2026-07-24):** the widened-threat scoring survives in
`_assess` (it sets wedge cost/hardness and ghost thresholds), the widened
blocking lane survives as the forward-veto criterion, and the "cogs are
wide" insight is now also geometric: wedge half-width grows with proximity
(8° -> 30° point-blank, `cog_wedge_base/widen_degrees`).
**Open follow-up:** the right edge band genuinely ate six Short Change
tags in the fatal window (42–48 px — smaller than the 50–51 px indicator
graphic, so no size threshold separates them). Needs a stationarity
discriminator: indicators are near-motionless, real tags drift and grow.

## FM-6: coordinate OCR emits plausible-looking wrong numbers — MITIGATED

**Seen:** 2026-07-22, recording 20260722-042637, t≈59 s: the smoothed
position teleported to (-33.9, -0.5) and back within ~0.2 s. User also
observed 6 read as 8 in live play.
**Diagnosis (frame rec_21179906):** three independent weaknesses. (1) Row
assignment is positional: when the x row fails to parse (squished bubble),
the remaining rows shift — real y/z/h were read as x/y/z, and every digit
scored ~0.9 (crisp, correct digits of the wrong rows). (2) A glyph under
minimum_score became "" in the join, silently dropping a digit
(-433.9 → -33.9 shaped corruption). (3) 6-vs-8 wins can be hair-thin: at
small rasters the margin between the two is ~0.007.
**Mitigations (landed 2026-07-22, calibrated on 200 real frames):**
(a) speed gate in CoordinateSmoother (MAX_SPEED_UNITS_S=100) rejects
teleport-scale reads — covers the row-shift case, which no per-glyph check
can catch (the digits are genuinely correct, just misassigned);
(b) whole-row rejection in CoordinateDetector: any glyph below
minimum_score OR with best-vs-runner-up margin < 0.015 invalidates its
row (a rejected row = degraded tick the smoother absorbs; a wrong number
poisons the follower). Cost: 1/200 frames lost x+y; catches were all
genuinely bogus reads. The h row rejects slightly more often (small
digits) and falls back to the heading cache.
**Durable fix (open):** anchor row identity (e.g. the "(" glyph marks the
x row) instead of positional assignment; part of the scale-tolerant OCR
work in FM-3.

## FM-4: route attraction reverses the avoidance turn (additive superposition) — MITIGATED

**Seen:** 2026-07-22, recording 20260722-034922. User observation: "the arrow
is pointing to the right but the toon doesn't seem to turn right at all" —
the dashboard steer arrow (which renders the avoidance bias) said RIGHT while
the toon turned LEFT into the cog and entered battle.
**Diagnosis (telemetry, fatal window ~18904921–18906640):**
`apply_heading_bias` adds the avoidance bias to the route heading error and
re-derives keys from the sum. The moment the toon starts turning away, its
deviation from the route grows the route error, which overpowers the ±35°
clamped bias and flips the net turn back toward the threat — a positive
feedback loop (more avoidance → more route error → stronger pull into the
cog). Trace: bias -27.8° → keys RIGHT (correct); one tick later route error
+39.6° vs bias -10.6° → keys LEFT (toward cog), and LEFT for the rest of the
approach. One blocked tick (18905781) emitted zero keys — frozen pivot.
Same shape present in the 20260722-025914 collision. The earlier "late/weak
engagement" theory is real but secondary (bias sat under the 7° deadband for
~11 s of approach).
**Fix (landed 2026-07-22, validated by --rerun on both recordings):**
priority steering — AvoidanceState now carries `away_direction` (from threat
geometry, never the summed error), `hold_turn`, `escaping`;
`apply_heading_bias` suppresses the toward-side key while engaged and holds
the away-turn whenever |bias| alone clears the deadband. Blocked state is a
state machine: re-aims at the dominant close blocker each tick, holds until
its |offset| ≥ ESCAPE_OFFSET_MARGIN 0.30, then escapes (forward + away-turn
arc, re-blocks if the lane is re-entered); zero-key blocked ticks are
impossible. Retune: bias_gain 45→60, smoothing 0.6→0.5. Rerun invariants:
0 violations across both recordings (no toward-turn while engaged, no
key-free blocked tick); both fatal windows now command RIGHT (away)
throughout, including the 8-tick frozen stretch in 025914. Pending live
confirmation on a fresh danger-loop run.
**Gap-planner update (2026-07-24):** the priority-steering override layer
(`away_direction` suppression in `apply_heading_bias`) is gone — the same
guarantees are now structural: the bias is defined as
`chosen_target_bearing - route_error`, so the merged error IS the planner's
target and the route pull cannot tug it; blocked wedges are never candidate
bearings; gaps requiring a facing-sweep through a hard wedge pay a scoring
penalty (`crossing_penalty`); no-gap ticks hold a definite rotation key.
Pinned by GapSteeringMergeTests + the `--rerun` violation counter.

## FM-5: mission runner is battle-blind — FIX IN PROGRESS

**Seen:** 2026-07-22, end of recording 20260722-034922. On collision the
battle UI hides the coordinate panel; the runner treated the coordinate loss
as camera squish (FM-3) and wiggle-pulsed forward into the cog's face for
~6 s until timeout.
**Fix (landed 2026-07-22, validated on real frames):** BATTLE state in
MissionRunner — `is_battle_frame` wraps combat_vision.find_panel (HSV red
gag-panel check, no paddle in its import chain), gated to coords-lost +
non-blackout ticks, debounced 2 consecutive ticks (a raw signal already
suppresses wiggling). Entry releases all keys, status "IN BATTLE";
stuck/reacquire timers frozen inside. Exit = panel gone AND coords re-locked
→ ACQUIRING with forced re-plan; BATTLE_TIMEOUT_S 300 → FAILED. Fixture
check on 20260722-034922: 20/20 battle frames positive, 0 false positives on
driving / wiggle stretch / battle-intro pan / blackout. Fighting the battle
is out of scope here (combat wiring is M5).

## FM-3: coordinate loss after zone entry (camera-settle) — MITIGATED

**Seen:** 2026-07-22, recording 20260722-033228. Entering Loopy Lane, the bot
locked coordinates for <1 s, then lost them for ~4.3 s and froze (keys
released) until the user manually pressed forward.
**Diagnosis (frame rec_17893000, mechanism corrected by the user):** the
coordinates were on screen and perfectly readable the whole time — but the
info bubble (attached to the toon in 3D) renders much larger and shifted
whenever an object behind the toon squishes the camera up against it, so the
fixed OCR ROI sees only a fragment of giant text. This is NOT specific to
zone entry — it can happen at random times throughout traversal whenever
geometry sits behind the toon (tunnel exits are just a common case, wall at
the toon's back). Moving the toon forward un-squishes the camera; hence
manual-forward fixed it.
**Mitigation (landed):** wiggle recovery in MissionRunner — coordinates lost
>1.5 s in ACQUIRING/DRIVING/TRANSITION (and screen not a loading blackout) →
pulse forward 0.4 s on / 0.8 s off until lock returns; status shows
"WIGGLING FORWARD". Bounded by the existing stuck/reacquire timeouts.
**Durable fix (open):** scale-tolerant coordinate OCR fallback — locate the
white bubble blob, normalize scale, re-run the detector. Would remove the
blind window entirely instead of recovering from it.

## FM-2: cog avoidance barely works in live evaluation — OPEN

**Seen:** 2026-07-22, user dry-run evaluation on Loopy Lane. Playground
navigation near perfect; avoidance "barely works" with major problems.
**User observation:** cog nametags were often NOT detected when partially
blocked by the info bubble (believed to be the F1 coordinate panel overlay,
top-center screen) — i.e., our own coordinate-perception overlay occludes
tags precisely when a cog is centered ahead at mid-distance. The YOLO
training labels came from template matching, which only ever labeled fully
visible tags, so the model never learned partial-occlusion detection.
**Diagnosis CONFIRMED (2026-07-22, recording 20260722-025914):** the run ends
in a collision. Frame + telemetry cross-reference (see annotated/ export,
rec_15924593 vs rec_15924687) shows: as the fatal cog closes dead-center, its
tag rises into the F1 info bubble (the full thought-bubble graphic, ~x390-635
y60-260 — far larger than the OCR text ROI, which is why the analyzer's naive
0% panel-adjacency was misleading) and detection flickers, then dies ~1s
before battle. The avoider has no memory, so each flicker instantly released
the forward-block (-35° collapsing to -5° in a tick; block toggled 4x during
the approach). Additionally, off-screen indicator tags (inset ~4-13% from
frame edges, not pinned at the margin) leak through the edge filter as noise
threats.
**Fixes LANDED (2026-07-22), validated by --rerun on the same recording:**
ghost-threats (decaying threat memory, 0.9 s, latches the block through
flicker), blind-spot pessimism (track vanishing into the bubble zone while
growing → blocking ghost at the zone, 1.5 s), indicator-filter
(side_band_fraction 0.05 — removed all 64 indicator detections in the
collision window at the cost of 3 genuine right-edge boxes, max threat 0.12).
Rerun result: the recorded run's six flickering block fragments become two
clean holds, continuous from the fatal approach through the battle blackout.
Analyzer FM-2 headline vs the full bubble zone: 42% of dropouts adjacent
(11/26). Status: MITIGATED in logic — pending live confirmation on a fresh
danger-loop run. Detector retrain with bubble-composited synthetic occlusion
remains the durable fix (open).
**Gap-planner update (2026-07-24):** the ghost/blind-spot tracking layer is
kept verbatim; ghosts now paint decaying wedges and a blocking ghost paints
a hard veto wedge (forward stays blocked through flicker exactly as the
latch did). The old escape-margin release is replaced by geometry: rotation
carries the facing out of the wedge and forward returns.
**Retrain addendum (2026-07-22):** the occlusion-augmented retrain (v1,
models/nametag_yolo26n_ttc_occl.*) fixed occlusion itself (occluded val
recall 0.445 → 0.818) but exposed a second, previously invisible root
cause: the detector is SIZE-LOCKED. Template-matching labels were all
~105×50 px, and controlled paste experiments show both models miss fully
visible tags at ≥~120 px width — exactly what close cogs render (130–150
px) in fatal approaches. This, not occlusion, dominates two of the three
fatal windows. v2 retrain adds zoom-crop scale augmentation (tags 1.25–2.1×,
half bubble-composited). Also confirmed: some window frames are unwinnable
under the current edge filter (genuine tags at x1 ≥ 760 swallowed as
indicators — same finding as FM-7's stationarity follow-up).
**Ghost memory now opt-in (2026-07-24):** per user preference, the
ghost-threat/blind-spot flicker mitigation above is now OFF by default
(`CogAvoider(ghost_memory=False)`; enable with `--ghost-danger` on
`navigate_street.py`/`navigate_mission.py`, or `replay_recording.py
--rerun --ghost-danger`) because the decaying "still there" assumption was
causing more unwanted steering than the flicker it fixed. The FM-2 flicker
mitigation described above is therefore inactive by default.

## FM-1: heading frozen for long stretches in dry-run logs — CLOSED, not a bug

**Seen:** 2026-07-21, dry run `--target "Shortle Cafe"` on `loopylane`:
heading fixed at 183.5° for ~12 s while the x/y trace curved through turns.
**Resolution (user):** expected and normal — the toon was sprinting, which
moves without the heading changing. Bot-driven runs don't sprint, so this
pattern in a driven run would still be suspicious; in manually-walked dry
runs it is noise, not a heading-OCR fault.
