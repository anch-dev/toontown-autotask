# Failure-mode catalogue (M1)

Observed failure modes from stress runs, with status. Add entries as runs
surface them; close them with a mitigation and how it was verified.

> **2026-08-06 — model-based navigation is the DEFAULT.** The bot no longer
> plans over a hand-drawn polyline: `field_planner.FlowField` runs a
> clearance-shaped Dijkstra over the zone's real collision geometry, extracted
> from the game's own models (docs/NAVIGATION.md). Read that before reopening
> anything in the FM-2 / FM-4 / FM-7 / FM-8 / FM-23 / FM-72 family — several of
> those describe a corridor that no longer exists on the driving path, and the
> ones that remain live do so through `GapPlanner`, which is unchanged and now
> sees the whole street as walkable. Measured live over the same tour on Loopy
> Lane: a cog on screen 7.8% of driving ticks against the graph's 22.0%, a cog
> BLOCKING the way 0.3% against 4.0% (`tools/ab_nav_report.py`). `--nav graph`
> restores the old path per run, so every FM below is still reachable that way.

> **2026-07-24 — VFH gap-planner rework.** The scalar-bias steering in
> `ttbot/navigation/cog_avoidance.py` (signed threat sum + smoothing + engage/release +
> block/escape state machine) was replaced by a bearing-space gap planner
> (`ttbot/navigation/gap_planner.py`): cog threats, corridor walls, and shop doors paint
> blocked wedges into a ±100° histogram; the planner steers at the free gap
> closest to the route pull, with commit hysteresis and a sweep-through
> penalty. The FM-4 invariants (never turn toward the threat, never a
> key-free blocked tick) and FM-8's door awareness are now structural
> properties of the formulation rather than bolted-on overrides; the FM-2
> ghost/blind-spot memory layer survives unchanged and feeds the histogram.
> Per-FM notes below. Validation: full unit suite + `--rerun` counters on
> the recorded fatals; live re-validation pending.

## FM-97: the steering ring looked STRAIGHT THROUGH a wall three units thick, and drove the toon into it — FIXED 2026-08-12

**`FlowField.bearing_at` asked two point tests and claimed a guarantee they
cannot give.** It sampled a ring of 72 bearings at `lookahead` (10 units), kept
a bearing when `region.contains` was true at the ring point AND at the
midpoint, and its docstring said "so a bearing is never chosen across a
building". That leaves two unsampled 5-unit gaps on every ray, so **any wall
thinner than half the lookahead is invisible to it** — and Toontown is built
out of walls that thin: hedges, fences, retaining walls, façades.

**Daisy Gardens is where it bites, because the zone is SPLIT-LEVEL and the
region is a plan-view union** (`build_region`: `ground = unary_union([p for
_z, p in floors])`, z discarded). The Gag Shop terrace at z≈10 stands over the
playground floor at z=0, and the retaining wall between them is about **3
units** thick in plan (solid y 200–202 across x −22..+20). Standing under it
at (−14, 198), the point 10 units north is the deck — walkable, and 13 units
of cost from the goal — and so is the midpoint. So the ring answered **north,
into the wall**, while the field's own gradient pointed away from it.

| where | `bearing_at` before | after | (90° = north, into the wall) |
|---|---|---|---|
| (−17, 198.3) | **75°** | 205° | |
| (−14, 198.3) | **85°** | 195° | |
| (−10, 198.3) | **115°** | 235° | |
| (+5, 198.3) | **125°** | 175° | |

**Live, `recordings/20260812-132600-flight`.** W008 +306..324s is the toon
face-first in the tan retaining wall — flowerbeds along its base filling the
frame — shuttling between x = −17 and x = +9 with its pose pinned at
y = 198.3, commanded heading swinging 150° a tick. It ran all six
`unstick_recovery` rounds, failed with *no progress for 20s on leg 1/1
(daisygardens -> Gag Shop)*, reset, and did it again. A second instance the
same run at **(−82.4, 152.0)**, across a 2–3 unit hedge arm of the maze.

Note what was NOT wrong: the Dijkstra field. Cell-to-cell adjacency cannot
cross a blocked cell, so the field correctly costed the wall and had a
158-unit route round it (up the opening at x ≈ −30..−24). Only the ring could
see through the wall, and the ring is what steers.

**Fix**: `FlowField._ray_is_clear` walks the whole ray at the region's own
cell size, so the test cannot miss a barrier the mask can represent. Cost
**0.253 ms** per call against a 10–27 ms tick. `evaluate_field_nav`
**1269/1269 (100%)** across all 30 zones, unchanged; full suite green but for
the three known-broken inherited failures.

**Verified live the same hour**, `recordings/20260812-134759-flight`, the same
leg from the same playground:

| | before | after |
|---|---|---|
| `ANOMALY STALLED` on the run | 5 | **0** |
| poses in the trap band (y 195–200, x −22..+20) | the whole episode | **none** — it crossed at x = −38 and −57, the opening |
| the leg | failed, reset, failed again | **completed first attempt** |

And the climb is on the storyboard rather than in a `z` column — W000
+32..+34s, three consecutive frames at **(−89, 133) z 0.025 → (−72, 153)
z 4.312 → (−55, 163) z 10.026**, the middle one showing the toon on the ramp
surface between its low walls. That is the Daisy Gardens ramp working, which
docs/CROSS_TOONTOWN.md had asked for as something you SEE.

**Why this outlived so much driving**: it needs cheap ground on the far side
of a thin wall, which a street does not have (past a façade is a building,
cost `inf`, so the ring rejected it for the cost test rather than the
walkability one). A split-level playground is the first geometry that puts a
low-cost cell 10 units through a wall — and Daisy Gardens is the first
split-level zone the bot has driven.

## FM-96: Daisy Gardens' playground has a hedge around the OUTSIDE too, and half its routes drove through it — FIXED and DRIVEN LIVE 2026-08-12

**This is FM-91's other half, and it hid behind FM-91's own write-up.** The
maze restore (FM-91) put `daisys_garden/maze_collisions` back and left a second
node in the same model still dropped:
`daisys_garden/outer_hedges_collisions`, **36 polygons, 555.3 units**, the
hedge that runs round the outside of the whole playground.
`is_camera_wall_kept`'s docstring named it, called it "a barrier by the same
test", and held it back for want of a frame of the ground outside it.

**Measured 2026-08-12, and the reasons to hold it were the reasons to restore
it.** Three numbers about the node itself, none of them a pose count:

* **Every polygon is 48.04 units tall.** The maze's are 11.52 and a landmark's
  camera baffle is the height of its building. Nothing in Toontown draws a
  48-unit quad to keep a camera out of a hedge.
* **It closes**, and its only openings are the three tunnel throats and the
  north terrace. The 12,657 sq units it cuts off are two skirts (6,666 west,
  5,991 east) OUTSIDE that ring, and the DNA declares nothing in them — all 89
  points (door origins, tunnel mouths, suit points, props) stay inside, every
  door and tunnel approach is unchanged and still walkable, and **56 of 56
  anchor pairs still route** (they did before, too, so nothing was severed).
* **28 of those 56 planned routes CROSSED it.** The worst is the Oak Street
  tunnel: the field cut the corner diagonally through the hedge flanking the
  mouth, on the one leg every south-bound task in that hood drives.

A barrier no route crosses can wait for a frame. One that half the zone's
routes drive through is FM-91 again, and FM-91's price was two wedges that ran
`unstick_recovery` out to *still stuck after 6 unstick rounds* and then failed
the escalated book reset too.

Offline: `CAMERA_WALL_KEEP = ("fence", "maze", "outer_hedge")`; daisygardens
**46,027 → 44,762 sq units**, main body **40,601 → 26,885**, the skirt
surviving as its own components — unreachable from the body, which is what
unreachable ground should look like. `evaluate_field_nav` 21/21 both ways.
`outer_hedge` matches ONE node in the whole game: re-extracting all 30 zones
changes daisygardens by the 1,264.2 sq units of the ring and every other zone
by **0.0 sq units of geometry** (the committed files and a fresh extraction on
this machine differ only in how the same shape decomposes into polygons).

**DRIVEN, `recordings/20260812-132600-flight` and `-134759-flight`.** Four
Daisy Gardens crossings across the two runs, on three different lines (the
west side, the east side, and the diagonal from the reset landing at
(−64, 65)). **Not one tick inside a maze corridor**, the F1 bubble legible
throughout — no camera buried in a hedge, which is what OPEN issue 13 predicted
would happen inside the maze. The Oak Street tunnel is now entered **straight
down the throat** — `-132600` W004 +147s, ENTER-TUN at **(−3, −1)** — where
before the fix the field cut the corner diagonally through the flanking hedge.

The **hedge gate at (−61, 160)** — the tightest point of the route at 1.0
units of slack, and the thing this was most worried about — was crossed
without a stall.

**Both remaining gaps closed by the user the same day** (user-reported, not
read off sheets here): the toon was put INSIDE the maze and walked out, and
the ramp was driven DOWN. Every descent in the two recordings above began at
ground level after a teleport, so those two cases were the ones the runs could
not reach.

## FM-95: Donald's Dock's Toon HQ has two doors and the bot picks the one that does not open — OPEN 2026-08-10

**Live, `recordings/20260810-161450-flight`, sheet 3.** The injected VISIT to
Donald's Dock's Toon Headquarters drives to `door_origin_0` and **cannot get
in**. The toon reaches `(-25.75, 100.35, -1.42)` at `+109.1s`, enters
`ENTERING TUNNEL | TO STANDOFF`, and holds there — `+109.1s`, `+114.2s`,
`+119.2s`, pose frozen to the third decimal, `gap 5s: quiet` — for the full
**20 s** the state allows, then `+124.2s` **FAILED**: *"tunnel entry never
produced a zone transition on leg 4/4"*.

**The frames say why and the numbers alone never would.** That standoff is not
in front of a doorway: the toon is standing on the **wooden pier**, water
underneath it (hence z −1.42, against the playground's ordinary 0.025), with a
mooring **piling** filling the frame where a door should be. It is holding
forward into a post.

`data/world/donaldsdock.json` gives Toon Headquarters two door approaches,
`(-22.18, 104.15)` and `(-3.90, 104.15)`, 18.3 units apart — the pair FM-93 is
about. **The second one works first time**: after the reset the run drives to
`(-4.6, 102.6)`, reports `ENTERING TUNNEL | PUSHING IN` and is inside within
three seconds. So this is not "the HQ is hard to enter", it is one specific
door origin whose derived approach lands on the pier.

Cost as observed: a 20 s blind hold, a `FAILED`, a ~19 s book reset and a
re-drive — about **70 s**, and it burns one of `max_wrong_door_visits`. It is
also silent: the only console line is the generic mission failure, which reads
like a door that was busy rather than a door that is in the wrong place.

**What to check before fixing.** `resolve_approaches` prefers the outward
standoff and the zone's largest walkable component; neither test knows about
height, and the pier is walkable region at a lower z. Whether the answer is to
score approaches by the door's own floor height, to prefer the approach whose
`door_throat` actually opens, or simply to try the *other* door origin when an
entry times out — that last being cheap, bounded and door-agnostic — is
undecided.

> **DO NOT MERGE THIS WITH THE OTHER TOON HQ FAILURES. There are four, and
> they have four mechanisms** (user, 2026-08-10, correcting exactly this entry
> after it had been generalised on a guess):
>
> 1. **This one — the approach lands on the pier.** Donald's Dock,
>    `door_origin_0`. The toon holds forward into a mooring piling at z −1.42
>    and never reaches a door plane. A *placement* bug.
> 2. **Clipped into the CORNER of the door instead of the middle.** Toontown
>    Central's `hqTT`, the `door_throats` family: the free span across that
>    doorway measured **0.75 units at 1.0 out** and blocked at the plane, and
>    over 179 recorded door-leg episodes Toon HQ's `door_origin_0` had a median
>    lateral offset of **+4.86 and never crossed the door plane**. Addressed by
>    `DOOR_THROAT_RADIUS` — offline only, **never driven live**. A *geometry*
>    bug, and the toon does reach the door.
> 3. **Neither of the above — an OSCILLATION 150 units away.** Daisy Gardens,
>    `recordings/20260810-181652-flight`. The leg fails
>    `no progress for 20s`, and the pose trace shows why: the toon shuttles
>    between `(-38.9, 193.0)` and `(-29.4, 196.9)` for 25 seconds — a ~10-unit
>    back-and-forth at **y ≈ 193-197**, while both Toon HQ approaches are at
>    y **30.36** and **48.04**. `97 units gross, 2 units net`. It is on the
>    north terrace, has not begun to approach a door, and is not wedged against
>    anything — it is looping. A *steering* bug, and the only detector that
>    ever notices is the leg's own no-progress timeout.
> 4. **The two-door SPAWN refusal**, FM-93 and the `expected-spawn` list —
>    which happens **after a completely successful entry** and is about
>    identifying the interior, not reaching it.
>
> The fix in flight for (4) — deriving one spawn per `door_origin` — accounts
> for **none of (1), (2) or (3)**. Do not let a green test on the spawn fix be
> read as a Toon HQ that works.

**Then it took 182 s to render.** From `+165.9s` the run sits in `DONE`,
`inside - settling`, with the screen **black for 145 s straight** and the pose
`unchanged for 149.6s`; the Toon HQ interior (zone 1507, toon at
`(-6.200, 64.120)`) finally draws at `+347.6s`, on the last cell of the last
sheet. Live I sampled that stretch twice, got black frames with a 0.0
interframe difference, and called the client hung — the recording shows it came
back, so that call was wrong or at best unproven. Whether 145 s of black is the
client, the server or a load is **not established**; it is the next thing to
watch on a Donald's Dock HQ entry.

## FM-94: the toon goes SAD, and the run spends the rest of its life against a modal — OPEN 2026-08-10

**Found by WATCHING a run that had already been mined for two other facts.**
`recordings/20260809-203232-flight` was read for its fence wedges and its wet
poses out of `telemetry.jsonl`; the storyboard was not opened until the
enforcement hook refused a third telemetry read. Four things were in it that no
query had asked for, and this is the worst of them.

The last **75 seconds** of that 1 071 s run are the toon standing in the
Donald's Dock playground behind *"The Cogs took all your gags! You are sad. You
may not leave the playground until you are happy."* — a cream modal with a
single OK, on sheets 11 and 12 from `+996.0s` to the final tick. The bot is in
RESET for all of it (`RESETTING - RETURN TO PLAYGROUND`), the pose is
`unchanged for 36.6s`, and the run simply ends there.

How it got sad is on the sheets too, and it is a chain rather than one bug: a
Seaweed Street battle at `+185s` that the handler **ran away** from, laff down
to 8, a 202-second heal, then a 171-second battle inside a cog building
(`indoor2`) that ends `BattleHandler/BATTLE->ESCALATE: ran away (0 cog(s))` at
`+950s` — a fight lost with the gag pouch emptied.

Two things make this its own failure mode rather than "the toon lost a fight":

* **Nothing in the bot can dismiss that modal.** It is the same class as FM-92 —
  a screen the bot cannot name sitting over the HUD — and the OK disc may or may
  not be reachable by `detect_cancel_button`; that is untested. Being sad also
  changes the RULES (the toon may not leave the playground), which no state in
  the FSM models.
* **The run's zone belief was wrong throughout.** Every one of those cells is
  labelled `indoor2` while the frames show the Donald's Dock playground, and the
  map caption reads `pose off walkable - wrong zone?` for the whole stretch. So
  a reset that "returns to the playground" was already there and could not tell.

Unmeasured: how often this happens, and whether the supervisor's stand-down
watchdog eventually restarts out of it (the run was killed before that clock
would have run out). Do NOT reach for the battle policy first — the interesting
question is what the bot should do once sad, and it currently has no answer.

## FM-93: a building with two doors accuses itself — Donald's Dock's Toon HQ is its own wrong door — OPEN 2026-08-10

**Seen live, Donald's Dock, 2026-08-09.** A visit to **Toon Headquarters**
arrives at a doorway, the run calls it the wrong door, and the executor's
wrong-door branch takes over — walk in, dwell, walk out, **do not ack**. The
toon went into Toon Headquarters and came back out of Toon Headquarters with
the task unfinished.

**The arithmetic is correct and the question is wrong.**
`task_missions.wrong_door_reason` (`ttbot/mission/task_missions.py:304`)
compares **points**: the nearest door in the zone's extracted table against the
door the plan named, accused when the gap between them clears
`WRONG_DOOR_MARGIN` (6.0). `data/world/donaldsdock.json` carries **two** doors
with `building: "Toon Headquarters"`, approaches `(-22.18, 104.15)` and
`(-3.90, 104.15)` — **18.3 units apart, both leading into Toon Headquarters**.
Enter at either one while the plan named the other and the nearest gap is ~0,
the target gap 18.3, and 18.3 clears 6.0 comfortably. Every part of that is
working as written.

**The rule that fixes it already exists one module over and this path never got
it.** FM-86 states it for `entry_check`: **the target is an IDENTITY, not a
point** — Toontown Central's Toon HQ has two door origins 26 units apart, both
leading into Toon HQ, and a nearest-point comparison calls **14** of its own
arrivals on disk a wrong door. The extracted table carries `building` beside
the approach, so the question `wrong_door_reason` wants to ask is *does the
door I crossed at lead where the task named*, with the point as the tie-break
inside a building rather than the whole test.

**And 18.3 is the number the margin's own justification leans on**, which is
why this looked safe. FM-83's `WRONG_DOOR_MARGIN` paragraph (and CLAUDE.md's)
cite the tightest extracted pair in the game as 18.3 units and conclude that a
wrong verdict needs the toon standing on the neighbour's doormat. That is true
of the *arithmetic* — no legitimate arrival at one BUILDING is 18.3 units from
another BUILDING's door — and it is silent about the case where the tightest
pair is one building's two doorways, which is exactly what the tightest pair
in the game turns out to be. FM-83 is corrected in place below.

**Not fixed**, and the shape of the fix is not a bigger margin: widening it
past 18.3 would blind the check on every genuine neighbour it exists for.
Recordings `20260809-195759-flight`, `20260809-203232-flight`.

## FM-92: an NPC screen nobody can name covers the HUD, and every escape is behind it — OPEN 2026-08-10

> **It is not a Daisy Gardens problem, it is a Party Planner problem, and it
> reproduced in DONALD'S DOCK on 2026-08-10** (`recordings/20260810-163821-flight`).
> The toon walked into Donald's Dock's Party Planner on an ordinary drive to
> the Seaweed Street tunnel and got the full-screen **"Public Parties"** panel:
> a hosts/activities list with `Go to Party!` and a red close disc at the top
> right, covering the F1 panel and the book corner. The run logged
> `Options phone in the book corner (battle forming?): the book cannot be
> opened yet` **1,935 times** and could not start the reset it had already
> decided to take. One click on the panel's own close disc cleared it and the
> run recovered by itself — reset, re-localized, resumed, and went on to finish
> the leg. So the panel is dismissable and the bot simply cannot see it.
>
> Two live corollaries worth writing down. The playground gazebos are **on the
> route**, not off it, so this is not a rare event. And two OTHER unnameable
> screens cost hand-clicks in the same session: the mailbox/cattlelog
> **"A new delivery has arrived"** modal, which is up after most logins, and a
> real player's **friend-request panel with SpeedChat open**. Neither is an NPC
> building screen, so a fix scoped to `indoor_ui` will not cover them.


**Three live screens, 2026-08-09, all the same closed loop.** The Daisy Gardens
**Party Planner** gazebo dialog (four occurrences; the worst a **135 s** stall
with the pose pinned at `(-56, 209)`, `20260809-231130-flight`), the Pet Shop's
**"Adopt a Doodle"** panel (`20260809-230013-flight`: **6 991** consecutive
`petshop` ticks, ending in a `lag_hold` give-up at 180 s) and the Clothing
Shop's dressing panel.

**`indoor_ui.identify` names three things** — the gag shop counter, the task
panel and the dialogue balloon — and none of these is any of them. What they
have in common is not that they are unreadable, it is **where they are drawn**:
they cover the HUD, including the Shticker book's corner. So

* `corner_serves_book` never matches the book icon (FM-43's positive gate),
* `BookResetMachine` returns `DEFER` rather than clicking (FM-58, correctly —
  nothing has been touched),
* the anomaly re-fires, the reset defers again, and
* `DeferralWatch` (FM-87) parks the run after `--lag-hold` seconds reporting
  **`the book icon is not in its corner`**.

That last line is the tell and it is why this hid inside FM-87 for a day: the
lag clock is doing exactly what it was built to do, on a state that is not lag
and that no amount of waiting clears. A connection stall ends on its own; a
panel does not.

**FM-73 is the same loop through a screen the readers CAN name** — an NPC panel
left up by a killed run, where `indoor_ui` recognises it and nothing is wired
to click its Cancel. This is the harder half: the recognisers would have to
learn three more screens first, and the third of them (the dressing panel) is a
minigame UI rather than a conversation. FM-43's aftermath is still the
precedent for the shape — **dismiss, do not wait out** — and FM-73's note about
where it belongs (the live loop, where the mouse already lives, handing the
reset a "screen cleared" edge) applies unchanged.

**What is NOT yet measured** is which of the three the toon can be put in
front of unattended. The gazebo is outdoors in the playground and the bot
walked into it while merely routing past, which is the worst case; the Pet Shop
and Clothing Shop need a door the run entered on purpose or by FM-86's mistake.

## FM-91: Daisy Gardens' hedge maze is not in the model at all — FIXED offline 2026-08-10, THE MAZE ITSELF STILL NOT DRIVEN

> **Fixed the same day, and it was one word.** The maze is
> `daisys_garden/maze_collisions`: **121 polygons, 1,491 units** of barrier,
> every one a full-height quad from z 0.00 to 11.52. It wears mask `0x5`, so
> the camera-baffle rule dropped all of it —
> `CAMERA_WALL_KEEP = ("fence", "maze")` restores it, and `maze` matches ONE
> node in the whole game, so every other zone re-extracts byte-identical.
> `is_camera_wall_kept`'s docstring carries the evidence: of the 2,262 recorded
> poses in the maze footprint, **1,244 sit between 1.30 and 1.50 units** of
> these lines — the toon's own collision stand-off — and all 21 that are nearer
> than `TOON_RADIUS` are FM-76 ring-digit misreads of one digit, with two
> frames on disk proving it.
>
> Offline: daisygardens 49,582 -> 46,027 sq units, `evaluate_field_nav` 21/21
> both ways with ticks-outside-the-region **92 -> 38**, effective recall
> unchanged at 99.6%. All four live wedge points flip to `contains=False`.
>
> **THE MAZE HAS STILL NOT BEEN DRIVEN, and the first attempt to say otherwise
> was scored wrongly — read this before trusting any traverse number.**
> `recordings/20260810-165808-flight` was an injected VISIT from the Daisy
> Gardens playground out to Elm Street, chosen because a leg OUT of a
> playground is walked rather than book-teleported. It was scored from
> `telemetry.jsonl` as "204 poses in the maze footprint, median clearance 3.00,
> 105 of them within 3 units of a hedge" and written up as a traverse. Reading
> the storyboard shows it never entered the maze at all. Three errors, each
> worth knowing:
>
> * **The footprint test was PLAN-VIEW and Daisy Gardens is SPLIT-LEVEL.** Of
>   the 204 poses, only **52** are at ground level (z < 5, the maze floor); the
>   other **147 sit on the upper terrace at z ≈ 10**, above and beside the
>   hedges. Pooling them produced the 3.00 median. The ground-level figure is
>   median **1.40** — barely over `TOON_RADIUS` — which reads like a tight
>   traverse and is not one either, see below.
> * **The 52 are not a traverse, they are two corner-clips.** Two poses at
>   `(82.2-82.4, 69-70)`, grazing the box's eastern edge, and the rest at
>   `y ≈ 148-152` where the toon turned west and climbed a ramp (z 0.03 → 4.12
>   over eight poses). The northbound run itself happened at **x 84-93 — 266
>   poses EAST of the maze box entirely**. The toon went AROUND the maze, up
>   the east side, then onto the upper deck.
> * **A pose count in a bounding box is not a path.** Order the poses by time
>   and the shape is obvious; count them and it is invisible.
>
> What the run does support, weakly: the field ROUTED AROUND the restored maze
> instead of through it, and there were **zero `RECOVER STUCK`** entries — which
> is what a correct region should produce, and is consistent with the fix
> without demonstrating a traverse. What it does not support is any claim about
> steering inside the maze corridors.
>
> **The test that would settle it** has to start and end on opposite sides of
> the hedges at GROUND level, and be checked by ordering the poses in time and
> reading the storyboard — a leg from the south of the playground (Toon HQ,
> y ≈ 30, or the Pet Shop, y ≈ 16) to something that can only be reached
> through the middle. Note the two failure modes already burned: a cross-hood
> route reaches the playground by **book teleport** (leg 3 is `drive through
> (book teleport)`), which lands at the centre and skips everything — 43 band
> poses out of 2,224 in `20260810-163821-flight` — and an eastern target lets
> the field go round the outside.

*(The original entry, as written before the fix:)*


**The playground centre is one unbroken slab.** Over `x -80..80, y 60..150` —
the hedge maze, plainly on screen, walls the toon walks into — the extracted
region has **zero obstacles**. Measured against
`WalkableRegion.load("daisygardens")`:

| pose | `contains` | clearance |
|---|---|---|
| **(68.7, 95.2)** — toon pressed into a hedge on camera | True | **16.39** |
| (67.8, 94.7) — wedge 1 | True | 16.2 |
| (30.5, 91.0) — wedge 2 | True | 12.39 |
| (0, 110) — dead centre of the maze | True | **44.2** |

44 units of clearance is the region saying *there is nothing within 44 units of
here*, in the middle of a hedge maze.

**Two independent wedges, and both ran the whole recovery chain out.**
`20260809-222333-flight` holds within 1.5 units of `(67.8, 94.7)` for 90 s and
`20260809-230843-flight` holds `(30.5, 91.0)` for 66 s; each climbs
`unstick_recovery`'s ladder to `still stuck after 6 unstick rounds`, escalates,
and then the book reset ALSO fails — `book reset failed: could not reach map
page` — so the episode ends with nothing recovered.

**Unlike FM-89 there is nothing to restore.** The Donald's Dock fence exists in
the DNA and was thrown away by a rule; the hedges are not in the payload at
all, so no filter, mask bit or margin recovers them. They have to be found in
the DNA and added, and that investigation is running separately. Until then
Daisy Gardens' playground is drivable only in the sense that a route plans:
`evaluate_field_nav` cannot see the difference, because it drives the same
region the bot does.

## FM-90: the harbour is walkable in the model, and the toon swims across it — OPEN 2026-08-10

**This is the half of the water work that did not land, and docs/CROSS_TOONTOWN.md
§8 previously claimed it had.** The named-water cut (§8) removes the EXPOSED
harbour — the part with no floor over it — and that cut held: the bot does not
walk off the dock lip any more. What it cannot remove is the harbour floor that
runs **UNDER** the dock, and that is not a rounding error:

* `data/world/donaldsdock.json` carries **23 `low_ground` pools summing to
  4 977.6 sq units, every one at depth -12.33**, and **all of it is inside the
  walkable region** (dissolved, the union intersects `walkable` to within 0.2
  sq units of itself);
* the four largest span `x -97.6..53.7, y -31.4..73.2` — an apron across the
  middle of the playground, between the centre and the Toon Headquarters
  approaches at `y ≈ 104`. It is not a corner of the map, it is on the way.

**So the toon swims it.** Three independent drownings are visible on the
storyboard frames. Counted over every `donaldsdock` tick in `recordings/` dated
2026-08-09 or later whose panel read `z < -5`:

| state | wet ticks |
|---|---|
| RECOVER LAFF | 6 001 |
| RESET | 1 009 |
| **DRIVING** | **783** |
| RECOVER STUCK | 249 |
| ACQUIRING | 56 |
| **ENTERING TUNNEL** | **50** |
| IDLE | 22 |

The 240 the storyboards attribute to legs with nobody at the controls is the
subset that cannot be explained by a human helping the toon; the rest of the
DRIVING and ENTERING TUNNEL count is the same behaviour with the run's
provenance less certain. RECOVER LAFF's 6 001 is one episode of a toon healing
underwater — which it does, because Donald's Dock is a playground.

**Nothing consumes `low_ground` today, and the obvious fix has already been
tried and reverted.** CLAUDE.md records it: `field_planner.low_ground_cost` /
`WATER_WEIGHT` and `WalkableRegion.low_mask` shipped and were deleted, and the
reason is structural rather than a matter of tuning — a cost shapes the FIELD's
chosen route, water was deliberately never cut from the walkable MASK, and the
mask is what `GapPlanner` reads. So water is not an obstacle to the avoider,
and nothing pushes the toon back out once a cog, a wedge or the follower's
ordinary ±15-20 unit wander (FM-72) has displaced it in. A dry route the toon
does not stay on is not a dry toon. (The numbers published for that attempt
were fabricated; CLAUDE.md carries the correction. Do not cite them.)

**The open question is whether the under-dock water should be cut from the mask
too, and this entry does not answer it.** What is known: a plan-view mask
cannot represent a toon already BENEATH a floor (§8's documented limit), the
dock is walkable ground stacked on top of the same polygon, and cutting by
depth is the threshold rule §8 measured and rejected across the whole game.
Whoever takes it needs to say what happens to the dock above the cut before
writing any code.

> **Corrected 2026-08-10, and the correction changes what to build.** The
> paragraphs above read the `low_ground`-inside-`walkable` overlap as the thing
> the toon drowns in. It is not. Asked of the POSES rather than of the polygons
> — every `donaldsdock` tick in `recordings/` whose panel read `z < -5`, tested
> against the region one at a time — **34 of 1 199 wet poses are inside the
> walkable region**, and the deep settled ones at −12.31 are all outside it.
> The only clean dry→wet transition on disk, `(-53.3, -68.0)` z −0.6 →
> `(-52.9, -68.2)` z −11.77, is already outside the region on BOTH samples. So
> the mask is not routing the toon into water: the exposed cut holds, and the
> overlap the tables above count is the harbour bed under the dock DECK, which
> is walkable ground and correctly so.
>
> **Corrected AGAIN, later the same day, and this time by the crossing test.**
> The paragraph that used to stand here said the toon "falls over a pinched
> shore" — that the route ran within `WALL_COMFORT` of the water because
> FM-89's phantom keep-out had squeezed the corridor, and that widening it
> would end the drownings. The prediction came true and **the mechanism was
> still wrong**, which is exactly the trap this file exists to record: a
> confirmed prediction is not a confirmed explanation.
>
> **Donald's Dock's playground centre is a genuine ISLAND.** Union every dry
> floor in the zone — everything except `underwater_floor_coll` — and it is
> exactly two land masses, **46,898.9** sq units of mainland and **3,043.6** of
> `donalds_dock/island_floor_coll`, and they never touch. The narrowest
> walkable gap is **15.57 units**; between the floors themselves it is 37.33;
> above the DNA's own waterline (`water_camera_collision`, a single plane at
> z = 1.67) it is 42.55. There is no bridge, ramp, gangplank or boardwalk deck
> anywhere in the DNA to have been pinched or dropped — the full node listing
> has no candidate, and along the gap line the topmost floor is the harbour bed
> at z −12.333 at every sample. The region is RIGHT.
>
> **The crossing test is decisive**: over 20 recordings, 99,176 real poses and
> **98,953 consecutive steps ≤ 6 units, island ↔ mainland crossings = 0**
> (6,573 island poses, 43,269 mainland). Of 237 contiguous episodes, none
> touches both. And the frames say it plainly — `20260810-163821-flight/
> rec_9490796.jpg` is the toon on a grassy island ringed by water with the
> Clothing Shop and Toon HQ across it, and `20260809-203232-flight/
> rec_20734484.jpg` is the same toon on the sea floor among seaweed with a fish
> going past. The exit is one continuous slide down the island's own submerged
> shelf, `5.763 → 4.430 → 2.118 → −0.491 → −6.755 → −12.308`, not a fall off a
> lip.
>
> **So the bug is the SNAP, and the belief written into it.**
> `navigate_mission` seeds the field with `FlowField.nearest_reachable`, whose
> `SNAP_RADIUS` is **60.0** — raised from 30 for this very island, on the
> reasoning that it "recovers an OCR wobble or a wedge" over "ground the region
> got wrong". The region did not get it wrong. What the snap does is move the
> plan **44.80 units across open water** and drive the toon at it: live,
> `snapped (-21.009, 15.186) -> (-52.710, 46.850)`, a route built from the far
> shore, first heading due west, and ~40 poses later the toon is on the sea
> floor. It reached the tunnel by walking the harbour bottom and up the far
> bank — the wade is traversable, but nothing chose it.
>
> **And this is where `Back to Playground` lands in Donald's Dock**, on two
> independent sources: the `SNAP_RADIUS` comment's own `(-22.0, 13.0)` and
> recorded reset landings at `(-21.0, 15.2)`, `(-22.6, 11.7)`, `(-28.7, -1.1)`
> across six recordings. So the universal reset drops the run on an island it
> cannot legitimately route out of, and the *cheapest* consequence is a 44-unit
> lie in the plan.
>
> **Nothing offline can see any of this.** No door, tunnel, fishing board or
> hazard is on the island, so `evaluate_field_nav` never simulates a drive from
> it (donaldsdock 32/32) and `validate_world` counts island poses as inside the
> region. The 2026-08-10 Toon HQ run measured 0 wet reads and it is not
> evidence either way: that run arrived on the MAINLAND — **0 island poses, min
> z −2.22** — so it never faced the question.
>
> What to fix is BEHAVIOUR, not geometry: bound the snap by MEANING rather than
> distance (a 44-unit snap is not an OCR wobble, it is "the toon is not
> anywhere this run can drive from", and belongs in `plan_failure` or an
> anomaly instead of a log line the run drives past), and give the Donald's
> Dock landing an answer of its own. Do NOT cut the under-dock water to chase
> this: it would make the island *more* isolated, not less.
>
> One measurement to inherit rather than repeat: `low_ground`'s `depth` is the
> deepest floor INTERSECTING a part, so all 18 Donald's Dock pools report
> −12.33 whether they are the harbour or a shelf just under the surface — and
> one 1,416.7 sq unit pool sits on the island, whose top is +5.74. Nothing
> consumes `low_ground`, so it costs nothing today; do not read those depths as
> surface heights.

## FM-89: 146 water crumbs fenced Donald's Dock off from itself — FIXED and DRIVEN LIVE 2026-08-10

> **DRIVEN LIVE the same evening** (`recordings/20260810-161450-flight`, an
> injected VISIT to Donald's Dock's Toon Headquarters, walked from Toontown
> Central). Scored over the run's own telemetry, **1,603 Donald's Dock reads
> with a full x/y/z**: **0 wet** (against 392 across the five runs of
> 2026-08-09, with three drownings visible on frames) and **0 poses within 8
> units of the wedge point (58.6, 111.7)**, where it had jammed six unstick
> rounds, twice. So the restored fence is steered around, and FM-90's
> correction holds: widening the shore removed the drownings and **no water
> code was written**.
>
> The same run also drove `donaldsdock has no hand graph; driving it on the
> extracted world` — the first live exercise of an ungraphed zone on the flow
> field.
>
> **What it also exposed**: the planner logged `model nav: snapped
> (-21.009, 15.186) -> (-52.710, 46.850)`, a 44-unit snap of a point that IS
> walkable. The Donald's Dock playground centre — where the toon stands after
> every relogin — is on a 2,661 sq unit island, not the 37,939 main body, so
> the field cannot seed a route from the toon's real position. Pre-existing and
> far worse before this fix (that point was in a **29.5** sq unit fragment out
> of 44 components); the fix took it to 2,661 out of 21 and moved Toon HQ onto
> the main body, which is why the pocket warning cleared. Not finished.

**Seen live first, as a wedge with no obstacle.** The toon jams at
`(58.6, 111.6)` on the north side of the Donald's Dock playground, against a
fence that is plainly on screen and that the region calls open ground with
**2.2 units of clearance**. `unstick_recovery` runs its ladder out —
`still stuck after 6 unstick rounds` — and escalates into a book reset, twice,
in `20260809-195759-flight` and `20260809-203232-flight` (and a fifth-round
escape in `20260809-181803-flight`).

**The fence is in the DNA and the extractor threw it away.**
`extract_world.water_surface()` returns **147 parts** for `donaldsdock`, of
which exactly **one** is the harbour (14 287.73 sq units) and **146 are
slivers totalling 0.0066 sq units**, the biggest 0.00056 — floating-point
crumbs left along shared edges where a bank polygon and its bed almost
coincide, not puddles. The shoreline rule drops any fence within
`WATER_MARGIN` (`TOON_RADIUS`, 1.2) of water, and
`donalds_dock/fence_collision_2` — mask `0x5`, a polygon spanning z 3.25..18.00
on the segment `(36.84, 118.71) -> (59.60, 112.89)` — is **0.000 units from a
crumb and 46 units from real water**. Six of Donald's Dock's 26 fence segments
go the same way.

**And the crumbs cost twice.** Buffered by `WATER_MARGIN` they paint about
**4 235 sq units of phantom keep-out** through the playground, shattering the
region into **44 components** — which is what `validate_world --zone
donaldsdock` was reporting as *Toon Headquarters is in a walled-off pocket, not
the main walkable body*, a line that had been read as the pocketed-door defect
(§7) and is a different bug wearing its clothes.

**The fix is an area filter, and its threshold sits in open space.**
`WATER_MIN_PART` 0.1: over every zone the extractor writes, the largest part
below the line is **0.056** (Daisy Gardens) and the smallest genuine one above
it is **0.81** (Maple Street), so there is no water in the game anywhere near
it. Measured over Donald's Dock:

| | before | after |
|---|---|---|
| walkable area | 40 871 | **44 511** |
| components | 44 | **21** |
| dry-pose recall | 84.5% | **92.0%** |
| fences dropped by the shoreline rule | 6 of 26 | **0 of 26** |

Confirmed against the payload on disk: `boundary_margin(58.6, 111.6)` reads
**1.0** where it read 2.2, and both endpoints of `fence_collision_2` now answer
`contains=False` — the fence the toon was wedged against is solid again.

**NOT DRIVEN LIVE.** Everything above is the extractor and the region; no run
has yet driven that corner of the playground with the fence back. The wedge is
the thing to watch for, and its absence is the whole test.

## FM-88: every cast pressed the toon's SHOE, and the backend got the blame — FIXED and verified live 2026-08-08

**The symptom was "fishing does not work", and it had been read as an INPUT
problem for two days.** On 2026-08-06 a fishing task under the default posted
input backend drove to the pond, cast twelve times and caught nothing; the same
task under `--input-backend foreground` was believed to fish normally, so
`task_missions._refuse_unverified_cast` gated fishing behind that flag and
`posted_input.py` recorded the cast drag as the one thing background input
cannot do. On 2026-08-08 the foreground control was re-run — bucket 0/20, jar
pinned at 40, four laps — which is what broke the story open.

**The cast button was not the cast button.** `detect_cast_button` searched
x 0.35-0.65 / y 0.60-0.87 of the frame for a red, round, solid blob and took
the largest. The toon in these sessions is dyed salmon, and two things follow
from that:

* the arm crossing the disc **merges** with it into one 45x33 blob, aspect 1.25
  and fill 0.47, which the shape gates correctly reject — a component is
  measured whole, so anything red touching the disc is measured as the disc;
* the toon's **shoe** at (380, 500) is round (aspect 1.04), solid (fill 0.75),
  the right size and inside that band, so with the disc rejected it won.

Measured over every dock frame in `recordings/` (`tools/ab_cast_button.py`, 13
sessions, 1 998 frames): the old reader reports the disc on 1 589 and something
else on **283**, and every one of the 283 is in the seven sessions that never
caught a fish. The six that worked are a different toon. Nothing in a run says
any of this: `ui_present` is True, the session casts on schedule, the console
prints `fishing: cast (380, 500) -> ...` and only the jar — which the reader
often abstains on — would have shown that no bean was ever spent.

**The fix is two constants, and each is measured against the sessions that
worked as well as the ones that did not.** `CAST_SEARCH_FRAC` shrinks to
0.44-0.56 / 0.66-0.80, because the disc is drawn on the SCREEN and not on the
avatar: it sits at (399.6, 440.1) on the reference captures, (399.8-400.7,
439.9-441.0) over 386 recorded frames of one session, and the same point again
on later sessions with a different toon — the "different toon height" the old
slack allowed for has never been observed, while the shoe it admitted is 0.10
of the frame away. `CAST_STRICT_SAT` (180) then tries the disc's own pure red
first — median saturation 254-255 against 135-140 for that toon's hat, arms and
shoes — which severs the merge; the loose floor FM-56 needs for the pale
cast-animation state is the second rung and answers only when the first finds
nothing. Result: **1 856 on-disc / 1 wrong**, the six healthy sessions
frame-for-frame identical, and false positives over 2 000 frames of runs that
never fished falling 5.80% -> 3.95%.

**And the disc is GOLD while the line is in the water**, which is the second
half and was found by watching the first live run of the fix. FM-56 documented
a third disc state (pale red, sat 82-114, during the cast animation); this is a
fourth and it is not red at all — hue **30**, saturation 249-251, a solid gold
ball in the same 28 px place from the tick the lure lands until a fish bites.
It is the longest-lived state there is, because a line sits in the water for
`no_bite_s` (10 s) against a 2.5 s absence grace, so refusing it makes
`ui_present` False about three seconds after **every** cast. Live, that is
exactly what happened: the cast went out, the jar went 40 -> 39, and the
session announced *"the fishing UI closed"* and walked the toon off the dock —
whereupon the fish it had already hooked surfaced as a catch card over the F1
panel, blinding the leg it was walking, which failed for want of a coordinate
lock and took a book reset. `CAST_GOLD_HUE` is a third rung, after both red
ones and at the strict saturation, because gold is the one hue the bucket and
jar counters share.

**Verified live, twice, on the DEFAULT posted backend.** First run: the press
point moved from the shoe to (400, 440), the jar went 40 -> 39, the line went
out and a Party Clown Fish landed — the cast had been working all along.
Second run, with the gold rung in: 17 casts, 3 catches, bucket 1/20 -> 4/20,
walk to the fisherman, Sell All, task acked — a complete lap with the
foreground held by another window throughout. Recordings
`20260808-214810-flight` and `20260808-220504-flight`.

**The lesson is the one this file keeps re-learning from the other end.** A
backend difference measured through a broken reader is not a backend
difference. The 2026-08-06 comparison was honest in what it did and wrong in
what it concluded, and the thing that settled it was re-running the control
rather than reasoning about the mechanism — which had produced a paragraph of
plausible Panda3D detail about posted `WM_MOUSEMOVE` and a gate on the wrong
module. The gate is gone (`build_task_mission` no longer asks what the input
backend is) and `test_fishing_pipeline.TheInputBackendIsNotAFishingGateTests`
is what keeps it gone.

**Two things this run left open**, neither of them fishing's:

* after the fisherman's sale the F1 panel is plainly legible on screen and the
  reader delivers **y, z and h but no x** for 15 s, so the walk back to the
  dock fails for want of a lock and spends a book reset — once per lap. Frames
  are in `20260808-220504-flight` around t=65295-65305; this is the big-bubble
  camera FM-85 is about, not something fishing does.
* the fishing UI closed on its own after 17 casts with jar 25 and bucket 4/20,
  the session correctly went to sell, and nothing on screen says why the game
  closed it.

## FM-86: a black screen was believed on the strength of the LEG, so any door on the way was "the tunnel" — FIXED offline 2026-08-08 (live run pending)

**Reported by the user**, with two recordings, and they turned out to be one
bug seen through two legs:

* `recordings/20260808-014904-flight` — driving `ttc -> loopylane (drive
  through)`, the toon walked into Toontown Central's **Pet Shop**. The leg
  advanced, `CurrentArea` moved to `loopylane`, and everything after that was
  planned in a coordinate frame the toon had never been in. *"Visiting anywhere
  in the playground leads to the bot thinking a correct transition happened."*
* `recordings/20260808-015130-flight` — driving `loopylane -> Seltzer Bottles
  and Cans (drive through)`, the toon entered a **nameless door 25 units
  short** of the one the card named. Twice, at a pose identical to the decimal,
  because walking back out replans the same leg from the same street.

**The mechanism is one line each way.** `MissionRunner.update`'s DRIVING branch
reads

    elif observation.black_screen:
        if self.leg.drive_through:
            self._advance(now, via_transition=True)

and `WrongInteriorDetector` — which runs first and could have diverted it —
exempted every drive-through leg by construction, on the reasoning that a
tunnel leg's black screen *is* the transition it was driving into. It is not.
It is **a** transition, and which one is a question about WHERE THE TOON WAS
STANDING, which nothing asked.

**The fix is to ask.** `ttbot/mission/entry_check.py` classifies the crossing
from the last pose the F1 panel READ before the blackout against the zone's
extracted door AND tunnel table (`task_resolver.world_entrances`, i.e. the
same `data/world/<zone>.json` the doors already come from). Three rules, each
measured rather than reasoned:

* **the target is an IDENTITY, not a point** — Toon HQ has two door origins 26
  units apart and both lead into Toon HQ, so a nearest-point comparison calls
  14 of its own arrivals on disk a wrong door;
* **nothing within `MAX_GAP` (20) is UNKNOWN, never wrong** — the pose can be
  seconds and tens of units stale on a bad OCR patch;
* **`MARGIN` (6.0)** is `WRONG_DOOR_MARGIN`'s measurement: the tightest
  extracted door pair in the game is 18.3 units, so a wrong verdict needs the
  toon standing on the neighbour's doormat.

`python -m tools.eval_entry_check` scores it over every zone crossing in
`recordings/` with an identifiable target — **354: 339 EXPECTED, 10 UNKNOWN, 5
WRONG, and all five WRONG are real mistakes** (the two above, plus Toon HQ
instead of Cast Iron Kites, the Gag Shop on the way to a tunnel, and the second
Seltzer attempt). Zero legitimate arrivals refused. The ten abstentions are
poses up to 20 s stale, where the check says nothing and the runner behaves
exactly as it did before it existed.

**What each verdict now does.** A wrong DOOR raises `WRONG_INTERIOR` as it
always did, and the executor's walk-in/dwell/walk-out takes it over. A wrong
TUNNEL is resolved by the handler itself, and the extracted table can say
something the book never could — *which* tunnel, and therefore where the toon
is: a workable destination is reported as `reset_graph` and the run replans
from there, an unworkable one (Goofy Speedway) is reported by NAME with no
key, which is what the loop's `area_is_workable` gate turns into the FM-66
escape and then a loud stand-down. **The book is now the fallback rather than
the discriminator** (FM-83's IDENTIFY phase still exists and still runs when
the geometry names nothing) — it costs seconds and a page match for an answer
that can only ever be "a different zone".

**Two loops were closed with it**, because a calm exit that walks straight back
in is not a recovery:

* the confirmed entrance is priced up in the flow field for the rest of the run
  (`NavigationResources.avoid_entrance`, cost only — a keep-out big enough to
  cover a doormat can pinch a street in two);
* and `TaskExecutor.max_wrong_door_visits` (3) bounds it anyway: past that the
  task returns to the playground and replans, and a refused return fails the
  task loudly instead of pacing the doorway.

**Be honest about what the first of those buys**: simulated over the real Loopy
Lane region, from the Toontown Central tunnel to Seltzer's approach, pricing the
offending door up at `BLUNDER_AVOID_RADIUS` 9.0 moves the route's closest
approach to it from **7.09 to 8.82 units** and still arrives. That is the right
direction and it is not much, because the street is only so wide there — and
the follower's own working envelope is ±15-20 units (FM-72), so the route is not
what put the toon on that doormat. The bound is what guarantees termination;
the cost only makes it less likely to be needed.

**The next lever is the DOOR GUARD's table, and it is measurable today.**
`DoorGuard.assess` takes the hand graph's door NODES, and on the door that
swallowed the toon twice the graph node (`21 nameless0`, at (-164.15, 77.77))
is **9.8 units** from the extracted approach (-163.0, 68.0) that the toon was
actually standing 1.8 units from. The telemetry shows the consequence directly:
in the last second before the blackout the guard reported that door at
`distance 11.09` with `block_forward: False` — comfortably outside its 8.5-unit
inner block — while the toon was on the mat. Re-pointing the guard at
`task_resolver.world_entrances` would put the real doormat inside `block_radius`
for the first time. It is a steering change on a load-bearing module, so it
wants its own live run rather than a ride on this one.

Finally, `_reconcile_leg_with_area` no longer parks silently when the toon is
on a STREET the mission has no leg for — that is precisely a wrong tunnel into
a zone the run CAN work in — it asks for the book reset, once per observed
area. In a playground it still parks: Back to Playground is not drawn there
(FM-31), and a toon in a playground is by definition somewhere the next task
can start.

Every judged crossing emits an `entry_crossing` event, EXPECTED ones included,
because a wrong-door line alone cannot tell "it was right every time" from "it
was never wired" — and never-wired is the state this bug lived in.

**ENTERING_TUNNEL was left uncovered, and the first live run said no.** The
argument was that detectors are polled in DRIVING only, that the state is
entered solely by ARRIVING at the leg's own target, and that over all **132**
such crossings on disk the entrance nearest the toon IS the target every time
with 0.00 units of margin for anything else — so polling every detector there
would move the stall / coords-lost / low-laff watchdogs to cover a case the
geometry said could not happen.

The measurement was right and stale. Those 132 crossings predate the
door-entry sequencer, and **live 2026-08-08 a run that entered three doors
emitted ZERO `entry_crossing` rows**: with the sequencer in the tree every
crossing goes `DRIVING -> ENTERING TUNNEL -> DONE`, so the check ran exactly
none of the times it mattered. That is the event doing its job — a wrong-door
line alone would have shown the same silence as a clean run. And the state is
not passive: it holds forward BLIND from a standoff several units out on
whatever heading the toon had, which is precisely how a neighbour's mat gets
crossed at.

So detectors may now declare `POLL_STATES`, and this is the only one that
does — the watchdogs are unmoved, because "have I stalled" and "are my
coordinates lost" are questions a doorway answers wrongly on purpose. In
ENTERING_TUNNEL a crossing is EXPECTED by construction and the leg flag is not
consulted: "a waypoint leg's black screen is always wrong" is the one branch
that fires without the geometry having to agree, and a mislabelled snapshot
reaching it there would turn every legitimate tunnel entry into an anomaly.

**Live, 2026-08-08** (`entry-check` worktree, four runs). Every crossing is now
judged and every verdict matched the screen: `crossed at the door to Seltzer
Bottles and Cans, as planned` with the toon inside talking to **Sid Seltzer**;
the same for Cast Iron Kites; `crossed at the tunnel to punchlineplace, as
planned` on a playground tunnel leg; and `this zone has no extracted entrances`
on every interior exit, which is the abstention working. **Zero false
positives** across every door and tunnel crossing of those runs.

**THE WRONG TUNNEL CAME LIVE, AND THE DETECTION WAS THE EASY HALF** —
`recordings/20260808-154249-flight`, the user's report. Driving `punchlineplace
-> waypoint beside ttc`, the toon walked into the **Donald's Dock** tunnel. The
console said exactly the right things:

```
ANOMALY WRONG_INTERIOR -> RECOVER DOOR: the toon walked into the tunnel to dd_1100
handler_outcome  DoorRecoveryHandler DONE  "that was the tunnel to dd_1100, not
                 punchlineplace -- nowhere the run can drive"   reset_graph: false
```

...and then the run did the wrong thing anyway. `area_is_workable` refused the
area, `_leave_this_zone` teleported, and **Back to Playground cannot leave a
neighbourhood**: it goes to the playground of the hood the toon is IN, so
Barnacle Boulevard became Donald's Dock Playground — still unroutable. The
executor's `_after_reset` then resumed the Punchline Place cog hunt *there*,
and its `load_mission` cancelled the second escape the loop had requested on
that same tick. Net effect: `DRIVING`, `graph_name=punchlineplace`, toon in
Donald's Dock, area key None. `_reconcile_leg_with_area` cannot see it either —
its first guard is `if area_key is None: return False`, which conflates "I do
not know" with "somewhere named that has no graph".

**Resuming is the thing to refuse, not the teleport.**
`TaskExecutor._landed_somewhere_unworkable` reads `CurrentArea`: a NAME with no
key is a positively-read place the graphs do not cover, and a resume there
parks the task loudly instead. A key we hold is workable by construction; an
area with neither name nor key is "I do not know", which is the state a resume
is FOR, so that path is untouched. The run now reaches the stand-down the
escape budget was always meant to end at, and stops driving in a hood it has no
graph for.

### A TUNNEL IS TWO-WAY, and "a journey, not a doorway" was the wrong reading

That stand-down is the right END and it was the wrong FIRST MOVE. Reaching it
cost ~40 s of book reset that could never work, and the recovery was standing
right behind the toon the whole time: **the toon comes out of a tunnel at its
mouth, facing away, and the mouth leads back**. `DoorRecoveryHandler` has had
the machinery since it was written — `TURN_180 -> WALK_OUT -> WAIT_STREET`,
heading-only, no graph, no region, no coordinate frame for the far side, which
is exactly the budget a zone like `dd_1100` affords. FM-86's first version
routed TUNNEL verdicts away from it on the reasoning that a tunnel is a journey
rather than a doorway. It is a doorway.

So `_it_is_a_tunnel` now splits on **workability, not on kind**:

* a destination the run can drive → `done(reset_graph=...)`, unchanged and
  live-tested. Walking back out of a tunnel the bot can work through would
  throw away a free zone change.
* anything else (another neighbourhood, Goofy Speedway, `dest_area_fn`
  unwired) → **retreat**: 180 and walk back through.

Three things make it safe rather than merely cheap:

1. **Across a TUNNEL the entry heading must be a REAL read in the new zone.**
   `WAIT_INTERIOR` gated on `coordinates_ready`, which is True for the whole
   time the dead reckoner is bridging the crossing, and the bridge integrates
   the keys the bot was holding *on the other side*. The same distinction
   `unstick_recovery`, `StallDetector` and `npc_interaction` already make.
   **A DOOR is exempt**, and the reason is not that the bridged heading is any
   better there — it is that a door's recovery does not use it. See
   **"the heading is on the screen and the reader has not got it"** below,
   which is what a session of trying to fix the door's turn actually measured.
2. **Every failure falls back to the old report**, never to an escalation. A
   turn that times out and a walk-out that never crosses both leave the toon on
   the far side, which is precisely what `_stranded` reports — name, no key,
   loop's gate, stand-down. So does a tunnel landing whose panel never reads:
   the table already said where the toon is, and a book reset cannot cross a
   hood boundary to find out. The one exception is a `WAIT_STREET` timeout,
   which still escalates: past the crossing the toon is on its way BACK, so
   naming the far zone would name a place it has left, and a book reset from
   the near side is a working recovery.
3. **The retreat is bounded per run** (`max_tunnel_retreats`, 3). It lands the
   toon at the same mouth, on the same leg, with nothing to stop it being
   clipped again — and unlike a wrong DOOR there is no `avoid_entrance` pricing
   behind it, because `_note_blunder` deliberately skips a tunnel (other legs
   drive into one on purpose). The counter is what guarantees the loop ends at
   the stand-down instead of pacing the mouth.

### Live, 2026-08-08 — the user forced the entries by hand

Provoking a wrong entrance from code is nearly impossible now (the bot enters
the right door every time), so the user walked the toon into them while a
Punchline Place cog hunt drove. `recordings/20260808-183921-flight`, and every
number below is off its `telemetry.jsonl`.

**THE RETREAT WORKS.** The toon crossed into Barnacle Boulevard, and:

```
159.2  bridge, Punchline Place       pos=(764.9, 67.0)  h=121.5  dr=True
160.1  bridge expires                ready=False           <- tunnel animation
163.4  REAL read, Barnacle Blvd      pos=(369.7,-35.0)  h=180.0  dr=False
163.4  turn 180, keys=right          h 180.0 -> 19.9       (1.8 s)
165.2  walk out, keys=up             y -35.0 -> +4.9       (40.6 units, 2.44 s)
167.9  black screen                                        <- crossed back
171.9  REAL read, Punchline Place    pos=(780.6, 90.9)     <- on the tunnel mouth
```

Rule 1 earned its place on the first tick: the bridged pose said 121.5° in
Punchline Place where the game had put the toon at 180.0° in dd_1100.

**And it found the walk budget wrong by one tick.** `retreat_walk_timeout_s`
was 2.5 s, sized on `tools/eval_tunnel_retreat`'s offline median of **5.9
units** from landing pose to mouth over 139 recorded landings. Every one of
those is an **in-hood** tunnel — a cross-hood `dest_key` (`dd_1100`) is a game
zone id no `data/world` file is keyed on, so the harness skips exactly the case
that matters. The real distance here was **43 units**. The retreat was working,
straight and monotone, and the clock beat it by 0.1 s; what that cost was not
the recovery (the toon crossed anyway) but the false `_stranded` that went out
first, which spent an escape teleport on a toon already on its way home. Now
**5.0 s** (~102 units), live-measured, still an order short of the door's 143.

**Exempting the door from that gate is not a nicety, it is what keeps the
door's own recovery alive.** An hour later the toon clipped Phony Baloney and:

```
204.9  real read, street   pos=(424.7, 45.3)  h=0.0   dr=False
205.0  bridge only         dr=True                    <- and nothing else, 3 s
208.0  bridge expires      ready=False                <- the interior never read
213.0  RESET                                          <- 8 s timeout -> escalate
```

Back to Playground, from a recovery that had worked all session — and it took
the NPC visit with it, because `TaskExecutor`'s wrong-door takeover waits on
`zone_verdict`, which is published on the far side of `WAIT_INTERIOR`. With the
door exempt, the same door reads:

```
executor: wrong door -- taking the visit over from the 180-and-walk recovery
executor: spawned 0.0 units from indoor0 -- walking to the NPC
executor: at the NPC - talk to them, I'll walk out after
executor: out of the wrong building -- resuming the task
```

**A dead reckoner is not wrong here, it is answering a different question** —
where the toon would be if it were still in the place it has just left. Across
a tunnel that answer is used and must be refused. Through a door it is carried
and never read.

### The heading is on the screen and the reader has not got it

Worth writing down because a whole session went into the alternative. The user
reported the 180 "fails in street buildings", and four recordings say why:

| recording | door | captured | aimed at | the real indoor read |
|---|---|---|---|---|
| `20260808-193358` | Rubber Chicken Sandwiches | h=107, bridged, **mid-turn on the street** | 287 | h=253 → the door was at **73** |
| `20260808-193242` | an unnamed Punchline door | h=281, position frozen at the street pose | 101 | — |
| `20260808-193544` | Toon HQ | h=212, same way | 32 | h=34 — **inside the 20° tolerance by luck** |

**214° out** on the first, and the third is why the big interiors looked fine
while street buildings did not: the street heading and the interior spawn
heading happened to coincide. Two facts combine — the bridge replays the OLD
zone, and **the loading fade is not uniformly dark enough to hold
`black_screen` for the whole transition**, so `WAIT_INTERIOR` is offered a
not-black tick seconds before the toon is anywhere.

So the gate was made unconditional, and **that is where it stopped being a
heading problem.** Run 3, the Pet Shop:

```
[door recovery: wait interior]  pos=(-115.9, 68.7) h=327.8   <- the street pose
   ... 14 s, no real read, ever ...
coords: panel ROI moved (411, 78, 537, 175) -> (418, 0, 726, 231)
perf: ... coord-lock 0% (reckon 0%)
[RESETTING - RETURN TO PLAYGROUND]
```

The panel is legible on screen throughout — the user could see it — and the
READER delivered nothing: `coord-lock 0%`, with `panel_locator` offering boxes
hard against the top of the frame, which FM-59 refuses by design because a row
lost off the top is DELETED rather than abstained. **A number a human can read
is not a number the bot has.** So the strict gate does not buy an accurate turn
indoors, it buys a 14 s wait and then the same Back to Playground.

A blind REVERSE was built for that — the doormat is behind the toon by
construction, so walking backwards needs no heading at all (`HandlerResult.back`
→ `KeyController.set_back`, the chain `jump` already uses, kept out of
`motion` because dead reckoning has no model for reversing). Run 4 escalated on
it too: `door recovery: reversing did not find the way out`. **All of it is
reverted**, code and plumbing, on the user's call — the wrong-door VISIT stays
the default, because the walk to the NPC is on graphed routes and needs no
indoor heading, which is the one thing this door cannot supply.

What survives is the tunnel half, where the gate is used and works, and this
paragraph. If anyone returns to the 180 indoors, the blocker is not the turn:
it is that `panel_locator` loses the bubble in an interior. Fix that first.

## FM-85: the reader is calibrated for ONE camera, and the panel is a billboard — FIXED offline 2026-08-08 (live run pending)

**Found offline**, from `recordings/20260808-000732-flight` — the first
`--no-tab` visit tour, and the user's report was simply that the coordinate ROI
moves drastically in it. It does, and the numbers underneath are worse than the
report: **52.5% of that run's 5 770 ticks parsed fewer than three rows**, in
blind streaks up to **625 ticks**, on a run whose panel is legible in nearly
every frame the ring recorder kept.

Two separate faults, and they compound.

**1. The window is a rectangle and the panel is not where it is.** `filters.json`
holds one 126x97 box measured on one camera angle. FM-51's rescue searches when
that box has failed ten times in a row, at most once a second, and then adopts
*another fixed box* — which the next camera movement invalidates. That run
relocated 14 times and was blind anyway. `find_panel_candidates` also refuses,
by design, any blob touching the top of the frame (FM-59: rows are keyed
top-down, so a row lost off the top is DELETED and every key moves up one), and
with the camera close that is a large fraction of the frames: on
`rec_286358218.jpg` a panel reading `(2.200 / -3.180 / 0.000) H: 359.000` is
plainly legible and is not offered to the reader at all.

**2. Once found, the reader cannot read it.** Every pixel tolerance in
`coordinate_detector` was measured at the calibrated window's 13-16 px of ink,
and a bubble the camera has come close to is drawn at 20-34. The decimal anchor
is the sharpest: `w <= 5 and h <= 5` for a dot that rasterises **6 x 5**, so the
row does not register — and an unregistered row is not abstained, it is DELETED.
On `rec_284352843.jpg` a panel reading `(-247.795 / 49.381 / -0.500) H: 40.130`
comes back as **`x = -247.795, y = 40.130`**: x right, y the HEADING, a
complete plausible pose that nothing downstream can refuse. That is FM-77
exactly, reached through scale instead of through aspect.

**Fixed** by `ttbot/perception/panel_locator.py` (track the paper every tick,
scan only when the track is lost, offer clipped boxes) plus `Geometry`
(`--coord-detector v3`: every tolerance in units of the panel's own ink height)
plus keying the rows off the panel's `(` and `)` instead of merely checking
them. docs/COORDINATE_DETECTOR.md has the design and the tables; the measurement
is `python -m tools.ab_panel_roi replay`, over 164 recordings and 8 114 frames:

| frames delivering x AND y AND h | calibrated ROI only | + today's search, **rate limit removed** | tracked |
|---|---:|---:|---:|
| all 164 recordings, 8 114 frames | 3 029 | 3 849 | **4 183** |
| the eight `--no-tab` recordings, 2 448 frames | 758 | 871 | **1 219** |

Three things are worth carrying forward from how this was fixed.

**The dangerous direction is the one that reads MORE.** Handing the reader the
whole bubble is handing it a crop that may start below `x`, and keyed by
position that publishes a wrong pose rather than no pose — on
`rec_286223593.jpg` the frame's top edge cuts x and y off a huge bubble and the
survivors key top-down to `x = 0.845, z = 62.878`, about 500 units out. So a
LOCATED box is published only if the panel's own marks said which row is which
(`detect(..., keys_must_be_marked=True)`). Measured, that costs **one frame in
1 460** across the `--no-tab` recordings.

**The marks should KEY, not merely veto.** FM-79 measured that all 8 recorded
frames whose first row CLOSES with `)` were genuinely shifted panels, and then
threw their values away. They are not worthless: `)` at index 0 says x is two
rows above the crop. On the live FM-79 episode that is three correct rows on
each of 56 ticks instead of none. The refusal survives for marks that cannot
all be true at once.

**The correctness check has to know about doors.** The obvious offline check —
consecutive readings that move further than the toon could walk — is dominated
by artefacts: the recorder drops frames, so a pair can be eight seconds apart,
and a pair either side of a door is two coordinate frames. Using the reckoner's
own rule (`8 units + 3 x 20.5 x elapsed`), excluding zone changes, and ignoring
pairs more than 2.5 s apart (the recording's own zone label lags the toon
through a door), the jump counts are 5 / 7 / 6 for the three methods — and
inspecting all of them, **not one of tracking's extra jumps is a located box**:
every one is a door crossing or the single sign-flip misread on the calibrated
window that all three methods make.

### The half that only showed up between ticks

**Reported after the first version was watched** (user, 2026-08-08): the toon
still turns itself round on landing indoors "even though to the human eye the
coordinate is very clear, just somewhat far from its usual position", and the
ROI is visibly jumpy. Both are true and neither is about a single frame -- the
per-frame locator was right and the policy around it was wrong three ways.

**A zone crossing is not a transient miss.** `reset_roi` fires on every
crossing and the reader then waits `RELOCATE_AFTER` (10 ticks) plus
`RELOCATE_EVERY_S` (1 s) before it looks anywhere but the calibrated window --
which indoors is not where the bubble is. One of those seconds usually goes on
the loading screen, where there is nothing to find, which buys another. Two
seconds is `indoor_visit.LOCATING`'s whole patience before it starts turning
the toon (WIGGLE) to shake loose a panel that was never stuck: nobody had
looked at it yet. On `recordings/20260808-000732-flight`, the run the report
came from, three blind streaks reach 60 ticks and the longest is **170** --
5.7 s of a parked toon with the numbers on screen. While nothing has LOCKED
since a world change the reader now hunts: no miss streak, `ACQUIRE_EVERY_S`
(0.2 s) between scans, 1.7 ms each and only while blind.

**A refused row does not move the window.** A tracked box whose values were
refused handed the tick back to the calibrated rectangle and took it again on
the next tick that read. That is FM-70's own distinction -- `baselines` are
not `coordinates` -- not applied one layer up.

**What counts as progress depends on what a search costs**, and this is the
one that cost the most. Without a locator the streak has to be `baselines`,
because the search ADOPTS a rectangle and must not be started by a row FM-4
merely refused. With a locator the scan adopts nothing -- it seeds a track,
re-measured next tick and taken only if it parses more rows than we have -- so
the question is "is there a better window", worth 1.7 ms whenever the tick did
not LOCK. A calibrated window clipping a camera-close bubble sees three
baselines *every tick*, so the old rule never let the search run there at all:
918 pose-complete frames against 1 231 over the `--no-tab` recordings.

**And a remeasurement is not a movement.** The box is the bbox of an
anti-aliased, JPEG-blurred sheet of paper thresholded at one level, so its
edges breathe by a pixel with nothing in the world moving -- half of all
consecutive tracked pairs, median 1 px. The ROI's edges are what `_components`
calls border ink and what `Geometry` measures scale from, so that breath can
add or drop a row on a toon standing still. `STICKY_PX` (3) returns the held
box unchanged below that, so the crop and the read are bit-identical; pairs
with an unchanged box go 46.8% -> 80.5%.

One lesson about the measuring rather than the bug. **The harness was a
re-implementation of the reader**, so when the reader learned to hold a box the
copy went on flip-flopping and the harness could not have seen the change it
existed to measure. It drives the shipped `CoordinateReader` now. What it must
still override is the reader's PATIENCE, and the reason is a property of the
corpus: the ring recorder keeps ~1 frame a second out of a 30 Hz loop, so
between two kept frames a live run has had ~30 ticks and a whole second, and
both budgets are long spent. Counting frames as ticks measures a reader thirty
times lazier than the real one (797 pose-complete frames against 1 231).
**A corpus sampled coarser than the policy it is testing cannot measure that
policy; it can only measure the decisions.**

**Driven live 2026-08-08**, six sessions, A/B'd against
`--no-panel-tracking` on the same binary. The baseline reproduces the report
verbatim (`no coordinates indoors -- turning on the spot to shake the F1 panel
loose`, and it never got past it); tracked, the same visit ran door to door
with the interior identified at 0.0 units. Blind streaks long enough to arm
that wiggle: **24 -> 6**, longest **684 -> 177 ticks**. The ROI is unchanged on
**94.4%** of consecutive ticks, median move 0 px. `bot` 4.7 -> 7.3 ms of a
33 ms budget, fps unchanged at the 30 cap.

**And the wiggle still armed once, which turned out not to be about the
reader at all.** On the landing frames the locator finds the bubble four ticks
after the loading screen and reads y, z and h at once -- and refuses x, because
indoors under `--no-tab` the camera puts the bubble so high that the x row is
sliced in half by the top edge of the screen
(`recordings/20260808-063132-flight/rec_9147453.jpg`). A pose needs x and y,
so LOCATING waits and turning the toon is the correct remedy: it lowers the
billboard into frame. The panel was never stuck; its first row was off the
screen, which is exactly why it looks perfectly clear to a human. Not fixable
by looking harder -- the pixels are not in the frame.

`--no-panel-tracking` restores the search, and `--coord-detector v2` the
reader every recording on disk was made with.

## FM-84: Toon HQ's counter — the toon is PLACED beside the officer, it does not walk there — RESOLVED as not-a-region-bug, shipped 2026-08-07 (live test pending)

**Found offline**, migrating the interiors to model-based navigation
(docs/NAVIGATION.md "Interiors"), and it looked at first like the extraction
disagreeing with 37 recordings about where the toon can stand. It is not: the
region is correct, and the thing it exposes is that today's Toon HQ approach
leg completes on a coincidence. Written up in full because the first reading
was wrong and the evidence that overturned it is the interesting part.

**Shipped on the user's call, 2026-08-07**, with the live test outstanding —
`data/world/toonhq.json` is written and Toon HQ drives on the field like every
other interior. What to watch is at the bottom.

`phase_3.5/models/modules/HQ_interior.bam` models the officers' desk as a
**19x19 hole in the floor** — the `floor collisions` polygons at z = -5 cover
x -30..20 / y -2.9..21 and x -30..20 / y 39..63.1 and the two side strips, and
nothing at all covers x -15..4 / y 21..39 — ringed by four
`counter_collisions` polygons running z -5.62..15. So the extraction, reading
the game's own data exactly as it reads a street, puts the nearest standable
point at the desk's **south face, (-10, 20.5)**, with the four `npc_origin`
nodes 4 to 15 units inside a solid.

The recordings say otherwise, and they are not ambiguous:

| | |
|---|---|
| recordings whose first indoor pose is this door's derived spawn, to 0.01 units | **33 of 37** |
| distinct positions inside the counter ring | 73 |
| ticks spent there | **51,036** |
| where they sit | x -12.7..-10.0, y 21.1..25.1 |
| what the ones carrying a height read | **z = -5.0**, the pit floor exactly |
| the hand `npc` node somebody placed by standing there | (-11.17, 22.67), reached to **0.13 units** |

Not FM-67 contamination: a mislabelled zone does not spawn on this door's own
derived point in 33 separate sessions and then park in the same 3x4-unit
patch.

**The toon does not WALK in there, it is PLACED — and that reverses what the
finding means.** Plotting the poses tick-weighted
(`world_plots/hq_counter_zoom.png`) shows a hard stop at **y ~ 19.1**, which is
the counter plane minus the toon radius, i.e. exactly where the extraction says
walking ends — and then a *separate* cluster beside the officers with **no
trail between the two**. Checked directly: over every recording, only **7**
consecutive-tick steps ever land deep inside the desk from outside it, and each
is a single-tick jump of **5.6 to 11.1 units** starting from a pose on the
counter face:

    (-12.45, 19.10) -> (-10.59, 25.12)   6.29 units in one tick
    (-10.52, 18.88) -> (-11.75, 24.74)   5.99
    (-12.17, 19.10) -> (-10.78, 24.54)   5.61

35,463 of the deep ticks have a step size of 0 — the toon standing still once
it is there. So **the extracted walking region is RIGHT**: the desk is solid,
the toon presses into it at the counter face, and the GAME moves the toon
beside the officer when the conversation starts. The hand `npc` node at
(-11.17, 22.67) is a place somebody was only ever standing *because the game
had put them there*.

**What the risk is, now that it is shipped.**
`FieldFollower` measures arrival as plain Euclidean distance to the goal. Today
the goal is the hand node inside the desk, so the leg *cannot* report arrival by
walking (the toon can get no closer than ~3.4 units against a 2.5 radius) — it
reports arrival only after the game's placement lands the toon on the node.
That accident is load-bearing: it means the leg completes exactly when the
conversation has started.

The derived goal (-10, 20.5) is reachable, so the 2.5-unit radius can complete
the leg at **y ~ 18.0**, about a unit *before* the toon presses into the
counter. If the trigger needs that press, APPROACHING hands to AT_NPC with no
conversation started. What makes this cheap to TEST rather than dangerous is
that the machinery pointed at exactly that symptom already exists:
`_npc_is_silent` holds, the visit spends `max_npc_retries` (3) bumps — and a
bump reverses and walks the toon straight back INTO the counter, so a retry may
itself be what fires the trigger — and only then does the give-up clock
escalate.

**What is NOT the answer.** Dropping `counter_collisions` from the barriers was
tried — it is why `INTERIOR_OPEN_COLLISIONS` exists, and it is right for the
walls — and it does not help, because the floor hole is the real exclusion:
with the ring gone the nearest standable point moves only from (-10, 19) to
(-10, 20.5). Filling the hole from the recordings would be fitting geometry to
telemetry, which is the one thing the extractor must not do. And the region
itself needs no fixing at all — the jump evidence says it is correct.

**What to watch on the live test**, and what to change if it fails: a Toon HQ
visit that reaches `AT_NPC` and gets no task panel, with the console showing
the bumps (`walking into the NPC again (1/3)`). That is this and nothing else —
the drive itself is 4/4 in simulation and the spawn read is exact. The fix if
it happens is an ARRIVAL change, not a region one: an interior leg whose
business is a counter wants to complete when the toon is *pressed against it*,
not when it is within 2.5 units of a point in front of it. A smaller
`INTERIOR_ARRIVAL_RADIUS` for this leg, a drive-through-style hold into the
goal, or an arrival test that watches for the game's own placement — any of
them also removes the current dependence on a coincidence. If the visit works,
the coincidence is simply gone and the counter trigger fires where the walk
ends.

## FM-83: FM-82's first live run — the book was asked, could not read, and the answer was escalated out from under — FIXED 2026-08-07

**Seen:** two watched runs, `recordings/20260807-161643-flight` and
`-162210-flight`. Both end identically: the toon walks into a **tunnel** on
Punchline Place, arrives on **Barnacle Boulevard in Donald's Dock**, and the
run escalates into a book reset with `current_area` still reading
`punchlineplace / source=init` for all 369 RECOVER_DOOR ticks.

FM-82's `IDENTIFY` phase *did* run — the book opens at `rec_258018093` and
reaches the map page at `rec_258018625`, inside the recovery window. Two
separate defects then threw the answer away.

**(a) The template reader lost a confidently-read playground over its street.**
`read_location_by_template` matched line 2 against all **twenty** streets at
once, and at HUD size several are near-anagrams. On the pinned frame
(`reference_ui/return_to_pg/fm83_donalds_dock_barnacle_boulevard.png`, plainly
reading *Donald's Dock / Barnacle Boulevard*):

| line | candidate | score |
|---|---|---|
| 1 | **Donald's Dock** | **0.7623** (runner-up 0.4531) |
| 2, all 20 streets | Baritone Boulevard | 0.7110 (runner-up 0.6099) |
| 2, Donald's Dock's 3 streets | **Barnacle Boulevard** | **0.6099** (runner-up 0.4133) |

Baritone Boulevard belongs to Minnie's Melodyland, so the two lines
"disagreed" and the reader returned **None** — the console's `location:
templates could not read the map page (the reset path never runs OCR)`. A
confident answer discarded for want of a second one.

The fix is the rule the OCR path (`_snap_location`) has always had and this one
never did: **read line 1 first and let the playground arbitrate the street**,
restricting line 2 to that playground's own streets. The unrestricted pass
stays as the fallback for a line 1 that does not resolve, where a street naming
its playground is the only signal there is. And when only the playground
resolves, a **playground-only** reading is returned rather than None —
`bot_init.location_graph_key(strict=True)` refuses to turn that into a
coordinate frame (hub or street is precisely what is unknown), but "which hood
is this, and can the bot work here" is the question a lost toon most needs
answered. Measured over every map page on disk: the Donald's Dock frame now
reads correctly, the estate still refuses (it is in no vocabulary and must),
and TTC playground / Silly Street / Punchline Place are unchanged.

**(b) The door handler and the executor's wrong-door takeover raced, and the
handler won by escalating.** `task_executor` takes a wrong door over and drives
it as a visit nobody asked for (walk in, dwell, walk out — graphed routes both
ways, which is why it is the reliable one), and it claims the tick while it
does. The loop's `executor_handled` branch then skips the driving path
entirely, so `DoorRecoveryHandler`'s turn command is never applied — the
telemetry shows **`keys={'up': False, 'left': False, 'right': False}` on all
369 ticks and the heading frozen at exactly 180.000** — while the handler's own
8 s turn timeout ran anyway and fired `door recovery: 180 turn timed out`,
escalating a working recovery into the ~40 s book reset. That is the user's
"a wrong-door recovery went straight to back-to-pg", and it is why (a) mattered
at all: the fall-through on a failed read went straight into the losing race.

Fixed by making the two agree instead of race, in the order the evidence
demands — **identify first, then choose the recovery**:

* `DoorRecoveryHandler.zone_verdict` is published (`None` while asking, then
  `DOOR` or `TUNNEL`), and `DOOR` is the default on every failure to find out,
  which is what this handler always assumed.
* The executor's takeover no longer fires on the RECOVER_DOOR entry edge. It
  waits for `wrong_door_ready` (the verdict), so a tunnel — where there is no
  building to visit and no doormat to walk back out of — is never taken over,
  and the handler resolves that episode itself with `done(reset_graph=...)`.
  The edge became a per-episode latch cleared where `_prev_state` is, since
  once the takeover fires the executor is in INSIDE and `_step_run` is never
  reached again.
* On a `DOOR` verdict with a takeover configured, the handler enters
  `HANDED_OVER`: BUSY for ever, **deliberately with no timeout of its own**.
  The bound is the executor's — `indoor_visit`'s give-up clock escalates into
  the same book reset — and a second clock racing it is the entire defect.

**(c) The escape teleport was DEFERRED and never asked for again.** Found by
the next watched run, `recordings/20260807-183913-flight`, where (a) and (b)
both worked — `door recovery: the book says Donald's Dock / Barnacle Boulevard,
not punchlineplace - a tunnel, not a door`, then `ACQUIRING -> RESET:
requested: the reset landed where there is no graphed playground`. **31 ms
later** the reset returned `handler_defer: the book icon is not in its corner`
and the runner fell back to DRIVING — the identify read had just that moment
shut the book and the corner icon was mid-animation.

`request_reset` has nobody to re-arm it the way a detector's anomaly has
`_defer_retry_at`, and the workable-area gate is edge-triggered on the area
stamp, which had not changed. So the escape simply vanished. The run then drove
against `punchlineplace` with `current_area` correctly reading
`Donald's Dock / Barnacle Boulevard`, and **RECOVER_LOCALIZATION wiggled it
from 56.6 to 77.8 to 100.8 units off the graph** — 47 units further away —
before escalating into the reset it should have taken at once.

Two fixes, the second more general:

* The gate **retries its own ask** (`AREA_ESCAPE_RETRY_S`, 1.5 s) while the
  area is still unworkable and no handler has the toon. Only the first ask
  spends a `lost_survey_resets` unit: that budget counts journeys attempted,
  and a deferred reset attempted none.
* `LocalizationRecovery` takes a `relocated_fn` and **escalates on its first
  tick** when the runner already knows the toon is not on this graph
  (`navigate_mission.area_contradicts_graph`: an area from an OBSERVATION —
  a book reading at INIT or from a reset's landing/identify — whose key is not
  the leg's). The module rests on "the cheap explanation is an OCR misread, so
  test it before the expensive one", and a positive relocation reading refutes
  that premise; wiggling on top of it only moves the toon further from wherever
  it will have to be replanned from. A `SOURCE_TRANSITION` area never
  contradicts — that is the leg's own expectation written back, so it would be
  the mission arguing with itself.

**(d) A VISIT that entered a NEIGHBOURING door was driven as the real one.**
Reported live, same day. A visit's door leg is **drive-through**, so
`WrongInteriorDetector` exempts its black screen by construction — the intended
entry and a neighbour's door are the same signal to it. And they stay the same
signal *indoors*: a street's buildings share a handful of interior layouts, so
a neighbouring door drops the toon on the same spawn in the same graph, and
`indoor_visit.match_interior` names it happily. It is answering *which layout*,
and no answer to that names a building. The visit then walked to an NPC that is
not the one the card asked for and acked.

**Position inside cannot answer this — the layouts are identical by design.**
The only place the two differ is which door the toon was standing at when it
crossed, which is ordinary street geometry the graph already holds. So
`task_missions.wrong_door_reason` compares the last pose read *before* the
blackout (the entry loses the coordinates) against every door on the street,
and `task_executor` turns a mismatch into the existing `wrong_door=True` visit
— walk in, dwell, walk out, **do not ack**.

**The table is the EXTRACTED world, and the first two attempts at it were both
wrong.** First it read the hand graph through the wrong keys — graphs.json
stores a node's position as `x`/`y` while the loaded networkx graph stores a
single `pos` tuple, so `data["x"]` was None on every node, the filter dropped
all of them, and the table came back **empty**. Not a crash: a silent no-op
that answered "no mistake" for every door in the game, and every unit test
still passed because they all used a hand-made table and none touched a loaded
graph.

Then the hand graph turned out to be the wrong source outright
(`task_resolver.world_door_points`):

* **Completeness.** On the streets the two agree exactly (30/23/43), but the
  TTC playground has **9** extracted doors against the hand graph's **2** — and
  the seven the graph never recorded (Library, School House, Bank, Clothing
  Shop, Pet Shop, Toon Hall) are precisely the ones a playground VISIT now
  routes to. A check reading the graph cannot see a toon standing at any of
  them.
* **Agreement.** Where both know a door they disagree by up to **7.1 units**
  (loopylane), a large fraction of the margin the question turns on.
* **Named doors are not all the doors.** Five per TTC street carry no building
  name; `_world_doors` filters those out, so the check reads its own accessor.
  A nameless door is still a door the toon can walk into.

So the target is the `door_point` (the extracted approach) rather than the
graph node, `TaskMissionPlan` carries it, and everything compares points from
one table. Confirmed against real resolves: *Bottled Cans* on Loopy Lane comes
back `node=32, point=(-380.0, 37.0)`, and the *Toontown Library* comes back
`node=None, point=(60.69, -29.18)` — a door the check now covers and the graph
never knew. Regression tests assert the table has 9 doors on TTC and 30/23/43
on the streets, that no extracted door can accuse itself anywhere, and that a
toon at the School House while the task named the Library is caught.

`WRONG_DOOR_MARGIN` (6.0) is measured, not chosen. Over all 160 graphed door
nodes the tightest nearest-neighbour pair anywhere is **15.1 units** (Loopy
Lane; p05 22.4, median 41.8), so on the worst pair in the game the margin needs
the toon 3 units past the midpoint — about 4.5 units from the neighbour's door,
i.e. standing at it. The legitimate case cannot reach that: a street leg
arrives within 7.0 units of its node, and a toon 7 units off *toward* the
neighbour on that same tightest pair still has the target 7.0 away against the
neighbour's 8.1, a difference of 1.1. A regression test asserts that no door in
`graphs.json` can accuse itself.

> **Corrected 2026-08-10 (FM-93).** The pair-distance argument above, and the
> "tightest pair in the game is 18.3 units" version of it in CLAUDE.md, is
> sound for the ARITHMETIC and does not cover the case it turns out to be
> measuring. Donald's Dock's Toon Headquarters has **two doorways 18.3 units
> apart, both leading into Toon Headquarters**, so the tightest pair anywhere
> is one building's two doors rather than two buildings — and the margin
> therefore does not protect that visit, it guarantees the accusation. It was
> believed that clearing 6.0 units means standing on a NEIGHBOUR's doormat;
> live, it meant standing at the same building's other door. The fix is
> `entry_check`'s identity rule, not a wider margin.

Silence is the default for every kind of
not-knowing — no checker, no pre-blackout pose, no door node, a raise — because
a false positive turns a real visit into a walk in and straight back out, which
costs the task, while a false negative costs one round trip and the book still
refuses to tick the card.

**Verified:** 125 new unit tests, including one that drives the real pinned
frame through reader → graph key → verdict with no stubs between and asserts
`TUNNEL`. **Still not live** — the next watched run is the same deliberate walk
into a tunnel; look for `the book says Donald's Dock / Barnacle Boulevard, not
punchlineplace - a tunnel, not a door`, then the escape surviving the defer and
taking the FM-66 estate route, since Back to Playground from Barnacle Boulevard
lands in Donald's Dock, which is ungraphed.

## FM-82: the reset never looked where it landed, so a tunnel could make the run believe a zone it was not in — FIXED 2026-08-07

**Seen:** reported by the user, 2026-08-07. A toon walks into a **tunnel**
while driving a leg that is not a drive-through one; the tunnel's black screen
is indistinguishable from a shop door's, so `WrongInteriorDetector` fires
`WRONG_INTERIOR`, `DoorRecoveryHandler` turns 180 and walks forward expecting a
doormat, and when that does not bring the toon back it escalates into a book
reset. The reset then teleports the toon "back to the playground" — and nobody
in the process ever finds out which playground that was.

**The bot has exactly one sensor for "which zone is this": the Shticker book's
map page.** It was consulted in two places — the INIT survey, and the start of
a reset — and in neither of them after the toon had been moved by something the
plan did not choose. Everything else that wrote `CurrentArea` wrote an
*expectation*: `_advance(via_transition=True)` adopts the graph of the leg the
mission was routing to, which is the zone on the far side of the tunnel the
plan picked, not the one the toon walked into.

The reset's own belief was an inference too, and this is the sharp half.
`BookResetMachine` read the location at its READ stage, *before* clicking Back
to Playground, and `_finish_back` ended the machine at the instant the teleport
blackout began (docs/BOOK_RESET.md's own known-gaps list said so: "we confirm
the teleport *starts*"). `BookResetHandler._resolve_playground_graph` then
mapped that pre-teleport reading's PLAYGROUND to a graph key, on the rule
*"Back to Playground goes to the playground of the zone you are in"*.

That rule holds for an ordinary graphed street and fails in the two cases a
reset is usually escaping:

* **The Go Home detour** (FM-66) is taken *precisely because* the rule does not
  hold — Back to Playground in an unusable zone lands the toon where it already
  stands, so the machine goes to the estate and resets from there, deliberately
  ending somewhere the pre-teleport reading does not name. The READ stage keeps
  the pre-detour reading whenever it resolved, so the reported landing was the
  zone that was **fled**.
* **A zone nobody planned.** With the belief already wrong, the pre-teleport
  reading is a surprise, and inferring a destination from a surprise compounds
  it. Worse, when the location did not read at all, `_reset_landing_fallback`
  answered with `playground_of(current_area.graph_key)` — i.e. it re-derived
  the landing from the very belief that was wrong.

A wrong area here is silent and terminal: the planner reads the position as far
off-graph, `PLAN_FAILED` fires every tick, `RECOVER_LOCALIZATION` spends its two
attempts and escalates into another reset, which lands in the same place and
believes the same thing. Nothing in the process re-opened the map page —
`auto_pilot` does a full SURVEY once and every later lap is a tasks-only
REFRESH — so the belief stood for the rest of the run.

**Fixed, in four parts.**

1. **The reset reads the map page on the far side.** `BookResetMachine` gained
   a landing pass (LAND_LOAD → OPEN → MAP_TAB → READ → LAND_CLOSE) that waits
   out the teleport, re-opens the book over the DESTINATION, reads "You are
   in:" and shuts the book again; the reading is reported as
   `BookResetResult.landing` and the handler prefers it over the prediction.
   The user confirmed the precondition live: after a Back to Playground the
   book behaves normally and the map page works exactly as it always does.
   Bounded (`LANDING_BUDGET_S` 30 s) and **never fatal** — the teleport has
   already succeeded by then, so every failure inside the pass finishes
   successfully with `landing=None` and the caller falls back to the old
   prediction. No fixed settle after the blackout: the OPEN stage's FM-43
   corner guard is a better one, because it waits for positive evidence that
   the game will serve the book rather than for a duration somebody guessed.
2. **The two readings are resolved by different rules**, and getting this
   backwards would be worse than having no landing read at all. An OBSERVED
   landing says where the toon IS, so it resolves street-first
   (`bot_init.location_graph_key`, shared with INIT so a map page means the
   same thing whoever took it). A PREDICTED one names where the toon WAS, and
   what happened next was a teleport to that zone's playground — so its street
   half is discarded, or the runner would be handed `punchlineplace` for a toon
   standing in the playground, which is FM-10 all over again.
3. **A workable-area gate, with a loud end.** `task_missions.area_is_workable`
   is the one answer to "can the run continue from here" (a graphed playground,
   or a street with a tunnel back to one — graphed alone is not enough, since a
   street with no way home is one a mission can reach the middle of and never
   route out of). The live loop checks it on every newly OBSERVED area, and
   answers a refusal with the FM-66 escape — Go Home, then reset from the
   estate — on the same bounded budget the INIT survey path already used.
   When that budget is spent, `auto_pilot.stand_down` parks the run with a
   reason, which is the string the supervisor's stand-down watchdog matches.
4. **Door recovery asks the book before it assumes a door.** A tunnel cannot be
   read from *inside* — it is an animation, not a place — but it can be read
   from either side, and inside a building the map page names the STREET the
   building is on. So the reading discriminates: the same zone the runner
   already believes means a door (turn 180 and walk out, unchanged), a
   different one means a tunnel and reports `done(reset_graph=...)` — the
   "recovered, but somewhere else" outcome the runner already knows how to act
   on, so the toon replans from where it actually stands instead of being
   teleported home to find out. Every way of NOT getting an answer falls
   through to the old walk-out: walking back out of a door the toon really did
   come through costs three seconds, and abandoning a real door recovery on a
   failed read costs the leg.

**Verified:** 32 new unit tests (`test_book_reset.TestLandingRead`,
`TestHandlerPrefersTheLanding`, `test_door_recovery.IdentifyTheZoneTests`,
`test_bot_init.LocationGraphKeyTests`, `test_task_missions.AreaIsWorkableTests`,
`test_auto_pilot.StandDownTests`); the `FakeGame` double now models the
destination the teleport arrives in rather than ending on a terminal black
frame, so every existing machine test drives the landing pass too. **Not yet
live** — the sequence is one book open on the far side of a teleport, and the
first watched run should be a deliberate walk into a tunnel on a non-tunnel leg.

## FM-81: a won fight is RE-ENTERED two or three times, and every echo banks another defeat — OPEN 2026-08-06

**Seen:** 2026-08-06, the first `--battle-ui v2` live run
(`recordings/20260806-233809-flight`). Two real fights on Punchline Place
produced **eight banked defeats**, which acked an 8-cog hunt after two battles.

The event log says exactly what happens:

```
BATTLE -> ACQUIRING  battle won (rounds=1 | levels=2,2 | actions=gag THROW[1])
ACQUIRING -> BATTLE  battle signal confirmed
BATTLE -> ACQUIRING  battle won (rounds=0 | levels=2,2 | no legible gag panel)
ACQUIRING -> BATTLE  battle signal confirmed
BATTLE -> ACQUIRING  battle won (rounds=0 | levels=2,2 | no legible gag panel)
```

The battle UI does not vanish the instant a fight ends, so the runner's battle
signal fires again from ACQUIRING and the SAME fight is entered twice or three
times more. Each echo reads the identical roster (`levels=2,2`, and `2,1` on the
next lap — the fingerprint that it is one fight, not three), acts in **0
rounds**, never sees a legible gag panel, exits on the coordinate probe eight
reads later, and is reported as a **win**. Both laps of the run show the same
shape.

**This is NOT a v2 bug.** v1 banks one phantom defeat per echo through the same
path — `hunt_verdict` answers 1, and FM-68's `saw_battle_ui` guard is satisfied
because leftover cog plates ARE battle UI. All v2 did was make the over-count
legible by counting per cog instead of per fight. **Any cog hunt run before
today has been over-counting its tally**, with the executor's VERIFY phase (the
book's N/M overriding the tally) as the only thing catching it.

**Mitigated in v2's own tally, not at the root.** `cog_roster.CogRoster.fought`
gates the survivors-are-defeats rule on our toon having been offered a **turn**.
Deliberately NOT `rounds > 0`: FM-68 rejected that test because a real fight
another toon finishes while ours is still choosing acts in no round — but that
toon *did* have a panel in front of it, and an echo never does. A turn means a
gag GRID rather than a red rectangle (FM-68's façade matched `find_panel`, and
`read_grid` returns seven `TrackState`s for any bbox, so only a track reading
`unlocked` is evidence); the flag is sticky, so one good frame per fight is
enough. `BattleReport.roster_tracked` then makes `hunt_verdict` branch on
"this fight counted its cogs" rather than on the defeat list being non-empty —
otherwise an echo, which is won and defeats nobody, falls into the legacy
one-per-won-battle path and banks 1 after all. The roster also only observes
frames carrying battle UI the plates are not part of, since `read_cogs`
false-positives a roster on ~8% of ordinary street frames.

**What is still open is the entry itself.** The right fix is at the runner's
battle signal — a fight that has just ended should hold the detector down until
the battle UI has actually gone, rather than letting ACQUIRING re-enter it. That
is a change to the recovery chain (`BattleEnteredDetector` re-arming, and
whatever re-enters BATTLE from ACQUIRING), so it wants its own watched run;
note that BATTLE-from-ACQUIRING is also what legitimately catches a battle the
toon is dumped into. Until then, every consumer of `battles_resolved` sees
phantom edges — the gag-survey refresh as well as the hunt tally.

## FM-80: an NPC serving ANOTHER toon left the visit parked on "MISSION COMPLETE" for ever — MITIGATED 2026-08-06

**Reported by the user**, who watched it happen indoors: the bot walks in,
walks up to the NPC, and nothing happens — the NPC is mid-conversation with
another player and will not start a second one. The dashboard reads
`MISSION COMPLETE` (the approach mission's own state text,
`navigate_mission` `STATE_TEXT[DONE]`) and stays there.

**Why the toon is stuck.** A toon talks to an NPC by *walking into it*, and an
occupied NPC answers that bump with **nothing at all**: no balloon, no task
panel, no occluded coordinate readout. That is every signal `indoor_visit` and
`npc_interaction` have, so the visit sits in `AT_NPC` looking exactly like the
wrong room. It is also indistinguishable from a healthy park to everything
outside the process: the run prints no `auto: standing down`, no
`Parking in IDLE:`, so `tools/run_bot_supervised.py`'s stand-down watchdog has
no string to match on either.

**Why "no recovery" was literally true.** The one escape was
`indoor_visit.ESCALATE` — 30 s of a hopeless park, then the
return-to-playground reset and the whole walk back. That escalation is
**one-shot and latched** (`_escalated`), and `task_executor._return_to_playground`
refuses when the reset budget is spent or the previous directive was already
RESET. On that refusal the old code returned `_parked_inside()`: the machine
had already spent its only ESCALATE, so the visit could never ask again. Park
for ever, silently, with the task neither acked nor failed.

**The fix is the cheap thing first, and it is the bump itself.**
`indoor_visit.BACK_OFF` holds the back key for `back_off_s` (**1.5 s**, the
user's number) and then raises the ordinary `APPROACH` again, up to
`max_npc_retries` (3) times, ~5 s of patience before each. Only once those are
spent does `_hopeless()` start the give-up clock, so the reset is still there
and still last. It is the same escalation shape as `unstick_recovery` before
the book reset, and the same *diagnosis* as FM-54/FM-57 one storey down (the
fishing pod another player is standing on). **Both callers get it**: the gag
shop has only two counters however many toons are in the room, so its
shopkeeper is occupied exactly as often — `preflight.BACK_OFF` relays it for
`RestockTrip` the way `APPROACH`/`LEAVE` already are.

**Three bounds on the reverse, and the last two are not decoration.** The exit
door sits **18.9–22.3 units behind the NPC** in the four small interiors
(gagshop 18.9, indoor0 19.1, indoor1 19.5, indoor2 22.3; Toon HQ's room is
39.9), the exit watcher runs in *every* phase, and a bot-driven blackout is
indistinguishable from the user's own walk-out — i.e. reversing through the
door would confirm a visit the toon never made and **ACK the task**. So the
reverse ends at the first of: the 1.5 s clock, `back_off_units` (8.0) of
*measured* displacement, and `doormat_keepout` (6.0) units from the interior's
spawn point — which for a door that names its interior IS the doormat
(`graph_io.interior_spawn` falls back to the exit node) and for an NPC layout
is ~3.5 units off it. Spawn-to-NPC measures 15.8–18.9 across the small
interiors, so the keepout leaves at least ~9.8 units to reverse into. Backwards walking is well under half the measured 20.5 units/s
forward, so the clock alone should never reach any of it; the other two are
there because that speed is not measured and a lagging client is not bounded
by any constant here. An unknown pose (panel unreadable) silences both
distance bounds, which is why the clock is short.

**What suspends it.** Anything observed at all: a UI `indoor_ui` can name
(`npc_ui.seen_any`) *or* the fallback watcher seeing the coordinate readout go
away (`NpcInteractionWatcher` past `BEFORE`). The second clause matters —
an NPC screen this bot cannot name still occludes the readout, and reversing
out of one would abandon a conversation mid-line. A screen appearing *during*
a reverse ends it on that tick, wherever it was decided.

**And the forever-park is closed at the other end too.** A hopeless visit whose
reset is refused now `_park_failed`s instead of parking mute — the task fails
loudly, `--auto` gets its tick back, and the supervisor can see it. The toon is
left indoors in that case, which is the honest cost of having nothing left to
drive it with.

**The key is held outside the KeyController.** `street_runtime.HeldKey`, the
seam `tap_key` already occupies: the controller gates on "may the bot drive",
which is deliberately OFF on every tick this fires. It is `"down"` (posted as
`VK_DOWN`, an extended key), it is deliberately kept out of `KeyController.state`
so dead reckoning's `motion` is untouched — the reckoner integrates up/left/right
and has no model for reversing — and it releases itself after
`max_hold_s` (3 s) in case a relay's `continue` ever skips the release.

Tests: `tests/test_indoor_visit.py` `NpcRetryTests` (11 cases: the cycle, the
per-arrival patience, the bounds, both suspensions, the escalation ordering),
`tests/test_task_executor.py` `test_a_silent_npc_is_bumped_before_the_reset` +
`test_a_hopeless_visit_with_no_reset_left_FAILS_rather_than_parks`,
`tests/test_preflight.py` `test_a_counter_that_says_nothing_is_bumped_again`,
`tests/test_held_key.py`. **Not yet live-tested** — the reverse distance is the
thing to watch on the first watched run.

## FM-78: the card crop carried six rows of the NEXT card, and the card below it lost its location — MITIGATED 2026-08-06

Live, `recordings/20260806-142630` (pinned as
`reference_ui/indoor_ui/task_panel_bossbots_sliver.png`). Toon HQ offered
three cards, two marked just-for-fun and one ordinary hunt — **WANTED / 2
Bossbots / Toontown Central** — and the bot refused all three:

```
task_panel: no task chosen: no offered card matched -- offered:
  [0] JUST FOR FUN (skip);
  [1] DEFEAT_COG cog=Bossbot Toontown Central x2;
  [2] JUST FOR FUN (skip)
refusal task_card: the reader read it but marked it unsupported
  raw_lines=['WANTED', '2 Bossbot Toontown Central'], supported=False
```

The refusal itself is FM-71 working exactly as designed: the WANTED target
vocabulary is CLOSED, `"Bossbot Toontown Central"` names no suit, so
`_parse_target(strict=True)` marked the card unsupported rather than sending
the toon out to hunt a cog that does not exist. What produced that string is
the bug, and it is one line of ink two cards away.

**Mechanism.** `indoor_ui._card_box` measures a fixed rectangle off each
Choose button, and on the 3-card panel that rectangle is ~8 px taller than the
cards are apart, so the crop for card N contains the first rows of card N+1.
Here that was the top of the next `WANTED` heading: a band **6 normalized rows
deep** at the very bottom of a 367-row crop, which is `BAND_H_MIN` exactly, and
which spans the middle of the text column, so `_reaches_middle` — the filter
that exists for precisely this class of junk — passed it as body text.

Both body-layout rules read from the BOTTOM. The location scan walks plain
lines bottom-up and stops at the first one that is not a location, *and
everything above a failure is leftover by construction* — so the sliver, not
"Toontown Central", was the bottom-most line, the real location line never got
claimed, two lines landed in `leftover`, and `_read_wrapped_target` did what a
2-line leftover means on a WANTED card: joined them. `_reaches_middle`'s own
docstring describes the identical failure from a scroll-shadow blob; this is
that lesson through a different piece of neighbouring ink.

It bites the MIDDLE card specifically and marginally: measured over the four
panels now pinned, only the slot-1 crop catches its neighbour's heading (slot 0
catches ~2 px, below the band floor; slot 2 has nothing below it). So a hunt
card is readable or not depending on which slot the NPC put it in.

**Fix.** `task_reader._edge_sliver`: a band shorter than 0.6x the card's median
body line AND hard against a crop edge is the neighbour's ink, not this card's
text. Both clauses are needed — a clipped line is still a line, and a header
can legitimately start at row 0.

**Second bug, exposed by the first.** With the target line no longer buried in
`leftover`, the location scan reached it — and `"2 Bossbots"` snapped onto the
Cog HQ **`"Bossbot HQ"`** at 0.734, over `LOC_ACCEPT`, on an `ocr+snap`. The
scan claimed it, `leftover` came back empty, the WANTED branch fell through to
`plain[:1]` and read the SAME line again as the target, and the location fold —
which applies bottom-up, so the higher line wins — published
`playground='Bossbot HQ'` for a card that says Toontown Central. A line cannot
be both, and the target question is the narrower one, so the fallback now drops
that line's location claim.

**Verified** on the pinned frame and on three further live panels captured the
same afternoon (`task_panel_lawbots_and_catch.png`,
`task_panel_pencil_pushers.png`, `task_panel_five_cogs.png`): 5 offered cards
now read `Lawbot x5 / Toontown Central`, `Bossbot x2 / Toontown Central`,
`Pencil Pusher x2 / Anywhere`, `Cogs x5 / Toontown Central`, and the CATCH card
(`20 Fish`) stays `supported=False` and unroutable, which is FM-71 again. All
four panels now select a card where the recorded one selected nothing.
`tests/test_task_reader.py` `PanelCropTests` / `NpcPanelGoldenTests`; the
crop-level test needs no OCR and runs everywhere.

**Not fixed here:** the overlapping crop itself. Trimming `CARD_DY_FRAC` is a
calibrated constant shared by the just-for-fun pixel count and the green
poster fraction, and the reader has to survive a crop that carries junk
regardless — a card at the panel's edge is clipped by the frame the same way.

## FM-79: the ROI's TOP edge ate the x row, and the pose shifted up a key for 56 straight ticks — FIXED 2026-08-06

**Found LIVE**, in the first watched run of `--coord-detector v2`, driving into
a Loopy Lane tunnel. `recordings/20260806-150210-flight` tick 1663: the panel
plainly reads

    (-451.277
     71.765
     0.025)
    H: 90.000

and the reader returns `x=71.765, y=0.025, z=90.000` — y's number in x's slot,
z's in y's, h's in z's. 522 units from where the toon is. It held for 56
consecutive ticks and then shifted again by one more (`x=0.025, y=90.000`).

**Mechanism — FM-77 reached from the other side.** The camera pitches on the
tunnel approach, the bubble rides up, and the x row's digits touch the ROI's
top border, where `_components` drops them as border ink. No glyphs, no
baseline, no anchor, so the row is not abstained — it is DELETED, and keys are
assigned top-down. FM-59 already refuses a bubble running off the top of the
FRAME and its docstring reasons that the other three edges are safe; the fixed
ROI's own top edge is the case that reasoning does not cover.

**Both readers do this identically** — `shipped` and `v2` return the same
shifted values — so it is pre-existing, and the only thing that caught it live
was `DeadReckoner._is_teleport`, which works solely because the toon had a
recent anchor. In ACQUIRING there is no anchor and the shifted pose would be
believed.

**The obvious guard was measured and thrown away.** "Glyph-sized ink touching
the ROI's top border, with fewer than four rows registered" fires on 97 of 811
recorded frames — but 93 of those parse nothing anyway, and of the 4 reads it
would actually suppress, **2 are good**: the top ink is the bubble's own
scalloped outline on one and street scenery above a low-sitting panel on the
other. A guard that is right half the time on the only frames it touches is
not a guard.

**The fix reads the panel's own labels.** `(` is drawn beside x's first digit
and `)` after z's last, nowhere else — so the marks NAME two rows: the opening
row is x and belongs at index 0, the closing row is z and belongs at index 2.
Either landing elsewhere means rows above are missing. Testing only the first
row is not enough, and the live frame is why: **`y` is the unmarked row**, so a
shift of one leaves index 0 with no mark at all; the closing paren is the
reliable one because it sits at a fixed depth whatever happened above it.

It refuses on **positive evidence only**. A row carrying no mark — a relocated
ROI that cropped the paren, a half-drawn bubble, a two-row read that never
reaches z — proves nothing and is left alone. Over 552 recorded frames, 85
first rows open, 402 carry neither mark, and the 8 that close at index 0 read
`4.025`, `4.025`, `0.025`, `4.025`, `0.025`, `0.025`, `4.025`, `0.525` for x:
every one a GROUND HEIGHT sitting in the x slot. Both A/B measures are
**unchanged** by adding it — the hand-read set stays 203 correct / 1 wrong and
the 2 500-frame replay stays at +258 pose-complete frames — so it costs nothing
and removes a whole class of silently wrong poses.

Values are dropped and the BASELINES are kept, so this reads downstream as
FM-42's "structure found, value refused" and holds the ROI where it is.
**Open**: whether a *persistently* clipped panel should instead start FM-51's
relocation search. It would be right when the window is genuinely misplaced and
wrong for the transient tunnel case, and nothing on disk separates the two yet.

## FM-77: a decimal point that rasterised 4x2 DROPPED its row, and every row below moved up a key — FIXED 2026-08-06

`recordings/20260805-150731-flight/rec_81075765.jpg` (eval tag **A00**) reads
`(-106.507 / -27.247 / -1.422) H: 200.519` in crisp 15-px ink. The shipped
reader publishes **`x = -27.247`** — which is the Y value — with `-1.422` in y
and no heading at all.

**Mechanism.** A row is registered by its DECIMAL ANCHOR, and the anchor is the
rightmost small blob whose aspect is 0.45..1.8. On this frame the x row's dot
came out **4 px by 2** — aspect 2.0, one pixel outside the band — so
`_numeric_row_slots` returned `decimal=None` and `detect` did `continue`. The
rows are keyed **top-down by position**, so a row that is not registered is not
abstained, it is *deleted*, and everything below it slides up one key.

That is the failure class this whole module is built to avoid: not a refusal,
not a lost tick, but a **complete and physically plausible pose that is wrong**.
Nothing downstream can catch it — the smoother's `_plausible` and the
reckoner's `_is_teleport` both compare against the last accepted pose, and on a
toon standing still the shifted read is stable, so it is bridged rather than
refused (FM-33's mirror).

**Fix.** `DECIMAL_ASPECT_TOLERANT` (0.40..2.4), selected by
`--coord-detector v2`. Widening is safe for a reason that has nothing to do
with the aspect: the anchor is the **rightmost** small blob and everything the
wider band admits — a minus bar, the H row's colon — is drawn to the LEFT of
the digits. A row offering nothing but a minus registers with no digit slots,
which holds its key and emits nothing: FM-59's rule, and the outcome that was
wanted anyway.

**Scale.** Over 555 random recorded frames, 70 have a row the reader drops; 69
of those are the panel's own `Zone:` / `Ver:` / `District:` lines, which SHOULD
be dropped. The rest are this. Rare — and one of them is worth more than a
hundred refusals, because a refusal stops the bot and this drives it somewhere
else. `tests/test_glyph_matcher.py::DroppedRowTests` pins the frame, and
attributes the fix to the anchor alone (the shipped glyph matcher reads every
digit on it correctly once the row is registered at all).

## FM-76: a plainly legible row refused on a 0.008 margin — for 284 ticks, then the run teleported home — FIXED 2026-08-06

**The user's report: "coordinates lost while I can clearly see them in the
dashboard, along with their detection outlines."** That is exactly what this
is, and it is why it stayed invisible: the row is THERE, the glyph boxes are
drawn, the relocation search is satisfied (FM-70 counts `baselines`, which this
does not touch), and the panel looks perfect. Only the *value* is refused.

**Mechanism.** The shipped matcher normalises a THRESHOLDED glyph onto a 40x40
canvas and blends four features — correlation+IoU (0.60), aspect (0.17), fill
(0.08), hole count (0.15). For the ring digits 0, 6 and 9 the last three are
identical, so only the binary correlation separates them, and binarising is the
step that destroys the one-pixel tail that separates them. Measured on
`recordings/20260806-135008/rec_162986515.png`, a crisp `(-390.741`:

    9: total 0.8462  visual 0.7777  aspect 0.9163  fill 0.9226  topo 1.0
    0: total 0.8381  visual 0.7576  aspect 0.9163  fill 0.9718  topo 1.0
    6: total 0.8317  visual 0.7503  aspect 0.9163  fill 0.9469  topo 1.0

The right answer wins by **0.0082** against `minimum_margin` 0.015, so the row
is refused — correctly by the rule (FM-4: a hair-thin win emits a plausible
wrong coordinate). The visual margin is 0.020 and the blend divides it by five
before the gate sees it.

**What it cost.** In that recording the x row was refused on **284 of the 300
ticks** before the run entered RESET and teleported to the playground mid-leg.
Across all recordings, on DRIVING/ACQUIRING ticks where the reader found at
least three baselines, **17.6% have x or y blank** (`blank:x` alone is 11.1%) —
i.e. the panel was on screen and the pose was not published. 141 838 recorded
ticks report COORDINATES LOST with three or more baselines found.

**And it is not only refusals.** The same weakness emits wrong digits at
smaller panel sizes: `recordings/20260806-122554-flight/rec_157888375.jpg`
plainly reads `(-77.520 / 46.980` and the shipped matcher publishes
`-77.620 / 48.980`, two confidently wrong digits at margins 0.062 and 0.079.

**Fix.** `ttbot/perception/glyph_matcher.py` — grey, paper-aware,
sub-pixel-aligned matching, three lessons this codebase already learned in
`laff_reader` (FM-39): correlate the **anti-aliased ink** rather than a
threshold; **slide** the template and score it at its best offset; and compare
the **paper around** the glyph too, which is what a narrow template cannot fake
and what replaces the old aspect prior with evidence. One matrix multiply per
glyph against a cached bank of pre-placed candidates: **2.1 ms -> 2.9 ms** per
detect.

**Measured, on two axes, because either alone is misleading.**
`eval/coordinate_ground_truth.json` — 53 recorded frames, 206 legible rows,
every value read BY EYE off the very ROI the run used, stratified so the
recovery case, the disagreement case and the control are all represented:

|                | rows read correctly | **WRONG** | abstained |
|----------------|--------------------:|----------:|----------:|
| shipped        | 157                 | **24**    | 25        |
| `v2`           | 203                 | **1**     | 2         |

and on 2 500 random recorded frames replayed at the run's own ROI, frames where
x, y and h all arrive — the condition `CoordinateSmoother` turns into
COORDINATES LOST a quarter-second after it fails — go **67.8% -> 78.1%**. On
the control stratum (both readers agree on every row) `v2` is 72/72, unchanged.

The one remaining error is a **2-degree heading** (`168.191` read for `166.191`,
a 6-vs-8 at 12 px of ink). `MIN_MARGIN` 0.012 is where that was left and the
whole sweep is in the module docstring: 0.030 buys that last error for 67
pose-complete frames in 933, and the thing being replaced is wrong on **11.7%
of the rows it reads** against 0.5% here.

**Hole counting was measured as a way to settle 6-vs-8 and REJECTED**: over all
1 025 hand-read glyphs the enclosed-counter count disagrees with the true
digit's on 23, and **17 of those are `6`s counted as TWO holes** — the stem
closes against the bowl at HUD sizes. A quarter of all sixes is not a
tie-break. (The shipped matcher blends that same count in at weight 0.15, which
is where its own 6/8 confusions come from.)

**It is the default** as of 2026-08-06, after the watched session in FM-79
(three door-to-door VISITs and a won cog battle; on the runs' own telemetry,
driving ticks with x or y blank while the panel was found **32.9% -> 6.4%**).
`--coord-detector shipped` restores the old reader per run, and which one made
a recording is `coord_detector` in its manifest.
`tools/ab_coordinate_detector.py` runs all of the above offline (`truth`,
`replay`, `calibrate`, and `--isolate` to move one knob at a time).

## FM-87: LAG blanks the coordinate panel, the reset it triggers cannot run either, and the teleport is then decided by a race — MITIGATED offline 2026-08-08 (live run pending)

**The report** (user, 2026-08-08, `algans_notes.md`): *"LAG / prolonged lack of
shticker book leads to a backtoPG reset. (technically its prolonged lack of
coords that leads to this) instead, hold off, the situation may recover itself.
if it never recovers for several minutes, the bot ends gracefully."* A previous
attempt did not fix it.

**The chain, and every link of it is doing its job.** A connection stall takes
the F1 readout with it. `CoordsLostDetector` fires after 10 s, `COORDS_LOST` is
the one anomaly still mapped straight to `RESET`, and the reset then finds no
Shticker book icon in its corner — because the states that stop the game
serving the toon are the states that hide the icon (FM-43/FM-75). So it DEFERs
(FM-58), bounces off the missing corner for as long as the stall lasts, and
commits the teleport the moment the client comes back. The run loses its
position, its route and about a minute of walking, to fix something that had
already fixed itself.

Two things are actually wrong there.

**1. The teleport is decided by a RACE, and the wrong runner wins it.** When
the stall ends, the book icon and the coordinate panel come back within a tick
or two of each other — and the icon wins every time, because it is a template
match on static chrome while the panel needs an F1 press, an OCR pass and five
smoother samples. So "the corner serves the book again" *is* the tick the
teleport commits on, and nothing ever re-examines the evidence for it. Two
changes in `BookResetHandler`, both scoped to a reset stamped
`anomaly:COORDS_LOST` that has **clicked nothing yet**:

* `COORDS_RECHECK_S` (3.0) — it must watch the loss CONTINUE for three seconds
  before its first click. Sized against THE RACE, not against the stall.
  Measured over every deferral bounce off the corner in `recordings/` (47 of
  them), the gap between *the corner serving the book again* and *the panel
  reading again* is

  ```
  -1.6 -0.5  0.0 x6  +0.5  +1.7 x3  +1.8  +2.1 x4  +2.5  +2.6 x4 | +5.7 +5.9 +6.2 ...
  ```

  — the icon really does come back first, the panel follows within ~2.6 s, and
  there is **nothing between +2.6 and +5.7**. Three seconds sits in that gap
  with 0.4 s of clearance below and 2.7 s above. (A second, independent gap
  says the same thing: time from the anomaly firing to the next real read over
  all 49 `COORDS_LOST -> RESET` events runs `1.88 2.09 | 5.95 6.30 …`, p50
  12.7 s. Both gaps held when the corpus grew from 258 to 264 recordings under
  three other agents' live runs.)

* `_cause_has_cleared` — any REAL coordinate read inside that window stands the
  reset down through `DEFER`, which hands the tick back to DRIVING with the
  clocks restored and no budget spent.

Narrow three ways, and each clause is load-bearing. **That context only**: a
readable panel disproves a lost lock and nothing else — a wedge is just as
wedged with the coordinates back, and abandoning those causes would be a way of
never resetting at all. **`untouched` only**: past the first click the reset
owns screen state the runner cannot see. **A real read only, never the
dead-reckoning bridge**, which reports ready for its first blind seconds
precisely so the driving path does not notice a gap — standing a reset down on
an estimate would abandon it on no evidence at all.

**How much this actually buys, stated honestly.** Of those 47 corner bounces,
only **19** came from a `COORDS_LOST` anomaly; the other 28 are stall
escalations, requested resets and localization escalations, whose cause a
returning panel does not touch. And of the 18 bounces where the panel came back
inside three seconds, only **2** were `COORDS_LOST`-context. So on the recorded
population this fix removes **2 wrong teleports**, not twenty — and the same
narrowing that makes it rare is what stops it abandoning the other 16 resets
that ought to run. That is the trade, and it is the right way round: the cost
is three seconds on every `COORDS_LOST` reset, the benefit is not teleporting a
toon whose coordinates had already come back.

None of those 49 episodes is the reported lag incident (see below), so this
bounds the cost and the mechanism, not the benefit on the case it was built
for.

**2. And a deferral has no end.** `DEFER` hands the tick back and the anomaly
re-fires a second later, for ever: nothing counts the laps, so a stall that
never clears is a run that never stops and never gets anywhere either.
`MissionRunner.on_defer` now reports every lap and `recovery/lag_hold.py`
(`DeferralWatch`, pure) is the clock: `--lag-hold` seconds (180, the same
`FREEZE_SECONDS` the supervisor uses to restart a frozen client, and it may not
be shorter than the rescue it is waiting for) parks the run and stands `--auto`
down. That is the graceful end the report asks for, and the state it measures
is exactly the one the report names — the coordinates are gone AND the game
will not serve the book. **It deliberately does not try to name the cause**:
while the corner refuses the book the reset cannot run whatever the cause is,
so waiting costs nothing that was not already lost and the only question left
is when to stop waiting.

### What the first live run found: the give-up was watching the wrong branch

**Live 2026-08-08, and it is the reason to drive these things.** With
`--lag-hold 1` armed — a deliberately tiny bound, so that any bounce at all
would trip it — a run held in `RESET` for **256 seconds** and the give-up never
fired.

`_defer_handler` has two branches. A deferral WITH an origin *bounces*: it
hands the tick back to DRIVING and the run keeps moving. A deferral with **no**
origin — `request_reset`, `RETURNING` — has nowhere to hand it back to, so it
*holds* inside the handler. `on_defer` was wired only to the bouncing one, with
a docstring arguing the hold "is a wait somebody is running, not a lap being
spent".

That is exactly backwards, and it is the branch a stall is *most* likely to
reach: a client that is not serving makes missions fail, and a failed mission
is a REQUESTED reset. The bounce at least drives; the hold stands still until a
human arrives — which is the disease this whole failure mode is named after.
`_note_defer` is now called from both branches.

The trigger was incidental but worth recording: the toon was on Seaweed Street
in Donald's Dock, a zone nothing can route out of, so the workable-area gate
requested the escape reset — and the corner would not serve the book. Two
independent things the bot cannot fix, meeting.

### CONFIRMED LIVE, 2026-08-08 — including on the reported state itself

The second run caught the thing all the offline work had been reasoning about
without ever seeing: the client threw **"The server appears to be temporarily
unavailable, still trying..."** mid-session. On those pixels, every premise of
this failure mode is visible at once — the world behind the modal is dark, the
**coordinate panel is gone**, and the corner shows the **Options phone, not the
Shticker book icon**. That is the state the report describes, and it is the
state in which the old reset chain bounces until the client returns and then
teleports the run home.

During it the give-up fired three times:

```
RESET requested: mission failed (...)
lag: RESET has been unable to start for 1s (the book icon is not in its corner)
     -- parking the run
auto: standing down -- RESET has been unable to start for 1s (...)
```

— against **256 s of unbounded holding** on the same branch before the fix.
`--lag-hold 1` was set deliberately to make the bound observable; at the
shipped 180 s the same path fires three minutes in. Events are in
`recordings/20260808-074450-flight` (`lag_hold` / `give-up`).

**What is still not shown live** is the other half: no `COORDS_LOST` anomaly
occurred in either session, so `COORDS_RECHECK_S` and `_cause_has_cleared` have
still never run against a real lost lock. Offline they are 2 of 19 such
episodes; that is the branch to watch on the next unattended night.

**And it is a second reason the frame-motion discriminator was right to go.**
Behind that modal the rendered world is dark and perfectly still — motion ~0 —
which is exactly what a blind bot standing still also produces. The signal that
identified this state was the pair the report itself named: no coordinates AND
no book icon.

### The discriminator that was tried, measured, and thrown away

Do not rebuild this. The obvious way to hold *only* for lag is **"a live client
keeps DRAWING"**, scored as the mean absolute difference between consecutive
captured frames at 100x75 grey. Against ordinary driving it looks superb — on
`recordings/20260806-044210`, frozen in RESET, consecutive frames measure a
median **0.11** against **15.22** while driving, two orders of magnitude.

It is a mirage, and the reason is the bot itself: **a blind bot RELEASES ITS
KEYS**, so the toon stands still and the scene goes quiet for a reason that has
nothing to do with the client. That third population is the one that decides
it. Pooled over the eleven recordings whose `COORDS_LOST` episodes are known to
be wedges and clipped cameras — 3 080 consecutive-frame pairs — blind-but-live
measures a median **0.22** against the frozen client's **0.11**, p10 0.03
against 0.07. There is no threshold in that.

A working prototype was written, replayed over all 257 recordings, and deleted:
at the threshold the two-population measurement suggested it opened 71 holds,
69 of them on recordings with no known freeze, and it would have held — and
after three minutes parked — **15 of the 45 recorded `COORDS_LOST` episodes
that the reset chain recovers today**. That is a throughput regression sold as
a fix. The lesson generalises: measure the population the *bot's own behaviour*
creates, not just the two you set out to compare.

**And the give-up has never been reachable on anything recorded.** Over all 264
recordings there are 47 deferral bounces and the longest is **4.4 s** (p50
0.0 s — most are a single lap, which cannot accumulate at any threshold); none
reaches 60 s, let alone 180. So `--lag-hold` guards a state the corpus does not
contain, which is the same thing the paragraph below says about `COORDS_LOST`.
It is there because a real connection stall lasts minutes by definition and the
bounce previously had *no end at all* — not because the recordings asked for
it. Anyone exercising it live should shorten the bound rather than wait:
`--lag-hold 1` trips on the four recorded multi-lap shapes, `--lag-hold 5`
would not have tripped on any of them.

**What is NOT covered.** *No recording on disk shows the user's own incident.*
All 45 recorded `COORDS_LOST -> RESET` events — 5 in the two days before the
report — are PANEL failures with the world plainly still moving: a camera
clipped inside a wall, a toon wedged in a Toontown Central bin, an oversized F1
bubble, a party invite over the readout. So both fixes are reasoned from the
mechanism and from FM-75's three frozen sessions rather than from the incident
itself, and **neither has been driven live**. The `lag_hold` give-up emits an
event and pins the ring, so the next occurrence says what it was. A freeze that
starts while a reset is already PAST its first click is still FM-75's — that
reset holds rather than defers, by design, and only the supervisor can restart
a client.

## FM-75: the CLIENT froze, and the escape from a frozen client is the one thing a frozen client hides — MITIGATED 2026-08-06

**3.98 hours in one sitting.** `recordings/20260805-084029-flight`: **411 073 of
424 752 ticks (97%) in RESET**, position and heading bit-identical at
`(23.951, 23.562)` the whole way, on a `ttc -> Toon HQ` leg. The bot was alive,
the client was drawing the world, no modal was up, and nothing in the process
was ever going to get out. Two shorter deaths the same way:
`recordings/20260806-044210` (727 s) and `recordings/20260806-061228` (262 s).

**Why nothing recovers.** The conditions that stop the game serving the toon are
the same conditions that stop it drawing the Shticker book icon, and
`corner_serves_book` (FM-43) correctly refuses to click a corner that does not
positively match the icon. So RESET — the universal escape, the thing every
watchdog escalates into — holds for an icon that will never come. It polls no
detectors and `BATTLE_ENTRY_STATES` excludes it, so nothing else can fire
either. `StallDetector` cannot help: it needs the leg to change or the pose to
move, and neither does. The supervisor's three existing triggers all miss it
too — the client is in the world (no modal, no picker), the bot has not exited,
and the status line says RESETTING, not IDLE, so `stood_down()` is false. That
is how 3.98 hours passed with a supervisor running.

**Measured before anything was written** (27 recordings, 2026-08-06). Frozen-pose
episodes ≥ 5 s with a movement key held: **26 "hard"** (position AND heading
bit-identical) and **23 wedges** (position pinned, heading still moving). The
wedges are a SOLVED problem — 21 of 23 free themselves, median 8.1 s, nearly all
through RECOVER_STUCK — and the hard freezes mostly self-clear too: 20 of 26,
median **5.7 s**, ordinary server hitches. The 6 that never recovered all died
in RESET.

**The rule** (`ttbot/recovery/world_freeze.py`, pure, stdlib-only). Bit-identical
`x`, `y` **and heading**, plus an unchanged `mission_state`, for
`FREEZE_SECONDS` = **180 s**, in a state where the bot is trying to move.
Every clause earns its place:

* **heading** is what leaves the wedge path alone for free. A wedged toon still
  turns — `unstick_recovery`'s growing arcs are exactly that — so a wedge never
  looks frozen and the client is never restarted under a working recovery;
* **the state must not be a deliberate park.** Measured over all 128 recordings
  on disk, a bit-identical pose is held for **434 s** in DONE (a finished
  mission: an NPC conversation, a fishing session), **382 s** in RECOVER_LAFF
  (standing in a playground to heal), **191 s** in BATTLE (a fight stands still
  on purpose) and **hours** in IDLE. Any threshold that cleared those would sit
  above seven minutes and catch almost nothing; excluding them is what makes a
  three-minute threshold possible at all. IDLE is the stand-down watchdog's
  business and always was;
* **180 s** sits in a real gap. Over the same 128 recordings the longest
  constant `(pose, heading, state)` run in a driving state that **recovered** is
  **111.5 s** (a slow but healthy RESET); the shortest that **never** did is
  **262 s**. 180 is 1.6× the worst healthy episode and 0.69× the shortest fatal
  one. It is enormously generous against the 5.7 s hitches it must ignore, and
  still saves hours.

An unreadable pose is **neutral** — the panel is perfectly readable through a
freeze (that is how `(23.951, 23.562)` got recorded 409 100 times), so a blind
tick is an OCR event; letting one reset a three-minute clock would mean never
firing, and letting one advance it would fire on a blind toon that was walking
the whole time. It cannot fire on its own either, because the samples bracketing
it must still be identical.

**Where the poses come from.** `navigate_mission` flight-records by default, one
telemetry row per tick carrying `position`, `heading` and `mission_state`, and it
prints the directory on stdout — which the supervisor already tees to the run's
log. So `TelemetryTail` reads the run's own `telemetry.jsonl` rather than
polling the F1 panel itself. That was the choice, and the reason is the testing:
the recordings ARE `telemetry.jsonl`, so the shipped watchdog and its regression
suite consume byte-identical input, and `mission_state` — which the panel cannot
say and the rule cannot do without — comes along for free. A run started with
`--no-flight-record` simply has no freeze watchdog and says so once.

**Verification.** Lag cannot be provoked, so the decision is a pure function over
a stream of `(t, x, y, heading, state)` and is replayed against the real thing:
`tools/build_freeze_fixture.py` harvests episodes out of `recordings/` into
`tests/test_fixtures/freeze_episodes.json` (run-length encoded, 99 kB) and
`tests/test_world_freeze.py` asserts it fires on every episode that never
recovered and none that did — including the 111.5 s RESET, the 189 s BATTLE, the
376 s heal and the 434 s finished mission. End to end through the shipped
`TelemetryTail`, the three fatal recordings each fire at exactly 180 s into the
freeze and the healthy ones never do. **The ACTION is the only part that is
unverified live**; it can be provoked by killing the client by hand.

**The in-process half of this is FM-87** (2026-08-08): the rule above needs a
readable pose, so a stall that takes the coordinate panel with it is invisible
to it. That case is caught from the PIXELS instead (`recovery/lag_hold.py`) and
answered by HOLDING the run rather than teleporting it home, parking after the
same 180 s. Complementary, and neither replaces the other: `20260806-061228`
froze with its pose reading perfectly (this rule's signal, not FM-87's) and
`20260806-044210` froze with it blank (FM-87's, not this one's).

**What is NOT covered, deliberately:** a hung *bot*. If the loop stops, telemetry
stops, no later timestamp ever arrives and the freeze clock cannot advance. That
is a real gap and a different one — nothing here should be tuned to paper over
it. And a freeze shorter than 180 s still costs the run whatever the FSM spends
on it; this catches the deaths, not the hitches.

## FM-74: the reset clicked the map page without opening the book, and the recovery of last resort failed — OPEN 2026-08-05

**Live, and the log is unambiguous.** Between an `--auto` task-list refresh
(which opens and closes the book itself) and a reset thirty seconds later:

```
auto: task 3 finished -- re-reading the list
click open book (try 1) at screen=(773,605)      <- the REFRESH opens it
click close book (try 1) at screen=(773,605)     <- the REFRESH closes it
init: area=unknown laff=unknown gags=unknown tasks=1
auto: starting Pick up a task from Toon HQ
[1/1 ENTERING TUNNEL] pos=(34.9, 16.4) ... x20s
executor: mission failed (tunnel entry never produced a zone transition ...)
RESET requested: mission failed (...)
click goto map page (try 1) at screen=(693,169)  <- straight to MAP
click goto map page (try 2) at screen=(693,169)
click goto map page (try 3) at screen=(693,169)
executor: task NOT acked -- reset failed: book reset failed: could not reach map page
```

**There is no `click open book` between the reset request and the map-page
clicks.** The recorded frame for that window shows the closed green "?" book
icon in its corner and no book on screen, so the machine skipped its OPEN
stage believing the book was already open — thirty seconds and a whole mission
after the refresh had closed it. The reset then failed outright, the task was
NOT acked, and the executor PARKED.

This is the "the Shticker book's page is sticky state the bot neither reads nor
normalises" gap in CLAUDE.md, but sharper: it is not a book left open by a
killed run, it is the bot's own two book users disagreeing about whether the
book is open *right now*.

**Not traced to a line.** What is certain is the click sequence and the frame;
what is not is which piece of state carried "open" across from the refresh.
The next step is `BookResetMachine`'s stage entry — specifically whatever lets
it start past OPEN — and the fix probably belongs with the same normalisation
FM-43 gave the Settings page: *read what is on screen, do not remember*.

**Severity:** recoverable but expensive. The very next reset succeeded and
`--auto` picked the run back up, so this parks a task rather than ending a
night — but a reset that fails is the recovery of last resort failing, and it
happened once in ~25 minutes of productive running.

**Its trigger is worth a look too**, and may be the same wedge family as FM-72:
the mission it killed had failed with `tunnel entry never produced a zone
transition` at the **Toon HQ door**, with the pose frozen at `(34.9, 16.4)`
and `z = 4.024` — the toon standing ON the building's raised porch beside the
doorway rather than in it, with a Party Planner NPC's dialogue up beside it.

## FM-73: an NPC panel left up by a dead run blocks the book for ever, and no watchdog can reach it — OPEN 2026-08-05

**Induced, then recognised.** The bot was restarted seven seconds after the toon
walked into Toon HQ, so the fresh process INIT'd, read `area=Toontown Central`,
planned `ttc -> Toon HQ (drive through)` and drove — while the toon was already
inside, standing at the ToonTask **choice panel** with three cards on screen.
My doing. But the state it landed in is reachable without me, and that is the
entry worth keeping.

What follows is a closed loop:

```
FSM DRIVING -> RESET anomaly=COORDS_LOST (coordinate lock lost for 10s)
handler_defer: {"state": "RESET", "to": "DRIVING",
                "reason": "the book icon is not in its corner"}
Options phone in the book corner (battle forming?): the book cannot be opened yet
... x45s ...
mission: failed - coordinates lost for 45s while driving leg 1/1
FSM FAILED -> RESET (requested: mission failed ...)
[1/1 RESETTING - RETURN TO PLAYGROUND] pos=(27.2, 13.3)   <- for ever
```

The position is a stale ttc pose frozen for the whole episode; the real toon is
indoors and the F1 bubble is not on screen at all. Every escape is closed:

* the book corner shows the Options phone (the game will not serve the book
  while a panel is up), so `BookResetMachine` holds — correctly, per FM-58,
  once it has touched anything;
* `npc_interaction` would happily work that panel, but it only runs in the
  executor's INSIDE phase, and the mission never got there — there was no door
  crossing for this process to see;
* and the supervisor cannot help either: its stand-down markers are
  `auto: standing down`, `executor: task NOT acked` and `Parking in IDLE:`,
  none of which this prints, and a restart would inherit the same panel anyway.

Clicking the panel's **Cancel** by hand cleared it instantly and the reset,
the localization and the task loop all resumed on the next tick.

**Why it is reachable unattended:** the supervisor kills the bot on any client
hiccup, and the fail-safe crash the same night proves a run can die at an
arbitrary moment. Die during an HQ or shop visit and the next run starts with
a panel up.

**The fix already has a precedent — FM-43's aftermath.** The Settings page left
up by a killed run is *dismissed, not waited out*: `detect_settings_page` routes
both `open_book` and the machine's SETTINGS stage to click its close X, checked
BEFORE the corner gate, because dismissing is actionable where waiting is not.
An NPC panel wants exactly the same treatment, and the readers exist —
`indoor_ui.identify` already names `UI_TASK_CHOICE` / `UI_TASK_RETURN` /
`UI_GAG_SHOP`, and `indoor_ui_actions` can click their Cancel. What it costs is
a dependency from `book_reset` (deliberately light) onto `indoor_ui`, so the
cleaner shape is probably the live loop's: recognise it where the mouse already
lives and hand the reset a "screen cleared" edge.

## FM-72: the follower wanders ±15-20 units off the corridor, and Punchline Place is graphed close enough to its buildings for that to cost — MITIGATED 2026-08-06 (obsolete on the default path)

**Three incidents in ten minutes of one supervised run**, all the same shape
and all on Punchline Place's long leg (`punchlineplace -> waypoint beside dd`):

* wedged on a building corner at `(441.4, 49.8)`, 11.8 units west of edge 8->9
  (which runs x ~454); freed by `unstick_recovery` in 4 rounds / 47 units;
* walked through an **ungraphed** door at `(285, 66)`, 15.0 units west of edge
  6->7 (x ~300) -- twice, ~100 s apart. `RECOVER_DOOR` escalated both times
  (`interior never became readable`) into a book reset. ~15 s each.

Every one of them was plain route driving: `homing_locked False`, `threats 0`,
`heading_bias 0`, `forward_allowed True`, keys `up` only. Not a homing lane
(FM-14), not avoidance.

**Measured over every recorded DRIVING tick, distance to the nearest graph
edge**, with the FM-69 paren reads (which put the toon 650 units off) excluded:

| graph | n | median | p75 | p90 |
|---|---|---|---|---|
| ttc (playground) | 47 149 | 2.4 | 7.7 | 15.1 |
| sillystreet | 48 851 | 6.6 | 11.8 | 16.2 |
| loopylane | 3 939 | 8.1 | 14.1 | 16.9 |
| punchlineplace | 14 048 | 9.5 | 15.6 | 23.0 |

And on Punchline the wander is **symmetric, not a bias**: 7 606 ticks left of
the edge against 7 017 right, signed cross-track p10 −15.6 / median +0.6 /
p90 +20.6.

So this is not a Punchline steering fault and not a drift to one side. The
follower simply does not hold a corridor tightly on any street -- ±15-20 units
is its ordinary working envelope -- and Punchline's serpentine corridor (the
route weaves x~300, x~454, x~526 between building blocks) is drawn close
enough to the shopfronts that the envelope reaches them.

**Two ways to fix it were offered, and neither is what happened:**

1. **Graph data** -- move Punchline's vertical runs toward the street centre,
   and/or give those edges a `width` (only the two tunnel-mouth edges carry one
   today). Cheapest, no code, no risk to other streets.
2. **A cross-track term in the follower** -- which is the steering path and
   would change every street's behaviour at once.

**RESOLVED 2026-08-06 by deleting the premise.** Model-based navigation is the
default and it has no corridor: `field_planner.FlowField` runs a
clearance-shaped Dijkstra over the zone's real collision geometry, so "distance
to the nearest graph edge" is no longer a quantity the follower has an opinion
about, and the cost is shaped by **clearance** -- `WALL_WEIGHT` 3.0 at zero
clearance falling to 1.0 beyond `WALL_COMFORT` 6.0 -- which is the property this
FM actually wanted. The cheap line runs down the middle of the road and the
shopfronts are priced up, on every street at once, without moving a node.
Note that option 2 would have been the *wrong* fix for the reason FM-2 gives:
a cross-track term is an instinct to walk back toward whatever pushed the toon
sideways, which is usually a cog. See docs/NAVIGATION.md.

**What is still live:** `--nav graph`, and any leg that falls back to it
(interiors, tunnel mouths, an unextracted zone) steers exactly as measured
above. The recoveries handle those as they did -- the wedge costs ~3 s, the
wrong door ~15 s. Nobody has re-measured Punchline's cross-track distribution
under the field, and the honest reason is that it is not a meaningful number
any more; the metric that replaced it is `tools/evaluate_field_nav`
(punchlineplace 45/48 simulated drives arrive, 2026-08-06).

## FM-71: a garbled card became a runnable task, and the bot spent its whole reset budget on it — MITIGATED 2026-08-05

**What the run published**, from the `--auto` option list after a task-list
refresh:

```
init: option 'Defeat Cog No OK  |  Loopy Lane / No OK' | Task(
  kind='DEFEAT_COG', cog='No OK', count=None, progress=None,
  location=Location(all False), supported=True, confidence=0.399,
  field_confidence={'header': 0.0, 'target': 0.399},
  raw_lines=["Box O' Crayons", 'No OK'])
  | generic cogs: any street works, chose a graphed street
auto: starting Defeat Cog No OK  |  Loopy Lane / No OK
```

Every field says the card did not read. The header scored **0.0** — not a
near-tie, no match at all. There is no count, no progress bar, and no
recognised location. `"Box O' Crayons"` is a Toontown Central *building* and
`"No OK"` is in no vocabulary the game prints on a WANTED card. And it ran:
three resets on Loopy Lane, the whole `max_resets` budget, on a task that does
not exist.

**The mechanism is one line.** `_parse_target` ends:

```python
    else:
        task.cog = body or None
```

so a target line matching no plural, no suit name, no department and no
generic word is kept VERBATIM as the cog. `task_resolver` then cannot place
`"No OK"` on any street, falls through to *"generic cogs: any street works"*,
and picks a graphed one.

**This is FM-28's lesson one card-kind over.** The RECOVER card's `from:`
caption is believed **only on an `ocr+snap`**, precisely because a guessed suit
picks the wrong street. The WANTED card's own target line never got the same
treatment — and its vocabulary is *closed*: every card the game prints there
names a suit, a plural, a department, the generic word, or a building spec.
A body matching none of them is a failed READ, not an exotic cog.

So `_parse_target` grew a `strict` flag, passed only from the WANTED/DEFEAT
branch: the text is still kept (the dashboard should show what was read) but
`supported` goes False, `_task_card_is_routable` refuses it, and `--auto`
takes the next runnable option. The asymmetry is deliberate and tested — a
RECOVER card whose source did not read is still a real task, and a generic
hunt is what most of them mean.

**Still open:** *why* the card read that way. No frame of the book page
survived in the ring recorder (page-title score peaks at 0.36 against the 0.60
accept on every keyframe kept), so whether this was a VISIT card whose header
failed, a mis-cropped poster, or a page caught mid-draw is unknown. The guard
above makes the outcome safe either way; a capture of the offending page would
make it diagnosable.

## FM-70: 12% of all ACQUIRING episodes end in "no coordinate lock within 15s" — and it fails the task — OPEN 2026-08-05

**Found by chasing the wrong thing, which is worth recording.** Live, a task
died with `no coordinate lock within 15s on leg 1/3` and the executor PARKED.
The frame said why: the zone-loading splash, the gold *"MISTER MAN starring
in… THE PLAYGROUND"* card the game draws after the reset's teleport. Measured
on that recording it was up for **15.86 s** against a 15 s budget — the runner
has no idea it is a loading screen (it is 84.6% warm gold, not black), so the
reacquire clock ran through it. Same class as FM-12 / FM-22: a screen the
bot's own reset caused, charged against the bot.

**But the splash is not the story.** Two measurements changed the picture.

*One:* gold fraction alone cannot recognise it. Swept over all 137 806
recorded frames the histogram runs 0.0 → 0.9 continuously, and the frame
scoring **0.927** in `mission_state BATTLE` is a top-down battle camera on
cobblestone pavement. 514 frames clear 0.9. A splash detector needs a second
gate (smoothness, the progress bar, the absent HUD) and none of them is
measured yet.

*Two — and this is the finding:* the distribution of ACQUIRING episode
durations over every recording is **censored at the timeout**.

| seconds | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 11 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| episodes | 49 | 60 | 54 | 5 | 7 | 13 | 7 | 3 | 2 | 3 | 2 | 1 | **20** | **8** |

163 of 234 episodes finish inside 2 s; a thin tail runs 3-13 s; and then
**28 pile up at 14-15 s**, which is the shape of a distribution that was cut
off rather than one that ended. **28 of 234 (12%) of all reacquires fail the
mission.**

Of those 28, exactly **one** is the loading splash (peak gold 0.845); the rest
peak at 0.0-0.6, i.e. ordinary world frames. So the splash is ~3% of the
problem and the other 97% is the coordinate reader failing on a panel that is
on screen.

**What the reader was doing during them** (`coords.rows_found` vs `parsed`,
over the 5 774 informative ticks — older recordings predate the column):

| rows_found, parsed | ticks | meaning |
|---|---|---|
| 0, 0 | 3 141 | **no rows at all** -- the bubble is not in the ROI (FM-51's shape) |
| 2,2 / 2,1 / 1,1 / 3,2 / 2,0 / 1,0 | 2 490 | structure found, too few rows for a lock |
| 3,3 / 4,4 / 4,3 | 132 | enough rows -- not these ticks |

And the values MOVE across such an episode (`17.000` → `29.586` → `35.823` →
`45.212`), so the toon is driving, not wedged: the panel is there and partially
legible for fifteen seconds without ever giving the lock enough rows.

**The half of it that IS fixed: the relocation search could not see its own
trigger.** Split the 13 timed-out episodes by what the reader saw and they are
bimodal — 7 where the window found NOTHING for the whole 15 s, and 6 where it
found rows on essentially every tick and still never locked:

```
recording                 dur  ticks  zero-row  max rows
20260805-063448-flight   15.0    446       446         0
20260805-071019-flight   15.0    443         0         3
20260805-084029-flight   15.0    445         0         3
20260805-084029-flight   14.9    444         0         4
```

In that second group the parsed keys are stuck on `('x', 'y')` for hundreds of
ticks and the occasional four-row sample reads `z = 323.327` — a height of 323
is not a height, it is a **row shift**: the window has slid so only the bubble's
lower rows are inside it, and the reader keys them top-down as x, y, z, H.

`CoordinateReader.read` reset its relocation streak on **any parsed row**:

```python
if self._rows(result) or not self.relocate:
    # Any row at all means the window is still over the panel ...
    self._misses = 0
```

A half-clipped panel parses two rows every tick, so `_misses` never reached
`RELOCATE_AFTER` (10), `_maybe_relocate` never ran, and the window was never
corrected. The comment's reasoning is right about FM-4/FM-42 (the row is
THERE, the value is refused) and wrong about a window that cannot see the
panel — and FM-45 already added the field that tells them apart,
`DetectionResult.baselines`, which counts rows the detector found STRUCTURE
for whatever became of their values. The streak now starts when
`len(baselines) < ADOPT_MIN_ROWS`.

**Measured, replaying the real reader over the recordings** (frames with a
lockable read, i.e. >= 3 parsed rows, and how many times the window moved):

| recording | frames | lock old | lock new | relocations old → new |
|---|---|---|---|---|
| 20260805-063448-flight | 2 048 | 1 263 | 1 263 | 0 → 0 |
| 20260805-065229-flight | 2 592 | 1 098 | 1 104 | 1 → 1 |
| **20260805-071019-flight** | 1 610 | **20** | **741** | 0 → **1** |
| 20260805-082630-flight | 1 553 | 237 | 415 | 1 → 1 |

37x more lockable frames on the worst recording, from ONE extra relocation,
and the healthy recordings are untouched — no thrashing, which was the risk.

**The other 7 episodes are DIAGNOSED but not fixed, and the obvious fix is a
trap.** Live 2026-08-05, a second mission died the same way
(`coordinates lost for 45s while driving leg 2/3`). The frame settles it: the
bubble is **plainly legible on screen** — `(-147.305, 26.400, 0.025)
H: 189.631` — but it has drifted below the calibrated window, so `rows_found`
is 0 for the whole 45 s. That is what the relocation search exists for
(FM-51), and it ran ~45 times without adopting anything. Why:

* `find_panel_candidates` DOES find it, exactly: box `(404, 149, 521, 268)`;
* the detector reads **0 rows** from that box, so it never clears
  `ADOPT_MIN_ROWS` and the window is never moved;
* and it is not the box — every tighter crop around the numeric rows reads 0
  too.

It is the SCALE. The panel is a billboard over the toon's head, so a camera
further away renders it smaller:

| | median glyph height | baselines |
|---|---|---|
| healthy calibrated panel | **15 px** | 4 |
| this drifted bubble | **9 px** | 7 |

Nine-pixel glyphs are below what the digit bank resolves. The structure is all
there (7 baselines, including the Zone / Ver / District lines the calibrated
ROI excludes) and not one value parses.

**Upscaling the crop before detection is the obvious remedy and it produces
CONFIDENTLY WRONG NUMBERS**, which is the one direction this reader must never
go:

| scale | reads | truth |
|---|---|---|
| 1.0 | nothing | `(-147.305, 26.400, 0.025) H: 189.631` |
| 1.5 | `26.400`, `168.631` | H is 189 |
| 2.5 | `147.305`, `0.025`, `169.631` | **minus dropped**, H is 189 |

A dropped sign mirrors the toon across an axis and nothing downstream can tell
(FM-42); a wrong heading is worse than no heading. So nothing was shipped.

**What it needs is a capture, not more thought.** These are 9 px glyphs in a
recording JPEG, and recorded frames are lossier than what the bot sees — the
standing warning in this repo, and the reason the numbers above cannot settle
whether a lossless small bubble would upscale correctly. The next step is a
LOSSLESS capture of a small-rendered panel (`--record` while the camera is
pulled back), and only then a decision between rendering the digit bank down
to 9 px and upscaling with a margin test strict enough to abstain rather than
guess.

**Also still open:** the splash, a real but minor contributor (1 of 29), which
needs a measured second gate before any detector for it is trustworthy.

## FM-69: X's opening `(` read as a leading `1`, putting the toon 1 000 units off its own street — MITIGATED 2026-08-05

**Live on Punchline Place, and it is a one-pixel coin flip.** The bubble read
`(433.400`; the reader reported **`1433.400`**. Two frames 94 ms apart of the
identical on-screen `(425.456` came back `1425.456` and `425.456` — so this is
not a rendering accident, it is a threshold sitting exactly on a boundary.
Both frames are kept as fixtures
(`reference_ui/coords/fm69_paren_read_as_one.png` and
`…_same_number_read_right.png`) because the synthesizer in
`tests/test_coordinate_detector.py` rasterises too evenly to reproduce it.

**The mechanism.** `_numeric_row_slots` builds its digit candidates from the
row with two shape tests: `0.68 * typical_height <= h <= 1.20 * typical_height`
and `w / h <= 1.15`. Measured on those frames the glyphs are

| glyph | w | h |
|---|---|---|
| digits (incl. a real `1`, from `H: 114.757`) | 4–12 | 13–15 |
| X's opening `(` | 5 | 18 |
| z's closing `)` | 5 | 18–19 |

The paren's aspect is 0.28, well inside `<= 1.15` — narrower than a digit, not
wider — so only the height ceiling stands between it and the digit run. And
`typical_height` is the **median of every glyph in the ROI**, which came out
**15** on one frame and **14** on the other: `1.20 x 15 = 18.0` admits an 18 px
paren, `1.20 x 14 = 16.8` rejects it. Admitted, it sits one pixel left of the
leading digit — inside the integer walk's `gap > 5` cut — and the digit bank
matches a narrow vertical bar as `1`.

Worse, the sign logic never gets to object. FM-42's paren evidence is gathered
from a window `0-4 px` left of the **first integer digit**, and consuming the
paren AS a digit moves that cursor past it: the window then looks at empty
paper and reports a confident "positive".

**The fix is the invariant the height is not: a digit sits ON the baseline.**
On every one of those frames every digit's bottom lands exactly on the row
baseline (deviation 0) while both parens hang **4 px** below it, so
`DIGIT_MAX_DESCENT_FRAC` (0.15 of the typical height, floored at 2 px) drops
them from the digit list without touching the `flank` the sign window reads.

**Why it mattered more than a wrong number.** The bot drove Punchline Place
believing `x = 1433` on a graph whose nodes span `x = 0.4 … 786`, so every
steering decision on those ticks pointed at a target 650 units in the wrong
direction, and two stalls followed within 30 s (both recovered by
`unstick_recovery`, which is the only reason the run survived to show the
symptom).

**Measured over all 63 959 recorded frames**, old rule vs new:

| | frames |
|---|---|
| read changed | 1 837 |
| …of which the change is exactly a dropped leading `1` | **1 726** |
| x rows that abstained before and now parse | **111** |
| x rows LOST | **0** |
| any other coordinate key touched (y / z / h) | **0** |

The gains are the other half of the same fault: with a fourth "digit" in the
integer run the row sometimes failed its slot or margin test outright and
abstained.

**The falsification the count alone cannot give.** A dropped leading `1` that
was REAL would make the position series less physically continuous, not more.
Over `20260805-134555-flight` (1 236 consecutive parsed x reads):

| | old | new |
|---|---|---|
| consecutive-frame jumps > 200 units | 64 | **9** |
| mean consecutive-frame jump | 51.96 units | **4.93 units** |

A toon walks 20.5 units/s at ~30 fps, so ~5 units per parsed pair is the
honest number and ~52 was the fault printing itself.

## FM-68: the bot "won" 21 fights in 90 seconds without a cog on screen — MITIGATED 2026-08-05

**The shape.** Live on Punchline Place, immediately after a real fight ended:

```
combat: battle over after 0 round(s) (coordinates readable x8)
executor: battle done, defeats 9/5
executor: believed done -- verifying against the book
executor: BATTLE during verification -- deferring the check
progress: 4/5
combat: battle over after 0 round(s) (coordinates readable x8)
executor: battle done, defeats 10/5
```

…and so on to **26/5**, one lap every four seconds, until the run was stopped.
Unbounded: nothing in the loop ends it.

**Ground truth first.** The pinned frame for every one of the 21 `battle_start`
events shows the toon standing still on the street with the F1 bubble plainly
readable and no battle UI anywhere. What `find_panel` matched, on all of them
identically, is `(462, 0, 331, 169)` — **the orange building façade in the
top-right corner of the screen**.

**Why the detector accepted it.** `find_panel` asks for a red-hue blob with
`area >= 1.5%` of the frame, `w >= 35%` of its width, and aspect in 1.9–2.9.
The façade is 331x169 → aspect 1.96, width 0.41, and that is the whole test.

**Why it repeated for ever.** The battle signal is
`not fix.real_ready and not black and is_battle_frame(frame)`. After each
phantom "win" the runner re-enters ACQUIRING, where `real_ready` is legitimately
False until the smoother relocks — so the next frame of the same building fires
the same signal. Phantom win → ACQUIRING → phantom win. The executor's VERIFY
book read *did* complete every lap and *did* say `4/5`, but it was deferred by
the next phantom before it could correct the tally, so the count only ever went
up.

**Two layers landed, and both are needed.**

1. `combat_vision.find_panel` — the entry gate; see below.
2. `combat_controller.battle_ui_evidence` + `BattleSummary.saw_battle_ui`, and
   `BattleHandler` refusing to call a fight a WIN when no frame of it ever
   carried a piece of the battle UI. It still leaves BATTLE (there is nothing
   to fight) but publishes nothing: no `BattleReport`, no `battles_resolved`
   edge, no gag stock folded back from a bag that was never read. This is the
   layer that stops the *damage* whatever fools the detector next, and it is
   deliberately NOT "rounds fought > 0" — a real fight another toon finishes
   while ours is still choosing legitimately reports 0 rounds, and it still
   parses a cog plate. Measured on the FM-68 frames: zero of the seven pieces
   of evidence, ever; on the reference `Waiting for other Toons` box — the
   emptiest legitimate battle frame there is, with no panel and no grid — a cog
   plate and a round timer.

**A regression IN that second layer, found live the same night and fixed.**
`saw_battle_ui` was latched on the **BattleMachine**, and FM-58's
unresolved-fight retry builds a NEW machine (`self._machine = None`) — so each
retry threw away what the earlier attempts had seen:

```
combat: round 1: gag THROW[1]
combat: round 2: gag SQUIRT[1]          <- a REAL fight, two gags thrown
combat: no phase progress, giving up
battle: unresolved ... (attempt 1/3) -- re-entering the fight loop
combat: no phase progress, giving up
battle: unresolved ... (attempt 2/3) -- re-entering the fight loop
combat: battle over after 0 round(s) (coordinates readable x8)
battle: no battle here (...) -- nothing banked      <- a real defeat, lost
```

Attempt 3 was built after the fight was already over, saw nothing, and the
guard refused a win that had been earned. The latch now lives on the HANDLER
and is folded up out of each machine before anything can discard it — the same
reason `unstick_recovery` counts its rounds per EPISODE rather than per entry.
The cost was bounded (the VERIFY book read overrides the tally, which is
exactly why the executor does not trust its own count), but it was a defect in
the fix rather than in what the fix was for, and the test for it asserts the
discrimination: with the handler latch the fight banks 1, with a machine-only
latch it banks 0 and reports "no battle here".

## FM-67: a door that NAMES its interior was believed 90 units out of the building — MITIGATED 2026-08-05

**This is how the toon got into FM-66's trap**, found by working backwards
through the per-run INIT lines: the last run that read
``area=Toontown Central / Playground`` was ``bot-20260805-081015-004``, the
next one read ``area=unknown``, so the zone changed inside that run. Its log:

```
ANOMALY STALLED -> RECOVER STUCK: soft stall: 0.7 units moved in 15s (floor 3)
unstick: round 1/6 at (53.5, 0.0) -- jump + forward, left for 0.35s
...
executor: through the door -- taking over indoors; could be toonhq at (-4.5, -16.7)
executor: the door leads to toonhq (read 1.0, 73.1; 1 read(s)) -- walking to the NPC
Plan refused: cannot plan on toonhq: Position is 51.9 units from the navigation graph
ANOMALY PLAN_FAILED -> RECOVER LOCALIZATION: position 51.9 units off toonhq
```

An unstick episode in the playground walked the toon somewhere it was not
routed to; a black-screen transition followed and was read as "through the
door"; and the door **names** its interior, so `toonhq` was adopted on a pose
**89.8 units** from its recorded doormat. Every plan after that was off-graph.

**Why the check was missing, and why it was nearly right.**
`indoor_visit.match_interior` returned a lone candidate unconditionally, with
the reasoning written out in its docstring: *a door that names its interior has
already answered the question, and no coordinate read should be able to talk
the bot out of it*. That is correct against the noise it was defending from --
a good Toon HQ visit reads **8.5** units from the recorded spawn, and a marginal
frame after a zone change plus a camera change is exactly the read that should
not win an argument with the graph. What it did not anticipate is the pose
disagreeing by two orders of magnitude, which is not an argument about which
room -- it is the toon not being in the building.

So the named answer still wins every argument a real read can start, and loses
only past `NAMED_DOOR_MAX_SPAWN_DISTANCE` (40 units), which sits between the
8.5 a good visit reads and the 89.8 the bad one did. A refusal there is FINAL:
the visit parks, and with `give_up_s` armed it escalates into the reset the
indoor pipeline already has.

**A test was passing for the wrong reason and this exposed it.**
`test_an_unidentifiable_interior_parks_for_the_user` fed one bogus pose and
then let `_tick`'s default (0, 0) -- 17 units from Toon HQ's doormat, a
perfectly good read -- through on every later tick. Under the old rule the
interior was adopted before the bogus pose was ever seen, so the assertion held
without testing anything. It now feeds the far pose throughout.

**Still open:** the unstick episode that started it. Growing alternating arcs in
a playground can walk the toon into a tunnel nothing routed it to, and the
Goofy Speedway tunnel is one of those (see FM-66). Worth a look at whether
`unstick_recovery` should respect the door/tunnel guard the follower uses.

## FM-66: the toon reached Goofy Speedway and NOTHING in the bot could get it out — PARTLY MITIGATED 2026-08-05

**The shape.** The toon ended up in **Goofy Speedway** (zone 8000). Every lap
from then on, for as long as the run was left alone:

```
init: area=unknown laff=27 / 27 gags=T3:1 S3:3 tasks=1
init: option 'Pick up a task from Toon HQ  |  UNAVAILABLE' | current playground is unknown or ungraphed
auto: standing down -- nothing on the task list can be run
```

**Why nothing recovered it.** This is a dead end no watchdog can reach:

* every option is unavailable, so `--auto` stands down and no mission is
  driven; nothing drives, so no detector fires;
* the AFK kick does not help -- logging back in returns the toon to the same
  zone, so the supervisor's reconnect just re-enters the trap;
* and the book cannot help either. The Speedway's map page draws **only
  "Go Home"** (`has_back_to_playground` False -- correctly: the toon IS in
  that zone's playground). The existing Go Home detour therefore fires, reaches
  the estate... and *Back to Playground* from the estate returns the toon to
  the playground it came FROM, which is Goofy Speedway. The detour is a loop.

**What landed.** Two things, and they stop the bleeding rather than fix it:

* `navigate_mission._ask_the_book_for_a_way_home` -- a survey that names no
  graphed playground now asks for a reset instead of silently standing down,
  bounded at `MAX_LOST_SURVEY_RESETS` (2) per process, after which it says
  ``the book still says <where> after 2 teleports home - a human is needed``
  rather than looping;
* `auto_pilot.require_full_survey` -- the lap after such a teleport must be a
  full SURVEY, not a REFRESH. A refresh never reads the "You are in:" box, so
  the first version teleported correctly and then reported `area=unknown`
  anyway;
* and `BookResetMachine.force_go_home` (armed from the reset context via
  `BookResetHandler.GO_HOME_MARKERS`), for the case where Back to Playground IS
  drawn but would land in the same unusable zone. Not what saved this one --
  the Speedway draws no such button -- but the same trap one zone over.

**What actually gets a toon out, measured live: the MAP TELEPORT.** The
Shticker book's map page is clickable -- clicking a playground on the map image
teleports there. From the Speedway, one click on Toon Hall at client
**(402, 252)** of an 800x600 frame (frac `(0.5025, 0.4200)`) put the toon in
Toontown Central immediately. That is the general escape from any zone,
including every neighbourhood the bot will never graph, and it is what this
recovery should use instead of Go Home.

**Still open**, and the reason this is only PARTLY mitigated:

1. the map teleport is not implemented -- it needs a click target measured per
   playground (only TTC's is known) and the same book-state care the reset
   machine already has;
2. **how the toon got to Goofy Speedway is unknown.** `ttc` has a tunnel to it
   and `task_missions.street_playgrounds` deliberately skips it (not graphed),
   so no route the planner builds should ever enter it -- but something walked
   the toon through. A wandering recovery (unstick's arcs, a localization
   wiggle, the door guard's forward veto) getting close enough to a tunnel
   mouth is the obvious suspect and worth a look before the map teleport is
   built: a bot that cannot enter the trap does not need the ladder.

## FM-65: a reset during the Toon HQ pickup killed the task with a Python error — MITIGATED 2026-08-05

**The shape.** Live, `--auto`, on a lap of the "go and get a task" visit:

```
executor: task NOT acked -- cannot re-plan after reset: 'NoneType' object has no attribute 'kind'
auto: task failed (cannot re-plan after reset: ...) -- re-reading the list
```

**"Pick up a task from Toon HQ" is a SYNTHETIC option and carries no task.**
`bot_init.hq_pickup_option` sets `task=None` deliberately -- there is no card
for "go and get a card" -- so the executor legitimately runs a real plan with
`self.task is None`. Everything downstream coped with that except
`_after_reset`, which re-plans by RE-RESOLVING the task: `task_resolver.resolve`
was handed None and reached for `task.kind`.

Two things were wrong, and the second is the one that matters. The task failed
when it did not have to -- the reset had left the toon in the very playground
the Toon HQ door is in, so the visit was one re-plan away from resuming. And it
failed *loudly and wrongly*: a Python `AttributeError` on the dashboard, a spent
`auto` lap, and a `_park_failed` for what is really "I have nothing to re-plan
from".

`offer_plan` now carries the `ResolvedDestination` START already built, and
`_plan_task` uses it whenever there is no task to resolve; with neither, it
raises the ordinary `UnsupportedTaskError` and parks with a sentence instead of
a traceback. The destination is only consulted for a task-less plan -- a real
task is still re-resolved fresh, because where it points can depend on where
the toon now is.

**Verification.** `tests/test_task_executor.py` covers both halves, and the
first one was checked against the unfixed code: it fails there with
`cannot re-plan after reset: None`, the same shape as the live line.

## FM-64: the finished task could not be handed in, because it was marked "Just for fun!" — MITIGATED 2026-08-05

**The shape.** `--auto`, live, after the bot had just finished a 4x Pencil
Pusher hunt on its own. The next card was its turn-in:

```
auto: starting Complete HQ Office  |  Toontown Central / Toon HQ
executor: indoors -- walking to the NPC in toonhq
NPC: no task chosen: none of the 1 card(s) are selectable (all just-for-fun)
executor: back outside -- the visit is over
auto: task 2 finished -- re-reading the list
init: option 'Complete HQ Office  |  Toontown Central / Toon HQ'      <- unchanged
...
auto: park -- started 'Complete HQ Office' 3 times and the task list never changed
```

**The frame** (`assets/reference_ui/indoor_ui/task_panel_return_just_for_fun.png`)
is the whole story: the HQ Officer asks *"Got a ToonTask to turn in?"*, and the
panel holds one pale-green COMPLETE card — *Return to: 4 Pencil Pushers /
HQ Officer, Toon HQ, Any Street, Any Neighborhood, Reward: 40 jellybeans* —
with a **Choose** button. And in its top-left corner, in the small blue
handwriting the reader is calibrated for, *Just for fun!*.

Everything read it correctly. `detect_task_panel` returns
`kind=RETURN`, one offer, `green_frac 0.729`, `just_for_fun True` on 44 blue
pixels. What was wrong was the RULE.

**"Just for fun!" is a reason not to ACCEPT a task, never a reason not to hand
one back.** The marker means the task cannot advance the toon's story, so the
bot must not take one on (it parses as an ordinary supported task, and nothing
downstream would catch it — that is why `is_just_for_fun` exists at all). On a
RETURN panel the work is already DONE and Choose collects the reward. The two
screens get opposite leniencies everywhere else in this stack —
`npc_interaction` takes a hand-in unparsed and unjudged precisely because
refusing one strands the bot in front of the NPC it crossed town for — and
`TaskPanelState.selectable` was the one place that applied the CHOICE rule to
both. `IndoorUiActions.choose_task` carried the same refusal a second time,
below it.

Both now ask the panel's kind: on `TASK_RETURN` every card is selectable and
`choose_task` clicks it. `TaskOffer.selectable` is untouched — it is per-card
and cannot see which screen it is on.

**Verification.** The live frame is committed as a golden;
`tests/test_indoor_ui.py` asserts it is a RETURN panel whose marked card IS
selectable, and — the half that matters just as much — that the marked cards on
`task_selection_screen.png` (a CHOICE panel) are still refused.

## FM-63: the reset landed in the playground, the page would not read, and the run planned against the street it had left — MITIGATED 2026-08-05

**The shape.** Live, `--auto`, a Pencil Pusher hunt on Silly Street. A
COORDS_LOST watchdog escalated into the book reset; the reset ran, clicked
*Back to Playground*, and the toon was teleported to Toontown Central. The
console then said

```
location: templates could not read the map page (the reset path never runs OCR)
reset: parking in IDLE, no graph swap (playground unknown (no location reading))
executor: reset 1/3 -- resuming Silly Street: defeat 4x Pencil Pusher from the playground
Leg 1/2: sillystreet -> waypoint beside dg
```

and from there the run never recovered:

```
DRIVING -> RECOVER LOCALIZATION  PLAN_FAILED  position 76.5 units off sillystreet (max 45.0)
DRIVING -> RECOVER LOCALIZATION  PLAN_FAILED  position 92.9 units off sillystreet
DRIVING -> RECOVER LOCALIZATION  PLAN_FAILED  position 94.0 units off sillystreet
... x16 in 1.5 s ...
```

**The frame settles it** (`recordings/20260805-034718-flight/rec_40475296.jpg`):
Toon HQ, the Pet Shop, the library, Fisherman Freddy — the toon is standing in
the Toontown Central playground while the runner plans in `sillystreet`'s
coordinate frame. This is FM-10 exactly, reached through a hole FM-10's fix left
open: the graph swap is driven by the book's "You are in:" reading, and nothing
happens when that reading fails.

**Three defects, and each one alone was enough.**

*1. The location reader had never read a STREET.* `read_location_by_template`
scales its candidates to the strip's HEIGHT (`RenderedLineReader.
whole_line_score`, ±16%), which assumes the strip spans the font's full
ascender-to-descender extent. `_location_line_strips` splits lines on rows
carrying more than 2% of the ROI width in ink — and a lone descender is under
that. Measured on the failing frame: "Playground" (descenders 'y' *and* 'g',
0.032–0.048 per row) keeps its whole 16-row band; "Silly Street" (one 'y',
0.008–0.016) is cut at the baseline and comes back 12 rows. Every template is
then rendered a third too small, and the answer scored **0.311 and eighth**,
behind "Elm Street" at 0.649, against a 0.60 accept — refused. Swept over every
distinct location box in `recordings/` (12 of them, hand-read):

| box | height-scaled | width-scaled |
|---|---|---|
| Playground (x7) | 0.928 | 0.928 |
| Silly Street | 0.311 | **0.908** |
| Loopy Lane | 0.377 | **0.881** |
| "your estate" (x4, must refuse) | 0.344–0.453 | 0.451–0.453 |

The fix is `book_reset._scaled_line_score`: the strip is cropped to its ink
COLUMNS, so its WIDTH is trustworthy where its height is not — render once at a
reference height, solve for the height that makes the template as wide as the
strip, and try a few scales either side. Nothing else changes: the coverage
penalty and the padded `TM_CCOEFF_NORMED` match are `whole_line_score`'s. The
estate boxes still refuse, which is the direction that matters — a widened
search is exactly how a matcher starts finding words that are not there.

*2. A completed reset with no reading kept the street graph.* That is not a
degraded answer, it is a guaranteed wrong one: the reset reports DONE only after
*Back to Playground* was clicked, so the toon IS in a playground, and the
playground-frame position reads 76–180 units off the street graph on every tick
forever. `MissionRunner._reset_landing_fallback` now names the playground the
current graph hangs off (`task_missions._playground_of`, injected as
`playground_of` so the pure-state tests are unaffected) whenever the handler
could not. The book's own reading still wins whenever it exists.

*3. A permanent anomaly plus a DEFERRING recovery is a frame-rate spin.* FM-58
made the book reset hand the tick back when the corner will not serve the book.
An off-graph position is true on *every* tick, so DRIVING handed it straight
back: RECOVER_LOCALIZATION → (budget spent) ESCALATE → RESET → DEFER → DRIVING,
16 complete laps in 1.5 s, each spending an escalation that `LocalizationRecovery`
only refills after 60 s of normal driving. `DEFER_RETRY_S` (1.0 s) throttles the
re-entry: the runner holds in the driving state instead. Nothing is lost by
waiting — the anomaly is still latched, detectors still run, battle entry is
checked above the dispatch — and the states that hide the book icon (a battle
forming, a door fade, the reward screen) are precisely the ones that clear on
their own given the second the loop was otherwise burning.

**Verification.** `assets/reference_ui/return_to_pg/map_page_on_silly_street.png`
and `map_page_at_the_estate.png` are the two frames, committed as goldens;
`tests/test_book_reset.py` asserts the street reads and the estate still
refuses, and `tests/test_mission_integration.py` covers the landing fallback
(and that it never overrides a real reading) and the defer throttle.

## FM-58: the reset waits for a book the battle is hiding, and nothing fights the battle — MITIGATED 2026-08-05

**The shape.** Every recovery the bot has escalates into the book reset, and the
book reset cannot start unless the Shticker book icon is confirmed in its corner
(FM-43: clicking an unconfirmed corner opens Settings). So the machine held —
`corner_serves_book` false → `BUSY`, indefinitely, by design, on the argument
that "the game hides the icon exactly while something another detector owns is
happening, and that other channel will resolve it".

**That argument is wrong about which channels are still running.** Inside
`RESET`:

- `_poll_detectors` is called in exactly one branch, `elif self.state ==
  self.DRIVING` — so STALLED, COORDS_LOST and **LOW_LAFF are all disarmed**;
- `BATTLE_ENTRY_STATES = (ACQUIRING, DRIVING, TRANSITION)` excludes `RESET`, so
  a fight **cannot be entered**;
- `BookResetHandler.step` holds again, separately and also indefinitely, while
  `snapshot.battle` is up.

The sequence that follows is a slow death. A stall fires during a forming battle
(the pre-battle panel is readable-but-FROZEN, so the battle detector does not
fire and the stall watchdog wins the race — FM-43's live case). RESET is entered,
the icon is gone, the machine holds. The gag panel comes up, `snapshot.battle`
goes true, the handler's battle hold takes over. The combat stack never runs
because the runner cannot enter BATTLE from RESET. The toon stands with its keys
released, picks no gag, and the cogs work through its laff — which LOW_LAFF
cannot see either. It is the FM-15 ending reached by a new road: the bot was not
waiting for the book, it was waiting for the book with its eyes closed and its
hands down.

**The same shape through the battle handler.** `run_battle` escalates an
unresolved fight (RUN not clickable, round loop timed out) into RESET while the
battle UI is still on screen — i.e. it hands the book chain a job the book
cannot do for exactly as long as the trigger persists, and by then
`BattleHandler` is `_done` so nothing is fighting either.

**Mitigation — `HandlerResult.DEFER`** (contract layer; INTEGRATION.md has the
full note). *"I cannot start and I have changed nothing — give the tick back."*
The runner restores the state the anomaly fired from and the detector is free to
ask again. Returning to `DRIVING` is not a fallback: it is the only state that
can observe, and because `_battle_ticks` is counted above the state dispatch and
is not cleared by `_trigger_anomaly`, a battle already confirmed during the churn
is entered on the very next tick with no ticks lost to re-confirmation.

What makes handing back safe rather than reckless: the set of states that hide
the book icon is very nearly the set where the game has taken the toon and
ignores movement input (forming battle, reward screen, tunnel/door transition).
The one case where the toon really can move is `detect_book_icon`'s own
miss-safe false negatives (threshold 0.90; worst real icon 0.926 vs worst fake
0.882 — it *will* miss on occlusion), and there driving on is exactly right.
Every such miss used to become a dead run; it is now a no-op.

Three rules bound it, and the reasons are in INTEGRATION.md: DEFER is legal only
while `BookResetMachine.untouched`; the runner **restores** the origin's clocks
instead of re-entering (or a wedged toon re-earns its stall window every lap and
the deferral eats the watchdog it came from); and a defer emits no
`handler_outcome` and no `reset`, so no recovery budget is spent on a recovery
that never ran. `BattleHandler` takes the matching fix: an unresolved fight with
the battle UI still up re-enters the fight loop, bounded by `max_attempts` (3),
instead of escalating into a reset that can only wait for it.

**Known and accepted.** A blind window that ends with the toon RELOCATED (a
fight's RUN dropped it in the playground, a transition completed) is not
detected on the way back: `DRIVING`'s whole vocabulary is battle / coordinate
lock / plan failure, and only the book can answer "which area am I in". It
converges the slow way — plan failure → RECOVER_LOCALIZATION → wiggle ×2 →
escalate → RESET, which by then succeeds because the book is back — at the cost
of an FM-31 Go Home detour, since `anomaly:*` is not in `IN_PLACE_CONTEXTS`. It
recovers, so it was deliberately left alone.

**Verified:** offline. `test_mission_integration.DeferredRecoveryTests` (the
origin restore, the clocks NOT restamped, no outcome/reset event, a battle
confirmed during the churn entered on the next tick, and the no-origin hold),
`test_book_reset` (machine and handler defer on an unserved corner; a machine
that HAS clicked holds instead), `test_battle_handler`. Full suite 2435 tests,
green but for the four documented inherited failures. **Wants a live read** —
what no offline test can settle is the real rate of icon false negatives and
whether the churn stays as quiet on a live street as it does in the fixtures.

## FM-62: the user reaches for the game with the mouse and the run dies — MITIGATED 2026-08-05

**Seen:** 2026-08-05, run 4 of the fishing session, mid-lap:

```
fishing: clicked catch card at (482, 265)
CRASHED: pyautogui.FailSafeException: PyAutoGUI fail-safe triggered from
         mouse moving to a corner of the screen.
```

pyautogui checks `FAILSAFE_POINTS` at the start of **every** call — including
keyboard ones — and raises if the cursor is sitting on one. Measured on this
machine those points are all four screen corners:
`[(0,0), (0,1599), (2559,0), (2559,1599)]`.

**And the Toontown window sits flush against the screen's top-left**, measured
`0,0 .. 548,437`. So the game's OWN top-left corner *is* the fail-safe point
`(0, 0)`, and a user reaching for the game window with the mouse kills the
bot. That is not a hypothetical: three earlier runs the same night were fine,
and this one died while the user was at the machine.

It was not the bot's own pointer. The log shows the catch-card click and the
pointer park that follows it both completing and printing — the park goes to
frame `(16, 588)`, screen `(27, 633)`, nowhere near a corner. What died is the
**next tick's `pg.press("f1")`**, which runs 30 times a second on the loop
thread with nothing above it to catch anything. Every mouse path in the bot is
already wrapped by its session layer and returns a sentence; the F1 refresh
was the one unguarded synthetic-input call in the run, and it is also by far
the most frequent.

**Fixed** with `street_runtime.press_key`: a refused press returns False and
the tick carries on, degrading to *exactly* the path the not-foreground case
already takes — the panel goes stale rather than absent, which is designed and
tested behaviour rather than a new one. `tap_key` uses it too and now returns
how many presses actually went out, because the indoor camera cycle is 5 taps
then 3 and a half-sent cycle leaves the camera somewhere the exit cannot
correct. The three deferred `pyautogui.click` sites (`book_reset`,
`combat_actions`, `indoor_ui_actions`) take the same guard inline, no import,
treating a refusal as a click that did not land — which each of their callers
already retries.

**Nothing is disabled globally, deliberately.** `pyautogui.FAILSAFE` stays on.
The corner is redundant here as a stop — this bot has Escape wired as a global
emergency stop, checked every tick, and closing the dashboard window ends a
run cleanly (which is how run 3 ended) — but it is not this agent's call to
switch off a safety on software that drives someone else's mouse. What it must
not be is a crash. It says so once per run, on the console, naming Escape.

**Worth telling the user:** moving the game window off the screen corner
removes the hazard at the source.

## FM-61: the cast map was wrong on both axes in opposite directions — and the one knob for it is a scalar — MITIGATED 2026-08-05

**Seen:** every fishing session so far. 36% of casts landed a fish over 75
casts, and sweeping `--fishing-drag-gain` across sessions never converged.
The suspicion on the list was "the gain wants another nudge".

**It was not the gain, and no value of it would have been.** `fishing_aim`'s
calibration had to infer the drag from the gold power arrow, because a
Windows screen grab does not composite the cursor — three capture pairs, and
a scalar `DRAG_GAIN` standing in for the unmeasurable distance from the
arrow's centroid out to the pointer. A LIVE run has no such problem: the bot
*commands* the release point, and `fishing_aim.find_lure` sees where the lure
came down. So `(release → landing)` is directly measurable, and 40 of them
were taken off `recordings/20260805-003040-flight` (a cast contributes once
two consecutive recorded frames agree to within 6 px, i.e. once the lure has
stopped arcing; `find_lure` reads recorded JPEGs fine — 267 of 368 dock
frames).

| model | m | RMS | median |
| --- | --- | --- | --- |
| shipped (`DRAG_TO_LANDING` / 1.9) | (-4.3064, -2.5272) | 52.8 px | 36.8 px |
| best single scalar gain (1.84) | (-4.4468, -2.6100) | 52.2 px | — |
| **live diagonal refit** | **(-3.4525, -2.8373)** | **10.2 px** | **7.3 px** |

The x factor was 20% too long and the y factor 12% too short — `gain_x` 2.37
against `gain_y` 1.69. That is the one shape a single multiplier cannot
produce, which is exactly why turning it never worked: it moves both axes
together. A fish shadow is 37-53 px wide, so the shipped map missed by about
one whole fish and the refit misses by a fifth of one.

Two richer models were fitted and both REJECTED on the same grounds the
original three-pair fit rejected a full 2x2: adding an offset took RMS
33.1 → 32.0 on the unfiltered set and a full 2x2 took it to 32.3, neither
worth two parameters.

**Fixed** by measuring rather than tuning. `POINTER_TO_LANDING` is the live
fit and is what `landing_for_drag` / `plan_cast` use; `DRAG_TO_LANDING` and
`landing_for_arrow_centroid` are untouched, because they are the arrow fit
and still mean it. `DRAG_GAIN` survives as a **trim** with a default of
**1.0**, so `--fishing-drag-gain` still says "throw further" and now starts
from a measurement. The 40 casts are kept in
`reference_ui/fishing/live_casts_20260805.json` and `fishing_aim._fit_live`
re-derives the constant from them, with a test that fails if the two drift
apart. A second test pins the comparison above, so the refit cannot be
quietly undone.

One side effect worth knowing: the y map is steeper, so the same gesture
reaches further and **nothing castable clamps any more** — the deepest
800x600 drag now lands at y 20 against the old map's y 66, past the far bank
at y 60.

**Confirmed live on the next runs, against data it was not fitted on:** median
prediction error **8.1 px** over 38 casts, and flat across the throw range —
7.1 / 7.5 / 10.8 px near to far, correlation with distance **−0.07** — so the
map is not out at the edges either. Over 214 casts across six laps with exact
per-cast attribution the catch rate is **36% → 47%** overall and **53%** on
the casts that had a fish to aim at (35% on blind lobs into open water; 36% of
casts have no fish on the reading at all). Coordinate health improved with it,
because a fishing lap no longer ends in the reset chain: DRIVING real-lock
53.5% → 65.3%, RESET ticks 1141 → 0.

Two live measurements are now recorded automatically so this never has to be
reconstructed from a console log again: `fishing_actions` emits a
`fishing_cast` event per cast (drag, predicted landing, the fish aimed at,
every fish on the reading) and a `fishing_catch` event per dismissed card.
The second is what makes per-cast attribution exact — dismissing a card also
reels the line in, so a catch belongs to the most recent cast before it —
and it exists because the loose alternative (did the executor's bucket line
change between two casts) produced a slice where blind lobs out-caught aimed
ones, contradicting the same run's totals.

**Do NOT chase far casts as a calibration bug.** The first 38 aimed casts of
that session read 67% / 58% / 43% near-to-far, which is exactly the shape a
residual non-linearity in the length would make, and is the same shape the
2026-08-04 session reported. At 70 casts it is **57% / 48% / 50%** — flat
within noise — and the prediction error above, which does not depend on
catching anything, was flat all along. The small-sample version is convincing
and wrong, and it has now looked convincing twice.

**Still open, but smaller than it looks:** the residual does have some shape —
signed radial error correlates with drag length at -0.55 on the fitting set,
short casts landing long — which is what a linear *screen-space* map does when
the thing it models is a 3D landing on a water plane in perspective. At 10 px
(a fifth of a fish) it costs nothing measurable; the fix if it ever matters is
to rectify the pond rather than to add terms.

## FM-60: the bot walks to the fisherman with an empty bucket and hangs there — MITIGATED 2026-08-05

**Seen:** 2026-08-05, `recordings/20260805-003040-flight`, twice in one run —
`selling stuck (the fisherman's panel never appeared in 20s - is the toon up
against him?)` at 28890656 and again at 29310109. The second one reset into
`book reset failed: could not reach map page` and parked the run.

`rec_28875578.jpg` shows what the fisherman actually does about an empty
bucket: he says **"Come back here to sell fish to the Pet Shop for
jellybeans"** in an ordinary speech balloon and opens no panel at all. So
`SellStop` waits out its whole `appear_timeout_s`, escalates, and spends a
book reset on a sale that was never going to happen.

Why the toon was there with nothing to sell is the interesting half, and the
code had already diagnosed it correctly one line before doing the wrong thing.
FM-57's branch fires when the dock serves no UI *and* the toon has been moved
off the spot it arrived on, and its own comment says it: *"Stepping off and
walking back on cannot free a spot somebody else is occupying, so the lap sold
an empty bucket and went round."* It then called `_begin_selling` anyway — the
other branch's cure. The run's log has the whole thing in three lines:

```
executor: fishing -- stuck on the dock - the fishing UI never appeared in 15s
executor: the dock will not fish and the toon is 3.9 units from where the leg
          left it -- it was pushed off the spot (another toon on the pod?),
          which stepping off and back on cannot fix
executor: off the dock (the dock would not serve a UI) -- walking to the fisherman
```

**Fixed in two places, because there are two faults.**

*The remedy now follows the diagnosis.* A displaced toon goes round the reset
chain instead of to the fisherman: a pod somebody else is standing on is freed
by TIME, and the reset is the only thing here that spends any — it teleports
to the playground and re-drives the whole approach, by which point the other
player has usually wandered off.

*And nothing waits at the fisherman with an empty bucket.* The walk is still
made — it is also FM-54's step-off-and-back-on, the only way to re-ask a dock
the toon is already standing on for a UI — but no `SellStop` is built, so
arriving goes straight back to the dock. What is skipped is the WAIT, not the
walk.

"Empty" is judged the way this stack judges every reader, and the asymmetry is
deliberate: only POSITIVE evidence counts as fish — a catch card the executor
watched land, or a bucket counter actually read above zero — so an unread
counter never says "empty" (FM-40's rule, one module over). And it is a
**high-water mark** taken every tick, not the session's last reading: the
readings that end a bucket are taken while the UI is going away and routinely
come back `0/20`, which is precisely the reading that would strand a full
bucket. A needless walk to the fisherman costs a walk; a skipped sale costs
the bucket.

## FM-59: a coordinate panel loses a row and every row below it changes meaning — MITIGATED 2026-08-05

*Was OPEN with two faults; a third and worse one turned up on the next run
and is (3) below. All three are the same underlying fact: **the four numeric
rows are keyed top-down by POSITION**, so a row that is missing does not
abstain, it renames every row under it.*

### (3) A row the reader cannot key at all is DROPPED, and the rows below slide up

**Seen:** 2026-08-05, `recordings/20260805-003040-flight/rec_28875578.jpg`.
Another toon's speech balloon overlapped the coordinate bubble from the left
and its black outline merged with the `2` of the `2.503` row. That row came
back with a decimal anchor and no usable digit slots, and
`_numeric_row_slots`'s caller dropped it with a bare `continue`:

```
frame shows   (-70.507   2.503   1.975)   H: 171.146
old reader    lines=('-70.507', '1.975', '171.146')   parsed=x,y,z
```

So `z` was read as **y**, `H` was read as **z**, and the heading — the row the
mission's lock actually needs — vanished. A plausible-looking pose with no
heading in it, which is the shape of `no coordinate lock`. Sliced by state
over that run, ACQUIRING had a **0.0% real-lock rate over 278 ticks** and its
single commonest reading was exactly this.

It is FM-42's fault through a door FM-42 does not cover. That guard keeps a
row whose SIGN or GLYPHS are refused in its x/y/z/h slot precisely so the rows
below cannot shift; it simply was never applied to a row that fails EARLIER,
on its digit slots.

**Fixed** by identifying a row by its **decimal anchor** rather than by its
baseline, and by holding the slot: a baseline with an anchor and no usable
digits now registers as an empty row, exactly as a refused one does. The
anchor is what makes that safe — `int.ddd` three deep is the shape of a
coordinate row and of nothing else in the bubble, so an anchor is evidence a
row is THERE even when its value is unreadable. The dedupe is the other half:
a row split by an overlap yields two baselines (41 and 53 on that frame)
resolving to the same anchor, and registering both would shift the rows below
DOWN a key — the same fault mirrored.

```
new reader    lines=('-70.507', '', '1.975', '171.146')   parsed=x,z,h
```

**Measured, old against new, on identical recorded frames** (the recordings'
own `coords` telemetry is *not* a usable baseline — it was written from the
lossless live frame, and the recorded JPEG reads a digit differently often
enough to drown the signal). Each disagreement was judged against an
independent witness: the nearest frame within 1.5 s that both readers agree
on with all four rows parsed, with the tolerance set by the measured walk
speed and turn rate.

| | |
| --- | --- |
| frames compared | 4 129 |
| identical | 3 819 |
| NEW-BETTER | 18 |
| **NEW-WORSE** | **0** |
| tie (placeholder rows only, no values) | 67 |
| no witness | 225 |

### (1) A panel clipped by the FRAME EDGE row-shifts

**Seen:** 2026-08-05, `recordings/20260804-231841-flight`, in the per-tick
`coords` telemetry added the same day.

*First written up with a fabricated cause ("the ROI was adopted from the
Shticker book"). It was not, and `parsed=xyz` should have killed that on
sight: a book page has no x/y/z rows. Corrected here from the frame.*

On `rec_24220312.jpg` the toon is mid-jump and the bubble has ridden up until
the frame edge cuts its first numeric row off. The tracker follows it there —
correctly, the bubble really is at the top — and reads:

```
24220312  lines=['93.104','0.525','28.292','']        parsed=x,y,z
24220343  lines=['93.104','0.525','28.292','01.116']  parsed=h,x,y,z
24220375  lines=['-99.266','93.104']                  parsed=x,y
```

On the frame, `93.104` is the **y** row, `0.525)` is **z**, and `28.292` is
the row drawn as **`H:`**. So x←y, y←z, z←H: every row read one key too high,
and the assignment changes tick to tick. Unlike (3) there is nothing to
abstain on — the row is not in the image at all.

It did no damage that time: `position` never moved across the whole window,
so the reckoner's teleport refusal rejected every one of them. That is the
net catching it, not the reader being right.

**Fixed** in `find_panel_candidates`: a blob whose paper runs off the TOP of
the frame is not offered as a candidate, because it is unkeyable. The other
three edges are deliberately left alone and the asymmetry is the point — the
search band's own bottom is at 0.85 of the frame, so a blob reaching it is
truncated by the BAND and only loses trailing rows (`h`), which is the
ordinary three-row read; and a left/right clip loses digits *inside* a row,
which is what FM-42's border-ink abstention already refuses.

Swept over 5 288 recorded frames the rule costs **37 adoptable clipped
boxes** (0.7%) — frames that now read nothing instead of a shifted pose —
and it fires on `rec_24220312.jpg` itself, with the same box and the same
parse the report names.

### (2) The lock outlives what it was locked to

```
24220312  RESET      roi=(409,   0, 602, 129)  parsed=xyz
24229937  ACQUIRING  roi=(409,   0, 602, 129)  parsed=-     <- inherited, blind
24239906  ACQUIRING  roi=(411,  78, 537, 175)  parsed=yzh   <- relocates, works
```

The reset teleports the toon, the bubble returns to its ordinary place, and
the ROI locked to the old one parses **nothing** for ten seconds — which is
exactly the `no coordinate lock within 15s on leg 1/1` that failed run 4 of
2026-08-04 and sent it round the reset chain. The same shape appears with the
dock's tall ROI `(409, 82, 617, 263)` carrying on into DRIVING and IDLE after
the toon has left the boards. Nothing invalidated an ROI when the world it
was measured in went away.

**Fixed:** `CoordinateReader.reset_roi()` hands the box back to the
calibrated one, and `Perception.reset()` calls it — which is already the
seam every world change runs through (`directive.reset_coordinates`, set by a
zone transition, a mission load and a completed recovery alike). Going back
to the calibrated ROI rather than searching is deliberate: it is where the
bubble renders in the ordinary case, so the common path costs nothing, and if
the new world puts it elsewhere the ordinary miss-then-search runs exactly as
before. Confirmed live on the next run — the dock ROI `[406,184,576,350]` is
handed back and the following lap relocates *from* the calibrated box, which
it could only do having returned to it.

Note what none of the three faults is: the value refusals are **zero** on
these ticks. Nothing is being misread glyph-by-glyph — the box is in the
wrong place, or the panel is short a row. That distinction is only visible
because `lines`, `rows_found` and `parsed` are recorded separately.

**What is still open.** Raising `ADOPT_MIN_ROWS` from 3 to 4 is NOT a fix
worth trying: it would reject the legitimate dock relocation, where `h` is
the row that fails, which is the very thing a correct ROI is needed to fix.
And (3) restores the row's KEY, not its value — on the frame above the bot
gets `x`, `z` and `h` and still no `y`, so a lock that needs all of `x,y,h`
still waits. What it no longer does is drive on a pose whose meaning has
silently changed.

Measured cost of the stale lock, sliced by state over that run — ACQUIRING is
the column that matters, because it is the bot trying to get a lock in order
to start driving, and the dock's 19 434 parked ticks (where nothing reads the
pose at all) drown it out of any run-wide average:

| state | ticks | x | y | z | h |
| --- | --- | --- | --- | --- | --- |
| DONE (parked on the dock) | 19 434 | 97.5% | 98.5% | 97.2% | 10.4% |
| DRIVING | 1 363 | 82.5% | 88.9% | 83.6% | 65.4% |
| **ACQUIRING** | **487** | **65.1%** | **72.9%** | **43.7%** | **4.9%** |

## FM-57: the pond has several pods and the graph knows one — a player standing on it stops the whole task — PARTLY MITIGATED 2026-08-04

*This is the answer to the standing question "occupied dock: does it fail
honestly as never-arrived, and does the stall/unstick chain converge?"
**No, and no.***

**Seen:** 2026-08-04, `recordings/20260804-215059-flight`. The bot drove to the
dock, waited out its 15s and gave up with

```
executor: fishing -- stuck on the dock - the fishing UI never appeared in 15s
  - the toon may be standing on the dock already, which is what suppresses it
```

which is the opposite of what had happened. `rec_18832406.jpg` shows the toon
standing on the GRASS beside the pond with **two other players on the pods** —
one of them on ours. The telemetry is exact (node 16 is at `-77.52, 46.98`;
run 1 fished from precisely `-77.520, 46.980`):

```
18825718   x=-77.062 y=46.459   dist=0.694   <- arrived ON the spot
18825734   x=-75.149 y=45.324   dist=2.892   <- 2.2 units in ONE 16 ms tick
18825750+  x=-75.149 y=45.324   dist=2.892   <- frozen there for 15 s
```

2.2 units in 16 ms is ~137 units/s against a measured walk speed of 20.5, and
the controls are OFF for the whole FISHING phase. The toon did not move: it was
**ejected by another player's collision** the instant it reached the spot.

**Why every downstream symptom then looks like something else.** The leg
legitimately reported *arrived* (it really did touch 0.694, inside
`STAND_ARRIVAL_RADIUS` 1.25) — so this is NOT the honest never-arrived failure
one might expect. The UI never came, FM-54's remedy fired on a diagnosis that
did not apply, the lap walked off to sell an **empty bucket**, that leg failed
`no route to the fisherman`, and the run spent all three resets and parked on
`no progress for 20s on leg 1/1 (ttc -> the fishing dock)` — later laps could
not even reach the pod, because walking into another toon's collision is not
progress. Four different messages, one cause, and none of them names it.

**The real shape of it.** TTC's pond has SEVERAL fishing pods —
`rec_18832406.jpg` shows at least three — and `graphs.json` has exactly one,
`fishing-pod-1` (node 16). A single graphed pod makes the task depend on one
public square metre being free. Later in the same session the toon was seen
standing on a different pod at `-90.230, 42.520`, **13.5 units** from node 16:
the alternatives are real, reachable and ungraphed.

**Mitigated, not fixed.** What landed is the DIAGNOSIS, because acting on the
wrong cause is what turned one blocked pod into a parked run: the executor now
records where the dock leg left the toon (`_dock_arrival_pos`) and, since the
controls are off for the entire phase, reads any movement since as something
the game did — at or over `DOCK_DISPLACED_UNITS` (1.5, above the 1.25 arrival
radius and under the measured 2.9) it says so instead of blaming the toon for
standing on a dock it was shoved off. No graph is needed for that, only the two
positions, which is why the test is in the executor and not the session. An
unreadable position makes NO claim either way.

**Still open, and it is the actual fix.** Graph the other pods and let the trip
pick a free one (or wait for one). Waiting is the convergent answer that costs
nothing — the toon is parked anyway and players move on within minutes —
whereas the reset chain spends the run's whole budget on a condition no reset
can change, which is FM-34's lesson at a different UI. Neither is landed here:
choosing between them wants the pods' coordinates, which is a graphing session.

Regression: `test_fishing_pipeline` — a displaced toon is reported as pushed,
a toon that never moved still reads as FM-54, and an unreadable position
claims nothing.

## FM-56: the Cast disc has a PALE third state — the bot walks off a dock it is still sitting on — MITIGATED 2026-08-04

**Seen:** 2026-08-04, `recordings/20260804-210127-flight`, **twice in one
run** — bucket 2/20 (exit `t_ms 15977125`) and bucket ~10/20 (exit
`t_ms 16312140`). Both times the console said

```
executor: fishing -- off the dock - the fishing UI closed
executor: off the dock (the fishing UI closed) -- walking to the fisherman
```

and both times the UI was plainly still up. `rec_15977218.jpg` is the tick
the bot declared it closed: Cast button, jar 36, bucket 2/20, exit X, round
timer 39, coordinates readable. Each exit then cascaded — the toon cannot
walk while the fishing UI pins it to the boards, an in-flight cast landed a
catch card nobody was left to dismiss, the card covered the F1 panel's
numeric rows, and the leg went blind: STALLED → 6 unstick rounds →
RECOVER DOOR → PLAN_FAILED → `gave up after 3 resets back to the playground`.
The task failed having caught 10 fish.

**Cause.** `ui_present` is `detect_cast_button` alone, and the module
documented the disc as having two states: saturated red, or GREEN while the
mouse is held. It has a **third**. While the cast animation plays — rod swung
back, lure in the air — the client draws the disc **desaturated**: same
place, same size, same red hue, but its red-hue pixels measure sat **82-114
(median 96)** against **176-255 (median 255)** on a settled one. The floor
was `CAST_MIN_SAT = 140`, so the pale disc read as no disc at all.

Normally that costs nothing — the fade is a single frame, and
`DEFAULT_UI_ABSENT_GRACE_S` is 2.5s precisely so one odd frame cannot end a
bucket. Measured over the six recorded dock sessions the pale state occurs
**10 times**, nine of them lasting one frame. The tenth **latched**: five
consecutive frames, **4.11s**, all at sat 96-97. That is the one that fired,
and there is nothing rare about the input — it is what an ordinary cast
looks like.

Note what this is NOT, both checked before the fix: no catch card follows any
fade (the "modal backdrop dim" theory is dead — the timelines show cards
appearing unrelated to fades), and the fades are not the documented green
state (hue 1 vs hue 49).

**Fix, in two parts, because the first alone does not work.** `CAST_MIN_SAT`
140 → **80**, under the measured 82. But saturation alone cannot separate the
pale disc from the cream dialogues' own red close buttons: swept over the
reference captures, the "bucket is full" notice offers one at (399, 383) from
threshold **115** down and the sell panel one at (489, 473) from **110** down,
both above the **90** the pale disc needs — there is no window, and shipping
the threshold alone broke three golden tests. **Position is the
discriminator**: on all seven captures that draw the disc it lies inside NO
panel (the catch card hangs at y 26-274, the disc sits at 440), and both
false positives lie inside the dialogue that drew them. So
`detect_cast_button` now takes `_panels`' output — passed through by
`read_fishing`, which has already paid for it — and vetoes a candidate inside
any panel of at least `CAST_PANEL_MIN_AREA_FRAC` (0.02 of frame). The size
floor matters: the panel mask finds dozens of 1-2 px specks on a plain dock
frame and one landing on the disc would silently cost the reading, while the
three dialogues that can cover a dock measure 48 100, 61 800 and 261 600 px.

**Priced, not assumed, and it came out cheaper than the old rule.** Over the
**71 105** frames recorded before fishing existed (2026-07-31..08-02:
streets, battles, interiors, the book, playgrounds — the toon was never on a
dock, so every hit is a false positive):

| detector | false positives | rate |
| --- | --- | --- |
| sat 140, no veto (the old rule) | 3 555 | 5.00% |
| sat 80, no veto | 4 537 | 6.38% |
| **sat 80 + dialogue veto (shipped)** | **3 543** | **4.98%** |

The loosened floor alone costs ~1 000 frames — all tunnel transitions, whose
red street-name text falls in the search band — and the veto takes back
slightly more than that, so the shipped detector is strictly better than the
one it replaces on the negatives while being the only one that sees a pale
disc. (The threshold curve is flat from 110 down to 60, which is why 80 was
free to choose for margin under the measured 82.) Re-measured over the six
recorded dock sessions the pale absence runs go **10 → 0** while the green
mid-drag runs are untouched.

**One measurement trap worth recording**, because it nearly produced a fix
built on nothing: `exit_point` looked like an ideal independent witness — it
returned (751, 567) on every faded frame. It fires on **71 105 of 71 105**
non-fishing frames, because it is `_point(frame, EXIT_POINT_FRAC)`, a
constant: "where to click", not "is it there". Sweeping it over the negatives
is the only reason that did not ship. Related: the recorded JPEGs are lossier
than what the bot sees — `read_bucket` returns None on a recording frame and
(3, 20) on a lossless capture of the same UI — so offline measurement
understates the counter readers.

Regression: `test_fishing_vision` — two live pale captures from different
sessions (`reference_ui/fishing/cast_pale.png`, `cast_pale2.png`) detect at
the measured centre and read `ui_present`; a guard asserting those fixtures
really are pale (median red sat under the old 140, at or over the new floor),
so a later tidy-up cannot raise the floor back over the band and still pass;
both dialogue buttons stay refused; and the catch-card capture proves the
veto ignores specks rather than the disc.

**Still open.** `ui_present` remains ONE widget's colour, and the 2.5s grace
is what stands between a rendering state nobody has enumerated and the end of
a bucket. The independent witnesses that would make it a vote — the bucket
plaque and the jellybean jar, which are read every tick anyway — abstain on
recorded frames, so wiring them in cannot be verified offline against the
recordings; it wants a live session logging both.

## FM-55: the bot does not know it is at home — a failed Go Home detour drives a phantom route into the jellybean bank — MITIGATED 2026-08-04

*Root cause named by the user, 2026-08-04: **the bot should never be unaware
that it's at home.** It explains a cluster of anomalies that had been read all
evening as unrelated noise.*

**Seen:** 2026-08-04, `recordings/20260804-202331-flight`, and in weaker form
in every run before it. The symptom set was
`PLAN_FAILED: position 105.1 units off ttc (max 45.0)`,
`WRONG_INTERIOR: black-screen transition while driving a non-tunnel leg`,
door recovery finding no door out, a 65 s coordinate blackout, and
`book reset failed: clicked Back to Playground; blackout not confirmed`.
Each looks like its own bug. `rec_13660109.jpg` shows what they all are: the
toon is **inside its estate house, at the jellybean bank**, with the bank's
deposit dialog open over the screen (jar 50 → bank 1155, Cancel / OK).

**Cause.** A reset that fires with the toon already in a playground has no
*Back to Playground* button to click, so it detours through **Go Home** to the
estate, where the button exists again (FM-31). That teleport is the detour
working. But **every failure path after the Go Home click leaves the toon at
the estate and reports a plain failure** — `estate never finished loading`,
`could not reach map page after Go Home`, `clicked Back to Playground;
blackout not confirmed` — and nothing tells the runner where the toon now is.
`CurrentArea` still names the playground it started in.

From there it is deterministic. RESET → FAILED → park → `--auto` starts the
task again → the planner routes against a playground graph the toon is not
standing in → the follower drives a phantom route through a house it has no
graph for → the toon walks into the jellybean bank → **the bank's dialog
covers the F1 panel** → COORDS_LOST → reset → and the loop closes, because
that reset is again fired from "a playground" and again detours through Go
Home. The tick machine already tracked `_went_home`; it simply never published
it.

**Fix, in two parts.** `BookResetResult.at_estate` — set at the single
`BookResetMachine._finish` seam (five ways out of the estate stages, and any
one of them forgetting would be the whole bug back) whenever the toon went
home and the teleport out was not confirmed; a confirmed teleport clears it,
because the toon left. And the handler ACTS on it rather than escalating: the
estate is the one place the ordinary reset is guaranteed to work — Back to
Playground is drawn there, which is the entire reason the detour exists — so
it re-runs the reset **from the estate**, bounded by `MAX_ESTATE_RETRIES` (2),
and only then escalates with a message that says the toon is at home and in no
graphed area. Escalating immediately is what handed a lost toon back to the
mission layer, and the mission layer is exactly the thing that cannot cope.

Regression: `test_book_reset` — the retry, its bound and its wording, an
ordinary failure still escalating at once (`at_estate` is the discriminator),
and a confirmed teleport out **not** setting the flag.

**Still open, and the live run says so directly.** `at_estate` is *bookkeeping
about a teleport the bot performed*, not *detection of where the toon is*. The
run taken straight after this fix (`20260804-203438-flight`) started with the
toon already at the estate, so no Go Home was ever clicked, `_went_home` stayed
False, and the reset escalated exactly as before. The console said the quiet
part out loud on its first line:

```
init: area=unknown laff=unknown gags=T3:? S3:5 tasks=4
executor: starting task FISH -- Toontown Central: fishing at the dock (node 16)
```

**The bot announced that it did not know where it was, and started a mission
anyway.** That is the general form of the user's rule and the complete fix:
an unknown `CurrentArea` should refuse to plan and reset first, rather than
routing against whatever graph it last believed in. Two supporting pieces
would make it a positive read rather than an absence: the estate names itself
in the book's location box (`"...'s Estate"`, in no vocabulary today — adding
it makes `area=estate` a *reading* instead of a blank), and the estate map
page is the one that draws Back to Playground without a Go Home first.

## FM-54: a toon already standing on the dock never gets a fishing UI — and a reset returns it there — MITIGATED 2026-08-04

**Seen:** 2026-08-04, `recordings/20260804-194709-flight`, the run taken after
the FM-52 and FM-53 fixes. The bot drove to the pond and got **no fishing UI
at all**: `the fishing UI never appeared in 15s` → book reset → back to the
dock → the same 15 s → reset, three identical laps. The pixels
(`rec_11408062.jpg`) show the toon standing squarely on the boards at
(-75.640, 48.809), so "is the toon on the dock?" — the question the old
give-up asked — was answered yes and got the bot nowhere.

**Cause — MEASURED, and it is not what the give-up said.** The dock node
`ttc:16` is at (-77.345, 48.711) and the leg arrives anywhere within
`task_missions.STAND_ARRIVAL_RADIUS` (2.5). That is a **disc, and only part of
it is the boards**:

| | distance from the node | offset from it | ticks |
|---|---|---|---|
| fished (`191657`) | 1.74 | (-0.18, **-1.73**) | 948 |
| fished (`185951`) | 1.74 | (-0.18, **-1.73**) | 7761 |
| never fished (`194709`) | 0.98-1.71 | (**+1.10**, +0.13) | 99 |

Both successful runs settle on the *identical* spot, **(-77.52, 46.98)**, and
hold it for thousands of ticks — that is the board. The failed run sat at
(-76.25, 48.84), about **1.9 units away on the other side of the node**, which
is grass. So the toon was **CLOSER to the node than when it fishes**: distance
is not the discriminator, DIRECTION is, and "arrived" and "standing on the
dock" are two different claims.

Why it settled there is on the frames: **another toon (`Rodney Fizzleboom`)
was standing on the board with a rod out** for the whole 15 s window
(`rec_11408062.jpg`, `rec_11415968.jpg`). Toons collide, so ours could not
reach the spot, stopped short of it inside the arrival disc, and the leg
called that arrival.

**The user's mechanism, and it compounds this:** the fishing UI is triggered
by **walking on to** the dock, not by standing on it. Leaving the UI by its
red X does not move the toon, so a trip cut short — the red X, a crash, a
watchdog reset, a stopped run — parks it on the boards with no UI and no way
to ask for one. FM-52 and FM-53 both leave the toon exactly there.

Either way the reset is the wrong answer, and that is what makes it a loop
rather than a stumble: it teleports the toon to the playground and walks it
back into the same disc, against the same occupant. Nothing in the chain
gets it onto the board.

**Fix.** `FishingSession` now distinguishes the two ways a bucket can fail:
`never_fished` (the dock never served a UI at all) against a bucket that went
wrong halfway. The executor answers `never_fished` by **stepping off the dock
and walking back on** — reusing the sell trip, which is that walk and does
both jobs at once: it leaves the boards, it empties a bucket that may also be
full (the other thing that stops a dock fishing — FM-53's modal says so in as
many words), and `_back_to_the_dock` walks the toon back on afterwards, which
IS the re-entry. Once per lap, so the recovery cannot become its own loop, and
`max_fishing_rounds` still bounds the whole thing. A give-up *after* fishing
started is unchanged and still escalates straight to the reset.

**The aiming fix, agreed with the user 2026-08-04.** The re-entry above is a
recovery, not a cure — it walks the toon back into the same disc. So the disc
itself was moved onto the boards: `ttc:16` re-graphed
(-77.345, 48.711) → **(-77.52, 46.98)**, the pose the toon actually fishes
from, and `task_missions.STAND_ARRIVAL_RADIUS` 2.5 → **1.25**. Against the
measured poses that separates them with room either way — the fished-from pose
is now **0.00** from the node and the grass pose **2.25** — and it changes the
failure's SHAPE: a dock the toon cannot reach now fails to *arrive*, honestly,
instead of arriving somewhere that will not fish. The constant is used by
nothing but the dock and fisherman legs, so interiors are untouched.

**Still open:** none of this is verified live yet, and the occupied-dock case
now needs watching in its new form — a blocked toon pushes at the boards until
the stall watchdog fires, which is the existing unstick/reset machinery rather
than anything fishing-specific. Whether that converges, or wants a deliberate
wait-and-retry, is the next live question. The graph convention already allows
numbered boards (`fishing_dock2`, …) as the other answer; only one is graphed
today.

## FM-53: "your fish bucket is full" — the game's own modal walks the toon off the dock blind — MITIGATED 2026-08-04

*FM-52's shape at the other end of the trip, and the reason the FM-52 fix
looked like it had not worked. It had; this is a second, independent blinder.*

**Seen:** 2026-08-04, `recordings/20260804-191657-flight`, the run taken
immediately after the FM-52 fix landed. The bucket reached 20/20 and the same
cascade came back — COORDS_LOST on the walk to the fisherman, reset, park,
retry, **identical failure a second time**. The measurement is what separated
it from FM-52: `detect_sell_dialogue` fires on **0 of 376** frames in that
window, so whatever blinded the bot this time, it was not the sell panel.

`watch/around-9645000ms/sheet_0.jpg` names it. On the cast that fills the
bucket the game throws up its own modal on the dock:

> *Your fish bucket is full. Go sell your fish to the Pet Shop Clerk and come
> back.*  **[Exit]**

**Cause.** Three facts, and each is needed. The modal **hides the Cast disc**,
so `detect_cast_button` returns None and the reading says `ui_present=False`.
`FishingSession` treats persistent absence as the UI closing — which is
correct when it means the toon is off the dock, and here means a card is on
top of it — so it finished the bucket with *"the fishing UI closed"* and
handed over to the walk. And the modal **covers the F1 coordinate readout**
(it lands at (249, 222) 303x204; the dock's panel ROI is (408, 195, 579, 363),
squarely behind it), so that walk was blind exactly as FM-52's was, with the
same reset loop behind it. **Nothing dismisses it on its own** — the run
reached the fisherman twice with the modal still up.

**Fix.** `fishing_vision.detect_bucket_full` — the same cream-slab census the
other two panel readers use, gated on the green ring, on being LANDSCAPE
(303/204 = 1.49; the catch card is 0.78, and it is already excluded from
`detect_catch_card` by that aspect and by hanging below `CARD_MAX_TOP_FRAC`)
and on being far smaller than the sell panel (w 0.379 of frame against 0.745).
Size is not what identifies it, though: **a located red Exit button is**, and
no button means no notice — miss-safe, as `detect_book_icon` is, because a
missed match costs a wait and a wrong one clicks something unknown on a dock
the toon is pinned to. Reference capture `reference_ui/fishing/bucket_full.png`
(the frame the diagnosis came from). Then `FishingSession._step_notice` clicks
Exit, ahead of the phase dispatch, with the catch card's one-click-per-
appearance rule and its missed-click escape — and, above all, **a notice frame
resets the absence streak instead of feeding it**: the modal being up is
positive evidence the toon is still on the boards. An Exit that will not take
ESCALATEs and latches, because the one thing the session must never do is
leave the dock underneath this thing.

**Measurement, and it moved the detector.** Calibrated on one capture, so the
honest number is the false-positive rate on frames where the modal is
certainly absent — every recording on disk, 74 465 frames over 23 runs
(streets, playgrounds, interiors, battles, the Shticker book, the gag shop,
the sell panel, every catch card). The first cut, sharing the modules'
`PANEL_MIN_GREEN_RING` of 0.06, fired on **2015 of them (2.7%)**: a cream
Toontown building wall clips to a landscape slab of about the right size (the
Post Office at (439, 392) 361x196, ring 0.083) and any red nametag arrow below
it passes for an Exit button. Size and shape are simply not rare in this game.

**Three gates, each measured, each added because the sweep found what the last
one let through:**

1. **The green ring**, at its own threshold rather than the shared 0.06. The
   modal rings **0.508-0.528 on all 446 frames it is up for** — a band that
   tight because the game draws it at one fixed size — against **0.073-0.418**
   for the 107 negatives that cleared every other gate. Threshold mid-gap at
   `NOTICE_MIN_GREEN_RING` 0.46; the other two panels live far below it (catch
   card 0.384, sell panel 0.152). This killed the building walls.
2. **No blue tick anywhere in the card.** The game reuses this widget for its
   yes/no dialogs — the Party Planner's *"Would you like to plan a new party
   right now?"* rings 0.474 and passed. The difference is the BUTTONS: a
   notice has exactly one and it is red, a question has a blue tick beside the
   red cross, and clicking a question's cross answers "no" to something nobody
   asked the bot about.
3. **A world behind it.** `recordings/20260801-171020` spent 854 frames on
   *"The server appears to be temporarily unavailable, still trying…"* — the
   same card, the same border, a single red **Cancel**. No geometry can tell
   it from the fishing notice; only the words differ. What separates them is
   that a fishing notice is a message *about the pond* and is drawn over it,
   while a connect/disconnect dialog is drawn over a client that is not in the
   world at all: mean value outside the card is **150.9-152.7** live against a
   flat **40.2** there. `NOTICE_MIN_WORLD_VALUE` 90, and it states a rule worth
   having anyway — never click a button on a screen with no game behind it.

**Final sweep: 446 hits over 78 579 recorded frames, and all 446 are in the
run where the modal genuinely was up.** Regression:
`test_fishing_session.BucketFullNoticeTests` — the click, the absence streak NOT
advancing under it (the bug itself), one-click-per-appearance with the retry
escape, the latching escalation, and a skipped look still not being a notice.

**Still open:** one capture. Whether the modal is drawn at the same size for a
longer message, and whether the game re-shows it if the bot casts again after
dismissing it, are both unmeasured — the second is not reachable in practice
because the bucket-full exit fires between casts, before another cast is due.

## FM-52: the sell panel blinds the walk that is going to it — the fishing trip deadlocks at the fisherman — MITIGATED 2026-08-04

*The first live fishing bucket got all the way to the fisherman and could not
sell it. The panel the bot came for is what stopped it.*

**Seen:** 2026-08-04, `recordings/20260804-185951-flight`, first live fishing
run. 50 casts, 17 fish, the jar ran dry, the session took the exit X and the
executor walked to the fisherman. Then:

```
414.6s  executor  SELLING: walking to the fisherman
426.9s  refusal   coordinate_detector x784: no rows parsed (over 27.3s) [COORDINATES LOST]
436.9s  fsm       DRIVING->RESET (COORDS_LOST): coordinate lock lost for 10s
455.0s  handler   BookResetHandler/RESET->ESCALATE: book reset failed: could not reach map page
455.0s  executor  PARKED: reset failed
```

`watch/incident-118/sheet_0.jpg` last cell is the answer: the fisherman's
panel is open — *"You have 17 fish in your bucket worth a total of 175
jellybeans"*, Cancel / **Sell All** — and it fills the middle of the screen,
over the F1 readout. The bot never clicked it.

**Cause.** Two facts that are individually fine and together deadlock.
(1) The sell panel opens on **PROXIMITY** — FISHING.md guessed right about the
mechanism and missed the consequence: it appears ~2 s of walking BEFORE the
leg's 2.5-unit arrival radius, i.e. **mid-leg**. (2) It covers the coordinate
panel. So the pose the leg needs to finish is hidden by the panel that means
the leg is finished, and `_step_selling` set `_at_fisherman` from the
mission's `_DONE` and nothing else — it handed the tick back to the loop and
never looked at the screen. The leg cannot arrive, ever. The COORDS_LOST
watchdog then escalates into a book reset, which the same panel also blocks
("could not reach map page"), and the run parks.

This is `building_exit`'s lesson arriving from a new direction, and that
docstring already says it in as many words: *never look at the coordinate lock
here — waiting for one deadlocks.*

**Measurement** (`fishing_vision.detect_sell_dialogue` over the 338 recorded
frames of the walk, joined to telemetry):

| | frames | coordinates readable | mission states |
|---|---|---|---|
| panel **up** | 283 | **1 (0.4%)** | DRIVING, RESET — never DONE |
| panel **down** | 55 | 30 (55%) | — |

The panel appears at +12.6 s and the coordinates die at +13.4 s and stay dead
until the reset teleport removes the panel at +40.8 s. It comes out false if
the coordinates had failed without the panel (the pond, the camera) or if the
panel had only appeared after the leg was already DONE.

**Fix, in two halves — the second is not optional.**
*(a) `task_executor._step_selling`:* the panel **is** the arrival. One reading
per tick, taken before the arrival test, and `sell_dialogue` sets
`_at_fisherman` exactly as the mission's DONE does. The leg stays an extra way
in, not a replaced one, and `reading=None` is still "I did not look".
*(b) `navigate_mission`'s `panel_blocked` term:* `TaskExecutor.
hides_coordinate_panel` joins the three book readers, so every clock that
punishes a missing lock is rebased while the bot is parked at the panel.
Without it the executor stops driving and COORDS_LOST fires 10 s later anyway
— at a bot doing precisely the right thing. It is the fourth entry in that
list and the first the GAME opens rather than the bot; FM-22 is the same
lesson through `init_runner`.

Regression: `test_fishing_pipeline` — arrival by panel mid-leg (claimed tick,
keys released, Sell All relayed), arrival by leg still working, a skipped look
not counting as arrival, and `hides_coordinate_panel` true at the fisherman
and false on the dock.

## FM-51: the dashboard kills the run — a taller F1 panel overflows the coordinate preview — MITIGATED 2026-08-04

*The first live fishing run died three ticks into its first cast, and nothing
in the fishing pipeline was wrong. The **view** raised.*

**Seen:** 2026-08-04, `recordings/20260804-185503-flight`, the first live
flight-recorded run. The toon drove to the TTC pond, arrived, and the executor
printed `on the dock -- waiting for the fishing UI`. 0.9 s later:

```
coords: panel ROI moved (411, 78, 537, 175) -> (408, 191, 579, 360)
CRASHED: ValueError: could not broadcast input array from shape (338,342,3)
                     into shape (281,342,3)
  ttbot/dashboard/navigation_visualizer.py:1161 in _draw_coordinate_debug
```

Not a fishing bug and not an OCR bug: the relocation is **correct**. The F1
readout is a thought bubble over the toon's head, so its ROI is whatever the
detector locked onto and is not a constant — the dock camera brings the toon
close and the bubble grows with it, 126x97 while driving to **171x169** on the
boards. `watch_incident --incident 24` shows exactly that, a legible bubble
half the height of the frame (`watch/incident-024/sheet_0.jpg`, last cell).

**Cause.** `_draw_coordinate_debug` scaled the crop a hardcoded 2x and capped
only its **width**: `preview_size = (min(360, w * 2), h * 2)`. Two of those
previews are stacked (crop over threshold mask) above five text rows on a
720 px canvas, which affords 250 px each. A 169 px ROI wants 338. numpy sized
the destination slice at the 281 rows that remained and refused the
assignment — and `render_tick` is on the loop thread, so a *debug overlay*
took the whole run down.

**Measurement** (`coord_relocate` events across every recording on disk, plus
the configured ROI in `filters.json` — three distinct ROIs ever): the two dock
ROIs overflow the height budget (342x338 and 342x336 previews against 250) and
the driving ROI does not. **Overflowing on height: 2. On width: 0.** The cap
that existed was on the axis that has never once been the problem.

**Fix (`navigation_visualizer._preview_size` + `_blit`):** the scale now fits
the vertical budget as well as the width, aspect preserved (a preview squashed
in one axis lies about the glyph shapes it exists to show), and it still
resolves to exactly 2x for every ordinary panel — 126x97 doubles to 252x194,
inside both bounds — so the familiar render is byte-identical. Both blits then
**clip** rather than raise: a view is a view, and no geometry the game invents
next may take a live run down with it. Regression:
`tests/test_visualizer_preview.py` (9 tests — the live 171x169 geometry, the
unchanged 126x97 one, aspect, and clipping at each edge).

**Verified live:** the restarted run (`20260804-185951-flight`) relocated to
the same ROI (408, 195, 579, 363), did not crash, and cast.

**Still open:** the crash produced **no pin** — the flight recorder's exit
summary reads `0 pinned, 0 pins`, so the fatal moment was covered only by the
1 fps keyframe stream. A crash is the incident most worth having dense frames
for, and it is the one path that does not ask for them.

## FM-50: an on-screen 0 reads as a confident 6 — the badge argmax has no margin — MITIGATED 2026-08-03

*FM-35's outcome (an empty bag passes the START gate) through the opposite
door: not an abstention nobody mentioned, but a wrong number stated with
confidence.*

**Seen:** live capture 2026-08-03 (`reference_ui/gag_page_level3_no_gags.png`,
levels 1-3 unlocked, every count 0, sticky note 0/25). The reader returned
`THROW 1:0 2:0 3:6 | SQUIRT 1:0 2:0 3:0` — and THROW's deciding cell reading
6 means the track is not LOW, so `sufficient` held and a toon with **zero
gags** passed the START gate silently. The user's question was the right one:
the two level-3 zeros are the *same glyph* — why does only one misread?

**Cause.** The two badge windows sit one row-pitch apart, so they sample the
glyph at different sub-pixel phases and the anti-aliased skirt crosses the
`DIGIT_MAX_SAT` mask differently — the masks come out `.###../##..#./…` vs
`.##.#./##..#./…`. At ~6x8 px the rendered "0", "6" and "9" are the same ring
give or take a pixel, so shape-normalised IoU packs all three within
hundredths and the argmax flips on that phase alone: THROW L3 scored
**6:0.650, 9:0.643, 0:0.634** (wrong, margin 0.007) while SQUIRT L3 scored
**0:0.594, 9:0.584** (right, margin 0.010 — the same coin flip landing
heads). `_Atlas.match_digit` took the argmax with **no margin test** — the
gap `parse_card` is documented as still having, and the rule `laff_reader`
and `indoor_visit.match_interior` both already apply.

**Fix (`gag_reader.MIN_DIGIT_MARGIN` 0.025):** a non-bar glyph whose winner
beats the runner-up by less than the floor abstains. Measured over all 28
known glyphs on the six captures: every CORRECT read wins by ≥ 0.042, the
wrong 6 by 0.007 and the lucky 0 by 0.010 — a 4x gap, floor mid-gap. The
"1"-bar path keeps its no-margin sanity check (the aspect rule narrowed the
alphabet to one before the matcher was asked). Both level-3 cells now
abstain — deliberately including the one that was right by luck — which
lands both tracks in `GagStock.unread_tracks`, the loud FM-35 degradation
preflight warns about, where the wrong count was silent everywhere (it also
poisoned the dashboard's Gags row and `restock_order`'s top-ups). All 26
previously-correct reads are unchanged. Regression:
`test_gag_reader.NearTieAbstainsTests`, including a corpus sweep that fails
if a template or mask change compresses the 0.042/0.025 gap.

**Still open:** the margin abstains rather than *reads* the 0. Reading it
needs what `laff_reader` did — grey-level, aligned matching instead of a
binarised shape-normalised IoU — and a capture of a real 6 or 9 badge to
calibrate against, which no reference yet shows.

## FM-49: gags spent mid-run never route to the gag shop — the START gate is the only gag check — MITIGATED 2026-08-03

**Seen:** live (user report, 2026-08-03): "the bot does not go to the gag shop
once it realizes it's out of gags mid run." A hunt long enough to empty both
attack tracks kept hunting: every battle folds its post-fight bag into
`init_report.gags` (FM-40's seam, working as designed), but the ONLY consumer
of the sufficiency rule was `preflight.evaluate` — which runs at START and
never again. So the bot knew the bag was empty, displayed it on the Gags row,
and drove into the next fight anyway, where an unwinnable battle ends in a
flee/timeout → reset → resume → still gagless, around again until
`max_resets` failed the task.

**Cause.** The restock machinery (`RestockTrip` / `restock_tick`) was built
for the START flow, where the executor is held BEFORE activation —
`TaskExecutor.hold` deliberately did nothing to a running task ("a hold placed
on an already-running task is not a thing today"), and nothing re-evaluated
`GagStock.sufficient` between START and the next START.

**Fix (three seams).** `TaskExecutor.post_update` now goes inert while held —
an ACTIVE executor can be suspended without it mis-reading the detour
mission's DONE as its own task arriving — and the new
`TaskExecutor.resume_from_detour` re-plans the SAME task from wherever the
toon stands with the tally preserved (the `"resume"` pending, `_after_reset`'s
mechanism, applied immediately so the trip's stale terminal DONE is never
observed). The loop's new `maybe_start_midrun_restock` applies the START
gate's own rule each driving tick to the freshest stock: executor active in
RUN phase, plain ACQUIRING/DRIVING tick, no return leg, stock read
insufficient → hold, drive the same `RestockTrip` detour
(`resume_task=True`), work the counter, resume. It runs AFTER `post_update`
(the fight that emptied the bag banks its defeat first) and a started trip
ends the tick (a mission swap invalidates the computed directive). An
unroutable shop denies ONCE per battle (`midrun_restock_denied`) rather than
retrying every tick. Because the trigger also fires on a task resumed after a
reset, the flee-loop above now converges: fled fight → reset (in place, FM-48)
→ resume in the playground → shop trip → hunt continues stocked. Verified:
`test_task_executor.MidRunRestockTests` (suspension freezes the tally and
consumes nothing; resume re-plans with defeats preserved and re-arms the
runner before any post_update can look); full suite green. Live read pending.

## FM-48: a fled battle's reset Go-Homes to the estate from the very playground RUN landed in — MITIGATED 2026-08-03

**Seen:** live (user report, 2026-08-03): running away from a street battle
teleports the toon to the playground, but no graph transition follows — the
ran-away escalation lands in RESET with `CurrentArea` still naming the street,
the book's map page draws no "Back to Playground" button (there is nowhere to
go back to), and the FM-31 detour fires: Go Home → estate load → re-open the
book → Back to Playground → arrive where the toon was already standing. The
better part of a minute of teleports, per fled fight ("go home → back to
playground spam", the user's notes).

**Cause.** The reset machine's missing-button branch had one answer (the
Go Home round trip) because it could not tell WHY it was running: for a wedged
toon the round trip is the whole point (it physically moves the toon, FM-31),
while for a post-RUN toon it is pure waste. The location read already
distinguished the cases — `LocationReading.in_playground` — but nothing
consulted it there.

**Fix (`book_reset` + `MissionRunner.reset_context`).** The runner now stamps
WHY at every entry into RESET/RETURNING (`anomaly:<kind>`,
`escalated:<state>`, `requested:<reason>`, `returning`), and the registered
`BookResetHandler` reads it (`reset_context_fn`). For causes where the game
itself relocated the toon (`IN_PLACE_CONTEXTS`: the battle escalation, the
RETURNING leg and its RESET retry), the machine is armed `allow_in_place`: at
READ, a missing button **plus a location read positively naming the
playground hub** finishes the reset by closing the book —
`BookResetResult.in_place`, no teleport — and the handler still localizes
(`reset_graph`) off the read, so the graph transition the RUN never produced
happens here. Both channels must agree: an unresolved read, a street-naming
read, or an unarmed machine all degrade to the old detour, because the
missing-button detector being wrong must cost a round trip, not strand a
closed book as a "completed" reset. Wedge/coords-lost causes are deliberately
NOT whitelisted — an in-place completion changes nothing physical and would
loop the very watchdog that fired it. Verified:
`test_book_reset` (machine: armed+playground-read closes in place, book ends
closed, no Go Home; flag-less, unresolved-read and street-read cases all still
detour; street resets untouched — handler: `escalated:BATTLE` finishes in
place with `reset_graph`, `escalated:RECOVER STUCK` still teleports) and
`test_mission_integration.ResetContextStampTests`. Live read pending.

## FM-47: the rendered fallback eats a building line as a location — "Toonfown Post Office" becomes a third "Toontown Central" — MITIGATED 2026-08-03

*FM-24's lesson through a different door. There the rendered fallback answered
"Big Wigs" to "The Cogs" on a RECOVER source; here it answered "Toontown
Central" to a building name, and the LOCATION SCAN believed it.*

**Seen:** offline 2026-08-03, on the first capture of the Postmaster Pete card
(`reference_ui/tasks_book/toontasks_1_visit_post_office.png` — VISIT /
Toontown Post Office / Loopy Lane / Toontown Central). The card parsed with
`raw_lines` reading `['VISIT', 'Postmaster Pete', 'Toontown Central', 'Loopy
Lane', 'Toontown Central']`, `building=None`, and `task_resolver` refused it —
"VISIT task has no building name to match" — for a door that has been in the
loopylane graph as `Toontown Post Office` all along.

**Cause.** Three layers, each behaving as specified. PaddleOCR reads the
building line as **"Toonfown Post Office"** (the Impress font's `t` passes for
`f`; both the rec-only and pipeline paths read the identical string, so this is
the font, not the engine). That snaps onto no location — 50.0 against
"Toontown Central" at cutoff 72 — so the reading comes back `source='ocr'` at
0.38, under `ACCEPT`. The composite then consults `RenderedLineReader`, which
**cannot say "not in vocabulary"** — it returns the nearest candidate whatever
the line says — and its rendered "Toontown" prefix matches the strip at 0.62.
That clears `LOC_ACCEPT` (0.55), the bottom-up location scan claims the line
as a THIRD location, and `claim_building` — whose own 85-cutoff snap against
the graph-harvested building names reads the same misread text at **95** —
never sees a leftover line to claim.

**Fix (`task_reader.parse_card`, the location scan):** with a real OCR
primary, a line may be claimed as a location only by an **`ocr+snap`**
reading. A `'render'`-sourced answer there means the primary READ different
text that snapped to nothing — evidence the line is NOT a location, the same
asymmetry FM-24 applied to the cog source ("only evidence actually read may
decide"). Unsnapped raw OCR caps at 0.4 confidence and cannot reach
`LOC_ACCEPT`, so with paddle present the rule is exactly "snapped or
leftover". Render-only installs are exempt — there every reading is
`'render'`, and that degradation already announces itself loudly at
`default_reader`. Verified: the card parses to the full VISIT and resolves to
loopylane door 37 (fuzzy 100); every existing golden and book-page fixture
still passes (they never leaned on the fallback for a location line), 329
tests across the reader/resolver/book modules. Regression:
`test_tasks_book.PostOfficeVisitTests`.

## FM-46: the bot parks its pointer on the next page's button and blinds itself — MITIGATED 2026-08-02

*FM-41's trap one step worse. There the parked cursor put the CLOSE cross into
its gold rollover image and the fix was reading both states; here the pointer
graphic sits ON the forward arrow and there is nothing left to read.*

**Seen:** live 2026-08-02 ~22:27, Visit Will Wiseacre (Loopy Lane, indoor0).
No recording flushed; the evidence is the user's screen video
(`~/Videos/2026-08-02 22-18-32.mp4`, the visit spans t≈510 s to the end) and
the dashboard in it. The toon entered, the reader worked the conversation
("NPC: next line (clicked frame (619, 152))" on the panel), and then a 5-line
balloon — "Why, you can teleport to your friends using the Friends List, or to
any neighborhood using the Shticker Book." — sat unclicked while the machine
moved on to `LEG 1/1 indoor0 -> exit | WAITING FOR COORDINATES | WIGGLING
FORWARD`. The balloon covered the coordinate ROI (the dashboard's OCR crop
shows the balloon's own text), so the walk-out leg had no coordinates and the
run wedged, eventually escalating through a book reset that a battle-formed
Options phone turned into open Settings (FM-43's tail).

**Root cause:** consecutive dialogue pages draw their page button on the same
few pixels. The video's geometry, calibrated against a frame where the OCR
read succeeded (ROI y 78..175 as the ruler), puts this page's forward arrow at
frame ≈(620, 150) — the previous click was (619, 152), and `pyautogui.click`
leaves the pointer where it clicked. The pointer graphic covers the ~9 px
glyph whole (the video shows a sliver of blue peeking out from under the
cursor), so `_find_button` finds no paint blob, `detect_dialogue` reports the
balloon present but button-less, `identify` correctly refuses to call that
actionable (the button IS the discrimination — 0 false positives over 7622
frames rest on it), and `npc_interaction`'s quiet clock — armed, because
earlier pages WERE recognised — ended the conversation. Every layer behaved
as designed; the bot's own hand was on the screen. Ruled out on the same
video: the balloon's size and edge gates (top edge lands at frame y≈13,
inside `BALLOON_EDGE_MARGIN`'s reach only below y=3; width/height/aspect all
pass with margin).

**Fix (two ends, `ttbot/indoor/indoor_ui_actions.py`):** every dialogue click now parks
the pointer at a neutral corner afterwards (`park_pointer`, `PARK_POINT_FRAC`
= bottom-left, where no reader looks), and `NpcUiSession.read` heals the
stale-pointer case the click path cannot bracket — a present, button-less
balloon with the OS pointer inside its box gets the pointer moved off, no
click issued from memory, and the next throttled scan sees the button through
the ordinary path (`_unhide_button`). FM-41's "parking is not the fix" note
still stands for what it was about — the rollover reader is still needed for
the hover an intentional click causes — but occlusion cannot be read around,
only removed. Verified by unit tests (`PointerParkingTests`, session heal
tests); wants a live multi-page conversation to confirm end-to-end.

## FM-45: the bot wins a fight and never notices, again — two 9-bearing rows starve the 3-of-4 exit — MITIGATED 2026-08-02

*FM-37 one row worse. Its mitigation assumed at most one coordinate row would
be unreadable at a time; a pose can hold two.*

**Seen:** live 2026-08-02 (dashboard screenshot, no recording; the pose is
what makes it reproducible). A Loopy Lane RECOVER hunt won a fight and the
toon stood free at `(-495.455, 34.326, -0.475) H: 49.782` with the F1 bubble
plainly on screen — coordinate detector confidence 0.916, all four baselines
found. The battle panel read `coords: unreadable (in battle)` on every frame;
the runner sat in BATTLE for over a minute, headed for `max_wait_ticks` →
`stalled` → book reset with the defeat unbanked, exactly FM-37's tail.

**Cause.** `x = -495.455` and `H: 49.782` are precisely the rows containing a
`9` — the digit FM-37's closing note says the bank cannot read with margin at
bubble size (0.0037–0.0138 against `minimum_margin` 0.015). Both rows were
therefore value-rejected — correctly, per FM-4 — on every frame of a standing
toon, so only y/z parsed and `coordinate_panel_readable`'s two clauses (3 of 4
rows parsed; x-and-y) both starved, forever. The dashboard shows the
distinction that matters: the annotated crop draws every glyph green (score ≥
0.28 — margin is drawn nowhere), while the authoritative `lines:` readout has
the x and h slots empty.

**Fix.** `combat_controller.coordinate_panel_readable` gains a genuinely
structural clause: rows **registered** by the detector (digit slots + a
decimal anchor on a shared baseline — `DetectionResult.baselines`, which the
FM-42 placeholder path emits even for value-rejected rows) count toward
`EXIT_COORD_ROWS`, provided at least `EXIT_PARSED_ROWS` (**2**) rows actually
parsed. Both old clauses are kept, so no exit that fired before can regress.

**Two parsed rows, not one, and that number is measured.** Scored FM-37-style
over the 19 recordings on disk 2026-08-02 (21 747 BATTLE-state frames: 8 408
in-fight by `find_panel` ground truth with panel segments ≤ 25 s merged,
13 339 free tails/phantoms; consecutive accepts at the 0.4 s cadence,
phase-swept, worst phase):

| rule | in-fight accepts | worst in-fight run (8 fires) | free blocks fired |
|---|---|---|---|
| shipped (3-of-4 ∪ x&y) | 55 | 7 † | 11 of 19 |
| + structure, ≥1 parsed | 424 | **12 — fires mid-fight** | 12 of 19 |
| + structure, ≥2 parsed (**ships**) | 58 | 7 † | 12 of 19 |

The ≥1 variant fails because of a hazard FM-37's recordings never showed: the
round-movie camera parks a fully drawn bubble inside the ROI for ~5 s
mid-fight (`20260731-092044` rec_176473859–176478921, `20260731-183120`
rec_22188765–22193703, both ending < 0.3 s before the next CHOOSING panel),
during which exactly ONE row parses — z or h — frame after frame. † The old
rule's 7 is not a near-miss: eyeballed, that stretch (`20260801-212849`
rec_29246156+) is a toon standing free between two fights < 25 s apart that
the segment-merge glued together — the healthy exit firing, cut short by the
state change. The FM-45 frame itself (y+z parsed, 4 registered) exits under
the shipping rule.

Regression tests: `test_combat.CoordinatePanelReadableTests` (the FM-45
shape, the round-movie shape, structure-without-parses, parses-without-
structure). Scoring scripts in the session scratchpad; re-run needs only
`recordings/` and mirrors `tools/measure_battle_exit.py --coords`.

**Still open, same as FM-37:** the digit bank's `9` is the root cause and
still starves the planner/follower whenever a standing pose contains one; and
a pose could in principle reject THREE rows (three 9-bearing values), which
would starve even this rule — the active-probe idea (wiggle to change the
digits, FM-21's pattern) is the known next step if that is ever seen.

## FM-44: a VISIT task reads as a cog hunt — the header vote was a coin flip — MITIGATED 2026-08-01

*Observed 2026-08-01 on a fresh capture of a card the reader had always got
right: `reference_ui/tasks_book/toontasks_1_visit_2.png`, the same "Honey Haha
/ The Laughin' Place / Silly Street" VISIT already in the fixtures as
`toontasks_1_visit.png`.*

**Seen.** The card parses as

```
DEFEAT_COG  cog="Honey Haha The Laughin' Place"  street='Silly Street'
            playground='Toontown Central'  supported=True  conf=0.36
```

— not merely mislabelled but *routable*: `supported=True` with a location, so
the resolver arms a generic cog hunt on Silly Street (the target snaps to no
suit name, the FM-24 / FM-28 shape) instead of a door visit. The wrong kind
also costs the card its layout: only `CAPTIONED_KINDS` treat the name under
the icon as a caption, so on a DEFEAT reading it joined the building line
into one wrapped target.

**Root cause.** A VISIT card is the one shape where the slab-font header is
the *only* witness of kind — it is not green (COMPLETE), carries no progress
bar, and prints no icon-band label (`from:` / `to:` / `Return to:` are what
settle RECOVER / DELIVER / COMPLETE). `parse_card` then takes the classifier's
argmax unconditionally (`kind = kind or header_word or 'WANTED'`), and on this
word pair the classifier had no opinion:

| capture | VISIT | DEFEAT | margin |
|---|---|---|---|
| `toontasks_1_visit` (old) | **0.3558** | 0.3511 | 0.0047 |
| `toontasks_1_visit_2` (new) | 0.3582 | **0.3596** | 0.0014 |

The two 30x102 header strips differ by **45 pixels of 3060, max delta 32/255**
— antialiasing between two frames of the same book page. The first capture was
never working; it was on the lucky side of a tie.

What made it a tie is the VISIT **template**. `_HARVEST_SPEC` cut it from
`reference_ui/tasks/25-10-11_toonnewshascompetition.webp` as the `(0.6, 1.0)`
tail of a strip with a corner of the neighbouring DEFEAT card merged in — 98x38
for a word whose ink on a book card is 102x30, i.e. aspect **2.58 against the
3.40 it is matched on**. `HeaderClassifier` scales templates by HEIGHT alone,
so that template renders 0.60 of a real strip's width and can only ever match a
*piece* of the word, while DEFEAT's clean 117x27 renders 0.85 and matches all
of it. Every other template is harvested from a clean strip; VISIT was the only
bad one.

**Mitigated 2026-08-01,** two changes in `ttbot/tasks/task_reader.py`:

* **VISIT is re-harvested from the book poster** (`toontasks_1_visit.png`, the
  same `(142, 105, 386, 277)` crop the DELIVER template already uses, no
  sub-slice): 102x30, aspect 3.40. VISIT on the failing capture goes
  **0.358 → 0.755** against DEFEAT's unchanged 0.360, and the whole-card
  confidence 0.36 → 0.75. No other template changed a byte.
* **`classify` prefers candidates that SPAN the strip** (`COVERAGE_FLOOR`
  0.70). Scaling by height alone leaves the correlation blind to how much of
  the strip a word explains — a template at two thirds width slides inside it
  and scores like a whole-word match. Measured over every header fixture the
  true word covers **0.74–1.03** of its strip and the wrong words that outscore
  it cover **0.42–0.67**. This is not optional polish: the better VISIT
  template raised VISIT's score on every *other* card by 0.06–0.11, enough to
  beat DEFEAT on its own fixture 0.4264 to 0.4050 — the same bug mirrored. It
  is a **preference, not a filter**, because a strip with junk merged into it
  has no candidate that spans it at all (the `visit_blake_ice` golden carries a
  card corner beside the word, best coverage 0.57), and there the width is no
  evidence and the plain best score is taken.

Verified offline over all 16 header fixtures (both book VISIT captures, the
`visit_blake_ice` / `defeat_buildings` / `6_bloodsuckers` goldens, four
`examples0` WANTED cards, and the RECOVER / DELIVER / COMPLETE book pages):
every one classifies as before except the failing capture, which is fixed, and
`visit_blake_ice`, which drops 0.920 → 0.817 and stays correct. Unit coverage:
`SecondCaptureOfTheSameVisitTests` and `HeaderTemplateCoverageTests` in
`tests/test_tasks_book.py`.

**Left open.** The margin, not the winner, is what failed here, and
`parse_card` still has **no abstain**: it takes the argmax however close the
top two are. On a card whose kind nothing else can corroborate, a near-tie is
no opinion at all — the rule `laff_reader` and `indoor_visit.match_interior`
both apply — and marking such a card unsupported is cheaper than routing a
VISIT as a cog hunt. The coverage rule makes ties rarer; it does not make them
impossible, and the next bad template will be silent in exactly the same way.

## FM-43: the book reset clicks the Options phone while a battle forms — MITIGATED 2026-08-01

*Observed live 2026-07-31 (`recordings/20260731-183120`, frames 22392109..22408171),
and it is the mechanism behind FM-15's "the click opens Settings" ending.*

**Seen.** The toon bumps a Cashbot on Silly Street while a second toon joins
the fight. During the ~15 s pre-battle window the F1 bubble stays READABLE but
FROZEN (`-150.654` on every frame), so the battle detector — which requires
coordinates *lost* — never fires, the stall watchdog does (frozen pose, no
progress), and the runner enters RESET at t=22406390. The reset's first act is
clicking the book toggle in the bottom-right corner — but a forming battle
hides the book icon and slides the toon's Options phone down into the book's
slot, so the click lands on the phone and opens the Gameplay settings page
(`rec_22408078`). From there every retry clicks deeper into a UI the reset
cannot read, and a book left on a Settings page is exactly the sticky state
that derails every later INIT and reset.

**Root cause.** The phone is always on screen, hanging in the right-edge icon
column at a height that depends on what else is stacked there (street y≈0.65,
playground/mid-battle y≈0.75). Whenever the game will not serve the book —
battle forming, reward screen, NPC conversation, door transition — the book
icon is hidden and the phone drops into its corner slot (y≈0.90), which is
precisely where `BOOK_TOGGLE_FRAC` clicks. `open_book` had no notion that the
corner might hold something other than the book. And battle entry cannot
rescue it: `BATTLE_ENTRY_STATES` excludes RESET, so once the reset starts,
even a confirmed fight never preempts it.

**Mitigated 2026-08-01,** two guards in `ttbot/recovery/book_reset.py`, both measured:

* **The corner is template-matched before it is clicked**
  (`detect_options_icon`: the phone icon, cropped from the failure recording
  into `reference_ui/return_to_pg/options_phone_icon.png`, matched over the
  tight window `OPTIONS_ICON_ROI_FRAC` around the click point). Phone-in-corner
  scores 0.96–1.00 on street/battle frames; the highest no-phone corner
  anywhere in ~16 000 swept frames across three recordings is the playground's
  green "?" book at 0.53, every open-book corner ≤ 0.40; threshold 0.65.
  (Door-transition fades and indoor lighting dim a real phone to 0.57–0.76, so
  the guard can miss *there* — a miss is the old behaviour, and the reset does
  not run indoors.) While the icon holds the corner, `BookResetMachine` waits
  BUSY without clicking — the icon clears on its own when the game gives the
  book back (fight resolved, conversation closed) and the reset resumes; if it
  never clears within `options_wait_timeout` (60 s) the reset finishes as a
  failure and escalates, because clicking the phone is *always* wrong. The
  blocking `BookResetActions.open_book` (INIT's `survey_book`, the CLI) takes
  the same wait.
* **`BookResetHandler.step` holds while `snapshot.battle` is up** — mid-fight
  the phone rides *above* the round timer, outside the corner window, so the
  corner check alone would resume too early and click into the battle UI the
  game will not serve (FM-30's lesson). The red-gag-panel signal is already
  computed every tick; the handler simply refuses to advance the machine while
  it is set, uncapped, because the screen being a battle is ground truth and
  it clears when the fight ends.

Verified offline: the frame the failure clicked on scores 1.000 and every
battle-phase reference capture (waiting, choosing, info panel, run-confirm,
reward) ≥ 0.96; sweep numbers above. Unit coverage:
`TestOptionsIconGuard` in `tests/test_book_reset.py` (golden detection, negative
corners, machine hold/give-up/resume, blocking-flow wait, handler battle hold).

**Tightened 2026-08-02, three ways** (`corner_serves_book`, BOOK_RESET.md has
the measurements):

* **The negative rule became a positive one**: the corner is clicked only
  once the book ICON itself masked-matches there, closed ("?" book) or hover
  (open book + red arrow, the bot's-own-cursor rollover) state — so the
  attack-movie window, transition fades and every UI state no capture has
  shown are all refused by construction, not just the one phone the old
  guard knew. Real icons 0.926–1.0 across bark / grass / indoor / occluded
  backdrops, worst fake 0.882 (the phone, indoors), threshold 0.90. A
  template-less install degrades to the old phone-negative rule.
* **The machine's hold is now INDEFINITE** (the old 60 s
  `options_wait_timeout` escalation is gone from the tick path; the blocking
  `open_book` keeps it because a blocking call must return): the icon is
  hidden exactly while something another detector owns is happening, so the
  fight/transition/reward resolves through its own channel and the reset
  resumes — a timer would escalate at precisely the moments patience fixes.
* **The Settings panel FM-43 leaves behind is dismissed, not waited out**
  (`detect_settings_page` → the SETTINGS stage clicks the panel's blue close
  X): it never clears on its own, and it is what a killed run or a pre-guard
  reset parks the screen on. Settings pages score 0.9976–1.0 on the X
  template vs 0.607 for the worst non-settings frame, threshold 0.80.

**Left open.** The stall watchdog firing on a frozen pre-battle panel at all
is FM-15's remaining "wait out an unexplained coords freeze" work, not this
fix's. And the indefinite hold trades a clean escalation for patience: a
corner that never confirms for a reason no other detector owns now waits
(loudly, one log line every 30 s) instead of parking — the accepted cost of
never again clicking blind.

## FM-42: the X coordinate loses its minus sign — a 5x3 minus is not "no sign" — MITIGATED 2026-07-29

*Observed live four times across three runs (HANDOVER_COORD_SIGN.md has the
frame-vs-telemetry evidence); the panel prints `(-58.336` and the bot records
`+58.336`, for runs of tens to hundreds of consecutive ticks.*

**Seen.** Steering inverts (`remaining` climbed 120 → 282 over a whole leg while
the bot believed it was closing, and drove the toon into the Trolley); the
mirrored pose sits 62 units off `ttc` → `PLAN_FAILED` → localization recovery →
RESET; the FM-31 Go Home detour lands the toon at the ungraphed estate, where
every replan fails the same way and `--auto` relaps forever. Dead reckoning
*hides* it rather than catching it: `_is_teleport` correctly refuses the
120-unit flip, but a refusal neither re-anchors nor restarts the runway, so
after `max_seconds` the wrong sign wins — the FM-33 mechanism.

**Root cause.** `_numeric_row_slots` inferred the minus from a connected
component with `h <= 8`, `aspect >= 1.8`, ending 0-4 px left of the first
integer digit — and the X row's minus, the only one drawn beside the opening
`(`, rasterises at **5x3 px, aspect 1.67**. Measured over 2 371 frames of
`20260729-210642`/`-211423`: the 5x3 raster appears on 933 of 1 061 negative-X
rows and every one failed the aspect gate, silently yielding "positive". The
5x2 raster (aspect 2.5) that passes appeared on 128. Y and Z carry the same
bug at low rate (their minus goes 6x3 a few frames per thousand); H never (no
minus, and the colon's dots sit at gap 8, outside the window).

**Mitigated 2026-07-29.** The sign window (right edge 0-4 px left of the first
digit) is now *classified*, not pattern-matched: a thin bar (`h <= 0.32x` row
height, `w >= 4`, aspect >= 1.4) is a minus; a tall narrow blob (`h >= 0.68x`,
aspect <= 0.45) is X's `(`, i.e. positive; anything else — or both at once —
returns sign `None` and the row is rejected through the same placeholder path
as a weak glyph, so it keeps its x/y/z/h slot and cannot shift the rows below
it. (The paren is matched against the row's *band*, not its strict baseline
test — a `(` descends and can miss that cut by a pixel — but a component must
overlap the band by half its height, or the row above's descending paren
reads as this row's.) Second mechanism found on the way: a **drifting panel
clips the ROI**, the minus lands on the border where `_components` drops it,
and `-62.943` read as a confident `+62.943` (`20260729-211423`
`rec_46015859`). An EMPTY sign window — "positive by absence", which is what
a clipped minus fakes — is therefore cross-examined: any row mark wholly left
of the window (X's `(`, H's colon) proves the number's left edge interior and
the row is safe (a left-clipped panel and visible marks further left cannot
both be true; `20260722-042637`'s healthy rows carry a 1-2 px outline sliver
down the ROI edge, and the indoor layout parks the whole panel ~7 px left);
with no such proof, glyph-sized border ink in the row's band abstains the row
when it is >= 3 px wide or the digits start left of a parked panel's 13-22 px.

**Verified offline** over all four 2026-07-29 recordings (~22 000 frames,
old rule vs new reconstructed per row): 933 negative-X rows corrected plus 2 y
and 2 z (each of the four hand-read against the pixels: `-25.113`, `-25.125`,
`-2.361`, `-5.310`); 5 166 negative-X and 1 654 negative-y rows in the two
larger, indoor-heavy recordings kept their sign. Abstentions added: 4 on the
evidence recordings (exactly the clipped rows) and 194 of ~19 700 rows on the
indoor recordings — hand-checked samples are all drifted panels, several more
than half outside the ROI, including 33 z rows whose old "negative" reads
were partial-digit garbage. Adjacent-frame same-magnitude flips (|v|>2) go
5/2/4 x/y/z + 3 x in the second recording → **0 everywhere**; the survivors
in `20260729-111100` (one y at ~1-2 units, two x at 3.8 indoors) are
identical under old and new code, i.e. not this failure. The handover's four
evidence frames read `-58.336` / `-61.177` / `-101.074` exactly; the fourth
abstains on a weak glyph as it did before, which is the preferred failure.
Unit fixtures: `SignFlipFixtureTests` in `tests/test_coordinate_detector.py` (needs
the local recordings), plus a synthetic negative-X panel test that runs
everywhere.

**Left open.** The estate strand (reset chain reporting "Go Home did not
teleport" when it plainly did) is its own bug and was not touched. A drifted
panel remains only partially defended: the border guard catches clipped
glyphs, but a panel drifted far enough that a whole leading digit is outside
the ROI with the rest parked normally would still read a shortened magnitude —
no such frame has been observed. A *downstream* mirror detector (same
magnitude, opposite sign, one tick) was considered and deliberately not
added: `dead_reckoning._is_teleport` already refuses the jump, and making
that refusal permanent for the mirror signature would also refuse a real
book-reset relocation that happens to land mirrored — the expiry is FM-33's
safety valve for exactly that. The right defense was to stop producing
mirrored reads, and to prefer abstention when the sign is unprovable.

## FM-41: the bot still cannot dismiss a closing balloon — a one-word balloon and a button that changes colour under its own cursor — MITIGATED 2026-07-29

*FM-36 again, same symptom, two new blind spots, and the second one the bot
inflicts on itself. Both found in the recordings of the two live runs that
followed the FM-36 fix.*

**Seen.** Two runs stuck in front of an NPC with the balloon plainly on screen
and a page button plainly on it, ending the way FM-36 ended — quiet clock,
"the NPC panel closed", then a walk-out leg that dies for no coordinate lock,
because a balloon is what is hiding the F1 bubble.

* `recordings/20260729-142437`: a Toon HQ officer signing off with **"Bye!"**.
  The balloon is up and unclicked for frames 492..2035 — over 1500 consecutive
  frames.
* `recordings/20260729-143306`: the fishing tutor's last line, *"Just stand on a
  dock near the pond to fish."*, up and unclicked for frames 1443..2975 — 1533
  consecutive frames. The same recording **opens** with a close cross the bot
  clicked correctly, which is what made the failure look intermittent.

**Root cause 1 — a one-word balloon is TALLER THAN WIDE.** "Bye!" measures
60x63 px: area fraction 0.0055, width fraction 0.075, aspect **0.95**, against
post-FM-36 floors of 0.0075 / 0.11 / 1.35. It failed all three, so it was never
a candidate and the red cross sitting in it was unreachable — FM-36's root
cause 1 exactly, one size down. The floors were lowered once for "Good luck!"
(106x65) and the aspect rule was left alone because every balloon then measured
was wider than tall; the game wraps balloon text at a fixed width but does not
pad it out to one, so "wider than tall" is simply false below two words. Now
0.0040 / 0.060 / 0.80.

**Root cause 2 — the CLOSE cross has a rollover image, and the bot's own
pointer is what triggers it.** The cross is a red disc at rest (hue 178) and a
**gold** one with the mouse over it (hue **23 exactly**, all 1534 samples, sat
169..176, val 230..232, 10x9 px). Nothing in `indoor_ui` knew about the second.
What makes it the bot's own doing: `IndoorUiActions` leaves the pointer where it
last clicked, and consecutive pages put the forward arrow and the close cross on
the same row a few pixels apart — in `20260729-143306` the bot clicked a forward
arrow at (623, 151) and the cross came up at (617, 151), 6 px away, gold, and
stayed gold for the whole 1533-frame stall. That it is a *state* and not a
different NPC's artwork is settled by frames 4893/4894 of that recording: same
balloon, same box, same button point, gold on one frame and red on the next.
Now `BALLOON_BUTTON_CLOSE_HOT_HUE` 19..30, reported as `BUTTON_CLOSE` — one
button, two images, and nothing downstream should care which was drawn. The low
edge is held off 18 because the interior woodwork these balloons hang against
runs hue 10..18.

**One consequence worth knowing:** the button's position fraction inside the
balloon is NOT scale-free. The glyph is a fixed size a fixed inset from the
paper's corner, so it lands at 0.93 of a 212 px balloon and **0.583** of the
60 px one — 0.03 over the old `BALLOON_BUTTON_MIN_X_FRAC` of 0.55, which is now
0.50.

**Verified offline**, module-at-HEAD vs module-now, scored on what the run acts
on (`identify` returning `UI_DIALOGUE`), every 5th frame of each window:

| frame set | before | after |
|---|---|---|
| `142437`, "Bye!" window | 0 / 309 | **309 / 309** |
| `143306`, gold-cross window | 0 / 307 | **307 / 307** |
| `143306`, the red cross that worked | 4 / 4 | **4 / 4** |
| all 8 reference dialogue captures | 6 / 8 | **8 / 8** |
| street + playground, no NPC (7622) | 0 FP (462 candidates) | **0 FP** (1776) |

and on 7150 recorded INDOOR frames — where the buttons are real and the
woodwork the gold band has to stay clear of is everywhere — the hues actually
accepted are 0/1/3/177/178 (the cross) and 93/101/102 (the arrow), and nothing
else: the gold band fires on no scenery in any of them. Cost: `detect_dialogue`
goes 3.4 → 7.3 ms on nametag-heavy playground frames, paid at ~3 Hz and only
while parked at an NPC.

**Measured and rejected.** `BALLOON_MIN_RING_DARK` is the module's only real
anti-impostor gate and "Bye!" clears it by 0.014 (0.314 against 0.30), which is
thin enough to want lowering. Lowering it to 0.25 took the street/playground
sweep from **0 button-bearing false positives to 5**, every one of them at ring
0.29. Widening the ring band instead does not separate them either: at
`BALLOON_RING_PX` 5 the gap between "Bye!" (0.473) and the worst impostor
(0.411) is 0.06, and at 3 it opens to 0.155 but collapses
`dialogue_bubble_with_coord_bubble` to 0.284, under that same impostor. The
floor stands and the thin margin is a known gap.

**Not fixed, stated plainly.** The gold cross rests on one NPC's two episodes,
exactly as the red one rested on one NPC's two captures — a third state, or a
rollover on the forward arrow, would present identically and is not ruled out
(10 047 indoor frames show the arrow only ever at hue 94/102/103, including
frames immediately after a click). The size floors now rest on "Bye!" at the
small end; a shorter word still has nothing under it, and at 60 px the balloon
is close enough to the `BALLOON_BUTTON_MIN_X_FRAC` floor that a narrower one
would fail on the button's position rather than on the balloon's size. New
captures: `dialogue_bubble_one_word.png`, `dialogue_bubble_close_hover.png`.

## FM-40: the gag pouch is wrong after a fight — an empty bag is not an unreadable one — MITIGATED 2026-07-29

*Every cell the toon has emptied prints a legible `0`, so a spent bag is a
perfectly readable grid of zeros — and the battle seam tested that grid for
TRUTH, so the one frame the run most needed was the one it always threw away.*

**Seen.** "The gag pouch status is updated wrong after a fight", drifting in
both directions: the dashboard's Gags row and the next START's preflight
carrying a bag the toon is not holding.

**Cause, three of them, all on the path from the battle grid to
`init_report.gags`.**

*(1) A count of zero is falsy.* `battle_report._grid_legible` — which is both
the machine's "is this frame worth remembering" and the report's "is there
anything here" — asked `slot.occupied and slot.count`. Level 1 reads `0` on
literally every recorded battle frame, and a track the toon has spent reads `0`
across the row, so **the emptier the bag the less legible it looked**. Measured
over `recordings/20260729-113514` (the FM-38 session, third symptom): of the
1 145 frames whose gag panel was on screen, **1 116 read
`THROW {1:0, 2:0} SQUIRT {1:0, 2:0}` and every one was discarded**. The fight
published no stock at all, so the live loop's fold had nothing to fold and went
on showing the Shticker-book survey taken before the toon threw its last gag —
FM-35 arriving through the battle seam instead of through the reader. That is
the "too high" direction, and it is the dangerous one: it starts a mission.

*(2) The freshest legible frame is not the best one.* A grid read is per-badge
OCR of 6 px digits and it comes back either coherent or SHORT, and a short read
is a plausible-looking wrong bag rather than an obvious failure. In
`recordings/20260727-020833` one fight read
`THROW {1:0,2:0,3:1} SQUIRT {1:0,2:5,3:5}` — eleven gags — on 390 consecutive
panel frames, while the sticky note, on the 41 of them where it parsed, said
**13**. Under "keep the newest legible frame" the fight publishes whichever of
those 390 happened to be last: a bag two gags short, at `CONF_UNCHECKED`,
because the note that would have caught it is not on that particular frame.
That is the "too low" direction, and it ends in a needless gag-shop detour.

*(3) The cross-check disagreed with itself.* `stock_from_state` decremented the
sticky note by `len(spent)` and the grid by `_apply_spent`, which are not the
same number: a spend against a level the grid never read is DROPPED and one
against a cell already showing `0` is CLAMPED. Either moved the note without
moving the grid, and the coherent frame that resulted was reported as a
"partial grid read" and published nothing.

**Fix.**

* `_grid_legible` asks the question `_raw_counts` answers — *did any badge on
  this panel parse* (`count is not None`). `occupied` is not consulted, because
  `combat_vision` sets it True for a blue cell whose badge did NOT parse.
* Occupancy travels separately, off the panel, as `_raw_unlocked` →
  `GagStock.unlocked` — `gag_stock.top_unlocked_level`'s rule applied at this
  seam too, so a level whose cell is open but whose digit abstained no longer
  drops the track a level. It also makes `inherit_unlocked`'s union honest in
  the direction only the battle panel can witness: a level unlocked at a reward
  screen mid-run.
* `better_snapshot` replaces "newest legible": a frame the note CORROBORATED is
  only ever displaced by another corroborated one, and a frame its own note
  contradicts is never remembered at all. What that costs in freshness is
  exactly what `spent_gags` was built to repair — the same trade the live loop's
  fold already states out loud, *stale-but-true beats fresh-but-wrong*.
* Coherence is judged on the RAW frame, before any spend arithmetic.
* `combat_controller` resolves the pending gag commit ABOVE the exit branch,
  which RETURNS: a fight ending on the tick the coordinate debounce completes
  left the killing blow unbilled and published a bag one gag too full.
* `TOTAL_GAGS_BOX` tightened off the top (the caption "Total gags" and its
  descenders were bleeding into the number's band). Over the 1 916 recorded
  battle frames with a panel up, scored against the summed grid: the note went
  from parsing **144** frames (102 agreeing / 42 disagreeing) to **416**
  (374 agreeing) with **the same 42** disagreements — nearly three times the
  corroboration and not one new quarrel. Both reference captures unchanged.

Untouched on purpose: the LENIENT hunt verdict, the STRICT gag read (a
contradicted read still publishes nothing), and `gag_stock`'s "an unread track
is UNKNOWN, not zero".

**Verified offline.** New tests in `tests/test_battle_report.py` (empty bag legible
and publishing, occupancy off the panel, both spend-accounting asymmetries,
`better_snapshot`) and `tests/test_combat.py`
(`SnapshotChoiceMachineTests`), each re-run against a pre-fix copy of the
module: 6 of them fail there and pass here. Full suite otherwise unchanged.

## FM-39: the laff dial reads 41 out of 18, all session, and nothing objects — MITIGATED 2026-07-29

*The bot's only "am I about to die" channel published an impossible number at
confidence 0.26, and every gate that reads it used it.*

**Seen.** A live run with the toon standing at **18 / 18**:

    preflight GO: ready (laff=41, gags=T2:2 S2:2, gag check on)
    init: area=Toontown Central / Loopy Lane laff=41 / 18 gags=T2:2 S2:2 tasks=2

and `Laff  41 / 18` on the dashboard panel. Not flaky: 100 frames sampled from
`recordings/20260729-111100/` returned `current=41, maximum=18, confidence=0.26`
on **100 of 100**. Earlier in the same session, a different toon state printed
`laff recovery: HEALING 5/15` while the dial read **5 / 17** — that time the
current was right and the MAXIMUM was wrong. Single-digit currents read fine
throughout, which is what made it look intermittent.

**Cause — four of them, and the reader had no way to notice any.** The eye was
cut out as two fixed sub-rectangles of the blob bbox and thresholded at a fixed
grey level, with the oval rim dropped by a component-area heuristic; at 6 px the
rim, the notch between the ovals and the digits are the same handful of pixels,
so the "18" strip arrived broken and carrying rim fragments. Both matchers then
worked on a BINARISED mask, and a 5x8 px glyph binarised is nearly solid ink —
measured, the per-digit IoU scored `"4"` at 0.56 against a real `"8"`. The
whole-string fallback matched against `_Atlas._num_masks`, which hstacks glyph
masks with a **1 px separator** at font size 64: a 1% gap where the game draws
20%, so the template for `"11"` is nearly a solid block and a real `##.##`
scored 0.26 against it against 0.47 for `"17"`. And `_read_eye` preferred that
fallback **unconditionally** whenever the per-digit vote fell under 0.5 — which
is exactly what happened: per-digit read `18` at 0.488, the fallback read `41`
at 0.256, and 41 was published.

Then nothing caught it. There was no confidence floor at all, so 0.26 was as
good as 0.9; and no caller checks that a toon's current laff cannot exceed its
maximum. Scored against the new ground truth the old reader returned an
impossible `current > maximum` pair on **17 of 81** legible frames.

**Fix.** `laff_reader` rewritten; the module docstring carries the reasoning.
The eye is found as a REGION (white ovals hole-filled from a padded border —
the padding is what tells the notch between the eyes from a digit's counter —
then eroded off the rim), the digits are read in GREY intensity normalised to
the eye's own white level rather than binarised, candidate numbers are rendered
as STRINGS through the font's own advance widths (`_Atlas.str_mask`;
`_num_masks` is untouched, `gag_reader` and `indoor_ui` match badges against
it), and the best candidates are re-scored with `matchTemplate` over a 1 px-
padded crop so the sub-pixel phase is searched — a `"1"` is two pixels wide and
half a pixel of phase halves the correlation, which is the whole `11` → `17`
error. And it now **refuses**: below `MIN_CONFIDENCE`, within `MIN_MARGIN` of
the runner-up, or on an impossible pair, `read_laff` returns `None`. Abstaining
is free — `watchdogs`, `laff_recovery`, `preflight` and `live_laff` all keep
their previous reading — and a confident wrong number is not.

**Verified.** New ground truth `eval/laff_ground_truth.json`: 100 frames from eight
local recordings, every value read BY EYE off 10-20x crops and never from the
reader's output (the nametag lesson — a label set the matcher produced proves
nothing). 81 legible, covering 5/17, 18/18, 17/17, 11/17, 14/18, 15/18, 9/18,
2/23, 14/23, 17/23, 21/23, 23/23, 20/20, and 19 with no dial including the sad
state. `tools/evaluate_laff_reader.py` before → after:

    legible 81   correct 59 (72.8%) → 79 (97.5%)
    WRONG       22 (19 of them reading HIGH) → 0
    abstained    0 → 2
    impossible  17 → 0
    false reads  0 → 0   (19/19 no-dial frames correctly abstain both ways)

The two abstentions are one blurred `"18"` (two frames) that genuinely reads as
`"16"` by eye at the pixel level; the margin floor catches it at 0.013 where
every correct read clears 0.036. Cost 2.2 ms/frame at ~1 Hz. Unit tests:
`tests/test_laff_reader.py` `EyeGeometryTests` / `StringTemplateTests` /
`RefusalTests` / `HarnessTests`, plus `GroundTruthTests`, which scores the
whole set when the recordings are still on the machine and skips when they are
not.

**Not fixed.** The margin floor is calibrated against two wrong samples — it is
the right *idea* (an ambiguous read is not an answer) but its exact value is
not measured the way the confidence floor is. If a live run starts abstaining
often, `MIN_MARGIN` is the first knob, and `ttbot/perception/laff_reader.py <frame.png>` prints
each eye's confidence and margin to say which one refused.

## FM-38: the bot fights with an empty bag until the timeout, and fights on to 5 laff — MITIGATED 2026-07-29

*The policy could only ever attack, so a fight it could not win and a fight it
was losing had exactly the same exit: the 180 s battle timeout.*

**Seen (two symptoms, one missing idea).** A live run where the executor
resumed a cog hunt after a reset without re-running the preflight gag check, so
the toon walked back out with nothing.

*(1) Empty bag.* Captured battle screen: one level-3 cog at full green health,
the gag panel up and perfectly legible, THROW's two unlocked cells reading **0**
and SQUIRT's two reading **0**, laff 15/18. Console, every round:

    combat: gag grid unreadable -- retrying the read
    combat: gag grid still unreadable after 8 ticks -- acting on best guess: gag THROW[0]
    combat: gag click did not register (phase still CHOOSING) -- retrying same track gag THROW[0] (retry 1)
    combat: gag click still unconfirmed after 2 retries -- waiting for the phase to change

An earlier fight in the same run did the same thing from round 5, once its four
rounds had emptied the bag, and ended at `battle: 180s timeout reached` →
`attempting RUN as last resort` → a full playground reset.

*(2) Dying.* Across those consecutive fights the toon went 18/18 → **5/18** and
never once left on account of its health. The only low-laff response in the
whole bot is `laff_recovery`, which runs *after* a battle — too late for a toon
that goes sad during one.

**Cause.** `ThrowSquirtPolicy.choose` ended in a single fall-through:
`return CombatAction(kind="retry")` whenever no attack slot was clickable. That
one line covers **two different facts** — a grid that did not parse, and a bag
that is genuinely empty — and only the first is worth re-reading. The
controller's answer to `retry` is to re-read for `grid_retry_ticks` and then
best-guess a click; a click on an empty cell cannot register, so the phase never
leaves CHOOSING and the round repeats until the outer timeout. The grid was
never unreadable: `combat_vision` prints `occupied=True, count=0,
clickable=False` for an empty cell and `occupied=False` for one it could not
read, and the reference capture proves it (`TTRAccurateTests`: THROW reads
`[0, 5, 2, None…]`). Nothing consumed the distinction.

The laff half is simply an absence: `BattleState.own_laff` was carried, parsed
and displayed, and no decision anywhere read it.

**Fix** (`ttbot/combat/combat_policy.py`, pure — both are decisions, so neither belongs in
the controller). Two new exits on top of the existing 2+-cog RUN:

* `track_stock` / `attack_stock` grade the bag STOCKED / EMPTY / UNKNOWN /
  ABSENT. EMPTY needs **positive** evidence — a badge that actually parsed as
  `0`, and not one track that came back unreadable — so a frame that parsed
  nothing stays UNKNOWN and gets the old `retry` treatment unchanged. ABSENT
  (a track the toon does not own) is compatible with an empty bag; UNKNOWN is
  not. RUN after `empty_bag_reads` (3) consecutive EMPTY decisions, which is
  deliberately fewer than the controller's `grid_retry_ticks` (8), so the exit
  is reached before the first blind best-guess click.
* RUN when laff is at or below what the cog in front of the toon can land in
  **one round** (`COG_MAX_HIT[level]`, level 3 → 10), i.e. when the next round
  could end the run. Absolute, never a fraction of maximum: a 137-laff toon at
  30 is in no danger from a level-3 cog and an 18-laff toon at 10 is. Checked
  *before* the gag pick — having something to throw is not a reason to stay in
  a fight that ends the run.

Both refuse to act on a number they cannot believe. `plausible_laff` requires a
reading at all, `own_laff_confidence ≥ 0.6`, a maximum inside 15–137 and
`current ≤ maximum` (the live `41` on an 18/18 toon fails that last one), and
the low reading must repeat, with the **same maximum**, for `low_laff_reads` (2)
consecutive decisions. An unreadable laff is not evidence of a healthy toon, but
it is even less evidence of a dying one, and RUN is not free — FM-17, a
successful RUN still escalates into a full playground reset.

Every RUN now carries a `fallback_reason`, which the controller already logs for
any action kind and puts on `BattleDebugState`, so the console says which of the
three reasons fired.

Regression tests: `test_combat.TrackStockTests`, `AttackStockTests`,
`PlausibleLaffTests`, `CogMaxHitTests`, `ThrowSquirtEmptyBagTests`,
`ThrowSquirtLowLaffTests`, `EmptyBagEndsTheFightTests` (the live symptom end to
end through a real `BattleMachine`: RUN is the first click and no gag click is
ever issued), plus three assertions on the TTR reference capture that a stocked,
healthy frame is never run away from.

**Not fixed.** `battle_report._grid_legible` requires a *truthy* count, so an
all-zero grid is not remembered as the last legible one and an empty-bag fight
publishes no gag reading at all — the same conflation, in the other module.
And `BattleMachine._choose_and_act` sets `_waiting_for_phase_change` for a RUN
exactly as for a gag, so a RUN whose click does not register is never re-issued;
the machine idles to `max_wait_ticks`. Both predate this fix and both are
outside `combat_policy`.

## FM-37: the bot wins a fight and never notices — the battle exit asked for a position instead of a panel — MITIGATED 2026-07-29

*One digit the OCR would not commit to threw away a completed task. The exit
signal was right; the question it was asked was not.*

**Seen:** Loopy Lane, a WANTED hunt for 5 cogs at level 2+. The toon entered a
single level-3 fight at 17/17 carrying 5 THROW and 5 SQUIRT, acted for four
rounds, and won — the gag-XP reward screen appears at
`recordings/20260729-103054/rec_7562500.png`. The bot's mission state stayed
`BATTLE` for **112 s**, the toon fell to 5/17 while standing in the street, and
the run ended with

    combat: no phase progress, giving up
    battle: gags after the fight - THROW 1:0 2:3 | SQUIRT 1:0 2:0

then a full Shticker-book reset. **No defeat was banked**, so on resume the
executor restarted the tally at the book's 4 of 5 — the fight that would have
finished the task at 5/5 counted for nothing. Cost: a completed task, 12 laff,
the squirt stock and a minute of reset.

**Cause.** `combat_controller._default_coords_probe` answered "is the battle
over?" with `"x" in coords and "y" in coords` — a complete horizontal
*position*, not the presence of the *panel*. The toon finished that fight
standing at `x = -248.569`. The final `9` of that number is a hair-thin call
for the digit matcher at the larger bubble size: score 0.861, margin **0.0138**
against `CoordinateDetector.minimum_margin` 0.015. So the x row was rejected —
correctly, and for exactly the reason FM-4 exists: a weak glyph must never emit
a plausible-looking wrong coordinate. The other three rows (`53.005`,
`-0.475`, `H 264.218`) read perfectly on every frame.

The part that turns a marginal glyph into a lost minute is that **a standing
toon reads the same digits every frame**. This was not a flake waiting to
clear: from the moment the reward screen lifted at `rec_7567687` to the reset
at `rec_7610937` — 43 s, 550 frames — the panel was plainly on screen and the
probe said "still fighting" on every single one. `max_wait_ticks` then fired
the stall (`no phase progress`), which is an escalation, not a win, so the
BATTLE handler returned `escalate` and `battle_report` never published a
defeat. Any coordinate containing a `9` at that bubble size does the same
thing, which is why the bug is intermittent by *location* rather than by luck —
two fights in the same session exited cleanly (`coordinates readable x8`) from
positions whose rows all parsed.

**Fix.** `combat_controller.coordinate_panel_readable`: the panel is on screen
when **three of its four numeric rows parsed, whichever three** — or the old
x-and-y test, kept as an OR purely so no exit that fires today can regress. A
coordinate row is an integer part, a decimal point and exactly three fractional
digits on a shared baseline inside the ROI; three of those stacked there is the
bubble and essentially nothing else. It is a *structural* test, which is the
point: it does not depend on the glyph classifier being confident about every
digit, and the classifier's confidence is what failed.

A confirmed exit no longer implies a usable pose, and that is an accepted
trade: a resume without `x` is an ordinary ACQUIRING wait, whereas the defeat
is banked either way — and the unbanked defeat was the expensive half.

**Measured** (2026-07-29) over 7 460 recorded BATTLE-state frames from eight
recordings, ground truth from `combat_vision.find_panel` (a CHOOSING gag panel
is unambiguous; panel segments ≤ 25 s apart are one fight, since a round movie
is 12–17 s, and the two longer gaps were checked by eye — a toon standing on
the street). Scored the way the debounce actually runs: consecutive accepts at
the machine's 0.4 s cadence, phase-swept over the 15 fps recordings, worst
phase reported.

| set | frames / blocks | old `x&y` | shipped rule |
|---|---|---|---|
| toon certainly still fighting | 3 913 / 18 | 16 accepts, longest run **1** | 17 accepts, longest run **1** |
| toon free (post-fight + two verified street stretches) | 3 547 / 16 | 155 accepts, fires in **0** blocks | 990 accepts, fires in **3** blocks |

Leaving a fight early is the dangerous direction, so the number that matters is
the longest in-fight run: **1 of the 8 required**, unchanged from the old rule.
Replaying the FM-37 battle frame by frame with the real `CoordinateReader`, the
exit now fires 25.5 s after the last CHOOSING panel (~3 s after the reward
screen lifts, i.e. as soon as the panel is back), ending the BATTLE state at
73 s instead of 113 s and on `done()` instead of `escalate`. It also ends a
*phantom* battle in `20260729-113514` 145 s early — 52 s of that episode is a
toon standing free on the street with cogs walking past, which the old rule
could not see either.

Regression tests: `test_combat.CoordinatePanelReadableTests`,
`BattleExitDebounceTests`, and `RecordedBattleExitTests`, which asserts the
rule against 13 named frames of the real recording (skipped where
`recordings/` is absent).

**Not fixed, and it is the underlying weakness:** `coordinate_detector` cannot
read a `9` at ~15 px ink height with any margin (0.0037–0.0138 across the two
recordings that hit it), so *any* row containing one is dropped for as long as
the toon stands still. The battle exit now survives it; the follower and the
planner do not — the same recording shows repeated `RECOVERING - POSITION
OFF-GRAPH` at the same spot. Retuning the digit bank is a change to every
steering tick and was left alone deliberately.

## FM-36: the bot walks off mid-conversation — it cannot see half the balloons or half the buttons on them — MITIGATED 2026-07-29

*Four live reproductions on the same afternoon, reported as several unrelated
symptoms. Two independent blind spots in `indoor_ui`'s balloon reader, both of
which produce the identical downstream story.*

**Seen:** an NPC visit to Toon HQ. The bot drove in, reached the NPC, worked the
task panel, clicked one line of dialogue and then announced

    executor: the NPC panel closed -- walking back out
    executor: could not walk back out (no coordinate lock within 15s ...)

with the NPC's balloon still on screen carrying a visible page arrow. In an
earlier run of the same seam the process exited cleanly with the toon left
standing inside. Recordings `20260729-110430`, `20260729-111100`,
`20260729-113514`.

**Root cause 1 — the balloon's size floors.** `BALLOON_MIN_AREA_FRAC` 0.012 and
`BALLOON_MIN_W_FRAC` 0.18 were set to keep nametags out, and **a short line
makes a nametag-sized balloon**: "Good luck!" measures 106x65 px, 0.0098 of the
frame and 0.133 of its width, so it failed both. The balloon was not a
candidate at all, and the CLOSE cross sitting in it was unreachable. Lowered to
0.0075 / 0.11. What makes that safe is a measurement rather than nerve: over
2806 recorded street and playground frames the candidate count runs 76 (old) →
464 (new) → 750 (0.003 / 0.07), and the number of candidates carrying a page
button is **0 at every one of those settings**. The button is the whole
discrimination; the floors are now only a cheap first reject. Cost: 4.29 →
5.71 ms per `detect_dialogue` on nametag-heavy playground frames, and it only
runs while parked at an NPC, throttled to ~3 Hz.

**Root cause 2 — the page button's hue.** `_find_arrow` looked for a blue glyph
in hue 95..125. That band is one phase of one of the two buttons the game draws:

* **The last page of a conversation carries a red CLOSE cross, not an arrow**
  (hue ~178). It was never actionable, so the closing balloon was never
  dismissed. `npc_interaction` saw a balloon it could do nothing with, counted
  three quiet seconds, and reported DONE — which is exactly what it is designed
  to do, given a reading that says "nothing to click".
* **The forward arrow PULSES**, and its dim phase reads hue ~94, one degree
  under the floor. Measured across `20260729-111100`: 1069 glyphs cleared the
  size-and-position gates at hues 94 (221), 103 (557) and 178 (291), so the old
  band accepted **52%** of them. Over the NPC window of `20260729-113514` it
  accepted **6.5%** of 215 balloon frames.

**Why the walk-out failed too.** It is downstream, not a second bug. A balloon
shoves the F1 coordinate thought bubble into the top-left corner, clipped by
the frame edge so its first line is cut off — visible in every stuck frame, and
it snaps back the instant the balloon closes. The exit leg then correctly
reports no coordinate lock. Nothing about the coordinate reader needs changing;
dismissing the balloon is the fix.

**Two things that looked like bugs and were not.**
*The console prints FRAME coordinates, not screen ones.* `NpcUiSession._perform`
logs the point `indoor_ui` computed, and `IndoorUiActions.click_point` adds the
capture offset afterwards. Subtracting the offset from the logged value a second
time produced a phantom "every click lands at y≈105". Measured over the 213
button detections in `20260729-113514`, the button's frame y runs 135..152,
median 152 — which is what the console printed. Frame (625,152) + offset (11,45)
= screen (636,197), against a manual click at screen (638,197) that worked. The
log line now says `clicked frame (x, y)`.
*A click that "did not take" was mostly a click that was never repeated.* The
retry is what covers a stale point (the balloon slides ~12 px per frame for ~0.3 s
as it resizes, and the glyph is 7 px wide), and the retry stopped because the
button had gone invisible to the detector — the same root cause.

**Fix.** The mask is saturation-and-value only and the hue is asked per BLOB,
against two bands: `BALLOON_BUTTON_FORWARD_HUE` 86..130 (both pulse phases with
margin) and `BALLOON_BUTTON_CLOSE_HUE`, which wraps through red. `DialogueState`
gains `button_kind`; nothing decides on it — both glyphs are "click here" and
the conversation still ends by the balloon not coming back.

**Verified offline**, module-at-HEAD vs module-now, scored on what the run
actually acts on (`identify` returning `UI_DIALOGUE`):

| frame set | before | after |
|---|---|---|
| reference dialogue captures | 2 / 6 | **6 / 6** |
| DP1 window, "He's done already?" | 5 / 34 | **28 / 34** |
| DP2 window, "Have fun in Toontown!" | 1 / 43 | **39 / 43** |
| DP3 window, `20260729-113514` | 14 / 220 | **213 / 220** |
| street + playground, no NPC (2806) | 0 | **0** |
| reference panels / shop / interior / tasks / combat (32) | 0 | **0** |

(the shortfalls are frames where the balloon is mid-animation or absent, not
misses on a settled one). Exactly one blob has ever cleared the size and
position gates on a non-NPC frame — green scenery (hue 60) in a notch of the F1
bubble's outline — and neither hue band admits it. A "sits on white paper" gate
was measured as extra insurance and DROPPED: real buttons score 0.62..0.71 and
that scrap scores 0.75, so it separates nothing. New captures:
`dialogue_bubble_close_button.png`, `dialogue_bubble_dim_arrow.png`,
`dialogue_bubble_three_lines.png`, `dialogue_bubble_short_line.png`.

**Not fixed, stated plainly.** Only two captures of the CLOSE cross exist, so
its band rests on two glyphs from one NPC; a shop or a differently-skinned NPC
could draw it elsewhere. The size floors now rest on one balloon at the small
end, "Good luck!" — a shorter line still has nothing under it. And a first
click on a still-animating balloon can still miss (it slides ~12 px per frame
for ~0.3 s while resizing, against a 7 px glyph); the retry absorbs it rather
than the reading being made stale-proof.

## FM-35: the START gate calls a spent bag stocked — a dropped badge digit takes the whole cell with it — MITIGATED 2026-07-29

*Three live reports the same day, one root: `gag_reader` abstains on a count,
and everything downstream reads the silence as something other than "I did not
see". First a toon with no gags at all was cleared to start; then a toon that
had just unlocked level 2 was judged on its level-1 stock; then the same toon
read `T2:1 S2:?` and still would not go shopping. Each fix was correct and each
uncovered the next, because the reader was quietly abstaining under all of
them — the five captures now read 20 of 20 counts.*

**Symptom:** a new toon whose gag page reads "Total gags 0 / 20" — level 1
unlocked in THROW and SQUIRT, a legible `0` in each — was let straight out of
the playground on START. No gag-shop detour, no warning, nothing on the
dashboard to say the check had not really run. Reported live the day after the
`stock_level_for` fix that this same toon prompted, so it read as that fix
having gone the wrong way; it had not.

**Cause:** one cell. `gag_reader.read_cell_count` matched THROW's zero at 0.49
and SQUIRT's — the identical glyph one row down — at **0.37**, under the 0.46
confidence floor, so SQUIRT was dropped. That left SQUIRT with *nothing*
readable in it, and `GagStock` treats a track that read nothing as UNKNOWN
rather than empty (the fix of earlier the same day, and still right:
`test_preflight.test_a_track_that_read_NOTHING_is_unknown_not_empty`). An
unknown track is never LOW; `sufficient` needs **both** attack tracks LOW; so an
empty bag reported as fine. `readable` — `any` track, not all — was true, so
even the "counts did not read" warning stayed silent.

The reason the digit scored so poorly is that it is **pale blue on the cell's
blue tile**, not white on blue. Measured on the four gag-page captures: value is
220-250 on *both* glyph and tile and separates nothing at all; saturation is the
entire signal, tile 190-250 against a glyph core of 40-60 with a wide
anti-aliased skirt between. `DIGIT_MAX_SAT = 90` kept only the cores, so the
matcher was being handed a thin, broken ring — every read in the codebase's
history was scraping the floor, and 5 of the 16 known counts across those
captures were wrong or dropped.

**Mitigation:**

* `gag_reader.DIGIT_MAX_SAT` 90 → **110**. Measured across all four captures,
  every threshold in 100..135 reads all sixteen known counts correctly; 110 is
  mid-band and puts the worst correct read at 0.50 against the 0.46 floor. The
  ceiling is the gag icon's own cream pixels, which pass the same mask.
* `GagStock.unread_tracks`, and `preflight` now warns on **any** unread attack
  track rather than only on a bag that read nothing at all. One silent track is
  already enough to suspend the whole LOW check, so that is the point at which
  it has to be said out loud.

The UNKNOWN-track rule itself is untouched: guessing zero for a silent track is
what sends a stocked toon shopping in a loop (the failure it was written for).
The fix belongs in the reader, and the warning is what makes the next such
silence visible before it costs a run.

**Verification:** `test_gag_reader.EmptyBagTests` (new, on
`reference_ui/gag_page_no_gags.png`) drives the whole chain — both zeros read,
both tracks LOW, `preflight.evaluate` → GAG_SHOP. `GOLDENS` now carries all four
captures and `KNOWN_ABSTENTIONS` is **empty**, with
`test_no_unlocked_cell_abstains_on_any_capture` to keep it that way; the two
"10"s that used to abstain read at 0.52-0.56. Full suite green (the four
pre-existing unrelated failures aside: `corridor_geometry`,
`navigation_visualizer.FRAME_TOON_ANCHOR`, two `test_navigate_street` graph
assertions).

### Second report, same day: a freshly unlocked level disappears

**Symptom:** the same toon unlocks level 2 in both attack tracks and buys ONE of
each. The dashboard keeps judging it on its **level-1** stock — of which a new
toon has plenty — and START says GO. Reported as "can we not simply make the
policy look at the highest unlocked gag?!", which is what the policy already
believed it was doing.

**Cause:** two more places where a dropped badge digit took more with it than
the count.

1. **`top_unlocked_level` was derived from `counts`** — the levels whose badge
   *parsed* — on the reasoning that `gag_reader` only records a level whose cell
   read as unlocked. True, but backwards: the reader drops a cell whose badge
   abstains, so an unlocked top level with an unreadable number reads as one
   level *lower*, silently. The docstring even noted it ("errs toward stocking a
   cheaper gag, which is the harmless direction") — it is not harmless, it makes
   a spent toon look stocked.
2. **A lone "1" is the hardest glyph on the page.** `read_cell_count`
   correlated the whole badge against rendered whole numbers (`laff_reader`'s
   matcher), which works when the strip's *aspect ratio* carries signal. A "1"
   is a 3×8 bar: it correlates at **0.35-0.37** against every candidate,
   under the floor. So level 2 abstained, vanished from `counts`, and took the
   toon's real fighting level with it.

**Mitigation:**

* **Occupancy travels separately.** `GagStock.unlocked`, filled by the reader
  from `is_cell_unlocked` — a blue-fraction test with a 0.66-0.85 vs ~0 margin,
  which no 6 px digit will ever match. `top_unlocked_level` reads it and falls
  back to `counts` only for hand-built stocks.
* **The badge is read one digit at a time** (`_glyph_columns` +
  `_Atlas.match_digit`), the fix CLAUDE.md has wanted since the "10" case. The
  same "1" scores 0.52. Components are merged on **x-overlap** first, because a
  glyph can break in two — the "5" on both developed-toon captures loses its top
  bar, and the pieces stack vertically, whereas two digits never share a column.
  Measured: 16/16 across the four captures, worst digit 0.51, and a multi-digit
  read reports its *weakest* digit as its confidence.
* **The evidence is the deciding CELL, not the track.** `is_track_low` now asks
  `level_read(track, stock_level_for(track))`. A level-1 count is no evidence at
  all about a toon who fights with level 2, and `track_read` — any cell — let it
  pass as if it were. `unread_tracks` moved to the same question, so
  `preflight`'s warning covers it.
* **`describe()` prints the level even when the count is unknown** (`T2:?`).
  "T1:10" on this toon is how the report started; the dashboard must show which
  level the rule is using the moment the cell lights up.
* **`inherit_unlocked`** at the one seam that swaps stocks: the live loop folds
  `battle_report`'s post-fight bag over the book survey's, and a battle grid
  carries no occupancy map. A freshly unlocked level holding zero can read as
  nothing at all there, so one fight would have undone the fix. Union, not copy
  — a toon can unlock a level at a reward screen, where the battle grid is the
  fresher witness.

**Verification:** `test_gag_stock.UnlockedNotCountedTests` (the level-2 toon,
the unread deciding cell, the battle fold) and
`test_gag_reader.PerDigitMatchingTests` (the split "5" read as one digit, the
lone "1" at 0.52, occupancy surviving a blinded digit reader). The four captures
still read 16/16, and `gag_page_schticker_book`'s THROW level-2 "8" — an
abstention since the reader was written — now reads too.

### Third report, same day: "T2:1 S2:?"

**Symptom:** the same toon, now with the fixes above. The dashboard reads the
level correctly and still will not go to the shop: `T2:1 S2:?` — THROW's level-2
count read, SQUIRT's did not, and with SQUIRT undecided the LOW check cannot
fire, because it needs **both** attack tracks. This is the deciding-cell rule
working exactly as designed and still producing the wrong answer, because the
reader is what is broken.

**Cause:** the first capture of a "1" in the wild
(`reference_ui/gag_page_level2_unlocked.png`, THROW 7/1, SQUIRT 7/1, note
16/20). The two level-2 "1"s are the *same glyph one row apart*, and template
IoU scored them **0.51 and 0.44** against a 0.46 floor. That spread is not the
digits differing — it is the matcher having no opinion. A "1" in this font is a
bare vertical bar: normalise it to a square and it overlaps the rendered
template about as well as it overlaps anything, so its IoU lands in the same
band whatever the pixels do. The floor was sitting inside the "1" distribution,
which makes the read a coin flip per row.

**Mitigation:** stop asking IoU to discriminate a featureless bar. Measured over
all 22 glyphs on the five captures (0, 1, 4, 5, 6, 7, 8): **every "1" is
0.25-0.38 wide over tall; every other digit is 0.62-0.88.** No overlap, a 1.6×
gap. So `NARROW_GLYPH_ASPECT` (0.5) *identifies* the glyph, `match_digit` is
asked only how well it matches that one candidate — the same narrowing
`match_number`'s existing aspect gate does — and it is graded against
`MIN_BAR_CONFIDENCE` (0.30), a sanity floor rather than a discrimination one.
`_Atlas.match_digit` grew an optional `candidates` argument for this; its other
callers are unchanged.

**Verification:** `test_gag_reader.FreshlyUnlockedLevelTests` reads the capture
end to end — both "1"s, `T2:1 S2:1`, no warnings, `evaluate` → GAG_SHOP — and
`test_only_a_one_is_a_bare_bar` re-derives the aspect separation from every
golden, so the constant cannot drift away from its evidence. All **five**
captures now read every count correctly: 20 of 20, none wrong, none abstained.
`test_the_squirt_one_still_scores_under_the_general_floor` pins why the special
case exists, so a future matcher improvement retires it deliberately rather than
leaving it as dead weight.

## FM-34: a hurt toon in the playground keeps teleporting to the playground — MITIGATED 2026-07-29

**Symptom:** reported live. A toon below the laff floor, standing in the
playground, runs the "back to playground" book sequence over and over and never
gets anywhere. Nothing fails, nothing stops, and the run makes no progress.

**Cause:** the laff floor had two enforcers and both answered a low reading with
an *action* rather than with waiting.

* `AnomalyKind.LOW_LAFF` mapped straight to `RESET`. A reset does not heal a
  toon — only time in a playground does — so the chain ran: book teleport →
  park in IDLE → the executor resumes the task from the playground → DRIVING →
  the dial still reads 5 → `LowLaffDetector` re-arms and fires three seconds
  later → book teleport. In a playground it is worse still, because there IS no
  "Back to Playground" button there (FM-31) and the reset detours through
  **Go Home** and the estate to arrive back where the toon was standing.
* `preflight.evaluate` returned `REFUSE`, which `--auto` counts as a failed
  START. Four polite retries inside a minute exhausted the repeat guard and
  stood the whole unattended run down — for a condition that was always going
  to clear on its own.

The detector itself was never wrong: it reported the dial and nothing else.
What was missing was somewhere for "wait" to live.

**Mitigation:** a new recovery state, `RECOVER_LAFF`, and `ttbot/recovery/laff_recovery.py`
behind it (the usual four edits: kind → state, the state constant into
`HANDLER_STATES`, a `DEFAULT_HANDLERS` stub, a registration in the wave-2 seam).

* The handler stands still — keys released, one dial read a second — until the
  toon has healed past `laff_floor + resume_margin` (capped by its maximum, or
  a 15-laff starter toon is asked for 20 it cannot reach), then reports DONE and
  the runner resumes the leg. **No START button and no user**, which is what
  `--auto` needs.
* **Where it waits is the graph key, never the name.** `CurrentArea` calls a
  TTC street "Toontown Central" too, so a name test would wait out a street
  forever. A toon that is demonstrably not in a playground gets ONE escalation
  into the reset chain — the return-to-playground used for the thing it is
  actually good at — and waits on the far side of it. `max_trips` is what makes
  that a step instead of the loop above: the budget is refilled by a real
  recovery (a DONE) or a long quiet gap, never by being re-entered.
* `preflight` gained a `HEAL` verdict (still `may_start == False`) and
  `AutoPilot.note_waiting`, which keeps the list and the pick, rolls back the
  repeat counter and paces its own retry. Its `heal_budget_s` is the honest end
  for the one case nothing here fixes: a toon parked on a STREET between tasks,
  where laff never comes back because nothing drives a parked toon home.
* `live_laff` now takes the NEWEST of every laff source rather than the first,
  and the loop polls the dial while parked in IDLE — the watchdog only reads in
  DRIVING, so a healing toon used to be judged forever on the reading that
  parked it.

**Verification:** `test_laff_recovery` (the wait, the resume threshold and its
cap, the single trip, the budget refill, the end-to-end LOW_LAFF → heal →
resume through a real `MissionRunner` that never enters RESET),
`test_auto_pilot.WaitingForLaffTests`, `test_preflight`,
`test_watchdogs.MappingTests`. Live confirmation pending.

## FM-33: the toon teleports mid-street — the panel re-locks on a row-shift misread — MITIGATED 2026-07-29

**Symptom:** the position jumps hundreds of units with no zone change and the
run keeps driving from the wrong place: the follower re-plans against the new
pose, the gap planner paints walls that are not there, and the leg either
finishes early or the stall watchdog resets a healthy run.

**Cause:** the same OCR row-shift as FM-7 — a failed row in the F1 panel slides
every remaining row up a slot, so the toon's **y** is read as its **x**. FM-7
added `CoordinateSmoother._plausible`, which rejects a sample implying more
than 100 units/s. That check has a hole it cannot see from where it stands:

* its reference is the **previous accepted raw sample**, and
* it **clears that reference** whenever the sample window clears — which is
  exactly what a misread lasting longer than `LOST_AFTER` (0.25 s) causes.

So the sequence is: panel degrades → coordinates go lost → window and reference
are dropped → the next five reads are the misread, with nothing left to be
implausible against → the smoother re-locks on it and publishes it as an
ordinary `ready` fix. Every consumer downstream believes the toon teleported.

There is a second, smaller hole at the other end: through a *short* rejection
the window is still full, so the smoother keeps reporting `ready` while
publishing the **frozen median from before the misread**. The bridge treated
that as a real fix, re-anchoring on a stale pose every tick and restarting its
own runway — so the blind window did not begin until the smoother gave up.

**Mitigation:** the dead-reckoning bridge is the only thing that still knows
where the toon really was, so it now judges the fixes it is handed
(`DeadReckoner._is_teleport`) instead of only standing in when there are none:

* a reported pose further from the **last real fix** than
  `TELEPORT_SLACK_UNITS + TELEPORT_SPEED_UNITS_S * elapsed` (8 units + 3× the
  measured walk speed) is refused, and the estimate stands in;
* a refused fix does **not** re-anchor and does **not** restart the runway, so
  a misread that persists is bridged for `max_seconds` and then wins. That
  expiry is the safety valve: a relocation the bot did not cause is
  indistinguishable from a misread, and three seconds on a stale pose is far
  cheaper than never believing the screen again;
* the anchor is the last real **position**, never the current estimate. The
  model's worst case is a toon wedged on geometry — the estimate runs 60 units
  up the street while the toon has not moved — and measured against the
  estimate the truth coming back would look like a teleport and be refused
  forever. Measured against the anchor it is a toon that went nowhere, which is
  always plausible;
* `CoordinateFix.teleported` carries the smoother's rejection to the bridge, so
  a frozen median is no longer mistaken for a reading (`_bridge` offers it as
  not-ready), and carries both rejections out to telemetry, the `DRIVING |
  DEAD RECKONING 0.4s (TELEPORT)` status and the perf line's `teleports` count.
* `DeadReckoner.reset()` drops the anchor with the pose — a tunnel IS a
  relocation, and judging the new frame against the old one's coordinates would
  refuse every one of them.

**Verification:** unit tests (`test_dead_reckoning.TeleportRejectionTests`,
`PerceptionBridgeTests`, `test_navigate_mission.SpeedGateTests`), plus the raw
OCR of all 17 recordings replayed through the real
`CoordinateSmoother → Perception._bridge → DeadReckoner` chain:

* 255 reckoner refusals over 46 200 ticks, and **all 255 are in DRIVING** — 0
  in ACQUIRING, TRANSITION, ENTERING TUNNEL or BATTLE, which is the split that
  matters, since those are the states where a genuine relocation lives;
* the refused reads are row-shift misreads by inspection (20260722-022934
  t=14116.5: true pose (-91, 104), panel re-locks on (103, -0.5) — the toon's
  y in the x slot; 20260727-020833 t=130180: (-513, 96) vs (95.9, 0.0), same
  shape);
* hold-offs are short — most a single tick, the longest ~1.2 s — and when the
  panel recovered in the 022934 case the estimate was within **3 units** of the
  truth it had been holding.

## FM-33: one noisy pose costs an NPC building its whole indoor drive, silently — MITIGATED 2026-07-29

**Symptom:** in an `indoor1` NPC building the camera switches correctly and then
nothing happens — no interior mission is loaded, the toon never walks to the
NPC, and **the console says nothing at all** about why.

**Root cause, two of them stacked.**

*The decision was made on one frame.* `_step_locating` matched the very first
pose it got a lock on and, on a refusal, parked in `AT_NPC` immediately and
permanently. That is the worst frame in the run to trust: it is the first read
after a zone change AND a camera change. And the margin it has to clear is
tight — `indoor0` and `indoor1` sit **4.19 units apart**, so
`DEFAULT_SPAWN_MARGIN` of 2.0 leaves only **1.10 units** of read error before
the two tie and `match_interior` reports "too close to call". (`indoor2` gets
3.62 units; it is not the problem and never was.) One noisy read inside that
band ended the indoor drive for the whole visit.

Worth noting what this looked like *before* `indoor1` was drivable at all
(FM-32): with only `indoor0`/`indoor2` on offer, an `indoor1` pose is 4.19 from
`indoor0` and 9.23 from `indoor2` — margin cleared, cap cleared — so the old bot
confidently drove the **wrong room**. Enabling `indoor1` is what turned a silent
wrong answer into a visible refusal.

*And a refusal is invisible.* Every give-up route in `indoor_visit` reports its
reason to `describe()` — the dashboard's task-phase row — and to nothing else.
No action is raised, so neither caller printed a line. A bot that stops driving
without saying why is indistinguishable from a bot that has hung, which is
exactly how this was reported.

**Fix** (`ttbot/indoor/indoor_visit.py`):

* **A refused match is retried, not obeyed.** The toon is standing still, so
  asking again next tick is free. A genuinely ambiguous pose stays ambiguous
  and the timeout is what gives up — the same outcome, no longer reachable by
  one bad frame.
* **The timeout gives up softly.** The margin is a *confidence* test, and
  failing it forever is a worse answer than a low-confidence one: a toon whose
  real spawn sits a little off its recorded one is ambiguous on **every** frame
  and would park on the doormat every time. Being wrong is cheap and bounded —
  the toon walks to a spot in the room it is already standing in and stops, with
  the user right there and nothing acked by walking — while refusing is the
  feature not working. So after `locate_timeout_s` the match is re-asked with
  `margin=0.0` and the nearest wins, saying "too close to call ... driving it
  anyway, check me". The **distance cap does not stand down**: nothing within
  `max_distance` means this layout is not graphed, and the nearest of a set that
  does not contain the answer is a different room, not a low-confidence guess.
* **Everything is on the console now.** `IndoorVisit.phase_changed` is set for
  the one tick a phase boundary is crossed and both callers print `describe()`
  on it; the reason carries the read pose and the read count; `_begin_inside`
  names the whole candidate table with its spawns on the way in (an empty one —
  a door with nothing graphed behind it — otherwise looks identical to a panel
  that never read); and `RestockTrip.describe_inside` carries the reason through
  on its give-up branch.

**Not confirmed live, and the instrumentation is the point.** The recorded
spawns look trustworthy — exit → `expected-spawn` is the same `(+1.1, +3.5)`
door-entry vector in all three layouts, so they were all recorded the same way —
which argues the refusal was a marginal read rather than bad data, and the retry
should be enough. The next run says which: look for `executor: indoors --` lines
naming the read pose against the offered spawns. If the pose is consistently
~2 units off `indoor1`'s recorded spawn, the fix is to re-record that node in
Graph Studio, not to loosen the margin further.

**Verified:** `test_indoor_visit.InteriorChoiceTests` — one noisy read no longer
costs the drive, a persistently ambiguous pose drives the nearest after the
timeout and says so, an ungraphed pose still parks, and a panel that never reads
still blames the panel rather than the match.

## FM-32: walking through a door never tells the bot it went anywhere — MITIGATED 2026-07-29

**Symptom:** two, and they look unrelated, which is why they were reported as
two bugs. Both are the first live run of the indoor half.

* **An NPC building / Toon HQ:** the camera switches correctly, then the run
  ends with `Mission complete.` and the process exits — the toon never takes a
  step toward the NPC.
* **The gag shop:** the camera switches correctly, then

  ```
  gag shop: walking in (gagshop)
  Executor loaded mission interior-npc-gagshop: 1 legs.
  Parking in IDLE: toon is in Toontown Central / Playground (ttc) but the
  mission has no leg on that graph -- inject/START a new task.
  gag shop: the trip was interrupted - press START again to retry
  ```

  and the dashboard asks for a START while the toon stands in the shop.

**Root cause, both halves: the door leg is the mission's LAST leg.** A zone
transition moves `CurrentArea` in `MissionRunner._advance`, which reads the
graph off the leg it is advancing *to* — and there isn't one. `_advance` takes
the `next_index >= len(legs)` branch straight into `DONE` and returns before the
area is ever touched. So the runner walks the toon into a building and goes on
believing it is standing on the street outside, which is not a cosmetic lie:

1. The interior mission's one leg runs on `gagshop`/`toonhq`/`indoor*`, and
   `_reconcile_leg_with_area` refuses to plan a mission that has no leg on the
   area the toon is in. It parks in IDLE, correctly and for exactly the reason
   it exists — it was told the toon was in `ttc`. `restock_tick` reads IDLE as
   "a watchdog ate the detour" and cancels it.
2. The executor never got that far because it hit the second defect first.

**The second defect: a hand-back on a stale directive.** `_step_indoor` returned
`ExecutorTick(handled=False)` on the tick it *loaded* an indoor mission, so the
loop would drive it. But the directive for that tick describes the mission just
replaced, and both loads happen on a **terminal** one — the doormat's `DONE`
when the walk to the NPC goes in, the approach mission's `DONE` (parked at the
counter) when the walk out does. An unclaimed `DONE` is how the live loop ends a
run, so it printed `Mission complete.` on the very tick the bot decided to walk.
The WAIT branch beneath it already guarded `state not in (_DONE, _FAILED)` for
this exact reason; the two early returns did not.

The gag shop escaped defect 2 only because the loop `continue`s after its own
`apply_mission` and a live `restock_trip` disables the terminal-state break —
which is why the same bug surfaced as two different symptoms.

**Fix:**

* Adopt the area at the moment it becomes knowable. Which interior this is
  cannot be known when the visit is planned (a street's buildings share a
  handful of layouts) — it comes from the spawn match, so the adopt belongs
  right there, next to the load: `TaskExecutor._adopt_area(indoor.interior)` on
  `APPROACH`, and `runner.adopt_area(restock_trip.interior, ...)` in the loop's
  gag-shop relay. Both are the mirror of the `adopt_area(outside_graph)` that
  already ran on the confirmed exit, and for the identical reason.
* Park the tick that loads an indoor mission (`_parked_inside()`) instead of
  handing it back. Nothing is lost: the loop drives the new mission from the
  next tick, when the directive finally describes it.

**Also fixed, and needed before any of it could run:** `indoor1` was refused as
a candidate layout. Its NPC node had been labelled but left typed `door` (from
being graphed as one), and a graph of only doors has no backbone for
`GraphPlanner` — so a toon that walked into that layout parked for the user.
Retyped as the waypoint it is, plus one stray unlabelled door node at
(-76.3, -73.9), ~70 units outside a room that spans 20, deleted: isolated so it
changed no route, but it stretched the interior's dashboard viewport to four
times the room. `test_graph_io.ShippedInteriorTests.KNOWN_INCOMPLETE` is now
empty — all three NPC layouts drive.

**Verified:** `test_task_executor.IndoorVisitTests` — the walk-in adopts the
interior, the walk-out hands it back, and a new
`test_neither_indoor_load_hands_back_a_terminal_tick` walks the whole doormat →
NPC → doormat sequence asserting every tick is claimed. Three existing tests
asserted `handled=False` on the two load ticks; they encoded the bug and were
inverted. Offline, all four interiors (`gagshop`, `toonhq`, `indoor0/1/2`) plan
both the NPC and the exit route from their recorded spawn. Live re-run pending.

## FM-31: the return-to-playground reset does nothing when the toon is already in the playground — MITIGATED 2026-07-29

**Symptom:** a reset requested while the toon is standing in a playground never
happens. The book opens, the map page comes up, the click goes out, and there is
no blackout — so the handler escalates and the mission FAILS, having moved the
toon nowhere.

**Root cause:** the playground's map page draws **only "Go Home"**. There is
nowhere to go *back* to, so the Back-to-Playground button is not rendered at
all and `BACK_TO_PLAYGROUND_FRAC` lands on empty page. Nothing in the flow
could notice: `BUTTON_BAND_FRAC` is deliberately wide enough to accept either
map layout (it has to be — narrowing it once rejected every in-playground map
page, see BOOK_RESET.md), so "the map page is up" and "the button I am about to
click exists" were the same question, and the answer was always yes.

This is not a corner case. A stall or coords-lost watchdog escalates to RESET,
and a toon wedged *in* the playground is precisely where that happens — the one
place the reset could not fire.

**Fix** (`ttbot/recovery/book_reset.py`): ask the narrower question with a narrower band.
`BACK_BUTTON_BAND_FRAC` covers that button alone (0.575 yellow on a street map
page, **exactly 0.000** in the playground) and `BookState.has_back_to_playground`
gates it at 0.20. When the button is absent, both the tick machine
(`READ` → `GO_HOME` → `HOME_LOAD` → back to `OPEN`) and the blocking
`run_book_reset` detour through **Go Home** first: teleport to the estate, wait
out the loading blackout, re-page the book, then run the ordinary reset from
there — which is also the only version of a reset that actually relocates a toon
already standing in the playground.

Three deliberate asymmetries: the detour is **one-shot** and a second pass with
the button still missing clicks it anyway (a detector wrong somewhere unforeseen
degrades to the old behaviour, not to a refusal); the **pre-detour location
reading is kept**, because the re-read happens at the estate and names no
playground while the first one names where the toon was — which is where the
book returns it, and what the runner localizes against (FM-10); and the zone
load gets its own `zone_load_timeout` / `home_settle` clocks, a teleport being
far slower than a click settling.

**Verified:** `test_book_reset` — real-capture golden on the street and
in-playground map pages, plus a fake game whose Back-to-Playground click is a
no-op in the playground and whose Go Home teleports through a loading blackout
to an estate where the button exists (machine and blocking paths, ordering, the
one-shot guard, and the surviving location reading). Live confirmation pending.

## FM-30: a cog bumps the toon during the book check and the FSM never sees the fight — MITIGATED 2026-07-28

**Symptom:** a cog hunt reaches its tally, the executor opens the Shticker book
to confirm the count against the ToonTasks page, and a cog walks into the toon
while the book is open. The dashboard's panel flips to **BATTLE** — and the bot
does not fight. It sits through the read, and then tries to go back to the
playground through the book: a click sequence the game will not serve
mid-battle, so it lands on Settings (FM-15's ending, reached down a different
path).

**Root cause:** the runner's battle check sat **below** the `panel_blocked`
early return in `MissionRunner.update`. `panel_blocked` means "the bot has its
own book open over the F1 panel" (FM-12 / FM-22): coordinates are unreadable by
design, so the branch rebases every clock that punishes a missing lock, releases
the keys, and returns. Returning is the part that hurt — `_battle_ticks` was
never incremented and `_poll_detectors` never ran, so for the whole multi-second
read the FSM could not enter BATTLE no matter what was on screen. The dashboard
disagreed with it because `battle_active` is `directive.state == BATTLE **or**
battle`, i.e. it shows the raw `is_battle_frame` signal the FSM was ignoring.

Once the read finished and `panel_blocked` dropped, whichever clock was closest
to its limit won — usually `CoordsLostDetector`, whose escalation is a
return-to-playground RESET.

**Fix**, three parts:

1. **`navigate_mission.MissionRunner.update`** counts `_battle_ticks` and
   resolves `battle_confirmed` *above* the `panel_blocked` branch, which now
   only short-circuits when no battle is confirmed. Safe because
   `is_battle_frame` gates on the RED gag panel's colour and aspect — an open
   book is a cream page and cannot produce one — and `battle_confirm_ticks`
   still applies. `BATTLE_ENTRY_STATES` was named for this (ENTERING_TUNNEL is
   excluded, as it always was).
2. **`battle_handler.BattleHandler.request_flee`** + `_FleePolicy`: a caller can
   say "run from this fight, don't win it". It steers a not-yet-built attempt
   and swaps the live policy underneath `_RunTrackingPolicy` for one already
   running, since a fight is normally in flight by the time anyone notices it
   started. The wrapper then reports `ran_away` and the handler's existing
   escalate → RESET chain runs unchanged. Cleared by `enter()`, so it belongs to
   one fight.
3. **`task_executor`**: a BATTLE seen during VERIFY requests the flee and arms
   `_verify_after_reset`. The tally already says the task is done, so winning
   buys a defeat nobody needs and several minutes of clicking — and clicking RUN
   drops the toon in the playground, a better place to re-open the book than the
   spot the cog picked. When the recovery chain parks in IDLE, `_after_reset`
   re-plans as it always did but lands in **VERIFY** instead of RUN: a book that
   agrees acks and the fresh plan never runs, a book that disagrees drops into
   RUN and drives it from the playground. The flag is dropped the moment a fight
   ends anywhere but a reset (the RUN roll can fail and the toon wins where it
   stands), so no later unrelated reset inherits it.

**Not fixed here:** the RESET chain still opens the book and clicks *Back to
Playground* from a playground the successful RUN already delivered the toon to.
That is FM-17, and it stays open — the redundant trip is what establishes the
ground-truth location that seeds `CurrentArea`, so closing it needs a location
source the flee itself can provide.

**Verified:** `test_a_battle_preempts_the_bot_held_book` and
`test_a_held_book_without_a_battle_still_pauses_the_clocks`
(test_navigate_mission), `test_request_flee_makes_a_winnable_fight_run` /
`_mid_fight_swaps_the_live_policy` / `_does_not_outlive_its_fight`
(test_battle_handler), and `test_a_battle_mid_check_asks_to_flee_not_to_fight` /
`test_a_flee_reset_comes_back_to_the_check_not_the_hunt` /
`test_a_fight_won_in_place_does_not_leave_the_flee_flag_armed`
(test_task_executor). Live re-validation pending.

## FM-29: a cog hunt resets itself every turnaround — "2.2 units moved in 45s" while driving perfectly — MITIGATED 2026-07-28

**Symptom:** during a cog hunt the console prints

```
ANOMALY STALLED -> RESET: hard stall: 2.2 units moved in 45s (floor 3)
```

with the toon visibly walking the whole time. The run is then dragged back to
the playground for nothing, and the executor has to resume the hunt from
scratch — a minute of the run per false fire, and it repeats.

**Root cause:** `StallDetector`'s hard threshold measured **net displacement
between the window's endpoints**, and a cog hunt is a `task_missions`
**shuttle** — two legs walking the length of a street in opposite directions,
cycling forever (`shuttle_labels`, `Mission.cycle_from`). Any 45 s window that
straddles a turnaround therefore ends where it began: ~440 units out, ~440
back, `net = 0.0`. The soft threshold was never exposed to this because
`_engaged` already gave it a spread escape; the hard one deliberately had none,
on the reasoning that "a cog standoff that genuinely traps the toon is still a
failure once it lasts this long". True — but a standoff shuffles inside a few
units, which is nothing like a street traverse, and the endpoint metric cannot
tell them apart.

This was reported as a dead-reckoning regression. `ttbot/recovery/watchdogs.py` was not
touched by that commit; what landed alongside it was the task executor driving
**cog-hunt shuttles** as routine work, which is what first pointed a 45 s
window at a turnaround. Dead reckoning is genuinely adjacent, though — a
reckoned pose is barred from the tracker for the *opposite* reason (a wedged
toon reckons forward at 20 units/s and would re-arm the watchdog meant to catch
it), so both fixes come down to the same rule: **the stall detector may only
count evidence that the toon really is or is not getting anywhere.**

**Fix** (`watchdogs.StallDetector`), two independent guards:

1. **A leg change re-bases the tracker.** Arriving at a leg's target is the
   loudest possible statement that the mission is advancing, and it makes the
   pre-arrival samples a finished journey's. Same treatment as `_STALE_GAP_S`,
   from `TickSnapshot.leg_index`, which the snapshot already carried. This is
   what covers the shuttle turnaround itself.
2. **The hard threshold takes a spread escape too**, at `hard_spread_units`
   (30 — about 1.5 s of walking, five times the soft `engaged_spread_units`).
   Distance from the window's origin, not the endpoints, so a toon that walked
   away and came back reads its excursion honestly. This covers the case the
   leg re-base cannot: a homing lock pulling the toon out and back **within**
   one leg, which has no arrival to re-base on.

A standoff at 8 units of spread still fires, unchanged — the existing
`test_hard_stall_fires_regardless_of_cause` was deliberately left passing as
the guard against over-correcting.

**Verified:** `test_hard_stall_survives_a_cog_hunt_shuttle_turnaround`
reproduces the report exactly (the pre-fix detector fires
`hard stall: 0.0 units moved in 45s` on it), plus
`test_hard_stall_still_fires_on_a_cog_standoff` and
`test_leg_change_rebases_the_tracker`. Full unit suite green.

**Live watch:** the hard stall should now be rare enough that one firing is
informative. If it fires on a hunt again it is the real thing — a wedged toon
— which is exactly the unstick work still open at the top of CLAUDE.md.

## FM-28: "Recover 4 Goldfish by: Fishing" reads as a DELIVER, then as a generic cog hunt — MITIGATED 2026-07-28

**Symptom:** `reference_ui/tasks_book/toontasks_1_recover_by_fishing.png` came
back as `DELIVER`. Fishing is not implemented anywhere in the bot, so any
reading that is not a refusal is a wrong one.

**Root cause:** `by:` was not in the label vocabulary. OCR read it cleanly
(`'by'` at 0.999) and `_snap` correctly matched nothing — but the label is a
CLOSED field, so `CompositeReader` fell through to the rendered-line secondary,
which returns the nearest entry whatever the line says, and it answered `to:`.
The same hazard as FM-24, one field over.

Worse than the wrong kind is what a *fixed* label vocabulary alone would have
given: the card is headed RECOVER and laid out exactly like a cog recover, so
`by:` mapping to plain RECOVER makes "Fishing" a cog source, which snaps onto
nothing, which leaves `cog=None` — a **generic hunt**, sending the toon to farm
a street for an item no cog carries.

**Fix:** `vocab.BY_LABEL` + `vocab.ACTIVITIES` (closed, currently just
`Fishing`), and its own kind `RECOVER_ACTIVITY` carrying `Task.activity` and
`supported=False`. `KIND_HEADING` maps it back to the `RECOVER` heading it
prints, so the header still corroborates. `task_resolver` refuses it with the
reason ("recovering by fishing is not supported"), which parks the run on the
dashboard instead of driving anywhere.

**Also fixed here:** the card's bar OCRs as `'O of4 recovered'` — a zero read as
the letter O *and* the space after "of" swallowed. The progress regex rejected
both, so the line fell through to the rendered-line fallback, which guessed
`0 of 1`. A wrong N/M is worse than none: VERIFY trusts the book's numbers over
its own tally. `_PROGRESS_RE` now accepts `O`/`o` as a digit and an absent
space (`test_task_reader.TestProgressPattern`).

**Verified:** reads `RECOVER_ACTIVITY` / item `4 Goldfish` / activity `Fishing`
/ `cog=None` / progress `(0, 4)`, resolves to a refusal naming fishing, and
round-trips through the injection schema. Regression tests:
`test_tasks_book.RecoverByActivityTests`, `test_task_reader.TestLabelKinds`.

## FM-27: a grey cog portrait costs a RECOVER card its "from:" label, and the bot hunts every cog — MITIGATED 2026-07-28

**Symptom (user, 2026-07-28):** on
`reference_ui/tasks_book/toontasks_2_wanted_and_recover.png`, the lower card —
*RECOVER / 5 Adding Machines / from: / Cashbots / Anywhere / 0 of 5 recovered* —
read as `DEFEAT_COG cog='Cashbofs 5 AddingMachine'`, and the bot then targeted
**every** cog on the street instead of Cashbots.

**Evidence:** OCR read every line well (`'Cashbofs'` 0.94, `'5 AddingMachine'`
0.98). But `find_lines` never produced a `from:` line at all, and
`normalize_card` found only **one** icon on the card instead of two.

**Root cause: a desaturated portrait is a hole in its own icon square.**
Icon detection is `(S >= 90) & (V > 60)`, which finds the icon's coloured
backing square. A Cashbot's head is **grey**: measured over the right-hand
icon, median S is 28 and only 44% of the square passes the gate (the working
captures measure 0.62–0.94), so the component failed
`area > 0.45 * w * h` and no icon box was emitted.

Then the cascade. Icon interiors are excluded from text ink *by their boxes* —
with no box, the portrait's dark pixels became ink, and the row-profile bander
merged them with the `from:` label sitting beside them into one 67-row band
(rows 60–127). `_split_band` only emits bands of `BAND_H_MIN..BAND_H_MAX` =
6..60 rows, so the whole band was discarded. No label → no kind → the header
decided `DEFEAT` → a DEFEAT card never groups its icon captions (that branch is
skipped because their target line sits where a caption would) → the item and cog
captions were joined by `_read_wrapped_target` into one cog name → `_dept_of`
found no department → `homing_spec` returned `("any", ())`, which is *every cog*.

**Fix (one line):** `_fill_holes` on the saturation mask before component
analysis. What is saturated is the backing square; the portrait on it is an
enclosed hole and belongs to the icon.

**Verified:** the right-hand icon is found, the `from:` label survives, and the
card reads `RECOVER cog='Cashbot'` → `Punchline Place: defeat 5x Cashbot` with
homing restricted to the eight Cashbot names. All 16 reference cards across
both fixture sets are unchanged. It also confirmed the FM-24 `count_known`
design: this recover card *does* print `0 of 5 recovered`, so it verifies on the
book's own N/M, while the single-item card (no bar) takes the `pending` path.
Regression tests: `test_tasks_book.TwoCardPageTests`.

## FM-26: a DELIVER card is read as a cog hunt for "Professor Wiggle A Goldfish Receipi" — MITIGATED 2026-07-28

**Symptom (user, 2026-07-28):** the card in
`reference_ui/tasks_book/toontasks_1_deliver.png` — *DELIVER / A Goldfish
Receipt / to: / Professor Wiggle / Professor Wiggle's House of Giggles /
Punchline Place / Toontown Central* — came back as
`DEFEAT_COG cog='Professor Wiggle A Goldfish Receipi'`, resolving to "farm
Professor Wiggle A Goldfish Receipi on Punchline Place".

**Evidence:** the OCR read every line perfectly (`DELIVER` 0.999, `to` 0.999,
the building 0.988). Nothing downstream knew the kind existed.

**Root cause, a cascade from one missing word.** `DELIVER` was not in
`vocab.HEADERS`, so there was no template and the heading fell through to
`DEFEAT` (0.416). The icon-band label was read against `from:` / `Return to:`
only, so it could not say otherwise. With the card taken for a DEFEAT, caption
grouping never ran — that branch is skipped for WANTED/DEFEAT precisely because
their target line sits where a caption would — so the two icon captions landed
in `leftover` and `_read_wrapped_target` **joined them into one cog name**, and
the building line, third in `leftover`, was dropped entirely.

**Fix.** `DELIVER` + `TO_LABEL` in the vocabulary, a harvested `deliver.png`
header template, and a `VISIT`-shaped parse branch (item caption left, NPC
right, `claim_building` underneath). `task_resolver` sends `DELIVER` down
`_resolve_visit`: a delivery is a visit carrying something — same door, and
handing the item over is part of the NPC conversation, which is the user's half
either way. `task_missions` / `TaskExecutor` needed no change; a DOOR
destination already plans a VISIT mission and parks inside for the user.

**The kind now comes from the LABEL, not the heading.** The mid-band label names
what the right-hand portrait is *for* (`from:` a cog, `to:` an NPC, `Return to:`
a turn-in), so it identifies the kind outright, and it reads at 0.8–1.0 where
the slab-font headers read at 0.35–0.6. That mattered immediately: a sixth
template made the header matcher *worse*, with DELIVER outscoring DEFEAT on the
DEFEAT fixture 0.411 to 0.405 — a hundredth, on a font that ships only as a
Panda3D `.bam` and so can only be matched as harvested pixels. `classify` now
takes the words the card could actually be: one to corroborate when the label
has settled it, else the three `UNLABELLED_HEADERS`.

**Verified:** all 13 reference cards read the right kind, and the heading in
`raw_lines[0]` now always agrees with it (it did not before: a DELIVER template
won the six-way vote on the COMPLETE and RECOVER book cards). The DELIVER card
resolves to `Punchline Place: enter 'Professor Wiggle's House of Giggles'`.
Regression tests: `test_tasks_book.DeliverCardTests` and the rewritten
`test_task_reader.TestHeaderClassifier`, which pins the six-way limitation as
well as the narrowed question.

## FM-25: a COMPLETE task is unresolvable unless it is handed in at Toon HQ — MITIGATED 2026-07-28

**Symptom (user, 2026-07-28):** a finished task
(`reference_ui/tasks_book/toontasks_1_complete_at_building.png`) read
correctly — kind `COMPLETE`, NPC `Sharky Jones` — and then resolved to
**unresolved: COMPLETE task: the card names nowhere to turn it in**. Only the
COMPLETE cards saying `Toon HQ` had ever worked.

**Evidence:** every line was on the Task. `raw_lines` held
`['COMPLETE', 'Return to:', 'A Goldfish Receipi', 'Sharky Jone',
'14 Karat Goldfish', 'Loopy Lane', 'Toontown Central']`, and the location came
back `street='Loopy Lane', playground='Toontown Central', building=None`. The
building name was read off the card and then dropped on the floor.

**Root cause:** `parse_card` claims the body lines above the recognised
locations as the building name **in the VISIT branch only**. On a COMPLETE card
those lines fell through to the trailing "unclaimed lines: keep raw" loop, which
only applies *locations* — so `14 Karat Goldfish` matched nothing and vanished.
`_resolve_complete` then saw a card with no building and no `toon_hq` and
correctly reported that the card named nowhere. The resolver had handled the
named-building shape since it was written (it routes it through `_resolve_visit`
exactly like a visit); it was simply never fed one.

**Fix:** the leftover-lines→building block is now a local `claim_building()`
shared by VISIT and COMPLETE. Plus a fallback in `_resolve_complete`: a building
that matches no door no longer costs a card the HQ Officer it *also* names —
Toon HQ is tried before giving up.

**Verified:** the card resolves to `Loopy Lane: enter '14 Karat Goldfish'
(node 45)` and plans a drivable door mission; the Toon HQ card
(`toontasks_1_complete.png`) is unchanged. Regression tests:
`test_tasks_book.CompletedAtANamedBuildingTests` and two resolver tests for the
unmatched-building fallback.

## FM-24: "Recover <item> from: The Cogs" reads as a hunt for Big Wigs — MITIGATED 2026-07-28

**Symptom (user, 2026-07-28):** the card in
`reference_ui/tasks_book/toontasks_1_recover.png` — *RECOVER / A Goldfish
Receipt / from: The Cogs / Anywhere* — came back as
`RECOVER cog='Big Wig'`, i.e. a hunt for one specific level-8 Bossbot.

**Evidence:** the OCR was fine (`'The Cog'` at 0.91 confidence — the plural's
`s` is clipped by the caption's baseline). The damage was downstream: the card's
`from:` caption was read against `COG_PLURALS + COG_NAMES`, a 64-entry
vocabulary of *specific suits* with no way to say "any cog". The snap missed
(cutoff 72), so `CompositeReader` fell through to the rendered-line secondary —
which returns the NEAREST vocabulary entry whatever the line says — and it
answered `Big Wigs` at 0.57.

**Root cause, two halves.** (1) The vocabulary could not express the source.
A RECOVER card's holder is the WANTED target language — specific suit,
department, generic, level-gated — plus the definite article the game prints on
the generic and department forms (`The Cogs`, `The Sellbots`) and never on a
specific one (`Legal Eagles`, see `key_from_legal_eagle.webp`). (2) Nothing
stopped the reader **inventing** one. A guessed suit name is far worse than no
name: it picks the street by that suit's department and arms homing on that one
name, so the toon walks past every cog the item actually drops from. Same
lesson as FM-14, one field over.

**Fix:** `task_vocab.cog_source_candidates()` (the target language + articled
forms) and `task_reader._parse_cog_source()`, which strips the article — except
on the two suits whose NAME starts with one — and runs the rest through
`_parse_target`, so generic / department / level-gated / specific all land in
the fields the resolver already reads. The field is now set **only** on an
`ocr+snap`; anything else leaves `cog` unset and flags it in `raw_fields`, which
degrades to a generic hunt instead of a wrong specific one.

**Second half — the task could never end.** A RECOVER card prints no count (the
item drops at random), so `CogSpec.count` was None, `defeat_count` fell back to
1, and the executor acked the task after the first won fight whatever dropped.
The book cannot help with an N/M either: a recover card has no progress bar, and
a finished task is not ticked but **REPLACED** by its turn-in card. So the plan
now carries `count_known=False` — the tally may never ack on its own,
`defeat_count=1` exists only to bring every won fight back to the book — and
`ProgressReading` carries the coarser `pending`: is the task's card still on the
page (`navigate_mission.task_on_page`)? Gone means done. Still there means keep
hunting, for free. Unreadable means keep hunting *and* spend a verify round, so
a reader that never works parks the run instead of acking blind. An EMPTY read
is "cannot tell", never "gone" — `read_tasks_via_book` returns `[]` both for a
toon with no tasks and for a page it never reached.

**Verified:** the card reads `RECOVER cog='Cogs'` / item raw / Anywhere and
resolves to a generic hunt with the homing spec `("any", ())`. Regression tests:
`test_tasks_book.GenericRecoverCardTests`, `test_task_reader.TestParseCogSource`,
`test_task_executor.CountlessHuntTests`,
`test_navigate_mission.TaskOnPageTests`. **Live run still pending** — the
card-gone verification has only been exercised against fakes.

## FM-23: routing to a Loopy Lane door straight-lines across the street from the wrong end — MITIGATED 2026-07-28

**Symptom (user, 2026-07-28):** a mission targeting `14 Karat Goldfish` on
`loopylane` aimed at the door from far too early — the route left the street
backbone at node 5 and drew one 278-unit segment to the doormat, across every
turn the toon still had to walk.

**Evidence:** `GraphPlanner.plan((-57.9, 94.3), target_id=45)` returned

```
__route_start__ -> 1 -> 2 -> 3 -> 4 -> 5 -> __door_attach__ (= node 5's own position) -> 45
```

The attachment node landed *on top of node 5*, 278 units from the door, instead
of on the corridor beside it.

**Root cause: a degenerate corridor claims to contain the whole world.**
`loopylane` carries a stray self-loop, `{"start": 5, "end": 5, "distance": 0.0}`
— a graph-editor accident, harmless to routing itself and therefore never
noticed. `_attach_target_door` ranks candidate corridors by
`(not contains, gap)`, containment first, so that "the corridor whose area
contains the door" always beats a merely-near one. For the self-loop,
`corridor_area(pos5, pos5, …)` builds a zero-length `CorridorArea`, whose
`measure()` returns `(0.0, 0.0)` for **every** point (the `length <= 0` guard in
`_segment_measurement` short-circuits before projecting), and `contains()` then
tests `0 <= 0 <= 0` and `-20 <= 0 <= 20` — True, for any point on the map. The
degenerate edge therefore contained the door, sorted ahead of the genuinely
nearest corridor (14→15, gap 26.5), and won.

`project_to_segment` on the same edge returns `t = 0.0`, so the attachment
landed exactly on node 5 and the final-approach edge became the 278-unit
straight line the user saw. Note the split also collapses: `remove_edge(5, 5)`
followed by `add_edge(5, ATTACH)` and `add_edge(ATTACH, 5)` is one undirected
edge written twice.

**Fix (three parts, `ttbot/navigation/navigation.py` + `graphs.json`):**
- `CorridorArea.contains` returns False when `length <= 0`. A zero-length
  corridor is a point, not a rectangle; it contains nothing. This is the actual
  defect — the ranking was right, the predicate lied to it.
- `_attach_target_door` and `plan`'s start projection both skip zero-length
  edges. There is nothing to splice a node onto along a point, `t` is
  meaningless there, and splitting a self-loop mangles the graph as above.
- The stray `5–5` edge is deleted from `loopylane` (and `loopylane_old`).

Either half of the fix alone is sufficient for this street; both are in because
the data fix does not generalise (any editor session can author another
self-loop) and the code fix does not tidy the graph.

**Verified:** the route now runs the full backbone
`… -> 13 -> 14 -> __door_attach__ (-584.7, 34.6) -> 45`, attaching perpendicular
to corridor 14→15 and walking the last 26.5 units into the door; the offline
follower sim drives it to arrival in 707 steps. Re-injecting the self-loop
in-memory no longer changes the route. Regression tests:
`VirtualDoorAttachmentTests.test_degenerate_edge_does_not_capture_the_door_attachment`
and `.test_degenerate_corridor_contains_nothing`.

## FM-22: a finished task restarts itself, then the run dies printing "Stopped." — MITIGATED 2026-07-28

**Symptom (user, 2026-07-27):** after a task completes the bot reads the task
page, then runs the *entire* INIT sequence (reading the task page a second
time), and some time later the console prints a bare `Stopped.` and the
dashboard stops responding.

**Evidence:** recording `20260727-020833` (a `--task-mission` Bloodsucker hunt
on Loopy Lane). The state trace shows the completion three times over:

```
row 5852  ACQUIRING  | hunting 2/2 Bloodsucker      <- believed complete
row 5853  IDLE       | IDLE - WAITING TO START      <- exactly ONE tick
row 5854  ACQUIRING  | LEG 1/2 loopylane ...        <- the same task, restarted
```

and then from row 15890 an unbroken `FAILED ("no coordinate lock within 15s")
→ ACQUIRING → FAILED` oscillation, ten times, before the telemetry stops
mid-tick with no terminal record.

**Three independent bugs, in the order they fire.**

1. **The acked task was resurrected.** `TaskExecutor._activate` took its task
   from `runner.current_task`, which deliberately *outlives* the ack — it is the
   runner's display/queue slot, and the gag-shop `hold` depends on that
   (ttbot/tasks/task_executor.py's `hold` docstring). Nothing marked it consumed, so with
   `auto_start` on (the `--task-mission` flag) the executor re-planned the
   just-acked task one tick after parking. The same path made `_park_failed`
   pointless: park, re-activate, fail, forever.
2. **The after-a-task survey blinded the runner.** `task_finished` starts the
   book survey on `init_runner`; because of (1) the runner was back in
   ACQUIRING a tick later, so the Shticker book covered the F1 panel while the
   FSM was driving. The `panel_blocked` guard that exists for exactly this
   listed only `progress_reader` and `gag_reread` — `init_runner` was missing.
   So the runner failed the mission every 15 s on coordinates the bot itself
   was hiding, which is FM-12's lesson re-learned through a third reader.
3. **The crash was mute.** `stop_reason` starts as `"Stopped."` and every
   `break` overwrites it, so that string on the console *means* an exception
   escaped the loop — but the `finally` printed it, held the dashboard 15 s
   with a dead loop behind it (the "unresponsive" window), and only then did the
   interpreter get to print the traceback. A crash was indistinguishable from a
   clean shutdown followed by a frozen window.

**Fix (landed).**

- `TaskExecutor._done_with` records the task the executor has acked or given up
  on, and `_activate` refuses it. Per-task, not a latch: `auto_next` still
  chains into a *different* queued task, and a deliberate re-run still works
  because the dashboard's START goes through `offer_plan`, which `_activate`
  honours first.
- `init_runner.busy` joined the `panel_blocked` term.
- The loop grew an `except Exception` that prints the traceback *first*, names
  itself `CRASHED: <exception>` on the console and in the dashboard, and exits
  non-zero.

**And the survey it runs is now the right size.** A finished task genuinely
needs a fresh task LIST — an NPC replaces the card rather than ticking it, so
nothing else is honest — but it does not need the map or gag pages. The toon
has not moved while parked (and an INIT-sourced area would *overwrite* a zone
transition observed during the task, which is strictly worse information), and
gag stock is folded in from each fight's `BattleReport` as it ends. So
`start_task_refresh` re-reads the ToonTasks page only, and `apply_task_refresh`
is allowed to touch the picker and nothing else. `run_init` gained
`known_playground_graph`/`known_playground_name` for it: a survey that read no
map page must still be able to offer the Toon HQ pickup, which is the only
option a toon whose last task just finished may have left.

**Verified:** `test_task_executor.FinishedTaskStaysFinishedTests` (5 tests —
completion, parked failure, START re-run, auto_next chaining) fails without the
`_done_with` guard and passes with it; `test_bot_init` covers the tasks-only
survey still offering Toon HQ and a real location still winning. (2) and (3)
live in `main()`, which has no test harness — they need a live run to confirm,
and (3) is what will name the fourth bug if one is still there.

## FM-21: an off-graph position ended the run outright — MITIGATED 2026-07-27

**Symptom (user, 2026-07-27):** the planner reports the toon is too far from
the navigation graph and the run stops with `MISSION FAILED ... cannot plan`.
No recovery was attempted, and the process exited.

**Mechanism — the failure was on the wrong side of the integration seam.**
`GraphPlanner.plan` raises when the start position is further from every edge
than `maximum_start_distance` (45 units). That call lived in `main()`'s tick
body, *after* `runner.update()` had already returned, and its `except
ValueError` set `stop_reason` and `break`-ed the loop. So:

- no detector could see it (detectors are polled inside `update()`),
- there was no `AnomalyKind` for it and no state to map one to,
- and the `break` ignored the `executor_handled` / `restock_trip` guards that
  the *other* terminal path (`directive.failure`) carries — so a plan refusal
  during a gag-shop restock trip killed the process, which is the exact M5
  failure those guards exist to prevent.

**Why it deserves a recovery at all.** There are two ways to be off-graph and
they want opposite responses. Either the coordinate was **misread** — the F1
panel is OCR'd and a squished info bubble produces confident, steady, wrong
numbers (FM-6; the ~440-unit jump in recording 20260722-042637) — in which case
nothing is wrong with the toon and moving it slightly is enough. Or the toon
**really is** somewhere the graph does not cover, and the honest answer is the
universal one: go back to the playground.

**Fix (landed).** The refusal is reified as `mission_contracts.PlanFailure`,
reported on `Observation`/`TickSnapshot`, and mapped
`AnomalyKind.PLAN_FAILED → RECOVER_LOCALIZATION`.
`localization_recovery.LocalizationRecovery` spends the cheap test first: it
wiggles (the FM-3 forward-pulse-plus-sweep, now a shared primitive rather than
a re-derivation), returns DONE, and lets the runner's ordinary
ACQUIRING → re-lock → re-plan decide whether it worked. Being *re-entered* is
the failure signal, so the handler counts attempts and escalates to the RESET
chain after two. `navigation.OffGraphError` (a `ValueError` subclass, so every
existing caller is unaffected) carries the distance/limit so the detector can
tell an off-graph refusal from "no route to target" — the latter is a
graph/mission bug that wiggling cannot fix, so it is deliberately NOT claimed
and still fails immediately.

**Preserved behaviour.** With no detector registered
(`--no-localization-recovery`) MissionRunner fails the mission with the
identical message, one tick later. The plan attempt no longer `break`s, so the
restock-trip guard bug above is gone as a side effect.

**Verified:** `tests/test_localization_recovery.py` (24 tests) covers the error type,
the shared wiggle primitives, unclaimed-failure-still-fails, detector routing,
the attempt budget and its reset, and the end-to-end runner path;
`tests/test_drive_tick.py` covers the refusal being data rather than an exception.
Not yet seen live.

**Mostly does not arise on the default path (2026-08-06).** The 45-unit refusal
is `GraphPlanner`'s, and a flow field is defined on **every walkable cell**, so
there is no "too far from the graph" to be. A pose the field cannot reach is
snapped instead (`nearest_walkable`, 30-unit radius) and only a snap that also
fails drops the leg back to the graph. `tools/evaluate_field_nav` reports the
old planner's refusal rate over the same door-to-tunnel pairs and it is 0% on
all four TTC zones today, so this is not the win it would have been in July —
but the recovery stays, because `--nav graph`, interiors and any unextracted
zone still plan on the graph, and a genuinely misread coordinate (FM-6) is
still what the wiggle is for.

## FM-20: nothing confirms WHICH cog was fought — every battle counts toward the task — PARTLY FIXED 2026-07-27 (level yes, name not yet)

**Symptom (user, 2026-07-27):** a cog hunt banks a defeat for any battle that
ends, including fights the bot did not choose — a joined battle (FM-15), a cog
bumped by accident on the way somewhere, a wrong-level cog homed into (FM-18).
The tally is therefore a count of *fights*, not of *the task's* cogs.

**Mechanism — the count is a state transition, not an observation.**
`task_executor._step_run` (`ttbot/tasks/task_executor.py:379`) increments `self.defeats` on
every `BATTLE -> ACQUIRING` edge while the plan kind is `COG`. Nothing between
those two states reads the cog's name or level. The VERIFY phase does catch the
*consequence* — it reads the ToonTasks page and lets the book's N/M override the
bot's own count — but that is an after-the-fact correction that costs a book
open and a return to hunting, and it cannot tell the bot *why* it disagreed.

**The fix the user wants (nothing landed): read the cog's info panel in the
battle, before committing.** Clicking a cog in a battle opens the top-right
info panel with its **name, level and department**, and that panel is already
readable: `combat_vision.read_cog_info_panel` (`ttbot/combat/combat_vision.py:1446`) snaps the
name and department to the closed `task_vocab` vocabulary by whole-word template
match in the suit font, and reads "Level: N" — TTR-verified against
`reference_ui/combat/` (COMBAT.md "Calibration provenance"). This is a
*fundamentally better* identity source than the nametag classifier the homing
path uses: rendered UI text at full size instead of a 30 px world-space tag, so
it does not sit at the noise floor the way `nametag_classifier`'s level digits do
(NAMETAG_YOLO.md).

**What landed 2026-07-27 — the channel, and the level half of the identity.**
Piece 3 below is done and piece 1 is what remains. Every resolved fight now
publishes a structured `battle_report.BattleReport` on
`BattleHandler.last_battle_report` (`ttbot/combat/battle_report.py`, a pure module: stdlib +
`gag_stock`, everything else duck-typed, so the seam unit-tests with no cv2 and
no game). It carries the levels the cog plates read — which cost nothing, the
plates are parsed every CHOOSING frame — plus a `cog_names` tuple that is
present in the shape and always `None` until the click below exists.
`task_executor._defeat_counts` asks `battle_report.hunt_verdict` whether the
fight satisfies the plan's own `HomeTarget`, and a battle whose cog was **read**
below the task's `min_level` no longer increments the tally. So the "defeat N
level 3+ Cogs" case — the one the user raised — is closed.

Direction of the seam matters and is deliberate: **combat reports, the caller
judges.** `BattleHandler` stays task-agnostic (and stdlib-only at import, which
is what keeps it testable without a GPU); the executor owns the judgment,
because the task's vocabulary and the classifier's are different vocabularies —
the same distinction `task_resolver.homing_spec` exists for (FM-14).

The verdict is **lenient in the same asymmetric way as the homing lock**
(FM-18): only evidence actually READ may reject. An unread plate counts, a
missing report counts (`--no-battle`, a stub handler, any fake), and a
multi-cog roster counts if *any* of its cogs satisfies the spec. Being strict
would stall a hunt on an OCR hiccup, and the VERIFY phase is still there to
catch a systematic overcount by trusting the book's N/M.

Not addressed by this: a battle the bot did not choose still counts if its cog
happens to pass the level floor (a joined fight, FM-15), and nothing checks the
cog's *name*. Both need the click.

**Verified:** `tests/test_battle_report.py` (27 tests: the report, the verdict's
lenient and rejecting cases, the gag reader), `tests/test_task_executor.py`
`DefeatIdentityTests` (7 tests: the floor reaching the gate, a low cog never
reaching the requirement, no-handler fallback), `tests/test_battle_handler.py`
`BattleReportPublicationTests` (publication once per fight, incl. the
exit-retry). Not yet seen live.

One piece is missing (and one is now moot):

1. **The click that opens it.** `combat_actions.click_cog_target`
   (`ttbot/combat/combat_actions.py:211`) assumes clicking the status plate selects a cog and
   is a clearly-marked UNVERIFIED stub — the same missing capture that blocks
   multi-cog fighting (COMBAT.md TODO 1). Whether the plate click, the cog model
   click, or the nametag click is what raises the panel needs one live capture to
   settle. Note `read_cog_info_panel` also has a **close button** in its region
   map, so the panel can be opened and dismissed without disturbing the round.
2. **A place in the battle loop to do it.** Naturally at the start of the first
   CHOOSING phase, before any gag click: identity is only useful while the fight
   can still be abandoned via RUN.
3. ~~**A channel to the task handler.**~~ **DONE 2026-07-27** — see above.
   `BattleReport` is the structured result and `hunt_verdict` the judgment;
   landing the click means filling `cog_names` and nothing at the call sites
   changes. The remaining upside of the click is the *deliberate* mismatch:
   with a name read at the first CHOOSING phase the bot could RUN instead of
   spending gags on a cog that was never going to count.

Related: FM-18 (homing into a wrong-level cog) is the *upstream* half of the same
problem — this panel read is what would catch it at the last possible moment, and
is the answer to the residual FM-18 leaves open (a cog whose level was never
read at all).

## FM-19: a door's forward-block leaves the toon standing still — FIXED 2026-07-28

**Symptom (user, 2026-07-27):** when forward is blocked by a **door**, the toon
stops and stays stopped. When forward is blocked by a **cog** it turns and
carries on, which is what the door case should do too.

**Mechanism — "forward is vetoed" and "hold a turn" are two different flags, and
only the second guarantees a key.** The gap planner distinguishes
`blocked` (no admissible gap anywhere) from `forward_blocked` (the DEAD-AHEAD bin
is painted by a veto source — blocking cog, corridor wall, or door). Both clear
`forward_allowed`, but only `blocked` sets `hold_turn`
(`ttbot/navigation/cog_avoidance.py:915`-`932`). In `street_runtime.apply_heading_bias`
(`ttbot/mission/street_runtime.py:129`-`137`) the turn keys for a merely `forward_blocked` tick
come from the deadband alone:

```
forward = forward_allowed and |error| <= stop_to_turn_angle   # False
left    = error >  steering_deadband   # 7.0
right   = error < -steering_deadband
```

so if the chosen bearing lands **inside ±7°** the tick emits *no key at all* —
forward vetoed, neither turn armed — and since nothing moves, the next tick is
identical. That is the freeze. A cog rarely produces it because a cog wedge
widens with proximity (`cog_wedge_base_degrees` 8 → +22 point-blank), which
pushes the nearest free gap well past the deadband; a **door** wedge is narrow
and close-range (`door_wedge_max_distance` 13 units), so the free gap beside it
routinely sits at 3-6° and the bot vetoes forward while commanding nothing.

**A second, independent path to the same freeze.** `door_avoidance.apply_door_guard`
runs LAST and, outside the inner radius, only *drops* keys: `veto_left` /
`veto_right` remove a turn toward a coned door and the function "never ADDS
forward or re-enables anything the cog layer vetoed" (`ttbot/navigation/door_avoidance.py:465`-`479`).
So when the planner has already vetoed forward and the guard vetoes the very turn
the planner chose, every key is off again — this time with a perfectly large
bias. Only the inner-radius `block_forward` branch substitutes a definite
away-turn.

**Fix (landed 2026-07-28, offline-validated).** *Forward vetoed* now implies a
definite rotation, exactly as *no gap at all* already did. FM-4 established the
invariant "a blocked tick never releases every key" and pinned it for `blocked`;
it was simply never extended to `forward_blocked`. Both seams now carry it:

- `street_runtime.apply_heading_bias`: with `forward_allowed` False and neither
  turn key surviving the deadband, `forced_turn_direction` holds a rotation
  toward the sign of the chosen bearing — the wedge is painted relative to the
  FACING, so rotating toward the free gap is what moves the veto off dead-ahead —
  falling back to `away_direction` and finally to LEFT, since a bearing of
  exactly 0 with no commitment may still not emit zero keys.
- `door_avoidance.apply_door_guard`: when a veto removes the last surviving key
  while forward is already False, the guard commands
  `DoorGuardState.escape_direction` (the block's own `away_direction` while
  latched, else away from the nearest door on a vetoed side — rotating away is
  what carries it out of the approach cone). That turn may point at a cog the
  gap planner was steering away from, and that is the accepted trade: rotating in
  place cannot walk into a cog, whereas a door is irreversible and a frozen toon
  is a lost run. **Forward is still never granted** — FM-8, untouched.

**Which path it actually was.** A sweep of every forward-vetoed single-door
geometry (door bearing -60..+60 by 1°, distance 4-12.9 units, nine route pulls;
3960 vetoed ticks) says the freeze is entirely the SECOND path: **116 key-free
ticks, every one of them with a large bias** (e.g. a planner target of -44.8°),
none from the deadband. The mechanism is the pair of reference frames — the
planner picks the free gap on the door's own side because that is where the route
pull points, and the guard's ±60° cone is far wider than the ~26-31° door wedge,
so it vetoes exactly that turn. The deadband story above is real in principle but
was **not reachable from a lone door**: a wedge wide enough to cover dead ahead
pushes the gap edge past 7° on its own. 0 key-free ticks after the fix.

Pinned by `test_navigate_street.HeadingBiasTests` (the whole deadband band ×
every away-side commitment: forward vetoed ⇒ exactly one turn key) and
`test_door_avoidance.KeyFreeTickTests` (the veto of a last key, an already
key-free command, both sides vetoed, and that no branch grants forward).

## FM-18: homing locks before the level is ever read, and never re-checks — MITIGATED

**Symptom (user, live 2026-07-27):** on a hunt that needs level 3+ cogs, the bot
detects a **level 2** cog and homes into it anyway.

**Mechanism — the lock is taken leniently and then treated as final.** Two
correct-in-isolation pieces:

1. *The level arrives late, by design.* `CogIdentityLog` classifies a track once
   when it first appears and re-reads it only after the tag has grown 25%
   (`growth_reclassify`), while `nametag_classifier` skips the level pass
   entirely on tags under `min_level_height` (30 px). A cog first seen down the
   street is therefore read as `name=…, level=None`, and its real level lands
   several seconds later, as the toon closes on it.
2. *The lenient level rule (FM-14's fix) then admits it.* `_spec_match` rejects a
   level only when one was actually READ and is below the floor — an unread level
   is a maybe. That is deliberate and still correct: requiring a positive read is
   what made level-gated hunts never lock at all.

The bug is the seam. `_update_home_lock` re-validated the lock only for
*presence* — "is the locked track still live?" — and never re-ran `_spec_match`
against it. So the ordinary sequence is: lock at distance on `level=None`
(legitimately), read the level at close range, get a 2, and **keep walking into
it** because nothing ever asks the question again. `home_streak` resetting to 0
does not help: streaks gate *acquiring* a lock, not keeping one. The `_spec_confirmed`
ranking does not help either — it only runs at lock time, when nothing is
confirmed yet.

**Fix (landed 2026-07-27, offline-validated).** `_update_home_lock` now re-checks
the spec against the locked track every frame and releases the lock the moment
the track *contradicts* it — a level read below the floor, or a name read outside
the allow-list. The release is immediate, with no flicker tolerance, because this
is **new information rather than a missing frame** (the `home_unlock_frames`
grace period continues to cover the missing-frame case). The search for a fresh
candidate then runs in the same frame, so a hunt with a second, matching cog on
screen transfers to it instead of stalling. Leniency is untouched in the other
direction: an identity that goes back to unread contradicts nothing and keeps its
lock, which is what stops this from re-opening FM-14.

**Verified:** four new `test_cog_avoidance.HomingTests` — late low level releases
the lock and cannot re-lock (the streak restarted) and avoidance resumes; a late
out-of-allow-list name releases it; an identity regressing to unread does NOT;
and a contradicted lock hands over to the matching cog on the other side of the
screen. Suite: 1196 tests, the same 4 unrelated failures (a WIP test module, and
graph assertions against a locally-edited graphs.json).

**Residual — this fixes the late read, not the absent one.** A cog whose level is
*never* read still passes the floor leniently and still gets homed into. That is
the deliberate FM-14 trade (a wasted fight is cheaper than a hunt that never
starts), and the honest cure is not on the nametag path at all: it is FM-20's
in-battle info-panel read, which sees the level as rendered UI text and can RUN
from a mismatch before a gag is spent.

## FM-17: a successful RUN from a battle still walks all the way back to the playground — OPEN

**Symptom (user, live 2026-07-27):** the bot clicks **Run** in a battle and the
run succeeds — yet it does not update its graph, and it then goes through the
whole "Back to Playground" sequence anyway, as if the fight had never been
resolved.

**Mechanism — the run-away path is hardcoded to escalate, on a premise that is
wrong for TTR.** `BattleHandler.advance` (`ttbot/combat/battle_handler.py:520`):

```python
if ran_away:
    # Ran to the playground (multi-cog policy or the live-timeout last
    # resort): the street leg is invalid; escalate so the RESET chain
    # parks safely in IDLE (see module docstring).
    return HandlerResult.escalate(...)
```

Running from a street battle in Toontown does **not** move the toon to the
playground — it leaves it standing on the same street, a few units from where the
fight started, in the same coordinate frame, on the same graph. The comment's
premise is the bug: because the code believes the leg is invalid, a *successful*
run is escalated into `RESET`, which opens the book and clicks Back to
Playground. Only when THAT completes does anything update the area/graph
(`HandlerResult.reset_graph` / `reset_area` → `CurrentArea`, FM-10) — which is
why the graph looks stale in the meantime: **nothing on the run-away path updates
it, because nothing needs to.** The toon never left.

The cost is not cosmetic. `ThrowSquirtPolicy` RUNs from every 2+-cog battle, so
on a busy street this is the common exit; each one now costs a book reset, a
teleport, and the executor's resume-from-playground — minutes — instead of "turn
around and keep hunting". It also routes a perfectly healthy situation through
the RESET machinery that FM-15 shows is the dangerous one.

**Fix direction (nothing landed):** treat a *confirmed* run-away as an ordinary
resumption. The exit condition is already available and already trusted — the
coordinate probe (`_exit_confirmed`, FM-11: the F1 panel is readable only while
roaming, 0 of 656 battle frames read a position) — so a run that resolves with
readable coordinates should return `HandlerResult.done(...)` and let ACQUIRING
re-lock and re-plan on the **current** graph, exactly as a won battle does.

Two guards worth keeping:

- Escalate only when the run cannot be confirmed (still in the battle UI, or no
  coordinates) — that is the case the current code is accidentally right about.
- If a run ever DOES change zone, the bot has no sensor for it: `CurrentArea`
  would still say the street and planning would land the FM-10 shape (a position
  hundreds of units off the graph → MISSION FAILED). Gating the `done` path on
  the fresh position actually being near the active graph keeps the safe failure
  and needs no new perception.

Note the interaction with FM-20: a run-away must NOT count toward a cog hunt, and
today the `BATTLE -> ACQUIRING` edge is exactly what increments the tally — so
resuming instead of escalating makes the miscount reachable on a path that
currently avoids it by accident. The two want landing together.

**Update 2026-07-27 — the missing mechanism now exists; the policy change does
not.** `HandlerResult.done(reset_graph=, reset_area=)` used to be consulted only
on a RESET→DONE, so a non-RESET handler had no way to report "recovered, but
somewhere else": its only options were DONE (resume in a frame the toon may have
left) or ESCALATE (the full book reset this FM is about). It is now honoured in
every handler state — a non-RESET DONE records the area as ground truth and lets
ACQUIRING's leg/area reconciliation follow it (INTEGRATION.md §2).

`battle_handler` was deliberately NOT changed. Flipping the run-away path to
`done()` is a live behaviour change entangled with FM-20's tally, exactly as the
paragraph above says, and it wants a live session to confirm the run leaves the
toon on the same street. The seam is no longer the blocker; the policy call is.

## FM-16: TTR camera shifts when a joined battle ends before the toon gets in — MITIGATED 2026-08-04

**Symptom (user, 2026-07-27):** the toon is queued to join a battle already in
progress and **the battle ends before it can enter**. The game leaves the camera
in a shifted position. This is a **bug in Toontown Rewritten, not in the bot** —
a human player hits it too.

**The recovery is a double-tap forward (sprint).** Sprinting resets the camera;
nothing else the player does fixes it. Any bot-side handling has to reproduce
that specific input: **two forward presses in quick succession**, not a held
forward and not the existing pulse.

**Why the bot cares.** A shifted camera is the FM-3 family: the F1 coordinate
bubble is attached to the toon in 3D, so moving the camera moves and rescales it
out of the fixed OCR ROI — coordinates are lost, and they stay lost until the
camera is fixed, because driving normally does not fix it. The existing
wiggle-forward recovery (`WIGGLE_ON_S` 0.4 on / `WIGGLE_OFF_S` 0.8 off) presses
forward in single long pulses spaced 0.8 s apart, which is **not** a sprint
double-tap — so today's recovery for lost coordinates cannot clear this state,
and the run walks the escalation ladder to a book reset instead.

Note the ordering with FM-15: this is the *other* outcome of the same joined-
battle situation. FM-15 is "the battle starts and the bot doesn't notice"; this
is "the battle never starts and the camera breaks". A longer unexplained-
coords-lost timeout (FM-15's first fix) is correct for both, but only buys time
here — the camera needs the sprint.

**Fix direction (nothing landed):** add a sprint gesture (two forward taps
~100 ms apart, tunable) to the coordinate-loss recovery ladder, tried once
before the wiggle escalates further. Cheap, safe when the camera is fine, and it
is the only known cure for this state. Wants a live capture of a shifted-camera
frame first — nothing in `reference_ui/` or the recordings shows one, so the
ROI displacement is currently only described, not measured.

---

### Reproduced, measured and fixed — live 2026-08-04

**The capture the entry was waiting for.** `recordings/20260804-180412-flight`
is 489 frames of a run driven entirely in the shifted state, and the toon's
own game session had hit the joined-battle glitch beforehand. The displacement
is no longer "described": the coordinate bubble's white paper measures

| camera | commonest bubble box (x, y, w, h) | frames |
| --- | --- | --- |
| normal (`recordings/20260804-180248-flight`) | **(408, 58, 186, 182)** | 28 of 68 |
| shifted (`recordings/20260804-180412-flight`) | **(404, 151, 116, 122)** | 257 of 489 |

(`tools/measure_panel_roi.py --boxes`; the boxes carry the locator's 2 px pad, so the
paper itself is 182x178 and 112x118.) — 0.62x the size and 93 px lower. The
calibrated ROI is `(411, 78)-(537, 175)`, so the shifted bubble's paper begins
below the ROI's bottom edge and its four numeric rows (y≈148..200) fall
entirely outside it.

**What it costs the run.** Counted over the whole recording with the shipped
detector (`tools/measure_panel_roi.py`, which is this diagnostic kept):

```
20260804-180412-flight: 489 frames, 64 with no bubble
  calibrated ROI:    17 rows,    1 frames with >=3
  located    ROI:   243 rows,    4 frames with >=3
```

Fourteen times the rows from the *same detector on the same pixels*, pointed at
the bubble instead of at the calibration. The bot's own console said
`no rows parsed` 590 times in one burst; every mission failed at
`no coordinate lock within 15s`; the RESET that followed reported
`already in a playground and Go Home did not teleport`, `--auto` re-picked the
same task, and the run looped there until it was killed. Two consecutive runs
died this way without ever reaching the task.

(The `>=3` column is low because the flight recorder writes **JPEG-85** and
these glyphs are ~9 px tall: re-encoding an uncompressed live frame at q85 took
the same panel from `-130.000 / 57.000 / 0.526 / 234.000` — four rows — to two
rows and one *wrong* digit (`0.626`). The recording understates the panel; the
live path does not see JPEG. Worth knowing before diagnosing a shifted-camera
recording by `--rerun`.)

**The cure, measured.** One sprint double-tap — `keyDown/keyUp` forward, ~90 ms
gap, then forward held ~0.55 s — moved the bubble from `(406, 153, 112, 118)`
straight back to `(410, 60, 182, 178)`, its calibrated geometry, and the
shipped ROI went from **0 rows to 4** on the very next frame. Nothing else
tried touched it: the full 8-step Tab camera cycle produced boxes of
112-142 px and two modes with no bubble at all, mouse-wheel zoom did nothing
across 7 notches, releasing every held key did nothing, and the game window was
exactly 800x600 throughout.

**What landed.**

1. **The sprint opens the coordinate-loss ladder** —
   `mission_contracts.sprint_tap` is a third motor primitive beside
   `wiggle_pulse` / `wiggle_sweep`, a level function of the clock so the runner
   holds no state: down `SPRINT_TAP_S` (0.08), up `SPRINT_GAP_S` (0.12), down
   `SPRINT_HOLD_S` (0.6), per `SPRINT_PERIOD_S` (2.0). At 30 Hz that is 3 ticks
   down / 4 up / 18 down — a real double-tap, which no single pulse can be.
   `MissionRunner._wiggle_forward` spends its first `SPRINT_WINDOW_S` (4.0 s,
   **two gestures**) there and then hands over to the FM-3 pulse, whose own
   cycle starts fresh. The sweep is suppressed while sprinting — a turn between
   the taps is not a double-tap — which is precisely why the window is two
   gestures and not more: FM-3's cure *is* the sweep, zone entries are constant
   and this is rare, so the specific cure gets the same two tries
   `localization_recovery` gives itself and no more. Status reads
   `SPRINT DOUBLE-TAP`; `--no-sprint-recovery` restores the old ladder exactly.
2. **The reader stops assuming the panel is where it was calibrated** —
   `coordinate_detector.find_panel_candidates` shortlists white blobs and
   `street_runtime.CoordinateReader` offers each to the same detector once
   `RELOCATE_AFTER` (10) consecutive ticks have parsed **nothing at all**, at
   most once per `RELOCATE_EVERY_S`. A candidate is adopted only if it parses
   `ADOPT_MIN_ROWS` (3) coordinate rows — the reader is its own classifier, the
   trick `indoor_ui.detect_dialogue` already uses in reverse to *reject* this
   bubble, so no new calibration enters the bot. The calibrated ROI is always
   among the candidates, so a camera that recovers puts the window back rather
   than leaving it parked. **One row parsed holds the window**: a row rejected
   for its own reasons (FM-4's weak glyph, FM-42's unclassifiable sign) is not
   evidence the window is in the wrong place. Each move prints
   `coords: panel ROI moved ... -> ...` and emits a `coord_relocate` event,
   because the cause is a fact about the GAME and a silent recovery would hide
   it. `--no-coord-relocate` turns it off.

The two are deliberately both: the sprint is the cure and puts every *other*
reader (nametags, the gag page, the indoor UI — all calibrated on the normal
camera) back on its calibration too, while the relocation is what keeps the
toon driving through the seconds before it lands, and covers any camera state
a sprint does not fix.

**Verified:** `test_navigate_mission.SprintRecoveryTests` (the gesture is a
double-tap and not a pulse, it goes straight, the pulse takes over after two
gestures, a recovered lock ends it, the battle/black-screen vetoes still hold,
and `sprint_window=0` reproduces the old timings),
`test_navigate_mission.CoordinateReaderRelocationTests` (fast path costs
nothing, a streak moves the window and reads, the search is rate-limited, one
parsed row holds the window, it comes home, it can be switched off),
`test_coordinate_detector.PanelLocatorTests` (the calibrated ROI really does
miss the displaced panel, the locator finds it, the trailing `Zone:` line does
not steal a coordinate slot, nametags and a full-screen wash are not
candidates). Live: the double-tap measurement above.

**Still open.** The *trigger* is unverified end to end — the fix was measured
against a camera already stuck, not against a joined battle ending mid-entry,
so what has never been watched is a run entering that state and climbing out of
it by itself. Watch for `SPRINT DOUBLE-TAP` on the dashboard followed by the
coordinate lock returning, with no `coord_relocate` needed.

## FM-15: joining another toon's battle → coords-lost RESET → the click lands on Settings — PARTLY MITIGATED (the Settings click is fixed; the blind window is not)

**Symptom (live, 2026-07-27):** the toon walks into a battle that is **already
running** — another toon's fight, mid-round. The bot shows no battle UI and no
coordinates, waits, concludes it is lost, and starts a book reset. The click at
`BOOK_TOGGLE_FRAC` is not the Shticker book during a battle, so it opens the
game's **Settings**, and the run ends sitting in the options screen.

**Mechanism — three layers, each individually reasonable:**

1. *Entry is undetectable in that moment.* `BattleEnteredDetector`'s gate is a
   CONJUNCTION — the red gag panel (`find_panel`) **and** a cog plate with a
   parsed "Level N" (`ttbot/combat/battle_handler.py:100`). Joining mid-round there is no gag
   panel: the toon is dropped into the running round's attack movie / "Waiting
   for other Toons…" state, and the panel only appears when the *next* round's
   choosing phase opens. `BATTLE_ENTERED` never fires and the runner stays in
   DRIVING. The conjunction was calibrated against battles the bot *starts* by
   bumping a cog, where CHOOSING is the first thing on screen.
2. *Coordinate loss then reads as "the toon is lost".* The battle hides the F1
   panel, so `CoordsLostDetector` (10 s, `ttbot/recovery/watchdogs.py:211`) accumulates across
   DRIVING ticks whose frames are actually a battle, fires `COORDS_LOST`, and
   the runner enters RESET.
3. *The reset cannot work inside a battle, and its first click is dangerous.*
   `BOOK_TOGGLE_FRAC` (762/800, 560/600) is the **battle round-timer** during a
   fight and the teal **Options gadget** on Loopy Lane (MILESTONE 2026-07-27);
   `open_book` clicks it blind and `_click_until` retries. Here it opened
   Settings — the "book left on Options" hazard in CLAUDE.md, reached this time
   without anyone killing the run.

This is the same *escalate-into-a-battle* failure as MILESTONE's "BATTLE can
escalate without leaving the battle", reached through a different door: there
the runner knows it is in a battle and escalates anyway; here it never knew.
One guard fixes both — **probe for battle evidence before entering RESET**.

**Not an anomaly to be avoided (user, 2026-07-27).** An existing battle has a
**large join hitbox**, so the bot will inevitably be pulled into fights it did
not start, and once it is in one it should behave exactly like any other
accidental cog fight — the battle stack already handles that. Nothing here is
about *entering*; the whole failure is the **blind window** between the join and
the first gag panel, where the bot has neither coordinates nor battle UI.

**Fix direction (nothing landed) — first move is simply to wait longer:**

- **Be patient when coordinates are lost for no known reason.** The join wait
  can outlast `CoordsLostDetector`'s 10 s, and the battle UI appears at the end
  of it — so most of these resolve themselves if nothing escalates. Raise the
  unexplained-loss timeout to ~30 s (the *unexplained* case only: a loss with a
  known cause — blackout, the bot's own book over the panel — keeps its current
  handling), which gives `BattleEnteredDetector` the chance to fire on the next
  round's CHOOSING phase and hand the fight to `BattleHandler` normally. This is
  the cheapest fix and it needs no new detector.
- Widen battle detection for the coords-lost case as the follow-up. FM-5's
  original `is_battle_frame` gate *was* "coords lost + not a blackout +
  battle-ish frame"; the wave-2 detector traded that away for the stricter
  conjunction. When the F1 panel has also gone, weaker evidence is enough —
  `is_waiting_panel` (MILESTONE bug 8), the pale-green toon laff panels, or cog
  plates alone. This shortens the blind window rather than just tolerating it.
- Gate RESET on a battle probe regardless: with battle evidence present, never
  open the book — wait, or take the existing RUN exit.
- `open_book` should verify the icon under `BOOK_TOGGLE_FRAC` before clicking
  (already on the open list). That alone downgrades this from "the bot is in
  Settings" to a clean reset failure.

**Status update 2026-08-06 — the third and fourth bullets LANDED, so the title's
worst clause is stale.** `corner_serves_book` now demands the book icon
POSITIVELY match before anything is clicked (**FM-43**, tightened 2026-08-02),
so a reset fired during a forming or running battle no longer opens Settings —
and a Settings panel left up by an earlier run is *dismissed* rather than waited
out. RESET is gated on the battle probe too: `BookResetHandler.step` holds while
`snapshot.battle` is up, and an unserved corner with nothing yet clicked now
**DEFERs** the tick back to the runner instead of holding indefinitely
(**FM-58**), which is what stopped a fight starting during the hold from never
being fought.

**What is still genuinely open is the first bullet: the blind window.** The
unexplained coords-loss timeout is still 10 s, `BattleEnteredDetector` still
needs the gag panel, and the bot still pulses the wiggle at a toon pinned in a
battle queue. Note that FM-68 (2026-08-05) raises the cost of the "widen battle
detection" follow-up: weaker evidence is exactly what let an orange façade read
as a gag panel and bank 21 phantom wins, so any widening here needs the same
WHERE test (`PANEL_MAX_CENTRE_OFFSET`, `PANEL_TOP_BAND`) and the
`saw_battle_ui` latch.

**Note the interaction with the wiggle:** coordinate loss also arms the
forward-pulse wiggle recovery after 1.5 s (`WIGGLE_AFTER_S`), and battle entry
only preempts it once the battle is *detected* — which is precisely what fails
here. So through the whole blind window the bot is pulsing forward and sweeping
left/right at a toon that is pinned in a battle queue. Harmless as far as
anything observed, and it is *nearly* the FM-16 camera fix by accident, but a
longer coords-lost timeout extends this stretch and it should be checked.

## FM-14: a generic cog task never homes — every cog is avoided — MITIGATED

**Symptom (live, 2026-07-27):** `defeat 3 cogs` shuttles the toon up and down
Loopy Lane correctly, but it **avoids every cog it meets**, so the tally never
moves. A *named* hunt behaves the way the feature is supposed to: the toon
eventually locks onto a matching tag and walks into it.

**Mechanism — the homing spec is armed with the task's cog word verbatim.**
`task_resolver` sets `CogSpec.name = task.cog`, which for a generic task is one
of `task_vocab.GENERIC_COG_WORDS` — literally `"Cogs"` / `"Skelecogs"` /
`"Version 2.0 Cogs"` (the mission is even named `task-cog-Cogs`, MILESTONE
2026-07-26). `task_missions` copies that into `HomeTarget.name`,
`navigate_mission` calls `CogAvoider.set_home_target("Cogs")`, and
`_spec_match` (`ttbot/navigation/cog_avoidance.py:513`) compares the string case-insensitively
against the **classifier identity** of a nametag — always a real cog name
(Flunky, Bloodsucker, …). Nothing can ever match, so `_update_home_lock` never
locks: homing reads as *armed* (`homing` is True, the dashboard says so) while
every cog keeps its blocking wedge and plain avoidance runs unchanged. The
sentinel that actually means "any cog will do" is the string `"any"`, which
only `--home-cog any` produces — the task path cannot emit it.

**Two more gates on the same path, both silent:**

- **Department tasks are equally unmatchable.** "3 Lawbots" resolves with
  `CogSpec.dept="Lawbot"` and a dept plural in `name`, but `HomeTarget` carries
  only name/min_level/count and `_spec_match` never looks at `dept` — and a
  nametag identity is a cog name, not a department. Homing on a department
  needs a name→dept lookup (`COG_DEPARTMENTS`) at the match site.
- **`min_level` rejects nearly everything.** "3 Level 2+ Cogs" arms
  `min_level=2`, and `_spec_match` requires a *read* level ≥ that. Level digits
  sit at the template-matching noise floor (NAMETAG_YOLO.md;
  `set_home_target`'s own docstring warns of exactly this), so most detections
  abstain with `level=None` and are rejected **even when the name matches** — a
  named hunt with a level rider is as blind as a generic one.

**Fix (landed 2026-07-27, offline-validated).** The card's word and the
classifier's word are now translated between instead of compared:

- **`task_resolver.homing_spec(name, dept)`** is the one translation, returning
  `(label, allowed names)`. A specific cog (plural canonicalized) passes
  through; a department becomes its eight cog names; a generic word, an unknown
  word or nothing becomes `"any"`. A *misread* card therefore degrades to
  hunting anything rather than silently hunting nothing — the old failure was
  unbounded, this one is bounded. It returns a plain tuple pair so the pure
  steering side can use it without importing the mission layer.
- **`CogAvoider.set_home_target` takes an explicit `names` allow-list**, and the
  spec is stored as a *label* plus a *match set* — which is what lets "Lawbot"
  match eight tags none of which says "Lawbot". An empty match set means "any".
- **The level floor is now lenient.** `_spec_match` rejects a level only when
  one was actually READ and is below the floor; an unread level is a maybe. To
  stop that from throwing away good information, `_spec_confirmed` marks the
  matches that satisfied every criterion by a real read, and lock selection
  ranks `(confirmed, size)` — so a confirmed level-6 at distance beats an
  unknown one point-blank, and with no floor armed the ranking collapses to
  size exactly as before.
- `task_missions.home_target_for` wraps that into the `HomeTarget` (additive
  `names` field, carried to every shuttle leg and armed by the live loop), and
  **`navigate_street --home-cog` goes through the same translation** so the CLI
  control is faithful and now accepts a department too.

**Verified:** `test_task_resolver.TestHomingSpec` (the vocabulary, incl. "dept
never widens a specific cog" and "every emitted name is one a classifier can
return"), `test_cog_avoidance.HomingTests` (+11: unread level locks, read-low
still rejects, confirmed outranks unread, allow-list match/reject/prefer,
re-arming replaces the list), and `test_task_missions.HomingChainTests`, which
drives the whole chain — task card word → mission → a real `CogAvoider` locking
onto a detection — because every layer here was individually reasonable and the
bug lived only in the hand-off. Suite: 1173 tests, the 4 failures unrelated
(a WIP test module, and graph assertions against a locally-edited graphs.json).
Direct before/after: arming `"Cogs"` never locks on an unclassified cog,
`"any"` locks in 2 frames; `"Lawbots"` never locks on a Bloodsucker, the
allow-list does.

### Second mechanism: the target was armed and locked, and still avoided

**Symptom (live, 2026-07-27, after the fix above):** "it just avoided a cog
right in front of it again", noticed while the toon was about to turn at a
shuttle waypoint. The user's read was that navigation/shuttling outranks
homing.

**Half right, and the half that is wrong is the useful half.** The route *pull*
is overridden correctly — `plan()` replaces `route_bearing` with the target's
bearing, and a hard shuttle turn does not move the steering target by a degree
(now pinned by `test_route_pull_never_outvotes_the_target`, sweeping ±80°).
What covered the cog was the route *geometry*. Exempting the target's own cog
wedge left two painters untouched, and both are fed by the navigation graph:

- **The corridor wall.** The walkable set is the active corridor plus the next
  one, and the wall probe reaches 10 units. Approaching the END of a corridor —
  which is exactly the shuttle waypoint the toon turns at — the forward probes
  land outside it, so the target's bearing is hard-blocked and vetoed.
  Measured on a 100-unit corridor with the toon at x=93 and a cog dead ahead:
  **steering target −47.5° instead of 0°, forward vetoed.** This is precisely
  the "it was about to turn for shuttling" observation.
- **Shop doors.** A cog standing in front of a storefront sits inside that
  door's hard wedge, and Loopy Lane is lined with storefronts. Same setup with
  a door 8 units ahead: **+42.2° instead of 0°.**

The graphed corridor is a narrow band drawn for route-following, while cogs
wander the whole street — so "the cog is outside the corridor" is routine, not
exceptional.

**Fix (landed 2026-07-27):** `GapPlanner._clear_home_lane` frees a window
(`home_clearance_degrees`, 16°, widened at use to at least one bin over
`min_gap_width_degrees`) around the locked target's bearing of **every**
painter — wall, door and other cogs — after all of them have run and before
`forward_blocked` is read. The justification is evidential: a cog is standing
at that bearing, so the lane is walkable by demonstration, which is better
evidence than a corridor polygon drawn for a different purpose.

**What it deliberately does not relax:** the irreversible part. `door_avoidance`'s
key-level veto still runs after the planner and still owns doormat capture
(FM-8), and the stall watchdog still backstops a target that turns out to be
behind real geometry. The freed window is a *lane*, not a licence — a wall 40°
away from the target stays blocked (`test_the_freed_lane_is_only_around_the_target`),
and with no target armed nothing changes at all.

**Verified:** six new `test_gap_planner.HomingTests` (corridor end, shop door,
route-pull sweep, lane-not-licence, clearance self-widening, and "walls and
doors still block with no target"). Regression recordings rerun: 0
target-outside-gap violations on all three — though note they carry no homing
spec, so that confirms *no collateral damage*, not that homing works. Suite:
1180 tests, same 4 unrelated failures.

**Still open — this fixes arming, not identity.** Homing now steers into a cog
of the right *kind*; nothing yet verifies which cog was actually FOUGHT (see the
cog-hunt identity note in MILESTONE.md), and a generic hunt with a level rider
will now walk into cogs whose level it never read, which may be below the floor.
That is the deliberate trade: a wasted fight the book's VERIFY count absorbs,
against a hunt that never started. **Wants live confirmation** — the eyeball
test is that a "defeat 3 cogs" run now closes on cogs instead of steering
around them.

## FM-13: "throw twice in a row" instead of alternating throw→squirt — MITIGATED

**Symptom (live):** `ThrowSquirtPolicy` is supposed to alternate THROW round 1,
SQUIRT round 2, THROW round 3, … but the toon threw twice in a row.

**Two distinct mechanisms, both fixed:**

- **(a) A squirt click that didn't register + parity already advanced.** The
  old policy advanced its alternation parity (`_round`) *inside* `choose()`. If
  the round-2 SQUIRT click failed to register (the phase never left CHOOSING),
  the controller re-chose — but the parity had already ticked past SQUIRT, so
  the re-choose returned THROW → a second throw. **Fix — commit semantics:** a
  round only counts as committed once the phase *actually changes* after the
  click. `choose()` is now a pure read; the controller (`BattleMachine`) calls
  `policy.commit()` only when the phase leaves CHOOSING. A click that leaves the
  phase in CHOOSING is re-issued on the **same** track (bounded by
  `max_click_retries`), visibly logged and recorded on
  `BattleDebugState.click_retries`. The squirt-row click fraction was
  sanity-checked against `reference_ui/combat/ttr_screenshot_accurate.png`
  (`test_squirt_row_click_lands_below_throw_row_on_ttr`): the SQUIRT row is one
  grid pitch below THROW, same column, inside the panel — squirt and throw are
  genuinely distinct targets.
- **(b) A silent cross-track fallback.** When the round's desired track was
  depleted the policy quietly fell back to the other track, so a legitimate
  THROW→THROW (because SQUIRT was empty) looked like the bug with no
  explanation. **Fix:** the fallback is kept (it is correct) but now stamps
  `CombatAction.fallback_reason` with a human-readable why, logged loudly and
  surfaced on `BattleDebugState.fallback_reason`.

**Verified:** `test_combat.ThrowSquirtPolicyTests` (parity advances only on
`commit`, survives a retry round, records `fallback_reason`),
`test_combat.ClickRetryTests` (a never-registering click re-issues the SAME
track and never SQUIRT), and the squirt-row geometry test above. Live
confirmation pending.

## FM-12: coordinate detection never resumes after a won battle — MITIGATED

> **2026-07-24 — structural follow-up (tick-based handlers).** The root cause
> below — the fight running to completion *inside one* `runner.update()` tick
> and blocking the loop for a minute+ — is now **eliminated by construction**:
> `BattleHandler`/`BookResetHandler` advance tick-based state machines
> (`BattleMachine`/`BookResetMachine`) one capture-analyze-act cycle per tick
> and return BUSY, so the loop keeps ticking (and rendering) throughout and
> `observation.now` advances normally between ticks. The re-audit of the "F1 not
> reactivated after a fight" report (a *second* live sighting) found **no new
> bug**: the resume chain is sound (per-tick `perception.read()` keeps running
> through BATTLE; the DONE path raises the `reset` edge → `perception.reset()`;
> ACQUIRING re-fills the 5-sample smoother on a fresh clock). The wall-clock
> rebase and watchdog gap-reset below are **kept as defense-in-depth** (a single
> handler tick can still legitimately span a couple of seconds — a book-reset
> teleport blackout, a slow OCR read). New instrumentation: the live loop now
> logs the per-tick raw-coordinate read outcome and smoother sample count during
> ACQUIRING/TRANSITION, so a wedged re-lock is diagnosable from the console.

**Symptom (live, 2026-07-24):** the toon bumps a cog, fights and *wins* the
battle (the coordinate-based exit fires, so the F1 panel is provably readable
again — FM-11), the `BattleHandler` returns DONE, but the mission's own
coordinate acquisition "never reactivates" and the run dies with **MISSION
FAILED** moments later. The game-side panel is fine; the failure is entirely
mission-side resume state.

**Mechanism — a stale wall clock across the one blocking tick.** The fight
(`run_battle`) runs to completion *inside a single* `runner.update()` tick and
**blocks the whole live loop for the entire battle (a minute+)**. But the live
loop samples `now = time.monotonic()` *once*, at the top of the tick, *before*
calling `update()` — so the `observation.now` the FSM sees on the
battle-completion tick predates the fight by ~60 s. When
`MissionRunner._apply_handler_result` resumed the leg it did
`_enter(ACQUIRING, now)` with that stale `now`, stamping `state_entered` ~60 s
in the past. On the *very next* (real-time) tick, ACQUIRING's reacquire check
`now - state_entered >= reacquire_timeout` (15 s) evaluated to ~60 s ≥ 15 s and
**fired immediately**, failing the run before the smoother — freshly reset by
the resume tick's `reset_coordinates` — could read a single sample: *"no
coordinate lock within 15s"*. Coordinate detection therefore "never resumed".
A secondary risk from the same frozen span: the pose/coord watchdogs
(`StallDetector`, `CoordsLostDetector`, `LowLaffDetector`) are only polled in
DRIVING, so they never observe the intervening BATTLE ticks and cannot
self-reset via their `state != DRIVING` guard; an accumulator armed just
before the fight (the lost lock that *started* the battle; a stall the fight
extended) could then trip the instant the FSM resumed DRIVING and spuriously
escalate a just-won battle into a RESET.

**Fix (landed 2026-07-24, offline-validated):**

- *Re-base the reacquire clock on handler completion.* The BATTLE/RECOVER_DOOR
  DONE→ACQUIRING branch of `_apply_handler_result` now nulls the wall-clock
  baselines (`state_entered`, `_last_progress`, `_coords_lost_since`) after
  `_enter(ACQUIRING, now)`, so the next tick re-stamps them from a *fresh*
  `now` (update()'s existing `state_entered`/`_last_progress` re-stamp plus the
  `_coords_lost_since` re-stamp) — the same rebase `start()` already does on
  IDLE→ACQUIRING. The reacquire timeout thus measures from the real post-fight
  time, giving the smoother its full window to re-lock.
- *Re-base the watchdogs across a blocking-handler gap.* Each of the three
  watchdogs now tracks the wall-clock of its last DRIVING poll and, on the next
  poll, resets its accumulator if the gap exceeds `_STALE_GAP_S` (5 s) — far
  larger than any real inter-tick delta (a cog-inference tick is well under a
  second) but always crossed by a battle/reset freeze or a zone transition, so
  the reset is only ever correct. A stale pre-fight baseline can no longer trip
  a watchdog the instant the loop resumes.

**FM-3 note:** the reported failure is deterministically the stale-clock bug
(the exit probe proved the panel readable at battle end), not the FM-3 camera
squish. The resume path still hardens against FM-3 anyway — the ACQUIRING
wiggle-forward recovery runs as before once the fresh reacquire window is
counting, so an oversized post-battle info bubble is pulsed back into the OCR
ROI rather than starving acquisition.

**Verified:** `test_battle_handler.BattleFsmEndToEndTests`
(`test_long_blocking_battle_reacquires_instead_of_failing` — a battle tick at a
stale `now`, then a resume tick 60 s later reacquires instead of failing, then
locks and drives) and `test_watchdogs` (per-detector blocking-handler-gap
re-base for stall / coords-lost / low-laff). Full suite green (723 tests). Live
confirmation pending.

## FM-11: false "battle over" mid-fight + round-2 PASS — MITIGATED

**Symptom (live, 2026-07-24):** the toon bumps a cog, the engine throws in
round 1, and **during the round-1 attack movie the controller logs "battle
over"** (false). The mission resumes, hunts for coordinates it cannot read
mid-battle, and cascades into a book-reset that shows the playground on the
dashboard. When the battle UI returns for round 2 the engine then just
**PASSes**, wasting the turn.

**Mechanism — two independent bugs:**

1. *False exit.* `combat_controller.run_battle`'s exit rule was "sustained
   4 s absence of ALL battle evidence" — phase `NOT_IN_BATTLE` **and** no
   toon panels (`find_toon_panels`, the pale-green screen-fixed laff panels).
   The premise was that the toon panels survive attack-movie camera swings;
   the offline measurement backed a worst-case 1-frame blind window. Live,
   under a specific gag animation / full-screen movie effect the pale-green
   panel detector went blind past the 4 s threshold while the world-attached
   cog plates were also off-frame, so all-evidence-absent held long enough to
   declare exit mid-fight. It is a coverage gap of a *presence* detector, and
   any presence detector shares the risk.

2. *Round-2 PASS.* `ThrowSquirtPolicy` was stateless and fell through to a
   **silent PASS** whenever `state.cogs` was empty (cog plate momentarily not
   parsed after the movie) or no THROW/SQUIRT slot read as clickable. There
   was no read-retry and (despite the docs) no throw/squirt alternation — it
   always preferred THROW.

**Fix (landed 2026-07-24, offline-validated):**

- *Coordinate-based exit (authoritative).* The battle is over when the **F1
  coordinate panel is readable again** — hidden by the game during battle,
  back only while roaming. `run_battle` now takes a `coords_probe`
  (`frame -> bool`) and exits after `exit_coords_reads` **consecutive**
  successful reads. Measured on the 9 local
  battle recordings: **0 of 656 battle frames** read a position, vs 60–100%
  on genuine street frames — a near-zero-false-positive signal. The old
  toon-panel/phase evidence is downgraded to telemetry on the debug
  snapshot; it no longer triggers exit. `battle_handler._exit_confirmed`
  keys on the same probe, and because exit now *implies* readable
  coordinates, the resume tick immediately has a valid position — the
  coordinate-hunt → book-reset cascade cannot recur.

  **Amended 2026-07-28: the debounce is 8 reads, not 3.** Live, the same
  false exit came back as `battle over after 1 round(s) (coordinates
  readable x3)` — the battle camera swings between rounds and some angles
  briefly uncover the F1 panel, so three *consecutive* reads (~1 s) are
  reachable mid-fight. The recordings simply never held that camera angle,
  which is why the offline measurement said zero. 8 reads (~3 s at the
  default 0.4 s tick) is longer than any inter-round camera swing; the price
  is ~2 s of extra idling after a genuine win. The signal is still one-sided
  — a battle frame *can* read a position, a street frame effectively always
  can — so length of the run, not the reading itself, is what carries it.

- *Multi-round alternation + no silent PASS.* `ThrowSquirtPolicy` alternates
  THROW/SQUIRT each round (parity persists across the attack movie via the
  per-battle policy instance) at the cog's level or the nearest stocked
  level, falling back to the other track when the desired one is depleted.
  When it cannot read a stocked attack gag it returns
  `CombatAction(kind="retry")`; the controller re-reads for up to
  `grid_retry_ticks` (8) and then loudly logs and best-guess clicks the
  remembered gag position — **PASS is never the silent fallback for a failed
  read**.

**Verified:** `tests/test_combat.py` (coord-debounce, no-exit-while-unreadable,
alternation incl. parity-survives-retry, closest-level, retry→best-guess,
delayed-read-acted) and `tests/test_battle_handler.py` (coords exit confirmation,
debug snapshot). Full suite green (707 tests). Live confirmation pending.
**Open coverage:** the coordinate premise rests on the game hiding the F1
panel for the whole battle (holds across all 9 recordings); a battle sub-UI
that somehow exposed a readable panel would need the AND-with-absence
fallback the task called out (not needed at 0/656).

## FM-10: false "MISSION FAILED" from a stale graph after a playground reset — MITIGATED

**Symptom (live, 2026-07-24):** a recovery (stall / coords-lost / laff<10
watchdog, or a 2+-cog run-away / wrong-door escalation) triggers a book reset
("Back to Playground"). The toon lands in the playground, but the run then
dies with **"MISSION FAILED — Position is 200.9 units from the navigation
graph"**.

**Mechanism:** a completed RESET parked the runner in IDLE **without
switching graphs** — the active leg still named the *street* graph it had been
driving. The F1 panel reports positions in each area's own coordinate frame,
so after the teleport the toon's position is in the *playground* frame. On the
next plan (on resume / START), `GraphPlanner.plan` projected that
playground-frame point onto the stale street graph, measured it ~100–200 units
away, and raised past `maximum_start_distance` (45) — caught by the live loop's
planning `try/except` (ttbot/mission/navigate_mission.py) as a MISSION FAILED. The FSM
already swaps graphs + re-localizes for street↔street tunnel transitions
(`_advance` via_transition); the reset path simply never mirrored that.

**Fix (landed 2026-07-24):** a completed reset is now treated like a zone
transition. `BookResetHandler` maps the book's ground-truth "You are in:"
playground name to a graphs.json key (`PLAYGROUND_GRAPHS`, TTC→`ttc` today;
filtered against graphs.json availability) and returns it on the DONE result
(`HandlerResult.reset_graph`, additive). `MissionRunner._localize_to_playground`
then points the active leg at the mission's leg on that graph (the playground
approach leg) and raises the graph/reset/replan edges, so the live loop reloads
the playground graph and drops the stale street-frame samples before parking in
IDLE (controls off, unchanged). When the destination playground is unknown,
ungraphed, or absent from the current mission (e.g. a pure street shuttle),
`reset_graph` is None / the swap is a no-op — the bot still parks in IDLE with a
warning, **never a spurious failure**. All reset entry points funnel through the
same RESET→DONE rule, so watchdog, battle-escalation and door-escalation resets
are all covered. Verified by `test_mission_integration.PlaygroundResetLocalizationTests`
(graph swap + the concrete 97.9-units-off-street vs on-ttc contrast, missing/
absent-graph park-not-fail, and street↔street transitions unaffected) and
`test_book_reset.TestBookResetHandler` (playground→graph resolution). Full suite
green (707 tests). **Resume-after-reset stays future work** — the bot still parks
in IDLE; the fix only guarantees the *later* localization targets the playground
graph rather than the street graph.

**Generalized (2026-07-24, `CurrentArea`):** the reset-only leg-search was
promoted to a ground-truth **`CurrentArea`** owner on `MissionRunner` — "where
the toon IS" decoupled from which leg is active (INTEGRATION.md §8). A completed
reset sets `CurrentArea` to the playground the book read **regardless of mission
legs** (the book reading now also returns the human name via the additive
`HandlerResult.reset_area`), tunnel transitions move it to the next leg's graph,
and mission start seeds it from leg 0. Planning now reconciles the active leg
against `CurrentArea` at ACQUIRING (`_reconcile_leg_with_area`, sharing
`_switch_active_leg_to` with `_localize_to_playground`): a mismatch moves the leg
pointer onto the toon's actual graph when the mission has such a leg, or parks in
IDLE when it does not — so an off-graph plan is never even attempted, not just
caught. This also fixes the *sibling* complaint that after a reset the dashboard
kept showing the street graph: the displayed graph now **follows `CurrentArea`**,
so it shows the playground even when the mission has no leg there (and flags
ungraphed areas rather than lying). Covered by `tests/test_current_area.py`.

## FM-9: false "no progress" fail-stop on detour routes — MITIGATED

**Symptom (live, 2026-07-24):** on `loopylane-danger-loop`, after reaching
the waypoint beside the mml tunnel and turning back, the run sometimes died
with "no progress for 20s on leg 3/3" while the toon was visibly driving
the route.

**Mechanism:** the runner's stall clock counted progress only when
`ControlCommand.distance_to_target` shrank — and that field is the
STRAIGHT-LINE distance to the final route point. The danger return leg is
1,048 units long with detours; measured on the real route, the euclidean
distance to the target *rises* from 418 to 428 across ~142 units of honest
driving (plus two more ~100-unit plateaus). Any cog slowdown stretched a
plateau past the 20 s `stuck_timeout` and the fail-stop killed a good run.

**Mitigation (2026-07-24):** `PathFollower.update` now also reports
`route_distance_remaining` — the distance left ALONG the route (projection
→ segment end → final point), monotonically decreasing under forward
progress regardless of route shape. Additive field (None default; old
telemetry and hand-built commands unaffected; the bias merge passes it
through `replace()`). The mission loop's Observation prefers it for the
stall clock, falling back to straight-line only when the follower didn't
supply it (tunnel-entry walk). Verified by
`test_navigation.RouteDistanceRemainingTests` (euclidean grows while the
route metric shrinks on a U-route; monotone along the whole route). The
watchdog StallDetector (position-history based) is unaffected — it never
had this bug.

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
**Fix (landed 2026-07-22, replay-validated):** ttbot/navigation/door_avoidance.py DoorGuard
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

## FM-5: mission runner is battle-blind — MITIGATED 2026-07-22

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
**Status corrected 2026-08-06** — this said "FIX IN PROGRESS" for six weeks
after the fix landed and was validated. Fighting the battle landed too
(`battle_handler` + the combat stack, docs/COMBAT.md). Both halves of the
detector have since been tightened by their own FMs and those are where the
live risk is: **FM-68** (`find_panel` also asks WHERE, after the bot "won" 21
fights in 90 seconds with no cog on screen) and **FM-37 / FM-45** (the battle
EXIT asks whether the F1 panel is on screen, not whether the bot has a pose).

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

## FM-2: cog avoidance barely works in live evaluation — MITIGATED 2026-08-06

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
`ttbot/mission/navigate_street.py`/`ttbot/mission/navigate_mission.py`, or `tools/replay_recording.py
--rerun --ghost-danger`) because the decaying "still there" assumption was
causing more unwanted steering than the flicker it fixed. The FM-2 flicker
mitigation described above is therefore inactive by default.

**CLOSED 2026-08-06 by the model-based navigator, and the headline was the
wrong diagnosis.** Everything above treats this as a *perception* problem — the
tag was occluded, the tag was too big, the ghost latch released too early — and
all of that was real and is fixed. But the reason the toon kept meeting cogs at
all was that a **polyline route has nowhere to go**: the graph corridor is a
narrow band down one line of the street, so avoidance could only ever choose
between shouldering past a cog and stepping off the route it was then pulled
back onto. `FieldFollower.walkable_areas` hands `GapPlanner` the zone's whole
walkable region, so a gap over the far sidewalk became a real gap, and the field
itself has no cross-track term to undo the displacement (docs/NAVIGATION.md).
Note that not one line of the histogram, the gap scoring, the homing-lane
clearing or `AvoidanceState` changed to get this — the avoider was never the
thing that was wrong.

Measured live over the same injected tour, restricted to Loopy Lane driving
ticks so the zone mix is not a confound (`tools/ab_nav_report.py`):

| | field | graph |
|---|---|---|
| a cog on screen | **7.8%** of driving ticks | 22.0% |
| a cog BLOCKING the way | **0.3%** | 4.0% |
| nearest cog apparent size, p90 | **0.0566** | 0.0765 |

(`far_height_fraction` 0.045 is the calibrated "far" line, so bigger is closer.)

**Battles per 100 units — the metric this FM is actually about — did NOT
separate**: 0 in 2 311 units against 1 in 2 143. Battles are rare events and
would need dozens of runs to move. Quote the exposure numbers, which are dense
and did separate, not the battle count.

Still open underneath, and both are detector work rather than steering work: the
YOLO detector's false positives on street geometry, and recall on tags the
bot's own F1 info bubble covers (docs/NAMETAG_YOLO.md). Neither now costs a
route, because a threat the histogram never hears about is a gap the field had
already priced.

## FM-1: heading frozen for long stretches in dry-run logs — CLOSED, not a bug

**Seen:** 2026-07-21, dry run `--target "Shortle Cafe"` on `loopylane`:
heading fixed at 183.5° for ~12 s while the x/y trace curved through turns.
**Resolution (user):** expected and normal — the toon was sprinting, which
moves without the heading changing. Bot-driven runs don't sprint, so this
pattern in a driven run would still be suspicious; in manually-walked dry
runs it is noise, not a heading-OCR fault.
