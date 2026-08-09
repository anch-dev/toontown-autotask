# Navigation — the model-based navigator

**Status: the DEFAULT since 2026-08-06.** `--nav graph` restores the hand-graph
navigator for one run; nothing else selects it.

The bot no longer plans over a hand-drawn polyline through a street. It plans
over **the street**: Toontown Rewritten ships its DNA as plain XML inside the
phase multifiles, in **the same coordinate frame the F1 panel reads** — no
registration, no affine fit, no calibration constant — and every street module
carries horizontal `CollisionPolygon`s that ARE the floor the client's own
ray lands on. So the walkable area is not approximated, it is *read*.

Two halves, and the seam between them is the whole design:

| offline, once per game patch | live, every leg |
|---|---|
| `tools/extract_world.py` → `data/world/<zone>.json` | `ttbot/navigation/world_region.py` rasterises it |
| `tools/building_names.py` → `data/building_names.json` | `ttbot/navigation/field_planner.py` runs a Dijkstra out from the goal |
| `tools/validate_world.py`, `tools/evaluate_field_nav.py` | `ttbot/navigation/field_follower.py` steers down it |

**Nothing here happens at run time except reading committed JSON.** No `ttbot/`
module imports `tools.*`, panda3d or shapely. Extraction is offline, and if you
break that the driving path acquires a panda3d import — see `tools/ttr_dna.py`
for why that matters.

---

## Why a field and not a route

A graph route is a polyline, and a polyline has a lateral error. Every unit the
toon is pushed sideways — by a cog, by a corner, by the follower's own working
envelope — is an error the follower then works to undo. That is exactly the
wrong reflex when the thing that pushed you sideways was **a cog you are trying
not to walk into**. The graph schema's node `area_size` and edge `width` were
both attempts to say "this much deviation is free"; the field says it properly.

`FlowField` runs a clearance-shaped Dijkstra out from the **goal** over every
walkable cell, so every cell carries a cost-to-go and therefore a direction.
There is no route to deviate from: displacement is free by construction, needs
no re-plan, and produces no cross-track term. The toon uses the whole street
because the whole street is planned.

That also retires two standing complaints:

* **FM-72** — the graph follower's ±15-20 unit wander off a corridor, which on
  Punchline Place reached the shopfronts. There is no corridor to wander from.
* **The off-graph refusal.** `GraphPlanner` refuses a position more than
  `maximum_start_distance` (45 units) from its graph, and every such refusal
  live is a `PLAN_FAILED` and a trip through `RECOVER_LOCALIZATION`. The field
  is defined on every walkable cell, so a pose off the field is *snapped*
  (`nearest_walkable`, 30-unit radius) rather than refused.

### What was measured

Live, over the same injected tour, restricted to **Loopy Lane driving ticks** so
the zone mix is not a confound (`tools/ab_nav_report.py`):

| | field | graph |
|---|---|---|
| a cog on screen | **7.8%** of ticks | 22.0% |
| a cog BLOCKING the way | **0.3%** | 4.0% |
| nearest cog apparent size, p90 | **0.0566** | 0.0765 |

`far_height_fraction` 0.045 is the screenshot-calibrated "far" line, so bigger
is closer.

**Battles per 100 units — the metric this was built to settle — did NOT
separate**: 0 in 2 311 units against 1 in 2 143. Battles are rare events and
would need dozens of runs. Say that plainly rather than quoting the battle
count.

---

## The extraction, and the three things it gets wrong if you are careless

    python -m tools.extract_world [--zone <key>] [--plot]

The region is: **union of placed floor polygons, minus the buildings' vertical
barrier polygons buffered by the toon's radius, keeping only components
something can stand in.** Each of those clauses was measured into place.

* **A vertical collision quad projects to a LINE, not an area.** Buildings are
  sealed on three sides and open at the back, so they do not polygonise into
  footprints. Synthesising a "building box" means guessing a depth, and every
  façade whose guess is too deep eats the sidewalk in FRONT of it: a depth of 20
  cost 6% of all recorded Silly Street positions. Buffering the real segments
  costs 0.3%.
* **The toon radius is measured, not chosen.** Swept against 56k recorded
  positions, containment holds flat to ~1.2 and falls off a cliff by 1.5. That
  cliff is the toon's collision sphere; `TOON_RADIUS` sits just under it.
* **A playground's terrain is a PROP in the DNA.** `toontown_central` sits at
  (0,0,0) heading **-90**, so loading the same model again by path and adding it
  unrotated stamps a second playground 90° out — 14 122 sq units, 18% of TTC's
  region, that not one of 87 484 recorded poses ever stood on. Removing it costs
  0.2.
* **A floor is not automatically somewhere to walk.** The ponds are floors like
  any other, so the field routes straight through and the toon wades across TTC
  at `(-68.627, 24.462, -6.158)`. `low_ground` marks them; **nothing reads it**
  (2026-08-06). Pricing those cells up in the field was tried, shipped and
  REMOVED — a cost shapes the field's chosen route, low ground was deliberately
  never cut from the walkable mask, and the mask is what `GapPlanner` reads, so
  water is no obstacle to the avoider and nothing pushes the toon out again once
  a cog or the follower's own wander has displaced it in. The sweep and the live
  wet-tick count quoted for `WATER_WEIGHT` in commit 8704c36 / 9ac9f83 were
  never run; see CLAUDE.md's pond paragraph. A retry should ask whether water
  belongs in the **mask** as a hazard-style keepout, and must first check live
  that such a keepout does not sever the TTC playground.
  **The surface at a point is the TOPMOST floor over it**, never "a floor below
  the line": floors stack, and testing them one at a time calls 29% of the
  playground water, including the walk to the tunnels. The waterline is read off
  the toon rather than chosen — `fix.raw.z` is the F1 panel's third number, the
  extracted floors predict it to a median **0.03**, the deepest dry ground ever
  recorded is the road at -0.50, and no street pose has ever read below -1.0.
* **A walkable approach is not automatically a REACHABLE one.** `resolve_approaches`
  used to take the nearest standoff inside the region, and for Toon Hall that was
  a 77 sq unit porch the barrier subtraction had pinched off — a field seeded
  there is infinite everywhere, so the visit resolved and could not be driven.
  Approaches now prefer the zone's largest walkable component **within the chosen
  direction only**: preferring it across the outward/inward sign flip answers
  "the front of this building is walled off" with a point round the BACK. Over
  all five zones that moves exactly one door and no street door. The two gag
  shops are pocketed too and are deliberately left alone — no outward standoff
  reaches the main body, their pockets ARE connected at raster resolution (which
  is what the follower uses), and TTC's is the live-tested detour.

### A camera baffle is not a wall (2026-08-08)

`collision_solids` classifies by collide mask, and its docstring always said a
`*_camera_collisions` node "is neither floor nor wall for anything that walks"
— but the test was `mask & (WALL_MASK | FLOOR_MASK)`, and TTR sets the camera
bit **beside** the wall bit rather than instead of it, so every baffle came
through as a barrier. `build_region` now passes `camera_walls=False`.

The evidence, and it is all in one direction:

* the camera-masked wall polygons across the five zones enclose **221 distinct
  recorded poses** — ground the toon demonstrably stood on;
* all fifteen such nodes belong to a building the art names a baffle for
  (`hqTT_cambarrier`, `camera_collision`, `cambarrier`, `collision`,
  `school_house_camera_collide`, `building_camera_collide`,
  `bank2_camera_collide`, `camera_collisions*`, plus Donald's Dock's
  identically-shaped `colthshop_wall_collision` / `wall_coll`);
* not one of the **438** wall polygons on the other side of the test carries the
  camera bit.

The **mask** is preferred to a name test precisely because of that last pair of
names and `cambarrier`: `"camera" in name` misses all three.

Two limits, both measured rather than reasoned.

* **Polygons only.** Camera-masked capsules and spheres are a different
  population — 74 of the 79 are `prop_tree_*`, which stop the toon as solidly as
  any wall (a trunk stops the camera too, which is all the shared bit means).
  They hold 34 recorded poses against the polygons' 221 over half the area.
  Dropping them would make every tree in Toontown Central walkable.
* **The DNA pipeline only**, which is why it is a flag. Indoors, `0x5` is what an
  ordinary room wall wears: every one of the seven shells has it on the node
  tracing its perimeter (`walls`, `walls_1`, `collisions`, `collisionWalls`,
  `coll-walls`, `walls_c`). Applying the rule there deletes the room —
  `toon_interior` 230.9 → **704** sq units (the whole floor slab), Toon HQ
  3 136 → 4 124 with its derived `exit` landing off the mask. `extract_interior`
  keeps every wall-masked solid and the six interior payloads are byte-identical.

What it bought, region growth against recorded poses (nothing was **lost** —
under 1 sq unit and 0 poses in every zone):

| zone | gained | recorded poses in the gain |
| --- | --- | --- |
| ttc | 4 073 sq units | **152** |
| donaldsdock | 3 286 | — (no recordings) |
| punchlineplace | 473 | 7 |
| loopylane | 471 | 0 |
| sillystreet | 453 | 1 |

TTC's largest blob is 1 587 sq units at (110.9, −8.8) — **Toon Hall's porch**,
the door that resolved and could not be driven. Its standoff goes back to the
ordinary 4.0 and the main-body preference now moves **zero** doors in Toontown
Central. `evaluate_field_nav` on ttc: **45/48 → 48/48**, the three
`→ goofyspeedway` failures gone. Recall 95.66% → 95.91% (effective 97.79% →
97.95%); the streets are flat to two decimals. The live-tested gag-shop detour
is unchanged to the decimal — same normal `(-0.26, -0.97)`, same approach
`(-83.86, -95.47)` — and is no longer in a pocket.

### A door is a hole in the building (2026-08-08)

`door_throats` — no landmark's own barrier may seal its own doorway. For nearly
every building this changes nothing, because the DNA models the door gap in the
façade geometry. `hqTT` is the exception and it is what the live "the bot
enters Toon HQ at the corner of the door" report turned out to be.

**Measured first.** Free walkable span across the doorway, stepped at 0.25:

| depth out | Toon HQ `door_origin_0` | Gag Shop (live-tested) |
| --- | --- | --- |
| 0.0 | blocked | 28.00 |
| 1.0 | **0.75** | 28.00 |
| 2.0 | 28.00 | 23.50 |

A 0.75-unit gap is narrower than the toon, so the region offered a corner and
not a middle — and the recordings say the bot took it. Over **179 door-leg
episodes** on disk that got within 8 units of their door (one vote each, the
closest pose):

| | n | median lateral | crosses the door plane? |
| --- | --- | --- | --- |
| Toon HQ `door_origin_0` | 99 | **+4.86** | no (−4.14) |
| Gag Shop | 33 | +0.37 | **yes** (+1.53) |
| pooled, excluding Toon HQ | 74 | −1.55 | — |

So there is no general right-hand bias to chase: pooled without HQ it is 9
right against 35 left and the sign varies per door. It is that building's
geometry.

The carve is **a disc on the door origin**, `DOOR_THROAT_RADIUS` 2.0, and each
word is load-bearing:

* **A disc, not a corridor along the normal.** At region-build time the outward
  direction is not known — `door_origins` gives every door of a landmark the
  building's single heading and only `resolve_approaches` discovers later that
  `hqTT`'s two doorways face opposite ways. A corridor carved "outward" would
  have gone into the courtyard for exactly the door this exists for.
* **2.0**, bounded from both sides: the toon needs more than `TOON_RADIUS` 1.2
  of half-width to pass, and the solid-building probe starts at 3.0 units in,
  which a 2.0 disc cannot reach.
* **The region may only grow INSIDE a throat.** `keep_reachable` builds it both
  ways and the carved version contributes only where it overlaps the discs.
  Without that bound the carve is not local: it reconnects slivers the fragment
  filter had dropped.

Result: Toon HQ's throat goes **0.75 → 3.50** at one unit out, **centred at
+0.00** at every depth, clearance at the door origin 0.00 → 1.40. Gag Shop and
Toon Hall are untouched. Region growth is +0.02% to +0.36% per zone, **zero
door approaches move**, the solid-building probe is byte-identical to before
the carve, recall goes up by 5 poses across the two zones with recordings, and
`evaluate_field_nav` is unchanged at 361/381 with ttc still 48/48.

**Two rules fell out of it, and both are general.** Nominal-first in
`resolve_approaches` is not an ordering, it means *prefer outward, always* —
picking the nearer standoff across the two directions instead moved **89**
doors onto a 2.5-unit standoff INSIDE their building, because a building is not
solid here (its floors are walkable and only the façade line is subtracted, so
the first point past the wall's buffer is always the closest). And **a
standoff may not land in another doorway's throat**: Donald's Dock's two Toon HQ
doorways are 10.3 units apart, `_STANDOFFS` reaches 10, so door 0's furthest
standoff sat 0.33 units from door 1's origin — unreachable before only because
that doorway was sealed — and nominal-first took it, moving the approach 14
units onto the far side of the building. `validate_world`'s solid-building
probe caught it, and skips a probe landing in a neighbouring doorway for the
same reason.

#### What the camera baffles did NOT fix, which was the other half of the report

Toon HQ being "entered at the corner of the door, not the centre" is **not** the
baffles, and the flipped normal on `door_origin_0` is **not** a bug.

`hqTT` has two doorways 18 units apart on the same diagonal **facing opposite
ways**, while a DNA landmark has one heading — so `door_origins` hands both
doors the same outward normal and `resolve_approaches`' inward search flips one
back. Along that axis, distinct recorded Toontown Central poses run **191** at
the flipped standoff, 234 two units out and 88 one unit out, against **0 or 1
per unit** across the whole 20 units the nominal normal points down. The flip is
the right answer; the two doors carrying opposite stored normals is correct.
(The obvious per-door discriminator is a trap: `door_origin_0`'s own node
heading is 180°, which predicts the flip exactly — and so does the TTC **gag
shop**'s single `door_origin`, whose *unflipped* approach is the live-tested one.
Two data points, contradictory.)

What genuinely pinches that door is `hqTT_inner_sphere_collision`: radius 9 at
(30.95, 31.28), mask `0x1`, **no camera bit**, whose disc buffered by
`TOON_RADIUS` reaches ~1.3 units past `door_origin_0`. So the walkable throat in
front of the HQ door was a ~1-unit sliver — the hand-graphed node in it has
clearance exactly **1.00** — and 88 recorded poses sit inside what the region
calls solid. The sphere is a real barrier over most of its extent (no recorded
pose has ever been in the courtyard it seals) and only its curvature overshoots
the doorway, so it is **not deleted**: `door_throats` above unseals the doorway
and leaves the courtyard sealed.

`resolve_approaches` now records `approach_mirrored` per door and prints a NOTE,
so a silent flip can never again look like a normal extraction. Every zone flips
exactly one door and it is Toon HQ's `door_origin_0` each time.

#### `APPROACH_MARGIN` — `shapely.contains` is not the mask the bot steers on

`WalkableRegion` rasterises at `DEFAULT_CELL` 1.0 and asks the **cell**, so a
point a hundredth of a unit inside a polygon edge is contained in the extractor
and blocked in the bot. The Brrrgh's Pet Shop shipped exactly that: an approach
`validate_world` passed and `FlowField` called unreachable. Standoffs now prefer
one clear of the boundary by a cell — a **preference with a fallback**, like the
main-body rule, because a door whose only standoff hugs an edge is still a door.
Measured by re-extracting with and without: **four doors move, all in the four
newly extracted playgrounds**, each by one standoff. Nothing in Toontown
Central, its three streets, or Donald's Dock moves at all.

### Hazards are named, never inferred from geometry

`HAZARD_PROPS` — the fishing spot (17 of them) and the party gate. Walking onto
one opens a UI or changes zone, and either way the F1 panel goes and the run is
lost until a watchdog fires. The graph never had the problem because a drawn
corridor simply did not go there; a field plans the whole zone, so it has to be
told.

They are **not** identified by height: the dock is a raised platform and the
gate sits at 2.6. z identifies neither.

**And the code is matched by PREFIX, since 2026-08-08.** A dock board's code
carries the hood: Toontown Central, Donald's Dock, Daisy Gardens and Minnie's
Melodyland ship `fishing_spot`, The Brrrgh `fishing_spot_BR`, Donald's
Dreamland `fishing_spot_DL` — and four of the six playgrounds add three or four
`fishing_spot_extra*` boards on top. The exact-match table knew one spelling of
six, so every `_extra` board and both hood-suffixed sets were unguarded,
including **four already sitting in `data/world/donaldsdock.json`**. The counts
now: ttc/sillystreet/loopylane/punchlineplace/daisygardens 4 each,
minniesmelodyland/thebrrrgh/donaldsdreamland 7, donaldsdock 8.

They are applied at **both** layers, deliberately (`navigate_mission._hazard_cost_for`,
`NavigationResources.masked_region`):

* a **cost** bump the FIELD reads, so the route gives the dock a wide berth;
* a **mask cut** the `GapPlanner` reads, so an avoidance arc around a cog cannot
  choose a gap that crosses the dock.

Either alone leaves one of the two ways onto the boards open. A cost and not a
hole, though — a keep-out big enough to cover the boards can also **sever a
zone**, and a severed zone is an unroutable leg. And when the leg's business
IS the hazard (a fishing trip), that hazard is skipped.

### Interiors — the same pipeline, from a model instead of a scene

**2026-08-07.** A building's inside is one shipped `.bam` read in its own local
frame, and that frame **is** the frame the F1 panel reads indoors — no
placement, no rotation, no registration, exactly as for a street.
`extract_world.INTERIORS` names seven shells; `extract_interior` reads them.

| key | model | room area |
|---|---|---|
| `indoor0` | `toon_interior` ∩ `toon_interior_2` | 184.6 |
| `indoor1` | `toon_interior_L` | 159.5 |
| `indoor2` | `toon_interior_T` | 232.1 |
| `gagshop` | `gagShop_interior` | 292.0 |
| `petshop` | `PetShopInterior` | 598.9 |
| `toonhq` | `HQ_interior` | 3135.6 |

The key is the graphs.json key, which is the whole of the integration:
`region_for_leg` keys the extracted world on `leg.graph_name`, so writing
`data/world/indoor1.json` is what turns that room's legs onto the field.

Three of the street pipeline's rules change, and each was measured into place:

* **The room is the component the SPAWN is in, not the largest one**
  (`room_of`). An interior's walls trace the room's perimeter while its floor
  polygon runs on underneath and past them, so subtracting the walls leaves the
  room beside slabs of floor from outside it — and outside is bigger. `main_body`
  picks the wrong side of the wall for **five of the seven** shells
  (`toon_interior` is 230.9 of room against a 268.1 offcut). The spawn is the
  one point in an interior known to be standable without asking the geometry,
  because the game puts the toon there.
* **`low_ground` is not computed.** Toon HQ's floors run to z = -5 in the sunken
  middle, and the waterline that separates a TTC pond from the road at -0.5
  would call that whole room a lake. There is no water in any shipped shell.
* **Two shells can be the same navigation problem, and then the region is their
  INTERSECTION.** `toon_interior` and `toon_interior_2` are different rooms with
  *identical* `door_origin` and `npc_origin_0`, so the toon lands on the same
  spawn in both and `match_interior` — whose only evidence is the spawn — can
  never separate them. The intersection is the only mask true whichever room the
  toon is really in; a union would let the field route through a wall of the
  other. It costs 46.3 square units at the edges and nothing on the walk.

#### The three labelled points

`data/world/<interior>.json` carries a `labels` map keyed on `graph_io`'s own
interior vocabulary, so a `LabelTarget` resolves against either source with the
same string. `WalkableRegion.point_by_label` reads it and `_target_point`
prefers it, the same way it already prefers an extracted door approach.

* **`exit`** — `door_origin`, stepped inward until the region accepts it. 1.5
  units on every shell.
* **`npc`** — `npc_origin_0`, stepped along its own facing until the region
  accepts it, which is 0.0 when the toon can reach the NPC itself. That was a
  **decision**: walking into an NPC is how you talk to one, and the standoff
  that keeps the toon from trying to occupy the same square is the leg's
  `INTERIOR_ARRIVAL_RADIUS` (2.5), not the extractor's. The points land 0.42 to
  1.23 units from the nodes somebody hand-placed by standing there, so
  `npc_interaction`'s timing sees the geometry it has always seen.
* **`expected-spawn`** — `door_origin` plus a fixed offset in the door's own
  frame, `SPAWN_INWARD` 4.8177 and `SPAWN_RIGHT` 1.1915. **Fitted, then
  confirmed where it was not fitted.** The fit is the three hand-recorded
  `expected-spawn` nodes (4.8371/1.1849, 4.7975/1.2170, 4.8186/1.1727 — worst
  residual 0.033 units, which is one frame's OCR noise). The confirmation is
  every recording on disk: the first indoor pose of a visit is the derived
  spawn to **0.01 units**, in all five graphed interiors including `toonhq` and
  `gagshop`, *which never recorded a spawn node at all*. Those two fall back to
  their `exit` doormat today — 2.4 units out for the gag shop and **8.5** for
  Toon HQ.

#### What it does NOT do

**It does not replace `match_interior`.** Extraction says what a layout looks
like inside; it cannot say what is behind a door — *except where the DNA says
so outright*, which is the 2026-08-09 exception below. Wherever
`graph_io.interior_candidates` answers anything at all it is still what
answers, and `task_missions.world_interior_spawns` only swaps in a better spawn
for each candidate — so it can add precision and never remove a candidate.

**And it does not tighten the match, because the separation was never the
extractor's to set.** The spawn is a fixed offset from a door origin, so the
distance between two spawns is the distance between two door origins, which is
the game's. The closest UNNAMED pair goes 4.194 → **4.14 units** against
`DEFAULT_SPAWN_MARGIN` 2.0 — 1.10 → **1.07** units of read-error budget, i.e.
unchanged. What changes is *accuracy*: the recorded spawns carried one frame's
OCR error each, and `toonhq`/`gagshop` had no spawn at all.

`extract_world` prints the separation every run, because a new shell landing on
top of an old one is a layout the bot can never identify and that has to be
loud. It is already loud: `gagshop` and `indoor0` share a `door_origin` and
therefore a spawn to **0.00 units**. Nothing breaks, because a door that NAMES
its interior is never offered to the matcher (`graph_io.named_interiors`) —
which turns that exclusion from a nicety into the thing holding NPC-building
identification up.

#### A door in a zone with no hand graph (2026-08-09)

Live, four runs drove `Visit | Donald's Dock / Pet Shop`, entered the **right**
door (`entry_crossing: expected`) and then stood motionless inside the real Pet
Shop for ~45 s on *"inside -- no graphed interior for this door (read 1.2,
-14.9)"*, resetting until the budget was spent. That read is `petshop.json`'s
own `expected-spawn` `[1.19, -15.07]` **to 0.17 units**: the answer was on disk
and nothing asked for it. Three things were wrong, each a rule that had been
right for the case it was measured on.

* **The shell was derived by the wrong rule for a SPECIAL building.**
  `interior_shell_for_zone` reproduces the client's random `TI_room` draw,
  measured 8-of-8 over recorded visits to NPC *buildings*, and was then applied
  to every landmark — so all **66** special doors got a random NPC room.
  `SPECIAL_INTERIOR_SHELLS` keys on the DNA `building_type` first
  (`hq`→`toonhq`, `gagshop`→`gagshop`, `petshop`→`petshop`), because
  open-toontown's `DistributedBuildingMgrAI` hands those blocks to their own
  building AIs, which each load one model by name. Donald's Dock has five doors
  and every one is special, so all five said `indoor0`. **A clothing shop is
  not one of them** — there is no `DistributedClothshopInterior`, the manager
  does not special-case the type, and TTR ships no clothing-shop interior model
  at all (`clothshopTT` and its five siblings are facades, alongside
  `PetShopExterior_*`), so it draws a `TI_room` like any NPC building.
  `kartshop` and Toon Hall (category `TI_hall`, picked on the ZONE, not the
  type) answer **None**: their interiors are real models nobody has extracted,
  and None keeps the visit in the park-for-the-user path rather than naming a
  room the bot cannot see. 61 doors in 24 zones changed shell; nothing else in
  `data/world` moved and `validate_world` is byte-identical.
* **An empty candidate pool refused instead of asking.**
  `interior_candidates_for_door` returned `{}` the moment there was no
  `door_node`, which is every door in a zone `graphs.json` has no entry for.
  It now falls back to `extracted_interior_candidate(shell)` — guarded, because
  naming a room nothing can route in is worse than parking: a shell with a
  `graphs.json` entry is judged by **that** entry (`interior_problems` refuses
  a half-graphed one exactly as the graph pool does), and a shell with none
  needs an extracted region carrying `npc`, `exit` and `expected-spawn`.
  Nothing is narrowed and nothing is chosen between, so it is deliberately not
  behind `--interior-from-zone`: an empty pool has nothing to narrow.
* **An interior with a region and no hand graph could not be steered at.**
  Both indoor missions aim at a LABEL, and `LabelTarget.resolve` raises on the
  empty graph an ungraphed zone gets. `InteriorLabelTarget` gives it
  `StandTarget`'s node-or-point shape: the graph is asked FIRST, so all five
  graphed rooms resolve to the same node id, the same route and the same
  arrival as before (asserted per room per label), and only a label the graph
  cannot name resolves to the target itself carrying
  `region.point_by_label(...)`. It is in `POINT_TARGETS`, so `_target_point`
  reads its point and `--nav graph` refuses it by name.

Donald's Dock's **Gag Shop** and **Toon Headquarters** became drivable on the
first change alone — `gagshop` and `toonhq` already have `graphs.json` entries —
and the **Pet Shop** on all three. Offline: both `petshop` legs plan, the field
is finite from the spawn to `npc` and to `exit`, and `evaluate_field_nav --zone
petshop` drives 4/4. **Not driven live.**

#### Measured

`python -m tools.validate_world --zone indoor1` and `-m tools.evaluate_field_nav`
both understand interiors now. Recall is against every recorded indoor pose,
counting a pose as a claim about the room only if it is within 8 units of it —
a street has sibling regions to explain a transition frame away with and an
interior has none, because every interior is drawn around the origin.

| | recall | closest recorded pose to `npc` | drives arrived |
|---|---|---|---|
| indoor0 | 126/127 (99.2%) | 0.95 | 4/4 |
| indoor1 | 648/702 (92.3%) | 0.10 | 4/4 |
| indoor2 | 554/561 (98.8%) | 0.10 | 4/4 |
| gagshop | 1239/1243 (99.7%) | 0.00 | 4/4 |
| toonhq | see FM-84 | 1.42 | 4/4 |
| petshop | — (never visited) | — | 4/4 |

**Toon HQ is the one that needed arguing** and its write-up is FM-84. Short
version: `HQ_interior` models the officers' counter as a hole in the floor
ringed by `counter_collisions`, the recorded walking poses stop dead at the
counter face exactly where the region says they should, and the 51,036 ticks
*inside* the ring arrive by a single-tick jump of 5.6-11.1 units — the game
places the toon beside the officer when the conversation starts. So the region
is right and the hand `npc` node, which sits inside the desk, is a spot no walk
can reach. What that leaves is an arrival question: the old goal was
unreachable and therefore completed only on the placement, and the derived one
is reachable and completes about a unit earlier.

20/20 simulated drives arrive, both directions, from the spawn at the leg's own
2.5-unit radius. `indoor1`'s 54 misses are scattered on all sides of the room
at up to 8 units, which is the shape of a door-crossing frame rather than a
hole — no cluster, and the labels are reached to a tenth of a unit.

**Nothing here has been driven live.** The graph fallback is per leg, the hand
interior graphs are untouched, and `--nav graph` restores the old path whole.

### The names come from the game's own table

Not from the sign. `tools/building_names.py` pulls `TTLocalizer.zone2TitleDict`
out of open-toontown and `extract_world` joins it to a door **arithmetically** —
`interior zone = branch - branch % 100 + 500 + block`. The sign is kept beside it
as `sign` and is never what `task_resolver` matches. Full write-up:
docs/DOOR_NAMES_HANDOFF.md.

### What lands in `data/world/<key>.json`

`key`, `zone`, `kind`, `hood`, `source`, `bounds`, `area`, `walkable` (the
polygons), `low_ground` (measured, and read by nothing — above), `doors`,
`tunnels`, `hazards`, `obstacles`,
`battle_cells`, `fishing`. A door carries `building` / `sign` / `interior_zone` /
`npcs` / `approach` / `approach_walkable` / `approach_on_main_body` /
`approach_mirrored`; a tunnel carries a
derived `dest_key` (`linktunnel_tt_2226` → `loopylane`) beside the hand graph's
inconsistent `label`, so a zone with **no graph at all** is routable.
`fishing` is `{docks: [{code, x, y, walkable}], fisherman: {node, x, y, heading,
walkable}}` — the same boards the `hazards` list guards, under the other
question (see docs/FISHING.md "Where the pond lives").

Extracted today: `ttc`, `sillystreet`, `loopylane`, `punchlineplace`,
`donaldsdock`, and — since 2026-08-08, for their ponds — `daisygardens`,
`minniesmelodyland`, `thebrrrgh`, `donaldsdreamland`. **Nothing routes to those
four**: `street_playgrounds`/`supported_streets` read graphs.json and there is
no inter-playground router. A new zone is a `ZONES` entry and a re-run — see
docs/CROSS_TOONTOWN.md §5, and do not treat it as free.

Two things in the four new playgrounds want a look before anyone drives them.
**Minnie's Melodyland's pond is off the region**: all seven boards sit
0.74–0.75 units outside it and the fisherman 1.13, so a fishing leg there would
refuse today (every other playground's boards and fisherman are inside).
And `evaluate_field_nav` arrives 21/21 in Daisy Gardens, 15/16 in Donald's
Dreamland, 18/21 in Minnie's Melodyland and 16/21 in The Brrrgh — the failures
are Toon HQ and Pet Shop approaches, i.e. the same shape as Donald's Dock's,
which has been in this list since 2026-08-06 and is likewise unrouted.

An INTERIOR writes the same keys, with `doors`/`tunnels`/`hazards`/`low_ground`
empty and three more: `labels` (the `exit` / `npc` / `expected-spawn` points),
`npcs` (every `npc_origin` with its stand point, so a two-counter shop is
visible in the data) and `door_origins`. See "Interiors" below.

---

## The live path

### `world_region.WalkableRegion` — a raster, not the polygon

It answers the two questions steering already asks of a `CorridorArea`:

    area.contains(point)        -> bool
    area.boundary_margin(point) -> float

That is the whole integration surface. A shapely `contains` on a 3 000-vertex
multipolygon costs ~40 µs; VFH probes two points per bearing bin, and the bins
plus the cruise gate come to ~90 queries a tick — 4 ms of a ~33 ms budget spent
asking where the pavement is. A **1-unit occupancy grid** answers in a numpy
index (~1 µs), and a Silly Street grid is 400x610, under a megabyte. The cost is
quantisation: a point within half a cell of the boundary can read either way,
far below the OCR's own noise and an order of magnitude below the toon radius
the region is already inset by. `clearance` comes free — one
`cv2.distanceTransform` over the mask.

### `field_planner.FlowField` — the cost is shaped, or it hugs corners

Step cost rises as clearance falls (`WALL_WEIGHT` 3.0 at zero clearance, 1.0
beyond `WALL_COMFORT` 6.0), so the cheap line runs down the middle of the road
while the sidewalks stay available at a mild premium. That is the difference
between "the toon may use the whole street" and "the toon will scrape the
buildings", and it is one multiplier rather than a steering rule.

**Coarsening the field is a trap.** A 2-unit field is 4x cheaper (110 ms against
400) for a bearing identical to within a degree, which looks free — but
down-sampling has to take the block MINIMUM or it bridges walls thinner than the
stride, and a block minimum is an erosion. The region is ALREADY inset by the
toon radius, so a passage that survives into it is exactly wide enough; eroding
again closes real ones. On the TTC playground stride 2 severed the Gag Shop door
and the Goofy Speedway tunnel from the rest of the zone. **400 ms once per leg
is the cheaper mistake.**

### `field_follower.FieldFollower` — the same contract, none of the reflex

Same output type (`ControlCommand`), same sign convention (positive
`heading_error` = steer LEFT), so `street_runtime.apply_heading_bias`, the
avoidance merge identity `heading_bias := chosen_target_bearing −
route_heading_error`, the recorder, replay and the visualizer are all unaffected
— they consume the command, not the thing that produced it.

The cruise gate survives the change (near alignment the bearing still jitters
within the deadband and would chatter the turn keys), but its test is now
field-native: the current facing must stay on walkable ground with margin AND
actually reduce the cost-to-go.

### The one line that is the entire cog-avoidance integration

```python
def walkable_areas(self, command):
    return (self.region,)
```

`build_steering_context` asks `follower.walkable_areas()`; `GapPlanner._wall_blocks`
builds its per-bin wall histogram out of `any(area.contains(p) for area in
context.walkable)` and **never looks inside an area**. So handing it the region
instead of two drawn rectangles changes what the histogram SEES without changing
a line of the histogram. Cog avoidance, `AvoidanceState`, the recorder and
replay are untouched — they consume the `ControlCommand`, not the thing that
produced it. What changes is that a gap over the far sidewalk is now a real gap.

**Do not "improve" that seam.**

The dashboard is the one consumer that had to learn the difference, and only in
order to DRAW it: `GraphVisualizer` shades the walkable region and the field's
traced line in place of corridor rectangles, cached on the region object's
identity since it never changes within a zone (docs/DASHBOARD.md).

Since 2026-08-07 the region is also what the map column is FITTED to, and the
hand graph is not drawn on top of it — a 20-unit room and a 700-unit street
cannot share a viewport rule keyed on hand-placed nodes, and `graphs.json`'s
door positions are the disagreeing older opinion. `WalkableRegion.bounds` is
kept for it. A leg with no region still draws the graph, captioned as the
fallback it is; docs/DASHBOARD.md "The map column".

### A door is entered on the door's own axis, not on the field's last bearing (2026-08-08)

The other half of "the bot cannot walk into Toon HQ", and it is **not** in the
follower — it is in `tunnel_tick`, one state later.

`ENTERING_TUNNEL` is entered on a proximity event (`observation.arrived`) and
then holds **forward, blind**, on whatever heading the toon happened to carry.
A door leg's goal is the extracted approach point, 4 units out on the normal,
and the field follower's `arrival_radius` is 6.0 — so arrival can fire ten
units short of the doorway, pointing anywhere. Measured over every recording on
disk (`python -m tools.measure_door_entry`), at the tick the runner declared it
had arrived at the mouth of Toontown Central's **Toon HQ**: median **5.15 units
outside the door plane**, aimed a median **63°** off the way in, and **38 of
199** of those entries produced a zone transition. The rest walked past, hit
`ENTRANCE_ESCAPE_DISTANCE`, replanned and came back — five bounces per visit,
and a leg that takes 60–78 seconds where it should take fifteen.

The sequencer that fixes this already existed (`DoorEntry` / `door_entry_command`:
walk to a standoff, rotate in place until square, then push straight in) and the
recordings say it works — on the streets, where it runs, Cast Iron Kites
transitions 21/33 and every other door 1/1 to 5/5. **It was gated off for
exactly the doors that need it most.** `door_entry_applies` excluded playgrounds
and interiors, and the reason was never the plaza: it was that
`navigation.door_standoff` infers a street-side perpendicular from the door
node's graph edges, and a plaza has no street to be perpendicular to.

That reason evaporates once the door's facing is **read** instead of inferred.
`door_entry_from_world` builds the sequencer from the extracted `Door` —
the DNA's own outward normal, and an approach point already chosen against the
walkable mask — so it works on a playground door, and on a door the hand graph
never recorded at all. `door_entry_applies` survives as the fallback gate for
zones with no extracted world (and for `--nav graph`, where `region_for_leg`
returns None and nothing changes). Interiors are excluded for free: an interior
payload carries labels, not doors, so the lookup finds nothing.

Two details are load-bearing. **PUSH aims at the extracted origin, not at the
graph node** — a hand-placed door node sits wherever somebody stood, up to 7.1
units off in Toontown Central, and PUSH aims straight at what it is handed. And
**a door with no usable normal abstains** rather than being aimed at, which
keeps an extraction that could not name a facing on the old hold.

Scored by replaying every recorded `ENTERING TUNNEL` entry pose through
`advance_simulation` under both entry paths — `measure_door_entry --simulate`.
"Entered" means reaching 1.5 units past the door plane within 1.75 of centre;
the 9 poses already in the doorway are dropped, since they would score for both
arms on the first tick:

| door | was | now |
| --- | --- | --- |
| ttc Toon HQ | 41/199 (21%) | **191/199 (96%)** |
| ttc Gag Shop | 2/39 (5%) | **37/39 (95%)** |
| loopylane Cast Iron Kites | 21/38 (55%) | **38/38 (100%)** |
| ttc Toon Hall / School House | 0/5 | **5/5** |
| the other seven street doors | 19/27 | **19/27** |
| **all** | 83/308 (27%) | **295/308 (96%)** |

`into a wall` 143 → 10, `walked away` 27 → 0, and corner entries 55 → 3. No door
is worse. `evaluate_field_nav` is untouched by this part, which it must be — the
follower is a separate change, below.

##### ALIGN faces down the AXIS, not at the doorway

The first cut of this aimed ALIGN at the door origin, and that is a point, not a
direction. Arrival at the mouth is a proximity event, so it fires with the toon
wherever it happens to be — and on the TTC gag shop **every one of the 39
recorded entries is already level with or past the doorway**, where "turn to
face that point" is a turn sideways or a turn round to face back out. Aiming at
a point `DOOR_ALIGN_THROUGH_UNITS` further along the same axis asks for the
direction instead. Same heading from the standoff, to the degree, so nothing
about the streets that already worked changes; 84% → **96%** entered and 40
corner entries → 3, at an identical tick cost (paired median delta +0.0). It is
a plateau, not a peak: 2.0 and 4.0 score the same and it decays gently above
6.0, because aiming far enough ahead makes the approach parallel to the lane
instead of converging into it.

Something that did NOT work, so it does not come back: ending APPROACH early for
a toon already inside the doorway's lane. It sounds like the fix for the same
problem and it measured **84% → 66%** — because without the axis aim it just
skips to an ALIGN that is pointing the wrong way, and the retreat it was meant
to save was never there in the first place (median 1–3 ticks per entry, max 9,
and the axis fix cuts even that).

### The stop-to-turn cone: a wide cone is a wide turn (2026-08-08)

`FieldFollower.STOP_TO_TURN_ANGLE`, which is the constant that decides whether
the toon **arcs** round to the field bearing or **turns onto** it. 60.0 was
inherited unmeasured and is 5° wider than the graph follower it was said to
match.

Measure it PAIRED — `tools/sweep_field_follower.py`, which compares only the
pairs both configs arrive at. This matters more than it sounds: an unpaired
total is dominated by which drives happened to finish, and read that way the
sweep looks non-monotonic and noisy, which is what an earlier pass concluded
and it was wrong. Paired, over all 246 door→tunnel pairs in the four graphed
zones:

| cone | arrived | median ticks | clearance | drives ending closer to a wall |
| --- | --- | --- | --- | --- |
| 35 | 243/246 | −30 | +0.40 | 1 |
| 45 | 245/246 | −16 | +0.00 | 2 |
| **50** | **246/246** | **−10** | +0.00 | 4 |
| 55 | 246/246 | −6 | +0.00 | 6 |
| 60 | 244/246 | 0 | 0.00 | 0 |
| 75 | 245/246 | +4 | +0.00 | **21** |
| 90 | 246/246 | +1 | +0.00 | **21** |

Monotone in both directions, and it settles the question the opposite way from
the obvious guess: **tightening is what costs less time.** The ticks saved by
not walking the long way round outweigh the ticks spent standing still, and the
arc is also what puts a drive out by the shopfronts — widening leaves 21 drives
nearer a wall and buys nothing. 50.0 rather than the faster 35/45 because
arrivals are the floor: it is the tightest value that arrives on all 246, which
shipped did not.

`steering_deadband` (4–12) and `lookahead` (6–12) were swept the same way and
move neither ticks nor clearance; `lookahead` 10.0 does sit just under a cliff
(14.0 → 207/246, 18.0 → 195/246), which is worth knowing but is not a reason to
change it.

#### …but it widens again near the goal, and that is an INTERIOR fix

`STOP_TO_TURN_NEAR_ANGLE` 60.0 inside `STOP_TO_TURN_NEAR_DISTANCE` 12.0.
Tightening is only free while there is road left to save. Close in, the field
bearing swings hard for one step of displacement, and a tight cone turns every
swing into a stop-and-rotate. On streets this is **worth exactly nothing** —
0, 8, 12 and 16 units of near-radius give byte-identical ticks and clearance —
and on the smallest goals there are it is the difference between driving and
not: an interior is a room narrower than a street's arrival radius, and the
flat 50 stalls `indoor2`'s spawn-to-exit walk outright, 600 ticks against 29.
Say that plainly rather than dressing it up as a general improvement.

It is a step, not a ramp, because a ramp needs a shape nobody has measured; the
two ends are measured and the crossover is `cruise_hold_off_distance`'s own
radius, which makes the same claim about the same ground.

`FieldFollower.stop_to_turn_angle` is therefore **the threshold in force for
the last `update`**, not a constant. It has to be:
`street_runtime.apply_heading_bias` reads it off the follower and re-derives the
forward key from it on the same tick, so reporting the far-field number while
the toon is two units from its goal would let avoidance hold forward through a
turn the follower had just refused — two authorities disagreeing about one key,
which is the shape of both deadlocks recorded in `FieldFollower.update`.

`evaluate_field_nav`, like for like against the flat 60: **361/381 → 364/381**.
ttc 48/48, sillystreet 88/88, loopylane 62/62 all unchanged; **punchlineplace
46/48 → 48/48**, thebrrrgh 16/21 → 18/21, donaldsdock 23/32 → 24/32; and two
losses, donaldsdreamland 15/16 → 14/16 and minniesmelodyland 18/21 → 17/21, both
in playgrounds nothing can route to yet. Every interior stays 4/4.

#### Cog exposure, as far as offline can take it

There is one honest offline proxy and it is already in the data: the DNA names
the 20×20 **battle cells** a street fight is held on, and `extract_world` writes
them to `data/world/<zone>.json`. A follower constant cannot move the route (the
field is unchanged), so the only way it can change cog exposure is by changing
how long the toon spends and where — which is what ticks spent standing inside a
battle cell counts. Over the same 246 paired drives, against the new 50:

| cone | ticks | cog-cell ticks |
| --- | --- | --- |
| 35 | −21 | −3.8% |
| 45 | −6 | +0.2% |
| **50** | 0 | 0 |
| 55 | +4 | +2.3% |
| 60 (was shipped) | +10 | **+4.1%** |
| 75 | +17 | −4.6% |
| 90 | +16 | −9.1% |

So **60 → 50 lowers it by 4%**, which is the direction the constraint needed.
But read the bottom of the table before generalising: 75 and 90 lower it too,
while being 16–17 ticks slower and leaving 88–89 drives nearer a wall. The proxy
is not monotone in the cone because two effects fight — a longer drive is more
total exposure, and *stopping to turn inside a cell* is more exposure in that
cell — so "tighter is safer" is not a rule this supports. What it supports is
the one comparison that matters: the value being replaced is worse.

**It is still a proxy.** A battle cell is where a fight is HELD, which is
correlated with where cogs walk but is not a cog; the simulation has no cogs, no
avoidance running and no other toons. And `apply_heading_bias` re-derives the
forward key from this same threshold applied to the avoidance-BIASED error, so a
tighter cone also makes the toon square up before walking into a chosen gap —
reasoned to be the safe direction, and ~0.1 s of extra pause at the measured
91 deg/s, but not measured. The real check is an injected cog hunt scored with
`tools/ab_nav_report.py`.

#### The arrival radius, which was NOT changed

A door leg takes `FieldFollowerConfig`'s 6.0 against a 4.0 standoff, which is
what lets arrival fire ten units out. Shrinking it is the wrong lever — it
trades a blind approach for a leg that struggles to arrive at all, on a goal the
field bearing is already wobbling around — and the sequencer's APPROACH phase
closes that gap by walking, which is what it is for.

**None of this has been driven live.**

### Falling back is per LEG, not per run

`NavigationResources.region_for_leg` returns `None` for interiors and for any
zone `extract_world` has not covered, and the caller plans that leg on the graph
instead. Nothing is refused for want of an extracted world. A door only the
extracted world knows (the TTC Library and its neighbours) resolves to a
`door_point` rather than a graph node — `--nav graph` refuses those **by name**,
rather than raising something that reads like a corrupt mission.

---

## Validation

Offline, no game, and each answers a different question:

    python -m tools.extract_world --zone <key>       # re-derive
    python -m tools.validate_world --zone <key>      # is the region RIGHT?
    python -m tools.evaluate_field_nav --zone <key>  # can you DRIVE it?
    python -m tools.plot_world --zone <key>          # look at it
    python -m tools.ab_nav_report <run>...           # score two live runs
    python -m tools.measure_door_entry [--simulate]  # do doors get ENTERED?
    python -m tools.sweep_field_follower --knob ...  # PAIRED steering sweep

`measure_door_entry` is the one that reads the recordings rather than the model.
Without `--simulate` it projects every door-leg episode on disk into the door's
own frame — one vote per episode, the pose CLOSEST to the door origin, episodes
that never got within 8 units dropped. Both of those rules are there because
getting them wrong produces confident nonsense: the deepest `along` instead of
the closest pose sweeps in poses from across the street (`along` is a
projection, so a toon 200 units up the road on the door's axis outscores one on
the doormat, and the pooled figures come out at ±230 units), and one vote per
TICK lets a toon that sat in one spot for 2 000 ticks drown out every clean
approach. With `--simulate` it drives every recorded `ENTERING TUNNEL` entry
pose to a verdict through both entry sequencers, which is how "the bot enters at
the corner" became the table above.

`validate_world` reports both directions, because containment is a necessary
test and not a sufficient one — a region covering the whole map scores 100%.
Recall is counted over **distinct** positions (a wedge episode freezes one
coordinate for hundreds of ticks) and excludes dead-reckoned poses (integrated,
not seen); precision is that every landmark's centre must NOT be walkable and
every door approach and tunnel mouth MUST be. It also diffs the extracted door
names against the hand graph's and **reports without resolving** — several of
those disagreements are the graph being wrong.

`evaluate_field_nav` is the one that catches what `validate_world` cannot.
Measured 2026-08-06:

| zone | arrived | note |
|---|---|---|
| sillystreet | 88/88 (100%) | |
| ttc | 45/48 (93.8%) | 3 fails are all → `goofyspeedway`, a zone nothing should route to |
| punchlineplace | 45/48 (93.8%) | |
| loopylane | (in the 274 total) | |
| **donaldsdock** | **16/28 (57.1%)** | extracted, passes every zone-generic test, **not drivable** |
| TOTAL | 256/274 (93.4%) | |

**`tools/replay_recording.py --rerun` is NOT on this list, and that is a known
gap.** It reconstructs the gap planner's walkable set from the manifest's
`graph_snapshots` — corridors and junction squares — because that is all a
manifest carries. Rerunning a model-driven recording therefore re-plans it under
the *graph's* idea of the street, silently: wrong wall wedges, wrong gap
choices, no warning. It stays trustworthy for `--nav graph` runs and for
cogs-only questions. Comparing navigators is `ab_nav_report` (which reads
recorded outcomes instead of re-planning); exercising the field is
`evaluate_field_nav`.

Donald's Dock is the warning in docs/CROSS_TOONTOWN.md §5 made concrete: 5/5
doors named, every zone-generic test green, and the Gag Shop approach
unreachable altogether. **A zone that passes `validate_world` can still be
undrivable.** Nothing routes there anyway — `street_playgrounds` still reads
`graphs.json` and there is no inter-playground router.

---

## What the graph is still for

`graphs.json` is not deprecated and Graph Studio is not retired:

* **Interiors — for the TARGETS and for Toon HQ, no longer for the region.**
  Since 2026-08-07 `indoor0/1/2` and `gagshop` drive on an extracted room
  ("Interiors" above) and their `expected-spawn` comes from the shipped model.
  What the graph still supplies is the leg TARGET — `LabelTarget("npc")` is
  resolved against the graph and only its POINT comes from the model — plus
  `toonhq`, which is held back (FM-84), and every interior nobody has extracted.
  Removing a hand interior graph is not yet safe: a leg with no graph entry
  cannot be built at all, because `apply_mission`, the door guard in
  `steer_leg` and the visualizer all reach for `nav.graphs[leg.graph_name]`.
* **Tunnel mouths and any unextracted zone** — the per-leg fallback above.
* **Door nodes**, wherever both sources know a door: the leg target resolves to
  the graph NODE, so those legs are driven byte-for-byte as they were.
* **Ponds** (`fishing*` + `fisherman` nodes), and the playground/street topology
  `street_playgrounds` and `_return_leg` read.

docs/GRAPH_SCHEMA.md and docs/GRAPH_STUDIO.md are current for all of that.

## Related

* docs/DOOR_NAMES_HANDOFF.md — the names, and the extracted world vs the hand graph.
* docs/CROSS_TOONTOWN.md — what a second hood needs (mostly data and re-runs).
* docs/GRAPH_SCHEMA.md — the hand graph's format and semantics.
* docs/FAILURE_MODES.md — FM-2, FM-4, FM-7, FM-8, FM-14 (avoidance); FM-23,
  FM-72 (the corridor the field removed).
* docs/TTC_NAVIGATION.md — `navigate_ttc.py`, the standalone single-graph
  navigator. Not the driving path.
