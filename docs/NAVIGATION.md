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

### Hazards are named, never inferred from geometry

`HAZARD_PROPS` — the fishing spot (17 of them) and the party gate. Walking onto
one opens a UI or changes zone, and either way the F1 panel goes and the run is
lost until a watchdog fires. The graph never had the problem because a drawn
corridor simply did not go there; a field plans the whole zone, so it has to be
told.

They are **not** identified by height: the dock is a raised platform and the
gate sits at 2.6. z identifies neither.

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
like inside; it cannot say what is behind a door. Which interiors a door could
lead to is still `graph_io.interior_candidates`, and
`task_missions.world_interior_spawns` only swaps in a better spawn for each
candidate — so it can add precision and never remove a candidate.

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
`battle_cells`. A door carries `building` / `sign` / `interior_zone` / `npcs` /
`approach` / `approach_walkable` / `approach_on_main_body`; a tunnel carries a
derived `dest_key` (`linktunnel_tt_2226` → `loopylane`) beside the hand graph's
inconsistent `label`, so a zone with **no graph at all** is routable.

Extracted today: `ttc`, `sillystreet`, `loopylane`, `punchlineplace`,
`donaldsdock`. A new zone is a `ZONES` entry and a re-run — see
docs/CROSS_TOONTOWN.md §5, and do not treat it as free.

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
