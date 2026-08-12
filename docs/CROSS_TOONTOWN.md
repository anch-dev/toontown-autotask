# Walking across Toontown

**Where we are (2026-08-10).** The bot plans routes across the whole game. All
thirty outdoor zones are extracted, the four tables that said "the playground is
Toontown Central" are derived rather than listed, routing reads the extracted
world beside `graphs.json`, and `task_missions._prefix`'s fifth case — the toon
is in another hood — is a walk over the game's own tunnel graph instead of a
refusal.

**DRIVEN LIVE ONCE, 2026-08-08, and it worked in one direction.** Toontown
Central → Punchline Place → Barnacle Boulevard on foot, including a leg planned
and driven on the extracted region with **no hand graph at all**, ending inside
the building it was sent to. The walk BACK failed, and not for a routing
reason: **the toon fell in Donald's Dock harbour and drowned.**

**That is FIXED, and the fix is a lookup rather than a threshold: the game
NAMES its water** (§8 below). The harbour and every pond are cut out of the
walkable region, so they are a hole in the mask exactly like a wall.
`evaluate_field_nav` goes **1 243 → 1 245 of 1 269** and Donald's Dock itself
**24/32 → 26/32**, with every Toontown Central zone unchanged.

**DRIVEN LIVE 2026-08-09, and only the OUTER half of it held.** The two runs of
§8 do not drive off the dock lip, which is what the cut was built to stop. But
a fuller evening on the same zone put the toon in the water repeatedly, and the
water it swims is the harbour floor **under** the dock — 4 977.6 sq units of
`low_ground`, all of it inside the walkable region, lying across the middle of
the playground. **FM-90.** *Believed: "the water cut held" for these legs.
Measured: 783 DRIVING and 50 ENTERING TUNNEL ticks reading z < -5 across the
2026-08-09 Donald's Dock recordings.* §8 is corrected in place below.

Two more blockers in the same zone, neither of them water: whole buildings come
out non-solid because their only wall collision is camera-masked (Barnacle
Boulevard loses **19 of 20**), and 146 floating-point water crumbs were fencing
the playground off from itself and eating six real fences (**FM-89**, fixed
offline, not driven). Read §8 and "What the live runs of 2026-08-09/10 found"
before working this zone.

**Transport is WALKING.** Toontown is one connected walking graph — every hood,
every Cog HQ entrance and every minigame hub is reachable on foot through
tunnels, and the DNA names all of them. Nothing in the navigation stack changed:
the flow field, `GapPlanner`, the follower and the door guard all work on any
region handed to them, and a cross-hood route is the same playground→tunnel leg
the bot already drove, once per zone crossed.

**The map teleport is still parked, deliberately** — see the bottom.

---

## Toontown's walking topology, derived from the DNA

Every tunnel in the game, read off `linktunnel_*` prop names. Nothing here is
guessed, and `tests/test_world_index.py` asserts the whole table against the
extracted data:

| zone | dna | tunnels lead to |
|---|---|---|
| **Toontown Central** 2000 | `toontown_central_sz` | 2132 · 2226 · 2301 · **gs/8000** |
| Silly Street 2100 | `toontown_central_2100` | tt/2000 · **dg/5138** |
| Loopy Lane 2200 | `toontown_central_2200` | tt/2000 · **mm/4101** |
| Punchline Place 2300 | `toontown_central_2300` | tt/2000 · **dd/1127** |
| **Donald's Dock** 1000 | `donalds_dock_sz` | 1101 · 1225 · 1301 · **oz/6000** |
| Barnacle Blvd 1100 | `donalds_dock_1100` | dd/1000 · **tt/2340** |
| Seaweed St 1200 | `donalds_dock_1200` | dd/1000 · **dg/5242** |
| Lighthouse Ln 1300 | `donalds_dock_1300` | dd/1000 · **br/3101** |
| **Daisy Gardens** 5000 | `daisys_garden_sz` | 5102 · 5201 · 5301 |
| Elm St 5100 | `daisys_garden_5100` | dg/5000 · **tt/2131** |
| Maple St 5200 | `daisys_garden_5200` | dg/5000 · **dd/1201** |
| Oak St 5300 | `daisys_garden_5300` | dg/5000 · **sellhq/11000** |
| **Minnie's Melodyland** 4000 | `minnies_melody_land_sz` | 4127 · 4222 · 4340 |
| Alto Ave 4100 | `minnies_melody_land_4100` | mm/4000 · **tt/2201** |
| Baritone Blvd 4200 | `minnies_melody_land_4200` | mm/4000 · **br/3201** |
| Tenor Terrace 4300 | `minnies_melody_land_4300` | mm/4000 · **dl/9150** |
| **The Brrrgh** 3000 | `the_burrrgh_sz` | 3126 · 3233 · 3301 |
| Walrus Way 3100 | `the_burrrgh_3100` | br/3000 · **dd/1329** |
| Sleet St 3200 | `the_burrrgh_3200` | br/3000 · **mm/4201** |
| Polar Place 3300 | `the_burrrgh_3300` | br/3000 · **lawhq/13000** |
| **Donald's Dreamland** 9000 | `donalds_dreamland_sz` | 9101 · 9201 |
| Lullaby Ln 9100 | `donalds_dreamland_9100` | dl/9000 · **mm/4301** |
| Pajama Place 9200 | `donalds_dreamland_9200` | dl/9000 · **cashhq/12000** |
| **Goofy Speedway** 8000 | `goofy_speedway_sz` | **tt/2000** |
| **Acorn Acres** 6000 | `outdoor_zone_sz` | **dd/1000** · **gz/17000** |
| **Golf hub** 17000 | `golf_zone_sz` | **oz/6000** · **bosshq/10000** |
| Cog HQs 10000/11000/12000/13000 | `cog_hq_*_sz` | (no outbound linktunnels) |

Two things fall out of it, and both are now enforced by code rather than noted:

* **Donald's Dreamland is the deep one.** Its only way in is Tenor Terrace, so
  `world_index.route("ttc", "donaldsdreamland")` is
  `ttc → loopylane → altoavenue → minniesmelodyland → tenorterrace →
  lullabylane → donaldsdreamland`. Everything else is two or three hops.
* **A Cog HQ courtyard is a ONE-WAY DOOR.** You enter from Oak Street / Polar
  Place / Pajama Place / the golf hub and the game ships no outbound
  `linktunnel` from any of the four. So a route may END in one and can never
  pass THROUGH one — which falls out of the edges, not out of a rule anybody
  wrote — and `task_missions.area_is_workable` says **False** there, because a
  toon that cannot walk anywhere is a run that cannot continue.

---

## What landed

### §0 The four unparseable street DNAs — FIXED

`ttr_dna.parse_scene` raised on `daisys_garden_5100`, `daisys_garden_5200`,
`donalds_dreamland_9100` and `minnies_melody_land_4300`, including the only way
into Donald's Dreamland. The cause was as diagnosed: **TTR's XML converter omits
an attribute whose value is zero**, so a `store_suit_point` can arrive with no
`id`/`x`/`y`/`z` and a `suit_edge` with no `a`/`b`. `ttr_dna._num` defaults them,
exactly as `_xyz` and `_heading` already did. Measured over all 108 shipped DNA
files: `store_suit_point` omits `id` 3 times, `y` 12 and `z` 239; `suit_edge`
omits `a` and `b` 5 times each. `battle_cell` is covered too — same class of
latent crash, four reads, no shipped data hits it today.

### §1 The rest of Toontown is extracted — DONE, with caveats

**Thirty outdoor zones and six interiors.** The fourteen remaining streets, the
three walkable non-hood zones (`goofyspeedway`, `acornacres`, `golfzone`) and
the four Cog HQ courtyards plus `cog_hq_sellbot_11200`. `HOOD_STORAGE` gained
`GS`/`GZ`/`OZ` and the four `cog_hq_*_storage.xml` entries.

Keys are `task_resolver.graph_key` of the zone's own name, so `altoavenue` and
`seaweedstreet` landed on the keys their hand graphs already use. Every payload
now also carries **`name`**, the human name — see §2.

Two zones were dropped or reclassified after measuring:

* **`cog_hq_sellbot_11800` is not written.** Its region extracts to **area 0**
  with `bounds [nan, nan, nan, nan]`, and an empty region is worse than a
  missing file: a leg would find nothing walkable instead of falling back.
* **Acorn Acres is a PLAYGROUND, not a hub**, because `task_vocab.PLAYGROUNDS`
  already lists it (with an empty street list) — so the book's "You are in:"
  box can name it, and the derived tables have to agree with what localization
  can read. It also ships a pond and an `npc_fisherman_origin_0` like every
  other playground. Goofy Speedway and the golf hub are in no vocabulary and
  stay `kind: "hub"`.

**Two extraction bugs the new zones found**, both the same one: `shapely.contains`
and the 1-unit raster the bot steers on are not the same test, which is what
`APPROACH_MARGIN` exists for — and the margin was a *preference with a fallback*
ordered by DISTANCE, which is arbitrary among a set that all hug the edge.
`resolve_approaches` and `extract_tunnels` now order that fallback by how far
INSIDE the region a candidate sits. Measured:

* **5 of 561 doors move**, every one from a 3.0 standoff to the 2.5 beside it
  (0.5 units): the Gag Shops of Donald's Dock and Donald's Dreamland, and the
  Toon HQs of Donald's Dreamland, Lullaby Lane and Pajama Place.
* **3 of 58 tunnels move**, by 0.5 to 1.0 units, all three Cog HQ mouths (Oak
  Street, Pajama Place, Polar Place).
* **Nothing in Toontown Central or on its three streets moves at all**, because
  every door there has a standoff that clears the margin outright.

Without it, Pajama Place shipped a Toon HQ approach and a Cashbot HQ tunnel
mouth the field could not be seeded at.

**One counterexample to a claim this repo relied on.** "An unnamed building has
nobody in it" is true of 560 of 561 extracted doors and false of exactly one:
Goofy Speedway's kart shop (`toon_landmark_GS_kart_shop`, interior zone 8501)
has **four NPCs** — Anita Winn, Graham Pree, Ivona Race, Phil Errup — and no
name from any source. `zone2TitleDict` has no entry anywhere in the 8000 block,
the DNA `<sign>` is empty (painted into the texture, like the seven cinemas) and
there is no `kartshop` in `TYPE_TITLES`. **It is left unnamed on purpose**:
those four hand out racing tasks rather than the building-visit cards
`task_resolver` routes, and a generic stand-in like "Kart Shop" would be a
fuzzy-match magnet — the exact failure `task_vocab._PLACEHOLDER` exists for.
`tests/test_building_names.KART_SHOP` is the named exception and a second test
asserts it is the only one.

**Validated two ways, and the second is the one that matters.**

`validate_world` over all thirty: **561 doors and 58 tunnels, 0 approaches off
the walkable region anywhere.** Recall is unmeasurable for 24 of them — a zone
the bot has never driven has no recordings — so the first visit to a new hood
should be a `--record` run and the recall number comes after.

`evaluate_field_nav` over all thirty-six payloads: **1 243 of 1 269 simulated
drives arrive (98.0%)**, and *not one of the 26 failures starts at a TUNNEL*.
Every one begins at a door in a walled-off pocket, so **every zone crossing a
cross-hood route uses is drivable**. All fourteen new streets are 100% except
Lullaby Lane (68/72) and Pajama Place (66/72); every Toontown Central zone is
100%, unchanged.

The 26 are the same finding `validate_world` flags as **pocketed doors** — 43
of 561, in four zones: Alto Avenue 11 of 42, Pajama Place 19 of 35, Lullaby Lane
10 of 35, Baritone Boulevard 3 of 33 — plus the playground Toon HQ / shop
approaches of Donald's Dock (24/32), Minnie's Melodyland (17/21), The Brrrgh
(18/21) and Donald's Dreamland (15/16), which is the same shape Donald's Dock
had when it was first extracted. A door whose approach is walkable and sits in a
component the barrier subtraction pinched off resolves and cannot be driven.
**Nothing routes a VISIT to those hoods today except a card that names one of
their buildings**, so it is a known defect rather than a blocker — but it is the
thing to fix before a task is deliberately pointed at one.

### §2 "The playground is TTC" is derived — DONE

`ttbot/world_index.py` is a new **leaf module** — stdlib plus `ttbot.paths`, no
cv2, no numpy, no networkx, no graph, no resolver — that reads `data/world/*.json`
as an index rather than as geometry: key, human name, kind, hood, and every
tunnel with the key of the zone on the other side.

The four tables stay four tables, because the import-order discipline they were
written for is still real; each is now a derivation of the one rule, with the
old literal kept as the fallback for an install with no `data/world/`:

| where | shape | now |
|---|---|---|
| `book_reset.PLAYGROUND_GRAPHS` | display name → key | `world_index.playground_names()` inverted |
| `task_missions.PLAYGROUND_GRAPHS` | the set of keys | `world_index.playground_keys()` |
| `task_resolver.PLAYGROUND_GRAPH_NAMES` | key → display name | `world_index.playground_names()` |
| `navigate_mission.PLAYGROUND_GRAPH_KEYS` | the set of keys | `world_index.playground_keys()` |
| `laff_recovery.HEALING_GRAPHS` | where laff regenerates | the same, plus `ttc-old` by name |

**The display name is the join and it is load-bearing.** It is written into the
payload by `extract_world`, and it must be the `task_vocab` spelling verbatim,
because that is the closed vocabulary the Shticker book's location box is matched
against — so this table read the other way IS the book's name→key map. A test
asserts every playground and street name is in `task_vocab`.

### §3 Routing reads the extracted world — DONE

`street_playgrounds` takes two sources, **graph first**: a playground graph
labels its tunnel nodes with the street key behind each, and
`world_index.parent_playgrounds()` derives the same attachment from
`tunnel.dest_key` for the twenty-four zones no graph covers. The graph answers
first because its labels are what a leg TARGET resolves against and they are
inconsistent by history.

**A HUB counts as a street here, deliberately.** Goofy Speedway hangs off
Toontown Central by exactly one tunnel, so `supported_streets` now contains it
and `area_is_workable("goofyspeedway")` is True — which is the whole of FM-66,
where a toon stranded there had nothing in the bot able to get it out.

The blast radius the old draft warned about is handled by
`navigate_mission.TunnelTarget`, `DoorTarget`'s sibling one door-kind over: a
list of labels the hand graph *might* use plus the extracted mouth as the
fallback. **The FIRST label is the extraction's own** — inherited by position
from the nearest hand-graphed tunnel node, i.e. that exact tunnel's real name
where one exists — and that matters more than it sounds: the historical guesses
(`<dest>` and `<dest>-tunnel`) miss on three of the six graphed streets, and on
Alto Avenue the guess `ttc` lands on the wrong tunnel entirely, because its graph
labels the LOOPY LANE tunnel `ttc`. Every tunnel leg the bot already drove
resolves to the same node id as before.

**A zone with a region and no hand graph is now drivable**, which it was not.
`NavigationResources.ensure_graph` records "this zone has no graph" instead of
raising, `graph_for` hands back an empty `nx.Graph` (so `node in graph.nodes` is
False, correctly, at every call site) and the leg is driven on the **flow
field**, aimed at the extracted point. A zone with neither a graph nor a region
still raises, exactly as it did. If the field cannot be built, `plan_leg` refuses
with the POINT_TARGETS message rather than falling back to a graph planner that
has nothing to plan on.

### §4 The cross-hood walk — DONE

`_prefix`'s fifth case is `_cross_hood_legs`: a breadth-first search over
`world_index.route`, emitting one ordinary drive-through tunnel leg per zone
crossed. BFS because the cost that matters is TUNNEL CROSSINGS — each is a
loading screen plus the length of a street past every cog on it, and the streets
do not differ enough for a distance model to beat counting them.

Three things worth knowing:

* **Every leg plans in its own zone**, which is why a toon on a sibling street
  already walks back out through its tunnel first. A cross-hood route is the
  same rule applied more times, and a test asserts each leg's target zone is the
  next leg's graph.
* **The first hop takes the book where it can.** A toon on a street of its own
  hood is one click from that hood's playground (`teleport_to`), so Pajama Place
  → Donald's Dreamland is a teleport while Lullaby Lane → Tenor Terrace is a
  walk, because the playground is the wrong direction there. **A HUB never gets
  the hint**: FM-66 is precisely *Back to Playground* failing in Goofy Speedway.
* **The route need not go via the playground.** Barnacle Boulevard's far tunnel
  comes out on Punchline Place, so `barnacleboulevard → punchlineplace → ttc →
  loopylane` is three crossings where the through-Donald's-Dock route is four.

`_approach_legs` gives the same walk to a playground DOOR (Toon HQ, the gag
shop) and to a fishing DOCK, both of which used to handle only "the toon is out
on a street of that same playground" and silently planned in the wrong frame
otherwise.

### §5 Cog spawn data for the other 14 streets — DONE, from the game

`tools/street_cog_spawns.py` derives `data/street_cog_spawns.json` from
open-toontown's `SuitPlannerBase.SuitHoodInfo` — the game's own suit planner,
one row per street carrying the per-department ratio and the level band. Not the
wiki: **the three Toontown Central rows already on disk, hand-collected in July,
are reproduced to the percent**, which is what makes the other fourteen
trustworthy. `KNOWN_ROWS` asserts it on every refresh, because a department-order
slip (`SuitDNA.suitDepts` is `c, l, m, s` = Bossbot, Lawbot, Cashbot, Sellbot)
would swap Bossbot and Sellbot silently.

**And the data came with a hazard, so it came with a guard.** The table carries
the LEVEL band with the split: Barnacle Boulevard is 90% Bossbot at levels 2-4,
Walrus Way 90% at 5-7, Polar Place 85% Lawbot at 7-9. Ranking on share alone
would answer "find me a Bossbot" for a starter toon with a street in The Brrrgh
— a five-crossing walk to a fight it cannot win. So `_best_street_for_dept`
ranks **the toon's own hood first**, then share, then graphed, and
`_resolve_cog` passes `DEFAULT_COG_PLAYGROUND` (`ttc`) when the location is
unknown, in the same shape and for the same reason as
`DEFAULT_FISHING_PLAYGROUND`. A card that names its own street still overrides
all of it.

### §7 The long tail — DONE

* `DEFAULT_FISHING_PLAYGROUND` is now genuinely a fallback: `_resolve_activity`
  searches graphed **or extracted** playgrounds, so the toon's own pond is found
  wherever it is standing and `ttc` is only reached when its own has none.
* `laff_recovery.HEALING_GRAPHS` is derived (above), so a toon heals in whatever
  playground it is actually in.
* `bot_init.hq_pickup_option` resolves off `_door_candidates` rather than a
  graph lookup, so it works in the six playgrounds nobody has graphed — and it
  had to learn a second spelling: **Donald's Dock and Minnie's Melodyland call
  the building "Toon Headquarters"**, which is the game's own `zone2TitleDict`
  and not a typo (22 doors read "Toon HQ", those two read the other).
  `task_resolver.TOON_HQ_BUILDINGS` holds both, and the resolved `building` is
  whichever the door actually carries, because `region.door_by_building` is
  asked with it later.
* `_resolve_complete` picks the toon's own playground's Toon HQ first, then any
  other, and prefers the candidate that has a graph node — so Toontown Central
  still resolves to node 11 and drives byte-for-byte as it did.
* `bot_init.street_graph_key` takes both sources too, and it matters more than
  the rest: it is what a book reading is turned into a COORDINATE FRAME with.
  Every street in the game has a region now, so a landing on Sleet Street
  answers `sleetstreet` rather than rounding up to `thebrrrgh` — which is
  100+ units away and is FM-10 — or refusing under `strict`. One live
  consequence, already covered by a test: FM-83's *Donald's Dock / Barnacle
  Boulevard* frame now yields `reset_graph="barnacleboulevard"` where it used
  to yield None, so the run replans there instead of teleporting out.
* `auto_pilot` stands down on those refusals and inherits all of it.

**One thing to know before running `--auto` in a new hood.** The Toon HQ
pickup now resolves in all six ungraphed playgrounds — and in Donald's Dock it
resolves to `(-22.18, 104.15)`, which is one of the POCKETED doors
`evaluate_field_nav` cannot drive to. So the lap will resolve and the leg will
not arrive. That is the pocketed-door defect, not a routing one, and it is the
strongest argument for fixing it first.

### §8 The water is cut out of the region — DONE, from the game's own names

**The blocker above, and it turned out not to be a geometry problem at all.**

Live 2026-08-08 the toon walked off the Donald's Dock lip into the harbour and
could not climb out; the run ended there. The route was dry end to end — the
segment it walked, `(-86.9, -52.6) -> (-95.35, -63.51)`, never crosses the
water and the tunnel approach sits 10.8 units clear of it — so a better path
was never the answer. The walk simply BEGINS on the dock lip, the follower's
ordinary ±15-20 unit wander (FM-72) put the toon over the side, and there was
nothing in the mask to stop it. An 11.7-unit drop is not something it climbs
back out of. In Toontown Central wading through the pond is cosmetic; here it
ends the run.

**Every threshold rule fails somewhere, and each was measured before it was
dropped.** `WATER_Z = -1.0` is a Toontown Central calibration, and by it
Minnie's Melodyland is 98.8% water and Lawbot HQ 100% — those hoods just sit
low, at a modal walkable z of **-14.60** and **-68.40**. Per-zone thresholds
are no better: over the surface height of every walkable square unit in all
thirty zones, "more than 3 below this zone's own modal ground" takes **11,525
sq units of The Brrrgh**, which is its FROZEN pond and the snowfield beside
it — ice the toon walks across.

**The DNA names its water.** Every pond and the harbour is its own
`CollisionNode` with a name that says so, so the waterline is a lookup:
`extract_world.WATER_FLOORS`, keyed on **(model code, node name)** and read off
`python -m tools.floor_inventory --water`, which lists every floor collision
node in the game with its area and z band. Eleven entries cover the whole game
— the harbour, three playground ponds, the five street pond tiles (one per
hood), and Lighthouse Lane's water tile.

Four things it would be easy to get wrong, all of them cases that bit:

* **The harbour runs UNDER the playground.** `donalds_dock/underwater_floor_coll`
  is ONE polygon of 44,312 sq units at z -12.33, and the dock, the piers and
  both islands are separate floors stacked on top of it. So water is never
  subtracted raw: `water_surface` takes the topmost-floor rule off `low_ground`
  first and cuts only the **14,288 sq units** with nothing over them. Skip that
  and you delete Donald's Dock.
* **One model's names LIE**, and a plain "'water' in the node name" test gets
  it exactly backwards. `prop_DD_street_water` calls its 957 sq unit basin
  `floor` and the 1,600 sq unit BANK around it
  `DD_street_water_floor_collisions`. That is why the table is keyed on the
  pair and read by eye rather than matched.
* **A pond's bed and its bank look alike.** `collision_DDpd_pond` (z -4.00) is
  water; `collision_DDpd_floor` (z 0.00) is the ground it sits in, and the same
  pairing is on all five street tiles. The bank is where the fishing dock
  stands.
* **Ice is not water**, and neither are the fishing boards — 33 sq units each,
  out over the water, walkable on purpose because standing on them is how a
  fishing task starts. Both are in `WATER_NOT`, which exists so that
  `_unclassified_water` can tell "the game added a pond" from "we already
  looked at this one". It reports **0 unclassified** today and prints loudly
  when a patch changes that.

**The shore is `TOON_RADIUS`, and a wider one was measured and rejected.** The
reasoning for more was that a wall is enforced by the game and water is not, so
the mask is the only thing between the wander and the drop. It is the FIELD
that answers that: `field_planner` prices clearance up to `WALL_COMFORT` (6.0),
so the route already stands six units off any boundary and the margin only says
where clearance reaches zero. Swept over Donald's Dock against the 288 distinct
poses the drowning run recorded there, read wet or dry by the F1 panel's own
third number — cleanly bimodal at **-12.31** (harbour) and **5.69** (dock),
nothing in between:

| shore | poses kept, in/entering the water | poses kept, on the dock |
|---|---|---|
| 0.0 | 1 / 214 | 74 / 74 |
| **1.2 (`TOON_RADIUS`)** | **1 / 214** | **70 / 74** |
| 2.5 | 1 / 214 | 61 / 74 |

The cut it exists for is done at every width; past the toon's radius it only
eats dock. (The 214 is 199 poses reading z < -5 plus the 15 on the ramp between
-0.77 and 5.49 — one continuous walk over the side at two spots, the drowning
itself rather than ground anybody chose to stand on.)

**Validated, and it made things better rather than merely not worse:**

* `evaluate_field_nav` **1 243 → 1 245 of 1 269 (98.1%)**, all of the movement
  in Donald's Dock, **24/32 → 26/32**. Toontown Central 48/48, all three of its
  streets 100%, Barnacle Boulevard 44/44, The Brrrgh unchanged at 18/21.
* **Donald's Dock's 24 → 26 is a TRADE, not a clean win**, and the composition
  matters more than the total. Before: 8 failures and **every one of them Toon
  Headquarters** — both doorways, to all four tunnels, stalling on the start
  point, so §7's "the lap will resolve and the leg will not arrive" was the
  whole of it. After: 6 failures, of which **one** is Toon HQ. The cut changes
  the component structure around that porch and 7 of its 8 pairs now arrive.
  What it costs is five pairs along the SOUTH SHORE that used to arrive and now
  stall (Pet Shop and Lighthouse Lane toward Barnacle Boulevard and Seaweed
  Street), where the harbour cut has narrowed the walk. Nothing there is on the
  live route, and it is the thing to look at next in this zone.
* `validate_world`: **0 door and 0 tunnel approaches off the walkable region
  anywhere**, unchanged — and **not one of the 561 doors or 58 tunnels moved
  its approach by so much as a centimetre**, in any zone. Donald's Dock's Toon
  HQ sits on the same pocketed standoff §7 warns about; what changed is what
  that pocket connects to, not where the door is.
* Donald's Dock recall reads **71/288 (24.65%)** and that number is the fix
  working, so the report says which: recall now has a fourth bucket beside
  "OCR outlier" and "zone-transition frame", and all **217** of the outside
  poses land in it — *IN THIS ZONE'S WATER (cut on purpose)*, **0 unexplained,
  effective recall 100.00%**.
* 3 296 unit tests, no new failures. `tests/test_world_region.WaterTests` holds
  the six invariants, including the frozen pond staying walkable.

**One limit, documented rather than fixed — and it turned out to be the whole
of the remaining problem.** Of the 269 recorded poses whose panel read
z ≈ -12.31, the cut removes 268. The survivor is `(-96.941, -58.727)` — the
pose the run froze at — and it is **11.1 units in from the water's edge,
genuinely on dry region with 6.2 units of clearance**, because the harbour
floor runs UNDER the dock there. A plan-view mask can stop a toon walking IN;
it cannot represent one that is already beneath the floor. The size of that
blind spot is `low_ground`'s reading for the zone: **23 pools, 4,978 sq units,
all at -12.33**, which is harbour still under walkable dock.
`WaterTests.DROWNED_UNREACHABLE` asserts it so the limit stays written down.

> **Corrected 2026-08-10 (FM-90).** This paragraph was written as a residual —
> one surviving pose, a blind spot with a size. It is not residual. All 4 977.6
> sq units are inside the walkable region, the four largest pools span
> `x -97.6..53.7, y -31.4..73.2` — across the middle of the playground, between
> its centre and the Toon Headquarters approaches at `y ≈ 104` — and over the
> 2026-08-09 recordings the toon is in that water for **783 DRIVING and 50
> ENTERING TUNNEL ticks**, plus one 6 001-tick episode healing underwater.
> Nothing consumes `low_ground`, the cost-weight approach was already tried and
> reverted for a structural reason (a cost shapes the field's route; water was
> never cut from the mask `GapPlanner` reads), and whether to cut it from the
> mask is **open** — the dock is walkable ground stacked on the same polygon,
> so an answer has to say what happens to the dock first.

**Two ponds are deliberately NOT cut**, because the DNA does not name them:
Toontown Central's (baked into `toontown_central/coll_mainFoolr`, sic) and
Acorn Acres' (`outdoor_zone/collision_ground`). `WATER_UNNAMED` records both
and `low_ground` still finds them — 7,527 and 13,255 sq units. TTC's is the one
the toon has waded through and walked back out of, so it is cosmetic where the
harbour was fatal, and Acorn Acres has never been driven. Cutting them needs a
height rule inside a terrain mesh, which is the thing this section exists to
avoid; do not add one without measuring The Brrrgh again.

---

## What is left

### §6 Localization outside Toontown Central — ONE HOOD MEASURED, five to go

`whole_line_score`'s calibration was measured (FM-63) over the **12 distinct
location boxes in `recordings/`**, all Toontown Central, so the accept threshold
(0.60) and the estate's must-refuse ceiling (0.453) sit in the gap those twelve
leave. The stake went up with §2: the derived `PLAYGROUND_GRAPHS` now maps all
seven playgrounds, so a misread is a wrong graph key rather than a silent
refusal.

**Donald's Dock reads correctly** — `init: area=Donald's Dock / Playground`,
live 2026-08-08, first try, in a hood it was never calibrated on. So this is no
longer a blocker; it is five more hoods to sample opportunistically as the walk
reaches them. Also confirmed live and worth knowing: the ESTATE map page says
**"You are at your estate"**, not "You are in:", so the prefix scores 0.3654
against a 0.55 accept and the whole reading refuses — correct, by design, and
the reason an INIT that lands mid-Go-Home-detour reports `area=unknown`.

### Pocketed doors: 43 of 561, in four streets and four playgrounds

Above, in §1, with the numbers. It is the only extraction defect the two
validators find, it is harmless to a route passing THROUGH a zone (no failing
drive starts at a tunnel), and it costs a VISIT to one of those buildings. The
shape is the one `main_body` and `door_throats` were written for in Toontown
Central, so that is where to start.

### A cog PATROL still needs a hand graph

`shuttle_labels` reads the street's own tunnel nodes and a patrol's two ends are
the **waypoints BESIDE** them, which only a hand graph has. So an extracted
street is routable (a VISIT is driven on the field) and not patrollable, and
`build_task_mission` refuses a COG task there by name — "a patrol needs two
tunnels, its graph labels 0". Turning that into a field-driven shuttle means
inventing an "approach the tunnel and stop" target whose standoff does not
trigger the crossing; it has not been attempted.

### Read the FRAMES first, then debug

Process, and it cost an hour. CLAUDE.md and docs/LIVE_TESTING.md both say the
game screen is ground truth, and the drowning was still first diagnosed from
console text and coordinates — *"the toon stopped 4.8 units short of the tunnel
and held forward"*, which is true, useless, and points at tunnel geometry
instead of at the water. `--record` had written the answer to disk twenty
seconds before the telemetry noticed: the reader had lost the panel and the
reckoner was replaying a stale pose, so **`telemetry.jsonl` said `raw: {}`
while the panel in the frame read `z = -12.308`**. The first wet `z` in the
telemetry is 20 s later, in RESET.

The rule: **when a live run misbehaves, pull the frames for the ticks around it
and LOOK at them before opening any module.** Use the telemetry to find WHICH
frames (`leg_index`, `mission_state`, `t_ms` -> `frame`), never to decide what
happened. A frozen pose with `dead_reckoned: true` is the reader having given
up, not the toon standing still.

### What the first live runs proved

Two runs on `cross-toontown @ 4d0ef56`, 2026-08-08, both `--record`.

**Toontown Central -> Donald's Dock WORKED, end to end.** `ttc ->
punchlineplace -> barnacleboulevard`, then the door of *Soles Repaired While U
Wait*, with the toon ending up inside it. Confirmed live:

* `nav: barnacleboulevard has no hand graph; driving it on the extracted world`
  — §3's path, printed at mission load;
* that leg **planned and drove on the extracted region alone**, from the tunnel
  mouth to the extracted door approach `(357.0, -56.5)` and through the door;
* all four `entry_crossing` events verdict `expected` — including
  `crossed at the door to Soles Repaired While U Wait, as planned` **in a zone
  with no hand graph** — plus one honest `this zone has no extracted entrances`
  abstention. (They are EVENTS, not console lines: grep `events.jsonl`, not the
  log.)
* the indoor end degraded exactly as documented: `no graphed interior for this
  door ... walk out when done`;
* 26-30 fps, `bot` 5.0-17.8 ms, `coord-lock` 64-100%.

**§6 PASSED on its first non-Toontown-Central box**: `init: area=Donald's Dock
/ Playground`, read off the map page in a hood `whole_line_score` was never
calibrated on. §6 is downgraded below accordingly — five hoods still unmeasured.

**§7 confirmed in an ungraphed playground**: `init: option "Pick up a task from
Toon HQ | Donald's Dock / Toon Headquarters"`, resolved off the extracted door
on the second spelling.

### §8 DRIVEN LIVE, 2026-08-09 — the LIP held, the under-dock water did not

Two runs from the Donald's Dock playground, both `--record`, both aimed at the
same VISIT (Punchline Place / Zippy's Zingers) so the first leg is exactly the
one that drowned. Recordings `20260809-005141` and `20260809-011919`.

**On these two runs the bot never drove into the harbour.** Over the second
run's 1 690 Donald's Dock ticks with a real `z`, the median is **3.280** (the
dock) and every one of the **121** ticks reading `z = -12.308` is in state
**RESET** — not one while DRIVING, ACQUIRING or recovering. And those 121 are
not the bot's doing either: the user was watching, took manual control to help
the toon past an obstacle, and **that** is what put it over the side.

> **Corrected 2026-08-10 (FM-90).** *Believed on the strength of these two
> runs: the cut holds, and every wet tick is a human's.* **Measured over the
> rest of the evening on the same zone: it does not generalise.** Across the
> 2026-08-09 Donald's Dock recordings, ticks reading `z < -5` fall **783 in
> DRIVING and 50 in ENTERING TUNNEL** beside 1 009 in RESET, with three
> independent drownings visible on the storyboard frames. What these two runs
> proved is narrower than what was written: the toon does not walk off the
> **dock lip**, which is the edge the cut severs. The water it does get into is
> the harbour floor UNDER the dock, which the cut cannot reach and which
> nothing in the driving path consumes. Two runs of one leg are not a zone.

**Run 1 found a real regression in the cut, now fixed.** The leg failed to plan
at all: `cannot plan donaldsdock -> the tunnel to barnacleboulevard`. The pose
was `(32.633, -63.276)`, which is **inside the old region and 1.01 units
outside the new one** — a strip of shore the 1.2-unit cut had pinched off, that
a wedge recovery had just pushed the toon onto. The mask called it walkable
(the 1-unit raster rounds it in), the field called it unreachable, and
`_plan_leg_field`'s snap was a **no-op**: it asked
`WalkableRegion.nearest_walkable`, which answers *is this cell walkable* and so
handed the pose straight back. `plan_leg` then fell through to the graph
planner, which has no Donald's Dock graph, and the leg failed into a reset.

The fix is `FlowField.nearest_reachable` — the snap asks the FIELD, because
reachability is the field's own question and a pocket can never satisfy it.
**Verified live in run 2**: `model nav: snapped (56.459, -86.922) ->
(57.29, -87.15)` and `model nav: snapped (-97.61, -77.96) -> (-94.71, -74.15)`,
each followed by a route — the second leaving the toon **11 units from the
tunnel** where run 1 could not plan at all. `NearestReachableTests` covers it.

**THE REMAINING BLOCKER IS NOT WATER — IT IS THAT WHOLE BUILDINGS ARE NOT
SOLID.** The user watched the toon wiggle left and right in front of an
obstacle near the Pet Shop that the region does not know about: at the stall
point the region reports **5.0 units of clearance and zero obstacles within
12**. The cause is the camera-baffle rule (2026-08-08): TTR sets the camera bit
beside the wall bit, `build_region` passes `camera_walls=False`, and in
Donald's Dock **`toon_landmark_DD_pet_shop`'s entire collision is 11 wall
polygons, every one camera-masked**, so the building is dropped whole. Counted
per zone — landmarks whose walls are ALL camera-masked, i.e. buildings that
come out non-solid:

| zone | landmarks with walls | dropped whole |
|---|---|---|
| sillystreet | 42 | **0** |
| ttc | 8 | **6** (Toon Hall, Library, Bank, School House, Gag Shop, Pet Shop) |
| donaldsdock | 4 | **2** (Gag Shop, Pet Shop) |
| **barnacleboulevard** | 20 | **19** |

`validate_world`'s own solid-building probe already says so and nobody had read
it: Donald's Dock's *Clothing Shop, Gag Shop and Pet Shop are walkable **12
units inside the building***. The rule was measured on Toontown Central's
STREETS, where it is right 42 times out of 42; it was never measured on a
playground or on another hood. `donalds_dock_wall_collisions` — the harbour's
own retaining wall, z -14.3..7.7 — is camera-masked too, which is plausibly why
a toon could walk over the side in the first place.

**Do not just flip the flag.** CLAUDE.md's paragraph is measured in the other
direction: camera-masked wall polygons enclose 221 recorded poses in Toontown
Central, and keeping them fenced off Toon Hall's porch. Both are true, so the
mask alone cannot decide it and the next person needs a discriminator plus the
221 poses re-examined. That is the next piece of work in this zone, and it is
bigger than water.

### Two more findings, neither of them this change's

* **A wedge in the Toontown Central playground beat `unstick_recovery` to it.**
  The toon froze at `(26.4, 20.3)`, heading oscillating 283-340 deg, position
  identical to the decimal, and **no `ANOMALY STALLED` ever fired**: the
  executor's 20 s "no progress" clock got there first and spent a whole
  Back-to-Playground reset on what the 15 s stall watchdog exists to hand to a
  three-second jump-and-arc. Worth timing those two clocks against each other.
* **A stand-down that does not stand down.** After the drowning: reset ->
  *Back to Playground is not drawn in a playground* (FM-31) -> Go Home detour
  -> the estate, whose map page reads **"You are at your estate"** and is
  correctly in no vocabulary -> `area unknown` -> the escape loop prints
  `the escape teleport was deferred and never ran` / `a human is needed` **for
  ever**, at tick rate. `auto: standing down` is printed once and the loop
  carries on.

### What the live runs of 2026-08-09/10 found

Nine `--record` runs over Donald's Dock and Daisy Gardens, all storyboarded
(`recordings/*/watch/storyboard/`), driving the first hood the walk reaches and
the first hood with a split-level playground. **Every conclusion below was
scored off the FRAMES.** Three of them were scored off `telemetry.jsonl` first
and the frames disagreed — one "run" that reported 6 752 ticks in
`seaweedstreet`, two leg failures and a 180 s book park had gone to a black
screen at +62 s and taken the disconnect modal at +113 s, and measures nothing
(commit `1ee1bd0`).

**Donald's Dock: 146 water crumbs were fencing the playground off from itself
— FM-89, fixed offline, NOT DRIVEN.** `water_surface()` returns **147** parts
for the zone: one harbour of 14 287.73 sq units and **146 slivers totalling
0.0066**. The shoreline rule drops any fence within `WATER_MARGIN` of water, so
`donalds_dock/fence_collision_2` was discarded against a crumb it is 0.000
units from and 46 units from real water — **6 of 26 fences** went that way —
while the crumbs' own buffers painted ~4 235 sq units of phantom keep-out and
shattered the region into **44 components**. That is what `validate_world` had
been reporting as *Toon Headquarters is in a walled-off pocket*, and it had
been read as the pocketed-door defect of §7. Live it is a wedge with no
obstacle: `(58.6, 111.6)`, the region calling it open ground with 2.2 units of
clearance, six unstick rounds and an escalation, twice. `WATER_MIN_PART` 0.1
fixes it — region **40 871 → 44 511**, components **44 → 21**, dry-pose recall
**84.5% → 92.0%**, fences dropped **6/26 → 0/26** — and the threshold sits in
open space (largest part below it 0.056, smallest genuine one above it 0.81).

**Donald's Dock: the harbour under the dock is walkable and the toon swims it —
FM-90, OPEN.** The §8 correction above has the numbers. Nothing consumes
`low_ground`; the cost-weight approach was already tried and reverted for a
structural reason; cutting it from the mask is an open question this doc does
not answer.

**Daisy Gardens: BOTH hedge nodes are in the model now — FM-91 and FM-96,
fixed offline, still not driven.** The maze went in on 2026-08-10
(`maze_collisions`, 121 polygons, 1,491.3 units) and the playground's outer
boundary on 2026-08-12 (`outer_hedges_collisions`, 36 polygons, 555.3 units,
every quad 48.04 units tall). The four live wedge points all read
`contains=False` now, `(0, 110)` — dead centre of the spiral — is 565 units of
threading from the Oak tunnel rather than a 44-unit-clearance open slab, and
**0 of 56 anchor-pair routes enter a maze corridor**. Restoring the outer
hedge took the main body 40,601 → 26,885 sq units and left two skirts (6,666
west, 5,991 east) as their own unreachable components; nothing the DNA
declares is in them.

Two things that were true when this doc said the hedges were unrecoverable and
are worth keeping straight: **the 2026-08-11 afternoon session drove the
PRE-FIX mask** (main was at `8a3e96d` at 14:05, the restore landed at 18:29;
the file it ran was 49,581.7 sq units against today's 44,762), so OPEN issue
13's wedge at `(−69, 88)` is not evidence about the current model. And the
hedges were never "not in the payload" — they were in the DNA all along,
wearing `0x5`, and the camera-baffle rule was taking them.

**Daisy Gardens' RAMPS are not the blocker, and the number that said they were
is withdrawn.** The playground is split-level and the obvious suspicion was
that the field cannot climb. It was scored "6 climbed, 0 ramp-stalls" off
`telemetry.jsonl` alone, by watching `z` flip between decks — which counts
traverses that never touched a ramp at all (`20260809-225916`'s first frame is
the toon already on the terrace at z = 10.029, 20 units from the door). On the
storyboards there are **3-4 observed walked climbs**, not 6, and the
correction matters more than the number: a climb is a thing you see, not a `z`
that changed. `tools/ramp_repeat.py` alternates a high target (Gag Shop,
z 10.03) and a low one (Pet Shop, z 0.03), one run per traverse, and that
sampling design is sound; **`tools/ramp_score.py`'s "crossings" are not** —
read the sheets.

**An NPC screen nobody can name parks the run for good — FM-92, OPEN.** The
Daisy Gardens Party Planner gazebo (four occurrences, worst a **135 s** stall
at `(-56, 209)`), the Pet Shop's *Adopt a Doodle* panel (**6 991** consecutive
`petshop` ticks ending in a `lag_hold` give-up) and the Clothing Shop's
dressing panel are screens `indoor_ui` cannot name. They cover the HUD
including the book corner, so `corner_serves_book` never passes, the reset
DEFERs for ever, and FM-87's clock parks the run reporting *the book icon is
not in its corner* — the lag watchdog firing on something that is not lag.

**A building with two doors accuses itself — FM-93, OPEN.** Donald's Dock's
Toon Headquarters has two doorways **18.3 units apart, both leading into Toon
Headquarters**, and `task_missions.wrong_door_reason` compares POINTS with a
6.0-unit margin, so entering at one while the plan named the other is a wrong
door: walk in, dwell, walk out, do not ack. `entry_check` has had the rule
since FM-86 — *the target is an IDENTITY, not a point* — and this path does not.

**Donald's Dock's Toon HQ interior is unmodelled.** The visit gets inside and
then `indoor visit stuck (spawned 67.1 units from the nearest known interior)`
— `20260809-195759-flight`. `extract_world.INTERIORS` covers five shells keyed
on graphs.json; this hood's Toon HQ is not one of them, so the spawn match has
nothing near enough to name and the visit escalates into a reset.

**One task per `--inject-task` file.** `ScriptedTaskProvider` re-reads its
document after every ack, so a scenario holding several cards re-runs **card 1
for ever** rather than advancing. Split the scenario; the `.consumed` rename
covers a file the run finished with, not a card.

### What the next live run should do

0. **Donald's Dock with the fence back** (FM-89) — the fix is offline-only so
   far, and the wedge at `(58.6, 111.6)` not happening is the whole test.
1. **The camera-masked buildings**, §8's table. Nothing else in Donald's Dock
   or Barnacle Boulevard can be trusted until a building is solid again: the
   toon walks into shopfronts the region calls open ground, and 19 of Barnacle
   Boulevard's 20 landmarks are affected. It needs a discriminator better than
   the mask, and CLAUDE.md's 221 recorded poses re-examined before the rule
   moves.
2. **Finish the walk home** once that is fixed — Donald's Dock → Barnacle
   Boulevard → Punchline Place. Run 2 reached 11 units from the first tunnel
   and has never crossed it southbound.
3. **Goofy Speedway -> Toontown Central on foot**, FM-66's escape, now one leg
   and still undriven.
4. **A location box in the remaining five hoods**, for §6.
5. **Watch a pond on a Toontown Central street go past.** The three most-driven
   streets in the bot all had their pond cut this change (~1,200 sq units
   each), and while `evaluate_field_nav` is 100% on all three, the only live
   ticks against the new mask so far are Donald's Dock's.
6. ~~**Daisy Gardens**~~ — **DONE 2026-08-12.** Both hedges are in (FM-91,
   FM-96), the maze was crossed four times live without a tick inside a
   corridor, the Oak tunnel is entered down its own throat, and **the climb is
   on a storyboard** — `recordings/20260812-134759-flight` W000 +32..+34s,
   (−89, 133) z 0.025 → (−72, 153) z 4.312 → (−55, 163) z 10.026, the toon
   visibly on the ramp. The two cases those runs could not reach — starting
   INSIDE the maze and walking out, and driving the ramp DOWN — were both
   tested by the user the same day and both worked.

   Note FM-97 when reading anything older: until it was fixed that day, a leg
   whose goal was on the deck steered the toon into the retaining wall
   instead, so **every pre-2026-08-12 conclusion about these ramps was
   measured through that bug** — including the withdrawn "6 climbed, 0
   ramp-stalls".

---

## Validation available

* `python -m tools.extract_world [--zone <key>]` then
  `python -m tools.validate_world [--zone <key>]` — recall, door and tunnel
  approach walkability, pocketed approaches, unlabelled tunnels, the
  solid-building probe and the hand-graph door-name comparison.
* `python -m tools.evaluate_field_nav [--zone <key>]` — simulated drives between
  every door and tunnel. **This is the one that caught Donald's Dock**; a zone
  that passes `validate_world` can still be undrivable.
* `python -m tools.floor_inventory --water` — every floor collision node in the
  game with its area and z band, and whether `WATER_FLOORS` calls it water.
  Run it when the extractor reports a water-named node in neither table; it
  should end *"covers every water-named floor node in the game"*.
* `python -m tools.water_report [--margin 0,1.2,2.5]` — what cutting the water
  costs per zone and per shore width: the cut, the share of the region left in
  its main component, doors and tunnels falling off it, and **recorded poses
  inside the cut**, which is the only one of the four that can say the cut is
  wrong on its own. It re-extracts from the DNA rather than reading
  `data/world`, because the point is to sweep before the payload is written.
* `python -m tools.street_cog_spawns --refresh` — re-derive the suit table (it
  asserts the three known rows).
* `python -m tools.building_names --refresh` — re-derive the building names.
* `python -m tools.ab_nav_report <run>...` for anything that touches steering —
  though this task touched none of it.
* The `task_panel` / `task_card` telemetry (docs/RECORDING.md) says whether a
  card from a new hood READ correctly, which is a different question from
  whether it routed.

---

## The map teleport, and why it is still not the answer

The Shticker book's map page is clickable and does teleport — measured live in
FM-66, one click on Toon Hall at frac `(0.5025, 0.4200)` moved a toon from Goofy
Speedway into Toontown Central. But it is **unlocked progressively**: a
playground only becomes a teleport destination after the toon has completed the
tasks that open it, and the bot has no reliable way to tell which are unlocked.

Three ideas were floated and none is ready: teleport only to playgrounds the bot
itself completed (needs progress state it does not keep); treat Goofy Speedway
and Acorn Acres appearing on the map as the signal; hover each map location and
read whether a "Go To" affordance appears — the most general, and the only one
that measures the actual state rather than inferring it.

**Still skipped.** Walking needs no unlock and no per-playground click
calibration, and it now works. Revisit as an optimisation once the walk has been
driven live: five crossings to Donald's Dreamland is real time, and that is the
argument for the teleport rather than FM-66, which walking already answers.

---

## Still deliberately not on this list

* **Cog buildings.** Orthogonal, and already refused by `task_resolver`.
* **The minigames themselves** — racing, golf, trolley. Their walkable hubs are
  extracted; the games are not.
* **The estate.** Reached by Go Home rather than by a tunnel, and the reset
  chain already treats it as a waypoint (FM-66) rather than a destination.
