# Walking across Toontown

**Where we are (2026-08-08).** The bot plans routes across the whole game. All
thirty outdoor zones are extracted, the four tables that said "the playground is
Toontown Central" are derived rather than listed, routing reads the extracted
world beside `graphs.json`, and `task_missions._prefix`'s fifth case — the toon
is in another hood — is a walk over the game's own tunnel graph instead of a
refusal.

**NONE OF IT HAS BEEN DRIVEN LIVE.** Everything below is offline: 3 291 unit
tests, `validate_world` and `evaluate_field_nav` over every zone. The first
watched run is the deliverable, and "The first live run" at the bottom says what
to point it at.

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

---

## What is left

### §6 Localization calibration outside Toontown Central — NOT DONE, needs captures

The vocabulary spans every hood and always did, but `whole_line_score`'s
calibration does not: FM-63 measured it over the **12 distinct location boxes in
`recordings/`**, all Toontown Central, and the accept threshold (0.60) and the
estate's must-refuse ceiling (0.453) sit in the gap those twelve leave. A hood
whose street names are longer or shorter than Toontown Central's is untested.
**This is the one item that cannot be done offline** — capture a location box per
hood on the first cross-hood run and re-measure before trusting a reset there.
Note the stake went up: the derived `PLAYGROUND_GRAPHS` now maps all seven
playgrounds, so a misread is a wrong graph key rather than a silent refusal.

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

### The first live run

Nothing here has been driven. In order of what it would prove:

1. **A cross-hood walk with `--record`**, Toontown Central → Donald's Dock: an
   injected VISIT or a hand-run mission. Three crossings, one of them into a
   zone with no hand graph. Watch that the leg targets resolve (the console
   prints `nav: <zone> has no hand graph; driving it on the extracted world`),
   that the black-screen entry check names the tunnel it crossed at, and that
   the map column draws the region rather than a blank.
2. **A location box per hood** for §6, which the same run collects for free.
3. **Goofy Speedway → Toontown Central on foot**, which is FM-66's escape and
   is now one leg.
4. **A VISIT to a Donald's Dock building**, which exercises the extracted door
   names, the "Toon Headquarters" spelling and the indoor half in a hood the
   graphs have never seen.

---

## Validation available

* `python -m tools.extract_world [--zone <key>]` then
  `python -m tools.validate_world [--zone <key>]` — recall, door and tunnel
  approach walkability, pocketed approaches, unlabelled tunnels, the
  solid-building probe and the hand-graph door-name comparison.
* `python -m tools.evaluate_field_nav [--zone <key>]` — simulated drives between
  every door and tunnel. **This is the one that caught Donald's Dock**; a zone
  that passes `validate_world` can still be undrivable.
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
