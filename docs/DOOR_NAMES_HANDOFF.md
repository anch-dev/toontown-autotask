# Door names off `graphs.json`, onto the extracted world — **DONE 2026-08-06**

**Goal (met).** Outdoor door names and tunnel labels come from `data/world/*.json`,
so a newly extracted playground routes VISIT/DELIVER tasks with no hand
graphing. Interiors stay on `graphs.json` — they need `expected-spawn` and NPC
nodes that no data source gives.

This file was the plan; it is now the record. What is still open is at the
bottom.

## Where the names come from

`TTLocalizer.zone2TitleDict` in [open-toontown](https://github.com/open-toontown/open-toontown),
which is the game's own text, versioned, one entry per building in every hood.
`tools/building_names.py` pulls it (plus `NPCToons.NPCToonDict` and
`NPCToonNames`) and writes `data/building_names.json`; `tools/extract_world.py`
imports that at EXTRACTION time and stamps the names into `data/world/*.json`,
so nothing on the driving path ever reads a name at runtime.

    python -m tools.building_names --refresh    # re-derive (network)
    python -m tools.extract_world               # re-stamp every zone

**The join is arithmetic, not a correlation.** open-toontown computes a
building's interior zone as `branch - branch % 100 + 500 + blockNumber`
(`DistributedBuildingAI.getExteriorAndInteriorZoneId`), and the block number is
the integer in the DNA element's own id. Silly Street (branch 2100) block 1 is
interior 2601 = "All Smiles Tooth Repair", whose sign happens to read ALL SMILES
/ TOOTH REPAIR. Nothing is matched by position, by string similarity or by hand.

`ttr_dna._block_of` had to stop insisting on a `tb` prefix: a street's buildings
are `tb1:toon_landmark_TT_A3` and a playground's are
`sz18:toon_landmark_TT_library`, and reading `sz` as "no block" is why the whole
Toontown Central playground had no name and no route.

**The sign is kept beside the name, never instead of it** (`door["sign"]`). It
is what the player sees and it is how a suspicious name is cross-checked, but
"PAPER AIRPLANES CHEAP!" is the sign of the building *Paper Airplanes*, "HOUSE
OF PIES BAD SORRY, WE'RE OPEN!" is *House of Bad Pies*, and the seven cinemas
have no sign text at all. Splitting title from slogan by geometry was measured
before this and does not work — the sign draws `CAST-IRON` above `KITES`, so
"the title is the biggest line" deletes half of *Cast-Iron Kites*. Do not retry
it.

## The wiki was not needed, and here is why

**An unnamed building has nobody in it.** 15 of the 101 Toontown Central
landmarks have an empty `zone2TitleDict` entry — the ones the hand graph calls
"Nameless"/"nameless3" — and not one of those interior zones appears in
`NPCToons.NPCToonDict`. No NPC, so no VISIT, DELIVER or COMPLETE card can ever
name one. `building` is therefore `None` for those doors, which is an answer
rather than a gap, and `npcs` is written alongside so the claim stays checkable
(`tests/test_building_names.py`, and `validate_world` counts unnamed-doors-with-
an-NPC on every run — it is 0 everywhere).

The one real fallback is a street's **Toon HQ**: blank in the table, but the DNA
types it `hq` and the game fills the name in from the type
(`building_names.TYPE_TITLES`).

`overrides` in `data/building_names.json` is the hand-edited slot the wiki would
fill if a hood ever does need it. It is empty. Anything put there should say
where it came from in `source.override_note`.

Note in passing: the localizer carries a few peopled-but-nameless interior zones
(2619, "Sheriff Sherry") that correspond to no landmark in the shipped DNA at
all — Silly Street has no block 19. Rooms with no way in, not doors with no
name.

## Measured against the hand graph

`python -m tools.validate_world` now reports the door-name comparison. Every
disagreement is the GRAPH being wrong, exactly as predicted:

| zone | agree | differ | named |
|---|---|---|---|
| sillystreet | 33 | 5 | 38/43 |
| loopylane | 19 | 3 | 25/30 |
| punchlineplace | 11 | 7 | 18/23 |
| ttc | 2 | 0 | **9/9** |

* typos: `Monkey Tracks` → **Monkey Tricks**, `Shortle Cafe` → **Chortle Cafe**,
  `Rubber Chicken Sandwhiches` → **Rubber Chicken Sandwiches**, `Phoney Baloney`
  → **Phony Baloney**, `Seminars Handy Har Har` → **Hardy Harr Seminars**,
  `Whoopee Sofa Cushions` → **Sofa Whoopee Cushions**.
* marquees: the seven cinemas were graphed as `Now Playing Steamboat Willie` and
  friends; the game calls them **Toontown Playhouse**, **Toontown Cinerama**,
  **Movie Multiplex**, **Kooky CinePlex**, **The Karnival Kid**, **Toontown
  Theatre**, **Punchline Movie Palace**.
* slogans dropped: `The Kaboomery If It Explodes, We've Got Loads!` → **The
  Kaboomery**, `Vanishing Cream going fast!` → **Vanishing Cream**.
* and Toontown Central gains the six buildings CLAUDE.md §0a is about: the
  Library, the Bank, the School House, Toon Hall, the Clothing Shop, the Pet
  Shop.

## Tunnel labels are derived now

`linktunnel_tt_2226` has always named hood `tt` and zone 2226, whose branch 2200
this repo extracts as `loopylane`. Every tunnel now carries a `dest_key` derived
that way, always present, and a `label` that is still inherited from the nearest
hand-graphed tunnel node where one exists — because those names are inconsistent
by history (Silly Street calls the way home `ttc`, Loopy Lane calls the same
tunnel `ttc-tunnel`) and renaming them is a graph migration, not this change.
`label` falls back to `dest_key`, which is what makes a zone with no hand graph
routable at all; `WalkableRegion.tunnel_by_label` answers to either vocabulary.

The fallback for a destination nothing has extracted is `<hood>_<branch>`
(`dd_1100`), **not** the bare hood abbreviation the hand graphs happen to use:
Donald's Dock's playground has three street tunnels and they would all have come
out `dd`.

## Where the resolver looks now

`task_resolver._door_candidates` builds one candidate list per zone: the
extracted doors first, then any hand-graph door node the extraction did not
claim, so nothing that resolved before stops resolving. The two are joined by
POSITION (a graph node within `DOOR_NODE_MATCH_UNITS`, 25 — the worst real
pairing is 7.1 units), never by name, since the names are the thing that
disagree.

The pairing is **closest-pair-first**. A building can have two doors: Toontown
Central's Toon HQ has two door origins 19 units apart, and pairing door-by-door
in file order let the first claim the node the second sits 1.5 units from —
which put the Toon HQ leg, every finished task's last drive, 19 units off the
door the graph recorded. `WalkableRegion.door_by_building` grew a `near=`
argument for the same reason.

A resolved DOOR now carries **both** a `door_point` (the extracted approach) and
a `door_node` when the graph has one. `task_missions` builds a
`navigate_mission.DoorTarget`, which resolves to the NODE whenever the graph has
it — so a door both sources know is driven exactly as it was, same target id,
same door-guard whitelist, same interior spawn table. Only a door the graph
never recorded resolves to the target object itself, and then:

* `_target_point` reads the coordinates off it and the field seeds there;
* the door guard is whitelisted by POSITION instead of by node (`assess` already
  took either);
* `tunnel_tick` takes the plain hold rather than the squared-entry sequencer,
  which needs a node to derive its perpendicular — no loss today, since every
  ungraphed door is a playground one and `door_entry_applies` excludes those;
* `--nav graph` refuses it BY NAME ("a door only the extracted world knows")
  rather than letting GraphPlanner raise something that reads like a corrupt
  mission.

## A defect this exposed, and fixed

Naming the playground doors made them targetable, and three of them turned out
to be **walkable and unreachable at once**: `resolve_approaches` took the
nearest standoff that was inside the region, and for Toon Hall that was a
77-square-unit porch the barrier subtraction had pinched off. A field seeded
there is infinite everywhere, so the visit resolved and could not be driven.

Approaches now prefer a standoff on the zone's largest walkable component —
**within the chosen direction only**, because preferring the main body across
the outward/inward sign flip would answer "the front of this building is walled
off" with a point round the back. Over all five zones that moves exactly one
door (Toon Hall, standoff 4 → 10) and no street door at all. The two gag shops
are also in pockets and are deliberately left alone: no outward standoff reaches
the main body, their pockets are connected at raster resolution — which is what
the follower actually uses — and the Toontown Central one is the live-tested
gag-shop detour. Both the extractor and `validate_world` now name a pocketed
approach instead of leaving it silent.

`tools/evaluate_field_nav` over Toontown Central: 41/44 simulated drives arrived
before, 45/48 after, with Toon Hall's four failures gone. The three that remain
are all `-> goofyspeedway`, whose own tunnel approach is off the main body and
which nothing routes to (FM-66).

## A second playground, as the proof

`donaldsdock` is in `ZONES` and extracted: 5 doors, all 5 named, 4 tunnels, all
with a derived `dest_key`, and it passes every zone-generic test — hazards,
ponds, approach walkability, keepout severance. It needed **one list entry**;
`HOOD_STORAGE` already covered TT/DD/MM/DG/BR/DL and the names come out of the
same table.

Nothing routes there yet, and that is not about names: there is no
inter-playground router and no hand graph, so `build_task_mission` refuses with
"no mission route to donaldsdock (not graphed yet)". `evaluate_field_nav` also
shows real geometry problems inside it (16/28 drives arrive; the Gag Shop
approach is unreachable) — a finding about that playground, waiting for someone
who wants to route there.

`validate_world._sibling_keys` was restricted to the same HOOD while adding it:
every hood is its own coordinate frame and they all sit around the origin, so a
Donald's Dock region happily "explains" a Toontown Central outlier as a
zone-transition frame.

## Still open

* **`street_playgrounds` / `supported_streets` still read `graphs.json`.** A
  zone with an extracted world and no graph resolves but cannot be routed to.
  Closing that is the inter-playground router, which is a separate piece of work
  — `_prefix` raises "no route between playgrounds yet" on purpose.
* **Interiors are unaffected and stay on `graphs.json`**, as intended. A visit to
  an ungraphed playground door therefore stops on the doormat and the indoor
  half is the user's, which is what the bot did before interiors were graphed.
* **Nothing here has run live.** The name change is offline-verifiable and is;
  the `DoorTarget` path is unit-tested end to end but no toon has walked into
  the Toontown Central Library yet. That is the first thing to watch.
* The **hand graph's door names are now known to be wrong in 15 places.** They
  are not the matching source any more, so this is cosmetic — but
  `graph_studio` still shows them, and `validate_world` prints the list.

## Validation available

* `python -m tools.validate_world` — recall against recorded poses, door and
  tunnel approach walkability, pocketed approaches, unlabelled tunnels, and the
  hand-graph door-name comparison.
* `python -m tools.evaluate_field_nav` — simulated drives between every door and
  tunnel of every zone.
* Real task-card captures in `reference_ui/` and `recordings/` are the check that
  a name is the one the GAME uses: the card text is the target.
* `python -m tools.ab_nav_report <run>...` if any of this touches steering.
