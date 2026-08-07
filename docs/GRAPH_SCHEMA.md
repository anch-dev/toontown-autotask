# Graph schema v2 and the live editor

> **Scope since 2026-08-06.** `graphs.json` is no longer where an outdoor route
> comes from — model-based navigation plans over the game's own collision
> geometry (docs/NAVIGATION.md). Everything in this file is still live and still
> maintained, for the jobs the extracted world cannot do: **ponds**
> (`fishing*` + `fisherman`), the **playground/street topology**
> `street_playgrounds` and `_return_leg` read, and the **per-leg fallback** for
> any zone with no extracted world. Door nodes still matter too: where both
> sources know a door, the leg target resolves to the graph NODE.
>
> **Interiors moved on 2026-08-07 and this file has not caught up in one
> place**: `expected-spawn` and the NPC stand point ARE derivable after all —
> from the shipped interior model's own `door_origin` and `npc_origin_*` nodes,
> in the frame the F1 panel reads (docs/NAVIGATION.md "Interiors"). The
> extracted room is what `indoor0/1/2` and `gagshop` now steer over, and the
> extracted spawn is what `match_interior` matches against. An interior graph is
> still REQUIRED — it is what a leg target resolves against, and nothing can
> build a leg for a zone with no graph entry — so everything below still holds;
> what has changed is that its coordinates are no longer the authority.
>
> What this changes in practice: corridor `width` and node `area_size` no longer
> shape an outdoor route (the field's clearance cost does), and hand-graphing a
> street is no longer a prerequisite for driving it.

`ttbot/navigation/graph_io.py` is the single load/save path for `graphs.json`. Old (v1) graphs
load unchanged; new fields are omitted from the JSON when they hold their
default, so untouched graphs stay diff-clean.

## Node fields

| Field       | Default      | Meaning |
|-------------|--------------|---------|
| `label`     | `null`       | Machine name used as a `--target` (e.g. `mml-tunnel`). |
| `type`      | `"waypoint"` | `waypoint`, `tunnel`, or `door`. |
| `building`  | `null`       | Human-readable building name on `door` nodes; task OCR text is matched against it (e.g. `Toon HQ`). |
| `interior`  | `null`       | graphs.json key of the INTERIOR graph behind a `door` node (e.g. `gagshop`). What makes indoor navigation routable — see "Interior graphs" below. |
| `avoid`     | `false`      | Hazard position (e.g. a cog building door). Never routed through, never a target. Avoid nodes may be isolated — no edges needed. |
| `area_size` | `null`       | Full side length of the node's navigation square, in world units. When omitted, the effective size is `0` for `door` nodes (a point target) and `40` (`DEFAULT_NODE_AREA_SIZE`) for everything else. |

`area_size` is consumed at planning time by `navigation.route_geometry`, which
turns it into a `NodeArea` of radius `area_size / 2` (falling back to the same
per-type default when unset) for the gap planner's corridor/node-area machinery
built by `street_runtime`. Graph Studio's **new:** mode selector stamps a
per-type default on creation (waypoint `40`, tunnel `10`, door `0`); waypoint and
door match their built-in default and so stay unset, while a new tunnel node
persists `area_size: 10` (see GRAPH_STUDIO.md).

## Planner semantics

- `avoid` nodes are stripped before planning; the graph must stay connected
  without them (checked at load into `GraphPlanner`).
- Tunnels and doors teleport the toon on contact, so an entrance is only valid
  as the **final target**. Leaf entrances stay in the graph (the toon starts
  on the tunnel edge it just exited); entrances with ≥2 edges are removed
  unless targeted, so no route can cut through one.
- **Edgeless door targets** (a `door` node authored on a corridor boundary
  with no edges) are routable as a target via *virtual attachment*: for that
  route only, `GraphPlanner._attach_target_door` splices a temporary
  attachment node onto the corridor whose rectangle contains the door (or the
  nearest corridor otherwise) and adds a short final-approach edge out to the
  doormat. The base graph is never mutated, so other routes in the same
  session still see the door as unconnected and no route can transit through
  it. A door that already carries an edge is routed through that edge as
  before. When walking into a target door, the DoorGuard's `target_door`
  whitelist exempts it from the keep-out veto and from the gap planner's door
  wedges, while every OTHER door is still hard-avoided. `navigate_street
  --target-door <node_id>` drives a single street to a door and holds forward
  briefly on arrival (`--door-walk-in` seconds) so the toon steps onto the
  mat; transition detection is the mission layer's job.

## Interior graphs

A building's inside is an ordinary graph in its own coordinate frame (interiors
have their own, and the F1 panel reads them fine -- once the bot has switched to
the indoor camera, which it does before reading anything; see CLAUDE.md
"Indoors"). What makes one drivable is `graph_io.interior_problems`, which
returns the reasons it is not; empty means it is. Every "no" is a supported
answer that degrades to the pre-interiors behaviour -- park on the doormat and
let the user do the indoor half -- never an error.

Three labelled nodes, and the role of each is a rule the loader does **not**
enforce, so getting one wrong is silent until a live run:

| Label            | Type       | Why |
|------------------|------------|-----|
| `exit`           | `door`     | The door back out; the target of the walk-out mission. |
| `npc`            | `waypoint` | Where the toon stands to talk. **Not a door** -- nothing teleports there, and `GraphPlanner` strips doors before checking the graph has a routable backbone, so an interior of nothing but doors is refused outright with "no routable street-backbone nodes". |
| `expected-spawn` | `avoid`    | Where the toon LANDS coming in, used to identify which interior it walked into. A marker, not topology: `avoid` is what lets it be isolated *and* keeps it out of the routable set. Left a `door` it becomes a `DoorGuard` keep-out on the doormat, 8.5 units of hard block straight across the walk in; left a plain waypoint it is an isolated node and fails the connectivity check instead. |

### Which interior did the toon walk into?

Two shapes, and `graph_io.interior_candidates` returns both as
`{graph key: spawn point}`:

- **A door that names its interior.** A playground's Gag Shop / Toon HQ door
  carries `interior: "<key>"`, so there is nothing to choose and the recorded
  spawn is never consulted.
- **A door that names nothing.** Every NPC building: a street's buildings share
  a handful of layouts rather than having one graph each, so the door *cannot*
  name what is behind it. The candidates are every drivable interior that no
  door names and that recorded a real `expected-spawn`, and
  `indoor_visit.match_interior` picks the nearest to the toon's first indoor
  pose.

**The spawn POINT now comes from the model** (2026-08-07,
`task_missions.world_interior_spawns`): the candidate LIST is still this
graph's answer, but each spawn is replaced by the extracted world's where one
exists — `door_origin` plus a fixed offset, which is where the toon lands to
0.01 units over every recording on disk. A key with no extracted world keeps
the graph's, so the overlay can only add precision.

**And the named/unnamed split above became load-bearing to the decimal.** The
gag shop and `toon_interior` share a `door_origin`, so their derived spawns are
the SAME POINT — `graph_io.named_interiors` keeping a named interior out of the
matcher's pool is the only reason that is harmless. The closest UNNAMED pair is
4.14 units against `DEFAULT_SPAWN_MARGIN` 2.0; `tools/extract_world` prints
both numbers on every run.

Interiors a door names are deliberately kept OUT of the unnamed pool: the gag
shop's doormat is 2.6 units from `indoor0`'s spawn, which no matcher could
separate.

The match refuses rather than guesses, on two counts -- a pose more than 12
units from everything, and one that fails to beat the runner-up by 2 units.
The second is the real constraint: `indoor0` and `indoor1` are only 4.2 units
apart. `test_graph_io.ShippedInteriorTests` checks every offered spawn still
identifies itself, so a newly graphed layout that lands on top of another fails
there rather than driving the toon through the wrong room.

### Arrival

How close "arrived" is comes from the LEG, not the node
(`task_missions.INTERIOR_ARRIVAL_RADIUS`, 2.5 units): `plan_leg` zeroes the
final node area whenever a leg sets `arrival_radius`, so a node stamped with
Graph Studio's default waypoint area of 40 cannot swallow the room and report
the toon arrived at the counter the moment it walks in.

`test_task_missions.ShippedInteriorDriveTests` drives **every** graphed
interior offline, in and out, from four starting headings -- run it after
graphing a new one. `test_graph_io.ShippedInteriorTests` pins which interiors
are still half-graphed (today: `indoor1`, which has a second door nobody has
labelled `npc`).

## Fishing: the pond in a playground graph

A fishing task ("Recover 4 Goldfish **by:** Fishing") is routed entirely off
graph data, so graphing a pond enables fishing in that playground with no code
change — the same property interiors have. Two labelled nodes in the
**playground** graph, and that is the whole convention:

| Label | Type | Why |
|-------|------|-----|
| `fishing_dock` — or anything starting `fishing` | `waypoint` | The board the toon stands on; the fishing UI appears by itself once it is there. Several boards is normal (a pond has a whole jetty), so number them — `fishing_dock2`, … — and the FIRST by label is taken. Any board fishes the same pond, so all that matters is that it is the **same** board every run. |
| `fisherman` | `waypoint` | Where the toon stands to open the sell panel. |

Both `waypoint`, never `door`: nothing teleports at either, and `GraphPlanner`
strips doors before checking a graph has a routable backbone (the mistake that
made `indoor1` un-drivable). This is **enforced**: a labelled dock or
fisherman typed `door`/`tunnel` makes the resolver refuse the pond with a
reason naming the retype, because the mistake otherwise surfaces two layers
away — the shipped TTC pond was first graphed exactly this way, the card
resolved, and the failure appeared only as `GraphPlanner` pruning the dock
from the planning graph (which made the fisherman, whose only corridor runs
through it, unreachable) while `door_avoidance` stood ready to veto the walk
onto the board.

The dock match is a prefix on the bare word `fishing` rather than on a spelling
of "dock", because a label is a human's typing — the shipped TTC pond is
graphed **`fishing-pod-1`** — and a hyphen should not cost a graph migration.
`fisherman` is not swept up by it; it starts "fisher".

**Arrival is the LEG's, not the node's**, exactly as it is for an interior:
`task_missions.STAND_ARRIVAL_RADIUS` (2.5 units) against the street default of
7.0, because both are "stand exactly HERE" targets — the fishing UI only
appears with the toon on the boards and the sell panel only opens with it up
against the NPC, so 7.0 parks the toon near both and gets neither.

A playground missing either label is refused **by name**
(`task_resolver._resolve_activity`), naming the label to graph and pointing at
Graph Studio — the honest failure, because guessing a node near the water walks
the toon into the pond and never casts. FISHING.md has the rest.

## Building graphs

The primary tool is **Graph Studio** (`tools/graph_studio.py`), the browser-based
editor with record-by-walking, auto-record, undo/redo, and validation — see
`GRAPH_STUDIO.md`. It replaces the old Tkinter `tools/graph_creator.py`.

```powershell
.\venv\Scripts\python.exe tools/graph_studio.py            # live, connects to the game
.\venv\Scripts\python.exe tools/graph_studio.py --sim      # simulator, no game needed
```

## Fallback: the live editor inside the navigator

For quick tweaks during a navigation run, the in-run live editor is still
available. Run the navigator with `--edit` (driving pauses while editing):

```powershell
.\venv\Scripts\python.exe navigate_street.py --edit --dry-run
```

Controls (work while Toontown has focus, capital letters via the global
hotkeys; also clickable buttons at the bottom of the graph window):

| Key | Action |
|-----|--------|
| E   | Toggle edit mode / driving |
| N   | Record a node at the toon's current position (chains an edge from the selection) |
| S   | Save the graph to graphs.json |
| L   | Edit the selected node's label (type, Enter commits, Esc cancels) |
| B   | Edit the selected node's building name |
| T   | Cycle the selected node's type: waypoint → tunnel → door |
| A   | Toggle the selected node's avoid flag |
| Del | Delete the selected node |

Mouse: left-click selects / adds / drags a node; right-click toggles an edge
between the selection and the clicked node.

Rendering: tunnels are cyan triangles, doors are green squares, avoid nodes
are red with an X. A node shows its label, or its building name if unlabeled.

## Suggested conventions for the finalized street graphs

- Label each street's two tunnels `<zone>-tunnel` (e.g. `ttc-tunnel`,
  `mml-tunnel`) and set type `tunnel`.
- Every enterable shop front gets a `door` node with its exact in-game
  building name, connected by one edge to the nearest street waypoint.
- Cog building doors and any entrance the bot must never touch get `avoid`.
- For the deliberately "dangerous" stress-test graphs, save them as separate
  entries (e.g. `loopylane-danger`) so the safe graph stays intact.
