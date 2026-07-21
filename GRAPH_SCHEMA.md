# Graph schema v2 and the live editor

`graph_io.py` is the single load/save path for `graphs.json`. Old (v1) graphs
load unchanged; new fields are omitted from the JSON when they hold their
default, so untouched graphs stay diff-clean.

## Node fields

| Field      | Default      | Meaning |
|------------|--------------|---------|
| `label`    | `null`       | Machine name used as a `--target` (e.g. `mml-tunnel`). |
| `type`     | `"waypoint"` | `waypoint`, `tunnel`, or `door`. |
| `building` | `null`       | Human-readable building name on `door` nodes; task OCR text is matched against it (e.g. `Toon HQ`). |
| `avoid`    | `false`      | Hazard position (e.g. a cog building door). Never routed through, never a target. Avoid nodes may be isolated — no edges needed. |

## Planner semantics

- `avoid` nodes are stripped before planning; the graph must stay connected
  without them (checked at load into `GraphPlanner`).
- Tunnels and doors teleport the toon on contact, so an entrance is only valid
  as the **final target**. Leaf entrances stay in the graph (the toon starts
  on the tunnel edge it just exited); entrances with ≥2 edges are removed
  unless targeted, so no route can cut through one.

## Building graphs

The primary tool is **Graph Studio** (`graph_studio.py`), the browser-based
editor with record-by-walking, auto-record, undo/redo, and validation — see
`GRAPH_STUDIO.md`. It replaces the old Tkinter `graph_creator.py`.

```powershell
.\venv\Scripts\python.exe graph_studio.py            # live, connects to the game
.\venv\Scripts\python.exe graph_studio.py --sim      # simulator, no game needed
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
