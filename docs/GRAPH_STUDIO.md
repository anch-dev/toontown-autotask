# Graph Studio

> **What is still worth graphing (2026-08-06).** Outdoor streets and playgrounds
> are *extracted*, not drawn — model-based navigation plans over the game's own
> collision geometry (docs/NAVIGATION.md), so graphing a new street is no longer
> how you make it drivable. Graph Studio remains the tool for the things no
> extraction gives: **interiors** (an `expected-spawn` and NPC nodes),
> **ponds** (`fishing*` + `fisherman`), and the playground/street topology the
> router still reads. Graphing an interior is the highest-value use of it today:
> the three street NPC layouts (`indoor0/1/2`) drive end to end, but the TTC
> **playground** buildings the extracted door names just made routable — the
> Library, the School House, the Bank, Toon Hall, the Clothing Shop, the Pet
> Shop — have no interior graph, so a visit stops on the doormat and the
> conversation is the user's.

`tools/graph_studio.py` is the graph-creation tool: a local web app for building
and editing the navigation graphs in `graphs.json`. It **replaces the old
Tkinter `tools/graph_creator.py`** and supersedes `ttbot/navigation/live_graph_editor.py` for most
editing (the live editor remains available inside `ttbot/mission/navigate_street.py --edit`
for quick in-run tweaks).

The Python backend owns the graph state and the live position feed; the
browser page is the view/controller over a websocket. Everything is served
from localhost with no CDN dependencies, so it works fully offline. All
persistence goes through `ttbot/navigation/graph_io.py` (schema v2, atomic writes, defaults
omitted), so saved graphs stay diff-clean.

## Running

```powershell
# Live mode: connects to the running game window ("Toontown Rewritten")
.\venv\Scripts\python.exe tools/graph_studio.py

# Simulator mode: no game needed; drive a fake toon with WASD/arrows
.\venv\Scripts\python.exe tools/graph_studio.py --sim
```

The server prints its URL (default `http://127.0.0.1:8765/`) and opens your
browser automatically (`--no-browser` to skip). Useful flags:

| Flag | Default | Meaning |
|------|---------|---------|
| `--sim` | off | Simulator mode, no game required. |
| `--port` | `8765` | HTTP/websocket port. |
| `--graphs` | `graphs.json` | Graphs file to edit. |
| `--graph` | first on disk | Graph name to open at startup. |
| `--window` | `Toontown Rewritten` | Game window title (live mode). |
| `--record-key` | `n` | Global record hotkey letter (live mode). |
| `--fps` | `12` | Capture/OCR rate (live mode). |
| `--f1-settle` | `0.01` | Seconds to wait after each F1 refresh. |

Live mode reuses the `ttbot/mission/navigate_street.py` pipeline: DXCam capture,
coordinate OCR (`coord-detector` filter), heading cache, and 5-sample
median smoothing. **The F1 coordinate refresh is only pressed while the
Toontown window is in the foreground** — switching to your browser or any
other app never gets F1 spammed at it. While the game is unfocused the
position feed shows STALE and auto-record pauses.

## Recording a street, start to finish

1. Start the studio in live mode, and in the game walk to one end of the
   street (e.g. just outside a tunnel).
2. In the browser: **New** graph, name it (e.g. `punchlineplace`).
3. Focus the game and press **N** (the global record hotkey — it works
   while the game has focus, and *only* while the game has focus). The
   first node drops at your feet. Each further press drops a node chained
   by an edge to the previous one.
4. Or better, turn on **auto-record**: tick "auto every" in the toolbar
   (default 20 units, adjustable). Now just walk the street; a chained
   node is dropped automatically every 20 walked units — the trigger is
   distance from the last recorded node, never time, and nothing drops
   while the coordinate lock is lost. Walk the full street once and you
   have the whole polyline.
5. Turn auto-record off, then clean up in the browser: drag nodes to
   straighten the line (edge weights update automatically), delete extras
   (Del), click a wrong edge and press Del to remove it, add missing edges
   in edge mode (Edge button or hold **E**: click node A then node B, or
   just drag from one node to the other), and branch side paths by
   selecting a node and walking/recording again — recording always chains
   from the current selection.
6. Mark the special nodes in the inspector:
   - both street tunnels: type `tunnel`, label `<zone>-tunnel`
     (e.g. `ttc-tunnel`, `mml-tunnel`);
   - each enterable shop: type `door` + exact in-game `building` name;
   - cog building doors and other hazards: tick `avoid`.
   Set a node's **square** side length and each selected edge's corridor
   **width** where the defaults (40 world units each) do not match the
   map. Ordinary nodes default to a 40-unit square; doors
   default to a zero-size target area. Leaving either field blank restores
   its default.

   Both fields are **sticky**: the square you set is reused by every node
   you place of that type afterwards, and the width you set is reused by
   every edge you create afterwards, so a corridor whose width you typed
   once is graphed at that width all the way down. Blanking a field goes
   back to the default and makes *that* what the next placement gets. The
   `rec:` readout in the status bar spells out what the next node and edge
   will be given.

   To avoid retyping the type on every node, use the **new:** mode selector
   in the toolbar (see below) *before* placing/recording — every node then
   drops as that type at its current size.
7. Watch the **Validation** panel — it flags disconnected graphs (via the
   real `GraphPlanner`), unlabeled tunnels, doors without building names,
   isolated non-avoid nodes, and zero-length edges. Warnings never block
   saving.
8. **Save** (Ctrl+S). Nothing is ever written to `graphs.json` until you
   ask; the unsaved dot on the Save button and the browser tab title track
   dirty state.

### Danger-variant workflow

To make a deliberately dangerous stress-test graph: open the safe graph
(e.g. `loopylane2`), press **Duplicate** — the name prompt defaults to
`loopylane2-danger` — then edit the copy (route through cog-heavy areas,
clear `avoid` flags, etc.) and Save. The duplicate only exists in memory
until you save it, and the original entry on disk is never touched.

## New-node mode

The toolbar's **new:** segmented control (Waypoint / Tunnel / Door) picks the
type stamped on every node you create next — click-placed, recorded with **N**,
or auto-recorded — so you never have to retype the type per node. The active
segment is highlighted, and the choice persists across placements (and across
undo/redo and graph switches) until you pick another. Each type also carries a
**square** size stamped on creation, starting at:

| Mode | Type | Starting square (side length) |
|------|------|-------------------------------|
| Waypoint | `waypoint` | 40 u |
| Tunnel | `tunnel` | 10 u |
| Door | `door` | 0 u (a point target) |

Because waypoint (40) and door (0) already equal their type's built-in default,
those nodes leave `area_size` unset (diff-clean on disk); a tunnel node persists
its explicit `area_size: 10`.

Those sizes are only the starting point: **the square a node is created with is
the last one you set on a node of that type**, and the corridor width an edge is
created with is the last width you set in the Edge inspector — a width still
left at the default stays unset on disk, as before. Setting a square on a
waypoint does not move the tunnel or door size, because that per-type size is
what the mode is for. Like the mode itself, both are editor settings rather than
graph state: undo never reverts them, and they carry across graph switches. The
mode still never touches already-placed nodes — edit their type/size in the
inspector as before, and the inspector `square` field still overrides the
per-type size on any node.

## Controls

Canvas:

| Input | Action |
|-------|--------|
| Click node | Select; the inspector edits its type, labels, and square size |
| Drag node | Move it; incident edge weights update to euclidean distance |
| Click empty space | Add a node there (chained to selection when "chain" is on) |
| Click an edge | Select the edge (~8 px tolerance); the Edge inspector edits its rectangle width or deletes it |
| **Edge** toolbar button, or hold **E** | Edge mode: click node A then node B, *or* drag from one node to another (rubber-band line), to toggle the edge between them — adds it if missing, removes it if present |
| Drag empty space / middle-drag | Pan |
| Mouse wheel | Zoom, centered on the cursor |
| **Del** / Backspace | Delete the selected node, or the selected edge |
| **Ctrl+Z** / **Ctrl+Y** | Undo / redo (every mutation, 200 steps deep) |
| **Ctrl+S** | Save |
| **F** | Fit view to the graph |
| **Esc** | Deselect |

Recording:

| Input | Action |
|-------|--------|
| **N** while the game has focus (live mode; `--record-key` to change) | Record a node at the toon's position, chained to the selection |
| Record button | Same, from the browser |
| "auto every _X_ u" toggle | Auto-record a chained node every X walked units |

Simulator mode only:

| Input | Action |
|-------|--------|
| **WASD** / arrow keys (in the browser) | Drive the fake toon |
| **N** (in the browser) | Record a node |

Typing in the inspector's text fields never triggers canvas hotkeys, and
the live-mode global record hotkey only fires while the game window has
focus, so it cannot fire while you type in the browser.

Rendering: navigation node squares are translucent blue and edge rectangles
translucent green; the selected area turns pink. Waypoints are blue circles,
tunnels cyan triangles, doors green markers, and avoid nodes red with an X.
The toon is the orange arrow with a breadcrumb trail of its last ~200
positions.

## Graph management

The dropdown switches between all graphs in the file (with a confirm
prompt if you have unsaved changes). New / Duplicate create in-memory
graphs that appear on disk only when saved. Rename moves the entry on disk
immediately; Delete removes it after a confirmation. Save writes just the
current graph's entry atomically via `graph_io.save_graph` — other entries
in `graphs.json` are byte-for-byte untouched.

## Architecture / testing

- `tools/graph_studio_state.py` — all graph mutations (add/move/delete/edge,
  undo/redo, record chaining, auto-record spacing logic, duplication,
  validation) in a plain class with no web, game, or UI dependencies.
- `tools/graph_studio.py` — aiohttp server, websocket API, live capture/OCR
  feed thread, global hotkey thread, and the `--sim` toon.
- `tools/graph_studio.html` — the whole UI in one file (no build step).
- `tests/test_graph_studio.py` — unit tests for the state class:
  `.\venv\Scripts\python.exe -m unittest test_graph_studio`
