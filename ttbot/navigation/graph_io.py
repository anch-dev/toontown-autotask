"""Shared loading and serialisation for graphs.json (schema v2).

Node fields:
  id        int (or string for virtual nodes; saved graphs use ints)
  x, y      world coordinates from the F1 panel
  label     optional machine name used as a navigation target ("mml-tunnel")
  type      "waypoint" (default) | "tunnel" | "door"
  building  optional human-readable building name for door nodes, matched
            against task OCR text ("Toontown Central Toon HQ")
  interior  optional graphs.json key of the INTERIOR graph behind a door node
            ("gagshop", "toonhq"); what makes indoor navigation routable
  avoid     true marks a hazard position (e.g. a cog building door) that
            planning must never route through; avoid nodes may be isolated
  area_size optional full side length of the node's navigation square

Fields at their defaults are omitted on save so v1 graphs stay diff-clean.

Edge fields:
  width     optional full walkable corridor width in world units; when absent,
            navigation uses its fixed default
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Hashable

import networkx as nx

from ttbot.navigation.navigation import distance

NODE_TYPES = ("waypoint", "tunnel", "door")
ENTRANCE_TYPES = ("tunnel", "door")

# The labels an interior graph carries, and what each one is for.  They are a
# CONTRACT, not a convention: ``interior_problems`` refuses an interior that
# breaks it, so a half-graphed building degrades to the old "park at the door
# and let the user walk in" behaviour -- with a printed reason -- instead of
# loading a mission that cannot be planned.
#
#   exit            the door back out to the street.  Type ``door``.
#   npc             where the toon stands to talk.  A ``waypoint``: nothing
#                   teleports there, and a graph of nothing but doors is
#                   refused by GraphPlanner outright.
#   expected-spawn  where the toon LANDS coming through the street door, used
#                   to identify WHICH interior it just walked into (see
#                   ``interior_candidates``).  A marker, not topology, so it is
#                   flagged ``avoid``: never routed through, never a target,
#                   and allowed to be isolated.  Leaving it a ``door`` would
#                   put a DoorGuard keep-out on the doormat, right across the
#                   walk to the NPC.
INTERIOR_EXIT_LABEL = "exit"
INTERIOR_NPC_LABEL = "npc"
INTERIOR_SPAWN_LABEL = "expected-spawn"


def load_graph(path: Path, name: str) -> nx.Graph:
    """Load one world-coordinate navigation graph from a graphs.json file."""
    all_graphs = json.loads(Path(path).read_text())
    if name not in all_graphs:
        available = ", ".join(sorted(all_graphs))
        raise ValueError(f'Unknown graph "{name}". Available graphs: {available}')
    return graph_from_snapshot(name, all_graphs[name])


def graph_from_snapshot(name: str, data: dict) -> nx.Graph:
    """Build a graph from one graphs.json-format entry.

    Shared by :func:`load_graph` and recording replay, whose manifests
    embed ``serialise_graph`` snapshots of the graphs a run drove with.
    """
    graph = nx.Graph(name=name)
    for node in data["nodes"]:
        node_type = node.get("type", "waypoint")
        if node_type not in NODE_TYPES:
            raise ValueError(
                f'Node {node["id"]} in "{name}" has unknown type "{node_type}"'
            )
        area_size = node.get("area_size")
        if area_size is not None and float(area_size) < 0.0:
            raise ValueError(f'Node {node["id"]} in "{name}" has negative area_size')
        graph.add_node(
            node["id"],
            pos=(float(node["x"]), float(node["y"])),
            label=node.get("label"),
            type=node_type,
            building=node.get("building"),
            interior=node.get("interior"),
            avoid=bool(node.get("avoid", False)),
            area_size=(float(area_size) if area_size is not None else None),
        )
    for edge in data["edges"]:
        width = edge.get("width")
        if width is not None and float(width) <= 0.0:
            raise ValueError(
                f'Edge {edge["start"]}-{edge["end"]} in "{name}" has non-positive width'
            )
        graph.add_edge(
            edge["start"],
            edge["end"],
            weight=float(edge["distance"]),
            width=(float(width) if width is not None else None),
        )
    return graph


def serialise_graph(graph: nx.Graph) -> dict[str, list[dict[str, object]]]:
    """Serialise back to the graphs.json entry format, omitting defaults."""
    nodes = []
    for node, data in sorted(graph.nodes(data=True), key=lambda item: item[0]):
        x, y = data["pos"]
        entry: dict[str, object] = {
            "id": node,
            "x": float(x),
            "y": float(y),
            "label": data.get("label"),
        }
        if data.get("type", "waypoint") != "waypoint":
            entry["type"] = data["type"]
        if data.get("building"):
            entry["building"] = data["building"]
        if data.get("interior"):
            entry["interior"] = data["interior"]
        if data.get("avoid"):
            entry["avoid"] = True
        if data.get("area_size") is not None:
            entry["area_size"] = float(data["area_size"])
        nodes.append(entry)

    edges = []
    for left, right in graph.edges:
        start, end = sorted((left, right))
        start_pos = tuple(graph.nodes[start]["pos"])
        end_pos = tuple(graph.nodes[end]["pos"])
        entry = {
            "start": start,
            "end": end,
            "distance": distance(start_pos, end_pos),
        }
        if graph.edges[left, right].get("width") is not None:
            entry["width"] = float(graph.edges[left, right]["width"])
        edges.append(entry)
    edges.sort(key=lambda edge: (edge["start"], edge["end"]))
    return {"nodes": nodes, "edges": edges}


def save_graph(path: Path, name: str, graph: nx.Graph) -> None:
    """Atomically rewrite one graph entry inside a graphs.json file."""
    path = Path(path)
    all_graphs = json.loads(path.read_text())
    all_graphs[name] = serialise_graph(graph)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(all_graphs, indent=4) + "\n")
    temporary.replace(path)


def hazard_nodes(graph: nx.Graph) -> list[Hashable]:
    """All nodes flagged avoid, whether or not they are connected."""
    return [node for node, data in graph.nodes(data=True) if data.get("avoid")]


def _load_all(path: Path) -> dict:
    """Every graphs.json entry, raw, or {} when it is missing/corrupt.

    Raw JSON on purpose (no networkx, no planner): the interior helpers below
    are called by :mod:`task_missions` and :mod:`preflight`, both of which stay
    import-light.
    """
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _labelled(entry: dict, label: str) -> dict | None:
    for node in entry.get("nodes", ()):
        if node.get("label") == label:
            return node
    return None


def interior_problems(entry: dict) -> list[str]:
    """Why this graph cannot be driven as an interior; empty means it can.

    Every check here is a mistake that is otherwise INVISIBLE until a live run,
    because none of them raise at load time -- they surface as a planner
    refusal or as a toon that will not walk:

    * a missing ``exit``/``npc`` label leaves the indoor legs nothing to steer
      at (``interior1`` is like this today: it has a second door but nobody has
      said which node is the NPC);
    * an ``npc`` typed ``door`` makes the whole graph doors, and GraphPlanner
      refuses that outright ("no routable street-backbone nodes") because it
      strips doors before checking the graph has a backbone;
    * an ``expected-spawn`` left as a ``door`` puts a DoorGuard keep-out on the
      doormat -- 8.5 units of hard block straight across the walk to the NPC --
      and one that is neither a door nor ``avoid`` is an isolated waypoint,
      which fails GraphPlanner's connectivity check instead.
    """
    problems: list[str] = []
    for label in (INTERIOR_EXIT_LABEL, INTERIOR_NPC_LABEL):
        if _labelled(entry, label) is None:
            problems.append(f"no node labelled {label!r}")
    npc = _labelled(entry, INTERIOR_NPC_LABEL)
    if npc is not None and npc.get("type") == "door":
        problems.append(
            f"the {INTERIOR_NPC_LABEL!r} node is typed 'door'; an NPC stand is "
            "a waypoint (a graph of only doors has no routable backbone)"
        )
    spawn = _labelled(entry, INTERIOR_SPAWN_LABEL)
    if spawn is not None and not spawn.get("avoid"):
        problems.append(
            f"the {INTERIOR_SPAWN_LABEL!r} node must be flagged 'avoid'; it is "
            "a marker, not somewhere to walk through or steer at"
        )
    return problems


def interior_spawn(entry: dict) -> tuple[float, float] | None:
    """Where the toon lands coming in, for identifying which interior this is.

    Falls back to the ``exit`` doormat when no ``expected-spawn`` was recorded.
    That fallback is only ever good enough for an interior a door NAMES (where
    there is nothing to choose between): the doormat is the same handful of
    units from the door in every layout, so it cannot separate one NPC building
    from another -- ``interior_candidates`` never offers an unnamed interior
    without a real spawn for exactly that reason.
    """
    node = (
        _labelled(entry, INTERIOR_SPAWN_LABEL)
        or _labelled(entry, INTERIOR_EXIT_LABEL)
    )
    if node is None:
        return None
    try:
        return (float(node["x"]), float(node["y"]))
    except (KeyError, TypeError, ValueError):
        return None


def resolve_interior(path: Path, graph_key: str, node_id: Hashable) -> str | None:
    """The interior a door NAMES, when the bot can actually drive it.

    None -- "this door does not name a drivable interior" -- for every way the
    binding can be incomplete: no ``interior`` on the door, no such graph, or a
    graph :func:`interior_problems` rejects.  None is a supported answer, not an
    error: the caller either falls back to identifying the interior from the
    spawn (:func:`interior_candidates`) or parks at the door for the user.
    """
    all_graphs = _load_all(Path(path))
    named = None
    for node in (all_graphs.get(graph_key) or {}).get("nodes", ()):
        if node.get("id") == node_id:
            named = node.get("interior")
            break
    if not named:
        return None
    entry = all_graphs.get(named)
    if not entry or interior_problems(entry):
        return None
    return named


def named_interiors(path: Path) -> set[str]:
    """Every interior some door names, in any graph.

    The complement is what an UNNAMED door may have walked into: a playground
    door says outright which building it is, so those interiors must not also
    be offered to the spawn matcher -- the gag shop's doormat is 2.6 units from
    ``indoor0``'s spawn, which no matcher can separate.
    """
    all_graphs = _load_all(Path(path))
    return {
        node["interior"]
        for entry in all_graphs.values()
        if isinstance(entry, dict)
        for node in entry.get("nodes", ())
        if node.get("interior")
    }


def interior_candidates(
    path: Path, graph_key: str, node_id: Hashable
) -> dict[str, tuple[float, float]]:
    """Which interiors this door could lead to: ``{graph key: spawn point}``.

    Two shapes, and the caller treats them the same way -- match the toon's
    first indoor pose against the spawns and take the nearest:

    * **A door that names its interior** (a playground's Gag Shop / Toon HQ)
      returns exactly that one, so the "match" is a foregone conclusion and no
      coordinate read can talk the bot out of it.
    * **A door that names nothing** (every NPC building: a street's buildings
      share a handful of layouts rather than having one graph each, so a door
      cannot name what it leads to) returns every drivable interior that no
      door names and that recorded a real ``expected-spawn``.

    Empty means "no indoor navigation for this door" -- park for the user.
    """
    named = resolve_interior(Path(path), graph_key, node_id)
    all_graphs = _load_all(Path(path))
    if named is not None:
        spawn = interior_spawn(all_graphs[named])
        return {named: spawn} if spawn is not None else {}
    claimed = named_interiors(Path(path))
    candidates: dict[str, tuple[float, float]] = {}
    for key, entry in all_graphs.items():
        if not isinstance(entry, dict) or key in claimed:
            continue
        # A real recorded spawn, not the doormat fallback: without one there is
        # nothing to tell this layout from the next.
        if _labelled(entry, INTERIOR_SPAWN_LABEL) is None:
            continue
        if interior_problems(entry):
            continue
        spawn = interior_spawn(entry)
        if spawn is not None:
            candidates[key] = spawn
    return candidates


def find_building(graph: nx.Graph, building: str) -> Hashable | None:
    """Case-insensitive exact match of a door node by building name."""
    wanted = building.strip().lower()
    for node, data in graph.nodes(data=True):
        name = data.get("building")
        if name is not None and name.strip().lower() == wanted:
            return node
    return None
