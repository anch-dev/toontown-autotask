"""Shared loading and serialisation for graphs.json (schema v2).

Node fields:
  id        int (or string for virtual nodes; saved graphs use ints)
  x, y      world coordinates from the F1 panel
  label     optional machine name used as a navigation target ("mml-tunnel")
  type      "waypoint" (default) | "tunnel" | "door"
  building  optional human-readable building name for door nodes, matched
            against task OCR text ("Toontown Central Toon HQ")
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

from navigation import distance

NODE_TYPES = ("waypoint", "tunnel", "door")
ENTRANCE_TYPES = ("tunnel", "door")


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


def find_building(graph: nx.Graph, building: str) -> Hashable | None:
    """Case-insensitive exact match of a door node by building name."""
    wanted = building.strip().lower()
    for node, data in graph.nodes(data=True):
        name = data.get("building")
        if name is not None and name.strip().lower() == wanted:
            return node
    return None
