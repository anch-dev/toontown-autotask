"""Pure graph-editing state for Graph Studio.

Owns one navigation graph at a time plus selection, undo/redo, the
record-by-walking chain, auto-record distance logic, and validation.
Persistence goes exclusively through graph_io (load_graph /
serialise_graph / save_graph). This module never touches the browser,
the game, or the network, so everything here is unit-testable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Hashable

import networkx as nx

from ttbot.navigation.graph_io import NODE_TYPES, load_graph, save_graph, serialise_graph
from ttbot.navigation.navigation import (
    DEFAULT_CORRIDOR_WIDTH,
    DEFAULT_NODE_AREA_SIZE,
    GraphPlanner,
    Point,
    distance,
)

UNDO_DEPTH = 200
DEFAULT_AUTO_SPACING = 20.0
TEXT_FIELDS = ("label", "building")

# Square side length stamped on a node created under each create mode, until
# the user edits one -- see StudioState.create_area_size.
# waypoint/door match the type's effective default (so area_size stays None
# and untouched graphs remain diff-clean); tunnel is deliberately smaller than
# the waypoint default, so it is persisted explicitly.
CREATE_AREA_SIZE = {"waypoint": 40.0, "tunnel": 10.0, "door": 0.0}
DEFAULT_CREATE_MODE = "waypoint"


def default_area_for_type(node_type: str) -> float:
    """Square side length used when a node carries no explicit area_size."""
    return 0.0 if node_type == "door" else DEFAULT_NODE_AREA_SIZE


class StudioState:
    """All graph mutations behind the studio, independent of the web layer.

    Every mutating method snapshots the graph for undo first. Consecutive
    text edits to the same node field coalesce into one undo step so typing
    a label is a single Ctrl+Z, not one per keystroke.

    Sizes are STICKY: the square a node is created with and the corridor
    width an edge is created with are whatever the user last set in the
    inspectors (``create_area_size`` / ``create_edge_width``), not the fixed
    defaults. Graphing a street means walking it dropping nodes, so a width
    typed once is meant for the whole run of them -- re-typing it on every
    node is the bug. Node sizes are remembered PER TYPE, because the type's
    size is what the create mode is for (a door is a zero-size target
    whatever square the last waypoint wanted). Like ``create_mode`` these are
    editor settings, not graph state: never snapshotted, so undo leaves them
    alone.
    """

    def __init__(self, path: Path | str, name: str | None = None) -> None:
        self.path = Path(path)
        self.name: str = ""
        self.graph: nx.Graph = nx.Graph()
        self.selected: Hashable | None = None
        self.selected_edge: tuple[Hashable, Hashable] | None = None
        self.dirty = False
        self.auto_record_enabled = False
        self.auto_record_spacing = DEFAULT_AUTO_SPACING
        self.create_mode = DEFAULT_CREATE_MODE
        self.create_area_size: dict[str, float] = dict(CREATE_AREA_SIZE)
        # None means "no explicit width" -- the fixed planner default.
        self.create_edge_width: float | None = None
        self._undo: list[tuple] = []
        self._redo: list[tuple] = []
        self._coalesce_tag: object = None

        available = self.disk_names()
        if name is None:
            name = available[0] if available else "untitled"
        if name in available:
            self.load(name)
        else:
            self.new_graph(name)

    # ------------------------------------------------------------------
    # Graph collection management (graphs.json entries)

    def disk_names(self) -> list[str]:
        if not self.path.exists():
            return []
        return sorted(json.loads(self.path.read_text()))

    def names(self) -> list[str]:
        return sorted(set(self.disk_names()) | ({self.name} if self.name else set()))

    def _require_new_name(self, name: object) -> str:
        cleaned = str(name or "").strip()
        if not cleaned:
            raise ValueError("Graph name must not be empty")
        if cleaned in self.names():
            raise ValueError(f'A graph named "{cleaned}" already exists')
        return cleaned

    def _rewrite_file(self, mutate) -> None:
        """Atomic rewrite of graphs.json for entry-level operations."""
        all_graphs = (
            json.loads(self.path.read_text()) if self.path.exists() else {}
        )
        mutate(all_graphs)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(all_graphs, indent=4) + "\n")
        temporary.replace(self.path)

    def load(self, name: str) -> None:
        """Switch to a graph stored on disk, discarding local history."""
        self.graph = load_graph(self.path, name)
        self.name = name
        self.selected = None
        self.selected_edge = None
        self.dirty = False
        self._reset_history()

    def new_graph(self, name: str) -> None:
        name = self._require_new_name(name)
        self.graph = nx.Graph(name=name)
        self.name = name
        self.selected = None
        self.selected_edge = None
        self.dirty = False
        self._reset_history()

    def duplicate(self, new_name: str) -> None:
        """Copy the current graph (with edits) under a new, unsaved name."""
        new_name = self._require_new_name(new_name)
        self.graph = self.graph.copy()
        self.name = new_name
        self.dirty = True
        self._reset_history()

    def rename(self, new_name: str) -> None:
        new_name = self._require_new_name(new_name)
        old_name = self.name
        if old_name in self.disk_names():
            self._rewrite_file(
                lambda all_graphs: all_graphs.update(
                    {new_name: all_graphs.pop(old_name)}
                )
            )
        self.name = new_name

    def delete_graph(self, name: str) -> None:
        if name not in self.names():
            raise ValueError(f'Unknown graph "{name}"')
        if name in self.disk_names():
            self._rewrite_file(lambda all_graphs: all_graphs.pop(name, None))
        if name == self.name:
            remaining = self.disk_names()
            if remaining:
                self.load(remaining[0])
            else:
                self.new_graph("untitled")

    def save(self) -> None:
        if not self.path.exists():
            self.path.write_text("{}")
        save_graph(self.path, self.name, self.graph)
        self.dirty = False

    # ------------------------------------------------------------------
    # Undo / redo

    def _reset_history(self) -> None:
        self._undo.clear()
        self._redo.clear()
        self._coalesce_tag = None

    def _snapshot(self, tag: object = None) -> None:
        if tag is not None and tag == self._coalesce_tag:
            self._redo.clear()
            return
        self._undo.append((self.graph.copy(), self.selected, self.selected_edge))
        if len(self._undo) > UNDO_DEPTH:
            del self._undo[0]
        self._redo.clear()
        self._coalesce_tag = tag

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append((self.graph, self.selected, self.selected_edge))
        self.graph, self.selected, self.selected_edge = self._undo.pop()
        self.dirty = True
        self._coalesce_tag = None
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append((self.graph, self.selected, self.selected_edge))
        self.graph, self.selected, self.selected_edge = self._redo.pop()
        self.dirty = True
        self._coalesce_tag = None
        return True

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    # ------------------------------------------------------------------
    # Selection and node/edge mutations

    def select(self, node: Hashable | None) -> None:
        if node is not None and node not in self.graph:
            raise ValueError(f"Unknown node: {node}")
        self.selected = node
        self.selected_edge = None
        self._coalesce_tag = None

    def select_edge(self, edge: tuple[Hashable, Hashable] | None) -> None:
        """Select an existing edge (clearing node selection), or None."""
        if edge is None:
            self.selected_edge = None
        else:
            left, right = edge
            if not self.graph.has_edge(left, right):
                raise ValueError(f"Unknown edge: {left}-{right}")
            self.selected_edge = (left, right)
            self.selected = None
        self._coalesce_tag = None

    def _forget_edge_selection(self, left: Hashable, right: Hashable) -> None:
        if self.selected_edge in ((left, right), (right, left)):
            self.selected_edge = None

    def _require_node(self, node: Hashable) -> None:
        if node not in self.graph:
            raise ValueError(f"Unknown node: {node}")

    def _next_id(self) -> int:
        integer_ids = [node for node in self.graph if isinstance(node, int)]
        return max(integer_ids, default=-1) + 1

    def _add_edge(self, left: Hashable, right: Hashable) -> None:
        attributes: dict[str, object] = {
            "weight": distance(
                tuple(self.graph.nodes[left]["pos"]),
                tuple(self.graph.nodes[right]["pos"]),
            )
        }
        # Only a width the user actually chose is stamped; the default stays
        # omitted so untouched graphs remain diff-clean on disk.
        if self.create_edge_width is not None:
            attributes["width"] = self.create_edge_width
        self.graph.add_edge(left, right, **attributes)

    def set_create_mode(self, mode: str) -> None:
        """Set the node type (and per-type size) new nodes are created with.

        This is a persistent editor setting, not a graph mutation: it is not
        snapshotted, so it survives undo/redo unchanged and stays active
        across placements until the user picks another mode.
        """
        if mode not in NODE_TYPES:
            raise ValueError(f'Unknown node type "{mode}"')
        self.create_mode = mode

    def add_node(self, x: float, y: float, *, connect: bool = False) -> int:
        self._snapshot()
        node = self._next_id()
        node_type = self.create_mode
        create_size = self.create_area_size.get(node_type, DEFAULT_NODE_AREA_SIZE)
        # Keep area_size omitted (None) when the mode's create size already
        # equals the type's effective default, so waypoints/doors stay
        # diff-clean; only tunnels persist an explicit smaller square.
        area_size = (
            None
            if create_size == default_area_for_type(node_type)
            else create_size
        )
        self.graph.add_node(
            node,
            pos=(float(x), float(y)),
            label=None,
            type=node_type,
            building=None,
            avoid=False,
            area_size=area_size,
        )
        if connect and self.selected is not None and self.selected in self.graph:
            self._add_edge(self.selected, node)
        self.selected = node
        self.dirty = True
        return node

    def move_node(self, node: Hashable, x: float, y: float) -> None:
        self._require_node(node)
        self._snapshot()
        self.graph.nodes[node]["pos"] = (float(x), float(y))
        for left, right in self.graph.edges(node):
            self.graph.edges[left, right]["weight"] = distance(
                tuple(self.graph.nodes[left]["pos"]),
                tuple(self.graph.nodes[right]["pos"]),
            )
        self.dirty = True

    def delete_node(self, node: Hashable) -> None:
        self._require_node(node)
        self._snapshot()
        if self.selected_edge is not None and node in self.selected_edge:
            self.selected_edge = None
        self.graph.remove_node(node)
        if self.selected == node:
            self.selected = None
        self.dirty = True

    def toggle_edge(self, left: Hashable, right: Hashable) -> None:
        self._require_node(left)
        self._require_node(right)
        if left == right:
            raise ValueError("Cannot connect a node to itself")
        self._snapshot()
        if self.graph.has_edge(left, right):
            self.graph.remove_edge(left, right)
            self._forget_edge_selection(left, right)
        else:
            self._add_edge(left, right)
        self.dirty = True

    def delete_edge(self, left: Hashable, right: Hashable) -> None:
        if not self.graph.has_edge(left, right):
            raise ValueError(f"Unknown edge: {left}-{right}")
        self._snapshot()
        self.graph.remove_edge(left, right)
        self._forget_edge_selection(left, right)
        self.dirty = True

    def set_field(self, node: Hashable, field: str, value: object) -> None:
        self._require_node(node)
        if field == "type":
            if value not in NODE_TYPES:
                raise ValueError(f'Unknown node type "{value}"')
        elif field == "avoid":
            value = bool(value)
        elif field in TEXT_FIELDS:
            value = str(value).strip() or None if value is not None else None
        elif field == "area_size":
            value = None if value in (None, "") else float(value)
            if value is not None and value < 0.0:
                raise ValueError("Node area size must not be negative")
            # Remembered for the next placement of this type, whether or not
            # the edit changes anything: re-typing the value the node already
            # has is the user stating it, and the early return below is about
            # the GRAPH, not about what they said.
            edited_type = self.graph.nodes[node].get("type", "waypoint")
            self.create_area_size[edited_type] = (
                default_area_for_type(edited_type) if value is None else value
            )
        else:
            raise ValueError(f'Unknown field "{field}"')
        data = self.graph.nodes[node]
        current = data.get(field, "waypoint" if field == "type" else None)
        if field == "avoid":
            current = bool(data.get("avoid", False))
        if current == value:
            return
        tag = ("field", node, field) if field in TEXT_FIELDS else None
        self._snapshot(tag)
        data[field] = value
        self.dirty = True

    def set_edge_width(
        self, left: Hashable, right: Hashable, value: object
    ) -> None:
        """Set a full corridor width, or None to restore the fixed default."""
        if not self.graph.has_edge(left, right):
            raise ValueError(f"Unknown edge: {left}-{right}")
        width = None if value in (None, "") else float(value)
        if width is not None and width <= 0.0:
            raise ValueError("Edge corridor width must be positive")
        # Remembered for every edge created from here on, unchanged edit
        # included -- same reasoning as area_size in set_field.
        self.create_edge_width = width
        if self.graph.edges[left, right].get("width") == width:
            return
        self._snapshot()
        self.graph.edges[left, right]["width"] = width
        self.dirty = True

    # ------------------------------------------------------------------
    # Record-by-walking

    def record(self, position: Point) -> int:
        """Drop a node at the toon's position, chained to the selection."""
        return self.add_node(position[0], position[1], connect=True)

    def set_auto_record(
        self,
        *,
        enabled: bool | None = None,
        spacing: float | None = None,
    ) -> None:
        if spacing is not None:
            spacing = float(spacing)
            if spacing <= 0:
                raise ValueError("Auto-record spacing must be positive")
            self.auto_record_spacing = spacing
        if enabled is not None:
            self.auto_record_enabled = bool(enabled)

    def maybe_auto_record(self, position: Point) -> int | None:
        """Drop a chained node once the toon is a spacing away from the anchor.

        The anchor is the current selection (normally the last recorded
        node), so the trigger is walked distance from the last node, never
        time. Callers must only pass positions with a coordinate lock.
        """
        if not self.auto_record_enabled:
            return None
        if self.selected is not None and self.selected in self.graph:
            anchor = tuple(self.graph.nodes[self.selected]["pos"])
            if distance(tuple(position), anchor) < self.auto_record_spacing:
                return None
        return self.record(position)

    # ------------------------------------------------------------------
    # Validation and view

    def validate(self) -> list[str]:
        """Non-blocking warnings about the current graph."""
        if self.graph.number_of_nodes() == 0:
            return ["Graph is empty"]
        warnings: list[str] = []
        try:
            GraphPlanner(self.graph)
        except ValueError as error:
            warnings.append(f"Planner: {error}")
        for node, data in sorted(
            self.graph.nodes(data=True), key=lambda item: str(item[0])
        ):
            node_type = data.get("type", "waypoint")
            if node_type == "tunnel" and not data.get("label"):
                warnings.append(f"Node {node}: tunnel without a label")
            if node_type == "door" and not data.get("building"):
                warnings.append(f"Node {node}: door without a building name")
            if not data.get("avoid") and self.graph.degree(node) == 0:
                warnings.append(f"Node {node}: isolated non-avoid node")
        for left, right in self.graph.edges:
            length = distance(
                tuple(self.graph.nodes[left]["pos"]),
                tuple(self.graph.nodes[right]["pos"]),
            )
            if length < 1e-6:
                warnings.append(f"Edge {left}-{right}: zero length")
        return warnings

    def view(self) -> dict[str, object]:
        """JSON-safe snapshot of everything the browser needs to render."""
        entry = serialise_graph(self.graph)
        for node in entry["nodes"]:
            default_area = default_area_for_type(node.get("type", "waypoint"))
            node["effective_area_size"] = float(
                node.get("area_size", default_area)
            )
        for edge in entry["edges"]:
            edge["effective_width"] = float(
                edge.get("width", DEFAULT_CORRIDOR_WIDTH)
            )
        return {
            "name": self.name,
            "names": self.names(),
            "disk_names": self.disk_names(),
            "dirty": self.dirty,
            "selected": self.selected,
            "selected_edge": (
                list(self.selected_edge) if self.selected_edge else None
            ),
            "nodes": entry["nodes"],
            "edges": entry["edges"],
            "warnings": self.validate(),
            "auto_record": {
                "enabled": self.auto_record_enabled,
                "spacing": self.auto_record_spacing,
            },
            "create_mode": self.create_mode,
            "create_area_size": dict(self.create_area_size),
            "create_edge_width": self.create_edge_width,
            "can_undo": self.can_undo,
            "can_redo": self.can_redo,
        }
