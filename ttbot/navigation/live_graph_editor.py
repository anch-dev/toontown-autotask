"""Mouse and keyboard editing for a live GraphVisualizer graph panel."""

from __future__ import annotations

from math import hypot
from pathlib import Path
from typing import Callable, Hashable

import cv2 as cv
import networkx as nx
import numpy as np

from ttbot.navigation.graph_io import save_graph, serialise_graph
from ttbot.navigation.navigation import NODE_TYPES, Point, distance
from ttbot.dashboard.navigation_visualizer import GraphVisualizer


class LiveGraphEditor:
    """Mutate and save a navigation graph through an OpenCV window.

    Editing is only performed while ``active`` is true. New recorded nodes
    connect to the current selection, then become selected themselves, making
    repeated N presses a convenient path-recording workflow.
    """

    def __init__(
        self,
        graph: nx.Graph,
        visualizer: GraphVisualizer,
        graph_path: Path,
        graph_name: str,
        *,
        active: bool = False,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.graph = graph
        self.visualizer = visualizer
        self.graph_path = graph_path
        self.graph_name = graph_name
        self.active = active
        self.selected: Hashable | None = None
        self.dragging: Hashable | None = None
        self.dirty = False
        self.message = ""
        self.label_buffer: str | None = None
        self.label_target: str = "label"
        self.current_position: Point | None = None
        self._on_change = on_change or self.visualizer.refresh

    def _button_rectangles(self) -> dict[str, tuple[int, int, int, int]]:
        y1 = self.visualizer.height - 36
        y2 = self.visualizer.height - 7
        widths = {
            "mode": 78,
            "record": 90,
            "save": 72,
            "delete": 88,
            "label": 76,
            "type": 58,
            "avoid": 64,
            "building": 58,
        }
        rectangles = {}
        x = 10
        for action, width in widths.items():
            rectangles[action] = (x, y1, x + width, y2)
            x += width + 8
        return rectangles

    def _button_at(self, x: int, y: int) -> str | None:
        for action, (x1, y1, x2, y2) in self._button_rectangles().items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                return action
        return None

    def _handle_button(self, action: str) -> None:
        if action == "mode":
            self.active = not self.active
            self.dragging = None
            self.message = (
                "Edit mode enabled" if self.active else "Edit mode disabled"
            )
            return
        if not self.active:
            self.message = "Click EDIT before using graph tools"
            return
        if action == "record":
            if self.current_position is None:
                self.message = "Cannot record: waiting for current coordinates"
            else:
                self.add_node(self.current_position)
        elif action == "save":
            self.save()
        elif action == "delete":
            self.delete_selected()
        elif action == "label":
            self._start_text_entry("label")
        elif action == "type":
            self.cycle_type()
        elif action == "avoid":
            self.toggle_avoid()
        elif action == "building":
            self._start_text_entry("building")

    def _start_text_entry(self, field: str) -> None:
        if self.selected is None:
            self.message = f"Select a node before editing its {field}"
            return
        current = self.graph.nodes[self.selected].get(field)
        self.label_target = field
        self.label_buffer = "" if current is None else str(current)

    def cycle_type(self) -> None:
        if self.selected is None or self.selected not in self.graph:
            self.message = "No node selected"
            return
        data = self.graph.nodes[self.selected]
        current = data.get("type", "waypoint")
        data["type"] = NODE_TYPES[
            (NODE_TYPES.index(current) + 1) % len(NODE_TYPES)
        ]
        self._changed(f"Node {self.selected} type: {data['type']}")

    def toggle_avoid(self) -> None:
        if self.selected is None or self.selected not in self.graph:
            self.message = "No node selected"
            return
        data = self.graph.nodes[self.selected]
        data["avoid"] = not data.get("avoid", False)
        state = "AVOID" if data["avoid"] else "normal"
        self._changed(f"Node {self.selected}: {state}")

    def _changed(self, message: str) -> None:
        self.dirty = True
        self.message = message
        self._on_change()

    def _next_node_id(self) -> int:
        integer_ids = [node for node in self.graph if isinstance(node, int)]
        return max(integer_ids, default=-1) + 1

    def _node_at(self, x: int, y: int, radius: float = 12.0) -> Hashable | None:
        if x >= self.visualizer.graph_width:
            return None
        candidates = []
        for node, data in self.graph.nodes(data=True):
            px, py = self.visualizer.viewport.transform(tuple(data["pos"]))
            candidates.append((hypot(px - x, py - y), node))
        if not candidates:
            return None
        pixel_distance, node = min(candidates, key=lambda item: item[0])
        return node if pixel_distance <= radius else None

    def add_node(self, point: Point) -> Hashable:
        node = self._next_node_id()
        self.graph.add_node(
            node,
            pos=(float(point[0]), float(point[1])),
            label=None,
            type="waypoint",
            building=None,
            avoid=False,
        )
        if self.selected is not None and self.selected in self.graph:
            self.graph.add_edge(
                self.selected,
                node,
                weight=distance(tuple(self.graph.nodes[self.selected]["pos"]), point),
            )
        self.selected = node
        self._changed(f"Added node {node} at ({point[0]:.3f}, {point[1]:.3f})")
        return node

    def delete_selected(self) -> None:
        if self.selected is None or self.selected not in self.graph:
            self.message = "No node selected"
            return
        deleted = self.selected
        self.graph.remove_node(deleted)
        self.selected = None
        self.dragging = None
        self._changed(f"Deleted node {deleted}")

    def toggle_edge(self, other: Hashable) -> None:
        if self.selected is None or self.selected not in self.graph:
            self.selected = other
            self.message = f"Selected node {other}"
            return
        if other == self.selected:
            return
        if self.graph.has_edge(self.selected, other):
            self.graph.remove_edge(self.selected, other)
            action = "Removed"
        else:
            left = tuple(self.graph.nodes[self.selected]["pos"])
            right = tuple(self.graph.nodes[other]["pos"])
            self.graph.add_edge(self.selected, other, weight=distance(left, right))
            action = "Added"
        self._changed(f"{action} edge {self.selected} - {other}")

    def mouse_callback(
        self,
        event: int,
        x: int,
        y: int,
        flags: int,
        _parameter: object = None,
    ) -> None:
        if event == cv.EVENT_LBUTTONDOWN:
            action = self._button_at(x, y)
            if action is not None:
                self._handle_button(action)
                return
        if not self.active or self.label_buffer is not None:
            return
        if event == cv.EVENT_LBUTTONDOWN:
            node = self._node_at(x, y)
            if node is None:
                if (
                    x < self.visualizer.graph_width
                    and 38 <= y < self.visualizer.height - 58
                ):
                    self.add_node(self.visualizer.viewport.inverse((x, y)))
                    self.dragging = self.selected
            else:
                self.selected = node
                self.dragging = node
                self.message = f"Selected node {node}"
        elif event == cv.EVENT_MOUSEMOVE and self.dragging is not None:
            if flags & cv.EVENT_FLAG_LBUTTON:
                point = self.visualizer.viewport.inverse((x, y))
                self.graph.nodes[self.dragging]["pos"] = point
                for left, right in self.graph.edges(self.dragging):
                    start = tuple(self.graph.nodes[left]["pos"])
                    end = tuple(self.graph.nodes[right]["pos"])
                    self.graph.edges[left, right]["weight"] = distance(start, end)
                self._changed(
                    f"Moved node {self.dragging} to ({point[0]:.3f}, {point[1]:.3f})"
                )
        elif event == cv.EVENT_LBUTTONUP:
            self.dragging = None
        elif event == cv.EVENT_RBUTTONDOWN:
            node = self._node_at(x, y)
            if node is not None:
                self.toggle_edge(node)

    def set_field(self, field: str, value: str | None) -> None:
        if self.selected is None or self.selected not in self.graph:
            self.message = "No node selected"
            return
        self.graph.nodes[self.selected][field] = value or None
        shown = value if value else "(none)"
        self._changed(f"Node {self.selected} {field}: {shown}")

    def set_label(self, label: str | None) -> None:
        self.set_field("label", label)

    def handle_key(self, key: int, current_position: Point | None) -> None:
        if key < 0:
            return
        key8 = key & 0xFF
        if self.label_buffer is not None:
            if key8 in (10, 13):
                value = self.label_buffer.strip()
                self.label_buffer = None
                self.set_field(self.label_target, value)
            elif key8 in (8, 127):
                self.label_buffer = self.label_buffer[:-1]
            elif key8 == 27:
                self.label_buffer = None
                self.message = f"{self.label_target.capitalize()} edit cancelled"
            elif 32 <= key8 <= 126:
                self.label_buffer += chr(key8)
            return

        if key8 in (ord("e"), ord("E")):
            self.active = not self.active
            self.dragging = None
            self.message = "Edit mode enabled" if self.active else "Edit mode disabled"
            return
        if not self.active:
            return
        if key8 in (ord("n"), ord("N")):
            if current_position is None:
                self.message = "Cannot record: waiting for current coordinates"
            else:
                self.add_node(current_position)
        elif key8 in (ord("s"), ord("S")):
            self.save()
        elif key8 in (ord("l"), ord("L")):
            self._start_text_entry("label")
        elif key8 in (ord("b"), ord("B")):
            self._start_text_entry("building")
        elif key8 in (ord("t"), ord("T")):
            self.cycle_type()
        elif key8 in (ord("a"), ord("A")):
            self.toggle_avoid()
        elif key8 in (8, 127) or key in (3014656, 65535):
            self.delete_selected()

    def serialise(self) -> dict[str, list[dict[str, object]]]:
        return serialise_graph(self.graph)

    def save(self) -> None:
        save_graph(self.graph_path, self.graph_name, self.graph)
        self.dirty = False
        self.message = f"Saved {self.graph_name} to {self.graph_path}"

    def render_overlay(self, image: np.ndarray) -> np.ndarray:
        if self.selected is not None and self.selected in self.graph:
            point = self.visualizer.viewport.transform(
                tuple(self.graph.nodes[self.selected]["pos"])
            )
            cv.circle(image, point, 10, (255, 80, 255), 2, cv.LINE_AA)
            cv.putText(
                image,
                str(self.selected),
                (point[0] + 9, point[1] + 15),
                cv.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 150, 255),
                1,
                cv.LINE_AA,
            )

        if not self.active:
            self._draw_buttons(image)
            return image

        cv.rectangle(
            image,
            (0, image.shape[0] - 65),
            (self.visualizer.graph_width, image.shape[0]),
            (15, 17, 21),
            -1,
        )
        state = "EDIT GRAPH"
        if self.dirty:
            state += " | UNSAVED"
        if self.selected is not None and self.selected in self.graph:
            data = self.graph.nodes[self.selected]
            state += f" | #{self.selected} {data.get('type', 'waypoint')}"
            if data.get("building"):
                state += f" [{data['building']}]"
            if data.get("avoid"):
                state += " AVOID"
        controls = "click select/add/drag | right-click edge | T type A avoid B bldg"
        cv.putText(
            image,
            state,
            (12, image.shape[0] - 45),
            cv.FONT_HERSHEY_SIMPLEX,
            0.48,
            (80, 220, 255),
            1,
            cv.LINE_AA,
        )
        prompt = (
            f"{self.label_target.capitalize()}: {self.label_buffer}_"
            if self.label_buffer is not None
            else (self.message or controls)
        )
        cv.putText(
            image,
            prompt,
            (260, image.shape[0] - 45),
            cv.FONT_HERSHEY_SIMPLEX,
            0.38,
            (225, 228, 234),
            1,
            cv.LINE_AA,
        )
        self._draw_buttons(image)
        return image

    def _draw_buttons(self, image: np.ndarray) -> None:
        labels = {
            "mode": "DRIVE" if self.active else "EDIT",
            "record": "RECORD",
            "save": "SAVE",
            "delete": "DELETE",
            "label": "LABEL",
            "type": "TYPE",
            "avoid": "AVOID",
            "building": "BLDG",
        }
        for action, (x1, y1, x2, y2) in self._button_rectangles().items():
            enabled = self.active or action == "mode"
            fill = (70, 105, 125) if enabled else (48, 50, 56)
            border = (100, 220, 255) if action == "mode" else (125, 135, 150)
            cv.rectangle(image, (x1, y1), (x2, y2), fill, -1)
            cv.rectangle(image, (x1, y1), (x2, y2), border, 1)
            cv.putText(
                image,
                labels[action],
                (x1 + 8, y1 + 20),
                cv.FONT_HERSHEY_SIMPLEX,
                0.42,
                (240, 242, 245) if enabled else (120, 125, 135),
                1,
                cv.LINE_AA,
            )
