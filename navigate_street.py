"""Live Loopy Lane graph traversal without cog avoidance.

Run this command, then focus the game during the countdown. The script refreshes
the F1 coordinate panel automatically. Press Escape at any time to release all
movement keys.

The selected graph is ``loopylane2`` from graphs.json. It is the cleaner,
single-path Loopy Lane graph and has both tunnel endpoints labelled.

Examples:
  python navigate_street.py --target mml-tunnel
  python navigate_street.py --target ttc-tunnel --dry-run
  python navigate_street.py --node 8 --dry-run
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from math import atan2, cos, degrees, radians, sin
from pathlib import Path

import cv2 as cv
import networkx as nx
import numpy as np
import pyautogui as pg
import win32api
import win32con

from apply_filter import FilterApplier
from dxcam_capture import DXCamCapture
from live_graph_editor import LiveGraphEditor
from navigation import ControlCommand, GraphPlanner, PathFollower
from navigation_visualizer import GraphVisualizer


STREET_NAME = "Loopy Lane"
STREET_GRAPH = "loopylane2"
DEFAULT_TARGET = "mml-tunnel"
COORDINATE_FRAME_SIZE = (800, 600)


class GlobalHotkeys:
    """Edge-trigger editor shortcuts that work while Toontown has focus."""

    KEYS = {
        ord("E"): ord("e"),
        ord("N"): ord("n"),
        ord("S"): ord("s"),
        ord("L"): ord("l"),
        win32con.VK_DELETE: 3014656,
    }

    def __init__(self, get_key_state=win32api.GetAsyncKeyState) -> None:
        self.get_key_state = get_key_state
        self.down = {virtual_key: False for virtual_key in self.KEYS}

    def poll(self) -> list[int]:
        pressed = []
        for virtual_key, editor_key in self.KEYS.items():
            state = self.get_key_state(virtual_key)
            is_down = bool(state & 0x8000)
            if is_down and not self.down[virtual_key]:
                pressed.append(editor_key)
            self.down[virtual_key] = is_down
        return pressed


def load_graph(path: Path, name: str = STREET_GRAPH) -> nx.Graph:
    """Load one world-coordinate navigation graph from graphs.json."""
    all_graphs = json.loads(path.read_text())
    if name not in all_graphs:
        available = ", ".join(sorted(all_graphs))
        raise ValueError(f'Unknown graph "{name}". Available graphs: {available}')

    data = all_graphs[name]
    graph = nx.Graph(name=name)
    for node in data["nodes"]:
        graph.add_node(
            node["id"],
            pos=(float(node["x"]), float(node["y"])),
            label=node.get("label"),
        )
    for edge in data["edges"]:
        graph.add_edge(
            edge["start"],
            edge["end"],
            weight=float(edge["distance"]),
        )
    return graph


def circular_mean(values: list[float]) -> float:
    x = sum(cos(radians(value)) for value in values)
    y = sum(sin(radians(value)) for value in values)
    return degrees(atan2(y, x)) % 360.0


class KeyController:
    def __init__(self, *, enabled: bool) -> None:
        self.enabled = enabled
        self.state = {"up": False, "left": False, "right": False}

    def _set(self, key: str, pressed: bool) -> None:
        if self.state[key] == pressed:
            # F1 refresh can clear Toontown's internal held-key state.
            if pressed and self.enabled:
                pg.keyDown(key)
            return
        self.state[key] = pressed
        if self.enabled:
            (pg.keyDown if pressed else pg.keyUp)(key)

    def apply(self, command: ControlCommand) -> None:
        self._set("up", command.forward)
        self._set("left", command.left)
        self._set("right", command.right)

    def stop(self) -> None:
        for key in self.state:
            self._set(key, False)


class HeadingCache:
    """Persist the last observed heading while position OCR remains valid."""

    def __init__(self) -> None:
        self.value: float | None = None

    def resolve(
        self, coordinate: dict[str, float]
    ) -> tuple[dict[str, float], bool]:
        resolved = dict(coordinate)
        if "h" in resolved:
            self.value = resolved["h"]
            return resolved, False
        if all(key in resolved for key in ("x", "y")) and self.value is not None:
            resolved["h"] = self.value
            return resolved, True
        return resolved, False


def escape_pressed() -> bool:
    return bool(win32api.GetAsyncKeyState(win32con.VK_ESCAPE) & 0x8000)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--target",
        default=DEFAULT_TARGET,
        choices=("ttc-tunnel", "mml-tunnel"),
        help="named Loopy Lane endpoint (default: %(default)s)",
    )
    target.add_argument("--node", type=int, help="navigate to a graph node ID")
    parser.add_argument("--graph", type=Path, default=Path("graphs.json"))
    parser.add_argument("--window", default="Toontown Rewritten")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--f1-settle",
        type=float,
        default=0.01,
        help="seconds to wait after each F1 refresh before capturing",
    )
    parser.add_argument(
        "--no-f1-refresh",
        action="store_true",
        help="disable automatic F1 coordinate-panel refresh",
    )
    parser.add_argument(
        "--no-visualization",
        action="store_true",
        help="disable the live Loopy Lane graph window",
    )
    parser.add_argument(
        "--edit",
        action="store_true",
        help="start with live graph editing enabled (driving is paused)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--countdown", type=int, default=3)
    args = parser.parse_args()
    if args.edit and args.no_visualization:
        parser.error("--edit requires the graph visualization")

    capture = DXCamCapture(args.window)
    graph = load_graph(args.graph)
    planner = GraphPlanner(graph)
    visualizer = None if args.no_visualization else GraphVisualizer(graph)
    editor = (
        None
        if visualizer is None
        else LiveGraphEditor(
            graph,
            visualizer,
            args.graph,
            STREET_GRAPH,
            active=args.edit,
        )
    )
    coordinate_filter = FilterApplier("coord-detector").filters[0]
    coordinate_crops = coordinate_filter.config["crops"]
    coordinate_roi = (
        min(crop["top_left"][0] for crop in coordinate_crops),
        min(crop["top_left"][1] for crop in coordinate_crops),
        max(crop["bottom_right"][0] for crop in coordinate_crops),
        max(crop["bottom_right"][1] for crop in coordinate_crops),
    )
    controller = KeyController(enabled=not args.dry_run)
    heading_cache = HeadingCache()
    samples: deque[dict[str, float]] = deque(maxlen=5)
    follower: PathFollower | None = None
    route = None
    lost_since: float | None = None
    last_report = 0.0
    position = None
    heading = None
    command = None
    smoothed_coordinate = None
    window_title = f"{STREET_NAME} Navigation"
    editor_hotkeys = GlobalHotkeys()
    editor_interacted = False
    view_render_args: dict[str, object] = {}

    def show_editor() -> None:
        if visualizer is None or editor is None:
            return
        image = visualizer.render(**view_render_args)
        cv.imshow(window_title, editor.render_overlay(image))

    def editor_mouse_callback(
        event: int,
        x: int,
        y: int,
        flags: int,
        parameter: object = None,
    ) -> None:
        nonlocal editor_interacted
        if editor is None:
            return
        editor.mouse_callback(event, x, y, flags, parameter)
        editor_interacted = True

    def apply_editor_key(key: int) -> None:
        nonlocal command, follower, planner, route
        if editor is None:
            return
        was_editing = editor.active
        editor.handle_key(key, position)
        reconcile_editor_mode(was_editing)

    def reconcile_editor_mode(was_editing: bool) -> None:
        nonlocal command, follower, planner, route
        if editor is None or editor.active == was_editing:
            return

        controller.stop()
        follower = None
        route = None
        command = None
        if not editor.active:
            try:
                planner = GraphPlanner(graph)
                planner.resolve_target(
                    target_label=None if args.node is not None else args.target,
                    target_id=args.node,
                )
            except (ValueError, nx.NetworkXException) as error:
                editor.active = True
                editor.message = f"Cannot drive: {error}"

    print(f"Navigating {STREET_NAME} using graph {STREET_GRAPH}.")
    print("Cog avoidance is not enabled yet.")
    print("Focus Toontown; F1 coordinate refresh is automatic.")
    print("Escape is the emergency stop.")
    if visualizer is not None:
        cv.namedWindow(window_title, cv.WINDOW_NORMAL)
        cv.setMouseCallback(window_title, editor_mouse_callback)
        show_editor()
        cv.waitKey(1)
    for remaining in range(args.countdown, 0, -1):
        print(f"Starting in {remaining}...")
        time.sleep(1)

    pg.PAUSE = 0
    frame_period = 1.0 / max(args.fps, 1.0)
    capture.start_stream(target_fps=round(max(args.fps, 1.0)))
    try:
        while not escape_pressed():
            started = time.perf_counter()
            label_started_this_loop = False
            if editor is not None:
                global_keys = editor_hotkeys.poll()
                # Label characters belong to the focused graph window. Polling
                # still updates hotkey edge state so letters typed in a label
                # do not fire as commands afterward.
                if editor.label_buffer is None:
                    for key in global_keys:
                        if editor.active or (key & 0xFF) in (ord("e"), ord("E")):
                            label_was_inactive = editor.label_buffer is None
                            apply_editor_key(key)
                            if (
                                (key & 0xFF) in (ord("l"), ord("L"))
                                and label_was_inactive
                                and editor.label_buffer is not None
                            ):
                                label_started_this_loop = True
            if not args.no_f1_refresh:
                pg.press("f1")
                if args.f1_settle > 0:
                    time.sleep(args.f1_settle)
            frame = capture.get_screenshot()
            coordinate_frame = frame
            expected_width, expected_height = COORDINATE_FRAME_SIZE
            if frame.shape[:2] != (expected_height, expected_width):
                coordinate_frame = cv.resize(
                    frame,
                    COORDINATE_FRAME_SIZE,
                    interpolation=cv.INTER_AREA,
                )
            coordinate_result = coordinate_filter.detector.detect(
                coordinate_frame,
                coordinate_roi,
            )
            raw_coordinate = coordinate_result.coordinates
            coordinate, used_cached_heading = heading_cache.resolve(raw_coordinate)
            view_status = "WAITING FOR COORDINATES"
            if all(key in coordinate for key in ("x", "y", "h")):
                samples.append(coordinate)
                lost_since = None
                view_status = (
                    "HEADING CACHED"
                    if used_cached_heading
                    else "ACQUIRING COORDINATES"
                )
            else:
                if lost_since is None:
                    lost_since = time.monotonic()
                if time.monotonic() - lost_since >= 0.25:
                    controller.stop()
                    samples.clear()
                    view_status = "COORDINATES LOST"
                else:
                    view_status = "COORDINATES DEGRADED"

            if len(samples) == samples.maxlen:
                position = (
                    float(np.median([sample["x"] for sample in samples])),
                    float(np.median([sample["y"] for sample in samples])),
                )
                heading = circular_mean([sample["h"] for sample in samples])
                smoothed_coordinate = {
                    "x": position[0],
                    "y": position[1],
                    "h": heading,
                }
                if all("z" in sample for sample in samples):
                    smoothed_coordinate["z"] = float(
                        np.median([sample["z"] for sample in samples])
                    )
                if editor is not None and editor.active:
                    controller.stop()
                    command = None
                    view_status = "EDITING GRAPH | DRIVING PAUSED"
                else:
                    if follower is None:
                        route = planner.plan(
                            position,
                            target_label=None if args.node is not None else args.target,
                            target_id=args.node,
                        )
                        follower = PathFollower(route.points)
                        print(
                            f"Route {route.node_ids}; start snap "
                            f"{route.start_distance:.1f} units"
                        )

                    command = follower.update(position, heading)
                    controller.apply(command)
                    view_status = "DRY RUN" if args.dry_run else "DRIVING"
                    if used_cached_heading:
                        view_status += " | HEADING CACHED"
                    now = time.monotonic()
                    if now - last_report >= 0.25:
                        mode = "DRY RUN" if args.dry_run else "DRIVING"
                        print(
                            f"{mode} pos=({position[0]:.1f}, {position[1]:.1f}) "
                            f"heading={heading:.1f} error={command.heading_error:+.1f} "
                            f"remaining={command.distance_to_target:.1f} "
                            f"segment={command.segment_index}"
                        )
                        last_report = now
                    if command.arrived:
                        controller.stop()
                        print("Target reached.")
                        return

            if visualizer is not None:
                loop_ms = (time.perf_counter() - started) * 1000.0
                editor.current_position = position
                view_render_args = {
                    "route": route,
                    "position": position,
                    "game_heading": heading,
                    "command": command,
                    "status": view_status,
                    "coordinate_frame": coordinate_frame,
                    "coordinate_result": coordinate_result,
                    "raw_coordinate": raw_coordinate,
                    "smoothed_coordinate": smoothed_coordinate,
                    "key_state": controller.state,
                    "loop_ms": loop_ms,
                }
                show_editor()
                editor_interacted = False
                editing_before_wait = editor.active
                key = cv.waitKeyEx(1)
                reconcile_editor_mode(editing_before_wait)
                # E/N/S/L/Delete are handled globally above. Passing the same
                # event from HighGUI as well would toggle or mutate twice.
                reserved = {
                    ord("e"),
                    ord("E"),
                    ord("n"),
                    ord("N"),
                    ord("s"),
                    ord("S"),
                    ord("l"),
                    ord("L"),
                    3014656,
                    65535,
                }
                duplicate_label_key = (
                    label_started_this_loop
                    and (key & 0xFF) in (ord("l"), ord("L"))
                )
                if not duplicate_label_key and (
                    editor.label_buffer is not None or key not in reserved
                ):
                    apply_editor_key(key)
                # Mouse callbacks run inside waitKeyEx. Repaint their result
                # now, before the next capture/OCR cycle can delay the UI.
                if editor_interacted or key >= 0:
                    show_editor()
                    # imshow() only queues a frame; without pumping HighGUI's
                    # message loop here, Windows won't actually paint it until
                    # the next waitKeyEx call, which can be a full capture/OCR
                    # cycle away.
                    cv.waitKey(1)
            elapsed = time.perf_counter() - started
            if elapsed < frame_period:
                time.sleep(frame_period - elapsed)
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        controller.stop()
        capture.stop_stream()
        if visualizer is not None:
            cv.destroyWindow(window_title)
    print("Stopped.")


if __name__ == "__main__":
    main()
