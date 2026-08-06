"""Live TTC playground graph traversal.

Run this command, then focus the game during the countdown. The script refreshes
the F1 coordinate panel automatically. Press Escape at any time to release all
movement keys.

Examples:
  python navigate_ttc.py --target loopylane
  python navigate_ttc.py --target hq --dry-run
  python navigate_ttc.py --node 13 --dry-run
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from math import atan2, cos, degrees, radians, sin
from pathlib import Path

from ttbot.paths import GRAPHS_JSON

import numpy as np
import win32api
import win32con
import cv2 as cv

from ttbot.capture.apply_filter import FilterApplier
from ttbot.capture.backends import BACKENDS, DEFAULT_BACKEND, create_capture
from ttbot.input import backends as input_backends
from ttbot.input.backends import create_input
from ttbot.input.backends import BACKENDS as INPUT_BACKENDS
from ttbot.input.backends import DEFAULT_BACKEND as DEFAULT_INPUT_BACKEND
from ttbot.navigation.graph_io import load_graph
from ttbot.navigation.navigation import ControlCommand, GraphPlanner, PathFollower
from ttbot.dashboard.navigation_visualizer import GraphVisualizer


def circular_mean(values: list[float]) -> float:
    x = sum(cos(radians(value)) for value in values)
    y = sum(sin(radians(value)) for value in values)
    return degrees(atan2(y, x)) % 360.0


class KeyController:
    def __init__(self, *, enabled: bool, input=None) -> None:
        self.enabled = enabled
        self.state = {"up": False, "left": False, "right": False}
        self._input = input

    @property
    def input(self):
        """The process's input backend, resolved late (see street_runtime)."""
        return self._input if self._input is not None else input_backends.current()

    def _set(self, key: str, pressed: bool) -> None:
        if self.state[key] == pressed:
            # F1 refresh can clear Toontown's internal held-key state. Re-send
            # KEYDOWN after every refresh even when our desired state did not
            # change -- and the posted backend needs it for a second reason:
            # the game releases every held button on WM_KILLFOCUS.
            if pressed and self.enabled:
                self.input.key_down(key, repeat=True)
            return
        self.state[key] = pressed
        if self.enabled:
            if pressed:
                self.input.key_down(key)
            else:
                self.input.key_up(key)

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
    target.add_argument("--target", default="loopylane")
    target.add_argument("--node", type=int)
    parser.add_argument("--graph", type=Path, default=GRAPHS_JSON)
    parser.add_argument("--window", default="Toontown Rewritten")
    parser.add_argument(
        "--capture-backend",
        choices=BACKENDS,
        default=DEFAULT_BACKEND,
        help=(
            "how to read the screen (default: %(default)s). 'wgc' reads the "
            "game window's own frames and keeps working with other windows on "
            "top of it; 'dxcam' duplicates a rectangle of the desktop and goes "
            "blind when anything covers the game. Neither can read a MINIMISED "
            "window"
        ),
    )
    parser.add_argument(
        "--input-backend",
        choices=INPUT_BACKENDS,
        default=DEFAULT_INPUT_BACKEND,
        help=(
            "how synthetic keys and clicks reach the game (default: "
            "%(default)s). 'posted' addresses the game's window directly, so "
            "the run never has to hold the foreground and you can use the "
            "computer while it plays; 'foreground' is pyautogui, which lands "
            "in whatever window has focus and is what every run before "
            "2026-08-06 used. With 'posted', keep the MOUSE off the game "
            "window: real pointer motion still reaches it and can move the "
            "click target out from under a click"
        ),
    )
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
        help="disable the live TTC graph window",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--countdown", type=int, default=3)
    args = parser.parse_args()

    graph = load_graph(args.graph, "ttc")
    planner = GraphPlanner(graph)
    visualizer = None if args.no_visualization else GraphVisualizer(graph)
    capture = create_capture(args.capture_backend, args.window)
    # One backend per PROCESS: a run that posted its arrow keys and
    # clicked with pyautogui would drive a background window and click
    # at the foreground. Installed here because it needs the hwnd.
    input_backends.install(create_input(
        args.input_backend, capture.hwnd, dry_run=args.dry_run))
    detector = FilterApplier("coord-detector")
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

    print("Focus Toontown; F1 coordinate refresh is automatic.")
    print("Escape is the emergency stop.")
    if visualizer is not None:
        cv.namedWindow("TTC Navigation", cv.WINDOW_NORMAL)
        cv.imshow("TTC Navigation", visualizer.render())
        cv.waitKey(1)
    for remaining in range(args.countdown, 0, -1):
        print(f"Starting in {remaining}...")
        time.sleep(1)

    frame_period = 1.0 / max(args.fps, 1.0)
    try:
        while not escape_pressed():
            started = time.perf_counter()
            if not args.no_f1_refresh:
                input_backends.current().press("f1")
                if args.f1_settle > 0:
                    time.sleep(args.f1_settle)
            frame = capture.get_screenshot()
            _, infos = detector.apply(frame)
            raw_coordinate = infos.get("CoordDetectorOCR.0", {})
            coordinate, used_cached_heading = heading_cache.resolve(raw_coordinate)
            coordinate_result = getattr(detector.filters[0], "result", None)
            view_status = "WAITING FOR COORDINATES"
            if all(key in coordinate for key in ("x", "y", "h")):
                samples.append(coordinate)
                lost_since = None
                view_status = (
                    "HEADING CACHED" if used_cached_heading else "ACQUIRING COORDINATES"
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
                if follower is None:
                    route = planner.plan(
                        position,
                        target_label=None if args.node is not None else args.target,
                        target_id=args.node,
                    )
                    follower = PathFollower(
                        route.points,
                        corridors=route.corridors,
                        node_areas=route.node_areas,
                    )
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
                cv.imshow(
                    "TTC Navigation",
                    visualizer.render(
                        route=route,
                        position=position,
                        game_heading=heading,
                        command=command,
                        status=view_status,
                        coordinate_frame=frame,
                        coordinate_result=coordinate_result,
                        raw_coordinate=raw_coordinate,
                        smoothed_coordinate=smoothed_coordinate,
                        key_state=controller.state,
                        loop_ms=loop_ms,
                    ),
                )
                cv.waitKey(1)
            elapsed = time.perf_counter() - started
            if elapsed < frame_period:
                time.sleep(frame_period - elapsed)
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        controller.stop()
        if visualizer is not None:
            cv.destroyWindow("TTC Navigation")
    print("Stopped.")


if __name__ == "__main__":
    main()
