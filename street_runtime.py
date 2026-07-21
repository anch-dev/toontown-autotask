"""Shared live-navigation runtime for the street and mission entry points.

Everything here was extracted from navigate_street.py so that
navigate_mission.py can drive the exact same OCR smoothing, cog avoidance,
steering, and dashboard machinery without duplicating it.

Contents:
  * target resolution against a loaded graph (labels and building names)
  * KeyController / HeadingCache / EmergencyStop / GlobalHotkeys input plumbing
  * CoordinateReader: F1 coordinate-panel OCR over the 800x600 reference frame
  * CoordinateSmoother: 5-sample median smoothing with heading cache and
    coordinate-loss tracking
  * Perception: F1 refresh + capture + OCR + smoothing as one per-tick call
  * CogPipeline: CogTracker/CogAvoider construction, per-frame update, and
    heading-bias application with the follower's own steering semantics
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, replace
from math import atan2, cos, degrees, radians, sin

import cv2 as cv
import networkx as nx
import numpy as np
import pyautogui as pg
import win32api
import win32con

from apply_filter import FilterApplier
from cog_avoidance import AvoidanceState, CogAvoider
from cog_tracker import CogTracker, CogTrackerError
from coordinate_detector import DetectionResult
from graph_io import find_building
from navigation import ControlCommand, PathFollower, Point


COORDINATE_FRAME_SIZE = (800, 600)


def resolve_target_node(graph: nx.Graph, target: str):
    """Resolve a --target string to a node: label first, then building name."""
    matches = [
        node
        for node, data in graph.nodes(data=True)
        if data.get("label") == target
    ]
    if len(matches) == 1:
        return matches[0]
    door = find_building(graph, target)
    if door is not None:
        return door
    options = sorted(
        str(data.get("label") or data.get("building"))
        for _, data in graph.nodes(data=True)
        if data.get("label") or data.get("building")
    )
    raise ValueError(
        f'Unknown target "{target}". Labels and buildings: {", ".join(options)}'
    )


class GlobalHotkeys:
    """Edge-trigger editor shortcuts that work while Toontown has focus."""

    KEYS = {
        ord("E"): ord("e"),
        ord("N"): ord("n"),
        ord("S"): ord("s"),
        ord("L"): ord("l"),
        ord("T"): ord("t"),
        ord("A"): ord("a"),
        ord("B"): ord("b"),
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


def apply_heading_bias(
    follower: PathFollower,
    command: ControlCommand,
    avoidance: AvoidanceState,
) -> ControlCommand:
    """Fold the avoidance bias into a follower command.

    Adds the bias to the heading error and re-derives forward/left/right with
    the follower's own deadband and stop-to-turn thresholds, so avoidance
    inherits PathFollower's semantics instead of duplicating them.
    """
    if command.arrived or (
        avoidance.heading_bias == 0.0 and avoidance.forward_allowed
    ):
        return command
    error = command.heading_error + avoidance.heading_bias
    return replace(
        command,
        forward=avoidance.forward_allowed
        and abs(error) <= follower.stop_to_turn_angle,
        left=error > follower.steering_deadband,
        right=error < -follower.steering_deadband,
        heading_error=error,
    )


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


class EmergencyStop:
    """Escape handling that lets label editing consume the keypress.

    Escape normally stops the program. While a label buffer is active it
    cancels the label instead, and the stop stays disarmed until the key is
    released so a single physical press cannot do both.
    """

    STOP = "stop"
    CANCEL_LABEL = "cancel-label"
    RUN = "run"

    def __init__(self, is_pressed=escape_pressed) -> None:
        self.is_pressed = is_pressed
        self.armed = True

    def consume_press(self) -> None:
        """Disarm after the label editor consumed the current Escape press."""
        self.armed = False

    def poll(self, editing_label: bool) -> str:
        if not self.is_pressed():
            self.armed = True
            return self.RUN
        if not self.armed:
            return self.RUN
        if editing_label:
            self.armed = False
            return self.CANCEL_LABEL
        return self.STOP


class CoordinateReader:
    """OCR of the F1 coordinate panel against the 800x600 reference frame."""

    def __init__(self) -> None:
        self.filter = FilterApplier("coord-detector").filters[0]
        crops = self.filter.config["crops"]
        self.roi = (
            min(crop["top_left"][0] for crop in crops),
            min(crop["top_left"][1] for crop in crops),
            max(crop["bottom_right"][0] for crop in crops),
            max(crop["bottom_right"][1] for crop in crops),
        )

    def read(self, frame: np.ndarray) -> tuple[np.ndarray, DetectionResult]:
        coordinate_frame = frame
        expected_width, expected_height = COORDINATE_FRAME_SIZE
        if frame.shape[:2] != (expected_height, expected_width):
            coordinate_frame = cv.resize(
                frame,
                COORDINATE_FRAME_SIZE,
                interpolation=cv.INTER_AREA,
            )
        result = self.filter.detector.detect(coordinate_frame, self.roi)
        return coordinate_frame, result


@dataclass(frozen=True)
class CoordinateFix:
    """One CoordinateSmoother tick: acquisition status plus any smoothed pose."""

    raw: dict[str, float]
    coordinate: dict[str, float]
    used_cached_heading: bool
    status: str
    lost: bool
    ready: bool
    position: Point | None
    heading: float | None
    smoothed: dict[str, float] | None


class CoordinateSmoother:
    """5-sample median smoothing with heading cache and loss tracking.

    Mirrors the acquisition semantics navigate_street has always had: a
    sample is kept only when x, y, and h are all present (h may come from the
    heading cache); a gap longer than LOST_AFTER seconds clears the sample
    window and reports the coordinates as lost so the caller can release the
    movement keys.
    """

    LOST_AFTER = 0.25

    def __init__(self, sample_count: int = 5) -> None:
        self.samples: deque[dict[str, float]] = deque(maxlen=sample_count)
        self.heading_cache = HeadingCache()
        self.lost_since: float | None = None

    def reset(self) -> None:
        """Forget samples, cached heading, and loss state (zone transition)."""
        self.samples.clear()
        self.heading_cache = HeadingCache()
        self.lost_since = None

    def update(self, raw_coordinate: dict[str, float], now: float) -> CoordinateFix:
        coordinate, used_cached_heading = self.heading_cache.resolve(
            raw_coordinate
        )
        lost = False
        if all(key in coordinate for key in ("x", "y", "h")):
            self.samples.append(coordinate)
            self.lost_since = None
            status = (
                "HEADING CACHED"
                if used_cached_heading
                else "ACQUIRING COORDINATES"
            )
        else:
            if self.lost_since is None:
                self.lost_since = now
            if now - self.lost_since >= self.LOST_AFTER:
                self.samples.clear()
                status = "COORDINATES LOST"
                lost = True
            else:
                status = "COORDINATES DEGRADED"

        position = heading = smoothed = None
        ready = len(self.samples) == self.samples.maxlen
        if ready:
            position = (
                float(np.median([sample["x"] for sample in self.samples])),
                float(np.median([sample["y"] for sample in self.samples])),
            )
            heading = circular_mean([sample["h"] for sample in self.samples])
            smoothed = {"x": position[0], "y": position[1], "h": heading}
            if all("z" in sample for sample in self.samples):
                smoothed["z"] = float(
                    np.median([sample["z"] for sample in self.samples])
                )
        return CoordinateFix(
            raw=raw_coordinate,
            coordinate=coordinate,
            used_cached_heading=used_cached_heading,
            status=status,
            lost=lost,
            ready=ready,
            position=position,
            heading=heading,
            smoothed=smoothed,
        )


@dataclass
class PerceptionState:
    """One captured frame with its OCR result and smoothed coordinate fix."""

    frame: np.ndarray
    coordinate_frame: np.ndarray
    coordinate_result: DetectionResult
    fix: CoordinateFix


class Perception:
    """F1 refresh + screen capture + coordinate OCR + smoothing, per tick."""

    def __init__(
        self,
        capture,
        *,
        f1_refresh: bool = True,
        f1_settle: float = 0.01,
    ) -> None:
        self.capture = capture
        self.f1_refresh = f1_refresh
        self.f1_settle = f1_settle
        self.reader = CoordinateReader()
        self.smoother = CoordinateSmoother()

    def reset(self) -> None:
        """Drop smoothing state after a zone transition."""
        self.smoother.reset()

    def read(self) -> PerceptionState:
        if self.f1_refresh:
            pg.press("f1")
            if self.f1_settle > 0:
                time.sleep(self.f1_settle)
        frame = self.capture.get_screenshot()
        coordinate_frame, result = self.reader.read(frame)
        fix = self.smoother.update(result.coordinates, time.monotonic())
        return PerceptionState(frame, coordinate_frame, result, fix)


class CogPipeline:
    """CogTracker + CogAvoider bundle with the street-runner's semantics.

    ``enabled`` gates detector construction entirely; ``steer`` keeps
    detection and visualization but removes the steering effect (the old
    --no-cog-avoidance behavior). Construction failures degrade to OFF with
    a warning, exactly as navigate_street always did.
    """

    def __init__(self, *, enabled: bool, every: int, steer: bool) -> None:
        self.steer = steer
        self.tracker = None
        self.avoider = None
        if enabled:
            try:
                self.tracker = CogTracker(every=every)
            except CogTrackerError as error:
                print(
                    "WARNING: cog detection unavailable, continuing without "
                    f"it: {error}"
                )
            else:
                self.avoider = CogAvoider()

    @property
    def active(self) -> bool:
        return self.tracker is not None

    @property
    def mode(self) -> str:
        if self.tracker is None:
            return "OFF"
        return "AVOID" if self.steer else "DETECT ONLY"

    @property
    def inference_ms(self) -> float | None:
        return self.tracker.inference_ms if self.tracker is not None else None

    def reset(self) -> None:
        if self.avoider is not None:
            self.avoider.reset()

    def update(self, frame: np.ndarray) -> AvoidanceState | None:
        if self.tracker is None or self.avoider is None:
            return None
        detections = self.tracker.detect(frame)
        return self.avoider.update(
            [(detection.box, detection.confidence) for detection in detections],
            (frame.shape[1], frame.shape[0]),
        )

    def bias(
        self,
        follower: PathFollower,
        command: ControlCommand,
        avoidance: AvoidanceState | None,
    ) -> ControlCommand:
        if not self.steer or avoidance is None:
            return command
        return apply_heading_bias(follower, command, avoidance)
