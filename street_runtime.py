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

import json
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from math import atan2, cos, degrees, hypot, radians, sin
from pathlib import Path

import cv2 as cv
import networkx as nx
import numpy as np
import pyautogui as pg
import win32api
import win32con

from apply_filter import FilterApplier
from cog_avoidance import AvoidanceState, CogAvoider
from cog_identity_log import CogIdentityLog
from cog_tracker import CogTracker, CogTrackerError
from coordinate_detector import DetectionResult
from dead_reckoning import DeadReckoner
from door_avoidance import DoorGuardState, apply_door_guard
from gap_planner import SteeringContext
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


def forced_turn_direction(error: float, away_direction: float) -> float:
    """A definite rotation side for a forward-vetoed, key-free tick (FM-19).

    Prefer the sign of the chosen bearing: the veto wedge is painted
    relative to the FACING, so rotating the few degrees toward the free gap
    is exactly what moves it off dead-ahead. Then the committed away side,
    and finally LEFT — an arbitrary but definite choice, because a bearing
    of exactly 0.0 with no commitment still may not emit zero keys.
    """
    if error > 0.0:
        return 1.0
    if error < 0.0:
        return -1.0
    if away_direction != 0.0:
        return 1.0 if away_direction > 0.0 else -1.0
    return 1.0


def apply_heading_bias(
    follower: PathFollower,
    command: ControlCommand,
    avoidance: AvoidanceState,
) -> ControlCommand:
    """Fold the avoidance bias into a follower command.

    The gap planner defines ``heading_bias`` as ``chosen_target_bearing -
    route_heading_error``, so adding it to the follower's error reproduces
    the planner's chosen bearing exactly; keys are then re-derived with the
    follower's own deadband and stop-to-turn thresholds. The old FM-4
    priority-steering overrides are structural now — a blocked wedge is
    never a candidate bearing and sweep-through gaps are penalized — so no
    toward-turn suppression is needed here. Two guarantees remain at the
    key level: ``forward_allowed`` vetoes the forward key (dead-ahead veto
    wedge, or no gap at all), and ``hold_turn`` (no admissible gap) holds
    the commanded rotation key outright.

    **A forward-vetoed tick never releases every key** (FM-19). ``hold_turn``
    guaranteed that only for "no admissible gap"; the commoner case is a
    narrow veto wedge — a DOOR, whose wedge stays narrow and close-range —
    with a free gap beside it at 3-6°, inside the ``steering_deadband``. The
    deadband then emits no turn while ``forward_allowed`` is False, nothing
    moves, and the next tick is identical: the toon stands still until the
    stall watchdog resets the run. So a vetoed forward with no surviving turn
    key falls back to :func:`forced_turn_direction` and rotates in place until
    the veto clears.
    """
    if command.arrived or (
        avoidance.heading_bias == 0.0
        and avoidance.forward_allowed
        and not avoidance.hold_turn
    ):
        return command
    error = command.heading_error + avoidance.heading_bias
    forward = avoidance.forward_allowed and abs(error) <= follower.stop_to_turn_angle
    left = error > follower.steering_deadband
    right = error < -follower.steering_deadband
    if avoidance.hold_turn:
        # No admissible gap: pure rotation toward the planner's chosen side.
        left = avoidance.away_direction > 0.0
        right = avoidance.away_direction < 0.0
        forward = False
    elif not avoidance.forward_allowed and not (left or right):
        # Forward vetoed and the chosen bearing sits inside the deadband:
        # turn in place rather than freeze.
        direction = forced_turn_direction(error, avoidance.away_direction)
        left = direction > 0.0
        right = direction < 0.0
    return replace(
        command,
        forward=forward,
        left=left,
        right=right,
        heading_error=error,
    )


def build_steering_context(
    follower: PathFollower,
    command: ControlCommand,
    position: Point,
    heading: float,
    doors: DoorGuardState | None,
) -> SteeringContext:
    """World-space context for the gap planner, one per driving tick.

    The walkable set is the active corridor plus the next one and the node
    areas around them, so an avoidance arc may use the junction square it
    is entering but never leave the street. ``route_heading_error`` MUST be
    the same (unbiased) command the merge later adds the bias to — the
    bias-is-target-minus-route identity depends on it. Door positions come
    from the DoorGuard's already-assessed threats (non-target doors within
    its radius).
    """
    segment = min(command.segment_index, len(follower.corridors) - 1)
    walkable = tuple(follower.corridors[segment : segment + 2]) + tuple(
        area
        for area in follower.node_areas[segment : segment + 3]
        if area.half_size > 0.0
    )
    return SteeringContext(
        position=position,
        heading=heading,
        route_heading_error=command.heading_error,
        walkable=walkable,
        door_positions=(
            ()
            if doors is None
            else tuple(threat.position for threat in doors.threats)
        ),
    )


@dataclass(frozen=True)
class GuardedSteering:
    """One tick of merged steering: cog bias plus the door keep-out.

    ``shaped`` is retained for recording-schema compatibility and is always
    False: door wedges inside the gap planner replaced escape-side shaping,
    so gap choices are door-aware before any veto. ``masked`` is True when
    the door guard changed the final keys; it alone means the guard
    intervened (surfaced as "DOOR GUARD" in status strings and recorded in
    telemetry).
    """

    command: ControlCommand
    shaped: bool
    masked: bool

    @property
    def intervened(self) -> bool:
        return self.shaped or self.masked


def bias_and_guard(
    cog: "CogPipeline",
    follower: PathFollower,
    command: ControlCommand,
    avoidance: AvoidanceState | None,
    doors: DoorGuardState | None,
) -> GuardedSteering:
    """Merge cog avoidance and the door guard into a follower command.

    The gap planner already saw nearby doors as blocked wedges (via the
    SteeringContext built from ``doors``), so its choice avoids shopfronts;
    the track-referenced door keep-out then masks the RESULT
    (:func:`apply_door_guard`) — doors are irreversible, so their key-level
    veto is applied last and always wins, including when the OCR facing is
    frozen and the wedge bearings are wrong.
    """
    command = cog.bias(follower, command, avoidance)
    guarded = apply_door_guard(command, doors)
    return GuardedSteering(
        command=guarded,
        shaped=False,
        masked=guarded is not command,
    )


def circular_mean(values: list[float]) -> float:
    x = sum(cos(radians(value)) for value in values)
    y = sum(sin(radians(value)) for value in values)
    return degrees(atan2(y, x)) % 360.0


def signed_heading_delta(to_heading: float, from_heading: float) -> float:
    """Shortest signed turn from one heading to another, in (-180, 180]."""
    return (to_heading - from_heading + 180.0) % 360.0 - 180.0


class KeyController:
    # Toontown's JUMP. Held separately from ``state`` on purpose: that dict is
    # the STEERING intent and is what ``motion`` hands to dead reckoning, which
    # integrates a pose out of "up/left/right" -- a jump moves the toon up, not
    # along, so it must not appear there.
    JUMP_KEY = "ctrl"

    def __init__(self, *, enabled: bool) -> None:
        self.enabled = enabled
        self.state = {"up": False, "left": False, "right": False}
        self.jump = False

    def _set(self, key: str, pressed: bool) -> None:
        if self.state[key] == pressed:
            # F1 refresh can clear Toontown's internal held-key state.
            if pressed and self.enabled:
                pg.keyDown(key)
            return
        self.state[key] = pressed
        if self.enabled:
            (pg.keyDown if pressed else pg.keyUp)(key)

    @property
    def motion(self) -> dict[str, bool]:
        """What the GAME is being told to hold, for dead reckoning.

        Not ``state``: that is the intent, and in a dry run the intent is
        never sent. Reckoning a toon forward on keys nobody pressed is the one
        way this bridge can invent motion out of nothing, so output being off
        reads as no keys at all.
        """
        if not self.enabled:
            return {key: False for key in self.state}
        return dict(self.state)

    def apply(self, command: ControlCommand) -> None:
        self._set("up", command.forward)
        self._set("left", command.left)
        self._set("right", command.right)

    def set_jump(self, pressed: bool) -> None:
        """Hold or release the jump key (unstick recovery's one non-steering key).

        ``apply`` deliberately does not touch it -- a ControlCommand says where
        to steer and nothing about jumping -- so a caller that wants both sends
        both, and one that never jumps is byte-for-byte unaffected.

        A repeat press re-sends ``keyDown`` for the same reason the movement
        keys do (an F1 refresh can clear the game's held-key state), and here it
        buys something extra: if the client only hops on the key's rising edge,
        the re-press is what keeps the toon hopping instead of standing on one
        crouch. The caller pulses it anyway (:mod:`unstick_recovery`), so the
        toon hops either way.
        """
        if self.jump == pressed:
            if pressed and self.enabled:
                pg.keyDown(self.JUMP_KEY)
            return
        self.jump = pressed
        if self.enabled:
            (pg.keyDown if pressed else pg.keyUp)(self.JUMP_KEY)

    def stop(self) -> None:
        for key in self.state:
            self._set(key, False)
        self.set_jump(False)

    def set_enabled(self, enabled: bool) -> None:
        """Toggle synthetic key output (IDLE / controls-off gating).

        Disabling first releases any held key while output is still live, so
        the game is never left with a key stuck down; re-enabling simply
        resumes sending. Idempotent.
        """
        if enabled == self.enabled:
            return
        if not enabled:
            self.stop()
        self.enabled = enabled



def tap_key(
    key: str, times: int = 1, *, interval: float = 0.06, dry_run: bool = False
) -> int:
    """Press and release ``key`` ``times``; returns how many were sent.

    Separate from :class:`KeyController` on purpose.  That class owns the three
    HELD movement keys and gates them on ``enabled``, which is the "may the bot
    drive the toon" switch — and the one tap the bot needs is the indoor camera
    change (:mod:`indoor_visit`), pressed while parked with the controls
    deliberately off so the toon cannot wander while the user works the NPC
    panel.  Routing it through the movement gate would mean it never fired.

    ``dry_run`` is the only thing that suppresses it, exactly as it suppresses
    every other synthetic key.
    """
    if dry_run or times <= 0:
        return 0
    for index in range(times):
        if index:
            time.sleep(interval)
        pg.press(key)
    return times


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


def keep_window_on_top(window_title: str) -> bool:
    """Pin a HighGUI window above the game without stealing focus.

    The game holds focus during runs, which buries the dashboard the moment
    the user clicks into Toontown. Marking it TOPMOST (with SWP_NOACTIVATE so
    keyboard focus stays on the game) keeps the bot's brain visible.
    """
    import win32gui

    handle = win32gui.FindWindow(None, window_title)
    if not handle:
        return False
    win32gui.SetWindowPos(
        handle,
        win32con.HWND_TOPMOST,
        0,
        0,
        0,
        0,
        win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE,
    )
    return True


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
    """One CoordinateSmoother tick: acquisition status plus any smoothed pose.

    ``dead_reckoned`` marks a fix whose pose came from :mod:`dead_reckoning`
    rather than from the screen: ``ready`` is True and ``lost`` is False so
    every steering consumer keeps driving, which is the entire point of the
    bridge. The two extra fields exist so the handful of consumers that must
    NOT be fooled can ask -- see :attr:`real_ready`.

    ``teleported`` says the screen DID offer a complete pose this tick and it
    was refused as physically impossible -- by the smoother's own
    ``_plausible`` or, once the smoother has lost its reference, by the
    reckoner's :meth:`~dead_reckoning.DeadReckoner._is_teleport`. It is
    reporting only; what stands in for the refused pose is the bridge.
    """

    raw: dict[str, float]
    coordinate: dict[str, float]
    used_cached_heading: bool
    status: str
    lost: bool
    ready: bool
    position: Point | None
    heading: float | None
    smoothed: dict[str, float] | None
    dead_reckoned: bool = False
    blind_seconds: float = 0.0
    teleported: bool = False

    @property
    def real_ready(self) -> bool:
        """Did the SCREEN report a pose this tick?

        The battle detector is the consumer that matters: "coordinates are
        gone and the screen is not black" is how a fight is spotted, and a
        dead-reckoned fix would hide that signal for the whole bridge -- three
        seconds of walking into a battle screen before the runner notices.
        """
        return self.ready and not self.dead_reckoned


class CoordinateSmoother:
    """5-sample median smoothing with heading cache and loss tracking.

    Mirrors the acquisition semantics navigate_street has always had: a
    sample is kept only when x, y, and h are all present (h may come from the
    heading cache); a gap longer than LOST_AFTER seconds clears the sample
    window and reports the coordinates as lost so the caller can release the
    movement keys.

    A sample that implies an impossible speed relative to the last accepted
    sample is rejected as an OCR misread (recording 20260722-042637: a
    squished info bubble produced a consistent ~440-unit position jump for
    several ticks, which a median cannot absorb). Rejected samples flow
    through the normal degraded/lost machinery, and the reference clears
    whenever the sample window does, so a genuine relocation re-locks after
    LOST_AFTER instead of deadlocking.
    """

    LOST_AFTER = 0.25
    # Well above any legitimate toon speed (sprinting included); only
    # catches teleport-scale misreads.
    MAX_SPEED_UNITS_S = 100.0
    # Biggest correction the heading lead may apply, in degrees. A turn-rate
    # blow-up must never be able to spin the reported heading.
    MAX_HEADING_LEAD_DEG = 25.0

    def __init__(self, sample_count: int = 5) -> None:
        self.samples: deque[dict[str, float]] = deque(maxlen=sample_count)
        self.heading_cache = HeadingCache()
        self.lost_since: float | None = None
        self._last_accepted: tuple[float, float, float] | None = None
        # Recent (time, circular-mean heading) pairs, for the lead below.
        self._heading_history: deque[tuple[float, float]] = deque(maxlen=4)

    def reset(self) -> None:
        """Forget samples, cached heading, and loss state (zone transition)."""
        self.samples.clear()
        self.heading_cache = HeadingCache()
        self.lost_since = None
        self._last_accepted = None
        self._heading_history.clear()

    def _led_heading(self, heading: float, now: float) -> float:
        """Undo the averaging lag in ``heading`` by leading it with turn rate.

        ``circular_mean`` over the sample window is a CENTRED estimator: it
        describes the middle of the window, so the heading it reports is
        ``(sample_count - 1) / 2`` frames old -- measured at 65-104 ms across
        all ten street recordings (2026-07-26).  That is dead time in a loop
        whose whole job is to steer on heading error, and dead time in a
        proportional controller is exactly what makes it oversteer and wobble.

        The turn rate is taken from the SMOOTHED output series, not from raw
        samples, and reduced with a median.  That distinction is the whole
        trick: fitting a line to raw samples (the obvious "zero-lag filter")
        measured 5-9x MORE misreads leaking through than the plain median,
        because least squares is outlier-dominated.  Leading the median with a
        median-of-rates leaves both the leak count and the p99.9 step
        indistinguishable from no lead at all, while removing most of the lag.

        Position is deliberately NOT led: its lag is the same ~68 ms but at
        walking speed that is under 1.5 units, far inside corridor widths and
        arrival radii, and the position path is what FM-7's outlier rejection
        protects.
        """
        history = self._heading_history
        history.append((now, heading))
        if len(history) < 3:
            return heading
        pairs = list(zip(history, list(history)[1:]))
        rates = [
            signed_heading_delta(later[1], earlier[1]) / (later[0] - earlier[0])
            for earlier, later in pairs
            if later[0] > earlier[0]
        ]
        steps = [later[0] - earlier[0] for earlier, later in pairs
                 if later[0] > earlier[0]]
        if not rates:
            return heading
        lead_frames = (self.samples.maxlen - 1) / 2.0
        delta = float(np.median(rates)) * lead_frames * float(np.median(steps))
        delta = max(-self.MAX_HEADING_LEAD_DEG,
                    min(self.MAX_HEADING_LEAD_DEG, delta))
        return (heading + delta) % 360.0

    def _plausible(self, coordinate: dict[str, float], now: float) -> bool:
        if self._last_accepted is None:
            return True
        last_time, last_x, last_y = self._last_accepted
        elapsed = now - last_time
        if elapsed <= 0:
            # Time has not advanced; speed is unjudgeable.
            return True
        distance = hypot(coordinate["x"] - last_x, coordinate["y"] - last_y)
        return distance / elapsed <= self.MAX_SPEED_UNITS_S

    def update(self, raw_coordinate: dict[str, float], now: float) -> CoordinateFix:
        coordinate, used_cached_heading = self.heading_cache.resolve(
            raw_coordinate
        )
        lost = False
        complete = all(key in coordinate for key in ("x", "y", "h"))
        teleported = complete and not self._plausible(coordinate, now)
        if complete and not teleported:
            self.samples.append(coordinate)
            self.lost_since = None
            self._last_accepted = (now, coordinate["x"], coordinate["y"])
            status = (
                "HEADING CACHED"
                if used_cached_heading
                else "ACQUIRING COORDINATES"
            )
        else:
            if complete:
                status_if_degraded = "COORDINATE OUTLIER"
            else:
                status_if_degraded = "COORDINATES DEGRADED"
            if self.lost_since is None:
                self.lost_since = now
            if now - self.lost_since >= self.LOST_AFTER:
                self.samples.clear()
                self._last_accepted = None
                status = "COORDINATES LOST"
                lost = True
            else:
                status = status_if_degraded

        position = heading = smoothed = None
        ready = len(self.samples) == self.samples.maxlen
        if ready:
            position = (
                float(np.median([sample["x"] for sample in self.samples])),
                float(np.median([sample["y"] for sample in self.samples])),
            )
            heading = self._led_heading(
                circular_mean([sample["h"] for sample in self.samples]), now
            )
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
            teleported=teleported,
        )


@dataclass
class PerceptionState:
    """One captured frame with its OCR result and smoothed coordinate fix."""

    frame: np.ndarray
    coordinate_frame: np.ndarray
    coordinate_result: DetectionResult
    fix: CoordinateFix


def parse_f1_settle(value: str):
    """argparse type for ``--f1-settle``: a float, or the string ``auto``."""
    text = str(value).strip().lower()
    if text == "auto":
        return "auto"
    return float(text)


class Perception:
    """F1 refresh + screen capture + coordinate OCR + smoothing, per tick."""

    def __init__(
        self,
        capture,
        *,
        f1_refresh: bool = True,
        f1_settle: "float | str" = 0.01,
        dead_reckoning: "DeadReckoner | None" = None,
        key_state=None,
        foreground_only: bool = True,
    ) -> None:
        self.capture = capture
        self.f1_refresh = f1_refresh
        # Hold the per-tick F1 press back while the game is not the foreground
        # window (see read()). Off restores the unconditional spam.
        self.foreground_only = foreground_only
        # The dead-reckoning bridge and the callable that tells it which keys
        # are down (``KeyController.motion``). Passing the reckoner without a
        # key source is meaningful rather than broken: it then holds the last
        # pose still, which is what a bot that has released its keys is doing.
        self.dead_reckoning = dead_reckoning
        self.key_state = key_state
        # "auto" replaces the fixed post-press sleep with a timestamp
        # handshake: wait (bounded) until the capture stream holds a frame
        # presented AFTER the F1 press, so the panel OCR'd this tick cannot be
        # the previous press's pixels (PERF_HANDOFF.md section 2). A fixed
        # settle can only trade staleness against tick budget; the handshake
        # pays exactly the capture latency, whatever it currently is.
        self.f1_sync = f1_settle == "auto" and hasattr(
            capture, "wait_for_frame_after"
        )
        self.f1_settle = 0.0 if f1_settle == "auto" else float(f1_settle)
        self.reader = CoordinateReader()
        self.smoother = CoordinateSmoother()

    def reset(self) -> None:
        """Drop smoothing state after a zone transition.

        The reckoner goes with it: the coordinate frame just changed, so its
        remembered pose is not stale, it is meaningless (the same reason
        ``DrivingState.clear_perception`` drops the pose).
        """
        self.smoother.reset()
        if self.dead_reckoning is not None:
            self.dead_reckoning.reset()

    def _bridge(
        self, fix: CoordinateFix, now: float, *, keys_landing: bool = True
    ) -> CoordinateFix:
        """Stand a dead-reckoned pose in for a fix the screen could not give.

        Everything downstream steers on ``ready``/``position``/``heading``, so
        the bridge is applied by *substitution* rather than by teaching each
        consumer about it -- one seam instead of a dozen. ``lost`` is cleared
        for the same reason: it is what releases the movement keys.

        ``keys_landing`` is False while the game is not the foreground window:
        the held keys are going into the user's browser, so believing them
        would walk the estimate away from a toon that is standing perfectly
        still. Same rule as ``KeyController.motion`` -- only keys the game can
        actually receive may move the estimate -- and the bridge still holds
        the last pose, which is the honest answer for an alt-tabbed run.

        A tick the smoother marked ``teleported`` is offered to the reckoner
        as NOT ready, whatever ``fix.ready`` says. The smoother keeps
        reporting ready through a rejection -- the sample window is still full,
        so the pose it publishes is the FROZEN median from before the misread
        -- and re-anchoring the bridge on that every tick both stands a stale
        pose in front of the follower and restarts the runway, so the blind
        window only begins once the smoother gives up 0.25 s later. The
        estimate is the same anchor advanced by the keys, which is strictly
        better than the same anchor held still.
        """
        if self.dead_reckoning is None:
            return fix
        estimate = self.dead_reckoning.update(
            ready=fix.ready and not fix.teleported,
            position=fix.position,
            heading=fix.heading,
            now=now,
            keys=(
                {}
                if self.key_state is None or not keys_landing
                else self.key_state()
            ),
        )
        if estimate is None:
            return fix
        status = f"DEAD RECKONING {estimate.elapsed:.1f}s"
        if estimate.rejected or fix.teleported:
            status += " (teleport)"
        return replace(
            fix,
            status=status,
            lost=False,
            ready=True,
            position=estimate.position,
            heading=estimate.heading,
            smoothed={
                "x": estimate.position[0],
                "y": estimate.position[1],
                "h": estimate.heading,
            },
            dead_reckoned=True,
            blind_seconds=estimate.elapsed,
            teleported=fix.teleported or estimate.rejected,
        )

    def _game_has_focus(self) -> bool:
        """Is the captured window the foreground app?

        Unknown counts as yes: a capture backend with no ``is_foreground``
        (window_capture, the test stubs) must keep the old behaviour rather
        than silently stop refreshing the panel.
        """
        probe = getattr(self.capture, "is_foreground", None)
        if probe is None:
            return True
        try:
            return bool(probe())
        except Exception:                    # pragma: no cover - defensive
            return True

    def read(self) -> PerceptionState:
        # F1 goes to whatever window has focus, so it is only pressed while the
        # game is the foreground app -- alt-tabbing out otherwise sprays a key
        # per tick into the user's browser or editor. The panel then goes stale
        # rather than absent, which is honest: the toon is not moving either,
        # since the movement keys are landing in that other window too.
        # One probe, two consumers: the same fact decides whether F1 is worth
        # pressing and whether the dead-reckoning bridge may believe the keys.
        focused = not self.foreground_only or self._game_has_focus()
        refresh = self.f1_refresh and focused
        if refresh:
            pressed_at = time.perf_counter()
            pg.press("f1")
            if self.f1_sync:
                self.capture.wait_for_frame_after(pressed_at)
            elif self.f1_settle > 0:
                time.sleep(self.f1_settle)
        frame = self.capture.get_screenshot()
        coordinate_frame, result = self.reader.read(frame)
        now = time.monotonic()
        fix = self._bridge(
            self.smoother.update(result.coordinates, now),
            now,
            keys_landing=focused,
        )
        return PerceptionState(frame, coordinate_frame, result, fix)


class CogPipeline:
    """CogTracker + CogAvoider bundle with the street-runner's semantics.

    ``enabled`` gates detector construction entirely; ``steer`` keeps
    detection and visualization but removes the steering effect (the old
    --no-cog-avoidance behavior). ``ghost_memory`` opts into decaying
    ghost-threats and the blind-spot escalation (off by default; see
    ``cog_avoidance.CogAvoider`` and the --ghost-danger flag). Construction
    failures degrade to OFF with a warning, exactly as navigate_street
    always did.

    ``classify`` runs the nametag classifier over the detections so the
    dashboard can name them (and homing can match a named spec). It is
    budgeted per tick by :class:`cog_identity_log.CogIdentityLog`, not run
    per detection per frame -- see that module for why. ``--no-cog-classify``
    turns it off, which drops both the names and their cost.
    """

    def __init__(
        self,
        *,
        enabled: bool,
        every: int,
        steer: bool,
        ghost_memory: bool = False,
        classify: bool = True,
    ) -> None:
        self.steer = steer
        self.tracker = None
        self.avoider = None
        self.classify = classify
        self._classifier = None
        # The log tracks sightings whether or not anything classifies them, so
        # a --no-cog-classify run still shows "3 cogs, unidentified" instead of
        # an empty panel.
        self.identity_log = CogIdentityLog()
        if enabled:
            try:
                self.tracker = CogTracker(every=every)
            except CogTrackerError as error:
                print(
                    "WARNING: cog detection unavailable, continuing without "
                    f"it: {error}"
                )
            else:
                self.avoider = CogAvoider(ghost_memory=ghost_memory)
                if classify:
                    # Eagerly: building it renders every nametag template
                    # (~210 ms). That is nothing at startup and a visible tick
                    # spike if it lands mid-run.
                    self._ensure_classifier()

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
        self.identity_log.reset()

    @property
    def recent_cogs(self):
        """The last few classified cogs, newest first (dashboard COG LOG)."""
        return self.identity_log.recent()

    def _ensure_classifier(self):
        """Build the nametag classifier once, with level reading enabled.

        Levels cost nothing extra in practice -- the level pass only runs on
        tags at least ``min_level_height`` px tall -- and the dashboard renders
        them flagged as unreliable, so there is no reason to have two
        differently-configured classifiers the way the homing path used to.
        """
        if self._classifier is None:
            from nametag_classifier import TTCNametagClassifier

            self._classifier = TTCNametagClassifier(read_levels=True)
        return self._classifier

    def set_home_target(
        self, name: str | None = "any", *, min_level=None, names=None
    ) -> None:
        """Arm cog homing (pass-through to CogAvoider).

        A named / allow-listed / min-level spec needs identities, so it forces
        the classifier on even under ``--no-cog-classify``: homing cannot match
        a name it never read.
        """
        if self.avoider is None:
            return
        self.avoider.set_home_target(name, min_level=min_level, names=names)
        need_class = (
            bool(names)
            or (name is not None and str(name).lower() != "any")
            or min_level is not None
        )
        if need_class:
            self._ensure_classifier()

    def clear_home_target(self) -> None:
        """Disarm cog homing (pass-through to CogAvoider)."""
        if self.avoider is not None:
            self.avoider.clear_home_target()

    def update(
        self,
        frame: np.ndarray,
        context: SteeringContext | None = None,
    ) -> AvoidanceState | None:
        if self.tracker is None or self.avoider is None:
            return None
        detections = self.tracker.detect(frame)
        # The log associates detections across frames and spends a bounded
        # classification budget on the ones whose verdict could change, then
        # hands back the REMEMBERED identity per detection -- so a cog keeps
        # its name on the ticks nothing was re-read. Passing classify=None
        # still tracks sightings, it just never names them.
        identities = self.identity_log.update(
            frame,
            [detection.box for detection in detections],
            classify=(
                self._classifier.classify if self._classifier is not None else None
            ),
            frame_size=(frame.shape[1], frame.shape[0]),
        )
        return self.avoider.update(
            [(detection.box, detection.confidence) for detection in detections],
            (frame.shape[1], frame.shape[0]),
            context=context,
            identities=identities,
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


# --------------------------------------------------------------------------
# Run recording (--record): frames + per-tick telemetry for offline replay.
# Consumed by replay_recording.py; see RECORDING.md.
# --------------------------------------------------------------------------


def _json_default(value):
    """Serialize numpy scalars (float32 boxes, bool_ flags) transparently."""
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (ValueError, TypeError):
            pass
    return str(value)


def command_record(command: ControlCommand | None) -> dict | None:
    """JSON-friendly view of a follower command (None-safe)."""
    if command is None:
        return None
    return {
        "forward": bool(command.forward),
        "left": bool(command.left),
        "right": bool(command.right),
        "arrived": bool(command.arrived),
        "heading_error": float(command.heading_error),
        "distance_to_target": float(command.distance_to_target),
        "segment_index": int(command.segment_index),
    }


def fix_record(fix: CoordinateFix | None) -> dict | None:
    """JSON-friendly view of a CoordinateFix (None-safe)."""
    if fix is None:
        return None
    return {
        "raw": dict(fix.raw),
        "smoothed": dict(fix.smoothed) if fix.smoothed is not None else None,
        "ready": bool(fix.ready),
        "lost": bool(fix.lost),
        "used_cached_heading": bool(fix.used_cached_heading),
        "status": fix.status,
        # Additive (telemetry schema rule): old recordings replay with these
        # absent and read as "never bridged", which is what they were.
        "dead_reckoned": bool(fix.dead_reckoned),
        "blind_seconds": float(fix.blind_seconds),
        "teleported": bool(fix.teleported),
    }


def avoidance_records(
    state: AvoidanceState | None,
) -> tuple[list | None, list | None, dict | None]:
    """(detections, per-detection threats, summary) for one telemetry tick.

    Detections are ``[x0, y0, x1, y1, confidence]`` rows; all three values
    are None when the avoidance pipeline did not run this tick.
    """
    if state is None:
        return None, None, None
    detections = [
        [*(float(value) for value in item.box), float(item.confidence)]
        for item in state.threats
    ]
    threats = [
        {
            "box": [float(value) for value in item.box],
            "confidence": float(item.confidence),
            "height_fraction": float(item.height_fraction),
            "offset": float(item.offset),
            "proximity": float(item.proximity),
            "centrality": float(item.centrality),
            "threat": float(item.threat),
            "blocking": bool(item.blocking),
            "ghost": bool(getattr(item, "ghost", False)),
            # Classifier identity (additive; absent in pre-classification
            # recordings, and None whenever the classifier abstained).
            "name": getattr(item, "name", None),
            "level": (
                int(item.level) if getattr(item, "level", None) is not None else None
            ),
        }
        for item in state.threats
    ]
    summary = {
        "heading_bias": float(state.heading_bias),
        "raw_bias": float(state.raw_bias),
        "engaged": bool(state.engaged),
        "blocked": bool(state.blocked),
        "forward_allowed": bool(state.forward_allowed),
        "total_threat": float(state.total_threat),
        "away_direction": int(getattr(state, "away_direction", 0)),
        "hold_turn": bool(getattr(state, "hold_turn", False)),
        "escaping": bool(getattr(state, "escaping", False)),
        # Gap-planner telemetry (additive keys; absent in old recordings).
        "gaps": [
            [float(low), float(high)]
            for low, high in getattr(state, "gaps", ())
        ],
        "target_bearing": float(getattr(state, "target_bearing", 0.0)),
        "context_used": bool(getattr(state, "context_used", False)),
        # Homing (additive; absent in pre-homing recordings).
        "homing_locked": bool(getattr(state, "homing_locked", False)),
        "homing_target_bearing": (
            float(state.homing_target_bearing)
            if getattr(state, "homing_target_bearing", None) is not None
            else None
        ),
    }
    return detections, threats, summary


def door_guard_record(
    state: DoorGuardState | None,
    *,
    shaped: bool = False,
    masked: bool = False,
) -> dict | None:
    """JSON-friendly view of one door-guard tick (None-safe).

    ``shaped``/``masked`` come from the :class:`GuardedSteering` outcome —
    the state alone says what the guard WOULD do, the flags say whether it
    actually changed this tick's steering.
    """
    if state is None:
        return None
    return {
        "engaged": bool(state.engaged),
        "shaped": bool(shaped),
        "masked": bool(masked),
        "veto_left": bool(state.veto_left),
        "veto_right": bool(state.veto_right),
        "block_forward": bool(state.block_forward),
        "away_direction": float(state.away_direction),
        "door_on_left": bool(state.door_on_left),
        "door_on_right": bool(state.door_on_right),
        "reference_from_track": bool(state.reference_from_track),
        "threats": [
            {
                "node": threat.node,
                "building": threat.building,
                "distance": float(threat.distance),
                "bearing": float(threat.bearing),
            }
            for threat in state.threats
        ],
    }


def git_revision() -> str | None:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
                cwd=Path(__file__).resolve().parent,
                check=True,
            ).stdout.strip()
            or None
        )
    except Exception:  # noqa: BLE001 - recording must never fail on metadata
        return None


def default_recording_directory(base: str | Path = "recordings") -> Path:
    return Path(base) / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


class RunRecorder:
    """Record one live run: lossless frames plus per-tick JSONL telemetry.

    Telemetry (``telemetry.jsonl``) gets one JSON object on EVERY loop tick;
    frames are throttled to ``frame_fps`` and handed to a background writer
    thread through a bounded queue so the live loop never blocks on disk
    I/O. When the queue is full the frame is dropped and counted (reported
    in ``manifest.json``). Frames are the RAW captured frames — exactly what
    the cog detector consumes — saved as ``rec_<monotonic_ms>.png``.

    Every telemetry field is optional; missing pieces are recorded as null.
    The recorder must never raise out of ``record_tick``.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        entry_point: str,
        argv: list[str] | None = None,
        frame_fps: float = 15.0,
        graphs: list[str] | tuple[str, ...] = (),
        graph_snapshots: dict[str, dict] | None = None,
        mission: str | None = None,
        panel_roi: tuple[int, int, int, int] | None = None,
        coordinate_frame_size: tuple[int, int] = COORDINATE_FRAME_SIZE,
        queue_size: int = 32,
        frame_writer=None,
        clock=time.monotonic,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.entry_point = entry_point
        self.argv = list(sys.argv if argv is None else argv)
        self.frame_fps = max(float(frame_fps), 0.001)
        self.graphs = list(graphs)
        self.graph_snapshots = dict(graph_snapshots or {})
        self.mission = mission
        self.panel_roi = tuple(panel_roi) if panel_roi is not None else None
        self.coordinate_frame_size = tuple(coordinate_frame_size)
        self.clock = clock
        self.frame_size: tuple[int, int] | None = None
        self.ticks = 0
        self.frames_written = 0
        self.frames_dropped = 0
        self.telemetry_errors = 0
        self.started_wall = time.time()
        self._overhead_ms = 0.0
        self._last_frame_ms: float | None = None
        self._closed = False
        self._frame_writer = frame_writer or self._write_png
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, queue_size))
        self._telemetry = open(
            self.directory / "telemetry.jsonl", "w", encoding="utf-8"
        )
        self._thread = threading.Thread(
            target=self._drain, name="run-recorder-writer", daemon=True
        )
        self._thread.start()

    @staticmethod
    def _write_png(path: Path, frame) -> None:
        # Compression level 1: lossless, and fast enough that the writer
        # thread keeps up with the bounded queue at the default 15 fps.
        cv.imwrite(str(path), frame, [cv.IMWRITE_PNG_COMPRESSION, 1])

    def _drain(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            name, frame = item
            try:
                self._frame_writer(self.directory / name, frame)
            except Exception:  # noqa: BLE001 - a bad frame must not kill the writer
                self.frames_dropped += 1
                self.frames_written -= 1
            finally:
                self._queue.task_done()

    def record_tick(
        self,
        *,
        frame=None,
        status: str | None = None,
        mission_state: str | None = None,
        leg_index: int | None = None,
        leg: str | None = None,
        fix: CoordinateFix | None = None,
        position=None,
        heading: float | None = None,
        route_node_ids=None,
        graph_name: str | None = None,
        command: ControlCommand | None = None,
        command_unbiased: ControlCommand | None = None,
        avoidance: AvoidanceState | None = None,
        keys: dict[str, bool] | None = None,
        cog_inference_ms: float | None = None,
        loop_ms: float | None = None,
        battle: bool | None = None,
        door_guard: dict | None = None,
        current_area: dict | None = None,
    ) -> None:
        """Record one loop tick; every argument is optional and None-safe."""
        if self._closed:
            return
        started = time.perf_counter()
        now_ms = self.clock() * 1000.0

        frame_name = None
        frame_dropped = False
        if frame is not None and getattr(frame, "size", 0):
            if self.frame_size is None:
                self.frame_size = (int(frame.shape[1]), int(frame.shape[0]))
            due = (
                self._last_frame_ms is None
                or now_ms - self._last_frame_ms >= 1000.0 / self.frame_fps - 0.5
            )
            if due:
                name = f"rec_{round(now_ms)}.png"
                try:
                    # Copy: capture backends may reuse the frame buffer
                    # before the writer thread gets to it.
                    self._queue.put_nowait((name, frame.copy()))
                except queue.Full:
                    self.frames_dropped += 1
                    frame_dropped = True
                else:
                    frame_name = name
                    self.frames_written += 1
                    self._last_frame_ms = now_ms

        detections, threats, avoidance_summary = avoidance_records(avoidance)
        record = {
            "t_ms": now_ms,
            "wall_time": time.time(),
            "frame": frame_name,
            "frame_dropped": frame_dropped,
            "status": status,
            "mission_state": mission_state,
            "leg_index": leg_index,
            "leg": leg,
            "fix": fix_record(fix),
            "position": (
                [float(position[0]), float(position[1])]
                if position is not None
                else None
            ),
            "heading": float(heading) if heading is not None else None,
            "route_node_ids": (
                list(route_node_ids) if route_node_ids is not None else None
            ),
            "graph_name": graph_name,
            "command": command_record(command),
            "command_unbiased": command_record(command_unbiased),
            "detections": detections,
            "threats": threats,
            "avoidance": avoidance_summary,
            "keys": dict(keys) if keys is not None else None,
            "battle": bool(battle) if battle is not None else None,
            "door_guard": dict(door_guard) if door_guard is not None else None,
            "current_area": (
                dict(current_area) if current_area is not None else None
            ),
            "cog_inference_ms": (
                float(cog_inference_ms) if cog_inference_ms is not None else None
            ),
            "loop_ms": float(loop_ms) if loop_ms is not None else None,
        }
        try:
            self._telemetry.write(
                json.dumps(record, default=_json_default) + "\n"
            )
            if self.ticks % 50 == 0:
                self._telemetry.flush()
        except Exception:  # noqa: BLE001 - never crash the live loop
            self.telemetry_errors += 1
        self.ticks += 1
        self._overhead_ms += (time.perf_counter() - started) * 1000.0

    @property
    def mean_overhead_ms(self) -> float:
        return self._overhead_ms / self.ticks if self.ticks else 0.0

    def manifest(self) -> dict:
        return {
            "entry_point": self.entry_point,
            "argv": self.argv,
            "graphs": self.graphs,
            "graph_snapshots": self.graph_snapshots,
            "mission": self.mission,
            "frame_size": list(self.frame_size) if self.frame_size else None,
            "coordinate_frame_size": list(self.coordinate_frame_size),
            "panel_roi": list(self.panel_roi) if self.panel_roi else None,
            "record_fps": self.frame_fps,
            "started_wall": self.started_wall,
            "ended_wall": time.time(),
            "ticks": self.ticks,
            "frames_written": self.frames_written,
            "frames_dropped": self.frames_dropped,
            "telemetry_errors": self.telemetry_errors,
            "mean_overhead_ms": round(self.mean_overhead_ms, 3),
            "git_rev": git_revision(),
        }

    def close(self) -> None:
        """Flush queue and telemetry, write the manifest, report overhead."""
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout=60.0)
        try:
            self._telemetry.flush()
        finally:
            self._telemetry.close()
        manifest = self.manifest()
        (self.directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=_json_default),
            encoding="utf-8",
        )
        print(
            f"Recording saved to {self.directory}: {self.ticks} ticks, "
            f"{self.frames_written} frames written, "
            f"{self.frames_dropped} dropped; "
            f"recording overhead {self.mean_overhead_ms:.2f} ms/tick."
        )


def add_record_arguments(parser) -> None:
    """Attach the shared --record / --record-fps flags to a navigator CLI."""
    parser.add_argument(
        "--record",
        nargs="?",
        const="",
        default=None,
        metavar="DIR",
        help=(
            "record frames + telemetry for offline replay "
            "(default DIR: recordings/<UTC timestamp>/)"
        ),
    )
    parser.add_argument(
        "--record-fps",
        type=float,
        default=15.0,
        help=(
            "maximum saved-frame rate; telemetry records every tick "
            "regardless (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--annotate",
        action="store_true",
        help=(
            "after the run ends, export --view-style annotated copies of "
            "the recorded frames to <recording>/annotated/ (requires "
            "--record; raw frames stay untouched)"
        ),
    )


def export_annotated_after_run(args, recorder: "RunRecorder | None") -> None:
    """Run replay_recording --export-annotated on a finished recording.

    Call after ``recorder.close()``. Runs in a subprocess so the navigator
    process never imports the replay machinery.
    """
    if not getattr(args, "annotate", False):
        return
    if recorder is None:
        print("--annotate ignored: nothing was recorded (use --record).")
        return
    import subprocess

    print(f"Annotating {recorder.directory} ...")
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("replay_recording.py")),
            str(recorder.directory),
            "--export-annotated",
        ]
    )
    if result.returncode != 0:
        print(
            "Annotated export failed "
            f"(exit {result.returncode}); rerun manually with: "
            f"python replay_recording.py {recorder.directory} "
            "--export-annotated"
        )


def build_recorder(
    args,
    *,
    entry_point: str,
    graphs: list[str] | tuple[str, ...],
    graph_snapshots: dict[str, dict] | None = None,
    mission: str | None = None,
    panel_roi: tuple[int, int, int, int] | None = None,
) -> RunRecorder | None:
    """Construct a RunRecorder from parsed args, or None without --record."""
    if getattr(args, "record", None) is None:
        return None
    directory = (
        Path(args.record) if args.record else default_recording_directory()
    )
    recorder = RunRecorder(
        directory,
        entry_point=entry_point,
        frame_fps=args.record_fps,
        graphs=graphs,
        graph_snapshots=graph_snapshots,
        mission=mission,
        panel_roi=panel_roi,
    )
    print(
        f"Recording to {recorder.directory} "
        f"(frames at <= {recorder.frame_fps:g} fps, telemetry every tick)."
    )
    return recorder
