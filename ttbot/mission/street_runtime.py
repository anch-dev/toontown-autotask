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

from ttbot.paths import REPO_ROOT

import cv2 as cv
import networkx as nx
import numpy as np
import win32api
import win32con

from ttbot.capture.apply_filter import FilterApplier
from ttbot.input import backends as input_backends
from ttbot.navigation.cog_avoidance import AvoidanceState, CogAvoider
from ttbot.perception.cog_identity_log import CogIdentityLog
from ttbot.perception.cog_tracker import CogTracker, CogTrackerError
from ttbot.perception.coordinate_detector import (
    DEFAULT_COORD_PROFILE,
    DetectionResult,
    detector_for_profile,
    find_panel_candidates,
)
from ttbot.perception.panel_locator import PanelLocator
from ttbot.perception.dead_reckoning import DeadReckoner
from ttbot.navigation.door_avoidance import DoorGuardState, apply_door_guard
from ttbot.navigation.gap_planner import SteeringContext
from ttbot.navigation.graph_io import find_building
from ttbot.navigation.navigation import ControlCommand, PathFollower, Point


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

    The walkable set comes from the FOLLOWER (``walkable_areas``), which is
    what makes the two navigation modes interchangeable here: the graph
    follower answers with the active corridor plus the next one and the node
    squares around them, and the field follower answers with the zone's whole
    walkable region.  The gap planner never looks inside an area -- it only
    calls ``contains`` -- so widening what counts as walkable widens the
    histogram's idea of the street without touching the histogram. ``route_heading_error`` MUST be
    the same (unbiased) command the merge later adds the bias to — the
    bias-is-target-minus-route identity depends on it. Door positions come
    from the DoorGuard's already-assessed threats (non-target doors within
    its radius).
    """
    walkable = follower.walkable_areas(command)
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

    def __init__(self, *, enabled: bool, input=None) -> None:
        self.enabled = enabled
        self.state = {"up": False, "left": False, "right": False}
        self.jump = False
        self._input = input

    @property
    def input(self):
        """The process's input backend, resolved late.

        Late so that a KeyController built before ``main()`` installs one still
        picks it up, and so tests can hand in their own.
        """
        return self._input if self._input is not None else input_backends.current()

    def _set(self, key: str, pressed: bool) -> None:
        if self.state[key] == pressed:
            # F1 refresh can clear Toontown's internal held-key state. The
            # posted backend needs the re-press for a second reason: the game
            # releases every held button on WM_KILLFOCUS, so any focus change
            # during a drive would otherwise drop the steering keys silently.
            if pressed and self.enabled:
                self.input.key_down(key, repeat=True)
            return
        self.state[key] = pressed
        if self.enabled:
            if pressed:
                self.input.key_down(key)
            else:
                self.input.key_up(key)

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
                self.input.key_down(self.JUMP_KEY, repeat=True)
            return
        self.jump = pressed
        if self.enabled:
            if pressed:
                self.input.key_down(self.JUMP_KEY)
            else:
                self.input.key_up(self.JUMP_KEY)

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



def press_key(key: str, *, input=None) -> bool:
    """One synthetic key press; False if the backend refused it.

    A refusal is only possible on the pyautogui backend (its screen-corner
    fail-safe, which once ended a live run); the posted backend has no abort
    channel and always reports True.  Callers treat False as "the panel goes
    stale rather than absent", which is the same path the not-foreground case
    already takes.
    """
    backend = input if input is not None else input_backends.current()
    return backend.press(key)


def tap_key(
    key: str, times: int = 1, *, interval: float = 0.06, dry_run: bool = False,
    input=None,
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
    sent = 0
    for index in range(times):
        if index:
            time.sleep(interval)
        # Same fail-safe guard as the F1 refresh, and it matters more here:
        # the camera taps come in a cycle of 5 and then 3, so a run that
        # sends some of a cycle and dies leaves the camera at an angle the
        # exit's Tab x3 cannot correct. Reporting the count lets the caller
        # see a short cycle instead of assuming it landed.
        if press_key(key, input=input):
            sent += 1
    return sent


class HeldKey:
    """One key HELD while the :class:`KeyController`'s drive gate is off.

    The same seam :func:`tap_key` occupies, and for the same reason: the
    controller gates on "may the bot drive the toon", which is deliberately OFF
    on exactly the ticks this is wanted -- parked at an NPC that has answered
    the bump with nothing, reversing out of it to walk in again
    (:data:`indoor_visit.BACK_OFF`).  A tap will not do there; the toon has to
    walk, so the key is held across ticks.

    ``set`` is called every tick with the caller's intent and does the edges
    itself: press on the first True, re-assert on each subsequent one (an F1
    refresh can clear the game's held-key state, and Panda3D drops every held
    button on ``WM_KILLFOCUS`` -- the same two reasons ``KeyController._set``
    re-presses), release on the first False.

    **It also releases itself.**  A movement key stuck down is a toon that
    walks away on its own, and the caller here is a relay in a loop with a
    dozen ``continue``s in it -- so a hold that outlives ``max_hold_s`` is
    released and stays released until the caller stops asking.  That is a
    backstop, not the mechanism: the state machine bounds its own reverse
    several times over.
    """

    DEFAULT_MAX_HOLD_S = 3.0

    def __init__(
        self, key: str, *, max_hold_s: float = DEFAULT_MAX_HOLD_S, input=None
    ) -> None:
        self.key = key
        self.max_hold_s = max_hold_s
        self.pressed = False
        self._input = input
        self._since: float | None = None
        self._expired = False

    @property
    def input(self):
        """Resolved late, exactly as :attr:`KeyController.input` is."""
        return self._input if self._input is not None else input_backends.current()

    def set(self, pressed: bool, *, now: float, dry_run: bool = False) -> bool:
        """Feed this tick's intent; True if the key is being held after it."""
        if not pressed:
            self.release(dry_run=dry_run)
            self._expired = False
            return False
        if self._expired:
            return False
        if self._since is None:
            self._since = now
        elif now - self._since >= self.max_hold_s:
            self.release(dry_run=dry_run)
            self._expired = True
            return False
        if dry_run:
            # Intent only, exactly as `tap_key` suppresses its presses -- and
            # the clock above still runs, so a dry run reports the same shape.
            return True
        repeat = self.pressed
        self.pressed = True
        self.input.key_down(self.key, repeat=repeat)
        return True

    def release(self, *, dry_run: bool = False) -> None:
        """Let go.  Idempotent, and safe to call from a shutdown path."""
        self._since = None
        if not self.pressed:
            return
        self.pressed = False
        if not dry_run:
            self.input.key_up(self.key)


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
    """OCR of the F1 coordinate panel against the 800x600 reference frame.

    The ROI from ``filters.json`` is a FIXED rectangle, and that is the fast
    path: one crop, one detect, every tick.  But the panel is a billboard over
    the toon's head rather than a HUD element -- it moves, and it renders at
    whatever scale the camera gives it.  When it renders outside the calibrated
    window the fixed crop is empty paper-white sky and the bot reports the
    coordinates lost for as long as that lasts, which is a run-ending blindness
    with the numbers plainly legible on screen (FM-51).

    So a streak of unreadable ticks buys a SEARCH: ``find_panel_candidates``
    shortlists white blobs and each is offered to the same detector, with the
    calibrated ROI always among the candidates so a panel that came home is
    re-adopted.  A candidate is only believed when it parses ``ADOPT_MIN_ROWS``
    coordinate rows -- nothing else on screen produces ``int.ddd`` four times
    over, so the reader is its own classifier and no new calibration is
    introduced.  The search runs at most once per ``RELOCATE_EVERY_S`` and only
    while the fast path is failing, so a healthy run never pays for it.

    **THAT RESCUE ADOPTS ANOTHER FIXED RECTANGLE, WHICH IS THE HALF IT GETS
    WRONG.**  The bubble does not move to a new home and stay there; it moves
    with the camera, every tick.  So an adopted box is a measurement of where
    the panel WAS, and the search has to run again the moment the camera
    turns -- ten misses and a one-second rate limit later.  Measured over
    ``recordings/20260808-000732-flight`` (the first ``--no-tab`` tour, camera
    close, bubble two to three times its calibrated size): 14 relocations and
    still **52.5%** of ticks with under three rows parsed, in blind runs up to
    625 ticks.

    ``locator`` replaces that with TRACKING -- :class:`PanelLocator` re-measures
    the paper around where it was on the previous tick, which is cheap, and
    the full scan only runs when tracking has lost it.  Three properties are
    load-bearing and each is somebody's old bug:

    * **The calibrated ROI is still tried, and tried second.**  It costs one
      crop, it is where the bubble renders whenever the camera is ordinary,
      and keeping it means a run that never leaves that camera behaves
      exactly as it always has.
    * **A LOCATED box must be keyed by the panel's own marks**
      (``keys_must_be_marked``).  A crop of the whole bubble is not a crop of
      four rows: it can start below x (an occluder, the frame's own top edge)
      and rows are keyed top-down, so a plausible complete pose comes out
      several hundred units from the truth -- FM-77's shape, reached through
      the locator.  Measured over the four ``--no-tab`` recordings, demanding
      the marks costs ONE frame in 1 460 and buys that whole class.
    * **Tracking is dropped, never stretched.**  A refit that comes back
      pressed against its own search window, or that reads nothing, hands the
      tick to the calibrated ROI and then to a scan; it does not follow
      whatever white thing is nearest, which is how a locator ends up steering
      by a cloud.
    """

    # Ticks of "the window cannot see a lockable panel" before the fixed ROI is
    # doubted.  At 30 Hz this is a third of a second -- long enough that a
    # loading screen or a battle is over before it fires, short enough that it
    # costs no mission.  What starts the streak is `baselines`, not parsed rows
    # (see `read`, FM-70).
    RELOCATE_AFTER = 10
    RELOCATE_EVERY_S = 1.0
    # ...but a WORLD CHANGE is not a transient miss, and the two must not be
    # answered at the same pace.  A zone crossing is the one moment the
    # calibrated window's prior is worthless BY CONSTRUCTION -- the camera the
    # bubble was last measured under is gone and the new one is unknown -- so
    # while nothing has locked since a `reset_roi` the reader hunts, ignoring
    # the miss streak and searching five times a second instead of once.
    #
    # This is what the toon standing still indoors is about.  A door crossing
    # calls `reset_roi`, the calibrated window misses (indoors the bubble
    # renders large and high), the streak needs 10 ticks and the search one
    # second -- and one of those seconds is usually spent on the loading
    # screen, where there is nothing to find, which buys another.  Two
    # seconds of that is `indoor_visit.LOCATING`'s whole patience before it
    # starts turning the toon to shake the panel loose, and the panel was
    # never stuck: nobody had looked at it yet.  A strided scan is 1.7 ms, so
    # five a second is under 1% of the tick budget and only while blind.
    ACQUIRE_EVERY_S = 0.2
    # Rows a candidate must parse before it replaces the calibrated ROI.  Three
    # is what the mission's own lock test accepts (`coordinate_panel_readable`);
    # demanding four would refuse the very degraded panels this exists for.
    ADOPT_MIN_ROWS = 3
    _KEYS = ("x", "y", "z", "h")

    def __init__(
        self,
        *,
        relocate: bool = True,
        clock=time.monotonic,
        profile: str = DEFAULT_COORD_PROFILE,
        locator: PanelLocator | None = None,
    ) -> None:
        self.filter = FilterApplier("coord-detector").filters[0]
        # The run's reader is installed here UNCONDITIONALLY, in one place, so
        # the relocation search below and the fast path cannot end up asking
        # different detectors the same question.
        #
        # Unconditionally, and not "only when the profile is not the default",
        # which is what this used to say: `CoordDetectorOCR.__init__` builds a
        # bare `CoordinateDetector()`, whose own defaults are deliberately the
        # SHIPPED ones (see the module -- `indoor_ui.coordinate_panel_score` is
        # calibrated against them and must not be recalibrated by a flag it
        # cannot see).  So the moment `DEFAULT_COORD_PROFILE` moved to `v2`,
        # skipping the swap would have left every default run reading with the
        # binary matcher while the flag, the manifest and the console all said
        # otherwise -- the one bug shape that survives a test suite, because
        # every test that names a profile passes.
        self.profile = profile
        self.filter.detector = detector_for_profile(profile)
        crops = self.filter.config["crops"]
        self.default_roi = (
            min(crop["top_left"][0] for crop in crops),
            min(crop["top_left"][1] for crop in crops),
            max(crop["bottom_right"][0] for crop in crops),
            max(crop["bottom_right"][1] for crop in crops),
        )
        self.roi = self.default_roi
        self.relocate = relocate
        self.clock = clock
        # Tracking needs a reader that can key rows off the panel's own
        # parentheses; without `verify_row_keys` a located box has no way to
        # prove it starts at x, so the locator is refused rather than run
        # unguarded.  `--coord-detector shipped` therefore keeps the old
        # rescue exactly as it was.
        if locator is not None and not self.filter.detector.verify_row_keys:
            locator = None
        self.locator = locator
        self._tracked: tuple[int, int, int, int] | None = None
        self._misses = 0
        self._last_search = float("-inf")
        # Nothing has locked since the last world change: hunt (see
        # ACQUIRE_EVERY_S).  True at construction because a run's first tick
        # is a world change with no world before it.
        self._acquiring = True
        # Reporting only: how many times the ROI has been moved, and where to.
        self.relocations = 0
        self.on_relocate = None

    @classmethod
    def _rows(cls, result: DetectionResult) -> int:
        return sum(1 for key in cls._KEYS if key in result.coordinates)

    def reset_roi(self) -> None:
        """Forget an adopted ROI: the world it was measured in has gone.

        A relocated ROI is a measurement of where the bubble was rendering,
        and every reason the bot has to relocate is a fact about the CAMERA
        (the dock's low angle, an indoor tab-around) or the toon's position.
        A zone transition, a teleport or a completed book reset invalidates
        all of that at once, and nothing else in the reader notices: the box
        simply stops parsing and it takes ``RELOCATE_AFTER`` misses plus a
        search per second to find its way home -- which is FM-59's ten blind
        seconds in ACQUIRING, i.e. the `no coordinate lock within 15s` that
        failed a run into the reset chain, and the dock's tall box carrying
        on into DRIVING after the toon has left the boards.

        Going back to the CALIBRATED ROI rather than searching is deliberate:
        it is where the bubble renders in the ordinary case, so the common
        path costs nothing, and if the new world puts it elsewhere the
        ordinary miss-then-search runs exactly as it does today.
        """
        if self.roi != self.default_roi:
            previous, self.roi = self.roi, self.default_roi
            if self.on_relocate is not None:
                self.on_relocate(previous, self.default_roi)
        # The tracked box is the same measurement one layer down and goes for
        # the same reason: the camera the bubble was measured under is gone.
        self._tracked = None
        self._misses = 0
        # A world change is also the one moment a search is worth paying for
        # immediately, so it does not inherit the last one's rate limit.
        self._last_search = float("-inf")
        self._acquiring = True

    def read(self, frame: np.ndarray) -> tuple[np.ndarray, DetectionResult]:
        coordinate_frame = frame
        expected_width, expected_height = COORDINATE_FRAME_SIZE
        if frame.shape[:2] != (expected_height, expected_width):
            coordinate_frame = cv.resize(
                frame,
                COORDINATE_FRAME_SIZE,
                interpolation=cv.INTER_AREA,
            )
        if self.locator is not None:
            tracked, locked = self._read_tracked(coordinate_frame)
            if locked:
                self._misses = 0
                self._acquiring = False
                return coordinate_frame, tracked
            if tracked is not None:
                # THE BOX IS HELD, THE MISS IS STILL COUNTED, and both halves
                # matter.  A tracked box that finds the panel's STRUCTURE and
                # has its values refused is in the right place -- that is
                # FM-70's own distinction, one layer up -- so handing the tick
                # back to the calibrated rectangle would move the window off a
                # panel it can see, and then move it back on the next tick
                # that reads.  Measured over the four `--no-tab` recordings,
                # that flip-flop is 111 of 1 400 frames, and a window that
                # changes SHAPE every few ticks is the jumpiness the dashboard
                # shows.  But holding for ever would mean never searching
                # again, so the streak still runs underneath and a long enough
                # one buys a scan exactly as it does on the fixed path.
                self._misses += 1
                relocated = self._maybe_relocate(coordinate_frame)
                if relocated is not None:
                    tracked = relocated
                self._acquiring &= self._rows(tracked) < self.ADOPT_MIN_ROWS
                return coordinate_frame, tracked
        result = self.filter.detector.detect(coordinate_frame, self.roi)
        # A row REJECTED is the window's friend; a row NOT THERE is not.
        #
        # This used to reset the streak on any PARSED row, reasoning that "any
        # row at all means the window is still over the panel" -- which is
        # right about FM-4/FM-42 (the row is there, the value is refused) and
        # wrong about a window that has slid half off the bubble.  A panel
        # showing two of its four rows parses two rows every tick, so the
        # streak never reached RELOCATE_AFTER, the search never ran, and the
        # window was never corrected: measured over the recordings, 6 of the
        # 13 timed-out ACQUIRING episodes look exactly like that -- 443 ticks
        # with `rows_found` 2, the parsed keys stuck on ('x', 'y'), and a
        # four-row sample reading `z = 323.327`, which is a row SHIFT rather
        # than a height.  Fifteen seconds later the mission failed.
        #
        # `baselines` is the distinction, and FM-45 added it for exactly this:
        # it counts rows the detector found STRUCTURE for, whatever became of
        # their values.  So a weak glyph or an unclassifiable sign still holds
        # the window (structure found, value refused -- unchanged), and only a
        # window that cannot SEE a lockable panel starts the clock.
        found = len(getattr(result, "baselines", ()) or ())
        # WHAT COUNTS AS PROGRESS DEPENDS ON WHAT A SEARCH COSTS.
        #
        # Without a locator the streak is `baselines`, and it has to be: the
        # search ADOPTS a rectangle, so it must not be started by a row FM-4 or
        # FM-42 merely refused (structure found, value refused -- the window is
        # in the right place and moving it would chase OCR noise, FM-70).
        #
        # With a locator none of that is true.  The scan adopts nothing -- it
        # seeds a track that is re-measured next tick and only if it parses
        # more rows than what we already have -- so the question stops being
        # "is this window wrong" and becomes "is there a better one", and the
        # answer is worth 1.7 ms whenever this tick did not LOCK.  It matters
        # in exactly the case the locator exists for: a calibrated window
        # clipping a camera-close bubble still sees three baselines every
        # tick, so the old rule never let the search run.  Measured over the
        # eight `--no-tab` recordings, that alone is 918 pose-complete frames
        # against 1 219.
        if self.locator is not None:
            progressed = self._rows(result) >= self.ADOPT_MIN_ROWS
        else:
            progressed = found >= self.ADOPT_MIN_ROWS
        if progressed or not self.relocate:
            self._misses = 0
        else:
            self._misses += 1
            relocated = self._maybe_relocate(coordinate_frame)
            if relocated is not None:
                result = relocated
        # A LOCK, not a look: the hunt above ends on rows delivered, never on
        # structure found.  A window that can see a panel it cannot read is
        # exactly the state a zone crossing needs to keep searching out of.
        self._acquiring &= self._rows(result) < self.ADOPT_MIN_ROWS
        return coordinate_frame, result

    def _read_located(
        self, frame: np.ndarray, box: tuple[int, int, int, int]
    ) -> DetectionResult:
        """Read a box the LOCATOR chose, which is not the same promise.

        The calibrated window is a rectangle round the four numeric rows; a
        located box is the whole sheet of paper, ``Zone:``/``Ver:``/
        ``District:`` and any overlay sitting on it included, and it may be a
        crop of the bubble rather than all of it.  So the rows have to be
        keyed by the panel's own ``(`` and ``)`` instead of by position --
        see :meth:`CoordinateDetector.detect`.
        """
        return self.filter.detector.detect(frame, box, keys_must_be_marked=True)

    def _read_tracked(
        self, frame: np.ndarray
    ) -> tuple[DetectionResult | None, bool]:
        """The cheap per-tick path: re-measure the bubble where it was.

        Returns ``(result, locked)``.  ``(None, False)`` means "I have nothing
        to offer and the calibrated window should have the tick", which is
        also what a run's very first tick returns.  ``(result, False)`` is the
        third answer and the one worth having: the box is over a PANEL --
        three rows of structure -- whose values this tick refused.  That is
        not a reason to move the window, only a reason to keep counting.
        """
        candidate = self.locator.track(frame, self._tracked)
        if candidate is None:
            return None, False
        result = self._read_located(frame, candidate.box)
        if self._rows(result) >= self.ADOPT_MIN_ROWS:
            self._tracked = candidate.box
            return result, True
        if len(getattr(result, "baselines", ()) or ()) >= self.ADOPT_MIN_ROWS:
            self._tracked = candidate.box
            return result, False
        return None, False

    def _maybe_relocate(self, frame: np.ndarray) -> DetectionResult | None:
        """Look elsewhere for the panel.  None = kept the current ROI."""
        hunting = self._acquiring and self.locator is not None
        if not hunting and self._misses < self.RELOCATE_AFTER:
            return None
        now = self.clock()
        every = self.ACQUIRE_EVERY_S if hunting else self.RELOCATE_EVERY_S
        if now - self._last_search < every:
            return None
        self._last_search = now
        if self.locator is not None:
            return self._scan(frame)
        candidates = [
            box
            for box in ([self.default_roi] + find_panel_candidates(frame))
            if box != self.roi
        ]
        best: tuple[int, tuple[int, int, int, int], DetectionResult] | None = None
        for box in candidates:
            attempt = self.filter.detector.detect(frame, box)
            rows = self._rows(attempt)
            if rows < self.ADOPT_MIN_ROWS:
                continue
            if best is None or rows > best[0]:
                best = (rows, box, attempt)
        if best is None:
            return None
        _, box, attempt = best
        previous, self.roi = self.roi, box
        self._misses = 0
        self.relocations += 1
        if self.on_relocate is not None:
            self.on_relocate(previous, box)
        return attempt

    def _scan(self, frame: np.ndarray) -> DetectionResult | None:
        """Full-frame search, and the only place the track is re-seeded.

        The ROI itself is deliberately NOT moved here.  A tracked box lives
        for one tick and is re-measured on the next, so adopting it as
        ``self.roi`` would leave a stale rectangle behind for every path that
        does not track -- which is the fault this whole change is about.  What
        the scan produces is a SEED, and a scan that finds nothing clears it,
        so a bubble that has gone (a loading screen, a battle camera) is not
        followed by whatever white thing was nearest it.
        """
        best: tuple[int, tuple[int, int, int, int], DetectionResult] | None = None
        for candidate in self.locator.scan(frame):
            attempt = self._read_located(frame, candidate.box)
            rows = self._rows(attempt)
            if rows < self.ADOPT_MIN_ROWS:
                continue
            if best is None or rows > best[0]:
                best = (rows, candidate.box, attempt)
        if best is None:
            # The CALIBRATED window is the last thing tried and it has to be
            # tried here, because a held track no longer falls through to it:
            # a bubble that has come home would otherwise be invisible to
            # every path at once.  It is one crop, and finding it there is the
            # same answer as dropping the track.
            homed = self.filter.detector.detect(frame, self.default_roi)
            self._tracked = None
            return homed if self._rows(homed) >= self.ADOPT_MIN_ROWS else None
        _, box, attempt = best
        previous, self._tracked = self._tracked, box
        self._misses = 0
        self.relocations += 1
        if self.on_relocate is not None:
            self.on_relocate(previous or self.roi, box)
        return attempt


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


def _note_panel_relocated(previous, box) -> None:
    """Say on the console and in the event log that the ROI moved.

    Loud on purpose: the panel rendering somewhere else is a fact about the
    GAME (a camera the run did not choose, a resized window), so a run that
    recovered from it silently would hide the very thing worth knowing.
    """
    print(f"coords: panel ROI moved {tuple(previous)} -> {tuple(box)}")
    emit_event(
        "coord_relocate",
        {"from": list(previous), "to": list(box)},
    )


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
        relocate_panel: bool = True,
        coord_profile: str = DEFAULT_COORD_PROFILE,
        track_panel: bool = True,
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
        self.reader = CoordinateReader(
            relocate=relocate_panel,
            profile=coord_profile,
            locator=PanelLocator() if track_panel and relocate_panel else None,
        )
        self.reader.on_relocate = _note_panel_relocated
        self.smoother = CoordinateSmoother()

    def reset(self) -> None:
        """Drop smoothing state after a zone transition.

        The reckoner goes with it: the coordinate frame just changed, so its
        remembered pose is not stale, it is meaningless (the same reason
        ``DrivingState.clear_perception`` drops the pose).

        So does an adopted panel ROI, and for the same reason one step out:
        the box is a measurement of where the bubble RENDERED in the world
        that has just gone (FM-59) -- see :meth:`CoordinateReader.reset_roi`.
        """
        self.smoother.reset()
        self.reader.reset_roi()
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

    def _keys_land(self) -> bool:
        """Will a key pressed right now reach the game?

        DEVICE-level input goes to whatever window has focus, so it is only
        pressed while the game is the foreground app -- alt-tabbing out
        otherwise sprays a key per tick into the user's browser or editor. The
        panel then goes stale rather than absent, which is honest: the toon is
        not moving either, since the movement keys are landing in that other
        window too. One probe, two consumers: the same fact decides whether F1
        is worth pressing and whether the dead-reckoning bridge may believe the
        keys.

        **A POSTED backend makes the question moot**, and asking it anyway is
        the bug that would have made background operation useless: messages go
        to the window whatever holds the foreground, so gating on focus would
        suppress the F1 refresh for exactly the state the feature exists for --
        and would tell dead reckoning the keys were not landing while the toon
        drove on. So the gate is the run's ``foreground_only`` preference AND
        the backend actually needing it.
        """
        if not self.foreground_only:
            return True
        if not input_backends.current().needs_foreground:
            return True
        return self._game_has_focus()

    def read(self) -> PerceptionState:
        focused = self._keys_land()
        refresh = self.f1_refresh and focused
        if refresh:
            pressed_at = time.perf_counter()
            if press_key("f1"):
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
            from ttbot.perception.nametag_classifier import TTCNametagClassifier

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
# Consumed by tools/replay_recording.py; see docs/RECORDING.md.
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
        # ADDITIVE (old recordings replay unchanged).  This is the number the
        # runner's no-progress fail-stop actually reads, and it was invisible
        # in every recording ever made: ``.get`` on an absent key returns None,
        # which reads exactly like "the follower had no route distance" and
        # cost an evening of diagnosing the wrong thing.
        "route_distance_remaining": (
            None if command.route_distance_remaining is None
            else float(command.route_distance_remaining)
        ),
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


def coord_detail_record(result: "DetectionResult | None") -> dict | None:
    """What the coordinate READER saw this tick, row by row (None-safe).

    ``fix_record`` above says what the run BELIEVED -- the smoothed pose, the
    bridge, the status. This says what the screen actually offered, which is a
    different question and the one that is expensive to answer after the fact:
    reconstructing it means re-running the detector over saved frames, and the
    recorder keeps roughly one frame a second, so the reconstruction is both
    slow and sampled.

    ``lines`` is the field that earns this: it is the per-row text, positional
    in x/y/z/h order, with an EMPTY STRING for a row the reader could not turn
    into a number. A row that is empty on every frame of a session is a reader
    failing at a fixed thing, and it looks nothing like a row that drops out
    now and then -- but only if the emptiness is recorded per tick. Live
    2026-08-04 the dock's ``z`` row parsed on NO frame of two whole sessions
    while x/y/h carried the lock; that had been true all evening and took an
    accidental discovery at the end of the night to notice, because nothing
    wrote it down.

    Deliberately omits ``threshold_mask`` (an ndarray) and ``glyphs`` (per
    glyph, far too much per tick). ``baselines`` is a COUNT, not the rows: it
    is how many rows the detector found STRUCTURE for, so `rows_found` above
    `len(lines that parsed)` is the FM-42/FM-45 case -- the row was there and
    its value was refused -- which is a different bug from a row nobody saw.
    """
    if result is None:
        return None
    lines = [str(line) for line in getattr(result, "lines", ()) or ()]
    roi = getattr(result, "roi", None)
    return {
        "lines": lines,
        # Which of x/y/z/h produced a number, by name, because the positional
        # list is only readable if you remember the order.
        "parsed": sorted(str(k) for k in (getattr(result, "coordinates", None)
                                          or {})),
        "confidence": float(getattr(result, "confidence", 0.0) or 0.0),
        "rows_found": len(getattr(result, "baselines", ()) or ()),
        "roi": [int(v) for v in roi] if roi is not None else None,
    }


def fishing_record(reading) -> dict | None:
    """What the fishing reader saw this tick (None-safe, duck-typed).

    **None means "no look was taken", and that must survive into telemetry**
    -- it is the session's own contract (a throttled tick is evidence of
    nothing) and a recorder that repeated the last reading instead would turn
    every gap into a confident lie about the pond.

    Duck-typed like everything else this module records: no import of
    `fishing_vision`, so a run without it records nulls rather than failing.
    """
    if reading is None:
        return None

    def _pt(value):
        return None if value is None else [int(value[0]), int(value[1])]

    bucket = getattr(reading, "bucket", None)
    return {
        "ui_present": bool(getattr(reading, "ui_present", False)),
        "cast_center": _pt(getattr(reading, "cast_center", None)),
        "bucket": list(bucket) if bucket is not None else None,
        "jar": getattr(reading, "jar", None),
        "catch_card": _pt(getattr(reading, "catch_card", None)),
        "sell_dialogue": _pt(getattr(reading, "sell_dialogue", None)),
        "bucket_full": _pt(getattr(reading, "bucket_full", None)),
        "fish": len(getattr(reading, "fish", ()) or ()),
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
                cwd=REPO_ROOT,
                check=True,
            ).stdout.strip()
            or None
        )
    except Exception:  # noqa: BLE001 - recording must never fail on metadata
        return None


def default_recording_directory(
    base: str | Path = "recordings", suffix: str = ""
) -> Path:
    return Path(base) / (
        datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + suffix
    )


# ---------------------------------------------------------------------------
# Structured event stream
# ---------------------------------------------------------------------------

EVENT_SCHEMA_VERSION = 1

#: Reserved event kinds.  The vocabulary is OPEN -- consumers must tolerate a
#: kind they have never seen -- so this list is documentation plus a place for
#: emit sites to agree on spelling, never a filter.
EVENT_KINDS = (
    "fsm_transition",
    "handler_outcome",
    "refusal",
    "reset",
    "battle_start",
    "battle_end",
    "mission",
    "auto",
    # An NPC's ToonTask panel as it was READ: every card's raw OCR lines and
    # what the reader made of them, once per appearance.  Choosing is the one
    # action in a visit the game will not take back, so it is the one the bot
    # most often declines -- and there was no task-card telemetry of any kind
    # until 2026-08-06, when working out why three Toon HQ trips came home
    # empty meant replaying pinned PNGs through the reader by hand.
    "task_panel",
    "user_mark",
    "pin",
    "recorder_start",
    "recorder_stop",
)


@dataclass
class _PinWindow:
    """One in-flight ``pin()``: the frames it owes disk and when it ends."""

    causes: list[str]
    requested_t_ms: float
    until_ms: float
    frames: int = 0
    first_t_ms: float | None = None
    last_t_ms: float | None = None


class RunRecorder:
    """Record one live run: frames plus per-tick JSONL telemetry and events.

    Telemetry (``telemetry.jsonl``) gets one JSON object on EVERY loop tick;
    frames are throttled to ``frame_fps`` and handed to a background writer
    thread through a bounded queue so the live loop never blocks on disk
    I/O. When the queue is full the frame is dropped and counted (reported
    in ``manifest.json``).

    Two frame modes, chosen by ``mode``:

    ``"full"`` (what ``--record`` has always done)
        Every throttled frame is written to disk as a lossless
        ``rec_<monotonic_ms>.png`` -- exactly what the cog detector consumed.
        ~600 MB/min at the defaults, so it is opt-in.

    ``"flight"`` (the always-on flight recorder)
        The writer thread JPEG-encodes each throttled frame and keeps it in a
        bounded in-memory ring covering ``ring_seconds``; only ~1 frame per
        ``keyframe_interval_s`` reaches disk, plus whatever :meth:`pin` asks
        for.  Telemetry and events are written exactly as in full mode, so a
        flight recording is a complete log with sparse video.

    A third stream, ``events.jsonl``, carries structured events
    (:meth:`emit_event` / :meth:`emit_refusal` / :meth:`pin`).  It is
    line-buffered so a live agent can tail it, and never fsynced.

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
        coord_detector: str | None = None,
        coordinate_frame_size: tuple[int, int] = COORDINATE_FRAME_SIZE,
        queue_size: int = 32,
        frame_writer=None,
        clock=time.monotonic,
        mode: str = "full",
        jpeg_quality: int = 85,
        ring_seconds: float = 15.0,
        ring_max_bytes: int = 48 * 1024 * 1024,
        ring_max_frames: int | None = None,
        keyframe_interval_s: float = 1.0,
        refusal_window_s: float = 2.0,
        max_pinned_seconds: float | None = 180.0,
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
        # WHICH F1 reader produced this recording's `coords` rows.  It used to
        # be inferable from `argv` -- the flag was only ever passed to opt IN
        # -- and stopped being so the day `v2` became the default, which is
        # exactly when a recording from before and one from after start looking
        # identical and comparing them stops meaning anything.
        self.coord_detector = coord_detector
        self.coordinate_frame_size = tuple(coordinate_frame_size)
        self.clock = clock
        self.mode = "flight" if str(mode).lower() == "flight" else "full"
        self.flight = self.mode == "flight"
        self.jpeg_quality = int(jpeg_quality)
        self.ring_seconds = max(float(ring_seconds), 0.0)
        self.ring_max_bytes = max(int(ring_max_bytes), 0)
        # Frames are bounded by SECONDS, COUNT and BYTES; whichever bites
        # first wins.  The count is derived from the record rate (a 4096 cap
        # keeps a silly `frame_fps` from sizing a silly deque), the byte bound
        # is the one that actually holds memory flat when JPEGs run large.
        self.ring_max_frames = (
            int(ring_max_frames)
            if ring_max_frames is not None
            else min(int(self.ring_seconds * self.frame_fps) + 2, 4096)
        )
        self.keyframe_interval_s = max(float(keyframe_interval_s), 0.0)
        self.refusal_window_s = max(float(refusal_window_s), 0.0)
        # Pin BUDGET.  A pinned second costs ~150x a keyframe second on disk,
        # and the emit sites that pin are watchdogs -- exactly the things that
        # fire over and over on a bad run.  Left unbounded, one wedged hour
        # fills the disk with the least interesting incident of the run.  None
        # disables the bound; the budget is spent in WINDOW seconds, so an
        # overlapping re-pin (which extends the clip rather than starting a
        # second one) only costs the seconds it actually adds.
        self.max_pinned_seconds = (
            None
            if max_pinned_seconds is None
            else max(float(max_pinned_seconds), 0.0)
        )
        self.pinned_seconds = 0.0
        self.pins_skipped = 0
        self._pin_covered_until_ms: float | None = None
        self.frame_size: tuple[int, int] | None = None
        self.ticks = 0
        self.frames_captured = 0
        self.frames_written = 0
        self.frames_dropped = 0
        self.keyframes_written = 0
        self.pinned_frames_written = 0
        self.pins = 0
        self._pins_posted = 0
        self.ring_evicted = 0
        self.ring_peak_bytes = 0
        self.encode_errors = 0
        self.telemetry_errors = 0
        self.events_written = 0
        self.event_errors = 0
        self.started_wall = time.time()
        self._overhead_ms = 0.0
        self._last_frame_ms: float | None = None
        self._last_frame_name: str | None = None
        self._closed = False
        self._frame_writer = frame_writer or self._write_png
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, queue_size))
        # Writer-thread-only state (nothing else may touch these).
        self._ring: deque = deque()
        self._ring_bytes = 0
        self._persisted: set[str] = set()
        self._last_keyframe_ms: float | None = None
        self._pin_window: _PinWindow | None = None
        # Loop-thread -> writer-thread mailbox for pin requests.  Deliberately
        # NOT the frame queue: a full frame queue drops frames by design and a
        # pin is the one thing that must not be dropped.
        self._pin_requests: deque = deque()
        self._telemetry = open(
            self.directory / "telemetry.jsonl", "w", encoding="utf-8"
        )
        # Line-buffered: an agent tailing events.jsonl sees each event as it
        # happens.  No fsync -- the loop thread must never wait on the disk.
        self._events = open(
            self.directory / "events.jsonl", "w", encoding="utf-8", buffering=1
        )
        self._events_open = True
        self._event_lock = threading.Lock()
        self._pending_refusal: dict | None = None
        self._thread = threading.Thread(
            target=self._drain, name="run-recorder-writer", daemon=True
        )
        self._thread.start()
        self.emit_event(
            "recorder_start",
            {
                "mode": self.mode,
                "entry_point": self.entry_point,
                "directory": str(self.directory),
                "frame_fps": self.frame_fps,
            },
        )

    # ------------------------------------------------------------------
    # events.jsonl
    # ------------------------------------------------------------------

    def emit_event(
        self, kind: str, data: dict | None = None, t_ms: float | None = None
    ) -> None:
        """Append one structured event.  Never raises, never fsyncs."""
        if not self._events_open:
            return
        now_ms = self.clock() * 1000.0
        stamp = now_ms if t_ms is None else float(t_ms)
        with self._event_lock:
            self._expire_refusal_locked(now_ms)
            self._write_event_locked(kind, data, stamp, self._last_frame_name)

    def emit_refusal(
        self, reader: str, reason: str, detail: dict | None = None
    ) -> None:
        """Record one reader refusal, coalescing bursts.

        A weak glyph refuses on EVERY tick, so the honest log of "the sign
        window abstained" is thousands of identical lines.  Consecutive
        refusals sharing ``(reader, reason)`` within ``refusal_window_s`` fold
        into a single ``refusal`` event carrying ``count`` and the burst's
        first/last timestamps; the FIRST occurrence's ``detail`` is the one
        kept, because it is the one that is not yet contaminated by whatever
        the run did in response.  The event is written when the burst ends --
        a differing refusal, the window expiring, or :meth:`close`.
        """
        if not self._events_open:
            return
        now_ms = self.clock() * 1000.0
        key = (str(reader), str(reason))
        with self._event_lock:
            pending = self._pending_refusal
            if pending is not None:
                fresh = (
                    now_ms - pending["last_t_ms"]
                    <= self.refusal_window_s * 1000.0
                )
                if pending["key"] == key and fresh:
                    pending["count"] += 1
                    pending["last_t_ms"] = now_ms
                    return
                self._flush_refusal_locked()
            self._pending_refusal = {
                "key": key,
                "count": 1,
                "first_t_ms": now_ms,
                "last_t_ms": now_ms,
                "detail": dict(detail) if detail else None,
                "frame": self._last_frame_name,
            }

    def _expire_refusal_locked(self, now_ms: float) -> None:
        pending = self._pending_refusal
        if pending is None:
            return
        if now_ms - pending["last_t_ms"] > self.refusal_window_s * 1000.0:
            self._flush_refusal_locked()

    def _flush_refusal_locked(self) -> None:
        pending = self._pending_refusal
        if pending is None:
            return
        self._pending_refusal = None
        reader, reason = pending["key"]
        self._write_event_locked(
            "refusal",
            {
                "reader": reader,
                "reason": reason,
                "count": pending["count"],
                "first_t_ms": pending["first_t_ms"],
                "last_t_ms": pending["last_t_ms"],
                "detail": pending["detail"],
            },
            pending["first_t_ms"],
            pending["frame"],
        )

    def _write_event_locked(
        self, kind: str, data: dict | None, t_ms: float, frame: str | None
    ) -> None:
        if not self._events_open:
            return
        record = {
            "v": EVENT_SCHEMA_VERSION,
            "t_ms": float(t_ms),
            "wall": datetime.now(timezone.utc).isoformat(),
            "kind": str(kind),
            "frame": frame,
            "data": dict(data) if data else {},
        }
        try:
            self._events.write(
                json.dumps(record, default=_json_default) + "\n"
            )
        except Exception:  # noqa: BLE001 - never crash the live loop
            self.event_errors += 1
        else:
            self.events_written += 1

    # ------------------------------------------------------------------
    # Flight recorder: ring, keyframes, pins
    # ------------------------------------------------------------------

    def pin(self, cause: str, pre_s: float = 10.0, post_s: float = 10.0) -> None:
        """Keep the video around this moment.

        Flushes the ring's last ``pre_s`` seconds to disk and keeps every ring
        frame for the next ``post_s``; a ``pin`` event lands when the window
        closes.  Pins may overlap -- a re-pin inside a live window EXTENDS it
        rather than starting a second one, so an incident that keeps firing
        produces one continuous clip instead of interleaved fragments.

        Returns immediately: the loop thread only posts the request, the
        writer thread does the work.  A no-op outside flight mode (full mode
        already has every frame on disk).

        Bounded by ``max_pinned_seconds`` per run.  Once the budget is spent
        every further pin still lands in ``events.jsonl`` -- as a ``pin`` event
        carrying ``{"skipped": true, "reason": "budget"}``, so the incident is
        still NAMED and timed -- but nothing is persisted and the ring keeps
        rolling.  Losing the video of the tenth identical wedge is the cheap
        half of the trade; losing the record that it happened is not.
        """
        if self._closed or not self.flight:
            return
        budget = self.max_pinned_seconds
        if budget is not None and self.pinned_seconds >= budget:
            self.pins_skipped += 1
            self.emit_event(
                "pin",
                {"cause": str(cause), "skipped": True, "reason": "budget"},
            )
            return
        now_ms = self.clock() * 1000.0
        pre_ms = max(float(pre_s), 0.0) * 1000.0
        post_ms = max(float(post_s), 0.0) * 1000.0
        # Charge only the NEW span.  The writer merges an overlapping re-pin
        # into the live window, so charging the full pre+post per call would
        # bill a re-pinning incident several times for one continuous clip.
        start_ms = now_ms - pre_ms
        end_ms = now_ms + post_ms
        covered = self._pin_covered_until_ms
        effective_start = start_ms if covered is None else max(start_ms, covered)
        self.pinned_seconds += max(0.0, (end_ms - effective_start) / 1000.0)
        self._pin_covered_until_ms = (
            end_ms if covered is None else max(covered, end_ms)
        )
        self._pin_requests.append((str(cause), pre_ms, post_ms, now_ms))
        self._pins_posted += 1

    def sync(self, timeout: float = 10.0) -> None:
        """Block until the writer thread has caught up.

        Diagnostics and tests only -- the live loop must never call this.
        """
        deadline = time.monotonic() + max(float(timeout), 0.0)
        self._queue.join()
        while self.pins < self._pins_posted and time.monotonic() < deadline:
            time.sleep(0.005)
        self._queue.join()

    @property
    def ring_frames(self) -> int:
        return len(self._ring)

    @property
    def ring_bytes(self) -> int:
        return self._ring_bytes

    @staticmethod
    def _write_png(path: Path, frame) -> None:
        # Compression level 1: lossless, and fast enough that the writer
        # thread keeps up with the bounded queue at the default 15 fps.
        cv.imwrite(str(path), frame, [cv.IMWRITE_PNG_COMPRESSION, 1])

    def _encode_jpeg(self, frame) -> bytes | None:
        ok, buffer = cv.imencode(
            ".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        )
        return bytes(buffer.tobytes()) if ok else None

    def _ring_append(self, name: str, t_ms: float, blob: bytes) -> None:
        self._ring.append((t_ms, name, blob))
        self._ring_bytes += len(blob)
        while self._ring:
            oldest_t, _, oldest_blob = self._ring[0]
            too_old = (
                self.ring_seconds > 0.0
                and t_ms - oldest_t > self.ring_seconds * 1000.0
            )
            too_many = len(self._ring) > self.ring_max_frames
            too_big = self._ring_bytes > self.ring_max_bytes
            if not (too_old or too_many or too_big):
                break
            self._ring.popleft()
            self._ring_bytes -= len(oldest_blob)
            self.ring_evicted += 1
        self.ring_peak_bytes = max(self.ring_peak_bytes, self._ring_bytes)

    def _persist(self, name: str, blob: bytes) -> bool:
        """Write one encoded frame; False when it is already on disk."""
        if name in self._persisted:
            return False
        try:
            (self.directory / name).write_bytes(blob)
        except Exception:  # noqa: BLE001 - a bad write must not kill the writer
            self.frames_dropped += 1
            return False
        self._persisted.add(name)
        self.frames_written += 1
        return True

    def _pin_take(self, window: _PinWindow, name: str, t_ms: float,
                  blob: bytes) -> None:
        if self._persist(name, blob):
            self.pinned_frames_written += 1
        window.frames += 1
        window.first_t_ms = (
            t_ms if window.first_t_ms is None else min(window.first_t_ms, t_ms)
        )
        window.last_t_ms = (
            t_ms if window.last_t_ms is None else max(window.last_t_ms, t_ms)
        )

    def _start_pin(self, cause: str, pre_ms: float, post_ms: float,
                   t_ms: float) -> None:
        window = self._pin_window
        if window is None:
            window = _PinWindow(
                causes=[cause], requested_t_ms=t_ms, until_ms=t_ms + post_ms
            )
            self._pin_window = window
        else:
            window.causes.append(cause)
            window.until_ms = max(window.until_ms, t_ms + post_ms)
        cutoff = t_ms - pre_ms
        for frame_t, name, blob in list(self._ring):
            if frame_t >= cutoff:
                self._pin_take(window, name, frame_t, blob)
        # LAST: `sync()` waits on this counter, so it may only rise once the
        # request is fully serviced.
        self.pins += 1

    def _finish_pin(self) -> None:
        window = self._pin_window
        if window is None:
            return
        self._pin_window = None
        first = (
            window.requested_t_ms
            if window.first_t_ms is None
            else window.first_t_ms
        )
        last = (
            window.requested_t_ms
            if window.last_t_ms is None
            else window.last_t_ms
        )
        with self._event_lock:
            self._write_event_locked(
                "pin",
                {
                    "cause": window.causes[0],
                    "causes": list(window.causes),
                    "first_t_ms": first,
                    "last_t_ms": last,
                    "frames": window.frames,
                },
                window.requested_t_ms,
                self._last_frame_name,
            )

    def _drain_pin_requests(self) -> None:
        while self._pin_requests:
            try:
                cause, pre_ms, post_ms, t_ms = self._pin_requests.popleft()
            except IndexError:  # pragma: no cover - single consumer
                return
            self._start_pin(cause, pre_ms, post_ms, t_ms)

    def _flight_frame(self, name: str, t_ms: float, frame) -> None:
        try:
            blob = self._encode_jpeg(frame)
        except Exception:  # noqa: BLE001 - a bad frame must not kill the writer
            blob = None
        if blob is None:
            self.encode_errors += 1
            self.frames_dropped += 1
            return
        self._ring_append(name, t_ms, blob)
        due = (
            self._last_keyframe_ms is None
            or t_ms - self._last_keyframe_ms
            >= self.keyframe_interval_s * 1000.0 - 0.5
        )
        if due:
            self._last_keyframe_ms = t_ms
            if self._persist(name, blob):
                self.keyframes_written += 1
        window = self._pin_window
        if window is not None and t_ms <= window.until_ms:
            self._pin_take(window, name, t_ms, blob)

    def _drain(self) -> None:
        while True:
            try:
                # Poll rather than block: a pin posted while frames have
                # stopped arriving still gets serviced, and the post-window
                # still closes on time.
                item = self._queue.get(timeout=0.25)
            except queue.Empty:
                self._drain_pin_requests()
                window = self._pin_window
                if window is not None and self.clock() * 1000.0 > window.until_ms:
                    self._finish_pin()
                continue
            if item is None:
                self._drain_pin_requests()
                self._finish_pin()
                self._queue.task_done()
                return
            name, t_ms, frame = item
            try:
                self._drain_pin_requests()
                if self.flight:
                    self._flight_frame(name, t_ms, frame)
                    window = self._pin_window
                    if window is not None and t_ms > window.until_ms:
                        self._finish_pin()
                else:
                    self._frame_writer(self.directory / name, frame)
            except Exception:  # noqa: BLE001 - a bad frame must not kill the writer
                self.frames_dropped += 1
                if not self.flight:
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
        coordinate_result: "DetectionResult | None" = None,
        fishing=None,
    ) -> None:
        """Record one loop tick; every argument is optional and None-safe.

        ``coordinate_result`` and ``fishing`` are the READERS' verdicts, as
        opposed to what the run concluded from them -- see
        :func:`coord_detail_record` for why that distinction is worth a column.
        Both are additive and absent from every recording made before
        2026-08-05, which replay as nulls.
        """
        if self._closed:
            return
        started = time.perf_counter()
        now_ms = self.clock() * 1000.0
        # Unlocked read on the hot path: a stale None only costs the burst one
        # more tick before it is written, and there is nothing else to lose.
        if self._pending_refusal is not None:
            with self._event_lock:
                self._expire_refusal_locked(now_ms)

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
                suffix = "jpg" if self.flight else "png"
                name = f"rec_{round(now_ms)}.{suffix}"
                try:
                    # Copy: capture backends may reuse the frame buffer
                    # before the writer thread gets to it.
                    self._queue.put_nowait((name, now_ms, frame.copy()))
                except queue.Full:
                    self.frames_dropped += 1
                    frame_dropped = True
                else:
                    frame_name = name
                    self.frames_captured += 1
                    if not self.flight:
                        # Flight mode counts DISK writes on the writer thread;
                        # full mode has always counted the hand-off, and the
                        # writer decrements on a failed write.
                        self.frames_written += 1
                    self._last_frame_ms = now_ms
                    self._last_frame_name = name

        detections, threats, avoidance_summary = avoidance_records(avoidance)
        record = {
            "t_ms": now_ms,
            "wall_time": time.time(),
            "frame": frame_name,
            # Additive: "disk" (the file is there), "ring" (flight mode -- the
            # frame is only on disk if it was a keyframe or got pinned), null
            # (no frame this tick).
            "frame_mode": (
                None
                if frame_name is None
                else ("ring" if self.flight else "disk")
            ),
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
            # Additive (telemetry schema rule): what the READERS saw, beside
            # what the run made of it. Null on every older recording, and on
            # any tick that did not look.
            "coords": coord_detail_record(coordinate_result),
            "fishing": fishing_record(fishing),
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
            # ---- additive keys (absent in pre-flight-recorder manifests) ----
            "coord_detector": self.coord_detector,
            "mode": self.mode,
            "event_schema": EVENT_SCHEMA_VERSION,
            "events_written": self.events_written,
            "event_errors": self.event_errors,
            "frames_captured": self.frames_captured,
            "keyframes_written": self.keyframes_written,
            "pinned_frames_written": self.pinned_frames_written,
            "pins": self.pins,
            "pins_skipped": self.pins_skipped,
            "pinned_seconds": round(self.pinned_seconds, 3),
            "max_pinned_seconds": self.max_pinned_seconds,
            "encode_errors": self.encode_errors,
            "ring_evicted": self.ring_evicted,
            "ring_peak_bytes": self.ring_peak_bytes,
            "ring_seconds": self.ring_seconds,
            "ring_max_frames": self.ring_max_frames,
            "ring_max_bytes": self.ring_max_bytes,
            "keyframe_interval_s": self.keyframe_interval_s,
            "jpeg_quality": self.jpeg_quality,
        }

    def close(self) -> None:
        """Flush queue and telemetry, write the manifest, report overhead."""
        if self._closed:
            return
        self._closed = True
        # Sentinel FIRST: the writer finalizes any live pin (which emits its
        # `pin` event) while the event stream is still open.
        self._queue.put(None)
        self._thread.join(timeout=60.0)
        with self._event_lock:
            self._flush_refusal_locked()
            self._write_event_locked(
                "recorder_stop",
                {
                    "mode": self.mode,
                    "ticks": self.ticks,
                    "frames_written": self.frames_written,
                    "frames_dropped": self.frames_dropped,
                },
                self.clock() * 1000.0,
                self._last_frame_name,
            )
            self._events_open = False
            try:
                self._events.flush()
            finally:
                self._events.close()
        try:
            self._telemetry.flush()
        finally:
            self._telemetry.close()
        manifest = self.manifest()
        (self.directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=_json_default),
            encoding="utf-8",
        )
        if _active_recorder() is self:
            set_active_recorder(None)
        if self.flight:
            print(
                f"Flight recording saved to {self.directory}: "
                f"{self.ticks} ticks, {self.events_written} events, "
                f"{self.frames_written} frames on disk "
                f"({self.keyframes_written} keyframes, "
                f"{self.pinned_frames_written} pinned, {self.pins} pins"
                + (
                    f", {self.pins_skipped} over budget"
                    if self.pins_skipped
                    else ""
                )
                + "), "
                f"{self.frames_dropped} dropped; "
                f"recording overhead {self.mean_overhead_ms:.2f} ms/tick."
            )
        else:
            print(
                f"Recording saved to {self.directory}: {self.ticks} ticks, "
                f"{self.frames_written} frames written, "
                f"{self.frames_dropped} dropped; "
                f"recording overhead {self.mean_overhead_ms:.2f} ms/tick."
            )


# ---------------------------------------------------------------------------
# The active recorder
#
# Emit sites (readers, FSM handlers, watchdogs) are scattered all over the
# codebase and none of them is handed the recorder.  Rather than thread it
# through every constructor, the live loop publishes the one recorder it built
# and everything else reaches it through these module functions -- all of which
# are no-ops when nothing is recording, so an emit site costs an attribute
# lookup on an unrecorded run.
# ---------------------------------------------------------------------------

_RECORDER: RunRecorder | None = None


def set_active_recorder(recorder: "RunRecorder | None") -> None:
    global _RECORDER
    _RECORDER = recorder


def _active_recorder() -> "RunRecorder | None":
    return _RECORDER


def active_recorder() -> "RunRecorder | None":
    """The recorder the current run published, or None."""
    return _RECORDER


def emit_event(kind: str, data: dict | None = None, t_ms: float | None = None) -> None:
    """Emit on the active recorder; a no-op when nothing is recording."""
    recorder = _RECORDER
    if recorder is not None:
        recorder.emit_event(kind, data, t_ms)


def emit_refusal(reader: str, reason: str, detail: dict | None = None) -> None:
    """Record a reader refusal on the active recorder (coalesced)."""
    recorder = _RECORDER
    if recorder is not None:
        recorder.emit_refusal(reader, reason, detail)


def pin_moment(cause: str, pre_s: float = 10.0, post_s: float = 10.0) -> None:
    """Ask the active flight recorder to keep the video around now."""
    recorder = _RECORDER
    if recorder is not None:
        recorder.pin(cause, pre_s=pre_s, post_s=post_s)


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


def add_flight_record_arguments(parser) -> None:
    """Attach the always-on flight-recorder flags.

    Separate from :func:`add_record_arguments` because flight mode is ON BY
    DEFAULT wherever these are attached, and only navigate_mission wants that.
    """
    parser.add_argument(
        "--flight-record",
        nargs="?",
        const="",
        default=None,
        metavar="DIR",
        help=(
            "flight-recorder directory (default: "
            "recordings/<UTC timestamp>-flight/). Flight recording is ON by "
            "default; --record supersedes it with full lossless frames"
        ),
    )
    parser.add_argument(
        "--no-flight-record",
        action="store_true",
        help="disable the always-on flight recorder entirely",
    )


def export_annotated_after_run(args, recorder: "RunRecorder | None") -> None:
    """Run ``tools.replay_recording --export-annotated`` on a finished recording.

    Call after ``recorder.close()``. Runs in a subprocess so the navigator
    process never imports the replay machinery.
    """
    if not getattr(args, "annotate", False):
        return
    if recorder is None:
        print("--annotate ignored: nothing was recorded (use --record).")
        return
    if recorder.flight:
        # A flight recording holds only keyframes and pinned frames; the
        # annotator expects a frame per telemetry tick.
        print("--annotate ignored: flight recording, not a full --record run.")
        return
    import subprocess

    print(f"Annotating {recorder.directory} ...")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.replay_recording",
            str(recorder.directory),
            "--export-annotated",
        ],
        cwd=str(REPO_ROOT),
    )
    if result.returncode != 0:
        print(
            "Annotated export failed "
            f"(exit {result.returncode}); rerun manually with: "
            f"python -m tools.replay_recording {recorder.directory} "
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
    coord_detector: str | None = None,
    allow_flight: bool = False,
) -> RunRecorder | None:
    """Construct a RunRecorder from parsed args.

    ``--record`` (full lossless PNG) always wins; it is the deliberate, costly
    mode and running both at once would double the capture work for no gain.
    With ``allow_flight`` and no ``--record``, the always-on flight recorder is
    built unless ``--no-flight-record`` says otherwise.  Returns None when
    nothing should be recorded.
    """
    flight = False
    if getattr(args, "record", None) is not None:
        directory = (
            Path(args.record) if args.record else default_recording_directory()
        )
    elif not allow_flight or getattr(args, "no_flight_record", False):
        set_active_recorder(None)
        return None
    else:
        flight = True
        value = getattr(args, "flight_record", None)
        directory = (
            Path(value)
            if value
            else default_recording_directory(suffix="-flight")
        )
    recorder = RunRecorder(
        directory,
        entry_point=entry_point,
        frame_fps=args.record_fps,
        graphs=graphs,
        graph_snapshots=graph_snapshots,
        mission=mission,
        panel_roi=panel_roi,
        coord_detector=coord_detector,
        mode="flight" if flight else "full",
    )
    if flight:
        print(
            f"Flight recording to {recorder.directory} "
            f"(telemetry + events every tick, ~{recorder.ring_seconds:g} s "
            f"frame ring in memory, "
            f"1 keyframe / {recorder.keyframe_interval_s:g} s to disk). "
            "--no-flight-record disables it; --record gives full frames."
        )
    else:
        print(
            f"Recording to {recorder.directory} "
            f"(frames at <= {recorder.frame_fps:g} fps, telemetry every tick)."
        )
    set_active_recorder(recorder)
    return recorder
