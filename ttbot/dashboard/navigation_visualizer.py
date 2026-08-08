"""OpenCV visualization for graph routes and live navigation state."""

from __future__ import annotations

import time
from dataclasses import dataclass
from math import cos, radians, sin

import cv2 as cv
import networkx as nx
import numpy as np

from ttbot.navigation.cog_avoidance import AvoidanceState
from ttbot.perception.coordinate_detector import DetectionResult
from ttbot.mission.mission_contracts import (
    BATTLE,
    DONE,
    DRIVING,
    FAILED,
    IDLE,
    RECOVER_DOOR,
    RESET,
)
from ttbot.navigation.navigation import ControlCommand, Point, Route, game_heading_to_math


def draw_gap_strip(
    image: np.ndarray,
    *,
    gaps,
    target_bearing: float,
    hold_turn: bool,
    x: int,
    y: int,
    width: int,
) -> int:
    """The gap planner's bearing histogram as a horizontal strip.

    Bearings run left-to-right from +span (steer left) to -span (steer
    right), matching the game frame's screen space: a cog on the right half
    of the frame blocks the right half of the strip. Free gaps are green,
    blocked bearings red, the white tick is dead ahead, and the amber marker
    is the planner's chosen target bearing. Shared by the live dashboard's
    cog panel and the replay overlays (which pass the recorded summary
    values). Returns the vertical space consumed (0 for legacy states with
    no gap data).
    """
    gaps = tuple(tuple(gap) for gap in (gaps or ()))
    if not gaps and not hold_turn:
        return 0  # pre-gap-planner state (old recordings, fixtures)
    height = 12
    span = 100.0
    target = float(target_bearing or 0.0)
    for low, high in gaps:
        span = max(span, abs(low), abs(high))
    span = max(span, abs(target))

    def to_x(bearing: float) -> int:
        fraction = (span - bearing) / (2.0 * span)
        return x + round(fraction * (width - 1))

    cv.rectangle(image, (x, y), (x + width - 1, y + height), (48, 48, 168), -1)
    for low, high in gaps:
        cv.rectangle(
            image,
            (to_x(high), y),
            (to_x(low), y + height),
            (72, 168, 72),
            -1,
        )
    center_x = to_x(0.0)
    cv.line(image, (center_x, y - 2), (center_x, y + height + 2), (235, 238, 242), 1)
    target_x = to_x(target)
    cv.line(image, (target_x, y - 2), (target_x, y + height + 2), (0, 165, 255), 2)
    for label, label_x in (("L", x + 2), ("R", x + width - 12)):
        cv.putText(
            image,
            label,
            (label_x, y + height - 2),
            cv.FONT_HERSHEY_SIMPLEX,
            0.35,
            (210, 214, 220),
            1,
            cv.LINE_AA,
        )
    return height + 10


# ---------------------------------------------------------------------------
# Dashboard status / control panel (Start-Stop button + BotStatus readout) and
# the battle panel that replaces the frozen cog panel during a fight. All are
# free functions (image, data) -> ... so they unit-test without a cv2 window,
# exactly like ``draw_gap_strip`` above.
# ---------------------------------------------------------------------------

# Colours (BGR).
_TEXT = (225, 228, 234)
_MUTED = (150, 158, 170)
_WHITE = (240, 242, 246)
_GREEN = (90, 210, 90)
_RED = (70, 70, 235)
_AMBER = (0, 165, 255)
_BLUE = (235, 190, 60)
_BLACK = (0, 0, 0)

# Status/control panel geometry: a top-left overlay on the graph column. Fixed
# so the Start/Stop button hit-box is deterministic without a prior render.
STATUS_PANEL_X = 8
STATUS_PANEL_Y = 44
STATUS_PANEL_WIDTH = 384
BUTTON_WIDTH = 120
BUTTON_HEIGHT = 30
BUTTON_MARGIN = 8
_ROW_STEP = 18
_STATE_COLOURS = {
    DRIVING: _GREEN,
    BATTLE: (60, 90, 240),
    RECOVER_DOOR: (60, 165, 240),
    RESET: (60, 165, 240),
    IDLE: (80, 200, 220),
    FAILED: _RED,
    DONE: (200, 160, 60),
}


def start_button_rect(
    panel_x: int = STATUS_PANEL_X,
    panel_y: int = STATUS_PANEL_Y,
    panel_width: int = STATUS_PANEL_WIDTH,
) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the Start/Stop button, in rendered-image pixels.

    Deterministic from the panel geometry so a mouse callback can hit-test it
    without waiting for a render pass.
    """
    x1 = panel_x + panel_width - BUTTON_MARGIN
    x0 = x1 - BUTTON_WIDTH
    y0 = panel_y + BUTTON_MARGIN
    y1 = y0 + BUTTON_HEIGHT
    return (x0, y0, x1, y1)


def point_in_rect(
    point: tuple[float, float], rect: tuple[int, int, int, int]
) -> bool:
    x, y = point
    x0, y0, x1, y1 = rect
    return x0 <= x <= x1 and y0 <= y <= y1


def start_button_label(running: bool) -> str:
    """Button caption: it shows the action a click performs."""
    return "STOP" if running else "START"


def runner_is_running(runner) -> bool:
    """True when the runner is actively driving (not parked / terminal)."""
    return getattr(runner, "state", IDLE) not in (IDLE, DONE, FAILED)


def toggle_runner(runner) -> None:
    """Start a parked runner, or stop a running one (dashboard toggle)."""
    if runner_is_running(runner):
        runner.stop()
    else:
        runner.start()


def dashboard_click_toggles(
    runner,
    rect: tuple[int, int, int, int],
    event: int,
    x: int,
    y: int,
) -> bool:
    """Mouse-callback body: toggle the runner on a left click inside ``rect``.

    Returns True when the click was handled (so callers can tell). Kept a
    plain function so it is unit-testable with a fake runner and no cv window.
    """
    if event != cv.EVENT_LBUTTONDOWN:
        return False
    if not point_in_rect((x, y), rect):
        return False
    toggle_runner(runner)
    return True


def _wrap(text: str, max_chars: int) -> list[str]:
    """Greedy word-wrap so long task / destination lines stay in the panel."""
    words = str(text).split()
    lines: list[str] = []
    current = ""
    for word in words:
        if current and len(current) + 1 + len(word) > max_chars:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines or [""]


def _draw_button(
    image: np.ndarray, rect: tuple[int, int, int, int], running: bool
) -> None:
    x0, y0, x1, y1 = rect
    colour = (60, 60, 205) if running else (60, 165, 80)
    cv.rectangle(image, (x0, y0), (x1, y1), colour, -1)
    cv.rectangle(image, (x0, y0), (x1, y1), _WHITE, 1)
    label = start_button_label(running)
    (tw, th), _ = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    tx = x0 + (x1 - x0 - tw) // 2
    ty = y0 + (y1 - y0 + th) // 2
    cv.putText(
        image, label, (tx, ty), cv.FONT_HERSHEY_SIMPLEX, 0.55, _WHITE, 2,
        cv.LINE_AA,
    )


def area_status_text(status) -> str | None:
    """"AREA:" line for the status panel, or None when no area is known.

    Follows the ground-truth CurrentArea mirrored onto BotStatus. An ungraphed
    area (``area_graph`` None but a name present) is flagged "(ungraphed)" so the
    dashboard never implies the toon is on a graph it is not standing in.
    """
    name = getattr(status, "area_name", None)
    graph = getattr(status, "area_graph", None)
    source = getattr(status, "area_source", None)
    age = getattr(status, "area_age", None)
    if not name and not graph:
        return None
    label = name or graph or "?"
    text = f"AREA: {label}"
    if graph is None:
        text += " (ungraphed)"
    elif name and name != graph:
        text += f" [{graph}]"
    extras = []
    if source and source != "unknown":
        extras.append(f"via {source}")
    if age is not None:
        extras.append(f"{age:.0f}s")
    if extras:
        text += " (" + ", ".join(extras) + ")"
    return text


def draw_status_panel(
    image: np.ndarray,
    *,
    status,
    resolved_text: str | None = None,
    homing_text: str | None = None,
    door_target: str | None = None,
    task_phase: str | None = None,
    running: bool | None = None,
    x: int = STATUS_PANEL_X,
    y: int = STATUS_PANEL_Y,
    width: int = STATUS_PANEL_WIDTH,
) -> tuple[int, int, int, int]:
    """Draw the FSM/status readout + Start-Stop button; return the button rect.

    ``status`` is a duck-typed :class:`~mission_contracts.BotStatus` (or None,
    in which case only the button rect is returned and nothing is drawn). The
    IDLE-with-a-task case adds an explicit "press START" prompt so the two-stage
    confirm workflow (inject task -> inspect resolved destination -> Start) is
    obvious.
    """
    rect = start_button_rect(x, y, width)
    if status is None:
        return rect
    state = getattr(status, "state", "?")
    if running is None:
        running = state not in (IDLE, DONE, FAILED)
    controls_on = bool(getattr(status, "controls_enabled", False))
    leg_index = getattr(status, "leg_index", 0) or 0
    leg_count = getattr(status, "leg_count", 0) or 0
    progress = getattr(status, "leg_progress", None)
    laff = getattr(status, "laff", None)
    anomaly = getattr(status, "last_anomaly", None)
    task_summary = getattr(status, "task_summary", None)
    battle_info = getattr(status, "battle_info", None)

    leg_text = f"{leg_index + 1}/{leg_count}" if leg_count else "-"
    if progress is not None:
        leg_text += f"  {progress * 100:.0f}%"

    lines: list[tuple[str, tuple[int, int, int]]] = []
    lines.append((f"STATE: {state}", _STATE_COLOURS.get(state, _TEXT)))
    lines.append(
        (
            f"CONTROLS: {'ON' if controls_on else 'OFF'}",
            _GREEN if controls_on else _RED,
        )
    )
    lines.append((f"LEG {leg_text}", _TEXT))
    area_line = area_status_text(status)
    if area_line:
        # Amber when the toon's area is ungraphed (a "we can't graph-localize
        # here" cue); otherwise the normal blue-ish info colour.
        area_colour = _AMBER if getattr(status, "area_graph", None) is None else (
            120, 200, 255
        )
        for line in _wrap(area_line, 50):
            lines.append((line, area_colour))
    laff_text = str(laff) if laff is not None else "-"
    lines.append((f"LAFF: {laff_text}    LAST: {anomaly or '-'}", _TEXT))
    for line in _wrap("TASK: " + (task_summary or "-"), 50):
        lines.append((line, _TEXT))
    if task_phase:
        for line in _wrap("DOING: " + task_phase, 50):
            lines.append((line, (80, 220, 255)))
    if resolved_text:
        for line in _wrap("DEST: " + resolved_text, 50):
            lines.append((line, (120, 200, 255)))
    if homing_text:
        lines.append((f"HOMING: {homing_text}", _AMBER))
    if door_target:
        lines.append((f"DOOR: {door_target}", _GREEN))
    if battle_info:
        for line in _wrap("BATTLE: " + battle_info, 50):
            lines.append((line, (60, 120, 240)))
    if state == IDLE and task_summary:
        lines.append(("-> press START to begin", (80, 220, 255)))

    body_top = y + BUTTON_HEIGHT + 2 * BUTTON_MARGIN
    panel_height = (body_top - y) + len(lines) * _ROW_STEP + 8
    cv.rectangle(
        image, (x, y), (x + width, y + panel_height), (24, 26, 32), -1
    )
    cv.rectangle(
        image, (x, y), (x + width, y + panel_height), (80, 84, 94), 1
    )
    cv.putText(
        image, "BOT STATUS", (x + 10, y + 24), cv.FONT_HERSHEY_SIMPLEX,
        0.55, _WHITE, 1, cv.LINE_AA,
    )
    _draw_button(image, rect, running)
    text_y = body_top + 12
    for line, colour in lines:
        cv.putText(
            image, line, (x + 10, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.4,
            colour, 1, cv.LINE_AA,
        )
        text_y += _ROW_STEP
    return rect


# ---------------------------------------------------------------------------
# Cog identity log panel: "who did we just see, and what did we call them".
# ---------------------------------------------------------------------------

# Width of the rightmost column of the rendered view. Carved OUT of the total
# width rather than added to it: the composite is already 1840 + a 360 px
# control panel, and imshow scales the whole thing into the window, so growing
# it costs legibility everywhere. The cog thumbnail loses ~250 px of width
# (688 -> 432 at the default geometry) and stays comfortably readable.
COG_LOG_WIDTH = 260

_LOG_NAMED = (120, 230, 140)     # a name the classifier committed to
_LOG_ABSTAIN = (0, 175, 240)     # abstention: it saw a tag, it won't guess


def cog_identity_label(threat) -> str | None:
    """"Flunky L3?" for a classified detection, else None.

    The trailing "?" on the level is not decoration: level-digit
    classification measures at the noise floor (NAMETAG_YOLO.md), while the
    name is reliable *because* the classifier abstains rather than guesses.
    The dashboard must not present the two as equally trustworthy.

    Accepts a :class:`~cog_avoidance.DetectionThreat` or the plain dict a
    recording stores, so the live panel and the replay overlay label a cog
    identically from the same code.
    """
    if isinstance(threat, dict):
        name, level = threat.get("name"), threat.get("level")
    else:
        name = getattr(threat, "name", None)
        level = getattr(threat, "level", None)
    if not name:
        return None
    return f"{name} L{level}?" if level is not None else str(name)


def _age_text(seconds: float) -> str:
    """Compact "how long ago": seconds, then minutes, then "a while"."""
    if seconds < 60.0:
        return f"{seconds:.1f}s ago"
    if seconds < 3600.0:
        return f"{seconds / 60.0:.0f}m ago"
    return "a while ago"


def _sighting_rows(sighting, now: float) -> list[tuple[str, tuple[int, int, int]]]:
    """The 3 text rows one logged cog occupies, with their colours."""
    named = getattr(sighting, "name", None) is not None
    head = getattr(sighting, "label", None) or ("? " if not named else "?")
    reads = getattr(sighting, "reads", 0) or 0
    frames = getattr(sighting, "frames", 0) or 0
    score = float(getattr(sighting, "score", 0.0) or 0.0)
    margin = float(getattr(sighting, "margin", 0.0) or 0.0)
    height = float(getattr(sighting, "height_fraction", 0.0) or 0.0)
    if getattr(sighting, "live", False):
        when = "on screen now"
    else:
        when = _age_text(sighting.age(now) if hasattr(sighting, "age") else 0.0)
    return [
        (str(head), _LOG_NAMED if named else _LOG_ABSTAIN),
        (f"  score {score:.2f}  margin {margin:+.2f}", _MUTED),
        (f"  {reads} read{'s' if reads != 1 else ''}  {frames}f  "
         f"h{height:.3f}  {when}", _MUTED),
    ]


def draw_cog_log_panel(
    image: np.ndarray,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    sightings=(),
    now: float | None = None,
    classify_ms: float | None = None,
    classify_count: int | None = None,
    enabled: bool = True,
) -> None:
    """The rightmost column: the last few cogs and how they were classified.

    ``sightings`` are duck-typed :class:`cog_identity_log.CogSighting` values,
    most recently seen first (that is what ``CogIdentityLog.recent()``
    returns). A free function taking ``(image, data)`` like every other panel
    here, so it renders in a unit test with no window.

    The footer reports what the classification actually COST this tick, which
    is the honest counterpart to showing the names at all: template matching a
    tag is ~2.3 ms and the budget is deliberately small (see
    :class:`cog_identity_log.CogIdentityLog`).
    """
    if now is None:
        now = time.monotonic()
    cv.rectangle(image, (x, y), (x + width, y + height), (26, 28, 34), -1)
    cv.line(image, (x, y), (x, y + height), (80, 84, 94), 1)
    panel_x = x + 12
    text_y = max(y + 23, 61)
    cv.putText(
        image, "COG LOG", (panel_x, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.55,
        _WHITE, 1, cv.LINE_AA,
    )
    text_y += 18
    cv.putText(
        image, "last seen, newest first", (panel_x, text_y),
        cv.FONT_HERSHEY_SIMPLEX, 0.34, _MUTED, 1, cv.LINE_AA,
    )
    text_y += 22

    sightings = tuple(sightings or ())
    if not sightings:
        cv.putText(
            image,
            "no cogs classified yet" if enabled else "classification off",
            (panel_x, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.4, _MUTED, 1,
            cv.LINE_AA,
        )
    for index, sighting in enumerate(sightings):
        if index:
            cv.line(
                image, (panel_x, text_y - 13), (x + width - 12, text_y - 13),
                (52, 55, 64), 1,
            )
        for row, colour in _sighting_rows(sighting, now):
            for line in _wrap(row, 33):
                cv.putText(
                    image, line, (panel_x, text_y), cv.FONT_HERSHEY_SIMPLEX,
                    0.38, colour, 1, cv.LINE_AA,
                )
                text_y += 16
        text_y += 10

    footer_y = y + height - 12
    if not enabled:
        footer = "classifier: OFF"
    elif classify_count:
        footer = f"read {classify_count} tag(s) this tick"
        if classify_ms:
            footer += f"  {classify_ms:.1f} ms"
    else:
        footer = "no re-read needed this tick"
    cv.putText(
        image, footer, (panel_x, footer_y), cv.FONT_HERSHEY_SIMPLEX, 0.34,
        _MUTED, 1, cv.LINE_AA,
    )
    cv.putText(
        image, "levels marked ? are unreliable", (panel_x, footer_y - 16),
        cv.FONT_HERSHEY_SIMPLEX, 0.34, _MUTED, 1, cv.LINE_AA,
    )


# Gag-track names, mirrors ``combat_vision.TRACKS`` (kept local so the
# visualizer -- also loaded by the replay tools and navigate_street -- never
# has to import the PIL/cv2-heavy combat_vision module).
_TRACK_NAMES = ("TOON-UP", "TRAP", "LURE", "SOUND", "THROW", "SQUIRT", "DROP")

# Battle outcomes that mean the fight is over (panel is showing history).
_BATTLE_FINISHED = ("exited", "escape", "max-rounds", "stalled")

# Gag-cell colours (BGR), by parsed clickability.
_CELL_CLICKABLE = (70, 165, 70)     # green: has a gag, count != 0
_CELL_EMPTY_COUNT = (40, 120, 205)  # orange: occupied but count 0
_CELL_UNOCCUPIED = (52, 54, 62)     # dark grey: empty slot, parsed
_CELL_UNPARSED = (120, 40, 130)     # magenta: slot/track not read (a gap!)
_CELL_LOCKED = (34, 36, 42)         # near-background: track locked
_CELL_ACTIVE_BORDER = (235, 190, 60)  # bright-blue highlight border


def _battle_action_text(debug) -> str:
    """"round N: SQUIRT slot 2 @L3"-style summary of the committed gag."""
    track = getattr(debug, "chosen_track", None)
    slot = getattr(debug, "chosen_slot", None)
    if track is None and slot is None:
        return "action: (none committed yet)"
    if isinstance(track, int) and 0 <= track < len(_TRACK_NAMES):
        track_name = _TRACK_NAMES[track]
    else:
        track_name = f"track {track}"
    round_no = getattr(debug, "round", 0) or 0
    text = f"action: round {round_no}: {track_name} slot {slot}"
    level = getattr(debug, "chosen_level", None)
    if level is not None:
        text += f" @L{level}"
    return text


def _draw_gag_grid(
    image: np.ndarray, tracks, x: int, y: int, width: int, muted: bool
) -> int:
    """7x7 track x slot mini-grid, colour-coded by parsed clickability.

    Each row is a gag track, each cell a slot; a failed grid read shows as a
    row (or cell) of magenta "unparsed" cells so it is instantly visible.
    Returns the vertical space consumed.
    """
    label_w = 66
    cols = 7
    gap = 2
    cell_w = max(14, (width - label_w - (cols + 1) * gap) // cols)
    cell_h = 15
    grid_x0 = x + label_w
    label_col = _MUTED if muted else _TEXT
    for r in range(len(_TRACK_NAMES)):
        row_y = y + r * (cell_h + gap)
        track = tracks[r] if tracks is not None and r < len(tracks) else None
        name = getattr(track, "name", None) or _TRACK_NAMES[r]
        unlocked = bool(getattr(track, "unlocked", False)) if track else False
        slots = list(getattr(track, "slots", []) or []) if track else []
        cv.putText(
            image, str(name)[:8], (x, row_y + cell_h - 3),
            cv.FONT_HERSHEY_SIMPLEX, 0.34,
            label_col if unlocked else _MUTED, 1, cv.LINE_AA,
        )
        for c in range(cols):
            cx = grid_x0 + gap + c * (cell_w + gap)
            slot = slots[c] if c < len(slots) else None
            if track is None or (unlocked and not slots):
                colour, count, active = _CELL_UNPARSED, None, False
            elif not unlocked:
                colour, count, active = _CELL_LOCKED, None, False
            elif slot is None:
                colour, count, active = _CELL_UNPARSED, None, False
            elif not getattr(slot, "occupied", False):
                colour, count, active = _CELL_UNOCCUPIED, None, False
            elif getattr(slot, "clickable", False):
                colour = _CELL_CLICKABLE
                count = getattr(slot, "count", None)
                active = getattr(slot, "active", False)
            else:
                colour = _CELL_EMPTY_COUNT
                count = getattr(slot, "count", None)
                active = getattr(slot, "active", False)
            cv.rectangle(
                image, (cx, row_y), (cx + cell_w, row_y + cell_h), colour, -1
            )
            if active:
                cv.rectangle(
                    image, (cx, row_y), (cx + cell_w, row_y + cell_h),
                    _CELL_ACTIVE_BORDER, 1,
                )
            if count is not None:
                cv.putText(
                    image, str(count), (cx + cell_w // 2 - 3, row_y + cell_h - 3),
                    cv.FONT_HERSHEY_SIMPLEX, 0.34, _WHITE, 1, cv.LINE_AA,
                )
    return len(_TRACK_NAMES) * (cell_h + gap)


def _sticky_cog_roster(debug, state):
    """Resolve which cog roster the battle panel should show, and its age.

    Returns ``(cogs, sticky, age_s)``:

    * ``cogs`` -- the roster to render (possibly empty).
    * ``sticky`` -- True when it is the remembered last-known roster rather
      than a live parse (so the panel dims it and shows a "last seen" cue).
    * ``age_s`` -- seconds since that roster was parsed (``None`` if unknown).

    A live parse (the current tick's ``state.cogs``) always wins. Only when it
    is empty -- the attack-movie case where the plates vanish -- does this fall
    back to the debug snapshot's ``last_parsed`` roster (its timestamp vs the
    snapshot's ``timestamp`` gives the age). None-safe / duck-typed so a
    half-built snapshot never breaks the redraw.
    """
    cogs = list(getattr(state, "cogs", []) or []) if state is not None else []
    if cogs:
        return cogs, False, None
    last_parsed = getattr(debug, "last_parsed", None)
    remembered = (
        list(getattr(last_parsed, "cogs", []) or [])
        if last_parsed is not None
        else []
    )
    if not remembered:
        return [], False, None
    lp_ts = getattr(debug, "last_parsed_ts", 0.0) or 0.0
    now_ts = getattr(debug, "timestamp", 0.0) or 0.0
    age = max(0.0, now_ts - lp_ts) if (lp_ts and now_ts) else None
    return remembered, True, age


# The health bar's own colours, so the panel's bar reads the same way the
# game's does rather than inventing a scale.  Keyed on ``CogState.health_color``
# (combat_vision.HEALTH_HUE_BANDS), BGR.
_HEALTH_BGR = {
    "green": (90, 210, 90),
    "yellow": (60, 220, 235),
    "orange": (50, 170, 245),
    "red": (70, 70, 235),
}


def _draw_cog_row(image, cog, x: int, y: int, width: int, *, colour,
                  aimed: bool, joined: bool) -> int:
    """One cog's line: who it is, what it has left, and whether we are on it.

    Returns the new ``y``.  Everything battle UI v2 knows about a cog is here
    because the alternative is reading it out of the console -- the level and
    health colour v1 already had, plus the NAME and department off the info
    panel, remaining HIT POINTS as both a bar and a number, a ``>`` on the cog
    the round is aimed at, and a ``+`` on one that walked into the fight rather
    than starting it.  A v1 snapshot carries none of the extras and the row
    degrades to what it always showed.
    """
    level = getattr(cog, "level", None)
    name = getattr(cog, "name", None)
    dept = getattr(cog, "department", None)
    hp, max_hp = getattr(cog, "hp", None), getattr(cog, "max_hp", None)
    frac = getattr(cog, "health_fraction", None)
    health_col = _HEALTH_BGR.get(getattr(cog, "health_color", None), _MUTED)

    marks = (">" if aimed else " ") + ("+" if joined else " ")
    who = name or f"cog {getattr(cog, 'index', '?')}"
    if dept:
        who += f" ({dept})"
    cv.putText(
        image, f"{marks}L{level if level is not None else '?'} {who}"[:44],
        (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1, cv.LINE_AA,
    )
    y += 16
    # The bar. Drawn even when the level never read (so there is no hit-point
    # total) because the FRACTION is what the health bar itself gave us, and
    # that is the number the reader is actually confident about.
    bar_x, bar_w, bar_h = x + 18, min(120, max(40, width - 150)), 7
    cv.rectangle(image, (bar_x, y - 6), (bar_x + bar_w, y + bar_h - 6),
                 (70, 74, 84), -1)
    if frac is not None:
        filled = int(round(bar_w * max(0.0, min(1.0, float(frac)))))
        if filled > 0:
            cv.rectangle(image, (bar_x, y - 6),
                         (bar_x + filled, y + bar_h - 6), health_col, -1)
    if hp is not None and max_hp:
        label = f"{hp}/{max_hp} hp"
    elif frac is not None:
        label = f"{frac:.0%}"
    else:
        label = "health unread"
    cv.putText(
        image, label, (bar_x + bar_w + 8, y + 1),
        cv.FONT_HERSHEY_SIMPLEX, 0.36, colour, 1, cv.LINE_AA,
    )
    return y + 17


def draw_battle_panel(
    image: np.ndarray,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    summary: str | None = None,
    debug=None,
    dry_run: bool = False,
) -> None:
    """Battle-perception debug view in the cog panel's slot (the cog pipeline
    is paused mid-fight, so its thumbnail would freeze).

    ``debug`` is a duck-typed ``combat_controller.BattleDebugState`` (latest on
    ``BattleHandler.debug_state``, updated once per mission tick as the
    tick-based BattleMachine advances a cycle -- the normal render loop keeps
    running between cycles, so no blocking-fight pump is involved any more).
    When present it drives the rich view: phase/round/outcome, the
    committed action, the gag grid as a colour-coded mini-grid, per-cog level +
    health, laff/timer, and the coordinate exit-probe status. A finished
    ``outcome`` greys the panel and labels it "last battle".

    ``debug is None`` falls back to ``summary``
    (``BattleHandler.last_battle_summary``, a ' | '-joined line) or a
    "no battle yet" placeholder -- everything wrapped in a defensive read so a
    malformed snapshot can never break the fight's redraw.
    """
    # Opaque fill so the panel fully replaces whatever is underneath -- the cog
    # thumbnail on the battle-entry frame, or the previous refresh.
    cv.rectangle(image, (x, y), (x + width, y + height), (30, 32, 38), -1)
    cv.line(image, (x, 38), (x, y + height), (80, 84, 94), 1)
    panel_x = x + 14
    header_y = max(y + 23, 61)
    outcome = getattr(debug, "outcome", None) if debug is not None else None
    historical = outcome in _BATTLE_FINISHED
    body_col = _MUTED if historical else _TEXT
    # A v2 fight tracks a roster; a v1 one has none.  Worth saying on the panel
    # rather than in the launch banner, because which stack is driving decides
    # what half of this view can even be populated.
    stack = " v2" if getattr(debug, "roster", None) is not None else ""
    title = f"BATTLE{stack} (last)" if historical else f"BATTLE{stack}"
    cv.putText(
        image, title, (panel_x, header_y), cv.FONT_HERSHEY_SIMPLEX, 0.55,
        (60, 120, 240), 1, cv.LINE_AA,
    )
    # DRY-RUN is the SURPRISING state (it means no gag is ever clicked and the
    # fight will be lost to the round timer), so it gets the loud colour -- it
    # used to be _MUTED, which is how a whole dry-run session went unnoticed.
    cv.putText(
        image, "DRY-RUN: NO CLICKS" if dry_run else "LIVE",
        (x + width - (200 if dry_run else 96), header_y),
        cv.FONT_HERSHEY_SIMPLEX, 0.5, _AMBER if dry_run else _MUTED, 1,
        cv.LINE_AA,
    )

    if debug is None:
        rows = str(summary).split(" | ") if summary else ["no battle yet"]
        text_y = header_y + 31
        for row in rows:
            for line in _wrap(row, 46):
                cv.putText(
                    image, line, (panel_x, text_y), cv.FONT_HERSHEY_SIMPLEX,
                    0.44, body_col, 1, cv.LINE_AA,
                )
                text_y += 22
        return

    state = getattr(debug, "last_state", None)

    # --- status lines -----------------------------------------------------
    phase = getattr(debug, "phase", "?")
    round_no = getattr(debug, "round", 0)
    text_y = header_y + 28
    status_rows = [
        (f"phase {phase}   round {round_no}   outcome {outcome or 'unknown'}",
         body_col),
        (_battle_action_text(debug), (80, 220, 255) if not historical else _MUTED),
    ]
    # Exit probe.
    if getattr(debug, "coords_readable", False):
        probe = (f"coords readable {getattr(debug, 'coords_consecutive', 0)}/"
                 f"{getattr(debug, 'coords_reads_needed', 0)}")
    else:
        probe = "coords: unreadable (in battle)"
    grid_retries = getattr(debug, "grid_retries", 0) or 0
    panels = getattr(debug, "toon_panels_present", False)
    status_rows.append(
        (f"{probe}   toon-panels {'yes' if panels else 'no'}"
         f"   grid-retry {grid_retries}",
         _AMBER if grid_retries else body_col))
    for row, colour in status_rows:
        for line in _wrap(row, 52):
            cv.putText(
                image, line, (panel_x, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.42,
                colour, 1, cv.LINE_AA,
            )
            text_y += 20

    # --- gag grid ---------------------------------------------------------
    text_y += 4
    cv.putText(
        image, "GAG GRID (track x slot)", (panel_x, text_y),
        cv.FONT_HERSHEY_SIMPLEX, 0.4, body_col, 1, cv.LINE_AA,
    )
    text_y += 8
    tracks = getattr(state, "tracks", None) if state is not None else None
    consumed = _draw_gag_grid(image, tracks, panel_x, text_y, width - 28,
                              historical)
    text_y += consumed + 4
    cv.putText(
        image,
        "green=clickable  orange=empty  blue=active  magenta=UNREAD",
        (panel_x, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.34, _MUTED, 1, cv.LINE_AA,
    )
    text_y += 24

    # --- cogs -------------------------------------------------------------
    # Live parse wins; when the current tick parsed no roster (attack movie
    # blanks the plates), fall back to the sticky last-known roster off the
    # debug snapshot and flag it as memory with a staleness cue. The amber
    # "none parsed" is reserved for "never parsed anything this battle".
    cogs, sticky, sticky_age = _sticky_cog_roster(debug, state)
    # Dim sticky/history rows so live parses are visually distinct from memory.
    cog_col = _MUTED if (historical or sticky) else body_col
    header = f"COGS: {len(cogs)}"
    if sticky:
        header += (
            f"  (last seen {sticky_age:.1f}s ago)"
            if sticky_age is not None
            else "  (last seen)"
        )
    cv.putText(
        image, header, (panel_x, text_y),
        cv.FONT_HERSHEY_SIMPLEX, 0.42,
        cog_col if cogs else _AMBER, 1, cv.LINE_AA,
    )
    text_y += 20
    if not cogs:
        cv.putText(
            image, "  none parsed", (panel_x, text_y),
            cv.FONT_HERSHEY_SIMPLEX, 0.4, _AMBER, 1, cv.LINE_AA,
        )
        text_y += 20
    target = getattr(debug, "chosen_target", None)
    roster = getattr(debug, "roster", None)
    joined_keys = {
        c.key for c in (getattr(roster, "cogs", None) or ())
        if getattr(c, "joined", False)
    }
    for cog in cogs:
        index = getattr(cog, "index", "?")
        aimed = target is not None and target == index
        # Battle UI v2 fills name/department/hp in; under v1 they are all None
        # and the row degrades to the level + health-colour it always showed.
        key = getattr(cog, "roster_key", None)
        text_y = _draw_cog_row(
            image, cog, panel_x, text_y, width - 28,
            colour=(_TEXT if aimed and not historical else cog_col),
            aimed=aimed, joined=key is not None and key in joined_keys,
        )
    if cogs and roster is not None:
        # The two markers are one character each, so they need saying once.
        cv.putText(
            image, "> aimed at (held until it falls)   + joined mid-fight",
            (panel_x, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.34, _MUTED, 1,
            cv.LINE_AA,
        )
        text_y += 18

    # --- v2: the fight's own memory.  None of this exists under v1, and all of
    # it is the answer to a question a watched fight actually raises -- who
    # walked in, who is already down, and whether the bot is mid-identity.
    down = tuple(getattr(roster, "defeated", None) or ()) if roster else ()
    if down:
        for line in _wrap("DOWN: " + ", ".join(
                f"{(c.name or 'a cog')} L{c.level if c.level is not None else '?'}"
                f" ({c.reason})" for c in down), 50):
            cv.putText(
                image, line, (panel_x, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.4,
                (110, 220, 140), 1, cv.LINE_AA,
            )
            text_y += 19
    identifying = getattr(debug, "identifying", None)
    buttons = getattr(debug, "target_buttons", 0) or 0
    notes = []
    if identifying:
        notes.append(f"reading the info panel for {identifying}")
    if buttons:
        notes.append(f"WHICH COG? panel up ({buttons} buttons)")
    for note in notes:
        for line in _wrap(note, 50):
            cv.putText(
                image, line, (panel_x, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.4,
                _AMBER, 1, cv.LINE_AA,
            )
            text_y += 19

    # --- laff / timer / total gags ---------------------------------------
    text_y += 4
    if state is not None:
        laff = getattr(state, "own_laff", None)
        timer = getattr(state, "timer_seconds", None)
        gags = getattr(state, "total_gags", None)
        laff_text = f"{laff[0]}/{laff[1]}" if laff else "-"
        timer_text = f"{timer}s" if timer is not None else "-"
        gags_text = f"{gags[0]}/{gags[1]}" if gags else "-"
        for row in (
            f"laff {laff_text}    timer {timer_text}",
            f"total gags {gags_text}",
        ):
            cv.putText(
                image, row, (panel_x, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.42,
                body_col, 1, cv.LINE_AA,
            )
            text_y += 20


# ---------------------------------------------------------------------------
# The map column's viewport.
#
# The rule is "the viewport fits WHAT IS DRAWN", and it has to be, because the
# two things that can be drawn are three orders of magnitude apart: a street is
# hundreds of units across and an extracted interior is 20-90 (docs/NAVIGATION.md
# "Interiors").  Fitting the hand graph's NODES -- which is all this ever did --
# is right only while the hand graph is what the map shows.  Indoors it is
# wrong twice over: an interior graph is three hand-placed points (doormat, NPC,
# spawn) whose bounding box is a fraction of the room, so the room the model
# actually drew ran off every edge of the panel.  That is the "wayy too zoomed
# in indoors" report.
#
# So: a region present -> fit ``region.bounds``; no region -> fit the graph, as
# before.  There is deliberately NO minimum or maximum world-units-per-pixel.
# A fit-to-bounds viewport is scale-free by construction: whatever the zone
# measures, the whole of it lands in the column.  A units-per-pixel clamp could
# only re-break one end of that range -- a floor re-clips a street, a ceiling
# shrinks a room into a corner for no reason -- and every glyph the map draws on
# top (the toon dot, its heading arrow, the label text) is sized in PIXELS
# already, so nothing needs a world-space scale to stay readable.
# ---------------------------------------------------------------------------

# Slack around a fitted region, as a fraction of its longer span. A pose can sit
# just OUTSIDE the region and still be real -- a door-crossing frame indoors
# reads up to 8 units out (docs/NAVIGATION.md "Measured") -- and the toon dot is
# the one thing on this map that must never be off-panel.
VIEW_PAD_FRACTION = 0.04
VIEW_PAD_MINIMUM = 1.5  # world units, for a room small enough that 4% is nothing

# Map captions sit just UNDER the 38 px status bar render() paints across the
# top of the canvas. The old "MODEL NAV" caption was at y=22, i.e. behind it,
# and had never been visible in a live render.
MAP_CAPTION_Y = 56


def region_bounds(region) -> tuple[float, float, float, float]:
    """``(min_x, min_y, max_x, max_y)`` of a walkable region, duck-typed.

    ``WalkableRegion.bounds`` is the answer whenever there is one. The polygon
    fallback is for the stand-ins the render tests build (and for any region
    shape a future extraction invents): the visualizer must never be the reason
    a dashboard dies, and a map fitted to the polygons it is about to draw is
    the same picture anyway.
    """
    bounds = getattr(region, "bounds", None)
    if bounds is not None and len(tuple(bounds)) == 4:
        x0, y0, x1, y1 = (float(v) for v in bounds)
        if x1 > x0 and y1 > y0:
            return (x0, y0, x1, y1)
    xs: list[float] = []
    ys: list[float] = []
    for poly in getattr(region, "polygons", ()) or ():
        for x, y in poly["exterior"]:
            xs.append(float(x))
            ys.append(float(y))
    if not xs:
        return (0.0, 0.0, 1.0, 1.0)
    return (min(xs), min(ys), max(xs), max(ys))


@dataclass(frozen=True)
class Viewport:
    minimum_x: float
    maximum_y: float
    scale: float
    margin: int

    def transform(self, point: Point) -> tuple[int, int]:
        return (
            round(self.margin + (point[0] - self.minimum_x) * self.scale),
            round(self.margin + (self.maximum_y - point[1]) * self.scale),
        )

    def inverse(self, point: tuple[int, int]) -> Point:
        """Convert a graph-panel pixel back into a world coordinate."""
        return (
            self.minimum_x + (point[0] - self.margin) / self.scale,
            self.maximum_y - (point[1] - self.margin) / self.scale,
        )


class GraphVisualizer:
    def __init__(
        self,
        graph: nx.Graph,
        *,
        width: int = 1840,
        height: int = 720,
        margin: int = 55,
        graph_width: int = 720,
        coordinate_width: int = 400,
        cog_log_width: int = COG_LOG_WIDTH,
    ) -> None:
        self.graph = graph
        self.width = width
        self.height = height
        self.graph_width = graph_width
        self.coordinate_width = coordinate_width
        # The cog log is the rightmost column; the cog / battle panel between
        # the coordinate crop and it shrinks to make room. 0 disables it.
        self.cog_log_width = max(0, cog_log_width)
        self.margin = margin
        # The region the map is currently drawn FOR (model nav), or None (the
        # hand graph).  It decides the viewport AND what the base layer draws,
        # so it is picked up from ``render``'s own argument -- there is no
        # second channel for a caller to forget to keep in step.
        self._region = None
        self._recalculate_viewport()
        self._base = self._draw_base()
        # Cached "base + route corridors" layer. The corridor shading is a
        # full-frame addWeighted plus ~60 fillPolys (2.6 ms of a 7.2 ms render,
        # measured 2026-07-26) and it is IDENTICAL on every tick the toon
        # spends inside one segment -- which is most of them. Keyed on the
        # route object plus the active segment index, and holding a reference
        # to the route so identity comparison stays sound.
        self._route_layer: np.ndarray | None = None
        self._route_layer_key: tuple[object, int | None] = (None, None)

    def _fitted_bounds(self) -> tuple[float, float, float, float]:
        """(min_x, min_y, max_x, max_y) the map column must show.

        The extracted region when there is one, else the hand graph's nodes.
        """
        if self._region is not None:
            x0, y0, x1, y1 = region_bounds(self._region)
            pad = max(VIEW_PAD_MINIMUM,
                      VIEW_PAD_FRACTION * max(x1 - x0, y1 - y0))
            return (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
        positions = [tuple(data["pos"]) for _, data in self.graph.nodes(data=True)]
        if not positions:
            positions = [(0.0, 0.0), (1.0, 1.0)]
        xs = [point[0] for point in positions]
        ys = [point[1] for point in positions]
        return (min(xs), min(ys), max(xs), max(ys))

    def _recalculate_viewport(self) -> None:
        min_x, min_y, max_x, max_y = self._fitted_bounds()
        span_x = max(max_x - min_x, 1.0)
        span_y = max(max_y - min_y, 1.0)
        available_x = self.graph_width - 2 * self.margin
        available_y = self.height - 2 * self.margin
        scale = min(available_x / span_x, available_y / span_y)
        # CENTRED in the column, by widening the fitted box out to the panel's
        # own aspect rather than by carrying an offset -- so ``Viewport`` keeps
        # its four fields and the editor's ``transform``/``inverse`` are
        # untouched.  Punchline Place is 792 x 326 units: anchored top-left it
        # hangs off the top of a 610 px-tall panel with half the column empty.
        min_x -= (available_x / scale - span_x) / 2.0
        max_y += (available_y / scale - span_y) / 2.0
        self.viewport = Viewport(min_x, max_y, scale, self.margin)

    def _map_column(self, image: np.ndarray) -> np.ndarray:
        """A VIEW of the map column, so map drawing clips at its right edge.

        Everything world-space is drawn through this.  A numpy slice is a real
        cv2 output surface (it has a row step and contiguous pixels), and cv2
        clips to it -- which is what keeps a toon standing outside the fitted
        zone from painting a dot across the coordinate-detector panel instead of
        simply falling off the map.
        """
        return image[:, : self.graph_width]

    def _use_region(self, region) -> None:
        """Point the map at ``region`` (model nav) or back at the hand graph.

        Identity, not equality: a region is loaded once per zone and handed to
        every render of that zone, so this is a no-op on all but the first tick
        after a zone change -- exactly like the region shading cache below,
        which it invalidates on the same edge.
        """
        if region is self._region:
            return
        self._region = region
        self._recalculate_viewport()
        self._base = self._draw_base()
        self._route_layer = None
        self._route_layer_key = (None, None)

    def refresh(self, *, recalculate_viewport: bool = False) -> None:
        """Redraw cached graph geometry after an editor mutation."""
        if recalculate_viewport:
            self._recalculate_viewport()
        self._base = self._draw_base()
        # The cached route layer is drawn ON TOP of _base, so a base redraw
        # (graph swap, editor mutation) invalidates it.
        self._route_layer = None
        self._route_layer_key = (None, None)

    def _draw_base(self) -> np.ndarray:
        image = np.full((self.height, self.width, 3), (30, 32, 38), np.uint8)
        if self._region is not None:
            # MODEL NAV: the map is the extracted world and nothing else.  The
            # hand graph's nodes, edges, junction squares and building labels
            # are deliberately NOT drawn over it -- they are a second, older
            # opinion about the same street, they disagree with the model by up
            # to 7 units where both know a door (CLAUDE.md, door names), and on
            # Silly Street their 43 building captions cover the region the map
            # exists to show.  ``self.graph`` is still assigned and still used
            # (the editor, node lookup, the graph-mode fallback below); it is
            # only the DRAWING that stops.
            return image
        return self._draw_hand_graph(image)

    def _draw_hand_graph(self, image: np.ndarray) -> np.ndarray:
        """graphs.json as nodes + edges: the map for a zone with no model.

        Reached in exactly three situations, and each of them is one where this
        IS what is being driven or edited: ``--nav graph``, a leg whose zone
        ``tools/extract_world`` has never covered (the per-leg fallback), and
        Graph Studio / navigate_street / navigate_ttc, whose whole subject is
        this graph.  Captioned, so a fallback leg is never mistaken for the
        model -- the alternative to drawing it is a blank map.
        """
        column = self._map_column(image)
        for left, right in self.graph.edges:
            cv.line(
                image,
                self.viewport.transform(tuple(self.graph.nodes[left]["pos"])),
                self.viewport.transform(tuple(self.graph.nodes[right]["pos"])),
                (95, 100, 110),
                2,
                cv.LINE_AA,
            )
        for node, data in self.graph.nodes(data=True):
            point = self.viewport.transform(tuple(data["pos"]))
            label = data.get("label")
            node_type = data.get("type", "waypoint")
            avoid = data.get("avoid", False)
            if avoid:
                colour = (70, 70, 235)
            elif node_type == "tunnel":
                colour = (235, 200, 60)
            elif node_type == "door":
                colour = (90, 210, 90)
            else:
                colour = (185, 190, 200)

            if node_type == "door":
                cv.rectangle(
                    column,
                    (point[0] - 5, point[1] - 5),
                    (point[0] + 5, point[1] + 5),
                    colour,
                    -1,
                    cv.LINE_AA,
                )
            elif node_type == "tunnel":
                corners = np.array(
                    [
                        [point[0], point[1] - 7],
                        [point[0] - 6, point[1] + 5],
                        [point[0] + 6, point[1] + 5],
                    ]
                )
                cv.fillPoly(column, [corners], colour, cv.LINE_AA)
            else:
                cv.circle(
                    column, point, 5 if label else 3, colour, -1, cv.LINE_AA
                )
            if avoid:
                cv.line(
                    column,
                    (point[0] - 7, point[1] - 7),
                    (point[0] + 7, point[1] + 7),
                    (70, 70, 235),
                    2,
                    cv.LINE_AA,
                )
                cv.line(
                    column,
                    (point[0] - 7, point[1] + 7),
                    (point[0] + 7, point[1] - 7),
                    (70, 70, 235),
                    2,
                    cv.LINE_AA,
                )

            text = label or data.get("building")
            if text:
                cv.putText(
                    column,
                    str(text),
                    (point[0] + 7, point[1] - 7),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (225, 225, 230),
                    1,
                    cv.LINE_AA,
                )
        cv.putText(image, "HAND GRAPH (graphs.json) - no model region for this leg",
                   (self.margin, MAP_CAPTION_Y), cv.FONT_HERSHEY_SIMPLEX, 0.5,
                   (150, 158, 170), 1, cv.LINE_AA)
        self._draw_scale_bar(image)
        return image

    # "Nice" scale-bar lengths in world units. The map now spans three orders
    # of magnitude (a 15-unit room to a 700-unit street), so a bar is the only
    # thing on the panel that says which one you are looking at.
    _SCALE_STEPS = (1, 2, 5, 10, 20, 50, 100, 200, 500)

    def _draw_scale_bar(self, image: np.ndarray) -> None:
        scale = self.viewport.scale
        units = next(
            (step for step in self._SCALE_STEPS if step * scale >= 70.0),
            self._SCALE_STEPS[-1],
        )
        length = max(8, round(units * scale))
        x0, y0 = self.margin, self.height - 46
        cv.line(image, (x0, y0), (x0 + length, y0), (150, 158, 170), 2)
        for x in (x0, x0 + length):
            cv.line(image, (x, y0 - 4), (x, y0 + 4), (150, 158, 170), 2)
        cv.putText(image, f"{units} units", (x0, y0 - 8),
                   cv.FONT_HERSHEY_SIMPLEX, 0.4, (150, 158, 170), 1, cv.LINE_AA)

    def _shaded_base(
        self, route: Route | None, command: ControlCommand | None,
        region=None, field_route=None,
    ) -> np.ndarray:
        """A fresh canvas with the route's corridor shading already on it.

        The shading is the most expensive thing in a render (a full-frame
        ``addWeighted`` plus one ``fillPoly`` per corridor: 2.6 ms of 7.2 ms,
        measured 2026-07-26) and it depends only on the route and which segment
        is active -- neither of which changes on the great majority of ticks.
        So it is drawn once into a cached layer and copied thereafter, which is
        the same cost as the ``_base.copy()`` a render needed anyway.
        """
        # Which map this is -- model or hand graph -- is decided HERE, off the
        # region the caller passed, because that is the same object the leg is
        # actually being driven on.  It sets the viewport and the base layer
        # together; a zone change is one rebuild, on the same edge the shading
        # cache already turns over.
        self._use_region(region)
        if region is not None:
            # Model nav: the walkable region replaces the corridor shading.
            # Cached on the region OBJECT (identity), which is loaded once per
            # zone, so the expensive fillPoly runs on a zone change and never
            # on an ordinary tick.  The field's traced line is cheap and is
            # drawn on top of the cached layer every tick, because it moves.
            if self._route_layer is None or self._route_layer_key[0] is not region:
                layer = self._base.copy()
                self._draw_walkable_region(layer, region)
                self._route_layer = layer
                self._route_layer_key = (region, None)
            image = self._route_layer.copy()
            if field_route and len(field_route) >= 2:
                pts = np.array([self.viewport.transform(tuple(p))
                                for p in field_route], dtype=np.int32)
                cv.polylines(self._map_column(image), [pts], False,
                             (90, 230, 255), 2, cv.LINE_AA)
            return image
        if route is None:
            return self._base.copy()
        active_segment = command.segment_index if command is not None else None
        cached_route, cached_segment = self._route_layer_key
        # IDENTITY, not ==: Route is a frozen dataclass whose first field is the
        # networkx graph, so == would compare whole graphs every tick.
        if (
            self._route_layer is None
            or cached_route is not route
            or cached_segment != active_segment
        ):
            layer = self._base.copy()
            self._draw_route_areas(layer, route, active_segment)
            self._route_layer = layer
            self._route_layer_key = (route, active_segment)
        return self._route_layer.copy()

    def _draw_walkable_region(self, image, region, field_route=None) -> None:
        """Shade the zone's real walkable area, and the field's line through it.

        This is the model navigator's answer to ``_draw_route_areas``: there
        are no corridor rectangles to shade because there is no corridor --
        the toon may use any of the blue.  Drawn once and cached like the
        route layer, since the region never changes within a zone.
        """
        column = self._map_column(image)
        overlay = column.copy()
        for poly in getattr(region, "polygons", ()):
            exterior = np.array([self.viewport.transform(tuple(p))
                                 for p in poly["exterior"]], dtype=np.int32)
            if len(exterior) >= 3:
                cv.fillPoly(overlay, [exterior], (150, 95, 45), cv.LINE_AA)
            for hole in poly.get("holes", ()):
                px = np.array([self.viewport.transform(tuple(p))
                               for p in hole], dtype=np.int32)
                if len(px) >= 3:
                    cv.fillPoly(overlay, [px], (30, 30, 30), cv.LINE_AA)
        # The blend is over the MAP COLUMN only. It is the most expensive thing
        # in the layer and 60% of the canvas is panels that can never carry a
        # walkable polygon; ``dst=`` cannot take the non-contiguous view, so the
        # blended block is written back into it.
        column[:] = cv.addWeighted(overlay, 0.55, column, 0.45, 0.0)

        for poly in getattr(region, "polygons", ()):
            exterior = np.array([self.viewport.transform(tuple(p))
                                 for p in poly["exterior"]], dtype=np.int32)
            if len(exterior) >= 3:
                cv.polylines(column, [exterior], True, (235, 170, 90), 2, cv.LINE_AA)

        for door in getattr(region, "doors", ()):
            cv.circle(column, self.viewport.transform(door.approach), 3,
                      (60, 165, 235), -1, cv.LINE_AA)
        for tunnel in getattr(region, "tunnels", ()):
            cv.drawMarker(column, self.viewport.transform(tunnel.approach),
                          (200, 200, 60), cv.MARKER_SQUARE, 9, 2, cv.LINE_AA)
        self._draw_region_labels(column, region)

        if field_route and len(field_route) >= 2:
            pts = np.array([self.viewport.transform(tuple(p))
                            for p in field_route], dtype=np.int32)
            cv.polylines(column, [pts], False, (90, 230, 255), 2, cv.LINE_AA)

        # Say which navigator drew this, and at what zoom.  Without the first
        # the two modes are only distinguishable by a shading colour, and a leg
        # that quietly fell back to the graph planner looks identical to one
        # that never tried; without the second there is no way to tell a room
        # from a street, now that both are fitted to the same panel.
        x0, y0, x1, y1 = region_bounds(region)
        key = getattr(region, "key", "?")
        kind = getattr(region, "kind", "") or "zone"
        cv.putText(image,
                   f"MODEL NAV - {key} ({kind})  {x1 - x0:.0f} x {y1 - y0:.0f} units"
                   f"  {self.viewport.scale:.1f} px/unit",
                   (self.margin, MAP_CAPTION_Y), cv.FONT_HERSHEY_SIMPLEX, 0.5,
                   (235, 170, 90), 1, cv.LINE_AA)
        self._draw_scale_bar(image)

    # An interior's steering targets are NAMED points, not doors -- ``exit`` /
    # ``npc`` / ``expected-spawn``, derived from the shipped model's own origins
    # (docs/NAVIGATION.md "The three labelled points").  They are the whole
    # content of an indoor map besides the walls, so they are drawn AND
    # captioned; a street's ``labels`` is empty and this is a no-op there.
    _LABEL_COLOURS = {
        "npc": (176, 0, 176),
        "exit": (0, 112, 224),
        "expected-spawn": (208, 112, 0),
    }

    def _draw_region_labels(self, column: np.ndarray, region) -> None:
        for name, point in sorted(getattr(region, "labels", {}).items()):
            colour = self._LABEL_COLOURS.get(name, (200, 200, 200))
            centre = self.viewport.transform(tuple(point))
            cv.circle(column, centre, 6, colour, -1, cv.LINE_AA)
            cv.circle(column, centre, 6, (240, 242, 246), 1, cv.LINE_AA)
            # Outlined, because the label sits on the shaded region and a thin
            # glyph on that blue is barely there.
            for text_colour, weight in ((_BLACK, 3), ((240, 242, 246), 1)):
                cv.putText(column, str(name), (centre[0] + 9, centre[1] - 8),
                           cv.FONT_HERSHEY_SIMPLEX, 0.45, text_colour, weight,
                           cv.LINE_AA)

    def _draw_route_areas(
        self,
        image: np.ndarray,
        route: Route,
        active_segment: int | None,
    ) -> None:
        """Shade edge rectangles and outline square junction areas."""
        overlay = image.copy()
        for index, area in enumerate(route.corridors):
            length = area.length
            if length <= 0.0:
                continue
            dx = (area.end[0] - area.start[0]) / length
            dy = (area.end[1] - area.start[1]) / length
            nx_, ny = -dy, dx
            polygon = np.array(
                [
                    self.viewport.transform(
                        (
                            area.start[0] + nx_ * area.left_width,
                            area.start[1] + ny * area.left_width,
                        )
                    ),
                    self.viewport.transform(
                        (
                            area.end[0] + nx_ * area.left_width,
                            area.end[1] + ny * area.left_width,
                        )
                    ),
                    self.viewport.transform(
                        (
                            area.end[0] - nx_ * area.right_width,
                            area.end[1] - ny * area.right_width,
                        )
                    ),
                    self.viewport.transform(
                        (
                            area.start[0] - nx_ * area.right_width,
                            area.start[1] - ny * area.right_width,
                        )
                    ),
                ],
                dtype=np.int32,
            )
            colour = (45, 115, 130) if index == active_segment else (45, 85, 55)
            cv.fillPoly(overlay, [polygon], colour, cv.LINE_AA)
        cv.addWeighted(overlay, 0.28, image, 0.72, 0.0, dst=image)

        for node_area in route.node_areas:
            cx, cy = node_area.center
            half = node_area.half_size
            top_left = self.viewport.transform((cx - half, cy + half))
            bottom_right = self.viewport.transform((cx + half, cy - half))
            cv.rectangle(
                image,
                top_left,
                bottom_right,
                (75, 115, 85),
                1,
                cv.LINE_AA,
            )

    @staticmethod
    def _format_coordinate(coordinate: dict[str, float] | None) -> str:
        if not coordinate:
            return "—"
        return "  ".join(
            f"{key}={coordinate[key]:.3f}"
            for key in ("x", "y", "z", "h")
            if key in coordinate
        )

    # The coordinate panel's ROI is whatever the detector locked onto, and it is
    # NOT a constant: the F1 readout is a thought bubble over the toon's head, so
    # a camera that brings the toon closer -- standing on the fishing dock does
    # exactly that -- grows it.  Measured live 2026-08-04: 126x97 driving, then
    # 171x169 on the dock.  At a hardcoded 2x that is a 338 px preview, and two
    # of them stacked do not fit a 720 px canvas, so the blit ran off the bottom
    # and numpy refused the assignment -- killing the whole run from the
    # DASHBOARD, three ticks into the first cast (FM-51).
    #
    # Both halves of that are fixed here and both are needed.  The scale now
    # fits the vertical budget as well as the width (the old cap was on width
    # ALONE, which is why only a tall panel could trip it), and the blit itself
    # clips: a view is a view, and no geometry the game invents next may take
    # the run down with it.
    PREVIEW_MAX_WIDTH = 360
    # py=72, two previews, the caption between them (29) and below (19), and
    # five 20 px text rows.
    PREVIEW_CHROME_HEIGHT = 72 + 29 + 19 + 5 * 20

    def _preview_size(self, width: int, height: int) -> tuple[int, int]:
        """Preview scale that fits the panel column AND the canvas height.

        2x when it fits, which is every ordinary panel -- 126x97 doubles to
        252x194, inside both bounds -- so this changes nothing about the
        familiar render.  Aspect is preserved on the way down; a preview
        squashed in one axis is a debug view that lies about the glyph shapes
        it exists to show.
        """
        budget_height = max(1, (self.height - self.PREVIEW_CHROME_HEIGHT) // 2)
        scale = min(
            2.0,
            self.PREVIEW_MAX_WIDTH / max(1, width),
            budget_height / max(1, height),
        )
        return (max(1, round(width * scale)), max(1, round(height * scale)))

    @staticmethod
    def _blit(image: np.ndarray, patch: np.ndarray, x: int, y: int) -> None:
        """Paste `patch` at (x, y), clipped to `image` instead of raising."""
        if y >= image.shape[0] or x >= image.shape[1]:
            return
        top, left = max(0, y), max(0, x)
        rows = min(image.shape[0] - top, patch.shape[0] - (top - y))
        cols = min(image.shape[1] - left, patch.shape[1] - (left - x))
        if rows <= 0 or cols <= 0:
            return
        image[top : top + rows, left : left + cols] = patch[
            top - y : top - y + rows, left - x : left - x + cols
        ]

    def _draw_coordinate_debug(
        self,
        image: np.ndarray,
        *,
        frame: np.ndarray | None,
        result: DetectionResult | None,
        raw_coordinate: dict[str, float] | None,
        smoothed_coordinate: dict[str, float] | None,
        key_state: dict[str, bool] | None,
        loop_ms: float | None,
    ) -> None:
        panel_x = self.graph_width + 14
        cv.line(
            image,
            (self.graph_width, 38),
            (self.graph_width, self.height),
            (80, 84, 94),
            1,
        )
        cv.putText(
            image,
            "COORDINATE DETECTOR",
            (panel_x, 61),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 238, 242),
            1,
            cv.LINE_AA,
        )
        if frame is None or result is None or result.roi is None:
            cv.putText(
                image,
                "Waiting for a captured coordinate panel...",
                (panel_x, 91),
                cv.FONT_HERSHEY_SIMPLEX,
                0.42,
                (130, 140, 155),
                1,
                cv.LINE_AA,
            )
            return

        x1, y1, x2, y2 = result.roi
        crop = frame[y1:y2, x1:x2].copy()
        if crop.size == 0:
            return
        for match in result.glyphs:
            x, y, w, h = match.bbox
            local_start = (x - x1, y - y1)
            local_end = (x - x1 + w, y - y1 + h)
            colour = (40, 220, 80) if match.score >= 0.75 else (40, 80, 245)
            cv.rectangle(crop, local_start, local_end, colour, 1)
            cv.putText(
                crop,
                match.character,
                (local_start[0], max(8, local_start[1] - 1)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.32,
                colour,
                1,
                cv.LINE_AA,
            )
        for baseline in result.baselines:
            local_y = baseline - y1
            cv.line(crop, (0, local_y), (crop.shape[1] - 1, local_y), (255, 180, 0), 1)
        for x, y, w, h in result.decimal_anchors:
            cv.rectangle(
                crop,
                (x - x1 - 2, y - y1 - 2),
                (x - x1 + w + 2, y - y1 + h + 2),
                (255, 0, 255),
                1,
            )

        panel_right = self.graph_width + self.coordinate_width
        preview_size = self._preview_size(crop.shape[1], crop.shape[0])
        crop_preview = cv.resize(crop, preview_size, interpolation=cv.INTER_NEAREST)
        px = panel_x + (panel_right - panel_x - preview_size[0]) // 2
        py = 72
        self._blit(image, crop_preview, px, py)
        cv.putText(
            image,
            "live crop  |  green=digit  magenta=decimal  blue=baseline",
            (panel_x, py + preview_size[1] + 17),
            cv.FONT_HERSHEY_SIMPLEX,
            0.34,
            (170, 178, 190),
            1,
            cv.LINE_AA,
        )

        mask = result.threshold_mask
        mask_bottom = py + preview_size[1] + 29
        if mask is not None:
            mask_preview = cv.resize(mask, preview_size, interpolation=cv.INTER_NEAREST)
            mask_preview = cv.cvtColor(mask_preview, cv.COLOR_GRAY2BGR)
            self._blit(image, mask_preview, px, mask_bottom)

        text_y = mask_bottom + preview_size[1] + 19
        keys = key_state or {}
        rows = (
            f"OCR:    {self._format_coordinate(raw_coordinate)}",
            f"smooth: {self._format_coordinate(smoothed_coordinate)}",
            f"lines:  {' | '.join(result.lines) if result.lines else '—'}",
            f"confidence={result.confidence:.3f}  loop={loop_ms:.1f} ms"
            if loop_ms is not None
            else f"confidence={result.confidence:.3f}",
            "keys: "
            + " ".join(
                f"{key.upper()}={'DOWN' if keys.get(key) else 'up'}"
                for key in ("up", "left", "right")
            ),
        )
        for row in rows:
            cv.putText(
                image,
                row,
                (panel_x, text_y),
                cv.FONT_HERSHEY_SIMPLEX,
                0.39,
                (225, 228, 234),
                1,
                cv.LINE_AA,
            )
            text_y += 20

    @staticmethod
    def _threat_colour(threat: float) -> tuple[int, int, int]:
        """Green for negligible threat, shading to red as it approaches 1."""
        weight = min(1.0, max(0.0, threat))
        return (0, round(220 * (1.0 - weight)), round(60 + 175 * weight))

    @staticmethod
    def _dashed_rectangle(
        image: np.ndarray,
        top_left: tuple[int, int],
        bottom_right: tuple[int, int],
        colour: tuple[int, int, int],
        thickness: int = 2,
        dash: int = 6,
    ) -> None:
        """Dashed box for ghost threats (retained memory, not a detection)."""
        x0, y0 = top_left
        x1, y1 = bottom_right
        for x in range(x0, x1, dash * 2):
            cv.line(image, (x, y0), (min(x + dash, x1), y0), colour, thickness)
            cv.line(image, (x, y1), (min(x + dash, x1), y1), colour, thickness)
        for y in range(y0, y1, dash * 2):
            cv.line(image, (x0, y), (x0, min(y + dash, y1)), colour, thickness)
            cv.line(image, (x1, y), (x1, min(y + dash, y1)), colour, thickness)

    def _draw_gap_strip(
        self,
        image: np.ndarray,
        state: AvoidanceState,
        x: int,
        y: int,
        width: int,
    ) -> int:
        return draw_gap_strip(
            image,
            gaps=getattr(state, "gaps", ()),
            target_bearing=getattr(state, "target_bearing", 0.0),
            hold_turn=getattr(state, "hold_turn", False),
            x=x,
            y=y,
            width=width,
        )

    def _draw_cog_debug(
        self,
        image: np.ndarray,
        *,
        frame: np.ndarray | None,
        state: AvoidanceState | None,
        inference_ms: float | None,
        mode: str,
    ) -> None:
        panel_left = self.graph_width + self.coordinate_width
        panel_right = self.width - self.cog_log_width
        panel_x = panel_left + 14
        cv.line(
            image,
            (panel_left, 38),
            (panel_left, self.height),
            (80, 84, 94),
            1,
        )
        cv.putText(
            image,
            "COG DETECTOR",
            (panel_x, 61),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 238, 242),
            1,
            cv.LINE_AA,
        )
        if frame is None or state is None:
            message = (
                "Cog detection is off."
                if mode == "OFF"
                else "Waiting for detections..."
            )
            cv.putText(
                image,
                message,
                (panel_x, 91),
                cv.FONT_HERSHEY_SIMPLEX,
                0.42,
                (130, 140, 155),
                1,
                cv.LINE_AA,
            )
            return

        available_width = panel_right - panel_left - 28
        # Leave room below the thumbnail for the gap strip + four status rows.
        available_height = self.height - 72 - 132
        scale = min(
            available_width / frame.shape[1], available_height / frame.shape[0]
        )
        thumb_width = max(1, round(frame.shape[1] * scale))
        thumb_height = max(1, round(frame.shape[0] * scale))
        # INTER_LINEAR, not INTER_AREA: this is a barely-downscaled debug
        # thumbnail (800x600 -> ~688x516) where INTER_AREA costs 1.00 ms and
        # INTER_LINEAR 0.34 ms for a mean absolute pixel difference of 0.36.
        thumb = cv.resize(
            frame, (thumb_width, thumb_height), interpolation=cv.INTER_LINEAR
        )
        for item in state.threats:
            x0, y0, x1, y1 = (round(value * scale) for value in item.box)
            if item.blocking:
                colour = (0, 0, 255)
                label = f"DANGER {item.threat:.2f}"
            else:
                colour = self._threat_colour(item.threat)
                label = f"{item.threat:.2f}"
            if getattr(item, "ghost", False):
                # Ghost threats (retained memory of a vanished detection):
                # dimmed, dashed, and labelled so they read as assumptions.
                colour = tuple(channel // 2 for channel in colour)
                label = f"GHOST {label}"
                self._dashed_rectangle(thumb, (x0, y0), (x1, y1), colour, 2)
            else:
                cv.rectangle(thumb, (x0, y0), (x1, y1), colour, 3)
            cv.putText(
                thumb,
                label,
                (x0, max(11, y0 - 3)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.42,
                colour,
                1,
                cv.LINE_AA,
            )
            # Who the classifier says this is, stacked above the threat number
            # and in its own colour so identity is never confused with threat.
            # Absent when nothing has been read yet or the classifier abstained
            # -- silence is the honest rendering of "we do not know".
            identity = cog_identity_label(item)
            if identity:
                origin = (x0, max(11, y0 - 17))
                # Outlined: this text lands on the game frame, which is bright
                # cartoon sky as often as not, and an un-outlined thin glyph
                # simply disappears there.
                for colour_, weight in ((_BLACK, 3), (_LOG_NAMED, 1)):
                    cv.putText(
                        thumb,
                        identity,
                        origin,
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        colour_,
                        weight,
                        cv.LINE_AA,
                    )

        if state.blocked:
            cv.putText(
                thumb,
                "FORWARD BLOCKED",
                (thumb_width // 2 - 105, 26),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv.LINE_AA,
            )
        if state.engaged and state.heading_bias != 0.0:
            # Positive bias steers left; arrow shows the commanded escape
            # direction, length saturating at a 45-degree bias (the gap
            # planner's bias is unclamped, so cap the display only).
            arrow_y = thumb_height - 22
            center_x = thumb_width // 2
            extent = round((thumb_width // 3) * min(1.0, abs(state.heading_bias) / 45.0))
            tip_x = center_x - extent if state.heading_bias > 0 else center_x + extent
            cv.arrowedLine(
                thumb,
                (center_x, arrow_y),
                (tip_x, arrow_y),
                (0, 165, 255),
                3,
                cv.LINE_AA,
                tipLength=0.3,
            )
            side = "LEFT" if state.heading_bias > 0 else "RIGHT"
            cv.putText(
                thumb,
                f"steer {side} {abs(state.heading_bias):.0f} deg",
                (center_x - 70, arrow_y - 10),
                cv.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                1,
                cv.LINE_AA,
            )
        py = 72
        image[py : py + thumb_height, panel_x : panel_x + thumb_width] = thumb

        strip_height = self._draw_gap_strip(
            image, state, panel_x, py + thumb_height + 6, thumb_width
        )
        text_y = py + thumb_height + strip_height + 21
        if state.blocked:
            forward_text = "BLOCKED"
        elif state.engaged:
            forward_text = "biased"
        else:
            forward_text = "clear"
        rows = (
            f"mode: {mode}   yolo: "
            + (f"{inference_ms:.1f} ms" if inference_ms is not None else "—"),
            f"tags: {len(state.threats)}   threat: {state.total_threat:.2f}",
            f"bias: {state.heading_bias:+.1f} deg   raw: {state.raw_bias:+.1f} deg",
            f"forward: {forward_text}   avoiding: "
            + ("YES" if state.engaged else "no"),
        )
        for row in rows:
            cv.putText(
                image,
                row,
                (panel_x, text_y),
                cv.FONT_HERSHEY_SIMPLEX,
                0.39,
                (225, 228, 234),
                1,
                cv.LINE_AA,
            )
            text_y += 20

    def render(
        self,
        *,
        route: Route | None = None,
        region=None,
        field_route=None,
        position: Point | None = None,
        game_heading: float | None = None,
        command: ControlCommand | None = None,
        status: str = "WAITING FOR COORDINATES",
        coordinate_frame: np.ndarray | None = None,
        coordinate_result: DetectionResult | None = None,
        raw_coordinate: dict[str, float] | None = None,
        smoothed_coordinate: dict[str, float] | None = None,
        key_state: dict[str, bool] | None = None,
        loop_ms: float | None = None,
        cog_frame: np.ndarray | None = None,
        cog_state: AvoidanceState | None = None,
        cog_inference_ms: float | None = None,
        cog_mode: str = "OFF",
        cog_sightings=(),
        cog_classify_ms: float | None = None,
        cog_classify_count: int | None = None,
        cog_classify_enabled: bool = True,
        bot_status=None,
        resolved_text: str | None = None,
        homing_text: str | None = None,
        door_target: str | None = None,
        task_phase: str | None = None,
        battle_active: bool = False,
        battle_summary: str | None = None,
        battle_debug=None,
        battle_dry_run: bool = False,
    ) -> np.ndarray:
        image = self._shaded_base(route, command, region, field_route)
        # Everything world-space goes through the clipped column view: the toon
        # can legitimately stand outside the fitted zone (a door-crossing frame,
        # an off-region pose) and a dot drawn at that pixel would otherwise land
        # in the coordinate-detector panel.
        column = self._map_column(image)
        # A model-nav leg draws the FIELD's line, never the graph planner's
        # polyline -- see _draw_base.  ``drive.route`` is None on such a leg
        # anyway; this is the belt to that braces, so no hand-graph route can
        # appear on top of a model map.
        if route is not None and region is None:
            transformed = [self.viewport.transform(point) for point in route.points]
            for index, (start, end) in enumerate(zip(transformed, transformed[1:])):
                active = command is not None and index == command.segment_index
                cv.line(
                    column,
                    start,
                    end,
                    (20, 220, 255) if active else (40, 190, 80),
                    5 if active else 3,
                    cv.LINE_AA,
                )
            cv.circle(column, transformed[0], 7, (255, 190, 30), -1, cv.LINE_AA)
            cv.circle(column, transformed[-1], 9, (40, 40, 245), 2, cv.LINE_AA)

        if command is not None:
            lookahead = self.viewport.transform(command.lookahead_point)
            cv.circle(column, lookahead, 7, (0, 165, 255), 2, cv.LINE_AA)
            if position is not None:
                cv.line(
                    column,
                    self.viewport.transform(position),
                    lookahead,
                    (0, 120, 180),
                    1,
                    cv.LINE_AA,
                )

        if position is not None:
            center = self.viewport.transform(position)
            cv.circle(column, center, 7, (255, 110, 50), -1, cv.LINE_AA)
            if game_heading is not None:
                angle = radians(game_heading_to_math(game_heading))
                tip = (
                    round(center[0] + 24 * cos(angle)),
                    round(center[1] - 24 * sin(angle)),
                )
                cv.arrowedLine(
                    column,
                    center,
                    tip,
                    (255, 210, 80),
                    3,
                    cv.LINE_AA,
                    tipLength=0.35,
                )

        cv.rectangle(image, (0, 0), (self.width, 38), (15, 17, 21), -1)
        detail = status
        if command is not None:
            detail += (
                f" | remaining {command.distance_to_target:.1f}"
                f" | turn {command.heading_error:+.1f} deg"
            )
        cv.putText(
            image,
            detail,
            (14, 25),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 238, 242),
            1,
            cv.LINE_AA,
        )
        self._draw_coordinate_debug(
            image,
            frame=coordinate_frame,
            result=coordinate_result,
            raw_coordinate=raw_coordinate,
            smoothed_coordinate=smoothed_coordinate,
            key_state=key_state,
            loop_ms=loop_ms,
        )
        if battle_active:
            # The cog pipeline is paused during a fight, so its live thumbnail
            # would freeze; swap in the battle readout over the same slot.
            panel_left = self.graph_width + self.coordinate_width
            draw_battle_panel(
                image,
                x=panel_left,
                y=38,
                width=self.width - self.cog_log_width - panel_left,
                height=self.height - 38,
                summary=battle_summary,
                debug=battle_debug,
                dry_run=battle_dry_run,
            )
        else:
            self._draw_cog_debug(
                image,
                frame=cog_frame,
                state=cog_state,
                inference_ms=cog_inference_ms,
                mode=cog_mode,
            )
        # Drawn in BOTH branches on purpose: mid-fight, "which cogs did I walk
        # into" is exactly what the log is for, and the cog thumbnail it would
        # otherwise sit beside is the thing that has gone stale, not this.
        if self.cog_log_width:
            draw_cog_log_panel(
                image,
                x=self.width - self.cog_log_width,
                y=38,
                width=self.cog_log_width,
                height=self.height - 38,
                sightings=cog_sightings,
                classify_ms=cog_classify_ms,
                classify_count=cog_classify_count,
                enabled=cog_classify_enabled,
            )
        if bot_status is not None:
            draw_status_panel(
                image,
                status=bot_status,
                resolved_text=resolved_text,
                homing_text=homing_text,
                door_target=door_target,
                task_phase=task_phase,
            )
        return image

    @property
    def start_button_rect(self) -> tuple[int, int, int, int]:
        """Button hit-box in rendered-image pixels (fixed panel geometry)."""
        return start_button_rect()
