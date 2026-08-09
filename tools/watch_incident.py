"""Watch what the bot and the game did around a moment in a recording.

This is `replay_recording.py --view` for an AI agent instead of a human: an
agent pays real tokens per image, so the deliverable is NOT video and NOT a
folder of hundreds of annotated stills. It is a *small* number of montage
"filmstrip" sheets with the bot's beliefs burned into every cell, plus one
markdown digest — the whole incident understandable in about three file
Reads.

Three modes:

``--list`` (default)
    A numbered incident timeline. Taken from ``events.jsonl`` when the
    recording has one; SYNTHESIZED from telemetry when it does not (mission
    state changes, status-string changes, coordinate-lost runs, battle
    enter/exit, telemetry gaps, first/last tick). The fallback is what makes
    this tool useful on every recording that already exists.

``--incident N`` / ``--around-ms T``
    Render that window to ``<recording>/watch/<id>/``: ``sheet_<k>.jpg``
    montages plus ``summary.md``. Nothing is ever written outside ``watch/``
    — the raw ``rec_*.png`` frames feed ``--rerun`` and detector retraining.

``--storyboard``
    Sheet the WHOLE run, evenly, to ``watch/storyboard/``: ``run.md`` plus
    one filmstrip sheet per ~minute of run. This exists because the worst
    behaviour problems are exactly the ones that fire NO anomaly — a toon
    looping near a crate, or pressing into a fence the model calls walkable,
    is DRIVING with coordinates locked the whole time, so ``--list`` never
    points at it. Observing the run, not just its failures, is the point.
    Each cell pairs the game frame with a MAP panel: the extracted walkable
    region, the recorded route and goal, and a trail of the last ~20 s of
    poses — so a loop is a visible circle and a belief-vs-world mismatch is
    the frame and the map disagreeing side by side. ``--map`` adds the same
    panel to an incident window; ``--no-map`` strips it from a storyboard.

Three facts shape the implementation:

* **Frames are not uniformly spaced, and telemetry NAMES more of them than
  exist.** Flight recordings keyframe at ~1 fps and go dense only inside
  pinned windows, but a frame name is issued for every captured frame —
  the ring drops the rest before they reach disk — and even a full 15 fps
  recording drops frames when the writer queue fills. So the frame pool is
  the DIRECTORY LISTING, not the telemetry, and a cell is never "the frame
  at time T": it is the frame NEAREST T, the sampler working in ideal times
  that it then snaps onto whatever exists. A window with no frames at all
  falls back to the nearest frames in the recording and says so.
* **An event's ``frame`` is a hint.** The recorder stamps the most recent
  saved frame at emit time, not the nearest in either direction, so display
  frames are always chosen by ``t_ms``.
* **The event file is not in time order.** A ``refusal`` is coalesced and
  written when its burst ENDS while carrying the burst's start as its
  ``t_ms``; ``load_events`` sorts, or index N would not be the Nth thing
  that happened. ``refusal`` and ``pin`` are also stretches rather than
  moments, so their incidents carry ``last_t_ms`` as an end and the render
  window hangs its padding off that.
* **The event vocabulary is OPEN.** ``events.jsonl`` kinds get bespoke
  one-line summaries where the shape is known and a generic ``key=value``
  rendering where it is not, and every known kind degrades to the generic
  renderer when its expected keys are missing. An unknown kind must never
  be a crash or a blank line.
* **The plan is pure.** ``plan_window`` returns cells and caption lines with
  no cv2 and no disk, so caption content and sampling are unit-testable;
  rendering only turns that plan into pixels.
* **The GAP between two cells can hide the whole story**, and a sheet is
  silent about it by construction: cells sample every ~10 s. ``annotate_gaps``
  is the post-pass that speaks for those stretches — the telemetry ticks
  nobody sheeted plus every recorded frame between the two cells, classified
  ``black``/``void``/``world`` — and it gives each cell one line about the
  gap BEFORE it, ``!!`` when it is worth zooming. It runs AFTER
  ``plan_window`` precisely so the plan keeps its purity, and ``scan_gap``
  keeps the judgement itself pure by taking already-classified frames.
  **An anomaly may not buy its own alibi**: a black screen is excused by the
  transition that was SUPPOSED to cause it (a tunnel, a door, a battle) and
  never by the recovery it triggered, or a void would be explained away by
  the reset it provoked. ``GAP_SCENE_EXPECTED_STATES`` is that distinction.

Examples:
  python watch_incident.py recordings/20260802-223651 --list
  python watch_incident.py recordings/20260802-223651 --incident 7
  python watch_incident.py recordings/20260802-223651 --around-ms 121327500 --span 12
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from tools.replay_recording import (
    load_manifest,
    load_telemetry,
    panel_roi_in_frame,
)

# Sheet geometry. 3x4 at 1280 px wide puts a 800x600 game frame in a ~420 px
# cell, which is small but readable, and keeps a full sheet inside the image
# budget an agent Read costs.
DEFAULT_COLS = 3
DEFAULT_ROWS = 4
DEFAULT_SHEET_WIDTH = 1280
DEFAULT_MAX_SHEETS = 3

DEFAULT_PRE_S = 10.0
DEFAULT_POST_S = 10.0
DEFAULT_SPAN_S = 20.0

# Storyboard geometry. Fewer, larger cells than an incident sheet: each cell
# carries a frame AND a map panel, and a 3-across cell leaves both too small
# to read. One cell per CELL_S of run; the sheet cap keeps a long run inside
# an image budget an agent can actually spend, and stretching the spacing to
# fit is REPORTED (run.md and stdout), never silent.
STORYBOARD_COLS = 2
STORYBOARD_ROWS = 3
STORYBOARD_MAX_SHEETS = 12
DEFAULT_CELL_S = 10.0

# Map panel. The span is the world-units across the panel's smaller side:
# 90 units at a ~250 px panel is ~2.8 px/unit, which makes the follower's
# ordinary +/-15-20 unit wander (FM-72) a visible band and a looping trail a
# visible circle, while still showing the street either side of the toon.
MAP_FRACTION = 0.40  # of the cell's image width
MAP_GUTTER = 2
MAP_SPAN_UNITS = 90.0
TRAIL_SECONDS = 20.0
# A trail may not connect across a teleport, a reset or a zone flap: a
# single-step jump past this is not walking (the reckoner's own teleport rule
# is 8 units + 3 x 20.5 x elapsed; at ~1 Hz recorded ticks that is ~70, but
# consecutive 30 Hz ticks make 20 generous), and neither is a telemetry gap.
TRAIL_BREAK_UNITS = 20.0
TRAIL_BREAK_MS = 3000.0
# A stale pose is still a centre worth drawing the map around, but only for
# so long: past this the toon could be anywhere and the map would be lying.
STALE_POSE_MAX_MS = 10000.0

# **A pose is legitimately in the wrong frame for a moment after a crossing**,
# so the "pose off walkable" caption is held back for this long afterwards.
# Measured 2026-08-09: on recordings/20260808-183921-flight it fired twice
# (+223.2s, +240.7s) and was wrong BOTH times — a stale pose carried across a
# tunnel, which resolves itself within a second or two — while the true
# positive on recordings/20260809-011919 persists for over 200 s and survives
# any quiet window worth having. A caption that is 0-for-2 teaches a reader to
# ignore it, which costs the case it exists for.
WRONG_ZONE_QUIET_MS = 6000.0

# Distance sums skip implausible steps the same way: a teleport is not
# distance driven.
DISTANCE_STEP_MAX_UNITS = 15.0

# Scene classification for the gap scan. Calibrated 2026-08-09 over recorded
# frames:
#   * tunnel-void frames (camera inside geometry,
#     recordings/20260809-011919 +59..+81s) edge fraction p10-p90 =
#     0.215-0.246; driving world frames p10 = 0.385. The gap 0.25-0.38 is
#     empty and the 0.30 threshold sits in it.
#   * true-black TRANSITION frames measure brightness ~0-20 against a void's
#     ~77-87, so brightness separates a loading screen from a camera stuck
#     in a wall and edge density alone cannot.
#   * On 250 random driving/acquiring/idle frames 11 classified void. Every
#     one was INSPECTED: most are real anomalies (void-swims in three other
#     recordings, camera-in-wall closeups, one door iris wipe), so the
#     per-frame "false positives" are largely true positives. The
#     persistence rule below (GAP_SCENE_FLAG_SECONDS) filters the rest.
SCENE_BLACK_BRIGHTNESS = 20.0
SCENE_EDGE_THRESHOLD = 60.0
SCENE_VOID_EDGE_FRAC = 0.30

# The gap scan. A cell samples the run every ~CELL_S, so what a storyboard
# CANNOT show is whatever happened between two cells; these summarise it from
# the telemetry and the frames that were never sheeted.
GAP_MIN_SECONDS = 4.0          # shorter gaps get no line (dense incident sheets)
GAP_SCAN_MAX_FRAMES = 40       # frames classified per gap, evenly subsampled
GAP_SCENE_FLAG_SECONDS = 3.0   # non-world scene held this long flags the gap...
GAP_TRANSITION_GRACE_MS = 4000.0  # ...outside +/- this around a QUALIFYING change
# **AN ANOMALY MAY NOT BUY ITS OWN ALIBI**, which is what decides WHICH state
# changes grant that grace (2026-08-09, found on recordings/20260809-011919).
# The grace exists for scene changes the game is SUPPOSED to make: a tunnel or
# a door goes black and then void for a moment, and a battle repaints the
# screen with UI. A change INTO a recovery state is the opposite — it is a
# CONSEQUENCE of whatever went wrong, so excusing the pixels with it excuses
# the very thing being looked for.
#
# Measured, and it is not a small effect. That recording's motivating episode
# is a genuine 24 s void (+57.6..+82.9, edge fraction 0.13-0.29 throughout
# against 0.32-0.52 for the world frames either side). Granting grace to every
# change left 2.31 s and 1.41 s unexplained against the 3.0 s floor and the
# episode did not flag AT ALL — because the run's own `DRIVING -> RESET` at
# +70.9, a reset the void itself caused, covered the middle of it. Qualifying
# on the endpoints instead flags it at the SAME 4000 ms grace, and the
# population the grace exists to exclude — real doors, tunnels and battles —
# is untouched, because those are exactly the changes that still qualify.
#
# Matched against the mission_state strings as telemetry spells them (spaces,
# not underscores), with the battle DETECTOR flag composed into the same
# vocabulary by `_scene_state_label`: as far as the screen is concerned a
# battle starting is a battle starting, whether the FSM has reached BATTLE yet
# or the detector has only just raised the flag.
GAP_SCENE_EXPECTED_STATES = ("ENTERING TUNNEL", "TRANSITION", "BATTLE")
# BATTLE is excluded from the map's quiet window: a fight does not change the
# coordinate FRAME, so a pose off the walkable area during one is not
# explained by it. The other two are exactly the frame changes that are.
WRONG_ZONE_QUIET_STATES = tuple(
    state for state in GAP_SCENE_EXPECTED_STATES if state != "BATTLE"
)
GAP_CHURN_GROSS_UNITS = 40.0   # gross movement with...
GAP_CHURN_NET_UNITS = 10.0     # ...at most this net displacement = churning in place
# A same-zone step this big is not walking. Unexplained, it is the FM-33
# shape — a plausible-but-wrong pose outlasting the smoother and re-locking
# the window hundreds of units up the street — or a landing nobody planned,
# and both are invisible to every other signal here: the pose stays inside
# its own zone, the panel reads fine, and `gross_units` REFUSES the step by
# design, so without naming it the relocation shows up as nothing at all.
GAP_TELEPORT_FLAG_UNITS = 30.0
# **"Only a RESET relocates a toon" is FALSE, and it is measured false**
# (2026-08-09, recordings/20260808-183921-flight). Back to Playground is the
# relocation everyone thinks of, but two more are just as commanded, and
# excluding RESET alone flagged BOTH of them: a **tunnel crossing** changes
# the coordinate FRAME, so the step across it is arithmetic rather than
# motion (+245.4s, 106.0 u, on an `ENTERING TUNNEL -> TRANSITION -> DRIVING`
# sequence), and a **battle** PLACES the toon into formation (+283.0s,
# 54.0 u, on a BATTLE tick). Both are states the game repaints the screen
# for, i.e. exactly `GAP_SCENE_EXPECTED_STATES`, so one vocabulary answers
# "did the game mean to do this" for pixels and for position alike.
#
# What survives it is the case worth keeping: the same run's FM-86 tunnel
# retreat flags twice (+163.4s, 405.7 u and +171.9s, 427.2 u, both on
# RECOVER DOOR), because the toon crossed into Barnacle Boulevard and the run
# never knew — `current_area` still said `punchlineplace`, so a Barnacle
# Boulevard pose was published in Punchline Place's frame. A recovery is a
# consequence and may not excuse a relocation any more than it may excuse a
# void.
GAP_RELOCATION_EXPLAINED_STATES = ("RESET",) + GAP_SCENE_EXPECTED_STATES

# **Movement with no key held separates a HUMAN from the bot**, which no other
# signal here can do: the bot's own motion is always accompanied by the keys
# it is holding, so ground covered with `keys:none` was covered by somebody
# else — the user driving the toon by hand, or the game moving it. Measured on
# recordings/20260809-011919's IDLE tail, where the toon moved ~7 u and turned
# 96 deg with keys:none throughout, which reads on a sheet as a parked run and
# is not one. Excused by the same states a relocation is: a battle shoves
# toons about and so does a tunnel placement.
GAP_NO_KEYS_UNITS = 5.0

# Synthesis thresholds (telemetry-only recordings).
COORD_LOST_MIN_S = 2.0
TELEMETRY_GAP_MIN_S = 1.5
# A status string carries live counters ("DEAD RECKONING 0.4s") and flappy
# modifiers ("AVOIDING", "HEADING CACHED"), so a raw string comparison makes
# an incident of nearly every tick. Numbers are normalised out and the new
# reading must HOLD this long before it counts as a phase change.
STATUS_HOLD_S = 1.0
# Incidents landing within this of each other are one incident: a mission
# state change always drags a status change along with it, and listing both
# doubles the timeline for no information.
MERGE_MS = 300.0

# An event marks the cell whose frame is nearest it, when it is at least
# this close. Widened to the cell spacing so an evenly sampled window never
# silently drops an event marker.
EVENT_MARK_MS = 750.0

MAX_MARKERS_PER_CELL = 2

# Identical-cell collapse. Three is the shortest run where the repetition is
# certain rather than a coincidence of sampling, and two passes is a guard:
# a refill lands OUTSIDE the collapsed stretches, so it cannot create a new
# identical run there, but the loop does not depend on that being true.
COLLAPSE_MIN_CELLS = 3
COLLAPSE_MAX_PASSES = 2

# A run whose last state run is this long and idle did not finish, it STOPPED.
# "Quiet is not fine" is the whole reason the storyboard exists, so the digest
# has to say so rather than leaving a reader to notice the tail is all one
# picture.
TERMINAL_PARK_SECONDS = 60.0

# Kind priority when several synthesized incidents merge into one.
_KIND_RANK = {
    "run_start": 0,
    "run_end": 1,
    "battle_start": 2,
    "battle_end": 3,
    "coord_lost": 4,
    "gap": 5,
    "state": 6,
    "status": 7,
}


# --------------------------------------------------------------------------
# events.jsonl
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Event:
    """One line of ``events.jsonl``, tolerant of every field being absent."""

    t_ms: float
    kind: str
    data: dict
    frame: str | None = None
    wall: str | None = None

    @property
    def summary(self) -> str:
        """Terminal-width rendering, for ``--list`` and cell captions."""
        return summarize_event(self)

    @property
    def full_summary(self) -> str:
        """Untruncated, for the markdown digests — a file has no column."""
        return summarize_event(self, full=True)


def load_events(directory: Path) -> list[Event]:
    """Parse ``events.jsonl`` if present; absent or malformed is empty.

    Old recordings have no such file at all, which is the common case and
    must cost nothing: every caller treats an empty list as "synthesize
    from telemetry instead".

    **The sort at the end is load-bearing, not tidiness.** A ``refusal`` is
    coalesced and written when its burst ENDS, carrying the burst's START as
    its ``t_ms``, so the file is genuinely out of order: a refusal that ran
    for two seconds lands after everything that happened during it. Reading
    the file order as the timeline would put an incident's cause after its
    effect, and index N in ``--list`` would not be the Nth thing that
    happened.
    """
    path = Path(directory) / "events.jsonl"
    events: list[Event] = []
    if not path.is_file():
        return events
    try:
        handle = open(path, "r", encoding="utf-8")
    except OSError:
        return events
    with handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            try:
                t_ms = float(record.get("t_ms") or 0.0)
            except (TypeError, ValueError):
                t_ms = 0.0
            data = record.get("data")
            events.append(
                Event(
                    t_ms=t_ms,
                    kind=str(record.get("kind") or "event"),
                    data=data if isinstance(data, dict) else {},
                    frame=record.get("frame") or None,
                    wall=record.get("wall") or None,
                )
            )
    events.sort(key=lambda event: event.t_ms)
    return events


def _pick(data: dict, *names: str):
    """First present, non-null value among ``names`` (spelling-tolerant)."""
    for name in names:
        if name in data and data[name] is not None:
            return data[name]
    return None


def _compact(value, limit: int | None = 48) -> str:
    """One line of text for a value; ``limit=None`` never truncates."""
    if isinstance(value, float):
        text = f"{value:.3g}"
    elif isinstance(value, (dict, list, tuple)):
        text = json.dumps(value, default=str, separators=(",", ":"))
    else:
        text = str(value)
    text = " ".join(text.split())
    if limit is None or len(text) <= limit:
        return text
    return text[: limit - 2] + ".."


def generic_summary(
    data: dict, limit: int | None = 120, *, field_limit: int | None = 48
) -> str:
    """``key=value`` rendering for kinds this module has never heard of."""
    if not data:
        return ""
    parts = [
        f"{key}={_compact(value, field_limit)}" for key, value in data.items()
    ]
    text = " ".join(parts)
    if limit is None or len(text) <= limit:
        return text
    return text[: limit - 2] + ".."


def _with_reason(text: str, data: dict, limit: int | None = 80) -> str:
    reason = _pick(data, "reason", "why", "detail", "message", "note")
    if reason:
        return f"{text}: {_compact(reason, limit)}"
    return text


def summarize_event(event: Event, *, full: bool = False) -> str:
    """One human line for an event.

    Known kinds get a shape-aware rendering; anything else — and any known
    kind whose expected keys are missing — falls through to the generic
    ``key=value`` dump, because the vocabulary is open by design.

    ``full`` drops every truncation. The field limits below are sized for a
    TERMINAL column in ``--list``; a markdown digest is a FILE, and a reader
    who has to open the bot's source to find out what
    ``mission failed: cannot plan ... (drive through):..`` was going to say
    has been failed by a saving of forty characters.
    """
    data = event.data
    kind = event.kind

    def short(value, limit: int) -> str:
        return _compact(value, None if full else limit)

    if kind == "fsm_transition":
        # {"from", "to", "anomaly", "reason"}
        previous = _pick(data, "from", "prev", "previous", "old", "was")
        following = _pick(data, "to", "next", "new", "state")
        if previous is not None or following is not None:
            text = f"{previous or '?'}->{following or '?'}"
            anomaly = _pick(data, "anomaly")
            if anomaly:
                text += f" ({short(anomaly, 32)})"
            return _with_reason(text, data, None if full else 80)

    elif kind == "handler_outcome":
        # {"handler", "state", "outcome", "reset_graph", "reason"} — edges
        # only, so every one of these is a recovery starting or finishing.
        handler = _pick(data, "handler", "name", "module")
        state = _pick(data, "state")
        outcome = _pick(data, "outcome", "result", "status", "verdict")
        if handler is not None or state is not None or outcome is not None:
            left = str(handler) if handler is not None else "?"
            if state is not None and str(state) != str(handler):
                left += f"/{state}"
            text = f"{left}->{outcome or '?'}"
            if data.get("reset_graph"):
                text += " +reset_graph"
            return _with_reason(text, data, None if full else 80)

    elif kind == "refusal":
        # {"reader", "reason", "count", "first_t_ms", "last_t_ms", "detail"}
        # — a coalesced BURST, whose t_ms is its start.
        reader = _pick(data, "reader", "module", "name")
        if reader is not None:
            text = str(reader)
            count = _pick(data, "count", "n")
            if count is not None:
                text += f" x{count}"
            reason = _pick(data, "reason", "why")
            if reason:
                text += f": {short(reason, 60)}"
            span = _span_seconds(data)
            if span:
                text += f" (over {span:.1f}s)"
            detail = data.get("detail")
            if detail:
                text += f" [{short(detail, 40)}]"
            return text

    elif kind == "reset":
        # {"context", "result", "location"}
        context = _pick(data, "context", "cause", "trigger")
        result = _pick(data, "result", "outcome")
        location = _pick(data, "location", "landed")
        if context is not None or result is not None or location is not None:
            text = f"{short(context, 50) if context else '?'}" \
                   f"->{short(result, 30) if result else '?'}"
            if location:
                text += f" @ {short(location, 40)}"
            reason = _pick(data, "reason", "why", "detail")
            if reason:
                text += f": {short(reason, 50)}"
            return text

    elif kind == "battle_start":
        # {"state_from"}
        origin = _pick(data, "state_from", "from", "state")
        if origin is not None:
            return f"from {origin}"

    elif kind == "battle_end":
        # {"outcome", "levels", "gags_spent"}
        outcome = _pick(data, "outcome", "result")
        if outcome is not None or data.get("levels") is not None:
            bits = [str(outcome)] if outcome is not None else []
            if data.get("levels") is not None:
                bits.append(f"levels={short(data['levels'], 30)}")
            spent = _pick(data, "gags_spent", "gags")
            if spent is not None:
                bits.append(f"gags {spent}")
            return " ".join(bits)

    elif kind == "mission":
        # {"event", "leg", "detail"}
        happening = _pick(data, "event", "state", "phase")
        leg = _pick(data, "leg", "target", "destination")
        if happening is not None or leg is not None:
            text = str(happening) if happening is not None else "?"
            if leg is not None:
                text += f": {short(leg, 60)}"
            return _with_reason(text, data, None if full else 80)

    elif kind == "executor":
        # {"phase", "task", "detail"}
        phase = _pick(data, "phase", "state")
        task = _pick(data, "task")
        if phase is not None or task is not None:
            text = str(phase) if phase is not None else "?"
            if task is not None:
                text += f" {short(task, 60)}"
            return _with_reason(text, data, None if full else 80)

    elif kind == "auto":
        # {"decision", "reason"}
        decision = _pick(data, "decision", "action", "choice")
        if decision is not None:
            return _with_reason(short(decision, 60), data, None if full else 80)

    elif kind == "pin":
        # {"cause", "causes", "first_t_ms", "last_t_ms", "frames"} — a window
        # of DENSE frames on disk, so this is the one incident kind where a
        # montage is guaranteed footage. `causes` beats `cause`: a re-pin
        # EXTENDS the window rather than opening a second one, so the list is
        # everything that fired into this stretch.
        causes = data.get("causes")
        if isinstance(causes, (list, tuple)) and causes:
            text = " + ".join(short(cause, 40) for cause in causes[:3])
            if len(causes) > 3:
                text += f" (+{len(causes) - 3} more)"
        else:
            cause = _pick(data, "cause", "note", "reason")
            text = short(cause, 90) if cause is not None else ""
        bits = []
        frames = data.get("frames")
        if frames is not None:
            bits.append(f"{frames} frames")
        span = _span_seconds(data)
        if span:
            bits.append(f"over {span:.1f}s")
        if bits:
            text += f" ({', '.join(bits)})"
        if text:
            return text

    elif kind == "user_mark":
        note = _pick(data, "note", "text", "label", "message", "comment")
        if note is not None:
            return short(note, 110)

    elif kind == "recorder_start":
        mode = _pick(data, "mode")
        if mode is not None:
            text = f"{mode} mode"
            entry = _pick(data, "entry_point")
            if entry:
                text += f", {entry}"
            fps = _pick(data, "frame_fps")
            if fps is not None:
                text += f", {float(fps):.0f} fps"
            return text

    elif kind == "recorder_stop":
        mode = _pick(data, "mode")
        if mode is not None:
            bits = [f"{mode} mode"]
            for label, key in (
                ("ticks", "ticks"),
                ("frames", "frames_written"),
                ("dropped", "frames_dropped"),
            ):
                value = data.get(key)
                if value:
                    bits.append(f"{value} {label}")
            return ", ".join(bits)

    return generic_summary(
        data,
        None if full else 120,
        field_limit=None if full else 48,
    )


def _span_seconds(data: dict) -> float | None:
    """``last_t_ms - first_t_ms`` in seconds, when both parse and are real."""
    first, last = data.get("first_t_ms"), data.get("last_t_ms")
    try:
        span = (float(last) - float(first)) / 1000.0
    except (TypeError, ValueError):
        return None
    return span if span > 0.0 else None


def event_end_ms(event: Event) -> float | None:
    """Where an event's own window ENDS, for the kinds that have one.

    A ``refusal`` and a ``pin`` are not moments, they are stretches, and the
    event's ``t_ms`` is the stretch's START. An incident built from one must
    carry that span or ``--incident`` renders ten seconds either side of the
    beginning of a twenty-second burst and never shows its end.
    """
    if event.kind not in ("refusal", "pin"):
        return None
    last = event.data.get("last_t_ms")
    try:
        last = float(last)
    except (TypeError, ValueError):
        return None
    return last if last > event.t_ms else None


#: Marker labels for cell captions, where the full kind name costs a fifth of
#: the line. ``--list`` has a whole column and keeps the real name.
MARKER_LABELS = {
    "fsm_transition": "fsm",
    "handler_outcome": "handler",
    "battle_start": "battle+",
    "battle_end": "battle-",
    "recorder_start": "rec+",
    "recorder_stop": "rec-",
    "user_mark": "mark",
}


def marker_label(kind: str) -> str:
    return MARKER_LABELS.get(kind, kind)


# --------------------------------------------------------------------------
# Incidents
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Incident:
    """One moment worth looking at, from events or synthesized."""

    index: int
    t_ms: float
    kind: str
    summary: str
    source: str  # "event" | "telemetry"
    frame: str | None = None
    end_ms: float | None = None
    #: The same line with no truncation, for the markdown digests.
    full_summary: str | None = None

    @property
    def span_ms(self) -> float:
        return max(0.0, (self.end_ms or self.t_ms) - self.t_ms)


def _tick_lost(tick: dict) -> bool:
    """Is this tick without a coordinate read the loop could steer on?"""
    fix = tick.get("fix")
    if not isinstance(fix, dict):
        return False
    if fix.get("lost"):
        return True
    return not fix.get("ready")


def _short_status(status) -> str:
    if not status:
        return "-"
    return " ".join(str(status).split())


_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def status_phase(status) -> str:
    """The status without its ``LEG n/m <leg>`` prefix.

    The leg is already on the mission-state line and in every other status
    string in the window; repeating it turns the timeline into one long
    column of the same building name.
    """
    text = _short_status(status)
    parts = [part.strip() for part in text.split("|")]
    if len(parts) > 1 and parts[0].startswith("LEG "):
        parts = parts[1:]
    joined = " | ".join(part for part in parts if part)
    return joined or text


def status_signature(status) -> str:
    """``status_phase`` with every number normalised to ``#``.

    ``DEAD RECKONING 0.4s`` and ``DEAD RECKONING 0.5s`` are the same phase
    of the run; comparing the raw strings makes an incident of every tick.
    """
    return _NUMBER.sub("#", status_phase(status))


def _status_change_candidates(
    ticks: list[dict], *, hold_s: float
) -> list[tuple[float, str]]:
    """Debounced status phase changes: ``(t_ms, phase text)``.

    A new signature must survive ``hold_s`` before it is an incident, which
    is what keeps the one-tick ``AVOIDING`` / ``HEADING CACHED`` flicker out
    of the timeline while keeping ``FACING DOOR`` -> ``PUSHING IN``.
    """
    if not ticks:
        return []
    runs: list[tuple[float, str, str]] = []  # start_ms, signature, phase text
    for tick in ticks:
        signature = status_signature(tick.get("status"))
        if runs and runs[-1][1] == signature:
            continue
        runs.append(
            (float(tick.get("t_ms") or 0.0), signature, status_phase(tick.get("status")))
        )
    end_ms = float(ticks[-1].get("t_ms") or 0.0)
    changes: list[tuple[float, str]] = []
    stable = runs[0][1]
    for index, (start_ms, signature, phase) in enumerate(runs):
        if index == 0 or signature == stable:
            continue
        following = runs[index + 1][0] if index + 1 < len(runs) else end_ms
        if following - start_ms >= hold_s * 1000.0:
            changes.append((start_ms, phase))
            stable = signature
    return changes


def synthesize_incidents(
    ticks: list[dict],
    *,
    lost_min_s: float = COORD_LOST_MIN_S,
    gap_min_s: float = TELEMETRY_GAP_MIN_S,
    status_hold_s: float = STATUS_HOLD_S,
    merge_ms: float = MERGE_MS,
) -> list[Incident]:
    """Incidents inferred from telemetry alone, for pre-events recordings.

    Mission state changes, status-string changes, battle enter/exit,
    coordinate-lost runs past ``lost_min_s``, telemetry gaps past
    ``gap_min_s``, plus the first and last tick. Candidates within
    ``merge_ms`` collapse into one incident — a state change always drags a
    status change with it, and listing both doubles the timeline for no
    information.
    """
    if not ticks:
        return []

    candidates: list[tuple[float, str, str, float | None]] = []

    def add(t_ms, kind, summary, end_ms=None):
        candidates.append((float(t_ms or 0.0), kind, summary, end_ms))

    first, last = ticks[0], ticks[-1]
    add(
        first.get("t_ms"),
        "run_start",
        f"recording starts | {first.get('mission_state') or '-'} | "
        f"{status_phase(first.get('status'))}",
    )
    add(
        last.get("t_ms"),
        "run_end",
        f"recording ends | {last.get('mission_state') or '-'} | "
        f"{status_phase(last.get('status'))}",
    )
    for t_ms, phase in _status_change_candidates(ticks, hold_s=status_hold_s):
        add(t_ms, "status", phase)

    previous_state = first.get("mission_state")
    previous_battle = bool(first.get("battle"))
    previous_t = float(first.get("t_ms") or 0.0)

    lost_start: float | None = None
    lost_ticks = 0

    for tick in ticks:
        t_ms = float(tick.get("t_ms") or 0.0)

        state = tick.get("mission_state")
        if state != previous_state:
            add(t_ms, "state", f"{previous_state or '-'} -> {state or '-'}")
            previous_state = state

        battle = bool(tick.get("battle"))
        if battle != previous_battle:
            add(
                t_ms,
                "battle_start" if battle else "battle_end",
                "battle detected" if battle else "battle over",
            )
            previous_battle = battle

        if t_ms - previous_t >= gap_min_s * 1000.0:
            add(
                previous_t,
                "gap",
                f"no telemetry for {(t_ms - previous_t) / 1000.0:.1f}s",
                end_ms=t_ms,
            )
        previous_t = t_ms

        if _tick_lost(tick):
            if lost_start is None:
                lost_start = t_ms
                lost_ticks = 0
            lost_ticks += 1
        elif lost_start is not None:
            span = t_ms - lost_start
            if span >= lost_min_s * 1000.0:
                add(
                    lost_start,
                    "coord_lost",
                    f"coordinates lost for {span / 1000.0:.1f}s "
                    f"({lost_ticks} ticks)",
                    end_ms=t_ms,
                )
            lost_start = None
            lost_ticks = 0

    if lost_start is not None:
        span = previous_t - lost_start
        if span >= lost_min_s * 1000.0:
            add(
                lost_start,
                "coord_lost",
                f"coordinates lost for {span / 1000.0:.1f}s "
                f"({lost_ticks} ticks, to end of run)",
                end_ms=previous_t,
            )

    return _merge_candidates(candidates, merge_ms=merge_ms)


def _merge_candidates(
    candidates: list[tuple[float, str, str, float | None]],
    *,
    merge_ms: float,
) -> list[Incident]:
    ordered = sorted(
        candidates,
        key=lambda item: (item[0], _KIND_RANK.get(item[1], 99)),
    )
    incidents: list[Incident] = []
    group: list[tuple[float, str, str, float | None]] = []

    def flush() -> None:
        if not group:
            return
        best = min(group, key=lambda item: _KIND_RANK.get(item[1], 99))
        summaries: list[str] = []
        for _, _, summary, _ in group:
            if summary and summary not in summaries:
                summaries.append(summary)
        ends = [item[3] for item in group if item[3] is not None]
        # A merged incident is one moment, not a transcript: four summaries
        # is already more than a timeline row can carry.
        extra = len(summaries) - 4
        text = " | ".join(summaries[:4])
        if extra > 0:
            text += f" (+{extra} more)"
        incidents.append(
            Incident(
                index=len(incidents),
                t_ms=group[0][0],
                kind=best[1],
                summary=text,
                source="telemetry",
                end_ms=max(ends) if ends else None,
            )
        )
        group.clear()

    for item in ordered:
        if group and item[0] - group[0][0] > merge_ms:
            flush()
        group.append(item)
    flush()
    return incidents


def incidents_from_events(events: list[Event]) -> list[Incident]:
    return [
        Incident(
            index=index,
            t_ms=event.t_ms,
            kind=event.kind,
            summary=event.summary,
            source="event",
            frame=event.frame,
            end_ms=event_end_ms(event),
            full_summary=event.full_summary,
        )
        for index, event in enumerate(events)
    ]


def build_incidents(ticks: list[dict], events: list[Event]) -> list[Incident]:
    """Events when the recording has them, telemetry synthesis otherwise."""
    if events:
        return incidents_from_events(events)
    return synthesize_incidents(ticks)


def format_incident_list(
    directory: Path,
    ticks: list[dict],
    events: list[Event],
    incidents: list[Incident],
    *,
    limit: int | None = None,
    manifest: dict | None = None,
    available_frames: set[str] | None = None,
) -> str:
    times = [
        float(tick["t_ms"])
        for tick in ticks
        if tick.get("t_ms") is not None
    ]
    origin = times[0] if times else 0.0
    duration = (times[-1] - times[0]) / 1000.0 if len(times) > 1 else 0.0
    issued = sum(1 for tick in ticks if tick.get("frame"))
    usable = len(frame_ticks(ticks, available_frames))
    source = (
        f"{len(events)} events from events.jsonl"
        if events
        else "no events.jsonl -> synthesized from telemetry"
    )
    # In flight mode most issued names never reached disk (the ring dropped
    # them), and an agent choosing a window needs to know how much footage it
    # can actually expect there.
    mode = (manifest or {}).get("mode")
    frames = f"{usable} frames"
    if usable != issued:
        frames += f" on disk of {issued} issued"
    if mode:
        frames += f", {mode} mode"
    lines = [
        f"{Path(directory).name}: {len(ticks)} ticks, {duration:.1f} s, "
        f"{frames}  ({source})",
        f"{len(incidents)} incident(s)",
        "",
        f"{'idx':>4}  {'rel':>8}  {'t_ms':>12}  {'kind':<16}  summary",
    ]
    shown = incidents if limit is None else incidents[:limit]
    for incident in shown:
        rel = (incident.t_ms - origin) / 1000.0
        span = ""
        if incident.end_ms is not None and incident.span_ms > 0:
            span = f" [{incident.span_ms / 1000.0:.1f}s]"
        lines.append(
            f"{incident.index:>4}  {rel:>7.1f}s  {incident.t_ms:>12.0f}  "
            f"{incident.kind:<16}  {incident.summary}{span}"
        )
    if limit is not None and len(incidents) > limit:
        lines.append(f"      ... {len(incidents) - limit} more (--limit 0 for all)")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Window planning (pure: no cv2, no disk)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Window:
    """The time slice to render, and how it is named on disk."""

    label: str
    title: str
    center_ms: float
    start_ms: float
    end_ms: float
    incident: Incident | None = None

    @property
    def span_ms(self) -> float:
        return max(0.0, self.end_ms - self.start_ms)


@dataclass
class Cell:
    """One montage cell: a frame, its tick, and the caption burned on it."""

    tick: dict
    t_ms: float
    rel_ms: float
    frame: str | None
    caption: list[str] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    marked: bool = False
    # Set by `annotate_gaps` when the stretch BEFORE this cell is worth
    # zooming; kept apart from `marked` because the two answer different
    # questions and the border colours must not be able to disagree.
    flagged: bool = False


@dataclass
class WatchPlan:
    window: Window
    cells: list[Cell]
    sheets: list[list[Cell]]
    window_ticks: list[dict]
    window_events: list[Event]
    note: str | None = None
    gap_reports: list["GapReport"] = field(default_factory=list)
    #: The recording's first tick, so a window-relative citation converts.
    run_t0: float | None = None


def window_for_incident(
    incident: Incident, *, pre_s: float, post_s: float
) -> Window:
    end_anchor = incident.end_ms if incident.end_ms is not None else incident.t_ms
    return Window(
        label=f"incident-{incident.index:03d}",
        title=f"incident {incident.index} [{incident.kind}] {incident.summary}",
        center_ms=incident.t_ms,
        start_ms=incident.t_ms - pre_s * 1000.0,
        end_ms=end_anchor + post_s * 1000.0,
        incident=incident,
    )


def window_around(t_ms: float, *, span_s: float) -> Window:
    half = span_s * 1000.0 / 2.0
    return Window(
        label=f"around-{round(t_ms)}ms",
        title=f"t={t_ms:.0f} ms +/- {span_s / 2.0:.1f}s",
        center_ms=t_ms,
        start_ms=t_ms - half,
        end_ms=t_ms + half,
    )


def window_for_run(ticks: list[dict]) -> Window:
    """The whole recording as one window.

    Centred on the START so every cell caption reads as time-into-the-run
    (``+83.2s``), which is the clock a storyboard is narrated in.
    """
    times = [float(tick.get("t_ms") or 0.0) for tick in ticks]
    start = min(times) if times else 0.0
    end = max(times) if times else 0.0
    return Window(
        label="storyboard",
        title=f"whole run: {(end - start) / 1000.0:.0f}s, {len(ticks)} ticks",
        center_ms=start,
        start_ms=start,
        end_ms=end,
    )


def storyboard_sheets(
    duration_s: float,
    *,
    cell_s: float,
    per_sheet: int,
    max_sheets: int,
) -> tuple[int, str | None]:
    """How many sheets one cell per ``cell_s`` wants, capped and SAID.

    A silent cap reads as "covered everything" when it did not, so hitting
    ``max_sheets`` returns a note naming the spacing the run actually got.
    """
    cell_s = max(0.5, cell_s)
    per_sheet = max(1, per_sheet)
    wanted_cells = max(1, math.ceil(duration_s / cell_s))
    sheets = max(1, math.ceil(wanted_cells / per_sheet))
    if sheets <= max_sheets:
        return sheets, None
    effective = duration_s / (max_sheets * per_sheet)
    return max_sheets, (
        f"run is {duration_s:.0f}s: sampling every {effective:.1f}s instead "
        f"of {cell_s:.1f}s to stay inside {max_sheets} sheets "
        f"(--max-sheets raises it)"
    )


def frames_on_disk(directory: Path) -> set[str] | None:
    """Names of the ``rec_*`` files that are actually there.

    ONE directory listing, not a stat per candidate: a long flight recording
    issues a frame name on every captured tick and a full recording holds
    tens of thousands of files, so the per-candidate stat is the expensive
    way to ask a question the listing answers once. ``None`` means the
    listing failed and the caller should trust telemetry instead — degrading
    to the old behaviour beats refusing to render.
    """
    try:
        return {
            entry.name
            for entry in Path(directory).iterdir()
            if entry.name.startswith("rec_") and entry.is_file()
        }
    except OSError:
        return None


def frame_ticks(
    ticks: list[dict], available: set[str] | None = None
) -> list[dict]:
    """Ticks whose frame can actually be shown.

    In FLIGHT mode a frame name is issued for every captured frame but the
    file only reaches disk if it was a keyframe or got pinned — the ring
    drops the rest. So telemetry alone names ten times more frames than
    exist, and selecting from it would fill a sheet with "frame missing"
    cells while real keyframes seconds away went unused. ``available`` is
    the truth; ``frame_mode`` is documentation of the mechanism, not a
    substitute for looking, because a full-mode frame can be dropped by a
    full writer queue too.
    """
    selected = [tick for tick in ticks if tick.get("frame")]
    if available is None:
        return selected
    return [tick for tick in selected if tick["frame"] in available]


def _nearest_index(values: list[float], target: float) -> int:
    best = 0
    best_gap = abs(values[0] - target)
    for index in range(1, len(values)):
        gap = abs(values[index] - target)
        if gap < best_gap:
            best_gap = gap
            best = index
    return best


def select_cell_ticks(
    frames: list[dict],
    window: Window,
    *,
    capacity: int,
    anchors_ms: list[float],
) -> tuple[list[dict], str | None]:
    """Pick at most ``capacity`` frames to represent the window.

    Frames are NEVER assumed evenly spaced: ideal sample times are computed
    across the window and then snapped onto the nearest frame that actually
    exists, which is what makes this work on a sparse flight recording.
    Anchors (events and state changes) get first claim on up to half the
    cells so the interesting moments are never sampled past; the rest is an
    even sweep so the window still reads as a filmstrip.
    """
    note: str | None = None
    if not frames or capacity <= 0:
        return [], "no saved frames in this recording"

    times_all = [float(tick.get("t_ms") or 0.0) for tick in frames]
    inside = [
        index
        for index, t_ms in enumerate(times_all)
        if window.start_ms <= t_ms <= window.end_ms
    ]
    if inside:
        pool_indices = inside
    else:
        pool_indices = list(range(len(frames)))
        note = (
            "no frames inside the window; showing the nearest frames in the "
            "recording instead"
        )
    pool_times = [times_all[index] for index in pool_indices]

    chosen: list[int] = []

    def claim(target: float) -> None:
        index = pool_indices[_nearest_index(pool_times, target)]
        if index not in chosen:
            chosen.append(index)

    anchor_budget = max(1, capacity // 2)
    for target in anchors_ms:
        if len(chosen) >= anchor_budget:
            break
        claim(target)

    if capacity == 1:
        ideal = [window.center_ms]
    else:
        step = window.span_ms / (capacity - 1) if window.span_ms > 0 else 0.0
        ideal = [window.start_ms + step * k for k in range(capacity)]
    # Farthest-point order, not left-to-right. The anchors have already
    # claimed cells, and filling the remainder from the window's left edge
    # runs out of capacity before the window's END — on a whole-run
    # storyboard that left the last three minutes of a run unseen while the
    # first minute got a cell every second. Each claim takes the ideal time
    # farthest from everything already chosen, so coverage stays even around
    # whatever the anchors took; with no anchors and enough capacity this
    # claims every ideal time and the selection is what it always was.
    remaining = list(ideal)
    while remaining and len(chosen) < capacity:
        chosen_times = [times_all[index] for index in chosen]
        if chosen_times:
            target = max(
                remaining,
                key=lambda t: min(abs(time - t) for time in chosen_times),
            )
        else:
            target = remaining[0]
        remaining.remove(target)
        claim(target)

    chosen.sort()
    return [frames[index] for index in chosen[:capacity]], note


def _keys_text(tick: dict) -> str:
    """Held keys, spelled out.

    Deliberately not a dotted mask (``U..``): a caption is truncated with
    ``..`` when it overflows its cell, and a mask that ends in dots reads as
    a cut-off line at cell size.
    """
    keys = tick.get("keys") or {}
    held = [
        name
        for name, flag in (
            ("UP", keys.get("up")),
            ("LEFT", keys.get("left")),
            ("RIGHT", keys.get("right")),
        )
        if flag
    ]
    return "+".join(held) if held else "none"


def _pose_text(tick: dict) -> str:
    fix = tick.get("fix") or {}
    position = tick.get("position")
    heading = tick.get("heading")
    ready = bool(fix.get("ready")) and not fix.get("lost")
    if position is None or not ready:
        text = "LOST"
        if position is not None:
            text += f" (last {position[0]:.0f},{position[1]:.0f})"
    else:
        text = f"({position[0]:.1f}, {position[1]:.1f})"
        if heading is not None:
            text += f" h={heading:.0f}"
    if fix.get("dead_reckoned"):
        text += f" RECKONED {fix.get('blind_seconds', 0.0):.1f}s"
    elif fix.get("used_cached_heading"):
        text += " CACHED-H"
    return text


def caption_for(
    tick: dict,
    window: Window,
    events: list[Event],
    *,
    run_t0: float | None = None,
) -> list[str]:
    """The caption strip text for one cell; every field is null-tolerant.

    A zoom window's times are relative to the INCIDENT, and a reader citing
    one back — to ``--frame-at``, to run.md, to the state timeline — needs
    the time into the RUN. Carried as well as, not instead of, because the
    window-relative number is what the sheet is narrated in. Omitted when
    the window IS the run, where the two are the same number.
    """
    t_ms = float(tick.get("t_ms") or 0.0)
    rel = (t_ms - window.center_ms) / 1000.0
    run_tag = ""
    if run_t0 is not None and abs(window.center_ms - run_t0) > 1.0:
        run_tag = f" [run {(t_ms - run_t0) / 1000.0:+.1f}s]"
    # Line 2 carries the pose first and the leg second, so the truncation
    # that a narrow cell forces eats the leg (constant across the window)
    # rather than the coordinates. Line 3 is the status PHASE — the leg
    # prefix the status string repeats would otherwise fill the whole line.
    pose = _pose_text(tick)
    if tick.get("leg"):
        pose += f"   leg {tick.get('leg')}"
    lines = [
        f"{rel:+.1f}s{run_tag}  {tick.get('mission_state') or '-'}  "
        f"keys:{_keys_text(tick)}",
        pose,
        status_phase(tick.get("status")),
    ]
    if tick.get("battle"):
        lines[0] += "  BATTLE"
    avoidance = tick.get("avoidance") or {}
    detections = tick.get("detections")
    extra = []
    if detections:
        extra.append(f"{len(detections)} cog(s)")
    if avoidance.get("blocked"):
        extra.append("FWD BLOCKED")
    bias = avoidance.get("heading_bias") or 0.0
    if bias:
        extra.append(f"bias {bias:+.0f}")
    if extra:
        lines[0] += "  " + " ".join(extra)
    for event in events[:MAX_MARKERS_PER_CELL]:
        summary = f" {event.summary}" if event.summary else ""
        lines.append(f">> {marker_label(event.kind)}{summary}")
    return lines


_UNSET = object()


def _cell_signature(tick: dict) -> tuple:
    """What makes two cells the SAME PICTURE of the run.

    Pose to 0.1 units and heading to the degree, because a parked toon's
    OCR jitters in the last decimal and two cells differing there are still
    the same cell to a reader. Two poseless cells count as equal: a blind
    parked bot is exactly the case this exists to compress.
    """
    position = tick.get("position")
    heading = tick.get("heading")
    return (
        None
        if position is None
        else (round(float(position[0]), 1), round(float(position[1]), 1)),
        None if heading is None else round(float(heading)),
        tick.get("mission_state"),
        _keys_text(tick),
    )


def _identical_runs(
    ticks: list[dict], protected: set[int], *, min_run: int
) -> list[tuple[int, int]]:
    """Half-open index ranges of >= ``min_run`` consecutive identical cells."""
    runs: list[tuple[int, int]] = []
    start = 0
    for index in range(1, len(ticks) + 1):
        same = (
            index < len(ticks)
            and index not in protected
            and start not in protected
            and _cell_signature(ticks[index]) == _cell_signature(ticks[start])
        )
        if same:
            continue
        if index - start >= min_run:
            runs.append((start, index))
        start = index
    return runs


def _farthest_point_fill(
    chosen: list[dict],
    pool: list[dict],
    capacity: int,
    excluded_spans: list[tuple[float, float]],
) -> list[dict]:
    """Spend freed capacity on the times furthest from any cell already kept.

    The distances are carried and updated per pick rather than recomputed,
    because the pool is the whole recording's frame list — thousands of
    entries on a real flight recording.
    """
    if len(chosen) >= capacity:
        return chosen
    used = {id(tick) for tick in chosen}
    candidates: list[tuple[float, dict]] = [
        (float(tick.get("t_ms") or 0.0), tick)
        for tick in pool
        if id(tick) not in used
    ]
    candidates = [
        item
        for item in candidates
        if not any(low <= item[0] <= high for low, high in excluded_spans)
    ]
    if not candidates:
        return chosen
    chosen_times = [float(tick.get("t_ms") or 0.0) for tick in chosen]
    best = [
        min((abs(t_ms - other) for other in chosen_times), default=float("inf"))
        for t_ms, _ in candidates
    ]
    result = list(chosen)
    while candidates and len(result) < capacity:
        pick = max(range(len(candidates)), key=lambda index: best[index])
        t_ms, tick = candidates.pop(pick)
        best.pop(pick)
        result.append(tick)
        for index, (other, _) in enumerate(candidates):
            best[index] = min(best[index], abs(other - t_ms))
    return result


def collapse_identical_cells(
    selected: list[dict],
    pool: list[dict],
    *,
    capacity: int,
    protected_ms: list[float] = (),
) -> tuple[list[dict], dict[int, str]]:
    """Compress runs of identical cells and re-spend what that frees.

    An even sweep spends its cells on WALL TIME, and wall time is not where
    the information is: on ``recordings/20260809-011919`` half the sheet —
    18 of 36 cells — was a byte-identical parked tail while the 25 seconds
    that decided the run got three. Identical cells are not evidence, they
    are the same evidence repeated, so a run of them keeps its FIRST cell
    (which is where the change INTO that state is visible) and says how long
    it lasted; the freed capacity goes back to the stretches that are still
    moving.

    Two rules keep it honest. **A cell an event landed on is never
    collapsed** — an event is the definition of something happening, and
    dropping its cell would move the marker onto a neighbour seconds away.
    And **the refill may not re-enter a collapsed stretch**, or the freed
    capacity would simply be spent back on what was just compressed.
    """
    notes: dict[int, str] = {}
    excluded: list[tuple[float, float]] = []
    for _pass in range(COLLAPSE_MAX_PASSES):
        times = [float(tick.get("t_ms") or 0.0) for tick in selected]
        protected = {id(tick) for tick in selected if id(tick) in notes}
        indices = {
            index for index, tick in enumerate(selected) if id(tick) in protected
        }
        for moment in protected_ms:
            if times:
                indices.add(_nearest_index(times, moment))
        runs = _identical_runs(selected, indices, min_run=COLLAPSE_MIN_CELLS)
        if not runs:
            break
        dropped: set[int] = set()
        for start, end in runs:
            span = (times[end - 1] - times[start]) / 1000.0
            notes[id(selected[start])] = (
                f"unchanged for {span:.1f}s ({end - 1 - start} cells collapsed)"
            )
            excluded.append((times[start], times[end - 1]))
            dropped.update(range(start + 1, end))
        selected = [
            tick for index, tick in enumerate(selected) if index not in dropped
        ]
        selected = _farthest_point_fill(selected, pool, capacity, excluded)
        selected.sort(key=lambda tick: float(tick.get("t_ms") or 0.0))
    return selected, notes


def _scene_state_label(state, battle: bool) -> str:
    """The state as the SCREEN shows it, which folds the battle flag in.

    The battle detector's flag and the BATTLE mission state are one thing to
    a reader of pixels — the UI is up either way — and they do not rise
    together (live, 362 battle-flag ticks in
    ``recordings/20260808-183921-flight`` are stamped DRIVING). Composing
    them means ``GAP_SCENE_EXPECTED_STATES`` needs one spelling, not two
    channels.
    """
    return "BATTLE" if battle else str(state or "-")


def _state_change_edges(ticks: list[dict]) -> list[tuple[float, str, str]]:
    """State/battle edges as ``(t_ms, from label, to label)``.

    The edge CONDITION is `_state_change_times`' own, so the times the two
    report are identical by construction; only the endpoints are new, and
    they are what lets the gap scan ask whether a change was the kind of
    thing that repaints the screen on purpose.
    """
    edges: list[tuple[float, str, str]] = []
    previous = _UNSET
    for tick in ticks:
        current = (tick.get("mission_state"), bool(tick.get("battle")))
        if previous is not _UNSET and current != previous:
            edges.append(
                (
                    float(tick.get("t_ms") or 0.0),
                    _scene_state_label(*previous),
                    _scene_state_label(*current),
                )
            )
        previous = current
    return edges


def _state_change_times(ticks: list[dict]) -> list[float]:
    """Times worth a cell even if no event names them: state/battle edges."""
    return [t_ms for t_ms, _, _ in _state_change_edges(ticks)]


def plan_window(
    ticks: list[dict],
    events: list[Event],
    window: Window,
    *,
    cols: int = DEFAULT_COLS,
    rows: int = DEFAULT_ROWS,
    max_sheets: int = DEFAULT_MAX_SHEETS,
    available_frames: set[str] | None = None,
    anchor_events: bool = True,
    run_t0: float | None = None,
    collapse: bool = True,
) -> WatchPlan:
    """Everything about the window except the pixels.

    Pure by design: sampling and caption text are what regressions hide in,
    and both are asserted directly by the tests without rendering anything.

    ``anchor_events=False`` is the storyboard's setting: anchors claim cells
    in TIME order, so a whole-run window over a busy events file (a hundred
    refusals in the first battle) would spend half its cells on the first
    minute and starve the rest of the run. State changes still anchor —
    they are few and spread — and event markers still land on whichever
    cell is nearest, so nothing is lost from the captions.
    """
    per_sheet = max(1, cols * rows)
    capacity = per_sheet * max(1, max_sheets)

    in_window = [
        tick
        for tick in ticks
        if window.start_ms <= float(tick.get("t_ms") or 0.0) <= window.end_ms
    ]
    window_events = [
        event
        for event in events
        if window.start_ms <= event.t_ms <= window.end_ms
    ]

    anchors = [window.center_ms]
    if anchor_events:
        anchors += [event.t_ms for event in window_events]
    anchors += _state_change_times(in_window)

    pool = frame_ticks(ticks, available_frames)
    selected, note = select_cell_ticks(
        pool,
        window,
        capacity=capacity,
        anchors_ms=anchors,
    )
    collapse_notes: dict[int, str] = {}
    if collapse and selected:
        # The refill pool mirrors `select_cell_ticks`' own: frames inside the
        # window, or the whole recording when the window holds none. Refilling
        # from the recording would otherwise pull cells outside the window a
        # reader asked for.
        inside = [
            tick
            for tick in pool
            if window.start_ms <= float(tick.get("t_ms") or 0.0) <= window.end_ms
        ]
        selected, collapse_notes = collapse_identical_cells(
            selected,
            inside or pool,
            capacity=capacity,
            protected_ms=[event.t_ms for event in window_events],
        )
    cells = [
        Cell(
            tick=tick,
            t_ms=float(tick.get("t_ms") or 0.0),
            rel_ms=float(tick.get("t_ms") or 0.0) - window.center_ms,
            frame=tick.get("frame"),
        )
        for tick in selected
    ]

    if cells:
        gaps = [
            cells[index + 1].t_ms - cells[index].t_ms
            for index in range(len(cells) - 1)
        ]
        tolerance = max(
            EVENT_MARK_MS,
            statistics.median(gaps) if gaps else 0.0,
        )
        cell_times = [cell.t_ms for cell in cells]
        for event in window_events:
            index = _nearest_index(cell_times, event.t_ms)
            if abs(cell_times[index] - event.t_ms) <= tolerance:
                cells[index].events.append(event)
                cells[index].marked = True

    # The incident's own moment is always flagged, so an agent can see which
    # cell the window is actually about even with no events file.
    if cells and window.incident is not None:
        index = _nearest_index([cell.t_ms for cell in cells], window.center_ms)
        cells[index].marked = True

    for cell in cells:
        cell.caption = caption_for(
            cell.tick, window, cell.events, run_t0=run_t0
        )
        collapsed = collapse_notes.get(id(cell.tick))
        if collapsed:
            cell.caption.append(collapsed)

    sheets = [
        cells[start : start + per_sheet]
        for start in range(0, len(cells), per_sheet)
    ]
    return WatchPlan(
        window=window,
        cells=cells,
        sheets=sheets,
        window_ticks=in_window,
        window_events=window_events,
        note=note,
        run_t0=run_t0,
    )


# --------------------------------------------------------------------------
# Telemetry digest (pure)
# --------------------------------------------------------------------------


def state_timeline(ticks: list[dict]) -> list[dict]:
    """Contiguous mission-state runs with their durations."""
    runs: list[dict] = []
    for tick in ticks:
        state = tick.get("mission_state") or "-"
        t_ms = float(tick.get("t_ms") or 0.0)
        if runs and runs[-1]["state"] == state:
            runs[-1]["end_ms"] = t_ms
            runs[-1]["ticks"] += 1
        else:
            runs.append(
                {"state": state, "start_ms": t_ms, "end_ms": t_ms, "ticks": 1}
            )
    return runs


def zone_timeline(ticks: list[dict]) -> list[dict]:
    """Contiguous ``graph_name`` runs: where the run was, when, how far.

    Each run carries ``walked``, the world units covered during THAT visit —
    per visit, not per zone, because a run that crosses a street twice did
    two walks and reporting the sum on both lines is a lie on each. A step
    only counts when it is walking: a single-step jump past
    ``DISTANCE_STEP_MAX_UNITS`` is a teleport or a misread, a pair separated
    by more than ``TRAIL_BREAK_MS`` says nothing about the path between
    them, and a zone change resets the reference because positions in
    different zones are different coordinate frames.
    """
    runs: list[dict] = []
    previous_pose: tuple[float, float, float] | None = None  # t, x, y
    for tick in ticks:
        zone = tick.get("graph_name") or "-"
        t_ms = float(tick.get("t_ms") or 0.0)
        if runs and runs[-1]["zone"] == zone:
            runs[-1]["end_ms"] = t_ms
            runs[-1]["ticks"] += 1
        else:
            runs.append(
                {
                    "zone": zone,
                    "start_ms": t_ms,
                    "end_ms": t_ms,
                    "ticks": 1,
                    "walked": 0.0,
                }
            )
            previous_pose = None
        position = tick.get("position")
        if position is None:
            continue
        x, y = float(position[0]), float(position[1])
        if previous_pose is not None:
            step = math.hypot(x - previous_pose[1], y - previous_pose[2])
            if (
                step <= DISTANCE_STEP_MAX_UNITS
                and t_ms - previous_pose[0] <= TRAIL_BREAK_MS
            ):
                runs[-1]["walked"] += step
        previous_pose = (t_ms, x, y)
    return runs


def coordinate_digest(ticks: list[dict]) -> dict:
    total = len(ticks)
    if not total:
        return {"ticks": 0, "ready": 0.0, "lost": 0.0, "reckoned": 0.0}

    def fraction(test) -> float:
        return sum(1 for tick in ticks if test(tick)) / total

    return {
        "ticks": total,
        "ready": fraction(lambda t: (t.get("fix") or {}).get("ready")),
        "lost": fraction(_tick_lost),
        "reckoned": fraction(
            lambda t: (t.get("fix") or {}).get("dead_reckoned")
        ),
    }


def per_second_rows(ticks: list[dict], center_ms: float) -> list[dict]:
    """One row per second, kept only when something actually changed."""
    rows: list[dict] = []
    seen_seconds: set[int] = set()
    previous: tuple | None = None
    for tick in ticks:
        second = math.floor((float(tick.get("t_ms") or 0.0) - center_ms) / 1000.0)
        if second in seen_seconds:
            continue
        seen_seconds.add(second)
        signature = (
            tick.get("mission_state"),
            _keys_text(tick),
            _short_status(tick.get("status")),
        )
        if signature == previous:
            continue
        previous = signature
        rows.append(
            {
                "second": second,
                "state": signature[0] or "-",
                "keys": signature[1],
                "status": signature[2],
            }
        )
    return rows


def notable_lines(ticks: list[dict]) -> list[str]:
    lines: list[str] = []
    detections = [
        len(tick["detections"])
        for tick in ticks
        if tick.get("detections") is not None
    ]
    if detections:
        peak = max(detections)
        lines.append(
            f"detections: {len(detections)} detector ticks, mean "
            f"{statistics.fmean(detections):.1f}, peak {peak}"
            + (
                f" (on {sum(1 for n in detections if n == peak)} tick(s))"
                if peak
                else ""
            )
        )
    threats = [
        (tick.get("avoidance") or {}).get("total_threat") or 0.0
        for tick in ticks
        if tick.get("avoidance")
    ]
    if threats and max(threats) > 0.0:
        blocked = sum(
            1 for tick in ticks if (tick.get("avoidance") or {}).get("blocked")
        )
        lines.append(
            f"avoidance: peak threat {max(threats):.2f}, forward blocked on "
            f"{blocked} tick(s)"
        )
    battle_ticks = sum(1 for tick in ticks if tick.get("battle"))
    if battle_ticks:
        lines.append(f"battle: {battle_ticks} tick(s) flagged in battle")
    loops = [
        float(tick["loop_ms"])
        for tick in ticks
        if tick.get("loop_ms") is not None
    ]
    if loops:
        lines.append(
            f"loop: mean {statistics.fmean(loops):.0f} ms, max "
            f"{max(loops):.0f} ms"
        )
    dropped = sum(1 for tick in ticks if tick.get("frame_dropped"))
    if dropped:
        lines.append(f"frames: {dropped} tick(s) dropped a frame to the queue")
    return lines


# --------------------------------------------------------------------------
# The gap scan
# --------------------------------------------------------------------------


def classify_scene(image) -> str:
    """``black`` / ``void`` / ``world`` for one frame.

    The question a filmstrip cannot answer for the stretch it skipped is
    "was anything even being DRAWN", and it has two failure shapes rather
    than one. A TRANSITION is near-black; a camera stuck inside geometry is
    bright and FEATURELESS, so brightness alone calls it world and edge
    density alone calls a loading screen a void. Both are asked, brightness
    first, because a black frame has no edges either.
    """
    import cv2 as cv

    small = cv.resize(image, (160, 120), interpolation=cv.INTER_AREA)
    grey = (
        cv.cvtColor(small, cv.COLOR_BGR2GRAY)
        if small.ndim == 3
        else small
    )
    if float(grey.mean()) < SCENE_BLACK_BRIGHTNESS:
        return "black"
    magnitude = cv.magnitude(
        cv.Sobel(grey, cv.CV_32F, 1, 0), cv.Sobel(grey, cv.CV_32F, 0, 1)
    )
    if float((magnitude > SCENE_EDGE_THRESHOLD).mean()) < SCENE_VOID_EDGE_FRAC:
        return "void"
    return "world"


@dataclass
class GapReport:
    """What the machine saw between two cells that no cell can show."""

    start_ms: float
    end_ms: float
    seconds: float
    frames_scanned: int
    scene_runs: list[tuple[str, float, float]]
    worst_scene: tuple[str, float] | None
    state_flips: int
    zone_changes: int
    lost_seconds: float
    gross_units: float
    net_units: float | None
    jump_units: float
    no_keys_units: float
    #: ``(verdict, one-line description)`` of an ``entry_crossing`` inside
    #: this gap, when one is there to explain the relocation.
    crossing: tuple[str, str] | None = None
    flags: list[str] = field(default_factory=list)

    @property
    def center_ms(self) -> float:
        return (self.start_ms + self.end_ms) / 2.0


def _merged_intervals(
    intervals: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def _scene_runs(
    frame_samples: list[tuple[float, str]]
) -> list[tuple[str, float, float]]:
    runs: list[list] = []
    for t_ms, scene in sorted(frame_samples, key=lambda item: item[0]):
        if runs and runs[-1][0] == scene:
            runs[-1][2] = float(t_ms)
        else:
            runs.append([scene, float(t_ms), float(t_ms)])
    return [(scene, start, end) for scene, start, end in runs]


def grants_scene_grace(from_state: str, to_state: str) -> bool:
    """May a change between these two states excuse a non-world scene?

    Only if one END of it is a state the game repaints the screen FOR. A
    recovery is a consequence, never an excuse — see
    ``GAP_SCENE_EXPECTED_STATES``.
    """
    return (
        from_state in GAP_SCENE_EXPECTED_STATES
        or to_state in GAP_SCENE_EXPECTED_STATES
    )


def scan_gap(
    prev_t_ms: float,
    t_ms: float,
    gap_ticks: list[dict],
    frame_samples: list[tuple[float, str]],
    state_changes: list[tuple[float, str, str]],
    crossing: tuple[str, str] | None = None,
) -> GapReport:
    """Summarise one un-sheeted stretch. Pure: no cv2, no disk.

    Classification happens in the caller and arrives as ``frame_samples``
    (``(t_ms, scene class)``), which is what keeps the judgement — the part
    that has rules worth testing — free of both. ``state_changes`` arrives as
    ``(t_ms, from label, to label)`` rather than as bare times because WHICH
    change it was decides whether it excuses anything.

    **A non-world scene near an EXPECTED transition is not an anomaly, and a
    non-world scene near a RECOVERY is the anomaly itself.** A tunnel, a door
    or a battle repaints the screen on purpose, so the longest non-world run
    is scored on the seconds of it falling outside +/-
    ``GAP_TRANSITION_GRACE_MS`` of every QUALIFYING change; a change into
    RESET or RECOVER STUCK grants nothing, because it is caused by the very
    pixels under examination.
    """
    seconds = max(0.0, (float(t_ms) - float(prev_t_ms)) / 1000.0)
    runs = _scene_runs(frame_samples)

    worst_scene: tuple[str, float] | None = None
    non_world = [run for run in runs if run[0] != "world"]
    if non_world:
        scene, start, end = max(non_world, key=lambda run: run[2] - run[1])
        grace = _merged_intervals(
            [
                (
                    float(change) - GAP_TRANSITION_GRACE_MS,
                    float(change) + GAP_TRANSITION_GRACE_MS,
                )
                for change, from_state, to_state in state_changes
                if grants_scene_grace(from_state, to_state)
            ]
        )
        explained = sum(
            max(0.0, min(end, window_end) - max(start, window_start))
            for window_start, window_end in grace
        )
        worst_scene = (scene, max(0.0, (end - start) - explained) / 1000.0)

    state_flips = 0
    zone_changes = 0
    lost_ms = 0.0
    gross_units = 0.0
    jump_units = 0.0
    no_keys_units = 0.0
    relocation_explained = False
    poses: list[tuple[str | None, float, float]] = []
    previous_state = _UNSET
    previous_zone = _UNSET
    previous_pose: tuple | None = None  # t, x, y, keys were idle
    previous_tick: dict | None = None

    for tick in gap_ticks:
        tick_t = float(tick.get("t_ms") or 0.0)
        state = tick.get("mission_state")
        label = _scene_state_label(state, bool(tick.get("battle")))
        zone = map_zone_key(tick)
        if previous_state is not _UNSET and state != previous_state:
            state_flips += 1
        if previous_zone is not _UNSET and zone != previous_zone:
            zone_changes += 1
            # Different zones are different coordinate frames, so the step
            # across a crossing is not distance walked (zone_timeline's rule).
            previous_pose = None
        previous_state = state
        previous_zone = zone
        if label in GAP_RELOCATION_EXPLAINED_STATES:
            relocation_explained = True

        if previous_tick is not None and _tick_lost(previous_tick):
            lost_ms += tick_t - float(previous_tick.get("t_ms") or 0.0)
        previous_tick = tick

        position = tick.get("position")
        if position is None:
            continue
        x, y = float(position[0]), float(position[1])
        idle_keys = _keys_text(tick) == "none"
        poses.append((zone, x, y))
        if previous_pose is not None:
            step = math.hypot(x - previous_pose[1], y - previous_pose[2])
            # A pair further apart than TRAIL_BREAK_MS says nothing about the
            # path between them, so it is neither walking nor a teleport; the
            # steps `gross_units` REFUSES are exactly the teleports, and the
            # biggest refused step is the relocation's magnitude.
            if tick_t - previous_pose[0] <= TRAIL_BREAK_MS:
                if step <= DISTANCE_STEP_MAX_UNITS:
                    gross_units += step
                    # BOTH ends must be key-free: a step out of a held key is
                    # the toon still carrying the bot's own last command.
                    if idle_keys and previous_pose[3]:
                        no_keys_units += step
                else:
                    jump_units = max(jump_units, step)
        previous_pose = (tick_t, x, y, idle_keys)

    net_units: float | None = None
    if poses:
        # Net displacement is only meaningful within ONE frame, so it is
        # measured in the frame the gap ENDS in — the one the later cell,
        # and everything after it, is read in.
        last_zone = poses[-1][0]
        same = [(x, y) for zone, x, y in poses if zone == last_zone]
        if len(same) >= 2:
            net_units = math.hypot(
                same[-1][0] - same[0][0], same[-1][1] - same[0][1]
            )

    flags: list[str] = []
    if worst_scene is not None and worst_scene[1] >= GAP_SCENE_FLAG_SECONDS:
        flags.append(f"scene {worst_scene[0]} {worst_scene[1]:.0f}s")
    if (
        gross_units >= GAP_CHURN_GROSS_UNITS
        and net_units is not None
        and net_units <= GAP_CHURN_NET_UNITS
    ):
        flags.append("churn in place")
    if jump_units >= GAP_TELEPORT_FLAG_UNITS and not relocation_explained:
        # **Say what it WAS.** A relocation the run itself judged and named
        # is a zone crossing, not a client desync, and calling it "teleport
        # w/o reset" misleads anyone who trusts the words — measured on
        # recordings/20260808-183921-flight, where BOTH teleport flags sat on
        # gaps holding an `entry_crossing` event. The verdict still decides
        # whether it is worth zooming: `expected` is the run working, and
        # anything else is a crossing that went wrong and keeps its flag.
        if crossing is None:
            flags.append("teleport w/o reset")
        elif crossing[0] != "expected":
            flags.append(f"crossing: {crossing[1]}")
    if no_keys_units >= GAP_NO_KEYS_UNITS and not relocation_explained:
        flags.append("moved w/o keys")

    return GapReport(
        start_ms=float(prev_t_ms),
        end_ms=float(t_ms),
        seconds=seconds,
        frames_scanned=len(frame_samples),
        scene_runs=runs,
        worst_scene=worst_scene,
        state_flips=state_flips,
        zone_changes=zone_changes,
        lost_seconds=lost_ms / 1000.0,
        gross_units=gross_units,
        net_units=net_units,
        jump_units=jump_units,
        no_keys_units=no_keys_units,
        crossing=crossing,
        flags=flags,
    )


def gap_caption(report: GapReport) -> str:
    """The one caption line a gap earns on the cell that FOLLOWS it.

    ``>>`` reads as the event markers do; ``!!`` is the one thing on a sheet
    that says "this is not a summary, go and look".
    """
    # The flags lead, and the no-keys one carries its magnitude rather than
    # being repeated as a separate part.
    detailed = f"moved w/o keys {report.no_keys_units:.0f}u"
    parts: list[str] = [
        detailed if flag == "moved w/o keys" else flag for flag in report.flags
    ]
    if report.gross_units >= 1.0:
        net = (
            f"/{report.net_units:.0f}u net"
            if report.net_units is not None
            else ""
        )
        parts.append(f"{report.gross_units:.0f}u gross{net}")
    if report.jump_units > 0.0:
        parts.append(f"teleported {report.jump_units:.0f}u")
    if (
        report.jump_units >= GAP_TELEPORT_FLAG_UNITS
        and report.crossing is not None
        and report.crossing[0] == "expected"
    ):
        parts.append("crossed as planned")
    if report.no_keys_units >= GAP_NO_KEYS_UNITS and detailed not in parts:
        parts.append(detailed)
    if report.state_flips:
        parts.append(
            f"{report.state_flips} state flip"
            + ("s" if report.state_flips != 1 else "")
        )
    if report.zone_changes:
        parts.append(
            f"{report.zone_changes} zone change"
            + ("s" if report.zone_changes != 1 else "")
        )
    if report.lost_seconds >= 1.0:
        parts.append(f"lost {report.lost_seconds:.0f}s")
    if report.worst_scene is not None and not any(
        part.startswith("scene ") for part in parts
    ):
        scene, unexplained = report.worst_scene
        if unexplained >= 1.0:
            parts.append(f"{scene} {unexplained:.0f}s")
    prefix = "!!" if report.flags else ">>"
    body = " | ".join(parts) if parts else "quiet"
    return f"{prefix} gap {report.seconds:.0f}s: {body}"


def _subsample(items: list, limit: int) -> list:
    """At most ``limit`` items, evenly spread, ends kept."""
    if limit <= 0 or len(items) <= limit:
        return list(items)
    step = len(items) / float(limit)
    return [items[min(len(items) - 1, int(index * step))] for index in range(limit)]


def annotate_gaps(
    directory: Path,
    plan: WatchPlan,
    ticks: list[dict],
    available_frames: set[str] | None = None,
    events: list[Event] | None = None,
    *,
    min_seconds: float = GAP_MIN_SECONDS,
) -> WatchPlan:
    """Post-pass: one gap line per cell, plus ``plan.gap_reports``.

    Kept OUT of ``plan_window``, which stays pure — this reads frames off
    disk and runs cv2 over them, which is exactly what the plan must not do
    if caption content is to stay unit-testable.

    Every gap is scanned inside its own ``try``: this is diagnostics hung
    off a sheet, and a sheet must never be lost to it.
    """
    reports: list[GapReport] = []
    for index in range(1, len(plan.cells)):
        earlier, later = plan.cells[index - 1], plan.cells[index]
        if later.t_ms - earlier.t_ms < min_seconds * 1000.0:
            continue
        try:
            report = _scan_one_gap(
                directory, earlier, later, ticks, available_frames,
                events or [],
            )
        except Exception:  # noqa: BLE001 - diagnostics must not lose a sheet
            continue
        reports.append(report)
        later.caption.append(gap_caption(report))
        if report.flags:
            later.flagged = True
    plan.gap_reports = reports
    return plan


def _scan_one_gap(
    directory: Path,
    earlier: Cell,
    later: Cell,
    ticks: list[dict],
    available_frames: set[str] | None,
    events: list[Event],
) -> GapReport:
    import cv2 as cv

    directory = Path(directory)
    gap_ticks = [
        tick
        for tick in ticks
        if earlier.t_ms < float(tick.get("t_ms") or 0.0) <= later.t_ms
    ]
    # The grace window reaches past the gap on both sides: a tunnel entered a
    # second BEFORE the earlier cell explains the black screen inside it.
    context = [
        tick
        for tick in ticks
        if earlier.t_ms - GAP_TRANSITION_GRACE_MS
        <= float(tick.get("t_ms") or 0.0)
        <= later.t_ms + GAP_TRANSITION_GRACE_MS
    ]

    shown = {earlier.frame, later.frame}
    candidates: list[tuple[float, str]] = []
    for tick in ticks:
        tick_t = float(tick.get("t_ms") or 0.0)
        if not earlier.t_ms < tick_t < later.t_ms:
            continue
        name = tick.get("frame")
        if not name or name in shown:
            continue
        if available_frames is not None and name not in available_frames:
            continue
        candidates.append((tick_t, name))

    samples: list[tuple[float, str]] = []
    for tick_t, name in _subsample(candidates, GAP_SCAN_MAX_FRAMES):
        try:
            image = cv.imread(str(directory / name))
            if image is None:
                continue
            samples.append((tick_t, classify_scene(image)))
        except Exception:  # noqa: BLE001 - an unreadable frame is skipped
            continue

    return scan_gap(
        earlier.t_ms, later.t_ms, gap_ticks, samples,
        _state_change_edges(context),
        crossing=_crossing_in(events, earlier.t_ms, later.t_ms),
    )


def _crossing_in(
    events: list[Event], start_ms: float, end_ms: float
) -> tuple[str, str] | None:
    """The ``entry_crossing`` verdict explaining this gap, if the run judged one.

    **A crossing event PRECEDES the relocation it explains**, so the search
    reaches `GAP_TRANSITION_GRACE_MS` back before the gap: the event is
    emitted at the BLACKOUT, and the pose only jumps when the panel re-reads
    on the far side seconds later. Measured on
    ``recordings/20260808-183921-flight``, whose two crossings land on
    opposite sides of that boundary — the first exactly on its gap's first
    tick, the second **16 ms before** its gap begins, in a 203 ms sliver
    between two adjacent cells that is far too short to earn a gap report of
    its own. Without the lookback the second reads "teleport w/o reset" for
    a crossing the run named four seconds earlier.

    The LAST such event wins, because the nearest one to the jump is the one
    that caused it.
    """
    for event in reversed(events):
        if event.kind != "entry_crossing":
            continue
        if not start_ms - GAP_TRANSITION_GRACE_MS <= event.t_ms <= end_ms:
            continue
        verdict = str(_pick(event.data, "verdict") or "unknown")
        # The event's own sentence beats a key=value dump of it; the summary
        # is the fallback for a shape this does not know.
        detail = _pick(event.data, "detail", "reason")
        return verdict, _compact(detail or event.summary, 70)
    return None


# --------------------------------------------------------------------------
# summary.md
# --------------------------------------------------------------------------


def build_summary(
    directory: Path,
    manifest: dict,
    plan: WatchPlan,
    sheet_names: list[str],
    *,
    events_present: bool,
) -> str:
    window = plan.window
    ticks = plan.window_ticks
    lines: list[str] = []
    lines.append(f"# {Path(directory).name} — {window.label}")
    lines.append("")
    lines.append(f"**{window.title}**")
    lines.append("")
    incident = window.incident
    if incident is not None:
        origin = "events.jsonl" if incident.source == "event" else (
            "synthesized from telemetry (no events.jsonl in this recording)"
        )
        lines.append(
            f"- trigger: `{incident.kind}` — "
            f"{incident.full_summary or incident.summary}"
        )
        lines.append(f"- source: {origin}")
    lines.append(
        f"- window: t_ms {window.start_ms:.0f} .. {window.end_ms:.0f} "
        f"({window.span_ms / 1000.0:.1f} s around {window.center_ms:.0f})"
    )
    if plan.run_t0 is not None:
        # Cell captions carry `[run +Ns]`; this is what converts any t_ms in
        # this file into the same clock.
        lines.append(
            f"- run t0 = {plan.run_t0:.0f} (a cell's `[run +Ns]` is "
            f"`(t_ms - run t0) / 1000`)"
        )
    lines.append(
        f"- telemetry ticks in window: {len(ticks)}; frames sampled: "
        f"{len(plan.cells)}"
    )
    if manifest.get("entry_point"):
        lines.append(f"- entry point: `{manifest['entry_point']}`")
    if manifest.get("mode"):
        note = (
            " (frames are ~1/s keyframes except inside a pin)"
            if manifest["mode"] == "flight"
            else ""
        )
        lines.append(f"- recording mode: `{manifest['mode']}`{note}")
    if manifest.get("git_rev"):
        lines.append(f"- git rev: `{manifest['git_rev']}`")
    if plan.note:
        lines.append(f"- NOTE: {plan.note}")
    lines.append("")

    lines.append("## Events in window")
    lines.append("")
    if not events_present:
        lines.append(
            "_No `events.jsonl` in this recording — everything below is "
            "read off `telemetry.jsonl`._"
        )
    elif not plan.window_events:
        lines.append("_No events landed inside this window._")
    else:
        lines.append("| rel | t_ms | kind | summary |")
        lines.append("| ---: | ---: | --- | --- |")
        for event in plan.window_events:
            rel = (event.t_ms - window.center_ms) / 1000.0
            summary = event.full_summary.replace("|", "\\|")
            lines.append(
                f"| {rel:+.2f}s | {event.t_ms:.0f} | `{event.kind}` | "
                f"{summary} |"
            )
    lines.append("")

    lines.append("## Telemetry digest")
    lines.append("")
    runs = state_timeline(ticks)
    if runs:
        lines.append("State timeline:")
        lines.append("")
        for run in runs:
            rel = (run["start_ms"] - window.center_ms) / 1000.0
            duration = (run["end_ms"] - run["start_ms"]) / 1000.0
            lines.append(
                f"- `{rel:+.1f}s` **{run['state']}** for {duration:.1f}s "
                f"({run['ticks']} ticks)"
            )
        lines.append("")

    coordinates = coordinate_digest(ticks)
    if coordinates["ticks"]:
        lines.append(
            f"Coordinates: ready {coordinates['ready'] * 100:.0f}%, "
            f"lost/not-ready {coordinates['lost'] * 100:.0f}%, "
            f"dead-reckoned {coordinates['reckoned'] * 100:.0f}% "
            f"(of {coordinates['ticks']} ticks)"
        )
        lines.append("")

    rows = per_second_rows(ticks, window.center_ms)
    if rows:
        lines.append("Per-second changes (state / keys / status):")
        lines.append("")
        lines.append("| rel s | state | keys | status |")
        lines.append("| ---: | --- | --- | --- |")
        for row in rows:
            status = row["status"].replace("|", "\\|")
            lines.append(
                f"| {row['second']:+d} | {row['state']} | `{row['keys']}` | "
                f"{status} |"
            )
        lines.append("")

    notes = notable_lines(ticks)
    if notes:
        lines.append("Notable:")
        lines.append("")
        for note in notes:
            lines.append(f"- {note}")
        lines.append("")

    lines.append("## Sheets")
    lines.append("")
    if not sheet_names:
        lines.append("_No frames available for this window._")
    for name, cells in zip(sheet_names, plan.sheets):
        if not cells:
            continue
        first = cells[0].rel_ms / 1000.0
        last = cells[-1].rel_ms / 1000.0
        lines.append(
            f"- `{name}` — {len(cells)} cell(s), {first:+.1f}s .. {last:+.1f}s"
        )
        marks = [
            f"{cell.rel_ms / 1000.0:+.1f}s {event.kind}"
            for cell in cells
            for event in cell.events
        ]
        if marks:
            lines.append(f"  - events on this sheet: {'; '.join(marks)}")
    lines.append("")
    return "\n".join(lines)


def battle_rows(ticks: list[dict], events: list[Event]) -> list[dict]:
    """One row per fight: when, how long, and how it ended.

    ``recordings/20260808-183921-flight`` spent 47% of its run in BATTLE and
    the digest's whole account of that was "362 tick(s) flagged in battle" —
    which cannot show that a fight was won on screen and never banked, nor
    that a fourth started inside a stale BATTLE state. Events are preferred
    because only they carry the OUTCOME; telemetry gives times alone.

    **An unpaired start is the point, not an error case.** A battle_start
    with no battle_end after it is a fight the run never closed, and it
    renders as "never ended" rather than being dropped or paired with some
    later fight's end.
    """
    rows: list[dict] = []
    starts = [event for event in events if event.kind == "battle_start"]
    ends = [event for event in events if event.kind == "battle_end"]
    if starts or ends:
        pending: list[Event] = []
        for event in sorted(
            starts + ends, key=lambda item: item.t_ms
        ):
            if event.kind == "battle_start":
                pending.append(event)
                rows.append(
                    {"start_ms": event.t_ms, "end_ms": None, "outcome": None}
                )
            elif pending:
                start = pending.pop()
                for row in reversed(rows):
                    if row["start_ms"] == start.t_ms and row["end_ms"] is None:
                        row["end_ms"] = event.t_ms
                        row["outcome"] = event.full_summary
                        break
        rows.sort(key=lambda row: row["start_ms"])
        return rows

    run: dict | None = None
    for tick in ticks:
        t_ms = float(tick.get("t_ms") or 0.0)
        if tick.get("battle"):
            if run is None:
                run = {"start_ms": t_ms, "end_ms": t_ms, "outcome": None}
                rows.append(run)
            else:
                run["end_ms"] = t_ms
        else:
            run = None
    return rows


def _zoom_command(directory: Path, center_ms: float, span_s: float) -> str:
    """The command that opens a moment. FORWARD slashes, in both shells.

    A backslash path is a Windows-shell literal that Git Bash reads as escape
    characters, and a reader who has to repair a copied command has been
    handed homework; forward slashes work in PowerShell and cmd too.
    """
    return (
        f"python -m tools.watch_incident recordings/{Path(directory).name} "
        f"--around-ms {center_ms:.0f} --span {span_s:.0f} --map"
    )


def _run_level_flags(
    directory: Path,
    window: Window,
    ticks: list[dict],
    events: list[Event] = (),
) -> list[tuple[float, str, str]]:
    """``(sort key, bullet, command)`` for whole-timeline problems.

    Neither of these is visible to the gap scan, which only ever compares two
    adjacent cells: a FAILED stretch is a state the run should never rest in,
    and a long idle tail is the run STOPPING rather than finishing. The
    second is the one a filmstrip actively hides — a parked tail renders as
    page after page of the same picture, which reads as "nothing went
    wrong".
    """
    entries: list[tuple[float, str, str]] = []
    runs = state_timeline(ticks)
    for run in runs:
        if run["state"] != "FAILED":
            continue
        rel = (run["start_ms"] - window.center_ms) / 1000.0
        duration = (run["end_ms"] - run["start_ms"]) / 1000.0
        entries.append(
            (
                run["start_ms"],
                f"`{rel:+.1f}s` state FAILED at {rel:+.1f}s "
                f"({duration:.0f}s, {run['ticks']} ticks)",
                _zoom_command(directory, run["start_ms"], duration + 10.0),
            )
        )
    if runs:
        # **ANY state the run ends stuck in**, not only the quiet ones. The
        # rule began as IDLE/FAILED and that missed the worse case:
        # `20260808-183921-flight` ends in BATTLE from +277.2s to the last
        # tick — a fight the FSM never left, with a fourth battle running
        # inside the stale state. The last run in `state_timeline` is the
        # last tick's state by construction, so reaching the threshold IS
        # still being in it when the recording stopped.
        last = runs[-1]
        duration = (last["end_ms"] - last["start_ms"]) / 1000.0
        if duration >= TERMINAL_PARK_SECONDS:
            rel = (last["start_ms"] - window.center_ms) / 1000.0
            if last["state"] in ("IDLE", "FAILED"):
                bullet = (
                    f"run ends parked: {last['state']} for {duration:.0f}s "
                    f"(from {rel:+.1f}s)"
                )
            else:
                bullet = (
                    f"run ends in {last['state']} ({duration:.1f}s) — still "
                    f"active at the last tick"
                )
            entries.append(
                (
                    last["start_ms"],
                    f"`{rel:+.1f}s` {bullet}",
                    # Centred on the START: the interesting frames are the
                    # ones where it stopped, not the hour of standing still.
                    _zoom_command(directory, last["start_ms"], 20.0),
                )
            )

    # A fight that never closed. Counted rather than paired, because the
    # count is the claim: three starts and two ends means one fight is still
    # open however the pairing is argued.
    starts = [event for event in events if event.kind == "battle_start"]
    ends = [event for event in events if event.kind == "battle_end"]
    if len(starts) > len(ends):
        unmatched = starts[len(ends):][0]
        rel = (unmatched.t_ms - window.center_ms) / 1000.0
        entries.append(
            (
                unmatched.t_ms,
                f"`{rel:+.1f}s` battles started {len(starts)} / ended "
                f"{len(ends)} — a fight never closed",
                _zoom_command(directory, unmatched.t_ms, 30.0),
            )
        )
    return entries


def build_run_summary(
    directory: Path,
    manifest: dict,
    plan: WatchPlan,
    sheet_names: list[str],
    *,
    events_present: bool,
) -> str:
    """``run.md``: the whole-run digest a storyboard is read against.

    The narration order is behavioural on purpose — where the run went and
    what it was doing come before any counter, because the storyboard's
    reader is answering "what did the bot DO", not "what fired".
    """
    window = plan.window
    ticks = plan.window_ticks
    lines: list[str] = []
    lines.append(f"# {Path(directory).name} — storyboard")
    lines.append("")
    lines.append(f"**{window.title}**")
    lines.append("")
    if manifest.get("entry_point"):
        lines.append(f"- entry point: `{manifest['entry_point']}`")
    if manifest.get("mode"):
        note = (
            " (frames are ~1/s keyframes except inside a pin)"
            if manifest["mode"] == "flight"
            else ""
        )
        lines.append(f"- recording mode: `{manifest['mode']}`{note}")
    if manifest.get("git_rev"):
        lines.append(f"- git rev: `{manifest['git_rev']}`")
    lines.append(
        f"- telemetry ticks: {len(ticks)}; frames sampled: {len(plan.cells)}"
    )
    if plan.note:
        lines.append(f"- NOTE: {plan.note}")
    lines.append("")

    zones = zone_timeline(ticks)
    if zones:
        # BELIEVED, not went: the label is `graph_name`, which is the run's
        # own state. On recordings/20260809-011919 it reads
        # "barnacleboulevard for 233.7s" for a toon that stood in Donald's
        # Dock the whole time.
        lines.append("## Where the run believed it went")
        lines.append("")
        for run in zones:
            rel = (run["start_ms"] - window.center_ms) / 1000.0
            duration = (run["end_ms"] - run["start_ms"]) / 1000.0
            extra = (
                f", ~{run['walked']:.0f} units walked"
                if run["walked"] >= 1.0
                else ""
            )
            lines.append(
                f"- `{rel:+.1f}s` **{run['zone']}** for {duration:.1f}s "
                f"({run['ticks']} ticks{extra})"
            )
        lines.append("")

    # Everything worth a second look, in time order and each with the command
    # that opens it. Gap flags are what happened BETWEEN cells; the run-level
    # ones are what no gap can see, because they are properties of the whole
    # timeline rather than of any stretch between two samples.
    lines.append("## Zoom these")
    lines.append("")
    entries: list[tuple[float, str, str]] = []
    for report in plan.gap_reports:
        if not report.flags:
            continue
        entries.append(
            (
                report.start_ms,
                f"`{(report.start_ms - window.center_ms) / 1000.0:+.1f}s .. "
                f"{(report.end_ms - window.center_ms) / 1000.0:+.1f}s` "
                f"({report.seconds:.0f}s, {report.frames_scanned} frames "
                f"scanned) — {'; '.join(report.flags)}",
                _zoom_command(
                    directory, report.center_ms, report.seconds + 10.0
                ),
            )
        )
    entries.extend(
        _run_level_flags(directory, window, ticks, plan.window_events)
    )
    if not entries:
        lines.append("_Nothing flagged._")
    for _, bullet, command in sorted(entries, key=lambda item: item[0]):
        lines.append(f"- {bullet}")
        lines.append(f"  `{command}`")
    lines.append("")

    battles = battle_rows(ticks, plan.window_events)
    if battles:
        lines.append("## Battles")
        lines.append("")
        lines.append("| start | end | duration | outcome |")
        lines.append("| ---: | ---: | ---: | --- |")
        for row in battles:
            start_rel = (row["start_ms"] - window.center_ms) / 1000.0
            if row["end_ms"] is None:
                end_text, duration = "**never ended**", "-"
            else:
                end_text = f"{(row['end_ms'] - window.center_ms) / 1000.0:+.1f}s"
                duration = f"{(row['end_ms'] - row['start_ms']) / 1000.0:.1f}s"
            outcome = (row["outcome"] or "-").replace("|", "\\|")
            lines.append(
                f"| {start_rel:+.1f}s | {end_text} | {duration} | {outcome} |"
            )
        lines.append("")

    runs = state_timeline(ticks)
    if runs:
        lines.append("## State timeline")
        lines.append("")
        for run in runs:
            rel = (run["start_ms"] - window.center_ms) / 1000.0
            duration = (run["end_ms"] - run["start_ms"]) / 1000.0
            lines.append(
                f"- `{rel:+.1f}s` **{run['state']}** for {duration:.1f}s "
                f"({run['ticks']} ticks)"
            )
        lines.append("")

    coordinates = coordinate_digest(ticks)
    if coordinates["ticks"]:
        lines.append(
            f"Coordinates: ready {coordinates['ready'] * 100:.0f}%, "
            f"lost/not-ready {coordinates['lost'] * 100:.0f}%, "
            f"dead-reckoned {coordinates['reckoned'] * 100:.0f}% "
            f"(of {coordinates['ticks']} ticks)"
        )
        lines.append("")

    if events_present and plan.window_events:
        counts: dict[str, int] = {}
        for event in plan.window_events:
            counts[event.kind] = counts.get(event.kind, 0) + 1
        summary = ", ".join(
            f"{kind} x{count}" for kind, count in sorted(counts.items())
        )
        lines.append(
            f"Events: {len(plan.window_events)} ({summary}) — `--list` has "
            "the timeline; markers land on the cells below."
        )
        lines.append("")

    notes = notable_lines(ticks)
    if notes:
        lines.append("Notable:")
        lines.append("")
        for note in notes:
            lines.append(f"- {note}")
        lines.append("")

    lines.append("## Sheets")
    lines.append("")
    lines.append(
        "_Each cell is the game frame beside the model's map: walkable "
        "region, doors/tunnels, recorded route and goal, the last "
        f"~{TRAIL_SECONDS:.0f}s of poses as a trail, and the toon with its "
        "heading. The frame is what HAPPENED; the map is what the bot "
        "BELIEVED. Read them against each other. A `>> gap` line summarises "
        "what the machine saw between this cell and the previous one — the "
        "stretch no cell shows — and `!!` means zoom it. Every zone label "
        "here and above comes from the run's OWN state, so it can be wrong "
        "about where the toon is; the map's `pose off walkable - wrong "
        "zone?` caption is the tell._"
    )
    lines.append("")
    if not sheet_names:
        lines.append("_No frames available for this run._")
    for name, cells in zip(sheet_names, plan.sheets):
        if not cells:
            continue
        first = cells[0].rel_ms / 1000.0
        last = cells[-1].rel_ms / 1000.0
        zones_on_sheet: list[str] = []
        states_on_sheet: list[str] = []
        for cell in cells:
            zone = cell.tick.get("graph_name") or "-"
            state = cell.tick.get("mission_state") or "-"
            if zone not in zones_on_sheet:
                zones_on_sheet.append(zone)
            if state not in states_on_sheet:
                states_on_sheet.append(state)
        lines.append(
            f"- `{name}` — {len(cells)} cell(s), {first:+.1f}s .. "
            f"{last:+.1f}s | zones: {', '.join(zones_on_sheet)} | states: "
            f"{', '.join(states_on_sheet)}"
        )
        marks = [
            f"{cell.rel_ms / 1000.0:+.1f}s {event.kind}"
            for cell in cells
            for event in cell.events
        ]
        if marks:
            lines.append(f"  - events on this sheet: {'; '.join(marks)}")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

GUTTER = 6
MARGIN = 6
HEADER_HEIGHT = 24
CAPTION_LINE_HEIGHT = 15
CAPTION_PAD = 7
CAPTION_SCALE = 0.40
FALLBACK_FRAME_SIZE = (800, 600)
# Amber-red (BGR), for a flagged gap's caption line and its cell border. The
# only warm colour on a sheet, so it reads at thumbnail size.
GAP_FLAG_COLOUR = (0, 80, 255)


def _fit_text(text: str, max_width: int, scale: float) -> str:
    import cv2 as cv

    if not text:
        return ""
    font = cv.FONT_HERSHEY_SIMPLEX
    (width, _), _ = cv.getTextSize(text, font, scale, 1)
    if width <= max_width:
        return text
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        (width, _), _ = cv.getTextSize(text[:mid] + "..", font, scale, 1)
        if width <= max_width:
            low = mid
        else:
            high = mid - 1
    return text[:low] + ".."


def load_cell_image(directory: Path, cell: Cell, panel_roi, *, annotate: bool):
    """Read the cell's frame and put the bot's beliefs on it.

    The overlay is ``replay_recording.render_tick`` — the same drawing the
    ``--view`` stepper and ``--export-annotated`` use, from RECORDED
    telemetry, so no YOLO and no CUDA are involved. A frame that will not
    read, or an overlay that raises on some field a future recording adds,
    degrades to the raw frame rather than losing the cell.
    """
    import cv2 as cv

    if not cell.frame:
        return None
    path = Path(directory) / cell.frame
    # Checked rather than left to imread, whose failure path is a warning on
    # stderr: a dropped frame is ordinary (the recorder drops them when the
    # disk falls behind) and must not look like an error.
    if not path.is_file():
        return None
    image = cv.imread(str(path))
    if image is None:
        return None
    if annotate:
        try:
            from tools.replay_recording import render_tick

            image = render_tick(image, cell.tick, panel_roi, show_hud=False)
        except Exception:  # noqa: BLE001 - an overlay must never lose a cell
            pass
    return image


# Map panel palette (BGR). The toon dot, heading arrow and label colours are
# the dashboard's own, so a reader who knows one knows the other.
MAP_BACKGROUND = (24, 26, 30)
MAP_WALKABLE_FILL = (48, 60, 48)
MAP_WALKABLE_EDGE = (80, 130, 80)
MAP_DOOR = (0, 140, 255)
MAP_TUNNEL = (255, 200, 0)
MAP_ROUTE = (200, 120, 60)
MAP_GOAL = (0, 165, 255)
MAP_TRAIL = (0, 200, 255)
MAP_TOON = (255, 110, 50)
MAP_HEADING = (255, 210, 80)
MAP_TEXT = (200, 205, 215)
MAP_LABEL_COLOURS = {
    "npc": (176, 0, 176),
    "exit": (0, 112, 224),
    "expected-spawn": (208, 112, 0),
}


def map_zone_key(tick: dict) -> str | None:
    """The zone whose coordinate frame the tick's POSE is in.

    ``current_area`` (where the toon IS) outranks ``graph_name`` (the LEG's
    frame): the F1 panel reads in the frame of the zone the toon is standing
    in, and the two diverge whenever a cross-zone leg is loaded — a toon
    parked in the Donald's Dock playground with a Barnacle Boulevard leg
    would otherwise be drawn as a dot floating outside the leg's street.
    """
    area = tick.get("current_area") or {}
    return area.get("graph") or tick.get("graph_name")


class MapRenderer:
    """The model's map beside each frame: region, route, goal, trail, pose.

    This panel is why the storyboard exists at all. The frame overlay shows
    what perception SAW; nothing on it can show what navigation BELIEVED,
    because those beliefs live in world coordinates. Rendered side by side,
    the two failure shapes that fire no anomaly become one-glance judgments:
    a loop is a visible circle in the trail, and a toon pressing into a
    fence shows a frame full of fence beside a map whose pose sits in
    confident walkable green.

    Rules, each load-bearing:

    * **The region comes from ``WalkableRegion.load`` with a private cache**
      — never ``load_region``'s module-global one, which is keyed without
      ``world_dir`` and would let a test's stand-in world leak into (or out
      of) the real one.
    * **The viewport is centred on the pose at a fixed world span**, not
      fitted to the zone: fitted, a 790-unit street renders the follower's
      whole +/-20-unit envelope at three pixels and a looping trail as a
      dot. A cell with no pose (never localized in this zone yet) falls back
      to fitting the zone, which is the honest picture of "nowhere yet".
    * **The trail is same-zone only and breaks rather than bridges**: poses
      in different zones are different coordinate frames, and a segment
      drawn across a teleport, a reset or a telemetry gap would be a walk
      that never happened.
    * **A stale pose is drawn hollow.** A LOST cell still deserves a map
      (the last known pose within ``STALE_POSE_MAX_MS`` centres it), but a
      filled dot would claim the screen reported it there NOW.
    * **Everything degrades and nothing raises**: no zone recorded, no
      extracted world, no graph snapshot, a region that will not load — each
      renders a captioned panel, because a map must never lose a cell.
    """

    def __init__(
        self,
        manifest: dict,
        ticks: list[dict],
        *,
        span_units: float = MAP_SPAN_UNITS,
        trail_s: float = TRAIL_SECONDS,
        world_dir: Path | str | None = None,
    ) -> None:
        self.span_units = max(10.0, float(span_units))
        self.trail_ms = max(0.0, float(trail_s)) * 1000.0
        self.world_dir = world_dir
        self.snapshots = manifest.get("graph_snapshots") or {}
        self._regions: dict[str, object | None] = {}
        # The trail pool: every recorded pose, once, in time order.
        self._trail: list[tuple[float, str | None, float, float]] = []
        for tick in ticks:
            position = tick.get("position")
            if position is None:
                continue
            self._trail.append(
                (
                    float(tick.get("t_ms") or 0.0),
                    map_zone_key(tick),
                    float(position[0]),
                    float(position[1]),
                )
            )
        self._trail.sort(key=lambda item: item[0])
        self._trail_times = [item[0] for item in self._trail]
        # When the coordinate FRAME last changed, or was in the act of
        # changing: a pose read on one side of a crossing and drawn on the
        # other is off the walkable area for a second or two and means
        # nothing, so `WRONG_ZONE_QUIET_MS` after any of these the caption
        # holds its tongue.
        quiet: list[float] = []
        previous_key = _UNSET
        for tick in ticks:
            t_ms = float(tick.get("t_ms") or 0.0)
            key = map_zone_key(tick)
            if previous_key is not _UNSET and key != previous_key:
                quiet.append(t_ms)
            previous_key = key
            if tick.get("mission_state") in WRONG_ZONE_QUIET_STATES:
                quiet.append(t_ms)
        quiet.sort()
        self._frame_change_times = quiet

    def _near_a_frame_change(self, t_ms: float) -> bool:
        """Did the coordinate frame change in the last WRONG_ZONE_QUIET_MS?"""
        import bisect

        index = bisect.bisect_right(self._frame_change_times, t_ms)
        if index == 0:
            return False
        return t_ms - self._frame_change_times[index - 1] <= WRONG_ZONE_QUIET_MS

    # -- data --------------------------------------------------------------

    def _region(self, key: str):
        if key not in self._regions:
            region = None
            try:
                from ttbot.navigation.world_region import WalkableRegion

                region = WalkableRegion.load(key, self.world_dir)
            except Exception:  # noqa: BLE001 - a map must never lose a cell
                region = None
            self._regions[key] = region
        return self._regions[key]

    def _trail_points(
        self, key: str | None, t_ms: float
    ) -> list[tuple[float, float, float]]:
        """``(t_ms, x, y)`` for this zone inside the trailing window."""
        import bisect

        end = bisect.bisect_right(self._trail_times, t_ms)
        start = bisect.bisect_left(self._trail_times, t_ms - self.trail_ms)
        return [
            (item[0], item[2], item[3])
            for item in self._trail[start:end]
            if item[1] == key
        ]

    def _pose_for(
        self, tick: dict, key: str | None
    ) -> tuple[tuple[float, float] | None, bool]:
        """The pose to centre on, and whether the screen reports it NOW.

        A LOST tick can still carry a ``position`` — the recorder writes the
        last-known value along with the lost fix — and drawing that filled
        would claim a current report the screen never made. Hollow, like the
        stale-trail fallback, with no heading arrow.
        """
        position = tick.get("position")
        if position is not None:
            return (
                (float(position[0]), float(position[1])),
                not _tick_lost(tick),
            )
        t_ms = float(tick.get("t_ms") or 0.0)
        points = self._trail_points(key, t_ms)
        if points:
            point_t, x, y = points[-1]
            if t_ms - point_t <= STALE_POSE_MAX_MS:
                return (x, y), False
        return None, False

    # -- drawing -----------------------------------------------------------

    def render(self, tick: dict, width: int, height: int):
        import cv2 as cv
        import numpy as np

        panel = np.full((height, width, 3), MAP_BACKGROUND, dtype=np.uint8)

        def caption(text: str, *, line: int = 0) -> None:
            cv.putText(
                panel,
                _fit_text(text, width - 8, 0.34),
                (4, 12 + 12 * line),
                cv.FONT_HERSHEY_SIMPLEX,
                0.34,
                MAP_TEXT,
                1,
                cv.LINE_AA,
            )

        key = map_zone_key(tick)
        if not key:
            caption("no zone recorded")
            return panel
        # When the leg runs in a different frame than the toon stands in,
        # say so: the route cannot be drawn (wrong frame) and the reader
        # should know the map is the toon's zone, not the leg's.
        leg_graph = tick.get("graph_name")
        leg_note = (
            f"leg: {leg_graph}" if leg_graph and leg_graph != key else None
        )

        pose, pose_is_current = self._pose_for(tick, key)
        region = self._region(key)
        snapshot = self.snapshots.get(key)

        # Viewport: centred on the pose at a fixed span, else fitted.
        if pose is not None:
            center = pose
            scale = min(width, height) / self.span_units
        else:
            bounds = None
            if region is not None:
                bounds = region.bounds
            elif snapshot and snapshot.get("nodes"):
                xs = [float(node["x"]) for node in snapshot["nodes"]]
                ys = [float(node["y"]) for node in snapshot["nodes"]]
                bounds = (min(xs), min(ys), max(xs), max(ys))
            if bounds is None:
                caption(f"{key}: no map, no pose")
                return panel
            x0, y0, x1, y1 = bounds
            center = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
            scale = 0.9 * min(
                width / max(x1 - x0, 1.0), height / max(y1 - y0, 1.0)
            )

        def transform(point) -> tuple[int, int]:
            return (
                round(width / 2 + (float(point[0]) - center[0]) * scale),
                round(height / 2 - (float(point[1]) - center[1]) * scale),
            )

        node_points: dict[object, tuple[float, float]] = {}
        if snapshot:
            node_points = {
                node.get("id"): (float(node["x"]), float(node["y"]))
                for node in snapshot.get("nodes", [])
                if node.get("x") is not None
            }

        if region is not None:
            # The extracted world: walkable fill with the holes cut back
            # out, then the boundary line — the fence the frame can be
            # judged against.
            for poly in getattr(region, "polygons", ()) or ():
                exterior = np.array(
                    [transform(point) for point in poly["exterior"]],
                    dtype=np.int32,
                )
                if len(exterior) >= 3:
                    cv.fillPoly(panel, [exterior], MAP_WALKABLE_FILL)
                for hole in poly.get("holes", ()):
                    hole_px = np.array(
                        [transform(point) for point in hole], dtype=np.int32
                    )
                    if len(hole_px) >= 3:
                        cv.fillPoly(panel, [hole_px], MAP_BACKGROUND)
            for poly in getattr(region, "polygons", ()) or ():
                exterior = np.array(
                    [transform(point) for point in poly["exterior"]],
                    dtype=np.int32,
                )
                if len(exterior) >= 3:
                    cv.polylines(
                        panel, [exterior], True, MAP_WALKABLE_EDGE, 1,
                        cv.LINE_AA,
                    )
                for hole in poly.get("holes", ()):
                    hole_px = np.array(
                        [transform(point) for point in hole], dtype=np.int32
                    )
                    if len(hole_px) >= 3:
                        cv.polylines(
                            panel, [hole_px], True, MAP_WALKABLE_EDGE, 1,
                            cv.LINE_AA,
                        )
            for door in getattr(region, "doors", ()) or ():
                x, y = transform(door.position)
                cv.rectangle(
                    panel, (x - 2, y - 2), (x + 2, y + 2), MAP_DOOR, -1
                )
            for tunnel in getattr(region, "tunnels", ()) or ():
                cv.circle(
                    panel, transform(tunnel.position), 4, MAP_TUNNEL, 1,
                    cv.LINE_AA,
                )
            for name, point in sorted(
                getattr(region, "labels", {}).items()
            ):
                colour = MAP_LABEL_COLOURS.get(name, MAP_TEXT)
                cv.circle(panel, transform(point), 3, colour, -1, cv.LINE_AA)
            caption(key)
        elif node_points:
            # Hand-graph fallback for a zone with no extracted world — the
            # graph IS what such a leg is driven on, and the caption keeps a
            # fallback from being mistaken for the model.
            for edge in snapshot.get("edges", []):
                start = node_points.get(edge.get("start"))
                end = node_points.get(edge.get("end"))
                if start is None or end is None:
                    continue
                cv.line(
                    panel, transform(start), transform(end),
                    MAP_WALKABLE_EDGE, 1, cv.LINE_AA,
                )
            for point in node_points.values():
                x, y = transform(point)
                cv.rectangle(
                    panel, (x - 1, y - 1), (x + 1, y + 1), MAP_TEXT, -1
                )
            caption(f"{key} (hand graph)")
        else:
            caption(f"{key} (no map)")
        note_line = 1
        if leg_note:
            caption(leg_note, line=note_line)
            note_line += 1
        # A pose nowhere near this zone's walkable area is worth SAYING: it
        # is what a coordinate frame mismatch looks like (the run believes a
        # zone the pose was never read in — seen live after a reset left
        # current_area unknown), and an unlabelled empty panel with a
        # floating dot cannot be told from a viewport over bare ground.
        if (
            region is not None
            and pose is not None
            and not self._near_a_frame_change(float(tick.get("t_ms") or 0.0))
        ):
            try:
                stranded = region.nearest_walkable(pose) is None
            except Exception:  # noqa: BLE001 - diagnosis must not lose a cell
                stranded = False
            if stranded:
                caption("pose off walkable - wrong zone?", line=note_line)

        # The recorded route and its goal: where the run MEANT to go.
        route_ids = tick.get("route_node_ids") or []
        route_points = [
            node_points[node_id]
            for node_id in route_ids
            if node_id in node_points
        ]
        if len(route_points) >= 2:
            polyline = np.array(
                [transform(point) for point in route_points], dtype=np.int32
            )
            cv.polylines(panel, [polyline], False, MAP_ROUTE, 1, cv.LINE_AA)
        if route_points:
            goal = transform(route_points[-1])
            goal = (
                min(max(goal[0], 5), width - 6),
                min(max(goal[1], 5), height - 6),
            )
            cv.circle(panel, goal, 5, MAP_GOAL, 2, cv.LINE_AA)

        # The trail: what the toon actually did for the last trail_s.
        points = self._trail_points(key, float(tick.get("t_ms") or 0.0))
        segment: list[tuple[int, int]] = []
        previous: tuple[float, float, float] | None = None

        def flush_segment() -> None:
            if len(segment) >= 2:
                cv.polylines(
                    panel,
                    [np.array(segment, dtype=np.int32)],
                    False,
                    MAP_TRAIL,
                    1,
                    cv.LINE_AA,
                )
            segment.clear()

        for point_t, x, y in points:
            if previous is not None and (
                point_t - previous[0] > TRAIL_BREAK_MS
                or math.hypot(x - previous[1], y - previous[2])
                > TRAIL_BREAK_UNITS
            ):
                flush_segment()
            segment.append(transform((x, y)))
            previous = (point_t, x, y)
        flush_segment()

        if pose is not None:
            center_px = transform(pose)
            if pose_is_current:
                cv.circle(panel, center_px, 5, MAP_TOON, -1, cv.LINE_AA)
            else:
                # Hollow: the last KNOWN pose, not a current report.
                cv.circle(panel, center_px, 5, MAP_TOON, 2, cv.LINE_AA)
            heading = tick.get("heading")
            if heading is not None and pose_is_current:
                # Game heading 270 deg = math 0 deg (+X); screen y is down.
                angle = math.radians((float(heading) + 90.0) % 360.0)
                tip = (
                    round(center_px[0] + 16 * math.cos(angle)),
                    round(center_px[1] - 16 * math.sin(angle)),
                )
                cv.arrowedLine(
                    panel, center_px, tip, MAP_HEADING, 2, cv.LINE_AA,
                    tipLength=0.4,
                )

        # Scale bar, bottom-right: 10 world units.
        bar = round(10.0 * scale)
        if 8 <= bar <= width - 16:
            y = height - 8
            cv.line(
                panel, (width - 8 - bar, y), (width - 8, y), MAP_TEXT, 1
            )
            cv.putText(
                panel,
                "10u",
                (width - 8 - bar, y - 4),
                cv.FONT_HERSHEY_SIMPLEX,
                0.3,
                MAP_TEXT,
                1,
                cv.LINE_AA,
            )
        return panel


def render_sheet(
    directory: Path,
    cells: list[Cell],
    *,
    header: str,
    panel_roi,
    cols: int,
    rows: int,
    sheet_width: int,
    annotate: bool = True,
    map_renderer: MapRenderer | None = None,
):
    """Compose one montage image from a sheet's cells.

    With a ``map_renderer`` each cell's image area splits into the game
    frame (left) and the model map (right): the frame is what happened, the
    map is what the bot believed, and putting them in one cell is what makes
    a belief-vs-world mismatch a single glance.
    """
    import cv2 as cv
    import numpy as np

    cell_width = (sheet_width - 2 * MARGIN - GUTTER * (cols - 1)) // cols
    if map_renderer is not None:
        map_width = max(40, round(cell_width * MAP_FRACTION))
        frame_width = cell_width - map_width - MAP_GUTTER
    else:
        map_width = 0
        frame_width = cell_width
    images = [
        load_cell_image(directory, cell, panel_roi, annotate=annotate)
        for cell in cells
    ]
    shape = next(
        (image.shape for image in images if image is not None), None
    )
    if shape is None:
        aspect = FALLBACK_FRAME_SIZE[1] / FALLBACK_FRAME_SIZE[0]
    else:
        aspect = shape[0] / shape[1]
    image_height = max(1, round(frame_width * aspect))
    caption_rows = max(3, max((len(cell.caption) for cell in cells), default=3))
    caption_height = CAPTION_PAD + CAPTION_LINE_HEIGHT * caption_rows
    cell_height = image_height + caption_height

    used_rows = max(1, math.ceil(len(cells) / cols)) if cells else 1
    used_rows = min(used_rows, rows)
    sheet_height = (
        HEADER_HEIGHT
        + 2 * MARGIN
        + used_rows * cell_height
        + GUTTER * (used_rows - 1)
    )
    sheet = np.full((sheet_height, sheet_width, 3), 22, dtype=np.uint8)
    cv.putText(
        sheet,
        _fit_text(header, sheet_width - 2 * MARGIN, 0.46),
        (MARGIN, 17),
        cv.FONT_HERSHEY_SIMPLEX,
        0.46,
        (235, 238, 242),
        1,
        cv.LINE_AA,
    )

    for index, cell in enumerate(cells):
        row, column = divmod(index, cols)
        if row >= used_rows:
            break
        x = MARGIN + column * (cell_width + GUTTER)
        y = HEADER_HEIGHT + MARGIN + row * (cell_height + GUTTER)
        image = images[index]
        if image is None:
            patch = np.full(
                (image_height, frame_width, 3), 45, dtype=np.uint8
            )
            cv.putText(
                patch,
                "frame missing",
                (10, image_height // 2),
                cv.FONT_HERSHEY_SIMPLEX,
                0.5,
                (120, 120, 140),
                1,
                cv.LINE_AA,
            )
        else:
            patch = cv.resize(
                image,
                (frame_width, image_height),
                interpolation=cv.INTER_AREA,
            )
        sheet[y : y + image_height, x : x + frame_width] = patch
        if map_renderer is not None:
            map_x = x + frame_width + MAP_GUTTER
            try:
                map_patch = map_renderer.render(
                    cell.tick, map_width, image_height
                )
            except Exception:  # noqa: BLE001 - a map must never lose a cell
                map_patch = np.full(
                    (image_height, map_width, 3),
                    MAP_BACKGROUND,
                    dtype=np.uint8,
                )
            sheet[y : y + image_height, map_x : map_x + map_width] = map_patch

        caption_top = y + image_height
        sheet[
            caption_top : caption_top + caption_height, x : x + cell_width
        ] = (38, 34, 30) if cell.marked else (30, 30, 34)
        for line_index, text in enumerate(cell.caption[:caption_rows]):
            colour = (
                GAP_FLAG_COLOUR
                if text.startswith("!!")
                else (90, 200, 255)
                if text.startswith(">>")
                else (225, 228, 234)
                if line_index == 0
                else (175, 182, 195)
            )
            cv.putText(
                sheet,
                _fit_text(text, cell_width - 8, CAPTION_SCALE),
                (x + 4, caption_top + CAPTION_PAD + CAPTION_LINE_HEIGHT * line_index),
                cv.FONT_HERSHEY_SIMPLEX,
                CAPTION_SCALE,
                colour,
                1,
                cv.LINE_AA,
            )
        # A flagged gap outranks an event marker: the marker says "something
        # was logged here" and the flag says "something happened that nothing
        # logged", which is the rarer and the more urgent of the two.
        border = (
            GAP_FLAG_COLOUR
            if cell.flagged
            else (60, 170, 250)
            if cell.marked
            else None
        )
        if border is not None:
            cv.rectangle(
                sheet,
                (x, y),
                (x + cell_width - 1, y + cell_height - 1),
                border,
                2,
            )
    return sheet


def render_watch(
    directory: Path,
    manifest: dict,
    plan: WatchPlan,
    *,
    events_present: bool,
    cols: int = DEFAULT_COLS,
    rows: int = DEFAULT_ROWS,
    sheet_width: int = DEFAULT_SHEET_WIDTH,
    annotate: bool = True,
    jpeg_quality: int = 85,
    map_renderer: MapRenderer | None = None,
    summary_fn=build_summary,
    summary_name: str = "summary.md",
) -> tuple[Path, list[Path]]:
    """Write the sheets and summary.md; returns the output dir and files.

    Everything lands under ``<recording>/watch/<label>/``. The recorded
    frames are never touched.
    """
    import cv2 as cv

    directory = Path(directory)
    output = directory / "watch" / plan.window.label
    output.mkdir(parents=True, exist_ok=True)
    # A re-render with fewer sheets must not leave the old ones lying about
    # for an agent to Read as part of this incident.
    for stale in output.glob("sheet_*.jpg"):
        stale.unlink()

    panel_roi = panel_roi_in_frame(manifest)
    written: list[Path] = []
    names: list[str] = []
    for index, cells in enumerate(plan.sheets):
        if not cells:
            continue
        header = (
            f"{directory.name}  {plan.window.label}  sheet {index + 1}/"
            f"{len(plan.sheets)}  "
            f"{cells[0].rel_ms / 1000.0:+.1f}s .. "
            f"{cells[-1].rel_ms / 1000.0:+.1f}s  |  {plan.window.title}"
        )
        sheet = render_sheet(
            directory,
            cells,
            header=header,
            panel_roi=panel_roi,
            cols=cols,
            rows=rows,
            sheet_width=sheet_width,
            annotate=annotate,
            map_renderer=map_renderer,
        )
        name = f"sheet_{index}.jpg"
        path = output / name
        if cv.imwrite(
            str(path), sheet, [int(cv.IMWRITE_JPEG_QUALITY), jpeg_quality]
        ):
            written.append(path)
            names.append(name)

    summary_path = output / summary_name
    summary_path.write_text(
        summary_fn(
            directory, manifest, plan, names, events_present=events_present
        ),
        encoding="utf-8",
    )
    return output, [summary_path, *written]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def copy_frame_at(
    directory: Path,
    ticks: list[dict],
    available: set[str] | None,
    run_seconds: float,
) -> int:
    """Copy the raw frame nearest ``run_seconds`` into ``watch/frames/``.

    A sheet cell is ~250 px wide, which is enough to see THAT the F1 bubble
    is clipped and not enough to read what it says — so the last step of
    every investigation is a full-resolution look, and this makes it one
    command instead of a timestamp hunt through the directory listing. The
    frame is COPIED BYTE FOR BYTE, never re-encoded and never annotated: it
    is the pixel truth the rest of the tool is arguing about, and a rendered
    version of it would be one more thing to disbelieve. Nothing is written
    outside ``watch/``, as everywhere else here.
    """
    import shutil

    directory = Path(directory)
    frames = frame_ticks(ticks, available)
    if not frames:
        print(f"No frames on disk in {directory}.")
        return 1
    run_t0 = float(ticks[0].get("t_ms") or 0.0)
    target = run_t0 + run_seconds * 1000.0
    times = [float(tick.get("t_ms") or 0.0) for tick in frames]
    tick = frames[_nearest_index(times, target)]
    t_ms = float(tick.get("t_ms") or 0.0)
    source = directory / tick["frame"]
    output = directory / "watch" / "frames"
    output.mkdir(parents=True, exist_ok=True)
    destination = output / tick["frame"]
    try:
        shutil.copyfile(source, destination)
    except OSError as error:
        print(f"Could not copy {source}: {error}")
        return 1
    print(
        f"run +{(t_ms - run_t0) / 1000.0:.1f}s  t_ms {t_ms:.0f}  "
        f"{tick.get('mission_state') or '-'}  "
        f"(asked for +{run_seconds:.1f}s, nearest frame is "
        f"{abs(t_ms - target) / 1000.0:.2f}s away)"
    )
    print(f"  copy:     {destination}")
    print(f"  original: {source}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("recording", type=Path, help="recording directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--list",
        action="store_true",
        help="print the numbered incident timeline (default)",
    )
    mode.add_argument(
        "--incident", type=int, default=None, help="render incident N"
    )
    mode.add_argument(
        "--around-ms",
        type=float,
        default=None,
        help="render a window centred on this telemetry t_ms",
    )
    mode.add_argument(
        "--storyboard",
        action="store_true",
        help="sheet the WHOLE run evenly (run.md + map-beside-frame cells)",
    )
    mode.add_argument(
        "--frame-at",
        type=float,
        default=None,
        metavar="RUN_SECONDS",
        help="copy the raw full-resolution frame nearest this many seconds "
             "into the run to watch/frames/ (no overlay, no resize)",
    )
    parser.add_argument(
        "--pre", type=float, default=DEFAULT_PRE_S,
        help="seconds before the incident (default: %(default)s)",
    )
    parser.add_argument(
        "--post", type=float, default=DEFAULT_POST_S,
        help="seconds after the incident (default: %(default)s)",
    )
    parser.add_argument(
        "--span", type=float, default=DEFAULT_SPAN_S,
        help="total seconds for --around-ms (default: %(default)s)",
    )
    parser.add_argument(
        "--cols", type=int, default=None,
        help=f"cells across (default: {DEFAULT_COLS}, "
             f"storyboard {STORYBOARD_COLS})",
    )
    parser.add_argument(
        "--rows", type=int, default=None,
        help=f"cells down (default: {DEFAULT_ROWS}, "
             f"storyboard {STORYBOARD_ROWS})",
    )
    parser.add_argument(
        "--sheet-width", type=int, default=DEFAULT_SHEET_WIDTH
    )
    parser.add_argument(
        "--max-sheets", type=int, default=None,
        help=f"cap on montage images (default: {DEFAULT_MAX_SHEETS}, "
             f"storyboard {STORYBOARD_MAX_SHEETS})",
    )
    parser.add_argument(
        "--cell-s", type=float, default=DEFAULT_CELL_S,
        help="storyboard: seconds of run per cell (default: %(default)s)",
    )
    parser.add_argument(
        "--trail-s", type=float, default=TRAIL_SECONDS,
        help="map panel: seconds of pose trail (default: %(default)s)",
    )
    parser.add_argument(
        "--map-span", type=float, default=MAP_SPAN_UNITS,
        help="map panel: world units across it (default: %(default)s)",
    )
    map_toggle = parser.add_mutually_exclusive_group()
    map_toggle.add_argument(
        "--map",
        action="store_true",
        help="add the map panel to an incident window",
    )
    map_toggle.add_argument(
        "--no-map",
        action="store_true",
        help="storyboard: drop the map panel",
    )
    parser.add_argument(
        "--world-dir", type=Path, default=None,
        help="override data/world for the map panel (tests, A/B)",
    )
    parser.add_argument(
        "--limit", type=int, default=200,
        help="--list: show at most N incidents (0 = all)",
    )
    parser.add_argument(
        "--no-annotate",
        action="store_true",
        help="skip the recorded-detection/bias overlay on each cell",
    )
    args = parser.parse_args(argv)

    directory = args.recording
    if not directory.is_dir():
        parser.error(f"not a recording directory: {directory}")
    manifest = load_manifest(directory)
    ticks = load_telemetry(directory)
    if not ticks:
        print(f"No telemetry found in {directory}.")
        return 1
    events = load_events(directory)
    incidents = build_incidents(ticks, events)
    available = frames_on_disk(directory)
    run_t0 = float(ticks[0].get("t_ms") or 0.0)

    if args.frame_at is not None:
        return copy_frame_at(directory, ticks, available, args.frame_at)

    storyboard = bool(args.storyboard)
    cols = args.cols if args.cols is not None else (
        STORYBOARD_COLS if storyboard else DEFAULT_COLS
    )
    rows = args.rows if args.rows is not None else (
        STORYBOARD_ROWS if storyboard else DEFAULT_ROWS
    )
    max_sheets = args.max_sheets if args.max_sheets is not None else (
        STORYBOARD_MAX_SHEETS if storyboard else DEFAULT_MAX_SHEETS
    )

    if (
        not storyboard
        and args.incident is None
        and args.around_ms is None
    ):
        limit = None if args.limit in (0, None) else args.limit
        print(
            format_incident_list(
                directory,
                ticks,
                events,
                incidents,
                limit=limit,
                manifest=manifest,
                available_frames=available,
            )
        )
        return 0

    cap_note: str | None = None
    if storyboard:
        window = window_for_run(ticks)
        max_sheets, cap_note = storyboard_sheets(
            window.span_ms / 1000.0,
            cell_s=args.cell_s,
            per_sheet=cols * rows,
            max_sheets=max_sheets,
        )
    elif args.incident is not None:
        if not incidents:
            print("No incidents in this recording.")
            return 1
        if not 0 <= args.incident < len(incidents):
            print(
                f"Incident {args.incident} out of range "
                f"(0..{len(incidents) - 1}); run --list."
            )
            return 1
        window = window_for_incident(
            incidents[args.incident], pre_s=args.pre, post_s=args.post
        )
    else:
        window = window_around(args.around_ms, span_s=args.span)

    plan = plan_window(
        ticks,
        events,
        window,
        cols=cols,
        rows=rows,
        max_sheets=max_sheets,
        available_frames=available,
        anchor_events=not storyboard,
        run_t0=run_t0,
    )
    if cap_note:
        plan.note = f"{plan.note} / {cap_note}" if plan.note else cap_note

    # The gap scan self-filters on GAP_MIN_SECONDS, so a dense incident window
    # — where consecutive cells are a fraction of a second apart — gets no
    # lines and pays only the comparison.
    annotate_gaps(directory, plan, ticks, available, events)

    # Maps ride on the storyboard by default and on an incident by request:
    # an incident window is often about perception, where the frame overlay
    # already carries the story, but a storyboard is about BEHAVIOUR.
    maps_on = (storyboard and not args.no_map) or args.map
    map_renderer = (
        MapRenderer(
            manifest,
            ticks,
            span_units=args.map_span,
            trail_s=args.trail_s,
            world_dir=args.world_dir,
        )
        if maps_on
        else None
    )

    summary_name = "run.md" if storyboard else "summary.md"
    output, files = render_watch(
        directory,
        manifest,
        plan,
        events_present=bool(events),
        cols=cols,
        rows=rows,
        sheet_width=args.sheet_width,
        annotate=not args.no_annotate,
        map_renderer=map_renderer,
        summary_fn=build_run_summary if storyboard else build_summary,
        summary_name=summary_name,
    )
    print(f"{window.title}")
    if plan.note:
        print(f"NOTE: {plan.note}")
    print(
        f"{len(plan.window_ticks)} tick(s), {len(plan.cells)} frame(s) "
        f"sampled into {len(plan.sheets)} sheet(s) -> {output}"
    )
    for path in files:
        print(f"  {path}")
    print(f"Read {summary_name} first, then the sheets in order.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
