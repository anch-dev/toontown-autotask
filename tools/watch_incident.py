"""Watch what the bot and the game did around a moment in a recording.

This is `replay_recording.py --view` for an AI agent instead of a human: an
agent pays real tokens per image, so the deliverable is NOT video and NOT a
folder of hundreds of annotated stills. It is a *small* number of montage
"filmstrip" sheets with the bot's beliefs burned into every cell, plus one
markdown digest — the whole incident understandable in about three file
Reads.

Two modes:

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
        return summarize_event(self)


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


def _compact(value, limit: int = 48) -> str:
    if isinstance(value, float):
        text = f"{value:.3g}"
    elif isinstance(value, (dict, list, tuple)):
        text = json.dumps(value, default=str, separators=(",", ":"))
    else:
        text = str(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 2] + ".."


def generic_summary(data: dict, limit: int = 120) -> str:
    """``key=value`` rendering for kinds this module has never heard of."""
    if not data:
        return ""
    parts = [f"{key}={_compact(value)}" for key, value in data.items()]
    text = " ".join(parts)
    return text if len(text) <= limit else text[: limit - 2] + ".."


def _with_reason(text: str, data: dict) -> str:
    reason = _pick(data, "reason", "why", "detail", "message", "note")
    if reason:
        return f"{text}: {_compact(reason, 80)}"
    return text


def summarize_event(event: Event) -> str:
    """One human line for an event.

    Known kinds get a shape-aware rendering; anything else — and any known
    kind whose expected keys are missing — falls through to the generic
    ``key=value`` dump, because the vocabulary is open by design.
    """
    data = event.data
    kind = event.kind

    if kind == "fsm_transition":
        # {"from", "to", "anomaly", "reason"}
        previous = _pick(data, "from", "prev", "previous", "old", "was")
        following = _pick(data, "to", "next", "new", "state")
        if previous is not None or following is not None:
            text = f"{previous or '?'}->{following or '?'}"
            anomaly = _pick(data, "anomaly")
            if anomaly:
                text += f" ({_compact(anomaly, 32)})"
            return _with_reason(text, data)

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
            return _with_reason(text, data)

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
                text += f": {_compact(reason, 60)}"
            span = _span_seconds(data)
            if span:
                text += f" (over {span:.1f}s)"
            detail = data.get("detail")
            if detail:
                text += f" [{_compact(detail, 40)}]"
            return text

    elif kind == "reset":
        # {"context", "result", "location"}
        context = _pick(data, "context", "cause", "trigger")
        result = _pick(data, "result", "outcome")
        location = _pick(data, "location", "landed")
        if context is not None or result is not None or location is not None:
            text = f"{_compact(context, 50) if context else '?'}" \
                   f"->{_compact(result, 30) if result else '?'}"
            if location:
                text += f" @ {_compact(location, 40)}"
            reason = _pick(data, "reason", "why", "detail")
            if reason:
                text += f": {_compact(reason, 50)}"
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
                bits.append(f"levels={_compact(data['levels'], 30)}")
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
                text += f": {_compact(leg, 60)}"
            return _with_reason(text, data)

    elif kind == "executor":
        # {"phase", "task", "detail"}
        phase = _pick(data, "phase", "state")
        task = _pick(data, "task")
        if phase is not None or task is not None:
            text = str(phase) if phase is not None else "?"
            if task is not None:
                text += f" {_compact(task, 60)}"
            return _with_reason(text, data)

    elif kind == "auto":
        # {"decision", "reason"}
        decision = _pick(data, "decision", "action", "choice")
        if decision is not None:
            return _with_reason(_compact(decision, 60), data)

    elif kind == "pin":
        # {"cause", "causes", "first_t_ms", "last_t_ms", "frames"} — a window
        # of DENSE frames on disk, so this is the one incident kind where a
        # montage is guaranteed footage. `causes` beats `cause`: a re-pin
        # EXTENDS the window rather than opening a second one, so the list is
        # everything that fired into this stretch.
        causes = data.get("causes")
        if isinstance(causes, (list, tuple)) and causes:
            text = " + ".join(_compact(cause, 40) for cause in causes[:3])
            if len(causes) > 3:
                text += f" (+{len(causes) - 3} more)"
        else:
            cause = _pick(data, "cause", "note", "reason")
            text = _compact(cause, 90) if cause is not None else ""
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
            return _compact(note, 110)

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

    return generic_summary(data)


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


@dataclass
class WatchPlan:
    window: Window
    cells: list[Cell]
    sheets: list[list[Cell]]
    window_ticks: list[dict]
    window_events: list[Event]
    note: str | None = None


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
    for target in ideal:
        if len(chosen) >= capacity:
            break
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


def caption_for(tick: dict, window: Window, events: list[Event]) -> list[str]:
    """The caption strip text for one cell; every field is null-tolerant."""
    rel = (float(tick.get("t_ms") or 0.0) - window.center_ms) / 1000.0
    # Line 2 carries the pose first and the leg second, so the truncation
    # that a narrow cell forces eats the leg (constant across the window)
    # rather than the coordinates. Line 3 is the status PHASE — the leg
    # prefix the status string repeats would otherwise fill the whole line.
    pose = _pose_text(tick)
    if tick.get("leg"):
        pose += f"   leg {tick.get('leg')}"
    lines = [
        f"{rel:+.1f}s  {tick.get('mission_state') or '-'}  "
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


def _state_change_times(ticks: list[dict]) -> list[float]:
    """Times worth a cell even if no event names them: state/battle edges."""
    times: list[float] = []
    previous_state = _UNSET
    previous_battle = _UNSET
    for tick in ticks:
        state = tick.get("mission_state")
        battle = bool(tick.get("battle"))
        changed = (previous_state is not _UNSET and state != previous_state) or (
            previous_battle is not _UNSET and battle != previous_battle
        )
        if changed:
            times.append(float(tick.get("t_ms") or 0.0))
        previous_state = state
        previous_battle = battle
    return times


def plan_window(
    ticks: list[dict],
    events: list[Event],
    window: Window,
    *,
    cols: int = DEFAULT_COLS,
    rows: int = DEFAULT_ROWS,
    max_sheets: int = DEFAULT_MAX_SHEETS,
    available_frames: set[str] | None = None,
) -> WatchPlan:
    """Everything about the window except the pixels.

    Pure by design: sampling and caption text are what regressions hide in,
    and both are asserted directly by the tests without rendering anything.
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
    anchors += [event.t_ms for event in window_events]
    anchors += _state_change_times(in_window)

    selected, note = select_cell_ticks(
        frame_ticks(ticks, available_frames),
        window,
        capacity=capacity,
        anchors_ms=anchors,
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
        cell.caption = caption_for(cell.tick, window, cell.events)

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
        lines.append(f"- trigger: `{incident.kind}` — {incident.summary}")
        lines.append(f"- source: {origin}")
    lines.append(
        f"- window: t_ms {window.start_ms:.0f} .. {window.end_ms:.0f} "
        f"({window.span_ms / 1000.0:.1f} s around {window.center_ms:.0f})"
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
            summary = event.summary.replace("|", "\\|")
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
):
    """Compose one montage image from a sheet's cells."""
    import cv2 as cv
    import numpy as np

    cell_width = (sheet_width - 2 * MARGIN - GUTTER * (cols - 1)) // cols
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
    image_height = max(1, round(cell_width * aspect))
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
                (image_height, cell_width, 3), 45, dtype=np.uint8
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
                (cell_width, image_height),
                interpolation=cv.INTER_AREA,
            )
        sheet[y : y + image_height, x : x + cell_width] = patch

        caption_top = y + image_height
        sheet[
            caption_top : caption_top + caption_height, x : x + cell_width
        ] = (38, 34, 30) if cell.marked else (30, 30, 34)
        for line_index, text in enumerate(cell.caption[:caption_rows]):
            colour = (
                (90, 200, 255)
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
        if cell.marked:
            cv.rectangle(
                sheet,
                (x, y),
                (x + cell_width - 1, y + cell_height - 1),
                (60, 170, 250),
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
        )
        name = f"sheet_{index}.jpg"
        path = output / name
        if cv.imwrite(
            str(path), sheet, [int(cv.IMWRITE_JPEG_QUALITY), jpeg_quality]
        ):
            written.append(path)
            names.append(name)

    summary_path = output / "summary.md"
    summary_path.write_text(
        build_summary(
            directory, manifest, plan, names, events_present=events_present
        ),
        encoding="utf-8",
    )
    return output, [summary_path, *written]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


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
    parser.add_argument("--cols", type=int, default=DEFAULT_COLS)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument(
        "--sheet-width", type=int, default=DEFAULT_SHEET_WIDTH
    )
    parser.add_argument(
        "--max-sheets", type=int, default=DEFAULT_MAX_SHEETS,
        help="cap on montage images per incident (default: %(default)s)",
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

    if args.incident is None and args.around_ms is None:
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

    if args.incident is not None:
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
        cols=args.cols,
        rows=args.rows,
        max_sheets=args.max_sheets,
        available_frames=available,
    )
    output, files = render_watch(
        directory,
        manifest,
        plan,
        events_present=bool(events),
        cols=args.cols,
        rows=args.rows,
        sheet_width=args.sheet_width,
        annotate=not args.no_annotate,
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
    print("Read summary.md first, then the sheets in order.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
