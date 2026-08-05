"""Offline replay and diagnosis of ``--record`` run recordings.

Consumes a recording directory produced by navigate_street.py or
navigate_mission.py (``manifest.json``, ``telemetry.jsonl``, and
``rec_<ms>.png`` frames) and offers three modes:

``--analyze`` (default)
    Print a diagnosis report: detection dropout events and how many were
    adjacent to the F1 coordinate-panel ROI (the FM-2 occlusion hypothesis),
    track continuity, avoidance response per threat episode, steering
    wobble, command-stream sanity, and coordinate health.

``--view``
    Interactive stepper over the saved frames with the recorded detections,
    threat boxes, panel ROI, bias arrow, and status overlaid.
    Space = play/pause, left/right arrows (or ,/.) = step, q/Escape = quit.

``--rerun``
    Re-run the CURRENT CogTracker + CogAvoider over the saved frames, write
    ``rerun.jsonl``, and print a recorded-vs-rerun comparison. This is the
    tuning loop: change avoidance constants or swap the model, re-run, and
    compare without a live session. Needs the YOLO runtime + CUDA; degrades
    to a clear message without them.

Examples:
  python replay_recording.py recordings/20260722-183000
  python replay_recording.py recordings/20260722-183000 --view
  python replay_recording.py recordings/20260722-183000 --rerun --conf 0.15
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from ttbot.navigation.cog_avoidance import info_bubble_zone

# Fallbacks for recordings whose manifest predates these fields; they match
# the coord-detector crops in filters.json and the 800x600 reference frame.
DEFAULT_PANEL_ROI = (411, 78, 537, 175)
DEFAULT_COORDINATE_FRAME_SIZE = (800, 600)
DEFAULT_PANEL_MARGIN = 20.0

Box = tuple[float, float, float, float]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def load_manifest(directory: Path) -> dict:
    path = directory / "manifest.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def load_telemetry(directory: Path) -> list[dict]:
    """Parse telemetry.jsonl, skipping any malformed (e.g. truncated) line."""
    path = directory / "telemetry.jsonl"
    ticks: list[dict] = []
    if not path.is_file():
        return ticks
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                ticks.append(record)
    return ticks


def panel_roi_in_frame(
    manifest: dict, *, margin: float = 0.0
) -> Box:
    """The coordinate-panel ROI scaled into recorded-frame pixels.

    The ROI is defined against the 800x600 coordinate reference frame; the
    recorded frames are the raw capture, which may be a different size.
    ``margin`` expands the rectangle on all sides (in frame pixels).
    """
    roi = manifest.get("panel_roi") or DEFAULT_PANEL_ROI
    coordinate_size = (
        manifest.get("coordinate_frame_size") or DEFAULT_COORDINATE_FRAME_SIZE
    )
    frame_size = manifest.get("frame_size") or coordinate_size
    scale_x = frame_size[0] / coordinate_size[0]
    scale_y = frame_size[1] / coordinate_size[1]
    x0, y0, x1, y1 = roi
    return (
        x0 * scale_x - margin,
        y0 * scale_y - margin,
        x1 * scale_x + margin,
        y1 * scale_y + margin,
    )


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


def box_iou(a: Box, b: Box) -> float:
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def box_center(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def center_distance(a: Box, b: Box) -> float:
    ax, ay = box_center(a)
    bx, by = box_center(b)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def rectangles_touch(a: Box, b: Box) -> bool:
    """True when two rectangles overlap or share an edge/corner."""
    return not (
        a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]
    )


# --------------------------------------------------------------------------
# Track association (IoU / center-distance, greedy)
# --------------------------------------------------------------------------


@dataclass
class Track:
    """One associated detection track over the detector timeline.

    ``entries`` are ``(detector_tick_position, box)`` where position counts
    only ticks whose ``detections`` field is non-null (the detector actually
    produced output — cached or fresh). A gap between consecutive entries is
    a dropout: the track existed before and after but not in between.
    """

    identifier: int
    entries: list[tuple[int, Box]] = field(default_factory=list)

    @property
    def first(self) -> int:
        return self.entries[0][0]

    @property
    def last(self) -> int:
        return self.entries[-1][0]

    @property
    def span(self) -> int:
        return self.last - self.first + 1

    @property
    def detection_rate(self) -> float:
        return len(self.entries) / self.span


def build_tracks(
    ticks: list[dict],
    *,
    iou_threshold: float = 0.1,
    center_threshold: float = 80.0,
    max_gap: int = 3,
) -> list[Track]:
    """Associate per-tick detections into tracks.

    A detection joins the best active track by IoU (preferred) or center
    distance; tracks unmatched for more than ``max_gap`` detector ticks are
    retired. Ticks with ``detections == null`` (the avoidance pipeline did
    not run) are excluded from the timeline entirely — absence there is not
    a dropout.
    """
    tracks: list[Track] = []
    active: list[Track] = []
    position = -1
    for tick in ticks:
        detections = tick.get("detections")
        if detections is None:
            continue
        position += 1
        boxes: list[Box] = [
            tuple(float(value) for value in row[:4]) for row in detections
        ]

        candidates: list[tuple[float, float, int, int]] = []
        for track_index, track in enumerate(active):
            last_box = track.entries[-1][1]
            for box_index, box in enumerate(boxes):
                overlap = box_iou(last_box, box)
                distance = center_distance(last_box, box)
                if overlap >= iou_threshold or distance <= center_threshold:
                    candidates.append(
                        (-overlap, distance, track_index, box_index)
                    )
        candidates.sort()
        matched_tracks: set[int] = set()
        matched_boxes: set[int] = set()
        for _, _, track_index, box_index in candidates:
            if track_index in matched_tracks or box_index in matched_boxes:
                continue
            matched_tracks.add(track_index)
            matched_boxes.add(box_index)
            active[track_index].entries.append((position, boxes[box_index]))

        for box_index, box in enumerate(boxes):
            if box_index in matched_boxes:
                continue
            track = Track(identifier=len(tracks))
            track.entries.append((position, box))
            tracks.append(track)
            active.append(track)

        active = [
            track for track in active if position - track.last <= max_gap
        ]
    return tracks


@dataclass(frozen=True)
class Dropout:
    """A track missing for ``length`` detector ticks between two sightings."""

    track_id: int
    start_position: int
    length: int
    last_box: Box
    near_panel: bool
    near_bubble: bool = False


def find_dropouts(
    tracks: list[Track],
    panel_roi_expanded: Box,
    bubble_zone: Box | None = None,
) -> list[Dropout]:
    """Gaps inside tracks, attributed against the occluder rectangles.

    ``near_panel`` is True when the last-known box before the gap overlapped
    or bordered the (already margin-expanded) coordinate-TEXT rectangle.
    ``near_bubble`` tests the same box against the full info-bubble
    blind-spot zone (``cog_avoidance.INFO_BUBBLE_ZONE_FRACTION``) — the
    bubble graphic is much larger than the text ROI, so the bubble number is
    the honest FM-2 occlusion measurement; the panel number is kept for
    comparison with older reports.
    """
    events: list[Dropout] = []
    for track in tracks:
        for (position_a, box_a), (position_b, _) in zip(
            track.entries, track.entries[1:]
        ):
            if position_b - position_a <= 1:
                continue
            events.append(
                Dropout(
                    track_id=track.identifier,
                    start_position=position_a + 1,
                    length=position_b - position_a - 1,
                    last_box=box_a,
                    near_panel=rectangles_touch(box_a, panel_roi_expanded),
                    near_bubble=(
                        bubble_zone is not None
                        and rectangles_touch(box_a, bubble_zone)
                    ),
                )
            )
    return events


# --------------------------------------------------------------------------
# Avoidance metrics
# --------------------------------------------------------------------------


@dataclass
class Episode:
    """One contiguous run of nonzero total_threat."""

    start_index: int
    end_index: int
    start_ms: float
    end_ms: float
    peak_threat: float = 0.0
    peak_bias: float = 0.0
    blocked: bool = False
    first_bias_ms: float | None = None

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms

    @property
    def latency_ms(self) -> float | None:
        """First detection (episode start) to first nonzero heading bias."""
        if self.first_bias_ms is None:
            return None
        return self.first_bias_ms - self.start_ms


def threat_episodes(ticks: list[dict]) -> list[Episode]:
    episodes: list[Episode] = []
    current: Episode | None = None
    for index, tick in enumerate(ticks):
        avoidance = tick.get("avoidance") or {}
        threat = avoidance.get("total_threat") or 0.0
        if threat > 0.0:
            t_ms = tick.get("t_ms") or 0.0
            if current is None:
                current = Episode(
                    start_index=index,
                    end_index=index,
                    start_ms=t_ms,
                    end_ms=t_ms,
                )
            current.end_index = index
            current.end_ms = t_ms
            current.peak_threat = max(current.peak_threat, threat)
            bias = avoidance.get("heading_bias") or 0.0
            current.peak_bias = max(current.peak_bias, abs(bias))
            current.blocked = current.blocked or bool(
                avoidance.get("blocked")
            )
            if bias != 0.0 and current.first_bias_ms is None:
                current.first_bias_ms = t_ms
        elif current is not None:
            episodes.append(current)
            current = None
    if current is not None:
        episodes.append(current)
    return episodes


def wobble_metrics(ticks: list[dict]) -> dict:
    """Bias sign flips per second while engaged, plus |bias| distribution."""
    flips = 0
    engaged_seconds = 0.0
    magnitudes: list[float] = []
    previous_sign = 0
    previous_tick: dict | None = None
    for tick in ticks:
        avoidance = tick.get("avoidance") or {}
        engaged = bool(avoidance.get("engaged"))
        if engaged:
            bias = avoidance.get("heading_bias") or 0.0
            magnitudes.append(abs(bias))
            sign = 0 if bias == 0.0 else (1 if bias > 0 else -1)
            if (
                previous_tick is not None
                and (previous_tick.get("avoidance") or {}).get("engaged")
            ):
                engaged_seconds += max(
                    0.0,
                    ((tick.get("t_ms") or 0.0)
                     - (previous_tick.get("t_ms") or 0.0))
                    / 1000.0,
                )
                if sign != 0 and previous_sign != 0 and sign != previous_sign:
                    flips += 1
            if sign != 0:
                previous_sign = sign
        else:
            previous_sign = 0
        previous_tick = tick

    def quantile(fraction: float) -> float:
        if not magnitudes:
            return 0.0
        ordered = sorted(magnitudes)
        index = min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))
        return ordered[index]

    return {
        "engaged_ticks": len(magnitudes),
        "engaged_seconds": engaged_seconds,
        "sign_flips": flips,
        "flips_per_second": (
            flips / engaged_seconds if engaged_seconds > 0 else 0.0
        ),
        "bias_mean": statistics.fmean(magnitudes) if magnitudes else 0.0,
        "bias_median": statistics.median(magnitudes) if magnitudes else 0.0,
        "bias_p90": quantile(0.9),
        "bias_max": max(magnitudes) if magnitudes else 0.0,
    }


def command_divergence(ticks: list[dict]) -> dict:
    """Of engaged ticks, how often did the bias change the actual command?"""
    considered = 0
    changed = 0
    for tick in ticks:
        avoidance = tick.get("avoidance") or {}
        if not avoidance.get("engaged"):
            continue
        command = tick.get("command")
        unbiased = tick.get("command_unbiased")
        if not command or not unbiased:
            continue
        considered += 1
        if any(
            bool(command.get(key)) != bool(unbiased.get(key))
            for key in ("forward", "left", "right")
        ):
            changed += 1
    return {
        "engaged_ticks_with_commands": considered,
        "changed": changed,
        "changed_fraction": changed / considered if considered else 0.0,
    }


def coordinate_health(ticks: list[dict]) -> dict:
    with_fix = [tick for tick in ticks if tick.get("fix")]
    total = len(with_fix)

    def fraction(key: str) -> float:
        if not total:
            return 0.0
        return sum(1 for tick in with_fix if tick["fix"].get(key)) / total

    return {
        "ticks_with_fix": total,
        "ready_fraction": fraction("ready"),
        "lost_fraction": fraction("lost"),
        "cached_heading_fraction": fraction("used_cached_heading"),
    }


# --------------------------------------------------------------------------
# Analysis report
# --------------------------------------------------------------------------


COORD_ROWS = ("x", "y", "z", "h")


def reader_health(ticks: list[dict]) -> dict:
    """Per-ROW parse rates for the coordinate panel, plus the fishing reader.

    The question this exists to answer in one line: **is some row of the panel
    never being read?** A row that fails on every frame of a session is a
    reader broken at a fixed thing, and it looks nothing like a row that drops
    out now and then -- but the run's own status ("COORDINATES DEGRADED") says
    only that the pose was short, never which row was missing. Live
    2026-08-04 the dock's ``z`` parsed on NO frame of two whole sessions while
    x/y/h carried the lock, so the trip ran on a 3-of-4 margin all evening and
    lost the lock the moment anything took the spare. Nothing said so.

    ``refused`` is the other half: rows where the detector found STRUCTURE
    (``rows_found``) but fewer values parsed. A row present-but-refused is
    FM-42/FM-45 -- a weak glyph, a margin-starved digit -- and wants different
    work from a row nobody saw at all.

    Reads only the additive ``coords``/``fishing`` columns, so a recording made
    before 2026-08-05 reports zero ticks rather than failing.
    """
    coord_ticks = [t["coords"] for t in ticks if t.get("coords")]
    seen = [c for c in coord_ticks if c.get("rows_found")]
    per_row = {}
    for row in COORD_ROWS:
        hits = sum(1 for c in coord_ticks if row in (c.get("parsed") or ()))
        per_row[row] = {
            "parsed": hits,
            "rate": hits / len(coord_ticks) if coord_ticks else 0.0,
        }
    refused = sum(
        max(0, (c.get("rows_found") or 0) - len(c.get("parsed") or ()))
        for c in coord_ticks
    )
    fishing = [t["fishing"] for t in ticks if t.get("fishing")]
    return {
        "coord_ticks": len(coord_ticks),
        "coord_ticks_with_structure": len(seen),
        "rows": per_row,
        "rows_refused": refused,
        "fishing_looks": len(fishing),
        "fishing_ui_present": sum(1 for f in fishing if f.get("ui_present")),
        "fishing_bucket_reads": sum(
            1 for f in fishing if f.get("bucket") is not None
        ),
        "fishing_jar_reads": sum(
            1 for f in fishing if f.get("jar") is not None
        ),
    }


def analyze(
    ticks: list[dict],
    manifest: dict,
    *,
    panel_margin: float = DEFAULT_PANEL_MARGIN,
) -> dict:
    detector_ticks = [
        tick for tick in ticks if tick.get("detections") is not None
    ]
    frame_size = manifest.get("frame_size") or list(
        DEFAULT_COORDINATE_FRAME_SIZE
    )
    tracks = build_tracks(
        ticks, center_threshold=max(40.0, 0.1 * frame_size[0])
    )
    expanded_roi = panel_roi_in_frame(manifest, margin=panel_margin)
    bubble_zone = info_bubble_zone((frame_size[0], frame_size[1]))
    dropouts = find_dropouts(tracks, expanded_roi, bubble_zone)
    near_panel = sum(1 for event in dropouts if event.near_panel)
    near_bubble = sum(1 for event in dropouts if event.near_bubble)
    episodes = threat_episodes(ticks)
    latencies = [
        episode.latency_ms
        for episode in episodes
        if episode.latency_ms is not None
    ]
    times = [tick.get("t_ms") for tick in ticks if tick.get("t_ms") is not None]
    duration_s = (max(times) - min(times)) / 1000.0 if len(times) > 1 else 0.0
    return {
        "ticks": len(ticks),
        "duration_s": duration_s,
        "detector_ticks": len(detector_ticks),
        "panel_roi_expanded": list(expanded_roi),
        "bubble_zone": list(bubble_zone),
        "panel_margin": panel_margin,
        "tracks": {
            "count": len(tracks),
            "mean_length_ticks": (
                statistics.fmean(track.span for track in tracks)
                if tracks
                else 0.0
            ),
            "mean_detection_rate": (
                statistics.fmean(track.detection_rate for track in tracks)
                if tracks
                else 0.0
            ),
        },
        "dropouts": {
            "events": len(dropouts),
            "near_panel": near_panel,
            "near_panel_fraction": (
                near_panel / len(dropouts) if dropouts else 0.0
            ),
            "near_bubble": near_bubble,
            "near_bubble_fraction": (
                near_bubble / len(dropouts) if dropouts else 0.0
            ),
            "per_minute": (
                len(dropouts) / (duration_s / 60.0) if duration_s > 0 else 0.0
            ),
            "details": [
                {
                    "track_id": event.track_id,
                    "start_position": event.start_position,
                    "length": event.length,
                    "last_box": list(event.last_box),
                    "near_panel": event.near_panel,
                    "near_bubble": event.near_bubble,
                }
                for event in dropouts
            ],
        },
        "episodes": {
            "count": len(episodes),
            "blocked_count": sum(1 for e in episodes if e.blocked),
            "no_response_count": sum(
                1 for e in episodes if e.latency_ms is None
            ),
            "mean_latency_ms": (
                statistics.fmean(latencies) if latencies else None
            ),
            "details": [
                {
                    "start_index": episode.start_index,
                    "duration_ms": episode.duration_ms,
                    "peak_threat": episode.peak_threat,
                    "peak_bias": episode.peak_bias,
                    "blocked": episode.blocked,
                    "latency_ms": episode.latency_ms,
                }
                for episode in episodes
            ],
        },
        "wobble": wobble_metrics(ticks),
        "divergence": command_divergence(ticks),
        "coordinates": coordinate_health(ticks),
        "readers": reader_health(ticks),
    }


def format_report(report: dict, manifest: dict) -> str:
    lines: list[str] = []
    entry = manifest.get("entry_point", "unknown entry point")
    lines.append("=" * 68)
    lines.append(f"Run diagnosis: {entry}  ({report['ticks']} ticks, "
                 f"{report['duration_s']:.1f} s)")
    if manifest.get("git_rev"):
        lines.append(f"git rev: {manifest['git_rev']}")
    lines.append("=" * 68)

    dropouts = report["dropouts"]
    lines.append("")
    lines.append("DETECTION DROPOUTS (FM-2 occlusion check)")
    lines.append(
        f"  events: {dropouts['events']}  "
        f"({dropouts['per_minute']:.1f}/min over {report['detector_ticks']} "
        "detector ticks)"
    )
    lines.append(
        f"  >>> {dropouts.get('near_bubble_fraction', 0.0) * 100.0:.0f}% of "
        f"dropouts adjacent to the info-bubble zone "
        f"({dropouts.get('near_bubble', 0)}/{dropouts['events']}) <<<"
    )
    lines.append(
        f"  legacy text-ROI attribution: "
        f"{dropouts['near_panel_fraction'] * 100.0:.0f}% "
        f"({dropouts['near_panel']}/{dropouts['events']}, "
        f"ROI expanded by {report['panel_margin']:.0f} px)"
    )
    for event in dropouts["details"][:12]:
        box = ", ".join(f"{value:.0f}" for value in event["last_box"])
        if event.get("near_bubble"):
            marker = "BUBBLE"
        elif event["near_panel"]:
            marker = "PANEL"
        else:
            marker = "clear"
        lines.append(
            f"    track {event['track_id']}: {event['length']} tick(s) "
            f"missing at detector tick {event['start_position']}, "
            f"last box [{box}] -> {marker}"
        )
    if len(dropouts["details"]) > 12:
        lines.append(f"    ... {len(dropouts['details']) - 12} more")

    tracks = report["tracks"]
    lines.append("")
    lines.append("TRACK CONTINUITY")
    lines.append(
        f"  tracks: {tracks['count']}  "
        f"mean length: {tracks['mean_length_ticks']:.1f} ticks  "
        f"mean per-track detection rate: "
        f"{tracks['mean_detection_rate'] * 100.0:.0f}%"
    )

    episodes = report["episodes"]
    lines.append("")
    lines.append("AVOIDANCE RESPONSE")
    lines.append(
        f"  threat episodes: {episodes['count']}  "
        f"blocked in: {episodes['blocked_count']}  "
        f"never biased: {episodes['no_response_count']}"
    )
    if episodes["mean_latency_ms"] is not None:
        lines.append(
            f"  mean detection->bias latency: "
            f"{episodes['mean_latency_ms']:.0f} ms"
        )
    for index, episode in enumerate(episodes["details"][:12]):
        latency = (
            f"{episode['latency_ms']:.0f} ms"
            if episode["latency_ms"] is not None
            else "never"
        )
        lines.append(
            f"    #{index}: {episode['duration_ms']:.0f} ms, "
            f"peak threat {episode['peak_threat']:.2f}, "
            f"peak |bias| {episode['peak_bias']:.1f} deg, "
            f"blocked={'yes' if episode['blocked'] else 'no'}, "
            f"bias latency {latency}"
        )
    if len(episodes["details"]) > 12:
        lines.append(f"    ... {len(episodes['details']) - 12} more")

    wobble = report["wobble"]
    lines.append("")
    lines.append("STEERING WOBBLE")
    lines.append(
        f"  engaged: {wobble['engaged_ticks']} ticks "
        f"({wobble['engaged_seconds']:.1f} s)  "
        f"sign flips: {wobble['sign_flips']} "
        f"({wobble['flips_per_second']:.2f}/s)"
    )
    lines.append(
        f"  |bias| mean {wobble['bias_mean']:.1f}  "
        f"median {wobble['bias_median']:.1f}  "
        f"p90 {wobble['bias_p90']:.1f}  max {wobble['bias_max']:.1f} deg"
    )

    divergence = report["divergence"]
    lines.append("")
    lines.append("COMMAND STREAM SANITY")
    lines.append(
        f"  engaged ticks with recorded commands: "
        f"{divergence['engaged_ticks_with_commands']}  "
        f"biased command differed from unbiased: "
        f"{divergence['changed']} "
        f"({divergence['changed_fraction'] * 100.0:.0f}%)"
    )

    coordinates = report["coordinates"]
    lines.append("")
    lines.append("COORDINATE HEALTH")
    lines.append(
        f"  ready {coordinates['ready_fraction'] * 100.0:.0f}%  "
        f"lost {coordinates['lost_fraction'] * 100.0:.0f}%  "
        f"cached heading {coordinates['cached_heading_fraction'] * 100.0:.0f}% "
        f"(of {coordinates['ticks_with_fix']} ticks with a fix)"
    )

    readers = report.get("readers") or {}
    if readers.get("coord_ticks"):
        lines.append("")
        lines.append("READER VERDICTS (per-row, from the `coords` column)")
        row_bits = []
        for row in COORD_ROWS:
            stats = readers["rows"].get(row) or {}
            rate = stats.get("rate", 0.0)
            # A row that NEVER parsed is the headline, not a footnote: it
            # means the run held its lock on the others and had no spare.
            mark = "  <-- NEVER PARSED" if stats.get("parsed", 0) == 0 else ""
            row_bits.append(f"    {row}: {rate * 100.0:5.1f}%{mark}")
        lines.extend(row_bits)
        lines.append(
            f"    rows found but value refused: {readers['rows_refused']} "
            f"(over {readers['coord_ticks']} reader ticks)"
        )
    if readers.get("fishing_looks"):
        lines.append(
            f"  fishing: {readers['fishing_looks']} looks, "
            f"UI up on {readers['fishing_ui_present']}, "
            f"bucket read {readers['fishing_bucket_reads']}, "
            f"jar read {readers['fishing_jar_reads']}"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# View mode
# --------------------------------------------------------------------------


def threat_colour(threat: float) -> tuple[int, int, int]:
    """Same colour language as the live dashboard: green -> red by threat."""
    weight = min(1.0, max(0.0, threat))
    return (0, round(220 * (1.0 - weight)), round(60 + 175 * weight))


def hud_lines(tick: dict) -> list[str]:
    """The compact HUD text for one tick; every field is null-tolerant."""
    avoidance = tick.get("avoidance") or {}
    fix = tick.get("fix") or {}
    command = tick.get("command")
    keys = tick.get("keys") or {}

    lines = [f"t={tick.get('t_ms', 0.0):.0f} ms  {tick.get('status') or '-'}"]
    if tick.get("mission_state"):
        leg_index = tick.get("leg_index")
        leg_label = f"leg {leg_index}" if leg_index is not None else "leg -"
        lines.append(
            f"{tick['mission_state']}  {leg_label}: {tick.get('leg') or '-'}"
        )

    position = tick.get("position")
    pose = (
        f"pos=({position[0]:.1f}, {position[1]:.1f})"
        if position is not None
        else "pos=-"
    )
    heading = tick.get("heading")
    pose += f" h={heading:.1f}" if heading is not None else " h=-"
    smoothed = fix.get("smoothed")
    if smoothed:
        pose += (
            f"  smoothed=({smoothed.get('x', 0.0):.1f}, "
            f"{smoothed.get('y', 0.0):.1f}, {smoothed.get('h', 0.0):.1f})"
        )
    else:
        pose += "  smoothed=-"
    flags = []
    if fix:
        flags.append("READY" if fix.get("ready") else "not-ready")
        if fix.get("lost"):
            flags.append("LOST")
        if fix.get("used_cached_heading"):
            flags.append("CACHED-H")
        if fix.get("dead_reckoned"):
            # Absent in recordings made before the bridge existed, which is
            # exactly what "this tick was read off the screen" looked like.
            flags.append(f"RECKONED {fix.get('blind_seconds', 0.0):.1f}s")
    pose += f"  fix: {'/'.join(flags) if flags else '-'}"
    lines.append(pose)

    if command is not None:
        heading_error = command.get("heading_error")
        distance = command.get("distance_to_target")
        cmd = (
            f"cmd: err={heading_error:+.1f} deg"
            if heading_error is not None
            else "cmd: err=-"
        )
        cmd += (
            f"  dist={distance:.1f}" if distance is not None else "  dist=-"
        )
    else:
        cmd = "cmd: -"
    cmd += (
        "  keys "
        + ("UP" if keys.get("up") else "..")
        + "/"
        + ("L" if keys.get("left") else ".")
        + "/"
        + ("R" if keys.get("right") else ".")
    )
    lines.append(cmd)

    if tick.get("detections") is None:
        detector = "detector: idle"
    else:
        detector = f"detector: {len(tick['detections'])} tag(s)"
        inference = tick.get("cog_inference_ms")
        if inference is not None:
            detector += f" ({inference:.1f} ms)"
    if avoidance:
        detector += (
            f"  threat={avoidance.get('total_threat', 0.0):.2f}"
            f"  bias={avoidance.get('heading_bias', 0.0) or 0.0:+.1f}"
            f" (raw {avoidance.get('raw_bias', 0.0) or 0.0:+.1f})"
        )
        if avoidance.get("engaged"):
            detector += "  ENGAGED"
        if avoidance.get("blocked"):
            detector += "  BLOCKED"
    else:
        detector += "  avoidance: -"
    lines.append(detector)
    return lines


def render_graph_panel(
    height: int,
    graph: dict,
    tick: dict,
    *,
    graph_name: str | None = None,
    width: int = 560,
) -> "object":
    """Render the recorded graph, corridor areas, route, and toon position."""
    import cv2 as cv
    import numpy as np

    panel = np.full((height, width, 3), (30, 32, 38), dtype=np.uint8)
    nodes = {node["id"]: node for node in graph.get("nodes", [])}
    if not nodes:
        return panel

    margin = 38
    xs = [float(node["x"]) for node in nodes.values()]
    ys = [float(node["y"]) for node in nodes.values()]
    area_extents = [
        float(node.get("area_size", 0.0 if node.get("type") == "door" else 40.0))
        / 2.0
        for node in nodes.values()
    ] + [
        float(edge.get("width", 40.0)) / 2.0 for edge in graph.get("edges", [])
    ]
    extent = max(area_extents, default=0.0)
    xs = [min(xs) - extent, max(xs) + extent]
    ys = [min(ys) - extent, max(ys) + extent]
    span_x = max(max(xs) - min(xs), 1.0)
    span_y = max(max(ys) - min(ys), 1.0)
    scale = min((width - 2 * margin) / span_x, (height - 2 * margin) / span_y)
    center_x = (min(xs) + max(xs)) / 2.0
    center_y = (min(ys) + max(ys)) / 2.0

    def transform(point) -> tuple[int, int]:
        return (
            round(width / 2 + (float(point[0]) - center_x) * scale),
            round(height / 2 - (float(point[1]) - center_y) * scale),
        )

    route_ids = tick.get("route_node_ids") or []
    route_edges = {
        frozenset((left, right))
        for left, right in zip(route_ids, route_ids[1:])
        if left in nodes and right in nodes
    }

    # Corridor rectangles: line caps are covered by node squares below.
    overlay = panel.copy()
    for edge in graph.get("edges", []):
        left, right = edge.get("start"), edge.get("end")
        if left not in nodes or right not in nodes:
            continue
        start = transform((nodes[left]["x"], nodes[left]["y"]))
        end = transform((nodes[right]["x"], nodes[right]["y"]))
        corridor_width = float(edge.get("width", 40.0))
        selected = frozenset((left, right)) in route_edges
        colour = (35, 135, 175) if selected else (55, 90, 62)
        cv.line(
            overlay,
            start,
            end,
            colour,
            max(1, round(corridor_width * scale)),
            cv.LINE_AA,
        )

    for node_id, node in nodes.items():
        default_size = 0.0 if node.get("type") == "door" else 40.0
        area_size = float(node.get("area_size", default_size))
        if area_size <= 0.0:
            continue
        cx, cy = transform((node["x"], node["y"]))
        half = max(1, round(area_size * scale / 2.0))
        colour = (50, 125, 170) if node_id in route_ids else (65, 80, 105)
        cv.rectangle(overlay, (cx - half, cy - half), (cx + half, cy + half), colour, -1)
    cv.addWeighted(overlay, 0.38, panel, 0.62, 0.0, dst=panel)

    for edge in graph.get("edges", []):
        left, right = edge.get("start"), edge.get("end")
        if left not in nodes or right not in nodes:
            continue
        selected = frozenset((left, right)) in route_edges
        cv.line(
            panel,
            transform((nodes[left]["x"], nodes[left]["y"])),
            transform((nodes[right]["x"], nodes[right]["y"])),
            (20, 220, 255) if selected else (100, 105, 115),
            4 if selected else 1,
            cv.LINE_AA,
        )

    for node_id, node in nodes.items():
        point = transform((node["x"], node["y"]))
        node_type = node.get("type", "waypoint")
        colour = (
            (90, 210, 90)
            if node_type == "door"
            else (235, 200, 60)
            if node_type == "tunnel"
            else (190, 195, 205)
        )
        cv.circle(panel, point, 4 if node_id in route_ids else 2, colour, -1, cv.LINE_AA)

    position = tick.get("position")
    if position is not None:
        point = transform(position)
        cv.circle(panel, point, 7, (255, 110, 50), -1, cv.LINE_AA)
        heading = tick.get("heading")
        if heading is not None:
            from math import cos, radians, sin

            angle = radians((float(heading) + 90.0) % 360.0)
            tip = (
                round(point[0] + 22 * cos(angle)),
                round(point[1] - 22 * sin(angle)),
            )
            cv.arrowedLine(panel, point, tip, (255, 210, 80), 2, cv.LINE_AA)

    title = graph_name or "GRAPH"
    cv.putText(panel, title, (12, 22), cv.FONT_HERSHEY_SIMPLEX, 0.55, (235, 238, 242), 1, cv.LINE_AA)
    status = tick.get("mission_state") or tick.get("status") or ""
    if status:
        cv.putText(panel, str(status), (12, 42), cv.FONT_HERSHEY_SIMPLEX, 0.42, (160, 175, 195), 1, cv.LINE_AA)
    return panel


def render_tick(
    frame,
    tick: dict,
    panel_roi: Box,
    *,
    graph_snapshot: dict | None = None,
    graph_name: str | None = None,
    show_hud: bool = True,
) -> "object":
    """Full --view/--export overlay for one saved frame (copies the frame).

    Recorded threat boxes in the dashboard colour language, panel ROI
    outline, bias arrow, FORWARD BLOCKED banner, and the HUD strip on a
    semi-transparent bar. The input frame is never modified.
    """
    import cv2 as cv

    image = frame.copy()
    # HUD strip: semi-transparent dark bar at the top so the text stays
    # legible at 800x600. Darkened first so overlays drawn on top of it
    # (panel ROI, boxes) keep their full colour.
    rows = hud_lines(tick) if show_hud else []
    if rows:
        bar_height = min(image.shape[0], 10 + 17 * len(rows))
        image[:bar_height, :, :] = image[:bar_height, :, :] // 3

    x0, y0, x1, y1 = (round(value) for value in panel_roi)
    cv.rectangle(image, (x0, y0), (x1, y1), (255, 220, 40), 1)
    cv.putText(
        image,
        "F1 PANEL ROI",
        (x0, max(12, y0 - 4)),
        cv.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 220, 40),
        1,
        cv.LINE_AA,
    )

    from ttbot.dashboard.navigation_visualizer import cog_identity_label

    threats = tick.get("threats")
    if threats is None and tick.get("detections") is not None:
        threats = [
            {"box": row[:4], "threat": 0.0, "blocking": False}
            for row in tick["detections"]
        ]
    for item in threats or []:
        bx0, by0, bx1, by1 = (round(value) for value in item["box"])
        if item.get("blocking"):
            colour = (0, 0, 255)
            label = f"DANGER {item.get('threat', 0.0):.2f}"
        else:
            colour = threat_colour(item.get("threat", 0.0))
            label = f"{item.get('threat', 0.0):.2f}"
        if item.get("ghost"):
            # Ghost threats: dimmed + dashed, same language as the live
            # dashboard's cog panel.
            colour = tuple(channel // 2 for channel in colour)
            label = f"GHOST {label}"
            dash = 6
            for x in range(bx0, bx1, dash * 2):
                cv.line(image, (x, by0), (min(x + dash, bx1), by0), colour, 2)
                cv.line(image, (x, by1), (min(x + dash, bx1), by1), colour, 2)
            for y in range(by0, by1, dash * 2):
                cv.line(image, (bx0, y), (bx0, min(y + dash, by1)), colour, 2)
                cv.line(image, (bx1, y), (bx1, min(y + dash, by1)), colour, 2)
        else:
            cv.rectangle(image, (bx0, by0), (bx1, by1), colour, 2)
        cv.putText(
            image,
            label,
            (bx0, max(11, by0 - 3)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.42,
            colour,
            1,
            cv.LINE_AA,
        )
        # Classifier identity, in the live dashboard's language and colour.
        # Absent from pre-classification recordings, which simply skip it.
        identity = cog_identity_label(item)
        if identity:
            for colour_, weight in ((0, 0, 0), 3), ((120, 230, 140), 1):
                cv.putText(
                    image,
                    identity,
                    (bx0, max(11, by0 - 17)),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    colour_,
                    weight,
                    cv.LINE_AA,
                )

    avoidance = tick.get("avoidance") or {}
    bias = avoidance.get("heading_bias") or 0.0
    if avoidance.get("blocked"):
        cv.putText(
            image,
            "FORWARD BLOCKED",
            (image.shape[1] // 2 - 105, 26),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv.LINE_AA,
        )
    # Gap-planner histogram strip along the bottom edge (recorded additive
    # keys; absent on pre-planner recordings, where nothing is drawn).
    from ttbot.dashboard.navigation_visualizer import draw_gap_strip

    strip_height = draw_gap_strip(
        image,
        gaps=avoidance.get("gaps"),
        target_bearing=avoidance.get("target_bearing", 0.0),
        hold_turn=bool(avoidance.get("hold_turn")),
        x=0,
        y=image.shape[0] - 16,
        width=image.shape[1],
    )
    if avoidance.get("engaged") and bias != 0.0:
        arrow_y = image.shape[0] - 22 - strip_height
        center_x = image.shape[1] // 2
        extent = round(
            (image.shape[1] // 3) * min(1.0, abs(bias) / 45.0)
        )
        tip_x = center_x - extent if bias > 0 else center_x + extent
        cv.arrowedLine(
            image,
            (center_x, arrow_y),
            (tip_x, arrow_y),
            (0, 165, 255),
            3,
            cv.LINE_AA,
            tipLength=0.3,
        )
        side = "LEFT" if bias > 0 else "RIGHT"
        cv.putText(
            image,
            f"steer {side} {abs(bias):.0f} deg",
            (center_x - 70, arrow_y - 10),
            cv.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 165, 255),
            1,
            cv.LINE_AA,
        )

    for index, text in enumerate(rows):
        cv.putText(
            image,
            text,
            (8, 21 + 17 * index),
            cv.FONT_HERSHEY_SIMPLEX,
            0.42,
            (240, 240, 240),
            1,
            cv.LINE_AA,
        )
    if graph_snapshot is not None:
        import numpy as np

        graph_panel = render_graph_panel(
            image.shape[0], graph_snapshot, tick, graph_name=graph_name
        )
        image = np.concatenate((image, graph_panel), axis=1)
    return image


def run_view(directory: Path, manifest: dict, ticks: list[dict]) -> int:
    import cv2 as cv

    frame_ticks = [tick for tick in ticks if tick.get("frame")]
    if not frame_ticks:
        print("No saved frames in this recording.")
        return 1
    panel_roi = panel_roi_in_frame(manifest)
    window = f"replay: {directory.name}"
    cv.namedWindow(window, cv.WINDOW_NORMAL)
    index = 0
    playing = False
    print(
        "space = play/pause, left/right (or ,/.) = step, q or Escape = quit"
    )
    try:
        while True:
            tick = frame_ticks[index]
            frame = cv.imread(str(directory / tick["frame"]))
            if frame is None:
                import numpy as np

                frame = np.zeros((600, 800, 3), dtype="uint8")
            image = render_tick(frame, tick, panel_roi)
            cv.putText(
                image,
                f"frame {index + 1}/{len(frame_ticks)}"
                + ("  [playing]" if playing else "  [paused]"),
                (8, image.shape[0] - 8),
                cv.FONT_HERSHEY_SIMPLEX,
                0.45,
                (180, 255, 180),
                1,
                cv.LINE_AA,
            )
            cv.imshow(window, image)

            if playing and index + 1 < len(frame_ticks):
                delay = round(
                    frame_ticks[index + 1].get("t_ms", 0.0)
                    - tick.get("t_ms", 0.0)
                )
                delay = min(500, max(1, delay))
            else:
                delay = 0 if not playing else 1
            key = cv.waitKeyEx(delay)
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord(" "):
                playing = not playing
                continue
            if key in (2555904, ord("."), ord("d"), ord("D")):  # right
                index = min(index + 1, len(frame_ticks) - 1)
                playing = False
            elif key in (2424832, ord(","), ord("a"), ord("A")):  # left
                index = max(index - 1, 0)
                playing = False
            elif playing:
                if index + 1 >= len(frame_ticks):
                    playing = False
                else:
                    index += 1
    finally:
        cv.destroyWindow(window)
    return 0


# --------------------------------------------------------------------------
# Batch annotated export
# --------------------------------------------------------------------------


def select_frame_ticks(
    ticks: list[dict],
    *,
    start_ms: float | None = None,
    end_ms: float | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Ticks with a saved frame, optionally windowed by t_ms and count."""
    selected = [tick for tick in ticks if tick.get("frame")]
    if start_ms is not None:
        selected = [
            tick for tick in selected if (tick.get("t_ms") or 0.0) >= start_ms
        ]
    if end_ms is not None:
        selected = [
            tick for tick in selected if (tick.get("t_ms") or 0.0) <= end_ms
        ]
    if limit is not None:
        selected = selected[: max(0, limit)]
    return selected


def run_export(
    directory: Path,
    manifest: dict,
    ticks: list[dict],
    *,
    start_ms: float | None = None,
    end_ms: float | None = None,
    limit: int | None = None,
) -> int:
    """Write --view-style annotated COPIES of the saved frames.

    Output goes to ``<recording_dir>/annotated/<same filename>``; the raw
    recorded frames are never modified — they feed --rerun and future
    detector retraining.
    """
    import cv2 as cv

    frame_ticks = select_frame_ticks(
        ticks, start_ms=start_ms, end_ms=end_ms, limit=limit
    )
    if not frame_ticks:
        print("No saved frames match the selection; nothing exported.")
        return 1
    output_directory = directory / "annotated"
    output_directory.mkdir(parents=True, exist_ok=True)
    panel_roi = panel_roi_in_frame(manifest)
    written = 0
    for tick in frame_ticks:
        frame = cv.imread(str(directory / tick["frame"]))
        if frame is None:
            continue
        graph_name = tick.get("graph_name")
        snapshots = manifest.get("graph_snapshots") or {}
        graph_snapshot = snapshots.get(graph_name)
        image = render_tick(
            frame,
            tick,
            panel_roi,
            graph_snapshot=graph_snapshot,
            graph_name=graph_name,
            show_hud=False,
        )
        if cv.imwrite(str(output_directory / tick["frame"]), image):
            written += 1
    print(f"Exported {written} annotated frame(s) to {output_directory}")
    return 0


# --------------------------------------------------------------------------
# Rerun mode
# --------------------------------------------------------------------------


def _rerun_context_builder(manifest: dict):
    """Per-tick SteeringContext reconstruction from the manifest snapshots.

    Returns ``build(tick) -> SteeringContext | None``. The walkable set is
    every street corridor / junction square near the recorded position (the
    planner probes only ~10 units): the live loop restricts walls to the
    active route segment, but the recorded route includes the virtual
    route-start node that graph snapshots cannot contain, so the whole
    street is the honest reconstructable equivalent. Doors are every
    non-target door node; the planner distance-filters them itself.
    Recordings without graph snapshots (or ticks without pose/route data)
    degrade to None: cogs-only planning, exactly like the live no-context
    fallback.
    """
    from ttbot.navigation.gap_planner import SteeringContext
    from ttbot.navigation.graph_io import graph_from_snapshot
    from ttbot.navigation.navigation import (
        DEFAULT_NODE_AREA_SIZE,
        NodeArea,
        corridor_area,
        distance,
        project_to_segment,
    )

    graphs = {}
    for name, data in (manifest.get("graph_snapshots") or {}).items():
        try:
            graphs[name] = graph_from_snapshot(name, data)
        except (KeyError, TypeError, ValueError) as error:
            print(f"Ignoring unusable graph snapshot {name!r}: {error}")
    default_name = next(iter(manifest.get("graphs") or []), None)
    nearby = 40.0

    def build(tick: dict) -> SteeringContext | None:
        position = tick.get("position")
        heading = tick.get("heading")
        unbiased = tick.get("command_unbiased") or tick.get("command")
        graph = graphs.get(tick.get("graph_name") or default_name)
        if (
            position is None
            or heading is None
            or graph is None
            or unbiased is None
            or unbiased.get("heading_error") is None
        ):
            return None
        position = (float(position[0]), float(position[1]))
        walkable = []
        for left, right in graph.edges:
            start = tuple(graph.nodes[left]["pos"])
            end = tuple(graph.nodes[right]["pos"])
            projected, _ = project_to_segment(position, start, end)
            if distance(position, projected) <= nearby:
                walkable.append(
                    corridor_area(start, end, dict(graph.edges[left, right]))
                )
        for node, data in graph.nodes(data=True):
            if data.get("avoid"):
                continue
            size = data.get("area_size")
            half = (
                float(size) / 2.0
                if size is not None
                else (0.0 if data.get("type") == "door" else DEFAULT_NODE_AREA_SIZE / 2.0)
            )
            if half <= 0.0:
                continue
            center = tuple(data["pos"])
            if distance(position, center) <= nearby + half:
                walkable.append(NodeArea(center, half))
        route_ids = tick.get("route_node_ids") or []
        target = route_ids[-1] if route_ids else None
        doors = tuple(
            tuple(data["pos"])
            for node, data in graph.nodes(data=True)
            if data.get("type") == "door" and node != target
        )
        return SteeringContext(
            position=position,
            heading=float(heading),
            route_heading_error=float(unbiased["heading_error"]),
            walkable=tuple(walkable),
            door_positions=doors,
        )

    return build


def run_rerun(
    directory: Path,
    manifest: dict,
    ticks: list[dict],
    *,
    conf: float | None,
    imgsz: int | None,
    ghost_memory: bool = False,
) -> int:
    frame_ticks = [tick for tick in ticks if tick.get("frame")]
    if not frame_ticks:
        print("No saved frames in this recording; nothing to re-run.")
        return 1

    from ttbot.navigation.cog_avoidance import CogAvoider
    from ttbot.perception.cog_tracker import CogTracker, CogTrackerError

    tracker_kwargs = {}
    if conf is not None:
        tracker_kwargs["confidence"] = conf
    if imgsz is not None:
        tracker_kwargs["imgsz"] = imgsz
    try:
        tracker = CogTracker(**tracker_kwargs)
    except CogTrackerError as error:
        print(
            "Re-run needs the YOLO runtime and CUDA and they are not "
            f"available here; skipping: {error}"
        )
        return 1
    avoider = CogAvoider(ghost_memory=ghost_memory)

    import cv2 as cv

    from ttbot.mission.street_runtime import avoidance_records

    output_path = directory / "rerun.jsonl"
    build_context = _rerun_context_builder(manifest)
    processed = 0
    context_ticks = 0
    forward_blocked_ticks = 0
    no_gap_ticks = 0
    gap_violations = 0
    recorded_counts: list[int] = []
    rerun_counts: list[int] = []
    count_deltas: list[int] = []
    bias_deltas: list[float] = []
    with open(output_path, "w", encoding="utf-8") as output:
        for index, tick in enumerate(frame_ticks):
            frame = cv.imread(str(directory / tick["frame"]))
            if frame is None:
                continue
            detections = tracker.detect(frame)
            # Ghost lifetimes are wall-clock: feed the avoider the RECORDED
            # tick time so offline behaviour matches the live cadence.
            t_ms = tick.get("t_ms")
            context = build_context(tick)
            if context is not None:
                context_ticks += 1
            state = avoider.update(
                [(item.box, item.confidence) for item in detections],
                (frame.shape[1], frame.shape[0]),
                now=(t_ms / 1000.0 if t_ms is not None else float(index)),
                context=context,
            )
            if not state.forward_allowed:
                forward_blocked_ticks += 1
            if state.hold_turn:
                no_gap_ticks += 1
            elif state.heading_bias != 0.0:
                # Structural invariant: the chosen bearing must sit inside
                # a free gap. Any hit here is a planner bug.
                route_error = (
                    context.route_heading_error if context is not None else 0.0
                )
                target = route_error + state.heading_bias
                if not any(low <= target <= high for low, high in state.gaps):
                    gap_violations += 1
            detection_rows, threats, summary = avoidance_records(state)
            # avoidance_records serializes every threat as a detection row;
            # ghosts are memory, not detections — mark them and keep them
            # out of the detection stream so count comparisons stay honest.
            if threats:
                for row, item in zip(threats, state.threats):
                    row["ghost"] = bool(getattr(item, "ghost", False))
                detection_rows = [
                    row
                    for row, item in zip(detection_rows, state.threats)
                    if not getattr(item, "ghost", False)
                ]
            output.write(
                json.dumps(
                    {
                        "t_ms": tick.get("t_ms"),
                        "frame": tick["frame"],
                        "detections": detection_rows,
                        "threats": threats,
                        "avoidance": summary,
                        "cog_inference_ms": tracker.inference_ms,
                    }
                )
                + "\n"
            )
            processed += 1

            recorded = tick.get("detections")
            if recorded is not None:
                recorded_counts.append(len(recorded))
                rerun_counts.append(len(detection_rows))
                count_deltas.append(len(detection_rows) - len(recorded))
                recorded_avoidance = tick.get("avoidance")
                if recorded_avoidance is not None:
                    bias_deltas.append(
                        summary["heading_bias"]
                        - (recorded_avoidance.get("heading_bias") or 0.0)
                    )

    print(f"Re-ran {processed} frames; wrote {output_path}")
    print(
        f"Gap planner: context on {context_ticks}/{processed} ticks; "
        f"forward blocked on {forward_blocked_ticks}; no-gap rotation on "
        f"{no_gap_ticks}; target-outside-gap violations {gap_violations} "
        "(must be 0)"
    )
    if recorded_counts:
        differing = sum(1 for delta in count_deltas if delta != 0)
        print(
            f"Detections/frame: recorded mean "
            f"{statistics.fmean(recorded_counts):.2f} vs rerun mean "
            f"{statistics.fmean(rerun_counts):.2f}; counts differ on "
            f"{differing}/{len(count_deltas)} comparable frames "
            f"(mean delta {statistics.fmean(count_deltas):+.2f})"
        )
    if bias_deltas:
        print(
            f"Heading bias delta (rerun - recorded): mean "
            f"{statistics.fmean(bias_deltas):+.2f} deg, mean |delta| "
            f"{statistics.fmean(abs(d) for d in bias_deltas):.2f} deg, "
            f"max |delta| {max(abs(d) for d in bias_deltas):.2f} deg"
        )
    if not recorded_counts:
        print(
            "No comparable recorded detections (avoidance never ran live); "
            "rerun.jsonl still written."
        )
    return 0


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
    mode.add_argument("--analyze", action="store_true", help="(default)")
    mode.add_argument("--view", action="store_true")
    mode.add_argument("--rerun", action="store_true")
    mode.add_argument(
        "--export-annotated",
        action="store_true",
        help="write --view-style annotated copies of the saved frames to "
        "<recording>/annotated/ (raw frames stay untouched)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="export at most N frames",
    )
    parser.add_argument(
        "--start-ms",
        type=float,
        default=None,
        help="export only frames with t_ms >= X",
    )
    parser.add_argument(
        "--end-ms",
        type=float,
        default=None,
        help="export only frames with t_ms <= Y",
    )
    parser.add_argument(
        "--panel-margin",
        type=float,
        default=DEFAULT_PANEL_MARGIN,
        help="ROI expansion in pixels for dropout attribution "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--conf", type=float, default=None, help="rerun detector confidence"
    )
    parser.add_argument(
        "--imgsz", type=int, default=None, help="rerun inference image size"
    )
    parser.add_argument(
        "--ghost-danger",
        action="store_true",
        help="rerun with decaying ghost-threat memory for vanished "
        "detections (including blind-spot pessimism), matching the "
        "live --ghost-danger flag; off by default",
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

    if args.view:
        return run_view(directory, manifest, ticks)
    if args.export_annotated:
        return run_export(
            directory,
            manifest,
            ticks,
            start_ms=args.start_ms,
            end_ms=args.end_ms,
            limit=args.limit,
        )
    if args.rerun:
        return run_rerun(
            directory,
            manifest,
            ticks,
            conf=args.conf,
            imgsz=args.imgsz,
            ghost_memory=args.ghost_danger,
        )
    report = analyze(ticks, manifest, panel_margin=args.panel_margin)
    print(format_report(report, manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
