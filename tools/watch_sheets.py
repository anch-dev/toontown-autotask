"""Watch-tier contact sheets: the whole run, densely, while it is happening.

    python -m tools.watch_sheets recordings/<dir>              # whole run, offline
    python -m tools.watch_sheets recordings/<dir> --follow     # tail a live run

``watch_incident --storyboard`` samples one frame per ten seconds, which is
the right budget for *narrating* a run and the wrong one for *watching* it.
Measured on the 2026-08-10 judge trial: every sheet design detected the
machine-visible failures equally, but a defect nothing instruments -- a
player context menu left open on screen while the bot drove in circles --
was reported by five of seven judges reading 36-frame sheets and by none of
the three reading storyboard-density ones. Density is not a nicety; it is
the only thing that sees what has no detector.

The economics are what make it affordable. Vision cost is per IMAGE, capped
at roughly 1.15 MP, so a sheet carrying 36 frames costs the same ~1 533
tokens as one carrying 4: **43 tokens a frame against 389**. The unit of
watching is the sheet, not the frame.

So this module cuts a run into fixed windows (36 s by default), samples each
one at ~1 s BY TIME, and renders a 6x6 montage with a one-line belief
caption under every cell. Beside each sheet it writes a row in
``manifest.json`` carrying the free triage signals -- gross against net
movement, movement with no keys held, scene class, coordinate health -- so a
reader can decide which sheets are worth spending a look on before spending
one. Nothing here calls a model; it only prepares what a model would read.

Three things are load-bearing.

**Sampling is BY TIME, never by frame count.** Flight recordings keyframe at
roughly 1 fps and go dense inside a pinned window, so the first 36
consecutive frames of a run can span barely a second. The first probe
written for this feature did exactly that and produced a sheet of sixteen
near-identical frames.

**A QUIET window is marked, never dropped.** The temptation is to skip
windows where nothing moves, and it is wrong: in the trial the single
hardest defect to catch was a toon parked inside Toon HQ doing nothing for
36 seconds, which is *exactly* what a quiet window looks like. Instead each
sheet's header carries how long the run has been parked
(``parked 3 windows / 108s``), because the judge sees one window at a time
and "this has gone on too long" is the one thing a single window cannot say.

**A window is emitted only once it is COMPLETE.** In ``--follow`` a partial
window would be rendered from whatever frames had landed, then never
revisited; the tail of the run is emitted when the run ends.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from tools.replay_recording import load_manifest, load_telemetry, panel_roi_in_frame
from tools.watch_incident import (
    Cell,
    _fit_text,
    _nearest_index,
    _tick_lost,
    classify_scene,
    frame_ticks,
    frames_on_disk,
    load_cell_image,
)

#: One window is one sheet is one image Read. 36 s at 1 s a frame fills a
#: 6x6 grid exactly.
DEFAULT_WINDOW_S = 36.0
DEFAULT_GRID = 6
DEFAULT_SHEET_WIDTH = 1290
#: JPEG quality: the sheet is read by a model, not archived.
JPEG_QUALITY = 84

# Sheet geometry. Deliberately tighter than watch_incident's storyboard cell,
# which sizes its caption strip to the longest caption and would spend a
# third of a 6x6 sheet on text nobody can read at 208 px wide.
MARGIN = 4
GUTTER = 3
HEADER_H = 20
CAPTION_H = 14
CAPTION_SCALE = 0.34
HEADER_SCALE = 0.42

# --- triage thresholds -----------------------------------------------------
# Each is a rule watch_incident already calibrated over the recorded corpus;
# they are repeated here rather than imported because that module applies
# them to GAPS BETWEEN cells and this one applies them to a whole window.

#: Walked this far while ending up nowhere -> the toon is churning.
CHURN_GROSS_UNITS = 25.0
CHURN_NET_UNITS = 5.0
#: A single-step jump past this is a teleport, not walking, and must not be
#: added to the distance walked.
TELEPORT_UNITS = 20.0
#: A gap this long means the loop stalled; the step across it is unmeasured.
MAX_STEP_S = 3.0
#: Same-zone movement while no key was held: the game moved the toon, or a
#: human did.
NO_KEY_UNITS = 10.0
#: A non-world scene holding this long is worth saying out loud.
SCENE_RUN_S = 3.0
#: The same, in a window the game legitimately repaints the screen during.
#: Grace RAISES the bar, it does not remove it: run B's tunnel crossing sat
#: black for 27 of 36 seconds inside a TRANSITION and then failed, and a
#: state-keyed exemption swallowed it whole.
SCENE_RUN_GRACED_S = 10.0
#: Keys held for at least this share of a window, with the toon going
#: nowhere, is the signature this whole tier exists for: it is what a wedge
#: looks like AND what being blind behind a full-screen panel looks like.
#: The machine can say "pressing keys, not moving"; only a look says why.
KEYS_HELD_SHARE = 0.25
BLOCKED_UNITS = 2.0
#: The states where standing still is the job, so "no movement" says nothing.
PARKED_STATES = {"IDLE", "DONE", "FAILED", "BATTLE", "RECOVER LAFF"}
#: The states the game repaints the screen for, where a black or featureless
#: frame is expected rather than a finding.
SCENE_GRACE_STATES = {"ENTERING TUNNEL", "TRANSITION", "BATTLE"}
#: Below this share of ticks delivering a pose, the window was mostly blind.
LOST_FRACTION = 0.8
#: ...except in a fight, where losing the panel is the DESIGNED behaviour and
#: not a finding: the battle camera parks the F1 bubble outside the ROI, and
#: the runner's own battle detector gates on exactly that loss. Without this
#: every battle window flags, and under a policy that judges flagged windows
#: immediately that is a model call per fight. Narrow on purpose -- RESET is
#: NOT exempt, because a reset holding at 100% lost is the party-board shape
#: this tier exists to catch.
LOST_GRACE_STATES = {"BATTLE"}
#: Pose movement under this across a whole window counts as parked.
PARKED_UNITS = 2.0


@dataclass
class WindowRecord:
    """One window: what was rendered, and what the machine noticed in it."""

    index: int
    start_ms: float
    end_ms: float
    start_rel_s: float
    end_rel_s: float
    sheet: str
    frames: int
    states: list[str] = field(default_factory=list)
    zones: list[str] = field(default_factory=list)
    gross_units: float = 0.0
    net_units: float = 0.0
    no_key_units: float = 0.0
    lost_fraction: float = 0.0
    scene: dict = field(default_factory=dict)
    parked: bool = False
    parked_windows: int = 0
    flags: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        data = dict(self.__dict__)
        for key in ("gross_units", "net_units", "no_key_units"):
            data[key] = round(data[key], 1)
        data["lost_fraction"] = round(data["lost_fraction"], 3)
        data["start_rel_s"] = round(data["start_rel_s"], 1)
        data["end_rel_s"] = round(data["end_rel_s"], 1)
        return data


def plan_windows(
    ticks: list[dict], *, window_s: float, complete_only: bool
) -> list[tuple[int, float, float]]:
    """Cut the run into fixed windows from its first tick.

    Fixed rather than event-anchored on purpose: this is the CONTINUOUS
    tier, and a window that moves to cover an anomaly is a window that
    leaves a hole somewhere else. ``complete_only`` withholds the final
    partial window, which is what ``--follow`` wants and what the end of a
    finished run does not.
    """
    if not ticks:
        return []
    t0 = float(ticks[0].get("t_ms") or 0.0)
    last = float(ticks[-1].get("t_ms") or 0.0)
    span = max(0.0, last - t0)
    step = window_s * 1000.0
    count = int(math.floor(span / step)) if complete_only else int(math.ceil(span / step))
    return [(i, t0 + i * step, t0 + (i + 1) * step) for i in range(max(0, count))]


def sample_by_time(
    frames: list[dict], start_ms: float, end_ms: float, want: int
) -> list[dict]:
    """`want` frames spread evenly across the window, snapped onto real ones.

    Never by frame COUNT: a flight recording's frames are not evenly spaced
    and a pinned burst would otherwise fill the sheet with one second of
    footage. Duplicates collapse, so a sparse window yields fewer cells than
    the grid could hold rather than repeating itself.
    """
    inside = [
        tick
        for tick in frames
        if start_ms <= float(tick.get("t_ms") or 0.0) <= end_ms
    ]
    if not inside or want <= 0:
        return []
    times = [float(tick.get("t_ms") or 0.0) for tick in inside]
    chosen: list[int] = []
    for i in range(want):
        target = start_ms + (end_ms - start_ms) * (i + 0.5) / want
        index = _nearest_index(times, target)
        if index not in chosen:
            chosen.append(index)
    chosen.sort()
    return [inside[i] for i in chosen]


def _zone(tick: dict) -> str | None:
    area = tick.get("current_area") or {}
    return area.get("graph") or tick.get("graph_name")


def _keys_held(tick: dict) -> bool:
    keys = tick.get("keys") or {}
    return any(bool(keys.get(name)) for name in ("up", "left", "right"))


def _pose(tick: dict):
    position = tick.get("position")
    if not position or len(position) < 2:
        return None
    try:
        return float(position[0]), float(position[1])
    except (TypeError, ValueError):
        return None


def movement(ticks: list[dict]) -> tuple[float, float, float]:
    """(gross, net, moved-with-no-keys) in world units over the window.

    Steps across a zone change, a telemetry gap or a teleport are excluded
    from the gross total: a distance nobody walked is not walking, and it is
    the gross-against-net comparison that makes churn legible.
    """
    gross = no_key = 0.0
    previous = None
    first = last = None
    for tick in ticks:
        pose = _pose(tick)
        if pose is None:
            previous = None
            continue
        t_ms = float(tick.get("t_ms") or 0.0)
        zone = _zone(tick)
        if first is None:
            first = pose
        last = pose
        if previous is not None:
            prev_pose, prev_t, prev_zone = previous
            step = math.dist(pose, prev_pose)
            elapsed = (t_ms - prev_t) / 1000.0
            walked = (
                zone == prev_zone
                and step <= TELEPORT_UNITS
                and 0.0 <= elapsed <= MAX_STEP_S
            )
            if walked:
                gross += step
                if not _keys_held(tick):
                    no_key += step
        previous = (pose, t_ms, zone)
    net = math.dist(first, last) if first and last else 0.0
    return gross, net, no_key


def scene_census(directory: Path, cells: list[dict]) -> dict:
    """Classify the sampled frames: how much of the window was not world.

    The cell frames only -- 36 of them is a fair sample of a 36 s window and
    the classifier is the expensive part of building a sheet.
    """
    census: dict[str, int] = {}
    import cv2 as cv

    for tick in cells:
        name = tick.get("frame")
        if not name:
            continue
        path = Path(directory) / name
        if not path.is_file():
            continue
        image = cv.imread(str(path))
        if image is None:
            continue
        try:
            label = classify_scene(image)
        except Exception:  # noqa: BLE001 - triage must never lose a sheet
            continue
        census[label] = census.get(label, 0) + 1
    return census


def triage(
    directory: Path,
    window_ticks: list[dict],
    cells: list[dict],
    *,
    window_s: float,
) -> dict:
    """The free signals: what a machine can say before a model looks.

    Every flag here POINTS; none of them concludes. That division is the
    same one docs/WATCHING.md draws for the storyboard's gap lines, and it
    is what keeps a wrong flag cheap.
    """
    states = []
    zones = []
    for tick in window_ticks:
        state = tick.get("mission_state")
        if state and state not in states:
            states.append(state)
        zone = _zone(tick)
        if zone and zone not in zones:
            zones.append(zone)

    gross, net, no_key = movement(window_ticks)
    # Coordinate health is the FIX's own answer, never "is there a position
    # field": the recorder carries the last known pose forward through a
    # loss, so a window that never read a coordinate still has a position on
    # every tick. Measured on run B, the party-panel windows report a pose
    # 100% of the time and read a coordinate 0% of the time.
    lost = (
        sum(1 for tick in window_ticks if _tick_lost(tick)) / len(window_ticks)
        if window_ticks
        else 0.0
    )
    census = scene_census(directory, cells)

    driving = any(state not in PARKED_STATES for state in states)
    graced = any(state in SCENE_GRACE_STATES for state in states)
    held = sum(1 for tick in window_ticks if _keys_held(tick))
    held_share = held / len(window_ticks) if window_ticks else 0.0

    flags: list[str] = []
    if held_share >= KEYS_HELD_SHARE and gross < BLOCKED_UNITS:
        flags.append(
            f"keys held {held_share * 100:.0f}% of the window, "
            f"toon moved {gross:.0f}u"
        )
    if driving and gross >= CHURN_GROSS_UNITS and net <= CHURN_NET_UNITS:
        flags.append(f"churn in place ({gross:.0f}u walked, {net:.0f}u net)")
    if no_key >= NO_KEY_UNITS:
        flags.append(f"moved {no_key:.0f}u with no keys held")
    fighting = any(state in LOST_GRACE_STATES for state in states) or any(
        tick.get("battle") for tick in window_ticks
    )
    if lost >= LOST_FRACTION and not fighting:
        flags.append(f"no coordinate read for {lost * 100:.0f}% of the window")
    if cells:
        limit = SCENE_RUN_GRACED_S if graced else SCENE_RUN_S
        for label in ("black", "void"):
            share = census.get(label, 0) / len(cells)
            seconds = share * window_s
            if seconds >= limit:
                flags.append(f"scene {label} ~{seconds:.0f}s")

    parked = gross < PARKED_UNITS and not held
    return {
        "states": states,
        "zones": zones,
        "gross_units": gross,
        "net_units": net,
        "no_key_units": no_key,
        "lost_fraction": lost,
        "scene": census,
        "parked": parked,
        "flags": flags,
    }


def caption(tick: dict, t0: float) -> str:
    """One line under a cell: time, state, keys, pose. All of it optional.

    Deliberately short. At 208 px a cell fits about 34 characters, and the
    trial that sized this found the belief caption is what lets a strong
    judge quote a number back -- and what lets a weak one repeat the bot's
    own misdiagnosis instead of looking at the picture.
    """
    seconds = (float(tick.get("t_ms") or 0.0) - t0) / 1000.0
    state = tick.get("mission_state") or "-"
    state = {
        "ENTERING TUNNEL": "ENTER-TUN",
        "RECOVER STUCK": "REC-STUCK",
        "RECOVER DOOR": "REC-DOOR",
        "RECOVER LOCALIZATION": "REC-LOC",
        "RECOVER LAFF": "REC-LAFF",
        "ACQUIRING": "ACQUIRE",
        "TRANSITION": "TRANSIT",
    }.get(state, state)
    keys = tick.get("keys") or {}
    held = "".join(
        letter
        for name, letter in (("up", "U"), ("left", "L"), ("right", "R"))
        if keys.get(name)
    )
    line = f"+{seconds:.0f}s {state} {held or '-'}"
    if tick.get("battle"):
        line += " BTL"
    pose = _pose(tick)
    line += f" ({pose[0]:.0f},{pose[1]:.0f})" if pose else " LOST"
    return line


def render(
    directory: Path,
    cells: list[dict],
    *,
    header: str,
    panel_roi,
    t0: float,
    grid: int,
    sheet_width: int,
    annotate: bool = True,
):
    """Compose one montage. Same overlay the storyboard and replay use."""
    import cv2 as cv
    import numpy as np

    cell_w = (sheet_width - 2 * MARGIN - GUTTER * (grid - 1)) // grid
    images = [
        load_cell_image(
            directory,
            Cell(
                tick=tick,
                t_ms=float(tick.get("t_ms") or 0.0),
                rel_ms=0.0,
                frame=tick.get("frame"),
            ),
            panel_roi,
            annotate=annotate,
        )
        for tick in cells
    ]
    shape = next((im.shape for im in images if im is not None), (600, 800, 3))
    image_h = max(1, round(cell_w * shape[0] / shape[1]))
    cell_h = image_h + CAPTION_H
    rows = max(1, math.ceil(len(cells) / grid)) if cells else 1
    rows = min(rows, grid)
    sheet_h = HEADER_H + 2 * MARGIN + rows * cell_h + GUTTER * (rows - 1)
    sheet = np.full((sheet_h, sheet_width, 3), 22, np.uint8)
    cv.putText(
        sheet,
        _fit_text(header, sheet_width - 2 * MARGIN, HEADER_SCALE),
        (MARGIN, 14),
        cv.FONT_HERSHEY_SIMPLEX,
        HEADER_SCALE,
        (235, 238, 242),
        1,
        cv.LINE_AA,
    )
    for index, tick in enumerate(cells):
        row, column = divmod(index, grid)
        if row >= rows:
            break
        x = MARGIN + column * (cell_w + GUTTER)
        y = HEADER_H + MARGIN + row * (cell_h + GUTTER)
        image = images[index]
        if image is None:
            image = np.full((image_h, cell_w, 3), 60, np.uint8)
            cv.putText(
                image,
                "frame missing",
                (5, image_h // 2),
                cv.FONT_HERSHEY_SIMPLEX,
                0.32,
                (200, 200, 200),
                1,
            )
        else:
            image = cv.resize(
                image, (cell_w, image_h), interpolation=cv.INTER_AREA
            )
        sheet[y : y + image_h, x : x + cell_w] = image
        cv.putText(
            sheet,
            _fit_text(caption(tick, t0), cell_w - 4, CAPTION_SCALE),
            (x + 2, y + image_h + 11),
            cv.FONT_HERSHEY_SIMPLEX,
            CAPTION_SCALE,
            (215, 220, 228),
            1,
            cv.LINE_AA,
        )
    return sheet


def header_for(
    record: WindowRecord, *, window_s: float, run_name: str
) -> str:
    """The sheet's own header, and the only cross-window state a judge gets.

    ``parked N windows`` is here because the judge is shown one window at a
    time and the two defects the 2026-08-10 trial found hardest -- a 15 s
    wedge and a 36 s indoor park -- are both "this has gone on too long",
    which no single window can show. Naming the run of quiet windows is what
    stops a judge excusing the fourth one as it excused the first.
    """
    parts = [
        f"{run_name}  W{record.index:03d}",
        f"+{record.start_rel_s:.0f}s..{record.end_rel_s:.0f}s",
        f"{record.frames}f",
    ]
    if record.zones:
        parts.append("/".join(record.zones))
    if record.states:
        parts.append(" ".join(record.states[:3]))
    line = "  |  ".join(parts)
    if record.parked:
        # Shown for a SINGLE parked window too: a whole window with no
        # movement and no keys held is already a finding, and the run of
        # them is the only way a judge seeing one window at a time can tell
        # a pause from a hang.
        line += (
            f"  |  PARKED {record.parked_windows * window_s:.0f}s "
            f"({record.parked_windows} window"
            f"{'s' if record.parked_windows != 1 else ''})"
        )
    if record.flags:
        line += "  |  !! " + " ; ".join(record.flags)
    return line


def build(
    directory: Path,
    *,
    out_dir: Path | None = None,
    window_s: float = DEFAULT_WINDOW_S,
    grid: int = DEFAULT_GRID,
    sheet_width: int = DEFAULT_SHEET_WIDTH,
    complete_only: bool = False,
    start_index: int = 0,
    annotate: bool = True,
) -> tuple[Path, list[WindowRecord]]:
    """Render every window from ``start_index`` on; return what was written.

    Re-running is safe and idempotent: a window is keyed by its index, so a
    ``--follow`` pass that overlaps an earlier one overwrites the same file
    rather than renumbering everything after it.
    """
    import cv2 as cv

    directory = Path(directory)
    out = Path(out_dir) if out_dir else directory / "watch" / "live"
    out.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(directory)
    ticks = load_telemetry(directory)
    if not ticks:
        return out, []
    panel_roi = panel_roi_in_frame(manifest)
    t0 = float(ticks[0].get("t_ms") or 0.0)
    frames = frame_ticks(ticks, frames_on_disk(directory))

    # The parked-run counter has to start from the whole run, not from
    # start_index, or a --follow pass would restart the count every poll and
    # a run parked for ten minutes would never say so.
    records: list[WindowRecord] = []
    parked_run = 0
    for index, start_ms, end_ms in plan_windows(
        ticks, window_s=window_s, complete_only=complete_only
    ):
        window_ticks = [
            tick
            for tick in ticks
            if start_ms <= float(tick.get("t_ms") or 0.0) <= end_ms
        ]
        if not window_ticks:
            parked_run = 0
            continue
        cells = sample_by_time(frames, start_ms, end_ms, grid * grid)
        signals = (
            triage(directory, window_ticks, cells, window_s=window_s)
            if index >= start_index
            else {"parked": False, "flags": [], "states": [], "zones": [],
                  "gross_units": 0.0, "net_units": 0.0, "no_key_units": 0.0,
                  "lost_fraction": 0.0, "scene": {}}
        )
        if index < start_index:
            # Cheap pass: we still need movement to keep the parked run
            # honest, but not the scene classifier or a rendered sheet.
            gross, _net, _no_key = movement(window_ticks)
            signals["parked"] = gross < PARKED_UNITS and not any(
                _keys_held(tick) for tick in window_ticks
            )
        parked_run = parked_run + 1 if signals["parked"] else 0

        record = WindowRecord(
            index=index,
            start_ms=start_ms,
            end_ms=end_ms,
            start_rel_s=(start_ms - t0) / 1000.0,
            end_rel_s=(end_ms - t0) / 1000.0,
            sheet=f"w{index:03d}.jpg",
            frames=len(cells),
            parked_windows=parked_run,
            **{
                key: signals[key]
                for key in (
                    "states", "zones", "gross_units", "net_units",
                    "no_key_units", "lost_fraction", "scene", "parked", "flags",
                )
            },
        )
        if index < start_index:
            continue
        if not cells:
            # No footage in this window at all. Say so in the manifest
            # rather than writing a sheet of grey boxes.
            record.flags.append("no frames on disk for this window")
            records.append(record)
            continue
        sheet = render(
            directory,
            cells,
            header=header_for(
                record, window_s=window_s, run_name=directory.name
            ),
            panel_roi=panel_roi,
            t0=t0,
            grid=grid,
            sheet_width=sheet_width,
            annotate=annotate,
        )
        cv.imwrite(
            str(out / record.sheet),
            sheet,
            [int(cv.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
        )
        records.append(record)

    _write_manifest(out, directory, records, window_s=window_s, grid=grid)
    return out, records


def _write_manifest(
    out: Path,
    directory: Path,
    records: list[WindowRecord],
    *,
    window_s: float,
    grid: int,
) -> None:
    """Merge this pass's rows into the manifest, keyed on window index.

    Merged rather than replaced so a ``--follow`` pass that only rendered
    the newest window does not throw away the rows for everything before it.
    """
    path = out / "manifest.json"
    rows: dict[int, dict] = {}
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            for row in existing.get("windows", []):
                rows[int(row["index"])] = row
        except (ValueError, KeyError, TypeError):
            rows = {}
    for record in records:
        rows[record.index] = record.as_dict()
    ordered = [rows[key] for key in sorted(rows)]
    path.write_text(
        json.dumps(
            {
                "recording": directory.name,
                "window_s": window_s,
                "grid": grid,
                "windows": ordered,
                "flagged": [row["index"] for row in ordered if row.get("flags")],
            },
            indent=1,
        ),
        encoding="utf-8",
    )


def newest_recording(root: Path) -> Path | None:
    """The recording being written to right now, or None if there is none.

    Keyed on ``telemetry.jsonl``'s mtime, and each word of that is a live
    finding from 2026-08-11. NOT the directory NAME: the recorder's stamp
    and the supervisor's log clock ran an hour apart that night, so a name
    is not a wall clock. NOT the directory's own mtime either, which on
    Windows does not reliably move when a file inside it is appended to.
    The run that is live is the one being APPENDED TO, and that is exactly
    what the telemetry mtime says.

    A directory with no telemetry yet is skipped: the recorder creates the
    folder a moment before its first write, and switching to it in that gap
    would leave the watcher pointed at a run with no ticks.
    """
    best: Path | None = None
    best_mtime = -1.0
    try:
        entries = list(Path(root).iterdir())
    except OSError:
        return None
    for entry in entries:
        if not entry.is_dir():
            continue
        try:
            mtime = (entry / "telemetry.jsonl").stat().st_mtime
        except OSError:
            continue
        if mtime > best_mtime:
            best_mtime = mtime
            best = entry
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build watch-tier contact sheets from a recording."
    )
    parser.add_argument(
        "recording",
        type=Path,
        nargs="?",
        help="a recording directory; with --latest, the folder they live in "
        "(default: recordings)",
    )
    parser.add_argument(
        "--latest",
        action="store_true",
        help="watch the NEWEST recording under `recording`, and switch to a "
        "newer one when it appears. The supervisor opens a fresh recording "
        "on every bot restart, so without this a --follow session silently "
        "tails a run that stopped growing.",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--window-s", type=float, default=DEFAULT_WINDOW_S)
    parser.add_argument("--grid", type=int, default=DEFAULT_GRID)
    parser.add_argument("--sheet-width", type=int, default=DEFAULT_SHEET_WIDTH)
    parser.add_argument("--no-annotate", action="store_true")
    parser.add_argument(
        "--follow",
        action="store_true",
        help="tail a run that is still being written; only complete windows "
        "are emitted, and the partial tail lands when the run stops.",
    )
    parser.add_argument("--poll-s", type=float, default=10.0)
    args = parser.parse_args(argv)

    root = args.recording or Path("recordings" if args.latest else ".")
    if not root.is_dir():
        parser.error(f"no such directory: {root}")
    if args.latest and args.out:
        # Each recording writes into its own watch/live; one --out would
        # have several runs overwriting each other's sheets.
        parser.error("--out cannot be combined with --latest")

    if args.latest:
        directory = newest_recording(root)
        if directory is None:
            parser.error(f"no recording with telemetry under {root}")
        print(f"newest recording: {directory.name}", flush=True)
    else:
        directory = root
        if not (directory / "telemetry.jsonl").is_file():
            parser.error(f"no telemetry.jsonl in {directory}")

    common = dict(
        out_dir=args.out,
        window_s=args.window_s,
        grid=args.grid,
        sheet_width=args.sheet_width,
        annotate=not args.no_annotate,
    )

    if not args.follow:
        out, records = build(directory, complete_only=False, **common)
        flagged = [r for r in records if r.flags]
        print(f"{len(records)} window(s) -> {out}")
        for record in flagged:
            print(
                f"  !! W{record.index:03d} "
                f"+{record.start_rel_s:.0f}s: {'; '.join(record.flags)}"
            )
        print(f"{len(flagged)} flagged. manifest.json lists every window.")
        return 0

    # Line-buffered, because --follow's whole output goes down a pipe to
    # whoever is watching, and Python block-buffers a redirected stdout: the
    # first live run emitted eight windows and printed NOTHING to its reader
    # until the process was killed. A watcher that cannot see its own
    # sidecar is not watching.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:  # pragma: no cover - very old interpreters
        pass
    target = "the newest recording" if args.latest else str(directory)
    print(f"following {target} (Ctrl-C to stop)", flush=True)
    done = 0
    try:
        while True:
            if args.latest:
                newest = newest_recording(root)
                if newest is not None and newest != directory:
                    # Flush the run we are leaving: its final partial window
                    # would otherwise be the one stretch nobody ever sees.
                    build(
                        directory, complete_only=False, start_index=done,
                        **common
                    )
                    print(
                        f"** the bot restarted -- switching to "
                        f"{newest.name}",
                        flush=True,
                    )
                    directory = newest
                    done = 0
            out, records = build(
                directory, complete_only=True, start_index=done, **common
            )
            fresh = [r for r in records if r.index >= done]
            for record in fresh:
                mark = "!!" if record.flags else "  "
                print(
                    f"{mark} {directory.name} W{record.index:03d} "
                    f"+{record.start_rel_s:.0f}s {record.frames}f "
                    f"{'; '.join(record.flags)}".rstrip(),
                    flush=True,
                )
            if fresh:
                done = max(r.index for r in fresh) + 1
            time.sleep(max(1.0, args.poll_s))
    except KeyboardInterrupt:
        # The tail: whatever window was still filling when we were stopped.
        out, records = build(
            directory, complete_only=False, start_index=done, **common
        )
        print(f"\nstopped. {len(records)} final window(s) -> {out}", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
