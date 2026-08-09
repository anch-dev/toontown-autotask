"""Tests for watch_incident.py, the agent-facing incident viewer.

Everything runs against synthetic recordings built in a temp directory:
small generated frames, a few dozen telemetry ticks, and — for one variant —
an events.jsonl. No game, no CUDA, no real recording required.
"""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import cv2 as cv
import numpy as np

import tools.watch_incident as watch

FRAME_SIZE = (64, 48)  # width, height


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


def _tick(
    t_ms: float,
    *,
    frame: str | None = None,
    state: str = "DRIVING",
    status: str = "LEG 1/1 ttc -> loopylane (drive through) | DRIVING",
    ready: bool = True,
    battle: bool = False,
    up: bool = True,
) -> dict:
    return {
        "t_ms": float(t_ms),
        "wall_time": 1785712016.0 + t_ms / 1000.0,
        "frame": frame,
        "frame_dropped": False,
        "status": status,
        "mission_state": state,
        "leg_index": 0,
        "leg": "ttc -> loopylane (drive through)",
        "fix": {
            "raw": {},
            "smoothed": None,
            "ready": ready,
            "lost": not ready,
            "used_cached_heading": False,
            "status": "OK" if ready else "COORDINATES DEGRADED",
            "dead_reckoned": False,
            "blind_seconds": 0.0,
        },
        "position": [10.0 + t_ms / 1000.0, -20.0] if ready else None,
        "heading": 271.5 if ready else None,
        "route_node_ids": None,
        "graph_name": "loopylane",
        "command": None,
        "command_unbiased": None,
        "detections": None,
        "threats": None,
        "avoidance": None,
        "keys": {"up": up, "left": False, "right": False},
        "battle": battle,
        "door_guard": None,
        "current_area": {"graph": "loopylane", "name": "Loopy Lane"},
        "cog_inference_ms": None,
        "loop_ms": 20.0,
    }


def _write_frame(path: Path) -> None:
    image = np.zeros((FRAME_SIZE[1], FRAME_SIZE[0], 3), dtype=np.uint8)
    image[:, :] = (40, 90, 140)
    cv.imwrite(str(path), image)


def _write_manifest(directory: Path, **extra) -> None:
    manifest = {
        "entry_point": "navigate_mission",
        "argv": ["navigate_mission.py", "--record"],
        "frame_size": list(FRAME_SIZE),
        "coordinate_frame_size": [800, 600],
        "git_rev": "deadbeef",
    }
    manifest.update(extra)
    (directory / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


# Every one of these is a frame time in the dense fixture (frames land on
# even tick indices, i.e. t_ms 1000, 1200, 1400, ...), so an event's marker
# has an exact cell to land in and the assertions are not about rounding.
EVENT_TIMES = {
    "recorder_start": 1000.0,
    "fsm_transition": 3000.0,
    "handler_outcome": 4000.0,
    "refusal": 5000.0,  # burst START; the event is written at 6400
    "battle_start": 6400.0,
    "reset": 6600.0,
    "battle_end": 6800.0,
    "quantum_flux": 7000.0,
    "mission": 7200.0,
    "user_mark": 7400.0,
    "auto": 7600.0,
    "executor": 7800.0,
    "pin": 8000.0,
    "recorder_stop": 8800.0,
}
REFUSAL_LAST_T_MS = 6400.0
PIN_LAST_T_MS = 8600.0


def build_dense_recording(directory: Path, *, with_events: bool) -> Path:
    """80 ticks at 100 ms with a frame every other tick (PNG, uniform).

    Shape of the run: IDLE, then DRIVING, then a 3 s coordinate loss with a
    battle inside it, then DRIVING again.
    """
    directory.mkdir(parents=True, exist_ok=True)
    _write_manifest(directory)
    ticks: list[dict] = []
    for index in range(80):
        t_ms = 1000.0 + 100.0 * index
        if index < 20:
            state, status, ready = (
                "IDLE",
                "LEG 1/1 ttc -> loopylane (drive through) | "
                "IDLE - WAITING TO START",
                True,
            )
        elif index < 40:
            state, status, ready = "DRIVING", None, True
        elif index < 70:
            state, status, ready = "DRIVING", None, False
        else:
            state, status, ready = (
                "DRIVING",
                "LEG 1/1 ttc -> loopylane (drive through) | DRIVING | AVOIDING",
                True,
            )
        frame = None
        if index % 2 == 0:
            frame = f"rec_{round(t_ms)}.png"
            _write_frame(directory / frame)
        kwargs = {"state": state, "ready": ready, "frame": frame}
        if status is not None:
            kwargs["status"] = status
        ticks.append(_tick(t_ms, battle=55 <= index <= 64, **kwargs))
    (directory / "telemetry.jsonl").write_text(
        "".join(json.dumps(tick) + "\n" for tick in ticks), encoding="utf-8"
    )

    if with_events:
        _write_events(directory)
    return directory


def _event(kind: str, data: dict, *, frame: str | None = None) -> str:
    """One events.jsonl line in the recorder's exact envelope."""
    return json.dumps(
        {
            "v": 1,
            "t_ms": EVENT_TIMES[kind],
            "wall": "2026-08-03T21:00:00.123456+00:00",
            "kind": kind,
            # The recorder stamps the MOST RECENT saved frame, which is a
            # hint and not the nearest one — the fixture deliberately never
            # makes it agree with what the sampler would pick.
            "frame": frame,
            "data": data,
        }
    )


def _write_events(directory: Path) -> None:
    """The wave-2 emit points in their final data shapes.

    Written in EMIT order, which is not t_ms order: a refusal is coalesced
    and flushed when its burst ends, so it lands in the file after events
    that happened during it. That is the real recorder's behaviour and the
    reason `load_events` sorts.
    """
    lines = [
        _event(
            "recorder_start",
            {
                "mode": "flight",
                "entry_point": "navigate_mission",
                "directory": str(directory),
                "frame_fps": 15.0,
            },
        ),
        _event(
            "fsm_transition",
            {
                "from": "IDLE",
                "to": "DRIVING",
                "anomaly": None,
                "reason": "route acquired",
            },
            frame="rec_2800.png",
        ),
        _event(
            "handler_outcome",
            {
                "handler": "door_recovery",
                "state": "RECOVER_DOOR",
                "outcome": "DONE",
                "reset_graph": True,
                "reason": "walked back out",
            },
        ),
        _event("battle_start", {"state_from": "DRIVING"}),
        _event(
            "reset",
            {
                "context": "battle escalation",
                "result": "in_place",
                "location": "Toontown Central",
            },
        ),
        _event(
            "battle_end",
            {"outcome": "WON", "levels": [1, 2], "gags_spent": 3},
        ),
        # An OPEN vocabulary: this kind exists nowhere in the bot and must
        # still render rather than crash or print a blank line.
        _event("quantum_flux", {"weird": 1, "thing": "x"}),
        _event(
            "mission",
            {
                "event": "leg_advance",
                "leg": "ttc -> loopylane (drive through)",
                "detail": None,
            },
        ),
        _event("user_mark", {"note": "here is where it goes wrong"}),
        _event("auto", {"decision": "START", "reason": "task picked"}),
        _event(
            "executor",
            {
                "phase": "VERIFY",
                "task": "Cold Callers",
                "detail": "book says 2 of 3",
            },
        ),
        _event(
            "pin",
            {
                "cause": "cog standoff",
                "causes": ["cog standoff", "still stuck"],
                "first_t_ms": 7000.0,
                "last_t_ms": PIN_LAST_T_MS,
                "frames": 10,
            },
        ),
        # OUT OF ORDER on purpose: t_ms 5000 written after everything up to
        # 8000, because the burst only ended at 6400 and the flush came later.
        _event(
            "refusal",
            {
                "reader": "coordinate_detector",
                "reason": "sign unclassifiable",
                "count": 50,
                "first_t_ms": EVENT_TIMES["refusal"],
                "last_t_ms": REFUSAL_LAST_T_MS,
                "detail": {"row": "x"},
            },
        ),
        _event(
            "recorder_stop",
            {
                "mode": "flight",
                "ticks": 80,
                "frames_written": 40,
                "frames_dropped": 0,
            },
        ),
        "this line is not json at all",
        "[1, 2, 3]",
        "",
    ]
    (directory / "events.jsonl").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def build_sparse_recording(directory: Path) -> Path:
    """A flight-recorder shape: dense telemetry, ~1 fps JPEG keyframes."""
    directory.mkdir(parents=True, exist_ok=True)
    _write_manifest(directory)
    ticks: list[dict] = []
    for index in range(80):
        t_ms = 1000.0 + 100.0 * index
        frame = None
        if round(t_ms) % 1000 == 0:
            frame = f"rec_{round(t_ms)}.jpg"
            _write_frame(directory / frame)
        ticks.append(_tick(t_ms, frame=frame))
    (directory / "telemetry.jsonl").write_text(
        "".join(json.dumps(tick) + "\n" for tick in ticks), encoding="utf-8"
    )
    return directory


#: The flight fixture's pinned stretch: dense frames really on disk.
PIN_WINDOW = (5000.0, 6000.0)


def build_flight_recording(directory: Path) -> Path:
    """The flight recorder's shape: a name issued per frame, few on disk.

    Every tick captures a frame and telemetry names it, but the ring keeps
    all but the ~1 fps keyframes in memory and drops them. The pinned window
    is the exception: those frames really are written. `frame_mode` is
    "ring" throughout — it documents the mechanism; only the directory says
    which files exist.
    """
    directory.mkdir(parents=True, exist_ok=True)
    _write_manifest(
        directory,
        mode="flight",
        frames_captured=80,
        frames_written=0,
        keyframes_written=8,
        pins=1,
    )
    ticks: list[dict] = []
    on_disk = 0
    for index in range(80):
        t_ms = 1000.0 + 100.0 * index
        name = f"rec_{round(t_ms)}.jpg"
        keyframe = round(t_ms) % 1000 == 0
        pinned = PIN_WINDOW[0] <= t_ms <= PIN_WINDOW[1]
        if keyframe or pinned:
            _write_frame(directory / name)
            on_disk += 1
        tick = _tick(t_ms, frame=name)
        tick["frame_mode"] = "ring"
        ticks.append(tick)
    (directory / "telemetry.jsonl").write_text(
        "".join(json.dumps(tick) + "\n" for tick in ticks), encoding="utf-8"
    )
    assert on_disk < 80  # the whole point of the fixture
    return directory


class RecordingCase(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="watch-test-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def tree(self, directory: Path) -> set[str]:
        return {
            str(path.relative_to(directory)).replace("\\", "/")
            for path in directory.rglob("*")
        }

    def load(self, directory: Path):
        from tools.replay_recording import load_manifest, load_telemetry

        return (
            load_manifest(directory),
            load_telemetry(directory),
            watch.load_events(directory),
        )


# --------------------------------------------------------------------------
# events.jsonl parsing and summaries
# --------------------------------------------------------------------------


class EventLoadingTests(RecordingCase):
    def test_absent_events_file_is_empty(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        self.assertEqual(watch.load_events(directory), [])

    def test_malformed_lines_are_skipped(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=True)
        events = watch.load_events(directory)
        # 14 well-formed objects; the junk line, the JSON array and the blank
        # line are all dropped without raising.
        self.assertEqual(len(events), len(EVENT_TIMES))
        self.assertEqual(events[0].kind, "recorder_start")
        self.assertEqual(events[-1].kind, "recorder_stop")

    def test_events_are_sorted_by_t_ms(self) -> None:
        # The refusal is written LAST (flushed at burst end) but starts at
        # 5000, so file order is not timeline order. Reading the file order
        # would put a cause after its effect and misnumber every incident.
        directory = build_dense_recording(self.root / "r", with_events=True)
        raw = [
            json.loads(line)["kind"]
            for line in (directory / "events.jsonl").read_text().splitlines()
            if line.startswith("{")
        ]
        self.assertGreater(raw.index("refusal"), raw.index("pin"))

        events = watch.load_events(directory)
        times = [event.t_ms for event in events]
        self.assertEqual(times, sorted(times))
        kinds = [event.kind for event in events]
        self.assertLess(kinds.index("refusal"), kinds.index("pin"))

    def test_event_frame_is_a_hint_not_the_nearest_frame(self) -> None:
        # The recorder stamps the most recent saved frame at emit time; the
        # sampler must keep choosing by t_ms.
        directory = build_dense_recording(self.root / "r", with_events=True)
        events = watch.load_events(directory)
        transition = next(e for e in events if e.kind == "fsm_transition")
        self.assertEqual(transition.frame, "rec_2800.png")
        self.assertEqual(transition.t_ms, 3000.0)

    def summary_for(self, kind: str, data: dict) -> str:
        return watch.Event(0.0, kind, data).summary

    def test_fsm_transition_summary(self) -> None:
        self.assertEqual(
            self.summary_for(
                "fsm_transition",
                {"from": "DRIVING", "to": "RESET", "anomaly": None, "reason": None},
            ),
            "DRIVING->RESET",
        )
        # The anomaly is WHY the FSM moved and is the whole value of the line.
        self.assertEqual(
            self.summary_for(
                "fsm_transition",
                {
                    "from": "DRIVING",
                    "to": "RECOVER STUCK",
                    "anomaly": "STALLED",
                    "reason": "soft stall",
                },
            ),
            "DRIVING->RECOVER STUCK (STALLED): soft stall",
        )

    def test_handler_outcome_summary(self) -> None:
        self.assertEqual(
            self.summary_for(
                "handler_outcome",
                {
                    "handler": "door_recovery",
                    "state": "RECOVER_DOOR",
                    "outcome": "DONE",
                    "reset_graph": True,
                    "reason": "walked back out",
                },
            ),
            "door_recovery/RECOVER_DOOR->DONE +reset_graph: walked back out",
        )
        self.assertEqual(
            self.summary_for(
                "handler_outcome",
                {"handler": "laff_recovery", "outcome": "ESCALATE"},
            ),
            "laff_recovery->ESCALATE",
        )

    def test_reset_summary(self) -> None:
        self.assertEqual(
            self.summary_for(
                "reset",
                {
                    "context": "battle escalation",
                    "result": "in_place",
                    "location": "Toontown Central",
                },
            ),
            "battle escalation->in_place @ Toontown Central",
        )

    def test_battle_summaries(self) -> None:
        self.assertIn(
            "DRIVING",
            self.summary_for("battle_start", {"state_from": "DRIVING"}),
        )
        summary = self.summary_for(
            "battle_end", {"outcome": "WON", "levels": [1, 2], "gags_spent": 3}
        )
        self.assertIn("WON", summary)
        self.assertIn("levels=[1,2]", summary)
        self.assertIn("gags 3", summary)

    def test_mission_auto_executor_summaries(self) -> None:
        self.assertEqual(
            self.summary_for(
                "mission", {"event": "leg_advance", "leg": "ttc -> loopylane"}
            ),
            "leg_advance: ttc -> loopylane",
        )
        self.assertEqual(
            self.summary_for("auto", {"decision": "START", "reason": "task picked"}),
            "START: task picked",
        )
        self.assertEqual(
            self.summary_for(
                "executor",
                {"phase": "VERIFY", "task": "Cold Callers", "detail": "book says 2 of 3"},
            ),
            "VERIFY Cold Callers: book says 2 of 3",
        )

    def test_refusal_summary_is_a_burst(self) -> None:
        summary = self.summary_for(
            "refusal",
            {
                "reader": "coordinate_detector",
                "reason": "sign unclassifiable",
                "count": 50,
                "first_t_ms": 5000,
                "last_t_ms": 6400,
                "detail": {"row": "x"},
            },
        )
        self.assertIn("coordinate_detector x50", summary)
        self.assertIn("sign unclassifiable", summary)
        self.assertIn("over 1.4s", summary)
        self.assertIn("row", summary)  # the first occurrence's detail

    def test_pin_summary_prefers_the_causes_list(self) -> None:
        # A re-pin EXTENDS the window rather than opening a second one, so
        # `causes` is everything that fired into this stretch and `cause` is
        # only the first of them.
        summary = self.summary_for(
            "pin",
            {
                "cause": "cog standoff",
                "causes": ["cog standoff", "still stuck"],
                "first_t_ms": 7000,
                "last_t_ms": 8600,
                "frames": 10,
            },
        )
        self.assertIn("cog standoff + still stuck", summary)
        self.assertIn("10 frames", summary)
        self.assertIn("over 1.6s", summary)
        # A pin with only the singular key still reads.
        self.assertIn(
            "lone cause", self.summary_for("pin", {"cause": "lone cause"})
        )

    def test_recorder_bracket_summaries(self) -> None:
        self.assertIn(
            "flight mode",
            self.summary_for(
                "recorder_start",
                {"mode": "flight", "entry_point": "navigate_mission", "frame_fps": 15.0},
            ),
        )
        self.assertIn(
            "80 ticks",
            self.summary_for(
                "recorder_stop",
                {"mode": "flight", "ticks": 80, "frames_written": 40, "frames_dropped": 0},
            ),
        )

    def test_user_mark_summary(self) -> None:
        self.assertEqual(
            self.summary_for("user_mark", {"note": "look here"}), "look here"
        )

    def test_unknown_kind_renders_generically(self) -> None:
        event = watch.Event(0.0, "quantum_flux", {"weird": 1, "thing": "x"})
        self.assertIn("weird=1", event.summary)
        self.assertIn("thing=x", event.summary)

    def test_known_kind_with_unknown_shape_falls_back(self) -> None:
        # A future fsm_transition that spells its fields differently must
        # still say something rather than "?" -> "?" or nothing at all.
        event = watch.Event(0.0, "fsm_transition", {"blah": 2})
        self.assertEqual(event.summary, "blah=2")

    def test_empty_data_is_blank_not_a_crash(self) -> None:
        self.assertEqual(watch.Event(0.0, "reset", {}).summary, "")


# --------------------------------------------------------------------------
# --list
# --------------------------------------------------------------------------


class IncidentListTests(RecordingCase):
    def run_cli(self, *argv: str) -> tuple[int, str]:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = watch.main(list(argv))
        return code, buffer.getvalue()

    def test_list_with_events_is_one_line_per_event(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=True)
        code, output = self.run_cli(str(directory), "--list")
        self.assertEqual(code, 0)
        self.assertIn(f"{len(EVENT_TIMES)} events from events.jsonl", output)
        self.assertIn(f"{len(EVENT_TIMES)} incident(s)", output)
        # One readable line per wave-2 emit point.
        for expected in (
            "recorder_start    flight mode, navigate_mission",
            "fsm_transition    IDLE->DRIVING: route acquired",
            "handler_outcome   door_recovery/RECOVER_DOOR->DONE +reset_graph",
            "refusal           coordinate_detector x50: sign unclassifiable",
            "battle_start      from DRIVING",
            "reset             battle escalation->in_place @ Toontown Central",
            "battle_end        WON levels=[1,2] gags 3",
            "mission           leg_advance: ttc -> loopylane",
            "user_mark         here is where it goes wrong",
            "auto              START: task picked",
            "executor          VERIFY Cold Callers: book says 2 of 3",
            "pin               cog standoff + still stuck (10 frames",
            "recorder_stop     flight mode, 80 ticks",
        ):
            self.assertIn(expected, output)
        # The open vocabulary reaches the timeline generically.
        self.assertIn("quantum_flux      weird=1 thing=x", output)

    def test_burst_kinds_carry_their_span_in_the_list(self) -> None:
        # A refusal and a pin are stretches, not moments; the list shows the
        # span so an agent can widen the window before rendering.
        directory = build_dense_recording(self.root / "r", with_events=True)
        _, ticks, events = self.load(directory)
        incidents = watch.build_incidents(ticks, events)
        refusal = next(i for i in incidents if i.kind == "refusal")
        self.assertEqual(refusal.end_ms, REFUSAL_LAST_T_MS)
        self.assertAlmostEqual(refusal.span_ms, 1400.0)
        pin = next(i for i in incidents if i.kind == "pin")
        self.assertEqual(pin.end_ms, PIN_LAST_T_MS)
        # A moment-shaped kind has no span at all.
        transition = next(i for i in incidents if i.kind == "fsm_transition")
        self.assertIsNone(transition.end_ms)

    def test_burst_window_covers_the_whole_burst(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=True)
        _, ticks, events = self.load(directory)
        incidents = watch.build_incidents(ticks, events)
        refusal = next(i for i in incidents if i.kind == "refusal")
        window = watch.window_for_incident(refusal, pre_s=1.0, post_s=1.0)
        # Ten seconds either side of the START of a burst would never show
        # its end; the post padding hangs off last_t_ms instead.
        self.assertEqual(window.start_ms, EVENT_TIMES["refusal"] - 1000.0)
        self.assertEqual(window.end_ms, REFUSAL_LAST_T_MS + 1000.0)

    def test_list_without_events_synthesizes_from_telemetry(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        code, output = self.run_cli(str(directory), "--list")
        self.assertEqual(code, 0)
        self.assertIn("no events.jsonl -> synthesized from telemetry", output)
        self.assertIn("run_start", output)
        self.assertIn("run_end", output)
        self.assertIn("IDLE -> DRIVING", output)
        self.assertIn("coord_lost", output)
        self.assertIn("battle_start", output)
        self.assertIn("battle_end", output)

    def test_synthesized_incidents_are_indexed_and_ordered(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, events = self.load(directory)
        incidents = watch.build_incidents(ticks, events)
        self.assertEqual(
            [incident.index for incident in incidents],
            list(range(len(incidents))),
        )
        times = [incident.t_ms for incident in incidents]
        self.assertEqual(times, sorted(times))
        self.assertEqual(incidents[0].kind, "run_start")
        self.assertEqual(incidents[-1].kind, "run_end")
        self.assertTrue(
            all(incident.source == "telemetry" for incident in incidents)
        )

    def test_coordinate_loss_run_carries_its_span(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, _ = self.load(directory)
        incidents = watch.synthesize_incidents(ticks)
        lost = [i for i in incidents if i.kind == "coord_lost"]
        self.assertEqual(len(lost), 1)
        # Ticks 40..69 are not ready: 3.0 s, comfortably over the 2 s floor.
        self.assertAlmostEqual(lost[0].span_ms, 3000.0, delta=150.0)

    def test_short_coordinate_loss_is_not_an_incident(self) -> None:
        ticks = [
            _tick(1000.0 + 100 * index, ready=not (10 <= index <= 15))
            for index in range(40)
        ]
        incidents = watch.synthesize_incidents(ticks)
        self.assertEqual([i for i in incidents if i.kind == "coord_lost"], [])

    def test_status_flicker_is_debounced(self) -> None:
        base = "LEG 1/1 a -> b (drive through) | DRIVING"
        ticks = []
        for index in range(60):
            # One-tick flickers every 10 ticks, plus a live counter that
            # changes on every single tick.
            status = f"{base} | DEAD RECKONING {index / 10.0:.1f}s"
            if index % 10 == 5:
                status = f"{base} | AVOIDING"
            ticks.append(_tick(1000.0 + 100 * index, status=status))
        incidents = watch.synthesize_incidents(ticks)
        self.assertEqual([i for i in incidents if i.kind == "status"], [])

    def test_sustained_status_change_is_an_incident(self) -> None:
        prefix = "LEG 1/1 a -> b (drive through) | ENTERING TUNNEL"
        ticks = [
            _tick(
                1000.0 + 100 * index,
                state="ENTERING TUNNEL",
                status=f"{prefix} | {'FACING DOOR' if index < 20 else 'PUSHING IN'}",
            )
            for index in range(40)
        ]
        incidents = watch.synthesize_incidents(ticks)
        statuses = [i for i in incidents if i.kind == "status"]
        self.assertEqual(len(statuses), 1)
        self.assertEqual(statuses[0].summary, "ENTERING TUNNEL | PUSHING IN")
        self.assertEqual(statuses[0].t_ms, 3000.0)

    def test_status_phase_drops_the_leg_prefix(self) -> None:
        self.assertEqual(
            watch.status_phase("LEG 1/2 ttc -> loopylane (drive) | RESETTING"),
            "RESETTING",
        )
        self.assertEqual(watch.status_phase("just a status"), "just a status")
        self.assertEqual(watch.status_phase(None), "-")

    def test_list_limit(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, output = self.run_cli(str(directory), "--list", "--limit", "2")
        self.assertIn("more (--limit 0 for all)", output)

    def test_missing_telemetry_reports_and_returns_one(self) -> None:
        empty = self.root / "empty"
        empty.mkdir()
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = watch.main([str(empty), "--list"])
        self.assertEqual(code, 1)
        self.assertIn("No telemetry", buffer.getvalue())

    def test_not_a_directory_exits(self) -> None:
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            watch.main([str(self.root / "nope"), "--list"])


# --------------------------------------------------------------------------
# Window planning: sampling, nearest frames, captions
# --------------------------------------------------------------------------


class PlanningTests(RecordingCase):
    def test_capacity_caps_the_cells_and_fills_the_sheets(self) -> None:
        # Capacity is a CAP, not a quota — it stopped being a quota when the
        # identical-cell collapse landed. A small window still fills, because
        # the freed cells are re-spent on frames outside the collapsed
        # stretch; a window whose spare frames are all INSIDE that stretch
        # (this fixture's 3 s blind park) genuinely has less to show, and
        # padding it back out with copies of one picture is the thing the
        # collapse exists to stop.
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, events = self.load(directory)
        window = watch.window_around(5000.0, span_s=8.0)

        plan = watch.plan_window(ticks, events, window, cols=3, rows=4, max_sheets=1)
        self.assertEqual(len(plan.cells), 12)
        self.assertEqual(len(plan.sheets), 1)

        plan = watch.plan_window(ticks, events, window, cols=3, rows=4, max_sheets=3)
        self.assertLessEqual(len(plan.cells), 36)
        self.assertEqual(sum(len(sheet) for sheet in plan.sheets), len(plan.cells))
        self.assertTrue(all(len(sheet) <= 12 for sheet in plan.sheets))
        # Uncollapsed, this window is 36 cells of which 14 are one picture.
        self.assertEqual(len(plan.cells), 26)
        self.assertTrue(
            any(
                "unchanged for" in line
                for cell in plan.cells
                for line in cell.caption
            )
        )

    def test_cells_are_time_ordered_and_inside_the_window(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, events = self.load(directory)
        window = watch.window_around(5000.0, span_s=4.0)
        plan = watch.plan_window(ticks, events, window)
        times = [cell.t_ms for cell in plan.cells]
        self.assertEqual(times, sorted(times))
        self.assertTrue(all(window.start_ms <= t <= window.end_ms for t in times))
        self.assertIsNone(plan.note)

    def test_fewer_frames_than_cells_uses_every_frame_once(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, events = self.load(directory)
        # 1.0 s window holds 5 frames at the 200 ms frame cadence, and no
        # frame may be shown twice however much capacity is spare.
        window = watch.window_around(5000.0, span_s=1.0)
        plan = watch.plan_window(ticks, events, window, collapse=False)
        times = [cell.t_ms for cell in plan.cells]
        self.assertEqual(times, [4600.0, 4800.0, 5000.0, 5200.0, 5400.0])
        self.assertEqual(len(set(times)), len(times))

    def test_the_blind_tail_of_that_window_collapses(self) -> None:
        # The same window with the collapse on: 5000/5200/5400 are the start
        # of the fixture's coordinate loss, so all three are the identical
        # (no pose, DRIVING, keys UP) picture and only the FIRST is kept —
        # the one where the loss becomes visible.
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, events = self.load(directory)
        window = watch.window_around(5000.0, span_s=1.0)
        plan = watch.plan_window(ticks, events, window)
        self.assertEqual([cell.t_ms for cell in plan.cells],
                         [4600.0, 4800.0, 5000.0])
        self.assertIn("unchanged for 0.4s (2 cells collapsed)",
                      plan.cells[-1].caption)

    def test_sparse_frames_select_by_nearest(self) -> None:
        directory = build_sparse_recording(self.root / "sparse")
        _, ticks, events = self.load(directory)
        # Frames exist only on whole seconds; 12 ideal sample times over this
        # window must snap onto the three that exist, without duplicates.
        window = watch.window_around(5000.0, span_s=3.0)
        plan = watch.plan_window(ticks, events, window)
        self.assertEqual(
            [cell.t_ms for cell in plan.cells], [4000.0, 5000.0, 6000.0]
        )
        self.assertTrue(
            all(cell.frame and cell.frame.endswith(".jpg") for cell in plan.cells)
        )

    def test_window_with_no_frames_falls_back_to_the_nearest(self) -> None:
        directory = build_sparse_recording(self.root / "sparse")
        _, ticks, events = self.load(directory)
        window = watch.window_around(5400.0, span_s=0.4)  # 5200..5600, no frame
        plan = watch.plan_window(ticks, events, window)
        self.assertIsNotNone(plan.note)
        self.assertIn("nearest", plan.note)
        # The bracketing keyframes: nearest to the window's start and to its
        # end. Empty is the wrong answer — there IS footage either side.
        self.assertEqual([cell.t_ms for cell in plan.cells], [5000.0, 6000.0])

    def test_flight_mode_only_offers_frames_that_exist(self) -> None:
        # Telemetry names a frame on EVERY tick, but the ring kept most of
        # them in memory. Selecting from telemetry alone would fill a sheet
        # with "frame missing" while real keyframes went unused.
        directory = build_flight_recording(self.root / "flight")
        _, ticks, _ = self.load(directory)
        available = watch.frames_on_disk(directory)

        self.assertEqual(len(watch.frame_ticks(ticks)), 80)  # names issued
        usable = watch.frame_ticks(ticks, available)
        self.assertLess(len(usable), 80)
        self.assertTrue(
            all(tick["frame"] in available for tick in usable)
        )
        self.assertTrue(all(tick.get("frame_mode") == "ring" for tick in ticks))

    def test_flight_plan_uses_the_pinned_window_densely(self) -> None:
        directory = build_flight_recording(self.root / "flight")
        _, ticks, events = self.load(directory)
        available = watch.frames_on_disk(directory)
        window = watch.window_around(5500.0, span_s=1.0)
        plan = watch.plan_window(
            ticks, events, window, available_frames=available
        )
        times = [cell.t_ms for cell in plan.cells]
        self.assertTrue(times)
        # Inside the pin every 100 ms frame is real, so the cells are dense
        # and every one of them is a file on disk.
        self.assertTrue(all(PIN_WINDOW[0] <= t <= PIN_WINDOW[1] for t in times))
        for cell in plan.cells:
            self.assertTrue((directory / cell.frame).is_file(), cell.frame)

    def test_flight_plan_outside_the_pin_falls_back_to_keyframes(self) -> None:
        directory = build_flight_recording(self.root / "flight")
        _, ticks, events = self.load(directory)
        available = watch.frames_on_disk(directory)
        window = watch.window_around(3000.0, span_s=2.0)  # 2000..4000
        plan = watch.plan_window(
            ticks, events, window, available_frames=available
        )
        self.assertEqual(
            [cell.t_ms for cell in plan.cells], [2000.0, 3000.0, 4000.0]
        )

    def test_without_the_listing_telemetry_is_trusted(self) -> None:
        # frames_on_disk returning None (an unlistable directory) must
        # degrade to the old behaviour, not refuse to render.
        directory = build_flight_recording(self.root / "flight")
        _, ticks, _ = self.load(directory)
        self.assertEqual(len(watch.frame_ticks(ticks, None)), 80)

    def test_no_frames_at_all_is_handled(self) -> None:
        ticks = [_tick(1000.0 + 100 * index) for index in range(20)]
        plan = watch.plan_window(ticks, [], watch.window_around(1500.0, span_s=2.0))
        self.assertEqual(plan.cells, [])
        self.assertEqual(plan.sheets, [])
        self.assertIn("no saved frames", plan.note or "")

    def test_event_markers_land_in_the_nearest_cell(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=True)
        _, ticks, events = self.load(directory)
        incidents = watch.build_incidents(ticks, events)
        battle = next(i for i in incidents if i.kind == "battle_start")
        window = watch.window_for_incident(battle, pre_s=1.0, post_s=1.0)
        plan = watch.plan_window(ticks, events, window)

        by_time = {cell.t_ms: cell for cell in plan.cells}
        self.assertIn(EVENT_TIMES["battle_start"], by_time)
        marked = by_time[EVENT_TIMES["battle_start"]]
        self.assertEqual([event.kind for event in marked.events], ["battle_start"])
        # Markers use the SHORT label: the full kind name eats a fifth of a
        # caption line at cell width.
        self.assertTrue(
            any(line.startswith(">> battle+") for line in marked.caption),
            marked.caption,
        )
        # ...and nowhere else.
        for cell in plan.cells:
            if cell.t_ms != EVENT_TIMES["battle_start"]:
                self.assertNotIn("battle+", " ".join(cell.caption))

    def test_marker_labels_are_short_but_list_keeps_the_kind(self) -> None:
        self.assertEqual(watch.marker_label("fsm_transition"), "fsm")
        self.assertEqual(watch.marker_label("handler_outcome"), "handler")
        self.assertEqual(watch.marker_label("battle_end"), "battle-")
        # An unknown kind has no short form and keeps its own name.
        self.assertEqual(watch.marker_label("quantum_flux"), "quantum_flux")

    def test_unknown_event_kind_marks_a_cell_generically(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=True)
        _, ticks, events = self.load(directory)
        window = watch.window_around(EVENT_TIMES["quantum_flux"], span_s=1.0)
        plan = watch.plan_window(ticks, events, window)
        markers = [
            line
            for cell in plan.cells
            for line in cell.caption
            if line.startswith(">>")
        ]
        self.assertTrue(
            any("quantum_flux" in line and "weird=1" in line for line in markers),
            markers,
        )

    def test_caption_carries_the_bot_beliefs(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, events = self.load(directory)
        window = watch.window_around(2000.0, span_s=1.0)
        plan = watch.plan_window(ticks, events, window)
        caption = plan.cells[0].caption
        self.assertRegex(caption[0], r"^[+-]\d+\.\d+s")
        self.assertIn("IDLE", caption[0])
        self.assertIn("keys:UP", caption[0])
        self.assertNotIn("..", caption[0])  # not mistakable for truncation
        self.assertIn("h=272", caption[1])
        self.assertIn("leg ttc -> loopylane", caption[1])
        self.assertIn("IDLE - WAITING TO START", caption[2])

    def test_caption_says_LOST_without_a_fix(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, events = self.load(directory)
        window = watch.window_around(6000.0, span_s=1.0)  # inside the lost run
        plan = watch.plan_window(ticks, events, window)
        self.assertTrue(
            all(cell.caption[1].startswith("LOST") for cell in plan.cells),
            [cell.caption[1] for cell in plan.cells],
        )

    def test_battle_ticks_are_flagged_in_the_caption(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, events = self.load(directory)
        window = watch.window_around(6800.0, span_s=0.6)
        plan = watch.plan_window(ticks, events, window)
        self.assertTrue(any("BATTLE" in cell.caption[0] for cell in plan.cells))


# --------------------------------------------------------------------------
# Digest
# --------------------------------------------------------------------------


class DigestTests(RecordingCase):
    def test_state_timeline_merges_runs(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, _ = self.load(directory)
        runs = watch.state_timeline(ticks)
        self.assertEqual([run["state"] for run in runs], ["IDLE", "DRIVING"])
        self.assertEqual(runs[0]["ticks"], 20)

    def test_coordinate_digest_fractions(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, _ = self.load(directory)
        digest = watch.coordinate_digest(ticks)
        self.assertEqual(digest["ticks"], 80)
        self.assertAlmostEqual(digest["lost"], 30 / 80)
        self.assertAlmostEqual(digest["ready"], 50 / 80)

    def test_per_second_rows_only_on_change(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, _ = self.load(directory)
        rows = watch.per_second_rows(ticks, 1000.0)
        self.assertLess(len(rows), 10)
        self.assertEqual(rows[0]["state"], "IDLE")
        self.assertIn("DRIVING", [row["state"] for row in rows])


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


class RenderTests(RecordingCase):
    def test_render_writes_sheets_and_summary_only_under_watch(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=True)
        before = self.tree(directory)

        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = watch.main([str(directory), "--incident", "2"])
        self.assertEqual(code, 0)

        after = self.tree(directory)
        added = after - before
        self.assertTrue(added)
        self.assertTrue(
            all(path.startswith("watch") for path in added), sorted(added)
        )
        self.assertEqual(before - after, set())

        output = directory / "watch" / "incident-002"
        self.assertTrue((output / "summary.md").is_file())
        sheets = sorted(output.glob("sheet_*.jpg"))
        self.assertTrue(sheets)
        self.assertLessEqual(len(sheets), watch.DEFAULT_MAX_SHEETS)
        for sheet in sheets:
            image = cv.imread(str(sheet))
            self.assertIsNotNone(image)
            self.assertEqual(image.shape[1], watch.DEFAULT_SHEET_WIDTH)

    def test_summary_mentions_the_trigger_and_window_events(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=True)
        with redirect_stdout(io.StringIO()):
            watch.main([str(directory), "--incident", "2", "--pre", "2", "--post", "2"])
        text = (
            directory / "watch" / "incident-002" / "summary.md"
        ).read_text(encoding="utf-8")
        self.assertIn("handler_outcome", text)  # incident 2 is the trigger
        self.assertIn("door_recovery/RECOVER_DOOR->DONE", text)
        self.assertIn("fsm_transition", text)  # a neighbour in the window
        self.assertIn("Events in window", text)
        self.assertIn("Telemetry digest", text)
        self.assertIn("State timeline", text)
        self.assertIn("Coordinates:", text)
        self.assertIn("sheet_0.jpg", text)
        self.assertIn("`navigate_mission`", text)

    def test_summary_says_so_without_events(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        with redirect_stdout(io.StringIO()):
            watch.main([str(directory), "--incident", "0"])
        text = next(
            (directory / "watch").glob("incident-000/summary.md")
        ).read_text(encoding="utf-8")
        self.assertIn("No `events.jsonl`", text)
        self.assertIn("synthesized from telemetry", text)

    def test_around_ms_mode(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = watch.main(
                [str(directory), "--around-ms", "5000", "--span", "2"]
            )
        self.assertEqual(code, 0)
        output = directory / "watch" / "around-5000ms"
        self.assertTrue((output / "summary.md").is_file())
        self.assertTrue(list(output.glob("sheet_*.jpg")))

    def test_max_sheets_is_respected(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        with redirect_stdout(io.StringIO()):
            watch.main(
                [
                    str(directory),
                    "--around-ms",
                    "5000",
                    "--span",
                    "8",
                    "--max-sheets",
                    "1",
                ]
            )
        output = directory / "watch" / "around-5000ms"
        self.assertEqual(len(list(output.glob("sheet_*.jpg"))), 1)

    def test_rerender_with_fewer_sheets_clears_the_stale_ones(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        argv = [str(directory), "--around-ms", "5000", "--span", "8"]
        with redirect_stdout(io.StringIO()):
            watch.main(argv)
        output = directory / "watch" / "around-5000ms"
        self.assertEqual(len(list(output.glob("sheet_*.jpg"))), 3)
        with redirect_stdout(io.StringIO()):
            watch.main(argv + ["--max-sheets", "1"])
        self.assertEqual(len(list(output.glob("sheet_*.jpg"))), 1)

    def test_no_annotate_still_renders(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        with redirect_stdout(io.StringIO()):
            code = watch.main(
                [str(directory), "--around-ms", "5000", "--span", "2", "--no-annotate"]
            )
        self.assertEqual(code, 0)

    def test_missing_frame_file_does_not_lose_the_sheet(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        for frame in list(directory.glob("rec_5*.png"))[:3]:
            frame.unlink()
        with redirect_stdout(io.StringIO()):
            code = watch.main([str(directory), "--around-ms", "5000", "--span", "2"])
        self.assertEqual(code, 0)
        self.assertTrue(
            list((directory / "watch" / "around-5000ms").glob("sheet_*.jpg"))
        )

    def test_incident_out_of_range(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=True)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = watch.main([str(directory), "--incident", "99"])
        self.assertEqual(code, 1)
        self.assertIn("out of range", buffer.getvalue())

    def test_flight_recording_renders_real_frames_only(self) -> None:
        directory = build_flight_recording(self.root / "flight")
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = watch.main(
                [str(directory), "--around-ms", "5500", "--span", "1"]
            )
        self.assertEqual(code, 0)
        self.assertNotIn("no frames inside the window", buffer.getvalue())
        output = directory / "watch" / "around-5500ms"
        self.assertTrue(list(output.glob("sheet_*.jpg")))

    def test_flight_list_header_reports_disk_versus_issued(self) -> None:
        directory = build_flight_recording(self.root / "flight")
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            watch.main([str(directory), "--list"])
        header = buffer.getvalue().splitlines()[0]
        self.assertIn("on disk of 80 issued", header)
        self.assertIn("flight mode", header)

    def test_full_mode_header_does_not_claim_a_split(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            watch.main([str(directory), "--list"])
        header = buffer.getvalue().splitlines()[0]
        self.assertIn("40 frames", header)
        self.assertNotIn("issued", header)

    def test_sparse_recording_renders(self) -> None:
        directory = build_sparse_recording(self.root / "sparse")
        with redirect_stdout(io.StringIO()):
            code = watch.main([str(directory), "--around-ms", "5000", "--span", "6"])
        self.assertEqual(code, 0)
        output = directory / "watch" / "around-5000ms"
        sheets = list(output.glob("sheet_*.jpg"))
        self.assertEqual(len(sheets), 1)  # only 7 keyframes fit the window


class TextFittingTests(unittest.TestCase):
    def test_long_text_is_truncated_with_a_marker(self) -> None:
        fitted = watch._fit_text("x" * 400, 100, watch.CAPTION_SCALE)
        self.assertTrue(fitted.endswith(".."))
        self.assertLess(len(fitted), 400)

    def test_short_text_is_left_alone(self) -> None:
        self.assertEqual(watch._fit_text("ok", 400, watch.CAPTION_SCALE), "ok")

    def test_empty_text(self) -> None:
        self.assertEqual(watch._fit_text("", 400, watch.CAPTION_SCALE), "")


# --------------------------------------------------------------------------
# Storyboard: whole-run planning and digests
# --------------------------------------------------------------------------


class StoryboardPlanTests(RecordingCase):
    def test_window_covers_the_whole_run_from_the_start(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, _ = self.load(directory)
        window = watch.window_for_run(ticks)
        self.assertEqual(window.label, "storyboard")
        self.assertEqual(window.start_ms, 1000.0)
        self.assertEqual(window.end_ms, 8900.0)
        # Centred on the START: cell captions read as time-into-the-run.
        self.assertEqual(window.center_ms, window.start_ms)

    def test_sheet_count_scales_with_duration(self) -> None:
        sheets, note = watch.storyboard_sheets(
            120.0, cell_s=10.0, per_sheet=6, max_sheets=12
        )
        self.assertEqual(sheets, 2)  # 12 cells wanted -> 2 six-cell sheets
        self.assertIsNone(note)

    def test_the_cap_is_never_silent(self) -> None:
        sheets, note = watch.storyboard_sheets(
            3600.0, cell_s=1.0, per_sheet=6, max_sheets=4
        )
        self.assertEqual(sheets, 4)
        self.assertIsNotNone(note)
        self.assertIn("--max-sheets", note)
        self.assertIn("150.0s", note)  # 3600 s over 24 cells

    def test_event_bursts_do_not_crowd_the_storyboard(self) -> None:
        # A hundred refusals in the first seconds of a run must not claim
        # half the cells: with anchor_events=False the sweep stays even and
        # the run's END is still covered.
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, _ = self.load(directory)
        events = [
            watch.Event(t_ms=1000.0 + 50.0 * index, kind="refusal", data={})
            for index in range(100)
        ]
        window = watch.window_for_run(ticks)
        crowded = watch.plan_window(
            ticks, events, window, cols=2, rows=3, max_sheets=1,
        )
        spread = watch.plan_window(
            ticks, events, window, cols=2, rows=3, max_sheets=1,
            anchor_events=False,
        )
        span = window.span_ms
        coverage = (spread.cells[-1].t_ms - window.start_ms) / span
        self.assertGreaterEqual(coverage, 0.9)

        def in_burst(plan) -> int:
            return sum(
                1 for cell in plan.cells
                if cell.t_ms < window.start_ms + 1000.0
            )

        self.assertLess(in_burst(spread), in_burst(crowded))


class ZoneDigestTests(unittest.TestCase):
    def test_zone_timeline_collapses_runs(self) -> None:
        ticks = [
            {"t_ms": 0.0, "graph_name": "ttc"},
            {"t_ms": 1000.0, "graph_name": "ttc"},
            {"t_ms": 2000.0, "graph_name": "loopylane"},
            {"t_ms": 3000.0, "graph_name": None},
        ]
        runs = watch.zone_timeline(ticks)
        self.assertEqual(
            [(run["zone"], run["ticks"]) for run in runs],
            [("ttc", 2), ("loopylane", 1), ("-", 1)],
        )

    def test_distance_is_per_visit_and_skips_teleports(self) -> None:
        def tick(t, zone, x, y):
            return {"t_ms": t, "graph_name": zone, "position": [x, y]}

        ticks = [
            tick(0.0, "ttc", 0.0, 0.0),
            tick(500.0, "ttc", 3.0, 4.0),     # 5 units, counted
            tick(1000.0, "ttc", 103.0, 4.0),  # 100-unit jump: a teleport
            tick(1500.0, "ttc", 104.0, 4.0),  # 1 unit, counted
            tick(2000.0, "loopylane", 0.0, 0.0),   # cross-zone: skipped
            tick(2500.0, "loopylane", 2.0, 0.0),   # 2 units, counted
            tick(9000.0, "loopylane", 4.0, 0.0),   # 6.5 s gap: skipped
            tick(9500.0, "ttc", 0.0, 0.0),    # back in ttc: a NEW visit
            tick(10000.0, "ttc", 0.0, 3.0),   # 3 units, this visit's own
        ]
        runs = watch.zone_timeline(ticks)
        self.assertEqual([run["zone"] for run in runs],
                         ["ttc", "loopylane", "ttc"])
        self.assertAlmostEqual(runs[0]["walked"], 6.0)
        self.assertAlmostEqual(runs[1]["walked"], 2.0)
        # Per VISIT: the second ttc stretch reports its own 3 units, not
        # the zone's whole-run 9.
        self.assertAlmostEqual(runs[2]["walked"], 3.0)

    def test_lost_ticks_contribute_nothing(self) -> None:
        ticks = [
            {"t_ms": 0.0, "graph_name": "ttc", "position": None},
            {"t_ms": 500.0, "graph_name": "ttc", "position": [1.0, 0.0]},
        ]
        self.assertEqual(watch.zone_timeline(ticks)[0]["walked"], 0.0)


# --------------------------------------------------------------------------
# The map panel
# --------------------------------------------------------------------------


def _write_world_zone(world_dir: Path, key: str = "loopylane") -> None:
    """A minimal data/world zone: a 40x40 walkable square with one hole."""
    world_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "key": key,
        "zone": 2100,
        "kind": "street",
        "bounds": [0.0, -40.0, 40.0, 0.0],
        "walkable": [
            {
                "exterior": [[0, -40], [40, -40], [40, 0], [0, 0]],
                "holes": [[[24, -24], [30, -24], [30, -18], [24, -18]]],
            }
        ],
        "doors": [
            {
                "x": 5.0,
                "y": -5.0,
                "nx": 0.0,
                "ny": -1.0,
                "approach": [5.0, -8.0],
                "building": "Shop",
            }
        ],
        "tunnels": [
            {
                "x": 38.0,
                "y": -20.0,
                "label": "to-ttc",
                "dest_hood": "tt",
                "dest_zone": 2000,
                "approach": [35.0, -20.0],
                "dest_key": "ttc",
            }
        ],
        "labels": {},
    }
    (world_dir / f"{key}.json").write_text(
        json.dumps(data), encoding="utf-8"
    )


def _colour_count(panel, colour, tolerance: int = 40) -> int:
    distance = np.abs(panel.astype(int) - np.array(colour)).sum(axis=2)
    return int((distance < tolerance).sum())


def _has_colour(panel, colour, tolerance: int = 40) -> bool:
    return _colour_count(panel, colour, tolerance) > 0


def _has_exact_fill(panel) -> bool:
    """Solid walkable-fill pixels, exactly.

    The fill is the one map colour painted flat (fillPoly, no LINE_AA), so
    an exact test separates it from anti-aliased edge blends that a
    tolerance test cannot.
    """
    return bool(
        (panel == np.array(watch.MAP_WALKABLE_FILL)).all(axis=2).any()
    )


class MapRendererTests(RecordingCase):
    def setUp(self) -> None:
        super().setUp()
        self.world = self.root / "world"
        _write_world_zone(self.world)

    def renderer(self, ticks, manifest=None) -> watch.MapRenderer:
        return watch.MapRenderer(
            manifest or {}, ticks, world_dir=self.world
        )

    def test_region_pose_and_heading_are_drawn(self) -> None:
        tick = _tick(1000.0)  # position (11, -20), heading 271.5, loopylane
        panel = self.renderer([tick]).render(tick, 220, 200)
        self.assertEqual(panel.shape, (200, 220, 3))
        self.assertTrue(_has_exact_fill(panel))
        self.assertTrue(_has_colour(panel, watch.MAP_TOON))
        self.assertTrue(_has_colour(panel, watch.MAP_DOOR))

    def test_trail_is_drawn_from_earlier_same_zone_poses(self) -> None:
        # Real walking speed (~10 units/s), or the whole trail hides under
        # the pose dot: the fixture's own 1 unit/s covers 8 px of a 5 px dot.
        ticks = []
        for index in range(20):
            tick = _tick(1000.0 + 200.0 * index)
            tick["position"] = [4.0 + 2.0 * index, -20.0]
            ticks.append(tick)
        bare = self.renderer([ticks[-1]]).render(ticks[-1], 220, 200)
        trailed = self.renderer(ticks).render(ticks[-1], 220, 200)
        self.assertGreater(
            _colour_count(trailed, watch.MAP_TRAIL),
            _colour_count(bare, watch.MAP_TRAIL),
        )

    def test_trail_ignores_other_zones(self) -> None:
        elsewhere = _tick(1000.0)
        elsewhere["graph_name"] = "ttc"
        elsewhere["current_area"] = {"graph": "ttc", "name": "TTC"}
        here = _tick(1200.0)
        panel_with = self.renderer([elsewhere, here]).render(here, 220, 200)
        panel_without = self.renderer([here]).render(here, 220, 200)
        self.assertTrue((panel_with == panel_without).all())

    def test_lost_tick_gets_a_hollow_dot_at_the_last_known_pose(self) -> None:
        seen = _tick(1000.0)
        lost = _tick(3000.0, ready=False)  # position None
        panel = self.renderer([seen, lost]).render(lost, 220, 200)
        self.assertTrue(_has_colour(panel, watch.MAP_TOON))
        # Hollow: the exact centre is NOT toon-coloured. The stale pose
        # (11, -20) lands dead centre of the pose-centred viewport.
        centre = panel[100, 110]
        self.assertFalse(
            (np.abs(centre.astype(int) - np.array(watch.MAP_TOON)).sum())
            < 40
        )

    def test_lost_tick_with_a_carried_position_is_hollow_too(self) -> None:
        # The recorder writes the last-known position ALONG WITH a lost fix;
        # a filled dot there would claim a report the screen never made.
        lost = _tick(1000.0, ready=False)
        lost["position"] = [11.0, -20.0]
        panel = self.renderer([lost]).render(lost, 220, 200)
        self.assertTrue(_has_colour(panel, watch.MAP_TOON))
        centre = panel[100, 110]
        self.assertFalse(
            (np.abs(centre.astype(int) - np.array(watch.MAP_TOON)).sum())
            < 40
        )

    def test_pose_frame_is_the_toons_zone_not_the_legs(self) -> None:
        # A toon parked in one zone with a cross-zone leg loaded: the pose
        # is in current_area's frame, and keying the map on the LEG's graph
        # drew a dot floating on an empty panel (seen live: a Donald's Dock
        # park with a barnacleboulevard leg).
        tick = _tick(1000.0)
        tick["graph_name"] = "barnacleboulevard"  # the leg; no world file
        # current_area stays loopylane, whose region the fixture provides.
        panel = self.renderer([tick]).render(tick, 220, 200)
        self.assertTrue(_has_exact_fill(panel))
        self.assertTrue(_has_colour(panel, watch.MAP_TOON))

    def test_a_pose_far_off_the_walkable_area_is_labelled(self) -> None:
        # A frame mismatch (the run believes a zone the pose was never read
        # in) renders as a floating dot on empty ground; the extra caption
        # line is what separates it from a viewport over bare ground.
        stranded = _tick(1000.0)
        stranded["position"] = [500.0, 500.0]  # nowhere near the region
        far = self.renderer([stranded]).render(stranded, 220, 200)
        near = self.renderer([_tick(1000.0)]).render(_tick(1000.0), 220, 200)
        self.assertGreater(
            _colour_count(far, watch.MAP_TEXT, 30),
            _colour_count(near, watch.MAP_TEXT, 30),
        )

    def test_hand_graph_fallback_when_no_extracted_world(self) -> None:
        tick = _tick(1000.0)
        tick["graph_name"] = "nowhere"
        tick["current_area"] = {"graph": "nowhere", "name": "Nowhere"}
        manifest = {
            "graph_snapshots": {
                "nowhere": {
                    "nodes": [
                        {"id": "a", "x": 0.0, "y": -30.0},
                        {"id": "b", "x": 30.0, "y": -10.0},
                    ],
                    "edges": [{"start": "a", "end": "b", "width": 20.0}],
                }
            }
        }
        panel = self.renderer([tick], manifest).render(tick, 220, 200)
        background = np.full_like(panel, 0)
        background[:, :] = watch.MAP_BACKGROUND
        self.assertFalse((panel == background).all())
        self.assertFalse(_has_exact_fill(panel))

    def test_route_and_goal_are_drawn_from_recorded_node_ids(self) -> None:
        tick = _tick(1000.0)
        manifest = {
            "graph_snapshots": {
                "loopylane": {
                    "nodes": [
                        {"id": "a", "x": 8.0, "y": -30.0},
                        {"id": "b", "x": 20.0, "y": -12.0},
                    ],
                    "edges": [],
                }
            }
        }
        tick["route_node_ids"] = ["a", "b"]
        with_route = self.renderer([tick], manifest).render(tick, 220, 200)
        tick_bare = dict(tick, route_node_ids=None)
        without = self.renderer([tick_bare], manifest).render(
            tick_bare, 220, 200
        )
        self.assertTrue(_has_colour(with_route, watch.MAP_GOAL))
        self.assertFalse((with_route == without).all())

    def test_unknown_zone_degrades_to_a_captioned_panel(self) -> None:
        tick = _tick(1000.0)
        tick["graph_name"] = "atlantis"
        tick["current_area"] = {"graph": "atlantis", "name": "Atlantis"}
        tick["position"] = None
        renderer = self.renderer([tick])
        panel = renderer.render(tick, 220, 200)
        self.assertEqual(panel.shape, (200, 220, 3))  # text only, no raise

    def test_no_zone_recorded_degrades_too(self) -> None:
        tick = _tick(1000.0)
        tick["graph_name"] = None
        tick["current_area"] = None
        panel = self.renderer([tick]).render(tick, 220, 200)
        self.assertEqual(panel.shape, (200, 220, 3))


# --------------------------------------------------------------------------
# Storyboard rendering end to end
# --------------------------------------------------------------------------


class StoryboardRenderTests(RecordingCase):
    def setUp(self) -> None:
        super().setUp()
        self.world = self.root / "world"
        _write_world_zone(self.world)

    def test_storyboard_writes_run_md_and_sheets_under_watch(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=True)
        before = self.tree(directory)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = watch.main(
                [
                    str(directory),
                    "--storyboard",
                    "--cell-s", "1",
                    "--world-dir", str(self.world),
                ]
            )
        self.assertEqual(code, 0)
        added = self.tree(directory) - before
        self.assertTrue(
            all(path.startswith("watch") for path in added), sorted(added)
        )
        output = directory / "watch" / "storyboard"
        self.assertTrue((output / "run.md").is_file())
        sheets = sorted(output.glob("sheet_*.jpg"))
        self.assertTrue(sheets)
        for sheet in sheets:
            image = cv.imread(str(sheet))
            self.assertIsNotNone(image)
            self.assertEqual(image.shape[1], watch.DEFAULT_SHEET_WIDTH)
        self.assertIn("run.md", buffer.getvalue())

    def test_run_md_narrates_zones_states_and_sheets(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        with redirect_stdout(io.StringIO()):
            watch.main(
                [
                    str(directory),
                    "--storyboard",
                    "--cell-s", "1",
                    "--world-dir", str(self.world),
                ]
            )
        text = (directory / "watch" / "storyboard" / "run.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("Where the run believed it went", text)
        self.assertIn("loopylane", text)
        self.assertIn("State timeline", text)
        self.assertIn("Coordinates:", text)
        self.assertIn("sheet_0.jpg", text)
        self.assertIn("zones:", text)
        self.assertIn("states:", text)

    def test_the_sheet_cap_note_reaches_stdout_and_run_md(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            watch.main(
                [
                    str(directory),
                    "--storyboard",
                    "--cell-s", "0.5",
                    "--max-sheets", "1",
                    "--world-dir", str(self.world),
                ]
            )
        self.assertIn("sampling every", buffer.getvalue())
        text = (directory / "watch" / "storyboard" / "run.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("sampling every", text)

    def test_incident_mode_is_unchanged_by_default_and_gains_map_on_ask(
        self,
    ) -> None:
        directory = build_dense_recording(self.root / "r", with_events=True)
        with redirect_stdout(io.StringIO()):
            watch.main([str(directory), "--incident", "2"])
            plain = cv.imread(
                str(directory / "watch" / "incident-002" / "sheet_0.jpg")
            )
            watch.main(
                [
                    str(directory),
                    "--incident", "2",
                    "--map",
                    "--world-dir", str(self.world),
                ]
            )
            mapped = cv.imread(
                str(directory / "watch" / "incident-002" / "sheet_0.jpg")
            )
        self.assertIsNotNone(plain)
        self.assertIsNotNone(mapped)
        # Same sheet width either way. The colour test is a COUNT with a
        # tight tolerance because sheets round-trip through JPEG: the mapped
        # sheet's fill covers thousands of pixels, and the plain sheet can
        # only reach the neighbourhood through compression noise.
        self.assertEqual(plain.shape[1], mapped.shape[1])
        mapped_fill = _colour_count(mapped, watch.MAP_WALKABLE_FILL, 15)
        plain_fill = _colour_count(plain, watch.MAP_WALKABLE_FILL, 15)
        self.assertGreater(mapped_fill, 1000)
        self.assertGreater(mapped_fill, 5 * plain_fill)


# --------------------------------------------------------------------------
# The gap scan
# --------------------------------------------------------------------------

# The gappy fixture's frames are written at the classifier's own working size
# so no resize can wash the noise out of a "world" frame.
SCENE_FRAME_SIZE = (160, 120)  # width, height
#: Wall-clock stretch of the gappy fixture whose frames are featureless.
VOID_WINDOW = (15000.0, 28000.0)


def _noise_frame(path: Path) -> None:
    """A frame full of edges: what a drawn world looks like to the scanner."""
    image = np.random.RandomState(abs(hash(path.name)) % 2**31).randint(
        0, 256, (SCENE_FRAME_SIZE[1], SCENE_FRAME_SIZE[0], 3), dtype=np.uint8
    )
    cv.imwrite(str(path), image)


def _flat_frame(path: Path) -> None:
    """A frame with no edges at all: the camera inside geometry."""
    image = np.zeros(
        (SCENE_FRAME_SIZE[1], SCENE_FRAME_SIZE[0], 3), dtype=np.uint8
    )
    image[:, :] = (140, 90, 40)  # blue, and nowhere near the black floor
    cv.imwrite(str(path), image)


def build_gappy_recording(directory: Path) -> Path:
    """60 s at 5 Hz with a 1 fps keyframe and a long featureless stretch.

    Long enough that a storyboard's cells land GAP_MIN_SECONDS apart, which
    is the whole point: the void stretch falls between two cells and is
    therefore invisible to every sheet.
    """
    directory.mkdir(parents=True, exist_ok=True)
    _write_manifest(directory, frame_size=list(SCENE_FRAME_SIZE))
    ticks: list[dict] = []
    for index in range(300):
        t_ms = 200.0 * index
        frame = None
        if index % 5 == 0:
            frame = f"rec_{round(t_ms)}.png"
            if VOID_WINDOW[0] <= t_ms <= VOID_WINDOW[1]:
                _flat_frame(directory / frame)
            else:
                _noise_frame(directory / frame)
        ticks.append(_tick(t_ms, frame=frame))
    (directory / "telemetry.jsonl").write_text(
        "".join(json.dumps(tick) + "\n" for tick in ticks), encoding="utf-8"
    )
    return directory


class SceneClassifierTests(unittest.TestCase):
    def test_noise_is_a_drawn_world(self) -> None:
        image = np.random.RandomState(0).randint(
            0, 256, (120, 160, 3), dtype=np.uint8
        )
        self.assertEqual(watch.classify_scene(image), "world")

    def test_flat_colour_is_a_void(self) -> None:
        # Bright enough not to be a transition, and with no edge anywhere:
        # exactly what a camera stuck inside geometry renders.
        image = np.zeros((120, 160, 3), dtype=np.uint8)
        image[:, :] = (140, 90, 40)
        self.assertEqual(watch.classify_scene(image), "void")

    def test_near_black_is_a_transition(self) -> None:
        image = np.full((120, 160, 3), 5, dtype=np.uint8)
        self.assertEqual(watch.classify_scene(image), "black")


class ScanGapTests(unittest.TestCase):
    def gap(self, ticks, samples=(), changes=()):
        return watch.scan_gap(
            float(ticks[0]["t_ms"]) - 1.0,
            float(ticks[-1]["t_ms"]),
            ticks,
            list(samples),
            list(changes),
        )

    def tunnel(self, t_ms: float) -> tuple[float, str, str]:
        """A change the game repaints the screen FOR."""
        return (t_ms, "DRIVING", "ENTERING TUNNEL")

    def _walk(self, points, *, start_ms=0.0, step_ms=200.0, **kwargs):
        ticks = []
        for index, (x, y) in enumerate(points):
            tick = _tick(start_ms + step_ms * index, **kwargs)
            tick["position"] = [x, y]
            ticks.append(tick)
        return ticks

    def test_churn_fires_on_movement_that_goes_nowhere(self) -> None:
        # Ten laps of a 5-unit square: 200 units walked, back where it began.
        loop = [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)] * 10
        report = self.gap(self._walk(loop + [(0.0, 0.0)]))
        self.assertGreaterEqual(report.gross_units, watch.GAP_CHURN_GROSS_UNITS)
        self.assertLessEqual(report.net_units, watch.GAP_CHURN_NET_UNITS)
        self.assertIn("churn in place", report.flags)

    def test_a_straight_walk_is_not_churn(self) -> None:
        report = self.gap(
            self._walk([(5.0 * index, 0.0) for index in range(20)])
        )
        self.assertGreaterEqual(report.gross_units, watch.GAP_CHURN_GROSS_UNITS)
        self.assertGreater(report.net_units, watch.GAP_CHURN_NET_UNITS)
        self.assertEqual(report.flags, [])

    def test_net_needs_two_poses_in_the_ending_zone(self) -> None:
        report = self.gap([_tick(0.0), _tick(200.0, ready=False)])
        self.assertIsNone(report.net_units)
        self.assertEqual(report.flags, [])  # churn cannot fire without net

    def test_state_flips_and_zone_changes_are_counted(self) -> None:
        ticks = [_tick(200.0 * index) for index in range(6)]
        for tick in ticks[2:4]:
            tick["mission_state"] = "RECOVER STUCK"
        ticks[5]["current_area"] = {"graph": "ttc", "name": "Toontown Central"}
        report = self.gap(ticks)
        self.assertEqual(report.state_flips, 2)  # in and back out
        self.assertEqual(report.zone_changes, 1)

    def test_lost_seconds_accumulate_over_consecutive_ticks(self) -> None:
        # Ticks 2..5 are blind at a 200 ms cadence: 4 ticks x 0.2 s.
        ticks = [
            _tick(200.0 * index, ready=not (2 <= index <= 5))
            for index in range(10)
        ]
        self.assertAlmostEqual(self.gap(ticks).lost_seconds, 0.8, places=3)

    def test_a_sustained_void_flags_the_gap(self) -> None:
        samples = [(1000.0 * index, "void") for index in range(7)]  # 6 s
        report = self.gap([_tick(0.0), _tick(7000.0)], samples)
        self.assertEqual(report.worst_scene[0], "void")
        self.assertAlmostEqual(report.worst_scene[1], 6.0)
        self.assertIn("scene void 6s", report.flags)
        self.assertEqual(report.frames_scanned, 7)

    def test_a_void_explained_by_a_transition_is_not_flagged(self) -> None:
        # A tunnel or a door legitimately blanks the screen; the same run
        # covered by the grace windows around the TUNNEL changes either side
        # of it has no UNEXPLAINED seconds left in it.
        samples = [(1000.0 * index, "void") for index in range(7)]
        report = self.gap(
            [_tick(0.0), _tick(7000.0)],
            samples,
            [self.tunnel(1000.0), (5000.0, "ENTERING TUNNEL", "DRIVING")],
        )
        self.assertEqual(report.worst_scene, ("void", 0.0))
        self.assertEqual(report.flags, [])

    def test_a_recovery_cannot_excuse_the_void_that_caused_it(self) -> None:
        """The self-alibi regression: recordings/20260809-011919 at +70.9s.

        That run's 24 s tunnel-void (+57.6..+82.9) went UNFLAGGED because
        the reset the void provoked — `DRIVING -> RESET` at +70.9 — opened a
        grace window over the middle of it, leaving 2.31 s unexplained
        against the 3.0 s floor. A change into a recovery state is a
        CONSEQUENCE of the pixels under examination and may never excuse
        them.
        """
        samples = [(1000.0 * index, "void") for index in range(7)]
        ticks = [_tick(0.0), _tick(7000.0)]
        reset = self.gap(ticks, samples, [(3000.0, "DRIVING", "RESET")])
        self.assertEqual(reset.worst_scene, ("void", 6.0))
        self.assertIn("scene void 6s", reset.flags)
        # ...and the same shape through the other recovery states.
        for recovery in ("RECOVER STUCK", "RECOVER DOOR", "ACQUIRING"):
            report = self.gap(ticks, samples, [(3000.0, "DRIVING", recovery)])
            self.assertTrue(report.flags, recovery)

    def test_a_battle_repaints_the_screen_and_does_excuse_it(self) -> None:
        # The battle DETECTOR flag is stamped on DRIVING ticks before the FSM
        # reaches BATTLE (live: 362 such ticks in 20260808-183921-flight), so
        # the flag and the state have to be one vocabulary.
        samples = [(1000.0 * index, "void") for index in range(7)]
        ticks = [_tick(0.0), _tick(7000.0)]
        report = self.gap(ticks, samples, [(3000.0, "DRIVING", "BATTLE")])
        self.assertEqual(report.flags, [])
        self.assertEqual(
            watch._scene_state_label("DRIVING", True), "BATTLE"
        )

    def test_state_change_times_are_unchanged_by_the_endpoint_rule(self) -> None:
        # `plan_window` anchors on these, so the edge helper had to report
        # the same TIMES it always did; only the endpoints are new.
        ticks = [_tick(200.0 * index) for index in range(8)]
        ticks[3]["mission_state"] = "ENTERING TUNNEL"
        ticks[4]["mission_state"] = "ENTERING TUNNEL"
        ticks[6]["battle"] = True  # DRIVING either side, so both edges show
        edges = watch._state_change_edges(ticks)
        self.assertEqual(
            watch._state_change_times(ticks), [t for t, _, _ in edges]
        )
        self.assertEqual(
            [(a, b) for _, a, b in edges],
            [
                ("DRIVING", "ENTERING TUNNEL"),
                ("ENTERING TUNNEL", "DRIVING"),
                ("DRIVING", "BATTLE"),
                ("BATTLE", "DRIVING"),
            ],
        )

    def test_scene_runs_are_consecutive_same_class_stretches(self) -> None:
        samples = [
            (0.0, "world"), (1000.0, "black"), (2000.0, "void"),
            (3000.0, "void"), (4000.0, "world"),
        ]
        report = self.gap([_tick(0.0), _tick(4000.0)], samples)
        self.assertEqual(
            [run[0] for run in report.scene_runs],
            ["world", "black", "void", "world"],
        )
        self.assertEqual(report.scene_runs[2], ("void", 2000.0, 3000.0))

    def test_an_uncommanded_relocation_is_named_and_flagged(self) -> None:
        # FM-33's shape: the pose stays inside its own zone and the panel
        # reads fine, so nothing else here can see it — `gross_units`
        # REFUSES the step by design and would report the jump as no
        # movement at all.
        ticks = self._walk([(0.0, 0.0), (2.0, 0.0), (402.0, 0.0)])
        report = self.gap(ticks)
        self.assertAlmostEqual(report.jump_units, 400.0)
        self.assertAlmostEqual(report.gross_units, 2.0)  # the jump is refused
        self.assertIn("teleport w/o reset", report.flags)
        self.assertIn("teleported 400u", watch.gap_caption(report))

    def test_a_reset_in_the_gap_explains_the_relocation(self) -> None:
        # Back to Playground is the relocation everyone thinks of.
        ticks = self._walk([(0.0, 0.0), (2.0, 0.0), (402.0, 0.0)])
        ticks[1]["mission_state"] = "RESET"
        report = self.gap(ticks)
        self.assertAlmostEqual(report.jump_units, 400.0)
        self.assertEqual(report.flags, [])
        # Still REPORTED, just not flagged: the magnitude is worth reading.
        self.assertIn("teleported 400u", watch.gap_caption(report))

    def test_a_tunnel_or_a_battle_explains_it_too(self) -> None:
        """Measured on recordings/20260808-183921-flight, 2026-08-09.

        Excluding only RESET flagged two commanded relocations: a tunnel
        crossing at +245.4s (106.0 u, `ENTERING TUNNEL -> TRANSITION`), which
        changes the coordinate FRAME so the step across it is arithmetic, and
        a battle at +283.0s (54.0 u), which PLACES the toon into formation.
        """
        for explanation in ("ENTERING TUNNEL", "TRANSITION", "BATTLE"):
            ticks = self._walk([(0.0, 0.0), (2.0, 0.0), (402.0, 0.0)])
            ticks[1]["mission_state"] = explanation
            self.assertEqual(self.gap(ticks).flags, [], explanation)
        # The battle DETECTOR flag says the same thing as the state.
        ticks = self._walk([(0.0, 0.0), (2.0, 0.0), (402.0, 0.0)])
        ticks[1]["battle"] = True
        self.assertEqual(self.gap(ticks).flags, [])

    def test_a_recovery_never_explains_a_relocation(self) -> None:
        # The other half of the alibi rule, and the case that must SURVIVE:
        # 183921's FM-86 tunnel retreat relocates 405.7 u and 427.2 u on
        # RECOVER DOOR ticks, because the toon crossed into Barnacle
        # Boulevard while `current_area` still said punchlineplace.
        for recovery in ("RECOVER DOOR", "RECOVER STUCK", "ACQUIRING"):
            ticks = self._walk([(0.0, 0.0), (2.0, 0.0), (402.0, 0.0)])
            for tick in ticks:
                tick["mission_state"] = recovery
            self.assertIn(
                "teleport w/o reset", self.gap(ticks).flags, recovery
            )

    def test_a_cross_zone_pair_is_not_a_teleport(self) -> None:
        # Different zones are different coordinate frames, so the step
        # across a crossing is arithmetic, not a relocation.
        ticks = self._walk([(0.0, 0.0), (2.0, 0.0), (402.0, 0.0)])
        ticks[2]["current_area"] = {"graph": "ttc", "name": "Toontown Central"}
        report = self.gap(ticks)
        self.assertEqual(report.jump_units, 0.0)
        self.assertEqual(report.flags, [])
        self.assertNotIn("teleported", watch.gap_caption(report))

    def test_a_stale_pose_pair_is_neither_walk_nor_teleport(self) -> None:
        # Past TRAIL_BREAK_MS the pair says nothing about the path between
        # the two poses, so it may not become either number.
        ticks = self._walk([(0.0, 0.0), (400.0, 0.0)], step_ms=8000.0)
        report = self.gap(ticks)
        self.assertEqual(report.jump_units, 0.0)
        self.assertEqual(report.gross_units, 0.0)

    def test_a_quiet_gap_says_so(self) -> None:
        ticks = [_tick(200.0 * index) for index in range(4)]
        for tick in ticks:
            tick["position"] = [0.0, 0.0]
        caption = watch.gap_caption(self.gap(ticks))
        self.assertTrue(caption.startswith(">> gap "))
        self.assertTrue(caption.endswith("quiet"), caption)

    def test_a_flagged_caption_leads_with_the_bang_and_the_reason(self) -> None:
        loop = [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)] * 10
        caption = watch.gap_caption(self.gap(self._walk(loop + [(0.0, 0.0)])))
        self.assertTrue(caption.startswith("!! gap "), caption)
        self.assertIn("churn in place", caption)
        self.assertIn("u gross", caption)


class AnnotateGapsTests(RecordingCase):
    def setUp(self) -> None:
        super().setUp()
        self.world = self.root / "world"
        _write_world_zone(self.world)

    def plan_storyboard(self, directory: Path, *, cell_s: float = 12.0):
        _, ticks, events = self.load(directory)
        window = watch.window_for_run(ticks)
        available = watch.frames_on_disk(directory)
        plan = watch.plan_window(
            ticks, events, window,
            cols=2, rows=3, max_sheets=1,
            available_frames=available,
            anchor_events=False,
        )
        watch.annotate_gaps(directory, plan, ticks, available)
        return plan

    def test_the_void_stretch_flags_the_cell_after_it(self) -> None:
        directory = build_gappy_recording(self.root / "gappy")
        plan = self.plan_storyboard(directory)
        gap_lines = [
            (cell, line)
            for cell in plan.cells
            for line in cell.caption
            if " gap " in line
        ]
        self.assertTrue(gap_lines, [cell.caption for cell in plan.cells])
        flagged = [cell for cell in plan.cells if cell.flagged]
        self.assertTrue(flagged, [cell.caption for cell in plan.cells])
        for cell in flagged:
            bangs = [line for line in cell.caption if line.startswith("!!")]
            self.assertTrue(bangs, cell.caption)
            self.assertIn("scene void", bangs[0])
        # The flag lands on the cell AFTER the void, never during it: the
        # void stretch is exactly what no cell shows.
        self.assertTrue(all(cell.t_ms > VOID_WINDOW[0] for cell in flagged))

    def test_reports_carry_the_scan_and_the_window(self) -> None:
        directory = build_gappy_recording(self.root / "gappy")
        plan = self.plan_storyboard(directory)
        self.assertTrue(plan.gap_reports)
        for report in plan.gap_reports:
            self.assertGreaterEqual(report.seconds, watch.GAP_MIN_SECONDS)
            self.assertGreater(report.frames_scanned, 0)
            self.assertLessEqual(
                report.frames_scanned, watch.GAP_SCAN_MAX_FRAMES
            )
            self.assertLess(report.start_ms, report.center_ms)
            self.assertLess(report.center_ms, report.end_ms)

    def test_short_gaps_get_no_line_at_all(self) -> None:
        # A dense incident window is cells a fraction of a second apart, and
        # a gap line on every one of them would be noise, not diagnosis.
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, events = self.load(directory)
        window = watch.window_around(5000.0, span_s=4.0)
        plan = watch.plan_window(ticks, events, window)
        watch.annotate_gaps(directory, plan, ticks, watch.frames_on_disk(directory))
        self.assertEqual(plan.gap_reports, [])
        self.assertEqual(
            [line for cell in plan.cells for line in cell.caption
             if " gap " in line],
            [],
        )

    def test_an_unreadable_frame_never_loses_the_scan(self) -> None:
        directory = build_gappy_recording(self.root / "gappy")
        for frame in sorted(directory.glob("rec_*.png"))[:20]:
            frame.write_bytes(b"not a png")
        plan = self.plan_storyboard(directory)
        self.assertTrue(plan.gap_reports)

    def test_storyboard_run_md_carries_the_zoom_command(self) -> None:
        directory = build_gappy_recording(self.root / "gappy")
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = watch.main(
                [
                    str(directory),
                    "--storyboard",
                    "--cell-s", "12",
                    "--max-sheets", "1",
                    "--world-dir", str(self.world),
                ]
            )
        self.assertEqual(code, 0)
        text = (directory / "watch" / "storyboard" / "run.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("Zoom these", text)
        self.assertIn("--around-ms", text)
        self.assertIn("scene void", text)
        self.assertIn("--span", text)

    def test_a_clean_run_says_nothing_is_flagged(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        with redirect_stdout(io.StringIO()):
            watch.main(
                [
                    str(directory),
                    "--storyboard",
                    "--cell-s", "1",
                    "--world-dir", str(self.world),
                ]
            )
        text = (directory / "watch" / "storyboard" / "run.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("_Nothing flagged._", text)


# --------------------------------------------------------------------------
# Identical-cell collapse
# --------------------------------------------------------------------------


def build_parked_tail_recording(directory: Path) -> Path:
    """20 s of real driving, then 100 s parked bit-identical in IDLE.

    The shape the reader hit on 20260809-011919: an even sweep spends half
    its cells on a tail that is one picture, and three on the stretch that
    decided the run.
    """
    directory.mkdir(parents=True, exist_ok=True)
    _write_manifest(directory)
    ticks: list[dict] = []
    for index in range(600):  # 120 s at 5 Hz
        t_ms = 200.0 * index
        frame = None
        if index % 5 == 0:
            frame = f"rec_{round(t_ms)}.png"
            _write_frame(directory / frame)
        if t_ms < 20000.0:
            tick = _tick(t_ms, frame=frame)
            tick["position"] = [t_ms / 100.0, -20.0]
            tick["heading"] = 90.0 + t_ms / 1000.0
        else:
            tick = _tick(t_ms, frame=frame, state="IDLE", up=False)
            tick["position"] = [200.0, -20.0]
            tick["heading"] = 271.0
        ticks.append(tick)
    (directory / "telemetry.jsonl").write_text(
        "".join(json.dumps(tick) + "\n" for tick in ticks), encoding="utf-8"
    )
    return directory


class CollapseTests(RecordingCase):
    def plan(self, directory: Path, **kwargs):
        _, ticks, events = self.load(directory)
        window = watch.window_for_run(ticks)
        return watch.plan_window(
            ticks, events, window,
            cols=2, rows=3, max_sheets=6,
            available_frames=watch.frames_on_disk(directory),
            anchor_events=False,
            **kwargs,
        )

    def test_the_parked_tail_becomes_one_cell_and_says_how_long(self) -> None:
        directory = build_parked_tail_recording(self.root / "parked")
        plan = self.plan(directory)
        parked = [cell for cell in plan.cells if cell.t_ms >= 20000.0]
        self.assertEqual(len(parked), 1, [cell.t_ms for cell in parked])
        notes = [
            line for line in parked[0].caption if line.startswith("unchanged")
        ]
        self.assertEqual(len(notes), 1, parked[0].caption)
        self.assertRegex(notes[0], r"^unchanged for \d+\.\d+s \(\d+ cells collapsed\)$")

    def test_the_freed_capacity_goes_to_the_busy_stretch(self) -> None:
        directory = build_parked_tail_recording(self.root / "parked")
        busy = lambda plan: sum(
            1 for cell in plan.cells if cell.t_ms < 20000.0
        )
        self.assertGreater(
            busy(self.plan(directory)),
            busy(self.plan(directory, collapse=False)),
        )

    def test_a_run_with_no_repeats_is_untouched(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, events = self.load(directory)
        # Ticks 0..39 all differ (the pose advances every tick), so this
        # window has nothing to collapse and must be byte-identical either
        # way — the collapse may never cost a run that is doing something.
        window = watch.window_around(2900.0, span_s=3.8)
        with_it = watch.plan_window(ticks, events, window)
        without = watch.plan_window(ticks, events, window, collapse=False)
        self.assertEqual(
            [cell.t_ms for cell in with_it.cells],
            [cell.t_ms for cell in without.cells],
        )
        self.assertEqual(
            [cell.caption for cell in with_it.cells],
            [cell.caption for cell in without.cells],
        )

    def test_an_event_cell_is_never_collapsed_away(self) -> None:
        # An event is the definition of something happening; dropping its
        # cell would slide the marker onto a neighbour seconds away.
        directory = build_dense_recording(self.root / "r", with_events=True)
        _, ticks, events = self.load(directory)
        battle = next(i for i in watch.build_incidents(ticks, events)
                      if i.kind == "battle_start")
        window = watch.window_for_incident(battle, pre_s=1.0, post_s=1.0)
        plan = watch.plan_window(ticks, events, window)
        # Every cell in this window is a poseless DRIVING tick, i.e. all one
        # signature — only the event protection keeps 6400 on the sheet.
        self.assertIn(EVENT_TIMES["battle_start"],
                      [cell.t_ms for cell in plan.cells])

    def test_signature_ignores_sub_tenth_pose_jitter(self) -> None:
        parked = _tick(1000.0)
        jittered = _tick(1200.0)
        jittered["position"] = [parked["position"][0] + 0.001, -20.0]
        jittered["heading"] = parked["heading"] + 0.2
        self.assertEqual(
            watch._cell_signature(parked), watch._cell_signature(jittered)
        )
        # Two blind cells are the same picture too.
        self.assertEqual(
            watch._cell_signature(_tick(1.0, ready=False)),
            watch._cell_signature(_tick(2.0, ready=False)),
        )


# --------------------------------------------------------------------------
# Run-level flags, run-relative time, full event text, --frame-at
# --------------------------------------------------------------------------


class RunLevelFlagTests(RecordingCase):
    def setUp(self) -> None:
        super().setUp()
        self.world = self.root / "world"
        _write_world_zone(self.world)

    def storyboard(self, directory: Path) -> str:
        with redirect_stdout(io.StringIO()):
            watch.main(
                [
                    str(directory), "--storyboard", "--cell-s", "10",
                    "--world-dir", str(self.world),
                ]
            )
        return (directory / "watch" / "storyboard" / "run.md").read_text(
            encoding="utf-8"
        )

    def test_a_terminal_park_is_flagged_with_its_start(self) -> None:
        # "Quiet is not fine": a run whose last state run is a long IDLE did
        # not finish, it stopped, and a filmstrip of it is page after page of
        # the same picture.
        directory = build_parked_tail_recording(self.root / "parked")
        text = self.storyboard(directory)
        self.assertIn("run ends parked: IDLE for 100s", text)
        self.assertIn("(from +20.0s)", text)

    def test_a_failed_stretch_is_flagged(self) -> None:
        directory = build_parked_tail_recording(self.root / "failed")
        ticks = [
            json.loads(line)
            for line in (directory / "telemetry.jsonl").read_text().splitlines()
        ]
        for tick in ticks[300:340]:
            tick["mission_state"] = "FAILED"
        (directory / "telemetry.jsonl").write_text(
            "".join(json.dumps(tick) + "\n" for tick in ticks), encoding="utf-8"
        )
        text = self.storyboard(directory)
        self.assertIn("state FAILED at +60.0s", text)

    def test_a_run_that_keeps_going_is_not_flagged_as_parked(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        self.assertNotIn("run ends parked", self.storyboard(directory))

    def test_commands_use_forward_slashes(self) -> None:
        # A backslash path is an escape sequence in Git Bash; forward slashes
        # work in every shell the repo is driven from.
        directory = build_parked_tail_recording(self.root / "parked")
        text = self.storyboard(directory)
        commands = [
            line for line in text.splitlines()
            if "tools.watch_incident" in line
        ]
        self.assertTrue(commands)
        for command in commands:
            self.assertIn("recordings/", command)
            self.assertNotIn("\\", command)


class FullTextAndClockTests(RecordingCase):
    def test_the_digest_does_not_truncate_an_event_reason(self) -> None:
        reason = ("cannot plan " + "a very long explanation " * 8).strip()
        event = watch.Event(0.0, "mission", {"event": "failed", "reason": reason})
        self.assertTrue(event.summary.endswith(".."))  # --list keeps its column
        self.assertIn(reason, event.full_summary)
        self.assertNotIn("..", event.full_summary)

    def test_summary_md_carries_the_untruncated_reason(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=True)
        with redirect_stdout(io.StringIO()):
            watch.main([str(directory), "--incident", "2", "--pre", "2", "--post", "2"])
        text = (
            directory / "watch" / "incident-002" / "summary.md"
        ).read_text(encoding="utf-8")
        self.assertIn("walked back out", text)
        self.assertIn("run t0 = 1000", text)

    def test_a_zoom_cell_carries_the_run_clock(self) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, events = self.load(directory)
        window = watch.window_around(5000.0, span_s=1.0)
        plan = watch.plan_window(ticks, events, window, run_t0=1000.0)
        # The first cell is t_ms 4600: -0.4s into the window, +3.6s into the
        # run, and both numbers are on the line.
        self.assertIn("-0.4s [run +3.6s]", plan.cells[0].caption[0])

    def test_the_storyboard_omits_it_because_rel_already_is_run_time(
        self,
    ) -> None:
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, events = self.load(directory)
        window = watch.window_for_run(ticks)
        plan = watch.plan_window(
            ticks, events, window, run_t0=1000.0, anchor_events=False
        )
        self.assertTrue(
            all("[run " not in cell.caption[0] for cell in plan.cells)
        )


class NoKeysTests(unittest.TestCase):
    gap = ScanGapTests.gap
    _walk = ScanGapTests._walk

    def _idle(self, points, **kwargs):
        return self._walk(points, up=False, **kwargs)

    def test_movement_with_no_key_held_is_named_and_flagged(self) -> None:
        report = self.gap(self._idle([(0.0, 0.0), (4.0, 0.0), (8.0, 0.0)]))
        self.assertAlmostEqual(report.no_keys_units, 8.0)
        self.assertIn("moved w/o keys", report.flags)
        self.assertIn("moved w/o keys 8u", watch.gap_caption(report))

    def test_the_bots_own_driving_is_not_counted(self) -> None:
        report = self.gap(self._walk([(0.0, 0.0), (4.0, 0.0), (8.0, 0.0)]))
        self.assertEqual(report.no_keys_units, 0.0)
        self.assertEqual(report.flags, [])

    def test_a_battle_shoves_toons_about_and_is_excused(self) -> None:
        ticks = self._idle([(0.0, 0.0), (4.0, 0.0), (8.0, 0.0)])
        ticks[1]["battle"] = True
        self.assertEqual(self.gap(ticks).flags, [])

    def test_a_step_out_of_a_held_key_does_not_count(self) -> None:
        # The toon is still carrying the bot's last command on that step.
        ticks = self._walk([(0.0, 0.0), (4.0, 0.0), (8.0, 0.0)])
        ticks[2]["keys"] = {"up": False, "left": False, "right": False}
        self.assertEqual(self.gap(ticks).no_keys_units, 0.0)


class FrameAtTests(RecordingCase):
    def run_cli(self, *argv: str) -> tuple[int, str]:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = watch.main(list(argv))
        return code, buffer.getvalue()

    def test_it_copies_the_nearest_frame_and_writes_nothing_else(self) -> None:
        directory = build_sparse_recording(self.root / "sparse")
        before = self.tree(directory)
        # Frames land on whole seconds from t_ms 1000, so run +4.4s is
        # nearest the 5000 frame.
        code, output = self.run_cli(str(directory), "--frame-at", "4.4")
        self.assertEqual(code, 0)
        added = self.tree(directory) - before
        self.assertEqual(added, {"watch", "watch/frames", "watch/frames/rec_5000.jpg"})
        self.assertIn("rec_5000.jpg", output)
        self.assertIn("run +4.0s", output)

    def test_the_copy_is_byte_identical_to_the_original(self) -> None:
        # It is the pixel truth the sheets are arguing about; a re-encoded
        # or annotated version would be one more thing to disbelieve.
        directory = build_sparse_recording(self.root / "sparse")
        self.run_cli(str(directory), "--frame-at", "4.0")
        self.assertEqual(
            (directory / "watch" / "frames" / "rec_5000.jpg").read_bytes(),
            (directory / "rec_5000.jpg").read_bytes(),
        )

    def test_it_clamps_to_the_recording_rather_than_failing(self) -> None:
        directory = build_sparse_recording(self.root / "sparse")
        code, output = self.run_cli(str(directory), "--frame-at", "9999")
        self.assertEqual(code, 0)
        self.assertIn("rec_8000.jpg", output)

    def test_a_recording_with_no_frames_says_so(self) -> None:
        directory = self.root / "bare"
        directory.mkdir()
        _write_manifest(directory)
        (directory / "telemetry.jsonl").write_text(
            json.dumps(_tick(1000.0)) + "\n", encoding="utf-8"
        )
        code, output = self.run_cli(str(directory), "--frame-at", "0")
        self.assertEqual(code, 1)
        self.assertIn("No frames on disk", output)


# --------------------------------------------------------------------------
# Battles, crossings, and the wrong-zone quiet window
# --------------------------------------------------------------------------


def _bare_event(kind: str, t_ms: float, data: dict) -> watch.Event:
    return watch.Event(t_ms=t_ms, kind=kind, data=data)


class BattleTableTests(unittest.TestCase):
    def test_events_give_times_and_the_untruncated_outcome(self) -> None:
        events = [
            _bare_event("battle_start", 1000.0, {"state_from": "DRIVING"}),
            _bare_event(
                "battle_end", 5000.0,
                {"outcome": "WON", "levels": [2], "gags_spent": 3},
            ),
        ]
        rows = watch.battle_rows([], events)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["start_ms"], 1000.0)
        self.assertEqual(rows[0]["end_ms"], 5000.0)
        self.assertIn("WON", rows[0]["outcome"])
        self.assertIn("gags 3", rows[0]["outcome"])

    def test_an_unpaired_start_is_reported_not_dropped(self) -> None:
        # A fight the run never closed is the finding, not a parse problem.
        events = [
            _bare_event("battle_start", 1000.0, {}),
            _bare_event("battle_end", 2000.0, {"outcome": "WON"}),
            _bare_event("battle_start", 3000.0, {}),
        ]
        rows = watch.battle_rows([], events)
        self.assertEqual([row["end_ms"] for row in rows], [2000.0, None])

    def test_telemetry_gives_rows_when_there_is_no_events_file(self) -> None:
        ticks = [
            _tick(200.0 * index, battle=3 <= index <= 6) for index in range(12)
        ]
        rows = watch.battle_rows(ticks, [])
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["start_ms"], rows[0]["end_ms"]), (600.0, 1200.0))
        self.assertIsNone(rows[0]["outcome"])

    def test_a_run_with_no_battles_has_no_rows(self) -> None:
        self.assertEqual(watch.battle_rows([_tick(0.0)], []), [])


class TerminalStateAndBattleBalanceTests(RecordingCase):
    def setUp(self) -> None:
        super().setUp()
        self.world = self.root / "world"
        _write_world_zone(self.world)

    def flags(self, ticks, events=()):
        window = watch.window_for_run(ticks)
        return [
            bullet
            for _, bullet, _ in watch._run_level_flags(
                Path("recordings/x"), window, ticks, list(events)
            )
        ]

    def test_a_run_ending_in_battle_is_flagged(self) -> None:
        # 183921's shape: BATTLE from +277.2s to the last tick, with a fourth
        # fight running inside the stale state.
        ticks = [_tick(200.0 * index) for index in range(600)]
        for tick in ticks[100:]:
            tick["mission_state"] = "BATTLE"
        flags = self.flags(ticks)
        self.assertTrue(
            any("run ends in BATTLE" in flag for flag in flags), flags
        )
        self.assertTrue(
            any("still active at the last tick" in flag for flag in flags)
        )

    def test_an_idle_tail_keeps_the_parked_wording(self) -> None:
        ticks = [_tick(200.0 * index) for index in range(600)]
        for tick in ticks[100:]:
            tick["mission_state"] = "IDLE"
        self.assertTrue(
            any("run ends parked: IDLE" in flag for flag in self.flags(ticks))
        )

    def test_a_short_final_state_is_not_flagged(self) -> None:
        ticks = [_tick(200.0 * index) for index in range(30)]  # 6 s of run
        self.assertEqual(
            [flag for flag in self.flags(ticks) if "run ends" in flag], []
        )

    def test_more_starts_than_ends_flags_the_open_fight(self) -> None:
        ticks = [_tick(200.0 * index) for index in range(30)]
        events = [
            _bare_event("battle_start", 1000.0, {}),
            _bare_event("battle_end", 2000.0, {}),
            _bare_event("battle_start", 3000.0, {}),
            _bare_event("battle_end", 4000.0, {}),
            _bare_event("battle_start", 5000.0, {}),
        ]
        flags = self.flags(ticks, events)
        self.assertTrue(
            any(
                "battles started 3 / ended 2 — a fight never closed" in flag
                for flag in flags
            ),
            flags,
        )

    def test_balanced_battles_are_not_flagged(self) -> None:
        ticks = [_tick(200.0 * index) for index in range(30)]
        events = [
            _bare_event("battle_start", 1000.0, {}),
            _bare_event("battle_end", 2000.0, {}),
        ]
        self.assertEqual(
            [flag for flag in self.flags(ticks, events) if "battles" in flag],
            [],
        )


class CrossingLabelTests(ScanGapTests):
    """A relocation the run NAMED is a crossing, not a client desync."""

    def relocation(self):
        return self._walk([(0.0, 0.0), (2.0, 0.0), (402.0, 0.0)])

    def crossed(self, verdict: str):
        return watch.scan_gap(
            -1.0, 400.0, self.relocation(), [], [],
            crossing=(verdict, "the toon walked into the tunnel to dd"),
        )

    def test_an_expected_crossing_is_named_and_not_flagged(self) -> None:
        report = self.crossed("expected")
        self.assertEqual(report.flags, [])
        caption = watch.gap_caption(report)
        self.assertIn("crossed as planned", caption)
        self.assertNotIn("teleport w/o reset", caption)

    def test_a_wrong_crossing_still_flags_but_says_what_it_was(self) -> None:
        report = self.crossed("wrong")
        self.assertEqual(
            report.flags, ["crossing: the toon walked into the tunnel to dd"]
        )
        self.assertNotIn("teleport w/o reset", watch.gap_caption(report))

    def test_an_unknown_verdict_flags_too(self) -> None:
        self.assertTrue(self.crossed("unknown").flags)

    def test_with_no_crossing_event_it_stays_a_teleport(self) -> None:
        report = self.gap(self.relocation())
        self.assertEqual(report.flags, ["teleport w/o reset"])

    def test_a_crossing_just_BEFORE_the_gap_still_explains_it(self) -> None:
        # The event fires at the blackout; the pose only jumps when the panel
        # re-reads on the far side. 183921's two crossings sit either side of
        # that boundary — one exactly on its gap's first tick, one 16 ms
        # before its gap begins — and both name the same relocation.
        event = _bare_event(
            "entry_crossing", 1000.0,
            {"verdict": "wrong", "detail": "walked into somewhere"},
        )
        expected = ("wrong", "walked into somewhere")
        self.assertEqual(watch._crossing_in([event], 1000.0, 2000.0), expected)
        self.assertEqual(watch._crossing_in([event], 1000.0, 1000.0), expected)
        self.assertEqual(watch._crossing_in([event], 1016.0, 2000.0), expected)
        # ...but not one from another crossing entirely.
        self.assertIsNone(
            watch._crossing_in(
                [event], 1000.0 + watch.GAP_TRANSITION_GRACE_MS + 1.0, 9000.0
            )
        )

    def test_the_nearest_crossing_wins(self) -> None:
        events = [
            _bare_event("entry_crossing", 1000.0,
                        {"verdict": "expected", "detail": "the first one"}),
            _bare_event("entry_crossing", 2000.0,
                        {"verdict": "wrong", "detail": "the second one"}),
        ]
        self.assertEqual(
            watch._crossing_in(events, 0.0, 3000.0),
            ("wrong", "the second one"),
        )


class WrongZoneQuietTests(RecordingCase):
    def setUp(self) -> None:
        super().setUp()
        self.world = self.root / "world"
        _write_world_zone(self.world)

    def stranded(self, t_ms: float) -> dict:
        tick = _tick(t_ms)
        tick["position"] = [500.0, 500.0]  # nowhere near the region
        return tick

    def caption_shown(self, ticks, tick) -> bool:
        """Is the wrong-zone line on the panel?

        Measured against the SAME tick rendered with a history holding no
        frame change at all, where the caption is shown by definition — the
        quiet window only ever removes that one line.
        """
        panel = watch.MapRenderer({}, ticks, world_dir=self.world).render(
            tick, 220, 200
        )
        reference = watch.MapRenderer({}, [tick], world_dir=self.world).render(
            tick, 220, 200
        )
        return _colour_count(panel, watch.MAP_TEXT, 30) >= _colour_count(
            reference, watch.MAP_TEXT, 30
        )

    def crossed_at(self, change_ms: float, pose_ms: float):
        """A ttc tick, then loopylane from ``change_ms``, stranded at the end."""
        elsewhere = _tick(0.0)
        elsewhere["current_area"] = {"graph": "ttc", "name": "TTC"}
        arrived = _tick(change_ms)  # loopylane: this tick IS the change
        late = self.stranded(pose_ms)
        return [elsewhere, arrived, late], late

    def test_suppressed_just_after_a_zone_change(self) -> None:
        # A pose read on one side of a crossing and drawn on the other is off
        # the walkable area for a second or two and means nothing.
        ticks, late = self.crossed_at(1000.0, 2000.0)
        self.assertFalse(self.caption_shown(ticks, late))

    def test_still_shown_ten_seconds_later(self) -> None:
        ticks, late = self.crossed_at(1000.0, 11000.0)
        self.assertTrue(self.caption_shown(ticks, late))

    def test_a_transition_state_also_opens_the_quiet_window(self) -> None:
        crossing = _tick(0.0)
        crossing["mission_state"] = "TRANSITION"
        late = self.stranded(2000.0)
        self.assertFalse(self.caption_shown([crossing, late], late))

    def test_a_battle_does_not(self) -> None:
        # A fight does not change the coordinate frame, so it explains
        # nothing about a pose off the walkable area.
        fighting = _tick(0.0)
        fighting["mission_state"] = "BATTLE"
        late = self.stranded(2000.0)
        self.assertTrue(self.caption_shown([fighting, late], late))


if __name__ == "__main__":
    unittest.main()
