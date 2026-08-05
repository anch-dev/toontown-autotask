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
        directory = build_dense_recording(self.root / "r", with_events=False)
        _, ticks, events = self.load(directory)
        window = watch.window_around(5000.0, span_s=8.0)

        plan = watch.plan_window(ticks, events, window, cols=3, rows=4, max_sheets=1)
        self.assertEqual(len(plan.cells), 12)
        self.assertEqual(len(plan.sheets), 1)

        plan = watch.plan_window(ticks, events, window, cols=3, rows=4, max_sheets=3)
        self.assertEqual(len(plan.cells), 36)
        self.assertEqual([len(sheet) for sheet in plan.sheets], [12, 12, 12])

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
        # 1.0 s window holds 6 frames at the 200 ms frame cadence.
        window = watch.window_around(5000.0, span_s=1.0)
        plan = watch.plan_window(ticks, events, window)
        times = [cell.t_ms for cell in plan.cells]
        self.assertEqual(times, [4600.0, 4800.0, 5000.0, 5200.0, 5400.0])
        self.assertEqual(len(set(times)), len(times))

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


if __name__ == "__main__":
    unittest.main()
