"""Tests for the --record run recorder and the offline replay analyzer.

No game, capture, or CUDA required: the recorder is fed synthetic ticks and
the analyzer synthetic telemetry.
"""

import argparse
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import cv2 as cv

from ttbot.navigation.cog_avoidance import AvoidanceState, DetectionThreat
from ttbot.navigation.navigation import ControlCommand
from tools.replay_recording import (
    DEFAULT_PANEL_ROI,
    Track,
    analyze,
    box_iou,
    build_tracks,
    command_divergence,
    coordinate_health,
    find_dropouts,
    format_report,
    hud_lines,
    load_telemetry,
    panel_roi_in_frame,
    reader_health,
    rectangles_touch,
    render_tick,
    run_export,
    select_frame_ticks,
    threat_episodes,
    wobble_metrics,
)
from ttbot.mission import street_runtime
from ttbot.mission.street_runtime import (
    EVENT_SCHEMA_VERSION,
    CoordinateFix,
    RunRecorder,
    avoidance_records,
    build_recorder,
    command_record,
    fix_record,
)


def make_command(**overrides) -> ControlCommand:
    values = dict(
        forward=True,
        left=False,
        right=False,
        arrived=False,
        heading_error=3.5,
        lookahead_point=(1.0, 2.0),
        distance_to_target=42.0,
        segment_index=1,
    )
    values.update(overrides)
    return ControlCommand(**values)


def make_fix(**overrides) -> CoordinateFix:
    values = dict(
        raw={"x": 1.0, "y": 2.0, "h": 90.0},
        coordinate={"x": 1.0, "y": 2.0, "h": 90.0},
        used_cached_heading=False,
        status="ACQUIRING COORDINATES",
        lost=False,
        ready=True,
        position=(1.0, 2.0),
        heading=90.0,
        smoothed={"x": 1.0, "y": 2.0, "h": 90.0},
    )
    values.update(overrides)
    return CoordinateFix(**values)


def make_threat(box, threat=0.5, blocking=False) -> DetectionThreat:
    return DetectionThreat(
        box=tuple(box),
        confidence=0.9,
        height_fraction=0.05,
        offset=0.1,
        proximity=0.6,
        centrality=0.8,
        threat=threat,
        blocking=blocking,
    )


def make_avoidance(threats=(), heading_bias=0.0, blocked=False) -> AvoidanceState:
    return AvoidanceState(
        heading_bias=heading_bias,
        forward_allowed=not blocked,
        engaged=heading_bias != 0.0 or blocked,
        blocked=blocked,
        total_threat=sum(item.threat for item in threats),
        raw_bias=heading_bias,
        threats=tuple(threats),
    )


def read_events(directory: Path) -> list:
    path = Path(directory) / "events.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def photo_frame(width: int = 160, height: int = 120) -> np.ndarray:
    """A frame JPEG cannot squash to nothing (so ring-byte bounds bite)."""
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class RunRecorderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name) / "rec"
        self.addCleanup(self._tmp.cleanup)

    def recorder(self, **kwargs) -> RunRecorder:
        defaults = dict(
            entry_point="test",
            argv=["test.py", "--record"],
            frame_fps=1000.0,
            graphs=["loopylane"],
            panel_roi=(411, 78, 537, 175),
        )
        defaults.update(kwargs)
        return RunRecorder(self.directory, **defaults)

    def read_telemetry(self) -> list:
        return load_telemetry(self.directory)

    def read_manifest(self) -> dict:
        return json.loads(
            (self.directory / "manifest.json").read_text(encoding="utf-8")
        )

    def read_events(self) -> list:
        return read_events(self.directory)

    def test_writes_frames_and_telemetry(self) -> None:
        clock = FakeClock()
        recorder = self.recorder(clock=clock)
        frame = np.full((60, 80, 3), 90, np.uint8)
        for index in range(5):
            recorder.record_tick(
                frame=frame,
                status="DRIVING",
                fix=make_fix(),
                position=(10.0 + index, 20.0),
                heading=45.0,
                route_node_ids=[1, 2, 3],
                command=make_command(),
                command_unbiased=make_command(heading_error=1.0),
                avoidance=make_avoidance(
                    [make_threat((10, 10, 20, 25))], heading_bias=-8.0
                ),
                keys={"up": True, "left": False, "right": False},
                cog_inference_ms=9.1,
                loop_ms=30.0,
            )
            clock.advance(0.1)
        recorder.close()

        frames = sorted(self.directory.glob("rec_*.png"))
        self.assertEqual(len(frames), 5)
        ticks = self.read_telemetry()
        self.assertEqual(len(ticks), 5)
        first = ticks[0]
        self.assertEqual(first["frame"], frames[0].name)
        self.assertEqual(first["status"], "DRIVING")
        self.assertEqual(first["route_node_ids"], [1, 2, 3])
        self.assertEqual(first["position"], [10.0, 20.0])
        self.assertTrue(first["command"]["forward"])
        self.assertEqual(first["command_unbiased"]["heading_error"], 1.0)
        self.assertEqual(len(first["detections"]), 1)
        self.assertEqual(first["detections"][0][:4], [10, 10, 20, 25])
        self.assertEqual(first["threats"][0]["threat"], 0.5)
        self.assertEqual(first["avoidance"]["heading_bias"], -8.0)
        self.assertTrue(first["fix"]["ready"])
        self.assertIsNone(first["mission_state"])

        manifest = self.read_manifest()
        self.assertEqual(manifest["entry_point"], "test")
        self.assertEqual(manifest["argv"], ["test.py", "--record"])
        self.assertEqual(manifest["ticks"], 5)
        self.assertEqual(manifest["frames_written"], 5)
        self.assertEqual(manifest["frames_dropped"], 0)
        self.assertEqual(manifest["frame_size"], [80, 60])
        self.assertEqual(manifest["panel_roi"], [411, 78, 537, 175])
        self.assertEqual(manifest["graphs"], ["loopylane"])
        self.assertEqual(manifest["graph_snapshots"], {})
        self.assertIn("git_rev", manifest)
        self.assertIn("mean_overhead_ms", manifest)

    def test_null_fields_round_trip(self) -> None:
        recorder = self.recorder(clock=FakeClock())
        recorder.record_tick()  # everything absent this tick
        recorder.close()
        ticks = self.read_telemetry()
        self.assertEqual(len(ticks), 1)
        tick = ticks[0]
        for key in (
            "frame",
            "status",
            "mission_state",
            "leg_index",
            "leg",
            "fix",
            "position",
            "heading",
            "route_node_ids",
            "command",
            "command_unbiased",
            "detections",
            "threats",
            "avoidance",
            "keys",
            "cog_inference_ms",
            "loop_ms",
            "current_area",
        ):
            self.assertIn(key, tick)
            self.assertIsNone(tick[key])
        self.assertFalse(tick["frame_dropped"])

    def test_frame_fps_throttles_frames_but_not_telemetry(self) -> None:
        clock = FakeClock()
        recorder = self.recorder(frame_fps=10.0, clock=clock)
        frame = np.zeros((20, 30, 3), np.uint8)
        for _ in range(10):
            recorder.record_tick(frame=frame, status="DRIVING")
            clock.advance(0.030)  # ~33 fps loop against 10 fps frame budget
        recorder.close()
        ticks = self.read_telemetry()
        self.assertEqual(len(ticks), 10)  # telemetry every tick regardless
        saved = [tick for tick in ticks if tick["frame"] is not None]
        self.assertEqual(len(saved), 3)  # ticks at +0, +120, +210 ms
        manifest = self.read_manifest()
        self.assertEqual(manifest["frames_written"], 3)
        self.assertEqual(manifest["frames_dropped"], 0)

    def test_bounded_queue_drops_frames_without_blocking(self) -> None:
        release = threading.Event()

        def slow_writer(path, frame) -> None:  # simulated stalled disk
            release.wait(timeout=10.0)

        clock = FakeClock()
        recorder = self.recorder(
            queue_size=1, frame_writer=slow_writer, clock=clock
        )
        frame = np.zeros((20, 30, 3), np.uint8)
        recorder.record_tick(frame=frame)
        time.sleep(0.1)  # writer thread dequeues frame 1 and blocks in it
        for _ in range(4):
            clock.advance(0.1)
            recorder.record_tick(frame=frame)
        release.set()
        recorder.close()

        manifest = self.read_manifest()
        self.assertEqual(
            manifest["frames_written"] + manifest["frames_dropped"], 5
        )
        self.assertEqual(manifest["frames_dropped"], 3)
        ticks = self.read_telemetry()
        self.assertEqual(len(ticks), 5)  # telemetry never dropped
        dropped = [tick for tick in ticks if tick["frame_dropped"]]
        self.assertEqual(len(dropped), 3)
        for tick in dropped:
            self.assertIsNone(tick["frame"])

    def test_numpy_values_are_serializable(self) -> None:
        recorder = self.recorder(clock=FakeClock())
        recorder.record_tick(
            heading=np.float32(42.5),
            position=(np.float64(1.5), np.float64(-2.5)),
            loop_ms=np.float32(33.3),
        )
        recorder.close()
        tick = self.read_telemetry()[0]
        self.assertAlmostEqual(tick["heading"], 42.5)
        self.assertEqual(tick["position"], [1.5, -2.5])

    def test_record_tick_survives_bad_frame(self) -> None:
        recorder = self.recorder(clock=FakeClock())
        recorder.record_tick(frame=np.zeros((0, 0, 3), np.uint8))
        recorder.close()
        self.assertEqual(self.read_manifest()["ticks"], 1)

    def test_close_is_idempotent_and_ignores_late_ticks(self) -> None:
        recorder = self.recorder(clock=FakeClock())
        recorder.record_tick(status="DRIVING")
        recorder.close()
        recorder.record_tick(status="LATE")
        recorder.close()
        self.assertEqual(len(self.read_telemetry()), 1)
        self.assertEqual(self.read_manifest()["ticks"], 1)

    def test_full_mode_is_unchanged_by_the_flight_recorder(self) -> None:
        """--record still writes a lossless PNG per throttled tick."""
        clock = FakeClock()
        recorder = self.recorder(clock=clock)
        self.assertFalse(recorder.flight)
        frame = photo_frame(40, 30)
        for _ in range(3):
            recorder.record_tick(frame=frame, status="DRIVING")
            clock.advance(0.1)
        recorder.pin("ignored in full mode")  # no-op, every frame is on disk
        recorder.close()

        self.assertEqual(len(list(self.directory.glob("rec_*.png"))), 3)
        self.assertEqual(list(self.directory.glob("rec_*.jpg")), [])
        manifest = self.read_manifest()
        self.assertEqual(manifest["mode"], "full")
        self.assertEqual(manifest["frames_written"], 3)
        self.assertEqual(manifest["pins"], 0)
        self.assertEqual(manifest["keyframes_written"], 0)
        for entry in self.read_telemetry():
            self.assertTrue(entry["frame"].endswith(".png"))
            self.assertEqual(entry["frame_mode"], "disk")
            self.assertTrue((self.directory / entry["frame"]).exists())
        # Events exist in full mode too.
        kinds = [event["kind"] for event in self.read_events()]
        self.assertEqual(kinds, ["recorder_start", "recorder_stop"])


class EventStreamTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name) / "rec"
        self.addCleanup(self._tmp.cleanup)
        self.clock = FakeClock()

    def recorder(self, **kwargs) -> RunRecorder:
        defaults = dict(
            entry_point="test",
            argv=["test.py"],
            frame_fps=1000.0,
            graphs=[],
            clock=self.clock,
        )
        defaults.update(kwargs)
        recorder = RunRecorder(self.directory, **defaults)
        self.addCleanup(recorder.close)
        return recorder

    def events(self) -> list:
        return read_events(self.directory)

    def test_event_schema_and_frame_reference(self) -> None:
        recorder = self.recorder()
        recorder.record_tick(frame=photo_frame(20, 20))
        frame_name = self.read_frame_name()
        recorder.emit_event("fsm_transition", {"from": "DRIVING", "to": "BATTLE"})
        recorder.close()

        events = self.events()
        transition = [e for e in events if e["kind"] == "fsm_transition"]
        self.assertEqual(len(transition), 1)
        event = transition[0]
        self.assertEqual(event["v"], EVENT_SCHEMA_VERSION)
        self.assertEqual(set(event), {"v", "t_ms", "wall", "kind", "frame", "data"})
        self.assertEqual(event["data"], {"from": "DRIVING", "to": "BATTLE"})
        self.assertEqual(event["frame"], frame_name)
        # Same monotonic clock as telemetry.
        self.assertEqual(event["t_ms"], self.clock.now * 1000.0)
        self.assertIn("T", event["wall"])  # iso8601

    def read_frame_name(self) -> str:
        entries = [
            json.loads(line)
            for line in (self.directory / "telemetry.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        return entries[-1]["frame"]

    def test_start_and_stop_events_bracket_the_run(self) -> None:
        recorder = self.recorder()
        recorder.close()
        events = self.events()
        self.assertEqual(events[0]["kind"], "recorder_start")
        self.assertEqual(events[0]["data"]["mode"], "full")
        self.assertEqual(events[-1]["kind"], "recorder_stop")
        self.assertIsNone(events[0]["frame"])

    def test_events_are_line_buffered_and_readable_live(self) -> None:
        recorder = self.recorder()
        recorder.emit_event("user_mark", {"note": "here"})
        # No close(): a tailing agent must see the line immediately.
        kinds = [event["kind"] for event in self.events()]
        self.assertEqual(kinds, ["recorder_start", "user_mark"])

    def test_explicit_t_ms_is_honoured(self) -> None:
        recorder = self.recorder()
        recorder.emit_event("reset", {"cause": "stall"}, t_ms=1234.0)
        recorder.close()
        reset = [e for e in self.events() if e["kind"] == "reset"][0]
        self.assertEqual(reset["t_ms"], 1234.0)

    def test_unknown_kinds_and_empty_data_are_allowed(self) -> None:
        recorder = self.recorder()
        recorder.emit_event("something_nobody_has_defined_yet")
        recorder.close()
        event = [
            e
            for e in self.events()
            if e["kind"] == "something_nobody_has_defined_yet"
        ][0]
        self.assertEqual(event["data"], {})

    def test_refusal_burst_coalesces_into_one_event(self) -> None:
        recorder = self.recorder()
        for index in range(50):
            recorder.emit_refusal(
                "coordinate_detector",
                "sign unclassifiable",
                {"row": "x", "attempt": index},
            )
            self.clock.advance(0.03)
        recorder.close()

        refusals = [e for e in self.events() if e["kind"] == "refusal"]
        self.assertEqual(len(refusals), 1)
        data = refusals[0]["data"]
        self.assertEqual(data["count"], 50)
        self.assertEqual(data["reader"], "coordinate_detector")
        self.assertEqual(data["reason"], "sign unclassifiable")
        # The FIRST occurrence's detail is the one kept.
        self.assertEqual(data["detail"], {"row": "x", "attempt": 0})
        self.assertLess(data["first_t_ms"], data["last_t_ms"])
        self.assertEqual(refusals[0]["t_ms"], data["first_t_ms"])

    def test_differing_refusal_flushes_the_pending_burst(self) -> None:
        recorder = self.recorder()
        for _ in range(3):
            recorder.emit_refusal("laff_reader", "confidence floor")
            self.clock.advance(0.05)
        recorder.emit_refusal("laff_reader", "margin floor")
        recorder.emit_refusal("gag_reader", "confidence floor")
        recorder.close()

        refusals = [e["data"] for e in self.events() if e["kind"] == "refusal"]
        self.assertEqual(
            [(d["reader"], d["reason"], d["count"]) for d in refusals],
            [
                ("laff_reader", "confidence floor", 3),
                ("laff_reader", "margin floor", 1),
                ("gag_reader", "confidence floor", 1),
            ],
        )

    def test_window_expiry_flushes_on_a_later_call(self) -> None:
        recorder = self.recorder(refusal_window_s=2.0)
        recorder.emit_refusal("coordinate_detector", "weak glyph")
        recorder.emit_refusal("coordinate_detector", "weak glyph")
        self.clock.advance(5.0)  # burst is over
        # A plain tick is enough to notice the window expired.
        recorder.record_tick(status="DRIVING")
        self.assertEqual(
            [
                e["data"]["count"]
                for e in self.events()
                if e["kind"] == "refusal"
            ],
            [2],
        )
        # A refusal after the gap starts a NEW burst rather than extending.
        recorder.emit_refusal("coordinate_detector", "weak glyph")
        recorder.close()
        self.assertEqual(
            [
                e["data"]["count"]
                for e in self.events()
                if e["kind"] == "refusal"
            ],
            [2, 1],
        )

    def test_close_flushes_the_pending_refusal(self) -> None:
        recorder = self.recorder()
        recorder.emit_refusal("book_reset", "location disagreement")
        self.assertEqual(
            [e for e in self.events() if e["kind"] == "refusal"], []
        )
        recorder.close()
        refusals = [e for e in self.events() if e["kind"] == "refusal"]
        self.assertEqual(len(refusals), 1)
        self.assertEqual(refusals[0]["data"]["count"], 1)
        # ... and it lands BEFORE recorder_stop.
        kinds = [e["kind"] for e in self.events()]
        self.assertLess(kinds.index("refusal"), kinds.index("recorder_stop"))

    def test_events_after_close_are_ignored(self) -> None:
        recorder = self.recorder()
        recorder.close()
        recorder.emit_event("auto", {"decision": "START"})
        recorder.emit_refusal("x", "y")
        self.assertEqual(
            [e["kind"] for e in self.events()],
            ["recorder_start", "recorder_stop"],
        )

    def test_manifest_counts_events(self) -> None:
        recorder = self.recorder()
        recorder.emit_event("mission", {"name": "loopylane"})
        recorder.close()
        manifest = json.loads(
            (self.directory / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["event_schema"], EVENT_SCHEMA_VERSION)
        self.assertEqual(manifest["event_errors"], 0)
        # start + mission + stop (stop is written before the manifest).
        self.assertEqual(manifest["events_written"], 3)


class FlightRecorderTests(unittest.TestCase):
    """The always-on mode: ring in memory, keyframes + pins on disk."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name) / "flight"
        self.addCleanup(self._tmp.cleanup)
        self.clock = FakeClock()

    def recorder(self, **kwargs) -> RunRecorder:
        defaults = dict(
            entry_point="test",
            argv=["test.py"],
            frame_fps=1000.0,  # the tests drive the clock themselves
            graphs=[],
            clock=self.clock,
            mode="flight",
            keyframe_interval_s=1.0,
            ring_seconds=15.0,
        )
        defaults.update(kwargs)
        recorder = RunRecorder(self.directory, **defaults)
        self.addCleanup(recorder.close)
        return recorder

    def drive(self, recorder, ticks: int, step: float = 0.1) -> list:
        """Record `ticks` frames `step` seconds apart; return the names."""
        frame = photo_frame()
        names = []
        for _ in range(ticks):
            recorder.record_tick(frame=frame, status="DRIVING")
            names.append(recorder._last_frame_name)
            self.clock.advance(step)
        recorder.sync()
        return names

    def jpgs(self) -> list:
        return sorted(path.name for path in self.directory.glob("rec_*.jpg"))

    def manifest(self) -> dict:
        return json.loads(
            (self.directory / "manifest.json").read_text(encoding="utf-8")
        )

    def events(self) -> list:
        return read_events(self.directory)

    # -- ring -----------------------------------------------------------

    def test_ring_is_bounded_by_frame_count(self) -> None:
        recorder = self.recorder(ring_max_frames=5, keyframe_interval_s=1e9)
        self.drive(recorder, 20)
        self.assertEqual(recorder.ring_frames, 5)
        self.assertEqual(recorder.ring_evicted, 15)
        recorder.close()
        self.assertEqual(self.manifest()["ring_evicted"], 15)

    def test_ring_is_bounded_by_bytes(self) -> None:
        recorder = self.recorder(
            ring_max_frames=10_000, ring_max_bytes=20_000,
            keyframe_interval_s=1e9,
        )
        self.drive(recorder, 30)
        self.assertLessEqual(recorder.ring_bytes, 20_000)
        self.assertGreater(recorder.ring_bytes, 0)
        self.assertLess(recorder.ring_frames, 30)
        self.assertGreater(recorder.ring_evicted, 0)
        self.assertLessEqual(recorder.ring_peak_bytes, 20_000 + 20_000)

    def test_ring_is_bounded_by_seconds(self) -> None:
        recorder = self.recorder(
            ring_seconds=1.0, ring_max_frames=10_000, keyframe_interval_s=1e9
        )
        self.drive(recorder, 30, step=0.1)  # 3 s of frames
        self.assertLessEqual(recorder.ring_frames, 11)
        self.assertGreaterEqual(recorder.ring_frames, 10)

    def test_ring_frames_do_not_reach_disk_on_their_own(self) -> None:
        recorder = self.recorder(keyframe_interval_s=1e9)
        names = self.drive(recorder, 10)
        recorder.close()
        # The very first frame is always a keyframe -- a recording with no
        # picture in it at all is worse than one 60 KB file. Nothing else
        # lands without a keyframe interval or a pin.
        self.assertEqual(self.jpgs(), [names[0]])
        self.assertEqual(list(self.directory.glob("rec_*.png")), [])
        self.assertEqual(recorder.frames_captured, 10)
        self.assertEqual(recorder.frames_written, 1)

    # -- keyframes ------------------------------------------------------

    def test_keyframe_cadence_is_one_per_interval(self) -> None:
        recorder = self.recorder(keyframe_interval_s=1.0)
        self.drive(recorder, 21, step=0.1)  # 0.0 .. 2.0 s
        recorder.close()
        self.assertEqual(len(self.jpgs()), 3)  # t = 0.0, 1.0, 2.0
        manifest = self.manifest()
        self.assertEqual(manifest["keyframes_written"], 3)
        self.assertEqual(manifest["frames_captured"], 21)
        self.assertEqual(manifest["frames_written"], 3)
        self.assertEqual(manifest["mode"], "flight")

    def test_telemetry_names_every_ring_frame_as_ring_mode(self) -> None:
        recorder = self.recorder()
        self.drive(recorder, 5)
        recorder.close()
        entries = load_telemetry(self.directory)
        self.assertEqual(len(entries), 5)
        for entry in entries:
            self.assertTrue(entry["frame"].endswith(".jpg"))
            self.assertEqual(entry["frame_mode"], "ring")
        on_disk = set(self.jpgs())
        self.assertTrue(on_disk.issubset({e["frame"] for e in entries}))

    # -- pins -----------------------------------------------------------

    def test_pin_flushes_the_pre_window_and_keeps_the_post_window(self) -> None:
        recorder = self.recorder(keyframe_interval_s=1e9)
        names = self.drive(recorder, 20, step=0.1)  # t = 0.0 .. 1.9 s
        pin_t = self.clock.now * 1000.0
        recorder.pin("cog standoff", pre_s=0.5, post_s=0.5)
        recorder.sync()
        # pre-window: frames at t >= pin_t - 500 ms, i.e. the last 5 (1.5-1.9),
        # beside the unconditional first keyframe.
        pre = sorted(self.jpgs())
        self.assertEqual(pre, sorted({names[0]} | set(names[-5:])))

        after = self.drive(recorder, 5, step=0.1)  # t = 2.0 .. 2.4 s
        recorder.close()

        kept = set(self.jpgs())
        self.assertEqual(kept, {names[0]} | set(names[-5:]) | set(after))
        for name in kept:
            self.assertTrue((self.directory / name).exists())
            self.assertGreater((self.directory / name).stat().st_size, 0)

        pins = [e for e in self.events() if e["kind"] == "pin"]
        self.assertEqual(len(pins), 1)
        data = pins[0]["data"]
        self.assertEqual(data["cause"], "cog standoff")
        self.assertEqual(data["frames"], 10)
        self.assertAlmostEqual(data["first_t_ms"], pin_t - 500.0, places=3)
        self.assertAlmostEqual(data["last_t_ms"], pin_t + 400.0, places=3)
        self.assertEqual(pins[0]["t_ms"], pin_t)
        self.assertEqual(self.manifest()["pins"], 1)
        self.assertEqual(self.manifest()["pinned_frames_written"], 10)

    def test_pin_event_lands_when_the_window_closes(self) -> None:
        recorder = self.recorder(keyframe_interval_s=1e9)
        self.drive(recorder, 5)
        recorder.pin("stall", pre_s=0.2, post_s=0.3)
        recorder.sync()
        self.assertEqual([e for e in self.events() if e["kind"] == "pin"], [])
        self.drive(recorder, 8, step=0.1)  # drives past the post window
        self.assertEqual(
            len([e for e in self.events() if e["kind"] == "pin"]), 1
        )

    def test_repin_inside_an_active_window_extends_it(self) -> None:
        recorder = self.recorder(keyframe_interval_s=1e9)
        self.drive(recorder, 5, step=0.1)
        recorder.pin("first", pre_s=0.0, post_s=0.3)
        recorder.sync()
        self.drive(recorder, 2, step=0.1)  # inside the window
        recorder.pin("second", pre_s=0.0, post_s=0.5)
        recorder.sync()
        self.drive(recorder, 10, step=0.1)  # past the extended window
        recorder.close()

        pins = [e for e in self.events() if e["kind"] == "pin"]
        self.assertEqual(len(pins), 1)  # ONE clip, not two
        self.assertEqual(pins[0]["data"]["cause"], "first")
        self.assertEqual(pins[0]["data"]["causes"], ["first", "second"])
        self.assertEqual(self.manifest()["pins"], 2)  # both requests counted
        # The extension is real: frames past the first window's end were kept.
        span = pins[0]["data"]["last_t_ms"] - pins[0]["data"]["first_t_ms"]
        self.assertGreater(span, 300.0)

    def test_pin_at_close_still_emits(self) -> None:
        recorder = self.recorder(keyframe_interval_s=1e9)
        self.drive(recorder, 5)
        recorder.pin("crash", pre_s=1.0, post_s=30.0)
        recorder.close()
        pins = [e for e in self.events() if e["kind"] == "pin"]
        self.assertEqual(len(pins), 1)
        self.assertEqual(pins[0]["data"]["frames"], 5)

    # -- pin budget -----------------------------------------------------

    def test_pins_are_free_until_the_budget_is_spent(self) -> None:
        recorder = self.recorder(keyframe_interval_s=1e9, max_pinned_seconds=5.0)
        self.drive(recorder, 5, step=0.1)
        recorder.pin("first", pre_s=1.0, post_s=1.0)
        recorder.sync()
        self.assertAlmostEqual(recorder.pinned_seconds, 2.0, places=3)
        self.assertEqual(recorder.pins_skipped, 0)
        self.assertEqual(recorder.pins, 1)

    def test_an_overlapping_repin_only_spends_what_it_adds(self) -> None:
        # The writer MERGES a re-pin into the live window, so billing the full
        # pre+post twice would charge two clips for one.
        recorder = self.recorder(keyframe_interval_s=1e9, max_pinned_seconds=99.0)
        self.drive(recorder, 5, step=0.1)
        recorder.pin("first", pre_s=1.0, post_s=1.0)     # spends 2.0 s
        self.clock.advance(0.5)
        recorder.pin("again", pre_s=1.0, post_s=1.0)     # adds only 0.5 s
        recorder.sync()
        self.assertAlmostEqual(recorder.pinned_seconds, 2.5, places=3)

    def test_a_pin_over_budget_is_named_but_not_persisted(self) -> None:
        recorder = self.recorder(keyframe_interval_s=1e9, max_pinned_seconds=1.0)
        names = self.drive(recorder, 10, step=0.1)
        recorder.pin("real incident", pre_s=0.5, post_s=0.5)
        recorder.sync()
        kept = set(self.jpgs())
        skipped_at = self.clock.now * 1000.0
        recorder.pin("the tenth identical wedge", pre_s=0.5, post_s=0.5)
        recorder.sync()

        self.assertEqual(recorder.pins_skipped, 1)
        self.assertEqual(recorder.pins, 1)          # only the first serviced
        # Nothing new on disk, and the ring keeps rolling.
        self.assertEqual(set(self.jpgs()), kept)
        self.assertTrue(kept.issubset(set(names) | {names[0]}))

        skipped = [
            e for e in self.events()
            if e["kind"] == "pin" and e["data"].get("skipped")
        ]
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["data"]["reason"], "budget")
        self.assertEqual(
            skipped[0]["data"]["cause"], "the tenth identical wedge"
        )
        self.assertGreaterEqual(skipped[0]["t_ms"], skipped_at)

    def test_the_budget_lands_in_the_manifest(self) -> None:
        recorder = self.recorder(keyframe_interval_s=1e9, max_pinned_seconds=1.0)
        self.drive(recorder, 5, step=0.1)
        recorder.pin("one", pre_s=0.5, post_s=0.5)
        recorder.pin("two", pre_s=0.5, post_s=0.5)
        recorder.pin("three", pre_s=0.5, post_s=0.5)
        recorder.close()
        manifest = self.manifest()
        self.assertEqual(manifest["max_pinned_seconds"], 1.0)
        self.assertEqual(manifest["pins_skipped"], 2)
        self.assertEqual(manifest["pins"], 1)
        self.assertGreater(manifest["pinned_seconds"], 0.0)

    def test_the_budget_can_be_disabled(self) -> None:
        recorder = self.recorder(
            keyframe_interval_s=1e9, max_pinned_seconds=None
        )
        self.drive(recorder, 5, step=0.1)
        for i in range(20):
            recorder.pin(f"pin {i}", pre_s=1.0, post_s=1.0)
            self.clock.advance(2.0)
        recorder.sync()
        self.assertEqual(recorder.pins_skipped, 0)
        self.assertIsNone(recorder.max_pinned_seconds)

    def test_the_default_budget_is_generous_but_finite(self) -> None:
        recorder = self.recorder(keyframe_interval_s=1e9)
        self.assertEqual(recorder.max_pinned_seconds, 180.0)

    def test_keyframe_and_pin_never_write_the_same_file_twice(self) -> None:
        recorder = self.recorder(keyframe_interval_s=0.2)
        self.drive(recorder, 10, step=0.1)
        recorder.pin("overlap", pre_s=5.0, post_s=0.0)
        recorder.sync()
        recorder.close()
        manifest = self.manifest()
        # 10 distinct names on disk at most; the counters do not double-count
        # the write even though both paths claimed the same frames.
        self.assertEqual(len(self.jpgs()), manifest["frames_written"])
        self.assertEqual(
            manifest["frames_written"],
            manifest["keyframes_written"] + manifest["pinned_frames_written"],
        )

    # -- drops ----------------------------------------------------------

    def test_full_queue_drops_frames_without_blocking(self) -> None:
        release = threading.Event()
        recorder = self.recorder(queue_size=1)
        original = recorder._encode_jpeg

        def slow(frame):  # simulated stalled encoder/disk
            release.wait(timeout=10.0)
            return original(frame)

        recorder._encode_jpeg = slow
        frame = photo_frame()
        recorder.record_tick(frame=frame)
        time.sleep(0.15)  # writer dequeues frame 1 and blocks inside it
        for _ in range(4):
            self.clock.advance(0.1)
            recorder.record_tick(frame=frame)
        release.set()
        recorder.close()

        manifest = self.manifest()
        self.assertEqual(
            manifest["frames_captured"] + manifest["frames_dropped"], 5
        )
        self.assertEqual(manifest["frames_dropped"], 3)
        entries = load_telemetry(self.directory)
        self.assertEqual(len(entries), 5)  # telemetry is never dropped
        self.assertEqual(len([e for e in entries if e["frame_dropped"]]), 3)

    def test_bad_frames_are_counted_not_fatal(self) -> None:
        recorder = self.recorder()

        def broken(frame):
            raise RuntimeError("encoder exploded")

        recorder._encode_jpeg = broken
        self.drive(recorder, 3)
        recorder.close()
        manifest = self.manifest()
        self.assertEqual(manifest["encode_errors"], 3)
        self.assertEqual(manifest["frames_dropped"], 3)
        self.assertEqual(manifest["ticks"], 3)

    def test_ring_memory_at_the_shipped_defaults(self) -> None:
        """The 15 s ring holds its byte bound even on worst-case frames.

        A real 800x600 game frame measures ~76 KB at quality 85 (mean over
        the reference_ui captures), so the 227-frame ring costs ~17 MB. Random
        NOISE is the worst thing a JPEG encoder can be handed -- ~360 KB a
        frame -- and it is the reason the byte bound exists beside the count:
        it is what keeps the ring flat when the content is unlike anything
        measured.
        """
        recorder = self.recorder(
            frame_fps=15.0, ring_seconds=15.0, keyframe_interval_s=1e9,
            ring_max_bytes=4 * 1024 * 1024,
        )
        self.assertEqual(recorder.ring_max_frames, 227)  # 15 s * 15 fps + 2
        import inspect

        defaults = inspect.signature(RunRecorder.__init__).parameters
        self.assertEqual(defaults["ring_max_bytes"].default, 48 * 1024 * 1024)
        self.assertEqual(defaults["ring_seconds"].default, 15.0)
        self.assertEqual(defaults["jpeg_quality"].default, 85)
        self.assertEqual(defaults["keyframe_interval_s"].default, 1.0)
        frame = photo_frame(800, 600)
        for _ in range(30):
            recorder.record_tick(frame=frame)
            self.clock.advance(1.0 / 15.0)
        recorder.sync()
        self.assertLessEqual(recorder.ring_bytes, 4 * 1024 * 1024)
        self.assertLessEqual(recorder.ring_frames, 227)
        self.assertGreater(recorder.ring_evicted, 0)  # bytes bit before count
        recorder.close()


class FlightRecorderWiringTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.addCleanup(street_runtime.set_active_recorder, None)

    def args(self, **overrides) -> argparse.Namespace:
        values = dict(
            record=None,
            record_fps=15.0,
            flight_record=None,
            no_flight_record=False,
        )
        values.update(overrides)
        return argparse.Namespace(**values)

    def build(self, args) -> RunRecorder | None:
        recorder = build_recorder(args, entry_point="navigate_mission",
                                  graphs=["ttc"], allow_flight=True)
        if recorder is not None:
            self.addCleanup(recorder.close)
        return recorder

    def test_flight_is_on_by_default_when_allowed(self) -> None:
        recorder = self.build(self.args(flight_record=str(self.tmp / "f")))
        self.assertIsNotNone(recorder)
        self.assertTrue(recorder.flight)
        self.assertEqual(recorder.mode, "flight")
        self.assertEqual(recorder.directory, self.tmp / "f")

    def test_default_directory_is_timestamped_with_a_flight_suffix(self) -> None:
        directory = street_runtime.default_recording_directory(
            base=self.tmp, suffix="-flight"
        )
        self.assertTrue(directory.name.endswith("-flight"))
        self.assertEqual(directory.parent, self.tmp)

    def test_no_flight_record_disables_it(self) -> None:
        self.assertIsNone(self.build(self.args(no_flight_record=True)))

    def test_record_supersedes_flight(self) -> None:
        recorder = self.build(
            self.args(record=str(self.tmp / "full"),
                      flight_record=str(self.tmp / "f"))
        )
        self.assertFalse(recorder.flight)
        self.assertEqual(recorder.directory, self.tmp / "full")

    def test_flight_is_off_for_entry_points_that_did_not_opt_in(self) -> None:
        args = self.args()
        self.assertIsNone(
            build_recorder(args, entry_point="navigate_street", graphs=[])
        )

    def test_build_recorder_publishes_the_active_recorder(self) -> None:
        self.assertIsNone(street_runtime.active_recorder())
        recorder = self.build(self.args(flight_record=str(self.tmp / "f")))
        self.assertIs(street_runtime.active_recorder(), recorder)
        # The module-level helpers reach it without being handed the object.
        street_runtime.emit_event("auto", {"decision": "START"})
        street_runtime.emit_refusal("laff_reader", "confidence floor")
        street_runtime.pin_moment("test", pre_s=0.0, post_s=0.0)
        recorder.close()
        self.assertIsNone(street_runtime.active_recorder())
        kinds = [e["kind"] for e in read_events(recorder.directory)]
        self.assertIn("auto", kinds)
        self.assertIn("refusal", kinds)
        self.assertIn("pin", kinds)

    def test_module_helpers_are_no_ops_without_a_recorder(self) -> None:
        street_runtime.set_active_recorder(None)
        street_runtime.emit_event("auto", {})
        street_runtime.emit_refusal("x", "y")
        street_runtime.pin_moment("z")


class ReaderVerdictTelemetryTests(unittest.TestCase):
    """The READERS' verdicts, beside what the run concluded from them.

    Added 2026-08-05 after an evening spent re-running detectors over saved
    frames to reconstruct what the bot already knew at the time -- and getting
    it sampled, because the recorder keeps about one frame a second.
    """

    class _Detection:
        """Duck-typed `coordinate_detector.DetectionResult`."""

        def __init__(self, lines, coordinates, confidence=0.9,
                     baselines=(1, 2, 3, 4), roi=(408, 194, 579, 362)):
            self.lines = lines
            self.coordinates = coordinates
            self.confidence = confidence
            self.baselines = baselines
            self.roi = roi

    class _Reading:
        """Duck-typed `fishing_vision.FishingReading`."""

        def __init__(self, **kw):
            self.ui_present = kw.get("ui_present", True)
            self.cast_center = kw.get("cast_center", (400, 440))
            self.bucket = kw.get("bucket", (3, 20))
            self.jar = kw.get("jar", 36)
            self.catch_card = kw.get("catch_card")
            self.sell_dialogue = kw.get("sell_dialogue")
            self.bucket_full = kw.get("bucket_full")
            self.fish = kw.get("fish", ())

    def test_both_records_are_none_safe(self) -> None:
        self.assertIsNone(street_runtime.coord_detail_record(None))
        self.assertIsNone(street_runtime.fishing_record(None))

    def test_an_empty_row_is_recorded_as_empty_not_dropped(self) -> None:
        """The whole point: a row that produced NO number must be visible.

        Live 2026-08-04 the dock's `z` parsed on no frame of two sessions
        while x/y/h carried the lock. Positional `lines` with an empty string
        is what makes that one query instead of an investigation.
        """
        record = street_runtime.coord_detail_record(self._Detection(
            lines=("-77.520", "46.980", "", "171.549"),
            coordinates={"x": -77.52, "y": 46.98, "h": 171.549},
        ))
        self.assertEqual(record["lines"], ["-77.520", "46.980", "", "171.549"])
        self.assertEqual(record["parsed"], ["h", "x", "y"])
        self.assertEqual(record["roi"], [408, 194, 579, 362])

    def test_rows_found_outruns_rows_parsed_when_a_value_was_refused(self):
        """FM-42/FM-45: structure found, value rejected -- a different bug
        from a row nobody saw, and only distinguishable if both are written."""
        record = street_runtime.coord_detail_record(self._Detection(
            lines=("-77.520", "46.980", "", ""),
            coordinates={"x": -77.52, "y": 46.98},
        ))
        self.assertEqual(record["rows_found"], 4)
        self.assertEqual(len(record["parsed"]), 2)

    def test_a_fishing_reading_records_every_channel(self) -> None:
        record = street_runtime.fishing_record(self._Reading())
        self.assertTrue(record["ui_present"])
        self.assertEqual(record["cast_center"], [400, 440])
        self.assertEqual(record["bucket"], [3, 20])
        self.assertEqual(record["jar"], 36)
        self.assertIsNone(record["catch_card"])

    def test_the_columns_land_in_the_telemetry_row(self) -> None:
        clock = FakeClock()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        recorder = RunRecorder(
            Path(tmp.name) / "run", entry_point="test", argv=["t"],
            frame_fps=1000.0, clock=clock,
        )
        recorder.record_tick(
            status="FISHING",
            coordinate_result=self._Detection(
                lines=("-77.520", "46.980", "", ""),
                coordinates={"x": -77.52, "y": 46.98},
            ),
            fishing=self._Reading(bucket=(13, 20), jar=0),
        )
        recorder.close()
        rows = load_telemetry(Path(tmp.name) / "run")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["coords"]["parsed"], ["x", "y"])
        self.assertEqual(rows[0]["fishing"]["bucket"], [13, 20])
        self.assertEqual(rows[0]["fishing"]["jar"], 0)

    def test_a_tick_that_looked_at_nothing_records_null(self) -> None:
        """`reading=None` is "I did not look" and must stay that way here:
        a recorder that repeated the last value would turn every throttled
        gap into a confident claim about the pond."""
        clock = FakeClock()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        recorder = RunRecorder(
            Path(tmp.name) / "run", entry_point="test", argv=["t"],
            frame_fps=1000.0, clock=clock,
        )
        recorder.record_tick(status="DRIVING")
        recorder.close()
        row = load_telemetry(Path(tmp.name) / "run")[0]
        self.assertIsNone(row["coords"])
        self.assertIsNone(row["fishing"])


class ReaderHealthTests(unittest.TestCase):
    """A row that never parses must be visible without an investigation."""

    @staticmethod
    def _tick(lines, parsed, rows_found=4):
        return {"coords": {"lines": list(lines), "parsed": list(parsed),
                           "confidence": 0.9, "rows_found": rows_found,
                           "roi": [0, 0, 1, 1]}}

    def test_a_row_that_never_parsed_shows_a_zero_rate(self) -> None:
        ticks = [self._tick(("-77.5", "46.9", "", "171.5"), ("x", "y", "h"))
                 for _ in range(50)]
        health = reader_health(ticks)
        self.assertEqual(health["coord_ticks"], 50)
        self.assertEqual(health["rows"]["z"]["parsed"], 0)
        self.assertEqual(health["rows"]["z"]["rate"], 0.0)
        self.assertEqual(health["rows"]["x"]["rate"], 1.0)

    def test_structure_found_but_refused_is_counted_separately(self) -> None:
        """FM-42/FM-45: a row seen and rejected is not a row nobody saw."""
        ticks = [self._tick(("-77.5", "46.9", "", ""), ("x", "y"),
                            rows_found=4)] * 10
        health = reader_health(ticks)
        self.assertEqual(health["rows_refused"], 20)   # 2 refused x 10 ticks

    def test_a_recording_from_before_the_column_reports_zero_not_error(self):
        """Additive schema: old recordings must still analyze."""
        health = reader_health([{"fix": {"ready": True}}, {}])
        self.assertEqual(health["coord_ticks"], 0)
        self.assertEqual(health["fishing_looks"], 0)
        self.assertEqual(health["rows"]["x"]["rate"], 0.0)

    def test_fishing_looks_count_only_ticks_that_looked(self) -> None:
        ticks = [
            {"fishing": {"ui_present": True, "bucket": [3, 20], "jar": 36}},
            {"fishing": {"ui_present": False, "bucket": None, "jar": None}},
            {},                                    # a throttled tick
        ]
        health = reader_health(ticks)
        self.assertEqual(health["fishing_looks"], 2)
        self.assertEqual(health["fishing_ui_present"], 1)
        self.assertEqual(health["fishing_bucket_reads"], 1)


class RecorderSerializerTests(unittest.TestCase):
    def test_command_record_none(self) -> None:
        self.assertIsNone(command_record(None))

    def test_command_record_fields(self) -> None:
        record = command_record(make_command(left=True))
        self.assertEqual(
            record,
            {
                "forward": True,
                "left": True,
                "right": False,
                "arrived": False,
                "heading_error": 3.5,
                "distance_to_target": 42.0,
                "segment_index": 1,
                # Additive 2026-08-06.  This is the number the runner's
                # no-progress fail-stop actually reads; it was absent from
                # every recording, so `.get` returned None and made a healthy
                # follower look like one with no route distance at all.
                "route_distance_remaining": None,
            },
        )

    def test_command_record_carries_the_route_distance(self) -> None:
        record = command_record(make_command(route_distance_remaining=123.5))
        self.assertEqual(record["route_distance_remaining"], 123.5)

    def test_fix_record_none_and_partial(self) -> None:
        self.assertIsNone(fix_record(None))
        record = fix_record(
            make_fix(smoothed=None, ready=False, status="COORDINATES LOST")
        )
        self.assertIsNone(record["smoothed"])
        self.assertFalse(record["ready"])
        self.assertEqual(record["status"], "COORDINATES LOST")

    def test_avoidance_records(self) -> None:
        self.assertEqual(avoidance_records(None), (None, None, None))
        state = make_avoidance(
            [make_threat((1, 2, 3, 4), threat=0.7, blocking=True)],
            heading_bias=12.0,
            blocked=True,
        )
        detections, threats, summary = avoidance_records(state)
        self.assertEqual(detections, [[1.0, 2.0, 3.0, 4.0, 0.9]])
        self.assertTrue(threats[0]["blocking"])
        self.assertEqual(summary["heading_bias"], 12.0)
        self.assertTrue(summary["blocked"])
        self.assertFalse(summary["forward_allowed"])

    def test_build_recorder_disabled_without_flag(self) -> None:
        args = argparse.Namespace(record=None, record_fps=15.0)
        self.assertIsNone(
            build_recorder(args, entry_point="x", graphs=["loopylane"])
        )

    def test_build_recorder_uses_explicit_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "myrun"
            args = argparse.Namespace(record=str(target), record_fps=5.0)
            recorder = build_recorder(
                args,
                entry_point="navigate_street",
                graphs=["loopylane"],
                panel_roi=(411, 78, 537, 175),
            )
            try:
                self.assertEqual(recorder.directory, target)
                self.assertEqual(recorder.frame_fps, 5.0)
                self.assertTrue(target.is_dir())
            finally:
                recorder.close()


def tick(
    t_ms,
    detections=None,
    avoidance=None,
    command=None,
    command_unbiased=None,
    fix=None,
    frame=None,
):
    return {
        "t_ms": t_ms,
        "frame": frame,
        "detections": detections,
        "threats": None,
        "avoidance": avoidance,
        "command": command,
        "command_unbiased": command_unbiased,
        "fix": fix,
    }


def avoidance(total_threat=0.0, heading_bias=0.0, engaged=False, blocked=False):
    return {
        "total_threat": total_threat,
        "heading_bias": heading_bias,
        "raw_bias": heading_bias,
        "engaged": engaged,
        "blocked": blocked,
        "forward_allowed": not blocked,
    }


MANIFEST = {
    "frame_size": [800, 600],
    "coordinate_frame_size": [800, 600],
    "panel_roi": list(DEFAULT_PANEL_ROI),
}


class GeometryTests(unittest.TestCase):
    def test_iou(self) -> None:
        self.assertEqual(box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(box_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
        self.assertAlmostEqual(
            box_iou((0, 0, 10, 10), (5, 0, 15, 10)), 1.0 / 3.0
        )

    def test_rectangles_touch_includes_bordering(self) -> None:
        self.assertTrue(rectangles_touch((0, 0, 10, 10), (10, 0, 20, 10)))
        self.assertTrue(rectangles_touch((0, 0, 10, 10), (5, 5, 20, 20)))
        self.assertFalse(rectangles_touch((0, 0, 10, 10), (11, 0, 20, 10)))

    def test_panel_roi_scaling(self) -> None:
        manifest = {
            "frame_size": [1600, 1200],
            "coordinate_frame_size": [800, 600],
            "panel_roi": [411, 78, 537, 175],
        }
        roi = panel_roi_in_frame(manifest, margin=0.0)
        self.assertEqual(roi, (822.0, 156.0, 1074.0, 350.0))
        expanded = panel_roi_in_frame(manifest, margin=20.0)
        self.assertEqual(expanded, (802.0, 136.0, 1094.0, 370.0))

    def test_panel_roi_defaults_when_manifest_empty(self) -> None:
        roi = panel_roi_in_frame({}, margin=0.0)
        self.assertEqual(roi, tuple(float(v) for v in DEFAULT_PANEL_ROI))


class TrackTests(unittest.TestCase):
    def test_stable_box_forms_one_track(self) -> None:
        box = [100, 100, 130, 120, 0.9]
        ticks = [tick(i * 100.0, detections=[box]) for i in range(4)]
        tracks = build_tracks(ticks)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(len(tracks[0].entries), 4)
        self.assertEqual(tracks[0].span, 4)
        self.assertEqual(tracks[0].detection_rate, 1.0)

    def test_two_separate_boxes_form_two_tracks(self) -> None:
        ticks = [
            tick(
                i * 100.0,
                detections=[
                    [100 + i, 100, 130 + i, 120, 0.9],
                    [600, 300, 640, 330, 0.8],
                ],
            )
            for i in range(3)
        ]
        tracks = build_tracks(ticks)
        self.assertEqual(len(tracks), 2)
        for track in tracks:
            self.assertEqual(len(track.entries), 3)

    def test_null_detection_ticks_are_not_part_of_the_timeline(self) -> None:
        box = [100, 100, 130, 120, 0.9]
        ticks = [
            tick(0.0, detections=[box]),
            tick(100.0, detections=None),  # detector did not run
            tick(200.0, detections=[box]),
        ]
        tracks = build_tracks(ticks)
        self.assertEqual(len(tracks), 1)
        roi = panel_roi_in_frame(MANIFEST, margin=20.0)
        self.assertEqual(find_dropouts(tracks, roi), [])


class DropoutTests(unittest.TestCase):
    def test_dropout_adjacent_to_panel_is_attributed(self) -> None:
        # Box bordering the expanded panel ROI (391..557 x 58..195).
        near_box = [380, 100, 405, 120, 0.9]
        far_box = [100, 400, 140, 430, 0.9]
        ticks = [
            tick(0.0, detections=[near_box, far_box]),
            tick(100.0, detections=[]),  # detector ran, both tags vanished
            tick(200.0, detections=[near_box, far_box]),
        ]
        tracks = build_tracks(ticks)
        roi = panel_roi_in_frame(MANIFEST, margin=20.0)
        dropouts = find_dropouts(tracks, roi)
        self.assertEqual(len(dropouts), 2)
        by_near = {event.near_panel for event in dropouts}
        self.assertEqual(by_near, {True, False})
        near_events = [event for event in dropouts if event.near_panel]
        self.assertEqual(near_events[0].length, 1)
        self.assertEqual(tuple(near_events[0].last_box), tuple(near_box[:4]))

    def test_analyze_reports_panel_fraction(self) -> None:
        near_box = [420, 150, 460, 170, 0.9]  # inside the ROI
        ticks = [
            tick(0.0, detections=[near_box]),
            tick(100.0, detections=[]),
            tick(200.0, detections=[near_box]),
        ]
        report = analyze(ticks, MANIFEST)
        self.assertEqual(report["dropouts"]["events"], 1)
        self.assertEqual(report["dropouts"]["near_panel"], 1)
        self.assertEqual(report["dropouts"]["near_panel_fraction"], 1.0)
        self.assertIn(
            "100% of dropouts adjacent", format_report(report, MANIFEST)
        )

    def test_dropout_in_bubble_zone_but_not_text_roi_is_attributed(self) -> None:
        # The FM-2 signature the old attribution missed: a tag dying behind
        # the lower half of the bubble graphic — outside even the
        # margin-expanded coordinate-text ROI (391..557 x 58..195), but well
        # inside the bubble body (390..635 x 45..275).
        bubble_box = [450, 220, 540, 260, 0.85]
        clear_box = [100, 400, 140, 430, 0.9]
        ticks = [
            tick(0.0, detections=[bubble_box, clear_box]),
            tick(100.0, detections=[]),
            tick(200.0, detections=[bubble_box, clear_box]),
        ]
        report = analyze(ticks, MANIFEST)
        self.assertEqual(report["dropouts"]["events"], 2)
        self.assertEqual(report["dropouts"]["near_panel"], 0)
        self.assertEqual(report["dropouts"]["near_bubble"], 1)
        self.assertEqual(report["dropouts"]["near_bubble_fraction"], 0.5)
        text = format_report(report, MANIFEST)
        self.assertIn("info-bubble zone", text)
        self.assertIn("legacy text-ROI attribution", text)

    def test_find_dropouts_backward_compatible_without_bubble_zone(self) -> None:
        near_box = [420, 150, 460, 170, 0.9]
        ticks = [
            tick(0.0, detections=[near_box]),
            tick(100.0, detections=[]),
            tick(200.0, detections=[near_box]),
        ]
        tracks = build_tracks(ticks)
        roi = panel_roi_in_frame(MANIFEST, margin=20.0)
        dropouts = find_dropouts(tracks, roi)  # legacy two-argument call
        self.assertEqual(len(dropouts), 1)
        self.assertTrue(dropouts[0].near_panel)
        self.assertFalse(dropouts[0].near_bubble)


class EpisodeTests(unittest.TestCase):
    def test_episode_extraction_and_latency(self) -> None:
        ticks = [
            tick(0.0, avoidance=avoidance()),
            tick(100.0, avoidance=avoidance(total_threat=0.5)),
            tick(
                200.0,
                avoidance=avoidance(
                    total_threat=0.8, heading_bias=-12.0, engaged=True
                ),
            ),
            tick(
                300.0,
                avoidance=avoidance(
                    total_threat=0.2,
                    heading_bias=-8.0,
                    engaged=True,
                    blocked=True,
                ),
            ),
            tick(400.0, avoidance=avoidance()),
        ]
        episodes = threat_episodes(ticks)
        self.assertEqual(len(episodes), 1)
        episode = episodes[0]
        self.assertEqual(episode.duration_ms, 200.0)
        self.assertEqual(episode.peak_threat, 0.8)
        self.assertEqual(episode.peak_bias, 12.0)
        self.assertTrue(episode.blocked)
        self.assertEqual(episode.latency_ms, 100.0)

    def test_episode_without_bias_response(self) -> None:
        ticks = [
            tick(0.0, avoidance=avoidance(total_threat=0.3)),
            tick(100.0, avoidance=avoidance(total_threat=0.3)),
            tick(200.0, avoidance=avoidance()),
            tick(300.0, avoidance=avoidance(total_threat=0.4)),
        ]
        episodes = threat_episodes(ticks)
        self.assertEqual(len(episodes), 2)
        self.assertIsNone(episodes[0].latency_ms)

    def test_ticks_without_avoidance_are_neutral(self) -> None:
        self.assertEqual(threat_episodes([tick(0.0), tick(100.0)]), [])


class WobbleTests(unittest.TestCase):
    def test_sign_flips_per_second(self) -> None:
        ticks = [
            tick(
                index * 100.0,
                avoidance=avoidance(
                    total_threat=0.5, heading_bias=bias, engaged=True
                ),
            )
            for index, bias in enumerate([5.0, -5.0, 5.0])
        ]
        metrics = wobble_metrics(ticks)
        self.assertEqual(metrics["sign_flips"], 2)
        self.assertAlmostEqual(metrics["engaged_seconds"], 0.2)
        self.assertAlmostEqual(metrics["flips_per_second"], 10.0)
        self.assertEqual(metrics["bias_mean"], 5.0)
        self.assertEqual(metrics["bias_max"], 5.0)

    def test_no_engaged_ticks(self) -> None:
        metrics = wobble_metrics([tick(0.0), tick(100.0)])
        self.assertEqual(metrics["sign_flips"], 0)
        self.assertEqual(metrics["flips_per_second"], 0.0)
        self.assertEqual(metrics["engaged_ticks"], 0)


class DivergenceAndHealthTests(unittest.TestCase):
    def test_command_divergence_counts_changed_commands(self) -> None:
        biased = {"forward": False, "left": True, "right": False}
        unbiased = {"forward": True, "left": False, "right": False}
        same = {"forward": True, "left": False, "right": False}
        ticks = [
            tick(
                0.0,
                avoidance=avoidance(0.5, -20.0, engaged=True),
                command=biased,
                command_unbiased=unbiased,
            ),
            tick(
                100.0,
                avoidance=avoidance(0.1, 3.0, engaged=True),
                command=same,
                command_unbiased=same,
            ),
            tick(200.0, command=same, command_unbiased=same),  # not engaged
        ]
        result = command_divergence(ticks)
        self.assertEqual(result["engaged_ticks_with_commands"], 2)
        self.assertEqual(result["changed"], 1)
        self.assertEqual(result["changed_fraction"], 0.5)

    def test_coordinate_health(self) -> None:
        ticks = [
            tick(0.0, fix={"ready": True, "lost": False,
                           "used_cached_heading": False}),
            tick(100.0, fix={"ready": False, "lost": True,
                             "used_cached_heading": False}),
            tick(200.0, fix={"ready": True, "lost": False,
                             "used_cached_heading": True}),
            tick(300.0),  # no fix this tick
        ]
        health = coordinate_health(ticks)
        self.assertEqual(health["ticks_with_fix"], 3)
        self.assertAlmostEqual(health["ready_fraction"], 2.0 / 3.0)
        self.assertAlmostEqual(health["lost_fraction"], 1.0 / 3.0)
        self.assertAlmostEqual(health["cached_heading_fraction"], 1.0 / 3.0)


class AnalyzeSmokeTests(unittest.TestCase):
    def test_zero_detection_recording(self) -> None:
        ticks = [tick(index * 100.0) for index in range(5)]
        report = analyze(ticks, MANIFEST)
        self.assertEqual(report["tracks"]["count"], 0)
        self.assertEqual(report["dropouts"]["events"], 0)
        self.assertEqual(report["episodes"]["count"], 0)
        self.assertIsInstance(format_report(report, MANIFEST), str)

    def test_empty_detection_lists(self) -> None:
        ticks = [tick(index * 100.0, detections=[]) for index in range(5)]
        report = analyze(ticks, MANIFEST)
        self.assertEqual(report["detector_ticks"], 5)
        self.assertEqual(report["tracks"]["count"], 0)
        self.assertEqual(report["dropouts"]["events"], 0)

    def test_track_dataclass_properties(self) -> None:
        track = Track(identifier=0)
        track.entries = [(2, (0, 0, 1, 1)), (5, (0, 0, 1, 1))]
        self.assertEqual(track.first, 2)
        self.assertEqual(track.last, 5)
        self.assertEqual(track.span, 4)
        self.assertEqual(track.detection_rate, 0.5)


class HudTests(unittest.TestCase):
    def test_hud_on_fully_null_tick(self) -> None:
        lines = hud_lines(tick(1234.0))
        text = "\n".join(lines)
        self.assertIn("t=1234 ms", text)
        self.assertIn("detector: idle", text)
        self.assertIn("pos=-", text)
        self.assertIn("cmd: -", text)
        self.assertIn("avoidance: -", text)

    def test_hud_on_populated_tick(self) -> None:
        populated = tick(
            500.0,
            detections=[[10, 10, 20, 25, 0.9]],
            avoidance=avoidance(0.6, -12.0, engaged=True),
            command={"heading_error": 4.5, "distance_to_target": 33.0},
            fix={
                "ready": True,
                "lost": False,
                "used_cached_heading": True,
                "smoothed": {"x": 1.0, "y": 2.0, "h": 90.0},
            },
        )
        populated["status"] = "DRIVING | AVOIDING"
        populated["mission_state"] = "DRIVING"
        populated["leg_index"] = 1
        populated["leg"] = "loopylane -> waypoint beside mml-tunnel"
        populated["position"] = [1.0, 2.0]
        populated["heading"] = 90.0
        populated["keys"] = {"up": True, "left": False, "right": True}
        populated["cog_inference_ms"] = 8.4
        text = "\n".join(hud_lines(populated))
        self.assertIn("DRIVING | AVOIDING", text)
        self.assertIn("leg 1: loopylane", text)
        self.assertIn("smoothed=(1.0, 2.0, 90.0)", text)
        self.assertIn("READY", text)
        self.assertIn("CACHED-H", text)
        self.assertIn("err=+4.5 deg", text)
        self.assertIn("dist=33.0", text)
        self.assertIn("keys UP/./R", text)
        self.assertIn("detector: 1 tag(s) (8.4 ms)", text)
        self.assertIn("threat=0.60", text)
        self.assertIn("bias=-12.0", text)
        self.assertIn("ENGAGED", text)

    def test_render_tick_handles_null_fields_and_copies(self) -> None:
        frame = np.full((600, 800, 3), 120, np.uint8)
        image = render_tick(frame, tick(0.0), panel_roi_in_frame(MANIFEST))
        self.assertEqual(image.shape, frame.shape)
        # The source frame is untouched; annotation happens on a copy.
        self.assertTrue((frame == 120).all())
        self.assertFalse((image == 120).all())

    def test_render_tick_draws_the_gap_strip_from_recorded_keys(self) -> None:
        frame = np.full((600, 800, 3), 120, np.uint8)
        gap_tick = tick(0.0, detections=[])
        gap_tick["avoidance"] = avoidance(heading_bias=37.0, engaged=True)
        gap_tick["avoidance"]["gaps"] = [[-101.25, -31.25], [31.25, 101.25]]
        gap_tick["avoidance"]["target_bearing"] = 37.25
        image = render_tick(frame, gap_tick, panel_roi_in_frame(MANIFEST))
        # The strip's exact palette: free-gap green and blocked red both
        # present along the bottom band.
        band = image[-18:, :]
        self.assertTrue(np.all(band == (72, 168, 72), axis=2).any())
        self.assertTrue(np.all(band == (48, 48, 168), axis=2).any())

    def test_render_tick_skips_the_strip_on_pre_planner_recordings(self) -> None:
        frame = np.full((600, 800, 3), 120, np.uint8)
        legacy = tick(0.0, detections=[])
        legacy["avoidance"] = avoidance(heading_bias=-12.0, engaged=True)
        image = render_tick(frame, legacy, panel_roi_in_frame(MANIFEST))
        band = image[-18:, :]
        self.assertFalse(np.all(band == (72, 168, 72), axis=2).any())
        self.assertFalse(np.all(band == (48, 48, 168), axis=2).any())

    def test_render_tick_draws_ghost_threats_dashed(self) -> None:
        frame = np.full((600, 800, 3), 120, np.uint8)
        ghost_tick = tick(0.0, detections=[])
        ghost_tick["threats"] = [
            {
                "box": [300, 200, 380, 250],
                "threat": 0.4,
                "blocking": True,
                "ghost": True,
            }
        ]
        ghost_tick["avoidance"] = avoidance(
            total_threat=0.4, heading_bias=-35.0, engaged=True, blocked=True
        )
        image = render_tick(frame, ghost_tick, panel_roi_in_frame(MANIFEST))
        self.assertEqual(image.shape, frame.shape)
        # Dashed edges: along the ghost box's top edge some pixels are
        # painted and some are untouched (a solid rectangle would touch all).
        top_edge = image[200, 301:379]
        painted = (top_edge != 120).any(axis=1)
        self.assertTrue(painted.any())
        self.assertFalse(painted.all())


class ExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name) / "run"
        self.addCleanup(self._tmp.cleanup)
        clock = FakeClock()
        recorder = RunRecorder(
            self.directory,
            entry_point="navigate_street",
            argv=["navigate_street.py", "--record"],
            frame_fps=1000.0,
            graphs=["loopylane"],
            panel_roi=(411, 78, 537, 175),
            clock=clock,
        )
        frame = np.full((120, 160, 3), 90, np.uint8)
        for index in range(4):
            recorder.record_tick(
                frame=frame,
                status="DRIVING",
                fix=make_fix(),
                avoidance=(
                    make_avoidance(
                        [make_threat((40, 30, 60, 55))], heading_bias=-9.0
                    )
                    if index % 2
                    else None  # detector idle on even ticks
                ),
                command=make_command(),
                keys={"up": True, "left": False, "right": False},
            )
            clock.advance(0.1)
        recorder.close()
        from tools.replay_recording import load_manifest

        self.manifest = load_manifest(self.directory)
        self.ticks = load_telemetry(self.directory)

    def test_select_frame_ticks_windowing(self) -> None:
        names = [t["frame"] for t in self.ticks]
        selected = select_frame_ticks(self.ticks)
        self.assertEqual([t["frame"] for t in selected], names)
        t_values = [t["t_ms"] for t in self.ticks]
        window = select_frame_ticks(
            self.ticks,
            start_ms=t_values[1] - 1.0,
            end_ms=t_values[2] + 1.0,
        )
        self.assertEqual(
            [t["frame"] for t in window], [names[1], names[2]]
        )
        limited = select_frame_ticks(self.ticks, limit=1)
        self.assertEqual([t["frame"] for t in limited], [names[0]])

    def test_export_writes_annotated_copies_only(self) -> None:
        raw_bytes = {
            path.name: path.read_bytes()
            for path in self.directory.glob("rec_*.png")
        }
        self.assertEqual(len(raw_bytes), 4)
        result = run_export(self.directory, self.manifest, self.ticks)
        self.assertEqual(result, 0)
        annotated = self.directory / "annotated"
        self.assertEqual(
            sorted(path.name for path in annotated.glob("rec_*.png")),
            sorted(raw_bytes),
        )
        # Raw frames are byte-identical; annotated copies differ.
        for path in self.directory.glob("rec_*.png"):
            self.assertEqual(path.read_bytes(), raw_bytes[path.name])
        for path in annotated.glob("rec_*.png"):
            self.assertNotEqual(path.read_bytes(), raw_bytes[path.name])

    def test_export_appends_recorded_graph_without_top_hud(self) -> None:
        graph = {
            "nodes": [
                {"id": 1, "x": 0.0, "y": 0.0, "label": None},
                {"id": 2, "x": 40.0, "y": 0.0, "label": None},
            ],
            "edges": [{"start": 1, "end": 2, "distance": 40.0, "width": 20.0}],
        }
        manifest = dict(self.manifest)
        manifest["graph_snapshots"] = {"street": graph}
        ticks = [dict(self.ticks[0], graph_name="street", route_node_ids=[1, 2])]

        result = run_export(self.directory, manifest, ticks)

        self.assertEqual(result, 0)
        image = cv.imread(str(self.directory / "annotated" / ticks[0]["frame"]))
        self.assertEqual(image.shape[0], 120)
        self.assertGreater(image.shape[1], 160)
        # No HUD darkening across the top of the game-frame portion.
        self.assertTrue((image[0, :160] == 90).all())

    def test_export_window_selection(self) -> None:
        t_values = [t["t_ms"] for t in self.ticks]
        result = run_export(
            self.directory,
            self.manifest,
            self.ticks,
            start_ms=t_values[2],
            limit=1,
        )
        self.assertEqual(result, 0)
        annotated = sorted(
            path.name for path in (self.directory / "annotated").glob("*.png")
        )
        self.assertEqual(annotated, [self.ticks[2]["frame"]])

    def test_export_with_empty_selection(self) -> None:
        result = run_export(
            self.directory, self.manifest, self.ticks, start_ms=1e12
        )
        self.assertEqual(result, 1)
        self.assertFalse(
            list((self.directory / "annotated").glob("*.png"))
            if (self.directory / "annotated").exists()
            else []
        )


class EndToEndTests(unittest.TestCase):
    def test_recorded_run_flows_into_analyzer(self) -> None:
        """Recorder output is directly consumable by the analyzer."""
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "run"
            clock = FakeClock()
            recorder = RunRecorder(
                directory,
                entry_point="navigate_street",
                argv=["navigate_street.py", "--record"],
                frame_fps=1000.0,
                graphs=["loopylane"],
                panel_roi=(411, 78, 537, 175),
                clock=clock,
            )
            frame = np.full((600, 800, 3), 80, np.uint8)
            near_threat = make_threat((420, 150, 460, 170), threat=0.6)
            for index in range(4):
                dropout_tick = index == 2
                state = make_avoidance(
                    [] if dropout_tick else [near_threat],
                    heading_bias=0.0 if dropout_tick else -10.0,
                )
                recorder.record_tick(
                    frame=frame,
                    status="DRIVING",
                    fix=make_fix(),
                    avoidance=state,
                    command=make_command(),
                    command_unbiased=make_command(),
                    keys={"up": True, "left": False, "right": False},
                )
                clock.advance(0.033)
            recorder.close()

            from tools.replay_recording import load_manifest

            manifest = load_manifest(directory)
            ticks = load_telemetry(directory)
            self.assertEqual(len(ticks), 4)
            report = analyze(ticks, manifest)
            self.assertEqual(report["dropouts"]["events"], 1)
            self.assertEqual(report["dropouts"]["near_panel"], 1)
            self.assertGreaterEqual(report["wobble"]["engaged_ticks"], 1)


if __name__ == "__main__":
    unittest.main()
