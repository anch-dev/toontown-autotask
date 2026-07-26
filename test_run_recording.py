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

from cog_avoidance import AvoidanceState, DetectionThreat
from navigation import ControlCommand
from replay_recording import (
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
    rectangles_touch,
    render_tick,
    run_export,
    select_frame_ticks,
    threat_episodes,
    wobble_metrics,
)
from street_runtime import (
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
            },
        )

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
        from replay_recording import load_manifest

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

            from replay_recording import load_manifest

            manifest = load_manifest(directory)
            ticks = load_telemetry(directory)
            self.assertEqual(len(ticks), 4)
            report = analyze(ticks, manifest)
            self.assertEqual(report["dropouts"]["events"], 1)
            self.assertEqual(report["dropouts"]["near_panel"], 1)
            self.assertGreaterEqual(report["wobble"]["engaged_ticks"], 1)


if __name__ == "__main__":
    unittest.main()
