"""Tests for watch_sheets.py, the watch-tier sheet builder.

Synthetic recordings in a temp directory, as in test_watch_incident: small
generated frames, a few dozen ticks, no game and no CUDA.

Several of these are regressions for bugs the first real run of the tool
exposed, and they are marked as such — the triage rules are the whole value
of this module and each one was wrong in a way only a real recording showed.
"""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import cv2 as cv
import numpy as np

import tools.watch_sheets as live

FRAME_SIZE = (64, 48)


def _tick(
    t_ms: float,
    *,
    frame: str | None = None,
    state: str = "DRIVING",
    position=(0.0, 0.0),
    ready: bool = True,
    keys=(True, False, False),
    zone: str = "loopylane",
    battle: bool = False,
) -> dict:
    up, left, right = keys
    return {
        "t_ms": float(t_ms),
        "frame": frame,
        "mission_state": state,
        "status": f"LEG 1/1 x | {state}",
        "position": list(position) if position is not None else None,
        "heading": 90.0,
        "graph_name": zone,
        "current_area": {"graph": zone, "name": zone},
        "keys": {"up": up, "left": left, "right": right},
        "battle": battle,
        "fix": {"ready": ready, "lost": not ready},
        "detections": None,
        "threats": None,
        "avoidance": None,
        "loop_ms": 20.0,
    }


def _write_frame(path: Path, value: int = 120) -> None:
    image = np.full((FRAME_SIZE[1], FRAME_SIZE[0], 3), value, dtype=np.uint8)
    # Give it some edges so classify_scene calls it world, not void.
    image[::4, :] = 255
    image[:, ::4] = 0
    cv.imwrite(str(path), image)


def _write_manifest(directory: Path) -> None:
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "entry_point": "navigate_mission",
                "frame_size": list(FRAME_SIZE),
                "coordinate_frame_size": [800, 600],
            }
        ),
        encoding="utf-8",
    )


def build_recording(
    directory: Path,
    *,
    seconds: float = 72.0,
    hz: float = 10.0,
    frame_every_s: float = 1.0,
    tick_fn=None,
) -> Path:
    """A run of `seconds` at `hz`, with a frame on disk every second."""
    directory.mkdir(parents=True, exist_ok=True)
    _write_manifest(directory)
    ticks = []
    count = int(seconds * hz)
    step_ms = 1000.0 / hz
    next_frame_ms = 0.0
    for index in range(count):
        t_ms = 1000.0 + index * step_ms
        name = None
        if (t_ms - 1000.0) >= next_frame_ms:
            name = f"rec_{int(t_ms)}.jpg"
            _write_frame(directory / name)
            next_frame_ms += frame_every_s * 1000.0
        tick = (
            tick_fn(t_ms, index, name)
            if tick_fn
            else _tick(t_ms, frame=name, position=(index * 0.5, 0.0))
        )
        ticks.append(tick)
    (directory / "telemetry.jsonl").write_text(
        "\n".join(json.dumps(tick) for tick in ticks) + "\n", encoding="utf-8"
    )
    return directory


class Case(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="watchlive-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)


class PlanTests(Case):
    def test_complete_only_withholds_the_partial_tail(self) -> None:
        ticks = [_tick(1000.0 + i * 100) for i in range(int(50 * 10))]
        full = live.plan_windows(ticks, window_s=36.0, complete_only=False)
        complete = live.plan_windows(ticks, window_s=36.0, complete_only=True)
        # 50 s of run: one complete 36 s window, and a 14 s tail.
        self.assertEqual(len(complete), 1)
        self.assertEqual(len(full), 2)

    def test_windows_are_contiguous_and_start_at_the_first_tick(self) -> None:
        ticks = [_tick(5000.0 + i * 100) for i in range(int(80 * 10))]
        windows = live.plan_windows(ticks, window_s=36.0, complete_only=True)
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0][1], 5000.0)
        self.assertEqual(windows[0][2], windows[1][1])

    def test_no_ticks_is_no_windows(self) -> None:
        self.assertEqual(live.plan_windows([], window_s=36.0, complete_only=True), [])


class SampleTests(Case):
    def test_samples_by_time_not_by_frame_count(self) -> None:
        """The pinned-burst trap: 30 frames in one second, then 1 fps.

        Taking the first N frames would return a sheet spanning one second
        of a thirty-six second window.
        """
        frames = [_tick(1000.0 + i * 33, frame=f"a{i}.jpg") for i in range(30)]
        frames += [
            _tick(3000.0 + i * 1000, frame=f"b{i}.jpg") for i in range(30)
        ]
        picked = live.sample_by_time(frames, 1000.0, 37000.0, 36)
        span = float(picked[-1]["t_ms"]) - float(picked[0]["t_ms"])
        self.assertGreater(span, 25_000.0)
        # And the burst does not dominate: at most a couple of its frames.
        burst = [p for p in picked if p["frame"].startswith("a")]
        self.assertLessEqual(len(burst), 3)

    def test_duplicates_collapse_when_the_window_is_sparse(self) -> None:
        frames = [_tick(1000.0, frame="a.jpg"), _tick(2000.0, frame="b.jpg")]
        picked = live.sample_by_time(frames, 1000.0, 37000.0, 36)
        self.assertEqual([p["frame"] for p in picked], ["a.jpg", "b.jpg"])

    def test_empty_window_yields_nothing(self) -> None:
        frames = [_tick(1000.0, frame="a.jpg")]
        self.assertEqual(live.sample_by_time(frames, 50_000.0, 60_000.0, 36), [])

    def test_cells_come_back_in_time_order(self) -> None:
        frames = [_tick(1000.0 + i * 500, frame=f"f{i}.jpg") for i in range(40)]
        picked = live.sample_by_time(frames, 1000.0, 21_000.0, 12)
        times = [float(p["t_ms"]) for p in picked]
        self.assertEqual(times, sorted(times))


class MovementTests(Case):
    def test_gross_and_net_separate_churn_from_travel(self) -> None:
        there = [_tick(1000.0 + i * 100, position=(i, 0.0)) for i in range(11)]
        back = [
            _tick(2100.0 + i * 100, position=(10 - i, 0.0)) for i in range(11)
        ]
        gross, net, _ = live.movement(there + back)
        self.assertAlmostEqual(gross, 20.0, places=3)
        self.assertAlmostEqual(net, 0.0, places=3)

    def test_a_teleport_is_not_walking(self) -> None:
        ticks = [
            _tick(1000.0, position=(0.0, 0.0)),
            _tick(1100.0, position=(500.0, 0.0)),
        ]
        gross, net, _ = live.movement(ticks)
        self.assertEqual(gross, 0.0)
        self.assertAlmostEqual(net, 500.0)

    def test_a_zone_change_is_not_walking(self) -> None:
        ticks = [
            _tick(1000.0, position=(0.0, 0.0), zone="ttc"),
            _tick(1100.0, position=(5.0, 0.0), zone="loopylane"),
        ]
        gross, _net, _ = live.movement(ticks)
        self.assertEqual(gross, 0.0)

    def test_a_long_gap_is_not_walking(self) -> None:
        ticks = [
            _tick(1000.0, position=(0.0, 0.0)),
            _tick(1000.0 + live.MAX_STEP_S * 1000.0 + 500, position=(5.0, 0.0)),
        ]
        gross, _net, _ = live.movement(ticks)
        self.assertEqual(gross, 0.0)

    def test_movement_with_no_keys_is_counted_separately(self) -> None:
        ticks = [
            _tick(1000.0 + i * 100, position=(i, 0.0), keys=(False, False, False))
            for i in range(6)
        ]
        gross, _net, no_key = live.movement(ticks)
        self.assertAlmostEqual(gross, 5.0)
        self.assertAlmostEqual(no_key, 5.0)

    def test_a_missing_pose_breaks_the_chain_rather_than_bridging_it(self) -> None:
        ticks = [
            _tick(1000.0, position=(0.0, 0.0)),
            _tick(1100.0, position=None),
            _tick(1200.0, position=(3.0, 0.0)),
        ]
        gross, _net, _ = live.movement(ticks)
        self.assertEqual(gross, 0.0)


class TriageTests(Case):
    def _triage(self, ticks, cells=(), window_s=36.0):
        directory = self.root / "r"
        directory.mkdir(parents=True, exist_ok=True)
        return live.triage(directory, ticks, list(cells), window_s=window_s)

    def test_lost_is_read_off_the_fix_not_the_position_field(self) -> None:
        """REGRESSION. The recorder carries the last known pose forward.

        Measured on recordings/20260810-171254-flight: through the whole
        Public Parties stall every tick still carries a position and not one
        of them carries a coordinate read. Counting "is there a position"
        reported those windows as perfectly healthy.
        """
        ticks = [
            _tick(1000.0 + i * 100, position=(7.0, 7.0), ready=False)
            for i in range(50)
        ]
        signals = self._triage(ticks)
        self.assertEqual(signals["lost_fraction"], 1.0)
        self.assertTrue(
            any("no coordinate read" in flag for flag in signals["flags"])
        )

    def test_a_fight_does_not_flag_for_losing_the_panel(self) -> None:
        """A battle IS a coordinate loss — the camera parks the bubble.

        Without this every fight flags, and a policy that judges flagged
        windows immediately would spend a model call on each one.
        """
        ticks = [
            _tick(1000.0 + i * 100, state="BATTLE", position=(7.0, 7.0),
                  ready=False, keys=(False, False, False), battle=True)
            for i in range(50)
        ]
        signals = self._triage(ticks)
        self.assertEqual(signals["lost_fraction"], 1.0)
        self.assertFalse(
            any("no coordinate read" in flag for flag in signals["flags"]),
            signals["flags"],
        )

    def test_a_reset_still_flags_for_losing_the_panel(self) -> None:
        """The exemption is BATTLE only: a blind RESET is the party-board
        shape this whole tier exists to catch."""
        ticks = [
            _tick(1000.0 + i * 100, state="RESET", position=(7.0, 7.0),
                  ready=False, keys=(False, False, False))
            for i in range(50)
        ]
        signals = self._triage(ticks)
        self.assertTrue(
            any("no coordinate read" in flag for flag in signals["flags"])
        )

    def test_keys_held_and_nothing_moves_is_flagged(self) -> None:
        """REGRESSION. The signature of a wedge AND of a blocking panel.

        Neither has any other machine-visible tell: the pose is frozen, the
        state says DRIVING, and only a look says which it is.
        """
        ticks = [
            _tick(1000.0 + i * 100, position=(3.0, 3.0), keys=(True, False, False))
            for i in range(50)
        ]
        signals = self._triage(ticks)
        self.assertTrue(
            any("keys held" in flag for flag in signals["flags"]),
            signals["flags"],
        )

    def test_a_parked_window_is_not_a_keys_held_window(self) -> None:
        ticks = [
            _tick(1000.0 + i * 100, state="IDLE", position=(3.0, 3.0),
                  keys=(False, False, False))
            for i in range(50)
        ]
        signals = self._triage(ticks)
        self.assertTrue(signals["parked"])
        self.assertFalse(any("keys held" in f for f in signals["flags"]))

    def test_churn_needs_distance_walked_and_no_net_progress(self) -> None:
        out = [_tick(1000.0 + i * 100, position=(i, 0.0)) for i in range(21)]
        back = [_tick(3100.0 + i * 100, position=(20 - i, 0.0)) for i in range(21)]
        signals = self._triage(out + back)
        self.assertTrue(any("churn" in flag for flag in signals["flags"]))

    def test_honest_travel_raises_no_flag(self) -> None:
        ticks = [_tick(1000.0 + i * 100, position=(i * 2.0, 0.0)) for i in range(60)]
        signals = self._triage(ticks)
        self.assertEqual(signals["flags"], [])

    def test_states_and_zones_are_recorded_in_order_of_appearance(self) -> None:
        ticks = [
            _tick(1000.0, state="IDLE", zone="ttc"),
            _tick(1100.0, state="DRIVING", zone="ttc"),
            _tick(1200.0, state="DRIVING", zone="loopylane"),
        ]
        signals = self._triage(ticks)
        self.assertEqual(signals["states"], ["IDLE", "DRIVING"])
        self.assertEqual(signals["zones"], ["ttc", "loopylane"])


class SceneGraceTests(Case):
    """A transition RAISES the bar for a dark window; it does not remove it.

    REGRESSION: run B's tunnel crossing sat black for 27 of 36 seconds
    inside a TRANSITION and then failed the mission. A state-keyed exemption
    swallowed it whole.
    """

    def _with_black(self, state: str, black_cells: int):
        directory = self.root / f"r-{state}-{black_cells}"
        directory.mkdir(parents=True, exist_ok=True)
        cells = []
        for index in range(36):
            name = f"f{index}.jpg"
            image = np.zeros((FRAME_SIZE[1], FRAME_SIZE[0], 3), np.uint8)
            if index >= black_cells:
                image[:, :] = 120
                image[::4, :] = 255
                image[:, ::4] = 0
            cv.imwrite(str(directory / name), image)
            cells.append(_tick(1000.0 + index * 1000, frame=name, state=state))
        return live.triage(directory, cells, cells, window_s=36.0)

    def test_a_short_dark_run_is_flagged_when_nothing_explains_it(self) -> None:
        signals = self._with_black("DRIVING", 6)
        self.assertTrue(any("scene black" in f for f in signals["flags"]))

    def test_a_transition_excuses_a_short_dark_run(self) -> None:
        signals = self._with_black("TRANSITION", 6)
        self.assertFalse(any("scene black" in f for f in signals["flags"]))

    def test_a_transition_does_not_excuse_a_long_one(self) -> None:
        signals = self._with_black("TRANSITION", 27)
        self.assertTrue(any("scene black" in f for f in signals["flags"]))


class CaptionTests(Case):
    def test_pose_and_keys_are_spelled_out(self) -> None:
        text = live.caption(
            _tick(5000.0, position=(12.4, -7.8), keys=(True, True, False)), 1000.0
        )
        self.assertIn("+4s", text)
        self.assertIn("UL", text)
        self.assertIn("(12,-8)", text)

    def test_a_blind_tick_says_lost(self) -> None:
        text = live.caption(_tick(2000.0, position=None), 1000.0)
        self.assertIn("LOST", text)

    def test_no_keys_renders_a_dash_not_an_empty_gap(self) -> None:
        text = live.caption(
            _tick(2000.0, keys=(False, False, False), position=(0.0, 0.0)), 1000.0
        )
        self.assertIn(" - ", text)

    def test_long_state_names_are_abbreviated_to_fit_a_cell(self) -> None:
        text = live.caption(
            _tick(2000.0, state="RECOVER STUCK", position=(0.0, 0.0)), 1000.0
        )
        self.assertIn("REC-STUCK", text)


class HeaderTests(Case):
    def _record(self, **kwargs):
        base = dict(
            index=3, start_ms=0.0, end_ms=36_000.0, start_rel_s=108.0,
            end_rel_s=144.0, sheet="w003.jpg", frames=36,
            states=["DONE"], zones=["daisygardens"],
        )
        base.update(kwargs)
        return live.WindowRecord(**base)

    def test_a_parked_run_is_named_even_for_a_single_window(self) -> None:
        header = live.header_for(
            self._record(parked=True, parked_windows=1),
            window_s=36.0, run_name="r",
        )
        self.assertIn("PARKED 36s (1 window)", header)

    def test_a_long_parked_run_reports_its_whole_length(self) -> None:
        header = live.header_for(
            self._record(parked=True, parked_windows=4),
            window_s=36.0, run_name="r",
        )
        self.assertIn("PARKED 144s (4 windows)", header)

    def test_flags_ride_on_the_header(self) -> None:
        header = live.header_for(
            self._record(flags=["churn in place (90u walked, 1u net)"]),
            window_s=36.0, run_name="r",
        )
        self.assertIn("!!", header)
        self.assertIn("churn in place", header)


class BuildTests(Case):
    def test_sheets_and_manifest_are_written(self) -> None:
        directory = build_recording(self.root / "run", seconds=72.0)
        out, records = live.build(directory, out_dir=self.root / "out")
        self.assertEqual(len(records), 2)
        self.assertTrue((out / "w000.jpg").is_file())
        self.assertTrue((out / "w001.jpg").is_file())
        data = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data["windows"]), 2)
        self.assertEqual(data["recording"], "run")

    def test_the_sheet_holds_its_token_budget(self) -> None:
        """A sheet past ~1.15 MP is downscaled anyway; past that it is waste."""
        directory = build_recording(self.root / "run", seconds=36.0)
        out, _ = live.build(directory, out_dir=self.root / "out")
        image = cv.imread(str(out / "w000.jpg"))
        height, width = image.shape[:2]
        self.assertLess(width * height, 1_600_000)

    def test_nothing_is_written_outside_the_output_directory(self) -> None:
        directory = build_recording(self.root / "run", seconds=36.0)
        before = {p.name for p in directory.iterdir()}
        live.build(directory, out_dir=self.root / "out")
        self.assertEqual({p.name for p in directory.iterdir()}, before)

    def test_default_output_lands_under_the_recording_watch_dir(self) -> None:
        directory = build_recording(self.root / "run", seconds=36.0)
        out, _ = live.build(directory)
        self.assertEqual(out, directory / "watch" / "live")

    def test_rerunning_merges_rather_than_truncating_the_manifest(self) -> None:
        directory = build_recording(self.root / "run", seconds=108.0)
        out, _ = live.build(directory, out_dir=self.root / "out")
        first = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(first["windows"]), 3)
        # A follow-style pass that only renders the last window must not
        # drop the rows for the ones before it.
        live.build(directory, out_dir=self.root / "out", start_index=2)
        second = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(second["windows"]), 3)
        self.assertEqual(
            [w["index"] for w in second["windows"]], [0, 1, 2]
        )

    def test_start_index_skips_rendering_the_windows_already_done(self) -> None:
        directory = build_recording(self.root / "run", seconds=108.0)
        out = self.root / "out"
        live.build(directory, out_dir=out, start_index=2)
        self.assertFalse((out / "w000.jpg").is_file())
        self.assertTrue((out / "w002.jpg").is_file())

    def test_a_window_with_no_frames_says_so_instead_of_rendering_grey(self) -> None:
        def sparse(t_ms, index, name):
            # Frames only in the first window.
            keep = name if t_ms < 1000.0 + 36_000.0 else None
            return _tick(t_ms, frame=keep, position=(index * 0.5, 0.0))

        directory = build_recording(
            self.root / "run", seconds=72.0, tick_fn=sparse
        )
        out, records = live.build(directory, out_dir=self.root / "out")
        second = [r for r in records if r.index == 1][0]
        self.assertEqual(second.frames, 0)
        self.assertFalse((out / "w001.jpg").is_file())
        self.assertTrue(any("no frames" in f for f in second.flags))

    def test_an_empty_recording_is_not_an_error(self) -> None:
        directory = self.root / "empty"
        directory.mkdir(parents=True)
        _write_manifest(directory)
        (directory / "telemetry.jsonl").write_text("", encoding="utf-8")
        out, records = live.build(directory, out_dir=self.root / "out")
        self.assertEqual(records, [])

    def test_the_parked_run_counts_windows_before_start_index(self) -> None:
        """A --follow pass must not restart the parked count every poll."""
        def parked(t_ms, index, name):
            return _tick(
                t_ms, frame=name, state="DONE", position=(1.0, 1.0),
                keys=(False, False, False),
            )

        directory = build_recording(
            self.root / "run", seconds=108.0, tick_fn=parked
        )
        _out, records = live.build(
            directory, out_dir=self.root / "out", start_index=2
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].parked_windows, 3)


class NewestRecordingTests(Case):
    """REGRESSION for the first live run: the supervisor restarts the bot on
    a client drop and each restart opens a NEW recording, so a --follow
    session pointed at one directory silently tails a run that stopped
    growing. A dead sidecar looks exactly like a quiet run."""

    def _rec(self, name: str, *, mtime: float | None = None, telemetry=True):
        directory = self.root / name
        directory.mkdir(parents=True, exist_ok=True)
        if telemetry:
            path = directory / "telemetry.jsonl"
            path.write_text("{}\n", encoding="utf-8")
            if mtime is not None:
                import os

                os.utime(path, (mtime, mtime))
        return directory

    def test_picks_the_recording_being_written_to(self) -> None:
        self._rec("a", mtime=1000.0)
        newest = self._rec("b", mtime=9000.0)
        self._rec("c", mtime=5000.0)
        self.assertEqual(live.newest_recording(self.root), newest)

    def test_a_directory_with_no_telemetry_yet_is_skipped(self) -> None:
        """The recorder makes the folder a moment before its first write."""
        real = self._rec("has-telemetry", mtime=1000.0)
        self._rec("just-created", telemetry=False)
        self.assertEqual(live.newest_recording(self.root), real)

    def test_the_name_is_not_used_as_a_clock(self) -> None:
        """The recorder's stamp and the supervisor's log clock ran an hour
        apart on 2026-08-11, so a directory name is not a wall clock."""
        self._rec("20260811-235959-flight", mtime=1000.0)
        newest = self._rec("20260811-000001-flight", mtime=9000.0)
        self.assertEqual(live.newest_recording(self.root), newest)

    def test_an_empty_or_missing_root_is_none_not_a_raise(self) -> None:
        self.assertIsNone(live.newest_recording(self.root / "nope"))
        (self.root / "empty").mkdir()
        self.assertIsNone(live.newest_recording(self.root / "empty"))

    def test_files_beside_the_recordings_are_ignored(self) -> None:
        real = self._rec("a", mtime=1000.0)
        (self.root / "notes.txt").write_text("x", encoding="utf-8")
        self.assertEqual(live.newest_recording(self.root), real)


class CliTests(Case):
    def test_latest_builds_the_newest_recording(self) -> None:
        old = build_recording(self.root / "old", seconds=36.0)
        new = build_recording(self.root / "new", seconds=36.0)
        import os

        os.utime(old / "telemetry.jsonl", (1000.0, 1000.0))
        os.utime(new / "telemetry.jsonl", (9000.0, 9000.0))
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = live.main([str(self.root), "--latest"])
        self.assertEqual(code, 0)
        self.assertIn("newest recording: new", buffer.getvalue())
        self.assertTrue((new / "watch" / "live" / "w000.jpg").is_file())
        self.assertFalse((old / "watch" / "live").exists())

    def test_latest_refuses_an_out_dir(self) -> None:
        build_recording(self.root / "r", seconds=36.0)
        with self.assertRaises(SystemExit):
            live.main([str(self.root), "--latest", "--out", str(self.root / "o")])

    def test_latest_with_no_recordings_is_a_clean_error(self) -> None:
        (self.root / "empty").mkdir()
        with self.assertRaises(SystemExit):
            live.main([str(self.root / "empty"), "--latest"])

    def test_a_directory_that_is_not_a_recording_is_a_clean_error(self) -> None:
        (self.root / "notarun").mkdir()
        with self.assertRaises(SystemExit):
            live.main([str(self.root / "notarun")])

    def test_the_cli_reports_flagged_windows(self) -> None:
        def wedged(t_ms, index, name):
            return _tick(t_ms, frame=name, position=(2.0, 2.0), ready=False)

        directory = build_recording(
            self.root / "run", seconds=36.0, tick_fn=wedged
        )
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = live.main([str(directory), "--out", str(self.root / "out")])
        self.assertEqual(code, 0)
        text = buffer.getvalue()
        self.assertIn("1 window(s)", text)
        self.assertIn("!!", text)

    def test_a_missing_recording_is_a_clean_error(self) -> None:
        with self.assertRaises(SystemExit):
            live.main([str(self.root / "nope")])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
