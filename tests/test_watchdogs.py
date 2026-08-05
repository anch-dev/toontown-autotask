"""Tests for the three watchdogs (watchdogs.py) and their RESET wiring.

Synthetic TickSnapshots only -- fake frames, positions, times, and a fake laff
reader -- so nothing here needs the game, a GPU, or cv2.  Mirrors
test_door_recovery's snapshot-driven style.  The end-to-end case drives a real
MissionRunner through LOW_LAFF -> RECOVER_LAFF -> RESET -> IDLE with a fake
reset handler and no laff handler registered (the default stub escalates, which
is the pre-FM-34 behaviour; laff_recovery's own waiting is tested in
test_laff_recovery).
"""

from __future__ import annotations

import types
import unittest

from ttbot.mission.mission_contracts import (
    ACQUIRING,
    ANOMALY_TARGET_STATE,
    DRIVING,
    RECOVER_LAFF,
    RECOVER_STUCK,
    RESET,
    TRANSITION,
    AnomalyKind,
    BaseStateHandler,
    HandlerResult,
    TickSnapshot,
)
from ttbot.recovery.watchdogs import CoordsLostDetector, LowLaffDetector, StallDetector


def snap(
    now: float,
    *,
    state: str = DRIVING,
    position=(0.0, 0.0),
    heading: float | None = 0.0,
    coordinates_ready: bool = True,
    black_screen: bool = False,
    frame=None,
    dead_reckoned: bool = False,
    leg_index: int = 0,
) -> TickSnapshot:
    return TickSnapshot(
        now=now,
        state=state,
        leg_index=leg_index,
        leg_description="leg",
        frame=frame,
        position=position,
        heading=heading,
        coordinates_ready=coordinates_ready,
        black_screen=black_screen,
        dead_reckoned=dead_reckoned,
    )


def _reading(current, maximum=20):
    return types.SimpleNamespace(current=current, maximum=maximum)


# ---------------------------------------------------------------------------
# StallDetector
# ---------------------------------------------------------------------------

class StallDetectorTests(unittest.TestCase):
    def _run(self, det, positions, *, start=0.0, step=1.0):
        """Feed one locked DRIVING sample per step; return first event."""
        first = None
        t = start
        for pos in positions:
            ev = det.check(snap(t, position=pos))
            if ev is not None and first is None:
                first = ev
            t += step
        return first

    def test_soft_stall_fires_when_static(self) -> None:
        det = StallDetector(hard_window_s=1000.0)   # isolate the soft path
        # 20s parked in one spot: soft window (15s) fills with no movement.
        ev = self._run(det, [(0.0, 0.0)] * 21)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.kind, AnomalyKind.STALLED)
        self.assertEqual(ev.data["stall"], "soft")

    def test_progress_prevents_stall(self) -> None:
        det = StallDetector()
        # Move 2 units/s: well over min_progress over any window.
        positions = [(2.0 * i, 0.0) for i in range(30)]
        self.assertIsNone(self._run(det, positions))

    def test_soft_suppressed_when_manoeuvring(self) -> None:
        # Oscillate: large positional spread, ~zero net -> "engaged" proxy.
        det = StallDetector(hard_window_s=1000.0)
        positions = [(0.0, 0.0) if i % 2 == 0 else (8.0, 0.0) for i in range(41)]
        self.assertIsNone(self._run(det, positions),
                          "soft stall must be suppressed while manoeuvring")

    def test_hard_stall_fires_regardless_of_cause(self) -> None:
        # Same manoeuvring, but the hard window (45s) fires regardless.
        det = StallDetector(soft_window_s=1000.0, hard_window_s=45.0)
        positions = [(0.0, 0.0) if i % 2 == 0 else (8.0, 0.0) for i in range(50)]
        ev = self._run(det, positions)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.data["stall"], "hard")

    def test_hard_stall_survives_a_cog_hunt_shuttle_turnaround(self) -> None:
        """FM-29: half a shuttle cycle ends where it began, 45s and 900 units on.

        The reported symptom, exactly: "hard stall: 2.2 units moved in 45s".
        A cog hunt walks the length of a street and back forever, so any window
        straddling a turnaround has ~zero net displacement over a very healthy
        leg. Driven here on ONE leg index so the spread escape is what has to
        carry it -- the leg-change re-base is tested separately.
        """
        det = StallDetector()
        # 22s out to +450 units, turn, 23s back: endpoints ~2 units apart.
        out = [(20.0 * i, 0.0) for i in range(23)]
        back = [(440.0 - 20.0 * i, 0.0) for i in range(23)]
        self.assertIsNone(self._run(det, out + back),
                          "a street traverse and its return is not a stall")

    def test_hard_stall_still_fires_on_a_cog_standoff(self) -> None:
        """The spread escape must not swallow the case it was carved out of.

        A toon genuinely trapped against a cog shuffles inside a few units;
        that is far below ``hard_spread_units`` and still a failed run.
        """
        det = StallDetector(soft_window_s=1000.0)
        positions = [(0.0, 0.0) if i % 2 == 0 else (8.0, 0.0) for i in range(50)]
        ev = self._run(det, positions)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.data["stall"], "hard")

    def test_leg_change_rebases_the_tracker(self) -> None:
        """Arriving at a leg's target is the mission advancing, by definition."""
        det = StallDetector(hard_window_s=1000.0)
        for t in range(14):
            det.check(snap(float(t), position=(0.0, 0.0), leg_index=0))
        # The leg advances: pre-arrival samples are a finished journey's.
        self.assertIsNone(det.check(snap(14.0, position=(0.0, 0.0),
                                         leg_index=1)))
        self.assertEqual(len(det._samples), 1)
        # Two more still samples cannot refill a 15s window on their own.
        self.assertIsNone(det.check(snap(15.0, position=(0.0, 0.0),
                                         leg_index=1)))
        self.assertIsNone(det.check(snap(16.0, position=(0.0, 0.0),
                                         leg_index=1)))

    def test_one_fire_then_rearm_on_progress(self) -> None:
        det = StallDetector(hard_window_s=1000.0)
        # Park -> fires once.
        events = []
        t = 0.0
        for _ in range(20):
            ev = det.check(snap(t, position=(0.0, 0.0)))
            if ev:
                events.append((t, ev))
            t += 1.0
        self.assertEqual(len(events), 1, "must fire at most once per episode")
        # Move away (progress) -> re-arm.
        for _ in range(20):
            det.check(snap(t, position=(5.0 * (t - 19.0), 0.0)))
            t += 1.0
        # Park again -> a fresh episode fires again.
        refired = None
        for _ in range(20):
            ev = det.check(snap(t, position=(999.0, 0.0)))
            if ev and refired is None:
                refired = ev
            t += 1.0
        self.assertIsNotNone(refired)

    def test_dead_reckoned_progress_does_not_rearm_the_detector(self) -> None:
        """A wedged toon reckons forward at 20 units/s; that is not progress.

        The bridge reports ``coordinates_ready`` so the run keeps driving, so
        without the explicit flag these phantom samples would look like the
        clean headway that re-arms a fired stall -- forever.
        """
        det = StallDetector(hard_window_s=1000.0)
        t = 0.0
        for _ in range(20):
            det.check(snap(t, position=(0.0, 0.0)))
            t += 1.0
        self.assertTrue(det._fired)
        for step in range(20):
            det.check(snap(t, position=(20.0 * step, 0.0), dead_reckoned=True))
            t += 1.0
        # Reckoned samples are dropped, so the tracker is empty rather than
        # holding 400 units of imaginary headway.
        self.assertEqual(len(det._samples), 0)

    def test_coord_loss_resets_tracker(self) -> None:
        det = StallDetector(hard_window_s=1000.0)
        # Build up 14s of stillness (not yet full soft window)...
        t = 0.0
        for _ in range(14):
            self.assertIsNone(det.check(snap(t, position=(0.0, 0.0))))
            t += 1.0
        # ...a coordinate loss resets it, so the clock restarts.
        self.assertIsNone(det.check(snap(t, position=None,
                                         coordinates_ready=False)))
        t += 1.0
        # Only 2 more still samples: nowhere near a full window -> no fire.
        self.assertIsNone(det.check(snap(t, position=(0.0, 0.0))))
        self.assertIsNone(det.check(snap(t + 1.0, position=(0.0, 0.0))))

    def test_non_driving_resets(self) -> None:
        det = StallDetector(hard_window_s=1000.0)
        for t in range(14):
            det.check(snap(float(t), position=(0.0, 0.0)))
        self.assertIsNone(det.check(snap(14.0, state=ACQUIRING)))
        # Window cleared: two more samples cannot fill a 15s window.
        self.assertIsNone(det.check(snap(15.0, position=(0.0, 0.0))))

    def test_blocking_handler_gap_rebases_samples(self) -> None:
        # FM-12: the detector is only polled in DRIVING, so a blocking battle
        # between two DRIVING ticks is invisible to it (no state-change reset),
        # yet the wall-clock jumps. A toon parked against a cog just before the
        # fight leaves a stationary sample window; if the fight lasts less than
        # the hard window that stale window survives the eviction, and on resume
        # its ~zero net trips a stall the instant the loop moves -- even though
        # the toon then drives off cleanly. The gap re-base drops those samples.
        det = StallDetector(hard_window_s=45.0, soft_window_s=15.0)
        # Parked against the cog for 15s before the fight confirms.
        for t in range(15):
            self.assertIsNone(det.check(snap(float(t), position=(0.0, 0.0))))
        # ...a ~20s blocking battle passes with no polls (gap 6s from the last
        # poll at t=14), then the leg resumes and the toon drives cleanly away.
        events = []
        for i in range(40):
            ev = det.check(snap(20.0 + i, position=(2.0 * i, 0.0)))
            if ev is not None:
                events.append((20.0 + i, ev))
        # With the re-base the stale parked window is gone, so honest post-
        # resume driving never trips a stall. (Without it, the soft stall would
        # fire on the very first resume tick against the stationary history.)
        self.assertEqual(events, [], f"spurious stall on resume: {events}")


# ---------------------------------------------------------------------------
# CoordsLostDetector
# ---------------------------------------------------------------------------

class CoordsLostDetectorTests(unittest.TestCase):
    def _lost(self, t):
        return snap(t, position=None, coordinates_ready=False)

    def test_fires_after_timeout(self) -> None:
        det = CoordsLostDetector(lost_timeout_s=10.0)
        first = None
        for t in range(0, 13):
            ev = det.check(self._lost(float(t)))
            if ev and first is None:
                first = (t, ev)
        self.assertIsNotNone(first)
        self.assertEqual(first[1].kind, AnomalyKind.COORDS_LOST)
        self.assertGreaterEqual(first[0], 10)

    def test_black_screen_does_not_count(self) -> None:
        det = CoordsLostDetector(lost_timeout_s=10.0)
        for t in range(0, 30):
            ev = det.check(snap(float(t), position=None,
                                coordinates_ready=False, black_screen=True))
            self.assertIsNone(ev)

    def test_lock_present_no_fire(self) -> None:
        det = CoordsLostDetector(lost_timeout_s=10.0)
        for t in range(0, 30):
            self.assertIsNone(det.check(snap(float(t))))

    def test_one_fire_then_rearm(self) -> None:
        det = CoordsLostDetector(lost_timeout_s=10.0)
        fires = 0
        for t in range(0, 20):
            if det.check(self._lost(float(t))):
                fires += 1
        self.assertEqual(fires, 1)
        # Lock returns -> re-arm; a fresh loss fires again.
        self.assertIsNone(det.check(snap(20.0)))
        refire = None
        for t in range(21, 40):
            ev = det.check(self._lost(float(t)))
            if ev and refire is None:
                refire = ev
        self.assertIsNotNone(refire)

    def test_non_driving_resets(self) -> None:
        det = CoordsLostDetector(lost_timeout_s=10.0)
        for t in range(0, 9):
            det.check(self._lost(float(t)))
        # A TRANSITION tick (handler/blackout family) resets the clock.
        self.assertIsNone(det.check(snap(9.0, state=TRANSITION,
                                         position=None,
                                         coordinates_ready=False)))
        # Back to DRIVING lost: needs a fresh full timeout.
        self.assertIsNone(det.check(self._lost(10.0)))

    def test_blocking_handler_gap_rebases_clock(self) -> None:
        # FM-12: the lock is lost at battle entry (that IS the battle signal),
        # so ``_lost_since`` is armed just before a 60s+ blocking fight the
        # detector never polls through. If the first resume tick is still
        # momentarily lost (FM-3 camera settle), ``now - _lost_since`` would be
        # ~60s and trip instantly. The gap re-base restarts the clock.
        det = CoordsLostDetector(lost_timeout_s=10.0)
        det.check(self._lost(0.0))
        det.check(self._lost(1.0))
        # ~60s blocking battle (no polls); resume tick still briefly lost.
        self.assertIsNone(det.check(self._lost(61.0)),
                          "stale lost-clock must not trip on resume")
        # It re-arms from the resume time: a fresh full timeout is required.
        first = None
        for t in range(62, 80):
            ev = det.check(self._lost(float(t)))
            if ev is not None and first is None:
                first = t
        self.assertIsNotNone(first)
        self.assertGreaterEqual(first, 71)   # 61 (resume) + 10s timeout


# ---------------------------------------------------------------------------
# LowLaffDetector
# ---------------------------------------------------------------------------

class LowLaffDetectorTests(unittest.TestCase):
    def test_fires_after_consecutive_below_floor(self) -> None:
        det = LowLaffDetector(laff_floor=10, consecutive_readings=3,
                              reader=lambda f: _reading(8))
        self.assertIsNone(det.check(snap(0.0)))
        self.assertIsNone(det.check(snap(1.0)))
        ev = det.check(snap(2.0))
        self.assertIsNotNone(ev)
        self.assertEqual(ev.kind, AnomalyKind.LOW_LAFF)
        self.assertEqual(ev.data["laff"], 8)
        self.assertEqual(ev.data["maximum"], 20)
        self.assertEqual(ev.data["floor"], 10)

    def test_rate_limited_to_one_read_per_interval(self) -> None:
        reads = {"n": 0}

        def reader(_frame):
            reads["n"] += 1
            return _reading(8)

        det = LowLaffDetector(laff_floor=10, consecutive_readings=3,
                              check_interval_s=1.0, reader=reader)
        # Many ticks inside one second -> a single read.
        for i in range(10):
            det.check(snap(0.0 + i * 0.05))
        self.assertEqual(reads["n"], 1)

    def test_single_low_read_does_not_fire(self) -> None:
        det = LowLaffDetector(laff_floor=10, consecutive_readings=3,
                              reader=lambda f: _reading(8))
        self.assertIsNone(det.check(snap(0.0)))

    def test_none_reading_breaks_streak(self) -> None:
        seq = [_reading(8), _reading(8), None, _reading(8), _reading(8)]

        def reader(_frame):
            return seq.pop(0)

        det = LowLaffDetector(laff_floor=10, consecutive_readings=3,
                              reader=reader)
        # 8, 8, None (resets), 8, 8 -> never three-in-a-row below.
        events = [det.check(snap(float(t))) for t in range(5)]
        self.assertTrue(all(e is None for e in events))

    def test_rearm_on_recovery(self) -> None:
        vals = [8, 8, 8, 15, 8, 8, 8]

        def reader(_frame):
            return _reading(vals.pop(0))

        det = LowLaffDetector(laff_floor=10, consecutive_readings=3,
                              reader=reader)
        fires = [det.check(snap(float(t))) for t in range(7)]
        kinds = [e.kind for e in fires if e is not None]
        # Fires at the 3rd low read, recovers at 15, then fires again.
        self.assertEqual(kinds, [AnomalyKind.LOW_LAFF, AnomalyKind.LOW_LAFF])

    def test_non_driving_resets(self) -> None:
        det = LowLaffDetector(laff_floor=10, consecutive_readings=3,
                              reader=lambda f: _reading(8))
        det.check(snap(0.0))
        det.check(snap(1.0))
        # Leaving DRIVING clears the streak.
        self.assertIsNone(det.check(snap(2.0, state=RESET)))
        self.assertIsNone(det.check(snap(3.0)))   # streak restarts at 1
        self.assertIsNone(det.check(snap(4.0)))   # 2
        self.assertIsNotNone(det.check(snap(5.0)))  # 3 -> fires

    def test_blocking_handler_gap_rebases_streak(self) -> None:
        # FM-12: a battle can legitimately drop laff, but the below-floor
        # streak from just before a blocking fight must not be counted toward
        # the fire threshold on resume -- the debounce should be rebuilt fresh.
        det = LowLaffDetector(laff_floor=10, consecutive_readings=3,
                              reader=lambda f: _reading(8))
        self.assertIsNone(det.check(snap(0.0)))   # below -> streak 1
        self.assertIsNone(det.check(snap(1.0)))   # below -> streak 2
        # ~60s blocking battle (no polls); the gap resets the streak, so the
        # first resume read is streak 1 again, not the fire-triggering 3rd.
        self.assertIsNone(det.check(snap(61.0)))  # streak 1
        self.assertIsNone(det.check(snap(62.0)))  # streak 2
        self.assertIsNotNone(det.check(snap(63.0)))  # streak 3 -> fires


# ---------------------------------------------------------------------------
# Contract mapping
# ---------------------------------------------------------------------------

class MappingTests(unittest.TestCase):
    def test_a_lost_lock_targets_the_reset(self) -> None:
        self.assertEqual(ANOMALY_TARGET_STATE[AnomalyKind.COORDS_LOST], RESET)

    def test_a_stall_targets_the_unstick_state(self) -> None:
        # A wedged toon reads its coordinates fine and is usually one jump and
        # one turn from free, so the reset is the FALLBACK, not the answer:
        # RECOVER_STUCK tries in place and escalates into RESET when it fails.
        self.assertEqual(
            ANOMALY_TARGET_STATE[AnomalyKind.STALLED], RECOVER_STUCK
        )

    def test_low_laff_targets_the_healing_state(self) -> None:
        # A reset does not heal a toon: it walks it home and starts the same
        # run again with the same 5 laff (FM-34).
        self.assertEqual(
            ANOMALY_TARGET_STATE[AnomalyKind.LOW_LAFF], RECOVER_LAFF
        )


# ---------------------------------------------------------------------------
# End-to-end: LOW_LAFF -> RESET -> IDLE with controls off
# ---------------------------------------------------------------------------

class _FakeResetHandler(BaseStateHandler):
    """Stands in for BookResetHandler: one step, reports the reset done."""

    def __init__(self) -> None:
        self.entered = 0
        self.steps = 0

    def enter(self, snapshot) -> None:
        self.entered += 1

    def step(self, snapshot) -> HandlerResult:
        self.steps += 1
        return HandlerResult.done("fake reset complete")


class LowLaffResetEndToEndTests(unittest.TestCase):
    def _runner(self, handler, detector):
        from ttbot.mission.navigate_mission import (
            Leg,
            LabelTarget,
            Mission,
            MissionRunner,
            Observation,
        )
        mission = Mission(
            name="t", legs=(Leg("loopylane", LabelTarget("mml-tunnel")),)
        )
        runner = MissionRunner(
            mission, detectors=[detector], handlers={RESET: handler}
        )
        return runner, MissionRunner, Observation

    def test_low_laff_parks_idle_controls_off(self) -> None:
        handler = _FakeResetHandler()
        detector = LowLaffDetector(laff_floor=10, consecutive_readings=3,
                                   reader=lambda f: _reading(8))
        runner, MissionRunner, Observation = self._runner(handler, detector)

        def tick(now, **kw):
            snapshot = snap(now, state=runner.state, **kw)
            return runner.update(
                Observation(now=now, coordinates_ready=kw.get(
                    "coordinates_ready", True)),
                snapshot,
            )

        # ACQUIRING -> DRIVING on the first locked tick (no detector poll yet).
        tick(0.0)
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        # Three low reads at 1s spacing -> LOW_LAFF fires -> RECOVER_LAFF.
        tick(1.0)
        tick(2.0)
        tick(3.0)
        self.assertEqual(runner.state, MissionRunner.RECOVER_LAFF)
        # With no laff handler registered the stub escalates on its first step,
        # which is the old straight-to-RESET behaviour.
        tick(3.5)
        self.assertEqual(runner.state, MissionRunner.RESET)
        self.assertEqual(handler.entered, 1)
        # Next tick runs the reset handler -> done -> IDLE, controls off.
        tick(4.0)
        self.assertEqual(runner.state, MissionRunner.IDLE)
        status = runner.status()
        self.assertFalse(status.controls_enabled)
        self.assertEqual(status.last_anomaly, AnomalyKind.LOW_LAFF.value)


# ---------------------------------------------------------------------------
# CLI flags
# ---------------------------------------------------------------------------

class ArgparseTests(unittest.TestCase):
    def test_watchdog_flags_present_in_help(self) -> None:
        import contextlib
        import io
        from unittest import mock

        from ttbot.mission import navigate_mission
        buf = io.StringIO()
        with mock.patch("sys.argv", ["navigate_mission.py", "--help"]):
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as ctx:
                    navigate_mission.main()
        self.assertEqual(ctx.exception.code, 0)
        help_text = buf.getvalue()
        self.assertIn("--watchdogs", help_text)
        self.assertIn("--no-watchdogs", help_text)
        self.assertIn("--laff-floor", help_text)


if __name__ == "__main__":
    unittest.main()
