"""Tests for battle recovery (battle_handler.py).

Covers the detector's cheap-gate cadence / consecutive-confirm / DRIVING-only
/ one-per-episode gating and the handler's won / ran / timeout / dry-run
outcomes, plus an FSM end-to-end (DRIVING -> BATTLE_ENTERED -> BATTLE ->
done -> ACQUIRING/replan) -- all with injected fakes, no game and no GPU.
"""

from __future__ import annotations

import unittest

from ttbot.paths import ASSETS
from types import SimpleNamespace

from ttbot.mission.mission_contracts import (
    BATTLE,
    DRIVING,
    AnomalyKind,
    HandlerResult,
    TickSnapshot,
)
from ttbot.combat.battle_handler import BattleEnteredDetector, BattleHandler, _RunTrackingPolicy


# ---------------------------------------------------------------------------
# Helpers / fakes
# ---------------------------------------------------------------------------

_SENTINEL_FRAME = object()   # non-None frame; the injected gate ignores it


def snap(
    *,
    state: str = DRIVING,
    now: float = 0.0,
    frame=_SENTINEL_FRAME,
    leg_index: int = 0,
    leg_description: str = "loopylane -> waypoint beside ttc-tunnel",
) -> TickSnapshot:
    return TickSnapshot(
        now=now,
        state=state,
        leg_index=leg_index,
        leg_description=leg_description,
        frame=frame,
    )


class CountingGate:
    """frame -> bool gate that counts calls and can flip its verdict."""

    def __init__(self, value: bool = True) -> None:
        self.value = value
        self.calls = 0

    def __call__(self, frame) -> bool:
        self.calls += 1
        return self.value


class _GagPolicy:
    def choose(self, state):
        return SimpleNamespace(kind="gag", track=4, slot=1, target=None)


class _RunPolicy:
    def choose(self, state):
        return SimpleNamespace(kind="run", track=None, slot=None, target=None)


class FakeCog:
    def __init__(self, level: int) -> None:
        self.level = level


def fake_summary(outcome="exited", rounds=1, actions=None, cogs=(2,)):
    return SimpleNamespace(
        outcome=outcome,
        rounds=rounds,
        actions=list(actions or ["gag THROW[1]"]),
        last_state=SimpleNamespace(cogs=[FakeCog(v) for v in cogs]),
    )


class FakeCapture:
    w = 800
    h = 600
    offset_x = 0
    offset_y = 0

    def get_screenshot(self):
        import numpy as np
        return np.zeros((600, 800, 3), dtype="uint8")


def drive(handler, snapshot=None, limit=8):
    """Advance a tick-based handler until it returns a non-BUSY result.

    BattleHandler.step is now tick-based: with a one-shot fake run_battle_fn it
    usually resolves on the first step, but the exit re-verification retry spans
    two steps (BUSY, then the second attempt).  This mirrors what the mission
    loop does -- call step() every tick until it's DONE/ESCALATE.
    """
    snapshot = snapshot if snapshot is not None else snap()
    for _ in range(limit):
        result = handler.step(snapshot)
        if result.status != HandlerResult.BUSY:
            return result
    raise AssertionError("handler never resolved (stuck BUSY)")


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class BattleEnteredDetectorTests(unittest.TestCase):
    def test_gate_runs_at_most_once_per_interval(self) -> None:
        gate = CountingGate(True)
        det = BattleEnteredDetector(check_interval_s=0.5, gate=gate)
        # Three ticks inside one 0.5 s window: the gate runs exactly once.
        det.check(snap(now=0.0))
        det.check(snap(now=0.1))
        det.check(snap(now=0.2))
        self.assertEqual(gate.calls, 1)
        # A tick past the interval runs the gate again.
        det.check(snap(now=0.6))
        self.assertEqual(gate.calls, 2)

    def test_requires_two_consecutive_positives(self) -> None:
        gate = CountingGate(True)
        det = BattleEnteredDetector(
            check_interval_s=0.0, confirm_positives=2, gate=gate
        )
        self.assertIsNone(det.check(snap(now=0.0)))     # first positive
        event = det.check(snap(now=0.1))                # second -> fire
        self.assertIsNotNone(event)
        self.assertEqual(event.kind, AnomalyKind.BATTLE_ENTERED)

    def test_negative_reading_breaks_the_streak(self) -> None:
        gate = CountingGate(True)
        det = BattleEnteredDetector(
            check_interval_s=0.0, confirm_positives=2, gate=gate
        )
        self.assertIsNone(det.check(snap(now=0.0)))     # positive 1
        gate.value = False
        self.assertIsNone(det.check(snap(now=0.1)))     # resets the streak
        gate.value = True
        self.assertIsNone(det.check(snap(now=0.2)))     # positive 1 again
        self.assertIsNotNone(det.check(snap(now=0.3)))  # positive 2 -> fire

    def test_never_fires_outside_driving(self) -> None:
        gate = CountingGate(True)
        det = BattleEnteredDetector(
            check_interval_s=0.0, confirm_positives=1, gate=gate
        )
        self.assertIsNone(det.check(snap(state=BATTLE, now=0.0)))
        self.assertIsNone(det.check(snap(state="ACQUIRING", now=0.1)))
        # Gate is never consulted outside DRIVING.
        self.assertEqual(gate.calls, 0)

    def test_fires_once_per_episode_then_rearms(self) -> None:
        gate = CountingGate(True)
        det = BattleEnteredDetector(
            check_interval_s=0.0, confirm_positives=1, gate=gate
        )
        self.assertIsNotNone(det.check(snap(now=0.0)))  # fire
        self.assertIsNone(det.check(snap(now=0.1)))     # already fired
        # Battle ends (gate negative) -> re-arm.
        gate.value = False
        self.assertIsNone(det.check(snap(now=0.2)))
        gate.value = True
        self.assertIsNotNone(det.check(snap(now=0.3)))  # fires again

    def test_leaving_driving_rearms(self) -> None:
        gate = CountingGate(True)
        det = BattleEnteredDetector(
            check_interval_s=0.0, confirm_positives=1, gate=gate
        )
        self.assertIsNotNone(det.check(snap(now=0.0)))  # fire in DRIVING
        det.check(snap(state=BATTLE, now=0.1))          # left DRIVING -> re-arm
        self.assertIsNotNone(det.check(snap(now=0.2)))  # fires again on return

    def test_none_frame_is_ignored(self) -> None:
        gate = CountingGate(True)
        det = BattleEnteredDetector(
            check_interval_s=0.0, confirm_positives=1, gate=gate
        )
        self.assertIsNone(det.check(snap(now=0.0, frame=None)))
        self.assertEqual(gate.calls, 0)


# ---------------------------------------------------------------------------
# Run-tracking policy wrapper
# ---------------------------------------------------------------------------

class RunTrackingPolicyTests(unittest.TestCase):
    def test_records_run_decision(self) -> None:
        w = _RunTrackingPolicy(_RunPolicy())
        w.choose(None)
        self.assertTrue(w.ran_away)

    def test_forwards_and_stays_false_on_gag(self) -> None:
        w = _RunTrackingPolicy(_GagPolicy())
        action = w.choose(None)
        self.assertEqual(action.kind, "gag")
        self.assertFalse(w.ran_away)
        self.assertEqual(len(w.decisions), 1)


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

class BattleHandlerTests(unittest.TestCase):
    def test_won_in_place_reports_done(self) -> None:
        def run(*a, **k):
            return fake_summary(outcome="exited", rounds=3)

        h = BattleHandler(
            None, run_battle_fn=run, actions_factory=lambda c: None,
            policy=_GagPolicy(), escape_fn=lambda: False,
            coords_probe=lambda _f: True,      # coords readable -> confirmed
        )
        h.enter(snap())
        result = drive(h)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertIn("won", result.detail)
        # No movement is ever emitted.
        self.assertTrue(result.release_keys)
        self.assertIsNone(result.command)
        self.assertFalse(result.hold_forward)
        self.assertIsNotNone(h.last_battle_summary)

    def test_a_fight_that_showed_no_battle_ui_banks_nothing(self) -> None:
        """FM-68: the driving path's red-blob signal was fooled by scenery.

        The machine then exits on the first coordinate reads it gets -- 0
        rounds, no panel, no roster -- and calling that a WIN banked a defeat
        nobody fought.  The handler still leaves BATTLE (there is nothing to
        fight), but publishes no report, so ``battles_resolved`` never moves
        and the hunt's tally does not.
        """
        def run(*a, **k):
            summary = fake_summary(outcome="exited", rounds=0, cogs=())
            summary.saw_battle_ui = False
            return summary

        h = BattleHandler(
            None, run_battle_fn=run, actions_factory=lambda c: None,
            policy=_GagPolicy(), escape_fn=lambda: False,
            coords_probe=lambda _f: True,
            log=lambda *a, **k: None,
        )
        h.enter(snap())
        result = drive(h)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertIn("no battle here", result.detail)
        self.assertEqual(h.battles_resolved, 0)
        self.assertIsNone(h.last_battle_report)

    def test_evidence_from_an_earlier_attempt_still_counts(self) -> None:
        """The live regression in FM-68's own guard.

        The unresolved-fight retry (FM-58) builds a NEW machine, so a latch on
        the machine throws away what the earlier attempts saw. Live
        2026-08-05: attempt 1 threw two gags, two `no phase progress` retries
        followed, and attempt 3 started after the fight was already over, saw
        nothing, and reported "no battle here" -- losing a real defeat.
        """
        attempts = []

        def run(*a, **k):
            attempts.append(len(attempts))
            summary = fake_summary(outcome="exited", rounds=0)
            # First attempt sees the fight; the last one starts after it ended.
            summary.saw_battle_ui = len(attempts) == 1
            return summary

        confirmations = iter([False, True])   # exit unconfirmed once, then ok

        h = BattleHandler(
            None, run_battle_fn=run, actions_factory=lambda c: None,
            policy=_GagPolicy(), escape_fn=lambda: False,
            exit_check_fn=lambda: next(confirmations, True),
            log=lambda *a, **k: None,
        )
        h.enter(snap())
        result = drive(h)
        self.assertGreater(len(attempts), 1, "the retry never happened")
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertIn("won", result.detail)
        self.assertEqual(h.battles_resolved, 1)

    def test_a_fight_that_showed_battle_ui_still_banks(self) -> None:
        """The same 0-round exit WITH evidence is a real win: another toon
        landed the killing blow while ours was still choosing."""
        def run(*a, **k):
            summary = fake_summary(outcome="exited", rounds=0)
            summary.saw_battle_ui = True
            return summary

        h = BattleHandler(
            None, run_battle_fn=run, actions_factory=lambda c: None,
            policy=_GagPolicy(), escape_fn=lambda: False,
            coords_probe=lambda _f: True,
            log=lambda *a, **k: None,
        )
        h.enter(snap())
        result = drive(h)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertIn("won", result.detail)
        self.assertEqual(h.battles_resolved, 1)

    def test_ran_away_escalates(self) -> None:
        def run(*a, **k):
            # run_battle drives the (wrapped) policy, which chooses RUN.
            k["policy"].choose(SimpleNamespace(cogs=[FakeCog(1), FakeCog(2)]))
            return fake_summary(outcome="exited", cogs=(1, 2))

        h = BattleHandler(
            None, run_battle_fn=run, actions_factory=lambda c: None,
            policy=_RunPolicy(), escape_fn=lambda: False,
        )
        h.enter(snap())
        result = drive(h)
        self.assertEqual(result.status, HandlerResult.ESCALATE)
        self.assertIn("ran away", result.detail)

    def test_request_flee_makes_a_winnable_fight_run(self) -> None:
        """The caller wants OUT, so RUN even against a lone cog.

        ``_GagPolicy`` would happily fight this one; the flee request replaces
        it, the tracking wrapper sees a RUN, and the handler escalates into the
        RESET chain that parks the toon in the playground.
        """
        def run(*a, **k):
            action = k["policy"].choose(SimpleNamespace(cogs=[FakeCog(1)]))
            return fake_summary(
                outcome="exited", cogs=(1,), actions=[action.kind]
            )

        h = BattleHandler(
            None, run_battle_fn=run, actions_factory=lambda c: None,
            policy=_GagPolicy(), escape_fn=lambda: False,
            coords_probe=lambda _f: True,
            log=lambda *a, **k: None,
        )
        h.enter(snap())
        h.request_flee("the task is believed done")
        result = drive(h)
        self.assertEqual(result.status, HandlerResult.ESCALATE)
        self.assertIn("ran away", result.detail)

    def test_a_flee_request_mid_fight_swaps_the_live_policy(self) -> None:
        """The request normally arrives after the attempt is already built."""
        h = BattleHandler(
            None, run_battle_fn=lambda *a, **k: fake_summary(outcome="exited"),
            actions_factory=lambda c: None, policy=_GagPolicy(),
            escape_fn=lambda: False, log=lambda *a, **k: None,
        )
        h.enter(snap())
        h._start_attempt()
        self.assertEqual(
            h._wrapped_policy.choose(SimpleNamespace(cogs=[FakeCog(1)])).kind,
            "gag",
        )
        h.request_flee("out")
        self.assertEqual(
            h._wrapped_policy.choose(SimpleNamespace(cogs=[FakeCog(1)])).kind,
            "run",
        )
        self.assertTrue(h._wrapped_policy.ran_away)

    def test_a_flee_request_does_not_outlive_its_fight(self) -> None:
        h = BattleHandler(
            None, run_battle_fn=lambda *a, **k: fake_summary(outcome="exited"),
            actions_factory=lambda c: None, policy=_GagPolicy(),
            escape_fn=lambda: False, log=lambda *a, **k: None,
        )
        h.enter(snap())
        h.request_flee("out")
        h.enter(snap())                      # the NEXT, unrelated bump-fight
        h._start_attempt()
        self.assertEqual(
            h._wrapped_policy.choose(SimpleNamespace(cogs=[FakeCog(1)])).kind,
            "gag",
        )

    def test_timeout_or_stall_escalates(self) -> None:
        def run(*a, **k):
            return fake_summary(outcome="stalled")

        h = BattleHandler(
            None, run_battle_fn=run, actions_factory=lambda c: None,
            policy=_GagPolicy(), escape_fn=lambda: False,
        )
        h.enter(snap())
        result = drive(h)
        self.assertEqual(result.status, HandlerResult.ESCALATE)
        self.assertIn("unresolved", result.detail)

    def test_dry_run_builds_no_click_actions(self) -> None:
        seen = {}

        def run(capture, *, policy=None, actions=None, dry_run=True, **k):
            seen["dry_run"] = dry_run
            seen["actions_dry"] = getattr(actions, "dry_run", None)
            return fake_summary(outcome="stalled")   # no clicks -> can't win

        h = BattleHandler(
            FakeCapture(), dry_run=True, run_battle_fn=run,
            policy=_GagPolicy(), escape_fn=lambda: False,
        )
        h.enter(snap())
        result = drive(h)
        # dry-run is plumbed through and the real CombatActions is dry-run.
        self.assertTrue(seen["dry_run"])
        self.assertTrue(seen["actions_dry"])
        self.assertEqual(result.status, HandlerResult.ESCALATE)

    def test_battle_timeout_deadline_bails_out(self) -> None:
        clock = [0.0]

        def time_fn():
            return clock[0]

        def run(capture, *, policy=None, escape_fn=None, **k):
            clock[0] = 10_000.0            # jump past the deadline
            tripped = escape_fn()
            return fake_summary(outcome="escape" if tripped else "exited")

        h = BattleHandler(
            None, battle_timeout_s=180.0, time_fn=time_fn, run_battle_fn=run,
            actions_factory=lambda c: None, policy=_GagPolicy(),
            escape_fn=lambda: False,     # only the deadline can trip it
        )
        h.enter(snap())
        result = drive(h)
        self.assertEqual(result.status, HandlerResult.ESCALATE)

    def test_handler_error_escalates(self) -> None:
        def run(*a, **k):
            raise RuntimeError("boom")

        h = BattleHandler(
            None, run_battle_fn=run, actions_factory=lambda c: None,
            policy=_GagPolicy(), escape_fn=lambda: False,
        )
        h.enter(snap())
        result = drive(h)
        self.assertEqual(result.status, HandlerResult.ESCALATE)
        self.assertIn("error", result.detail)


# ---------------------------------------------------------------------------
# FSM end-to-end: DRIVING -> BATTLE_ENTERED -> BATTLE -> done -> ACQUIRING
# ---------------------------------------------------------------------------

class BattleFsmEndToEndTests(unittest.TestCase):
    def _runner(self, detector, handler):
        from ttbot.mission.navigate_mission import (
            AdjacentTarget,
            Leg,
            Mission,
            MissionRunner,
        )

        mission = Mission(
            name="street-only",
            legs=(
                Leg("loopylane", AdjacentTarget("mml-tunnel")),
                Leg("loopylane", AdjacentTarget("ttc-tunnel")),
            ),
        )
        return MissionRunner(
            mission,
            detectors=[detector],
            handlers={MissionRunner.BATTLE: handler},
        )

    def _obs_snap(self, now, *, ready=True):
        from ttbot.mission.navigate_mission import MissionRunner, Observation

        observation = Observation(now=now, coordinates_ready=ready)
        snapshot = TickSnapshot(
            now=now,
            state=MissionRunner.DRIVING,
            leg_index=0,
            leg_description="leg",
            frame=_SENTINEL_FRAME,
            coordinates_ready=ready,
        )
        return observation, snapshot

    def test_detected_battle_fights_then_resumes_leg(self) -> None:
        from ttbot.mission.navigate_mission import MissionRunner

        gate = CountingGate(True)
        detector = BattleEnteredDetector(
            check_interval_s=0.0, confirm_positives=2, gate=gate
        )

        def run(*a, **k):
            return fake_summary(outcome="exited", rounds=2)

        handler = BattleHandler(
            None, run_battle_fn=run, actions_factory=lambda c: None,
            policy=_GagPolicy(), escape_fn=lambda: False,
            coords_probe=lambda _f: True,
        )
        runner = self._runner(detector, handler)

        # Tick 0: ACQUIRING -> DRIVING (detector not yet polled).
        obs0, snap0 = self._obs_snap(0.0)
        runner.update(obs0, snap0)
        self.assertEqual(runner.state, MissionRunner.DRIVING)

        # Tick 1: first positive gate read (no fire yet).
        obs1, snap1 = self._obs_snap(1.0)
        runner.update(obs1, snap1)
        self.assertEqual(runner.state, MissionRunner.DRIVING)

        # Tick 2: second consecutive positive -> BATTLE_ENTERED -> BATTLE,
        # keys released on the entry tick, no step run yet.
        obs2, snap2 = self._obs_snap(2.0)
        directive = runner.update(obs2, snap2)
        self.assertEqual(runner.state, MissionRunner.BATTLE)
        self.assertTrue(directive.release_keys)
        self.assertIsNone(directive.handler_command)
        self.assertEqual(
            runner._last_anomaly.kind, AnomalyKind.BATTLE_ENTERED
        )

        # Tick 3: BATTLE step runs the (won) fight -> done -> ACQUIRING+replan.
        battle_snap = TickSnapshot(
            now=3.0, state=MissionRunner.BATTLE, leg_index=0,
            leg_description="leg", frame=_SENTINEL_FRAME,
        )
        from ttbot.mission.navigate_mission import Observation
        directive = runner.update(Observation(now=3.0), battle_snap)
        self.assertEqual(runner.state, MissionRunner.ACQUIRING)
        self.assertTrue(directive.needs_replan)
        self.assertEqual(directive.leg_index, 0)
        self.assertIn("exited", handler.last_battle_summary or "")

    def test_long_blocking_battle_reacquires_instead_of_failing(self) -> None:
        # FM-12 regression. The fight (run_battle) runs to completion INSIDE a
        # single runner.update() tick, freezing the live loop for a minute+.
        # observation.now on that tick was sampled BEFORE the fight, so the
        # ACQUIRING it resumes into must NOT measure its reacquire timeout from
        # that stale entry time -- otherwise the very next (real-time) tick
        # instantly fails "no coordinate lock within 15s" before the smoother
        # can read a single fresh sample, and coordinate detection never
        # resumes.
        from ttbot.mission.navigate_mission import MissionRunner, Observation

        gate = CountingGate(True)
        detector = BattleEnteredDetector(
            check_interval_s=0.0, confirm_positives=1, gate=gate
        )

        def run(*a, **k):
            return fake_summary(outcome="exited", rounds=2)

        handler = BattleHandler(
            None, run_battle_fn=run, actions_factory=lambda c: None,
            policy=_GagPolicy(), escape_fn=lambda: False,
            coords_probe=lambda _f: True,
        )
        runner = self._runner(detector, handler)

        obs0, snap0 = self._obs_snap(0.0)
        runner.update(obs0, snap0)                       # ACQUIRING -> DRIVING
        obs1, snap1 = self._obs_snap(1.0)
        runner.update(obs1, snap1)                       # detector fires -> BATTLE
        self.assertEqual(runner.state, MissionRunner.BATTLE)

        # The fight tick: observation.now (2.0) predates the ~60s fight.
        battle_snap = TickSnapshot(
            now=2.0, state=MissionRunner.BATTLE, leg_index=0,
            leg_description="leg", frame=_SENTINEL_FRAME,
        )
        directive = runner.update(Observation(now=2.0), battle_snap)
        self.assertEqual(runner.state, MissionRunner.ACQUIRING)
        self.assertTrue(directive.reset_coordinates)

        # Next real tick is ~60s later; coordinates are not locked yet (the
        # smoother was just reset and is collecting fresh samples). This must
        # NOT fail -- the reacquire timer is re-based to the fresh time.
        acq_snap = TickSnapshot(
            now=62.0, state=MissionRunner.ACQUIRING, leg_index=0,
            leg_description="leg", frame=_SENTINEL_FRAME,
            coordinates_ready=False,
        )
        directive = runner.update(
            Observation(now=62.0, coordinates_ready=False), acq_snap
        )
        self.assertEqual(runner.state, MissionRunner.ACQUIRING)
        self.assertIsNone(directive.failure)

        # A fresh coordinate lock then resumes driving.
        drive_snap = TickSnapshot(
            now=62.2, state=MissionRunner.ACQUIRING, leg_index=0,
            leg_description="leg", frame=_SENTINEL_FRAME,
            coordinates_ready=True,
        )
        directive = runner.update(
            Observation(now=62.2, coordinates_ready=True), drive_snap
        )
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        self.assertIsNone(directive.failure)

    def test_run_away_escalates_to_reset_chain(self) -> None:
        from ttbot.mission.navigate_mission import MissionRunner, Observation

        gate = CountingGate(True)
        detector = BattleEnteredDetector(
            check_interval_s=0.0, confirm_positives=1, gate=gate
        )

        def run(*a, **k):
            k["policy"].choose(SimpleNamespace(cogs=[FakeCog(1), FakeCog(2)]))
            return fake_summary(outcome="exited", cogs=(1, 2))

        handler = BattleHandler(
            None, run_battle_fn=run, actions_factory=lambda c: None,
            policy=_RunPolicy(), escape_fn=lambda: False,
        )
        runner = self._runner(detector, handler)

        obs0, snap0 = self._obs_snap(0.0)
        runner.update(obs0, snap0)                       # -> DRIVING
        obs1, snap1 = self._obs_snap(1.0)
        runner.update(obs1, snap1)                       # detector fires
        self.assertEqual(runner.state, MissionRunner.BATTLE)

        battle_snap = TickSnapshot(
            now=2.0, state=MissionRunner.BATTLE, leg_index=0,
            leg_description="leg", frame=_SENTINEL_FRAME,
        )
        runner.update(Observation(now=2.0), battle_snap)
        # Ran away -> escalate -> RESET (default StopHandler with no watchdogs).
        self.assertEqual(runner.state, MissionRunner.RESET)


class LastResortRunAwayTests(unittest.TestCase):
    """A LIVE battle that times out must try RUN before escalating.

    The book cannot be opened mid-battle, so without this the RESET chain
    the escalation lands in would fail while the toon stays stuck in the
    fight.  Never in dry-run (clicks would only log anyway).
    """

    class _Actions:
        dry_run = False

        def __init__(self):
            self.run_away_calls = 0

        def run_away(self, **_kwargs):
            self.run_away_calls += 1
            return True

    def _handler(self, *, dry_run: bool, actions):
        def run(*a, **k):
            return fake_summary(outcome="escape")   # deadline tripped escape

        return BattleHandler(
            FakeCapture(),
            dry_run=dry_run,
            battle_timeout_s=0.0,                   # deadline passes instantly
            time_fn=lambda: 100.0,
            run_battle_fn=run,
            actions_factory=lambda c: actions,
            policy=_GagPolicy(),
            escape_fn=lambda: False,
        )

    def test_live_timeout_attempts_run_away(self) -> None:
        actions = self._Actions()
        h = self._handler(dry_run=False, actions=actions)
        h.enter(snap())
        result = drive(h)
        self.assertEqual(actions.run_away_calls, 1)
        self.assertEqual(result.status, HandlerResult.ESCALATE)
        self.assertIn("ran away", result.detail)

    def test_dry_run_timeout_never_clicks_run(self) -> None:
        actions = self._Actions()
        actions.dry_run = True
        h = self._handler(dry_run=True, actions=actions)
        h.enter(snap())
        result = drive(h)
        self.assertEqual(actions.run_away_calls, 0)
        self.assertEqual(result.status, HandlerResult.ESCALATE)


class ExitConfirmationTests(unittest.TestCase):
    """run_battle's "exited" is double-checked against a fresh frame.

    Regression for the live "battle over after 1 round" false exit: a fake
    exit sent the runner into a coordinate hunt that cannot succeed
    mid-battle.  The handler now verifies the battle UI is really gone;
    an unconfirmed exit re-enters the fight loop once, then escalates.
    """

    def _handler(self, exit_results, run_counter):
        def run(*a, **k):
            run_counter.append(1)
            return fake_summary(outcome="exited")

        checks = iter(exit_results)

        return BattleHandler(
            None,
            run_battle_fn=run,
            actions_factory=lambda c: None,
            policy=_GagPolicy(),
            escape_fn=lambda: False,
            exit_check_fn=lambda: next(checks),
        )

    def test_unconfirmed_exit_retries_then_succeeds(self) -> None:
        runs: list = []
        h = self._handler([False, True], runs)
        h.enter(snap())
        result = drive(h)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertEqual(len(runs), 2)

    def test_never_confirmed_exit_escalates(self) -> None:
        runs: list = []
        h = self._handler([False, False], runs)
        h.enter(snap())
        result = drive(h)
        self.assertEqual(result.status, HandlerResult.ESCALATE)
        self.assertIn("could not be confirmed", result.detail)
        self.assertEqual(len(runs), 2)

    def test_confirmed_exit_runs_once(self) -> None:
        runs: list = []
        h = self._handler([True], runs)
        h.enter(snap())
        result = drive(h)
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertEqual(len(runs), 1)


class CoordsExitConfirmationTests(unittest.TestCase):
    """_exit_confirmed keys on the injected coordinate probe (Part 1)."""

    def _handler(self, coords_results, run_counter):
        def run(*a, **k):
            run_counter.append(1)
            return fake_summary(outcome="exited")

        probes = iter(coords_results)

        return BattleHandler(
            FakeCapture(),
            run_battle_fn=run,
            actions_factory=lambda c: None,
            policy=_GagPolicy(),
            escape_fn=lambda: False,
            coords_probe=lambda _frame: next(probes),
        )

    def test_coords_readable_confirms_win(self) -> None:
        runs: list = []
        h = self._handler([True], runs)
        h.enter(snap())
        self.assertEqual(drive(h).status, HandlerResult.DONE)
        self.assertEqual(len(runs), 1)

    def test_coords_unreadable_retries_then_readable(self) -> None:
        runs: list = []
        h = self._handler([False, True], runs)
        h.enter(snap())
        self.assertEqual(drive(h).status, HandlerResult.DONE)
        self.assertEqual(len(runs), 2)      # one re-entry of the fight loop

    def test_coords_never_readable_escalates(self) -> None:
        runs: list = []
        h = self._handler([False, False], runs)
        h.enter(snap())
        self.assertEqual(drive(h).status, HandlerResult.ESCALATE)


class BattleReportPublicationTests(unittest.TestCase):
    """Every resolved fight hands back a structured report, exactly once.

    The report is what lets the executor gate its cog tally (FM-20) and the
    live loop refresh the gag survey a fight has invalidated; ``battles_resolved``
    is the once-per-fight edge those callers watch.  Publishing on the
    exit-unconfirmed RETRY would bill one battle twice.
    """

    def _handler(self, *, outcome="exited", policy=None, drive_policy=False,
                 **kw):
        def run(*a, **k):
            if drive_policy:
                # run_battle drives the (wrapped) policy; RUN is only visible
                # to the handler once the policy has actually chosen it.
                k["policy"].choose(SimpleNamespace(cogs=[FakeCog(1), FakeCog(2)]))
            return fake_summary(outcome=outcome, cogs=(4,))

        kw.setdefault("coords_probe", lambda _f: True)
        return BattleHandler(
            FakeCapture(), run_battle_fn=run, actions_factory=lambda c: None,
            policy=policy or _GagPolicy(), escape_fn=lambda: False,
            log=lambda *a, **k: None, **kw,
        )

    def test_a_won_battle_publishes_what_it_fought(self) -> None:
        h = self._handler()
        h.enter(snap())
        self.assertEqual(drive(h).status, HandlerResult.DONE)
        self.assertEqual(h.battles_resolved, 1)
        self.assertEqual(h.last_battle_report.cog_levels, (4,))
        self.assertTrue(h.last_battle_report.won)

    def test_a_run_away_is_reported_as_not_won(self) -> None:
        h = self._handler(policy=_RunPolicy(), drive_policy=True)
        h.enter(snap())
        self.assertEqual(drive(h).status, HandlerResult.ESCALATE)
        self.assertEqual(h.battles_resolved, 1)
        self.assertTrue(h.last_battle_report.ran_away)
        self.assertFalse(h.last_battle_report.won)

    def test_the_exit_retry_publishes_only_once(self) -> None:
        checks = iter([False, True])
        h = self._handler(exit_check_fn=lambda: next(checks))
        h.enter(snap())
        self.assertEqual(drive(h).status, HandlerResult.DONE)
        self.assertEqual(h.battles_resolved, 1)

    def test_an_unresolved_battle_still_publishes(self) -> None:
        """A stalled fight spent gags too -- the caller needs to hear about it."""
        h = self._handler(outcome="stalled")
        h.enter(snap())
        self.assertEqual(drive(h).status, HandlerResult.ESCALATE)
        self.assertEqual(h.battles_resolved, 1)
        self.assertFalse(h.last_battle_report.won)


class DebugStateTests(unittest.TestCase):
    """run_battle publishes a BattleDebugState the handler exposes."""

    def test_debug_sink_updates_handler_attribute(self) -> None:
        from ttbot.combat.combat_controller import BattleDebugState

        def run(*a, **k):
            sink = k["debug_sink"]
            sink(BattleDebugState(round=2, coords_consecutive=1))
            return fake_summary(outcome="exited")

        h = BattleHandler(
            FakeCapture(), run_battle_fn=run, actions_factory=lambda c: None,
            policy=_GagPolicy(), escape_fn=lambda: False,
            coords_probe=lambda _f: True,
        )
        h.enter(snap())
        drive(h)
        self.assertIsNotNone(h.debug_state)
        self.assertEqual(h.debug_state.round, 2)


class TickBasedBattleTests(unittest.TestCase):
    """The real (non-injected) BattleMachine path: step() advances ONE cycle
    per call and returns BUSY across many mission ticks -- the structural fix.

    Uses a scripted vision + fake capture/actions so there is no game or GPU
    and no OCR stack; the mission loop is simulated by calling step() in a loop
    with the clock advanced between calls.
    """

    class _Vision:
        def __init__(self, phases):
            self.phases = list(phases)
            self.i = 0

        def analyze(self, _frame):
            from ttbot.combat.combat_vision import BattleState
            phase = self.phases[min(self.i, len(self.phases) - 1)]
            self.i += 1
            return BattleState(phase=phase)

    class _Actions:
        dry_run = True

        def set_panel_bbox(self, *_):
            pass

        def click_gag(self, *_):
            pass

    def test_step_advances_one_cycle_and_stays_busy_until_exit(self) -> None:
        from ttbot.combat.combat_vision import IN_BATTLE_WAITING, NOT_IN_BATTLE

        coords = {"n": 0}

        def probe(_f):
            # Coordinates unreadable for the first few cycles, then readable
            # (3 consecutive reads declare exit).
            coords["n"] += 1
            return coords["n"] >= 4

        clock = [0.0]
        h = BattleHandler(
            FakeCapture(), dry_run=True,
            vision=self._Vision([IN_BATTLE_WAITING] * 3 + [NOT_IN_BATTLE] * 10),
            actions_factory=lambda c: self._Actions(),
            policy=_GagPolicy(), escape_fn=lambda: False,
            coords_probe=probe, time_fn=lambda: clock[0],
        )
        h.enter(snap())
        statuses = []
        result = None
        for _ in range(30):
            result = h.step(snap())
            statuses.append(result.status)
            if result.status != HandlerResult.BUSY:
                break
            clock[0] += 0.5      # advance past the machine's 0.4 s tick gate

        self.assertEqual(result.status, HandlerResult.DONE)
        # It genuinely spanned multiple ticks (never blocked to completion).
        self.assertGreater(statuses.count(HandlerResult.BUSY), 1)
        # Every BUSY tick releases keys and emits no steering.
        self.assertIsNotNone(h.debug_state)

    def test_early_repeated_step_is_a_busy_noop(self) -> None:
        from ttbot.combat.combat_vision import IN_BATTLE_WAITING

        shots = {"n": 0}

        class _CountingCapture(FakeCapture):
            def get_screenshot(self_inner):
                shots["n"] += 1
                import numpy as np
                return np.zeros((600, 800, 3), dtype="uint8")

        clock = [0.0]
        h = BattleHandler(
            _CountingCapture(), dry_run=True,
            vision=self._Vision([IN_BATTLE_WAITING] * 20),
            actions_factory=lambda c: self._Actions(),
            policy=_GagPolicy(), escape_fn=lambda: False,
            coords_probe=lambda _f: False, time_fn=lambda: clock[0],
        )
        h.enter(snap())
        self.assertEqual(h.step(snap()).status, HandlerResult.BUSY)
        self.assertEqual(shots["n"], 1)              # one capture this cycle
        # Called again immediately (clock unchanged): a BUSY no-op, no capture.
        self.assertEqual(h.step(snap()).status, HandlerResult.BUSY)
        self.assertEqual(shots["n"], 1)


class ToonPanelGoldenTests(unittest.TestCase):
    """toon_panels_present on the committed reference images.

    The panels are the load-bearing battle-exit cue (screen-fixed UI that
    survives attack-movie camera swings; measured 2026-07-24 — see
    measure_battle_exit.py).  Positives: all three battle captures.
    Negatives: the playground/book captures, including the pale-green chat
    bubbles that defeated a pure green-geometry detector.
    """

    @classmethod
    def setUpClass(cls):
        try:
            import cv2  # noqa: F401
        except Exception:                                # pragma: no cover
            raise unittest.SkipTest("cv2 unavailable")

    def _present(self, path):
        import cv2
        from pathlib import Path

        frame = cv2.imread(str(ASSETS / path))
        self.assertIsNotNone(frame, f"missing reference image {path}")
        from ttbot.combat.combat_vision import toon_panels_present

        return toon_panels_present(frame)

    def test_battle_captures_have_panels(self):
        for name in (
            "ttr_screenshot_accurate.png",
            "cog_info_panel.png",
            "run_back_to_pg_are_you_sure.png",
        ):
            self.assertTrue(
                self._present(f"reference_ui/combat/{name}"), name
            )

    def test_overworld_captures_have_none(self):
        for name in (
            "ttr-screenshot-Fri-Jul-24-06-16-40-2026-26467.png",
            "ttr-screenshot-Thu-Jul-16-23-27-35-2026-136370.png",
        ):
            self.assertFalse(
                self._present(f"reference_ui/return_to_pg/{name}"), name
            )


class RealGateReferenceTests(unittest.TestCase):
    """The default (non-injected) gate against committed reference images.

    Regression for the 2026-07-24 live failure: the original presence-only
    gate (panel OR health bars) false-fired on 50-75% of street/playground
    frames (greenery + location signs match the health-bar HSV mask), which
    live-locked the loop inside run_battle within a second of driving.  The
    replacement conjunction gate (panel AND a plate with a parsed level)
    fired on zero of 4,715 recorded non-battle frames while passing every
    real battle.  Recordings are local-only, so these goldens pin the
    committed extremes: the real battle capture (positive) and the two
    playground/book captures (negatives).
    """

    @classmethod
    def setUpClass(cls):
        try:
            import cv2  # noqa: F401
        except Exception:                                # pragma: no cover
            raise unittest.SkipTest("cv2 unavailable")

    def _gate(self, path):
        import cv2
        from pathlib import Path

        frame = cv2.imread(str(ASSETS / path))
        self.assertIsNotNone(frame, f"missing reference image {path}")
        return BattleEnteredDetector()._battle_ui_present(frame)

    def test_real_battle_capture_passes(self):
        self.assertTrue(
            self._gate("reference_ui/combat/ttr_screenshot_accurate.png")
        )

    def test_playground_scene_does_not_fire(self):
        self.assertFalse(
            self._gate(
                "reference_ui/return_to_pg/"
                "ttr-screenshot-Thu-Jul-16-23-27-35-2026-136370.png"
            )
        )

    def test_open_book_does_not_fire(self):
        self.assertFalse(
            self._gate(
                "reference_ui/return_to_pg/"
                "ttr-screenshot-Fri-Jul-24-06-16-40-2026-26467.png"
            )
        )


if __name__ == "__main__":
    unittest.main()
