"""What the live run PUBLISHES to `events.jsonl` (RECORDING.md "Emit sites").

Wave 2 of the flight recorder: telemetry says what the bot saw on tick N, the
event stream says what HAPPENED.  These tests drive the MissionRunner FSM and
the loop's observation helpers against a fake recorder and assert the emitted
shapes, because the shapes are a CONTRACT with the offline consumers that read
them (`watch_incident.py` and whatever an agent writes next).

Three properties matter as much as the shapes:

* **edges only** -- a recovery reports BUSY on most of its ticks and a handler
  outcome published per tick would bury the one that mattered;
* **pins are for incidents** -- a routine ACQUIRING -> DRIVING must not spend
  20 s of dense video, and the pin budget is finite;
* **nothing at all happens with no recorder** -- every emit site sits on the
  live loop's hot path and must cost one module attribute lookup when the run
  is not being recorded.
"""

from __future__ import annotations

import unittest

from ttbot.mission import street_runtime
from ttbot.mission.mission_contracts import (
    AnomalyEvent,
    AnomalyKind,
    BaseStateHandler,
    HandlerResult,
    TickSnapshot,
)
from ttbot.mission.navigate_mission import (
    AdjacentTarget,
    Leg,
    Mission,
    MissionRunner,
    Observation,
    coordinate_refusal_reason,
    _gags_spent,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeRecorder:
    """Everything ``street_runtime``'s module-level emit seam calls.

    Duck-typed on purpose: ``set_active_recorder`` stores whatever it is
    handed, which is what lets an emit site be tested without a directory, a
    writer thread or a frame.
    """

    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []
        self.refusals: list[tuple[str, str, dict | None]] = []
        self.pins: list[str] = []

    # -- the seam ------------------------------------------------------
    def emit_event(self, kind, data=None, t_ms=None) -> None:
        self.events.append((kind, dict(data or {})))

    def emit_refusal(self, reader, reason, detail=None) -> None:
        self.refusals.append((reader, reason, detail))

    def pin(self, cause, pre_s=10.0, post_s=10.0) -> None:
        self.pins.append(cause)

    # -- convenience ---------------------------------------------------
    def of(self, kind: str) -> list[dict]:
        return [data for name, data in self.events if name == kind]

    @property
    def kinds(self) -> list[str]:
        return [name for name, _ in self.events]


class ScriptedHandler(BaseStateHandler):
    def __init__(self, results: list[HandlerResult]) -> None:
        self.results = list(results)

    def step(self, snapshot: TickSnapshot) -> HandlerResult:
        if self.results:
            return self.results.pop(0)
        return HandlerResult.busy()


class BookHandler(ScriptedHandler):
    """A RESET handler that publishes a book reading beside its result.

    Mirrors ``book_reset.BookResetHandler.last_result`` -- the "handler
    reports, caller judges" channel INTEGRATION.md documents -- so the runner
    can tell an in-place finish from a teleport without importing book_reset.
    """

    def __init__(self, results, *, in_place=False, where=None) -> None:
        super().__init__(results)
        self.last_result = type(
            "Result",
            (),
            {
                "in_place": in_place,
                "location": type("Loc", (), {"where": where})(),
            },
        )()


class OneShotDetector:
    def __init__(self, kind: AnomalyKind, detail: str = "fired") -> None:
        self.kind = kind
        self.detail = detail
        self._fired = False

    def check(self, snapshot: TickSnapshot):
        if self._fired:
            return None
        self._fired = True
        return AnomalyEvent(self.kind, detail=self.detail)


class Fix:
    """The handful of CoordinateFix fields the refusal reason branches on."""

    def __init__(self, *, real_ready=False, teleported=False,
                 dead_reckoned=False, raw=None) -> None:
        self.real_ready = real_ready
        self.teleported = teleported
        self.dead_reckoned = dead_reckoned
        self.raw = raw or {}
        self.status = "test"


def obs(now, *, ready=False, arrived=False, distance=None, black=False,
        battle=False) -> Observation:
    return Observation(
        now=now,
        coordinates_ready=ready,
        arrived=arrived,
        distance_to_target=distance,
        black_screen=black,
        battle=battle,
    )


def snap(now, *, state="DRIVING", ready=False, black=False,
         battle=False) -> TickSnapshot:
    return TickSnapshot(
        now=now,
        state=state,
        leg_index=0,
        leg_description="leg",
        coordinates_ready=ready,
        black_screen=black,
        battle=battle,
    )


def two_leg_mission() -> Mission:
    return Mission(
        name="street-only",
        legs=(
            Leg("loopylane", AdjacentTarget("mml-tunnel")),
            Leg("loopylane", AdjacentTarget("ttc-tunnel")),
        ),
    )


class EmissionTestCase(unittest.TestCase):
    """Publishes a FakeRecorder for the duration of one test."""

    def setUp(self) -> None:
        self.rec = FakeRecorder()
        street_runtime.set_active_recorder(self.rec)
        self.addCleanup(street_runtime.set_active_recorder, None)

    def runner(self, mission=None, **kwargs) -> MissionRunner:
        return MissionRunner(mission or two_leg_mission(), **kwargs)


# ---------------------------------------------------------------------------
# The no-recorder guarantee
# ---------------------------------------------------------------------------

class NoRecorderTests(unittest.TestCase):
    def setUp(self) -> None:
        street_runtime.set_active_recorder(None)

    def test_a_whole_run_emits_nothing_with_no_recorder(self) -> None:
        # No assertion on a spy -- the point is that the seam is a no-op, so
        # the test is that driving the FSM through every branch does not raise
        # and does not need a recorder to exist.
        runner = MissionRunner(two_leg_mission(), start_idle=True)
        runner.start()
        runner.update(obs(0.0, ready=True))
        runner.update(obs(1.0, ready=True, arrived=True))
        runner.stop()
        runner.park()
        runner.request_reset("nothing is recording")
        self.assertIsNone(street_runtime.active_recorder())

    def test_the_module_seam_swallows_every_call(self) -> None:
        street_runtime.emit_event("fsm_transition", {"from": "A", "to": "B"})
        street_runtime.emit_refusal("laff_reader", "dial unreadable")
        street_runtime.pin_moment("nothing")


# ---------------------------------------------------------------------------
# 1. FSM transitions
# ---------------------------------------------------------------------------

class TransitionEventTests(EmissionTestCase):
    def test_lock_publishes_acquiring_to_driving(self) -> None:
        runner = self.runner()
        runner.update(obs(0.0, ready=True))
        (event,) = self.rec.of("fsm_transition")
        self.assertEqual(event["from"], MissionRunner.ACQUIRING)
        self.assertEqual(event["to"], MissionRunner.DRIVING)
        self.assertIsNone(event["anomaly"])
        self.assertEqual(event["reason"], "coordinate lock")

    def test_every_field_of_the_shape_is_present(self) -> None:
        runner = self.runner()
        runner.update(obs(0.0, ready=True))
        for event in self.rec.of("fsm_transition"):
            self.assertEqual(
                set(event), {"from", "to", "anomaly", "reason"}
            )

    def test_start_stop_and_park_are_transitions_too(self) -> None:
        runner = self.runner(start_idle=True)
        runner.start()
        runner.stop()
        runner.park()          # IDLE -> IDLE: not an edge
        edges = [(e["from"], e["to"]) for e in self.rec.of("fsm_transition")]
        self.assertEqual(
            edges,
            [
                (MissionRunner.IDLE, MissionRunner.ACQUIRING),
                (MissionRunner.ACQUIRING, MissionRunner.IDLE),
            ],
        )

    def test_a_re_entry_into_the_same_state_is_not_an_edge(self) -> None:
        # An ordinary leg arrival re-enters DRIVING. That is a mission
        # leg_advance, not a transition, and publishing it as one would put a
        # DRIVING -> DRIVING line in the stream on every leg of every run.
        runner = self.runner()
        runner.update(obs(0.0, ready=True))
        self.rec.events.clear()
        runner.update(obs(1.0, ready=True, arrived=True))
        self.assertEqual(self.rec.of("fsm_transition"), [])
        self.assertEqual(
            self.rec.of("mission"),
            [{"event": "leg_advance", "leg": 1, "detail":
              runner.leg.description}],
        )

    def test_an_anomaly_names_itself_on_the_transition(self) -> None:
        runner = self.runner(
            detectors=[OneShotDetector(AnomalyKind.STALLED, "wedged on a kerb")]
        )
        runner.update(obs(0.0, ready=True))          # -> DRIVING
        self.rec.events.clear()
        runner.update(obs(1.0, ready=True), snap(1.0))
        (event,) = self.rec.of("fsm_transition")
        self.assertEqual(event["from"], MissionRunner.DRIVING)
        self.assertEqual(event["to"], MissionRunner.RECOVER_STUCK)
        self.assertEqual(event["anomaly"], "STALLED")
        self.assertEqual(event["reason"], "wedged on a kerb")

    def test_load_mission_and_request_reset_carry_a_reason(self) -> None:
        runner = self.runner()
        runner.update(obs(0.0, ready=True))
        self.rec.events.clear()
        runner.load_mission(two_leg_mission())
        runner.request_reset("indoor route died")
        reasons = [e["reason"] for e in self.rec.of("fsm_transition")]
        self.assertEqual(
            reasons, ["load_mission()", "requested: indoor route died"]
        )

    def test_a_failure_is_a_transition_and_a_mission_event(self) -> None:
        runner = self.runner(reacquire_timeout=5.0)
        runner.update(obs(0.0))
        runner.update(obs(99.0))
        (mission,) = self.rec.of("mission")
        self.assertEqual(mission["event"], "failed")
        self.assertEqual(mission["leg"], 0)
        self.assertIn("no coordinate lock", mission["detail"])
        transition = self.rec.of("fsm_transition")[-1]
        self.assertEqual(transition["to"], MissionRunner.FAILED)

    def test_the_final_leg_publishes_mission_done(self) -> None:
        runner = self.runner(Mission(
            name="one-leg", legs=(Leg("loopylane", AdjacentTarget("mml-tunnel")),)
        ))
        runner.update(obs(0.0, ready=True))
        runner.update(obs(1.0, ready=True, arrived=True))
        (done,) = [e for e in self.rec.of("mission") if e["event"] == "done"]
        self.assertEqual(done["leg"], 0)
        self.assertEqual(
            self.rec.of("fsm_transition")[-1]["to"], MissionRunner.DONE
        )


# ---------------------------------------------------------------------------
# 2. Handler outcomes -- EDGES ONLY
# ---------------------------------------------------------------------------

class HandlerOutcomeTests(EmissionTestCase):
    def _drive_into(self, handler, state, kind):
        runner = self.runner(
            detectors=[OneShotDetector(kind)],
            handlers={state: handler},
        )
        runner.update(obs(0.0, ready=True))
        runner.update(obs(1.0, ready=True), snap(1.0))
        self.assertEqual(runner.state, state)
        return runner

    def test_busy_ticks_publish_nothing(self) -> None:
        handler = ScriptedHandler([HandlerResult.busy()] * 5)
        runner = self._drive_into(
            handler, MissionRunner.RECOVER_STUCK, AnomalyKind.STALLED
        )
        self.rec.events.clear()
        for i in range(4):
            runner.update(obs(2.0 + i, ready=True), snap(2.0 + i))
        self.assertEqual(self.rec.of("handler_outcome"), [])

    def test_done_publishes_one_outcome(self) -> None:
        handler = ScriptedHandler([
            HandlerResult.busy(),
            HandlerResult.done("slid free", reset_graph="ttc"),
        ])
        runner = self._drive_into(
            handler, MissionRunner.RECOVER_STUCK, AnomalyKind.STALLED
        )
        self.rec.events.clear()
        runner.update(obs(2.0, ready=True), snap(2.0))
        self.assertEqual(self.rec.of("handler_outcome"), [])
        runner.update(obs(3.0, ready=True), snap(3.0))
        (event,) = self.rec.of("handler_outcome")
        self.assertEqual(event["handler"], "ScriptedHandler")
        self.assertEqual(event["state"], MissionRunner.RECOVER_STUCK)
        self.assertEqual(event["outcome"], "DONE")
        self.assertTrue(event["reset_graph"])
        self.assertEqual(event["reason"], "slid free")

    def test_escalate_publishes_an_outcome_with_no_reset_graph_key(self) -> None:
        handler = ScriptedHandler([HandlerResult.escalate("out of rounds")])
        runner = self.runner(
            detectors=[OneShotDetector(AnomalyKind.STALLED)],
            handlers={
                MissionRunner.RECOVER_STUCK: handler,
                MissionRunner.RESET: ScriptedHandler([HandlerResult.busy()]),
            },
        )
        runner.update(obs(0.0, ready=True))
        runner.update(obs(1.0, ready=True), snap(1.0))
        self.rec.events.clear()
        runner.update(obs(2.0, ready=True), snap(2.0))
        (event,) = self.rec.of("handler_outcome")
        self.assertEqual(event["outcome"], "ESCALATE")
        self.assertNotIn("reset_graph", event)
        self.assertEqual(event["reason"], "out of rounds")
        self.assertEqual(runner.state, MissionRunner.RESET)

    def test_the_outcome_survives_an_unregistered_handler(self) -> None:
        # The stub (EscalateHandler) stands in; the event still names it
        # rather than crashing on a missing attribute.
        runner = self.runner(detectors=[OneShotDetector(AnomalyKind.LOW_LAFF)])
        runner.update(obs(0.0, ready=True))
        runner.update(obs(1.0, ready=True), snap(1.0))
        self.rec.events.clear()
        runner.update(obs(2.0, ready=True), snap(2.0))
        (event,) = self.rec.of("handler_outcome")
        self.assertEqual(event["handler"], "EscalateHandler")
        self.assertEqual(event["state"], MissionRunner.RECOVER_LAFF)


# ---------------------------------------------------------------------------
# 3. Resets
# ---------------------------------------------------------------------------

class ResetEventTests(EmissionTestCase):
    def _reset_runner(self, handler):
        runner = self.runner(
            detectors=[OneShotDetector(AnomalyKind.COORDS_LOST, "lost")],
            handlers={MissionRunner.RESET: handler},
        )
        runner.update(obs(0.0, ready=True))
        runner.update(obs(1.0, ready=True), snap(1.0))
        self.assertEqual(runner.state, MissionRunner.RESET)
        self.rec.events.clear()
        return runner

    def test_a_completed_reset_reports_done_with_its_location(self) -> None:
        handler = BookHandler(
            [HandlerResult.done("returned", reset_graph="ttc",
                                reset_area="Toontown Central / Playground")],
            where="Toontown Central / Playground",
        )
        runner = self._reset_runner(handler)
        runner.update(obs(2.0, ready=True), snap(2.0))
        (event,) = self.rec.of("reset")
        self.assertEqual(event["context"], "anomaly:COORDS_LOST")
        self.assertEqual(event["result"], "done")
        self.assertEqual(event["location"], "Toontown Central / Playground")

    def test_an_in_place_finish_is_not_a_teleport(self) -> None:
        handler = BookHandler(
            [HandlerResult.done("already there", reset_graph="ttc",
                                reset_area="Toontown Central / Playground")],
            in_place=True,
            where="Toontown Central / Playground",
        )
        runner = self._reset_runner(handler)
        runner.update(obs(2.0, ready=True), snap(2.0))
        (event,) = self.rec.of("reset")
        self.assertEqual(event["result"], "in_place")

    def test_a_failed_reset_reports_failed_and_falls_back_to_the_reading(self):
        handler = BookHandler(
            [HandlerResult.escalate("the game would not serve the book")],
            where="Silly Street",
        )
        runner = self._reset_runner(handler)
        runner.update(obs(2.0, ready=True), snap(2.0))
        (event,) = self.rec.of("reset")
        self.assertEqual(event["result"], "failed")
        # No reset_area on an escalation, so the handler's own reading stands
        # in -- knowing where the reset THOUGHT it was is the whole point.
        self.assertEqual(event["location"], "Silly Street")

    def test_a_handler_publishing_nothing_still_reports_a_reset(self) -> None:
        runner = self._reset_runner(
            ScriptedHandler([HandlerResult.done("done", reset_graph="ttc")])
        )
        runner.update(obs(2.0, ready=True), snap(2.0))
        (event,) = self.rec.of("reset")
        self.assertEqual(event["result"], "done")
        self.assertIsNone(event["location"])


# ---------------------------------------------------------------------------
# 4. Battles
# ---------------------------------------------------------------------------

class BattleEventTests(EmissionTestCase):
    def _into_battle(self, **kwargs):
        runner = self.runner(battle_confirm_ticks=1, **kwargs)
        runner.update(obs(0.0, ready=True))
        self.rec.events.clear()
        runner.update(obs(1.0, battle=True))
        self.assertEqual(runner.state, MissionRunner.BATTLE)
        return runner

    def test_battle_entry_publishes_a_start_naming_where_it_came_from(self):
        self._into_battle()
        (event,) = self.rec.of("battle_start")
        self.assertEqual(event["state_from"], MissionRunner.DRIVING)

    def test_battle_entry_pins_the_video(self) -> None:
        self._into_battle()
        self.assertEqual(len(self.rec.pins), 1)
        self.assertIn("battle", self.rec.pins[0])

    def test_the_inline_fallback_closes_the_fight_it_opened(self) -> None:
        runner = self._into_battle()
        self.rec.events.clear()
        runner.update(obs(2.0, ready=True))
        (event,) = self.rec.of("battle_end")
        self.assertEqual(set(event), {"outcome", "levels", "gags_spent"})
        self.assertEqual(event["outcome"], "signal cleared")

    def test_a_battle_that_times_out_says_so(self) -> None:
        runner = self._into_battle(battle_timeout=5.0)
        runner.update(obs(99.0, battle=True))
        (event,) = self.rec.of("battle_end")
        self.assertEqual(event["outcome"], "timeout")

    def test_only_one_start_per_fight(self) -> None:
        runner = self._into_battle()
        for i in range(5):
            runner.update(obs(2.0 + i, battle=True))
        self.assertEqual(len(self.rec.of("battle_start")), 1)


class GagsSpentTests(unittest.TestCase):
    """`battle_end`'s cost field, which no single object carries today."""

    def test_the_report_wins_when_it_has_the_field(self) -> None:
        report = type("R", (), {"gags_spent": 3})()
        summary = type("S", (), {"spent_gags": [(0, 0)]})()
        self.assertEqual(_gags_spent(report, summary), 3)

    def test_the_summary_is_the_fallback(self) -> None:
        summary = type("S", (), {"spent_gags": [(0, 0), (1, 1)]})()
        self.assertEqual(_gags_spent(object(), summary), 2)

    def test_nothing_known_is_null_not_zero(self) -> None:
        self.assertIsNone(_gags_spent(None, None))
        self.assertIsNone(_gags_spent(object(), object()))

    def test_an_empty_spend_list_is_a_real_zero(self) -> None:
        summary = type("S", (), {"spent_gags": []})()
        self.assertEqual(_gags_spent(object(), summary), 0)


# ---------------------------------------------------------------------------
# 5. Pins -- incidents only
# ---------------------------------------------------------------------------

class PinTriggerTests(EmissionTestCase):
    def test_routine_transitions_do_not_pin(self) -> None:
        runner = self.runner(start_idle=True)
        runner.start()                                  # IDLE -> ACQUIRING
        runner.update(obs(0.0, ready=True))             # ACQUIRING -> DRIVING
        runner.update(obs(1.0, ready=True, arrived=True))   # leg advance
        runner.stop()
        self.assertEqual(self.rec.pins, [])

    def test_an_anomaly_pins_before_the_state_changes(self) -> None:
        runner = self.runner(
            detectors=[OneShotDetector(AnomalyKind.LOW_LAFF, "laff 5/18")]
        )
        runner.update(obs(0.0, ready=True))
        runner.update(obs(1.0, ready=True), snap(1.0))
        self.assertEqual(len(self.rec.pins), 1)
        self.assertIn("LOW_LAFF", self.rec.pins[0])
        self.assertIn("laff 5/18", self.rec.pins[0])

    def test_an_escalation_pins(self) -> None:
        runner = self.runner(
            detectors=[OneShotDetector(AnomalyKind.STALLED)],
            handlers={
                MissionRunner.RECOVER_STUCK: ScriptedHandler(
                    [HandlerResult.escalate("no way out")]
                ),
                MissionRunner.RESET: ScriptedHandler([HandlerResult.busy()]),
            },
        )
        runner.update(obs(0.0, ready=True))
        runner.update(obs(1.0, ready=True), snap(1.0))
        self.rec.pins.clear()
        runner.update(obs(2.0, ready=True), snap(2.0))
        self.assertEqual(len(self.rec.pins), 1)
        self.assertIn("escalated", self.rec.pins[0])
        self.assertIn("no way out", self.rec.pins[0])

    def test_a_mission_failure_pins(self) -> None:
        runner = self.runner(reacquire_timeout=5.0)
        runner.update(obs(0.0))
        runner.update(obs(99.0))
        self.assertEqual(len(self.rec.pins), 1)
        self.assertTrue(self.rec.pins[0].startswith("mission failed"))

    def test_a_requested_reset_pins(self) -> None:
        runner = self.runner()
        runner.request_reset("nothing was ever seen at the NPC")
        self.assertEqual(len(self.rec.pins), 1)
        self.assertIn("nothing was ever seen", self.rec.pins[0])

    def test_a_reset_the_runner_refuses_pins_nothing(self) -> None:
        # request_reset is ignored while a handler state is running; an
        # ignored request is not an incident.
        runner = self.runner(
            detectors=[OneShotDetector(AnomalyKind.STALLED)],
            handlers={
                MissionRunner.RECOVER_STUCK: ScriptedHandler(
                    [HandlerResult.busy()] * 3
                )
            },
        )
        runner.update(obs(0.0, ready=True))
        runner.update(obs(1.0, ready=True), snap(1.0))
        self.rec.pins.clear()
        runner.request_reset("too late")
        self.assertEqual(self.rec.pins, [])


# ---------------------------------------------------------------------------
# 6. Reader refusals
# ---------------------------------------------------------------------------

class CoordinateRefusalTests(unittest.TestCase):
    """The coalescing KEY has to name a kind, never an instance."""

    def test_a_screen_pose_is_not_a_refusal(self) -> None:
        self.assertIsNone(
            coordinate_refusal_reason(Fix(real_ready=True, raw={"x": 1.0}))
        )

    def test_the_four_kinds_are_distinguished(self) -> None:
        self.assertEqual(
            coordinate_refusal_reason(Fix(teleported=True, raw={"x": 1.0})),
            "pose refused as a teleport",
        )
        self.assertEqual(
            coordinate_refusal_reason(Fix(dead_reckoned=True)),
            "bridged by dead reckoning",
        )
        self.assertEqual(
            coordinate_refusal_reason(Fix()), "no rows parsed"
        )
        self.assertEqual(
            coordinate_refusal_reason(Fix(raw={"y": 2.0})), "incomplete rows"
        )

    def test_a_teleport_outranks_the_bridge_that_covers_it(self) -> None:
        # Both flags are set on a refused-and-bridged tick, and "the pose was
        # rejected" is the diagnosis; "a bridge happened" is the consequence.
        fix = Fix(teleported=True, dead_reckoned=True, raw={"x": 1.0})
        self.assertEqual(
            coordinate_refusal_reason(fix), "pose refused as a teleport"
        )

    def test_no_reason_carries_an_instance_value(self) -> None:
        reasons = [
            coordinate_refusal_reason(Fix(teleported=True)),
            coordinate_refusal_reason(Fix(dead_reckoned=True)),
            coordinate_refusal_reason(Fix()),
            coordinate_refusal_reason(Fix(raw={"y": 2.0})),
        ]
        for reason in reasons:
            self.assertFalse(
                any(ch.isdigit() for ch in reason),
                f"{reason!r} carries a number: it would break coalescing",
            )
        self.assertEqual(len(set(reasons)), 4)


class RefusalCoalescingTests(unittest.TestCase):
    """The seam folds a burst; a stable key is what makes that work."""

    def setUp(self) -> None:
        self.rec = FakeRecorder()
        street_runtime.set_active_recorder(self.rec)
        self.addCleanup(street_runtime.set_active_recorder, None)

    def test_the_reader_and_reason_reach_the_recorder_unchanged(self) -> None:
        street_runtime.emit_refusal(
            "coordinate_detector", "no rows parsed", {"rows": []}
        )
        self.assertEqual(
            self.rec.refusals,
            [("coordinate_detector", "no rows parsed", {"rows": []})],
        )

    def test_a_real_recorder_folds_a_burst_on_the_stable_key(self) -> None:
        import tempfile
        import json
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "rec"
            recorder = street_runtime.RunRecorder(
                directory, entry_point="test", argv=["t"], graphs=[],
                mode="flight",
            )
            street_runtime.set_active_recorder(recorder)
            fix = Fix()
            for _ in range(50):
                street_runtime.emit_refusal(
                    "coordinate_detector", coordinate_refusal_reason(fix)
                )
            recorder.close()
            events = [
                json.loads(line)
                for line in (directory / "events.jsonl")
                .read_text(encoding="utf-8").splitlines()
            ]
        refusals = [e for e in events if e["kind"] == "refusal"]
        self.assertEqual(len(refusals), 1)
        self.assertEqual(refusals[0]["data"]["count"], 50)
        self.assertEqual(refusals[0]["data"]["reason"], "no rows parsed")


if __name__ == "__main__":
    unittest.main()
