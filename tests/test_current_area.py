"""Tests for the ground-truth CurrentArea: where the toon IS, decoupled from
which mission leg is active.

CurrentArea is updated by ground truth in priority order (book reset > tunnel
transition > mission start); the dashboard follows it (even when it differs
from the active leg's graph -- the live "graph not updated to the playground on
return" complaint); planning reconciles the active leg against it; and it is
surfaced additively on BotStatus + per-tick telemetry.

Everything here is synthetic (no live graphs.json content is asserted): the
MissionRunner is a pure state machine over graph *names*, so these tests never
load a graph. The one telemetry round-trip uses the RunRecorder directly.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ttbot.mission.mission_contracts import (
    AnomalyEvent,
    AnomalyKind,
    BaseStateHandler,
    BotStatus,
    HandlerResult,
    TickSnapshot,
)
from ttbot.mission.navigate_mission import (
    AdjacentTarget,
    CurrentArea,
    Leg,
    Mission,
    MissionRunner,
    Observation,
    area_display_name,
    dashboard_graph_key,
    loopylane_loop,
)
from ttbot.dashboard.navigation_visualizer import area_status_text


# ---------------------------------------------------------------------------
# helpers / fakes
# ---------------------------------------------------------------------------

def obs(now, *, ready=False, arrived=False, black=False, battle=False):
    return Observation(
        now=now,
        coordinates_ready=ready,
        arrived=arrived,
        black_screen=black,
        battle=battle,
    )


def snap(now, *, state="DRIVING", ready=False, black=False, battle=False):
    return TickSnapshot(
        now=now,
        state=state,
        leg_index=0,
        leg_description="leg",
        coordinates_ready=ready,
        black_screen=black,
        battle=battle,
    )


def street_mission() -> Mission:
    """A street-only mission with NO playground leg (a pure shuttle)."""
    return Mission(
        name="street-only",
        legs=(
            Leg("loopylane", AdjacentTarget("mml-tunnel")),
            Leg("loopylane", AdjacentTarget("ttc-tunnel")),
        ),
        cycle_from=0,
    )


class OneShotDetector:
    def __init__(self, kind: AnomalyKind) -> None:
        self.kind = kind
        self._fired = False

    def check(self, snapshot):
        if self._fired:
            return None
        self._fired = True
        return AnomalyEvent(self.kind, detail="test")


class ScriptedHandler(BaseStateHandler):
    def __init__(self, results):
        self.results = list(results)

    def step(self, snapshot):
        return self.results.pop(0) if self.results else HandlerResult.busy()


# ---------------------------------------------------------------------------
# seeding + tunnel transitions
# ---------------------------------------------------------------------------

class SeedAndTransitionTests(unittest.TestCase):
    def test_seeded_from_leg_zero_at_construction(self) -> None:
        runner = MissionRunner(loopylane_loop())  # leg 0 = ttc
        self.assertEqual(runner.current_area.graph_key, "ttc")
        self.assertEqual(runner.current_area.name, "Toontown Central")
        self.assertEqual(runner.current_area.source, CurrentArea.SOURCE_START)

    def test_tunnel_transition_moves_area_to_next_leg_graph(self) -> None:
        runner = MissionRunner(loopylane_loop())
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))  # DRIVING
        # leg 0 (ttc) is drive_through: a black screen while driving it is the
        # tunnel firing -> advance via transition into loopylane.
        runner.update(obs(1.0, black=True), snap(1.0, black=True))
        self.assertEqual(runner.leg.graph_name, "loopylane")
        self.assertEqual(runner.current_area.graph_key, "loopylane")
        self.assertEqual(
            runner.current_area.source, CurrentArea.SOURCE_TRANSITION
        )
        self.assertEqual(runner.current_area.since, 1.0)

    def test_load_mission_reseeds_area(self) -> None:
        runner = MissionRunner(loopylane_loop())
        runner.load_mission(street_mission())
        self.assertEqual(runner.current_area.graph_key, "loopylane")
        self.assertEqual(runner.current_area.source, CurrentArea.SOURCE_START)


# ---------------------------------------------------------------------------
# reset ground truth (highest priority) + dashboard-follows-area
# ---------------------------------------------------------------------------

class ResetGroundTruthTests(unittest.TestCase):
    def _reset_from_street(self, handler) -> MissionRunner:
        runner = MissionRunner(
            street_mission(),
            # COORDS_LOST: the anomaly that still targets RESET directly
            # (STALLED detours through unstick recovery first).
            detectors=[OneShotDetector(AnomalyKind.COORDS_LOST)],
            handlers={MissionRunner.RESET: handler},
        )
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))  # DRIVING
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))  # -> RESET
        self.assertEqual(runner.state, MissionRunner.RESET)
        return runner

    def test_reset_sets_area_even_without_a_leg_on_that_graph(self) -> None:
        # The user's exact complaint: a street-only mission resets to the TTC
        # playground. The mission has NO ttc leg, yet the toon IS in ttc, so
        # CurrentArea must become ttc and the dashboard must follow it.
        handler = ScriptedHandler(
            [HandlerResult.done("home", reset_graph="ttc",
                                reset_area="Toontown Central")]
        )
        runner = self._reset_from_street(handler)
        directive = runner.update(obs(2.0), snap(2.0, state="RESET"))
        self.assertEqual(runner.state, MissionRunner.IDLE)
        self.assertFalse(directive.controls_enabled)
        self.assertIsNone(directive.failure)
        # Ground truth: area is the playground, not the (unchanged) street leg.
        self.assertEqual(runner.current_area.graph_key, "ttc")
        self.assertEqual(runner.current_area.name, "Toontown Central")
        self.assertEqual(runner.current_area.source, CurrentArea.SOURCE_RESET)
        self.assertEqual(runner.leg.graph_name, "loopylane")  # leg untouched
        # The dashboard-follow decision picks the playground over the leg graph.
        self.assertEqual(
            dashboard_graph_key(runner.current_area, "loopylane"), "ttc"
        )

    def test_ungraphed_reset_keeps_name_and_flags_ungraphed(self) -> None:
        # An ungraphed playground: the book still read the name, but there is
        # no graph. Area name is set, graph_key is None, and the dashboard keeps
        # the last graph (does not lie) while the status line flags it.
        handler = ScriptedHandler(
            [HandlerResult.done("home", reset_graph=None,
                                reset_area="Daisy Gardens")]
        )
        runner = self._reset_from_street(handler)
        runner.update(obs(2.0), snap(2.0, state="RESET"))
        self.assertIsNone(runner.current_area.graph_key)
        self.assertEqual(runner.current_area.name, "Daisy Gardens")
        self.assertEqual(runner.current_area.source, CurrentArea.SOURCE_RESET)
        self.assertEqual(
            dashboard_graph_key(runner.current_area, "loopylane"), "loopylane"
        )
        line = area_status_text(runner.status())
        self.assertIn("Daisy Gardens", line)
        self.assertIn("(ungraphed)", line)

    def test_start_preserves_reset_established_area(self) -> None:
        # After a reset parks in the playground, pressing START must not clobber
        # the ground-truth area with the (street) active leg's graph.
        handler = ScriptedHandler(
            [HandlerResult.done("home", reset_graph="ttc",
                                reset_area="Toontown Central")]
        )
        runner = self._reset_from_street(handler)
        runner.update(obs(2.0), snap(2.0, state="RESET"))  # -> IDLE, area ttc
        runner.start()
        self.assertEqual(runner.current_area.graph_key, "ttc")
        self.assertEqual(runner.current_area.source, CurrentArea.SOURCE_RESET)


# ---------------------------------------------------------------------------
# planning consults CurrentArea (ACQUIRING reconciliation)
# ---------------------------------------------------------------------------

class ReconcileTests(unittest.TestCase):
    def test_mismatch_with_a_matching_leg_moves_the_pointer(self) -> None:
        # Area says loopylane but the active leg (leg 0) is ttc: the mission
        # HAS a loopylane leg, so ACQUIRING moves the pointer there and drives
        # it -- without dropping the freshly locked coordinates.
        runner = MissionRunner(loopylane_loop())  # leg 0 ttc, legs 1-2 loopy
        runner._set_current_area(
            "loopylane", source=CurrentArea.SOURCE_RESET, now=0.0
        )
        directive = runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        self.assertEqual(runner.leg_index, 1)
        self.assertEqual(runner.leg.graph_name, "loopylane")
        self.assertTrue(directive.needs_replan)
        self.assertTrue(directive.graph_changed)
        self.assertFalse(directive.reset_coordinates)  # in-frame, keep samples

    def test_mismatch_without_a_matching_leg_parks_in_idle(self) -> None:
        # Area says ttc but a street-only mission has no ttc leg: park in IDLE
        # with a clean stop rather than plan in the wrong frame and fail.
        runner = MissionRunner(street_mission())
        runner._set_current_area(
            "ttc", source=CurrentArea.SOURCE_RESET, now=0.0
        )
        directive = runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.IDLE)
        self.assertFalse(directive.controls_enabled)
        self.assertIsNone(directive.failure)
        self.assertTrue(directive.release_keys)

    def test_a_street_with_no_leg_returns_to_the_playground(self) -> None:
        # A wrong TUNNEL is the case: the toon is on a real, drivable street
        # that this mission simply never visits. Parking there is a silent
        # stop in a perfectly recoverable position -- the book puts the toon
        # somewhere every mission can be replanned from, and the executor's
        # post-reset resume does the replanning.
        handler = BaseStateHandler()
        runner = MissionRunner(
            street_mission(),                      # loopylane legs only
            handlers={MissionRunner.RESET: handler},
            playground_of=lambda key: "ttc",       # ...so punchline is a STREET
        )
        runner._set_current_area(
            "punchlineplace", source=CurrentArea.SOURCE_RESET, now=0.0
        )
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.RESET)
        self.assertEqual(runner.reset_context,
                         "requested:the mission has no leg on punchlineplace")

    def test_it_asks_once_per_area_not_once_per_tick(self) -> None:
        handler = BaseStateHandler()
        runner = MissionRunner(
            street_mission(),
            handlers={MissionRunner.RESET: handler},
            playground_of=lambda key: "ttc",
        )
        runner._set_current_area(
            "punchlineplace", source=CurrentArea.SOURCE_RESET, now=0.0
        )
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        runner.state = MissionRunner.ACQUIRING          # pretend it came back
        runner.update(obs(2.0, ready=True), snap(2.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.IDLE)

    def test_a_playground_with_no_leg_still_parks(self) -> None:
        # Back to Playground is not drawn in a playground (FM-31), so asking
        # for one there buys the Go Home detour to reach a place the toon is
        # already standing in -- and a toon in a playground is by definition
        # somewhere the next task can start.
        runner = MissionRunner(
            street_mission(),
            handlers={MissionRunner.RESET: BaseStateHandler()},
            playground_of=lambda key: key,
        )
        runner._set_current_area(
            "ttc", source=CurrentArea.SOURCE_RESET, now=0.0
        )
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.IDLE)

    def test_without_a_reset_handler_it_parks_as_before(self) -> None:
        runner = MissionRunner(street_mission(),
                               playground_of=lambda key: "ttc")
        runner._set_current_area(
            "punchlineplace", source=CurrentArea.SOURCE_RESET, now=0.0
        )
        runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.IDLE)

    def test_matching_area_drives_normally(self) -> None:
        runner = MissionRunner(street_mission())  # area seeded loopylane
        directive = runner.update(obs(1.0, ready=True), snap(1.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        self.assertEqual(runner.leg_index, 0)

    def test_reconcile_skipped_without_a_snapshot(self) -> None:
        # Backward compatibility: with no snapshot (the pure state-machine
        # tests) reconciliation never runs, even on a mismatch.
        runner = MissionRunner(street_mission())
        runner._set_current_area(
            "ttc", source=CurrentArea.SOURCE_RESET, now=0.0
        )
        runner.update(obs(1.0, ready=True))  # no snapshot
        self.assertEqual(runner.state, MissionRunner.DRIVING)


# ---------------------------------------------------------------------------
# BotStatus + status line rendering
# ---------------------------------------------------------------------------

class StatusExposureTests(unittest.TestCase):
    def test_status_exposes_area_fields_and_age(self) -> None:
        runner = MissionRunner(loopylane_loop())
        runner.update(obs(0.0, ready=True), snap(0.0, ready=True))  # DRIVING
        runner.update(obs(1.0, black=True), snap(1.0, black=True))  # -> loopy
        status = runner.update(obs(6.0), snap(6.0)) and runner.status()
        self.assertEqual(status.area_graph, "loopylane")
        self.assertEqual(status.area_name, "Loopy Lane")
        self.assertEqual(status.area_source, CurrentArea.SOURCE_TRANSITION)
        # since=1.0, last update now=6.0 -> age 5s.
        self.assertAlmostEqual(status.area_age, 5.0)

    def test_area_status_text_variants(self) -> None:
        self.assertIsNone(area_status_text(BotStatus(state="IDLE",
                                                     controls_enabled=False)))
        graphed = area_status_text(
            BotStatus(state="DRIVING", controls_enabled=True,
                      area_name="Toontown Central", area_graph="ttc",
                      area_source="reset", area_age=3.0)
        )
        self.assertIn("Toontown Central", graphed)
        self.assertIn("[ttc]", graphed)
        self.assertIn("via reset", graphed)
        ungraphed = area_status_text(
            BotStatus(state="IDLE", controls_enabled=False,
                      area_name="Daisy Gardens", area_graph=None,
                      area_source="reset")
        )
        self.assertIn("(ungraphed)", ungraphed)

    def test_area_display_name_falls_back_to_key(self) -> None:
        self.assertEqual(area_display_name("ttc"), "Toontown Central")
        self.assertEqual(area_display_name("mysterystreet"), "mysterystreet")
        self.assertIsNone(area_display_name(None))


# ---------------------------------------------------------------------------
# telemetry additive round-trip
# ---------------------------------------------------------------------------

class TelemetryTests(unittest.TestCase):
    def test_current_area_round_trips_in_telemetry(self) -> None:
        from ttbot.mission.street_runtime import RunRecorder

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "rec"
            recorder = RunRecorder(
                directory,
                entry_point="test",
                argv=["t"],
                frame_fps=1000.0,
                graphs=["ttc"],
                panel_roi=(0, 0, 1, 1),
            )
            recorder.record_tick(
                status="IDLE",
                current_area={
                    "graph": "ttc",
                    "name": "Toontown Central",
                    "source": "reset",
                },
            )
            recorder.close()
            lines = (directory / "telemetry.jsonl").read_text().splitlines()
            tick = json.loads(lines[0])
            self.assertEqual(tick["current_area"]["graph"], "ttc")
            self.assertEqual(tick["current_area"]["name"], "Toontown Central")
            self.assertEqual(tick["current_area"]["source"], "reset")


class ObservationsOutrankGuesses(unittest.TestCase):
    """Precedence is enforced INSIDE _set_current_area, not at call sites.

    Regression for a bug that recurred twice: the "don't downgrade ground
    truth" rule originally lived only in ``start()``, so ``load_mission`` --
    added later -- silently re-seeded the area from the new mission's leg 0.
    Selecting a task therefore threw away the INIT book reading, turning
    "Toontown Central / Playground" back into a bare "Toontown Central".

    Mission structure is NOT evidence about where a toon stands. Only the book
    reading (init/reset) and an observed tunnel transition are.
    """

    @staticmethod
    def mission(graphs):
        return Mission(
            name="t",
            legs=tuple(Leg(g, AdjacentTarget("x")) for g in graphs),
        )

    def runner(self):
        return MissionRunner(self.mission(["ttc", "loopylane"]))

    def observed(self, r):
        r.adopt_area("ttc", "Toontown Central / Playground", source="init")
        return r

    def test_load_mission_does_not_downgrade_an_observed_area(self):
        r = self.observed(self.runner())
        r.load_mission(self.mission(["loopylane", "ttc"]))
        self.assertEqual(r.current_area.name, "Toontown Central / Playground")
        self.assertEqual(r.current_area.graph_key, "ttc")
        self.assertEqual(r.current_area.source, "init")

    def test_start_does_not_downgrade_an_observed_area(self):
        r = self.observed(self.runner())
        r.stop()
        r.start()
        self.assertEqual(r.current_area.name, "Toontown Central / Playground")

    def test_a_guess_still_fills_a_vacuum(self):
        """With nothing observed, leg 0 remains the best available guess."""
        r = self.runner()
        self.assertIn(r.current_area.source,
                      (CurrentArea.SOURCE_START, CurrentArea.SOURCE_UNKNOWN))
        r.load_mission(self.mission(["loopylane"]))
        self.assertEqual(r.current_area.graph_key, "loopylane")

    def test_a_tunnel_transition_overrides_an_observation(self):
        """An observed move must win -- the toon really did change zone."""
        r = self.observed(self.runner())
        r._advance(1.0, via_transition=True)
        self.assertEqual(r.current_area.graph_key, "loopylane")
        self.assertEqual(r.current_area.source, CurrentArea.SOURCE_TRANSITION)

    def test_a_reset_reading_overrides_an_earlier_observation(self):
        r = self.observed(self.runner())
        r._set_current_area("ttc", name="Toontown Central / Playground",
                            source=CurrentArea.SOURCE_RESET, now=2.0)
        self.assertEqual(r.current_area.source, CurrentArea.SOURCE_RESET)

    def test_the_dashboard_row_keeps_the_sub_location(self):
        from ttbot.dashboard.dashboard_ui import area_line

        r = self.observed(self.runner())
        r.load_mission(self.mission(["loopylane"]))
        text, _colour = area_line(r.status())
        self.assertIn("Playground", text)


if __name__ == "__main__":
    unittest.main()
