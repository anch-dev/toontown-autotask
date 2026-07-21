import unittest
from pathlib import Path

import networkx as nx
import numpy as np

from graph_io import load_graph
from navigate_mission import (
    AdjacentTarget,
    LabelTarget,
    Leg,
    MISSIONS,
    Mission,
    MissionRunner,
    Observation,
    adjacent_waypoint,
    black_screen_fraction,
    drive_toward_command,
    is_black_screen,
    loopylane_loop,
)
from street_runtime import CoordinateSmoother


def observation(
    now: float,
    *,
    ready: bool = False,
    arrived: bool = False,
    distance: float | None = None,
    black: bool = False,
) -> Observation:
    return Observation(
        now=now,
        coordinates_ready=ready,
        arrived=arrived,
        distance_to_target=distance,
        black_screen=black,
    )


class BlackScreenTests(unittest.TestCase):
    def test_fully_black_frame(self) -> None:
        frame = np.zeros((60, 80, 3), np.uint8)
        self.assertEqual(black_screen_fraction(frame), 1.0)
        self.assertTrue(is_black_screen(frame))

    def test_gameplay_frame_is_not_black(self) -> None:
        frame = np.full((60, 80, 3), 120, np.uint8)
        self.assertEqual(black_screen_fraction(frame), 0.0)
        self.assertFalse(is_black_screen(frame))

    def test_threshold_is_ninety_five_percent(self) -> None:
        frame = np.zeros((100, 100, 3), np.uint8)
        frame[:6, :, :] = 255  # 94% black
        self.assertFalse(is_black_screen(frame))
        frame[:4, :, :] = 0  # 96% black
        self.assertTrue(is_black_screen(frame))

    def test_single_dark_channel_does_not_count_as_black(self) -> None:
        # Every pixel has one zero channel but none are pure black.
        frame = np.full((10, 10, 3), 200, np.uint8)
        frame[:, :, 0] = 0
        self.assertEqual(black_screen_fraction(frame), 0.0)


class AdjacentWaypointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.loopylane = load_graph(Path("graphs.json"), "loopylane")
        cls.ttc = load_graph(Path("graphs.json"), "ttc")

    def assert_is_street_waypoint_beside(self, graph, label: str) -> None:
        node = adjacent_waypoint(graph, label)
        tunnel = next(
            n for n, d in graph.nodes(data=True) if d.get("label") == label
        )
        self.assertNotEqual(node, tunnel)
        self.assertEqual(graph.nodes[node].get("type", "waypoint"), "waypoint")
        self.assertIn(node, list(graph.neighbors(tunnel)))

    def test_resolves_both_loopylane_tunnel_neighbours(self) -> None:
        for label in ("mml-tunnel", "ttc-tunnel"):
            with self.subTest(label=label):
                self.assert_is_street_waypoint_beside(self.loopylane, label)

    def test_adjacent_target_matches_the_helper(self) -> None:
        self.assertEqual(
            AdjacentTarget("mml-tunnel").resolve(self.loopylane),
            adjacent_waypoint(self.loopylane, "mml-tunnel"),
        )

    def test_label_target_resolves_the_ttc_street_tunnel(self) -> None:
        node = LabelTarget("loopylane").resolve(self.ttc)
        self.assertEqual(self.ttc.nodes[node]["label"], "loopylane")
        self.assertEqual(self.ttc.nodes[node]["type"], "tunnel")

    def test_unknown_label_raises(self) -> None:
        with self.assertRaises(ValueError):
            adjacent_waypoint(self.loopylane, "nowhere-tunnel")

    def test_non_entrance_label_raises(self) -> None:
        graph = nx.Graph()
        graph.add_node(0, pos=(0.0, 0.0), label="spot", type="waypoint")
        graph.add_node(1, pos=(1.0, 0.0), label=None, type="waypoint")
        graph.add_edge(0, 1)
        with self.assertRaises(ValueError):
            adjacent_waypoint(graph, "spot")

    def test_entrance_with_two_neighbours_raises(self) -> None:
        graph = nx.Graph()
        graph.add_node(0, pos=(0.0, 0.0), label="tun", type="tunnel")
        graph.add_node(1, pos=(1.0, 0.0), label=None, type="waypoint")
        graph.add_node(2, pos=(0.0, 1.0), label=None, type="waypoint")
        graph.add_edge(0, 1)
        graph.add_edge(0, 2)
        with self.assertRaises(ValueError):
            adjacent_waypoint(graph, "tun")


class MissionDefinitionTests(unittest.TestCase):
    def test_registry_contains_the_default_mission(self) -> None:
        self.assertIn("loopylane-loop", MISSIONS)
        self.assertEqual(MISSIONS["loopylane-loop"], loopylane_loop)

    def test_loopylane_loop_structure(self) -> None:
        mission = loopylane_loop()
        self.assertEqual(mission.name, "loopylane-loop")
        self.assertEqual(len(mission.legs), 3)
        self.assertEqual(mission.cycle_from, 1)

        first = mission.legs[0]
        self.assertEqual(first.graph_name, "ttc")
        self.assertEqual(first.target, LabelTarget("loopylane"))
        self.assertTrue(first.drive_through)
        self.assertFalse(first.avoidance)

        for leg, entrance in zip(
            mission.legs[1:], ("mml-tunnel", "ttc-tunnel")
        ):
            self.assertEqual(leg.graph_name, "loopylane")
            self.assertEqual(leg.target, AdjacentTarget(entrance))
            self.assertFalse(leg.drive_through)
            self.assertTrue(leg.avoidance)

    def test_loopylane_loop_targets_resolve_against_real_graphs(self) -> None:
        mission = loopylane_loop()
        graphs = {
            name: load_graph(Path("graphs.json"), name)
            for name in {leg.graph_name for leg in mission.legs}
        }
        for leg in mission.legs:
            node = leg.target.resolve(graphs[leg.graph_name])
            node_type = graphs[leg.graph_name].nodes[node].get(
                "type", "waypoint"
            )
            if leg.drive_through:
                self.assertEqual(node_type, "tunnel")
            else:
                # Street legs must never target the tunnel itself: touching
                # it would teleport the toon out of the street.
                self.assertEqual(node_type, "waypoint")

    def test_mission_validation(self) -> None:
        leg = Leg("loopylane", LabelTarget("mml-tunnel"))
        with self.assertRaises(ValueError):
            Mission(name="empty", legs=())
        with self.assertRaises(ValueError):
            Mission(name="bad-cycle", legs=(leg,), cycle_from=1)


class DriveTowardCommandTests(unittest.TestCase):
    """Tunnel entry holds forward and steers with a deadband."""

    def test_aligned_holds_forward_without_steering(self) -> None:
        # Game heading 270 faces math 0 degrees (+X).
        command = drive_toward_command((0.0, 0.0), 270.0, (10.0, 0.0))
        self.assertTrue(command.forward)
        self.assertFalse(command.left)
        self.assertFalse(command.right)
        self.assertFalse(command.arrived)
        self.assertAlmostEqual(command.heading_error, 0.0)
        self.assertAlmostEqual(command.distance_to_target, 10.0)

    def test_target_to_the_left_steers_left_but_keeps_forward(self) -> None:
        command = drive_toward_command((0.0, 0.0), 270.0, (0.0, 10.0))
        self.assertTrue(command.forward)
        self.assertTrue(command.left)
        self.assertFalse(command.right)
        self.assertAlmostEqual(command.heading_error, 90.0)

    def test_target_to_the_right_steers_right(self) -> None:
        command = drive_toward_command((0.0, 0.0), 270.0, (0.0, -10.0))
        self.assertTrue(command.forward)
        self.assertTrue(command.right)
        self.assertFalse(command.left)

    def test_error_inside_deadband_does_not_steer(self) -> None:
        command = drive_toward_command((0.0, 0.0), 265.0, (10.0, 0.0))
        self.assertTrue(command.forward)
        self.assertFalse(command.left)
        self.assertFalse(command.right)


def two_leg_street_mission() -> Mission:
    return Mission(
        name="street-only",
        legs=(
            Leg("loopylane", AdjacentTarget("mml-tunnel")),
            Leg("loopylane", AdjacentTarget("ttc-tunnel")),
        ),
    )


class MissionRunnerTests(unittest.TestCase):
    def make_runner(self, mission: Mission | None = None) -> MissionRunner:
        return MissionRunner(mission or loopylane_loop())

    def test_starts_waiting_for_coordinates(self) -> None:
        runner = self.make_runner()
        directive = runner.update(observation(0.0))
        self.assertEqual(directive.state, MissionRunner.ACQUIRING)
        self.assertEqual(directive.status, "WAITING FOR COORDINATES")
        self.assertEqual(directive.leg_index, 0)
        self.assertFalse(directive.release_keys)

    def test_coordinate_lock_starts_driving(self) -> None:
        runner = self.make_runner()
        directive = runner.update(observation(0.0, ready=True))
        self.assertEqual(directive.state, MissionRunner.DRIVING)
        self.assertEqual(directive.status, "DRIVING")

    def test_no_lock_at_start_fails_after_the_reacquire_timeout(self) -> None:
        runner = self.make_runner()
        runner.update(observation(0.0))
        directive = runner.update(observation(14.9))
        self.assertEqual(directive.state, MissionRunner.ACQUIRING)
        directive = runner.update(observation(15.0))
        self.assertEqual(directive.state, MissionRunner.FAILED)
        self.assertTrue(directive.release_keys)
        self.assertIn("no coordinate lock", directive.failure)

    def test_arrival_on_a_drive_through_leg_enters_the_tunnel(self) -> None:
        runner = self.make_runner()
        runner.update(observation(0.0, ready=True))
        directive = runner.update(observation(1.0, ready=True, arrived=True))
        self.assertEqual(directive.state, MissionRunner.ENTERING_TUNNEL)
        self.assertEqual(directive.status, "ENTERING TUNNEL")
        self.assertTrue(directive.hold_forward)
        self.assertTrue(directive.suppress_coordinate_loss)
        self.assertFalse(directive.release_keys)
        self.assertEqual(directive.leg_index, 0)

    def test_black_screen_in_the_tunnel_starts_the_transition(self) -> None:
        runner = self.make_runner()
        runner.update(observation(0.0, ready=True))
        runner.update(observation(1.0, ready=True, arrived=True))
        directive = runner.update(observation(2.0, black=True))
        self.assertEqual(directive.state, MissionRunner.TRANSITION)
        self.assertEqual(
            directive.status, "TRANSITION - WAITING FOR COORDINATES"
        )
        self.assertTrue(directive.release_keys)
        self.assertTrue(directive.reset_coordinates)
        self.assertTrue(directive.graph_changed)
        self.assertTrue(directive.needs_replan)
        self.assertFalse(directive.hold_forward)
        self.assertEqual(directive.leg_index, 1)
        self.assertEqual(directive.leg.graph_name, "loopylane")

    def test_one_shot_flags_clear_on_the_next_tick(self) -> None:
        runner = self.make_runner()
        runner.update(observation(0.0, ready=True))
        runner.update(observation(1.0, ready=True, arrived=True))
        runner.update(observation(2.0, black=True))
        directive = runner.update(observation(2.1, black=True))
        self.assertFalse(directive.reset_coordinates)
        self.assertFalse(directive.graph_changed)
        self.assertFalse(directive.needs_replan)

    def test_early_black_screen_on_a_drive_through_leg_advances(self) -> None:
        # The tunnel can trigger before the follower's arrival radius does.
        runner = self.make_runner()
        runner.update(observation(0.0, ready=True))
        directive = runner.update(observation(1.0, black=True))
        self.assertEqual(directive.state, MissionRunner.TRANSITION)
        self.assertEqual(directive.leg_index, 1)

    def test_transition_grace_expires_after_two_seconds(self) -> None:
        runner = self.make_runner()
        runner.update(observation(0.0, ready=True))
        runner.update(observation(1.0, ready=True, arrived=True))
        runner.update(observation(2.0, black=True))
        directive = runner.update(observation(3.9))
        self.assertTrue(directive.suppress_coordinate_loss)
        directive = runner.update(observation(4.1))
        self.assertEqual(directive.state, MissionRunner.TRANSITION)
        self.assertFalse(directive.suppress_coordinate_loss)

    def test_reacquiring_after_the_transition_resumes_driving(self) -> None:
        runner = self.make_runner()
        runner.update(observation(0.0, ready=True))
        runner.update(observation(1.0, ready=True, arrived=True))
        runner.update(observation(2.0, black=True))
        directive = runner.update(observation(5.0, ready=True))
        self.assertEqual(directive.state, MissionRunner.DRIVING)
        self.assertEqual(directive.leg_index, 1)

    def test_coordinates_never_reacquired_fails_after_fifteen_seconds(
        self,
    ) -> None:
        runner = self.make_runner()
        runner.update(observation(0.0, ready=True))
        runner.update(observation(1.0, ready=True, arrived=True))
        runner.update(observation(2.0, black=True))
        directive = runner.update(observation(16.9))
        self.assertEqual(directive.state, MissionRunner.TRANSITION)
        directive = runner.update(observation(17.0))
        self.assertEqual(directive.state, MissionRunner.FAILED)
        self.assertTrue(directive.release_keys)
        self.assertIn("no coordinate lock", directive.failure)

    def test_street_legs_cycle_without_transitions(self) -> None:
        runner = self.make_runner()
        runner.update(observation(0.0, ready=True))
        runner.update(observation(1.0, ready=True, arrived=True))
        runner.update(observation(2.0, black=True))
        runner.update(observation(5.0, ready=True))  # leg 1 driving

        directive = runner.update(observation(6.0, ready=True, arrived=True))
        self.assertEqual(directive.state, MissionRunner.DRIVING)
        self.assertEqual(directive.leg_index, 2)
        self.assertTrue(directive.needs_replan)
        self.assertFalse(directive.graph_changed)
        self.assertFalse(directive.reset_coordinates)

        directive = runner.update(observation(7.0, ready=True, arrived=True))
        self.assertEqual(directive.state, MissionRunner.DRIVING)
        self.assertEqual(directive.leg_index, 1)  # cycled back
        self.assertTrue(directive.needs_replan)

        directive = runner.update(observation(8.0, ready=True, arrived=True))
        self.assertEqual(directive.leg_index, 2)

    def test_unexpected_black_screen_on_a_street_leg_fails(self) -> None:
        runner = self.make_runner(two_leg_street_mission())
        runner.update(observation(0.0, ready=True))
        directive = runner.update(observation(1.0, black=True))
        self.assertEqual(directive.state, MissionRunner.FAILED)
        self.assertTrue(directive.release_keys)
        self.assertIn("unexpected zone transition", directive.failure)

    def test_stuck_without_progress_fails_after_twenty_seconds(self) -> None:
        runner = self.make_runner(two_leg_street_mission())
        runner.update(observation(0.0, ready=True))
        runner.update(observation(0.1, ready=True, distance=50.0))
        directive = runner.update(observation(19.9, ready=True, distance=50.0))
        self.assertEqual(directive.state, MissionRunner.DRIVING)
        directive = runner.update(observation(20.1, ready=True, distance=50.0))
        self.assertEqual(directive.state, MissionRunner.FAILED)
        self.assertTrue(directive.release_keys)
        self.assertIn("no progress", directive.failure)

    def test_progress_resets_the_stuck_timer(self) -> None:
        runner = self.make_runner(two_leg_street_mission())
        runner.update(observation(0.0, ready=True))
        runner.update(observation(0.1, ready=True, distance=50.0))
        runner.update(observation(15.0, ready=True, distance=40.0))
        directive = runner.update(observation(30.0, ready=True, distance=40.0))
        self.assertEqual(directive.state, MissionRunner.DRIVING)
        directive = runner.update(observation(35.1, ready=True, distance=40.0))
        self.assertEqual(directive.state, MissionRunner.FAILED)

    def test_tunnel_entry_without_a_black_screen_times_out(self) -> None:
        runner = self.make_runner()
        runner.update(observation(0.0, ready=True))
        runner.update(observation(1.0, ready=True, arrived=True))
        directive = runner.update(observation(20.9, ready=True, arrived=True))
        self.assertEqual(directive.state, MissionRunner.ENTERING_TUNNEL)
        directive = runner.update(observation(21.0, ready=True, arrived=True))
        self.assertEqual(directive.state, MissionRunner.FAILED)
        self.assertTrue(directive.release_keys)
        self.assertIn("zone transition", directive.failure)

    def test_non_cycling_mission_completes_after_the_last_leg(self) -> None:
        runner = self.make_runner(two_leg_street_mission())
        runner.update(observation(0.0, ready=True))
        directive = runner.update(observation(1.0, ready=True, arrived=True))
        self.assertEqual(directive.state, MissionRunner.DRIVING)
        self.assertEqual(directive.leg_index, 1)
        directive = runner.update(observation(2.0, ready=True, arrived=True))
        self.assertEqual(directive.state, MissionRunner.DONE)
        self.assertTrue(directive.release_keys)
        self.assertIsNone(directive.failure)
        # Terminal states stay terminal.
        directive = runner.update(observation(3.0, ready=True))
        self.assertEqual(directive.state, MissionRunner.DONE)
        self.assertTrue(directive.release_keys)

    def test_failure_is_terminal(self) -> None:
        runner = self.make_runner(two_leg_street_mission())
        runner.update(observation(0.0, ready=True))
        runner.update(observation(1.0, black=True))
        directive = runner.update(observation(2.0, ready=True))
        self.assertEqual(directive.state, MissionRunner.FAILED)
        self.assertTrue(directive.release_keys)


class CoordinateSmootherTests(unittest.TestCase):
    """The transition rule: reset, then five fresh samples before planning."""

    def sample(self, x: float, y: float, h: float) -> dict[str, float]:
        return {"x": x, "y": y, "h": h}

    def test_five_samples_produce_a_smoothed_fix(self) -> None:
        smoother = CoordinateSmoother()
        for index in range(4):
            fix = smoother.update(self.sample(float(index), 0.0, 10.0), 0.0)
            self.assertFalse(fix.ready)
        fix = smoother.update(self.sample(4.0, 0.0, 10.0), 0.0)
        self.assertTrue(fix.ready)
        self.assertEqual(fix.position, (2.0, 0.0))
        self.assertAlmostEqual(fix.heading, 10.0)

    def test_loss_clears_samples_after_a_quarter_second(self) -> None:
        smoother = CoordinateSmoother()
        for index in range(5):
            smoother.update(self.sample(float(index), 0.0, 10.0), 0.0)
        fix = smoother.update({}, 1.0)
        self.assertFalse(fix.lost)  # first miss starts the loss clock
        self.assertEqual(fix.status, "COORDINATES DEGRADED")
        fix = smoother.update({}, 1.3)
        self.assertTrue(fix.lost)
        self.assertEqual(fix.status, "COORDINATES LOST")
        self.assertFalse(fix.ready)

    def test_missing_heading_uses_the_cache(self) -> None:
        smoother = CoordinateSmoother()
        smoother.update(self.sample(0.0, 0.0, 45.0), 0.0)
        fix = smoother.update({"x": 1.0, "y": 0.0}, 0.1)
        self.assertTrue(fix.used_cached_heading)
        self.assertEqual(fix.coordinate["h"], 45.0)

    def test_reset_forgets_samples_and_cached_heading(self) -> None:
        smoother = CoordinateSmoother()
        for index in range(5):
            smoother.update(self.sample(float(index), 0.0, 10.0), 0.0)
        smoother.reset()
        # After a zone transition the cached heading must not leak into the
        # new coordinate frame.
        fix = smoother.update({"x": 1.0, "y": 2.0}, 1.0)
        self.assertFalse(fix.used_cached_heading)
        self.assertFalse(fix.ready)
        self.assertEqual(len(smoother.samples), 0)


if __name__ == "__main__":
    unittest.main()
