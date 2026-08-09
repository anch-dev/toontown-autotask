import unittest

from ttbot.paths import GRAPHS_JSON
from pathlib import Path

import cv2 as cv
import networkx as nx
import numpy as np

from ttbot.navigation.cog_avoidance import AvoidanceState
from ttbot.navigation.door_avoidance import DoorGuard
from ttbot.navigation.graph_io import load_graph
from ttbot.navigation.navigation import ControlCommand, PathFollower
from ttbot.mission.navigate_mission import (
    AdjacentTarget,
    BookProgressProbe,
    DEFAULT_MISSION,
    LabelTarget,
    Leg,
    MISSIONS,
    Mission,
    MissionRunner,
    Observation,
    STREET_GRAPH_MISSIONS,
    adjacent_waypoint,
    auto_requested,
    build_parser,
    black_screen_fraction,
    drive_toward_command,
    is_battle_frame,
    is_black_screen,
    loopylane_loop,
    loopylane_shuttle,
    slot_progress,
    task_on_page,
)
from ttbot.mission.street_runtime import (
    CogPipeline,
    CoordinateSmoother,
    bias_and_guard,
    circular_mean,
    door_guard_record,
    signed_heading_delta,
)


def observation(
    now: float,
    *,
    ready: bool = False,
    arrived: bool = False,
    distance: float | None = None,
    black: bool = False,
    battle: bool = False,
    panel_blocked: bool = False,
    margin: float | None = None,
) -> Observation:
    return Observation(
        now=now,
        coordinates_ready=ready,
        arrived=arrived,
        distance_to_target=distance,
        black_screen=black,
        battle=battle,
        panel_blocked=panel_blocked,
        # None by default on purpose: it is what the live loop reports for
        # every zone with no extracted world and every tick with no pose, and
        # it must mean "behave as before the boundary gate existed" -- so every
        # other test in this file goes on measuring the old behaviour.
        boundary_margin=margin,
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
        cls.loopylane = load_graph(GRAPHS_JSON, "loopylane")
        cls.ttc = load_graph(GRAPHS_JSON, "ttc")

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
            name: load_graph(GRAPHS_JSON, name)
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

    def test_registry_contains_the_shuttle_mission(self) -> None:
        self.assertIn("loopylane-shuttle", MISSIONS)
        self.assertEqual(MISSIONS["loopylane-shuttle"], loopylane_shuttle)

    def test_loopylane_shuttle_structure(self) -> None:
        mission = loopylane_shuttle()
        self.assertEqual(mission.name, "loopylane-shuttle")
        self.assertEqual(len(mission.legs), 2)
        # No Toontown Central leg: the whole mission cycles from the start.
        self.assertEqual(mission.cycle_from, 0)

        for leg, entrance in zip(mission.legs, ("mml-tunnel", "ttc-tunnel")):
            self.assertEqual(leg.graph_name, "loopylane")
            self.assertEqual(leg.target, AdjacentTarget(entrance))
            self.assertFalse(leg.drive_through)
            self.assertTrue(leg.avoidance)

    def test_loopylane_shuttle_matches_the_loop_mission_street_legs(
        self,
    ) -> None:
        # Same waypoints as the street portion of loopylane-loop: no
        # separately-drifting leg definitions.
        self.assertEqual(loopylane_shuttle().legs, loopylane_loop().legs[1:])

    def test_loopylane_shuttle_honours_a_custom_street_graph(self) -> None:
        mission = loopylane_shuttle("loopylane-danger")
        for leg in mission.legs:
            self.assertEqual(leg.graph_name, "loopylane-danger")

    def test_loopylane_shuttle_targets_resolve_against_real_graphs(self) -> None:
        mission = loopylane_shuttle()
        graph = load_graph(GRAPHS_JSON, "loopylane")
        for leg in mission.legs:
            node = leg.target.resolve(graph)
            # Street legs must never target the tunnel itself: touching it
            # would teleport the toon out of the street.
            self.assertEqual(
                graph.nodes[node].get("type", "waypoint"), "waypoint"
            )

    def test_street_graph_missions_registry(self) -> None:
        # Every mission accepting --street-graph is reachable and produces a
        # mission on the requested graph.
        for name, factory in STREET_GRAPH_MISSIONS.items():
            with self.subTest(mission=name):
                mission = factory("loopylane-danger")
                self.assertTrue(
                    any(
                        leg.graph_name == "loopylane-danger"
                        for leg in mission.legs
                    )
                )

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
        # t=4.5, not 4.1: the grace expires at 4.0 but the forward recovery is
        # due at 3.5 and ALSO suppresses the loss while it drives, so the tick
        # that proves the grace is gone has to be one the recovery is not
        # holding a key on (FM-16's sprint holds forward 0.2-0.8 s per gesture).
        directive = runner.update(observation(4.5))
        self.assertEqual(directive.state, MissionRunner.TRANSITION)
        self.assertFalse(directive.wiggle_forward)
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

    def test_loopylane_shuttle_cycles_between_both_legs_from_the_start(
        self,
    ) -> None:
        # No ttc leg: leg 0 begins in ACQUIRING as usual (the toon is
        # assumed to already be on the street) and arrival immediately
        # cycles back and forth between the two tunnels' waypoints.
        runner = self.make_runner(loopylane_shuttle())
        directive = runner.update(observation(0.0, ready=True))
        self.assertEqual(directive.state, MissionRunner.DRIVING)
        self.assertEqual(directive.leg_index, 0)

        directive = runner.update(observation(1.0, ready=True, arrived=True))
        self.assertEqual(directive.state, MissionRunner.DRIVING)
        self.assertEqual(directive.leg_index, 1)
        self.assertTrue(directive.needs_replan)
        self.assertFalse(directive.graph_changed)
        self.assertFalse(directive.reset_coordinates)

        directive = runner.update(observation(2.0, ready=True, arrived=True))
        self.assertEqual(directive.leg_index, 0)  # cycled back

        directive = runner.update(observation(3.0, ready=True, arrived=True))
        self.assertEqual(directive.leg_index, 1)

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

    def test_missed_tunnel_replans_same_leg_in_normal_driving(self) -> None:
        runner = self.make_runner()
        runner.update(observation(0.0, ready=True))
        runner.update(observation(1.0, ready=True, arrived=True))

        directive = runner.update(
            observation(2.0, ready=True, distance=14.1)
        )

        self.assertEqual(directive.state, MissionRunner.DRIVING)
        self.assertEqual(directive.leg_index, 0)
        self.assertTrue(directive.release_keys)
        self.assertTrue(directive.needs_replan)
        self.assertFalse(directive.hold_forward)
        self.assertFalse(directive.suppress_coordinate_loss)
        self.assertIsNone(directive.failure)

    def test_tunnel_entry_does_not_flap_near_the_arrival_boundary(self) -> None:
        runner = self.make_runner()
        runner.update(observation(0.0, ready=True))
        runner.update(observation(1.0, ready=True, arrived=True))

        directive = runner.update(
            observation(2.0, ready=True, distance=14.0)
        )

        self.assertEqual(directive.state, MissionRunner.ENTERING_TUNNEL)
        self.assertFalse(directive.needs_replan)

    def test_black_screen_wins_over_missed_tunnel_recovery(self) -> None:
        runner = self.make_runner()
        runner.update(observation(0.0, ready=True))
        runner.update(observation(1.0, ready=True, arrived=True))

        directive = runner.update(
            observation(2.0, ready=True, distance=100.0, black=True)
        )

        self.assertEqual(directive.state, MissionRunner.TRANSITION)
        self.assertEqual(directive.leg_index, 1)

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


class HeadingLeadTests(unittest.TestCase):
    """The circular mean is centred, so its heading is ~2 frames stale.

    Measured 65-104 ms across all ten street recordings (2026-07-26). That is
    dead time in the loop that steers on heading error, and dead time is what
    makes a proportional controller oversteer.
    """

    def turning(self, smoother, *, rate_deg_s: float, ticks: int,
                dt: float = 1 / 30, start: float = 0.0):
        fix = None
        for index in range(ticks):
            now = index * dt
            heading = (start + rate_deg_s * now) % 360.0
            fix = smoother.update({"x": 0.0, "y": 0.0, "h": heading}, now)
        return fix, (start + rate_deg_s * (ticks - 1) * dt) % 360.0

    def test_a_steady_turn_reports_close_to_the_true_heading(self) -> None:
        smoother = CoordinateSmoother()
        fix, truth = self.turning(smoother, rate_deg_s=90.0, ticks=12)
        # Without the lead the circular mean sits 2 frames back: at 90 deg/s
        # and a 33 ms tick that is 6 degrees of error.
        self.assertLess(abs(signed_heading_delta(fix.heading, truth)), 1.5)

    def test_a_still_toon_gets_no_correction(self) -> None:
        smoother = CoordinateSmoother()
        fix, truth = self.turning(smoother, rate_deg_s=0.0, ticks=10, start=42.0)
        self.assertAlmostEqual(fix.heading, truth, places=6)

    def test_the_lead_is_clamped(self) -> None:
        """A turn-rate blow-up must not be able to spin the heading."""
        smoother = CoordinateSmoother()
        fix, _ = self.turning(smoother, rate_deg_s=4000.0, ticks=12)
        mean = circular_mean([s["h"] for s in smoother.samples])
        self.assertLessEqual(
            abs(signed_heading_delta(fix.heading, mean)),
            CoordinateSmoother.MAX_HEADING_LEAD_DEG + 1e-6,
        )

    def test_the_lead_wraps_across_zero(self) -> None:
        smoother = CoordinateSmoother()
        fix, truth = self.turning(smoother, rate_deg_s=90.0, ticks=12, start=350.0)
        self.assertLess(abs(signed_heading_delta(fix.heading, truth)), 1.5)
        self.assertGreaterEqual(fix.heading, 0.0)
        self.assertLess(fix.heading, 360.0)

    def test_reset_forgets_the_turn_rate(self) -> None:
        """A zone transition must not carry a turn rate into the new frame."""
        smoother = CoordinateSmoother()
        self.turning(smoother, rate_deg_s=90.0, ticks=12)
        smoother.reset()
        fix, truth = self.turning(smoother, rate_deg_s=0.0, ticks=5, start=10.0)
        self.assertAlmostEqual(fix.heading, truth, places=6)


class WiggleRecoveryTests(unittest.TestCase):
    """FM-3: pulse forward while coordinates stay lost so the camera settles.

    These pin the PULSE, so they switch the sprint window off: the recovery
    ladder now opens with FM-16's double-tap and the pulse follows it, and a
    test that means "the duty cycle is 0.4 on / 0.8 off" must not quietly
    become a test of which gesture comes first (that is SprintRecoveryTests).
    """

    def driving_runner(self, *, sprint_window: float = 0.0) -> MissionRunner:
        runner = MissionRunner(loopylane_loop(), sprint_window=sprint_window)
        runner.update(observation(0.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        return runner

    def test_no_wiggle_before_the_delay(self) -> None:
        runner = self.driving_runner()
        directive = runner.update(observation(1.0))
        self.assertFalse(directive.wiggle_forward)
        directive = runner.update(observation(2.4))
        self.assertFalse(directive.wiggle_forward)

    def test_wiggle_pulses_with_the_duty_cycle(self) -> None:
        runner = self.driving_runner()
        runner.update(observation(1.0))  # loss starts at t=1.0
        # wiggle_after=1.5 -> pulses start at t=2.5: on 0.4s, off 0.8s.
        on_tick = runner.update(observation(2.6))
        self.assertTrue(on_tick.wiggle_forward)
        self.assertTrue(on_tick.suppress_coordinate_loss)
        self.assertIn("WIGGLING FORWARD", on_tick.status)
        off_tick = runner.update(observation(3.2))
        self.assertFalse(off_tick.wiggle_forward)
        self.assertFalse(off_tick.suppress_coordinate_loss)
        next_on = runner.update(observation(3.8))
        self.assertTrue(next_on.wiggle_forward)

    def test_no_wiggle_during_a_black_screen(self) -> None:
        runner = self.driving_runner()
        runner.update(observation(1.0))
        # A black screen on a non-drive-through leg fails the mission, so use
        # the drive-through first leg semantics: black screen while lost must
        # simply not wiggle on the tick it happens.
        directive = runner.update(observation(2.6, black=True))
        self.assertFalse(directive.wiggle_forward)

    def test_lock_recovery_stops_wiggling(self) -> None:
        runner = self.driving_runner()
        runner.update(observation(1.0))
        self.assertTrue(runner.update(observation(2.6)).wiggle_forward)
        recovered = runner.update(observation(3.0, ready=True))
        self.assertFalse(recovered.wiggle_forward)
        # A fresh loss restarts the delay from the new loss time.
        directive = runner.update(observation(3.5))
        self.assertFalse(directive.wiggle_forward)

    def test_transition_wiggles_after_its_own_delay(self) -> None:
        runner = MissionRunner(loopylane_loop(), sprint_window=0.0)
        runner.update(observation(0.0, ready=True))
        runner.update(observation(1.0, arrived=True))  # ENTERING_TUNNEL
        runner.update(observation(2.0, black=True))  # TRANSITION
        self.assertEqual(runner.state, MissionRunner.TRANSITION)
        early = runner.update(observation(3.0))
        self.assertFalse(early.wiggle_forward)
        late = runner.update(observation(3.8))
        self.assertTrue(late.wiggle_forward)

    def test_failed_state_never_wiggles(self) -> None:
        runner = self.driving_runner()
        runner.update(observation(1.0))
        # Blind driving no longer trips the stuck timeout (the progress
        # clock pauses); the coordinate-loss timeout fails it instead.
        directive = runner.update(observation(47.0))
        self.assertEqual(runner.state, MissionRunner.FAILED)
        self.assertFalse(directive.wiggle_forward)
        self.assertTrue(directive.release_keys)

    # -- cosine left/right sweep (Part B2) ---------------------------------

    def test_wiggle_turn_is_zero_when_not_wiggling(self) -> None:
        # Gating intact: no forward pulse -> no sweep direction carried.
        runner = self.driving_runner()
        directive = runner.update(observation(1.0))   # lost, before the delay
        self.assertFalse(directive.wiggle_forward)
        self.assertEqual(directive.wiggle_turn, 0)

    def test_wiggle_turn_sign_follows_cosine_and_is_deterministic(self) -> None:
        # Turn direction = sign(cos(2*pi*t/period)) over observation.now, period
        # 3.0 s: +1 (LEFT) at t=0, -1 (RIGHT) at t=1.5, +1 at t=3.0, -1 at t=4.5.
        runner = self.driving_runner()
        self.assertEqual(
            [runner._wiggle_turn(observation(t)) for t in (0.0, 1.5, 3.0, 4.5)],
            [1, -1, 1, -1],
        )
        # Deterministic: the same clock yields the same direction every time.
        self.assertEqual(
            runner._wiggle_turn(observation(2.2)),
            runner._wiggle_turn(observation(2.2)),
        )


    def test_wiggle_turn_alternates_across_the_on_pulses(self) -> None:
        # Over a simulated timeline the direction flips sides (it is not stuck
        # steering one way): sample the cosine across successive half-periods.
        runner = self.driving_runner()
        turns = [runner._wiggle_turn(observation(t))
                 for t in (2.6, 4.1, 5.6, 7.1)]   # ~1.5 s (half-period) apart
        self.assertEqual(turns, [1, -1, 1, -1])

    def test_wiggle_turn_reaches_the_directive_on_an_on_pulse(self) -> None:
        # On a real wiggle-on tick the sweep direction is carried through the
        # directive (never zero), matching the pure cosine for that clock.
        runner = self.driving_runner()
        runner.update(observation(1.0))               # loss starts at t=1.0
        on_tick = runner.update(observation(2.6))     # inside a wiggle-on pulse
        self.assertTrue(on_tick.wiggle_forward)
        self.assertIn(on_tick.wiggle_turn, (-1, 1))
        self.assertEqual(on_tick.wiggle_turn, runner._wiggle_turn(observation(2.6)))


class SprintRecoveryTests(unittest.TestCase):
    """FM-16: open the coordinate-loss recovery with a sprint double-tap.

    A battle the toon was joining that ends before it gets in leaves Toontown's
    camera in its zoomed-out sprinting pose, which moves and rescales the F1
    bubble clean out of the calibrated OCR ROI and keeps it there -- driving
    normally does not fix it, only sprinting does (live 2026-08-04: one
    double-tap took the bubble from 112x118 at y=153 back to 182x178 at y=60,
    and the ROI from 0 rows parsed to 4).
    """

    def driving_runner(self, **kwargs) -> MissionRunner:
        runner = MissionRunner(loopylane_loop(), **kwargs)
        runner.update(observation(0.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        return runner

    def pattern(self, runner: MissionRunner, start: float, stop: float):
        """Forward-key level at 30 Hz over [start, stop), as the loop sees it."""
        ticks = int(round((stop - start) / (1.0 / 30.0)))
        return [
            runner.update(observation(start + index / 30.0)).wiggle_forward
            for index in range(ticks)
        ]

    def test_the_first_gesture_is_a_double_tap_not_a_pulse(self) -> None:
        runner = self.driving_runner()
        runner.update(observation(1.0))          # loss starts at t=1.0
        # wiggle_after 1.5 -> due at t=2.5. tap 0.08 / gap 0.12 / hold 0.6.
        levels = self.pattern(runner, 2.5, 3.3)
        # Down, up, down: two presses inside one gesture is what a pulse can
        # never produce, and it is the whole cure.
        edges = [
            index
            for index in range(1, len(levels))
            if levels[index] and not levels[index - 1]
        ]
        self.assertTrue(levels[0])
        self.assertEqual(len(edges), 1, levels)
        # The gap really is released -- at least one tick with the key up, or
        # the game reads one long press and never sprints.
        self.assertIn(False, levels[:6], levels)

    def test_the_sprint_goes_straight(self) -> None:
        # A turn between the taps is not a double-tap, so no sweep while
        # sprinting -- and the sweep is back once the pulse takes over.
        runner = self.driving_runner()
        runner.update(observation(1.0))
        sprinting = runner.update(observation(2.5))
        self.assertTrue(sprinting.wiggle_forward)
        self.assertEqual(sprinting.wiggle_turn, 0)
        self.assertIn("SPRINT DOUBLE-TAP", sprinting.status)
        self.assertNotIn("WIGGLING FORWARD", sprinting.status)

    def test_the_pulse_takes_over_after_two_gestures(self) -> None:
        runner = self.driving_runner()
        runner.update(observation(1.0))
        # Window is 4.0 s from t=2.5, so the pulse owns t>=6.5 and its own
        # cycle starts fresh there rather than mid-period.
        pulsing = runner.update(observation(6.6))
        self.assertTrue(pulsing.wiggle_forward)
        self.assertIn("WIGGLING FORWARD", pulsing.status)
        self.assertNotEqual(pulsing.wiggle_turn, 0)
        self.assertFalse(runner.update(observation(7.2)).wiggle_forward)

    def test_a_recovered_lock_ends_the_sprint(self) -> None:
        runner = self.driving_runner()
        runner.update(observation(1.0))
        self.assertTrue(runner.update(observation(2.5)).wiggle_forward)
        self.assertFalse(runner.update(observation(2.8, ready=True)).wiggle_forward)

    def test_no_sprint_recovery_restores_the_old_ladder(self) -> None:
        # --no-sprint-recovery: the pulse starts at wiggle_after exactly, as it
        # did before FM-16 -- the escape hatch has to be a real one.
        runner = self.driving_runner(sprint_window=0.0)
        runner.update(observation(1.0))
        first = runner.update(observation(2.6))
        self.assertTrue(first.wiggle_forward)
        self.assertIn("WIGGLING FORWARD", first.status)
        self.assertNotEqual(first.wiggle_turn, 0)

    def test_battle_and_black_screen_still_veto_the_sprint(self) -> None:
        # The sprint inherits every guard the pulse has: it must not run the
        # toon into a forming battle or through a loading screen.
        runner = self.driving_runner()
        runner.update(observation(1.0))
        self.assertFalse(runner.update(observation(2.5, black=True)).wiggle_forward)
        runner = self.driving_runner()
        runner.update(observation(1.0))
        self.assertFalse(runner.update(observation(2.5, battle=True)).wiggle_forward)


class WiggleBoundaryTests(unittest.TestCase):
    """Being blind next to a 12-unit drop is not the moment to hold forward.

    Live 2026-08-09, ``recordings/20260809-120901-flight``: a reset landed the
    toon on Donald's Dock's quay at (-63.0, -79.0) -- inside the region,
    ``boundary_margin`` **6.0** -- the panel did not read, the blind recovery
    opened with its sprint double-tap at +176.9 s, and 0.8 s later the toon was
    at (-53.3, -68.0), which the region calls not walkable.  It fell to z
    -12.308 and spent 29 s on the harbour floor.

    The sweep is what FM-3 credits with un-sticking the oversized F1 bubble, so
    the fix is to keep the sweep and spend the STEP only where there is room --
    which is only possible because the two are no longer one flag.
    """

    def blind_runner(self, **kwargs) -> MissionRunner:
        runner = MissionRunner(loopylane_loop(), **kwargs)
        runner.update(observation(0.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        runner.update(observation(1.0))          # the loss starts here
        return runner

    # -- 1. the step and the sweep are separable --------------------------

    def test_room_ahead_pulses_exactly_as_before(self) -> None:
        runner = self.blind_runner(sprint_window=0.0)
        tick = runner.update(observation(2.6, margin=25.0))
        self.assertTrue(tick.wiggle_forward)
        self.assertIn("WIGGLING FORWARD", tick.status)
        self.assertNotEqual(tick.wiggle_turn, 0)

    def test_no_room_turns_without_stepping(self) -> None:
        runner = self.blind_runner(sprint_window=0.0)
        tick = runner.update(observation(2.6, margin=6.0))   # the quay
        self.assertFalse(tick.wiggle_forward)
        self.assertNotEqual(tick.wiggle_turn, 0)
        # Same sweep it would have taken with the step, so the gesture is the
        # old one minus the translation rather than a different manoeuvre.
        self.assertEqual(tick.wiggle_turn, runner._wiggle_turn(observation(2.6)))
        self.assertIn("TURN ONLY", tick.status)

    def test_the_turn_still_suppresses_the_key_release(self) -> None:
        # A turn-only tick is exactly as blind as a pulse; without this the
        # loop's coordinate-loss stop() would cancel the sweep on the tick it
        # goes out, i.e. the recovery would be off rather than turn-only.
        runner = self.blind_runner(sprint_window=0.0)
        self.assertTrue(
            runner.update(observation(2.6, margin=0.0)).suppress_coordinate_loss
        )

    def test_the_duty_cycle_survives_the_refusal(self) -> None:
        # Turn on the ticks that would have stepped and be still on the rest:
        # the reader needs the still frames between sweeps.
        runner = self.blind_runner(sprint_window=0.0)
        self.assertNotEqual(
            runner.update(observation(2.6, margin=0.0)).wiggle_turn, 0)
        self.assertEqual(
            runner.update(observation(3.2, margin=0.0)).wiggle_turn, 0)
        self.assertNotEqual(
            runner.update(observation(3.8, margin=0.0)).wiggle_turn, 0)

    # -- 2. the threshold ---------------------------------------------------

    def test_the_threshold_is_one_forward_pulse(self) -> None:
        # WIGGLE_ON_S 0.4 s at the measured 20.5 units/s. The quay pose read
        # 6.0, so anything at or under that would have missed the incident.
        from ttbot.mission.navigate_mission import (
            WIGGLE_FORWARD_MIN_MARGIN, WIGGLE_ON_S,
        )
        self.assertAlmostEqual(WIGGLE_FORWARD_MIN_MARGIN, WIGGLE_ON_S * 20.5,
                               places=1)
        self.assertGreater(WIGGLE_FORWARD_MIN_MARGIN, 6.0)

    def test_the_margin_is_compared_at_the_threshold(self) -> None:
        runner = self.blind_runner(sprint_window=0.0)
        margin = runner.wiggle_forward_min_margin
        self.assertFalse(
            runner.update(observation(2.6, margin=margin - 0.01)).wiggle_forward)
        runner = self.blind_runner(sprint_window=0.0)
        self.assertTrue(
            runner.update(observation(2.6, margin=margin)).wiggle_forward)

    # -- 3. not knowing is not a refusal ------------------------------------

    def test_no_region_and_no_pose_step_exactly_as_today(self) -> None:
        # The common case, not a corner: 6 071 of the 40 416 forward-pulsing
        # ticks in recordings/ are held with no pose at all, and twenty-odd
        # zones have no extracted world. None must be the old behaviour or the
        # recovery is gone wherever the model is not.
        runner = self.blind_runner(sprint_window=0.0)
        self.assertTrue(runner.update(observation(2.6)).wiggle_forward)

    def test_zero_restores_the_old_always_step_behaviour(self) -> None:
        # --wiggle-step-margin 0: a margin of 0 (the toon's last pose is off
        # the region entirely) still steps, which is what every run before
        # today did everywhere.
        runner = self.blind_runner(sprint_window=0.0,
                                   wiggle_forward_min_margin=0.0)
        self.assertTrue(runner.update(observation(2.6, margin=0.0)).wiggle_forward)

    def test_the_flag_reaches_the_runner(self) -> None:
        parser = build_parser()
        from ttbot.mission.navigate_mission import WIGGLE_FORWARD_MIN_MARGIN
        self.assertEqual(parser.parse_args([]).wiggle_step_margin,
                         WIGGLE_FORWARD_MIN_MARGIN)
        self.assertEqual(
            parser.parse_args(["--wiggle-step-margin", "0"]).wiggle_step_margin,
            0.0,
        )

    # -- 4. the sprint is gated too ----------------------------------------

    def test_the_sprint_is_suppressed_by_the_same_gate(self) -> None:
        # The sprint is the FASTER gesture and it is what actually carried the
        # toon off the quay -- gating only the pulse would have fixed nothing.
        # t=2.8 is 0.3 s into the recovery, i.e. inside the double-tap's HOLD
        # (tap 0.08, gap 0.12, hold 0.6) -- 2.6 falls in the gap, where there
        # is no key to suppress and the test would pass for the wrong reason.
        runner = self.blind_runner()               # sprint window ON
        tick = runner.update(observation(2.8, margin=1.0))
        self.assertFalse(tick.wiggle_forward)
        self.assertNotIn("SPRINT", tick.status)
        self.assertNotEqual(tick.wiggle_turn, 0)

    def test_the_sprint_sweeps_where_a_sprint_would_not(self) -> None:
        # A turn between the taps is not a double-tap, so a STEPPING sprint
        # carries no sweep -- but a refused one is no longer a sprint, and a
        # tick with neither key is not a recovery at all.
        runner = self.blind_runner()
        stepping = runner.update(observation(2.8, margin=99.0))
        self.assertTrue(stepping.wiggle_forward)
        self.assertIn("SPRINT", stepping.status)
        self.assertEqual(stepping.wiggle_turn, 0)
        runner = self.blind_runner()
        refused = runner.update(observation(2.8, margin=1.0))
        self.assertFalse(refused.wiggle_forward)
        self.assertNotEqual(refused.wiggle_turn, 0)

    # -- 5. a handler's pulse is its own -----------------------------------

    def test_a_handler_pulse_is_not_gated(self) -> None:
        # unstick_recovery holds forward INTO the obstacle that stopped the
        # toon on purpose, and it is bounded by its own per-episode budget.
        runner = self.blind_runner(sprint_window=0.0)
        runner._handler_wiggle_forward = True
        runner._handler_wiggle_turn = 1
        tick = runner._directive(observation(2.6, margin=0.0),
                                 release_keys=False)
        self.assertTrue(tick.wiggle_forward)


class WiggleBoundaryMarginTests(unittest.TestCase):
    """What the live loop hands the runner, measured against the real region."""

    def test_the_quay_landing_reads_six_units_of_room(self) -> None:
        from ttbot.navigation.world_region import load_region
        region = load_region("donaldsdock")
        # The reset landing, and the pose 8.6 units on that the toon fell from.
        self.assertTrue(region.contains((-63.0, -79.0)))
        self.assertAlmostEqual(region.boundary_margin((-63.0, -79.0)), 6.0,
                               places=3)
        self.assertFalse(region.contains((-53.306, -67.957)))

    def test_every_way_of_not_knowing_answers_None(self) -> None:
        from ttbot.mission.navigate_mission import wiggle_boundary_margin

        class _Leg:
            graph_name = "donaldsdock"

        class _Nav:
            def __init__(self, region):
                self.region = region

            def region_for_leg(self, leg):
                return self.region

        class _Raises(_Nav):
            def region_for_leg(self, leg):
                raise RuntimeError("no world on disk")

        self.assertIsNone(wiggle_boundary_margin(_Nav(None), _Leg(), (0.0, 0.0)))
        self.assertIsNone(wiggle_boundary_margin(_Raises(None), _Leg(), (0.0, 0.0)))
        self.assertIsNone(wiggle_boundary_margin(None, _Leg(), (0.0, 0.0)))
        from ttbot.navigation.world_region import load_region
        nav = _Nav(load_region("donaldsdock"))
        self.assertIsNone(wiggle_boundary_margin(nav, _Leg(), None))
        self.assertAlmostEqual(
            wiggle_boundary_margin(nav, _Leg(), (-63.0, -79.0)), 6.0, places=3)


class CoordinateReaderRelocationTests(unittest.TestCase):
    """FM-16 backstop: read the panel wherever the camera has put it.

    The sprint double-tap is the cure; this is what keeps the run driving
    while the camera is still wrong (and covers any camera state a sprint
    does not fix). The calibrated ROI stays the fast path -- one crop per
    tick -- and only a STREAK of nothing-parsed buys a search.
    """

    def setUp(self) -> None:
        from tests.test_coordinate_detector import coordinate_panel, displaced_panel

        self.displaced = displaced_panel()
        self.normal = coordinate_panel(in_frame=True)[0]
        self.now = 0.0

    def reader(self, **kwargs):
        from ttbot.mission.street_runtime import CoordinateReader

        return CoordinateReader(clock=lambda: self.now, **kwargs)

    def pump(self, reader, frame, ticks: int, step: float = 1.0):
        last = None
        for _ in range(ticks):
            self.now += step
            last = reader.read(frame)[1]
        return last

    def test_a_readable_panel_never_costs_a_search(self) -> None:
        reader = self.reader()
        result = self.pump(reader, self.normal, 30)
        self.assertEqual(result.coordinates.get("x"), 87.7)
        self.assertEqual(reader.relocations, 0)
        self.assertEqual(reader.roi, reader.default_roi)

    def test_a_streak_of_nothing_moves_the_roi_and_reads(self) -> None:
        reader = self.reader()
        self.pump(reader, self.displaced, reader.RELOCATE_AFTER - 1)
        self.assertEqual(reader.relocations, 0, "moved before the streak")
        result = self.pump(reader, self.displaced, 1)
        self.assertEqual(reader.relocations, 1)
        self.assertNotEqual(reader.roi, reader.default_roi)
        self.assertEqual(result.coordinates.get("x"), 87.7)

    def test_a_half_clipped_panel_still_starts_the_streak(self) -> None:
        """FM-70: the search could not see its own trigger.

        The streak used to reset on any PARSED row, so a window that had slid
        so only the bubble's lower rows were inside it parsed two rows for
        ever, never reached RELOCATE_AFTER, and was never corrected -- fifteen
        seconds of that is the `no coordinate lock within 15s` that fails a
        task. The rows it does read are a SHIFT (y keyed as x, z as y), so
        they are worse than nothing.
        """
        from tests.test_coordinate_detector import displaced_panel

        # The live signature exactly: the calibrated window keeps two of the
        # four rows, BOTH of which read. Under the old rule that reset the
        # streak on every tick, for ever.
        clipped = displaced_panel(origin=(410, 133))
        reader = self.reader()
        before = reader.read(clipped)[1]
        self.assertLess(len(getattr(before, "baselines", ()) or ()),
                        reader.ADOPT_MIN_ROWS,
                        "fixture does not clip the panel")
        self.assertTrue(before.coordinates,
                        "fixture must PARSE rows, or it tests the old rule")
        result = self.pump(reader, clipped, reader.RELOCATE_AFTER + 1)
        self.assertEqual(reader.relocations, 1)
        self.assertNotEqual(reader.roi, reader.default_roi)
        self.assertEqual(result.coordinates.get("x"), 87.7)

    def test_a_row_refused_for_its_own_reasons_still_holds_the_window(self) -> None:
        """The other half, unchanged: FM-4/FM-42 must not move the ROI.

        A row whose STRUCTURE is there and whose VALUE was refused is the
        window doing its job, not a window in the wrong place.
        """
        reader = self.reader()
        real_detect = reader.filter.detector.detect

        def refusing(frame, roi=None, **kw):
            got = real_detect(frame, roi, **kw)
            # Structure for all four rows, no value survives.
            return type(got)({}, ("", "", "", ""), 0.0, (),
                             roi=got.roi, baselines=got.baselines)

        reader.filter.detector.detect = refusing
        self.pump(reader, self.normal, reader.RELOCATE_AFTER + 5)
        self.assertEqual(reader.relocations, 0)
        self.assertEqual(reader.roi, reader.default_roi)

    def test_the_search_is_rate_limited(self) -> None:
        # A frame with no panel at all must not pay for a blob scan every
        # tick: a battle and a loading screen are both minutes of this.
        reader = self.reader()
        blank = np.full((600, 800, 3), 60, dtype=np.uint8)
        searches = []
        real_find = reader._maybe_relocate

        def counted(frame):
            searches.append(self.now)
            return real_find(frame)

        reader._maybe_relocate = counted
        self.pump(reader, blank, 40, step=0.05)   # 2.0 s of ticks
        self.assertEqual(reader.relocations, 0)
        # _maybe_relocate is consulted every miss but only searches once per
        # RELOCATE_EVERY_S, so the clock must have advanced between searches.
        self.assertLessEqual(reader._last_search - searches[0], 2.0)

    def test_one_refused_row_holds_the_window(self) -> None:
        # A row rejected for its own reasons -- a weak glyph (FM-4), an
        # unclassifiable sign (FM-42) -- is not evidence the window is in the
        # wrong place, and moving it on that would chase OCR noise.
        #
        # The fixture nicks ONE DIGIT out of the y row, which is what "refused"
        # means: all four rows are still there and still register, and only y's
        # value is lost. It used to erase the x and y rows outright, which is a
        # different failure entirely (the rows are GONE, so the ones below move
        # up a key) and is now covered by the test below.
        reader = self.reader()
        partial = self.normal.copy()
        partial[98:121, 470:486] = (70, 130, 190)
        result = self.pump(reader, partial, 30)
        self.assertEqual(result.coordinates.get("x"), 87.7)
        self.assertEqual(result.lines[1], "", "y should be refused, not read")
        self.assertEqual(len(result.baselines), 4, "the row still registers")
        self.assertEqual(reader.relocations, 0)
        self.assertEqual(reader.roi, reader.default_roi)

    def test_rows_lost_off_the_top_are_re_keyed_not_shifted(self) -> None:
        """FM-79: a window holding only the panel's LOWER rows reads a shift.

        Erasing x and y leaves z and h, and keys are assigned top-down, so the
        old reader published `x = 4.025` (z's value) and `y = 66.0` (h's) --
        a complete, plausible, wrong pose that nothing downstream can refuse.
        The default reader reads the panel's own labels instead: the row that
        CLOSES with `)` is z, here at index 0, so the rows are named z and h
        and no x is published at all.
        """
        reader = self.reader()
        partial = self.normal.copy()
        partial[78:120, 411:537] = (70, 130, 190)   # erase the x and y rows
        result = self.pump(reader, partial, 30)
        self.assertNotIn("x", result.coordinates)
        self.assertNotIn("y", result.coordinates)
        self.assertEqual(result.coordinates.get("z"), 4.025)
        self.assertEqual(len(result.baselines), 2)

        # ...and the shipped reader is still the shipped reader.
        old = self.reader(profile="shipped")
        self.assertEqual(self.pump(old, partial, 30).coordinates.get("x"), 4.025)

    def test_it_comes_home_when_the_panel_does(self) -> None:
        # The calibrated ROI is always among the candidates, so a camera that
        # recovers (the sprint landing) puts the window back rather than
        # leaving it parked wherever the broken camera was.
        reader = self.reader()
        self.pump(reader, self.displaced, reader.RELOCATE_AFTER)
        self.assertNotEqual(reader.roi, reader.default_roi)
        self.pump(reader, self.normal, reader.RELOCATE_AFTER + 2)
        self.assertEqual(reader.roi, reader.default_roi)
        self.assertEqual(reader.relocations, 2)

    def test_relocation_can_be_switched_off(self) -> None:
        reader = self.reader(relocate=False)
        result = self.pump(reader, self.displaced, 60)
        self.assertEqual(result.coordinates, {})
        self.assertEqual(reader.relocations, 0)
        self.assertEqual(reader.roi, reader.default_roi)

    def test_a_panel_cut_off_by_the_top_of_the_frame_is_never_adopted(self) -> None:
        """FM-59 (1): a missing FIRST row shifts every row one key up.

        The rows are keyed top-down, so an x row that is not in the image does
        not abstain -- y is read as x, z as y, H as z, and nothing downstream
        can tell. The bubble really is up there and the search really does find
        it; refusing to key it is the only honest answer.
        """
        from tests.test_coordinate_detector import displaced_panel

        # oy=-14 with font_size 14: the x row spans y -15..-1 and is gone
        # entirely, the y row starts at 0, and the paper's top is off-frame --
        # which is the mid-jump geometry of `rec_24220312.jpg`.
        clipped = displaced_panel(origin=(406, -14))
        reader = self.reader()
        result = self.pump(reader, clipped, reader.RELOCATE_AFTER + 5)
        self.assertEqual(reader.relocations, 0)
        self.assertEqual(reader.roi, reader.default_roi)
        self.assertEqual(result.coordinates, {})

    def test_a_panel_clear_of_the_top_is_still_adopted(self) -> None:
        """The control for the rule above: one row lower and it reads."""
        from tests.test_coordinate_detector import displaced_panel

        low = displaced_panel(origin=(406, 30))
        reader = self.reader()
        result = self.pump(reader, low, reader.RELOCATE_AFTER + 1)
        self.assertEqual(reader.relocations, 1)
        self.assertEqual(result.coordinates.get("x"), 87.7)

    def test_a_world_change_hands_the_roi_back(self) -> None:
        """FM-59 (2): the box measures a world that has just gone.

        Without this the reader keeps the dock's (or the pre-teleport) window
        and needs RELOCATE_AFTER misses plus a search per second to notice --
        measured at ten blind seconds in ACQUIRING, which is the `no
        coordinate lock within 15s` that failed a run into the reset chain.
        """
        reader = self.reader()
        self.pump(reader, self.displaced, reader.RELOCATE_AFTER)
        self.assertNotEqual(reader.roi, reader.default_roi)
        moved = []
        reader.on_relocate = lambda previous, box: moved.append((previous, box))
        reader.reset_roi()
        self.assertEqual(reader.roi, reader.default_roi)
        self.assertEqual(reader._misses, 0)
        self.assertEqual(len(moved), 1, "the move is reported like any other")
        # And the very next tick reads the calibrated window, with no streak
        # of misses to serve first.
        result = self.pump(reader, self.normal, 1)
        self.assertEqual(result.coordinates.get("x"), 87.7)

    def test_resetting_an_unmoved_roi_reports_nothing(self) -> None:
        reader = self.reader()
        moved = []
        reader.on_relocate = lambda previous, box: moved.append((previous, box))
        reader.reset_roi()
        self.assertEqual(moved, [])
        self.assertEqual(reader.roi, reader.default_roi)


class CoordinateReaderTrackingTests(unittest.TestCase):
    """The locator wired into the live reader (2026-08-08).

    Everything above is the RESCUE: ten misses buy a search, the search adopts
    a rectangle, and the rectangle is stale as soon as the camera turns.  With
    a :class:`PanelLocator` the bubble is instead re-measured every tick, so
    what these tests are about is the seams -- which path a tick takes, what
    the calibrated window still costs, and what happens when the panel goes.
    """

    def setUp(self) -> None:
        from tests.test_coordinate_detector import coordinate_panel, displaced_panel

        self.displaced = displaced_panel()
        self.displaced_again = displaced_panel(origin=(430, 176))
        self.normal = coordinate_panel(in_frame=True)[0]
        self.blank = np.full((600, 800, 3), (70, 130, 190), np.uint8)
        self.now = 0.0

    def reader(self, **kwargs):
        from ttbot.mission.street_runtime import CoordinateReader
        from ttbot.perception.panel_locator import PanelLocator

        kwargs.setdefault("locator", PanelLocator())
        return CoordinateReader(clock=lambda: self.now, **kwargs)

    def tick(self, reader, frame):
        self.now += 1.0
        return reader.read(frame)[1]

    def test_it_is_opt_in_so_other_callers_are_untouched(self) -> None:
        """A bare reader is the shipped one, on purpose.

        `combat_controller` builds a `CoordinateReader()` to ask whether the
        F1 panel is on screen at all, and FM-37/FM-45 calibrated that debounce
        against the CALIBRATED window's numbers.  Quietly answering a
        different question from a flag it cannot see is how a fix becomes two
        bugs -- the same rule `CoordinateDetector()` already follows.
        """
        from ttbot.mission.street_runtime import CoordinateReader

        self.assertIsNone(CoordinateReader().locator)
        self.assertIsNotNone(self.reader().locator)

    def test_a_displaced_panel_reads_on_the_very_first_tick(self) -> None:
        """A world change does not get to spend ten ticks looking away.

        The miss streak exists so a transient OCR failure does not buy a
        search, and a zone crossing is not that: it is the one moment the
        calibrated window's prior is worthless BY CONSTRUCTION.  Ten ticks
        plus a one-second rate limit is what the toon spent standing in a
        doorway with the numbers plainly on screen -- long enough for
        `indoor_visit.LOCATING` to stop waiting and start turning it round.
        """
        reader = self.reader()
        self.assertTrue(reader._acquiring, "a run starts in a world it has not seen")
        result = self.tick(reader, self.displaced)
        self.assertEqual(result.coordinates.get("x"), 87.7)
        self.assertEqual(reader.relocations, 1)
        self.assertIsNotNone(reader._tracked)
        self.assertFalse(reader._acquiring, "a LOCK ends the hunt")

    def test_the_hunt_ends_on_a_lock_and_never_on_a_look(self) -> None:
        # A window that can SEE a panel it cannot read is exactly the state a
        # fresh zone has to keep searching out of, so structure alone must not
        # clear the flag -- only rows delivered.
        reader = self.reader()
        for _ in range(4):
            self.tick(reader, self.blank)
        self.assertTrue(reader._acquiring)
        self.tick(reader, self.normal)
        self.assertFalse(reader._acquiring)

    def test_the_hunt_is_re_armed_by_the_next_world_change(self) -> None:
        reader = self.reader()
        self.tick(reader, self.normal)
        self.assertFalse(reader._acquiring)
        reader.reset_roi()
        self.assertTrue(reader._acquiring)

    def test_the_panel_moving_again_costs_no_second_search(self) -> None:
        """The whole point: a moved bubble is TRACKED, not re-searched.

        The rescue needs ten more misses and another second for this; here it
        is the next tick, and `relocations` proves no scan ran.
        """
        reader = self.reader()
        for _ in range(reader.RELOCATE_AFTER + 1):
            self.tick(reader, self.displaced)
        searches = reader.relocations
        result = self.tick(reader, self.displaced_again)
        self.assertEqual(result.coordinates.get("x"), 87.7)
        self.assertEqual(reader.relocations, searches)
        self.assertEqual(reader._misses, 0)

    def test_the_calibrated_window_still_costs_nothing_when_it_works(self) -> None:
        reader = self.reader()
        for _ in range(10):
            result = self.tick(reader, self.normal)
        self.assertEqual(result.coordinates.get("x"), 87.7)
        self.assertEqual(reader.relocations, 0)
        self.assertEqual(reader.roi, reader.default_roi)
        self.assertIsNone(reader._tracked, "nothing to track: the ROI had it")

    def test_the_roi_itself_is_never_moved_by_tracking(self) -> None:
        """A tracked box lives one tick; leaving one behind is the old bug."""
        reader = self.reader()
        for _ in range(reader.RELOCATE_AFTER + 1):
            self.tick(reader, self.displaced)
        self.assertEqual(reader.roi, reader.default_roi)

    def test_a_panel_that_goes_away_drops_the_track(self) -> None:
        reader = self.reader()
        for _ in range(reader.RELOCATE_AFTER + 1):
            self.tick(reader, self.displaced)
        self.assertIsNotNone(reader._tracked)
        for _ in range(reader.RELOCATE_AFTER + 2):
            result = self.tick(reader, self.blank)
        self.assertEqual(result.coordinates, {})
        self.assertIsNone(reader._tracked)

    def test_a_world_change_drops_the_track_too(self) -> None:
        reader = self.reader()
        for _ in range(reader.RELOCATE_AFTER + 1):
            self.tick(reader, self.displaced)
        self.assertIsNotNone(reader._tracked)
        reader.reset_roi()
        self.assertIsNone(reader._tracked)

    def test_a_refused_row_holds_the_tracked_box_where_it_is(self) -> None:
        """The ROI must not move because a GLYPH was hard to read.

        The window is over the panel -- three rows of structure -- and only
        this tick's values were refused.  Handing the tick back to the
        calibrated rectangle there means the window leaves a panel it can see
        and comes back on the next tick that reads, which is a crop that
        changes shape every few ticks for no reason in the world.  It is
        FM-70's own distinction (`baselines` are not `coordinates`) applied
        one layer up.
        """
        reader = self.reader()
        for _ in range(reader.RELOCATE_AFTER + 1):
            self.tick(reader, self.displaced)
        held = reader._tracked
        self.assertIsNotNone(held)
        # Nick one digit out of the y row: the rows all still register, and
        # only y's value is lost -- the same fixture shape the fixed path uses.
        refused = self.displaced.copy()
        x1, y1, x2, y2 = held
        refused[y1 + 26: y1 + 44, x1 + 30: x1 + 46] = (70, 130, 190)
        result = self.tick(reader, refused)
        self.assertEqual(reader._tracked, held, "the box moved off a live panel")
        self.assertEqual(result.roi, held)
        self.assertGreaterEqual(len(result.baselines), 3)

    def test_but_a_held_box_still_counts_its_misses(self) -> None:
        # Holding for ever would mean never searching again, so the streak
        # runs underneath the hold exactly as it does on the fixed path.
        reader = self.reader()
        for _ in range(reader.RELOCATE_AFTER + 1):
            self.tick(reader, self.displaced)
        before = reader._misses
        blanked = self.displaced.copy()
        x1, y1, x2, y2 = reader._tracked
        blanked[y1:y2, x1 + 24:x2] = (255, 255, 255)   # paper, no numbers
        self.tick(reader, blanked)
        self.assertGreater(reader._misses, before)

    def test_a_reader_that_cannot_key_rows_refuses_the_locator(self) -> None:
        """`shipped` has no `verify_row_keys`, so a located box is unsafe.

        The locator offers boxes the calibrated window never did -- the whole
        bubble, and bubbles the frame edge has cut -- and what makes those
        safe is keying the rows off the panel's own parentheses.  Without that
        rule the right answer is not to track at all.
        """
        self.assertIsNone(self.reader(profile="shipped").locator)
        self.assertIsNotNone(self.reader(profile="v3").locator)


class CoordinateLossTimerTests(unittest.TestCase):
    """The stuck clock must not run while coordinate-blind (recording
    20260722-042637: a battle taunt/attack phase kept the gag panel hidden
    and the no-progress timer killed the mission before the panel could
    appear)."""

    def driving_runner(self) -> MissionRunner:
        runner = MissionRunner(loopylane_loop())
        runner.update(observation(0.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        return runner

    def test_stuck_clock_pauses_while_blind(self) -> None:
        runner = self.driving_runner()
        # 10 s of visible non-progress, then 30 s blind: old code failed at
        # t=20 ("no progress"); now the blind stretch must not count.
        runner.update(observation(5.0, ready=True, distance=50.0))
        runner.update(observation(10.0, ready=True, distance=50.0))
        for t in (11.0, 20.0, 30.0, 40.0):
            runner.update(observation(t))
        self.assertEqual(runner.state, MissionRunner.DRIVING)

    def test_a_bot_held_book_does_not_burn_the_reacquire_timer(self) -> None:
        """A post-battle progress re-read covers the F1 panel with the book.

        Live (2026-07-26): the re-read blinded ACQUIRING and the mission failed
        with "no coordinate lock within 15s" while the bot itself was holding
        the book open.
        """
        runner = MissionRunner(loopylane_loop())
        runner.update(observation(0.0))                 # ACQUIRING, no lock
        for t in (1.0, 5.0, 10.0, 20.0, 40.0, 60.0):
            directive = runner.update(observation(t, panel_blocked=True))
            self.assertTrue(directive.release_keys, f"kept driving blind at {t}")
        self.assertEqual(runner.state, MissionRunner.ACQUIRING)
        # The book closes: the timer resumes from where it paused, it does not
        # trip instantly on the accumulated wall clock.
        runner.update(observation(61.0))
        self.assertEqual(runner.state, MissionRunner.ACQUIRING)
        runner.update(observation(77.0))
        self.assertEqual(runner.state, MissionRunner.FAILED)

    def test_a_battle_preempts_the_bot_held_book(self) -> None:
        """A cog can bump the toon while the bot has its own book open.

        Live 2026-07-28: the battle check used to sit BELOW the panel_blocked
        early return, so a fight that started during the executor's VERIFY read
        was invisible to the FSM for the whole read -- long enough for the
        coords-lost watchdog to escalate into a book reset the game will not
        serve mid-battle (FM-15's ending, down the VERIFY path).
        """
        runner = MissionRunner(loopylane_loop())
        runner.update(observation(0.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        for t in (1.0, 1.2, 1.4, 1.6):
            runner.update(observation(t, panel_blocked=True, battle=True))
        self.assertEqual(runner.state, MissionRunner.BATTLE)

    def test_a_held_book_without_a_battle_still_pauses_the_clocks(self) -> None:
        """The battle signal is what preempts -- a plain book read is untouched."""
        runner = MissionRunner(loopylane_loop())
        runner.update(observation(0.0, ready=True))
        for t in (1.0, 1.2, 1.4, 1.6, 30.0, 60.0):
            runner.update(observation(t, panel_blocked=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)

    def test_park_clears_a_standing_failure(self) -> None:
        """The live loop breaks on any tick with an unhandled directive.failure.

        A failure left standing after the executor parked killed the process on
        the very next tick.
        """
        runner = MissionRunner(loopylane_loop())
        runner.update(observation(0.0))
        runner.update(observation(20.0))
        self.assertEqual(runner.state, MissionRunner.FAILED)
        runner.park()
        self.assertIsNone(runner.failure)
        self.assertIsNone(runner.update(observation(21.0)).failure)

    def test_blind_driving_fails_after_coord_loss_timeout(self) -> None:
        runner = self.driving_runner()
        runner.update(observation(10.0))  # loss starts
        runner.update(observation(54.0))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        runner.update(observation(55.5))  # 45 s blind
        self.assertEqual(runner.state, MissionRunner.FAILED)
        self.assertIn("coordinates lost", runner.failure)

    def test_battle_preempts_late_in_a_long_blindness(self) -> None:
        # Joined mid-round: the gag panel can appear tens of seconds after
        # the coordinates vanish. The battle check must still win.
        runner = self.driving_runner()
        runner.update(observation(10.0))
        runner.update(observation(40.0))
        runner.update(observation(41.0, battle=True))
        runner.update(observation(41.1, battle=True))
        self.assertEqual(runner.state, MissionRunner.BATTLE)

    def test_visible_no_progress_still_fails(self) -> None:
        runner = self.driving_runner()
        runner.update(observation(1.0, ready=True, distance=50.0))
        runner.update(observation(19.0, ready=True, distance=50.0))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        runner.update(observation(21.5, ready=True, distance=50.0))
        self.assertEqual(runner.state, MissionRunner.FAILED)
        self.assertIn("no progress", runner.failure)

    def test_progress_resets_after_blindness_recovers(self) -> None:
        runner = self.driving_runner()
        runner.update(observation(5.0, ready=True, distance=50.0))
        for t in (10.0, 15.0, 20.0):
            runner.update(observation(t))  # blind
        # Recovery gets a fresh stuck window from the end of the blindness.
        runner.update(observation(21.0, ready=True, distance=50.0))
        runner.update(observation(39.0, ready=True, distance=50.0))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        runner.update(observation(41.5, ready=True, distance=50.0))
        self.assertEqual(runner.state, MissionRunner.FAILED)


class SpeedGateTests(unittest.TestCase):
    """Teleport-scale OCR misreads must not enter the sample window
    (recording 20260722-042637: a failed x row shifted every remaining row
    up one slot, reading x=-33.9 while the toon stood at x=-456.9)."""

    @staticmethod
    def sample(x: float, y: float, h: float = 10.0) -> dict[str, float]:
        return {"x": x, "y": y, "h": h}

    def locked_smoother(self) -> CoordinateSmoother:
        smoother = CoordinateSmoother()
        for index in range(5):
            smoother.update(
                self.sample(-456.0 - 0.5 * index, -119.0), 0.033 * index
            )
        return smoother

    def test_normal_walking_speed_is_accepted(self) -> None:
        smoother = self.locked_smoother()
        fix = smoother.update(self.sample(-459.0, -119.5), 0.2)
        self.assertTrue(fix.ready)
        self.assertIn(fix.status, ("ACQUIRING COORDINATES", "HEADING CACHED"))

    def test_teleport_read_is_rejected(self) -> None:
        smoother = self.locked_smoother()
        before = smoother.update(self.sample(-458.5, -119.0), 0.166).position
        fix = smoother.update(self.sample(-33.9, -0.4), 0.2)
        self.assertEqual(fix.status, "COORDINATE OUTLIER")
        self.assertFalse(fix.lost)  # a short burst only degrades
        after = smoother.update(self.sample(-458.6, -119.1), 0.233)
        self.assertAlmostEqual(after.position[0], before[0], delta=1.0)

    def test_a_rejection_is_flagged_even_though_the_fix_stays_ready(self) -> None:
        """The window is still full, so ``ready`` says nothing about this tick.

        The pose published through a rejection is the FROZEN median from before
        the misread. ``teleported`` is how the dead-reckoning bridge tells that
        apart from a genuine read and steers on an estimate instead -- see
        test_dead_reckoning.PerceptionBridgeTests.
        """
        smoother = self.locked_smoother()
        fix = smoother.update(self.sample(-33.9, -0.4), 0.2)
        self.assertTrue(fix.teleported)
        self.assertTrue(fix.ready)
        # An incomplete read is a different fault: nothing was offered at all.
        blank = smoother.update({"h": 10.0}, 0.233)
        self.assertFalse(blank.teleported)
        self.assertEqual(blank.status, "COORDINATES DEGRADED")
        good = smoother.update(self.sample(-458.6, -119.1), 0.266)
        self.assertFalse(good.teleported)

    def test_sustained_relocation_relocks_after_loss(self) -> None:
        smoother = self.locked_smoother()
        # Rejections longer than LOST_AFTER clear the window AND the speed
        # reference, so a genuine relocation re-locks instead of deadlocking.
        for index in range(15):
            fix = smoother.update(
                self.sample(100.0 + 0.2 * index, 50.0), 0.3 + 0.033 * index
            )
        self.assertTrue(fix.ready)
        self.assertAlmostEqual(fix.position[1], 50.0)

    def test_reset_clears_the_speed_reference(self) -> None:
        smoother = self.locked_smoother()
        smoother.reset()
        fix = smoother.update(self.sample(100.0, 50.0), 1.0)
        self.assertNotEqual(fix.status, "COORDINATE OUTLIER")


class BattleStateTests(unittest.TestCase):
    """Walking into a cog: lost coordinates + battle UI must idle, not
    wiggle (recording 20260722-034922)."""

    def driving_runner(self) -> MissionRunner:
        runner = MissionRunner(loopylane_loop())
        runner.update(observation(0.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        return runner

    def battling_runner(self) -> MissionRunner:
        """A runner two confirmed battle ticks past a coordinate loss."""
        runner = self.driving_runner()
        runner.update(observation(1.0))  # coordinates lost
        runner.update(observation(2.6, battle=True))
        runner.update(observation(2.7, battle=True))
        self.assertEqual(runner.state, MissionRunner.BATTLE)
        return runner

    def test_battle_signal_enters_battle_and_releases_keys(self) -> None:
        runner = self.driving_runner()
        runner.update(observation(1.0))  # coordinates lost
        # First battle tick: not confirmed yet, but wiggling must already
        # hold off (t=2.6 is inside the wiggle-on phase without a battle).
        first = runner.update(observation(2.6, battle=True))
        self.assertEqual(first.state, MissionRunner.DRIVING)
        self.assertFalse(first.wiggle_forward)
        # Second consecutive tick confirms the battle.
        confirmed = runner.update(observation(2.7, battle=True))
        self.assertEqual(confirmed.state, MissionRunner.BATTLE)
        self.assertEqual(confirmed.status, "IN BATTLE")
        self.assertTrue(confirmed.release_keys)
        self.assertFalse(confirmed.wiggle_forward)
        self.assertIsNone(confirmed.failure)

    def test_one_tick_battle_blip_does_not_enter_battle(self) -> None:
        runner = self.driving_runner()
        runner.update(observation(1.0))
        runner.update(observation(1.2, battle=True))  # single-tick blip
        directive = runner.update(observation(1.3))
        self.assertEqual(directive.state, MissionRunner.DRIVING)
        directive = runner.update(observation(1.4, battle=True))
        self.assertEqual(directive.state, MissionRunner.DRIVING)

    def test_battle_signal_with_coordinates_ready_is_ignored(self) -> None:
        runner = self.driving_runner()
        runner.update(observation(1.0, ready=True, battle=True))
        directive = runner.update(observation(1.1, ready=True, battle=True))
        self.assertEqual(directive.state, MissionRunner.DRIVING)

    def test_wiggle_still_works_without_a_battle_signal(self) -> None:
        runner = self.driving_runner()
        runner.update(observation(1.0))  # loss starts, no battle anywhere
        # Due at 2.5; 2.8 is inside the sprint's hold (FM-16 opens the ladder).
        directive = runner.update(observation(2.8))
        self.assertEqual(directive.state, MissionRunner.DRIVING)
        self.assertTrue(directive.wiggle_forward)

    def test_battle_idles_without_wiggling_or_key_holds(self) -> None:
        runner = self.battling_runner()
        directive = runner.update(observation(60.0, battle=True))
        self.assertEqual(directive.state, MissionRunner.BATTLE)
        self.assertEqual(directive.status, "IN BATTLE")
        self.assertFalse(directive.wiggle_forward)
        self.assertFalse(directive.hold_forward)

    def test_battle_end_and_relock_resume_the_mission(self) -> None:
        runner = self.battling_runner()
        # Panel gone but coordinates still lost (battle movie): stay put.
        directive = runner.update(observation(50.0))
        self.assertEqual(directive.state, MissionRunner.BATTLE)
        # Coordinates re-lock without the battle signal: back to acquiring
        # with a replan, then driving continues the same leg.
        directive = runner.update(observation(60.0, ready=True))
        self.assertEqual(directive.state, MissionRunner.ACQUIRING)
        self.assertTrue(directive.needs_replan)
        self.assertEqual(directive.leg_index, 0)
        directive = runner.update(observation(60.1, ready=True))
        self.assertEqual(directive.state, MissionRunner.DRIVING)
        self.assertEqual(directive.leg_index, 0)
        self.assertIsNone(directive.failure)

    def test_relock_alone_does_not_exit_while_the_panel_shows(self) -> None:
        runner = self.battling_runner()
        directive = runner.update(observation(60.0, ready=True, battle=True))
        self.assertEqual(directive.state, MissionRunner.BATTLE)

    def test_battle_timeout_fails_with_a_battle_reason(self) -> None:
        runner = self.battling_runner()  # battle entered at t=2.7
        directive = runner.update(observation(302.6, battle=True))
        self.assertEqual(directive.state, MissionRunner.BATTLE)
        directive = runner.update(observation(302.8, battle=True))
        self.assertEqual(directive.state, MissionRunner.FAILED)
        self.assertTrue(directive.release_keys)
        self.assertIn("battle did not end", directive.failure)

    def test_stuck_timeout_does_not_fire_during_battle(self) -> None:
        runner = self.driving_runner()
        runner.update(observation(0.1, ready=True, distance=50.0))
        runner.update(observation(1.0, battle=True))
        runner.update(observation(1.1, battle=True))
        self.assertEqual(runner.state, MissionRunner.BATTLE)
        # Far past both the 20 s stuck and 15 s reacquire timeouts.
        directive = runner.update(observation(120.0, battle=True))
        self.assertEqual(directive.state, MissionRunner.BATTLE)
        self.assertIsNone(directive.failure)
        # And the stuck timer restarts fresh once driving resumes.
        runner.update(observation(121.0, ready=True))
        runner.update(observation(121.1, ready=True, distance=50.0))
        directive = runner.update(observation(140.0, ready=True, distance=50.0))
        self.assertEqual(directive.state, MissionRunner.DRIVING)

    def test_battle_preempts_the_reacquire_timeout(self) -> None:
        runner = MissionRunner(loopylane_loop())
        runner.update(observation(0.0))  # ACQUIRING, never locked
        runner.update(observation(14.9, battle=True))
        # The reacquire timeout would fire at t=15.0; battle wins.
        directive = runner.update(observation(15.0, battle=True))
        self.assertEqual(directive.state, MissionRunner.BATTLE)
        self.assertIsNone(directive.failure)


class DoorGuardIntegrationTests(unittest.TestCase):
    """The live loops' steering seam: the gap planner sees doors as blocked
    wedges via the SteeringContext, the cog bias is folded in, and the door
    keep-out masks the result (recording 20260722-110407: a doormat
    auto-opened and pulled the toon inside -> FAILED)."""

    FACING_PLUS_X = 270.0  # game heading 270 faces math 0 (+X)

    @staticmethod
    def door_graph() -> nx.Graph:
        graph = nx.Graph(name="seam-street")
        graph.add_node(0, pos=(0.0, 0.0), label="start", type="waypoint")
        graph.add_node(1, pos=(100.0, 0.0), label="end", type="waypoint")
        graph.add_node(
            2, pos=(30.0, 10.0), label=None, type="door", building="North Shop"
        )
        graph.add_edge(0, 1, weight=100.0)
        graph.add_edge(2, 1, weight=71.4)
        return graph

    @staticmethod
    def cog_escape(away_direction: float) -> AvoidanceState:
        """A cog forward-block committed to an escape side."""
        return AvoidanceState(
            heading_bias=35.0 * away_direction,
            forward_allowed=False,
            engaged=True,
            blocked=True,
            total_threat=1.0,
            raw_bias=35.0 * away_direction,
            threats=(),
            away_direction=away_direction,
            hold_turn=True,
            escaping=False,
        )

    def setUp(self) -> None:
        self.cog = CogPipeline(enabled=False, every=1, steer=True)
        self.follower = PathFollower(((0.0, 0.0), (100.0, 0.0)))

    def test_door_block_masks_the_follower_command(self) -> None:
        # 7.2 units from the door with it ahead-left: the seam must veto
        # forward and turn away even with no cogs in sight.
        guard = DoorGuard()
        doors = guard.assess(
            self.door_graph(), (24.0, 6.0), self.FACING_PLUS_X, target=None
        )
        command = self.follower.update((24.0, 6.0), self.FACING_PLUS_X)
        self.assertTrue(command.forward)
        outcome = bias_and_guard(self.cog, self.follower, command, None, doors)
        self.assertFalse(outcome.command.forward)
        self.assertTrue(outcome.command.right)  # away from the door
        self.assertFalse(outcome.command.left)
        self.assertTrue(outcome.masked)
        self.assertFalse(outcome.shaped)
        self.assertTrue(outcome.intervened)
        record = door_guard_record(
            doors, shaped=outcome.shaped, masked=outcome.masked
        )
        self.assertTrue(record["masked"])
        self.assertTrue(record["block_forward"])
        self.assertEqual(record["threats"][0]["node"], 2)

    def test_gap_choice_avoids_the_doored_side(self) -> None:
        # A blocking cog dead ahead with a door ahead-LEFT: the planner's
        # door wedge removes the left gap, so the escape goes right — the
        # behavior escape-side shaping used to bolt on at the seam.
        from ttbot.navigation.cog_avoidance import CogAvoider
        from ttbot.mission.street_runtime import build_steering_context

        graph = self.door_graph()
        graph.nodes[2]["pos"] = (38.0, 6.0)  # door ahead-left of the toon
        position = (30.0, 0.0)
        doors = DoorGuard().assess(
            graph, position, self.FACING_PLUS_X, target=None
        )
        self.assertEqual([threat.node for threat in doors.threats], [2])
        command = self.follower.update(position, self.FACING_PLUS_X)
        context = build_steering_context(
            self.follower, command, position, self.FACING_PLUS_X, doors
        )
        # A close, central cog tag: dead ahead is veto-painted.
        state = CogAvoider().update(
            [((360.0, 200.0, 440.0, 254.0), 0.9)], (800, 600), context=context
        )
        self.assertTrue(state.blocked)
        outcome = bias_and_guard(self.cog, self.follower, command, state, doors)
        self.assertFalse(outcome.command.forward)  # cog veto still holds
        self.assertTrue(outcome.command.right)  # door-free side
        self.assertFalse(outcome.command.left)
        self.assertFalse(outcome.shaped)  # shaping no longer exists

    def test_cog_escape_state_passes_the_door_mask_unchanged(self) -> None:
        # A committed escape with the door abeam (outside its approach
        # cone): the guard has nothing to veto and the keys flow through.
        guard = DoorGuard()
        doors = guard.assess(
            self.door_graph(), (30.0, 0.0), self.FACING_PLUS_X, target=None
        )
        self.assertTrue(doors.door_on_left)
        self.assertFalse(doors.engaged)  # abeam: no veto of its own
        command = self.follower.update((30.0, 0.0), self.FACING_PLUS_X)
        outcome = bias_and_guard(
            self.cog, self.follower, command, self.cog_escape(-1.0), doors
        )
        self.assertFalse(outcome.command.forward)
        self.assertTrue(outcome.command.right)
        self.assertFalse(outcome.command.left)
        self.assertFalse(outcome.intervened)

    def test_guard_is_inactive_while_coordinates_are_not_ready(self) -> None:
        # The loops pass doors=None whenever the fix is not ready: the
        # seam must be a pure pass-through and record nothing.
        command = self.follower.update((10.0, 0.0), self.FACING_PLUS_X)
        outcome = bias_and_guard(self.cog, self.follower, command, None, None)
        self.assertIs(outcome.command, command)
        self.assertFalse(outcome.intervened)
        self.assertIsNone(door_guard_record(None))

    def test_fatal_recording_geometry_triggers_the_guard(self) -> None:
        # Recorded track samples from 20260722-110407, t~33.3-33.6 s: the
        # OCR heading is frozen at 172.1 while the toon drives straight at
        # door 25 ("Sidesplitter's Mending"). The exempted leg target is
        # the real one (waypoint beside mml-tunnel).
        graph = load_graph(GRAPHS_JSON, "loopylane-danger")
        target = adjacent_waypoint(graph, "mml-tunnel")
        guard = DoorGuard()
        state = None
        for position in (
            (-281.9, -18.2),
            (-282.8, -18.3),
            (-283.7, -18.3),
            (-284.5, -18.3),
            (-286.2, -18.3),
        ):
            state = guard.assess(graph, position, 172.1, target=target)
        # Approach veto: the rightward arc toward the door is suppressed
        # while still ~12.7 units out.
        self.assertTrue(state.reference_from_track)
        self.assertTrue(state.veto_right)
        self.assertFalse(state.block_forward)
        for position in (
            (-287.3, -18.1),
            (-289.0, -17.8),
            (-290.9, -17.2),
        ):
            state = guard.assess(graph, position, 172.1, target=target)
        # Inner block at ~8.4 units, well before the ~4-unit doormat
        # capture: forward vetoed, mandatory turn away (left).
        self.assertTrue(state.block_forward)
        self.assertEqual(state.away_direction, 1.0)
        self.assertEqual(
            state.nearest.building, "Sidesplitter's Mending"
        )
        masked = bias_and_guard(
            self.cog,
            self.follower,
            self.follower.update((0.0, 0.0), self.FACING_PLUS_X),
            None,
            state,
        )
        self.assertFalse(masked.command.forward)
        self.assertTrue(masked.command.left)


RECORDING = Path("recordings") / "20260722-034922"
# Final frames of the run: the Bottom Feeder battle's gag panel on screen.
BATTLE_FRAMES = ("rec_18914093.png", "rec_18915000.png", "rec_18915703.png")
# Mid-run frames without battle UI: wiggling into the cog's face, street
# driving near the playground, and the battle-intro camera pan (no panel).
NO_BATTLE_FRAMES = (
    "rec_18907609.png",
    "rec_18910390.png",
    "rec_18912687.png",
)


@unittest.skipUnless(RECORDING.exists(), "recording 20260722-034922 missing")
class BattleFrameFixtureTests(unittest.TestCase):
    """The detector against real frames from recording 20260722-034922."""

    def load(self, name: str) -> np.ndarray:
        frame = cv.imread(str(RECORDING / name))
        self.assertIsNotNone(frame, f"could not read {name}")
        return frame

    def test_battle_frames_detect_the_battle_ui(self) -> None:
        for name in BATTLE_FRAMES:
            with self.subTest(frame=name):
                frame = self.load(name)
                self.assertTrue(is_battle_frame(frame))
                # The battle screen must not read as a loading blackout.
                self.assertFalse(is_black_screen(frame))

    def test_street_frames_do_not_detect_a_battle(self) -> None:
        for name in NO_BATTLE_FRAMES:
            with self.subTest(frame=name):
                self.assertFalse(is_battle_frame(self.load(name)))

    def test_empty_frame_is_not_a_battle(self) -> None:
        self.assertFalse(is_battle_frame(np.zeros((60, 80, 3), np.uint8)))


class RuntimeMissionSwapTests(unittest.TestCase):
    """load_mission / park -- the primitives the task executor drives."""

    def _driving_runner(self) -> MissionRunner:
        runner = MissionRunner(loopylane_loop())
        # ACQUIRING -> DRIVING on the first coordinate lock.
        runner.update(observation(0.0, ready=True))
        self.assertEqual(runner.state, MissionRunner.DRIVING)
        return runner

    def test_load_mission_resets_to_acquiring_leg_zero(self) -> None:
        from ttbot.mission.navigate_mission import HomeTarget, Leg, LabelTarget, Mission

        runner = self._driving_runner()
        runner.leg_index = 1
        new = Mission(
            name="swapped",
            legs=(
                Leg("loopylane", LabelTarget("mml-tunnel"),
                    home_target=HomeTarget("Bloodsucker")),
            ),
        )
        runner.load_mission(new)
        self.assertIs(runner.mission, new)
        self.assertEqual(runner.leg_index, 0)
        self.assertEqual(runner.state, MissionRunner.ACQUIRING)
        self.assertIsNone(runner.failure)
        # Re-arms the driving/replan edges for the live loop.
        directive = runner.update(observation(1.0, ready=False))
        self.assertTrue(directive.needs_replan)
        self.assertTrue(directive.reset_coordinates)
        self.assertTrue(directive.graph_changed)

    def test_load_mission_recovers_from_failed(self) -> None:
        runner = self._driving_runner()
        runner._fail("boom", 5.0)
        self.assertEqual(runner.state, MissionRunner.FAILED)
        runner.load_mission(loopylane_shuttle())
        self.assertEqual(runner.state, MissionRunner.ACQUIRING)
        self.assertIsNone(runner.failure)

    def test_park_forces_idle_from_any_state(self) -> None:
        runner = self._driving_runner()
        runner.park()
        self.assertEqual(runner.state, MissionRunner.IDLE)
        self.assertFalse(runner.status().controls_enabled)
        # Even from a terminal state (stop() refuses this; park() does not).
        runner._enter(MissionRunner.DONE, 9.0)
        runner.park()
        self.assertEqual(runner.state, MissionRunner.IDLE)


class LegHomeTargetTests(unittest.TestCase):
    def test_home_target_defaults_none_and_is_additive(self) -> None:
        from ttbot.mission.navigate_mission import HomeTarget, Leg, NodeTarget

        plain = Leg("loopylane", NodeTarget(32, "Bottled Cans"))
        self.assertIsNone(plain.home_target)
        self.assertEqual(plain.target.resolve(nx.Graph()), 32)
        self.assertIn("Bottled Cans", plain.description)

        homed = Leg("loopylane", NodeTarget(1), home_target=HomeTarget("Cog", 5))
        self.assertEqual(homed.home_target, HomeTarget("Cog", 5))


class _FakeReader:
    """InitRunner stand-in: hands a report back exactly once, like the real one."""

    def __init__(self) -> None:
        self.busy = False
        self.starts = 0
        self._done = None

    def start(self, **kwargs) -> bool:
        if self.busy:
            return False
        self.starts += 1
        self.busy = True
        return True

    def finish(self, report=None, error=None) -> None:
        self.busy = False
        self._done = (report, error)

    def poll(self):
        done, self._done = self._done, None
        return done


class _Slot:
    def __init__(self, task):
        self.task = task


class _Task:
    def __init__(self, kind, progress=None, cog=None, npc=None, item=None):
        self.kind = kind
        self.progress = progress
        self.cog = cog
        self.npc = npc
        self.item = item


def _report(*tasks):
    return type("R", (), {"slots": [_Slot(t) for t in tasks]})()


class SlotProgressTests(unittest.TestCase):
    def test_a_second_cog_task_cannot_hijack_the_running_ones_count(self) -> None:
        wanted = _Task("DEFEAT_COG", cog="Bloodsucker")
        report = _report(
            _Task("DEFEAT_COG", progress=(4, 4), cog="Flunky"),
            _Task("DEFEAT_COG", progress=(1, 6), cog="Bloodsucker"),
        )
        self.assertEqual(slot_progress(report, wanted), (1, 6))

    def test_a_card_without_a_progress_bar_is_skipped(self) -> None:
        wanted = _Task("DEFEAT_COG", cog="Flunky")
        report = _report(_Task("DEFEAT_COG", cog="Flunky"))
        self.assertIsNone(slot_progress(report, wanted))

    def test_no_task_matches_the_first_card_with_progress(self) -> None:
        report = _report(_Task("VISIT"), _Task("DEFEAT_COG", progress=(2, 3)))
        self.assertEqual(slot_progress(report, None), (2, 3))


class TaskOnPageTests(unittest.TestCase):
    """"Is my card still there?" -- the only completion a RECOVER task has."""

    def _recover(self, item="A Goldfish Receipt"):
        return _Task("RECOVER", cog="Cogs", item=item)

    def test_the_same_card_is_still_pending(self) -> None:
        self.assertIs(
            task_on_page(_report(self._recover()), self._recover()), True)

    def test_ocr_wobble_in_the_item_name_is_still_the_same_card(self) -> None:
        """Two reads of one card by one pipeline; only the wobble differs."""
        report = _report(self._recover("A Goldfish Receipi"))
        self.assertIs(task_on_page(report, self._recover()), True)

    def test_the_turn_in_card_that_replaces_it_is_not_it(self) -> None:
        """A finished task is REPLACED by a COMPLETE card, never ticked."""
        report = _report(_Task("COMPLETE", npc="HQ Officer"))
        self.assertIs(task_on_page(report, self._recover()), False)

    def test_a_different_recover_task_is_not_it(self) -> None:
        report = _report(self._recover("A Cog Part"))
        self.assertIs(task_on_page(report, self._recover()), False)

    def test_an_empty_read_cannot_tell(self) -> None:
        """``read_tasks_via_book`` returns [] for a page it never reached."""
        self.assertIsNone(task_on_page(_report(), self._recover()))
        self.assertIsNone(
            task_on_page(_report(None, None), self._recover()))

    def test_a_task_with_no_kind_cannot_be_matched(self) -> None:
        self.assertIsNone(task_on_page(_report(self._recover()), None))


class BookProgressProbeTests(unittest.TestCase):
    """The probe is the executor's ProgressVerifier and the dashboard's refresh."""

    def setUp(self) -> None:
        self.reader = _FakeReader()
        self.seen = []
        self.probe = BookProgressProbe(
            self.reader,
            start_read=self.reader.start,
            on_progress=self.seen.append,
            verifiable=lambda task: getattr(task, "kind", None) is not None,
            log=lambda *a, **k: None,
        )

    def test_a_finished_read_feeds_both_the_dashboard_and_the_executor(self) -> None:
        task = _Task("DEFEAT_COG", cog="Flunky")
        self.assertTrue(self.probe.start(task))
        self.assertIsNone(self.probe.poll())            # still running
        self.reader.finish(_report(_Task("DEFEAT_COG", progress=(3, 5),
                                         cog="Flunky")))
        self.probe.pump()
        self.assertEqual(self.seen, [(3, 5)])
        reading = self.probe.poll()
        self.assertEqual(reading.progress, (3, 5))
        self.assertIsNone(self.probe.poll())            # handed back once only

    def test_a_failed_read_is_inconclusive_not_zero_progress(self) -> None:
        self.probe.start(_Task("DEFEAT_COG"))
        self.reader.finish(None, "book never opened")
        self.probe.pump()
        reading = self.probe.poll()
        self.assertIsNone(reading.progress)
        self.assertIn("book", reading.error)
        self.assertEqual(self.seen, [])

    def test_an_unmatched_card_is_inconclusive(self) -> None:
        self.probe.start(_Task("DEFEAT_COG", cog="Bloodsucker"))
        self.reader.finish(_report(_Task("VISIT", progress=(0, 1))))
        self.probe.pump()
        self.assertIsNone(self.probe.poll().progress)

    def test_a_card_with_no_bar_still_reports_whether_it_is_there(self) -> None:
        """The RECOVER path: no N/M, but the page answered the coarse question."""
        task = _Task("RECOVER", cog="Cogs", item="A Goldfish Receipt")
        self.probe.start(task)
        self.reader.finish(_report(_Task("RECOVER", cog="Cogs",
                                         item="A Goldfish Receipt")))
        self.probe.pump()
        reading = self.probe.poll()
        self.assertIsNone(reading.progress)
        self.assertIs(reading.pending, True)
        self.assertEqual(self.seen, [])         # nothing for the dashboard

    def test_a_card_replaced_by_its_turn_in_reads_as_gone(self) -> None:
        task = _Task("RECOVER", cog="Cogs", item="A Goldfish Receipt")
        self.probe.start(task)
        self.reader.finish(_report(_Task("COMPLETE", npc="HQ Officer")))
        self.probe.pump()
        self.assertIs(self.probe.poll().pending, False)

    def test_a_busy_reader_refuses_to_start_a_second_read(self) -> None:
        self.assertTrue(self.probe.start(_Task("DEFEAT_COG")))
        self.assertFalse(self.probe.start(_Task("DEFEAT_COG")))
        self.assertEqual(self.reader.starts, 1)

    def test_a_new_read_drops_an_abandoned_ones_answer(self) -> None:
        # The battle-mid-check path: the first read lands with nobody waiting,
        # and must not be handed to the NEXT verification as its answer.
        self.probe.start(_Task("DEFEAT_COG", cog="Flunky"))
        self.reader.finish(_report(_Task("DEFEAT_COG", progress=(1, 5),
                                         cog="Flunky")))
        self.probe.pump()
        self.probe.start(_Task("DEFEAT_COG", cog="Flunky"))
        self.assertIsNone(self.probe.poll())

    def test_an_untyped_task_cannot_be_verified(self) -> None:
        self.assertTrue(self.probe.can_verify(_Task("DEFEAT_COG")))
        self.assertFalse(self.probe.can_verify(None))


class FoldedVerifyReadTests(unittest.TestCase):
    """The one-trip completion check (2026-08-02).

    Two behaviours share the verify read's single book trip: the poster-colour
    census delivers the executor's verdict BEFORE (and independently of) the
    OCR parse, and a read that concluded "complete" keeps its parsed report so
    ``task_finished`` never opens the book a second time to ask "what's next?".
    """

    def setUp(self) -> None:
        self.reader = _FakeReader()
        self.quick = {"armed": False, "complete": False}
        self.refreshed = []
        self.refresh_failures = []
        self.probe = BookProgressProbe(
            self.reader,
            start_read=self.reader.start,
            on_progress=lambda p: None,
            verifiable=lambda task: True,
            quick_state=self.quick,
            on_refresh=self.refreshed.append,
            on_refresh_failed=lambda: self.refresh_failures.append(True),
            log=lambda *a, **k: None,
        )

    def _quick_complete(self) -> None:
        self.quick["armed"] = True
        self.quick["complete"] = True

    def test_all_green_posters_deliver_the_verdict_before_the_parse(self) -> None:
        task = _Task("RECOVER", cog="Cogs", item="A Goldfish Receipt")
        self.probe.start(task)
        self._quick_complete()
        self.probe.pump()                       # reader still busy: no report
        reading = self.probe.poll()
        self.assertIsNotNone(reading)
        self.assertIs(reading.pending, False)   # complete, said by colour alone

    def test_a_cream_poster_keeps_the_verdict_with_the_parse(self) -> None:
        """The 1_of_3_defeated page: a green card beside a running hunt."""
        task = _Task("DEFEAT_COG", cog="Flunky")
        self.probe.start(task)
        self.quick["armed"] = True
        self.quick["complete"] = False          # census saw a cream poster
        self.probe.pump()
        self.assertIsNone(self.probe.poll())    # nothing until the parse lands

    def test_a_turn_in_tasks_own_green_card_is_not_a_completion(self) -> None:
        """For a COMPLETE task an all-green page means still PENDING."""
        self.probe.start(_Task("COMPLETE", npc="HQ Officer"))
        self._quick_complete()
        self.probe.pump()
        self.assertIsNone(self.probe.poll())

    def test_the_parse_that_follows_is_kept_as_the_refresh(self) -> None:
        task = _Task("RECOVER", cog="Cogs", item="A Goldfish Receipt")
        self.probe.start(task)
        self._quick_complete()
        self.probe.pump()
        self.probe.poll()
        report = _report(_Task("COMPLETE", npc="HQ Officer"))
        self.reader.finish(report)
        self.probe.pump()
        status, got = self.probe.take_refresh(task)
        self.assertEqual(status, "ready")
        self.assertIs(got, report)
        # handed over exactly once
        self.assertEqual(self.probe.take_refresh(task), ("none", None))

    def test_an_ack_that_beats_the_parse_gets_the_refresh_on_landing(self) -> None:
        task = _Task("RECOVER", cog="Cogs", item="A Goldfish Receipt")
        self.probe.start(task)
        self._quick_complete()
        self.probe.pump()
        self.probe.poll()
        # task_finished runs while the parse is still in the book
        self.assertEqual(self.probe.take_refresh(task), ("pending", None))
        report = _report(_Task("COMPLETE", npc="HQ Officer"))
        self.reader.finish(report)
        self.probe.pump()
        self.assertEqual(self.refreshed, [report])

    def test_a_parse_failure_after_the_verdict_asks_for_a_fresh_read(self) -> None:
        task = _Task("RECOVER", cog="Cogs", item="A Goldfish Receipt")
        self.probe.start(task)
        self._quick_complete()
        self.probe.pump()
        self.probe.poll()
        self.assertEqual(self.probe.take_refresh(task), ("pending", None))
        self.reader.finish(None, "book never opened")
        self.probe.pump()
        self.assertEqual(self.refresh_failures, [True])
        self.assertEqual(self.refreshed, [])
        self.assertEqual(self.probe.take_refresh(task), ("none", None))

    def test_a_card_gone_ocr_completion_also_folds_the_refresh(self) -> None:
        """No census needed: the parse itself said the card was replaced."""
        task = _Task("RECOVER", cog="Cogs", item="A Goldfish Receipt")
        self.probe.start(task)
        report = _report(_Task("COMPLETE", npc="HQ Officer"))
        self.reader.finish(report)
        self.probe.pump()
        self.assertIs(self.probe.poll().pending, False)
        status, got = self.probe.take_refresh(task)
        self.assertEqual(status, "ready")
        self.assertIs(got, report)

    def test_a_book_count_completion_does_not_fold(self) -> None:
        """The finished card is still ON that report -- re-offering it as an
        option is how a completed hunt gets run twice (FM-22's shape)."""
        task = _Task("DEFEAT_COG", cog="Flunky")
        self.probe.start(task)
        self.reader.finish(_report(_Task("DEFEAT_COG", progress=(5, 5),
                                         cog="Flunky")))
        self.probe.pump()
        self.assertEqual(self.probe.poll().progress, (5, 5))
        self.assertEqual(self.probe.take_refresh(task), ("none", None))

    def test_a_different_tasks_refresh_is_not_handed_over(self) -> None:
        task = _Task("RECOVER", cog="Cogs", item="A Goldfish Receipt")
        self.probe.start(task)
        self.reader.finish(_report(_Task("COMPLETE", npc="HQ Officer")))
        self.probe.pump()
        self.probe.poll()
        other = _Task("VISIT", npc="Honey Haha")
        self.assertEqual(self.probe.take_refresh(other), ("none", None))

    def test_a_new_read_drops_a_stale_refresh(self) -> None:
        task = _Task("RECOVER", cog="Cogs", item="A Goldfish Receipt")
        self.probe.start(task)
        self.reader.finish(_report(_Task("COMPLETE", npc="HQ Officer")))
        self.probe.pump()
        self.probe.poll()
        self.probe.start(task)                  # a fresh read supersedes it
        self.assertEqual(self.probe.take_refresh(task), ("none", None))

    def test_a_probe_without_quick_state_behaves_as_before(self) -> None:
        plain = BookProgressProbe(
            self.reader,
            start_read=self.reader.start,
            on_progress=lambda p: None,
            verifiable=lambda task: True,
            log=lambda *a, **k: None,
        )
        task = _Task("DEFEAT_COG", cog="Flunky")
        plain.start(task)
        plain.pump()
        self.assertIsNone(plain.poll())


class PerfCounterClosureTests(unittest.TestCase):
    """The perf line's counters must be declared ``nonlocal`` in render_tick.

    ``main()`` has no test coverage and cannot easily get any, so this reads it
    statically instead.  A counter that ``main()`` initialises and
    ``render_tick`` increments becomes a render_tick LOCAL the moment the
    ``nonlocal`` is forgotten -- ``main()``'s copy is never touched, and the
    first read before that call's own ``+= 1`` raises ``UnboundLocalError``.
    Live that means the run dies at the first perf report (``PERF_REPORT_S``,
    10 s) or the first counted event, whichever comes first; ``perf_teleports``
    shipped exactly like that.  Nothing else can catch it: it is invisible to
    import, to a syntax check and to every test that does not run ``main()``.
    """

    def test_every_perf_counter_render_tick_writes_is_nonlocal(self) -> None:
        import ast

        from ttbot.mission import navigate_mission

        tree = ast.parse(Path(navigate_mission.__file__).read_text())
        main = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        render_tick = next(
            node for node in ast.walk(main)
            if isinstance(node, ast.FunctionDef) and node.name == "render_tick"
        )
        declared = {
            name
            for node in ast.walk(render_tick)
            if isinstance(node, ast.Nonlocal)
            for name in node.names
        }

        class Bound(ast.NodeVisitor):
            """Names STORED in this function's own body, ignoring nested defs."""

            def __init__(self) -> None:
                self.names: set[str] = set()

            def visit_FunctionDef(self, node) -> None:      # noqa: N802
                pass

            def visit_Name(self, node) -> None:             # noqa: N802
                if isinstance(node.ctx, ast.Store):
                    self.names.add(node.id)

        bound = Bound()
        for statement in render_tick.body:
            bound.visit(statement)
        written = {name for name in bound.names if name.startswith("perf_")}
        self.assertTrue(written, "render_tick stopped writing perf counters?")
        self.assertEqual(sorted(written - declared), [])


class AutoModeArgumentTests(unittest.TestCase):
    """--auto and the three ways of opting out of it (auto_requested)."""

    def parse(self, *argv):
        return build_parser().parse_args(list(argv))

    def test_a_bare_run_drives_the_task_list(self) -> None:
        args = self.parse()
        self.assertIsNone(args.mission)
        self.assertIsNone(args.auto)
        self.assertTrue(auto_requested(args))

    def test_no_auto_turns_it_off(self) -> None:
        self.assertFalse(auto_requested(self.parse("--no-auto")))

    def test_naming_a_mission_turns_it_off(self) -> None:
        args = self.parse("--mission", "loopylane-shuttle")
        self.assertFalse(auto_requested(args))
        self.assertEqual(args.mission, "loopylane-shuttle")

    def test_auto_wins_over_the_opt_outs(self) -> None:
        self.assertTrue(auto_requested(self.parse("--auto", "--idle")))

    def test_the_unnamed_mission_default_is_still_in_the_registry(self) -> None:
        """--mission lost its argparse default; DEFAULT_MISSION carries it."""
        self.assertIn(DEFAULT_MISSION, MISSIONS)
        self.assertIn(DEFAULT_MISSION, STREET_GRAPH_MISSIONS)


if __name__ == "__main__":
    unittest.main()
