"""The --nav model seam: plan_leg, the steering context, and the fallback."""

import unittest
from types import SimpleNamespace

import ttbot.mission.navigate_mission as nav_mission
from ttbot.mission.street_runtime import build_steering_context
from ttbot.navigation.field_follower import FieldFollower
from ttbot.navigation.gap_planner import GapPlanner
from ttbot.navigation.graph_io import load_graph
from ttbot.navigation.navigation import GraphPlanner, PathFollower
from ttbot.navigation.world_region import (
    WalkableRegion,
    available_zones,
    load_region,
)
from ttbot.paths import GRAPHS_JSON

POSITION = (-200.0, -350.0)
HEADING = 270.0


def _leg():
    return SimpleNamespace(graph_name="sillystreet", arrival_radius=None)


def _controller():
    return SimpleNamespace(stop=lambda: None)


class DefaultNavigatorTests(unittest.TestCase):
    """Model nav is what a bare run drives (2026-08-06).

    Pinned in a test because the default lives in three places -- the argparse
    option, ``NavigationResources.mode`` and the ``getattr`` fallback beside it
    -- and a refactor that flips one silently changes what every unattended
    run does.
    """

    def test_navigation_resources_default_is_model(self):
        nav = nav_mission.NavigationResources(graphs={}, planners={}, targets=[])
        self.assertEqual(nav.mode, "model")

    def test_the_cli_default_is_model(self):
        args = nav_mission.build_parser().parse_args([])
        self.assertEqual(args.nav, "model")

    def test_graph_is_still_reachable(self):
        args = nav_mission.build_parser().parse_args(["--nav", "graph"])
        self.assertEqual(args.nav, "graph")


class PlanLegModeTests(unittest.TestCase):
    def setUp(self):
        if "sillystreet" not in available_zones():
            self.skipTest("no data/world (run tools.extract_world)")
        self.graph = load_graph(GRAPHS_JSON, "sillystreet")
        self.target = next(n for n, d in self.graph.nodes(data=True)
                           if d.get("label") == "ttc")

    def _plan(self, mode, planners):
        nav = nav_mission.NavigationResources(
            graphs={"sillystreet": self.graph}, planners=planners,
            targets=[self.target], mode=mode)
        drive = nav_mission.DrivingState()
        drive.position, drive.heading = POSITION, HEADING
        nav_mission.plan_leg(nav, _leg(), 0, drive, _controller(), log=lambda m: None)
        return drive

    def test_model_mode_builds_a_field_follower_and_no_route(self):
        drive = self._plan("model", {})
        self.assertIsInstance(drive.follower, FieldFollower)
        # No Route object: there is no polyline.  Everything downstream that
        # touches drive.route already guards for None.
        self.assertIsNone(drive.route)
        self.assertIsNone(drive.plan_failure)

    def test_graph_mode_is_untouched(self):
        drive = self._plan("graph", {"sillystreet": GraphPlanner(self.graph)})
        self.assertIsInstance(drive.follower, PathFollower)
        self.assertIsNotNone(drive.route)

    def test_model_mode_falls_back_when_the_zone_has_no_world(self):
        """A zone with no extracted world must still be driven, not refused."""
        nav = nav_mission.NavigationResources(
            graphs={"sillystreet": self.graph},
            planners={"sillystreet": GraphPlanner(self.graph)},
            targets=[self.target], mode="model")
        nav.regions["sillystreet"] = None  # pretend it was never extracted
        drive = nav_mission.DrivingState()
        drive.position, drive.heading = POSITION, HEADING
        nav_mission.plan_leg(nav, _leg(), 0, drive, _controller(), log=lambda m: None)
        self.assertIsInstance(drive.follower, PathFollower)
        self.assertIsNotNone(drive.route)


class InteriorLegTests(unittest.TestCase):
    """A building's inside is a zone like any other, once it is extracted.

    ``region_for_leg`` keys on ``leg.graph_name`` and an interior's key IS its
    graphs.json key, so writing ``data/world/indoor1.json`` is the whole of
    turning that room's legs onto the field.  What is NOT automatic is the goal
    POINT: the leg still resolves its target through the hand graph, so without
    the label lookup the field would be seeded at a node somebody placed by
    standing there -- which for ``indoor1``'s ``exit`` is 0.69 units outside
    the walkable mask.
    """

    KEY = "indoor1"

    def setUp(self):
        if self.KEY not in available_zones():
            self.skipTest("no data/world interiors (run tools.extract_world)")
        self.graph = load_graph(GRAPHS_JSON, self.KEY)
        self.region = load_region(self.KEY)

    def _nav(self, label):
        target = nav_mission.LabelTarget(label).resolve(self.graph)
        return nav_mission.NavigationResources(
            graphs={self.KEY: self.graph},
            planners={self.KEY: GraphPlanner(self.graph)},
            targets=[target], mode="model")

    def _leg(self):
        return SimpleNamespace(graph_name=self.KEY, arrival_radius=2.5)

    def test_the_region_is_offered_to_an_interior_leg(self):
        nav = self._nav("npc")
        self.assertIsNotNone(nav.region_for_leg(self._leg()))

    def test_the_goal_comes_from_the_model_not_the_hand_node(self):
        for label in ("npc", "exit"):
            nav = self._nav(label)
            point = nav_mission._target_point(nav, self._leg(), 0, self.region)
            self.assertEqual(point, self.region.point_by_label(label))

    def test_the_exit_goal_the_graph_gives_is_off_the_mask(self):
        """Why the label lookup is not cosmetic, asserted rather than asserted at.

        Left to the hand node, ``FlowField`` would snap the seed to a cell up
        to 8 units away while ``FieldFollower`` kept measuring arrival against
        the unsnapped point.
        """
        node = self.graph.nodes[nav_mission.LabelTarget("exit").resolve(self.graph)]
        self.assertFalse(self.region.contains(tuple(node["pos"])))
        self.assertTrue(self.region.contains(self.region.point_by_label("exit")))

    def test_both_indoor_legs_plan_on_the_field(self):
        for label in ("npc", "exit"):
            nav = self._nav(label)
            drive = nav_mission.DrivingState()
            drive.position = self.region.point_by_label("expected-spawn")
            drive.heading = 270.0
            nav_mission.plan_leg(nav, self._leg(), 0, drive, _controller(),
                                 log=lambda m: None)
            self.assertIsInstance(drive.follower, FieldFollower, label)
            self.assertIsNone(drive.plan_failure, label)

    def test_graph_mode_still_drives_the_hand_graph(self):
        """The per-leg fallback is what makes this safe to land."""
        nav = self._nav("npc")
        nav.mode = "graph"
        self.assertIsNone(nav.region_for_leg(self._leg()))
        drive = nav_mission.DrivingState()
        drive.position = self.region.point_by_label("expected-spawn")
        drive.heading = 270.0
        nav_mission.plan_leg(nav, self._leg(), 0, drive, _controller(),
                             log=lambda m: None)
        self.assertIsInstance(drive.follower, PathFollower)


class DoorTargetTests(unittest.TestCase):
    """A door the hand graph never recorded, driven off the extracted point.

    Toontown Central graphs two doors and the extraction names nine, so the
    Library, the Bank, the School House, Toon Hall, the Clothing Shop and the
    Pet Shop have an approach point and no node.  The field plans to a point,
    so it needs neither -- but everything that reaches for ``graph.nodes[...]``
    on the way does.
    """

    def setUp(self):
        if "ttc" not in available_zones():
            self.skipTest("no data/world (run tools.extract_world)")
        self.graph = load_graph(GRAPHS_JSON, "ttc")
        self.region = load_region("ttc")
        self.door = self.region.door_by_building("Toontown Library")
        self.target = nav_mission.DoorTarget(
            building="Toontown Library", node=None,
            point=tuple(self.door.approach))

    def _nav(self, mode="model", planners=None):
        return nav_mission.NavigationResources(
            graphs={"ttc": self.graph}, planners=planners or {},
            targets=[self.target.resolve(self.graph)], mode=mode)

    def test_it_resolves_to_itself_when_the_graph_has_no_such_door(self):
        self.assertIs(self.target.resolve(self.graph), self.target)

    def test_the_field_seeds_on_the_extracted_approach(self):
        nav = self._nav()
        leg = SimpleNamespace(graph_name="ttc", arrival_radius=None)
        self.assertEqual(nav_mission._target_point(nav, leg, 0, self.region),
                         tuple(self.door.approach))
        drive = nav_mission.DrivingState()
        drive.position, drive.heading = (0.0, 0.0), 270.0
        nav_mission.plan_leg(nav, leg, 0, drive, _controller(), log=lambda m: None)
        self.assertIsInstance(drive.follower, FieldFollower)
        self.assertIsNone(drive.plan_failure)

    def test_graph_mode_refuses_it_by_name_instead_of_crashing(self):
        """--nav graph cannot route to a door the graph does not have.

        It has to SAY so: GraphPlanner would otherwise raise a "target is not
        in this graph", which reads like a corrupt mission rather than like a
        destination that only exists in the extracted world.
        """
        nav = self._nav("graph", {"ttc": GraphPlanner(self.graph)})
        drive = nav_mission.DrivingState()
        drive.position, drive.heading = (0.0, 0.0), 270.0
        nav_mission.plan_leg(nav, SimpleNamespace(graph_name="ttc",
                                                  arrival_radius=None),
                             0, drive, _controller(), log=lambda m: None)
        self.assertIsNotNone(drive.plan_failure)
        self.assertIn("Toontown Library", drive.plan_failure.message)
        self.assertIn("extracted world", drive.plan_failure.message)

    def test_the_door_guard_whitelists_it_by_position(self):
        """No node to name, so the approach POINT is the whitelist."""
        from ttbot.navigation.door_avoidance import DoorGuard
        guard = DoorGuard()
        state = guard.assess(self.graph, (self.door.approach[0] + 2.0,
                                          self.door.approach[1]), 270.0,
                             target=self.target,
                             target_door=self.target.point)
        self.assertNotIn("Toontown Library",
                         [t.building for t in state.threats])


class StandTargetTests(unittest.TestCase):
    """A fishing dock the hand graph never labelled, driven off the DNA.

    :class:`DoorTargetTests` one door over, and the seams are the same ones:
    the field plans to a point, everything that reaches for
    ``graph.nodes[...]`` on the way does not.  What is different is the hazard
    layer -- a dock is the one destination in the game that is also something
    the router cuts out of the walkable mask.
    """

    def setUp(self):
        if "ttc" not in available_zones():
            self.skipTest("no data/world (run tools.extract_world)")
        self.graph = load_graph(GRAPHS_JSON, "ttc")
        self.region = load_region("ttc")
        self.board = next(h for h in self.region.hazards if h.kind == "fishing")
        self.target = nav_mission.StandTarget(
            name="the fishing dock", node=None, point=self.board.center)

    def _nav(self, mode="model", planners=None):
        return nav_mission.NavigationResources(
            graphs={"ttc": self.graph}, planners=planners or {},
            targets=[self.target.resolve(self.graph)], mode=mode)

    def test_a_graphed_dock_still_resolves_to_its_NODE(self):
        """Toontown Central's pond is graphed and must not move."""
        node = next(n for n, d in self.graph.nodes(data=True)
                    if (d.get("label") or "").startswith("fishing"))
        target = nav_mission.StandTarget(name="the fishing dock", node=node)
        self.assertEqual(target.resolve(self.graph), node)

    def test_it_resolves_to_itself_when_the_graph_has_no_such_node(self):
        self.assertIs(self.target.resolve(self.graph), self.target)

    def test_the_field_seeds_on_the_extracted_board(self):
        nav = self._nav()
        leg = SimpleNamespace(graph_name="ttc", arrival_radius=1.25)
        self.assertEqual(nav_mission._target_point(nav, leg, 0, self.region),
                         self.board.center)
        drive = nav_mission.DrivingState()
        drive.position, drive.heading = (0.0, 0.0), 270.0
        nav_mission.plan_leg(nav, leg, 0, drive, _controller(), log=lambda m: None)
        self.assertIsInstance(drive.follower, FieldFollower)
        self.assertIsNone(drive.plan_failure)

    def test_the_leg_going_TO_a_dock_keeps_it_out_of_the_keepout(self):
        """A dock is a hazard AND a target, and the whitelist is by POSITION.

        Cutting it would delete the destination from the mask the field plans
        on -- which is the same trick ``door_avoidance``'s ``target_door``
        plays, one layer down.
        """
        nav = self._nav()
        leg = SimpleNamespace(graph_name="ttc", arrival_radius=1.25)
        hazards = nav_mission._hazard_points_for(
            nav, leg, self.board.center, self.region)
        self.assertNotIn((self.board.x, self.board.y, self.board.r), hazards)
        self.assertTrue(hazards, "the other hazards should still be cut")

    def test_graph_mode_refuses_it_by_name_instead_of_crashing(self):
        nav = self._nav("graph", {"ttc": GraphPlanner(self.graph)})
        drive = nav_mission.DrivingState()
        drive.position, drive.heading = (0.0, 0.0), 270.0
        nav_mission.plan_leg(nav, SimpleNamespace(graph_name="ttc",
                                                  arrival_radius=1.25),
                             0, drive, _controller(), log=lambda m: None)
        self.assertIsNotNone(drive.plan_failure)
        self.assertIn("the fishing dock", drive.plan_failure.message)
        self.assertIn("extracted world", drive.plan_failure.message)


class InteriorLabelTargetTests(unittest.TestCase):
    """An interior with a region and no hand graph: the Pet Shop.

    :class:`StandTargetTests` indoors.  ``data/world/petshop.json`` names
    ``npc``, ``exit`` and ``expected-spawn``, ``graphs.json`` has no
    ``petshop`` entry, and both indoor missions steer at those labels -- so
    until the label learned to carry a point, the room the extraction knows
    exactly could not be routed at all and a live visit stood still inside it.

    The graphed rooms are the other half of every test here: they must resolve
    to the same node id they always did, or a change meant for one ungraphed
    interior has quietly moved five driven ones.
    """

    GRAPHED = ("indoor0", "indoor1", "indoor2", "gagshop", "toonhq")

    def setUp(self):
        if "petshop" not in available_zones():
            self.skipTest("no data/world (run tools.extract_world)")
        self.region = load_region("petshop")
        self.npc = self.region.point_by_label("npc")
        self.target = nav_mission.InteriorLabelTarget("npc", self.npc)

    def _nav(self, mode="model", planners=None, graphs=None):
        return nav_mission.NavigationResources(
            graphs=graphs if graphs is not None else {},
            planners=planners or {},
            targets=[self.target.resolve(
                (graphs or {}).get("petshop") or nav_mission._EMPTY_GRAPH)],
            mode=mode)

    def test_a_graphed_interior_still_resolves_to_its_NODE(self):
        from ttbot.mission import task_missions

        for key in self.GRAPHED:
            graph = load_graph(GRAPHS_JSON, key)
            for label in ("npc", "exit"):
                node = next(n for n, d in graph.nodes(data=True)
                            if d.get("label") == label)
                target = task_missions._interior_target(key, label)
                self.assertEqual(target.resolve(graph), node,
                                 f"{key} {label} moved off its graph node")

    def test_it_resolves_to_itself_when_the_graph_has_no_such_node(self):
        self.assertIs(self.target.resolve(nav_mission._EMPTY_GRAPH), self.target)

    def test_no_node_and_no_point_still_raises_the_graphs_own_error(self):
        """A mis-labelled interior must fail exactly as it did before."""
        with self.assertRaises(ValueError):
            nav_mission.InteriorLabelTarget("npc").resolve(
                nav_mission._EMPTY_GRAPH)

    def test_the_field_seeds_on_the_extracted_npc_point(self):
        nav = self._nav()
        leg = SimpleNamespace(graph_name="petshop", arrival_radius=2.5)
        self.assertEqual(nav_mission._target_point(nav, leg, 0, self.region),
                         self.npc)
        drive = nav_mission.DrivingState()
        drive.position = self.region.point_by_label("expected-spawn")
        drive.heading = 0.0
        nav_mission.plan_leg(nav, leg, 0, drive, _controller(),
                             log=lambda m: None)
        self.assertIsInstance(drive.follower, FieldFollower)
        self.assertIsNone(drive.plan_failure)

    def test_the_walk_back_out_plans_too(self):
        """The exit leg is the half a visit cannot end without."""
        exit_point = self.region.point_by_label("exit")
        target = nav_mission.InteriorLabelTarget("exit", exit_point)
        nav = nav_mission.NavigationResources(
            graphs={}, planners={},
            targets=[target.resolve(nav_mission._EMPTY_GRAPH)])
        drive = nav_mission.DrivingState()
        drive.position = self.region.point_by_label("npc")
        drive.heading = 0.0
        nav_mission.plan_leg(nav, SimpleNamespace(graph_name="petshop",
                                                  arrival_radius=None),
                             0, drive, _controller(), log=lambda m: None)
        self.assertIsInstance(drive.follower, FieldFollower)
        self.assertIsNone(drive.plan_failure)

    def test_graph_mode_refuses_it_by_name_instead_of_crashing(self):
        nav = self._nav("graph")
        drive = nav_mission.DrivingState()
        drive.position, drive.heading = self.npc, 0.0
        nav_mission.plan_leg(nav, SimpleNamespace(graph_name="petshop",
                                                  arrival_radius=2.5),
                             0, drive, _controller(), log=lambda m: None)
        self.assertIsNotNone(drive.plan_failure)
        self.assertIn("npc", drive.plan_failure.message)
        self.assertIn("extracted world", drive.plan_failure.message)


class SteeringSeamTests(unittest.TestCase):
    """What GapPlanner is handed, in each mode."""

    def setUp(self):
        if "sillystreet" not in available_zones():
            self.skipTest("no data/world (run tools.extract_world)")
        self.graph = load_graph(GRAPHS_JSON, "sillystreet")
        self.target = next(n for n, d in self.graph.nodes(data=True)
                           if d.get("label") == "ttc")

    def _context(self, mode, planners):
        nav = nav_mission.NavigationResources(
            graphs={"sillystreet": self.graph}, planners=planners,
            targets=[self.target], mode=mode)
        drive = nav_mission.DrivingState()
        drive.position, drive.heading = POSITION, HEADING
        nav_mission.plan_leg(nav, _leg(), 0, drive, _controller(), log=lambda m: None)
        command = drive.follower.update(drive.position, drive.heading)
        return command, build_steering_context(
            drive.follower, command, drive.position, drive.heading, None)

    def test_model_mode_hands_the_gap_planner_the_region(self):
        _command, context = self._context("model", {})
        self.assertEqual([type(a).__name__ for a in context.walkable],
                         ["WalkableRegion"])

    def test_graph_mode_still_hands_it_corridors(self):
        _command, context = self._context(
            "graph", {"sillystreet": GraphPlanner(self.graph)})
        self.assertIn("CorridorArea",
                      [type(a).__name__ for a in context.walkable])

    def test_the_bias_identity_holds_in_model_mode(self):
        """bias := chosen_target_bearing - route_heading_error, unchanged."""
        _command, context = self._context("model", {})
        decision = GapPlanner().plan([], context)
        bias = decision.target_bearing - context.route_heading_error
        self.assertAlmostEqual(context.route_heading_error + bias,
                               decision.target_bearing, places=6)

    def test_the_region_leaves_the_gap_planner_real_gaps(self):
        _command, context = self._context("model", {})
        decision = GapPlanner().plan([], context)
        self.assertTrue(decision.context_used)
        self.assertGreater(len(decision.gaps), 0)


class FollowerAttributeProtocolTests(unittest.TestCase):
    """Everything street_runtime reads off a follower, on both followers.

    ``apply_heading_bias`` re-derives the keys after the avoidance merge and
    reads ``stop_to_turn_angle`` / ``steering_deadband`` off the follower
    object.  A follower missing either crashes the first tick a cog bias
    fires -- which is exactly what happened on the first live model-nav leg,
    ~90 seconds in, on Loopy Lane.
    """

    NEEDED = ("steering_deadband", "stop_to_turn_angle", "walkable_areas")

    def test_field_follower_has_them(self):
        poly = {"exterior": [[0, 0], [80, 0], [80, 80], [0, 80]], "holes": []}
        region = WalkableRegion("t", [poly], [0, 0, 80, 80])
        follower = FieldFollower(region, (60.0, 60.0))
        for name in self.NEEDED:
            self.assertTrue(hasattr(follower, name), name)
        self.assertIsInstance(follower.steering_deadband, float)
        self.assertIsInstance(follower.stop_to_turn_angle, float)

    def test_the_bias_merge_runs_against_a_field_follower(self):
        from dataclasses import replace as _replace
        from ttbot.mission.street_runtime import apply_heading_bias
        poly = {"exterior": [[0, 0], [80, 0], [80, 80], [0, 80]], "holes": []}
        region = WalkableRegion("t", [poly], [0, 0, 80, 80])
        follower = FieldFollower(region, (60.0, 60.0))
        command = follower.update((10.0, 10.0), 0.0)
        avoidance = SimpleNamespace(heading_bias=25.0, forward_allowed=True,
                                    hold_turn=False, away_direction=1.0)
        merged = apply_heading_bias(follower, command, avoidance)
        self.assertAlmostEqual(merged.heading_error,
                               command.heading_error + 25.0, places=6)


class WalkableAreasProtocolTests(unittest.TestCase):
    """Both followers answer the one question build_steering_context asks."""

    def test_field_follower_answers_with_its_region(self):
        poly = {"exterior": [[0, 0], [80, 0], [80, 80], [0, 80]], "holes": []}
        region = WalkableRegion("t", [poly], [0, 0, 80, 80])
        follower = FieldFollower(region, (60.0, 60.0))
        command = follower.update((10.0, 10.0), 0.0)
        self.assertEqual(follower.walkable_areas(command), (region,))


if __name__ == "__main__":
    unittest.main()
