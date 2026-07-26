"""Golden tests for the task -> legs mission builder (task_missions)."""

import unittest
from pathlib import Path

from door_avoidance import DoorGuard
from graph_io import load_graph
from navigate_mission import AdjacentTarget, HomeTarget, NodeTarget
from navigation import game_heading_to_math  # noqa: F401  (ensures import graph)
from task_missions import (
    UnsupportedTaskError,
    _return_leg,
    build_task_mission,
)
from task_resolver import COG, DOOR, NONE, CogSpec, ResolvedDestination


def _visit_dest():
    return ResolvedDestination(
        resolvable=True, target_kind=DOOR, playground="Toontown Central",
        street="loopylane", street_name="Loopy Lane", door_node=32,
        building="Bottled Cans", reason="matched door 'Bottled Cans'",
    )


def _cog_dest(count=1, name="Bloodsucker", min_level=None):
    return ResolvedDestination(
        resolvable=True, target_kind=COG, playground="Toontown Central",
        street="loopylane", street_name="Loopy Lane",
        cog_spec=CogSpec(name=name, dept="Lawbot", min_level=min_level, count=count),
        reason="farm cogs",
    )


class VisitMissionTests(unittest.TestCase):
    def test_visit_with_playground_prefix(self) -> None:
        plan = build_task_mission(_visit_dest(), start_on_street=False)
        self.assertEqual(plan.kind, "VISIT")
        self.assertEqual(plan.door_node, 32)
        self.assertEqual(plan.building, "Bottled Cans")
        self.assertIsNone(plan.mission.cycle_from)
        legs = plan.mission.legs
        self.assertEqual(len(legs), 2)
        # Leg 0: hard-coded ttc -> Loopy Lane tunnel approach (avoidance off).
        self.assertEqual(legs[0].graph_name, "ttc")
        self.assertTrue(legs[0].drive_through)
        self.assertFalse(legs[0].avoidance)
        # Leg 1: the door leg -- targets the door NODE, drive-through so the
        # entry black screen advances (and WrongInteriorDetector exempts it).
        self.assertEqual(legs[1].graph_name, "loopylane")
        self.assertIsInstance(legs[1].target, NodeTarget)
        self.assertEqual(legs[1].target.node, 32)
        self.assertTrue(legs[1].drive_through)
        self.assertTrue(legs[1].avoidance)
        self.assertIsNone(legs[1].home_target)

    def test_visit_already_on_street_drops_playground_leg(self) -> None:
        plan = build_task_mission(_visit_dest(), start_on_street=True)
        self.assertEqual(len(plan.mission.legs), 1)
        self.assertEqual(plan.mission.legs[0].target.node, 32)

    def test_door_leg_target_resolves_to_the_door_node(self) -> None:
        graph = load_graph(Path("graphs.json"), "loopylane")
        plan = build_task_mission(_visit_dest(), start_on_street=True)
        self.assertEqual(plan.mission.legs[0].target.resolve(graph), 32)

    def test_target_door_is_whitelisted_by_the_guard(self) -> None:
        # The value the live loop feeds DoorGuard.assess(target_door=) is the
        # resolved door node; prove the guard never treats it as a threat.
        graph = load_graph(Path("graphs.json"), "loopylane")
        door_pos = tuple(graph.nodes[32]["pos"])
        guard = DoorGuard()
        # Stand right on the doormat, facing it: without whitelisting this would
        # hard-block; with target_door=32 the guard stays disengaged w.r.t. it.
        state = guard.assess(
            graph, door_pos, 270.0, target=32, target_door=32
        )
        self.assertFalse(any(t.node == 32 for t in state.threats))


class CogMissionTests(unittest.TestCase):
    def test_cog_with_playground_prefix_and_homing(self) -> None:
        plan = build_task_mission(_cog_dest(count=1), start_on_street=False)
        self.assertEqual(plan.kind, "COG")
        self.assertEqual(plan.defeat_count, 1)
        self.assertEqual(plan.home_target, HomeTarget("Bloodsucker", None, 1))
        legs = plan.mission.legs
        self.assertEqual(len(legs), 3)
        self.assertEqual(legs[0].graph_name, "ttc")     # playground approach
        self.assertIsNone(legs[0].home_target)          # no homing in the pg
        # Two shuttle legs, homing armed on each, cycling over them.
        self.assertEqual(plan.mission.cycle_from, 1)
        for leg in legs[1:]:
            self.assertIsInstance(leg.target, AdjacentTarget)
            self.assertEqual(leg.home_target, HomeTarget("Bloodsucker", None, 1))

    def test_cog_already_on_street_cycles_from_zero(self) -> None:
        plan = build_task_mission(_cog_dest(count=3), start_on_street=True)
        self.assertEqual(len(plan.mission.legs), 2)
        self.assertEqual(plan.mission.cycle_from, 0)
        self.assertEqual(plan.defeat_count, 3)

    def test_cog_default_count_is_one(self) -> None:
        plan = build_task_mission(_cog_dest(count=None), start_on_street=True)
        self.assertEqual(plan.defeat_count, 1)

    def test_min_level_flows_into_home_target(self) -> None:
        plan = build_task_mission(
            _cog_dest(count=2, min_level=6), start_on_street=True
        )
        self.assertEqual(plan.home_target.min_level, 6)


class RefusalTests(unittest.TestCase):
    def test_unresolvable_is_refused(self) -> None:
        dest = ResolvedDestination(resolvable=False, reason="building not found")
        with self.assertRaises(UnsupportedTaskError) as cm:
            build_task_mission(dest, start_on_street=False)
        self.assertIn("building not found", str(cm.exception))

    def test_unsupported_street_is_refused(self) -> None:
        dest = ResolvedDestination(
            resolvable=True, target_kind=COG, street="altoavenue",
            street_name="Alto Avenue", cog_spec=CogSpec(name="Cog"),
        )
        with self.assertRaises(UnsupportedTaskError) as cm:
            build_task_mission(dest, start_on_street=False)
        self.assertIn("Alto Avenue", str(cm.exception))
        self.assertIn("not graphed", str(cm.exception))

    def test_visit_on_silly_street_routes_through_its_own_tunnel(self) -> None:
        dest = ResolvedDestination(
            resolvable=True, target_kind=DOOR, street="sillystreet",
            street_name="Silly Street", door_node=65,
            building="The Laughin' Place",
        )
        plan = build_task_mission(dest, start_on_street=False)
        approach, door = plan.mission.legs
        self.assertEqual(approach.graph_name, "ttc")
        self.assertEqual(approach.target.label, "sillystreet")
        self.assertEqual(door.graph_name, "sillystreet")

    def test_cog_hunt_on_a_one_tunnel_street_is_refused(self) -> None:
        dest = ResolvedDestination(
            resolvable=True, target_kind=COG, street="sillystreet",
            street_name="Silly Street", cog_spec=CogSpec(name="Cog"),
        )
        with self.assertRaises(UnsupportedTaskError) as cm:
            build_task_mission(dest, start_on_street=False)
        self.assertIn("one tunnel", str(cm.exception))

    def test_none_target_kind_is_refused(self) -> None:
        dest = ResolvedDestination(
            resolvable=True, target_kind=NONE, street="loopylane",
        )
        with self.assertRaises(UnsupportedTaskError):
            build_task_mission(dest, start_on_street=False)


class PlaygroundDoorMissionTests(unittest.TestCase):
    """A door in the playground itself (Toon HQ) needs no tunnel leg."""

    def _hq(self, **kwargs):
        return ResolvedDestination(
            resolvable=True, target_kind=DOOR, street="ttc",
            street_name="Toontown Central", door_node=11, building="Toon HQ",
            **kwargs,
        )

    def test_single_leg_on_the_playground_graph(self) -> None:
        plan = build_task_mission(self._hq(), start_on_street=False)
        self.assertEqual(plan.kind, "VISIT")
        self.assertEqual(len(plan.mission.legs), 1)
        leg = plan.mission.legs[0]
        self.assertEqual(leg.graph_name, "ttc")
        self.assertTrue(leg.drive_through)

    def test_no_playground_approach_leg_is_prepended(self) -> None:
        """start_on_street=False must NOT add the ttc->loopylane tunnel leg."""
        plan = build_task_mission(self._hq(), start_on_street=False)
        self.assertEqual(
            [leg.graph_name for leg in plan.mission.legs], ["ttc"]
        )

    def test_avoidance_is_off_in_the_playground(self) -> None:
        plan = build_task_mission(self._hq(), start_on_street=False)
        self.assertFalse(plan.mission.legs[0].avoidance)

    def test_carries_the_door_node_and_building(self) -> None:
        plan = build_task_mission(self._hq(), start_on_street=False)
        self.assertEqual(plan.door_node, 11)
        self.assertEqual(plan.building, "Toon HQ")

    def test_mission_does_not_cycle(self) -> None:
        plan = build_task_mission(self._hq(), start_on_street=False)
        self.assertIsNone(plan.mission.cycle_from)

    def test_missing_door_node_is_refused(self) -> None:
        dest = ResolvedDestination(
            resolvable=True, target_kind=DOOR, street="ttc",
            street_name="Toontown Central", door_node=None, building="Toon HQ",
        )
        with self.assertRaises(UnsupportedTaskError) as cm:
            build_task_mission(dest, start_on_street=False)
        self.assertIn("door node", str(cm.exception))

    def test_a_cog_task_in_the_playground_is_still_refused(self) -> None:
        """Only DOOR targets get the playground shortcut; cogs still need a street."""
        dest = ResolvedDestination(
            resolvable=True, target_kind=COG, street="ttc",
            street_name="Toontown Central", cog_spec=CogSpec(name="Cog"),
        )
        with self.assertRaises(UnsupportedTaskError):
            build_task_mission(dest, start_on_street=False)


class CurrentGraphApproachTests(unittest.TestCase):
    """``current_graph`` decides the approach legs (the wrong-street bug).

    A toon standing on Silly Street with a Loopy Lane task used to get the bare
    ttc->loopylane playground leg, which planned ttc-graph routes against Silly
    Street coordinates and drove off the graph.
    """

    def test_on_a_sibling_street_walks_back_out_first(self) -> None:
        plan = build_task_mission(_cog_dest(count=8), current_graph="sillystreet")
        legs = plan.mission.legs
        self.assertEqual(len(legs), 4)
        self.assertEqual(legs[0].graph_name, "sillystreet")
        self.assertTrue(legs[0].drive_through)
        self.assertEqual(legs[1].graph_name, "ttc")
        self.assertEqual(legs[1].target.label, "loopylane")
        # The cycle must still start at the first shuttle leg, not the prefix.
        self.assertEqual(plan.mission.cycle_from, 2)

    def test_the_return_leg_resolves_on_both_label_conventions(self) -> None:
        """Silly Street labels the tunnel 'ttc', Loopy Lane 'ttc-tunnel'."""
        for street, expected in (("sillystreet", 34), ("loopylane", 0)):
            graph = load_graph(Path("graphs.json"), street)
            leg = _return_leg(street, "ttc")
            self.assertEqual(leg.target.resolve(graph), expected, street)

    def test_in_the_playground_keeps_the_single_tunnel_leg(self) -> None:
        plan = build_task_mission(_cog_dest(), current_graph="ttc")
        self.assertEqual(plan.mission.legs[0].graph_name, "ttc")
        self.assertEqual(plan.mission.cycle_from, 1)

    def test_already_on_the_target_street_needs_no_approach(self) -> None:
        plan = build_task_mission(_cog_dest(), current_graph="loopylane")
        self.assertEqual(plan.mission.legs[0].graph_name, "loopylane")
        self.assertEqual(plan.mission.cycle_from, 0)

    def test_an_unknown_area_falls_back_to_the_playground_assumption(self) -> None:
        plan = build_task_mission(_cog_dest(), current_graph="somewhere-new")
        self.assertEqual(plan.mission.legs[0].graph_name, "ttc")

    def test_a_playground_door_from_a_street_walks_back_first(self) -> None:
        dest = ResolvedDestination(
            resolvable=True, target_kind=DOOR, street="ttc",
            street_name="Toontown Central", door_node=11, building="Toon HQ",
        )
        plan = build_task_mission(dest, current_graph="loopylane")
        legs = plan.mission.legs
        self.assertEqual(len(legs), 2)
        self.assertEqual(legs[0].graph_name, "loopylane")
        self.assertEqual(legs[1].graph_name, "ttc")
        self.assertEqual(legs[1].target.node, 11)


if __name__ == "__main__":
    unittest.main()
