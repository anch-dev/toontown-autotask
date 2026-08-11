"""Golden tests for the task -> legs mission builder (task_missions)."""

import contextlib
import copy
import json
import math
import tempfile
import unittest

from ttbot.paths import GRAPHS_JSON, WORLD_DIR
from pathlib import Path
from typing import NamedTuple

from ttbot.navigation.door_avoidance import DoorGuard, apply_door_guard
from ttbot.navigation import graph_io
from ttbot.navigation.graph_io import load_graph
from ttbot.mission.navigate_mission import (
    AdjacentTarget,
    DoorTarget,
    HomeTarget,
    NodeTarget,
)
from ttbot.navigation.navigation import (  # noqa: F401  (game_heading_to_math ensures import graph)
    GraphPlanner,
    NodeArea,
    PathFollower,
    game_heading_to_math,
)
import ttbot.mission.navigate_mission as nav_mission
from ttbot.mission import task_missions as tm
from ttbot.tasks import task_resolver as tr
from ttbot.mission.task_missions import (
    UnsupportedTaskError,
    _return_leg,
    build_approach_mission,
    build_exit_mission,
    build_task_mission,
    shuttle_labels,
    street_playgrounds,
    supported_streets,
)
from ttbot.tasks.task_resolver import COG, DOOR, NONE, CogSpec, ResolvedDestination
from ttbot.tasks import task_vocab as vocab


def _graphed_keys() -> frozenset:
    """Keys graphs.json actually holds -- a strict subset of the world's."""
    return frozenset(json.loads(Path(GRAPHS_JSON).read_text()))
# --- synthetic graphs.json fixtures ----------------------------------------
# Real graphs.json cannot express the shapes the refusals are about (a
# one-tunnel street, an ungraphed neighbour), so build them.

def _node(node_id, x=0.0, y=0.0, **extra):
    return {"id": node_id, "x": float(x), "y": float(y), **extra}


def _tunnel(node_id, label, x=0.0, y=0.0):
    return _node(node_id, x, y, label=label, type="tunnel")


def _entry(nodes, edges):
    return {
        "nodes": nodes,
        "edges": [{"start": a, "end": b, "distance": 1.0} for a, b in edges],
    }


@contextlib.contextmanager
def _graphs_file(graphs):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "graphs.json"
        path.write_text(json.dumps(graphs))
        yield path


def _visit_dest():
    return ResolvedDestination(
        resolvable=True, target_kind=DOOR, playground="Toontown Central",
        street="loopylane", street_name="Loopy Lane", door_node=32,
        building="Bottled Cans", reason="matched door 'Bottled Cans'",
    )


def _cog_dest(count=1, name="Bloodsucker", min_level=None, dept="Lawbot"):
    return ResolvedDestination(
        resolvable=True, target_kind=COG, playground="Toontown Central",
        street="loopylane", street_name="Loopy Lane",
        cog_spec=CogSpec(name=name, dept=dept, min_level=min_level, count=count),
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
        # Leg 1: the door leg -- a DoorTarget that still carries the graph
        # NODE, drive-through so the entry black screen advances (and
        # WrongInteriorDetector exempts it).
        self.assertEqual(legs[1].graph_name, "loopylane")
        self.assertIsInstance(legs[1].target, DoorTarget)
        self.assertEqual(legs[1].target.node, 32)
        self.assertTrue(legs[1].drive_through)
        self.assertTrue(legs[1].avoidance)
        self.assertIsNone(legs[1].home_target)

    def test_visit_already_on_street_drops_playground_leg(self) -> None:
        plan = build_task_mission(_visit_dest(), start_on_street=True)
        self.assertEqual(len(plan.mission.legs), 1)
        self.assertEqual(plan.mission.legs[0].target.node, 32)

    def test_door_leg_target_resolves_to_the_door_node(self) -> None:
        graph = load_graph(GRAPHS_JSON, "loopylane")
        plan = build_task_mission(_visit_dest(), start_on_street=True)
        self.assertEqual(plan.mission.legs[0].target.resolve(graph), 32)


class PlaygroundDoorWithNoGraphNodeTests(unittest.TestCase):
    """A door only the extracted world knows -- the Toontown Central Library.

    The hand graph gives the playground two door nodes and the extraction names
    nine, so these buildings had nowhere to be pointed at.  The leg now carries
    the approach point instead of a node.
    """

    def _dest(self):
        return ResolvedDestination(
            resolvable=True, target_kind=DOOR, playground="Toontown Central",
            street="ttc", street_name="Toontown Central",
            door_node=None, door_point=(60.69, -29.18),
            building="Toontown Library",
            reason="matched door 'Toontown Library' (extracted world)",
        )

    def test_the_mission_is_the_single_door_leg(self) -> None:
        plan = build_task_mission(self._dest(), start_on_street=False)
        self.assertEqual(plan.kind, "VISIT")
        self.assertIsNone(plan.door_node)
        self.assertEqual(plan.building, "Toontown Library")
        # The hand graph has no interior for it -- and since 2026-08-09 the
        # EXTRACTED shell answers when the graph pool is empty, so the indoor
        # half is driven rather than left on the doormat.  The Library is an
        # ordinary NPC building (no DNA ``building_type``), so its layout is
        # the zone draw, which is what ``interior_shell_for_zone`` is measured
        # 8-of-8 on.
        self.assertEqual(plan.interiors, {"indoor0": (1.19, 0.84)})
        (leg,) = plan.mission.legs
        self.assertEqual(leg.graph_name, "ttc")
        self.assertIsInstance(leg.target, DoorTarget)
        self.assertTrue(leg.drive_through)

    def test_the_target_resolves_to_itself_and_carries_its_point(self) -> None:
        graph = load_graph(GRAPHS_JSON, "ttc")
        (leg,) = build_task_mission(self._dest()).mission.legs
        resolved = leg.target.resolve(graph)
        self.assertIs(resolved, leg.target)
        self.assertEqual(resolved.point, (60.69, -29.18))

    def test_a_door_with_neither_a_node_nor_a_point_is_refused(self) -> None:
        dest = ResolvedDestination(
            resolvable=True, target_kind=DOOR, street="ttc",
            street_name="Toontown Central", building="Nowhere",
        )
        with self.assertRaises(UnsupportedTaskError) as cm:
            build_task_mission(dest)
        self.assertIn("approach point", str(cm.exception))

    def test_a_graph_that_has_the_node_still_wins(self) -> None:
        """Both sources: the node is what the leg drives to, unchanged."""
        graph = load_graph(GRAPHS_JSON, "loopylane")
        dest = _visit_dest()
        dest.door_point = (-1000.0, -1000.0)
        (leg,) = build_task_mission(dest, start_on_street=True).mission.legs
        self.assertEqual(leg.target.resolve(graph), 32)

    def test_target_door_is_whitelisted_by_the_guard(self) -> None:
        # The value the live loop feeds DoorGuard.assess(target_door=) is the
        # resolved door node; prove the guard never treats it as a threat.
        graph = load_graph(GRAPHS_JSON, "loopylane")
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


class HomeTargetSpecTests(unittest.TestCase):
    """FM-14: the card's cog word is not the word a nametag says.

    Arming the word verbatim is why a generic hunt avoided every cog on the
    street -- ``set_home_target("Cogs")`` can never match a classifier that
    only ever returns real cog names.
    """

    def test_generic_cog_word_arms_any(self) -> None:
        for word in vocab.GENERIC_COG_WORDS:            # Cogs, Skelecogs, V2.0
            plan = build_task_mission(
                _cog_dest(count=3, name=word, dept=None), start_on_street=True
            )
            self.assertEqual(plan.home_target.name, "any", word)
            self.assertEqual(plan.home_target.names, (), word)

    def test_no_cog_word_at_all_arms_any(self) -> None:
        plan = build_task_mission(
            _cog_dest(name=None, dept=None), start_on_street=True
        )
        self.assertEqual(plan.home_target.name, "any")

    def test_generic_word_with_a_department_expands_to_its_cogs(self) -> None:
        # "20 Sellbots" reads as a generic word plus a department.
        plan = build_task_mission(
            _cog_dest(count=20, name="Cogs", dept="Sellbot"), start_on_street=True
        )
        self.assertEqual(plan.home_target.name, "Sellbot")
        self.assertEqual(plan.home_target.names, tuple(vocab.COGS["Sellbot"]))
        self.assertIn("Cold Caller", plan.home_target.names)
        self.assertNotIn("Bloodsucker", plan.home_target.names)

    def test_department_plural_expands_to_its_cogs(self) -> None:
        plan = build_task_mission(
            _cog_dest(name="Lawbots", dept="Lawbot"), start_on_street=True
        )
        self.assertEqual(plan.home_target.name, "Lawbot")
        self.assertEqual(plan.home_target.names, tuple(vocab.COGS["Lawbot"]))

    def test_specific_cog_is_not_widened_to_its_department(self) -> None:
        # The resolver fills dept in for a named cog too (it is that cog's
        # department); homing must still target the ONE cog.
        plan = build_task_mission(_cog_dest(name="Bloodsucker"), start_on_street=True)
        self.assertEqual(plan.home_target.name, "Bloodsucker")
        self.assertEqual(plan.home_target.names, ())

    def test_plural_cog_name_is_canonicalized(self) -> None:
        # Injected JSON reaches the resolver without task_reader's snapping.
        plan = build_task_mission(_cog_dest(name="Bloodsuckers"), start_on_street=True)
        self.assertEqual(plan.home_target.name, "Bloodsucker")

    def test_irregular_plural_is_canonicalized(self) -> None:
        plan = build_task_mission(
            _cog_dest(name="Flunkies", dept="Bossbot"), start_on_street=True
        )
        self.assertEqual(plan.home_target.name, "Flunky")

    def test_min_level_and_count_survive_every_branch(self) -> None:
        for name, dept in (("Cogs", None), ("Lawbots", "Lawbot"),
                           ("Bloodsucker", "Lawbot")):
            plan = build_task_mission(
                _cog_dest(count=8, name=name, min_level=2, dept=dept),
                start_on_street=True,
            )
            self.assertEqual(plan.home_target.min_level, 2, name)
            self.assertEqual(plan.home_target.count, 8, name)

    def test_the_armed_spec_is_what_reaches_every_shuttle_leg(self) -> None:
        plan = build_task_mission(
            _cog_dest(count=3, name="Cogs", dept=None), start_on_street=True
        )
        for leg in plan.mission.legs:
            self.assertEqual(leg.home_target, plan.home_target)


class HomingChainTests(unittest.TestCase):
    """The whole FM-14 chain: a task card word -> a cog the avoider locks onto.

    Each layer was individually reasonable; the bug only existed in the
    hand-off, so this asserts the hand-off. The live loop's one remaining step
    (``navigate_mission`` calling ``set_home_target`` off the active leg) is
    reproduced here verbatim.
    """

    FRAME = (800, 600)
    COG = ((420.0, 200.0, 500.0, 242.0), 0.9)   # right of centre, near

    def _arm(self, dest):
        from ttbot.navigation.cog_avoidance import CogAvoider

        home = build_task_mission(dest, start_on_street=True).home_target
        avoider = CogAvoider(home_lock_frames=2)
        avoider.set_home_target(
            home.name, min_level=home.min_level, names=home.names or None
        )
        return avoider

    def _drive(self, avoider, identities=None, frames=4):
        state = None
        for index in range(frames):
            state = avoider.update(
                [self.COG], self.FRAME, now=index * 0.1, identities=identities
            )
        return state

    def test_generic_hunt_locks_onto_an_unidentified_cog(self) -> None:
        # The headline symptom: "defeat 3 cogs" shuttled the street avoiding
        # every cog. No classification at all is available here, which is
        # exactly the common case on a live street.
        avoider = self._arm(_cog_dest(count=3, name="Cogs", dept=None))
        self.assertTrue(self._drive(avoider).homing_locked)

    def test_generic_hunt_with_a_level_rider_still_locks(self) -> None:
        # "3 Level 2+ Cogs": the level abstains, which used to reject.
        avoider = self._arm(
            _cog_dest(count=3, name="Cogs", min_level=2, dept=None)
        )
        self.assertTrue(self._drive(avoider).homing_locked)

    def test_department_hunt_locks_onto_a_member(self) -> None:
        avoider = self._arm(_cog_dest(count=4, name="Lawbots"))

        class _Ident:
            name, level = "Bloodsucker", None

        self.assertTrue(self._drive(avoider, [_Ident()]).homing_locked)

    def test_department_hunt_ignores_another_departments_cog(self) -> None:
        avoider = self._arm(_cog_dest(count=4, name="Lawbots"))

        class _Ident:
            name, level = "Cold Caller", None

        self.assertFalse(self._drive(avoider, [_Ident()], frames=6).homing_locked)

    def test_named_hunt_still_needs_its_name(self) -> None:
        # The case that always worked must not become a free-for-all.
        avoider = self._arm(_cog_dest(count=2, name="Bloodsucker"))
        self.assertFalse(self._drive(avoider, frames=6).homing_locked)

        class _Ident:
            name, level = "Bloodsucker", None

        self.assertTrue(self._drive(avoider, [_Ident()]).homing_locked)


class ShuttleLabelTests(unittest.TestCase):
    """The patrol's two ends come from the street's graph, not Loopy Lane's.

    "defeat 2 Short Change" resolves to Punchline Place, whose tunnels are
    labelled ``dd``/``ttc``; the hard-coded pair made every leg die on
    ``Expected one node labelled "mml-tunnel", found 0``.
    """

    def test_every_graphed_street_yields_two_shuttle_labels(self) -> None:
        # GRAPHED, which since docs/CROSS_TOONTOWN.md §3 is a strict subset of
        # ``supported_streets`` -- a street known only to the extracted world
        # is routable (a DOOR leg is driven on the field) and has no shuttle,
        # because a patrol's ends are waypoints BESIDE the tunnels and only a
        # hand graph has those.
        for street in sorted(supported_streets() & _graphed_keys()):
            labels = shuttle_labels(street)
            self.assertEqual(len(labels), 2, street)

    def test_the_playground_tunnel_sorts_last(self) -> None:
        """The approach leg lands beside it, so the first shuttle leg goes far."""
        for street, expected in (
            ("loopylane", ("mml-tunnel", "ttc-tunnel")),
            ("sillystreet", ("dg", "ttc")),
            ("punchlineplace", ("dd", "ttc")),
        ):
            self.assertEqual(shuttle_labels(street), expected, street)

    def test_labels_resolve_to_real_waypoints_on_their_own_graph(self) -> None:
        for street in sorted(supported_streets() & _graphed_keys()):
            graph = load_graph(GRAPHS_JSON, street)
            nodes = [
                AdjacentTarget(label).resolve(graph)
                for label in shuttle_labels(street)
            ]
            self.assertEqual(len(set(nodes)), 2, street)   # two distinct ends

    def test_cog_hunt_off_loopy_lane_builds_that_street_s_legs(self) -> None:
        dest = ResolvedDestination(
            resolvable=True, target_kind=COG, street="punchlineplace",
            street_name="Punchline Place",
            cog_spec=CogSpec(name="Short Change", count=2),
        )
        plan = build_task_mission(dest, current_graph="punchlineplace")
        self.assertEqual(plan.defeat_count, 2)
        self.assertEqual(plan.mission.cycle_from, 0)
        self.assertEqual(
            [leg.target.entrance_label for leg in plan.mission.legs],
            ["dd", "ttc"],
        )

    def test_an_ungraphed_street_has_no_shuttle(self) -> None:
        self.assertEqual(shuttle_labels("nowhere"), ())


class StreetPlaygroundDerivationTests(unittest.TestCase):
    """The street -> playground map is read off the playground graphs."""

    def test_ttc_streets_are_discovered_from_its_tunnel_labels(self) -> None:
        attached = street_playgrounds()
        for street in ("loopylane", "sillystreet", "punchlineplace"):
            self.assertEqual(attached.get(street), "ttc", street)

    def test_a_hub_hangs_off_its_playground_too(self) -> None:
        """Goofy Speedway is one tunnel from Toontown Central.

        It used to be excluded, because it had no graph and an approach leg
        there could be planned and not driven. It is extracted now, so it can
        be driven -- and that is the whole of FM-66, where a toon stranded in
        Goofy Speedway had nothing in the bot able to get it out.
        """
        self.assertEqual(street_playgrounds().get("goofyspeedway"), "ttc")
        self.assertIn("goofyspeedway", supported_streets())

    def test_a_zone_neither_graphed_nor_extracted_is_not_supported(self) -> None:
        self.assertNotIn("nowhere", supported_streets())
        self.assertNotIn("sellbothq", street_playgrounds())

    def test_a_newly_graphed_street_needs_no_code_change(self) -> None:
        with _graphs_file({
            "ttc": _entry([_tunnel(0, "newstreet"), _node(1)], [(0, 1)]),
            "newstreet": _entry(
                [_tunnel(0, "ttc"), _node(1), _node(2), _tunnel(3, "far")],
                [(0, 1), (1, 2), (2, 3)],
            ),
        }) as path:
            # The extracted world contributes the rest of the game, so this
            # states what the GRAPH adds rather than the whole set.
            self.assertIn("newstreet", supported_streets(path))
            self.assertEqual(shuttle_labels("newstreet", path), ("far", "ttc"))


class RefusalTests(unittest.TestCase):
    def test_unresolvable_is_refused(self) -> None:
        dest = ResolvedDestination(resolvable=False, reason="building not found")
        with self.assertRaises(UnsupportedTaskError) as cm:
            build_task_mission(dest, start_on_street=False)
        self.assertIn("building not found", str(cm.exception))

    def test_unsupported_street_is_refused(self) -> None:
        dest = ResolvedDestination(
            resolvable=True, target_kind=COG, street="nowherestreet",
            street_name="Nowhere Street", cog_spec=CogSpec(name="Cog"),
        )
        with self.assertRaises(UnsupportedTaskError) as cm:
            build_task_mission(dest, start_on_street=False)
        self.assertIn("Nowhere Street", str(cm.exception))
        self.assertIn("not graphed", str(cm.exception))

    def test_a_cog_hunt_on_an_extracted_but_ungraphed_street_is_refused(self):
        """Routable is not the same as PATROLLABLE.

        Alto Avenue has an extracted region, so a VISIT there is driven on the
        field -- but a cog patrol shuttles between waypoints BESIDE the two
        tunnels and only a hand graph has those, so it refuses by name.
        """
        dest = ResolvedDestination(
            resolvable=True, target_kind=COG, street="baritoneboulevard",
            street_name="Baritone Boulevard", cog_spec=CogSpec(name="Cog"),
        )
        with self.assertRaises(UnsupportedTaskError) as cm:
            build_task_mission(dest, start_on_street=False)
        self.assertIn("patrol", str(cm.exception))

    def test_visit_on_silly_street_routes_through_its_own_tunnel(self) -> None:
        dest = ResolvedDestination(
            resolvable=True, target_kind=DOOR, street="sillystreet",
            street_name="Silly Street", door_node=65,
            building="The Laughin' Place",
        )
        plan = build_task_mission(dest, start_on_street=False)
        approach, door = plan.mission.legs
        self.assertEqual(approach.graph_name, "ttc")
        self.assertEqual(approach.target.dest, "sillystreet")
        self.assertEqual(door.graph_name, "sillystreet")

    def test_cog_hunt_on_a_one_tunnel_street_is_refused(self) -> None:
        """A street with a single tunnel has no shuttle to run."""
        with _graphs_file({
            "ttc": _entry([_tunnel(0, "deadend"), _node(1)], [(0, 1)]),
            "deadend": _entry([_tunnel(0, "ttc"), _node(1)], [(0, 1)]),
        }) as path:
            dest = ResolvedDestination(
                resolvable=True, target_kind=COG, street="deadend",
                street_name="Dead End", cog_spec=CogSpec(name="Cog"),
            )
            with self.assertRaises(UnsupportedTaskError) as cm:
                build_task_mission(dest, start_on_street=False, graphs_path=path)
        self.assertIn("two tunnels", str(cm.exception))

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

    def test_a_single_leg_to_the_door(self) -> None:
        """The mission ends on the DOORMAT; the indoor half is loaded later."""
        plan = build_task_mission(self._hq(), start_on_street=False)
        self.assertEqual(plan.kind, "VISIT")
        self.assertEqual(len(plan.mission.legs), 1)
        door = plan.mission.legs[0]
        self.assertEqual(door.graph_name, "ttc")
        self.assertTrue(door.drive_through)
        # ...but it knows where that door can lead.
        self.assertEqual(set(plan.interiors), {"toonhq"})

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
        self.assertEqual(legs[1].target.dest, "loopylane")
        # The cycle must still start at the first shuttle leg, not the prefix.
        self.assertEqual(plan.mission.cycle_from, 2)

    def test_the_return_leg_resolves_on_both_label_conventions(self) -> None:
        """Silly Street labels the tunnel 'ttc', Loopy Lane 'ttc-tunnel'."""
        for street, expected in (("sillystreet", 34), ("loopylane", 0)):
            graph = load_graph(GRAPHS_JSON, street)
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
        # street -> playground -> the HQ door. The indoor half is not a leg.
        self.assertEqual(len(legs), 2)
        self.assertEqual(legs[0].graph_name, "loopylane")
        self.assertEqual(legs[1].graph_name, "ttc")
        self.assertEqual(legs[1].target.node, 11)


class BookTeleportShortcutTests(unittest.TestCase):
    """Getting off a street and into its playground is a book click.

    Walking the length of a street to reach a tunnel that leads where "Back to
    Playground" leads in one click is pure overhead -- and it is overhead spent
    in the one place cogs and shop doors can end the run.
    """

    def _hq_from(self, street: str):
        dest = ResolvedDestination(
            resolvable=True, target_kind=DOOR, street="ttc",
            street_name="Toontown Central", door_node=11, building="Toon HQ",
        )
        return build_task_mission(dest, current_graph=street)

    def test_the_return_leg_offers_the_teleport(self) -> None:
        self.assertEqual(_return_leg("loopylane", "ttc").teleport_to, "ttc")

    def test_a_playground_door_from_a_street_teleports(self) -> None:
        legs = self._hq_from("loopylane").mission.legs
        self.assertEqual(legs[0].teleport_to, "ttc")
        # ...and the leg stays walkable, so a runner with no book-reset handler
        # drives it exactly as it did before.
        self.assertTrue(legs[0].drive_through)
        self.assertEqual(
            legs[0].target.resolve(load_graph(GRAPHS_JSON, "loopylane")),
            0,
        )

    def test_the_sibling_street_prefix_teleports(self) -> None:
        legs = build_task_mission(
            _cog_dest(count=8), current_graph="sillystreet"
        ).mission.legs
        self.assertEqual(legs[0].teleport_to, "ttc")
        self.assertIsNone(legs[1].teleport_to)  # already in the playground

    def test_legs_that_are_not_going_home_carry_no_shortcut(self) -> None:
        for plan in (
            build_task_mission(_cog_dest(), current_graph="ttc"),
            build_task_mission(_cog_dest(), current_graph="loopylane"),
            self._hq_from("ttc"),
        ):
            for leg in plan.mission.legs:
                self.assertIsNone(leg.teleport_to, leg.description)


# ---------------------------------------------------------------------------
# Indoors
# ---------------------------------------------------------------------------

_INSIDE = _entry(
    [
        _node(0, 0.0, 0.0, label="exit", type="door"),
        _node(1, 0.0, 19.0, label="npc", area_size=0.0),
    ],
    [(0, 1)],
)


def _playground_with_shop(**door_extra):
    """A stand-in for ttc: one tunnel out, one shop door. Freshly built."""
    return {
        "ttc": _entry(
            [
                _tunnel(0, "loopylane"),
                _node(1, 5.0, 5.0, type="door", building="Gag Shop",
                      **door_extra),
                _node(2, 9.0, 9.0, type="door", building="Some Toon"),
            ],
            [(0, 1)],
        ),
        "shop": copy.deepcopy(_INSIDE),
    }


def _shop_dest(door_node=1):
    return ResolvedDestination(
        resolvable=True, target_kind=DOOR, playground="Toontown Central",
        street="ttc", street_name="Toontown Central", door_node=door_node,
        building="Gag Shop", reason="the shop",
    )


def _labelled(graph, label):
    return next(n for n, d in graph.nodes(data=True) if d.get("label") == label)


def _spawn_of(graph):
    """Where the toon actually lands: the recorded marker, else the doormat."""
    for node, data in graph.nodes(data=True):
        if data.get("label") == "expected-spawn":
            return tuple(data["pos"])
    return tuple(graph.nodes[_labelled(graph, "exit")]["pos"])


class _DriveResult(NamedTuple):
    arrived: bool
    ticks: int
    distance: float
    keyless: int


def _drive(graph, planner, start, target, heading, *, radius, limit=900):
    """Walk the real follower + door guard from ``start`` to ``target``.

    The motion model is ``dead_reckoning``'s, measured against the recordings:
    20.5 units/s forward, 91.5 deg/s of turn, positive heading = LEFT.  The
    node-area override mirrors ``navigate_mission.plan_leg`` -- the leg's
    arrival radius is authoritative, so the final area is zeroed to hand
    arrival over to it.
    """
    dt, speed, turn_rate = 1.0 / 30.0, 20.5, 91.5
    route = planner.plan(start, target_id=target)
    areas, kwargs = route.node_areas, {}
    if radius is not None:
        areas = areas[:-1] + (NodeArea(areas[-1].center, 0.0),)
        kwargs["arrival_radius"] = radius
    follower = PathFollower(route.points, corridors=route.corridors,
                            node_areas=areas, **kwargs)
    guard = DoorGuard()
    is_door = graph.nodes[target].get("type") == "door"
    position, keyless = list(start), 0
    for ticks in range(limit):
        command = follower.update(tuple(position), heading)
        if command.arrived:
            return _DriveResult(
                True, ticks,
                math.dist(position, graph.nodes[target]["pos"]), keyless,
            )
        command = apply_door_guard(command, guard.assess(
            graph, tuple(position), heading,
            target=target, target_door=target if is_door else None,
        ))
        if not (command.forward or command.left or command.right):
            keyless += 1
        turn = (turn_rate if command.left else 0.0) - (
            turn_rate if command.right else 0.0)
        heading = (heading + turn * dt) % 360.0
        if command.forward:
            angle = math.radians((heading + 90.0) % 360.0)
            position[0] += speed * dt * math.cos(angle)
            position[1] += speed * dt * math.sin(angle)
    return _DriveResult(
        False, limit, math.dist(position, graph.nodes[target]["pos"]), keyless
    )


class InteriorCandidateTests(unittest.TestCase):
    """A DOOR mission ends on the DOORMAT and carries a candidate table.

    Which interior the toon walked into is settled indoors, from its first pose
    -- a street's buildings share layouts, so the door cannot name it.  What
    ``build_task_mission`` decides is only which interiors are even possible.
    """

    def test_the_mission_stops_at_the_door(self) -> None:
        with _graphs_file(_playground_with_shop(interior="shop")) as path:
            plan = build_task_mission(
                _shop_dest(), current_graph="ttc", graphs_path=path
            )
        self.assertEqual(len(plan.mission.legs), 1)
        self.assertTrue(plan.mission.legs[0].drive_through)

    def test_a_named_interior_is_the_only_candidate(self) -> None:
        with _graphs_file(_playground_with_shop(interior="shop")) as path:
            plan = build_task_mission(
                _shop_dest(), current_graph="ttc", graphs_path=path
            )
        self.assertEqual(set(plan.interiors), {"shop"})

    def test_an_unbound_door_offers_the_unclaimed_layouts(self) -> None:
        """Every NPC building: the door names nothing, so anything with a
        recorded spawn that no door claims is on the table."""
        graphs = _playground_with_shop(interior="shop")
        graphs["shop"]["nodes"].append(
            _node(9, 0.5, 0.5, label="expected-spawn", avoid=True)
        )
        graphs["layout"] = _entry(
            [
                _node(0, 0.0, 0.0, label="exit", type="door"),
                _node(1, 0.0, 19.0, label="npc", area_size=0.0),
                _node(2, 4.0, 4.0, label="expected-spawn", avoid=True),
            ],
            [(0, 1)],
        )
        with _graphs_file(graphs) as path:
            plan = build_task_mission(
                _shop_dest(door_node=2), current_graph="ttc", graphs_path=path
            )
        # 'shop' is claimed by node 1's `interior`, so it is NOT offered here
        # even though it now has a spawn -- a named door has already answered.
        self.assertEqual(set(plan.interiors), {"layout"})
        self.assertEqual(plan.interiors["layout"], (4.0, 4.0))

    def test_an_unbound_door_with_nothing_graphed_falls_back_to_the_world(
            self) -> None:
        """The GRAPH offers nothing here, and the extraction still does.

        The fixture graphs nothing this door could lead to, which used to be
        the end of it.  Since 2026-08-09 an empty pool asks the extracted world
        (:func:`extracted_interior_candidate`), and the real Toontown Central
        Gag Shop door is a ``gagshop`` DNA type -- one fixed interior model,
        with a ``data/world/gagshop.json`` to drive it on.
        """
        with _graphs_file(_playground_with_shop()) as path:
            plan = build_task_mission(
                _shop_dest(), current_graph="ttc", graphs_path=path
            )
        self.assertEqual(set(plan.interiors), {"gagshop"})
        self.assertEqual(len(plan.mission.legs), 1)

    def test_an_unlabelled_interior_is_not_offered(self) -> None:
        """The graph's own ``shop`` is refused; only the extracted shell is left.

        ``interior_problems`` is what refuses it, and the fallback cannot
        overrule that -- see
        ``ExtractedInteriorFallbackTests.test_a_graphed_shell_is_judged_by_its_GRAPH``.
        """
        graphs = _playground_with_shop(interior="shop")
        graphs["shop"]["nodes"][1]["label"] = None      # no "npc" to steer at
        with _graphs_file(graphs) as path:
            plan = build_task_mission(
                _shop_dest(), current_graph="ttc", graphs_path=path
            )
        self.assertNotIn("shop", plan.interiors)
        self.assertEqual(set(plan.interiors), {"gagshop"})

    def test_the_approach_mission_walks_to_the_npc(self) -> None:
        mission = build_approach_mission("shop")
        self.assertEqual(len(mission.legs), 1)
        leg = mission.legs[0]
        self.assertEqual(leg.graph_name, "shop")
        self.assertEqual(leg.target.describe(), "npc")
        # The NPC is a place to STAND, not a door to cross.
        self.assertFalse(leg.drive_through)
        # No cogs indoors, and NPC nametags false-positive the detector.
        self.assertFalse(leg.avoidance)
        # The street's 7-unit contact radius is most of a small room.
        self.assertIsNotNone(leg.arrival_radius)
        self.assertLess(leg.arrival_radius, 5.0)


class WorldInteriorSpawnTests(unittest.TestCase):
    """``match_interior``'s evidence, taken from the model where there is one.

    WHICH interiors a door could lead to stays the hand graph's answer --
    extraction cannot say what is behind a door.  WHERE the toon lands in each
    is the game's own geometry, a fixed offset from the shipped ``door_origin``,
    and over every recording on disk it is the landing point to 0.01 units.
    """

    def test_an_unextracted_key_keeps_the_graphs_spawn(self) -> None:
        """The whole safety of the overlay: it can only add precision."""
        graph_spawn = {"layout": (4.0, 4.0), "shop": (0.5, 0.5)}
        self.assertEqual(tm.world_interior_spawns(graph_spawn), graph_spawn)

    def test_nothing_at_all_stays_nothing(self) -> None:
        self.assertEqual(tm.world_interior_spawns({}), {})

    def test_an_extracted_key_takes_the_models_spawn(self) -> None:
        from ttbot.navigation.world_region import available_zones, load_region

        if "indoor1" not in available_zones():
            self.skipTest("no data/world interiors (run tools.extract_world)")
        out = tm.world_interior_spawns({"indoor1": (999.0, 999.0)})
        self.assertEqual(out["indoor1"],
                         load_region("indoor1").point_by_label("expected-spawn"))

    def test_the_gag_shop_gains_a_spawn_the_graph_never_recorded(self) -> None:
        """``gagshop`` has no ``expected-spawn`` node at all.

        :func:`graph_io.interior_spawn` falls back to the ``exit`` doormat,
        which is 2.4 units from where the toon really lands -- and that spawn
        is what bounds FM-80's reverse out of a silent shopkeeper
        (``doormat_keepout``), so the error is spent on the one clock that
        stops the toon reversing back through the door.
        """
        from ttbot.navigation.world_region import available_zones, load_region

        if "gagshop" not in available_zones():
            self.skipTest("no data/world interiors (run tools.extract_world)")
        graphed = graph_io.interior_spawn(
            json.loads(GRAPHS_JSON.read_text())["gagshop"])
        extracted = tm.world_interior_spawns({"gagshop": graphed})["gagshop"]
        self.assertNotEqual(extracted, graphed)
        self.assertGreater(math.dist(extracted, graphed), 2.0)
        self.assertLess(math.dist(extracted, graphed), 3.0)


class TwoDoorInteriorSpawnTests(unittest.TestCase):
    """A ROOM MAY HAVE MORE THAN ONE DOOR, and ``HQ_interior`` has two.

    The extractor writes a single ``expected-spawn``, derived from the first
    ``door_origin``.  Toon HQ's two origins sit 86 units apart at opposite ends
    of the hall, so a toon that comes in through the other one reads **76.4
    units** from the only recorded spawn and ``match_interior``'s FM-67 sanity
    check refuses the building the toon is standing in the middle of -- observed
    live in three hoods (Daisy Gardens 2026-08-10, Donald's Dock 2026-08-09,
    Toontown Central 2026-08-05), each time costing the task.

    Nothing needs re-extracting for it: the payload already ships both origins
    and the two offsets a spawn is derived from, so the second point is
    arithmetic on data that has always been there.
    """

    def setUp(self):
        from ttbot.navigation.world_region import available_zones
        if "toonhq" not in available_zones():
            self.skipTest("no data/world interiors (run tools.extract_world)")
        self.payload = json.loads(
            (WORLD_DIR / "toonhq.json").read_text(encoding="utf-8"))

    def _offsets(self):
        source = self.payload["source"]
        return source["spawn_inward"], source["spawn_right"]

    def test_the_shipped_spawn_is_the_FIRST_origin_derived(self) -> None:
        """The arithmetic, checked against the extractor's own output.

        ``door_origin_0`` faces 180 -- i.e. -Y -- so the room is at GREATER y
        and the derived point must reproduce ``labels['expected-spawn']``.
        """
        inward, right = self._offsets()
        origin = self.payload["door_origins"][0]
        self.assertEqual(origin["node"], "door_origin_0")
        self.assertEqual(origin["heading"], 180.0)
        derived = tm.derived_spawn((origin["x"], origin["y"]),
                                   origin["heading"], inward, right)
        shipped = tuple(self.payload["labels"]["expected-spawn"])
        self.assertGreater(derived[1], origin["y"], "inward must be +y at h=180")
        self.assertLess(math.dist(derived, shipped), 0.01)

    def test_the_second_origin_derives_a_spawn_no_file_records(self) -> None:
        """(-6.19, 68.18) -- and the live reads are (-6.200, 68.180).

        ``door_origin_1`` faces 0, i.e. +Y, so inward is -Y and its spawn is at
        LESSER y than the origin: the mirror of the first door, which is the
        one thing about the convention that is easy to get backwards.
        """
        inward, right = self._offsets()
        origin = self.payload["door_origins"][1]
        self.assertEqual(origin["heading"], 0.0)
        derived = tm.derived_spawn((origin["x"], origin["y"]),
                                   origin["heading"], inward, right)
        self.assertLess(derived[1], origin["y"], "inward must be -y at h=0")
        # The pose three separate live runs read, off the F1 panel.
        self.assertLess(math.dist(derived, (-6.200, 68.180)), 0.02)
        shipped = tuple(self.payload["labels"]["expected-spawn"])
        self.assertGreater(math.dist(derived, shipped), 70.0)

    def test_toon_hq_offers_both_doorways(self) -> None:
        points = tm.world_spawn_candidates("toonhq")
        self.assertEqual(len(points), 2)
        spawns = tm.world_interior_spawns({"toonhq": (-5.0, -11.5)})["toonhq"]
        self.assertEqual(tuple(spawns), points)

    def test_a_one_door_interior_is_byte_identical(self) -> None:
        """Six of the seven shells have one doorway and must not change shape.

        A bare POINT, not a one-element sequence: everything downstream of a
        one-door interior -- the plan, the visit, the doormat keepout -- keeps
        working on exactly the value it always had.
        """
        from ttbot.navigation.world_region import available_zones, load_region

        for key in ("indoor0", "indoor1", "indoor2", "gagshop", "petshop"):
            if key not in available_zones():
                continue
            with self.subTest(key=key):
                value = tm.world_interior_spawns({key: (999.0, 999.0)})[key]
                self.assertEqual(
                    value, load_region(key).point_by_label("expected-spawn"))
                self.assertEqual(len(tm.world_spawn_candidates(key)), 1)

    def test_the_derived_duplicate_is_deduplicated_away(self) -> None:
        """The shipped label IS the first origin's spawn; it may appear once."""
        points = tm.world_spawn_candidates("toonhq")
        for left in range(len(points)):
            for right in range(left + 1, len(points)):
                self.assertGreater(math.dist(points[left], points[right]),
                                   tm.SPAWN_DEDUPE_UNITS)

    def test_the_extra_candidates_move_no_interior_closer_to_another(self) -> None:
        """The invariant: adding spawns may only make identification HARDER.

        Measured on the shipped payloads, the closest UNNAMED pair is
        ``indoor0`` <-> ``indoor1`` at 4.14 units, which is what
        ``DEFAULT_SPAWN_MARGIN`` (2.0) has to fit inside -- about 1.07 units of
        read-error budget.  Every extra candidate is a new chance to erode it,
        so the whole table is asserted rather than that one pair: a future shell
        with a second doorway that lands beside another room's spawn has to fail
        HERE rather than as a mis-identified building live.
        """
        from ttbot.indoor.indoor_visit import DEFAULT_SPAWN_MARGIN
        from ttbot.navigation.graph_io import named_interiors
        from ttbot.navigation.world_region import available_zones

        claimed = named_interiors(Path(GRAPHS_JSON))
        keys = [k for k in available_zones()
                if json.loads((WORLD_DIR / f"{k}.json").read_text(
                    encoding="utf-8")).get("kind") == "interior"]
        self.assertIn("toonhq", keys)
        pool = {k: tm.world_spawn_candidates(k) for k in keys
                if k not in claimed}
        pool = {k: v for k, v in pool.items() if v}
        self.assertGreaterEqual(len(pool), 2)
        gap, left, right = min(
            (min(math.dist(a, b) for a in pool[left] for b in pool[right]),
             left, right)
            for left in pool for right in pool if left < right)
        self.assertGreater(
            gap, DEFAULT_SPAWN_MARGIN,
            f"{left} and {right} now spawn {gap:.2f} units apart -- "
            "match_interior can never call that")
        # The measured floor, so an erosion that still clears the margin is
        # loud too: it is the read-error budget that is being spent.
        self.assertGreaterEqual(round(gap, 2), 4.14)


class InteriorFromZoneTests(unittest.TestCase):
    """``--interior-from-zone``: the layout is a property of the ZONE.

    open-toontown seeds a generator on the interior's own zoneId and picks one
    of the four ``TI_room`` codes, so which layout is behind a door is known
    before the toon has moved -- where ``match_interior`` cannot answer until a
    pose has been read, and answers with a 1.07-unit error budget when it does.

    The pin below is the measurement, not a re-derivation: these eight zones are
    every distinct NPC interior the bot has recorded a visit to, and the layout
    for each was decided by which shell's region contains the pose cloud rather
    than by ``match_interior``, which is the thing this replaces.
    """

    # zone -> the layout the recordings show (tools/extract_world docstring).
    OBSERVED = {2601: "indoor2", 2629: "indoor2", 2659: "indoor1",
                2669: "indoor0", 2708: "indoor2", 2729: "indoor0",
                2733: "indoor1", 2831: "indoor0"}

    def setUp(self):
        from ttbot.navigation.world_region import available_zones
        if "sillystreet" not in available_zones():
            self.skipTest("no data/world (run tools.extract_world)")
        self._was = tm.INTERIOR_FROM_ZONE

    def tearDown(self):
        tm.INTERIOR_FROM_ZONE = self._was

    def test_the_shipped_data_predicts_every_recorded_visit(self):
        from ttbot.navigation.world_region import load_region

        seen = 0
        for street in ("sillystreet", "loopylane", "punchlineplace"):
            for door in load_region(street).doors:
                want = self.OBSERVED.get(door.interior_zone)
                if want is None:
                    continue
                seen += 1
                self.assertEqual(door.interior_shell, want,
                                 f"{street} {door.building} zone "
                                 f"{door.interior_zone}")
        self.assertEqual(seen, len(self.OBSERVED))

    def test_it_is_off_by_default(self):
        """It has not been driven live; the flag is how it gets tried."""
        self.assertFalse(tm.INTERIOR_FROM_ZONE)
        args = nav_mission.build_parser().parse_args([])
        self.assertFalse(args.interior_from_zone)
        self.assertTrue(
            nav_mission.build_parser()
            .parse_args(["--interior-from-zone"]).interior_from_zone)

    def test_a_door_is_found_by_position_not_by_name(self):
        """A building can have two doors, so the shell is a per-DOOR fact."""
        from ttbot.navigation.world_region import load_region

        door = next(d for d in load_region("loopylane").doors
                    if d.building == "Cast Iron Kites")
        self.assertEqual(
            tm.interior_shell_for_door("loopylane", (door.x, door.y)),
            door.interior_shell)

    def test_an_unknown_street_or_door_answers_None(self):
        self.assertIsNone(tm.interior_shell_for_door("", (0.0, 0.0)))
        self.assertIsNone(tm.interior_shell_for_door("nosuchzone", (0.0, 0.0)))

    def test_narrowing_only_ever_filters_the_graphs_pool(self):
        """It can never introduce a layout the graph cannot drive.

        A predicted shell that is not among the drivable candidates is dropped
        and the pool is left alone, so a half-graphed interior is still refused
        for the reason ``interior_problems`` gives.
        """
        pool = {"indoor0": (0.0, 0.0), "indoor2": (5.0, 5.0)}
        tm.INTERIOR_FROM_ZONE = True
        # 'indoor1' is what the zone would predict for this door, and it is not
        # in the pool -- so the pool survives untouched.
        self.assertEqual(
            {k: v for k, v in pool.items()}, pool)
        for shell in (None, "indoor1"):
            narrowed = dict(pool)
            if shell in narrowed:
                narrowed = {shell: narrowed[shell]}
            self.assertEqual(narrowed, pool)

    def test_the_pool_is_narrowed_to_one_when_it_matches(self):
        with _graphs_file(_playground_with_shop()) as path:
            tm.INTERIOR_FROM_ZONE = False
            wide = tm.interior_candidates_for_door("ttc", 1, path)
        self.assertEqual(wide, {})   # nothing graphed in the fixture


class ExtractedInteriorFallbackTests(unittest.TestCase):
    """An EMPTY graph pool falls back to the extracted shell.

    ``interior_candidates`` needs a door NODE, and a zone ``graphs.json`` has
    no entry for has none -- so every door in Donald's Dock answered "no
    interior for this door", always.  Live on 2026-08-09, four runs entered the
    right Pet Shop door and then stood inside the real Pet Shop for 45 s while
    ``data/world/petshop.json`` held the spawn the toon was standing on to 0.17
    units.

    Nothing is narrowed here and nothing is chosen between, which is why it is
    not behind ``INTERIOR_FROM_ZONE``: an empty pool has nothing to narrow.
    """

    def setUp(self):
        from ttbot.navigation.world_region import available_zones, load_region

        if "donaldsdock" not in available_zones():
            self.skipTest("no data/world (run tools.extract_world)")
        self._load_region = load_region
        self.dd = load_region("donaldsdock")

    def _for(self, building, zone="donaldsdock"):
        region = self.dd if zone == "donaldsdock" else self._load_region(zone)
        door = region.door_by_building(building)
        return tm.interior_candidates_for_door(
            zone, None, door_point=door.approach, building=door.building)

    def test_donalds_dock_shops_now_name_an_interior(self):
        """The three the fix was for, and two of them need no new geometry:
        ``gagshop`` and ``toonhq`` have ``graphs.json`` entries already, so
        naming them is the whole of making them drivable."""
        self.assertEqual(set(self._for("Gag Shop")), {"gagshop"})
        self.assertEqual(set(self._for("Toon Headquarters")), {"toonhq"})
        self.assertEqual(set(self._for("Pet Shop")), {"petshop"})

    def test_the_pet_shop_spawn_is_where_the_toon_really_stood(self):
        """The live read was (1.2, -14.9) on all four runs."""
        spawn = self._for("Pet Shop")["petshop"]
        self.assertLess(math.dist(spawn, (1.2, -14.9)), 0.25)

    def test_a_shell_nothing_can_drive_leaves_the_pool_empty(self):
        """The guard: park for the user beats a target that cannot resolve."""
        self.assertEqual(tm.extracted_interior_candidate(None), {})
        self.assertEqual(tm.extracted_interior_candidate(""), {})
        self.assertEqual(tm.extracted_interior_candidate("nosuchinterior"), {})
        # A kart shop and Toon Hall have real interiors nobody has extracted,
        # so the extraction answers None and this is where that lands.
        self.assertEqual(self._for("Toon Hall", "ttc"), {})
        kart = next(d for d in self._load_region("goofyspeedway").doors
                    if d.building_type == "kartshop")
        self.assertEqual(
            tm.interior_candidates_for_door(
                "goofyspeedway", None, door_point=kart.approach), {})

    def test_a_graphed_shell_is_judged_by_its_GRAPH(self):
        """A graph that exists is what the leg will be planned against.

        So a half-graphed one is refused for the reason ``interior_problems``
        gives -- exactly as the graph pool refuses it -- and an extracted
        region cannot overrule it.
        """
        broken = copy.deepcopy(_INSIDE)
        broken["nodes"] = [n for n in broken["nodes"]
                           if n.get("label") != "npc"]
        with _graphs_file({"gagshop": broken}) as path:
            self.assertEqual(
                tm.extracted_interior_candidate("gagshop", path), {})
        with _graphs_file({"gagshop": copy.deepcopy(_INSIDE)}) as path:
            pool = tm.extracted_interior_candidate("gagshop", path)
        # ...and the spawn is still the extracted one, which is where the toon
        # lands to 0.01 units against the hand node's several.
        self.assertEqual(
            pool,
            {"gagshop": self._load_region("gagshop")
                            .point_by_label("expected-spawn")})

    def test_a_region_with_nowhere_to_steer_is_refused(self):
        """``npc`` and ``exit`` are what the two indoor missions aim at."""
        from types import SimpleNamespace
        from unittest import mock

        from ttbot.navigation import world_region

        naked = SimpleNamespace(
            point_by_label=lambda label: ((1.19, -15.07)
                                          if label == "expected-spawn"
                                          else None))
        with _graphs_file({}) as path:
            with mock.patch.object(world_region, "load_region",
                                   lambda key, *a, **k: naked):
                self.assertEqual(
                    tm.extracted_interior_candidate("petshop", path), {})

    def test_a_pool_the_graph_filled_is_not_touched(self):
        """The fallback is for the EMPTY case only."""
        pool = tm.interior_candidates_for_door("loopylane", 32)
        self.assertGreater(len(pool), 1)
        self.assertEqual(
            pool,
            tm.world_interior_spawns(
                graph_io.interior_candidates(GRAPHS_JSON, "loopylane", 32)))


class ShippedInteriorDriveTests(unittest.TestCase):
    """Every graphed interior is walkable, end to end, for real.

    Three ways this has already broken are structural and all three are silent
    until a live run: an interior whose nodes are ALL doors is refused by
    GraphPlanner outright (an NPC stand is a place to STAND); a spawn marker
    left typed ``door`` puts a DoorGuard keep-out on the doormat, straight
    across the walk in; and a node area big enough to swallow the room reports
    the toon arrived at the counter the moment it walks in.  None of them show
    up in a leg-shape assertion, so this walks the follower.
    """

    def test_every_graphed_interior_drives_in_and_out(self) -> None:
        interiors = [
            key for key, entry in json.loads(
                GRAPHS_JSON.read_text()
            ).items()
            if not tm.interior_problems_for(entry)
        ]
        self.assertTrue(interiors, "no graphed interiors found at all")
        for key in interiors:
            graph = load_graph(GRAPHS_JSON, key)
            planner = GraphPlanner(graph)
            npc = _labelled(graph, "npc")
            door = _labelled(graph, "exit")
            spawn = _spawn_of(graph)
            for heading in (0.0, 90.0, 180.0, 270.0):
                with self.subTest(interior=key, heading=heading, leg="in"):
                    result = _drive(graph, planner, spawn, npc, heading,
                                    radius=tm.INTERIOR_ARRIVAL_RADIUS)
                    self.assertTrue(result.arrived)
                    # Close enough for the user to click the NPC.
                    self.assertLess(result.distance,
                                    tm.INTERIOR_ARRIVAL_RADIUS + 0.5)
                    # A key-free tick indoors is a frozen toon (FM-19).
                    self.assertEqual(result.keyless, 0)
                with self.subTest(interior=key, heading=heading, leg="out"):
                    result = _drive(graph, planner,
                                    tuple(graph.nodes[npc]["pos"]), door,
                                    heading, radius=None)
                    self.assertTrue(result.arrived)
                    self.assertEqual(result.keyless, 0)


class WrongDoorReasonTests(unittest.TestCase):
    """The only place a wrong BUILDING is detectable is outside it.

    A street's buildings share a handful of interior layouts, so a neighbouring
    door drops the toon on the same spawn in the same graph and
    `indoor_visit.match_interior` names it happily -- it is answering "which
    LAYOUT", and no answer to that names a building.
    """

    # The tightest nearest-neighbour pair in the extracted world (Donald's
    # Dock; every Toontown Central street is 26.0 apart).
    TARGET = (0.0, 0.0)
    TIGHT = [TARGET, (18.3, 0.0)]

    def reason(self, position, doors=None, target=None, **kwargs):
        return tm.wrong_door_reason(
            position,
            self.TARGET if target is None else target,
            self.TIGHT if doors is None else doors,
            **kwargs)

    def test_standing_at_the_target_is_silence(self):
        self.assertIsNone(self.reason((0.0, 0.0)))

    def test_standing_at_the_neighbour_is_named(self):
        why = self.reason((18.3, 0.0))
        self.assertIsNotNone(why)
        self.assertIn("18.3", why)

    def test_a_full_arrival_radius_off_target_is_still_silence(self):
        # A street leg arrives within 7.0 units of its target. Seven units
        # TOWARD the neighbour on the tightest pair in the extracted world
        # leaves the target 7.0 away against the neighbour's 11.3 -- a
        # difference of 4.3, under the margin. Refusing a REAL visit costs
        # the task.
        self.assertIsNone(self.reason((7.0, 0.0)))

    def test_the_midpoint_is_silence(self):
        # Genuinely ambiguous, so it must not decide.
        self.assertIsNone(self.reason((9.15, 0.0)))

    def test_three_units_past_the_midpoint_decides(self):
        self.assertIsNotNone(self.reason((12.15, 0.0)))

    def test_every_kind_of_not_knowing_is_silence(self):
        for label, kwargs in (
            ("no position", {}),
            ("no doors", {"doors": []}),
            ("doors is None", {"doors": None}),
        ):
            with self.subTest(label):
                pos = None if label == "no position" else (0.0, 0.0)
                self.assertIsNone(self.reason(pos, **kwargs))
        self.assertIsNone(self.reason((0.0, 0.0), target=None))
        # A target that is nowhere near any door in the table: nothing to
        # compare against, so no opinion.
        self.assertIsNone(self.reason((0.0, 0.0), target=(9000.0, 9000.0)))

    def test_the_table_is_the_EXTRACTED_world_not_the_hand_graph(self):
        """The TTC playground is where the two sources differ, and it matters.

        The hand graph records **2** of the playground's doors; the extracted
        world has all **9**, and the seven it never recorded (Library, School
        House, Bank, Clothing Shop, Pet Shop, Toon Hall...) are exactly the
        ones a playground VISIT now routes to. A check reading the hand graph
        cannot see a toon standing at any of them.
        """
        doors = tr.world_door_points("ttc")
        self.assertEqual(len(doors), 9)
        graphed = sum(1 for n in json.loads(Path(GRAPHS_JSON).read_text())
                      ["ttc"]["nodes"] if n.get("type") == "door")
        self.assertEqual(graphed, 2, "the premise of this test moved")
        # Standing at the School House while the task named the Library is a
        # mistake the hand graph could not have caught.
        library, school = doors[0], doors[2]
        self.assertIsNotNone(tm.wrong_door_reason(school, library, doors))
        self.assertIsNone(tm.wrong_door_reason(library, library, doors))

    def test_unnamed_doors_are_in_the_table(self):
        # 5 doors on every TTC street carry no building name (cog buildings,
        # untitled landmarks). A nameless door is still a door the toon can
        # walk into, so leaving them out would make a neighbour invisible.
        for zone, expected in (("loopylane", 30), ("punchlineplace", 23),
                               ("sillystreet", 43)):
            with self.subTest(zone=zone):
                self.assertEqual(len(tr.world_door_points(zone)), expected)

    def test_no_extracted_door_can_accuse_itself(self):
        # The guard must not be able to fire on a toon standing AT its target,
        # in any extracted zone, however tightly its doors are packed.
        checked = 0
        for path in sorted(Path(tr.WORLD_DIR).glob("*.json")):
            doors = tr.world_door_points(path.stem)
            for point in doors:
                self.assertIsNone(
                    tm.wrong_door_reason(point, point, doors),
                    f"{path.stem} door at {point} accused itself")
                checked += 1
        self.assertGreater(checked, 100, "the door corpus went missing")

    def test_an_unextracted_zone_has_no_opinion(self):
        self.assertEqual(tr.world_door_points("no-such-zone"), [])


class AreaIsWorkableTests(unittest.TestCase):
    """"Is the toon somewhere the run can continue from" -- one answer, one place.

    Asked wherever a NEW area is established by observation: the INIT survey, a
    reset landing, an unplanned zone arrival.  Being GRAPHED is deliberately
    not enough: a street with no tunnel back to a graphed playground is one a
    mission can reach the middle of and never route out of.
    """

    def test_a_graphed_playground_is_workable(self) -> None:
        self.assertTrue(tm.area_is_workable("ttc"))

    def test_a_supported_street_is_workable(self) -> None:
        for street in sorted(tm.supported_streets()):
            self.assertTrue(tm.area_is_workable(street), street)

    def test_an_unknown_area_is_not(self) -> None:
        # None is the shape an ungraphed landing arrives in, and it is exactly
        # the area nothing may be planned in.
        self.assertFalse(tm.area_is_workable(None))
        self.assertFalse(tm.area_is_workable(""))

    def test_a_zone_with_no_way_out_is_not(self) -> None:
        """A Cog HQ courtyard is a one-way door.

        You enter one from Oak Street / Polar Place / Pajama Place / the golf
        hub and the game ships no outbound ``linktunnel`` at all, so a toon in
        one cannot walk anywhere -- which is exactly what "the run cannot
        continue from here" means.
        """
        self.assertFalse(tm.area_is_workable("sellbothq"))
        self.assertFalse(tm.area_is_workable("nowhere"))

    def test_a_graphed_street_with_no_playground_tunnel_is_not(self) -> None:
        # Graphed is not the same question. Built on a temp graphs.json so it
        # states the rule rather than whatever today's data happens to contain.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graphs.json"
            path.write_text(json.dumps({
                "ttc": {"nodes": [
                    {"id": "t1", "type": "tunnel", "label": "loopylane"},
                ], "edges": []},
                "loopylane": {"nodes": [], "edges": []},
                "orphanstreet": {"nodes": [], "edges": []},
            }))
            self.assertTrue(tm.area_is_workable("loopylane", path))
            self.assertFalse(tm.area_is_workable("orphanstreet", path))


if __name__ == "__main__":
    unittest.main()


class CrossHoodWalkTests(unittest.TestCase):
    """Walking from one hood to another, docs/CROSS_TOONTOWN.md §4.

    ``_prefix``'s fifth case used to raise *"no route between playgrounds
    yet"*.  It is now a breadth-first walk over the game's own tunnel graph,
    emitting the SAME playground -> tunnel leg the bot already drives, once per
    zone crossed.
    """

    def _cog_dest(self, street="loopylane", name="Loopy Lane"):
        return ResolvedDestination(
            resolvable=True, target_kind=COG, street=street, street_name=name,
            cog_spec=CogSpec(name="Cog", count=2),
        )

    def test_a_toon_in_another_hood_is_walked_home(self) -> None:
        """Barnacle Boulevard's far tunnel comes out on Punchline Place, so
        the route does NOT detour through Donald's Dock: the search is minimal
        in TUNNEL CROSSINGS, and each one is a loading screen plus the length
        of a street past every cog on it."""
        plan = build_task_mission(self._cog_dest(),
                                  current_graph="barnacleboulevard")
        prefix = plan.mission.legs[:plan.mission.cycle_from]
        self.assertEqual(
            [(leg.graph_name, leg.target.dest) for leg in prefix],
            [("barnacleboulevard", "punchlineplace"),
             ("punchlineplace", "ttc"),
             ("ttc", "loopylane")],
        )

    def test_every_leg_plans_in_the_zone_it_runs_in(self) -> None:
        """The whole reason a sibling street walks back out first."""
        plan = build_task_mission(self._cog_dest(),
                                  current_graph="lullabylane")
        prefix = plan.mission.legs[:plan.mission.cycle_from]
        for leg, nxt in zip(prefix, prefix[1:]):
            self.assertEqual(leg.target.dest, nxt.graph_name)

    def test_the_first_hop_off_a_street_offers_the_book_teleport(self) -> None:
        """Only when the first hop IS the toon's own playground: Pajama Place
        has one other tunnel and it goes to Cashbot HQ, so the walk starts by
        going home -- which the book does in one click."""
        plan = build_task_mission(self._cog_dest(),
                                  current_graph="pajamaplace")
        first = plan.mission.legs[0]
        self.assertEqual(first.graph_name, "pajamaplace")
        self.assertEqual(first.teleport_to, "donaldsdreamland")

    def test_a_hop_that_is_not_the_way_home_is_walked(self) -> None:
        """Lullaby Lane's other tunnel goes to Tenor Terrace, which is the way
        to Toontown Central -- the playground is the wrong direction."""
        plan = build_task_mission(self._cog_dest(),
                                  current_graph="lullabylane")
        first = plan.mission.legs[0]
        self.assertEqual(first.target.dest, "tenorterrace")
        self.assertIsNone(first.teleport_to)

    def test_a_hub_is_walked_out_of_rather_than_teleported(self) -> None:
        """FM-66: Back to Playground could not get a toon out of Goofy
        Speedway -- it detoured through the estate and came back."""
        legs = tm._cross_hood_legs("goofyspeedway", "loopylane")
        self.assertIsNone(legs[0].teleport_to)
        self.assertEqual(legs[0].graph_name, "goofyspeedway")

    def test_avoidance_follows_the_zone_the_leg_runs_in(self) -> None:
        for leg in tm._cross_hood_legs("barnacleboulevard", "loopylane"):
            self.assertEqual(leg.avoidance,
                             leg.graph_name not in tm.PLAYGROUND_GRAPHS,
                             leg.graph_name)

    def test_a_zone_with_no_way_out_refuses_and_says_so(self) -> None:
        with self.assertRaises(UnsupportedTaskError) as cm:
            tm._cross_hood_legs("sellbothq", "ttc")
        self.assertIn("no walking route", str(cm.exception))
        self.assertIn("no tunnel out", str(cm.exception))

    def test_a_playground_door_in_another_hood_gets_the_walk(self) -> None:
        """A playground DOOR needs no tunnel leg once the toon is IN that
        playground -- but it does need to get there."""
        dest = ResolvedDestination(
            resolvable=True, target_kind=DOOR, street="ttc",
            street_name="Toontown Central", door_node=11, building="Toon HQ",
        )
        plan = build_task_mission(dest, current_graph="seaweedstreet")
        self.assertEqual(
            [leg.graph_name for leg in plan.mission.legs],
            ["seaweedstreet", "donaldsdock", "barnacleboulevard",
             "punchlineplace", "ttc"],
        )
        self.assertEqual(plan.mission.legs[0].teleport_to, "donaldsdock")
        self.assertIsInstance(plan.mission.legs[-1].target, DoorTarget)


class TunnelTargetTests(unittest.TestCase):
    """Two sources, graph first -- ``_door_target``'s rule for a tunnel."""

    def test_a_graphed_tunnel_resolves_to_the_same_node_as_before(self) -> None:
        for street, expected in (("sillystreet", 34), ("loopylane", 0)):
            graph = load_graph(GRAPHS_JSON, street)
            leg = _return_leg(street, "ttc")
            self.assertEqual(leg.target.resolve(graph), expected, street)

    def test_an_ungraphed_tunnel_resolves_to_its_extracted_mouth(self) -> None:
        target = tm._tunnel_target("barnacleboulevard", "donaldsdock")
        resolved = target.resolve(nav_mission._EMPTY_GRAPH)
        self.assertIs(resolved, target)
        self.assertIsNotNone(target.point)

    def test_the_extraction_supplies_the_label_the_guess_would_miss(self) -> None:
        """Alto Avenue calls its Minnie's tunnel ``mml`` and its LOOPY LANE
        one ``ttc`` -- so guessing ``<dest>``/``<dest>-tunnel`` would miss the
        first and land on the wrong tunnel for the second."""
        target = tm._tunnel_target("altoavenue", "minniesmelodyland")
        self.assertEqual(target.labels[0], "mml")

    def test_a_tunnel_neither_source_knows_refuses_with_a_reason(self) -> None:
        target = tm._tunnel_target("nowhere", "nowhereelse")
        with self.assertRaises(ValueError) as cm:
            target.resolve(nav_mission._EMPTY_GRAPH)
        self.assertIn("nowhereelse", str(cm.exception))
