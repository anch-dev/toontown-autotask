"""Card -> resolver -> legs -> executor, for a fishing task.

The session machines have their own suite (`test_fishing_session.py`); this is
the wiring around them -- that a "by: Fishing" card is now accepted, that it
resolves to a graphed pond and refuses an ungraphed one *by name*, that the
legs stand the toon on the dock rather than driving through it, and that the
executor's two new phases relay rather than act.

The graphs are SYNTHETIC and written to a temp file.  The live ``graphs.json``
has no pond in it yet -- that is the user's next Graph Studio job -- so testing
against it would only ever assert the refusal, and the refusal is the least
interesting half.

**So is the WORLD directory, and it has to be** (2026-08-08).  The resolver now
falls back to ``data/world/<key>.json`` for a playground the graph has not
labelled, and the shipped ``ttc.json`` carries a real pond -- so a fixture that
writes a pondless synthetic ``ttc`` graph and leaves ``world_dir`` defaulted is
not testing a pondless playground at all, it is testing the fallback.  Every
refusal test therefore points at an EMPTY world dir, and the fallback gets
fixtures of its own (:class:`ExtractedPondTests`).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

from ttbot.fishing import fishing_session as fs
from ttbot.mission import task_missions
from ttbot.tasks import task_resolver as tres
from ttbot.tasks.task_executor import TaskExecutor
from ttbot.tasks.task_provider import StaticTaskProvider
from ttbot.tasks.task_reader import Location, Task


# --- synthetic graphs ------------------------------------------------------

def _node(nid, x, y, label=None, ntype="waypoint"):
    return {"id": nid, "x": float(x), "y": float(y), "label": label,
            "type": ntype}


def _ttc(*, dock=True, fisherman=True, extra_docks=()):
    """A minimal TTC playground graph, optionally with a graphed pond.

    ``ttc`` specifically, because that is the one key
    ``task_resolver.PLAYGROUND_GRAPH_NAMES`` and
    ``task_missions.PLAYGROUND_GRAPHS`` both know -- a fishing dock lives in a
    playground, and the mission layer's "no tunnel leg needed" shortcut is
    keyed off that set.
    """
    nodes = [
        _node(0, 0.0, 0.0),
        _node(1, 20.0, 0.0),
        _node(2, 40.0, 0.0, "loopylane", "tunnel"),
    ]
    edges = [{"start": 0, "end": 1, "distance": 20.0, "width": 1.0},
             {"start": 1, "end": 2, "distance": 20.0, "width": 1.0}]
    nid = 10
    if dock:
        nodes.append(_node(nid, -10.0, 5.0, tres.FISHING_DOCK_LABEL))
        edges.append({"start": 0, "end": nid, "distance": 11.2, "width": 1.0})
        nid += 1
    for i, _ in enumerate(extra_docks, start=2):
        nodes.append(_node(nid, -10.0, 5.0 + i,
                           f"{tres.FISHING_DOCK_LABEL}{i}"))
        edges.append({"start": 0, "end": nid, "distance": 12.0, "width": 1.0})
        nid += 1
    if fisherman:
        nodes.append(_node(nid, -5.0, -8.0, tres.FISHERMAN_LABEL))
        edges.append({"start": 0, "end": nid, "distance": 9.4, "width": 1.0})
    return {"nodes": nodes, "edges": edges}


def _loopylane():
    """A street hanging off ttc, so the walk-home prefix has somewhere to go."""
    return {
        "nodes": [
            _node(0, 0.0, 0.0, "ttc", "tunnel"),
            _node(1, 50.0, 0.0),
            _node(2, 100.0, 0.0, "mml-tunnel", "tunnel"),
        ],
        "edges": [{"start": 0, "end": 1, "distance": 50.0, "width": 1.0},
                  {"start": 1, "end": 2, "distance": 50.0, "width": 1.0}],
    }


class GraphFixture(unittest.TestCase):
    """A temp graphs.json per test class, plus an EMPTY extracted-world dir.

    ``self.world`` is empty unless ``WORLD`` names zones to write, so a class
    that means "this playground has no pond" gets one -- see the module
    docstring.  Every ``tres.resolve`` call in this file passes it.
    """

    GRAPHS: dict = {}
    WORLD: dict = {}

    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        cls.graphs = Path(cls._dir.name) / "graphs.json"
        cls.graphs.write_text(json.dumps(cls.GRAPHS))
        cls.world = Path(cls._dir.name) / "world"
        cls.world.mkdir()
        for key, payload in cls.WORLD.items():
            (cls.world / f"{key}.json").write_text(json.dumps(payload))

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def resolve(self, task=None, **kwargs):
        kwargs.setdefault("world_dir", self.world)
        return tres.resolve(task if task is not None else _fishing_task(),
                            self.graphs, **kwargs)


def _fishing_task(**kwargs):
    fields = dict(
        kind="RECOVER_ACTIVITY", activity="Fishing", item="Goldfish",
        count=4, progress=(0, 4),
        location=Location(playground="Toontown Central"),
    )
    fields.update(kwargs)
    return Task(**fields)


# --- the resolver ----------------------------------------------------------

class ResolveFishingTests(GraphFixture):
    GRAPHS = {"ttc": _ttc(), "loopylane": _loopylane()}

    def test_a_fishing_card_resolves_to_a_dock_and_a_fisherman(self):
        dest = self.resolve()
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.target_kind, tres.DOCK)
        self.assertEqual(dest.street, "ttc")
        self.assertEqual(dest.playground, "Toontown Central")
        self.assertEqual(dest.dock_node, 10)
        self.assertEqual(dest.fisherman_node, 11)
        self.assertEqual(dest.activity, "Fishing")
        self.assertIn("fishing", dest.describe())

    def test_the_toons_own_playground_is_preferred(self):
        dest = self.resolve(current_graph="loopylane")
        # A street resolves to its own playground, which here is the only one.
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.street, "ttc")

    def test_several_boards_take_the_first_by_label(self):
        """Any board fishes the same pond; it only has to be the SAME one."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graphs.json"
            path.write_text(json.dumps({"ttc": _ttc(extra_docks=(2, 3))}))
            first = tres.resolve(_fishing_task(), path, world_dir=self.world)
            again = tres.resolve(_fishing_task(), path, world_dir=self.world)
        self.assertEqual(first.dock_node, 10)
        self.assertEqual(again.dock_node, first.dock_node)

    def test_the_dock_label_is_a_bare_prefix_not_a_spelling(self):
        """The shipped TTC pond is graphed ``fishing-pod-1``, not ``fishing_dock``.

        A label is a human's typing, so the match is on the word ``fishing``
        and a hyphen does not cost a graph migration.  ``fisherman`` must not
        be swept up by it -- it starts "fisher".
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graphs.json"
            entry = _ttc(dock=False)
            entry["nodes"].append(_node(30, -12.0, 6.0, "fishing-pod-1"))
            entry["edges"].append(
                {"start": 0, "end": 30, "distance": 13.0, "width": 1.0})
            path.write_text(json.dumps({"ttc": entry}))
            dest = tres.resolve(_fishing_task(), path, world_dir=self.world)
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.dock_node, 30)
        self.assertEqual(dest.fisherman_node, 10)
        self.assertNotEqual(dest.dock_node, dest.fisherman_node)

    def test_an_unsupported_activity_is_still_refused(self):
        """Reading the "by:" label buys the refusal; only Fishing was added."""
        dest = self.resolve(_fishing_task(activity="Gardening"))
        self.assertFalse(dest.resolvable)
        self.assertEqual(dest.target_kind, tres.NONE)
        self.assertIn("gardening", dest.reason)
        self.assertIn("not supported", dest.reason)

    def test_an_unreadable_activity_is_still_refused(self):
        dest = self.resolve(_fishing_task(activity=None))
        self.assertFalse(dest.resolvable)
        self.assertIn("not supported", dest.reason)


class RefuseDoorTypedPondTests(GraphFixture):
    """Labelled right, TYPED wrong -- how the shipped TTC pond was first graphed.

    ``fishing-pod-1`` / ``fisherman`` both carried ``type: door``, and nothing
    complained: the card resolved, the mission built, and the failure surfaced
    two layers away as `GraphPlanner` pruning the door-typed dock from the
    planning graph -- which made the fisherman (whose only corridor runs
    through it) unreachable -- while `door_avoidance` stood ready to veto the
    walk onto the board itself.  The resolver now refuses the pond and names
    the retype, because "the label is there, the type is wrong" is a one-line
    Graph Studio fix only if something SAYS so (the indoor1 lesson: labelled
    ``npc``, still typed ``door``, silently refused as a candidate).
    """

    _entry = _ttc(dock=False, fisherman=False)
    _entry["nodes"].append(_node(10, -10.0, 5.0, "fishing-pod-1", "door"))
    _entry["nodes"].append(_node(11, -5.0, -8.0, tres.FISHERMAN_LABEL, "door"))
    _entry["edges"].append({"start": 0, "end": 10, "distance": 11.2, "width": 1.0})
    _entry["edges"].append({"start": 10, "end": 11, "distance": 9.4, "width": 1.0})
    GRAPHS = {"ttc": _entry}

    def test_it_refuses_and_says_retype_not_missing(self):
        dest = self.resolve()
        self.assertFalse(dest.resolvable)
        self.assertEqual(dest.target_kind, tres.DOCK)
        self.assertIn("fishing-pod-1", dest.reason)
        self.assertIn("'door'", dest.reason)
        self.assertIn("retype", dest.reason)
        # The unhelpful story it used to tell -- as if the labels were absent.
        self.assertNotIn("no node labelled", dest.reason)


class TheInputBackendIsNotAFishingGateTests(GraphFixture):
    """A fishing task must build under EITHER input backend.

    It was gated behind ``--input-backend foreground`` from 2026-08-06, on the
    reading that the cast drag "does not land under posted input, and does
    under foreground".  Both halves of that were measured through
    `fishing_vision.detect_cast_button`, which was at the time returning the
    TOON'S SHOE on every dock frame of every session involved -- so what was
    compared was two backends both dragging from the wrong point, and the
    foreground control that supposedly worked has since been re-run and failed
    in exactly the same way (0/20 bucket, jar unmoved).  A gate whose evidence
    turns out to be a reader bug is a gate that has to come off, or the fix
    cannot be tested.  This test is what keeps it off by accident.
    """

    GRAPHS = {"ttc": _ttc()}

    def test_a_dock_mission_builds_under_posted_input(self):
        from ttbot.input import backends as input_backends
        from ttbot.input.posted_input import PostedInput

        input_backends.install(PostedInput(1234))
        try:
            plan = task_missions.build_task_mission(
                self.resolve(), graphs_path=self.graphs, current_graph="ttc")
        finally:
            input_backends.reset()
        self.assertTrue(plan.mission.legs)


class RefuseUngraphedPondTests(GraphFixture):
    GRAPHS = {"ttc": _ttc(dock=False, fisherman=False)}

    def test_it_refuses_and_names_the_missing_labels(self):
        dest = self.resolve()
        self.assertFalse(dest.resolvable)
        self.assertEqual(dest.target_kind, tres.DOCK)
        self.assertIn(tres.FISHING_DOCK_LABEL, dest.reason)
        self.assertIn(tres.FISHERMAN_LABEL, dest.reason)
        self.assertIn("Graph Studio", dest.reason)

    def test_the_mission_layer_refuses_it_too_rather_than_half_building(self):
        dest = self.resolve()
        with self.assertRaises(task_missions.UnsupportedTaskError):
            task_missions.build_task_mission(dest, graphs_path=self.graphs)


class HalfGraphedPondTests(GraphFixture):
    GRAPHS = {"ttc": _ttc(fisherman=False)}

    def test_a_dock_with_no_fisherman_refuses_by_name(self):
        dest = self.resolve()
        self.assertFalse(dest.resolvable)
        self.assertIn(tres.FISHERMAN_LABEL, dest.reason)
        self.assertNotIn("casting spot", dest.reason)

    def test_an_unresolved_dock_describes_its_REASON_not_a_null_node(self):
        """The dashboard's target line is where a graphing job gets reported."""
        dest = self.resolve()
        self.assertNotIn("node None", dest.describe())
        self.assertIn(tres.FISHERMAN_LABEL, dest.describe())


def _world_pond(docks=((-94.92, 31.42), (-77.52, 46.98)),
                fisherman=(-68.0, -2.0)):
    """The ``fishing`` block ``tools/extract_world.py`` writes for a zone.

    Board order is the EXTRACTOR's -- sorted by position -- because a DNA prop
    has no label to sort on and the destination has to be the same board every
    run.
    """
    return {
        "key": "ttc", "zone": 2000, "kind": "playground",
        "walkable": [], "bounds": [-200.0, -200.0, 200.0, 200.0],
        "doors": [], "tunnels": [], "hazards": [], "obstacles": [],
        "fishing": {
            "docks": [{"code": "fishing_spot", "x": x, "y": y}
                      for x, y in docks],
            "fisherman": ({"node": "npc_fisherman_origin_0",
                           "x": fisherman[0], "y": fisherman[1],
                           "heading": 0.0} if fisherman else None),
        },
    }


class ExtractedPondTests(GraphFixture):
    """A playground the hand graph never labelled, fished off the DNA.

    Which is every playground but Toontown Central: the DNA names four to
    eight ``fishing_spot*`` boards and one ``npc_fisherman_origin_0`` in all
    six, while ``graphs.json`` labels a pond in exactly one.
    """

    GRAPHS = {"ttc": _ttc(dock=False, fisherman=False)}
    WORLD = {"ttc": _world_pond()}

    def test_the_extracted_pond_resolves_when_the_graph_has_no_labels(self):
        dest = self.resolve()
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.target_kind, tres.DOCK)
        self.assertIsNone(dest.dock_node)
        self.assertIsNone(dest.fisherman_node)
        self.assertEqual(dest.dock_point, (-94.92, 31.42))
        self.assertEqual(dest.fisherman_point, (-68.0, -2.0))
        self.assertIn("extracted world", dest.reason)

    def test_the_board_is_the_first_by_POSITION_and_stays_that_way(self):
        """Any board fishes the same pond; it must be the SAME one every run."""
        first, again = self.resolve(), self.resolve()
        self.assertEqual(first.dock_point, again.dock_point)
        self.assertEqual(first.dock_point, (-94.92, 31.42))

    def test_the_leg_drives_to_the_point_and_says_so_on_the_dashboard(self):
        plan = task_missions.build_task_mission(
            self.resolve(), graphs_path=self.graphs, current_graph="ttc")
        self.assertEqual(plan.dock_point, (-94.92, 31.42))
        self.assertEqual(plan.fisherman_point, (-68.0, -2.0))
        target = plan.mission.legs[0].target
        self.assertIsNone(target.node)
        self.assertEqual(target.point, (-94.92, 31.42))
        self.assertNotIn("node None", plan.describe)

    def test_the_walk_back_and_the_walk_to_sell_carry_the_point_too(self):
        """The loop rebuilds both missions per lap; a point-only pond must
        survive that, or the second bucket has nowhere to go."""
        plan = task_missions.build_task_mission(
            self.resolve(), graphs_path=self.graphs, current_graph="ttc")
        dock = task_missions.build_dock_mission(
            plan.playground_graph, plan.dock_node, plan.dock_point)
        sell = task_missions.build_fisherman_mission(
            plan.playground_graph, plan.fisherman_node, plan.fisherman_point)
        self.assertEqual(dock.legs[0].target.point, (-94.92, 31.42))
        self.assertEqual(sell.legs[0].target.point, (-68.0, -2.0))


class ExtractedPondNeverOutranksTheGraphTests(GraphFixture):
    """The graph wins where it has an answer, and it is not a tie-break.

    The two sources are not two descriptions of one thing: a pond has four to
    eight boards, and the graph labelled whichever one somebody stood on.  The
    Toontown Central pond has been fished live from ``fishing-pod-1``; taking
    the extraction's first-by-position instead would silently move it.
    """

    GRAPHS = {"ttc": _ttc()}
    WORLD = {"ttc": _world_pond()}

    def test_the_graphed_node_wins_and_no_point_rides_along(self):
        dest = self.resolve()
        self.assertEqual(dest.dock_node, 10)
        self.assertEqual(dest.fisherman_node, 11)
        self.assertIsNone(dest.dock_point)
        self.assertIsNone(dest.fisherman_point)
        self.assertNotIn("extracted world", dest.reason)

    def test_a_HALF_graphed_pond_takes_one_from_each(self):
        """The graph answers first PER END, not all-or-nothing."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graphs.json"
            path.write_text(json.dumps({"ttc": _ttc(fisherman=False)}))
            dest = tres.resolve(_fishing_task(), path, world_dir=self.world)
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.dock_node, 10)
        self.assertIsNone(dest.dock_point)
        self.assertIsNone(dest.fisherman_node)
        self.assertEqual(dest.fisherman_point, (-68.0, -2.0))


class ShippedPondsTests(unittest.TestCase):
    """The committed ``data/world`` -- every playground has a pond in it.

    The point of extracting Daisy Gardens and the rest before there is any way
    to travel to them: the data is ready ahead of the transport
    (docs/CROSS_TOONTOWN.md).
    """

    PLAYGROUNDS = ("ttc", "donaldsdock", "daisygardens", "minniesmelodyland",
                   "thebrrrgh", "donaldsdreamland")

    def _fishing(self, key):
        from ttbot.navigation.world_region import WORLD_DIR
        path = Path(WORLD_DIR) / f"{key}.json"
        if not path.exists():
            self.skipTest(f"{key} not extracted")
        return json.loads(path.read_text(encoding="utf-8")).get("fishing") or {}

    def test_every_playground_has_boards_and_a_fisherman(self):
        for key in self.PLAYGROUNDS:
            fishing = self._fishing(key)
            self.assertGreaterEqual(len(fishing.get("docks") or []), 4, key)
            self.assertIsNotNone(fishing.get("fisherman"), key)

    def test_the_toontown_central_board_is_the_one_that_was_fished_live(self):
        """FM-54: 948 and 7761 consecutive ticks fishing from this pose."""
        docks = {(d["x"], d["y"]) for d in self._fishing("ttc")["docks"]}
        self.assertIn((-77.52, 46.98), docks)

    def test_the_seasonal_fisherman_is_not_mistaken_for_the_real_one(self):
        """Donald's Dock also ships ``npc_fisherman_april_toons_origin``."""
        fisherman = self._fishing("donaldsdock")["fisherman"]
        self.assertEqual(fisherman["node"], "npc_fisherman_origin_0")
        self.assertEqual((fisherman["x"], fisherman["y"]), (-12.5, 178.0))


# --- the legs --------------------------------------------------------------

class FishingMissionTests(GraphFixture):
    GRAPHS = {"ttc": _ttc(), "loopylane": _loopylane()}

    def _plan(self, **kwargs):
        dest = self.resolve()
        return task_missions.build_task_mission(
            dest, graphs_path=self.graphs, **kwargs)

    def test_in_the_playground_it_is_one_leg_to_the_dock(self):
        plan = self._plan(current_graph="ttc")
        self.assertEqual(plan.kind, "FISH")
        self.assertEqual(len(plan.mission.legs), 1)
        leg = plan.mission.legs[0]
        self.assertEqual(leg.graph_name, "ttc")
        self.assertEqual(plan.dock_node, 10)
        self.assertEqual(plan.fisherman_node, 11)
        self.assertEqual(plan.playground_graph, "ttc")

    def test_the_dock_is_a_place_to_STAND_not_a_door_to_cross(self):
        """Drive-through would fire the transition machinery on a waypoint."""
        leg = self._plan(current_graph="ttc").mission.legs[0]
        self.assertFalse(leg.drive_through)
        self.assertFalse(leg.avoidance)     # playgrounds have no cogs
        self.assertEqual(leg.arrival_radius,
                         task_missions.STAND_ARRIVAL_RADIUS)

    def test_the_tally_is_never_evidence_for_a_fishing_task(self):
        """What drops is random, so only the book may end it (RECOVER's rule)."""
        self.assertFalse(self._plan(current_graph="ttc").count_known)

    def test_a_toon_out_on_a_street_is_brought_home_by_the_book(self):
        plan = self._plan(current_graph="loopylane")
        self.assertEqual(len(plan.mission.legs), 2)
        home = plan.mission.legs[0]
        self.assertEqual(home.graph_name, "loopylane")
        self.assertEqual(home.teleport_to, "ttc")
        self.assertEqual(plan.mission.legs[1].graph_name, "ttc")

    def test_the_two_loop_missions_build_from_the_plan(self):
        plan = self._plan(current_graph="ttc")
        to_npc = task_missions.build_fisherman_mission(
            plan.playground_graph, plan.fisherman_node)
        back = task_missions.build_dock_mission(
            plan.playground_graph, plan.dock_node)
        for mission in (to_npc, back):
            self.assertEqual(len(mission.legs), 1)
            self.assertFalse(mission.legs[0].drive_through)
            self.assertIsNone(mission.cycle_from)
        self.assertEqual(to_npc.legs[0].target.node, 11)
        self.assertEqual(back.legs[0].target.node, 10)


# --- the executor ----------------------------------------------------------

@dataclass(frozen=True)
class Reading:
    ui_present: bool = True
    cast_center: Optional[Tuple[int, int]] = (400, 445)
    fish: Tuple[Any, ...] = ()
    bucket: Optional[Tuple[int, int]] = (0, 20)
    jar: Optional[int] = 50
    catch_card: Optional[Tuple[int, int]] = None
    sell_dialogue: Optional[Tuple[int, int]] = None
    exit_point: Tuple[int, int] = (750, 566)


class FakeRunner:
    def __init__(self):
        self.state = "IDLE"
        self.current_task = None
        self.mission = None
        self.handlers = {}
        self.park_calls = 0
        self.reset_requests = []

    def park(self):
        self.state = "IDLE"
        self.park_calls += 1

    def request_reset(self, reason="", snapshot=None):
        self.reset_requests.append(reason)
        self.state = "RESET"

    def adopt_area(self, *a, **k):
        pass


class Directive:
    def __init__(self, state, failure=None):
        self.state = state
        self.failure = failure
        self.status = state


class Snap:
    def __init__(self, now=0.0):
        self.now = now
        self.black_screen = False
        self.coordinates_ready = True
        self.dead_reckoned = False


class Verifier:
    """Scripted book readings, in the shape TaskExecutor asks for."""

    def __init__(self, readings=(), verifiable=True):
        self.readings = list(readings)
        self.verifiable = verifiable
        self.starts = 0
        self._pending = None

    def can_verify(self, task):
        return self.verifiable

    def start(self, task):
        self.starts += 1
        self._pending = self.readings.pop(0) if self.readings else None
        return True

    def poll(self):
        reading, self._pending = self._pending, None
        return reading


def _straight_aim(cast_center, target):
    """Stand-in for `fishing_aim.drag_for_target` (that module is not ours).

    The executor builds a :class:`fishing_session.FishingSession` with its
    default aim, which reaches `fishing_aim` through a deferred import; these
    tests are about the RELAY, not the geometry, so the seam is patched rather
    than depended on.  That the default path degrades to an honest give-up when
    the module is missing is pinned in `test_fishing_session.py`.
    """
    dx = target[0] - cast_center[0]
    dy = target[1] - cast_center[1]
    return cast_center, (cast_center[0] - dx, cast_center[1] - dy)


class ExecutorFishingTests(GraphFixture):
    GRAPHS = {"ttc": _ttc(), "loopylane": _loopylane()}

    def setUp(self):
        real, fs._default_aim = fs._default_aim, _straight_aim
        self.addCleanup(setattr, fs, "_default_aim", real)

    def _start(self, readings=(), verifier=None, **kwargs):
        """A started fishing task, parked on the dock's DONE."""
        runner = FakeRunner()
        task = _fishing_task()
        runner.current_task = task
        runner.state = "ACQUIRING"
        dest = tres.resolve(task, self.graphs, world_dir=self.world)
        loaded = []

        def on_load(mission):
            loaded.append(mission)
            runner.mission = mission
            runner.state = "ACQUIRING"

        self._script = list(readings)

        def read_fishing():
            return self._script.pop(0) if self._script else None

        ex = TaskExecutor(
            runner,
            provider=StaticTaskProvider([task]),
            on_load=on_load,
            graph_path=self.graphs,
            planner_for=None,
            resolve_fn=lambda t, path: dest,
            verifier=verifier,
            read_fishing=read_fishing,
            log=lambda *a, **k: None,
            **kwargs,
        )
        ex.pre_update((0.0, 0.0))
        ex._loaded = loaded
        return runner, ex

    def test_arriving_on_the_dock_enters_the_FISHING_phase(self):
        runner, ex = self._start()
        tick = ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        self.assertEqual(ex.phase, TaskExecutor.FISHING)
        # Parked with the controls off, and the tick CLAIMED: the dock mission
        # sits on its terminal DONE for the whole bucket, and an unclaimed DONE
        # ends the run (FM-32).
        self.assertTrue(tick.handled)
        self.assertFalse(tick.controls_enabled)

    def test_a_cast_is_relayed_with_both_drag_points(self):
        runner, ex = self._start(readings=[Reading()])
        tick = ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        self.assertEqual(tick.ui_action, fs.CAST)
        self.assertIsNotNone(tick.ui_point)
        self.assertIsNotNone(tick.ui_point2)
        self.assertNotEqual(tick.ui_point, tick.ui_point2)
        self.assertTrue(tick.handled)
        self.assertFalse(tick.controls_enabled)

    def test_a_catch_card_is_relayed_as_a_labelled_click(self):
        runner, ex = self._start(readings=[Reading(catch_card=(400, 265))])
        tick = ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        self.assertEqual(tick.ui_action, fs.CLICK)
        self.assertEqual(tick.ui_point, (400, 265))
        self.assertEqual(tick.ui_label, fs.CATCH_CARD)

    def test_a_full_bucket_walks_to_the_fisherman(self):
        runner, ex = self._start(readings=[
            Reading(bucket=(20, 20)),           # click the exit X
            Reading(ui_present=False),          # ...absence starts the clock
            Reading(ui_present=False),          # ...and held absence confirms
        ])
        ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(3.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(4.0), (0.0, 0.0))
        self.assertEqual(ex.phase, TaskExecutor.SELLING)
        self.assertEqual(ex._loaded[-1].name, "fishing-fisherman-11")

    def test_the_walk_to_the_fisherman_is_driven_by_the_LOOP(self):
        runner, ex = self._start(readings=[
            Reading(bucket=(20, 20)),
            Reading(ui_present=False), Reading(ui_present=False),
        ])
        ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(3.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(4.0), (0.0, 0.0))
        tick = ex.post_update(Directive("DRIVING"), Snap(5.0), (0.0, 0.0))
        self.assertFalse(tick.handled)      # no second follower here

    # -- FM-52: the sell panel opens on proximity, mid-leg, and covers the F1
    # readout -- so the leg it interrupts can never reach the arrival radius.

    def _walk_to_the_fisherman(self, *extra):
        runner, ex = self._start(readings=[
            Reading(bucket=(20, 20)),
            Reading(ui_present=False), Reading(ui_present=False),
            *extra,
        ])
        ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(3.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(4.0), (0.0, 0.0))
        self.assertEqual(ex.phase, TaskExecutor.SELLING)
        return runner, ex

    def test_the_sell_panel_counts_as_arrival_while_the_leg_is_still_driving(self):
        """The panel is the arrival -- waiting for DONE waits on a hidden pose."""
        runner, ex = self._walk_to_the_fisherman(
            Reading(sell_dialogue=(580, 473)),
        )
        tick = ex.post_update(Directive("DRIVING"), Snap(5.0), (0.0, 0.0))
        self.assertTrue(ex._at_fisherman)
        self.assertTrue(tick.handled)           # the loop must stop driving
        self.assertTrue(tick.release_keys)
        self.assertEqual(tick.ui_action, fs.CLICK)
        self.assertEqual(tick.ui_point, (580, 473))
        self.assertEqual(tick.ui_label, fs.SELL_ALL)

    def test_no_panel_still_hands_the_walk_back_to_the_loop(self):
        """The panel is an EXTRA way to arrive, not a replacement for the leg."""
        runner, ex = self._walk_to_the_fisherman(
            Reading(sell_dialogue=None),
        )
        tick = ex.post_update(Directive("DRIVING"), Snap(5.0), (0.0, 0.0))
        self.assertFalse(ex._at_fisherman)
        self.assertFalse(tick.handled)

    def test_a_skipped_look_is_not_an_arrival(self):
        """`reading=None` is "I did not look" here too, never "no panel"."""
        runner, ex = self._walk_to_the_fisherman()      # script exhausted -> None
        tick = ex.post_update(Directive("DRIVING"), Snap(5.0), (0.0, 0.0))
        self.assertFalse(ex._at_fisherman)
        self.assertFalse(tick.handled)

    def test_the_panel_pauses_the_loops_coordinate_clocks(self):
        """`panel_blocked` -- or COORDS_LOST fires at a bot doing it right."""
        runner, ex = self._walk_to_the_fisherman(
            Reading(sell_dialogue=(580, 473)),
        )
        self.assertFalse(ex.hides_coordinate_panel)     # still walking
        ex.post_update(Directive("DRIVING"), Snap(5.0), (0.0, 0.0))
        self.assertTrue(ex.hides_coordinate_panel)      # at the panel

    def test_the_dock_does_not_claim_to_hide_the_panel(self):
        """Only the fisherman: the dock's UI leaves the F1 bubble alone."""
        runner, ex = self._start()
        ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        self.assertEqual(ex.phase, TaskExecutor.FISHING)
        self.assertFalse(ex.hides_coordinate_panel)

    def test_selling_clicks_sell_all_then_asks_the_book(self):
        verifier = Verifier([_pending(False)])
        runner, ex = self._start(
            readings=[
                Reading(bucket=(20, 20)),
                Reading(ui_present=False), Reading(ui_present=False),
                # No panel yet while the walk is driven: this test covers
                # arrival by the LEG. Arrival by the panel is FM-52's, below.
                Reading(sell_dialogue=None),
                Reading(sell_dialogue=(580, 473)),   # at the fisherman
                Reading(sell_dialogue=None),
                Reading(sell_dialogue=None),
            ],
            verifier=verifier,
        )
        ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(3.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(4.0), (0.0, 0.0))
        ex.post_update(Directive("DRIVING"), Snap(5.0), (0.0, 0.0))
        sell = ex.post_update(Directive("DONE"), Snap(10.0), (0.0, 0.0))
        self.assertEqual(sell.ui_action, fs.CLICK)
        self.assertEqual(sell.ui_point, (580, 473))
        self.assertEqual(sell.ui_label, fs.SELL_ALL)
        ex.post_update(Directive("DONE"), Snap(11.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(14.0), (0.0, 0.0))
        self.assertEqual(ex.phase, TaskExecutor.VERIFY)
        # The book says the card is gone -> the task is acked.
        ex.post_update(Directive("DONE"), Snap(15.0), (0.0, 0.0))
        self.assertIs(ex._done_with, ex.task)

    def test_a_book_that_still_lists_the_task_sends_it_back_to_the_dock(self):
        verifier = Verifier([_pending(True)])
        runner, ex = self._start(verifier=verifier)
        ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        ex._begin_selling("bucket full")            # skip the dock detail
        ex._sell = None
        ex._begin_verify(Snap(20.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(21.0), (0.0, 0.0))
        self.assertEqual(ex.phase, TaskExecutor.RUN)
        self.assertEqual(ex._loaded[-1].name, "fishing-dock-10")
        # ...and the lap counter is what bounds the loop.
        self.assertEqual(ex.fishing_rounds, 1)

    def test_the_lap_budget_parks_the_run_rather_than_looping_forever(self):
        verifier = Verifier([_pending(True)])
        runner, ex = self._start(verifier=verifier, max_fishing_rounds=1)
        ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        self.assertEqual(ex.fishing_rounds, 1)
        ex._begin_verify(Snap(20.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(21.0), (0.0, 0.0))
        self.assertFalse(ex.active)
        self.assertIn("fished 1 bucket", ex.failure_reason)

    # -- FM-54: a dock that will not fish is usually a bucket already full ---

    def _dock_that_never_fishes(self, extra=()):
        runner, ex = self._start(readings=[
            Reading(ui_present=False), Reading(ui_present=False), *extra,
        ])
        ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(60.0), (0.0, 0.0))
        return runner, ex

    def test_a_dock_that_never_shows_a_UI_sells_the_bucket_first(self):
        """A reset teleports a full bucket back to a dock that refuses it."""
        runner, ex = self._dock_that_never_fishes()
        self.assertEqual(ex.phase, TaskExecutor.SELLING)
        self.assertEqual(ex._loaded[-1].name, "fishing-fisherman-11")
        self.assertFalse(runner.reset_requests)

    def test_a_dock_that_still_will_not_fish_after_selling_escalates(self):
        """One trip per lap: the fix must not become its own loop."""
        runner, ex = self._start(readings=[Reading(ui_present=False)] * 3)
        ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        ex._dock_reentry_tried = True              # this lap already spent it
        tick = ex.post_update(Directive("DONE"), Snap(60.0), (0.0, 0.0))
        self.assertTrue(runner.reset_requests)
        self.assertIn("fishing stuck", runner.reset_requests[0])
        self.assertEqual(ex.phase, TaskExecutor.RUN)
        self.assertTrue(tick.handled)

    # -- FM-57: ...or a pod somebody else is standing on ----------------------

    def _dock_wait_from(self, arrive, at_timeout):
        """Arrive at ``arrive``, time the UI out while standing at
        ``at_timeout``.  The controls are off throughout, so any difference is
        movement the game imposed."""
        runner, ex = self._start(readings=[
            Reading(ui_present=False), Reading(ui_present=False),
        ])
        said = []
        ex.log = lambda msg, *a, **k: said.append(str(msg))
        ex.post_update(Directive("DONE"), Snap(1.0), arrive)
        ex.post_update(Directive("DONE"), Snap(60.0), at_timeout)
        return runner, ex, said

    def test_being_pushed_off_the_pod_is_not_standing_on_it_already(self):
        """The toon cannot move itself here, so it was moved.

        Live 2026-08-04: arrived 0.694 units off the node, ejected to 2.892 in
        a single 16 ms tick by another player on the one graphed pod, and the
        give-up blamed the toon for standing on a dock it had been shoved off.

        And it must ACT on that, which it did not until FM-60: it named the
        occupied pod and then took the step-off-and-back-on cure anyway, which
        cannot free a spot somebody else is standing on.  A displaced toon now
        goes round the reset -- the only thing here that spends the time the
        other player needs to wander off -- rather than to the fisherman.
        """
        runner, ex, said = self._dock_wait_from((0.0, 0.0), (3.0, 0.0))
        self.assertTrue(any("pushed off the spot" in m for m in said), said)
        self.assertEqual(ex.phase, TaskExecutor.RUN)
        self.assertTrue(runner.reset_requests)
        self.assertIn("pod is occupied", runner.reset_requests[0])

    def test_a_dock_that_caught_nothing_does_not_wait_at_the_fisherman(self):
        """FM-60: an empty bucket buys the greeting line, never the panel.

        The walk is still made -- it is FM-54's step-off-and-back-on, the only
        way to re-ask a dock the toon is standing on for a UI -- but there is
        no `SellStop`, so nothing waits out `appear_timeout_s` and nothing
        escalates into a reset for a sale that was never going to happen.
        Arriving goes straight back to the dock.
        """
        _runner, ex, said = self._dock_wait_from((0.0, 0.0), (0.0, 0.0))
        self.assertEqual(ex.phase, TaskExecutor.SELLING)
        self.assertIsNone(ex._sell)
        self.assertTrue(any("nothing in the bucket" in m for m in said), said)
        ex.post_update(Directive("DONE"), Snap(61.0), (0.0, 0.0))
        self.assertEqual(ex.phase, TaskExecutor.RUN)
        self.assertEqual(ex._loaded[-1].name, "fishing-dock-10")

    def test_a_bucket_that_read_above_zero_is_still_sold(self):
        """The other half: only a POSITIVE reading may say "empty".

        An unread counter is not evidence of an empty bucket, and the counter
        the trip is decided on is a high-water mark -- the readings that end a
        bucket are taken while the UI is going away and often read 0/20.
        """
        runner, ex = self._start(readings=[
            Reading(bucket=(7, 20)),
            Reading(ui_present=False), Reading(ui_present=False),
        ])
        ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(3.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(64.0), (0.0, 0.0))
        self.assertEqual(ex.phase, TaskExecutor.SELLING)
        self.assertIsNotNone(ex._sell)

    def test_a_toon_that_never_moved_still_reads_as_FM_54(self):
        """The original diagnosis has to survive: same symptom, other cause."""
        _runner, ex, said = self._dock_wait_from((0.0, 0.0), (0.0, 0.0))
        self.assertEqual(ex.phase, TaskExecutor.SELLING)
        self.assertTrue(any("stepping off it" in m for m in said), said)
        self.assertFalse(any("pushed off the spot" in m for m in said), said)

    def test_an_unreadable_position_makes_no_claim_either_way(self):
        """`_xy` failing must not invent a displacement."""
        _runner, ex, said = self._dock_wait_from(None, None)
        self.assertEqual(ex.phase, TaskExecutor.SELLING)
        self.assertFalse(any("pushed off the spot" in m for m in said), said)

    def test_a_bucket_that_went_wrong_halfway_still_escalates_at_once(self):
        """`never_fished` is the discriminator -- not every give-up sells.

        This one FISHES first and then goes quiet, which is a broken dock
        rather than a full bucket, and selling would not touch it.
        """
        runner, ex = self._start(readings=[
            Reading(),                          # UI up: fishing starts
            *[Reading(cast_center=None)] * 3,   # ...then nothing to do
        ])
        ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(2.0), (0.0, 0.0))
        ex.post_update(Directive("DONE"), Snap(400.0), (0.0, 0.0))
        self.assertTrue(ex._fishing is None or not ex._fishing.never_fished)
        self.assertTrue(runner.reset_requests)
        self.assertNotEqual(ex.phase, TaskExecutor.SELLING)

    def test_a_reset_mid_bucket_tears_the_trip_down(self):
        runner, ex = self._start(readings=[Reading()])
        ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        ex.post_update(Directive("RESET"), Snap(2.0), (0.0, 0.0))
        self.assertIsNone(ex._fishing)
        self.assertEqual(ex.phase, TaskExecutor.RUN)

    def test_no_fishing_reader_does_not_hang_on_the_dock(self):
        """Every reading is None, which is "I did not look" -- forever.

        The give-up that catches it is the UI timeout, and it must still fire:
        an unreadable dock is exactly the shape a missing `fishing_vision` has.
        """
        runner, ex = self._start()          # the script is empty -> all None
        ex.post_update(Directive("DONE"), Snap(1.0), (0.0, 0.0))
        for now in (5.0, 30.0, 120.0):
            ex.post_update(Directive("DONE"), Snap(now), (0.0, 0.0))
        # Nothing has escalated -- None is not evidence -- but nothing has
        # clicked either, and the phase is honest about where it is.
        self.assertEqual(ex.phase, TaskExecutor.FISHING)
        self.assertIn("waiting for the fishing UI", ex.phase_text)


# --- the click layer -------------------------------------------------------

class FishingActionsTests(unittest.TestCase):
    """The drag, which is the only genuinely new gesture in the bot.

    Everything is injected, so this runs with no pyautogui and no game -- the
    same seam `combat_actions` and `indoor_ui_actions` are tested through.
    """

    def _actions(self, **kwargs):
        from ttbot.fishing import fishing_actions
        self.moves: list = []
        self.buttons: list = []
        self.clicks: list = []
        kwargs.setdefault("offset", (100, 50))
        kwargs.setdefault("sleep_fn", lambda s: None)
        kwargs.setdefault("log", lambda *a: None)
        return fishing_actions.FishingActions(
            move_fn=lambda x, y: self.moves.append((x, y)),
            mouse_down_fn=lambda: self.buttons.append("down"),
            mouse_up_fn=lambda: self.buttons.append("up"),
            click_fn=lambda x, y: self.clicks.append((x, y)),
            **kwargs,
        )

    def test_a_cast_is_a_staged_drag_in_screen_coordinates(self):
        actions = self._actions(drag_steps=4)
        actions.cast_drag((400, 445), (400, 690))
        self.assertEqual(self.buttons, ["down", "up"])
        # Press at the frame point + the capture offset...
        self.assertEqual(self.moves[0], (500, 495))
        # ...intermediate moves so the client sees a PULL, not a teleport...
        self.assertGreaterEqual(len(self.moves), 6)
        # ...release at the far end...
        self.assertEqual(self.moves[4], (500, 740))
        # ...and the pointer parked off the Cast button afterwards (FM-46).
        self.assertNotEqual(self.moves[-1], (500, 740))

    def test_the_button_goes_down_before_the_pull_and_up_after_it(self):
        actions = self._actions(drag_steps=3)
        order: list = []
        actions._move_fn = lambda x, y: order.append("move")
        actions._mouse_down_fn = lambda: order.append("down")
        actions._mouse_up_fn = lambda: order.append("up")
        actions.cast_drag((10, 10), (20, 20))
        self.assertEqual(order[0], "move")
        self.assertEqual(order[1], "down")
        self.assertEqual(order.index("up"), len(order) - 2)
        self.assertEqual(order[-1], "move")     # the park

    def test_a_click_parks_the_pointer_too(self):
        actions = self._actions()
        actions.click_point((400, 265), "catch card")
        self.assertEqual(self.clicks, [(500, 315)])
        self.assertTrue(self.moves)             # parked afterwards

    def test_dry_run_touches_nothing(self):
        actions = self._actions(dry_run=True)
        actions.cast_drag((400, 445), (400, 690))
        actions.click_point((400, 265), "catch card")
        self.assertEqual((self.moves, self.buttons, self.clicks), ([], [], []))

    def test_the_session_relays_a_cast_and_a_click(self):
        from ttbot.fishing import fishing_actions
        actions = self._actions()
        session = fishing_actions.FishingUiSession(
            actions, vision=object(), log=lambda *a: None)
        line = session.perform(fs.CAST, (400, 445), (400, 690))
        self.assertIn("cast", line)
        self.assertEqual(self.buttons, ["down", "up"])
        line = session.perform(fs.CLICK, (750, 566), None, fs.EXIT_FISHING)
        self.assertIn(fs.EXIT_FISHING, line)
        # A cast with only one point is refused rather than half-made.
        self.assertIn("no drag", session.perform(fs.CAST, (1, 1), None))

    def test_a_cast_is_written_down_as_it_goes_out(self):
        """`fishing_cast` is the only record of what a drag actually was.

        It emits through a swallow, so a failure inside it is invisible: the
        gain was read with a bare ``__import__("fishing_aim")``, which became
        an ImportError the day the modules moved into packages, and every
        recorded fishing session since has 0 cast rows -- the telemetry the
        aim calibration is fitted on.  Assert the event goes out AND carries
        the drag, or the next such regression is silent too.
        """
        from ttbot.fishing import fishing_actions
        from ttbot.mission import street_runtime

        events: list = []
        original = street_runtime.emit_event
        street_runtime.emit_event = lambda kind, data=None: events.append(
            (kind, data))
        try:
            session = fishing_actions.FishingUiSession(
                self._actions(), vision=object(), log=lambda *a: None)
            session.perform(fs.CAST, (400, 445), (400, 690))
        finally:
            street_runtime.emit_event = original

        casts = [d for kind, d in events if kind == "fishing_cast"]
        self.assertEqual(len(casts), 1)
        self.assertEqual(casts[0]["press"], [400, 445])
        self.assertEqual(casts[0]["release"], [400, 690])
        self.assertIsNotNone(casts[0]["predicted_landing"])

    def test_the_read_is_throttled_and_a_skipped_tick_returns_none(self):
        from ttbot.fishing import fishing_actions
        clock = [0.0]
        reads: list = []

        class Vision:
            @staticmethod
            def read_fishing(frame):
                reads.append(frame)
                return Reading()

        session = fishing_actions.FishingUiSession(
            self._actions(), vision=Vision(), scan_interval_s=1.0,
            time_fn=lambda: clock[0], log=lambda *a: None)
        self.assertIsNotNone(session.read("frame-a"))
        clock[0] = 0.5
        self.assertIsNone(session.read("frame-b"))     # "I did not look"
        clock[0] = 1.5
        self.assertIsNotNone(session.read("frame-c"))
        self.assertEqual(reads, ["frame-a", "frame-c"])
        self.assertIsNone(session.read(None))


def _pending(still_there):
    from ttbot.tasks.task_executor import ProgressReading

    return ProgressReading(progress=None, pending=still_there)


if __name__ == "__main__":       # pragma: no cover
    unittest.main()
