"""Goldens for task_resolver: VISIT->door, DEFEAT_COG->street, unresolvable."""

from __future__ import annotations

import functools
import os
import unittest
from pathlib import Path

from ttbot.tasks import task_resolver as tres
from ttbot.tasks.task_reader import Location, Task
from ttbot.tasks import task_vocab

# Frozen snapshot of graphs.json (loopylane/altoavenue/seaweedstreet + the
# labelled TTC playground). The live graphs.json is the user's working data --
# streets get graphed and rebuilt in Graph Studio all the time, and these
# goldens encode WHICH streets exist (e.g. "Silly Street is not graphed"), so
# they must resolve against this fixture, never the live file.
_FIXTURE = Path(__file__).with_name("test_fixtures") / (
    "graphs_resolver_fixture.json"
)
# The extracted world is a second source of door names and the goldens below
# are about the GRAPH's, so the default resolve points at a directory that does
# not exist -- i.e. "no zone has been extracted".  Without this the live
# data/world/ leaks in and "Silly Street is not graphed" stops being true, for
# exactly the reason the graphs fixture exists.
_NO_WORLD = _FIXTURE.parent / "world_none"
# A hand-cut slice of the real extraction, for the tests that ARE about it.
_WORLD = _FIXTURE.parent / "world"
_resolve = functools.partial(tres.resolve, graphs_path=_FIXTURE,
                             world_dir=_NO_WORLD)
_resolve_with_world = functools.partial(tres.resolve, graphs_path=_FIXTURE,
                                        world_dir=_WORLD)


class TestResolveVisit(unittest.TestCase):
    def test_visit_building_resolves_to_real_door(self):
        task = Task(kind="VISIT", npc="Flippy",
                    location=Location(street="Loopy Lane",
                                      building="Jest for Laughs"))
        dest = _resolve(task)
        self.assertTrue(dest.resolvable)
        self.assertEqual(dest.target_kind, tres.DOOR)
        self.assertEqual(dest.street, "loopylane")
        self.assertEqual(dest.building, "Jest for Laughs")
        self.assertEqual(dest.door_node, 28)
        self.assertIn("Jest for Laughs", dest.describe())

    def test_visit_no_street_searches_all_graphs(self):
        task = Task(kind="VISIT", location=Location(building="Gag Shop"))
        dest = _resolve(task)
        self.assertTrue(dest.resolvable)
        self.assertEqual(dest.street, "ttc")
        self.assertEqual(dest.door_node, 20)

    def test_visit_fuzzy_tolerates_ocr_noise(self):
        task = Task(kind="VISIT",
                    location=Location(street="Loopy Lane",
                                      building="Jest for Laughz"))
        dest = _resolve(task)
        self.assertTrue(dest.resolvable)
        self.assertEqual(dest.building, "Jest for Laughs")

    def test_visit_ungraphed_street_unresolvable(self):
        task = Task(kind="VISIT",
                    location=Location(street="Silly Street",
                                      building="Somewhere"))
        dest = _resolve(task)
        self.assertFalse(dest.resolvable)
        self.assertIn("not graphed", dest.reason)

    def test_visit_missing_building(self):
        task = Task(kind="VISIT", location=Location(street="Loopy Lane"))
        dest = _resolve(task)
        self.assertFalse(dest.resolvable)


class TestDoorLookupCaching(unittest.TestCase):
    """The door tables are read once, and re-read when graphs.json changes.

    Nothing here is extraction -- that is offline, in ``tools/`` -- but a
    search with no street pinned asks every zone, and re-parsing the whole
    15-graph graphs.json once per zone cost 15 ms of every resolve.
    """

    def test_graphs_json_is_parsed_once_per_search(self):
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "graphs.json")
            shutil.copy(_FIXTURE, path)
            calls = []
            real = tres._graph_doors.__globals__["_PLACEHOLDER"]
            self.assertIsNotNone(real)  # module wiring sanity

            from ttbot.navigation import graph_io
            original = graph_io.load_graph

            def counting(p, name):
                calls.append(name)
                return original(p, name)

            graph_io.load_graph = counting
            try:
                tres._GRAPH_DOOR_CACHE.clear()
                tres._graph_doors(path, "loopylane")
                tres._graph_doors(path, "loopylane")
                tres._graph_doors(path, "loopylane")
                self.assertEqual(calls, ["loopylane"])

                # ... and a Graph Studio rewrite mid-run is picked up: the
                # cache is keyed on the file's mtime, not just its path.
                os.utime(path, (0, 0))
                tres._graph_doors(path, "loopylane")
                self.assertEqual(calls, ["loopylane", "loopylane"])
            finally:
                graph_io.load_graph = original
                tres._GRAPH_DOOR_CACHE.clear()

    def test_a_missing_graphs_file_is_empty_rather_than_fatal(self):
        self.assertEqual(tres._graph_doors(Path("no_such_graphs.json"), "ttc"), [])


class TestResolveVisitFromExtractedWorld(unittest.TestCase):
    """Door NAMES come from data/world/*.json, positions from either source."""

    def test_playground_door_the_graph_never_had(self):
        # The Toontown Central hand graph has two door nodes; the extraction
        # names nine. A card for the Library used to resolve to nothing at all.
        task = Task(kind="VISIT", npc="Librarian Larry",
                    location=Location(building="Toontown Library",
                                      playground="Toontown Central"))
        dest = _resolve_with_world(task)
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.street, "ttc")
        self.assertEqual(dest.building, "Toontown Library")
        # No graph node exists for it -- the leg is driven to the approach.
        self.assertIsNone(dest.door_node)
        self.assertEqual(dest.door_point, (60.69, -29.18))

    def test_extracted_name_beats_the_graphs_typo_and_keeps_its_node(self):
        # The graph calls it "Shortle Cafe" 1.5 units away. The card says what
        # the GAME says, so the extracted name must be the one matched -- and
        # the graph node must still be adopted, or the indoor pipeline and the
        # door guard lose their handle on the door.
        task = Task(kind="VISIT",
                    location=Location(street="Loopy Lane",
                                      building="Chortle Cafe"))
        dest = _resolve_with_world(task)
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.building, "Chortle Cafe")
        self.assertEqual(dest.door_node, 36)
        self.assertEqual(dest.door_point, (-377.0, -47.5))

    def test_a_node_goes_to_the_nearest_door_not_the_first_one(self):
        """Toontown Central's Toon HQ has two doors 19 units apart.

        Pairing door-by-door in file order let the first one claim the graph
        node that the second sits 1.5 units from, which put the Toon HQ leg --
        every finished task's last drive -- 19 units off the door the graph
        recorded.
        """
        cands = tres._door_candidates(_FIXTURE, "ttc", _WORLD)
        hq = [c for c in cands if c.name == "Toon HQ"]
        self.assertEqual(len(hq), 2)
        # Node 21 is at (22.8, 20.8): 1.8 units from the second door and 21.4
        # from the first, which is listed FIRST in the file.
        self.assertEqual([c.point for c in hq if c.node == 21], [(21.81, 22.03)])
        self.assertEqual([c.node for c in hq if c.point == (40.2, 40.42)], [None])

    def test_the_toon_hq_turn_in_uses_that_door(self):
        task = Task(kind="COMPLETE", location=Location(toon_hq=True))
        dest = _resolve_with_world(task)
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.door_node, 21)
        self.assertEqual(dest.door_point, (21.81, 22.03))

    def test_graph_only_door_still_resolves(self):
        # Most of Loopy Lane is in both sources; a door only the graph knows
        # (the extraction fixture holds two) must be unaffected.
        task = Task(kind="VISIT",
                    location=Location(street="Loopy Lane",
                                      building="Visible Ink"))
        dest = _resolve_with_world(task)
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.building, "Visible Ink")
        self.assertEqual(dest.door_node, 23)
        self.assertIsNone(dest.door_point)


class TestResolveCog(unittest.TestCase):
    def test_lawbot_defeat_routes_to_loopy_lane(self):
        task = Task(kind="DEFEAT_COG", cog="Bloodsucker", count=6)
        dest = _resolve(task)
        self.assertTrue(dest.resolvable)
        self.assertEqual(dest.target_kind, tres.COG)
        self.assertEqual(dest.street, "loopylane")
        self.assertEqual(dest.playground, "Toontown Central")
        self.assertIsNotNone(dest.cog_spec)
        self.assertEqual(dest.cog_spec.dept, "Lawbot")
        self.assertEqual(dest.cog_spec.count, 6)
        self.assertEqual(dest.cog_spec.name, "Bloodsucker")

    def test_sellbot_defeat_best_street_ungraphed(self):
        # Sellbot is densest on Punchline Place (40%), which is not graphed.
        task = Task(kind="DEFEAT_COG", cog="Cold Caller", count=4)
        dest = _resolve(task)
        self.assertFalse(dest.resolvable)
        self.assertEqual(dest.street, "punchlineplace")
        self.assertIn("not graphed", dest.reason)

    def test_pinned_street_is_honored(self):
        task = Task(kind="DEFEAT_COG", cog="Flunky", count=3,
                    location=Location(street="Loopy Lane"))
        dest = _resolve(task)
        self.assertTrue(dest.resolvable)
        self.assertEqual(dest.street, "loopylane")
        self.assertEqual(dest.cog_spec.dept, "Bossbot")

    def test_recover_resolves_like_defeat(self):
        task = Task(kind="RECOVER", cog="Legal Eagle", item="Legal Docs",
                    count=2)
        dest = _resolve(task)
        self.assertTrue(dest.resolvable)
        self.assertEqual(dest.street, "loopylane")
        self.assertEqual(dest.cog_spec.dept, "Lawbot")

    def test_generic_cogs_pick_graphed_street(self):
        task = Task(kind="DEFEAT_COG", cog="Cogs", min_level=5, count=10)
        dest = _resolve(task)
        self.assertTrue(dest.resolvable)
        # A graphed street in the toon's own hood. Which of the three it is
        # has never mattered -- a generic hunt has no share to rank on -- and
        # since the suit table covers all seventeen streets it is decided by
        # zone order rather than by the old file's key order.
        self.assertIn(dest.street_name,
                      task_vocab.STREETS["Toontown Central"])
        self.assertIn(dest.street,
                      tres._available_graphs(Path(tres.GRAPHS_JSON)))
        self.assertEqual(dest.cog_spec.min_level, 5)

    def test_progress_supplies_count(self):
        task = Task(kind="DEFEAT_COG", cog="Bloodsucker", progress=(1, 8))
        dest = _resolve(task)
        self.assertEqual(dest.cog_spec.count, 8)


class TestResolveComplete(unittest.TestCase):
    """A finished task still has somewhere to go: the turn-in."""

    def test_toon_hq_card_resolves_to_the_playground_hq_door(self):
        task = Task(kind="COMPLETE", npc="HQ Officer",
                    summary="2 Short Changes",
                    location=Location(toon_hq=True, any_street=True,
                                      any_neighborhood=True))
        dest = _resolve(task)
        self.assertTrue(dest.resolvable)
        self.assertEqual(dest.target_kind, tres.DOOR)
        self.assertEqual(dest.street, "ttc")
        self.assertEqual(dest.building, "Toon HQ")
        self.assertEqual(dest.door_node, 21)
        self.assertIn("Toon HQ", dest.describe())

    def test_a_named_building_turn_in_resolves_like_a_visit(self):
        task = Task(kind="COMPLETE", npc="Flippy",
                    location=Location(street="Loopy Lane",
                                      building="Jest for Laughs"))
        dest = _resolve(task)
        self.assertTrue(dest.resolvable)
        self.assertEqual(dest.target_kind, tres.DOOR)
        self.assertEqual(dest.door_node, 28)
        self.assertIn("turn the finished task in", dest.reason)

    def test_an_unmatched_building_falls_back_to_the_hq_the_card_also_names(self):
        """A misread building must not cost a card its HQ Officer."""
        task = Task(kind="COMPLETE", npc="HQ Officer",
                    location=Location(building="Jsst fer Laffs",
                                      toon_hq=True, any_street=True))
        dest = _resolve(task)
        self.assertTrue(dest.resolvable)
        self.assertEqual(dest.building, "Toon HQ")

    def test_an_unmatched_building_with_no_hq_still_says_why(self):
        task = Task(kind="COMPLETE", npc="Flippy",
                    location=Location(street="Loopy Lane",
                                      building="No Such Shop Anywhere"))
        dest = _resolve(task)
        self.assertFalse(dest.resolvable)
        self.assertIn("not found", dest.reason)

    def test_a_card_naming_nowhere_is_still_unresolvable(self):
        dest = _resolve(Task(kind="COMPLETE"))
        self.assertFalse(dest.resolvable)
        self.assertEqual(dest.target_kind, tres.NONE)
        self.assertIn("nowhere", dest.reason)


class TestResolveOther(unittest.TestCase):
    def test_defeat_building_unsupported(self):
        dest = _resolve(Task(kind="DEFEAT_BUILDING", stories=5,
                                 supported=False))
        self.assertFalse(dest.resolvable)
        self.assertIn("not supported", dest.reason)


class TestCogSpecDescribe(unittest.TestCase):
    def test_describe_includes_count_and_dept(self):
        spec = tres.CogSpec(name="Bloodsucker", dept="Lawbot", count=6)
        text = spec.describe()
        self.assertIn("6x", text)
        self.assertIn("Bloodsucker", text)
        self.assertIn("Lawbot", text)


class TestHomingSpec(unittest.TestCase):
    """FM-14: the card's word vs the word a nametag classifier returns."""

    def test_generic_words_become_any(self):
        for word in ("Cogs", "Skelecogs", "Version 2.0 Cogs"):
            self.assertEqual(tres.homing_spec(word), (tres.HOME_ANY, ()))

    def test_nothing_becomes_any(self):
        self.assertEqual(tres.homing_spec(None), (tres.HOME_ANY, ()))
        self.assertEqual(tres.homing_spec(""), (tres.HOME_ANY, ()))

    def test_unknown_word_degrades_to_any_rather_than_never_matching(self):
        # A misread card must not silently disable the hunt.
        self.assertEqual(tres.homing_spec("Blooodsuker"), (tres.HOME_ANY, ()))

    def test_specific_cog_passes_through(self):
        self.assertEqual(tres.homing_spec("Bloodsucker"), ("Bloodsucker", ()))

    def test_plurals_are_canonicalized(self):
        self.assertEqual(tres.homing_spec("Bloodsuckers")[0], "Bloodsucker")
        self.assertEqual(tres.homing_spec("Flunkies")[0], "Flunky")   # irregular

    def test_department_expands_to_its_eight_cogs(self):
        label, names = tres.homing_spec("Lawbots")
        self.assertEqual(label, "Lawbot")
        self.assertEqual(len(names), 8)
        self.assertIn("Bloodsucker", names)
        self.assertNotIn("Flunky", names)
        self.assertEqual(tres.homing_spec("Lawbot"), (label, names))

    def test_generic_word_plus_dept_expands(self):
        label, names = tres.homing_spec("Cogs", "Sellbot")
        self.assertEqual(label, "Sellbot")
        self.assertIn("Cold Caller", names)

    def test_dept_never_widens_a_specific_cog(self):
        # The resolver sets dept for a named cog too -- widening on it would
        # turn "defeat 6 Bloodsuckers" into "defeat 6 Lawbots".
        self.assertEqual(
            tres.homing_spec("Bloodsucker", "Lawbot"), ("Bloodsucker", ())
        )

    def test_every_department_resolves(self):
        for dept in ("Sellbot", "Cashbot", "Lawbot", "Bossbot"):
            label, names = tres.homing_spec(dept)
            self.assertEqual(label, dept)
            self.assertEqual(len(names), 8)

    def test_the_names_it_emits_are_what_a_classifier_can_return(self):
        # The whole point: every allow-listed name must be a real cog name.
        from ttbot.tasks.task_vocab import COG_NAMES

        for dept in ("Sellbot", "Cashbot", "Lawbot", "Bossbot"):
            for name in tres.homing_spec(dept)[1]:
                self.assertIn(name, COG_NAMES)


class ThePlaygroundIsAPinNotAHint(unittest.TestCase):
    """A card naming a playground must resolve THAT playground's building.

    Against the LIVE extraction, not the fixture slice, because the whole
    failure is that the seven real playgrounds ship the same building names: a
    Pet Shop, a Gag Shop and a Clothing Shop exist in every one at fuzzy 100,
    so a slice with one playground in it can neither reproduce the bug nor
    prove the fix.

    Live 2026-08-09, four Donald's Dock runs.  A card for a building in a
    playground puts the bare word "Playground" in its STREET slot and the
    playground's name on the line below, so it pins ``location.playground``
    and no street -- and ``_resolve_visit`` searched every zone it knew and
    broke ties toward a GRAPHED one, which is Toontown Central.  Donald's
    Dock's Pet Shop resolved to Toontown Central's door at (-117.54, 68.43).
    """

    def _visit(self, building: str, playground: str):
        return tres.resolve(
            Task(kind="VISIT",
                 location=Location(building=building, playground=playground)))

    def test_donalds_dock_pet_shop_is_not_toontown_centrals(self):
        dest = self._visit("Pet Shop", "Donald's Dock")
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.street, "donaldsdock")

    def test_every_playground_resolves_its_own_shared_buildings(self):
        # The buildings sharing a name across playgrounds are exactly the ones
        # the unpinned search could not tell apart.
        for key, display in tres.PLAYGROUND_GRAPH_NAMES.items():
            for building in ("Pet Shop", "Gag Shop", "Clothing Shop"):
                dest = self._visit(building, display)
                if not dest.resolvable:
                    continue  # not every hub ships all three
                self.assertEqual(
                    dest.street, key,
                    f"{building} in {display!r} resolved to {dest.street!r}")

    def test_a_building_the_named_playground_lacks_is_REFUSED(self):
        # Not silently answered from another hood, which is the bug.
        dest = self._visit("Toontown Library", "Donald's Dock")
        self.assertFalse(dest.resolvable)

    def test_an_unknown_playground_does_not_search_everything_instead(self):
        dest = self._visit("Pet Shop", "Nowhere Gardens")
        self.assertFalse(dest.resolvable)
        self.assertIn("Nowhere Gardens", dest.reason)

    def test_a_street_pinned_card_is_untouched(self):
        # The street branch runs first and must keep answering exactly as it
        # did -- the path every graphed VISIT has always taken.
        dest = tres.resolve(
            Task(kind="VISIT",
                 location=Location(building="Cast Iron Kites",
                                   street="Loopy Lane",
                                   playground="Toontown Central")))
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.street, "loopylane")

    def test_the_key_lookup_tolerates_hand_typed_capitals(self):
        self.assertEqual(tres._playground_key("donald's dock"), "donaldsdock")
        self.assertEqual(tres._playground_key("Donald's Dock"), "donaldsdock")
        self.assertIsNone(tres._playground_key(""))
        self.assertIsNone(tres._playground_key(None))


if __name__ == "__main__":
    unittest.main()

