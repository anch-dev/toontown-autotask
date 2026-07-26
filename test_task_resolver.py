"""Goldens for task_resolver: VISIT->door, DEFEAT_COG->street, unresolvable."""

from __future__ import annotations

import functools
import unittest
from pathlib import Path

import task_resolver as tres
from task_reader import Location, Task

# Frozen snapshot of graphs.json (loopylane/altoavenue/seaweedstreet + the
# labelled TTC playground). The live graphs.json is the user's working data --
# streets get graphed and rebuilt in Graph Studio all the time, and these
# goldens encode WHICH streets exist (e.g. "Silly Street is not graphed"), so
# they must resolve against this fixture, never the live file.
_FIXTURE = Path(__file__).with_name("test_fixtures") / (
    "graphs_resolver_fixture.json"
)
_resolve = functools.partial(tres.resolve, graphs_path=_FIXTURE)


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
        self.assertIn(dest.street, {"loopylane"})
        self.assertEqual(dest.cog_spec.min_level, 5)

    def test_progress_supplies_count(self):
        task = Task(kind="DEFEAT_COG", cog="Bloodsucker", progress=(1, 8))
        dest = _resolve(task)
        self.assertEqual(dest.cog_spec.count, 8)


class TestResolveOther(unittest.TestCase):
    def test_complete_is_none(self):
        dest = _resolve(Task(kind="COMPLETE"))
        self.assertFalse(dest.resolvable)
        self.assertEqual(dest.target_kind, tres.NONE)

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


if __name__ == "__main__":
    unittest.main()

