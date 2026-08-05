"""Goldens for task_resolver: VISIT->door, DEFEAT_COG->street, unresolvable."""

from __future__ import annotations

import functools
import unittest
from pathlib import Path

from ttbot.tasks import task_resolver as tres
from ttbot.tasks.task_reader import Location, Task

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


if __name__ == "__main__":
    unittest.main()

