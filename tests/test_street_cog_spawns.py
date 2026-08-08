"""The suit splits, derived from the game rather than collected by hand.

The file this covers is committed data; the tool that writes it needs the
network.  So the tests are about the SHAPE of what landed and about the one
claim that makes the derivation trustworthy -- that it reproduces the three
hand-collected Toontown Central rows exactly.
"""

import json
import unittest
from pathlib import Path

from ttbot import world_index as wi
from ttbot.paths import SPAWNS_JSON
from ttbot.tasks import task_resolver as tr
from ttbot.tasks import task_vocab as vocab

DEPARTMENTS = ("Bossbot", "Lawbot", "Cashbot", "Sellbot")


def _spawns():
    return json.loads(Path(SPAWNS_JSON).read_text(encoding="utf-8"))


class ShippedTableTests(unittest.TestCase):
    def setUp(self):
        self.data = _spawns()
        self.streets = self.data["streets"]

    def test_every_street_in_the_game_is_covered(self):
        self.assertEqual(sorted(self.streets), sorted(vocab.ALL_STREETS))

    def test_the_toontown_central_rows_are_the_hand_collected_ones(self):
        """What makes the other fourteen trustworthy.

        These three were read off the Toontown Rewritten wiki on 2026-07-24,
        before anyone looked at ``SuitHoodInfo``; the derived table reproduces
        them to the percent.  A department-order slip would swap Bossbot and
        Sellbot and show up here first.
        """
        self.assertEqual(
            self.streets["Silly Street"]["suit_split"],
            {"Bossbot": 25, "Lawbot": 25, "Cashbot": 25, "Sellbot": 25})
        self.assertEqual(
            self.streets["Loopy Lane"]["suit_split"],
            {"Bossbot": 10, "Lawbot": 70, "Cashbot": 10, "Sellbot": 10})
        self.assertEqual(
            self.streets["Punchline Place"]["suit_split"],
            {"Bossbot": 10, "Lawbot": 10, "Cashbot": 40, "Sellbot": 40})
        for street in ("Silly Street", "Loopy Lane", "Punchline Place"):
            self.assertEqual(self.streets[street]["level_range"], [1, 3])

    def test_every_split_names_all_four_departments_and_sums_to_100(self):
        for name, row in self.streets.items():
            split = row["suit_split"]
            self.assertEqual(sorted(split), sorted(DEPARTMENTS), name)
            self.assertEqual(sum(split.values()), 100, name)

    def test_every_level_band_is_ordered_and_in_range(self):
        for name, row in self.streets.items():
            low, high = row["level_range"]
            self.assertLessEqual(low, high, name)
            self.assertGreaterEqual(low, 1, name)
            self.assertLessEqual(high, 12, name)

    def test_the_toontown_central_streets_are_the_gentlest(self):
        """Which is why the street choice is pinned to the toon's own hood."""
        for name, row in self.streets.items():
            if name in vocab.STREETS["Toontown Central"]:
                continue
            self.assertGreater(row["level_range"][0], 1, name)

    def test_each_street_is_keyed_to_a_zone_the_world_knows(self):
        zones = {z.zone for z in wi.zones().values()}
        for name, row in self.streets.items():
            self.assertIn(row["zone"], zones, name)
            self.assertEqual(tr.graph_key(name),
                             next(k for k, z in wi.zones().items()
                                  if z.zone == row["zone"]), name)


class StreetChoiceTests(unittest.TestCase):
    """``_best_street_for_dept`` with seventeen streets to choose from."""

    def setUp(self):
        self.spawns = _spawns()
        self.available = tr._available_graphs(Path(tr.GRAPHS_JSON))

    def _pick(self, dept, home=None):
        return tr._best_street_for_dept(
            dept, self.spawns, self.available, home=home)[0]

    def test_the_toons_own_hood_outranks_the_share(self):
        """Barnacle Boulevard is 90% Bossbot at levels 2-4 and Walrus Way is
        90% at 5-7; a Toontown Central toon is sent to Silly Street's 25%."""
        self.assertEqual(self._pick("Bossbot"), "Barnacle Boulevard")
        self.assertEqual(self._pick("Bossbot", home="ttc"), "Silly Street")

    def test_within_the_hood_the_share_still_decides(self):
        self.assertEqual(self._pick("Lawbot", home="ttc"), "Loopy Lane")
        self.assertEqual(self._pick("Cashbot", home="ttc"), "Punchline Place")

    def test_a_generic_hunt_stays_at_home_and_graphed(self):
        chosen = self._pick(None, home="ttc")
        self.assertIn(chosen, vocab.STREETS["Toontown Central"])
        self.assertIn(tr.graph_key(chosen), self.available)

    def test_an_unknown_home_falls_back_to_the_old_rule(self):
        self.assertEqual(self._pick("Lawbot"), "Polar Place")

    def test_no_data_refuses_rather_than_guessing(self):
        street, note = tr._best_street_for_dept(
            "Lawbot", {"streets": {}}, self.available)
        self.assertIsNone(street)
        self.assertIn("no suit-split data", note)


if __name__ == "__main__":
    unittest.main()
