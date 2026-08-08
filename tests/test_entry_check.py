"""Tests for :mod:`ttbot.mission.entry_check` -- what did the toon walk into?

Two halves.  The first is the rule itself, on hand-built tables.  The second
is the REGRESSION SET: the exact poses the live runs crossed at, against the
real ``data/world`` tables, because the whole point of this module is that a
distance answers a question the leg's flags were guessing at.  Those cases are
named after the recordings they came out of; if one of them ever flips, a
mistake the user reported has come back.
"""

from __future__ import annotations

import unittest

from ttbot.mission import entry_check as ec


def door(identity, point, name=None):
    return ec.Entrance(ec.DOOR, identity, point, name=name or identity)


def tunnel(dest, point):
    return ec.Entrance(ec.TUNNEL, f"->{dest}", point, name=dest, dest_key=dest)


class ClassifyTests(unittest.TestCase):
    TABLE = [
        door("gag shop", (0.0, 0.0)),
        door("pet shop", (40.0, 0.0)),
        tunnel("loopylane", (0.0, 60.0)),
    ]

    def test_standing_on_the_target_is_expected(self) -> None:
        crossing = ec.classify_crossing(
            (1.0, 1.0), self.TABLE, target_point=(0.0, 0.0)
        )
        self.assertEqual(crossing.verdict, ec.EXPECTED)
        self.assertEqual(crossing.entrance.identity, "gag shop")

    def test_standing_on_a_neighbour_is_wrong(self) -> None:
        crossing = ec.classify_crossing(
            (39.0, 1.0), self.TABLE, target_point=(0.0, 0.0)
        )
        self.assertEqual(crossing.verdict, ec.WRONG)
        self.assertEqual(crossing.entrance.identity, "pet shop")
        self.assertFalse(crossing.is_tunnel)

    def test_a_tunnel_crossed_by_accident_names_where_it_goes(self) -> None:
        crossing = ec.classify_crossing(
            (0.0, 59.0), self.TABLE, target_point=(0.0, 0.0)
        )
        self.assertEqual(crossing.verdict, ec.WRONG)
        self.assertTrue(crossing.is_tunnel)
        self.assertEqual(crossing.dest_key, "loopylane")

    def test_inside_the_margin_is_expected_not_wrong(self) -> None:
        # Half way between two doors: nothing may be concluded, and the
        # tie-break has to go to the leg, because refusing a real arrival
        # costs the task.
        crossing = ec.classify_crossing(
            (20.0, 0.0), self.TABLE, target_point=(0.0, 0.0)
        )
        self.assertEqual(crossing.verdict, ec.EXPECTED)

    def test_nothing_near_enough_is_unknown(self) -> None:
        crossing = ec.classify_crossing(
            (500.0, 500.0), self.TABLE, target_point=(0.0, 0.0)
        )
        self.assertEqual(crossing.verdict, ec.UNKNOWN)
        self.assertIsNone(crossing.entrance)

    def test_no_pose_and_no_table_are_both_unknown(self) -> None:
        self.assertEqual(
            ec.classify_crossing(None, self.TABLE, target_point=(0.0, 0.0)).verdict,
            ec.UNKNOWN,
        )
        self.assertEqual(
            ec.classify_crossing((0.0, 0.0), [], target_point=(0.0, 0.0)).verdict,
            ec.UNKNOWN,
        )

    def test_no_target_is_unknown_but_still_names_the_entrance(self) -> None:
        crossing = ec.classify_crossing((1.0, 1.0), self.TABLE)
        self.assertEqual(crossing.verdict, ec.UNKNOWN)
        self.assertEqual(crossing.entrance.identity, "gag shop")

    def test_a_waypoint_leg_calls_every_crossing_wrong(self) -> None:
        # Nothing was being entered, so the transition settles it -- but the
        # geometry still names WHAT, which is the difference between walking
        # back out of a shop and announcing a new zone.
        crossing = ec.classify_crossing(
            (1.0, 1.0), self.TABLE, target_point=(200.0, 200.0),
            expects_entry=False,
        )
        self.assertEqual(crossing.verdict, ec.WRONG)
        self.assertEqual(crossing.entrance.identity, "gag shop")

    def test_a_waypoint_leg_is_wrong_even_with_nothing_to_name(self) -> None:
        crossing = ec.classify_crossing(
            (500.0, 500.0), self.TABLE, expects_entry=False
        )
        self.assertEqual(crossing.verdict, ec.WRONG)
        self.assertIsNone(crossing.entrance)

    def test_two_doors_of_one_building_are_one_entrance(self) -> None:
        # Toontown Central's Toon HQ has two door origins 26 units apart and
        # both lead into Toon HQ. A point comparison calls half its own
        # arrivals a wrong door; an identity comparison does not.
        table = [
            door("toon hq", (40.2, 40.4), name="Toon HQ"),
            door("toon hq", (21.8, 22.0), name="Toon HQ"),
            door("library", (60.7, -29.2)),
        ]
        crossing = ec.classify_crossing(
            (21.8, 20.3), table, target_point=(40.2, 40.4)
        )
        self.assertEqual(crossing.verdict, ec.EXPECTED)

    def test_unnamed_doors_are_not_the_same_entrance(self) -> None:
        table = [door("#3", (0.0, 0.0), name=None),
                 door("#7", (40.0, 0.0), name=None)]
        crossing = ec.classify_crossing(
            (39.0, 0.0), table, target_point=(0.0, 0.0)
        )
        self.assertEqual(crossing.verdict, ec.WRONG)
        self.assertEqual(crossing.entrance.identity, "#7")


class TableTests(unittest.TestCase):
    def test_doors_and_tunnels_reads_a_world_document(self) -> None:
        rows = ec.doors_and_tunnels({
            "doors": [
                {"building": "Gag Shop", "approach": [1.0, 2.0]},
                {"building": None, "approach": [3.0, 4.0]},
                {"building": "No Approach"},
            ],
            "tunnels": [
                {"label": "loopylane", "dest_key": "loopylane",
                 "approach": [5.0, 6.0]},
            ],
        })
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0].identity, "gag shop")
        self.assertEqual(rows[1].identity, "#1")   # its own, not "nameless"
        self.assertTrue(rows[2].is_tunnel)
        self.assertEqual(rows[2].dest_key, "loopylane")

    def test_an_empty_document_yields_an_empty_table(self) -> None:
        self.assertEqual(ec.doors_and_tunnels({}), [])


class LiveRegressionTests(unittest.TestCase):
    """The real poses, against the real extracted tables.

    Every ``pos`` here is the last pose the F1 panel READ before a blackout in
    a recording on disk, and every expectation is what a human reading the
    frames says happened.
    """

    def _table(self, zone):
        from ttbot.tasks import task_resolver
        rows = task_resolver.world_entrances(zone)
        if not rows:
            self.skipTest(f"data/world/{zone}.json is not extracted here")
        return rows

    def _point(self, zone, name):
        for e in self._table(zone):
            if (e.name or "") == name:
                return e.point
        raise AssertionError(f"{name!r} is not an entrance of {zone}")

    def test_the_pet_shop_is_not_the_loopy_lane_tunnel(self) -> None:
        # recordings/20260808-014904-flight: the toon walked into Toontown
        # Central's Pet Shop while driving the ttc -> loopylane tunnel leg,
        # and the runner advanced the leg and planned the rest of the run in
        # Loopy Lane's coordinate frame.
        crossing = ec.classify_crossing(
            (-115.947, 68.729),
            self._table("ttc"),
            target_point=self._point("ttc", "loopylane"),
        )
        self.assertEqual(crossing.verdict, ec.WRONG)
        self.assertEqual(crossing.entrance.name, "Pet Shop")
        self.assertFalse(crossing.is_tunnel)

    def test_the_neighbours_door_is_not_the_visit(self) -> None:
        # recordings/20260808-015130-flight: entered an unnamed Loopy Lane
        # door 25 units short of Seltzer Bottles and Cans, twice, and the
        # visit walked to the wrong NPC.
        crossing = ec.classify_crossing(
            (-161.5, 67.0),
            self._table("loopylane"),
            target_point=self._point("loopylane", "Seltzer Bottles and Cans"),
        )
        self.assertEqual(crossing.verdict, ec.WRONG)
        self.assertIsNone(crossing.entrance.name)

    def test_toon_hq_is_not_cast_iron_kites(self) -> None:
        # recordings/20260807-183020-flight, the same shape on the same street.
        crossing = ec.classify_crossing(
            (-383.5, 65.1),
            self._table("loopylane"),
            target_point=self._point("loopylane", "Cast Iron Kites"),
        )
        self.assertEqual(crossing.verdict, ec.WRONG)
        self.assertEqual(crossing.entrance.name, "Toon HQ")

    def test_real_arrivals_are_not_refused(self) -> None:
        # A sample of legitimate crossings from the same recordings, one per
        # shape: a tunnel mouth, a street door, a playground door, and the
        # two-door Toon HQ. None of them may read as a mistake.
        cases = [
            ("ttc", (-49.3, 95.0), "punchlineplace"),
            ("ttc", (-147.4, -0.9), "loopylane"),
            ("ttc", (-83.0, -86.6), "Gag Shop"),
            ("ttc", (22.2, 20.3), "Toon HQ"),
            ("ttc", (105.9, -0.5), "Toon Hall"),
            ("loopylane", (-451.2, 71.8), "Cast Iron Kites"),
            ("loopylane", (-137.0, 96.5), "Seltzer Bottles and Cans"),
        ]
        for zone, pos, target in cases:
            with self.subTest(zone=zone, target=target):
                crossing = ec.classify_crossing(
                    pos, self._table(zone),
                    target_point=self._point(zone, target),
                )
                self.assertEqual(crossing.verdict, ec.EXPECTED, crossing.detail)

    def test_a_stale_pose_far_from_everything_abstains(self) -> None:
        # recordings/20260807-221849-flight: 20 s of unreadable panel left the
        # last pose 62 units from the nearest entrance. Naming a crossing from
        # that would be a guess, so the answer is UNKNOWN and the runner does
        # exactly what it did before.
        crossing = ec.classify_crossing(
            (-58.8, 30.9),
            self._table("ttc"),
            target_point=self._point("ttc", "Toon Hall"),
        )
        self.assertEqual(crossing.verdict, ec.UNKNOWN)


if __name__ == "__main__":
    unittest.main()
