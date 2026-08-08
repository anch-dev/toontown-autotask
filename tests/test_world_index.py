"""Toontown's walking topology, read off the extracted world.

The tables in this file are not the module's own opinion -- they are
docs/CROSS_TOONTOWN.md's derived tunnel map, which was read off the DNA prop
names (``linktunnel_<hood>_<zone>``) before any of this existed.  So a failure
here means the extraction and the map disagree, which is the one thing that
could make a cross-hood route silently wrong.
"""

import json
import tempfile
import unittest
from pathlib import Path

from ttbot import world_index as wi
from ttbot.tasks import task_vocab as vocab


def _zone(key, kind="street", name=None, tunnels=(), zone=0):
    return {
        "key": key, "name": name or key, "kind": kind, "hood": "XX",
        "zone": zone,
        "tunnels": [{"dest_key": d, "label": d, "approach": [1.0, 2.0],
                     "name": f"linktunnel_{d}"} for d in tunnels],
    }


class _WorldDir:
    """A throwaway ``data/world`` holding exactly the zones a test names."""

    def __init__(self, *zones):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name)
        for payload in zones:
            (self.path / f"{payload['key']}.json").write_text(
                json.dumps(payload), encoding="utf-8")

    def __enter__(self):
        return self.path

    def __exit__(self, *exc):
        self._tmp.cleanup()


class ShippedTopologyTests(unittest.TestCase):
    """Against the committed data/world, which is what the bot drives."""

    def setUp(self):
        if not wi.zones():
            self.skipTest("no data/world/*.json (run tools.extract_world)")

    def test_all_seven_playgrounds_are_known(self):
        self.assertEqual(
            sorted(wi.playground_names().values()),
            sorted(vocab.PLAYGROUNDS),
        )

    def test_every_playground_and_street_name_is_the_books_vocabulary(self):
        """The display name IS the closed vocabulary the map page is read
        against (``book_reset.read_location_by_template``), so a name that
        drifts from ``task_vocab`` makes a reset localize to nothing."""
        known = set(vocab.PLAYGROUNDS) | set(vocab.ALL_STREETS)
        for key, place in sorted(wi.zones().items()):
            if place.kind not in ("playground", "street"):
                continue
            self.assertIn(place.name, known, key)

    def test_every_street_hangs_off_its_own_hood(self):
        attached = wi.parent_playgrounds()
        names = wi.playground_names()
        for playground, streets in vocab.STREETS.items():
            key = next(k for k, n in names.items() if n == playground)
            for street in streets:
                skey = street.lower().replace(" ", "").replace("'", "")
                self.assertEqual(attached.get(skey), key, street)

    def test_the_derived_tunnel_map(self):
        """docs/CROSS_TOONTOWN.md's table, hop for hop."""
        expected = {
            "ttc": {"loopylane", "sillystreet", "punchlineplace",
                    "goofyspeedway"},
            "sillystreet": {"ttc", "elmstreet"},
            "loopylane": {"ttc", "altoavenue"},
            "punchlineplace": {"ttc", "barnacleboulevard"},
            "donaldsdock": {"barnacleboulevard", "seaweedstreet",
                            "lighthouselane", "acornacres"},
            "barnacleboulevard": {"donaldsdock", "punchlineplace"},
            "seaweedstreet": {"donaldsdock", "maplestreet"},
            "lighthouselane": {"donaldsdock", "walrusway"},
            "daisygardens": {"elmstreet", "maplestreet", "oakstreet"},
            "elmstreet": {"daisygardens", "sillystreet"},
            "maplestreet": {"daisygardens", "seaweedstreet"},
            "oakstreet": {"daisygardens", "sellbothq"},
            "minniesmelodyland": {"altoavenue", "baritoneboulevard",
                                  "tenorterrace"},
            "altoavenue": {"minniesmelodyland", "loopylane"},
            "baritoneboulevard": {"minniesmelodyland", "sleetstreet"},
            "tenorterrace": {"minniesmelodyland", "lullabylane"},
            "thebrrrgh": {"walrusway", "sleetstreet", "polarplace"},
            "walrusway": {"thebrrrgh", "lighthouselane"},
            "sleetstreet": {"thebrrrgh", "baritoneboulevard"},
            "polarplace": {"thebrrrgh", "lawbothq"},
            "donaldsdreamland": {"lullabylane", "pajamaplace"},
            "lullabylane": {"donaldsdreamland", "tenorterrace"},
            "pajamaplace": {"donaldsdreamland", "cashbothq"},
            "goofyspeedway": {"ttc"},
            "acornacres": {"donaldsdock", "golfzone"},
            "golfzone": {"acornacres", "bossbothq"},
        }
        for key, want in expected.items():
            self.assertEqual(set(wi.neighbours(key)), want, key)

    def test_a_cog_hq_courtyard_is_a_one_way_door(self):
        """The game ships no outbound linktunnel from any of the four.

        So a route may END in one and can never pass THROUGH one, and a toon
        standing in one cannot walk anywhere -- which is why
        ``task_missions.area_is_workable`` says False there.
        """
        for key in ("sellbothq", "cashbothq", "lawbothq", "bossbothq"):
            self.assertEqual(wi.neighbours(key), (), key)
            self.assertIsNone(wi.route(key, "ttc"), key)
            self.assertIn("no tunnel out", wi.unreachable_reason(key, "ttc"))

    def test_donalds_dreamland_is_the_deep_one(self):
        """Its only way in is Tenor Terrace, so TTC is five crossings away."""
        self.assertEqual(
            wi.route("ttc", "donaldsdreamland"),
            ("ttc", "loopylane", "altoavenue", "minniesmelodyland",
             "tenorterrace", "lullabylane", "donaldsdreamland"),
        )

    def test_every_hood_is_reachable_from_every_other(self):
        keys = sorted(wi.playground_keys())
        for start in keys:
            for goal in keys:
                self.assertIsNotNone(wi.route(start, goal), (start, goal))

    def test_goofy_speedway_is_one_tunnel_from_home(self):
        """FM-66: a toon stranded there had nothing able to get it out."""
        self.assertEqual(wi.route("goofyspeedway", "ttc"),
                         ("goofyspeedway", "ttc"))

    def test_a_tunnel_carries_a_walkable_approach(self):
        for key, place in sorted(wi.zones().items()):
            for tunnel in place.tunnels:
                self.assertIsNotNone(tunnel.approach, (key, tunnel.name))

    def test_the_hand_labels_are_kept_even_where_they_disagree(self):
        """Alto Avenue labels its LOOPY LANE tunnel ``ttc``.

        Which is why routing keys on ``dest_key`` and only a leg TARGET ever
        consults the label -- and why ``_tunnel_target`` asks the extraction
        for the label of the tunnel it means rather than guessing one.
        """
        alto = wi.zone("altoavenue")
        to_loopy = alto.tunnel_to("loopylane")
        self.assertIsNotNone(to_loopy)
        self.assertEqual(to_loopy.label, "ttc")


class SyntheticTopologyTests(unittest.TestCase):
    """The rules, stated on data a test owns rather than on the game's."""

    def test_a_hop_into_an_unextracted_zone_is_dropped_not_guessed(self):
        with _WorldDir(_zone("home", "playground", tunnels=("street", "abroad"))
                       ) as world:
            self.assertEqual(wi.neighbours("home", world), ())
            self.assertIsNone(wi.route("home", "abroad", world))
            self.assertIn("has not been extracted",
                          wi.unreachable_reason("home", "abroad", world))

    def test_route_is_minimal_in_crossings(self):
        with _WorldDir(
            _zone("a", tunnels=("b", "c")),
            _zone("b", tunnels=("a", "d")),
            _zone("c", tunnels=("a", "d")),
            _zone("d", tunnels=("b", "c")),
        ) as world:
            self.assertEqual(len(wi.route("a", "d", world)), 3)

    def test_already_there_is_a_one_element_route(self):
        with _WorldDir(_zone("a")) as world:
            self.assertEqual(wi.route("a", "a", world), ("a",))

    def test_a_playground_reached_by_tunnel_is_not_a_street_of_it(self):
        """Donald's Dock -> Acorn Acres is a tunnel between two playgrounds."""
        with _WorldDir(
            _zone("home", "playground", tunnels=("street", "other")),
            _zone("street", tunnels=("home",)),
            _zone("other", "playground", tunnels=("home",)),
        ) as world:
            self.assertEqual(wi.parent_playgrounds(world), {"street": "home"})
            self.assertEqual(wi.playground_of("street", world), "home")
            self.assertEqual(wi.playground_of("other", world), "other")

    def test_interiors_are_not_places_on_the_walking_graph(self):
        with _WorldDir(_zone("a", "playground"), _zone("indoor1", "interior")
                       ) as world:
            self.assertEqual(sorted(wi.zones(world)), ["a"])

    def test_a_missing_world_directory_is_empty_not_fatal(self):
        self.assertEqual(wi.zones(Path("no", "such", "dir")), {})
        self.assertEqual(wi.playground_keys(Path("no", "such", "dir")),
                         frozenset())


if __name__ == "__main__":
    unittest.main()
