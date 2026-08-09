"""Which layout is behind a door: the DNA TYPE first, then the zone draw.

``interior_shell_for_zone`` reproduces open-toontown's ``DistributedToonInterior``
random ``TI_room`` draw, which was measured over every recorded visit to an NPC
BUILDING and then applied to every landmark.  That is wrong for the 66 special
doors in the game -- a Toon HQ, gag shop, pet shop and kart shop each have one
fixed interior model, and ``DistributedBuildingMgrAI`` hands those blocks to
their own building AIs, which never reach for ``randomDNAItem('TI_room')``.

Live on 2026-08-09 four runs drove to Donald's Dock's Pet Shop, entered the
right door and stood in the real Pet Shop for 45 s on "no graphed interior for
this door", with ``data/world/donaldsdock.json`` naming ``indoor0`` for a room
the toon was demonstrably not in.

Two of the answers are None on purpose and both are asserted here: a kart shop
(``phase_6/models/karting/KartShop_Interior``) and Toon Hall (category
``TI_hall``, ``phase_3.5/models/modules/tt_m_ara_int_toonhall``) have real
interiors nobody has extracted, and None is what leaves the visit in the
park-for-the-user path it was already in.  A shell nobody extracted would be a
route into a room the bot cannot see.
"""

from __future__ import annotations

import json
import unittest

from ttbot.paths import DATA

WORLD = DATA / "world"

# DNA building type -> the graphs.json key of its ONE interior, None where the
# model exists and nothing has extracted it.  Mirrors
# ``extract_world.SPECIAL_INTERIOR_SHELLS``; spelled again rather than imported
# so the shipped data is checked against the claim, not against the code that
# wrote it.
SPECIAL = {"hq": "toonhq", "gagshop": "gagshop", "petshop": "petshop",
           "kartshop": None}

# Every layout the ``TI_room`` draw can answer.
ROOMS = {"indoor0", "indoor1", "indoor2"}

TOONHALL_ZONE = 2513


def _doors():
    for path in sorted(WORLD.glob("*.json")):
        data = json.loads(path.read_text())
        for door in data.get("doors", ()):
            yield path.stem, door


class ShippedDataTests(unittest.TestCase):
    """The committed ``data/world/*.json``, which is what the bot reads."""

    def setUp(self):
        if not (WORLD / "ttc.json").exists():
            self.skipTest("no data/world (run tools.extract_world)")

    def test_every_special_door_names_its_own_interior(self):
        seen = {kind: 0 for kind in SPECIAL}
        for zone, door in _doors():
            kind = door.get("building_type") or ""
            if kind not in SPECIAL:
                continue
            seen[kind] += 1
            self.assertEqual(door.get("interior_shell"), SPECIAL[kind],
                             f"{zone} {door.get('building')} ({kind})")
        # The census on 2026-08-09: two Toon HQ doorways per street and
        # playground, one shop each in the six hoods that have one, two kart
        # shop doors in Goofy Speedway.
        self.assertEqual(seen, {"hq": 46, "gagshop": 6, "petshop": 6,
                                "kartshop": 2})

    def test_toon_hall_claims_no_layout(self):
        """It is an ordinary DNA type with a special interior -- zone 2513."""
        halls = [(zone, door) for zone, door in _doors()
                 if door.get("interior_zone") == TOONHALL_ZONE]
        self.assertEqual(len(halls), 1)
        zone, door = halls[0]
        self.assertEqual((zone, door.get("building")), ("ttc", "Toon Hall"))
        self.assertIsNone(door.get("interior_shell"))

    def test_an_ordinary_building_still_gets_a_room(self):
        """The zone draw is untouched where it was measured -- 8 of 8."""
        ordinary = [door for _zone, door in _doors()
                    if not door.get("building_type")
                    and door.get("interior_zone") != TOONHALL_ZONE]
        self.assertGreater(len(ordinary), 400)
        self.assertEqual({d.get("interior_shell") for d in ordinary}, ROOMS)

    def test_a_clothing_shop_is_an_ORDINARY_building(self):
        """The measured surprise, and the reason it is not in ``SPECIAL``.

        There is no ``DistributedClothshopInterior`` in open-toontown,
        ``DistributedBuildingMgrAI`` does not special-case the type, and TTR
        ships no clothing-shop interior model at all -- ``clothshopTT`` and its
        five siblings are FACADES, alongside ``PetShopExterior_*``.  So a
        clothing shop falls through to ``DistributedToonInterior`` and draws a
        ``TI_room`` like any NPC building.
        """
        shops = [door for _zone, door in _doors()
                 if door.get("building_type") == "clotheshop"]
        self.assertEqual(len(shops), 6)
        for door in shops:
            self.assertIn(door.get("interior_shell"), ROOMS)

    def test_donalds_dock_is_the_zone_that_reported_the_bug(self):
        """Five doors, every one of them special, all five once ``indoor0``."""
        doors = json.loads((WORLD / "donaldsdock.json").read_text())["doors"]
        self.assertEqual(
            [(d["building"], d["building_type"], d["interior_shell"])
             for d in doors],
            [("Clothing Shop", "clotheshop", "indoor0"),
             ("Gag Shop", "gagshop", "gagshop"),
             ("Toon Headquarters", "hq", "toonhq"),
             ("Toon Headquarters", "hq", "toonhq"),
             ("Pet Shop", "petshop", "petshop")])


class ShellRuleTests(unittest.TestCase):
    """``extract_world.interior_shell_for_building`` itself (offline tooling)."""

    def setUp(self):
        try:
            from tools import extract_world
        except Exception:  # panda3d / shapely are extraction-only deps
            self.skipTest("tools.extract_world needs panda3d and shapely")
        self.ew = extract_world

    def test_the_type_is_asked_before_the_zone(self):
        for kind, shell in SPECIAL.items():
            # 2601 is Silly Street block 1, whose draw is a room -- so a type
            # that ignored the zone and one that did not give the same answer
            # only if the type is what decides.
            self.assertEqual(
                self.ew.interior_shell_for_building(2601, kind), shell, kind)

    def test_an_ordinary_type_falls_through_to_the_draw(self):
        for zone in (2601, 2629, 2659, 2669, 2708, 2729, 2733, 2831):
            for kind in ("", None, "clotheshop"):
                self.assertEqual(
                    self.ew.interior_shell_for_building(zone, kind),
                    self.ew.interior_shell_for_zone(zone), f"{zone} {kind!r}")

    def test_toon_hall_is_refused_by_zone(self):
        self.assertIsNone(self.ew.interior_shell_for_building(2513, ""))
        # ...and only that zone: its neighbours are ordinary buildings.
        self.assertIn(self.ew.interior_shell_for_building(2512, ""), ROOMS)
        self.assertIn(self.ew.interior_shell_for_building(2514, ""), ROOMS)

    def test_no_zone_is_no_shell(self):
        self.assertIsNone(self.ew.interior_shell_for_building(None, ""))
        # A special type still answers: the model is fixed whatever the zone.
        self.assertEqual(self.ew.interior_shell_for_building(None, "hq"),
                         "toonhq")


if __name__ == "__main__":
    unittest.main()
