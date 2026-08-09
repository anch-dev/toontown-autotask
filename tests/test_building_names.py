"""The building-name table and the arithmetic join it hangs on.

``tools/building_names.py`` is offline tooling, but ``data/building_names.json``
is committed and every door name in ``data/world/*.json`` comes out of it, so
the join and the fallbacks are worth pinning.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from tools import building_names as bn
from ttbot.paths import DATA


class InteriorZoneJoinTests(unittest.TestCase):
    """``interiorZoneId = branch - branch % 100 + 500 + block``."""

    def test_street_block(self):
        # Silly Street (2100) block 1 is 2601, which the game calls
        # "All Smiles Tooth Repair" -- and whose sign reads ALL SMILES /
        # TOOTH REPAIR, which is the cross-check.
        self.assertEqual(bn.interior_zone(2100, 1), 2601)

    def test_playground_block(self):
        # sz18:toon_landmark_TT_library -> 2518 -> "Toontown Library".
        self.assertEqual(bn.interior_zone(2000, 18), 2518)

    def test_a_visgroup_zone_reduces_to_its_branch(self):
        self.assertEqual(bn.interior_zone(2132, 1), 2601)

    def test_no_block_is_no_zone(self):
        self.assertIsNone(bn.interior_zone(2100, -1))
        self.assertIsNone(bn.interior_zone(2100, None))


class TableTests(unittest.TestCase):
    def setUp(self):
        if not Path(DATA, "building_names.json").exists():
            self.skipTest("data/building_names.json missing "
                          "(python -m tools.building_names --refresh)")
        self.table = bn.load()

    def test_known_names(self):
        self.assertEqual(self.table.title(2629), "The Laughin' Place")
        self.assertEqual(self.table.title(2518), "Toontown Library")
        # The graph spells these wrong; the game does not.
        self.assertEqual(self.table.title(2639), "Monkey Tricks")
        self.assertEqual(self.table.title(2712), "Chortle Cafe")
        self.assertEqual(self.table.title(2822), "Rubber Chicken Sandwiches")

    def test_a_street_hq_is_named_from_its_dna_type(self):
        """Silly Street's HQ (2671) is blank in the table; the game fills it in."""
        self.assertIsNone(self.table.title(2671))
        self.assertEqual(self.table.title(2671, "hq"), "Toon HQ")

    def test_an_unnamed_building_is_None_not_a_guess(self):
        # 2602 is Silly Street block 2 -- no title and, crucially, no NPC.
        self.assertIsNone(self.table.title(2602))
        self.assertEqual(self.table.npc_names(2602), ())

    def test_a_missing_table_is_empty_rather_than_fatal(self):
        table = bn.load(Path(DATA, "no_such_building_names.json"))
        self.assertEqual(table.titles, {})
        self.assertIsNone(table.title(2601))


# The ONE peopled-but-nameless door in the game, measured over all thirty
# extracted zones: Goofy Speedway's kart shop (``toon_landmark_GS_kart_shop``,
# interior zone 8501) has FOUR NPCs -- Anita Winn, Graham Pree, Ivona Race and
# Phil Errup -- and no name from any source.  ``zone2TitleDict`` has no entry
# anywhere in the 8000 block, the DNA ``<sign>`` is empty (the name is painted
# into the texture, as it is for the seven cinemas), and there is no
# ``kartshop`` in ``building_names.TYPE_TITLES``.
#
# It is deliberately left UNNAMED rather than given a descriptive one.  Those
# four hand out RACING tasks, which are not the building-visit cards
# ``task_resolver`` routes; and a generic stand-in like "Kart Shop" would be a
# fuzzy-match magnet -- exactly the failure ``task_vocab._PLACEHOLDER`` exists
# for, where a short generic name pulls in garbled OCR that should have failed
# cleanly.  If a card is ever seen naming it, ``building_names.overrides`` is
# the slot, filled with the name read off the game rather than guessed.
KART_SHOP = ("goofyspeedway", 8501)


class ExtractedDoorTests(unittest.TestCase):
    """The names as they landed in data/world/*.json."""

    def setUp(self):
        self.worlds = sorted(Path(DATA, "world").glob("*.json"))
        if not self.worlds:
            self.skipTest("no data/world/*.json (run tools.extract_world)")

    def _doors(self):
        for path in self.worlds:
            data = json.loads(path.read_text(encoding="utf-8"))
            for door in data.get("doors", ()):
                yield path.stem, door

    def test_the_sign_is_carried_separately_and_is_never_the_name(self):
        for key, door in self._doors():
            self.assertIn("sign", door, key)
            self.assertIsNot(door.get("building"), door["sign"])

    def test_every_door_knows_its_interior_zone(self):
        for key, door in self._doors():
            self.assertIsNotNone(door.get("interior_zone"),
                                 f"{key}: door {door.get('code')} has no block")

    def test_no_unnamed_door_hides_an_npc(self):
        """The claim that made the wiki fallback unnecessary.

        Every building the game declines to name is a building with nobody in
        it, so no VISIT, DELIVER or COMPLETE card can send the toon there.

        The claim has to be made about DOORS, not about the name table: the
        localizer carries a handful of peopled-but-nameless interior zones
        (2619, 'Sheriff Sherry') that correspond to no landmark in the shipped
        DNA at all -- Silly Street has no block 19 -- so they are rooms with no
        way in rather than doors with no name.

        **One building in the whole game breaks it and it is named here rather
        than papered over** -- see :data:`KART_SHOP`.
        """
        for key, door in self._doors():
            if not door.get("building"):
                if (key, door.get("interior_zone")) == KART_SHOP:
                    continue
                self.assertFalse(door.get("npcs"), f"{key}: {door}")

    def test_the_kart_shop_is_the_only_exception(self):
        """A named exception has to be a SHORT list or it is not an exception."""
        broken = {(key, door.get("interior_zone"))
                  for key, door in self._doors()
                  if not door.get("building") and door.get("npcs")}
        self.assertEqual(broken, {KART_SHOP})


if __name__ == "__main__":
    unittest.main()
