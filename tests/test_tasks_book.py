"""Golden tests for the Shticker-book ToonTasks page reader.

References, both captured live at 800x600:

* ``reference_ui/tasks_book/toontasks_1_visit.png`` (2026-07-26) -- one VISIT
  card ("Honey Haha", The Laughin' Place, Silly Street, Toontown Central) with
  three empty slots.
* ``reference_ui/tasks_book/toontasks_1_visit_2.png`` (2026-08-01) -- the SAME
  card captured a second time, which read DEFEAT.  Nothing about the card
  changed; 45 antialiased pixels in the header strip did, and the VISIT-vs-
  DEFEAT template vote was decided by 0.0014.  See
  SecondCaptureOfTheSameVisitTests.
* ``reference_ui/tasks_book/toontasks_1_complete.png`` (2026-07-27) -- the same
  page holding a FINISHED task: the poster is pale GREEN, headed COMPLETE, and
  says to return to an HQ Officer at Toon HQ.
* ``reference_ui/tasks_book/toontasks_1_recover.png`` (2026-07-28) -- a RECOVER
  task whose source is the GENERIC one, "The Cogs".  Read against the 32 suit
  names alone that caption snapped onto "Big Wigs", so the bot went hunting one
  specific level-8 Bossbot for an item every cog drops.
* ``reference_ui/tasks_book/toontasks_1_deliver.png`` (2026-07-28) -- a DELIVER
  task: carry an item **to:** an NPC at a named building.  A sixth card kind
  the reader did not know, so the header fell through to DEFEAT and the two
  icon captions were joined into a cog name.
* ``reference_ui/tasks_book/toontasks_2_wanted_and_recover.png`` (2026-07-28) --
  the first **two-card** page, and the first RECOVER card whose source is a
  DEPARTMENT ("5 Adding Machines from: Cashbots") with its own progress bar.
  The Cashbot portrait is grey, so its icon square fell under the saturation
  gate and was missed -- which turned its dark pixels into text ink, merged
  them with the "from:" label into one band too tall for the line finder, and
  cost the card the label that says what kind it is (FM-27).
* ``reference_ui/tasks_book/toontasks_1_recover_by_fishing.png`` (2026-07-28) --
  "Recover 4 Goldfish **by:** Fishing".  Headed RECOVER and laid out like a cog
  card; only the label tells them apart.  Fishing is not implemented at all, so
  the point of reading it is to REFUSE it.
* ``reference_ui/tasks_book/toontasks_1_complete_at_building.png`` (2026-07-28)
  -- that same recover task FINISHED: returned to Sharky Jones at 14 Karat
  Goldfish on Loopy Lane.  Only the COMPLETE cards that say "Toon HQ" were ever
  resolvable, because the building line under the icons was read on a VISIT
  card and dropped on a COMPLETE one.
* ``reference_ui/tasks_book/{1,2}_of_3_defeated.png`` (2026-07-28) -- one
  "3 Cashbots" hunt photographed at two fills of the SAME progress bar, and the
  first captures of a bar part way along.  Every earlier bar was empty or full,
  which hid two positional layout bugs at once (the bar box is the FILL, and a
  roll-shadow blob below the text block); live the card read as
  ``Defeat 3 Cashbots ToontownCentral`` with no progress and hunted every cog on
  the street.

* ``reference_ui/tasks_book/toontasks_1_visit_post_office.png`` (2026-08-03) --
  a VISIT to Postmaster Pete at the Toontown Post Office on Loopy Lane, and the
  card that exposed the rendered fallback poisoning the LOCATION scan: paddle
  reads the building line as "Toonfown Post Office" (the font's 't' passes for
  'f'), which snaps onto no location (50.0 against every candidate, cutoff 72)
  -- so the composite consulted RenderedLineReader, whose rendered "Toontown"
  prefix matched the strip at 0.62, the scan ate the line as a location
  reading "Toontown Central", and the resolver reported "VISIT task has no
  building name to match" for a door sitting in the loopylane graph.  The scan
  now requires an ``ocr+snap`` source before a line may be claimed as a
  location (FM-24's asymmetry: the fallback cannot say "not in vocabulary").

Why this reader exists: pressing End was verified live to do NOTHING in TTR
(the overlay `detect_slot_markers` targets is a Realms feature), and that
marker hunt keys on a red circled digit which is the item-QUANTITY badge --
present on RECOVER tasks, absent on VISIT ones. Locating the poster instead is
task-kind independent.
"""

from __future__ import annotations

import unittest

from ttbot.paths import REFERENCE_UI
from pathlib import Path

_BOOK_DIR = REFERENCE_UI / "tasks_book"
REFERENCE = _BOOK_DIR / "toontasks_1_visit.png"
SECOND_VISIT_REFERENCE = _BOOK_DIR / "toontasks_1_visit_2.png"
COMPLETE_REFERENCE = _BOOK_DIR / "toontasks_1_complete.png"
RECOVER_REFERENCE = _BOOK_DIR / "toontasks_1_recover.png"
COMPLETE_BUILDING_REFERENCE = _BOOK_DIR / "toontasks_1_complete_at_building.png"
DELIVER_REFERENCE = _BOOK_DIR / "toontasks_1_deliver.png"
TWO_CARD_REFERENCE = _BOOK_DIR / "toontasks_2_wanted_and_recover.png"
FISHING_REFERENCE = _BOOK_DIR / "toontasks_1_recover_by_fishing.png"
POST_OFFICE_REFERENCE = _BOOK_DIR / "toontasks_1_visit_post_office.png"
# The same page at two fills of the same bar -- the first captures of a
# progress bar part way along.  See PartlyFilledProgressBarTests.
PART_FILLED_REFERENCES = (
    _BOOK_DIR / "1_of_3_defeated.png",
    _BOOK_DIR / "2_of_3_defeated.png",
)


def _load(path: Path = REFERENCE):
    import cv2 as cv

    return cv.imread(str(path))


@unittest.skipUnless(REFERENCE.exists(), "ToonTasks page capture missing")
class DetectTaskCardsTests(unittest.TestCase):
    def setUp(self):
        self.frame = _load()
        self.assertIsNotNone(self.frame)

    def test_finds_exactly_the_one_card(self):
        from ttbot.tasks import task_reader as tr
        self.assertEqual(len(tr.detect_task_cards(self.frame)), 1)

    def test_card_box_matches_the_measured_poster(self):
        from ttbot.tasks import task_reader as tr
        (x0, y0, x1, y1) = tr.detect_task_cards(self.frame)[0]
        self.assertAlmostEqual(x0, 142, delta=8)
        self.assertAlmostEqual(y0, 105, delta=8)
        self.assertAlmostEqual(x1 - x0, 244, delta=12)
        self.assertAlmostEqual(y1 - y0, 172, delta=12)

    def test_the_old_red_badge_locator_finds_nothing_here(self):
        """Why this module exists: a VISIT card carries no quantity badge."""
        from ttbot.tasks import task_reader as tr
        self.assertEqual(len(tr.detect_slot_markers(self.frame)), 0)

    def test_empty_and_none_frames_are_safe(self):
        import numpy as np

        from ttbot.tasks import task_reader as tr
        self.assertEqual(tr.detect_task_cards(None), [])
        self.assertEqual(
            tr.detect_task_cards(np.zeros((600, 800, 3), np.uint8)), []
        )

    def test_a_page_with_no_cards_yields_none(self):
        """The map page is a picture, not posters."""
        import cv2 as cv

        from ttbot.tasks import task_reader as tr
        other = (
            REFERENCE_UI / "return_to_pg"
            / "map_page_in_playground.png"
        )
        if not other.exists():
            self.skipTest("map capture missing")
        self.assertEqual(tr.detect_task_cards(cv.imread(str(other))), [])


@unittest.skipUnless(REFERENCE.exists(), "ToonTasks page capture missing")
class ReadTaskPageTests(unittest.TestCase):
    """The EXISTING parser, driven by the new locator."""

    @classmethod
    def setUpClass(cls):
        from ttbot.tasks import task_reader as tr
        try:
            cls.slots = tr.read_task_page(_load())
        except Exception as exc:                # no OCR backend installed
            raise unittest.SkipTest(f"task OCR unavailable: {exc!r}")

    def test_one_occupied_slot(self):
        self.assertEqual(len(self.slots), 1)
        self.assertTrue(self.slots[0].occupied)

    def test_kind_is_visit_not_defeat(self):
        """Regression: a rect derived from CARD_SIZE misread the header."""
        self.assertEqual(self.slots[0].task.kind, "VISIT")

    def test_npc_and_building_parse(self):
        task = self.slots[0].task
        self.assertEqual(task.npc, "Honey Haha")
        self.assertEqual(task.location.building, "The Laughin' Place")

    def test_location_parses(self):
        loc = self.slots[0].task.location
        self.assertEqual(loc.street, "Silly Street")
        self.assertEqual(loc.playground, "Toontown Central")

    def test_every_card_line_was_separated(self):
        self.assertEqual(
            self.slots[0].task.raw_lines,
            ["VISIT", "Honey Haha", "The Laughin' Place", "Silly Street",
             "Toontown Central"],
        )


@unittest.skipUnless(POST_OFFICE_REFERENCE.exists(),
                     "Post Office VISIT page capture missing")
class PostOfficeVisitTests(unittest.TestCase):
    """A misread building line must stay OUT of the location block.

    Paddle reads this card's building line as "Toonfown Post Office" -- true
    text with one wrong glyph, snapping onto no location -- and the rendered
    fallback then offered 'Toontown Central' at 0.62.  Before the scan
    demanded an ``ocr+snap`` source, that answer swallowed the line, the card
    parsed with ``building=None``, and the resolver refused a VISIT whose door
    is in the loopylane graph.  The building claim's OWN snap (cutoff 85
    against graph-harvested names) reads the same text at 95.
    """

    @classmethod
    def setUpClass(cls):
        from ttbot.tasks import task_reader as tr
        try:
            cls.slots = tr.read_task_page(_load(POST_OFFICE_REFERENCE))
        except Exception as exc:                # no OCR backend installed
            raise unittest.SkipTest(f"task OCR unavailable: {exc!r}")
        if cls.slots and cls.slots[0].task is not None \
                and 'building' in cls.slots[0].task.raw_fields:
            # The scan fix is only testable when the primary is real OCR.
            raise unittest.SkipTest("rendered-only reader: building is a guess")

    def test_kind_and_npc(self):
        task = self.slots[0].task
        self.assertEqual(task.kind, "VISIT")
        self.assertEqual(task.npc, "Postmaster Pete")

    def test_building_is_claimed_not_eaten_by_the_location_scan(self):
        task = self.slots[0].task
        self.assertEqual(task.location.building, "Toontown Post Office")
        self.assertEqual(task.location.street, "Loopy Lane")
        self.assertEqual(task.location.playground, "Toontown Central")

    def test_resolves_to_the_loopylane_door(self):
        from ttbot.tasks import task_resolver
        dest = task_resolver.resolve(self.slots[0].task)
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.street, "loopylane")
        self.assertEqual(dest.building, "Toontown Post Office")


@unittest.skipUnless(SECOND_VISIT_REFERENCE.exists(),
                     "second VISIT page capture missing")
class SecondCaptureOfTheSameVisitTests(unittest.TestCase):
    """The SAME card, captured again, used to read DEFEAT (2026-08-01).

    A VISIT card is the one shape where the slab-font header is the only
    witness of kind: it is not green, carries no progress bar, and prints no
    icon-band label (`from:` / `to:` / `Return to:` are what settle the other
    three).  So `parse_card` takes the header vote unconditionally -- and the
    vote was a coin flip.  Over the two captures the top two scored:

        toontasks_1_visit    VISIT 0.3558  DEFEAT 0.3511   (margin 0.0047)
        toontasks_1_visit_2  DEFEAT 0.3596 VISIT  0.3582   (margin 0.0014)

    The strips differ by 45 pixels out of 3060, max delta 32/255 -- pure
    antialiasing between two frames of the same book page.  The first capture
    was not working, it was on the lucky side of a tie.

    Cause was the VISIT TEMPLATE: harvested from a Realms webp as a hand-sliced
    tail of a strip with a neighbouring card's corner merged into it, 98x38 for
    a word whose ink is 102x30.  Scaled by height it covered 0.60 of a real
    strip, so it could only ever match a piece of the word.  Re-harvested from
    the book poster it scores 0.755 here.  See task_reader `_HARVEST_SPEC`.

    The parse is asserted whole, not just the kind: with the kind wrong the
    NPC name was not a caption either, so it joined the building line into
    ``cog="Honey Haha The Laughin' Place"`` -- a name that snaps to nothing,
    i.e. a GENERIC cog hunt on Silly Street (the FM-24 / FM-28 shape).
    """

    @classmethod
    def setUpClass(cls):
        from ttbot.tasks import task_reader as tr
        try:
            cls.slots = tr.read_task_page(_load(SECOND_VISIT_REFERENCE))
        except Exception as exc:                # no OCR backend installed
            raise unittest.SkipTest(f"task OCR unavailable: {exc!r}")

    def test_kind_is_visit_not_defeat(self):
        self.assertEqual(self.slots[0].task.kind, "VISIT")

    def test_the_npc_is_a_caption_not_a_cog_name(self):
        task = self.slots[0].task
        self.assertEqual(task.npc, "Honey Haha")
        self.assertIsNone(task.cog)

    def test_parses_identically_to_the_first_capture(self):
        from ttbot.tasks import task_reader as tr
        first = tr.read_task_page(_load(REFERENCE))[0].task
        second = self.slots[0].task
        for field in ("kind", "npc", "cog", "raw_lines"):
            self.assertEqual(getattr(second, field), getattr(first, field),
                             field)
        self.assertEqual(second.location, first.location)

    def test_the_header_vote_is_no_longer_a_tie(self):
        """What actually broke: the margin, not the winner."""
        from ttbot.tasks import task_reader as tr
        classifier = tr.HeaderClassifier()
        card = tr.normalize_card(
            _load(SECOND_VISIT_REFERENCE)[105:277, 142:386])
        lines = tr.find_lines(card)
        strip = lines[0].strip
        scores = {word: classifier.classify(strip, (word,))[1]
                  for word in tr.UNLABELLED_HEADERS}
        runner_up = max(w for w in scores if w != "VISIT")
        self.assertGreater(scores["VISIT"] - scores[runner_up], 0.2, scores)


@unittest.skipUnless(REFERENCE.exists(), "ToonTasks page capture missing")
class HeaderTemplateCoverageTests(unittest.TestCase):
    """Why a better VISIT template alone was not the fix.

    `HeaderClassifier` scales templates by HEIGHT alone, so the correlation
    cannot tell a word that explains the whole strip from one that explains
    two thirds of it and slides.  A full-width VISIT template raised VISIT's
    score on every OTHER card by 0.06-0.11, which was enough to outscore
    DEFEAT on its own fixture, 0.4264 to 0.4050 -- the reported bug mirrored.

    So `classify` prefers candidates covering `COVERAGE_FLOOR` of the strip.
    It is a preference and not a filter because a strip with junk merged into
    it has no candidate that spans it (the `visit_blake_ice` golden carries a
    corner of the neighbouring card), and there the width says nothing.
    """

    def test_the_defeat_fixture_needs_the_coverage_rule(self):
        import cv2 as cv

        from ttbot.tasks import task_reader as tr
        webp = (REFERENCE_UI / "tasks"
                / "25-10-11_toonnewshascompetition.webp")
        if not webp.is_file():
            self.skipTest("DEFEAT fixture missing")
        classifier = tr.HeaderClassifier()
        card = tr.normalize_card(cv.imread(str(webp))[0:330, 0:560])
        strip = tr.find_lines(card)[0].strip
        scores = {word: classifier.classify(strip, (word,))[1]
                  for word in tr.UNLABELLED_HEADERS}
        # unrestricted-by-coverage, VISIT wins this DEFEAT card
        self.assertGreater(scores["VISIT"], scores["DEFEAT"], scores)
        # ...and with the coverage preference it does not
        self.assertEqual(
            classifier.classify(strip, tr.UNLABELLED_HEADERS)[0], "DEFEAT")

    def test_a_strip_with_junk_falls_back_to_the_plain_best_score(self):
        """No candidate spans `visit_blake_ice`; the width evidence is void."""
        import cv2 as cv

        from ttbot.tasks import task_reader as tr
        webp = (REFERENCE_UI / "tasks"
                / "25-10-11_toonnewshascompetition.webp")
        if not webp.is_file():
            self.skipTest("VISIT fixture missing")
        classifier = tr.HeaderClassifier()
        card = tr.normalize_card(cv.imread(str(webp))[300:716, 150:720])
        strip = tr.find_lines(card)[0].strip
        word, score = classifier.classify(strip, tr.UNLABELLED_HEADERS)
        self.assertEqual(word, "VISIT")
        self.assertGreater(score, 0.4)


@unittest.skipUnless(COMPLETE_REFERENCE.exists(), "COMPLETE page capture missing")
class CompletedTaskCardTests(unittest.TestCase):
    """A finished task's poster is pale GREEN, not parchment.

    Keying the locator on cream alone made a completed task invisible, and
    because "is this the tasks page?" was "can I see a poster?", the bot then
    decided it had never reached the page at all and clicked the tab until its
    retries ran out -- for the one board state it most needs to read.
    """

    def setUp(self):
        self.frame = _load(COMPLETE_REFERENCE)
        self.assertIsNotNone(self.frame)

    def test_the_green_poster_is_found(self):
        from ttbot.tasks import task_reader as tr
        boxes = tr.detect_task_cards(self.frame)
        self.assertEqual(len(boxes), 1)
        (x0, y0, x1, y1) = boxes[0]
        self.assertAlmostEqual(x0, 142, delta=8)
        self.assertAlmostEqual(y0, 105, delta=8)
        self.assertAlmostEqual(x1 - x0, 244, delta=12)
        self.assertAlmostEqual(y1 - y0, 172, delta=12)

    def test_the_page_is_recognised_as_the_tasks_page(self):
        from ttbot.tasks.live_task_reader import is_tasks_page

        self.assertTrue(is_tasks_page(self.frame))

    def test_the_card_reads_as_a_completed_task(self):
        from ttbot.tasks import task_reader as tr
        try:
            slots = tr.read_task_page(self.frame)
        except Exception as exc:                # no OCR backend installed
            self.skipTest(f"task OCR unavailable: {exc!r}")
        self.assertEqual(len(slots), 1)
        self.assertTrue(slots[0].occupied)
        task = slots[0].task
        self.assertEqual(task.kind, "COMPLETE")
        self.assertTrue(task.location.toon_hq)


@unittest.skipUnless(RECOVER_REFERENCE.exists(), "RECOVER page capture missing")
class GenericRecoverCardTests(unittest.TestCase):
    """"Recover <object> from: The Cogs" -- the commonest recover card there is.

    The "from:" caption was read against the suit names and their plurals only,
    a vocabulary that cannot express "any cog", so the nearest entry won and the
    card came back as a hunt for Big Wigs.  It is now read against
    ``task_vocab.cog_source_candidates()`` -- the WANTED target language plus
    the article the game prints on the generic and department forms.
    """

    @classmethod
    def setUpClass(cls):
        from ttbot.tasks import task_reader as tr
        try:
            cls.slots = tr.read_task_page(_load(RECOVER_REFERENCE))
        except Exception as exc:                # no OCR backend installed
            raise unittest.SkipTest(f"task OCR unavailable: {exc!r}")
        if not cls.slots or cls.slots[0].task is None:
            raise unittest.SkipTest("no card read off the RECOVER page")
        cls.task = cls.slots[0].task

    def test_one_occupied_slot(self):
        self.assertEqual(len(self.slots), 1)
        self.assertTrue(self.slots[0].occupied)

    def test_kind_is_recover(self):
        self.assertEqual(self.task.kind, "RECOVER")

    def test_the_source_is_generic_cogs_not_a_named_suit(self):
        self.assertEqual(self.task.cog, "Cogs")

    def test_the_item_is_kept_raw(self):
        """~100 recover items and no vocabulary: raw OCR, flagged as raw."""
        self.assertIn("Goldfish", self.task.item)
        self.assertIn("item", self.task.raw_fields)

    def test_location_is_anywhere(self):
        self.assertTrue(self.task.location.anywhere)

    def test_it_resolves_to_a_generic_hunt_on_a_graphed_street(self):
        from ttbot.tasks import task_resolver
        dest = task_resolver.resolve(self.task)
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.target_kind, task_resolver.COG)
        self.assertEqual(dest.cog_spec.name, "Cogs")
        self.assertIsNone(dest.cog_spec.dept)
        # A generic source must not narrow the homing spec to one suit.
        self.assertEqual(
            task_resolver.homing_spec(dest.cog_spec.name, dest.cog_spec.dept),
            (task_resolver.HOME_ANY, ()),
        )

    def test_the_plan_knows_its_count_is_not_evidence(self):
        """No count on the card: only the book may end the hunt."""
        from ttbot.mission import task_missions
        from ttbot.tasks import task_resolver
        dest = task_resolver.resolve(self.task)
        plan = task_missions.build_task_mission(dest, start_on_street=False)
        self.assertFalse(plan.count_known)
        self.assertEqual(plan.defeat_count, 1)   # verify after every fight


@unittest.skipUnless(COMPLETE_BUILDING_REFERENCE.exists(),
                     "COMPLETE-at-a-building capture missing")
class CompletedAtANamedBuildingTests(unittest.TestCase):
    """A finished task handed in at a BUILDING, not at Toon HQ.

    The card names the NPC ("Sharky Jones") and, under the icons, the building
    and street to find them in.  That block was claimed on a VISIT card and
    dropped on a COMPLETE one, so the resolver saw a card with no toon_hq and
    no building and called the whole task unresolvable -- the bot could only
    hand in the tasks that happened to end at an HQ Officer.
    """

    @classmethod
    def setUpClass(cls):
        from ttbot.tasks import task_reader as tr
        try:
            slots = tr.read_task_page(_load(COMPLETE_BUILDING_REFERENCE))
        except Exception as exc:                # no OCR backend installed
            raise unittest.SkipTest(f"task OCR unavailable: {exc!r}")
        if not slots or slots[0].task is None:
            raise unittest.SkipTest("no card read off the COMPLETE page")
        cls.task = slots[0].task

    def test_kind_is_complete(self):
        self.assertEqual(self.task.kind, "COMPLETE")

    def test_the_npc_is_read(self):
        self.assertIn("Sharky", self.task.npc)

    def test_the_turn_in_building_is_claimed(self):
        self.assertEqual(self.task.location.building, "14 Karat Goldfish")

    def test_the_street_and_playground_are_read(self):
        self.assertEqual(self.task.location.street, "Loopy Lane")
        self.assertEqual(self.task.location.playground, "Toontown Central")

    def test_it_resolves_to_that_buildings_door(self):
        from ttbot.tasks import task_resolver
        dest = task_resolver.resolve(self.task)
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.target_kind, task_resolver.DOOR)
        self.assertEqual(dest.street, "loopylane")
        self.assertEqual(dest.building, "14 Karat Goldfish")
        self.assertIsNotNone(dest.door_node)

    def test_it_plans_a_drivable_door_mission(self):
        from ttbot.mission import task_missions
        from ttbot.tasks import task_resolver
        plan = task_missions.build_task_mission(
            task_resolver.resolve(self.task),
            start_on_street=True, current_graph="loopylane",
        )
        self.assertEqual(plan.kind, "VISIT")
        self.assertEqual(plan.building, "14 Karat Goldfish")


@unittest.skipUnless(DELIVER_REFERENCE.exists(), "DELIVER page capture missing")
class DeliverCardTests(unittest.TestCase):
    """"DELIVER <item> to: <NPC>" -- a sixth card kind the reader did not know.

    Nothing matched: the header templates had no DELIVER, so the heading fell
    through to DEFEAT; the icon-band label was read against "from:" / "Return
    to:" only, so it never said otherwise; and with the card taken for a DEFEAT
    the two icon captions were not grouped as captions at all -- they were
    joined into the target line and came back as the cog
    `'Professor Wiggle A Goldfish Receipi'`, with the building line dropped.

    A delivery is a visit carrying something: same door, and handing the item
    over is part of the NPC conversation, which is the user's half either way.
    """

    @classmethod
    def setUpClass(cls):
        from ttbot.tasks import task_reader as tr
        try:
            slots = tr.read_task_page(_load(DELIVER_REFERENCE))
        except Exception as exc:                # no OCR backend installed
            raise unittest.SkipTest(f"task OCR unavailable: {exc!r}")
        if not slots or slots[0].task is None:
            raise unittest.SkipTest("no card read off the DELIVER page")
        cls.task = slots[0].task

    def test_kind_is_deliver(self):
        self.assertEqual(self.task.kind, "DELIVER")

    def test_the_item_and_the_npc_are_separate_fields(self):
        self.assertIn("Goldfish", self.task.item)
        self.assertIn("Wiggle", self.task.npc)

    def test_no_cog_was_invented_from_the_captions(self):
        self.assertIsNone(self.task.cog)

    def test_the_destination_building_is_claimed(self):
        self.assertEqual(self.task.location.building,
                         "Professor Wiggle's House of Giggles")
        self.assertEqual(self.task.location.street, "Punchline Place")
        self.assertEqual(self.task.location.playground, "Toontown Central")

    def test_every_card_line_was_separated(self):
        self.assertEqual(self.task.raw_lines[0], "DELIVER")
        self.assertEqual(self.task.raw_lines[1], "to:")
        self.assertEqual(len(self.task.raw_lines), 7)

    def test_it_resolves_to_that_buildings_door(self):
        from ttbot.tasks import task_resolver
        dest = task_resolver.resolve(self.task)
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.target_kind, task_resolver.DOOR)
        self.assertEqual(dest.street, "punchlineplace")
        self.assertEqual(dest.building, "Professor Wiggle's House of Giggles")

    def test_it_plans_the_same_door_mission_a_visit_would(self):
        from ttbot.mission import task_missions
        from ttbot.tasks import task_resolver
        plan = task_missions.build_task_mission(
            task_resolver.resolve(self.task),
            start_on_street=True, current_graph="punchlineplace",
        )
        self.assertEqual(plan.kind, "VISIT")
        self.assertEqual(plan.building, "Professor Wiggle's House of Giggles")


@unittest.skipUnless(TWO_CARD_REFERENCE.exists(), "two-card page capture missing")
class TwoCardPageTests(unittest.TestCase):
    """Two cards, and a RECOVER whose source is a DEPARTMENT.

    Read as `DEFEAT_COG cog='Cashbofs 5 AddingMachine'`, which resolved to a
    generic hunt -- the bot targeted every cog on the street for an item only
    Cashbots drop.

    The cause was one missed ICON. The Cashbot portrait is grey, so only 44% of
    its coloured backing square passed the saturation gate and the component
    failed the area test. An undetected icon is not a cosmetic miss: its dark
    pixels are then treated as text ink, and here they merged with the "from:"
    label into a single 67-row band, which the line finder discards for being
    taller than `BAND_H_MAX`. Losing that label loses the kind, and a card taken
    for a DEFEAT never groups its icon captions at all -- so the item and the
    cog captions were joined into one cog name.
    """

    @classmethod
    def setUpClass(cls):
        from ttbot.tasks import task_reader as tr
        try:
            cls.slots = tr.read_task_page(_load(TWO_CARD_REFERENCE))
        except Exception as exc:                # no OCR backend installed
            raise unittest.SkipTest(f"task OCR unavailable: {exc!r}")
        if len(cls.slots) < 2 or any(s.task is None for s in cls.slots):
            raise unittest.SkipTest("both cards did not read")

    def test_both_posters_are_found_top_to_bottom(self):
        from ttbot.tasks import task_reader as tr
        boxes = tr.detect_task_cards(_load(TWO_CARD_REFERENCE))
        self.assertEqual(len(boxes), 2)
        self.assertLess(boxes[0][1], boxes[1][1])

    def test_the_grey_cog_portrait_is_detected_as_an_icon(self):
        """The root cause: a desaturated portrait is a HOLE in its square."""
        from ttbot.tasks import task_reader as tr
        frame = _load(TWO_CARD_REFERENCE)
        box = tr.detect_task_cards(frame)[1]
        card = tr.normalize_card(frame[box[1]:box[3], box[0]:box[2]])
        right = [b for b in card.icon_boxes if b[0] > 0.5 * card.bgr.shape[1]]
        self.assertTrue(right, f"no right-hand icon in {card.icon_boxes}")

    def test_the_first_card_is_the_wanted_one(self):
        task = self.slots[0].task
        self.assertEqual(task.kind, "DEFEAT_COG")
        self.assertEqual(task.cog, "Telemarketer")
        self.assertEqual(task.progress, (0, 2))

    def test_the_second_card_is_a_recover_from_a_department(self):
        task = self.slots[1].task
        self.assertEqual(task.kind, "RECOVER")
        self.assertEqual(task.cog, "Cashbot")
        self.assertEqual(task.progress, (0, 5))
        self.assertIn("Adding", task.item)

    def test_the_label_line_survives_beside_the_portrait(self):
        self.assertIn("from:", self.slots[1].task.raw_lines)

    def test_it_hunts_cashbots_and_not_every_cog(self):
        from ttbot.tasks import task_resolver
        dest = task_resolver.resolve(self.slots[1].task)
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.target_kind, task_resolver.COG)
        self.assertEqual(dest.cog_spec.dept, "Cashbot")
        label, allowed = task_resolver.homing_spec(
            dest.cog_spec.name, dest.cog_spec.dept)
        self.assertEqual(label, "Cashbot")
        self.assertNotEqual(label, task_resolver.HOME_ANY)
        self.assertIn("Bean Counter", allowed)
        self.assertNotIn("Telemarketer", allowed)

    def test_a_counted_recover_verifies_on_its_own_progress_bar(self):
        """Unlike the single-item one: this card prints "0 of 5 recovered"."""
        from ttbot.mission import task_missions
        from ttbot.tasks import task_resolver
        plan = task_missions.build_task_mission(
            task_resolver.resolve(self.slots[1].task),
            start_on_street=True, current_graph="punchlineplace",
        )
        self.assertTrue(plan.count_known)
        self.assertEqual(plan.defeat_count, 5)


@unittest.skipUnless(
    PART_FILLED_REFERENCES[0].exists(), "part-filled bar captures missing"
)
class PartlyFilledProgressBarTests(unittest.TestCase):
    """The same "3 Cashbots" hunt at 1 of 3 and at 2 of 3.

    The first real captures of a progress bar PART WAY along, and they broke
    the card two ways at once -- live the dashboard read
    ``Defeat 3 Cashbots ToontownCentral``, hunted every cog on the street, and
    showed no progress at all.

    Both traced to layout rules that are POSITIONAL:

    * ``Card.bar_box`` is the bar's coloured FILL, not the bar (the unfilled
      remainder is the same cream as the card).  At 1 of 3 only the left third
      is painted, so the centred bar text has its centre outside the box and
      the old centre-in-box test missed it; at 2 of 3 the fill reaches past the
      middle and the very same card worked.  Hence :func:`task_reader._on_the_bar`.
    * the scroll's bottom-left roll shades into a 26 px blob that survives the
      ink filters as a "line" BELOW the text block.  The progress probe takes
      the bottom-most line, so it read the blob; and the location scan runs
      bottom-up until the first non-location, so the blob ended it before
      "Toontown Central" -- which left the location in ``leftover``, where the
      wrapped-DEFEAT-target join glued it onto "3 Cashbots".  A cog name of
      "Cashbots ToontownCentral" snaps to nothing, and a hunt with no name is
      HOME_ANY.  Hence :func:`task_reader._reaches_middle`.
    """

    @classmethod
    def setUpClass(cls):
        from ttbot.tasks import task_reader as tr
        try:
            cls.pages = [
                tr.read_task_page(_load(p)) for p in PART_FILLED_REFERENCES
            ]
        except Exception as exc:                # no OCR backend installed
            raise unittest.SkipTest(f"task OCR unavailable: {exc!r}")
        if any(len(s) < 2 or s[1].task is None for s in cls.pages):
            raise unittest.SkipTest("the WANTED card did not read")
        cls.wanted = [page[1].task for page in cls.pages]

    def test_the_bar_reads_at_every_fill(self):
        self.assertEqual(
            [t.progress for t in self.wanted], [(1, 3), (2, 3)]
        )

    def test_the_target_is_not_glued_to_the_location(self):
        for task in self.wanted:
            self.assertEqual(task.cog, "Cashbot")
            self.assertEqual(task.count, 3)
            self.assertIn("3 Cashbots", task.raw_lines)

    def test_the_location_survives_as_a_location(self):
        for task in self.wanted:
            self.assertEqual(task.location.playground, "Toontown Central")

    def test_the_roll_shadow_is_not_read_as_a_line(self):
        """Four lines on the card, and none of them scroll furniture."""
        for task in self.wanted:
            self.assertEqual(
                task.raw_lines[:2], ["WANTED", "3 Cashbots"], task.raw_lines
            )
            self.assertEqual(len(task.raw_lines), 4, task.raw_lines)

    def test_it_hunts_cashbots_and_not_every_cog(self):
        from ttbot.tasks import task_resolver
        for task in self.wanted:
            dest = task_resolver.resolve(task)
            self.assertTrue(dest.resolvable, dest.reason)
            label, allowed = task_resolver.homing_spec(
                dest.cog_spec.name, dest.cog_spec.dept)
            self.assertEqual(label, "Cashbot")
            self.assertNotEqual(label, task_resolver.HOME_ANY)
            self.assertIn("Bean Counter", allowed)

    def test_the_hunt_starts_from_what_the_card_already_banks(self):
        """The executor's tally is seeded from the bar, not from zero."""
        from ttbot.mission import task_missions
        from ttbot.tasks import task_resolver
        for task, banked in zip(self.wanted, (1, 2)):
            plan = task_missions.build_task_mission(
                task_resolver.resolve(task),
                start_on_street=True, current_graph="punchlineplace",
            )
            self.assertEqual(plan.defeat_count, 3)
            self.assertTrue(plan.count_known)
            self.assertEqual(task.progress[0], banked)


@unittest.skipUnless(FISHING_REFERENCE.exists(), "fishing page capture missing")
class RecoverByActivityTests(unittest.TestCase):
    """"Recover 4 Goldfish by: Fishing" -- read in order to route it CORRECTLY.

    The card is headed RECOVER and laid out exactly like a cog recover, so an
    unrecognised "by:" makes it a cog recover whose source did not snap --
    which is a GENERIC hunt, and sends the toon to farm a street for an item
    no cog carries.  That is what reading the label buys, and it bought a
    refusal until fishing was implemented (2026-08-03, `fishing_session.py`).

    It still buys a refusal for every OTHER activity -- see
    ``test_an_unrecognised_activity_is_still_refused`` below, and the resolver
    half in `test_fishing_pipeline.py`.  The two lists are deliberately
    separate (``task_vocab.ACTIVITIES`` vs ``SUPPORTED_ACTIVITIES``): a word
    the reader knows is not a task the bot can do.
    """

    @classmethod
    def setUpClass(cls):
        from ttbot.tasks import task_reader as tr
        try:
            slots = tr.read_task_page(_load(FISHING_REFERENCE))
        except Exception as exc:                # no OCR backend installed
            raise unittest.SkipTest(f"task OCR unavailable: {exc!r}")
        if not slots or slots[0].task is None:
            raise unittest.SkipTest("no card read off the fishing page")
        cls.task = slots[0].task

    def test_kind_is_its_own(self):
        self.assertEqual(self.task.kind, "RECOVER_ACTIVITY")

    def test_a_fishing_card_is_marked_SUPPORTED(self):
        """It was ``supported=False`` until the bot could fish (2026-08-03)."""
        self.assertTrue(self.task.supported)

    def test_an_unrecognised_activity_is_still_refused(self):
        """The point of the label survives the one activity that now runs.

        Same card, same layout, a different word after "by:" -- and it must
        still be refused rather than fall through to the generic cog hunt.
        """
        import copy

        from ttbot.tasks import task_reader as tr
        from ttbot.tasks import task_resolver
        other = copy.deepcopy(self.task)
        other.activity = "Gardening"
        other.supported = other.activity in tr.vocab.SUPPORTED_ACTIVITIES
        self.assertFalse(other.supported)
        dest = task_resolver.resolve(other)
        self.assertFalse(dest.resolvable)
        self.assertIn("gardening", dest.reason)

    def test_the_activity_is_named(self):
        self.assertEqual(self.task.activity, "Fishing")
        self.assertIn("Goldfish", self.task.item)

    def test_no_cog_was_invented_from_the_activity(self):
        self.assertIsNone(self.task.cog)

    def test_the_progress_bar_still_reads(self):
        self.assertEqual(self.task.progress, (0, 4))

    def test_it_resolves_to_a_dock_or_says_which_label_is_missing(self):
        """Against the LIVE graphs.json, so this tracks the real pond.

        Whichever way it goes it must be actionable: a resolved dock names its
        two nodes, and a refusal names the label a human has to go and graph.
        Asserting only one of those would break the day the pond is graphed.
        """
        from ttbot.tasks import task_resolver
        dest = task_resolver.resolve(self.task)
        self.assertEqual(dest.target_kind, task_resolver.DOCK)
        if dest.resolvable:
            self.assertIsNotNone(dest.dock_node)
            self.assertIsNotNone(dest.fisherman_node)
        else:
            self.assertIn("no node labelled", dest.reason)
            self.assertIn("Graph Studio", dest.reason)

    def test_it_round_trips_through_the_injection_schema(self):
        from ttbot.tasks import scripted_tasks
        back = scripted_tasks.task_from_json(
            scripted_tasks.task_to_json(self.task))
        self.assertEqual(back.kind, "RECOVER_ACTIVITY")
        self.assertEqual(back.activity, "Fishing")
        self.assertTrue(back.supported)


class TasksPagePredicateTests(unittest.TestCase):
    def test_is_tasks_page_is_false_on_a_blank_frame(self):
        import numpy as np

        from ttbot.tasks.live_task_reader import is_tasks_page

        self.assertFalse(is_tasks_page(None))
        self.assertFalse(is_tasks_page(np.zeros((600, 800, 3), np.uint8)))

    @unittest.skipUnless(REFERENCE.exists(), "ToonTasks page capture missing")
    def test_is_tasks_page_is_true_on_the_real_page(self):
        from ttbot.tasks.live_task_reader import is_tasks_page

        self.assertTrue(is_tasks_page(_load()))

    def test_other_book_pages_are_rejected(self):
        """The predicate must not let _click_until stop on the wrong page."""
        import cv2 as cv

        from ttbot.tasks.live_task_reader import is_tasks_page

        ui = REFERENCE_UI
        others = [
            ui / "gag_page_schticker_book.png",
            ui / "return_to_pg" / "map_page_in_playground.png",
            ui / "return_to_pg" / "ttr-screenshot-Fri-Jul-24-06-16-40-2026-26467.png",
        ]
        checked = 0
        for path in others:
            if not path.exists():
                continue
            checked += 1
            self.assertFalse(is_tasks_page(cv.imread(str(path))), str(path))
        if not checked:
            self.skipTest("no other book-page captures")


@unittest.skipUnless(REFERENCE.exists(), "ToonTasks page capture missing")
class PosterColourTests(unittest.TestCase):
    """classify_posters: the pure-CV completion probe (colour only, no OCR).

    The census exists so a believed-complete task's verification does not
    have to wait for -- or survive -- the OCR parse: a page whose EVERY
    poster is the pale-green turn-in card is the single supported task
    finished.  The 1_of_3 fixture is the page that forbids anything looser: a
    green card sits right above a still-running cream hunt.
    """

    def _classify(self, path):
        from ttbot.tasks import task_reader as tr
        return [is_complete for _box, is_complete in
                tr.classify_posters(_load(path))]

    def test_a_finished_tasks_poster_reads_complete(self):
        self.assertEqual(self._classify(COMPLETE_REFERENCE), [True])
        self.assertEqual(self._classify(COMPLETE_BUILDING_REFERENCE), [True])

    def test_active_posters_read_cream(self):
        self.assertEqual(self._classify(REFERENCE), [False])
        self.assertEqual(self._classify(DELIVER_REFERENCE), [False])
        self.assertEqual(self._classify(RECOVER_REFERENCE), [False])
        self.assertEqual(self._classify(TWO_CARD_REFERENCE), [False, False])

    def test_a_green_card_beside_a_running_hunt_is_not_all_green(self):
        """The page that makes 'any green card = done' WRONG: the green card
        is some other task's turn-in and the cream card is still hunting."""
        for path in PART_FILLED_REFERENCES:
            self.assertEqual(self._classify(path), [True, False], str(path))

    def test_empty_and_none_frames_are_safe(self):
        import numpy as np

        from ttbot.tasks import task_reader as tr
        self.assertEqual(tr.classify_posters(None), [])
        self.assertEqual(
            tr.classify_posters(np.zeros((600, 800, 3), np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
