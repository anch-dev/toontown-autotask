"""Tests + backend bake-off for the task-panel reader.

Ground truth is hand-encoded from the reference images in
reference_ui/tasks/ (user-confirmed pixel-accurate for the two 800x600
Realms fixtures; the rest are parser goldens at odd resolutions).

Run tests:     python -m unittest test_task_reader
Run bake-off:  python test_task_reader.py --bakeoff
"""

from __future__ import annotations

import sys
import unittest

from ttbot.paths import REFERENCE_UI
from pathlib import Path
from unittest import mock

import cv2 as cv
import numpy as np

from ttbot.tasks import task_reader as tr
from ttbot.tasks import task_vocab as vocab
TASKS = REFERENCE_UI / 'tasks'
FIXTURE_4SLOT = TASKS / 'ttrealms-screenshot-2026-07-22-00-10-48-75326.png'
FIXTURE_1SLOT = TASKS / 'ttrealms-screenshot-2026-07-22-00-38-56-179579.png'

PADDLE = tr.PaddleOcrReader.available()


def _load(name: str, crop=None) -> np.ndarray:
    img = cv.imread(str(TASKS / name))
    assert img is not None, f'missing reference image {name}'
    if crop:
        img = img[crop[1]:crop[3], crop[0]:crop[2]]
    return img


def _examples0_card(index: int) -> np.ndarray:
    cards = tr.extract_cards(_load('examples0.webp'))
    assert len(cards) == 4, f'expected 4 cards in examples0, got {len(cards)}'
    return cards[index]


# ---------------------------------------------------------------------------
# Hand-encoded goldens.
#   parsed  - expected Task.raw_lines (header first, then (y, x) order);
#             the wrapped DEFEAT target appears joined, as the parser emits.
#   raw     - expected per-found-line text for raw OCR (wrapped lines split);
#             None means identical to `parsed`.
#   fuzzy   - indices into `parsed` compared fuzzily (>= threshold ratio):
#             open-vocabulary lines where raw OCR wobble is acceptable.
#   fields  - exact Task attribute expectations.
# ---------------------------------------------------------------------------
GOLDENS = [
    dict(
        name='wanted_bloodsuckers',
        image=('6_bloodsuckers.jpg', None),
        parsed=['WANTED', '6 Bloodsuckers', 'In Toontown Central',
                '3 of 6 defeated'],
        raw=None,
        fuzzy=[],
        fields=dict(kind='DEFEAT_COG', cog='Bloodsucker', count=6,
                    progress=(3, 6), supported=True),
        location=dict(playground='Toontown Central'),
    ),
    dict(
        name='recover_key',
        image=('key_from_legal_eagle.webp', None),
        parsed=['RECOVER', 'from:', 'Legal Eagles', 'A Key', 'Anywhere'],
        raw=None,
        fuzzy=[2, 3],            # blurry webp: cog caption + item caption
        fields=dict(kind='RECOVER', cog='Legal Eagle', supported=True),
        location=dict(anywhere=True),
        fuzzy_fields=dict(item='A Key'),
    ),
    dict(
        name='defeat_buildings',
        image=('25-10-11_toonnewshascompetition.webp', (0, 0, 560, 330)),
        parsed=['DEFEAT', '7 Five+ Story Lawbot Buildings', 'Polar Place',
                'The Brrrgh'],
        raw=['DEFEAT', '7 Five+ Story Lawbot', 'Buildings', 'Polar Place',
             'The Brrrgh'],
        fuzzy=[],
        fields=dict(kind='DEFEAT_BUILDING', count=7, stories=5,
                    dept='Lawbot', supported=False),
        location=dict(street='Polar Place', playground='The Brrrgh'),
    ),
    dict(
        name='visit_blake_ice',
        image=('25-10-11_toonnewshascompetition.webp', (150, 300, 720, 716)),
        parsed=['VISIT', 'Blake Ice', 'The Chattering Chronicle',
                'Sleet Street', 'The Brrrgh'],
        raw=None,
        fuzzy=[],
        fields=dict(kind='VISIT', npc='Blake Ice', supported=True),
        location=dict(building='The Chattering Chronicle',
                      street='Sleet Street', playground='The Brrrgh'),
    ),
    dict(
        name='examples0_140_cogs',
        image=('examples0.webp', 'card0'),
        parsed=['WANTED', '140 Level 10+ Cogs', 'Anywhere',
                '14 of 140 defeated'],
        raw=None,
        fuzzy=[],
        fields=dict(kind='DEFEAT_COG', cog='Cogs', count=140, min_level=10,
                    progress=(14, 140), supported=True),
        location=dict(anywhere=True),
    ),
    dict(
        name='examples0_40_cogs',
        image=('examples0.webp', 'card1'),
        parsed=['WANTED', '40 Level 12+ Cogs', 'Anywhere',
                '1 of 40 defeated'],
        raw=None,
        fuzzy=[],
        fields=dict(kind='DEFEAT_COG', cog='Cogs', count=40, min_level=12,
                    progress=(1, 40), supported=True),
        location=dict(anywhere=True),
    ),
    dict(
        name='examples0_skelecogs',
        image=('examples0.webp', 'card2'),
        parsed=['WANTED', '36 Level 10+ Skelecogs', 'Cashbot HQ',
                '2 of 36 defeated'],
        raw=None,
        fuzzy=[],
        fields=dict(kind='DEFEAT_COG', cog='Skelecogs', count=36,
                    min_level=10, progress=(2, 36), supported=True),
        location=dict(playground='Cashbot HQ'),
    ),
    dict(
        name='examples0_corporate_raiders',
        image=('examples0.webp', 'card3'),
        parsed=['WANTED', '40 Corporate Raiders', 'Anywhere',
                '0 of 40 defeated'],
        raw=None,
        fuzzy=[],
        fields=dict(kind='DEFEAT_COG', cog='Corporate Raider', count=40,
                    progress=(0, 40), supported=True),
        location=dict(anywhere=True),
    ),
    dict(
        name='complete_trolley',
        image=(FIXTURE_4SLOT.name, (143, 133, 390, 318)),
        parsed=['COMPLETE', 'Return to:', 'Ride On The Trolley',
                'HQ Officer', 'Toon HQ', 'Any Street', 'Any Neighborhood'],
        raw=None,
        fuzzy=[1, 2, 3],         # tiny 800x600 captions; ':' dots are
                                 # below the line finder's component floor
        fields=dict(kind='COMPLETE', supported=True),
        location=dict(any_street=True, any_neighborhood=True, toon_hq=True),
        fuzzy_fields=dict(npc='HQ Officer', summary='Ride On The Trolley'),
    ),
]


def _golden_image(spec) -> np.ndarray:
    name, crop = spec['image']
    if isinstance(crop, str) and crop.startswith('card'):
        return _examples0_card(int(crop[4:]))
    return _load(name, crop)


def _norm(text: str) -> str:
    return ' '.join(''.join(c.lower() for c in text
                            if c.isalnum() or c in " +'").split())


def _ratio(a: str, b: str) -> float:
    try:
        from rapidfuzz import fuzz
        return fuzz.ratio(_norm(a), _norm(b))
    except ImportError:
        import difflib
        return 100.0 * difflib.SequenceMatcher(
            None, _norm(a), _norm(b)).ratio()


def setUpModule():
    missing = [w for w in tr.HEADER_WORDS
               if not (tr.HEADER_DIR / f'{w.lower()}.png').is_file()]
    if missing:
        tr.harvest_headers()


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

class TestVocab(unittest.TestCase):
    def test_plurals(self):
        self.assertEqual(vocab.plural_cog('Bloodsucker'), 'Bloodsuckers')
        self.assertEqual(vocab.plural_cog('Flunky'), 'Flunkies')
        self.assertEqual(vocab.plural_cog('Yesman'), 'Yesmen')
        self.assertEqual(vocab.plural_cog('The Mingler'), 'Minglers')
        self.assertEqual(vocab.plural_cog('Money Bags'), 'Money Bags')
        self.assertEqual(vocab.COG_PLURALS['Legal Eagles'], 'Legal Eagle')

    def test_cog_count(self):
        self.assertEqual(len(vocab.COG_NAMES), 32)

    def test_building_names_filters_placeholders(self):
        names = vocab.building_names()
        self.assertIn('Toon HQ', names)
        self.assertNotIn('nameless0', names)
        self.assertNotIn('HQdoor0', names)

    def test_building_names_missing_file(self):
        self.assertEqual(
            vocab.building_names(Path('does-not-exist.json')), [])

    def test_target_candidates(self):
        cands = vocab.cog_target_candidates()
        self.assertIn('Bloodsuckers', cands)
        self.assertIn('Level 10+ Cogs', cands)
        self.assertIn('Level 12+ Skelecogs', cands)
        builds = vocab.building_target_candidates()
        self.assertIn('Five+ Story Lawbot Buildings', builds)
        self.assertIn('Two+ Story Buildings', builds)

    def test_location_candidates(self):
        cands = vocab.location_line_candidates()
        for expected in ('Anywhere', 'Any Street', 'Toon HQ',
                         'In Toontown Central', 'Sleet Street',
                         'Cashbot HQ', "Donald's Dreamland"):
            self.assertIn(expected, cands)


# ---------------------------------------------------------------------------
# Pure parsing helpers
# ---------------------------------------------------------------------------

class TestParseTarget(unittest.TestCase):
    def _task(self, text):
        task = tr.Task(kind='DEFEAT_COG')
        tr._parse_target(text, task)
        return task

    def test_cog_plural(self):
        task = self._task('6 Bloodsuckers')
        self.assertEqual((task.count, task.cog), (6, 'Bloodsucker'))

    def test_level_generic(self):
        task = self._task('140 Level 10+ Cogs')
        self.assertEqual(
            (task.count, task.min_level, task.cog), (140, 10, 'Cogs'))

    def test_skelecogs(self):
        task = self._task('36 Level 10+ Skelecogs')
        self.assertEqual(task.cog, 'Skelecogs')

    def test_building(self):
        task = self._task('7 Five+ Story Lawbot Buildings')
        self.assertEqual(task.kind, 'DEFEAT_BUILDING')
        self.assertFalse(task.supported)
        self.assertEqual((task.count, task.stories, task.dept),
                         (7, 5, 'Lawbot'))

    def test_building_no_dept(self):
        task = self._task('2 Two+ Story Buildings')
        self.assertEqual(task.kind, 'DEFEAT_BUILDING')
        self.assertEqual((task.stories, task.dept), (2, None))

    def test_an_unreadable_target_is_kept_but_not_run(self):
        """FM-71: the WANTED target vocabulary is CLOSED.

        Live 2026-08-05 a card came back ``raw_lines=["Box O' Crayons",
        'No OK']`` -- header confidence 0.0, no count, no progress bar -- and
        was published as a runnable ``DEFEAT_COG cog='No OK'``.  The resolver
        could not place that on any street, fell through to "generic cogs:
        any street works", and the bot burned its whole reset budget on Loopy
        Lane hunting a task that does not exist.
        """
        task = tr.Task(kind='DEFEAT_COG')
        tr._parse_target('No OK', task, strict=True)
        self.assertEqual(task.cog, 'No OK')     # kept, for the dashboard
        self.assertFalse(task.supported)        # but never driven

    def test_a_real_target_stays_supported_under_the_same_rule(self):
        for text in ('6 Bloodsuckers', '3 Cogs', '2 Cold Callers',
                     '140 Level 10+ Cogs', '4 Sellbots'):
            with self.subTest(target=text):
                task = tr.Task(kind='DEFEAT_COG')
                tr._parse_target(text, task, strict=True)
                self.assertTrue(task.supported, text)
                self.assertIsNotNone(task.cog)

    def test_a_recover_source_that_does_not_read_stays_a_generic_hunt(self):
        """The asymmetry FM-28 established, and this must not break it.

        A RECOVER card with an unreadable ``from:`` caption is still a real
        task -- a generic hunt is what most of them mean -- so only the WANTED
        target line refuses.
        """
        task = tr.Task(kind='RECOVER')
        tr._parse_cog_source('Something Unreadable', task)
        self.assertTrue(task.supported)


class TestParseCogSource(unittest.TestCase):
    """The RECOVER card's "from:" caption -- the WANTED language, articled."""

    def _task(self, text):
        task = tr.Task(kind='RECOVER')
        tr._parse_cog_source(text, task)
        return task

    def test_generic_cogs(self):
        """The card this whole vocabulary exists for; it read 'Big Wigs'."""
        self.assertEqual(self._task('The Cogs').cog, 'Cogs')

    def test_specific_suit_keeps_its_plural_mapping(self):
        self.assertEqual(self._task('Legal Eagles').cog, 'Legal Eagle')

    def test_department(self):
        self.assertEqual(self._task('The Sellbots').cog, 'Sellbot')

    def test_level_gated_generic(self):
        task = self._task('The Level 4+ Cogs')
        self.assertEqual((task.cog, task.min_level), ('Cogs', 4))

    def test_a_suit_whose_name_starts_with_the_article_survives(self):
        """'The Mingler' is a NAME; stripping its article loses the cog."""
        self.assertEqual(self._task('The Mingler').cog, 'The Mingler')
        self.assertEqual(self._task('Minglers').cog, 'The Mingler')

    def test_source_candidates_cover_both_forms(self):
        cands = vocab.cog_source_candidates()
        for expected in ('The Cogs', 'Cogs', 'Legal Eagles', 'The Sellbots',
                         'Sellbots', 'The Level 4+ Cogs'):
            self.assertIn(expected, cands)

    def test_the_generic_source_reads_closer_than_any_suit_name(self):
        """The snap must prefer 'The Cogs' over the old vocabulary's answer."""
        got, _ = tr._snap('The Cog', vocab.cog_source_candidates())
        self.assertEqual(got, 'The Cogs')


class TestProgressPattern(unittest.TestCase):
    """"N of M <verb>" has to survive two OCR habits seen on real bars."""

    def _read(self, text):
        m = tr._PROGRESS_RE.search(text)
        return None if m is None else (tr._as_int(m.group(1)),
                                       tr._as_int(m.group(2)), m.group(3))

    def test_clean_bars(self):
        self.assertEqual(self._read('0 of 2 defeated'), (0, 2, 'defeated'))
        self.assertEqual(self._read('14 of 140 defeated'), (14, 140, 'defeated'))

    def test_a_zero_read_as_the_letter_o(self):
        self.assertEqual(self._read('O of 4 recovered'), (0, 4, 'recovered'))

    def test_the_space_after_of_swallowed(self):
        """The real capture: 'O of4 recovered' on the fishing card.

        Rejecting it sent the line to the rendered-line fallback, which guessed
        '0 of 1' -- and a WRONG N/M is worse than none, because VERIFY trusts
        the book over its own tally.
        """
        self.assertEqual(self._read('O of4 recovered'), (0, 4, 'recovered'))

    def test_a_line_that_is_not_a_progress_bar(self):
        self.assertIsNone(self._read('6 Bloodsuckers'))
        self.assertIsNone(self._read('Toontown Central'))


class TestLabelKinds(unittest.TestCase):
    """The icon-band label is what says which kind a card is."""

    def test_every_label_maps_to_a_kind(self):
        self.assertEqual(tr.LABEL_KINDS[vocab.FROM_LABEL], 'RECOVER')
        self.assertEqual(tr.LABEL_KINDS[vocab.TO_LABEL], 'DELIVER')
        self.assertEqual(tr.LABEL_KINDS[vocab.RETURN_TO_LABEL], 'COMPLETE')
        self.assertEqual(tr.LABEL_KINDS[vocab.BY_LABEL], 'RECOVER_ACTIVITY')

    def test_every_labelled_kind_takes_captions(self):
        for kind in tr.LABEL_KINDS.values():
            self.assertIn(kind, tr.CAPTIONED_KINDS, kind)

    def test_no_labelled_kind_is_left_to_the_header_templates(self):
        for kind in tr.LABEL_KINDS.values():
            self.assertNotIn(kind, tr.UNLABELLED_HEADERS, kind)

    def test_a_by_card_is_headed_recover_like_a_cog_one(self):
        """Which is why only the label separates them."""
        self.assertEqual(tr.KIND_HEADING['RECOVER_ACTIVITY'], 'RECOVER')
        self.assertIn('RECOVER', tr.HEADER_WORDS)
        self.assertNotIn('RECOVER_ACTIVITY', tr.HEADER_WORDS)

    def test_the_by_label_does_not_snap_onto_the_others(self):
        """'by' has no business becoming 'to:' -- which is what it used to do
        through the rendered-line fallback, making a fishing card a DELIVER."""
        got, _ = tr._snap('by', [vocab.FROM_LABEL, vocab.RETURN_TO_LABEL,
                                 vocab.TO_LABEL])
        self.assertIsNone(got)
        got, _ = tr._snap('by', list(tr.LABEL_KINDS))
        self.assertEqual(got, vocab.BY_LABEL)


class TestApplyLocation(unittest.TestCase):
    def test_literals_and_vocab(self):
        loc = tr.Location()
        for text in ('Anywhere', 'Any Street', 'Any Neighborhood',
                     'Toon HQ', 'Sleet Street', 'The Brrrgh'):
            self.assertTrue(tr._apply_location(loc, text))
        self.assertTrue(loc.anywhere and loc.any_street
                        and loc.any_neighborhood and loc.toon_hq)
        self.assertEqual(loc.street, 'Sleet Street')
        self.assertEqual(loc.playground, 'The Brrrgh')

    def test_in_playground_and_hq(self):
        loc = tr.Location()
        self.assertTrue(tr._apply_location(loc, 'In Toontown Central'))
        self.assertEqual(loc.playground, 'Toontown Central')
        loc2 = tr.Location()
        self.assertTrue(tr._apply_location(loc2, 'Cashbot HQ'))
        self.assertEqual(loc2.playground, 'Cashbot HQ')

    def test_playground_is_a_location_line_not_part_of_the_building(self):
        """The street slot of a card for a building IN the playground.

            VISIT / Professor Pete / Toontown School House / Playground /
            Toontown Central

        Unrecognised, the bottom-up location scan stops at "Playground" and
        `claim_building` swallows it as the last body line -- which is exactly
        what happened live on 2026-08-06: the card read
        ``building='Toonfown School House Playground'``, 75.5 against the real
        name and two and a half points under the 78 cutoff, so the bot refused
        it at Toon HQ three runs running and stood down on the repeat guard.

        It sets nothing: the playground's own name is the line below it.  It
        must NOT set ``street``, which is a graphs.json key downstream.
        """
        loc = tr.Location()
        self.assertTrue(tr._apply_location(loc, 'Playground'))
        self.assertIsNone(loc.street)
        self.assertIsNone(loc.playground)
        self.assertTrue(tr._apply_location(loc, 'Toontown Central'))
        self.assertEqual(loc.playground, 'Toontown Central')

    def test_the_school_house_card_resolves_end_to_end(self):
        """The live card, with its OCR damage, all the way to a destination."""
        from ttbot.tasks.task_resolver import resolve
        loc = tr.Location(building='Toonfown School House')
        for text in ('Playground', 'Toontown Central'):
            self.assertTrue(tr._apply_location(loc, text))
        task = tr.Task(kind='VISIT', npc='Professor Pete', location=loc)
        dest = resolve(task)
        self.assertTrue(dest.resolvable, dest.reason)
        self.assertEqual(dest.building, 'Toontown School House')
        self.assertEqual(dest.street, 'ttc')

    def test_unknown(self):
        self.assertFalse(tr._apply_location(tr.Location(), 'Blake Ice'))


class TestSnap(unittest.TestCase):
    def test_near_miss_cog(self):
        got, ratio = tr._snap('Bloodsuckerz',
                              list(vocab.COG_PLURALS))
        self.assertEqual(got, 'Bloodsuckers')
        self.assertGreater(ratio, 0.85)

    def test_near_miss_location(self):
        got, _ = tr._snap('In Toontown Centrai',
                          vocab.location_line_candidates())
        self.assertEqual(got, 'In Toontown Central')

    def test_no_swallow_unknown_building(self):
        # open-vocabulary text must NOT snap onto the partial building list
        got, _ = tr._snap('The Chattering Chronicle',
                          vocab.building_names(), cutoff=85.0)
        self.assertIsNone(got)

    def test_junk_does_not_snap(self):
        got, _ = tr._snap('xqzw', vocab.location_line_candidates())
        self.assertIsNone(got)


# ---------------------------------------------------------------------------
# Rendered-line machinery (deterministic, no fixtures needed)
# ---------------------------------------------------------------------------

class TestRenderedMachinery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = tr.RenderedLineReader()

    def _strip(self, text, h=26):
        master = self.reader.renderer.master(text)
        s = h / master.shape[0]
        img = cv.resize(master, (round(master.shape[1] * s), h),
                        interpolation=cv.INTER_AREA)
        return cv.copyMakeBorder(img, 3, 3, 3, 3, cv.BORDER_CONSTANT,
                                 value=255)

    def test_read_number(self):
        num, conf = self.reader.read_number(self._strip('140'))
        self.assertEqual(num, 140)
        self.assertGreater(conf, 0.7)

    def test_read_number_rejects_letters(self):
        num, _ = self.reader.read_number(self._strip('Bloodsuckers'))
        self.assertIsNone(num)

    def test_read_progress(self):
        text, conf = self.reader.read_progress(self._strip('3 of 6 defeated'))
        self.assertEqual(text, '3 of 6 defeated')
        self.assertGreater(conf, 0.6)

    def test_whole_line(self):
        strip = self._strip('In Toontown Central')
        text, score = self.reader.best_whole_line(
            strip, vocab.location_line_candidates())
        self.assertEqual(text, 'In Toontown Central')
        self.assertGreater(score, 0.8)

    def test_counted(self):
        text, conf = self.reader.read_counted(
            self._strip('40 Corporate Raiders'),
            vocab.cog_target_candidates())
        self.assertEqual(text, '40 Corporate Raiders')
        self.assertGreater(conf, 0.5)


# ---------------------------------------------------------------------------
# Slot geometry + occupancy on the 800x600 fixtures
# ---------------------------------------------------------------------------

class TestSlotGeometry(unittest.TestCase):
    def test_four_slot_markers(self):
        markers = tr.detect_slot_markers(cv.imread(str(FIXTURE_4SLOT)))
        self.assertEqual(sorted(markers), [1, 2, 3, 4])
        for slot, (ex, ey) in {1: (169, 173), 2: (169, 353),
                               3: (444, 173), 4: (444, 353)}.items():
            cx, cy = markers[slot]
            self.assertLess(abs(cx - ex), 4, f'slot {slot} x')
            self.assertLess(abs(cy - ey), 4, f'slot {slot} y')

    def test_single_slot_marker(self):
        markers = tr.detect_slot_markers(cv.imread(str(FIXTURE_1SLOT)))
        self.assertEqual(sorted(markers), [1])

    def test_slot_roi_bounds(self):
        frame = cv.imread(str(FIXTURE_4SLOT))
        markers = tr.detect_slot_markers(frame)
        for marker in markers.values():
            x0, y0, x1, y1 = tr.slot_roi(marker, frame.shape)
            self.assertTrue(0 <= x0 < x1 <= frame.shape[1])
            self.assertTrue(0 <= y0 < y1 <= frame.shape[0])


class TestOccupancy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reader = tr.CompositeReader(tr.RenderedLineReader())
        cls.four = tr.read_task_panel(cv.imread(str(FIXTURE_4SLOT)), reader)
        cls.one = tr.read_task_panel(cv.imread(str(FIXTURE_1SLOT)), reader)

    def test_four_slot_occupancy(self):
        self.assertEqual([r.slot for r in self.four], [1, 2, 3, 4])
        self.assertEqual([r.occupied for r in self.four],
                         [True, False, False, False])

    def test_empty_slots_have_no_task(self):
        for reading in self.four[1:]:
            self.assertIsNone(reading.task)

    def test_occupied_slot_parses_complete(self):
        task = self.four[0].task
        self.assertIsNotNone(task)
        self.assertEqual(task.kind, 'COMPLETE')
        self.assertEqual(task.slot, 1)

    def test_single_slot_fixture(self):
        self.assertEqual([r.slot for r in self.one], [1])
        self.assertFalse(self.one[0].occupied)


# ---------------------------------------------------------------------------
# Line finder
# ---------------------------------------------------------------------------

class TestLineFinder(unittest.TestCase):
    def test_bloodsuckers_lines(self):
        card = tr.normalize_card(_load('6_bloodsuckers.jpg'))
        lines = tr.find_lines(card)
        self.assertEqual(len(lines), 4)
        ys = [line.y0 for line in lines]
        self.assertEqual(ys, sorted(ys))
        # icon must not pollute line finding
        self.assertEqual(len(card.icon_boxes), 1)
        icon = card.icon_boxes[0]
        for line in lines:
            self.assertFalse(icon[0] < line.cx < icon[2]
                             and icon[1] < line.cy < icon[3],
                             'line found inside the icon portrait')

    def test_progress_bar_line_found(self):
        card = tr.normalize_card(_load('6_bloodsuckers.jpg'))
        self.assertIsNotNone(card.bar_box)
        lines = tr.find_lines(card)
        self.assertTrue(any(tr._inside(l, card.bar_box) for l in lines),
                        'no text line found over the green progress bar')

    def test_keyfrom_lines(self):
        card = tr.normalize_card(_load('key_from_legal_eagle.webp'))
        self.assertEqual(len(tr.find_lines(card)), 5)
        self.assertEqual(len(card.icon_boxes), 2)

    def test_complete_card_lines(self):
        card = tr.normalize_card(_load(FIXTURE_4SLOT.name,
                                       (143, 133, 390, 318)))
        self.assertEqual(len(tr.find_lines(card)), 7)
        self.assertGreater(card.green_frac, tr.GREEN_CARD_FRAC)

    def test_blank_scroll_occupancy_signals(self):
        # blank scrolls may still yield curl-shading "lines"; the occupancy
        # contract is that none of the three positive signals fire
        card = tr.normalize_card(_load(FIXTURE_4SLOT.name,
                                       (418, 133, 660, 318)))
        self.assertEqual(card.icon_boxes, [])
        self.assertIsNone(card.bar_box)
        self.assertLess(card.green_frac, tr.GREEN_CARD_FRAC)

    def test_rotated_cards_deskewed(self):
        # both rotated goldens must still yield their body lines
        for crop, expected in (((0, 0, 560, 330), 5),
                               ((150, 300, 720, 716), 5)):
            card = tr.normalize_card(
                _load('25-10-11_toonnewshascompetition.webp', crop))
            self.assertEqual(len(tr.find_lines(card)), expected)


# ---------------------------------------------------------------------------
# Whole NPC panels, cropped the way the live loop crops them
# ---------------------------------------------------------------------------

INDOOR_UI = REFERENCE_UI / 'indoor_ui'

# (file, offer index) -> the card as the resolver must see it.
PANEL_GOLDENS = [
    # The FM: the MIDDLE card's crop reaches ~8 px into the card below, so the
    # top of the next "WANTED" heading lands in it as a 6-row sliver. Live it
    # cost this card its location line and, with it, the whole card.
    ('task_panel_bossbots_sliver.png', 1,
     dict(kind='DEFEAT_COG', cog='Bossbot', count=2, supported=True),
     dict(playground='Toontown Central')),
    ('task_panel_lawbots_and_catch.png', 0,
     dict(kind='DEFEAT_COG', cog='Lawbot', count=5, supported=True),
     dict(playground='Toontown Central')),
    # A CATCH card: headed like a DEFEAT and in no target vocabulary, so the
    # strict rule must refuse it (FM-71) rather than hunt a cog called "Fish".
    ('task_panel_lawbots_and_catch.png', 2,
     dict(kind='DEFEAT_COG', supported=False),
     dict(anywhere=True)),
    ('task_panel_pencil_pushers.png', 2,
     dict(kind='DEFEAT_COG', cog='Pencil Pusher', count=2, supported=True),
     dict(anywhere=True)),
    ('task_panel_five_cogs.png', 2,
     dict(kind='DEFEAT_COG', cog='Cogs', count=5, supported=True),
     dict(playground='Toontown Central')),
]


def _panel_card(name: str, index: int):
    from ttbot.indoor import indoor_ui
    frame = cv.imread(str(INDOOR_UI / name))
    assert frame is not None, f'missing reference image {name}'
    panel = indoor_ui.detect_task_panel(frame)
    x0, y0, x1, y1 = panel.offers[index].card_box
    return frame[y0:y1, x0:x1]


class PanelCropTests(unittest.TestCase):
    """The crop the panel hands the reader carries a NEIGHBOUR's ink."""

    def test_the_next_cards_heading_lands_in_the_middle_crop(self):
        card = tr.normalize_card(
            _panel_card('task_panel_bossbots_sliver.png', 1))
        lines = tr.find_lines(card)
        ch = card.bgr.shape[0]
        typical = float(np.median([l.h for l in lines]))
        slivers = [l for l in lines if l.y1 >= ch - tr._EDGE_SLIVER_PX]
        self.assertEqual(len(slivers), 1, 'expected one bottom-edge sliver')
        self.assertTrue(tr._edge_sliver(slivers[0], ch, typical))
        # ... and nothing this card actually says is mistaken for one
        for line in lines:
            if line is slivers[0]:
                continue
            with self.subTest(y0=line.y0):
                self.assertFalse(tr._edge_sliver(line, ch, typical))


@unittest.skipUnless(PADDLE, 'PaddleOCR unavailable')
class NpcPanelGoldenTests(unittest.TestCase):
    """Every card an NPC offered live, read end to end off the full frame."""

    def test_panel_cards(self):
        for name, index, fields, location in PANEL_GOLDENS:
            with self.subTest(card=f'{name}[{index}]'):
                task = tr.parse_card(_panel_card(name, index))
                self.assertIsNotNone(task)
                for key, want in fields.items():
                    self.assertEqual(getattr(task, key), want, key)
                for key, want in location.items():
                    self.assertEqual(getattr(task.location, key), want, key)

    def test_the_target_line_is_not_also_a_location(self):
        """"2 Bossbots" snaps onto the Cog HQ "Bossbot HQ" at 0.73."""
        task = tr.parse_card(
            _panel_card('task_panel_bossbots_sliver.png', 1))
        assert task is not None
        self.assertEqual(task.location.playground, 'Toontown Central')
        self.assertEqual(task.raw_lines.count('Bossbot HQ'), 0)


# ---------------------------------------------------------------------------
# Header classification (harvested slab-font templates)
# ---------------------------------------------------------------------------

class TestHeaderClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = tr.HeaderClassifier()

    def _classify(self, image, words=None):
        card = tr.normalize_card(image)
        lines = tr.find_lines(card)
        self.assertTrue(lines)
        return self.classifier.classify(lines[0].strip, words)

    def test_templates_present(self):
        self.assertEqual(sorted(self.classifier.templates),
                         sorted(tr.HEADER_WORDS))

    def test_unlabelled_headers_are_decided_by_the_templates_alone(self):
        """WANTED / DEFEAT / VISIT print no icon-band label: nothing else can.

        These are the headings the matcher actually has to get right, and the
        question it is asked in `parse_card` is exactly this three-way one.
        """
        for spec in GOLDENS:
            word = spec['parsed'][0]
            if word not in tr.UNLABELLED_HEADERS:
                continue
            got, score = self._classify(_golden_image(spec),
                                        tr.UNLABELLED_HEADERS)
            self.assertEqual(got, word, spec['name'])
            self.assertGreater(score, 0.4, spec['name'])

    def test_a_labelled_cards_heading_still_corroborates_its_label(self):
        """RECOVER / COMPLETE / DELIVER are settled by the label; the heading
        is then asked only whether it agrees, not which word it is."""
        for spec in GOLDENS:
            word = spec['parsed'][0]
            if word in tr.UNLABELLED_HEADERS:
                continue
            _got, score = self._classify(_golden_image(spec), (word,))
            self.assertGreater(score, 0.4, spec['name'])

    def test_the_six_way_vote_is_why_the_question_is_narrowed(self):
        """Pins the limitation the restriction exists for.

        The slab font ships only as a Panda3D .bam, so these templates are
        harvested pixels rather than rendered text and their scores separate by
        hundredths. Adding a sixth word (DELIVER) was enough to outscore DEFEAT
        on the DEFEAT fixture. The fix is not a better matcher, it is a
        narrower question: the card itself says which words are possible.
        """
        spec = next(s for s in GOLDENS if s['name'] == 'defeat_buildings')
        wide, _ = self._classify(_golden_image(spec))
        narrow, _ = self._classify(_golden_image(spec), tr.UNLABELLED_HEADERS)
        self.assertEqual(wide, 'DELIVER')       # the unrestricted vote is wrong
        self.assertEqual(narrow, 'DEFEAT')      # the card's own question is not

    def test_cross_image_wanted(self):
        # WANTED template comes from 6_bloodsuckers; the four examples0
        # headers are an independent capture (photo of a screen)
        for i in range(4):
            word, _ = self._classify(_examples0_card(i), tr.UNLABELLED_HEADERS)
            self.assertEqual(word, 'WANTED', f'examples0 card {i}')


# ---------------------------------------------------------------------------
# Full parses (primary OCR backend)
# ---------------------------------------------------------------------------

@unittest.skipUnless(PADDLE, 'PaddleOCR not installed')
class TestFullParseOcr(unittest.TestCase):
    reader = None

    @classmethod
    def setUpClass(cls):
        cls.reader = tr.default_reader('ocr')
        cls.tasks = {}
        for spec in GOLDENS:
            cls.tasks[spec['name']] = tr.parse_card(
                _golden_image(spec), cls.reader)

    def _spec(self, name):
        return next(s for s in GOLDENS if s['name'] == name)

    def test_all_goldens(self):
        for spec in GOLDENS:
            task = self.tasks[spec['name']]
            with self.subTest(card=spec['name']):
                self.assertIsNotNone(task)
                for attr, expected in spec['fields'].items():
                    self.assertEqual(getattr(task, attr), expected,
                                     f'{spec["name"]}.{attr}')
                for attr, expected in spec.get('location', {}).items():
                    self.assertEqual(getattr(task.location, attr), expected,
                                     f'{spec["name"]}.location.{attr}')
                for attr, expected in spec.get('fuzzy_fields', {}).items():
                    got = getattr(task, attr)
                    self.assertIsNotNone(got, f'{spec["name"]}.{attr}')
                    self.assertGreaterEqual(
                        _ratio(got, expected), 75.0,
                        f'{spec["name"]}.{attr}: {got!r} !~ {expected!r}')

    def test_raw_lines(self):
        for spec in GOLDENS:
            task = self.tasks[spec['name']]
            with self.subTest(card=spec['name']):
                self.assertEqual(len(task.raw_lines), len(spec['parsed']))
                for i, (got, expected) in enumerate(
                        zip(task.raw_lines, spec['parsed'])):
                    if i in spec['fuzzy']:
                        self.assertGreaterEqual(
                            _ratio(got, expected), 70.0,
                            f'{spec["name"]} line {i}: '
                            f'{got!r} !~ {expected!r}')
                    else:
                        self.assertEqual(got, expected,
                                         f'{spec["name"]} line {i}')

    def test_open_fields_flagged_raw(self):
        # unknown building + NPC keep raw OCR text and are flagged
        task = self.tasks['visit_blake_ice']
        self.assertIn('building', task.raw_fields)
        self.assertIn('npc', task.raw_fields)
        # closed fields are never flagged
        self.assertNotIn('cog', self.tasks['wanted_bloodsuckers'].raw_fields)

    def test_confidence_populated(self):
        for spec in GOLDENS:
            task = self.tasks[spec['name']]
            self.assertGreater(task.confidence, 0.0, spec['name'])
            self.assertIn('header', task.field_confidence)


# ---------------------------------------------------------------------------
# Graceful degradation without PaddleOCR
# ---------------------------------------------------------------------------

class TestGracefulDegradation(unittest.TestCase):
    def test_auto_reader_without_paddle(self):
        with mock.patch.object(tr.PaddleOcrReader, 'available',
                               return_value=False):
            reader = tr.default_reader('auto')
        self.assertIsInstance(reader.primary, tr.RenderedLineReader)
        self.assertIsNone(reader.fallback)

    def test_ocr_backend_raises_without_paddle(self):
        with mock.patch.object(tr.PaddleOcrReader, 'available',
                               return_value=False):
            with self.assertRaises(RuntimeError):
                tr.default_reader('ocr')

    def test_render_only_parse_still_works(self):
        reader = tr.CompositeReader(tr.RenderedLineReader())
        task = tr.parse_card(_load('6_bloodsuckers.jpg'), reader)
        self.assertIsNotNone(task)
        self.assertEqual(task.kind, 'DEFEAT_COG')
        self.assertEqual(task.progress, (3, 6))
        self.assertEqual(task.location.playground, 'Toontown Central')

    def test_render_parse_deterministic(self):
        reader = tr.CompositeReader(tr.RenderedLineReader())
        image = _load('6_bloodsuckers.jpg')
        first = tr.parse_card(image, reader)
        second = tr.parse_card(image, reader)
        self.assertEqual(first.raw_lines, second.raw_lines)
        self.assertEqual(first.confidence, second.confidence)


# ---------------------------------------------------------------------------
# Engine warm-up (the startup pre-build navigate_mission runs off-thread)
# ---------------------------------------------------------------------------

class TestEngineWarmup(unittest.TestCase):
    def test_warm_up_without_paddle_returns_false_and_builds_nothing(self):
        with mock.patch.object(tr.PaddleOcrReader, 'available',
                               return_value=False), \
             mock.patch.object(tr.PaddleOcrReader, '_engine', None), \
             mock.patch.object(tr.PaddleOcrReader, '_rec_engine', None):
            self.assertFalse(tr.PaddleOcrReader.warm_up())
            self.assertIsNone(tr.PaddleOcrReader._engine)
            self.assertIsNone(tr.PaddleOcrReader._rec_engine)

    def test_warm_up_builds_both_engines_one_predict_each(self):
        fake_pipe = mock.Mock()
        fake_pipe.predict.return_value = []
        fake_rec = mock.Mock()
        fake_rec.predict.return_value = []
        with mock.patch.object(tr.PaddleOcrReader, 'available',
                               return_value=True), \
             mock.patch.object(tr.PaddleOcrReader, '_get_engine',
                               return_value=fake_pipe), \
             mock.patch.object(tr.PaddleOcrReader, '_get_rec_engine',
                               return_value=fake_rec), \
             mock.patch.object(tr.PaddleOcrReader, '_rec_broken', False):
            self.assertTrue(tr.PaddleOcrReader.warm_up())
            self.assertFalse(tr.PaddleOcrReader._rec_broken)
        self.assertEqual(fake_pipe.predict.call_count, 1)
        self.assertEqual(fake_rec.predict.call_count, 1)

    def test_warm_up_pipeline_failure_records_reason_not_raises(self):
        fake = mock.Mock()
        fake.predict.side_effect = RuntimeError('kernel init died')
        with mock.patch.object(tr.PaddleOcrReader, 'available',
                               return_value=True), \
             mock.patch.object(tr.PaddleOcrReader, '_get_engine',
                               return_value=fake), \
             mock.patch.object(tr.PaddleOcrReader, 'unavailable_reason', None):
            self.assertFalse(tr.PaddleOcrReader.warm_up())
            self.assertIn('kernel init died',
                          tr.PaddleOcrReader.unavailable_reason)

    def test_warm_up_rec_failure_alone_demotes_not_fails(self):
        """A broken rec predictor must not report OCR as unavailable -- the
        pipeline path still reads every strip, just slower."""
        fake_pipe = mock.Mock()
        fake_pipe.predict.return_value = []
        fake_rec = mock.Mock()
        fake_rec.predict.side_effect = RuntimeError('no rec model')
        with mock.patch.object(tr.PaddleOcrReader, 'available',
                               return_value=True), \
             mock.patch.object(tr.PaddleOcrReader, '_get_engine',
                               return_value=fake_pipe), \
             mock.patch.object(tr.PaddleOcrReader, '_get_rec_engine',
                               return_value=fake_rec), \
             mock.patch.object(tr.PaddleOcrReader, '_rec_broken', False):
            self.assertTrue(tr.PaddleOcrReader.warm_up())
            self.assertTrue(tr.PaddleOcrReader._rec_broken)

    def test_raw_text_uses_rec_only_result(self):
        strip = np.full((12, 80), 200, np.uint8)
        with mock.patch.object(
                tr.PaddleOcrReader, 'shared_rec',
                return_value=[{'rec_text': ' 6 Bloodsuckers ',
                               'rec_score': 0.97}]) as rec, \
             mock.patch.object(tr.PaddleOcrReader, 'shared_predict') as pipe, \
             mock.patch.object(tr.PaddleOcrReader, '_rec_broken', False):
            text, conf = tr.PaddleOcrReader().raw_text(strip)
        self.assertEqual(text, '6 Bloodsuckers')
        self.assertAlmostEqual(conf, 0.97)
        self.assertEqual(rec.call_count, 1)
        pipe.assert_not_called()

    def test_raw_text_falls_back_to_pipeline_when_rec_throws(self):
        strip = np.full((12, 80), 200, np.uint8)
        pipeline_results = [{'rec_texts': ['Anywhere'],
                             'rec_scores': [0.9], 'rec_boxes': None}]
        with mock.patch.object(tr.PaddleOcrReader, 'shared_rec',
                               side_effect=RuntimeError('rec died')), \
             mock.patch.object(tr.PaddleOcrReader, 'shared_predict',
                               return_value=pipeline_results), \
             mock.patch.object(tr.PaddleOcrReader, '_rec_broken', False):
            text, conf = tr.PaddleOcrReader().raw_text(strip)
            self.assertTrue(tr.PaddleOcrReader._rec_broken)
            # A demoted reader must not retry rec on the next strip.
            text2, _ = tr.PaddleOcrReader().raw_text(strip)
        self.assertEqual(text, 'Anywhere')
        self.assertAlmostEqual(conf, 0.9)
        self.assertEqual(text2, 'Anywhere')

    def test_shared_predict_serializes_on_the_engine_lock(self):
        """A reader mid-predict must block warm_up's dummy predict (and vice
        versa): the engine is one object and PaddleOCR promises nothing about
        concurrent predict calls."""
        import threading

        fake = mock.Mock()
        fake.predict.return_value = []
        done = threading.Event()

        def call_from_other_thread():
            tr.PaddleOcrReader.shared_predict(np.zeros((8, 8, 3), np.uint8))
            done.set()

        with mock.patch.object(tr.PaddleOcrReader, '_get_engine',
                               return_value=fake):
            with tr.PaddleOcrReader._engine_lock:
                worker = threading.Thread(target=call_from_other_thread)
                worker.start()
                # The lock is held here, so the other thread's predict must
                # not have run yet.
                self.assertFalse(done.wait(0.15))
                self.assertEqual(fake.predict.call_count, 0)
            worker.join(timeout=5)
        self.assertTrue(done.is_set())
        self.assertEqual(fake.predict.call_count, 1)


# ---------------------------------------------------------------------------
# Bake-off
# ---------------------------------------------------------------------------

def _score_lines(got: list[str], expected: list[str]) -> tuple[int, int]:
    total = max(len(got), len(expected))
    hits = sum(1 for g, e in zip(got, expected) if _norm(g) == _norm(e))
    return hits, total


def bakeoff() -> None:
    import time
    rows = []
    ocr = tr.PaddleOcrReader() if PADDLE else None
    readers = {'ocr+snap': tr.default_reader('ocr') if PADDLE else None,
               'render': tr.default_reader('render')}
    for spec in GOLDENS:
        image = _golden_image(spec)
        row = {'card': spec['name']}
        expected_raw = spec['raw'] or spec['parsed']

        if ocr is not None:
            card = tr.normalize_card(image)
            lines = tr.find_lines(card)
            t0 = time.perf_counter()
            texts = [ocr.raw_text(line.strip)[0] for line in lines]
            row['ocr-raw'] = _score_lines(texts, expected_raw)
            row['ocr-raw-ms'] = 1000 * (time.perf_counter() - t0)

        for label, reader in readers.items():
            if reader is None:
                continue
            t0 = time.perf_counter()
            task = tr.parse_card(image, reader)
            ms = 1000 * (time.perf_counter() - t0)
            got = task.raw_lines if task else []
            row[label] = _score_lines(got, spec['parsed'])
            row[f'{label}-ms'] = ms
            row[f'{label}-lines'] = got
        rows.append(row)

    cols = [c for c in ('ocr-raw', 'ocr+snap', 'render')
            if any(c in r for r in rows)]
    print(f'\n{"card":32s}' + ''.join(f'{c:>12s}' for c in cols)
          + f'{"ms(ocr+snap)":>14s}{"ms(render)":>12s}')
    totals = {c: [0, 0] for c in cols}
    for row in rows:
        cells = ''
        for c in cols:
            hits, total = row.get(c, (0, 0))
            totals[c][0] += hits
            totals[c][1] += total
            cells += f'{f"{hits}/{total}":>12s}'
        print(f'{row["card"]:32s}{cells}'
              f'{row.get("ocr+snap-ms", 0):>14.0f}'
              f'{row.get("render-ms", 0):>12.0f}')
    print(f'{"TOTAL":32s}' + ''.join(
        f'{f"{totals[c][0]}/{totals[c][1]}":>12s}' for c in cols))
    for row in rows:
        for label in ('ocr+snap', 'render'):
            key = f'{label}-lines'
            if key in row:
                hits, total = row[label]
                if hits < total:
                    print(f'  {row["card"]} [{label}]: {row[key]}')


if __name__ == '__main__':
    if '--bakeoff' in sys.argv:
        bakeoff()
    else:
        unittest.main()
