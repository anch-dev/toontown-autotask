"""Tests for the TTC nametag classifier.

These lock down the three things the 2026-07-27 in-the-wild evaluation showed
were broken, each of which was invisible to the template-derived crops set:
the vocabulary silently missing cogs, short templates winning by free-sliding,
and the level digit being guessed rather than constrained.
"""

import unittest

import cv2 as cv
import numpy as np
from PIL import Image

from ttbot.perception.generate_nametags import COGS, render_nametag
from ttbot.perception.nametag_classifier import (
    TTC_COG_NAMES,
    TTCNametagClassifier,
    cog_levels,
    cog_vocabulary,
)


def paste_tag(name, dept, level, tag_height, frame_size=(400, 300),
              center=None, background=90):
    """Render a tag onto a plain frame; return (frame, xyxy box).

    Mirrors what the detector hands the classifier: a BGR frame with the tag
    somewhere in it and a box bounding the tag exactly.
    """
    tag = render_nametag(name, dept, level)
    width = max(1, round(tag.width * tag_height / tag.height))
    tag = tag.resize((width, tag_height), Image.Resampling.LANCZOS)
    flat = Image.alpha_composite(
        Image.new("RGBA", tag.size, (255, 255, 255, 255)), tag
    ).convert("RGB")
    patch = cv.cvtColor(np.asarray(flat), cv.COLOR_RGB2BGR)

    frame = np.full((frame_size[1], frame_size[0], 3), background, np.uint8)
    cx, cy = center or (frame_size[0] // 2, frame_size[1] // 2)
    x0 = max(0, cx - patch.shape[1] // 2)
    y0 = max(0, cy - patch.shape[0] // 2)
    x1 = min(frame_size[0], x0 + patch.shape[1])
    y1 = min(frame_size[1], y0 + patch.shape[0])
    frame[y0:y1, x0:x1] = patch[: y1 - y0, : x1 - x0]
    return frame, (x0, y0, x1, y1)


class VocabularyTest(unittest.TestCase):
    """The vocabulary must be derived, not hand-listed.

    It was hand-listed, and it omitted Bloodsucker -- 31 of the 95 readable
    tags in the ground-truth set, because Loopy Lane is 70% Lawbot. Every one
    of them was unnameable by construction.
    """

    def test_includes_the_cogs_the_hand_written_list_forgot(self):
        self.assertIn("Bloodsucker", TTC_COG_NAMES)
        self.assertIn("Name Dropper", TTC_COG_NAMES)

    def test_covers_tiers_one_to_three_of_every_department(self):
        self.assertEqual(len(TTC_COG_NAMES), 12)
        for dept, names in COGS.items():
            for name in names[:3]:
                self.assertIn(name, TTC_COG_NAMES, f"{dept} {name}")

    def test_excludes_cogs_that_cannot_roam_at_these_levels(self):
        # A tier-4 cog starts at level 4, above the TTC street band.
        for names in COGS.values():
            for name in names[3:]:
                self.assertNotIn(name, TTC_COG_NAMES)

    def test_vocabulary_follows_the_level_range(self):
        names = {name for name, _, _ in cog_vocabulary((1, 8))}
        self.assertIn("Mr. Hollywood", names)  # Sellbot tier 8
        self.assertEqual(len(names), 32)

    def test_cog_levels_intersects_tier_band_with_street_band(self):
        # tier 1 spans levels 1-5, clipped to the street's 1-3
        self.assertEqual(cog_levels(1, (1, 3)), [1, 2, 3])
        # tier 2 spans 2-6 -> only 2 and 3 are reachable
        self.assertEqual(cog_levels(2, (1, 3)), [2, 3])
        # tier 3 spans 3-7 -> level 3 is the ONLY possibility
        self.assertEqual(cog_levels(3, (1, 3)), [3])


class ClassifyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = TTCNametagClassifier()
        cls.leveller = TTCNametagClassifier(read_levels=True)

    def test_identifies_a_rendered_tag_of_each_cog(self):
        for name, dept, tier in cog_vocabulary():
            frame, box = paste_tag(name, dept, tier, 48)
            identity = self.classifier.classify(frame, box)
            self.assertEqual(identity.name, name, f"{name}: {identity}")
            self.assertEqual(identity.dept, dept)

    def test_abstains_on_a_blank_region(self):
        frame = np.full((300, 400, 3), 120, np.uint8)
        identity = self.classifier.classify(frame, (100, 100, 200, 148))
        self.assertIsNone(identity.name)

    def test_abstains_on_noise(self):
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
        identity = self.classifier.classify(frame, (100, 100, 210, 150))
        self.assertIsNone(identity.name)

    def test_never_returns_a_name_without_clearing_both_gates(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            frame = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
            identity = self.classifier.classify(frame, (60, 60, 190, 116))
            if identity.name is not None:
                self.assertGreaterEqual(identity.score, self.classifier.min_score)
                self.assertGreaterEqual(identity.margin, self.classifier.min_margin)

    def test_handles_a_box_clamped_against_the_frame_edge(self):
        # The tag anchor is measured, not assumed to be the pad, so a box at
        # the very top of the frame must still classify rather than crash.
        frame, box = paste_tag("Bottom Feeder", "Lawbot", 1, 48,
                               center=(200, 26))
        identity = self.classifier.classify(frame, box)
        self.assertIn(identity.name, (None, "Bottom Feeder"))

    def test_tolerates_a_one_pixel_box(self):
        frame = np.full((300, 400, 3), 120, np.uint8)
        identity = self.classifier.classify(frame, (10, 10, 11, 11))
        self.assertIsNone(identity.name)


class SearchWindowTest(unittest.TestCase):
    """The template search must be CONSTRAINED to where the tag actually is.

    ``matchTemplate`` maximises over every offset, so an unconstrained match
    gives a narrow template far more chances at a lucky correlation than a
    wide one. That is not a hypothetical: on the hand-labelled set every one
    of the 15 wrong names was "Yesman", the shortest name in the vocabulary,
    and 9 of those were Bloodsuckers.

    The bias only reproduces on real game frames -- against a synthetic tag on
    a flat or blurred background both the old and new matchers agree -- so
    what is tested here is the MECHANISM that removes it, deterministically,
    rather than the symptom.
    """

    @classmethod
    def setUpClass(cls):
        cls.classifier = TTCNametagClassifier()

    def _pattern(self, size=(200, 120)):
        rng = np.random.default_rng(11)
        return rng.integers(0, 255, (size[1], size[0]), dtype=np.uint8)

    def test_window_ignores_a_perfect_match_outside_the_tolerance(self):
        """A template pasted far from the expected spot must NOT score high.

        This is the whole fix: an unconstrained max would find the paste
        wherever it is, which is exactly how a short template collected its
        false positives.
        """
        image = self._pattern()
        template = self.classifier.templates[("Yesman", 3)]
        t_h, t_w = template.shape
        # Paste the template's exact pixels hard against the left edge, far
        # from the horizontally-centred position the window searches.
        image[4:4 + t_h, 2:2 + t_w] = template

        free = self.classifier._max_match(image, template)
        windowed = self.classifier._windowed_match(
            image, template, tolerance=0.25 * self.classifier.height, top=4
        )
        self.assertGreater(free, 0.99, "the paste should be findable at all")
        self.assertLess(
            windowed, 0.9, "the window let through a match it should have missed"
        )

    def test_window_still_finds_the_match_at_the_expected_position(self):
        image = self._pattern()
        template = self.classifier.templates[("Yesman", 3)]
        t_h, t_w = template.shape
        left = (image.shape[1] - t_w) // 2
        image[6:6 + t_h, left:left + t_w] = template
        windowed = self.classifier._windowed_match(
            image, template, tolerance=0.25 * self.classifier.height, top=6
        )
        self.assertGreater(windowed, 0.99)

    def test_window_absorbs_box_jitter_within_the_tolerance(self):
        # Detector boxes jitter by a few pixels frame to frame; the window
        # must be forgiving enough that a real tag is not lost to it.
        image = self._pattern()
        template = self.classifier.templates[("Yesman", 3)]
        t_h, t_w = template.shape
        tolerance = 0.25 * self.classifier.height
        left = (image.shape[1] - t_w) // 2 + int(tolerance) - 2
        image[8:8 + t_h, left:left + t_w] = template
        windowed = self.classifier._windowed_match(
            image, template, tolerance=tolerance, top=8
        )
        self.assertGreater(windowed, 0.99)

    def test_oversized_template_is_rejected_not_crashed(self):
        image = self._pattern(size=(20, 20))
        template = self.classifier.templates[("Bottom Feeder", 2)]
        self.assertEqual(
            self.classifier._windowed_match(image, template, 12.0, 2.0), -1.0
        )


class AspectFilterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = TTCNametagClassifier()

    def test_prunes_candidates_whose_shape_cannot_match(self):
        wide = self.classifier._candidates(2.4)
        self.assertLess(len(wide), len(self.classifier.cogs))
        self.assertNotIn(
            "Yesman", {name for name, _, _ in wide}
        )  # short name, aspect ~1.5

    def test_never_starves_the_field_below_min_candidates(self):
        # An absurd aspect (a badly clipped box) must still leave enough
        # candidates for a runner-up margin to exist.
        for aspect in (0.1, 1.0, 5.0, 50.0):
            candidates = self.classifier._candidates(aspect)
            self.assertGreaterEqual(
                len(candidates), self.classifier.min_candidates, f"aspect {aspect}"
            )

    def test_disabled_filter_keeps_every_cog(self):
        classifier = TTCNametagClassifier(aspect_tolerance=None)
        self.assertEqual(len(classifier._candidates(2.0)), len(classifier.cogs))


class LevelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = TTCNametagClassifier(read_levels=True)

    def test_tier_three_level_is_certain_from_the_spawn_table(self):
        # Double Talker is Lawbot tier 3: on a 1-3 street it can only be L3,
        # so the level needs no pixel evidence and reports it as certain.
        level, margin = self.classifier._read_level(
            np.zeros((300, 400), np.uint8), "Double Talker", "Lawbot", 3,
            (10, 10, 120, 58),
        )
        self.assertEqual(level, 3)
        self.assertEqual(margin, float("inf"))

    def test_level_is_none_when_the_tag_is_too_small_to_read(self):
        level, _ = self.classifier._read_level(
            np.zeros((300, 400), np.uint8), "Bottom Feeder", "Lawbot", 1,
            (10, 10, 60, 10 + self.classifier.min_level_height - 1),
        )
        self.assertIsNone(level)

    def test_reported_level_is_always_reachable_for_that_cog(self):
        for name, dept, tier in cog_vocabulary():
            for level in cog_levels(tier):
                frame, box = paste_tag(name, dept, level, 52)
                identity = self.classifier.classify(frame, box)
                if identity.level is not None:
                    self.assertIn(
                        identity.level,
                        cog_levels(tier),
                        f"{name} reported unreachable level {identity.level}",
                    )

    def test_levels_off_by_default(self):
        frame, box = paste_tag("Bottom Feeder", "Lawbot", 1, 52)
        self.assertIsNone(TTCNametagClassifier().classify(frame, box).level)


if __name__ == "__main__":
    unittest.main()
