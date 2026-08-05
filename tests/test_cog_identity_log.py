"""CogIdentityLog: budgeted nametag classification + the dashboard's cog log."""

from __future__ import annotations

import unittest
from dataclasses import dataclass

import numpy as np

from ttbot.perception.cog_identity_log import CogIdentityLog, RememberedIdentity


FRAME = np.zeros((600, 800, 3), np.uint8)


@dataclass
class FakeIdentity:
    name: str | None = None
    dept: str | None = "s"
    level: int | None = None
    score: float = 0.8
    margin: float = 0.1


class Classifier:
    """Records every call and returns queued (or a fixed) verdict."""

    def __init__(self, *results) -> None:
        self.results = list(results)
        self.calls: list[tuple] = []

    def classify(self, frame, box):
        self.calls.append(tuple(box))
        if not self.results:
            return FakeIdentity(name=None, score=0.3)
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


def tag(x: float = 400.0, height: float = 40.0, width: float = 110.0):
    """A box centred at ``x``, ``height`` px tall."""
    return (x - width / 2, 200.0, x + width / 2, 200.0 + height)


class BudgetTests(unittest.TestCase):
    def test_a_steady_cog_is_classified_once(self) -> None:
        """The whole point: 200 ticks of one cog must not be 200 reads."""
        classifier = Classifier(FakeIdentity(name="Flunky"))
        log = CogIdentityLog()
        for step in range(20):
            log.update(
                FRAME, [tag()], classify=classifier.classify, now=step * 0.05
            )
        self.assertEqual(len(classifier.calls), 1)

    def test_identity_is_remembered_on_unread_ticks(self) -> None:
        classifier = Classifier(FakeIdentity(name="Flunky", level=3))
        log = CogIdentityLog()
        first = log.update(FRAME, [tag()], classify=classifier.classify, now=0.0)
        later = log.update(FRAME, [tag()], classify=classifier.classify, now=0.5)
        self.assertEqual(first[0].name, "Flunky")
        self.assertEqual(later[0], RememberedIdentity("Flunky", "s", 3, 0.8, 0.1))
        self.assertEqual(len(classifier.calls), 1)

    def test_the_per_tick_budget_is_a_hard_cap(self) -> None:
        classifier = Classifier(FakeIdentity(name="Flunky"))
        log = CogIdentityLog(max_classifications=2)
        log.update(
            FRAME,
            [tag(100.0), tag(300.0), tag(500.0), tag(700.0)],
            classify=classifier.classify,
            now=0.0,
        )
        self.assertEqual(len(classifier.calls), 2)
        self.assertEqual(log.last_classify_count, 2)

    def test_the_budget_goes_to_the_biggest_tag_first(self) -> None:
        classifier = Classifier(FakeIdentity(name="Flunky"))
        log = CogIdentityLog(max_classifications=1)
        log.update(
            FRAME,
            [tag(100.0, height=20.0), tag(500.0, height=70.0)],
            classify=classifier.classify,
            now=0.0,
        )
        self.assertEqual(classifier.calls, [tag(500.0, height=70.0)])

    def test_an_abstention_is_retried_only_once_the_tag_grows(self) -> None:
        classifier = Classifier(FakeIdentity(name=None, score=0.4))
        log = CogIdentityLog(growth_reclassify=1.25)
        log.update(FRAME, [tag(height=40.0)], classify=classifier.classify, now=0.0)
        # Same size, and a hair bigger: neither is worth another read.
        log.update(FRAME, [tag(height=40.0)], classify=classifier.classify, now=1.0)
        log.update(FRAME, [tag(height=45.0)], classify=classifier.classify, now=2.0)
        self.assertEqual(len(classifier.calls), 1)
        log.update(FRAME, [tag(height=55.0)], classify=classifier.classify, now=3.0)
        self.assertEqual(len(classifier.calls), 2)

    def test_a_named_read_is_refreshed_only_when_bigger_AND_stale(self) -> None:
        classifier = Classifier(FakeIdentity(name="Flunky"))
        log = CogIdentityLog(reclassify_after=1.5, growth_reclassify=1.25)
        log.update(FRAME, [tag(height=40.0)], classify=classifier.classify, now=0.0)
        # Bigger, but the read is fresh.
        log.update(FRAME, [tag(height=60.0)], classify=classifier.classify, now=0.5)
        self.assertEqual(len(classifier.calls), 1)
        log.update(FRAME, [tag(height=60.0)], classify=classifier.classify, now=2.0)
        self.assertEqual(len(classifier.calls), 2)

    def test_classification_can_be_skipped_entirely(self) -> None:
        log = CogIdentityLog()
        identities = log.update(FRAME, [tag()], classify=None, now=0.0)
        self.assertEqual(identities, [None])
        self.assertEqual(log.last_classify_count, 0)
        # Tracking still happened, it just has nothing to report.
        self.assertEqual(log.recent(), ())
        self.assertEqual(len(log.live()), 1)


class VerdictTests(unittest.TestCase):
    def test_a_name_supersedes_an_earlier_abstention(self) -> None:
        classifier = Classifier(
            FakeIdentity(name=None, score=0.4), FakeIdentity(name="Yesman", score=0.6)
        )
        log = CogIdentityLog()
        log.update(FRAME, [tag(height=40.0)], classify=classifier.classify, now=0.0)
        log.update(FRAME, [tag(height=60.0)], classify=classifier.classify, now=2.0)
        self.assertEqual(log.recent()[0].name, "Yesman")

    def test_a_later_abstention_does_not_erase_a_confident_name(self) -> None:
        """A cog that turns away must not un-name itself on the panel."""
        classifier = Classifier(
            FakeIdentity(name="Flunky", score=0.9), FakeIdentity(name=None, score=0.3)
        )
        log = CogIdentityLog()
        log.update(FRAME, [tag(height=40.0)], classify=classifier.classify, now=0.0)
        log.update(FRAME, [tag(height=60.0)], classify=classifier.classify, now=2.0)
        entry = log.recent()[0]
        self.assertEqual(entry.name, "Flunky")
        self.assertEqual(entry.reads, 2)

    def test_the_higher_scoring_read_of_a_name_wins(self) -> None:
        classifier = Classifier(
            FakeIdentity(name="Flunky", score=0.6),
            FakeIdentity(name="Flunky", score=0.85, level=4),
        )
        log = CogIdentityLog()
        log.update(FRAME, [tag(height=40.0)], classify=classifier.classify, now=0.0)
        log.update(FRAME, [tag(height=60.0)], classify=classifier.classify, now=2.0)
        entry = log.recent()[0]
        self.assertAlmostEqual(entry.score, 0.85)
        self.assertEqual(entry.level, 4)

    def test_label_flags_the_level_as_unreliable(self) -> None:
        classifier = Classifier(FakeIdentity(name="Flunky", level=3))
        log = CogIdentityLog()
        log.update(FRAME, [tag()], classify=classifier.classify, now=0.0)
        self.assertEqual(log.recent()[0].label, "Flunky L3?")

    def test_an_abstention_still_reaches_the_log(self) -> None:
        """"Saw a tag, could not name it" is information, not nothing."""
        classifier = Classifier(FakeIdentity(name=None, score=0.51, margin=0.01))
        log = CogIdentityLog()
        log.update(FRAME, [tag()], classify=classifier.classify, now=0.0)
        entry = log.recent()[0]
        self.assertIsNone(entry.name)
        self.assertEqual(entry.label, "unidentified")
        self.assertAlmostEqual(entry.score, 0.51)


class HistoryTests(unittest.TestCase):
    def _walk_past(self, log, classifier, name, when):
        """One cog appears at ``when``, then leaves."""
        log.update(FRAME, [tag()], classify=classifier.classify, now=when)
        log.update(FRAME, [], classify=classifier.classify, now=when + 5.0)

    def test_one_cog_on_screen_is_one_entry(self) -> None:
        classifier = Classifier(FakeIdentity(name="Flunky"))
        log = CogIdentityLog()
        for step in range(30):
            log.update(FRAME, [tag()], classify=classifier.classify, now=step * 0.05)
        self.assertEqual(len(log.recent()), 1)
        self.assertEqual(log.recent()[0].frames, 30)

    def test_the_log_keeps_the_last_five(self) -> None:
        classifier = Classifier(FakeIdentity(name="Flunky"))
        log = CogIdentityLog(history=5)
        for index in range(8):
            self._walk_past(log, classifier, "Flunky", index * 20.0)
        recent = log.recent()
        self.assertEqual(len(recent), 5)
        # Newest first, and the three oldest are gone.
        self.assertEqual(
            [entry.track_id for entry in recent], sorted((t.track_id for t in recent),
                                                         reverse=True),
        )

    def test_newest_first_and_live_cogs_lead(self) -> None:
        classifier = Classifier(FakeIdentity(name="Flunky"))
        log = CogIdentityLog()
        log.update(FRAME, [tag(200.0)], classify=classifier.classify, now=0.0)
        log.update(FRAME, [], classify=classifier.classify, now=5.0)
        log.update(FRAME, [tag(700.0)], classify=classifier.classify, now=6.0)
        recent = log.recent()
        self.assertEqual(len(recent), 2)
        self.assertTrue(recent[0].live)
        self.assertFalse(recent[1].live)
        self.assertAlmostEqual(recent[1].age(6.0), 6.0)

    def test_a_flickering_detection_stays_one_cog(self) -> None:
        """Association must bridge a dropped frame; the detector flickers."""
        classifier = Classifier(FakeIdentity(name="Flunky"))
        log = CogIdentityLog(forget_after=1.5)
        log.update(FRAME, [tag(400.0)], classify=classifier.classify, now=0.0)
        log.update(FRAME, [], classify=classifier.classify, now=0.1)
        log.update(FRAME, [tag(410.0)], classify=classifier.classify, now=0.2)
        self.assertEqual(len(log.recent()), 1)

    def test_reset_clears_tracks_and_history(self) -> None:
        classifier = Classifier(FakeIdentity(name="Flunky"))
        log = CogIdentityLog()
        log.update(FRAME, [tag()], classify=classifier.classify, now=0.0)
        log.reset()
        self.assertEqual(log.recent(), ())
        self.assertEqual(log.live(), ())


class AvoiderHandoffTests(unittest.TestCase):
    """The identities the log returns must be what CogAvoider expects."""

    def test_named_identities_reach_the_threats(self) -> None:
        from ttbot.navigation.cog_avoidance import CogAvoider

        classifier = Classifier(FakeIdentity(name="Flunky", level=3))
        log = CogIdentityLog()
        avoider = CogAvoider()
        box = tag(400.0, height=45.0)
        identities = log.update(
            FRAME, [box], classify=classifier.classify, now=0.0
        )
        state = avoider.update(
            [(box, 0.9)], (800, 600), now=0.0, identities=identities
        )
        self.assertEqual(state.threats[0].name, "Flunky")
        self.assertEqual(state.threats[0].level, 3)

    def test_abstentions_arrive_as_none(self) -> None:
        from ttbot.navigation.cog_avoidance import CogAvoider

        classifier = Classifier(FakeIdentity(name=None, score=0.3))
        log = CogIdentityLog()
        box = tag()
        identities = log.update(
            FRAME, [box], classify=classifier.classify, now=0.0
        )
        self.assertEqual(identities, [None])
        state = CogAvoider().update(
            [(box, 0.9)], (800, 600), now=0.0, identities=identities
        )
        self.assertIsNone(state.threats[0].name)


if __name__ == "__main__":
    unittest.main()
