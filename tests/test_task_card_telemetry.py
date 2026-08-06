"""What the bot records about a task card it was offered.

Choosing a task is the one action in a visit the game will not take back, so
it is the one the bot most often declines -- and until 2026-08-06 there was no
task-card telemetry of any kind, in any recording.  Working out why three
consecutive Toon HQ trips came home empty meant replaying pinned PNGs through
the reader by hand, and the answer was one OCR line: a card for a playground
building prints "Playground" in its street slot, no vocabulary knew the word,
and it ended up glued to the building name.

These tests pin the two things that would have made that a thirty-second read:
the raw OCR lines reach telemetry, and the refusal says which of "did not
parse" / "nowhere to go" it was.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from ttbot.mission import navigate_mission as nav
from ttbot.tasks.task_reader import Location, Task


def _offer(task, index=0, just_for_fun=False):
    return SimpleNamespace(
        index=index, task=task, just_for_fun=just_for_fun,
        describe=lambda: f"[{index}] card",
    )


class CardReadDetailTests(unittest.TestCase):
    def test_raw_lines_are_carried(self):
        """The field every card-reading bug so far has been visible in."""
        lines = ["VISIT", "Professor Pete", "Toonfown School House",
                 "Playground", "Toontown Central"]
        task = Task(kind="VISIT", npc="Professor Pete",
                    location=Location(building="Toonfown School House",
                                      playground="Toontown Central"))
        task.raw_lines = lines
        detail = nav.card_read_detail(_offer(task, index=2))
        self.assertEqual(detail["raw_lines"], lines)
        self.assertEqual(detail["kind"], "VISIT")
        self.assertEqual(detail["npc"], "Professor Pete")
        self.assertEqual(detail["index"], 2)
        self.assertEqual(detail["location"]["building"], "Toonfown School House")
        self.assertEqual(detail["location"]["playground"], "Toontown Central")

    def test_an_unparsed_card_still_yields_something(self):
        detail = nav.card_read_detail(_offer(None, index=1, just_for_fun=True))
        self.assertEqual(detail, {"index": 1, "just_for_fun": True})

    def test_it_never_raises_on_junk(self):
        """It runs on the tick a card was REFUSED; raising there would take
        the diagnosis down with the decision."""
        for junk in (object(), SimpleNamespace(), None):
            try:
                nav.card_read_detail(junk)
            except Exception as error:  # noqa: BLE001
                self.fail(f"card_read_detail({junk!r}) raised {error!r}")


class RoutabilityRefusalTests(unittest.TestCase):
    """The verdict says WHICH failure it was, not just 'no'."""

    def setUp(self):
        nav._CARD_REFUSALS.clear()
        self.said: list[str] = []
        self._print = nav.print if hasattr(nav, "print") else None

    def _reasons(self, offer):
        seen = []
        real = nav._card_refusal

        def spy(what, why, offer=None):
            seen.append(why)

        nav._card_refusal = spy
        try:
            verdict = nav._task_card_is_routable(offer, nav.GRAPHS_JSON)
        finally:
            nav._card_refusal = real
        return verdict, seen

    def test_an_unparsed_card_says_so(self):
        verdict, why = self._reasons(_offer(None))
        self.assertFalse(verdict)
        self.assertEqual(why, ["the card did not parse"])

    def test_an_unsupported_card_is_told_apart_from_an_unroutable_one(self):
        task = Task(kind="VISIT", location=Location(building="Nowhere At All"))
        task.supported = False
        verdict, why = self._reasons(_offer(task))
        self.assertFalse(verdict)
        self.assertIn("unsupported", why[0])

    def test_an_unroutable_card_reports_the_resolver_s_own_reason(self):
        task = Task(kind="VISIT", location=Location(building="Nowhere At All"))
        task.supported = True
        verdict, why = self._reasons(_offer(task))
        self.assertFalse(verdict)
        self.assertIn("Nowhere At All", why[0])

    def test_the_school_house_card_is_accepted_now(self):
        """The live card that stood three runs down, OCR damage and all."""
        loc = Location(building="Toonfown School House",
                       playground="Toontown Central")
        task = Task(kind="VISIT", npc="Professor Pete", location=loc)
        task.supported = True
        verdict, why = self._reasons(_offer(task))
        self.assertTrue(verdict, why)
        self.assertEqual(why, [])


if __name__ == "__main__":
    unittest.main()
