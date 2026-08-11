"""Tests for `npc_interaction` -- what to do about an NPC's UI.

Pure state over a clock, so everything here is a scripted sequence of readings
fed at chosen times.  No game, no cv2, no captures: the reading is duck-typed,
which is the same seam `indoor_visit` uses to stay stdlib-only.

The cases worth having are the ones that cost something when they are wrong:
acting twice on one panel, ending a conversation that never started, and
standing down instead of looping.
"""

import unittest

from ttbot.indoor import npc_interaction as npc
class _Dialogue:
    def __init__(self, point=(600, 150), kind="FORWARD"):
        self.click_point = point
        self.button_kind = kind if point is not None else None
        self.closes_conversation = point is not None and kind == "CLOSE"


class _Reading:
    """The duck-typed shape of an `indoor_ui.UiReading`."""

    def __init__(self, kind, *, point=(600, 150), button="FORWARD"):
        self.kind = kind
        self.dialogue = (_Dialogue(point, button)
                         if kind == npc.UI_DIALOGUE else None)
        # `UiReading.click_point` -- the one field both single-click kinds
        # answer, so the relay to the mouse is the same for either.
        self.click_point = (
            point if kind in (npc.UI_DIALOGUE, npc.UI_DISMISSABLE) else None)


NONE = _Reading(npc.UI_NONE)
DIALOGUE = _Reading(npc.UI_DIALOGUE)
# A screen `indoor_ui` cannot NAME, carrying the game's cancel disc (FM-92) --
# the Pet Shop's "Adopt a Doodle" menu is the one a visit actually raises.
DISMISSABLE = _Reading(npc.UI_DISMISSABLE, point=(308, 337))
# The LAST line of a conversation: a red cross where the arrow would be.  It is
# still just a click as far as this module is concerned, and that is the point
# -- the machine must not need to know which glyph it is looking at.
CLOSING = _Reading(npc.UI_DIALOGUE, point=(625, 152), button="CLOSE")
PANEL = _Reading(npc.UI_TASK_PANEL)
SHOP = _Reading(npc.UI_GAG_SHOP)


def _run(machine, script):
    """Feed ``(time, reading)`` pairs; return the actions raised."""
    return [machine.update(now, reading) for now, reading in script]


class DialogueTests(unittest.TestCase):

    def test_a_balloon_with_an_arrow_is_clicked(self) -> None:
        machine = npc.NpcInteraction()
        self.assertEqual(machine.update(0.0, DIALOGUE), npc.ADVANCE_DIALOGUE)
        self.assertEqual(machine.click_point, (600, 150))

    def test_a_closing_balloon_is_clicked_exactly_like_a_continuing_one(self) -> None:
        """The last line's red cross is a click, not a different decision.

        The live failure was upstream of here -- `indoor_ui` did not report the
        cross as actionable at all -- but the rule this module has to hold is
        that once it IS reported, nothing here treats it specially: the
        conversation still ends by the balloon not coming back, never by the
        machine deciding a particular glyph means "finished".
        """
        machine = npc.NpcInteraction()
        self.assertEqual(machine.update(0.0, CLOSING), npc.ADVANCE_DIALOGUE)
        self.assertEqual(machine.click_point, (625, 152))
        self.assertFalse(machine.finished)

    def test_a_conversation_ends_only_after_the_closing_balloon_goes(self) -> None:
        """Clicking the cross does not end it; the balloon LEAVING does."""
        machine = npc.NpcInteraction(quiet_hold_s=3.0)
        self.assertEqual(machine.update(0.0, CLOSING), npc.ADVANCE_DIALOGUE)
        self.assertEqual(machine.update(1.0, NONE), npc.WAIT)
        self.assertEqual(machine.update(3.5, NONE), npc.WAIT)
        self.assertEqual(machine.update(4.1, NONE), npc.DONE)
        self.assertTrue(machine.finished)

    def test_a_balloon_still_up_never_ends_the_conversation(self) -> None:
        """The failure this whole fix is about, expressed at this layer.

        A balloon that is still on screen and still carrying a button is a
        conversation still going, however long it goes on for -- the quiet
        clock must not run under it.
        """
        machine = npc.NpcInteraction(quiet_hold_s=3.0, advance_cooldown_s=0.7)
        actions = _run(machine, [(i * 0.3, CLOSING) for i in range(40)])
        self.assertNotIn(npc.DONE, actions)
        self.assertFalse(machine.finished)

    def test_a_balloon_without_an_arrow_is_left_alone(self) -> None:
        """`indoor_ui` only calls a button-bearing balloon DIALOGUE, but a
        reading with no click point must not produce a click either way."""
        machine = npc.NpcInteraction()
        self.assertEqual(
            machine.update(0.0, _Reading(npc.UI_DIALOGUE, point=None)),
            npc.WAIT)
        self.assertEqual(machine.advances, 0)

    def test_the_same_line_is_not_clicked_twice_in_a_row(self) -> None:
        """The next line takes a moment to render; a second click skips it."""
        machine = npc.NpcInteraction(advance_cooldown_s=0.7)
        self.assertEqual(machine.update(0.0, DIALOGUE), npc.ADVANCE_DIALOGUE)
        self.assertEqual(machine.update(0.1, DIALOGUE), npc.WAIT)
        self.assertEqual(machine.update(0.5, DIALOGUE), npc.WAIT)
        self.assertEqual(machine.update(0.8, DIALOGUE), npc.ADVANCE_DIALOGUE)

    def test_many_rounds_of_dialogue_are_clicked_through(self) -> None:
        machine = npc.NpcInteraction(advance_cooldown_s=0.5)
        actions = _run(machine, [(i * 0.6, DIALOGUE) for i in range(8)])
        self.assertEqual(actions.count(npc.ADVANCE_DIALOGUE), 8)

    def test_endless_dialogue_stands_down_rather_than_looping(self) -> None:
        machine = npc.NpcInteraction(advance_cooldown_s=0.0, max_advances=3)
        actions = _run(machine, [(i * 1.0, DIALOGUE) for i in range(5)])
        self.assertEqual(actions[:3], [npc.ADVANCE_DIALOGUE] * 3)
        self.assertEqual(actions[3], npc.GIVE_UP)
        self.assertTrue(machine.stood_down)
        self.assertFalse(machine.active)


class TaskPanelTests(unittest.TestCase):

    def test_the_panel_is_picked_once(self) -> None:
        machine = npc.NpcInteraction(act_cooldown_s=0.0)
        actions = _run(machine, [(i * 0.5, PANEL) for i in range(6)])
        self.assertEqual(actions.count(npc.CHOOSE_TASK), 1)

    def test_a_second_panel_is_picked_after_the_first_goes_away(self) -> None:
        """A hand-in is panel, dialogue, then a fresh offer panel.

        The dialogue in between is what proves the first panel is gone -- an
        NPC does not talk over its own panel -- so the second one is a new
        appearance and gets its own pick.
        """
        machine = npc.NpcInteraction(act_cooldown_s=0.0, advance_cooldown_s=0.0)
        actions = _run(machine, [
            (0.0, PANEL), (0.5, PANEL),
            (1.0, DIALOGUE), (1.5, DIALOGUE),
            (2.0, PANEL), (2.5, PANEL),
        ])
        self.assertEqual(actions.count(npc.CHOOSE_TASK), 2)

    def test_a_panel_that_never_closes_stands_down(self) -> None:
        machine = npc.NpcInteraction(act_cooldown_s=0.0, max_chooses=2)
        script = []
        for i in range(6):
            script += [(i * 2.0, PANEL), (i * 2.0 + 0.5, NONE)]
        actions = _run(machine, script)
        self.assertEqual(actions.count(npc.CHOOSE_TASK), 2)
        self.assertIn(npc.GIVE_UP, actions)


class GagShopTests(unittest.TestCase):

    def test_the_counter_is_bought_from_once(self) -> None:
        machine = npc.NpcInteraction(act_cooldown_s=0.0)
        actions = _run(machine, [(i * 0.5, SHOP) for i in range(6)])
        self.assertEqual(actions.count(npc.BUY_GAGS), 1)

    def test_the_shop_closing_ends_the_visit(self) -> None:
        """Clicking the shop's Done button closes it and the coordinates come
        back; nothing else happens, so quiet is the whole signal."""
        machine = npc.NpcInteraction(act_cooldown_s=0.0, quiet_hold_s=2.0)
        actions = _run(machine, [
            (0.0, SHOP), (0.5, SHOP),
            (1.0, NONE), (2.0, NONE), (3.5, NONE),
        ])
        self.assertEqual(actions[0], npc.BUY_GAGS)
        self.assertEqual(actions[-1], npc.DONE)
        self.assertTrue(machine.finished)


class EndOfConversationTests(unittest.TestCase):

    def test_quiet_after_a_ui_ends_the_conversation(self) -> None:
        machine = npc.NpcInteraction(quiet_hold_s=3.0, advance_cooldown_s=0.0)
        actions = _run(machine, [
            (0.0, DIALOGUE), (1.0, NONE), (2.0, NONE), (4.5, NONE),
        ])
        self.assertEqual(actions[-1], npc.DONE)

    def test_quiet_without_ever_seeing_a_ui_never_ends_it(self) -> None:
        """The one rule that keeps this safe.

        With no UI ever recognised there is no evidence a conversation started,
        so DONE would walk the toon out of a room it may not have reached the
        NPC in.  The caller's own fallback covers that case instead.
        """
        machine = npc.NpcInteraction(quiet_hold_s=1.0)
        actions = _run(machine, [(i * 1.0, NONE) for i in range(20)])
        self.assertEqual(set(actions), {npc.WAIT})
        self.assertFalse(machine.finished)
        self.assertFalse(machine.seen_any)

    def test_a_gap_between_screens_does_not_end_it_early(self) -> None:
        machine = npc.NpcInteraction(quiet_hold_s=3.0, act_cooldown_s=0.0,
                                     advance_cooldown_s=0.0)
        actions = _run(machine, [
            (0.0, DIALOGUE),
            (1.0, NONE), (2.0, NONE),      # the panel is loading
            (2.5, PANEL),
            (3.0, NONE), (4.0, NONE),
        ])
        self.assertNotIn(npc.DONE, actions)
        self.assertEqual(actions.count(npc.CHOOSE_TASK), 1)

    def test_a_skipped_scan_is_not_evidence_of_quiet(self) -> None:
        """None means "I did not look", which is not "nothing is there".

        The caller throttles the scan because it walks every white blob in the
        frame.  If a skipped tick advanced the quiet clock, conversations would
        end at the throttle rate instead of at the NPC's.
        """
        machine = npc.NpcInteraction(quiet_hold_s=2.0, advance_cooldown_s=0.0)
        actions = _run(machine, [
            (0.0, DIALOGUE),
            (1.0, None), (2.0, None), (3.0, None), (10.0, None),
        ])
        self.assertNotIn(npc.DONE, actions)
        self.assertFalse(machine.finished)


class StandDownTests(unittest.TestCase):

    def test_seeing_nothing_at_all_times_out_into_a_stand_down(self) -> None:
        machine = npc.NpcInteraction(timeout_s=60.0)
        self.assertEqual(machine.update(0.0, NONE), npc.WAIT)
        self.assertEqual(machine.update(61.0, NONE), npc.GIVE_UP)
        self.assertTrue(machine.stood_down)
        self.assertIn("60", machine.reason)

    def test_a_stood_down_machine_stays_stood_down(self) -> None:
        machine = npc.NpcInteraction(timeout_s=10.0)
        machine.update(0.0, NONE)
        machine.update(11.0, NONE)
        self.assertEqual(machine.update(12.0, DIALOGUE), npc.GIVE_UP)
        self.assertEqual(machine.advances, 0)

    def test_a_finished_machine_keeps_reporting_done(self) -> None:
        machine = npc.NpcInteraction(quiet_hold_s=1.0, advance_cooldown_s=0.0)
        _run(machine, [(0.0, DIALOGUE), (1.0, NONE), (3.0, NONE)])
        self.assertTrue(machine.finished)
        self.assertEqual(machine.update(4.0, DIALOGUE), npc.DONE)


class ExpectationTests(unittest.TestCase):

    def test_a_hand_in_expects_the_panel_first(self) -> None:
        self.assertEqual(npc.expectation_for("COMPLETE"), npc.UI_TASK_PANEL)

    def test_a_visit_or_delivery_expects_only_dialogue(self) -> None:
        self.assertEqual(npc.expectation_for("VISIT"), npc.UI_DIALOGUE)
        self.assertEqual(npc.expectation_for("DELIVER"), npc.UI_DIALOGUE)

    def test_an_unknown_kind_expects_nothing(self) -> None:
        self.assertIsNone(npc.expectation_for("DEFEAT_COG"))
        self.assertIsNone(npc.expectation_for(None))

    def test_the_expectation_never_changes_what_is_acted_on(self) -> None:
        """It is a hint for the detector order and nothing more."""
        machine = npc.NpcInteraction(expect=npc.UI_GAG_SHOP)
        self.assertEqual(machine.update(0.0, PANEL), npc.CHOOSE_TASK)


class DismissableScreenTests(unittest.TestCase):
    """FM-92: an unnameable screen is not an empty screen.

    Live 2026-08-09, the Pet Shop: the toon bumped the clerk and got the
    "Adopt a Doodle" menu instead of a conversation.  `indoor_ui` names three
    UIs and that is not one of them, so it read as NOTHING on screen -- the
    quiet clock ran under a panel covering the whole HUD, and everything the
    visit needed next (the coordinate readout, the exit, the book's corner)
    was behind it.
    """

    def test_a_screen_with_a_cancel_disc_is_clicked(self) -> None:
        machine = npc.NpcInteraction()
        self.assertEqual(machine.update(0.0, DISMISSABLE),
                         npc.ADVANCE_DIALOGUE)
        self.assertEqual(machine.click_point, (308, 337))
        self.assertEqual(machine.dismissals, 1)

    def test_it_counts_as_something_seen(self) -> None:
        """The half that matters most: a panel on screen must stop the quiet
        clock, or the visit reports the conversation over behind it."""
        machine = npc.NpcInteraction(quiet_hold_s=3.0)
        machine.update(0.0, DISMISSABLE)
        self.assertTrue(machine.seen_any)
        for t in (1.0, 2.0, 3.0, 4.0, 5.0):
            self.assertNotEqual(machine.update(t, DISMISSABLE), npc.DONE)
        self.assertFalse(machine.finished)

    def test_the_conversation_still_ends_once_the_screen_goes(self) -> None:
        machine = npc.NpcInteraction(quiet_hold_s=3.0)
        machine.update(0.0, DISMISSABLE)
        machine.update(1.0, NONE)
        self.assertEqual(machine.update(5.0, NONE), npc.DONE)

    def test_the_cap_is_tight_and_ends_in_a_stand_down(self) -> None:
        """This machine does not know what it is closing, so an unbounded
        retry would be it clicking hopefully for three minutes.  Past the cap
        the honest answer is the one every other give-up here reaches: park,
        and let the user walk the toon out."""
        machine = npc.NpcInteraction(act_cooldown_s=0.0, max_dismissals=3)
        for t in range(3):
            self.assertEqual(machine.update(float(t), DISMISSABLE),
                             npc.ADVANCE_DIALOGUE)
        self.assertEqual(machine.update(4.0, DISMISSABLE), npc.GIVE_UP)
        self.assertTrue(machine.stood_down)
        self.assertIn("cannot name", machine.reason)

    def test_the_cooldown_between_attempts_is_the_heavy_one(self) -> None:
        """Closing a screen swaps the whole screen out, like a Choose or a
        purchase -- not like paging a line of dialogue."""
        machine = npc.NpcInteraction(act_cooldown_s=2.0)
        self.assertEqual(machine.update(0.0, DISMISSABLE),
                         npc.ADVANCE_DIALOGUE)
        self.assertEqual(machine.update(0.9, DISMISSABLE), npc.WAIT)
        self.assertEqual(machine.update(2.5, DISMISSABLE),
                         npc.ADVANCE_DIALOGUE)

    def test_a_reading_with_no_point_is_waited_out(self) -> None:
        machine = npc.NpcInteraction()
        self.assertEqual(
            machine.update(0.0, _Reading(npc.UI_DISMISSABLE, point=None)),
            npc.WAIT)
        self.assertEqual(machine.dismissals, 0)

    def test_a_real_panel_still_outranks_it(self) -> None:
        """`indoor_ui` reports DISMISSABLE only for a frame no named reader
        claimed, so this machine never has to choose -- but if a task panel
        does arrive it is answered as a task panel, not as a screen to close."""
        machine = npc.NpcInteraction()
        machine.update(0.0, DISMISSABLE)
        self.assertEqual(machine.update(5.0, PANEL), npc.CHOOSE_TASK)


if __name__ == "__main__":
    unittest.main()
