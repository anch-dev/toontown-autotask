"""The pure fishing machines, driven off scripted readings.

No game, no cv2, no `fishing_vision`: every reading here is a plain object with
the fields the contract names, which is the whole reason `fishing_session` is
duck-typed.  What is being pinned is the behaviour that only shows up in a
sequence -- one click per appearance, a throttled tick meaning nothing, the
exit conditions never landing mid-card, and every give-up saying why.
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

from ttbot.fishing import fishing_session as fs
@dataclass(frozen=True)
class Blob:
    center: Tuple[int, int]
    area: float = 100.0
    bbox: Tuple[int, int, int, int] = (0, 0, 10, 10)


@dataclass(frozen=True)
class Reading:
    """A `fishing_vision.FishingReading` in every way that matters here."""

    ui_present: bool = True
    cast_center: Optional[Tuple[int, int]] = (400, 445)
    fish: Tuple[Blob, ...] = ()
    bucket: Optional[Tuple[int, int]] = (0, 20)
    jar: Optional[int] = 50
    catch_card: Optional[Tuple[int, int]] = None
    sell_dialogue: Optional[Tuple[int, int]] = None
    exit_point: Tuple[int, int] = (750, 566)
    bucket_full: Optional[Tuple[int, int]] = None


def straight_aim(cast_center, target):
    """A stand-in for `fishing_aim.drag_for_target`: pull the opposite way."""
    dx = target[0] - cast_center[0]
    dy = target[1] - cast_center[1]
    return cast_center, (cast_center[0] - dx, cast_center[1] - dy)


def session(**kwargs) -> fs.FishingSession:
    kwargs.setdefault("aim_fn", straight_aim)
    return fs.FishingSession(**kwargs)


def run(machine, script, *, start: float = 0.0, step: float = 1.0):
    """Feed ``script`` one reading per tick; return the actions in order."""
    out = []
    now = start
    for reading in script:
        out.append(machine.update(now, reading))
        now += step
    return out


class DockHappyPathTests(unittest.TestCase):
    def test_it_casts_once_the_ui_is_up(self):
        s = session()
        self.assertEqual(s.update(0.0, Reading(ui_present=False)), fs.WAIT)
        self.assertEqual(s.update(1.0, Reading()), fs.CAST)
        self.assertEqual(s.press_point, (400, 445))
        self.assertEqual(s.casts, 1)

    def test_it_aims_at_the_best_fish_when_there_is_one(self):
        s = session()
        s.update(0.0, Reading(fish=(Blob((260, 190)), Blob((600, 140)))))
        # press on the button, release the OPPOSITE way (straight_aim).
        self.assertEqual(s.press_point, (400, 445))
        self.assertEqual(s.release_point, (540, 700))

    def test_an_empty_pond_still_gets_a_cast_into_open_water(self):
        """Fish wander in; a line already out is what catches the one that does."""
        s = session()
        self.assertEqual(s.update(0.0, Reading(fish=())), fs.CAST)
        # Straight up-screen from the Cast button by the named constant.
        self.assertEqual(s.release_point,
                         (400, 445 + fs.DEFAULT_LOB_PIXELS))

    def test_a_catch_is_dismissed_then_fishing_resumes(self):
        s = session()
        self.assertEqual(s.update(0.0, Reading()), fs.CAST)
        actions = run(
            s,
            [
                Reading(catch_card=(400, 265)),
                Reading(catch_card=(400, 265)),   # still up: NOT clicked again
                Reading(bucket=(1, 20), jar=49),  # gone: cast again
            ],
            start=2.0,
        )
        self.assertEqual(actions, [fs.CLICK, fs.WAIT, fs.CAST])
        self.assertEqual(s.click_label, fs.CATCH_CARD)
        self.assertEqual(s.catches, 1)

    def test_several_catches_fill_the_bucket_and_it_leaves(self):
        s = session()
        script = []
        for n in range(1, 4):
            script.append(Reading(catch_card=(400, 265), bucket=(n - 1, 3)))
            script.append(Reading(bucket=(n, 3), jar=50 - n))
        actions = run(s, script, step=1.5)
        self.assertEqual(s.catches, 3)
        # The last tick reads a full bucket, so it clicks the exit rather than
        # casting again.
        self.assertEqual(actions[-1], fs.CLICK)
        self.assertEqual(s.click_label, fs.EXIT_FISHING)
        self.assertEqual(s.phase, fs.EXITING)
        self.assertIn("bucket is full", s.reason)
        # ...and the UI going away is what confirms it, not the click landing
        # -- held for `exit_confirm_s`, so the first absent frame only starts
        # the clock.
        self.assertEqual(s.update(20.0, Reading(ui_present=False)), fs.WAIT)
        self.assertEqual(s.update(21.0, Reading(ui_present=False)), fs.DONE)
        self.assertTrue(s.finished)
        self.assertFalse(s.gave_up)


class DockExitConditionTests(unittest.TestCase):
    def test_a_full_bucket_exits_between_casts(self):
        s = session()
        self.assertEqual(s.update(0.0, Reading(bucket=(20, 20))), fs.CLICK)
        self.assertEqual(s.click_point, (750, 566))
        self.assertEqual(s.casts, 0)

    def test_an_empty_jar_exits(self):
        s = session()
        self.assertEqual(s.update(0.0, Reading(jar=0)), fs.CLICK)
        self.assertIn("jellybean", s.reason)

    def test_the_exit_is_never_checked_mid_card(self):
        """A full bucket behind a catch card dismisses the card FIRST.

        Otherwise the exit click lands on top of an undismissed card, which is
        a fish thrown back and a card left on screen.
        """
        s = session()
        action = s.update(0.0, Reading(bucket=(20, 20), catch_card=(400, 265)))
        self.assertEqual(action, fs.CLICK)
        self.assertEqual(s.click_label, fs.CATCH_CARD)

    def test_an_unreadable_bucket_keeps_the_last_known_value(self):
        s = session()
        s.update(0.0, Reading(bucket=(2, 20)))
        s.update(2.0, Reading(bucket=None, jar=None))
        self.assertEqual(s.bucket, (2, 20))

    def test_an_unreadable_jar_still_runs_out_on_the_cast_counter(self):
        """The fallback: assume every cast spent a bean (conservative)."""
        s = session(no_bite_s=0.0)
        s.update(0.0, Reading(jar=3))
        self.assertEqual(s.beans_left, 2)
        # Three more casts on readings that cannot see the jar at all.
        for i, now in enumerate((2.0, 4.0, 6.0), start=1):
            action = s.update(now, Reading(jar=None))
            if action == fs.CAST:
                continue
            break
        self.assertEqual(action, fs.CLICK)
        self.assertEqual(s.click_label, fs.EXIT_FISHING)
        self.assertIn("jellybean", s.reason)

    def test_request_stop_ends_the_bucket_at_the_next_gate(self):
        s = session()
        s.update(0.0, Reading())
        s.request_stop("the book already says the task is done")
        self.assertEqual(s.update(2.0, Reading()), fs.CLICK)
        self.assertEqual(s.click_label, fs.EXIT_FISHING)
        self.assertIn("the book", s.reason)

    def test_request_stop_does_not_land_on_top_of_a_catch_card(self):
        s = session()
        s.update(0.0, Reading())
        s.request_stop("stop")
        self.assertEqual(s.update(2.0, Reading(catch_card=(400, 265))),
                         fs.CLICK)
        self.assertEqual(s.click_label, fs.CATCH_CARD)


class DockNoBiteTests(unittest.TestCase):
    def test_a_line_with_no_bite_is_recast(self):
        s = session(no_bite_s=10.0)
        self.assertEqual(s.update(0.0, Reading()), fs.CAST)
        self.assertEqual(s.update(5.0, Reading()), fs.WAIT)
        self.assertEqual(s.update(10.0, Reading()), fs.CAST)
        self.assertEqual(s.casts, 2)

    def test_the_recast_re_aims_at_whatever_is_in_the_water_now(self):
        s = session(no_bite_s=10.0)
        s.update(0.0, Reading(fish=()))
        s.update(10.0, Reading(fish=(Blob((300, 200)),)))
        self.assertEqual(s.release_point, (500, 690))


class DockNoneReadingTests(unittest.TestCase):
    def test_none_never_advances_the_ui_give_up_clock(self):
        """A throttled tick is not evidence that the UI failed to appear."""
        s = session(ui_timeout_s=5.0)
        for now in (0.0, 10.0, 20.0, 30.0):
            self.assertEqual(s.update(now, None), fs.WAIT)
        self.assertEqual(s.phase, fs.WAIT_UI)
        self.assertFalse(s.gave_up)
        # One real reading with the UI up and it is off, with the clock long
        # past the timeout it never got to read.
        self.assertEqual(s.update(31.0, Reading()), fs.CAST)

    def test_none_is_not_the_ui_going_away(self):
        s = session()
        s.update(0.0, Reading())
        self.assertEqual(s.update(2.0, None), fs.WAIT)
        self.assertEqual(s.phase, fs.FISHING)

    def test_none_does_not_re_arm_a_catch_card(self):
        s = session()
        s.update(0.0, Reading())
        self.assertEqual(s.update(2.0, Reading(catch_card=(400, 265))),
                         fs.CLICK)
        self.assertEqual(s.update(2.5, None), fs.WAIT)
        self.assertEqual(s.update(3.0, Reading(catch_card=(400, 265))),
                         fs.WAIT)
        self.assertEqual(s.cards_clicked, 1)


class BucketFullNoticeTests(unittest.TestCase):
    """FM-53: the game's own "your fish bucket is full" modal.

    It hides the Cast disc AND the F1 coordinate readout, and nothing dismisses
    it -- so the session used to read it as the UI closing and walk the toon
    off the dock blind, which reset the run in a loop.
    """

    NOTICE = Reading(ui_present=False, bucket_full=(399, 385))

    def test_it_clicks_the_notices_exit(self):
        s = session()
        s.update(0.0, Reading())                    # UI up: cast
        self.assertEqual(s.update(1.0, self.NOTICE), fs.CLICK)
        self.assertEqual(s.click_point, (399, 385))
        self.assertEqual(s.click_label, fs.BUCKET_FULL_NOTICE)
        self.assertEqual(s.notices_clicked, 1)

    def test_the_notice_is_not_an_absent_ui(self):
        """The whole bug: absence under the modal used to end the bucket."""
        s = session(ui_absent_grace_s=2.5)
        s.update(0.0, Reading())
        actions = run(s, [self.NOTICE] * 8, start=1.0, step=1.0)
        self.assertNotIn(fs.DONE, actions)
        self.assertEqual(s.phase, fs.FISHING)

    def test_one_click_per_appearance_with_the_missed_click_escape(self):
        s = session(retry_after_s=2.0, click_cooldown_s=0.0)
        s.update(0.0, Reading())
        self.assertEqual(s.update(1.0, self.NOTICE), fs.CLICK)
        self.assertEqual(s.update(1.5, self.NOTICE), fs.WAIT)   # same appearance
        self.assertEqual(s.update(4.0, self.NOTICE), fs.CLICK)  # a MISSED click
        self.assertEqual(s.notices_clicked, 2)

    def test_an_exit_that_never_takes_escalates_rather_than_walking_off(self):
        """Leaving under the modal is the failure; a give-up is not."""
        s = session(retry_after_s=0.5, click_cooldown_s=0.0, max_card_clicks=3)
        s.update(0.0, Reading())
        actions = run(s, [self.NOTICE] * 12, start=1.0, step=1.0)
        # Raised exactly ONCE and then latched -- every later tick is a plain
        # WAIT, which is what stops it decaying into a DONE.
        self.assertEqual(actions.count(fs.ESCALATE), 1)
        self.assertTrue(s.gave_up)
        self.assertIn("bucket is full", s.reason)
        self.assertIn("coordinate", s.reason)
        # ...and it LATCHES: it must never decay into the DONE that walks away.
        self.assertEqual(s.update(60.0, Reading()), fs.WAIT)

    def test_a_dismissed_notice_re_arms_the_next_one(self):
        s = session(click_cooldown_s=0.0)
        s.update(0.0, Reading())
        self.assertEqual(s.update(1.0, self.NOTICE), fs.CLICK)
        s.update(2.0, Reading(bucket=(20, 20)))     # gone: ordinary flow again
        self.assertEqual(s.update(3.0, self.NOTICE), fs.CLICK)
        self.assertEqual(s.notices_clicked, 2)

    def test_a_skipped_look_is_still_not_a_notice(self):
        s = session()
        s.update(0.0, Reading())
        self.assertEqual(s.update(1.0, None), fs.WAIT)
        self.assertEqual(s.notices_clicked, 0)


class DockEscalationTests(unittest.TestCase):
    def test_a_ui_that_never_appears_escalates_and_says_why(self):
        s = session(ui_timeout_s=5.0)
        self.assertEqual(s.update(0.0, Reading(ui_present=False)), fs.WAIT)
        self.assertEqual(s.update(6.0, Reading(ui_present=False)),
                         fs.ESCALATE)
        self.assertTrue(s.gave_up)
        self.assertIn("never appeared", s.reason)
        self.assertIn("dock", s.reason)

    def test_an_escalation_is_raised_once_and_never_decays_into_done(self):
        """A give-up must not become the DONE that walks off to sell nothing."""
        s = session(ui_timeout_s=5.0)
        s.update(0.0, Reading(ui_present=False))
        self.assertEqual(s.update(6.0, Reading(ui_present=False)),
                         fs.ESCALATE)
        self.assertEqual(s.update(7.0, Reading(ui_present=False)), fs.WAIT)
        self.assertFalse(s.finished)

    def test_an_exit_click_that_never_takes_escalates(self):
        s = session(exit_timeout_s=5.0, max_exit_clicks=2)
        self.assertEqual(s.update(0.0, Reading(bucket=(20, 20))), fs.CLICK)
        self.assertEqual(s.update(2.0, Reading(bucket=(20, 20))), fs.CLICK)
        self.assertEqual(s.update(3.0, Reading(bucket=(20, 20))), fs.WAIT)
        self.assertEqual(s.update(9.0, Reading(bucket=(20, 20))),
                         fs.ESCALATE)
        self.assertIn("still up", s.reason)
        self.assertEqual(s.exit_clicks, 2)

    def test_an_aim_that_cannot_be_computed_escalates_rather_than_raising(self):
        """Including the case where `fishing_aim` is not installed at all.

        The default aim reaches it through a deferred import, so a missing
        module surfaces here as an exception on the first cast -- and a run
        must not die of one: the caller answers ESCALATE with the same book
        reset every other give-up routes into.
        """
        def broken(cast_center, target):
            raise ModuleNotFoundError("No module named 'fishing_aim'")

        s = session(aim_fn=broken)
        self.assertEqual(s.update(0.0, Reading()), fs.ESCALATE)
        self.assertIn("could not work out a cast", s.reason)
        self.assertTrue(s.gave_up)

    def test_a_dock_that_never_offers_a_cast_button_escalates(self):
        s = session(idle_timeout_s=10.0)
        self.assertEqual(s.update(0.0, Reading()), fs.CAST)
        self.assertEqual(s.update(5.0, Reading(cast_center=None)), fs.WAIT)
        self.assertEqual(s.update(20.0, Reading(cast_center=None)),
                         fs.ESCALATE)
        self.assertIn("MISSING", s.reason)

    def test_the_user_closing_the_ui_finishes_rather_than_escalating(self):
        """A bucket with something in it is still worth taking to the NPC."""
        s = session()
        s.update(0.0, Reading(bucket=(3, 20)))
        # Absence only starts the `ui_absent_grace_s` clock...
        self.assertEqual(s.update(2.0, Reading(ui_present=False)), fs.WAIT)
        # ...and finishes once it has persisted.
        self.assertEqual(s.update(5.0, Reading(ui_present=False)), fs.DONE)
        self.assertTrue(s.finished)
        self.assertFalse(s.gave_up)

    def test_a_transient_absent_frame_does_not_end_the_session(self):
        """The Cast disc is GREEN under a held mouse (arrow0-2.png).

        The frame captured on the tail of the bot's own drag, or while the
        lure is in flight, reads `ui_present=False` -- and one such frame used
        to walk a near-empty bucket off to the fisherman.  Absence must
        persist for `ui_absent_grace_s`; a red-disc frame in between resets
        the clock entirely.
        """
        s = session()
        self.assertEqual(s.update(0.0, Reading(bucket=(1, 20))), fs.CAST)
        self.assertEqual(s.update(0.4, Reading(ui_present=False)), fs.WAIT)
        self.assertEqual(s.phase, fs.FISHING)
        # The disc is back: the streak is over, the clock fully reset.
        self.assertEqual(s.update(1.0, Reading(bucket=(1, 20))), fs.WAIT)
        # A later lone absent frame starts a NEW streak, not the old one.
        self.assertEqual(s.update(3.5, Reading(ui_present=False)), fs.WAIT)
        self.assertEqual(s.phase, fs.FISHING)
        self.assertFalse(s.finished)


class SellStopTests(unittest.TestCase):
    def test_it_clicks_sell_all_once_and_the_panel_closing_is_the_sale(self):
        sell = fs.SellStop(settle_s=1.0)
        self.assertEqual(sell.update(0.0, Reading(sell_dialogue=None)),
                         fs.WAIT)
        self.assertEqual(sell.update(1.0, Reading(sell_dialogue=(580, 473))),
                         fs.CLICK)
        self.assertEqual(sell.click_point, (580, 473))
        self.assertEqual(sell.click_label, fs.SELL_ALL)
        # Still up on the next tick: not clicked again.
        self.assertEqual(sell.update(1.5, Reading(sell_dialogue=(580, 473))),
                         fs.WAIT)
        self.assertEqual(sell.update(2.0, Reading(sell_dialogue=None)),
                         fs.WAIT)
        self.assertEqual(sell.update(4.0, Reading(sell_dialogue=None)),
                         fs.DONE)
        self.assertTrue(sell.sold)
        self.assertEqual(sell.clicks, 1)

    def test_a_missed_click_is_retried_under_the_cap(self):
        sell = fs.SellStop(retry_after_s=2.0, max_clicks=2)
        panel = Reading(sell_dialogue=(580, 473))
        self.assertEqual(sell.update(0.0, panel), fs.CLICK)
        self.assertEqual(sell.update(1.0, panel), fs.WAIT)
        self.assertEqual(sell.update(3.0, panel), fs.CLICK)
        self.assertEqual(sell.update(6.0, panel), fs.ESCALATE)
        self.assertTrue(sell.gave_up)
        self.assertIn("still up", sell.reason)

    def test_a_panel_that_never_appears_escalates_and_says_why(self):
        sell = fs.SellStop(appear_timeout_s=5.0)
        self.assertEqual(sell.update(0.0, Reading(sell_dialogue=None)),
                         fs.WAIT)
        self.assertEqual(sell.update(6.0, Reading(sell_dialogue=None)),
                         fs.ESCALATE)
        self.assertIn("never appeared", sell.reason)

    def test_none_readings_do_not_time_the_panel_out(self):
        sell = fs.SellStop(appear_timeout_s=5.0)
        for now in (0.0, 10.0, 20.0):
            self.assertEqual(sell.update(now, None), fs.WAIT)
        self.assertFalse(sell.gave_up)
        self.assertEqual(sell.update(21.0, Reading(sell_dialogue=(580, 473))),
                         fs.CLICK)


class VocabularyTests(unittest.TestCase):
    def test_the_two_mouse_actions_are_namespaced_for_the_relay(self):
        """`navigate_mission` routes on membership, so they must not collide."""
        from ttbot.indoor import npc_interaction
        self.assertEqual(set(fs.UI_ACTIONS), {fs.CAST, fs.CLICK})
        overlap = set(fs.UI_ACTIONS) & {
            npc_interaction.ADVANCE_DIALOGUE,
            npc_interaction.CHOOSE_TASK,
            npc_interaction.BUY_GAGS,
        }
        self.assertEqual(overlap, set())

    def test_a_cast_costs_one_jellybean(self):
        """Measured off the reference captures, not assumed (see the module)."""
        self.assertEqual(fs.CAST_COST, 1)

    def test_the_aim_seam_is_imported_lazily(self):
        """A session builds and runs its non-casting paths with no `fishing_aim`.

        The module must be stdlib-only at import (that is what lets it be
        tested with nothing installed), so the geometry is reached through
        `_default_aim`'s deferred import and never at module scope.
        """
        s = fs.FishingSession()             # the DEFAULT aim function
        self.assertIs(s.aim_fn, fs._default_aim)
        self.assertEqual(s.update(0.0, Reading(ui_present=False)), fs.WAIT)
        self.assertNotIn(
            "fishing_aim",
            [name for name, mod in vars(fs).items()
             if getattr(mod, "__name__", None) == "fishing_aim"],
        )
        self.assertTrue(
            all(getattr(v, "__name__", "") != "cv2" for v in vars(fs).values())
        )


if __name__ == "__main__":       # pragma: no cover
    unittest.main()
