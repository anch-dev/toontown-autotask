"""Tests for ``--auto``: the thing that presses the dashboard's buttons.

Pure state over an injected clock, so every case is a hand-written stream of
ticks and notifications: no game, no dashboard, no book.
"""

import unittest

from ttbot.mission import auto_pilot
from ttbot.mission.auto_pilot import (
    NOTHING,
    PARK,
    REFRESH,
    START,
    SURVEY,
    AutoPilot,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class Destination:
    def __init__(self, resolvable=True, reason=""):
        self.resolvable = resolvable
        self.reason = reason


class Option:
    """A ``bot_init.TaskOption`` in the shape the pilot actually uses."""

    def __init__(self, label, *, runnable=True, reason="", key=None,
                 source="live"):
        self.label = label
        self.key = key or label
        self.source = source
        self.destination = Destination(runnable, reason)
        self.task = object()

    @property
    def runnable(self):
        return self.destination.resolvable


def pilot(**kwargs):
    clock = FakeClock()
    return AutoPilot(clock=clock, log=lambda *a, **k: None, **kwargs), clock


def idle(auto):
    """The one tick shape that lets the pilot act: idle bot, quiet book."""
    return auto.tick(busy=False, driving=False)


class TheHappyLapTests(unittest.TestCase):
    """INIT -> first task -> finish -> refresh -> next task, forever."""

    def test_the_first_thing_it_does_is_read_the_whole_book(self) -> None:
        auto, _ = pilot()
        self.assertEqual(idle(auto).action, SURVEY)

    def test_it_starts_the_first_option_on_the_list(self) -> None:
        auto, _ = pilot()
        idle(auto)
        first, second = Option("recover 3 gears"), Option("visit the HQ")
        auto.note_options([first, second], full=True)
        decision = idle(auto)
        self.assertEqual(decision.action, START)
        self.assertIs(decision.option, first)

    def test_a_finished_task_leads_to_a_tasks_only_re_read(self) -> None:
        auto, _ = pilot()
        idle(auto)
        auto.note_options([Option("a")], full=True)
        auto.note_started(True)
        auto.note_task_finished(object())
        # The whole book was read once; only the task list has gone stale.
        self.assertEqual(idle(auto).action, REFRESH)
        self.assertEqual(auto.laps, 1)

    def test_a_teleport_forces_a_WHOLE_book_read_not_a_refresh(self) -> None:
        """Where the toon IS only comes off a full survey.

        A refresh re-reads the task list and never touches the "You are in:"
        box, so a pilot that has been teleported keeps whatever playground it
        last knew.  Live 2026-08-05: the way-home teleport out of Goofy
        Speedway landed correctly and the next lap still read `area=unknown`
        and stood down, because the lap was a refresh.
        """
        auto, _ = pilot()
        idle(auto)
        auto.note_options([Option("a")], full=True)
        auto.note_started(True)
        auto.note_task_finished(object())
        self.assertEqual(idle(auto).action, REFRESH, "not the refresh baseline")
        auto.require_full_survey("teleported")
        self.assertEqual(idle(auto).action, SURVEY)

    def test_the_next_lap_starts_the_new_first_task(self) -> None:
        auto, _ = pilot()
        idle(auto)
        auto.note_options([Option("a")], full=True)
        auto.note_started(True)
        auto.note_task_finished(object())
        idle(auto)
        nxt = Option("b")
        auto.note_options([nxt, Option("c")], full=False)
        self.assertIs(idle(auto).option, nxt)

    def test_it_keeps_going_for_lap_after_lap(self) -> None:
        auto, _ = pilot()
        idle(auto)
        full = True
        for lap in range(8):
            auto.note_options([Option(f"task {lap}")], full=full)
            full = False
            decision = idle(auto)
            self.assertEqual(decision.action, START, f"lap {lap}")
            auto.note_started(True)
            auto.note_task_finished(object())
            self.assertEqual(idle(auto).action, REFRESH, f"lap {lap}")
        self.assertEqual(auto.laps, 8)
        self.assertEqual(auto.starts, 8)


class InjectedTaskTests(unittest.TestCase):
    """``--inject-task`` brought a card on purpose; auto must run THAT one.

    ``bot_init`` lists injected cards after the book's, which is right for a
    human reading the picker and wrong for auto -- taking the book's first
    means the injected card never runs while the book has anything in it.
    """

    def start(self, options):
        auto, _ = pilot()
        auto.note_options(options, full=True)
        return idle(auto)

    def test_an_injected_card_beats_a_runnable_book_task(self) -> None:
        book = Option("deliver a package")
        injected = Option("recover 4 goldfish", source="json")
        decision = self.start([book, injected])
        self.assertEqual(decision.action, START)
        self.assertIs(decision.option, injected)

    def test_an_unrunnable_injected_card_does_not_block_the_book(self) -> None:
        # The preference is over RUNNABLE options only, so an injected card
        # the resolver refuses cannot stall the lap on the one thing the bot
        # cannot do -- the same rule as "the first RUNNABLE option".
        book = Option("deliver a package")
        injected = Option("fish somewhere ungraphed", runnable=False,
                          source="json")
        decision = self.start([book, injected])
        self.assertEqual(decision.action, START)
        self.assertIs(decision.option, book)

    def test_the_book_order_is_untouched_without_an_injection(self) -> None:
        first, second = Option("recover 3 gears"), Option("visit the HQ")
        decision = self.start([first, second])
        self.assertIs(decision.option, first)


class WhenNotToActTests(unittest.TestCase):
    """The pilot only ever acts on an idle, quiet bot."""

    def test_a_running_mission_is_left_alone(self) -> None:
        auto, _ = pilot()
        self.assertFalse(auto.tick(busy=False, driving=True))

    def test_an_open_book_is_left_alone(self) -> None:
        auto, _ = pilot()
        self.assertFalse(auto.tick(busy=True, driving=False))

    def test_a_started_task_is_not_started_again(self) -> None:
        """The list is dropped on the START, not when the mission lands.

        ``load_option_mission`` hands its plan to ``offer_plan``, which is
        honoured ahead of the executor's already-finished guard -- so a
        remembered list is the one way the same task could be run twice.
        """
        auto, _ = pilot()
        idle(auto)
        auto.note_options([Option("a")], full=True)
        idle(auto)
        auto.note_started(True)
        # Even if the loop somehow ticks idle before the mission engages.
        self.assertEqual(idle(auto).action, REFRESH)

    def test_stop_stands_it_down_and_start_hands_the_buttons_back(self) -> None:
        auto, _ = pilot()
        idle(auto)
        auto.note_options([Option("a")], full=True)
        auto.pause("STOP pressed")
        self.assertFalse(idle(auto))
        auto.resume("START pressed")
        # Resuming drops what it believed: the user has just done something.
        self.assertEqual(idle(auto).action, REFRESH)

    def test_a_park_survives_until_the_user_resumes(self) -> None:
        auto, _ = pilot()
        idle(auto)
        auto.note_options([Option("fish", runnable=False)], full=True)
        self.assertEqual(idle(auto).action, PARK)
        for _ in range(5):
            self.assertFalse(idle(auto))
        auto.resume()
        self.assertEqual(idle(auto).action, REFRESH)


class NothingToRunTests(unittest.TestCase):
    def test_an_unrunnable_first_task_is_skipped_not_stalled_on(self) -> None:
        auto, _ = pilot()
        idle(auto)
        fishing = Option("catch 10 fish", runnable=False, reason="unsupported")
        hq = Option("Pick up a task from Toon HQ")
        auto.note_options([fishing, hq], full=True)
        self.assertIs(idle(auto).option, hq)

    def test_nothing_runnable_parks_with_the_resolvers_reason(self) -> None:
        auto, _ = pilot()
        idle(auto)
        auto.note_options(
            [Option("catch 10 fish", runnable=False, reason="fishing")],
            full=True,
        )
        decision = idle(auto)
        self.assertEqual(decision.action, PARK)
        self.assertIn("fishing", decision.reason)

    def test_an_empty_list_parks_rather_than_looping(self) -> None:
        """Empty means the read came back with nothing -- not "no tasks".

        A toon with no tasks still gets the Toon HQ pickup option, so a list
        with literally nothing on it is a failed read wearing a success.
        """
        auto, _ = pilot()
        idle(auto)
        auto.note_options([], full=True)
        self.assertEqual(idle(auto).action, PARK)


class TheRepeatGuardTests(unittest.TestCase):
    def test_the_same_option_may_not_be_started_forever(self) -> None:
        auto, clock = pilot(repeat_limit=3)
        idle(auto)
        for attempt in range(3):
            auto.note_options([Option("Pick up a task from Toon HQ")],
                              full=attempt == 0)
            self.assertEqual(idle(auto).action, START, f"attempt {attempt}")
            auto.note_started(True)
            idle(auto)          # the REFRESH
        auto.note_options([Option("Pick up a task from Toon HQ")], full=False)
        self.assertEqual(idle(auto).action, PARK)

    def test_a_chain_of_different_tasks_is_not_a_repeat(self) -> None:
        """A finished task is REPLACED in its slot, so slot keys repeat.

        Keying the guard on the slot would park a perfectly healthy task chain
        on its fourth stage; keying it on the label does not.
        """
        auto, _ = pilot(repeat_limit=3)
        idle(auto)
        for stage in range(6):
            option = Option(f"stage {stage}", key="live-0")
            auto.note_options([option], full=stage == 0)
            self.assertEqual(idle(auto).action, START, f"stage {stage}")
            auto.note_started(True)
            auto.note_task_finished(object())
            idle(auto)          # the REFRESH

    def test_a_refused_start_backs_off_and_then_retries_the_same_option(self) -> None:
        """A refusal moved nothing, so the list is still good -- no book read.

        The gate refuses on things the ToonTasks page does not carry (a gag
        shop it cannot route to, a laff floor), so re-reading it between
        attempts would buy nothing.
        """
        auto, clock = pilot(retry_delay_s=15.0)
        idle(auto)
        option = Option("a")
        auto.note_options([option], full=True)
        idle(auto)
        auto.note_started(False, reason="gags low and no shop to route to")
        self.assertFalse(idle(auto))
        clock.advance(16.0)
        decision = idle(auto)
        self.assertEqual(decision.action, START)
        self.assertIs(decision.option, option)

    def test_a_start_refused_the_same_way_forever_parks(self) -> None:
        auto, clock = pilot(repeat_limit=3, retry_delay_s=15.0)
        idle(auto)
        auto.note_options([Option("a")], full=True)
        for _ in range(3):
            self.assertEqual(idle(auto).action, START)
            auto.note_started(False, reason="gags low and no shop to route to")
            clock.advance(16.0)
        self.assertEqual(idle(auto).action, PARK)


class WaitingForLaffTests(unittest.TestCase):
    """FM-34: a toon that is merely hurt is waited for, not given up on."""

    def _waiting(self, **kwargs):
        auto, clock = pilot(**kwargs)
        idle(auto)
        option = Option("Defeat 3 Cogs")
        auto.note_options([option], full=True)
        return auto, clock, option

    def test_the_same_option_is_retried_after_the_heal_backoff(self) -> None:
        auto, clock, option = self._waiting(heal_retry_delay_s=20.0)
        self.assertEqual(idle(auto).action, START)
        auto.note_waiting("laff 4 is below the floor of 10")
        self.assertFalse(idle(auto))
        clock.advance(10.0)
        self.assertFalse(idle(auto))       # its own, longer backoff
        clock.advance(11.0)
        decision = idle(auto)
        self.assertEqual(decision.action, START)
        self.assertIs(decision.option, option)

    def test_healing_never_exhausts_the_repeat_guard(self) -> None:
        """The whole bug: four polite retries used to stand the run down."""
        auto, clock = pilot(repeat_limit=3, heal_retry_delay_s=20.0,
                            heal_budget_s=3600.0)
        idle(auto)
        auto.note_options([Option("Defeat 3 Cogs")], full=True)
        for _ in range(20):
            self.assertEqual(idle(auto).action, START)
            auto.note_waiting("laff 4 is below the floor of 10")
            clock.advance(21.0)
        self.assertIsNone(auto.parked)

    def test_a_toon_that_never_heals_stands_the_run_down(self) -> None:
        """Nothing drives a PARKED toon to a playground, so it cannot wait
        forever: on a street the number will never come back."""
        auto, clock = pilot(heal_retry_delay_s=20.0, heal_budget_s=600.0)
        idle(auto)
        auto.note_options([Option("Defeat 3 Cogs")], full=True)
        for _ in range(40):
            if auto.parked is not None:
                break
            idle(auto)
            auto.note_waiting("laff 4 is below the floor of 10")
            clock.advance(21.0)
        self.assertIsNotNone(auto.parked, "the heal budget never expired")
        self.assertIn("laff 4", auto.parked)
        # ...and it stays stood down until a user answers it (the START button
        # calls resume), exactly like an unreadable book does.
        self.assertFalse(idle(auto))

    def test_a_start_that_lands_ends_the_wait(self) -> None:
        auto, clock, _ = self._waiting()
        idle(auto)
        auto.note_waiting("laff 4 is below the floor of 10")
        self.assertIn("waiting", auto.describe())
        auto.note_started(True)
        self.assertIsNone(auto.waiting)
        self.assertNotIn("waiting", auto.describe())

    def test_the_list_is_kept_so_no_book_is_re_read(self) -> None:
        auto, clock, option = self._waiting(heal_retry_delay_s=20.0)
        idle(auto)
        auto.note_waiting("laff 4 is below the floor of 10")
        clock.advance(21.0)
        # START, not SURVEY/REFRESH: opening the book buys nothing here, and
        # every second it is open is a second the coordinate panel is covered.
        self.assertEqual(idle(auto).action, START)


class FailureTests(unittest.TestCase):
    def test_a_failed_task_backs_off_then_re_reads(self) -> None:
        auto, clock = pilot(retry_delay_s=15.0)
        idle(auto)
        auto.note_options([Option("a")], full=True)
        idle(auto)
        auto.note_started(True)
        auto.note_task_failed("gave up after 3 resets")
        self.assertFalse(idle(auto))
        clock.advance(16.0)
        self.assertEqual(idle(auto).action, REFRESH)

    def test_an_unreadable_book_is_retried_a_bounded_number_of_times(self) -> None:
        auto, clock = pilot(retry_delay_s=15.0, max_survey_failures=3)
        for attempt in range(2):
            self.assertEqual(idle(auto).action, SURVEY, f"attempt {attempt}")
            auto.note_survey_failed("book did not open")
            clock.advance(16.0)
        self.assertEqual(idle(auto).action, SURVEY)
        auto.note_survey_failed("book did not open")
        clock.advance(16.0)
        self.assertFalse(idle(auto))
        self.assertIn("book did not open", auto.parked or "")

    def test_a_read_that_lands_clears_the_failure_count(self) -> None:
        auto, clock = pilot(max_survey_failures=3)
        for _ in range(2):
            idle(auto)
            auto.note_survey_failed("book did not open")
            clock.advance(16.0)
        auto.note_options([Option("a")], full=True)
        idle(auto)
        auto.note_started(True)
        auto.note_task_finished(object())
        for _ in range(2):
            idle(auto)
            auto.note_survey_failed("book did not open")
            clock.advance(16.0)
        self.assertIsNone(auto.parked)

    def test_a_survey_that_never_lands_is_asked_for_again(self) -> None:
        auto, clock = pilot(survey_timeout_s=120.0)
        self.assertEqual(idle(auto).action, SURVEY)
        # It neither landed nor errored, and the worker is not busy either.
        self.assertFalse(idle(auto))
        clock.advance(121.0)
        self.assertEqual(idle(auto).action, SURVEY)


class StandDownFromOutsideTests(unittest.TestCase):
    """`stand_down` is called by the LOOP, which knows things this module cannot.

    Not decoration: `navigate_mission._leave_this_zone` has called it since
    FM-66 and FM-87's give-up is the second caller, so without the method both
    of those die with an AttributeError at the exact moment they are trying to
    end a run tidily. Committed `main` at 632429b had the call and not the
    method, which is why this test exists at all.
    """

    def test_it_parks_and_says_so(self) -> None:
        auto, _clock = pilot()
        auto.stand_down("the game stopped responding")
        self.assertIn("stopped responding", auto.parked or "")

    def test_a_parked_pilot_does_nothing_further(self) -> None:
        auto, _clock = pilot()
        auto.note_options([Option("a")], full=True)
        auto.stand_down("the game stopped responding")
        self.assertFalse(idle(auto), "acted after standing down")

    def test_it_is_idempotent_for_one_reason(self) -> None:
        # The conditions this exists for are true on every tick afterwards, so
        # one stand-down has to be one event, not one line per tick.
        lines: list = []
        auto = AutoPilot(clock=FakeClock(), log=lines.append)
        for _ in range(5):
            auto.stand_down("the game stopped responding")
        self.assertEqual(
            len([line for line in lines if "standing down" in line]), 1)


class OptionShapeTests(unittest.TestCase):
    """The pilot reads options duck-typed; these are the fallbacks."""

    def test_runnable_falls_back_to_the_destination(self) -> None:
        class Bare:
            label = "bare"
            destination = Destination(True)

        self.assertTrue(auto_pilot.is_runnable(Bare()))

    def test_an_option_with_no_destination_is_not_runnable(self) -> None:
        class Bare:
            label = "bare"

        self.assertFalse(auto_pilot.is_runnable(Bare()))

    def test_the_label_is_the_identity_and_the_key_is_the_fallback(self) -> None:
        class Keyed:
            key = "live-0"

        self.assertEqual(auto_pilot.option_label(Option("a task")), "a task")
        self.assertEqual(auto_pilot.option_label(Keyed()), "live-0")


class AutoRequestedTests(unittest.TestCase):
    """Which runs drive the task list by themselves (navigate_mission)."""

    class Args:
        def __init__(self, **kwargs):
            self.auto = None
            self.idle = False
            self.inject_task = None
            self.mission = None
            self.task_mission = False
            self.__dict__.update(kwargs)

    def requested(self, **kwargs) -> bool:
        # Imported here: navigate_mission pulls in torch/cv2 at module scope
        # and nothing else in this file needs it.
        from ttbot.mission.navigate_mission import auto_requested

        return auto_requested(self.Args(**kwargs))

    def test_a_bare_run_drives_the_task_list(self) -> None:
        self.assertTrue(self.requested())

    def test_idle_means_the_user_wants_the_buttons(self) -> None:
        self.assertFalse(self.requested(idle=True))

    def test_an_injected_task_is_driven_rather_than_opted_out_of(self) -> None:
        # It used to opt OUT, and the pairing was incoherent: auto off does not
        # turn the placeholder mission off, and the provider is polled in IDLE
        # only, so a bare --inject-task run drove loopylane-danger-loop and
        # never asked for the injected card at all.
        self.assertTrue(self.requested(inject_task="tasks.json"))

    def test_the_buttons_are_still_one_word_away(self) -> None:
        # The two-stage confirm workflow (DASHBOARD.md): INIT, look at what
        # resolved, START.
        self.assertFalse(self.requested(inject_task="tasks.json", idle=True))
        self.assertFalse(self.requested(inject_task="tasks.json", auto=False))

    def test_task_mission_runs_the_injected_task_itself(self) -> None:
        # The dev shortcut activates the executor directly, so there is no
        # hand-off for auto to make.
        self.assertFalse(self.requested(inject_task="tasks.json",
                                        task_mission=True))

    def test_naming_a_mission_asks_for_that_mission(self) -> None:
        self.assertFalse(self.requested(mission="loopylane-loop"))

    def test_the_flag_overrides_every_opt_out(self) -> None:
        self.assertTrue(self.requested(auto=True, idle=True,
                                       mission="loopylane-loop"))
        self.assertFalse(self.requested(auto=False))


class StandDownTests(unittest.TestCase):
    """Parking from OUTSIDE the decide cycle.

    For conditions this module cannot see: above all "the toon is in a zone
    nothing can drive it out of", which is established by a book reading the
    live loop takes.
    """

    def _auto(self):
        lines = []
        return AutoPilot(clock=lambda: 0.0, log=lines.append), lines

    def test_it_parks_and_says_why(self) -> None:
        auto, lines = self._auto()
        auto.stand_down("Donald's Dock is not a place the bot can work from")
        self.assertIn("Donald's Dock", auto.parked)
        self.assertTrue(any("standing down" in line for line in lines))

    def test_a_parked_pilot_stops_acting(self) -> None:
        # Parking does not end the RUN -- the buttons stay live and the
        # supervisor's stand-down watchdog is what decides what happens next.
        # It ends the pilot's own decisions, which is the whole mechanism.
        auto, _ = self._auto()
        auto.stand_down("nowhere to work")
        self.assertEqual(auto.tick(busy=False, driving=False), NOTHING)
        self.assertIn("nowhere to work", auto.describe())

    def test_repeating_the_same_reason_is_one_event(self) -> None:
        # The condition is usually true on every tick afterwards; the console
        # line belongs on the edge.
        auto, lines = self._auto()
        for _ in range(5):
            auto.stand_down("nowhere to work")
        self.assertEqual(
            len([line for line in lines if "standing down" in line]), 1)


if __name__ == "__main__":
    unittest.main()
