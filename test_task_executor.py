"""End-to-end tests for the TaskExecutor over a fake runner + provider.

The executor is pure control flow, so these drive it tick-by-tick with fake
directives/snapshots -- no game, GPU or real MissionRunner needed.
"""

import unittest

from battle_report import BattleReport
from mission_contracts import HandlerResult
from task_executor import ExecutorTick, ProgressReading, TaskExecutor
from task_provider import StaticTaskProvider
from task_resolver import COG, DOOR, CogSpec, ResolvedDestination


# --- fakes -----------------------------------------------------------------

class FakeRunner:
    def __init__(self):
        self.state = "IDLE"
        self.current_task = None
        self.mission = None
        self.park_calls = 0
        # The wave-2 handler registry. Empty by default on purpose: with no
        # BATTLE handler there is no battle report, and the tally must behave
        # exactly as it did before the seam existed.
        self.handlers = {}

    def park(self):
        self.state = "IDLE"
        self.park_calls += 1

    def arm_battle_report(self, report):
        """Stand in for BattleHandler publishing a report for the last fight."""
        self.handlers["BATTLE"] = type(
            "_FakeBattleHandler", (), {"last_battle_report": report}
        )()


class FakeDirective:
    def __init__(self, state, failure=None):
        self.state = state
        self.failure = failure
        self.status = state


class FakeSnapshot:
    """Just the two fields the INSIDE phase reads off a TickSnapshot."""

    def __init__(self, now=0.0, black_screen=False):
        self.now = now
        self.black_screen = black_screen


def _walk_out(ex, t0=0.0, state="DONE"):
    """The user's half of a visit: time inside, then the walk back out.

    The entry blackout clears (the toon is in the building), the NPC
    conversation happens, and then the door blacks the screen out and back in
    one more time -- which is the only signal the executor waits for.
    """
    ex.post_update(FakeDirective(state), FakeSnapshot(t0, False), None)
    ex.post_update(FakeDirective(state), FakeSnapshot(t0 + 5.0, False), None)
    ex.post_update(FakeDirective(state), FakeSnapshot(t0 + 20.0, True), None)
    ex.post_update(FakeDirective(state), FakeSnapshot(t0 + 21.0, False), None)
    return ex.post_update(
        FakeDirective(state), FakeSnapshot(t0 + 23.0, False), None
    )


class FakeVerifier:
    """Scripted ProgressVerifier: hands back queued book readings on demand.

    ``busy_for`` refuses that many ``start`` calls the way the live probe does
    when an abandoned read is still finishing (retry, not refusal); ``delay``
    is how many ticks a started read takes before ``poll`` answers.
    """

    def __init__(self, readings=(), *, verifiable=True, busy_for=0, delay=0):
        self.readings = list(readings)
        self.verifiable = verifiable
        self.busy_for = busy_for
        self.delay = delay
        self.starts = 0
        self._pending = None
        self._delay_left = 0

    def can_verify(self, task):
        return self.verifiable

    def start(self, task):
        if self.busy_for > 0:
            self.busy_for -= 1
            return False
        self.starts += 1
        self._pending = self.readings.pop(0) if self.readings else None
        self._delay_left = self.delay
        return True

    def poll(self):
        if self._pending is None:
            return None                     # read still running
        if self._delay_left > 0:
            self._delay_left -= 1
            return None
        reading, self._pending = self._pending, None
        return reading


class FakeSnap:
    """A snapshot with a clock, for the verification timeout."""

    def __init__(self, now=0.0):
        self.now = now


_SNAP = object()   # opaque; the executor only forwards it to the exit handler


def _visit_dest():
    return ResolvedDestination(
        resolvable=True, target_kind=DOOR, street="loopylane",
        street_name="Loopy Lane", door_node=32, building="Bottled Cans",
    )


def _cog_dest(count=1, min_level=None):
    return ResolvedDestination(
        resolvable=True, target_kind=COG, street="loopylane",
        street_name="Loopy Lane",
        cog_spec=CogSpec(name="Bloodsucker", dept="Lawbot", count=count,
                         min_level=min_level),
    )


def _make(
    runner,
    provider,
    *,
    resolve_map,
    auto_start=False,
    verifier=None,
    **kwargs,
):
    loaded = []

    def on_load(mission):
        loaded.append(mission)
        runner.mission = mission
        runner.state = "ACQUIRING"

    ex = TaskExecutor(
        runner,
        provider=provider,
        on_load=on_load,
        planner_for=None,   # -> start_on_street False (deterministic prefix)
        resolve_fn=lambda task, path: resolve_map[task],
        auto_start=auto_start,
        verifier=verifier,
        log=lambda *a, **k: None,
        **kwargs,
    )
    ex._loaded = loaded
    return ex


def _win(ex, snap=_SNAP, pos=(0.0, 0.0)):
    """One won battle: the BATTLE -> ACQUIRING edge the executor counts."""
    ex.post_update(FakeDirective("BATTLE"), snap, pos)
    return ex.post_update(FakeDirective("ACQUIRING"), snap, pos)


def _hunt(count, verifier, provider=None, **kwargs):
    """A started cog hunt for ``count`` with ``verifier`` wired in."""
    runner = FakeRunner()
    cog = object()
    runner.current_task = cog
    runner.state = "ACQUIRING"
    provider = provider if provider is not None else StaticTaskProvider([cog])
    ex = _make(
        runner, provider, resolve_map={cog: _cog_dest(count=count)},
        verifier=verifier, **kwargs,
    )
    ex.pre_update((0.0, 0.0))
    return runner, provider, ex


# --- tests -----------------------------------------------------------------

class ActivationTests(unittest.TestCase):
    def test_no_task_stays_dormant_runs_static(self) -> None:
        runner = FakeRunner()
        runner.state = "ACQUIRING"          # START pressed, but no task queued
        provider = StaticTaskProvider([])
        ex = _make(runner, provider, resolve_map={})
        ex.pre_update(position=(0.0, 0.0))
        self.assertFalse(ex.active)
        tick = ex.post_update(FakeDirective("DONE"), _SNAP, (0.0, 0.0))
        self.assertFalse(tick.handled)      # loop breaks on DONE as today
        self.assertEqual(runner.park_calls, 0)

    def test_start_with_task_activates_and_loads(self) -> None:
        runner = FakeRunner()
        task = object()
        runner.current_task = task
        runner.state = "ACQUIRING"          # left IDLE via START
        provider = StaticTaskProvider([task])
        ex = _make(runner, provider, resolve_map={task: _visit_dest()})
        ex.pre_update(position=(0.0, 0.0))
        self.assertTrue(ex.active)
        self.assertEqual(ex.plan.kind, "VISIT")
        self.assertEqual(len(ex._loaded), 1)
        self.assertIs(runner.mission, ex._loaded[0])

    def test_a_hold_keeps_the_detour_mission_on_the_runner(self) -> None:
        """The gag-shop detour drives its own mission with the task still queued.

        Without the hold the executor resolved that queued task on the very next
        pre_update and loaded the TASK's mission over the detour -- START looked
        like it had ignored the low-gag verdict and driven straight to the task.
        """
        runner = FakeRunner()
        task = object()
        runner.current_task = task
        runner.state = "ACQUIRING"          # driving to the gag shop
        provider = StaticTaskProvider([task])
        ex = _make(runner, provider, resolve_map={task: _visit_dest()})
        ex.hold("gag-shop detour")
        for _ in range(5):
            ex.pre_update(position=(0.0, 0.0))
        self.assertFalse(ex.active)
        self.assertEqual(ex._loaded, [])
        # Parked inside the shop: DONE must not be consumed as a task outcome.
        self.assertFalse(
            ex.post_update(FakeDirective("DONE"), _SNAP, (0.0, 0.0)).handled
        )
        self.assertEqual(runner.park_calls, 0)

    def test_release_lets_the_offered_task_plan_start(self) -> None:
        """Restocked: START re-loads the task and hands the plan over."""
        runner = FakeRunner()
        task = object()
        runner.current_task = task
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([task])
        ex = _make(runner, provider, resolve_map={task: _visit_dest()})
        ex.hold("gag-shop detour")
        ex.pre_update(position=(0.0, 0.0))
        ex.release()
        ex.pre_update(position=(0.0, 0.0))
        self.assertTrue(ex.active)
        self.assertEqual(ex.plan.kind, "VISIT")

    def test_auto_start_activates_from_idle_without_start(self) -> None:
        runner = FakeRunner()          # stays IDLE, no current_task
        task = object()
        provider = StaticTaskProvider([task])
        ex = _make(runner, provider, resolve_map={task: _cog_dest()},
                   auto_start=True)
        ex.pre_update(position=(0.0, 0.0))
        self.assertTrue(ex.active)
        self.assertEqual(ex.plan.kind, "COG")


class FinishedTaskStaysFinishedTests(unittest.TestCase):
    """A task the executor is done with must not restart itself (FM-22).

    ``runner.current_task`` is the runner's display/queue slot and deliberately
    outlives the ack (the gag-shop hold depends on that).  ``_activate`` read it
    as its activation source, so with ``auto_start`` on the executor picked the
    just-acked task straight back off the runner one tick after parking.  Live
    2026-07-27 a completed Bloodsucker hunt restarted three times, and a parked
    failure re-entered ACQUIRING every 15 s forever.
    """

    def _finished_hunt(self):
        """An auto_start hunt for 1 cog, fought and won: acked and parked."""
        runner = FakeRunner()
        cog = object()
        runner.current_task = cog
        provider = StaticTaskProvider([cog])
        ex = _make(runner, provider, resolve_map={cog: _cog_dest(count=1)},
                   auto_start=True, auto_next=True)
        ex.pre_update((0.0, 0.0))
        _win(ex)
        ex.pre_update((0.0, 0.0))               # applies the pending park
        return runner, provider, ex, cog

    def test_completed_task_is_not_picked_up_again(self) -> None:
        runner, provider, ex, cog = self._finished_hunt()
        self.assertFalse(ex.active)
        self.assertEqual(runner.state, "IDLE")
        self.assertEqual(len(provider), 0)      # acked
        # The runner still carries it -- that is what the dashboard names --
        # and the executor must nevertheless stay dormant, tick after tick.
        self.assertIs(runner.current_task, cog)
        loaded = len(ex._loaded)
        for _ in range(5):
            ex.pre_update((0.0, 0.0))
            self.assertFalse(ex.active)
            self.assertEqual(runner.state, "IDLE")
        self.assertEqual(len(ex._loaded), loaded)   # no second mission

    def test_parked_failure_does_not_restart_the_task(self) -> None:
        runner = FakeRunner()
        cog = object()
        runner.current_task = cog
        provider = StaticTaskProvider([cog])
        ex = _make(runner, provider, resolve_map={cog: _cog_dest(count=1)},
                   auto_start=True)
        ex.pre_update((0.0, 0.0))
        ex.post_update(FakeDirective("FAILED", failure="wedged"), _SNAP, None)
        self.assertFalse(ex.active)
        self.assertEqual(len(provider), 1)          # NOT acked
        loaded = len(ex._loaded)
        for _ in range(5):
            ex.pre_update((0.0, 0.0))
            self.assertFalse(ex.active)
        self.assertEqual(len(ex._loaded), loaded)
        self.assertIn("wedged", ex.failure_reason)

    def test_START_can_still_re_run_the_same_task(self) -> None:
        """The dashboard's re-run path is offer_plan, which _activate honours.

        The guard is against the executor RESURRECTING a task by itself, not
        against the user asking for it again -- START resolves and loads the
        plan itself and hands it over, so a deliberate retry still works.
        """
        runner, provider, ex, cog = self._finished_hunt()
        plan = ex._plan_task(cog, (0.0, 0.0))
        ex.offer_plan(cog, plan)
        runner.state = "ACQUIRING"                  # runner.start()
        ex.pre_update((0.0, 0.0))
        self.assertTrue(ex.active)
        self.assertEqual(ex.plan.kind, "COG")
        self.assertEqual(ex.defeats, 0)

    def test_auto_next_still_chains_into_the_next_task(self) -> None:
        """The guard is per-task: a queued SECOND task must still start."""
        runner = FakeRunner()
        first, second = object(), object()
        runner.current_task = first
        provider = StaticTaskProvider([first, second])
        ex = _make(
            runner, provider,
            resolve_map={first: _cog_dest(count=1), second: _visit_dest()},
            auto_start=True, auto_next=True,
        )
        ex.pre_update((0.0, 0.0))
        _win(ex)
        ex.pre_update((0.0, 0.0))
        self.assertTrue(ex.active)
        self.assertEqual(ex.plan.kind, "VISIT")
        self.assertIs(runner.current_task, second)


class VisitThenCogEndToEndTests(unittest.TestCase):
    def test_full_two_task_run(self) -> None:
        runner = FakeRunner()
        visit, cog = object(), object()
        runner.current_task = visit
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([visit, cog])
        ex = _make(
            runner, provider,
            resolve_map={visit: _visit_dest(), cog: _cog_dest(count=1)},
        )
        pos = (0.0, 0.0)

        # 1) activate visit
        ex.pre_update(pos)
        self.assertEqual(ex.plan.kind, "VISIT")

        # 2) driving to the door
        tick = ex.post_update(FakeDirective("DRIVING"), _SNAP, pos)
        self.assertFalse(tick.handled)
        self.assertEqual(ex.phase_text, "driving to Bottled Cans")

        # 3) through the door -> parked inside, waiting for the user
        tick = ex.post_update(FakeDirective("DONE"), FakeSnapshot(0.0, True), pos)
        self.assertTrue(tick.handled)
        self.assertFalse(tick.controls_enabled)     # the user drives indoors
        self.assertEqual(ex.phase, TaskExecutor.INSIDE)
        self.assertEqual(len(provider), 2)          # NOT acked on the way in

        # 4) the user comes back out -> ack visit, queue cog (pending)
        tick = _walk_out(ex, t0=10.0)
        self.assertTrue(tick.handled)
        self.assertEqual(len(provider), 1)          # visit acked, cog remains
        self.assertIs(provider.poll(), cog)

        # 5) pre_update applies the pending load of the cog mission
        ex.pre_update(pos)
        self.assertEqual(ex.plan.kind, "COG")
        self.assertEqual(ex.defeats, 0)
        self.assertEqual(len(ex._loaded), 2)

        # 6) hunting, then a battle, then the win (BATTLE -> ACQUIRING)
        ex.post_update(FakeDirective("DRIVING"), _SNAP, pos)
        self.assertEqual(ex.phase_text, "hunting 0/1 Bloodsucker")
        ex.post_update(FakeDirective("BATTLE"), _SNAP, pos)
        tick = ex.post_update(FakeDirective("ACQUIRING"), _SNAP, pos)
        self.assertEqual(ex.defeats, 1)
        self.assertTrue(tick.handled)               # count met -> complete

        # 7) cog acked, provider empty -> pending park
        self.assertEqual(len(provider), 0)
        ex.pre_update(pos)
        self.assertFalse(ex.active)
        self.assertEqual(runner.state, "IDLE")
        self.assertGreaterEqual(runner.park_calls, 1)

    def test_multi_defeat_count_needs_multiple_wins(self) -> None:
        runner = FakeRunner()
        cog = object()
        runner.current_task = cog
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([cog])
        ex = _make(runner, provider, resolve_map={cog: _cog_dest(count=3)})
        ex.pre_update((0.0, 0.0))
        for expected in (1, 2, 3):
            ex.post_update(FakeDirective("DRIVING"), _SNAP, (0.0, 0.0))
            ex.post_update(FakeDirective("BATTLE"), _SNAP, (0.0, 0.0))
            tick = ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
            self.assertEqual(ex.defeats, expected)
            if expected < 3:
                self.assertFalse(tick.handled)      # keep hunting
        self.assertTrue(tick.handled)               # third win completes
        self.assertEqual(len(provider), 0)


class VisitInsideTests(unittest.TestCase):
    """A visit finishes when the USER walks back out, not when the bot walks in.

    Entering the building used to be the whole visit: the executor drove a
    door-recovery handler straight back out and acked. So a Toon HQ task read as
    complete the moment the toon stepped inside -- before the NPC had said a
    word, and with the bot walking the toon out from under the user.
    """

    def _visit(self, **kwargs):
        runner = FakeRunner()
        visit = object()
        runner.current_task = visit
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([visit])
        ex = _make(runner, provider, resolve_map={visit: _visit_dest()},
                   **kwargs)
        ex.pre_update((0.0, 0.0))
        return runner, provider, ex, visit

    def test_entering_the_building_does_not_finish_the_task(self):
        runner, provider, ex, _ = self._visit()
        # Parked inside for a good while: the NPC conversation is the user's.
        ex.post_update(FakeDirective("DONE"), FakeSnapshot(0.0, True), None)
        for t in (1.0, 5.0, 30.0, 120.0, 300.0):
            tick = ex.post_update(FakeDirective("DONE"), FakeSnapshot(t), None)
            self.assertTrue(tick.handled)         # the loop must not end the run
            self.assertFalse(tick.controls_enabled)
            self.assertEqual(ex.phase, TaskExecutor.INSIDE)
        self.assertEqual(len(provider), 1)        # still not acked
        self.assertEqual(runner.park_calls, 0)

    def test_walking_back_out_finishes_it(self):
        runner, provider, ex, visit = self._visit()
        ex.post_update(FakeDirective("DONE"), FakeSnapshot(0.0, True), None)
        _walk_out(ex, t0=1.0)
        self.assertEqual(len(provider), 0)        # acked on the way OUT

    def test_it_parks_for_the_user_instead_of_chaining(self):
        """auto_next off (the dashboard): one task per START."""
        finished = []
        runner, provider, ex, visit = self._visit(
            auto_next=False, on_finished=finished.append,
        )
        ex.post_update(FakeDirective("DONE"), FakeSnapshot(0.0, True), None)
        _walk_out(ex, t0=1.0)
        ex.pre_update(None)                       # applies the pending park
        self.assertFalse(ex.active)
        self.assertEqual(runner.state, "IDLE")
        self.assertEqual(finished, [visit])       # -> caller re-reads the tasks
        self.assertIn("press START", ex.phase_text)

    def test_a_stop_inside_the_building_does_not_ack(self):
        runner, provider, ex, _ = self._visit()
        ex.post_update(FakeDirective("DONE"), FakeSnapshot(0.0, True), None)
        ex.post_update(FakeDirective("IDLE"), FakeSnapshot(5.0), None)
        self.assertFalse(ex.active)
        self.assertEqual(len(provider), 1)        # kept for a re-START

    def test_the_entry_blackout_is_not_the_exit(self):
        """The way in and the way out look identical; only parity tells them apart."""
        runner, provider, ex, _ = self._visit()
        # DONE lands on the entry blackout's first frame and it lasts a while.
        for t in (0.0, 0.5, 1.0, 2.0, 3.0):
            ex.post_update(FakeDirective("DONE"), FakeSnapshot(t, True), None)
        # Then the interior. Long enough to matter, never black again.
        for t in (4.0, 10.0, 60.0):
            ex.post_update(FakeDirective("DONE"), FakeSnapshot(t), None)
        self.assertEqual(len(provider), 1)
        self.assertEqual(ex.phase, TaskExecutor.INSIDE)


class VerificationTests(unittest.TestCase):
    """The book, not the executor's tally, decides when a hunt is done."""

    def test_the_book_confirms_the_belief_and_the_task_is_acked(self) -> None:
        verifier = FakeVerifier([ProgressReading(progress=(1, 1))])
        runner, provider, ex = _hunt(1, verifier)
        tick = _win(ex)
        # Believed done, but NOT acked: standing still with the book open.
        self.assertTrue(tick.handled)
        self.assertTrue(tick.release_keys)
        self.assertEqual(ex.phase, ex.VERIFY)
        self.assertEqual(len(provider), 1)
        ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))   # start
        ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))   # read
        self.assertEqual(verifier.starts, 1)
        self.assertEqual(len(provider), 0)                             # acked

    def test_a_book_that_disagrees_sends_the_toon_back_to_hunting(self) -> None:
        verifier = FakeVerifier([
            ProgressReading(progress=(1, 3)),      # not done after all
            ProgressReading(progress=(3, 3)),      # done two wins later
        ])
        runner, provider, ex = _hunt(1, verifier)
        _win(ex)
        for _ in range(2):
            ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        # Calibrated off the book: 1 of 3, not the 1 of 1 the resolver planned.
        self.assertEqual(ex.phase, ex.RUN)
        self.assertEqual((ex.defeats, ex.required), (1, 3))
        self.assertEqual(len(provider), 1)                             # no ack
        tick = _win(ex)
        self.assertFalse(tick.handled)          # 2 of 3: no second book trip
        self.assertEqual(verifier.starts, 1)
        _win(ex)                                # 3 of 3: believed done again
        for _ in range(2):
            ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        self.assertEqual(verifier.starts, 2)
        self.assertEqual(len(provider), 0)

    def test_the_book_wins_over_a_miscounted_tally(self) -> None:
        verifier = FakeVerifier([ProgressReading(progress=(2, 5))])
        runner, provider, ex = _hunt(5, verifier)
        for _ in range(5):
            _win(ex)
        self.assertEqual(ex.defeats, 5)
        for _ in range(2):
            ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        self.assertEqual(ex.defeats, 2)         # two of those five did not count
        self.assertEqual(ex.phase, ex.RUN)

    def test_an_unverifiable_task_acks_on_the_bots_own_count(self) -> None:
        # An injected task is not in the book at all -- no read is even started.
        verifier = FakeVerifier([ProgressReading(progress=(9, 9))],
                                verifiable=False)
        runner, provider, ex = _hunt(1, verifier)
        _win(ex)
        self.assertEqual(verifier.starts, 0)
        self.assertEqual(len(provider), 0)

    def test_no_verifier_at_all_keeps_the_old_ack_on_belief(self) -> None:
        runner, provider, ex = _hunt(1, None)
        _win(ex)
        self.assertEqual(len(provider), 0)

    def test_an_inconclusive_read_falls_back_to_the_count(self) -> None:
        verifier = FakeVerifier([ProgressReading(error="book never opened")])
        runner, provider, ex = _hunt(1, verifier)
        _win(ex)
        for _ in range(2):
            ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        self.assertEqual(len(provider), 0)      # acked rather than stranded

    def test_a_busy_reader_is_retried_not_read_as_a_refusal(self) -> None:
        verifier = FakeVerifier([ProgressReading(progress=(1, 1))], busy_for=2)
        runner, provider, ex = _hunt(1, verifier)
        _win(ex)
        for _ in range(2):
            ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        self.assertEqual(verifier.starts, 0)
        self.assertEqual(ex.phase, ex.VERIFY)   # still waiting, still not acked
        self.assertEqual(len(provider), 1)
        for _ in range(2):
            ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        self.assertEqual(verifier.starts, 1)
        self.assertEqual(len(provider), 0)

    def test_a_battle_mid_check_defers_it_instead_of_acking(self) -> None:
        verifier = FakeVerifier([
            ProgressReading(progress=(1, 1)),
            ProgressReading(progress=(2, 2)),
        ], delay=5)
        runner, provider, ex = _hunt(1, verifier)
        _win(ex)
        ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))   # start
        tick = ex.post_update(FakeDirective("BATTLE"), _SNAP, (0.0, 0.0))
        self.assertFalse(tick.handled)          # fight; the read is worthless
        self.assertEqual(ex.phase, ex.RUN)
        self.assertEqual(len(provider), 1)
        # Winning that battle re-triggers the whole check.
        ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        self.assertEqual(ex.phase, ex.VERIFY)
        # Deferring is not a disagreement and must not spend a verify round.
        self.assertEqual(ex.verify_rounds, 0)

    def test_a_reset_mid_check_defers_it_and_resumes_the_hunt(self) -> None:
        # A book RESET must never race a book read.
        verifier = FakeVerifier([ProgressReading(progress=(1, 1))], delay=5)
        runner, provider, ex = _hunt(1, verifier)
        _win(ex)
        ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))   # start
        tick = ex.post_update(FakeDirective("RESET"), _SNAP, (0.0, 0.0))
        self.assertFalse(tick.handled)          # the reset handler owns the tick
        self.assertEqual(ex.phase, ex.RUN)
        ex.post_update(FakeDirective("IDLE"), _SNAP, (0.0, 0.0))
        self.assertTrue(ex.active)              # resumed, not failed
        self.assertEqual(ex.defeats, 1)         # the defeat still counts
        self.assertEqual(len(provider), 1)      # and still not acked

    def test_a_read_that_never_finishes_times_out_onto_the_count(self) -> None:
        verifier = FakeVerifier([])             # started, never answers
        runner, provider, ex = _hunt(1, verifier, verify_timeout=30.0)
        _win(ex, snap=FakeSnap(100.0))
        ex.post_update(FakeDirective("ACQUIRING"), FakeSnap(101.0), (0.0, 0.0))
        self.assertEqual(len(provider), 1)
        ex.post_update(FakeDirective("ACQUIRING"), FakeSnap(131.0), (0.0, 0.0))
        self.assertEqual(len(provider), 0)

    def test_a_book_that_never_agrees_parks_the_run(self) -> None:
        # The tally moves, the book does not: the defeats are not counting
        # (the wrong cog for a WANTED task looks exactly like this).
        verifier = FakeVerifier([ProgressReading(progress=(0, 1))] * 2)
        runner, provider, ex = _hunt(1, verifier, max_verify_rounds=2)
        for _ in range(2):
            _win(ex)
            for _ in range(2):
                ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        self.assertFalse(ex.active)
        self.assertEqual(len(provider), 1)      # NOT acked
        self.assertIn("not counting", ex.failure_reason)
        self.assertGreaterEqual(runner.park_calls, 1)

    def test_a_card_gone_from_the_page_acks_without_any_n_of_m(self) -> None:
        """A finished task is not ticked, it is REPLACED by its turn-in card."""
        verifier = FakeVerifier([ProgressReading(pending=False, error="no bar")])
        runner, provider, ex = _hunt(1, verifier)
        _win(ex)
        for _ in range(2):
            ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        self.assertEqual(len(provider), 0)

    def test_a_visit_is_never_verified(self) -> None:
        """A visit card has no progress bar; the book cannot answer for it.

        What replaces the check is the walk back out plus a fresh task survey
        (``on_finished``) -- a completed visit shows up as a DIFFERENT task.
        """
        runner = FakeRunner()
        visit = object()
        runner.current_task = visit
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([visit])
        verifier = FakeVerifier([ProgressReading(progress=(0, 1))])
        ex = _make(runner, provider, resolve_map={visit: _visit_dest()},
                   verifier=verifier)
        ex.pre_update((0.0, 0.0))
        ex.post_update(FakeDirective("DONE"), FakeSnapshot(0.0, True), (0.0, 0.0))
        _walk_out(ex, t0=1.0)
        self.assertEqual(verifier.starts, 0)
        self.assertEqual(len(provider), 0)


class CountlessHuntTests(unittest.TestCase):
    """A RECOVER hunt: the card prints no count, so the tally is not evidence.

    The item drops at random, so ``defeat_count`` is 1 only to bring every won
    fight back to the book, and only the book -- "is my card still on the
    page?" -- may end the hunt.  Acking on the tally is the bug this guards:
    it ended a recover task after the first cog, whatever dropped.
    """

    def _hunt(self, verifier, **kwargs):
        runner = FakeRunner()
        cog = object()
        runner.current_task = cog
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([cog])
        ex = _make(
            runner, provider, resolve_map={cog: _cog_dest(count=None)},
            verifier=verifier, **kwargs,
        )
        ex.pre_update((0.0, 0.0))
        return runner, provider, ex

    def _check(self, ex):
        """Run the two ticks a started-then-answered book read takes."""
        for _ in range(2):
            ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))

    def test_the_plan_knows_the_count_is_not_evidence(self) -> None:
        _runner, _provider, ex = self._hunt(FakeVerifier([]))
        self.assertFalse(ex.plan.count_known)
        self.assertEqual(ex.required, 1)

    def test_a_card_still_on_the_page_means_keep_hunting(self) -> None:
        verifier = FakeVerifier([
            ProgressReading(pending=True, error="no bar"),
            ProgressReading(pending=False, error="no bar"),
        ])
        runner, provider, ex = self._hunt(verifier)
        _win(ex)
        self._check(ex)
        self.assertEqual(ex.phase, ex.RUN)
        self.assertEqual(len(provider), 1)          # NOT acked after one cog
        # The expected answer while the hunt runs: it must not spend a round.
        self.assertEqual(ex.verify_rounds, 0)
        # ... and the next fight checks again, which is where it finally lands.
        _win(ex)
        self._check(ex)
        self.assertEqual(verifier.starts, 2)
        self.assertEqual(len(provider), 0)

    def test_an_unreadable_book_keeps_hunting_and_spends_a_round(self) -> None:
        verifier = FakeVerifier([ProgressReading(error="book never opened")] * 2)
        runner, provider, ex = self._hunt(verifier, max_verify_rounds=2)
        _win(ex)
        self._check(ex)
        self.assertEqual(ex.phase, ex.RUN)
        self.assertEqual(len(provider), 1)          # not acked on the tally
        self.assertEqual(ex.verify_rounds, 1)
        # A reader that never works parks the run rather than acking blind.
        _win(ex)
        self._check(ex)
        self.assertFalse(ex.active)
        self.assertEqual(len(provider), 1)
        self.assertIn("could not confirm", ex.failure_reason)

    def test_an_empty_page_is_not_read_as_a_finished_task(self) -> None:
        """``pending`` None is "cannot tell" -- a failed read looks like this."""
        verifier = FakeVerifier([ProgressReading(pending=None, error="empty")])
        runner, provider, ex = self._hunt(verifier)
        _win(ex)
        self._check(ex)
        self.assertEqual(len(provider), 1)

    def test_the_status_line_does_not_claim_one_of_one(self) -> None:
        _runner, _provider, ex = self._hunt(FakeVerifier([]))
        self.assertNotIn("/1", ex.phase_text)

    def test_a_counted_hunt_still_acks_on_its_own_tally(self) -> None:
        """Regression guard: WANTED cards are untouched by any of this."""
        verifier = FakeVerifier([ProgressReading(error="book never opened")])
        runner, provider, ex = _hunt(1, verifier)
        self.assertTrue(ex.plan.count_known)
        _win(ex)
        self._check(ex)
        self.assertEqual(len(provider), 0)


class FailurePathTests(unittest.TestCase):
    def test_unresolvable_task_is_not_acked(self) -> None:
        runner = FakeRunner()
        task = object()
        runner.current_task = task
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([task])
        bad = ResolvedDestination(resolvable=False, reason="building not found")
        ex = _make(runner, provider, resolve_map={task: bad})
        ex.pre_update((0.0, 0.0))
        self.assertFalse(ex.active)
        self.assertIn("building not found", ex.failure_reason)
        self.assertEqual(len(provider), 1)          # NOT acked
        self.assertGreaterEqual(runner.park_calls, 1)

    def test_unsupported_street_is_not_acked(self) -> None:
        runner = FakeRunner()
        task = object()
        runner.current_task = task
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([task])
        dest = ResolvedDestination(
            resolvable=True, target_kind=COG, street="altoavenue",
            street_name="Alto Avenue", cog_spec=CogSpec(name="Cog"),
        )
        ex = _make(runner, provider, resolve_map={task: dest})
        ex.pre_update((0.0, 0.0))
        self.assertFalse(ex.active)
        self.assertEqual(len(provider), 1)

    def test_mission_failed_parks_without_acking(self) -> None:
        runner = FakeRunner()
        task = object()
        runner.current_task = task
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([task])
        ex = _make(runner, provider, resolve_map={task: _cog_dest()})
        ex.pre_update((0.0, 0.0))
        ex.post_update(FakeDirective("DRIVING"), _SNAP, (0.0, 0.0))
        tick = ex.post_update(
            FakeDirective("FAILED", failure="stuck"), _SNAP, (0.0, 0.0)
        )
        self.assertTrue(tick.handled)
        self.assertFalse(ex.active)
        self.assertIn("stuck", ex.failure_reason)
        self.assertEqual(len(provider), 1)          # NOT acked -> re-START retries
        self.assertGreaterEqual(runner.park_calls, 1)

    def _reset_cycle(self, ex) -> None:
        """One RESET -> IDLE -> (pre_update applies the pending resume)."""
        ex.post_update(FakeDirective("RESET"), _SNAP, (0.0, 0.0))
        ex.post_update(FakeDirective("IDLE"), _SNAP, (0.0, 0.0))
        ex.pre_update((0.0, 0.0))

    def test_a_completed_reset_resumes_the_task_instead_of_failing(self) -> None:
        """The toon is standing in the playground -- a startable place.

        Abandoning the task there is needlessly final: an 8-cog hunt cannot
        survive a single stall if one reset ends the run.
        """
        runner = FakeRunner()
        task = object()
        runner.current_task = task
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([task])
        ex = _make(runner, provider, resolve_map={task: _cog_dest(count=8)})
        ex.pre_update((0.0, 0.0))
        ex.post_update(FakeDirective("DRIVING"), _SNAP, (0.0, 0.0))
        ex.defeats = 2
        self._reset_cycle(ex)
        self.assertTrue(ex.active, "gave up after a completed reset")
        self.assertIsNone(ex.failure_reason)
        self.assertEqual(ex.resets, 1)
        self.assertEqual(ex.defeats, 2, "lost the defeats already banked")
        self.assertEqual(len(ex._loaded), 2, "did not re-load a fresh mission")
        self.assertEqual(len(provider), 1, "acked a task that is not done")

    def test_repeated_resets_eventually_fail_the_task(self) -> None:
        runner = FakeRunner()
        task = object()
        runner.current_task = task
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([task])
        ex = _make(runner, provider, resolve_map={task: _cog_dest()})
        ex.max_resets = 2
        ex.pre_update((0.0, 0.0))
        ex.post_update(FakeDirective("DRIVING"), _SNAP, (0.0, 0.0))
        for _ in range(3):
            self._reset_cycle(ex)
        self.assertFalse(ex.active)
        self.assertIn("gave up", ex.failure_reason)
        self.assertEqual(len(provider), 1)

    def test_user_stop_aborts_quietly_and_keeps_task(self) -> None:
        runner = FakeRunner()
        task = object()
        runner.current_task = task
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([task])
        ex = _make(runner, provider, resolve_map={task: _cog_dest()})
        ex.pre_update((0.0, 0.0))
        ex.post_update(FakeDirective("DRIVING"), _SNAP, (0.0, 0.0))
        # User STOP -> IDLE directly (no RESET before): abort, no fail, no ack.
        tick = ex.post_update(FakeDirective("IDLE"), _SNAP, (0.0, 0.0))
        self.assertTrue(tick.handled)
        self.assertFalse(ex.active)
        self.assertIsNone(ex.failure_reason)
        self.assertEqual(len(provider), 1)


class OfferedPlanTests(unittest.TestCase):
    """START builds and loads the mission itself; the executor adopts it.

    Without the hand-off the executor re-resolved the same task on its next
    pre_update and loaded a second mission over the top -- and a resolver
    hiccup there would park a run the user had just started.
    """

    def _plan(self):
        import task_missions

        return task_missions.build_task_mission(_cog_dest(3), current_graph="ttc")

    def test_an_offered_plan_is_adopted_without_reloading(self) -> None:
        runner = FakeRunner()
        runner.state = "ACQUIRING"
        ex = _make(runner, StaticTaskProvider([]), resolve_map={})
        task = object()
        ex.offer_plan(task, self._plan())
        ex.pre_update((0.0, 0.0))
        self.assertTrue(ex.active)
        self.assertEqual(ex._loaded, [], "re-loaded a mission START already loaded")
        self.assertIs(ex.task, task)
        self.assertEqual(ex.plan.defeat_count, 3)

    def test_a_taskless_option_still_activates(self) -> None:
        """The Toon HQ pickup has no Task, and still needs the park-on-DONE."""
        runner = FakeRunner()
        runner.state = "ACQUIRING"
        ex = _make(runner, StaticTaskProvider([]), resolve_map={})
        ex.offer_plan(None, self._plan())
        ex.pre_update((0.0, 0.0))
        self.assertTrue(ex.active)

    def test_the_runners_area_decides_the_approach_legs(self) -> None:
        runner = FakeRunner()
        task = object()
        runner.current_task = task
        runner.state = "ACQUIRING"

        class Area:
            graph_key = "sillystreet"

        runner.current_area = Area()
        ex = _make(runner, StaticTaskProvider([task]),
                   resolve_map={task: _cog_dest()})
        ex.pre_update((0.0, 0.0))
        legs = ex._loaded[0].legs
        self.assertEqual(legs[0].graph_name, "sillystreet")   # walk out first
        self.assertEqual(legs[1].graph_name, "ttc")


class DefeatIdentityTests(unittest.TestCase):
    """FM-20: a won battle only counts if it was a cog the task wants.

    The tally used to increment on the BATTLE -> ACQUIRING edge alone, so a
    "defeat N level 3+ Cogs" hunt banked whatever wandered into the toon.  The
    BATTLE handler now publishes what its plates read and the executor asks
    ``battle_report.hunt_verdict``.  Leniently -- see the unread cases below.
    """

    def _hunt(self, *, count=3, min_level=None):
        runner = FakeRunner()
        cog = object()
        runner.current_task = cog
        runner.state = "ACQUIRING"
        ex = _make(
            runner, StaticTaskProvider([cog]),
            resolve_map={cog: _cog_dest(count=count, min_level=min_level)},
        )
        ex.pre_update((0.0, 0.0))
        return runner, ex

    @staticmethod
    def _report(levels=(), outcome="exited", ran_away=False):
        return BattleReport(
            outcome=outcome, ran_away=ran_away, cog_levels=tuple(levels)
        )

    def test_the_level_floor_reaches_the_gate(self) -> None:
        """The plan already carried the spec -- this is it being consulted."""
        _runner, ex = self._hunt(min_level=3)
        self.assertEqual(ex.plan.home_target.min_level, 3)

    def test_a_cog_below_the_level_floor_does_not_count(self) -> None:
        runner, ex = self._hunt(min_level=3)
        runner.arm_battle_report(self._report(levels=(2,)))
        tick = _win(ex)
        self.assertEqual(ex.defeats, 0)
        self.assertFalse(tick.handled)          # keep hunting, do not verify
        self.assertEqual(ex.phase, TaskExecutor.RUN)

    def test_a_cog_at_the_floor_counts(self) -> None:
        runner, ex = self._hunt(min_level=3)
        runner.arm_battle_report(self._report(levels=(3,)))
        _win(ex)
        self.assertEqual(ex.defeats, 1)

    def test_an_unread_level_still_counts(self) -> None:
        """A plate that failed to parse is not evidence of the wrong cog.

        Rejecting here would stall a hunt on an OCR hiccup, and VERIFY already
        catches a systematic overcount by trusting the book's N/M.
        """
        runner, ex = self._hunt(min_level=5)
        runner.arm_battle_report(self._report(levels=(None,)))
        _win(ex)
        self.assertEqual(ex.defeats, 1)

    def test_a_task_with_no_level_floor_counts_everything(self) -> None:
        runner, ex = self._hunt(min_level=None)
        runner.arm_battle_report(self._report(levels=(1,)))
        _win(ex)
        self.assertEqual(ex.defeats, 1)

    def test_no_battle_handler_keeps_the_old_behaviour(self) -> None:
        """--no-battle, a stub handler, or any fake: count every win."""
        _runner, ex = self._hunt(min_level=6)       # nothing armed
        _win(ex)
        self.assertEqual(ex.defeats, 1)

    def test_rejected_battles_never_reach_the_requirement(self) -> None:
        """The whole point: a hunt for 3 high cogs is not met by 3 low ones."""
        runner, ex = self._hunt(count=3, min_level=4)
        runner.arm_battle_report(self._report(levels=(2,)))
        for _ in range(3):
            ex.post_update(FakeDirective("DRIVING"), _SNAP, (0.0, 0.0))
            _win(ex)
        self.assertEqual(ex.defeats, 0)
        self.assertEqual(ex.phase, TaskExecutor.RUN)
        runner.arm_battle_report(self._report(levels=(4,)))
        for _ in range(3):
            ex.post_update(FakeDirective("DRIVING"), _SNAP, (0.0, 0.0))
            _win(ex)
        self.assertEqual(ex.defeats, 3)


if __name__ == "__main__":
    unittest.main()
