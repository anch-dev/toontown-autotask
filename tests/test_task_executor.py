"""End-to-end tests for the TaskExecutor over a fake runner + provider.

The executor is pure control flow, so these drive it tick-by-tick with fake
directives/snapshots -- no game, GPU or real MissionRunner needed.
"""

import unittest

from ttbot.combat.battle_report import BattleReport
from ttbot.mission.mission_contracts import HandlerResult
from ttbot.tasks.task_executor import ExecutorTick, ProgressReading, TaskExecutor
from ttbot.indoor import indoor_visit
from ttbot.indoor import npc_interaction
from ttbot.tasks.task_provider import StaticTaskProvider
from ttbot.tasks.task_resolver import COG, DOOR, CogSpec, ResolvedDestination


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
        self.adopted = []

    def adopt_area(self, graph_key, name, *, source="init"):
        self.adopted.append((graph_key, name, source))

    def park(self):
        self.state = "IDLE"
        self.park_calls += 1

    def arm_battle_report(self, report):
        """Stand in for BattleHandler publishing a report for the last fight."""
        self.handlers["BATTLE"] = type(
            "_FakeBattleHandler", (), {"last_battle_report": report}
        )()

    def arm_battle_handler(self, report=None):
        """A BATTLE handler that records flee requests, as the real one does."""
        handler = FakeBattleHandler(report)
        self.handlers["BATTLE"] = handler
        return handler


class ResettableRunner(FakeRunner):
    """A FakeRunner with the RESET chain wired, as the live runner has it.

    ``request_reset`` mirrors ``MissionRunner.request_reset``'s effect at this
    seam: the runner leaves its terminal state for RESET.  The test then plays
    the chain out by ticking RESET and IDLE directives at the executor.
    """

    def __init__(self):
        super().__init__()
        self.reset_requests = []

    def request_reset(self, reason="", snapshot=None):
        self.reset_requests.append(reason)
        self.state = "RESET"


class FakeBattleHandler:
    """Just enough BattleHandler for the executor's two duck-typed reaches."""

    def __init__(self, report=None):
        self.last_battle_report = report
        self.flee_requests = []

    def request_flee(self, reason=""):
        self.flee_requests.append(reason)


class FakeDirective:
    def __init__(self, state, failure=None):
        self.state = state
        self.failure = failure
        self.status = state


class FakeSnapshot:
    """The fields the INSIDE phase reads off a TickSnapshot.

    ``coordinates_ready``/``dead_reckoned`` matter only for a visit into a
    GRAPHED interior, where the NPC panel covering the coordinate readout is
    how the executor knows the conversation is over.  A readable panel is the
    resting state, so that is the default.
    """

    def __init__(self, now=0.0, black_screen=False, coordinates_ready=True,
                 dead_reckoned=False):
        self.now = now
        self.black_screen = black_screen
        self.coordinates_ready = coordinates_ready
        self.dead_reckoned = dead_reckoned


def _walk_out(ex, t0=0.0, state="DONE"):
    """The USER's half of a visit: time inside, then the walk back out.

    The entry blackout clears (the toon is in the building), the NPC
    conversation happens, and then the door blacks the screen out and back in
    one more time -- which is the signal the executor waits for.  The last tick
    is the camera restore: the bot switched to the indoor angle on the way in,
    so it owes the presses back before the visit is over.
    """
    ex.post_update(FakeDirective(state), FakeSnapshot(t0, False), None)
    ex.post_update(FakeDirective(state), FakeSnapshot(t0 + 5.0, False), None)
    ex.post_update(FakeDirective(state), FakeSnapshot(t0 + 20.0, True), None)
    ex.post_update(FakeDirective(state), FakeSnapshot(t0 + 21.0, False), None)
    ex.post_update(FakeDirective(state), FakeSnapshot(t0 + 23.0, False), None)
    return ex.post_update(
        FakeDirective(state), FakeSnapshot(t0 + 23.1, False), None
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


def _hq_dest():
    """Toon HQ: a playground door whose interior IS graphed (``toonhq``)."""
    return ResolvedDestination(
        resolvable=True, target_kind=DOOR, street="ttc",
        street_name="Toontown Central", door_node=11, building="Toon HQ",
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


class MidRunRestockTests(unittest.TestCase):
    """The mid-run gag-shop detour (2026-08-03).

    A hunt that spends its last attack gags detours to the shop MID-TASK: the
    loop holds the ACTIVE executor (which must go inert -- the mission being
    driven is the shop's, not the task's) and resumes it afterwards via
    resume_from_detour, same task, fresh plan, tally preserved.
    """

    def _hunting(self, count=3):
        runner = FakeRunner()
        cog = object()
        runner.current_task = cog
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([cog])
        ex = _make(runner, provider, resolve_map={cog: _cog_dest(count=count)})
        ex.pre_update((0.0, 0.0))
        self.assertTrue(ex.active)
        return runner, ex

    def test_hold_suspends_an_active_executor(self):
        runner, ex = self._hunting()
        _win(ex)                              # one defeat banked pre-detour
        self.assertEqual(ex.defeats, 1)
        ex.hold("gag-shop detour (mid-run)")
        # The shop trip's mission reaches DONE at the shop door: the executor
        # must NOT read that as the task arriving (a COG plan acks on DONE,
        # a VISIT would begin its INSIDE phase at the gag shop).
        tick = ex.post_update(FakeDirective("DONE"), _SNAP, (0.0, 0.0))
        self.assertFalse(tick.handled)
        self.assertTrue(ex.active)
        self.assertEqual(ex.defeats, 1)
        # A battle fought on the way to the shop is not the hunt's either.
        _win(ex)
        self.assertEqual(ex.defeats, 1)

    def test_resume_from_detour_replans_and_keeps_the_tally(self):
        runner, ex = self._hunting()
        _win(ex)
        self.assertEqual(ex.defeats, 1)
        loaded_before = len(ex._loaded)
        ex.hold("gag-shop detour (mid-run)")
        runner.state = "DONE"                 # the trip's exit mission ended
        self.assertTrue(ex.resume_from_detour((0.0, 0.0)))
        self.assertFalse(ex.held)
        self.assertTrue(ex.active)
        self.assertEqual(ex.defeats, 1)                       # tally kept
        self.assertEqual(len(ex._loaded), loaded_before + 1)  # fresh mission
        # on_load re-armed the runner BEFORE any post_update could read the
        # trip's stale terminal DONE as the task's own arrival.
        self.assertEqual(runner.state, "ACQUIRING")
        tick = ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        self.assertFalse(tick.handled)
        self.assertTrue(ex.active)

    def test_resume_without_an_active_task_is_a_noop(self):
        runner = FakeRunner()
        provider = StaticTaskProvider([])
        ex = _make(runner, provider, resolve_map={})
        ex.hold("gag-shop detour")
        self.assertFalse(ex.resume_from_detour((0.0, 0.0)))
        self.assertFalse(ex.held)
        self.assertFalse(ex.active)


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


class IndoorVisitTests(unittest.TestCase):
    """The bot drives the indoor half: camera, walk in, wait, walk out.

    The mission itself ends on the doormat, so everything here is the executor
    driving ``indoor_visit`` and turning its actions into key taps and loaded
    missions.  Toon HQ is used because its door NAMES its interior, so the
    identification step has exactly one candidate and cannot wobble.
    """

    def _visit(self, dest=None, runner=None, **kwargs):
        runner = runner or FakeRunner()
        # Carries a kind, because the executor derives the screen it expects
        # the NPC to open from it (`npc_interaction.expectation_for`).
        visit = type("_VisitTask", (), {"kind": "VISIT"})()
        runner.current_task = visit
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([visit])
        ex = _make(runner, provider,
                   resolve_map={visit: dest or _hq_dest()}, **kwargs)
        ex.pre_update((0.0, 0.0))
        return runner, provider, ex, visit

    # -- tick helpers, mirroring what the live loop feeds ------------------

    def _tick(self, ex, now, *, state="DONE", ready=True, black=False,
              position=(0.0, 0.0), failure=None):
        return ex.post_update(
            FakeDirective(state, failure),
            FakeSnapshot(now, black, coordinates_ready=ready),
            position,
        )

    def _enter(self, ex, t0=0.0):
        """Through the door: DONE lands on the entry blackout's first frame."""
        self._tick(ex, t0, ready=False, black=True)
        self._tick(ex, t0 + 1.0, ready=False)
        return self._tick(ex, t0 + 2.5, ready=False)      # -> camera tap

    def _locate(self, ex, position=(-4.5, -16.7), t0=3.0):
        self._tick(ex, t0)
        return self._tick(ex, t0 + 0.5, position=position)

    def _arrive(self, ex, t0=9.0):
        """The approach mission reaches the NPC."""
        return self._tick(ex, t0, state="DONE")

    def _talk(self, ex, t0=12.0):
        for offset in (0.0, 1.0, 2.0):
            self._tick(ex, t0 + offset, ready=False)
        self._tick(ex, t0 + 3.0)
        return self._tick(ex, t0 + 5.0)                   # -> LEAVE

    def _walk_out(self, ex, t0=25.0):
        self._tick(ex, t0, ready=False, black=True)
        self._tick(ex, t0 + 1.0, ready=False)
        self._tick(ex, t0 + 2.5)                          # -> camera restore
        return self._tick(ex, t0 + 2.6)                   # -> ack

    # -- the mission stops at the door ------------------------------------

    def test_the_mission_ends_on_the_doormat(self):
        _, _, ex, _ = self._visit()
        self.assertEqual(
            [leg.graph_name for leg in ex.plan.mission.legs], ["ttc"]
        )
        self.assertEqual(set(ex.plan.interiors), {"toonhq"})

    # -- camera ------------------------------------------------------------

    def test_the_camera_is_tapped_once_the_loading_screen_clears(self):
        _, provider, ex, _ = self._visit()
        # Still black: no keys, they would be swallowed by the load screen.
        tick = self._tick(ex, 0.0, ready=False, black=True)
        self.assertTrue(tick.handled)
        self.assertIsNone(tick.tap)
        tick = self._enter(ex)
        self.assertEqual(tick.tap, (indoor_visit.CAMERA_KEY, 5))
        # Parked with the controls OFF while it happens.
        self.assertTrue(tick.handled)
        self.assertFalse(tick.controls_enabled)
        self.assertEqual(len(provider), 1)          # nothing acked yet

    def test_the_camera_is_tapped_exactly_once(self):
        _, _, ex, _ = self._visit()
        self._enter(ex)
        for now in (4.0, 5.0, 6.0):
            self.assertIsNone(self._tick(ex, now).tap)

    def test_the_camera_is_restored_on_the_way_out(self):
        _, _, ex, _ = self._visit()
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        self._talk(ex)
        self._tick(ex, 25.0, ready=False, black=True)
        self._tick(ex, 26.0, ready=False)
        tick = self._tick(ex, 27.5)
        self.assertEqual(tick.tap, (indoor_visit.CAMERA_KEY, 3))

    def test_the_camera_is_restored_even_when_nothing_could_be_driven(self):
        """The bot pressed Tab, so it owes the presses back."""
        _, _, ex, _ = self._visit()
        ex.plan.interiors = {}                  # nothing graphed for this door
        self.assertEqual(self._enter(ex).tap, (indoor_visit.CAMERA_KEY, 5))
        self._locate(ex)
        self._tick(ex, 25.0, ready=False, black=True)
        self._tick(ex, 26.0, ready=False)
        self.assertEqual(self._tick(ex, 27.5).tap, (indoor_visit.CAMERA_KEY, 3))

    # -- identifying the interior + walking in ------------------------------

    def test_the_spawn_loads_the_walk_to_the_npc(self):
        _, provider, ex, _ = self._visit()
        self._enter(ex)
        tick = self._locate(ex)
        self.assertEqual(ex._loaded[-1].name, "interior-npc-toonhq")
        # The tick that LOADS it is still the doormat's DONE, and an unclaimed
        # DONE ends the run -- so this one is claimed and the loop starts
        # driving on the next tick, when the directive describes the new
        # mission. Handing it back reported "Mission complete." on the very
        # tick the bot decided to walk to the NPC.
        self.assertTrue(tick.handled)
        self.assertFalse(tick.controls_enabled)
        self.assertEqual(len(provider), 1)

    def test_the_walk_in_moves_the_area_into_the_interior(self):
        """The door leg was the mission's LAST leg, so no transition moved
        CurrentArea inside; the runner would park in IDLE on a mission whose
        only leg runs on a graph it does not believe the toon is standing on."""
        runner, _, ex, _ = self._visit()
        self._enter(ex)
        self._locate(ex)
        self.assertEqual(runner.adopted, [("toonhq", None, "transition")])

    def test_driving_in_hands_the_tick_to_the_loop(self):
        _, _, ex, _ = self._visit()
        self._enter(ex)
        self._locate(ex)
        for now in (6.0, 7.0, 8.0):
            self.assertFalse(self._tick(ex, now, state="DRIVING").handled)

    def test_arriving_at_the_npc_parks_with_the_controls_off(self):
        _, provider, ex, _ = self._visit()
        self._enter(ex)
        self._locate(ex)
        tick = self._arrive(ex)
        # The approach mission's DONE must be CLAIMED or the loop ends the run.
        self.assertTrue(tick.handled)
        self.assertFalse(tick.controls_enabled)
        self.assertEqual(len(provider), 1)          # arriving is not finishing

    def test_it_waits_indefinitely_for_the_conversation(self):
        _, provider, ex, _ = self._visit()
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        for now in (12.0, 60.0, 300.0, 900.0):
            tick = self._tick(ex, now)
            self.assertTrue(tick.handled)
            self.assertFalse(tick.controls_enabled)
        self.assertEqual(len(provider), 1)

    def test_an_unidentifiable_interior_parks_for_the_user(self):
        """Nothing drives, but the visit still finishes when the user walks."""
        _, provider, ex, _ = self._visit()
        self._enter(ex)
        # The pose has to stay unidentifiable on EVERY tick. `_tick`'s default
        # (0, 0) is 17 units from Toon HQ's doormat -- a perfectly good read --
        # so feeding it here let the visit identify a moment later and the test
        # passed for the wrong reason (found 2026-08-05, tightening FM-67).
        far = (400.0, 400.0)
        self._locate(ex, position=far)
        loaded = len(ex._loaded)
        for now in (10.0, 20.0, 30.0):
            tick = self._tick(ex, now, position=far)
            self.assertTrue(tick.handled)
            self.assertFalse(tick.controls_enabled)
        self.assertEqual(len(ex._loaded), loaded)   # never tried to drive
        self._walk_out(ex, t0=40.0)
        self.assertEqual(len(provider), 0)          # ...and still acked

    # -- walking back out ---------------------------------------------------

    def test_the_panel_closing_loads_the_exit_mission(self):
        _, provider, ex, _ = self._visit()
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        tick = self._talk(ex)
        self.assertEqual(ex._loaded[-1].name, "interior-exit-toonhq")
        # Claimed for the same reason the walk-in's load tick is: this
        # directive is the APPROACH mission's DONE (parked at the NPC), and an
        # unclaimed DONE ends the run.
        self.assertTrue(tick.handled)
        self.assertFalse(tick.controls_enabled)
        self.assertEqual(len(provider), 1)

    def test_neither_indoor_load_hands_back_a_terminal_tick(self):
        """The whole indoor half must never leak a DONE to the loop.

        Every tick from the doormat to the street is either claimed or handed
        back while a mission is genuinely being driven; a DONE that reaches the
        loop unclaimed prints "Mission complete." and exits the process.
        """
        _, _, ex, _ = self._visit()
        ticks = []
        ticks.append(self._tick(ex, 0.0, ready=False, black=True))
        ticks.append(self._tick(ex, 1.0, ready=False))
        ticks.append(self._tick(ex, 2.5, ready=False))       # camera in
        ticks.append(self._tick(ex, 3.0))
        ticks.append(self._tick(ex, 3.5, position=(-4.5, -16.7)))   # APPROACH
        ticks.append(self._arrive(ex))                       # at the NPC
        for offset in (0.0, 1.0, 2.0):
            ticks.append(self._tick(ex, 12.0 + offset, ready=False))
        ticks.append(self._tick(ex, 15.0))
        ticks.append(self._tick(ex, 17.0))                   # LEAVE
        ticks.append(self._tick(ex, 25.0, ready=False, black=True))
        ticks.append(self._tick(ex, 26.0, ready=False))
        ticks.append(self._tick(ex, 27.5))                   # camera out
        ticks.append(self._tick(ex, 27.6))                   # ack
        # Every one of these was fed state="DONE" or a blackout on a DONE.
        self.assertTrue(all(tick.handled for tick in ticks))          # still not acked

    def test_the_exit_missions_DONE_does_not_end_the_run(self):
        """DONE is the exit blackout's FIRST frame -- a second early to ack."""
        _, provider, ex, _ = self._visit()
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        self._talk(ex)
        tick = self._tick(ex, 25.0, ready=False, black=True)
        self.assertTrue(tick.handled)
        self.assertEqual(len(provider), 1)

    def test_the_confirmed_exit_acks_the_task(self):
        _, provider, ex, visit = self._visit()
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        self._talk(ex)
        self._walk_out(ex)
        self.assertEqual(len(provider), 0)
        self.assertIs(ex._done_with, visit)

    def test_the_confirmed_exit_hands_the_area_back(self):
        """Walking in moved CurrentArea into the interior; walking out must
        move it back, or the next mission plans in the wrong frame."""
        runner, _, ex, _ = self._visit()
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        self._talk(ex)
        self._walk_out(ex)
        self.assertEqual(
            runner.adopted,
            [("toonhq", None, "transition"), ("ttc", None, "transition")],
        )

    def test_the_user_walking_out_instead_still_finishes_it(self):
        _, provider, ex, _ = self._visit()
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        self._walk_out(ex, t0=40.0)             # no panel ever opened
        self.assertEqual(len(provider), 0)

    # -- nothing indoors may fail the task ---------------------------------

    def test_a_failed_walk_in_does_not_fail_the_task(self):
        _, provider, ex, _ = self._visit()
        self._enter(ex)
        self._locate(ex)
        tick = self._tick(ex, 8.0, state="FAILED", failure="off graph")
        self.assertTrue(tick.handled)
        self.assertFalse(tick.controls_enabled)
        self.assertTrue(ex.active)                  # NOT parked as a failure
        self.assertIsNone(ex.failure_reason)
        self._walk_out(ex, t0=40.0)
        self.assertEqual(len(provider), 0)          # the user finished it

    def test_a_failed_walk_out_does_not_fail_the_task(self):
        _, provider, ex, _ = self._visit()
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        self._talk(ex)
        tick = self._tick(ex, 20.0, state="FAILED", failure="off graph")
        self.assertTrue(tick.handled)
        self.assertTrue(ex.active)
        self.assertIsNone(ex.failure_reason)
        self._walk_out(ex, t0=40.0)
        self.assertEqual(len(provider), 0)

    def test_a_mission_that_will_not_load_does_not_fail_the_task(self):
        _, provider, ex, _ = self._visit()
        self._enter(ex)

        def boom(mission):
            raise ValueError("cannot route")

        ex.on_load = boom
        tick = self._locate(ex)
        self.assertTrue(tick.handled)
        self.assertFalse(tick.controls_enabled)
        self.assertTrue(ex.active)
        self._walk_out(ex, t0=40.0)
        self.assertEqual(len(provider), 0)

    def test_a_stop_at_the_npc_does_not_ack(self):
        _, provider, ex, _ = self._visit()
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        self._tick(ex, 20.0, state="IDLE")
        self.assertFalse(ex.active)
        self.assertIsNone(ex._indoor)
        self.assertEqual(len(provider), 1)          # kept for a re-START

    # -- the coordinate panel is the ONLY conversation signal ---------------

    def test_a_dead_reckoned_pose_is_not_a_readable_panel(self):
        """The bridge reports a pose exactly while the panel is unreadable.

        Believing it would read the shop UI's whole lifetime as "panel fine"
        and the visit would never end on its own.
        """
        _, _, ex, _ = self._visit()
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        for now in (12.0, 13.0, 14.0):
            ex.post_update(
                FakeDirective("DONE"),
                FakeSnapshot(now, coordinates_ready=True, dead_reckoned=True),
                (0.0, 0.0),
            )
        self.assertTrue(ex._indoor.npc.talking)

    def test_a_runner_without_adopt_area_still_works(self):
        """Duck-typed: a stub runner must not break the visit."""
        runner, provider, ex, _ = self._visit()
        runner.adopt_area = None
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        self._talk(ex)
        self._walk_out(ex)
        self.assertEqual(len(provider), 0)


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

    def test_a_battle_mid_check_asks_to_flee_not_to_fight(self) -> None:
        """The tally already says done -- winning buys a defeat nobody needs.

        Clicking RUN drops the toon in the playground, which is a better place
        to re-open the book than the spot the cog picked.
        """
        verifier = FakeVerifier([ProgressReading(progress=(1, 1))], delay=5)
        runner, provider, ex = _hunt(1, verifier)
        handler = runner.arm_battle_handler()
        _win(ex)
        ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))   # start
        ex.post_update(FakeDirective("BATTLE"), _SNAP, (0.0, 0.0))
        self.assertEqual(len(handler.flee_requests), 1)

    def test_a_flee_reset_comes_back_to_the_check_not_the_hunt(self) -> None:
        verifier = FakeVerifier([
            ProgressReading(progress=(1, 1)),   # abandoned by the battle
            ProgressReading(progress=(1, 1)),   # read again in the playground
        ], delay=5)
        runner, provider, ex = _hunt(1, verifier)
        runner.arm_battle_handler()
        _win(ex)
        ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))   # start
        ex.post_update(FakeDirective("BATTLE"), _SNAP, (0.0, 0.0))      # bumped
        ex.post_update(FakeDirective("RESET"), _SNAP, (0.0, 0.0))       # ran
        ex.post_update(FakeDirective("IDLE"), _SNAP, (0.0, 0.0))        # parked
        ex.pre_update((0.0, 0.0))               # the reset's re-plan lands
        self.assertEqual(ex.phase, ex.VERIFY)   # not RUN: check, don't re-hunt
        self.assertEqual(ex.defeats, 1)         # the defeat survived the reset
        self.assertEqual(len(provider), 1)      # nothing acked yet
        # ...and the playground read finishes the job.
        verifier.delay = 0
        for _ in range(2):
            ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        self.assertEqual(verifier.starts, 2)
        self.assertEqual(len(provider), 0)
        self.assertEqual(ex.verify_rounds, 0)   # a deferral is not a disagreement

    def test_a_fight_won_in_place_does_not_leave_the_flee_flag_armed(self) -> None:
        """The RUN roll can fail and the toon wins where it stands.

        No reset follows, so a LATER unrelated reset must not inherit the
        pending "verify from the playground".
        """
        verifier = FakeVerifier([
            ProgressReading(progress=(0, 2)),   # abandoned by the battle
            ProgressReading(progress=(0, 2)),   # the book still disagrees
        ], delay=5)
        runner, provider, ex = _hunt(2, verifier)
        runner.arm_battle_handler()
        _win(ex)
        _win(ex)
        ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))   # start
        ex.post_update(FakeDirective("BATTLE"), _SNAP, (0.0, 0.0))      # bumped
        ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))   # won it
        self.assertFalse(ex._verify_after_reset)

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

    def test_acking_an_unread_card_says_so_out_loud(self) -> None:
        """An injected task is a task nothing read (user, 2026-08-04).

        `task_on_page` answers False for "no matching card, other cards
        present" -- the real completion signal, and also exactly what an
        --inject-task task looks like on its FIRST verify.  So an injected
        countless hunt acks having achieved nothing and reports the loop
        closing.  The ack is left alone (injection is a deliberate testing
        path) but it must not be quiet about it.
        """
        verifier = FakeVerifier([ProgressReading(pending=False, error="no bar")])
        runner, provider, ex = _hunt(1, verifier)
        said = []
        ex.log = lambda msg, *a, **k: said.append(str(msg))
        _win(ex)
        for _ in range(2):
            ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        self.assertEqual(len(provider), 0)                  # still acked
        self.assertTrue(any("never listed" in m for m in said), said)

    def test_a_card_that_was_really_read_acks_without_the_warning(self) -> None:
        """The discriminator is `raw_lines`, not the verdict."""
        class _ReadTask:
            raw_lines = ["WANTED", "4 Pencil Pushers", "Anywhere"]

        runner = FakeRunner()
        cog = _ReadTask()
        runner.current_task = cog
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([cog])
        verifier = FakeVerifier([ProgressReading(pending=False, error="no bar")])
        ex = _make(runner, provider, resolve_map={cog: _cog_dest(count=1)},
                   verifier=verifier)
        ex.pre_update((0.0, 0.0))
        said = []
        ex.log = lambda msg, *a, **k: said.append(str(msg))
        _win(ex)
        for _ in range(2):
            ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        self.assertEqual(len(provider), 0)
        self.assertFalse(any("never listed" in m for m in said), said)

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


class _FakeLeg:
    def __init__(self, teleport_to=None):
        self.teleport_to = teleport_to


class ReturnLegFleeTests(unittest.TestCase):
    """A cog that interrupts the trip back to the playground is fled, not fought.

    The active leg is finished by the book's Back to Playground, so the toon
    wants nothing on this street -- and RUN drops it in the very playground the
    leg is headed for. An ordinary street leg keeps the old behaviour: the
    fight is fought where it stands.
    """

    def _started(self, leg):
        runner = FakeRunner()
        task = object()
        runner.current_task = task
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([task])
        ex = _make(runner, provider, resolve_map={task: _visit_dest()})
        ex.pre_update((0.0, 0.0))
        if leg is not None:
            runner.leg = leg
        handler = runner.arm_battle_handler()
        return runner, ex, handler

    def test_a_battle_on_a_return_leg_asks_to_flee(self) -> None:
        runner, ex, handler = self._started(_FakeLeg(teleport_to="ttc"))
        ex.post_update(FakeDirective("DRIVING"), _SNAP, (0.0, 0.0))
        ex.post_update(FakeDirective("BATTLE"), _SNAP, (0.0, 0.0))
        self.assertEqual(len(handler.flee_requests), 1)

    def test_the_flee_is_asked_once_per_fight_not_per_tick(self) -> None:
        runner, ex, handler = self._started(_FakeLeg(teleport_to="ttc"))
        ex.post_update(FakeDirective("BATTLE"), _SNAP, (0.0, 0.0))
        ex.post_update(FakeDirective("BATTLE"), _SNAP, (0.0, 0.0))
        ex.post_update(FakeDirective("BATTLE"), _SNAP, (0.0, 0.0))
        self.assertEqual(len(handler.flee_requests), 1)

    def test_a_second_fight_on_the_leg_asks_again(self) -> None:
        # request_flee belongs to ONE fight (BattleHandler.enter clears it),
        # so a new battle on the same return leg needs a new request.
        runner, ex, handler = self._started(_FakeLeg(teleport_to="ttc"))
        ex.post_update(FakeDirective("BATTLE"), _SNAP, (0.0, 0.0))
        ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        ex.post_update(FakeDirective("BATTLE"), _SNAP, (0.0, 0.0))
        self.assertEqual(len(handler.flee_requests), 2)

    def test_an_ordinary_leg_battle_still_fights(self) -> None:
        runner, ex, handler = self._started(_FakeLeg(teleport_to=None))
        ex.post_update(FakeDirective("DRIVING"), _SNAP, (0.0, 0.0))
        ex.post_update(FakeDirective("BATTLE"), _SNAP, (0.0, 0.0))
        self.assertEqual(handler.flee_requests, [])

    def test_a_runner_without_a_leg_is_fine(self) -> None:
        # FakeRunner has no ``leg`` at all (and the real one raises through the
        # property when no mission is loaded): both read as "no return leg".
        runner, ex, handler = self._started(None)
        ex.post_update(FakeDirective("BATTLE"), _SNAP, (0.0, 0.0))
        self.assertEqual(handler.flee_requests, [])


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


class BankedProgressTests(unittest.TestCase):
    """The tally starts at the card's own N, not at zero.

    A task is rarely picked up at zero.  Starting every plan at 0 made the
    dashboard read "0 / 6" for a card the book showed as 4 of 6, and sent the
    toon after six MORE cogs -- VERIFY never looks at the card's N until the
    tally is already full.
    """

    class Card:
        """Just enough of a ``task_reader.Task``: a card with a progress bar."""

        def __init__(self, progress):
            self.progress = progress

    def _hunt(self, progress, count=6, verifier=None):
        runner = FakeRunner()
        task = self.Card(progress)
        runner.current_task = task
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([task])
        ex = _make(
            runner, provider, resolve_map={task: _cog_dest(count=count)},
            verifier=verifier,
        )
        ex.pre_update((0.0, 0.0))
        return runner, provider, ex

    def test_the_tally_starts_where_the_card_says(self) -> None:
        _runner, _provider, ex = self._hunt((4, 6))
        self.assertEqual(ex.defeats, 4)
        self.assertEqual(ex.required, 6)
        self.assertIn("4/6", ex.phase_text)

    def test_two_more_wins_finish_a_four_of_six(self) -> None:
        verifier = FakeVerifier([ProgressReading(progress=(6, 6))])
        _runner, provider, ex = self._hunt((4, 6), verifier=verifier)
        _win(ex)
        self.assertEqual(ex.phase, ex.RUN)       # 5/6 -- not believed done yet
        _win(ex)
        self.assertEqual(ex.phase, ex.VERIFY)
        for _ in range(2):
            ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        self.assertEqual(len(provider), 0)       # acked after TWO fights, not six

    def test_no_progress_bar_starts_at_zero(self) -> None:
        _runner, _provider, ex = self._hunt(None)
        self.assertEqual(ex.defeats, 0)

    def test_a_bar_claiming_more_than_the_plan_wants_is_a_misread(self) -> None:
        _runner, _provider, ex = self._hunt((9, 6))
        self.assertEqual(ex.defeats, 0)

    def test_a_countless_hunt_ignores_its_bar(self) -> None:
        """A RECOVER's ``defeat_count`` is 1 whatever its bar reads.

        The item drops at random, so seeding that tally from the card would
        ack the task before the first fight.
        """
        _runner, _provider, ex = self._hunt((3, 5), count=None)
        self.assertFalse(ex.plan.count_known)
        self.assertEqual(ex.defeats, 0)

    def test_the_book_still_overrides_the_seed(self) -> None:
        """The seed is a seed: a card read too high just verifies early."""
        verifier = FakeVerifier([ProgressReading(progress=(1, 6))])
        _runner, provider, ex = self._hunt((5, 6), verifier=verifier)
        _win(ex)
        self.assertEqual(ex.phase, ex.VERIFY)
        for _ in range(2):
            ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))
        self.assertEqual(ex.defeats, 1)          # the book wins
        self.assertEqual(ex.phase, ex.RUN)
        self.assertEqual(len(provider), 1)       # back to hunting, not acked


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
            resolvable=True, target_kind=COG, street="nowherestreet",
            street_name="Nowhere Street", cog_spec=CogSpec(name="Cog"),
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

    def _area(self, graph, name):
        return type("_Area", (), {"graph_key": graph, "name": name})()

    def _reset_into(self, area):
        runner = FakeRunner()
        task = object()
        runner.current_task = task
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([task])
        ex = _make(runner, provider, resolve_map={task: _cog_dest(count=8)})
        ex.pre_update((0.0, 0.0))
        ex.post_update(FakeDirective("DRIVING"), _SNAP, (0.0, 0.0))
        runner.current_area = area
        self._reset_cycle(ex)
        return ex

    def test_a_reset_that_landed_in_another_hood_stands_the_task_down(self) -> None:
        # THE BOOK CANNOT LEAVE A NEIGHBOURHOOD: Back to Playground goes to the
        # playground of the hood the toon is IN. Live 2026-08-08
        # (recordings/20260808-154249-flight) a Punchline Place cog hunt took
        # the Donald's Dock tunnel; the escape teleported Barnacle Boulevard ->
        # Donald's Dock Playground, and the resume then drove the Punchline
        # Place hunt there -- its load_mission cancelling the second escape the
        # loop had asked for on the same tick.
        ex = self._reset_into(self._area(None, "Donald's Dock / Playground"))
        self.assertFalse(ex.active)
        self.assertIn("Donald's Dock", ex.failure_reason)
        self.assertIn("cannot route", ex.failure_reason)
        self.assertEqual(ex.resets, 0, "spent a reset on a place it refused")

    def test_a_reset_into_a_graphed_area_resumes_as_before(self) -> None:
        ex = self._reset_into(self._area("ttc", "Toontown Central"))
        self.assertTrue(ex.active)
        self.assertIsNone(ex.failure_reason)
        self.assertEqual(ex.resets, 1)

    def test_a_reset_into_an_UNGRAPHED_playground_resumes_too(self) -> None:
        """Donald's Dock has a region, a name, and no graphs.json entry.

        Live 2026-08-09 (``recordings/20260809-114724-flight``) the reset
        landed there at +397.4 s and this method parked the run -- after 350 s
        of driving that exact playground successfully, with the map column
        drawing its region under the toon.  A zone with a region and no hand
        graph is drivable (docs/CROSS_TOONTOWN.md §4) and the one place that
        answer lives is ``task_missions.area_is_workable``.
        """
        from ttbot.mission.task_missions import area_is_workable
        self.assertTrue(area_is_workable("donaldsdock"))
        ex = self._reset_into(
            self._area("donaldsdock", "Donald's Dock / Playground")
        )
        self.assertTrue(ex.active, ex.failure_reason)
        self.assertIsNone(ex.failure_reason)
        self.assertEqual(ex.resets, 1)

    def test_a_key_is_no_longer_taken_as_proof(self) -> None:
        """A Cog HQ courtyard has a key, a region and no way out.

        The game ships no outbound ``linktunnel`` from any of the four, so
        ``area_is_workable`` is False there -- and the old "a key we have is
        workable by construction" resumed the task in one.
        """
        from ttbot.mission.task_missions import area_is_workable
        self.assertFalse(area_is_workable("sellbothq"))
        ex = self._reset_into(self._area("sellbothq", "Sellbot HQ"))
        self.assertFalse(ex.active)
        self.assertIn("cannot route", ex.failure_reason)
        self.assertEqual(ex.resets, 0)

    def test_an_area_it_cannot_name_is_not_evidence_of_anything(self) -> None:
        # No name and no key is "I do not know", which is the state a resume is
        # FOR -- a reset that could not read its landing must keep retrying
        # exactly as it did before this gate existed.
        ex = self._reset_into(self._area(None, None))
        self.assertTrue(ex.active)
        self.assertIsNone(ex.failure_reason)
        self.assertEqual(ex.resets, 1)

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

    def test_a_reset_survives_a_plan_with_no_task_behind_it(self) -> None:
        """FM-65: "Pick up a task from Toon HQ" carries `task=None`.

        There is no card for "go and get a card", so the option is synthetic
        and `self.task` is legitimately None while the plan is real. A reset
        mid-visit re-planned by re-resolving the task -- i.e. resolving None --
        and a live run died on ``'NoneType' object has no attribute 'kind'``,
        failing the task with a Python message and burning an auto lap.
        """
        import ttbot.mission.task_missions as tm

        runner = FakeRunner()
        runner.state = "ACQUIRING"
        dest = _hq_dest()
        plan = tm.build_task_mission(dest, current_graph="ttc")
        ex = _make(runner, StaticTaskProvider([]), resolve_map={})
        ex.offer_plan(None, plan, dest)
        ex.pre_update((0.0, 0.0))
        self.assertTrue(ex.active)
        ex.post_update(FakeDirective("DRIVING"), _SNAP, (0.0, 0.0))
        ex.post_update(FakeDirective("RESET"), _SNAP, (0.0, 0.0))
        ex.post_update(FakeDirective("IDLE"), _SNAP, (0.0, 0.0))
        ex.pre_update((0.0, 0.0))
        self.assertIsNone(ex.failure_reason, "the re-plan raised")
        self.assertTrue(ex.active, "gave up on a re-plannable visit")
        self.assertEqual(ex.resets, 1)

    def test_no_task_and_no_destination_refuses_cleanly(self) -> None:
        """...and with nothing to re-plan from, it must PARK, not raise."""
        import ttbot.mission.task_missions as tm

        runner = FakeRunner()
        runner.state = "ACQUIRING"
        plan = tm.build_task_mission(_hq_dest(), current_graph="ttc")
        ex = _make(runner, StaticTaskProvider([]), resolve_map={})
        ex.offer_plan(None, plan)              # no destination handed over
        ex.pre_update((0.0, 0.0))
        ex.post_update(FakeDirective("DRIVING"), _SNAP, (0.0, 0.0))
        ex.post_update(FakeDirective("RESET"), _SNAP, (0.0, 0.0))
        ex.post_update(FakeDirective("IDLE"), _SNAP, (0.0, 0.0))
        ex.pre_update((0.0, 0.0))
        self.assertFalse(ex.active)
        self.assertIsNotNone(ex.failure_reason)
        self.assertNotIn("NoneType", ex.failure_reason)

    def test_a_book_that_goes_up_refills_the_verify_budget(self) -> None:
        """A hunt that is slowly working must not park on the sixth wrong cog.

        Live 2026-08-05: a "4x Pencil Pusher" hunt fights whatever bumps into
        the toon, so most wins are the wrong suit and the book advances every
        few fights. ``max_verify_rounds`` is for a tally counting the WRONG
        THING systematically -- a book standing still -- not for a hunt making
        slow progress.
        """
        verifier = FakeVerifier([
            ProgressReading(progress=(2, 6)),   # standstill: costs a round
            ProgressReading(progress=(2, 6)),   # standstill: costs a round
            ProgressReading(progress=(3, 6)),   # the book MOVED
        ])
        runner, provider, ex = _hunt(6, verifier)
        ex.max_verify_rounds = 3

        def believe_done():
            ex.defeats = ex.required or 6
            _win(ex)                             # one more win -> VERIFY
            for _ in range(2):
                ex.post_update(FakeDirective("ACQUIRING"), _SNAP, (0.0, 0.0))

        believe_done()
        believe_done()
        self.assertEqual(ex.verify_rounds, 2, "a standstill must cost rounds")
        # One away from parking. The book then moves, which forgives the two
        # standstills; this check still costs its own round, but the hunt
        # survives -- and the run before this fix did not.
        believe_done()
        self.assertEqual(ex.verify_rounds, 1, "the budget did not refill")
        self.assertTrue(ex.active)
        self.assertIsNone(ex.failure_reason)

    def test_the_reset_budget_refills_after_clean_running(self) -> None:
        """Three resets in a row is a doomed task; three in a night is not.

        A long unattended hunt stumbles occasionally -- a wedge here, a
        coordinate loss there, minutes apart, with productive hunting in
        between. Counting those against the same three-strike budget failed
        the task on the third unrelated stumble of the night.
        """
        class Snap:
            def __init__(self, now):
                self.now = now

        runner = FakeRunner()
        task = object()
        runner.current_task = task
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([task])
        ex = _make(runner, provider, resolve_map={task: _cog_dest(count=8)})
        ex.max_resets = 2
        ex.pre_update((0.0, 0.0))
        ex.post_update(FakeDirective("DRIVING"), Snap(0.0), (0.0, 0.0))

        def cycle(now):
            ex.post_update(FakeDirective("RESET"), Snap(now), (0.0, 0.0))
            ex.post_update(FakeDirective("IDLE"), Snap(now), (0.0, 0.0))
            ex.pre_update((0.0, 0.0))

        cycle(10.0)
        cycle(20.0)                      # back to back: the budget really is 2
        self.assertEqual(ex.resets, 2)
        # ...then a long, clean stretch, and a stumble that has nothing to do
        # with the first two.
        cycle(20.0 + ex.reset_budget_refills_after + 1.0)
        self.assertTrue(ex.active, "failed the task on an unrelated stumble")
        self.assertIsNone(ex.failure_reason)
        self.assertEqual(ex.resets, 1, "the budget did not refill")

    def test_back_to_back_resets_still_fail_the_task(self) -> None:
        """The refill must not turn the bound into no bound at all."""
        class Snap:
            def __init__(self, now):
                self.now = now

        runner = FakeRunner()
        task = object()
        runner.current_task = task
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([task])
        ex = _make(runner, provider, resolve_map={task: _cog_dest()})
        ex.max_resets = 2
        ex.pre_update((0.0, 0.0))
        ex.post_update(FakeDirective("DRIVING"), Snap(0.0), (0.0, 0.0))
        for i in range(3):
            now = 10.0 * (i + 1)
            ex.post_update(FakeDirective("RESET"), Snap(now), (0.0, 0.0))
            ex.post_update(FakeDirective("IDLE"), Snap(now), (0.0, 0.0))
            ex.pre_update((0.0, 0.0))
        self.assertFalse(ex.active)
        self.assertIn("gave up", ex.failure_reason)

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
        from ttbot.mission import task_missions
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


class _Reading:
    """The duck-typed shape of an `indoor_ui.UiReading`."""

    def __init__(self, kind, point=(600, 150)):
        self.kind = kind
        self.dialogue = (
            type("D", (), {"click_point": point})()
            if kind == npc_interaction.UI_DIALOGUE else None
        )


class NpcScreenRelayTests(IndoorVisitTests):
    """The executor reads the NPC screen and relays what to click.

    It relays rather than clicks for the same reason it relays the camera taps
    and the indoor missions: this class owns no mouse, and keeping it that way
    is what lets the whole thing be tested with no cv2 and no game.
    """

    def _visit_with_screen(self, script, dest=None):
        """``script`` is a list of readings, handed out one per look."""
        seen = []

        def read_ui(expect):
            seen.append(expect)
            return script.pop(0) if script else _Reading(
                npc_interaction.UI_NONE)

        runner, provider, ex, visit = self._visit(dest=dest, read_ui=read_ui)
        return runner, provider, ex, visit, seen

    def test_a_dialogue_balloon_is_relayed_as_a_click(self):
        script = [_Reading(npc_interaction.UI_DIALOGUE)]
        _, _, ex, _, _ = self._visit_with_screen(script)
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        tick = self._tick(ex, 12.0)
        self.assertEqual(tick.ui_action, npc_interaction.ADVANCE_DIALOGUE)
        self.assertEqual(tick.ui_point, (600, 150))
        # Parked while it happens: the toon must not wander mid-conversation.
        self.assertTrue(tick.handled)
        self.assertFalse(tick.controls_enabled)

    def test_the_conversation_ending_walks_the_toon_out(self):
        """The whole point: a talking NPC now finishes its own visit."""
        script = [_Reading(npc_interaction.UI_DIALOGUE)]
        _, _, ex, _, _ = self._visit_with_screen(script)
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        self._tick(ex, 12.0)                    # click the balloon
        self._tick(ex, 13.0)                    # the NPC falls quiet
        self._tick(ex, 17.0)                    # ...for long enough
        self.assertTrue(ex._indoor.leaving)

    def test_the_task_kind_sets_what_screen_is_expected(self):
        _, _, ex, _, seen = self._visit_with_screen([])
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        self._tick(ex, 12.0)
        # A VISIT to Toon HQ: the NPC talks, it does not open a panel.
        self.assertEqual(ex._indoor.expect_ui, npc_interaction.UI_DIALOGUE)
        self.assertEqual(seen[-1], npc_interaction.UI_DIALOGUE)

    def test_the_screen_is_never_read_while_driving(self):
        """The scan walks every white blob in the frame; keep it off the road."""
        _, _, ex, _, seen = self._visit_with_screen([])
        self._enter(ex)
        self._locate(ex)
        self.assertEqual(seen, [], "read while walking to the NPC")
        self._arrive(ex)
        self._tick(ex, 12.0)
        self.assertEqual(len(seen), 1)

    def test_a_reader_that_raises_does_not_break_the_visit(self):
        def boom(_expect):
            raise RuntimeError("capture died")

        runner, provider, ex, _ = self._visit(read_ui=boom)
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        self.assertEqual(self._tick(ex, 12.0).ui_action, None)
        # And the old coordinate-panel fallback still finishes the visit.
        self.assertIsNotNone(self._talk(ex))
        self.assertTrue(ex._indoor.leaving)

    def test_with_no_reader_wired_nothing_changes(self):
        """Every caller that does not pass one keeps the old machine."""
        _, _, ex, _ = self._visit()
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        self._talk(ex)
        self.assertTrue(ex._indoor.leaving)


class MissionFailureRecoveryTests(unittest.TestCase):
    """A FAILED mission is answered with the return-to-playground reset.

    With no ``request_reset`` on the runner (every older fake) the old park
    behaviour holds byte-for-byte -- the classes above prove that; here the
    chain is wired, as it is live.
    """

    def _failing_task(self, runner=None):
        runner = runner if runner is not None else ResettableRunner()
        task = object()
        runner.current_task = task
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([task])
        ex = _make(runner, provider, resolve_map={task: _cog_dest(count=3)})
        ex.pre_update((0.0, 0.0))
        return runner, provider, ex

    def test_a_failed_mission_asks_for_the_reset(self) -> None:
        runner, provider, ex = self._failing_task()
        tick = ex.post_update(
            FakeDirective("FAILED", "no progress"), _SNAP, (0.0, 0.0)
        )
        self.assertTrue(tick.handled)
        self.assertEqual(len(runner.reset_requests), 1)
        self.assertIn("no progress", runner.reset_requests[0])
        # Not parked, not failed: the task is being retried, not given up on.
        self.assertTrue(ex.active)
        self.assertIsNone(ex.failure_reason)
        self.assertEqual(runner.park_calls, 0)
        self.assertEqual(len(provider), 1)

    def test_the_completed_reset_resumes_from_the_playground(self) -> None:
        runner, provider, ex = self._failing_task()
        ex.post_update(FakeDirective("FAILED", "no progress"), _SNAP, (0.0, 0.0))
        ex.post_update(FakeDirective("RESET"), _SNAP, (0.0, 0.0))
        runner.state = "IDLE"
        ex.post_update(FakeDirective("IDLE"), _SNAP, (0.0, 0.0))
        ex.pre_update((0.0, 0.0))                  # the pending resume lands
        self.assertTrue(ex.active)
        self.assertEqual(ex.resets, 1)
        self.assertEqual(len(ex._loaded), 2)       # the retry's fresh mission
        self.assertEqual(len(provider), 1)         # nothing acked

    def test_a_failure_on_the_heels_of_a_failed_reset_parks(self) -> None:
        """The reset chain itself failing must not request another reset."""
        runner, provider, ex = self._failing_task()
        ex.post_update(FakeDirective("RESET"), _SNAP, (0.0, 0.0))
        ex.post_update(
            FakeDirective("FAILED", "reset failed: escalated"), _SNAP,
            (0.0, 0.0),
        )
        self.assertEqual(runner.reset_requests, [])
        self.assertFalse(ex.active)
        self.assertEqual(runner.park_calls, 1)
        self.assertIn("reset failed", ex.failure_reason)

    def test_an_exhausted_reset_budget_parks(self) -> None:
        runner, provider, ex = self._failing_task()
        ex.resets = ex.max_resets
        ex.post_update(FakeDirective("FAILED", "no progress"), _SNAP, (0.0, 0.0))
        self.assertEqual(runner.reset_requests, [])
        self.assertFalse(ex.active)
        self.assertEqual(runner.park_calls, 1)

    def test_a_runner_without_the_chain_parks_as_before(self) -> None:
        runner, provider, ex = self._failing_task(runner=FakeRunner())
        ex.post_update(FakeDirective("FAILED", "no progress"), _SNAP, (0.0, 0.0))
        self.assertFalse(ex.active)
        self.assertEqual(runner.park_calls, 1)
        self.assertIn("no progress", ex.failure_reason)

    def test_a_verify_failure_resets_and_rechecks(self) -> None:
        """The tally is full, so the resume must land back in VERIFY -- resumed
        into RUN a full tally never re-opens the book and hunts forever."""
        runner = ResettableRunner()
        cog = object()
        runner.current_task = cog
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([cog])
        verifier = FakeVerifier([ProgressReading(progress=(1, 1))])
        ex = _make(
            runner, provider, resolve_map={cog: _cog_dest(count=1)},
            verifier=verifier,
        )
        ex.pre_update((0.0, 0.0))
        _win(ex, FakeSnap(0.0))
        self.assertEqual(ex.phase, TaskExecutor.VERIFY)
        ex.post_update(
            FakeDirective("FAILED", "no coordinate lock"), FakeSnap(1.0),
            (0.0, 0.0),
        )
        self.assertEqual(len(runner.reset_requests), 1)
        ex.post_update(FakeDirective("RESET"), FakeSnap(2.0), (0.0, 0.0))
        runner.state = "IDLE"
        ex.post_update(FakeDirective("IDLE"), FakeSnap(3.0), (0.0, 0.0))
        ex.pre_update((0.0, 0.0))
        self.assertEqual(ex.phase, TaskExecutor.VERIFY)
        self.assertTrue(ex.active)


class IndoorRecoveryTests(IndoorVisitTests):
    """The indoor recovery pipeline: a hopeless park returns to the playground.

    'Mission complete' with the expected NPC UI never appearing -- the wrong
    door's signature -- and an indoor route that died both end in the same
    book reset every watchdog escalates into, instead of a forever-park.
    """

    def _recoverable_visit(self, dest=None, script=None, npc_retries=0):
        runner = ResettableRunner()
        visit = type("_VisitTask", (), {"kind": "VISIT"})()
        runner.current_task = visit
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([visit])
        script = list(script or ())

        def read_ui(expect):
            return script.pop(0) if script else _Reading(
                npc_interaction.UI_NONE)

        ex = _make(
            runner, provider, resolve_map={visit: dest or _hq_dest()},
            read_ui=read_ui, indoor_give_up_s=10.0,
            # The bumps run BEFORE this clock and are covered on their own
            # (`test_a_silent_npc_is_bumped_before_the_reset` and
            # tests.test_indoor_visit.NpcRetryTests); off here so these cases
            # stay about the escalation itself.
            indoor_npc_retries=npc_retries,
        )
        ex.pre_update((0.0, 0.0))
        return runner, provider, ex, visit

    def test_a_blind_panel_indoors_is_relayed_as_a_TURN(self):
        """`--no-tab` live 2026-08-08: the toon walked into Toon HQ and stood
        there. LOCATING parks with the controls off, so the only thing that can
        make an unreadable F1 panel readable is the toon turning -- and the key
        goes out through `street_runtime.HeldKey`, beside the reverse and for
        the same reason the camera tap does: `controls_enabled` is off here."""
        runner, _, ex, _ = self._recoverable_visit()
        self._enter(ex)                       # -> the camera tap, at t=2.5
        # LOCATING starts on the next tick, so the turn is armed at t=5.0.
        for now in (3.0, 4.0, 4.9):
            self.assertFalse(self._tick(ex, now, ready=False).wiggle)
        seen = [self._tick(ex, 5.0 + 0.1 * n, ready=False).wiggle
                for n in range(35)]
        self.assertIn(True, seen)             # turning...
        self.assertIn(False, seen)            # ...and pulsing, not spinning
        turning = self._tick(ex, 8.7, ready=False)
        self.assertTrue(turning.wiggle)
        self.assertTrue(turning.handled)
        self.assertFalse(turning.controls_enabled)   # not driving
        self.assertFalse(turning.back_up)            # and not reversing
        self.assertEqual(len(runner.reset_requests), 0)
        # The pose that finally arrives is still the spawn -- a turn moves the
        # toon nowhere -- so the visit places the interior and drives on.
        self._tick(ex, 9.5, position=(-4.5, -16.7))
        self.assertEqual(ex._indoor.phase, indoor_visit.APPROACHING)

    def test_a_silent_npc_is_bumped_before_the_reset(self):
        """The cheap answer first: reverse out of the NPC and walk back in.

        An NPC serving another toon puts nothing on screen, which is exactly
        what a wrong room looks like -- and the reset costs a teleport plus the
        whole walk back, where a bump costs about six seconds.
        """
        runner, _, ex, _ = self._recoverable_visit(npc_retries=2)
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)                           # t=9: parked at the "NPC"
        self._tick(ex, 10.0)                       # patience clock starts
        tick = self._tick(ex, 15.5)
        self.assertTrue(tick.back_up)              # holding the back key...
        self.assertTrue(tick.handled)
        self.assertFalse(tick.controls_enabled)    # ...but not driving
        self.assertTrue(self._tick(ex, 16.0).back_up)
        # 1.5s later the walk-in mission is loaded all over again.
        self.assertFalse(self._tick(ex, 17.2).back_up)
        self.assertEqual(ex._indoor.npc_retries, 1)
        self.assertEqual(ex._indoor.phase, indoor_visit.APPROACHING)
        self.assertEqual(len(runner.reset_requests), 0)
        # Second bump, then the bumps are spent and the clock finally runs.
        self._tick(ex, 20.0, state="DONE")         # arrived again
        self._tick(ex, 21.0)
        self.assertTrue(self._tick(ex, 26.5).back_up)
        self._tick(ex, 28.2)                       # -> APPROACH
        self._tick(ex, 31.0, state="DONE")
        self._tick(ex, 32.0)
        self.assertEqual(ex._indoor.npc_retries, 2)
        self.assertEqual(len(runner.reset_requests), 0)
        self._tick(ex, 43.0)
        self.assertEqual(len(runner.reset_requests), 1)
        self.assertIn("2 more bump(s)", runner.reset_requests[0])

    def test_a_hopeless_visit_with_no_reset_left_FAILS_rather_than_parks(self):
        """The forever-park this whole path exists to end.

        ``ESCALATE`` is latched, so a visit whose reset is refused -- budget
        spent, or the chain itself just failed -- used to park with the
        approach mission's ``MISSION COMPLETE`` on the dashboard, printing
        nothing further: ``--auto`` never got its tick back and the
        supervisor's stand-down watchdog had no string to match on.
        """
        runner, provider, ex, _ = self._recoverable_visit()
        ex.resets = ex.max_resets
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        self._tick(ex, 12.0)
        tick = self._tick(ex, 23.0)
        self.assertEqual(runner.reset_requests, [])
        self.assertTrue(tick.handled)
        self.assertFalse(ex.active)                # failed, loudly
        self.assertEqual(runner.park_calls, 1)
        self.assertIn("no reset is left", ex.failure_reason)
        self.assertIn("no NPC UI", ex.failure_reason)
        self.assertEqual(len(provider), 1)         # and nothing acked

    def test_no_ui_after_mission_complete_returns_to_the_playground(self):
        runner, provider, ex, _ = self._recoverable_visit()
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)                           # t=9: parked at the "NPC"
        self._tick(ex, 12.0)                       # the give-up clock starts
        tick = self._tick(ex, 23.0)                # 10s of nothing on screen
        self.assertEqual(len(runner.reset_requests), 1)
        self.assertIn("indoor visit stuck", runner.reset_requests[0])
        self.assertTrue(tick.handled)
        self.assertIsNone(ex._indoor)
        self.assertEqual(ex.phase, TaskExecutor.RUN)
        self.assertEqual(len(provider), 1)         # nothing acked
        # The reset lands; the camera debt is paid (the visit switched to the
        # indoor angle and the teleport skipped the walk-out that pays it
        # back), and only then does the task resume from the playground.
        self._tick(ex, 24.0, state="RESET")
        runner.state = "IDLE"
        self.assertIsNone(self._tick(ex, 25.0, state="IDLE").tap)
        tap = self._tick(ex, 26.5, state="IDLE").tap
        self.assertEqual(
            tap, (indoor_visit.CAMERA_KEY, indoor_visit.CAMERA_OUT_PRESSES)
        )
        ex.pre_update((0.0, 0.0))
        self.assertTrue(ex.active)
        self.assertEqual(ex.resets, 1)

    def test_a_dead_exit_route_acks_after_the_reset(self):
        """The conversation DID finish, so the reset is the walk-out: the task
        is complete and is acked from the playground, not retried."""
        runner, provider, ex, _ = self._recoverable_visit()
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        self._talk(ex, t0=12.0)                    # conversation over -> LEAVE
        self._tick(ex, 18.0, state="FAILED", failure="no route")
        self._tick(ex, 19.0)                       # the give-up clock starts
        self._tick(ex, 30.0)                       # escalate
        self.assertEqual(len(runner.reset_requests), 1)
        self._tick(ex, 31.0, state="RESET")
        runner.state = "IDLE"
        # The camera debt gates the landing: paid first, acked on the same
        # tick the payment goes out.
        self._tick(ex, 32.0, state="IDLE")
        self.assertEqual(len(provider), 1)         # not yet -- still settling
        tap = self._tick(ex, 33.5, state="IDLE").tap
        self.assertEqual(
            tap, (indoor_visit.CAMERA_KEY, indoor_visit.CAMERA_OUT_PRESSES)
        )
        self.assertEqual(len(provider), 0)         # acked
        ex.pre_update((0.0, 0.0))
        self.assertFalse(ex.active)
        self.assertEqual(runner.park_calls, 1)

    def test_the_camera_payback_waits_out_the_teleport_blackout(self):
        """The reset machine reports DONE the moment the teleport blackout
        BEGINS, so the first IDLE ticks land mid-load-screen -- where a key
        press is dropped, leaving the camera an odd number of steps round the
        8-cycle. No tap may go out until the screen has cleared and settled."""
        runner, provider, ex, _ = self._recoverable_visit()
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        self._tick(ex, 12.0)                       # the give-up clock starts
        self._tick(ex, 23.0)                       # escalate -> reset
        self._tick(ex, 24.0, state="RESET")
        runner.state = "IDLE"
        # Still black: the teleport is in flight.
        for now in (25.0, 26.0):
            tick = self._tick(ex, now, state="IDLE", ready=False, black=True)
            self.assertTrue(tick.handled)
            self.assertIsNone(tick.tap)
        # Clears at 26.5; the settle (1s) must pass before the presses go out.
        self.assertIsNone(self._tick(ex, 26.5, state="IDLE").tap)
        self.assertIsNone(self._tick(ex, 27.0, state="IDLE").tap)
        tap = self._tick(ex, 28.0, state="IDLE").tap
        self.assertEqual(
            tap, (indoor_visit.CAMERA_KEY, indoor_visit.CAMERA_OUT_PRESSES)
        )
        # Paid once, and only once: the debt is cleared with the payment.
        self.assertFalse(ex._camera_owed)
        ex.pre_update((0.0, 0.0))
        self.assertTrue(ex.active)
        self.assertEqual(ex.resets, 1)

    def test_a_watchdog_reset_mid_visit_is_not_a_walk_out(self):
        """A RESET that fires while the toon is indoors tears the visit down
        instead of feeding it: the teleport blackout is indistinguishable from
        the door crossing to the exit watcher, so a live machine would confirm
        a walk-out that never happened and ack a task the toon never finished.
        The camera debt survives the teardown and is paid on the landing."""
        runner, provider, ex, _ = self._recoverable_visit()
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        # A watchdog (not the visit) escalates while the toon is parked.
        runner.state = "RESET"
        self._tick(ex, 12.0, state="RESET")
        self.assertIsNone(ex._indoor)
        self.assertEqual(ex.phase, TaskExecutor.RUN)
        self.assertTrue(ex._camera_owed)
        # The teleport blackout ticks through RESET: nothing may ack.
        self._tick(ex, 13.0, state="RESET", ready=False, black=True)
        self._tick(ex, 14.0, state="RESET", ready=False, black=True)
        self._tick(ex, 15.0, state="RESET")
        self.assertEqual(len(provider), 1)         # nothing acked
        runner.state = "IDLE"
        self.assertIsNone(self._tick(ex, 16.0, state="IDLE").tap)
        tap = self._tick(ex, 17.5, state="IDLE").tap
        self.assertEqual(
            tap, (indoor_visit.CAMERA_KEY, indoor_visit.CAMERA_OUT_PRESSES)
        )
        ex.pre_update((0.0, 0.0))
        self.assertTrue(ex.active)                 # resumed, not acked
        self.assertEqual(ex.resets, 1)
        self.assertEqual(len(provider), 1)

    def test_a_reset_before_the_camera_switch_owes_nothing(self):
        """Torn down while still ENTERING -- the Tab x5 never went out -- the
        landing resumes straight away, with no tab presses owed."""
        runner, provider, ex, _ = self._recoverable_visit()
        # Through the door, still in the entry blackout: no camera tap yet.
        self._tick(ex, 0.0, ready=False, black=True)
        self.assertEqual(ex.phase, TaskExecutor.INSIDE)
        runner.state = "RESET"
        self._tick(ex, 1.0, state="RESET", ready=False, black=True)
        self.assertIsNone(ex._indoor)
        self.assertFalse(ex._camera_owed)
        runner.state = "IDLE"
        tick = self._tick(ex, 2.0, state="IDLE")
        self.assertIsNone(tick.tap)
        ex.pre_update((0.0, 0.0))
        self.assertTrue(ex.active)
        self.assertEqual(ex.resets, 1)

    def test_without_the_chain_the_hopeless_park_stays_a_park(self):
        """Old runner: the escalation is refused and the visit waits for the
        user exactly as it did before the pipeline existed."""
        runner = FakeRunner()
        visit = type("_VisitTask", (), {"kind": "VISIT"})()
        runner.current_task = visit
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([visit])
        ex = _make(
            runner, provider, resolve_map={visit: _hq_dest()},
            read_ui=lambda expect: _Reading(npc_interaction.UI_NONE),
            indoor_give_up_s=10.0,
        )
        ex.pre_update((0.0, 0.0))
        self._enter(ex)
        self._locate(ex)
        self._arrive(ex)
        for now in (12.0, 23.0, 60.0, 300.0):
            tick = self._tick(ex, now)
            self.assertTrue(tick.handled)
            self.assertFalse(tick.controls_enabled)
        self.assertEqual(ex.phase, TaskExecutor.INSIDE)
        self.assertIsNotNone(ex._indoor)
        self.assertEqual(runner.park_calls, 0)


if __name__ == "__main__":
    unittest.main()


class WrongDoorVisitTests(IndoorVisitTests):
    """A wrong door is a visit nobody asked for: walk in, dwell, walk out.

    RECOVER_DOOR's own handler turns 180 on the spot and holds forward, and
    over the recordings that escalated into the ~40 s book reset 22 times out
    of 25.  In recordings/20260806-141358 the heading never moved off 3.601
    for the whole 13 s and the forward hold walked the toon from y 9.2 to
    y 17.1 -- deeper into the shop -- where it wedged.  The executor takes the
    tick over instead and drives the graphed walk in and back out, which is
    what an injected VISIT already does (`indoor_visit.auto_leave_s`).
    """

    def _wrong_door(self, **kwargs):
        kwargs.setdefault("runner", ResettableRunner())
        kwargs.setdefault("wrong_door_dwell_s", 2.0)
        kwargs.setdefault(
            "wrong_door_interiors",
            lambda street: {"indoor0": (1.2, 0.9), "indoor1": (2.2, -3.2)},
        )
        runner, provider, ex, task = self._visit(**kwargs)
        # Driving the street leg, then the runner diverts into RECOVER DOOR.
        self._tick(ex, 0.0, state="DRIVING")
        tick = self._tick(ex, 0.5, state="RECOVER DOOR", ready=False,
                          black=True)
        return runner, provider, ex, task, tick

    def test_the_executor_takes_the_wrong_door_over(self):
        _, _, ex, _, _ = self._wrong_door()
        self.assertEqual(ex.phase, ex.INSIDE)
        self.assertTrue(ex._wrong_door_visit)

    def test_the_candidates_are_the_unnamed_pool_not_the_plans_door(self):
        # The plan's `interiors` names Toon HQ -- the door the mission MEANT
        # to enter. This door was an accident, so that table cannot answer.
        _, _, ex, _, _ = self._wrong_door()
        self.assertEqual(set(ex._indoor.candidates), {"indoor0", "indoor1"})

    def test_no_conversation_is_expected(self):
        _, _, ex, _, _ = self._wrong_door()
        self.assertIsNone(ex._indoor.expect_ui)
        self.assertEqual(ex._indoor.auto_leave_s, 2.0)

    def test_walking_back_out_resumes_the_task_it_does_not_ack(self):
        runner, provider, ex, task, _ = self._wrong_door()
        self._locate(ex, position=(1.0, 1.0), t0=3.0)     # -> indoor0
        self._arrive(ex, t0=9.0)
        # No UI is ever recognised; the dwell clock ends the park by itself.
        self._tick(ex, 12.0)
        self._tick(ex, 15.0)
        self._walk_out(ex, t0=25.0)
        # ack drops the head of the provider's queue; the task is still
        # owed, so it must still be there.
        self.assertEqual(len(provider), 1,
                         "a wrong door must not ack the task")
        self.assertIs(provider.poll(), task)
        self.assertFalse(ex._wrong_door_visit)

    def test_without_a_dwell_the_old_handler_keeps_the_tick(self):
        runner, provider, ex, task = self._visit(wrong_door_dwell_s=None)
        self._tick(ex, 0.0, state="DRIVING")
        self._tick(ex, 0.5, state="RECOVER DOOR", ready=False, black=True)
        self.assertEqual(ex.phase, ex.RUN)
        self.assertIsNone(ex._indoor)

    def test_it_fires_once_per_episode_not_once_per_tick(self):
        _, _, ex, _, _ = self._wrong_door()
        machine = ex._indoor
        self._tick(ex, 1.0, state="RECOVER DOOR", ready=False, black=True)
        self.assertIs(ex._indoor, machine)

    def test_it_waits_for_the_book_to_say_this_is_a_door(self):
        # A BLACK SCREEN IS A DOOR AND A TUNNEL ALIKE, and a tunnel leads to
        # another zone -- no building to visit, no doormat to walk back out of.
        # The door recovery reads the map page to tell them apart, so the
        # takeover waits for its verdict instead of firing on the entry edge.
        verdict = {"ready": False}
        _, _, ex, _, _ = self._wrong_door(
            wrong_door_ready=lambda: verdict["ready"])
        self.assertEqual(ex.phase, ex.RUN, "took over before the book ruled")
        self.assertIsNone(ex._indoor)
        verdict["ready"] = True
        self._tick(ex, 1.0, state="RECOVER DOOR", ready=False, black=True)
        self.assertEqual(ex.phase, ex.INSIDE)
        self.assertTrue(ex._wrong_door_visit)

    def test_a_tunnel_is_never_taken_over(self):
        # The verdict never turns True, so the visit never starts: the door
        # handler resolves that episode itself by telling the runner where the
        # toon actually is.
        _, _, ex, _, _ = self._wrong_door(wrong_door_ready=lambda: False)
        for i, t in enumerate((1.0, 2.0, 5.0, 30.0)):
            self._tick(ex, t, state="RECOVER DOOR", ready=False, black=True)
        self.assertEqual(ex.phase, ex.RUN)
        self.assertIsNone(ex._indoor)

    def test_a_later_episode_gets_its_own_takeover(self):
        # The old entry edge was `_prev_state != RECOVER_DOOR`; the latch that
        # replaced it has to clear when the state leaves, or the second wrong
        # door of a run would never be taken over.
        _, _, ex, _, _ = self._wrong_door()
        self.assertEqual(ex.phase, ex.INSIDE)
        self.assertTrue(ex._wrong_door_taken)
        self._tick(ex, 30.0, state="DRIVING")
        self.assertFalse(ex._wrong_door_taken)

    def test_an_unwired_verdict_is_permissive(self):
        # No verdict channel means no reason to wait -- the behaviour before
        # the book was asked at all.
        _, _, ex, _, _ = self._wrong_door(wrong_door_ready=None)
        self.assertEqual(ex.phase, ex.INSIDE)

    def _finish_the_walk_out(self, ex, t0):
        """Drive one wrong-door visit all the way back out onto the street."""
        self._locate(ex, position=(1.0, 1.0), t0=t0)
        self._arrive(ex, t0=t0 + 6.0)
        self._tick(ex, t0 + 9.0)
        self._tick(ex, t0 + 12.0)
        self._walk_out(ex, t0=t0 + 22.0)

    def _wrong_door_again(self, ex, t):
        """Another episode: back to DRIVING, then into RECOVER DOOR again."""
        self._tick(ex, t, state="DRIVING")
        return self._tick(ex, t + 0.5, state="RECOVER DOOR", ready=False,
                          black=True)

    def test_a_repeated_wrong_door_returns_to_the_playground(self):
        # THE WALK-OUT IS A GOOD RECOVERY AND A TERRIBLE LOOP: it replans the
        # leg that went wrong from the street it went wrong on, so a door the
        # route genuinely brushes reproduces itself. Live 2026-08-08 the same
        # nameless Loopy Lane door took the toon twice in ninety seconds at a
        # pose identical to the decimal.
        runner, _, ex, _, _ = self._wrong_door(max_wrong_door_visits=2)
        self.assertEqual(ex.phase, ex.INSIDE)
        self._finish_the_walk_out(ex, 3.0)
        self._wrong_door_again(ex, 60.0)
        self.assertEqual(ex.phase, ex.INSIDE, "the second one is still fine")
        self.assertEqual(runner.reset_requests, [])
        self._finish_the_walk_out(ex, 63.0)
        self._wrong_door_again(ex, 120.0)
        self.assertEqual(len(runner.reset_requests), 1)
        self.assertIn("wrong building", runner.reset_requests[0])
        self.assertIsNone(ex._indoor, "it walked into a fourth one anyway")

    def test_the_count_is_per_task_not_per_run(self):
        _, _, ex, _, _ = self._wrong_door(max_wrong_door_visits=1)
        self.assertEqual(ex._wrong_door_visits, 1)
        ex._start_plan(ex.plan)
        self.assertEqual(ex._wrong_door_visits, 0)

    def test_a_refused_return_fails_the_task_loudly(self):
        runner, _, ex, _, _ = self._wrong_door(max_wrong_door_visits=1,
                                               max_resets=0)
        self._finish_the_walk_out(ex, 3.0)
        self._wrong_door_again(ex, 60.0)
        self.assertFalse(ex.active)
        self.assertIn("wrong building", ex.failure_reason or "")


class VisitEnteredTheWrongDoorTests(IndoorVisitTests):
    """A VISIT that crossed at a door the task did not name.

    Its door leg is DRIVE-THROUGH, so `WrongInteriorDetector` exempts the black
    screen by construction -- the intended entry and a neighbour's door look
    identical to it, and identical again indoors, where the shared layout puts
    the toon on the same spawn. The only place they differ is which door the
    toon was standing at when it crossed.
    """

    # The extracted APPROACH point of the door the task named, which is what a
    # real resolve carries alongside (or instead of) the graph node -- Toon HQ
    # has both, the Toontown Library only this.
    DOOR_POINT = (60.69, -29.18)

    def _visit_through_a_door(self, door_check, position=(1.0, 1.0)):
        dest = _hq_dest()
        dest.door_point = self.DOOR_POINT
        runner, provider, ex, task = self._visit(dest=dest,
                                                 door_check=door_check)
        # Driving the street leg with the pose readable, then the door leg
        # reaches DONE on the blackout's first frame -- coordinates lost.
        self._tick(ex, 0.0, state="DRIVING", position=position)
        self._tick(ex, 0.5, state="DONE", ready=False, black=True)
        return runner, provider, ex, task

    def test_a_visit_at_the_wrong_door_is_a_mistake_not_a_visit(self):
        _, _, ex, _ = self._visit_through_a_door(
            lambda pos, target: "the toon crossed at 'd7', not 'd3'")
        self.assertEqual(ex.phase, ex.INSIDE)
        self.assertTrue(ex._wrong_door_visit,
                        "a neighbour's door was taken for the task's building")

    def test_a_visit_at_the_right_door_is_untouched(self):
        _, _, ex, _ = self._visit_through_a_door(lambda pos, target: None)
        self.assertEqual(ex.phase, ex.INSIDE)
        self.assertFalse(ex._wrong_door_visit)

    def test_the_pose_asked_about_is_the_one_before_the_blackout(self):
        # The blackout loses the coordinates, so by the time the mission
        # reports DONE the last outdoor pose is the only honest answer to
        # "which door was that".
        seen = []
        self._visit_through_a_door(
            lambda pos, target: seen.append(pos) or None,
            position=(123.0, 45.0))
        self.assertEqual(seen, [(123.0, 45.0)])

    def test_every_kind_of_not_knowing_lets_the_visit_proceed(self):
        def boom(pos, target):
            raise RuntimeError("no graph")

        for label, check in (("unwired", None), ("raises", boom),
                             ("empty reason", lambda p, t: "")):
            with self.subTest(label):
                _, _, ex, _ = self._visit_through_a_door(check)
                self.assertFalse(ex._wrong_door_visit)

    def test_with_no_pose_before_the_blackout_the_visit_proceeds(self):
        # Nothing to ask about: refusing here would turn every visit whose
        # street pose was lost into a walk in and straight back out.
        dest = _hq_dest()
        dest.door_point = self.DOOR_POINT
        runner, provider, ex, task = self._visit(
            dest=dest, door_check=lambda pos, target: "would have accused")
        self._tick(ex, 0.5, state="DONE", ready=False, black=True)
        self.assertFalse(ex._wrong_door_visit)

    def test_a_door_the_extracted_world_never_recorded_is_not_judged(self):
        # No approach point means no entry in the table this is asked
        # against, so there is nothing to compare -- and silence, not a
        # refusal, is the answer to not knowing.
        runner, provider, ex, task = self._visit(
            door_check=lambda pos, target: "would have accused")
        self.assertIsNone(ex.plan.door_point)
        self._tick(ex, 0.0, state="DRIVING", position=(1.0, 1.0))
        self._tick(ex, 0.5, state="DONE", ready=False, black=True)
        self.assertFalse(ex._wrong_door_visit)
