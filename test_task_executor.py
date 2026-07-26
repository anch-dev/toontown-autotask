"""End-to-end tests for the TaskExecutor over a fake runner + provider.

The executor is pure control flow, so these drive it tick-by-tick with fake
directives/snapshots -- no game, GPU or real MissionRunner needed.
"""

import unittest

from mission_contracts import HandlerResult
from task_executor import ExecutorTick, TaskExecutor
from task_provider import StaticTaskProvider
from task_resolver import COG, DOOR, CogSpec, ResolvedDestination


# --- fakes -----------------------------------------------------------------

class FakeRunner:
    def __init__(self):
        self.state = "IDLE"
        self.current_task = None
        self.mission = None
        self.park_calls = 0

    def park(self):
        self.state = "IDLE"
        self.park_calls += 1


class FakeDirective:
    def __init__(self, state, failure=None):
        self.state = state
        self.failure = failure
        self.status = state


class FakeExit:
    """Scripted DoorRecoveryHandler stand-in for the visit-exit phase."""

    def __init__(self, results):
        self.results = list(results)
        self.entered = 0

    def enter(self, snapshot):
        self.entered += 1

    def step(self, snapshot):
        return self.results.pop(0)


_SNAP = object()   # opaque; the executor only forwards it to the exit handler


def _visit_dest():
    return ResolvedDestination(
        resolvable=True, target_kind=DOOR, street="loopylane",
        street_name="Loopy Lane", door_node=32, building="Bottled Cans",
    )


def _cog_dest(count=1):
    return ResolvedDestination(
        resolvable=True, target_kind=COG, street="loopylane",
        street_name="Loopy Lane",
        cog_spec=CogSpec(name="Bloodsucker", dept="Lawbot", count=count),
    )


def _make(runner, provider, *, resolve_map, exit_handler=None, auto_start=False):
    loaded = []

    def on_load(mission):
        loaded.append(mission)
        runner.mission = mission
        runner.state = "ACQUIRING"

    ex = TaskExecutor(
        runner,
        provider=provider,
        on_load=on_load,
        exit_handler=exit_handler or FakeExit([HandlerResult.done()]),
        planner_for=None,   # -> start_on_street False (deterministic prefix)
        resolve_fn=lambda task, path: resolve_map[task],
        auto_start=auto_start,
        log=lambda *a, **k: None,
    )
    ex._loaded = loaded
    return ex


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

    def test_auto_start_activates_from_idle_without_start(self) -> None:
        runner = FakeRunner()          # stays IDLE, no current_task
        task = object()
        provider = StaticTaskProvider([task])
        ex = _make(runner, provider, resolve_map={task: _cog_dest()},
                   auto_start=True)
        ex.pre_update(position=(0.0, 0.0))
        self.assertTrue(ex.active)
        self.assertEqual(ex.plan.kind, "COG")


class VisitThenCogEndToEndTests(unittest.TestCase):
    def test_full_two_task_run(self) -> None:
        runner = FakeRunner()
        visit, cog = object(), object()
        runner.current_task = visit
        runner.state = "ACQUIRING"
        provider = StaticTaskProvider([visit, cog])
        exit_handler = FakeExit([
            HandlerResult.busy(command=None, release_keys=True),   # WAIT_INTERIOR
            HandlerResult.done("back on street"),                  # exited
        ])
        ex = _make(
            runner, provider,
            resolve_map={visit: _visit_dest(), cog: _cog_dest(count=1)},
            exit_handler=exit_handler,
        )
        pos = (0.0, 0.0)

        # 1) activate visit
        ex.pre_update(pos)
        self.assertEqual(ex.plan.kind, "VISIT")

        # 2) driving to the door
        tick = ex.post_update(FakeDirective("DRIVING"), _SNAP, pos)
        self.assertFalse(tick.handled)
        self.assertEqual(ex.phase_text, "driving to Bottled Cans")

        # 3) inside the building -> exit phase begins
        tick = ex.post_update(FakeDirective("DONE"), _SNAP, pos)
        self.assertTrue(tick.handled)
        self.assertEqual(ex.phase, TaskExecutor.EXIT)
        self.assertEqual(exit_handler.entered, 1)

        # 4) exit completes -> ack visit, queue cog (pending), still not acked
        #    until applied
        tick = ex.post_update(FakeDirective("DONE"), _SNAP, pos)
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


if __name__ == "__main__":
    unittest.main()
