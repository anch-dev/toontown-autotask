"""Tests for the START gate, the gag sufficiency rule and the shop-exit watcher."""

from __future__ import annotations

import unittest

from ttbot.paths import GRAPHS_JSON

from ttbot.tasks import preflight
from ttbot.tasks.gag_stock import SQUIRT, THROW, GagStock, stock_from_pairs
from ttbot.tasks.preflight import (
    GAG_SHOP,
    GO,
    HEAL,
    REFUSE,
    RestockTrip,
    ShopExitWatcher,
    evaluate,
    plan_gag_shop,
)


class FakeLaff:
    def __init__(self, current=42, maximum=45):
        self.current = current
        self.maximum = maximum


class FakeOption:
    def __init__(self, runnable=True, reason=""):
        self._runnable = runnable
        self.destination = type("D", (), {"reason": reason})()

    @property
    def runnable(self):
        return self._runnable


# ---------------------------------------------------------------------------
# The gag sufficiency rule
# ---------------------------------------------------------------------------

class GagStockTests(unittest.TestCase):
    def test_both_level_3_spent_is_insufficient(self):
        stock = stock_from_pairs(throw={3: 1}, squirt={3: 0})
        self.assertFalse(stock.sufficient)
        self.assertEqual(set(stock.low_tracks), {THROW, SQUIRT})

    def test_both_level_3_at_zero_is_insufficient(self):
        self.assertFalse(stock_from_pairs(throw={3: 0}, squirt={3: 0}).sufficient)

    def test_one_track_stocked_is_sufficient(self):
        stock = stock_from_pairs(throw={3: 5}, squirt={3: 0})
        self.assertTrue(stock.sufficient)
        self.assertEqual(stock.low_tracks, [SQUIRT])

    def test_two_of_each_is_sufficient(self):
        self.assertTrue(stock_from_pairs(throw={3: 2}, squirt={3: 2}).sufficient)

    def test_stock_at_other_levels_does_not_rescue_the_fight_level(self):
        stock = stock_from_pairs(throw={1: 9, 2: 9, 3: 0}, squirt={1: 9, 3: 1})
        self.assertFalse(stock.sufficient)

    def test_a_missing_cell_still_counts_as_zero(self):
        """Unchanged, and still the right default for ONE unreadable cell."""
        stock = stock_from_pairs(throw={3: 4}, squirt={1: 2})
        self.assertEqual(stock.count(SQUIRT, 3), 0)

    def test_a_track_that_read_NOTHING_is_unknown_not_empty(self):
        """Reversed 2026-07-29, deliberately, at the TRACK level only.

        The old rule said an absent track reads as zero, i.e. LOW, on the
        reasoning that erring toward a shop trip is cheap.  It was cheap when a
        trip ended with the bot parked at the counter for a human.  It is not
        cheap now the bot works the counter itself: a stocked toon shops
        forever.

        And absence is not the rare noise it was taken for.
        `gag_reader.read_cell_count` matches the badge against 0-9, so any
        count of TEN or more abstains -- while a genuinely empty cell prints a
        perfectly legible ``0``.  So a track that read nothing at all is far
        more likely to be FULL than empty.
        """
        stock = stock_from_pairs(throw={3: 4}, squirt={})
        self.assertFalse(stock.is_track_low(SQUIRT))
        self.assertFalse(stock.track_read(SQUIRT))

    def test_a_bag_that_read_nothing_does_not_block_the_start(self):
        self.assertTrue(GagStock().sufficient)
        self.assertFalse(GagStock().readable)

    def test_half_an_answer_is_reported_as_half_an_answer(self):
        """One unread track is enough to suspend the whole LOW check.

        `sufficient` needs BOTH tracks low, so an unread SQUIRT makes a spent
        THROW irrelevant -- which is how a toon with 0 gags in both tracks got
        a GO on 2026-07-29.  The rule stays (guessing is worse), but
        `unread_tracks` is what lets `preflight` say the check did not run.
        """
        stock = stock_from_pairs(throw={1: 0}, squirt={})
        self.assertTrue(stock.readable)
        self.assertEqual(stock.unread_tracks, [SQUIRT])
        self.assertTrue(stock.sufficient)

    def test_a_bag_of_readable_zeroes_is_still_insufficient(self):
        """The case the rule above must not swallow."""
        self.assertFalse(stock_from_pairs(throw={3: 0}, squirt={3: 0}).sufficient)

    def test_describe_shows_the_two_deciding_numbers(self):
        self.assertEqual(stock_from_pairs(throw={3: 2}, squirt={3: 0}).describe(),
                         "T3:2 S3:0")

    def test_describe_full_lists_every_level(self):
        text = stock_from_pairs(throw={1: 5, 3: 2}, squirt={3: 0}).describe_full()
        self.assertIn("THROW 1:5 3:2", text)
        self.assertIn("SQUIRT 3:0", text)

    def test_totals(self):
        stock = stock_from_pairs(throw={1: 5, 3: 2}, squirt={3: 1})
        self.assertEqual(stock.track_total(THROW), 7)
        self.assertEqual(stock.total, 8)


# ---------------------------------------------------------------------------
# The START gate
# ---------------------------------------------------------------------------

class EvaluateTests(unittest.TestCase):
    def test_healthy_toon_with_gags_may_go(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(42),
                          gags=stock_from_pairs(throw={3: 5}, squirt={3: 5}))
        self.assertEqual(result.verdict, GO)
        self.assertTrue(result.may_start)
        self.assertFalse(result.needs_gags)

    def test_laff_below_floor_waits_for_healing(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(9),
                          gags=stock_from_pairs(throw={3: 5}, squirt={3: 5}))
        self.assertEqual(result.verdict, HEAL)
        self.assertFalse(result.may_start)
        # HEAL, not REFUSE: laff comes back on its own, so --auto retries
        # instead of counting a failed attempt (FM-34).
        self.assertTrue(result.needs_laff)
        self.assertIn("below the floor", result.reason)

    def test_a_real_refusal_does_not_look_like_a_heal(self):
        result = evaluate(option=FakeOption(False, "no route"),
                          laff=FakeLaff(42))
        self.assertEqual(result.verdict, REFUSE)
        self.assertFalse(result.needs_laff)

    def test_laff_exactly_at_floor_is_allowed(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(10),
                          gags=stock_from_pairs(throw={3: 5}, squirt={3: 5}))
        self.assertEqual(result.verdict, GO)

    def test_low_gags_defer_to_the_shop_rather_than_refusing(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(42),
                          gags=stock_from_pairs(throw={3: 1}, squirt={3: 0}))
        self.assertEqual(result.verdict, GAG_SHOP)
        self.assertTrue(result.may_start)
        self.assertTrue(result.needs_gags)
        self.assertIn("restock", result.reason)

    def test_laff_floor_beats_a_gag_detour(self):
        """A toon too hurt to fight must not be sent shopping first."""
        result = evaluate(option=FakeOption(), laff=FakeLaff(3),
                          gags=stock_from_pairs(throw={3: 0}, squirt={3: 0}))
        self.assertEqual(result.verdict, HEAL)

    def test_unrunnable_task_refuses_with_the_resolver_reason(self):
        result = evaluate(option=FakeOption(False, "Silly Street ungraphed"),
                          laff=FakeLaff(42))
        self.assertEqual(result.verdict, REFUSE)
        self.assertIn("Silly Street ungraphed", result.reason)

    def test_no_task_selected_refuses(self):
        self.assertEqual(evaluate(option=None).verdict, REFUSE)

    def test_unknown_gags_warn_but_do_not_block(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(42), gags=None)
        self.assertEqual(result.verdict, GO)
        self.assertTrue(any("gag stock unknown" in w for w in result.warnings))

    def test_unknown_laff_warns_but_does_not_block(self):
        result = evaluate(option=FakeOption(), laff=None,
                          gags=stock_from_pairs(throw={3: 5}, squirt={3: 5}))
        self.assertEqual(result.verdict, GO)
        self.assertTrue(any("laff unreadable" in w for w in result.warnings))

    def test_require_gags_false_skips_the_detour(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(42),
                          gags=stock_from_pairs(throw={3: 0}, squirt={3: 0}),
                          require_gags=False)
        self.assertEqual(result.verdict, GO)

    def test_custom_floor_is_honoured(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(25), laff_floor=30)
        self.assertEqual(result.verdict, HEAL)


class ForcedRestockTests(unittest.TestCase):
    """``--restock-gags``: shop now, whatever the rule thinks.

    The sufficiency rule only fires when BOTH attack tracks are down to their
    last gag, which is deliberately late; this is how a person watching the run
    tops up before that.
    """

    def test_a_full_bag_is_still_sent_shopping(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(42),
                          gags=stock_from_pairs(throw={3: 5}, squirt={3: 5}),
                          force_gags=True)
        self.assertEqual(result.verdict, GAG_SHOP)
        self.assertTrue(result.may_start)
        self.assertTrue(result.needs_gags)
        self.assertIn("--restock-gags", result.reason)

    def test_it_beats_the_gag_check_being_off(self):
        """"Do not apply the rule, but go anyway" is a coherent pair."""
        result = evaluate(option=FakeOption(), laff=FakeLaff(42),
                          gags=stock_from_pairs(throw={3: 5}, squirt={3: 5}),
                          require_gags=False, force_gags=True)
        self.assertEqual(result.verdict, GAG_SHOP)
        # ...and it does not also print the "no detour will be planned" line,
        # which would be the opposite of what just happened.
        self.assertFalse(any("no gag-shop detour" in w
                             for w in result.warnings))

    def test_an_unreadable_bag_is_one_of_the_reasons_to_ask(self):
        result = evaluate(option=FakeOption(), laff=FakeLaff(42), gags=None,
                          force_gags=True)
        self.assertEqual(result.verdict, GAG_SHOP)
        self.assertIn("stock unknown", result.reason)

    def test_the_laff_floor_still_comes_first(self):
        """Heal, then shop: a dying toon has no business walking anywhere."""
        result = evaluate(option=FakeOption(), laff=FakeLaff(3),
                          gags=stock_from_pairs(throw={3: 5}, squirt={3: 5}),
                          force_gags=True)
        self.assertEqual(result.verdict, HEAL)

    def test_an_unrunnable_task_still_refuses(self):
        """There would be nothing to come back to."""
        result = evaluate(option=FakeOption(False, "no route"),
                          laff=FakeLaff(42), force_gags=True)
        self.assertEqual(result.verdict, REFUSE)

    def test_the_trip_ends_after_one_visit(self):
        """A forced trip is one trip, not a loop.

        `RestockTrip.restocked` asks ``sufficient``, which the healthy bag the
        force overrode answers at once -- so the detour completes and the task
        runs.
        """
        trip = preflight.RestockTrip(FakeOption(), _ShopPlan())
        self.assertTrue(
            trip.restocked(stock_from_pairs(throw={3: 5}, squirt={3: 5})))
        self.assertEqual(trip.phase, preflight.READY)


# ---------------------------------------------------------------------------
# Gag-shop routing
# ---------------------------------------------------------------------------

class PlanGagShopTests(unittest.TestCase):
    def test_unknown_playground_is_unavailable(self):
        plan = plan_gag_shop(None, str(GRAPHS_JSON))
        self.assertFalse(plan.available)
        self.assertIn("unknown", plan.reason)

    def test_ttc_gag_shop_is_routable(self):
        """The TTC playground graph now carries a 'Gag Shop' door."""
        plan = plan_gag_shop("ttc", str(GRAPHS_JSON))
        self.assertTrue(plan.available, plan.reason)
        self.assertEqual(plan.graph_key, "ttc")
        self.assertEqual(plan.building, "Gag Shop")
        self.assertIsNotNone(plan.door_node)

    def test_a_zone_neither_source_knows_says_so(self):
        """A street has no gag shop in EITHER source; the reason must say both.

        It used to advise graphing the door in Graph Studio, which was never
        the fix here -- Loopy Lane has no gag shop to graph -- and is wrong
        advice now that an ungraphed zone's doors come from the extraction.
        """
        plan = plan_gag_shop("loopylane", str(GRAPHS_JSON))
        self.assertFalse(plan.available)
        self.assertIn("graph 'loopylane'", plan.reason)
        self.assertIn("extracted world", plan.reason)

    def test_finds_a_graphed_door_by_building_name(self):
        plan = plan_gag_shop("ttc", str(GRAPHS_JSON), building="Toon HQ")
        self.assertTrue(plan.available)
        self.assertEqual(plan.door_node, 11)

    def test_the_graphed_playground_still_targets_its_NODE(self):
        """TTC must not move: a hand node beats the extracted point.

        The graph's node is what the leg target resolves against, so a
        playground that has one keeps it and carries no ``door_point`` at all.
        """
        plan = plan_gag_shop("ttc", str(GRAPHS_JSON))
        self.assertEqual(plan.door_node, 14)
        self.assertIsNone(plan.door_point)
        self.assertEqual(plan.interiors, {"gagshop": (1.19, 0.84)})

    def test_an_ungraphed_playground_routes_on_the_extracted_door(self):
        """Five of the six shops in the game are in a zone graphs.json lacks.

        Donald's Dock, Daisy Gardens, Minnie's Melodyland, The Brrrgh and
        Donald's Dreamland each ship a ``Gag Shop`` door in
        ``data/world/<key>.json`` and no graph, so ``load_graph`` raised
        ``Unknown graph`` and the detour reported "could not load graph" in
        every hood but Toontown Central -- a toon that ran out of gags there
        could not be restocked at all.
        """
        for key in ("donaldsdock", "daisygardens", "minniesmelodyland",
                    "thebrrrgh", "donaldsdreamland"):
            with self.subTest(key):
                plan = plan_gag_shop(key, str(GRAPHS_JSON))
                self.assertTrue(plan.available, plan.reason)
                self.assertIsNone(plan.door_node)
                self.assertIsNotNone(plan.door_point)
                # The extracted APPROACH, which is what a
                # ResolvedDestination.door_point means everywhere else.
                self.assertEqual(len(plan.door_point), 2)
                # And the shell behind it, which the empty graph pool can only
                # get from task_missions' extracted fallback.
                self.assertEqual(plan.interiors, {"gagshop": (1.19, 0.84)})

    def test_the_ungraphed_shop_plans_a_drivable_mission(self):
        """The point of the point: build_task_mission must accept it."""
        from ttbot.mission import task_missions
        from ttbot.tasks import task_resolver

        plan = plan_gag_shop("donaldsdock", str(GRAPHS_JSON))
        dest = task_resolver.ResolvedDestination(
            resolvable=True,
            target_kind=task_resolver.DOOR,
            street=plan.graph_key,
            street_name="Donald's Dock",
            door_node=plan.door_node,
            door_point=plan.door_point,
            building=plan.building,
        )
        mission = task_missions.build_task_mission(
            dest, current_graph="donaldsdock"
        ).mission
        self.assertEqual([leg.graph_name for leg in mission.legs],
                         ["donaldsdock"])


# The shop-exit watcher itself lives in building_exit.py (the task executor's
# building visits share it) and is tested in test_building_exit.py.

# ---------------------------------------------------------------------------
# The whole restock trip
# ---------------------------------------------------------------------------

STOCKED = stock_from_pairs(throw={3: 5}, squirt={3: 5})
SPENT = stock_from_pairs(throw={3: 0}, squirt={3: 0})


class _ShopPlan:
    """A GagShopPlan whose shop interior has been graphed."""

    available = True
    graph_key = "ttc"
    door_node = 14
    building = "Gag Shop"
    interiors = {"gagshop": (0.3, -1.58)}
    reason = ""


class _UngraphedShopPlan(_ShopPlan):
    """...and one whose interior nobody has walked yet."""

    interiors = {}


class _Trip:
    """Drives ``restock_tick`` the way the live loop does, logging actions."""

    def __init__(self, plan=None, **kwargs):
        self.trip = RestockTrip("option", plan or _ShopPlan(), confirm_s=1.0,
                                **kwargs)
        self.actions = []

    def tick(self, now, *, state="DONE", black=False, ready=True,
             position=(0.3, -1.58), failure=None):
        action = preflight.restock_tick(
            self.trip, state=state, failure=failure, now=now,
            black_screen=black, coords_ready=ready, position=position,
        )
        if action != preflight.CONTINUE:
            self.actions.append(action)
        return action

    def drive_there(self, now=0.0):
        return self.tick(now, state="DRIVING")

    def enter(self, t0=0.0):
        """Arrive at the door: DONE is the entry blackout's first frame."""
        first = self.tick(t0, black=True, ready=False)
        self.tick(t0 + 1.0, ready=False)
        self.tick(t0 + 2.5, ready=False)              # -> CAMERA_IN
        return first

    def locate(self, position=(0.3, -1.58), t0=3.0):
        self.tick(t0)
        return self.tick(t0 + 0.5, position=position)  # -> APPROACH

    def arrive(self, t0=9.0):
        return self.tick(t0, state="DONE")

    def shop(self, t0=12.0):
        """The shop panel covers the coordinate readout, then closes."""
        for offset in (0.0, 1.0, 2.0):
            self.tick(t0 + offset, ready=False)
        self.tick(t0 + 3.0)
        return self.tick(t0 + 5.0)                    # -> LEAVE

    def walk_out(self, t0=25.0):
        self.tick(t0, black=True, ready=False)
        self.tick(t0 + 1.0, ready=False)
        self.tick(t0 + 2.5)                           # -> CAMERA_OUT
        return self.tick(t0 + 2.6)                    # -> RECHECK

    def whole_visit(self):
        self.enter()
        self.locate()
        self.arrive()
        self.shop()
        return self.walk_out()


class RestockTripTests(unittest.TestCase):
    """The detour end to end, over the shared indoor machine."""

    def test_drive_there_does_not_watch_for_an_exit(self):
        """The tunnel back into the playground is not a shop visit.

        Feeding the watchers from START is what let a blackout en route -- the
        tunnel, a teleport -- 'confirm' an exit from a shop nobody had entered,
        abandoning the detour mid-drive.
        """
        drive = _Trip()
        for now in (0.0, 1.0, 2.0, 20.0, 30.0, 33.0):
            self.assertEqual(drive.tick(now, state="DRIVING",
                                        black=now in (0.0, 20.0)),
                             preflight.CONTINUE)
        self.assertEqual(drive.trip.phase, preflight.DRIVING)
        self.assertIsNone(drive.trip.indoor)

    def test_arriving_hands_over_to_the_indoor_machine(self):
        drive = _Trip()
        self.assertEqual(drive.tick(0.0, black=True, ready=False),
                         preflight.ARRIVED)
        self.assertIsNotNone(drive.trip.indoor)
        self.assertTrue(drive.trip.waiting)

    def test_the_whole_visit_in_order(self):
        drive = _Trip()
        self.assertEqual(drive.whole_visit(), preflight.RECHECK)
        self.assertEqual(drive.trip.phase, preflight.CHECKING)
        self.assertEqual(
            drive.actions,
            [preflight.ARRIVED, preflight.CAMERA_IN, preflight.APPROACH,
             preflight.LEAVE, preflight.CAMERA_OUT, preflight.RECHECK],
        )
        self.assertEqual(drive.trip.interior, "gagshop")

    def test_it_waits_at_the_counter_until_the_panel_closes(self):
        """A counter that IS serving the toon is simply waited out.

        The reading here never changes and the readout stays occluded, which
        is what a shop panel does; the bumps below are for the other case.
        """
        drive = _Trip()
        drive.enter()
        drive.locate()
        drive.arrive()
        for now in (12.0, 60.0, 300.0):
            self.assertEqual(drive.tick(now, ready=False), preflight.CONTINUE)

    def test_a_counter_that_says_nothing_is_bumped_again(self):
        """There are only two counters however many toons are in the room, so
        the shopkeeper is occupied exactly as often as any other NPC -- and a
        trip that parks on it waits for a human who may not be there."""
        drive = _Trip()
        drive.enter()
        drive.locate()
        drive.arrive()
        self.assertEqual(drive.tick(10.0, position=(0.3, 16.0)),
                         preflight.CONTINUE)
        # Five quiet seconds with the readout plainly visible: reverse out...
        self.assertEqual(drive.tick(15.5, position=(0.3, 16.0)),
                         preflight.BACK_OFF)
        # ...and walk back into the counter.
        self.assertEqual(drive.tick(17.1, position=(0.3, 14.0)),
                         preflight.APPROACH)
        self.assertEqual(drive.trip.indoor.npc_retries, 1)

    def test_a_shop_with_no_coordinates_turns_on_the_spot(self):
        """The trip relays :data:`indoor_visit.WIGGLE` like every other action.

        A gag shop is a zone entry like any other, so `--no-tab` leaves it with
        exactly the same problem a task visit has: LOCATING parked with the
        controls off and an F1 panel that will not read.  The turn moves the
        toon nowhere, so the counter's own spawn match is untouched.
        """
        drive = _Trip(camera=False)
        drive.enter()                      # -> LOCATING at t=2.5
        for now in (3.0, 4.0, 4.4):
            self.assertEqual(drive.tick(now, ready=False), preflight.CONTINUE)
        seen = [drive.tick(4.5 + 0.1 * n, ready=False) for n in range(40)]
        self.assertIn(preflight.WIGGLE, seen)
        self.assertIn(preflight.CONTINUE, seen)      # pulsed, not held flat
        self.assertTrue(drive.trip.indoor.locate_wiggled)
        self.assertIn("turning", drive.trip.describe_inside())
        # The pose that eventually arrives is still the doormat.
        self.assertEqual(drive.tick(9.0, position=(0.3, -1.58)),
                         preflight.APPROACH)
        self.assertEqual(drive.trip.interior, "gagshop")

    def test_the_watchers_keep_running_while_the_bot_drives(self):
        """Out here the runner is ACQUIRING/DRIVING, not DONE.

        A ``if state != DONE: return CONTINUE`` gate would swallow every tick
        of the walk-out and the exit blackout would never be counted.
        """
        drive = _Trip()
        drive.enter()
        drive.locate()
        drive.arrive()
        drive.shop()
        drive.tick(20.0, state="ACQUIRING")
        drive.tick(21.0, state="DRIVING")
        self.assertEqual(drive.walk_out(t0=25.0), preflight.RECHECK)

    def test_an_ungraphed_shop_still_fixes_and_restores_the_camera(self):
        drive = _Trip(_UngraphedShopPlan())
        drive.enter()
        drive.locate()
        loaded_anything = {preflight.APPROACH, preflight.LEAVE} & set(drive.actions)
        self.assertEqual(loaded_anything, set())      # nothing to drive
        self.assertEqual(drive.walk_out(t0=40.0), preflight.RECHECK)
        self.assertIn(preflight.CAMERA_IN, drive.actions)
        self.assertIn(preflight.CAMERA_OUT, drive.actions)

    def test_the_user_walking_out_instead_still_re_reads(self):
        drive = _Trip()
        drive.enter()
        drive.locate()
        drive.arrive()
        self.assertEqual(drive.walk_out(t0=40.0), preflight.RECHECK)

    # -- the gag read ------------------------------------------------------

    def test_a_stocked_re_read_resumes_the_task(self):
        drive = _Trip()
        drive.whole_visit()
        self.assertTrue(drive.trip.restocked(STOCKED))
        self.assertEqual(drive.trip.phase, preflight.READY)
        self.assertEqual(drive.trip.rounds, 1)

    def test_a_still_short_re_read_drives_back_in(self):
        """Coming back out is not coming back stocked -- and the bot walks the
        toon back in rather than parking for the user to do it."""
        drive = _Trip()
        drive.whole_visit()
        self.assertFalse(drive.trip.restocked(SPENT))
        self.assertEqual(drive.trip.phase, preflight.DRIVING)
        self.assertIsNone(drive.trip.indoor)
        self.assertIn("T3:0", drive.trip.gag_summary)

    def test_a_second_trip_is_watched_from_scratch(self):
        drive = _Trip()
        drive.whole_visit()
        drive.trip.restocked(SPENT)
        # Back on the street: nothing here is a visit.
        for now in (40.0, 45.0, 90.0):
            self.assertEqual(drive.tick(now, state="DRIVING"),
                             preflight.CONTINUE)
        self.assertEqual(drive.tick(100.0, black=True, ready=False),
                         preflight.ARRIVED)
        drive.tick(101.0, ready=False)
        drive.tick(102.5, ready=False)
        drive.locate(t0=103.0)
        drive.arrive(t0=109.0)
        drive.shop(t0=112.0)
        self.assertEqual(drive.walk_out(t0=125.0), preflight.RECHECK)
        self.assertTrue(drive.trip.restocked(STOCKED))
        self.assertEqual(drive.trip.rounds, 2)

    def test_an_unreadable_gag_page_does_not_strand_the_trip(self):
        """Unknown stock never blocks -- the same rule evaluate() applies."""
        drive = _Trip()
        drive.whole_visit()
        self.assertTrue(drive.trip.restocked(None))

    def test_the_gag_read_itself_is_not_an_exit(self):
        """CHECKING is inert: a read in flight must not re-trigger a read."""
        drive = _Trip()
        drive.whole_visit()
        self.assertEqual(drive.trip.phase, preflight.CHECKING)
        for now in (50.0, 51.0, 53.0):
            self.assertEqual(drive.tick(now, black=now == 50.0),
                             preflight.CONTINUE)

    def test_wait_again_rearms_after_an_aborted_check(self):
        drive = _Trip()
        drive.whole_visit()
        drive.trip.wait_again()
        self.assertTrue(drive.trip.waiting)
        self.assertIsNone(drive.trip.indoor)

    def test_arrive_is_latched(self):
        drive = _Trip()
        drive.whole_visit()
        drive.trip.arrive()                    # a second DONE tick
        self.assertEqual(drive.trip.phase, preflight.CHECKING)

    def test_the_option_is_carried_to_the_resume(self):
        trip = RestockTrip("the-task-option", "the-plan")
        self.assertEqual(trip.option, "the-task-option")
        self.assertEqual(trip.plan, "the-plan")
        self.assertEqual(trip.interiors, {})   # a bare plan offers nothing


class RestockTickTests(unittest.TestCase):
    """The loop wiring, which is where this feature has actually broken."""

    def test_driving_there_is_a_no_op(self):
        drive = _Trip()
        self.assertEqual(drive.drive_there(), preflight.CONTINUE)
        self.assertEqual(drive.trip.phase, preflight.DRIVING)

    def test_arrival_is_announced_exactly_once(self):
        """DONE is TERMINAL: every parked tick reports it, not just the first.

        The first wiring chained the arrival and the watcher as `if DONE ...
        elif watcher`, so the watcher was never fed and the toon could stand in
        the shop forever.
        """
        drive = _Trip()
        drive.whole_visit()
        self.assertEqual(drive.actions.count(preflight.ARRIVED), 1)

    def test_a_reset_or_stop_cancels_the_trip(self):
        drive = _Trip()
        drive.tick(0.0, black=True, ready=False)
        self.assertEqual(drive.tick(5.0, state="IDLE"), preflight.CANCEL)

    def test_a_failed_drive_there_aborts_rather_than_ending_the_run(self):
        drive = _Trip()
        self.assertEqual(
            drive.tick(1.0, state="DRIVING", failure="cannot plan leg 1"),
            preflight.ABORT,
        )

    def test_a_failed_indoor_route_does_not_abort_the_detour(self):
        """One route that would not build, with the user standing right there.

        Killing the detour over it would send a still-unstocked toon at the
        task, which is the very thing the gate exists to prevent.
        """
        drive = _Trip()
        drive.enter()
        drive.locate()
        self.assertTrue(drive.trip.driving_inside)
        self.assertEqual(
            drive.tick(8.0, state="FAILED", failure="off graph"),
            preflight.CONTINUE,
        )
        self.assertNotEqual(drive.trip.phase, preflight.DRIVING)
        # ...and the user's own walk-out still earns the re-read.
        self.assertEqual(drive.walk_out(t0=40.0), preflight.RECHECK)

    def test_each_indoor_action_is_relayed_once(self):
        drive = _Trip()
        drive.whole_visit()
        for action in (preflight.CAMERA_IN, preflight.APPROACH,
                       preflight.LEAVE, preflight.CAMERA_OUT):
            self.assertEqual(drive.actions.count(action), 1, action)

    def test_the_exit_carries_the_area_to_hand_back(self):
        """Entering moved CurrentArea into the shop; the loop must undo it."""
        drive = _Trip()
        drive.enter()
        self.assertEqual(drive.trip.outside_graph, "ttc")
        drive.locate()
        drive.arrive()
        drive.shop()
        self.assertEqual(drive.walk_out(), preflight.RECHECK)
        # Still readable on the RECHECK tick, which is when the loop uses it.
        self.assertEqual(drive.trip.outside_graph, "ttc")


if __name__ == "__main__":
    unittest.main()


class RestockRoundCapTests(unittest.TestCase):
    """A trip that cannot be satisfied must stop, not loop.

    A FULL gag pouch greys out every cell in the shop, so the level-3 gags the
    sufficiency rule asks for cannot be bought at any price.  Before the bot
    worked the counter itself this ended with it parked at the shop waiting for
    a human; now it clicks Done and walks out, so without a cap the trip is a
    closed loop -- in, nothing to buy, out, still short, back in.
    """

    class _Short:
        sufficient = False

        def describe(self):
            return "T3:0 S3:0"

    def _trip(self, **kwargs):
        return preflight.RestockTrip(object(), object(), **kwargs)

    def test_a_still_short_read_sends_the_bot_back_in(self) -> None:
        trip = self._trip()
        self.assertFalse(trip.restocked(self._Short()))
        self.assertEqual(trip.phase, preflight.DRIVING)
        self.assertFalse(trip.exhausted)

    def test_it_gives_up_at_the_cap_instead_of_looping(self) -> None:
        trip = self._trip(max_rounds=2)
        trip.restocked(self._Short())
        self.assertFalse(trip.restocked(self._Short()))
        self.assertTrue(trip.exhausted)
        self.assertNotEqual(
            trip.phase, preflight.DRIVING,
            "a DRIVING phase is what makes the loop re-load the shop mission")

    def test_the_cap_never_fires_on_a_successful_restock(self) -> None:
        trip = self._trip(max_rounds=1)

        class _Stocked:
            sufficient = True

        self.assertTrue(trip.restocked(_Stocked()))
        self.assertEqual(trip.phase, preflight.READY)
        self.assertFalse(trip.exhausted)

    def test_an_unreadable_bag_still_resumes_the_task(self) -> None:
        """Unknown stock does not block -- the trip has already been made."""
        trip = self._trip(max_rounds=1)
        self.assertTrue(trip.restocked(None))
        self.assertFalse(trip.exhausted)


class UnreadableGagBagTests(unittest.TestCase):
    """A bag that did not read must not be treated as a bag that is empty.

    `gag_reader` cannot parse a two-digit badge, so a new toon carrying ten
    level-1 gags reads as nothing at all.  Called LOW, that sends a full toon
    to a shop whose cells are all greyed out -- and since the bot now works the
    counter itself, straight back again.
    """

    def _stock(self, throw, squirt):
        from ttbot.tasks.gag_stock import stock_from_pairs
        return stock_from_pairs(throw=throw, squirt=squirt)

    def test_an_unreadable_bag_starts_the_task(self) -> None:
        result = evaluate(
            option=FakeOption(), laff=FakeLaff(30), gags=self._stock({}, {}))
        self.assertEqual(result.verdict, preflight.GO)

    def test_it_says_the_counts_did_not_read(self) -> None:
        """Otherwise a blind GO and a stocked GO look identical."""
        result = evaluate(
            option=FakeOption(), laff=FakeLaff(30), gags=self._stock({}, {}))
        self.assertTrue(
            any("did not read" in w for w in result.warnings),
            result.warnings)

    def test_a_genuinely_spent_bag_still_goes_shopping(self) -> None:
        result = evaluate(
            option=FakeOption(), laff=FakeLaff(30), gags=self._stock({1: 1}, {1: 0}))
        self.assertEqual(result.verdict, preflight.GAG_SHOP)
