"""Tests for the indoor half of a building visit (``indoor_visit``).

Pure state over an injected clock, so every case here is a hand-written tick
stream: no game, no cv2, no graphs.
"""

import unittest

from ttbot.indoor import indoor_visit
from ttbot.indoor import npc_interaction
from ttbot.indoor.indoor_visit import (
    APPROACH,
    BACK_OFF,
    CAMERA_IN,
    CAMERA_OUT,
    DONE,
    ESCALATE,
    LEAVE,
    WAIT,
    WIGGLE,
    IndoorVisit,
    NpcInteractionWatcher,
    match_interior,
)

# The three graphed NPC-building layouts, as they sit in graphs.json.
LAYOUTS = {
    "indoor0": (1.18, 0.86),
    "indoor1": (2.22, -3.20),
    "indoor2": (-3.83, -10.18),
}
SHOP = {"gagshop": (0.30, -1.58)}


class MatchInteriorTests(unittest.TestCase):
    """Which building did the toon just walk into?"""

    def test_the_nearest_spawn_wins(self) -> None:
        for key, spawn in LAYOUTS.items():
            with self.subTest(key=key):
                # Landed right on the recorded spot.
                self.assertEqual(match_interior(spawn, LAYOUTS)[0], key)

    def test_a_small_reading_error_does_not_change_the_answer(self) -> None:
        for key, (x, y) in LAYOUTS.items():
            for dx, dy in ((0.4, 0.0), (-0.4, 0.0), (0.0, 0.5), (0.3, -0.3)):
                with self.subTest(key=key, offset=(dx, dy)):
                    self.assertEqual(
                        match_interior((x + dx, y + dy), LAYOUTS)[0], key
                    )

    def test_a_single_candidate_wins_any_argument_a_real_read_can_start(self):
        """A door that NAMES its interior has already answered.

        No ORDINARY coordinate read talks the bot out of it: a good Toon HQ
        visit reads 8.5 units from the recorded spawn, and the doormat itself
        moves a few units between captures, so nothing in that range may
        override the door.
        """
        spawn = next(iter(SHOP.values()))
        for offset in (0.0, 8.5, 20.0, 39.0):
            with self.subTest(offset=offset):
                key, why = match_interior(
                    (spawn[0] + offset, spawn[1]), SHOP)
                self.assertEqual(key, "gagshop")
                self.assertIn("gagshop", why)

    def test_a_named_door_still_loses_to_a_DIFFERENT_BUILDING(self) -> None:
        """FM-67: the black screen was not that door at all.

        A tunnel crossing into Goofy Speedway looked like a door entry, the
        door named `toonhq`, and the pose was 89.8 units from its doormat --
        so the bot drove an indoor mission in the wrong zone and left the run
        somewhere no recovery could reach. That far out, the pose is not
        arguing about which room: it is saying the toon is not in the building.
        """
        spawn = next(iter(SHOP.values()))
        key, why = match_interior((spawn[0], spawn[1] + 89.8), SHOP)
        self.assertIsNone(key)
        self.assertIn("not that building", why)

    def test_a_pose_far_from_everything_is_refused(self) -> None:
        key, why = match_interior((80.0, 80.0), LAYOUTS)
        self.assertIsNone(key)
        self.assertIn("not graphed", why)

    def test_an_ambiguous_pose_is_refused_rather_than_guessed(self) -> None:
        """indoor0 and indoor1 are 4.2 units apart -- the real constraint.

        Halfway between them, the nearest is nearest by almost nothing, and a
        wrong interior plans a route through the wrong room.
        """
        midpoint = (
            (LAYOUTS["indoor0"][0] + LAYOUTS["indoor1"][0]) / 2,
            (LAYOUTS["indoor0"][1] + LAYOUTS["indoor1"][1]) / 2,
        )
        key, why = match_interior(midpoint, LAYOUTS)
        self.assertIsNone(key)
        self.assertIn("too close to call", why)

    def test_no_candidates_at_all(self) -> None:
        key, why = match_interior((0.0, 0.0), {})
        self.assertIsNone(key)
        self.assertIn("no graphed interior", why)


class TwoDoorInteriorTests(unittest.TestCase):
    """A ROOM MAY HAVE MORE THAN ONE DOOR INTO IT, and Toon HQ does.

    ``HQ_interior`` -- the shell behind all 47 extracted Toon HQ doors -- ships
    two ``door_origin`` nodes at opposite ends of an 86-unit hall, and the
    extractor writes ONE ``expected-spawn``.  So a toon that came in through
    the other door read **76.4 units** off it and the FM-67 sanity check
    refused the building the toon was standing in the middle of: measured live
    in Daisy Gardens, Donald's Dock and Toontown Central, each time parking the
    visit, spending a reset and losing the task.

    The candidates come from ``task_missions.world_interior_spawns``; here the
    only question is that an interior is scored by its NEAREST spawn, and that
    a one-door interior -- a bare point -- behaves exactly as it always did.
    """

    # The two derived from `data/world/toonhq.json`'s own door origins.
    HQ_DOOR_0 = (-3.81, -8.18)
    HQ_DOOR_1 = (-6.19, 68.18)
    HQ = {"toonhq": (HQ_DOOR_0, HQ_DOOR_1)}

    def test_the_pose_the_live_runs_read_is_accepted(self) -> None:
        """(-6.200, 68.180), read in three hoods and refused every time."""
        key, why = match_interior((-6.200, 68.180), self.HQ)
        self.assertEqual(key, "toonhq")
        self.assertIn("toonhq", why)

    def test_the_first_doorway_still_matches(self) -> None:
        key, _why = match_interior(self.HQ_DOOR_0, self.HQ)
        self.assertEqual(key, "toonhq")

    def test_a_pose_far_from_BOTH_doorways_is_still_not_that_building(self):
        """FM-67 is not softened: the extra spawn buys a doorway, not slack.

        A tunnel crossing that looked like a door entry has to keep failing --
        it is the one thing standing between a mis-read black screen and an
        indoor mission driven in the wrong zone.
        """
        key, why = match_interior((-53.8, -59.9), self.HQ)
        self.assertIsNone(key)
        self.assertIn("not that building", why)

    def test_a_bare_point_is_scored_exactly_as_before(self) -> None:
        """Every hand-built stock and ``graph_io.interior_candidates`` still
        hand over ``{key: point}``, and must need no adapter."""
        for key, spawn in LAYOUTS.items():
            with self.subTest(key=key):
                self.assertEqual(match_interior(spawn, LAYOUTS)[0], key)

    def test_the_runner_up_is_measured_against_the_nearest_of_each(self) -> None:
        """Mixed shapes in one pool: the margin is over per-interior minima."""
        pool = {"one": ((0.0, 0.0), (100.0, 0.0)), "two": (9.0, 0.0)}
        key, why = match_interior((1.0, 0.0), pool)
        self.assertEqual(key, "one")
        self.assertIn("1.0", why)
        # ...and from the far doorway the same pool names `one` again, on the
        # other point, rather than the interior that happens to be listed as a
        # plain one.
        self.assertEqual(match_interior((99.0, 0.0), pool,
                                        max_distance=12.0)[0], "one")

    def test_an_empty_entry_is_no_evidence_rather_than_the_origin(self) -> None:
        """A candidate with no spawn must not read as one standing at (0, 0)."""
        self.assertEqual(
            match_interior((0.0, 0.0), {"gone": (), "here": (3.0, 0.0)})[0],
            "here",
        )
        key, why = match_interior((0.0, 0.0), {"gone": None})
        self.assertIsNone(key)
        self.assertIn("no graphed interior", why)

    def test_spawn_points_normalises_both_shapes(self) -> None:
        self.assertEqual(indoor_visit.spawn_points((1.0, 2.0)), ((1.0, 2.0),))
        self.assertEqual(indoor_visit.spawn_points([(1, 2), (3, 4)]),
                         ((1.0, 2.0), (3.0, 4.0)))
        # The genuinely ambiguous shape: a ONE-element list of points is a set
        # of points, not a point, and it is told apart by what is INSIDE the
        # first element rather than by the length of the outer sequence.
        self.assertEqual(indoor_visit.spawn_points([(1, 2)]), ((1.0, 2.0),))
        self.assertEqual(indoor_visit.spawn_points(()), ())
        self.assertEqual(indoor_visit.spawn_points(None), ())
        # Not a spawn at all, and nothing here may raise on the driving path.
        self.assertEqual(indoor_visit.spawn_points("ab"), ())
        self.assertEqual(indoor_visit.spawn_points(5), ())

    def test_the_reverse_stops_short_of_EITHER_doormat(self) -> None:
        """FM-80's bump, in a room with two doors.

        The reverse out of a silent NPC is bounded by the interior's spawn
        because reversing THROUGH a door is indistinguishable from the user
        walking out -- and it would ack a task the toon never did.  A second
        doorway is a second way to do that, so the bound is the nearest of
        them.
        """
        visit = IndoorVisit(self.HQ, outside_graph="ttc")
        visit.phase = indoor_visit.AT_NPC
        visit.interior = "toonhq"
        visit._at_npc_since = 0.0
        visit._backing_since = 0.0
        visit._backing_from = (-11.0, 22.0)
        # Reversing toward the SECOND doorway: 2 units off its spawn, well
        # inside the 6-unit keepout, and nowhere near the first.
        self.assertEqual(
            visit.update(0.3, coords_ready=True, black_screen=False,
                         position=(-6.19, 66.18)),
            APPROACH,
        )


class NpcInteractionWatcherTests(unittest.TestCase):
    """The UI is up when the coordinate panel it covers stops reading."""

    def test_a_readable_panel_alone_is_not_a_conversation(self) -> None:
        watcher = NpcInteractionWatcher()
        for now in range(0, 60):
            self.assertFalse(watcher.update(float(now), coords_ready=True))
        self.assertEqual(watcher.phase, NpcInteractionWatcher.BEFORE)

    def test_panel_gone_then_back_reports_once(self) -> None:
        watcher = NpcInteractionWatcher(open_hold_s=1.5, close_hold_s=1.0)
        self.assertFalse(watcher.update(0.0, coords_ready=False))
        self.assertFalse(watcher.update(1.0, coords_ready=False))
        self.assertFalse(watcher.update(2.0, coords_ready=False))
        self.assertTrue(watcher.talking)
        self.assertFalse(watcher.update(2.5, coords_ready=True))
        self.assertTrue(watcher.update(3.6, coords_ready=True))
        self.assertEqual(watcher.phase, NpcInteractionWatcher.FINISHED)
        # Reported once and only once -- the caller acts on the edge.
        self.assertFalse(watcher.update(4.0, coords_ready=True))
        self.assertFalse(watcher.update(9.0, coords_ready=False))

    def test_an_ocr_blip_is_not_a_conversation(self) -> None:
        watcher = NpcInteractionWatcher(open_hold_s=1.5)
        for now, ready in ((0.0, True), (0.1, False), (0.2, True),
                           (0.3, False), (0.4, True)):
            watcher.update(now, coords_ready=ready)
        self.assertEqual(watcher.phase, NpcInteractionWatcher.BEFORE)

    def test_a_flickering_panel_does_not_close_the_ui_early(self) -> None:
        watcher = NpcInteractionWatcher(open_hold_s=1.0, close_hold_s=1.0)
        watcher.update(0.0, coords_ready=False)
        watcher.update(1.5, coords_ready=False)
        self.assertTrue(watcher.talking)
        self.assertFalse(watcher.update(2.0, coords_ready=True))
        self.assertFalse(watcher.update(2.2, coords_ready=False))
        self.assertFalse(watcher.update(2.9, coords_ready=True))
        self.assertTrue(watcher.talking)

    def test_a_black_screen_is_not_a_conversation(self) -> None:
        """A door crossing loses the panel too; the exit watcher owns that."""
        watcher = NpcInteractionWatcher(open_hold_s=1.0)
        for now in (0.0, 1.0, 2.0, 3.0, 4.0):
            watcher.update(now, coords_ready=False, black_screen=True)
        self.assertEqual(watcher.phase, NpcInteractionWatcher.BEFORE)


class _Visit:
    """A driver that plays the ticks a real visit would see, and logs actions."""

    def __init__(self, visit: IndoorVisit) -> None:
        self.visit = visit
        self.actions: list[str] = []

    def tick(self, now, *, ready=True, black=False, position=None,
             mission_done=False, reading=None) -> str:
        action = self.visit.update(
            now, coords_ready=ready, black_screen=black, position=position,
            mission_done=mission_done, reading=reading,
        )
        if action != WAIT:
            self.actions.append(action)
        return action

    def enter(self, t0=0.0) -> str:
        """The entry blackout, then the loading screen clearing."""
        self.tick(t0, ready=False, black=True)
        self.tick(t0 + 1.0, ready=False)
        return self.tick(t0 + 2.5, ready=False)      # -> CAMERA_IN

    def locate(self, position, t0=3.0) -> str:
        self.tick(t0)                                # camera settles
        return self.tick(t0 + 0.5, position=position)

    def talk(self, t0=10.0) -> str:
        """The NPC panel covers the readout, then closes."""
        for offset in (0.0, 1.0, 2.0):
            self.tick(t0 + offset, ready=False)
        self.tick(t0 + 3.0)
        return self.tick(t0 + 5.0)                   # -> LEAVE

    def walk_out(self, t0=20.0) -> str:
        self.tick(t0, ready=False, black=True)
        self.tick(t0 + 1.0, ready=False)
        self.tick(t0 + 2.5)                          # -> CAMERA_OUT
        return self.tick(t0 + 2.6)                   # -> DONE


def _visit(candidates=None, **kwargs) -> _Visit:
    return _Visit(IndoorVisit(
        candidates if candidates is not None else SHOP,
        outside_graph="ttc", exit_confirm_s=1.5,
        open_hold_s=1.5, close_hold_s=1.0, **kwargs,
    ))


class SequenceTests(unittest.TestCase):
    """The whole visit, in order, for a door that names its interior."""

    def test_the_full_sequence(self) -> None:
        drive = _visit()
        self.assertEqual(drive.enter(), CAMERA_IN)
        self.assertEqual(drive.locate((0.3, -1.6)), APPROACH)
        self.assertEqual(drive.visit.interior, "gagshop")
        self.assertTrue(drive.visit.approaching)
        # Driving to the counter; arriving is the mission going DONE.
        self.assertEqual(drive.tick(8.0), WAIT)
        self.assertEqual(drive.tick(9.0, mission_done=True), WAIT)
        self.assertEqual(drive.visit.phase, indoor_visit.AT_NPC)
        self.assertEqual(drive.talk(), LEAVE)
        self.assertTrue(drive.visit.leaving)
        self.assertEqual(drive.walk_out(), DONE)
        self.assertEqual(
            drive.actions, [CAMERA_IN, APPROACH, LEAVE, CAMERA_OUT, DONE]
        )

    def test_the_camera_waits_for_the_loading_screen(self) -> None:
        """Keys pressed into a load screen are dropped, and a dropped press
        leaves the camera an odd number of steps round the cycle."""
        drive = _visit()
        for now in (0.0, 0.5, 1.0, 5.0, 9.0):
            self.assertEqual(drive.tick(now, ready=False, black=True), WAIT)
        self.assertEqual(drive.tick(9.5, ready=False), WAIT)   # just cleared
        self.assertEqual(drive.tick(11.0, ready=False), CAMERA_IN)

    def test_the_camera_comes_before_any_coordinate_is_believed(self) -> None:
        """The whole point of the camera change is that the panel reads
        indoors -- so a pose offered before it must not settle anything."""
        drive = _visit(LAYOUTS)
        drive.tick(0.0, ready=False, black=True)
        drive.tick(1.0, position=LAYOUTS["indoor2"])
        self.assertIsNone(drive.visit.interior)
        self.assertEqual(drive.actions, [])

    def test_each_action_fires_exactly_once(self) -> None:
        drive = _visit()
        drive.enter()
        drive.locate((0.3, -1.6))
        drive.tick(9.0, mission_done=True)
        drive.talk()
        drive.walk_out()
        for now in range(30, 40):
            self.assertEqual(drive.tick(float(now)), DONE)
        self.assertEqual(drive.actions.count(CAMERA_IN), 1)
        self.assertEqual(drive.actions.count(APPROACH), 1)
        self.assertEqual(drive.actions.count(LEAVE), 1)
        self.assertEqual(drive.actions.count(CAMERA_OUT), 1)


class NoTabTests(unittest.TestCase):
    """``camera=False`` (the run's ``--no-tab``): neither end presses Tab.

    The camera cycle is 5 in and 3 out, so the only way to get it wrong is to
    walk half of it -- which is what a flag honoured at one end and not the
    other would do.  These tests pin BOTH ends and the debt in between.
    """

    def test_the_visit_never_asks_for_the_camera(self) -> None:
        drive = _visit(camera=False)
        self.assertEqual(drive.enter(), WAIT)
        self.assertEqual(drive.locate((0.3, -1.6)), APPROACH)
        self.assertEqual(drive.visit.interior, "gagshop")
        drive.tick(9.0, mission_done=True)
        self.assertEqual(drive.talk(), LEAVE)
        self.assertEqual(drive.walk_out(), DONE)
        self.assertEqual(drive.actions, [APPROACH, LEAVE, DONE, DONE])
        self.assertNotIn(CAMERA_IN, drive.actions)
        self.assertNotIn(CAMERA_OUT, drive.actions)

    def test_nothing_pressed_is_nothing_owed(self) -> None:
        """The reset teardown reads ``camera_owed`` to pay the 3 back."""
        drive = _visit(camera=False)
        self.assertFalse(drive.visit.camera_owed)
        drive.enter()
        self.assertFalse(drive.visit.camera_owed)   # a real visit owes 3 here
        drive.locate((0.3, -1.6))
        self.assertFalse(drive.visit.camera_owed)

    def test_the_loading_screen_is_still_waited_out(self) -> None:
        """The settle is not about the keys -- LOCATING trusts the first pose
        it reads, and a pose read mid-load is not one."""
        drive = _visit(camera=False, candidates=LAYOUTS)
        drive.tick(0.0, ready=False, black=True)
        drive.tick(1.0, position=LAYOUTS["indoor2"])
        self.assertIsNone(drive.visit.interior)
        self.assertEqual(drive.actions, [])

    def test_the_dashboard_does_not_claim_a_camera_change(self) -> None:
        drive = _visit(camera=False)
        drive.enter()
        self.assertEqual(drive.visit.phase, indoor_visit.LOCATING)


class InteriorChoiceTests(unittest.TestCase):
    """An NPC building is identified from the first pose after the camera."""

    def test_the_spawn_picks_the_layout(self) -> None:
        for key, spawn in LAYOUTS.items():
            with self.subTest(key=key):
                drive = _visit(LAYOUTS)
                drive.enter()
                self.assertEqual(drive.locate(spawn), APPROACH)
                self.assertEqual(drive.visit.interior, key)

    def test_an_unidentifiable_spawn_parks_for_the_user(self) -> None:
        drive = _visit(LAYOUTS, locate_timeout_s=8.0)
        drive.enter()
        self.assertEqual(drive.locate((200.0, 200.0)), WAIT)
        # It keeps asking until the timeout rather than obeying one frame...
        self.assertEqual(drive.visit.phase, indoor_visit.LOCATING)
        self.assertEqual(drive.tick(12.0, position=(200.0, 200.0)), WAIT)
        # ...and then parks, keeping WHY rather than blaming the panel.
        self.assertEqual(drive.visit.phase, indoor_visit.AT_NPC)
        self.assertIsNone(drive.visit.interior)
        self.assertIn("not graphed", drive.visit.reason)
        self.assertIn("read 200.0, 200.0", drive.visit.reason)
        # And it never asks to drive anywhere.
        for now in range(13, 60):
            self.assertEqual(drive.tick(float(now)), WAIT)

    def test_one_noisy_read_does_not_cost_the_visit_its_drive(self) -> None:
        """The two closest layouts are 4.2 units apart and the pose has just
        come back from a zone change AND a camera change -- so the first frame
        is exactly the one not to commit to. The toon is standing still, so
        asking again next tick is free."""
        drive = _visit(LAYOUTS, locate_timeout_s=8.0)
        drive.enter()
        # A read landing between indoor0 and indoor1: too close to call.
        ambiguous = (
            (LAYOUTS["indoor0"][0] + LAYOUTS["indoor1"][0]) / 2.0,
            (LAYOUTS["indoor0"][1] + LAYOUTS["indoor1"][1]) / 2.0,
        )
        self.assertEqual(drive.locate(ambiguous), WAIT)
        self.assertIn("too close to call", drive.visit.reason)
        self.assertEqual(drive.visit.phase, indoor_visit.LOCATING)
        # The next clean read still gets to drive.
        self.assertEqual(
            drive.tick(5.0, position=LAYOUTS["indoor1"]), APPROACH
        )
        self.assertEqual(drive.visit.interior, "indoor1")

    def test_a_persistently_ambiguous_spawn_drives_the_nearest_anyway(self) -> None:
        """The margin is a CONFIDENCE test, and failing it forever is the
        worse answer: a toon whose real spawn sits a little off its recorded
        one is ambiguous on every frame and would park on the doormat every
        time. Being wrong walks it to a spot in the room it is already standing
        in; refusing is the feature not working."""
        drive = _visit(LAYOUTS, locate_timeout_s=8.0)
        drive.enter()
        # Just inside indoor1's half, but well within indoor0's margin.
        nearly = (LAYOUTS["indoor1"][0] - 0.4, LAYOUTS["indoor1"][1] + 1.5)
        self.assertEqual(drive.locate(nearly), WAIT)
        for now in (5.0, 8.0, 10.9):
            self.assertEqual(drive.tick(now, position=nearly), WAIT)
        self.assertEqual(drive.tick(11.0, position=nearly), APPROACH)
        self.assertEqual(drive.visit.interior, "indoor1")
        self.assertIn("driving it anyway", drive.visit.reason)

    def test_the_timeout_never_guesses_at_an_ungraphed_layout(self) -> None:
        """Standing down the margin is not standing down the distance cap:
        the nearest of a set that does not contain the answer is a different
        room, not a low-confidence match."""
        drive = _visit(LAYOUTS, locate_timeout_s=8.0)
        drive.enter()
        drive.locate((200.0, 200.0))
        for now in (5.0, 8.0, 11.0, 12.0):
            self.assertEqual(drive.tick(now, position=(200.0, 200.0)), WAIT)
        self.assertEqual(drive.visit.phase, indoor_visit.AT_NPC)
        self.assertIsNone(drive.visit.interior)

    def test_a_door_with_no_graphed_interior_still_fixes_the_camera(self) -> None:
        """The bot pressed Tab, so it owes the presses back -- even when it
        never managed to drive a step."""
        drive = _visit({})
        self.assertEqual(drive.enter(), CAMERA_IN)
        self.assertEqual(drive.locate((0.0, 0.0)), WAIT)
        self.assertIsNone(drive.visit.interior)
        self.assertEqual(drive.walk_out(t0=30.0), DONE)
        self.assertEqual(drive.actions, [CAMERA_IN, CAMERA_OUT, DONE])

    def test_a_panel_that_never_reads_gives_up_and_parks(self) -> None:
        """With several candidates there is nothing to guess at, so it parks.

        It turns on the way (see :class:`LocatingWiggleTests`) -- the park is
        what happens when even that does not bring the panel back.
        """
        drive = _visit(LAYOUTS, locate_timeout_s=8.0)
        drive.enter()
        drive.tick(3.0)
        for now in (4.0, 8.0, 10.0):
            self.assertIn(drive.tick(now, ready=False), (WAIT, WIGGLE))
        self.assertEqual(drive.tick(12.0, ready=False), WAIT)
        self.assertEqual(drive.visit.phase, indoor_visit.AT_NPC)
        self.assertIsNone(drive.visit.interior)
        self.assertIn("never came back", drive.visit.reason)
        self.assertIn("even after turning", drive.visit.reason)

    def test_a_parked_visit_never_reports_a_conversation(self) -> None:
        """With no interior there is no walk-out to trigger, so the panel
        watcher's edge would be a lie."""
        drive = _visit({})
        drive.enter()
        drive.locate((0.0, 0.0))
        for now, ready in ((12.0, False), (13.0, False), (14.0, False),
                           (16.0, True), (18.0, True), (20.0, True)):
            self.assertEqual(drive.tick(now, ready=ready), WAIT)


class LocatingWiggleTests(unittest.TestCase):
    """A blind panel in LOCATING is answered by TURNING, not by waiting.

    Live 2026-08-08, ``--no-tab``: the toon walked into Toon HQ and never moved
    again.  LOCATING parks with the controls off and waits for a pose, and with
    the Tab presses gone there was nothing left that could make the panel
    readable -- so it waited out ``locate_timeout_s`` and parked.

    The turn is a rotation and never a step, which is what keeps
    :func:`match_interior`'s premise (*the pose IS the spawn*) intact and what
    makes it impossible for this to reverse the toon through the entry door.
    These tests pin both halves.
    """

    def _blind(self, candidates=LAYOUTS, **kwargs):
        """Enter, then tick with the panel dead; returns the driver."""
        drive = _visit(candidates, camera=False, **kwargs)
        drive.enter()
        drive.tick(3.0, ready=False)          # -> LOCATING at t=3.0
        return drive

    def _blind_actions(self, drive, until=14.0, step=0.1, t0=3.1):
        now = t0
        seen = []
        while now <= until:
            seen.append(drive.tick(now, ready=False))
            now += step
        return seen

    def test_a_dead_panel_makes_the_toon_turn_on_the_spot(self) -> None:
        drive = self._blind()
        # Nothing at all for the first `locate_wiggle_after_s`: the measured
        # latency to the first pose is 0.00s on 141 of 141 recorded episodes,
        # so two seconds of silence is the evidence, not a budget.
        # LOCATING starts at t=2.5 here (camera=False walks straight through
        # the CAMERA phase), so the turn is armed at 4.5.
        for now in (3.1, 4.0, 4.4):
            self.assertEqual(drive.tick(now, ready=False), WAIT)
        self.assertFalse(drive.visit.locate_wiggled)
        seen = self._blind_actions(drive, until=10.0, t0=5.05)
        self.assertIn(WIGGLE, seen)
        # ...and it PULSES. A key held flat out would spin the toon through
        # every azimuth with never a still frame for the reader to work on.
        self.assertIn(WAIT, seen)
        self.assertTrue(drive.visit.locate_wiggled)

    def test_the_turn_never_moves_the_toon_so_the_spawn_still_places_it(self):
        """The crux. A forward pulse of the runner's own 0.4s at 20.5 units/s
        is 8.2 units, which is past ``spawn_margin`` and most of
        ``max_spawn_distance``: it would not delay the identification, it would
        corrupt it. A rotation moves nothing, so the pose that finally arrives
        is still the spawn and still names the right layout."""
        drive = self._blind()
        self._blind_actions(drive, until=9.0, t0=3.1)
        self.assertTrue(drive.visit.locate_wiggled)
        self.assertEqual(
            drive.tick(9.1, position=LAYOUTS["indoor2"]), APPROACH
        )
        self.assertEqual(drive.visit.interior, "indoor2")

    def test_the_first_pose_disarms_it_for_good(self) -> None:
        """Once poses arrive the panel is not what is wrong."""
        drive = self._blind()
        drive.tick(3.5, position=LAYOUTS["indoor1"])   # -> APPROACH
        self.assertEqual(drive.visit.reads, 1)
        self.assertNotIn(WIGGLE, drive.actions)

    def test_it_never_fires_while_the_margin_is_being_retried(self) -> None:
        """An ambiguous pose is a question about CONFIDENCE, not the camera --
        and LOCATING's retry is the one loop whose whole premise is that the
        toon is standing still. This is the 12s timeout the recordings
        actually show (p90 11.9s, a pose on ~356 of ~360 ticks)."""
        drive = _visit(LAYOUTS, locate_timeout_s=8.0)
        drive.enter()
        nearly = (LAYOUTS["indoor1"][0] - 0.4, LAYOUTS["indoor1"][1] + 1.5)
        drive.locate(nearly)
        now = 4.0
        while now <= 10.9:
            self.assertEqual(drive.tick(now, position=nearly), WAIT)
            now += 0.1
        self.assertNotIn(WIGGLE, drive.actions)
        self.assertFalse(drive.visit.locate_wiggled)
        self.assertEqual(drive.tick(11.0, position=nearly), APPROACH)

    def test_turning_it_off_is_the_old_behaviour_exactly(self) -> None:
        drive = self._blind(locate_wiggle_after_s=None, locate_timeout_s=8.0)
        for action in self._blind_actions(drive, until=10.9):
            self.assertEqual(action, WAIT)
        self.assertFalse(drive.visit.locate_wiggled)
        self.assertEqual(drive.tick(11.0, ready=False), WAIT)
        self.assertEqual(drive.visit.phase, indoor_visit.AT_NPC)
        self.assertIn("never came back", drive.visit.reason)
        # ...and with the turn switched off the reason must not claim one.
        self.assertNotIn("turning", drive.visit.reason)

    def test_the_dashboard_says_why_the_toon_is_spinning(self) -> None:
        """A bot turning circles on a doormat with no explanation reads as a
        bug -- and this machine's give-up routes are silent by design."""
        drive = self._blind()
        self.assertNotIn("turning", drive.visit.describe())
        self._blind_actions(drive, until=8.0, t0=5.05)
        self.assertIn("turning", drive.visit.describe())

    def test_a_named_door_is_driven_even_if_the_panel_never_returns(self):
        """One candidate is a door that already answered the question.

        The pose was only ever going to run FM-67's sanity check, which cannot
        run on a read that does not exist -- so parking there needs a human,
        or costs a whole return-to-playground reset to arrive back at this same
        door.
        """
        drive = self._blind(SHOP, locate_timeout_s=8.0)
        seen = self._blind_actions(drive, until=10.9)
        self.assertIn(WIGGLE, seen)          # tried the cheap answer first...
        self.assertIn(APPROACH, seen)        # ...then drove it anyway
        self.assertEqual(drive.visit.interior, "gagshop")
        self.assertIn("never came back", drive.visit.reason)
        self.assertIn("check me", drive.visit.reason)

    def test_several_candidates_and_no_pose_still_parks(self) -> None:
        """Nothing to choose between them, so guessing is a different room."""
        drive = self._blind(LAYOUTS, locate_timeout_s=8.0)
        self._blind_actions(drive, until=10.9)
        self.assertEqual(drive.tick(11.0, ready=False), WAIT)
        self.assertEqual(drive.visit.phase, indoor_visit.AT_NPC)
        self.assertIsNone(drive.visit.interior)

    def test_a_tabbed_visit_gets_it_too(self) -> None:
        """Not conditioned on ``camera``: the camera cycle only makes a blind
        panel less likely, and a tabbed visit that goes blind anyway is one a
        turn can only help."""
        drive = _visit(LAYOUTS, camera=True)
        self.assertEqual(drive.enter(), CAMERA_IN)
        drive.tick(3.0, ready=False)
        self.assertIn(WIGGLE, self._blind_actions(drive, until=9.0, t0=5.05))

    def test_the_walk_out_still_beats_it(self) -> None:
        """The user's own exit ends the visit from any phase, turn or no."""
        drive = self._blind()
        self._blind_actions(drive, until=8.0, t0=5.05)
        self.assertEqual(drive.tick(9.0, ready=False, black=True), WAIT)
        drive.tick(10.0, ready=False)
        self.assertEqual(drive.tick(11.5), DONE)   # camera=False owes no taps


class GiveUpEscalationTests(unittest.TestCase):
    """The opt-in ESCALATE: a hopeless park asks for the reset, once.

    ``give_up_s`` is None by default and everything above this class proves the
    default parks forever; here the caller (the task executor) has opted in.
    """

    def test_an_unidentifiable_spawn_escalates_after_the_window(self) -> None:
        drive = _visit(LAYOUTS, locate_timeout_s=8.0, give_up_s=10.0)
        drive.enter()
        drive.locate((200.0, 200.0))
        self.assertEqual(drive.tick(12.0, position=(200.0, 200.0)), WAIT)
        self.assertEqual(drive.visit.phase, indoor_visit.AT_NPC)
        self.assertIsNone(drive.visit.interior)
        # The clock starts on the first hopeless AT_NPC tick...
        self.assertEqual(drive.tick(13.0), WAIT)
        self.assertEqual(drive.tick(22.9), WAIT)
        # ...and fires once, keeping the reason LOCATING wrote.
        self.assertEqual(drive.tick(23.1), ESCALATE)
        self.assertIn("not graphed", drive.visit.reason)
        for now in (24.0, 40.0, 90.0):
            self.assertEqual(drive.tick(now), WAIT)
        self.assertEqual(drive.actions.count(ESCALATE), 1)

    def test_no_ui_ever_seen_at_the_npc_escalates(self) -> None:
        """'Mission complete' but the expected UI never appeared -- the wrong
        door's signature: the bot stands at a spot with no NPC screen, the
        coordinate panel readable the whole time.

        With the bumps switched off, so the clock is the only thing running;
        :class:`NpcRetryTests` covers the fact that they run FIRST.
        """
        drive = _visit(give_up_s=10.0, max_npc_retries=0)
        drive.enter()
        drive.locate((0.3, -1.6))
        drive.tick(9.0, mission_done=True)
        self.assertEqual(drive.tick(10.0), WAIT)       # clock starts
        self.assertEqual(drive.tick(19.9), WAIT)
        self.assertEqual(drive.tick(20.1), ESCALATE)
        self.assertIn("no NPC UI", drive.visit.reason)
        self.assertFalse(drive.visit.exit_route_failed)

    def test_an_occluded_panel_is_evidence_and_clears_the_clock(self) -> None:
        """A UI covering the readout means a conversation IS happening; the
        visit must run its normal course however long that takes."""
        drive = _visit(give_up_s=10.0)
        drive.enter()
        drive.locate((0.3, -1.6))
        drive.tick(9.0, mission_done=True)
        drive.tick(10.0)
        # Panel occluded from 11s: the fallback watcher goes TALKING at 12.5
        # and hopelessness clears -- no escalation however long the UI is up.
        for now in (11.0, 12.0, 13.0, 20.0, 30.0, 40.0):
            self.assertEqual(drive.tick(now, ready=False), WAIT)
        # The panel returning still ends the conversation the normal way.
        drive.tick(41.0)
        self.assertEqual(drive.tick(42.5), LEAVE)
        self.assertNotIn(ESCALATE, drive.actions)

    def test_a_failed_exit_route_escalates_as_complete(self) -> None:
        """The conversation finished but the walk-out would not build: the
        caller's reset IS the walk-out, and the flags say so."""
        drive = _visit(give_up_s=10.0)
        drive.enter()
        drive.locate((0.3, -1.6))
        drive.tick(9.0, mission_done=True)
        self.assertEqual(drive.talk(), LEAVE)
        drive.visit.abandon_exit()
        self.assertEqual(drive.tick(16.0), WAIT)       # clock starts
        self.assertEqual(drive.tick(25.9), WAIT)
        self.assertEqual(drive.tick(26.1), ESCALATE)
        self.assertTrue(drive.visit.exit_route_failed)
        self.assertTrue(drive.visit.conversation_over)
        self.assertIn("no route leads back", drive.visit.reason)

    def test_the_users_walk_out_still_beats_the_clock(self) -> None:
        """The exit watcher outranks the give-up: a blackout round-trip ends
        the visit even while the park is hopeless."""
        drive = _visit(LAYOUTS, locate_timeout_s=8.0, give_up_s=30.0)
        drive.enter()
        drive.locate((200.0, 200.0))
        drive.tick(12.0, position=(200.0, 200.0))      # parks, interior None
        drive.tick(13.0)
        self.assertEqual(drive.walk_out(t0=20.0), DONE)
        self.assertNotIn(ESCALATE, drive.actions)


class WalkOutTests(unittest.TestCase):
    def test_the_user_walking_out_at_any_moment_ends_the_visit(self) -> None:
        """The exit watcher runs in EVERY phase, which is the fallback that
        keeps every un-covered NPC and un-graphed building working."""
        cases = {
            # The entry blackout must be seen to END before the next one can
            # be the way out; the camera settle is longer than the watcher's,
            # so that has always happened by the time the bot presses a key.
            "while settling": lambda d: (d.tick(0.0, ready=False, black=True),
                                         d.tick(1.0, ready=False),
                                         d.tick(1.6, ready=False)),
            "after the camera": lambda d: d.enter(),
            "at the NPC": lambda d: (d.enter(), d.locate((0.3, -1.6)),
                                     d.tick(9.0, mission_done=True)),
            "mid walk-out": lambda d: (d.enter(), d.locate((0.3, -1.6)),
                                       d.tick(9.0, mission_done=True),
                                       d.talk()),
        }
        for name, setup in cases.items():
            with self.subTest(when=name):
                drive = _visit()
                setup(drive)
                self.assertEqual(drive.walk_out(t0=40.0), DONE)
                self.assertTrue(drive.visit.exited)
                # The camera is put back on every route out.
                self.assertIn(CAMERA_OUT, drive.actions)

    def test_abandoning_the_approach_parks_without_failing_the_visit(self) -> None:
        drive = _visit(LAYOUTS)
        drive.enter()
        self.assertEqual(drive.locate(LAYOUTS["indoor2"]), APPROACH)
        drive.visit.abandon_approach()
        self.assertEqual(drive.visit.phase, indoor_visit.AT_NPC)
        self.assertIsNone(drive.visit.interior)
        for now in range(12, 30):
            self.assertEqual(drive.tick(float(now)), WAIT)
        self.assertEqual(drive.walk_out(t0=40.0), DONE)

    def test_abandoning_the_exit_never_offers_it_again(self) -> None:
        drive = _visit()
        drive.enter()
        drive.locate((0.3, -1.6))
        drive.tick(9.0, mission_done=True)
        self.assertEqual(drive.talk(), LEAVE)
        drive.visit.abandon_exit()
        self.assertEqual(drive.visit.phase, indoor_visit.AT_NPC)
        for now, ready in ((20.0, True), (21.0, False), (23.0, False),
                           (25.0, True), (27.0, True)):
            self.assertEqual(drive.tick(now, ready=ready), WAIT)
        # But the user's own walk-out still finishes it.
        self.assertEqual(drive.walk_out(t0=40.0), DONE)

    def test_driving_is_only_true_while_a_mission_is_running(self) -> None:
        """The caller hands the tick back to the loop on exactly these ticks."""
        drive = _visit()
        self.assertFalse(drive.visit.driving)
        drive.enter()
        self.assertFalse(drive.visit.driving)
        drive.locate((0.3, -1.6))
        self.assertTrue(drive.visit.driving)          # walking to the counter
        drive.tick(9.0, mission_done=True)
        self.assertFalse(drive.visit.driving)         # parked at the NPC
        drive.talk()
        self.assertTrue(drive.visit.driving)          # walking back out
        drive.walk_out()
        self.assertFalse(drive.visit.driving)


if __name__ == "__main__":       # pragma: no cover
    unittest.main()


# ---------------------------------------------------------------------------
# Reading the NPC's screen instead of inferring it from the coordinate panel
# ---------------------------------------------------------------------------

class _Reading:
    """The duck-typed shape of an `indoor_ui.UiReading`."""

    def __init__(self, kind, point=(600, 150)):
        self.kind = kind
        self.dialogue = (
            type("D", (), {"click_point": point})()
            if kind == npc_interaction.UI_DIALOGUE else None
        )


NO_UI = _Reading(npc_interaction.UI_NONE)
BALLOON = _Reading(npc_interaction.UI_DIALOGUE)
PANEL = _Reading(npc_interaction.UI_TASK_PANEL)
COUNTER = _Reading(npc_interaction.UI_GAG_SHOP)


def _at_npc(**kwargs) -> _Visit:
    """A visit already parked at the NPC, ready to be talked at."""
    drive = _visit(**kwargs)
    drive.enter()
    drive.locate((0.3, -1.6))
    drive.tick(9.0, mission_done=True)
    assert drive.visit.phase == indoor_visit.AT_NPC
    drive.actions.clear()
    return drive


class NpcScreenTests(unittest.TestCase):
    """The half of the visit this bot used to hand to the user."""

    def test_a_dialogue_only_npc_finishes_the_visit(self) -> None:
        """The bug the whole feature exists for.

        A VISIT or DELIVER NPC only talks, and a speech balloon does not cover
        the coordinate readout -- ``dialogue_bubble_with_coord_bubble.png``
        shows both on screen at once.  So the old watcher never saw a UI open,
        never saw one close, and the bot stood at the NPC until a human walked
        it out.  Reading the balloon is what ends it now.
        """
        drive = _at_npc()
        for i in range(4):
            drive.tick(10.0 + i, reading=BALLOON)
        self.assertEqual(
            drive.actions.count(indoor_visit.ADVANCE_DIALOGUE), 4)
        self.assertEqual(drive.visit.click_point, (600, 150))
        # The NPC runs out of things to say and nothing replaces it.
        drive.tick(15.0, reading=NO_UI)
        self.assertEqual(drive.tick(19.0, reading=NO_UI), LEAVE)
        self.assertTrue(drive.visit.leaving)

    def test_a_hand_in_picks_the_card_then_clicks_through(self) -> None:
        """A COMPLETE task: the return panel first, the dialogue after it."""
        drive = _at_npc()
        drive.tick(10.0, reading=PANEL)
        drive.tick(11.0, reading=PANEL)
        self.assertEqual(
            drive.actions.count(indoor_visit.CHOOSE_TASK), 1,
            "the panel stays up for several ticks after Choose is clicked")
        drive.tick(13.0, reading=BALLOON)
        self.assertEqual(drive.actions[-1], indoor_visit.ADVANCE_DIALOGUE)
        drive.tick(14.0, reading=NO_UI)
        self.assertEqual(drive.tick(18.0, reading=NO_UI), LEAVE)

    def test_the_counter_is_bought_from_once(self) -> None:
        drive = _at_npc()
        for i in range(5):
            drive.tick(10.0 + i * 0.2, reading=COUNTER)
        self.assertEqual(drive.actions.count(indoor_visit.BUY_GAGS), 1)

    def test_the_coordinate_fallback_still_runs_for_an_unknown_screen(self) -> None:
        """An NPC whose screen `indoor_ui` cannot name loses nothing.

        This is exactly what the bot did before the reader existed, and it is
        still right when the reader recognises nothing: the readout going away
        and coming back is weak evidence, but it beats none.
        """
        drive = _at_npc()
        for offset in (0.0, 1.0, 2.0):
            drive.tick(10.0 + offset, ready=False, reading=NO_UI)
        drive.tick(13.0, reading=NO_UI)
        self.assertEqual(drive.tick(15.0, reading=NO_UI), LEAVE)

    def test_the_fallback_stands_aside_once_a_screen_is_recognised(self) -> None:
        """Otherwise the watcher ends a conversation the reader is working.

        A gag shop DOES cover the readout, so a bot running both would have the
        watcher call the visit over while the reader was still buying.
        """
        drive = _at_npc()
        drive.tick(10.0, reading=COUNTER)              # -> BUY_GAGS
        for offset in (1.0, 2.0, 3.0):
            drive.tick(10.0 + offset, ready=False, reading=COUNTER)
        drive.tick(14.0, ready=True, reading=COUNTER)
        self.assertEqual(drive.tick(16.0, ready=True, reading=COUNTER), WAIT)
        self.assertNotIn(LEAVE, drive.actions)

    def test_no_reading_at_all_behaves_exactly_as_before(self) -> None:
        """Every caller that does not pass a reading keeps the old machine."""
        drive = _at_npc()
        self.assertEqual(drive.talk(), LEAVE)

    def test_the_expectation_is_carried_for_the_caller_to_use(self) -> None:
        drive = _visit(expect_ui=npc_interaction.UI_TASK_PANEL)
        self.assertEqual(drive.visit.expect_ui, npc_interaction.UI_TASK_PANEL)

    def test_the_screen_is_only_worth_reading_at_the_npc(self) -> None:
        """The scan walks every white blob in the frame; keep it off the road."""
        drive = _visit()
        self.assertFalse(drive.visit.wants_ui)         # ENTERING
        drive.enter()
        self.assertFalse(drive.visit.wants_ui)         # CAMERA / LOCATING
        drive.locate((0.3, -1.6))
        self.assertFalse(drive.visit.wants_ui)         # APPROACHING
        drive.tick(9.0, mission_done=True)
        self.assertTrue(drive.visit.wants_ui)          # AT_NPC
        drive.tick(10.0, reading=BALLOON)
        drive.tick(11.0, reading=NO_UI)
        drive.tick(15.0, reading=NO_UI)                # -> LEAVE
        self.assertFalse(drive.visit.wants_ui)         # LEAVING

    def test_an_unreachable_npc_reads_nothing(self) -> None:
        """Parked on the doormat because the room could not be identified.

        The bot is not at the NPC, so a UI on screen is the user's doing and
        acting on it would be clicking over them.
        """
        drive = _visit(candidates={})
        drive.enter()
        drive.tick(3.0)
        drive.tick(20.0, position=(0.0, 0.0))          # locate times out
        self.assertIsNone(drive.visit.interior)
        self.assertFalse(drive.visit.wants_ui)
        self.assertEqual(drive.tick(21.0, reading=BALLOON), WAIT)


if __name__ == "__main__":
    unittest.main()


class ScriptedVisitAutoLeaveTests(unittest.TestCase):
    """An injected VISIT must leave on a CLOCK, never on a coordinate edge.

    The game was never told the toon owes this NPC anything, so no panel and
    no balloon ever open, so the F1 panel is never occluded and the
    coordinate come-and-go that ends a real conversation never happens.  A
    scripted visit that waits for one waits for ever.
    """

    def _at_npc(self, **kwargs):
        visit = indoor_visit.IndoorVisit(
            {"indoor0": (0.0, 0.0)}, outside_graph="sillystreet", **kwargs
        )
        visit.phase = indoor_visit.AT_NPC
        visit.interior = "indoor0"
        return visit

    def test_leaves_after_the_dwell_with_the_panel_never_occluded(self):
        visit = self._at_npc(auto_leave_s=2.0)
        # coords_ready stays True throughout: nothing ever covers the panel.
        self.assertEqual(
            visit.update(100.0, coords_ready=True, black_screen=False),
            indoor_visit.WAIT,
        )
        self.assertEqual(
            visit.update(101.0, coords_ready=True, black_screen=False),
            indoor_visit.WAIT,
        )
        self.assertEqual(
            visit.update(102.5, coords_ready=True, black_screen=False),
            indoor_visit.LEAVE,
        )
        self.assertEqual(visit.phase, indoor_visit.LEAVING)

    def test_without_the_option_it_still_waits(self):
        """A real visit does not leave on a clock -- it bumps the NPC again.

        ``max_npc_retries=0`` is the old park-and-wait exactly, which is what
        this case is about; :class:`NpcRetryTests` covers the bumps.
        """
        visit = self._at_npc(max_npc_retries=0)
        for step in range(8):
            self.assertEqual(
                visit.update(100.0 + step, coords_ready=True, black_screen=False),
                indoor_visit.WAIT,
            )
        self.assertEqual(visit.phase, indoor_visit.AT_NPC)

    def test_a_scripted_visit_is_never_hopeless(self):
        """The give-up clock must not escalate before the dwell expires."""
        visit = self._at_npc(auto_leave_s=30.0, give_up_s=1.0)
        for step in range(6):
            action = visit.update(100.0 + step, coords_ready=True, black_screen=False)
            self.assertEqual(action, indoor_visit.WAIT)
        self.assertNotEqual(visit.phase, indoor_visit.LEAVING)


# ---------------------------------------------------------------------------
# Bumping an NPC that answered with nothing (FM-80)
# ---------------------------------------------------------------------------

# Where the walk-in leg leaves the toon: on top of the counter/NPC, ~17.6
# units from the gag shop's recorded spawn (which IS its doormat).
NPC_SPOT = (0.3, 16.0)


class NpcRetryTests(unittest.TestCase):
    """A toon talks to an NPC by walking INTO it, so a silent one is bumped.

    An NPC already serving another player answers that bump with nothing at
    all: no balloon, no panel, no occluded readout.  Every signal this module
    has is absent, so the visit used to park with the approach mission's
    ``MISSION COMPLETE`` on the dashboard until the give-up clock spent a whole
    return-to-playground reset on it -- and, once that budget was gone, until a
    human noticed.
    """

    def _parked(self, **kwargs) -> _Visit:
        drive = _at_npc(**kwargs)
        # The first AT_NPC tick starts the patience clock; nothing else.
        self.assertEqual(drive.tick(10.0, position=NPC_SPOT), WAIT)
        return drive

    def test_a_silent_npc_is_bumped_again(self) -> None:
        drive = self._parked()
        self.assertEqual(drive.tick(14.9, position=NPC_SPOT), WAIT)
        # Five quiet seconds: reverse out of the NPC's collision...
        self.assertEqual(drive.tick(15.0, position=NPC_SPOT), BACK_OFF)
        self.assertTrue(drive.visit.backing_off)
        self.assertIn("backing off", drive.visit.describe())
        self.assertEqual(drive.tick(16.0, position=(0.3, 12.0)), BACK_OFF)
        # ...and 1.5s later walk straight back into it.
        self.assertEqual(drive.tick(16.6, position=(0.3, 11.0)), APPROACH)
        self.assertFalse(drive.visit.backing_off)
        self.assertEqual(drive.visit.phase, indoor_visit.APPROACHING)
        self.assertEqual(drive.visit.npc_retries, 1)
        self.assertIn("did not answer", drive.visit.reason)

    def test_each_arrival_gets_its_own_patience(self) -> None:
        """The re-approach is a fresh bump, not a continuation of the last."""
        drive = self._parked()
        drive.tick(15.0, position=NPC_SPOT)
        drive.tick(16.6, position=(0.3, 11.0))                 # -> APPROACH
        # Walking back in, then arriving: the clock restarts from there, so
        # the next bump is five seconds after THIS arrival.
        self.assertEqual(drive.tick(19.0), WAIT)
        self.assertEqual(drive.tick(20.0, mission_done=True), WAIT)
        self.assertEqual(drive.visit.phase, indoor_visit.AT_NPC)
        self.assertEqual(drive.tick(21.0, position=NPC_SPOT), WAIT)
        self.assertEqual(drive.tick(25.5, position=NPC_SPOT), WAIT)
        self.assertEqual(drive.tick(26.1, position=NPC_SPOT), BACK_OFF)

    def test_the_bumps_are_spent_before_anything_is_given_up_on(self) -> None:
        """The cheap answer first: three bumps cost seconds, the escalation
        costs a reset and the whole walk back."""
        drive = self._parked(give_up_s=10.0)
        now = 10.0
        for attempt in range(1, 4):
            now += 5.1
            self.assertEqual(drive.tick(now, position=NPC_SPOT), BACK_OFF)
            now += 1.6
            self.assertEqual(drive.tick(now, position=NPC_SPOT), APPROACH)
            self.assertEqual(drive.visit.npc_retries, attempt)
            now += 1.0
            drive.tick(now, mission_done=True)      # walked back in
            now += 0.5
            drive.tick(now, position=NPC_SPOT)      # patience clock restarts
        # Out of bumps: the give-up clock finally starts, and only now.
        self.assertNotIn(ESCALATE, drive.actions)
        # (the clock started on the last tick of the loop above, which is the
        # first one with no bump left to try)
        self.assertEqual(drive.tick(now + 1.0, position=NPC_SPOT), WAIT)
        self.assertEqual(drive.tick(now + 9.9, position=NPC_SPOT), WAIT)
        self.assertEqual(drive.tick(now + 10.1, position=NPC_SPOT), ESCALATE)
        self.assertIn("3 more bump(s)", drive.visit.reason)
        # And no fourth bump behind it.
        for offset in (12.0, 30.0, 60.0):
            self.assertEqual(drive.tick(now + offset, position=NPC_SPOT), WAIT)
        self.assertEqual(drive.actions.count(BACK_OFF), 3)

    def test_a_screen_appearing_ends_the_reverse_on_the_spot(self) -> None:
        """The NPC came free mid-reverse: stop walking backwards NOW rather
        than finish the 1.5s and have to walk in again."""
        drive = self._parked()
        self.assertEqual(drive.tick(15.0, position=NPC_SPOT), BACK_OFF)
        self.assertEqual(
            drive.tick(15.4, position=NPC_SPOT, reading=BALLOON),
            indoor_visit.ADVANCE_DIALOGUE,
        )
        self.assertFalse(drive.visit.backing_off)
        self.assertEqual(drive.visit.npc_retries, 0)
        self.assertEqual(drive.visit.phase, indoor_visit.AT_NPC)

    def test_an_occluded_panel_is_a_conversation_and_suspends_the_bumps(self):
        """The fallback watcher's channel counts too: an NPC screen this bot
        cannot NAME still covers the coordinate readout, and reversing out of
        one would abandon a conversation mid-line."""
        drive = self._parked()
        for now in (11.0, 12.0, 13.0, 15.5, 20.0, 40.0):
            self.assertEqual(drive.tick(now, ready=False, position=NPC_SPOT),
                             WAIT)
        self.assertEqual(drive.visit.npc_retries, 0)
        self.assertNotIn(BACK_OFF, drive.actions)

    def test_the_reverse_stops_short_of_the_doormat(self) -> None:
        """The exit door is ~19 units behind the NPC and the exit watcher runs
        in every phase -- so reversing through it would confirm a walk-out that
        never happened and ACK a task the toon never did."""
        drive = self._parked()
        self.assertEqual(drive.tick(15.0, position=NPC_SPOT), BACK_OFF)
        # A tick later the toon is on the doormat (the shop's own spawn).
        self.assertEqual(drive.tick(15.3, position=(0.3, 2.0)), APPROACH)
        self.assertEqual(drive.visit.npc_retries, 1)

    def test_the_reverse_stops_on_measured_displacement(self) -> None:
        """Backwards speed is not measured and a lagging client can cover more
        ground per second than any constant here assumes."""
        drive = self._parked()
        self.assertEqual(drive.tick(15.0, position=NPC_SPOT), BACK_OFF)
        self.assertEqual(drive.tick(15.3, position=(9.0, 16.0)), APPROACH)

    def test_an_unknown_pose_leaves_the_clock_to_do_it_alone(self) -> None:
        """Both distance bounds go quiet when the panel does; the clock is
        short enough to be safe on its own."""
        drive = self._parked()
        self.assertEqual(drive.tick(15.0, position=None), BACK_OFF)
        self.assertEqual(drive.tick(16.0, position=None), BACK_OFF)
        self.assertEqual(drive.tick(16.6, position=None), APPROACH)

    def test_a_visit_that_never_placed_the_interior_never_bumps(self) -> None:
        """There is nothing to walk back into: the toon is parked because the
        bot cannot drive here at all."""
        drive = _visit(LAYOUTS, locate_timeout_s=8.0)
        drive.enter()
        drive.locate((200.0, 200.0))
        drive.tick(12.0, position=(200.0, 200.0))
        self.assertIsNone(drive.visit.interior)
        for now in range(13, 60):
            self.assertEqual(drive.tick(float(now)), WAIT)

    def test_a_scripted_visit_never_bumps(self) -> None:
        """An injected VISIT is a navigation test and the game was never told
        the toon owes this NPC anything -- so no screen is EXPECTED, and the
        auto-leave clock is what ends it."""
        drive = _at_npc(auto_leave_s=6.0)
        for now in (10.0, 12.0, 14.0, 15.5):
            self.assertEqual(drive.tick(now, position=NPC_SPOT), WAIT)
        self.assertEqual(drive.tick(16.0, position=NPC_SPOT), LEAVE)
        self.assertNotIn(BACK_OFF, drive.actions)

    def test_switching_the_bumps_off_is_the_old_behaviour_exactly(self) -> None:
        drive = self._parked(max_npc_retries=0)
        for now in (15.0, 20.0, 60.0, 300.0):
            self.assertEqual(drive.tick(now, position=NPC_SPOT), WAIT)
        self.assertEqual(drive.visit.phase, indoor_visit.AT_NPC)
