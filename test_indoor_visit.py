"""Tests for the indoor half of a building visit (``indoor_visit``).

Pure state over an injected clock, so every case here is a hand-written tick
stream: no game, no cv2, no graphs.
"""

import unittest

import indoor_visit
from indoor_visit import (
    APPROACH,
    CAMERA_IN,
    CAMERA_OUT,
    DONE,
    LEAVE,
    WAIT,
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

    def test_a_single_candidate_is_taken_without_question(self) -> None:
        """A door that NAMES its interior has already answered.

        No coordinate read should be able to talk the bot out of it -- not even
        one that lands nowhere near the recorded spawn.
        """
        key, why = match_interior((900.0, -900.0), SHOP)
        self.assertEqual(key, "gagshop")
        self.assertIn("gagshop", why)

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
             mission_done=False) -> str:
        action = self.visit.update(
            now, coords_ready=ready, black_screen=black, position=position,
            mission_done=mission_done,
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
        drive = _visit(LAYOUTS, locate_timeout_s=8.0)
        drive.enter()
        drive.tick(3.0)
        for now in (4.0, 8.0, 10.0):
            self.assertEqual(drive.tick(now, ready=False), WAIT)
        self.assertEqual(drive.tick(12.0, ready=False), WAIT)
        self.assertEqual(drive.visit.phase, indoor_visit.AT_NPC)
        self.assertIn("never came back", drive.visit.reason)

    def test_a_parked_visit_never_reports_a_conversation(self) -> None:
        """With no interior there is no walk-out to trigger, so the panel
        watcher's edge would be a lie."""
        drive = _visit({})
        drive.enter()
        drive.locate((0.0, 0.0))
        for now, ready in ((12.0, False), (13.0, False), (14.0, False),
                           (16.0, True), (18.0, True), (20.0, True)):
            self.assertEqual(drive.tick(now, ready=ready), WAIT)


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
