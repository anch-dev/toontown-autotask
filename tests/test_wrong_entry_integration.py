"""The whole wrong-entrance chain, wired as ``main()`` wires it.

The unit tests cover the rule, the detector and the handler separately.  This
one covers the SEAM, because the two live bugs were both seam bugs: the rule
would have said "Pet Shop" all along, and nothing asked it -- a drive-through
leg's black screen went straight to ``_advance(via_transition=True)`` and the
runner planned the rest of the run in a zone the toon had never entered.

Every pose here is the real one out of the recording named in the test, and the
entrance tables are the real ``data/world`` ones.
"""

from __future__ import annotations

import unittest

from ttbot.mission import entry_check
from ttbot.mission.mission_contracts import HandlerResult, TickSnapshot
from ttbot.mission.navigate_mission import (
    AnyLabelTarget,
    CurrentArea,
    DoorTarget,
    Leg,
    Mission,
    MissionRunner,
    Observation,
)
from ttbot.recovery.door_recovery import DoorRecoveryHandler, WrongInteriorDetector
from ttbot.tasks import task_resolver


def entrances(zone):
    return task_resolver.world_entrances(zone)


def point(zone, name):
    for entrance in entrances(zone):
        if (entrance.name or "") == name:
            return entrance.point
    raise AssertionError(f"{name!r} is not an entrance of {zone}")


class WrongEntryChainTests(unittest.TestCase):
    """A visit to Loopy Lane: out of the playground, then into a door."""

    def setUp(self) -> None:
        if not entrances("ttc") or not entrances("loopylane"):
            self.skipTest("data/world is not extracted on this machine")
        self.detector = WrongInteriorDetector(entrances_fn=entrances)
        self.handler = DoorRecoveryHandler(
            crossing_fn=lambda: self.detector.last_crossing,
            dest_area_fn=lambda dest: (
                dest if dest in ("loopylane", "punchlineplace", "sillystreet")
                else None
            ),
        )
        mission = Mission(
            name="visit",
            legs=[
                Leg("ttc", AnyLabelTarget(("loopylane",)), drive_through=True),
                Leg("loopylane",
                    DoorTarget("Seltzer Bottles and Cans",
                               point=point("loopylane",
                                           "Seltzer Bottles and Cans")),
                    drive_through=True),
            ],
        )
        self.runner = MissionRunner(
            mission,
            detectors=[self.detector],
            handlers={MissionRunner.RECOVER_DOOR: self.handler},
        )

    # -- feeding the runner exactly as the live loop does -------------------

    def _tick(self, now, *, position=None, ready=False, black=False,
              target=None, heading=None):
        leg = self.runner.leg
        snapshot = TickSnapshot(
            now=now,
            state=self.runner.state,
            leg_index=self.runner.leg_index,
            leg_description=leg.description,
            position=position,
            heading=heading,
            coordinates_ready=ready,
            black_screen=black,
            area_graph=self.runner.current_area.graph_key,
            target_point=target,
            drive_through=leg.drive_through,
        )
        return self.runner.update(
            Observation(now=now, coordinates_ready=ready, black_screen=black),
            snapshot,
        )

    def _drive(self, now, position, target, *, ready=True):
        return self._tick(now, position=position, ready=ready, target=target)

    # -- the two live failures ---------------------------------------------

    def test_the_pet_shop_does_not_advance_the_tunnel_leg(self) -> None:
        # recordings/20260808-014904-flight. The toon walked into Toontown
        # Central's Pet Shop 1.6 units off its doormat and 70.7 units from the
        # Loopy Lane tunnel; the leg advanced anyway and CurrentArea moved to
        # loopylane, so everything after that planned in the wrong frame.
        tunnel = point("ttc", "loopylane")
        self._drive(0.0, (-100.0, 40.0), tunnel)
        self.assertEqual(self.runner.state, MissionRunner.DRIVING)
        self._drive(0.5, (-115.947, 68.729), tunnel)
        self._tick(0.6, black=True, target=tunnel)
        self.assertEqual(self.runner.state, MissionRunner.RECOVER_DOOR)
        self.assertEqual(self.runner.leg_index, 0, "the leg advanced anyway")
        self.assertEqual(self.runner.current_area.graph_key, "ttc")
        crossing = self.detector.last_crossing
        self.assertEqual(crossing.verdict, entry_check.WRONG)
        self.assertEqual(crossing.entrance.name, "Pet Shop")

    def test_a_real_tunnel_entry_is_untouched(self) -> None:
        tunnel = point("ttc", "loopylane")
        self._drive(0.0, (-140.0, 10.0), tunnel)
        self._drive(0.5, (-147.4, -0.9), tunnel)
        self._tick(0.6, black=True, target=tunnel)
        self.assertEqual(self.runner.state, MissionRunner.TRANSITION)
        self.assertEqual(self.runner.leg_index, 1)
        self.assertEqual(self.runner.current_area.graph_key, "loopylane")

    def test_a_neighbours_door_does_not_finish_the_visit(self) -> None:
        # recordings/20260808-015130-flight, twice: the mission's LAST leg, so
        # the black screen used to reach DONE and the visit walked to an NPC
        # in a building the card never named.
        self._enter_loopylane()
        door = point("loopylane", "Seltzer Bottles and Cans")
        self._drive(3.0, (-170.0, 60.0), door)
        self._drive(3.5, (-161.5, 67.0), door)
        self._tick(3.6, black=True, target=door)
        self.assertEqual(self.runner.state, MissionRunner.RECOVER_DOOR)
        self.assertNotEqual(self.runner.state, MissionRunner.DONE)
        self.assertIsNone(self.detector.last_crossing.entrance.name)

    def test_the_visit_s_own_door_still_completes_it(self) -> None:
        self._enter_loopylane()
        door = point("loopylane", "Seltzer Bottles and Cans")
        self._drive(3.0, (-145.0, 90.0), door)
        self._drive(3.5, (-137.0, 96.5), door)
        self._tick(3.6, black=True, target=door)
        self.assertEqual(self.runner.state, MissionRunner.DONE)

    def _enter_loopylane(self):
        tunnel = point("ttc", "loopylane")
        self._drive(0.0, (-140.0, 10.0), tunnel)
        self._drive(0.5, (-147.4, -0.9), tunnel)
        self._tick(0.6, black=True, target=tunnel)
        # Out of TRANSITION and driving the street leg.
        self._drive(2.5, (-580.0, -30.0), None)
        self.assertEqual(self.runner.state, MissionRunner.DRIVING)

    def _arrive(self, now, position, target):
        """A tick the follower reports ARRIVED on -> ENTERING_TUNNEL."""
        leg = self.runner.leg
        snapshot = TickSnapshot(
            now=now, state=self.runner.state, leg_index=self.runner.leg_index,
            leg_description=leg.description, position=position,
            coordinates_ready=True,
            area_graph=self.runner.current_area.graph_key,
            target_point=target, drive_through=leg.drive_through,
        )
        return self.runner.update(
            Observation(now=now, coordinates_ready=True, arrived=True), snapshot
        )

    # -- the state the live run actually crossed in -------------------------

    def test_a_wrong_door_reached_through_entering_tunnel_still_fires(self) -> None:
        # LIVE 2026-08-08: with the door-entry sequencer in the tree, EVERY door
        # crossing of a whole run went DRIVING -> ENTERING TUNNEL -> DONE, so a
        # check polled in DRIVING alone ran exactly zero times on a run full of
        # door entries. That state holds forward BLIND from a standoff several
        # units out, which is how a neighbour's mat gets crossed at.
        self._enter_loopylane()
        door = point("loopylane", "Seltzer Bottles and Cans")
        self._drive(3.0, (-140.0, 92.0), door)
        self._arrive(3.2, (-137.0, 96.5), door)
        self.assertEqual(self.runner.state, MissionRunner.ENTERING_TUNNEL)
        # ...and the blind hold carries it onto the neighbour's mat instead.
        self._drive(3.4, (-161.5, 67.0), door)
        self._tick(3.5, black=True, target=door)
        self.assertEqual(self.runner.state, MissionRunner.RECOVER_DOOR)
        self.assertEqual(self.detector.last_crossing.verdict, entry_check.WRONG)

    def test_arriving_at_its_own_door_through_entering_tunnel_is_expected(self) -> None:
        self._enter_loopylane()
        door = point("loopylane", "Seltzer Bottles and Cans")
        self._drive(3.0, (-140.0, 92.0), door)
        self._arrive(3.2, (-137.0, 96.5), door)
        self.assertEqual(self.runner.state, MissionRunner.ENTERING_TUNNEL)
        self._tick(3.3, black=True, target=door)
        self.assertEqual(self.runner.state, MissionRunner.DONE)
        self.assertEqual(self.detector.last_crossing.verdict,
                         entry_check.EXPECTED)

    # -- what the handler then does ----------------------------------------

    def test_a_wrong_door_is_identified_without_the_book(self) -> None:
        self.test_the_pet_shop_does_not_advance_the_tunnel_leg()
        # The interior draws and the panel reads again (its own frame).
        self._tick(1.0, position=(1.2, 0.9), ready=True, heading=90.0)
        self._tick(1.1, position=(1.2, 0.9), ready=True, heading=90.0)
        self.assertEqual(self.handler.zone_verdict, DoorRecoveryHandler.DOOR)
        self.assertEqual(self.runner.state, MissionRunner.RECOVER_DOOR)

    def test_a_wrong_tunnel_to_a_known_zone_replans_from_there(self) -> None:
        # Walking into the Punchline Place tunnel while driving to Loopy
        # Lane's. There is nothing to walk back out of, so the recovery is to
        # say where the toon IS.
        tunnel = point("ttc", "loopylane")
        self._drive(0.0, (-80.0, 80.0), tunnel)
        self._drive(0.5, (-46.5, 92.0), tunnel)
        self._tick(0.6, black=True, target=tunnel)
        self.assertEqual(self.runner.state, MissionRunner.RECOVER_DOOR)
        self.assertEqual(self.detector.last_crossing.dest_key, "punchlineplace")
        self._tick(1.0, position=(1.0, 1.0), ready=True, heading=90.0)
        self._tick(1.1, position=(1.0, 1.0), ready=True, heading=90.0)
        self.assertEqual(self.handler.zone_verdict, DoorRecoveryHandler.TUNNEL)
        self.assertEqual(self.runner.current_area.graph_key, "punchlineplace")
        self.assertEqual(self.runner.current_area.source,
                         CurrentArea.SOURCE_RESET)

    def _clip_the_speedway_tunnel(self) -> None:
        # Goofy Speedway: ttc has a tunnel to it, nothing routes there, and
        # FM-66 is what happens when the run does not notice.
        tunnel = point("ttc", "loopylane")
        self._drive(0.0, (20.0, 140.0), tunnel)
        self._drive(0.5, (32.1, 153.3), tunnel)
        self._tick(0.6, black=True, target=tunnel)
        self.assertEqual(self.runner.state, MissionRunner.RECOVER_DOOR)

    def test_a_wrong_tunnel_to_an_unknown_zone_is_walked_back_through(self) -> None:
        # Reporting the name spends the FM-66 escape, and Back to Playground
        # cannot leave a neighbourhood -- so the recovery is the 180 the
        # tunnel mouth is standing right behind.
        self._clip_the_speedway_tunnel()
        self._tick(1.0, position=(1.0, 1.0), ready=True, heading=90.0)
        self._tick(1.1, position=(1.0, 1.0), ready=True, heading=90.0)
        self.assertEqual(self.handler._phase, DoorRecoveryHandler.TURN_180)
        self.assertEqual(self.handler.zone_verdict,
                         DoorRecoveryHandler.TUNNEL)
        # The area is left exactly where the runner had it: the toon is
        # walking back into the zone it was already planning in.
        self.assertEqual(self.runner.current_area.graph_key, "ttc")
        # Turn, walk, cross, land back on the street.
        self._tick(1.6, position=(1.0, 1.0), ready=True, heading=270.0)
        self.assertEqual(self.handler._phase, DoorRecoveryHandler.WALK_OUT)
        self._tick(2.0, black=True)
        self._tick(2.5, position=(30.0, 150.0), ready=True, heading=270.0)
        self.assertEqual(self.runner.state, MissionRunner.ACQUIRING)
        self.assertEqual(self.runner.current_area.graph_key, "ttc")

    def test_a_retreat_that_cannot_turn_still_reports_no_graph(self) -> None:
        # The stand-down is still the end of the road: the loop's
        # workable-area gate needs a NAME with no key to act on.
        self.handler.turn_timeout_s = 1.0
        self._clip_the_speedway_tunnel()
        self._tick(1.0, position=(1.0, 1.0), ready=True, heading=90.0)
        self._tick(1.1, position=(1.0, 1.0), ready=True, heading=90.0)
        self._tick(3.0, position=(1.0, 1.0), ready=True, heading=90.0)
        self.assertIsNone(self.runner.current_area.graph_key)
        self.assertEqual(self.runner.current_area.name, "Goofy Speedway")


class NoWorldTests(unittest.TestCase):
    """A zone nothing extracted behaves exactly as it did before."""

    def test_an_unextracted_zone_advances_the_tunnel_leg(self) -> None:
        detector = WrongInteriorDetector(entrances_fn=lambda area: None)
        mission = Mission(
            name="visit",
            legs=[Leg("nowhere", AnyLabelTarget(("elsewhere",)),
                      drive_through=True),
                  Leg("elsewhere", AnyLabelTarget(("home",)))],
        )
        runner = MissionRunner(
            mission,
            detectors=[detector],
            handlers={MissionRunner.RECOVER_DOOR: DoorRecoveryHandler()},
        )

        def tick(now, **kw):
            leg = runner.leg
            snap = TickSnapshot(
                now=now, state=runner.state, leg_index=runner.leg_index,
                leg_description=leg.description,
                area_graph=runner.current_area.graph_key,
                drive_through=leg.drive_through, **kw,
            )
            runner.update(
                Observation(now=now,
                            coordinates_ready=kw.get("coordinates_ready", False),
                            black_screen=kw.get("black_screen", False)),
                snap,
            )

        tick(0.0, position=(1.0, 1.0), coordinates_ready=True)
        tick(0.5, black_screen=True)
        self.assertEqual(runner.state, MissionRunner.TRANSITION)
        self.assertEqual(runner.leg_index, 1)


if __name__ == "__main__":
    unittest.main()
