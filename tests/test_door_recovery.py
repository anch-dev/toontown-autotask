"""Tests for wrong-door recovery (door_recovery.py).

Covers the detector's edge/leg gating and the handler's phase machine,
timeouts, and wrap-aware 180 math -- all with synthetic snapshots, no game
and no GPU.
"""

from __future__ import annotations

import unittest

from ttbot.mission.mission_contracts import (
    ACQUIRING,
    DRIVING,
    ENTERING_TUNNEL,
    AnomalyKind,
    HandlerResult,
    TickSnapshot,
)
from ttbot.mission import entry_check
from ttbot.recovery.door_recovery import DoorRecoveryHandler, WrongInteriorDetector


def snap(
    *,
    state: str = DRIVING,
    leg_index: int = 0,
    leg_description: str = "loopylane -> waypoint beside ttc-tunnel",
    now: float = 0.0,
    heading: float | None = None,
    position=None,
    coordinates_ready: bool = False,
    dead_reckoned: bool = False,
    black_screen: bool = False,
    area_graph: str | None = None,
    target_point=None,
    drive_through: bool = False,
) -> TickSnapshot:
    return TickSnapshot(
        now=now,
        state=state,
        leg_index=leg_index,
        leg_description=leg_description,
        frame=None,
        position=position,
        heading=heading,
        coordinates_ready=coordinates_ready,
        dead_reckoned=dead_reckoned,
        black_screen=black_screen,
        area_graph=area_graph,
        target_point=target_point,
        drive_through=drive_through,
    )


# A tiny street: two doors 40 units apart and a tunnel off to one side.
TTC_LIKE = [
    entry_check.Entrance(entry_check.DOOR, "gag shop", (0.0, 0.0),
                         name="Gag Shop"),
    entry_check.Entrance(entry_check.DOOR, "pet shop", (40.0, 0.0),
                         name="Pet Shop"),
    entry_check.Entrance(entry_check.TUNNEL, "->loopylane", (0.0, 80.0),
                         name="loopylane", dest_key="loopylane"),
    entry_check.Entrance(entry_check.TUNNEL, "->gs_8000", (80.0, 80.0),
                         name="Goofy Speedway", dest_key="gs_8000"),
]


def street_detector(**kw):
    return WrongInteriorDetector(entrances_fn=lambda area: TTC_LIKE, **kw)


class WrongInteriorDetectorTests(unittest.TestCase):
    def test_transition_while_driving_fires(self) -> None:
        det = WrongInteriorDetector(drive_through_legs=set())
        self.assertIsNone(det.check(snap(black_screen=False, now=0.0)))
        event = det.check(snap(black_screen=True, now=0.1))
        self.assertIsNotNone(event)
        self.assertEqual(event.kind, AnomalyKind.WRONG_INTERIOR)

    def test_last_heading_carried_into_event(self) -> None:
        det = WrongInteriorDetector(drive_through_legs=set())
        det.check(snap(black_screen=False, heading=42.0, now=0.0))
        event = det.check(snap(black_screen=True, now=0.1))
        self.assertEqual(event.data["entry_heading"], 42.0)
        self.assertEqual(event.data["leg_index"], 0)

    def test_drive_through_leg_does_not_fire(self) -> None:
        # Leg 0 is a tunnel leg: its black screen is the expected transition.
        det = WrongInteriorDetector(drive_through_legs={0})
        det.check(snap(black_screen=False, now=0.0))
        self.assertIsNone(det.check(snap(black_screen=True, now=0.1)))

    def test_drive_through_detected_from_description(self) -> None:
        det = WrongInteriorDetector()  # no explicit set -> sniff description
        desc = "ttc -> loopylane (drive through)"
        det.check(snap(black_screen=False, leg_description=desc, now=0.0))
        self.assertIsNone(
            det.check(snap(black_screen=True, leg_description=desc, now=0.1))
        )

    def test_no_double_fire_while_black_persists(self) -> None:
        det = WrongInteriorDetector(drive_through_legs=set())
        det.check(snap(black_screen=False, now=0.0))
        first = det.check(snap(black_screen=True, now=0.1))
        self.assertIsNotNone(first)
        # Same black screen on subsequent ticks: no fresh event.
        self.assertIsNone(det.check(snap(black_screen=True, now=0.2)))
        self.assertIsNone(det.check(snap(black_screen=True, now=0.3)))

    def test_entering_tunnel_expects_a_crossing_whatever_the_leg_says(self) -> None:
        # ENTERING_TUNNEL is reached only by ARRIVING at a drive-through leg's
        # own target, so a crossing there is expected by construction. With no
        # entrance table there is nothing to judge it against and the answer
        # must be silence -- NOT the "a waypoint leg's black screen is always
        # wrong" branch, which would fire on every legitimate tunnel entry.
        det = WrongInteriorDetector(drive_through_legs=set())
        self.assertIsNone(
            det.check(snap(state=ENTERING_TUNNEL, black_screen=True, now=0.1))
        )
        self.assertEqual(det.last_crossing.verdict, entry_check.UNKNOWN)

    def test_it_is_not_polled_outside_its_two_states(self) -> None:
        det = WrongInteriorDetector(drive_through_legs=set())
        self.assertEqual(det.POLL_STATES, (DRIVING, ENTERING_TUNNEL))
        self.assertIsNone(
            det.check(snap(state=ACQUIRING, black_screen=True, now=0.1))
        )

    def test_re_edge_after_recovery_returns_to_driving(self) -> None:
        det = WrongInteriorDetector(drive_through_legs=set())
        det.check(snap(black_screen=False, now=0.0))
        self.assertIsNotNone(det.check(snap(black_screen=True, now=0.1)))
        # Runner leaves DRIVING; when it returns the screen is clear again.
        self.assertIsNone(det.check(snap(black_screen=False, now=5.0)))
        # A brand new wrong-door teleport later fires again.
        self.assertIsNotNone(det.check(snap(black_screen=True, now=5.1)))


class GeometricDetectorTests(unittest.TestCase):
    """With an entrance table, WHICH entrance -- not which leg -- decides.

    The measured claim behind these: over every zone crossing in
    ``recordings/`` with an identifiable target (339), the rule reports 324
    EXPECTED, 10 UNKNOWN and 5 WRONG, and all five WRONG are real mistakes.
    """

    def _drive_to(self, det, *, at, target, drive_through=True, area="ttc"):
        """One clean tick at ``at``, then the tick the screen goes black."""
        det.check(snap(position=at, coordinates_ready=True, area_graph=area,
                       target_point=target, drive_through=drive_through))
        return det.check(snap(black_screen=True, now=0.1, area_graph=area,
                              target_point=target,
                              drive_through=drive_through))

    def test_the_leg_s_own_tunnel_is_not_an_anomaly(self) -> None:
        det = street_detector()
        self.assertIsNone(
            self._drive_to(det, at=(1.0, 79.0), target=(0.0, 80.0))
        )
        self.assertEqual(det.last_crossing.verdict, entry_check.EXPECTED)

    def test_a_shop_clipped_on_the_way_to_a_tunnel_fires(self) -> None:
        # The live Pet Shop case: a drive-through leg used to be exempt from
        # this detector entirely, so the FSM advanced the leg into a zone the
        # toon was never in.
        det = street_detector()
        event = self._drive_to(det, at=(39.0, 1.0), target=(0.0, 80.0))
        self.assertIsNotNone(event)
        self.assertEqual(event.kind, AnomalyKind.WRONG_INTERIOR)
        self.assertEqual(event.data["entrance_kind"], "door")
        self.assertEqual(event.data["entrance_name"], "Pet Shop")
        self.assertIsNone(event.data["dest_key"])

    def test_a_tunnel_walked_into_by_accident_names_its_destination(self) -> None:
        det = street_detector()
        event = self._drive_to(det, at=(79.0, 79.0), target=(0.0, 0.0))
        self.assertIsNotNone(event)
        self.assertEqual(event.data["entrance_kind"], "tunnel")
        self.assertEqual(event.data["dest_key"], "gs_8000")

    def test_a_neighbours_door_on_a_visit_fires(self) -> None:
        det = street_detector()
        event = self._drive_to(det, at=(39.0, 0.0), target=(0.0, 0.0))
        self.assertIsNotNone(event)
        self.assertEqual(event.data["entrance_name"], "Pet Shop")

    def test_a_stale_pose_names_nothing_and_stays_silent(self) -> None:
        det = street_detector()
        self.assertIsNone(
            self._drive_to(det, at=(500.0, 500.0), target=(0.0, 80.0))
        )
        self.assertEqual(det.last_crossing.verdict, entry_check.UNKNOWN)

    def test_a_dead_reckoned_pose_is_never_the_reference(self) -> None:
        # The bridge had walked the estimate 6 units past the doormat by the
        # time the screen went black on both live mistakes. Only the screen's
        # own reading may name a crossing.
        det = street_detector()
        det.check(snap(position=(1.0, 1.0), coordinates_ready=True,
                       area_graph="ttc", target_point=(0.0, 0.0),
                       drive_through=True))
        det.check(snap(position=(39.0, 0.0), coordinates_ready=True,
                       dead_reckoned=True, area_graph="ttc",
                       target_point=(0.0, 0.0), drive_through=True))
        self.assertIsNone(
            det.check(snap(black_screen=True, now=0.2, area_graph="ttc",
                           target_point=(0.0, 0.0), drive_through=True))
        )

    def test_a_pose_from_another_zone_is_not_used(self) -> None:
        det = street_detector()
        det.check(snap(position=(39.0, 0.0), coordinates_ready=True,
                       area_graph="loopylane", target_point=(0.0, 0.0),
                       drive_through=True))
        self.assertIsNone(
            det.check(snap(black_screen=True, now=0.1, area_graph="ttc",
                           target_point=(0.0, 0.0), drive_through=True))
        )

    def test_a_waypoint_leg_still_fires_on_any_crossing(self) -> None:
        det = street_detector()
        event = self._drive_to(det, at=(1.0, 79.0), target=(0.0, 80.0),
                               drive_through=False)
        self.assertIsNotNone(event)

    def test_the_blunder_callback_reports_the_entrance(self) -> None:
        seen = []
        det = street_detector(on_wrong=lambda area, c: seen.append((area, c)))
        self._drive_to(det, at=(39.0, 1.0), target=(0.0, 80.0))
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][0], "ttc")
        self.assertEqual(seen[0][1].entrance.name, "Pet Shop")

    def test_a_raising_callback_cannot_lose_the_anomaly(self) -> None:
        def boom(area, crossing):
            raise RuntimeError("nope")

        det = street_detector(on_wrong=boom)
        self.assertIsNotNone(
            self._drive_to(det, at=(39.0, 1.0), target=(0.0, 80.0))
        )

    def test_a_raising_table_falls_back_to_the_old_leg_rule(self) -> None:
        def boom(area):
            raise RuntimeError("no world")

        det = WrongInteriorDetector(entrances_fn=boom)
        self.assertIsNone(
            self._drive_to(det, at=(39.0, 1.0), target=(0.0, 80.0))
        )
        self.assertIsNotNone(
            self._drive_to(det, at=(39.0, 1.0), target=(0.0, 80.0),
                           drive_through=False)
        )


class DoorRecoveryHandlerTests(unittest.TestCase):
    def _handler(self, **kw) -> DoorRecoveryHandler:
        h = DoorRecoveryHandler(**kw)
        h.enter(snap(now=0.0))
        return h

    def test_full_walkthrough(self) -> None:
        h = self._handler()
        # WAIT_INTERIOR: still black (loading) -> busy, keys released.
        r = h.step(snap(black_screen=True, now=0.1))
        self.assertEqual(r.status, HandlerResult.BUSY)
        self.assertTrue(r.release_keys)
        self.assertIsNone(r.command)
        # Interior becomes readable -> capture entry heading (100), go TURN_180.
        r = h.step(snap(coordinates_ready=True, heading=100.0, now=0.5))
        self.assertEqual(r.status, HandlerResult.BUSY)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)
        self.assertEqual(h._entry_heading, 100.0)
        # TURN_180: target is 280; still far -> a turn command (no forward).
        r = h.step(snap(coordinates_ready=True, heading=100.0, now=0.6))
        self.assertIsNotNone(r.command)
        self.assertFalse(r.command.forward)
        self.assertTrue(r.command.left or r.command.right)
        # Reached ~280 within tolerance -> advance to WALK_OUT.
        r = h.step(snap(coordinates_ready=True, heading=280.0, now=1.0))
        self.assertEqual(h._phase, DoorRecoveryHandler.WALK_OUT)
        # WALK_OUT: hold forward while the street is still visible.
        r = h.step(snap(coordinates_ready=True, heading=280.0, now=1.1))
        self.assertIsNotNone(r.command)
        self.assertTrue(r.command.forward)
        self.assertFalse(r.release_keys)
        # A new black screen begins -> exiting through the door -> WAIT_STREET.
        r = h.step(snap(black_screen=True, now=1.5))
        self.assertEqual(h._phase, DoorRecoveryHandler.WAIT_STREET)
        # Still loading.
        r = h.step(snap(black_screen=True, now=1.6))
        self.assertEqual(r.status, HandlerResult.BUSY)
        # Street loads -> done(): the runner resumes the leg via ACQUIRING.
        r = h.step(snap(coordinates_ready=True, heading=10.0, now=2.0))
        self.assertEqual(r.status, HandlerResult.DONE)

    def test_turn_direction_consistent_with_left_positive(self) -> None:
        h = self._handler()
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5))  # -> TURN
        # entry 100 -> target 280. From heading 90, signed error to 280 is
        # +190 wrapped to -170 (turn right). Just assert a definite direction.
        r = h.step(snap(coordinates_ready=True, heading=90.0, now=0.6))
        self.assertTrue(r.command.left ^ r.command.right)

    def test_wraparound_entry_350_targets_170(self) -> None:
        h = self._handler()
        h.step(snap(coordinates_ready=True, heading=350.0, now=0.5))  # -> TURN
        self.assertEqual(h._entry_heading, 350.0)
        self.assertAlmostEqual(h._target_heading(), 170.0)
        # Not yet aligned at 350.
        r = h.step(snap(coordinates_ready=True, heading=350.0, now=0.6))
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)
        self.assertIsNotNone(r.command)
        # Within tolerance of 170 -> aligned, advance.
        r = h.step(snap(coordinates_ready=True, heading=185.0, now=0.7))
        self.assertEqual(h._phase, DoorRecoveryHandler.WALK_OUT)

    def test_turn_continues_when_heading_lost(self) -> None:
        h = self._handler(turn_timeout_s=100.0)
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5))  # -> TURN
        h.step(snap(coordinates_ready=True, heading=110.0, now=0.6))  # sets dir
        # Heading momentarily lost: keep rotating, still a turn command.
        r = h.step(snap(coordinates_ready=False, heading=None, now=0.7))
        self.assertIsNotNone(r.command)
        self.assertFalse(r.command.forward)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)

    def test_a_reckoned_pose_is_not_a_tunnels_entry_heading(self) -> None:
        # The bridge integrates the keys the bot was holding on the OTHER side
        # of the crossing: live 2026-08-08 that was heading 137 in Punchline
        # Place for a toon actually facing 97 in dd_1100, and the 180 would
        # have been measured off it.
        crossing = entry_check.Crossing(entry_check.WRONG, TTC_LIKE[3], "-")
        h = self._handler(crossing_fn=lambda: crossing,
                          dest_area_fn=lambda dest: None)
        r = h.step(snap(coordinates_ready=True, dead_reckoned=True,
                        heading=137.0, now=0.5))
        self.assertEqual(r.status, HandlerResult.BUSY)
        self.assertEqual(h._phase, DoorRecoveryHandler.WAIT_INTERIOR)
        self.assertIsNone(h._entry_heading)
        # The panel reads for real a moment later -> that is the reference.
        h.step(snap(coordinates_ready=True, heading=97.0, now=0.9))
        self.assertEqual(h._entry_heading, 97.0)

    def test_a_door_proceeds_on_a_bridged_heading(self) -> None:
        # A DOOR does not wait, and the reason is that the heading is not what
        # resolves one: `task_executor` takes a confirmed wrong door over and
        # drives a graphed walk to the NPC, and its takeover waits on
        # `zone_verdict`, published on the far side of this gate. Demanding a
        # real read starves that recovery -- live 2026-08-08, `coord-lock 0%`
        # for the whole phase and then a Back to Playground, twice. FM-86.
        crossing = entry_check.Crossing(entry_check.WRONG, TTC_LIKE[1], "-")
        h = self._handler(crossing_fn=lambda: crossing)
        h.step(snap(coordinates_ready=True, dead_reckoned=True,
                    heading=2.5, now=0.5))
        self.assertEqual(h._entry_heading, 2.5)
        self.assertEqual(h._phase, DoorRecoveryHandler.IDENTIFY)
        # ...and IDENTIFY publishes the verdict the executor is waiting on,
        # which is the whole reason a door may not sit in WAIT_INTERIOR.
        h.step(snap(coordinates_ready=True, dead_reckoned=True,
                    heading=2.5, now=0.6))
        self.assertEqual(h.zone_verdict, DoorRecoveryHandler.DOOR)

    def test_an_unnamed_crossing_proceeds_as_well(self) -> None:
        # No table, no verdict: behave exactly as before any of this existed.
        h = self._handler()
        h.step(snap(coordinates_ready=True, dead_reckoned=True,
                    heading=2.5, now=0.5))
        self.assertEqual(h._entry_heading, 2.5)

    def test_a_tunnel_whose_panel_never_reads_reports_rather_than_escalates(
            self) -> None:
        # A tunnel needs no coordinate read to say where the toon is -- the
        # table already did -- so escalating here would spend a book reset on
        # a known answer, across a boundary that reset cannot cross.
        crossing = entry_check.Crossing(entry_check.WRONG, TTC_LIKE[3], "-")
        h = self._handler(crossing_fn=lambda: crossing,
                          dest_area_fn=lambda dest: None,
                          interior_timeout_s=5.0)
        r = h.step(snap(black_screen=True, now=6.0))
        self.assertEqual(r.status, HandlerResult.DONE)
        self.assertIsNone(r.reset_graph)
        self.assertEqual(r.reset_area, "Goofy Speedway")

    def test_a_workable_tunnel_whose_panel_never_reads_reports_the_key(
            self) -> None:
        crossing = entry_check.Crossing(entry_check.WRONG, TTC_LIKE[2], "-")
        h = self._handler(crossing_fn=lambda: crossing,
                          dest_area_fn=lambda dest: dest,
                          interior_timeout_s=5.0)
        r = h.step(snap(black_screen=True, now=6.0))
        self.assertEqual(r.status, HandlerResult.DONE)
        self.assertEqual(r.reset_graph, "loopylane")

    def test_a_door_whose_interior_never_reads_still_escalates(self) -> None:
        crossing = entry_check.Crossing(entry_check.WRONG, TTC_LIKE[1], "-")
        h = self._handler(crossing_fn=lambda: crossing,
                          interior_timeout_s=5.0)
        r = h.step(snap(black_screen=True, now=6.0))
        self.assertEqual(r.status, HandlerResult.ESCALATE)

    def test_interior_timeout_escalates(self) -> None:
        h = self._handler(interior_timeout_s=5.0)
        r = h.step(snap(black_screen=True, now=3.0))
        self.assertEqual(r.status, HandlerResult.BUSY)
        r = h.step(snap(black_screen=True, now=6.0))
        self.assertEqual(r.status, HandlerResult.ESCALATE)

    def test_turn_timeout_escalates(self) -> None:
        h = self._handler(turn_timeout_s=4.0)
        h.step(snap(coordinates_ready=True, heading=0.0, now=0.5))  # -> TURN
        # Never reaches 180; time runs out.
        r = h.step(snap(coordinates_ready=True, heading=0.0, now=5.0))
        self.assertEqual(r.status, HandlerResult.ESCALATE)

    def test_walk_out_timeout_retries_then_escalates(self) -> None:
        h = self._handler(walk_timeout_s=3.0, max_walk_retries=1)
        # Drive to WALK_OUT.
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5))
        h.step(snap(coordinates_ready=True, heading=280.0, now=0.6))
        self.assertEqual(h._phase, DoorRecoveryHandler.WALK_OUT)
        # First timeout -> re-aim (back to TURN_180), does not escalate.
        r = h.step(snap(coordinates_ready=True, heading=280.0, now=4.0))
        self.assertEqual(r.status, HandlerResult.BUSY)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)
        self.assertEqual(h._walk_attempts, 1)
        # Re-aim completes immediately (already aligned) -> WALK_OUT again.
        r = h.step(snap(coordinates_ready=True, heading=280.0, now=4.1))
        self.assertEqual(h._phase, DoorRecoveryHandler.WALK_OUT)
        # Second timeout -> no retries left -> escalate.
        r = h.step(snap(coordinates_ready=True, heading=280.0, now=8.0))
        self.assertEqual(r.status, HandlerResult.ESCALATE)

    def test_street_timeout_escalates(self) -> None:
        h = self._handler(street_timeout_s=4.0)
        # Reach WAIT_STREET.
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5))
        h.step(snap(coordinates_ready=True, heading=280.0, now=0.6))
        h.step(snap(black_screen=True, now=0.7))
        self.assertEqual(h._phase, DoorRecoveryHandler.WAIT_STREET)
        # Street never loads.
        r = h.step(snap(black_screen=True, now=5.0))
        self.assertEqual(r.status, HandlerResult.ESCALATE)

    def test_enter_resets_phase_between_recoveries(self) -> None:
        h = self._handler()
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5))
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)
        # A fresh recovery re-enters cleanly.
        h.enter(snap(now=10.0))
        self.assertEqual(h._phase, DoorRecoveryHandler.WAIT_INTERIOR)
        self.assertIsNone(h._entry_heading)
        self.assertEqual(h._walk_attempts, 0)


class _Reading:
    """A duck-typed LocationReading (the handler only reads two attributes)."""

    def __init__(self, where: str) -> None:
        self.where = where


class _Identifier:
    """A scripted stand-in for BookResetMachine(read_only=True).

    ``script`` is what each ``advance()`` returns; the last entry repeats.
    """

    def __init__(self, *script, landing=None):
        self.script = list(script) or ["DONE"]
        self.calls = 0
        self.result = type("R", (), {"landing": landing})()

    def advance(self):
        status = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return status


class IdentifyTheZoneTests(unittest.TestCase):
    """A black screen is a door AND a tunnel; the book is what tells them apart.

    The asymmetry under test is the whole design: only a positive reading of a
    DIFFERENT zone may redirect the recovery.  Every way of failing to get an
    answer falls through to the 180-and-walk-out this handler has always done,
    because walking back out of a door the toon really did come through costs
    three seconds and abandoning a real door recovery costs the leg.
    """

    def _handler(self, identifier, key, **kwargs):
        return DoorRecoveryHandler(
            identify_fn=lambda: identifier,
            area_key_fn=lambda reading: key,
            **kwargs,
        )

    def _to_identify(self, handler, now=0.5):
        result = handler.step(
            snap(coordinates_ready=True, heading=100.0, now=now,
                 area_graph="loopylane"))
        self.assertEqual(handler._phase, DoorRecoveryHandler.IDENTIFY)
        self.assertEqual(result.status, HandlerResult.BUSY)
        return result

    def test_same_zone_is_a_door_and_walks_out(self) -> None:
        ident = _Identifier("DONE", landing=_Reading("Toontown Central / Loopy Lane"))
        h = self._handler(ident, "loopylane")
        self._to_identify(h)
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                             area_graph="loopylane"))
        self.assertEqual(result.status, HandlerResult.BUSY)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)

    def test_a_different_zone_is_a_tunnel_and_recovers_elsewhere(self) -> None:
        # "Recovered, but somewhere else": the runner records the area and
        # ACQUIRING replans from it, instead of the handler walking 180 out of
        # a tunnel mouth and eventually spending a whole book reset on it.
        ident = _Identifier("DONE", landing=_Reading("Toontown Central / Silly Street"))
        h = self._handler(ident, "sillystreet")
        self._to_identify(h)
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                             area_graph="loopylane"))
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertEqual(result.reset_graph, "sillystreet")
        self.assertEqual(result.reset_area, "Toontown Central / Silly Street")

    def test_an_ungraphed_zone_is_reported_too(self) -> None:
        # No graph key is the same news and worse: the name still travels, and
        # the loop's workable-area gate is what answers it.
        ident = _Identifier("DONE", landing=_Reading("Donald's Dock / Barnacle Boulevard"))
        h = self._handler(ident, None)
        self._to_identify(h)
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                             area_graph="loopylane"))
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertIsNone(result.reset_graph)
        self.assertEqual(result.reset_area, "Donald's Dock / Barnacle Boulevard")

    def test_busy_and_defer_both_wait_without_leaking_out(self) -> None:
        # A DEFER must not propagate: the runner would hand the tick back to a
        # DRIVING state, which would drive the toon further into wherever it is.
        ident = _Identifier("BUSY", "DEFER", "DONE",
                            landing=_Reading("Toontown Central / Loopy Lane"))
        h = self._handler(ident, "loopylane")
        self._to_identify(h)
        for now in (0.6, 0.7):
            result = h.step(snap(coordinates_ready=True, heading=100.0, now=now,
                                 area_graph="loopylane"))
            self.assertEqual(result.status, HandlerResult.BUSY)
            self.assertEqual(h._phase, DoorRecoveryHandler.IDENTIFY)
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.8,
                    area_graph="loopylane"))
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)

    def test_an_unreadable_page_falls_back_to_walking_out(self) -> None:
        ident = _Identifier("DONE", landing=None)
        h = self._handler(ident, "sillystreet")
        self._to_identify(h)
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                             area_graph="loopylane"))
        self.assertEqual(result.status, HandlerResult.BUSY)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)

    def test_a_book_that_never_opens_falls_back_to_walking_out(self) -> None:
        ident = _Identifier("BUSY", landing=None)
        h = self._handler(ident, "sillystreet", identify_timeout_s=5.0)
        self._to_identify(h)
        h.step(snap(coordinates_ready=True, heading=100.0, now=1.0,
                    area_graph="loopylane"))
        self.assertEqual(h._phase, DoorRecoveryHandler.IDENTIFY)
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=99.0,
                             area_graph="loopylane"))
        self.assertEqual(result.status, HandlerResult.BUSY)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)

    def test_a_reader_that_raises_falls_back_to_walking_out(self) -> None:
        def boom():
            raise RuntimeError("no capture")

        h = DoorRecoveryHandler(identify_fn=boom, area_key_fn=lambda r: "x")
        h.enter(snap(now=0.0))
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5,
                    area_graph="loopylane"))
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                             area_graph="loopylane"))
        self.assertEqual(result.status, HandlerResult.BUSY)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)

    def test_no_reader_wired_skips_identify_entirely(self) -> None:
        # The pre-2026-08-07 behaviour, which every existing test here asserts.
        h = DoorRecoveryHandler()
        h.enter(snap(now=0.0))
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5))
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)

    def test_the_entry_heading_is_captured_before_the_book_goes_up(self) -> None:
        # The 180 is measured from it, and the toon must not have moved in
        # between -- which is why IDENTIFY releases the keys and stands still.
        ident = _Identifier("BUSY", landing=None)
        h = self._handler(ident, "loopylane")
        self._to_identify(h)
        self.assertEqual(h._entry_heading, 100.0)
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                             area_graph="loopylane"))
        self.assertTrue(result.release_keys)
        self.assertIsNone(result.command)

    def test_the_verdict_is_published_for_the_executor(self) -> None:
        # Nobody may commit to a wrong-door VISIT before the book has said
        # whether this is even a door.
        ident = _Identifier("BUSY", landing=None)
        h = self._handler(ident, "loopylane")
        self.assertIsNone(h.zone_verdict)
        self._to_identify(h)
        self.assertIsNone(h.zone_verdict, "verdict claimed before the read")
        ident.script = ["DONE"]
        ident.result.landing = _Reading("Toontown Central / Loopy Lane")
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                    area_graph="loopylane"))
        self.assertEqual(h.zone_verdict, DoorRecoveryHandler.DOOR)

    def test_a_tunnel_verdict_is_published_too(self) -> None:
        ident = _Identifier("DONE", landing=_Reading("Donald's Dock / Barnacle Boulevard"))
        h = self._handler(ident, None)
        self._to_identify(h)
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                    area_graph="loopylane"))
        self.assertEqual(h.zone_verdict, DoorRecoveryHandler.TUNNEL)

    def test_an_unidentifiable_zone_defaults_to_door(self) -> None:
        # What this handler always assumed, and the recovery that must still
        # run when the book cannot say.
        ident = _Identifier("DONE", landing=None)
        h = self._handler(ident, "sillystreet")
        self._to_identify(h)
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                    area_graph="loopylane"))
        self.assertEqual(h.zone_verdict, DoorRecoveryHandler.DOOR)

    def test_with_no_reader_the_verdict_is_door_at_once(self) -> None:
        h = DoorRecoveryHandler()
        h.enter(snap(now=0.0))
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5))
        self.assertEqual(h.zone_verdict, DoorRecoveryHandler.DOOR)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)


class HandOverTests(unittest.TestCase):
    """The handler stands down when the executor drives the wrong-door visit.

    Live 2026-08-07, twice: the executor claims the tick, so the handler's turn
    command is never applied -- 369 consecutive RECOVER_DOOR ticks with every
    key False and the heading frozen at 180.000 -- while its own 8 s turn
    timeout ran anyway and escalated a working recovery into a book reset.
    """

    def _handler(self, hand_over):
        ident = _Identifier("DONE", landing=_Reading("Toontown Central / Loopy Lane"))
        h = DoorRecoveryHandler(
            identify_fn=lambda: ident,
            area_key_fn=lambda r: "loopylane",
            hand_over_fn=lambda: hand_over,
        )
        h.enter(snap(now=0.0))
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5,
                    area_graph="loopylane"))
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                    area_graph="loopylane"))
        return h

    def test_a_door_it_is_handing_over_stands_down(self) -> None:
        h = self._handler(True)
        self.assertEqual(h._phase, DoorRecoveryHandler.HANDED_OVER)

    def test_standing_down_never_times_out(self) -> None:
        # No timeout of its own, deliberately: the bound is the executor's
        # give-up clock, and a second clock racing it is the whole bug.
        h = self._handler(True)
        for now in (10.0, 60.0, 600.0, 6000.0):
            result = h.step(snap(coordinates_ready=True, heading=100.0,
                                 now=now, area_graph="loopylane"))
            self.assertEqual(result.status, HandlerResult.BUSY, f"at t={now}")
            self.assertIsNone(result.command)
            self.assertTrue(result.release_keys)

    def test_without_a_hand_over_it_walks_out_as_before(self) -> None:
        h = self._handler(False)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)

    def test_a_raising_hand_over_fn_walks_out(self) -> None:
        def boom():
            raise RuntimeError("no executor")

        ident = _Identifier("DONE", landing=_Reading("Toontown Central / Loopy Lane"))
        h = DoorRecoveryHandler(identify_fn=lambda: ident,
                                area_key_fn=lambda r: "loopylane",
                                hand_over_fn=boom)
        h.enter(snap(now=0.0))
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5,
                    area_graph="loopylane"))
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                    area_graph="loopylane"))
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)

    def test_a_tunnel_is_resolved_by_the_handler_not_handed_over(self) -> None:
        # There is no building to visit on the far side of a tunnel.
        ident = _Identifier("DONE", landing=_Reading("Donald's Dock / Barnacle Boulevard"))
        h = DoorRecoveryHandler(identify_fn=lambda: ident,
                                area_key_fn=lambda r: None,
                                hand_over_fn=lambda: True)
        h.enter(snap(now=0.0))
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5,
                    area_graph="loopylane"))
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                             area_graph="loopylane"))
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertEqual(h.zone_verdict, DoorRecoveryHandler.TUNNEL)


class GeometricVerdictTests(unittest.TestCase):
    """The table answers in one tick what the book takes seconds to guess at.

    The book stays wired in every one of these, and never gets asked: that is
    the point.  It is the fallback for a zone nothing extracted, not the
    discriminator.
    """

    def _handler(self, crossing, **kw):
        ident = _Identifier(
            "DONE", landing=_Reading("Toontown Central / Loopy Lane"))
        kw.setdefault("area_key_fn", lambda r: "loopylane")
        handler = DoorRecoveryHandler(
            identify_fn=lambda: ident,
            crossing_fn=lambda: crossing,
            **kw,
        )
        handler.enter(snap(now=0.0))
        handler.step(snap(coordinates_ready=True, heading=100.0, now=0.5,
                          area_graph="loopylane"))
        self.assertEqual(handler._phase, DoorRecoveryHandler.IDENTIFY)
        self.ident = ident
        return handler

    @staticmethod
    def _crossing(entrance):
        return entry_check.Crossing(entry_check.WRONG, entrance, "measured")

    def test_a_door_needs_no_book_at_all(self) -> None:
        h = self._handler(self._crossing(TTC_LIKE[1]))
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                             area_graph="loopylane"))
        self.assertEqual(result.status, HandlerResult.BUSY)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)
        self.assertEqual(h.zone_verdict, DoorRecoveryHandler.DOOR)
        self.assertEqual(self.ident.calls, 0, "the book was opened anyway")

    def test_a_door_is_still_handed_over_to_the_visit(self) -> None:
        h = self._handler(self._crossing(TTC_LIKE[1]),
                          hand_over_fn=lambda: True)
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                    area_graph="loopylane"))
        self.assertEqual(h._phase, DoorRecoveryHandler.HANDED_OVER)
        self.assertEqual(h.zone_verdict, DoorRecoveryHandler.DOOR)

    def test_a_tunnel_to_a_workable_zone_reports_the_key(self) -> None:
        h = self._handler(self._crossing(TTC_LIKE[2]),
                          dest_area_fn=lambda dest: dest,
                          hand_over_fn=lambda: True)
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                             area_graph="ttc"))
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertEqual(result.reset_graph, "loopylane")
        self.assertEqual(result.reset_area, "loopylane")
        self.assertEqual(h.zone_verdict, DoorRecoveryHandler.TUNNEL)
        self.assertEqual(self.ident.calls, 0)

    def test_a_tunnel_to_an_unworkable_zone_walks_back_through_it(self) -> None:
        # Goofy Speedway: known exactly, drivable not at all. Reporting the
        # name hands the loop an escape that cannot leave the neighbourhood
        # (FM-86), so the recovery is the 180 the mouth is standing right
        # behind.
        h = self._handler(self._crossing(TTC_LIKE[3]),
                          dest_area_fn=lambda dest: None)
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                             area_graph="ttc"))
        self.assertEqual(result.status, HandlerResult.BUSY)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)
        self.assertEqual(h.zone_verdict, DoorRecoveryHandler.TUNNEL,
                         "the executor must not take a tunnel over")
        self.assertIn("Goofy Speedway", result.detail)

    def test_walking_back_through_a_tunnel_ends_the_episode(self) -> None:
        h = self._handler(self._crossing(TTC_LIKE[3]),
                          dest_area_fn=lambda dest: None)
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                    area_graph="ttc"))
        # Turn to 280, walk forward, cross, land.
        h.step(snap(coordinates_ready=True, heading=280.0, now=1.0))
        self.assertEqual(h._phase, DoorRecoveryHandler.WALK_OUT)
        r = h.step(snap(coordinates_ready=True, heading=280.0, now=1.1))
        self.assertTrue(r.command.forward)
        h.step(snap(black_screen=True, now=1.5))
        self.assertEqual(h._phase, DoorRecoveryHandler.WAIT_STREET)
        result = h.step(snap(coordinates_ready=True, heading=10.0, now=2.0))
        self.assertEqual(result.status, HandlerResult.DONE)
        # The runner never moved CurrentArea for this anomaly, so the zone it
        # still believes is the one the toon walked back into: saying nothing
        # is what leaves it there.
        self.assertIsNone(result.reset_graph)
        self.assertIsNone(result.reset_area)
        self.assertIn("Goofy Speedway", result.detail)

    def test_a_failed_retreat_falls_back_to_reporting_the_name(self) -> None:
        # The old behaviour is still the end of the road -- it is just no
        # longer the first thing tried.
        h = self._handler(self._crossing(TTC_LIKE[3]),
                          dest_area_fn=lambda dest: None,
                          turn_timeout_s=4.0)
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                    area_graph="ttc"))
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=6.0,
                             area_graph="ttc"))
        self.assertEqual(result.status, HandlerResult.DONE,
                         "a failed retreat must not escalate into a reset "
                         "that cannot leave the neighbourhood")
        self.assertIsNone(result.reset_graph)
        self.assertEqual(result.reset_area, "Goofy Speedway")

    def test_a_retreat_that_never_crosses_reports_the_name(self) -> None:
        # And it does NOT re-aim first: the re-aim targets the same absolute
        # heading the toon is already walking on, so outdoors it is another
        # walk-timeout further from the mouth rather than a second try.
        h = self._handler(self._crossing(TTC_LIKE[3]),
                          dest_area_fn=lambda dest: None,
                          retreat_walk_timeout_s=2.5, walk_timeout_s=7.0,
                          max_walk_retries=1)
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                    area_graph="ttc"))
        h.step(snap(coordinates_ready=True, heading=280.0, now=0.7))
        self.assertEqual(h._phase, DoorRecoveryHandler.WALK_OUT)
        r = h.step(snap(coordinates_ready=True, heading=280.0, now=2.0))
        self.assertEqual(r.status, HandlerResult.BUSY, "still within budget")
        result = h.step(snap(coordinates_ready=True, heading=280.0, now=3.3))
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertEqual(result.reset_area, "Goofy Speedway")
        self.assertEqual(h._walk_attempts, 0, "a retreat must not re-aim")

    def test_a_door_keeps_the_longer_walk_and_its_retry(self) -> None:
        # The retreat's short budget must not shorten the walk out of a
        # building, which is the case it was measured for.
        h = self._handler(self._crossing(TTC_LIKE[1]),
                          retreat_walk_timeout_s=2.5, walk_timeout_s=7.0)
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                    area_graph="loopylane"))
        h.step(snap(coordinates_ready=True, heading=280.0, now=0.7))
        self.assertEqual(h._phase, DoorRecoveryHandler.WALK_OUT)
        r = h.step(snap(coordinates_ready=True, heading=280.0, now=4.0))
        self.assertEqual(r.status, HandlerResult.BUSY)
        h.step(snap(coordinates_ready=True, heading=280.0, now=8.0))
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)
        self.assertEqual(h._walk_attempts, 1)

    def test_a_stuck_black_screen_mid_retreat_still_escalates(self) -> None:
        # Past the crossing the toon is on its way BACK, so the far zone is no
        # longer where it is -- and a book reset from the near side works.
        h = self._handler(self._crossing(TTC_LIKE[3]),
                          dest_area_fn=lambda dest: None,
                          street_timeout_s=4.0)
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                    area_graph="ttc"))
        h.step(snap(coordinates_ready=True, heading=280.0, now=0.7))
        h.step(snap(black_screen=True, now=0.8))
        self.assertEqual(h._phase, DoorRecoveryHandler.WAIT_STREET)
        result = h.step(snap(black_screen=True, now=6.0))
        self.assertEqual(result.status, HandlerResult.ESCALATE)

    def test_the_retreat_is_bounded_per_run(self) -> None:
        # A retreat lands the toon back at the mouth it was clipped from, on
        # the same leg, so nothing stops it happening again. The bound is what
        # makes the loop terminate at the stand-down.
        crossing = self._crossing(TTC_LIKE[3])
        h = DoorRecoveryHandler(crossing_fn=lambda: crossing,
                                dest_area_fn=lambda dest: None,
                                max_tunnel_retreats=2)
        for episode in range(2):
            h.enter(snap(now=10.0 * episode))
            h.step(snap(coordinates_ready=True, heading=100.0,
                        now=10.0 * episode + 0.5, area_graph="ttc"))
            result = h.step(snap(coordinates_ready=True, heading=100.0,
                                 now=10.0 * episode + 0.6, area_graph="ttc"))
            self.assertEqual(result.status, HandlerResult.BUSY, episode)
        h.enter(snap(now=30.0))
        h.step(snap(coordinates_ready=True, heading=100.0, now=30.5,
                    area_graph="ttc"))
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=30.6,
                             area_graph="ttc"))
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertEqual(result.reset_area, "Goofy Speedway")

    def test_a_tunnel_with_no_mapper_walks_back_too(self) -> None:
        # No dest_area_fn wired is "cannot tell", which is not a licence to
        # believe the run can drive there.
        h = self._handler(self._crossing(TTC_LIKE[2]))
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                             area_graph="ttc"))
        self.assertEqual(result.status, HandlerResult.BUSY)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)

    def test_a_verdict_that_named_nothing_falls_back_to_the_book(self) -> None:
        h = self._handler(entry_check.Crossing(entry_check.UNKNOWN, None, "-"))
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                    area_graph="loopylane"))
        self.assertEqual(self.ident.calls, 1, "the book was not consulted")
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)

    def test_a_raising_crossing_fn_falls_back_to_the_book(self) -> None:
        def boom():
            raise RuntimeError("no detector")

        ident = _Identifier(
            "DONE", landing=_Reading("Toontown Central / Loopy Lane"))
        h = DoorRecoveryHandler(identify_fn=lambda: ident,
                                area_key_fn=lambda r: "loopylane",
                                crossing_fn=boom)
        h.enter(snap(now=0.0))
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5,
                    area_graph="loopylane"))
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                    area_graph="loopylane"))
        self.assertEqual(ident.calls, 1)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)

    def test_geometry_alone_with_no_book_still_resolves_a_tunnel(self) -> None:
        # --no-watchdogs leaves no BookResetActions to build a reader from, so
        # the geometry has to be able to stand on its own.
        h = DoorRecoveryHandler(
            crossing_fn=lambda: self._crossing(TTC_LIKE[2]),
            dest_area_fn=lambda dest: dest,
        )
        h.enter(snap(now=0.0))
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5,
                    area_graph="ttc"))
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                             area_graph="ttc"))
        self.assertEqual(result.status, HandlerResult.DONE)
        self.assertEqual(result.reset_graph, "loopylane")

    def test_an_expected_verdict_is_not_a_verdict_for_this_episode(self) -> None:
        # The detector publishes one on EVERY black screen it judges and keeps
        # the last one for ever, so a legitimate arrival must not be able to
        # answer for an episode some other route into RECOVER_DOOR started.
        stale = entry_check.Crossing(entry_check.EXPECTED, TTC_LIKE[2], "-")
        h = self._handler(stale)
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                    area_graph="loopylane"))
        self.assertEqual(self.ident.calls, 1, "the stale verdict was believed")
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)

    def test_the_verdict_is_latched_at_entry_not_read_live(self) -> None:
        published = {"crossing": self._crossing(TTC_LIKE[1])}
        h = DoorRecoveryHandler(crossing_fn=lambda: published["crossing"])
        h.enter(snap(now=0.0))
        # The detector moves on to a later, unrelated crossing mid-episode.
        published["crossing"] = self._crossing(TTC_LIKE[2])
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5,
                    area_graph="ttc"))
        result = h.step(snap(coordinates_ready=True, heading=100.0, now=0.6,
                             area_graph="ttc"))
        self.assertEqual(result.status, HandlerResult.BUSY)
        self.assertEqual(h.zone_verdict, DoorRecoveryHandler.DOOR)

    def test_no_book_and_no_geometry_is_a_door_as_it_always_was(self) -> None:
        h = DoorRecoveryHandler(crossing_fn=lambda: None)
        h.enter(snap(now=0.0))
        h.step(snap(coordinates_ready=True, heading=100.0, now=0.5))
        self.assertEqual(h.zone_verdict, DoorRecoveryHandler.DOOR)
        self.assertEqual(h._phase, DoorRecoveryHandler.TURN_180)


if __name__ == "__main__":
    unittest.main()
