"""Tests for the live loop's extracted driving body.

Before the extraction, everything here lived inside ``main()`` as ~150 lines
of straight-line code reading a dozen closure locals, and none of it was
reachable from a test: the only way to exercise it was a live run with the
game open.  Now it is four module-level functions over
:class:`NavigationResources` and :class:`DrivingState`, so the plan/steer/
tunnel paths, and the state-invalidation rules that used to be scattered
assignments, can be asserted directly.

The fakes are deliberately thin -- a real ``PathFollower``/``GraphPlanner``
over a two-node graph, and stand-ins for the pieces that would otherwise pull
in dxcam, ONNX or pyautogui.
"""

from __future__ import annotations

import unittest

import networkx as nx

from ttbot.mission.mission_contracts import PlanFailure
from ttbot.navigation.navigation import ControlCommand, GraphPlanner
from ttbot.mission.navigate_mission import (
    Directive,
    DoorEntry,
    DrivingState,
    Leg,
    LabelTarget,
    MissionRunner,
    NavigationResources,
    apply_directive_keys,
    door_entry_command,
    door_entry_from_world,
    drive_tick,
    plan_leg,
    tunnel_tick,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeController:
    """Records the key calls the driving body makes, in order."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.commands: list[ControlCommand] = []
        self.state = {"up": False, "left": False, "right": False}
        # Jump (Ctrl) is held beside the steering keys, not inside a
        # ControlCommand -- see HandlerResult.jump / unstick_recovery.
        self.jump = False

    def stop(self) -> None:
        self.calls.append("stop")
        self.jump = False

    def apply(self, command) -> None:
        self.calls.append("apply")
        self.commands.append(command)

    def set_jump(self, pressed: bool) -> None:
        # Only recorded as a CALL when it changes something: every tick sets
        # it, and the existing assertions read ``calls`` as a strict list.
        if pressed != self.jump:
            self.calls.append("jump" if pressed else "unjump")
        self.jump = pressed


class FakeFix:
    def __init__(
        self,
        *,
        ready: bool = True,
        lost: bool = False,
        status: str = "OK",
        position=(1.0, 0.0),
        heading: float = 270.0,
        used_cached_heading: bool = False,
        dead_reckoned: bool = False,
        blind_seconds: float = 0.0,
        teleported: bool = False,
    ) -> None:
        self.ready = ready
        self.lost = lost
        self.status = status
        self.position = position
        self.heading = heading
        self.used_cached_heading = used_cached_heading
        self.dead_reckoned = dead_reckoned
        self.blind_seconds = blind_seconds
        self.teleported = teleported
        self.smoothed = {"x": position[0], "y": position[1]}
        self.raw = {}

    @property
    def real_ready(self) -> bool:
        return self.ready and not self.dead_reckoned


class FakePerceived:
    def __init__(self, **kwargs) -> None:
        self.fix = FakeFix(**kwargs)
        self.frame = object()
        self.coordinate_frame = None
        self.coordinate_result = None


class FakeCog:
    """Stands in for CogPipeline; ``bias`` is identity unless told otherwise."""

    def __init__(self, *, active: bool = False, steer: bool = True) -> None:
        self.active = active
        self.steer = steer
        self.mode = "AVOID"
        self.inference_ms = 0.0
        self.updates = 0
        self.state = None

    def update(self, frame, context):
        self.updates += 1
        return self.state

    def bias(self, follower, command, avoidance):
        return command


class FakeDoorGuard:
    def __init__(self, state=None) -> None:
        self.state = state
        self.assessed = 0

    def assess(self, graph, position, heading, *, target=None, target_door=None):
        self.assessed += 1
        self.last_target_door = target_door
        return self.state


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def a_graph() -> nx.Graph:
    graph = nx.Graph()
    graph.add_node("start", pos=(0.0, 0.0), label="start")
    graph.add_node("end", pos=(40.0, 0.0), label="end")
    graph.add_edge("start", "end", weight=40.0)
    return graph


def a_door_graph() -> nx.Graph:
    graph = a_graph()
    graph.add_node("shop", pos=(20.0, 4.0), label="Gag Shop", type="door")
    graph.add_edge("start", "shop", weight=20.0)
    return graph


def resources(graph: nx.Graph | None = None, target: str = "end"):
    graph = graph if graph is not None else a_graph()
    return NavigationResources(
        graphs={"loopylane": graph},
        planners={"loopylane": GraphPlanner(graph)},
        targets=[target],
    )


def a_leg(*, avoidance: bool = True) -> Leg:
    return Leg("loopylane", LabelTarget("end"), avoidance=avoidance)


def a_directive(state: str, leg: Leg, **kwargs) -> Directive:
    return Directive(
        state=state,
        leg_index=0,
        leg=leg,
        status=kwargs.pop("status", state),
        release_keys=kwargs.pop("release_keys", False),
        hold_forward=kwargs.pop("hold_forward", False),
        suppress_coordinate_loss=kwargs.pop("suppress_coordinate_loss", False),
        reset_coordinates=False,
        graph_changed=False,
        needs_replan=False,
        failure=None,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# DrivingState: the invalidation rules that used to be loose assignments
# ---------------------------------------------------------------------------

class DrivingStateTests(unittest.TestCase):
    def full_state(self) -> DrivingState:
        return DrivingState(
            follower=object(),
            route=object(),
            command=object(),
            unbiased_command=object(),
            position=(1.0, 2.0),
            heading=90.0,
            smoothed_coordinate={"x": 1.0},
            avoidance=object(),
            cog_view_frame=object(),
            door_state=object(),
            door_shaped=True,
            door_masked=True,
        )

    def test_invalidate_route_drops_the_route_and_its_steering(self) -> None:
        state = self.full_state()
        state.invalidate_route()
        self.assertIsNone(state.follower)
        self.assertIsNone(state.route)
        self.assertIsNone(state.command)
        self.assertIsNone(state.unbiased_command)
        # ... but NOT the pose: a replan re-plans from where the toon is.
        self.assertEqual(state.position, (1.0, 2.0))
        self.assertEqual(state.heading, 90.0)

    def test_clear_perception_drops_the_pose_and_vision(self) -> None:
        state = self.full_state()
        state.clear_perception()
        self.assertIsNone(state.position)
        self.assertIsNone(state.heading)
        self.assertIsNone(state.smoothed_coordinate)
        self.assertIsNone(state.avoidance)
        self.assertIsNone(state.cog_view_frame)

    def test_begin_tick_resets_only_the_door_readout(self) -> None:
        state = self.full_state()
        state.begin_tick()
        self.assertIsNone(state.door_state)
        self.assertFalse(state.door_shaped)
        self.assertFalse(state.door_masked)
        self.assertIsNotNone(state.follower)
        self.assertIsNotNone(state.position)


# ---------------------------------------------------------------------------
# apply_directive_keys
# ---------------------------------------------------------------------------

class ApplyDirectiveKeysTests(unittest.TestCase):
    def test_a_coordinate_loss_stops_the_keys(self) -> None:
        controller, drive = FakeController(), DrivingState()
        apply_directive_keys(
            controller,
            a_directive(MissionRunner.DRIVING, a_leg()),
            FakePerceived(ready=False, lost=True),
            drive,
        )
        self.assertEqual(controller.calls, ["stop"])

    def test_a_suppressed_loss_leaves_the_keys_alone(self) -> None:
        controller, drive = FakeController(), DrivingState()
        apply_directive_keys(
            controller,
            a_directive(
                MissionRunner.ENTERING_TUNNEL,
                a_leg(),
                suppress_coordinate_loss=True,
            ),
            FakePerceived(ready=False, lost=True),
            drive,
        )
        self.assertEqual(controller.calls, [])

    def test_a_wiggle_pulses_forward_with_the_sweep(self) -> None:
        controller, drive = FakeController(), DrivingState()
        apply_directive_keys(
            controller,
            a_directive(
                MissionRunner.DRIVING,
                a_leg(),
                suppress_coordinate_loss=True,
                wiggle_forward=True,
                wiggle_turn=1,
            ),
            FakePerceived(ready=False, lost=True),
            drive,
        )
        self.assertEqual(controller.calls, ["apply"])
        pulse = controller.commands[0]
        self.assertTrue(pulse.forward)
        self.assertTrue(pulse.left)
        self.assertFalse(pulse.right)

    def test_a_turn_without_a_step_holds_only_the_rotation_key(self) -> None:
        """The Donald's Dock quay: sweep, do not walk.

        The runner refuses the step when the last read pose has no room ahead
        (``WIGGLE_FORWARD_MIN_MARGIN``) and emits the sweep alone.  This clause
        is what turns that into keys -- a ``ControlCommand`` with ``forward``
        False, which the pulse clause never produced -- and it also keeps dead
        reckoning honest, since the reckoner integrates the keys it is handed
        and a rotation translates nothing.
        """
        controller, drive = FakeController(), DrivingState()
        apply_directive_keys(
            controller,
            a_directive(
                MissionRunner.DRIVING,
                a_leg(),
                suppress_coordinate_loss=True,
                wiggle_forward=False,
                wiggle_turn=-1,
            ),
            FakePerceived(ready=False, lost=True),
            drive,
        )
        self.assertEqual(controller.calls, ["apply"])
        turn = controller.commands[0]
        self.assertFalse(turn.forward)
        self.assertFalse(turn.left)
        self.assertTrue(turn.right)

    def test_no_wiggle_and_no_turn_touches_nothing(self) -> None:
        controller, drive = FakeController(), DrivingState()
        apply_directive_keys(
            controller,
            a_directive(
                MissionRunner.DRIVING,
                a_leg(),
                suppress_coordinate_loss=True,
                wiggle_forward=False,
                wiggle_turn=0,
            ),
            FakePerceived(ready=False, lost=True),
            drive,
        )
        self.assertEqual(controller.calls, [])

    def test_a_handler_command_is_applied_last(self) -> None:
        controller, drive = FakeController(), DrivingState()
        handler_command = ControlCommand(
            forward=True, left=False, right=True, arrived=False,
            heading_error=0.0, lookahead_point=(0.0, 0.0),
            distance_to_target=0.0, segment_index=0,
        )
        apply_directive_keys(
            controller,
            a_directive(
                MissionRunner.RECOVER_DOOR,
                a_leg(),
                suppress_coordinate_loss=True,
                wiggle_forward=True,
                wiggle_turn=-1,
                handler_command=handler_command,
            ),
            FakePerceived(ready=False, lost=True),
            drive,
        )
        # Wiggle first, handler command second: the handler wins the tick.
        self.assertEqual(controller.calls, ["apply", "apply"])
        self.assertIs(controller.commands[-1], handler_command)

    def test_a_good_fix_refreshes_the_pose(self) -> None:
        controller, drive = FakeController(), DrivingState()
        apply_directive_keys(
            controller,
            a_directive(MissionRunner.DRIVING, a_leg()),
            FakePerceived(position=(3.0, 4.0), heading=180.0),
            drive,
        )
        self.assertEqual(drive.position, (3.0, 4.0))
        self.assertEqual(drive.heading, 180.0)
        self.assertIsNotNone(drive.smoothed_coordinate)

    def test_a_lost_fix_keeps_the_last_pose(self) -> None:
        # Load-bearing: the tunnel hold steers on the last known pose.
        controller = FakeController()
        drive = DrivingState(position=(9.0, 9.0), heading=45.0)
        apply_directive_keys(
            controller,
            a_directive(MissionRunner.DRIVING, a_leg()),
            FakePerceived(ready=False, lost=True),
            drive,
        )
        self.assertEqual(drive.position, (9.0, 9.0))
        self.assertEqual(drive.heading, 45.0)


# ---------------------------------------------------------------------------
# plan_leg
# ---------------------------------------------------------------------------

class PlanLegTests(unittest.TestCase):
    def test_a_good_position_builds_a_follower(self) -> None:
        nav, drive, controller = resources(), DrivingState(), FakeController()
        drive.position = (5.0, 1.0)
        plan_leg(nav, a_leg(), 0, drive, controller, log=lambda *_: None)
        self.assertIsNotNone(drive.follower)
        self.assertIsNotNone(drive.route)
        self.assertIsNone(drive.plan_failure)
        self.assertEqual(controller.calls, [])

    def test_an_off_graph_position_records_the_refusal_and_stops(self) -> None:
        nav, drive, controller = resources(), DrivingState(), FakeController()
        drive.position = (5.0, 500.0)
        plan_leg(nav, a_leg(), 0, drive, controller, log=lambda *_: None)
        self.assertIsNone(drive.follower)
        self.assertIsNone(drive.route)
        self.assertIsInstance(drive.plan_failure, PlanFailure)
        self.assertTrue(drive.plan_failure.off_graph)
        self.assertEqual(drive.plan_failure.graph, "loopylane")
        self.assertEqual(drive.plan_failure.position, (5.0, 500.0))
        # Keys off: there is no route to steer along.
        self.assertEqual(controller.calls, ["stop"])

    def test_the_refusal_does_not_raise(self) -> None:
        # The whole point of the seam: a refusal is data, not an exception
        # escaping into the live loop and ending the run.
        nav, drive, controller = resources(), DrivingState(), FakeController()
        drive.position = (5.0, 500.0)
        plan_leg(nav, a_leg(), 0, drive, controller, log=lambda *_: None)  # no raise

    def test_a_missing_target_is_reported_but_not_as_off_graph(self) -> None:
        nav = resources(target="nowhere")
        drive, controller = DrivingState(), FakeController()
        drive.position = (5.0, 1.0)
        plan_leg(nav, a_leg(), 0, drive, controller, log=lambda *_: None)
        self.assertIsNotNone(drive.plan_failure)
        self.assertFalse(drive.plan_failure.off_graph)


# ---------------------------------------------------------------------------
# drive_tick
# ---------------------------------------------------------------------------

class DriveTickTests(unittest.TestCase):
    def tick(self, drive, perceived, *, nav=None, cog=None, leg=None, **kw):
        """One driving tick in the order the live loop runs it.

        apply_directive_keys first (it is what copies the fresh pose onto the
        DrivingState), then drive_tick -- calling drive_tick alone would test
        a sequence that never happens.
        """
        directive = a_directive(MissionRunner.DRIVING, leg or a_leg())
        controller = kw.pop("controller", FakeController())
        apply_directive_keys(controller, directive, perceived, drive)
        return drive_tick(
            nav or resources(),
            directive,
            drive,
            controller,
            cog or FakeCog(),
            kw.pop("door_guard", FakeDoorGuard()),
            perceived,
            dry_run=kw.pop("dry_run", False),
            log=lambda *_: None,
        )

    def test_it_plans_then_steers(self) -> None:
        drive, controller = DrivingState(), FakeController()
        status = self.tick(
            drive, FakePerceived(position=(5.0, 1.0)), controller=controller
        )
        self.assertEqual(status, "DRIVING")
        self.assertIsNotNone(drive.follower)
        self.assertIsNotNone(drive.command)
        self.assertIn("apply", controller.calls)

    def test_it_reuses_an_existing_follower(self) -> None:
        nav, drive = resources(), DrivingState()
        self.tick(drive, FakePerceived(position=(5.0, 1.0)), nav=nav)
        first = drive.follower
        self.tick(drive, FakePerceived(position=(9.0, 1.0)), nav=nav)
        self.assertIs(drive.follower, first)

    def test_a_dry_run_says_so(self) -> None:
        status = self.tick(
            DrivingState(), FakePerceived(position=(5.0, 1.0)), dry_run=True
        )
        self.assertEqual(status, "DRY RUN")

    def test_a_cached_heading_is_flagged(self) -> None:
        status = self.tick(
            DrivingState(),
            FakePerceived(position=(5.0, 1.0), used_cached_heading=True),
        )
        self.assertIn("HEADING CACHED", status)

    def test_a_dead_reckoned_pose_keeps_driving_and_says_so(self) -> None:
        # The bridge substitutes a ready fix, so the leg plans and steers as
        # normal; the status is the only place that admits the pose came from
        # the keys rather than the screen.
        drive = DrivingState()
        status = self.tick(
            drive,
            FakePerceived(
                position=(5.0, 1.0), dead_reckoned=True, blind_seconds=1.4
            ),
        )
        self.assertIn("DEAD RECKONING 1.4s", status)
        self.assertNotIn("TELEPORT", status)
        self.assertTrue(status.startswith("DRIVING"))
        self.assertIsNotNone(drive.command)

    def test_a_refused_teleport_is_called_out_louder_than_a_blank_panel(
        self,
    ) -> None:
        # Same bridge, different fault: the panel is not unreadable, it read
        # something the toon could not have walked to and was refused.
        status = self.tick(
            DrivingState(),
            FakePerceived(
                position=(5.0, 1.0),
                dead_reckoned=True,
                blind_seconds=0.4,
                teleported=True,
            ),
        )
        self.assertIn("DEAD RECKONING 0.4s (TELEPORT)", status)

    def test_without_a_fix_it_reports_the_fix_status(self) -> None:
        status = self.tick(
            DrivingState(),
            FakePerceived(ready=False, status="WAITING FOR COORDINATES"),
        )
        self.assertEqual(status, "WAITING FOR COORDINATES")

    def test_an_unroutable_position_says_no_route(self) -> None:
        # The case that used to read "OK" on the dashboard while the bot sat
        # there: coordinates are fine, the graph will not accept them.
        drive = DrivingState()
        status = self.tick(drive, FakePerceived(position=(5.0, 500.0)))
        self.assertTrue(status.startswith("NO ROUTE - "))
        self.assertIsNotNone(drive.plan_failure)

    def test_avoidance_runs_only_when_the_leg_allows_it(self) -> None:
        cog = FakeCog(active=True)
        self.tick(
            DrivingState(), FakePerceived(position=(5.0, 1.0)), cog=cog,
            leg=a_leg(avoidance=True),
        )
        self.assertEqual(cog.updates, 1)

        cog_off = FakeCog(active=True)
        drive = DrivingState()
        self.tick(
            drive, FakePerceived(position=(5.0, 1.0)), cog=cog_off,
            leg=Leg("loopylane", LabelTarget("end"), avoidance=False),
        )
        self.assertEqual(cog_off.updates, 0)
        self.assertIsNone(drive.avoidance)

    def test_a_door_target_is_whitelisted_for_the_guard(self) -> None:
        # A VISIT leg walks INTO a door, so the guard must be told not to veto
        # that one.
        guard = FakeDoorGuard()
        nav = NavigationResources(
            graphs={"loopylane": a_door_graph()},
            planners={"loopylane": GraphPlanner(a_door_graph())},
            targets=["shop"],
        )
        self.tick(
            DrivingState(), FakePerceived(position=(5.0, 1.0)), nav=nav,
            door_guard=guard, leg=Leg("loopylane", LabelTarget("Gag Shop")),
        )
        self.assertEqual(guard.last_target_door, "shop")

    def test_a_waypoint_target_is_not_whitelisted(self) -> None:
        guard = FakeDoorGuard()
        self.tick(
            DrivingState(), FakePerceived(position=(5.0, 1.0)),
            door_guard=guard,
        )
        self.assertIsNone(guard.last_target_door)


# ---------------------------------------------------------------------------
# tunnel_tick
# ---------------------------------------------------------------------------

class TunnelTickTests(unittest.TestCase):
    def test_it_holds_forward_toward_the_tunnel_node(self) -> None:
        nav, controller = resources(), FakeController()
        drive = DrivingState(position=(0.0, 0.0), heading=270.0)
        status = tunnel_tick(
            nav,
            a_directive(MissionRunner.ENTERING_TUNNEL, a_leg()),
            drive,
            controller,
        )
        self.assertEqual(controller.calls, ["apply"])
        self.assertTrue(controller.commands[0].forward)
        self.assertIsNotNone(drive.command)
        # A waypoint/tunnel target keeps the plain hold: no entry sequencer,
        # no dashboard suffix.
        self.assertIsNone(status)
        self.assertIsNone(drive.door_entry)

    def test_it_steers_on_the_last_known_pose(self) -> None:
        # The pose deliberately survives a coordinate loss so the toon keeps
        # walking into the tunnel mouth while the panel is unreadable.
        nav, controller = resources(), FakeController()
        drive = DrivingState(position=(35.0, 0.0), heading=270.0)
        tunnel_tick(
            nav,
            a_directive(MissionRunner.ENTERING_TUNNEL, a_leg()),
            drive,
            controller,
        )
        self.assertEqual(controller.calls, ["apply"])

    def test_it_does_nothing_without_a_pose(self) -> None:
        nav, controller = resources(), FakeController()
        tunnel_tick(
            nav,
            a_directive(MissionRunner.ENTERING_TUNNEL, a_leg()),
            DrivingState(),
            controller,
        )
        self.assertEqual(controller.calls, [])


# ---------------------------------------------------------------------------
# Door entry: stop at the standoff, square up, push straight in
# ---------------------------------------------------------------------------

class DoorEntryTests(unittest.TestCase):
    """The door leg's entry sequencer (tunnel_tick + door_entry_command).

    Corridor on the +X axis, edgeless door at (20, 10) off its north wall:
    the standoff is (20, 4) and "facing the door" means facing +Y (game
    heading 0; game 270 faces +X).
    """

    DOOR = (20.0, 10.0)
    STANDOFF = (20.0, 4.0)

    def door_resources(self):
        graph = a_graph()
        graph.add_node("shop", pos=self.DOOR, label="Gag Shop", type="door")
        return resources(graph, target="shop")

    def tick(self, drive):
        controller = FakeController()
        status = tunnel_tick(
            self.door_resources(),
            a_directive(MissionRunner.ENTERING_TUNNEL, a_leg()),
            drive,
            controller,
        )
        return status, controller

    def test_the_first_door_tick_builds_the_sequencer(self) -> None:
        drive = DrivingState(position=(10.0, 0.0), heading=270.0)
        status, controller = self.tick(drive)
        self.assertEqual(status, "TO STANDOFF")
        self.assertIsNotNone(drive.door_entry)
        self.assertAlmostEqual(drive.door_entry.standoff[0], self.STANDOFF[0])
        self.assertAlmostEqual(drive.door_entry.standoff[1], self.STANDOFF[1])
        # A shallow turn toward the standoff keeps walking.
        self.assertTrue(controller.commands[0].forward)

    def test_a_sharp_approach_turn_pivots_in_place(self) -> None:
        # The standoff is dead behind the toon: forward is vetoed while the
        # pivot brings it round, exactly PathFollower's stop-to-turn rule.
        entry = DoorEntry(standoff=self.STANDOFF)
        command, status = door_entry_command(
            entry, (30.0, 4.0), 270.0, self.DOOR
        )
        self.assertEqual(status, "TO STANDOFF")
        self.assertFalse(command.forward)
        self.assertTrue(command.left or command.right)

    def test_at_the_standoff_it_rotates_in_place_toward_the_door(self) -> None:
        # Within reach of the standoff, still facing along the street: the
        # door is 90 degrees to the left, so turn WITHOUT walking.
        drive = DrivingState(position=(20.0, 4.5), heading=270.0)
        status, controller = self.tick(drive)
        self.assertEqual(status, "FACING DOOR")
        command = controller.commands[0]
        self.assertFalse(command.forward)
        self.assertTrue(command.left)
        self.assertFalse(command.right)
        self.assertEqual(drive.door_entry.phase, "ALIGN")

    def test_squared_up_it_pushes_straight_in(self) -> None:
        # At the standoff already facing the door: both phase boundaries fall
        # through in one tick and the push starts immediately.
        drive = DrivingState(position=(20.0, 4.0), heading=0.0)
        status, controller = self.tick(drive)
        self.assertEqual(status, "PUSHING IN")
        command = controller.commands[0]
        self.assertTrue(command.forward)
        self.assertFalse(command.left)
        self.assertFalse(command.right)
        self.assertEqual(drive.door_entry.phase, "PUSH")

    def test_the_push_is_never_relitigated(self) -> None:
        # A mid-push heading wobble past the align threshold must NOT swap
        # forward for a rotation key right at the trigger volume.
        entry = DoorEntry(standoff=self.STANDOFF, phase="PUSH")
        command, status = door_entry_command(
            entry, (20.0, 6.0), 330.0, self.DOOR
        )
        self.assertEqual(status, "PUSHING IN")
        self.assertTrue(command.forward)
        self.assertFalse(command.left or command.right)
        self.assertEqual(entry.phase, "PUSH")

    def test_a_refused_standoff_falls_back_to_the_arcing_entry(self) -> None:
        entry = DoorEntry(standoff=None)
        command, status = door_entry_command(
            entry, (10.0, 0.0), 270.0, self.DOOR
        )
        self.assertEqual(status, "DIRECT")
        self.assertTrue(command.forward)

    def test_invalidate_route_resets_the_sequencer(self) -> None:
        drive = DrivingState(
            door_entry=DoorEntry(standoff=self.STANDOFF, phase="PUSH")
        )
        drive.invalidate_route()
        self.assertIsNone(drive.door_entry)

    def test_a_playground_door_gets_no_GRAPH_DERIVED_standoff(self) -> None:
        # ``door_standoff`` reads a street-side perpendicular off the door
        # node's edges, and a plaza has no street to be perpendicular to.  So
        # with nothing but the graph this stays the old steer-while-walking
        # hold -- the extracted world is what changes the answer, and the test
        # below is where that happens.
        graph = a_graph()
        graph.add_node(
            "hq", pos=self.DOOR, label="Toon HQ", type="door",
            interior="toonhq",
        )
        nav = NavigationResources(
            graphs={"ttc": graph},
            planners={"ttc": GraphPlanner(graph)},
            targets=["hq"],
            mode="graph",
        )
        leg = Leg("ttc", LabelTarget("hq"))
        drive = DrivingState(position=(10.0, 0.0), heading=270.0)
        controller = FakeController()
        status = tunnel_tick(
            nav,
            a_directive(MissionRunner.ENTERING_TUNNEL, leg),
            drive,
            controller,
        )
        self.assertIsNone(status)
        self.assertIsNone(drive.door_entry)
        self.assertTrue(controller.commands[0].forward)

    def test_an_extracted_door_squares_up_on_its_OWN_normal(self) -> None:
        # The live "the bot cannot walk into Toon HQ".  ``door_standoff`` has
        # no street to work from in a playground, but the extraction read the
        # doorway's outward normal off the DNA -- so the sequencer runs after
        # all, on that axis, and the toon stops being driven forward blind on
        # whatever heading the arrival radius caught it with.
        graph = a_graph()
        graph.add_node("hq", pos=(24.35, 23.41), label=None, type="door",
                       building="Toon HQ", interior="toonhq")
        nav = NavigationResources(
            graphs={"ttc": graph},
            planners={"ttc": GraphPlanner(graph)},
            targets=["hq"],
        )
        leg = Leg("ttc", LabelTarget("hq"))
        # Squarely on the extracted approach, facing 90 degrees off the way in.
        drive = DrivingState(position=(21.81, 22.03), heading=270.0)
        controller = FakeController()
        status = tunnel_tick(
            nav,
            a_directive(MissionRunner.ENTERING_TUNNEL, leg),
            drive,
            controller,
        )
        self.assertEqual(status, "FACING DOOR")
        self.assertIsNotNone(drive.door_entry)
        self.assertEqual(drive.door_entry.phase, "ALIGN")
        # The standoff is the extracted approach, not the graph node.
        self.assertAlmostEqual(drive.door_entry.standoff[0], 21.81, places=2)
        self.assertAlmostEqual(drive.door_entry.standoff[1], 22.03, places=2)
        self.assertFalse(controller.commands[0].forward)
        self.assertTrue(controller.commands[0].left or controller.commands[0].right)

    def test_the_push_aims_at_the_DOORWAY_not_at_the_graph_node(self) -> None:
        # A hand-placed door node sits wherever the toon stood when somebody
        # recorded it -- up to 7.1 units off in Toontown Central -- and PUSH
        # aims straight at whatever it is handed.
        graph = a_graph()
        graph.add_node("hq", pos=(24.35, 23.41), label=None, type="door",
                       building="Toon HQ", interior="toonhq")
        nav = NavigationResources(
            graphs={"ttc": graph},
            planners={"ttc": GraphPlanner(graph)},
            targets=["hq"],
        )
        leg = Leg("ttc", LabelTarget("hq"))
        drive = DrivingState(
            position=(21.81, 22.03), heading=270.0,
            door_entry=DoorEntry(standoff=(21.81, 22.03), phase="PUSH"),
        )
        controller = FakeController()
        tunnel_tick(
            nav, a_directive(MissionRunner.ENTERING_TUNNEL, leg), drive, controller,
        )
        aim = controller.commands[0].lookahead_point
        self.assertAlmostEqual(aim[0], 24.64, places=2)
        self.assertAlmostEqual(aim[1], 24.86, places=2)

    def test_a_tunnel_leg_never_asks_the_extracted_world_for_a_door(self) -> None:
        # Most of what reaches tunnel_tick is a tunnel.  It names no building,
        # so the region is never even loaded and the plain hold stands.
        nav = resources()
        drive = DrivingState(position=(0.0, 0.0), heading=270.0)
        status = tunnel_tick(
            nav, a_directive(MissionRunner.ENTERING_TUNNEL, a_leg()),
            drive, FakeController(),
        )
        self.assertIsNone(status)
        self.assertIsNone(drive.door_entry)
        self.assertEqual(nav.regions, {})

    def test_a_door_with_no_extracted_normal_keeps_the_old_hold(self) -> None:
        # An extraction that could not name a facing must not be aimed at:
        # ``door_entry_from_world`` abstains and the caller falls back.
        class _Faceless:
            nx = ny = 0.0
            approach = (1.0, 2.0)
            position = (3.0, 4.0)

        self.assertIsNone(door_entry_from_world(_Faceless()))
        self.assertIsNone(door_entry_from_world(None))

    def test_ALIGN_faces_down_the_axis_not_at_the_doorway(self) -> None:
        # Arrival at the mouth is a proximity event, so it can leave the toon
        # LEVEL with the doorway -- and turning to face the doorway itself is
        # then a turn sideways, or, past it, a turn round to face back out.
        # Corridor +X, door (20, 10), standoff (20, 4): the way in is +Y.
        # Standing two units right of the doorway and level with it, already
        # facing +Y. Aiming at the doorway is a 90-degree correction -- square
        # across the way in. Aiming down the axis is a small one, in the right
        # direction. Measured over 308 recorded entries: 40 corner entries
        # become 3.
        import ttbot.mission.navigate_mission as module
        here, facing = (22.0, 10.0), 0.0
        was = module.DOOR_ALIGN_THROUGH_UNITS
        try:
            module.DOOR_ALIGN_THROUGH_UNITS = 0.0
            at_the_doorway = door_entry_command(
                DoorEntry(standoff=self.STANDOFF, phase="ALIGN"),
                here, facing, self.DOOR)[0]
            module.DOOR_ALIGN_THROUGH_UNITS = was
            down_the_axis = door_entry_command(
                DoorEntry(standoff=self.STANDOFF, phase="ALIGN"),
                here, facing, self.DOOR)[0]
        finally:
            module.DOOR_ALIGN_THROUGH_UNITS = was
        self.assertAlmostEqual(abs(at_the_doorway.heading_error), 90.0, delta=1.0)
        self.assertLess(abs(down_the_axis.heading_error), 45.0)

    def test_on_the_axis_the_two_aims_are_the_same_heading(self) -> None:
        # The ordinary case is untouched to the degree, which is what makes
        # the change safe for the streets that already worked.
        entry = DoorEntry(standoff=self.STANDOFF, phase="ALIGN")
        command, _status = door_entry_command(entry, (20.0, 4.0), 270.0, self.DOOR)
        self.assertAlmostEqual(command.heading_error, 90.0, places=6)

    def test_an_interior_door_keeps_the_arcing_entry(self) -> None:
        # The walk back out of a building: the graph is an interior (it
        # carries the contract's "exit" label), where the street-side
        # standoff derivation means nothing.
        graph = a_graph()
        graph.add_node("out", pos=self.DOOR, label="exit", type="door")
        drive = DrivingState(position=(10.0, 0.0), heading=270.0)
        controller = FakeController()
        status = tunnel_tick(
            resources(graph, target="out"),
            a_directive(MissionRunner.ENTERING_TUNNEL, a_leg()),
            drive,
            controller,
        )
        self.assertIsNone(status)
        self.assertIsNone(drive.door_entry)
        self.assertTrue(controller.commands[0].forward)


# ---------------------------------------------------------------------------
# NavigationResources
# ---------------------------------------------------------------------------

class NavigationResourcesTests(unittest.TestCase):
    def test_it_looks_up_by_leg_and_index(self) -> None:
        nav = resources()
        leg = a_leg()
        self.assertIs(nav.graph_for(leg), nav.graphs["loopylane"])
        self.assertIs(nav.planner_for_leg(leg), nav.planners["loopylane"])
        self.assertEqual(nav.target_for(0), "end")

    def test_targets_are_replaceable_for_a_mission_swap(self) -> None:
        # apply_mission rebinds this wholesale; a stale list drives the new
        # legs against the old destinations.
        nav = resources()
        nav.targets = ["start"]
        self.assertEqual(nav.target_for(0), "start")


if __name__ == "__main__":
    unittest.main()
