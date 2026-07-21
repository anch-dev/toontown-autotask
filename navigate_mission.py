"""Multi-leg mission runner: chained street navigation across zone transitions.

A mission is an ordered list of legs; each leg names a graph, a target on it,
whether the leg drives through its target (tunnels: keep walking until the
loading screen), and whether cog avoidance is active. A mission may mark a
suffix of legs as a repeating cycle that runs until Escape.

The default mission, ``loopylane-loop``, starts anywhere in the Toontown
Central playground, drives into the Loopy Lane tunnel, then shuttles the
street's length between the waypoints beside the two tunnels until Escape.

Run it, focus the game during the countdown, and press Escape at any time to
release all movement keys. There is no recovery logic yet: entering the wrong
tunnel or losing coordinates ends the run with all keys released and a clear
console message.

Examples:
  python navigate_mission.py
  python navigate_mission.py --mission loopylane-loop --dry-run
  python navigate_mission.py --no-cog-detection --fps 20
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from math import atan2, degrees
from pathlib import Path

import cv2 as cv
import networkx as nx
import numpy as np
import pyautogui as pg

from dxcam_capture import DXCamCapture
from graph_io import load_graph as load_named_graph
from navigation import (
    ControlCommand,
    ENTRANCE_TYPES,
    GraphPlanner,
    PathFollower,
    Point,
    distance,
    game_heading_to_math,
    signed_angle_error,
)
from navigation_visualizer import GraphVisualizer
from street_runtime import (
    CogPipeline,
    EmergencyStop,
    KeyController,
    Perception,
    resolve_target_node,
)


BLACK_SCREEN_THRESHOLD = 0.95
REACQUIRE_TIMEOUT_S = 15.0
STUCK_TIMEOUT_S = 20.0
TRANSITION_GRACE_S = 2.0


def black_screen_fraction(frame: np.ndarray) -> float:
    """Fraction of pixels that are pure black in a captured frame."""
    if frame is None or frame.size == 0:
        return 0.0
    height, width = frame.shape[:2]
    return float(np.sum(np.all(frame == 0, axis=-1)) / (height * width))


def is_black_screen(
    frame: np.ndarray, threshold: float = BLACK_SCREEN_THRESHOLD
) -> bool:
    """A tunnel or door teleport blanks the screen while the zone loads."""
    return black_screen_fraction(frame) > threshold


def adjacent_waypoint(graph: nx.Graph, entrance_label: str):
    """The sole street waypoint next to a labelled entrance node.

    Targeting this node instead of the entrance itself keeps the toon on the
    street: touching the entrance would teleport it out of the zone.
    """
    matches = [
        node
        for node, data in graph.nodes(data=True)
        if data.get("label") == entrance_label
    ]
    if len(matches) != 1:
        raise ValueError(
            f'Expected one node labelled "{entrance_label}", '
            f"found {len(matches)}"
        )
    entrance = matches[0]
    if graph.nodes[entrance].get("type", "waypoint") not in ENTRANCE_TYPES:
        raise ValueError(f'"{entrance_label}" is not a tunnel or door node')
    neighbours = list(graph.neighbors(entrance))
    if len(neighbours) != 1:
        raise ValueError(
            f'Entrance "{entrance_label}" must have exactly one street '
            f"neighbour, found {len(neighbours)}"
        )
    return neighbours[0]


@dataclass(frozen=True)
class LabelTarget:
    """Navigate to the node with this label (or door building name)."""

    label: str

    def resolve(self, graph: nx.Graph):
        return resolve_target_node(graph, self.label)

    def describe(self) -> str:
        return self.label


@dataclass(frozen=True)
class AdjacentTarget:
    """Navigate to the waypoint beside a labelled entrance, not the entrance."""

    entrance_label: str

    def resolve(self, graph: nx.Graph):
        return adjacent_waypoint(graph, self.entrance_label)

    def describe(self) -> str:
        return f"waypoint beside {self.entrance_label}"


@dataclass(frozen=True)
class Leg:
    """One mission step: a graph, a target on it, and how to finish it."""

    graph_name: str
    target: LabelTarget | AdjacentTarget
    drive_through: bool = False
    avoidance: bool = True

    @property
    def description(self) -> str:
        text = f"{self.graph_name} -> {self.target.describe()}"
        if self.drive_through:
            text += " (drive through)"
        return text


@dataclass(frozen=True)
class Mission:
    """An ordered leg list; ``cycle_from`` marks a repeating suffix."""

    name: str
    legs: tuple[Leg, ...]
    cycle_from: int | None = None

    def __post_init__(self) -> None:
        if not self.legs:
            raise ValueError("A mission needs at least one leg")
        if self.cycle_from is not None and not (
            0 <= self.cycle_from < len(self.legs)
        ):
            raise ValueError(
                f"cycle_from {self.cycle_from} is outside 0..{len(self.legs) - 1}"
            )


def drive_toward_command(
    position: Point,
    heading: float,
    target: Point,
    *,
    steering_deadband: float = 7.0,
) -> ControlCommand:
    """Forward-holding steering toward a point, ignoring any arrival radius.

    Used while entering a tunnel: PathFollower stops inside its arrival
    radius, but the toon must keep walking into the tunnel mouth until the
    loading screen appears.
    """
    target_angle = degrees(
        atan2(target[1] - position[1], target[0] - position[0])
    )
    error = signed_angle_error(target_angle, game_heading_to_math(heading))
    return ControlCommand(
        forward=True,
        left=error > steering_deadband,
        right=error < -steering_deadband,
        arrived=False,
        heading_error=error,
        lookahead_point=(float(target[0]), float(target[1])),
        distance_to_target=distance(position, target),
        segment_index=0,
    )


@dataclass(frozen=True)
class Observation:
    """One tick of synthetic-friendly runner input.

    ``arrived`` and ``distance_to_target`` describe the previous follower
    command (there is none yet on the tick a route is planned), so the runner
    stays a pure state machine with no game dependencies.
    """

    now: float
    coordinates_ready: bool = False
    arrived: bool = False
    distance_to_target: float | None = None
    black_screen: bool = False


@dataclass(frozen=True)
class Directive:
    """What the live loop must do after a runner tick.

    ``reset_coordinates``, ``graph_changed``, and ``needs_replan`` are
    one-shot edges: they are reported once, on the tick the corresponding
    transition happened.
    """

    state: str
    leg_index: int
    leg: Leg
    status: str
    release_keys: bool
    hold_forward: bool
    suppress_coordinate_loss: bool
    reset_coordinates: bool
    graph_changed: bool
    needs_replan: bool
    failure: str | None


class MissionRunner:
    """Pure mission/leg state machine fed with per-tick observations.

    States and transitions:
      ACQUIRING        start state; waiting for 5 stable coordinate samples.
                       -> DRIVING on coordinate lock
                       -> FAILED after reacquire_timeout without a lock
      DRIVING          following the planned route for the current leg.
                       -> ENTERING_TUNNEL on arrival at a drive-through target
                       -> DRIVING (next leg) on arrival at a normal target
                       -> TRANSITION on black screen if the leg is
                          drive-through (arrival radius can be skipped)
                       -> FAILED on black screen otherwise (unplanned
                          teleport), or after stuck_timeout without progress
      ENTERING_TUNNEL  holding forward into the tunnel mouth.
                       -> TRANSITION on black screen (leg advances)
                       -> FAILED after stuck_timeout without a black screen
      TRANSITION       zone loading; coordinates reset, next graph loads,
                       coordinate loss is expected during transition_grace.
                       -> DRIVING on coordinate lock in the new zone
                       -> FAILED after reacquire_timeout without a lock
      DONE             past the final leg of a non-cycling mission.
      FAILED           all keys released; ``failure`` explains why.
    """

    ACQUIRING = "ACQUIRING"
    DRIVING = "DRIVING"
    ENTERING_TUNNEL = "ENTERING TUNNEL"
    TRANSITION = "TRANSITION"
    DONE = "DONE"
    FAILED = "FAILED"

    STATUS = {
        ACQUIRING: "WAITING FOR COORDINATES",
        DRIVING: "DRIVING",
        ENTERING_TUNNEL: "ENTERING TUNNEL",
        TRANSITION: "TRANSITION - WAITING FOR COORDINATES",
        DONE: "MISSION COMPLETE",
        FAILED: "FAILED",
    }

    def __init__(
        self,
        mission: Mission,
        *,
        reacquire_timeout: float = REACQUIRE_TIMEOUT_S,
        stuck_timeout: float = STUCK_TIMEOUT_S,
        transition_grace: float = TRANSITION_GRACE_S,
        progress_epsilon: float = 1.0,
    ) -> None:
        self.mission = mission
        self.reacquire_timeout = reacquire_timeout
        self.stuck_timeout = stuck_timeout
        self.transition_grace = transition_grace
        self.progress_epsilon = progress_epsilon
        self.state = self.ACQUIRING
        self.leg_index = 0
        self.failure: str | None = None
        self.state_entered: float | None = None
        self._best_distance: float | None = None
        self._last_progress: float | None = None
        self._pending: set[str] = set()

    @property
    def leg(self) -> Leg:
        return self.mission.legs[self.leg_index]

    def _describe_leg(self) -> str:
        return (
            f"leg {self.leg_index + 1}/{len(self.mission.legs)} "
            f"({self.leg.description})"
        )

    def _enter(self, state: str, now: float) -> None:
        self.state = state
        self.state_entered = now
        if state == self.DRIVING:
            self._best_distance = None
            self._last_progress = now

    def _fail(self, reason: str, now: float) -> None:
        self.failure = reason
        self._enter(self.FAILED, now)

    def _advance(self, now: float, *, via_transition: bool) -> None:
        next_index = self.leg_index + 1
        if next_index >= len(self.mission.legs):
            if self.mission.cycle_from is None:
                self._enter(self.DONE, now)
                return
            next_index = self.mission.cycle_from
        previous_graph = self.leg.graph_name
        self.leg_index = next_index
        self._pending.add("replan")
        if self.leg.graph_name != previous_graph:
            self._pending.add("graph")
        if via_transition:
            # The coordinate frame changed zones: clear samples and heading
            # cache, and wait for 5 fresh stable samples before planning.
            self._pending.add("reset")
            self._enter(self.TRANSITION, now)
        else:
            self._enter(self.DRIVING, now)

    def _note_progress(self, observation: Observation) -> None:
        if observation.distance_to_target is None:
            return
        if (
            self._best_distance is None
            or observation.distance_to_target
            < self._best_distance - self.progress_epsilon
        ):
            self._best_distance = observation.distance_to_target
            self._last_progress = observation.now

    def update(self, observation: Observation) -> Directive:
        now = observation.now
        if self.state in (self.DONE, self.FAILED):
            return self._directive(observation, release_keys=True)
        if self.state_entered is None:
            self.state_entered = now
            self._last_progress = now

        release_keys = False
        if self.state in (self.ACQUIRING, self.TRANSITION):
            if observation.coordinates_ready:
                self._enter(self.DRIVING, now)
            elif now - self.state_entered >= self.reacquire_timeout:
                release_keys = True
                self._fail(
                    "no coordinate lock within "
                    f"{self.reacquire_timeout:.0f}s on {self._describe_leg()}",
                    now,
                )
        elif self.state == self.DRIVING:
            if observation.black_screen:
                release_keys = True
                if self.leg.drive_through:
                    # The tunnel can trigger before the arrival radius does.
                    self._advance(now, via_transition=True)
                else:
                    self._fail(
                        "unexpected zone transition (black screen) while "
                        f"driving {self._describe_leg()}",
                        now,
                    )
            elif observation.arrived:
                if self.leg.drive_through:
                    self._enter(self.ENTERING_TUNNEL, now)
                else:
                    self._advance(now, via_transition=False)
            else:
                self._note_progress(observation)
                if now - self._last_progress >= self.stuck_timeout:
                    release_keys = True
                    self._fail(
                        f"no progress for {self.stuck_timeout:.0f}s on "
                        f"{self._describe_leg()}",
                        now,
                    )
        elif self.state == self.ENTERING_TUNNEL:
            if observation.black_screen:
                release_keys = True
                self._advance(now, via_transition=True)
            elif now - self.state_entered >= self.stuck_timeout:
                release_keys = True
                self._fail(
                    "tunnel entry never produced a zone transition on "
                    f"{self._describe_leg()}",
                    now,
                )

        if self.state in (self.DONE, self.FAILED):
            release_keys = True
        return self._directive(observation, release_keys=release_keys)

    def _directive(
        self, observation: Observation, *, release_keys: bool
    ) -> Directive:
        in_grace = (
            self.state == self.TRANSITION
            and self.state_entered is not None
            and observation.now - self.state_entered <= self.transition_grace
        )
        directive = Directive(
            state=self.state,
            leg_index=self.leg_index,
            leg=self.leg,
            status=self.STATUS[self.state],
            release_keys=release_keys,
            hold_forward=self.state == self.ENTERING_TUNNEL,
            suppress_coordinate_loss=(
                self.state == self.ENTERING_TUNNEL or in_grace
            ),
            reset_coordinates="reset" in self._pending,
            graph_changed="graph" in self._pending,
            needs_replan="replan" in self._pending,
            failure=self.failure,
        )
        self._pending.clear()
        return directive


def loopylane_loop() -> Mission:
    """TTC playground -> Loopy Lane, then shuttle the street until Escape."""
    return Mission(
        name="loopylane-loop",
        legs=(
            # The playground has no cogs and toon nametags could
            # false-positive the detector, so avoidance stays off here.
            Leg(
                "ttc",
                LabelTarget("loopylane"),
                drive_through=True,
                avoidance=False,
            ),
            Leg("loopylane", AdjacentTarget("mml-tunnel")),
            Leg("loopylane", AdjacentTarget("ttc-tunnel")),
        ),
        cycle_from=1,
    )


MISSIONS = {"loopylane-loop": loopylane_loop}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mission",
        default="loopylane-loop",
        choices=sorted(MISSIONS),
        help="mission name from the registry (default: %(default)s)",
    )
    parser.add_argument("--graph", type=Path, default=Path("graphs.json"))
    parser.add_argument("--window", default="Toontown Rewritten")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--f1-settle",
        type=float,
        default=0.01,
        help="seconds to wait after each F1 refresh before capturing",
    )
    parser.add_argument(
        "--no-f1-refresh",
        action="store_true",
        help="disable automatic F1 coordinate-panel refresh",
    )
    parser.add_argument(
        "--no-visualization",
        action="store_true",
        help="disable the live mission dashboard window",
    )
    parser.add_argument(
        "--no-cog-detection",
        action="store_true",
        help="disable the YOLO nametag detector entirely",
    )
    parser.add_argument(
        "--no-cog-avoidance",
        action="store_true",
        help="detect and visualize cogs without modifying steering",
    )
    parser.add_argument(
        "--cog-every",
        type=int,
        default=1,
        help="run cog inference every N loop iterations (default: %(default)s)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--countdown", type=int, default=3)
    args = parser.parse_args()
    if args.cog_every < 1:
        parser.error("--cog-every must be at least 1")

    mission = MISSIONS[args.mission]()
    capture = DXCamCapture(args.window)
    # CogTracker initializes CUDA; on hybrid Intel/NVIDIA laptops that must
    # happen after DXCam has bound Desktop Duplication (see demo_nametag_yolo).
    cog = CogPipeline(
        enabled=not args.no_cog_detection,
        every=args.cog_every,
        steer=not args.no_cog_avoidance,
    )

    graphs: dict[str, nx.Graph] = {}
    planners: dict[str, GraphPlanner] = {}
    for name in sorted({leg.graph_name for leg in mission.legs}):
        graphs[name] = load_named_graph(args.graph, name)
        planners[name] = GraphPlanner(graphs[name])
    # Resolve every leg target now so a bad mission fails before any key is
    # pressed (adjacent waypoints are looked up from the loaded graphs).
    targets = [
        leg.target.resolve(graphs[leg.graph_name]) for leg in mission.legs
    ]

    runner = MissionRunner(mission)
    visualizer = (
        None
        if args.no_visualization
        else GraphVisualizer(graphs[mission.legs[0].graph_name])
    )
    window_title = f"Mission: {mission.name}"
    perception = Perception(
        capture,
        f1_refresh=not args.no_f1_refresh,
        f1_settle=args.f1_settle,
    )
    controller = KeyController(enabled=not args.dry_run)

    print(f"Mission {mission.name}: {len(mission.legs)} legs.")
    for index, leg in enumerate(mission.legs):
        marker = ""
        if mission.cycle_from is not None and index >= mission.cycle_from:
            marker = " [cycles]"
        print(f"  {index + 1}. {leg.description}{marker}")
    if cog.mode == "AVOID":
        print(
            f"Cog avoidance is active (inference every {args.cog_every} "
            "frame(s)) on legs that allow it."
        )
    elif cog.mode == "DETECT ONLY":
        print("Cog detection is active; avoidance is visual-only.")
    else:
        print("Cog detection is off.")
    print("Focus Toontown; F1 coordinate refresh is automatic.")
    print("Escape is the emergency stop.")

    follower: PathFollower | None = None
    route = None
    command: ControlCommand | None = None
    position = None
    heading = None
    smoothed_coordinate = None
    avoidance = None
    cog_view_frame = None
    last_report = 0.0
    printed_leg = -1
    stop_reason = "Stopped."
    view_status = "WAITING FOR COORDINATES"

    if visualizer is not None:
        cv.namedWindow(window_title, cv.WINDOW_NORMAL)
        cv.imshow(window_title, visualizer.render(status=view_status))
        cv.waitKey(1)
    for remaining in range(args.countdown, 0, -1):
        print(f"Starting in {remaining}...")
        time.sleep(1)

    pg.PAUSE = 0
    frame_period = 1.0 / max(args.fps, 1.0)
    capture.start_stream(target_fps=round(max(args.fps, 1.0)))
    emergency_stop = EmergencyStop()
    try:
        while True:
            if emergency_stop.poll(False) == EmergencyStop.STOP:
                stop_reason = "Emergency stop."
                break
            started = time.perf_counter()
            perceived = perception.read()
            now = time.monotonic()
            directive = runner.update(
                Observation(
                    now=now,
                    coordinates_ready=perceived.fix.ready,
                    arrived=command is not None and command.arrived,
                    distance_to_target=(
                        command.distance_to_target
                        if command is not None
                        else None
                    ),
                    black_screen=is_black_screen(perceived.frame),
                )
            )
            if directive.release_keys:
                controller.stop()
            if directive.reset_coordinates:
                perception.reset()
                cog.reset()
                position = heading = None
                smoothed_coordinate = None
                avoidance = None
                cog_view_frame = None
            if directive.needs_replan:
                follower = None
                route = None
                command = None
            if directive.graph_changed and visualizer is not None:
                visualizer.graph = graphs[directive.leg.graph_name]
                visualizer.refresh(recalculate_viewport=True)
            if directive.failure is not None:
                stop_reason = (
                    "MISSION FAILED (candidate for FAILURE_MODES.md): "
                    f"{directive.failure}"
                )
                break
            if directive.state == MissionRunner.DONE:
                stop_reason = "Mission complete."
                break

            leg = directive.leg
            if directive.leg_index != printed_leg:
                print(
                    f"Leg {directive.leg_index + 1}/{len(mission.legs)}: "
                    f"{leg.description}"
                )
                printed_leg = directive.leg_index

            if perceived.fix.lost and not directive.suppress_coordinate_loss:
                controller.stop()
            if perceived.fix.ready:
                position = perceived.fix.position
                heading = perceived.fix.heading
                smoothed_coordinate = perceived.fix.smoothed

            base_status = directive.status
            if directive.state == MissionRunner.DRIVING:
                if perceived.fix.ready:
                    if follower is None:
                        try:
                            route = planners[leg.graph_name].plan(
                                position,
                                target_id=targets[directive.leg_index],
                            )
                        except ValueError as error:
                            controller.stop()
                            stop_reason = (
                                "MISSION FAILED (candidate for "
                                "FAILURE_MODES.md): cannot plan "
                                f"{leg.description}: {error}"
                            )
                            break
                        follower = PathFollower(route.points)
                        print(
                            f"Route {route.node_ids}; start snap "
                            f"{route.start_distance:.1f} units"
                        )
                    command = follower.update(position, heading)
                    if leg.avoidance and cog.active:
                        avoidance = cog.update(perceived.frame)
                        cog_view_frame = perceived.frame
                        command = cog.bias(follower, command, avoidance)
                    else:
                        avoidance = None
                    controller.apply(command)
                    base_status = "DRY RUN" if args.dry_run else "DRIVING"
                    if (
                        avoidance is not None
                        and avoidance.engaged
                        and cog.steer
                    ):
                        base_status += " | AVOIDING"
                    if perceived.fix.used_cached_heading:
                        base_status += " | HEADING CACHED"
                else:
                    base_status = perceived.fix.status
            elif directive.state == MissionRunner.ENTERING_TUNNEL:
                # Hold forward into the tunnel mouth, steering toward the
                # tunnel node, until the loading screen goes black. On
                # coordinate loss the last known pose keeps the keys held.
                if position is not None and heading is not None:
                    tunnel_position = tuple(
                        graphs[leg.graph_name].nodes[
                            targets[directive.leg_index]
                        ]["pos"]
                    )
                    command = drive_toward_command(
                        position, heading, tunnel_position
                    )
                    controller.apply(command)

            view_status = (
                f"LEG {directive.leg_index + 1}/{len(mission.legs)} "
                f"{leg.description} | {base_status}"
            )
            if (
                command is not None
                and position is not None
                and heading is not None
                and now - last_report >= 0.25
            ):
                cog_report = ""
                if avoidance is not None:
                    cog_report = (
                        f" threat={avoidance.total_threat:.2f} "
                        f"bias={avoidance.heading_bias:+.1f}"
                    )
                    if not avoidance.forward_allowed:
                        cog_report += " FWD-BLOCKED"
                print(
                    f"[{directive.leg_index + 1}/{len(mission.legs)} "
                    f"{directive.status}] "
                    f"pos=({position[0]:.1f}, {position[1]:.1f}) "
                    f"heading={heading:.1f} "
                    f"error={command.heading_error:+.1f} "
                    f"remaining={command.distance_to_target:.1f}{cog_report}"
                )
                last_report = now

            if visualizer is not None:
                loop_ms = (time.perf_counter() - started) * 1000.0
                if cog.mode == "OFF" or leg.avoidance:
                    cog_mode = cog.mode
                else:
                    cog_mode = f"{cog.mode} (OFF THIS LEG)"
                image = visualizer.render(
                    route=route,
                    position=position,
                    game_heading=heading,
                    command=command,
                    status=view_status,
                    coordinate_frame=perceived.coordinate_frame,
                    coordinate_result=perceived.coordinate_result,
                    raw_coordinate=perceived.fix.raw,
                    smoothed_coordinate=smoothed_coordinate,
                    key_state=controller.state,
                    loop_ms=loop_ms,
                    cog_frame=cog_view_frame,
                    cog_state=avoidance,
                    cog_inference_ms=cog.inference_ms,
                    cog_mode=cog_mode,
                )
                cv.imshow(window_title, image)
                cv.waitKey(1)

            elapsed = time.perf_counter() - started
            if elapsed < frame_period:
                time.sleep(frame_period - elapsed)
    except KeyboardInterrupt:
        stop_reason = "Interrupted."
    finally:
        controller.stop()
        capture.stop_stream()
        if visualizer is not None:
            cv.destroyWindow(window_title)
    print(stop_reason)


if __name__ == "__main__":
    main()
