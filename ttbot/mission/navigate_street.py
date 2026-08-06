"""Live street graph traversal with screen-space cog avoidance.

Run this command, then focus the game during the countdown. The script refreshes
the F1 coordinate panel automatically. Press Escape at any time to release all
movement keys.

The YOLO nametag detector runs while driving and biases steering away from
cogs on the fixed planned route (no replanning). ``--no-cog-avoidance`` keeps
detection and visualization but removes the steering effect;
``--no-cog-detection`` disables the detector entirely; ``--cog-every N`` runs
inference only every Nth loop iteration. ``--ghost-danger`` opts into
decaying ghost-threat memory for vanished detections (off by default).

``--street`` selects any graph from graphs.json (default: ``loopylane``).
``--target`` accepts a node label (``mml-tunnel``) or a door's building name
(``Shortle Cafe``, case-insensitive).

Examples:
  python navigate_street.py --target mml-tunnel
  python navigate_street.py --target "Shortle Cafe" --dry-run
  python navigate_street.py --street seaweedstreet --target dd-tunnel
  python navigate_street.py --node 8 --dry-run
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

from ttbot.paths import GRAPHS_JSON

import cv2 as cv
import networkx as nx

from ttbot.perception.coordinate_detector import (
    COORD_DETECTOR_PROFILES,
    DEFAULT_COORD_PROFILE,
)
from ttbot.perception.dead_reckoning import MAX_BLIND_SECONDS, DeadReckoner
from ttbot.navigation.door_avoidance import DoorGuard
from ttbot.capture.backends import BACKENDS, DEFAULT_BACKEND, create_capture
from ttbot.input import backends as input_backends
from ttbot.input.backends import create_input
from ttbot.input.backends import BACKENDS as INPUT_BACKENDS
from ttbot.input.backends import DEFAULT_BACKEND as DEFAULT_INPUT_BACKEND
from ttbot.navigation.graph_io import load_graph as load_named_graph
from ttbot.navigation.graph_io import serialise_graph
from ttbot.navigation.live_graph_editor import LiveGraphEditor
from ttbot.navigation.navigation import ControlCommand, GraphPlanner, PathFollower
from ttbot.dashboard.navigation_visualizer import GraphVisualizer

# Shared live-runtime machinery; re-exported here so existing imports (and
# test_navigate_street) keep working unchanged.
from ttbot.navigation.cog_avoidance import AvoidanceState
from ttbot.mission.street_runtime import (  # noqa: F401
    COORDINATE_FRAME_SIZE,
    CogPipeline,
    EmergencyStop,
    GlobalHotkeys,
    HeadingCache,
    KeyController,
    Perception,
    add_record_arguments,
    apply_heading_bias,
    bias_and_guard,
    build_recorder,
    build_steering_context,
    door_guard_record,
    export_annotated_after_run,
    circular_mean,
    escape_pressed,
    keep_window_on_top,
    parse_f1_settle,
    resolve_target_node,
)


STREET_GRAPH = "loopylane"
DEFAULT_TARGET = "mml-tunnel"


def load_graph(path: Path, name: str = STREET_GRAPH) -> nx.Graph:
    """Load one world-coordinate navigation graph from graphs.json."""
    return load_named_graph(path, name)


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser (factory so tests can parse without running)."""
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--target",
        default=DEFAULT_TARGET,
        help="node label or door building name (default: %(default)s)",
    )
    target.add_argument("--node", type=int, help="navigate to a graph node ID")
    target.add_argument(
        "--target-door",
        type=int,
        metavar="NODE_ID",
        help="route to a door node (final leg is a corridor->door approach); "
        "on arrival the toon keeps walking forward briefly to enter it",
    )
    parser.add_argument(
        "--door-walk-in",
        type=float,
        default=0.7,
        help="seconds to hold forward after reaching a door target so the "
        "toon walks onto the doormat (default: %(default)s)",
    )
    parser.add_argument(
        "--street",
        default=STREET_GRAPH,
        help="graph name in graphs.json (default: %(default)s)",
    )
    parser.add_argument("--graph", type=Path, default=GRAPHS_JSON)
    parser.add_argument("--window", default="Toontown Rewritten")
    parser.add_argument(
        "--capture-backend",
        choices=BACKENDS,
        default=DEFAULT_BACKEND,
        help=(
            "how to read the screen (default: %(default)s). 'wgc' reads the "
            "game window's own frames and keeps working with other windows on "
            "top of it; 'dxcam' duplicates a rectangle of the desktop and goes "
            "blind when anything covers the game. Neither can read a MINIMISED "
            "window"
        ),
    )
    parser.add_argument(
        "--input-backend",
        choices=INPUT_BACKENDS,
        default=DEFAULT_INPUT_BACKEND,
        help=(
            "how synthetic keys and clicks reach the game (default: "
            "%(default)s). 'posted' addresses the game's window directly, so "
            "the run never has to hold the foreground and you can use the "
            "computer while it plays; 'foreground' is pyautogui, which lands "
            "in whatever window has focus and is what every run before "
            "2026-08-06 used. With 'posted', keep the MOUSE off the game "
            "window: real pointer motion still reaches it and can move the "
            "click target out from under a click"
        ),
    )
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--capture-fps",
        type=float,
        default=120.0,
        help="rate the dxcam thread samples the screen at (default: "
        "%(default)s); deliberately above --fps to bound how stale the frame "
        "the loop acts on can be",
    )
    parser.add_argument(
        "--f1-settle",
        type=parse_f1_settle,
        default=0.01,
        help="seconds to wait after each F1 refresh before capturing, "
        "or 'auto' to wait for the first frame presented after the press",
    )
    parser.add_argument(
        "--no-f1-refresh",
        action="store_true",
        help="disable automatic F1 coordinate-panel refresh",
    )
    parser.add_argument(
        "--dead-reckoning",
        type=float,
        default=MAX_BLIND_SECONDS,
        metavar="SECONDS",
        help="how long to keep driving on a pose estimated from the held "
        "keys when the coordinate panel goes unreadable or reads a "
        "teleport (default: %(default)s; 0 disables the bridge)",
    )
    parser.add_argument(
        "--no-visualization",
        action="store_true",
        help="disable the live Loopy Lane graph window",
    )
    parser.add_argument(
        "--edit",
        action="store_true",
        help="start with live graph editing enabled (driving is paused)",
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
        "--no-cog-classify",
        action="store_true",
        help="do not name detected cogs on the dashboard (skips the nametag "
        "classifier and its ~2.3 ms per tag read; the COG LOG panel then "
        "counts sightings without identifying them)",
    )
    parser.add_argument(
        "--cog-every",
        type=int,
        default=1,
        help="run cog inference every N loop iterations (default: %(default)s)",
    )
    parser.add_argument(
        "--ghost-danger",
        action="store_true",
        help="keep a decaying memory of vanished cog detections (including "
        "blind-spot pessimism for a closing cog that vanishes into the F1 "
        "info bubble) and let it continue to steer/block; off by default "
        "since it can cause unwanted steering",
    )
    parser.add_argument(
        "--home-cog",
        metavar="NAME|DEPT|any",
        default=None,
        help="HOMING: deliberately steer INTO a cog to start a battle instead "
        "of avoiding it. Pass a cog name (e.g. Flunky), a department (e.g. "
        "Lawbot, matching any of its eight cogs) or 'any' for the nearest "
        "cog whatever it is. Optional min level via --home-min-level. The route "
        "still provides corridor context; the locked target overrides the "
        "pull. (For defeat-cog tasks; battle entry itself is the mission FSM.)",
    )
    parser.add_argument(
        "--home-min-level",
        type=int,
        default=None,
        help="with --home-cog, require the read level to be at least this "
        "(unreliable — see NAMETAG_YOLO.md; usually leave unset)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--countdown", type=int, default=3)
    parser.add_argument(
        "--coord-detector",
        choices=sorted(COORD_DETECTOR_PROFILES),
        default=DEFAULT_COORD_PROFILE,
        help="which F1-panel reader to run (default: %(default)s; 'shipped' "
        "restores the pre-2026-08-06 binary glyph matcher -- see "
        "navigate_mission --help and tools/ab_coordinate_detector.py)",
    )
    add_record_arguments(parser)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.cog_every < 1:
        parser.error("--cog-every must be at least 1")
    if args.edit and args.no_visualization:
        parser.error("--edit requires the graph visualization")

    capture = create_capture(args.capture_backend, args.window)
    # One backend per PROCESS: a run that posted its arrow keys and
    # clicked with pyautogui would drive a background window and click
    # at the foreground. Installed here because it needs the hwnd.
    input_backends.install(create_input(
        args.input_backend, capture.hwnd, dry_run=args.dry_run))
    # CogTracker initializes CUDA; on hybrid Intel/NVIDIA laptops that must
    # happen after DXCam has bound Desktop Duplication (see demo_nametag_yolo).
    cog = CogPipeline(
        enabled=not args.no_cog_detection,
        every=args.cog_every,
        steer=not args.no_cog_avoidance,
        ghost_memory=args.ghost_danger,
        classify=not args.no_cog_classify,
    )
    if args.home_cog is not None:
        # Through the same vocabulary translation the task path uses, so a
        # department or a plural works here too and the flag stays a faithful
        # control for the task-driven hunt (FM-14).
        from ttbot.tasks.task_resolver import homing_spec

        label, names = homing_spec(args.home_cog)
        cog.set_home_target(
            label, min_level=args.home_min_level, names=names or None
        )
        print(
            f"HOMING armed: steering into '{label}'"
            + (f" (any of {len(names)} cogs)" if names else "")
            + (
                f" (level >= {args.home_min_level})"
                if args.home_min_level is not None
                else ""
            )
        )
    graph = load_graph(args.graph, args.street)
    planner = GraphPlanner(graph)
    visualizer = None if args.no_visualization else GraphVisualizer(graph)
    editor = (
        None
        if visualizer is None
        else LiveGraphEditor(
            graph,
            visualizer,
            args.graph,
            args.street,
            active=args.edit,
        )
    )

    def route_target_id():
        if args.target_door is not None:
            return args.target_door
        if args.node is not None:
            return args.node
        return resolve_target_node(graph, args.target)
    controller = KeyController(enabled=not args.dry_run)
    # Before Perception: the dead-reckoning bridge integrates the keys this
    # controller is holding, so it needs the controller to exist first.
    perception = Perception(
        capture,
        f1_refresh=not args.no_f1_refresh,
        f1_settle=args.f1_settle,
        coord_profile=args.coord_detector,
        dead_reckoning=(
            None
            if args.dead_reckoning <= 0
            else DeadReckoner(max_seconds=args.dead_reckoning)
        ),
        key_state=lambda: controller.motion,
    )
    recorder = build_recorder(
        args,
        entry_point="navigate_street",
        graphs=[args.street],
        # Snapshot the driven graph so replay --rerun can rebuild corridor
        # geometry for the gap planner's SteeringContext.
        graph_snapshots={args.street: serialise_graph(graph)},
        panel_roi=perception.reader.roi,
        coord_detector=perception.reader.profile,
    )
    # World-space keep-out around every non-target shop door (recording
    # 20260722-110407: a doormat auto-opened and pulled the toon inside).
    door_guard = DoorGuard()
    follower: PathFollower | None = None
    route = None
    last_report = 0.0
    position = None
    heading = None
    command = None
    unbiased_command = None
    view_status = None
    smoothed_coordinate = None
    avoidance: AvoidanceState | None = None
    cog_view_frame = None
    window_title = f"{args.street} Navigation"
    editor_hotkeys = GlobalHotkeys()
    editor_interacted = False
    view_render_args: dict[str, object] = {}

    def show_editor() -> None:
        if visualizer is None or editor is None:
            return
        image = visualizer.render(**view_render_args)
        cv.imshow(window_title, editor.render_overlay(image))

    def editor_mouse_callback(
        event: int,
        x: int,
        y: int,
        flags: int,
        parameter: object = None,
    ) -> None:
        nonlocal editor_interacted
        if editor is None:
            return
        editor.mouse_callback(event, x, y, flags, parameter)
        editor_interacted = True

    def apply_editor_key(key: int) -> None:
        nonlocal command, follower, planner, route
        if editor is None:
            return
        was_editing = editor.active
        editor.handle_key(key, position)
        reconcile_editor_mode(was_editing)

    def reconcile_editor_mode(was_editing: bool) -> None:
        nonlocal command, follower, planner, route, avoidance
        nonlocal unbiased_command
        if editor is None or editor.active == was_editing:
            return

        controller.stop()
        follower = None
        route = None
        command = None
        unbiased_command = None
        avoidance = None
        cog.reset()
        door_guard.reset()
        if not editor.active:
            try:
                planner = GraphPlanner(graph)
                planner.resolve_target(target_id=route_target_id())
            except (ValueError, nx.NetworkXException) as error:
                editor.active = True
                editor.message = f"Cannot drive: {error}"

    print(f"Navigating street graph {args.street}.")
    if cog.mode == "AVOID":
        print(f"Cog avoidance is active (inference every {args.cog_every} frame(s)).")
    elif cog.mode == "DETECT ONLY":
        print("Cog detection is active; avoidance is visual-only.")
    else:
        print("Cog detection is off.")
    print("Focus Toontown; F1 coordinate refresh is automatic.")
    print("Escape is the emergency stop.")
    if visualizer is not None:
        cv.namedWindow(window_title, cv.WINDOW_NORMAL)
        cv.resizeWindow(window_title, visualizer.width, visualizer.height)
        cv.setMouseCallback(window_title, editor_mouse_callback)
        show_editor()
        cv.waitKey(1)
        if not keep_window_on_top(window_title):
            print("Warning: could not pin the dashboard window on top.")
    for remaining in range(args.countdown, 0, -1):
        print(f"Starting in {remaining}...")
        time.sleep(1)

    frame_period = 1.0 / max(args.fps, 1.0)
    # Decoupled from the loop rate on purpose -- see the same call in
    # navigate_mission.main for the latency measurements behind it.
    capture.start_stream(target_fps=round(max(args.capture_fps, args.fps, 1.0)))
    emergency_stop = EmergencyStop()

    def walk_into_door(command: ControlCommand, seconds: float) -> None:
        """Hold forward for ``seconds`` to step the toon onto the doormat.

        The follower arrives just shy of the door (the door node has a
        zero-size arrival area); a short straight walk-in carries the toon
        onto the mat. In --dry-run the controller is disabled so no keys are
        emitted, but the delay is still honored for realism.
        """
        if seconds <= 0.0:
            return
        walk = replace(
            command, forward=True, left=False, right=False, arrived=False
        )
        controller.apply(walk)
        time.sleep(seconds)
        controller.stop()

    def record_this_tick() -> None:
        """Additive --record hook: snapshot the tick that just ran."""
        if recorder is None:
            return
        recorder.record_tick(
            frame=tick_frame,
            status=view_status,
            fix=tick_fix,
            position=position,
            heading=heading,
            route_node_ids=route.node_ids if route is not None else None,
            command=command,
            command_unbiased=unbiased_command,
            avoidance=avoidance,
            keys=controller.state,
            cog_inference_ms=cog.inference_ms,
            loop_ms=(time.perf_counter() - started) * 1000.0,
            door_guard=door_guard_record(
                tick_door, shaped=tick_door_shaped, masked=tick_door_masked
            ),
        )

    try:
        while True:
            stop_action = emergency_stop.poll(
                editor is not None and editor.label_buffer is not None
            )
            if stop_action == EmergencyStop.STOP:
                break
            if stop_action == EmergencyStop.CANCEL_LABEL:
                apply_editor_key(27)
            started = time.perf_counter()
            label_started_this_loop = False
            tick_frame = None
            tick_fix = None
            tick_door = None
            tick_door_shaped = tick_door_masked = False
            if editor is not None:
                global_keys = editor_hotkeys.poll()
                # Label characters belong to the focused graph window. Polling
                # still updates hotkey edge state so letters typed in a label
                # do not fire as commands afterward.
                if editor.label_buffer is None:
                    for key in global_keys:
                        if editor.active or (key & 0xFF) in (ord("e"), ord("E")):
                            label_was_inactive = editor.label_buffer is None
                            apply_editor_key(key)
                            if (
                                (key & 0xFF)
                                in (ord("l"), ord("L"), ord("b"), ord("B"))
                                and label_was_inactive
                                and editor.label_buffer is not None
                            ):
                                label_started_this_loop = True
            editing_label = (
                editor is not None and editor.label_buffer is not None
            )
            # While a label or building name is being typed, driving is
            # paused, so skip the F1 refresh, capture, and OCR; the tight
            # loop keeps typed characters responsive.
            if not editing_label:
                perceived = perception.read()
                frame = perceived.frame
                tick_frame = frame
                tick_fix = perceived.fix
                coordinate_frame = perceived.coordinate_frame
                coordinate_result = perceived.coordinate_result
                raw_coordinate = perceived.fix.raw
                used_cached_heading = perceived.fix.used_cached_heading
                view_status = perceived.fix.status
                if perceived.fix.lost:
                    controller.stop()
                cog_updated = False

                if perceived.fix.ready:
                    position = perceived.fix.position
                    heading = perceived.fix.heading
                    smoothed_coordinate = perceived.fix.smoothed
                    if editor is not None and editor.active:
                        controller.stop()
                        command = None
                        view_status = "EDITING GRAPH | DRIVING PAUSED"
                    else:
                        if follower is None:
                            try:
                                route = planner.plan(
                                    position,
                                    target_id=route_target_id(),
                                )
                            except ValueError as error:
                                controller.stop()
                                command = None
                                view_status = f"CANNOT PLAN: {error}"
                                now = time.monotonic()
                                if now - last_report >= 2.0:
                                    print(f"Cannot plan: {error}")
                                    last_report = now
                            else:
                                follower = PathFollower(
                                    route.points,
                                    corridors=route.corridors,
                                    node_areas=route.node_areas,
                                )
                                print(
                                    f"Route {route.node_ids}; start snap "
                                    f"{route.start_distance:.1f} units"
                                )

                    if (
                        follower is not None
                        and (editor is None or not editor.active)
                    ):
                        command = follower.update(position, heading)
                        unbiased_command = command
                        tick_door = door_guard.assess(
                            graph, position, heading, target=route.target
                        )
                        if cog.active:
                            # The gap planner sees the toon's pose, the
                            # route pull, corridor walls, and nearby doors.
                            avoidance = cog.update(
                                frame,
                                build_steering_context(
                                    follower, command, position, heading,
                                    tick_door,
                                ),
                            )
                            cog_view_frame = frame
                            cog_updated = True
                        steering = bias_and_guard(
                            cog, follower, command, avoidance, tick_door
                        )
                        command = steering.command
                        tick_door_shaped = steering.shaped
                        tick_door_masked = steering.masked
                        controller.apply(command)
                        view_status = "DRY RUN" if args.dry_run else "DRIVING"
                        if (
                            avoidance is not None
                            and avoidance.engaged
                            and not args.no_cog_avoidance
                        ):
                            view_status += " | AVOIDING"
                        if steering.intervened:
                            view_status += " | DOOR GUARD"
                        if used_cached_heading:
                            view_status += " | HEADING CACHED"
                        now = time.monotonic()
                        if now - last_report >= 0.25:
                            mode = "DRY RUN" if args.dry_run else "DRIVING"
                            cog_report = ""
                            if avoidance is not None:
                                cog_report = (
                                    f" threat={avoidance.total_threat:.2f} "
                                    f"bias={avoidance.heading_bias:+.1f}"
                                )
                                if not avoidance.forward_allowed:
                                    cog_report += " FWD-BLOCKED"
                            print(
                                f"{mode} pos=({position[0]:.1f}, {position[1]:.1f}) "
                                f"heading={heading:.1f} error={command.heading_error:+.1f} "
                                f"remaining={command.distance_to_target:.1f} "
                                f"segment={command.segment_index}{cog_report}"
                            )
                            last_report = now
                        if command.arrived:
                            controller.stop()
                            if graph.nodes[route.target].get("type") == "door":
                                # Doors need a walk-in: the arrival area sits a
                                # few units shy of the doormat, so hold forward
                                # briefly to step onto it. Transition detection
                                # is the mission layer's job; here we just log.
                                walk_into_door(command, args.door_walk_in)
                                print("Door reached.")
                            else:
                                print("Target reached.")
                            record_this_tick()
                            return

                # Cog perception needs only the frame; keep it alive even
                # when planning fails (or while not driving) so detection
                # can be evaluated anywhere — context-less: cogs-only.
                if (
                    perceived.fix.ready
                    and cog.active
                    and not cog_updated
                    and (editor is None or not editor.active)
                ):
                    avoidance = cog.update(frame)
                    cog_view_frame = frame

            if visualizer is not None:
                if not editing_label:
                    loop_ms = (time.perf_counter() - started) * 1000.0
                    editor.current_position = position
                    view_render_args = {
                        "route": route,
                        "position": position,
                        "game_heading": heading,
                        "command": command,
                        "status": view_status,
                        "coordinate_frame": coordinate_frame,
                        "coordinate_result": coordinate_result,
                        "raw_coordinate": raw_coordinate,
                        "smoothed_coordinate": smoothed_coordinate,
                        "key_state": controller.state,
                        "loop_ms": loop_ms,
                        "cog_frame": cog_view_frame,
                        "cog_state": avoidance,
                        "cog_inference_ms": cog.inference_ms,
                        "cog_mode": cog.mode,
                        "cog_sightings": cog.recent_cogs,
                        "cog_classify_ms": cog.identity_log.last_classify_ms,
                        "cog_classify_count": cog.identity_log.last_classify_count,
                        "cog_classify_enabled": cog.classify,
                    }
                show_editor()
                editor_interacted = False
                # E/N/S/L/Delete are handled globally above. Passing the same
                # event from HighGUI as well would toggle or mutate twice.
                reserved = {
                    ord("e"),
                    ord("E"),
                    ord("n"),
                    ord("N"),
                    ord("s"),
                    ord("S"),
                    ord("l"),
                    ord("L"),
                    ord("t"),
                    ord("T"),
                    ord("a"),
                    ord("A"),
                    ord("b"),
                    ord("B"),
                    3014656,
                    65535,
                }
                # Drain every queued HighGUI key event instead of consuming
                # one per loop iteration. With a single waitKeyEx per frame,
                # typed label characters queue up behind other events (the
                # automated F1 press lands in this queue while the graph
                # window is focused) and each waits a full capture/OCR cycle.
                needs_repaint = False
                while True:
                    editing_before_wait = editor.active
                    key = cv.waitKeyEx(1)
                    # waitKeyEx also pumps the Windows message loop: it runs
                    # queued mouse callbacks and actually paints any frame
                    # previously queued by show_editor()/imshow().
                    reconcile_editor_mode(editing_before_wait)
                    if editor_interacted:
                        editor_interacted = False
                        needs_repaint = True
                    if key < 0:
                        if needs_repaint:
                            show_editor()
                            needs_repaint = False
                            continue  # one more waitKeyEx pass paints it
                        break
                    needs_repaint = True
                    if label_started_this_loop and (key & 0xFF) in (
                        ord("l"),
                        ord("L"),
                        ord("b"),
                        ord("B"),
                    ):
                        # The physical keypress that just opened the label
                        # entry (seen via GetAsyncKeyState) also queued this
                        # HighGUI event. Drop exactly one copy so later typed
                        # l/b characters still reach the buffer.
                        label_started_this_loop = False
                        continue
                    if editor.label_buffer is not None or key not in reserved:
                        if editor.label_buffer is not None and key & 0xFF == 27:
                            # This Escape cancels the label; keep the same
                            # press from firing the emergency stop as well.
                            emergency_stop.consume_press()
                        apply_editor_key(key)
            record_this_tick()
            elapsed = time.perf_counter() - started
            if elapsed < frame_period:
                time.sleep(frame_period - elapsed)
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        controller.stop()
        capture.stop_stream()
        if recorder is not None:
            recorder.close()
        if visualizer is not None:
            cv.destroyWindow(window_title)
        export_annotated_after_run(args, recorder)
    print("Stopped.")


if __name__ == "__main__":
    main()
