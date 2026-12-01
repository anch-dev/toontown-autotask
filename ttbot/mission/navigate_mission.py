"""Multi-leg mission runner: chained street navigation across zone transitions.

A mission is an ordered list of legs; each leg names a graph, a target on it,
whether the leg drives through its target (tunnels: keep walking until the
loading screen), and whether cog avoidance is active. A mission may mark a
suffix of legs as a repeating cycle that runs until Escape.

The default mission, ``loopylane-loop``, starts anywhere in the Toontown
Central playground, drives into the Loopy Lane tunnel, then shuttles the
street's length between the waypoints beside the two tunnels until Escape.
``loopylane-shuttle`` is the same street shuttle alone, with no Toontown
Central leg, for when the toon is already standing on Loopy Lane.

Run it, focus the game during the countdown, and press Escape at any time to
release all movement keys. There is no recovery logic yet: entering the wrong
tunnel or losing coordinates ends the run with all keys released and a clear
console message.

Examples:
  python navigate_mission.py
  python navigate_mission.py --mission loopylane-loop --dry-run
  python navigate_mission.py --mission loopylane-shuttle
  python navigate_mission.py --no-cog-detection --fps 20
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field, replace
from math import atan2, degrees, dist as _point_dist, hypot
from pathlib import Path

from ttbot.paths import GRAPHS_JSON
from typing import Hashable, Sequence

import cv2 as cv
import networkx as nx
import numpy as np

# combat_vision imports only cv2/numpy/PIL (no paddle), so it is safe to
# load alongside the torch-based cog detector. find_panel is its cheapest
# reliable battle signal: one HSV threshold + connected components.
from ttbot.combat.combat_vision import find_panel
from ttbot.perception.dead_reckoning import MAX_BLIND_SECONDS, DeadReckoner
from ttbot.navigation.door_avoidance import DoorGuard
from ttbot.capture.backends import BACKENDS, DEFAULT_BACKEND, create_capture
from ttbot.input import backends as input_backends
from ttbot.input.backends import create_input
from ttbot.input.backends import BACKENDS as INPUT_BACKENDS
from ttbot.input.backends import DEFAULT_BACKEND as DEFAULT_INPUT_BACKEND
from ttbot.navigation.graph_io import (
    INTERIOR_EXIT_LABEL,
    load_graph as load_named_graph,
    serialise_graph,
)
from ttbot.mission.mission_contracts import (
    DEFAULT_HANDLERS,
    AnomalyDetector,
    AnomalyEvent,
    AnomalyKind,
    BotStatus,
    HandlerResult,
    PlanFailure,
    StateHandler,
    TickSnapshot,
    summarize_task,
    sprint_tap,
    wiggle_pulse,
    wiggle_sweep,
)
from ttbot.mission import auto_pilot
from ttbot.combat import battle_report
from ttbot.tasks import bot_init
from ttbot.tasks.bot_init import SOURCE_JSON, InitRunner as BotInitRunner
from ttbot.recovery import laff_recovery
from ttbot.recovery import lag_hold
from ttbot.dashboard import dashboard_ui
from ttbot.dashboard.dashboard_ui import DANGER as DASH_DANGER, WARN as DASH_WARN
from ttbot.tasks import preflight as preflight_mod
from ttbot.tasks.task_provider import NullTaskProvider, TaskProvider
from ttbot.navigation.field_follower import (
    FieldFollower,
    FieldFollowerConfig,
)
from ttbot.navigation.field_planner import (
    FieldUnreachable, hazard_cost)
from ttbot.navigation.navigation import (
    ControlCommand,
    ENTRANCE_TYPES,
    GraphPlanner,
    NodeArea,
    PathFollower,
    Point,
    distance,
    door_standoff,
    game_heading_to_math,
    signed_angle_error,
)
from ttbot.dashboard.navigation_visualizer import (
    GraphVisualizer,
    dashboard_click_toggles,
    toggle_runner,
)
from ttbot.mission.street_runtime import (
    CogPipeline,
    EmergencyStop,
    HeldKey,
    KeyController,
    Perception,
    add_flight_record_arguments,
    add_record_arguments,
    bias_and_guard,
    build_recorder,
    build_steering_context,
    door_guard_record,
    emit_event,
    emit_refusal,
    export_annotated_after_run,
    keep_window_on_top,
    pin_moment,
    parse_f1_settle,
    resolve_target_node,
    tap_key,
)

from ttbot.perception.coordinate_detector import (
    COORD_DETECTOR_PROFILES,
    DEFAULT_COORD_PROFILE,
)

# The indoor half of a building visit: the camera key, how many presses, and
# the action vocabulary the executor and the restock trip both speak.
from ttbot.indoor import indoor_visit
BLACK_SCREEN_THRESHOLD = 0.95
# The two book surveys the dashboard runs on one worker: the full INIT (map +
# gags + tasks pages, plus laff) and the tasks-page-only refresh a finished task
# triggers. They differ in what they are ALLOWED TO OVERWRITE, not just in cost
# — see start_task_refresh / apply_task_refresh.
SURVEY_FULL = "full"
SURVEY_TASKS = "tasks"

# Seconds INIT waits after the button click before its own first click. The
# user's click lands on the DASHBOARD, which takes focus; the survey's opening
# click then has to spend itself re-activating the game window instead of
# hitting the book, and the survey starts a page behind. The wait is taken on
# the survey worker, so the loop and the window keep ticking through it. Only
# INIT needs it -- the tasks-page refresh is triggered by the bot, with focus
# already where it belongs.
SURVEY_SETTLE = 0.5
# How often the live loop prints its rolling tick-cost line (see render_tick).
PERF_REPORT_S = 10.0
# How often the Tk status rows are rewritten. pump() still runs every tick, so
# the buttons stay responsive; only the text refresh is throttled.
STATUS_REFRESH_S = 0.2
REACQUIRE_TIMEOUT_S = 15.0
STUCK_TIMEOUT_S = 20.0
TRANSITION_GRACE_S = 2.0
# PathFollower normally declares an entrance reached within 7 units.  Entry
# steering deliberately ignores that arrival radius and keeps walking toward
# the entrance until a loading blackout appears.  If the toon misses the
# trigger, however, that same hold can carry it indefinitely across the map.
# Two arrival radii give the final push generous room (and avoid flapping on
# coordinate jitter) while still recognizing that the approach has escaped.
ENTRANCE_ESCAPE_DISTANCE = 14.0
# Coordinate-loss wiggle: after a zone entry the camera sits close to the
# toon, the F1 info bubble renders large and off-ROI, and OCR fails until the
# camera settles — which it only does once the toon MOVES (FM-3, recording
# 20260722-033228). Pulsing the forward key un-sticks it.
WIGGLE_AFTER_S = 1.5
WIGGLE_ON_S = 0.4
WIGGLE_OFF_S = 0.8
# A pure forward pulse only lurches the camera straight into whatever pinned
# it; layering a slow left/right sweep (sign of cos(2*pi*t/period)) makes the
# toon actually turn, which is what un-sticks the oversized F1 bubble. The
# direction flips every WIGGLE_TURN_PERIOD_S/2 seconds off observation.now, so
# it is fully deterministic with no extra state (FM-3, Part B2).
WIGGLE_TURN_PERIOD_S = 3.0
# The wiggle's first seconds are spent on a SPRINT DOUBLE-TAP instead of the
# pulse, because there is one cause of lost coordinates the pulse provably
# cannot cure: FM-16's shifted camera, where a battle the toon was joining ends
# before it gets in and the game leaves the camera in its zoomed-out sprinting
# pose. The F1 bubble then renders 0.6x and ~90 px low, entirely outside the
# calibrated ROI, and stays there — driving normally does not fix it, so the
# run goes blind until the reset chain gives up (live 2026-08-04,
# recordings/20260804-180412-flight: 1 of 489 frames parsed three rows).
# Sprinting is the only known cure and it works in one gesture. Straight ahead:
# the sweep is suppressed while sprinting, because a turn between the taps is
# not a double-tap. Free when the camera is fine — it is forward motion, which
# is what the wiggle was going to do anyway.
#
# The window is TWO gestures and no more. It costs the FM-3 pulse its first
# seconds, and FM-3's cure is specifically the left/right SWEEP ("what un-sticks
# the oversized F1 bubble", Part B2) — which a sprint must not do, since a turn
# between the taps is not a double-tap. Zone entries are constant and FM-16 is
# rare, so the specific cure gets two tries at the same budget
# ``localization_recovery`` gives itself, then hands back to the general one.
SPRINT_WINDOW_S = 4.0
SPRINT_PERIOD_S = 2.0
SPRINT_TAP_S = 0.08
SPRINT_GAP_S = 0.12
SPRINT_HOLD_S = 0.6
# How much room the last REAL pose must have before the blind recovery is
# allowed to STEP. Below it the recovery still runs, turn-only.
#
# BEING BLIND NEXT TO A 12-UNIT DROP IS NOT THE MOMENT TO HOLD FORWARD, and
# Donald's Dock is where that stopped being hypothetical (live 2026-08-09,
# recordings/20260809-120901-flight). A reset landed the toon on the quay at
# (-63.0, -79.0) -- inside the region, ``boundary_margin`` **6.0** -- the panel
# did not read, the recovery began at +176.9 s, and 0.8 s later the toon was at
# (-53.3, -68.0), which ``load_region('donaldsdock').contains`` calls False. It
# then fell to z **-12.308** and spent **29 s** walking the harbour floor with
# RECOVER STUCK reporting "0.0 units moved in 15s". 20260809-121616-flight does
# the same at +132..+153.7 and ends the run on the seabed.
#
# 8.2 units is ONE FORWARD PULSE -- ``WIGGLE_ON_S`` 0.4 s at the 20.5 units/s
# ``tools/evaluate_dead_reckoning`` measures -- which is the same number
# ``indoor_visit.WIGGLE`` is argued from, and it is the smallest threshold that
# catches the incident (the quay pose reads 6.0). It is a MITIGATION and not a
# proof: the sprint double-tap is the faster gesture and the incident covered
# 8.6 units of ground before it left the region, so a toon that starts at 8.3
# can still reach an edge. Raising it buys little for what it costs -- over
# every recording on disk the ticks whose margin falls between 8 and 12 are
# 6-11% per zone -- and the honest fix for the rest is that the FIELD should
# not seed a route at the water's edge, which is not this module's.
#
# What it does NOT gate is a HANDLER's pulse (``_handler_wiggle_forward``):
# ``unstick_recovery`` holds forward into the very obstacle that stopped the
# toon on purpose, and it owns its own start condition and its own budget.
WIGGLE_FORWARD_MIN_MARGIN = 8.2
# Battle: walking into a cog starts a battle that hides the coordinate
# panel; without a battle concept the runner wiggles into the cog's face
# until a timeout (recording 20260722-034922). The red gag panel is the
# battle marker; it must hold for BATTLE_CONFIRM_TICKS consecutive ticks
# to avoid one-frame false positives. Battles can take minutes, so the
# BATTLE state gets its own generous timeout instead of the stuck timers.
BATTLE_TIMEOUT_S = 300.0
BATTLE_CONFIRM_TICKS = 2
# While coordinates are lost the runner cannot measure progress, so the
# stuck clock must not run against a stale baseline (recording
# 20260722-042637: a battle taunt/attack phase kept the gag panel hidden
# for 9 s and the stuck timer killed the mission before the panel could
# appear). Blindness gets its own generous bound instead — long enough
# for a joined-mid-round battle to reach a detectable gag-choose phase.
DRIVING_COORD_LOSS_TIMEOUT_S = 45.0
# How long a DEFERRED recovery is left alone before the anomaly that wanted it
# may re-enter it. A defer means "I could not start and I changed nothing", so
# asking again on the very next tick just spins (FM-63): the caller holds
# instead, and one second is both long enough to matter -- 30 wasted laps at
# the frame rate -- and short enough that a corner which starts serving the
# book is used almost at once.
DEFER_RETRY_S = 1.0
# How many times one process may teleport home because the book named a
# zone with no graphed playground. A bound, not a budget: one works, and a
# second that does not means something a restart or a human has to look at.
MAX_LOST_SURVEY_RESETS = 2
# How long before the workable-area gate re-asks for an escape teleport that
# never started. A requested reset can DEFER (the book icon is not in its
# corner -- and it will not be, 31 ms after the identify read shut the book),
# and unlike a detector's anomaly there is nothing to re-arm it. Short,
# because the alternative is DRIVING against a graph the toon has left.
AREA_ESCAPE_RETRY_S = 1.5


# Every Nth row and column is sampled instead of the whole frame. This runs on
# EVERY tick, and the full-frame form (`np.all(frame == 0, axis=-1)` over 480k
# pixels) cost 3.36 ms -- the largest per-tick item after the F1 settle sleep
# and YOLO inference, to answer a yes/no question with a 0.9 threshold.
# Reading 1/64 of the pixels costs 0.125 ms and, measured over 25 recorded
# frames plus an all-black one, moves the returned fraction by at most 0.0002.
BLACK_SCREEN_STRIDE = 8


def black_screen_fraction(frame: np.ndarray) -> float:
    """Fraction of pixels that are pure black in a captured frame.

    Estimated from a strided subsample (see BLACK_SCREEN_STRIDE): a loading
    blackout covers the screen, so it is uniform at any sampling density.
    """
    if frame is None or frame.size == 0:
        return 0.0
    sample = frame[::BLACK_SCREEN_STRIDE, ::BLACK_SCREEN_STRIDE]
    height, width = sample.shape[:2]
    if not height or not width:
        return 0.0
    # max() over the channel axis beats all(== 0): one pass, no bool temporary.
    return float(np.count_nonzero(sample.max(axis=-1) == 0) / (height * width))


def is_black_screen(
    frame: np.ndarray, threshold: float = BLACK_SCREEN_THRESHOLD
) -> bool:
    """A tunnel or door teleport blanks the screen while the zone loads."""
    return black_screen_fraction(frame) > threshold


def is_battle_frame(frame: np.ndarray) -> bool:
    """Battle UI on screen: the red gag panel, combat_vision's cheapest
    reliable signal.

    Verified against recording 20260722-034922: every gag-panel frame of
    the Bottom Feeder battle detects (bbox aspect 2.22 sits inside
    find_panel's 1.9..2.9 gate) and no street, wiggle-into-cog, battle
    camera-pan, or loading frame does. Only called when coordinates are
    lost and the screen is not a loading blackout, so the full BattleState
    extraction never runs in the live loop.
    """
    if frame is None or frame.size == 0:
        return False
    return find_panel(frame) is not None


def _gags_spent(report, summary=None) -> int | None:
    """What the last fight COST, for the ``battle_end`` event.

    ``BattleReport`` does not carry the number today (the bag it publishes is
    a stock, not a bill), so the count comes off the battle summary's
    ``spent_gags`` -- the same list ``battle_report`` decrements the grid by.
    Asked of the report FIRST so the day it grows the field this needs no
    edit, and everything is ``getattr``: both objects are duck-typed through
    a handler that may be a stub or absent.
    """
    value = getattr(report, "gags_spent", None)
    if value is None:
        spent = getattr(summary, "spent_gags", None)
        if spent is not None:
            value = len(spent)
    return int(value) if value is not None else None


def coordinate_refusal_reason(fix) -> str | None:
    """Which way the F1 panel abstained this tick, or None if it reported.

    The string is a COALESCING KEY (``street_runtime.emit_refusal`` folds a
    burst sharing ``(reader, reason)`` into one event), so it must name a
    KIND of refusal and never carry a count, a row name or a confidence --
    those belong in ``detail``, which is kept from the burst's first
    occurrence only.

    Module level rather than a closure in ``main()`` so it can be tested: the
    four cases are the difference between "the OCR is missing ticks" and "the
    bot noticed", which is the whole reason the refusal is logged.
    """
    if fix.real_ready:
        return None
    if fix.teleported:
        # The pose WAS offered and was refused as physically impossible.
        return "pose refused as a teleport"
    if fix.dead_reckoned:
        return "bridged by dead reckoning"
    if not fix.raw:
        return "no rows parsed"
    return "incomplete rows"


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
class AnyLabelTarget:
    """Navigate to the first of several labels the graph actually carries.

    Streets were graphed at different times and name their playground tunnel
    differently -- Silly Street labels it ``ttc``, Loopy Lane ``ttc-tunnel`` --
    so the return-to-playground leg asks for either instead of pinning one
    convention and refusing to route on the other street.
    """

    labels: tuple[str, ...]

    def resolve(self, graph: nx.Graph):
        for label in self.labels:
            try:
                return resolve_target_node(graph, label)
            except ValueError:
                continue
        raise ValueError(
            "None of " + ", ".join(f'"{label}"' for label in self.labels)
            + " labels a node in this graph"
        )

    def describe(self) -> str:
        return " or ".join(self.labels)


@dataclass(frozen=True)
class AdjacentTarget:
    """Navigate to the waypoint beside a labelled entrance, not the entrance."""

    entrance_label: str

    def resolve(self, graph: nx.Graph):
        return adjacent_waypoint(graph, self.entrance_label)

    def describe(self) -> str:
        return f"waypoint beside {self.entrance_label}"


@dataclass(frozen=True)
class NodeTarget:
    """Navigate to a specific graph node id (e.g. a resolved shop door).

    Used by the task executor, which resolves a task to a concrete door node
    up front (``ResolvedDestination.door_node``) and targets it directly;
    GraphPlanner virtually attaches an edgeless door on the way.
    """

    node: int
    name: str = ""

    def resolve(self, graph: nx.Graph):
        return self.node

    def describe(self) -> str:
        return self.name or f"node {self.node}"


@dataclass(frozen=True)
class DoorTarget:
    """A building door named by the GAME, which the hand graph may not know.

    The door names and approach points come from ``data/world/<key>.json``
    (``tools/extract_world.py``), which covers every landmark in a zone --
    where the hand graph covers whatever somebody walked up to.  The Toontown
    Central playground is the case that forced this: it graphs two doors and
    the extraction names nine, so a card sending the toon to the Library, the
    Bank, the School House, Toon Hall, the Clothing Shop or the Pet Shop had
    nowhere to be pointed at.

    ``node`` is kept WHENEVER the graph has one, and :meth:`resolve` returns it
    in preference to the point, so a door both sources know is driven exactly
    as it was before: the same target id, the same door-guard whitelist, the
    same interior spawn table.  Only a door the graph does not have resolves to
    this object itself, which ``_target_point`` reads the coordinates off and
    the graph planner cannot route to at all (it is a flow-field destination,
    and ``--nav graph`` says so rather than failing obscurely).

    Frozen, so it is hashable and can BE the resolved target id.
    """

    building: str
    node: int | None = None
    point: tuple[float, float] | None = None

    def resolve(self, graph: nx.Graph):
        if self.node is not None and self.node in graph.nodes:
            return self.node
        if self.point is None:
            raise ValueError(
                f'"{self.building}" is not a door in this graph and the '
                f"extracted world has no approach point for it")
        return self

    def describe(self) -> str:
        return self.building or "a door"


@dataclass(frozen=True)
class StandTarget:
    """A spot to STAND on that the extracted world knows, graph node optional.

    :class:`DoorTarget`'s sibling, and it exists for the same reason one step
    sideways: a fishing dock and the fisherman who buys the bucket are places
    the DNA names in every playground, while ``graphs.json`` labels them in
    exactly one -- so a pond outside Toontown Central had a stand point and no
    way to be aimed at.

    ``node`` is kept WHENEVER the graph has one and :meth:`resolve` returns it
    in preference to the point, so Toontown Central's live-tested
    ``fishing-pod-1`` is driven byte-for-byte as it was: same target id, same
    route, same arrival.  Only a pond the graph never recorded resolves to this
    object itself, which ``_target_point`` reads the coordinates off and
    ``--nav graph`` refuses by name rather than failing obscurely.

    Frozen, so it is hashable and can BE the resolved target id.
    """

    name: str = ""
    node: int | None = None
    point: tuple[float, float] | None = None

    def resolve(self, graph: nx.Graph):
        if self.node is not None and self.node in graph.nodes:
            return self.node
        if self.point is None:
            raise ValueError(
                f"{self.name or 'this spot'} is not a node in this graph and "
                f"the extracted world has no point for it")
        return self

    def describe(self) -> str:
        return self.name or "a spot"


@dataclass(frozen=True)
class TunnelTarget:
    """A tunnel MOUTH, named by the game, which the hand graph may not know.

    :class:`DoorTarget`'s sibling one door-kind over, and it exists because
    walking between hoods crosses zones nobody has graphed: fourteen of
    Toontown's seventeen streets and six of its seven playgrounds have an
    extracted region and no ``graphs.json`` entry, so the tunnel out of them
    had a position and no way to be aimed at.

    ``labels`` is what the hand graph MIGHT call this tunnel, most-specific
    first, and :meth:`resolve` returns the node whenever one of them lands --
    so every tunnel leg the bot already drives resolves to the same node id,
    the same route and the same arrival as before.  It has to be a list
    because the labels are inconsistent by history: Silly Street calls the way
    home ``ttc``, Loopy Lane calls the same tunnel ``ttc-tunnel``, Seaweed
    Street ``dd-tunnel``, and Alto Avenue labels its LOOPY LANE tunnel
    ``ttc``.  The first entry is the label the extraction itself inherited
    from the nearest graph node, which is that exact tunnel's own name where
    there is one; the rest are the historical guesses.

    ``dest`` is where it comes out (a zone key, derived from the DNA) and is
    what the leg is REALLY about; it is carried for the describe() line and
    for the entry check, never resolved against.

    Frozen, so it is hashable and can BE the resolved target id.
    """

    labels: tuple[str, ...] = ()
    point: tuple[float, float] | None = None
    dest: str = ""

    def resolve(self, graph: nx.Graph):
        for label in self.labels:
            try:
                return resolve_target_node(graph, label)
            except ValueError:
                continue
        if self.point is None:
            raise ValueError(
                "None of " + (", ".join(f'"{label}"' for label in self.labels)
                              or "(no labels)")
                + " labels a node in this graph and the extracted world has "
                  f"no tunnel to {self.dest or 'that zone'} here")
        return self

    def describe(self) -> str:
        return (f"the tunnel to {self.dest}" if self.dest
                else " or ".join(self.labels) or "a tunnel")


@dataclass(frozen=True)
class InteriorLabelTarget:
    """A labelled spot INSIDE a building, graph node optional.

    :class:`LabelTarget` with :class:`StandTarget`'s node-or-point shape, and
    it exists because an interior can have a region and no hand graph.  The Pet
    Shop is the case that forced it: ``data/world/petshop.json`` names ``npc``,
    ``exit`` and ``expected-spawn``, ``graphs.json`` has no ``petshop`` entry,
    and both indoor missions steer at those labels -- so the room the
    extraction knows exactly could not be routed at all, and four live visits
    to Donald's Dock stood still inside the real Pet Shop.

    :meth:`resolve` asks the GRAPH first and returns the node whenever the
    label lands, so every graphed interior is driven byte-for-byte as before:
    the same target id, the same route, the same arrival.  Only a label the
    graph cannot name resolves to this object itself, which ``_target_point``
    reads the point off and ``--nav graph`` refuses by name rather than
    failing obscurely.  A graph that cannot name it AND no point re-raises the
    graph's own error, so a mis-labelled interior fails exactly as it did.

    Frozen, so it is hashable and can BE the resolved target id.
    """

    label: str
    point: tuple[float, float] | None = None

    def resolve(self, graph: nx.Graph):
        try:
            return resolve_target_node(graph, self.label)
        except ValueError:
            if self.point is None:
                raise
            return self

    def describe(self) -> str:
        return self.label


# Targets that can BE their own resolved id, carrying a world point instead of
# a graph node.  Every place that has to ask "did this leg resolve to something
# the graph planner cannot route to" asks it of this tuple, so adding a third
# kind is one entry rather than a search for `isinstance(..., DoorTarget)`.
POINT_TARGETS = (DoorTarget, StandTarget, TunnelTarget, InteriorLabelTarget)


@dataclass(frozen=True)
class HomeTarget:
    """Cog-homing spec carried by a leg (armed while the leg is active).

    Frozen/by-value so the live loop can cheaply detect an arm/disarm edge by
    comparing the current leg's ``home_target`` against what is armed.

    ``name`` is what the spec is CALLED (a cog, a department, or ``"any"``);
    ``names`` is the explicit allow-list of cog names it accepts, empty when
    ``name`` speaks for itself. They differ for a department task, whose cards
    say "Lawbots" while every nametag says ``Bloodsucker`` or ``Big Wig`` —
    see :func:`task_missions.home_target_for`. Additive: a bare
    ``HomeTarget("Flunky")`` behaves exactly as it always did.
    """

    name: str | None = None
    min_level: int | None = None
    count: int | None = None
    names: tuple[str, ...] = ()


@dataclass(frozen=True)
class Leg:
    """One mission step: a graph, a target on it, and how to finish it.

    ``home_target`` (default None) arms cog homing while this leg is the
    active one -- the live loop calls ``CogPipeline.set_home_target`` on entry
    and ``clear_home_target`` when it ends. It is additive: pre-existing
    missions leave it None and behave exactly as before.

    ``teleport_to`` (default None) is a SHORTCUT HINT, not a second kind of leg:
    it names the playground graph this leg ends in, when that playground can be
    reached with the Shticker book's "Back to Playground" button instead of by
    walking the length of the street to its tunnel. The runner takes the
    shortcut (state RETURNING, driven by the registered RESET handler) whenever
    one is available, and otherwise drives the leg exactly as written -- so the
    ``target`` must always be the walkable equivalent (the tunnel back to that
    playground) and every consumer that resolves targets keeps working
    unchanged. See :meth:`MissionRunner._teleport_ready`.

    ``arrival_radius`` (default None = PathFollower's own 7.0) is how close this
    leg calls arrived. It exists for INTERIORS: the graphed rooms are 19-40
    units from doormat to NPC, so the street default stops the toon well short
    of whoever it was sent to stand in front of. When set it OVERRIDES the
    target node's own ``area_size`` -- ``plan_leg`` zeroes the final node area
    to hand arrival over to it -- so a leg's idea of "close enough" cannot be
    silently widened by how the graph happened to be authored.
    """

    graph_name: str
    target: (LabelTarget | AnyLabelTarget | AdjacentTarget | NodeTarget
             | DoorTarget | StandTarget | InteriorLabelTarget)
    drive_through: bool = False
    avoidance: bool = True
    home_target: HomeTarget | None = None
    teleport_to: str | None = None
    arrival_radius: float | None = None

    @property
    def description(self) -> str:
        text = f"{self.graph_name} -> {self.target.describe()}"
        if self.drive_through:
            text += " (drive through)"
        if self.teleport_to is not None:
            text += " (book teleport)"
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
        # A taken teleport shortcut advances the leg pointer exactly as arriving
        # through the tunnel would, so the leg AFTER it must be the one that
        # plans in the playground's coordinate frame. Checking it here makes the
        # invariant executable at build time rather than at 30 Hz in the wrong
        # frame: a teleport leg followed by another street leg would drop the
        # toon in the playground and immediately plan a street route from it.
        for index, leg in enumerate(self.legs):
            if leg.teleport_to is None:
                continue
            following = self.legs[index + 1] if index + 1 < len(self.legs) else None
            if following is None or following.graph_name != leg.teleport_to:
                raise ValueError(
                    f"leg {index} teleports to {leg.teleport_to!r} but the next "
                    "leg does not run on that graph"
                )


# Friendly display names for known graphs.json keys. The reset path reads the
# true playground name off the book; start/transition seeding only has the
# graph key, so this map gives it a human label (falling back to the key).
AREA_DISPLAY_NAMES = {
    "ttc": "Toontown Central",
    "ttc-old": "Toontown Central",
    "loopylane": "Loopy Lane",
    "loopylane-danger": "Loopy Lane",
    "loopylane-new": "Loopy Lane",
    "altoavenue": "Alto Avenue",
    "seaweedstreet": "Seaweed Street",
    "punchlineplace": "Punchline Place",
    "sillystreet": "Silly Street",
    # Interiors. A door transition sets CurrentArea to the interior's graph,
    # so these are what the dashboard reads out while the toon is indoors.
    "gagshop": "Gag Shop",
    "toonhq": "Toon HQ",
}


def area_display_name(graph_key: str | None) -> str | None:
    """Human-readable name for a graph key (friendly map, else the key)."""
    if graph_key is None:
        return None
    return AREA_DISPLAY_NAMES.get(graph_key, graph_key)


@dataclass
class CurrentArea:
    """Ground-truth "where the toon IS", decoupled from the active mission leg.

    Today "which graph is the toon in" is inferred from the active leg's graph,
    which silently goes wrong whenever mission structure diverges from reality
    (a book reset to the playground, a MISSION FAILED mid-transition, a task
    with street-only legs). ``CurrentArea`` holds the belief explicitly and is
    updated by GROUND TRUTH in priority order (book reading > tunnel transition
    > mission start), so the dashboard and the planner can consult where the
    toon actually stands rather than which leg happens to be active.

    ``graph_key`` is the graphs.json key for that area, or None when the area is
    ungraphed or unknown (the name may still be set — an ungraphed playground
    has a readable name). ``source`` records how it was last established and
    ``since`` is the observation-clock time of that update, for a staleness cue.
    """

    SOURCE_START = "start"
    SOURCE_TRANSITION = "transition"
    SOURCE_RESET = "reset"
    SOURCE_UNKNOWN = "unknown"

    graph_key: str | None = None
    name: str | None = None
    source: str = SOURCE_UNKNOWN
    since: float | None = None

    @property
    def graphed(self) -> bool:
        """Is there a coordinate frame for this area at all?

        **NOT the question a gate should ask** -- "can the run continue from
        here" is ``task_missions.area_is_workable``, which takes the extracted
        world as well as graphs.json and refuses a Cog HQ courtyard that this
        would pass. Kept because the dashboard's "(ungraphed)" cue is about
        exactly this and nothing else; nothing in the run reads it.
        """
        return self.graph_key is not None


def dashboard_graph_key(
    current_area: CurrentArea, displayed_key: str | None
) -> str | None:
    """Which graph the dashboard should display, following CurrentArea.

    Returns the area's graph key when it is graphed (the dashboard tracks where
    the toon *is*, even when that differs from the active leg's graph — the
    parked-in-playground-while-mission-is-street case). When the area is
    ungraphed/unknown (``graph_key is None``) it keeps whatever is already
    displayed; the status panel flags the mismatch with an "(ungraphed)" cue
    rather than switching to a lie.
    """
    if current_area.graph_key is not None:
        return current_area.graph_key
    return displayed_key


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


def apply_directive_keys(controller, directive, perceived, drive) -> None:
    """Key output that does not depend on having a route: loss, wiggle, handler.

    Runs before the state-specific steering below and in this order, because
    each later clause is allowed to override the earlier one:

    1. A coordinate loss stops the keys -- unless the directive suppresses it
       (a tunnel hold, the transition grace window, an active wiggle, or a
       handler that is steering).
    2. ``wiggle_forward`` pulses forward with the sweep layered on.  This is
       FM-3's camera-settle recovery AND, since the handler seam gained the
       same primitive, whatever a recovery handler is pulsing for.
    2b. ``wiggle_turn`` WITHOUT ``wiggle_forward`` is the same recovery with
       its step refused -- the toon turns on the spot instead of walking off
       whatever it is standing next to (``WIGGLE_FORWARD_MIN_MARGIN``).  It has
       to be its own clause because a ``ControlCommand`` with ``forward``
       False is not what clause 2 emits, and the difference between the two is
       the whole of the Donald's Dock harbour fix.
    3. ``handler_command`` is a recovery state steering explicitly (door
       recovery walking back out of a shop); it wins the tick outright.

    ``jump`` is layered on last and is not part of any of the three: it is a
    handler asking for Toontown's Ctrl (unstick recovery hopping the toon off
    the geometry it is wedged on), and it is set on every tick -- including the
    False ticks, which is what releases the key when the manoeuvre's OFF phase
    comes round or the handler stops asking.
    """
    if perceived.fix.lost and not directive.suppress_coordinate_loss:
        controller.stop()
    if directive.wiggle_forward or directive.wiggle_turn:
        controller.apply(
            ControlCommand(
                forward=directive.wiggle_forward,
                left=directive.wiggle_turn > 0,
                right=directive.wiggle_turn < 0,
                arrived=False,
                heading_error=0.0,
                lookahead_point=(0.0, 0.0),
                distance_to_target=0.0,
                segment_index=0,
            )
        )
    if directive.handler_command is not None:
        controller.apply(directive.handler_command)
    controller.set_jump(directive.jump)
    if perceived.fix.ready:
        drive.position = perceived.fix.position
        drive.heading = perceived.fix.heading
        drive.smoothed_coordinate = perceived.fix.smoothed


def wiggle_boundary_margin(nav, leg, position) -> float | None:
    """Room around ``position`` in this leg's extracted region, or None.

    What :data:`Observation.boundary_margin` carries.  None for every way of
    not knowing -- no region for the zone, no pose, or a region that raises --
    because the runner reads None as "step exactly as you did before this
    existed", and a zone the extractor has not covered must not lose its FM-3
    recovery over a question nobody can answer there.

    The caller asks it only while the coordinates are LOST, which is the only
    time the runner consults it and is also what makes ``drive.position`` the
    right pose: it is then the last read the loop got, frozen at the moment the
    panel stopped answering, rather than a live one.
    """
    if position is None or leg is None or nav is None:
        return None
    try:
        region = nav.region_for_leg(leg)
    except Exception:                            # pragma: no cover - defensive
        return None
    if region is None:
        return None
    try:
        return float(region.boundary_margin(position))
    except Exception:                            # pragma: no cover - defensive
        return None


# The boards around a fishing pod measure ~6 units; 14 keeps the routed line
# clear of them without being wide enough to sever a playground walkway.
FISHING_HAZARD_RADIUS = 14.0

_FIELD_PREVIEW_EVERY = 6
_field_preview_state = {"tick": 0, "route": None, "follower": None}


def _field_route_preview(drive):
    """The field's line from the toon, recomputed every few ticks.

    Display only.  Nothing steers off this -- the follower reads the field
    directly, one bearing at a time -- so it is fine for it to lag.
    """
    state = _field_preview_state
    state["tick"] += 1
    if (state["route"] is None or state["follower"] is not drive.follower
            or state["tick"] % _FIELD_PREVIEW_EVERY == 0):
        try:
            state["route"] = drive.follower.route_preview(drive.position)
        except Exception:
            state["route"] = None
        state["follower"] = drive.follower
    return state["route"]


def _target_point(nav, leg, leg_index, region=None):
    """World coordinates of this leg's destination.

    Destination SELECTION still comes from graphs.json -- ``task_resolver``,
    ``task_missions`` and the indoor pipeline all name targets by graph node,
    and re-pointing them is a separate change with a much wider blast radius.
    But when the extracted world knows the same building or tunnel, its
    APPROACH POINT is used instead of the graph node's coordinates, and that
    is not cosmetic: a hand-placed door node sits wherever the toon happened
    to be standing when it was recorded, which on Loopy Lane's Cast Iron Kites
    is 1.0 units of clearance inside a sliver the barrier subtraction cut off
    from the street.  Seeding a flow field there yields a field that is
    infinite everywhere -- an unreachable goal seven units from a perfectly
    good doormat.  The extracted approach is chosen to be walkable (all 105
    of them are, by construction and by test), so it always seeds.

    **A building can have two doors, so the name is never asked on its own.**
    Toontown Central's Toon HQ has two door origins 19 units apart, and a bare
    ``door_by_building`` answers with whichever is first in the file.  A leg
    carrying a :class:`DoorTarget` already knows which one it meant (the
    resolver paired door to node closest-pair-first), and every other leg has
    the graph node's own position to disambiguate with.
    """
    door = getattr(leg, "target", None)
    if isinstance(door, DoorTarget) and door.point is not None:
        return door.point
    target = nav.target_for(leg_index)
    if isinstance(target, POINT_TARGETS):
        # A target that RESOLVED TO ITSELF has no graph node to read a position
        # off, so its own point is the only answer.  Note the asymmetry with
        # the ``DoorTarget`` branch above, which prefers the extracted approach
        # even when a node exists: a door's two sources describe the SAME
        # doorway and the extracted one is chosen against the walkable mask,
        # while a pond's two sources are different BOARDS -- so a graphed dock
        # keeps its node's position and is driven exactly as it was.
        return target.point
    graph = nav.graphs.get(leg.graph_name)
    if graph is None or target not in graph.nodes:
        return None
    node = graph.nodes[target]
    if region is not None:
        building = node.get("building")
        if building:
            pos = node.get("pos")
            door = region.door_by_building(
                building, near=(float(pos[0]), float(pos[1])) if pos else None)
            if door is not None:
                return door.approach
        label = node.get("label")
        if label:
            tunnel = region.tunnel_by_label(label)
            if tunnel is not None:
                return tunnel.approach
            # An INTERIOR's own ``exit`` / ``npc``, derived from the shipped
            # model rather than hand-placed.  Same rule as the door approach
            # above and for the same reason: the extracted point is chosen
            # against the walkable mask, so the field can always be seeded at
            # it, where a node somebody placed by standing there may sit in a
            # wall.  Toon HQ is both -- its graphed ``npc`` is inside the
            # counter and its ``exit`` is 4.9 units outside the room, so the
            # field could not be built for either leg and both silently fell
            # back to the graph planner.
            point = region.point_by_label(label)
            if point is not None:
                return point
    # graph_io stores coordinates as a ``pos`` tuple, not x/y attributes.
    pos = node.get("pos")
    if pos is None:
        return None
    return (float(pos[0]), float(pos[1]))


def _hazard_points_for(nav, leg, goal, region):
    """Hazard props on this leg's zone, minus any the leg is going to.

    Read from the EXTRACTED WORLD, not from a graph label.  The old version
    looked for a node labelled ``fishing*`` in graphs.json and found exactly
    one, in the TTC playground -- while the DNA names four TTC docks and four
    more on every street with a pond (Silly Street's sit at y about -665, which
    no graph node mentions at all).  Sixteen of seventeen hazards were
    unguarded, and the one that was guarded was the one that had already been
    noticed by hand.

    A leg whose goal is ON a hazard keeps it: that is a fishing task, and the
    whitelist is the same shape as ``door_avoidance``'s ``target_door``.
    """
    if region is None:
        return []
    points = []
    for hz in getattr(region, "hazards", ()):
        if _point_dist(hz.center, goal) <= hz.r:
            continue  # this leg's business IS the hazard
        points.append((hz.center[0], hz.center[1], hz.r))
    return points


def _hazard_cost_for(points, region):
    """Field cost that prices the hazards up, on top of the mask cut.

    Both layers, deliberately.  The mask is what ``GapPlanner`` reads, so it
    stops an avoidance arc crossing a dock; the cost is what the FIELD reads,
    so the route gives the dock a wide berth instead of skimming its edge.
    Either alone leaves one of the two ways onto the boards open.
    """
    if not points:
        return None
    return hazard_cost(region, [(x, y) for (x, y, _r) in points],
                       radius=max(r for (_x, _y, r) in points))


#: How wide a berth to ask the field for around a door the toon has already
#: been swallowed by.  The doormat trigger is ~5-8 units and the extracted
#: approach stands 4 units off the wall, so this covers the mat and a little
#: of the pavement in front of it without reaching across the road.
BLUNDER_AVOID_RADIUS = 9.0


def _blunder_cost_for(nav, leg, goal, region):
    """Price up the entrances this run has already been swallowed by.

    COST ONLY, never a mask cut: see ``NavigationResources.blundered``.  A leg
    whose goal IS one of them keeps it, the same whitelist rule the hazard
    layer and ``door_avoidance``'s ``target_door`` both use -- a wrong door on
    one task can be the right door on the next.
    """
    if region is None:
        return None
    points = [
        p for p in nav.blundered.get(leg.graph_name, ())
        if goal is None or _point_dist(p, goal) > BLUNDER_AVOID_RADIUS
    ]
    if not points:
        return None
    return hazard_cost(region, points, radius=BLUNDER_AVOID_RADIUS)


def _combine_costs(*layers):
    """Sum the field cost layers that are present, or None if none is."""
    present = [layer for layer in layers if layer is not None]
    if not present:
        return None
    if len(present) == 1:
        return present[0]
    total = present[0]
    for layer in present[1:]:
        total = total + layer
    return total


def _plan_leg_field(nav, leg, leg_index, drive, controller, region, log) -> bool:
    """Build a flow-field follower for this leg.  False = could not."""
    goal = _target_point(nav, leg, leg_index, region)
    if goal is None:
        return False
    hazards = _hazard_points_for(nav, leg, goal, region)
    masked = nav.masked_region(region, hazards)
    if masked is not region and not masked.contains(goal):
        # The keepout swallowed the destination (a door beside the pond).
        # The cost layer alone still steers the route away; losing the leg
        # would be the worse trade.
        masked = region
    region = masked
    config = getattr(nav, "follower_config", None) or FieldFollowerConfig()
    if leg.arrival_radius is not None:
        config = replace(config, arrival_radius=leg.arrival_radius)
    started = time.time()
    try:
        follower = FieldFollower(
            region, goal, config=config,
            extra_cost=_combine_costs(
                _hazard_cost_for(hazards, region),
                _blunder_cost_for(nav, leg, goal, region),
            ),
        )
    except (FieldUnreachable, ValueError) as error:
        log(f"model nav: {error}")
        return False
    if not follower.field.reachable(drive.position):
        # The pose is off the field: outside the region, or in a pocket the
        # goal cannot be reached from.  Unlike the graph planner this is not a
        # refusal -- snapping recovers an OCR wobble or a wedge against
        # geometry, which is the RECOVER_LOCALIZATION trip the field is meant
        # to make unnecessary.
        #
        # **The snap asks the FIELD, not the mask** (2026-08-09).  It used to
        # call ``region.nearest_walkable``, which answers "is this cell
        # walkable" -- and for the one case that reaches here, a pose in a
        # walkable POCKET, that is a NO-OP: the pose is walkable, so it comes
        # straight back, it is still unreachable, and the leg is refused.
        # Live, a wedge recovery left the toon on a one-cell strip of Donald's
        # Dock shore the water cut had pinched off; ``plan_leg`` then fell
        # through to a graph planner that has no Donald's Dock graph, so an
        # ungraphed zone turned one step of walking into a failed mission and
        # a forty-second reset chain.
        # The radius is the planner's own (``FlowField.SNAP_RADIUS``), not a
        # number spelled again here: Donald's Dock's Back-to-Playground landing
        # is 43.9 units from anything the field can route from, and 30 made
        # every resumed leg in that hood unplannable.
        snapped = follower.field.nearest_reachable(drive.position)
        if snapped is None:
            log(f"model nav: {drive.position} is not on the field for "
                f"{leg.graph_name}")
            return False
        log(f"model nav: snapped {drive.position} -> {snapped}")
        measure_from = snapped
    else:
        measure_from = drive.position
    drive.route = None
    drive.follower = follower
    log(f"Field route on {leg.graph_name} to {goal}: "
        f"{follower.field.remaining(measure_from):.0f} units, "
        f"built in {1000.0 * (time.time() - started):.0f} ms")
    return True


def plan_leg(nav, leg, leg_index, drive, controller, log=print) -> None:
    """Plan the active leg's route, or record why it could not be planned.

    A refusal does NOT end the run here.  It is stored on
    ``drive.plan_failure`` and reported to MissionRunner on the next tick, so
    a registered detector can offer a recovery (see localization_recovery);
    with none registered the runner fails the mission with the identical
    message, one tick later.  Keys stop either way -- there is no route to
    steer along -- but the rest of the tick runs, so the dashboard keeps
    painting and the recording keeps a frame of the refusal.
    """
    region = nav.region_for_leg(leg)
    # Recorded whichever planner ends up driving, and BEFORE either of them can
    # refuse: "what was this leg aiming at" is the question the entry check
    # asks after a blackout, and a leg that failed to plan is exactly the sort
    # that ends up somewhere nobody chose.
    drive.target_point = _target_point(nav, leg, leg_index, region)
    if region is not None:
        if _plan_leg_field(nav, leg, leg_index, drive, controller, region, log):
            return
        # The field could not be built (target off the walkable region, or the
        # goal unreachable from anywhere).  Fall through to the graph planner
        # rather than fail the leg: the graph is still loaded and still knows
        # this route, and a navigation EXPERIMENT must not be able to strand
        # a run that the old path would have driven.
        log("model nav: falling back to the graph planner for this leg")

    target = nav.target_for(leg_index)
    if isinstance(target, POINT_TARGETS):
        # A destination only the extracted world knows -- a door the hand graph
        # never recorded, or a fishing dock in a playground nobody has graphed.
        # There is no node to route to and inventing one would be worse than
        # saying so: GraphPlanner would raise a "target is not in this graph"
        # that reads like a corrupt mission rather than like the situation.
        controller.stop()
        drive.route = None
        drive.plan_failure = PlanFailure(
            message=(f"'{target.describe()}' is known only to the extracted "
                     f"world; the graph planner cannot route to it "
                     f"(drop --nav graph, or graph it)"),
            graph=leg.graph_name, leg_index=leg_index, position=drive.position)
        log(f"Plan refused: {drive.plan_failure.describe()}")
        return

    try:
        route = nav.planner_for_leg(leg).plan(
            drive.position, target_id=nav.target_for(leg_index)
        )
    except ValueError as error:
        controller.stop()
        drive.route = None
        drive.plan_failure = PlanFailure(
            message=str(error),
            graph=leg.graph_name,
            leg_index=leg_index,
            position=drive.position,
            distance=getattr(error, "distance", None),
            maximum=getattr(error, "maximum", None),
        )
        log(f"Plan refused: {drive.plan_failure.describe()}")
        return
    drive.route = route
    node_areas = route.node_areas
    follower_kwargs = {}
    if leg.arrival_radius is not None:
        # The leg's radius is AUTHORITATIVE, so the final node area is zeroed
        # to hand arrival over to it. PathFollower only consults
        # ``arrival_radius`` for a zero-sized final area, and a node authored
        # with any area at all (Graph Studio stamps waypoints 40 by default)
        # would otherwise swallow the whole of a 19-unit interior and report
        # the toon arrived at the NPC the moment it walked through the door.
        follower_kwargs["arrival_radius"] = leg.arrival_radius
        node_areas = node_areas[:-1] + (NodeArea(node_areas[-1].center, 0.0),)
    drive.follower = PathFollower(
        route.points, corridors=route.corridors, node_areas=node_areas,
        **follower_kwargs,
    )
    log(f"Route {route.node_ids}; start snap {route.start_distance:.1f} units")


def steer_leg(
    nav, leg, leg_index, drive, controller, cog, door_guard, perceived,
    *, dry_run: bool,
) -> str:
    """Follow the planned route for one tick; returns the status string.

    The full steering stack in the order the seam requires: follower command
    -> door assessment -> cog avoidance -> ``bias_and_guard`` merge -> keys.
    Extracted verbatim from the live loop; the only change is that its inputs
    are arguments instead of captured locals.
    """
    drive.command = drive.follower.update(drive.position, drive.heading)
    drive.unbiased_command = drive.command
    # When the leg's target IS a shop door (a task VISIT leg), whitelist it
    # explicitly via target_door so the gap planner never paints it as a
    # blocked wedge and the key-level veto never fires on the door we mean to
    # walk into. target= already exempts it; target_door= is the documented,
    # leg-keyed mirror of navigate_street's --target-door flow.
    graph = nav.graph_for(leg)
    leg_target = nav.target_for(leg_index)
    # A DoorTarget that resolved to ITSELF is a door with no graph node, so the
    # whitelist is given as a world POSITION instead -- `assess` takes either,
    # and the extracted approach is a better answer than nothing: a graphed
    # door a few units along the same façade would otherwise veto the walk into
    # the one the task actually named.
    if isinstance(leg_target, DoorTarget):
        leg_target_door = leg_target.point
    else:
        leg_target_door = (
            leg_target if leg_target in graph.nodes
            and graph.nodes[leg_target].get("type") == "door" else None
        )
    drive.door_state = door_guard.assess(
        graph,
        drive.position,
        drive.heading,
        target=leg_target,
        target_door=leg_target_door,
    )
    if leg.avoidance and cog.active:
        # The gap planner sees the toon's pose, the route pull, corridor walls,
        # and nearby doors.
        drive.avoidance = cog.update(
            perceived.frame,
            build_steering_context(
                drive.follower, drive.command, drive.position, drive.heading,
                drive.door_state,
            ),
        )
        drive.cog_view_frame = perceived.frame
    else:
        drive.avoidance = None
    steering = bias_and_guard(
        cog, drive.follower, drive.command, drive.avoidance, drive.door_state
    )
    drive.command = steering.command
    drive.door_shaped = steering.shaped
    drive.door_masked = steering.masked
    controller.apply(drive.command)

    status = "DRY RUN" if dry_run else "DRIVING"
    if drive.avoidance is not None and drive.avoidance.engaged and cog.steer:
        status += " | AVOIDING"
    if steering.intervened:
        status += " | DOOR GUARD"
    if perceived.fix.used_cached_heading:
        status += " | HEADING CACHED"
    if perceived.fix.dead_reckoned:
        # Say it out loud: this leg-second was steered on an estimate, not on
        # the screen. It is the only cue that the panel is unreadable, because
        # the whole bridge exists to keep the status from saying so.
        status += f" | DEAD RECKONING {perceived.fix.blind_seconds:.1f}s"
        if perceived.fix.teleported:
            # Louder than a plain bridge: the panel is not blank, it is lying,
            # and the pose being steered on is the one the screen was refused.
            status += " (TELEPORT)"
    return status


def drive_tick(
    nav, directive, drive, controller, cog, door_guard, perceived,
    *, dry_run: bool, log=print,
) -> str:
    """The DRIVING body: plan if needed, then steer. Returns the status.

    Three outcomes, and the middle one is the reason this is a function:
    driving normally, driving blind (no coordinate lock), and *located but
    unroutable* -- a position the graph will not accept.  That third case used
    to be indistinguishable from the second on the dashboard, because it fell
    through to the fix status and read "OK".
    """
    leg = directive.leg
    # ``fix.ready`` is the freshness signal; ``drive.position`` is the pose it
    # was copied into by apply_directive_keys earlier this tick. They agree in
    # the live loop -- this spells the dependency out rather than leaving the
    # ordering as an unwritten rule between two functions.
    located = perceived.fix.ready and drive.position is not None
    if located and drive.follower is None:
        plan_leg(nav, leg, directive.leg_index, drive, controller, log=log)
    if located and drive.follower is not None:
        return steer_leg(
            nav, leg, directive.leg_index, drive, controller, cog, door_guard,
            perceived, dry_run=dry_run,
        )
    if drive.plan_failure is not None:
        # Coordinates read fine; it is the position they report that the graph
        # will not accept. Say so, rather than the fix status.
        return f"NO ROUTE - {drive.plan_failure.message}"
    status = perceived.fix.status
    if directive.wiggle_forward:
        status += " | WIGGLING FORWARD"
    elif directive.wiggle_turn:
        # The same recovery with its step refused (WIGGLE_FORWARD_MIN_MARGIN).
        # It has to say so here too: this is the string the dashboard shows
        # while the toon is blind, and a recovery that reads as "COORDINATES
        # LOST" and nothing else is one nobody can tell is running.
        status += " | WIGGLING - TURN ONLY (NO ROOM AHEAD)"
    return status


# --- Door entry: stop in front, square up, walk straight in -----------------
# Doors reject oblique approaches (the trigger volume is small and hugs the
# door face), and the old steer-while-walking entry arced in at whatever
# bearing arrival happened to fire on -- often a grazing one, because arrival
# can fire while the toon is still tracking the corridor. Tunnels keep the
# arcing entry: their mouths are wide and the graphed approach is head-on.

# How far out from the door the toon squares up. Inside PathFollower's 7.0
# arrival radius, so arrival has already carried the toon to roughly this
# ring and the walk to the standoff is a nudge, not a leg.
DOOR_STANDOFF_UNITS = 6.0
# Close enough to the standoff to stop and turn.
DOOR_STANDOFF_REACHED_UNITS = 2.0
# |heading error| below which the toon counts as squarely facing the door.
# From 6 units out a 10 deg residual misses the door centre by ~1 unit.
DOOR_ALIGN_DEGREES = 10.0
# |heading error| above which the standoff approach pivots in place instead
# of arcing (PathFollower.stop_to_turn_angle's default, applied here because
# drive_toward_command never vetoes forward on its own).
DOOR_PIVOT_DEGREES = 55.0
# Half-width of the lane on the standoff->door axis inside which APPROACH is
# already finished. Bounded below by the toon's own half-width (TOON_RADIUS
# 1.2) and above by the carved throat (extract_world.DOOR_THROAT_RADIUS 2.0):
# wider and a toon beside the doorway would aim at it diagonally.
# How far PAST the doorway ALIGN aims, along the standoff->door axis. One
# standoff length, so the toon lines up down the whole entry lane rather than
# converging on the doormat. Measured over 308 recorded entries: 84% -> 96%
# entered with corner entries 40 -> 3, the wall count unchanged and the tick
# cost identical (paired median delta +0.0). It is a plateau, not a peak --
# 2.0 and 4.0 score the same and it decays gently above 6.0, because aiming
# far enough ahead makes the approach parallel to the lane instead of
# converging into it.
DOOR_ALIGN_THROUGH_UNITS = 4.0

# Playground graph keys, for door_entry_applies. DERIVED from the extracted
# world (``ttbot.world_index``, a stdlib-only leaf) rather than listed, exactly
# as task_missions.PLAYGROUND_GRAPHS and book_reset.PLAYGROUND_GRAPHS now are
# -- one rule, four tables, so a playground becomes known everywhere by being
# extracted (docs/CROSS_TOONTOWN.md §2). The literal is the fallback for an
# install with no data/world/, which is what this used to be outright.
def _playground_graph_keys() -> frozenset[str]:
    from ttbot import world_index

    return world_index.playground_keys() or frozenset({"ttc"})


PLAYGROUND_GRAPH_KEYS: frozenset[str] = _playground_graph_keys()


def area_contradicts_graph(current_area, graph_name: str | None) -> str | None:
    """Does an OBSERVED area say the toon is not on ``graph_name``?

    The sentence explaining it, or None for "nothing known".  Pure so the
    reasoning is testable without a runner: the runner-facing wrapper in
    ``main`` just supplies the two arguments.

    Only OBSERVATIONS count -- a book reading, from INIT or from a reset's own
    landing/identify read. ``SOURCE_TRANSITION`` is the leg's own expectation
    written back, so it can never contradict the leg; ``SOURCE_START`` is a
    guess seeded from mission structure. Contradicting the graph on either
    would be the mission arguing with itself.

    An area that is graphed and DIFFERENT is the plain case. An area with no
    graph key at all counts too, and it is the live one (FM-83): the toon
    tunnelled to Barnacle Boulevard, the door recovery read the book and set
    the area to an ungraphed ``Donald's Dock / Barnacle Boulevard`` -- so
    "which graph is it" is unanswerable while "it is certainly not this one"
    is not in doubt.
    """
    if current_area is None or not graph_name:
        return None
    if getattr(current_area, "source", None) not in (
        CurrentArea.SOURCE_RESET, "init",
    ):
        return None
    key = getattr(current_area, "graph_key", None)
    if key == graph_name:
        return None
    where = getattr(current_area, "name", None) or key or "somewhere unnamed"
    return f"the book put the toon in {where}, not {graph_name}"


def _playground_of_graph(graph_key: str | None, graphs_path) -> str | None:
    """graph key -> the playground graph it hangs off (import-light wrapper).

    ``task_missions`` is imported lazily everywhere on this path (it pulls in
    the resolver), so the wrapper keeps that discipline and swallows a missing
    or corrupt graphs.json into None -- the callers all treat None as "cannot
    say", never as an answer.
    """
    if not graph_key:
        return None
    try:
        from ttbot.mission import task_missions

        return task_missions._playground_of(graph_key, graphs_path)
    except Exception:                         # pragma: no cover - defensive
        return None


def door_entry_applies(graph_name: str, graph) -> bool:
    """May a door be squared up on a standoff DERIVED FROM THE GRAPH?

    ``navigation.door_standoff`` reads a street-side perpendicular off the
    door node's own edges, and that derivation is only trustworthy on a
    street.  A playground door (Toon HQ, the gag shop) opens off a plaza whose
    graph has no street to be perpendicular to, and an interior's doors are
    driven inside a room the derivation knows nothing about.  A playground is
    known by its graph key; an interior by the ``exit`` label its driving
    contract requires (graph_io.interior_problems), so a half-graphed
    interior -- which can never load an exit mission anyway -- never
    reaches this question.

    This is the fallback gate, not the main one.  When the EXTRACTED world
    knows the door, its own outward normal is read rather than inferred and
    :func:`door_entry_from_world` squares up on that instead -- on a
    playground door too, because the reason for excluding one was never the
    plaza, it was the derivation.
    """
    if graph_name in PLAYGROUND_GRAPH_KEYS:
        return False
    return all(
        data.get("label") != INTERIOR_EXIT_LABEL
        for _, data in graph.nodes(data=True)
    )


def _door_for_leg(nav, leg, leg_index):
    """The EXTRACTED door this leg is driving to, or None.

    The same disambiguation ``_target_point`` performs, and for the same
    reason its docstring gives: **a building can have two doors**, so the name
    is never asked on its own.  A leg carrying a :class:`DoorTarget` already
    knows which one it meant; every other leg has its graph node's position to
    disambiguate with.

    ``near`` takes the DoorTarget's own point when it has one and falls back to
    the graph node's position, never to None: a bare name answers with whichever
    door is first in the file, and for Toon HQ that is the one 19 units away.

    The building NAME is settled before the region is asked for, so a tunnel
    leg -- which is most of what reaches ``tunnel_tick`` -- never pays for
    rasterising a zone in order to be told it has no door.
    """
    resolved = nav.target_for(leg_index)
    graph = nav.graphs.get(leg.graph_name)
    node = graph.nodes[resolved] if graph is not None and resolved in graph.nodes else {}
    pos = node.get("pos")
    near = (float(pos[0]), float(pos[1])) if pos else None
    building = node.get("building")
    for target in (getattr(leg, "target", None), resolved):
        if isinstance(target, DoorTarget) and target.building:
            building = target.building
            near = target.point or near
            break
    if not building:
        return None
    region = nav.region_for_leg(leg)
    if region is None:
        return None
    return region.door_by_building(building, near=near)


def door_entry_from_world(door) -> "DoorEntry | None":
    """Square up on the door's OWN axis, read off the DNA.

    A :class:`world_region.Door` carries the outward normal the model was
    built with and an approach point chosen against the walkable mask, which
    is strictly better evidence than a perpendicular inferred from wherever
    somebody stood when they graphed the door -- and it exists for doors the
    hand graph never recorded at all.

    Why this matters and not only tidily: ``ENTERING_TUNNEL`` drives FORWARD
    BLIND on whatever heading the toon happened to hold when the arrival
    radius fired, and arrival is a proximity event on a standoff point 4 units
    out from the door.  Measured over every recording on disk
    (``tools/measure_door_entry.py``), at the tick the runner declared it had
    arrived at the mouth of Toontown Central's Toon HQ the toon was a median
    **5.15 units outside the door plane** and aimed a median **63 degrees**
    off the way in -- and **38 of 199** of those entries produced a zone
    transition.  On the streets, where the graph-derived sequencer does run,
    Cast Iron Kites transitions 21/33 and every other door 1/1 to 5/5.  The
    sequencer is what separates them.

    Returns None when the door has no usable normal, which keeps a
    ``nx``/``ny`` of (0, 0) -- an extraction that could not name a facing --
    on the old steer-while-walking hold rather than aiming at the origin.
    """
    if door is None:
        return None
    if not (abs(door.nx) > 1e-6 or abs(door.ny) > 1e-6):
        return None
    approach = getattr(door, "approach", None)
    if approach is None:
        return None
    return DoorEntry((float(approach[0]), float(approach[1])))


@dataclass
class DoorEntry:
    """One door leg's entry-sequencer progress (``DrivingState.door_entry``).

    ``standoff`` is None when :func:`navigation.door_standoff` refused to name
    a street-side direction; the entry then falls back to the old
    steer-while-walking behaviour for the whole hold.

    Phases only ever advance (APPROACH -> ALIGN -> PUSH): once the toon has
    squared up, re-litigating the alignment on a mid-push heading wobble
    would swap forward for a rotation key right at the trigger volume.
    """

    standoff: Point | None
    phase: str = "APPROACH"


def _turn_toward(position: Point, heading: float, target: Point) -> ControlCommand:
    """Rotate in place toward ``target``: turn keys only, forward vetoed."""
    target_angle = degrees(
        atan2(target[1] - position[1], target[0] - position[0])
    )
    error = signed_angle_error(target_angle, game_heading_to_math(heading))
    return ControlCommand(
        forward=False,
        left=error > 0,
        right=error < 0,
        arrived=False,
        heading_error=error,
        lookahead_point=(float(target[0]), float(target[1])),
        distance_to_target=distance(position, target),
        segment_index=0,
    )


def _align_aim_point(standoff: Point, door: Point) -> Point:
    """What ALIGN turns to face: a point on the axis, ``through`` PAST the door.

    Not the doorway itself.  Aiming at the doorway is aiming at a POINT, so a
    toon standing off to one side -- or, after a proximity arrival, already
    level with or past it -- turns to converge on the doormat diagonally, or
    in the worst case turns round to face back at it.  Aiming down the axis
    instead asks for the DIRECTION, which is what "square up on the door"
    always meant.  Measured: 40 corner entries out of 308 become 3.
    """
    ax, ay = door[0] - standoff[0], door[1] - standoff[1]
    span = hypot(ax, ay)
    if span < 1e-6 or DOOR_ALIGN_THROUGH_UNITS <= 0.0:
        return door
    return (door[0] + DOOR_ALIGN_THROUGH_UNITS * ax / span,
            door[1] + DOOR_ALIGN_THROUGH_UNITS * ay / span)


def door_entry_command(
    entry: DoorEntry, position: Point, heading: float, door_position: Point
) -> tuple[ControlCommand, str]:
    """One tick of the door-entry sequencer: (command, dashboard phase).

    APPROACH walks to the standoff (pivoting in place when the turn is
    sharper than ``DOOR_PIVOT_DEGREES``), ALIGN rotates in place until the
    facing is within ``DOOR_ALIGN_DEGREES`` of the door, PUSH holds forward
    with no steering at all until the blackout ends the state. Mutates
    ``entry.phase``; falls through phase boundaries so the tick that
    completes one phase already acts on the next.

    ALIGN faces DOWN THE AXIS (:func:`_align_aim_point`) rather than at the
    doorway, because arrival at the mouth is a proximity event and can leave
    the toon level with the doorway or past it -- where "turn to face that
    point" is a turn sideways or backwards.
    """
    if entry.standoff is None:
        return drive_toward_command(position, heading, door_position), "DIRECT"
    if entry.phase == "APPROACH":
        if distance(position, entry.standoff) <= DOOR_STANDOFF_REACHED_UNITS:
            entry.phase = "ALIGN"
        else:
            command = drive_toward_command(position, heading, entry.standoff)
            if abs(command.heading_error) > DOOR_PIVOT_DEGREES:
                command = replace(command, forward=False)
            return command, "TO STANDOFF"
    if entry.phase == "ALIGN":
        command = _turn_toward(
            position, heading,
            _align_aim_point(entry.standoff, door_position),
        )
        if abs(command.heading_error) > DOOR_ALIGN_DEGREES:
            return command, "FACING DOOR"
        entry.phase = "PUSH"
    # PUSH: squared up on the perpendicular -- straight in, no steering,
    # until the loading-screen blackout advances the leg.
    return (
        ControlCommand(
            forward=True,
            left=False,
            right=False,
            arrived=False,
            heading_error=0.0,
            lookahead_point=(float(door_position[0]), float(door_position[1])),
            distance_to_target=distance(position, door_position),
            segment_index=0,
        ),
        "PUSHING IN",
    )


def tunnel_tick(nav, directive, drive, controller) -> str | None:
    """Hold into the entrance until the loading screen goes black.

    A tunnel is entered the old way: steer-while-walking at the mouth. A
    DOOR is entered squarely -- walk to a standoff point out on the door's
    own axis, rotate in place until facing the door, then hold forward only
    (``door_entry_command``) -- because door triggers reject the grazing
    approach the arc produces. Sequencer state lives on ``drive.door_entry``,
    which ``invalidate_route`` resets with the rest of the leg's steering.

    The axis comes from the EXTRACTED WORLD first (``door_entry_from_world``:
    the DNA's own outward normal and a standoff chosen against the walkable
    mask), and only failing that from the graph's street-side perpendicular
    behind ``door_entry_applies``.  That ordering is the fix for the live
    "the bot cannot walk into Toon HQ": a playground door had no derivable
    perpendicular, so it took the plain hold and drove blind on whatever
    heading arrival caught it with -- a median 63 degrees off the way in, and
    38 zone transitions out of 199 tries.

    On coordinate loss the last known pose keeps the keys held, which is the
    whole reason ``drive.position``/``heading`` survive a brief loss.

    Returns a dashboard status suffix, or None for the plain tunnel hold.
    """
    if drive.position is None or drive.heading is None:
        return None
    graph = nav.graph_for(directive.leg)
    target = nav.target_for(directive.leg_index)
    if isinstance(target, POINT_TARGETS):
        # A destination only the extracted world knows.  There is no graph
        # node here, so the graph-derived standoff cannot be computed -- but
        # the extracted door below carries its own, which is the whole reason
        # this branch is no longer a dead end.
        node, target_position = {}, target.point
    else:
        node = graph.nodes[target]
        target_position = tuple(node["pos"])
    status = None
    world_door = _door_for_leg(nav, directive.leg, directive.leg_index)
    entry = door_entry_from_world(world_door)
    if entry is not None:
        # The door's own origin, not the graph node's position: the node sits
        # wherever the toon stood when somebody recorded it (up to 7.1 units
        # off in Toontown Central), and PUSH aims straight at what it is given.
        target_position = world_door.position
        if drive.door_entry is None:
            drive.door_entry = entry
        drive.command, status = door_entry_command(
            drive.door_entry, drive.position, drive.heading, target_position
        )
    elif node.get("type", "waypoint") == "door" and door_entry_applies(
        directive.leg.graph_name, graph
    ):
        if drive.door_entry is None:
            drive.door_entry = DoorEntry(
                door_standoff(
                    graph, target, standoff_distance=DOOR_STANDOFF_UNITS
                )
            )
        drive.command, status = door_entry_command(
            drive.door_entry, drive.position, drive.heading, target_position
        )
    else:
        drive.command = drive_toward_command(
            drive.position, drive.heading, target_position
        )
    controller.apply(drive.command)
    return status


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
    # Raw per-tick battle signal (red gag panel on screen); the runner
    # debounces it over BATTLE_CONFIRM_TICKS consecutive ticks.
    battle: bool = False
    # The BOT is deliberately covering the F1 coordinate panel (the Shticker
    # book, open for a post-interaction progress re-read). Coordinates are
    # unreadable by design, so no clock may accrue against them -- see the
    # rebase at the top of update(). Additive; defaults to the old behaviour.
    panel_blocked: bool = False
    # The route planner refused the most recent plan attempt (it is made by the
    # live loop, which owns the graphs). Reported here rather than raised at the
    # plan site so a detector can offer a recovery; with no detector registered
    # the runner fails the mission exactly as the escaping ValueError used to.
    plan_failure: PlanFailure | None = None
    # How far the last pose the loop READ is from the nearest non-walkable cell
    # of this leg's extracted region (``WalkableRegion.boundary_margin``), or
    # None when the zone has no extracted world or the loop is holding no pose.
    #
    # **None means "behave exactly as before this field existed"** and it is the
    # common answer, not an edge case: twenty-odd zones have no region, an
    # interior visit and every zone crossing drop the pose
    # (``DrivingState.clear_perception``), and the FM-3 wiggle's own home
    # ground -- the tick after a tunnel -- has neither. Measured over every
    # recording on disk, 6 071 of 40 416 forward-pulsing ticks are held with no
    # pose at all. Read only by :meth:`MissionRunner._wiggle_step`.
    boundary_margin: float | None = None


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
    # Recovery pulse: press forward briefly to make the post-zone-entry
    # camera settle so the oversized info bubble returns to the OCR ROI.
    wiggle_forward: bool = False
    # Cosine left/right sweep layered on the forward pulse (Part B2): +1 steers
    # LEFT, -1 steers RIGHT, 0 straight. Derived purely from ``observation.now``
    # so it is deterministic and carries no new wall-clock state.
    #
    # **IT IS NO LONGER TIED TO** ``wiggle_forward``, which is the whole of the
    # quay fix: the two used to be emitted together, so the runner could not
    # turn without stepping and suppressing the step would have disabled the
    # recovery outright. A tick with ``wiggle_turn`` non-zero and
    # ``wiggle_forward`` False is the recovery TURNING IN PLACE -- which is what
    # FM-3 says un-sticks the oversized F1 bubble anyway, and what
    # ``indoor_visit.WIGGLE`` already ships one storey down.
    wiggle_turn: int = 0
    # ---- integration seam (additive; default = pre-integration behavior) ----
    # ``controls_enabled`` is the key-sender gate the live loop mirrors onto
    # KeyController.enabled (False in IDLE / after a laff reset).
    # ``handler_command`` is a steering command a state handler wants applied
    # this tick (e.g. door-recovery walking forward); None means fall back to
    # release_keys / hold_forward as before.
    controls_enabled: bool = True
    handler_command: ControlCommand | None = None
    # Hold Toontown's JUMP key (Ctrl) this tick. Only a state handler asks for
    # it (unstick recovery); it rides beside ``handler_command`` rather than
    # inside it because ControlCommand is the steering seam -- see
    # HandlerResult.jump.
    jump: bool = False


# The stand-in for "this zone has no hand graph".  Module-level and shared,
# because it is immutable in practice (nothing ever adds a node to it) and
# building one per call would allocate on the driving path.
_EMPTY_GRAPH = nx.Graph(name="(no hand graph)")


@dataclass
class NavigationResources:
    """The graphs, planners and per-leg targets the live loop steers against.

    Mutable and shared on purpose.  ``graphs``/``planners`` grow lazily
    (``ensure_graphs`` / ``planner_for`` load a street the first time a task
    routes there) and ``targets`` is REPLACED wholesale whenever the executor
    swaps missions -- it is indexed by leg, so a stale one drives the new legs
    against the old destinations, which is how a Silly Street task once walked
    the toon to Loopy Lane.

    Bundling the three is not tidiness: it is what lets the steering below be
    module-level functions with their inputs written down, instead of closures
    reaching into ``main``'s locals.  Rebinding ``targets`` on this object also
    removes a ``nonlocal``, so the "resolve everything before load_mission"
    rule has one place to live rather than one per capture site.
    """

    graphs: dict[str, nx.Graph]
    planners: dict[str, GraphPlanner]
    targets: list[Hashable]
    # "model" drives a flow field over the zone's real collision geometry
    # (data/world/*.json); "graph" drives the hand-made polyline.  Per-leg,
    # not global: a zone with no extracted world silently keeps the graph, so
    # a mission that crosses into one is driven, not refused -- which is also
    # why this default is safe.
    #
    # MODEL IS THE DEFAULT since 2026-08-06.  Measured live over the same
    # injected tour, restricted to Loopy Lane driving ticks so the zone mix is
    # not a confound: a cog was on screen on 7.8% of the field's ticks against
    # 22.0% of the graph's, a cog BLOCKED the way on 0.3% against 4.0%, and the
    # nearest cog's p90 apparent size was 0.0566 against 0.0765 (0.045 is the
    # calibrated "far" line, so bigger is closer).  Battles per 100 units --
    # the metric this was meant to settle -- did NOT separate at that sample
    # size (0 in 2311 units against 1 in 2143), and it would take dozens of
    # runs to; the threat-exposure distributions are the same claim measured
    # on thousands of ticks instead of one rare event.  ``--nav graph``
    # restores the old behaviour whole.
    mode: str = "model"
    regions: dict[str, object] = field(default_factory=dict)
    # The follower settings this RUN drives with, so an A/B of a steering
    # constant is a command-line argument rather than an edit to a module
    # between two runs. A live run tests whatever is on disk at launch, so the
    # edit-a-constant form cannot be told apart afterwards from a run where
    # somebody forgot -- and the recording carries no config.
    follower_config: FieldFollowerConfig = field(
        default_factory=FieldFollowerConfig)
    _keepout_cache: dict = field(default_factory=dict)
    # Zones this run has established have no hand graph -- see ``ensure_graph``.
    # Remembered so the load is not retried (and the note not reprinted) on
    # every mission swap through a zone the walk merely passes through.
    ungraphed: set[str] = field(default_factory=set)
    # Entrances this run has already been swallowed by, per zone.  A door that
    # captured the toon once will capture it again from the same route -- live
    # 2026-08-08 the same nameless Loopy Lane door took the toon twice in
    # ninety seconds, at a pose identical to the decimal, because walking back
    # out and replanning reproduces the approach that went wrong.  Priced up in
    # the field (never CUT from the mask: a keep-out big enough to cover a
    # doormat can pinch a street in two, and a severed zone is an unroutable
    # leg), so the route prefers to go round and nothing becomes unreachable.
    blundered: dict[str, list[Point]] = field(default_factory=dict)

    def avoid_entrance(self, zone: str | None, point: Point | None) -> bool:
        """Remember an entrance the toon walked into by mistake.  New = True."""
        if not zone or point is None:
            return False
        known = self.blundered.setdefault(zone, [])
        if any(_point_dist(p, point) < 1.0 for p in known):
            return False
        known.append((float(point[0]), float(point[1])))
        return True

    def graph_for(self, leg: Leg) -> nx.Graph:
        """This leg's hand graph, or an EMPTY one when the zone has none.

        Fourteen streets and six playgrounds have an extracted region and no
        ``graphs.json`` entry, and a cross-hood walk crosses them
        (docs/CROSS_TOONTOWN.md §4).  An empty graph is the honest stand-in
        rather than None: every caller here asks it either ``node in
        graph.nodes`` (False, correctly -- there is no such node) or
        ``graph.nodes(data=True)`` (nothing to iterate).  Returning None would
        turn each of those into an AttributeError at a different call site.

        Such a leg is driven by the FLOW FIELD, which needs the region and not
        the graph.  If the field cannot be built, ``plan_leg`` refuses with the
        POINT_TARGETS message rather than falling back to a graph planner that
        has nothing to plan on.
        """
        graph = self.graphs.get(leg.graph_name)
        return _EMPTY_GRAPH if graph is None else graph

    def planner_for_leg(self, leg: Leg) -> GraphPlanner:
        return self.planners[leg.graph_name]

    def target_for(self, leg_index: int) -> Hashable:
        return self.targets[leg_index]

    def ensure_graph(self, graphs_path, name: str, log=print) -> bool:
        """Load ``name``'s hand graph, or record that the zone simply has none.

        True when a graph (and its planner) are loaded.  **False is a normal
        answer**: twenty of the thirty extracted zones have no ``graphs.json``
        entry, and a cross-hood walk crosses them, so a leg planned in one is
        driven on the flow field with ``graph_for`` handing back an empty graph
        (docs/CROSS_TOONTOWN.md §4).

        A zone with NEITHER a graph nor a region still raises, exactly as it
        did: that is a mission naming a place this repo has never heard of, and
        swallowing it would turn a clear "Unknown graph" into a leg that plans
        nothing for a reason nobody can see.  ``--nav graph`` reaches the same
        raise, because it has no region either way.

        The planner is built BEFORE the graph is stored, as ``ensure_graphs``
        always did: it validates the graph, and a graph left in ``graphs``
        without its planner turns a clear routing error into a KeyError at the
        first ``plan()``.
        """
        if name in self.graphs:
            return True
        if name in self.ungraphed:
            return False
        try:
            graph = load_named_graph(graphs_path, name)
        except (ValueError, OSError) as error:
            if self.region_for(name) is None:
                raise
            self.ungraphed.add(name)
            log(f"nav: {name} has no hand graph; driving it on the extracted "
                f"world ({error})")
            return False
        self.planners[name] = GraphPlanner(graph)
        self.graphs[name] = graph
        return True

    def region_for(self, name: str):
        """The extracted walkable region for a zone key, or None."""
        if self.mode != "model":
            return None
        if name not in self.regions:
            from ttbot.navigation.world_region import load_region
            self.regions[name] = load_region(name)
        return self.regions[name]

    def resolve_targets(self, mission) -> list:
        """Every leg's target id, resolved against whatever graph it has.

        ``graph_for``'s empty stand-in is what makes an ungraphed leg resolve
        at all: a :class:`TunnelTarget` / :class:`DoorTarget` /
        :class:`StandTarget` / :class:`InteriorLabelTarget` finds no node in it
        and answers with ITSELF, carrying the extracted world point the field
        is seeded from.
        """
        return [leg.target.resolve(self.graph_for(leg)) for leg in mission.legs]

    def region_for_leg(self, leg: Leg):
        """The extracted walkable region for this leg's zone, or None.

        None is the ordinary answer for any zone ``tools.extract_world`` has
        not covered -- the caller falls back to the graph planner rather than
        failing the leg.

        INTERIORS answer this too, as of 2026-08-07: an interior's key IS its
        graphs.json key, so writing ``data/world/indoor1.json`` is the whole of
        turning that room's legs onto the field.  The hand graphs are still
        loaded and still resolve the leg TARGETS -- only the goal point and the
        steering come from the model.
        """
        return self.region_for(leg.graph_name)

    def masked_region(self, region, hazards):
        """``region`` with hazard discs cut out of the walkable mask.

        The field's ``extra_cost`` already prices a dock so the ROUTE avoids
        it, but the route is not the only thing that can put the toon on the
        boards: ``GapPlanner`` builds its wall histogram from the region's
        mask, so an avoidance arc around a cog would happily choose a gap that
        crosses the dock.  Cutting the mask closes that path too -- a dock
        becomes a wall the cog avoider steers around rather than a cell the
        planner merely prefers to skip.  Cached because the cut costs a fresh
        distance transform.
        """
        if not hazards:
            return region
        key = (region.key, tuple(sorted(hazards)))
        if key not in self._keepout_cache:
            # Each hazard carries its OWN radius from the extraction: a party
            # gate is not a fishing dock.
            self._keepout_cache[key] = region.with_keepout(list(hazards))
        return self._keepout_cache[key]

@dataclass
class DrivingState:
    """What the live loop carries from one tick to the next while driving.

    Three groups, each invalidated by a different event, which is precisely
    why they were so easy to get out of step as loose locals:

    * **The route** (``follower``/``route``/``command``/``unbiased_command``)
      belongs to one leg on one graph.  A replan edge, a mission swap or a
      zone transition invalidates all four together -- :meth:`invalidate_route`.
    * **The pose** (``position``/``heading``/``smoothed_coordinate``) is the
      last good coordinate read, deliberately kept across a brief loss so the
      tunnel hold and the dashboard have something to work with.  A zone
      transition drops it -- :meth:`clear_perception`.
    * **The per-tick debug/telemetry** (``avoidance``, ``cog_view_frame``,
      ``door_state``, ``door_shaped``, ``door_masked``) is recomputed each
      tick and reset by :meth:`begin_tick`.

    ``plan_failure`` is the odd one out: it lives exactly one tick, from the
    plan attempt that raised it to the runner tick that consumes it.
    """

    follower: PathFollower | FieldFollower | None = None
    route: object | None = None
    command: ControlCommand | None = None
    unbiased_command: ControlCommand | None = None
    position: Point | None = None
    heading: float | None = None
    smoothed_coordinate: dict | None = None
    avoidance: object | None = None
    cog_view_frame: "np.ndarray | None" = None
    door_state: object | None = None
    door_shaped: bool = False
    door_masked: bool = False
    plan_failure: PlanFailure | None = None
    # The door-entry sequencer's progress (see tunnel_tick). Belongs to the
    # route group: it describes one leg's final approach, so anything that
    # invalidates the route has also invalidated where "in front of the
    # door" is.
    door_entry: "DoorEntry | None" = None
    # WHERE THIS LEG IS DRIVING TO, in the leg's own frame, remembered from the
    # plan. Route group, because it is the goal the route was built for. It is
    # what ``entry_check`` compares a crossing against, and it is kept here
    # rather than recomputed per tick because ``_target_point`` may consult the
    # extracted region and the answer cannot change without a replan.
    target_point: Point | None = None

    def invalidate_route(self) -> None:
        """Drop the route and the steering derived from it (replan pending)."""
        self.follower = None
        self.route = None
        self.command = None
        self.unbiased_command = None
        self.door_entry = None
        self.target_point = None

    def clear_perception(self) -> None:
        """Drop the pose and the vision state (a zone transition happened).

        The coordinate frame just changed, so a cached position is not merely
        stale, it is meaningless in the new zone.
        """
        self.position = None
        self.heading = None
        self.smoothed_coordinate = None
        self.avoidance = None
        self.cog_view_frame = None

    def begin_tick(self) -> None:
        """Reset the per-tick door readout so a skipped tick reports nothing."""
        self.door_state = None
        self.door_shaped = False
        self.door_masked = False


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
                       -> DRIVING when a valid fix shows the toon escaped the
                          entrance (same leg is replanned from the new pose)
                       -> FAILED after stuck_timeout without a black screen
      RETURNING        the active leg carries a ``teleport_to`` shortcut and a
                       book-reset handler is registered: instead of walking the
                       street to its tunnel, drive the Shticker book's "Back to
                       Playground" button.
                       -> TRANSITION (leg advances) once the teleport lands
                       -> RESET if the book could not be driven
      TRANSITION       zone loading; coordinates reset, next graph loads,
                       coordinate loss is expected during transition_grace.
                       -> DRIVING on coordinate lock in the new zone
                       -> FAILED after reacquire_timeout without a lock
      BATTLE           a cog battle is running: all keys released, no
                       wiggling, and none of the stuck/reacquire timers
                       apply (a battle is not "stuck"). Entered from
                       ACQUIRING, DRIVING, or TRANSITION when the battle
                       signal holds for battle_confirm_ticks consecutive
                       ticks while coordinates are lost.
                       -> ACQUIRING when the battle signal disappears AND
                          coordinates re-lock (replan from wherever the
                          toon ends up)
                       -> FAILED after battle_timeout
      DONE             past the final leg of a non-cycling mission.
      FAILED           all keys released; ``failure`` explains why.
    """

    IDLE = "IDLE"
    ACQUIRING = "ACQUIRING"
    DRIVING = "DRIVING"
    ENTERING_TUNNEL = "ENTERING TUNNEL"
    TRANSITION = "TRANSITION"
    BATTLE = "BATTLE"
    RECOVER_DOOR = "RECOVER DOOR"
    RECOVER_LOCALIZATION = "RECOVER LOCALIZATION"
    RECOVER_LAFF = "RECOVER LAFF"
    RECOVER_STUCK = "RECOVER STUCK"
    RESET = "RESET"
    RETURNING = "RETURNING"
    DONE = "DONE"
    FAILED = "FAILED"

    # States whose per-tick body is delegated to an injected StateHandler.
    HANDLER_STATES = (
        BATTLE, RECOVER_DOOR, RECOVER_LOCALIZATION, RECOVER_LAFF,
        RECOVER_STUCK, RESET, RETURNING,
    )

    # States that are actively navigating the mission (as opposed to IDLE, a
    # terminal state, or a recovery handler running its own show).
    DRIVING_STATES = (ACQUIRING, DRIVING, ENTERING_TUNNEL, TRANSITION)

    # States a confirmed battle preempts. ENTERING_TUNNEL is absent on purpose:
    # the black screen it is waiting for suppresses the battle signal anyway,
    # and its own timeout is the right answer there.
    BATTLE_ENTRY_STATES = (ACQUIRING, DRIVING, TRANSITION)

    STATUS = {
        IDLE: "IDLE - WAITING TO START",
        ACQUIRING: "WAITING FOR COORDINATES",
        DRIVING: "DRIVING",
        ENTERING_TUNNEL: "ENTERING TUNNEL",
        TRANSITION: "TRANSITION - WAITING FOR COORDINATES",
        BATTLE: "IN BATTLE",
        RECOVER_DOOR: "RECOVERING - WRONG DOOR",
        RECOVER_LOCALIZATION: "RECOVERING - POSITION OFF-GRAPH",
        RECOVER_LAFF: "HEALING - WAITING FOR LAFF",
        RECOVER_STUCK: "RECOVERING - WEDGED, WIGGLING FREE",
        RESET: "RESETTING - RETURN TO PLAYGROUND",
        RETURNING: "BOOK - BACK TO PLAYGROUND",
        DONE: "MISSION COMPLETE",
        FAILED: "FAILED",
    }

    def __init__(
        self,
        mission: Mission,
        *,
        reacquire_timeout: float = REACQUIRE_TIMEOUT_S,
        stuck_timeout: float = STUCK_TIMEOUT_S,
        entrance_escape_distance: float = ENTRANCE_ESCAPE_DISTANCE,
        transition_grace: float = TRANSITION_GRACE_S,
        progress_epsilon: float = 1.0,
        wiggle_after: float = WIGGLE_AFTER_S,
        wiggle_on: float = WIGGLE_ON_S,
        wiggle_off: float = WIGGLE_OFF_S,
        wiggle_turn_period: float = WIGGLE_TURN_PERIOD_S,
        wiggle_forward_min_margin: float = WIGGLE_FORWARD_MIN_MARGIN,
        sprint_window: float = SPRINT_WINDOW_S,
        battle_timeout: float = BATTLE_TIMEOUT_S,
        battle_confirm_ticks: int = BATTLE_CONFIRM_TICKS,
        coord_loss_timeout: float = DRIVING_COORD_LOSS_TIMEOUT_S,
        start_idle: bool = False,
        task_provider: TaskProvider | None = None,
        detectors: "Sequence[AnomalyDetector]" = (),
        handlers: "dict[str, StateHandler] | None" = None,
        playground_of=None,
    ) -> None:
        self.mission = mission
        # graph key -> the playground graph it hangs off (itself for a
        # playground). Only consulted when a COMPLETED book reset could not
        # read where it landed -- see _apply_handler_result's RESET branch.
        # None (the pure-state tests, and any caller with no graphs) keeps the
        # old behaviour: park with no graph swap.
        self.playground_of = playground_of
        self.reacquire_timeout = reacquire_timeout
        self.stuck_timeout = stuck_timeout
        self.entrance_escape_distance = entrance_escape_distance
        self.transition_grace = transition_grace
        self.progress_epsilon = progress_epsilon
        self.wiggle_after = wiggle_after
        self.wiggle_on = wiggle_on
        self.wiggle_off = wiggle_off
        self.wiggle_turn_period = wiggle_turn_period
        self.wiggle_forward_min_margin = wiggle_forward_min_margin
        self.sprint_window = sprint_window
        self.battle_timeout = battle_timeout
        self.battle_confirm_ticks = battle_confirm_ticks
        self.coord_loss_timeout = coord_loss_timeout
        # ---- integration seam (wave-2): injected detectors + handlers ----
        # Empty/None defaults keep the FSM byte-for-byte identical to the
        # pre-integration runner: no detector fires, RECOVER_DOOR/RESET are
        # unreachable, and BATTLE keeps its built-in inline behavior.
        self.task_provider: TaskProvider = task_provider or NullTaskProvider()
        self.detectors: tuple[AnomalyDetector, ...] = tuple(detectors)
        self.handlers: dict[str, StateHandler] = dict(handlers or {})
        self.state = self.IDLE if start_idle else self.ACQUIRING
        self._controls_enabled = not start_idle
        self.current_task = None
        # Ground-truth "where the toon is" (see CurrentArea). Seeded from the
        # active leg's graph -- the best available guess at construction/START,
        # later overwritten by tunnel transitions and (highest priority) the
        # book reset's "You are in:" reading.
        self._last_now: float | None = None
        self.current_area = CurrentArea()
        self._set_current_area(
            self.mission.legs[0].graph_name,
            source=CurrentArea.SOURCE_START,
            now=None,
            tentative=True,
        )
        self._last_anomaly: AnomalyEvent | None = None
        # Which observed area has already been answered with a "the mission
        # has no leg here, go home" reset (see _reconcile_leg_with_area).  One
        # per area, so a mission that fits nowhere parks instead of teleporting
        # round the neighbourhood.
        self._reconcile_reset_stamp: tuple | None = None
        # Why the CURRENT (or most recent) RESET/RETURNING is running, stamped
        # at every entry into either state: "anomaly:<kind>",
        # "escalated:<state>", "requested:<reason>" or "returning". The
        # registered book-reset handler reads it (reset_context_fn) to decide
        # whether an already-in-playground read may finish the reset in place
        # -- only causes where the game itself relocated the toon qualify
        # (see book_reset.BookResetHandler.IN_PLACE_CONTEXTS).
        self.reset_context: str = ""
        # Where a DEFERRING recovery hands the tick back to (HandlerResult.
        # DEFER): the driving state the run was in when the anomaly fired,
        # plus its clock baselines. Captured only when a recovery is entered
        # from a NON-handler state, so an escalation chain
        # (RECOVER_STUCK -> RESET) still unwinds to the original DRIVING tick
        # rather than to the handler that already gave up. None means "no
        # origin recorded": a DEFER is then treated as BUSY, which is what
        # keeps RETURNING -- a planned mission step, not a recovery -- on its
        # existing hold.
        self._defer_origin: tuple[str, float | None, float | None,
                                  float | None] | None = None
        # An open deferral EPISODE: the anomaly kind currently bouncing off an
        # unavailable recovery, and when it started. Its only job is to keep
        # the churn quiet -- one console line and one pinned moment per
        # episode, not one per re-fire.
        self._defer_kind: str | None = None
        self._defer_since: float | None = None
        self._defer_logged_at: float = 0.0
        # Not before this time may the deferred anomaly re-enter its recovery
        # (see DEFER_RETRY_S / _trigger_anomaly).
        self._defer_retry_at: float = 0.0
        # Called on every DEFER as ``(kind, detail)``. The live loop uses it to
        # bound the episode: a recovery that cannot start has no end of its own
        # (FM-87), and a run bouncing DRIVING <-> RESET once a second for
        # minutes is not recovering, it is only spending laps. Optional and
        # assigned after construction, because the loop's handler is a closure
        # over locals this object does not exist for yet; None keeps the pure
        # state-machine tests exactly as they were.
        self.on_defer = None
        self._handler_command: ControlCommand | None = None
        self._handler_hold_forward = False
        self._handler_detail = ""
        self._handler_wiggle_forward = False
        self._handler_wiggle_turn = 0
        self._handler_jump = False
        self.leg_index = 0
        self.failure: str | None = None
        self.state_entered: float | None = None
        self._best_distance: float | None = None
        self._last_progress: float | None = None
        self._coords_lost_since: float | None = None
        self._battle_ticks = 0
        self._pending: set[str] = set()

    @property
    def leg(self) -> Leg:
        return self.mission.legs[self.leg_index]

    def _describe_leg(self) -> str:
        return (
            f"leg {self.leg_index + 1}/{len(self.mission.legs)} "
            f"({self.leg.description})"
        )

    def _enter(
        self,
        state: str,
        now: float,
        *,
        anomaly: str | None = None,
        reason: str | None = None,
    ) -> None:
        previous = self.state
        self.state = state
        self.state_entered = now
        if state == self.DRIVING:
            self._best_distance = None
            self._last_progress = now
        self._emit_transition(previous, state, anomaly=anomaly, reason=reason)

    # ---- observability ------------------------------------------------------
    #
    # The flight recorder's `events.jsonl` is the second channel telemetry
    # cannot provide: a tick stream says what the bot saw, an event stream says
    # what HAPPENED.  Every emit below is edge-triggered (a real state change, a
    # handler outcome, an anomaly) and every one of them is a no-op costing a
    # module attribute lookup when nothing is recording, which is what lets them
    # sit on the FSM's hot path.  Nothing here may change a decision.

    def _emit_transition(
        self,
        previous: str,
        new: str,
        *,
        anomaly: str | None = None,
        reason: str | None = None,
    ) -> None:
        """One FSM edge -> one ``fsm_transition`` event (plus battle entry).

        A re-entry into the state the runner is already in is NOT an edge and
        is dropped here rather than at each call site: ``_advance`` re-enters
        DRIVING on every ordinary leg arrival, and that is a ``mission``
        leg_advance event, not a transition.
        """
        if previous == new:
            return
        emit_event(
            "fsm_transition",
            {
                "from": previous,
                "to": new,
                "anomaly": anomaly,
                "reason": reason,
            },
        )
        if new == self.BATTLE:
            # A fight is worth the video whichever door it came in through --
            # the confirmed-signal preempt or a BATTLE_ENTERED detector -- and
            # this is the one place both of them pass.
            emit_event("battle_start", {"state_from": previous})
            pin_moment(f"battle entered from {previous}")

    def _fail(self, reason: str, now: float) -> None:
        self.failure = reason
        emit_event(
            "mission",
            {"event": "failed", "leg": self.leg_index, "detail": reason},
        )
        pin_moment(f"mission failed: {reason}")
        self._enter(self.FAILED, now, reason=reason)

    def _advance(self, now: float, *, via_transition: bool) -> None:
        next_index = self.leg_index + 1
        if next_index >= len(self.mission.legs):
            if self.mission.cycle_from is None:
                emit_event(
                    "mission",
                    {
                        "event": "done",
                        "leg": self.leg_index,
                        "detail": self.leg.description,
                    },
                )
                self._enter(self.DONE, now, reason="final leg reached")
                return
            next_index = self.mission.cycle_from
        previous_graph = self.leg.graph_name
        self.leg_index = next_index
        emit_event(
            "mission",
            {
                "event": "leg_advance",
                "leg": next_index,
                "detail": self.leg.description,
            },
        )
        self._pending.add("replan")
        if self.leg.graph_name != previous_graph:
            self._pending.add("graph")
        if via_transition:
            # The coordinate frame changed zones: clear samples and heading
            # cache, and wait for 5 fresh stable samples before planning. The
            # zone changed, so ground-truth area moves to the next leg's graph
            # (today's implicit behaviour, now explicit on CurrentArea).
            self._pending.add("reset")
            self._set_current_area(
                self.leg.graph_name,
                source=CurrentArea.SOURCE_TRANSITION,
                now=now,
            )
            self._enter(self.TRANSITION, now, reason="leg advance (zone change)")
        else:
            self._enter(self.DRIVING, now, reason="leg advance")

    def _rebase_clocks(self, previous_now: float | None, now: float) -> None:
        """Push every deadline forward by this tick, as if it had not happened.

        For a tick where a missing coordinate lock is somebody's DESIGN rather
        than a fault -- today only the bot's own book over the panel
        (``panel_blocked``).  Leaving the clocks to run instead is how a
        post-battle re-read once failed a mission with "no coordinate lock
        within 15s" while the bot was holding the book itself (FM-22).
        """
        elapsed = 0.0 if previous_now is None else now - previous_now
        for attr in ("state_entered", "_last_progress", "_coords_lost_since"):
            value = getattr(self, attr)
            if value is not None:
                setattr(self, attr, value + elapsed)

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

    def update(
        self, observation: Observation, snapshot: TickSnapshot | None = None
    ) -> Directive:
        """Advance one tick.

        ``snapshot`` is the richer perception bundle the live loop supplies so
        registered detectors/handlers can inspect the frame and pose.  It is
        optional: when omitted (the pure state-machine tests) no detector is
        polled and no handler runs, so the FSM behaves exactly as before.
        """
        now = observation.now
        previous_now, self._last_now = self._last_now, now
        # Fresh each tick: only a handler that runs BUSY this tick sets these.
        self._handler_command = None
        self._handler_hold_forward = False
        self._handler_detail = ""
        self._handler_wiggle_forward = False
        self._handler_wiggle_turn = 0
        self._handler_jump = False
        if self.state == self.IDLE:
            return self._idle_tick(observation)
        if self.state in (self.DONE, self.FAILED):
            return self._directive(observation, release_keys=True)
        if self.state_entered is None:
            self.state_entered = now
            self._last_progress = now
        # A real battle hides the coordinate panel, so the battle signal
        # only counts while coordinates are lost and the screen is not a
        # loading blackout; it must hold for battle_confirm_ticks
        # consecutive ticks before the runner believes it.
        #
        # Counted ABOVE the panel_blocked branch below, and deliberately: a cog
        # can walk into the toon while the bot is holding its own book open, and
        # with this accounting on the far side of that early return the FSM was
        # blind to it for the whole read. Live 2026-07-28 that let a bump-fight
        # during the executor's VERIFY check run unnoticed to the point where
        # the coords-lost watchdog escalated into a book reset the game will not
        # serve mid-battle (the FM-15 ending, reached down the VERIFY path). The
        # signal is safe to trust here because ``is_battle_frame`` gates on the
        # RED gag panel's colour and aspect -- the open book is a cream page and
        # cannot produce one -- and battle_confirm_ticks still applies.
        if (
            observation.battle
            and not observation.coordinates_ready
            and not observation.black_screen
        ):
            self._battle_ticks += 1
        else:
            self._battle_ticks = 0
        battle_confirmed = (
            self._battle_ticks >= self.battle_confirm_ticks
            and self.state in self.BATTLE_ENTRY_STATES
        )

        if (
            observation.panel_blocked
            and self.state in self.DRIVING_STATES
            and not battle_confirmed
        ):
            # The bot has the Shticker book open over the F1 panel (the
            # executor verifying a believed-complete task, or the refresh after
            # a building visit). Coordinates are unreadable BY
            # DESIGN, so every clock that punishes a missing lock is rebased by
            # this tick's delta instead of being left to run: live (2026-07-26)
            # a post-battle re-read blinded the reacquire timer and failed the
            # mission with "no coordinate lock within 15s" while the bot was
            # itself holding the book. Keys are released for the same reason --
            # steering blind into a shop door is the other way this ends badly.
            # Handler states (BATTLE/RESET) are excluded: the reset opens the
            # book on purpose and must keep running. A CONFIRMED battle is
            # excluded too and falls through to the entry below: the book read
            # is worthless once the screen belongs to a fight, and the fight is
            # the thing that has to be dealt with.
            self._rebase_clocks(previous_now, now)
            return self._directive(observation, release_keys=True)
        if observation.coordinates_ready:
            self._coords_lost_since = None
        elif self._coords_lost_since is None:
            self._coords_lost_since = now

        release_keys = False
        if battle_confirmed:
            # Battle entry preempts the wiggle-state handlers so neither
            # the reacquire nor the stuck timeout can fire on this tick.
            release_keys = True
            # A confirmed fight resolves any open deferral episode: the blind
            # window ended in the state the run was waiting to be able to see.
            # _battle_ticks is counted above this dispatch and is not cleared
            # by _trigger_anomaly, so a battle that confirmed WHILE a recovery
            # was bouncing off the hidden book icon is entered on the first
            # tick back in DRIVING -- no ticks lost to re-confirmation.
            self._defer_origin = None
            self._defer_kind = None
            self._defer_since = None
            self._defer_retry_at = 0.0
            self._enter(self.BATTLE, now, reason="battle signal confirmed")
            self._enter_handler(self.BATTLE, snapshot)
        elif self.state == self.BATTLE:
            release_keys = self._battle_tick(observation, snapshot, now)
        elif self.state in self.HANDLER_STATES:
            # Every handler state except BATTLE (caught above, because it keeps
            # a built-in inline fallback when nothing is registered). Keyed off
            # HANDLER_STATES rather than a hand-written tuple so registering a
            # new recovery state is one edit, not two -- listing them here by
            # hand is exactly how RECOVER_LOCALIZATION was first added and
            # silently never ticked.
            release_keys = self._handler_state_tick(observation, snapshot, now)
        elif self._teleport_ready(snapshot):
            # The active leg's only job is to get the toon off this street and
            # into its playground, and the book does that in one click. Taken
            # BEFORE the ACQUIRING/DRIVING branches because the shortcut needs
            # no coordinate lock and no route: waiting for either would spend
            # exactly the seconds this is here to save.
            release_keys = True
            self.reset_context = "returning"
            self._enter(
                self.RETURNING,
                now,
                reason=f"teleport leg to {self.leg.teleport_to}",
            )
            self._enter_handler(self.RETURNING, snapshot)
        elif self.state in (self.ACQUIRING, self.TRANSITION):
            if observation.coordinates_ready:
                # Before planning the active leg, reconcile it against the
                # ground-truth area (a completed reset / a mission whose legs
                # don't cover where the toon stands). This is the general
                # mechanism _localize_to_playground's leg-search became: move
                # the pointer onto the leg for the toon's actual graph, or park
                # in IDLE if the mission has no such leg rather than plan in the
                # wrong coordinate frame and fail off-graph. Gated on a snapshot
                # so the pure state-machine tests keep their prior behavior.
                if snapshot is not None and self._reconcile_leg_with_area(
                        now, snapshot):
                    release_keys = True
                else:
                    self._enter(self.DRIVING, now, reason="coordinate lock")
            elif now - self.state_entered >= self.reacquire_timeout:
                release_keys = True
                self._fail(
                    "no coordinate lock within "
                    f"{self.reacquire_timeout:.0f}s on {self._describe_leg()}",
                    now,
                )
        elif self.state == self.DRIVING:
            event = self._poll_detectors(snapshot)
            if event is not None:
                # An anomaly hook fired: switch into the mapped recovery
                # state. This sits above the black-screen/arrival/progress
                # chain so a detector wins the tick it triggers.
                release_keys = True
                self._trigger_anomaly(event, now, snapshot)
            elif observation.plan_failure is not None:
                # The planner refused and NO detector claimed the refusal, so
                # nothing is registered that could recover from it. Fail with
                # the message the escaping ValueError used to produce, which is
                # the pre-seam behaviour exactly. A registered
                # PlanFailedDetector consumes the event in the branch above and
                # never reaches here.
                release_keys = True
                self._fail(
                    f"cannot plan {self.leg.description}: "
                    f"{observation.plan_failure.message}",
                    now,
                )
            elif observation.black_screen:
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
                    self._enter(
                        self.ENTERING_TUNNEL, now, reason="arrived at the mouth"
                    )
                else:
                    self._advance(now, via_transition=False)
            elif not observation.coordinates_ready:
                # Coordinate-blind: progress cannot be measured, so the
                # stuck clock pauses. Blindness is bounded separately,
                # leaving the battle check (which preempts this state
                # every tick) room to fire once the gag panel appears.
                self._last_progress = now
                if (
                    self._coords_lost_since is not None
                    and now - self._coords_lost_since
                    >= self.coord_loss_timeout
                ):
                    release_keys = True
                    self._fail(
                        "coordinates lost for "
                        f"{self.coord_loss_timeout:.0f}s while driving "
                        f"{self._describe_leg()}",
                        now,
                    )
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
            event = self._poll_detectors(snapshot)
            if event is not None:
                # THIS STATE HOLDS FORWARD BLIND AT A DOORWAY, which is why it
                # needs asking at all. It is entered by ARRIVING at the leg's
                # target -- so the crossing is usually that target's, and the
                # entry check answers EXPECTED and nothing happens -- but the
                # arrival is a proximity event on a standoff several units out
                # and the hold that follows is aimed at whatever heading the
                # toon had. Live 2026-08-08, with the door-entry sequencer in
                # the tree, EVERY door crossing of a whole run went DRIVING ->
                # ENTERING TUNNEL -> DONE, so a check polled only in DRIVING ran
                # exactly zero times on a run full of door entries. Only
                # detectors that opt in (POLL_STATES) are asked here; the stall
                # and coords-lost watchdogs are deliberately not among them.
                release_keys = True
                self._trigger_anomaly(event, now, snapshot)
            elif observation.black_screen:
                release_keys = True
                self._advance(now, via_transition=True)
            elif (
                observation.coordinates_ready
                and observation.distance_to_target is not None
                and observation.distance_to_target
                > self.entrance_escape_distance
            ):
                # Arrival is only a proximity event.  A grazing approach can
                # enter this state without touching the entrance trigger, and
                # the direct entry steering then has no route/corridor context
                # with which to recover.  Once a trustworthy pose says the
                # toon has left the entrance neighbourhood, restore ordinary
                # navigation on this SAME leg and rebuild the route from the
                # current position.  The generous threshold above prevents
                # coordinate noise at the arrival boundary from oscillating
                # DRIVING <-> ENTERING_TUNNEL.
                release_keys = True
                self._pending.add("replan")
                self._enter(
                    self.DRIVING, now, reason="escaped the entrance, replanning"
                )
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

    # ---- IDLE / start-stop --------------------------------------------------

    def _idle_tick(self, observation: Observation) -> Directive:
        """Keys off, poll the task provider, store the latest task.

        Resolving a Task into mission legs is wave-1 (task_resolver); for now
        a polled task is only stored and surfaced in status, and is NOT acked
        (the provider keeps offering it until resolution consumes it).
        """
        self._last_now = observation.now
        task = self.task_provider.poll()
        if task is not None:
            self.current_task = task
        return self._directive(observation, release_keys=True)

    def start(self) -> None:
        """Enable controls and begin the mission (dashboard Start button).

        A no-op unless the runner is parked in IDLE; from IDLE it re-enters
        ACQUIRING and requests a replan. Terminal states are not restarted.
        """
        if self.state in (self.DONE, self.FAILED):
            return
        self._controls_enabled = True
        if self.state == self.IDLE:
            self.state = self.ACQUIRING
            self._emit_transition(self.IDLE, self.ACQUIRING, reason="start()")
            self.state_entered = None
            self._last_progress = None
            self._coords_lost_since = None
            self._battle_ticks = 0
            self._pending.add("replan")
            # Seed the area from the active leg as a GUESS: an observed area
            # (INIT reading, completed reset, tunnel transition) is preserved,
            # so START does not overwrite where the toon actually is. The
            # precedence check lives in _set_current_area.
            self._set_current_area(
                self.leg.graph_name,
                source=CurrentArea.SOURCE_START,
                now=self._last_now,
                tentative=True,
            )

    def stop(self) -> None:
        """Disable controls and park in IDLE (dashboard Stop button).

        Callable from any non-terminal state; the next live tick releases the
        keys via the IDLE directive.
        """
        if self.state in (self.DONE, self.FAILED):
            return
        self._controls_enabled = False
        previous, self.state = self.state, self.IDLE
        self._emit_transition(previous, self.IDLE, reason="stop()")
        self.state_entered = None

    def load_mission(self, mission: Mission) -> None:
        """Swap in a new mission at runtime and re-arm for driving.

        Used by the task executor to run task-built missions one after another
        on the same runner. Resets the leg pointer, per-leg progress trackers,
        the battle debounce and every pending edge (replan/graph/reset), clears
        any prior failure, enables controls, and re-enters ACQUIRING so the live
        loop re-plans on the new graph from wherever the toon currently is.
        ``current_task``, the registered detectors and handlers are untouched.
        """
        self.mission = mission
        self.leg_index = 0
        self.failure = None
        self._controls_enabled = True
        previous, self.state = self.state, self.ACQUIRING
        self._emit_transition(
            previous, self.ACQUIRING, reason="load_mission()"
        )
        self.state_entered = None
        self._best_distance = None
        self._last_progress = None
        self._coords_lost_since = None
        self._battle_ticks = 0
        self._pending = {"replan", "graph", "reset"}
        # Seed the area from the new leg 0 -- but only as a GUESS. Which mission
        # was just loaded says nothing about where the toon is standing, so an
        # observed area (an INIT book reading, a completed reset) survives the
        # swap; ``tentative`` enforces that in _set_current_area.
        self._set_current_area(
            mission.legs[0].graph_name,
            source=CurrentArea.SOURCE_START,
            now=self._last_now,
            tentative=True,
        )

    def park(self) -> None:
        """Force IDLE with controls off from ANY state (executor abort/park).

        Unlike :meth:`stop`, this also recovers the runner from the terminal
        DONE/FAILED states so the executor can park after a failed task and let
        a later ``load_mission`` (a re-START, the next task) reuse the runner.
        """
        self._controls_enabled = False
        previous, self.state = self.state, self.IDLE
        self._emit_transition(previous, self.IDLE, reason="park()")
        self.state_entered = None
        self._battle_ticks = 0
        # Clearing the failure is load-bearing, not tidiness: the live loop
        # breaks (and the process exits) on any tick where directive.failure is
        # set and the executor is not handling it. A failure left standing after
        # the executor parked killed the bot on the VERY NEXT tick.
        self.failure = None

    def request_reset(
        self, reason: str = "", snapshot: TickSnapshot | None = None
    ) -> None:
        """Divert into the return-to-playground RESET chain on request.

        The TaskExecutor's escape hatch (the indoor recovery pipeline): a
        mission that FAILED, or a building visit with no way forward, is
        answered with the same book reset every watchdog escalates into -- the
        registered RESET handler drives Shticker book -> Back to Playground,
        reports DONE, the runner parks in IDLE, and the executor's post-reset
        resume re-plans the task from the playground.

        Callable from the terminal states on purpose: that is where the
        executor stands when it decides (a FAILED mission, or the DONE the
        approach mission parked on).  ``failure`` is cleared for the same
        reason :meth:`park` clears it -- the live loop exits the process on an
        unhandled failure tick.  A request made while a recovery handler is
        already running is ignored rather than allowed to stomp it; the
        executor only fires on DONE/FAILED ticks, so this is belt-and-braces.

        ``snapshot`` feeds the handler's ``enter`` hook exactly as an anomaly's
        would (the book machine re-arms there); without one the handler is
        still entered on the next ticked ``update``.
        """
        if self.state in self.HANDLER_STATES:
            return
        print(f"RESET requested: {reason or 'no reason given'}")
        self.failure = None
        self._controls_enabled = True
        self._battle_ticks = 0
        self.reset_context = f"requested:{reason or 'no reason given'}"
        pin_moment(f"reset requested: {reason or 'no reason given'}")
        self._enter(
            self.RESET,
            self._last_now,
            reason=f"requested: {reason or 'no reason given'}",
        )
        self._enter_handler(self.RESET, snapshot)

    # ---- anomaly detectors --------------------------------------------------

    def _poll_detectors(
        self, snapshot: TickSnapshot | None
    ) -> AnomalyEvent | None:
        """First non-None event from the registered detectors (order = wins).

        Returns None without a snapshot (the pure state-machine tests) or when
        no detector is registered, so the default runner never diverts.

        **A detector may ask to be polled in more than DRIVING**, by declaring
        ``POLL_STATES``; everything without one keeps DRIVING and only DRIVING,
        which is where every watchdog in the tree was calibrated. The opt-in
        exists because ENTERING_TUNNEL is a state the runner DRIVES in -- it
        holds forward blind at a doorway -- so "is this the entrance I meant"
        is a live question there, while "have I stalled" and "are my
        coordinates lost" are not: the first is answered by the arrival that
        put the runner here and the second is what a doorway does on purpose.
        """
        if snapshot is None or not self.detectors:
            return None
        for detector in self.detectors:
            wanted = getattr(detector, "POLL_STATES", None)
            if wanted is not None and snapshot.state not in wanted:
                continue
            event = detector.check(snapshot)
            if event is not None:
                return event
        return None

    def _trigger_anomaly(
        self,
        event: AnomalyEvent,
        now: float,
        snapshot: TickSnapshot | None,
    ) -> None:
        self._last_anomaly = event
        target = event.target_state
        detail = event.detail or "no detail"
        # Is this the same anomaly bouncing off a recovery that cannot start
        # (HandlerResult.DEFER)? Then it is one ongoing episode, not a stream
        # of incidents: say so once, and once every 30s after that. Without
        # this a blind window turns a 15s stall watchdog into a console full
        # of identical ANOMALY lines and a pinned moment for each.
        repeat = (
            self._defer_since is not None
            and self._defer_kind == event.kind.value
        )
        if repeat:
            if now < self._defer_retry_at:
                # THROTTLE THE RETRY. A recovery that DEFERS gives the tick
                # back to the driving state, and if the anomaly is still true
                # on that very tick -- an off-graph position is, on every tick,
                # forever -- the two bounce off each other at the frame rate:
                # live 2026-08-05, 16 full RECOVER_LOCALIZATION -> ESCALATE ->
                # RESET -> DEFER laps in 1.5 s, each one spending an escalation
                # a wiggle budget can never refill (FM-63). Nothing is gained by
                # asking again this tick, and quite a lot is lost: the states
                # that hide the book icon (a battle forming, a door fade, the
                # reward screen) are exactly the ones that clear on their own,
                # given the second the loop is otherwise burning. Holding here
                # costs nothing either -- the anomaly is still latched, the
                # detectors still run, and battle entry is checked elsewhere,
                # so a fight starting during the wait is still fought.
                return
            self._defer_retry_at = now + DEFER_RETRY_S
            if now - self._defer_logged_at >= 30.0:
                self._defer_logged_at = now
                waited = now - (self._defer_since or now)
                print(f"ANOMALY {event.kind.value} -> {target}: still "
                      f"deferred after {waited:.0f}s ({detail})")
        else:
            # Say WHY out loud. A watchdog diverting a run to RESET was
            # previously silent on the console: the toon just walked home
            # mid-street with no trace of which detector fired or what it saw.
            print(f"ANOMALY {event.kind.value} -> {target}: {detail}")
            # An anomaly firing IS the incident: pin the video before the
            # state even changes, so the ~10 s that EXPLAIN it are still in
            # the ring.
            pin_moment(f"anomaly {event.kind.name}: {detail}")
        if target == self.RESET:
            self.reset_context = f"anomaly:{event.kind.value}"
        if target in self.HANDLER_STATES:
            # Remember where to hand the tick back to if the recovery turns
            # out to be unable to start. Captured BEFORE _enter, which
            # restamps state_entered (and _last_progress on DRIVING): a defer
            # that let those move would re-earn the stall window every lap and
            # the watchdog it came from could never fire again.
            self._remember_defer_origin(event.kind.value)
        self._enter(target, now, anomaly=event.kind.name, reason=detail)
        if target in self.HANDLER_STATES:
            self._enter_handler(target, snapshot)

    def _remember_defer_origin(self, kind: str | None) -> None:
        """Snapshot the pre-recovery state so a DEFER can restore it exactly.

        Only from a NON-handler state: an escalation chain
        (RECOVER_STUCK -> RESET) must unwind to the DRIVING tick the episode
        started on, not to the handler that already escalated out of itself.
        """
        if self.state in self.HANDLER_STATES:
            return
        self._defer_origin = (
            self.state,
            self.state_entered,
            self._last_progress,
            self._best_distance,
        )
        self._defer_kind = kind

    # ---- handler-delegated states (BATTLE / RECOVER_DOOR / RESET) -----------

    def _active_handler(self, state: str) -> StateHandler | None:
        """The handler for ``state``: the registered one, else the stub.

        BATTLE has no stub default (DEFAULT_HANDLERS omits it): with nothing
        registered it falls back to the built-in inline behavior instead.

        RETURNING borrows the RESET handler and takes NO stub: the two states
        drive the identical book sequence (open -> map page -> Back to
        Playground) and differ only in what the runner does afterwards, so
        registering the reset handler is what enables the shortcut. The stub
        (:class:`StopHandler`) must never stand in for it -- it reports DONE
        without touching the book, which for RETURNING would advance the leg
        while the toon is still standing on the street.
        """
        if state == self.RETURNING:
            return self.handlers.get(self.RESET)
        return self.handlers.get(state) or DEFAULT_HANDLERS.get(state)

    def _teleport_ready(self, snapshot: TickSnapshot | None) -> bool:
        """Can the active leg be finished with the book instead of on foot?

        True only when the leg carries a ``teleport_to`` shortcut AND a real
        book-reset handler is registered to drive it. Both halves matter: with
        no handler the leg is driven exactly as written (the walk to the
        tunnel), which is what makes ``teleport_to`` a pure optimisation that
        every existing caller can ignore. Gated on a snapshot for the same
        reason ``_reconcile_leg_with_area`` is -- the pure state-machine tests
        pass none and must keep their prior behaviour.

        A toon the runner already believes is standing in ``teleport_to`` is
        NOT sent to the book: the map page shows no "Back to Playground" button
        when you are already in the playground, so the click would land on
        nothing and time out into a mission failure. This branch runs ahead of
        ACQUIRING, so without the check it would also skip
        :meth:`_reconcile_leg_with_area` -- which is precisely the machinery
        that fixes a mission whose leg 0 disagrees with where the toon is.
        """
        return (
            snapshot is not None
            and self.state in self.DRIVING_STATES
            and self.leg.teleport_to is not None
            and self.current_area.graph_key != self.leg.teleport_to
            and self._active_handler(self.RETURNING) is not None
        )

    def _enter_handler(
        self, state: str, snapshot: TickSnapshot | None
    ) -> None:
        handler = self._active_handler(state)
        if handler is not None and snapshot is not None:
            enter = getattr(handler, "enter", None)
            if callable(enter):
                enter(snapshot)

    def _exit_handler(
        self, state: str, snapshot: TickSnapshot | None
    ) -> None:
        handler = self._active_handler(state)
        if handler is not None and snapshot is not None:
            leave = getattr(handler, "exit", None)
            if callable(leave):
                leave(snapshot)

    def _battle_tick(
        self,
        observation: Observation,
        snapshot: TickSnapshot | None,
        now: float,
    ) -> bool:
        """BATTLE body: delegate to a registered handler, else run inline.

        The inline branch is the exact pre-integration behavior (release
        keys, wait for the battle signal to clear with coordinates relocked,
        fail after battle_timeout), preserved so existing tests pass byte-for-
        byte when no battle handler is registered.
        """
        if self.BATTLE in self.handlers and snapshot is not None:
            return self._handler_state_tick(observation, snapshot, now)
        if not observation.battle and observation.coordinates_ready:
            self._pending.add("replan")
            # The inline fallback has no handler and so publishes no
            # handler_outcome; the fight still ENDED, and an event stream that
            # showed a battle_start with no battle_end would read as a hang.
            emit_event(
                "battle_end",
                {
                    "outcome": "signal cleared",
                    "levels": None,
                    "gags_spent": None,
                },
            )
            self._enter(self.ACQUIRING, now, reason="battle signal cleared")
            return False
        if now - self.state_entered >= self.battle_timeout:
            emit_event(
                "battle_end",
                {"outcome": "timeout", "levels": None, "gags_spent": None},
            )
            self._fail(
                f"battle did not end within {self.battle_timeout:.0f}s "
                f"on {self._describe_leg()}",
                now,
            )
            return True
        return False

    def _handler_state_tick(
        self,
        observation: Observation,
        snapshot: TickSnapshot | None,
        now: float,
    ) -> bool:
        """Run the current state's handler and act on its HandlerResult."""
        state = self.state
        handler = self._active_handler(state)
        if snapshot is None or handler is None:
            # No perception context (or, for RETURNING, no handler) to run
            # against: escalate rather than silently stall. Only reachable via
            # the live loop, which always supplies a snapshot and only enters
            # RETURNING once _teleport_ready has found a handler;
            # belt-and-braces for direct callers.
            result = HandlerResult.escalate(
                "no snapshot" if snapshot is None else "no handler registered"
            )
        else:
            result = handler.step(snapshot)
        return self._apply_handler_result(state, result, now, snapshot)

    def _emit_handler_outcome(
        self, state: str, result: HandlerResult
    ) -> None:
        """Publish a recovery's terminal verdict (DONE / ESCALATE) as events.

        Emitted from the RUNNER, where the result is consumed, rather than
        from inside each recovery module -- the modules are pure and testable
        with no cv2 and no game, and every one of them would need the same
        four lines.  The book-reset outcome rides along here for the same
        reason: this is the one place RESET/RETURNING land.

        Anything read off the handler goes through ``getattr``: a handler may
        be a stub, a test fake, or absent entirely, and the fields it publishes
        beside its HandlerResult are additive by contract (INTEGRATION.md).
        """
        handler = self._active_handler(state)
        done = result.status == HandlerResult.DONE
        data = {
            "handler": type(handler).__name__ if handler is not None else None,
            "state": state,
            "outcome": result.status,
            "reason": result.detail or None,
        }
        if done:
            data["reset_graph"] = bool(result.reset_graph)
        emit_event("handler_outcome", data)
        if state in (self.RESET, self.RETURNING):
            # The book reset is the bot's universal answer to "I don't know
            # where I am", so WHY it ran and WHERE it thought the toon was are
            # the two questions every post-mortem opens with.
            book = getattr(handler, "last_result", None)
            location = result.reset_area or getattr(
                getattr(book, "location", None), "where", None
            )
            if not done:
                outcome = "failed"
            elif getattr(book, "in_place", False):
                # FM-48: the game had already relocated the toon, so closing
                # the book WAS the reset. Materially different from a teleport
                # and the event stream must not blur them.
                outcome = "in_place"
            else:
                outcome = "done"
            emit_event(
                "reset",
                {
                    "context": self.reset_context or None,
                    "result": outcome,
                    "location": location,
                },
            )
        if not done:
            pin_moment(f"{state} escalated: {result.detail or 'no detail'}")

    def _apply_handler_result(
        self,
        state: str,
        result: HandlerResult,
        now: float,
        snapshot: TickSnapshot | None,
    ) -> bool:
        if result.status == HandlerResult.DEFER:
            return self._defer_handler(state, result, now, snapshot)
        # Any other outcome means the recovery really ran, so the deferral
        # episode (if one was open) is over: the next anomaly of that kind is
        # a fresh incident and gets its console line and its pin back.
        self._defer_kind = None
        self._defer_since = None
        self._defer_retry_at = 0.0
        if result.status in (HandlerResult.DONE, HandlerResult.ESCALATE):
            # EDGES ONLY. A recovery reports BUSY on most of its ticks and
            # publishing those would drown the stream in exactly the ticks
            # where nothing happened.
            self._emit_handler_outcome(state, result)
        if result.status == HandlerResult.DONE:
            self._exit_handler(state, snapshot)
            if state == self.RESET:
                # A completed reset parks the bot in IDLE with controls off
                # (also the tail of the LOW_LAFF flow). Before parking, treat
                # the return-to-playground like any other zone transition:
                # switch the active leg onto the playground graph the reset
                # landed in and clear the stale street-frame samples, so a
                # later resume localizes against the playground graph instead
                # of reading the playground-frame position as ~200 units off
                # the street graph (FM-10).
                self._controls_enabled = False
                # Highest-priority ground truth: the book's "You are in:"
                # reading establishes CurrentArea regardless of mission legs,
                # so the dashboard localizes to the playground even when the
                # mission has no leg there (the exact live complaint). The name
                # is set even when the playground is ungraphed (reset_graph
                # None) so the dashboard can show "area: <name> (ungraphed)".
                #
                # THREE cases, and the middle one is why this is not a plain
                # ``or`` chain. The handler read a graphed playground -> use
                # it. The handler read a place it could NOT key (an ungraphed
                # playground: reset_area set, reset_graph None) -> that is a
                # positive reading and it says the toon is somewhere the graph
                # cannot name, so None is the honest answer and the name
                # carries the display. The handler read NOTHING at all -> fall
                # back, and the fallback now answers with the key the runner
                # already holds rather than with None (see
                # _reset_landing_fallback: answering None there wiped 49
                # completed resets' areas on disk).
                if result.reset_graph:
                    landed = result.reset_graph
                elif result.reset_area:
                    landed = None
                else:
                    landed = self._reset_landing_fallback()
                # WHERE the toon is and WHICH LEG to resume are two questions
                # and only the first may keep the key it already had. A
                # reset that read nothing, fired from a playground, has
                # landed the toon in that same playground -- so the area
                # stands rather than being overwritten with None, which is
                # what wiped 49 completed resets on disk.
                area_key = landed
                if (area_key is None and not result.reset_area
                        and self._current_area_is_playground()):
                    area_key = self.current_area.graph_key
                self._set_current_area(
                    area_key,
                    name=result.reset_area,
                    source=CurrentArea.SOURCE_RESET,
                    now=now,
                )
                self._localize_to_playground(landed, now)
                self._enter(
                    self.IDLE, now, reason="reset complete, parking in IDLE"
                )
            elif state == self.RETURNING:
                # The shortcut landed: the toon is in the playground the leg
                # was walking to. That is exactly what arriving through the
                # tunnel means, so finish the leg the way the tunnel would --
                # advance via_transition, which drops the street-frame samples,
                # reloads the graph and moves CurrentArea onto the next leg's
                # (playground) graph before waiting out the load in TRANSITION.
                # Unlike RESET this does NOT park: the teleport is a planned
                # step of the mission, not a recovery from one.
                self._advance(now, via_transition=True)
                if result.reset_graph:
                    # The handler READ the playground off the book, which beats
                    # the leg's expectation. They normally agree; when they do
                    # not, the mission is planned for a playground the toon is
                    # not in, and saying so lets the ACQUIRING reconciliation
                    # park cleanly instead of routing in the wrong frame. The
                    # name is left to derive from the key: reset_area records
                    # where the toon WAS (the street), not where it landed.
                    self._set_current_area(
                        result.reset_graph,
                        source=CurrentArea.SOURCE_RESET,
                        now=now,
                    )
            else:
                # Recovered: resume the leg from wherever the toon ended up.
                # "reset" mirrors the tunnel path (_advance via_transition):
                # door recovery is a street->interior->street zone round-trip
                # and a battle freezes perception for its whole duration, so
                # the smoother/cog/door-guard must not carry stale samples
                # into the reacquire.
                if result.reset_graph or result.reset_area:
                    # The handler RELOCATED the toon and knows where to (it
                    # read the book, or it took a teleport it understands).
                    # Recording that here is what lets a recovery resolve as
                    # "recovered, but somewhere else" instead of having to
                    # choose between DONE (resume in a coordinate frame the
                    # toon has left -- the FM-10 off-graph failure) and
                    # ESCALATE (a full book reset to reach a place it may
                    # already be standing in -- the FM-17 cost). The leg
                    # pointer is NOT moved here: ACQUIRING's
                    # _reconcile_leg_with_area is the one mechanism that maps
                    # an area onto a leg, and it runs on the very next tick.
                    self._set_current_area(
                        result.reset_graph,
                        name=result.reset_area,
                        source=CurrentArea.SOURCE_RESET,
                        now=now,
                    )
                self._pending.add("replan")
                self._pending.add("reset")
                self._enter(
                    self.ACQUIRING,
                    now,
                    reason=f"{state} recovered: "
                    f"{result.detail or 'no detail'}",
                )
                # FM-12 rebase (defense-in-depth). The PRIMARY cause is GONE:
                # the battle/book-reset handlers no longer run a whole fight
                # inside one tick -- they are tick-based state machines
                # (BattleMachine / BookResetMachine) that return BUSY, so ``now``
                # advances normally between ticks and ``state_entered`` is no
                # longer stranded ~60s in the past. We STILL null the wall-clock
                # baselines here as belt-and-braces: a single handler tick can
                # still legitimately span a couple of seconds (a book-reset
                # teleport blackout, a slow OCR read), and a stale baseline would
                # let ACQUIRING's reacquire timeout fire before the smoother
                # reads a fresh sample. Nulling forces the next tick to re-stamp
                # from a FRESH ``now`` (update()'s ``state_entered`` /
                # ``_last_progress`` / ``_coords_lost_since`` re-stamp) -- the
                # same rebase ``start()`` does on IDLE->ACQUIRING.
                self.state_entered = None
                self._last_progress = None
                self._coords_lost_since = None
            return True
        if result.status == HandlerResult.ESCALATE:
            self._exit_handler(state, snapshot)
            if state == self.RESET:
                self._fail(
                    "reset failed: " + (result.detail or "escalated"), now
                )
            else:
                # RETURNING escalates here like any other handler state, and
                # the fallback is a good one: RESET runs the same book sequence
                # again and, if it works, leaves the toon in the very playground
                # the shortcut wanted -- parked in IDLE, where the executor
                # re-plans the task from the playground.
                self.reset_context = f"escalated:{state}"
                self._enter(
                    self.RESET,
                    now,
                    reason=f"escalated from {state}: "
                    f"{result.detail or 'no detail'}",
                )
                self._enter_handler(self.RESET, snapshot)
            return True
        # BUSY: stay in the state; carry the handler's steering for _directive.
        self._handler_command = result.command
        self._handler_hold_forward = result.hold_forward
        self._handler_detail = result.detail
        self._handler_wiggle_forward = result.wiggle_forward
        self._handler_wiggle_turn = result.wiggle_turn
        self._handler_jump = result.jump
        if result.wiggle_forward:
            # The ON phase of a pulse must not be stopped the tick it starts.
            # A handler produces the OFF phase by not setting the flag, so it
            # never has to reason about release_keys itself.
            return False
        return result.release_keys

    def _defer_handler(
        self,
        state: str,
        result: HandlerResult,
        now: float,
        snapshot: TickSnapshot | None,
    ) -> bool:
        """Hand the tick back: the recovery could not start and changed nothing.

        Restores the state the run was in when the anomaly fired, WITHOUT
        restamping its clocks -- ``_enter`` would set ``state_entered`` and, on
        DRIVING, ``_last_progress``, which would re-earn the stall window on
        every lap and make the watchdog that fired unable to ever fire again.

        Emits no ``handler_outcome`` and no ``reset``: nothing happened, and a
        budget spent on a recovery that never ran is how this degrades into a
        slower version of the bug it fixes.
        """
        detail = result.detail or "no detail"
        if self._defer_origin is None:
            # Nowhere to hand it back to (RETURNING, or a handler entered by a
            # direct caller such as request_reset). Hold, which is the pre-DEFER
            # behaviour -- but COUNT it, because this branch is the WORSE of
            # the two and used to be the unwatched one.
            #
            # Live 2026-08-08, and it is the reason to run these things: a
            # REQUESTED reset ("survey named no graphed playground") met a
            # corner that would not serve the book and held here for **256
            # seconds** with `--lag-hold 1` armed, because the give-up was
            # wired only to the bouncing branch. The argument for leaving this
            # one out was that a hold "is a wait somebody is running, not a lap
            # being spent" -- exactly backwards. A bounce at least hands the
            # tick back and keeps driving; a hold with no origin stands still
            # for ever, which IS the disease FM-87 is named after.
            if now - self._defer_logged_at >= 30.0:
                self._defer_logged_at = now
                print(f"{state}: {detail} (no deferral origin -- holding)")
            self._note_defer(state, detail)
            return True
        origin, entered, progress, best = self._defer_origin
        self._exit_handler(state, snapshot)
        self._handler_command = None
        self._handler_hold_forward = False
        self._handler_detail = ""
        self._handler_wiggle_forward = False
        self._handler_wiggle_turn = 0
        self._handler_jump = False
        if self._defer_since is None:
            self._defer_since = now
            self._defer_logged_at = now
            print(f"{state} deferred: {detail} -- returning to {origin} "
                  "until the recovery can run")
        # Do not let the anomaly walk straight back in on the next tick; see
        # the THROTTLE THE RETRY note in _trigger_anomaly.
        self._defer_retry_at = now + DEFER_RETRY_S
        emit_event(
            "handler_defer",
            {"state": state, "to": origin, "reason": result.detail or None},
        )
        self._emit_transition(state, origin, reason=f"deferred: {detail}")
        self.state = origin
        self.state_entered = entered
        self._last_progress = progress
        self._best_distance = best
        self._defer_origin = None
        self._note_defer(state, detail)
        return result.release_keys

    def _note_defer(self, state: str, detail: str) -> None:
        """Tell the loop one recovery could not start (see ``on_defer``).

        LAST in ``_defer_handler``, because the callback may PARK the runner
        (FM-87's give-up) and the hand-back above must have finished writing
        the state it is parking out of.

        Called from BOTH branches -- the bounce and the no-origin hold.  It
        was the bounce only, on the reasoning that a hold "is a wait somebody
        is running"; a live run held for 256 s in the hold branch with the
        give-up armed and never fired it.  A hold is the worse of the two: the
        bounce hands the tick back and the run keeps driving, while this one
        stands still until a human arrives.
        """
        if self.on_defer is None:
            return
        try:
            self.on_defer(self._defer_kind or state, detail)
        except Exception as exc:              # pragma: no cover - defensive
            print(f"defer watch raised: {exc!r}")

    def _reset_landing_fallback(self) -> str | None:
        """Where a COMPLETED reset must have landed when it could not read it.

        A reset only reports DONE after Back to Playground was clicked (or, for
        the in-place case, after a positive read of the playground it is
        already standing in), so the toon IS in a playground -- the one the
        street it was driving hangs off.  The book's own reading is better
        evidence and is used whenever it exists; this is the answer for the
        frames where it does not.

        WITHOUT this the runner keeps the STREET graph it can no longer be
        standing on, and that is not a degraded state, it is a guaranteed
        broken one: the playground-frame position reads ~100-200 units off the
        street graph, PLAN_FAILED fires on every tick, RECOVER_LOCALIZATION
        wiggles its two attempts, escalates into another reset, and the whole
        thing goes round -- live 2026-08-05 on Silly Street, where the reset
        landed the toon in Toontown Central and the run spent the rest of its
        life planning against ``sillystreet`` (FM-63). Reading the location is
        what USUALLY prevents this, so the reader was fixed too; this is the
        half that does not depend on a reader working.

        Deliberately silent about ungraphed playgrounds and unknown keys: the
        callback returns None and the caller falls back to the old
        park-with-no-swap.

        None means "I cannot say", NEVER "the area is unknown" -- see
        :meth:`_current_area_is_playground`, which is what stops the caller
        turning this abstention into a wiped ``CurrentArea``.
        """
        if self.playground_of is None:
            return None
        try:
            landed = self.playground_of(self.current_area.graph_key)
        except Exception:                     # pragma: no cover - defensive
            return None
        if not landed or landed == self.current_area.graph_key:
            # Already a playground key (or nothing to say): the graph the
            # runner holds is the one the toon is in, so there is nothing to
            # swap and nothing to announce.
            return None
        print(
            f"reset: the location did not read; the toon left {self.current_area.graph_key!r} "
            f"through Back to Playground, so localizing to {landed!r}"
        )
        return landed

    def _current_area_is_playground(self) -> bool:
        """Is the graph the runner already holds a PLAYGROUND graph?

        The narrow question :meth:`_reset_landing_fallback` cannot answer,
        because its None conflates "the toon is already in the playground, so
        there is nothing to swap" with "I have no idea".  The two need
        opposite handling at the RESET landing, and telling them apart is the
        whole of a live failure measured over the recordings on 2026-08-06:
        **49 completed resets set ``current_area.graph`` to None**.

        Every one fired from ``ttc`` itself, so ``playground_of('ttc')`` came
        back ``'ttc'`` -- equal to the current key, which the fallback answers
        with None.  The caller then passed that None straight to
        ``_set_current_area``, which overwrote a perfectly good ``ttc`` with
        nothing.  Downstream that reads as an ungraphed toon -- ``survey named
        no graphed playground``, ``START refused: the toon is in no graphed
        area (unknown)`` -- and it never recovers, because once the key is
        None every LATER reset starts from None and the fallback has nothing
        left to map (the recordings show ``ttc -> None`` once and then
        ``None -> None`` for the rest of the run).  Seven ``auto`` stand-downs
        on disk are that.

        Only the CurrentArea write consults this.  ``_localize_to_playground``
        deliberately does not: it swaps the active LEG onto the playground
        graph, and a toon already standing in that playground has no leg swap
        owing to it.
        """
        key = self.current_area.graph_key
        if not key or self.playground_of is None:
            return False
        try:
            return self.playground_of(key) == key
        except Exception:                     # pragma: no cover - defensive
            return False

    def _current_area_is_street(self) -> bool:
        """Is the toon POSITIVELY on a street the book can teleport it off?

        The mirror of :meth:`_current_area_is_playground`, and deliberately
        not its negation: both answer False when ``playground_of`` is unwired,
        because "I cannot tell" must not license a teleport.  Back to
        Playground is not drawn in a playground (FM-31), so a reset asked for
        there buys the whole Go Home detour to reach a spot the toon is
        already standing in.
        """
        key = self.current_area.graph_key
        if not key or self.playground_of is None:
            return False
        try:
            home = self.playground_of(key)
        except Exception:                     # pragma: no cover - defensive
            return False
        return bool(home) and home != key

    def _localize_to_playground(self, graph_name: str | None, now: float) -> None:
        """Switch the active leg onto the playground graph after a reset.

        A completed return-to-playground reset leaves the toon in the
        playground's own coordinate frame; the mission's active leg, however,
        still names the street graph it was driving, so a resume would try to
        localize the playground-frame position against the street graph and
        read it as far off-graph (the FM-10 false "MISSION FAILED"). Mirroring
        a tunnel transition (:meth:`_advance` ``via_transition``), we move the
        leg pointer to the mission's leg on ``graph_name`` (the first such leg,
        i.e. the playground approach leg) and raise the graph/reset/replan
        edges so the live loop reloads that graph and drops the stale samples.

        Graceful no-op when ``graph_name`` is falsy (the handler could not tell
        which playground it landed in, or it is ungraphed) or the current
        mission has no leg on that graph (e.g. a pure street shuttle with no
        playground leg): the bot still parks in IDLE with controls off — no
        graph swap, and crucially no spurious failure.
        """
        if not graph_name:
            return
        target_leg = self._leg_index_on_graph(graph_name)
        if target_leg is None:
            return
        # The playground teleport changed the coordinate frame, so drop the
        # stale street-frame samples (reset_frame=True) as a tunnel would.
        self._switch_active_leg_to(target_leg, now, reset_frame=True)

    # ---- ground-truth CurrentArea -------------------------------------------

    def _set_current_area(
        self,
        graph_key: str | None,
        *,
        name: str | None = None,
        source: str,
        now: float | None,
        tentative: bool = False,
    ) -> None:
        """Record where the toon IS (see :class:`CurrentArea`).

        ``name`` defaults to a friendly label for ``graph_key``; it is kept even
        when ``graph_key`` is None so an ungraphed-but-named area still shows.

        **Precedence lives here, not at the call sites.** Writers are of two
        kinds:

        * **Observations** -- the book reading (init / reset) and a tunnel
          transition. These are evidence of where the toon actually is and
          always win.
        * **Guesses** (``tentative=True``) -- seeding from a mission's leg 0 at
          construction, ``load_mission`` or ``start``. Mission structure is not
          evidence about the toon's position, so a guess may only fill a vacuum;
          it must never overwrite an observation.

        This rule used to be duplicated in ``start()`` alone, so every new
        writer had to remember it -- and ``load_mission`` did not, silently
        downgrading "Toontown Central / Playground" (read from the book) back to
        "Toontown Central" (inferred from leg 0) the moment a task was selected.
        Centralising it makes that class of bug unreachable.
        """
        if tentative and self.current_area.source not in (
            CurrentArea.SOURCE_UNKNOWN,
            CurrentArea.SOURCE_START,
        ):
            return
        self.current_area = CurrentArea(
            graph_key=graph_key,
            name=name or area_display_name(graph_key),
            source=source,
            since=now,
        )

    def adopt_area(
        self, graph_key: str | None, name: str | None, *, source: str = "init"
    ) -> None:
        """Adopt an externally-read area as ground truth (the INIT survey).

        INIT reads the book's "You are in:" box exactly as a completed reset
        does, so the reading deserves the same standing: it establishes
        :class:`CurrentArea` regardless of which mission leg is active, and the
        dashboard graph follows it. Unlike a reset this does NOT move the leg
        pointer or drop coordinate samples -- the toon has not teleported, we
        have merely learned where it was standing all along.
        """
        self._set_current_area(
            graph_key, name=name, source=source, now=self._last_now
        )

    def _leg_index_on_graph(self, graph_name: str) -> int | None:
        """Index of the first mission leg on ``graph_name`` (or None)."""
        return next(
            (
                index
                for index, leg in enumerate(self.mission.legs)
                if leg.graph_name == graph_name
            ),
            None,
        )

    def _switch_active_leg_to(
        self, index: int, now: float, *, reset_frame: bool
    ) -> None:
        """Point the active leg at ``index`` and raise the replan/graph edges.

        The shared mechanism behind both a post-reset localization and an
        ACQUIRING leg/area reconciliation. ``reset_frame`` raises the extra
        coordinate-drop edge for a genuine zone change (a playground teleport);
        an in-frame reconciliation (the toon already stands in this graph, only
        the leg pointer was wrong) leaves the freshly locked samples intact.
        """
        self.leg_index = index
        self._pending.add("replan")
        self._pending.add("graph")
        if reset_frame:
            self._pending.add("reset")
        self._best_distance = None
        self._last_progress = now
        self._coords_lost_since = None
        self._battle_ticks = 0

    def _reconcile_leg_with_area(
        self, now: float, snapshot: TickSnapshot | None = None
    ) -> bool:
        """Reconcile the active leg with the ground-truth area before driving.

        Returns True when it parked the runner in IDLE (the caller must NOT
        enter DRIVING). Behaviour by case:

        * area unknown, or already the active leg's graph -> no-op (drive).
        * mission has a leg on the toon's actual graph -> move the pointer there
          and drive that leg (the general mechanism that FM-10's playground
          leg-search became).
        * mission has NO leg on the toon's actual graph, and that graph is a
          STREET -> RETURN, if a reset handler is registered: the book's Back
          to Playground puts the toon somewhere every mission can be replanned
          from, and the executor's post-reset resume does exactly that.  This
          is the answer to a wrong TUNNEL into a zone the run CAN work in but
          this mission never visits -- Punchline Place while driving a Loopy
          Lane task -- where parking is a silent stop in a perfectly
          recoverable position.
        * ...and in a PLAYGROUND, or with no reset handler (the pure
          state-machine tests, a ``--no-watchdogs`` run), park in IDLE with a
          clear failure-free stop instead of planning in the wrong coordinate
          frame and failing off-graph.  Back to Playground is not drawn in a
          playground (FM-31), so asking for one there buys the Go Home detour
          to reach a place the toon is already standing in, and a toon in a
          playground is by definition somewhere the next task can start.
        """
        area_key = self.current_area.graph_key
        if area_key is None or area_key == self.leg.graph_name:
            return False
        index = self._leg_index_on_graph(area_key)
        if index is not None:
            self._switch_active_leg_to(index, now, reset_frame=False)
            return False
        stamp = (area_key, self.current_area.since)
        if (self.handlers.get(self.RESET) is not None
                and self._current_area_is_street()
                and stamp != self._reconcile_reset_stamp):
            # Deliberately the REGISTERED handler, never `_active_handler`:
            # the stub reports DONE without touching the book, which would
            # park the toon here and call it a recovery.
            #
            # ONCE PER OBSERVED AREA. A reset that lands somewhere else this
            # mission also has no leg for would otherwise ask again from the
            # new area and again from the next, and a teleport loop is a worse
            # answer than a park -- so the second visit to the same area falls
            # through and parks, where the dashboard and the supervisor's
            # stand-down watchdog can see it.
            self._reconcile_reset_stamp = stamp
            print(
                f"Returning to the playground: toon is in "
                f"{self.current_area.name or area_key} ({area_key}) but the "
                f"mission has no leg on that graph."
            )
            # The snapshot is threaded here for one reason and it is not
            # cosmetic: `request_reset` passes it to `_enter_handler`, which
            # no-ops without one -- and `BookResetHandler.enter` is what clears
            # `_done` and drops the finished machine. A reset asked for with no
            # snapshot after an earlier one has completed answers
            # "reset already completed" on its first step, so the runner parks
            # in IDLE believing a teleport happened that never did.
            self.request_reset(
                f"the mission has no leg on {area_key}", snapshot=snapshot
            )
            return True
        # The toon is somewhere this mission never drives: don't plan there.
        # Deliberately NOT a failure (the toon is safe, just elsewhere) -- but
        # say so on the console, or a live run reads as a silent freeze.
        print(
            f"Parking in IDLE: toon is in "
            f"{self.current_area.name or area_key} ({area_key}) but the "
            f"mission has no leg on that graph -- inject/START a new task."
        )
        self._controls_enabled = False
        self._enter(
            self.IDLE,
            now,
            reason=f"mission has no leg on {area_key}",
        )
        return True

    def status(self) -> BotStatus:
        """Read-only snapshot for the dashboard (see BotStatus).

        ``battle_info`` and ``laff`` are populated additively here (the seam
        note in INTEGRATION.md §7): the battle summary is read off the
        registered BATTLE handler, and laff is the most recent LOW_LAFF
        detector reading (only a low-laff anomaly carries a laff value through
        to the runner, so it stays None until one fires -- rendered as "-").
        """
        leg = self.leg
        active = self.state not in (self.IDLE, self.DONE, self.FAILED)
        battle_handler = self.handlers.get(self.BATTLE)
        battle_summary = getattr(battle_handler, "last_battle_summary", None)
        if self.state == self.BATTLE:
            battle_info = battle_summary or "fighting..."
        elif battle_summary:
            battle_info = f"last: {battle_summary}"
        else:
            battle_info = None
        laff = None
        if (
            self._last_anomaly is not None
            and self._last_anomaly.kind == AnomalyKind.LOW_LAFF
        ):
            laff = self._last_anomaly.data.get("laff")
        return BotStatus(
            state=self.state,
            controls_enabled=self._controls_enabled,
            task_summary=summarize_task(self.current_task),
            target_description=leg.description if active else None,
            battle_info=battle_info,
            laff=laff,
            last_anomaly=(
                self._last_anomaly.kind.value
                if self._last_anomaly is not None
                else None
            ),
            leg_index=self.leg_index,
            leg_count=len(self.mission.legs),
            leg_progress=None,
            area_name=self.current_area.name,
            area_graph=self.current_area.graph_key,
            area_source=self.current_area.source,
            area_age=(
                self._last_now - self.current_area.since
                if self._last_now is not None
                and self.current_area.since is not None
                else None
            ),
        )

    def _wiggle_elapsed(self, observation: Observation) -> float | None:
        """Seconds since the forward recovery became due, or None if it is not.

        Split out of :meth:`_wiggle_forward` so the sprint window and the pulse
        measure from the SAME reference: the two share one ladder and a second
        copy of "which clock is this off" is how they would drift apart.
        """
        if self.state not in (self.ACQUIRING, self.DRIVING, self.TRANSITION):
            return None
        if observation.coordinates_ready or observation.black_screen:
            return None
        if observation.battle:
            # A battle is starting (signal not yet confirmed): do not
            # pulse forward into the cog's face while it confirms.
            return None
        if self._coords_lost_since is None or self.state_entered is None:
            return None
        reference = max(self._coords_lost_since, self.state_entered)
        return observation.now - reference - self.wiggle_after

    def _sprinting(self, observation: Observation) -> bool:
        """Is the recovery still spending its first seconds on the sprint?

        FM-16's shifted camera is the one lost-coordinates cause the FM-3 pulse
        cannot cure, and a sprint cures it in one gesture — so the cheap
        specific answer is tried before the general one, exactly as
        ``localization_recovery`` tests "an OCR misread" before "off graph".
        """
        if self.sprint_window <= 0:
            return False
        elapsed = self._wiggle_elapsed(observation)
        return elapsed is not None and 0.0 <= elapsed < self.sprint_window

    def _wiggle_forward(self, observation: Observation) -> bool:
        """Pulse forward to settle the post-zone-entry camera (FM-3).

        Active while coordinates stay lost (and the screen is not a loading
        blackout) in ACQUIRING, DRIVING, or TRANSITION, starting
        ``wiggle_after`` seconds after the loss (or after entering the
        state, whichever is later), in an on/off duty cycle.

        The first ``sprint_window`` seconds of that are a sprint double-tap
        instead (FM-16); the pulse's own cycle then starts fresh, so the wiggle
        is delayed by the sprint rather than skipped by it.
        """
        elapsed = self._wiggle_elapsed(observation)
        if elapsed is None:
            return False
        if self._sprinting(observation):
            return sprint_tap(
                elapsed,
                tap=SPRINT_TAP_S,
                gap=SPRINT_GAP_S,
                hold=SPRINT_HOLD_S,
                period=SPRINT_PERIOD_S,
            )
        return wiggle_pulse(
            elapsed - max(self.sprint_window, 0.0),
            on=self.wiggle_on,
            off=self.wiggle_off,
        )

    def _wiggle_turn(self, observation: Observation) -> int:
        """Left/right sweep direction layered on the forward wiggle (Part B2).

        Thin wrapper over :func:`mission_contracts.wiggle_sweep` so the runner
        and any handler emitting the same motion share one definition.
        """
        return wiggle_sweep(observation.now, period=self.wiggle_turn_period)

    def _wiggle_step(self, observation: Observation) -> bool:
        """May the blind recovery hold FORWARD this tick, or must it only turn?

        The recovery's job is to make the oversized F1 bubble readable again,
        and FM-3's own note says the thing that does it is the TURN
        (``WIGGLE_TURN_PERIOD_S``, "what un-sticks the oversized F1 bubble").
        The step is what carries the toon somewhere -- which is fine in the
        middle of a street and is how a live run walked off Donald's Dock's
        quay into the harbour (see ``WIGGLE_FORWARD_MIN_MARGIN``).

        So the step is spent only where there is room for it: the last pose the
        loop READ must be at least ``wiggle_forward_min_margin`` from the
        nearest non-walkable cell of the leg's extracted region.

        **NOT KNOWING IS NOT A REFUSAL.** ``boundary_margin`` is None whenever
        the zone has no extracted world or the loop is holding no pose, and
        that is the ordinary answer rather than a corner: the tick after a
        tunnel -- the FM-3 wiggle's home ground -- has both. None steps exactly
        as it did before this existed, which is what keeps the recovery whole
        for every zone the extractor has not covered.
        """
        margin = observation.boundary_margin
        if margin is None:
            return True
        return float(margin) >= self.wiggle_forward_min_margin

    def _directive(
        self, observation: Observation, *, release_keys: bool
    ) -> Directive:
        in_grace = (
            self.state == self.TRANSITION
            and self.state_entered is not None
            and observation.now - self.state_entered <= self.transition_grace
        )
        if self._handler_wiggle_forward:
            # A handler is driving the pulse itself (it owns the duty cycle and
            # its own start condition), so the runner's FM-3 gating -- which
            # only ever fires in ACQUIRING/DRIVING/TRANSITION -- does not apply.
            # Nor does the boundary gate below: ``unstick_recovery`` holds
            # forward into the obstacle that stopped the toon on purpose, and
            # it is bounded by its own per-episode budget.
            wiggle = True
            wiggle_turn = self._handler_wiggle_turn
            sprinting = False
        else:
            wiggle = not release_keys and self._wiggle_forward(observation)
            # A turn between the taps is not a double-tap, so the sweep is
            # suppressed for the sprint window and only the pulse sweeps.
            sprinting = wiggle and self._sprinting(observation)
            # THE STEP AND THE SWEEP ARE SEPARATE NOW. Refusing the step where
            # the ground runs out (WIGGLE_FORWARD_MIN_MARGIN) is only a
            # recovery at all because the sweep can go out without it; while
            # they were one flag, "do not step here" meant "do not recover
            # here". The sweep is what FM-3 credits with the cure anyway.
            if wiggle and not self._wiggle_step(observation):
                wiggle = False
                sprinting = False
                # Turn on the ticks the pulse would have STEPPED, so the
                # gesture keeps its duty cycle and the reader still gets still
                # frames between sweeps.
                wiggle_turn = self._wiggle_turn(observation)
            else:
                wiggle_turn = (
                    0 if sprinting
                    else (self._wiggle_turn(observation) if wiggle else 0)
                )
        # The recovery is putting keys out this tick, stepping or not. What
        # reads it is the coordinate-loss key release below: a turn-only sweep
        # is exactly as blind as a pulse, so releasing the keys under it would
        # cancel the gesture on the tick it goes out.
        turning = wiggle_turn != 0 and not wiggle
        # A handler driving this tick (command, a forward hold or a wiggle)
        # suppresses the loop's coordinate-loss key release so its steering
        # survives.
        handler_driving = (
            self._handler_command is not None
            or self._handler_hold_forward
            or self._handler_wiggle_forward
            or self._handler_jump
        )
        status = self.STATUS[self.state]
        if sprinting:
            status += " | SPRINT DOUBLE-TAP"
        elif wiggle:
            status += " | WIGGLING FORWARD"
        elif turning:
            # Same family of words on purpose: every tool that greps the status
            # for "WIGGLING" was looking for this recovery, and a turn-only
            # tick is the same recovery with its step refused.
            status += " | WIGGLING - TURN ONLY (NO ROOM AHEAD)"
        if self._handler_detail:
            status += f" | {self._handler_detail}"
        directive = Directive(
            state=self.state,
            leg_index=self.leg_index,
            leg=self.leg,
            status=status,
            release_keys=release_keys,
            hold_forward=(
                self.state == self.ENTERING_TUNNEL or self._handler_hold_forward
            ),
            suppress_coordinate_loss=(
                self.state == self.ENTERING_TUNNEL
                or in_grace
                or wiggle
                or turning
                or handler_driving
            ),
            reset_coordinates="reset" in self._pending,
            graph_changed="graph" in self._pending,
            needs_replan="replan" in self._pending,
            failure=self.failure,
            wiggle_forward=wiggle,
            wiggle_turn=wiggle_turn,
            controls_enabled=self._controls_enabled,
            handler_command=self._handler_command,
            jump=self._handler_jump,
        )
        self._pending.clear()
        return directive


def loopylane_loop(street_graph: str = "loopylane") -> Mission:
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
            Leg(street_graph, AdjacentTarget("mml-tunnel")),
            Leg(street_graph, AdjacentTarget("ttc-tunnel")),
        ),
        cycle_from=1,
    )


def loopylane_danger_loop() -> Mission:
    """The same loop on the stress-test graph routed through cog-heavy areas."""
    return loopylane_loop("loopylane-danger")


def loopylane_shuttle(street_graph: str = "loopylane") -> Mission:
    """Just the Loopy Lane street shuttle, with no Toontown Central leg.

    The toon is assumed to already be standing on the street: the first leg
    starts in ACQUIRING as usual and plans from wherever it is. Both legs
    reuse ``loopylane_loop``'s street waypoints (the ones beside the two
    tunnels, never the tunnels themselves) and drive with cog avoidance on.
    """
    return Mission(
        name="loopylane-shuttle",
        legs=(
            Leg(street_graph, AdjacentTarget("mml-tunnel")),
            Leg(street_graph, AdjacentTarget("ttc-tunnel")),
        ),
        cycle_from=0,
    )


MISSIONS = {
    "loopylane-loop": loopylane_loop,
    "loopylane-danger-loop": loopylane_danger_loop,
    "loopylane-shuttle": loopylane_shuttle,
}
STREET_GRAPH_MISSIONS = {
    "loopylane-loop": loopylane_loop,
    "loopylane-danger-loop": loopylane_loop,
    "loopylane-shuttle": loopylane_shuttle,
}
# The mission the runner is built on when the user names none. In --auto and
# --idle it is a placeholder that is never driven: the runner starts parked and
# the first task's mission is loaded over it before any key is pressed.
DEFAULT_MISSION = "loopylane-danger-loop"


# NOTE: the old ``set_pump_refresh`` / ``_ui_pump_sleep`` OpenCV-event pump and
# its battle-panel redraw hook lived here. They existed only because the battle
# and book-reset handlers used to BLOCK the main loop for a whole fight/reset
# (60s+) inside a single runner tick, which made Windows mark the dashboard
# "not responding" and froze the Start/Stop button. Both handlers are now
# tick-based state machines (BattleMachine / BookResetMachine) advanced one
# capture-analyze-act cycle per tick, so the main loop keeps ticking -- and
# rendering -- between cycles. The normal per-tick dashboard render already
# feeds the live BattleHandler.debug_state (render_tick's ``battle_debug=``),
# so the pump path is dead and has been deleted (Part A4).


def slot_progress(report, task) -> tuple[int, int] | None:
    """The book's ``(N, M)`` for ``task``, matched across the read slots.

    Matched on kind AND subject: two cog tasks in two slots are not
    interchangeable, and matching on kind alone (what this used to do) let a
    second card's count overwrite the running task's. ``task`` None matches the
    first card carrying any progress at all -- the dashboard's "just show me
    something" case, never verification's.
    """
    kind = getattr(task, "kind", None)
    cog = getattr(task, "cog", None)
    npc = getattr(task, "npc", None)
    for slot in getattr(report, "slots", None) or []:
        found = getattr(slot, "task", None)
        progress = getattr(found, "progress", None)
        if progress is None:
            continue
        if kind is not None and getattr(found, "kind", None) != kind:
            continue
        if cog is not None and getattr(found, "cog", None) != cog:
            continue
        if npc is not None and getattr(found, "npc", None) != npc:
            continue
        return (int(progress[0]), int(progress[1]))
    return None


# How close two raw-OCR item captions must read to be the same item.  The
# comparison is between two reads of the SAME card by the SAME pipeline, so it
# is generous only about OCR wobble ("A Goldfish Receipi" vs "A Goldfish
# Receipt"), not about different items.
_ITEM_MATCH = 80.0


def _same_subject(found, task) -> bool:
    """Do two cards name the same thing? (kind is the caller's business)"""
    for field in ("cog", "npc"):
        want = getattr(task, field, None)
        if want is not None and getattr(found, field, None) != want:
            return False
    item = getattr(task, "item", None)
    if item:
        got = getattr(found, "item", None)
        if not got:
            return False
        from ttbot.tasks.task_resolver import _fuzzy_best

        match, _score = _fuzzy_best(item, [got], cutoff=_ITEM_MATCH)
        if match is None:
            return False
    return True


def task_on_page(report, task) -> bool | None:
    """Is ``task``'s own card still on the ToonTasks page?  None = cannot tell.

    The coarse completion signal underneath ``slot_progress``, and the ONLY one
    a RECOVER task has: a recover card carries no progress bar (the item drops
    at random) and a finished task is not ticked but REPLACED by its turn-in
    card, so the card's absence is the completion.

    An EMPTY read is None, never False: ``read_tasks_via_book`` returns ``[]``
    both for a toon with no tasks and for a page it never reached, and treating
    that as "the card is gone" would ack an unfinished task on a failed read.
    """
    slots = getattr(report, "slots", None)
    kind = getattr(task, "kind", None)
    if not slots or kind is None:
        return None
    seen = False
    for slot in slots:
        found = getattr(slot, "task", None)
        if found is None:
            continue
        seen = True
        if getattr(found, "kind", None) == kind and _same_subject(found, task):
            return True
    return False if seen else None


class BookProgressProbe:
    """The ToonTasks re-read, shared by the dashboard and the executor.

    One worker (``reader``) with two callers: :class:`~task_executor.TaskExecutor`
    checking a believed-complete task (this is its ``ProgressVerifier``:
    ``can_verify`` / ``start`` / ``poll``), and the loop's own after-a-visit
    refresh (:meth:`request`, result goes to the dashboard only).

    :meth:`pump` MUST be called once per tick from the mission thread and is the
    only permitted caller of ``reader.poll()`` -- that hands a finished report
    back exactly once, so a second caller would eat somebody else's answer.

    The read opens the Shticker book over the F1 panel for seconds, so it is
    deliberately rare: once per *believed completion*, not once per defeated cog.

    Two economies live here (2026-08-02), both riding the same trip:

    * **The completion verdict does not wait for OCR.**  ``quick_state`` is a
      dict the reader's worker fills the moment the page frame is captured
      (``live_task_reader.read_tasks_via_book_ex``'s poster census -- colour
      only).  A page whose every poster is green IS the single supported task
      finished, so pump() hands the executor ``pending=False`` seconds before
      the parse lands -- and independently of whether it lands, which also
      makes the verdict immune to a parse failure.  A cream poster alongside,
      or a task that is itself a COMPLETE turn-in, says nothing cheaply and the
      OCR verdict decides exactly as before.
    * **The parse that follows IS the after-completion task-list refresh.**
      A completed task used to cost two book trips back to back: the verify
      read, then ``task_finished``'s tasks-only re-read asking "so what's
      next?" -- of the very page the verify read had just parsed.  When a read
      concludes "complete", the report is kept and :meth:`take_refresh` hands
      it to ``task_finished`` (or promises it, if the parse is still running:
      ``on_refresh``/``on_refresh_failed`` land it later), so the second trip
      only happens when the first one's parse genuinely failed.
    """

    def __init__(
        self,
        reader,
        *,
        start_read,
        on_progress,
        verifiable,
        quick_state=None,
        on_refresh=None,
        on_refresh_failed=None,
        log=print,
    ) -> None:
        self.reader = reader
        self._start_read = start_read
        self._on_progress = on_progress
        self._verifiable = verifiable
        self._quick_state = quick_state
        self._on_refresh = on_refresh
        self._on_refresh_failed = on_refresh_failed
        self.log = log
        self._task = None
        self._result = None
        # The verdict-before-OCR latch, and the folded-refresh handoff.
        self._early = False
        self._refresh_task = None      # task whose read doubles as the refresh
        self._refresh_report = None    # the landed parse, until taken
        self._refresh_wanted = False   # task_finished ran before the parse landed

    @property
    def busy(self) -> bool:
        return self.reader.busy

    # -- ProgressVerifier ---------------------------------------------------
    def can_verify(self, task) -> bool:
        return bool(self._verifiable(task))

    def start(self, task, reason: str = "verifying") -> bool:
        """Kick off a read. False = busy, ask again -- never a refusal."""
        if self.busy:
            return False
        self._result = None
        self._task = task
        self._early = False
        self._refresh_task = None
        self._refresh_report = None
        self._refresh_wanted = False
        if not self._start_read():
            return False
        self.log(f"progress: reading the task page ({reason})")
        return True

    def poll(self):
        result, self._result = self._result, None
        return result

    # -- loop-side ----------------------------------------------------------
    def request(self, task, reason: str) -> bool:
        """A read nobody is waiting on: refresh the dashboard if it can."""
        return self.start(task, reason=reason)

    def take_refresh(self, task):
        """Did ``task``'s completion read double as the task-list refresh?

        Returns ``("ready", report)`` when the parse from that read is in hand,
        ``("pending", None)`` when it is still running (``on_refresh`` /
        ``on_refresh_failed`` will land it), and ``("none", None)`` when the
        caller must do its own read -- the task was never read here, or its
        read's parse failed.
        """
        if self._refresh_task is None or not (
            self._refresh_task is task or self._refresh_task == task
        ):
            return "none", None
        if self._refresh_report is not None:
            report = self._refresh_report
            self._refresh_report = None
            self._refresh_task = None
            return "ready", report
        self._refresh_wanted = True
        return "pending", None

    def _quick_complete(self) -> bool:
        """The poster census's word, valid only for a non-turn-in task.

        A COMPLETE task's own card IS a green poster, so for it the census
        reading "all green" means *still pending* -- only the parse can verify
        that one (in practice it never gets here: a turn-in is finished at the
        NPC, not by tally).
        """
        state = self._quick_state
        return bool(
            state is not None
            and state.get("armed")
            and state.get("complete")
            and self._task is not None
            and getattr(self._task, "kind", None) != "COMPLETE"
        )

    def pump(self) -> None:
        """Land a finished read: dashboard first, then stash it for poll()."""
        from ttbot.tasks.task_executor import ProgressReading

        if self._task is not None and not self._early and self._quick_complete():
            # The page held nothing but green (finished) posters: the task is
            # done, said by colour alone. Hand the verdict over now -- the OCR
            # parse still running behind it is only needed for the NEXT task's
            # option list, and lands below as the folded refresh.
            self.log(
                "progress: only finished-task posters on the page -- complete "
                "(no OCR needed for the verdict)"
            )
            self._result = ProgressReading(pending=False)
            self._early = True
            self._refresh_task = self._task
        done = self.reader.poll()
        if done is None:
            return
        report, error = done
        if self._early:
            # The verdict already went out on the poster colours; this landing
            # is the task-list refresh (or the news that there isn't one).
            self._task = None
            if error is not None or report is None:
                self._refresh_task = None
                self.log(f"progress: folded task-list read failed ({error})")
                if self._refresh_wanted and self._on_refresh_failed is not None:
                    self._refresh_wanted = False
                    self._on_refresh_failed()
                return
            if self._refresh_wanted:
                self._refresh_wanted = False
                self._refresh_task = None
                if self._on_refresh is not None:
                    self._on_refresh(report)
            else:
                self._refresh_report = report
            return
        if error is not None or report is None:
            self.log(f"progress: re-read failed ({error})")
            self._result = ProgressReading(error=error or "task page read failed")
            return
        progress = slot_progress(report, self._task)
        if progress is None:
            # No N/M, but the page itself is still evidence: whether the card is
            # there at all is what finishes a countless task (see task_on_page).
            pending = task_on_page(report, self._task)
            self.log(
                "progress: the book showed no progress for this task"
                + ("" if pending is None
                   else f" (its card is {'still there' if pending else 'gone'})")
            )
            if pending is False:
                # Complete -- and this very report already lists what replaced
                # the card, so it doubles as the after-completion refresh. (Only
                # here: a "still there" or unreadable page refreshes nothing,
                # and a book-count completion still lists the finished card,
                # which must never be re-offered as an option.)
                self._refresh_task = self._task
                self._refresh_report = report
            self._result = ProgressReading(
                pending=pending, error="no progress on the task's card")
            return
        self.log(f"progress: {progress[0]}/{progress[1]}")
        self._on_progress(progress)
        self._result = ProgressReading(progress=progress)


def build_parser() -> argparse.ArgumentParser:
    """Every command-line flag navigate_mission accepts.

    Lifted out of ``main`` unchanged.  It is a pure function of nothing,
    so keeping ~215 lines of flag declarations in the same body as the
    live loop only made the loop harder to find; here it can also be
    imported and inspected (or parsed with a fake argv) from a test.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mission",
        # No default any more: naming a mission is now what OPTS OUT of --auto
        # (see auto_enabled below), so "did the user ask for this street loop?"
        # has to be answerable. Unset falls back to DEFAULT_MISSION, which is
        # what the runner is constructed on and, in auto/idle mode, never drives.
        default=None,
        choices=sorted(MISSIONS),
        help=f"mission name from the registry (default: {DEFAULT_MISSION}). "
        "Naming one turns --auto OFF: a hand-picked street loop is a "
        "stress test, not a task list",
    )
    parser.add_argument("--graph", type=Path, default=GRAPHS_JSON)
    parser.add_argument(
        "--street-graph",
        default=None,
        help=(
            "graph entry to use for the Loopy Lane street legs "
            "(for example: loopylane-new)"
        ),
    )
    parser.add_argument("--window", default="Toontown: Anywhere")
    parser.add_argument(
        "--cdp-url", default="http://127.0.0.1:9222",
        help="Chromium DevTools endpoint for browser mode; keep it on localhost",
    )
    parser.add_argument(
        "--capture-backend",
        choices=BACKENDS,
        default=DEFAULT_BACKEND,
        help=(
            "how to read the screen (default: %(default)s). 'browser' captures the active Chromium tab over CDP; 'wgc' captures the "
            "game window's OWN frames, so it keeps working with other windows "
            "on top of it -- and measured cheaper on CPU and GPU. 'dxcam' "
            "duplicates a rectangle of the desktop and is what every recording "
            "on disk was made with; it goes blind the moment anything covers "
            "the game. NEITHER can read a MINIMISED window"
        ),
    )
    parser.add_argument(
        "--input-backend",
        choices=INPUT_BACKENDS,
        default=DEFAULT_INPUT_BACKEND,
        help=(
            "how synthetic keys and clicks reach the game (default: "
            "%(default)s). 'browser' sends events to the active CDP tab; 'posted' addresses the game's window directly, so "
            "the run never has to hold the foreground and you can use the "
            "computer while it plays; 'foreground' is pyautogui, which lands "
            "in whatever window has focus and is what every run before "
            "2026-08-06 used. With 'posted', keep the MOUSE off the game "
            "window: real pointer motion still reaches it and can move the "
            "click target out from under a click"
        ),
    )
    parser.add_argument(
        "--ios-bridge-host", default="0.0.0.0",
        help="LAN interface for the iPhone WebSocket bridge (iOS backend only)",
    )
    parser.add_argument(
        "--ios-bridge-token", default="",
        help="override the automatically generated iPhone bridge pairing token",
    )
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--capture-fps",
        type=float,
        default=120.0,
        help="rate the capture thread samples the screen at (default: "
        "%(default)s). Deliberately ABOVE --fps: it bounds how stale the "
        "frame the loop acts on can be, which is control latency the perf "
        "line cannot show. Lower it if the game itself starts stuttering",
    )
    parser.add_argument(
        # 0 by default since 2026-07-26: the sleep was 10 ms of a 40 ms street
        # tick -- a quarter of the budget -- and removing it measured NO loss of
        # perception (coord-lock 100% while driving a Loopy Lane leg, 23.4 ->
        # 36 fps uncapped). BUT a streamed grab returns a frame captured
        # 10-20 ms ago, i.e. BEFORE this tick's F1 press -- "auto" waits
        # (bounded, ~one capture period) for a frame stamped after the press
        # instead of guessing a constant; see PERF_HANDOFF.md section 2.
        "--f1-settle",
        type=parse_f1_settle,
        default=0.0,
        help="seconds to wait after each F1 refresh before capturing "
        "(default: %(default)s), or 'auto' to wait for the first frame "
        "presented after the press. Raise it if coord-lock in the perf "
        "line drops",
    )
    parser.add_argument(
        "--no-f1-refresh",
        action="store_true",
        help="disable automatic F1 coordinate-panel refresh",
    )
    parser.add_argument(
        "--no-sprint-recovery",
        action="store_true",
        help="do not open the coordinate-loss recovery with a sprint "
        "double-tap (FM-16's shifted camera; default: sprint first)",
    )
    parser.add_argument(
        "--wiggle-step-margin",
        type=float,
        default=WIGGLE_FORWARD_MIN_MARGIN,
        metavar="UNITS",
        help="how much room the last read pose needs before the blind "
        "coordinate-loss recovery may hold FORWARD; below it the recovery "
        f"turns on the spot (default {WIGGLE_FORWARD_MIN_MARGIN}, 0 restores "
        "the old always-step behaviour)",
    )
    parser.add_argument(
        "--no-coord-relocate",
        action="store_true",
        help="never look outside the calibrated coordinate ROI, even when "
        "nothing has parsed for a while (FM-51; default: search)",
    )
    parser.add_argument(
        "--no-panel-tracking",
        action="store_true",
        help="do not TRACK the F1 bubble from tick to tick; fall back to the "
        "calibrated ROI plus the once-a-second rescue search "
        "(ttbot/perception/panel_locator.py). Needs a reader that keys rows "
        "off the panel's parentheses, so it is off anyway under "
        "--coord-detector shipped",
    )
    parser.add_argument(
        "--coord-detector",
        choices=sorted(COORD_DETECTOR_PROFILES),
        default=DEFAULT_COORD_PROFILE,
        help="which F1-panel reader to run. 'shipped' is the binary glyph "
        "matcher; 'v2' is the grey, paper-aware, sub-pixel-aligned one plus "
        "the tolerant decimal anchor (ttbot/perception/glyph_matcher.py); "
        "'v3' adds Geometry -- every pixel tolerance measured in the panel's "
        "OWN ink height instead of the calibrated window's 14 px, which is "
        "what a tracked bubble needs. Offline A/B: "
        "python -m tools.ab_coordinate_detector truth, and "
        "python -m tools.ab_panel_roi replay for where it looks",
    )
    parser.add_argument(
        "--dead-reckoning",
        type=float,
        default=MAX_BLIND_SECONDS,
        metavar="SECONDS",
        help="how long to keep driving on a pose estimated from the held "
        "keys when the coordinate panel goes unreadable or reads a "
        "teleport (default: %(default)s; 0 disables the bridge and "
        "restores the old release-the-keys-immediately behaviour)",
    )
    parser.add_argument(
        "--lag-hold",
        type=float,
        default=lag_hold.GIVE_UP_SECONDS,
        metavar="SECONDS",
        help="how long one recovery may go on being unable to START before "
        "the run parks and stands down (default: %(default)s). The case "
        "is LAG: the coordinates go, the watchdog escalates into the book "
        "reset, and the game will not serve the book either -- so the "
        "reset defers and the two bounce off each other for as long as "
        "the stall lasts, with no end of their own. 0 restores the "
        "unbounded bounce",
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
        "--wrong-door-dwell",
        type=float,
        default=2.0,
        metavar="SECONDS",
        help=(
            "Wrong door: how long to stand at the NPC before walking back "
            "out. The toon walked into a building nobody chose, so there "
            "is no conversation to wait for and the graphed walk in and "
            "out is the whole recovery. 0 restores the old 180-turn-and-"
            "hold-forward handler, which needs an indoor heading the "
            "coordinate reader often does not deliver (see FM-86)."
        ),
    )
    parser.add_argument(
        "--scripted-visit-dwell",
        type=float,
        default=2.0,
        metavar="SECONDS",
        help=(
            "With --inject-task: how long to stand at the NPC before turning "
            "round and walking out. An injected VISIT gets no NPC dialogue "
            "(the game never gave the toon the task), so arriving is the "
            "whole result. 0 leaves immediately."
        ),
    )
    parser.add_argument(
        "--interior-from-zone",
        action="store_true",
        help=(
            "Take WHICH interior layout is behind a door from the game's own "
            "data instead of matching the toon's first indoor pose against the "
            "recorded spawns. The layout is a pure function of the interior's "
            "zone number -- open-toontown seeds a generator on it and picks "
            "one of the four TI_room codes -- so it is known before the toon "
            "has moved. Derived offline into data/world/*.json and MEASURED "
            "against the recordings: 8 of 8 distinct interior zones. OFF by "
            "default because it has not been driven live. It narrows the "
            "candidate pool to one; it can never introduce a layout the graph "
            "cannot drive, and a door the extraction does not know keeps the "
            "old behaviour."
        ),
    )
    parser.add_argument(
        "--nav",
        choices=("graph", "model"),
        default="model",
        help=(
            "Which navigator drives a leg. 'model' (the default) plans a flow "
            "field over the zone's real collision geometry extracted from the "
            "game's own models (data/world/*.json, see tools.extract_world), "
            "which lets the toon use the whole street instead of a drawn "
            "corridor; it falls back to the graph per leg for any zone with "
            "no extracted world, so nothing is refused for want of one. "
            "'graph' follows the hand-made polyline in graphs.json and is the "
            "escape hatch, not the default: measured live, the field spent a "
            "third as long with a cog on screen and was blocked by one an "
            "order of magnitude less often."
        ),
    )
    parser.add_argument(
        "--stop-to-turn-angle",
        type=float,
        default=None,
        help=(
            "|heading error| above which the field follower vetoes forward and "
            "rotates in place, in degrees (default: field_follower's own 50). "
            "This exists so an A/B is a FLAG and not an edit to a constant "
            "between two runs -- a live run tests whatever is on disk at "
            "launch, and a mis-set constant ruins the measurement silently. "
            "Wide means arcing round to the bearing instead of turning onto "
            "it; 60 was the value before 2026-08-08. No effect under "
            "--nav graph, which has its own follower."
        ),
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
        "--door-recovery",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="recover from clipping into a shop door: turn 180, walk back out "
        "the same door, then reacquire and resume the leg (default: on)",
    )
    parser.add_argument(
        "--watchdogs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable the stall / lost-coordinates / low-laff watchdogs and the "
        "return-to-playground reset they trigger (default: on)",
    )
    parser.add_argument(
        "--unstick",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="when the stall watchdog fires with the coordinates still "
        "reading, try to dislodge the toon in place first -- hold jump (ctrl) "
        "and forward while turning left/right in progressively bigger arcs -- "
        "and only escalate to the return-to-playground reset if that fails; "
        "with --no-unstick a stall resets immediately as it used to "
        "(default: on)",
    )
    parser.add_argument(
        "--localization-recovery",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="when the planner refuses a position as too far off the graph, "
        "wiggle and re-plan (the reading may be an OCR misread) before "
        "escalating to a return-to-playground reset; with --no-localization-"
        "recovery the refusal ends the run immediately (default: on)",
    )
    parser.add_argument(
        "--battle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="detect bumping a cog into a battle while driving, fight it via "
        "the combat stack, then resume the leg (or run away from 2+ cog "
        "battles, which escalates to a return-to-playground reset) "
        "(default: on)",
    )
    parser.add_argument(
        "--battle-live",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="actually click gag buttons during battles (default: on). "
        "`--no-battle-live` logs the chosen gag instead of clicking it, which "
        "is useful for checking the policy's picks but does NOT fight: the "
        "round is lost to the timer and the battle is abandoned after 30 s "
        "instead of 180. Defaults ON since 2026-07-27 -- the battle geometry is "
        "calibration-grade (only multi-cog target selection is unverified), and "
        "a silent dry-run fight inside an otherwise-live run cost a debugging "
        "session. The global --dry-run still overrides this to no-clicks",
    )
    parser.add_argument(
        "--battle-ui",
        choices=("v1", "v2"),
        # Spelled out rather than imported: combat_controller pulls cv2, and
        # this module keeps the whole combat stack behind lazy imports inside
        # main().  ``combat_controller.DEFAULT_BATTLE_UI`` is the source of
        # truth for anything constructing a machine directly.
        default="v2",
        help="which battle-UI stack to fight with (default: %(default)s). 'v2' "
        "reads the 'WHICH COG?' target-selection panel, so it FIGHTS multi-cog "
        "battles instead of running from them, names each cog off the top-right "
        "info panel, tracks every cog's hit points ((level+1)*(level+2) x the "
        "health bar's fill), holds its target until that cog falls, and reports "
        "every cog it defeated rather than assuming one per fight. '--battle-ui "
        "v1' restores the single-cog stack that shipped 2026-07-26, which reads "
        "levels and health and RUNS from any battle with 2+ cogs. See "
        "docs/COMBAT.md 'Battle UI v2'",
    )
    parser.add_argument(
        "--battle-focus",
        choices=("left", "right", "weakest", "strongest"),
        default="left",
        help="which cog --battle-ui v2 LOCKS ONTO first (default: left). The "
        "target is then held until that cog falls, so this picks the opening "
        "cog and each re-target after a kill, not the aim every round -- what "
        "kills cogs one at a time is the lock, not the choice. It has to be, "
        "because a joining cog always arrives on the LEFT and would otherwise "
        "steal the aim from a cog already half-killed. 'weakest' and "
        "'strongest' are worth trying for that reason: they no longer flip the "
        "aim as two health bars cross. Ignored under v1",
    )
    # ---- TEMPORARY: sound-first (2026-08-07) -- see combat_policy's
    # "PREFER SOUND" block. Delete this argument and the construction below
    # to go back to plain throw/squirt.
    parser.add_argument(
        "--gag-policy",
        choices=("default", "sound-first"),
        default="default",
        help="TEMPORARY. 'default' is the shipped throw/squirt alternation. "
        "'sound-first' throws SOUND every round it is stocked and falls back to "
        "the same throw/squirt alternation the moment it is not -- a group gag, "
        "so it hits the whole roster and needs no target pick. Note the START "
        "gate and the mid-run restock still measure THROW/SQUIRT only, so they "
        "cannot see sound running down; --no-gag-check if the shop detour gets "
        "in the way",
    )
    parser.add_argument(
        "--npc-live",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="actually click the NPC screens indoors -- speech balloons, task "
        "cards, the gag shop counter (default: on). `--no-npc-live` reads them "
        "and logs what it WOULD click, which is how to check the picks without "
        "accepting a task or spending jellybeans. Note what that mode really "
        "does: the clicks change nothing, so the screen never closes, the bot "
        "logs its way to its click cap and stands down at the NPC -- walk the "
        "toon out yourself and the visit finishes as it did before any of this "
        "existed. The global --dry-run overrides this to no-clicks",
    )
    parser.add_argument(
        "--tab",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="press Tab to change the camera on the way into a building and "
        "back on the way out -- 5 in, 3 out, completing the client's 8-cycle. "
        "**DEFAULT OFF since 2026-08-10** (the user's call): the bot then "
        "never has to know which of the 8 angles it is on, and the failure "
        "mode of a camera cycle is a HALF-WALKED one -- a run that sends five "
        "and dies owes three, a press dropped into a load screen leaves the "
        "angle one step out, and the exit's restore lands somewhere else "
        "again. `--tab` restores the presses. The cost is that the default "
        "indoor angle reads the F1 coordinate panel badly, and that pose is "
        "what identifies which building the toon walked into, so LOCATING has "
        "weaker evidence -- `indoor_visit.WIGGLE` is what pays for it, "
        "turning the toon on the spot until the oversized bubble reads",
    )
    parser.add_argument(
        "--fishing-drag-gain",
        type=float,
        default=None,
        metavar="G",
        help="trim on the cast map: >1 throws further, <1 shorter "
        "(default 1.0, which is the measurement). The map itself is now "
        "fitted on 40 LIVE casts -- commanded release against the lure "
        "fishing_aim.find_lure saw come down -- so the default needs no "
        "correction; it used to be 1.9 because it stood in for the distance "
        "from the power arrow's centroid out to the pointer, which a screen "
        "grab cannot show. Turn it only if a session watches the lure land "
        "consistently short or long. Note it CANNOT fix a bearing error: the "
        "two axes are separate numbers and a scalar moves both together, "
        "which is why sweeping it never converged. fishing_aim.py's docstring "
        "has the table",
    )
    parser.add_argument(
        "--fishing-live",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="actually work the fishing UI -- the cast DRAG, the catch cards, "
        "the exit X, the fisherman's Sell All (default: on). A flag of its own "
        "rather than a share of --npc-live because a cast is the only DRAG in "
        "the bot and nobody has run one live: `--no-fishing-live` logs every "
        "gesture it would make, which is how to watch the aim and the drag "
        "geometry without spending a jellybean, while leaving the NPC clicking "
        "a fishing trip does NOT need switched on. The global --dry-run still "
        "overrides this to no-clicks",
    )
    parser.add_argument(
        "--ocr-warmup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="build the PaddleOCR engine on a background thread at startup "
        "instead of lazily inside the first book read (default: on). The lazy "
        "build cost many seconds and was paid with the Shticker book open "
        "over the F1 panel -- a parked, blind window -- whenever the first "
        "task parse happened mid-run. Skipped automatically on runs that "
        "never OCR (--no-visualization without --inject-task); --no-ocr-"
        "warmup restores the old first-use build",
    )
    parser.add_argument(
        "--laff-floor",
        type=int,
        default=10,
        help="stop driving and heal when the overworld laff dial drops below "
        "this value; also the START gate's floor (default: %(default)s)",
    )
    parser.add_argument(
        "--laff-resume-margin",
        type=int,
        default=laff_recovery.DEFAULT_RESUME_MARGIN,
        help="how far ABOVE --laff-floor the toon must heal before the run "
        "resumes, capped by its maximum laff. Resuming at exactly the floor "
        "puts the next hit straight back into healing (default: %(default)s)",
    )
    parser.add_argument(
        "--view-width",
        type=int,
        default=0,
        help="pin the rendered view to this width in pixels; 0 (default) "
        "scales it to fill the window, so resizing the window resizes the view",
    )
    parser.add_argument(
        "--dashboard-fps",
        type=float,
        default=30.0,
        help="dashboard repaint rate (default: %(default)s). Gates the RENDER, "
        "not just the blit, so it is the main dashboard cost knob on either "
        "backend; pump() still runs every tick to keep the buttons live. Drop "
        "it to 15 if the perf line shows the loop under its --fps cap",
    )
    parser.add_argument(
        "--dashboard-backend",
        choices=("cv", "tk"),
        default="cv",
        help="which dashboard shell to use (default: %(default)s). 'cv' draws "
        "the control panel as a column beside the render and shows it with "
        "cv.imshow; 'tk' is the native-widget shell, which measured 20 fps on "
        "a street against 30 with --no-visualization. Kept so the two can be "
        "compared on one build",
    )
    parser.add_argument(
        "--view-pixels",
        type=int,
        default=dashboard_ui.MAX_VIEW_PIXELS,
        help="ceiling on the rendered view's AREA in pixels (default: "
        "%(default)s). Tk BACKEND ONLY: the Tk blit is paid on the control "
        "thread and scales with displayed pixels, so this is what stops a "
        "MAXIMISED window slowing the bot. The cv backend hands a fixed-size "
        "image to the window manager, which scales it off-thread, so the cap "
        "has nothing to bite on and is ignored",
    )
    parser.add_argument(
        "--screen-fraction",
        type=float,
        default=0.92,
        help="fraction of the screen the dashboard window fills on open "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--no-gag-check",
        action="store_true",
        help="skip the gag-stock preflight so START never routes to the gag "
        "shop (the laff floor is still enforced)",
    )
    parser.add_argument(
        "--restock-gags",
        action="store_true",
        help="detour to the gag shop on the FIRST start of this run whatever "
        "the stock says, then carry on normally -- the sufficiency rule only "
        "fires when both attack tracks are down to their last gag, and this is "
        "how to top up before that. Beats --no-gag-check. Applied by the START "
        "gate, so a run that never presses START (--task-mission, "
        "--no-visualization) cannot honour it and says so at startup",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--idle",
        action="store_true",
        help="start parked in IDLE with controls disabled (await start() from "
        "the dashboard or a task); default starts the mission immediately",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        default=None,
        help="press the dashboard's own buttons: survey the toon, run the "
        "FIRST runnable task on its list, and when that finishes re-read the "
        "list and run the next one, forever (auto_pilot.py). ON BY DEFAULT "
        "unless you asked for something else -- --idle (you want the buttons), "
        "--mission (you want that street loop) or --task-mission (the executor "
        "starts the injected task itself) each turn it off, and --no-auto "
        "turns it off outright. An injected task is RUN by auto, not an opt-out "
        "from it: auto picks an injected card ahead of the book's. "
        "An empty task list is not a stopping point: the survey offers Toon HQ "
        "and the bot goes and picks one up",
    )
    parser.add_argument(
        "--no-auto",
        dest="auto",
        action="store_false",
        help="never drive the task list unattended (see --auto)",
    )
    parser.add_argument("--countdown", type=int, default=3)
    parser.add_argument(
        "--inject-task",
        type=Path,
        default=None,
        help="watch a JSON file for injected tasks "
        "(scripted_tasks.ScriptedTaskProvider); tasks dropped or updated at "
        "this path are delivered to the IDLE runner and join the picker as "
        "'json' options. The run parks in IDLE rather than driving the "
        "placeholder mission, and drives the injected card by itself (auto "
        "prefers it over the book's); add --idle or --no-auto for the "
        "INIT/select/START confirm workflow instead. See "
        "scenarios/example_injected_task.json for the schema.",
    )
    parser.add_argument(
        "--task-mission",
        action="store_true",
        help="skip the IDLE hand-off and immediately execute the first injected "
        "task (dev/testing shortcut for --inject-task; without it the runner "
        "parks in IDLE and executes on START)",
    )
    add_record_arguments(parser)
    add_flight_record_arguments(parser)
    return parser


def _task_card_is_routable(offer: object, graph_path: object) -> bool:
    """May the bot accept this card off an NPC's offer panel?

    Yes when the card parsed AND `task_resolver` can turn it into somewhere to
    go.  The test is the resolver's rather than a keyword list because it is
    the same question the run will ask thirty seconds later when it plans the
    accepted task -- so a card that passes here cannot fail there, and the bot
    never accepts a task it must then abandon.  Choosing is the one action in a
    visit that cannot be undone: the game does not hand a ToonTask back.

    Just-for-fun cards never reach this -- `indoor_ui_actions.pick_task` filters
    them first, and it does so unconditionally because they parse as perfectly
    ordinary supported tasks (`indoor_ui.is_just_for_fun`).

    An UNPARSED card is refused.  That is the strict direction, and it is the
    right one here for the same reason the gag badge read is strict: an
    under-accept costs another lap past the NPC, an over-accept spends the
    toon's one task slot on something the bot cannot finish.

    **It SAYS why it refused, and RECORDS WHAT IT READ.**  This is a bool, and
    `pick_task` reports only "no offered card matched", so three consecutive
    Toon HQ trips on 2026-08-05 stood the run down with no way to tell from the
    log whether the cards had failed to READ or merely had nowhere to go -- and
    the two want completely different fixes.  Settling it needed replaying the
    pinned PNGs through the reader by hand, and the answer when it came was in
    a single OCR line: a card for a playground building prints ``Playground``
    in its street slot, no vocabulary knew the word, and it ended up glued to
    the building name (`vocab.PLAYGROUND_SLOT`).

    So a refusal carries the card's **raw OCR lines** and everything the reader
    made of them into `refusal` telemetry, where the flight recorder pins the
    frame beside it.  That is the one thing no artifact held: there was no
    `task_reader` telemetry of any kind, in any recording.
    """
    from ttbot.tasks import task_resolver
    what = offer.describe() if hasattr(offer, "describe") else repr(offer)
    task = getattr(offer, "task", None)
    if task is None:
        _card_refusal(what, "the card did not parse", offer)
        return False
    if not getattr(task, "supported", False):
        _card_refusal(what, "the reader read it but marked it unsupported", offer)
        return False
    try:
        dest = task_resolver.resolve(task, graph_path)
    except Exception as error:
        _card_refusal(what, f"the resolver raised {type(error).__name__}: {error}",
                      offer)
        return False
    if not dest.resolvable:
        _card_refusal(what, dest.reason or "no destination", offer)
    return bool(dest.resolvable)


_CARD_REFUSALS: set[tuple[str, str]] = set()


def card_read_detail(offer: object) -> dict:
    """Everything the reader made of one task card, for telemetry.

    ``raw_lines`` first and always: it is the OCR's own output, and every
    card-reading bug so far has been visible in it and in nothing else --
    ``['VISIT', 'Professor Pete', 'Toonfown School House', 'Playground',
    'Toontown Central']`` says both what went wrong (a location line read as
    part of the building) and what did not (``Toonfown`` is ordinary damage the
    fuzzy match absorbs).  Duck-typed and exception-free: this runs on the tick
    a card was REFUSED, and a telemetry helper that raises there would take the
    diagnosis down with the decision.
    """
    detail: dict = {"index": getattr(offer, "index", None),
                    "just_for_fun": getattr(offer, "just_for_fun", None)}
    task = getattr(offer, "task", None)
    if task is None:
        return detail
    for attr in ("kind", "npc", "cog", "item", "activity", "summary",
                 "count", "min_level", "supported", "raw_lines"):
        value = getattr(task, attr, None)
        if value is not None:
            detail[attr] = value
    location = getattr(task, "location", None)
    if location is not None:
        detail["location"] = {
            name: getattr(location, name, None)
            for name in ("building", "street", "playground", "anywhere",
                         "any_street", "any_neighborhood", "toon_hq")
            if getattr(location, name, None)
        }
    return detail


def _card_refusal(what: str, why: str, offer: object = None) -> None:
    """Say it once on the console; record it every time in telemetry.

    The console is deduped because the predicate re-runs on every throttled
    panel read and three identical paragraphs help nobody.  The EVENT is not:
    `emit_refusal` already coalesces a burst into one record with a count, and
    it keeps the first occurrence's detail, which is the read that has not yet
    been contaminated by whatever the run did about it.
    """
    try:
        emit_refusal("task_card", why,
                     dict(card=what, **card_read_detail(offer)) if offer is not None
                     else {"card": what})
    except Exception:  # noqa: BLE001 - telemetry never breaks the decision
        pass
    if (what, why) not in _CARD_REFUSALS:
        _CARD_REFUSALS.add((what, why))
        print(f"NPC: card refused -- {what}: {why}")


def auto_requested(args) -> bool:
    """Should this run drive the task list by itself?

    Yes unless the user asked for something else.  The opt-outs are the ways of
    saying "I have other plans for this run": ``--idle`` wants the dashboard's
    buttons, naming a ``--mission`` wants that street loop driven, and
    ``--task-mission`` runs the injected task off its own bat with no hand-off
    to hand back to.  ``--auto`` / ``--no-auto`` override all of it.

    **``--inject-task`` is NOT one of them, and used to be.**  The pairing was
    incoherent rather than merely strict: turning auto off does not turn the
    PLACEHOLDER MISSION off, and the provider is polled in IDLE only
    (``MissionRunner._idle_tick``), so a bare ``--inject-task`` run drove
    ``loopylane-danger-loop`` from tick zero while the injected card sat in a
    provider nothing ever asked -- i.e. the flag did nothing at all unless
    ``--auto`` was spelled out beside it, which is what
    ``scenarios/inject_10_cogs_punchline.json``'s own ``_run`` line (and the
    user, 2026-08-07) forgot to do.  Everything downstream was already built
    for the two together: ``auto_pilot.is_injected`` prefers an injected card
    over the book's, machinery that could only ever run when both flags were
    given.  The two-stage confirm workflow is still exactly one word away and
    is what DASHBOARD.md documents -- ``--idle --inject-task`` (or
    ``--no-auto``) parks in IDLE and waits for INIT / select / START.

    The old default -- no flags at all -> drive ``loopylane-danger-loop`` --
    was a stress-test leftover from before there was a task pipeline to run,
    and it is still exactly one word away (``--mission loopylane-danger-loop``).
    """
    if args.auto is not None:
        return bool(args.auto)
    return not (args.idle or args.mission
                or getattr(args, "task_mission", False))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.cog_every < 1:
        parser.error("--cog-every must be at least 1")

    auto_enabled = auto_requested(args)
    if (args.inject_task is not None and args.no_visualization
            and not args.task_mission):
        # The hand-off is the dashboard's, whoever makes it: auto presses the
        # buttons and a human presses the buttons, and there are no buttons
        # here. The run would otherwise park in IDLE for ever holding a task
        # nothing can start -- which is what the old "auto needs the dashboard"
        # error says, unhelpfully, to somebody who never typed --auto.
        parser.error(
            "--inject-task needs the dashboard to hand the task over; "
            "add --task-mission to run the injected task headless, or drop "
            "--no-visualization"
        )
    if auto_enabled and args.no_visualization:
        # The whole task pipeline -- INIT survey, the picker, START -- is built
        # out of dashboard callbacks and has always been dashboard-only
        # (start_init_survey returns on `window is None`). Auto mode presses
        # those buttons, so it inherits that; refusing here beats a run that
        # silently never surveys.
        parser.error("--auto needs the dashboard (drop --no-visualization)")
    if args.restock_gags and (args.task_mission or args.no_visualization):
        # The gag detour is decided by the START gate (preflight.evaluate ->
        # request_start), and that gate is the dashboard's. --task-mission
        # activates the executor directly and --no-visualization has no START
        # button at all, so on either path the flag is read by nobody. Say so
        # rather than let a run that was asked to shop drive straight past the
        # shop: a silently ignored flag looks exactly like a broken detour.
        print("WARNING: --restock-gags is applied by the START gate, which "
              f"{'--task-mission skips' if args.task_mission else 'needs the dashboard'}"
              " -- no gag-shop detour will be planned for this run")
    if not args.tab:
        # Say it once, loudly. The camera cycle is invisible in the logs -- the
        # taps are the only trace it ever leaves -- so a run whose indoor visits
        # read poses off the default angle should announce that it chose to,
        # or an interior it then fails to identify reads as a broken spawn
        # table.
        print("--no-tab: the indoor camera is left alone at both ends of every "
              "building visit; LOCATING identifies the interior off the "
              "default angle, which reads the F1 panel less well")
    if getattr(args, "interior_from_zone", False):
        # A module-level install, not a parameter threaded through
        # build_task_mission: which source names a door's interior is a
        # property of the RUN, and a run that narrowed the pool for a task
        # visit but not for a gag-shop trip would be two different bots.
        # Imported here, like every other use in this module: task_missions
        # imports navigate_mission, so a top-level import is a cycle.
        from ttbot.mission import task_missions as _task_missions
        _task_missions.INTERIOR_FROM_ZONE = True
        print("--interior-from-zone: the layout behind a door comes from the "
              "game's own zone-seeded pick (data/world/*.json), so "
              "match_interior has one candidate and nothing to choose between")
    if args.inject_task is not None:
        # READ THE FILE BEFORE ANYTHING IS BUILT, for the same reason every leg
        # target is resolved before a key is pressed: a bad path is otherwise
        # INVISIBLE. ScriptedTaskProvider watches a path -- a path that is not
        # there loads nothing, the picker offers the book's tasks instead, and
        # the run is indistinguishable from one that ignored the flag. Live
        # 2026-08-07: `--inject-task inject_10_cogs_punchline.json` run from
        # the repo root, for a file that lives in `scenarios/`, printed not one
        # word about it.
        #
        # Parsed HERE rather than through the provider on purpose: the
        # provider's own reload QUARANTINES a file it cannot read (renames it
        # `.invalid`), which is right for a drop watched mid-run and wrong for
        # a startup check that should leave the user's file exactly where it
        # is while it tells them what is wrong with it.
        import json as _json

        from ttbot.tasks.scripted_tasks import tasks_from_document
        try:
            _injected = tasks_from_document(
                _json.loads(Path(args.inject_task).read_text(encoding="utf-8")),
                warn=lambda msg: print(f"inject: {msg}"),
            )
        except FileNotFoundError:
            parser.error(
                f"--inject-task: no file at {Path(args.inject_task).resolve()} "
                "(the shipped scenarios live in scenarios/, and the path is "
                "relative to where you are running from)"
            )
        except OSError as exc:
            parser.error(f"--inject-task: cannot read {args.inject_task} - {exc}")
        except ValueError as exc:
            parser.error(f"--inject-task: {args.inject_task} is not a valid "
                         f"injection document - {exc}")
        if not _injected:
            # An EMPTY document is a choice, not a typo -- it is how a run is
            # armed for a task dropped at that path later -- so it warns where
            # a missing file errors.
            print(f"WARNING: --inject-task: {args.inject_task} holds no tasks; "
                  "nothing will be injected until the file is rewritten")
        else:
            print(f"inject: {len(_injected)} task(s) from {args.inject_task}: "
                  + "; ".join(summarize_task(task) or str(task.kind)
                              for task in _injected))
    mission_name = args.mission or DEFAULT_MISSION
    if args.street_graph is not None:
        if mission_name not in STREET_GRAPH_MISSIONS:
            parser.error("--street-graph is only supported by the Loopy Lane missions")
        mission = STREET_GRAPH_MISSIONS[mission_name](args.street_graph)
    else:
        mission = MISSIONS[mission_name]()
    ios_hub = None
    if args.capture_backend == "ios" or args.input_backend == "ios":
        if args.capture_backend != "ios" or args.input_backend != "ios":
            parser.error("iOS mode requires both --capture-backend ios and --input-backend ios")
        import secrets
        from ttbot.remote.ios_hub import IOSDeviceHub, install_hub
        # Never expose an unauthenticated game-control socket to the LAN.
        bridge_token = args.ios_bridge_token or secrets.token_urlsafe(24)
        ios_hub = IOSDeviceHub(
            host=args.ios_bridge_host,
            port=8765,
            token=bridge_token,
        ).start()
        install_hub(ios_hub)
        print(
            "iOS bridge listening on ws://<this-PC-LAN-IP>:8765/device"
        )
        print(f"PAIRING TOKEN (enter this in the iPhone AutoTask panel): {bridge_token}")
        print("Keep this token private; anyone holding it can control the connected game.")
        print("Connect AutoTask on the iPhone, then wait for the first game frame…")
    capture = create_capture(args.capture_backend, args.window, cdp_url=args.cdp_url)
    if ios_hub is not None:
        import time as _time
        deadline = _time.monotonic() + 180
        while _time.monotonic() < deadline:
            if ios_hub.connected:
                try:
                    capture.get_screenshot()
                    print("iPhone connected; first frame received.")
                    break
                except RuntimeError:
                    pass
            _time.sleep(0.25)
        else:
            ios_hub.close()
            parser.error("No iPhone frame received within 180 seconds; check Wi-Fi and Windows Firewall.")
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

    # Warm the shared PaddleOCR engine off-thread. Lazily built, it cost many
    # seconds inside the FIRST book trip that OCRed anything -- with the book
    # open over the F1 panel, i.e. a parked, blind window mid-run. Started
    # AFTER CogPipeline so the process keeps the import order it has always
    # had (cog stack first, then paddle -- see PaddleOcrReader's
    # _import_paddle_first); thread-safe against the INIT worker via the
    # reader's engine lock. Gated off for runs that never OCR: a plain street
    # mission with no dashboard has no task pipeline and no survey, and would
    # pay the engine's memory for nothing.
    if args.ocr_warmup and (not args.no_visualization
                            or args.inject_task is not None):
        import threading

        def _warm_ocr() -> None:
            from ttbot.tasks.task_reader import PaddleOcrReader, _warn_no_ocr

            t0 = time.perf_counter()
            if PaddleOcrReader.warm_up():
                print(f"ocr: paddle engine warmed in "
                      f"{time.perf_counter() - t0:.1f}s")
            else:
                # Same once-only warning the first read would print, just
                # minutes earlier -- a broken paddle install now announces
                # itself at startup instead of mid-run.
                _warn_no_ocr(PaddleOcrReader.unavailable_reason)

        threading.Thread(
            target=_warm_ocr, name="ocr-warmup", daemon=True
        ).start()

    follower_config = FieldFollowerConfig()
    if getattr(args, "stop_to_turn_angle", None) is not None:
        follower_config = replace(
            follower_config, stop_to_turn_angle=args.stop_to_turn_angle)
        # Said out loud, because the whole point of the flag is that the
        # recording cannot say which arm of an A/B it is.
        print(f"steering: stop_to_turn_angle "
              f"{follower_config.stop_to_turn_angle:g} deg "
              f"(default {FieldFollowerConfig().stop_to_turn_angle:g})")
    nav = NavigationResources(graphs={}, planners={}, targets=[],
                              mode=getattr(args, "nav", "model"),
                              follower_config=follower_config)
    for name in sorted({leg.graph_name for leg in mission.legs}):
        nav.ensure_graph(args.graph, name)
    # Resolve every leg target now so a bad mission fails before any key is
    # pressed (adjacent waypoints are looked up from the loaded graphs).
    nav.targets = nav.resolve_targets(mission)

    # ===================== INTEGRATION SEAM =============================
    # navigate_mission.py is owned by the FSM/integration agent. Later
    # (wave-2) agents may ONLY append their detector/handler registrations
    # between the marked lines below -- they must not edit MissionRunner,
    # its update loop, or anything else in this file. See INTEGRATION.md.
    task_provider: TaskProvider = NullTaskProvider()
    # The entry check's detector, when --door-recovery registers one. Named out
    # here because the LOOP publishes its verdicts (note_entry_crossing) and
    # the detector is deliberately pure -- nothing in ttbot/recovery may reach
    # for the recorder.
    wrong_interior = None
    detectors: list[AnomalyDetector] = []
    handlers: dict[str, StateHandler] = {}
    # ----------------- wave-2 registrations: BEGIN ----------------------
    # battle-recovery:  handlers[MissionRunner.BATTLE] = BattleHandler(...)
    # door-recovery:    detectors.append(WrongInteriorDetector(...))
    #                   handlers[MissionRunner.RECOVER_DOOR] = DoorRecovery(...)
    # watchdogs:        detectors.append(StallWatchdog(...))
    #                   detectors.append(CoordsLostWatchdog(...))
    #                   detectors.append(LowLaffWatchdog(...))
    #                   handlers[MissionRunner.RESET] = BookResetHandler(...)
    # unstick:          handlers[MissionRunner.RECOVER_STUCK] = UnstickRecovery()
    # localization:     detectors.append(PlanFailedDetector(...))
    #                   handlers[MissionRunner.RECOVER_LOCALIZATION] = ...
    # task-pipeline:    task_provider = LiveTaskReaderProvider(...)
    if args.inject_task is not None:
        from ttbot.tasks.scripted_tasks import ScriptedTaskProvider
        task_provider = ScriptedTaskProvider(args.inject_task)
    # The Shticker book's click/capture primitives, built ONCE for the two
    # features that need them: the RESET handler, which teleports with them,
    # and door recovery, which only reads the map page. They hold no per-reset
    # state (callables, geometry and timeouts), so sharing is correct, and the
    # alternative is two copies of the frame geometry to keep in step. Clicks
    # are suppressed under --dry-run inside the actions themselves.
    reset_actions = None
    if args.door_recovery or args.watchdogs:
        from ttbot.recovery.book_reset import BookResetActions
        reset_actions = BookResetActions(
            capture_fn=capture.get_screenshot,
            frame_size=(capture.w, capture.h),
            offset=(capture.offset_x, capture.offset_y),
            dry_run=args.dry_run,
        )
    if args.door_recovery:
        # door-recovery: a black screen while DRIVING is only the transition
        # the leg meant if the toon was standing at the leg's OWN entrance
        # when it happened. Anything else -- a shop clipped on the way to a
        # tunnel mouth, a neighbour's door on a visit, a tunnel walked into by
        # accident -- is this state's business. See entry_check.
        from ttbot.recovery.book_reset import BookResetMachine
        from ttbot.recovery.door_recovery import DoorRecoveryHandler, WrongInteriorDetector

        def _zone_entrances(area: str | None):
            """Every door and tunnel of the zone the runner believes it is in.

            The EXTRACTED world, never the hand graph, for
            ``world_door_points``' reasons: the playground's nine doors
            against the graph's two, and up to 7.1 units of disagreement
            where both know one. Cached per zone inside the resolver.
            """
            if not area:
                return None
            from ttbot.tasks import task_resolver as _tr
            return _tr.world_entrances(area)

        def _workable_or_none(dest: str | None) -> str | None:
            """A tunnel's destination, but only if the run can drive there."""
            from ttbot.mission import task_missions as _tm
            return dest if _tm.area_is_workable(dest, args.graph) else None

        def _note_blunder(area, crossing) -> None:
            """Stop walking into the same entrance twice.

            A DOOR only: a tunnel is resolved by moving the toon's whole
            coordinate frame, so there is no route left to re-shape, and
            pricing a tunnel mouth up would fight the leg that legitimately
            drives into one. `nav` is bound below; this only runs from a
            DRIVING tick, long after.
            """
            entrance = crossing.entrance
            if entrance is None or entrance.is_tunnel:
                return
            if nav.avoid_entrance(area, entrance.point):
                print(f"door: routing around {entrance.describe()} at "
                      f"{entrance.point} for the rest of this run")

        wrong_interior = WrongInteriorDetector(
            entrances_fn=_zone_entrances, on_wrong=_note_blunder
        )
        detectors.append(wrong_interior)
        door_handler = DoorRecoveryHandler(
            # What the DETECTOR already worked out from the geometry of the
            # crossing. It is the same episode -- the detector fired the
            # anomaly this handler was entered for -- and it is the only
            # channel that can say "the tunnel to Punchline Place" rather
            # than "somewhere else".
            crossing_fn=lambda: wrong_interior.last_crossing,
            # Is the zone on the far side of that tunnel one the run can
            # drive? `dest_key` is already a graphs.json key when the zone is
            # graphed and something else (`gs_8000`, `mm_4100`) when it is
            # not, so the workability question answers the mapping too.
            dest_area_fn=lambda dest: _workable_or_none(dest),
            # A black screen is a door AND a tunnel, so before turning round
            # and walking back out, ask the book which zone this actually is.
            # read_only: the reader must not teleport -- the whole point is to
            # find out where the toon is without giving up where it is.
            identify_fn=lambda: BookResetMachine(reset_actions, read_only=True),
            area_key_fn=lambda loc: bot_init.location_graph_key(
                loc, args.graph, strict=True
            ),
            # The executor does a confirmed wrong DOOR as a visit nobody asked
            # for, on graphed routes both ways, and it claims the tick while it
            # does -- so this handler must stand down rather than run its own
            # 180 underneath a recovery it cannot see. `executor` is bound
            # below; the closure only runs from a RECOVER_DOOR tick.
            hand_over_fn=lambda: (
                executor is not None
                and getattr(executor, "wrong_door_dwell_s", None) is not None
            ),
        )
        handlers[MissionRunner.RECOVER_DOOR] = door_handler
    if args.watchdogs:
        # watchdogs: stall / lost-coordinates / low-laff detectors, plus the
        # universal return-to-playground RESET handler they escalate into.
        # Registering the RESET handler here is the decided owner call left
        # open in INTEGRATION.md §7 (book-reset supplies the primitive;
        # watchdogs owns the wiring). `capture` (line ~1039) already exists at
        # this seam point, so BookResetActions is fully constructable here --
        # no out-of-seam hookup was needed. Clicks default to pyautogui and are
        # suppressed when --dry-run, so the reset never clicks in a dry run.
        from ttbot.recovery.watchdogs import (
            CoordsLostDetector,
            LowLaffDetector,
            StallDetector,
        )
        detectors += [
            StallDetector(),
            CoordsLostDetector(),
            LowLaffDetector(laff_floor=args.laff_floor),
        ]
        from ttbot.recovery.book_reset import BookResetHandler
        handlers[MissionRunner.RESET] = BookResetHandler(
            reset_actions, graph_path=args.graph,
            # Why the reset is running (stamped at every RESET/RETURNING
            # entry). Gates the in-place completion: a ran-away battle drops
            # the toon in the playground, so the reset that follows it needs
            # no Go Home round trip -- while a wedge/coords-lost reset still
            # gets the physical teleport. `runner` is bound below; this
            # closure only runs from its own tick (same late-binding pattern
            # as the laff recovery's heals_here).
            reset_context_fn=lambda: getattr(runner, "reset_context", ""),
            # The reset now READS the map page on the far side of the teleport
            # and reports that as the landing, so it needs the same
            # reading -> graph-key rule INIT uses. Strict: this key is what the
            # runner will PLAN in, and a reading that named an ungraphed street
            # must not be rounded up to "somewhere in Toontown Central".
            graph_key_fn=lambda loc: bot_init.location_graph_key(
                loc, args.graph, strict=True
            ),
        )
        # ...and the low-laff answer that is NOT a reset. A book teleport does
        # not heal a toon -- standing in a playground does -- so LOW_LAFF lands
        # in RECOVER_LAFF, which waits there and only borrows the reset chain
        # when the toon is somewhere that will never heal it (FM-34). `runner`
        # is bound below and this closure only ever runs from its own tick, so
        # the late reference is safe; `current_area` is the same ground truth
        # the dashboard reads, and its GRAPH KEY is the only part of it that can
        # tell a playground from the street of the same name.
        from ttbot.recovery.laff_recovery import LaffRecovery, heals_at
        handlers[MissionRunner.RECOVER_LAFF] = LaffRecovery(
            laff_floor=args.laff_floor,
            resume_margin=args.laff_resume_margin,
            heals_here=lambda: heals_at(runner.current_area.graph_key),
        )
    if args.unstick:
        # ...and the stall answer that is not a reset either. STALLED lands in
        # RECOVER_STUCK, where the toon jumps and drives itself off whatever it
        # walked into before the book teleport (which costs a minute of the run)
        # gets its turn. Registered separately from --watchdogs so the nudge can
        # be turned off without disarming the detector that escalates into the
        # reset: with nothing registered here the stub escalates on the first
        # tick, which IS the old STALLED -> RESET behaviour.
        from ttbot.recovery.unstick_recovery import UnstickRecovery
        handlers[MissionRunner.RECOVER_STUCK] = UnstickRecovery()
    if args.localization_recovery:
        # localization-recovery: the planner refused the toon's position as
        # too far off the navigation graph. Registering the detector is what
        # turns that from "end the run" into "test the cheap explanation
        # first": wiggle, re-plan, and only escalate to the reset chain if the
        # position survives. Without this flag no detector claims the refusal
        # and MissionRunner fails the mission exactly as it did before the
        # seam existed. Ordered after the other detectors for the same reason
        # they are ordered among themselves -- a battle or a wrong interior is
        # a better explanation for a strange position than a bad OCR read.
        from ttbot.recovery.localization_recovery import (
            LocalizationRecovery,
            PlanFailedDetector,
        )
        detectors.append(PlanFailedDetector())
        handlers[MissionRunner.RECOVER_LOCALIZATION] = LocalizationRecovery(
            # The wiggle tests "is this a misread?", and a positive relocation
            # reading has already answered no. `runner` is bound below; this
            # closure only runs from its own tick.
            relocated_fn=lambda: _area_contradicts_the_graph(),
        )
    if args.battle:
        # battle-recovery: bumping a cog starts a battle (camera swings, gag
        # panel + cog plates appear -- NOT a black screen). Detect the battle
        # UI while DRIVING with a cheap panel/plate presence gate (never the
        # ~1s full analyze per tick), pause navigation, and fight it through
        # combat_controller.run_battle with ThrowSquirtPolicy. A won battle
        # resumes the leg (ACQUIRING + replan); a 2+ cog run-away teleports to
        # the playground and escalates into the RESET chain (parks in IDLE).
        # Real gag clicks are gated behind --battle-live; --dry-run always
        # wins, so a dry run only logs the fight and then times out -> reset.
        from ttbot.combat.battle_handler import BattleEnteredDetector, BattleHandler
        from ttbot.combat.combat_controller import _default_coords_probe
        battle_dry_run = args.dry_run or not args.battle_live
        detectors.append(BattleEnteredDetector())
        # Battle-exit is coordinate-based: the fight is over when the F1
        # coordinate panel is on screen again (out of frame during a battle,
        # back while roaming). Three of its four rows, whichever three —
        # demanding x AND y made a won fight look unfinished for 43 s because
        # one row held a digit the matcher would not commit to (FM-37).
        # Built once here so the first battle has no mid-fight reader hitch.
        battle_coords_probe = _default_coords_probe()
        # In dry-run the fight can never progress (clicks only log), so the
        # 180s live timeout would just freeze the bot; 30s logs a few rounds
        # of intended actions and moves on to the reset.
        battle_policy = None
        if args.battle_ui == "v2":
            from ttbot.combat.combat_policy import MultiCogPolicy
            battle_policy = MultiCogPolicy(focus=args.battle_focus)
            print(f"Battle UI v2: multi-cog fighting on, aiming "
                  f"{args.battle_focus}. Target selection, cog identity and "
                  "per-cog hit points are LIVE-UNVERIFIED -- watch the run.")
        # ---- TEMPORARY: sound-first (2026-08-07). Delete this block and the
        # --gag-policy argument to go back to plain throw/squirt.
        if args.gag_policy == "sound-first":
            from ttbot.combat.combat_policy import (
                SoundFirstMultiCogPolicy, SoundFirstPolicy)
            if args.battle_ui == "v2":
                battle_policy = SoundFirstMultiCogPolicy(focus=args.battle_focus)
            else:
                battle_policy = SoundFirstPolicy()
            print("Gag policy: SOUND FIRST (temporary). Sound every round it is "
                  "stocked, then the ordinary throw/squirt alternation. The "
                  "START gate still measures throw/squirt only.")
        # ---- TEMPORARY: sound-first ends
        handlers[MissionRunner.BATTLE] = BattleHandler(
            capture,
            dry_run=battle_dry_run,
            battle_timeout_s=30.0 if battle_dry_run else 180.0,
            coords_probe=battle_coords_probe,
            battle_ui=args.battle_ui,
            policy=battle_policy,
        )
    # ----------------- wave-2 registrations: END ------------------------
    runner = MissionRunner(
        mission,
        # Auto mode starts parked for the same reason --idle does: the first
        # thing it must do is READ THE BOOK, and the placeholder mission would
        # otherwise have the toon walking a Loopy Lane loop while it does.
        #
        # --inject-task parks for a stronger reason: the injected task is
        # DELIVERED by a provider that is only polled in IDLE, so a run that
        # starts driving never even asks for it. Not driving the placeholder is
        # the same statement twice -- nothing about "I brought my own task"
        # means "drive the Loopy Lane stress loop meanwhile". --task-mission is
        # exempt because its whole job is to skip the hand-off: the executor
        # activates itself and load_mission leaves IDLE on the first tick.
        start_idle=(
            args.idle
            or auto_enabled
            or (args.inject_task is not None and not args.task_mission)
        ),
        task_provider=task_provider,
        detectors=detectors,
        handlers=handlers,
        sprint_window=0.0 if args.no_sprint_recovery else SPRINT_WINDOW_S,
        wiggle_forward_min_margin=args.wiggle_step_margin,
        # "Back to Playground was clicked, but the page would not read" ->
        # the playground the current street hangs off (_reset_landing_fallback).
        playground_of=lambda key: _playground_of_graph(key, args.graph),
    )
    # =================== END INTEGRATION SEAM ===========================
    # World-space keep-out around every non-target shop door (recording
    # 20260722-110407: a doormat auto-opened and pulled the toon inside).
    door_guard = DoorGuard()
    visualizer = (
        None
        if args.no_visualization
        else GraphVisualizer(nav.graph_for(mission.legs[0]))
    )
    window_title = f"Mission: {mission.name}"
    controller = KeyController(enabled=not args.dry_run)
    # The one key held OUTSIDE the controller's drive gate: reversing out of an
    # NPC that has answered the bump with nothing (indoor_visit.BACK_OFF), which
    # happens while parked with the controls deliberately off. Same seam, and
    # the same reasoning, as the indoor camera's `tap_key`.
    back_key = HeldKey(indoor_visit.BACK_KEY)
    # ...and the second one, for the same seam and the same reason: LOCATING has
    # read no pose, so the toon turns on the spot to shake the F1 bubble back
    # into the ROI (indoor_visit.WIGGLE). A separate HeldKey rather than one
    # that changes key, because the two hold different keys and only one of
    # them may ever be down.
    turn_key = HeldKey(indoor_visit.WIGGLE_KEY)
    # Built BEFORE Perception because the dead-reckoning bridge integrates the
    # keys the controller is holding; there is nothing else to reckon from.
    perception = Perception(
        capture,
        f1_refresh=not args.no_f1_refresh,
        f1_settle=args.f1_settle,
        relocate_panel=not args.no_coord_relocate,
        coord_profile=args.coord_detector,
        track_panel=not args.no_panel_tracking,
        dead_reckoning=(
            None
            if args.dead_reckoning <= 0
            else DeadReckoner(max_seconds=args.dead_reckoning)
        ),
        key_state=lambda: controller.motion,
    )
    recorder = build_recorder(
        args,
        entry_point="navigate_mission",
        graphs=sorted(nav.graphs),
        graph_snapshots={
            name: serialise_graph(graph) for name, graph in nav.graphs.items()
        },
        mission=mission.name,
        panel_roi=perception.reader.roi,
        # WHICH reader produced the coordinates is already on disk: the
        # manifest records `argv`, so `--coord-detector v2` is in it verbatim.
        # `build_recorder` takes a fixed keyword set, not **kwargs.
        # Flight recording is ON unless --record asked for full frames or
        # --no-flight-record turned it off.  `build_recorder` also publishes
        # the result via `street_runtime.set_active_recorder`, which is how
        # emit sites elsewhere reach it without being handed the object.
        allow_flight=True,
    )

    if auto_enabled:
        # The placeholder mission is printed below either way; say up front
        # that it is a placeholder, or the leg list reads as what the bot is
        # about to drive.
        print(
            "AUTO: the bot will survey the toon, run the first task on its "
            "list, and keep going. STOP hands control back; START takes it "
            f"again. (--no-auto drives {mission.name} instead.)"
        )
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
    # Say this LOUDLY. A run that drives for real but only *logs* its gag clicks
    # is the most confusing state the bot has: the log reads
    # "combat: round 1: gag THROW[0]" -- the policy working perfectly -- and
    # nothing lands, so the fight is lost to the round timer. It then abandons at
    # battle_timeout_s (30 s in dry-run, not 180) and escalates to a Shticker
    # book reset that CANNOT run mid-battle, because _last_resort_run_away is
    # itself gated on `not dry_run`. That whole cascade was diagnosed live
    # 2026-07-27 as simply "--battle-live was not passed", which is why the flag
    # now defaults ON and why this line exists.
    if args.battle and not args.dry_run:
        if args.battle_live:
            print("Battle clicks are LIVE (gags will really be clicked).")
        else:
            print("!! Battle clicks are DRY-RUN (--no-battle-live): gag picks "
                  "are only logged, so fights are lost to the round timer and "
                  "abandoned after 30 s. Drop --no-battle-live to fight.")

    # Everything the tick carries forward about following the current leg.
    # One object rather than a dozen loose locals, so the closures below and
    # the extracted steering functions above all name the same state.
    drive = DrivingState()
    last_report = 0.0
    printed_leg = -1
    stop_reason = "Stopped."
    # Set by the loop's crash handler; the run exits non-zero so a crashed
    # session does not look like a completed one to whatever launched it.
    crashed = False
    view_status = "WAITING FOR COORDINATES"
    # Tick-cost accounting (see the perf line at the end of render_tick).
    dash_ms = tick_ms = 0.0
    status_at = 0.0
    perf_at: float | None = None
    perf_ticks = 0
    perf_tick_ms = perf_dash_ms = 0.0
    # Dashboard half, split: "paint" is render+blit, "pump" is root.update().
    # They are billed separately because they respond to different fixes --
    # paint scales with displayed pixels, pump with how much Tk work is queued.
    perf_paint_ms = perf_pump_ms = perf_render_ms = 0.0
    perf_locked = 0
    # Ticks the dead-reckoning bridge stood in for the panel. Reported next to
    # coord-lock: the two together say "the OCR missed 18% of ticks and the
    # bridge covered 15 of them", which neither number can say alone.
    perf_reckoned = 0
    # Reported poses refused as teleports over the window. Separate from
    # ``reckon`` because it is a different fault: reckon says the panel went
    # unreadable, teleport says it read something and it was wrong.
    perf_teleports = 0
    # Staleness of the captured frame, averaged over the report window. Not
    # derivable from the loop rate, and it is what "30 fps but laggy" is.
    perf_age_ms = 0.0
    perf_age_n = 0
    # Worst single tick in the window: averages hide the occasional 100+ ms
    # hitch (e.g. a battle-gate false positive paying read_cogs on a street
    # frame), and a hitch is exactly what a live "it stutters" report means.
    perf_worst_ms = 0.0
    # The graph the dashboard is currently showing (it follows CurrentArea, not
    # the active leg); the visualizer was built on leg 0's graph above.
    displayed_area_key = mission.legs[0].graph_name

    # ---- Tk shell: native widgets beside the render, never over it ---------
    # Replaces the OpenCV window. The status overlay is no longer drawn onto
    # the graph (render() is called with bot_status=None); every readout lives
    # in the side panel instead, so the graph column is unobstructed. The Tk
    # pump also costs 0.03 ms against cv.waitKey(1)'s 15 ms on the default
    # Windows timer.
    window: "BotWindow | None" = None
    init_runner = BotInitRunner()
    progress_reader = BotInitRunner()
    # The gag re-read that ends a restock trip. Its own worker, not the progress
    # one: BookProgressProbe.pump is the only permitted caller of that reader's
    # poll(), and a second caller would eat somebody else's answer.
    gag_reread = BotInitRunner()
    init_report = None
    # How many times this process has book-teleported out of a zone whose
    # playground is not graphed (see _leave_this_zone). One budget for both
    # ways of noticing -- the INIT survey and a reset's own landing read.
    lost_survey_resets = 0
    # The last OBSERVED area already put through the workable gate, as
    # (graph, name, since): the stamp, not the key, because a reset that lands
    # in the same unworkable place twice is two incidents.
    last_area_stamp = None
    # The unworkable area an escape has been ASKED for, and when. A requested
    # reset that DEFERS has nobody to re-arm it, so the gate retries its own
    # ask -- see _check_area_is_workable.
    area_escape_stamp = None
    area_escape_asked_at = 0.0
    # THE GAME IS NOT SERVING, so the escape from it cannot run either: how
    # long the same recovery has been bouncing off a condition it cannot fix
    # (FM-87). None with --lag-hold 0.
    lag = (lag_hold.DeferralWatch(give_up_s=float(args.lag_hold))
           if float(args.lag_hold) > 0 else None)
    # Which survey ``init_runner`` is running, so the one landing function can
    # tell a full INIT from the cheap tasks-only refresh a finished task asks
    # for. They share the worker (and therefore the "book already open" guard);
    # they do NOT share what they are allowed to overwrite.
    survey_kind = SURVEY_FULL
    task_progress = None
    selected_option = None
    restock_trip = None
    # Is the shop trip reversing out of a shopkeeper that said nothing? Console
    # state only -- the action repeats every tick, the line belongs on the edge.
    shop_backing_off = False
    # ...and the same for the shop trip's LOCATING turn, which pulses on and off
    # about once a second, so the line has to be edged off a latch.
    shop_wiggling = False
    # The mid-run restock trigger found the shop unroutable (or the mission
    # would not build): don't retry every tick. Re-armed whenever a battle
    # folds fresh stock in -- the only way the bag's state advances.
    midrun_restock_denied = False
    # --restock-gags: shop on the next START whatever the stock says. ONE SHOT,
    # spent the moment the detour is actually driving, so an unattended run
    # tops up once and then goes back to the sufficiency rule rather than
    # walking to the shop before every task for the rest of the night. It stays
    # armed through a START that could not route to a shop, because that start
    # never got the trip the user asked for.
    force_restock = bool(getattr(args, "restock_gags", False))
    # --auto answered a HEAL verdict by book-teleporting the toon to a
    # playground, and must not do it again while that answer is still standing.
    # One shot per waiting episode: cleared the moment auto stops waiting (a
    # START went through, or the run parked), so a second low-laff START later
    # in the session gets its own trip.
    heal_trip_sent = False
    # The last START gate verdict (preflight.PreflightResult), kept because a
    # bool cannot say WHY a start was refused and --auto answers "the toon is
    # still healing" differently from every other refusal.
    last_preflight = None
    # Fights already folded into the gag survey. The BATTLE handler bumps its
    # own ``battles_resolved`` once per resolved fight; comparing against it is
    # the edge that says "a battle just ended", without a second detector.
    battles_seen = 0
    # How many of the current fight's roster events have reached telemetry.
    # A counter rather than a set of keys because the machine builds a fresh
    # list per fight and its keys restart at 0 -- so the reset is "the list got
    # shorter", which needs no knowledge of when a battle began.
    roster_events_sent = 0

    def _drain_roster_events(debug: Any) -> None:
        """Emit a ``cog_seen`` row for each cog this fight has newly turned up."""
        nonlocal roster_events_sent
        events = list(getattr(debug, "roster_events", None) or ())
        if len(events) < roster_events_sent:        # a new fight, new list
            roster_events_sent = 0
        for event in events[roster_events_sent:]:
            emit_event("cog_seen", dict(event))
        roster_events_sent = len(events)
    # --auto: the thing that presses INIT / select / START when nobody is
    # there to. None when the run was asked for something else (see
    # auto_requested). It owns no game state -- every action it decides is
    # performed by the same closures the buttons call.
    auto = auto_pilot.AutoPilot() if auto_enabled else None
    # The executor parks a FAILED task without calling on_finished (that is for
    # a task that finished), so the loop is what notices a failure on auto's
    # behalf; this is the edge it diffs against.
    auto_last_failure = None
    if visualizer is not None:
        # Two interchangeable shells behind one interface (see dashboard_cv).
        # "cv" is the default: the Tk shell was adopted on a tight-loop waitKey
        # benchmark that PERF_HANDOFF.md §5 later showed to be wrong, and live
        # it measured 20 fps on a street against 30 with --no-visualization
        # (user, 2026-07-27). --dashboard-backend tk keeps the old shell
        # reachable so the two can be A/B'd on the same build.
        if args.dashboard_backend == "tk":
            from ttbot.dashboard.dashboard_ui import BotWindow
        else:
            from ttbot.dashboard.dashboard_cv import CvBotWindow as BotWindow

        def _on_init() -> None:
            start_init_survey()

        def _on_start() -> None:
            # START is also how a user un-parks auto mode: it hands the buttons
            # back after a STOP, and clears a stand-down the user has just
            # answered (a re-picked task, a re-read list).
            if auto is not None:
                auto.resume("START pressed")
            request_start()

        def _on_stop() -> None:
            # STOP means stop, and that has to include the thing that would
            # otherwise press START again fifteen seconds later.
            if auto is not None:
                auto.pause("STOP pressed")
            runner.stop()

        def _on_select(option) -> None:
            nonlocal selected_option
            selected_option = option

        window = BotWindow(
            title=window_title,
            view_width=args.view_width,
            screen_fraction=args.screen_fraction,
            image_fps=args.dashboard_fps,
            max_view_pixels=args.view_pixels,
            # Keep the dashboard OFF the game window: dxcam captures that
            # screen region, so covering it means every reader sees dashboard
            # pixels and every synthetic click lands on the dashboard.
            avoid_rect=capture.region,
            on_init=_on_init,
            on_start=_on_start,
            on_stop=_on_stop,
            on_select=_on_select,
        )
        window.set_image(visualizer.render(status=view_status), force=True)
        window.set_status(runner.status(), laff_floor=args.laff_floor)
        # **OVERLAP ONLY MATTERS TO A BACKEND THAT READS THE DESKTOP**
        # (2026-08-09).  This guard is dxcam-era: duplication returns the
        # COMPOSITED desktop, so a dashboard over the game really was what
        # every reader saw and every click landed on.  Neither is true of the
        # defaults since 2026-08-06 -- ``WgcCapture`` streams the window's own
        # frames whatever is on top of it, and ``PostedInput`` sends the click
        # to the game's HWND -- so on a screen with no room beside the game the
        # guard was pausing ``--auto`` over a condition that costs nothing.
        # Live 2026-08-09 that stood a Donald's Dock run down before it read a
        # single pixel: ``auto: the dashboard is covering the game -- standing
        # by``, and the supervisor then read the exit as a crash loop and
        # restarted the client.
        blinded = window.overlaps_game and (
            getattr(capture, "reads_the_desktop", True)
            or getattr(input_backends.current(), "needs_foreground", True)
        )
        if blinded:
            print(
                "WARNING: no screen room beside the game, so the dashboard "
                "overlaps it. Move the dashboard (or the game) before pressing "
                "INIT -- this capture backend reads that screen region, so an "
                "overlapped game means the readers see the dashboard instead."
            )
            window.set_message(
                "dashboard overlaps the game - move it before INIT", DASH_DANGER
            )
            if auto is not None:
                # Every reader in the survey would be looking at dashboard
                # pixels. A human would be told to move the window first; auto
                # has to be told to WAIT for that, and START says it is done.
                auto.pause("the dashboard is covering the game")
                window.set_message(
                    "dashboard overlaps the game - move it, then press START",
                    DASH_DANGER,
                )
        else:
            if window.overlaps_game:
                print("note: the dashboard overlaps the game, which is harmless "
                      "on this capture/input pair - the frames come from the "
                      "window and the clicks are posted to it.")
            if auto is not None:
                window.set_message("auto: surveying the toon...")
            else:
                window.set_message("press INIT to survey the toon")
        window.pump()
    for remaining in range(args.countdown, 0, -1):
        print(f"Starting in {remaining}...")
        time.sleep(1)

    frame_period = 1.0 / max(args.fps, 1.0)
    # The capture thread is deliberately DECOUPLED from the loop rate. It used
    # to be started at args.fps, which meant two free-running 30 Hz clocks: the
    # buffered frame the loop reads was then 21 ms old at the median and 36 ms
    # at p90 (measured 2026-07-26), all of it pure control latency on top of
    # the ~12 ms the tick spends between capture and pressing a key. Sampling
    # faster bounds that staleness -- at 120 Hz the frame is 10.5 ms old
    # (p90 15.4) -- and costs 4% of one core with no change in tick time.
    capture.start_stream(target_fps=round(max(args.capture_fps, args.fps, 1.0)))
    emergency_stop = EmergencyStop()

    # ---- dashboard panel data (all pure reads; no control-path effect) ----
    resolved_cache: dict[str, object] = {"task": None, "text": None}

    def resolved_target_text():
        """``task_resolver.resolve(current_task).describe()``, cached per task.

        Resolution reads graphs.json, so it only reruns when the stored task
        object changes (IDLE injection). Unresolvable tasks surface their
        reason so the dashboard shows what the resolver decided and why.
        """
        task = runner.current_task
        if task is None:
            return None
        if resolved_cache["task"] is not task:
            try:
                from ttbot.tasks.task_resolver import resolve as resolve_task
                dest = resolve_task(task, args.graph)
                if dest.resolvable:
                    text = dest.describe()
                else:
                    text = "UNRESOLVABLE: " + (dest.reason or dest.describe())
            except Exception as exc:  # pragma: no cover - defensive
                text = f"resolve error: {exc!r}"
            resolved_cache["task"] = task
            resolved_cache["text"] = text
        return resolved_cache["text"]

    def homing_text_from(state) -> str | None:
        """Homing lock summary (locked cog spec + bearing) or None."""
        if state is None or not getattr(state, "homing_locked", False):
            return None
        bearing = getattr(state, "homing_target_bearing", None)
        spec = None
        for threat in getattr(state, "threats", ()) or ():
            if getattr(threat, "is_home_target", False):
                name = getattr(threat, "name", None) or "cog"
                level = getattr(threat, "level", None)
                spec = f"{name} lvl{level}" if level is not None else name
                break
        parts = []
        if spec:
            parts.append(spec)
        if bearing is not None:
            parts.append(f"{abs(bearing):.0f}deg {'L' if bearing > 0 else 'R'}")
        return " @ ".join(parts) if parts else "locked"

    def door_target_text():
        """Building name when the current leg's target node is a shop door."""
        try:
            node_id = nav.target_for(runner.leg_index)
            if isinstance(node_id, DoorTarget):
                return f"{node_id.building} (extracted world)"
            data = nav.graph_for(runner.leg).nodes[node_id]
        except (IndexError, KeyError):
            return None
        if data.get("type") != "door":
            return None
        building = data.get("building")
        return f"{building} (node {node_id})" if building else f"node {node_id}"

    # The last fishing reading TAKEN, for telemetry. Set by `read_fishing`
    # and cleared once recorded, so a tick that did not look records null --
    # `reading=None` means "I did not look" throughout the fishing machinery
    # and a recorder that repeated the previous value would turn every
    # throttled gap into a confident claim about the pond.
    fishing_reading = None

    def record_this_tick(perceived, directive, started, status) -> None:
        """Additive --record hook: snapshot the tick that just ran."""
        nonlocal fishing_reading
        if recorder is None:
            fishing_reading = None
            return
        recorder.record_tick(
            frame=perceived.frame,
            status=status,
            mission_state=directive.state,
            leg_index=directive.leg_index,
            leg=directive.leg.description,
            fix=perceived.fix,
            position=drive.position,
            heading=drive.heading,
            route_node_ids=(
                drive.route.node_ids if drive.route is not None else None
            ),
            graph_name=directive.leg.graph_name,
            command=drive.command,
            command_unbiased=drive.unbiased_command,
            avoidance=drive.avoidance,
            keys=controller.state,
            cog_inference_ms=cog.inference_ms,
            loop_ms=(time.perf_counter() - started) * 1000.0,
            battle=battle,
            door_guard=door_guard_record(
                drive.door_state,
                shaped=drive.door_shaped,
                masked=drive.door_masked,
            ),
            current_area={
                "graph": runner.current_area.graph_key,
                "name": runner.current_area.name,
                "source": runner.current_area.source,
            },
            coordinate_result=getattr(perceived, "coordinate_result", None),
            fishing=fishing_reading,
        )
        fishing_reading = None

    # ---- task executor: build/run/ack injected tasks (task -> legs) --------
    # The executor sits above the runner: when a task is present at START it
    # translates it into a mission, loads it into the runner, drives it to
    # completion, acks it, and polls the next one. With no task it stays
    # dormant and the runner drives the static --mission exactly as before.
    def ensure_graphs(new_mission) -> None:
        for name in sorted({leg.graph_name for leg in new_mission.legs}):
            nav.ensure_graph(args.graph, name)

    def planner_for(street_key: str):
        if nav.ensure_graph(args.graph, street_key):
            return nav.planners[street_key]
        raise ValueError(f"{street_key} has no hand graph to plan on")

    # ---- INIT survey + the START gate --------------------------------------
    # INIT answers "where am I / how healthy / what gags / what tasks" without
    # moving the toon, and fills the dropdown. It runs on a worker thread
    # (BotInitRunner) because opening the book and reading the End panel takes
    # seconds; the loop keeps ticking and pumping the window meanwhile, and the
    # finished report is applied back here, on the mission thread.
    # NOTE: the per-page book readers that used to live here (_survey_location /
    # _survey_gags / _survey_slots) are gone -- each opened and closed the book
    # on its own, three times per INIT. book_reset.survey_book does the whole
    # walk in one open/close; see start_init_survey below. Laff needs no book,
    # and the progress re-read wants only the tasks page, so those two stay.

    def _survey_laff():
        from ttbot.perception.laff_reader import read_laff

        return read_laff(capture.get_screenshot())

    def _read_task_slots():
        """Book -> ToonTasks page -> SlotReadings (the progress re-read).

        NOT the End key: pressing End was verified live to do nothing in TTR
        (the overlay it was written for is a Realms feature).
        """
        from ttbot.tasks.live_task_reader import read_tasks_via_book

        return read_tasks_via_book(
            capture_fn=capture.get_screenshot,
            frame_size=(capture.w, capture.h),
            offset=(capture.offset_x, capture.offset_y),
            dry_run=args.dry_run,
        )

    def _json_tasks():
        if args.inject_task is None:
            return []
        try:
            from ttbot.tasks.scripted_tasks import ScriptedTaskProvider

            # A SECOND provider, deliberately: this one only lists the file for
            # the picker and must not consume anything the driving provider
            # still owes the runner. Its _reload logs what it found (or why it
            # found nothing), which is the survey's only account of the flag.
            provider = ScriptedTaskProvider(args.inject_task)
            provider._reload()
            tasks = provider.pending()
            if not tasks:
                print(f"init: no injected tasks to offer from "
                      f"{args.inject_task}")
            return tasks
        except Exception as exc:
            print(f"init: could not load injected tasks: {exc!r}")
            return []

    def start_init_survey() -> None:
        """INIT: one trip into the book for location+gags+tasks, plus laff.

        The book is opened ONCE and its tabs walked in strip order (map -> gags
        -> tasks); the three readers used to open and close it separately.
        ``survey_book`` fault-isolates each page, so the shared trip does not
        make one failure cost the others. Laff needs no book at all.
        """
        nonlocal survey_kind
        if window is None or init_runner.busy:
            return
        window.set_busy(True, "surveying: book, laff, gags, tasks...")
        # The click that got us here focused the DASHBOARD; hand focus back
        # before the survey clicks, and give Windows SURVEY_SETTLE to actually
        # do it. Best-effort on both counts -- the first book click would
        # otherwise be swallowed activating the game window.
        _focus_game()
        survey_kind = SURVEY_FULL
        survey: dict = {}

        def run_book():
            from ttbot.recovery.book_reset import survey_book

            survey["book"] = survey_book(
                capture_fn=capture.get_screenshot,
                frame_size=(capture.w, capture.h),
                offset=(capture.offset_x, capture.offset_y),
                dry_run=args.dry_run,
            )
            return survey["book"].location

        # run_init calls location_fn first, so the book pass has already run by
        # the time these read from it; .get keeps them harmless if it raised.
        init_runner.start(
            delay=SURVEY_SETTLE,
            location_fn=run_book,           # performs the single book pass
            laff_fn=_survey_laff,
            gag_fn=lambda: getattr(survey.get("book"), "gags", None),
            slots_fn=lambda: getattr(survey.get("book"), "task_slots", []),
            json_tasks=_json_tasks(),
            graph_path=args.graph,
        )

    def start_task_refresh() -> None:
        """Re-read ONLY the ToonTasks page (the after-a-finished-task refresh).

        A finished task genuinely needs a fresh task LIST -- the NPC replaces
        the card rather than ticking it, so nothing else is honest -- but it
        does not need the other two thirds of INIT. The toon has not moved
        while it was parked, so the map page would report the location the
        runner already has (and, worse, an INIT-sourced area would overwrite a
        zone transition observed during the task). Gag stock is folded in from
        each fight's ``BattleReport`` as it ends. So the map and gag pages cost
        a book trip to learn nothing, on top of the VERIFY read that had just
        finished -- and every second the book covers the F1 panel is a second
        the runner is blind (FM-22).
        """
        nonlocal survey_kind
        if window is None or init_runner.busy:
            return
        window.set_busy(True, "re-reading your tasks...")
        survey_kind = SURVEY_TASKS
        init_runner.start(
            location_fn=None,
            laff_fn=None,
            gag_fn=None,
            slots_fn=_read_task_slots,
            json_tasks=_json_tasks(),
            graph_path=args.graph,
            # No map page was read, so hand over the playground INIT already
            # established: without it the Toon HQ pickup option, which is the
            # ONLY option a toon with an empty task list gets, would come back
            # UNAVAILABLE for want of a graph nobody asked to re-read.
            known_playground_graph=getattr(
                init_report, "playground_graph", None
            ),
            known_playground_name=getattr(init_report, "area_name", None),
        )

    def apply_task_refresh(report) -> None:
        """Land a tasks-only re-read: the picker, and nothing else.

        Deliberately does NOT touch laff, gags or CurrentArea. It read none of
        them -- and CurrentArea in particular has a BETTER source by now (a zone
        transition observed while the task ran), which re-adopting a stale INIT
        reading would quietly overwrite.
        """
        nonlocal init_report
        for err in getattr(report, "errors", None) or []:
            print(f"tasks: {err}")
        if init_report is None:
            init_report = report
        else:
            init_report.slots = report.slots
            init_report.options = report.options
        window.set_options(report.options)
        if auto is not None:
            auto.note_options(report.options, full=False)
        if not report.options:
            window.set_message(
                "no tasks left - visit Toon HQ for another", DASH_WARN
            )
        else:
            window.set_message(
                f"{len(report.options)} task(s) - pick one and press START"
            )

    def _ask_the_book_for_a_way_home(report) -> bool:
        """The INIT survey named nowhere the bot can work from."""
        return _leave_this_zone(
            report.area_name or "nowhere it recognises",
            "init",
            "survey named no graphed playground",
        )

    def _area_contradicts_the_graph() -> str | None:
        """The runner-bound form of :func:`area_contradicts_graph`."""
        try:
            return area_contradicts_graph(
                runner.current_area, runner.leg.graph_name
            )
        except Exception:                     # pragma: no cover - defensive
            return None

    def _check_area_is_workable() -> None:
        """A newly OBSERVED area the run cannot continue from ends the leg.

        The gate for the one thing a completed reset can now say that it could
        not before: WHERE IT LANDED, read off the destination's own map page
        (``BookResetResult.landing``).  Until that read existed, the landing was
        inferred from the pre-teleport reading on the rule "Back to Playground
        goes to the playground of the zone you are in" -- which is exactly the
        rule that fails for a toon that got somewhere unplanned, and a wrong
        belief here is silent: the planner refuses every route, PLAN_FAILED
        fires on every tick, and the recovery chain resets into the same place
        forever.

        Edge-triggered on the area's ``since`` stamp, so an area that stays
        unworkable is one incident and not one per tick.  Only ``SOURCE_RESET``
        is checked: the INIT survey has its own gate on the same budget, and a
        tunnel TRANSITION writes the leg's expectation rather than an
        observation -- there is nothing there to believe.

        **The ASK is retried and only the first one costs budget** (FM-83's
        second half, live 2026-08-07). ``request_reset`` has nobody to re-arm
        it the way a detector's anomaly has ``_defer_retry_at``, so a RESET
        that DEFERS -- and one will, because the identify read has just this
        moment shut the book and the corner icon is mid-animation, 31 ms
        earlier in the recording -- simply vanished, and the run fell back to
        DRIVING against a graph the toon had left. Retrying is not a second
        teleport, so it must not spend a second budget unit; the budget counts
        journeys attempted, and a deferred reset attempted none.
        """
        nonlocal last_area_stamp, area_escape_stamp, area_escape_asked_at
        area = runner.current_area
        if area.source != CurrentArea.SOURCE_RESET:
            return
        stamp = (area.graph_key, area.name, area.since)
        fresh = stamp != last_area_stamp
        last_area_stamp = stamp
        if fresh:
            reset_handler = runner.handlers.get(MissionRunner.RESET)
            result = getattr(reset_handler, "last_result", None)
            if getattr(result, "landing", None) is None and auto is not None:
                # The teleport went through but its landing did not read, so
                # the area above is the old inference and nothing has confirmed
                # it. The survey is the same read one lap later, and it is the
                # only other thing in the run that opens the map page.
                auto.require_full_survey(
                    "the reset could not read where it landed")
        from ttbot.mission import task_missions

        if task_missions.area_is_workable(area.graph_key, args.graph):
            area_escape_stamp = None
            return
        if not fresh:
            # Already asked for this area. Ask again only if the escape never
            # started -- a reset that is running, or any other handler that has
            # the toon, is not something to interrupt.
            if (area_escape_stamp != stamp
                    or runner.state in MissionRunner.HANDLER_STATES
                    or now - area_escape_asked_at < AREA_ESCAPE_RETRY_S):
                return
            print("area: the escape teleport was deferred and never ran - "
                  "asking again")
        area_escape_stamp = stamp
        area_escape_asked_at = now
        _leave_this_zone(
            area.name or "an area it cannot name",
            "area",
            # MUST carry the FM-66 marker: Back to Playground from a zone whose
            # own playground is unusable lands the toon exactly where it
            # already is, so this reset has to take the estate route.
            "the reset landed where there is no graphed playground",
            spend=fresh,
        )

    def _leave_this_zone(where: str, who: str, context: str,
                         *, spend: bool = True) -> bool:
        """The toon is somewhere the run cannot continue from: teleport out.

        A toon in an UNGRAPHED zone is a dead end that no watchdog escapes.
        Every option is unavailable ("current playground is unknown or
        ungraphed"), so `--auto` stands down; nothing drives, so no detector
        fires; and the AFK kick does not help, because logging back in returns
        the toon to the same zone. Live 2026-08-05: the toon ended up in
        **Goofy Speedway** -- ttc has a tunnel to it and it is deliberately not
        graphed -- and every lap from then on read
        ``init: area=unknown`` and parked, for as long as the run was left
        alone.

        The way out was on the page the survey had just read: *Back to
        Playground*, drawn right there next to "You are in: Goofy Speedway".
        So ask for the ordinary book reset and let `auto` re-survey where it
        lands. Bounded per process, because a reset that cannot fix this must
        not become the loop -- and the supervisor's restart is what gives the
        next process a fresh attempt.

        **Two callers, one budget.** The survey is where this was first found;
        the other is a completed RESET whose own landing read named somewhere
        unworkable, which is the same dead end arrived at from the other
        direction -- and it is the one that matters unattended, because a reset
        is what every watchdog escalates into. Sharing ``lost_survey_resets``
        is deliberate: the question ("can this toon still work?") is one
        question however it was asked, and two budgets would let a run
        alternate between them forever.

        Returns True when a reset was asked for (the caller stops there: the
        options it was about to publish are the ones from the wrong zone).
        THE RUN IS NOT ENDED when it returns False -- it stands down loudly,
        because a human or the supervisor's restart is the next honest step.
        """
        nonlocal lost_survey_resets
        if lost_survey_resets >= MAX_LOST_SURVEY_RESETS:
            print(f"{who}: the book still says {where} after "
                  f"{lost_survey_resets} teleports home - a human is needed")
            window.set_message(f"stuck in {where} - no graphed playground",
                               DASH_DANGER)
            if auto is not None:
                # The supervisor's stand-down watchdog matches on `auto:
                # standing down`, and this is exactly the condition it exists
                # for: nothing in the process can drive a toon out of here.
                auto.stand_down(
                    f"{where} is not a place the bot can work from, and "
                    f"{lost_survey_resets} teleports home did not move it")
            return False
        request = getattr(runner, "request_reset", None)
        if not callable(request):
            return False
        if spend:
            lost_survey_resets += 1
        print(f"{who}: the book says {where}, which has no graphed playground "
              f"- teleporting back to a playground "
              f"({lost_survey_resets}/{MAX_LOST_SURVEY_RESETS})")
        window.set_message(f"{where} is not graphed - going home", DASH_WARN)
        try:
            request(context, None)
        except Exception as exc:              # pragma: no cover - defensive
            print(f"{who}: could not ask for the teleport ({exc!r})")
            return False
        if auto is not None:
            # A FULL survey, not a refresh: the question is where the toon now
            # IS, and only the survey reads the "You are in:" box.
            auto.require_full_survey("teleported out of an ungraphed zone")
        return True

    def _watch_a_recovery_that_cannot_start(kind, detail) -> None:
        """One DEFER: is the run only spending laps now?

        ``HandlerResult.DEFER`` is the FSM saying "I could not start and I
        changed nothing", and its commonest cause is the one the user reported
        -- the coordinates are gone AND the game will not serve the Shticker
        book, so the reset that every watchdog escalates into cannot run.  That
        is the right thing to do for a stall that clears; it had no end for one
        that does not, and a run bouncing between DRIVING and RESET once a
        second is not making progress, it is only making console.

        So: park, say why, and stand ``--auto`` down for the supervisor, which
        is the graceful end rather than teleporting a toon nobody can see.
        Deliberately NOT trying to name the cause -- while the corner refuses
        the book the recovery cannot run whatever the cause is, so waiting
        costs nothing that was not already lost and the only question left is
        when to stop.
        """
        if lag is None:
            return
        verdict = lag.deferred(now, kind=kind, detail=detail)
        if not verdict.give_up:
            return
        lag.clear()
        reason = verdict.describe()
        print(f"lag: {reason} -- parking the run")
        emit_event("lag_hold", {"event": "give-up", "kind": kind,
                                "seconds": round(verdict.seconds, 1),
                                "detail": detail})
        pin_moment(f"gave up waiting: {reason}")
        if window is not None:
            window.set_message("game not responding - stopped", DASH_DANGER)
        runner.park()
        if auto is not None:
            # The supervisor's stand-down watchdog matches on `auto: standing
            # down`, and a client that is not serving is exactly the condition
            # a fresh process cannot fix but a restart can.
            auto.stand_down(reason)

    def apply_init_report(report, error) -> None:
        """Land a finished survey on the widgets (mission thread only)."""
        nonlocal init_report
        window.set_busy(False)
        if error is not None or report is None:
            emit_refusal(
                "bot_init", "survey failed", {"error": str(error or "no report")}
            )
            window.set_message(error or "init failed", DASH_WARN)
            # Auto is WAITING on this read; without the failure it would sit on
            # its survey timeout instead of backing off and trying again.
            if auto is not None:
                auto.note_survey_failed(error or "init failed")
            return
        if survey_kind == SURVEY_TASKS:
            apply_task_refresh(report)
            return
        init_report = report
        window.set_options(report.options)
        if auto is not None:
            auto.note_options(report.options, full=True)
        window.set_status(
            runner.status(), laff=report.laff, gags=report.gags,
            laff_floor=args.laff_floor,
        )
        # The book reading is the same ground truth a completed reset uses, so
        # adopt it as CurrentArea: the dashboard graph follows it immediately.
        if report.area_name:
            # area_where carries the sub-location ("... / Playground",
            # "... / Loopy Lane") so the panel says WHERE in the neighbourhood,
            # not just which neighbourhood.
            runner.adopt_area(
                report.area_graph, report.area_where, source="init"
            )
            sync_dashboard_graph()
        else:
            # The book's "You are in:" box REFUSES rather than guessing (a
            # wrong playground teleports a later reset the wrong way), so a
            # survey that read tasks but named nowhere is a refusal, not a
            # crash -- and it is why the run may be unlocalized.
            emit_refusal("book_reset", "location unresolved")
        if not report.playground_graph and _ask_the_book_for_a_way_home(report):
            return
        if not report.options:
            window.set_message("no tasks found - inject one or visit Toon HQ",
                               DASH_WARN)
        else:
            window.set_message(
                f"{len(report.options)} task(s) - pick one and press START"
            )

    def task_finished(task) -> None:
        """A task just finished and the runner is parked: re-read the tasks.

        Called by the executor (``on_finished``). A completed task is not a
        ticked box on the dashboard's list -- especially a visit, where the NPC
        hands over the next stage of the chain and the old card is simply GONE.
        So the honest answer to "did that work?" is to look at the book again.

        The TASKS PAGE, though, not the whole book: see start_task_refresh for
        why the map and gag pages have nothing to add here and why the extra
        seconds of a covered F1 panel are worth avoiding.
        """
        label = summarize_task(task) or "task"
        print(f"executor: {label} finished - re-reading the task list")
        if auto is not None:
            # Drops the remembered list BEFORE the re-read is even asked for:
            # it still names the task that just finished, and offer_plan would
            # happily run it a second time (FM-22's guard is bypassed by an
            # offered plan, by design).
            auto.note_task_finished(task)
        if window is None:
            return
        # The completion check may already have read the page this refresh
        # would go and read again (the folded refresh -- see BookProgressProbe).
        # Applied HERE, after note_task_finished, because note_options must
        # follow the drop of the stale list, never precede it.
        status, folded = progress_probe.take_refresh(task)
        if status == "ready":
            print("tasks: list already read during the completion check "
                  "- no second book trip")
            apply_task_refresh(folded)
            return
        if status == "pending":
            # The verdict beat the parse out of the book; the list lands via
            # the probe's on_refresh the moment the parse finishes.
            window.set_message("task finished - finishing the task-list read...")
            return
        if init_runner.busy:
            # Something else already has the book open; say so rather than
            # leaving the picker quietly showing the task that just finished.
            window.set_message(
                "task finished - press INIT to re-read your tasks", DASH_WARN
            )
            return
        window.set_message("task finished - re-reading your tasks...")
        start_task_refresh()

    def request_start() -> bool:
        """The START button: gate on laff/gags, then load the chosen task.

        Returns whether the toon is now going somewhere (the task, or the
        gag-shop detour on its way to it). The button ignores that; --auto does
        not -- a refused START leaves the bot parked and looking exactly like a
        finished one, and something has to tell the two apart.
        """
        nonlocal restock_trip, last_preflight, force_restock
        preflight = preflight_mod

        # WHERE THE TOON IS DECIDES WHETHER A ROUTE CAN BE PLANNED AT ALL --
        # FM-55's general form, named by the user 2026-08-04.
        #
        # `task_missions.build_task_mission` keys its approach legs off
        # `current_graph` (already there / walk out of the playground / walk
        # off the wrong street first), so planning from an UNKNOWN or UNGRAPHED
        # area routes against whatever graph the mission happens to name and
        # the follower drives a phantom route through somewhere it has no graph
        # for. Live that walked the toon through its own estate house into the
        # jellybean bank, whose dialog covers the F1 panel, so COORDS_LOST
        # escalated into a reset that -- fired from "a playground" -- detoured
        # through Go Home and put it back at the estate. The loop closed.
        #
        # The bot announced the whole thing on its first line and started a
        # mission anyway:
        #
        #     init: area=unknown laff=unknown gags=T3:? S3:5 tasks=4
        #     executor: starting task FISH -- Toontown Central: fishing ...
        #
        # A reset is the one thing that both MOVES the toon somewhere graphed
        # and READS where that is, so it is what an unknown area buys. This is
        # a REFUSAL, not a wait: --auto counts it as a failed attempt, so a
        # reset chain that cannot establish an area parks after `repeat_limit`
        # rather than looping. `last_preflight` is cleared because the gate
        # below never ran -- a stale verdict here would let a minutes-old
        # `needs_laff` turn this into an unbounded wait.
        #
        # **THE QUESTION IS ``area_is_workable``, NOT "is there a graph"**, and
        # the two stopped being the same thing when twenty-four zones became
        # drivable on the extracted world alone (docs/CROSS_TOONTOWN.md §4).
        # ``CurrentArea.graphed`` is a graphs.json test by history, and asking
        # it in Donald's Dock -- a playground with a region, a name, a routable
        # gag shop and no graphs.json entry -- refuses a START the run can
        # perfectly well plan. Live 2026-08-09
        # (recordings/20260809-114724-flight) that was eleven refusals between
        # +156 s and +211 s with the toon standing in a playground it went on
        # to drive for 350 s. ``area_is_workable`` is where that answer lives
        # for every caller (the loop's own workable-area gate, the reset
        # landing, ``book_reset``'s ``_available_graphs``), and it is also
        # STRICTER than the old test where it matters: a Cog HQ courtyard has a
        # key and no way out, and used to pass here.
        from ttbot.mission import task_missions as _tm_gate
        if not _tm_gate.area_is_workable(
            runner.current_area.graph_key, args.graph
        ):
            last_preflight = None
            where = runner.current_area.name or "unknown"
            why = f"the toon is in no area the run can route in ({where})"
            print(f"preflight REFUSE: {why} -- resetting before planning")
            if window is not None:
                window.set_message(f"cannot start: {why}; resetting",
                                   DASH_WARN)
            runner.request_reset(f"START refused: {why}")
            return False

        option = window.selected_option() if window is not None else None
        # The FRESHEST laff, not INIT's. Over an unattended run of a dozen
        # tasks the survey's reading is minutes and several fights old, and
        # this is the gate that decides whether a battered toon starts another
        # one; the watchdog's per-second read is already right here.
        laff = live_laff()
        gags = getattr(init_report, "gags", None)
        result = preflight.evaluate(
            option=option,
            laff=laff,
            gags=gags,
            laff_floor=args.laff_floor,
            require_gags=not args.no_gag_check,
            force_gags=force_restock,
        )
        # The verdict, not just the yes/no: --auto has to tell a task it can
        # never run from a toon that is merely not healed yet (see auto_tick).
        last_preflight = result
        for warning in result.warnings:
            print(f"preflight: {warning}")
        # Always log the verdict WITH what it was decided on: "START ignored my
        # low gags" is otherwise indistinguishable from "the gate was off" or
        # "the stock the gate saw was not the stock on the panel".
        print(
            f"preflight {result.verdict}: {result.reason} "
            f"(laff={result.laff}, gags={result.gag_summary or 'unknown'}, "
            f"gag check {'off' if args.no_gag_check else 'on'}"
            f"{', restock forced' if force_restock else ''})"
        )
        if not result.may_start:
            if result.needs_laff:
                # Not a refusal to make a fuss about: the toon heals and the
                # start comes back on its own (--auto retries; a user can watch
                # the Laff row climb).
                window.set_message(f"waiting: {result.reason}", DASH_WARN)
            else:
                window.set_message(f"cannot start: {result.reason}", DASH_DANGER)
            return False
        if result.needs_gags:
            # The gag shop is in the PLAYGROUND; CurrentArea may well be a
            # street the toon is standing on, so map it back to its playground
            # before looking for the door.
            from ttbot.mission import task_missions
            plan = preflight.plan_gag_shop(
                task_missions._playground_of(runner.current_area.graph_key),
                args.graph,
            )
            if not plan.available:
                window.set_message(
                    f"gags low and no shop to route to: {plan.reason}",
                    DASH_DANGER,
                )
                print(f"preflight: gag shop unavailable - {plan.reason}")
                return False
            restock_trip = preflight.RestockTrip(option, plan, camera=args.tab)
            window.set_message(f"restocking first: {result.reason}", DASH_WARN)
            print(f"preflight: gag shop detour - {result.reason}")
            _focus_game()
            if load_option_mission(option, gag_shop=plan):
                # Spent HERE and not at the top of the gate: a --restock-gags
                # start that could not route to a shop returned above with the
                # trip never made, and disarming there would eat the one thing
                # the flag was asked for.
                force_restock = False
                return True
            # The detour is the only thing that would have driven the toon, so
            # a detour that will not route leaves nothing running -- and the
            # trip must not outlive it, or the loop watches for a shop the bot
            # never set off for.
            restock_trip = None
            return False
        window.set_message(f"running: {getattr(option, 'label', '')}")
        _focus_game()
        return load_option_mission(option)

    def _focus_game() -> None:
        """Hand focus back to Toontown before any key is pressed."""
        if not capture.focus():
            print("WARNING: could not focus Toontown; click the game window")
            window.set_message("click the Toontown window to give it focus",
                               DASH_WARN)

    def load_option_mission(option, gag_shop=None) -> bool:
        """Turn the chosen dropdown option into a mission and start driving.

        Returns whether the runner is now driving it; see request_start for
        who reads that and why."""
        from ttbot.mission import task_missions
        destination = getattr(option, "destination", None)
        if gag_shop is not None:
            # The restock detour: drive to the SHOP door, not to the task. The
            # loop's restock_trip watcher re-calls this without gag_shop once
            # the toon is back outside AND a fresh gag read agrees; the task
            # runs then.
            from ttbot.tasks import task_resolver
            destination = task_resolver.ResolvedDestination(
                resolvable=True,
                target_kind=task_resolver.DOOR,
                street=gag_shop.graph_key,
                street_name=area_display_name(gag_shop.graph_key),
                door_node=gag_shop.door_node,
                # None for a graphed playground, where the node is the target.
                # A shop in one of the five hoods graphs.json has no entry for
                # has only this, exactly as an ungraphed task door does.
                door_point=gag_shop.door_point,
                building=gag_shop.building,
            )
        if destination is None:
            return False
        try:
            # CurrentArea is the ground truth for where the toon is standing
            # (seeded by the INIT book read, then by every zone transition), so
            # it -- not a guess -- decides the approach legs: already there,
            # walk out of the playground, or walk off the street the toon is on
            # and back through the playground.
            plan = task_missions.build_task_mission(
                destination, current_graph=runner.current_area.graph_key
            )
        except Exception as exc:
            window.set_message(f"could not plan: {exc}", DASH_DANGER)
            print(f"start: could not build a mission - {exc!r}")
            return False
        # Everything the plan needs -- graphs, planners, resolved target nodes
        # -- is loaded and validated inside apply_mission BEFORE the runner is
        # swapped, so a bad plan refuses here instead of half-applying. Both
        # halves used to fail after the swap: an unroutable street died on the
        # NEXT leg with a bare KeyError, and an unknown tunnel label left the
        # loop driving new legs against stale targets (a Silly Street task
        # walked the toon to Loopy Lane rather than saying it could not go).
        previous_task = runner.current_task
        runner.current_task = getattr(option, "task", None)
        try:
            apply_mission(plan.mission)
        except Exception as exc:
            runner.current_task = previous_task
            window.set_message(f"cannot route: {exc}", DASH_DANGER)
            print(f"start: cannot route - {exc}")
            return False
        # Hand the built plan to the executor rather than letting it re-resolve
        # the same task on its next pre_update. The gag-shop detour is NOT a
        # task, so it stays outside the executor's bookkeeping -- and the
        # executor must be HELD for it, or it resolves the still-queued
        # current_task and loads the task's mission over the detour on the very
        # next tick (the "START ignored the low gags" report, 2026-07-27).
        if executor is not None:
            if gag_shop is None:
                executor.release()
                # The destination goes with it: the Toon HQ pickup option
                # carries no task, so it is the only thing a post-reset
                # re-plan can be built from (FM-65).
                executor.offer_plan(
                    getattr(option, "task", None), plan, destination
                )
            else:
                executor.hold("gag-shop detour")
        runner.start()
        print(f"start: {plan.describe}")
        return True

    def apply_mission(new_mission) -> None:
        """Swap the runner onto a new (task-built) mission and rebuild the
        loop's per-mission state (graphs, resolved targets, visualizer graph,
        and the DrivingState's route)."""
        nonlocal printed_leg
        # Resolve EVERYTHING before the runner is touched. load_mission is the
        # point of no return: once it has swapped missions, a target that fails
        # to resolve (an unknown tunnel label, say) leaves the loop driving the
        # NEW legs against the OLD `targets` -- which is how a Silly Street task
        # silently walked the toon to Loopy Lane instead of refusing.
        ensure_graphs(new_mission)
        new_targets = nav.resolve_targets(new_mission)
        runner.load_mission(new_mission)
        nav.targets = new_targets
        nonlocal displayed_area_key
        if visualizer is not None:
            visualizer.graph = nav.graph_for(new_mission.legs[0])
            visualizer.refresh(recalculate_viewport=True)
            # load_mission re-seeded CurrentArea to the new leg 0; keep the
            # dashboard-follow tracker in step so it doesn't re-switch.
            displayed_area_key = new_mission.legs[0].graph_name
        drive.invalidate_route()
        drive.avoidance = None
        printed_leg = -1
        print(f"Executor loaded mission {new_mission.name}: "
              f"{len(new_mission.legs)} legs.")

    def load_shop_mission(shop_plan) -> bool:
        """Drive to the gag shop's door WITHOUT touching the task bookkeeping.

        The mid-run twin of ``load_option_mission(option, gag_shop=...)``:
        that path re-stamps ``runner.current_task`` from the option, which the
        mid-run detour must not do -- the task is still live on the (held)
        executor and the runner's slot is what the dashboard and a later
        re-START read. Routes from CurrentArea exactly as every mission does.
        """
        from ttbot.mission import task_missions
        from ttbot.tasks import task_resolver
        destination = task_resolver.ResolvedDestination(
            resolvable=True,
            target_kind=task_resolver.DOOR,
            street=shop_plan.graph_key,
            street_name=area_display_name(shop_plan.graph_key),
            door_node=shop_plan.door_node,
            door_point=shop_plan.door_point,
            building=shop_plan.building,
        )
        try:
            plan = task_missions.build_task_mission(
                destination, current_graph=runner.current_area.graph_key
            )
            apply_mission(plan.mission)
        except Exception as exc:
            print(f"gag shop: could not route to the shop - {exc!r}")
            return False
        # load_mission re-enters ACQUIRING itself; start() covers the parked
        # (IDLE) case and is a no-op otherwise.
        runner.start()
        return True

    def maybe_start_midrun_restock(state: str) -> bool:
        """Mid-run START gate: a fight just spent the last attack gags -> shop.

        The preflight gate only runs at START, so a hunt that emptied the bag
        three fights in used to keep hunting -- every next fight unwinnable,
        fled, reset, resumed, still gagless (the live "never goes to the gag
        shop mid-run" report, 2026-08-03). This applies the SAME sufficiency
        rule to the stock each battle folds back in, and answers it with the
        same detour START would have planned: suspend the executor
        (hold + the post_update gate), drive to the shop, work the counter,
        and resume the task via resume_from_detour with the tally preserved.

        Fires only on a plain driving tick of an actively hunting executor --
        never during VERIFY/INSIDE, a recovery, a return leg (the toon's only
        business is leaving the street), or while another trip exists.
        ``midrun_restock_denied`` stops an unroutable shop from being retried
        every tick; it re-arms whenever a battle folds fresh stock in.

        Returns True when a trip was started -- the caller must ``continue``
        the tick: a mission swap invalidates everything the already-computed
        directive says about legs and targets.
        """
        nonlocal restock_trip, midrun_restock_denied
        if restock_trip is not None or midrun_restock_denied:
            return False
        if args.no_gag_check or executor is None:
            return False
        if not (executor.active and not executor.held
                and executor.phase == executor.RUN):
            return False
        if state not in (MissionRunner.ACQUIRING, MissionRunner.DRIVING):
            return False
        if getattr(runner.leg, "teleport_to", None) is not None:
            return False
        gags = getattr(init_report, "gags", None)
        if gags is None or getattr(gags, "sufficient", True):
            return False
        from ttbot.mission import task_missions
        plan = preflight_mod.plan_gag_shop(
            task_missions._playground_of(runner.current_area.graph_key),
            args.graph,
        )
        summary = getattr(gags, "describe", lambda: "unknown")()
        if not plan.available:
            midrun_restock_denied = True
            print(f"gag shop: gags are spent mid-run ({summary}) but no shop "
                  f"can be routed - {plan.reason}")
            if window is not None:
                window.set_message(
                    f"gags spent ({summary}) and no shop to route to",
                    DASH_DANGER,
                )
            return False
        executor.hold("gag-shop detour (mid-run)")
        if not load_shop_mission(plan):
            executor.release()
            midrun_restock_denied = True
            return False
        restock_trip = preflight_mod.RestockTrip(
            None, plan, resume_task=True, camera=args.tab
        )
        print(f"gag shop: attack gags spent mid-run ({summary}) - "
              "restocking before the next fight")
        if window is not None:
            window.set_message(
                f"gags spent ({summary}) - restocking first", DASH_WARN
            )
        return True

    def sync_dashboard_graph() -> None:
        """Point the dashboard at the graph for the ground-truth CurrentArea.

        Follows ``runner.current_area`` (where the toon IS) rather than the
        active leg's graph, lazy-loading the graph if the task/reset moved into
        one not yet loaded (the planner_for/ensure_graphs pattern). When the
        area is ungraphed/unknown the display is left as-is -- the status panel
        surfaces the "(ungraphed)" cue instead of switching to a wrong graph.
        """
        nonlocal displayed_area_key
        if visualizer is None:
            return
        key = dashboard_graph_key(runner.current_area, displayed_area_key)
        if key is None or key == displayed_area_key:
            return
        if key not in nav.graphs:
            try:
                # False here is an EXTRACTED zone with no hand graph, which is
                # a perfectly good thing to display: the map column draws the
                # region and ignores the graph whenever `render` is handed one
                # (dashboard's "The map column"), so an empty graph shows the
                # right picture rather than no picture.
                nav.ensure_graph(args.graph, key)
            except (KeyError, ValueError, OSError) as exc:
                # Area names a graph we cannot load: keep the current display.
                print(f"dashboard: cannot load area graph {key!r}: {exc!r}")
                return
        visualizer.graph = nav.graphs.get(key, _EMPTY_GRAPH)
        visualizer.refresh(recalculate_viewport=True)
        displayed_area_key = key

    # ---- the gag re-read that ends a restock trip ---------------------------
    def _read_gag_stock():
        """Book -> GAG tab -> counts -> close.  Runs on the worker thread."""
        from ttbot.perception import gag_reader
        return gag_reader.read_gag_stock(
            capture_fn=capture.get_screenshot,
            frame_size=(capture.w, capture.h),
            offset=(capture.offset_x, capture.offset_y),
            dry_run=args.dry_run,
        )

    def _start_gag_reread() -> bool:
        """Kick the gag page read off the mission thread (the FM-12 rule).

        Seconds of clicking and OCR inline would freeze the loop and the window,
        so it goes to a worker exactly like INIT's survey; the loop keeps
        ticking and pumping while the book is open.
        """
        return bool(
            gag_reread.start(
                location_fn=None,
                laff_fn=None,
                gag_fn=_read_gag_stock,
                slots_fn=None,
                graph_path=args.graph,
                log=lambda *a, **k: None,
            )
        )

    # ---- live dashboard readouts -------------------------------------------
    # The dial read for a bot that is standing still. THREE things read laff and
    # they take turns: the LOW_LAFF watchdog (DRIVING ticks only), the
    # RECOVER_LAFF handler (while healing) and this one (parked in IDLE). The
    # watchdog stops the moment the bot stops driving, so a toon parked at 4
    # laff healing back up was judged forever on the reading that parked it --
    # which in --auto is the difference between resuming by itself and standing
    # in the playground until a human presses START.
    idle_laff = laff_recovery.LaffWatch()

    def live_laff():
        """Freshest laff: whichever reader last got a number, else INIT's.

        NEWEST wins, not first-in-a-list: see ``idle_laff`` above for why the
        watchdog's reading cannot simply be preferred.
        """
        best = None
        best_at = None
        sources = (
            *runner.detectors,
            *runner.handlers.values(),
            idle_laff,
        )
        for source in sources:
            reading = getattr(source, "last_reading", None)
            if reading is None or getattr(reading, "current", None) is None:
                continue
            at = getattr(source, "last_reading_at", None)
            if best is None or (
                at is not None and (best_at is None or at > best_at)
            ):
                best, best_at = reading, at
        if best is not None:
            return best
        return getattr(init_report, "laff", None)

    def current_progress():
        """N/M for the dashboard: the book's word when it has given one.

        Until it has (and always, for an injected task the book knows nothing
        about) this is the executor's own running count, so the row still moves
        during a hunt instead of sitting at whatever INIT read.
        """
        if task_progress is not None:
            return task_progress
        if executor is not None and executor.active and executor.required:
            return (executor.defeats, executor.required)
        option = window.selected_option() if window is not None else None
        return getattr(option, "progress", None)

    def _set_task_progress(progress) -> None:
        nonlocal task_progress
        task_progress = progress

    # Written by the verify read's WORKER thread the moment the tasks page is
    # captured (before its OCR parse), read by BookProgressProbe.pump on the
    # mission thread: the poster-colour census that answers "did my only task
    # finish?" without waiting for -- or needing -- the parse. Plain dict
    # writes; the GIL makes the two flags safe enough for a one-way signal.
    verify_quick = {"armed": False, "complete": False}

    def _note_verify_posters(complete_posters: int, active_posters: int) -> None:
        verify_quick["complete"] = complete_posters > 0 and active_posters == 0
        verify_quick["armed"] = True

    def _read_task_slots_verify():
        """The verify read: the same book trip, plus the poster census."""
        from ttbot.tasks.live_task_reader import read_tasks_via_book_ex

        return read_tasks_via_book_ex(
            capture_fn=capture.get_screenshot,
            frame_size=(capture.w, capture.h),
            offset=(capture.offset_x, capture.offset_y),
            dry_run=args.dry_run,
            quick_probe=_note_verify_posters,
        ).slots

    def _start_task_page_read() -> bool:
        """Kick the ToonTasks read onto the INIT worker thread."""
        if runner.state == MissionRunner.BATTLE:
            return False
        verify_quick["armed"] = False
        verify_quick["complete"] = False
        return bool(
            progress_reader.start(
                slots_fn=_read_task_slots_verify,
                location_fn=None,
                laff_fn=None,
                gag_fn=None,
                graph_path=args.graph,
                # The verify read's report can double as the after-completion
                # task-list refresh (BookProgressProbe.take_refresh), and that
                # refresh reads no map page -- so hand over the playground INIT
                # established, exactly as start_task_refresh does, or the Toon
                # HQ pickup option resolves against no graph.
                known_playground_graph=getattr(
                    init_report, "playground_graph", None
                ),
                known_playground_name=getattr(init_report, "area_name", None),
                log=lambda *a, **k: None,
            )
        )

    def _task_is_in_the_book(task) -> bool:
        """Can this task be verified against the book at all?

        No for an INJECTED task: it exists only in the JSON, so the ToonTasks
        page has no card for it and a read could only match some unrelated real
        task -- worse than useless, since that card's count would then override
        the run. The executor's own tally is the best truth an injected task
        has. No in a dry run either, where the book reader never clicks
        anything and could only ever come back empty.

        Provenance comes from the dropdown option that START ran (its ``task``
        is the very object the executor now holds). With no dashboard, or for a
        task the executor pulled from the provider itself, the only provider
        that ever hands one over is the injected JSON.
        """
        if args.dry_run or getattr(task, "kind", None) is None:
            return False
        option = window.selected_option() if window is not None else None
        if option is not None and getattr(option, "task", None) is task:
            return getattr(option, "source", None) != SOURCE_JSON
        return args.inject_task is None

    def _apply_folded_refresh(report) -> None:
        """The verify read's parse landed after the ack: it IS the refresh."""
        print("tasks: list came back with the completion check "
              "- no second book trip")
        apply_task_refresh(report)

    def _folded_refresh_failed() -> None:
        """The poster colours said complete but the parse died: read afresh."""
        print("tasks: the folded task-list read failed - re-reading")
        if window is not None:
            window.set_message("task finished - re-reading your tasks...")
        start_task_refresh()

    progress_probe = BookProgressProbe(
        progress_reader,
        start_read=_start_task_page_read,
        on_progress=_set_task_progress,
        verifiable=_task_is_in_the_book,
        quick_state=verify_quick,
        on_refresh=_apply_folded_refresh,
        on_refresh_failed=_folded_refresh_failed,
    )

    def render_tick(base_status: str, leg, task_phase) -> None:
        """Shared per-tick dashboard render + telemetry + frame pacing.

        Called for both normal driving ticks and executor-handled ticks (the
        visit-exit phase), so the dashboard keeps updating while the executor
        owns steering."""
        nonlocal view_status, last_report
        view_status = (
            f"LEG {directive.leg_index + 1}/{len(runner.mission.legs)} "
            f"{leg.description} | {base_status}"
        )
        if (
            drive.command is not None
            and drive.position is not None
            and drive.heading is not None
            and now - last_report >= 0.25
        ):
            cog_report = ""
            if drive.avoidance is not None:
                cog_report = (
                    f" threat={drive.avoidance.total_threat:.2f} "
                    f"bias={drive.avoidance.heading_bias:+.1f}"
                )
                if not drive.avoidance.forward_allowed:
                    cog_report += " FWD-BLOCKED"
            print(
                f"[{directive.leg_index + 1}/{len(runner.mission.legs)} "
                f"{directive.status}] "
                f"pos=({drive.position[0]:.1f}, {drive.position[1]:.1f}) "
                f"heading={drive.heading:.1f} "
                f"error={drive.command.heading_error:+.1f} "
                f"remaining={drive.command.distance_to_target:.1f}{cog_report}"
            )
            last_report = now
        nonlocal dash_ms, tick_ms, perf_at, perf_ticks, perf_tick_ms, perf_dash_ms
        nonlocal status_at, perf_paint_ms, perf_pump_ms, perf_render_ms
        nonlocal perf_locked, perf_reckoned, perf_age_ms, perf_age_n
        nonlocal perf_worst_ms, perf_teleports
        dash_started = time.perf_counter()
        # The bot half of the tick: perception, planning, keys. Reported
        # separately from the dashboard half because they are starved by
        # completely different things.
        bot_ms = (dash_started - started) * 1000.0
        # Only BUILD the dashboard image on a tick the window will actually
        # accept one. set_image has always been rate-limited to image_fps, but
        # the render above it -- graph redraw, coordinate crop, cog view, panels
        # -- ran every single tick and was then thrown away on the ticks the
        # blit skipped. The widgets still refresh every tick (set_status/pump).
        if visualizer is not None and window is not None and window.image_due():
            # Report the PREVIOUS tick's whole-tick cost, not this tick's bot
            # half: measuring up to here and calling it "loop" hid the entire
            # dashboard render (the expensive half) from the number meant to
            # expose it -- which is why the loop looked like a comfortable 20 ms
            # while the toon was actually ticking far slower than that.
            loop_ms = tick_ms if tick_ms else bot_ms
            if cog.mode == "OFF" or leg.avoidance:
                cog_mode = cog.mode
            else:
                cog_mode = f"{cog.mode} (OFF THIS LEG)"
            battle_handler_obj = runner.handlers.get(MissionRunner.BATTLE)
            battle_active = directive.state == MissionRunner.BATTLE or battle
            # Model nav has no Route to shade; it hands the visualizer the
            # walkable region instead, plus the line the field would walk from
            # where the toon actually is.  The trace is recomputed only every
            # few ticks -- it is ~120 field queries, cheap but not free, and
            # it moves slowly.
            nav_region = None
            field_route = None
            if isinstance(drive.follower, FieldFollower):
                nav_region = drive.follower.region
                if drive.position is not None:
                    field_route = _field_route_preview(drive)
            image = visualizer.render(
                route=drive.route,
                region=nav_region,
                field_route=field_route,
                position=drive.position,
                game_heading=drive.heading,
                command=drive.command,
                status=view_status,
                coordinate_frame=perceived.coordinate_frame,
                coordinate_result=perceived.coordinate_result,
                raw_coordinate=perceived.fix.raw,
                smoothed_coordinate=drive.smoothed_coordinate,
                key_state=controller.state,
                loop_ms=loop_ms,
                cog_frame=drive.cog_view_frame,
                cog_state=drive.avoidance,
                cog_inference_ms=cog.inference_ms,
                cog_mode=cog_mode,
                cog_sightings=cog.recent_cogs,
                cog_classify_ms=cog.identity_log.last_classify_ms,
                cog_classify_count=cog.identity_log.last_classify_count,
                cog_classify_enabled=cog.classify,
                # bot_status=None on purpose: the status overlay used to be
                # drawn ON TOP of the graph column. Every field it carried now
                # lives in the Tk side panel, so the graph is never covered.
                bot_status=None,
                homing_text=homing_text_from(drive.avoidance),
                door_target=door_target_text(),
                task_phase=task_phase,
                battle_active=battle_active,
                battle_summary=getattr(
                    battle_handler_obj, "last_battle_summary", None
                ),
                battle_debug=getattr(
                    battle_handler_obj, "debug_state", None
                ),
                battle_dry_run=args.dry_run or not args.battle_live,
            )
            rendered_at = time.perf_counter()
            perf_render_ms += (rendered_at - dash_started) * 1000.0
            window.set_image(image)
        blit_at = time.perf_counter()
        if window is not None:
            # pump() -- which is what keeps the Start/Stop button responsive --
            # runs every tick. The status ROWS do not need to: each _set_row is
            # a Tk round-trip and there are six of them plus a status() build,
            # for text no human can read at 30 Hz.
            if now - status_at >= STATUS_REFRESH_S:
                status_at = now
                window.set_status(
                    runner.status(),
                    laff=live_laff(),
                    gags=getattr(init_report, "gags", None),
                    progress=current_progress(),
                    phase=task_phase or directive.status,
                    laff_floor=args.laff_floor,
                )
            status_at_ms = time.perf_counter()
            window.pump()
            perf_pump_ms += (time.perf_counter() - status_at_ms) * 1000.0
        perf_paint_ms += (blit_at - dash_started) * 1000.0
        dash_ms = (time.perf_counter() - dash_started) * 1000.0
        record_this_tick(perceived, directive, started, view_status)
        elapsed = time.perf_counter() - started
        tick_ms = elapsed * 1000.0
        # Rolling perf line: how long a whole tick really takes, and which half
        # is eating it. Without this the only loop number on screen excluded the
        # dashboard entirely, so "the bot feels slower since Tk" had no evidence
        # either way. Printed every PERF_REPORT_S so it never floods the log.
        perf_ticks += 1
        perf_tick_ms += tick_ms
        perf_dash_ms += dash_ms
        if tick_ms > perf_worst_ms:
            perf_worst_ms = tick_ms
        # Frame age: how stale the pixels this tick acted on were. The loop
        # rate cannot show this -- a solid 30 fps loop reading 40 ms old frames
        # steers like a laggy one -- so it is reported alongside.
        age = capture.frame_age_ms() if hasattr(capture, "frame_age_ms") else None
        if age is not None:
            perf_age_ms += age
            perf_age_n += 1
        # Coordinate-lock rate over the window. Any change that speeds the loop
        # up by capturing sooner (--f1-settle) trades against this, so the two
        # numbers have to be read together: fps alone cannot tell you whether
        # the toon still knows where it is.
        # ``real_ready`` on purpose: this number exists to expose OCR
        # degradation, and dead reckoning's whole job is to make degradation
        # invisible everywhere else. Counting a bridged tick as locked would
        # blind the one metric that can tell you the panel is being missed;
        # ``reckon`` beside it says how much of the run was the bridge.
        if perceived.fix.real_ready:
            perf_locked += 1
        if perceived.fix.dead_reckoned:
            perf_reckoned += 1
        if perceived.fix.teleported:
            perf_teleports += 1
        if perf_at is None:
            perf_at = now
        elif now - perf_at >= PERF_REPORT_S:
            span = now - perf_at
            print(
                f"perf: {perf_ticks / span:.1f} fps (cap {args.fps:.0f}) | "
                f"tick {perf_tick_ms / perf_ticks:.1f} ms "
                f"(worst {perf_worst_ms:.0f}) "
                f"= bot {(perf_tick_ms - perf_dash_ms) / perf_ticks:.1f} "
                f"+ dashboard {perf_dash_ms / perf_ticks:.1f} "
                f"(render {perf_render_ms / perf_ticks:.1f} "
                f"blit {(perf_paint_ms - perf_render_ms) / perf_ticks:.1f} "
                f"pump {perf_pump_ms / perf_ticks:.1f}) | "
                f"yolo {cog.inference_ms or 0.0:.1f} ms | "
                f"frame age "
                + (f"{perf_age_ms / perf_age_n:.1f} ms" if perf_age_n else "—")
                + f" | coord-lock {100.0 * perf_locked / perf_ticks:.0f}%"
                + f" (reckon {100.0 * perf_reckoned / perf_ticks:.0f}%)"
                + (f" | teleports {perf_teleports}" if perf_teleports else "")
            )
            perf_at = now
            perf_ticks = 0
            perf_tick_ms = perf_dash_ms = 0.0
            perf_paint_ms = perf_pump_ms = perf_render_ms = 0.0
            perf_locked = 0
            perf_reckoned = 0
            perf_teleports = 0
            perf_age_ms = 0.0
            perf_age_n = 0
            perf_worst_ms = 0.0
        if elapsed < frame_period:
            time.sleep(frame_period - elapsed)

    # ---- the NPC's own screens, indoors ---------------------------------
    # Reading them replaced the coordinate-panel occlusion trick, which was
    # only ever true of the gag shop: the task panel misses the readout's ROI
    # entirely and a speech balloon does not cover it at all, so a VISIT or a
    # DELIVER produced no signal and the bot waited at the NPC forever. See
    # `npc_interaction` and `indoor_ui.detect_dialogue`.
    #
    # The order comes from the gag stock the preflight gate last read -- which
    # a fight updates (`init_report.gags` is written from every BattleReport),
    # so the counter is topped up against post-fight reality and not against a
    # book survey the fight invalidated.
    from ttbot.indoor import indoor_ui_actions as indoor_ui_actions_mod
    npc_ui_dry_run = args.dry_run or not args.npc_live
    npc_ui = indoor_ui_actions_mod.NpcUiSession(
        indoor_ui_actions_mod.IndoorUiActions(
            capture_fn=capture.get_screenshot,
            offset=(capture.offset_x, capture.offset_y),
            dry_run=npc_ui_dry_run,
        ),
        order_fn=lambda: indoor_ui_actions_mod.restock_order(
            getattr(init_report, "gags", None)
        ),
        choose_predicate=lambda offer: _task_card_is_routable(
            offer, args.graph
        ),
    )
    if npc_ui_dry_run and not args.dry_run:
        print("!! NPC screen clicks are DRY-RUN (--no-npc-live): the bot will "
              "read the balloons, cards and counter and log what it would "
              "click. Walk the toon out yourself to end a visit.")

    # ---- the fishing UI, on a dock --------------------------------------
    # Built LAZILY, and for two independent reasons. `fishing_vision` imports
    # cv2 and walks the pond, which costs nothing to defer and is only ever
    # wanted by a fishing task; and an install that does not have the module at
    # all must still run every other kind of task rather than failing at
    # import. So the first fishing tick builds it, a failure is reported once,
    # and the executor's FISHING phase sees the same "no reader wired" it would
    # see from --no-fishing-live's absence of one.
    from ttbot.fishing import fishing_session as fishing_session_mod
    fishing_built: dict = {}

    def fishing_ui():
        if "session" not in fishing_built:
            try:
                from ttbot.fishing import fishing_actions
                from ttbot.fishing import fishing_vision
            except Exception as exc:
                print(f"!! fishing is unavailable ({exc!r}) -- a fishing task "
                      "will escalate rather than stand on the dock")
                fishing_built["session"] = None
            else:
                dry = args.dry_run or not args.fishing_live
                if args.fishing_drag_gain is not None:
                    from ttbot.fishing import fishing_aim
                    gain = fishing_aim.set_drag_gain(args.fishing_drag_gain)
                    print(f"fishing: drag gain {gain} "
                          f"(default {fishing_aim.DEFAULT_DRAG_GAIN})")
                fishing_built["session"] = fishing_actions.FishingUiSession(
                    fishing_actions.FishingActions(
                        offset=(capture.offset_x, capture.offset_y),
                        dry_run=dry,
                    ),
                    vision=fishing_vision,
                )
                if dry and not args.dry_run:
                    print("!! Fishing gestures are DRY-RUN "
                          "(--no-fishing-live): every cast, catch card and "
                          "Sell All is logged, not made.")
        return fishing_built["session"]

    def read_fishing():
        """The loop's throttled look at the fishing UI, for the executor.

        Takes no argument and reads the frame the tick already captured: the
        executor asks only while parked on the dock or at the fisherman, so
        there is nothing else this could reasonably mean.

        The reading is also STASHED for telemetry. It is recorded where it was
        taken rather than re-derived later because the recorder keeps about one
        frame a second and the small-glyph readers (the bucket plaque, the jar)
        do not survive the JPEG -- measured 2026-08-04, `read_bucket` returns
        None on a recording frame and (3, 20) on a lossless capture of the same
        UI. So a reading not written down here cannot be recovered at all.
        """
        nonlocal fishing_reading
        session = fishing_ui()
        reading = None if session is None else session.read(perceived.frame)
        if reading is not None:
            fishing_reading = reading
        return reading

    # ALWAYS built, not just for --inject-task. The executor is what turns a
    # terminal runner state into "park in IDLE and say why"; without it DONE and
    # FAILED break the live loop and the process exits -- so a task started from
    # the dashboard used to take the whole bot down with it the moment a battle
    # escalated or a visit finished. With no task in flight it stays dormant
    # (active=False) and every tick passes straight through, exactly as the
    # plain --mission CLI runs behave today.
    def _wrong_door_interiors(street: str | None) -> dict:
        """Which interiors a door on ``street`` could have led to.

        Deliberately the UNNAMED pool -- ``interior_candidates`` with no door
        node -- because a wrong door is by definition not the one the mission
        was aiming at, so there is no node to resolve and nothing has named
        the layout. That is exactly the set ``indoor_visit.match_interior``
        was built to choose between, off the spawn pose.
        """
        if not street:
            return {}
        from ttbot.navigation import graph_io as _graph_io
        try:
            return _graph_io.interior_candidates(Path(args.graph), street, None)
        except Exception as exc:              # pragma: no cover - defensive
            print(f"wrong door: cannot list interiors ({exc!r})")
            return {}

    def _door_check(position, target_point):
        """Did the toon cross at a door the task did not name?

        THE TABLE IS THE EXTRACTED WORLD, never the hand graph. The zone is
        the one the runner is standing in -- the question is only ever asked
        one tick after a door leg finished, so that is the street the door is
        on -- and an unextracted zone yields an empty table, i.e. no opinion.
        """
        from ttbot.mission import task_missions
        from ttbot.tasks import task_resolver

        zone = runner.current_area.graph_key or runner.leg.graph_name
        if not zone:
            return None
        return task_missions.wrong_door_reason(
            position, target_point, task_resolver.world_door_points(zone)
        )

    from ttbot.tasks.task_executor import TaskExecutor
    executor = TaskExecutor(
        runner,
        provider=task_provider,
        on_load=apply_mission,
        graph_path=args.graph,
        planner_for=planner_for,
        auto_start=args.task_mission,
        # One task per START on the dashboard: a finished task parks in IDLE and
        # the picker is re-surveyed, because a completed visit does not tick a
        # box -- the NPC REPLACES it with the next stage of the chain, so the
        # only honest answer to "did that work?" is a fresh read of the book.
        # The --task-mission dev flag keeps the old chain-through behaviour.
        auto_next=args.task_mission,
        on_finished=lambda task: task_finished(task),
        # The book is the executor's ground truth: it acks a hunt only once the
        # ToonTasks page agrees, and re-calibrates its count off the page when
        # it does not (see TaskExecutor's VERIFY phase).
        verifier=progress_probe,
        # Only ever called while parked at an NPC, and rate limited inside the
        # session: the balloon scan walks every white blob in the frame.
        read_ui=lambda expect: npc_ui.read(perceived.frame, expect),
        # --inject-task means the task was never handed out by the game, so no
        # NPC screen will ever appear for it.  Reaching the NPC IS the result;
        # walk back out rather than park waiting for a conversation that
        # cannot happen.
        scripted_visit_dwell_s=(
            args.scripted_visit_dwell if args.inject_task else None
        ),
        # A WRONG door is the same shape: a building nobody chose, with no
        # conversation waiting. Driving the graphed walk to the NPC and back
        # replaces RECOVER_DOOR's blind 180-and-hold-forward, and the reason it
        # keeps the default was re-established the hard way on 2026-08-08: the
        # 180 needs the heading the game gave the toon at the interior's SPAWN,
        # and indoors the reader often delivers no pose at all (`coord-lock 0%`
        # for a whole episode, the panel legible on screen but the ROI tracker
        # offering boxes hard against the top of the frame, which FM-59 refuses
        # by design). The walk to the NPC needs no heading. --no-door-recovery
        # (or a zero dwell) leaves the old handler in charge; FM-86 has the
        # measurements both ways.
        wrong_door_dwell_s=(
            args.wrong_door_dwell if args.door_recovery
            and args.wrong_door_dwell > 0 else None
        ),
        # Which layouts a door on this street could have led to. NOT the plan's
        # `interiors`, which is keyed on the door the mission MEANT to enter --
        # this door was an accident, so the pool is every unnamed drivable
        # interior and `indoor_visit.match_interior` picks from the spawn.
        wrong_door_interiors=_wrong_door_interiors,
        # A VISIT's door leg is drive-through, so its black screen is exempt
        # from WrongInteriorDetector by construction -- the intended entry and
        # a neighbour's door look identical to it, and identical again indoors,
        # where the shared layout puts the toon on the same spawn. This is the
        # one place the two differ: which door the toon was standing at when it
        # crossed. Margin-guarded (task_missions.WRONG_DOOR_MARGIN, measured
        # against the 15.1-unit tightest door pair in the game), because
        # refusing a REAL visit costs the task.
        door_check=_door_check,
        # ...but ONLY once the book has confirmed this is a building at all.
        # A tunnel is the same black screen and leads to another zone, where
        # there is no interior to match a spawn against and no doormat to walk
        # back out of; the door handler resolves that case itself by telling
        # the runner where the toon really is. Unwired (no --door-recovery),
        # this stays None and the takeover is unconditional as before.
        wrong_door_ready=(
            (lambda: door_handler.zone_verdict == door_handler.DOOR)
            if args.door_recovery else None
        ),
        # The pond and the fisherman's counter. Same contract as read_ui: only
        # ever called while parked, rate limited inside the session, and None
        # means "I did not look" rather than "nothing there".
        read_fishing=read_fishing,
        # --no-tab: do not touch the indoor camera at either end of a visit.
        indoor_camera=args.tab,
    )

    # ---- event-stream observation state (see RECORDING.md "Emit sites") ----
    # task_executor / auto_pilot are deliberately PURE -- stdlib-only decision
    # modules that test with no cv2 and no game -- so nothing in them may reach
    # for the recorder. Their edges are OBSERVED here instead, against a
    # remembered previous value so the hot path never formats a string for a
    # tick on which nothing changed.
    executor_phase_seen: object = object()
    executor_failure_seen: object = object()
    coord_refusal_seen: str | None = None

    entry_crossing_seen: object = object()

    def note_entry_crossing(crossing_leg: str, crossing_area: str | None) -> None:
        """One ``entry_crossing`` event per black screen the check judged.

        EXPECTED ones too, and that is the point: this is the only channel
        that says the check RAN.  A run with none of these in it is a run
        where nothing asked the question, which is exactly the state the two
        live bugs were found in -- and a wrong-door line alone cannot tell
        "it was right every time" from "it was never wired".  Edge-triggered
        on the detector's own verdict object, so a whole blackout is one row.
        """
        nonlocal entry_crossing_seen
        crossing = getattr(wrong_interior, "last_crossing", None)
        if crossing is None or crossing is entry_crossing_seen:
            return
        entry_crossing_seen = crossing
        entrance = crossing.entrance
        emit_event(
            "entry_crossing",
            {
                "verdict": crossing.verdict,
                "detail": crossing.detail,
                "entrance": None if entrance is None else entrance.describe(),
                "kind": None if entrance is None else entrance.kind,
                "dest_key": crossing.dest_key,
                # The SNAPSHOT's leg and area, never the runner's: an EXPECTED
                # tunnel crossing advances the leg inside the same
                # ``runner.update`` this is published after, so reading them off
                # the runner labels the row with where the toon is going rather
                # than where it crossed -- live, "crossed at the tunnel to
                # loopylane" filed under ``area: loopylane``.
                "leg": crossing_leg,
                "area": crossing_area,
            },
        )

    def note_executor_phase() -> None:
        """Publish the executor's phase / park edges."""
        nonlocal executor_phase_seen, executor_failure_seen
        phase = (executor.phase, executor.phase_text)
        if phase != executor_phase_seen:
            executor_phase_seen = phase
            emit_event(
                "executor",
                {
                    "phase": executor.phase or "IDLE",
                    "task": summarize_task(executor.task),
                    "detail": executor.phase_text,
                },
            )
        reason = executor.failure_reason
        if reason != executor_failure_seen:
            executor_failure_seen = reason
            if reason is not None:
                # A parked executor is the run GIVING UP on a task with the
                # toon standing somewhere it chose -- the single most valuable
                # 20 s of video an unattended overnight run produces.
                emit_event(
                    "executor",
                    {
                        "phase": "PARKED",
                        "task": summarize_task(executor.task),
                        "detail": reason,
                    },
                )
                pin_moment(f"executor parked: {reason}")

    def note_coordinate_refusal(fix) -> None:
        """The F1 panel abstained: say WHICH way, once per burst.

        Called on every tick the screen reports no pose, which is why the
        reason is a branch rather than a format string and the (allocating)
        detail is built only when the reason CHANGES -- which is exactly the
        first call of a coalesced burst, and so exactly the occurrence
        ``emit_refusal`` keeps.
        """
        nonlocal coord_refusal_seen
        reason = coordinate_refusal_reason(fix)
        if reason is None:
            coord_refusal_seen = None
            return
        detail = None
        if reason != coord_refusal_seen:
            coord_refusal_seen = reason
            detail = {"rows": sorted(fix.raw), "status": fix.status}
        emit_refusal("coordinate_detector", reason, detail)

    def _in_a_playground(graph_key: str | None) -> bool:
        """Is the toon standing in a playground graph (not a street)?

        The GRAPH KEY, never the display name: ``CurrentArea`` calls a
        Toontown Central street "Toontown Central" too, so a name test says
        yes on a street and the caller waits out a street forever -- the
        distinction ``laff_recovery`` documents and pays for. An unknown key
        counts as NOT here, which is the safe direction: it costs one book
        trip that then reads the location for real.
        """
        return bool(graph_key) and _playground_of_graph(
            graph_key, args.graph) == graph_key

    def auto_tick(last_failure):
        """--auto: press INIT / select / START when nobody is there to.

        Runs at the very top of the tick, on the state the previous tick left
        behind, and does nothing at all unless the bot is BOTH idle and quiet
        -- so the one-tick-old view it works from cannot matter: a tick that
        changes either of those is a tick this returns from immediately.

        The decision is ``auto_pilot``'s; every action is a closure the
        dashboard's own buttons call, unchanged. Returns the failure reason it
        has already reported, which is the edge the next tick diffs against.
        """
        nonlocal heal_trip_sent
        reason = executor.failure_reason
        if reason != last_failure:
            last_failure = reason
            if reason is not None:
                auto.note_task_failed(reason)
        decision = auto.tick(
            # Any book read: they share the game's one book, and two of the
            # three readers are not init_runner's.
            busy=(
                init_runner.busy or progress_reader.busy or gag_reread.busy
            ),
            # Anything at all is happening to the toon: a mission (including a
            # recovery state), a task the executor still owns, or the gag-shop
            # detour, which is not a task and so shows in neither of the others.
            driving=(
                runner.state != MissionRunner.IDLE
                or executor.active
                or executor.held
                or restock_trip is not None
            ),
        )
        if not decision:
            return last_failure
        # One event per DECISION, which is already an edge: auto_pilot returns
        # None on every tick it decides nothing (which is nearly all of them).
        emit_event(
            "auto",
            {"decision": decision.action, "reason": decision.reason or None},
        )
        if decision.action == auto_pilot.SURVEY:
            print("auto: surveying the toon")
            start_init_survey()
        elif decision.action == auto_pilot.REFRESH:
            print("auto: re-reading the task list")
            start_task_refresh()
        elif decision.action == auto_pilot.START:
            print(f"auto: starting {decision.reason}")
            # Through the widget, not round it: START and two other callers ask
            # the dashboard which task is running, so auto's pick has to be the
            # dashboard's pick (dashboard_cv.select_option).
            if window is None or not window.select_option(decision.option):
                auto.note_started(False, reason="the picker lost that option")
            elif request_start():
                # The wait (if there was one) is over: re-arm the heal trip so
                # a later low-laff START gets its own book ride home.
                heal_trip_sent = False
                auto.note_started(True)
            elif getattr(last_preflight, "needs_laff", False):
                # Not a failed attempt: the toon is below the laff floor and
                # laff comes back on its own. Waiting is the whole fix -- see
                # AutoPilot.note_waiting and laff_recovery (FM-34).
                #
                # BUT WAITING ONLY HEALS IN A PLAYGROUND, and this branch is
                # reachable from anywhere. Live 2026-08-06: the toon won a
                # fight on a street, the executor acked the task, auto picked
                # the next one, and the console printed "preflight heal: laff 5
                # is below the floor of 10" while the toon was still standing
                # where the cog left it. Nothing then drove it home --
                # ``note_waiting``'s own docstring says so -- and the LOW_LAFF
                # watchdog could not help either, because ``_poll_detectors``
                # runs in DRIVING only and the bot is parked in IDLE. The run
                # spent the whole 15-minute heal budget on a street and stood
                # down. So the FIRST thing a street-side HEAL does is take the
                # book home; the wait then happens somewhere it works.
                #
                # This is exactly what ``laff_recovery`` does with a low
                # reading taken off a street (one escalation into the reset
                # chain, then wait on the far side of it) -- it is only
                # unreachable from here, which is what made this a hole rather
                # than a missing feature.
                if not heal_trip_sent and not _in_a_playground(
                        runner.current_area.graph_key):
                    heal_trip_sent = True
                    print("auto: below the laff floor and not in a playground "
                          "-- taking the book home to heal")
                    runner.request_reset("low laff away from a playground")
                auto.note_waiting(last_preflight.reason)
            else:
                auto.note_started(
                    False,
                    reason=getattr(last_preflight, "reason", "")
                    or "preflight refused",
                )
        elif decision.action == auto_pilot.PARK:
            if window is not None:
                window.set_message(f"auto stopped: {decision.reason}",
                                   DASH_WARN)
        return last_failure

    armed_home: HomeTarget | None = None
    # Assigned here rather than passed to the constructor: the watcher is a
    # closure over locals (window, auto, lag) that do not exist when the runner
    # is built, several hundred lines above.
    runner.on_defer = _watch_a_recovery_that_cannot_start

    try:
        while True:
            if emergency_stop.poll(False) == EmergencyStop.STOP:
                stop_reason = "Emergency stop."
                break
            if window is not None and window.closed:
                stop_reason = "Dashboard window closed."
                break
            # Worker-thread surveys land here, on the mission thread, so only
            # this thread ever touches Tk widgets.
            done = init_runner.poll()
            if done is not None:
                apply_init_report(*done)
            progress_probe.pump()
            if auto is not None:
                auto_last_failure = auto_tick(auto_last_failure)
            started = time.perf_counter()
            drive.begin_tick()
            perceived = perception.read()
            now = time.monotonic()
            note_coordinate_refusal(perceived.fix)
            if runner.state == MissionRunner.IDLE:
                # Parked: nobody else is reading the dial (the watchdog polls in
                # DRIVING only), and the next START is gated on laff -- so
                # without this a toon that parked at 4 laff and has been healing
                # for five minutes still reads 4. Throttled to 1 Hz inside
                # LaffWatch, and only on ticks where the loop is doing nothing.
                #
                # ``read`` returns None both for "throttled" and for "the dial
                # refused", and only the second is worth an event -- so the
                # watch's own attempt stamp separates them. Read through
                # getattr rather than by adding a field to laff_recovery: this
                # is observation, and the module is not ours to change for it.
                laff_attempt = getattr(idle_laff, "_attempted_at", None)
                if (
                    idle_laff.read(perceived.frame, now) is None
                    and getattr(idle_laff, "_attempted_at", None) != laff_attempt
                ):
                    emit_refusal("laff_reader", "dial unreadable")
            current_position = (
                perceived.fix.position if perceived.fix.ready else drive.position
            )
            if executor is not None:
                # Runs BEFORE runner.update so an activation / next-task swap
                # lands on this tick's planned mission (load_mission re-enters
                # ACQUIRING with fresh replan/reset pending edges).
                executor.pre_update(current_position)
            black = is_black_screen(perceived.frame)
            # The battle check (red gag panel) only runs when coordinates
            # are lost and the screen is not a loading blackout — the one
            # situation where a battle explains the loss.
            # ``real_ready``, not ``ready``: a battle IS a coordinate loss, and
            # the dead-reckoning bridge deliberately hides losses. Gating on
            # the bridged flag would spend its whole window walking into the
            # battle screen before the runner was allowed to notice.
            battle = (
                not perceived.fix.real_ready
                and not black
                and is_battle_frame(perceived.frame)
            )
            snapshot = TickSnapshot(
                now=now,
                state=runner.state,
                leg_index=runner.leg_index,
                leg_description=runner.leg.description,
                frame=perceived.frame,
                position=perceived.fix.position,
                heading=perceived.fix.heading,
                coordinates_ready=perceived.fix.ready,
                black_screen=black,
                battle=battle,
                plan_failure=drive.plan_failure,
                dead_reckoned=perceived.fix.dead_reckoned,
                area_graph=runner.current_area.graph_key,
                # The leg's goal and whether arriving at it means changing
                # zone: together they are what turns a black screen from "a
                # transition happened" into "the transition I was driving
                # into happened" (entry_check).
                target_point=drive.target_point,
                drive_through=bool(runner.leg.drive_through),
            )
            directive = runner.update(
                Observation(
                    now=now,
                    coordinates_ready=perceived.fix.ready,
                    arrived=(
                        drive.command is not None and drive.command.arrived
                    ),
                    # Progress metric: distance ALONG the route when the
                    # follower provides it. Straight-line distance plateaus
                    # on detour routes (danger loops) and used to trip the
                    # 20s no-progress fail-stop during honest driving.
                    distance_to_target=(
                        (
                            drive.command.route_distance_remaining
                            if drive.command.route_distance_remaining
                            is not None
                            else drive.command.distance_to_target
                        )
                        if drive.command is not None
                        else None
                    ),
                    black_screen=black,
                    battle=battle,
                    # How much room the last READ pose has, for the blind
                    # recovery's step gate. Computed only while the coordinates
                    # are lost -- the only ticks the runner asks about it, and
                    # the only ticks on which ``drive.position`` means "where
                    # the toon was when the panel stopped answering" rather
                    # than "where it is".
                    boundary_margin=(
                        None if perceived.fix.ready
                        else wiggle_boundary_margin(
                            nav, runner.leg, drive.position
                        )
                    ),
                    # A book reader has the Shticker book open over the F1
                    # panel: the runner must hold still and stop its clocks, not
                    # fail the mission for coordinates the bot itself hid.
                    # ALL THREE readers count. init_runner was missing here, and
                    # the after-a-task survey is exactly the one that can run
                    # while the runner is driving -- live 2026-07-27 that cost
                    # "no coordinate lock within 15s" ten times in a row while
                    # the bot sat there holding its own book open (FM-22).
                    # The fisherman's sell panel is the fourth thing that hides
                    # the readout, and the only one the GAME opens rather than
                    # the bot: it appears on proximity while the walk to the
                    # fisherman is still a DRIVING leg, so the clocks have to
                    # pause here too or COORDS_LOST fires at a bot parked in
                    # front of the panel it came for (FM-52).
                    panel_blocked=(
                        progress_reader.busy
                        or gag_reread.busy
                        or init_runner.busy
                        or executor.hides_coordinate_panel
                    ),
                    plan_failure=drive.plan_failure,
                ),
                snapshot,
            )
            # Consumed: either a detector diverted into a recovery state or the
            # runner failed the mission on it. Leaving it set would re-report a
            # stale refusal on every later tick.
            drive.plan_failure = None
            note_entry_crossing(snapshot.leg_description, snapshot.area_graph)
            _check_area_is_workable()
            if directive.state in (
                MissionRunner.ACQUIRING,
                MissionRunner.TRANSITION,
            ):
                # Part B3: instrument the coordinate RE-LOCK after a battle /
                # zone transition so a wedged reacquire is diagnosable from the
                # console. The battle-exit probe uses a bare CoordinateReader,
                # but the mission path here re-locks through the ROI + 5-sample
                # smoother (reset on the transition's ``reset`` edge), so log the
                # per-tick raw read outcome and how many fresh samples the
                # smoother has toward its lock. This is the resume path the live
                # "F1 not reactivated after a fight" report pointed at; the
                # tick-based handlers keep perception.read() running every tick,
                # so the smoother re-fills here on its own once the panel is back.
                raw = perceived.fix.raw or {}
                raw_ok = "x" in raw and "y" in raw
                print(
                    f"[{directive.state}] resume: "
                    f"raw_coords={'ok' if raw_ok else 'MISS'} "
                    f"samples={len(perception.smoother.samples)}/"
                    f"{perception.smoother.samples.maxlen} "
                    f"status={perceived.fix.status}"
                )
            # Controls gating: the runner disables keys in IDLE / after a laff
            # reset. Dry-run keeps output off regardless.
            controller.set_enabled(directive.controls_enabled and not args.dry_run)

            # ---- what the last fight cost -----------------------------------
            # A battle spends gags, and both the START preflight and the panel's
            # Gags row read the INIT survey -- which the fight has just made
            # stale, so a toon that threw its last two level-3s still looked
            # stocked. The BATTLE handler publishes the bag it read off the gag
            # panel (decremented by the gags actually thrown, since the panel is
            # gone by the time the fight ends), so fold it in rather than make
            # the user press INIT again. A read the report itself calls partial
            # is SKIPPED, not published: an unread track reads as empty, which
            # reads as "low", which routes a perfectly stocked toon to the gag
            # shop -- and that parks the bot waiting for a user who may not be
            # watching. Stale-but-true beats fresh-but-wrong here.
            battle_obj = runner.handlers.get(MissionRunner.BATTLE)
            # Battle UI v2: one telemetry row per cog the fight sees, drained as
            # they turn up rather than at the end.  A mid-fight JOIN is only
            # reconstructible from here -- the roster the report carries is the
            # END state, where a cog that walked in and a cog that was always
            # there look identical -- and a join is what renumbers every roster
            # slot, so it is the first thing to check when a tally looks wrong.
            _drain_roster_events(getattr(battle_obj, "debug_state", None))
            resolved = getattr(battle_obj, "battles_resolved", 0)
            if resolved != battles_seen:
                battles_seen = resolved
                # Fresh stock incoming (or at least a fresh chance to read
                # it): let the mid-run restock trigger have another look.
                midrun_restock_denied = False
                battle_rep = getattr(battle_obj, "last_battle_report", None)
                battle_stock = getattr(battle_rep, "gags", None)
                # The once-per-fight edge is the honest place to close the
                # battle_start the FSM opened: BATTLE the STATE can be left for
                # reasons that are not a resolved fight, and the report is what
                # actually knows how it went.
                emit_event(
                    "battle_end",
                    {
                        "outcome": getattr(battle_rep, "outcome", None)
                        or "unknown",
                        "levels": (
                            list(getattr(battle_rep, "levels_read", ()) or ())
                            or None
                        ),
                        "gags_spent": _gags_spent(
                            battle_rep,
                            getattr(battle_obj, "last_battle_summary", None),
                        ),
                    },
                )
                if (
                    battle_stock is not None
                    and getattr(battle_rep, "gag_confidence", 0.0)
                    >= battle_report.MIN_PUBLISH_CONFIDENCE
                ):
                    if init_report is not None:
                        # The battle grid knows what the toon is CARRYING; only
                        # the book knows which levels it has UNLOCKED, and a
                        # level holding zero can read as nothing at all. Losing
                        # that map would drop the rule back to the level below
                        # (gag_stock.inherit_unlocked).
                        battle_stock.inherit_unlocked(init_report.gags)
                        init_report.gags = battle_stock
                    print(f"battle: gags after the fight - "
                          f"{battle_stock.describe_full()}")
                elif battle_rep is not None:
                    print("battle: gag panel not usable, keeping the last known "
                          f"stock - {battle_rep.gag_note}")

            # ---- the gag-shop detour ----------------------------------------
            # DONE no longer triggers a book read here. It used to fire "after a
            # building visit" -- but a visit's DONE is the toon walking IN, so
            # the bot opened the Shticker book over the user's NPC conversation,
            # and it asked before the visit could possibly have counted. The
            # executor now waits inside for the walk back out and the task list
            # is re-surveyed then (task_finished).
            if restock_trip is not None:
                # The gag-shop detour. The bot drives INTO the shop and stops
                # there; the user does the indoor navigation and the shopkeeper
                # (theirs for now); the bot spots the walk back out, RE-READS the
                # gag page, and only resumes the task if the new stock passes the
                # same sufficiency rule that sent it here. The decision itself is
                # pure (preflight.restock_tick) -- this is only the I/O.
                action = preflight_mod.restock_tick(
                    restock_trip,
                    state=directive.state,
                    failure=directive.failure,
                    now=now,
                    black_screen=black,
                    # The SCREEN's lock, not the dead-reckoning bridge's: the
                    # shop UI covering the coordinate panel is exactly how the
                    # bot knows the user has finished buying, and the bridge
                    # exists to paper over that same unreadability. The pose
                    # behind it identifies WHICH interior the toon walked into.
                    coords_ready=perceived.fix.real_ready,
                    position=current_position,
                    # The counter itself, once the toon is standing at it. The
                    # coordinate signal above still runs alongside as the
                    # fallback -- the shop IS the one UI that covers the
                    # readout, so it is the case that trick always got right.
                    reading=(
                        npc_ui.read(perceived.frame, restock_trip.expect_ui)
                        if restock_trip.wants_ui else None
                    ),
                )
                if action != preflight_mod.BACK_OFF:
                    shop_backing_off = False
                if not getattr(restock_trip.indoor, "locate_wiggled", False):
                    # Re-arm the console edge off the MACHINE's own latch rather
                    # than off "this tick was not a WIGGLE": the turn PULSES, so
                    # the action alternates about once a second and an
                    # action-keyed reset would print the line on every pulse.
                    # A fresh visit builds a fresh machine, which is what makes
                    # the latch a per-episode reset.
                    shop_wiggling = False
                if action == preflight_mod.ABORT:
                    # The drive to the shop died (unroutable, wedged). Park
                    # instead of breaking the loop: without this the process
                    # exits on a detour the user never asked to be fatal.
                    print(f"gag shop: the trip failed - {directive.failure}")
                    if window is not None:
                        window.set_message(
                            f"gag shop trip failed: {directive.failure}",
                            DASH_DANGER,
                        )
                    restock_trip = None
                    if executor is not None:
                        executor.release()
                    runner.park()
                    continue
                if action == preflight_mod.CANCEL:
                    # A watchdog reset (or STOP) ate the detour. Cancel rather
                    # than wait forever at wherever it stopped: pressing START
                    # re-runs the gate and plans a fresh trip from where the toon
                    # now is.
                    restock_trip = None
                    if executor is not None:
                        executor.release()
                    print("gag shop: the trip was interrupted - press START "
                          "again to retry")
                    if window is not None:
                        window.set_message(
                            "restock trip interrupted - press START again",
                            DASH_WARN,
                        )
                elif action == preflight_mod.ARRIVED:
                    print(f"gag shop: {restock_trip.describe_inside()}")
                    if window is not None:
                        window.set_message(
                            restock_trip.describe_inside(), DASH_WARN
                        )
                elif action == preflight_mod.BACK_OFF:
                    # The shopkeeper answered the bump with nothing -- there
                    # are only two counters however many toons are in the room.
                    # Reverse out and walk in again; the machine raises
                    # APPROACH below when the reverse is done. The tick ends
                    # here, exactly as APPROACH's does, so nothing downstream
                    # releases the key mid-reverse.
                    if not shop_backing_off:
                        shop_backing_off = True
                        print("gag shop: the counter is not answering - "
                              "backing off to walk in again")
                        if window is not None:
                            window.set_message(
                                restock_trip.describe_inside(), DASH_WARN
                            )
                    back_key.set(True, now=now, dry_run=args.dry_run)
                    # The reverse spans ~45 ticks, where every other `continue`
                    # in this block spans one -- so the dashboard has to be
                    # pumped by hand or it looks hung for the whole of it.
                    if window is not None:
                        window.pump()
                    continue
                elif action == preflight_mod.WIGGLE:
                    # The shop's LOCATING has never read a pose. Turn on the
                    # spot until the F1 bubble comes back; the toon does not
                    # move, so the spawn the counter's interior is matched from
                    # is untouched. Ends the tick like BACK_OFF's does, or the
                    # `turn_key.set(False)` further down would release the key
                    # under it every other tick.
                    if not shop_wiggling:
                        shop_wiggling = True
                        print("gag shop: no coordinates inside - turning on "
                              "the spot to shake the F1 panel loose")
                        if window is not None:
                            window.set_message(
                                restock_trip.describe_inside(), DASH_WARN
                            )
                    turn_key.set(True, now=now, dry_run=args.dry_run)
                    if window is not None:
                        window.pump()
                    continue
                elif action in preflight_mod.UI_ACTIONS:
                    line = npc_ui.perform(action, restock_trip.click_point)
                    print(f"gag shop: {line}")
                    if window is not None:
                        window.set_message(line)
                elif action in (preflight_mod.CAMERA_IN,
                                preflight_mod.CAMERA_OUT):
                    # The indoor camera. Pressed here rather than through the
                    # KeyController because that gates on "may the bot drive",
                    # which is deliberately OFF while parked in the shop.
                    presses = (
                        indoor_visit.CAMERA_IN_PRESSES
                        if action == preflight_mod.CAMERA_IN
                        else indoor_visit.CAMERA_OUT_PRESSES
                    )
                    sent = tap_key(indoor_visit.CAMERA_KEY, presses,
                                   dry_run=args.dry_run)
                    print(f"gag shop: camera {action} "
                          f"({sent}/{presses} presses sent)")
                    if window is not None:
                        window.set_message(restock_trip.describe_inside())
                elif action in (preflight_mod.APPROACH, preflight_mod.LEAVE):
                    # Walk to the counter / walk back to the door. A route that
                    # will not build is not fatal -- the trip falls back to
                    # watching for a manual walk-out.
                    from ttbot.mission import task_missions as task_missions_mod
                    if action == preflight_mod.APPROACH:
                        build = task_missions_mod.build_approach_mission
                        give_up, what = restock_trip.abandon_approach, "in"
                        # Which interior the toon walked into is only knowable
                        # HERE (the spawn match), and the shop's door leg was
                        # the LAST leg of the trip's mission -- so it ended in
                        # DONE rather than in another leg and no transition
                        # moved CurrentArea off the playground. Without this
                        # the runner reconciles the interior mission against an
                        # area it has no leg for and parks in IDLE, which
                        # cancels the whole detour ("the trip was interrupted").
                        runner.adopt_area(
                            restock_trip.interior, None,
                            source=CurrentArea.SOURCE_TRANSITION,
                        )
                    else:
                        build = task_missions_mod.build_exit_mission
                        give_up, what = restock_trip.abandon_exit, "out"
                    print(f"gag shop: walking {what} ({restock_trip.interior})")
                    try:
                        apply_mission(build(restock_trip.interior))
                    except Exception as exc:
                        give_up()
                        print(f"gag shop: could not walk {what} - {exc!r}")
                        if window is not None:
                            window.set_message(
                                f"couldn't route {what} of the shop - over to "
                                "you", DASH_WARN
                            )
                    else:
                        if window is not None:
                            window.set_message(restock_trip.describe_inside())
                        continue
                elif action == preflight_mod.RECHECK:
                    print("gag shop: back outside - re-reading the gag page")
                    # Walking IN moved CurrentArea into the shop's own graph
                    # (the door leg's transition, exactly as a tunnel would);
                    # walking out ends in DONE rather than in another leg, so
                    # nothing moves it back. Left alone, the bot resumes the
                    # task believing it is standing in the gag shop.
                    outside = restock_trip.outside_graph
                    if outside is not None:
                        runner.adopt_area(outside, None,
                                          source=CurrentArea.SOURCE_TRANSITION)
                    if window is not None:
                        window.set_message("back outside - checking gags...")
                    if not _start_gag_reread():
                        # Reader busy: back to watching so the next confirmed
                        # exit tries again rather than stranding the trip.
                        restock_trip.wait_again()
                elif restock_trip.phase_changed:
                    # The indoor machine moved on without asking for anything.
                    # Its give-up routes look exactly like this -- an
                    # unplaceable spawn raises no action at all -- so say what
                    # happened, or the detour goes quiet at the moment the user
                    # most needs to know the room has been handed back. Last in
                    # the chain: every action above IS a phase boundary.
                    print(f"gag shop: {restock_trip.describe_inside()}")
                    if window is not None:
                        window.set_message(restock_trip.describe_inside())

            reread = gag_reread.poll()
            if reread is not None:
                report, error = reread
                stock = getattr(report, "gags", None)
                for err in getattr(report, "errors", None) or []:
                    print(f"gag shop: {err}")
                if error is not None:
                    print(f"gag shop: gag re-read failed ({error})")
                    emit_refusal(
                        "gag_reader", "page read failed", {"error": str(error)}
                    )
                elif stock is None:
                    emit_refusal("gag_reader", "no stock parsed")
                else:
                    # A track that read NOTHING is UNKNOWN, not zero, and one
                    # silent track suspends the whole sufficiency check -- so
                    # the abstention is the interesting half of a successful
                    # read (FM-35).
                    unread = getattr(stock, "unread_tracks", None)
                    if unread:
                        emit_refusal(
                            "gag_reader",
                            "tracks unread",
                            {"tracks": list(unread)},
                        )
                if stock is not None and init_report is not None:
                    # The panel's Gags row (and the next START's preflight) read
                    # the INIT survey; leaving it stale means a restocked toon
                    # still shows LOW and a re-START would plan a second detour.
                    # Done even when the trip was cancelled mid-read: the read
                    # itself is still the freshest thing we know about the bag.
                    init_report.gags = stock
            if reread is not None and restock_trip is not None:
                if restock_trip.restocked(stock):
                    option = restock_trip.option
                    resume_task = restock_trip.resume_task
                    summary = restock_trip.gag_summary
                    restock_trip = None
                    print(f"gag shop: stocked ({summary}) - resuming the task")
                    if window is not None:
                        window.set_message("restocked - resuming the task")
                    if resume_task:
                        # Mid-run trip: the task never left the (suspended)
                        # executor -- re-plan it from right here with the
                        # tally preserved, instead of re-loading the
                        # dashboard option.
                        if executor is not None:
                            executor.resume_from_detour(current_position)
                    else:
                        load_option_mission(option)
                    continue
                if restock_trip.exhausted:
                    # Shopping harder will not fix this. The usual cause is a
                    # FULL gag pouch: every cell greys out, so the level-3s the
                    # sufficiency rule wants cannot be bought at any price, and
                    # the bot would otherwise walk in and out of the shop
                    # forever now that it works the counter itself.
                    print(f"gag shop: still short ({restock_trip.gag_summary}) "
                          f"after {restock_trip.rounds} trip(s) - giving up. "
                          "A FULL gag pouch greys out every cell; use or "
                          "discard some gags, then press START again.")
                    if window is not None:
                        window.set_message(
                            f"can't restock ({restock_trip.gag_summary}) - "
                            "pouch may be full; press START again", DASH_DANGER
                        )
                else:
                    print(f"gag shop: still short ({restock_trip.gag_summary}) "
                          f"after {restock_trip.rounds} trip(s) - going back in")
                    if window is not None:
                        window.set_message(
                            f"still short on gags ({restock_trip.gag_summary}) "
                            "- buy more", DASH_WARN
                        )
                if restock_trip.phase == preflight_mod.DRIVING:
                    # A graphed shop drives itself back in (restocked() put the
                    # trip back on the road); an ungraphed one stays parked at
                    # the door waiting for the user, as it always did. The
                    # mid-run trip has no dashboard option to route through --
                    # its executor stays held either way.
                    if restock_trip.resume_task:
                        load_shop_mission(restock_trip.plan)
                    else:
                        load_option_mission(restock_trip.option,
                                            gag_shop=restock_trip.plan)
                    continue
            # Executor observes the runner's outcome and, in the visit-exit
            # phase, owns steering for the tick (ex_tick.handled).
            task_phase = None
            executor_handled = False
            ex_tick = None
            if executor is not None:
                ex_tick = executor.post_update(directive, snapshot, current_position)
                task_phase = executor.phase_text
                executor_handled = ex_tick.handled
                note_executor_phase()
            # The START gate's sufficiency rule, applied MID-RUN to the stock
            # each battle folds back in (and to a task resumed after a reset):
            # a hunt that spends its last attack gags detours to the shop now
            # instead of fleeing every fight it can no longer win. AFTER
            # post_update, so the fight that emptied the bag still banks its
            # defeat first; a started trip swaps the mission, so the rest of
            # this tick (steering, leg prints) must not run against the stale
            # directive.
            if maybe_start_midrun_restock(directive.state):
                continue
            if directive.release_keys and not executor_handled:
                controller.stop()
            if directive.reset_coordinates:
                perception.reset()
                cog.reset()
                door_guard.reset()
                drive.clear_perception()
            if directive.needs_replan:
                drive.invalidate_route()
            # Dashboard follows the ground-truth CurrentArea, NOT the active
            # leg's graph -- so it shows the playground the toon is standing in
            # even while the mission's legs are all street legs (the live "graph
            # not updated to the playground on return" complaint). Ungraphed /
            # unknown areas keep the last graph and are flagged in the status
            # panel (see sync_dashboard_graph).
            sync_dashboard_graph()
            # DONE/FAILED end the run ONLY when no executor is driving tasks;
            # with an active executor those states are transitions it consumes
            # (visit finished -> exit; mission failed -> park without acking).
            # A restock trip owns both terminal states while it runs: its DONE is
            # "parked in the gag shop", not the end of the run, and the loop must
            # keep ticking there or the exit is never seen and the process exits
            # the moment the toon walks through the shop door. (Its FAILED is
            # handled above, which parks and never reaches here.)
            if not executor_handled and restock_trip is None:
                if directive.failure is not None:
                    stop_reason = (
                        "MISSION FAILED (candidate for FAILURE_MODES.md): "
                        f"{directive.failure}"
                    )
                    record_this_tick(perceived, directive, started, stop_reason)
                    break
                if directive.state == MissionRunner.DONE:
                    stop_reason = "Mission complete."
                    record_this_tick(perceived, directive, started, stop_reason)
                    break

            leg = directive.leg
            if directive.leg_index != printed_leg:
                print(
                    f"Leg {directive.leg_index + 1}/{len(runner.mission.legs)}: "
                    f"{leg.description}"
                )
                printed_leg = directive.leg_index

            if executor_handled:
                # The executor owns steering this tick (visit-exit walk-out, or
                # a terminal/parked transition it just consumed). Apply its
                # control, refresh the pose for the dashboard, and skip the
                # normal driving + coordinate-loss handling entirely.
                controller.set_enabled(
                    ex_tick.controls_enabled and not args.dry_run
                )
                if ex_tick.tap is not None:
                    # One-shot presses (the indoor camera). Deliberately NOT
                    # through the controller: its gate is "may the bot drive",
                    # which is off on exactly the ticks this fires.
                    tap_name, tap_times = ex_tick.tap
                    sent = tap_key(tap_name, tap_times, dry_run=args.dry_run)
                    print(f"camera: {tap_name} x{tap_times} "
                          f"({sent} sent)")
                if ex_tick.ui_action is not None:
                    # An NPC's screen, or a fishing dock's. Same reasoning as
                    # the camera tap either way: this fires while the controls
                    # are deliberately off, so it cannot go through the
                    # controller. Which relay is decided by the action's own
                    # vocabulary -- `fishing_session` names its two FISH_*,
                    # precisely so this stays a membership test.
                    if ex_tick.ui_action in fishing_session_mod.UI_ACTIONS:
                        session = fishing_ui()
                        line = (
                            "fishing: no reader/clicker is available"
                            if session is None else
                            session.perform(
                                ex_tick.ui_action, ex_tick.ui_point,
                                ex_tick.ui_point2, ex_tick.ui_label,
                            )
                        )
                    else:
                        line = npc_ui.perform(
                            ex_tick.ui_action, ex_tick.ui_point
                        )
                    print(line)
                    if window is not None:
                        window.set_message(line)
                # Reversing out of a silent NPC. Held rather than tapped (the
                # toon has to WALK), and outside the controller for the same
                # reason the camera tap is: `controls_enabled` is off on every
                # tick this fires. Asked every tick of the reverse, so the key
                # is released simply by the machine no longer asking.
                back_key.set(ex_tick.back_up, now=now, dry_run=args.dry_run)
                # Turning on the spot to find the coordinate panel indoors. Same
                # seam and the same release rule as the reverse above; the two
                # are never asked for on the same tick (one is LOCATING, the
                # other AT_NPC), and holding both would walk the toon in a arc.
                turn_key.set(ex_tick.wiggle, now=now, dry_run=args.dry_run)
                if ex_tick.command is not None:
                    controller.apply(ex_tick.command)
                elif ex_tick.hold_forward:
                    controller.apply(
                        ControlCommand(
                            forward=True,
                            left=False,
                            right=False,
                            arrived=False,
                            heading_error=0.0,
                            lookahead_point=(0.0, 0.0),
                            distance_to_target=0.0,
                            segment_index=0,
                        )
                    )
                elif ex_tick.release_keys:
                    controller.stop()
                if perceived.fix.ready:
                    drive.position = perceived.fix.position
                    drive.heading = perceived.fix.heading
                    drive.smoothed_coordinate = perceived.fix.smoothed
                render_tick(task_phase or directive.status, leg, task_phase)
                continue

            # Nobody is reversing or turning on the spot on a tick the executor
            # did not claim (both relays that ask for either claim theirs), so
            # this is where the keys go back up if a `continue` ever skipped the
            # release above -- and it is what ends the OFF half of the LOCATING
            # turn's duty cycle for the shop trip, whose WIGGLE branch is the
            # only path that `continue`s past it.
            back_key.set(False, now=now, dry_run=args.dry_run)
            turn_key.set(False, now=now, dry_run=args.dry_run)

            # Homing: arm/disarm cog homing off the active leg's home_target
            # (task cog-hunt legs carry one; every other leg carries None).
            if leg.home_target != armed_home:
                if leg.home_target is None:
                    cog.clear_home_target()
                else:
                    cog.set_home_target(
                        leg.home_target.name,
                        min_level=leg.home_target.min_level,
                        names=leg.home_target.names or None,
                    )
                armed_home = leg.home_target

            apply_directive_keys(controller, directive, perceived, drive)

            base_status = directive.status
            if directive.state == MissionRunner.DRIVING:
                base_status = drive_tick(
                    nav, directive, drive, controller, cog, door_guard,
                    perceived, dry_run=args.dry_run,
                )
            elif directive.state == MissionRunner.ENTERING_TUNNEL:
                entry_status = tunnel_tick(nav, directive, drive, controller)
                if entry_status is not None:
                    base_status = f"{base_status} | {entry_status}"

            render_tick(base_status, leg, task_phase)
    except KeyboardInterrupt:
        stop_reason = "Interrupted."
    except Exception:
        # Say WHAT broke, and say it FIRST. ``stop_reason`` starts life as the
        # bare "Stopped." and every break overwrites it, so that string reaching
        # the console means an exception escaped this loop -- but the finally
        # below then printed it, held the dashboard for 15 s with a dead loop
        # behind it, and only after all that did the interpreter get its turn to
        # print the traceback. A crash was indistinguishable from a clean
        # shutdown followed by a frozen window (FM-22).
        import traceback

        traceback.print_exc()
        crash = traceback.format_exc().strip().splitlines()[-1]
        stop_reason = f"CRASHED: {crash}"
        crashed = True
        # A crash is the incident most worth having video of, and it was the
        # one path that never asked for any: the run that died on FM-51 left
        # its fatal second covered by the 1 fps keyframe stream alone. Every
        # OTHER give-up pins (anomaly, mission failure, reset request), so
        # this is the gap rather than a new policy. `post_s=0` because there
        # is no future to keep -- the loop is over -- and `close()` finalizes
        # a live pin before it closes the event stream, so the ring's last ten
        # seconds reach disk and the `pin` event lands with them.
        pin_moment(f"crashed: {crash}", post_s=0.0)
    finally:
        controller.stop()
        # The controller does not own these two, and a movement key left down is
        # a toon that walks away from -- or spins on the spot at -- wherever the
        # run stopped.
        back_key.release(dry_run=args.dry_run)
        turn_key.release(dry_run=args.dry_run)
        # The iPhone backend owns remote held-key state and a LAN WebSocket
        # server. Always release remote keys and tear the server down, even
        # when a mission exits through an exception or user cancellation.
        if ios_hub is not None:
            try:
                from ttbot.remote.ios_hub import install_hub
                remote_input = input_backends.current()
                if hasattr(remote_input, "release_all"):
                    remote_input.release_all()
            except Exception as cleanup_error:
                print(f"iOS input cleanup warning: {cleanup_error}")
            finally:
                install_hub(None)
                ios_hub.close()
        capture.stop_stream()
        if recorder is not None:
            recorder.close()
        print(stop_reason)
        if visualizer is not None and window is not None and not window.closed:
            # Keep the last dashboard up so a failed run can be inspected;
            # closing the window (or 15 s) dismisses it.
            window.set_image(
                visualizer.render(status=stop_reason.upper()), force=True
            )
            window.set_status(runner.status(), laff=live_laff(),
                              gags=getattr(init_report, "gags", None),
                              phase=stop_reason, laff_floor=args.laff_floor)
            window.set_message(stop_reason, DASH_WARN)
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and not window.closed:
                window.pump()
                time.sleep(0.05)
            window.destroy()
        export_annotated_after_run(args, recorder)
    if crashed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
