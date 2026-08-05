"""Bearing-space gap planner: blocked wedges in, steering target out.

Pure logic — no game, capture, or inference imports — replacing the old
signed-threat-sum steering bias (see ``cog_avoidance``). The planner builds a
fixed-bin histogram over candidate headings relative to the toon's current
facing, paints *blocked wedges* into it from three sources, then picks the
free gap whose steering target is closest to the route pull:

* **Cog detections** (live and ghost) — screen-space only: horizontal center
  offset maps to a bearing via an assumed camera FOV, and the wedge widens
  with proximity because cogs are physically wide (the FM-7 finding). A
  ``blocking`` threat, or one above ``hard_wedge_threat``, paints a *hard*
  wedge; softer threats accumulate cost and block once ``block_cost_threshold``
  is reached, so mild threats still bow the path outward early.
* **Corridor walls** (needs :class:`SteeringContext`) — candidate bearings
  whose short forward probe leaves the walkable set are blocked, so an
  avoidance arc can never aim out of the street (the FM-8 escape was
  corridor-blind).
* **Shop doors** (needs :class:`SteeringContext`) — world-space keep-out
  wedges around nearby non-target doors, replacing the old escape-side
  shaping. The final key-level door veto in ``door_avoidance`` still applies
  downstream; wedges make the *choice* door-aware, the veto stays the last
  irreversible word.

Structural properties the old algorithm needed patches for (FM-4) hold by
construction here: a blocked wedge is simply never a candidate, so the
planner cannot command a bearing inside a threat; gaps whose target requires
sweeping the facing through a hard wedge pay a crossing penalty, so the
rotation itself does not aim through danger; a veto wedge (blocking cog,
wall, door) covering dead ahead blocks the forward key until rotation clears
it; and when no gap exists at all the planner commands a definite rotation
direction — never a key-free freeze.

Sign convention matches ``PathFollower``: positive bearings/errors steer
LEFT. A cog on the right half of the screen (positive offset) paints a
negative-bearing wedge, so the surviving gaps — and the chosen target — sit
at positive bearings: steer left, away from it.

Gap commitment: the chosen gap is sticky. The planner keeps steering into the
committed gap until it disappears or a rival gap beats it by
``switch_margin_degrees``, so single-bin detection flicker never flips the
maneuver side (this also inherits the job of the old escape-arc latch).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, radians, sin
from typing import Protocol, Sequence

from ttbot.navigation.navigation import (
    CorridorArea,
    NodeArea,
    Point,
    game_heading_to_math,
    signed_angle_error,
)


class BearingThreat(Protocol):
    """What the planner needs from a detection threat (duck-typed so this
    module never imports from ``cog_avoidance``; the dependency runs the
    other way)."""

    offset: float  # horizontal center offset: -0.5 left edge .. +0.5 right
    proximity: float  # 0..1 closeness weight (tag height ramp)
    threat: float  # scalar threat weight (ghosts arrive pre-decayed)
    blocking: bool  # close-and-central: always a hard wedge
    # Optional (read via getattr, default False): when True this detection is
    # the HOMING target — the planner paints no wedge for it and pulls the
    # steering target toward its bearing instead of the route. Duck-typed so
    # threats that predate homing (e.g. test fakes) are treated as non-targets.
    # is_home_target: bool


@dataclass(frozen=True)
class SteeringContext:
    """World-space pose and geometry for one planning tick.

    ``route_heading_error`` is the *unbiased* follower heading error (signed
    degrees, positive = steer left): the bearing from the current facing to
    the follower's softened lookahead point. ``walkable`` is the set of areas
    the toon may occupy near its current route segment (corridors and node
    squares); ``door_positions`` are world coordinates of nearby non-target
    shop doors.
    """

    position: Point
    heading: float  # game heading degrees (0 = +Y, clockwise)
    route_heading_error: float
    walkable: tuple[CorridorArea | NodeArea, ...]
    door_positions: tuple[Point, ...] = ()


@dataclass(frozen=True)
class GapDecision:
    """One tick of gap selection.

    ``target_bearing`` is the chosen heading error (signed degrees, positive
    = left). While ``blocked`` it points at the nearest free bin in the
    commanded rotation direction (or the span edge when nothing is free) —
    informational, since the caller holds a pure rotation. ``raw_target_
    bearing`` is the tick's ideal choice before gap-commit hysteresis.
    ``turn_direction`` is the mandatory rotation side while blocked (+1 left,
    -1 right), 0 otherwise.

    ``forward_blocked`` is True while the DEAD-AHEAD bin is painted by a
    veto source — a ``blocking`` cog threat (close and in the widened
    center lane), a corridor wall, or a door: walking forward right now
    would walk into it, so the caller must stop forward and rotate first.
    Forward returns by geometry the moment rotation carries the facing out
    of the veto wedge (this replaces the old escape-margin machinery).
    Soft/hard threat wedges below the blocking bar redirect the target but
    never veto forward.

    ``gaps`` lists the free intervals in degrees for telemetry/HUD.
    ``context_used`` records whether corridor/door geometry participated
    (False = cogs-only degraded mode).

    ``homing_locked`` is True while a HOMING target is present in the threats
    (the planner painted no wedge for it and pulled toward it instead of the
    route); ``homing_target_bearing`` is that target's bearing (signed
    degrees, positive = left) or ``None`` when not homing. Both default so
    every pre-homing construction / recording stays valid.
    """

    target_bearing: float
    raw_target_bearing: float
    blocked: bool
    forward_blocked: bool
    turn_direction: float
    gaps: tuple[tuple[float, float], ...]
    context_used: bool
    homing_locked: bool = False
    homing_target_bearing: float | None = None


class GapPlanner:
    """Stateful fixed-bin gap planner with commit hysteresis.

    Parameters
    ----------
    horizontal_fov_degrees:
        Assumed horizontal camera field of view: a tag at screen offset
        ``o`` (±0.5 = frame edge) sits at bearing ``-o * fov`` relative to
        the facing. Approximate by design — the old algorithm made the same
        offset≈bearing assumption implicitly.
    bin_width_degrees / span_degrees:
        Histogram geometry: bins of ``bin_width`` covering
        ``[-span, +span]`` around the current facing.
    cog_wedge_base_degrees / cog_wedge_widen_degrees:
        Cog wedge half-width = ``base + widen * proximity``: a distant tag
        blocks a narrow slice, a point-blank one blocks base+widen degrees
        to each side (cogs are wide; FM-7). The default point-blank half
        width (30 degrees) covers the old proximity-widened block lane
        (offset 0.32 at FOV 70 = 22.4 degrees) plus the wedge base.
    hard_wedge_threat:
        Threat at or above which a wedge is hard regardless of the
        ``blocking`` flag.
    block_cost_threshold:
        Accumulated soft cost at which a bin counts as blocked for gap
        extraction. Plays the role of the old engage threshold: threats
        below it leave steering untouched.
    corridor_probe_distance:
        Forward probe length (world units) for corridor-wall blocking; the
        probe midpoint must be walkable too. Below the follower's lookahead
        (18) so wall wedges constrain the maneuver, not the route.
    door_clearance_units / door_wedge_max_distance:
        Door wedge half-width is the angle subtended by ``clearance`` at
        the door's distance; doors beyond ``max_distance`` are ignored
        (matches the DoorGuard radius).
    min_gap_width_degrees:
        Free runs narrower than this are not admissible gaps.
    home_clearance_degrees:
        Width of the window around a HOMING target's bearing that is cleared
        of every wedge -- wall, door and other cogs alike -- so a lane to the
        target always exists. Skipping only the target's own cog wedge was
        not enough: the corridor wall and shop doors kept painting over it,
        which is FM-14's second half (the toon avoided a cog dead ahead
        whenever the shuttle waypoint or a storefront was behind it). Widened
        at use to at least one bin over ``min_gap_width_degrees``, since a
        narrower lane is not an admissible gap and could not be steered
        through.
    gap_margin_degrees:
        The steering target keeps this much clearance from a gap's edges
        (gaps narrower than twice the margin steer at their center).
    switch_margin_degrees:
        A rival gap must beat the committed gap's route-closeness score by
        this much before the planner switches gaps.
    crossing_penalty:
        Score penalty per degree of HARD wedge the facing must sweep
        through while rotating from dead ahead to a gap's target. Reaching
        a gap on the far side of a threat means pointing (and possibly
        driving) at the threat for the whole rotation, so a same-side gap
        wins unless the far side is overwhelmingly better — the FM-4
        "never turn toward the threat" rule as a preference the geometry
        enforces instead of a bolted-on key veto.
    """

    def __init__(
        self,
        *,
        horizontal_fov_degrees: float = 70.0,
        bin_width_degrees: float = 2.5,
        span_degrees: float = 100.0,
        cog_wedge_base_degrees: float = 8.0,
        cog_wedge_widen_degrees: float = 22.0,
        hard_wedge_threat: float = 0.35,
        block_cost_threshold: float = 0.08,
        corridor_probe_distance: float = 10.0,
        door_clearance_units: float = 6.0,
        door_wedge_max_distance: float = 13.0,
        min_gap_width_degrees: float = 12.0,
        gap_margin_degrees: float = 6.0,
        switch_margin_degrees: float = 15.0,
        crossing_penalty: float = 2.0,
        home_clearance_degrees: float = 16.0,
    ) -> None:
        if bin_width_degrees <= 0.0 or span_degrees <= 0.0:
            raise ValueError("bin_width_degrees and span_degrees must be positive")
        if span_degrees < bin_width_degrees:
            raise ValueError("span_degrees must be at least one bin wide")
        if horizontal_fov_degrees <= 0.0:
            raise ValueError("horizontal_fov_degrees must be positive")
        if hard_wedge_threat <= 0.0 or block_cost_threshold <= 0.0:
            raise ValueError("threat thresholds must be positive")
        if min_gap_width_degrees <= 0.0:
            raise ValueError("min_gap_width_degrees must be positive")
        if home_clearance_degrees <= 0.0:
            raise ValueError("home_clearance_degrees must be positive")
        if gap_margin_degrees < 0.0 or switch_margin_degrees < 0.0:
            raise ValueError("margins must be non-negative")
        if crossing_penalty < 0.0:
            raise ValueError("crossing_penalty must be non-negative")
        if corridor_probe_distance <= 0.0:
            raise ValueError("corridor_probe_distance must be positive")
        if door_clearance_units <= 0.0 or door_wedge_max_distance <= 0.0:
            raise ValueError("door geometry must be positive")
        self.horizontal_fov_degrees = horizontal_fov_degrees
        self.bin_width_degrees = bin_width_degrees
        self.span_degrees = span_degrees
        self.cog_wedge_base_degrees = cog_wedge_base_degrees
        self.cog_wedge_widen_degrees = cog_wedge_widen_degrees
        self.hard_wedge_threat = hard_wedge_threat
        self.block_cost_threshold = block_cost_threshold
        self.corridor_probe_distance = corridor_probe_distance
        self.door_clearance_units = door_clearance_units
        self.door_wedge_max_distance = door_wedge_max_distance
        self.min_gap_width_degrees = min_gap_width_degrees
        self.gap_margin_degrees = gap_margin_degrees
        self.switch_margin_degrees = switch_margin_degrees
        self.crossing_penalty = crossing_penalty
        self.home_clearance_degrees = home_clearance_degrees
        count = int(round(2.0 * span_degrees / bin_width_degrees)) + 1
        self._centers = tuple(
            -span_degrees + index * bin_width_degrees for index in range(count)
        )
        self._center_index = min(
            range(count), key=lambda index: abs(self._centers[index])
        )
        self.reset()

    def reset(self) -> None:
        """Forget the committed gap and any blocked-rotation direction."""
        self._committed_target: float | None = None
        self._turn_direction = 0.0

    # ------------------------------------------------------------------
    # Wedge painting
    # ------------------------------------------------------------------

    def _paint(
        self,
        cost: list[float],
        hard: list[bool],
        veto: list[bool],
        center: float,
        half_width: float,
        weight: float,
        is_hard: bool,
        is_veto: bool,
    ) -> None:
        low = center - half_width
        high = center + half_width
        for index, bearing in enumerate(self._centers):
            if low <= bearing <= high:
                cost[index] += weight
                if is_hard:
                    hard[index] = True
                if is_veto:
                    veto[index] = True

    def _paint_cogs(
        self,
        cost: list[float],
        hard: list[bool],
        veto: list[bool],
        threats: Sequence[BearingThreat],
    ) -> None:
        for threat in threats:
            if getattr(threat, "is_home_target", False):
                # The homing target is what we WANT to walk into: never paint
                # its wedge (no cost, no hard, no forward veto). Other cogs,
                # walls and doors still paint, so obstacles on the way in are
                # avoided and only the target's own dead-ahead block is
                # relaxed.
                continue
            if threat.threat <= 0.0 and not threat.blocking:
                continue
            center = -threat.offset * self.horizontal_fov_degrees
            half_width = (
                self.cog_wedge_base_degrees
                + self.cog_wedge_widen_degrees
                * min(1.0, max(0.0, threat.proximity))
            )
            self._paint(
                cost,
                hard,
                veto,
                center,
                half_width,
                max(0.0, threat.threat),
                threat.blocking or threat.threat >= self.hard_wedge_threat,
                threat.blocking,
            )

    def _clear_home_lane(
        self,
        cost: list[float],
        hard: list[bool],
        veto: list[bool],
        home_bearing: float,
    ) -> None:
        """Free a lane to the homing target from EVERY painter.

        Exempting the target's own cog wedge is not enough. The corridor wall
        and the shop doors are painted from the route graph, and both routinely
        cover a cog the bot is trying to walk into:

        * the graphed corridor is a narrow band along the route, while cogs
          wander the whole street and the wall probe only reaches 10 units --
          so approaching the shuttle waypoint at a corridor's END makes the
          forward bins unwalkable and the target unreachable, which is why the
          toon "avoided a cog right in front of it whenever it was about to
          turn";
        * a cog standing in front of a storefront sits inside that door's hard
          wedge, and Loopy Lane is lined with storefronts.

        A cog is standing at that bearing, so the lane is walkable by
        demonstration -- better evidence than a corridor polygon drawn for
        route-following. What this does NOT relax is the irreversible part:
        ``door_avoidance``'s key-level veto runs after the planner and still
        owns doormat capture (FM-8), and the stall watchdog still backstops a
        target that turns out to be behind real geometry.
        """
        # Widened to whatever the gap extractor will actually admit, rather
        # than trusted to be wide enough: a caller who raises
        # min_gap_width_degrees should not have to know homing exists.
        half = (
            max(
                self.home_clearance_degrees,
                self.min_gap_width_degrees + self.bin_width_degrees,
            )
            / 2.0
        )
        for index, bearing in enumerate(self._centers):
            if abs(bearing - home_bearing) <= half:
                cost[index] = 0.0
                hard[index] = False
                veto[index] = False

    def _wall_blocks(self, context: SteeringContext) -> list[bool] | None:
        """Per-bin corridor-wall blocking; None means walls are unknowable.

        Fail-open cases: no walkable areas supplied, or the toon's position
        reads as outside every area (OCR noise, off-graph start) so every
        probe would fail — blocking everything would deadlock the planner on
        bad data, which is worse than flying wall-blind for a tick.
        """
        if not context.walkable:
            return None
        origin = context.position
        facing = game_heading_to_math(context.heading)

        def walkable(point: Point) -> bool:
            return any(area.contains(point) for area in context.walkable)

        blocks: list[bool] = []
        for bearing in self._centers:
            angle = radians(facing + bearing)
            ux, uy = cos(angle), sin(angle)
            end = (
                origin[0] + self.corridor_probe_distance * ux,
                origin[1] + self.corridor_probe_distance * uy,
            )
            middle = (
                origin[0] + 0.5 * self.corridor_probe_distance * ux,
                origin[1] + 0.5 * self.corridor_probe_distance * uy,
            )
            blocks.append(not (walkable(end) and walkable(middle)))
        if all(blocks):
            return None
        return blocks

    def _paint_doors(
        self,
        cost: list[float],
        hard: list[bool],
        veto: list[bool],
        context: SteeringContext,
    ) -> None:
        facing = game_heading_to_math(context.heading)
        for door in context.door_positions:
            dx = door[0] - context.position[0]
            dy = door[1] - context.position[1]
            span = hypot(dx, dy)
            if span <= 0.0 or span > self.door_wedge_max_distance:
                continue
            bearing = signed_angle_error(degrees(atan2(dy, dx)), facing)
            half_width = degrees(atan2(self.door_clearance_units, span))
            self._paint(cost, hard, veto, bearing, half_width, 0.0, True, True)

    # ------------------------------------------------------------------
    # Gap extraction and selection
    # ------------------------------------------------------------------

    def _free_gaps(self, blocked: Sequence[bool]) -> list[tuple[float, float]]:
        """Free intervals (degrees, inclusive of bin extents) wide enough
        to be admissible gaps."""
        gaps: list[tuple[float, float]] = []
        run_start: int | None = None
        for index in range(len(blocked) + 1):
            open_bin = index < len(blocked) and not blocked[index]
            if open_bin and run_start is None:
                run_start = index
            elif not open_bin and run_start is not None:
                width = (index - run_start) * self.bin_width_degrees
                if width >= self.min_gap_width_degrees:
                    gaps.append(
                        (
                            self._centers[run_start] - self.bin_width_degrees / 2.0,
                            self._centers[index - 1] + self.bin_width_degrees / 2.0,
                        )
                    )
                run_start = None
        return gaps

    def _gap_target(self, gap: tuple[float, float], route_bearing: float) -> float:
        low = gap[0] + self.gap_margin_degrees
        high = gap[1] - self.gap_margin_degrees
        if low > high:
            return (gap[0] + gap[1]) / 2.0
        return min(high, max(low, route_bearing))

    def _blocked_decision(
        self,
        blocked: Sequence[bool],
        cost: Sequence[float],
        forward_blocked: bool,
        context_used: bool,
        raw_target: float,
        home_bearing: float | None = None,
    ) -> GapDecision:
        """No admissible gap: command a definite rotation, never a freeze.

        Rotate toward the nearest free bin (free space too narrow to enter
        still marks where openness is), preferring the side already being
        turned to; with no free bins at all, rotate toward the cheaper side.
        """
        free = [index for index, closed in enumerate(blocked) if not closed]
        direction = 0.0
        target = None
        if free:
            if self._turn_direction != 0.0:
                same_side = [
                    index
                    for index in free
                    if self._centers[index] * self._turn_direction > 0.0
                ]
                if same_side:
                    nearest = min(same_side, key=lambda i: abs(self._centers[i]))
                    direction = self._turn_direction
                    target = self._centers[nearest]
            if direction == 0.0:
                nearest = min(free, key=lambda i: abs(self._centers[i]))
                target = self._centers[nearest]
                direction = 1.0 if target > 0.0 else -1.0 if target < 0.0 else 0.0
        if direction == 0.0:
            left_cost = sum(
                value for value, bearing in zip(cost, self._centers) if bearing > 0.0
            )
            right_cost = sum(
                value for value, bearing in zip(cost, self._centers) if bearing < 0.0
            )
            if left_cost < right_cost:
                direction = 1.0
            elif right_cost < left_cost:
                direction = -1.0
            else:
                direction = self._turn_direction or 1.0
        if target is None:
            target = direction * self.span_degrees
        self._turn_direction = direction
        self._committed_target = None
        return GapDecision(
            target_bearing=target,
            raw_target_bearing=raw_target,
            blocked=True,
            forward_blocked=forward_blocked,
            turn_direction=direction,
            gaps=(),
            context_used=context_used,
            homing_locked=home_bearing is not None,
            homing_target_bearing=home_bearing,
        )

    def plan(
        self,
        threats: Sequence[BearingThreat],
        context: SteeringContext | None,
    ) -> GapDecision:
        """Fold one tick of threats (live + ghost) into a steering target."""
        count = len(self._centers)
        cost = [0.0] * count
        hard = [False] * count
        veto = [False] * count
        self._paint_cogs(cost, hard, veto, threats)
        # Homing: if a threat is flagged the target, its wedge was skipped
        # above and its bearing becomes the pull, overriding the route.
        home_bearing: float | None = None
        for threat in threats:
            if getattr(threat, "is_home_target", False):
                home_bearing = -threat.offset * self.horizontal_fov_degrees
                break
        context_used = False
        route_bearing = 0.0
        if context is not None:
            wall_blocks = self._wall_blocks(context)
            if wall_blocks is not None:
                hard = [flag or wall for flag, wall in zip(hard, wall_blocks)]
                veto = [flag or wall for flag, wall in zip(veto, wall_blocks)]
            self._paint_doors(cost, hard, veto, context)
            context_used = True
            route_bearing = min(
                self.span_degrees, max(-self.span_degrees, context.route_heading_error)
            )
        if home_bearing is not None:
            route_bearing = min(
                self.span_degrees, max(-self.span_degrees, home_bearing)
            )
            # After every painter, so the lane survives walls and doors too --
            # and before forward_blocked is read, so walking IN is allowed.
            self._clear_home_lane(cost, hard, veto, route_bearing)
        forward_blocked = veto[self._center_index]

        blocked = [
            hard[index] or cost[index] >= self.block_cost_threshold
            for index in range(count)
        ]
        gaps = self._free_gaps(blocked)
        if not gaps:
            raw_target = route_bearing
            return self._blocked_decision(
                blocked, cost, forward_blocked, context_used, raw_target,
                home_bearing,
            )

        def sweep_cost(target: float) -> float:
            """Degrees of hard wedge the facing crosses rotating 0 -> target."""
            low, high = min(0.0, target), max(0.0, target)
            return self.bin_width_degrees * sum(
                1
                for index, bearing in enumerate(self._centers)
                if low < bearing < high and hard[index]
            )

        def score(gap: tuple[float, float]) -> tuple[float, float]:
            target = self._gap_target(gap, route_bearing)
            # Route closeness plus the penalty for sweeping the facing
            # through hard wedges to get there; tie-break by absolute
            # bearing so mirror-image situations are deterministic.
            return (
                abs(target - route_bearing)
                + self.crossing_penalty * sweep_cost(target),
                abs(target),
            )

        best = min(gaps, key=lambda gap: (*score(gap), -self._gap_target(gap, route_bearing)))
        raw_target = self._gap_target(best, route_bearing)

        chosen = best
        if self._committed_target is not None:
            committed = next(
                (
                    gap
                    for gap in gaps
                    if gap[0] <= self._committed_target <= gap[1]
                ),
                None,
            )
            if committed is not None and committed != best:
                if score(best)[0] + self.switch_margin_degrees > score(committed)[0]:
                    chosen = committed
        target = self._gap_target(chosen, route_bearing)
        self._committed_target = target
        self._turn_direction = 0.0
        return GapDecision(
            target_bearing=target,
            raw_target_bearing=raw_target,
            blocked=False,
            forward_blocked=forward_blocked,
            turn_direction=0.0,
            gaps=tuple(gaps),
            context_used=context_used,
            homing_locked=home_bearing is not None,
            homing_target_bearing=home_bearing,
        )
