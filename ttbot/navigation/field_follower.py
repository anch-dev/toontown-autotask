"""Steer down a ``FlowField``, emitting the follower contract unchanged.

``PathFollower`` answers "how far am I off the line?"; this answers "which way
is downhill from where I am?".  Same output type (``ControlCommand``), same
sign convention (positive ``heading_error`` = steer LEFT), so
``street_runtime.apply_heading_bias``, the avoidance merge identity
``heading_bias := chosen_target_bearing - route_heading_error``, the recorder,
replay and the visualizer are all unaffected -- they consume the command, not
the thing that produced it.

The behavioural difference is what ISN'T here: no projection onto a segment,
no cross-track error, no route to be off.  A tick where cog avoidance pushed
the toon 20 units sideways produces a fresh bearing from the new cell and no
urge whatsoever to return, which is the whole point -- the old follower's
instinct to close a lateral offset is an instinct to walk back toward the cog
that opened it.

The cruise gate is kept, because the reason for it survives the change: near
alignment the bearing still jitters within the deadband and would chatter the
turn keys.  Its test is now field-native -- the current facing must stay on
walkable ground with margin AND actually reduce the cost-to-go -- rather than
an angle against a corridor axis.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, radians, sin

from ttbot.navigation.field_planner import UNREACHABLE, FlowField
from ttbot.navigation.navigation import (
    ControlCommand, game_heading_to_math, signed_angle_error,
)

Point = tuple[float, float]

# Close to PathFollower's defaults so an A/B swaps the planner and little else.
ARRIVAL_RADIUS = 6.0
STEERING_DEADBAND = 8.0
# |error| above which forward is vetoed and the toon rotates in place.
#
# **A WIDE CONE IS A WIDE TURN.** Holding forward while up to `n` degrees off
# means arcing round to the bearing instead of turning onto it, and the arc is
# both longer and further from the road's centre -- the field's cost is already
# clearance-shaped, so its preferred line runs down the middle and a follower
# that arcs spends the arc out by the shopfronts.
#
# 60.0 was inherited unmeasured. Swept PAIRED over all 246 door-to-tunnel pairs
# in the four graphed zones (`tools/sweep_field_follower.py`, which compares
# only the pairs both configs arrive at -- an unpaired total is dominated by
# which drives happened to finish, and reads non-monotonic because of it):
#
#   cone   arrived    median ticks   clearance   pairs ending closer to a wall
#   35     243/246    -30            +0.40       1
#   45     245/246    -16            +0.00       2
#   50     246/246    -10            +0.00       4
#   55     246/246     -6            +0.00       6
#   60     244/246      0             0.00       0     <- was shipped
#   75     245/246     +4            +0.00       21
#   90     246/246     +1            +0.00       21
#
# Monotone in both directions and it settles the question the other way round
# from the obvious guess: TIGHTENING is what costs less time, because the ticks
# saved by not walking the long way round outweigh the ticks spent standing
# still. Widening buys nothing and puts 21 drives nearer a wall.
#
# 50.0 rather than the faster 35/45 because arrivals are the floor: it is the
# tightest value that arrives on ALL 246, which shipped did not (Punchline
# Place 46/48 -> 48/48). Faster on 194 of 244 shared pairs, median -10 ticks,
# p10 -46; the minimum clearance over every drive is unchanged.
#
# NOT verified live, and the one thing simulation cannot see is cogs.
# `street_runtime.apply_heading_bias` re-derives the forward key from THIS
# threshold applied to the avoidance-biased error, so a tighter cone also makes
# the toon square up before walking into a chosen gap. That should be the safe
# direction and it is ~0.1 s of extra pause at the measured 91 deg/s, but the
# live check is an injected cog hunt scored with `tools/ab_nav_report.py`.
STOP_TO_TURN_ANGLE = 50.0
# The bearing lookahead.  Deliberately the same order as GapPlanner's
# ``corridor_probe_distance``: the field and the histogram should be reasoning
# about the same patch of ground, or the route pull points somewhere the wall
# painter has already blocked.
LOOKAHEAD = 10.0
# Two ticks of walking at the measured 20.5 units/s, i.e. how far the toon
# commits to before it can be steered again.
FACING_PROBE_DISTANCE = 5.0
# How far either side of the field bearing the follower will look for a
# heading it can actually walk.  Matches the gap planner's half-window.
ESCAPE_CONE = 100.0
CRUISE_PROBE_DISTANCE = 12.0
CRUISE_WALL_MARGIN = 2.5
CRUISE_HOLD_OFF_DISTANCE = 12.0
# ...but the cone WIDENS again inside this radius of the goal, back to
# something that barely ever stops.  Tightening is only free while there is
# road left to save: close in, the field bearing swings hard for a step of
# displacement, and a tight cone turns every one of those swings into a full
# stop-and-rotate.  Measured on the smallest goals there are -- an interior is
# a room narrower than a street's own arrival radius -- the flat 50 stalls
# `indoor2`'s spawn-to-exit walk outright, at 600 ticks against 29.
# `CRUISE_HOLD_OFF_DISTANCE`'s own radius, because it is the same claim: near
# the goal, do not chase the bearing.
STOP_TO_TURN_NEAR_DISTANCE = 12.0
STOP_TO_TURN_NEAR_ANGLE = 60.0


@dataclass
class FieldFollowerConfig:
    arrival_radius: float = ARRIVAL_RADIUS
    steering_deadband: float = STEERING_DEADBAND
    stop_to_turn_angle: float = STOP_TO_TURN_ANGLE
    stop_to_turn_near_angle: float = STOP_TO_TURN_NEAR_ANGLE
    stop_to_turn_near_distance: float = STOP_TO_TURN_NEAR_DISTANCE
    lookahead: float = LOOKAHEAD
    facing_probe_distance: float = FACING_PROBE_DISTANCE
    escape_cone: float = ESCAPE_CONE
    cruise_probe_distance: float = CRUISE_PROBE_DISTANCE
    cruise_wall_margin: float = CRUISE_WALL_MARGIN
    cruise_hold_off_distance: float = CRUISE_HOLD_OFF_DISTANCE


class FieldFollower:
    """Turn a flow field plus a pose into keys."""

    def __init__(self, region, goal, *, config: FieldFollowerConfig | None = None,
                 field: FlowField | None = None, **field_kwargs):
        self.region = region
        self.goal = (float(goal[0]), float(goal[1]))
        self.config = config or FieldFollowerConfig()
        self.field = field if field is not None else FlowField(region, self.goal,
                                                               **field_kwargs)
        # Kept only so callers that poke at a follower's route for display
        # have something sane; nothing here consumes them.
        self.points = [self.goal]
        self.segment_index = 0
        # Last route distance the field could actually answer.  See update().
        self._last_remaining: float | None = None
        # The stop-to-turn threshold THIS tick, which now depends on how far
        # the goal is.  See the property below for why it is remembered.
        self._stop_to_turn = self.config.stop_to_turn_angle

    # ``street_runtime.apply_heading_bias`` re-derives the keys after merging
    # the avoidance bias and reads these two off the FOLLOWER, not off any
    # config object -- so a follower that keeps them only on ``self.config``
    # crashes the tick the first cog bias fires.  Found live 2026-08-06 on the
    # first Loopy Lane leg.  Exposed as properties rather than copied fields
    # so there is one source of truth and no way for the two to drift.
    @property
    def steering_deadband(self) -> float:
        return self.config.steering_deadband

    @property
    def stop_to_turn_angle(self) -> float:
        """The threshold in force for the LAST ``update``, not a constant.

        It has to be the tick's own value rather than the config's, because
        ``apply_heading_bias`` runs immediately after ``update`` on the same
        tick and re-derives the forward key from it: reading the far-field
        number while the toon is two units from its goal would let avoidance
        hold forward through a turn the follower had just refused, and the two
        authorities disagreeing about one key is what deadlocked this seam
        twice before (see ``update``).
        """
        return self._stop_to_turn

    def _stop_to_turn_for(self, target_distance: float) -> float:
        """Wide close in, tight out on the road.  A step, not a ramp.

        A ramp would need a shape nobody has measured; the two ends are
        measured and the crossover is ``cruise_hold_off_distance``'s own,
        which makes the same claim about the same radius.
        """
        cfg = self.config
        if (cfg.stop_to_turn_near_distance <= 0.0
                or target_distance >= cfg.stop_to_turn_near_distance):
            return cfg.stop_to_turn_angle
        return max(cfg.stop_to_turn_angle, cfg.stop_to_turn_near_angle)

    @property
    def arrival_radius(self) -> float:
        return self.config.arrival_radius

    # -- the follower contract --------------------------------------------

    def update(self, position: Point, game_heading: float) -> ControlCommand:
        target_distance = hypot(position[0] - self.goal[0], position[1] - self.goal[1])
        if target_distance <= self.config.arrival_radius:
            return ControlCommand(False, False, False, True, 0.0, self.goal,
                                  target_distance, 0, route_distance_remaining=0.0)

        remaining = self.field.remaining(position)
        bearing = self.field.bearing_at(position, lookahead=self.config.lookahead)
        if bearing is None:
            # No opinion: off the field entirely, or boxed in.  Aim straight
            # at the goal and let the gap planner and the recovery stack deal
            # with it -- refusing to emit a command would stall the tick, and
            # the runner already has watchdogs for a toon that cannot move.
            bearing = degrees(atan2(self.goal[1] - position[1],
                                    self.goal[0] - position[0]))
            remaining = UNREACHABLE

        current_angle = game_heading_to_math(game_heading)
        error = signed_angle_error(bearing, current_angle)
        self._stop_to_turn = self._stop_to_turn_for(target_distance)
        left = error > self.config.steering_deadband
        right = error < -self.config.steering_deadband
        forward = abs(error) <= self._stop_to_turn

        if (left or right) and forward and self._cruise_gate_passes(
            position, current_angle, target_distance
        ):
            left = right = False

        # Forward is vetoed when the FACING -- not the chosen bearing -- walks
        # into something.  The two differ while the toon is still turning: it
        # rotates ~8 deg a tick but may hold forward at up to
        # ``stop_to_turn_angle``, so a long correction is several ticks of
        # driving partly at the wall.  PathFollower got away with that because
        # its corridor pulled it back to a centreline; a field has no
        # centreline and will happily let the toon graze the buildings.
        #
        # The escape governs whenever the facing is blocked, NOT only when
        # forward was still allowed.  Gating it on ``forward`` splits the tick
        # between two authorities: past ``stop_to_turn_angle`` the follower
        # turned toward the raw field bearing while the geometry only admitted
        # a different one, so the toon alternated between turning left toward
        # the escape and right toward the wall and stood still doing it.
        #
        # A veto ALONE deadlocks too, and that deadlock is subtler: the steering
        # deadband lets the toon settle up to ``steering_deadband`` degrees off
        # the field bearing, and in a tight spot that residual is enough for
        # the probe to clip the wall.  Forward stays vetoed, the toon jitters
        # either side of a bearing it is already happy with, and it never
        # scans anywhere else -- 62 of 242 simulated drives froze exactly like
        # that.  So the veto is paired with a scan for the nearest heading
        # that IS clear, and if nothing within the cone is, it fails OPEN:
        # blocking every direction is how a planner stops driving altogether,
        # which is worse than grazing a building the client will slide along.
        #
        # **AN ESCAPE THE TOON HAS REACHED MUST BECOME THE TICK'S BEARING, NOT
        # A TIE-BREAK ON TOP OF THE FIELD'S** (2026-08-09, the Donald's Dock
        # dock).  The two-authority deadlock above came back through the
        # `<= steering_deadband` branch, which read "we are already pointing at
        # the escape, so do nothing" and then let the field-bearing keys
        # computed further up stand.  Those keys turn AWAY from the escape --
        # that is what made it an escape -- while `forward` stays vetoed by
        # `stop_to_turn_angle`, because the field bearing is still tens of
        # degrees off.  So the toon turns off the escape, the veto fires again,
        # it turns back, and it never takes a step: one authority per half of
        # the cycle, ~0.2 s each.
        #
        # Live 2026-08-09 (`recordings/20260809-011919` +52.1..+57.4 s): on the
        # Donald's Dock quayside in front of the ship, field bearing 355 deg
        # against a facing of 280, the toon alternated LEFT/RIGHT eleven times
        # over four seconds at a pose fixed to the centimetre -- `keys` never
        # once carried `up` -- then drifted north out of the walkable region
        # and fell in the harbour.
        #
        # The cure is to stop having two bearings.  A blocked facing means the
        # field's answer is not walkable FROM HERE, so for this tick the
        # escape IS the bearing: the error, the keys and the lookahead point
        # all come off it, `stop_to_turn_angle` gates forward against it, and
        # reaching it therefore means driving rather than being handed back to
        # the bearing that was refused.  Position changes, the field is asked
        # again from somewhere new, and the loop closes.  Punchline's 4-degree
        # residual (439.7, 63.4) still drives on -- 4 deg is inside both the
        # deadband and the cone -- which is what that case always wanted.
        if not self._facing_is_clear(position, current_angle):
            escape = self._nearest_clear_bearing(position, bearing)
            if escape is None:
                # The whole cone is blocked.  FAIL OPEN, exactly as before:
                # refusing every direction is how a planner stops driving
                # altogether, which is worse than grazing a building the
                # client will slide along.
                pass
            else:
                bearing = escape
                error = signed_angle_error(bearing, current_angle)
                left = error > self.config.steering_deadband
                right = error < -self.config.steering_deadband
                forward = abs(error) <= self._stop_to_turn

        angle = radians(bearing)
        lookahead_point = (position[0] + self.config.lookahead * cos(angle),
                           position[1] + self.config.lookahead * sin(angle))
        return ControlCommand(forward, left, right, False, error, lookahead_point,
                              target_distance, 0,
                              route_distance_remaining=self._progress(remaining,
                                                                     target_distance))

    def _progress(self, remaining, target_distance):
        """The number the runner's no-progress fail-stop reads.

        It must NEVER be the straight-line distance to the goal.  A route that
        leaves before it arrives -- Silly Street heads north-west for 11
        seconds before turning south for the Laughin' Place -- makes the
        straight line GROW by 39 units while the toon drives honestly down it,
        and 20 s of that is a failed mission, a book reset to the playground
        and a 500-unit re-drive.  Measured on the leg that did exactly that:
        the field distance fell monotonically 918 -> 459 while the straight
        line went 483 -> 522 -> 438.  This is the same trap
        ``route_distance_remaining`` was added to ``PathFollower`` for; the
        field follower fell into it through the ``inf`` path.

        So an unanswerable tick reports the LAST distance the field could
        answer -- stale, but on the route and never growing -- and only a
        follower that has never had an answer at all falls back to geometry.
        """
        if remaining is not None and remaining != UNREACHABLE:
            self._last_remaining = float(remaining)
            return self._last_remaining
        if self._last_remaining is not None:
            return self._last_remaining
        return float(target_distance)

    # -- internals ---------------------------------------------------------

    def _facing_is_clear(self, position, current_angle) -> bool:
        """Is there ground under the next couple of steps of the CURRENT facing?

        Short on purpose (``facing_probe_distance``, about two ticks of
        walking): this is a last-resort veto against grazing a wall while
        turning, not a substitute for the gap planner's histogram, which
        probes ten units and owns the real decision.  Making it long would
        have the follower refuse to enter doorways the planner is happily
        steering through.
        """
        cfg = self.config
        if cfg.facing_probe_distance <= 0.0:
            return True
        facing = radians(current_angle)
        dx, dy = cos(facing), sin(facing)
        for frac in (0.5, 1.0):
            probe = (position[0] + frac * cfg.facing_probe_distance * dx,
                     position[1] + frac * cfg.facing_probe_distance * dy)
            if not self.region.contains(probe):
                return False
        return True

    def _nearest_clear_bearing(self, position, desired):
        """The heading closest to ``desired`` whose facing probe is clear.

        Scans outward in both directions so the toon turns the short way, and
        stops at ``escape_cone``: past that the field bearing has stopped
        meaning anything and the gap planner's ±100 deg histogram is the right
        authority.  Returns None when the whole cone is blocked, which the
        caller reads as "fail open".
        """
        cfg = self.config
        step = 10.0
        offset = 0.0
        while offset <= cfg.escape_cone:
            for candidate in ((desired + offset, desired - offset)
                              if offset else (desired,)):
                if self._facing_is_clear(position, candidate):
                    return candidate % 360.0
            offset += step
        return None

    def _cruise_gate_passes(self, position, current_angle, target_distance) -> bool:
        """May a near-aligned turn be suppressed this tick?

        Three conditions, and the third is the one that replaces
        ``PathFollower``'s corridor-axis alignment test: carrying straight on
        must not make the route longer.  A field has no axis to be aligned
        with, but it does know the cost of where you are about to be, which
        is the question the axis test was approximating.
        """
        cfg = self.config
        if cfg.cruise_probe_distance <= 0.0:
            return False
        if target_distance <= cfg.cruise_hold_off_distance:
            return False
        facing = radians(current_angle)
        dx, dy = cos(facing), sin(facing)
        mid = (position[0] + 0.5 * cfg.cruise_probe_distance * dx,
               position[1] + 0.5 * cfg.cruise_probe_distance * dy)
        end = (position[0] + cfg.cruise_probe_distance * dx,
               position[1] + cfg.cruise_probe_distance * dy)
        if not (self.region.contains(mid) and self.region.contains(end)):
            return False
        if self.region.boundary_margin(end) < cfg.cruise_wall_margin:
            return False
        here = self.field.cost_at(position)
        ahead = self.field.cost_at(end)
        if not (ahead < here):
            return False
        return True

    def walkable_areas(self, command):
        """The gap planner's walkable set: the whole zone.

        This one line is the entire cog-avoidance integration.  GapPlanner
        builds its wall histogram from any(area.contains(p) for area in
        context.walkable) and never looks inside an area, so handing it the
        region instead of two drawn rectangles changes what it SEES and
        nothing about what it does -- the histogram, the gap scoring, the
        homing lane clearing and AvoidanceState are untouched.  What
        changes is that a gap over the far sidewalk is now a real gap.
        """
        return (self.region,)

    # -- for the dashboard -------------------------------------------------

    def route_preview(self, position, step=6.0, limit=120):
        """The line the field would walk from here; drawing only."""
        return self.field.trace(position, step=step, limit=limit)
