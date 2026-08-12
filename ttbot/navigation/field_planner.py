"""Route planning as a FIELD over the walkable area, not a line through it.

A graph route is a polyline, and a polyline has a lateral error: every unit
the toon is pushed sideways -- by a cog, by a corner, by the follower's own
±15-20 unit working envelope -- is an error the follower then works to undo.
That is exactly the wrong reflex when the thing that pushed you sideways was
a cog you are trying not to walk into, and it is why the graph schema grew
node ``area_size`` and edge ``width``: rectangles are a way of saying "this
much deviation is free".

This says it properly.  ``FlowField`` runs a Dijkstra out from the GOAL over
every walkable cell in the zone, so every cell carries a cost-to-go and
therefore a direction.  There is no route to deviate from: displacement is
free by construction, needs no re-plan, and produces no cross-track term
pulling the toon back into whatever pushed it.  The toon uses the whole
street because the whole street is planned.

**The cost is shaped, or the field is just a shortest path and hugs corners.**
Step cost rises as clearance falls (``wall_weight`` at zero clearance, 1.0
beyond ``wall_comfort``), so the cheap line runs down the middle of the road
while the sidewalks stay available at a mild premium.  That is the difference
between "the toon may use the whole street" and "the toon will scrape the
buildings", and it is one multiplier rather than a steering rule.

**The field runs at the collision grid's resolution, and coarsening it is a
trap.**  A 2-unit field is 4x cheaper (110 ms against 400) for a bearing
identical to within a degree, which looks free -- but down-sampling has to
take the block MINIMUM or it bridges walls thinner than the stride, and a
block minimum is an erosion.  The region is ALREADY inset by the toon radius,
so a passage that survives into it is exactly wide enough; eroding again
closes real ones.  On the TTC playground stride 2 severed the Gag Shop door
and the Goofy Speedway tunnel from the rest of the zone.  400 ms once per leg
is the cheaper mistake.

Pure: numpy, stdlib and ``world_region``.  No cv2 on the query path, no game.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

# Beyond this much room, a cell is "open" and costs nothing extra.  Six units
# is about a lane: it keeps the field off the kerb without making the middle
# of a 20-unit street preferable to the side of it.
WALL_COMFORT = 6.0
# Step-cost multiplier at zero clearance.  Big enough that the natural line
# leaves the buildings alone, small enough that squeezing past a cog on the
# sidewalk still beats a detour.
WALL_WEIGHT = 3.0
FIELD_CELL = 1.0
UNREACHABLE = float("inf")

_NEIGHBOURS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
               (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
               (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]


def _block_min(grid, stride):
    """Down-sample by taking the minimum of each stride x stride block."""
    if stride <= 1:
        return grid.copy()
    h, w = grid.shape
    hh, ww = (h // stride) * stride, (w // stride) * stride
    if hh == 0 or ww == 0:
        return grid.copy()
    blocks = grid[:hh, :ww].reshape(hh // stride, stride, ww // stride, stride)
    return blocks.min(axis=(1, 3))


def hazard_cost(region, points, radius=14.0, weight=40.0):
    """A step-cost bump around places the toon must not wander onto.

    A COST, never a hole.  The fishing dock is the case that forced this: the
    boards around the TTC pod are ordinary walkable ground, and a toon that
    strays onto them opens the fishing UI, which covers the F1 panel -- the
    run then reads as a lost toon.  The graph never had the problem because a
    drawn corridor simply did not go there; a field plans the whole zone, so
    it has to be told.

    Punching a hole would be the obvious fix and it is the wrong one: a
    keep-out big enough to cover the boards can also sever a walkway, and a
    severed zone is an unroutable leg.  A large finite cost makes the field
    route around the dock whenever any alternative exists and walk over it
    rather than give up when none does.  ``weight`` is per cell, so at 40 a
    detour of up to ~40 cells is preferred to each single cell crossed.
    """
    grid = np.zeros(region.mask.shape, dtype=np.float64)
    if not points:
        return grid
    ox, oy = region.origin
    cell = region.cell
    rows, cols = grid.shape
    span = int(math.ceil(radius / cell))
    for (px, py) in points:
        cx = int((px - ox) / cell)
        cy = int((py - oy) / cell)
        r0, r1 = max(0, cy - span), min(rows, cy + span + 1)
        c0, c1 = max(0, cx - span), min(cols, cx + span + 1)
        if r0 >= r1 or c0 >= c1:
            continue
        yy = (np.arange(r0, r1)[:, None] - cy) * cell
        xx = (np.arange(c0, c1)[None, :] - cx) * cell
        inside = (yy * yy + xx * xx) <= radius * radius
        grid[r0:r1, c0:c1] = np.where(inside, weight, grid[r0:r1, c0:c1])
    return grid


class FieldUnreachable(RuntimeError):
    """The goal cannot be reached from anywhere the toon might stand."""


class FlowField:
    """Cost-to-go from every walkable cell to one goal."""

    def __init__(self, region, goal, *, cell=FIELD_CELL,
                 wall_comfort=WALL_COMFORT, wall_weight=WALL_WEIGHT,
                 extra_cost=None):
        self.region = region
        self.goal = (float(goal[0]), float(goal[1]))
        self.cell = float(cell)
        self.stride = max(1, int(round(self.cell / region.cell)))
        self.cell = region.cell * self.stride

        # Block-MINIMUM, not subsampling.  Taking every Nth cell asks whether
        # one sampled point is walkable and silently bridges any wall thinner
        # than the stride -- which would let the field route a leg straight
        # through a building's façade and hand the follower a bearing into it.
        # The minimum keeps a coarse cell only when the whole block is clear,
        # so the field can only ever be more conservative than the collision
        # raster it is built from.
        self.mask = _block_min(region.mask, self.stride)
        clearance = _block_min(region._clearance, self.stride)
        self.shape = self.mask.shape

        # Per-cell traversal multiplier: 1.0 in the open, wall_weight against
        # a wall, linear between.
        crowding = np.clip((wall_comfort - clearance) / max(wall_comfort, 1e-6), 0.0, 1.0)
        self.step_cost = 1.0 + (wall_weight - 1.0) * crowding
        if extra_cost is not None:
            self.step_cost = self.step_cost + _block_min(extra_cost, self.stride)
        self.step_cost = np.where(self.mask > 0, self.step_cost, np.inf)

        self.field = self._dijkstra(self.goal)

    # -- grid helpers ------------------------------------------------------

    def to_cell(self, point):
        ox, oy = self.region.origin
        return (int((point[1] - oy) / self.cell), int((point[0] - ox) / self.cell))

    def to_world(self, row, col):
        ox, oy = self.region.origin
        return (ox + (col + 0.5) * self.cell, oy + (row + 0.5) * self.cell)

    def _in_bounds(self, row, col):
        return 0 <= row < self.shape[0] and 0 <= col < self.shape[1]

    def _walkable_cell(self, row, col):
        return self._in_bounds(row, col) and self.mask[row, col] > 0

    def _seed_cell(self, point):
        """The goal's cell, nudged to walkable ground if it sits on an edge.

        A door approach or tunnel mouth can land within half a cell of the
        boundary, and seeding Dijkstra on a blocked cell yields a field that
        is infinite everywhere -- an unreachable goal that is actually one
        cell from the pavement.
        """
        row, col = self.to_cell(point)
        if self._walkable_cell(row, col):
            return (row, col)
        near = self.region.nearest_walkable(point, max_radius=8.0)
        if near is None:
            return None
        row, col = self.to_cell(near)
        return (row, col) if self._walkable_cell(row, col) else None

    # -- the solve ---------------------------------------------------------

    def _dijkstra(self, goal):
        seed = self._seed_cell(goal)
        if seed is None:
            raise FieldUnreachable(f"goal {goal} is not on walkable ground")
        h, w = self.shape
        field = np.full(self.shape, UNREACHABLE, dtype=np.float64)
        # True geometric length of the cheapest path, carried alongside the
        # shaped cost.  The runner's no-progress fail-stop reads this as
        # "distance remaining", and the shaped cost is up to wall_weight times
        # the distance -- monotone, but not a length, and reporting it as one
        # would make every leg look longer than it is.
        length = np.full(self.shape, UNREACHABLE, dtype=np.float64)
        cost = self.step_cost
        field[seed] = 0.0
        length[seed] = 0.0
        heap = [(0.0, seed[0], seed[1])]
        push, pop = heapq.heappush, heapq.heappop
        while heap:
            dist, row, col = pop(heap)
            if dist > field[row, col]:
                continue
            here = cost[row, col]
            for dr, dc, length_step in _NEIGHBOURS:
                r, c = row + dr, col + dc
                if r < 0 or r >= h or c < 0 or c >= w:
                    continue
                there = cost[r, c]
                if there == np.inf:
                    continue
                # Trapezoidal: crossing between two cells pays the mean of
                # their multipliers, so a single cheap cell beside a wall
                # cannot tunnel a route through the expensive band.
                nxt = dist + length_step * self.cell * 0.5 * (here + there)
                if nxt < field[r, c]:
                    field[r, c] = nxt
                    length[r, c] = length[row, col] + length_step * self.cell
                    push(heap, (nxt, r, c))
        self.length = length
        return field

    # -- queries -----------------------------------------------------------

    def cost_at(self, point) -> float:
        row, col = self.to_cell(point)
        if not self._in_bounds(row, col):
            return UNREACHABLE
        return float(self.field[row, col])

    def reachable(self, point) -> bool:
        return math.isfinite(self.cost_at(point))

    #: How far ``nearest_reachable`` will look for ground the field can route
    #: from.  **60, and the number is the Donald's Dock playground's own**
    #: (2026-08-09, live): *Back to Playground* lands the toon at
    #: ``(-22.0, 13.0)``, which is inside a **29.5 sq unit island** of a region
    #: whose routable body is 34,877 -- and the island's nearest routable
    #: neighbour is **43.9 units** away, so the old 30 found nothing, the snap
    #: returned None and every resumed leg in that hood failed to plan.  The
    #: cost of looking further is a longer blind walk toward ground the region
    #: got wrong; the cost of not looking is the leg, and then the run.
    SNAP_RADIUS = 60.0

    def nearest_reachable(self, point, max_radius: float = SNAP_RADIUS):
        """The closest cell this field can actually route FROM, or None.

        ``WalkableRegion.nearest_walkable`` answers a different question --
        *is this cell walkable* -- and the two come apart exactly where it
        matters.  For a pose in a walkable POCKET the goal cannot be reached
        from, that method is a NO-OP: the point is walkable, so it hands the
        point straight back, and the caller is left with nowhere to go but
        refuse the leg.

        Live 2026-08-09, and it cost a run: a wedge recovery left the toon on
        a one-cell strip of Donald's Dock shore that the water cut had pinched
        off.  The mask said walkable, the field said unreachable, the snap
        returned the pose unchanged, and ``plan_leg`` fell back to a graph
        planner that has no Donald's Dock graph -- so the leg failed, and the
        reset chain spent forty seconds on ground the toon could have stepped
        off.  Reachability is the field's own question, so the field answers
        it, and it is answered against ``self.field`` rather than the mask so
        a pocket can never satisfy it.
        """
        if self.reachable(point):
            return point
        row, col = self.to_cell(point)
        steps = int(math.ceil(max_radius / self.cell))
        for radius in range(1, steps + 1):
            best, best_d2 = None, None
            for dr in range(-radius, radius + 1):
                edge = abs(dr) == radius
                cols = (range(-radius, radius + 1) if edge
                        else (-radius, radius))
                for dc in cols:
                    r, c = row + dr, col + dc
                    if not self._in_bounds(r, c):
                        continue
                    if not math.isfinite(float(self.field[r, c])):
                        continue
                    world = self.to_world(r, c)
                    d2 = (world[0] - point[0]) ** 2 + (world[1] - point[1]) ** 2
                    if best_d2 is None or d2 < best_d2:
                        best, best_d2 = world, d2
            # Ring by ring, so the first ring with anything in it wins: the
            # rings are square, so a nearer cell can never sit in a later one.
            if best is not None:
                return best
        return None

    def remaining(self, point) -> float:
        """Geometric length of the cheapest route from here to the goal."""
        row, col = self.to_cell(point)
        if not self._in_bounds(row, col):
            return UNREACHABLE
        return float(self.length[row, col])

    def _ray_is_clear(self, origin, ux, uy, length) -> bool:
        """Is EVERY step of this ray on walkable ground?

        **Two point tests cannot see a wall thinner than the gap between
        them, and Toontown is built out of walls that thin** (2026-08-12,
        live).  This used to ask ``contains`` at the ring point and at the
        midpoint, and claim from that that "a bearing is never chosen across a
        building".  With ``lookahead`` 10 that leaves two unsampled 5-unit
        gaps, and the Daisy Gardens terrace wall is about **3** units thick in
        plan: standing under it at ``(-14, 198)``, the point 10 units north is
        the Gag Shop deck (walkable, and 13 units of cost from the goal) and so
        is the midpoint, so the ring answered **north, straight into the
        wall**, while the field's own gradient pointed away from it.

        `recordings/20260812-132600-flight` W008 +306..324s is what that looks
        like: the toon face-first in the tan retaining wall, shuttling between
        ``x = -17`` and ``x = +9`` at a pose pinned to ``y = 198.3``, its
        commanded heading swinging 150 degrees a tick, through all six
        ``unstick_recovery`` rounds and into *no progress for 20s*.  A second
        instance the same run at ``(-82.4, 152.0)``, across a 2-3 unit hedge
        arm of the maze.  The zone is split-level and the region is a
        plan-view union, so above and below the wall are the same cells --
        which is exactly the case the ray has to walk rather than sample.

        Stepped at the region's own cell size, so the test cannot miss a
        barrier the mask can represent: 72 bearings x 10 steps of a mask
        lookup, against a tick budget of 10-27 ms.  The Dijkstra field was
        never wrong here -- cell-to-cell adjacency cannot cross a blocked
        cell; only this ring could.
        """
        step = max(getattr(self.region, "cell", self.cell), 0.5)
        count = max(2, int(math.ceil(length / step)))
        for i in range(1, count + 1):
            distance = length * i / count
            if not self.region.contains((origin[0] + distance * ux,
                                         origin[1] + distance * uy)):
                return False
        return True

    def bearing_at(self, point, lookahead: float = 10.0, samples: int = 72,
                   prefer: float | None = None, tie_tolerance: float | None = None):
        """Math-convention bearing (degrees, +X = 0, CCW) to walk from here.

        Sampled on a ring rather than read off the 8-neighbour gradient: the
        ring gives a continuous bearing instead of one of eight, and a
        lookahead the size of the corridor probe naturally rounds corners
        instead of aiming at the inside of them.  The whole RAY to a ring
        point must be walkable (:meth:`_ray_is_clear`), so a bearing is never
        chosen across a wall.

        ``prefer`` breaks ties toward a heading (the toon's current facing).
        Without it the ring's argmax flip-flops on a plateau -- two directions
        within a rounding error of each other, alternating every tick -- and a
        toon whose bearing reverses each tick turns forever and never holds
        forward long enough to move.  Three of the simulated drives froze on
        exactly that.  ``tie_tolerance`` is how much cost a nearer heading may
        give away; a cell's worth by default, which is below the field's own
        quantisation and so cannot bend a real route.

        Returns None when the field has no opinion here -- unreachable cell,
        or already at the goal.
        """
        if tie_tolerance is None:
            tie_tolerance = self.cell
        scored = []
        best_bearing, best_cost = None, None
        here = self.cost_at(point)
        for i in range(samples):
            bearing = 360.0 * i / samples
            angle = math.radians(bearing)
            ux, uy = math.cos(angle), math.sin(angle)
            end = (point[0] + lookahead * ux, point[1] + lookahead * uy)
            if not self._ray_is_clear(point, ux, uy, lookahead):
                continue
            cost = self.cost_at(end)
            if not math.isfinite(cost):
                continue
            scored.append((cost, bearing))
            if best_cost is None or cost < best_cost:
                best_bearing, best_cost = bearing, cost
        if best_bearing is None:
            return self._gradient_bearing(point)
        if prefer is not None and scored:
            close = [(abs((b - prefer + 180.0) % 360.0 - 180.0), b)
                     for c, b in scored if c <= best_cost + tie_tolerance]
            if close:
                best_bearing = min(close)[1]
        if math.isfinite(here) and best_cost >= here:
            # Nothing on the ring improves on standing still: either the goal
            # is inside the ring, or we are in a local pocket.  Fall back to
            # the fine gradient, which can still see a one-cell improvement.
            return self._gradient_bearing(point) or best_bearing
        return best_bearing

    def _gradient_bearing(self, point):
        row, col = self.to_cell(point)
        if not self._in_bounds(row, col):
            return None
        best, best_cost = None, self.cost_at(point)
        for dr, dc, _length in _NEIGHBOURS:
            r, c = row + dr, col + dc
            if not self._in_bounds(r, c):
                continue
            cost = self.field[r, c]
            if math.isfinite(cost) and (best_cost is None or cost < best_cost):
                best, best_cost = (dr, dc), cost
        if best is None:
            return None
        return math.degrees(math.atan2(best[0], best[1]))

    def trace(self, point, step=None, limit=400):
        """Follow the field downhill from ``point``; for drawing, not driving."""
        step = step or self.cell
        path = [(float(point[0]), float(point[1]))]
        current = path[0]
        for _ in range(limit):
            bearing = self.bearing_at(current, lookahead=max(step, self.cell * 2))
            if bearing is None:
                break
            angle = math.radians(bearing)
            current = (current[0] + step * math.cos(angle),
                       current[1] + step * math.sin(angle))
            path.append(current)
            if math.hypot(current[0] - self.goal[0], current[1] - self.goal[1]) <= step:
                path.append(self.goal)
                break
        return path
