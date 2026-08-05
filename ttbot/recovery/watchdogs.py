"""Anomaly detectors that turn a wedged run into a return-to-playground reset.

Three watchdogs, all implementing the :class:`~mission_contracts.AnomalyDetector`
protocol (``check(snapshot) -> AnomalyEvent | None``), polled once per DRIVING
tick.  ``COORDS_LOST`` maps to ``RESET`` via ``ANOMALY_TARGET_STATE`` -- a
completed RESET parks the bot in IDLE with controls off (see MissionRunner),
which is exactly the "stop safely" behaviour the user asked for; resuming the
leg after a reset is a future feature (task-resolution's call, INTEGRATION.md
§7).  The other two are answered somewhere cheaper FIRST, and both still reach
that same reset by escalating out of it:  ``LOW_LAFF`` maps to ``RECOVER_LAFF``
because a book teleport does not heal a toon, so answering a low dial with a
reset just walks it home and starts the same run again with the same 5 laff
(FM-34, :mod:`laff_recovery`); and ``STALLED`` maps to ``RECOVER_STUCK``,
because a stall with the coordinates still reading is a toon wedged on street
geometry, and jumping and turning out of it costs a couple of seconds against
the reset's minute (:mod:`unstick_recovery`).

  * :class:`StallDetector` -- route progress has dried up.  A *hard* stall
    (no net movement over ``hard_window_s``, default 45 s) fires regardless of
    cause; a *soft* stall (no net movement over ``soft_window_s``, default
    15 s) fires only when the toon is not actively manoeuvring.  Both go to
    the unstick handler, which is why this detector may keep its thresholds
    honest: the price of firing is now a few seconds of wiggling, not a
    return-to-playground.
  * :class:`CoordsLostDetector` -- the coordinate lock has been gone for
    ``lost_timeout_s`` (default 10 s) of continuous driving, with no black
    screen to explain it.  Dead reckoning (:mod:`dead_reckoning`) reports
    ``coordinates_ready`` for its first few seconds of a loss, so in practice
    this fires ``lost_timeout_s`` after the BRIDGE gives up -- which is the
    intended ordering: a gap the bot could drive through is not an anomaly.
  * :class:`LowLaffDetector` -- the overworld laff dial has read below the
    floor (default 10) for ``consecutive_readings`` (default 3) checks in a
    row, so a single dial misread cannot nuke a run.  It reports the reading
    and nothing else; where to wait for the toon to heal, and whether to
    travel first, belongs to the handler.

All three fire at most once per episode (they re-arm only when the condition
clears -- progress resumes / coordinates return / laff recovers) and never
outside DRIVING, so they cannot fire while the runner is already in a
handler / RESET / IDLE state.

*The "known cause" proxy (StallDetector).*  ``TickSnapshot`` carries no
avoidance / gap-planner state and no held-key information -- only the pose
(``position`` / ``heading``), ``coordinates_ready``, ``black_screen``,
``battle`` and ``leg_index``.  So "avoidance is actively engaged" cannot be
read directly.  We approximate it from the pose alone: if the toon is *moving
around* a lot (large positional spread) without net progress, it is most
likely manoeuvring around a threat -- a known cause -- and the fast soft stall
is suppressed.  A coordinate loss is likewise a known cause (CoordsLostDetector
owns it), so a lost lock resets the stall tracker rather than counting as
"stuck".

*Net displacement is not the mission's progress (FM-29).*  A cog hunt is a
``task_missions`` **shuttle**: two legs that walk the length of a street in
opposite directions, cycling forever.  Half a shuttle cycle puts the toon back
where it was 45 s ago having covered hundreds of units, and the hard stall --
which measures the distance between the window's endpoints -- read that as
"2.2 units moved in 45s" and reset a perfectly healthy hunt.  Two facts the
snapshot already carries fix it: a **leg change** is the mission demonstrably
advancing, so it re-bases the tracker exactly as a stale gap does; and the
hard stall now takes the same *spread* escape the soft one does, at a much
higher bar (``hard_spread_units``) that a wedged toon or a cog standoff cannot
reach but any real traverse clears several times over.

Imports stay light (stdlib + mission_contracts): the laff reader is imported
lazily on first use, so ``import watchdogs`` never pulls cv2/PIL, and the two
pose-only detectors unit-test with no game and no GPU.
"""

from __future__ import annotations

from collections import deque
from math import hypot
from typing import Any, Callable, Deque, Optional, Tuple

from ttbot.mission.mission_contracts import (
    DRIVING,
    AnomalyEvent,
    AnomalyKind,
    TickSnapshot,
)

Point = Tuple[float, float]

# A wall-clock jump larger than this between two consecutive DRIVING polls of a
# detector means the live loop spent a long time OUTSIDE DRIVING since the last
# poll -- the detectors are only polled in DRIVING, so they never observe the
# intervening BATTLE/RESET/ACQUIRING ticks and cannot self-reset via their
# ``state != DRIVING`` guard. Without re-basing, an accumulator armed just
# before a long absence (a lost lock that started the battle, a stall the fight
# extended) would trip the instant the FSM resumes DRIVING, spuriously
# escalating a just-won battle into a RESET (FM-12).
#
# The ORIGINAL trigger -- a battle/book-reset handler blocking the whole loop
# for 60s+ inside one tick -- is GONE now that those handlers are tick-based
# state machines that return BUSY (the loop keeps ticking through the fight, so
# the wall clock advances normally). This gap re-base is KEPT as
# defense-in-depth: a real battle still takes many DRIVING-free seconds spread
# over many ticks, a book-reset teleport blackout stalls DRIVING, and a
# legitimate multi-second gap (a tunnel transition) is itself a fresh-baseline
# boundary -- so resetting on the gap is always the correct thing to do.
_STALE_GAP_S = 5.0


def _dist(a: Point, b: Point) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def _centroid(points) -> Point:
    n = len(points)
    return (sum(p[0] for p in points) / n, sum(p[1] for p in points) / n)


# ---------------------------------------------------------------------------
# Stall
# ---------------------------------------------------------------------------

class StallDetector:
    """Fire ``STALLED`` when route progress dries up while driving.

    Two thresholds share one ``min_progress_units`` (default 3 units of net
    displacement), and each has its own "the toon is plainly still moving"
    escape measured as positional *spread* over the same window:

      * **hard** -- less than that over ``hard_window_s`` (default 45 s) of
        continuous locked driving, unless the spread reaches
        ``hard_spread_units`` (default 30, ~1.5 s of walking).  A cog standoff
        that genuinely traps the toon shuffles inside a few units and is still
        a failure once it lasts this long; a shuttle turnaround or a homing
        excursion covers hundreds and is not (FM-29).
      * **soft** -- less than that over ``soft_window_s`` (default 15 s), but
        only when the toon is *not* manoeuvring: the "known cause" proxy.  If
        the spread over the window is at least ``engaged_spread_units``
        (default 6) the toon is moving around (very likely dodging a threat)
        and the soft stall is held off.

    A lost coordinate lock resets the tracker (that is CoordsLostDetector's
    job, a known cause), and so does a **leg change** -- arriving at a leg's
    target is the mission advancing, which is the very thing this detector
    exists to miss the absence of, and it makes the pre-arrival samples a
    different journey's.  One fire per episode: after firing, the detector
    re-arms only once net progress of at least ``min_progress_units`` is seen
    again.
    """

    def __init__(
        self,
        *,
        min_progress_units: float = 3.0,
        soft_window_s: float = 15.0,
        hard_window_s: float = 45.0,
        engaged_spread_units: float = 6.0,
        hard_spread_units: float = 30.0,
    ) -> None:
        self.min_progress_units = min_progress_units
        self.soft_window_s = soft_window_s
        self.hard_window_s = hard_window_s
        self.engaged_spread_units = engaged_spread_units
        self.hard_spread_units = hard_spread_units
        self._samples: Deque[Tuple[float, Point]] = deque()
        self._fired = False
        # Wall-clock of the last DRIVING poll, to spot a blocking-handler gap
        # (kept across ``_reset`` so the gap is measured, not erased).
        self._last_seen: Optional[float] = None
        # Leg the samples belong to, likewise kept across ``_reset`` so the
        # change is still spotted after a coordinate loss cleared the window.
        self._last_leg: Optional[int] = None

    def _reset(self) -> None:
        self._samples.clear()
        self._fired = False

    def _net(self, now: float, window: float) -> Tuple[float, bool]:
        """Net headway over the last ``window`` s, and whether the tracker has
        actually spanned that long (so a half-full window can't fire).

        Headway is the distance between the *averaged* start and end of the
        window (mean of the first/last few samples), not the raw endpoints, so
        a toon oscillating in place (mean start == mean end) reads ~0 net
        regardless of which phase the window boundary lands on.
        """
        if not self._samples:
            return 0.0, False
        in_window = [p for t, p in self._samples if t >= now - window]
        if len(in_window) < 2:
            return 0.0, False
        k = max(1, min(3, len(in_window) // 2))
        start = _centroid(in_window[:k])
        end = _centroid(in_window[-k:])
        full = (now - self._samples[0][0]) >= window
        return _dist(start, end), full

    def _spread(self, now: float, window: float) -> float:
        """How far the toon got from where the window started.

        Distance from the window's ORIGIN rather than the widest pair, because
        that is the quantity both callers want: a toon that walked away and
        came back is not stuck, however its endpoints line up.
        """
        in_window = [s for s in self._samples if s[0] >= now - window]
        if len(in_window) < 2:
            return 0.0
        origin = in_window[0][1]
        return max(_dist(p, origin) for _, p in in_window)

    def _engaged(self, now: float) -> bool:
        """Known-cause proxy: is the toon moving around without net progress?"""
        return self._spread(now, self.soft_window_s) >= self.engaged_spread_units

    def _fire(self, now: float, kind: str, net: float,
              window: float) -> AnomalyEvent:
        self._fired = True
        return AnomalyEvent(
            AnomalyKind.STALLED,
            detail=(f"{kind} stall: {net:.1f} units moved in "
                    f"{window:.0f}s (floor {self.min_progress_units:.0f})"),
            data={"stall": kind, "net": float(net), "window": float(window)},
        )

    def check(self, snapshot: TickSnapshot) -> Optional[AnomalyEvent]:
        if snapshot.state != DRIVING:
            self._reset()
            return None
        # A missing lock is a *known cause* (CoordsLostDetector owns it):
        # pause and reset the stall clock rather than counting stillness.
        # A dead-reckoned pose counts as missing here even though it reports
        # ready: it is the keys played back, so a toon wedged against street
        # geometry reckons forward at a full 20 units/s and would *re-arm* the
        # very detector meant to catch it. The bridge may hide a loss from the
        # steering; it may not manufacture progress for a watchdog.
        if (
            snapshot.position is None
            or not snapshot.coordinates_ready
            or snapshot.dead_reckoned
        ):
            self._reset()
            return None
        now = snapshot.now
        # The loop spent a long stretch outside DRIVING since the last poll (see
        # _STALE_GAP_S): the pre-freeze samples are minutes stale, so drop them
        # rather than measure "no progress" across the frozen span.
        if self._last_seen is not None and now - self._last_seen > _STALE_GAP_S:
            self._reset()
        self._last_seen = now
        # The leg advanced: the toon ARRIVED somewhere, which is the loudest
        # possible statement that the mission is not stalled, and the samples
        # from before it belong to a journey that is over. Re-base for the same
        # reason a stale gap does (FM-29: a cog-hunt shuttle turns around every
        # leg, and a window straddling the turn reads ~0 net displacement over
        # a full street's walk).
        if self._last_leg is not None and snapshot.leg_index != self._last_leg:
            self._reset()
        self._last_leg = snapshot.leg_index
        self._samples.append((now, snapshot.position))
        while self._samples and now - self._samples[0][0] > self.hard_window_s:
            self._samples.popleft()

        net_soft, full_soft = self._net(now, self.soft_window_s)
        net_hard, full_hard = self._net(now, self.hard_window_s)
        # Re-arm as soon as real progress is measured over the soft window.
        if full_soft and net_soft >= self.min_progress_units:
            self._fired = False
        if self._fired:
            return None
        if (full_hard and net_hard < self.min_progress_units
                and self._spread(now, self.hard_window_s)
                < self.hard_spread_units):
            return self._fire(now, "hard", net_hard, self.hard_window_s)
        if (full_soft and net_soft < self.min_progress_units
                and not self._engaged(now)):
            return self._fire(now, "soft", net_soft, self.soft_window_s)
        return None


# ---------------------------------------------------------------------------
# Coordinates lost
# ---------------------------------------------------------------------------

class CoordsLostDetector:
    """Fire ``COORDS_LOST`` when the lock is gone too long while driving.

    Counts only *continuous* coordinate loss during DRIVING, and only when the
    screen is not a loading blackout -- a black screen legitimately kills the
    F1 OCR (tunnel/door teleports), so it pauses and resets the clock rather
    than tripping this watchdog.  One fire per loss episode; re-arms when the
    lock returns.
    """

    def __init__(self, *, lost_timeout_s: float = 10.0) -> None:
        self.lost_timeout_s = lost_timeout_s
        self._lost_since: Optional[float] = None
        self._fired = False
        # Wall-clock of the last DRIVING poll (kept across ``_reset``).
        self._last_seen: Optional[float] = None

    def _reset(self) -> None:
        self._lost_since = None
        self._fired = False

    def check(self, snapshot: TickSnapshot) -> Optional[AnomalyEvent]:
        if snapshot.state != DRIVING:
            self._reset()
            return None
        now = snapshot.now
        # The loop spent a long stretch outside DRIVING since the last poll (see
        # _STALE_GAP_S). The lost-lock episode that started the battle would
        # otherwise be measured as ``now - _lost_since`` across the frozen span
        # and trip instantly on resume; re-base so the clock starts fresh.
        if self._last_seen is not None and now - self._last_seen > _STALE_GAP_S:
            self._reset()
        self._last_seen = now
        if snapshot.coordinates_ready and snapshot.position is not None:
            # Lock present: end the episode and re-arm.
            self._reset()
            return None
        if snapshot.black_screen:
            # Blackout OCR loss is expected; do not accumulate against it.
            self._lost_since = None
            return None
        if self._lost_since is None:
            self._lost_since = now
        if self._fired:
            return None
        if now - self._lost_since >= self.lost_timeout_s:
            self._fired = True
            return AnomalyEvent(
                AnomalyKind.COORDS_LOST,
                detail=(f"coordinate lock lost for "
                        f"{now - self._lost_since:.0f}s while driving"),
                data={"lost_s": float(now - self._lost_since)},
            )
        return None


# ---------------------------------------------------------------------------
# Low laff
# ---------------------------------------------------------------------------

class LowLaffDetector:
    """Fire ``LOW_LAFF`` when the laff dial reads below the floor repeatedly.

    Reads the overworld laff dial (via :func:`laff_reader.read_laff`, imported
    lazily) at most once per ``check_interval_s`` (default 1 s).  Requires
    ``consecutive_readings`` (default 3) reads strictly below ``laff_floor``
    (default 10) before firing, so one dud dial read cannot end a run; an
    unreadable dial (``None``) breaks the streak without arming.  One fire per
    episode; re-arms when a read comes back at or above the floor.

    ``reader`` is injectable (``frame -> LaffReading | None``) for tests; it
    defaults to the real reader, bound on first use.
    """

    def __init__(
        self,
        *,
        laff_floor: int = 10,
        check_interval_s: float = 1.0,
        consecutive_readings: int = 3,
        reader: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        self.laff_floor = laff_floor
        self.check_interval_s = check_interval_s
        self.consecutive_readings = consecutive_readings
        self._reader = reader
        self._below = 0
        self._last_check: Optional[float] = None
        self._fired = False
        # The most recent successful dial read, kept for the dashboard. The
        # detector polls laff every second anyway; without this the value was
        # discarded unless it was low enough to fire, so the panel showed "-"
        # right up until the run was already ending.
        self.last_reading: Any = None
        # ...and WHEN it was read. This detector only polls in DRIVING, so its
        # reading goes stale the instant the bot stops -- which is exactly when
        # a healing toon is being judged on it. The live loop reads several laff
        # sources and takes the newest stamp (navigate_mission.live_laff).
        self.last_reading_at: Optional[float] = None
        # Wall-clock of the last DRIVING poll, to spot a blocking-handler gap.
        self._last_seen: Optional[float] = None

    def _read(self, frame: Any) -> Any:
        if self._reader is None:
            from ttbot.perception.laff_reader import read_laff
            self._reader = read_laff
        return self._reader(frame)

    def check(self, snapshot: TickSnapshot) -> Optional[AnomalyEvent]:
        if snapshot.state != DRIVING:
            # Leaving DRIVING ends the episode (handler/RESET/IDLE must be
            # left alone) but keeps nothing stale around.
            self._below = 0
            self._fired = False
            self._last_check = None
            return None
        now = snapshot.now
        # The loop spent a long stretch outside DRIVING since the last poll (see
        # _STALE_GAP_S): a battle can legitimately drop laff, so a fresh
        # below-floor streak must be rebuilt from scratch on resume rather than
        # counting a pre-fight read toward the fire threshold.
        if self._last_seen is not None and now - self._last_seen > _STALE_GAP_S:
            self._below = 0
            self._fired = False
            self._last_check = None
        self._last_seen = now
        if (self._last_check is not None
                and now - self._last_check < self.check_interval_s):
            return None
        self._last_check = now
        reading = self._read(snapshot.frame)
        current = getattr(reading, "current", None) if reading is not None else None
        if current is not None:
            self.last_reading = reading
            self.last_reading_at = now
        if current is None:
            # Unreadable dial: do not count it either way (avoid false alarms).
            self._below = 0
            return None
        if current >= self.laff_floor:
            self._below = 0
            self._fired = False
            return None
        self._below += 1
        if self._fired or self._below < self.consecutive_readings:
            return None
        self._fired = True
        maximum = getattr(reading, "maximum", None)
        return AnomalyEvent(
            AnomalyKind.LOW_LAFF,
            detail=f"laff {current} below floor {self.laff_floor} "
                   f"({self._below} reads)",
            data={"laff": int(current),
                  "maximum": int(maximum) if maximum is not None else None,
                  "floor": int(self.laff_floor)},
        )
