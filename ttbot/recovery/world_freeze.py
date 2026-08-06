"""Has the WORLD stopped?  A pure verdict over a stream of poses.

The recovery stack fixes a toon that is stuck.  It cannot fix a *client* that
is stuck, and on 2026-08-05/06 that is what ended the longest runs: the game
stops serving the toon, and the conditions that freeze it are the same
conditions that hide the Shticker book icon -- so the universal escape,
back-to-playground, is exactly the thing that cannot run.  ``RESET`` then holds
for the icon that will never come, polls no detectors, and nothing inside the
process ever gets out.  Measured on ``recordings/20260805-084029-flight``:
**411 073 of 424 752 ticks (97%) in RESET**, 3.98 hours parked at
``(23.951, 23.562)`` on a ``ttc -> Toon HQ`` leg.  Only a restart fixes it, so
only the supervisor can.

WHAT THE SIGNAL IS, and every clause of it is load-bearing:

**Bit-identical x, y AND heading.**  Not "barely moved".  A toon wedged on
scenery still turns -- ``unstick_recovery``'s growing arcs are exactly that --
and a wedge is a SOLVED problem: over all 27 recordings of 2026-08-06, 21 of
23 wedges freed themselves, median 8.1 s, nearly all through RECOVER_STUCK.
Demanding the heading too is what leaves that path alone, for free: a wedge
never looks frozen, because the client is still drawing it.

**In a state where the bot is trying to MOVE.**  A still toon means nothing in
IDLE (parked), DONE (a finished mission -- an NPC conversation, a fishing
session, the user's turn), BATTLE (a fight is standing still on purpose, and
the longest recorded one holds a bit-identical pose for **191 s**), FAILED, or
RECOVER_LAFF (**382 s** of deliberately standing in a playground to heal).
Every one of those would beat any threshold worth setting, and none of them is
a frozen world.  A parked bot is the stand-down watchdog's business.

**For minutes, not seconds.**  Ordinary server hitches freeze the toon for
about 6 s (20 of the 26 hard freezes self-cleared, median 5.7 s), and the
fatal ones were already 17-20 s old when the FSM gave up -- so the
discriminator is enormously generous and still saves hours.  Measured over
every recording on disk (128 of them, ~1.7 M ticks), the longest constant
(pose, heading, state) run that ever RECOVERED is **111.5 s** (a slow but
healthy RESET) and the shortest fatal one is **262 s**.
:data:`FREEZE_SECONDS` sits in that gap at 180 s: 1.6x the worst healthy
episode, and it catches all three of the multi-minute deaths.

Three smaller rules:

* an unreadable pose is **neutral** -- it neither extends the freeze nor
  clears it.  The panel is perfectly readable through a freeze (that is how
  ``(23.951, 23.562)`` got recorded 409 100 times), so a blind tick is an OCR
  event, and letting one reset a three-minute clock would mean never firing;
  it cannot cause a fire on its own, because the samples that bracket it must
  still be identical;
* a state the bot is not driving in **clears** the freeze outright.  Moving is
  the FSM doing something, and that is the whole question;
* :data:`MIN_SAMPLES` guards a stream that is mostly silence: a handful of
  poses minutes apart is not evidence that nothing happened between them.

What this does NOT cover, deliberately: a hung *bot*.  If the loop stops, the
telemetry stops, no sample ever arrives with a later timestamp, and the freeze
clock cannot advance.  That is a real gap and it is a different one -- nothing
here should be tuned to paper over it.

Pure, stdlib only, no clock of its own: time comes from the samples, which is
what lets the whole rule be replayed against ``telemetry.jsonl`` from the
recordings that contain the real thing (``tools/build_freeze_fixture.py`` ->
``tests/test_world_freeze.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

# States in which a bit-identical pose says nothing, because standing still is
# what the bot is FOR there.  See the module docstring for the measured hold
# times; every one of them exceeds any threshold worth setting.
PARKED_STATES = frozenset({
    "IDLE",             # nothing to do; the stand-down watchdog owns this
    "DONE",             # mission over: at an NPC, on a dock, waiting for a user
    "FAILED",           # terminal, keys released
    "BATTLE",           # a fight: 191 s of bit-identical pose, recorded
    "RECOVER LAFF",     # standing in a playground to heal: 382 s, recorded
})

# 1.6x the longest constant run that ever recovered (111.5 s), 0.69x the
# shortest that never did (262 s).  Do not tighten it for throughput: the cost
# of firing early is a needless client restart on a slow-but-healthy RESET.
FREEZE_SECONDS = 180.0

# A freeze proved by fewer poses than this is not proved.  Live telemetry runs
# at 20-30 Hz, so this is under two seconds of ticks; it exists only to keep a
# nearly-empty stream from claiming three minutes of stillness.
MIN_SAMPLES = 20


@dataclass(frozen=True)
class PoseSample:
    """One tick as the watchdog sees it: when, where, and what state.

    ``x`` / ``y`` / ``heading`` are None on a tick with no pose -- which the
    watch treats as "no look was taken", not as movement.
    """

    t: float
    x: float | None
    y: float | None
    heading: float | None
    state: str | None

    @property
    def pose(self) -> tuple[float, float, float] | None:
        if self.x is None or self.y is None or self.heading is None:
            return None
        return (self.x, self.y, self.heading)


@dataclass(frozen=True)
class FreezeVerdict:
    """What the watch makes of the stream so far."""

    frozen: bool
    """Is a freeze running right now (any duration)?"""

    seconds: float
    """How long the current freeze has held, by the samples' own clock."""

    fire: bool
    """Has it held past the threshold?  The supervisor's cue to restart."""

    state: str | None = None
    pose: tuple[float, float, float] | None = None
    samples: int = 0

    def describe(self) -> str:
        if not self.frozen:
            return "the world is moving"
        where = (
            "" if self.pose is None
            else f" at ({self.pose[0]:.3f}, {self.pose[1]:.3f})"
        )
        return (
            f"pose and heading bit-identical for {self.seconds:.0f}s in "
            f"{self.state}{where} over {self.samples} ticks"
        )


_MOVING = FreezeVerdict(frozen=False, seconds=0.0, fire=False)


def sample_from_record(record: dict) -> PoseSample | None:
    """One ``telemetry.jsonl`` row as a :class:`PoseSample`, or None if unusable.

    ``position`` and ``heading`` are what the RUN concluded (the same pair the
    follower steered on), not the raw reader -- which is right: the question is
    whether the thing driving the toon saw anything change.
    """
    t = record.get("t_ms")
    if t is None:
        return None
    position = record.get("position")
    heading = record.get("heading")
    x = y = None
    if position is not None and len(position) >= 2:
        try:
            x, y = float(position[0]), float(position[1])
        except (TypeError, ValueError):
            x = y = None
    try:
        heading = None if heading is None else float(heading)
    except (TypeError, ValueError):
        heading = None
    return PoseSample(
        t=float(t) / 1000.0,
        x=x,
        y=y,
        heading=heading,
        state=record.get("mission_state"),
    )


class WorldFreezeWatch:
    """Accumulates poses; says when the world has stopped.

    Feed it every sample you have, in time order.  It keeps only an anchor, so
    the cost is constant however long the run.
    """

    def __init__(
        self,
        *,
        freeze_seconds: float = FREEZE_SECONDS,
        parked_states=PARKED_STATES,
        min_samples: int = MIN_SAMPLES,
    ) -> None:
        self.freeze_seconds = float(freeze_seconds)
        self.parked_states = frozenset(parked_states)
        self.min_samples = int(min_samples)
        self._anchor: tuple[float, float, float] | None = None
        self._state: str | None = None
        self._since: float = 0.0
        self._latest: float = 0.0
        self._samples: int = 0

    # -- state ----------------------------------------------------------
    def reset(self) -> None:
        """Forget everything.  Called after a restart, or on a new run's log."""
        self._anchor = None
        self._state = None
        self._since = 0.0
        self._latest = 0.0
        self._samples = 0

    @property
    def seconds(self) -> float:
        """The current freeze's duration; 0 when nothing is frozen."""
        return self._latest - self._since if self._anchor is not None else 0.0

    # -- the rule -------------------------------------------------------
    def feed(self, sample: PoseSample) -> FreezeVerdict:
        """Take one sample; return the verdict as of it."""
        state = sample.state
        if state is None or state in self.parked_states:
            # The FSM has gone somewhere standing still is the point of.  Not
            # evidence either way -- and emphatically not a freeze.
            self._anchor = None
            self._state = None
            self._samples = 0
            return _MOVING
        pose = sample.pose
        if pose is None:
            # "I did not look", not "nothing moved".  Hold the clock where it
            # is: an OCR gap must not reset three minutes of evidence, and it
            # must not manufacture any either.
            return self._verdict()
        if self._anchor == pose and self._state == state:
            self._latest = max(self._latest, sample.t)
            self._samples += 1
        else:
            self._anchor = pose
            self._state = state
            self._since = sample.t
            self._latest = sample.t
            self._samples = 1
        return self._verdict()

    def feed_all(self, samples) -> FreezeVerdict:
        """Feed a whole stream; return the FIRST firing verdict, else the last.

        Stopping at the first fire is what the supervisor does anyway (it acts
        on it), and it is what makes a replay over a recording answer the
        question the tests ask: *would this have fired at all?*
        """
        verdict = self._verdict()
        for sample in samples:
            verdict = self.feed(sample)
            if verdict.fire:
                return verdict
        return verdict

    def _verdict(self) -> FreezeVerdict:
        if self._anchor is None:
            return _MOVING
        seconds = self._latest - self._since
        return FreezeVerdict(
            frozen=True,
            seconds=seconds,
            fire=(seconds >= self.freeze_seconds
                  and self._samples >= self.min_samples),
            state=self._state,
            pose=self._anchor,
            samples=self._samples,
        )
