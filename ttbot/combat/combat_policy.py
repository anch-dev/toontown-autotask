"""Pluggable combat strategy for the Toontown bot.

THE POLICY CONTRACT
-------------------
This module defines the interface the future "combat engine" plugs into:

    class CombatPolicy:
        def choose(self, state: BattleState) -> CombatAction

``choose`` is called once per CHOOSING phase (the red gag panel is up) with
the freshest :class:`combat_vision.BattleState`; it returns ONE
:class:`CombatAction` describing what to click this round.  It must be a
pure decision -- no clicking, no sleeping, no capture -- so policies can be
unit-tested on synthetic states and swapped freely.  A smarter engine
(damage calculators, lure tracking, multi-toon coordination) only needs to
implement this one method.

``SimpleTTCPolicy`` below is a deliberately dumb placeholder good enough
for Toontown Central street cogs.
"""

from __future__ import annotations

from dataclasses import dataclass

from ttbot.combat.combat_vision import BattleState, TRACKS

# Track indexes (row order in the gag panel)
TOON_UP, TRAP, LURE, SOUND, THROW, SQUIRT, DROP = range(7)

# Approximate max damage per gag level (TTR values, THROW/SQUIRT tracks).
# Only used for ranking, so exactness is not critical.
GAG_DAMAGE = {
    THROW: (6, 10, 17, 27, 40, 100, 120),
    SQUIRT: (4, 8, 12, 21, 30, 80, 105),
}

# Single-target tracks need a cog pick after the gag pick (target-selection
# UI still UNVERIFIED, see combat_actions.click_cog_target).
SINGLE_TARGET_TRACKS = {TRAP, LURE, THROW, SQUIRT, DROP}

# Health-light ranking: lower = closer to destruction (standard Toontown
# semantics -- VERIFY-ON-TTR, encoded in combat_vision.HEALTH_HUE_BANDS).
HEALTH_ORDER = {"red": 0, "orange": 1, "yellow": 2, "green": 3, None: 4}


# ---------------------------------------------------------------------------
# Leaving a fight
#
# A policy that can only ever attack has exactly one way out of a fight it
# cannot win: the outer timeout.  Both live failures below were that.
#
#  * **An empty bag** -- the toon walked in with 0 THROW and 0 SQUIRT, the
#    policy read "no clickable slot" as "the grid did not parse", returned
#    ``retry`` forever, and the controller best-guessed a click into a cell
#    holding nothing.  A click on an empty cell cannot register, so the phase
#    never left CHOOSING and the 180 s battle timeout ended the fight.
#  * **Dying** -- nothing in the loop ever weighed the toon's own laff, so a
#    fight was only ever left after it ended.  A toon can go sad before then.
#
# Both are decisions, so both live here rather than in the controller.
# ---------------------------------------------------------------------------

# ``track_stock`` verdicts.  ABSENT and UNKNOWN are deliberately different:
# ABSENT is "this track holds nothing and never did" (locked / not on this
# toon), which is compatible with an empty bag; UNKNOWN is "the frame did not
# tell me", which is not.
STOCKED = "stocked"
EMPTY = "empty"
UNKNOWN = "unknown"
ABSENT = "absent"

# Worst plausible SINGLE hit a cog of the given level can land, rounded up.
# Like GAG_DAMAGE this is a ranking table, not a simulator: TTR cog attacks
# scale per attack across the cog's five-level range, and the numbers below are
# the top of the spread for that level (a level-3 street cog's hardest attack is
# ~9).  Used only to answer "could the next round take the toon out?", so
# erring high just means leaving one round earlier.
COG_MAX_HIT = {1: 6, 2: 8, 3: 10, 4: 13, 5: 16,
               6: 20, 7: 25, 8: 30, 9: 35, 10: 40, 11: 46, 12: 52}
# An unread level plate is treated as the hardest thing the bot routinely
# fights (a level-3 TTC street cog) rather than as the level-1 default the gag
# matcher uses -- guessing LOW here is the direction that loses the toon.
UNKNOWN_COG_MAX_HIT = 10

# A TTR toon's maximum laff is 15 at creation and 137 at the cap, so a reading
# outside that band is the reader talking to itself.  ``own_laff`` comes off the
# battle screen via combat_vision.read_laff, which has its own floors, but the
# laff readers in this repo have a history of confident nonsense -- a fix that
# runs away on a number must say what it will believe.
MIN_PLAUSIBLE_MAX_LAFF = 15
MAX_PLAUSIBLE_MAX_LAFF = 137


def cog_max_hit(level: int | None) -> int:
    """Worst plausible single-round damage from a cog of ``level``."""
    if level is None:
        return UNKNOWN_COG_MAX_HIT
    try:
        level = int(level)
    except (TypeError, ValueError):
        return UNKNOWN_COG_MAX_HIT
    return COG_MAX_HIT[max(1, min(12, level))]


def plausible_laff(state, min_confidence: float = 0.6
                   ) -> tuple[int, int] | None:
    """``(current, maximum)`` when the battle screen's laff read is believable.

    None for "I do not know", which every caller must treat as *keep fighting*
    -- an unreadable laff is not evidence of a healthy toon, but it is even
    less evidence of a dying one, and running away is not free (FM-17: a
    successful RUN escalates into a full playground reset).
    """
    reading = getattr(state, "own_laff", None)
    if reading is None:
        return None
    try:
        current, maximum = int(reading[0]), int(reading[1])
    except (TypeError, ValueError, IndexError):
        return None
    if float(getattr(state, "own_laff_confidence", 0.0) or 0.0) < min_confidence:
        return None
    if not MIN_PLAUSIBLE_MAX_LAFF <= maximum <= MAX_PLAUSIBLE_MAX_LAFF:
        return None
    if not 0 <= current <= maximum:
        return None
    return current, maximum


def track_stock(state, track: int) -> str:
    """Is this gag track stocked, read-as-empty, absent, or unread?

    The whole point is that ``combat_vision`` DOES distinguish the last three
    and the old policy did not.  An empty cell prints a legible ``0`` badge, so
    it parses as ``occupied=True, count=0, clickable=False``; a cell whose badge
    did not parse is ``occupied=False`` (or occupied with ``count=None`` when
    the cell is unmistakably blue).  "No clickable slot" therefore covers both
    an empty bag and a failed read, and only the badges tell them apart.
    """
    tracks = getattr(state, "tracks", None) or ()
    if track < 0 or track >= len(tracks):
        return ABSENT
    t = tracks[track]
    zeros = unread = False
    for slot in getattr(t, "slots", None) or ():
        if getattr(slot, "clickable", False):
            return STOCKED
        if not getattr(slot, "occupied", False):
            continue
        count = getattr(slot, "count", None)
        if count is None:
            unread = True           # the cell is there, its badge is not
        elif int(count) == 0:
            zeros = True
    if unread:
        return UNKNOWN
    if zeros:
        return EMPTY
    # Nothing occupied at all.  ``TrackState.unlocked`` is itself derived from
    # occupancy plus the XP bar, so an unlocked-but-slotless track is a frame
    # the reader failed on; a track that does not even claim to be unlocked is
    # the toon simply not having it.
    return UNKNOWN if getattr(t, "unlocked", False) else ABSENT


def attack_stock(state, tracks: tuple[int, ...] = (THROW, SQUIRT)) -> str:
    """STOCKED / EMPTY / UNKNOWN over the tracks a policy attacks with.

    EMPTY needs POSITIVE evidence: at least one track that read as empty and
    not one that read unknown.  A frame where nothing parsed reads UNKNOWN, not
    EMPTY -- that is the same asymmetry ``battle_report``'s gag read and the
    homing lock use, applied to the decision to abandon a fight.
    """
    readings = [track_stock(state, t) for t in tracks]
    if STOCKED in readings:
        return STOCKED
    if UNKNOWN in readings:
        return UNKNOWN
    if EMPTY in readings:
        return EMPTY
    return UNKNOWN          # every track ABSENT: no evidence either way


@dataclass
class CombatAction:
    """One round's decision.

    kind: "gag" | "pass" | "run" | "sos" | "retry"
    track/slot: gag grid coordinates when kind == "gag"
    target: cog roster index for single-target gags, else None
    fallback_reason: why this round deviated from the ordinary attack -- the
        preferred track was depleted (e.g. THROW round but THROW empty -> fell
        back to SQUIRT), or the policy decided to leave the fight.  The
        controller logs it for EVERY action kind and surfaces it on
        ``BattleDebugState.fallback_reason``, so it is also the channel a RUN
        explains itself through (throw-twice diagnosis, FM-13).  None when the
        round was ordinary.

    "retry" means the policy could not read the gag grid this frame and wants
    the controller to re-read for a few ticks (then best-guess) instead of
    passing the turn -- it is never executed as a click.
    """

    kind: str = "pass"
    track: int | None = None
    slot: int | None = None
    target: int | None = None
    fallback_reason: str | None = None

    def describe(self) -> str:
        if self.kind == "gag":
            name = TRACKS[self.track] if self.track is not None else "?"
            t = f" -> cog {self.target}" if self.target is not None else ""
            return f"gag {name}[{self.slot}]{t}"
        return self.kind


class CombatPolicy:
    """Interface for combat strategies (see module docstring).

    ``commit`` / ``reset`` are optional lifecycle hooks the controller calls to
    manage any per-round state (e.g. throw/squirt alternation parity).  They
    default to no-ops so a stateless policy needs neither.  ``commit`` is
    invoked once a chosen gag is CONFIRMED (the phase left CHOOSING, i.e. the
    click registered and the movie played); a policy must NOT advance its own
    parity inside ``choose`` -- otherwise a failed click that keeps the phase in
    CHOOSING would skip a track (the throw-twice bug, FM-13).
    """

    def choose(self, state: BattleState) -> CombatAction:
        raise NotImplementedError

    def commit(self) -> None:
        """Confirm the last chosen gag actually registered (no-op default)."""

    def reset(self) -> None:
        """Clear per-battle state for a fresh fight (no-op default)."""


class SimpleTTCPolicy(CombatPolicy):
    """Placeholder strategy for Toontown Central street battles.

    * TOON-UP if own laff is below ``toonup_below`` of max and a toon-up
      gag is available (multi-toon battles only -- toon-up needs a target
      toon; solo it is skipped since TTR disables it anyway).
    * otherwise the highest-damage clickable THROW or SQUIRT gag aimed at
      the lowest-health cog (health light, then level, then roster order).
    * PASS when nothing sensible is available.
    """

    def __init__(self, toonup_below: float = 0.5) -> None:
        self.toonup_below = toonup_below

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _clickable_slots(state: BattleState, track: int):
        if track >= len(state.tracks):
            return []
        t = state.tracks[track]
        if not t.unlocked:
            return []
        return [k for k, s in enumerate(t.slots) if s.clickable]

    def _best_attack(self, state: BattleState):
        best = None      # (damage, track, slot)
        for track in (THROW, SQUIRT):
            for slot in self._clickable_slots(state, track):
                damage = GAG_DAMAGE[track][slot]
                if best is None or damage > best[0]:
                    best = (damage, track, slot)
        return best

    @staticmethod
    def _pick_target(state: BattleState) -> int | None:
        if not state.cogs:
            return None
        return min(
            state.cogs,
            key=lambda c: (HEALTH_ORDER.get(c.health_color, 4),
                           c.level if c.level is not None else 99,
                           c.index),
        ).index

    # -- the contract ------------------------------------------------------

    def choose(self, state: BattleState) -> CombatAction:
        # heal first when hurting and healing is possible
        if (state.own_laff is not None and len(state.party_laff) > 1):
            n, m = state.own_laff
            if m > 0 and n / m < self.toonup_below:
                slots = self._clickable_slots(state, TOON_UP)
                if slots:
                    return CombatAction(kind="gag", track=TOON_UP,
                                        slot=max(slots), target=None)
        attack = self._best_attack(state)
        if attack is not None and state.cogs:
            _damage, track, slot = attack
            target = self._pick_target(state)
            if track in SINGLE_TARGET_TRACKS and len(state.cogs) <= 1:
                target = None       # no choice step with a single cog
            return CombatAction(kind="gag", track=track, slot=slot,
                                target=target)
        return CombatAction(kind="pass")


class ThrowSquirtPolicy(CombatPolicy):
    """Alternating THROW/SQUIRT level-matched policy for solo street cogs.

    Contract behaviour:

    * **More than one cog present -> run away.**  This policy only fights
      single cogs; multi-cog battles need target-selection (still UNVERIFIED,
      see ``combat_actions.click_cog_target``) so it bails to the playground.
    * **Too hurt to trade another round -> run away.**  See "Leaving a
      fight" below.
    * **Nothing left to throw -> run away.**  Likewise.
    * One cog, each round: **alternate track** -- round 1 THROW, round 2
      SQUIRT, round 3 THROW, ... -- of a gag whose *level* matches the cog's
      level (or the nearest stocked level).  If the round's desired track is
      out of gags, it falls back to the other track for that round.
    * **Never a silent PASS.**  If the panel is up but no attack gag can be
      read/clicked (the gag grid failed to parse after an attack movie, or no
      cog plate parsed this frame), it returns ``CombatAction(kind="retry")``
      -- a signal to :func:`combat_controller.run_battle` to re-read the grid
      for a few ticks and then best-guess click, rather than passing the turn
      away.  This is the fix for the live "round 2 PASS" bug: the old policy
      fell through to PASS whenever the cog plate or grid momentarily didn't
      parse.

    Alternation state
    -----------------
    The desired track is chosen by the count of attack rounds *confirmed* so
    far (``_round``), which persists across the attack movie because the
    policy object outlives the rounds (one instance per battle).  ``choose``
    does NOT advance the parity -- the controller calls :meth:`commit` only
    once the phase actually leaves CHOOSING (the click registered and the gag
    movie played).  A failed click keeps the phase in CHOOSING and is never
    committed, so :meth:`choose` returns the SAME track again on the retry
    instead of the parity skipping ahead to the other track (the live
    "throw twice in a row" bug, FM-13).  RUN and ``retry`` are never
    committed.  ``reset()`` clears the parity for a fresh battle.

    Gag-level <-> cog-level mapping
    -------------------------------
    Gags in a track are ordered by level left-to-right, so column index k is
    gag level k+1.  A level-N cog is matched by the gag in column N-1
    (``slot = level + level_slot_offset``, default offset ``-1``); if that
    exact slot is not stocked, the nearest clickable slot is used.  The offset
    is a constructor parameter so the mapping can be shifted (e.g. 0 to always
    over-level the cog) without code changes.

    Leaving a fight
    ---------------
    RUN is not free -- a successful one currently escalates into a full
    playground reset (FM-17), so roughly a minute -- and neither is staying:
    the old policy could ONLY attack, so a fight it could not win ended at the
    180 s battle timeout, and a fight it was losing ended with the toon sad.
    Two extra exits, both requiring evidence rather than a hunch:

    * **Empty bag.**  ``attack_stock`` must read EMPTY -- a badge actually
      parsed as ``0`` on an attack track and no track came back unreadable --
      for ``empty_bag_reads`` consecutive decisions.  Until then the round is
      the old ``retry``, so a genuinely unreadable grid still gets the
      controller's re-read/best-guess treatment and nothing changes for it.
    * **Too hurt.**  The toon leaves when its laff is at or below what the cog
      in front of it can land in ONE round (``cog_max_hit`` x ``laff_margin``),
      i.e. when the next round could take it out.  Absolute, never a fraction
      of maximum: a 100-laff toon is not in danger from a level-3 cog at 30 and
      an 18-laff toon is.  The reading must be plausible
      (:func:`plausible_laff`) and must repeat, with the same maximum, for
      ``low_laff_reads`` consecutive decisions -- ``choose`` is called about
      once per round while attacking, so this costs at most one extra round and
      buys immunity to a single wild sample from a laff reader that has form
      for them.  A reading that is absent or implausible is NOT low; it keeps
      the toon fighting, which is the reversible failure.

    Both streaks are per-battle state and are cleared by :meth:`reset`, like
    the alternation parity.
    """

    def __init__(self, level_slot_offset: int = -1,
                 track_order: tuple[int, ...] = (THROW, SQUIRT),
                 *,
                 laff_margin: float = 1.0,
                 low_laff_reads: int = 2,
                 empty_bag_reads: int = 3,
                 min_laff_confidence: float = 0.6) -> None:
        self.level_slot_offset = level_slot_offset
        self.track_order = track_order
        self.laff_margin = laff_margin
        self.low_laff_reads = max(1, int(low_laff_reads))
        self.empty_bag_reads = max(1, int(empty_bag_reads))
        self.min_laff_confidence = min_laff_confidence
        self._round = 0            # confirmed attack rounds (alternation parity)
        self._low_laff_streak = 0   # consecutive believable below-threshold reads
        self._low_laff_max: int | None = None
        self._empty_streak = 0      # consecutive frames the attack bag read empty

    def commit(self) -> None:
        """Advance the alternation parity (a chosen gag actually registered)."""
        self._round += 1

    def reset(self) -> None:
        self._round = 0
        self._low_laff_streak = 0
        self._low_laff_max = None
        self._empty_streak = 0

    # -- leaving the fight -------------------------------------------------

    def laff_run_threshold(self, level: int | None) -> int:
        """Laff at or below which this policy leaves a fight with that cog."""
        return int(round(cog_max_hit(level) * self.laff_margin))

    def _low_laff_run(self, state, level: int | None) -> CombatAction | None:
        """RUN once the toon has read as one-hit-from-out often enough."""
        reading = plausible_laff(state, self.min_laff_confidence)
        if reading is None:
            self._low_laff_streak = 0
            self._low_laff_max = None
            return None
        current, maximum = reading
        threshold = self.laff_run_threshold(level)
        if current > threshold:
            self._low_laff_streak = 0
            self._low_laff_max = maximum
            return None
        if self._low_laff_max is not None and maximum != self._low_laff_max:
            # The two reads disagree about the toon's own maximum, which cannot
            # change mid-battle: one of them is wrong, so start the streak over.
            self._low_laff_streak = 0
        self._low_laff_max = maximum
        self._low_laff_streak += 1
        if self._low_laff_streak < self.low_laff_reads:
            return None
        return CombatAction(
            kind="run",
            fallback_reason=(
                f"laff {current}/{maximum} at or below {threshold}, what a "
                f"level-{level if level is not None else '?'} cog can hit for "
                "in one round -- running rather than trading another"))

    def _empty_bag_run(self, state) -> CombatAction | None:
        """RUN once the attack tracks have read genuinely empty often enough."""
        if attack_stock(state, tuple(self.track_order)) != EMPTY:
            self._empty_streak = 0
            return None
        self._empty_streak += 1
        if self._empty_streak < self.empty_bag_reads:
            return None
        return CombatAction(
            kind="run",
            fallback_reason=(
                "no gags left on any attack track (read as 0, "
                f"{self._empty_streak} frames running) -- nothing to fight with"))

    @staticmethod
    def _clickable_slots(state: BattleState, track: int) -> list[int]:
        if track >= len(state.tracks):
            return []
        t = state.tracks[track]
        if not t.unlocked:
            return []
        return [k for k, s in enumerate(t.slots) if s.clickable]

    def _match_slot(self, slots: list[int], level: int) -> int:
        """Clickable slot nearest the level-matched column (ties -> higher)."""
        desired = max(0, min(6, level + self.level_slot_offset))
        return min(slots, key=lambda k: (abs(k - desired), -k))

    def choose(self, state: BattleState) -> CombatAction:
        if len(state.cogs) > 1:
            return CombatAction(
                kind="run",
                fallback_reason=(f"{len(state.cogs)} cogs -- this policy only "
                                 "fights one at a time"))
        if not state.cogs:
            # A panel-up frame with no readable cog plate is a read failure,
            # not an empty battle -- ask the controller to retry, never pass.
            # It is also no basis for either exit below, so both streaks reset:
            # the frame said nothing about the cog OR about the bag.
            self._low_laff_streak = 0
            self._empty_streak = 0
            return CombatAction(kind="retry")
        cog = state.cogs[0]
        level = cog.level if cog.level is not None else 1
        # Am I about to be knocked out?  Checked before the gag pick, because
        # having a gag to throw is not a reason to stay in a fight that is
        # going to end the run (symptom 2).
        bail = self._low_laff_run(state, cog.level)
        if bail is not None:
            return bail
        # This round's track preference, alternating by confirmed parity; the
        # remaining track(s) are the in-round fallback when the desired one is
        # depleted.  The parity is NOT advanced here -- the controller commits
        # it only once the gag is confirmed (see class docstring / commit()).
        n = len(self.track_order)
        ordered = [self.track_order[(self._round + i) % n] for i in range(n)]
        desired = ordered[0]
        for index, track in enumerate(ordered):
            slots = self._clickable_slots(state, track)
            if slots:
                slot = self._match_slot(slots, level)
                reason = None
                if index != 0:
                    # Deviated from the alternation's desired track this round
                    # (it was depleted/unreadable) -- record WHY loudly so the
                    # dashboard/log explains a non-alternating sequence (FM-13).
                    reason = (f"{TRACKS[desired]} unavailable this round; "
                              f"fell back to {TRACKS[track]}")
                self._empty_streak = 0
                # single cog -> no target-selection step
                return CombatAction(kind="gag", track=track, slot=slot,
                                    target=None, fallback_reason=reason)
        # Panel up but no attack gag clickable.  That is TWO different things
        # and the old policy called both of them "retry": a grid that did not
        # parse, and a bag that is genuinely empty.  Clicking an empty cell can
        # never register, so retrying one forever is the 180 s timeout
        # (symptom 1); only the badges can tell them apart.
        bail = self._empty_bag_run(state)
        if bail is not None:
            return bail
        return CombatAction(kind="retry")
