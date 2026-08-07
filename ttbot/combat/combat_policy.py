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

WHAT A POLICY CAN SEE AND SAY UNDER ``--battle-ui v2``
------------------------------------------------------
The contract is unchanged -- one ``choose(state) -> CombatAction`` -- but both
sides of it got richer, and neither addition needs a new method:

* every ``state.cogs[i]`` now carries ``name`` / ``department`` (read off the
  top-right info panel, remembered across the rounds so it is there on every
  frame after the first, not only the one the panel was up), ``max_hp``
  (``(level+1)*(level+2)``) and ``hp`` (that times the health bar's fill).
  ``hp`` is floored at 1 -- a plate on screen is a cog that is alive -- so it
  never says "dead"; a defeated cog is simply gone from the roster.  All of
  them are None under v1 and on any cog whose level did not read, so a policy
  that uses them must tolerate None, exactly as it already does for ``level``.
* ``CombatAction.target`` is now ACTIONABLE.  It was always in the shape but
  nothing could click it; under v2 the controller answers the game's "WHICH
  COG?" panel with it, so a multi-cog policy names its target by roster index
  (left to right, the order ``state.cogs`` is in).  Set it to None whenever the
  game will not ask -- with a single cog (nothing to choose between) and for a
  GROUP gag such as any of the sound gags, which hits the whole roster.  Ask
  :func:`needs_cog_target` rather than deciding per track; both shipped policies
  do, and a target the game never offers leaves the controller waiting for a
  panel that will not come.

:class:`MultiCogPolicy` is the shipped v2 default and is written to be the
example: it is :class:`ThrowSquirtPolicy` with exactly two methods overridden,
``_refuse_roster`` (fight a 2+ roster instead of fleeing it) and
``_pick_target``.  Subclass either one and override those two rather than
re-implementing the alternation, the level matching and the two exits.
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

# ---------------------------------------------------------------------------
# WHICH GAGS RAISE THE "WHICH COG?" PANEL
#
# A GROUP gag hits the whole roster, so TTR has nothing to ask and draws no
# target-selection panel; a SINGLE-target one does.  Getting this wrong is not
# cosmetic in either direction.  Claim a group gag is single-target and
# ``BattleMachine._target_step`` waits for a panel the game will never draw,
# spending the round on the timer; claim a single-target one is a group gag and
# the panel comes up unanswered.
#
# **This is not a property of the TRACK**, which is what ``SINGLE_TARGET_TRACKS``
# below assumed: every track except SOUND and TOON-UP mixes the two.  It is a
# property of the GAG, i.e. of (track, level) -- so it is transcribed from the
# game's own table rather than reasoned about.
#
# Source: open-toontown ``toontown/toonbase/ToontownBattleGlobals.py`` (the same
# repository ``tools/building_names.py`` takes the building titles from):
#
#     ATK_SINGLE_TARGET = 0
#     ATK_GROUP_TARGET  = 1
#     def isGroup(track, level):
#         return AvPropTargetCat[AvPropTarget[track]][level]
#
# Both tables are copied verbatim below and :func:`is_group_gag` is a literal
# transliteration of ``isGroup``, so this can be diffed against the source
# instead of re-derived.  ``level`` there is the 0-based COLUMN, which is
# exactly this module's ``slot``.
#
# What it works out to, per track, columns 0-6 (= gag levels 1-7):
#
#     TOON-UP   S G S G S G G     (targets TOONS, not cogs -- see below)
#     TRAP      S S S S S S G     (level 7, Railroad)
#     LURE      S G S G S G G
#     SOUND     G G G G G G G     <- every sound gag, which is the user's point
#     THROW     S S S S S S G     (level 7, Wedding Cake)
#     SQUIRT    S S S S S S G     (level 7, Geyser)
#     DROP      S S S S S S G     (level 7, Toontanic)
#
# So the shipped policies' THROW/SQUIRT columns 0-2 are all single-target and
# nothing about their behaviour changes; SOUND takes no target at any level; and
# the level-7 gags a developed toon owns would have been got wrong by a
# track-level rule.
#
# TOON-UP is the one track whose single-target gags raise a panel that is NOT
# the "WHICH COG?" one -- it asks which TOON to heal, which nothing here reads.
# :func:`needs_cog_target` therefore answers False for it, and a policy that
# picks a single-target toon-up in a multi-toon battle is on its own.
_AV_PROP_TARGET = (0, 3, 0, 2, 3, 3, 3)          # track -> category
_AV_PROP_TARGET_CAT = (                          # category -> per level
    (0, 1, 0, 1, 0, 1, 1),
    (0, 0, 0, 0, 0, 0, 0),                       # unused by any track
    (1, 1, 1, 1, 1, 1, 1),
    (0, 0, 0, 0, 0, 0, 1),
)


def is_group_gag(track: int | None, slot: int | None) -> bool:
    """Does this gag hit EVERY cog?  (open-toontown ``isGroup``.)

    Unknown track/slot answers False -- "assume it needs a target" is the
    recoverable direction, since a panel that does come up is then answered,
    where the other way round is a round lost to the timer.
    """
    if track is None or slot is None:
        return False
    try:
        track, slot = int(track), int(slot)
    except (TypeError, ValueError):
        return False
    if not (0 <= track < len(_AV_PROP_TARGET)):
        return False
    row = _AV_PROP_TARGET_CAT[_AV_PROP_TARGET[track]]
    if not (0 <= slot < len(row)):
        return False
    return bool(row[slot])


def targets_cogs(track: int | None) -> bool:
    """Is this track aimed at the cogs at all?  (Everything but TOON-UP.)"""
    return track is not None and int(track) != TOON_UP


def needs_cog_target(track: int | None, slot: int | None) -> bool:
    """Will this gag raise the "WHICH COG?" panel?

    The one question the controller and every policy should ask.  True only for
    a gag that is aimed at the cogs AND hits one of them.
    """
    return targets_cogs(track) and not is_group_gag(track, slot)


# SUPERSEDED by :func:`needs_cog_target`, which is per GAG rather than per
# track and comes from the game's own table.  Kept because it is part of the
# module's published surface; it is right for THROW/SQUIRT columns 0-5, which is
# every gag the shipped policies attack with, and wrong for the level-7 column
# of all four of its tracks and for four of LURE's seven.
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
            if len(state.cogs) <= 1 or not needs_cog_target(track, slot):
                # No choice step: one cog leaves nothing to choose between, and
                # a GROUP gag hits them all so the game never asks.
                target = None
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
      level.  If the round's desired track is out of gags, it falls back to the
      other track for that round; and **if the desired track cannot match the
      cog's level but the other track can, the level wins** -- a level-2 SQUIRT
      is taken over a level-3 THROW on a THROW round against a level-2 cog
      (:meth:`_best_gag`).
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
    (``slot = level + level_slot_offset``, default offset ``-1``); if that exact
    slot is not stocked, the nearest clickable slot is used -- **searched across
    both tracks, nearest column first, with the round's desired track only
    breaking the tie** (:meth:`_best_gag`).  The offset is a constructor
    parameter so the mapping can be shifted (e.g. 0 to always over-level the
    cog) without code changes.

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

    def _attack_tracks(self) -> tuple[int, ...]:
        """Tracks "the bag is empty" is judged over (the ones this policy attacks with).

        Its own ``track_order``, which is the whole story for a policy whose
        preference list is that rotation.  Split out as a hook because a policy
        that PREFERS a track outside the rotation (see the sound-first block at
        the foot of this module) still fights with it, and judging the bag on
        the rotation alone would run away from a fight it could win.
        """
        return tuple(self.track_order)

    def _empty_bag_run(self, state) -> CombatAction | None:
        """RUN once the attack tracks have read genuinely empty often enough."""
        if attack_stock(state, self._attack_tracks()) != EMPTY:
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

    def _best_gag(self, state: BattleState, ordered: list[int],
                  level: int) -> tuple[int, int] | None:
        """``(track, slot)`` for this round, or None if nothing is clickable.

        **THE LEVEL MATCH OUTRANKS THE TRACK PREFERENCE.**  This used to take
        the first track of ``ordered`` with anything in it and then find that
        track's nearest slot, so a THROW round against a level-2 cog with no
        level-2 throw threw a level-3 one even when a level-2 SQUIRT was
        sitting right there.  A gag of the wrong level is the wrong amount of
        damage on every round it is used; taking the other track is a deviation
        from an alternation whose only job is to spend the two tracks evenly.
        So the candidates are every clickable slot of every track in
        ``ordered``, ranked by

            (distance from the level-matched column, track preference, -slot)

        rather than by the first two the other way round.  With both tracks
        stocked at the right level the head of ``ordered`` still wins on the
        second key, so the alternation is untouched -- this only ever fires
        when the desired track cannot match the cog and something else can.
        """
        desired_slot = max(0, min(6, level + self.level_slot_offset))
        best: tuple[tuple[int, int, int], tuple[int, int]] | None = None
        for rank, track in enumerate(ordered):
            for slot in self._clickable_slots(state, track):
                key = (abs(slot - desired_slot), rank, -slot)
                if best is None or key < best[0]:
                    best = (key, (track, slot))
        return None if best is None else best[1]

    # -- the roster questions, so a subclass can answer them differently ----
    #
    # Split out of ``choose`` for battle UI v2: everything else in this policy
    # (alternation, level matching, the two exits, retry-not-PASS) is worth
    # keeping for a multi-cog fight, and only these two answers change.  The
    # bodies here are the pre-v2 behaviour verbatim.

    def _refuse_roster(self, state: BattleState) -> CombatAction | None:
        """RUN from a roster this policy will not fight (2+ cogs, here)."""
        if len(state.cogs) > 1:
            return CombatAction(
                kind="run",
                fallback_reason=(f"{len(state.cogs)} cogs -- this policy only "
                                 "fights one at a time"))
        return None

    def _pick_target(self, state: BattleState):
        """``(cog, target_index)`` to aim at; the index is None for no choice step.

        A single cog raises no target-selection panel, so the index is None and
        the controller clicks nothing after the gag.
        """
        return state.cogs[0], None

    def _round_order(self) -> list[int]:
        """This round's track preference, best first.

        ``track_order`` rotated by the confirmed-round parity, which is what
        makes the alternation an alternation.  The parity is NOT advanced here
        -- the controller commits it only once the gag is confirmed (see the
        class docstring / :meth:`commit`).  A hook so a subclass can PREFER a
        track without joining it to the rotation, which would only buy it every
        n-th round; see the sound-first block at the foot of this module.
        """
        n = len(self.track_order)
        return [self.track_order[(self._round + i) % n] for i in range(n)]

    def choose(self, state: BattleState) -> CombatAction:
        refusal = self._refuse_roster(state)
        if refusal is not None:
            return refusal
        if not state.cogs:
            # A panel-up frame with no readable cog plate is a read failure,
            # not an empty battle -- ask the controller to retry, never pass.
            # It is also no basis for either exit below, so both streaks reset:
            # the frame said nothing about the cog OR about the bag.
            self._low_laff_streak = 0
            self._empty_streak = 0
            return CombatAction(kind="retry")
        cog, target = self._pick_target(state)
        if cog is None:
            self._low_laff_streak = 0
            self._empty_streak = 0
            return CombatAction(kind="retry")
        level = cog.level if cog.level is not None else 1
        # Am I about to be knocked out?  Checked before the gag pick, because
        # having a gag to throw is not a reason to stay in a fight that is
        # going to end the run (symptom 2).
        bail = self._low_laff_run(state, cog.level)
        if bail is not None:
            return bail
        # This round's track preference, best first; everything after the head
        # is the in-round fallback for when the desired track is depleted.
        ordered = self._round_order()
        desired = ordered[0]
        picked = self._best_gag(state, ordered, level)
        if picked is not None:
            track, slot = picked
            reason = None
            if track != desired:
                # Deviated from the alternation's desired track this round --
                # record WHY loudly, so the dashboard/log explains a
                # non-alternating sequence (FM-13). The two causes read very
                # differently to anyone watching a run: an EMPTY desired track
                # is the old fallback, while a stocked one passed over for a
                # better level match is the deliberate choice `_best_gag`
                # documents, and calling that "unavailable" would be a lie.
                if self._clickable_slots(state, desired):
                    reason = (
                        f"{TRACKS[desired]} has no level-{level} gag; "
                        f"{TRACKS[track]}[{slot}] matches the cog, so took it "
                        "rather than a mismatched "
                        f"{TRACKS[desired]}")
                else:
                    reason = (f"{TRACKS[desired]} unavailable this round; "
                              f"fell back to {TRACKS[track]}")
            self._empty_streak = 0
            # ``target`` is None for a single cog (no target-selection step)
            # and the roster index otherwise -- see _pick_target.  A GROUP
            # gag also takes none however big the roster is: it hits the
            # whole roster, so TTR has nothing to ask and draws no "WHICH
            # COG?" panel, and naming a cog for one would leave
            # BattleMachine._target_step waiting on a panel that will never
            # come.  Asked per GAG, not per track -- see needs_cog_target.
            return CombatAction(
                kind="gag", track=track, slot=slot, fallback_reason=reason,
                target=target if needs_cog_target(track, slot) else None)
        # Panel up but no attack gag clickable.  That is TWO different things
        # and the old policy called both of them "retry": a grid that did not
        # parse, and a bag that is genuinely empty.  Clicking an empty cell can
        # never register, so retrying one forever is the 180 s timeout
        # (symptom 1); only the badges can tell them apart.
        bail = self._empty_bag_run(state)
        if bail is not None:
            return bail
        return CombatAction(kind="retry")


# ---------------------------------------------------------------------------
# Battle UI v2: fighting more than one cog
# ---------------------------------------------------------------------------

# Where in the roster the default v2 policy aims.  "Left" and not "weakest"
# because it is the one choice that is stable ACROSS ROUNDS with nothing else
# read: the roster is ordered left to right, a defeated cog is removed, and the
# survivors keep their order -- so "the leftmost living cog" names the same cog
# every round until it dies, and then names the next one.  Aiming at, say, the
# lowest health instead makes the target flip between two cogs as their bars
# cross, which spreads damage across the roster and finishes nothing; killing
# cogs one at a time is what removes attackers from the fight fastest.
LEFT = "left"
RIGHT = "right"
WEAKEST = "weakest"           # fewest hit points remaining, then lowest level
STRONGEST = "strongest"       # highest level, then most hit points


class MultiCogPolicy(ThrowSquirtPolicy):
    """:class:`ThrowSquirtPolicy` that fights a 2+ cog battle instead of fleeing.

    The default strategy for ``--battle-ui v2``.  Everything that made the
    single-cog policy trustworthy is inherited unchanged -- throw/squirt
    alternation with commit-on-confirm parity (FM-13), level-matched gag
    columns, the low-laff and empty-bag exits, retry-never-a-silent-PASS -- and
    exactly two things differ:

    * a roster with more than one cog is FOUGHT rather than run from, which the
      target-selection panel (``combat_vision.detect_target_selection``) is what
      makes possible at all; and
    * ``choose`` names a target, so ``CombatAction.target`` carries the roster
      index the controller clicks on that panel.

    **The target is LOCKED until that cog falls**, and ``focus`` chooses only
    which cog to lock onto FIRST.  This is the part that makes "kill them one
    at a time" true rather than merely intended, and it needs saying because
    ``focus=LEFT`` looks like it should already do it: "the leftmost living cog"
    names the same cog every round only while the sole way a roster changes is a
    death -- and **a cog joining a battle always arrives on the LEFT** (user,
    2026-08-07).  Without a lock, every arriving reinforcement steals the aim
    from the cog already half-killed, and the fight spreads its damage across a
    roster that keeps growing.  Measured on a bloodsucker taken to 70% before a
    cold caller joined: every subsequent round retargeted the fresh cog.

    The lock is a ``cog_roster`` KEY (``CogState.roster_key``), not a roster
    index, because the index is exactly what a joiner shifts.  Where no key is
    available -- v1, or any frame the roster did not annotate -- the lock cannot
    engage and the policy falls back to plain ``focus``, which is what it did
    before.  ``lock_target=False`` restores that unconditionally, for an
    experiment that wants the target re-chosen every round.

    ``focus`` picks which cog to lock onto: :data:`LEFT` (the default),
    :data:`RIGHT`, :data:`WEAKEST` or :data:`STRONGEST`.  With the lock in place
    this decides the opening target and each re-target after a kill, rather than
    every round -- so what it needs to be is sensible, not stable, and the two
    hit-point modes are now worth trying.  Anything reading hit points degrades
    gracefully, since ``hp`` is None until a level is read: an unread cog sorts
    last for WEAKEST and first for STRONGEST, so the policy still aims at a cog
    it knows something about.

    The gag is still matched to the TARGET's level, not to the roster's -- a
    level-1 cog beside a level-3 one should be answered with a level-1 gag.

    ``max_cogs`` is the roster size above which this policy still runs (default
    4, i.e. never: four is a full battle).  It exists so an experiment can say
    "fight two, flee from three" without writing a policy.
    """

    def __init__(self, *args, focus: str = LEFT, max_cogs: int = 4,
                 lock_target: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.focus = focus
        self.max_cogs = max(1, int(max_cogs))
        self.lock_target = bool(lock_target)
        # The cog this fight is committed to, as a cog_roster key.  Per battle,
        # so reset() clears it exactly like the alternation parity.
        self._locked_key: int | None = None

    def reset(self) -> None:
        super().reset()
        self._locked_key = None

    def _refuse_roster(self, state: BattleState) -> CombatAction | None:
        count = len(state.cogs)
        if count > self.max_cogs:
            return CombatAction(
                kind="run",
                fallback_reason=(f"{count} cogs, more than the {self.max_cogs} "
                                 "this policy will take on"))
        return None

    @staticmethod
    def _hp_of(cog):
        """Remaining hit points, or None when the level never read.

        Falls back to the bar fraction times the level's maximum only through
        ``CogState.hp``, which is where that arithmetic already lives -- this is
        deliberately not a second implementation of it.
        """
        hp = getattr(cog, "hp", None)
        return None if hp is None else int(hp)

    def _focus_pick(self, cogs):
        """Which cog ``focus`` would start on, ignoring any lock."""
        if self.focus == RIGHT:
            return cogs[-1]
        if self.focus == WEAKEST:
            return min(cogs, key=lambda c: (
                self._hp_of(c) if self._hp_of(c) is not None else 10 ** 6,
                c.level if c.level is not None else 10 ** 6, c.index))
        if self.focus == STRONGEST:
            return max(cogs, key=lambda c: (
                c.level if c.level is not None else -1,
                self._hp_of(c) if self._hp_of(c) is not None else -1, -c.index))
        return cogs[0]

    def _locked(self, cogs):
        """The cog this fight is committed to, if it is still on screen.

        None means "re-choose": either nothing is locked yet, or the locked cog
        is gone from the roster -- which is the only way a lock is released, and
        is what "until it falls" means.  A cog missing from ONE frame's read
        releases it too, and that is deliberate: the target is a roster INDEX
        the controller has to click on the target panel, so a cog this frame
        cannot see is a cog this round cannot aim at either way.
        """
        if not self.lock_target or self._locked_key is None:
            return None
        for cog in cogs:
            if getattr(cog, "roster_key", None) == self._locked_key:
                return cog
        return None

    def _pick_target(self, state: BattleState):
        cogs = list(state.cogs)
        if not cogs:
            return None, None
        cog = self._locked(cogs)
        if cog is None:
            cog = self._focus_pick(cogs)
            key = getattr(cog, "roster_key", None)
            if self.lock_target and key is not None:
                # No key means no stable identity to hold on to (v1, or a frame
                # the roster did not annotate), so the lock simply does not
                # engage and the round falls back to plain focus -- which is
                # what this policy did before the lock existed.
                self._locked_key = key
        if len(cogs) == 1:
            # One cog raises no target panel, so asking for one would leave the
            # controller waiting for a click it can never make.  The lock is
            # still taken above, so a cog joining next round cannot steal the
            # aim from this one.
            return cog, None
        return cog, int(cog.index)


# ---------------------------------------------------------------------------
# TEMPORARY (2026-08-07, asked for by the user): PREFER SOUND.
#
# DELETE THIS BLOCK AND THE MATCHING ONE IN navigate_mission.main() (search
# "TEMPORARY: sound-first") TO GO BACK TO PLAIN THROW/SQUIRT.  It is wired in
# behind ``--gag-policy sound-first``, which defaults off, so a run that does
# not ask for it is byte-for-byte the shipped behaviour.
#
# SOUND FIRST, NOT SOUND ONLY.  ``track_order`` is an ALTERNATION cycle -- the
# base rotates it by the confirmed-round parity -- so putting SOUND *in* it
# would buy a sound round every third round, which is not what "prioritise"
# means.  Instead the round's preference list is built as SOUND followed by the
# ordinary throw/squirt rotation, and the base's existing in-round fallback
# does the rest: it walks the list and takes the first track with a clickable
# slot.  So a stocked SOUND is thrown every round; the moment it is not, the
# fight carries on exactly as it does today, alternating throw and squirt from
# whatever parity it had reached -- and says so, because falling past position 0
# is what sets ``fallback_reason`` ("SOUND unavailable this round; fell back to
# THROW").
#
# Two things the fallback makes cheap that a sound-ONLY policy would not:
# a toon WITHOUT the sound track just fights the way it always has (the track
# reads ABSENT, no slot is clickable, the loop moves on), and an emptied sound
# track is not an empty bag -- which is why ``_attack_tracks`` widens the
# empty-bag exit to all three rather than leaving it on ``track_order``, or a
# toon with a full throw bag and no horns would RUN from a winnable fight.
#
# One interaction to know about while this is in force: the START gate and the
# mid-run restock measure THROW and SQUIRT only (``gag_stock.ATTACK_TRACKS`` is
# not parameterised), so they can neither see SOUND running down nor restock it
# -- the gag shop trip buys throw and squirt, which is now the fallback rather
# than the plan.  ``--no-gag-check`` is the switch if that detour gets in the
# way of a hunt.
# ---------------------------------------------------------------------------


class _SoundFirstMixin:
    """Prefer SOUND every round; fall back to the shipped throw/squirt rotation."""

    def _round_order(self) -> list[int]:
        rest = [t for t in super()._round_order() if t != SOUND]
        return [SOUND] + rest

    def _attack_tracks(self) -> tuple[int, ...]:
        # What "the bag is empty" is judged over: SOUND counts, so a toon out of
        # throw and squirt but holding horns keeps fighting.
        return (SOUND,) + tuple(t for t in self.track_order if t != SOUND)


class SoundFirstPolicy(_SoundFirstMixin, ThrowSquirtPolicy):
    """TEMPORARY sound-first single-cog policy (runs from a 2+ roster, as v1 does)."""


class SoundFirstMultiCogPolicy(_SoundFirstMixin, MultiCogPolicy):
    """TEMPORARY sound-first policy for ``--battle-ui v2``.

    ``focus`` still names the cog whose LEVEL the gag column is matched to, and
    still names the target for a throw/squirt fallback round.  On a SOUND round
    it decides nothing about who is hit -- sound hits the whole roster, so the
    base nulls the target for it, since every SOUND gag is a GROUP gag and the
    game raises no "WHICH COG?" panel for one (see :func:`needs_cog_target`).
    """
