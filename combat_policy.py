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

from combat_vision import BattleState, TRACKS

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


@dataclass
class CombatAction:
    """One round's decision.

    kind: "gag" | "pass" | "run" | "sos" | "retry"
    track/slot: gag grid coordinates when kind == "gag"
    target: cog roster index for single-target gags, else None
    fallback_reason: when the policy could NOT use its preferred track and
        deviated (e.g. THROW round but THROW depleted -> fell back to SQUIRT),
        a human-readable reason.  The controller logs it and surfaces it on
        ``BattleDebugState.fallback_reason`` so the dashboard shows WHY the
        alternation deviated (throw-twice diagnosis, FM-13).  None when the
        preferred track was used.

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
    """

    def __init__(self, level_slot_offset: int = -1,
                 track_order: tuple[int, ...] = (THROW, SQUIRT)) -> None:
        self.level_slot_offset = level_slot_offset
        self.track_order = track_order
        self._round = 0            # confirmed attack rounds (alternation parity)

    def commit(self) -> None:
        """Advance the alternation parity (a chosen gag actually registered)."""
        self._round += 1

    def reset(self) -> None:
        self._round = 0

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
            return CombatAction(kind="run")
        if not state.cogs:
            # A panel-up frame with no readable cog plate is a read failure,
            # not an empty battle -- ask the controller to retry, never pass.
            return CombatAction(kind="retry")
        cog = state.cogs[0]
        level = cog.level if cog.level is not None else 1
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
                # single cog -> no target-selection step
                return CombatAction(kind="gag", track=track, slot=slot,
                                    target=None, fallback_reason=reason)
        # Panel up but no attack gag clickable: unreadable/depleted grid.
        return CombatAction(kind="retry")
