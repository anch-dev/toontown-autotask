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

    kind: "gag" | "pass" | "run" | "sos"
    track/slot: gag grid coordinates when kind == "gag"
    target: cog roster index for single-target gags, else None
    """

    kind: str = "pass"
    track: int | None = None
    slot: int | None = None
    target: int | None = None

    def describe(self) -> str:
        if self.kind == "gag":
            name = TRACKS[self.track] if self.track is not None else "?"
            t = f" -> cog {self.target}" if self.target is not None else ""
            return f"gag {name}[{self.slot}]{t}"
        return self.kind


class CombatPolicy:
    """Interface for combat strategies (see module docstring)."""

    def choose(self, state: BattleState) -> CombatAction:
        raise NotImplementedError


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
