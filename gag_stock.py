"""The gag inventory model and the "do I have enough to fight?" rule.

Split deliberately from the *reading* of the inventory (`gag_reader.py`, which
needs Shticker-book reference captures to calibrate): this module is pure data
plus policy, so the sufficiency rule and every preflight decision that depends
on it are testable today, and swapping in the real reader later changes nothing
here.

`GagStock` holds counts per track and level.  Tracks use the same names as
`combat_vision` / `combat_policy` so a stock read here can be compared against
what the battle UI shows.  Levels are 1-based (level 1 is the cheapest gag in a
track, level 7 the most expensive).

The **sufficiency rule** is the user's: the bot is under-gagged when *both* of
its attack tracks are effectively out of the level it fights with, at or below
``LOW_LEVEL_THRESHOLD`` (1).  `ThrowSquirtPolicy` alternates throw/squirt at the
cog's level, so losing both at once is what actually strands a fight; one track
low is survivable because the policy already falls back to the other.

**Which level that is, is per track and depends on the toon** (2026-07-29).  It
used to be a flat :data:`FIGHT_LEVEL` of 3, which is right for a developed toon
in TTC and wrong for every new one: a toon whose tracks only go up to level 1
has *no* level-3 gags and never can, so the rule called it under-gagged
permanently.  Live that was a loop -- the preflight gate sent the toon to the
shop, the shop had every level-3 cell greyed out (a full pouch greys out
everything, and 20 level-1 gags is a full starter pouch), so nothing could be
bought, and the trip went round again.

So each track is judged at :meth:`GagStock.stock_level_for`: **the highest level
that track has unlocked, capped at** :data:`FIGHT_LEVEL`.  Both halves matter.
Without the "highest unlocked" the new toon is judged on ammo it cannot own.
Without the cap a developed toon would be judged on level 6 or 7 -- gags that
cost thousands of jellybeans and that `ThrowSquirtPolicy` would never reach for
anyway, since it matches the gag to the COG's level and TTC cogs are 1-3.  The
cap is `fight_level`, so raising it is one keyword when the bot fights harder
streets.

Ad hoc, and knowingly so: the real thing is a restock policy that knows what it
is about to fight.  This is the version that stops a new toon looping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

THROW = "THROW"
SQUIRT = "SQUIRT"

# The tracks the current combat policy actually attacks with.
ATTACK_TRACKS = (THROW, SQUIRT)

# The gag level the bot fights TTC cogs with, and the count at or below which
# that level counts as spent.
FIGHT_LEVEL = 3
LOW_LEVEL_THRESHOLD = 1


@dataclass
class GagStock:
    """Per-track, per-level gag counts.

    ``counts[track][level] -> int``.  A missing track or level reads 0 through
    :meth:`count`, so a partial read (only THROW legible, say) is still usable
    rather than an error.
    """

    counts: Dict[str, Dict[int, int]] = field(default_factory=dict)
    confidence: float = 0.0
    fight_level: int = FIGHT_LEVEL
    low_threshold: int = LOW_LEVEL_THRESHOLD

    def count(self, track: str, level: int) -> int:
        return int(self.counts.get(track, {}).get(level, 0))

    def track_total(self, track: str) -> int:
        return sum(int(v) for v in self.counts.get(track, {}).values())

    @property
    def total(self) -> int:
        return sum(self.track_total(t) for t in self.counts)

    def track_read(self, track: str) -> bool:
        """Did ANY cell of this track produce a number?

        `gag_reader` records a level only when its cell read as unlocked *and*
        its badge parsed, so an empty dict means "I could not read this track",
        never "this track is empty" -- a cell holding zero reads as a perfectly
        legible ``0``.
        """
        return bool(self.counts.get(track))

    @property
    def readable(self) -> bool:
        """Did the bag read at all?  False means the rule has no evidence."""
        return any(self.track_read(track) for track in ATTACK_TRACKS)

    def top_unlocked_level(self, track: str) -> Optional[int]:
        """The highest level of ``track`` the toon has, or None if unknown.

        `gag_reader` only puts a level in ``counts`` when its cell read as
        UNLOCKED, so the keys present ARE the unlocked levels -- there is no
        separate flag to consult and none is needed.

        The one soft spot: a cell that is unlocked but whose count could not be
        read is also skipped, so an unreadable top level reads as one lower.
        That errs toward stocking a cheaper gag, which is the harmless
        direction -- the expensive mistake is buying a level the toon cannot
        use.
        """
        levels = self.counts.get(track) or {}
        return max(levels) if levels else None

    def stock_level_for(self, track: str) -> int:
        """The level ``track`` is judged and restocked at.

        Highest unlocked, capped at :attr:`fight_level`.  See the module
        docstring for why it is both and not either.  A track nothing is known
        about falls back to the cap, which is what the rule did for every track
        before this existed.
        """
        top = self.top_unlocked_level(track)
        return self.fight_level if top is None else min(top, self.fight_level)

    def is_track_low(self, track: str) -> bool:
        """True when this track is spent at the level the bot fights with.

        **An unread track is not evidence of an empty one.**  ``count`` returns
        0 for anything missing, so a track no cell of which could be parsed
        would otherwise read as flat zero and send a fully stocked toon to the
        shop -- which is precisely the failure `battle_report`'s gag read is
        already built to avoid ("an unread track looks empty, which looks low,
        which routes a stocked toon to the gag shop and parks the bot there").

        It is not hypothetical.  `gag_reader.read_cell_count` matches the badge
        against whole numbers **0-9**, so a cell holding TEN of something
        abstains -- and ten level-1 gags is an ordinary new toon.  Every level
        of both tracks then drops out, the bag reads empty, and the bot drives
        to a shop that (with a full pouch) can sell it nothing, over and over.
        Live 2026-07-29.
        """
        if not self.track_read(track):
            return False
        return (self.count(track, self.stock_level_for(track))
                <= self.low_threshold)

    @property
    def sufficient(self) -> bool:
        """False when BOTH attack tracks are out at the fight level.

        One low track is fine -- the policy falls back to the other for that
        round.  Both low means a fight it enters cannot be finished.
        """
        return not all(self.is_track_low(track) for track in ATTACK_TRACKS)

    @property
    def low_tracks(self) -> list[str]:
        return [t for t in ATTACK_TRACKS if self.is_track_low(t)]

    def describe(self) -> str:
        """'T3:2 S3:0' -- the two numbers the rule actually turns on.

        The level is per track and printed, because it is no longer a constant:
        a new toon reads 'T1:10 S1:10' and the whole point is being able to see
        that the rule judged it on level 1 rather than on level 3.
        """
        bits = []
        for track in ATTACK_TRACKS:
            if not self.track_read(track):
                # NOT "T3:0". A track that did not read has no level and no
                # count, and printing the fallback level with a zero beside it
                # is a confident lie -- it is what put "expects level 3" on the
                # dashboard of a toon whose gags stop at level 1.
                bits.append(f"{track[0]}?:?")
                continue
            level = self.stock_level_for(track)
            bits.append(f"{track[0]}{level}:{self.count(track, level)}")
        return " ".join(bits)

    def describe_full(self) -> str:
        """Every level of both attack tracks, for logs and the tooltip."""
        rows = []
        for track in ATTACK_TRACKS:
            levels = self.counts.get(track, {})
            inner = " ".join(
                f"{lvl}:{levels.get(lvl, 0)}" for lvl in sorted(levels)
            ) or "-"
            rows.append(f"{track} {inner}")
        return " | ".join(rows)


def stock_from_pairs(
    throw: Optional[Dict[int, int]] = None,
    squirt: Optional[Dict[int, int]] = None,
    **kwargs,
) -> GagStock:
    """Convenience builder used by tests and the reader."""
    counts: Dict[str, Dict[int, int]] = {}
    if throw is not None:
        counts[THROW] = dict(throw)
    if squirt is not None:
        counts[SQUIRT] = dict(squirt)
    return GagStock(counts=counts, **kwargs)
