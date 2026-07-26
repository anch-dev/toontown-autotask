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
its attack tracks are effectively out of the level it fights with -- concretely,
when THROW level-3 and SQUIRT level-3 are both at or below
``LOW_LEVEL_THRESHOLD`` (1).  `ThrowSquirtPolicy` alternates throw/squirt at the
cog's level, so losing both at once is what actually strands a fight; one track
low is survivable because the policy already falls back to the other.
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

    def is_track_low(self, track: str) -> bool:
        """True when this track is spent at the level the bot fights with."""
        return self.count(track, self.fight_level) <= self.low_threshold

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
        """'T3:2 S3:0' -- the two numbers the rule actually turns on."""
        bits = [
            f"{track[0]}{self.fight_level}:{self.count(track, self.fight_level)}"
            for track in ATTACK_TRACKS
        ]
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
