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

# The tracks the current combat policy actually attacks with.  The sufficiency
# rule consults ONLY these -- it is a question about whether a fight can be
# finished, and `ThrowSquirtPolicy` throws nothing else.
ATTACK_TRACKS = (THROW, SQUIRT)

# Every track, in the order a restock should prefer them: the two the policy
# attacks with, then SOUND (group damage, and the third track a TTC toon
# usually has), then the four it cannot currently use at all.  Same names as
# `gag_reader.TRACK_ROWS` / `combat_vision.TRACKS` / `battle_report.TRACK_NAMES`
# so a stock read anywhere compares against a stock read anywhere else; the
# ORDER differs from those deliberately, because those are screen rows and this
# is a preference.
ALL_TRACKS = (THROW, SQUIRT, "SOUND", "TOON-UP", "TRAP", "LURE", "DROP")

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
    unlocked: Dict[str, tuple] = field(default_factory=dict)
    confidence: float = 0.0
    fight_level: int = FIGHT_LEVEL
    low_threshold: int = LOW_LEVEL_THRESHOLD
    # How many gags the toon's pouch holds, when the gag page's sticky note
    # read (`gag_reader.read_pouch_capacity`).  None means "not read", never
    # "small": it is a CEILING on a shop order and nothing else, so an absent
    # one simply leaves the order unbounded, which is what it always was.
    pouch: Optional[int] = None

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

    @property
    def unread_tracks(self) -> list[str]:
        """Attack tracks the rule has no evidence about.

        Precisely: tracks whose DECIDING cell (:meth:`stock_level_for`) did not
        read -- which includes, but is wider than, a track nothing read from at
        all.  Not the same question as :attr:`readable`, and the difference is
        what let a toon with 0 gags in both tracks through the START gate on
        2026-07-29: :meth:`sufficient` needs BOTH tracks low, and a track with
        no evidence is never low, so ONE silent track is enough to make a spent
        bag report as fine -- silently, because the bag as a whole "read".  The
        rule is right to refuse to guess; what was missing is anyone saying so.
        `preflight` warns on this list.
        """
        return [
            t for t in ATTACK_TRACKS
            if not self.level_read(t, self.stock_level_for(t))
        ]

    def unlocked_levels(self, track: str) -> tuple:
        """Every level of ``track`` the toon owns, lowest first.

        The same evidence split as :meth:`top_unlocked_level`, and it exists
        for the same reason one level up: `indoor_ui_actions.restock_order`
        fills the pouch from the top level DOWN, so it needs the whole list and
        not just its maximum -- and taking that list from ``counts`` would drop
        every unlocked level whose badge digit abstained, which is exactly the
        level a fill is most likely to be shopping for.  ``counts`` is the
        fallback so a hand-built stock (tests, injected fixtures) still fills.
        """
        found = self.unlocked.get(track)
        if found:
            return tuple(sorted(int(level) for level in found))
        levels = self.counts.get(track) or {}
        return tuple(sorted(int(level) for level in levels))

    def top_unlocked_level(self, track: str) -> Optional[int]:
        """The highest level of ``track`` the toon has, or None if unknown.

        **Unlocked is not the same question as counted**, and conflating them
        was a live bug (2026-07-29, second report): this used to take the keys
        of ``counts``, i.e. the levels whose count BADGE parsed, on the
        reasoning that `gag_reader` only records a level whose cell read as
        unlocked anyway.  True, but backwards -- the reader drops a cell whose
        badge abstains, so an unlocked top level whose number could not be read
        silently reads as one level LOWER.

        A toon who has just unlocked level 2 and holds ONE of it is exactly
        that case: a lone "1" is the hardest glyph on the page, it abstained,
        level 2 vanished, and the rule judged the track on its level-1 stock --
        of which a new toon has plenty.  The bot reported "stocked" on a toon
        with two gags to its name.

        So occupancy now travels separately, in ``unlocked``, which
        `gag_reader` fills from :func:`gag_reader.is_cell_unlocked` -- a
        blue-fraction test with a wide margin (0.66-0.85 against ~0) and far
        more reliable than any 6 px digit.  ``counts`` is the fallback so a
        hand-built stock (tests, injected fixtures) still behaves.
        """
        unlocked = self.unlocked.get(track)
        if unlocked:
            return max(int(level) for level in unlocked)
        levels = self.counts.get(track) or {}
        return max(levels) if levels else None

    def inherit_unlocked(self, other: "Optional[GagStock]") -> None:
        """Take ``other``'s occupancy map, union'd with what this one counted.

        For the one caller that swaps a stock read from a source with no
        occupancy information onto one that has it: the live loop folds
        `battle_report`'s post-fight bag over the book survey's.  The battle
        panel shows only what the toon owns, so its counts ARE occupancy as far
        as they go -- but a level holding zero can read as nothing at all, and
        the freshly unlocked level 2 that this whole rule turns on is exactly
        the level most likely to be empty after a fight.  Without this, one
        battle undoes the book's answer and the toon is judged on level 1 again.

        The union rather than a copy, because the book's map can be stale in the
        other direction too: a toon can unlock a level at a reward screen, and
        the battle grid is then the fresher witness.

        The POUCH comes across the same seam and for the same reason: only the
        book's sticky note prints it, so a fight that publishes a fresher bag
        would otherwise throw the pouch away and leave the next shop order with
        no ceiling.  A pouch grows about five times in a toon's whole life, so
        the stale one is right for months; a fresher reading still wins.
        """
        if self.pouch is None:
            self.pouch = getattr(other, "pouch", None)
        # Every track, not only the attack pair: the restock policy fills the
        # pouch from ALL of them, so dropping SOUND's occupancy here would make
        # a fight silently narrow the next shop order.
        seen = set(self.unlocked) | set(self.counts) \
            | set(getattr(other, "unlocked", {}) or ())
        tracks = tuple(t for t in ALL_TRACKS if t in seen) or ATTACK_TRACKS
        levels: Dict[str, set] = {
            track: set(self.unlocked.get(track) or ())
            | set(self.counts.get(track) or {})
            for track in tracks
        }
        for track in tracks:
            levels[track] |= set(getattr(other, "unlocked", {}).get(track) or ())
        self.unlocked = {
            track: tuple(sorted(found))
            for track, found in levels.items() if found
        }

    def stock_level_for(self, track: str) -> int:
        """The level ``track`` is judged and restocked at.

        Highest unlocked, capped at :attr:`fight_level`.  See the module
        docstring for why it is both and not either.  A track nothing is known
        about falls back to the cap, which is what the rule did for every track
        before this existed.
        """
        top = self.top_unlocked_level(track)
        return self.fight_level if top is None else min(top, self.fight_level)

    def level_read(self, track: str, level: int) -> bool:
        """Did THIS cell produce a number?  (Distinct from "it is unlocked".)"""
        return level in (self.counts.get(track) or {})

    def is_track_low(self, track: str) -> bool:
        """True when this track is spent at the level the bot fights with.

        **An unread cell is not evidence of an empty one** -- at the one cell
        the rule turns on.  ``count`` returns 0 for anything missing, so a
        deciding cell that could not be parsed would otherwise read as zero and
        send a fully stocked toon to the shop, which is the failure
        `battle_report`'s gag read is already built to avoid ("an unread track
        looks empty, which looks low, which routes a stocked toon to the gag
        shop and parks the bot there").

        It is not hypothetical: the reader has abstained on a full pouch's "10"
        and on a freshly unlocked "1", both live on 2026-07-29.  The
        counter-risk is FM-35 -- no evidence reads as "fine" and an empty bag
        starts a mission -- which is why `preflight` warns loudly on exactly
        this condition (``unread_tracks``) rather than the two failures being
        traded off silently.

        The evidence is the DECIDING cell, not the track: a track can be half
        read and still answer the question, and could not before.  A level-1
        count is no evidence at all about a toon who fights with level 2.
        """
        level = self.stock_level_for(track)
        if not self.level_read(track, level):
            return False
        return self.count(track, level) <= self.low_threshold

    @property
    def pouch_full(self) -> bool:
        """Is the pouch full of attack gags, on the evidence actually read?

        ``total`` counts only the levels whose badge parsed, in the two attack
        tracks -- a LOWER bound on what the toon is carrying -- so this fires
        only when those alone already fill the pouch.  It cannot be a false
        positive; it can easily be a false negative, which is the safe way
        round for something that suppresses a shop trip.

        False whenever the pouch did not read, exactly as everything else here
        treats an abstention.
        """
        return self.pouch is not None and self.total >= self.pouch

    @property
    def sufficient(self) -> bool:
        """False when BOTH attack tracks are out at the fight level.

        One low track is fine -- the policy falls back to the other for that
        round.  Both low means a fight it enters cannot be finished.

        **A FULL POUCH IS ALWAYS SUFFICIENT**, whatever the deciding cell says,
        because a shop trip cannot change it: every cell greys out and the bot
        walks home with what it left with.  That loop is old and was documented
        long before it could be detected -- "a toon carrying 20 level-1 gags
        cannot buy the level-3s the sufficiency rule wants, and no number of
        trips will change that" (`preflight.RestockTrip.restocked`, whose
        ``max_rounds`` cap is the band-aid this replaces).  Reading the pouch
        (`gag_reader.read_pouch_capacity`) is what finally made the question
        answerable, and it matters more under the top-down restock policy: that
        policy deliberately fills the pouch with the toon's BEST gags, which for
        a developed toon can leave the fight level -- capped at
        :data:`FIGHT_LEVEL` -- holding nothing at all.
        """
        if self.pouch_full:
            return True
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
            if self.top_unlocked_level(track) is None:
                # NOT "T3:0". A track nothing is known about has no level and
                # no count, and printing the fallback level with a zero beside
                # it is a confident lie -- it is what put "expects level 3" on
                # the dashboard of a toon whose gags stop at level 1.
                bits.append(f"{track[0]}?:?")
                continue
            level = self.stock_level_for(track)
            # The level is known even when its count is not, and saying so is
            # the point: a toon who has just unlocked level 2 must see the rule
            # move to "T2:" the moment that cell lights up, whether or not its
            # badge digit parsed. "T1:10" on such a toon is how the second
            # 2026-07-29 report started.
            count = (self.count(track, level)
                     if self.level_read(track, level) else "?")
            bits.append(f"{track[0]}{level}:{count}")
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
        if self.pouch is not None:
            rows.append(f"pouch {self.pouch}")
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
