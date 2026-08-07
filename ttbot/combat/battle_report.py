"""What a finished battle tells the rest of the bot -- the combat->task seam.

Until now a fight was a black box with a string on the far side: the runner
went BATTLE -> ACQUIRING, ``BattleHandler.last_battle_summary`` got a human
sentence for the dashboard, and nothing structured crossed back.  Two things
the bot needs were lost there:

* **What was fought.**  ``TaskExecutor`` counts a won battle as one defeat
  toward a cog hunt no matter which cog it was, so a "defeat 3 level 3+ Cogs"
  task banked whatever wandered into the toon (FM-20).  The battle UI *does*
  read the cog's level every CHOOSING frame, TTR-calibrated -- it was simply
  never handed anywhere.
* **What it cost.**  The gag panel is a per-track, per-level inventory read
  once a round, and ``combat_vision.TRACKS`` uses the very same track names as
  :mod:`gag_stock`.  Meanwhile the START preflight gates on the gag stock read
  by the *last Shticker-book survey*, which a fight has since invalidated -- so
  a toon that spent its last two level-3 throws still looked stocked.

:class:`BattleReport` is that structured hand-back, and this module is pure:
stdlib + :mod:`gag_stock`, everything else duck-typed (a ``BattleSummary``, a
``BattleState``).  No cv2, no torch, no capture -- so the seam unit-tests on
synthetic states with no game and no GPU, exactly like ``gap_planner`` and
``preflight`` do for their own decisions.

Direction of the seam
---------------------
Combat REPORTS, the caller JUDGES.  ``BattleHandler`` deliberately imports only
stdlib + ``mission_contracts`` at module load (that is what keeps it testable
without a GPU), and it has no business knowing what a task wants.  So it
publishes a report; the executor asks :func:`hunt_verdict` whether that report
satisfies *its* homing spec, and the live loop feeds ``report.gags`` back into
the survey the preflight reads.  Nothing in the combat stack learns the word
"task".

Reading the bag out of a battle
-------------------------------
Two wrinkles make this more than a transcription:

* **The freshest legible grid is one action stale.**  The panel is gone by the
  time the battle exits (that IS the exit signal), so the last frame that could
  be read is the last CHOOSING frame -- missing the gags thrown since.  With
  ``gag_stock.LOW_LEVEL_THRESHOLD`` at 1 that off-by-one decides the whole
  sufficiency rule, so the machine records every CONFIRMED gag spend and
  :func:`stock_from_state` subtracts the ones committed after the snapshot was
  taken.  Confirmed, not chosen: a click that never registered is re-issued on
  the same track (FM-13) and must not be billed twice.
* **Freshest is not the same as best**, which is the 2026-07-29 "the bag is
  wrong after a fight" report and the reason :func:`better_snapshot` exists.
  Two things were wrong with taking the newest legible frame.  A cell holding
  nothing prints a legible ``0``, so an EMPTY bag is a fully legible grid --
  and :func:`_grid_legible` was testing the count for truth, which discarded
  1 116 of the 1 145 recorded panel frames in ``20260729-113514``, published no
  stock for the fight at all, and left the live loop showing the pre-fight book
  survey of a toon that had just thrown its last gag.  And a grid that reads
  SHORT is indistinguishable from a poor toon on the frame it reads short on:
  in ``20260727-020833`` one fight read eleven gags for 390 straight frames
  while the sticky note, on the 41 where it parsed, said thirteen.  So the
  machine keeps the freshest frame the note CORROBORATED and only falls back to
  an unchecked one when no corroborated frame exists.
* **A partial read under-reports, and under-reporting is not free.**  A track
  whose badges did not parse looks *empty*, which reads as "low" and would send
  a perfectly stocked toon on a gag-shop detour -- and a detour parks the bot
  waiting for the user, which is worse than it sounds for an unattended run.
  There is a cross-check to hand: the sticky note's "N / M" total.  When it
  agrees with the summed grid the read is coherent (confidence 1.0); when it
  contradicts it the grid is provably partial and the report carries NO stock
  at all rather than a plausible-looking wrong one; with no note to check
  against the read stands at 0.5.  Callers publish on
  ``>= MIN_PUBLISH_CONFIDENCE``, i.e. anything but positive evidence of a bad
  read.

Cog identity, today and later
-----------------------------
``cog_levels`` is populated now -- it costs nothing, the plates are already
read -- and closes the "level 3+" half of FM-20 on its own.  ``cog_names`` is
in the shape and always empty: a name needs the top-right info panel, which
only exists after clicking the cog's face, and that click does not exist yet
(COMBAT.md TODO 1b).  :func:`hunt_verdict` already consults it, so landing the
click later is a one-line change here and none at the call sites.

:func:`hunt_verdict` is LENIENT in the same asymmetric way the homing lock is
(CLAUDE.md, FM-18): only evidence actually READ can reject a battle.  An
unread level or an unread name contradicts nothing and the defeat counts.
Being strict here would silently stall a hunt every time a plate failed to
parse, and the executor's VERIFY phase already catches a systematic overcount
by trusting the book's N/M over its own tally.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

from ttbot.tasks.gag_stock import GagStock

# ``combat_vision.TRACKS``, inlined: the panel's row order, which is what a
# policy's ``CombatAction.track`` indexes into.  Inlined rather than imported
# because combat_vision pulls cv2/PIL and this module must stay importable
# (and testable) on its own.
TRACK_NAMES = ("TOON-UP", "TRAP", "LURE", "SOUND", "THROW", "SQUIRT", "DROP")

# Below this, a caller should not overwrite what it already believes about the
# gag bag: the grid read contradicted the sticky-note total, so it is provably
# partial (see the module docstring).
MIN_PUBLISH_CONFIDENCE = 0.5

# Confidence levels the stock reader hands back.
CONF_CORROBORATED = 1.0     # summed grid == the sticky note's "N / M"
CONF_UNCHECKED = 0.5        # grid read, no note to check it against
CONF_CONTRADICTED = 0.0     # the note says otherwise -- the grid is partial


# ---------------------------------------------------------------------------
# The gag bag, out of a battle frame
# ---------------------------------------------------------------------------

def _grid_legible(state: Any) -> bool:
    """Did this frame show a gag panel with at least one readable badge?

    Used by the machine to decide which frame is worth remembering, and here to
    reject a frame that has a panel bbox but nothing in it.

    **A badge reading ``0`` is a reading**, and the truthiness test this used to
    be (``and slot.count``) is the whole of the 2026-07-29 "the bag is wrong
    after a fight" report.  Every gag cell the toon has emptied prints a legible
    ``0`` -- level 1 does on literally every recorded battle frame -- so a bag
    that is genuinely EMPTY reads as a perfectly legible grid of zeros, and
    calling that "no legible gag panel" throws away the one frame the run most
    needs.  Measured over ``recordings/20260729-113514``: of 1 145 frames whose
    gag panel was on screen, **1 116 read ``THROW {1:0, 2:0} SQUIRT {1:0, 2:0}``
    and every one of them was discarded here**, so the fight published no stock
    at all and the live loop kept the minutes-old book survey -- a spent toon
    showing three of each on the dashboard and passing the START gate.  It is
    FM-35 arriving through the battle seam instead of the reader.

    The question is exactly the one :func:`_raw_counts` answers: did any badge
    on this panel parse?  ``occupied`` is not asked, because `combat_vision`
    sets it True for a blue cell whose badge did NOT parse -- occupancy is a
    different signal, and it travels separately (:func:`_raw_unlocked`).
    """
    if state is None or getattr(state, "panel_bbox", None) is None:
        return False
    for track in getattr(state, "tracks", None) or ():
        for slot in getattr(track, "slots", None) or ():
            if getattr(slot, "count", None) is not None:
                return True
    return False


def _raw_unlocked(state: Any) -> dict[str, tuple]:
    """``unlocked[track] -> (levels the panel shows the toon OWNING)``.

    Distinct from :func:`_raw_counts`, and `gag_stock.top_unlocked_level`
    explains at length why conflating the two is a bug: a cell can be plainly
    unlocked (`combat_vision` sets ``occupied`` from the blue backing, or from a
    parsed badge) while its 6 px digit abstains, and deriving occupancy from the
    counts then reports the track one level LOWER than the toon really has --
    which judges a toon who fights with level 2 on its level-1 stock.

    The battle panel is a *better* witness of occupancy than the book survey for
    one case the book cannot see at all: a level unlocked at a reward screen
    mid-run.  That is why `gag_stock.inherit_unlocked` unions rather than
    copies, and why this is worth reading rather than leaving to the fallback.
    """
    unlocked: dict[str, tuple] = {}
    for track in getattr(state, "tracks", None) or ():
        name = getattr(track, "name", None)
        if not name:
            continue
        levels = tuple(
            index + 1
            for index, slot in enumerate(getattr(track, "slots", None) or ())
            if getattr(slot, "occupied", False)
            or getattr(slot, "count", None) is not None
        )
        if levels:
            unlocked[name] = levels
    return unlocked


def _raw_counts(state: Any) -> dict[str, dict[int, int]]:
    """``counts[track][level]`` straight off the panel grid.

    Column ``k`` is gag level ``k + 1`` (levels unlock strictly left to right --
    the same mapping ``ThrowSquirtPolicy.level_slot_offset`` encodes).  Only
    slots whose badge actually parsed are recorded; an unread badge is absent,
    never a zero, so a partial read stays visibly partial.
    """
    counts: dict[str, dict[int, int]] = {}
    for track in getattr(state, "tracks", None) or ():
        name = getattr(track, "name", None)
        if not name:
            continue
        levels: dict[int, int] = {}
        for index, slot in enumerate(getattr(track, "slots", None) or ()):
            count = getattr(slot, "count", None)
            if count is None:
                continue
            levels[index + 1] = int(count)
        if levels:
            counts[name] = levels
    return counts


def _apply_spent(
    counts: dict[str, dict[int, int]],
    spent: Iterable[tuple[int, int]],
    track_names: Sequence[str],
) -> dict[str, dict[int, int]]:
    """Subtract confirmed ``(track index, slot index)`` gag spends, in place-safe.

    Spends are the machine's record of gags whose click was CONFIRMED (the
    phase left CHOOSING), which is the only kind that actually left the bag.  A
    spend against a level the grid never read is dropped rather than invented:
    guessing a starting count to decrement is how an unread track would turn
    into a confident wrong number.
    """
    for track_index, slot_index in spent:
        if not (0 <= track_index < len(track_names)):
            continue
        name = track_names[track_index]
        levels = counts.get(name)
        if levels is None:
            continue
        level = slot_index + 1
        if level in levels:
            levels[level] = max(0, levels[level] - 1)
    return counts


def grid_confidence(state: Any) -> float:
    """How far this ONE frame's grid agrees with its own sticky-note total.

    The same three verdicts :func:`stock_from_state` reports, asked of a frame
    before any spend is applied, so the machine can choose WHICH frame to
    remember instead of blindly taking the newest legible one.  See
    :func:`better_snapshot`.
    """
    if not _grid_legible(state):
        return CONF_CONTRADICTED
    counts = _raw_counts(state)
    if not counts:
        return CONF_CONTRADICTED
    note = getattr(state, "total_gags", None)
    if note is None:
        return CONF_UNCHECKED
    summed = sum(v for levels in counts.values() for v in levels.values())
    try:
        carried = int(note[0])
    except (TypeError, ValueError, IndexError):
        return CONF_UNCHECKED
    return CONF_CORROBORATED if summed == carried else CONF_CONTRADICTED


def better_snapshot(current: Any, candidate: Any) -> bool:
    """Should ``candidate`` replace ``current`` as the fight's remembered grid?

    "The freshest legible frame" is the obvious rule and it is wrong in one
    measurable way.  A grid read is a per-badge OCR of 6 px digits and it can
    come back *coherent* or *short*; over ``recordings/20260727-020833`` one
    fight read ``THROW {1:0,2:0,3:1} SQUIRT {1:0,2:5,3:5}`` -- eleven gags --
    on 390 consecutive panel frames while the sticky note, on the 41 of them
    where it parsed, said **13**.  Two gags the grid never found.  Under the
    freshest-frame rule the fight publishes whichever of those 390 happened to
    be last, i.e. a bag two gags short, at ``CONF_UNCHECKED`` -- because the
    note that would have caught it is not on that particular frame.

    So a snapshot the note CORROBORATED is only ever replaced by another
    corroborated one.  The staleness that costs is exactly the staleness
    ``spent`` already repairs (a round's difference is the gag that round threw,
    and that gag is recorded), which is why this is the same trade the live
    loop's fold already states out loud: stale-but-true beats fresh-but-wrong.
    """
    quality = grid_confidence(candidate)
    if quality <= CONF_CONTRADICTED:
        return False
    return quality >= grid_confidence(current)


def stock_from_state(
    state: Any,
    *,
    spent: Iterable[tuple[int, int]] = (),
    track_names: Sequence[str] = TRACK_NAMES,
) -> tuple[Optional[GagStock], float, str]:
    """Turn a battle frame's gag panel into a :class:`GagStock`.

    Returns ``(stock, confidence, note)``; ``stock`` is None when nothing
    legible was there or when the sticky-note total proves the read partial.
    ``spent`` decrements the gags committed since this frame was captured (see
    the module docstring on staleness).

    ``track_names`` maps the policy's track INDEX onto the panel's track NAME.
    """
    # Coherence is judged on the RAW frame -- grid against the note that was
    # read off the same pixels -- and only then are the spends applied.  The
    # two used to be entangled (both sides decremented by ``len(spent)``),
    # which is only equivalent while every spend lands: a spend against a level
    # the grid never read is DROPPED and one against a cell already showing
    # zero is CLAMPED, and either moved the note without moving the grid and
    # turned a perfectly coherent frame into a "partial read" that published
    # nothing.  Asking the question before the arithmetic makes it unarguable.
    if not _grid_legible(state):
        return None, CONF_CONTRADICTED, "no legible gag panel in the battle"
    raw = _raw_counts(state)
    if not raw:
        return None, CONF_CONTRADICTED, "no gag counts parsed"
    confidence = grid_confidence(state)
    if confidence <= CONF_CONTRADICTED:
        note = getattr(state, "total_gags", None)
        summed = sum(v for levels in raw.values() for v in levels.values())
        return (
            None,
            CONF_CONTRADICTED,
            f"partial grid read: {summed} counted, the bag says {note[0]}",
        )

    counts = _apply_spent(raw, list(spent), track_names)
    summed = sum(v for levels in counts.values() for v in levels.values())
    if confidence >= CONF_CORROBORATED:
        detail = f"{summed} gag(s), matches the bag total"
    else:
        detail = f"{summed} gag(s) read, no bag total to check against"
    # Occupancy travels with the counts, never derived from them
    # (``_raw_unlocked``): the level a freshly-unlocked track is judged at is
    # exactly the level most likely to be holding zero after a fight, and
    # `gag_stock` reads ``unlocked`` to find it.
    stock = GagStock(
        counts=counts, unlocked=_raw_unlocked(state), confidence=confidence
    )
    return stock, confidence, f"{stock.describe()} ({detail})"


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BattleReport:
    """The structured result of one fight, for whoever cares about it.

    Additive by construction (every field defaults), because both consumers --
    the executor's tally gate and the live loop's gag refresh -- read it with
    ``getattr`` through the duck-typed handler and must survive a handler that
    predates a field.
    """

    outcome: str = "unknown"        # "exited" | "escape" | "stalled" | ...
    ran_away: bool = False
    rounds: int = 0
    # The last roster the plates actually parsed.  ``cog_names`` is filled in by
    # battle UI v2's info-panel reads and is a tuple of Nones under v1.
    cog_levels: tuple[Optional[int], ...] = ()
    cog_names: tuple[Optional[str], ...] = ()
    gags: Optional[GagStock] = None
    gag_confidence: float = 0.0
    gag_note: str = ""
    # Battle UI v2: which cogs DIED in this fight, as ``cog_roster.DefeatedCog``
    # records.  Empty under v1, which is what keeps the tally there at exactly
    # the one-defeat-per-won-battle it has always been -- see hunt_verdict.
    # A fight can now legitimately defeat more than one cog, and there is no
    # other way for the caller to learn that.
    cogs_defeated: tuple[Any, ...] = ()
    # Did this fight TRACK its roster (battle UI v2)?  Distinct from
    # ``cogs_defeated`` being non-empty, and the difference is the whole point:
    # a tracked fight that killed nothing means ZERO, while an untracked one
    # means "nobody counted" and falls back to the old one-per-won-battle.
    # Without it the FM-81 echo -- a re-entered finished fight, won, no cog
    # defeated -- would land in the legacy branch and bank 1 after all.
    roster_tracked: bool = False

    @property
    def defeated_levels(self) -> tuple[int, ...]:
        return tuple(int(c.level) for c in self.cogs_defeated
                     if getattr(c, "level", None) is not None)

    @property
    def defeated_names(self) -> tuple[str, ...]:
        return tuple(str(c.name) for c in self.cogs_defeated
                     if getattr(c, "name", None))

    @property
    def won(self) -> bool:
        """A clean win in place: the battle exited and the toon did not run.

        Not the same as "a cog died" -- a sad toon has no reference capture and
        would also exit (CLAUDE.md's deferred coverage note).  It is exactly the
        condition the runner already resumes a leg on, which is the transition
        the executor's tally hangs off.
        """
        return self.outcome == "exited" and not self.ran_away

    @property
    def levels_read(self) -> tuple[int, ...]:
        return tuple(v for v in self.cog_levels if v is not None)

    def describe(self) -> str:
        bits = [f"outcome={self.outcome}", f"rounds={self.rounds}"]
        if self.ran_away:
            bits.insert(0, "ran away")
        if self.levels_read:
            bits.append("levels=" + ",".join(str(v) for v in self.levels_read))
        named = [n for n in self.cog_names if n]
        if named:
            bits.append("cogs=" + ",".join(named))
        if self.cogs_defeated:
            bits.append("defeated " + ", ".join(
                c.describe() for c in self.cogs_defeated))
        if self.gag_note:
            bits.append(f"gags {self.gag_note}")
        return " | ".join(bits)


def _roster(summary: Any) -> Any:
    """The last battle state that actually parsed a cog roster.

    ``summary.last_state`` at the end of a fight is a post-battle frame with no
    plates on it (an empty roster is the whole exit condition), so the levels
    have to come from the machine's sticky ``last_parsed`` memory -- the same
    one the dashboard dims and shows through an attack movie.
    """
    debug = getattr(summary, "debug", None)
    parsed = getattr(debug, "last_parsed", None)
    if parsed is not None and getattr(parsed, "cogs", None):
        return parsed
    last = getattr(summary, "last_state", None)
    if last is not None and getattr(last, "cogs", None):
        return last
    return None


def report_from_summary(
    summary: Any,
    *,
    ran_away: bool = False,
    track_names: Optional[Sequence[str]] = None,
) -> BattleReport:
    """Build a :class:`BattleReport` from a duck-typed ``BattleSummary``.

    Tolerates a summary that predates the ``spent_gags`` / ``last_grid_state``
    fields (the test fakes, and any older recording replayed through here): it
    simply reports no gag stock rather than raising.
    """
    if summary is None:
        return BattleReport(ran_away=ran_away)
    roster = _roster(summary)
    cogs = list(getattr(roster, "cogs", None) or ())
    levels = tuple(getattr(c, "level", None) for c in cogs)
    # Named only under battle UI v2, where the machine clicks each plate open
    # and reads the top-right info panel; a v1 summary yields all-None, which is
    # what it always did.  The tuples stay parallel either way.
    names: tuple[Optional[str], ...] = tuple(
        getattr(c, "name", None) for c in cogs)
    # The fight's OWN roster tracker (cog_roster.CogRoster), when it had one.
    #
    # CLOSED HERE, and only here, because this is the one place that knows both
    # halves of the question: the machine knows the outcome and this knows
    # ``ran_away``, and a successful RUN reports ``exited`` exactly like a win
    # does.  Closing it in the machine would therefore bank every cog of a fight
    # the toon fled -- so the machine only logs, and the roster is finished
    # against the real verdict.
    tracker = getattr(summary, "roster", None)
    defeated: tuple[Any, ...] = ()
    tracked = False
    if tracker is not None:
        try:
            won = str(getattr(summary, "outcome", "")) == "exited" and not ran_away
            tracker.finish(won=won)
            defeated = tuple(getattr(tracker, "defeated", None) or ())
            tracked = True
        except Exception:       # a duck-typed fake without the shape: no claim
            defeated, tracked = (), False

    kwargs: dict[str, Any] = {}
    if track_names is not None:
        kwargs["track_names"] = track_names
    grid_state = getattr(summary, "last_grid_state", None)
    spent_all = list(getattr(summary, "spent_gags", None) or ())
    # Only the spends committed AFTER the snapshot: the grid the frame showed
    # already had the earlier ones taken out of it.
    since = int(getattr(summary, "last_grid_spent", 0) or 0)
    stock, confidence, note = stock_from_state(
        grid_state, spent=spent_all[since:], **kwargs
    )
    return BattleReport(
        outcome=str(getattr(summary, "outcome", "unknown")),
        ran_away=bool(ran_away),
        rounds=int(getattr(summary, "rounds", 0) or 0),
        cog_levels=levels,
        cog_names=names,
        gags=stock,
        gag_confidence=confidence,
        gag_note=note,
        cogs_defeated=defeated,
        roster_tracked=tracked,
    )


# ---------------------------------------------------------------------------
# The judgment (the caller's half of the seam)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HuntVerdict:
    """Does this fight count toward the running cog task, and for how many?

    ``count`` is how many defeats to bank.  It is 1 for every fight a v1 battle
    could report -- one fight, one cog, one defeat -- and only battle UI v2,
    which can both FIGHT a multi-cog battle and tell which of them died, ever
    returns more.  ``counts`` stays the bool the old call site read.
    """

    counts: bool = True
    reason: str = ""
    count: int = 1

    def __bool__(self) -> bool:
        return self.counts


def hunt_verdict(
    report: Any,
    *,
    min_level: Optional[int] = None,
    allowed_names: Sequence[str] = (),
) -> HuntVerdict:
    """Judge a battle against a cog hunt's spec -- leniently.

    The spec is the homing spec the leg was armed with (``HomeTarget``):
    ``min_level`` is the task's level floor and ``allowed_names`` the
    classifier-vocabulary allow-list (empty = "any cog", which nothing can
    fail).  Both are matched exactly as the homing lock matches them, and for
    the same reason (FM-18): the check is asymmetric.  Evidence READ can
    reject; missing evidence never does.

      * a level was read and every cog in the roster is below the floor -> the
        wrong cog was fought, do not count it.
      * a name was read and none is on the allow-list -> likewise.  (Nothing
        reads a name yet, so this branch is dormant.)
      * anything unread -> counts.  A plate that failed to parse is not
        evidence of a wrong cog, and refusing the tally on it would stall a
        hunt on an OCR hiccup while the executor's VERIFY phase is already
        there to catch a real systematic overcount.

    A multi-cog roster counts if ANY of its cogs satisfies the spec.

    Battle UI v2 answers a sharper question and so is checked FIRST: when the
    fight TRACKED its roster, each cog it defeated is judged on its own and
    ``count`` is how many passed.  Under v1 nothing tracked, and the old
    whole-roster test below runs unchanged, banking exactly one defeat -- which
    is all a fight that could only ever kill one cog should bank.

    The branch is taken on ``roster_tracked``, NOT on the defeat list being
    non-empty, and that distinction is FM-81: a tracked fight that killed
    nothing means ZERO, and falling through to the legacy branch there would
    bank a phantom re-entry's defeat after all.
    """
    if not getattr(report, "won", False):
        return HuntVerdict(False, "the battle was not won in place", 0)

    defeated = tuple(getattr(report, "cogs_defeated", None) or ())
    if getattr(report, "roster_tracked", False) or defeated:
        if not defeated:
            return HuntVerdict(
                False, "the fight ended with no cog defeated in it", 0)
        return _verdict_over_defeats(defeated, min_level, allowed_names)

    levels = [v for v in (getattr(report, "cog_levels", None) or ()) if v is not None]
    if min_level is not None and levels:
        if not any(int(v) >= int(min_level) for v in levels):
            shown = ",".join(str(v) for v in levels)
            return HuntVerdict(
                False,
                f"cog level {shown} is below the task's level {min_level}",
            )

    allowed = tuple(n for n in (allowed_names or ()) if n)
    names = [n for n in (getattr(report, "cog_names", None) or ()) if n]
    if allowed and names:
        if not any(n in allowed for n in names):
            return HuntVerdict(
                False,
                f"{'/'.join(names)} is not one of the cogs this task wants",
            )

    return HuntVerdict(True, "", 1)


def _verdict_over_defeats(
    defeated: Sequence[Any],
    min_level: Optional[int],
    allowed_names: Sequence[str],
) -> HuntVerdict:
    """Judge each defeated cog on its own; ``count`` is how many passed.

    The same leniency as the whole-roster test, applied per cog: only evidence
    actually READ may reject one.  A cog whose plate never parsed counts, for
    the reason FM-18 gives -- an unread level is not evidence of the wrong cog,
    and a hunt stalled on an OCR hiccup is the worse failure, with VERIFY there
    to catch a systematic overcount.
    """
    allowed = tuple(n for n in (allowed_names or ()) if n)
    kept, rejected = 0, []
    for cog in defeated:
        level = getattr(cog, "level", None)
        name = getattr(cog, "name", None)
        if min_level is not None and level is not None and int(level) < int(min_level):
            rejected.append(f"{name or 'a cog'} (L{level} < {min_level})")
            continue
        if allowed and name and name not in allowed:
            rejected.append(f"{name} is not wanted")
            continue
        kept += 1
    if kept:
        reason = ""
        if rejected:
            reason = f"{kept} of {len(defeated)} count ({'; '.join(rejected)})"
        return HuntVerdict(True, reason, kept)
    return HuntVerdict(
        False, "no cog this fight defeated is one the task wants: "
               + "; ".join(rejected), 0)
