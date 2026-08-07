"""Battle controller loop: vision -> policy -> clicks, round by round.

Flow per battle:

    wait for stable CHOOSING (multi-frame agreement)
        -> policy.choose(state)
        -> execute clicks (gag [+ target], or pass/run/sos)
        -> wait for the phase to leave CHOOSING (round movie plays)
    ... repeat until NOT_IN_BATTLE stays stable for a couple of seconds.

Battle reading is turn-based, so the loop favors robustness over speed:
phases must agree across consecutive reads before they are acted on.  The
one exception is the turn timer -- when it is readable and low the
controller acts on the current single read rather than deliberate into a
timeout.

Escape is the emergency stop, consistent with the rest of the repo
(``street_runtime.escape_pressed``; imported lazily so game-free tests can
inject their own).

Entry point for later orchestration::

    summary = run_battle(capture, policy, dry_run=True)

CLI (needs the game window)::

    .\\venv\\Scripts\\python.exe combat_controller.py [--live] [--window NAME]
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from ttbot.combat.combat_vision import (
    BattleState, CombatVision, CHOOSING, CHOOSING_TARGET, DECIDING_PHASES,
    IN_BATTLE_WAITING, NOT_IN_BATTLE, toon_panels_present,
)
from ttbot.combat.combat_actions import CombatActions
from ttbot.combat.combat_policy import CombatAction, CombatPolicy, SimpleTTCPolicy, THROW
from ttbot.combat import battle_report
from ttbot.combat.cog_roster import CogRoster, annotate as annotate_roster
def _default_escape_pressed() -> bool:
    from ttbot.mission.street_runtime import escape_pressed      # lazy: pulls in win32
    return escape_pressed()


# Which battle-UI stack a fight runs by default.  **v2 since 2026-08-07**, on
# the user's live runs: it reads the "WHICH COG?" target panel, so it fights a
# multi-cog battle instead of running from one, names each cog off the info
# panel, tracks hit points, holds its target until that cog falls, and reports
# every cog it defeated instead of assuming one per fight.  ``v1`` is the
# single-cog stack that shipped 2026-07-26 and is still selectable per run with
# ``--battle-ui v1``; it is what every recording on disk was made with.
BATTLE_UI_PROFILES = ("v1", "v2")
DEFAULT_BATTLE_UI = "v2"

# How many of the coordinate panel's four numeric rows must PARSE for the
# panel to count as on screen.  See :func:`coordinate_panel_readable`.
EXIT_COORD_ROWS = 3
# The structural fallback (FM-45): rows REGISTERED (structure found) may
# stand in for rows parsed, provided at least this many rows parsed too.
# One is not enough: the round-movie camera shows a bubble that parses
# exactly one row for seconds at a time (see the docstring's measurement).
EXIT_PARSED_ROWS = 2


def coordinate_panel_readable(result) -> bool:
    """Is the F1 coordinate bubble on screen?  (the battle-exit signal)

    The question the battle exit asks is "is the panel back", NOT "do I have a
    position".  Those came apart in FM-37: the toon won a fight standing at
    ``x = -248.569``, whose final ``9`` is a hair-thin call for the digit
    matcher (score 0.861, margin 0.0138 against ``minimum_margin`` 0.015), so
    ``coordinate_detector`` rejected that ROW — correctly, per FM-4, a weak
    glyph must never emit a plausible-looking wrong number.  The other three
    rows read perfectly.  But the probe was ``"x" in coords and "y" in
    coords``, so a panel that was plainly on screen for 43 s answered "still
    in the battle" on every frame, the fight timed out into a book reset and
    the defeat was never banked.  A standing toon reads the same digits every
    frame, so this is not a flake that clears: **any** coordinate containing a
    ``9`` at the larger bubble size takes the whole x row with it, for as long
    as the toon stands there.

    So the test is STRUCTURAL: three of the four rows, whichever three.  A
    coordinate row is an integer part, a decimal point and exactly three
    fractional digits on a shared baseline inside the ROI, and three of them
    stacked there is the bubble and essentially nothing else.  The ``x``/``y``
    clause is kept as an OR purely so this can never be a regression — every
    exit that fires today still fires.

    Measured over 7 460 recorded BATTLE-state frames, ground truth from
    ``combat_vision.find_panel`` (a CHOOSING panel is unambiguous; panel
    segments <= 25 s apart are one fight, since a round movie is 12-17 s, and
    the two longer gaps were confirmed by eye to be a toon standing on the
    street).  Scored as the debounce actually runs it — consecutive accepts at
    the machine's 0.4 s cadence, phase-swept over the 15 fps recordings and the
    WORST phase reported:

        3 913 frames, 18 blocks, toon certainly still fighting
            x&y      16 accepts, longest run 1 of the 8 needed
            3 rows    1 accept,  longest run 0
            union    17 accepts, longest run 1        <- what ships
        3 547 frames, 16 blocks, toon free (post-fight tails + two verified
        stretches of a phantom battle the bot never left)
            x&y     155 accepts, fires in 0 blocks
            union   990 accepts, fires in 3 blocks, incl. the 65 s FM-37 one

    Leaving a battle early is the dangerous direction (a false exit sends the
    runner into a coordinate hunt and then a book reset the game will not serve
    mid-fight), which is why the number that matters is the longest in-fight
    run: 1 of 8.  Not a licence to lower ``exit_coords_reads`` — the margin IS
    the debounce.

    FM-45 (2026-08-02) is FM-37 one row worse, and why parsed rows alone are
    not the structural test the paragraph above claims: the toon finished a
    fight standing at ``x = -495.455, h = 49.782`` — TWO rows containing the
    ``9`` the digit bank cannot read with margin at bubble size — so only
    ``y``/``z`` parsed, forever, and the exit starved until ``max_wait_ticks``
    reset the run.  But the detector had *registered* all four rows (digit
    slots + a decimal anchor on a shared baseline — the FM-42 placeholder path
    keeps a value-rejected row in its slot) and reported their baselines at
    confidence 0.916.  So the structural clause counts REGISTERED rows,
    ``result.baselines``, and asks only ``EXIT_PARSED_ROWS`` (2) of them to
    parse.

    TWO parsed rows, not one, and the difference is measured, not aesthetic
    (2026-08-02, 21 747 BATTLE-state frames over the 19 recordings then on
    disk, ground truth from ``find_panel`` with panel segments <= 25 s apart
    merged into one fight): the round-movie camera parks a fully drawn bubble
    inside the ROI for stretches of ~5 s mid-fight (``20260731-092044``,
    ``20260731-183120``), during which exactly ONE row parses — z or h —
    frame after frame.  With ``>= 1`` the structural clause accepts those
    stretches, worst in-fight run 12 of the 8 the debounce needs: a live
    false exit.  With ``>= 2`` the movie windows are rejected and the worst
    in-fight run is 7, identical to the shipped rule's — while the FM-45
    frame (y+z parsed, four rows registered) exits, and one more post-fight
    block than the old rule fires on the free set (12 of 19).
    """
    coordinates = getattr(result, "coordinates", None) or {}
    if len(coordinates) >= EXIT_COORD_ROWS:
        return True
    if "x" in coordinates and "y" in coordinates:
        return True
    baselines = getattr(result, "baselines", None) or ()
    return (len(baselines) >= EXIT_COORD_ROWS
            and len(coordinates) >= EXIT_PARSED_ROWS)


def battle_ui_evidence(state: BattleState) -> bool:
    """Did this frame carry ANY piece of the battle UI?

    The battle detector on the driving path is deliberately cheap -- one red
    blob of the right size and aspect (``navigate_mission.is_battle_frame`` ->
    ``combat_vision.find_panel``) -- so it can be fooled by scenery, and on
    2026-08-05 it was: an orange building on Punchline Place matched, the
    machine's coordinate exit fired 8 reads later, and a fight that never
    happened was reported WON, banking a phantom defeat (FM-68).  Winning back
    the same signal the detector used would be circular, so this asks the FULL
    read instead: a fight that really is a fight shows at least one of a
    grid-bearing red panel, a cog plate, a gag track, the round timer, the
    toon's own laff, the sticky-note total or a battle button, at some point
    in its life.

    A real fight can legitimately end without the bot ever ACTING -- another
    toon lands the killing blow while ours is still choosing -- so "rounds
    fought" is not the test; ``BattleSummary.saw_battle_ui`` is, and it is
    latched across the whole fight rather than judged per frame (an attack
    movie parses nothing at all).  Measured on the FM-68 frames: every one of
    them scores zero of the seven, while the reference ``Waiting for other
    Toons`` box -- the emptiest legitimate battle frame there is, with no panel
    and no grid -- still carries a cog plate and a timer.
    """
    if state is None:
        return False
    if getattr(state, "panel_bbox", None) is not None:
        return True
    if getattr(state, "cogs", None):
        return True
    targets = getattr(state, "target_selection", None)
    if targets is not None and getattr(targets, "present", False):
        return True
    if getattr(state, "tracks", None):
        return True
    if getattr(state, "timer_seconds", None) is not None:
        return True
    if getattr(state, "own_laff", None) is not None:
        return True
    if getattr(state, "total_gags", None) is not None:
        return True
    buttons = getattr(state, "buttons", None)
    if buttons is not None and (
        getattr(buttons, "pass_visible", False)
        or getattr(buttons, "run_visible", False)
        or getattr(buttons, "fire_visible", False)
        or getattr(buttons, "sos_visible", False)
    ):
        return True
    return False


def _default_coords_probe() -> Callable[[object], bool]:
    """Build the authoritative battle-exit probe: F1 coordinate panel readable.

    The F1 coordinate bubble hangs over the toon's head, so a battle usually
    parks it outside the ROI the reader watches and the panel reads empty for
    the whole fight -- measured 2026-07-29 over 3 913 verified in-fight frames,
    the exit rule accepts 0.43% of them and never twice in a row, against 28%
    while the toon is roaming.  It is NOT hidden, though (the older claim in
    this docstring), which is why the exit needs ``exit_coords_reads``
    CONSECUTIVE reads and not one: between rounds the camera can put the toon
    -- and the bubble with it -- straight back into the ROI.  What counts as a
    read is :func:`coordinate_panel_readable`.  Lazy so ``import
    combat_controller`` never drags in the OCR filter stack; one
    CoordinateReader is built and reused per battle.
    """
    from ttbot.mission.street_runtime import CoordinateReader
    reader = CoordinateReader()

    def probe(frame) -> bool:
        try:
            _, result = reader.read(frame)
        except Exception:
            return False
        return coordinate_panel_readable(result)

    return probe


class PhaseTracker:
    """Multi-frame phase agreement: a phase is only trusted after it has
    been seen ``agreement`` times in a row."""

    def __init__(self, agreement: int = 2) -> None:
        self.agreement = max(1, agreement)
        self._last: str | None = None
        self._run = 0
        self.stable: str | None = None

    def update(self, phase: str) -> str | None:
        if phase == self._last:
            self._run += 1
        else:
            self._last = phase
            self._run = 1
        if self._run >= self.agreement:
            self.stable = phase
        return self.stable


@dataclass
class BattleDebugState:
    """Per-tick battle telemetry for the dashboard (published by run_battle).

    A cheap, read-only snapshot the dashboard agent can surface without
    re-reading anything: the latest parsed :class:`BattleState`, where the
    round loop is, what track/level it chose this round, and the state of the
    coordinate-based exit probe.  ``run_battle`` rebuilds one every loop
    iteration and hands it to its ``debug_sink`` (BattleHandler stores the
    latest on ``BattleHandler.debug_state``).  Additive fields only.
    """

    timestamp: float = 0.0
    phase: str = NOT_IN_BATTLE
    round: int = 0                        # rounds acted so far
    chosen_track: int | None = None       # gag track index acted this round
    chosen_slot: int | None = None        # gag column acted this round
    chosen_level: int | None = None       # cog level the round targeted
    coords_readable: bool = False         # F1 panel read this tick?
    coords_consecutive: int = 0           # consecutive readable ticks
    coords_reads_needed: int = 0          # threshold to declare exit
    toon_panels_present: bool = False     # legacy evidence (telemetry only)
    grid_retries: int = 0                 # consecutive unreadable-grid ticks
    # Throw-twice diagnosis (FM-13): why the alternation deviated this round
    # (desired track depleted), and how many times the last gag click had to be
    # re-issued because the phase never left CHOOSING (a click that did not
    # register).  Both surface on the dashboard.  Additive/None-safe.
    fallback_reason: str | None = None
    click_retries: int = 0
    outcome: str = "unknown"
    last_state: BattleState | None = None
    # --- battle UI v2 (additive; all None/0 on a v1 machine).
    # ``roster`` is the live CogRoster, so the dashboard can name and health-bar
    # every cog including the ones already dead; ``chosen_target`` is the roster
    # index this round aimed at, and ``target_buttons`` how many the "WHICH
    # COG?" panel offered when it was last up (0 = not up).
    roster: Optional[CogRoster] = None
    # The SAME list object as ``BattleSummary.roster_events`` -- append-only and
    # published every tick, so the live loop can drain it into the flight
    # recording as cogs turn up rather than waiting for the fight to resolve.
    roster_events: list = field(default_factory=list)
    chosen_target: int | None = None
    target_buttons: int = 0
    identifying: str | None = None        # cog whose info panel is being read
    # Sticky last-known roster: the most recent BattleState that actually
    # parsed a cog roster (non-empty ``cogs``), so the dashboard can keep the
    # detected cog(s) on screen through an attack movie when the current tick's
    # plates (and gag grid) momentarily vanish. ``last_parsed_ts`` is its
    # wall-clock (``time.time()``); the panel derives the staleness cue from
    # ``timestamp - last_parsed_ts``. Live parses on ``last_state`` always take
    # precedence; this is memory, shown dimmed. Additive/None-safe.
    last_parsed: BattleState | None = None
    last_parsed_ts: float = 0.0


@dataclass
class BattleSummary:
    rounds: int = 0
    actions: list[str] = field(default_factory=list)
    outcome: str = "unknown"       # "exited" | "escape" | "max-rounds"
    last_state: BattleState | None = None
    debug: BattleDebugState | None = None
    # --- what the fight COST, for battle_report.report_from_summary.
    # Every gag whose click was CONFIRMED (the phase left CHOOSING), as
    # ``(track index, slot index)``.  Confirmed, not chosen: an unregistered
    # click is re-issued on the same track (FM-13) and must not be billed
    # twice, and a best-guess click that the policy never returned still
    # leaves the bag.
    spent_gags: list[tuple[int, int]] = field(default_factory=list)
    # The last frame whose gag panel was actually legible, plus how many spends
    # had been confirmed when it was captured.  The panel is gone by the time
    # the battle exits, so the freshest possible inventory read is stale by the
    # gags thrown since; the pair is what lets the report subtract exactly
    # those.  Additive/None-safe -- the report tolerates a summary without it.
    last_grid_state: BattleState | None = None
    last_grid_spent: int = 0
    # Did ANY frame of this fight carry a piece of the battle UI?  See
    # ``battle_ui_evidence`` -- False on every frame is the signature of a
    # battle that was never a battle (FM-68), and the caller is not allowed to
    # call that a win.
    saw_battle_ui: bool = False
    # Battle UI v2 only: who was in this fight and which of them died.  None on
    # a v1 machine, and every consumer reads it defensively -- a report built
    # from a v1 summary must come out exactly as it always did.
    roster: Optional[CogRoster] = None
    # One record per cog the fight ever saw, in the order they turned up:
    # ``{"event": "present"|"joined", key, level, name, index, hp, max_hp, at}``.
    # The live loop drains these into the flight recording, which is the only
    # place a mid-fight join stays reconstructible after the run -- the roster
    # itself carries the END state, where a joiner and an opener look the same.
    # Additive and read with ``getattr``, like everything else here.
    roster_events: list = field(default_factory=list)


class BattleMachine:
    """Tick-based battle driver: one capture-analyze-act cycle per ``advance``.

    This is the structural replacement for the old ``run_battle`` while-loop.
    ``BattleHandler.step`` advances one of these ONCE per mission tick and
    returns BUSY until it resolves, so the live loop (and the dashboard) never
    freezes for the whole fight -- the giant-tick bug class (Windows "not
    responding", the frozen Start/Stop button, the FM-12 stale reacquire clock)
    is deleted by construction.  ``run_battle`` (below) is now a thin wrapper
    that spins a machine to completion for the standalone CLI and the
    controller tests.

    ``advance()`` returns :data:`BUSY` or a terminal outcome
    (``exited`` | ``escape`` | ``stalled`` | ``max-rounds``).  Cadence is
    TIME-based, never call-count based: after a cycle the next one is due
    ``tick`` seconds later (via ``time_fn``); an ``advance`` before then is a
    cheap no-op returning BUSY without capturing or clicking.  The per-round
    click-confirm retry deadline is likewise ``time_fn``-based.

    Behaviour is preserved exactly from the old loop: multi-frame phase
    agreement, the coordinate-based exit debounce (``exit_coords_reads`` (8)
    consecutive reads, ~3 s at the default ``tick`` -- 3 was too short, the
    battle camera uncovers the F1 panel for a beat between rounds and the
    fight was declared over mid-fight), the grid-unreadable retry ->
    best-guess (never a silent
    PASS), the sticky ``last_parsed`` roster, ``BattleDebugState`` publishing,
    and the low-timer act-without-agreement override.  New (FM-13): the
    alternation parity is committed to the policy only once the phase leaves
    CHOOSING (the gag actually registered), and a click that leaves the phase
    stuck in CHOOSING is re-issued on the SAME track (logged + recorded).
    """

    BUSY = "BUSY"

    def __init__(
        self,
        capture,
        policy: CombatPolicy | None = None,
        actions: CombatActions | None = None,
        *,
        vision: CombatVision | None = None,
        dry_run: bool = True,
        agreement: int = 2,
        tick: float = 0.4,
        exit_stable_s: float = 4.0,
        act_below_timer: int = 6,
        max_rounds: int = 60,
        max_wait_ticks: int = 150,
        coords_probe: Optional[Callable[[object], bool]] = None,
        exit_coords_reads: int = 8,
        grid_retry_ticks: int = 8,
        debug_sink: Optional[Callable[["BattleDebugState"], None]] = None,
        escape_fn=None,
        log=print,
        time_fn: Optional[Callable[[], float]] = None,
        click_confirm_s: float = 3.0,
        max_click_retries: int = 2,
        battle_ui: str = DEFAULT_BATTLE_UI,
        identify_cogs: bool = True,
        identity_attempts: int = 2,
        identity_timeout_s: float = 1.5,
        identity_min_timer: int = 14,
        identity_budget_s: float = 8.0,
    ) -> None:
        self._capture = capture
        self._policy = policy or SimpleTTCPolicy()
        # v2 reads the target-selection panel on every frame; v1 must not, so
        # that a v1 run is bit-identical to what it always was.  A vision object
        # handed in keeps its own setting -- the caller who built it decided.
        self._battle_ui = str(battle_ui or "v1")
        self._v2 = self._battle_ui == "v2"
        if vision is None:
            vision = CombatVision(detect_targets=self._v2)
        self._vision = vision
        if actions is None:
            frame = capture.get_screenshot()
            fh, fw = frame.shape[:2]
            offset = (getattr(capture, "offset_x", 0),
                      getattr(capture, "offset_y", 0))
            actions = CombatActions(frame_size=(fw, fh), offset=offset,
                                    dry_run=dry_run, log=log)
        self._actions = actions
        self._dry_run = dry_run
        self._tick = tick
        self._exit_stable_s = exit_stable_s
        self._act_below_timer = act_below_timer
        self._max_rounds = max_rounds
        self._max_wait_ticks = max_wait_ticks
        self._coords_probe = coords_probe or _default_coords_probe()
        self._exit_coords_reads = exit_coords_reads
        self._grid_retry_ticks = grid_retry_ticks
        self._debug_sink = debug_sink
        self._escape_fn = escape_fn or _default_escape_pressed
        self._log = log
        self._time_fn = time_fn or time.monotonic
        self._click_confirm_s = click_confirm_s
        self._max_click_retries = max_click_retries

        self.summary = BattleSummary()
        self._tracker = PhaseTracker(agreement)
        self._waiting_for_phase_change = False
        self._idle_ticks = 0
        self._coords_reads = 0
        self._grid_retries = 0
        self._last_gag_action: CombatAction | None = None
        # Sticky last-known roster for the dashboard (see BattleDebugState).
        self._last_parsed_state: BattleState | None = None
        self._last_parsed_ts = 0.0
        # Parity/commit + failed-click retry (throw-twice fix, FM-13).
        self._pending_commit = False
        self._pending_action: CombatAction | None = None
        self._click_deadline: float | None = None
        self._click_retries = 0
        self._fallback_reason: str | None = None
        # Time-based cadence gate + terminal latch.
        self._next_cycle_due: float | None = None
        self._finished = False
        # --- battle UI v2 state.
        self._identify_cogs = bool(identify_cogs) and self._v2
        self._identity_attempts = max(1, int(identity_attempts))
        self._identity_timeout_s = float(identity_timeout_s)
        # Naming cogs is a BONUS and must never cost the round.  Worst case is
        # a plate click that raises nothing: each attempt then costs the
        # timeout, and four cogs x identity_attempts tries would spend most of a
        # ~28 s round doing it.  So once the turn clock is confidently down to
        # identity_min_timer the pass is abandoned for this round and the gag
        # goes out; the cogs are still there next round, and the FIGHT is the
        # thing with a deadline.
        self._identity_min_timer = int(identity_min_timer)
        # A hard wall-clock ceiling on naming cogs, for the WHOLE fight.
        #
        # ``identity_min_timer`` above is the good guard and covers the case
        # that matters, but it can only fire while the round timer is READABLE.
        # With an unreadable clock and an info panel that never opens -- the
        # plate click is the one part of v2 no capture confirms -- each attempt
        # costs ``identity_timeout_s`` and four cogs at two attempts is 12 s of
        # a ~28 s round, unbounded by anything. This bounds it by the only
        # quantity always available.  Live the whole pass costs ~1.6 s for two
        # cogs, so this never fires on a working panel.
        self._identity_budget_s = float(identity_budget_s)
        self._identity_spent_until: float | None = None
        # The cog whose info panel was clicked open on the PREVIOUS cycle; the
        # read happens on the next one, so the game has a tick to draw it and
        # the mission loop is never blocked waiting (the whole reason the fight
        # is a tick machine at all).
        self._identity_pending = None
        self._identity_deadline: float | None = None
        # The roster index the pending gag is aimed at, held from the gag click
        # until the "WHICH COG?" panel comes up on a later tick.  Not clicked
        # inside _execute: the panel does not exist yet when the gag is clicked.
        self._pending_target: int | None = None
        self._target_clicked = False
        self._target_buttons = 0
        if self._v2:
            self.summary.roster = CogRoster()

    @property
    def outcome(self) -> str:
        return self.summary.outcome

    # -- publishing / debug ------------------------------------------------

    def _publish(self, dbg: BattleDebugState) -> None:
        self.summary.debug = dbg
        if self._debug_sink is not None:
            try:
                self._debug_sink(dbg)
            except Exception:       # pragma: no cover - dashboard is best-effort
                pass

    def _debug(self, phase, *, panels: bool = False) -> BattleDebugState:
        last = self._last_gag_action
        return BattleDebugState(
            timestamp=time.time(),
            phase=phase,
            round=self.summary.rounds,
            chosen_track=last.track if last else None,
            chosen_slot=last.slot if last else None,
            coords_readable=self._coords_reads > 0,
            coords_consecutive=self._coords_reads,
            coords_reads_needed=self._exit_coords_reads,
            toon_panels_present=panels,
            grid_retries=self._grid_retries,
            fallback_reason=self._fallback_reason,
            click_retries=self._click_retries,
            outcome=self.summary.outcome,
            last_state=self.summary.last_state,
            last_parsed=self._last_parsed_state,
            last_parsed_ts=self._last_parsed_ts,
            roster=self.summary.roster,
            roster_events=self.summary.roster_events,
            chosen_target=last.target if last else None,
            target_buttons=self._target_buttons,
            identifying=(self._identity_pending.describe()
                         if self._identity_pending is not None else None),
        )

    def _maybe_commit(self) -> None:
        # The pending gag's click registered, so it has actually left the bag:
        # bill it here and nowhere else (see BattleSummary.spent_gags).
        action = self._pending_action
        if (
            action is not None
            and getattr(action, "kind", None) == "gag"
            and action.track is not None
            and action.slot is not None
        ):
            self.summary.spent_gags.append((int(action.track), int(action.slot)))
        commit = getattr(self._policy, "commit", None)
        if callable(commit):
            commit()

    # -- the per-tick engine ----------------------------------------------

    def advance(self) -> str:
        """Do at most one capture-analyze-act cycle; BUSY or a terminal outcome."""
        if self._finished:
            return self.summary.outcome
        now = self._time_fn()
        if self._next_cycle_due is not None and now < self._next_cycle_due:
            # Not yet due: a cheap no-op tick (no capture, no click) so the
            # caller's loop stays responsive without acting faster than ``tick``.
            return self.BUSY
        result = self._cycle()
        self._next_cycle_due = self._time_fn() + self._tick
        if result != self.BUSY:
            self._finished = True
        return result

    def _cycle(self) -> str:
        if self._escape_fn():
            self._log("combat: escape pressed, stopping")
            self.summary.outcome = "escape"
            self._publish(self._debug(NOT_IN_BATTLE))
            self._close_roster("escape")
            return "escape"

        frame = self._capture.get_screenshot()
        state = self._vision.analyze(frame)
        # v2: follow the cogs across the rounds, and hand the POLICY the names
        # the roster remembers rather than only the ones this frame re-read.
        #
        # Not while an info panel is open, though: it is drawn over the top
        # right, which is where a fourth cog's plate sits, so a roster read
        # underneath it can lose a cog that is perfectly alive -- and two of
        # those in a row is a defeat this would bank for nothing.
        roster = self.summary.roster
        if roster is not None:
            # A cog plate is NOT on its own evidence of a battle: read_cogs
            # false-positives a roster on ~8% of ordinary street frames (the
            # measurement in FM-68's fix), and a roster fed those would tally
            # defeats for scenery.  So the frame has to carry battle UI the
            # plates are not part of -- the gag panel, the "waiting for other
            # Toons" box that replaces it, or the target panel.  Nothing real is
            # lost: those cover every frame on which the plates are legible,
            # since an attack movie takes them off screen anyway.
            # A GAG GRID, not merely a red rectangle.  FM-68's orange facade
            # matched find_panel, and read_grid returns its seven TrackStates
            # for any bbox you hand it, so "the panel bbox is set" is geometry
            # rather than evidence -- but a track only reads UNLOCKED off real
            # occupancy plus a real XP bar, which a wall does not have.  Sticky
            # across the whole fight, so one good frame out of the many a fight
            # gives is enough, and a fight whose grid never parses at all is
            # exactly the one that must not bank a roster.
            tracks = getattr(state, "tracks", None) or ()
            turn = (getattr(state, "waiting_for_toons", False)
                    or (state.panel_bbox is not None
                        and any(getattr(t, "unlocked", False) for t in tracks)))
            targets = getattr(state, "target_selection", None)
            in_battle = (turn or state.panel_bbox is not None
                         or (targets is not None and targets.present))
            if turn:
                # Our toon was offered a turn, which is what tells a real fight
                # from the runner re-entering a finished one.  See CogRoster.
                roster.fought = True
            if in_battle and self._identity_pending is None and state.cogs:
                roster.observe(state.cogs, frame_width=frame.shape[1])
                self._note_new_cogs(roster)
                state.cogs = annotate_roster(state.cogs, roster)
        self.summary.last_state = state
        # Latched, never per-frame: an attack movie parses nothing, and the
        # question this answers is "was there ever a battle here at all"
        # (FM-68), not "is the panel up this tick".
        if not self.summary.saw_battle_ui and battle_ui_evidence(state):
            self.summary.saw_battle_ui = True
        # Remember the most recent tick that actually read a cog roster; the
        # dashboard shows it (dimmed) while the current tick has none (attack
        # movie). Live parses always win -- this is only fallback memory.
        if state.cogs:
            self._last_parsed_state = state
            self._last_parsed_ts = time.time()
        # Same idea for the gag panel, kept separately because the two do not
        # always parse on the same frame: this is the inventory the battle
        # report reads back, and it is only readable while the panel is up.
        # NOT simply the freshest legible frame -- a grid that read SHORT is a
        # plausible-looking wrong bag, so a frame the sticky-note total
        # corroborated is only replaced by another corroborated one
        # (``battle_report.better_snapshot``).  Whatever staleness that costs is
        # the staleness ``spent_gags`` was built to repair.
        if battle_report.better_snapshot(self.summary.last_grid_state, state):
            self.summary.last_grid_state = state
            self.summary.last_grid_spent = len(self.summary.spent_gags)
        stable = self._tracker.update(state.phase)

        # --- the pending gag's click registered?  Resolve it BEFORE the exit
        # test below, which RETURNS: a fight that ends on the tick the movie
        # starts would otherwise leave the killing blow unbilled, and the report
        # would publish a bag one gag fuller than the toon is carrying.  Billing
        # is still "the phase left CHOOSING and nowhere else" -- this only moves
        # the question above a branch that can skip it.
        # ``DECIDING_PHASES``, not CHOOSING alone: in v2 a single-target gag is
        # followed by the "WHICH COG?" panel, and BACK on that panel puts the
        # gag back in the bag -- so a commit on the CHOOSING -> CHOOSING_TARGET
        # edge would bill a gag that may never be spent, and would advance the
        # throw/squirt parity for a round that never happened (FM-13's shape,
        # one step later).  v1 never sees CHOOSING_TARGET, so nothing changes
        # for it.
        if state.phase not in DECIDING_PHASES and self._pending_commit:
            self._maybe_commit()
            self._pending_commit = False
            self._pending_action = None
            self._pending_target = None
            self._target_clicked = False

        # --- battle exit: F1 coordinate panel readable again (authoritative).
        coords_ok = bool(self._coords_probe(frame))
        self._coords_reads = self._coords_reads + 1 if coords_ok else 0
        # Legacy no-evidence signal kept for the debug snapshot only.
        panels = toon_panels_present(frame)

        dbg = self._debug(state.phase, panels=panels)
        self._publish(dbg)

        if self._coords_reads >= self._exit_coords_reads:
            self.summary.outcome = "exited"
            self._log(f"combat: battle over after {self.summary.rounds} "
                      f"round(s) (coordinates readable x{self._coords_reads})")
            dbg.outcome = "exited"
            self._close_roster("exited")
            return "exited"

        # --- v2: the "WHICH COG?" panel.  The gag is chosen but not yet spent;
        # the round is finished by naming a cog on this panel.
        if state.phase == CHOOSING_TARGET:
            self._target_step(state, dbg)
            self._idle_ticks += 1
            if self._idle_ticks > self._max_wait_ticks:
                self._log("combat: no phase progress, giving up")
                self.summary.outcome = "stalled"
                self._close_roster("stalled")
                return "stalled"
            return self.BUSY

        # --- act?
        timer_urgent = (
            state.phase == CHOOSING
            and state.timer_seconds is not None
            and state.timer_confidence >= 0.6
            and state.timer_seconds <= self._act_below_timer)
        if state.phase == CHOOSING and (stable == CHOOSING or timer_urgent):
            if not self._waiting_for_phase_change:
                # v2: name the cogs BEFORE spending a gag on them.  A round the
                # identity pass consumes is not a round lost -- the panel stays
                # up and the timer is ~28 s, where two ticks per cog is under
                # four seconds for a full battle -- and it is the only moment
                # the fight can still be abandoned over WHO is in it.
                if self._identity_step(frame, state, dbg):
                    self._idle_ticks += 1
                    return self.BUSY
                terminal = self._choose_and_act(state, stable, timer_urgent, dbg)
                if terminal is not None:
                    return terminal
            else:
                # Still CHOOSING after a click: if the gag never registered
                # (phase never left CHOOSING within click_confirm_s), re-issue
                # the SAME track -- the parity has NOT advanced, so this cannot
                # skip to the other track (FM-13).
                self._maybe_retry_click(dbg)
        elif state.phase not in DECIDING_PHASES:
            # The gag movie played (phase left CHOOSING) -> the click DID
            # register.  The commit itself happened above, before the exit
            # branch could return past it; what is left is the round bookkeeping.
            self._waiting_for_phase_change = False
            self._grid_retries = 0

        self._idle_ticks += 1
        if self._idle_ticks > self._max_wait_ticks:
            self._log("combat: no phase progress, giving up")
            self.summary.outcome = "stalled"
            self._close_roster("stalled")
            return "stalled"
        return self.BUSY

    # -- battle UI v2 ------------------------------------------------------

    def _note_new_cogs(self, roster) -> None:
        """Say out loud which cogs turned up, and record them for telemetry.

        A JOIN is the interesting one: it is the only thing besides a death that
        renumbers the roster, so when something downstream looks wrong it is the
        first thing to check -- and the aim held onto its cog through it (or did
        not), which is a claim worth being able to read back off a log.  The
        opening roster is logged too, because "who am I fighting" is the other
        question a watched run wants answered without a screenshot.
        """
        for cog in roster.drain_new():
            self.summary.roster_events.append({
                "event": "joined" if cog.joined else "present",
                "key": cog.key,
                "level": cog.level,
                "name": cog.name,
                "index": cog.index,
                "hp": cog.hp,
                "max_hp": cog.max_hp,
                "at": time.time(),
            })
            if cog.joined:
                where = "" if cog.index is None else f" at roster slot {cog.index}"
                self._log(f"combat: a cog JOINED the fight{where} -- "
                          f"{cog.describe()} (roster is now "
                          f"{', '.join(c.describe() for c in roster.alive)})")
            else:
                self._log(f"combat: fighting {cog.describe()}")

    def _close_roster(self, outcome: str) -> None:
        """Log what the v2 roster saw die.  It does NOT finish the roster.

        Finishing is ``battle_report.report_from_summary``'s job and deliberately
        not this one: closing a fight as WON means banking its survivors as
        defeats (the killing blow's movie hides the plates, so the last cog is
        never observed to vanish), and a successful RUN reports ``exited``
        exactly like a win.  Only the caller knows ``ran_away``.  What is logged
        here is therefore just the cogs that were SEEN to disappear.
        """
        roster = self.summary.roster
        if roster is not None and roster.defeated:
            self._log("combat: cogs down this fight -- " + ", ".join(
                c.describe() for c in roster.defeated))

    def _identity_step(self, frame, state, dbg) -> bool:
        """Name one cog off the top-right info panel.  True = tick consumed.

        Two ticks per cog and never a blocking wait: click the plate on one
        cycle, read (and dismiss) the panel on the next, so the mission loop
        keeps running at 30 fps through it.  The panel reader itself
        (``read_cog_info_panel``) is TTR-verified and has been since 2026-07-24;
        what never existed was anything to open it with, and what opens it is
        the plate click that ``click_cog_face`` has always guessed at.  So the
        FIRST failure this expects is the click not raising a panel at all --
        hence ``identity_attempts``, after which the cog is left unnamed and the
        fight proceeds.  A name is a bonus (it is what lets a cog hunt reject
        the wrong cog, FM-20); nothing here may cost the fight.
        """
        if not self._identify_cogs:
            return False
        roster = self.summary.roster
        if roster is None:
            return False
        from ttbot.combat.combat_vision import read_cog_info_panel

        pending = self._identity_pending
        # The fight-long ceiling, armed on the first identity tick.  Unlike the
        # round-timer guard below it needs nothing read off the screen, so it is
        # what bounds a fight whose clock will not parse.
        now = self._time_fn()
        if self._identity_spent_until is None:
            self._identity_spent_until = now + self._identity_budget_s
        out_of_budget = now >= self._identity_spent_until
        # Out of time: drop whatever is in flight and throw the gag.  Checked
        # with a pending read too, since that is the expensive branch -- it is
        # the one that waits out identity_timeout_s per attempt.
        timer = getattr(state, "timer_seconds", None)
        if out_of_budget or (
                timer is not None
                and float(getattr(state, "timer_confidence", 0.0) or 0.0) >= 0.6
                and int(timer) <= self._identity_min_timer):
            if pending is not None:
                roster.note_identity(pending, name=None)
                self._identity_pending = None
                self._identity_deadline = None
                why = ("the identity budget is spent" if out_of_budget
                       else f"{timer}s left on the round")
                self._log(f"combat: {why} -- dropping the identity read and "
                          "throwing the gag")
            return False
        if pending is not None:
            panel = read_cog_info_panel(frame, self._vision)
            if getattr(panel, "present", False):
                roster.note_identity(
                    pending, name=panel.name, department=panel.department,
                    confidence=getattr(panel, "name_confidence", 0.0))
                self._log(f"combat: cog {pending.key} is "
                          f"{panel.name or 'unnamed'}"
                          + (f" ({panel.department})" if panel.department else ""))
                self._actions.click_info_close(
                    getattr(panel, "close_button", None))
                self._identity_pending = None
                self._identity_deadline = None
                return True
            if (self._identity_deadline is not None
                    and self._time_fn() < self._identity_deadline):
                return True                     # give the panel another tick
            # No panel.  Count the attempt so an unclickable plate is tried a
            # bounded number of times and then let alone, and close nothing --
            # there is nothing open to close.
            roster.note_identity(pending, name=None)
            self._log(f"combat: no info panel for cog {pending.key} "
                      f"(attempt {pending.identity_attempts})")
            self._identity_pending = None
            self._identity_deadline = None
            return True

        for cog in roster.alive:
            if cog.identified or cog.identity_attempts >= self._identity_attempts:
                continue
            plate = None
            if cog.index is not None and 0 <= cog.index < len(state.cogs):
                plate = state.cogs[cog.index].plate_bbox
            if plate is None:
                roster.note_identity(cog, name=None)
                continue
            self._actions.click_cog_face(plate)
            self._identity_pending = cog
            self._identity_deadline = self._time_fn() + self._identity_timeout_s
            dbg.identifying = cog.describe()
            return True
        return False

    def _target_step(self, state, dbg) -> None:
        """Answer the "WHICH COG?" panel for the gag already picked."""
        selection = getattr(state, "target_selection", None)
        self._target_buttons = getattr(selection, "count", 0)
        dbg.target_buttons = self._target_buttons
        if self._target_clicked:
            return                              # clicked; waiting for the movie
        pending = self._pending_commit and self._pending_action is not None
        if not pending:
            # The panel is up and no gag of ours is waiting on it -- a stray
            # click, or a fight resumed mid-round after an unconfirmed exit.
            # BACK returns to the grid; waiting would spend the round.
            if self._actions.click_target_back(selection):
                self._log("combat: target panel up with no pending gag -- BACK")
            return
        target = self._pending_target
        if target is None:
            # A gag IS waiting, but the policy asked for no target -- either one
            # cog (nothing to choose between) or a GROUP gag, which hits the
            # whole roster so the game should not have asked at all.
            #
            # Picking a cog, NOT clicking BACK.  BACK puts the gag back in the
            # bag and loses the round, and the gag is already committed by the
            # time this panel exists; any live cog spends it usefully.  Reaching
            # here at all means combat_policy.needs_cog_target disagreed with the
            # game about this gag, so it is logged as the finding it is.
            action = self._pending_action
            self._log(
                "combat: the target panel came up for "
                f"{getattr(action, 'describe', lambda: 'a gag')()}, which was "
                "chosen as needing no target -- aiming at cog 0 rather than "
                "cancelling the round (combat_policy.needs_cog_target is wrong "
                "about this gag)")
            target = 0
        count = self._target_buttons
        if count and target >= count:
            # The cog this round aimed at died before the panel came up (another
            # toon's gag, or a trap), so its button is gone.  Any live cog is a
            # better answer than losing the round to the timer.
            self._log(f"combat: cog {target} is gone from the target panel "
                      f"({count} left) -- aiming at cog {count - 1}")
            target = count - 1
        if self._actions.click_target_button(selection, target):
            self._target_clicked = True
            dbg.chosen_target = target

    def _choose_and_act(self, state, stable, timer_urgent, dbg) -> Optional[str]:
        """Choose + click one action; return a terminal outcome or None."""
        if timer_urgent and stable != CHOOSING:
            self._log(f"combat: timer at {state.timer_seconds}s -- acting "
                      "without full phase agreement")
        self._actions.set_panel_bbox(state.panel_bbox)
        action = self._policy.choose(state)
        committed = True
        if getattr(action, "kind", None) == "retry":
            # The gag grid could not be read this round.  Retry the read across
            # a few ticks rather than silently passing.
            self._grid_retries += 1
            if self._grid_retries < self._grid_retry_ticks:
                if self._grid_retries == 1:
                    self._log("combat: gag grid unreadable -- retrying the read")
                committed = False       # re-read next tick
            else:
                action = _best_guess(self._last_gag_action, state, self._log)
                self._log("combat: gag grid still unreadable after "
                          f"{self._grid_retries} ticks -- acting on best "
                          f"guess: {action.describe()}")
                self._grid_retries = 0
        else:
            self._grid_retries = 0

        if not committed:
            return None

        cog_level = state.cogs[0].level if state.cogs else None
        self._fallback_reason = getattr(action, "fallback_reason", None)
        if self._fallback_reason:
            self._log(f"combat: {self._fallback_reason}")
        self._log(f"combat: round {self.summary.rounds + 1}: "
                  f"{action.describe()}")
        _execute(action, state, self._actions, self._capture, self._vision,
                 defer_target=self._v2)
        if getattr(action, "kind", None) == "gag":
            self._last_gag_action = action
            # Defer the parity advance until the phase actually leaves CHOOSING;
            # arm the click-confirm retry in case the click did not register.
            self._pending_commit = True
            self._pending_action = action
            self._click_retries = 0
            self._click_deadline = self._time_fn() + self._click_confirm_s
            # v2: the target panel does not exist yet -- it comes up a tick or
            # two after the gag click -- so the cog is named there (_target_step)
            # rather than here.  v1 keeps clicking its unverified plate guess
            # inside _execute, so nothing about it changes.
            if self._v2:
                self._pending_target = action.target
                self._target_clicked = False
        self.summary.rounds += 1
        self.summary.actions.append(action.describe())
        dbg.chosen_track = action.track
        dbg.chosen_slot = action.slot
        dbg.chosen_level = cog_level
        dbg.round = self.summary.rounds
        dbg.fallback_reason = self._fallback_reason
        self._waiting_for_phase_change = True
        self._idle_ticks = 0
        if self.summary.rounds >= self._max_rounds:
            self.summary.outcome = "max-rounds"
            self._close_roster("max-rounds")
            return "max-rounds"
        return None

    def _round_clock_running(self) -> bool:
        """Is the round timer still confidently counting down?

        In a MULTI-TOON battle the gag panel stays up after your pick while the
        other toons choose -- seconds of perfectly normal CHOOSING that the
        3 s click-confirm deadline used to read as "my click failed", so it
        re-clicked and cancelled a good pick.  A running clock means waiting is
        the correct thing to do; only an expired/unreadable one makes a genuine
        lost click (FM-13) indistinguishable from patience, and then the retry
        still fires.
        """
        state = self.summary.last_state
        if state is None or state.timer_seconds is None:
            return False
        return (state.timer_confidence >= 0.6
                and state.timer_seconds > self._act_below_timer)

    def _maybe_retry_click(self, dbg) -> None:
        if not (self._pending_commit and self._pending_action is not None):
            return
        if self._click_deadline is None or self._time_fn() < self._click_deadline:
            return
        if self._round_clock_running():
            return
        if self._click_retries >= self._max_click_retries:
            if self._click_retries == self._max_click_retries:
                self._click_retries += 1        # log this once, not per tick
                self._log(
                    "combat: gag click still unconfirmed after "
                    f"{self._max_click_retries} retries -- waiting for the "
                    "phase to change (max_wait_ticks will end the fight)"
                )
            return
        self._click_retries += 1
        self._log("combat: gag click did not register (phase still CHOOSING) "
                  f"-- retrying same track {self._pending_action.describe()} "
                  f"(retry {self._click_retries})")
        _execute(self._pending_action, self.summary.last_state or BattleState(),
                 self._actions, self._capture, self._vision)
        self._click_deadline = self._time_fn() + self._click_confirm_s
        dbg.click_retries = self._click_retries


def run_battle(
    capture,
    policy: CombatPolicy | None = None,
    actions: CombatActions | None = None,
    *,
    vision: CombatVision | None = None,
    dry_run: bool = True,
    agreement: int = 2,
    tick: float = 0.4,
    exit_stable_s: float = 4.0,
    act_below_timer: int = 6,
    max_rounds: int = 60,
    max_wait_ticks: int = 150,
    coords_probe: Optional[Callable[[object], bool]] = None,
    exit_coords_reads: int = 8,
    grid_retry_ticks: int = 8,
    debug_sink: Optional[Callable[["BattleDebugState"], None]] = None,
    escape_fn=None,
    log=print,
    sleep_fn=None,
    time_fn=None,
    click_confirm_s: float = 3.0,
    max_click_retries: int = 2,
    battle_ui: str = DEFAULT_BATTLE_UI,
    identify_cogs: bool = True,
) -> BattleSummary:
    """Drive a :class:`BattleMachine` to completion (compatibility wrapper).

    ``BattleHandler`` advances the machine itself, one cycle per mission tick,
    so the live loop never blocks for the whole fight.  This wrapper keeps the
    old blocking call for the standalone CLI and the controller tests: it spins
    the machine and sleeps ``tick`` between cycles.  Every parameter is
    forwarded unchanged; see :class:`BattleMachine` for the battle-exit rule and
    the round loop.
    """
    sleep_fn = sleep_fn or time.sleep
    machine = BattleMachine(
        capture, policy, actions, vision=vision, dry_run=dry_run,
        agreement=agreement, tick=tick, exit_stable_s=exit_stable_s,
        act_below_timer=act_below_timer, max_rounds=max_rounds,
        max_wait_ticks=max_wait_ticks, coords_probe=coords_probe,
        exit_coords_reads=exit_coords_reads, grid_retry_ticks=grid_retry_ticks,
        debug_sink=debug_sink, escape_fn=escape_fn, log=log, time_fn=time_fn,
        click_confirm_s=click_confirm_s, max_click_retries=max_click_retries,
        battle_ui=battle_ui, identify_cogs=identify_cogs)
    while True:
        outcome = machine.advance()
        if outcome != BattleMachine.BUSY:
            return machine.summary
        if tick > 0:
            sleep_fn(tick)


def _best_guess(last_gag_action: CombatAction | None, state: BattleState,
                log) -> CombatAction:
    """A non-PASS action for an unreadable gag grid.

    Prefers replaying the last gag position that DID click (still stocked a
    moment ago); otherwise blindly targets the lowest THROW column, which is
    stocked from the very first street cog.  Never a silent PASS.
    """
    if last_gag_action is not None:
        return last_gag_action
    return CombatAction(kind="gag", track=THROW, slot=0, target=None)


def _execute(action: CombatAction, state: BattleState,
             actions: CombatActions, capture=None, vision=None,
             *, defer_target: bool = False) -> None:
    """Perform one decided action.

    ``defer_target`` is battle UI v2: the "WHICH COG?" panel does not exist at
    the moment the gag is clicked -- it is the game's RESPONSE to that click --
    so the target is answered by ``BattleMachine._target_step`` a tick or two
    later, off a panel that was actually detected.  v1 keeps the old immediate,
    unverified plate click.
    """
    if action.kind == "gag":
        actions.click_gag(action.track, action.slot)
        if action.target is not None and not defer_target:
            # UNVERIFIED target-selection UI -- see combat_actions
            plate = None
            if 0 <= action.target < len(state.cogs):
                plate = state.cogs[action.target].plate_bbox
            actions.click_cog_target(action.target, plate)
    elif action.kind == "pass":
        actions.click_pass()
    elif action.kind == "run":
        # RUN -> confirmation dialog -> OK.  Verify the dialog appeared with
        # combat_vision.detect_run_confirmation when a capture is available.
        detect = grab = None
        if capture is not None and hasattr(capture, "get_screenshot"):
            from ttbot.combat.combat_vision import detect_run_confirmation
            detect, grab = detect_run_confirmation, capture.get_screenshot
        actions.run_away(detect=detect, grab=grab)
    else:
        raise ValueError(f"unknown action kind {action.kind!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the combat loop")
    ap.add_argument("--live", action="store_true",
                    help="actually click (default is dry-run logging)")
    ap.add_argument("--window", default="Toontown Rewritten")
    args = ap.parse_args()
    from ttbot.capture.dxcam_capture import DXCamCapture
    capture = DXCamCapture(args.window)
    summary = run_battle(capture, SimpleTTCPolicy(),
                         dry_run=not args.live)
    print(f"outcome={summary.outcome} rounds={summary.rounds}")
    for a in summary.actions:
        print(" ", a)


if __name__ == "__main__":
    main()
