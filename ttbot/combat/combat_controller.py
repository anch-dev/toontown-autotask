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
    BattleState, CombatVision, CHOOSING, IN_BATTLE_WAITING, NOT_IN_BATTLE,
    toon_panels_present,
)
from ttbot.combat.combat_actions import CombatActions
from ttbot.combat.combat_policy import CombatAction, CombatPolicy, SimpleTTCPolicy, THROW
from ttbot.combat import battle_report
def _default_escape_pressed() -> bool:
    from ttbot.mission.street_runtime import escape_pressed      # lazy: pulls in win32
    return escape_pressed()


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
    ) -> None:
        self._capture = capture
        self._policy = policy or SimpleTTCPolicy()
        self._vision = vision or CombatVision()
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
            return "escape"

        frame = self._capture.get_screenshot()
        state = self._vision.analyze(frame)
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
        if state.phase != CHOOSING and self._pending_commit:
            self._maybe_commit()
            self._pending_commit = False
            self._pending_action = None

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
            return "exited"

        # --- act?
        timer_urgent = (
            state.phase == CHOOSING
            and state.timer_seconds is not None
            and state.timer_confidence >= 0.6
            and state.timer_seconds <= self._act_below_timer)
        if state.phase == CHOOSING and (stable == CHOOSING or timer_urgent):
            if not self._waiting_for_phase_change:
                terminal = self._choose_and_act(state, stable, timer_urgent, dbg)
                if terminal is not None:
                    return terminal
            else:
                # Still CHOOSING after a click: if the gag never registered
                # (phase never left CHOOSING within click_confirm_s), re-issue
                # the SAME track -- the parity has NOT advanced, so this cannot
                # skip to the other track (FM-13).
                self._maybe_retry_click(dbg)
        elif state.phase != CHOOSING:
            # The gag movie played (phase left CHOOSING) -> the click DID
            # register.  The commit itself happened above, before the exit
            # branch could return past it; what is left is the round bookkeeping.
            self._waiting_for_phase_change = False
            self._grid_retries = 0

        self._idle_ticks += 1
        if self._idle_ticks > self._max_wait_ticks:
            self._log("combat: no phase progress, giving up")
            self.summary.outcome = "stalled"
            return "stalled"
        return self.BUSY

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
        _execute(action, state, self._actions, self._capture, self._vision)
        if getattr(action, "kind", None) == "gag":
            self._last_gag_action = action
            # Defer the parity advance until the phase actually leaves CHOOSING;
            # arm the click-confirm retry in case the click did not register.
            self._pending_commit = True
            self._pending_action = action
            self._click_retries = 0
            self._click_deadline = self._time_fn() + self._click_confirm_s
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
        click_confirm_s=click_confirm_s, max_click_retries=max_click_retries)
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
             actions: CombatActions, capture=None, vision=None) -> None:
    if action.kind == "gag":
        actions.click_gag(action.track, action.slot)
        if action.target is not None:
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
