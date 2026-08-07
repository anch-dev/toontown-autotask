"""Battle recovery: detector + handler for the BATTLE FSM state.

While DRIVING a street the toon sometimes physically bumps a cog.  Unlike a
tunnel/door teleport, a battle does NOT blank the screen: the camera swings
in and the red gag panel + cog status plates appear.  The bot must notice
this, stop driving, fight the battle through the existing combat stack, then
either resume the leg (won in place) or bail out (multi-cog run-away).

Two pieces, both wave-2 seam registrations (see INTEGRATION.md):

  * :class:`BattleEnteredDetector` -- an ``AnomalyDetector``.  It fires
    ``BATTLE_ENTERED`` when battle UI is on screen while the runner is
    DRIVING.  ``combat_vision.analyze`` is ~1 s/frame, so this detector does
    NOT run it per tick.  Instead it uses a *conjunction entry gate*: the
    red gag panel must be present (``find_panel``, a cheap HSV prefilter)
    AND ``read_cogs`` must verify a plate with a parsed "Level N" -- the
    plate check only runs on panel-positive frames, so glyph matching almost
    never runs on street frames.  Presence-only signals are NOT enough:
    measured on 4,715 recorded street/playground frames, health-bar presence
    alone false-fired on 50-75% of frames (greenery/signs), while this
    conjunction fired on zero and passed every real recorded battle for 30+
    consecutive checks.  The gate runs at most once per ``check_interval_s``
    and must read positive on two consecutive checks before firing.
    Entry is therefore detected at the battle's first CHOOSING phase (the
    panel does not exist during the entry camera swing -- a few seconds of
    latency, harmless since the toon is already locked in the battle).

  * :class:`BattleHandler` -- the ``StateHandler`` the runner delegates
    BATTLE to.  On ``enter`` the runner has already released all movement
    keys (the entry tick sets ``release_keys=True``), and every result this
    handler returns keeps keys released and emits no steering command, so
    the toon never moves during a fight.  ``step`` is TICK-based: it advances a
    :class:`combat_controller.BattleMachine` (``ThrowSquirtPolicy``) by ONE
    capture-analyze-act cycle and returns BUSY until the fight resolves, so the
    mission loop keeps ticking (and the dashboard keeps rendering) between
    cycles instead of freezing for the whole fight.  Total wall-clock time is
    capped at ``battle_timeout_s`` via an injected deadline escape.  Outcomes:

      won in place  run_battle reports ``exited`` and the policy never chose
                    RUN -> ``HandlerResult.done()``.  The runner then
                    re-enters ACQUIRING and replans the current leg (exactly
                    like door recovery's resume; the BATTLE ``done()`` branch
                    of ``MissionRunner._apply_handler_result`` is the shared
                    non-RESET path -> replan + ACQUIRING).

      no battle     ``exited`` again, but no frame of the whole "fight" ever
                    carried a piece of the battle UI
                    (``combat_controller.battle_ui_evidence``): the driving
                    path's cheap red-blob signal was fooled by scenery.  Same
                    ``done()`` exit -- but NOTHING is published, so no phantom
                    defeat is banked (FM-68).

      ran away      ``ThrowSquirtPolicy`` returns RUN for a 2+ cog battle;
                    ``run_battle`` / ``run_away`` clicks RUN -> confirm -> OK,
                    which teleports the toon ALL THE WAY back to the
                    playground.  Resuming the street leg from there is wrong,
                    so this returns ``HandlerResult.escalate(...)``.  The
                    escalation chain is BATTLE(escalate) -> RESET
                    (BookResetHandler, if watchdogs registered it, else the
                    StopHandler stub) -> IDLE with controls off.  A book
                    reset attempted from the playground is harmless: the
                    "Back to Playground" button just re-confirms the current
                    playground (or is a no-op), so the chain lands safely in
                    IDLE either way.

      timeout /     run_battle stalls, hits max-rounds, is escape-interrupted,
      unrecognized  or the dry-run never progresses -> ``escalate(...)``.  In
                    dry-run (``--battle-live`` off, or the global
                    ``--dry-run``) no gag buttons are clicked, so the battle
                    never advances and run_battle times out -> escalate;
                    the handler still logs the fight it WOULD have run.

Won-vs-ran is distinguished by a thin policy wrapper
(:class:`_RunTrackingPolicy`) that records whether the wrapped policy ever
chose a RUN action -- no edits to the combat modules.

What crosses back
-----------------
Every resolved fight publishes a :class:`battle_report.BattleReport` on
``last_battle_report`` (and bumps ``battles_resolved``, the once-per-fight edge
callers watch) beside the human ``last_battle_summary`` the dashboard shows.
The report carries what was fought (the last parsed cog roster's levels) and
what it cost (the gag bag, decremented by the gags actually spent).  This
handler REPORTS and never judges: it stays task-agnostic -- and stdlib-only at
import -- while ``TaskExecutor`` asks ``battle_report.hunt_verdict`` whether the
fight counts toward its hunt and the live loop feeds the stock back into the
survey the START preflight gates on.

Coverage gap: a sad toon (laff hitting 0 mid-battle auto-teleports to the
playground) has no reference capture; it is treated as a timeout/unrecognized
outcome and escalates, which is safe.

Imports stay light: only stdlib + ``mission_contracts`` at module load.  The
combat stack (``combat_controller`` / ``combat_policy`` / ``combat_actions``,
which pull cv2/PIL) and the escape hook are imported lazily inside the
methods, so ``import battle_handler`` never drags in the combat vision stack
and the detector's cheap gate is fully injectable for game-free tests.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

from ttbot.mission.mission_contracts import (
    DRIVING,
    AnomalyEvent,
    AnomalyKind,
    BaseStateHandler,
    HandlerResult,
    TickSnapshot,
)


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class BattleEnteredDetector:
    """Fire ``BATTLE_ENTERED`` when battle UI shows up while driving.

    Satisfies the :class:`~mission_contracts.AnomalyDetector` protocol.  The
    runner polls it once per DRIVING tick; to stay cheap it only actually
    inspects the frame at most once every ``check_interval_s`` seconds, and it
    requires ``confirm_positives`` consecutive positive gate reads before
    firing (so a camera pan or a one-frame red/green blob cannot trip it).

    The gate signal (``gate``) is ``frame -> bool`` and defaults to a
    CONJUNCTION: the red gag panel must be present (``find_panel``, a cheap
    HSV prefilter) AND ``read_cogs`` must find a plate with a parsed
    "Level N" (only computed when the panel prefilter passes, so the
    template matching almost never runs on street frames).  Measured on
    4,715 recorded street/playground frames (2026-07-24): the previous
    presence-only gate (panel OR health bars) false-fired on 50-75% of
    frames -- playground greenery and location signs match the health-bar
    HSV mask, which live-froze the loop inside run_battle.  The conjunction
    fired on ZERO non-battle frames while every real recorded battle passed
    it for 30+ consecutive checks.  It is injectable so tests can supply a
    call-counting fake with no game or GPU.

    One fire per episode: after firing it stays quiet until the gate reads
    negative again (battle over) or the runner leaves DRIVING, either of
    which re-arms it for the next battle.
    """

    def __init__(
        self,
        *,
        check_interval_s: float = 0.5,
        confirm_positives: int = 2,
        gate: Optional[Callable[[Any], bool]] = None,
    ) -> None:
        self.check_interval_s = check_interval_s
        self.confirm_positives = max(1, confirm_positives)
        self._gate = gate
        self._vision: Any = None      # lazy CombatVision for the real gate
        self._last_check: Optional[float] = None
        self._consecutive = 0
        self._fired = False

    def _battle_ui_present(self, frame: Any) -> bool:
        if self._gate is not None:
            return bool(self._gate(frame))
        # Lazy: combat_vision pulls cv2/PIL (no torch), so keep it off the
        # module import path.  find_panel is the cheap HSV prefilter; the
        # read_cogs plate verification (glyph matching, ~30-150 ms) only
        # runs on panel-positive frames (~5% of street frames), and a plate
        # only counts with a parsed "Level N" -- bare coloured bars are
        # scenery (see the measurement note in the class docstring).
        from ttbot.combat.combat_vision import CombatVision, find_panel, read_cogs
        if find_panel(frame) is None:
            return False
        vision = self._vision
        if vision is None:
            vision = self._vision = CombatVision()
        cogs = read_cogs(frame, vision.suit_reader, vision.ui_reader)
        return any(cog.level is not None for cog in cogs)

    def _rearm(self) -> None:
        self._consecutive = 0
        self._fired = False
        self._last_check = None

    def check(self, snapshot: TickSnapshot) -> Optional[AnomalyEvent]:
        # Never fires outside DRIVING; leaving DRIVING ends the episode.
        if snapshot.state != DRIVING:
            self._rearm()
            return None
        if snapshot.frame is None:
            return None
        now = snapshot.now
        if (
            self._last_check is not None
            and now - self._last_check < self.check_interval_s
        ):
            return None
        self._last_check = now
        if not self._battle_ui_present(snapshot.frame):
            # No battle UI: the streak breaks and a past fire re-arms.
            self._consecutive = 0
            self._fired = False
            return None
        self._consecutive += 1
        if self._fired or self._consecutive < self.confirm_positives:
            return None
        self._fired = True
        return AnomalyEvent(
            AnomalyKind.BATTLE_ENTERED,
            detail="battle UI on screen while driving",
            data={"consecutive": self._consecutive},
        )


# ---------------------------------------------------------------------------
# Won-vs-ran policy wrapper
# ---------------------------------------------------------------------------

class _RunTrackingPolicy:
    """Transparent policy wrapper that records whether RUN was ever chosen.

    Duck-typed (no ``CombatPolicy`` subclass, to avoid importing the combat
    stack at module load): ``run_battle`` only calls ``choose``.  Every
    decision is forwarded unchanged; ``ran_away`` flips True the first time
    the wrapped policy returns a RUN action, which is how the handler tells a
    win-in-place from a run-to-the-playground.
    """

    def __init__(self, base: Any) -> None:
        self.base = base
        self.ran_away = False
        self.decisions: list = []

    def choose(self, state: Any):
        action = self.base.choose(state)
        self.decisions.append(action)
        if getattr(action, "kind", None) == "run":
            self.ran_away = True
        return action

    def commit(self) -> None:
        commit = getattr(self.base, "commit", None)
        if callable(commit):
            commit()

    def reset(self) -> None:
        reset = getattr(self.base, "reset", None)
        if callable(reset):
            reset()


class _FleePolicy:
    """Always RUN: the caller wants OUT of this fight, not to win it.

    Duck-typed exactly like :class:`_RunTrackingPolicy` (``run_battle`` only
    ever calls ``choose``), and ``CombatAction`` is imported lazily inside it so
    asking for a flee never drags the cv2-backed combat stack into a
    module-level import -- the same rule the rest of this module follows.

    RUN is a real exit and not merely a surrender: clicking RUN in a street
    battle puts the toon back in the playground, which is where the caller
    asking to flee wants to be.  The wrapper above it still sees ``kind ==
    "run"`` on the first decision, so the handler's existing ran-away path
    (escalate -> RESET chain -> park in IDLE) runs unchanged.
    """

    def choose(self, state: Any):
        from ttbot.combat.combat_policy import CombatAction
        return CombatAction(kind="run")

    def commit(self) -> None:
        pass

    def reset(self) -> None:
        pass


class _OneShotMachine:
    """Drive a ``run_battle``-style callable to completion in one ``advance``.

    Compatibility shim: an injected ``run_battle_fn`` (test fakes that return a
    whole ``BattleSummary`` in a single call) still works with the tick-based
    handler -- the first ``advance`` runs it and returns the terminal outcome.
    Production injects nothing, so :class:`BattleHandler` builds a real
    :class:`combat_controller.BattleMachine` instead, which returns BUSY across
    many ticks and never blocks the live loop for the whole fight.
    """

    BUSY = "BUSY"

    def __init__(self, run_battle_fn: Callable[..., Any], capture: Any,
                 **kwargs: Any) -> None:
        self._fn = run_battle_fn
        self._capture = capture
        self._kwargs = kwargs
        self.summary: Any = None
        self._ran = False

    def advance(self) -> str:
        if not self._ran:
            self._ran = True
            self.summary = self._fn(self._capture, **self._kwargs)
        return getattr(self.summary, "outcome", "unknown")


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

class BattleHandler(BaseStateHandler):
    """BATTLE-state body: fight the battle, then resume or escalate.

    The fight runs as a :class:`combat_controller.BattleMachine` advanced ONE
    cycle per ``step`` (see step()): the machine reads the battle, asks the
    policy for one action, and clicks it, one capture-analyze-act cycle at a
    time, returning BUSY until the battle exits (or a watchdog/escape trips).
    The runner ticks the live loop between cycles, so the dashboard never
    freezes.  An injected ``run_battle_fn`` (tests) is instead driven to
    completion by a one-shot adapter, keeping the fake-summary tests intact.

    Dry-run safety: when ``dry_run`` is True the click layer only logs, so the
    battle never actually progresses; the machine then times out and the
    handler escalates -- but the log shows the fight it WOULD have run.
    ``dry_run`` is resolved by the seam as ``args.dry_run or not
    args.battle_live`` (dry-run always wins).

    Total battle wall-clock time is capped at ``battle_timeout_s`` via an
    injected deadline that piggybacks on the machine's ``escape_fn`` hook (the
    real Escape emergency-stop is still honoured, chained in).

    ``last_battle_summary`` holds a human-readable summary of the most recent
    fight for the dashboard to surface (mirrors
    ``BookResetHandler.last_result``); see the BotStatus note in the report.
    """

    def __init__(
        self,
        capture: Any,
        *,
        dry_run: bool = False,
        battle_timeout_s: float = 180.0,
        policy: Any = None,
        vision: Any = None,
        run_battle_fn: Optional[Callable[..., Any]] = None,
        actions_factory: Optional[Callable[[Any], Any]] = None,
        escape_fn: Optional[Callable[[], bool]] = None,
        log: Callable[..., None] = print,
        time_fn: Callable[[], float] = time.monotonic,
        exit_check_fn: Optional[Callable[[], bool]] = None,
        coords_probe: Optional[Callable[[Any], bool]] = None,
        max_attempts: int = 3,
        battle_ui: Optional[str] = None,
        identify_cogs: bool = True,
    ) -> None:
        self._capture = capture
        self.dry_run = dry_run
        # Which battle UI reader/driver this run fights with.  "v2" (the
        # default since 2026-08-07) reads the target-selection panel, so it
        # FIGHTS a multi-cog battle, tracks each cog's identity and hit points,
        # holds its target until that cog falls and reports every defeat rather
        # than the one the caller assumed; "v1" is the single-cog stack that
        # shipped 2026-07-26 and runs from a 2+ cog battle.  See COMBAT.md.
        #
        # None means "whatever combat_controller.DEFAULT_BATTLE_UI says", and it
        # is resolved in _start_attempt rather than here so that the default
        # stays in ONE place without this module importing the cv2-backed combat
        # stack at construction time -- the lazy-import discipline the rest of
        # the file follows.
        self.battle_ui = str(battle_ui) if battle_ui else None
        self.identify_cogs = bool(identify_cogs)
        self.battle_timeout_s = battle_timeout_s
        # How many fight attempts one BATTLE state may spend on a fight that
        # did NOT resolve while the battle UI is still on screen, before it
        # gives up and escalates.  See step() for why that case re-enters the
        # fight loop at all rather than escalating on the spot.  The separate
        # exit-unconfirmed retry is not governed by this.
        self.max_attempts = max(1, int(max_attempts))
        self._policy = policy
        self._vision = vision            # injectable for game-free tick tests
        self._run_battle_fn = run_battle_fn
        self._actions_factory = actions_factory
        self._escape_fn = escape_fn
        self.log = log
        self._time_fn = time_fn
        self._exit_check_fn = exit_check_fn
        # Authoritative battle-exit probe (frame -> bool: F1 coordinate panel
        # readable).  Injectable for tests; the real one is built lazily and
        # shared between run_battle and _exit_confirmed so both agree on the
        # exit signal.  "Readable" is the panel being on screen, not a complete
        # pose -- see _exit_confirmed and combat_controller.
        # coordinate_panel_readable (FM-37).
        self._coords_probe = coords_probe
        self._done = False
        self.last_battle_summary: Optional[str] = None
        # The STRUCTURED result of the most recent fight (battle_report.
        # BattleReport): what was fought and what it cost.  Published once per
        # resolved battle alongside the human string above; ``battles_resolved``
        # is the edge the live loop watches so it can refresh the gag survey
        # exactly once per fight.  See battle_report's module docstring for why
        # this handler reports rather than judges.
        self.last_battle_report: Any = None
        self.battles_resolved = 0
        # Latest per-tick battle telemetry for the dashboard (updated every tick
        # via the machine's debug_sink).  See COMBAT.md.
        self.debug_state: Any = None
        # Tick-based fight state (see step()): the machine advanced one cycle
        # per step, the current attempt (exit re-verification retries once), and
        # its per-attempt collaborators.
        self._machine: Any = None
        self._attempt = 0
        self._deadline: Optional[float] = None
        self._wrapped_policy: Optional[_RunTrackingPolicy] = None
        self._actions: Any = None
        # Set by :meth:`request_flee` for the CURRENT fight only: the caller has
        # decided this battle is not worth winning.  Cleared by ``enter``, so it
        # never leaks into the next one.
        self._flee_reason: Optional[str] = None
        # Did ANY attempt at this fight see the battle UI?  Latched on the
        # HANDLER, not on the machine, for the same reason ``unstick_recovery``
        # counts its rounds per EPISODE rather than per entry: the unresolved-
        # fight retry above builds a NEW machine (``self._machine = None``), so
        # a machine-level latch throws away everything the earlier attempts saw.
        # Live 2026-08-05 that lost a real defeat -- two gags thrown in attempt
        # 1, two `no phase progress` retries, and attempt 3 started after the
        # fight was already over, saw nothing, and reported "no battle here".
        # Cleared by ``enter``: it is evidence about THIS fight.
        self._saw_battle_ui = False

    # -- lifecycle ---------------------------------------------------------

    def enter(self, snapshot: TickSnapshot) -> None:
        # The runner already released all movement keys on the entry tick;
        # this handler never issues a steering command, so the toon stays put.
        self._done = False
        self._machine = None
        self._attempt = 0
        self._deadline = None
        self._saw_battle_ui = False
        # A flee request belongs to one fight. It arrives AFTER this (the
        # executor sees BATTLE in its post_update, on the same tick the runner
        # entered it), so clearing here cannot eat the request it is about to
        # make -- but it does stop the next unrelated bump-fight inheriting it.
        self._flee_reason = None

    def request_flee(self, reason: str = "") -> None:
        """Run from THIS fight instead of fighting it.

        For a caller that was in the middle of something the battle interrupted
        and would rather be back in the playground than win: the executor's
        book check (see task_executor's VERIFY phase).  Takes effect on the
        next decision either way -- the flag steers a not-yet-built attempt,
        and the live policy is swapped underneath the tracking wrapper for an
        attempt already running, since a fight is normally already in flight by
        the time anyone notices it started.
        """
        self._flee_reason = reason or "flee requested"
        self.log(f"battle: {self._flee_reason} -- running instead of fighting")
        if self._wrapped_policy is not None:
            self._wrapped_policy.base = _FleePolicy()

    # -- helpers -----------------------------------------------------------

    def _base_escape(self) -> bool:
        if self._escape_fn is not None:
            return bool(self._escape_fn())
        try:
            from ttbot.mission.street_runtime import escape_pressed  # lazy: pulls win32
            return bool(escape_pressed())
        except Exception:
            return False

    def _get_coords_probe(self) -> Callable[[Any], bool]:
        """The shared coordinate-panel exit probe (built once, lazily)."""
        if self._coords_probe is None:
            from ttbot.combat.combat_controller import _default_coords_probe
            self._coords_probe = _default_coords_probe()
        return self._coords_probe

    def _start_attempt(self) -> None:
        """Build a fresh fight attempt: wrapped policy, actions, and a machine.

        Each attempt gets its own ``battle_timeout_s`` deadline (the exit
        re-verification retry re-enters with a fresh clock, exactly as the old
        two-pass loop did).  When ``run_battle_fn`` is injected (tests) the
        machine is a one-shot adapter; production builds a real
        :class:`combat_controller.BattleMachine` advanced one cycle per step.
        """
        from ttbot.combat.combat_actions import CombatActions
        from ttbot.combat.combat_controller import (
            DEFAULT_BATTLE_UI, BattleMachine, run_battle as default_run)
        from ttbot.combat.combat_policy import MultiCogPolicy, ThrowSquirtPolicy

        # Resolved on first use, not in __init__: the default lives in
        # combat_controller and importing it there would drag cv2 in at
        # construction time (see the note on self.battle_ui).
        if self.battle_ui is None:
            self.battle_ui = DEFAULT_BATTLE_UI
        self._attempt += 1
        if self._flee_reason is not None:
            base_policy = _FleePolicy()
        elif self._policy is not None:
            base_policy = self._policy
        elif self.battle_ui == "v2":
            # The default v2 policy fights a multi-cog battle and aims at the
            # leftmost living cog.  Every other policy still plugs in through
            # the same ``choose`` contract -- what v2 changed is that the
            # contract can now express a target the controller can actually
            # click.
            base_policy = MultiCogPolicy()
        else:
            base_policy = ThrowSquirtPolicy()
        # An INJECTED policy is one object for the whole run, where the default
        # ones are constructed fresh right here -- so without this its per-battle
        # state (the throw/squirt parity, the low-laff and empty-bag streaks)
        # would accumulate across every fight, and two unreadable-bag frames in
        # one fight plus one in the next would add up to a RUN.  Resetting on
        # every attempt reproduces exactly what building a new policy did,
        # including on the unresolved-fight retry, which also built a new one.
        reset = getattr(base_policy, "reset", None)
        if callable(reset):
            reset()
        self._wrapped_policy = _RunTrackingPolicy(base_policy)
        if self._actions_factory is not None:
            self._actions = self._actions_factory(self._capture)
        else:
            self._actions = CombatActions.from_capture(
                self._capture, dry_run=self.dry_run, log=self.log
            )
        self._deadline = self._time_fn() + self.battle_timeout_s
        deadline = self._deadline

        def escape() -> bool:
            if self._time_fn() >= deadline:
                self.log(
                    f"battle: {self.battle_timeout_s:.0f}s timeout reached, "
                    "bailing out of the fight"
                )
                return True
            return self._base_escape()

        common = dict(
            policy=self._wrapped_policy,
            actions=self._actions,
            dry_run=self.dry_run,
            escape_fn=escape,
            log=self.log,
            # Lazy wrapper so the shared probe (also used by _exit_confirmed) is
            # only built if the machine actually probes a frame -- a fake
            # run_battle_fn in tests never triggers the real OCR stack.
            coords_probe=lambda frame: self._get_coords_probe()(frame),
            debug_sink=self._store_debug,
        )
        if self._run_battle_fn is not None:
            self._machine = _OneShotMachine(
                self._run_battle_fn, self._capture, **common
            )
        else:
            self._machine = BattleMachine(
                self._capture, vision=self._vision, time_fn=self._time_fn,
                battle_ui=self.battle_ui, identify_cogs=self.identify_cogs,
                **common
            )

    def _last_resort_run_away(self, ran_away: bool) -> bool:
        """Try RUN once when a LIVE battle timed out without resolving.

        The Shticker book cannot be opened mid-battle, so the RESET chain the
        escalation lands in would fail while the toon stays stuck in the fight;
        clicking RUN is the only exit that works from inside a battle.  Never in
        dry-run (clicks only log) and never for a real user Escape press.
        """
        timed_out = self._deadline is not None and self._time_fn() >= self._deadline
        if timed_out and not ran_away and not self.dry_run:
            self.log("battle: timed out live -- attempting RUN as last resort")
            try:
                from ttbot.combat.combat_vision import detect_run_confirmation
                ran_away = self._actions.run_away(
                    detect=detect_run_confirmation,
                    grab=self._capture.get_screenshot,
                )
            except Exception as exc:
                self.log(f"battle: last-resort run_away failed: {exc!r}")
        return ran_away

    @staticmethod
    def _describe(summary: Any, ran_away: bool) -> str:
        outcome = getattr(summary, "outcome", "unknown")
        rounds = getattr(summary, "rounds", 0)
        actions = getattr(summary, "actions", None) or []
        last = getattr(summary, "last_state", None)
        cogs = list(getattr(last, "cogs", []) or []) if last is not None else []
        parts = []
        if ran_away:
            parts.append(f"ran away ({len(cogs)} cog(s))")
        else:
            parts.append(f"outcome={outcome}")
        parts.append(f"rounds={rounds}")
        levels = [c.level for c in cogs if getattr(c, "level", None) is not None]
        if levels:
            parts.append("levels=" + ",".join(str(v) for v in levels))
        if actions:
            parts.append("actions=" + "; ".join(str(a) for a in actions[-3:]))
        return " | ".join(parts)

    # -- per-tick body -----------------------------------------------------

    def _store_debug(self, dbg: Any) -> None:
        """run_battle's per-tick debug sink -> the dashboard-visible attribute."""
        self.debug_state = dbg

    def _publish_report(self, summary: Any, ran_away: bool) -> None:
        """Hand the finished fight back structured, exactly once.

        Called only from the TERMINAL branches of ``step``: the exit-unconfirmed
        retry re-enters the fight loop, and publishing there would bill the same
        battle twice to everyone watching ``battles_resolved``.  Never allowed to
        break the handler -- a report is an improvement to the run, not a
        prerequisite for it.
        """
        try:
            from ttbot.combat.battle_report import report_from_summary
            self.last_battle_report = report_from_summary(
                summary, ran_away=ran_away
            )
        except Exception as exc:  # pragma: no cover - reporting is best-effort
            self.log(f"battle: could not build the battle report: {exc!r}")
            self.last_battle_report = None
        self.battles_resolved += 1
        note = getattr(self.last_battle_report, "gag_note", None)
        if note and self.last_battle_summary:
            # The dashboard reads the string, not the report -- and "what did
            # that fight leave me" is the thing a watching user most wants.
            self.last_battle_summary += f" | gags {note}"

    def _exit_confirmed(self) -> bool:
        """Fresh-frame check that the battle is really over.

        Defense in depth behind run_battle's own exit rule: a false "exited"
        used to send the runner into a coordinate hunt that cannot succeed
        mid-battle.  Keyed on the SAME authoritative signal run_battle uses --
        the F1 coordinate panel is readable again (out of frame during a
        battle, back while roaming; ``combat_controller.
        coordinate_panel_readable``).  It does NOT guarantee a usable position
        on resume: the rule is three of the panel's four rows, whichever three,
        because insisting on x AND y is what left the bot inside a won fight
        for 43 s (FM-37).  A resume without x is an ordinary ACQUIRING wait,
        and the defeat is banked either way -- which is the thing the old rule
        threw away.  Injectable via ``exit_check_fn``.
        """
        if self._exit_check_fn is not None:
            return bool(self._exit_check_fn())
        try:
            probe = self._get_coords_probe()
            frame = self._capture.get_screenshot()
            return bool(probe(frame))
        except Exception as exc:  # pragma: no cover - safety net
            self.log(f"battle: exit confirmation check failed: {exc!r}")
            return True     # never deadlock on a broken capture

    def step(self, snapshot: TickSnapshot) -> HandlerResult:
        """Advance the fight ONE cycle; BUSY until it resolves.

        Tick-based (the structural fix): the machine does at most one
        capture-analyze-act cycle per call and the runner keeps ticking the
        live loop between calls, so a battle no longer freezes the mission for
        its whole (minute+) duration.  The old two-pass exit re-verification is
        preserved across ticks: an unconfirmed ``exited`` re-enters the fight
        loop once (a fresh attempt), then escalates.
        """
        if self._done:
            return HandlerResult.done("battle already resolved")
        try:
            if self._machine is None:
                self._start_attempt()
            outcome = self._machine.advance()
            # Fold the machine's evidence up BEFORE anything can discard it:
            # the unresolved-fight retry replaces the machine wholesale.
            if getattr(getattr(self._machine, "summary", None),
                       "saw_battle_ui", False):
                self._saw_battle_ui = True
        except Exception as exc:  # pragma: no cover - safety net
            self._done = True
            self.last_battle_summary = f"battle error: {exc!r}"
            self.log(f"battle handler raised: {exc!r}")
            self._publish_report(getattr(self._machine, "summary", None), False)
            return HandlerResult.escalate(f"battle error: {exc!r}")

        # Not resolved yet: hold position (no steering) and come back next tick.
        if outcome == "BUSY":
            return HandlerResult.busy(release_keys=True)

        ran_away = self._last_resort_run_away(self._wrapped_policy.ran_away)
        summary = self._machine.summary
        self.last_battle_summary = self._describe(summary, ran_away)
        outcome = getattr(summary, "outcome", "unknown")

        if ran_away:
            # Ran to the playground (multi-cog policy or the live-timeout last
            # resort): the street leg is invalid; escalate so the RESET chain
            # parks safely in IDLE (see module docstring).
            self._done = True
            self._publish_report(summary, ran_away)
            return HandlerResult.escalate(
                f"ran away from battle ({self.last_battle_summary})"
            )
        if outcome != "exited":
            # stalled / max-rounds / escape / unknown / dry-run-timeout: cannot
            # confirm a clean win.
            if (
                not self.dry_run
                and self._attempt < self.max_attempts
                and not self._exit_confirmed()
            ):
                # The fight is unresolved AND the battle UI is still on screen
                # -- RUN was not clickable, or the round loop timed out inside
                # the fight.  Escalating here hands the RESET chain a job the
                # book cannot do: the game will not serve the book mid-battle,
                # so the reset can only wait for the very condition it was
                # escalated to fix, and meanwhile NOTHING is fighting the
                # fight (BATTLE_ENTRY_STATES excludes RESET, so the runner
                # cannot come back to it).  The toon stood there until it went
                # sad.  Re-enter the fight loop instead; the attempt cap is
                # what still guarantees an exit.
                self.log(
                    "battle: unresolved with the battle UI still on screen "
                    f"(attempt {self._attempt}/{self.max_attempts}) -- "
                    "re-entering the fight loop rather than escalating"
                )
                self._machine = None
                return HandlerResult.busy(release_keys=True)
            self._done = True
            self._publish_report(summary, ran_away)
            return HandlerResult.escalate(
                f"battle unresolved ({self.last_battle_summary})"
            )
        if self._exit_confirmed():
            self._done = True
            saw_ui = self._saw_battle_ui or getattr(
                summary, "saw_battle_ui", True)
            if not saw_ui:
                # The fight never happened.  The driving path's battle signal
                # is one cheap red blob and street scenery can supply it
                # (FM-68: an orange building on Punchline Place, entered from
                # ACQUIRING where the coordinate lock is legitimately not yet
                # ready), and the coordinate exit then fires immediately --
                # 0 rounds, no panel, no roster.  Reporting THAT as a win
                # banks a defeat nobody fought: the live loop ran the tally to
                # 26/5 in ninety seconds while the VERIFY book read that would
                # have corrected it was deferred by the next phantom.  So the
                # fight is left the same way (DONE -> replan + ACQUIRING) but
                # NOTHING is published: no report, no ``battles_resolved``
                # edge, no gag stock folded back from a bag that was never
                # read.  Said loudly, because a phantom means a detector is
                # being fooled and the reason is the only place it shows.
                self.last_battle_summary = (
                    "no battle here (the battle signal was never corroborated "
                    "by any battle UI) -- nothing banked"
                )
                self.log("battle: " + self.last_battle_summary)
                return HandlerResult.done(self.last_battle_summary)
            self._publish_report(summary, ran_away)
            return HandlerResult.done(
                f"battle won ({self.last_battle_summary})"
            )
        if self._attempt == 1:
            # Exit unconfirmed: re-enter the fight loop once (fresh attempt on
            # the next tick), then escalate if it still can't be confirmed.
            # Deliberately NOT bounded by max_attempts: this path says the
            # fight REPORTED a win the screen has not caught up with, which
            # one fresh look settles; max_attempts governs the other path,
            # where the fight did not resolve at all.
            self.log(
                "battle: reported exit but battle UI is still on screen -- "
                "re-entering the fight loop"
            )
            self._machine = None
            return HandlerResult.busy(release_keys=True)
        self._done = True
        self._publish_report(summary, ran_away)
        return HandlerResult.escalate(
            "battle exit could not be confirmed (battle UI still on screen "
            f"after retry; {self.last_battle_summary})"
        )
