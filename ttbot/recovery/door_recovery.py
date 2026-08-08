"""Wrong-entrance recovery: detector + handler for the RECOVER_DOOR FSM state.

While DRIVING the toon sometimes clips a shop door, or a tunnel mouth it was
only walking past, and is taken somewhere nobody asked for.  That teleport
blanks the screen exactly like the transition the leg WAS driving into, and
the whole difficulty of this module is that the two look identical.

Three pieces, the first two wave-2 seam registrations (see INTEGRATION.md):

  * :mod:`ttbot.mission.entry_check` - the pure geometric answer to *what did
    the toon just walk into*: the last pose read off the screen before the
    blackout, against the zone's extracted door and tunnel table.

  * :class:`WrongInteriorDetector` - an ``AnomalyDetector``.  It fires
    ``WRONG_INTERIOR`` on the tick a black-screen transition BEGINS while the
    runner is DRIVING and the crossing does NOT match the leg's own target.

  * :class:`DoorRecoveryHandler` - the ``StateHandler`` MissionRunner delegates
    RECOVER_DOOR to.  An internal phase machine (WAIT_INTERIOR -> IDENTIFY ->
    TURN_180 -> WALK_OUT -> WAIT_STREET) with a timeout on every phase; any
    timeout (or a walk-out that never transitions, after one re-aimed retry)
    escalates to RESET.  On success it reports ``done()`` so the runner
    re-enters ACQUIRING and replans the current leg.

**A DRIVE-THROUGH LEG USED TO BE EXEMPT, AND THAT WAS HALF THE BUG.**  The
detector's whole gate was "is this leg a tunnel leg", on the reasoning that a
tunnel leg's black screen is the transition it was driving into.  It is not:
it is A transition, and which one is a question about WHERE THE TOON WAS
STANDING.  Live 2026-08-08 (``recordings/20260808-014904-flight``) the toon
walked into Toontown Central's **Pet Shop** -- 1.6 units off its doormat and
70.7 units from the Loopy Lane tunnel the leg was aiming at -- and because the
leg was drive-through the FSM advanced it, moved ``CurrentArea`` to
``loopylane`` and planned the rest of the run in a zone the toon had never
entered.  The same day, on a VISIT's own door leg, the toon entered the
building 25 units short of the one the card named
(``recordings/20260808-015130-flight``) and the visit walked to the wrong
NPC.  Both are one question with one answer, and neither is a question about
the leg's flags.

So the gate is the GEOMETRY now, and the leg's ``drive_through`` flag only
decides what the SILENCE means: a leg that expects to cross asks "was it MY
entrance", a leg walking to a waypoint expects no crossing at all and so any
black screen is wrong whatever the table says.  Measured over every zone
crossing in ``recordings/`` with an identifiable target (354): **339 EXPECTED,
10 UNKNOWN (a pose too stale to name a crossing from -- silence, i.e. the old
behaviour), and 5 WRONG, every one of them a real mistake** and including all
three the user reported.  Zero legitimate arrivals are refused, and
``python -m tools.eval_entry_check`` reproduces the table.

**ENTERING_TUNNEL IS POLLED TOO, and leaving it out was the first thing a live
run caught.**  The argument for excluding it was good and it was stale: that
state can only be entered by ARRIVING at the leg's own target, and over all 132
such crossings in ``recordings/`` the entrance nearest the toon IS the target
on every single one, with 0.00 units of margin for anything else.  But those
crossings predate the door-entry sequencer, and live 2026-08-08 a run that
entered three doors emitted **zero** ``entry_crossing`` rows: with the sequencer
in the tree every crossing goes ``DRIVING -> ENTERING TUNNEL -> DONE``, so a
check polled in DRIVING alone ran none of the times it mattered.  The state is
not passive either -- it holds forward BLIND from a standoff several units out
on whatever heading the toon had, which is how a neighbour's mat gets crossed
at.  ``POLL_STATES`` is the opt-in and this is the only detector that uses it,
so the stall, coords-lost and low-laff watchdogs are unmoved: their questions
are ones a doorway answers wrongly on purpose.

**THE BOOK IS NOW THE FALLBACK, NOT THE DISCRIMINATOR.**  It remains the only
thing in the bot that OBSERVES which zone this is -- it cannot be opened
mid-tunnel but it opens fine on either side, and inside a building it names
the street the building is on -- so it still answers when the geometry cannot
(an unextracted zone, a pose that never read).  But it costs seconds and a
whole page match where the table costs a distance, and it can only ever say
*a different zone*, where the table says *the tunnel to Punchline Place*:

    the crossing is the leg's own entrance      -> not an anomaly at all
    the crossing is another DOOR                -> a door: walk in and out
    the crossing is a TUNNEL                    -> report where the toon IS
    nothing can be named                        -> ask the book, as before

Reading the same street back is what licenses the 180-and-walk-out; a
different one turns a doomed walk-out into ``done(reset_graph=...)`` -- the
"recovered, but somewhere else" outcome the runner already knows how to act
on -- and the toon replans from where it actually stands instead of being
teleported home to find out.  A tunnel into a zone the run cannot work in
(Goofy Speedway) reports ``reset_graph=None`` with the zone's NAME, which is
what the loop's ``area_is_workable`` gate turns into the escape and, when
that is spent, a loud stand-down.

The read is INJECTED (``identify_fn``), as is the entrance table
(``entrances_fn``), so this module keeps its light imports and, with nothing
wired, behaves exactly as it did before.

Indoors the F1 coordinate panel still reads (user-verified): heading and
position remain available, but the coordinate FRAME is the interior's own
local space.  We only ever use the HEADING here (for the 180), never the
interior position, so nothing indoors reaches the street PathFollower.

Imports stay light (mission_contracts + navigation + entry_check): no
cv2/torch/paddle, so the handler and detector unit-test without a GPU or the
game.
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional, Sequence

from ttbot.mission import entry_check
from ttbot.mission.mission_contracts import (
    DRIVING,
    ENTERING_TUNNEL,
    AnomalyEvent,
    AnomalyKind,
    BaseStateHandler,
    HandlerResult,
    TickSnapshot,
)
from ttbot.navigation.navigation import ControlCommand, signed_angle_error


# ---------------------------------------------------------------------------
# Shared key-command builders (indoors: forward = up arrow, turning = arrows,
# exactly as on the street).
# ---------------------------------------------------------------------------

def _still_command() -> None:
    """No steering command -> the handler releases keys via release_keys."""
    return None


def _turn_command(left: bool, heading_error: float) -> ControlCommand:
    """Rotate in place (no forward hold) toward the recovery heading."""
    return ControlCommand(
        forward=False,
        left=left,
        right=not left,
        arrived=False,
        heading_error=heading_error,
        lookahead_point=(0.0, 0.0),
        distance_to_target=0.0,
        segment_index=0,
    )


def _forward_command() -> ControlCommand:
    """Hold forward (walk straight out through the door)."""
    return ControlCommand(
        forward=True,
        left=False,
        right=False,
        arrived=False,
        heading_error=0.0,
        lookahead_point=(0.0, 0.0),
        distance_to_target=0.0,
        segment_index=0,
    )


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class WrongInteriorDetector:
    """Fire ``WRONG_INTERIOR`` when the toon crosses at the wrong entrance.

    Satisfies the :class:`~mission_contracts.AnomalyDetector` protocol.  The
    runner polls it once per DRIVING tick; it returns an event only on the
    rising edge of the black screen (a transition *beginning*), so no second
    event fires while the screen stays black.

    The decision is :func:`entry_check.classify_crossing` over the last pose
    the SCREEN gave before the blackout.  ``entrances_fn(area_graph)`` supplies
    the zone's table; with none wired the detector falls back to the old
    leg-flag rule exactly, which is what keeps the pure state-machine tests
    (and any run without an extracted world) behaving as they did.

    ``drive_through_legs`` names the leg indices whose arrival IS a zone
    crossing.  It is now only a fallback for ``snapshot.drive_through``, which
    the live loop fills from the leg itself; when both are absent the leg
    description is sniffed for its "(drive through)" suffix.
    """

    def __init__(
        self,
        drive_through_legs: Optional[Iterable[int]] = None,
        *,
        entrances_fn: Optional[
            Callable[[Optional[str]], Optional[Sequence[entry_check.Entrance]]]
        ] = None,
        on_wrong: Optional[
            Callable[[Optional[str], entry_check.Crossing], None]
        ] = None,
    ) -> None:
        self._drive_through_legs = (
            None if drive_through_legs is None else frozenset(drive_through_legs)
        )
        self.entrances_fn = entrances_fn
        # ``(area_graph, crossing) -> None``: told once per confirmed mistake,
        # so the run can stop making the same one. A door that swallowed the
        # toon will swallow it again from the same approach, and the walk-out
        # rebuilds exactly that approach.
        self.on_wrong = on_wrong
        self._prev_black = False
        self._last_heading: Optional[float] = None
        # WHERE THE TOON WAS WHEN IT CROSSED. The blackout loses the
        # coordinates, so by the time this fires the only honest answer is the
        # last pose the panel actually READ -- deliberately not the
        # dead-reckoning bridge's, which on the two live mistakes had already
        # walked the estimate 6 units past the doormat by the time the screen
        # went black.
        self._last_outdoor: Optional[tuple[float, float]] = None
        self._last_outdoor_area: Optional[str] = None
        #: The most recent verdict, PUBLIC because the handler acts on it --
        #: knowing which entrance this was is the difference between walking
        #: back out of a shop and announcing a new zone.
        self.last_crossing: Optional[entry_check.Crossing] = None

    def _leg_is_drive_through(self, snapshot: TickSnapshot) -> bool:
        if getattr(snapshot, "drive_through", False):
            return True
        if self._drive_through_legs is not None:
            return snapshot.leg_index in self._drive_through_legs
        return "drive through" in (snapshot.leg_description or "").lower()

    def _entrances(
        self, area: Optional[str]
    ) -> Optional[Sequence[entry_check.Entrance]]:
        if self.entrances_fn is None:
            return None
        try:
            return self.entrances_fn(area)
        except Exception:                     # pragma: no cover - defensive
            return None

    #: The runner polls detectors in DRIVING; this one also wants
    #: ENTERING_TUNNEL, and the reason is measured rather than tidy. That state
    #: holds forward BLIND at a doorway, after an arrival that is only a
    #: proximity event on a standoff several units out -- and live 2026-08-08,
    #: with the door-entry sequencer in the tree, EVERY door crossing of a whole
    #: run went DRIVING -> ENTERING TUNNEL -> DONE, so a check polled in DRIVING
    #: alone ran exactly zero times on a run full of door entries. Nothing else
    #: opts in: "have I stalled" and "are my coordinates lost" are questions a
    #: doorway answers wrongly on purpose.
    POLL_STATES = (DRIVING, ENTERING_TUNNEL)

    def check(self, snapshot: TickSnapshot) -> Optional[AnomalyEvent]:
        # Stay defensive: a direct caller (or a future poll site) must not be
        # able to fire this from a state where the geometry means nothing.
        if snapshot.state not in self.POLL_STATES:
            return None
        black = bool(snapshot.black_screen)
        was_black = self._prev_black
        self._prev_black = black
        if snapshot.heading is not None:
            self._last_heading = snapshot.heading
        if (
            not black
            and snapshot.position is not None
            and snapshot.coordinates_ready
            and not snapshot.dead_reckoned
        ):
            self._last_outdoor = (
                float(snapshot.position[0]), float(snapshot.position[1])
            )
            self._last_outdoor_area = snapshot.area_graph
        # Only the START of a transition counts; a still-black screen (or no
        # black at all) is not a fresh event.
        if not black or was_black:
            return None
        # ENTERING_TUNNEL is reached ONLY by arriving at a drive-through leg's
        # own target (``MissionRunner.update``), so a crossing is expected there
        # by construction and the leg flag is not consulted. It matters which
        # way round this is: "a leg walking to a waypoint, so ANY black screen
        # is wrong" is the one branch that fires without needing the geometry to
        # agree, and letting a mislabelled snapshot reach it in this state would
        # turn every legitimate tunnel entry into an anomaly.
        drive_through = (
            snapshot.state == ENTERING_TUNNEL
            or self._leg_is_drive_through(snapshot)
        )
        # The pose has to belong to the zone the crossing happened in, or the
        # table is being asked about a position from somewhere else entirely.
        position = (
            self._last_outdoor
            if self._last_outdoor_area == snapshot.area_graph
            else None
        )
        crossing = entry_check.classify_crossing(
            position,
            self._entrances(snapshot.area_graph),
            target_point=snapshot.target_point,
            expects_entry=drive_through,
        )
        self.last_crossing = crossing
        if not crossing.wrong:
            # EXPECTED (this really is the leg's own transition) or UNKNOWN
            # (nothing near enough to name). Both mean "carry on": the FSM's
            # own DRIVING branch routes a drive-through leg's black screen to
            # TRANSITION, which is what it has always done.
            return None
        if self.on_wrong is not None:
            try:
                self.on_wrong(snapshot.area_graph, crossing)
            except Exception:                 # pragma: no cover - defensive
                pass
        return AnomalyEvent(
            AnomalyKind.WRONG_INTERIOR,
            detail=crossing.detail,
            data={
                "entry_heading": self._last_heading,
                "leg_index": snapshot.leg_index,
                "entry_position": position,
                "crossing": crossing.verdict,
                "entrance_kind": (
                    None if crossing.entrance is None else crossing.entrance.kind
                ),
                "entrance_name": (
                    None if crossing.entrance is None else crossing.entrance.name
                ),
                "dest_key": crossing.dest_key,
            },
        )


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

class DoorRecoveryHandler(BaseStateHandler):
    """RECOVER_DOOR body: turn 180, walk out, hand back to the leg.

    Phase machine (each phase has a timeout; any timeout escalates to RESET):

      WAIT_INTERIOR  wait for the teleport to finish - the black screen clears
                     and the interior's coordinate panel reads again.  The
                     first indoor heading read becomes the entry reference.
      TURN_180       rotate in place until the heading is ~180 from the entry
                     heading (tolerance +/-``turn_tolerance_deg``, wrap-aware).
      WALK_OUT       hold forward until a new black screen begins (exiting back
                     through the door).  On timeout, re-aim once and retry;
                     a second timeout escalates.
      WAIT_STREET    wait for that transition to finish, then ``done()`` so the
                     runner re-enters ACQUIRING and replans the current leg.

    Only the HEADING is used indoors; the interior's local-frame position is
    never consulted, so nothing indoors leaks into the street follower.
    """

    WAIT_INTERIOR = "WAIT_INTERIOR"
    IDENTIFY = "IDENTIFY"
    HANDED_OVER = "HANDED_OVER"
    TURN_180 = "TURN_180"
    WALK_OUT = "WALK_OUT"
    WAIT_STREET = "WAIT_STREET"

    DOOR, TUNNEL = "door", "tunnel"

    def __init__(
        self,
        *,
        turn_tolerance_deg: float = 20.0,
        interior_timeout_s: float = 8.0,
        turn_timeout_s: float = 8.0,
        walk_timeout_s: float = 7.0,
        street_timeout_s: float = 8.0,
        max_walk_retries: int = 1,
        identify_timeout_s: float = 30.0,
        identify_fn=None,
        area_key_fn=None,
        hand_over_fn=None,
        crossing_fn=None,
        dest_area_fn=None,
    ) -> None:
        self.turn_tolerance_deg = turn_tolerance_deg
        self.interior_timeout_s = interior_timeout_s
        self.turn_timeout_s = turn_timeout_s
        self.walk_timeout_s = walk_timeout_s
        self.street_timeout_s = street_timeout_s
        self.max_walk_retries = max_walk_retries
        self.identify_timeout_s = identify_timeout_s
        # ``() -> machine``: a fresh tick-based book reader per episode, with
        # ``advance() -> "BUSY"/"DONE"/"DEFER"`` and a ``.result`` carrying a
        # ``.landing`` location reading.  ``BookResetMachine(read_only=True)``
        # is the one in the tree; None disables IDENTIFY entirely, which is
        # this handler's pre-2026-08-07 behaviour.
        self.identify_fn = identify_fn
        # ``reading -> graphs.json key`` (``bot_init.location_graph_key``).
        # Injected for the same reason: the comparison has to be made in the
        # same vocabulary ``CurrentArea`` is written in, and that mapping lives
        # in a module this one must not import.
        self.area_key_fn = area_key_fn
        # ``() -> bool``: is somebody ELSE going to drive the wrong-door visit?
        # ``task_executor`` takes a confirmed wrong door over and does it as a
        # visit nobody asked for (walk to the NPC, dwell, walk out) -- graphed
        # routes both ways, which is why it is the reliable one. When it does,
        # this handler must STAND DOWN rather than run its own 180 underneath:
        # see the HANDED_OVER phase.
        self.hand_over_fn = hand_over_fn
        # ``() -> entry_check.Crossing | None``: what the DETECTOR concluded
        # from the geometry of the crossing, which is the same episode this
        # handler was entered for. Wired from ``WrongInteriorDetector`` in the
        # registration seam, because the anomaly does not reach a handler and
        # the two are registered side by side. None (unwired, or a verdict
        # that named nothing) falls through to the book exactly as before.
        self.crossing_fn = crossing_fn
        # ``dest_key -> graphs.json key | None``: is the zone on the far side
        # of a tunnel one the run can drive?  Kept out of this module because
        # "workable" is ``task_missions.area_is_workable``'s question and this
        # one must not learn what a graph is. None means "cannot tell", which
        # reports the zone by NAME with no key -- the honest answer, and the
        # one the loop's own gate turns into an escape.
        self.dest_area_fn = dest_area_fn
        self._phase = self.WAIT_INTERIOR
        self._phase_started = 0.0
        self._entry_heading: Optional[float] = None
        self._turn_left = True
        self._walk_attempts = 0
        self._identifier = None
        # This episode's geometric verdict, latched by ``enter`` -- see
        # _read_crossing for why it is not read live.
        self._episode_crossing = None
        # What IDENTIFY concluded: None while it is still asking, then DOOR or
        # TUNNEL.  PUBLIC, because the executor's takeover reads it -- nobody
        # may commit to a wrong-door recovery before the book has said whether
        # this is even a door.  DOOR is the default on every failure to find
        # out, which is what this handler always assumed.
        self.zone_verdict: Optional[str] = None

    # -- lifecycle ---------------------------------------------------------

    def enter(self, snapshot: TickSnapshot) -> None:
        self._phase = self.WAIT_INTERIOR
        self._phase_started = snapshot.now
        self._entry_heading = None
        self._turn_left = True
        self._walk_attempts = 0
        self._identifier = None
        self.zone_verdict = None
        self._episode_crossing = self._read_crossing()

    # -- helpers -----------------------------------------------------------

    def _goto(self, phase: str, now: float) -> None:
        self._phase = phase
        self._phase_started = now

    def _elapsed(self, now: float) -> float:
        return now - self._phase_started

    def _target_heading(self) -> float:
        return ((self._entry_heading or 0.0) + 180.0) % 360.0

    def _status(self, extra: str = "") -> str:
        text = f"door recovery: {self._phase.replace('_', ' ').lower()}"
        return f"{text} {extra}".rstrip()

    # -- per-tick body -----------------------------------------------------

    def step(self, snapshot: TickSnapshot) -> HandlerResult:
        now = snapshot.now
        if self._phase == self.WAIT_INTERIOR:
            return self._step_wait_interior(snapshot, now)
        if self._phase == self.IDENTIFY:
            return self._step_identify(snapshot, now)
        if self._phase == self.HANDED_OVER:
            return self._step_handed_over(snapshot, now)
        if self._phase == self.TURN_180:
            return self._step_turn(snapshot, now)
        if self._phase == self.WALK_OUT:
            return self._step_walk_out(snapshot, now)
        if self._phase == self.WAIT_STREET:
            return self._step_wait_street(snapshot, now)
        # Unreachable; escalate rather than silently stall.
        return HandlerResult.escalate("door recovery: unknown phase")

    def _step_wait_interior(
        self, snapshot: TickSnapshot, now: float
    ) -> HandlerResult:
        # Interior is ready once the loading blackout has cleared and the
        # coordinate panel reads a heading again.
        interior_ready = (
            not snapshot.black_screen
            and snapshot.coordinates_ready
            and snapshot.heading is not None
        )
        if interior_ready:
            self._entry_heading = snapshot.heading
            # The heading is captured BEFORE the book goes up, because it is
            # the reference the 180 is measured from and the toon must not have
            # moved between the two. Standing still with the controls released
            # through IDENTIFY is what keeps it valid.
            if self.identify_fn is None and self._crossing() is None:
                # Nothing to ask, so settle the verdict at DOOR now rather than
                # leaving it None: it is what this handler always assumed, and
                # None is a value nobody downstream can act on.
                return self._it_is_a_door("no zone reader wired", now)
            self._goto(self.IDENTIFY, now)
            return HandlerResult.busy(
                release_keys=True, detail=self._status("entry heading captured")
            )
        if self._elapsed(now) >= self.interior_timeout_s:
            return HandlerResult.escalate(
                "door recovery: interior never became readable"
            )
        return HandlerResult.busy(release_keys=True, detail=self._status())

    def _step_identify(
        self, snapshot: TickSnapshot, now: float
    ) -> HandlerResult:
        """Work out which zone this is, and act on the answer.

        The GEOMETRY is asked first and costs nothing: the detector already
        named the entrance the toon crossed at, and an entrance knows whether
        it is a doorway or a tunnel and, if a tunnel, where it goes.  Only when
        it named nothing does the book get opened, which is seconds and a page
        match for an answer that can never be better than "a different zone".

        Every way of NOT getting an answer falls through to TURN_180 -- the
        behaviour this handler has always had.  That asymmetry is the design:
        a positive reading of a DIFFERENT zone is the only thing that may
        redirect the recovery, because walking back out of a door the toon did
        come through costs three seconds and abandoning a real door recovery on
        a failed read costs the leg.
        """
        geometric = self._crossing()
        if geometric is not None and geometric.entrance is not None:
            entrance = geometric.entrance
            if not entrance.is_tunnel:
                return self._it_is_a_door(
                    f"the toon crossed at {entrance.describe()}", now
                )
            return self._it_is_a_tunnel(entrance, snapshot)
        if self.identify_fn is None:
            # The geometry was the only channel and it named nothing (an
            # unextracted zone, or a pose the panel never gave). DOOR is the
            # default for exactly that, as it always was.
            return self._identify_gave_up("nothing could name the crossing", now)
        if self._elapsed(now) >= self.identify_timeout_s:
            return self._identify_gave_up("the book would not open", now)
        if self._identifier is None:
            try:
                self._identifier = self.identify_fn()
            except Exception as exc:          # pragma: no cover - defensive
                return self._identify_gave_up(f"reader unavailable ({exc!r})", now)
            if self._identifier is None:
                return self._identify_gave_up("no reader", now)
        try:
            status = self._identifier.advance()
        except Exception as exc:              # pragma: no cover - defensive
            return self._identify_gave_up(f"read raised ({exc!r})", now)
        if status != "DONE":
            # BUSY, or DEFER -- the corner will not serve the book yet (a
            # transition still settling). Both are "ask again next tick"; the
            # phase timeout is the bound, and a DEFER here must NOT propagate,
            # since the runner would hand the tick back to a DRIVING state that
            # would drive the toon further into wherever it is.
            return HandlerResult.busy(
                release_keys=True, detail=self._status("asking the book")
            )
        reading = getattr(getattr(self._identifier, "result", None), "landing", None)
        if reading is None:
            return self._identify_gave_up("the map page did not read", now)
        where = getattr(reading, "where", None) or "somewhere unnamed"
        key = None
        if self.area_key_fn is not None:
            try:
                key = self.area_key_fn(reading)
            except Exception:                 # pragma: no cover - defensive
                key = None
        if key is not None and key == snapshot.area_graph:
            # Same zone: the black screen was a doorway after all, and the toon
            # is inside a building on the street it was already driving.
            return self._it_is_a_door(f"still in {where} - a door", now)
        # A DIFFERENT zone -- or one with no graph at all, which is the same
        # news and worse. Walking 180 out of a tunnel mouth is not the way back
        # from here, and pretending otherwise is what spends the escalation.
        # "Recovered, but somewhere else" is a first-class outcome: the runner
        # records the area and ACQUIRING replans from it, and when the area is
        # unworkable the loop's own gate answers that.
        self.zone_verdict = self.TUNNEL
        return HandlerResult.done(
            f"door recovery: the book says {where}, not "
            f"{snapshot.area_graph or 'the area the runner believed'} - "
            "a tunnel, not a door",
            reset_graph=key,
            reset_area=where,
        )

    def _read_crossing(self):
        """This episode's geometric verdict, captured ONCE at entry.

        Only a WRONG verdict counts.  The detector publishes one on every
        black screen it judges, EXPECTED ones included, and it keeps the last
        one for ever -- so reading it live would let a legitimate arrival from
        five minutes ago answer for an episode some other route into
        RECOVER_DOOR started.  Pinning it to ``enter`` is what makes "the
        detector fired the anomaly this handler was entered for" true rather
        than merely usually true.
        """
        if self.crossing_fn is None:
            return None
        try:
            crossing = self.crossing_fn()
        except Exception:                     # pragma: no cover - defensive
            return None
        return crossing if getattr(crossing, "wrong", False) else None

    def _crossing(self):
        return self._episode_crossing

    def _it_is_a_tunnel(self, entrance, snapshot: TickSnapshot) -> HandlerResult:
        """Settled by geometry: the toon is in another zone entirely.

        There is nothing to walk back out of -- a tunnel is a journey, not a
        doorway -- so the recovery is to say WHERE the toon is and let the
        runner replan from there.  Two answers, and the difference is the one
        the user asked for:

        * a zone the run can drive (``dest_area_fn`` resolves it to a
          graphs.json key) -> ``reset_graph`` names it, ACQUIRING's
          reconciliation moves the leg pointer onto it or, failing that, the
          runner returns to the playground and the task replans;
        * a zone it cannot (Goofy Speedway, another neighbourhood) -> the key
          is None and only the NAME is reported, which is what the loop's
          ``area_is_workable`` gate turns into the escape teleport and, once
          that budget is spent, a loud stand-down.

        Reported as DONE rather than ESCALATE deliberately: the toon is safe
        and located, and escalating would spend a ~40 s book reset before
        anyone had even looked at whether one was needed.
        """
        self.zone_verdict = self.TUNNEL
        dest = entrance.dest_key
        key = None
        if dest and self.dest_area_fn is not None:
            try:
                key = self.dest_area_fn(dest)
            except Exception:                 # pragma: no cover - defensive
                key = None
        where = entrance.name or dest or "somewhere unnamed"
        known = " -- replanning from there" if key else " -- nowhere the run can drive"
        return HandlerResult.done(
            f"door recovery: that was {entrance.describe()}, not "
            f"{snapshot.area_graph or 'the way the leg was going'}{known}",
            reset_graph=key,
            reset_area=where,
        )

    def _it_is_a_door(self, detail: str, now: float) -> HandlerResult:
        """Settled: a building on the street the runner already believed.

        Publishing the verdict is what releases the executor's takeover, and
        if it is taking over then this handler must go quiet. Running the 180
        underneath it is not merely redundant, it is the bug this phase was
        added for: the executor claims the tick, so the turn command is never
        applied and the toon never moves -- while this handler's 8 s turn
        timeout runs anyway and escalates the whole thing into a book reset,
        out from under a recovery that was working. Live 2026-08-07, twice:
        369 consecutive RECOVER_DOOR ticks with every key False, the heading
        frozen at 180.000, and "door recovery: 180 turn timed out".
        """
        self.zone_verdict = self.DOOR
        hand_over = False
        if self.hand_over_fn is not None:
            try:
                hand_over = bool(self.hand_over_fn())
            except Exception:             # pragma: no cover - defensive
                hand_over = False
        self._goto(self.HANDED_OVER if hand_over else self.TURN_180, now)
        tail = " - the visit takes it from here" if hand_over else ", walking out"
        return HandlerResult.busy(
            release_keys=True, detail=self._status(detail + tail)
        )

    def _step_handed_over(
        self, snapshot: TickSnapshot, now: float
    ) -> HandlerResult:
        """Stand down: somebody else is driving this recovery.

        BUSY forever and deliberately no timeout of its own. The bound is the
        executor's -- ``indoor_visit``'s give-up clock escalates into the same
        book reset this handler would have -- and a second clock racing it is
        exactly what produced a reset on top of a working recovery.
        """
        return HandlerResult.busy(
            release_keys=True,
            detail=self._status("handed to the wrong-door visit"),
        )

    def _identify_gave_up(self, why: str, now: float) -> HandlerResult:
        # DOOR is the default whenever the book cannot say, because it is what
        # this handler assumed before it could ask at all.
        return self._it_is_a_door(f"could not identify the zone ({why})", now)

    def _step_turn(self, snapshot: TickSnapshot, now: float) -> HandlerResult:
        target = self._target_heading()
        if snapshot.heading is not None:
            # signed_angle_error is space-agnostic: game-heading in, positive
            # means steer LEFT (adding the constant math offset to both angles
            # cancels), so we drive on game headings directly.
            error = signed_angle_error(target, snapshot.heading)
            if abs(error) <= self.turn_tolerance_deg:
                self._goto(self.WALK_OUT, now)
                return HandlerResult.busy(
                    release_keys=True, detail=self._status("aligned")
                )
            self._turn_left = error > 0.0
            command = _turn_command(self._turn_left, error)
        else:
            # Heading momentarily lost mid-turn: keep rotating the same way.
            command = _turn_command(self._turn_left, 0.0)
        if self._elapsed(now) >= self.turn_timeout_s:
            return HandlerResult.escalate(
                "door recovery: 180 turn timed out"
            )
        return HandlerResult.busy(
            release_keys=False, command=command, detail=self._status()
        )

    def _step_walk_out(
        self, snapshot: TickSnapshot, now: float
    ) -> HandlerResult:
        if snapshot.black_screen:
            # Walked back out through the door: a new transition is starting.
            self._goto(self.WAIT_STREET, now)
            return HandlerResult.busy(
                release_keys=True, detail=self._status("exiting")
            )
        if self._elapsed(now) >= self.walk_timeout_s:
            if self._walk_attempts < self.max_walk_retries:
                # Re-aim on the 180 target and try walking out once more.
                self._walk_attempts += 1
                self._goto(self.TURN_180, now)
                return HandlerResult.busy(
                    release_keys=True, detail=self._status("re-aiming")
                )
            return HandlerResult.escalate(
                "door recovery: never found the door out"
            )
        return HandlerResult.busy(
            release_keys=False,
            command=_forward_command(),
            detail=self._status(),
        )

    def _step_wait_street(
        self, snapshot: TickSnapshot, now: float
    ) -> HandlerResult:
        if not snapshot.black_screen:
            # Back on the street: hand control to the runner, which re-enters
            # ACQUIRING and replans the current leg.
            return HandlerResult.done("door recovery: back on the street")
        if self._elapsed(now) >= self.street_timeout_s:
            return HandlerResult.escalate(
                "door recovery: street never loaded after walking out"
            )
        return HandlerResult.busy(release_keys=True, detail=self._status())
