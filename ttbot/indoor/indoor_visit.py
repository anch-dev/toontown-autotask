"""The indoor half of a building visit, from the doormat and back to it.

Two flows walk the toon through a door and have to get it out again -- the
gag-shop restock detour (:class:`preflight.RestockTrip`) and a task's building
visit (:mod:`task_executor`).  This is the state machine both drive.  What is
left for the user is the part the bot has no business doing: **the dialogue and
the shop UI**.

The sequence, and every step of it exists for a reason:

  ENTERING     the door blackout is on screen / clearing.  Controls off.
  CAMERA       press Tab five times.  The default camera is a poor angle for
               reading the F1 panel indoors, and *everything* downstream is a
               coordinate read -- which interior this is, the route to the NPC,
               and the panel-occlusion trick that spots the conversation
               ending.  So it happens FIRST, before the toon moves a step.
  LOCATING     wait for a real coordinate lock and identify which interior the
               toon walked into by matching the pose against the candidates'
               recorded spawn points (:func:`match_interior`).  Nothing has
               moved yet, which is what makes the match meaningful -- and is
               also why a refusal is RETRIED rather than obeyed: the toon is
               standing still, so asking again next tick is free, and this is
               the worst moment in the run to trust one frame (the pose has
               just come back from a zone change and a camera change).  The
               timeout is what gives up, and it gives up softly: see
               :meth:`IndoorVisit._step_locating`.
  APPROACHING  the caller has loaded the walk-to-the-NPC mission and the runner
               is driving it.
  AT_NPC       parked in front of the NPC with the controls off, working the
               NPC's own UI through :mod:`npc_interaction` -- the speech
               balloons, the task panel, the shop counter.  An NPC that puts
               nothing up is BUMPED AGAIN: see :data:`BACK_OFF`.
  LEAVING      the conversation is over; the caller has loaded the exit mission
               and the runner is driving back to the door.
  EXITED       the door blackout has been crossed and confirmed.  The camera is
               put back (Tab three more times, completing the cycle) and the
               caller may re-read gags / tasks.

**How "the conversation is over" is known: the UI itself.**  It used to be the
F1 coordinate panel -- the UI covers the readout, so the readout coming back is
the UI closing -- and that turned out to be true of exactly ONE of the three
NPC screens.  The gag shop's grid does cover it.  The task panel is anchored at
x 5..300 while the readout sits at x 411..537, so it never touched it.  And
``reference_ui/indoor_ui/dialogue_bubble_with_coord_bubble.png`` shows a
dialogue balloon up with the coordinate panel *fully readable beside it*: an
NPC who only talks -- which is every VISIT and every DELIVER -- produced no
signal at all, and the bot waited at the counter until a human came along.  The
same capture shows the trick failing the other way too, the balloon sitting ON
the readout's ROI while the real panel had drifted to a corner.

So the UI is now READ (`indoor_ui`) and acted on (:mod:`npc_interaction`), and
the conversation ends when nothing actionable has been on screen for a few
seconds having seen at least one thing.

**The coordinate watcher is kept, demoted to a fallback.**  It runs only while
:mod:`npc_interaction` has recognised nothing at all -- an NPC whose screen this
bot has never been shown, where "the readout went away and came back" is still
better than nothing, and where it is exactly what the bot did before.  Once a
UI has been recognised the fallback is suppressed, because then a momentary
coordinate dropout is noise and the UI is evidence.

**Dead reckoning must not be believed by that fallback.**  ``dead_reckoning``
exists to report a pose while the panel is unreadable, which is precisely what
:class:`NpcInteractionWatcher` reads -- so the caller passes the *screen's*
answer (``coordinates_ready and not dead_reckoned``, i.e.
``CoordinateFix.real_ready``) and never the bridged one.  This is the third
consumer that must see through the bridge; the other two are named in
CLAUDE.md.

**An NPC that says nothing is BUMPED AGAIN before anything is given up on.**
A toon talks to an NPC by walking into it, and an NPC already serving ANOTHER
player answers that bump with nothing at all -- no balloon, no panel, no
occluded readout.  Every signal this module has is absent, so the visit used
to park in AT_NPC with the dashboard showing the approach mission's
``MISSION COMPLETE`` until the give-up clock below spent a whole
return-to-playground reset on it (and, once the reset budget was gone, until a
human noticed).  The gag shop has the same shape for the same reason: two
counters however many toons are in the room.  So a silent NPC now gets
:data:`BACK_OFF` -- reverse out of the NPC's collision for
``back_off_s`` -- and then the ordinary :data:`APPROACH` again, up to
``max_npc_retries`` times.  It is the cheap answer tried before the expensive
one, exactly as :mod:`unstick_recovery` is tried before the book reset.

Two bounds on the reverse are not negotiable.  The exit door sits **19-22
units behind the NPC** in every shipped interior, the exit watcher runs in
every phase, and a bot-driven blackout would be indistinguishable from the
user's own walk out -- i.e. it would confirm a walk-out that never happened and
ACK a task the toon never did.  So the reverse stops at the earliest of its
clock, ``back_off_units`` of measured displacement, and ``doormat_keepout``
units from the interior's own recorded spawn (which IS the doormat).

**Everything degrades to "wait for the user" -- unless the caller opts into
the escalation.**  An interior nobody has graphed, a spawn that matches
nothing, a coordinate lock that never comes, a route that will not build --
each of them parks the bot exactly where the old code parked it, and the
user's own walk back out still ends the visit, because the exit watcher runs
in every phase from ENTERING onwards.  A caller that passes ``give_up_s``
(the task executor, for its unattended runs) additionally gets one
:data:`ESCALATE` once such a park has stood that long with no evidence of
progress -- its cue to ask for the book's return-to-playground reset instead
of waiting for a user who may not be there.  The camera is still restored on
the way out in all of them: the bot pressed Tab, so it owes the three presses
back.  A caller that tears the machine down for that reset must take the debt
with it -- the teleport leaves the building without ever crossing the door,
so :data:`CAMERA_OUT` never fires -- which is what :attr:`IndoorVisit.camera_owed`
is for: read it before dropping the machine, and pay the
:data:`CAMERA_OUT_PRESSES` back once the teleport has landed.

Pure and clock-injected like :mod:`building_exit`, which it owns one of: feed
it a tick and apply the action it returns.  Stdlib only -- the spawn table is
handed in already loaded (``graph_io.interior_candidates``) rather than read
here -- so it unit-tests with no game, no cv2 and no graphs.
"""

from __future__ import annotations

from math import dist
from typing import Any, Mapping, Optional

from ttbot.indoor import npc_interaction
from ttbot.indoor.building_exit import BuildingExitWatcher

# Phases.
ENTERING = "ENTERING"
CAMERA = "CAMERA"
LOCATING = "LOCATING"
APPROACHING = "APPROACHING"
AT_NPC = "AT_NPC"
LEAVING = "LEAVING"
EXITED = "EXITED"

# What the caller should do about this tick.  Each of the five non-WAIT actions
# is an EDGE and fires exactly once.
WAIT = "WAIT"                # nothing; stay parked or keep driving
CAMERA_IN = "CAMERA_IN"      # tap Tab `CAMERA_IN_PRESSES` times
APPROACH = "APPROACH"        # load the walk-to-the-NPC mission (see `interior`)
LEAVE = "LEAVE"              # load the exit mission
CAMERA_OUT = "CAMERA_OUT"    # tap Tab `CAMERA_OUT_PRESSES` times
DONE = "DONE"                # confirmed back outside; the visit is over
# Hold the BACK key for this tick: the NPC answered the bump with nothing, so
# reverse out of it and walk in again.  Unlike the five edges above this one
# repeats -- it is raised on every tick of the reverse, so the caller's key is
# released simply by it no longer being asked for -- and it is always followed
# by an ordinary `APPROACH`.
BACK_OFF = "BACK_OFF"
# The visit is HOPELESS -- parked with no way forward -- and has been for
# `give_up_s`: ask the caller for its recovery (the book's return to the
# playground).  Raised at most once, and only when the caller opted in
# (`give_up_s` is None by default, which keeps every park a wait-for-the-user
# exactly as before).  A caller that ignores it loses nothing: the machine
# latches and the visit parks as it always did.
ESCALATE = "ESCALATE"

# The NPC's own UI, relayed verbatim from `npc_interaction` so there is exactly
# one vocabulary for them -- the same trick `preflight` plays with the camera
# and mission actions above.  Unlike those, these can repeat: an NPC has as
# many lines as it likes.
ADVANCE_DIALOGUE = npc_interaction.ADVANCE_DIALOGUE
CHOOSE_TASK = npc_interaction.CHOOSE_TASK
BUY_GAGS = npc_interaction.BUY_GAGS
UI_ACTIONS = (ADVANCE_DIALOGUE, CHOOSE_TASK, BUY_GAGS)

# The camera cycle.  Five presses from the default reaches the angle that reads
# well indoors; three more come back round to the default for the street.
CAMERA_KEY = "tab"
CAMERA_IN_PRESSES = 5
CAMERA_OUT_PRESSES = 3
# The key a :data:`BACK_OFF` holds. Named here beside the camera key for the
# same reason: the caller presses it, but there is one vocabulary for what this
# machine asks for and this module is where it is spelled.
BACK_KEY = "down"

DEFAULT_OPEN_HOLD_S = 1.5
DEFAULT_CLOSE_HOLD_S = 1.0
# How long the loading screen must have been gone before the camera keys are
# sent. Keys pressed into a load screen are simply dropped, and a dropped press
# does not just lose the angle -- it leaves the camera an ODD number of steps
# round an 8-cycle, so the restore on the way out lands somewhere else again.
DEFAULT_CAMERA_SETTLE_S = 1.0
# How long to wait for the panel to read before giving up on identifying the
# interior. Generous: this is the first read after a zone change and a camera
# change, and failing it costs the user the whole indoor drive.
DEFAULT_LOCATE_TIMEOUT_S = 12.0
# How long a HOPELESS park may stand before :data:`ESCALATE` is raised, when
# the caller opts in.  Hopeless means one of: the interior could not be
# identified / routed at all, the exit route failed after a finished
# conversation, or the toon is parked at the NPC and NOTHING has ever been
# seen -- no UI recognised and the coordinate panel never once occluded.  The
# clock clears the moment any of that evidence appears, so the floor only has
# to beat the few seconds a real NPC takes to put its first screen up.
DEFAULT_GIVE_UP_S = 30.0
# -- bumping a silent NPC again (see :data:`BACK_OFF`) ---------------------
# How long the toon may stand at the NPC with NOTHING recognised and the
# coordinate panel never once occluded before it reverses and walks in again.
# Only has to beat the few seconds a real NPC takes to put its first screen up;
# a screen that IS up (either channel) suspends the whole cycle.
DEFAULT_NPC_RETRY_AFTER_S = 5.0
# How long the back key is held. The user's number, and backwards walking is
# well under half of the measured 20.5 units/s forward, so this is a handful of
# units -- comfortably clear of the 2.5-unit arrival radius the re-approach
# has to walk back through, and nowhere near the ~19 units to the door.
DEFAULT_BACK_OFF_S = 1.5
# ...but the clock is not trusted on its own. Backwards speed is not measured
# and a lagging client can walk further per second than any constant here
# assumes, so the reverse also ends on measured displacement.
DEFAULT_BACK_OFF_UNITS = 8.0
# ...and it ends early anywhere near the interior's spawn point, which for a
# door that NAMES its interior is literally the doormat (`interior_spawn`
# falls back to the exit node) and for an NPC layout is ~3.5 units off it.
# Reversing THROUGH the exit door would be read as the user walking out --
# the exit watcher cannot tell the two apart -- and would ack a task the toon
# never did. Measured spawn-to-NPC over the shipped interiors: gagshop 18.9,
# indoor0 15.8, indoor1 16.0, indoor2 18.8, toonhq 39.9. So this leaves at
# least ~9.8 units to reverse into, everywhere.
DEFAULT_DOORMAT_KEEPOUT = 6.0
# How many times to bump the NPC again before this stops being a busy NPC and
# starts being a broken visit (the give-up clock below, then the caller's
# reset). Three costs ~20 s, against ~40 s for one reset that walks the whole
# way back.
DEFAULT_MAX_NPC_RETRIES = 3
# A spawn further than this from every candidate is not one of them.
DEFAULT_MAX_SPAWN_DISTANCE = 12.0
# The nearest candidate must beat the runner-up by this much. indoor0 and
# indoor1 sit 4.2 units apart, so this is the real constraint on the match, not
# the distance cap above.
DEFAULT_SPAWN_MARGIN = 2.0
# How far a NAMED door's interior may be from the pose before even a door that
# answered the question outright is disbelieved. Deliberately far looser than
# `DEFAULT_MAX_SPAWN_DISTANCE`: this is not adjudicating between layouts, it is
# catching "the toon is not in this building at all". Measured on Toon HQ,
# whose door names `toonhq`: a good visit reads 8.5 units from the recorded
# spawn, and the live miss of 2026-08-05 (FM-67) read 89.8.
NAMED_DOOR_MAX_SPAWN_DISTANCE = 40.0


def match_interior(
    position: tuple[float, float],
    spawns: Mapping[str, tuple[float, float]],
    *,
    max_distance: float = DEFAULT_MAX_SPAWN_DISTANCE,
    margin: float = DEFAULT_SPAWN_MARGIN,
) -> tuple[Optional[str], str]:
    """Which interior is the toon standing in?  ``(graph key or None, why)``.

    A street's buildings share a handful of interior layouts rather than having
    one graph each, so the door cannot say which one it leads to -- but each
    layout drops the toon on a different spot, and the toon has not moved yet.
    Nearest recorded spawn wins.

    Two refusals, and they are refusals of DIFFERENT strengths -- the caller
    treats them differently and this function is where the distinction is
    made.  A pose further than ``max_distance`` from every candidate is in some
    building nobody graphed, and the nearest of a set that does not contain the
    answer is a different room: that one is final.  A pose that fails to beat
    the runner-up by ``margin`` is AMBIGUOUS -- the layouts are close enough
    together for that to be a live risk rather than a theoretical one -- and
    that is a statement about CONFIDENCE, so the caller retries it and
    eventually drives the nearest anyway rather than parking forever
    (:meth:`IndoorVisit._step_locating`).  Pass ``margin=0.0`` to ask the
    nearest-wins question directly.

    A single candidate is very nearly returned without a check: a door that
    names its interior has already answered the question, and no ORDINARY
    coordinate read should be able to talk the bot out of it. But "ordinary"
    has a limit, and FM-67 found it -- a black-screen transition that was not
    that door at all (the toon crossed a tunnel into Goofy Speedway) adopted
    `toonhq` on a pose **89.8 units** from its recorded spawn, drove an indoor
    mission in the wrong zone, and left the run somewhere no recovery could
    reach. So the named answer still wins every argument a real read can start
    -- a good Toon HQ visit reads 8.5 units off -- and loses only when the pose
    says the toon is not in the building at all.
    """
    if not spawns:
        return None, "no graphed interior for this door"
    if len(spawns) == 1:
        only = next(iter(spawns))
        gap = dist(position, spawns[only])
        if gap > NAMED_DOOR_MAX_SPAWN_DISTANCE:
            return None, (
                f"the door names {only}, but the toon spawned {gap:.1f} units "
                f"from its doormat - this is not that building"
            )
        return only, f"the door leads to {only}"
    ranked = sorted(
        ((dist(position, spawn), key) for key, spawn in spawns.items()),
    )
    best_distance, best = ranked[0]
    if best_distance > max_distance:
        return None, (
            f"spawned {best_distance:.1f} units from the nearest known "
            f"interior ({best}) - this layout is not graphed"
        )
    runner_up_distance, runner_up = ranked[1]
    if runner_up_distance - best_distance < margin:
        return None, (
            f"cannot tell {best} ({best_distance:.1f}) from {runner_up} "
            f"({runner_up_distance:.1f}) - the spawns are too close to call"
        )
    return best, f"spawned {best_distance:.1f} units from {best}"


class NpcInteractionWatcher:
    """Spot an NPC/shop UI opening and closing, via the coordinate panel.

    A three-state edge detector over one boolean.  It reports the *closing*
    edge and only once, because that is the only moment the caller acts on;
    everything before it is "keep waiting" and everything after is "already
    reported".

      BEFORE    standing at the NPC, panel readable, nothing has started.
      TALKING   the panel has been gone for ``open_hold_s`` -- a UI is up.
      FINISHED  it has been back for ``close_hold_s`` -- the UI closed.

    A black screen is not evidence either way (it is a door crossing, which the
    exit watcher owns), so it freezes the machine rather than feeding it: a
    blackout reads as "panel gone", and counting it would report a conversation
    the toon walked away from.
    """

    BEFORE = "BEFORE"
    TALKING = "TALKING"
    FINISHED = "FINISHED"

    def __init__(
        self,
        *,
        open_hold_s: float = DEFAULT_OPEN_HOLD_S,
        close_hold_s: float = DEFAULT_CLOSE_HOLD_S,
    ) -> None:
        self.open_hold_s = open_hold_s
        self.close_hold_s = close_hold_s
        self.phase = self.BEFORE
        self._since: Optional[float] = None

    @property
    def talking(self) -> bool:
        return self.phase == self.TALKING

    def update(
        self, now: float, *, coords_ready: bool, black_screen: bool = False
    ) -> bool:
        """Feed one tick; True on the single tick the UI is seen to close."""
        if self.phase == self.FINISHED:
            return False
        if black_screen:
            self._since = None
            return False
        # BEFORE waits for the panel to GO, TALKING for it to come BACK.
        wanted = self.phase == self.TALKING
        if bool(coords_ready) != wanted:
            self._since = None
            return False
        if self._since is None:
            self._since = now
        held = now - self._since
        if self.phase == self.BEFORE:
            if held >= self.open_hold_s:
                self.phase = self.TALKING
                self._since = None
            return False
        if held >= self.close_hold_s:
            self.phase = self.FINISHED
            self._since = None
            return True
        return False


class IndoorVisit:
    """Camera, identify, walk in, wait, walk out, camera back.

    ``candidates`` is ``{interior graph key: expected spawn point}`` from
    :func:`graph_io.interior_candidates` -- one entry for a door that names its
    interior, several for an NPC building, none at all for a building nobody
    has graphed (in which case the bot still fixes the camera and still waits,
    it just never drives).

    ``outside_graph`` is where the toon lands when it walks back out -- the
    graph the door was on.  Entering set ``CurrentArea`` to the interior (the
    door leg's transition did it, exactly as a tunnel would), and nothing
    unsets it: the exit mission ends in DONE rather than in another leg, so
    without this the bot would still believe it was standing in the gag shop
    while driving down a street.  The caller feeds it back to
    ``MissionRunner.adopt_area`` on the confirmed exit.
    """

    def __init__(
        self,
        candidates: Optional[Mapping[str, tuple[float, float]]] = None,
        *,
        outside_graph: Optional[str] = None,
        exit_confirm_s: float = 1.5,
        open_hold_s: float = DEFAULT_OPEN_HOLD_S,
        close_hold_s: float = DEFAULT_CLOSE_HOLD_S,
        camera_settle_s: float = DEFAULT_CAMERA_SETTLE_S,
        locate_timeout_s: float = DEFAULT_LOCATE_TIMEOUT_S,
        max_spawn_distance: float = DEFAULT_MAX_SPAWN_DISTANCE,
        spawn_margin: float = DEFAULT_SPAWN_MARGIN,
        expect_ui: Optional[str] = None,
        npc_ui: Optional[Any] = None,
        give_up_s: Optional[float] = None,
        auto_leave_s: Optional[float] = None,
        max_npc_retries: int = DEFAULT_MAX_NPC_RETRIES,
        npc_retry_after_s: float = DEFAULT_NPC_RETRY_AFTER_S,
        back_off_s: float = DEFAULT_BACK_OFF_S,
        back_off_units: float = DEFAULT_BACK_OFF_UNITS,
        doormat_keepout: float = DEFAULT_DOORMAT_KEEPOUT,
    ) -> None:
        self.candidates = dict(candidates or {})
        self.outside_graph = outside_graph
        self.camera_settle_s = camera_settle_s
        self.locate_timeout_s = locate_timeout_s
        self.max_spawn_distance = max_spawn_distance
        self.spawn_margin = spawn_margin
        # None keeps every give-up a park-for-the-user, today's behaviour and
        # the default; the task executor opts in (see :data:`ESCALATE`).
        self.give_up_s = give_up_s
        # Turn round and walk out this many seconds after reaching the NPC,
        # without waiting for a conversation.  None (the default) is the real
        # behaviour: a genuine VISIT is COMPLETED by the NPC's dialogue, so
        # leaving early would abandon the task.  An INJECTED task has no such
        # dialogue -- the game was never told the toon owes this NPC anything,
        # so no panel and no balloon ever appear -- and the machine would sit
        # in AT_NPC until `give_up_s` escalated it into a book reset.  A
        # scripted visit is a NAVIGATION test: reaching the NPC is the whole
        # result, and walking back out is how the test ends.
        self.auto_leave_s = auto_leave_s
        self._at_npc_since: Optional[float] = None
        # Bumping a silent NPC again (:data:`BACK_OFF`).  ON by default, in
        # both callers, because an occupied NPC is not a task-visit problem --
        # the gag shop has two counters however many toons are in the room.
        # `max_npc_retries=0` is the old park-and-wait behaviour exactly.
        self.max_npc_retries = max_npc_retries
        self.npc_retry_after_s = npc_retry_after_s
        self.back_off_s = back_off_s
        self.back_off_units = back_off_units
        self.doormat_keepout = doormat_keepout
        # How many bumps have been spent, and whether one is in progress.
        # Public: the caller logs the count, and only the caller knows the
        # difference between a quiet console and a bot that has hung.
        self.npc_retries = 0
        self._backing_since: Optional[float] = None
        self._backing_from: Optional[tuple[float, float]] = None

        self.phase = ENTERING
        self.interior: Optional[str] = None    # decided in LOCATING
        self.reason = ""                       # why, for the log/dashboard
        # How many poses LOCATING actually got to judge. Separates "the panel
        # never came back" from "it came back and I could not place it", which
        # are fixed in completely different places.
        self.reads = 0
        self._last_position: Optional[tuple[float, float]] = None
        # What the NPC is expected to put up, from the task that sent the toon
        # here.  Handed to the caller's `indoor_ui.identify` as a detector
        # ordering hint and nothing more -- see :attr:`expect_ui`.
        self.expect_ui = expect_ui
        self.npc_ui = npc_ui if npc_ui is not None else \
            npc_interaction.NpcInteraction(expect=expect_ui)
        # Where an :data:`ADVANCE_DIALOGUE` should land, for the tick it is
        # raised on.
        self.click_point: Optional[tuple[int, int]] = None
        # The fallback, for an NPC whose screen `indoor_ui` cannot name.
        self.npc = NpcInteractionWatcher(
            open_hold_s=open_hold_s, close_hold_s=close_hold_s
        )
        self.exit_watcher = BuildingExitWatcher(confirm_s=exit_confirm_s)
        # The toon is already inside, mid-entry-blackout: the NEXT crossing is
        # the way out, whoever drives it.
        self.exit_watcher.arm()
        self._clear_since: Optional[float] = None
        self._locating_since: Optional[float] = None
        self._camera_restored = False
        # The exit route died AFTER a finished conversation (abandon_exit).
        # Public because the caller's recovery reads it: a visit in this state
        # is COMPLETE bar the walk-out, so a book teleport that carries the
        # toon home has finished it rather than interrupted it.
        self.exit_route_failed = False
        # The give-up clock (see :data:`ESCALATE`): since when the AT_NPC park
        # has been hopeless, and whether the one-shot escalation already fired.
        self._hopeless_since: Optional[float] = None
        self._escalated = False
        # Set for the one tick a phase boundary is crossed, so the caller can
        # put :meth:`describe` on the console. Every give-up route through this
        # machine parks silently otherwise -- it reports its reason to
        # ``describe()`` and nothing else -- and a bot that stops driving
        # without saying why is indistinguishable from a bot that hung.
        self.phase_changed = False

    # -- what the caller shows ---------------------------------------------

    @property
    def leaving(self) -> bool:
        return self.phase == LEAVING

    @property
    def approaching(self) -> bool:
        return self.phase == APPROACHING

    @property
    def exited(self) -> bool:
        return self.phase == EXITED

    @property
    def driving(self) -> bool:
        """Is the RUNNER driving a mission this machine asked for?

        The caller hands those ticks back to the live loop instead of parking:
        walking to the NPC and walking back out are ordinary planned missions.
        """
        return self.phase in (APPROACHING, LEAVING)

    @property
    def camera_owed(self) -> bool:
        """Was the camera switched to the indoor angle and never switched back?

        True from the tick :data:`CAMERA_IN` was raised (the ENTERING ->
        CAMERA edge) until :meth:`_finish` has raised :data:`CAMERA_OUT`.
        For the caller that tears this machine down mid-visit -- the
        return-to-playground reset, which teleports the toon out without ever
        crossing the door -- the Tab presses are a debt the teleport does not
        cancel: the camera cycle is client state, not zone state, so the toon
        lands in the playground still :data:`CAMERA_OUT_PRESSES` short of the
        default angle.
        """
        return self.phase != ENTERING and not self._camera_restored

    @property
    def backing_off(self) -> bool:
        """Is the toon reversing out of a silent NPC this tick?"""
        return self._backing_since is not None

    @property
    def wants_ui(self) -> bool:
        """Should the caller scan this frame for an NPC UI?

        Only while parked at an NPC the bot actually reached, and only while
        :mod:`npc_interaction` is still interested.  The scan walks every white
        blob in the frame (~10 ms), so it is not something to run down a
        street: this property is what keeps it off the driving path entirely.
        """
        return (self.phase == AT_NPC and self.interior is not None
                and self.npc_ui.active)

    def describe(self) -> str:
        """One line for the dashboard's task-phase row."""
        if self.phase == ENTERING:
            return "inside - settling"
        if self.phase == CAMERA:
            return "inside - fixing the camera"
        if self.phase == LOCATING:
            return "inside - working out which building this is"
        if self.phase == APPROACHING:
            if self.npc_retries:
                return (
                    f"walking into the NPC again "
                    f"({self.npc_retries}/{self.max_npc_retries})"
                )
            return f"walking to the NPC in {self.interior}"
        if self.phase == LEAVING:
            return "walking back out"
        if self.phase == EXITED:
            return "back outside"
        if self.interior is None:
            # Never identified: the bot cannot drive, so say so rather than
            # promise a walk-out that is not coming.
            return f"inside - {self.reason or 'cannot navigate'}; walk out when done"
        if self.backing_off:
            return (
                "at the NPC - no answer; backing off to try again "
                f"({self.npc_retries + 1}/{self.max_npc_retries})"
            )
        if self.npc_ui.seen_any or not self.npc_ui.active:
            # The UI machine has something to say, or has stood down and its
            # reason is the only actionable thing on the screen.
            return self.npc_ui.describe()
        if self.npc.talking:
            return "at the NPC - go ahead, I'll leave when you're done"
        return "at the NPC - talk to them, I'll walk out after"

    # -- giving up, without giving up on the visit --------------------------

    def abandon_approach(self) -> None:
        """The walk-in mission would not load: wait at the door instead."""
        if self.phase == APPROACHING:
            self.phase = AT_NPC
            self.interior = None
            self.reason = "could not route to the NPC"

    def abandon_exit(self) -> None:
        """The exit mission would not load -- go back to waiting.

        The visit is not failed by this: the user is standing right there and
        can walk out by hand, which the exit watcher still catches.  The NPC
        watcher stays FINISHED, so :data:`LEAVE` is never offered a second time
        and the caller cannot loop on a route it has already refused.
        """
        if self.phase == LEAVING:
            self.phase = AT_NPC
            self.reason = "could not route back to the door"
            self.exit_route_failed = True

    @property
    def conversation_over(self) -> bool:
        """Did either machine actually see the conversation END?"""
        return (
            self.npc_ui.finished
            or self.npc.phase == NpcInteractionWatcher.FINISHED
        )

    # -- the tick ----------------------------------------------------------

    def update(
        self,
        now: float,
        *,
        coords_ready: bool,
        black_screen: bool = False,
        position: Optional[tuple[float, float]] = None,
        mission_done: bool = False,
        reading: Any = None,
    ) -> str:
        """Feed one tick and get the action for it.

        ``coords_ready`` is the SCREEN's lock (never the dead-reckoning
        bridge's); ``position`` the pose behind it; ``mission_done`` says the
        runner has finished whatever mission this machine last asked for.
        ``reading`` is an `indoor_ui.UiReading` for this frame, or None for "I
        did not look" -- which is NOT the same as "nothing was there", and
        :meth:`npc_interaction.NpcInteraction.update` is careful about the
        difference.  Ask :attr:`wants_ui` whether it is worth producing.

        The exit watcher is fed FIRST and in EVERY phase, which is what makes
        the user's own walk-out work at any moment -- while the camera is being
        fixed, during the wait, or with the bot already driving to the door.
        Only after it has declined does the rest of the sequence get a say.
        """
        before = self.phase
        action = self._step(now, coords_ready, black_screen, position,
                            mission_done, reading)
        self.phase_changed = self.phase != before
        return action

    def _step(
        self,
        now: float,
        coords_ready: bool,
        black_screen: bool,
        position: Optional[tuple[float, float]],
        mission_done: bool,
        reading: Any = None,
    ) -> str:
        if self.phase == EXITED:
            return DONE
        if self.exit_watcher.update(now, black_screen):
            return self._finish()
        if self.phase == ENTERING:
            return self._step_entering(now, black_screen)
        if self.phase == CAMERA:
            return self._step_camera(now)
        if self.phase == LOCATING:
            return self._step_locating(now, coords_ready, position)
        if self.phase == APPROACHING:
            if mission_done:
                self.phase = AT_NPC
                # Re-arm the patience clock: this is a fresh bump, whether it
                # is the first arrival or a retry walking back in.
                self._at_npc_since = None
            return WAIT
        if self.phase == LEAVING:
            return WAIT
        return self._step_at_npc(now, coords_ready, black_screen, reading,
                                 position)

    def _step_entering(self, now: float, black_screen: bool) -> str:
        """Wait out the loading screen, then ask for the camera change."""
        if black_screen:
            self._clear_since = None
            return WAIT
        if self._clear_since is None:
            self._clear_since = now
        if now - self._clear_since < self.camera_settle_s:
            return WAIT
        self.phase = CAMERA
        return CAMERA_IN

    def _step_camera(self, now: float) -> str:
        """The keys have been sent; give the camera a moment, then look."""
        self.phase = LOCATING
        self._locating_since = now
        return WAIT

    def _step_locating(
        self,
        now: float,
        coords_ready: bool,
        position: Optional[tuple[float, float]],
    ) -> str:
        """Identify the interior from the pose after the camera change.

        **A refused match is retried, not obeyed.**  The toon is standing
        perfectly still, so asking again next tick costs nothing -- and this is
        the worst moment in the whole run to trust a single frame: the pose has
        just come back from a zone change AND a camera change, and the two
        closest layouts (``indoor0``/``indoor1``) are only 4.2 units apart, so
        one noisy read is enough to land inside ``spawn_margin`` and read as
        "cannot tell these two apart".  Committing to the first frame let that
        one read kill the indoor drive for the whole visit.  A pose that is
        GENUINELY ambiguous stays ambiguous and the timeout below is what gives
        up -- which is the same outcome, just no longer reachable by accident.

        **A timeout takes the nearest spawn anyway, if it ever read one.**  The
        margin is a CONFIDENCE test, and failing it forever is a worse answer
        than a low-confidence one: ``indoor0`` and ``indoor1`` are 4.2 units
        apart, so the margin leaves only 1.1 units of room, and a toon whose
        real spawn sits slightly off its recorded one is ambiguous on every
        frame and parks on the doormat every single time.  Being wrong is
        cheap and bounded -- the toon walks to a spot in the room it is already
        standing in and stops, with the user right there and nothing acked by
        walking -- while refusing is the whole feature not working.  So the
        margin gets ``locate_timeout_s`` to be satisfied properly and then
        stands down, saying so.

        It does NOT stand down on the distance cap.  "Nothing within
        ``max_distance``" means this layout is not graphed at all, and the
        nearest of a set that does not contain the answer is not a low
        confidence guess, it is a different room.  That one still parks, as
        does a panel that never read at all -- and the reason kept for each is
        different, because "I could not tell indoor0 from indoor1 at
        (1.5, -1.0)" and "the panel never came back" are fixed in entirely
        different places.
        """
        if coords_ready and position is not None:
            self._last_position = position
            interior, reason = match_interior(
                position,
                self.candidates,
                max_distance=self.max_spawn_distance,
                margin=self.spawn_margin,
            )
            self.reads += 1
            # The read pose goes in the reason either way. Whether a refusal is
            # a marginal read or a mis-recorded ``expected-spawn`` is not
            # answerable without it, and on a SUCCESS it is what says the match
            # was decisive rather than lucky -- this is the only place in the
            # run either number is ever visible.
            self.reason = (
                f"{reason} (read {position[0]:.1f}, {position[1]:.1f}"
                f"; {self.reads} read(s))"
            )
            if interior is not None:
                self.interior = interior
                self.phase = APPROACHING
                return APPROACH
        if (
            self._locating_since is None
            or now - self._locating_since < self.locate_timeout_s
        ):
            return WAIT
        if self._last_position is None:
            # Never got a pose to judge at all -- a different problem, and the
            # reason has to say so or it sends the user to check graph data
            # that was never consulted.
            self.phase = AT_NPC
            self.reason = "the coordinate panel never came back"
            return WAIT
        # Re-ask with the confidence test switched off: nearest wins, and the
        # distance cap still refuses an ungraphed layout outright.
        interior, reason = match_interior(
            self._last_position,
            self.candidates,
            max_distance=self.max_spawn_distance,
            margin=0.0,
        )
        if interior is None:
            self.phase = AT_NPC
            return WAIT
        self.interior = interior
        self.reason = (
            f"{reason}, but too close to call against the runner-up for "
            f"{self.locate_timeout_s:.0f}s - driving it anyway, check me"
        )
        self.phase = APPROACHING
        return APPROACH

    def _step_at_npc(
        self, now: float, coords_ready: bool, black_screen: bool,
        reading: Any = None, position: Optional[tuple[float, float]] = None,
    ) -> str:
        """One AT_NPC tick: the normal machinery first, then the give-up clock.

        The escalation only ever replaces a WAIT -- a tick with a real action
        (or a phase change) is progress, and progress clears the clock through
        :meth:`_hopeless` anyway.
        """
        action = self._at_npc_action(now, coords_ready, black_screen, reading,
                                     position)
        if action != BACK_OFF:
            # Any other action ends the reverse, wherever it was decided: the
            # UI paths above return before `_bump_again` is ever reached, so a
            # balloon arriving mid-reverse would otherwise leave the machine
            # believing it was still walking backwards.
            self._backing_since = None
            self._backing_from = None
        if action == WAIT:
            escalation = self._maybe_escalate(now)
            if escalation is not None:
                return escalation
        return action

    def _hopeless(self) -> bool:
        """Is this park one that nothing on the screen will ever resolve?

        Three shapes, and each names a different broken thing:

        * ``interior is None`` -- the bot cannot drive at all (unplaceable
          spawn, a panel that never came back, an approach route that would
          not build).  Only the user's own walk-out ends it.
        * ``exit_route_failed`` -- the conversation finished but the walk back
          to the door would not build.  The visit is DONE bar the walk-out.
        * Nothing was ever observed at the NPC: no UI recognised
          (``npc_ui.seen_any``) and the coordinate panel never once occluded
          (the fallback watcher still BEFORE).  The expected UI simply is not
          there -- the wrong building's "mission complete", live 2026-08-01.
        """
        if self.interior is None:
            return True
        if self.exit_route_failed:
            return True
        if self.auto_leave_s is not None:
            # The auto-leave clock is going to end this park by itself, so the
            # "no UI ever seen" test below -- which is exactly what a scripted
            # visit looks like -- must not escalate it into a book reset first.
            return False
        if self.npc_retries < self.max_npc_retries or self.backing_off:
            # There is still a bump to try, which is the cheap explanation for
            # a silent NPC (it is serving someone else) and costs seconds where
            # the escalation costs a reset and the walk back.  Only once they
            # are spent is a park with nothing observed hopeless.
            return False
        return self._npc_is_silent()

    def _maybe_escalate(self, now: float) -> Optional[str]:
        """The one-shot :data:`ESCALATE`, once a hopeless park has aged."""
        if self.give_up_s is None or self._escalated:
            return None
        if not self._hopeless():
            self._hopeless_since = None
            return None
        if self._hopeless_since is None:
            self._hopeless_since = now
            return None
        if now - self._hopeless_since < self.give_up_s:
            return None
        self._escalated = True
        if self.exit_route_failed:
            self.reason = (
                "the conversation is over but no route leads back to the door"
            )
        elif self.interior is not None:
            bumps = (
                f" after {self.npc_retries} more bump(s)"
                if self.npc_retries else ""
            )
            self.reason = (
                f"no NPC UI appeared in {self.give_up_s:.0f}s at the "
                f"NPC{bumps}"
            )
        # else: keep the reason LOCATING / abandon_approach already wrote --
        # it names the actual broken thing (spawn, panel, route).
        return ESCALATE

    def _at_npc_action(
        self, now: float, coords_ready: bool, black_screen: bool,
        reading: Any = None, position: Optional[tuple[float, float]] = None,
    ) -> str:
        """Parked at the NPC (or parked because we never got there).

        Two machines, and which one has the say is decided by evidence rather
        than by configuration.  :mod:`npc_interaction` reads the NPC's screen
        and works it; :class:`NpcInteractionWatcher` infers a conversation from
        the coordinate readout coming and going.  The watcher runs ONLY while
        the reader has recognised nothing at all -- the case it was always
        honest about, an NPC screen nobody has calibrated -- because once a UI
        has been named, a momentary coordinate dropout is noise and the UI is
        evidence.  Running both would have the watcher end a conversation the
        reader is halfway through clicking.
        """
        if self.interior is None:
            # Nothing to drive: the user walks out, and the exit watcher above
            # is what notices. Do NOT run either watcher -- there is no
            # walk-out to trigger, and an "it closed" edge would be a lie.
            return WAIT
        if self.auto_leave_s is not None:
            # Scripted visit: the toon is here, which is all a scripted visit
            # was ever going to prove.  Dwell briefly so the arrival is real,
            # then turn round and walk out.
            #
            # The test is ``seen_any`` -- has any NPC screen been RECOGNISED --
            # and NOT ``npc_ui.active``, which was the first attempt and was
            # useless: ``active`` is ``not (finished or stood_down)``, so it is
            # True on a machine that has never seen anything, i.e. always true
            # in exactly the scripted case this branch exists for.  The
            # auto-leave therefore never fired and the visit fell through to
            # ``NpcInteractionWatcher`` below -- the coordinate come-and-go
            # inference -- which is the one thing a scripted visit must not
            # depend on: no dialogue ever opens, so the panel never occludes,
            # so nothing ever triggers and the toon stands there.
            #
            # If a real screen HAS been recognised the reader keeps the say:
            # it knows how to dismiss a balloon, and walking off leaving one up
            # blinds the coordinate panel for the drive out (FM-36/FM-46).
            if self._at_npc_since is None:
                self._at_npc_since = now
            if (not self.npc_ui.seen_any
                    and now - self._at_npc_since >= self.auto_leave_s):
                self.reason = "scripted visit: reached the NPC, walking out"
                self.phase = LEAVING
                return LEAVE
        if self.npc_ui.active:
            action = self.npc_ui.update(now, reading)
            if action == npc_interaction.DONE:
                self.phase = LEAVING
                return LEAVE
            if action in UI_ACTIONS:
                self.click_point = self.npc_ui.click_point
                return action
            # WAIT, or a stand-down: fall through to the fallback below, which
            # declines by itself once anything has been recognised.
        if not self.npc_ui.seen_any and self.npc.update(
            now, coords_ready=coords_ready, black_screen=black_screen
        ):
            self.phase = LEAVING
            return LEAVE
        return self._bump_again(now, position)

    # -- the NPC said nothing: reverse and walk in again --------------------

    def _npc_is_silent(self) -> bool:
        """Has NOTHING been observed here -- either channel, ever?

        The same triple :meth:`_hopeless` asks, and deliberately so: a screen
        `indoor_ui` cannot name still occludes the coordinate readout, and
        reversing out of a conversation the fallback watcher is following
        would abandon it mid-line.
        """
        return (
            not self.npc_ui.seen_any
            and self.npc.phase == NpcInteractionWatcher.BEFORE
        )

    def _bump_again(
        self, now: float, position: Optional[tuple[float, float]]
    ) -> str:
        """Reverse out of a silent NPC, then ask for the walk-in again.

        A toon talks to an NPC by walking INTO it, and an NPC busy with another
        player answers that with nothing at all -- so the one thing worth trying
        is the bump itself, again.  Cheap (about six seconds) and tried before
        the give-up clock, which spends a whole return-to-playground reset.
        """
        if (self.interior is None or self.auto_leave_s is not None
                or self.max_npc_retries <= 0):
            return WAIT
        if not self._npc_is_silent():
            # Something IS happening. Drop a reverse in progress rather than
            # finish it: the caller stops holding the key on the tick this
            # stops being asked for.
            self._backing_since = None
            return WAIT
        if self._backing_since is not None:
            return self._keep_backing(now, position)
        if self._at_npc_since is None:
            self._at_npc_since = now
            return WAIT
        if self.npc_retries >= self.max_npc_retries:
            return WAIT
        if now - self._at_npc_since < self.npc_retry_after_s:
            return WAIT
        self._backing_since = now
        self._backing_from = position
        return BACK_OFF

    def _keep_backing(
        self, now: float, position: Optional[tuple[float, float]]
    ) -> str:
        """Hold the back key until the FIRST of three bounds is reached.

        The clock is the one the user asked for; the other two exist because
        the door is only ~19 units behind the NPC and reversing through it
        would be read as the user's own walk-out -- confirming a visit the toon
        never made.  An unknown pose (the panel unreadable, or the bridge
        substituting one) simply leaves those two silent, which is why the
        clock is short enough to be safe on its own.
        """
        stop = now - self._backing_since >= self.back_off_s
        if not stop and position is not None:
            if (self._backing_from is not None
                    and dist(position, self._backing_from)
                    >= self.back_off_units):
                stop = True
            spawn = self.candidates.get(self.interior or "")
            if spawn is not None and dist(position, spawn) <= self.doormat_keepout:
                stop = True
        if not stop:
            return BACK_OFF
        self._backing_since = None
        self._backing_from = None
        self.npc_retries += 1
        self._at_npc_since = None
        self.phase = APPROACHING
        self.reason = (
            f"the NPC did not answer -- walking into them again "
            f"({self.npc_retries}/{self.max_npc_retries})"
        )
        return APPROACH

    def _finish(self) -> str:
        """The exit blackout is confirmed: put the camera back, then report.

        Split across two ticks so the caller gets both edges cleanly, and the
        camera is restored on EVERY route out of the building -- the bot's own
        walk, the user's, and the give-up paths -- because the bot pressed Tab
        on the way in and owes the presses back either way.
        """
        if not self._camera_restored:
            self._camera_restored = True
            return CAMERA_OUT
        self.phase = EXITED
        return DONE
