"""The START gate: is the toon fit to run this task, and what first?

Between "the user picked a task and pressed START" and "the mission runner
starts driving" sit two checks, both decided here:

  * **Laff floor** -- below ``laff_floor`` (default 10) the bot does not start.
    The same floor the LOW_LAFF watchdog uses mid-flight, applied before the run
    begins -- and, like the watchdog's, it is a WAIT rather than a hard stop:
    the verdict is ``HEAL``, and the only thing that clears it is the toon
    healing (:mod:`laff_recovery`, FM-34).  ``--auto`` retries it instead of
    counting it as a failed start; a human sees it on the dashboard.
  * **Gag stock** -- when `GagStock.sufficient` is False the task is not
    refused, it is *deferred*: the bot routes to the gag shop first, walks the
    toon to the counter when the shop's interior is graphed (`indoor_visit`;
    the shopkeeper UI stays the user's), waits for the restock, detects the
    exit back onto the street (`building_exit`, on the door blackout alone --
    never on a coordinate lock, which cannot come back until the bot stops
    waiting and starts driving again), **re-reads the gag page** and only then
    continues to the task -- a still-short read sends it back for another
    visit.  `RestockTrip` is that whole detour as one pure state machine.
    Unknown stock (no reader wired) never blocks -- it is reported and the run
    proceeds.

:func:`evaluate` is pure: pose/stock/task in, a :class:`PreflightResult` out.
The live loop turns that verdict into either a refusal message on the dashboard
or a gag-shop-then-task plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

# Verdicts.
GO = "GO"                    # start the task now
GAG_SHOP = "GAG_SHOP"        # restock first, then the task
HEAL = "HEAL"                # not yet: the toon is below the laff floor
REFUSE = "REFUSE"            # do not start at all

DEFAULT_LAFF_FLOOR = 10

# The building name a gag shop door carries in graphs.json.  The TTC playground
# graph does not have one yet -- until it is graphed, a GAG_SHOP verdict cannot
# be routed and degrades to a REFUSE with an explanatory reason (see
# :func:`plan_gag_shop`).
GAG_SHOP_BUILDING = "Gag Shop"


@dataclass
class PreflightResult:
    """What START should do.  ``verdict`` is GO / GAG_SHOP / HEAL / REFUSE."""

    verdict: str
    reason: str = ""
    laff: Optional[int] = None
    gag_summary: Optional[str] = None
    warnings: list[str] = field(default_factory=list)

    @property
    def may_start(self) -> bool:
        return self.verdict in (GO, GAG_SHOP)

    @property
    def needs_gags(self) -> bool:
        return self.verdict == GAG_SHOP

    @property
    def needs_laff(self) -> bool:
        """A refusal that TIME fixes, and the caller must not treat as one.

        A low-laff START is not a broken task, a bad card or an unroutable
        destination: the toon is simply not fit yet, and a toon standing in a
        playground gets fitter every second.  ``--auto`` reads this to wait for
        the number instead of counting a failed attempt and standing the whole
        run down (FM-34); a human at the dashboard just sees the message.
        """
        return self.verdict == HEAL

    def describe(self) -> str:
        return self.reason or self.verdict


def evaluate(
    *,
    option: Any = None,
    laff: Any = None,
    gags: Any = None,
    laff_floor: int = DEFAULT_LAFF_FLOOR,
    require_gags: bool = True,
    force_gags: bool = False,
) -> PreflightResult:
    """Decide whether the selected task may start, and what must happen first.

    Checks run in refusal order -- an unrunnable task (REFUSE, permanent) and a
    laff floor (HEAL, temporary) both stop the start, and neither should be
    masked by a gag detour that would never have helped.

    ``force_gags`` (``--restock-gags``) asks for the detour whatever the stock
    says.  It is the user's own decision, so it beats ``require_gags``: the two
    flags together mean "do not apply the rule, but go anyway", which is
    coherent and is most of the point -- the rule only fires when BOTH attack
    tracks are down to their last gag, and topping up before that is exactly
    what a person watching the run wants to be able to ask for.  It still runs
    AFTER the REFUSE and HEAL checks: there is no task to come back to if the
    card will not resolve, and a toon below the laff floor should heal before it
    goes shopping.  A forced trip ends normally -- `RestockTrip.restocked` asks
    ``sufficient``, which a healthy bag answers at once -- so it is one trip,
    not a loop.
    """
    warnings: list[str] = []

    if option is None:
        return PreflightResult(REFUSE, "no task selected", warnings=warnings)
    if not getattr(option, "runnable", False):
        destination = getattr(option, "destination", None)
        reason = getattr(destination, "reason", "") or "task could not be resolved"
        return PreflightResult(REFUSE, f"task not runnable: {reason}",
                               warnings=warnings)

    current = getattr(laff, "current", None) if laff is not None else None
    if current is None:
        warnings.append("laff unreadable; starting without a laff check")
    elif current < laff_floor:
        return PreflightResult(
            HEAL,
            f"laff {current} is below the floor of {laff_floor} - "
            "healing before the next task",
            laff=current,
            warnings=warnings,
        )

    gag_summary = None
    if gags is None:
        warnings.append("gag stock unknown; starting without a gag check")
    else:
        describe = getattr(gags, "describe", None)
        gag_summary = describe() if callable(describe) else str(gags)
        unread = list(getattr(gags, "unread_tracks", None) or [])
        if unread:
            # The book page opened and a track on it did not parse. Distinct
            # from ``gags is None`` (the page was never reached) and worth
            # saying, because the rule below declines to call an unread track
            # LOW -- so without this line a stocked-looking GO and a partly
            # blind GO are indistinguishable.
            #
            # ANY unread track, not only a bag that read nothing at all: the
            # verdict needs BOTH tracks low, so one silent track is already
            # enough to turn a spent bag into a GO. That is exactly how a toon
            # with 0 gags in both tracks started a mission on 2026-07-29 --
            # SQUIRT's zero scored 0.37 and dropped out (`gag_reader`
            # DIGIT_MAX_SAT), and nothing anywhere said the answer was half
            # missing.
            which = " and ".join(unread)
            warnings.append(
                f"gag counts did not read for {which} ({gag_summary}); "
                "the LOW check needs both attack tracks, so it is not being "
                "applied"
            )
        if not require_gags and not force_gags and not getattr(
                gags, "sufficient", True):
            # The dashboard's Gags row still says LOW while --no-gag-check is
            # on, so a run that drives straight past a spent inventory looks
            # like a broken detour. Say which it is.
            warnings.append(
                f"gags are LOW ({gag_summary}) but the gag check is OFF "
                "(--no-gag-check): no gag-shop detour will be planned"
            )
        if require_gags and not force_gags and not getattr(
                gags, "sufficient", True):
            low = getattr(gags, "low_tracks", None) or []
            which = " and ".join(low) if low else "attack gags"
            return PreflightResult(
                GAG_SHOP,
                f"{which} spent ({gag_summary}) - restock first",
                laff=current,
                gag_summary=gag_summary,
                warnings=warnings,
            )

    if force_gags:
        # Outside the `gags is None` branch on purpose: a bag that would not
        # read is one of the reasons to ask for this, and refusing to shop
        # because the reader abstained would be the wrong way round.
        return PreflightResult(
            GAG_SHOP,
            f"restock requested (--restock-gags; "
            f"{gag_summary or 'stock unknown'})",
            laff=current,
            gag_summary=gag_summary,
            warnings=warnings,
        )

    return PreflightResult(
        GO, "ready", laff=current, gag_summary=gag_summary, warnings=warnings
    )


# ---------------------------------------------------------------------------
# Gag-shop routing
# ---------------------------------------------------------------------------

@dataclass
class GagShopPlan:
    """Where the gag shop is, so the runner can drive to its door.

    ``interiors`` is ``{interior graph key: spawn point}`` for that door
    (``task_missions.interior_candidates_for_door``) -- one entry for a shop
    whose inside is graphed OR extracted, empty for one that is neither.
    Non-empty, the detour drives the toon to the counter and back out again;
    empty, it parks on the doormat and the indoor half stays the user's, as it
    always was.

    ``door_point`` is the extracted approach for a playground ``graphs.json``
    has no entry for, where there is no ``door_node`` to name.  Additive and
    exclusive in practice rather than in principle: a graphed playground fills
    the node and leaves this None, so nothing about Toontown Central moves.
    """

    available: bool
    graph_key: Optional[str] = None
    door_node: Any = None
    building: Optional[str] = None
    interiors: dict = field(default_factory=dict)
    door_point: Optional[tuple] = None
    reason: str = ""


def plan_gag_shop(
    playground_graph: Optional[str],
    graph_path: Any,
    *,
    building: str = GAG_SHOP_BUILDING,
) -> GagShopPlan:
    """Find the gag shop door in the current playground.

    Returns ``available=False`` with a reason when the playground is unknown or
    neither source knows the door -- the caller surfaces that on the dashboard
    rather than driving somewhere wrong.

    **TWO SOURCES, GRAPH FIRST**, the same order and for the same reason as
    ``task_missions.street_playgrounds``: a hand graph's node is what the leg
    target resolves against, so where one exists it decides and nothing about
    Toontown Central moves.  The extracted world answers for the rest, and
    "the rest" is FIVE OF THE SIX SHOPS IN THE GAME -- Donald's Dock, Daisy
    Gardens, Minnie's Melodyland, The Brrrgh and Donald's Dreamland all ship a
    ``Gag Shop`` door in ``data/world/<key>.json`` and no ``graphs.json``
    entry, so ``load_graph`` raised ``Unknown graph`` and the detour reported
    "could not load graph" in every hood but one.  A toon that runs out of
    gags anywhere else could not be restocked at all.
    """
    if not playground_graph:
        return GagShopPlan(False, reason="current playground is unknown")
    from pathlib import Path

    node = None
    graph_says = ""
    try:
        from ttbot.navigation.graph_io import find_building, load_graph

        node = find_building(load_graph(Path(graph_path), playground_graph),
                             building)
        if node is None:
            graph_says = f"no {building!r} door in graph {playground_graph!r}"
    except Exception as exc:
        # An ungraphed playground raises here, and that is the ORDINARY answer
        # for five hoods -- not a failure to report on its own. The extracted
        # door is asked next; the message is kept only for the case where that
        # is silent too, so a genuinely broken graphs.json still says so.
        graph_says = f"could not load graph: {exc!r}"
    door_point = None
    if node is None:
        door_point = _world_door_point(playground_graph, building)
        if door_point is None:
            return GagShopPlan(
                False,
                graph_key=playground_graph,
                reason=(
                    f"{graph_says} and the extracted world has no "
                    f"{building!r} door in {playground_graph!r} either"
                ),
            )
    # The extracted world's spawn where there is one, exactly as a task VISIT
    # gets it (``task_missions.interior_candidates_for_door``).  The gag shop is
    # the case that needs it most: its graph never recorded an
    # ``expected-spawn``, so the graph fallback is the ``exit`` doormat 2.4
    # units away -- and that spawn is what bounds FM-80's reverse
    # (``doormat_keepout``), i.e. how far the toon may back out of a silent
    # shopkeeper before it would reverse through the door and ack a trip it
    # never made.
    #
    # Routed through ``task_missions`` and not ``graph_io.interior_candidates``
    # so an ungraphed playground's shop gets the same extracted-shell fallback
    # a task VISIT already gets: with no ``door_node`` the graph pool is empty
    # by construction, and the door's own ``interior_shell`` is the only thing
    # that can name the room. Donald's Dock resolves ``{'gagshop': (1.19,
    # 0.84)}`` that way -- the same shell and the same spawn Toontown Central's
    # graphed door produces.
    interiors: dict = {}
    try:
        from ttbot.mission.task_missions import interior_candidates_for_door
        interiors = interior_candidates_for_door(
            playground_graph, node, Path(graph_path),
            door_point=door_point, building=building,
        )
    except Exception:
        interiors = {}
    return GagShopPlan(
        True,
        graph_key=playground_graph,
        door_node=node,
        building=building,
        interiors=interiors,
        door_point=door_point,
    )


def _world_door_point(zone: str, building: str) -> Optional[tuple]:
    """``data/world/<zone>.json``'s approach point for ``building``, or None.

    The standoff, never the door's own origin, because that is the convention
    ``ResolvedDestination.door_point`` carries everywhere else and mixing the
    two would compare a target against a table drawn to a different one.

    Silent on every failure and imported locally: this module is on the
    task-planning path, ``world_region`` pulls numpy in, and an install with no
    ``data/world/`` must degrade to exactly the graph-only behaviour it had.
    """
    try:
        from ttbot.navigation.world_region import load_region
        region = load_region(zone)
    except Exception:
        return None
    if region is None:
        return None
    door = region.door_by_building(building)
    approach = getattr(door, "approach", None) if door is not None else None
    if not approach or len(approach) < 2:
        return None
    return (float(approach[0]), float(approach[1]))


# ---------------------------------------------------------------------------
# Detecting the return from the shop
# ---------------------------------------------------------------------------

# The shop door and a task's building door are the same problem -- the same
# camera change, the same walk to a counter, the same wait, the same walk out --
# so the whole indoor half lives in its own module and both flows share it. The
# door watcher underneath it is re-exported here because the restock tests and
# the dashboard still name it (see building_exit.py for why it counts blackouts
# and never looks at the coordinate lock).
from ttbot.indoor import indoor_visit  # noqa: E402
from ttbot.indoor import npc_interaction  # noqa: E402 - the NPC-screen vocabulary
from ttbot.indoor.building_exit import (  # noqa: E402 - re-exported for the trip below
    ENTERING,
    EXITED,
    INSIDE,
    LEAVING,
    OUTSIDE,
    BuildingExitWatcher,
)

# Historic name, kept because the restock flow reads better with it.
ShopExitWatcher = BuildingExitWatcher


# ---------------------------------------------------------------------------
# The restock trip
# ---------------------------------------------------------------------------

# Trip phases.
DRIVING = "DRIVING"      # on the way to the shop door
AT_DOOR = "AT_DOOR"      # at the shop, waiting for the toon to come back out
CHECKING = "CHECKING"    # a fresh gag read is in flight
READY = "READY"          # stocked; the task may run


class RestockTrip:
    """The whole gag-shop detour: drive, do the shop, re-read, resume.

    Pure and clock-injected like the watchers it owns; the loop supplies the
    arrival edge, the per-tick screen state and the gag read.  Three things it
    exists to get right:

    * **The indoor machine is armed only on arrival.**  Fed from the moment
      START was pressed it counts the blackout of the tunnel a street-side toon
      takes back into the playground as the trip into the shop, and "confirms"
      an exit from a shop nobody ever entered, abandoning the detour mid-drive.
    * **Coming back out is not coming back stocked.**  The exit only earns a
      fresh gag read; :meth:`restocked` decides, and a still-short read sends
      the trip back for another visit rather than into fights it cannot finish.
    * **The indoor half is the shared one.**  :class:`indoor_visit.IndoorVisit`
      does the camera change, the walk to the counter, the wait for the shop
      panel to close and the walk back out -- the same machine a task's
      building visit drives, because it is the same problem.  A shop whose
      inside is not graphed falls back inside that machine to "park and wait
      for the user", which is what this trip did before interiors existed.
    """

    def __init__(self, option: Any, plan: Any, *, confirm_s: float = 1.5,
                 max_rounds: int = 2, resume_task: bool = False,
                 camera: bool = True) -> None:
        self.option = option
        self.plan = plan
        # Does the shop visit touch the indoor camera (``--no-tab`` turns it
        # off)?  Handed straight to the machine that owns both ends of the
        # cycle; see :class:`indoor_visit.IndoorVisit`.
        self.camera = camera
        # A MID-RUN trip: the task is already active on the executor (which is
        # suspended via hold() for the detour), so a stocked exit resumes it
        # through TaskExecutor.resume_from_detour instead of re-loading the
        # dashboard option's mission. False is the START-gate flow, unchanged.
        self.resume_task = resume_task
        self.phase = DRIVING
        self.confirm_s = confirm_s
        self.max_rounds = max_rounds
        self.indoor: Any = None      # IndoorVisit, from arrival to the exit
        self.rounds = 0          # completed shop visits (i.e. gag re-reads)
        # Set when the trip has spent its rounds and is still short: there is
        # something here the bot cannot fix by shopping harder. See
        # :meth:`restocked`.
        self.exhausted = False
        self.gags: Any = None
        self._pending_action: Optional[str] = None

    @property
    def waiting(self) -> bool:
        """True from arriving at the shop until the confirmed walk back out."""
        return self.phase == AT_DOOR

    @property
    def interiors(self) -> dict:
        """``{interior graph key: spawn point}`` for the shop's door."""
        return dict(getattr(self.plan, "interiors", None) or {})

    @property
    def interior(self) -> Optional[str]:
        """The interior the bot decided it walked into, once it has decided."""
        return None if self.indoor is None else self.indoor.interior

    @property
    def leaving(self) -> bool:
        """True while the bot is driving the toon back out to the street."""
        return self.indoor is not None and self.indoor.leaving

    @property
    def driving_inside(self) -> bool:
        """True while an indoor mission the bot asked for is being driven."""
        return self.indoor is not None and self.indoor.driving

    @property
    def phase_changed(self) -> bool:
        """Did the indoor machine cross a phase boundary on the last tick?

        The loop puts :meth:`describe_inside` on the console when it did.  The
        machine's give-up routes -- an unplaceable spawn above all -- raise no
        action at all, so without this the detour goes quiet at the exact
        moment the user needs to know the bot has handed the room back.
        """
        return self.indoor is not None and self.indoor.phase_changed

    @property
    def outside_graph(self) -> Optional[str]:
        """Where a confirmed exit puts the toon (``MissionRunner.adopt_area``).

        Entering a graphed interior moves ``CurrentArea`` into it and nothing
        moves it back out, because the exit mission ends in DONE rather than in
        another leg.
        """
        if self.indoor is None:
            return None
        return self.indoor.outside_graph

    def abandon_approach(self) -> None:
        """The walk to the counter would not load -- over to the user."""
        if self.indoor is not None:
            self.indoor.abandon_approach()

    def abandon_exit(self) -> None:
        """The exit mission would not load -- fall back to waiting for the user."""
        if self.indoor is not None:
            self.indoor.abandon_exit()

    def describe_inside(self) -> str:
        """Dashboard line for whichever part of the shop visit is running.

        Shop-specific rather than :meth:`indoor_visit.IndoorVisit.describe`'s
        generic NPC wording, because what the user has to DO differs and the
        line is the only instruction they get.
        """
        if self.indoor is None:
            return "at the gag shop - buy gags and walk back out"
        visit = self.indoor
        if visit.phase == indoor_visit.ENTERING:
            return "in the shop - settling"
        if visit.phase == indoor_visit.CAMERA:
            return "in the shop - fixing the camera"
        if visit.phase == indoor_visit.LOCATING:
            if visit.locate_wiggled:
                return ("in the shop - turning to shake the coordinate "
                        "panel loose")
            return "in the shop - finding the counter"
        if visit.approaching:
            return "walking to the counter"
        if visit.leaving:
            return "leaving the gag shop"
        if visit.exited:
            return "back outside - checking the bag"
        if visit.interior is None:
            # Carry the machine's reason: this is the branch where the bot has
            # given up on driving, and "why" is the only actionable half of it.
            why = f" ({visit.reason})" if visit.reason else ""
            return f"in the shop{why} - buy gags and walk back out"
        return "at the counter - buy gags, I'll drive us out when you're done"

    @property
    def gag_summary(self) -> str:
        describe = getattr(self.gags, "describe", None)
        return describe() if callable(describe) else "unknown"

    def arrive(self) -> None:
        """The runner reached the shop door -- hand over to the indoor machine.

        Called on the tick the mission reaches DONE, which for a drive-through
        door leg is the first frame of the entry blackout: the machine is armed
        mid-crossing so the shop interior is not mistaken for the street.
        """
        if self.phase != DRIVING:
            return
        self.phase = AT_DOOR
        self.indoor = indoor_visit.IndoorVisit(
            self.interiors,
            outside_graph=getattr(self.plan, "graph_key", None),
            exit_confirm_s=self.confirm_s,
            # The one NPC in the game whose screen is never in doubt: walking
            # into a shopkeeper opens the counter, with no dialogue in front of
            # it. Still only a detector-ordering hint -- `indoor_ui.identify`
            # never lets an expectation decide.
            expect_ui=npc_interaction.UI_GAG_SHOP,
            camera=self.camera,
        )

    @property
    def wants_ui(self) -> bool:
        """Is the bot parked at the counter with a screen worth reading?"""
        return self.indoor is not None and self.indoor.wants_ui

    @property
    def expect_ui(self) -> Optional[str]:
        return None if self.indoor is None else self.indoor.expect_ui

    @property
    def click_point(self) -> Any:
        """Where a relayed :data:`ADVANCE_DIALOGUE` should land."""
        return None if self.indoor is None else self.indoor.click_point

    def update(
        self,
        now: float,
        black_screen: bool,
        *,
        coords_ready: bool = True,
        position: Any = None,
        mission_done: bool = False,
        reading: Any = None,
    ) -> bool:
        """Feed one tick; True once the toon is back out and a re-read is due.

        Deliberately inert outside :data:`AT_DOOR`: the drive there ends in a
        tunnel blackout of its own, and that is not a shop visit.

        ``coords_ready`` is the SCREEN's coordinate lock (never the dead
        reckoning bridge's -- see :mod:`indoor_visit`), which is doing two jobs
        indoors: identifying the interior from the toon's first pose, and
        spotting the shop panel that covers the readout going away and coming
        back.  Its default keeps callers that only care about the door working
        unchanged.

        Any action the indoor machine raises other than "done" is stashed for
        :func:`restock_tick` to hand to the loop, because performing it means
        pressing keys or loading a mission and this class does neither.
        """
        if self.phase != AT_DOOR or self.indoor is None:
            return False
        action = self.indoor.update(
            now,
            coords_ready=coords_ready,
            black_screen=black_screen,
            position=position,
            mission_done=mission_done,
            reading=reading,
        )
        if action == indoor_visit.DONE:
            self.phase = CHECKING
            return True
        if action != indoor_visit.WAIT:
            self._pending_action = action
        return False

    def pending_action(self) -> Optional[str]:
        """Pop the one-shot indoor action the loop still has to perform."""
        action, self._pending_action = self._pending_action, None
        return action

    def wait_again(self) -> None:
        """Go back to watching the door, re-armed from OUTSIDE.

        Outside is the honest parity here: the previous crossing was confirmed,
        so the toon is on the street and the next blackout is the way back IN.
        Without the re-arm the book closing on this check would read as another
        visit.  The indoor machine is dropped rather than re-armed for the same
        reason -- the toon is out here now, so the next visit starts from the
        drive in and arms a fresh one on arrival.
        """
        self.indoor = None
        self._pending_action = None
        self.phase = AT_DOOR

    def restocked(self, gags: Any) -> bool:
        """Feed the post-exit gag read.  True = stocked, resume the task.

        Unknown stock (nothing could be read) does not block, exactly as
        :func:`evaluate` treats it: the trip has already been made and the user
        is standing right there to see the verdict.

        Still short means another visit, so the trip goes back to
        :data:`DRIVING` and the caller re-loads the shop mission -- the bot
        walks the toon back in rather than parking on the street waiting for
        the user to do it.

        **But only ``max_rounds`` times.**  A shop trip used to end with the bot
        parked at the counter waiting for a human, so a toon that could not be
        restocked was a person's problem within seconds.  Now that the bot works
        the counter itself (2026-07-29) an unsatisfiable order is a closed loop:
        walk in, find nothing to buy, click Done, walk out, re-read, still
        short, walk back in.  The case is real and cheap to hit -- a **full gag
        pouch** greys out every cell, so a toon carrying 20 level-1 gags cannot
        buy the level-3s the sufficiency rule wants, and no number of trips will
        change that.  Past the cap the trip stays parked outside with the
        still-short message, which is where a human can see it.
        """
        self.gags = gags
        self.rounds += 1
        if gags is None or getattr(gags, "sufficient", True):
            self.phase = READY
            return True
        self.wait_again()
        if self.rounds < self.max_rounds:
            self.phase = DRIVING
        else:
            self.exhausted = True
        return False


# ---------------------------------------------------------------------------
# The per-tick decision the live loop applies
# ---------------------------------------------------------------------------

# Runner state names, duck-typed as literals (the same trick task_executor
# uses) so this module never imports the MissionRunner.
_IDLE = "IDLE"
_DONE = "DONE"

# What the loop should do about the trip this tick.
CONTINUE = "CONTINUE"    # nothing to do
ARRIVED = "ARRIVED"      # just reached the shop -- announce it, once
RECHECK = "RECHECK"      # back outside -- start the gag re-read
CANCEL = "CANCEL"        # the trip is over (a reset or STOP ate it)
ABORT = "ABORT"          # the drive there failed -- park and say why
# The indoor machine's own actions, relayed verbatim: the loop presses the
# camera keys and loads the walk-in / walk-out missions, because this module
# does neither. Their names come from `indoor_visit` so there is exactly one
# vocabulary for them (CAMERA_IN / APPROACH / LEAVE / CAMERA_OUT).
CAMERA_IN = indoor_visit.CAMERA_IN
APPROACH = indoor_visit.APPROACH
LEAVE = indoor_visit.LEAVE
CAMERA_OUT = indoor_visit.CAMERA_OUT
# ...and the one that REPEATS: hold the back key, because the shopkeeper
# answered the bump with nothing. A gag shop has two counters however many
# toons are in the room, so an occupied one is not a task-visit problem and
# the trip gets the same retry every other visit does (indoor_visit.BACK_OFF).
BACK_OFF = indoor_visit.BACK_OFF
# ...and its sibling, which repeats the same way: hold the TURN key, because
# LOCATING has never read a pose and a toon parked on the shop's doormat has
# no other way to make the F1 panel readable (indoor_visit.WIGGLE). A gag-shop
# trip needs it for exactly the reason a task visit does -- the shop is a zone
# entry like any other, and with `--no-tab` there are no camera presses left to
# fix the angle for it.
WIGGLE = indoor_visit.WIGGLE
# ...and the NPC's own screen, relayed the same way for the same reason: the
# loop owns the mouse. Unlike the four above these may repeat -- a shopkeeper
# gets one BUY_GAGS per appearance of the counter, but a talkative NPC gets an
# ADVANCE_DIALOGUE per line.
UI_ACTIONS = indoor_visit.UI_ACTIONS


def restock_tick(
    trip: "RestockTrip",
    *,
    state: str,
    failure: Any = None,
    now: float = 0.0,
    black_screen: bool = False,
    coords_ready: bool = True,
    position: Any = None,
    reading: Any = None,
) -> str:
    """One tick of a live restock trip: runner state in, an action out.

    Pure, so the wiring that has bitten this feature twice is testable without
    the game.  Both bites were shapes this function fixes by construction:

    * ``DONE`` is TERMINAL -- the runner reports it on *every* tick the toon is
      parked at the shop, not just the arrival edge.  Chaining the arrival and
      the exit watcher as ``if DONE ... elif watcher`` swallowed every one of
      those ticks, so the exit was never watched for at all.
    * A trip's ``DONE`` is not the end of the run and its ``FAILED`` is not a
      dead bot: the caller must park on :data:`ABORT` rather than let the loop's
      terminal-state break exit the process.

    Two subtleties in the gating below:

    * ``failure`` aborts the TRIP only while the bot is driving to the shop.  An
      indoor mission that fails is one route that would not build, with the user
      standing right there -- the machine falls back to waiting for them to walk
      out, and killing the detour over it would send a still-unstocked toon at
      the task.
    * The ``DONE`` gate has one deliberate hole: while an indoor mission is
      being driven the runner is ACQUIRING/DRIVING again, and the watchers still
      have to be fed or the exit blackout is never counted.  It stays a hole
      rather than "feed whenever AT_DOOR" because a book reset firing while the
      bot waits at the counter blacks the screen twice on its own, and those are
      not door crossings.
    """
    if failure is not None and not trip.driving_inside:
        return ABORT
    if state == _IDLE:
        return CANCEL
    arriving = False
    if trip.phase == DRIVING:
        if state != _DONE:
            return CONTINUE                 # still driving there
        trip.arrive()
        arriving = True
    elif state != _DONE and not trip.driving_inside:
        return CONTINUE
    if failure is not None:
        # An indoor route died. Hand it back to the user rather than the whole
        # detour; the exit watcher is still running to catch their walk out.
        if trip.leaving:
            trip.abandon_exit()
        else:
            trip.abandon_approach()
        return CONTINUE
    if trip.update(
        now,
        black_screen,
        coords_ready=coords_ready,
        position=position,
        mission_done=(state == _DONE),
        reading=reading,
    ):
        return RECHECK
    action = trip.pending_action()
    if action is not None:
        return action
    return ARRIVED if arriving else CONTINUE
