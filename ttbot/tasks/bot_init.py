"""The INIT sequence: survey the toon, then offer a list of runnable tasks.

Pressing **INIT** on the dashboard answers four questions without moving the
toon or starting anything:

  1. **Where am I?**  ``read_location_via_book`` (book -> MAP tab -> read ->
     close, no teleport) gives the ground-truth playground/street, which maps
     onto a graphs.json key exactly like a completed reset does.
  2. **How much laff?**  ``laff_reader.read_laff`` off a plain overworld frame.
  3. **What gags?**  ``gag_reader.read_gag_stock`` (book -> GAG tab).  Optional:
     when no reader is wired the report carries ``gags=None`` and the preflight
     treats stock as unknown rather than blocking.
  4. **What tasks?**  the End-key panel, read into ``SlotReading``s.

The survey becomes an :class:`InitReport`, whose ``options`` list is what the
dashboard dropdown shows.  Three kinds of option land in it:

  * **live**  -- a task actually in the toon's task panel.
  * **hq**    -- "pick up a task from Toon HQ", offered only when the panel has
    a free slot.  It resolves to the Toon HQ door of the *current playground*
    graph, so selecting it drives to the door and stops (indoor navigation and
    the NPC dialogue are the user's job for now).
  * **json**  -- tasks injected from ``scripted_tasks`` JSON, always offered so
    testing an arbitrary task never requires a live panel read.

Everything here is dependency-injected and duck-typed: :func:`run_init` takes
reader callables, so the whole sequence unit-tests with fakes and no game.  The
option-building half (:func:`build_task_options`) is pure.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from ttbot.tasks import task_resolver
# Option sources.
SOURCE_LIVE = "live"
SOURCE_HQ = "hq"
SOURCE_JSON = "json"

# Stable key for the synthetic "go get a task" option.
HQ_OPTION_KEY = "hq-pickup"

# The building name Toon HQ doors carry in graphs.json (see graph_io.find_building).
# Shared with the resolver, which sends a FINISHED task to the same door.
TOON_HQ_BUILDING = task_resolver.TOON_HQ_BUILDING

# ToonTasks slots a toon can carry. Fewer posters than this on the book page
# means there is room to pick another task up.
MAX_TASK_SLOTS = 4


# ---------------------------------------------------------------------------
# Task options (pure)
# ---------------------------------------------------------------------------

@dataclass
class TaskOption:
    """One entry in the dashboard's task dropdown.

    ``label`` is the one-line dropdown text.  ``destination`` is the resolver's
    verdict (None when the option could not be resolved), and ``detail_lines``
    are the "what did I pick" rows the info panel renders -- street/playground,
    the concrete target (cog or building), and progress when the panel read one.
    """

    key: str
    label: str
    source: str
    task: Any = None
    destination: Any = None
    detail_lines: list[str] = field(default_factory=list)

    @property
    def runnable(self) -> bool:
        return bool(getattr(self.destination, "resolvable", False))

    @property
    def progress(self) -> Optional[tuple[int, int]]:
        return getattr(self.task, "progress", None)


def task_headline(task: Any) -> str:
    """'Defeat 5 Bloodsucker' / 'Visit Flippy' -- the task in one phrase."""
    if task is None:
        return "task"
    kind = (getattr(task, "kind", "") or "TASK").replace("_", " ").title()
    subject = (
        getattr(task, "cog", None)
        or getattr(task, "item", None)
        or getattr(task, "npc", None)
        or getattr(task, "summary", None)
    )
    count = getattr(task, "count", None)
    bits = [kind]
    if count:
        bits.append(str(count))
    if subject:
        bits.append(str(subject))
    return " ".join(bits)


def target_text(destination: Any) -> str:
    """The concrete thing to walk into: a cog name or a building name."""
    if destination is None or not getattr(destination, "resolvable", False):
        return "-"
    kind = getattr(destination, "target_kind", None)
    if kind == task_resolver.DOOR:
        return getattr(destination, "building", None) or "door"
    if kind == task_resolver.COG:
        spec = getattr(destination, "cog_spec", None)
        return spec.describe() if spec is not None else "cogs"
    if kind == task_resolver.TUNNEL:
        return "tunnel"
    return "-"


def where_text(destination: Any) -> str:
    """Street name when the target is on a street, else the playground."""
    if destination is None:
        return "-"
    return (
        getattr(destination, "street_name", None)
        or getattr(destination, "street", None)
        or getattr(destination, "playground", None)
        or "-"
    )


def _detail_lines(task: Any, destination: Any) -> list[str]:
    lines = [f"Where    {where_text(destination)}", f"Target   {target_text(destination)}"]
    progress = getattr(task, "progress", None)
    if progress:
        lines.append(f"Progress {progress[0]} / {progress[1]}")
    if destination is not None and not getattr(destination, "resolvable", True):
        lines.append(f"UNRESOLVED: {getattr(destination, 'reason', '') or 'unknown'}")
    return lines


def _resolve(task: Any, resolve_fn: Callable[..., Any], graph_path: Any) -> Any:
    try:
        return resolve_fn(task, graph_path)
    except Exception as exc:  # a bad task must not kill the whole INIT
        return task_resolver.ResolvedDestination(
            resolvable=False, reason=f"resolve error: {exc!r}"
        )


def _option_for_task(
    key: str, source: str, task: Any, resolve_fn: Callable[..., Any], graph_path: Any
) -> TaskOption:
    destination = _resolve(task, resolve_fn, graph_path)
    headline = task_headline(task)
    where = where_text(destination)
    target = target_text(destination)
    if getattr(destination, "resolvable", False):
        label = f"{headline}  |  {where} / {target}"
    else:
        label = f"{headline}  |  UNRESOLVED"
    return TaskOption(
        key=key,
        label=label,
        source=source,
        task=task,
        destination=destination,
        detail_lines=_detail_lines(task, destination),
    )


def hq_pickup_option(
    playground_graph: Optional[str],
    graph_path: Any = task_resolver.GRAPHS_JSON,
    *,
    playground_name: Optional[str] = None,
) -> TaskOption:
    """The synthetic "pick up a task from Toon HQ" option.

    Resolves to the Toon HQ door of ``playground_graph`` so the runner can
    drive to it with the ordinary DOOR machinery -- the graph node where the
    hand graph has one, the extracted approach point otherwise, which is what
    makes this work in the six playgrounds nobody has graphed.  When the
    playground is unknown or neither source knows a Toon HQ door the option is
    still offered, but unresolvable-with-reason so the dashboard can say why it
    cannot be run.
    """
    label = "Pick up a task from Toon HQ"
    if not playground_graph:
        destination = task_resolver.ResolvedDestination(
            resolvable=False, reason="current playground is unknown or ungraphed"
        )
    else:
        door = _toon_hq_door(playground_graph, graph_path)
        if door is None:
            destination = task_resolver.ResolvedDestination(
                resolvable=False,
                reason=f"no {TOON_HQ_BUILDING!r} door known in "
                       f"{playground_graph!r}",
            )
        else:
            destination = task_resolver.ResolvedDestination(
                resolvable=True,
                target_kind=task_resolver.DOOR,
                playground=playground_name,
                street=playground_graph,
                # A playground graph has no street name; show the playground.
                street_name=playground_name
                or task_resolver._street_name(playground_graph)
                or task_resolver.PLAYGROUND_GRAPH_NAMES.get(playground_graph)
                or playground_graph,
                door_node=door.node,
                door_point=door.point,
                building=door.name,
            )
    return TaskOption(
        key=HQ_OPTION_KEY,
        label=(
            f"{label}  |  {where_text(destination)} / {target_text(destination)}"
            if destination.resolvable
            else f"{label}  |  UNAVAILABLE"
        ),
        source=SOURCE_HQ,
        task=None,
        destination=destination,
        detail_lines=_detail_lines(None, destination),
    )


def street_graph_key(street_name: Optional[str], graph_path: Any) -> Optional[str]:
    """The planning key for a street the book named, or None.

    None covers all three "not a street the bot can plan in" cases: no
    sub-location at all, the playground itself ("Playground" is the book's word,
    never a graph), and a street NEITHER source knows -- callers then fall back
    to the playground graph.

    **Two sources since 2026-08-08, and the second is what makes a cross-hood
    landing plannable** (docs/CROSS_TOONTOWN.md §3).  A street with an extracted
    region and no hand graph is driven on the flow field, so it IS a coordinate
    frame the bot can plan in -- and it is the frame a toon standing on it is
    actually in.  Without this, a reset landing on Sleet Street answered
    ``thebrrrgh`` leniently (the playground's frame, 100+ units away: FM-10) and
    None strictly, when the true answer was available all along.
    """
    if not street_name or street_name == book_reset_playground_word():
        return None
    key = task_resolver.graph_key(street_name)
    if key in _graph_keys(graph_path):
        return key
    from ttbot import world_index

    place = world_index.zone(key)
    return key if place is not None and place.kind == "street" else None


def location_graph_key(
    location: Any,
    graph_path: Any,
    playground_graphs: Optional[dict] = None,
    *,
    strict: bool = False,
) -> Optional[str]:
    """graphs.json key for a book "You are in:" reading -- STREET first.

    The one translation from what the map page says to what the planner can
    key on, so every consumer of a location reading answers the question the
    same way.  ``run_init`` had it inline and was the only caller; the RESET
    landing read and the wrong-zone identify step need the identical rule, and
    three copies of it would drift.

    Street first because a toon standing on a street is in that STREET's
    coordinate frame: reporting the playground graph for a toon on Silly
    Street is what let a Loopy Lane cog task plan in the ttc frame and drive
    off the graph.  The playground graph is the fallback -- for a reading whose
    second line is the literal "Playground", and for a street nobody has
    graphed, where naming the playground is at least true about the hood.

    None means "no graph for this", which is a real answer and not a failure:
    it is what an ungraphed playground (Donald's Dock) looks like, and callers
    treat it as "the bot cannot work here".

    ``strict`` refuses the playground fallback for a reading that NAMED a
    street the bot has not graphed.  The lenient answer ("you are somewhere in
    Toontown Central") is right for a dashboard label and wrong as a
    coordinate frame -- a toon on an ungraphed TTC street is not in ttc's
    frame, and saying it is claims a localization nobody has.  INIT keeps the
    lenient rule it has always had; callers that are establishing where to
    PLAN from ask strictly.
    """
    if location is None:
        return None
    from ttbot.recovery.book_reset import PLAYGROUND_GRAPHS

    mapping = PLAYGROUND_GRAPHS if playground_graphs is None else playground_graphs
    street = getattr(location, "street", None)
    playground = getattr(location, "playground", None)
    key = street_graph_key(street, graph_path)
    if key is not None:
        return key
    if strict and street and street != book_reset_playground_word():
        return None
    if strict and not street and not getattr(location, "in_playground", False):
        # A PLAYGROUND-ONLY reading: the box named the hood but its second line
        # did not read, so whether the toon is in the hub or on one of its
        # streets is exactly what is unknown -- and those are different
        # coordinate frames. Good enough to answer "can the bot work in this
        # hood at all", never good enough to plan in.
        return None
    return mapping.get(playground)


def _graph_keys(graph_path: Any) -> set:
    try:
        return task_resolver._available_graphs(Path(graph_path))
    except Exception:                       # pragma: no cover - defensive
        return set()


def book_reset_playground_word() -> str:
    """The book's word for the playground hub ('Playground'), imported lazily."""
    try:
        from ttbot.recovery.book_reset import PLAYGROUND_WORD

        return PLAYGROUND_WORD
    except Exception:                        # pragma: no cover - defensive
        return "Playground"


def _toon_hq_door(graph_key: str, graph_path: Any):
    """The Toon HQ door of ``graph_key``, hand graph or extracted world.

    Returns a ``task_resolver._DoorCandidate`` or None.  Two sources, because
    six of the seven playgrounds have no hand graph at all and two of them --
    Donald's Dock and Minnie's Melodyland -- call the building **"Toon
    Headquarters"** rather than "Toon HQ" (:data:`task_resolver.
    TOON_HQ_BUILDINGS`).  The node-bearing candidate wins where there is one,
    so Toontown Central resolves to the same node it always did.
    """
    try:
        doors = [c for c in task_resolver._door_candidates(
                     Path(graph_path), graph_key)
                 if c.name in task_resolver.TOON_HQ_BUILDINGS]
    except Exception:                        # pragma: no cover - defensive
        return None
    if not doors:
        return None
    return next((c for c in doors if c.node is not None), doors[0])


def build_task_options(
    *,
    slots: Sequence[Any] = (),
    json_tasks: Sequence[Any] = (),
    playground_graph: Optional[str] = None,
    playground_name: Optional[str] = None,
    graph_path: Any = task_resolver.GRAPHS_JSON,
    resolve_fn: Callable[..., Any] = task_resolver.resolve,
    max_slots: int = MAX_TASK_SLOTS,
) -> list[TaskOption]:
    """Assemble the dropdown list: live tasks, then Toon HQ, then JSON tasks.

    ``slots`` are ``SlotReading``-shaped (``occupied`` / ``task``); a slot that
    is not occupied is what makes the Toon HQ pickup option appear.  Pure: every
    lookup goes through ``resolve_fn`` / ``graph_path``.
    """
    options: list[TaskOption] = []
    has_free_slot = False
    occupied = 0
    for slot in slots:
        task = getattr(slot, "task", None)
        if not getattr(slot, "occupied", task is not None) or task is None:
            has_free_slot = True
            continue
        occupied += 1
        index = getattr(slot, "slot", len(options))
        options.append(
            _option_for_task(f"live-{index}", SOURCE_LIVE, task, resolve_fn, graph_path)
        )
    # An empty ToonTasks slot draws NO poster, so the book reader reports it by
    # absence rather than as an unoccupied slot -- counting cards is the only
    # way to see free capacity.
    if occupied < max_slots:
        has_free_slot = True
    if has_free_slot:
        options.append(
            hq_pickup_option(
                playground_graph, graph_path, playground_name=playground_name
            )
        )
    for index, task in enumerate(json_tasks):
        options.append(
            _option_for_task(f"json-{index}", SOURCE_JSON, task, resolve_fn, graph_path)
        )
    return options


# ---------------------------------------------------------------------------
# The INIT survey
# ---------------------------------------------------------------------------

@dataclass
class InitReport:
    """What INIT found.  ``ok`` is False only when nothing at all could be read."""

    area_name: Optional[str] = None
    # The graph the toon is actually standing in: the STREET graph when the book
    # named a graphed street, else the playground graph. This is what the runner
    # adopts as CurrentArea.
    area_graph: Optional[str] = None
    # The neighbourhood's playground graph, regardless of where in it the toon
    # is standing -- where Toon HQ and the gag shop live.
    playground_graph: Optional[str] = None
    area_street: Optional[str] = None
    laff: Any = None
    gags: Any = None
    slots: list[Any] = field(default_factory=list)
    options: list[TaskOption] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.area_name is not None or bool(self.options)

    @property
    def laff_text(self) -> str:
        current = getattr(self.laff, "current", None)
        maximum = getattr(self.laff, "maximum", None)
        if current is None:
            return "unknown"
        return f"{current} / {maximum}" if maximum is not None else str(current)

    @property
    def gags_text(self) -> str:
        if self.gags is None:
            return "unknown"
        describe = getattr(self.gags, "describe", None)
        text = describe() if callable(describe) else str(self.gags)
        # The POUCH, when the sticky note read. It is the ceiling a shop order
        # is trimmed against and it changes about five times in a toon's life,
        # so seeing it on the INIT line is how a wrong one gets noticed at all
        # -- nothing else in the run prints it.
        pouch = getattr(self.gags, "pouch", None)
        return text if pouch is None else f"{text} pouch:{pouch}"

    @property
    def area_where(self) -> Optional[str]:
        """'Toontown Central / Playground' -- the place, without any cue."""
        if self.area_name is None:
            return None
        if self.area_street:
            return f"{self.area_name} / {self.area_street}"
        return self.area_name

    @property
    def area_text(self) -> str:
        if self.area_name is None:
            return "unknown"
        return (self.area_where or "") + (
            "" if self.area_graph else "  (ungraphed)"
        )


def run_init(
    *,
    location_fn: Optional[Callable[[], Any]] = None,
    laff_fn: Optional[Callable[[], Any]] = None,
    gag_fn: Optional[Callable[[], Any]] = None,
    slots_fn: Optional[Callable[[], Sequence[Any]]] = None,
    json_tasks: Sequence[Any] = (),
    playground_graphs: Optional[dict] = None,
    graph_path: Any = task_resolver.GRAPHS_JSON,
    resolve_fn: Callable[..., Any] = task_resolver.resolve,
    known_playground_graph: Optional[str] = None,
    known_playground_name: Optional[str] = None,
    log: Callable[..., None] = print,
) -> InitReport:
    """Run the four surveys and build the option list.

    Every reader is optional and individually fault-isolated: a reader that is
    missing or raises records an error and leaves its field None, so INIT always
    returns a usable report (a failed laff read must not cost you the task list).

    ``known_playground_*`` is where a caller that read NO map page states the
    playground it already knows -- the tasks-only refresh after a finished task.
    It feeds the Toon HQ pickup option only; the report itself keeps saying it
    read no location, because it didn't.
    """
    from ttbot.recovery.book_reset import PLAYGROUND_GRAPHS

    mapping = PLAYGROUND_GRAPHS if playground_graphs is None else playground_graphs
    report = InitReport()

    if location_fn is not None:
        try:
            loc = location_fn()
        except Exception as exc:
            report.errors.append(f"location read failed: {exc!r}")
            loc = None
        if loc is None:
            report.errors.append("could not read the book location")
        else:
            report.area_name = getattr(loc, "playground", None)
            report.area_street = getattr(loc, "street", None)
            # "In the playground" is a real, distinct place -- surface it as the
            # sub-location so the dashboard says "Toontown Central / Playground"
            # rather than a bare "Toontown Central" that could mean anywhere in
            # the neighbourhood.
            if not report.area_street and getattr(loc, "in_playground", False):
                report.area_street = book_reset_playground_word()
            report.playground_graph = mapping.get(report.area_name)
            # A toon standing on a STREET is in that STREET's coordinate frame,
            # not the playground's, so area_graph must name the street graph --
            # it is what the runner adopts as CurrentArea and what every "where
            # am I / can I plan here" check keys on. Reporting the playground
            # graph for a toon on Silly Street is what let a Loopy Lane cog task
            # start planning in the ttc frame and drive off the graph. Shared
            # with the RESET landing read (location_graph_key), because the two
            # must answer a map page identically or the belief changes meaning
            # depending on which reader took it.
            report.area_graph = location_graph_key(loc, graph_path, mapping)
            if report.area_name and report.area_graph is None:
                report.errors.append(
                    f"playground {report.area_name!r} has no graph mapping"
                )

    for name, fn, attr in (
        ("laff", laff_fn, "laff"),
        ("gag", gag_fn, "gags"),
    ):
        if fn is None:
            continue
        try:
            setattr(report, attr, fn())
        except Exception as exc:
            report.errors.append(f"{name} read failed: {exc!r}")

    if slots_fn is not None:
        try:
            report.slots = list(slots_fn() or [])
        except Exception as exc:
            report.errors.append(f"task panel read failed: {exc!r}")

    report.options = build_task_options(
        slots=report.slots,
        json_tasks=json_tasks,
        # Toon HQ lives in the PLAYGROUND, so the pickup option targets the
        # playground graph even when the toon is currently out on a street.
        playground_graph=report.playground_graph or known_playground_graph,
        playground_name=report.area_name or known_playground_name,
        graph_path=graph_path,
        resolve_fn=resolve_fn,
    )
    log(
        f"init: area={report.area_text} laff={report.laff_text} "
        f"gags={report.gags_text} tasks={len(report.options)}"
    )
    # One line per option: the dropdown only has room for a headline, so an
    # UNRESOLVED entry is a dead end on screen. The log carries the OCR text
    # that produced it and the resolver's reason for refusing it.
    for option in report.options:
        dest = option.destination
        why = getattr(dest, "reason", None) or "no destination"
        log(f"init: option {option.label!r} | {option.task!r} | {why}")
    for err in report.errors:
        log(f"init: {err}")
    return report


class InitRunner:
    """Run :func:`run_init` off the mission thread and collect the result.

    The survey opens the Shticker book and presses End -- seconds of clicking
    and OCR.  Doing that inline would freeze the loop and the window (the FM-12
    lesson), so it runs on a worker thread while the loop keeps ticking and
    pumping the UI; :meth:`poll` hands the finished report back ON the mission
    thread, which is the only thread that touches Tk widgets.

    Safe because INIT only ever runs while parked in IDLE: no keys are held, no
    steering is in flight, and no watchdog accumulator is armed, so the worker
    cannot race the control path.
    """

    def __init__(self) -> None:
        self._thread = None
        self._report: Optional[InitReport] = None
        self._error: Optional[str] = None

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, delay: float = 0.0, **kwargs) -> bool:
        """Kick off a survey; False if one is already running.

        ``delay`` is a settle pause taken ON THE WORKER before the first click,
        so the loop and the window keep ticking through it. INIT is triggered by
        a mouse click on the dashboard, and the survey's own first click would
        otherwise land within a frame of it -- while the game is still taking
        focus, which eats that click (SURVEY_SETTLE in navigate_mission).
        """
        import threading

        if self.busy:
            return False
        self._report = None
        self._error = None

        def work() -> None:
            try:
                if delay > 0:
                    time.sleep(delay)
                self._report = run_init(**kwargs)
            except Exception as exc:            # pragma: no cover - defensive
                self._error = f"init failed: {exc!r}"

        self._thread = threading.Thread(target=work, daemon=True, name="bot-init")
        self._thread.start()
        return True

    def poll(self) -> "Optional[tuple[Optional[InitReport], Optional[str]]]":
        """(report, error) once the survey finishes, else None.

        Returns exactly once per survey; call every tick.
        """
        if self._thread is None or self._thread.is_alive():
            return None
        self._thread = None
        result = (self._report, self._error)
        self._report = None
        self._error = None
        return result
