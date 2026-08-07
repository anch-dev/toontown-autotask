"""Clicking the indoor NPC UIs: the gag shop counter and a task panel.

The reading half is `indoor_ui.py`; this is the half that acts.  The split is
the same one `combat_vision` / `combat_actions` use, and for the same reason --
everything above the click layer can then be exercised against a still capture
with no game running.

What a caller actually wants from this module is two sentences long:

    actions.buy({("THROW", 3): 5, ("SQUIRT", 3): 5})
    actions.pick_task(lambda offer: offer.task.kind == "DEFEAT_COG")

Everything else here is in service of those two being safe to call blind.

Three rules carry the design
----------------------------
**The GREY-OUT is how many fit.**  The game greys a gag cell the toon may not
add another of -- at its carry limit, with a full pouch, or with an empty purse
-- and that is the only answer to "how many of this gag can I still buy" that
exists on any screen this bot reads.  The carry limits are not printed, the
pouch's free room is not printed, and the shop's grid shows the CART rather
than what the toon owns.  So :meth:`IndoorUiActions.buy` asks generously and
lets the grey-out stop it, one cell at a time.

**Never re-click on an unread badge.**  `buy` re-reads each cell's cart badge
to see how many of its clicks LANDED, and that badge is a ~6 px digit which
abstains a good share of the time (`indoor_ui.read_cart_badge`).  A shortfall
is therefore only ever acted on when the badge was actually READ and read low;
an *unreadable* badge is credited with the clicks already issued, so the cell
stops at the order rather than getting extra ones.  The asymmetry is not
fussiness -- it is which way the two errors point.  Buying too few gags costs a
second trip to a shop the bot already knows how to walk to; buying too many
spends jellybeans that cannot be refunded, and does it silently.  This is the
same shape as `battle_report`'s strict gag read and the opposite of the lenient
homing lock, both for the same underlying reason: match the leniency to which
mistake is recoverable.

**A refusal the shop does not DRAW is proved by a click that does nothing.**
The grey-out is the signal to trust, but it is one capture's reading of one
hue test, so a cell whose badge has not moved for two passes is finished too.
Two and not one: one motionless pass is also what a dropped click looks like,
and those are worth clicking again.

NPC dialogue
------------
Every one of these flows is bracketed by speech balloons, and a balloon is
advanced by clicking the little page button low on its right -- as many times
as the NPC has lines, the last of which carries a red CLOSE cross rather than
the blue forward arrow (`indoor_ui`'s module docstring; missing that second
glyph left a live visit unable to finish a conversation).
:meth:`IndoorUiActions.advance_dialogue` is one such click.  It is deliberately
ONE click and not a loop: how many lines there are is not knowable in advance,
the caller is a tick-driven state machine (`npc_interaction`), and a loop here
would block the run for as long as an NPC felt like talking.

It clicks the button and never the balloon body.  A balloon without a button is
not waiting for a click at all -- it is the NPC talking at a panel that is
already up (both reference task screens show one) -- so `indoor_ui` refuses to
call that actionable, and this method inherits the refusal rather than
second-guessing it.

With one exception, and it is this module's own doing (FM-46): consecutive
pages draw their button on the same few pixels, and a pointer left where it
clicked page N sits ON page N+1's button and hides it -- the glyph is ~9 px
and the pointer graphic covers it whole, so the balloon reads button-less and
the conversation dies of a quiet clock.  Hence every dialogue click parks the
pointer afterwards (:meth:`IndoorUiActions.park_pointer`), and
:meth:`NpcUiSession.read` moves it off a present-but-button-less balloon it is
found sitting on (`_unhide_button`), which covers pointers parked by clicks
this module cannot bracket.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ttbot.indoor import indoor_ui as ui
from ttbot.input import backends as input_backends
GagKey = Tuple[str, int]           # (track, level), level 1-based
GagOrder = Dict[GagKey, int]       # how many of each to ADD to the cart


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class BuyResult:
    """What a :meth:`IndoorUiActions.buy` actually managed to do."""

    ok: bool
    reason: str = ""
    requested: GagOrder = field(default_factory=dict)
    clicked: GagOrder = field(default_factory=dict)     # clicks issued per cell
    verified: Dict[GagKey, Optional[int]] = field(default_factory=dict)
    unavailable: List[GagKey] = field(default_factory=list)  # locked / absent
    full: List[GagKey] = field(default_factory=list)    # greyed out mid-fill
    confirmed: bool = False                            # the tick was clicked
    jellybeans_before: Optional[int] = None
    jellybeans_after: Optional[int] = None

    @property
    def total_clicked(self) -> int:
        return sum(self.clicked.values())

    def describe(self) -> str:
        if not self.ok:
            return f"buy failed: {self.reason}"
        bits = [f"{t[0]}{lvl}x{n}" for (t, lvl), n in sorted(self.clicked.items())]
        out = f"bought {' '.join(bits) or 'nothing'}"
        if self.full:
            out += " (maxed: " + ", ".join(
                f"{t[0]}{lvl}" for t, lvl in self.full) + ")"
        if self.unavailable:
            out += " (locked: " + ", ".join(
                f"{t}{lvl}" for t, lvl in self.unavailable) + ")"
        if not self.confirmed:
            out += " [NOT confirmed]"
        return out


@dataclass
class ChooseResult:
    """What a :meth:`IndoorUiActions.pick_task` settled on."""

    ok: bool
    reason: str = ""
    offer: Optional[ui.TaskOffer] = None
    index: Optional[int] = None
    panel: Optional[ui.TaskPanelState] = None
    dialogue_pending: bool = False     # see the module docstring

    def describe(self) -> str:
        if not self.ok:
            # NAME WHAT WAS ON THE COUNTER. A refusal here is one of the few
            # places the bot legitimately stops and waits for a human -- an
            # unroutable story card (Toon HQ's "CHOOSE: Drop or Lure", which is
            # a gag-track decision nobody should make for the user) leaves the
            # toon with no task and `--auto` parks. Without the cards in the
            # line, the morning log says only that something did not match,
            # which is the least useful half of it.
            offers = ""
            if self.panel is not None and self.panel.offers:
                offers = " -- offered: " + "; ".join(
                    o.describe() for o in self.panel.offers
                )
            return f"no task chosen: {self.reason}{offers}"
        what = self.offer.describe() if self.offer else "?"
        tail = " (dialogue pending)" if self.dialogue_pending else ""
        return f"chose {what}{tail}"


# ---------------------------------------------------------------------------
# Order helpers
# ---------------------------------------------------------------------------

DEFAULT_STOCK_LEVEL = 3            # only used when the stock says nothing

# A bound on clicks into ONE cell, used only when the pouch did not read.  It is
# NOT a carry limit and must not be read as one -- the grey-out is what stops a
# cell (see :func:`restock_order`), and this exists so that a cell which never
# greys cannot click for ever.
MAX_PER_CELL = 30


def restock_order(stock: Any = None, *,
                  tracks: Optional[Sequence[str]] = None,
                  level: Optional[int] = None, target: int = 5,
                  fill: bool = True,
                  per_cell: Optional[int] = None) -> GagOrder:
    """Fill the pouch with the best gags the toon owns, highest level first.

    The policy, in the user's words: *collect the highest level of each track,
    then distribute the remaining pouch among the second highest level, then the
    third, and so on.*  So the order is one cell per track per RANK, walked
    downwards -- THROW's best and SQUIRT's best, then THROW's second-best and
    SQUIRT's second-best -- and the amount asked for at each is simply "more
    than could possibly fit".

    **Rank, not absolute level.**  The tracks need not be unlocked to the same
    depth -- THROW to 4 and SQUIRT to 3 is an ordinary toon, and a TTC toon's
    SOUND commonly stops at 1 -- and "the highest level of each track" is then
    several different levels.  Ranking each track against ITSELF is what makes
    those one group.  Live 2026-08-07, before this: a toon whose best SOUND was
    level 1 bought THROW 4, SQUIRT 4, then THROW 3, SQUIRT 3, and never touched
    SOUND, because SOUND was not in ``tracks`` at all.

    **Every track, not only the two the policy attacks with**
    (``gag_stock.ALL_TRACKS``, ordered THROW, SQUIRT, SOUND, then the four
    `ThrowSquirtPolicy` cannot use).  Within a rank the order only breaks ties,
    since :meth:`IndoorUiActions._fill_group` levels the cells by what the toon
    already carries -- but it decides who gets the last click when the pouch
    fills mid-rank, so the attack tracks come first.

    **The SEQUENCE is the contract**, not the quantities.  `IndoorUiActions.buy`
    walks this dict in insertion order and reads the rank boundaries off it --
    a group ends where a track repeats -- so it can finish one rank before
    starting the next, which is the whole policy.  Within a group the tracks
    alternate a click at a time with THROW first, so a pouch that fills mid-rank
    leaves the two tracks level rather than leaving SQUIRT empty.

    **Nothing here knows the game's carry limits, and it must not pretend to.**
    They are printed on no screen the bot reads.  What IS on the screen is the
    answer itself: the game greys out a cell the toon may not add another of --
    at its carry cap, with a full pouch, or with an empty purse -- so the ask is
    deliberately more than can fit and `buy` stops each cell on the grey.
    Measured on ``reference_ui/gag_shop_filled_example*.png``, where a maxed
    level-4 cell sits at tile-fraction **0.000** against 0.645 for its available
    level-3 neighbour and a floor of 0.30: the signal is not marginal.
    ``per_cell`` therefore defaults to the whole POUCH when the sticky note read
    it (no single cell can hold more than the pouch does) and to
    :data:`MAX_PER_CELL` when it did not -- a bound against a cell that never
    greys, not a carry limit.

    ``stock`` is a `gag_stock.GagStock` (or anything with ``count(track,
    level)``); without one every track is ordered at ``target``, at
    :data:`DEFAULT_STOCK_LEVEL`, because a stock that cannot name a level cannot
    name which other levels exist either.  Pass ``level`` to name one cell per
    track and skip the fill, which is what a test wants and a caller normally
    does not; ``fill=False`` is the same single-cell order at the level the
    sufficiency rule turns on.

    There is deliberately **no reserve** and no pouch arithmetic.  Both existed
    to protect a level the fill might never reach, and neither survives contact
    with the real carry limits: the high levels cap at a handful of gags each
    (5 on the reference captures), so a pouch of any size is still filling the
    lower levels long before it runs out.  What guards the START gate from a
    top-heavy bag is `gag_stock.GagStock.pouch_full` -- a toon that cannot
    restock is not sent shopping.
    """
    from ttbot.tasks.gag_stock import ALL_TRACKS, ATTACK_TRACKS

    # The FILL walks every track; the two fallbacks below do not. They exist to
    # answer the sufficiency rule, which is a question about THROW and SQUIRT
    # only -- and with no unlock map to rank against, naming a level for DROP
    # or LURE would be inventing a grid rather than reading one.
    fill_tracks = ALL_TRACKS if tracks is None else tuple(tracks)
    rule_tracks = ATTACK_TRACKS if tracks is None else tuple(tracks)
    order: GagOrder = {}

    def ask(track: str, want_level: int, total: int) -> None:
        """Order enough of one cell to bring the toon up to ``total``.

        An unread cell counts as EMPTY here (``count`` returns 0), which is the
        opposite of what the sufficiency rule does with the same silence -- and
        deliberately so.  The rule is deciding whether to spend a trip, where a
        guess sends a stocked toon shopping; this is already at the counter,
        where the same guess costs at most a few clicks the shop refuses.
        """
        key = (track, int(want_level))
        have = int(stock.count(track, want_level)) if stock is not None else 0
        want = int(total) - have - order.get(key, 0)
        if want > 0:
            order[key] = order.get(key, 0) + want

    if level is not None:
        for track in rule_tracks:
            ask(track, int(level), target)
        return order

    chooser = getattr(stock, "stock_level_for", None)
    getter = getattr(stock, "unlocked_levels", None)
    if not fill or not callable(getter):
        # A stock that cannot say which levels the toon owns cannot be filled
        # from, so fall back to the one cell the sufficiency rule turns on.
        for track in rule_tracks:
            deciding = chooser(track) if callable(chooser) else DEFAULT_STOCK_LEVEL
            ask(track, int(deciding), target)
        return order

    if per_cell is None:
        pouch = getattr(stock, "pouch", None)
        per_cell = int(pouch) if pouch else MAX_PER_CELL
    # Each track ranked against ITSELF, best first, so rank 0 is "the highest
    # level of each track" however deep each one happens to go.
    ranked = {track: sorted(getter(track), reverse=True)
              for track in fill_tracks}
    for rank in range(max((len(v) for v in ranked.values()), default=0)):
        for track in fill_tracks:
            levels = ranked[track]
            if rank < len(levels):
                ask(track, levels[rank], per_cell)
    return order


# ---------------------------------------------------------------------------
# The click layer
# ---------------------------------------------------------------------------

# Where the pointer is PARKED after a dialogue click, as fractions of the
# frame.  Bottom-left: nothing the bot reads lives there -- the balloon and the
# coordinate readout are top-centre/right, the task panel hugs the left edge
# well above it, the laff dial and subtitle box are bottom-CENTRE, and the
# Shticker book icon is bottom-right.  It must be somewhere, because leaving
# the pointer where it clicked is FM-46: consecutive dialogue pages draw their
# page button on the same few pixels, so the pointer parked on page N's arrow
# sits exactly on top of page N+1's -- occluding a ~9 px glyph entirely -- and
# the reader concludes the balloon wants no click at all.
PARK_POINT_FRAC = (0.04, 0.93)


class IndoorUiActions:
    """Read the indoor UIs and click them.

    Everything is injected, exactly as `book_reset.BookResetActions` does it,
    so a full sequence runs against a static ``capture_fn`` with no game:

      * ``capture_fn() -> frame``  a fresh BGR frame (verification between
        clicks reads this, so it must really re-capture).
      * ``click_fn(screen_x, screen_y)``  defaults to a lazily-imported
        pyautogui click; never imported unless a real click is issued.
      * ``offset``  screen position of the capture's top-left corner
        (``DXCamCapture.offset_x/offset_y``), so frame points become screen
        points.
      * ``dry_run``  logs clicks instead of issuing them, and treats every
        wait as instantly satisfied.

    ``frame_size`` is only a fallback for when ``capture_fn`` has not been
    called yet; every click point this class computes comes from the frame it
    just read, not from a stored size.

    ``vision`` is the reading layer, defaulting to the `indoor_ui` module.  It
    is a seam so that a test can drive this class off a scripted screen rather
    than a still image -- `buy` decides what to do next by RE-READING, so a
    fixed frame cannot exercise any of its retry rules.
    """

    def __init__(
        self, *,
        capture_fn: Callable[[], Any],
        click_fn: Optional[Callable[[int, int], None]] = None,
        move_fn: Optional[Callable[[int, int], None]] = None,
        cursor_fn: Optional[Callable[[], Tuple[int, int]]] = None,
        offset: Tuple[int, int] = (0, 0),
        frame_size: Tuple[int, int] = (ui.REF_W, ui.REF_H),
        dry_run: bool = False,
        # A gag-shop fill is now tens of clicks (`restock_order` fills the
        # pouch), so the dwell between them is real time: 0.18 was ~20 s of a
        # trip on its own. Halved 2026-08-06 at the user's measure.
        click_delay: float = 0.09,
        settle_s: float = 0.35,
        step_timeout: float = 6.0,
        poll_interval: float = 0.25,
        log: Callable[[str], None] = print,
        sleep_fn: Callable[[float], None] = time.sleep,
        time_fn: Callable[[], float] = time.monotonic,
        vision: Any = ui,
    ) -> None:
        self.capture_fn = capture_fn
        self.vision = vision
        self._click_fn = click_fn
        self._move_fn = move_fn
        self._cursor_fn = cursor_fn
        self.offset = offset
        self.frame_size = frame_size
        self.dry_run = dry_run
        self.click_delay = click_delay
        self.settle_s = settle_s
        self.step_timeout = step_timeout
        self.poll_interval = poll_interval
        self.log = log
        self.sleep_fn = sleep_fn
        self.time_fn = time_fn

    # -- primitives --------------------------------------------------------

    def click_point(self, point: Tuple[int, int], label: str) -> None:
        """Click a FRAME point (this class never takes screen points)."""
        sx = int(point[0]) + self.offset[0]
        sy = int(point[1]) + self.offset[1]
        if self.dry_run:
            self.log(f"[dry-run] click {label} frame={tuple(point)} "
                     f"screen=({sx},{sy})")
            return
        self.log(f"click {label} at screen=({sx},{sy})")
        if self._click_fn is not None:
            self._click_fn(sx, sy)
        else:
            # A refused click is a click that did not land, which every caller
            # here already retries. Only the pyautogui backend can refuse (its
            # screen-corner fail-safe); the posted backend cannot.
            if not input_backends.current().click(sx, sy):
                self.log(f"click {label} REFUSED - the pointer is in a screen corner")
        if self.click_delay > 0:
            self.sleep_fn(self.click_delay)

    def park_pointer(self, reason: str) -> None:
        """Move the pointer to a neutral corner of the frame, clicking nothing.

        The pointer is part of the screen the bot reads, so where it rests is
        vision state, not cosmetics.  FM-41 was the CLOSE cross re-drawn in its
        gold rollover image under a parked pointer; FM-46 is the harder version
        -- the forward arrow physically HIDDEN under it, because consecutive
        pages draw their button on the same few pixels and the previous click
        left the pointer exactly there.  A rollover can be read around; an
        occlusion cannot, so after acting on a balloon the pointer must leave
        it.  Runs AFTER ``click_delay`` at the call sites, so the click has
        landed before the pointer moves off the button.
        """
        w, h = self.frame_size
        fx, fy = int(w * PARK_POINT_FRAC[0]), int(h * PARK_POINT_FRAC[1])
        sx, sy = fx + self.offset[0], fy + self.offset[1]
        if self.dry_run:
            self.log(f"[dry-run] park pointer ({reason}) frame=({fx},{fy}) "
                     f"screen=({sx},{sy})")
            return
        if self._move_fn is not None:
            self._move_fn(sx, sy)
            return
        input_backends.current().move_to(sx, sy)

    def pointer_in_box(self, box: Tuple[int, int, int, int]) -> bool:
        """Is the OS pointer inside this FRAME box right now?

        False whenever the answer is unknowable (dry-run with no injected
        ``cursor_fn``, or a cursor query that fails) -- the one caller uses a
        True to justify moving the mouse, and a guess is not justification.
        """
        fn = self._cursor_fn
        if fn is None:
            if self.dry_run:
                return False

            def fn() -> Tuple[int, int]:
                # The BACKEND's pointer, not necessarily the OS one: under the
                # posted backend the game follows a pointer this process only
                # imagines, and that -- not the physical cursor -- is the one
                # sitting on the button.
                return input_backends.current().position()
        try:
            sx, sy = fn()
        except Exception:                 # pragma: no cover - defensive
            return False
        fx, fy = sx - self.offset[0], sy - self.offset[1]
        x0, y0, x1, y1 = (int(v) for v in box)
        return x0 <= fx < x1 and y0 <= fy < y1

    def _settle(self) -> None:
        """Let the UI catch up with a burst of clicks before re-reading."""
        if not self.dry_run and self.settle_s > 0:
            self.sleep_fn(self.settle_s)

    def identify(self, *, expect: Optional[str] = None,
                 parse_tasks: bool = False) -> ui.UiReading:
        """What is on screen right now."""
        return self.vision.identify(self.capture_fn(), expect=expect,
                                    parse_tasks=parse_tasks)

    def wait_for_ui(self, expect: str, *,
                    timeout: Optional[float] = None) -> ui.UiReading:
        """Poll until ``expect`` is on screen, or time out.

        The caller normally knows a UI is coming -- the toon is parked at a
        known NPC and its coordinate panel has just gone dark -- so this is
        the bridge between "it is due" and "it is here".  It returns whatever
        it last saw on timeout rather than raising, so a caller that guessed
        the wrong NPC gets a reading it can look at.
        """
        deadline = self.time_fn() + (
            self.step_timeout if timeout is None else timeout)
        reading = ui.UiReading(kind=ui.UI_NONE)
        while True:
            reading = self.identify(expect=expect)
            if reading.kind == expect:
                return reading
            if self.dry_run or self.time_fn() >= deadline:
                return reading
            self.sleep_fn(self.poll_interval)

    # -- dialogue ----------------------------------------------------------

    def advance_dialogue(self, state: Optional[ui.DialogueState] = None,
                         *, point: Optional[Tuple[int, int]] = None) -> bool:
        """Click a speech balloon's page button once.  True if a click went out.

        ``point`` short-circuits the read, which is what a tick-driven caller
        wants: it already has the reading that told it to call this, and
        re-capturing here would click a frame nobody looked at.

        The pointer is parked off the balloon afterwards (FM-46): the next
        page draws its button on the same few pixels, and a pointer left on
        the click point sits on top of it and hides it from the reader.
        """
        if point is None:
            if state is None:
                state = self.vision.detect_dialogue(self.capture_fn())
            point = state.click_point
        if point is None:
            return False
        self.click_point(point, "dialogue page button")
        self.park_pointer("dialogue page clicked")
        return True

    # -- gag shop ----------------------------------------------------------

    def click_gag(self, state: ui.GagShopState, track: str, level: int,
                  times: int = 1) -> int:
        """Click one gag cell ``times`` times; returns clicks issued.

        One click adds one of that gag to the cart -- which is why an order of
        five is five clicks and not a quantity field somewhere.
        """
        cell = state.cell(track, level)
        if cell is None:
            return 0
        for _ in range(max(0, int(times))):
            self.click_point(cell.centre, f"gag {track} L{level}")
        return max(0, int(times))

    def click_confirm(self, state: ui.GagShopState) -> bool:
        if state.confirm_point is None:
            return False
        self.click_point(state.confirm_point, "gag shop CONFIRM")
        return True

    def click_discard(self, state: ui.GagShopState) -> bool:
        """Empty the cart (the bin).  The one way to undo an over-buy."""
        if state.discard_point is None:
            return False
        self.click_point(state.discard_point, "gag shop DISCARD")
        return True

    def buy(self, order: GagOrder, *, confirm: bool = True,
            verify: bool = True, max_rounds: int = 30) -> BuyResult:
        """Put ``order`` in the cart and (by default) confirm the purchase.

        ``order`` maps ``(track, level) -> how many to ADD``, e.g.
        ``{("THROW", 3): 5}`` for five level-3 throw gags.

        **One click per cell per PASS, in the order's own order**, so the two
        attack tracks come out level however far down the order the pouch or
        the purse runs dry -- `restock_order` interleaves them THROW-first, and
        a pass-at-a-time is what turns that into alternating clicks rather than
        one track's whole column before the other's.  Between passes the shop is
        re-read, and **a cell that has GREYED OUT is finished**: the game greys
        a gag the toon may not add another of, so the grey-out is the game's own
        answer to "how many of this gag fit", which nothing this module can
        compute -- the carry limit and the pouch's free room are on no screen it
        reads.  That is the primary stop; the order's own quantity is the other.

        The cart badge is still read, and still under the module docstring's
        rule: it is what says how many clicks LANDED (so a dropped one is
        clicked again), and an *unreadable* badge is no evidence, so the cell
        falls back to counting the clicks this method issued and never gets
        extra ones.  A badge that stays put across two passes ends that cell
        too -- a shop refusing without grey is not a shop that will yield on the
        next click.

        ``max_rounds`` is the cap on passes, i.e. on clicks into any one cell.
        ``verify=False`` issues the whole order blind in a single pass, which is
        only useful when there is no screen to re-read.
        """
        frame = self.capture_fn()
        state = self.vision.read_gag_shop(frame)
        result = BuyResult(ok=False, requested=dict(order))
        if not state.present:
            result.reason = "the gag shop counter is not on screen"
            return result
        result.jellybeans_before = state.jellybeans

        wanted: GagOrder = {}
        baseline: Dict[GagKey, Optional[int]] = {}
        for key, qty in order.items():
            track, level = key
            cell = state.cell(track, level)
            if cell is None:
                result.unavailable.append(key)
                self.log(f"buy: no such cell {track} L{level}")
                continue
            if int(qty) > 0:
                wanted[key] = int(qty)
                # None for a cell that is already grey: `read_gag_shop` reads a
                # badge only on an available cell. Greyness itself is judged in
                # `_still_open`, when its rank comes up, so that one place -- and
                # one list, ``full`` -- answers "no more of these fit" whether
                # the cell was maxed before the trip or during it.
                baseline[key] = cell.cart

        if wanted and verify and not self.dry_run:
            self._fill_cells(state, wanted, baseline, result, max_rounds)
        else:
            # No screen worth re-reading: issue the order in one blind pass,
            # which is what a dry run wants and all `buy` ever used to do.
            for key, qty in wanted.items():
                result.clicked[key] = self.click_gag(state, key[0], key[1], qty)

        if confirm:
            self._settle()
            state = self.vision.read_gag_shop(self.capture_fn(),
                                              read_counts=False)
            if state.present:
                result.confirmed = self.click_confirm(state)
            else:
                self.log("buy: shop vanished before the tick could be clicked")

        result.ok = True
        after = self.vision.read_gag_shop(self.capture_fn(), read_counts=True)
        if after.present:
            result.jellybeans_after = after.jellybeans
        return result

    @staticmethod
    def _rank_groups(order: Sequence[GagKey]) -> List[List[GagKey]]:
        """Split an order into the rank groups `restock_order` built it from.

        A group is one cell per track, and the order is written a rank at a time
        -- so a group ends exactly where a TRACK REPEATS.  Reconstructing it
        that way rather than by level is what handles the tracks being unlocked
        to different depths: THROW's best and SQUIRT's best belong together even
        when those are levels 4 and 3.
        """
        groups: List[List[GagKey]] = []
        current: List[GagKey] = []
        seen: set = set()
        for key in order:
            if key[0] in seen:
                groups.append(current)
                current, seen = [], set()
            current.append(key)
            seen.add(key[0])
        if current:
            groups.append(current)
        return groups

    def _fill_cells(self, state: ui.GagShopState, wanted: GagOrder,
                    baseline: Dict[GagKey, Optional[int]],
                    result: BuyResult, max_rounds: int) -> None:
        """Work the order a RANK AT A TIME, top rank first.

        Each group is clicked one cell at a time in turn -- THROW, SQUIRT,
        THROW, ... -- until every cell in it is finished, and only then does the
        next group start.  That is the policy: max out the best gag of each
        track, then spend what is left of the pouch on the next best, and so on.
        A cell is finished when it GREYS OUT (the game's own "no more of these
        fit"), when the order's quantity is met, or when its badge has not moved
        for two passes.
        """
        for group in self._rank_groups(list(wanted)):
            state = self._fill_group(state, group, wanted, baseline, result,
                                     max_rounds)
            if state is None:
                return

    def _fill_group(self, state: ui.GagShopState, group: Sequence[GagKey],
                    wanted: GagOrder, baseline: Dict[GagKey, Optional[int]],
                    result: BuyResult,
                    max_rounds: int) -> Optional[ui.GagShopState]:
        """One rank of the order.  Returns the last screen read, or None."""
        pending = [key for key in group if self._still_open(state, key, result)]
        stuck: Dict[GagKey, int] = {}
        last_seen: Dict[GagKey, Optional[int]] = {}
        for _ in range(max(1, int(max_rounds))):
            if not pending:
                return state
            issued = self._pass_sizes(pending, wanted, result)
            for key in pending:
                if issued[key]:
                    result.clicked[key] = result.clicked.get(key, 0) + \
                        self.click_gag(state, key[0], key[1], issued[key])
            self._settle()
            state = self.vision.read_gag_shop(self.capture_fn())
            if not state.present:
                self.log("buy: shop no longer on screen")
                return None
            still: List[GagKey] = []
            for key in pending:
                if not self._still_open(state, key, result):
                    continue
                got = state.cell(*key).cart
                result.verified[key] = got
                if got is None:
                    # An abstention is not a shortfall (module docstring). With
                    # no evidence the cell is credited with the clicks issued,
                    # so it stops at the order and never gets extra ones.
                    landed = result.clicked.get(key, 0)
                else:
                    base = baseline.get(key)
                    landed = got - base if base is not None else got
                    if (issued[key] and last_seen.get(key) is not None
                            and got <= last_seen[key]):
                        stuck[key] = stuck.get(key, 0) + 1
                        if stuck[key] >= 2:
                            # Two passes, no movement, still not grey: the shop
                            # is refusing in a way it does not draw. One pass is
                            # not enough -- that is what a dropped click looks
                            # like, and those are worth a second try.
                            self.log(f"buy: {key[0]} L{key[1]} stuck at {got}"
                                     " -- the shop is refusing more")
                            continue
                    else:
                        stuck.pop(key, None)
                    last_seen[key] = got
                if landed < wanted[key]:
                    still.append(key)
            pending = still
        return state

    @staticmethod
    def _pass_sizes(pending: Sequence[GagKey], wanted: GagOrder,
                    result: BuyResult) -> Dict[GagKey, int]:
        """How many clicks each cell of a rank gets on this pass.

        **LEVEL THE CELLS FIRST, then raise them together.**  A rank whose cells
        hold 5 and 1 wants the emptier one brought up to the fuller one before
        either goes higher -- clicking both the same number of times keeps the
        gap for ever and ends at 10 and 6 where the toon wanted 6 and 5 (the
        user's own example, 2026-08-07).

        The order already carries what is needed to see it, with no reading:
        every cell of a rank was asked up to the SAME total, so what is left of
        a cell's ask (``wanted - clicked``) *is* how far below that total the
        toon is.  The cell furthest below therefore has the largest remainder,
        and a pass that gives each cell its excess over the smallest remainder
        levels the rank exactly.  Once level, everybody gets one.

        The catch-up pass is the one place `buy` clicks a cell more than once
        without looking, so a cell that greys out mid-catch-up wastes the rest
        of its burst -- which costs no jellybeans, and is bounded by the spread
        the rank started with.
        """
        left = {key: max(0, wanted[key] - result.clicked.get(key, 0))
                for key in pending}
        floor = min(left.values())
        catch_up = {key: n - floor for key, n in left.items()}
        if any(catch_up.values()):
            return catch_up
        return {key: 1 for key in pending}

    def _still_open(self, state: ui.GagShopState, key: GagKey,
                    result: BuyResult) -> bool:
        """Can another of this gag be added?  Records the answer when it cannot.

        **THE GREY-OUT.**  The game draws a cell the toon may not add another of
        in a darkened form of the same tile -- at its carry cap, with a full
        pouch, or with an empty purse -- and that is the only one of those three
        anything here can see.  Measured over
        ``reference_ui/gag_shop_filled_example*.png``: a maxed cell's
        tile-coloured fraction is **0.000** against 0.645 for the available cell
        beside it, so `indoor_ui` already reads it as ``unlocked=False`` with an
        enormous margin and this needs no detector of its own.
        """
        cell = state.cell(*key)
        if cell is not None and cell.unlocked:
            return True
        if key not in result.full:
            result.full.append(key)
            self.log(f"buy: {key[0]} L{key[1]} greyed out after "
                     f"{result.clicked.get(key, 0)} click(s) -- full")
        return False

    # -- task panel --------------------------------------------------------

    def read_task_panel(self, *, parse: bool = True) -> ui.TaskPanelState:
        return self.vision.read_task_panel(self.capture_fn(), parse=parse)

    def choose_task(self, panel: ui.TaskPanelState,
                    index: int) -> ChooseResult:
        """Click one card's Choose button.

        Refuses a just-for-fun card on a CHOICE panel, outright.  That is not a
        policy the caller can override here, because the marker means the task
        cannot advance the toon's story and the bot has no way to complete one
        -- and the card parses as an ordinary supported task, so nothing
        downstream would catch it (see `indoor_ui.is_just_for_fun`).

        On a RETURN panel the same card is a HAND-IN: the work is already done
        and Choose collects the reward, so the marker says nothing worth acting
        on. Refusing there stranded a live run (see
        `indoor_ui.TaskPanelState.selectable`).
        """
        if not panel.present:
            return ChooseResult(False, "no task panel on screen", panel=panel)
        if not 0 <= index < len(panel.offers):
            return ChooseResult(False, f"no card at index {index}",
                                panel=panel)
        offer = panel.offers[index]
        if offer.just_for_fun and panel.kind != ui.TASK_RETURN:
            return ChooseResult(False, "that card is marked 'Just for fun!'",
                                offer=offer, index=index, panel=panel)
        self.click_point(offer.choose_point, f"Choose task [{index}]")
        return ChooseResult(True, offer=offer, index=index, panel=panel,
                            dialogue_pending=True)

    def cancel_task_panel(self, panel: ui.TaskPanelState) -> bool:
        if not panel.present or panel.cancel_point is None:
            return False
        self.click_point(panel.cancel_point, "task panel Cancel")
        return True

    def pick_task(self, predicate: Optional[Callable[[ui.TaskOffer], bool]] = None,
                  *, panel: Optional[ui.TaskPanelState] = None,
                  parse: bool = True) -> ChooseResult:
        """Choose the first offered card that ``predicate`` accepts.

        Just-for-fun cards are filtered out before ``predicate`` ever sees
        them, so a caller cannot accidentally opt into one by writing a loose
        test.  With no predicate, the first selectable card is taken.

        On a RETURN panel every card is a hand-in and the first selectable one
        is the right answer, so the same call serves both screens.
        """
        if panel is None:
            panel = self.read_task_panel(parse=parse)
        if not panel.present:
            return ChooseResult(False, "no task panel on screen", panel=panel)
        candidates = panel.selectable
        if not candidates:
            skipped = len(panel.offers)
            return ChooseResult(
                False,
                f"none of the {skipped} card(s) are selectable"
                + (" (all just-for-fun)" if skipped else ""),
                panel=panel)
        for offer in candidates:
            if predicate is None or predicate(offer):
                return self.choose_task(panel, offer.index)
        return ChooseResult(False, "no offered card matched", panel=panel)


# ---------------------------------------------------------------------------
# The live loop's side of it
# ---------------------------------------------------------------------------

def _emit_panel_read(panel, outcome: str) -> None:
    """Record what an NPC's ToonTask panel actually read, and what came of it.

    Choosing a task is the one action in a visit the game will not take back,
    so it is also the one the bot is most likely to decline -- and until
    2026-08-06 there was **no task-card telemetry of any kind, in any
    recording**.  Settling why three consecutive Toon HQ trips came home
    empty meant replaying pinned PNGs through the reader by hand; the answer
    was one OCR line (`task_vocab.PLAYGROUND_SLOT`).

    Emitted once per CHOOSE action, which is once per appearance of the panel,
    not per tick.  Refusals carry the same per-card detail through
    ``navigate_mission._card_refusal``; this is the other half -- the panel
    that read NOTHING, the RETURN panel taken unparsed, and the card that was
    accepted, none of which a refusal can show.  Imported lazily and wrapped,
    because this module is meant to test with no recorder and no game.
    """
    try:
        from ttbot.mission.street_runtime import emit_event
        from ttbot.mission.navigate_mission import card_read_detail
    except Exception:  # noqa: BLE001 - telemetry never breaks the visit
        return
    try:
        emit_event("task_panel", {
            "outcome": outcome,
            "present": bool(panel is not None and panel.present),
            "kind": getattr(panel, "kind", None),
            "offers": [card_read_detail(o) for o in getattr(panel, "offers", ())],
            "selectable": len(getattr(panel, "selectable", ())),
        })
    except Exception:  # noqa: BLE001
        pass


class NpcUiSession:
    """Throttled reads and the action relay, for one visit to one NPC.

    `npc_interaction` decides *what* to do and `IndoorUiActions` knows *how*;
    this is the thin thing between them that the live loop actually holds.  It
    exists so the loop's tick body stays three lines -- ``read`` on the way in,
    ``perform`` on the way out -- rather than growing another dozen closure
    locals in a ``main()`` that has no unit tests.

    **The throttle is the point.**  `indoor_ui.detect_dialogue` walks every
    white blob in the frame and costs about 10 ms; the identification pass as a
    whole runs 3-12 ms depending on what it finds.  That is affordable while
    the toon is parked at an NPC with the controls off and nothing to steer,
    and it is not affordable every tick of a 30 fps loop.  So the scan is rate
    limited, and a skipped tick returns **None** -- which `npc_interaction`
    reads as "I did not look", not as "nothing was there".  Getting that
    distinction wrong would end conversations at the throttle rate.

    ``order_fn`` supplies the gag order when a counter comes up, and
    ``choose_predicate`` picks the card off a task panel.  Both are injected
    because both are policy the caller owns: the order comes from the gag stock
    the preflight gate just read, and which task to accept is `task_resolver`'s
    business, not this module's.
    """

    def __init__(
        self,
        actions: IndoorUiActions,
        *,
        scan_interval_s: float = 0.3,
        order_fn: Optional[Callable[[], GagOrder]] = None,
        choose_predicate: Optional[Callable[[ui.TaskOffer], bool]] = None,
        log: Callable[[str], None] = print,
        time_fn: Callable[[], float] = time.monotonic,
        vision: Any = None,
    ) -> None:
        self.actions = actions
        self.scan_interval_s = scan_interval_s
        self.order_fn = order_fn
        self.choose_predicate = choose_predicate
        self.log = log
        self.time_fn = time_fn
        # One vision per session, shared with the click layer by default.  The
        # two must agree about what is on screen: this class decides a counter
        # is up and `IndoorUiActions.buy` then re-reads it to verify its own
        # clicks, so a session reading a different screen from its actions is
        # not a configuration, it is a bug.
        self.vision = vision if vision is not None else actions.vision
        self._last_scan: Optional[float] = None
        self.last_reading: Optional[ui.UiReading] = None
        self.scans = 0

    def read(self, frame: Any, expect: Optional[str] = None) -> Any:
        """Identify the NPC screen in ``frame``, or None if throttled.

        Takes the frame the loop already captured rather than grabbing its own:
        a second grab would cost another capture and describe a different
        moment from the one every other reading this tick came from.
        """
        if frame is None:
            return None
        now = self.time_fn()
        if (self._last_scan is not None
                and now - self._last_scan < self.scan_interval_s):
            return None
        self._last_scan = now
        self.scans += 1
        self.last_reading = self.vision.identify(frame, expect=expect)
        self._unhide_button(self.last_reading)
        return self.last_reading

    def _unhide_button(self, reading: Any) -> None:
        """FM-46's heal: a balloon with no button under our own pointer.

        `identify` carries the bare balloon on ``reading.dialogue`` even when
        it found no button to make it actionable.  A present, button-less
        balloon with the OS pointer inside its box is the occlusion signature
        -- the button is a ~9 px glyph and the pointer graphic covers it whole
        -- so the pointer is moved off and the NEXT throttled scan sees the
        button through the ordinary path.  No click is issued from memory;
        the heal is only ever "get the hand off the screen".  It also covers
        pointers parked by clicks this module cannot bracket (the task panel's
        Choose lands where a later balloon's button appears).  Self-limiting:
        once parked, the pointer is no longer in the box.
        """
        dialogue = getattr(reading, "dialogue", None)
        if (getattr(reading, "kind", None) == ui.UI_NONE
                and dialogue is not None and dialogue.present
                and not dialogue.has_button
                and getattr(dialogue, "box", None) is not None
                and self.actions.pointer_in_box(dialogue.box)):
            self.actions.park_pointer("pointer was covering the balloon")
            self.log("NPC: pulled my own pointer off the balloon -- it was "
                     "parked on the page button and hiding it")

    def perform(self, action: str,
                point: Optional[Tuple[int, int]] = None) -> str:
        """Carry out one relayed action; returns a line for the console.

        Every route returns a sentence rather than raising, because the caller
        is a tick body inside a run that must not die over a click: an NPC
        screen the bot half-read is a reason to hand the room back to the user,
        never a reason to end the mission.
        """
        try:
            return self._perform(action, point)
        except Exception as exc:              # pragma: no cover - defensive
            return f"NPC UI: {action} failed - {exc!r}"

    def _perform(self, action: str,
                 point: Optional[Tuple[int, int]]) -> str:
        from ttbot.indoor import npc_interaction
        if action == npc_interaction.ADVANCE_DIALOGUE:
            if self.actions.advance_dialogue(point=point):
                # Say WHICH button, because the two mean opposite things about
                # what happens next -- an arrow means another line is coming
                # and a cross means the balloon should now go away -- and the
                # console line is what a watched live run has to read it off.
                reading = self.last_reading
                dialogue = getattr(reading, "dialogue", None)
                closing = bool(getattr(dialogue, "closes_conversation", False))
                what = "closed the balloon" if closing else "next line"
                return f"NPC: {what} (clicked frame {tuple(point)})"
            return "NPC: nothing to click on that balloon"

        if action == npc_interaction.CHOOSE_TASK:
            # A RETURN panel and a CHOICE panel are the same chrome and
            # opposite decisions, so they get opposite leniencies.
            #
            # A RETURN panel is a task the toon ALREADY has, finished, being
            # handed back -- it is what the trip was for, and every card on it
            # is one.  So it is taken without asking the predicate and without
            # paying for OCR: refusing here (because PaddleOCR was absent, say,
            # or the poster read badly) would strand the bot in front of the
            # very NPC it walked across town to reach.
            #
            # A CHOICE panel is a new commitment the game will not take back,
            # so it is parsed and put to the caller's predicate, and an
            # unreadable card is refused.  Same asymmetry as the gag badge:
            # match the leniency to which mistake is recoverable.
            panel = self.actions.read_task_panel(parse=False)
            if not panel.present:
                _emit_panel_read(None, "the task panel closed before I could pick")
                return "NPC: the task panel closed before I could pick"
            if panel.kind == ui.TASK_RETURN:
                result = self.actions.pick_task(None, panel=panel)
                _emit_panel_read(result.panel or panel, result.describe())
                return f"NPC: {result.describe()}"
            result = self.actions.pick_task(self.choose_predicate, parse=True)
            _emit_panel_read(result.panel or panel, result.describe())
            return f"NPC: {result.describe()}"

        if action == npc_interaction.BUY_GAGS:
            order = self.order_fn() if self.order_fn is not None else {}
            if not order:
                # Nothing wanted. Close the counter anyway: its Done button is
                # what puts the coordinate readout back, and the readout coming
                # back is how the rest of the run knows the toon is free.
                state = self.vision.read_gag_shop(self.actions.capture_fn(),
                                                  read_counts=False)
                if state.present and self.actions.click_confirm(state):
                    return "gag shop: nothing to buy - closed the counter"
                return "gag shop: nothing to buy"
            return f"gag shop: {self.actions.buy(order).describe()}"

        return f"NPC UI: unknown action {action!r}"
