"""Clicking the indoor NPC UIs: the gag shop counter and a task panel.

The reading half is `indoor_ui.py`; this is the half that acts.  The split is
the same one `combat_vision` / `combat_actions` use, and for the same reason --
everything above the click layer can then be exercised against a still capture
with no game running.

What a caller actually wants from this module is two sentences long:

    actions.buy({("THROW", 3): 5, ("SQUIRT", 3): 5})
    actions.pick_task(lambda offer: offer.task.kind == "DEFEAT_COG")

Everything else here is in service of those two being safe to call blind.

Two asymmetries carry the design
--------------------------------
**Never re-click on an unread badge.**  :meth:`IndoorUiActions.buy` verifies
its clicks by re-reading each cell's cart badge, which is a ~6 px digit that
abstains a good share of the time (`indoor_ui.read_cart_badge`).  A shortfall
is therefore only ever acted on when the badge was actually READ and read low;
an *unreadable* badge is left alone.  The asymmetry is not fussiness -- it is
which way the two errors point.  Buying too few gags costs a second trip to a
shop the bot already knows how to walk to; buying too many spends jellybeans
that cannot be refunded, and does it silently.  This is the same shape as
`battle_report`'s strict gag read and the opposite of the lenient homing lock,
both for the same underlying reason: match the leniency to which mistake is
recoverable.

**A cap is proved by a click that does nothing.**  The shop refuses to add a
gag past its per-gag carry limit or past what the toon can afford, and it
refuses silently -- the click simply has no effect.  So a round that issues
clicks and does not move the badge means STOP, not "click harder".  Without
that rule the retry loop spends its whole budget hammering a full cell.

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


def restock_order(stock: Any = None, *,
                  tracks: Sequence[str] = ("THROW", "SQUIRT"),
                  level: Optional[int] = None, target: int = 5) -> GagOrder:
    """Build the order that tops ``tracks`` up to ``target``.

    ``stock`` is a `gag_stock.GagStock` (or anything with ``count(track,
    level)``); without one every track is ordered at the full ``target``.

    **The level is the stock's own, per track** (``stock.stock_level_for`` --
    highest unlocked, capped at the fight level), because the order has to name
    a level the toon can actually buy.  A flat level 3 is what sent a toon whose
    tracks stop at level 1 into a shop where every level-3 cell was greyed out,
    to buy nothing and walk back in again.  Pass ``level`` to override, which is
    what a test wants and a caller normally does not.

    This mirrors the sufficiency rule exactly, and has to: `gag_stock` decides
    the toon is short at a level, and this is what goes and fixes it.  The two
    naming different levels is how a trip returns still short.
    """
    order: GagOrder = {}
    for track in tracks:
        want_level = level
        if want_level is None:
            chooser = getattr(stock, "stock_level_for", None)
            want_level = (chooser(track) if callable(chooser)
                          else DEFAULT_STOCK_LEVEL)
        have = int(stock.count(track, want_level)) if stock is not None else 0
        want = max(0, int(target) - have)
        if want:
            order[(track, int(want_level))] = want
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
        click_delay: float = 0.18,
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
            import pyautogui              # deferred: game-only dependency
            try:
                pyautogui.click(sx, sy)
            except Exception as exc:
                # A pointer resting in a screen CORNER makes pyautogui refuse every
                # call, keyboard ones included -- and the game window sat flush
                # against the screen's top-left live on 2026-08-05, so the game's
                # own corner IS a fail-safe point and a user reaching for it ended
                # a run. A refused click is treated as a click that did not land,
                # which every caller here already retries; see
                # `street_runtime.press_key` for the same guard on the F1 refresh.
                if type(exc).__name__ != "FailSafeException":
                    raise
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
        import pyautogui                  # deferred: game-only dependency
        try:
            # _pause=False: this can run on the live loop thread and must not
            # spend pyautogui's global 0.1 s pause on a pointer move.
            pyautogui.moveTo(sx, sy, _pause=False)
        except TypeError:                 # pragma: no cover - older pyautogui
            pyautogui.moveTo(sx, sy)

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
                import pyautogui          # deferred: game-only dependency
                pos = pyautogui.position()
                return int(pos[0]), int(pos[1])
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
            verify: bool = True, max_rounds: int = 3) -> BuyResult:
        """Put ``order`` in the cart and (by default) confirm the purchase.

        ``order`` maps ``(track, level) -> how many to ADD``, e.g.
        ``{("THROW", 3): 5}`` for five level-3 throw gags.

        Verification re-reads the cart badges and tops up a shortfall, under
        the two rules in the module docstring: an unread badge is never
        re-clicked, and a round whose clicks did not move the badge ends the
        loop (that is the shop refusing -- carry cap or jellybeans).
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
            if not cell.unlocked:
                result.unavailable.append(key)
                self.log(f"buy: {track} L{level} is locked -- skipping")
                continue
            if int(qty) > 0:
                wanted[key] = int(qty)
                baseline[key] = cell.cart

        for key, qty in wanted.items():
            result.clicked[key] = self.click_gag(state, key[0], key[1], qty)

        if verify and wanted and not self.dry_run:
            self._verify_cart(wanted, baseline, result, max_rounds)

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

    def _verify_cart(self, wanted: GagOrder,
                     baseline: Dict[GagKey, Optional[int]],
                     result: BuyResult, max_rounds: int) -> None:
        """Re-read badges and top up genuine, readable shortfalls."""
        pending = dict(wanted)
        last_seen: Dict[GagKey, Optional[int]] = {}
        for _ in range(max(0, max_rounds - 1)):
            if not pending:
                break
            self._settle()
            state = self.vision.read_gag_shop(self.capture_fn())
            if not state.present:
                self.log("verify: shop no longer on screen")
                return
            still: GagOrder = {}
            for key, qty in pending.items():
                cell = state.cell(*key)
                got = cell.cart if cell is not None else None
                result.verified[key] = got
                if got is None:
                    # Abstention, not evidence.  Re-clicking here is how a
                    # confident bot double-buys; see the module docstring.
                    self.log(f"verify: {key[0]} L{key[1]} badge unreadable "
                             "-- leaving it alone")
                    continue
                base = baseline.get(key)
                added = got - base if base is not None else got
                short = qty - added
                if short <= 0:
                    continue
                if last_seen.get(key) is not None and got <= last_seen[key]:
                    # Clicks went in and the badge did not move: the shop is
                    # refusing (carry cap, or not enough jellybeans).
                    self.log(f"verify: {key[0]} L{key[1]} stuck at {got} "
                             "-- the shop is refusing more")
                    continue
                cap = self._notepad_cap(state, key)
                if cap is not None and got >= cap:
                    self.log(f"verify: {key[0]} L{key[1]} at its cap {cap}")
                    continue
                self.log(f"verify: {key[0]} L{key[1]} short by {short} "
                         "-- clicking again")
                result.clicked[key] = result.clicked.get(key, 0) + \
                    self.click_gag(state, key[0], key[1], short)
                last_seen[key] = got
                still[key] = qty
            pending = still

    @staticmethod
    def _notepad_cap(state: ui.GagShopState, key: GagKey) -> Optional[int]:
        """The notepad's per-gag cap, when it plausibly describes ``key``.

        The notepad describes whichever gag was last clicked, and this module
        cannot see which -- so the cap is only ever used to STOP clicking,
        never to justify more.  Wrong-gag caps therefore cost at most an
        under-buy, which the caller can see in the result.
        """
        pad = state.notepad
        if pad is None or pad.maximum is None:
            return None
        return pad.maximum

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
