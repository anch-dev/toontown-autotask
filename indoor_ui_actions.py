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

Not handled: NPC dialogue
-------------------------
Choosing a ToonTask drops the toon into a few click-to-continue speech
balloons.  No reference capture shows one, so there is no calibration for
where they are or what dismissing one looks like, and this module does not
pretend otherwise: :meth:`choose_task` returns as soon as the Choose click is
issued and says in its result that dialogue is pending.  Advancing it is the
caller's, and wants a capture first.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import indoor_ui as ui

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
            return f"no task chosen: {self.reason}"
        what = self.offer.describe() if self.offer else "?"
        tail = " (dialogue pending)" if self.dialogue_pending else ""
        return f"chose {what}{tail}"


# ---------------------------------------------------------------------------
# Order helpers
# ---------------------------------------------------------------------------

def restock_order(stock: Any = None, *,
                  tracks: Sequence[str] = ("THROW", "SQUIRT"),
                  level: int = 3, target: int = 5) -> GagOrder:
    """Build the order that tops ``tracks`` up to ``target`` at ``level``.

    ``stock`` is a `gag_stock.GagStock` (or anything with ``count(track,
    level)``); without one every track is ordered at the full ``target``.

    The defaults are the sufficiency rule's own numbers -- `gag_stock` calls a
    toon under-gagged when THROW and SQUIRT are both spent at level 3 -- so
    ``restock_order(stock)`` is the order that answers a GAG_SHOP preflight.
    """
    order: GagOrder = {}
    for track in tracks:
        have = int(stock.count(track, level)) if stock is not None else 0
        want = max(0, int(target) - have)
        if want:
            order[(track, level)] = want
    return order


# ---------------------------------------------------------------------------
# The click layer
# ---------------------------------------------------------------------------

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
            pyautogui.click(sx, sy)
        if self.click_delay > 0:
            self.sleep_fn(self.click_delay)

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

        Refuses a just-for-fun card outright.  That is not a policy the caller
        can override here, because the marker means the task cannot advance
        the toon's story and the bot has no way to complete one -- and the
        card parses as an ordinary supported task, so nothing downstream would
        catch it (see `indoor_ui.is_just_for_fun`).
        """
        if not panel.present:
            return ChooseResult(False, "no task panel on screen", panel=panel)
        if not 0 <= index < len(panel.offers):
            return ChooseResult(False, f"no card at index {index}",
                                panel=panel)
        offer = panel.offers[index]
        if offer.just_for_fun:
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
