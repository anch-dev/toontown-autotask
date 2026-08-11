"""What to do about the UI an NPC just put on the screen.

`indoor_visit` walks the toon through the door, up to the NPC and back out
again.  This is the bit in the middle that used to be the user's: the shop
counter, the task panel, and the speech balloons that bracket both.  It decides
*what* to do each tick; it clicks nothing itself, exactly as `indoor_visit`
presses no keys -- the caller performs the action and the live loop is the only
place in the run that owns a mouse.

What replaced the old signal
----------------------------
"The conversation is over" used to mean "the F1 coordinate panel went away and
came back".  That was only ever true of ONE of the three UIs.  The gag shop's
grid does cover the readout; the task panel is anchored at x 5..300 and the
readout sits at x 411..537, so it never touched it; and
``reference_ui/indoor_ui/dialogue_bubble_with_coord_bubble.png`` shows a
balloon up with the coordinate panel *fully readable beside it*.  So a
dialogue-only NPC -- which is every VISIT and every DELIVER task -- produced no
signal at all and the bot waited at the counter until someone came along.

Now the UI is read directly (`indoor_ui.identify`) and the conversation is over
when nothing actionable has been on screen for :data:`DEFAULT_QUIET_HOLD_S`,
having seen at least one thing.  That last clause is the whole safety of it: a
machine that has recognised nothing never claims the conversation ended, it
hands back to the caller's fallback and, failing that, to the user.

Three rules that are not obvious
--------------------------------
**A balloon is only actionable when it carries a page button.**  `indoor_ui`
enforces that and this module inherits it.  A button-less balloon is the NPC
talking *at* a panel -- both reference task screens show one -- so it is the
panel that wants clicking, not the balloon.  There are two such buttons, the
blue forward arrow and the CLOSE cross that the LAST line of a conversation
carries instead -- three glyphs, since the cross has a red resting image and a
gold one under the mouse (FM-41) -- and this module treats them identically:
all are "click here", and the conversation ends the way it always did, by the
balloon not coming back.  Knowing about only the arrow is what left a live visit stuck --
the closing balloon was never actionable, so it was never dismissed, the quiet
clock ran out under it, and the bot walked off believing a conversation it had
not finished was over.  (It could not actually walk anywhere: a balloon shoves
the F1 coordinate bubble into a clipped corner, so the exit leg then died on
"no coordinate lock".  That symptom is downstream of this one.)

**One action per appearance of a UI, not one per tick.**  A panel stays on
screen for several ticks after Choose is clicked, and a shop counter for
several after the tick is.  Re-firing on those ticks would choose a second
task or buy a second cartful.  So an action arms again only after its UI has
been *off* the screen, and there is a hard cap on top of that -- which is the
same asymmetry `indoor_ui_actions.buy` is built on: an under-click costs a
retry, an over-click spends something that cannot be got back.

**An unnameable screen is not an empty screen.**  `indoor_ui` names three UIs
and the Pet Shop's "Adopt a Doodle" menu is none of them, so until FM-92 a
panel covering the whole HUD counted here as *nothing on screen*: the quiet
clock ran under it and the visit reported the conversation over while the
readout, the exit and the Shticker book's corner were all still behind a
panel.  :data:`UI_DISMISSABLE` is the reader saying "some screen is up and it
is carrying the game's cancel disc"; :meth:`NpcInteraction._step_dismiss`
clicks it, under a much tighter cap than anything else here, because it is the
one action this machine takes without knowing what it is acting on.

**Giving up is not failing.**  Nothing here can fail a task.  Every exhausted
cap and the overall timeout stand the machine down (:attr:`stood_down`), and
the caller falls back to what it did before this module existed: park, watch
for the user's own walk out, and say on the console why.  The toon has already
travelled here and stepped inside; throwing that away over an unrecognised
screen would be the worse error by far.

Pure and clock-injected like `indoor_visit` and `building_exit`: stdlib only,
the reading is handed in already made, so it unit-tests with no game, no cv2
and no captures.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

# What the caller should do about this tick.
WAIT = "WAIT"
ADVANCE_DIALOGUE = "ADVANCE_DIALOGUE"   # click `click_point` once
CHOOSE_TASK = "CHOOSE_TASK"             # pick a card off the task panel
BUY_GAGS = "BUY_GAGS"                   # run the restock order through the shop
DONE = "DONE"                           # the conversation is over; walk out
GIVE_UP = "GIVE_UP"                     # stand down, hand back to the user

# UI kind names, duck-typed as literals so this module never imports `indoor_ui`
# (which would drag cv2 into a pure state machine).  They are `indoor_ui`'s and
# there is exactly one vocabulary for them.
UI_NONE = "NONE"
UI_GAG_SHOP = "GAG_SHOP"
UI_TASK_PANEL = "TASK_PANEL"
UI_DIALOGUE = "DIALOGUE"
UI_DISMISSABLE = "DISMISSABLE"

ACTIONABLE = (UI_GAG_SHOP, UI_TASK_PANEL, UI_DIALOGUE, UI_DISMISSABLE)

# Nothing actionable for this long, having seen something, ends the
# conversation.  Generous on purpose: it has to span the gap between clicking
# the last line of dialogue and the panel that follows it appearing, and
# leaving early walks the toon out from under a conversation it started.
DEFAULT_QUIET_HOLD_S = 3.0
# Between dialogue clicks.  The next line needs a moment to render, and a
# second click landing on the same line is a line skipped.
DEFAULT_ADVANCE_COOLDOWN_S = 0.7
# Between the heavier actions, which swap the whole panel out.
DEFAULT_ACT_COOLDOWN_S = 2.0
# Ceilings.  None of these is expected to bite; they exist so that a UI the bot
# reads but cannot actually dismiss ends as a stand-down instead of a loop.
DEFAULT_MAX_ADVANCES = 60
DEFAULT_MAX_CHOOSES = 3
DEFAULT_MAX_BUYS = 2
# ...and how many screens this machine will try to click AWAY (FM-92).  Much
# tighter than the dialogue cap, because a dismissal is a guess: this machine
# does not know what it is closing, only that the reader found the game's
# cancel disc on something it could not name.  Three covers a panel stacked on
# a panel; past that the screen is not going and the stand-down -- park, let
# the user walk the toon out -- is the honest answer.
DEFAULT_MAX_DISMISSALS = 3
DEFAULT_TIMEOUT_S = 180.0


class NpcInteraction:
    """Read what the NPC put up, act on it, and know when it is finished.

    ``expect`` is what the caller believes is coming, from the task that sent
    the toon here -- see :func:`expectation_for`.  It is passed straight
    through to `indoor_ui.identify`, where it only ever reorders the detectors,
    and this module does not consult it at all.  That is deliberate: an
    expectation that could decide would have a COMPLETE turn-in clicking a gag
    grid because that is what it was told to look for.
    """

    def __init__(
        self,
        *,
        expect: Optional[str] = None,
        quiet_hold_s: float = DEFAULT_QUIET_HOLD_S,
        advance_cooldown_s: float = DEFAULT_ADVANCE_COOLDOWN_S,
        act_cooldown_s: float = DEFAULT_ACT_COOLDOWN_S,
        max_advances: int = DEFAULT_MAX_ADVANCES,
        max_chooses: int = DEFAULT_MAX_CHOOSES,
        max_buys: int = DEFAULT_MAX_BUYS,
        max_dismissals: int = DEFAULT_MAX_DISMISSALS,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        self.expect = expect
        self.quiet_hold_s = quiet_hold_s
        self.advance_cooldown_s = advance_cooldown_s
        self.act_cooldown_s = act_cooldown_s
        self.max_advances = max_advances
        self.max_chooses = max_chooses
        self.max_buys = max_buys
        self.max_dismissals = max_dismissals
        self.timeout_s = timeout_s

        self.seen_any = False           # has ANY UI been recognised here?
        self.finished = False
        self.stood_down = False
        self.reason = ""
        self.last_kind = UI_NONE
        # Where an ADVANCE_DIALOGUE should land.  Carried on the object rather
        # than returned so the action stays a plain string and the existing
        # relays (`preflight.restock_tick`, `task_executor`) keep their shape.
        self.click_point: Optional[Tuple[int, int]] = None

        self.advances = 0
        self.chooses = 0
        self.buys = 0
        self.dismissals = 0

        self._started: Optional[float] = None
        self._quiet_since: Optional[float] = None
        self._last_act: Optional[float] = None
        self._panel_open = False
        self._shop_open = False
        self._chose_this_panel = False
        self._bought_this_shop = False

    # -- what the caller shows ---------------------------------------------

    @property
    def active(self) -> bool:
        """Should the caller still be asking this machine anything?"""
        return not (self.finished or self.stood_down)

    def describe(self) -> str:
        if self.stood_down:
            return f"at the NPC - {self.reason or 'over to you'}"
        if self.finished:
            return "at the NPC - conversation over"
        if self.last_kind == UI_GAG_SHOP:
            return "at the counter - buying gags"
        if self.last_kind == UI_TASK_PANEL:
            return "at the NPC - reading the task panel"
        if self.last_kind == UI_DIALOGUE:
            return "at the NPC - listening"
        if self.last_kind == UI_DISMISSABLE:
            return "at the NPC - closing a screen I cannot name"
        if self.seen_any:
            return "at the NPC - waiting for the next screen"
        return "at the NPC - waiting for them to say something"

    # -- the tick ----------------------------------------------------------

    def update(self, now: float, reading: Any = None) -> str:
        """Feed one tick and get the action for it.

        ``reading`` is an `indoor_ui.UiReading`, or **None** for "I did not
        look this tick".  None is not the same as "nothing on screen" and is
        not treated as such: the caller throttles the scan (it walks every
        white blob in the frame), and letting a skipped tick advance the quiet
        clock would end conversations at the throttle rate rather than at the
        NPC's.
        """
        if not self.active:
            return DONE if self.finished else GIVE_UP
        if self._started is None:
            self._started = now
        if now - self._started >= self.timeout_s:
            return self._stand_down(
                f"nothing I could act on in {self.timeout_s:.0f}s"
            )
        if reading is None:
            return WAIT

        kind = getattr(reading, "kind", UI_NONE)
        self.last_kind = kind
        if kind not in ACTIONABLE:
            return self._step_quiet(now)

        self.seen_any = True
        self._quiet_since = None
        if kind == UI_DIALOGUE:
            return self._step_dialogue(now, reading)
        if kind == UI_DISMISSABLE:
            return self._step_dismiss(now, reading)
        if kind == UI_TASK_PANEL:
            return self._step_panel(now)
        return self._step_shop(now)

    # -- per-UI ------------------------------------------------------------

    def _step_dialogue(self, now: float, reading: Any) -> str:
        """A click-to-continue balloon: click it, once per line.

        A balloon means whatever panel was up has gone -- the NPC does not talk
        over its own counter -- so both "have I acted on this one" latches are
        released here.  That is what lets a hand-in (return panel, dialogue,
        then a fresh offer panel) run to the end without the second panel being
        mistaken for the first still sitting there.
        """
        self._panel_open = False
        self._shop_open = False
        self._chose_this_panel = False
        self._bought_this_shop = False
        dialogue = getattr(reading, "dialogue", None)
        point = getattr(dialogue, "click_point", None)
        if point is None:
            return WAIT
        if self.advances >= self.max_advances:
            return self._stand_down(
                f"still talking after {self.advances} clicks"
            )
        if not self._cooled(now, self.advance_cooldown_s):
            return WAIT
        self.click_point = tuple(point)
        self.advances += 1
        self._last_act = now
        return ADVANCE_DIALOGUE

    def _step_dismiss(self, now: float, reading: Any) -> str:
        """A screen nobody can name, carrying the game's cancel disc: close it.

        FM-92.  The Pet Shop's "Adopt a Doodle" panel is the one an NPC visit
        can raise -- the toon bumps the clerk and gets a minigame menu instead
        of a conversation -- and until this existed it was simply invisible to
        this machine: an unnameable screen counts as NOTHING on screen, so the
        quiet clock ran under it and the visit "finished" behind a panel that
        was still covering the HUD, the coordinate readout and the exit.

        Relayed as :data:`ADVANCE_DIALOGUE`, which is not a fudge: that action
        means *click ``click_point`` once*, which is exactly the errand, and
        every relay between here and the mouse already carries it.  What is
        different is the CAP -- see :data:`DEFAULT_MAX_DISMISSALS` -- because
        this machine does not know what it is closing, so an unbounded retry
        would be a machine clicking hopefully at the screen for three minutes.

        Both panel latches are released for the same reason
        :meth:`_step_dialogue` releases them: whatever was up is gone, or this
        would not be the frame's answer.
        """
        self._panel_open = False
        self._shop_open = False
        self._chose_this_panel = False
        self._bought_this_shop = False
        point = getattr(reading, "click_point", None)
        if point is None:
            return WAIT
        if self.dismissals >= self.max_dismissals:
            return self._stand_down(
                f"a screen I cannot name is still up after "
                f"{self.dismissals} attempts to close it"
            )
        if not self._cooled(now, self.act_cooldown_s):
            return WAIT
        self.click_point = tuple(point)
        self.dismissals += 1
        self._last_act = now
        return ADVANCE_DIALOGUE

    def _step_panel(self, now: float) -> str:
        if not self._panel_open:
            self._panel_open = True
            self._chose_this_panel = False
        self._shop_open = False
        if self._chose_this_panel:
            return WAIT
        if self.chooses >= self.max_chooses:
            return self._stand_down(
                f"the task panel is still up after {self.chooses} picks"
            )
        if not self._cooled(now, self.act_cooldown_s):
            return WAIT
        self.chooses += 1
        self._chose_this_panel = True
        self._last_act = now
        return CHOOSE_TASK

    def _step_shop(self, now: float) -> str:
        if not self._shop_open:
            self._shop_open = True
            self._bought_this_shop = False
        self._panel_open = False
        if self._bought_this_shop:
            return WAIT
        if self.buys >= self.max_buys:
            return self._stand_down(
                f"the counter is still up after {self.buys} purchases"
            )
        if not self._cooled(now, self.act_cooldown_s):
            return WAIT
        self.buys += 1
        self._bought_this_shop = True
        self._last_act = now
        return BUY_GAGS

    # -- nothing on screen -------------------------------------------------

    def _step_quiet(self, now: float) -> str:
        """No actionable UI.  The end of the conversation, or the start of it.

        A machine that has never recognised anything does NOT get to call the
        conversation over -- it has no evidence one ever started, and saying
        DONE would walk the toon out of a room it may not even have got to the
        NPC in.  It waits, and the timeout above is what eventually stands it
        down in favour of the caller's fallback.
        """
        self._panel_open = False
        self._shop_open = False
        if not self.seen_any:
            return WAIT
        if self._quiet_since is None:
            self._quiet_since = now
            return WAIT
        if now - self._quiet_since < self.quiet_hold_s:
            return WAIT
        self.finished = True
        self.reason = (
            f"nothing on screen for {self.quiet_hold_s:.0f}s after "
            f"{self._acted_summary()}"
        )
        return DONE

    # -- helpers -----------------------------------------------------------

    def _cooled(self, now: float, cooldown: float) -> bool:
        return self._last_act is None or now - self._last_act >= cooldown

    def _acted_summary(self) -> str:
        bits = []
        if self.advances:
            bits.append(f"{self.advances} line(s)")
        if self.chooses:
            bits.append(f"{self.chooses} pick(s)")
        if self.buys:
            bits.append(f"{self.buys} purchase(s)")
        if self.dismissals:
            bits.append(f"{self.dismissals} screen(s) closed")
        return ", ".join(bits) or "nothing"

    def _stand_down(self, reason: str) -> str:
        self.stood_down = True
        self.reason = reason
        return GIVE_UP


# ---------------------------------------------------------------------------
# What the task that sent us here expects to see
# ---------------------------------------------------------------------------

# Task kinds, as `task_reader` spells them.  Duck-typed literals again.
_VISIT = "VISIT"
_DELIVER = "DELIVER"
_COMPLETE = "COMPLETE"


def expectation_for(task_kind: Optional[str]) -> Optional[str]:
    """Which UI a task of this kind opens with, or None for "no idea".

    Only a HINT, and only ever used to reorder `indoor_ui.identify`'s
    detectors -- which is why getting it wrong costs one detector call and
    nothing else.  The flows, as the game runs them:

      VISIT / DELIVER   the NPC just talks.  No panel: the task completes on
                        the conversation, and a delivery is a visit carrying
                        something.
      COMPLETE          the turn-in panel comes up FIRST (``return_task_screen``
                        -- a green COMPLETE poster with a Choose button), and
                        the dialogue follows the pick.

    A gag-shop trip is not a task and does not come through here; its caller
    passes :data:`UI_GAG_SHOP` outright.
    """
    if task_kind == _COMPLETE:
        return UI_TASK_PANEL
    if task_kind in (_VISIT, _DELIVER):
        return UI_DIALOGUE
    return None
