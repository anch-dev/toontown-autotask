# Development milestones

This file is the maintained goal tracker for the bot. The top unchecked
milestone is the current one. Update it as work lands.

## Target: the autonomous loop

Figure out where to go, go there, repeat — with task OCR deciding the
destination, **model-based navigation over the game's own collision geometry**
getting there, cog detection avoiding (or seeking) fights, and a state machine
noticing when anything goes wrong.

## LAG no longer costs the run its position (2026-08-08, FM-87)

User-reported: *"LAG / prolonged lack of shticker book leads to a backtoPG
reset... instead, hold off, the situation may recover itself. if it never
recovers for several minutes, the bot ends gracefully."*

The chain was working as designed and still wrong at the end. A stall blanks
the F1 panel, `COORDS_LOST` fires at 10 s, the reset finds no Shticker book
icon and DEFERs (FM-58) — and then the stall ends and **both signals come back
within a tick of each other, with the icon always first**, because it is a
template match on static chrome while the panel needs an F1 press, an OCR pass
and five smoother samples. So "the corner serves the book again" was the tick
the teleport committed on, and nothing re-examined the evidence for it.

Two fixes: a `COORDS_LOST` reset that has clicked nothing re-proves its cause
for `COORDS_RECHECK_S` (3.0) and stands down if a real read arrives inside it;
and the deferral bounce, which had no end at all, is bounded by `--lag-hold`
(180 s) into a park plus an `--auto` stand-down.

The threshold is sized against the race and sits in a measured gap. Over all 47
deferral bounces off the corner, the gap between *the corner serving again* and
*the panel reading again* runs `0.0 x6 … +2.6 x4 | +5.7 +5.9 …` — so the icon
really does come back first, the panel follows inside ~2.6 s, and 3.0 has 0.4 s
of clearance below and 2.7 s above.

**What it buys is 2 wrong teleports, not twenty**, and the arithmetic is worth
keeping: only 19 of those 47 bounces came from a `COORDS_LOST` anomaly at all,
and only 2 of the 18 quick ones did. The same narrowing that makes the fix rare
is what stops it abandoning the 16 resets that ought to run.

**The discriminator this did NOT ship is the interesting part.** "A live client
keeps drawing", scored as frame-to-frame motion, separates a frozen client from
a driving one by two orders of magnitude — and is useless, because a blind bot
releases its keys, so the toon stands still and the scene goes quiet for a
reason that has nothing to do with the client. Blind-but-live medians 0.22
against a frozen client's 0.11. The prototype would have parked 15 of the 45
recorded episodes the reset chain recovers today; `lag_hold.py`'s docstring
keeps the measurement so nobody rebuilds it.

**Still to do:** no recording on disk shows the reported incident — all 45 are
panel failures with the world plainly still moving — so the live run is what
this wants, and what it must show first is the REGRESSION check: an ordinary
`COORDS_LOST` still teleporting, three seconds later.

## A busy NPC is bumped again instead of ending the run (2026-08-06, FM-80)

User-reported, watched live: an NPC already talking to another player answers
the bot's bump with nothing at all, so the visit parked at it showing the
approach mission's own `MISSION COMPLETE` — and, once the reset budget was
spent, for ever, because `indoor_visit.ESCALATE` is one-shot and a refused
`_return_to_playground` parked silently.

`indoor_visit.BACK_OFF` now reverses out of a silent NPC for 1.5 s and walks
back into it, three times, before the give-up clock is even started — the cheap
answer before the expensive one, as `unstick_recovery` precedes the book reset.
Both callers get it (the gag shop has two counters however many toons are in
the room). The reverse is bounded by clock, 8 units of measured displacement
and a 6-unit keep-out round the doormat, because the exit door is only
18.9-22.3 units behind the NPC and reversing through it would confirm a
walk-out that never happened. A hopeless visit with no reset left now FAILS
loudly instead of parking mute.

Offline only so far — 2 743 tests green (the four known-broken inherited ones
aside). **The reverse distance is what to watch on the first live run**: real
backwards speed is unmeasured, and if it is near 10 units/s the displacement
bound will end the reverse around 0.8 s rather than the full 1.5.

## Navigation plans over the game's own geometry, and it is the DEFAULT (2026-08-06)

**docs/NAVIGATION.md is the reference; this is the landing note.**

The bot no longer drives a hand-drawn polyline. TTR ships its DNA as plain XML
inside the phase multifiles, in **the same coordinate frame the F1 panel reads**
— no registration, no affine fit — and every street module carries horizontal
`CollisionPolygon`s that ARE the floor the client's ray lands on. So the
walkable area is not approximated, it is read: `tools/extract_world.py` (OFFLINE
ONLY — panda3d must never reach the driving path) writes `data/world/<zone>.json`,
`ttbot/navigation/world_region.py` rasterises it at 1 unit/cell, and
`field_planner.FlowField` runs a clearance-shaped Dijkstra out from the GOAL
over every walkable cell.

**Why it is better is not "shorter routes".** A polyline has a lateral error,
and every unit the toon is pushed sideways is an error the follower then works
to undo — which is precisely the wrong reflex when the thing that pushed it was
a cog. A field has no route to deviate from: displacement is free, needs no
re-plan, and produces no cross-track term. That closes FM-72 by deleting its
premise and closes the live half of FM-2.

**Measured**, same injected tour, restricted to Loopy Lane driving ticks so the
zone mix is not a confound (`tools/ab_nav_report.py`): a cog on screen **7.8%**
of ticks against the graph's **22.0%**, a cog BLOCKING the way **0.3%** against
**4.0%**, nearest-cog p90 apparent size 0.0566 against 0.0765 (0.045 is the
calibrated "far" line, so bigger is closer). **Battles per 100 units — the
metric this was built to settle — did NOT separate** (0 in 2 311 units against
1 in 2 143); battles are rare events and would need dozens of runs. Say that
plainly rather than quoting the battle count.

Three things it gets wrong if you are not careful, all found by measuring
rather than reasoning, all fixed: a **playground's terrain is a PROP** (loading
it again unrotated stamps a second playground 90° out — 18% of TTC's region that
no recorded pose ever stood on); **a floor is not automatically somewhere to
walk** (the ponds are floors, and the surface at a point is the TOPMOST floor
over it, not "a floor below the line" — testing them one at a time calls 29% of
the playground water); and **a walkable approach is not a REACHABLE one** (Toon
Hall's standoff sat in a 77 sq unit porch the barrier subtraction had pinched
off, so the visit resolved and could not be driven).

The seam is one method. `build_steering_context` asks
`follower.walkable_areas()`, and `GapPlanner._wall_blocks` only ever calls
`contains` — so handing it the region instead of two drawn rectangles changes
what the histogram SEES **without one line of the histogram changing**. Cog
avoidance, `AvoidanceState`, the recorder and replay are untouched, because they
consume the `ControlCommand`, not the thing that produced it. Do not "improve"
that seam. (The dashboard is the one place that had to learn the difference, and
only to DRAW it: a model-planned leg shades the walkable region and the field's
traced line instead of corridor rectangles.)

Falls back to the graph **per leg** for any zone with no extracted world
(interiors, tunnel mouths), so nothing is refused for want of one. `--nav graph`
restores the old path for a whole run.

Offline (2026-08-06): `tools/evaluate_field_nav` arrives on **256/274** simulated
door-to-tunnel drives (sillystreet 88/88, ttc 45/48, punchlineplace 45/48; the
three TTC failures are all routes to `goofyspeedway`, a zone nothing should route
to). `donaldsdock` is extracted, passes every zone-generic test and arrives on
only **16/28** — the warning that a zone passing `validate_world` can still be
undrivable. Suite 2647 tests, 16 skipped, four known-broken inherited failures.

**What has NOT been done**: a live A/B with enough runs to move the battle
count, and a live VISIT to a TTC playground building (the first leg ever driven
to a door with no graph node).

## The supervisor now restarts a frozen CLIENT (2026-08-06, FM-75)

The longest single loss on record was not the bot: `20260805-084029-flight`
spent **3.98 hours** — 411 073 of 424 752 ticks, 97% — in RESET, bit-identical
at `(23.951, 23.562)`, because a client that stops serving the world also stops
drawing the Shticker book icon that RESET is waiting for. None of the
supervisor's three triggers could see it: the client is in the world, the bot
has not exited, and the status line reads RESETTING rather than IDLE. Two
shorter deaths the same way (`20260806-044210`, 727 s; `20260806-061228`,
262 s).

`ttbot/recovery/world_freeze.py` is the fourth trigger and it is a pure
function over `(t, x, y, heading, state)`: bit-identical pose **and heading**
plus an unchanged `mission_state` for 180 s, in a state the bot is trying to
move in. Heading is what leaves the (solved) wedge path alone — 21 of 23
recorded wedges free themselves in a median 8.1 s and a wedged toon still turns
— and excluding the deliberate parks (IDLE, DONE, FAILED, BATTLE, RECOVER LAFF,
which hold a pose for 434 s, 382 s, 191 s and hours respectively) is what makes
a three-minute threshold possible at all. Over all 128 recordings on disk the
longest such run that RECOVERED is 111.5 s and the shortest that never did is
262 s, so 180 sits mid-gap at 1.6× the worst healthy episode.

Poses come from the run's own flight-recorded `telemetry.jsonl`
(`TelemetryTail`), which is the same stream the tests replay, so shipped code
and regression suite read byte-identical input.
`tools/build_freeze_fixture.py` harvests the episodes into
`tests/test_fixtures/freeze_episodes.json` and `tests/test_world_freeze.py`
asserts every fatal one fires and no self-clearing one does.
**Still to confirm live: the ACTION** — stop the bot, close-then-terminate the
client, `ensure_playable` back in through the launcher, restart. Provoke it by
killing the client by hand.

## Two perception faults found in one 6-minute supervised run (2026-08-05, live)

The run reached Punchline Place, banked three real cog defeats, and then broke
in two independent ways within a minute of each other. Both were found the same
way — **render the frame before forming a hypothesis** — and both had been
present, unnoticed, in older recordings.

**FM-68: 21 "battles won" in 90 seconds, with no cog on screen.** The driving
path's battle signal is one cheap red blob (`is_battle_frame` → `find_panel`:
hue, 1.5% of frame area, 35% of frame width, aspect 1.9–2.9) and Punchline
Place's orange building façade satisfies all four. The fight then "exited" on
the first eight coordinate reads — 0 rounds, no panel, no roster — and the
handler called it a WIN, banking a defeat nobody fought; the hunt's tally ran
5/5 → 26/5 while the VERIFY book read that would have corrected it (`4/5`,
correct, every lap) was deferred by the next phantom. It is self-sustaining:
each phantom drops the runner into ACQUIRING, where the coordinate lock is
legitimately not ready, which is half the entry condition.

Two layers landed. `find_panel` now also asks WHERE: the battle UI is a centred
HUD block in the middle band of the screen. Swept over all 63 959 recorded
frames the clusters do not touch — real panels sit at |centre − 0.5| ≤ 0.004
and top 0.218–0.433, the 883 scenery blobs at ≥ 0.055 and 0.000–0.068 — and
every rejected blob was inspected in the states that matter. And
`BattleHandler` will not call a fight a win when no frame of it ever carried a
piece of the battle UI (`combat_controller.battle_ui_evidence`, latched): it
still leaves BATTLE, but publishes nothing, so the tally cannot move. That
second layer is deliberately NOT "rounds > 0" — a fight another toon finishes
while ours is choosing legitimately reports 0 rounds and still parses a cog
plate.

The 2026-07-31 recordings carry 77 frames of the identical failure on a
Toontown Central roofline, in `mission_state BATTLE`, that nobody had looked at.

**FM-69: X's opening `(` read as a leading `1`.** The bubble said `(433.400`
and the reader reported `1433.400`, so the bot drove a street whose graph spans
`x = 0.4…786` believing it stood 650 units past the end of it. A one-pixel coin
flip: the paren rasterises 5 × 18 against digits at 13–15, so the digit band's
`≤ 1.20 × typical_height` ceiling admits it exactly when the ROI's median glyph
height comes out 15 rather than 14 — two frames 94 ms apart read the same
number both ways. The fix is the invariant the height is not: a digit sits ON
its row's baseline and the paren hangs 4 px below it. Over all 63 959 frames:
1 726 reads corrected, 111 abstentions turned into reads, **0 rows lost**, no
other key touched — and the position series stops teleporting (consecutive-frame
x jumps over 200 units: 64 → 9; mean jump 52.0 → 4.9 units, against a walk
speed of 20.5 units/s).

Also live for the first time and working: `unstick_recovery` freed a genuinely
wedged toon twice (3 rounds / 50.3 units, 5 rounds / 40.4 units) where the old
path would have spent a minute on a book teleport.

## A recovery that cannot start now hands the tick back (2026-08-05, offline)

From a design question rather than a crash: *should recovery mode even happen
if the Shticker book — or "RUN" — isn't available?* The bot's answer used to be
"enter the recovery, then wait inside it until the tool comes back". Reading
the FSM says why that is worse than it looks. `_poll_detectors` is called in
exactly one branch (`elif self.state == self.DRIVING`) and
`BATTLE_ENTRY_STATES` excludes `RESET`, so the hold happens in a state that
polls no watchdogs and cannot enter a fight — and the game hides the book icon
*precisely* while a battle is forming. A stall firing into a forming battle
therefore parked the toon inside RESET for the whole fight, picking no gag,
with LOW_LAFF disarmed, until it went sad. The battle handler had the same
shape from the other side: an unresolved fight (RUN not clickable) escalated
into a reset the game will not serve mid-battle, with nothing left fighting.

**A recovery whose only tool is blocked by its own trigger is not a recovery —
it is a way of dropping out of the loop.** The fix is a fourth handler outcome,
`HandlerResult.DEFER`: *I cannot start and I have changed nothing, give the
tick back*. The runner restores the pre-anomaly state — restoring its clocks,
not restamping them, or a wedged toon re-earns its stall window every lap and
the deferral eats the watchdog that fired — and emits no `handler_outcome` and
no `reset`, so no recovery budget is spent on a recovery that never ran.
Deferring to `DRIVING` is not a fallback but the point: it is the only state
that can observe, and `_battle_ticks` accumulates above the state dispatch, so
a fight confirmed during the churn is entered on the very next tick.

Bounds: legal only while `BookResetMachine.untouched` (an open book covers the
F1 panel, so a reset that owns screen state must still HOLD); with no recorded
origin — `RETURNING`, a direct caller — a DEFER degrades to the old hold; and
`BattleHandler` re-enters the fight loop on an unresolved fight with the UI
still up, bounded by `max_attempts` 3.

Deliberately not fixed: a blind window that ends with the toon RELOCATED is not
noticed on the way back (only the book can answer "which area am I in"), so it
converges the slow way via RECOVER_LOCALIZATION → RESET and an FM-31 estate
detour. It recovers, so it was left alone.

Offline: 12 new tests, full suite 2435 green but for the four documented
inherited failures. FM-58 has the detail. **Wants a live read** — the real rate
of book-icon false negatives, and whether the churn stays this quiet on a
street.

## The night no longer ends at the first modal (2026-08-05, live)

Two unattended-run killers, found in one session and neither of them in the
bot:

**The reset landed in the playground and the run went on planning against the
street** (FM-63). A COORDS_LOST reset on Silly Street teleported the toon to
Toontown Central, the map page would not read, and the graph was therefore not
swapped -- so every subsequent plan measured a playground position against
`sillystreet` and refused it. Three things were wrong and each alone was fatal:
the location reader had **never once read a street** (it scales its templates
to the strip's height, and a line with a single descender loses four rows to
the band splitter -- "Silly Street" scored 0.311 and eighth); a DONE reset with
no reading kept a graph the toon provably could not be standing on; and the
resulting permanent PLAN_FAILED bounced off the deferring book reset 16 times
in 1.5 s. Fixed by scaling to the strip's WIDTH (12/12 location boxes in
`recordings/` now read correctly, estate included -- which must refuse, and
does), by inferring the playground from the street when the page will not read,
and by a 1 s throttle on re-entering a deferred recovery.

**The game itself stops the run, and nothing was watching.** Three different
modals ended earlier sessions: *your internet connection ... has been
unexpectedly broken*, *Uh oh! ... failed to reconnect* (which quits to the
launcher), and -- the common one -- **"Your Toon got sleepy and went to bed"**,
the AFK kick. That last one is the trap the design walks into: every honest
stand-down the bot has (auto parking, a preflight refusal, a recovery giving
up) stops the toon moving, and a toon that stops moving is put to bed. 801 of
the recorded frames are that dialog.

`tools/run_bot_supervised.py` is the answer: it runs `navigate_mission.py`,
watches the client every 5 s, and when the toon is no longer in the world it
stops the bot, drives whatever screen is up back to a toon standing in a
playground -- modal, launcher, title screen, picker, in any order -- and starts
the bot again, which IS the INIT. The modal detector is about SHAPE (a big
cream box on a dark screen with a blue OK disc low inside it) rather than about
which modal, because the backdrop is the faded world and the same dialog was
recorded on green and on grey; the click goes to the disc that was found. Swept
over all 25 888 recorded frames it claims 929, every one of them a real modal or
picker, and nothing else. It recovered a live sleepy-kick end to end on its
first run.

Run it instead of the bare entry point:

```
.\venv\Scripts\python.exe -u tools\run_bot_supervised.py --poll 5
```

It also restarts a bot that has STOOD DOWN and stayed that way for 7 minutes,
which is the same idea from the other end: nothing inside the process ever
un-parks it, a fresh INIT clears the repeat guard, and a parked toon is going
to be put to bed anyway.

**Two budgets learned to refill, for the same reason.** A long unattended run
stumbles occasionally, and every "give up after N" in the executor was counting
the stumbles of a whole night against a bound meant for N-in-a-row:

* `max_resets` (3) failed a task on its third unrelated wedge, minutes apart.
  It now refills after `reset_budget_refills_after` (300 s) of clean running
  since the last reset -- the same shape as
  `LocalizationRecovery.budget_reset_after` and `unstick_recovery`'s quiet
  minute. Three back to back still fail the task.
* `max_verify_rounds` (6) parked a hunt that was working. A "4x Pencil Pusher"
  card sends the bot to Silly Street, where it fights whatever bumps into it,
  so most wins are the wrong suit and the book advances every few fights --
  live, two checks in a row read 3/4 against a tally of 4. The budget exists to
  catch a tally counting the WRONG THING systematically, and the evidence for
  that is the BOOK STANDING STILL, so it now clears whenever the book's number
  goes up.

**The loop then closed on its own, three tasks deep, and stopped on the one
thing it should stop on.** Unattended and in one sitting: *Deliver A Package*
to Dr. Pulyurleg on Punchline Place (drive, enter, talk, walk out, ack), then
*Defeat 4 Pencil Pushers* on Silly Street (shuttle, fight, book-verify, and the
book overriding the tally three times before confirming), then *Complete HQ
Office* — the turn-in — inside Toon HQ. The turn-in took two attempts and the
second one found FM-64: the finished card was marked *Just for fun!*, and
`TaskPanelState.selectable` applied the do-not-ACCEPT rule to a HAND-IN, so
every trip refused the only card there was. Fixed by asking the panel's KIND.

With the list then empty the bot walked to Toon HQ, was offered a gag-TRACK
choice it cannot route and two just-for-fun cog hunts, refused all three and
parked — which is the right answer: picking Drop or Lure is a permanent
character decision. See CLAUDE.md "Next, in order" item 0a; the two WANTED
cards are a policy question worth settling.

**And one it taught an hour later: a watchdog that looks for the CAUSE is
dead code.** The stand-down restart searched the tail of the bot's log for the
line that caused the park (`auto: standing down`). A parked bot writes a status
line every tick, so nine minutes of standing still put **254 kB** between that
line and the end of the file, and the restart never fired once -- only the
game's own AFK kick was recovering the run, by luck, twenty minutes later. It
now reads the STATE instead: `[1/1 IDLE - WAITING TO START]` is the last line
of a parked run's log and cannot scroll away, and the cause markers stay as a
second channel for a park that prints no status line.
`tests/test_bot_supervisor.py` pins it with a log of exactly that shape.

**One thing the supervisor taught immediately: a spare key press is not free.**
Its first version pressed space at any screen it could not name, on the theory
that only the title screen would ever get there. In the world, space is the
jump key -- and it opened the Toontown Party Planner, whose panel hides the
book icon, so "am I in the world?" stayed false and the loop pressed space at
it for six minutes. Unrecognised screens now get two presses and are then
handed to the bot, which is a far better judge of a world with a UI up than
this loop is.

## Live validation log — 2026-08-08 (fishing in the BACKGROUND, FM-88)

Two runs on the **default posted input backend**, with another window holding
the foreground throughout. `20260808-214810-flight`: the press point moved from
the toon's shoe to the Cast disc, the jar went 40 -> 39 and a Party Clown Fish
landed — the cast had been landing all along, and the "posted input cannot
cast" gate had been measured through a reader that was pointing at the wrong
thing. `20260808-220504-flight`, with the gold-disc rung in:
**17 casts, 3 catches, bucket 1/20 -> 4/20, walk to the fisherman, Sell All,
task acked** — the first complete fishing lap the bot has driven without owning
the screen.

What that leaves. **VERIFY is still unreached and still cannot be reached under
injection** (the section below is unchanged and still explains why); the ack
printed its `UNVERIFIED` warning exactly as designed. **A book reset per lap**:
after the sale the F1 panel is legible on screen and the reader returns y, z
and h but no x for 15 s, so the walk back to the dock fails for want of a lock
— that is FM-85's camera, not the fishing stack, and it is the one thing worth
fixing before anyone calls this efficient. And the fishing UI closed on its own
after 17 casts with beans still in the jar; the session handled it correctly by
going to sell, and nothing on screen says why.

## Live validation log — 2026-08-04 (fishing: the pale Cast disc, FM-56)

One run, `recordings/20260804-210127-flight`. The bot drove to the TTC pond in
6s, acquired the fishing UI, and fished — and then ended the bucket **twice**
with `off the dock - the fishing UI closed` while the UI was plainly up
(`rec_15977218.jpg`: Cast button, jar 36, bucket 2/20, exit X, timer 39,
coordinates readable). Both exits cascaded identically — the toon cannot walk
while the UI pins it, an in-flight cast's catch card landed over the F1 panel,
and the leg went blind: STALLED → 6 unstick rounds → RECOVER DOOR →
PLAN_FAILED → `gave up after 3 resets back to the playground`, 10 fish lost.

**FM-56**: the Cast disc has a THIRD state — pale, drawn while the toon is
mid-swing, red-hue pixels at sat 82-114 against 176-255 settled. `ui_present`
is that one widget, so a fade outliving the 2.5s grace reads as the UI
closing. Normally the fade is one frame (9 of 10 occurrences across six
recorded sessions); the tenth latched for 4.11s. Fixed at the vision layer:
`CAST_MIN_SAT` 140 → 80 **plus** a dialogue veto, because saturation alone
cannot separate a pale disc from the cream dialogues' own red close buttons
(the notice's appears at 115, the sell panel's at 110, both above the 90 the
pale disc needs) — position can, since the real disc is inside no panel on all
seven captures that draw it. Shipped detector measures **3 543 false
positives (4.98%)** over the 71 105 pre-fishing frames, *better* than the
3 555 (5.00%) of the rule it replaces; pale absence runs over the recorded
dock sessions go 10 → 0.

Two things that only measurement caught: `exit_point` looked like the ideal
independent witness and is a **constant** (71 105 hits on 71 105 non-fishing
frames), and recorded JPEGs are lossier than the live feed — `read_bucket`
returns None on a recording frame and (3, 20) on a lossless capture of the
same UI.

**Where fishing actually stands.** The trip runs end to end as far as it can:
two runs (`20260804-200805`, `20260804-221030`) drove out, fished, walked to
the fisherman and **sold the bucket in one click**. What no run has reached is
`VERIFY`, and that is not a maturity gap but a property of the harness — see
below. `request_stop()` is still unwired. Four of the six fishing failure
modes so far (FM-52, FM-53, FM-56 and FM-56's cascade) are one weakness
wearing different hats — the session keys "is this screen up / where am I" on
single small landmarks, and the dock is where modals, cards and animations
keep landing on top of them.

**But that phase census says nothing about the back half, and reading it as
if it did was an error — user, 2026-08-04.** Every one of these runs was
driven by `--inject-task scenarios/inject_fishing_task.json`, and **completion comes
from reading a REAL card in the book**. The toon has no fishing task: INIT
read `tasks=4` and its real slots hold *Deliver A Package* (slot 1, which the
injected task also claims) and *Defeat 4 Pencil Pushers* (slot 2).

There are **two** places an injected task auto-acks, and the runs take the
first:

* `_begin_verify` — `verifier.can_verify(task)` refuses a task the book does
  not carry, so the trip acks WITHOUT ever entering VERIFY. Measured: the
  ack lands **16 ms** after the sell click, with no book opened and no
  `panel_blocked`. This is documented at the method and is why the phase
  census shows no VERIFY.
* `task_on_page` → `pending is False` — had it got that far, a Goldfish card
  absent from a page holding other cards reads as "replaced by its turn-in
  card", i.e. finished.

So VERIFY under injection is not merely unreached: **both routes end in a
completion nothing checked**, which is more dangerous than a visible failure,
since a run reporting "the loop closed" is exactly what nobody re-checks.
Both now log a WARNING naming the ack as unverified.

The tell was in the INIT log all along and went unread: the injected option
prints `raw_lines=[] raw_fields=set() field_confidence={} confidence=1.0`
beside real cards carrying populated `raw_lines` at confidence 0.597 and
0.960. **An injected task is a task nothing read.**

So: injection validates the trip out to the dock, the bucket and the sale.
Anything at or past VERIFY needs a genuine fishing ToonTask picked up in
game and a run with no `--inject-task`.

The session then lost the TTR connection; after reconnecting, two more runs.

**Run 2 never moved the toon at all** — `WARNING: could not focus Toontown`.
`DXCamCapture.focus()` was a bare `SetForegroundWindow`, which Windows refuses
to a process that neither owns the foreground nor has just synthesised input,
so a bot launched from a background shell (or one whose own dashboard window
took focus on creation) silently got nothing: every arrow key landed elsewhere,
the leg reported `no progress for 20s`, and the run reset in a loop having
never walked a step. `focus()` now falls back to the documented stray-ALT-press
workaround and retries; measured against the live window it goes False → True,
and run 3 logged the warning once at startup and never again.

**Run 4 verified FM-56 live and moved the frontier.** With the pods free the
bot fished **48 casts** with no false "the fishing UI closed" — where the same
code had died at 14 and 20 casts before the fix — and ended the bucket
honestly on the documented condition: `only 0 jellybean(s) left - a cast costs
1`, bucket 13/20. It then clicked the exit X, left the dock, and the SELL WALK
went blind: COORDS_LOST → reset, three times, and the laps after it could not
re-acquire either (`no coordinate lock within 15s`).

That last part is NOT a fishing bug, and it is the next thing to look at: on
the dock the F1 panel is read on a 3-of-4 margin, and run 4 lost the spare.

**Which row is weak was got WRONG first, and the fix for that is the reason
per-tick reader telemetry landed the next day.** Re-running the detector over
two recorded JPEGs said the `z` row never parsed. The `coords` column, over
the **10 496** ticks whose status mentions FISHING, says otherwise:

```
x: 89.9%   y: 93.5%   z: 90.0%   h: 32.3%
```

`h` is the crippled row and `z` is fine. The JPEG sample misled because
recorded frames are lossier than what the bot sees — the same trap that makes
`read_bucket` return None on a recording and (3, 20) on a lossless capture of
the same UI. Fixing `h` on the dock's taller panel is the open work, and
CLAUDE.md's FM-42 warnings about that reader apply.

Worth noting for anyone re-running: after the reconnect the toon came back in a
**different district** (`Splat Summit`, having been `Zapwood` all evening),
which changes who else is standing on the pods.

**Run 3 is FM-57**, and it answers the standing "occupied dock" question with a
no: another player was standing on `fishing-pod-1`, the toon arrived on the
spot (0.694 units off the node) and was ejected 2.2 units in a single 16 ms
tick, and the give-up blamed it for "standing on the dock already". TTC's pond
has several pods; `graphs.json` has one. The diagnosis is fixed; the remedy
(graph the other pods, or wait for a free one) is not, and is the open item.
`--auto`'s repeat guard ended the run honestly — *"started ... 3 times and the
task list never changed"* — which is the stand-down working as designed.

## Live validation log — 2026-07-26 (INIT → START, TTC playground)

First real end-to-end run of the dashboard workflow. INIT now reads the
whole toon correctly with cog detection ON:
`area=Toontown Central / Playground laff=23/23 gags=T3:5 S3:5 tasks=2`,
task resolving to `sillystreet` node 65 at fuzzy 100.

Four bugs found and fixed:

1. **PaddleOCR was silently disabled whenever cog detection was on.**
   `paddlepaddle-gpu` (nightly, cuDNN 9.9) and `torch 2.12.1+cu130` bundle
   incompatible cuDNN; whichever imports second dies with WinError 127.
   `CogPipeline(enabled=True)` imports torch at startup, so paddle lost, and
   `default_reader` fell back to the rendered-line backend WITHOUT SAYING SO
   — task cards came back as nearest-vocabulary guesses ("The Laughin' Place
   Paper Airplanes Canned Bottles") and the book location read as None.
   Fixed by swapping to CPU `paddlepaddle` 3.3.1 (nothing on the driving path
   needs paddle; `coordinate_detector` is template matching, `laff_reader` is
   pure cv2) plus `enable_mkldnn=False` — the CPU build cannot run PP-OCRv5
   detection through oneDNN and fails to EMPTY TEXT rather than to an error.
   The silent fallback now prints a loud warning. Rollback wheel URL is in
   the paddlepaddle-gpu dist-info `direct_url.json`.
   Import order still matters, just the other way: torch first, then paddle.
2. **START pressed on the dashboard left focus on the dashboard**, so every
   synthetic key was swallowed and the toon stood still until the stall
   watchdog reset it. `DXCamCapture.focus()` + a call in `request_start`.
   (Clicks are exempt — they focus their target — which is why the book
   survey worked and driving did not.)
3. **`apply_mission` swapped the runner onto the new mission before loading
   its graphs**, so an unroutable street failed halfway: the bot drove leg 1,
   transitioned, then died on leg 2 with a bare `KeyError: 'sillystreet'`.
   Graphs are now validated up front and the refusal lands on the dashboard.
4. Silly Street routing enabled (`_playground_leg(street)` steers at the
   street's own tunnel label); cog patrols gated to two-tunnel streets.

5. **A task could drive the WRONG mission entirely.** `apply_mission` swapped
   the runner onto the new mission before resolving its target nodes, so an
   unresolvable target (the ttc graph had no `sillystreet` tunnel label) threw
   inside the Tk callback, got swallowed, and left the loop driving the new
   legs against the OLD mission's `targets` — the Silly Street task walked the
   toon to Loopy Lane. Resolution now happens before `load_mission`, and the
   refusal lands on the dashboard.

**First full task executed end to end, 2026-07-26**: INIT → pick task → START
→ across the TTC playground → Silly Street tunnel → down the street (route
`0,1,2,5,6,33,32,30,9..18` → door 65) → inside The Laughin' Place, greeted by
Honey Haha → progress re-read from the book → `Mission complete.`

Open, needs the user:

- **`ttc` node 15 was an unlabelled tunnel; labelled `sillystreet` by
  inference** — it was the only unlabelled tunnel and Silly Street the only
  unaccounted-for exit (goofyspeedway/punchlineplace/loopylane were taken).
  Verified live, but worth a second look if a route ever heads the wrong way.
- **A book left open by a stopped run derails the next INIT**: `open_book`
  correctly reports "already open", but the tab clicks then fail and
  `is_tasks_page` false-positives on the world, yielding phantom tasks
  ('Freddy', 'BANK'). Starting from a closed book works every time.
- Dashboard layout: `place_beside` sizes against the full screen rather than
  the work area, so the frame hangs ~56 px under the taskbar, and START sits
  ~900 px below the last status row on a 1440p-tall panel.

## Live validation log — 2026-07-26 (cog hunt: "8 Level 2+ Cogs", TTC)

Second live session, driving a real WANTED task off the book. Four more bugs,
all found live and all reproduced offline against recordings before fixing.

6. **The bot exited the process whenever a task ended or failed.** The
   `TaskExecutor` was only constructed under `--inject-task`; the dashboard
   INIT→START path never had one, so DONE and FAILED fell through to the live
   loop's `break` and took the whole bot down ("it gave up and closed
   itself"). It is now built unconditionally — dormant with no task in flight,
   so plain `--mission` runs are unchanged — and START hands it the plan it
   already built (`offer_plan`) instead of letting it re-resolve.

7. **A toon standing on the wrong street planned in the wrong coordinate
   frame.** `bot_init` reported `area_graph` as the *playground* graph even
   when the book said the toon was on Silly Street, so a Loopy Lane cog task
   got the bare `ttc -> loopylane` approach leg and planned ttc-graph routes
   against Silly Street coordinates. `area_graph` is now the STREET graph when
   the book names a graphed street (`playground_graph` carries the playground
   for Toon HQ / the gag shop), and `task_missions._prefix` takes
   `current_graph`: on a sibling street it prepends a walk back out through the
   tunnel, so every leg runs in the frame it was planned in.

8. **"Waiting for other Toons…" was read as the gag panel.** Multi-toon street
   battles are the normal case, and after your pick the game shows a red box
   of almost exactly the gag panel's shade and aspect — `find_panel` matched
   it, `analyze` said CHOOSING, and the controller concluded its click had
   failed and re-clicked, onto the box's BACK arrow (which cancels the pick).
   Recorded, reproduced offline, and fixed two ways: `is_waiting_panel`
   (largest near-white blob ≥ 10% of the panel — 39.7% measured on the waiting
   box, ≤ 0.4% on every real gag panel) reports `IN_BATTLE_WAITING`, and
   `BattleMachine._round_clock_running` suppresses the click-confirm retry
   while the round timer is confidently counting down. Replaying the recorded
   battle: before, three THROW clicks and no second round; after, zero spurious
   clicks and the intended THROW→SQUIRT alternation.

9. **Every stall abandoned the task.** A soft stall (the toon walked into
   street geometry) escalates to a book reset, and the executor treated the
   resulting IDLE as a failure — so an 8-cog hunt could never survive one
   wrong turn. A *completed* reset now resumes: the plan is rebuilt from the
   playground the toon is standing in, banked defeats are carried, and it
   gives up only after `max_resets` (3).

Also added: `ANOMALY <kind> -> <state>: <detail>` is printed when a watchdog
diverts a run (it used to walk home silently), and a rolling `perf:` line.

**Loop cost, measured 2026-07-26** (the `loop_ms` the dashboard used to show
excluded the whole dashboard render, so it read a comfortable 20 ms while the
tick was really 43 ms):

| where | tick | bot | dashboard | fps |
|---|---|---|---|---|
| street, cog detection on, before | 43 ms | 30 | 13 | 22.5 |
| street, cog detection on, after  | 38 ms | 28 | 10 | 24.5 |
| playground, detection off        | 25 ms | 18 |  7 | 29.0 |

Two changes bought that: the dashboard image is now only RENDERED on ticks the
window will accept one (`DashboardWindow.image_due`; the blit was rate-limited
but the render above it ran every tick and was thrown away), and the Tk status
rows refresh at 5 Hz instead of 30 (`pump()` still runs every tick, so the
Start/Stop button is as responsive as before).

Remaining budget on the street: YOLO ~9 ms, the dashboard ~10 ms, and ~10 ms
that is a plain `time.sleep(f1_settle)` in `Perception.read` — the coordinate
OCR itself is only 2.4 ms/frame and the dxcam grab 0.3 ms. `--f1-settle 0`
is therefore the single biggest untested lever (~+25% ticks); it is left alone
here because the settle delay is calibration, not overhead by accident.

## Live validation log — 2026-07-27 (battle handling: the round-2 blindness)

Injected `DEFEAT_COG ×2 Bloodsucker / Loopy Lane`, `--battle-live --record`.
13 minutes, **7 battles, 13 gag rounds**, recorded to
`recordings/20260727-020833/` — now the regression fixture for battle vision.

10. **The bot was blind from round 2 of every fight.** `find_health_bars` gated
    the health bar on the width of its *coloured fill*, and only a full-health
    fill spans the whole bar — one hit takes a level-2 cog's 42×11 px green bar
    to a 7×9 px red sliver, failing both the width and the aspect gate. Since
    the bar bbox is the **only** entry point into a plate (the "Level N" search
    band, `plate_bbox` and health all derive from it), `read_cogs` returned an
    *empty roster*, not a cog with unknown health. Every reference capture shows
    a cog at full health, which is why the goldens never caught it.
    Consequences, all present in the log: 8 grid-retry ticks (3.2 s) burnt per
    round; `_best_guess` blind-replaying the last gag (it never reads `state`,
    so it cannot know the slot still has stock); **11 of 13 rounds were THROW**
    with three fights going `THROW[1]` three times — the throw/squirt
    alternation is implemented correctly but `choose()` was never being asked;
    `len(cogs) > 1 → RUN` only ever evaluable on round 1; and idle ticks
    accruing toward the 60 s stall (the grid-retry path returns *before*
    `_idle_ticks = 0`), whose escalation walks the toon home.
    Fixed by keying on the bar's invariant **height** and growing the fill
    across the depleted remainder, so the bbox is the whole bar. Measured on the
    recording: CHOOSING frames parsing a roster **12% → 100% (650/650)**, zero
    phantom/level-less entries, false-cog rosters on 5,345 non-battle frames
    **down** 9.07% → 8.01%. Health fractions now land on exact game values
    (0.17 = 2/12, 0.24 = 5/20, 0.33 = 4/12). See COMBAT.md TODO 2.
    Direct confirmation of the alternation diagnosis: in the one battle where
    the plate happened to still parse at round 2, the log reads
    `round 1: gag THROW[2]` → `round 2: gag SQUIRT[1]` — correct, with no
    policy change.

11. **A COMPLETED task made the bot think it had never reached the ToonTasks
    page.** A finished task's poster is not parchment — it turns **pale green**
    (`H 42..55, S 61..92`), and `detect_task_cards` masked cream only, so it saw
    nothing. `is_tasks_page` was "can I see a poster?", so the page then read as
    unreached: `_click_until` clicked the TASKS tab until its retries ran out
    (the repeated clicking the user saw) and handed back an empty page — for the
    one board state the bot most needs to read. Downstream the executor's VERIFY
    got "task page read failed", fell back to its own tally and acked anyway, so
    the run survived on luck, not on reading.
    Fixed in two places: `detect_task_cards` now takes the COMPLETE poster too
    (`DONE_HUE`/`DONE_SAT`, plus a solidity gate so the book's own green border
    and scene foliage still fall out — the card fills its bbox 0.85, the border
    0.04), and `is_tasks_page` keys on the **page title** instead of the posters
    (`task_reader.page_title_score`, the "ToonTasks" heading rendered in
    impress-bt and matched over a scale sweep). Measured on every book capture:
    tasks page 0.94, gag page 0.33, map page 0.31, battle 0.34, street 0.34;
    2.5 ms/call. A title is on the page whatever the toon is carrying, so an
    EMPTY task list now satisfies the predicate as well — which also retires the
    "a toon with no tasks is indistinguishable from a failed tab click" caveat
    in `survey_book`, where that branch now records a real error.
    Evidence: `reference_ui/tasks_book/toontasks_1_complete.png` and the tasks
    page frames in `recordings/20260727-020833/`.

12. **A readable COMPLETE task was then a dead end.** With the card finally
    read, the dashboard offered it as `Complete HQ Office | UNRESOLVED`:
    `task_resolver` refused every COMPLETE task ("return to the NPC to turn in
    (NPC-location resolution not supported)"). But a finished task is just a
    trip to its turn-in, and the mission builder already had the shape —
    `build_task_mission`'s playground-door branch names Toon HQ in its own
    comment, and `bot_init.hq_pickup_option` already drives to that same door.
    `_resolve_complete` now reads the card's "Return to:" block: a named
    building resolves through the VISIT path, and
    `Toon HQ / Any Street / Any Neighborhood` resolves to the playground's
    `Toon HQ` door. From the reference card that is
    `Toontown Central: enter 'Toon HQ' (node 11)` — one leg standing in TTC,
    two (tunnel back in, then the door) from any graphed street. The turn-in
    itself stays the user's, like every other DOOR task: the executor parks
    inside with controls off and acks when the toon walks back out.
    Open: the resolver is not told which playground the toon is in, so it takes
    the first graphed one. Exact while `ttc` is the only one — and there is no
    inter-playground router regardless — but it needs the current playground
    passed in the day a second playground is graphed.

Found in the same session, **not yet fixed** (each with recorded evidence):

- **`BOOK_TOGGLE_FRAC` is not always the Shticker book.** At (762/800, 560/600)
  the icon is the book in a playground, the teal **Options gadget** on Loopy
  Lane at t=180 s and t=300 s, and the **battle round-timer** during every
  fight. `open book` failed 3× and the session ended sitting in
  Options → Gameplay — this is how the "book left on Options" hazard in
  CLAUDE.md is reached. `open_book` should verify the icon before clicking.
- **BATTLE can escalate without leaving the battle.**
  `BattleHandler._last_resort_run_away` only fires on the 180 s
  `battle_timeout_s`, but `stalled` fires first at `max_wait_ticks` 150 ×
  `tick` 0.4 s = 60 s. So `stalled` / `max-rounds` / unconfirmed-exit escalate
  straight to RESET and the book reset is attempted *mid-battle*, which cannot
  work — the docstring at `ttbot/combat/battle_handler.py` already says RUN is the only exit
  from inside a fight. Widen the condition to any non-`exited` outcome, or
  better, probe the frame for battle UI before entering RESET.
- **The coordinate-based battle exit is thinner than this file's own claim.**
  COMBAT.md said "0 of 656 battle frames read a position"; measured here,
  **3–7% do**, with mid-fight readable runs up to ~0.5 s (the F1 panel is a
  balloon on the toon's head, readable whenever the battle camera shows the
  toon). The 3-read × 0.4 s debounce held in all 7 episodes, but the margin is
  ~1 read, not "never". Don't lean on that number as a safety argument.
- **Every gag click freezes the loop ~0.45 s** (first one 1.2 s):
  `pyautogui.PAUSE` 0.1 × 3 + `click_delay` 0.15, plus a first-call
  `import pyautogui` inside `CombatActions._click`.
- **The per-kill book re-read is what actually killed the run.** Post-battle
  ACQUIRING is a flat 20.1 s every time — that is the progress re-read, not
  coordinate re-lock — and once `open book` failed the run collapsed into an
  endless `no coordinate lock within 15s → restart task` loop. For a COG task,
  bank locally and re-read once at completion.
  **FIXED 2026-07-27 (offline).** The loop no longer reads the book on a won
  battle at all; the read moved into the executor as a VERIFY phase entered
  once, when the tally reaches `defeat_count`. An 8-cog hunt goes from 8 reads
  to 1 (~160 s → ~20 s of book time), and the read now happens with the toon
  standing still and keys released instead of mid-drive.
- **Cog identity still isn't checked**: the bot banked "Bloodsucker defeated"
  for killing a **Bottom Feeder Level 1** (t≈187 s, one cupcake, `-6`) and
  declared the 2-cog task complete twice.
  **Mitigated 2026-07-27 (offline), not fixed.** Nothing yet checks which cog
  was fought, but the wrong kill no longer *completes* the task: VERIFY acks
  only when the book agrees, and otherwise overwrites the tally with the book's
  N and the requirement with its M, so the toon goes back to hunting. Declaring
  a 2-cog task complete off two wrong kills is now impossible; what it costs is
  wasted fights, and after `max_verify_rounds` (6) disagreements the run parks
  and says the defeats are not counting. **Wants live confirmation.**

### The tkinter frame-rate regression (2026-07-26)

> **Status: NOT resolved live.** Everything in the next three sections is
> measured offline and the numbers hold, but after all of it the user reports
> "a mild improvement during live runs but still worse than before the latest
> commit." The offline tick is now *faster* than the pre-tkinter baseline, so
> the remaining symptom is something the replay harness does not model — the
> game process itself, the F1/capture handshake, or live frames. **Read
> PERF_HANDOFF.md before continuing**; it carries the open hypotheses and the
> live experiments that discriminate between them.


`b0ab3d1` cost a fifth of the street tick rate and halved what a human saw.
Measured by replaying 200 recorded Loopy Lane `DRIVING` frames through each
revision's per-tick work, with a real Tk window placed the way the live run
places it (game 800×600, view pane 1274 px → a 0.63 Mpx blit):

| per-tick stage (avg ms) | `0e985dc` | `b0ab3d1` | after this fix |
|---|---|---|---|
| YOLO + VFH + keys | 11.35 | 11.65 | 10.2 |
| f1 settle sleep | 10.35 | 10.35 | 0 |
| `visualizer.render` | 6.94 | 7.13 | **2.46** |
| **paint** | **2.33** `imshow` | **7.88** Tk blit | **10.60** (now every tick) |
| `is_black_screen` | 3.49 | 3.52 | 0.15 |
| OCR + smoother | 2.20 | 2.18 | 2.12 |
| `window.pump` | — | 1.04 | 1.80 |
| anomaly detectors | 0.01 | 0.81 | 0.49 |
| **whole tick** | **36.2 ms** | **48.5 ms** | **27.3 ms** |
| loop fps / repaint fps | 28 / 28 | 21 / 15 | **30 (capped) / 30** |

The harness tracks reality: it predicts 28 fps for `0e985dc` and the pre-tkinter
recordings ran 29.3 / 31.5 / 29.3 / 29.5 fps on street driving; it predicts 21
for `b0ab3d1` and the live reading was 22.5.

**70% of the regression was one call.** `Label.configure(image=)` with a fresh
`ImageTk.PhotoImage` every frame allocates a Tk image, drops the old one, and
re-propagates the label's geometry — 4.4 ms for the configure on top of 2.1 ms
to build the photo, against 1.8 ms for the `cv.imshow` + `waitKey(1)` it
replaced. `pump()` every tick added 1.0 and the wave-2 detectors 0.8 (all of it
`LowLaffDetector`'s once-a-second `read_laff`). `is_black_screen` was **not**
part of it — it is byte-identical in `0e985dc` and `b0ab3d1`; striding it is
new headroom.

That 1.8 ms corrects DASHBOARD.md's claim that `cv.waitKey(1)` cost 15.3 ms per
tick and that Tk was therefore *cheaper*. Both numbers are real: `waitKey(1)`
blocks for a full 15.6 ms timer tick when it is called with nothing to do, which
is what a tight measurement loop does, but in the mission loop there is ~28 ms
of perception and planning between paints, so its event queue is never empty and
it returns immediately. Measured in the real pipeline it is 1.77–1.80 ms across
runs — and the pre-tkinter recordings settle it independently, since a 15 ms
`waitKey` would have capped them near 20 fps and they actually ran 29–31.

Three fixes, all measured, none costing sharpness:

- **`_blit` pastes into one persistent `PhotoImage`** instead of building a new
  one per frame (rebuilt only when the target size changes, since `paste`
  cannot reshape a Tk image). −8.5 ms per painted frame, identical pixels —
  verified by screen-grabbing the view pane.
- **The corridor shading is cached** (`GraphVisualizer._shaded_base`). It is a
  full-frame `addWeighted` plus ~60 `fillPoly`s that is identical on every tick
  spent inside one segment. −2.6 ms per render, pixel-identical to a fresh draw.
- **The cog thumbnail uses `INTER_LINEAR`** — an 800×600 → 688×516 downscale
  where `INTER_AREA` costs 1.00 ms and `INTER_LINEAR` 0.34 for a mean absolute
  pixel difference of 0.36.

A painted frame went 22 ms → 13 ms, which fits inside a 33 ms tick alongside the
~16 ms bot half, so **`--dashboard-fps` now defaults to 30** and the repaint is
back at the loop's own rate. If the `perf:` line ever shows the loop under its
`--fps` cap, `--dashboard-fps 20` is the first knob.

`--view-pixels` turned out to be a weak lever *on this layout*: beside an
800×600 game the view pane is 1274 px wide, so the render already lands at
0.63 Mpx — under the 640k cap. The cap is insurance against a maximised
dashboard, not a routine tuning knob.

### Capture latency: 30 fps and still laggy (2026-07-26)

The loop rate is not the whole story. `start_stream` was started at `args.fps`,
so the dxcam capture thread and the control loop were two free-running 30 Hz
clocks — and **the frame the loop acted on was 21 ms old at the median and
36 ms at p90**, on top of the ~12 ms the tick spends between capture and
pressing a key. That is pure control latency and the `perf:` line could not
show it. Present since the first street-navigation commit, not a tkinter
regression; it only became the dominant symptom once the loop was back at 30.

| `--capture-fps` | tick | frame age median | p90 | process CPU |
|---|---|---|---|---|
| 30 (was) | 11.48 ms | 21.4 ms | 35.7 ms | 36.2% of a core |
| 60 | 11.51 | 13.2 | 21.6 | 37.1% |
| 90 | 11.32 | 11.5 | 16.4 | 38.8% |
| **120 (now)** | **11.17** | **10.5** | **15.4** | **40.1%** |

Sampling faster costs 4% of one core and does not change tick time, so
`--capture-fps` now defaults to 120 and is decoupled from `--fps`. The
`perf:` line reports **`frame age`** so this is visible next time.

Raising the repaint to 30 fps was checked for collateral damage and has none:
the dashboard costs 26% of one core at 30 fps and 25.6% at 15 (1.3% of the
machine either way), so it is not what starves the game.

### Steering lag: why it oversteers (2026-07-26)

Capture staleness was only a third of it. **`CoordinateSmoother` reports the
circular MEAN of the last 5 headings, which is a centred estimator** — it
describes the middle of its window, so the heading the follower steers on is
`(n-1)/2` frames old. Measured by replaying every recording's raw OCR
coordinates through the real smoother and finding the shift that best aligns
its output with the raw series:

| recording | tick | x/y lag | **heading lag** |
|---|---|---|---|
| 20260723-231716 | 34.6 ms | 69 ms | **104 ms** |
| 20260724-011748 | 46.7 ms | — | **93 ms** |
| 20260724-013544 | 32.5 ms | 65 ms | **65 ms** |

65–104 ms of dead time in the one signal the controller acts on. Dead time in
a proportional controller is exactly what produces overshoot and wobble, so
this is the "oversteering / strange steering" report, and it is also why
`0e985dc` had to fight wobbling with steering constants.

Four replacements were evaluated across all ten recordings for lag *and* for
misreads leaking past the outlier rejection (FM-7's squished info bubble):

| estimator | heading lag | misreads leaked |
|---|---|---|
| `median5` (was) | 65–104 ms | baseline |
| `median3` | 32–49 ms | ~1.4x |
| `latest` | 0 ms | ~3x |
| `linfit5` (least-squares "zero-lag" fit) | 0–35 ms | **5–9x — worst** |
| **`median5` + turn-rate lead (now)** | **0–49 ms** | **unchanged** |

The obvious zero-lag filter is the *worst* choice: least squares is
outlier-dominated. What works is keeping the median and cancelling its known
lag with a turn rate taken from the **smoothed output** series and reduced with
a median, clamped to ±25°. Leak counts and p99.9 step are indistinguishable
from no lead at all. Heading lag measured after: 104→35, 93→47, 65→32 ms.

Position is deliberately **not** led: same ~68 ms, but at walking speed that is
under 1.5 units — far inside corridor widths — and the position path is what
FM-7's rejection protects. Regression recordings re-run: target-outside-gap
violations still 0 on all three.

### The periodic hitch: `read_laff`'s template rescaling

~1 street tick a second blew the 33 ms budget, and the per-stage maxima put it
on the once-a-second `LowLaffDetector`. `read_laff` is 0.6 ms on frames whose
digits match per-digit, but **7.9 ms whenever it falls back to whole-number
correlation** — that path rescaled and mean-centred up to 200 templates on
*every call*, ~380 `cv.resize`es a frame. The strip is a fraction of the laff
dial and so is effectively a constant size, so the rescaled templates are now
memoised on (number, shape): **7.89 → 1.43 ms, with 0 of 320 readings changed**
across four recordings. Tick p99 39.9 → 33.6–36.1 ms.

(This is the claim PERF_HANDOFF's earlier draft got wrong: it reported
`read_laff` at 0.61 ms after the crop fix, which is the per-digit path only.
The fallback was still costing 7.9.)

### A landmine found while benchmarking

**Creating a CUDA context before `dxcam.create()` breaks DXGI desktop
duplication** on this machine — `DuplicateOutput` fails with
`DXGI_ERROR_UNSUPPORTED` and no capture is possible. `navigate_mission` gets
the order right today (the capture is built long before `CogPipeline` loads
the ONNX session), but nothing enforces it, and any refactor that hoists model
loading above capture construction will break capture with an error that looks
like a driver problem. Same family as the torch-before-paddle rule in
CLAUDE.md.

Two more, both found in the verification runs:

10. **A progress re-read could fail the mission.** The post-battle task-page
    read opens the Shticker book over the F1 panel while the runner is still
    driving, so the reacquire timer ran on coordinates the bot itself had
    hidden: `no coordinate lock within 15s`. `Observation.panel_blocked`
    (additive) now holds the toon still and rebases `state_entered` /
    `_last_progress` / `_coords_lost_since` for the duration; handler states
    (BATTLE, RESET) are excluded because the reset opens the book on purpose.

11. **A standing failure killed the process one tick after the executor
    parked.** The live loop breaks on any tick where `directive.failure` is
    set and the executor is not handling it; `runner.park()` cleared the state
    but not `failure`, so the next tick broke the loop anyway. `park()` now
    clears it (verified: run 4 exited, run 5 with the fix stayed in IDLE).

Verified live 2026-07-26, standing on Loopy Lane:
`init: area=Toontown Central / Loopy Lane` →
`Executor loaded mission task-cog-Cogs: 2 legs` →
`Leg 1/2: loopylane -> waypoint beside mml-tunnel`, start snap 8.3 units.
Before the fix that was a 3-leg mission opening with `ttc -> loopylane`,
planning a ttc-frame route against Loopy Lane coordinates.

Open, needs work:

- **No unstick recovery.** Observed twice, at `(-321.3, 20.0)` and
  `(-372.2, -118.9)` on Loopy Lane: forward held, heading frozen, zero net
  movement for 15 s. The only response is a full return-to-playground reset.
  A bounded back-up-and-turn nudge before escalating would keep the run on the
  street; it needs a new state at the `mission_contracts` seam.
- **The book can land on the Options page and the reset cannot recover.**
  Seen live: after a killed run the book reopened on Options → Video, the
  "goto map page" click hit a tab that does not exist on that page, and every
  subsequent `open_book` just toggled it. The whole run then failed with
  `book reset failed: could not open book`. This is the sharper form of the
  already-known "a book left open derails INIT" gap: the book's page is
  sticky state the bot neither reads nor normalises.
- **Cog-hunt identity is still unverified** — any won battle during the hunt
  counts, whichever cog it was.

### The live lag, continued: GPU topology measured (2026-07-26, offline)

PERF_HANDOFF.md carries the full write-up; the short version. This is a
hybrid-graphics laptop: dxcam's duplication session, DWM composition and the
displayed game window all live on the **Intel iGPU** (primary = internal
panel), while the game renders on the RTX (cross-adapter copied for display)
next to YOLO. Measured with the new `tools/probe_gpu_engines.ps1`: **an active
duplication session makes dwm.exe burn 70–80% of the iGPU 3D engine** (vs
≤18% without), at any `--capture-fps`, with or without a dashboard-sized
window repainting. That load predates `b0ab3d1` — it is not the regression
itself, but live runs sit near compositor saturation the harness never sees.
New since: `--f1-settle auto` (timestamp handshake, PERF_HANDOFF §2) is
implemented and unit-tested but NOT default; the `perf:` line prints
`worst NN ms` to expose hitches; `tools/probe_game_fps.py` measures the game's real
present rate during a live run. Suite: 964 tests, `OK (skipped=2)`. The three
discriminating live experiments in PERF_HANDOFF §4 are still the next move.

### The live lag SOLVED: it was the Tk shell (2026-07-27)

The `--no-visualization` experiment (PERF_HANDOFF §4.2) settled a week of
contradictory measurement in one run. Live, on one build:

| configuration | street | playground |
|---|---|---|
| Tk dashboard | **20 fps** | 26 fps |
| `--no-visualization` | **30 fps** | — |
| pre-tkinter OpenCV dashboard (`0e985dc`) | **30 fps** | — |

The Tk shell cost ~17 ms/tick live — more than the 13 ms the offline harness
attributed to a painted frame, and the harness could never see it because it
replays PNGs with no compositor under load. The dashboard that preceded it
never had the problem, so the migration, not the tick, was the regression.

**Fix: `ttbot/dashboard/dashboard_cv.py` — `CvBotWindow`, now the default backend.** A drop-in
for `BotWindow` (identical constructor keywords and methods), so
`navigate_mission` swaps one class name and all ~30 `window.*` call sites are
untouched. The control panel — INIT, a clickable task list, Where/Target/
Progress, Laff/Gags/Area/State/Phase, the message line and START/STOP — is
drawn into a **column composited beside the render**, never over it: the
composite's left slice is a byte-identical copy of what `render()` returned,
and there is a test asserting exactly that. Clicks arrive through
`setMouseCallback` and are hit-tested against a pure `panel_layout()`, so the
callback needs no draw pass to know where the buttons are.

Details worth remembering:

- **Both shells share one interface**, and the Tk one is kept, tested and
  reachable via `--dashboard-backend tk` — flipping the default back is one
  line if a future measurement ever favours it.
- **The row *text* still comes from `dashboard_ui`'s pure formatters**
  (`state_line`, `area_line`, ...), one source of truth for both. That import
  is free: `dashboard_ui` imports tkinter lazily inside `BotWindow.__init__`.
- **Hershey fonts are ASCII-only.** The shared formatters use em-dashes and
  middle dots, and `cv.putText` draws a literal `???` per unmappable glyph —
  caught in the first preview render. `ascii_text` folds at the drawing edge,
  not in the formatters, because the dashes are correct on the Tk side.
- **`--view-pixels` is now Tk-only** and documented as ignored on cv: it
  capped *displayed* pixels because Tk's blit scaled with them on the control
  thread. `imshow` scales in the window manager, so there is nothing to cap.
- **`MIN_WINDOW_SIZE` dropped to (700, 460)** from Tk's (900, 760). Because
  `imshow` scales the composite to any window size, a cramped screen gap now
  yields a small-but-complete dashboard instead of Tk's "grow past the gap and
  cover the game" failure — which matters because dxcam captures the game's
  screen region.
- **DPI awareness is set before the window is created** on either backend
  (shared one-shot guard in `dashboard_ui._enable_dpi_awareness`); it is
  process-wide and only applies to windows made after it.

Suite: **1019 tests, `OK (skipped=2)`** (+54 in `tests/test_dashboard_cv.py`, all
headless via `CvBotWindow(create_window=False)`).

Not yet verified live: that the cv backend actually restores 30 fps on a
street. The render itself (~7 ms with live args) is still on the loop thread
and has grown since `0e985dc` (battle panel, cog thumbnail, corridor shading).
If it lands short, `--dashboard-fps 15` is the knob — it gates the render, not
just the blit. PERF_HANDOFF §2's `--f1-settle` A/B is untouched by any of this
and remains the top suspect for steering wobble.

## Live validation log — 2026-07-27 (generic cog hunt + joined battles)

Two user reports from a live `defeat 3 cogs` run on Loopy Lane. Both are
catalogued with full mechanism in FAILURE_MODES.md; neither is fixed.

- **FM-14 — a generic cog task never homes. FIXED 2026-07-27 (offline).** The
  shuttle route was right, but the toon avoided every cog it passed and the
  tally never moved; the same feature worked when a specific cog was named.
  Cause: `HomeTarget.name` was the task's cog word verbatim, so a generic task
  armed `set_home_target("Cogs")` and `_spec_match` compared that against
  classifier identities (`Flunky`, `Bloodsucker`, …) — never a match, so the
  lock was never taken and plain avoidance ran while homing *reported* itself
  armed. `"any"` is the sentinel meaning "whichever cog is nearest", and only
  `--home-cog any` produced it. Same shape killed department tasks, and a
  `min_level` rider rejected almost everything because the level read abstains.
  Fixed by making the card-word → classifier-name translation explicit
  (`task_resolver.homing_spec`: generic/unknown → `"any"`, department → its
  eight cog names as an allow-list, specific cog → itself), giving
  `set_home_target` an explicit `names` allow-list, and applying the level floor
  **leniently** (reject only a level actually read below it, and prefer
  confirmed matches when ranking lock candidates). `--home-cog` shares the
  translation, so the CLI control is faithful and accepts a department too.
  **A second mechanism, found from a live re-report the same day:** with the
  target armed AND locked, the toon still avoided a cog dead ahead whenever it
  was near a shuttle waypoint or a storefront. The route *pull* was never the
  problem (it is correctly overridden, ±80° of shuttle turn moves the steering
  target by 0°) — the route *geometry* was. The homing exemption skipped only
  the target's own cog wedge, so the **corridor wall** (the graphed corridor
  runs out at the waypoint the toon turns at; measured −47.5° off a cog dead
  ahead) and **shop-door wedges** (a cog in front of a storefront; +42.2°) kept
  covering it. `GapPlanner._clear_home_lane` now frees a 16° lane around the
  locked target's bearing of every painter, after all of them. The
  irreversible layer is untouched: `door_avoidance`'s key-level veto still owns
  doormat capture. See FAILURE_MODES.md FM-14. **Wants live confirmation.**
- **FM-15 — walking into another toon's battle ends in the Settings screen.**
  Joining mid-round there is no gag panel, so `BattleEnteredDetector`'s
  panel+plate conjunction never fires; the battle still hides the F1 panel, so
  `CoordsLostDetector` reads it as a lost toon and escalates to RESET; and the
  book reset's first click at `BOOK_TOGGLE_FRAC` is the battle round-timer, not
  the book — it opened Settings and the run died there. This is the already-
  logged "BATTLE can escalate without leaving the battle" reached through a
  different door, and the same guard closes both: **probe the frame for battle
  evidence before entering RESET**, and verify the icon before clicking it.
  Per the user, joined battles are **inevitable** (the join hitbox is large) and
  should just be fought like any other accidental fight — the failure is only
  the blind window before the first gag panel. **First fix is patience:** raise
  the *unexplained* coords-lost timeout to ~30 s so the join wait can finish and
  the battle UI appear, instead of escalating through it.
- **FM-16 — a TTR camera bug the bot cannot currently clear.** When a battle the
  toon is queued for ends before it gets in, the game shifts the camera (a TTR
  bug; humans hit it too) and only a **double-tap forward / sprint** resets it.
  For the bot that means the F1 bubble sits outside the OCR ROI indefinitely,
  and the existing wiggle recovery pulses forward 0.4 s on / 0.8 s off — not a
  double-tap — so it cannot fix it and the run escalates to a book reset. Wants
  a sprint gesture on the coordinate-loss ladder, and a captured frame of the
  shifted camera (we have none).

## Live validation log — 2026-07-27 (cog hunt, second session)

Four user reports from a live cog hunt. All four are catalogued with full
mechanism in FAILURE_MODES.md; one is fixed.

- **FM-17 — a successful RUN still walks all the way back to the playground.**
  The bot clicks Run, the run works, and it then does the whole book "Back to
  Playground" sequence anyway while its graph looks stale. `BattleHandler`
  escalates on `ran_away` unconditionally, on the premise (in a code comment)
  that running "ran to the playground" and the street leg is invalid. In TTR a
  run from a street battle leaves the toon **on that street**, same frame, same
  graph — nothing needs updating, and nothing does, which is exactly why the
  graph looks stale. Since `ThrowSquirtPolicy` RUNs from every 2+-cog battle,
  this is the common exit on a busy street and each one costs a teleport plus a
  resume instead of "turn around and keep hunting". Fix direction: a run
  confirmed by the coordinate probe should return `done` and resume on the
  current graph, escalating only when the run cannot be confirmed. Wants to land
  together with FM-20, since resuming makes the miscount reachable.
- **FM-18 — homing walks into a level 2 while hunting level 3+. FIXED 2026-07-27
  (offline).** The level pass needs a ~30 px tag and the identity log only
  re-reads a track once it has grown 25%, so a cog locked at distance is locked
  on `level=None` — admitted by FM-14's deliberately lenient level rule — and
  its real level arrives seconds later, as the toon closes. `_update_home_lock`
  re-validated the lock only for *presence* and never re-ran the spec against
  it, so the late read changed nothing. The lock is now re-checked every frame
  and released immediately when the track **contradicts** the spec (level read
  below the floor, name read outside the allow-list), with no flicker tolerance
  — this is new information, not a missing frame — and a fresh candidate is
  picked in the same frame, so the hunt transfers to a matching cog rather than
  stalling. An identity that regresses to *unread* keeps its lock, which is what
  keeps FM-14 closed. Residual: a level never read at all still passes; the
  honest cure is FM-20's info-panel read. **Wants live confirmation.**
- **FM-19 — a door's forward-block leaves the toon standing still. FIXED
  2026-07-28 (offline).** A cog that blocks forward makes the bot turn and carry
  on; a door made it freeze until the stall watchdog spent a minute resetting to
  the playground. `blocked` (no gap anywhere) sets `hold_turn` and therefore
  guarantees a rotation key; `forward_blocked` (dead-ahead veto wedge) did not,
  so the turn keys fell back to the 7° deadband alone. FM-4's invariant "a
  blocked tick never releases every key" now covers `forward_blocked` too, at
  both seams: `apply_heading_bias` rotates toward the chosen bearing when the
  deadband would emit nothing, and `apply_door_guard` substitutes
  `DoorGuardState.escape_direction` when its veto removes the last surviving
  key. A sweep of 3960 forward-vetoed single-door geometries (bearing ×60,
  distance 4-12.9, nine route pulls) puts the freeze entirely in the SECOND
  path — 116 key-free ticks, all of them with a large bias, none from the
  deadband: the planner picks the gap on the door's own side and the guard's
  ±60° cone vetoes exactly that turn. 0 key-free ticks after. Forward is still
  never handed back by the guard (FM-8).
- **FM-20 — nothing confirms WHICH cog was fought — HALF FIXED 2026-07-27, the
  NAME half is what remains.** The tally banked a defeat on the
  `BATTLE -> ACQUIRING` edge alone, so accidental fights, joined battles and
  wrong-level cogs all counted. The channel now exists (see the section below)
  and the LEVEL check is live: a cog whose plate READ below the task's level
  floor no longer counts. What is still missing is the cog's NAME, which needs
  the click that raises the top-right info panel — the same unverified capture
  that blocks multi-cog fighting — plus a hook at the first CHOOSING phase.
  `combat_vision.read_cog_info_panel` already does the reading and is
  TTR-verified (full-size rendered UI text, far better evidence than a 30 px
  nametag). Landing it fills `BattleReport.cog_names` and changes nothing at the
  call sites. See COMBAT.md TODO 1b.

## Combat talks back — identity and gags (2026-07-27, offline)

A fight used to be a black box with a prose string on the far side. Two things
the rest of the bot needed were lost in it, and both are now carried by a
`battle_report.BattleReport` published on `BattleHandler.last_battle_report`
once per resolved fight (`battles_resolved` is the edge callers diff against):

- **What was fought.** `task_executor._defeat_counts` runs the report through
  `battle_report.hunt_verdict` against the plan's own `HomeTarget`, so a
  "defeat N level 3+ Cogs" hunt stops banking level 2s (FM-20). Lenient by
  design, exactly like the homing lock (FM-18): only a level actually READ may
  reject, so an unparsed plate — or no battle handler at all — counts as it
  always did, and VERIFY still backstops a systematic overcount.
- **What it cost.** The gag panel is a per-track, per-level inventory, and
  `combat_vision.TRACKS` already uses `gag_stock`'s own track names. The live
  loop folds `report.gags` into `init_report.gags`, so the next START's
  preflight gates on post-fight reality rather than a book survey the fight
  invalidated — a toon that threw its last two level-3s used to still look
  stocked.

Two design calls are load-bearing. **Combat reports, the caller judges**:
`BattleHandler` stays task-agnostic and stdlib-only at import (that is what
keeps it testable without a GPU), while `ttbot/combat/battle_report.py` is pure — stdlib +
`gag_stock`, everything else duck-typed — so the whole seam unit-tests with no
cv2, no capture and no game. And the gag read is deliberately **strict** where
the identity check is lenient: the panel is gone by the time a battle exits, so
the last legible grid is decremented by the gags whose click was *confirmed*
since (an unregistered click is re-issued on the same track, FM-13, and must not
be billed twice), and a read the sticky-note total contradicts publishes
*nothing*. An unread track looks empty, which looks low, which routes a stocked
toon to the gag shop — where the bot parks waiting for a user who may not be
watching. Stale-but-true beats fresh-but-wrong there.

**Verified:** `tests/test_battle_report.py` (27), `tests/test_combat.py`
`SpentGagBookkeepingTests` (4, incl. the end-to-end bag read off a scripted
two-round fight), `tests/test_task_executor.py` `DefeatIdentityTests` (7),
`tests/test_battle_handler.py` `BattleReportPublicationTests` (4). **Wants live
confirmation** — in particular that the gag grid corroborates the sticky-note
total often enough to publish, rather than abstaining every fight.

## Routing — the walk home is a book click (2026-07-27, offline)

Anything the toon wants in the playground — a Toon HQ visit, the gag shop, the
tunnel to a sibling street — used to begin by walking the whole street back to
its tunnel, past every cog and shop door on it. The Shticker book's **Back to
Playground** goes to the same place in one click, and the bot already drives
that exact sequence for its universal reset.

`task_missions._return_leg` now marks that leg `teleport_to=<playground graph>`
and `MissionRunner` finishes it in the new **RETURNING** state (borrowing the
registered RESET handler, taken before ACQUIRING so it waits for neither a
coordinate lock nor a route). A landed teleport is an *arrival*: the leg
advances `via_transition` exactly as the tunnel would, so the next leg plans in
the playground's own frame — unlike a RESET, nothing parks.

`teleport_to` is a hint, never a leg kind. The target is still the tunnel home,
so with no book-reset handler registered (`--no-watchdogs`) the leg is walked
exactly as before, and every consumer that resolves leg targets is unchanged.
Two guards earn their keep: RETURNING takes **no stub handler** (`StopHandler`
reports DONE without touching the book, which would advance the leg with the
toon still on the street), and a toon the runner already believes is *in* the
destination playground is not sent to the book at all — the map page has no
Back-to-Playground button when you are already there, and skipping the shortcut
hands the tick back to ACQUIRING's leg/area reconciliation. **Wants live
confirmation** (offline: 19 new tests in tests/test_mission_integration.py /
tests/test_task_missions.py).

## Task cards — five shapes the reader could not act on (2026-07-28, offline)

Five user-supplied book captures, all read almost perfectly and all useless (or
worse) downstream. Full write-ups in FAILURE_MODES.md (FM-24 … FM-28).

The through-line: **the card's kind comes from the label between its two icons**
(`from:` RECOVER, `to:` DELIVER, `Return to:` COMPLETE, `by:` RECOVER_ACTIVITY),
not from its heading. The label reads at 0.8–1.0 where the slab-font headers
read 0.35–0.6, and every one of these failures was a kind read wrong, after
which the card's own layout is parsed against the wrong template and everything
downstream is garbage.

1. **"Recover &lt;item&gt; from: The Cogs" hunted Big Wigs**
   (`reference_ui/tasks_book/toontasks_1_recover.png`). The `from:` caption was
   read against the 32 suit names and their plurals — a vocabulary with no way
   to say *any cog* — so the snap missed and the rendered-line secondary, which
   returns the nearest entry whatever the line says, answered `Big Wigs` at
   0.57. Now `vocab.cog_source_candidates()` (the WANTED target language plus
   the article the game prints on the generic and department forms) and
   `_parse_cog_source`, and the field is set **only** on an `ocr+snap`: a
   guessed suit is worse than none, because it picks the street by that suit's
   department and arms homing on that one name (FM-14, one field over).

   The second half is that a recover task could never *end*. No count on the
   card (the item drops at random) meant `defeat_count=1` and an ack after the
   first fight, whatever dropped — and the book has no N/M for it either, since
   a recover card has no progress bar and a finished task is REPLACED by its
   turn-in card rather than ticked. So the plan carries `count_known=False` (the
   tally may never ack on its own; the 1 exists only to bring every won fight
   back to the book) and `ProgressReading.pending` carries the coarse answer:
   *is my card still on the page* (`navigate_mission.task_on_page`). Gone =
   done; still there = keep hunting, free; unreadable = keep hunting and spend a
   verify round, so a broken reader parks the run instead of acking blind. An
   EMPTY read is "cannot tell", never "gone".

2. **A COMPLETE task was unresolvable unless it ended at Toon HQ**
   (`reference_ui/tasks_book/toontasks_1_complete_at_building.png`). The card
   read fine — `COMPLETE`, `Sharky Jones`, and `14 Karat Goldfish / Loopy Lane /
   Toontown Central` all in `raw_lines` — and then resolved to *"the card names
   nowhere to turn it in"*. `parse_card` claimed the body lines above the
   recognised locations as the building **in the VISIT branch only**; on a
   COMPLETE card they fell through to the trailing keep-raw loop, which applies
   locations and nothing else, so the building name was read and dropped. That
   block is now a shared `claim_building()`, and `_resolve_complete` falls back
   to Toon HQ when a card names both and the building matches no door. The
   resolver had handled the named-building shape since it was written; it had
   simply never been fed one.

3. **A DELIVER card read as a cog hunt for "Professor Wiggle A Goldfish
   Receipi"** (`reference_ui/tasks_book/toontasks_1_deliver.png`). A whole card
   kind was missing: no `DELIVER` header template, no `to:` label, so the
   heading fell through to `DEFEAT` — and once the card was taken for a DEFEAT,
   caption grouping never ran (that branch is skipped for WANTED/DEFEAT because
   their target line sits where a caption would), so the two icon captions were
   *joined into one cog name* and the building line was dropped. Now a
   `VISIT`-shaped branch: item left, NPC right, `claim_building` underneath, and
   `task_resolver` sends it down `_resolve_visit`. A delivery is a visit
   carrying something — same door, and handing the item over is part of the NPC
   conversation, which is the user's half either way. `task_missions` and the
   executor needed no change at all.

   **The kind now comes from the icon-band LABEL, not the heading.** The label
   names what the right-hand portrait is *for* (`from:` a cog, `to:` an NPC,
   `Return to:` a turn-in) and reads at 0.8–1.0, where the slab-font headers
   read at 0.35–0.6. That earned its keep immediately: a sixth template made the
   header matcher *worse*, DELIVER outscoring DEFEAT on the DEFEAT fixture 0.411
   to 0.405. `HeaderClassifier.classify` now takes the words the card could
   actually be — one to corroborate a settled kind, else the three
   `UNLABELLED_HEADERS`. All 13 reference cards now read the right kind **and**
   the right heading; before this, the DELIVER template won the six-way vote on
   the COMPLETE and RECOVER book cards.

4. **A grey cog portrait cost a RECOVER card its label, and the bot hunted
   every cog** (`reference_ui/tasks_book/toontasks_2_wanted_and_recover.png`,
   the first two-card page). *"5 Adding Machines from: Cashbots"* read as
   `DEFEAT_COG cog='Cashbofs 5 AddingMachine'` and armed homing on `"any"`.

   One missed **icon**, then a five-step cascade. Icon squares are found by
   saturation, but a Cashbot's head is grey: median S 28, only 44% of the
   square over the gate (working captures measure 0.62–0.94), so it failed the
   area test. With no icon box, the portrait's dark pixels became text *ink*,
   the row bander merged them with the `from:` label beside them into one
   67-row band, `_split_band` discarded it for exceeding `BAND_H_MAX`, the card
   lost its label and so its kind, and a DEFEAT card never groups icon
   captions — so item and cog were joined into one name and `homing_spec` fell
   through to "any". Fixed by hole-filling the saturation mask: what is
   saturated is the *backing square*, and the portrait on it is an enclosed
   hole that belongs to the icon.

   It also confirmed the `count_known` design from (1): this recover card
   *does* print `0 of 5 recovered`, so it verifies on the book's own N/M, while
   the single-item card takes the `pending` path.

5. **"Recover 4 Goldfish by: Fishing" read as a DELIVER**
   (`reference_ui/tasks_book/toontasks_1_recover_by_fishing.png`). `by:` was
   not in the label vocabulary; OCR read it cleanly and `_snap` correctly
   matched nothing, so the closed-field fallback guessed `to:` (FM-24's hazard,
   one field over). Fishing is not implemented at all, so **reading the card is
   how the bot refuses it** — and a fixed label vocabulary alone would not have
   been enough: mapping `by:` to plain RECOVER makes "Fishing" a cog source,
   which snaps onto nothing, which is a *generic hunt*. Hence its own kind
   `RECOVER_ACTIVITY` (`Task.activity`, `supported=False`) and a resolver
   refusal that names the activity. Also fixed the bar OCR here: `O of4
   recovered` (zero read as O, space after "of" swallowed) was rejected by the
   progress regex and guessed as `0 of 1` by the fallback — a wrong N/M is
   worse than none, since VERIFY trusts the book over its own tally.

**Wants live confirmation**: offline, all five cards read, and each resolves to
the right thing — a drivable mission or an explicit refusal
(`test_tasks_book.GenericRecoverCardTests` / `.CompletedAtANamedBuildingTests` /
`.DeliverCardTests` / `.TwoCardPageTests` / `.RecoverByActivityTests`, plus
`test_task_reader.TestParseCogSource` / `.TestLabelKinds` /
`.TestProgressPattern` and the rewritten `.TestHeaderClassifier`,
`test_task_executor.CountlessHuntTests`,
`test_navigate_mission.TaskOnPageTests`). The card-gone verification in
particular has only been exercised against fakes.

## The battle-exit debounce was too short (2026-07-28, from a live console)

Live, mid-fight: `combat: battle over after 1 round(s) (coordinates readable
x3)`. The coordinate-panel exit signal is sound — the game hides the F1 panel
during a battle — but the *camera* is not static: it swings between rounds and
some angles briefly uncover the panel, so three consecutive reads (~1 s) are
reachable while the toon is still fighting, and the runner walked off to
reacquire a position mid-battle. The nine local battle recordings measured 0
false reads in 656 frames because none of them held that camera angle; the
offline measurement was right about the frames it had and wrong about the
world. `exit_coords_reads` 3 → **8** (~3 s at the default 0.4 s tick), longer
than any inter-round swing. Cost: ~2 s of extra idling after a genuine win.
Regression:
`test_combat.ControllerTests.test_default_debounce_survives_an_inter_round_camera_swing`
(rides out two 3-read bursts, exits only on the sustained run, and asserts the
shipped default rather than passing its own). FM-11 amended.

## ...and the other half of that signal was too strict (2026-07-29, from a live
report + `recordings/20260729-103054`)

The debounce fix above hardened *how many* reads the exit needs. What nobody
asked was **what a read is for**. It was `"x" in coords and "y" in coords` — a
complete horizontal position — when the question the exit is actually asking is
"is the F1 panel on screen". Those came apart the first time a toon won a fight
standing somewhere the OCR could not fully read: at `x = -248.569` the final
`9` scores margin 0.0138 against `minimum_margin` 0.015, so
`coordinate_detector` drops that row (correctly — FM-4), and the other three
rows read perfectly on every frame. A standing toon reads the same digits every
frame, so the panel said "still fighting" for **43 s**, `max_wait_ticks` fired
the stall, the handler escalated into a book reset, and **no defeat was
banked** — the fight that would have finished a 5-cog hunt at 5/5 counted for
nothing. Two fights in the same session exited cleanly, which is what made it
look intermittent: it is intermittent by *location*, not by luck.

`combat_controller.coordinate_panel_readable`: three of the panel's four
numeric rows, whichever three, OR the old x-and-y test kept as an OR so nothing
that fires today regresses. Structural, and deliberately so — it does not need
the glyph classifier to be confident about every digit, and the classifier's
confidence is exactly what failed.

Measured over 7 460 recorded BATTLE frames from eight recordings, ground truth
`combat_vision.find_panel`, scored as consecutive accepts at the 0.4 s cadence
(worst sampling phase): 3 913 certainly-still-fighting frames → longest run
**1 of the 8 needed** (old rule: also 1); 3 547 toon-is-free frames → fires in
**3 of 16** blocks vs **0**. Replayed frame by frame, the FM-37 battle now
exits 25.5 s after the last CHOOSING panel — ~3 s after the reward screen lifts
— ending BATTLE at 73 s instead of 113 s and on `done()` instead of `escalate`.
It also ends a *phantom* battle in `20260729-113514` 145 s early. Tests:
`test_combat.CoordinatePanelReadableTests` / `BattleExitDebounceTests` /
`RecordedBattleExitTests` (13 named real frames, skipped without the
recording). FM-37.

**Still open, and it is the deeper fault:** `coordinate_detector` cannot commit
to a `9` at ~15 px ink height (margin 0.0037–0.0138 on the two recordings that
hit it), so any row holding one is dropped for as long as the toon stands
still. The battle exit now survives that; the follower does not — the same
recording shows repeated `RECOVERING - POSITION OFF-GRAPH` at that spot.

## Dead reckoning across a blind coordinate panel (2026-07-28, offline)

A coordinate gap used to be an emergency. The panel goes unreadable for all
sorts of short-lived reasons — the info bubble swells over the OCR ROI, a cog
nametag lands on it, a squished bubble reads as a teleport and the smoother's
speed gate rejects it — and every one of them released the movement keys and
started the runner's clocks toward a recovery, for a gap the toon could simply
have walked through.

`ttbot/perception/dead_reckoning.py` bridges it. The bot knows which keys it is holding because
it is the thing holding them, so between two real fixes it integrates the toon
forward instead of admitting it is lost. Armed by a real lock, expires after
`--dead-reckoning` seconds (**3.0** by default, 0 disables), and on expiry the
fix passes through untouched so every existing recovery behaves exactly as
before. One seam: `Perception._bridge` substitutes a `ready`, un-`lost`
`CoordinateFix`, so the follower, gap planner, door guard and FSM keep driving
without knowing the bridge exists.

**The model is measured, and then scored, against the 17 local recordings** —
they log the smoothed pose and the held keys on the same tick, which is all a
motion model needs. `tools/evaluate_dead_reckoning.py --calibrate`: walk speed
**20.5 units/s** (p10 19.2, p90 21.3), turn rate **91 deg/s**, both unchanged
by whether the other key is held; a press takes ~0.2 s to bite and ~0.15 s
more to reach full speed. `tools/evaluate_dead_reckoning.py` then slides a synthetic
blackout over every recording:

| blind | position error (median / p90) | heading (median / p90) |
|-------|------------------------------|------------------------|
| 1.0 s | 1.5 / 4.5 units              | 3.9 / 13.7 deg         |
| 3.0 s | 2.9 / 11.7 units             | 5.2 / 38.5 deg         |

against a toon that covers ~41 units in those three seconds. Heading is the
weaker half: a turn key is short, so the error is dominated by where in the
press the blackout landed.

**Two consumers must NOT be fooled, and both are wired explicitly.**
`CoordinateFix.real_ready` ("the SCREEN reported a pose") gates the battle
detector — a fight *is* a coordinate loss, so bridging it would spend the whole
window walking into the battle screen — and the perf line's `coord-lock`, which
exists to expose OCR degradation and would otherwise be blinded by the thing
designed to hide it (`reckon %` reports the bridge's own share beside it). And
`TickSnapshot.dead_reckoned` stops `StallDetector` counting a reckoned pose as
progress: the evaluation's worst case is a toon *wedged on street geometry*
while the bot holds forward, where three blind seconds put the estimate 16
units out — the bridge may hide a loss from the steering, it may not
manufacture headway for a watchdog.

Known cost, accepted: the coords-lost watchdog now fires 3 s later, which is
the intended ordering (a gap the bot can drive through is not an anomaly).
Not yet live-validated — the fps and `reckon %` on a real street leg are the
things to read on the next run.

## The hunt tally started at zero on a half-done card (2026-07-28, from a live report)

INIT reads a card the game prints as "4 of 6 defeated", the dashboard shows
`0 / 6`, and the toon goes after six more cogs. The card's N was never used:
`TaskExecutor._start_plan` set `defeats = 0` on every activation and
`required = plan.defeat_count`, so the only thing that ever looked at the
book's N was VERIFY — which does not run until the tally is *full*. A task
picked up mid-flight therefore over-fought by exactly the number already
banked, and the dashboard's progress row (`current_progress()` → `(defeats,
required)` while the executor is active) reported the tally, not the game.

`_banked_on_the_card()` seeds it from `task.progress[0]`. This is the same
reading VERIFY already trusts (`defeats = banked`, straight off the book), just
taken at activation from the card INIT had already read. It is a seed, not a
commitment: an N read too high only reaches VERIFY early, where the book
overrides it and sends the toon back to hunting. Two refusals — a plan whose
count is not evidence (a RECOVER's `defeat_count` is 1 whatever its bar says,
so seeding it would ack on the first fight) and an N above the plan's
requirement, which is a misread bar rather than a nearly-finished task.
Regressions: `test_task_executor.BankedProgressTests` (six, including "two more
wins finish a four-of-six" and "the book still overrides the seed").

## A part-filled progress bar broke its whole card (2026-07-28, two live captures)

`1_of_3_defeated.png` and `2_of_3_defeated.png` are the same "3 Cashbots" hunt
at two fills of the SAME bar, and the first captures of a bar part way along —
every earlier one was empty or full. Live the card read as **`Defeat 3 Cashbots
ToontownCentral`**, hunted every cog on the street, and showed no progress.
Three symptoms, two causes, both *positional layout rules* meeting evidence
they had never seen:

**The `bar_box` is the FILL, not the bar.** The unfilled remainder is the same
cream as the card, so nothing detects it. At 1 of 3 only the left third is
painted and the centred "1 of 3 defeated" has its centre outside the box, so
the centre-in-box test missed it; at 2 of 3 the fill reaches past the middle
and the identical card worked. `_on_the_bar()` matches on the ROW (the fill is
exactly as tall as the bar) and asks only for horizontal overlap.

**The scroll's bottom-left roll survives the ink filters as a 26 px "line"
below the text block** — a shadow blob, not text. Both body-layout rules are
positional and a stray line beneath the block breaks them: the progress probe
takes the bottom-most line (so it read the blob), and the location scan runs
bottom-up until the first non-location (so the blob ended it *before*
"Toontown Central"). That left the location in `leftover`, where the
wrapped-DEFEAT-target join — which exists for genuinely wrapped targets like
"7 Five+ Story Lawbot / Buildings" — glued it onto the target as "3 Cashbots
ToontownCentral". A cog name like that snaps to nothing, and a hunt with no
name is `HOME_ANY`: the generic hunt the user saw. `_reaches_middle()` drops
lines that never reach the card's central half; every line the layout puts on a
card (header, target, location, caption, bar) is centred or spans the text
column, and the roll shadows hug the edges.

Both cards now read `cog='Cashbot'`, `count=3`, `progress=(1,3)`/`(2,3)`,
`playground='Toontown Central'`, and resolve to a Cashbot-only homing
allow-list on Punchline Place. Regressions:
`test_tasks_book.PartlyFilledProgressBarTests` (six, run against both fills).

Noted while measuring, NOT hit by these captures: the digit sweep itself is
weaker over the fill. `read_number` thresholds at `0.62 × background`, which on
cream (≈230) keeps the antialiased glyph edges and on the fill (≈159 grey)
erodes the glyph toward a skeleton. Compositing a realistic fill onto
`toontasks_2_wanted_and_recover.png` turns a correct `0 of 2 defeated` into
`0 of 7`. It did not fire on either real capture, and Otsu and adaptive-threshold
variants each fixed the composite while regressing a real unfilled bar — so it
stays as it is until a real capture actually shows it.

## Indoors — the bot walks in and out (2026-07-28, offline)

Every building the bot can enter now drives its own indoor half: through the
door, switch the camera, work out *which* building this is, walk to the NPC,
park while the user does the dialogue, walk back out, put the camera back. What
stays the user's is the UI and only the UI, and gag/task status is still read on
the STREET after the exit, exactly as before.

**There is no new state machine in the FSM, and that is the whole trick.** An
interior is just another graph in its own coordinate frame, so the indoor half
is two ordinary missions (`build_approach_mission` / `build_exit_mission`)
loaded over the visit's own, which ends on the doormat. They are separate
missions rather than legs because the toon must WAIT at the NPC for as long as
the user needs, and a leg cannot wait — it would drive straight from the counter
to the door. `ttbot/indoor/indoor_visit.py` sequences it and is shared by
`TaskExecutor.INSIDE` and `preflight.RestockTrip`; it emits ACTIONS and never
presses a key or loads a mission itself.

### The camera comes first

The default camera angle reads the F1 panel badly indoors, and *everything*
downstream of walking in is a coordinate read — which building this is, the
route to the NPC, and the panel-occlusion trick that spots the conversation
ending. So the order is: wait out the loading screen, **tab ×5**, and only then
look at a coordinate. On the way out, **tab ×3** completes the 8-cycle back to
the street angle.

Three things that are easy to get wrong here and are all handled:

- **The keys wait for the load screen.** A press into a blackout is dropped, and
  a dropped press does not just lose the angle — it leaves the camera an odd
  number of steps round the cycle, so the restore lands somewhere else again.
- **They do not go through `KeyController`.** That gates on `enabled`, which
  means "may the bot drive the toon", and it is deliberately OFF on exactly the
  ticks the camera fires (the bot is parked so the toon cannot wander while the
  user clicks). `street_runtime.tap_key` is the one-shot path; only `--dry-run`
  suppresses it.
- **The camera is restored on EVERY route out** — the bot's own walk, the user
  walking out instead, and every give-up path. The bot pressed Tab, so it owes
  the presses back whether or not it managed to drive a step.

### Which building did the toon walk into?

A playground door names its interior outright (`interior:` on the door node).
An NPC building **cannot**: a street's buildings share a handful of layouts
(`indoor0/1/2`) rather than having one graph each. So every interior records an
`expected-spawn` node, and the toon's first pose after the camera change —
before it has moved — picks the nearest (`indoor_visit.match_interior`).

The interesting part is what it refuses, and **the first live run in an
`indoor1` building found that the original answer was too strict** (FM-33,
2026-07-29). `indoor0` and `indoor1` are only **4.2 units apart**, so a
nearest-wins match with no margin would be a coin flip on a bad read; but
demanding the runner-up be beaten by 2 units leaves just **1.10 units** of read
error, and the bot committed to the very first pose it got a lock on — the worst
frame in the run, straight after a zone change AND a camera change. One noisy
read parked the visit permanently and silently.

The margin is now treated as what it is: a **confidence** test, not a statement
about which room this is. A refusal is retried (the toon is standing still, so
asking again is free), and at `locate_timeout_s` it stands down and drives the
nearest with "check me" in the reason. Being wrong walks the toon to a spot in
the room it is already standing in, with the user right there and nothing acked
by walking; refusing is the feature not working. The **distance cap does not
stand down** — nothing within 12 units means this layout is not graphed, and the
nearest of a set that does not contain the answer is a different room.

Two things worth remembering from how this presented. Before `indoor1` was
drivable at all, an `indoor1` pose cleared both tests against
`indoor0`/`indoor2` and the bot confidently drove the **wrong room** — enabling
the third layout is what turned a silent wrong answer into a visible refusal.
And the refusal was invisible: every give-up route reported its reason to
`describe()` and to nothing else, so the console said nothing and a bot that had
decided to stop looked exactly like a bot that had hung. `phase_changed` now
puts every phase boundary on the console, the reason carries the read pose, and
the candidate table is logged with its spawns on the way in.

Interiors a door NAMES are kept out of the unnamed pool entirely: the gag shop's
doormat is 2.6 units from `indoor0`'s spawn, which nothing could separate.
`test_graph_io` checks every offered spawn still identifies itself, so a newly
graphed layout landing on top of another fails there rather than live.

### Three graph-shape traps, all silent until a live run

Found by driving the real follower through the graphs offline:

1. **`GraphPlanner` refuses an all-`door` interior** ("no routable
   street-backbone nodes") — it strips doors before checking for a backbone. An
   NPC stand is a place to STAND, so `npc` is a `waypoint`.
2. **A spawn marker left as a `door` puts a `DoorGuard` keep-out on the
   doormat** — 8.5 units of hard block straight across the walk in. Left a plain
   waypoint it is an isolated node and fails the connectivity check instead. It
   is `avoid`: not topology, allowed to be isolated, never a target.
3. **A node area big enough to swallow the room** reports the toon arrived at
   the counter the moment it walks in. Arrival comes from the LEG
   (`INTERIOR_ARRIVAL_RADIUS`, 2.5) and `plan_leg` zeroes the final node area to
   make that authoritative — Graph Studio stamps waypoints an area of 40.

`graph_io.interior_problems` now names all three, so a half-graphed interior is
refused with a reason instead of driven. It caught `indoor1` twice: first for
having no `npc` label at all, then — once the label went on — for trap 1, the
node still being TYPED `door` from having been graphed as one. Retyped
2026-07-29, and all three NPC layouts drive.

### Nothing indoors may fail the task

An unidentifiable spawn, a panel that never comes back, a route that will not
build, an indoor mission that FAILS, an NPC whose UI does not cover the readout
— each parks the bot with the controls off and waits, which is exactly what it
did before interiors existed. The toon has already travelled here and stepped
inside; escalating would throw that away. The exit watcher runs in every phase
from ENTERING onwards, so the user's own walk-out still ends the visit in all of
them.

Two seams the FSM does not cover on its own, both found by reasoning through the
live loop rather than by a test — and **the first live run broke on both**
(FM-32, fixed 2026-07-29). They have one root: the door leg is the visit
mission's LAST leg, so walking through it ends the mission in DONE rather than
in another leg, and `MissionRunner._advance` returns down the terminal branch
before it does any of its usual bookkeeping.

1. **The indoor missions are driven by the LOOP.** The caller hands
   `handled=False` back while one is running and claims every TERMINAL tick —
   the loop ends the run on an unclaimed DONE, and both indoor missions reach
   DONE before the visit is over (the exit one on the blackout's first frame).
   *What the reasoning missed:* the tick that LOADS an indoor mission is itself
   terminal, because its directive still describes the mission just replaced.
   Handing it back printed `Mission complete.` and ended the run on the exact
   tick the bot decided to walk to the NPC — camera fixed, building identified,
   route built, and then out. The load tick now parks; the loop drives from the
   next one, when the directive finally describes the new mission.
2. **`CurrentArea` is moved by the CALLER at BOTH ends**, because nothing else
   can. *What the reasoning missed:* walking in does not move it either. Which
   interior the toon is in is only knowable from the spawn match, so the adopt
   belongs at the APPROACH action — and without it `_reconcile_leg_with_area`
   quite correctly refuses a mission with no leg on the street it still believes
   the toon is standing on, parks in IDLE, and `restock_tick` reads that as a
   cancelled detour ("press START again to retry", with the toon in the shop).
   On the way out it is `adopt_area(outside_graph)`, or the next mission plans
   believing the toon is still at the counter.

Verified offline by driving the real follower + door guard through every graphed
interior, in and out, from four starting headings: arrives every time ~2 units
from the NPC with zero key-free ticks. ~110 new tests across `test_indoor_visit`,
`test_task_executor`, `test_preflight`, `test_task_missions`, `test_graph_io`,
plus a `test_neither_indoor_load_hands_back_a_terminal_tick` that walks the whole
doormat → NPC → doormat sequence asserting every tick is claimed. Three existing
tests asserted `handled=False` on the two load ticks — they encoded FM-32 and
were inverted.

**Live status:** first run 2026-07-29 got as far as the camera in both a gag shop
and an NPC building, which confirms tab ×5 is right and the loading-screen wait
holds. Everything past it was FM-32; the walk to the NPC has still never run
live.

Also landed: a still-short gag re-read now sends the bot back INTO the shop
instead of parking outside for the user to walk in again; and a `failure` aborts
the restock detour only while driving TO the shop, so an indoor route that dies
hands over to the user rather than sending a still-unstocked toon at the task.

## The NPC panel was never actually detected (2026-07-29, offline)

The indoor half ended a conversation by watching the F1 coordinate panel: every
NPC UI covers the readout, so the readout coming back is the UI closing. Cheap,
needed no new reader — and **true of one of the three screens**.

Measured, not argued. The coordinate ROI is x 411..537 (`filters.json`
`coord-detector`). The task panel is anchored at x 5..300 and never touches it.
The gag shop's grid spans x 110..750 and does, which is why the trick survived
a live shop trip and nothing else. And a new capture,
`dialogue_bubble_with_coord_bubble.png`, shows a speech balloon up with the
coordinate panel **fully readable beside it** — so a VISIT or a DELIVER, which
is an NPC that only talks, produced no signal at all and the bot stood at the
NPC until a human walked it out. The same frame shows the failure the other way
round: the balloon had landed ON the coordinate ROI while the real panel drifted
to the top-left corner, so a balloon can fake the opening edge as readily as
miss it.

So the screen is read now (`indoor_ui.detect_dialogue` + `npc_interaction`), and
the coordinate watcher is demoted to the fallback for an NPC screen nobody has
calibrated — running only while nothing has been recognised, because running
both had it end a conversation the reader was mid-click on.

### Everything that looks like a speech balloon

A balloon is a white blob with a black stroke and dark text. So is the F1
thought bubble, and so is every nametag in the game. Three separations, each
measured:

* **The thought bubble MOVES** — it is anchored over the toon's head, low-centre
  in `ttr_waiting_for_other_toons.png` — so no exclusion zone rejects it, and
  shape does not either (solidity 0.83-0.92 speech against 0.90-0.96 thought,
  overlapping). What does is pointing `coordinate_detector` at the candidate's
  own box: **0.000 on all four speech balloons, 0.715 / 0.846 / 0.895 on the
  three thought bubbles**. No new calibration — it is the reader the run already
  depends on every tick.
* **A CLIPPED thought bubble beats that test**, because its numeric rows are
  what gets recognised and a frame edge or a battle panel eats them. So a
  balloon may not touch a frame edge. Every arrow-bearing false positive in the
  sweep below was one of these.
* **A nametag is the same object, smaller**: ~4500 px and ~115 px wide against
  balloons at 8853-21473 px and 189-227 px. Size floors of 0.012 of frame area
  and 0.18 of frame width separate them.

### The arrow is what makes a balloon actionable

A balloon carrying the little blue page-forward arrow low on its right is a
click-to-continue line. One without is the NPC talking *at* a panel — both task
captures show one, reading "Choose a ToonTask." and "Got a ToonTask to turn
in?" — and clicking it achieves nothing, because the panel is the thing to act
on. `identify` therefore reports `UI_DIALOGUE` only for an arrow-bearing
balloon.

Scored over **1200 random recorded street frames**: bare balloon presence fires
on 2.0% (mostly genuine cog taunts and coordinate bubbles), the arrow-bearing
detection fires **0 times**. Nothing is lost by the stricter rule, since an
arrow-less balloon always has a panel beside it and the panel outranks it.

### ...and the arrow rule was half of a half (2026-07-29, four live reports)

Everything above stands about *what makes a balloon actionable*. What it got
wrong was **what the actionable thing looks like**, and the score above — 0
false positives over 1200 street frames — is exactly the number that made the
rule look finished. It was measuring the wrong side of the ledger: nothing was
counting how often a real balloon was MISSED, and the answer turned out to be
about half the time.

The first live NPC visit that the bot ran end to end got stuck in three
different ways that all read the same on the console: *"the NPC panel closed —
walking back out"*, followed by the exit leg dying on *"no coordinate lock
within 15 s"*, with the balloon plainly still on screen. See **FM-36** for the
full table; the shape of it is:

* **The last line of a conversation carries a red CLOSE cross, not an arrow.**
  So the closing balloon was never actionable, was never dismissed, and the
  quiet clock ran out under a conversation that was still going.
* **The arrow pulses** between hue 103 and 94, and the band floor was 95 — so
  even the plain forward case was a coin flip. Of 1069 button glyphs measured
  across `recordings/20260729-111100`, the old band took 557.
* **A short line makes a nametag-sized balloon.** "Good luck!" is 106x65 px,
  under both size floors, so the balloon was not a candidate at all.

And the walk-out failure is **downstream, not a second bug**: a balloon shoves
the F1 coordinate bubble into the top-left corner, clipped, for exactly as long
as it is up. Every stuck frame shows it; it snaps back the instant the balloon
closes. Nothing about the coordinate reader wanted touching.

Two things that presented as bugs and were not, worth knowing before reading a
console again. **`NpcUiSession` logs FRAME coordinates**, and the capture offset
is added afterwards — taking the offset off the logged number a second time
manufactures a phantom "every click lands 45 px too high". The button's frame y
runs 135..152 across the 213 detections in `20260729-113514`, which is what the
log said all along; the line now reads `clicked frame (x, y)` so it cannot be
misread. And a click that "did not take" was mostly **a click that was never
repeated** — the retry is what covers a stale point, and it stopped because the
button had gone invisible.

Rescored the same way, module-at-HEAD vs now, on `identify` returning
`UI_DIALOGUE`: reference dialogue captures 2/6 → 6/6, and the three live NPC
windows 5/34 → 28/34, 1/43 → 39/43, 14/220 → 213/220. **False positives stay at
0** over 2806 street and playground frames and over every non-NPC reference
frame. The lesson to carry: a detector scored only on false positives will
always look perfect, and this one did for a day.

### Two asymmetries in what gets clicked

A RETURN panel and a CHOICE panel are the same chrome and opposite decisions,
so they get opposite leniencies — the same reasoning as `battle_report`'s strict
gag read against the lenient homing lock. A **hand-in** is the task the toon
already has, finished: taken unparsed and unjudged, because refusing it (no
PaddleOCR, a poster that read badly) strands the bot in front of the NPC it
crossed town for. A **new task** is a commitment the game will not take back:
the card must parse and `task_resolver.resolve` must route it, which is the same
question the run asks 30 s later, so a card accepted here cannot fail there.

And an empty gag order still clicks the shop's Done button, because that button
is what puts the coordinate readout back and the rest of the run reads a missing
readout as a lost toon.

Actions are RELAYED — `ExecutorTick.ui_action` / `preflight.UI_ACTIONS`, both
performed in `main()` — never taken by the state machines, because the loop is
the only thing in the run that owns a mouse and that is what keeps
`task_executor` testable with no cv2 and no game. `--npc-live`, default ON like
`--battle-live`. 48 new tests across `test_indoor_ui`, `test_npc_interaction`,
`test_indoor_visit` and `test_task_executor`.

### First live run: the restock rule had never met a new toon

A new toon carrying 10 level-1 throws and 10 level-1 squirts walked into the gag
shop and the bot clicked **Done immediately**. Correct, mechanically: the order
asked for level 3 (`gag_stock.FIGHT_LEVEL`), a full pouch greys out every cell
(20 gags IS a full starter pouch), so `buy()` put both keys in `unavailable`,
issued no clicks and went straight to confirm. Closing the counter is right —
that button is what returns the coordinate readout.

What it exposed is that the toon should never have been sent. The rule asked
"do you have level-3 throw and squirt?" of a toon whose tracks stop at level 1,
which is a question with a permanent answer. Worse, it had just become a closed
loop: a shop trip used to end with the bot parked at the counter waiting for a
human, so this was a person's problem within seconds; now the bot presses Done
itself, walks out, re-reads, finds itself still short and walks back in.

So the level is per track and depends on the toon — `stock_level_for`, highest
unlocked capped at `fight_level`. The cap carries as much weight as the floor:
uncapped, a developed toon would be judged on level 6-7 gags costing thousands
of jellybeans that `ThrowSquirtPolicy` never reaches for anyway, since it
matches the gag to the COG's level and TTC cogs are 1-3. `restock_order` reads
the same method, because the rule naming one level and the order naming another
is exactly how a trip returns still short. `RestockTrip` also took a
`max_rounds` cap (2) as the backstop for any future unsatisfiable order.

Ad hoc, and knowingly so — the real version knows what it is about to fight.

### ...and it was still shopping, because the bag never read at all

Second report from the same toon: still restocking, dashboard still saying
level 3. The per-track level was not reaching it, and the reason is one line in
`gag_reader.read_cell_count` — `match_number(big, 0, 9)`. **A count of ten
cannot be matched.** Measured: a two-digit badge scores 0.243 against the 0-9
range, under the 0.46 abstain floor, so the cell is dropped; the same badge
scores 0.995 once the range includes it. The toon's only stocked level was 1,
holding 10 of each, so *every* cell abstained, `counts` came back empty,
`stock_level_for` fell back to `fight_level` 3, and `describe()` printed a
confident `T3:0 S3:0` for a toon that was completely full.

Then the capture arrived (`reference_ui/gag_page_10_gags.png`, a 20/20 pouch
holding 10 THROW and 10 SQUIRT at level 1) and showed the diagnosis was
incomplete in the way that mattered. THROW abstained as predicted — but SQUIRT
came back **0 at confidence 0.54**, a confident wrong answer, because the badge
window started at +11 from the cell centre and the "1" of the "10" spans
+9..+11. The window clipped the tens digit off and read the units digit
cleanly.

So the window starts at +8 now, and the matcher's range went 0-9 → 0-99. Both
were needed and neither is free-standing: widening the range without the window
would have turned every abstention into a confident 0. It cannot go further
left — the gag icon's cream pixels pass the same mask, and at +4 the reference
page's correct 5 and 0 become 46 and 48. Measured across both gag pages: every
count that read correctly before still does, nothing new reads wrong, and the
new capture's THROW level 1 now reads 10.

Headroom is still thin, and that is the honest state: SQUIRT's identical "10"
reads 16 at 0.30 and is dropped, so a two-digit count is roughly a coin flip.
That is why the safety rests on the unread-track rule rather than on the
reader. Per-digit segmentation (as `indoor_ui._match_digits` does for the
jellybean jar) is the real fix. The sticky note's "Total gags N / M" looked like
a way round it and is not — same 6-7 px glyphs, dark on yellow, read wrong at
0.12-0.22 on every threshold tried.

So the fix is the safety property, which needs no new calibration: **a track
with nothing readable in it is UNKNOWN, not zero.** One unreadable cell still
counts as 0 — that is the safe direction and unchanged. A whole silent track is
different in kind, because a genuinely empty cell prints a legible `0`; silence
across the track means the *reader* failed, and the known way it fails is a
count of ten or more, i.e. a full pouch. `describe()` now prints `T?:?` for such
a track instead of the fallback level and a zero, and the START gate warns that
the counts did not read, so a blind GO and a stocked GO stop looking identical.

This reverses what `gag_reader`'s docstring argued — "wastes a trip but never
sends an under-gagged toon into a fight" — which was correct while a shop trip
ended with the bot parked at the counter for a human. Three tests encoded the
old rule and were rewritten rather than deleted, with the reasoning, so nobody
flips it back without meeting the loop again.

**Live status: never run.** The offline evidence is five reference captures and
a 1200-frame false-positive sweep; what none of it covers is the gag shop
immediately after Done is clicked (the assumption is that it closes and the
coordinates return), a shopkeeper balloon if one exists, the post-Choose
dialogue chain, and a tall multi-line balloon to widen the aspect floor.

## `--auto` — the loop closes itself (2026-07-29, offline)

`ttbot/mission/navigate_mission.py` with no flags at all used to drive `loopylane-danger-loop`,
a stress-test leftover from before there was a task pipeline to drive. It now
**does the toon's tasks**: survey the book, run the first runnable task on the
list, and when it finishes re-read the list and run the next one, forever.

The whole thing is `ttbot/mission/auto_pilot.py` (pure, stdlib, injected clock) deciding one
of four things per tick — SURVEY / REFRESH / START / PARK — and the live loop
performing each with **the closure the matching dashboard button already
called**. There is no second code path, no new FSM state and nothing new that
touches the game; `MissionRunner`, `TaskExecutor` and `preflight` are untouched.
It acts only on a bot that is both idle (`runner.state == IDLE`, no active or
held executor, no restock trip) and quiet (no book reader busy), which is what
makes a decision taken on the previous tick's state safe.

Three things turned out to be the load-bearing ones:

- **The remembered task list is dropped the moment the bot moves.**
  `load_option_mission` hands its plan to `TaskExecutor.offer_plan`, which is
  honoured AHEAD of the executor's own already-finished guard (FM-22, by
  design — that is how a deliberate re-run works). So a stale list is the one
  way the bot could re-run the task it just completed. Every start, finish and
  failure clears it and the next lap cannot act until a fresh read lands.
- **One repeat guard, not a counter per failure mode.** The same option started
  3 times without the list changing parks the run, and that single rule covers
  a Toon HQ trip that never comes back with a card, a task that fails
  identically every time, and a START the preflight gate keeps refusing. It is
  keyed on the option's LABEL, not its slot key: a finished task is REPLACED in
  its slot by the next stage of its chain, so slot `live-0` legitimately
  repeats for stage after stage while three fruitless HQ trips carry one
  constant label.
- **An empty task list is not a stopping point and needed no special case.**
  `bot_init` already puts *Pick up a task from Toon HQ* on any list with a free
  slot, that option routes like any other visit, and `npc_interaction` already
  works the NPC's task panel — so "no tasks" resolves by itself to walk to HQ,
  take one, come back and do it.

Auto picks the first **runnable** option rather than the literally first one:
one unresolvable card (a fishing task) would otherwise stall the loop forever
on the single thing the bot cannot do, and skipping it leaves it on the list
for the user. Everything else degrades to park-and-say-why on the panel —
nothing runnable, the repeat guard, three unreadable book reads, and a
dashboard found overlapping the game at startup (every reader in the survey
would be looking at dashboard pixels). None of them end the run.

Two fixes fell out that the manual workflow wanted anyway: START gates on the
**freshest** laff (`live_laff()`, the watchdog's per-second read) instead of
INIT's, which over a dozen unattended tasks is minutes and several fights
stale; and a gag-shop detour that will not route no longer leaves a
`RestockTrip` behind for a trip the bot never set off on.

`--idle`, `--inject-task` and `--mission <name>` each turn it off (they are the
three ways of saying you have other plans for the run); `--auto` / `--no-auto`
override. It needs the dashboard — the task pipeline has always been built out
of dashboard callbacks — so `--auto --no-visualization` is refused up front.

**Live status: never run.** 29 tests in `tests/test_auto_pilot.py` cover the lap, the
guards and the give-up routes; what none of them cover is a real multi-task
session, which is exactly M7's second box.

## A toon with 0 gags was cleared to START (2026-07-29, from a live report)

FM-35, and the second half of the `stock_level_for` story from earlier the same
day. The new toon came back from a fight with `Total gags 0 / 20` on the sticky
note, a legible `0` in the one unlocked cell of each attack track — and the
START gate said GO, with no gag-shop detour and no warning.

One cell caused it. THROW's zero matched at 0.49; SQUIRT's, the identical glyph
one row down, at 0.37 — under the 0.46 floor, so it was dropped. SQUIRT then had
*nothing* readable in it, and an unread track is UNKNOWN rather than empty (the
rule added that morning, and still the right one). An unknown track is never
LOW, `sufficient` needs both tracks LOW, so an empty bag reported fine. Nothing
said so either: the "counts did not read" warning fired only when the bag read
nothing **at all**, and THROW had read.

The reader was the problem, and had been all along: **the badge digit is pale
blue on the cell's blue tile.** Value is 220-250 on both and separates nothing;
saturation is the entire signal — tile 190-250, glyph core 40-60, a wide
anti-aliased skirt between — and `DIGIT_MAX_SAT = 90` kept only the cores, so
the matcher got a thin, broken ring. Across the four gag-page captures 5 of the
16 known counts were wrong or dropped, and *every* correct one was scraping the
floor.

At 110 (measured: anything in 100..135 works, the ceiling being the gag icon's
own cream pixels) all sixteen read correctly, worst confidence 0.50. Both "10"s
that used to abstain now read at 0.52-0.56, so the two-digit case is no longer a
coin flip either. `KNOWN_ABSTENTIONS` is empty and
`test_no_unlocked_cell_abstains_on_any_capture` keeps it that way — abstention
is not the cheap safe outcome it looks like, since one silent track disables the
whole check.

Which is the second fix: `GagStock.unread_tracks`, and `preflight` now warns on
ANY unread attack track. The UNKNOWN-track rule stays exactly as it is — the
fixing belongs in the reader — but the next time a track goes quiet it will say
so on the dashboard instead of looking like a stocked GO.

`reference_ui/gag_page_no_gags.png` is now a golden, and `EmptyBagTests` drives
the chain end to end: both zeros read → both tracks LOW → `evaluate` →
GAG_SHOP.

**Second report, hours later, same root.** The toon unlocked level 2 in both
tracks and bought one of each; the bot went on judging it on level 1 and said
GO. `top_unlocked_level` was reading the keys of `counts` — the levels whose
badge *parsed* — so an unlocked level with an unreadable number silently read as
one level lower. And a lone **"1"** is the worst glyph on the page: whole-number
correlation (what `laff_reader` does) leans on the strip's aspect ratio, and a
3×8 bar correlates at 0.35-0.37 against everything, under the floor.

Three fixes, and they generalise past this toon:

* occupancy travels separately (`GagStock.unlocked`, from `is_cell_unlocked`,
  whose margin is 0.66-0.85 vs ~0 — a real signal, unlike a 6 px digit);
* the badge is read **one digit at a time**, the change CLAUDE.md has wanted
  since the "10" case. Components merge on x-overlap first, because a glyph can
  break in two (the "5" loses its top bar on both developed-toon captures) and
  the pieces stack vertically where two digits never share a column. 16/16
  across the captures, worst digit 0.51 — and `gag_page_schticker_book`'s
  THROW-2 "8", an abstention since the reader was written, now reads;
* the rule's evidence is the **deciding cell**, not the track: a level-1 count
  says nothing about a toon who fights with level 2. `describe()` shows `T2:?`
  rather than falling back a level, so this failure is now visible on the
  dashboard instead of looking like a stocked toon.

Plus `inherit_unlocked` at the battle-report fold, or the first fight would have
undone it — the battle grid knows what the toon carries, not what it has
unlocked.

**Third report: `T2:1 S2:?`.** The level was right and the shop trip still did
not fire, because SQUIRT's level-2 count abstained and the LOW check needs both
tracks. The first capture of a "1" in the wild
(`gag_page_level2_unlocked.png`, 7/1 and 7/1, note 16/20) showed why: the two
"1"s are the same glyph one row apart and scored **0.51 and 0.44** against a
0.46 floor. That is not the digits differing, it is template IoU having no
opinion about a bare vertical bar — normalised to a square it overlaps the
template about as well as it overlaps anything.

So the aspect decides. Over all 22 glyphs on the five captures, every "1" is
0.25-0.38 wide-over-tall and every other digit 0.62-0.88 — no overlap, a 1.6×
gap, better separation than the matcher was ever going to give. `match_digit`
is then asked only how well it matches that one candidate, against a looser
sanity floor. `test_only_a_one_is_a_bare_bar` re-derives the separation from the
goldens so the constant cannot drift from its evidence.

Five captures, **20 of 20 counts**, none wrong and none abstained — up from 11
of 16 this morning. The gag page is now read exactly.

## A hurt toon teleported home forever (2026-07-29, from a live report)

FM-34, and it is the first bug `--auto` could not have survived. A toon below
the laff floor, standing in the TTC playground, ran the "back to playground"
book sequence again and again and got nowhere.

The laff floor had two enforcers and both answered a low dial with an *action*.
`LOW_LAFF` mapped straight to `RESET`, so: book teleport → park in IDLE → the
executor resumes the task from the playground → DRIVING → the dial still reads
5 → fires again three seconds later. In a playground it is worse, because there
is no *Back to Playground* button there and the reset detours through **Go
Home** and the estate (FM-31) to arrive back where the toon was standing. And at
START, `preflight` returned `REFUSE`, which `--auto` counts as a failed
attempt — four polite retries inside a minute exhausted the repeat guard and
stood the whole unattended run down.

Neither enforcer was wrong about the number. What was missing was somewhere for
**waiting** to live, because waiting is the only thing that raises it.

`RECOVER_LAFF` is that place (`ttbot/recovery/laff_recovery.py`, the usual four edits at the
`mission_contracts` seam). It stands still — keys released, one dial read a
second — until the toon is past `laff_floor + resume_margin`, then reports DONE
and the runner resumes the leg **with no START button**, which is the whole
point for an unattended run. Three things in it are load-bearing:

* **The resume target is capped by the toon's maximum.** Floor 10 + margin 5 is
  20 laff a 15-laff starter toon can never reach, and it would have waited for
  it forever.
* **Where it waits is the GRAPH KEY, never the name.** `CurrentArea` calls a TTC
  street "Toontown Central" too, so a name test would wait out a street that
  never heals. A toon demonstrably not in a playground gets ONE escalation into
  the reset chain — the return-to-playground doing the thing it is actually
  good at — and waits on the far side of it.
* **The trip budget is refilled by a recovery, never by a re-entry.** That
  distinction is the difference between one trip home and the FM-34 loop, since
  the escalation ends in exactly the state that re-fires the detector.

At the START gate the same floor is now `preflight`'s `HEAL` verdict and
`AutoPilot.note_waiting`: the list and the pick are kept, the repeat counter is
rolled back, and the retry has its own longer backoff. `heal_budget_s` (15 min)
is the honest end for the one case none of this fixes — a toon parked on a
STREET between tasks, where nothing drives it home. A "walk home and heal"
detour, built like the gag-shop one, is the follow-up if that turns up live.

One supporting fix: `live_laff()` now takes the NEWEST of every laff source
instead of the first, and the loop reads the dial itself while parked in IDLE.
The watchdog only reads on DRIVING ticks, so a healing toon was being judged
forever on the reading that parked it — and in `--auto` that is the difference
between resuming by itself and standing in the playground until a human
presses START.

**Live status: never run.** 20 tests in `tests/test_laff_recovery.py` plus the auto
and preflight cases; what none of them cover is a real hurt toon in a real
playground.

## The laff dial read 41 out of 18 all session (2026-07-29, from a live report)

**Reported.** The toon standing at 18/18; `preflight GO: ready (laff=41, ...)`,
`init: ... laff=41 / 18`, and `Laff  41 / 18` on the dashboard. 100 frames
sampled out of `recordings/20260729-111100/` returned `41 / 18` at confidence
**0.26** on 100 of 100 — a stable wrong answer, not a flake. A second report
from the same session had it the other way round: `HEALING 5/15` while the dial
read 5/17, current right and maximum wrong. Single-digit currents read fine
throughout, which is why it looked intermittent.

**Ground truth first.** The reader had never had any: it was calibrated on
five reference screenshots and its own docstring's word for it. So
`eval/laff_ground_truth.json` — 100 frames from eight local recordings, 40 of them
evenly spaced across the 20260729-103054 battle so the current value actually
moves — every value read BY EYE off 10-20x nearest-neighbour crops, none of it
from `read_laff`. That is the nametag lesson applied on purpose: the
classifier's old "0 misclassifications" came from a label set the matcher under
test had produced, and it was worthless. 81 of the 100 frames are legible and
cover both single- and double-digit values in both eyes (5/17, 18/18, 17/17,
11/17, 14/18, 15/18, 9/18, 2/23, 14/23, 17/23, 21/23, 23/23, 20/20); the other
19 are loading screens, blackouts and one **sad state**, where the eyes are X'd
out and there is no number to read at all. `tools/evaluate_laff_reader.py` scores
against it and reports wrong answers, reads-HIGH, abstentions and impossible
pairs separately, because they are not the same kind of mistake.

**What the harness said about the old reader.** 59 of 81 correct (72.8%),
**22 wrong**, 19 of those reading HIGH — the dangerous direction, since a toon
at 4 laff reading 41 passes the LOW_LAFF watchdog and the START gate and gets
driven into a fight — **0 abstentions**, and an impossible `current > maximum`
returned on **17 of 81 frames**.

**Four causes, no one of which was the whole bug.** (1) The eye was a fixed
sub-rectangle thresholded at a fixed grey with the rim removed by area; at 6 px
the rim, the notch between the ovals and the digits are the same pixels. (2)
Both matchers ran on a BINARISED mask, and a 5x8 px glyph binarised is nearly
solid ink — the per-digit IoU scored `"4"` at 0.56 against a real `"8"`. (3)
The whole-string fallback matched `_Atlas._num_masks`, which hstacks glyphs
with a 1 px separator at font size 64 — a 1% gap where the game draws 20% — so
its `"11"` is nearly a solid block and a real `##.##` scored 0.26 against it
and 0.47 against `"17"`. (4) `_read_eye` took that fallback *unconditionally*
whenever the per-digit vote fell under 0.5, which is exactly the 18/18 frame:
per-digit `18` at 0.488, fallback `41` at 0.256, and 41 won.

**Fix.** Region not rectangle (hole-filled ovals, flood-filled from a padded
border so the notch is told from a digit's counter, eroded off the rim); grey
not binary (normalised to the eye's own white level — `gag_reader`'s saturation
argument again); templates rendered as STRINGS through the font's own advance
widths, with `_num_masks` left alone because `gag_reader` and `indoor_ui` match
badges against it; and the match ALIGNED, since a `"1"` is two pixels wide and
half a pixel of phase halves the correlation — candidates are shortlisted
cheaply and the top 12 re-scored with `matchTemplate` over a 1 px-padded crop.
Plus three refusals: a confidence floor, a **margin** floor against the
runner-up, and `current <= maximum`.

**After.** 79 of 81 correct (97.5%), **0 wrong**, 0 reading high, 2
abstentions, 0 impossible pairs, and 19 of 19 no-dial frames still abstain.
The two abstentions are one blurred `"18"` that reads as `"16"` by eye at the
pixel level, caught by the margin floor at 0.013 where every correct read
clears 0.036. 2.2 ms/frame at ~1 Hz. Over 1600 unlabelled frames from four
runs the abstention rate is 2-23% depending on how much of the run is spent in
loading screens and battles, and no run produced a value outside its own toon's
range. FM-39; unit tests in `tests/test_laff_reader.py`, including a
`GroundTruthTests` that scores the whole set when the recordings are present
and skips when they are not.

**Still open.** `MIN_MARGIN` is calibrated against two wrong samples — the
idea (an ambiguous read is not an answer) is measured, its exact value is not.
`ttbot/perception/laff_reader.py <frame.png>` now prints each eye's value, confidence and margin
so a live run that starts abstaining says which eye refused and by how much.

## A VISIT card read as a cog hunt, and always could have (2026-08-01, from a user report)

**Reported.** A fresh capture of the book's ToonTasks page — the same "Honey
Haha / The Laughin' Place / Silly Street" VISIT that has been fixture
`toontasks_1_visit.png` since 2026-07-26 — parsed as `DEFEAT_COG`. Saved as
`toontasks_1_visit_2.png`; nothing about the card or the reader had changed
between the two.

**What made it dangerous** is not the label. The card came out `supported=True`
with a street and a playground, so it *routes*: the resolver would arm a
generic cog hunt on Silly Street. And the wrong kind cost the card its layout
too — only `CAPTIONED_KINDS` read the name under the icon as a caption, so on a
DEFEAT reading "Honey Haha" joined the building line into
`cog="Honey Haha The Laughin' Place"`, a name that snaps to nothing. That is
the FM-24 / FM-28 shape arriving through a third door.

**Why nothing caught it.** A VISIT card is the one shape where the slab-font
header is the *only* witness of kind: not green (that settles COMPLETE), no
progress bar, and no icon-band label (`from:` / `to:` / `Return to:` settle the
other three). `parse_card` takes the classifier's argmax with no margin test.
The vote:

| capture | VISIT | DEFEAT | margin |
|---|---|---|---|
| `toontasks_1_visit` | **0.3558** | 0.3511 | 0.0047 |
| `toontasks_1_visit_2` | 0.3582 | **0.3596** | 0.0014 |

The two 30x102 header strips differ by **45 pixels of 3060, max delta 32/255**
— antialiasing between two frames of the same page. The old capture was never
working; it was on the lucky side of a tie, and the test suite had been
recording that luck as a pass since July.

**Cause: one bad template.** `_HARVEST_SPEC` cut VISIT from a Realms webp as
the `(0.6, 1.0)` tail of a strip with a neighbouring card's corner merged into
it — its own comment said so — giving 98x38 for a word whose ink on a book card
is 102x30, aspect **2.58 against the 3.40 it is matched on**.
`HeaderClassifier` scales by HEIGHT alone, so that template renders 0.60 of a
real strip's width: it could only ever match a *piece* of the word, while
DEFEAT's clean 117x27 renders 0.85 and matches all of it. Every other template
is harvested from a clean strip. This one had been quietly handicapped from the
day it was made.

**Fix, and why the obvious half of it is not enough.** Re-harvested from the
book poster (the same crop the DELIVER template already uses), VISIT scores
**0.755** on the failing capture against DEFEAT's unchanged 0.360, and the
card's confidence goes 0.36 → 0.75. But shipping that alone is the same bug
mirrored: a full-width template lifted VISIT on every *other* card by
0.06–0.11, enough to beat DEFEAT on its own fixture 0.4264 to 0.4050. So
`classify` also prefers candidates that **span** the strip (`COVERAGE_FLOOR`
0.70) — over all 16 header fixtures the true word covers 0.74–1.03 of its strip
and the wrong words that outscore it cover 0.42–0.67. It is a preference and
not a filter: a strip with junk merged into it has no candidate that spans it
(`visit_blake_ice` tops out at 0.57), and there the width is no evidence.

**Verified** over every header fixture: all classify as before except the
failing capture, which is fixed, and `visit_blake_ice`, which drops 0.920 →
0.817 and stays correct. Full parse of both book VISIT captures is now
identical, field for field. FM-44; `SecondCaptureOfTheSameVisitTests` and
`HeaderTemplateCoverageTests` in `tests/test_tasks_book.py`.

**Still open — and this is the real lesson.** The *margin* failed here, not the
winner, and `parse_card` still has no abstain: on a card nothing else can
corroborate it takes the argmax however close the top two are. `laff_reader`
and `indoor_visit.match_interior` both refuse a near-tie for exactly this
reason. The coverage rule makes ties rarer; the next bad template will be
silent in precisely the same way, and the fixture that "passes" will be the
thing hiding it.

## A wedged toon now jumps instead of going home (2026-08-02, offline)

**Asked for.** The bot's answer to "coordinates read fine, the toon is not
getting anywhere" was the universal one: `ANOMALY STALLED -> RESET`, open the
book, teleport to the playground, re-plan the leg. It works — it is the
accepted behaviour in the live logs — and it costs about a minute of the run
every time, which on a cog hunt is several fights. The user asked for the toon
to try to dislodge itself first: hold jump (Ctrl) and forward, turning left and
right in progressively bigger arcs, until the usual return policy kicks in.

**Shape of the fix.** `STALLED` now maps to a new handler state,
`RECOVER_STUCK`, and `unstick_recovery.UnstickRecovery` gets first refusal.
Nothing about the reset changed: an exhausted handler returns `ESCALATE`, which
is the ordinary handler-state escalation into `RESET`, and with **no** handler
registered the `EscalateHandler` stub does that on its first step — so
`--no-unstick`, and every caller that registers nothing, reaches the reset one
tick later than before and otherwise identically. That is the same pattern
FM-34 used to put `RECOVER_LAFF` in front of the same reset.

One round is a TURN phase (forward + one rotation key for `turn_seconds ×
round`, capped at 2 s ≈ 180° at the measured 91 deg/s, LEFT on odd rounds and
RIGHT on even) followed by a straight SURGE, with jump pulsed through both.
Defaults: 6 rounds, ~32° / 64° / 95° / 127° / 159° / 180°, about 12 s of
wiggling before the book gets its turn.

**Three decisions worth keeping.**

*Jump is a fourth key, not a fourth field on `ControlCommand`.* That dataclass
is the follower/avoidance seam — every producer and consumer of it means "where
do I steer", and the recorder, replay and visualizer read its shape. So
`HandlerResult.jump` → `Directive.jump` → `KeyController.set_jump` travels
beside the command, and is kept out of `KeyController.motion` so dead reckoning
never integrates a hop into a pose.

*The escape test refuses the dead-reckoning bridge.* This handler holds forward
into the very obstacle that stopped the toon, which is exactly the input the
reckoner turns into 20.5 units/s of imaginary progress — the same reason
`StallDetector` bars a reckoned pose from re-arming it. `snapshot.dead_reckoned`
is a third consumer that must see through the bridge.

*The budget is per episode, not per entry.* `round` survives a DONE, so a toon
that breaks free, drives four seconds and wedges again resumes at the next turn
size up instead of re-trying the nudge that already failed — otherwise the pair
(15 s stall window, 12 s of the same small wiggle) loops indefinitely and the
reset never arrives. Only a quiet minute, or the escalation itself, clears it.

**One real bug, caught by the tests.** The phase clock read
`now - (self._phase_started or now)`: a handler entered at wall-clock 0.0 has a
falsy start stamp, so `elapsed` was 0 forever — the turn never gave way to the
surge and the jump duty cycle never left its ON phase. Explicit `is None` tests
now, which is worth remembering anywhere a *time* is optional.

24 tests in `tests/test_unstick_recovery.py`: the manoeuvre, the escape rules, the
budget, the FSM wiring (including "with no handler this is still the old
reset"), and the key seam through a faked `pyautogui`.

**Untested live**, and three things only the game can settle: whether the client
hops on a HELD Ctrl or only on its rising edge (the handler pulses, so it should
hop either way), whether an arc at walking speed frees the geometry the bot
actually gets caught on, and whether `escape_units` 8 is the right line between
"slid free" and "shuffled in place". Every round prints one `unstick:` line.

## The post-completion book marathon was cut down (2026-08-02, offline)

**Asked for.** A completed task used to spend a long stretch parked in the
book: the VERIFY read OCR'd the whole ToonTasks page just to answer "is it
done?", the ack then re-read the *same page* a second time to ask "so what's
next?", and the next task's return leg opened the book a third time for Back
to Playground. Separately, every book location read ("You are in:") paid
PaddleOCR — seconds per read, plus a many-second engine build on the first
one — for a two-line closed vocabulary.

**Three changes, two of the three trips left.**

*The completion verdict is now colour, not OCR.* A finished task's card is
REPLACED by its pale-green turn-in poster, so
`task_reader.classify_posters` (pure CV: `detect_task_cards` + a per-box
DONE-hue fraction — measured 0.79–0.80 green vs ≤ 0.013 cream over every
fixture) censuses the page the moment it is captured, and
`read_tasks_via_book_ex` hands the census to the verify read *before* the OCR
parse starts. A page whose EVERY poster is green is the single supported task
finished; `BookProgressProbe.pump` delivers `pending=False` to the executor
right then, independent of whether the parse even succeeds. The conservative
clause matters: `1_of_3_defeated.png` shows a green card sitting right above
a still-running cream hunt (the user can carry a finished task the bot never
touched), so **any cream poster makes the colours inconclusive** and the OCR
verdict decides exactly as before — which is also the fallback whenever no
green is seen at all (a part-done hunt still gets its N/M read).

*The verify read's parse IS the refresh.* When a read concludes "complete"
(by census or by the card being gone), its report is kept and
`take_refresh` hands it to `task_finished`, which used to start a second
book trip for the identical page. If the ack beats the parse out of the
book, the probe's `on_refresh` lands it moments later; only a parse that
genuinely *failed* still costs the old second trip (`on_refresh_failed` →
`start_task_refresh`). A book-*count* completion (N/M met with the card
still listed) deliberately does not fold: that report still lists the
finished card, and re-offering it as an option is FM-22's re-run shape.

*The map page's location is template-matched, OCR only as fallback.*
`book_reset.read_location_by_template`: the "You are in:" box is split into
ink-line strips and read with `task_reader.RenderedLineReader`. The street
line separates strongly (`Punchline Place` 0.754 vs 0.516 runner-up;
`Playground` 0.929 vs 0.454) and every street names its playground uniquely,
so line 1 — weaker, because all candidates share the "You are in:" prefix —
only decides when line 2 says "Playground" (prefix located at 0.752, cropped
off, names matched 0.451 vs 0.335). Any miss, margin failure or
line-1/line-2 disagreement returns None and PaddleOCR runs as before, so an
estate, a cog HQ or a clipped frame degrade to today's behaviour, not to a
guess. 8–26 ms measured on the reference captures — and (follow-up, same
day) the RESET flow no longer needs paddle *at all*: every return-to-PG read
(`BookResetMachine` READ, the blocking `run_book_reset`,
`read_location_via_book`) goes through `BookResetActions._read_location`,
which passes `use_default_ocr=False` — templates plus only an explicitly
injected backend, never the shared engine. A reset tolerates an unresolved
location (parks unlocalized, FM-10 — the paddle-less behaviour that was
always supported), and the estate re-read after Go Home names no playground
by design, so the old fallback burned seconds mid-recovery to learn nothing.
The OCR fallback remains for the location-first callers only: `survey_book`
(INIT) and the CLI. `TestResetPathNeverBuildsDefaultOcr` pins all of it.

**What was NOT folded:** the third book open — the RETURNING leg's actual
Back-to-Playground teleport. It is a game action decided *after* the next
START (preflight can refuse, auto can park, the turn-in can be on the current
street), so firing it speculatively from the verify trip risks teleporting a
toon whose next task never starts. It stays a separate, deliberate open.

Tests: `FoldedVerifyReadTests` (probe verdict/fold semantics),
`PosterColourTests` (census on every fixture, including the two-card page
that forbids "any green = done"), `TestLocationTemplates` (both real map
captures read; gag page, street scene and empty frames refused; OCR proven
unconsulted on a template hit). **Untested live:** the census and template
scores rest on the existing captures — the first live completed-task lap
wants watching for a page the fixtures never showed.

## The indoor recovery pipeline — hopeless parks now go home (2026-08-02, offline)

**Asked for**, off two live observations in `algans_notes.md`: "indoor bot
failure did not lead to recovery pipeline" and "incorrect door entry leads to
'mission complete' rather than unexpected door entry". Both ended the same
way — the visit mission reports DONE (or FAILED), the indoor machine degrades
to park-and-wait-for-the-user, and an unattended run stands there forever.

**The escape hatch is the reset chain the run already trusts.**
`MissionRunner.request_reset(reason, snapshot)` enters RESET from anywhere
outside a running recovery — including the terminals, which is where the
executor stands when it decides — and the registered book handler drives the
same Shticker-book → Back-to-Playground sequence every watchdog escalates
into. The reset parks in IDLE and the executor's existing `_after_reset`
resumes the task from the playground, bounded by `max_resets` exactly as a
watchdog reset is. No new FSM state, no new handler.

**Three triggers, all executor-side:**

* *"Mission complete" but the expected UI never appeared.* `IndoorVisit` grew
  an opt-in give-up clock (`give_up_s`, None by default — preflight's restock
  trips are untouched): parked AT_NPC with the interior unknown, or with the
  exit route dead, or with NOTHING ever observed — no UI recognised **and**
  the coordinate panel never once occluded (the fallback watcher still
  BEFORE) — for `give_up_s` raises a one-shot `ESCALATE`. The executor
  enables it only when a UI reader is wired (without one "no UI seen" is not
  evidence; the bot never looked) at `indoor_give_up_s`, default 30 s.
  Evidence of a conversation — a recognised UI, an occluded panel — clears
  the clock, and the user's own walk-out still beats it at any moment.
* *A FAILED mission,* RUN or VERIFY phase: instead of `_park_failed` where
  the toon stands, request the reset and retry from the playground. Two
  refusals keep it a recovery rather than a loop: a FAILED on the heels of a
  RESET (the chain itself just failed) parks, and an exhausted `resets`
  budget parks. A VERIFY-phase failure re-enters VERIFY after the reset (via
  `_verify_after_reset`), because a resume into RUN with a full tally would
  never re-open the book.
* *The exit-route special case:* `abandon_exit` after a FINISHED conversation
  means the visit is complete bar the walk-out — so the escalation flags
  `_complete_after_reset` and the landed reset ACKS the task from the
  playground instead of driving back to a building with nothing left in it.

Fakes without `request_reset` (and every caller that passes no `give_up_s` /
no reader) keep the old park behaviour byte-for-byte — the executor falls
back to parking whenever the chain is unavailable.

Tests: `RequestResetTests` (runner: entry from FAILED/DONE, no stomping a
running recovery), `GiveUpEscalationTests` (indoor: each hopeless shape, the
evidence-clears-the-clock case, the walk-out still winning),
`MissionFailureRecoveryTests` + `IndoorRecoveryTests` (executor: request →
RESET → IDLE → resume/ack, the failed-reset and budget parks, the old-runner
fallback). **Untested live:** whether the book serves "Back to Playground"
from *inside* a toon building — if the button is absent there, the handler's
existing Go Home detour (FM-31) is the degradation, which still ends in a
playground.

## Doors are entered squarely, not on an arc (2026-08-02, offline)

**Asked for.** Door triggers reject a grazing approach, and the old entry
produced exactly that: the door leg's `arrived` fires on PathFollower's
7-unit radius — often while the toon is still tracking the corridor at a
sharp bearing — and `tunnel_tick` then steered-while-walking, arcing into
the door frame at whatever angle the arc happened to close on.

**The entry is now sequenced: stop in front, square up, push straight in.**
`navigation.door_standoff` names the point ~6 units out from the door into
the street; the direction is derived the same two ways a route reaches the
door (the virtual attachment's corridor perpendicular — the projection
logic is now shared via `containing_or_nearest_corridor`, so standoff and
route always agree — or the authored approach edge), and it REFUSES rather
than guesses: a centreline door (gap < 1 unit, which side is "the street"
is a coin flip) or a graph with no usable backbone edges returns None and
the entry falls back to the old arcing hold. `tunnel_tick`'s door branch
runs APPROACH (walk to the standoff, pivoting in place past 55°) → ALIGN
(rotate WITHOUT forward until within 10° of the door — ~1 unit of lateral
miss from 6 units out) → PUSH (forward only, no steering, until the
blackout advances the leg). Phases only advance: re-litigating alignment on
a mid-push heading wobble would swap forward for a turn key right at the
trigger volume. State is `DrivingState.door_entry`, route group —
`invalidate_route()` resets it. Tunnels keep the arcing entry untouched
(wide mouths, head-on graphed approaches), and the dashboard status shows
the phase (`... | TO STANDOFF / FACING DOOR / PUSHING IN`).

**Street doors outdoors ONLY** (`door_entry_applies`): a playground door
(Toon HQ, the gag shop — graph key in `PLAYGROUND_GRAPH_KEYS`, kept local
from `book_reset.PLAYGROUND_GRAPHS` exactly as `task_missions` does) opens
off a plaza the toon already approaches head-on, and an interior's doors —
the walk back out — are driven in rooms the street-side standoff derivation
knows nothing about. Both keep the old steer-while-walking hold. An
interior is recognised by the `exit` label its driving contract requires
(`graph_io.interior_problems`), so a half-graphed interior — which can
never load an exit mission anyway — never reaches the question.

Tests: `DoorStandoffTests` (perpendicular + authored-edge directions, the
collinearity with the route's final approach line, both refusals, entrance
edges excluded from the direction), `DoorEntryTests` (each phase's keys,
the one-tick fall-through when already squared up, push never re-litigated,
fallback, reset). **Untested live:** whether 6 units and 10° are the right
numbers against real TTR door triggers, and whether the ALIGN rotation
overshoots on OCR heading latency (the fix would be pulsed turns).

## The battle exit starved on a two-9 pose (2026-08-02, from a live screenshot)

**FM-45 — FM-37 one row worse.** A won fight left the toon standing at
`x=-495.455, H: 49.782`: both rows carry the `9` the digit bank cannot read
with margin at bubble size (FM-37's closing note), so only y/z parsed, the
3-of-4 exit starved on every frame of a standing toon, and the run sat in
BATTLE headed for the `stalled` → reset → defeat-unbanked tail. The
dashboard made the cause legible: the coordinate crop drew every glyph
green (score ≥ 0.28; margin is drawn nowhere) while the authoritative
`lines:` readout had the x and h slots empty.

`coordinate_panel_readable` now also accepts **registered** rows —
`DetectionResult.baselines`, which the FM-42 placeholder path emits even
for value-rejected rows — provided `EXIT_PARSED_ROWS` (2) rows genuinely
parsed. The 2 is measured, not chosen: re-scoring FM-37-style over all 19
recordings on disk (21 747 BATTLE-state frames), a ≥1-parsed variant hits a
hazard FM-37's recordings never showed — the round-movie camera parks a
fully drawn bubble in the ROI for ~5 s mid-fight parsing exactly one row,
running the debounce to 12 of its 8 — while ≥2 rejects those windows and
keeps the worst in-fight run at the shipped rule's 7, with one more
post-fight block firing on the free set (12 of 19). FAILURE_MODES.md FM-45
has the table and the frame names.

**Still open:** the `9` itself (planner/follower still starve on such
poses), and a hypothetical three-9 pose would starve even this rule — the
wiggle-to-change-the-digits probe is the known next step if one is seen.

## The bot's own pointer hid a dialogue button (2026-08-02, from a live video)

**FM-46 — FM-41's trap, occlusion instead of rollover.** A live Visit to
Will Wiseacre clicked one dialogue page at frame (619, 152) and then stood
mute in front of a 5-line balloon whose forward arrow rendered at ≈(620,
150): consecutive pages draw the button on the same few pixels, the pointer
stays where `pyautogui.click` left it, and the pointer graphic covers the
~9 px glyph whole. The balloon read present-but-button-less (correctly — the
button IS the discrimination), the quiet clock ended the conversation, and
the undismissed balloon then covered the coordinate ROI, wedging the
walk-out leg in WAITING FOR COORDINATES until the reset chain fired. No
recording was flushed; the root cause was pinned from the user's screen
video by calibrating its geometry against a frame where the OCR read
succeeded — the balloon passes every size/edge gate; only the button is
missing, and only under the cursor.

Fix in `ttbot/indoor/indoor_ui_actions.py`: every dialogue click parks the pointer
bottom-left afterwards (`park_pointer`), and `NpcUiSession.read` moves a
pointer it finds inside a present-but-button-less balloon so the next
throttled scan sees the button (`_unhide_button` — never a click from
memory). **Wants a live multi-page conversation** to confirm end-to-end;
watch for the `NPC: pulled my own pointer off the balloon` console line on
the first visit after a task-panel Choose.

## The run-away reset stopped touring the estate + gags restock mid-run (2026-08-03, offline, from a user report)

**FM-48.** Running away from a street battle teleports the toon to the
playground, but `CurrentArea` still named the street and the escalation's
reset found no Back-to-Playground button — so every fled fight detoured
Go Home → estate → Back to Playground, teleporting the toon to where it was
already standing (the notes' "go home -> back to playground spam").
`MissionRunner.reset_context` now stamps why each RESET/RETURNING runs, and
for causes where the game itself moved the toon (the battle escalation, the
RETURNING leg) the book machine may finish IN PLACE: no button + a location
read positively naming the playground hub → close the book, report
`in_place`, localize off the read — which is also the missing graph
transition. Wedge/coords-lost resets still take the round trip on purpose
(an in-place completion moves nothing and would loop the stall watchdog).

**FM-49.** The gag sufficiency rule ran only at START, so a hunt that spent
both attack tracks kept hunting — fights it could not win, fled through the
reset chain until `max_resets`. The same rule now runs on plain driving ticks
against the stock each battle folds in: `TaskExecutor.hold` suspends an
ACTIVE executor (post_update inert while held), the ordinary `RestockTrip`
drives the shop (no dashboard option — `load_shop_mission` never touches
`runner.current_task`), and `resume_from_detour` re-plans the same task with
the tally preserved. Fires on post-reset resumes too, which is what makes the
gagless flee-loop converge: fled fight → in-place reset → resume in the
playground → shop → hunt on, stocked.

Both offline: FAILURE_MODES.md FM-48/FM-49, tests in `test_book_reset`,
`test_mission_integration.ResetContextStampTests`,
`test_task_executor.MidRunRestockTests`. **Wants a live read**: watch for
`already in the playground - closing the book in place` after a fled fight
(and that the dashboard graph flips to the playground without the estate
detour), and `gag shop: attack gags spent mid-run` once a long hunt drains
the bag — the trip should walk in, buy, walk out and resume the hunt with the
defeat count intact.

## A zero read as a confident 6 — the badge argmax got a margin (2026-08-03, from a user report)

**FM-50.** `gag_page_level3_no_gags.png` (levels 1-3 unlocked, 0/25 gags)
read `THROW 3:6` while SQUIRT's *identical* on-screen zero one row down read
0 — and a deciding cell reading 6 is not "low", so an empty toon passed the
START gate silently. The user's question ("aren't the 0s identical?") was
the diagnosis: the two badge windows sit one row-pitch apart, their
sub-pixel phase antialiases the same glyph into different masks, and at
~6x8 px the rendered 0/6/9 are the same ring — the IoU argmax sat within
hundredths (6 won one cell by 0.007, 0 won the other by 0.010) with no
margin test. `gag_reader.MIN_DIGIT_MARGIN` (0.025) now abstains near-ties —
measured: every correct read across all 28 known glyphs wins by ≥ 0.042 —
so both coin-flip cells land in the loud `unread_tracks` warning instead of
one silent wrong number. All 26 previously-correct reads unchanged;
`test_gag_reader.NearTieAbstainsTests` guards the gap. Still open: actually
*reading* the cell wants grey-aligned matching (laff_reader's) and a real
6/9 badge capture, which none shows yet.

## Fishing landed offline — wants a live read (2026-08-03, offline)

The last kind of card the bot read only in order to refuse it now routes.
"Recover 4 Goldfish **by:** Fishing" resolves to a `DOCK` destination, drives
to a graphed board in the playground, fishes a bucket, walks to the fisherman,
clicks *Sell All*, and lets the ToonTasks page decide whether to go round
again — `count_known=False`, the same rule a RECOVER cog hunt runs under,
because what drops is random.

No new FSM state, for the reason the indoor half needed none: it is the same
shape one storey down. `ttbot/fishing/fishing_session.py` is pure (`FishingSession` at the
dock, `SellStop` at the NPC — injected clock, duck-typed readings, actions
out), `ttbot/fishing/fishing_actions.py` owns the mouse, and the loop performs what the
executor's two new phases relay. The pond is graph data: a `fishing*` node and
a `fisherman` node in a playground graph, refused **by name** when either is
missing. FISHING.md and GRAPH_SCHEMA.md "Fishing" have the design; the TTC
pond is already graphed (`fishing-pod-1`, `fisherman`), which is why the
resolver matches the bare word `fishing` rather than a spelling of "dock".

One rule changed underneath it: a book that reads "not done yet" no longer
spends a verify round for a **countless** hunt. It is the expected answer on
every lap rather than a disagreement — the bot came to ask, its own tally
never claimed otherwise — and spending a round parked a healthy fishing run
six buckets in. `max_fishing_rounds` (12) bounds the loop instead, and a lap
survives a reset or the budget is not a bound.

**Wants a live read**, and the list is longer than usual because a cast is the
only DRAG in the bot and nobody has made one:

- **The drag gesture itself.** `cast_drag` walks the pointer out in 8 steps
  over 0.4 s with 80 ms holds either side, on the theory that a client
  sampling the pointer once a frame reads a teleporting down/up pair as a
  click in place. Watch for the arrow graphic (`reference_ui/fishing/arrow*.png`)
  actually rendering. `--no-fishing-live` logs every gesture without making
  it, which is the way to watch the aim first; it is a flag of its own so
  NPC clicking stays on.
- **Does the fisherman's panel open on proximity or on a click?** `SellStop`
  assumes proximity, which is what the 2.5-unit arrival radius is for; its
  `appear_timeout_s` give-up says so out loud rather than hanging if not.
- **Is the Shticker book reachable while the fishing UI is up?** If the icon
  is hidden there, `corner_serves_book` waits indefinitely by design (FM-43),
  so a watchdog reset fired mid-bucket would stall. The `EXITING` phase is
  meant to make that moot; a watchdog does not go through it.
- **`STAND_ARRIVAL_RADIUS` 2.5 and `DEFAULT_LOB_PIXELS` 245** are borrowed and
  screenshot-calibrated respectively, not measured against the real pond.
- **The catch card's blue check vs the red X beside it** — clicking the wrong
  one throws the fish back, and only the bucket count would ever say so.

Offline: `tests/test_fishing_session.py` (30) + `tests/test_fishing_pipeline.py` (33).

## Door names came off the hand graph and onto the game's own table (2026-08-06, offline)

Executed docs/DOOR_NAMES_HANDOFF.md end to end. A task card prints the
building's NAME, and until today the bot matched that against hand-typed
`graphs.json` door labels — which are wrong in 15 of 88 places and, in the
Toontown Central playground, absent for six buildings out of eight.

`tools/building_names.py` pulls `TTLocalizer.zone2TitleDict` (plus
`NPCToons`) out of open-toontown into `data/building_names.json`;
`tools/extract_world.py` joins it to a door **arithmetically** — interior zone
= `branch - branch % 100 + 500 + block`, the block being the integer in the DNA
element's own id — and writes the name into `data/world/*.json`, with the
reconstructed sign kept beside it as `sign` and never matched on. Nothing on
the driving path reads a name at runtime.

Measured against the hand graph, which is the only independent ground truth on
disk: 65 agree, 15 differ, **every difference is the graph being wrong** —
`Monkey Tracks` → *Monkey Tricks*, `Shortle Cafe` → *Chortle Cafe*, `Rubber
Chicken Sandwhiches`, `Phoney Baloney`, and seven cinemas graphed as their
marquee (`Now Playing Steamboat Willie` is the *Toontown Playhouse*). Toontown
Central goes from 2 named doors to 9, which closes the §0a graph gap by data
rather than by graphing: the Library, the Bank, the School House, Toon Hall,
the Clothing Shop and the Pet Shop now route.

**The wiki fallback the handoff planned turned out to have nothing to do.** 15
of TTC's 101 landmarks have no title in the table, and not one of those interior
zones appears in `NPCToons` — no NPC, so no card can ever name them. `building`
is `None` there rather than guessed, `npcs` travels beside it so the claim stays
checkable, and `validate_world` counts unnamed-doors-with-an-NPC on every run
(0 everywhere).

Three pieces of plumbing came with it:

- **Tunnel labels are derived**, not inherited positionally: every tunnel
  carries a `dest_key` off its own DNA name (`linktunnel_tt_2226` → `loopylane`)
  beside the hand graph's inconsistent `label`, so a zone with no graph is
  routable at all. `tunnel_by_label` answers to either vocabulary.
- **`DoorTarget`** — `task_resolver` now emits `door_point` as well as
  `door_node`, and the leg target resolves to the NODE whenever the graph has
  one, so a door both sources know is driven byte-for-byte as before. Only an
  ungraphed door resolves to the target object; `_target_point` reads its
  coordinates, the door guard whitelists by POSITION, and `--nav graph` refuses
  it by name instead of raising something that reads like a corrupt mission.
- **A defect the naming exposed**: three door approaches were *walkable and
  unreachable at once*, sitting in pockets the barrier subtraction pinched off.
  Toon Hall's was a 77 sq unit porch, so a visit resolved and could not be
  driven. Approaches now prefer the zone's largest walkable component within
  the chosen direction — across the sign flip it would answer "the front is
  walled off" with a point round the back. `evaluate_field_nav` over TTC:
  41/44 simulated drives arrived before, 45/48 after.

`donaldsdock` is extracted as the proof that a second playground is a list
entry, not code: 5 doors, all named, 4 tunnels, and it passes every
zone-generic test. Nothing routes there — `street_playgrounds` still reads
`graphs.json` and there is no inter-playground router.

Offline: `tests/test_building_names.py` (new), plus additions to
`test_task_resolver`, `test_task_missions`, `test_model_nav_integration` and
`test_world_region`. Suite 2591, same four known-broken inherited failures.

**Wants a live read**, one thing above all: **a VISIT to a Toontown Central
playground building** (the Library or the School House). It is the first leg
ever driven to a door with no graph node — no squared door entry, no interior
spawn table, so it should walk to the doormat and park for the user. The
Toon HQ leg also moved, from the wrong one of that building's two doors to the
one the graph recorded, which every finished task ends on.

## M1 — Hardened navigation + cog avoidance, stress-tested  ← DONE 2026-08-06

The navigator must survive real streets before anything above it matters.

**Met, and by a different route than this milestone anticipated.** Every item
below was written assuming the answer was a better *steering rule* over a
hand-drawn graph. It was not: the answer was to stop approximating the street
and read it out of the game's own collision geometry (docs/NAVIGATION.md, and
the landing note at the top of this file). Read that before reopening anything
here — several items describe a corridor that no longer exists on the driving
path.

The user's part below is likewise **no longer blocking**: a street's walkable
area, its doors and its tunnels are extracted, so hand-graphing is now needed
only for interiors, ponds and playground/street topology.

User's part (was in progress): finalized graphs for each street, plus
deliberately "dangerous" graphs routed through cog-heavy areas to stress-test
avoidance. Build them with Graph Studio (`tools/graph_studio.py`, see
GRAPH_STUDIO.md).

- [x] Integrate nametag YOLO into the navigation loop (it is currently only in
      `tools/demo_nametag_yolo.py`). Screen-space avoidance: tag height ≈ proximity,
      tag x ≈ bearing; bias steering away, stop-to-turn for large center tags.
      (`debug_frames/` recordings are for testing detectors individually, not
      for full-loop replay.)
      Landed as `ttbot/perception/cog_tracker.py` (ONNX detector, edge-indicator filter) +
      `ttbot/navigation/cog_avoidance.py` (pure threat/bias logic with smoothing + hysteresis).
      Navigator flags: `--no-cog-avoidance` (detect + visualize only),
      `--no-cog-detection` (fully off), `--cog-every N` (inference every Nth
      loop). Avoidance constants live on `CogAvoider` for stress-run retuning.
      **Reworked 2026-07-24** into a VFH gap planner (`ttbot/navigation/gap_planner.py`): cog
      threats + corridor walls + shop doors paint blocked bearing-wedges;
      steering picks the free gap nearest the route pull (commit hysteresis,
      sweep-through penalty, dead-ahead veto wedge for the forward key).
      `ttbot/navigation/cog_avoidance.py` keeps threat assessment + ghost/blind-spot memory
      and delegates steering; FM-4/FM-8 protections are now structural.
      Constants live on `GapPlanner` + `CogAvoider`.
      **Tuned + live-validated 2026-07-24 (second round):** ghost/blind-spot
      memory now opt-in (`--ghost-danger`), far-cog cutoff calibrated from a
      user decision-boundary screenshot (`far_height_fraction` 0.045 — cogs
      smaller than ~27 px at 600 produce zero steering), and a PathFollower
      cruise progress gate ("if this facing still progresses the corridor,
      don't turn") that cut clear-street turn ticks 59%→23% in replay.
      First live runs where avoidance genuinely works: roughly 60–70%
      end-to-end street completion (eyeballed, not yet measured).
- [x] Unified bot-state dashboard: one window with state, graph + route,
      position/heading, cog detections, key states, per-channel health.
      Landed 2026-07-24 (DASHBOARD.md): status panel (FSM state, controls,
      laff, current task + resolved target, homing/door target, last
      anomaly), Start/Stop button + SPACE hotkey, battle panel replacing
      the frozen cog panel in battles, and the `--idle --inject-task`
      two-stage confirm workflow.
- [x] Graph schema v2: node `type` (tunnel/door/waypoint), `building` name,
      `avoid` flag — so the finalized graphs land in their final format.
      See GRAPH_SCHEMA.md for the format and editor controls.
- [x] Door navigation in the corridor model: an edgeless door target is
      attached virtually (`GraphPlanner._attach_target_door`) to its
      containing/nearest corridor for that route only (base graph never
      mutated); the DoorGuard whitelists the target door (`target_door`) and
      it is excluded from the gap planner's door wedges; `navigate_street
      --target-door <id>` drives it and walks the toon in. Non-target doors
      stay unavailable as transit nodes and are still hard-avoided.
- [x] Stress-test on the dangerous graphs; catalogue failure modes.
      Catalogue landed as FAILURE_MODES.md (FM-1..FM-8); the VFH rework
      made FM-4/FM-7/FM-8 protections structural, and the three fatal
      recordings replay clean under the gap planner.
- [x] Recovery: anomaly detection (BATTLE_ENTERED, COORDS_LOST,
      UNKNOWN_LOCATION), recovery escalation ending in Shticker book →
      Return to Playground.
      Landed 2026-07-24 (INTEGRATION.md): BATTLE_ENTERED (battle_handler —
      fight via ThrowSquirtPolicy, 2+ cogs run away; clicks gated behind
      `--battle-live`), WRONG_INTERIOR (door_recovery — 180° turn, walk
      out, reacquire), STALLED / COORDS_LOST / LOW_LAFF<10 (watchdogs +
      laff_reader), all escalating to book_reset (Shticker book → map →
      Back to Playground, which doubles as a "You are in:" location
      sensor) and parking in IDLE with controls off. Offline-tested only —
      **live validation is the next step** (order in CLAUDE.md).
- [x] Iterate avoidance until it is smooth on the stress runs.
      The 2026-07-24 note here read "~60–70% street completion, eyeballed;
      measure properly before tuning further" and stood for six weeks. It was
      measured, and the tuning was not the answer — **model-based navigation**
      (2026-08-06) cut cog exposure on the same tour from 22.0% of driving
      ticks to 7.8%, and blocked-way ticks from 4.0% to 0.3%, by giving the
      avoider the whole street to steer within instead of a corridor's width.
      `tools/ab_nav_report.py` is the per-run measurement this item asked for.

Exit criteria: dangerous-graph runs complete or recover on their own; the
failure-mode catalogue is empty or has mitigations; avoidance looks smooth.
**Met.** The catalogue's navigation family (FM-2, FM-4, FM-7, FM-8, FM-21,
FM-23, FM-72) is mitigated or obsolete; what remains OPEN there is perception
(FM-70), the client (FM-73, FM-74) and a joined battle (FM-15, FM-17) — none
of them steering. The recoveries carry what is left: `unstick_recovery` freed
the toon on all six STALLED entries of one supervised hour without reaching a
reset.

## M2 — Orchestrator state machine

Partially landed ahead of schedule: `ttbot/mission/navigate_mission.py` + `ttbot/mission/street_runtime.py`
(2026-07-21) provide the multi-leg MissionRunner FSM — ACQUIRING / DRIVING /
ENTERING_TUNNEL / TRANSITION with black-screen transition detection,
post-transition reacquire grace, and honest timeout fail-stops.

- [x] FSM core: NAVIGATE, TRANSITION (black screen), arrival handling,
      drive-through tunnel entry, leg cycling (MissionRunner).
- [x] Anomaly states from M1 recovery (BATTLE_ENTERED, COORDS_LOST,
      UNKNOWN_LOCATION) folded into the FSM.
      Landed 2026-07-24 via `ttbot/mission/mission_contracts.py`: IDLE / BATTLE /
      RECOVER_DOOR / RESET states, AnomalyDetector + StateHandler
      protocols, and the marked registration seam in navigate_mission
      `main()`. See INTEGRATION.md (contracts, tick order, ownership map).
- [x] Tick-based recovery handlers (2026-07-24). BATTLE and RESET no longer
      block the loop for a whole fight/reset: `BattleHandler` advances a
      `combat_controller.BattleMachine` and `BookResetHandler` a
      `book_reset.BookResetMachine`, one capture-analyze-act cycle per tick,
      returning BUSY until done. Deletes the `_ui_pump_sleep` dashboard pump
      (FM-12's root cause) and folds in four live fixes: explicit MAP page-tab
      click on reset, a cosine left/right coord-loss wiggle, resume-path
      coordinate logging, and the throw→squirt commit/click-retry fix (FM-13).
      Handler execution model is canonical in INTEGRATION.md. Offline-tested.
- [x] Ground-truth `CurrentArea` (2026-07-24). "Where the toon IS" is now an
      explicit `MissionRunner` owner, decoupled from the active leg: updated by
      the book reset's "You are in:" reading (highest priority, regardless of
      mission legs), tunnel transitions, and mission start. The dashboard's
      graph follows it (fixing "the graph didn't update to the playground on
      return"), and planning reconciles the active leg against it at ACQUIRING
      (leg-move when the mission covers the toon's area, else park in IDLE —
      the general mechanism FM-10's playground leg-search became). Additive
      `HandlerResult.reset_area`, `BotStatus.area_*`, and a `current_area`
      telemetry field. See INTEGRATION.md §8; `tests/test_current_area.py`.
- [x] Resume-after-reset. Landed on the TASK side rather than the FSM side,
      which is why this item read as open long after it worked: the runner still
      parks in IDLE with controls off (the policy decision below was answered
      "park"), and `TaskExecutor._after_reset` is what re-resolves the task and
      re-plans it **from the playground the book reading established**, on a
      `max_resets` budget. `_verify_after_reset` lands a resumed task in VERIFY
      rather than RUN, `resume_from_detour` does the same for a gag-shop trip,
      and `MissionRunner._reset_landing_fallback` (FM-63) names the playground
      when the book page would not read — without which the resume plans against
      the street it just left and PLAN_FAILED fires on every tick.
- [x] Retire legacy `main.py` loop. It lives in `legacy/` (2026-08-05 repo
      reorganisation) and nothing imports it. Kept as reference for the
      pre-vision minimap approach, not as a code path.

## M3 — Task acquisition

Task icons are fixed, so this needs no user intervention — capture the task
panel ourselves and pick a solid OCR approach for the text.

Scaffolding note (2026-07-21): TTR was down, so UI reference screenshots came
from Toontown Realms first. **Update 2026-07-24: user confirms Realms graphics
are identical to TTR** — the client-mismatch caveat is retired. Remaining
verification is about coverage only: UI states the reference set never showed.

- [x] End-key / Shticker task page OCR → structured task.
      Landed as `ttbot/tasks/task_reader.py` + `ttbot/tasks/task_vocab.py` (see TASK_READER.md):
      panel mode reads all 4 slots off a full End-key frame into `Task`
      objects (kind, cog, count, level, progress, Location, confidence).
      47 tests; every closed-vocab field correct on the whole reference
      set (PaddleOCR + vocabulary snapping).
- [x] Live glue. **Superseded 2026-07-26 — the End key does nothing in TTR.**
      Pressing End was verified live to produce no panel at all; that overlay
      is a Realms feature. Tasks live on the Shticker book's **ToonTasks page**
      (5th tab). `detect_slot_markers` cannot find them either: it hunts a red
      circled digit that is the item-QUANTITY badge (present on RECOVER tasks,
      absent on VISIT), so it returned 0 even on the right page.
      Landed instead: `task_reader.detect_task_cards()` (locates the poster —
      task-kind independent, cream for a live task and pale green for a
      COMPLETE one) + `read_task_page()`, driven by
      `live_task_reader.read_tasks_via_book()`, whose page predicate reads the
      "ToonTasks" title rather than counting posters. The *parser* was never at
      fault: feeding `parse_card` the card's true bbox reads
      `VISIT / Honey Haha / The Laughin' Place / Silly Street / Toontown
      Central` correctly. `LiveTaskProvider` (End-key) is kept but dead.
      JSON injection unchanged: `ttbot/tasks/scripted_tasks.py` + `--inject-task`.
- [ ] **Multi-task carrying.** Only SINGLE-task capability is implemented.
      `read_task_page` numbers cards in reading order, but the game's own slot
      grid on the book page has never been captured — every reference has one
      card, so the column/row pitch is unknown and slot numbering above one
      card is positional, not authoritative. Free capacity is inferred from the
      card COUNT against `bot_init.MAX_TASK_SLOTS` (4), because an empty slot
      draws no poster at all. To finish: capture the ToonTasks page carrying
      2–4 tasks, derive the grid, and map card position → real slot index.
- [x] Task → destination resolution (NPC building lookup / cog street choice).
      Landed as `ttbot/tasks/task_resolver.py` (`ResolvedDestination`: DOOR / COG /
      TUNNEL / NONE) + `street_cog_spawns.json` (sourced TTC suit splits —
      Loopy Lane 70% Lawbot, Punchline Place 40/40 Sellbot/Cashbot).
      Streets not yet in graphs.json (Silly Street, Punchline Place)
      resolve as unresolvable-with-reason until graphed.
- [ ] "No task" → nearest Toon HQ behavior (task pickup itself needs M4
      indoor NPC interaction).

## M4 — Indoor navigation + NPC interaction

Once through a door, the toon must reach the NPC and click through dialogue.
Gates BOTH task turn-in (visit-NPC tasks) and task pickup at Toon HQ, so it
sits between task acquisition and combat. Note that the F1 coordinate panel works inside.

**Handed to the user, cleanly, 2026-07-27; half taken back 2026-07-28.** For a
building whose interior is NOT graphed, this still describes exactly what
happens. A VISIT / Toon HQ task parks the bot INSIDE the building with the
controls off (`TaskExecutor.INSIDE`) and waits for the user to do the indoor
half. The visit is over when the *user* walks back out — one door blackout in,
one out (`building_exit`) — and the run then parks in IDLE and re-surveys the book, so
the picker shows whatever the NPC handed over and the user presses START again.
The bug this replaced treated *entering* as *finishing*: the executor drove a
`DoorRecoveryHandler` back out of the door and acked the moment the toon was
inside, so a Toon HQ task read complete before the NPC had said a word — and the
loop opened the Shticker book over the conversation on the same edge.

**Navigation landed 2026-07-28** (see "Indoors — the bot walks in and out"
above); the dialogue is still the user's, by design for now.

- [x] Interior navigation for a door whose interior is NAMED (the playground's
      Gag Shop and Toon HQ): the bot loads a walk-to-the-NPC mission on the
      interior graph once it is through the door.
- [x] Interior navigation for **NPC buildings**, where a door cannot name its
      interior because a street's buildings share a handful of layouts
      (`indoor0/1/2`) rather than having one graph each. Each layout records an
      `expected-spawn` and the toon's first pose — taken after the camera change
      and before it moves — picks the nearest, refusing rather than guessing
      when two are within 2 units of each other.
- [x] The indoor camera: tab ×5 on the way in (the default angle reads the F1
      panel badly indoors, and every step after walking in is a coordinate
      read), tab ×3 on the way out.
- [x] `indoor1` was half-graphed — a second door nobody had labelled `npc`.
      Finished 2026-07-29; all three NPC layouts drive.
- [x] Dialogue detection + click-through, and the task-choice selection at HQ
      (2026-07-29 — see "The NPC panel was never actually detected" below).
      The note that used to sit here said indoor navigation got the detection
      "for free" because the NPC panel covers the F1 readout. **That was wrong
      for two of the three screens** and is what the entry below is about.
- [x] Exit the building reliably (door back onto the street/playground):
      `build_exit_mission` drives it, `building_exit` still confirms it.
- [x] "Auto" mode: chain straight into the next task instead of parking for a
      START. Landed 2026-07-29 as `ttbot/mission/auto_pilot.py` and is now what
      a bare `navigate_mission.py` does; see M7 and the `--auto` section above.
      The confidence this item was waiting for is the post-completion book trip
      (`classify_posters` — a finished card is REPLACED by its pale-green
      turn-in, so poster colour answers "done?" before any OCR).

## M5 — Combat module, TTC level

Battle UI is a fixed layout — split the screen into regions so each button and
gag is directly clickable. No user intervention expected beyond reference
screenshots. Same coverage caveat as M3 (Realms graphics are identical to
TTR per user 2026-07-24; the risk is states the references never showed —
non-green health lights, target-selection UI, reward screen).

- [x] Battle UI detection (entry/exit, gag menu state) — ttbot/combat/combat_vision.py,
      BattleState from red-panel anchoring + Impress BT template reading.
- [x] Screen-region map for buttons/gags: ttbot/combat/combat_actions.py (fraction-based
      clicks) + the CombatPolicy plug-in contract in ttbot/combat/combat_policy.py.
- [x] Simple TTC-level strategy on top of the API (SimpleTTCPolicy) +
      ttbot/combat/combat_controller.py turn loop. See COMBAT.md TODOs — top gap: the
      target-selection UI has no reference capture; click_cog_target is an
      unverified stub until one exists.
- [x] Laff/gag restock triggers. **Both halves of the "Not done" note below
      landed later and this checkbox was never moved.** The mid-run gag check
      is FM-49 (2026-08-03): `maybe_start_midrun_restock` applies the same
      sufficiency rule on plain driving ticks and answers it with the same
      detour, resuming the task with its tally preserved. "Chill until laff
      restores" is `ttbot/recovery/laff_recovery.py` (FM-34, 2026-07-29):
      LOW_LAFF stands still and heals in the playground rather than teleporting
      to it, which is what it used to do and what LOOPED. And the trip is no
      longer user-assisted — `indoor_visit` drives the indoor half and
      `indoor_ui_actions` works the counter (M4). What is still ad hoc is the
      sufficiency RULE itself (`gag_stock.stock_level_for`); the real version
      knows what it is about to fight.
      Partially landed 2026-07-24: overworld laff reader (`ttbot/perception/laff_reader.py`,
      golden-exact on all reference frames) + laff<10 → return to
      playground + controls off (`--laff-floor`).
      Gag restock landed 2026-07-27 as a **user-assisted** loop (the Gag Shop
      is indoors, and indoor navigation is still the user's): START's
      `GAG_SHOP` verdict drives to the shop door, parks, waits for the user to
      come back out, **re-reads the gag page**, and resumes the task only if
      the new stock passes the sufficiency rule — still short sends it back to
      waiting. `preflight.RestockTrip` owns the phases; DASHBOARD.md has the
      table. Two bugs fixed with it: the exit watcher used to be fed from the
      moment START was pressed, so the tunnel back into the playground
      "confirmed" an exit from a shop nobody had entered and the detour was
      abandoned mid-drive; and the DONE-edge progress probe opened the book at
      the shop door, which blacked the panel and tripped the same false exit.
      Not done: a mid-run gag check (stock is only tested at START and after a
      restock, so a hunt that burns its gags fights on regardless) and
      "chill until laff restores".
      **Fixed 2026-07-27 (second live report: "the dashboard detects low gags
      but does not take the toon to the gag shop").** The verdict was right and
      the trip was planned; three things downstream broke it, all in the wiring
      rather than in `RestockTrip`:
      1. **The executor drove the task anyway.** The detour left the task queued
         on `runner.current_task`, so `TaskExecutor.pre_update` resolved it on
         the very next tick and loaded the TASK's mission over the shop mission.
         START looked like it had ignored the low gags entirely. Fixed with
         `TaskExecutor.hold()` / `release()`.
      2. **The exit was never watched for.** The loop chained the arrival and
         the watcher as `if DONE ... elif trip.update(...)`, and DONE is
         terminal — the runner reports it on *every* parked tick, so the `elif`
         swallowed all of them.
      3. **Walking through the shop door ended the run.** With the executor
         dormant, the loop's terminal-state break fired on the trip's DONE
         ("Mission complete.") and the process exited.
      Also fixed: the watcher now counts door **blackouts** rather than
      coordinate dropouts (shop interiors have their own readable coordinate
      frame, so the old rule confirmed the exit seconds after walking *in*), a
      failed drive to the shop parks instead of killing the loop, and a
      successful re-read refreshes the dashboard's Gags row. The per-tick
      decision is now pure (`preflight.restock_tick`) and unit-tested — the
      wiring, not the state machine, is where this feature keeps breaking.
      4. **And then the re-read deadlocked** (third report, same day). Confirming
         the exit on a stable coordinate LOCK cannot work at a door: after a zone
         change the F1 panel only comes back once the runner's wiggle-forward
         recovery runs, and that recovery never runs while the bot is parked
         waiting — so the bot waited for a fix that could not arrive until it
         stopped waiting. The exit is now confirmed on the blackout ending, full
         stop; the gag read needs no coordinates, and the resumed mission
         re-locks by driving. The watcher moved to `ttbot/indoor/building_exit.py` with no
         coordinate input at all, so the mistake is not expressible any more.
      Also landed: `ThrowSquirtPolicy` (level-matched throw→squirt for one
      cog, RUN out of 2+) and the full run-away + cog-info-panel flows —
      the whole battle stack recalibrated on accurate TTR captures
      (2026-07-24; Realms battle layout turned out to differ).
- [ ] Live-capture coverage pass on the COMBAT.md TODO list (geometry is
      trusted; missing are states absent from the reference set:
      target-selection UI, non-green health lights, reward screen).
      Partially done 2026-07-27: **non-green health bars are confirmed and the
      plate reader now handles them** — and that gap turned out to be the
      single biggest battle bug, not a cosmetic one (the bot read an empty cog
      roster from round 2 of every fight; see the 2026-07-27 live log and
      COMBAT.md TODO 2). Reward screen also captured live 2026-07-26. Still
      missing: **target-selection UI** (the blocker for fighting 2+ cogs, and
      therefore for not running away from the common street case), sad state,
      lure/trap markers.

## The X coordinate lost its minus sign (2026-07-29, offline, from HANDOVER_COORD_SIGN.md)

Four live reproductions across three runs: the panel prints `(-58.336`, the
bot records `+58.336`, and the mirrored pose inverts steering, fails every
plan, and loops `--auto` through the reset chain — with dead reckoning
*bridging* the flip rather than catching it. Root cause was one rasterisation
away from invisible: the X row's minus (the only one drawn beside the opening
`(`) renders 5x3 px as often as 5x2, and the old minus heuristic demanded
aspect >= 1.8 — 5/3 = 1.67, so 933 of 1 061 negative-X rows in that
afternoon's recordings read positive. The sign window is now classified
(minus-bar / `(` / anything-else-abstains), an empty window is cross-examined
for a border-clipped minus before it may mean "positive", and an
unclassifiable sign rejects the row through the same placeholder path as a
weak glyph so the x/y/z/h keying cannot shift. Adjacent-frame sign flips over
~22 000 recorded frames: 28+ → 0. FAILURE_MODES.md **FM-42** has the full
story; fixtures in `tests/test_coordinate_detector.py::SignFlipFixtureTests`.

## The book reset clicked the Options phone (2026-08-01, offline, from `20260731-183120`)

A battle forming around the toon freezes the F1 panel while leaving it
readable, so the battle detector (which requires coordinates *lost*) never
fires, the stall watchdog does, and the RESET's open-book click lands on the
Options phone — which slides into the book's corner slot whenever the game
will not serve the book — opening the Settings page (FM-15's "click opens
Settings" ending, finally caught on film). `book_reset` now template-matches
the corner before clicking it (`detect_options_icon`: phone-in-corner
0.96–1.00 vs ≤ 0.53 for every book corner over a ~16 000-frame sweep) and
waits instead of clicking, and `BookResetHandler` holds the machine while
`snapshot.battle` is up, since battle entry never preempts RESET. Every
give-up route escalates to a clean park. FAILURE_MODES.md **FM-43**;
`tests/test_book_reset.py::TestOptionsIconGuard`. Not yet validated live.

## The corner gate went positive + Settings gets dismissed (2026-08-02, offline)

FM-43's guard could only refuse the one impostor it knew, and the unmasked
matcher then failed the other way live: a real book icon on estate grass
scored 0.35 (`reference_ui/bot_failed_read_shticker.png`) — below a no-icon
transition card — so the reset couldn't tell "book there" from "book hidden"
at all. Three changes in `ttbot/recovery/book_reset.py`, all measured (BOOK_RESET.md):
`corner_serves_book` clicks the corner only once the book icon POSITIVELY
masked-matches there (closed or hover/rollover state, from the two new
`shticker_*.png` captures; real icons 0.926–1.0 over bark / grass / indoor /
occluded backdrops vs 0.882 worst fake, threshold 0.90); an unconfirmed
corner HOLDS the tick-path reset indefinitely (the icon is hidden exactly
while a battle/transition/reward another detector owns is happening —
patience, not a timer, is what resolves it); and the Settings panel a
confused run leaves covering the screen (FM-43's aftermath, four live
occurrences found in the recordings sweep) is detected by its blue close X
(0.9976–1.0 vs 0.607 worst fake, threshold 0.80) and DISMISSED by clicking
the X, in both `open_book` and the machine's new SETTINGS stage.
`tests/test_book_reset.py::TestBookIconGate` / `TestSettingsPageGuard`. Not yet
validated live.

## M6 — Cog nametag classification improvement (may need user help)

The YOLO detector is reliable; classification of which cog is not. Needed for
find-and-defeat tasks.

- [x] Evaluate current template classifier's real accuracy on recordings.
      Done 2026-07-24 (`tools/evaluate_nametag_classifier.py`, findings in
      NAMETAG_YOLO.md): NAME is trustworthy — 99.2% on labeled crops with
      zero misclassifications; in-the-wild failures are abstentions (69%
      of real detections). LEVEL digits sit at the template-matching noise
      floor (~9× weaker margin than names) — exactly where the user
      suspected. Review sheets for hand-labeling in local `eval_out/`.
- [x] Make classification VISIBLE so its real-world failure rate can be
      watched instead of inferred. Done 2026-07-27: `ttbot/perception/cog_identity_log.py` +
      the dashboard's COG LOG column (DASHBOARD.md "The cog log"). Every
      detection is now classified on a bounded budget — names go on the
      thumbnail boxes and the last 5 cogs into the right-hand panel with
      score/margin/read count, abstentions included and levels flagged `?`.
      Identities also land in `telemetry.jsonl` (additive `name`/`level` on
      the threat rows), so a recorded run can be scored offline against what
      the user saw. **This is the input to the improvement work below**: the
      abstention rate on a live street is now observable per cog.
- [ ] Improve (better templates, a trained classifier head, or both);
      ask the user for targeted captures if needed.

## M7 — Full loop

- [x] Wire everything into the autonomous loop — `--auto` / `ttbot/mission/auto_pilot.py`,
      2026-07-29 (offline; see the section above). Task -> next task -> Toon HQ
      for another when the list runs dry, with no human at the buttons.
- [ ] Long-run stability: multi-task sessions with recovery. ← **CURRENT**
      No longer the untried test this item described: `--auto` has run
      unattended for hours, and the work since has been about what ENDS a
      night rather than what starts one. Unattended runs go through
      `tools/run_bot_supervised.py`, not `navigate_mission.py` — the thing that
      ends a session is usually the CLIENT (the AFK kick, a disconnect modal, a
      crash-to-launcher, or a client still drawing a world it has stopped
      serving, FM-75). Autonomously completed so far: a DELIVER, a 4x Pencil
      Pusher hunt, an HQ turn-in, and TTC fishing.
      What is measured and what is not: FM-75's 3.98-hour freeze says sessions
      DO run for hours; nothing yet reports tasks-completed-per-hour across a
      supervised night, which is the number this milestone actually wants.
      Watch the console for `auto:` lines — each lap should read
      survey/re-read -> start -> the task's own log -> finished, and a
      stand-down prints its reason and leaves the buttons live, so a session
      that ends parked is diagnosable from the panel message alone.
      Known stand-down that is a DECISION, not a bug: the bot can run out of
      runnable tasks (CLAUDE.md §0a).

## M8 - Closing the agentic debugging loop (2026-08-04, offline)

The development loop's bottleneck was never the fix - it was evidence
(recording is opt-in at ~600 MB/min, so incidents happened unrecorded) and
narrative (the causal story lived in console prints, not in telemetry).
Three pieces landed together, all offline, full suite green:

- [x] **events.jsonl** - structured, line-buffered (tailable) event stream
      beside telemetry: fsm_transition / handler_outcome / reset /
      battle_start / battle_end / mission / executor / auto / refusal
      (burst-coalesced) / pin / user_mark, same t_ms clock as telemetry.
      Emit points wired at the runner and loop seams only - pure modules
      stay pure; the unobservable refusals (per-row coordinate abstentions,
      LowLaffDetector reads, combat_vision mid-fight abstentions, ...) are
      listed in RECORDING.md as future work.
- [x] **Flight recorder, ON BY DEFAULT for navigate_mission** - telemetry +
      events always; frames JPEG-ring-buffered (~15 s) with 1 fps keyframes
      (~270 MB/hour vs full mode's 550-700 MB/MINUTE) and pin() flushing
      +/-10 s of full-rate frames on every anomaly, recovery entry, battle
      start, mission failure and park. Pin budget 180 s/run so a wedged hour
      cannot fill the disk. --no-flight-record opts out; --record supersedes.
- [x] **tools/watch_incident.py** (WATCHING.md) - the consumer: --list prints a
      numbered incident timeline (from events, or synthesized from telemetry
      on old recordings); --incident N renders <=3 annotated filmstrip
      sheets + summary.md, sized so an AI agent understands an incident in
      ~3 file reads. Verified end-to-end on a synthetic flight run and on
      real recording 20260802-223651.
- [x] **Live validation** (2026-08-04, three `--auto` sessions). The loop
      closed on its first outing: the recorder produced the evidence, the
      evidence produced a measurement, and the measurement closed **FM-16**,
      open since 2026-07-27 for want of exactly this capture.
      - **Overhead: not visible.** 29.1-29.7 fps against the 30 cap with the
        recorder on (`bot 5.2-14.8 ms`, worst tick 27-116 ms), i.e. within
        the noise of the cv dashboard's own 11-12 ms. The one 22.2 fps line
        is the first sample of a run, paddle warm-up included.
      - **Disk: 33 MB of JPEG over 73 s** (489 frames, mean 66 KB) - and
        that is ~4.6 fps averaged, not the 1 fps keyframe design, because
        four separate pin bursts covered half the run. A run that pins
        rarely will be far cheaper; a run in trouble costs ~27 MB/min.
      - **The pin windows did contain the interesting seconds** - inside a
        burst the median frame gap is **94 ms** and every failure/reset had
        footage either side. Two caveats, both worth fixing:
        **(a)** the burst delivers ~10.6 fps, not the nominal 15, and the
        `pin` event's own `frames` count (679) overstates what reached disk
        (275 in the window) by 2.5x - an agent sizing a montage off that
        field will expect footage that is not there;
        **(b)** a **killed** run loses its in-flight `pin` events and its
        `recorder_stop` summary entirely, because both are written when the
        burst/run ENDS. Run 20260804-180412 has two dense bursts on disk
        (55-65 s, 66-74 s, 184 frames) that no `pin` event names, so
        `--list` shows one incident where there were two, and there is no
        exit summary to read overhead off. Flush pending bursts on SIGTERM.
- [x] **Second live session (2026-08-04, the fishing loop).** Three `--auto`
      runs driven by Claude end to end — start the bot, tail `events.jsonl`,
      react to the incident, `watch_incident` the pixels, measure, fix,
      re-run. It found **three** bugs in a bit over an hour, and the third is
      the one that matters most about the method: the FM-52 fix *looked* like
      it had failed (the same COORDS_LOST cascade came back), and it was the
      MEASUREMENT — `detect_sell_dialogue` firing on 0 of 376 frames where it
      had fired on 283 of 338 the run before — that said "different cause",
      not a second look at the code. FM-51 / FM-52 / FM-53.
      - **Overhead: 0.28 ms/tick**, 24.6-27.4 fps against the 30 cap
        (`bot 8.8-13.7 ms`, dashboard 11.5-12.4). Same "invisible" verdict as
        the first session.
      - **Disk, with no pins at all: 5.3 MB/min** — 268 frames over 295 s,
        **0.91 fps**, i.e. the 1 fps keyframe design rate exactly. That is the
        other end of the first session's 27 MB/min and it brackets the cost:
        a healthy run is ~5 MB/min, a run in trouble ~5x that.
      - **The ±10 s pin windows did contain the interesting seconds**, again:
        every incident diagnosed here was diagnosed off pinned footage, and
        the FM-53 sheet caught the modal appearing 3.9 s before the walk began.
      - **A CRASH pinned nothing** — the run that died on FM-51 exited
        `0 pinned, 0 pins`, so its fatal second had only 1 fps keyframes.
        Every other give-up pins; this was the gap. `navigate_mission`'s crash
        handler now calls `pin_moment(post_s=0)` before `close()`, which
        finalizes a live pin while the event stream is still open.
      - Caveat (b) from the first session **reconfirmed and still open**: a
        killed run loses its `recorder_stop` summary, so two of these three
        runs have no exit line to read overhead from.
      - The session ran to **eight** live runs and **five** failure modes,
        FM-51 through FM-55. Two things about the method are worth keeping:
        the measurement caught the agent being wrong **twice** (a predicted
        "0 false positives" that was really 2015 of 74 465, and a "the arrival
        radius is too loose" theory that the poses falsified — the failing
        toon was *closer* to the node than the fishing one), and the user's
        two interventions (a toon on the dock; the bot must never be unaware
        it is at home) each named a root cause the evidence supported but the
        agent had filed as noise.
- [ ] tools/replay_recording.py --view/--rerun cannot consume flight recordings
      (they assume a frame per tick); watch_incident is the reader for
      those. Extend --rerun to keyframe+pin windows if tuning ever needs it.
- [ ] **`--coord-detector v2` — offline-complete 2026-08-06, ONE watched live
      run outstanding** (FM-76 / FM-77, docs/COORDINATE_DETECTOR.md). The
      user's report — "coordinates lost while I can clearly see them in the
      dashboard, along with their detection outlines" — turned out to be two
      bugs in the F1 reader, both invisible by construction: a legible row
      REFUSED on a 0.008 glyph margin (the shipped matcher cannot tell 0 from 6
      from 9), and a row DROPPED for a decimal point one pixel out of aspect,
      which shifts every row below it up a key and publishes `x = y`.
      - Offline, against `eval/coordinate_ground_truth.json` (53 recorded
        frames, 206 rows, hand-read off the run's own ROI): **157 correct /
        24 wrong -> 203 / 1**. Over 2 500 random recorded frames, frames that
        deliver x AND y AND h: **67.8% -> 78.1%**.
      - Both are behind one flag and OFF by default; `tools/ab_coordinate_detector.py`
        is the harness (`truth` / `replay` / `calibrate` / `--isolate`).
      - What a recording cannot answer, and what the live run is for: the
        **+0.8 ms on the loop thread** (this is the thread that lost 6 fps to a
        20 ms key dwell), and the **one-off bank build for a camera angle no
        recording contains**, which offline replay has always already
        amortised. Run one task `--coord-detector v2 --record` and compare
        `rows_refused` against a `shipped` run of the same leg.
