# FISHING.md — the fishing task, end to end

*Landed offline 2026-08-03. **First live session 2026-08-04** — it fished, and
the last section records which of its unknowns that settled and which it did
not.*

**2026-08-08 — it fishes on the DEFAULT (posted, background) input backend,
and the gate that said it could not is gone.** A whole lap ran with the
foreground held by another window: 17 casts, 3 catches, walk to the fisherman,
Sell All, ack (`recordings/20260808-220504-flight`). Fishing had been refused
under posted input since 2026-08-06 on a measurement that was real and a
conclusion that was wrong — `detect_cast_button` was returning the toon's SHOE,
so both backends were being compared while dragging from 60 px below the Cast
button, and the foreground "control" failed identically when it was finally
re-run. **FM-88** has the whole story and the numbers; the two reader fixes it
turns on are `CAST_SEARCH_FRAC` (the disc is drawn on the screen, not on the
toon) and the saturation ladder `CAST_STRICT_SAT` / `CAST_GOLD_HUE` — the
latter being a FOURTH disc state, gold, which is what the button looks like for
the whole time a line is in the water. `tools/ab_cast_button.py` scores the
reader over every recorded dock frame; run it after touching any of them.

**Live, 2026-08-04** (`recordings/20260804-185951-flight`): the bot drove to
the TTC pond, cast **50** times, caught **17 fish**, dismissed every catch
card, ran the jellybean jar to 0, took the exit X on its own and walked to the
fisherman. Two bugs came out of it, neither in the session machine: **FM-51**
(a taller F1 panel on the dock overflowed the dashboard's coordinate preview
and killed the process three ticks into the first cast) and **FM-52** (the
fisherman's sell panel opens on PROXIMITY, mid-leg, and covers the coordinate
readout — so the leg walking to it could never arrive and the trip deadlocked
one click short of selling). Both are fixed; FAILURE_MODES.md has the
measurements.

A ToonTask can ask for an item that no cog carries: **"Recover 4 Goldfish
by: Fishing"**. The card is headed RECOVER and laid out exactly like a cog
recover, which is why `task_reader` reads the `by:` label at all — an
unrecognised one makes it a cog recover whose source snapped onto nothing,
i.e. a generic hunt that farms a street for an item no cog drops (FM-28).
Until now that reading bought a **refusal**. It now buys a route.

The trip is a loop with two stops:

```
  playground graph
       │
       ├── walk to `fishing_dock*`  ──►  FISHING   cast, dismiss catch cards,
       │        (stand on it)                      exit when the bucket is full
       │                                           or the jellybeans run out
       ├── walk to `fisherman`      ──►  SELLING   click Sell All (empties the
       │                                           bucket AND refills the beans)
       └── open the book            ──►  VERIFY    still listed? → back to the dock
                                                   gone?         → ack
```

Nothing about that shape is new. It is the indoor half of a building visit
(CLAUDE.md "Indoors") one storey down: a pure state machine that emits actions,
a caller that performs them, missions built on demand for the walks in between,
and the book as the only thing allowed to say a countless hunt is over.

---

## The pieces

| File | What it owns |
|---|---|
| `ttbot/fishing/fishing_vision.py` | reading the dock: the Cast button, fish shadows, `N/20`, the jar, the catch card, the sell panel, the exit X. **Not this document's** — see its own docstring. |
| `ttbot/fishing/fishing_aim.py` | `drag_for_target(cast_center, target) -> (press, release)`. Also not this document's. |
| `ttbot/fishing/fishing_session.py` | **pure.** `FishingSession` (the dock) + `SellStop` (the fisherman). Injected clock, duck-typed readings, actions out. Stdlib only at import. |
| `ttbot/fishing/fishing_actions.py` | the mouse. `FishingActions.cast_drag` / `click_point` / `park_pointer`, and `FishingUiSession` (throttled read + action relay) for the live loop. |
| `ttbot/tasks/task_reader.py` | a `by: Fishing` card is now `supported=True`. Every other activity still refuses. |
| `ttbot/tasks/task_resolver.py` | `RECOVER_ACTIVITY` + Fishing → a `DOCK` destination (`dock_node`, `fisherman_node`). |
| `ttbot/mission/task_missions.py` | the legs: `build_task_mission` (DOCK), `build_dock_mission`, `build_fisherman_mission`. |
| `ttbot/tasks/task_executor.py` | the `FISHING` and `SELLING` phases, and the loop back to the dock. |
| `ttbot/mission/navigate_mission.py` | builds the vision/actions lazily and performs the relayed actions (it owns the mouse). `--fishing-live`. |

### State and action tables

`FishingSession` (the dock):

| Phase | Leaves it when | Action raised |
|---|---|---|
| `WAIT_UI` | `ui_present` **and** a Cast button is located | — (`ESCALATE` at `ui_timeout_s`, 15 s) |
| `FISHING` | the bucket fills, the jar empties, `request_stop()`, or the UI stays away for `ui_absent_grace_s` (2.5 s) | `CAST`, `CLICK`(catch card), `CLICK`(exit X) |
| `EXITING` | `ui_present` stays **False** for `exit_confirm_s` (0.8 s) | `CLICK`(exit X), retried under `max_exit_clicks` |
| `FINISHED` | — | `DONE`, or `WAIT` forever if it gave up |

UI **absence is debounced**, and asymmetrically: the Cast disc renders GREEN
while the mouse holds it (measured on `arrow0-2.png` — `detect_cast_button`
refuses the green state on purpose, the whole scene is green), so a frame
caught on the tail of the bot's own drag, or while the lure is in flight (a
state no offline capture shows), reads `ui_present=False`. While `FISHING`
that is a surprise and gets the long look (`ui_absent_grace_s`) before the
session walks a part-filled bucket off to the fisherman over it; while
`EXITING` absence is exactly what the X-click ordered and only needs to
outlive a single odd frame (`exit_confirm_s`). A present frame in between
resets the streak entirely.

`SellStop` (the fisherman): `ARRIVING` → `SELLING` → `SOLD`, raising
`CLICK`(Sell All) and then `DONE` once the panel has been **absent** for
`settle_s`.

Actions are `WAIT` / `FISH_CAST` / `FISH_CLICK` / `DONE` / `ESCALATE`. The two
mouse ones are namespaced `FISH_*` on purpose: `navigate_mission.main` routes a
relayed action to the fishing session or the NPC session with a membership test
against `fishing_session.UI_ACTIONS`, so the vocabularies must not collide.

Side data rides on the machine (`press_point` / `release_point` / `click_point`
/ `click_label`) rather than in the return value, exactly as `indoor_visit`
carries `click_point` — which is what keeps the action a plain string and the
`ExecutorTick` relay the shape it already was.

---

## The rules, and which existing lesson each one is

**One click per APPEARANCE of a UI, not one per tick.** The catch card stays up
for several ticks after its blue check is clicked; clicking again dismisses the
*next* card, unseen. Armed again only by the card leaving — with one escape:
a card still up `retry_after_s` (2 s) after the click is a click that MISSED,
and without that escape the hard cap is unreachable and a missed click parks
the bot on a dock forever. `npc_interaction`'s rule plus the hang it does not
have to worry about.

**`reading=None` means "I did not look", never "nothing there".** The scan is
throttled (`FishingUiSession`, 0.3 s), so most ticks carry no reading. A `None`
tick touches *nothing*: no clock is read against it, no state moves, and above
all it is not evidence that the fishing UI has gone away — which is the reading
that ends a bucket. Same rule, same reason, as `npc_interaction`.

**Exit conditions are checked BETWEEN casts, never mid-card.** The catch card is
handled first and its branch returns, so the bucket count the exit test reads is
never one the game is halfway through incrementing. Three things end a bucket:
`n >= m`, the jar cannot afford a cast (`CAST_COST` = 1), or `request_stop()`.

**An unreadable counter keeps its LAST KNOWN value — and the beans get a
fallback.** `bucket`/`jar` come back `None` when the digits did not parse, and
reading that as zero would exit on the first blurry frame (`laff_reader` and
`gag_reader` publish abstentions for the same reason). But *keeping* a jar
count forever funds infinite casts, so every cast also decrements a local
counter: effective beans = `last read − casts since that read`. Conservative
deliberately — stopping one cast early costs a cast; never stopping costs the
session.

**No bite in ~10 s is a re-cast, not a recovery.** Dragging the Cast button
while a line is out reels in *and* re-casts in one gesture, so the same action
covers both, and it re-aims at whatever is in the water now.

**An empty pond still gets a cast.** Fish wander in, and a line already out is
what catches the one that swims past. The default target is
`DEFAULT_LOB_PIXELS` (245) straight up-screen from the Cast button — measured
off `reference_ui/fishing/ui.png` (800x600), where the button sits at (400, 445)
and open water spans roughly y 60..380. Anchoring on the button rather than a
frame fraction is what makes it independent of the capture size.

**The pointer is parked after every click AND every drag release** (FM-46,
`PARK_POINT_FRAC` bottom-left). The stake is higher here than on a dialogue
arrow: the pointer released on the Cast button sits *on the Cast button*, which
is the one landmark every reading needs and the anchor every later cast is
aimed from.

**Every give-up says why, once.** A UI that never appears, an exit click that
never takes, a dock that offers no Cast button for 30 s, a sell panel that never
opens — each raises `ESCALATE` with a sentence, and the executor answers with
`MissionRunner.request_reset`, the same book return-to-playground reset the
indoor pipeline escalates into (`max_resets`). A give-up **latches**: it is
raised exactly once and every later tick is a plain `WAIT`, so it can never
decay into the `DONE` that would walk the toon off to sell an empty bucket.

**A cast costs one jellybean.** Measured, not assumed: `ui.png` reads jar 50 /
bucket 0-20 and `arrow1.png` one cast later reads 49 / 1-20.

---

## Where the pond lives: the graph, then the extracted world

**2026-08-08.** There are now two sources and the graph answers first. The DNA
names every pond in the game — four to eight `fishing_spot*` boards and one
`npc_fisherman_origin_0` in all six playgrounds — so
`tools/extract_world.extract_fishing` writes them into
`data/world/<key>.json` and `task_resolver._fishing_nodes` falls back to them
when the graph has no label. A playground with an extracted world now fishes
with nothing hand-graphed.

| playground | boards | fisherman | who he is |
| --- | --- | --- | --- |
| Toontown Central | 4 `fishing_spot` | (−68.0, −2.0) | Fisherman Freddy |
| Donald's Dock | 4 + 4 `_extra` | (−12.5, 178.0) | Furball |
| Daisy Gardens | 4 | (67.1, 10.9) | Flora |
| Minnie's Melodyland | 4 + 3 `_extra` | (−58.2, −59.2) | Fanny |
| The Brrrgh | 4 `_BR` + 3 `_extra_BR` | (−120.5, −35.0) | Frizzy |
| Donald's Dreamland | 4 `_DL` + 3 `_extra_DL` | (150.2, 33.7) | Freud |

Three things about that fallback are load-bearing.

**The prop's own origin IS the fished-from pose, and needed no derivation.**
Toontown Central's hand-graphed `fishing-pod-1` sits at (−77.5, 47.0), its
`fishing_spot` prop at (−77.52, 46.98), and FM-54 records a live run fishing
from exactly (−77.52, 46.98) for 948 and then 7761 consecutive ticks. 0.02
units, so `STAND_ARRIVAL_RADIUS` 1.25 means the same thing against either
table. **Do not loosen it to make a new pond "work"** — the radius is a disc
and only part of this one is boards.

**The graph wins PER END, and it is not a tie-break.** A door's graph node and
its extracted approach are two descriptions of one doorway, so the extraction
is an improvement there; a pond has four to eight *different boards*, and the
graph labelled whichever one somebody stood on. Taking the extraction's
first-by-position instead would silently move the one pond that has been fished
live. So a `ResolvedDestination` carries a `dock_node` **or** a `dock_point`,
never both, and Toontown Central is driven byte-for-byte as it was.

**`npc_fisherman_origin_0` exactly**, never a prefix: Donald's Dock also ships
`npc_fisherman_april_toons_origin`, a seasonal event NPC. He is a `DCS` prop —
an empty transform node with no code of its own — so `ttr_dna.parse_scene` had
to start carrying prop NAMES for him to be findable at all.

Board order is the extractor's, sorted by **position**, because a DNA prop has
no label to sort on. Which board does not matter; that it is the same board
every run does.

A dock is now a hazard **and** a target. `navigate_mission._hazard_points_for`
already whitelisted a hazard the leg was going to, and that keeps working
against a point goal for free — the goal IS the hazard's centre, so the
distance test is 0.

### The graph convention (still the first answer)

All graph data, so graphing a pond enables fishing there with no code change —
the same property interiors have. Two labelled nodes in a **playground** graph:

| Label | Type | Why |
|---|---|---|
| `fishing_dock` (anything starting `fishing`) | `waypoint` | The board to stand on. The fishing UI appears by itself once the toon is on it. Several boards is normal — number them (`fishing_dock2`, …) and the first by label is taken; any board fishes the same pond, so all that matters is that it is the **same** board every run. |
| `fisherman` | `waypoint` | Where the toon stands to open the sell panel. |

The prefix is the bare word `fishing` rather than a spelling of "dock" because a
label is a human's typing: the shipped TTC pond is graphed **`fishing-pod-1`**,
and a hyphen should not cost a graph migration. `fisherman` is not swept up by
it — it starts "fisher".

Both are `waypoint`, not `door`: nothing teleports, and `GraphPlanner` strips
doors before checking a graph has a routable backbone.

**Arrival is `task_missions.STAND_ARRIVAL_RADIUS` (2.5 units), not the street
default of 7.0.** Both are "stand exactly HERE" targets — the UI only appears
with the toon on the boards, the panel only opens with it up against the NPC —
so 7.0 would park the toon near both and get neither. Unmeasured against the
real nodes; it borrows the interior number, which is calibrated for exactly this
shape of target.

A playground missing either label **and with no extracted pond either** refuses
by name, and the message now says which of the two tables was consulted —
"graph it in Graph Studio" is the wrong instruction for a zone that only wants
extracting:

```
ttc has no node labelled 'fishing_dock' (the casting spot; anything starting
'fishing') or 'fisherman' (who buys the bucket) and data/world/ttc.json has no
pond either - graph the pond in Graph Studio, or extract the zone, to enable
fishing
```

That is the honest failure. Guessing a node near the water walks the toon into
the pond and never casts.

**Which playground**: the toon's own if it has both ends, else Toontown
Central. A fishing card names no place — every playground has a pond and the
game does not care which one the fish come out of — so the only real question is
which pond the bot can reach.

**Which is still only Toontown Central**, and the extracted ponds do not change
that: the candidate list is `PLAYGROUND_GRAPH_NAMES & available_graphs`, a leg
needs a `graphs.json` entry to plan in, and there is no inter-playground router
(docs/CROSS_TOONTOWN.md). The five other ponds are data waiting for transport —
which is the point of extracting them now rather than then.

---

## The loop, and what bounds it

A fishing plan is `count_known=False`, the same flag a RECOVER cog hunt carries
and for the same reason: what drops is random, so the bot's own count is not
evidence and only the ToonTasks page may end the task. The card *does* print
"N of M", and if the book's progress bar reads, `VERIFY` uses it exactly as a
cog hunt does; if it does not, `ProgressReading.pending` answers the coarser
question (a finished task is not ticked, it is **replaced** by its turn-in card,
so the card being gone is the completion).

One deliberate change fell out of this: **a "not done yet" reading no longer
spends a verify round for a countless hunt.** It is the expected answer on every
lap rather than a disagreement — the bot's own tally never claimed otherwise, it
came to *ask* — and spending a round on it parks a perfectly healthy fishing run
six buckets in. RECOVER cog hunts are unaffected in practice (their cards print
no bar, so they already went down the free `pending` path).

What bounds the loop instead is `max_fishing_rounds` (12 buckets), exactly the
shape `preflight.RestockTrip.max_rounds` exists for. Past it the run parks with
the count in the reason, because a pond that never yields the item is something
a human has to look at — the wrong pond, the wrong fish, a mis-parsed card — not
something more laps will fix. A lap already spent **survives a reset**, or the
budget is not a bound.

---

## Testing it without the game

**Offline.** `tests/test_fishing_session.py` drives both machines off scripted
readings (29 tests, no cv2); `tests/test_fishing_pipeline.py` covers the wiring —
resolver against a synthetic `graphs.json` in a temp file, the legs, the
executor's two phases, and the click layer through injected mouse functions
(33 tests).

```powershell
.\venv\Scripts\python.exe -m unittest test_fishing_session test_fishing_pipeline
```

**Injecting a task.** `scenarios/inject_fishing_task.json` mirrors the real card in
`reference_ui/tasks_book/toontasks_1_recover_by_fishing.png`:

```powershell
.\venv\Scripts\python.exe navigate_mission.py --idle --inject-task scenarios/inject_fishing_task.json
```

Then the two-stage confirm from DASHBOARD.md: the injected task joins the
picker as a `json` option, INIT surveys, START drives. `--no-fishing-live` logs
every gesture instead of making it, which is how to watch the aim and the drag
geometry without spending a jellybean.

Note the injection file is consumed on ack (renamed `.consumed`), so re-running
means dropping it back.

**AN INJECTED TASK CANNOT TEST COMPLETION, AND IT FAILS TOWARDS "DONE"**
(user, 2026-08-04). Completion for a countless hunt comes from reading the
task's own card in the ToonTasks page, and an injected task is on no page, so
it auto-acks by **two** separate routes:

* `TaskExecutor._begin_verify` — `ProgressVerifier.can_verify` refuses a task
  the book does not carry, and "nothing to verify against means nothing to
  wait for", so the trip acks WITHOUT entering VERIFY at all. **This is the
  one live runs actually take**: measured 2026-08-04, the ack lands 16 ms
  after the sell click with no book opened.
* `navigate_mission.task_on_page` → `pending is False` — had it reached VERIFY,
  a card absent from a page holding *other* cards reads as "not ticked but
  REPLACED by its turn-in card", i.e. finished.

So a fishing trip under injection sells its first bucket and reports the task
complete having caught whatever it caught. The console now WARNS on both
routes ("acked UNVERIFIED"), because the failure is otherwise silent and it
points the wrong way: a run that reports the loop closing is the one nobody
re-checks.

So injection validates the walk to the dock, the bucket and the sale, and
**nothing at or past VERIFY**. For that the toon needs a genuine fishing
ToonTask picked up in game, run with no `--inject-task`.

The tell is in the INIT log, and it is worth knowing by sight — an injected
option prints

```
raw_lines=[] raw_fields=set() field_confidence={} confidence=1.0
```

against real cards carrying populated `raw_lines` at confidences like 0.597
and 0.960. **An injected task is a task nothing read**, and `confidence=1.0`
is the signature of an assertion, not a reading. Worth checking the `slot`
too: the shipped file claims `slot=1`, which a real card usually occupies.

---

## What only a live run can settle

**Settled by the first live session, 2026-08-04** (numbers below refer to the
list that follows):

- **1, the drag — IT WORKS.** 50 casts, 50 arrows, no gesture read as a click
  in place. The 8-step / 0.4 s walk with holds either side is not disproved as
  *necessary*, but it is proved sufficient, and nothing here needs changing.
- **2, the aim — SETTLED 2026-08-05, and not the way this entry expected.**
  It was never the gain. See "The aim, measured" below.
- **3, the sell panel opens on PROXIMITY** — no click needed to open it, as
  `SellStop` assumed. What the assumption missed is that proximity means it
  opens *before* the leg arrives, and that it covers the F1 readout: **FM-52**.
  The tight arrival radius was the right instinct for the wrong reason.
- **7, the catch card's blue check is the right click.** Every card was
  dismissed by the point the vision layer returned and the bucket counted up
  behind it — a red-X misclick would have shown as fish caught and no bucket.
- **8, the bucket and jar both read while the water moves.** Bucket tracked
  0 → 17 without a wrong number, and the jar-empty exit fired on its own
  (`only 0 jellybean(s) left - a cast costs 1`) rather than on the cast
  counter's fallback.

Still open: **4** (the book on the dock — the run reset from the *fisherman*,
not mid-bucket, so the question is untouched), **5**, **6**, and the aim.

**Settled by the posted-backend session, 2026-08-08** (FM-88):

- **The drag works with the game in the BACKGROUND.** The cast borrows the real
  cursor and the real device for ~0.6 s (`posted_input.drag_move`) and
  everything else in the run stays posted; the game charged a jellybean for the
  first cast, which is the client accepting a gesture, not a log line saying it
  was sent.
- **The disc has FOUR states, not three.** Red (clickable), pale red (the cast
  animation, FM-56), green (the mouse held, refused deliberately) and **gold**
  (a line in the water). The gold one lasts `no_bite_s`, so it is the state the
  bot sees most of, and refusing it walked the toon off the dock after every
  single cast.
- **Pressing the gold disc re-casts**, exactly as `_cast_due`'s docstring
  assumed: 16 of the 17 casts in that lap were re-casts on a line already out,
  at the 10 s cadence, and they cost a bean and caught fish like any other.
- **Not settled, and it costs a reset per lap**: after the fisherman's sale the
  F1 panel is legible on screen and the reader delivers y, z and h but no x for
  15 s, so the walk back to the dock fails for want of a lock. That is the
  big-bubble camera (FM-85), not the fishing stack.

1. **The drag.** The single biggest unknown. `cast_drag` walks the pointer out
   in 8 steps over 0.4 s with 80 ms holds either side, because a client that
   samples the pointer once a frame can read a teleporting `mouseDown`/`mouseUp`
   pair as a click in place — no arrow renders and no lure flies. Whether TTR
   needs that much, less, or a different shape entirely (a pause *before* the
   press?) is unmeasured. Watch for the arrow graphic in
   `reference_ui/fishing/arrow0-2.png` actually appearing.
2. **Where the lure lands relative to the drag — CLOSED 2026-08-05.** See
   "The aim, measured", below. Short version: the map was wrong on both axes
   in opposite directions, `DRAG_GAIN` is a scalar, and a scalar cannot fix
   that — which is why sweeping it across sessions never converged. FM-61.

   `python fishing_aim.py` re-derives and prints the whole table, gain
   included. Note also that `fishing_session._default_aim` calls
   `drag_for_target` with two arguments, so `frame_size` takes the 800x600
   default; `plan_cast` re-derives the frame from the Cast button when the
   button could not be inside the frame it was handed, because otherwise a
   client at another resolution puts the button below the bottom bound and
   *every drag clamps to length zero*.
2b. **Is releasing the drag over the bottom chrome harmless?** It has to be
   allowed: at the corrected gain a cast at the upper pond ends its drag at
   y 550–590, and the old bound of 0.88 (y 528) would have capped every fish
   above mid-pond at a landing of y ~229 — *short along the right bearing*,
   which is exactly what a gain that is too small looks like, so the fix would
   have appeared not to work. `RELEASE_BOUNDS_FRAC` is now the window edge
   (0.98) and the release lands over the bucket plaque by design. Standard
   drag semantics deliver it to the Cast disc that captured the press; that is
   reasoning, not a measurement on this game. `plan_cast().clamped` reports
   any shortening rather than performing it silently — the far bank (y < 66)
   is genuinely past the window's reach and costs ~6 px, under half a fish.
3. **Does the sell panel open on proximity or on a click?** `SellStop` assumes
   proximity — the toon walks up and the panel appears, as every Toontown NPC
   does — which is what the tight arrival radius is for. If it needs a click,
   `SellStop._step` is the one place that changes, and its
   `appear_timeout_s` give-up is what will say so out loud rather than hanging.
4. **Is the Shticker book reachable while the fishing UI is up?** The UI pins
   the toon in place; if it also hides the book icon, `corner_serves_book` will
   wait *indefinitely* by design (FM-43), so an escalation raised on the dock
   would stall rather than reset. The `EXITING` phase is supposed to make that
   moot — the bot clicks the X before anything else needs the book — but a
   watchdog firing mid-bucket does not go through it.
5. **`STAND_ARRIVAL_RADIUS` = 2.5.** Borrowed, not measured. Too loose and the
   fishing UI never appears (`WAIT_UI` escalates and says so); too tight and the
   leg never arrives.
6. **`DEFAULT_LOB_PIXELS` = 245** is calibrated on the 800x600 reference at one
   camera angle. A different angle moves the water.
7. **The catch-card blue check vs the red X beside it.** The card carries both
   (`caught.png`); the vision layer returns the check's point and the session
   trusts it. Clicking the wrong one throws the fish back — silently, and the
   bucket count is the only thing that would ever say so.
8. **Whether the bucket counter and the jar read while the water is moving.**
   Both abstain safely, but a jar that abstains *permanently* falls back to the
   cast counter, which will end a bucket early rather than late.
9. **Settled 2026-08-04 the hard way, and it is now the standing warning about
   `ui_present`.** The Cast disc has a THIRD rendering state — pale, drawn
   while the toon is mid-swing — and since `ui_present` is that one widget, a
   fade outliving the 2.5s absence grace ended two buckets in one run and
   walked the toon off a dock it was still pinned to (FM-56). It is fixed at
   the vision layer, but the shape of it is not: **the session's whole grip on
   "am I still on the dock" is one small landmark's colour**, and the dock is
   a place where modals, cards and animations keep landing on top of small
   landmarks — the same sentence describes FM-52, FM-53 and FM-56. The
   independent witnesses that would make it a vote (the bucket plaque, the
   jar) abstain on recorded frames, so wiring them in cannot be verified
   offline; it wants a live session logging both.

`request_stop()` is implemented and tested but not wired: the executor only
learns the trip is over from the book, which it reads after selling. It exists
because the dock has exactly one clean way off it, and a caller that learns
mid-bucket must be able to take it rather than abandon a UI that pins the toon
in place.

---

## The aim, measured (2026-08-05)

The three questions above — the gain, the linearity, the far bank — were all
asked of a model that could not see its own output. They are answered here in
one go, because a live run CAN see it: the bot commands the release point, and
`fishing_aim.find_lure` reads where the lure came down, off recorded frames,
on 267 of 368 dock frames of the first recording tried. So `(release →
landing)` is directly measurable and the arrow, the centroid and the gain all
drop out of the loop.

Forty such pairs were taken off `recordings/20260805-003040-flight` and are
kept in `reference_ui/fishing/live_casts_20260805.json`. A cast contributes
one pair once two consecutive recorded readings agree to within 6 px — i.e.
once the lure has stopped arcing; caught mid-flight it reads high, and the
recordings' ~1 fps sampling shows the arc plainly (`(604,83) → (612,176) →
(611,179) → (611,179)`).

**The map was wrong, and no gain could have fixed it.**

| model | m | RMS | median |
| --- | --- | --- | --- |
| shipped (arrow fit / 1.9) | (-4.3064, -2.5272) | 52.8 px | 36.8 px |
| best single scalar gain (1.84) | (-4.4468, -2.6100) | 52.2 px | — |
| **live diagonal refit** | **(-3.4525, -2.8373)** | **10.2 px** | **7.3 px** |

x was 20% too long and y 12% too short — `gain_x` 2.37 against `gain_y` 1.69.
A scalar moves both axes together, so no value of it sits near both. That is
the whole reason `--fishing-drag-gain` never converged over 75 live casts, and
it is invisible without an observed landing: a bearing error and a length
error look identical when all you can see is "it missed".

An offset term and a full 2×2 were both fitted and both rejected — 33.1 → 32.0
and → 32.3 RMS for two extra parameters each — on exactly the grounds the
original three-pair fit rejected a 2×2.

`POINTER_TO_LANDING` is now what the bot casts with. `DRAG_TO_LANDING` and
`landing_for_arrow_centroid` are untouched: they are the arrow fit and still
mean it. `DRAG_GAIN` survives as a **trim**, default **1.0**, so
`--fishing-drag-gain` still says "throw further" and now starts from a
measurement. `fishing_aim._fit_live()` re-derives the constant from the JSON
and a test fails if the two drift apart.

**Confirmed live on the next run, against data it was not fitted on:** median
prediction error **8.1 px** over 38 casts (p25 7, p75 46; the tail is stale
lure reads where a previous cast's lure was still in the water, not aim).
Catch rate went **36% → 55%** on the first 20 casts of that run.

### Per-cast, with exact attribution

A `fishing_catch` event is a dismissed catch card, and dismissing one also
reels the line in — so there is never more than one cast in flight and a catch
belongs to the most recent `fishing_cast` before it. That is the attribution
the loose "did the bucket line change" test could not give. Over 214 casts —
six laps across `recordings/20260805-012025-flight` and
`recordings/20260805-015251-flight`:

| | |
| --- | --- |
| overall | **100/214 = 47%** (was 36% over 75 casts) |
| aimed at a fish | 73/137 = **53%** |
| blind lob into open water | 27/77 = 35% |
| casts with no fish on the reading | 77/214 |

**The hit rate does NOT fall with distance, and two separate sessions said it
did.** The first 38 aimed casts read 67% / 58% / 43% near-to-far, which is
exactly the shape a residual non-linearity in the length would make, and is
the same shape the 2026-08-04 session reported off its own 35 casts. Over all
137 it is **56% / 47% / 57%** — flat. Recorded because the small-sample
version is convincing and wrong, and it has now looked convincing twice.

The independent measurement agrees and is the one to trust, because it does
not depend on catching anything: the *prediction* error over the same casts
is flat, median 7.1 / 7.5 / 10.8 px across the three distance bands, with a
correlation against throw distance of **−0.07**. The lure goes where it is
aimed at every range. **Do not chase far casts as a calibration bug.**

What genuinely does vary with distance is the TARGET rather than the aim: a
far fish's shadow is smaller on screen, so the same 8 px covers less of it.
That is geometry, and aiming at the centre is already the best answer.

### What the residual is now, and it is not the map

Half the *aimed* casts land within 30 px of the fish while the map itself is
good to 8 px, so the rest is the fish having MOVED between the reading and the
splash. Measured over 505 associated blob pairs across two recordings, fish
shadows travel a median **9.7 px/s** (p75 32, p90 51). The gesture alone is
press-hold + 8 drag steps + release-hold ≈ 0.56 s, plus flight.

So for the median fish the drift is ~10 px — inside a 37-53 px shadow, not
worth correcting. For the fast quarter it is 30-50 px, which is a clean miss.
That makes **leading the target** the obvious next lever, and it is a build
rather than a constant: `find_fish` returns per-frame blobs with no identity,
so it needs association across readings plus a flight-time estimate.

**It is NOT yet justified, and the obvious way to justify it does not work.**
The direct test — at the frame where the lure settles, how far is the nearest
fish, split by whether the cast caught — comes out confounded, and the
confound is structural: a fish that was caught is no longer in the pond, so
on a successful cast "the nearest fish" is a *different* fish. It duly
measures 64 px median on catches, wider than a shadow, which cannot be a miss
distance. Blind lobs also scored a higher catch rate than aimed casts in that
same slice (7/26 against 8/36), which contradicts the run-level numbers and
says the per-cast catch attribution — the executor's bucket line between two
casts — is too loose to carry the question.

So the honest state is: fish drift is real and bounded, and whether closing it
is worth a tracker is **unmeasured**. What would settle it is per-cast
attribution the bot emits itself — the bucket count read on the tick the catch
card appears, tied to the cast that produced it — which is a small addition to
the `fishing_cast` telemetry and should come before any leading code.

### The other half of a blind cast — and it is the POND, not the reader

35-39% of casts go out with no fish on the reading, and the session lobs into
open water when it has no target (which is right — a line already in the water
catches what swims past). That is the single biggest remaining loss, so it is
worth knowing which half of it is the detector.

No hand labels exist, so the test is continuity: a fish does not teleport, so
an empty frame with the same fish visible in the frames either side is a MISS.
Over 462 dock frames, 180 of them empty, exactly **9 are bracketed dropouts —
5%**. And the shape agrees: empty runs have a median length of 2 frames and a
maximum of 30, with 18 runs of three or more. A flaky detector makes
single-frame gaps; a pond with nothing in it makes long runs.

So `find_fish` recall is not the problem and tuning `FISH_MIN_DEPTH` would buy
almost nothing. The pond is simply empty a third of the time.

The F1 coordinate bubble does punch a hole
in `pond_mask` — it is white paper, so the chrome subtraction removes it — but
measured over 755 dock frames that hole is **2.7% of the visible water**. Real,
and small enough that hiding the bubble is not worth the F1 bookkeeping.

### Every cast is now recorded

`fishing_actions.FishingUiSession` emits a `fishing_cast` event carrying the
drag, the landing the calibration predicts for it, the fish aimed at and every
fish on the reading. None of the above was reconstructible from the console
log; all of it is now a query. `--fishing-drag-gain` is recorded with it, so a
run that detuned the map says so in its own telemetry.
