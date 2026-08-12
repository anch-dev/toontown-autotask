# OPEN — behavioural issues from the DG/DD playground QA sessions, 2026-08-11

Two QA-watched live sessions in one day, combined here:

* **Morning (03:50–04:35, `cross-toontown` worktree)**: injected VISITs at Daisy
  Gardens and Donald's Dock playground targets.
* **Afternoon (14:41–15:10, main)**: a three-VISIT Daisy Gardens street tour
  (`scenarios/inject_dg_tour.json` — Petals / Silly Statues / Snail Mail).

Both under `tools/run_bot_supervised.py`, with the `tools/watch_sheets.py`
sidecar rendering one 6x6 contact sheet per 36 s.

Every storyboard pointer below is a local file:
`recordings\<recording>\watch\live\wNNN.jpg` — one JPEG sheet, 36 frames at ~1 fps,
per-frame captions carry `+seconds`, mission state and the believed pose.
`recordings\` is local-only and never committed; if a `watch\live\` has been
regenerated since, re-render it with
`.\venv\Scripts\python.exe -m tools.watch_sheets recordings\<recording>`.
Bot/supervisor logs referenced are under `runs\supervised\`.

The sessions' recordings, in order:

| recording | runs | what it holds |
|---|---|---|
| `20260811-025025-flight` | run 1 | server outage at session start |
| `20260811-025438-flight` | run 3 | DG Clothing Shop: wedges, interior, clothing-UI deadlock |
| `20260811-030131-flight` | run 4 | DG Toon HQ counter (FM-84), deadlock |
| `20260811-030615-flight` | run 5 | party board catch #1 |
| `20260811-031018-flight` | run 6 | catches #2/#3, reset laps, sleep kick, post-sleep void |
| `20260811-033132-flight` | run 7 | catch #4 (morning session wrapped here) |
| `20260811-134206` | pm run 1 | Petals is a cog building: elevator ride, 4-cog floor, sad |
| `20260811-134511` | pm run 2 | maze push, board catch #5, street sad, bench park (issues 10–13) |
| `20260811-140604` | pm run 3 | seconds only — supervisor's stood-down restart, stopped at wrap-up |

---

## 1. Modal-UI reset deadlock class — a UI that hides the book icon while a RESET is pending holds the run forever

The one defect class behind both DG task failures and most of the lost time.
When the game has an interaction UI up it hides the Shticker book icon; a RESET
that has not yet clicked anything then loops
`RESET: the book icon is not in its corner (no deferral origin -- holding)` /
`Options phone in the book corner (battle forming?): the book cannot be opened yet`
indefinitely. Nothing bounds it:

- the DeferralWatch has nothing to count (the hold has *no deferral origin*);
- the world-freeze watchdog cannot advance on blind ticks, and the UI covers the
  F1 panel, so every tick is blind;
- the supervisor sees a live client drawing a world and does nothing;
- the stall/coords watchdogs are not polled outside DRIVING.

Three instances, three different UIs:

**1a. Clothing try-on UI (never clears on its own — held >10 min, broken by client kill).**
The shopkeeper opens "Choose what you want to buy" (Shirts/Bottoms) when bumped;
the game locks movement; `indoor_ui` has no detector for this screen.
- `recordings\20260811-025438-flight\watch\live\w002.jpg` — +101 s the panel
  opens; +103 s onward the toon is frozen at (-8,55) with the panel up.
- `...\w003.jpg`, `...\w004.jpg` — the full deadlock: DRIVING wiggle → FAILED →
  RESET at +148 s, then every frame identical to the end of the recording
  (`w005`–`w008` are more of the same).
- Log: `runs\supervised\bot-20260811-035433-003.log` — the holding loop.

**1b. Toon HQ counter interaction (never clears — held ~5 min, broken by client kill).**
The game hides the book (interaction pending) while showing *no balloon and no
panel* the reader could act on. See issue 4 for the arrival half.
- `recordings\20260811-030131-flight\watch\live\w001.jpg` — toon pinned at the
  counter, wiggling; RESET blip +43 s.
- `...\w002.jpg` onward — RESET holding, screen static.
- Log: `runs\supervised\bot-20260811-040125-004.log`.

**1c. Public Parties board (the only self-healing one: clears on its own after ~110 s).**
See issue 2 for why it is hit at all. While up, same hold as 1a/1b.
- `recordings\20260811-030615-flight\watch\live\w001.jpg`, `...\w002.jpg` —
  board full-screen, RESET holding, toon (-77,183).
- `recordings\20260811-031018-flight\watch\live\w001.jpg` — same, next run.
- `recordings\20260811-031018-flight\watch\live\w003.jpg` — the self-clear:
  board up to +132 s, book/map page at +133 s, estate detour by +141 s. This is
  the frame pair proving the ~2-minute timeout exists.
- Afternoon corroboration of the timeout (catch #5, issue 2): board up +468 s →
  cleared between +575 and +576 s (~108 s), then book/map page, estate detour,
  resume. `recordings\20260811-134511\watch\live\w013.jpg`–`w016.jpg`. The
  afternoon board also showed the *input* half of the hold: W013 caption — keys
  held 30% of the window, toon moved 0 units. The board steals keyboard focus,
  not just the screen.

## 2. DG → DD is unwalkable unattended: the party-gate trigger sits on the Maple Street tunnel approach

The extracted `maplestreet` tunnel approach in `data/world/daisygardens.json` is
(-75.27, 185.92); the Public Parties gate trigger covers it. Every route to
Donald's Dock drives into the gate 3–4 units short of the tunnel mouth and the
board freezes the leg (`tunnel entry never produced a zone transition` /
`no coordinate lock within 15s`). Four catches at (-77,183), (-79,184),
(-81,186), (~-80,185) across runs 5–7 — deterministic. The macro-loop is:
board (~110 s) → mission FAILED → reset → estate → resume → same route → board;
three laps burn the executor's reset budget, auto re-offers the task, and the
run ends in the sleep kick (issue 3).
- Catch #1: `recordings\20260811-030615-flight\watch\live\w001.jpg`
- Catch #2: `recordings\20260811-031018-flight\watch\live\w001.jpg`
- Catch #3 (mid-loop, after a completed reset lap):
  `recordings\20260811-031018-flight\watch\live\w005.jpg`
- Catch #4: `runs\supervised\bot-20260811-043127-007.log` (morning session
  wrapped before its sheet; early windows of `20260811-033132-flight`).
- Catch #5 (afternoon): on a *playground* leg to the DG Gag Shop door
  (-14.23, 220.38), not the Maple approach — board at +468 s of
  `20260811-134511` (`watch\live\w013.jpg`). Believed pose "(3,206)" is weak
  evidence (issue 10's tracker fault was active), but the leg's goal says the
  gate courtyard catches more approaches than the Maple tunnel one.
- The reset-lap anatomy (board → book → Go Home → estate):
  `recordings\20260811-031018-flight\watch\live\w003.jpg`.

Also: the new cancel-disc dismiss (2026-08-10 working tree) never fired on the
board — no `cancel`/`dismiss` line in any of the three runs' logs — despite the
`scenarios/dg_gagshop.json` `_watch` note naming this exact panel as its target.

## 3. The post-sleep grey void reads as a healthy world to the supervisor

After ~12 min parked in the gate courtyard the AFK kick fired: the toon sinks
into the portable-hole bed animation and the scene becomes a grey void with **no
modal drawn**. The supervisor's in-world check accepted that void as `world` for
**20 minutes** — an unattended run ends there permanently. (The supervisor's
modal detector was built for the "got sleepy and went to bed" dialog; none
appeared.)
- `recordings\20260811-031018-flight\watch\live\w028.jpg` — the sleep animation:
  toon parked at (-46,205) in the gate courtyard, sinking into the hole at
  +1019 s, grey void from +1021 s.
- `...\w029.jpg` – `...\w031.jpg` — the void persisting, supervisor silent
  (`runs\supervised\supervisor-20260811-035008.log` has no line between
  04:10:22 and my forced client kill at 04:30).

## 4. DG Toon HQ officers' counter — FM-84's arrival question fails live

The indoor approach mission never completes: the toon walks to the counter face
(y = 19.103 — exactly the collision plane less the toon radius that FM-84
measured) and presses into it, wiggling, for the whole leg. No conversation
placement ever happened, and the leg's goal was never reached, so the mission
failed into the deadlock of issue 1b. The F1 bubble is plainly legible in every
frame of the pin.
- `recordings\20260811-030131-flight\watch\live\w001.jpg` — the whole episode:
  pinned at (-11.6, 19.1) H 275 from +36 s, RESET blip +43 s, back to wiggling.

## 5. DG Clothing Shop door approach wedges the toon — twice, from two directions

Both attempts crossed the playground cleanly and failed only at the door:
- Attempt 1: arrived at the standoff (81,43), then the door-entry sequencer's
  blind forward hold (ENTERING_TUNNEL) slid the toon sideways to (89.2, 53.6)
  into a hedge corner, pinned ~17 s, escalated to RESET.
  `recordings\20260811-025438-flight\watch\live\w000.jpg` (+12 s to +31 s).
- Attempt 2 (after estate detour): different line across the playground, pinned
  at (79.2, 39.0) against the shop façade beside the door.
  `...\w001.jpg` (+64 s to +72 s; the estate detour and full re-crossing are the
  earlier frames of the same sheet).
- Unstick freed both — and its turn+surge accidentally carried the toon *through*
  the door on attempt 2: `...\w002.jpg` (+79 s REC-STUCK, +81 s blackout, +83 s
  indoors). Effective, but arrival-by-accident.

## 6. Clothing Shop interior: furniture wedge on the walk to the NPC

Indoors the approach mission pinned on the couch/counter geometry at (6,17) for
~15 s; unstick freed it (its second save of the run) and the toon then bumped
the shopkeeper into issue 1a.
- `recordings\20260811-025438-flight\watch\live\w002.jpg` (+85 s to +98 s pin,
  +100 s REC-STUCK, +101 s "Choose what you want to buy").

## 7. Watchdog inconsistencies around the holds (log-only)

Within run 6 the same board hold produced, at different laps:
`auto: standing down -- RESET has been unable to start for 180s (the book icon
is not in its corner)` — after which the executor chain *continued* (reset 2/3,
3/3) and the supervisor never acted on the stand-down string; and other laps
produced only the `no deferral origin -- holding` loop with no stand-down at
all. Whatever the intended contract between DeferralWatch, auto's stand-down,
and the supervisor's restart-on-stand-down watchdog is, the three did not
compose here: the run always outlived all of them until the sleep kick.
- Log: `runs\supervised\bot-20260811-041012-006.log` (grep `standing down`,
  `no deferral origin`, `reset 3/3`).
- Afternoon counter-example, for the contract question: the bench park of
  issue 11 DID produce a clean chain — deferral origin present, DeferralWatch
  fired at 339 s, `auto: standing down`, and the supervisor's stood-down
  restart followed ~9 min later (`20260811-140604` opening). The composition
  works when the hold has an origin; the "no deferral origin" holds of 1a/1b
  are the ones nothing bounds.

## 8. Suspected DG location-box misread — UNVERIFIED

Run 1's INIT localized the toon to "Elm Street" while it stood in the DG
playground (the run entered RETURNING — a teleport home — for a toon already
home). The TTR server outage killed the client mid-teleport, so this was never
confirmed or reproduced; every later INIT this session read
"Daisy Gardens / Playground" correctly, and run 6's resets read the map page
right on every lap. Kept here because a hood location-box misread is exactly
the CROSS_TOONTOWN §6 risk, and this would be its first sighting.
- `recordings\20260811-025025-flight\watch\live\w000.jpg` — INIT, RETURNING
  state, then black (the outage begins ~+13 s; the modal is in `w001.jpg`).

## 9. Small observations

- **Sidecar/telemetry**: windows are flagged `no coordinate read for 100%` while
  the F1 bubble is plainly legible and constant on screen (stationary toon) —
  e.g. `recordings\20260811-030131-flight\watch\live\w001.jpg`.
  **ANSWERED by the afternoon session**: the reader genuinely stops delivering —
  the panel tracker had adopted a non-panel. Promoted to issue 10.
- **Per-hood building vocabulary**: the DG extraction names its HQ door
  `Toon HQ`; the DD scenarios use `Toon Headquarters`. An injected card with the
  wrong hood's spelling is refused loudly (`building 'Toon Headquarters' not
  found`) — behaviour correct, spelling trap real.
- **Server outage** (03:51, not a bot defect): world black mid-teleport, then
  the "server appears to be temporarily unavailable" modal, then no window.
  `recordings\20260811-025025-flight\watch\live\w001.jpg` (+47 s). The
  supervisor's recovery handled it — as it did all six client relaunches this
  session, every one through launcher GO → picker → world without a miss.

---

The issues below are from the afternoon session (main worktree, recordings
`20260811-134206` and `-134511`).

## 10. Panel tracking adopted a non-panel — FM-85's first live measurement, and it failed

The smoking gun is one log line in
`runs\supervised\bot-20260811-144507-002.log`:
`coords: panel ROI moved (411, 78, 537, 175) -> (504, 296, 800, 600)` — the
tracker adopted the **bottom-right quarter of the frame** as the panel. Whole
watch windows then ran 87–100% coordinate-lost while the F1 bubble sat legible
at top-center (verified against raw frames:
`recordings\20260811-134511\watch\frames\rec_5438843.png`), and the drawn ROI
box sits away from the bubble in street and indoor frames of both afternoon
runs. This resolves issue 9's first bullet.

Cost: every playground problem in the afternoon session escalated through
COORDS_LOST (the ~40 s book reset + estate detour) instead of the 3-second
stall path, and pm run 2 drove mostly on dead reckoning. `--no-panel-tracking`
and `--coord-detector v2` are the documented ways back
(docs/COORDINATE_DETECTOR.md).

## 11. Benches seat the toon, and the bot cannot click "Hop off"

**Every playground has benches** — this is not a Daisy Gardens quirk. Walking
into one auto-seats the toon; a seated toon ignores movement keys; the only
way off is the red **Hop off** button, which nothing in the bot knows how to
find or click.

Evidence: `recordings\20260811-134511` from +666 s (`watch\live\w018.jpg`
onward). A gag-shop detour leg drove into the DG hedge-garden bench at
(−6, 61). The camera settled inside the hedge behind the seat, so the screen
went flat green: no F1 bubble, no book icon. COORDS_LOST → RESET → the corner
never confirms → RESET defers, and after 339 s `DeferralWatch` parked the run —
its first real firing (built for FM-87's connection stalls; a bench is what
actually tripped it). The camera drifted free ~8 minutes later
(`w031.jpg`) and showed the toon had been at (−6, 61) the whole time; the
telemetry's (−28, 82) was dead-reckoned garbage from before the seat.

Fix direction: the button is one red disc with fixed text, the same shape of
problem as the balloon page-buttons (`indoor_ui`) — detect the APPEARANCE of
"Hop off" and click it once, then re-plan. That single click also covers the
elevator half of issue 12.

## 12. A cog building where the VISIT's door should be — and the visit counts as done

**Whether a shop is a cog building at any given moment is random** (takeovers
and reclaims happen continuously), so no data fix exists: any VISIT can meet
an elevator where its door was, in any zone, on any run.

Evidence: `recordings\20260811-134206` (`watch\live\w001.jpg`–`w004.jpg`).
"Petals" (Elm Street) was taken over. The door leg walked onto the Sellbot
elevator and stood through the entire **Hop off countdown** — the escape
button was on screen for ~15 s and the bot has no way to click it (issue 11's
button) — then rode up into a 4-cog floor (other players present), fought,
went sad, and lost every gag. Two separable defects:

1. **No elevator detection at the door.** The countdown + Hop off button is
   drawn before the doors close; either the button click or walking off the
   platform escapes it. The interior matcher then named `indoor1` (a TTC
   interior) before WRONG_INTERIOR fired — cog interiors are in no pool.
2. **False completion.** The visit sequencer took the blackout + interior as
   a completed visit and the executor acked task 1 (`VISIT finished`) even
   though WRONG_INTERIOR had fired. A visit that ended in an unnameable
   interior must not count.

## 13. Daisy Gardens has a hedge maze in the middle of the playground

> **ANSWERED 2026-08-12 — the session drove a mask that was already
> superseded, and there was a SECOND hedge nobody had put back.** The maze
> restore (FM-91) landed on `main` in `3f645e1` at **18:29**; this session ran
> at 14:41–15:10 against `8a3e96d`, whose `data/world/daisygardens.json` is
> **49,581.7** sq units against the restored **46,027.4**. So the wedge at
> (−69, 88) is evidence about a file that no longer exists, and the "open
> question" below was already closed — by a cut, done from the DNA node name,
> exactly as the paragraph asked.
>
> What was still missing is `daisys_garden/outer_hedges_collisions`, the hedge
> round the OUTSIDE of the playground: 36 polygons, 555.3 units, every quad
> 48.04 units tall, wearing `0x5` like the maze did, and **28 of 56 planned
> routes crossed it** — the corner-cut into the Oak Street tunnel throat
> worst. Restored 2026-08-12 (FM-96): 46,027 → 44,762 sq units, every door and
> tunnel approach unchanged, 56/56 pairs still routing, 0 of 56 routes now
> entering a maze corridor. Neither fix has been DRIVEN; the traverse that
> settles both is Gag Shop ↔ Oak Street.

The extracted `daisygardens` mask includes the maze, so field routes plan
straight through it. Evidence, both from `recordings\20260811-134511`:

* First crossing drove into a hedge face at ≈(−69, 88) — walkable in the
  mask, blocked in the game (raw frame
  `watch\frames\rec_5438843.png`: toon face-first in solid hedge) — and
  pushed blind for 10 s while dead reckoning invented ~40 units of progress;
  surfaced as COORDS_LOST, not STALLED, and spent the ~40 s reset + estate
  detour where unstick costs 3 s.
* The bench trap of issue 11 sits inside the same maze, and the
  camera-buried-in-hedge blindness is a maze-interior special: hedge walls
  hide the billboard panel from any camera angle the maze forces.

Open question: cut the maze interior from the mask at extraction (the water
rule) or price it up as a cost. The collision mismatch at (−69, 88) argues
the mask is WRONG there, not merely expensive — but a cut needs the maze
polygon named from DNA, never inferred from geometry (the baffle rule).
The 2026-08-10 judge trial already logged a storyboard misread ("a maze
traverse that went around the maze") — the maze fools readers as well as
planners.

---

## 14. A split-level playground has DROPS, and the region cannot say so — STRUCTURAL, and the one observation of it is WITHDRAWN

**The evidence is withdrawn; the gap is not.** While verifying FM-96/FM-97 I
read `recordings/20260812-135207-flight` W001 as the bot walking off the Daisy
Gardens terrace: on the deck at z ≈ 10.02 at (−58, 164), then at +45 s on the
playground floor at **(−18, 196) z = 0.025**, then 406 units walked for 4 units
net to climb back via the east ramp. The user was **hand-driving the toon at
the time**, stress-testing whether the Gag Shop would enter before the bot got
there — so that drop is a human at the keyboard, not a leg, and nothing should
be concluded from it. Screen ground truth cuts both ways: the frames show a
drop happened, and they cannot show *whose keys* caused it.

What survives is a statement about the model rather than a sighting. A
plan-view mask has **one bit per cell**, and a ledge is **asymmetric** —
passable downward, solid upward. The mask can say "wall" (both ways, which
fences the toon off an edge it is allowed to step off) or "open" (neither way,
which is today). Neither is the truth. FM-97 fixed the half where the toon
steered INTO the retaining wall; this is the half the geometry cannot
represent at all.

**Unmeasured, and it needs a leg nobody was driving by hand.** Daisy Gardens
is the first split-level zone the bot has driven, and no unattended run has
yet been seen to fall off anything.

## What was NOT reached

Donald's Dock was never entered (issue 2 blocks the only walking route), so the
DD Pet Shop / Toon HQ (FM-89 harbour-fence leg) / Gag Shop targets are untested
this session. The planned one-time manual nudge through the Maple tunnel was
prepared (`nudge_forward.py`, scratchpad) but the morning session was wrapped
before the intervention window.

The afternoon tour completed none of its three VISITs: Petals ended in issue
12 (and was falsely acked), and Silly Statues (Maple St) and Snail Mail
(Oak St) were never attempted — the run never got past the playground again
(issues 10, 11, 2's catch #5). Maple and Oak Street remain undriven.
