---
name: qa
description: QA-watch the bot at ~1 fps — build watch-tier contact sheets from a run and read them YOURSELF to catch what nothing instruments, delegating only bulk coverage. Use for "QA this run", "watch the bot while it runs", "did anything go wrong last night".
---

# QA-watching a run

`/observe` narrates a run at one frame per ten seconds. This watches it at
**one frame per second**, which is a different job: the storyboard is for
understanding what the bot did, and this is for catching what nobody
instrumented.

The 2026-08-10 judge trial is why the two are separate. Every sheet design
detected the machine-visible failures equally — but a defect nothing records
(a player context menu left open on screen while the bot drove in circles)
was reported by **five of seven** judges reading 36-frame sheets and by
**none of three** reading storyboard-density ones. Every defect in that
trial that telemetry could not name was a full-screen artifact the bot has
no detector for: a party board, a context menu, a server-outage modal.

The economics that make it affordable: vision cost is per IMAGE and capped
near 1.15 MP, so a 36-frame sheet costs the same ~1 533 tokens as a 4-frame
one — **43 tokens a frame against 389**. The unit of watching is the sheet.

## YOU do the judging. Delegate coverage, never judgment.

This is `/observe`'s rule and it applies here unchanged: *never adopt a
subagent's conclusion about behavior you have not seen a frame of; a
secondhand account of pixels is telemetry with extra steps.*

Reading a sheet yourself costs about **1.5k tokens**. Spawning `qa-watcher`
to read it costs about **16k** — 129k for eight windows, nearly all of it
fixed spawn overhead. So delegation is roughly a **10x penalty**, and it
routes the work to a weaker model in a trial where **model tier dominated
every other design choice** (Opus 24/24 on detection and 18/18 on causes;
Sonnet 25/32 and 16.5/24; Haiku never named a cause the captions had not
already spelled out).

**Default: read the sheets yourself — up to ~100 windows**, which is about
an hour of gameplay, and every FLAGGED window regardless of how many there
are. A hundred sheets is ~150k tokens of images, which is a modest share of
the context window and is re-sent cached; the binding constraint is context
capacity, not cost, and 150k does not come close to it.

**Delegate to `qa-watcher` only for bulk coverage**, where the job is
breadth rather than a verdict, and only for these three reasons:

- **A session past ~100 windows.** Multi-hour unattended runs, where the
  accumulated images really would crowd the context you still need to
  orchestrate with.
- **A wide sweep** across many recordings at once, where several batches can
  run in parallel.
- **A deliberately blind second opinion**, when you have already formed a
  view and want one that cannot be anchored by it.

When you do delegate, batch hard: the marginal window is only ~3.4k, so 40
per call (~24 minutes of gameplay) is a good target, and "check the last
three runs" is ONE call over all their windows rather than three. Then read
anything it flags yourself before reporting it. On 2026-08-11 `qa-watcher`
reported a cog-elevator capture and the finding was only publishable after
opening `w004` directly and seeing the round timer count 21 → 0 with no gag
ever clicked.

## Score a recording

Run this yourself; the user asked for a verdict, not for homework.

```powershell
.\venv\Scripts\python.exe -m tools.watch_sheets recordings\<dir>
```

Writes `watch\live\w000.jpg …` (one 6x6 sheet per 36 s) plus
`manifest.json`, and prints the flagged windows. Then:

1. **Read `manifest.json`** — text, cheap. One row per window with the free
   triage signals: gross against net movement, movement with no keys held,
   coordinate health, scene census, whether the window was parked and how
   long the park has run. `flagged` lists the indices the machine already
   thinks are worth a look.

2. **Read the sheets, in order.** Not just the flagged ones — an unflagged
   window is not a clean one, because whole-window triage cannot see a
   sub-window event. Reading them in sequence is also what gives you the
   thing a stateless judge structurally lacks: memory of what came before,
   which is what "this has gone on too long" is made of.

3. **Zoom what you cannot explain in a sentence**, with `/observe`'s rules —
   around the window's own time range:
   `python -m tools.watch_incident recordings\<dir> --around-ms <t> --span 20 --map`
   and `--frame-at <run_seconds>` when a detail decides it (UI text, a sign,
   a card). Sheets show THAT something is on screen; the raw frame is what
   it says.

4. **Report** in behavioral terms, time-ordered, citing window and time. Keep
   what HAPPENED separate from what the bot BELIEVED.

## Watch a live run

**You run all of this yourself.** The user invokes the skill and walks away;
do not hand them commands to type. Everything below is `run_in_background`.

1. **Start the bot** through the supervisor, which owns the client — modals,
   relogins, the freeze watchdog. Flight recording is on by default and is
   the ~1 fps keyframe feed this tier wants; `--record` is not needed.

   ```powershell
   .\venv\Scripts\python.exe tools\run_bot_supervised.py
   ```

2. **Start the sidecar**, also in the background. `--latest` is what keeps
   it pointed at the run that is actually happening, so there is nothing to
   look up first and nothing to restart later:

   ```powershell
   .\venv\Scripts\python.exe -m tools.watch_sheets --latest --follow --poll-s 30
   ```

   It resolves the newest recording each poll (by which `telemetry.jsonl` is
   being appended to — a directory NAME is not a wall clock) and switches
   when the bot restarts, flushing the old run's final partial window on the
   way out and printing `** the bot restarted -- switching to <dir>`. Every
   window line carries its recording name, so a switch is never silent.

   Why it matters: on the first live run the supervisor restarted the bot
   twice in six minutes and each restart opened a fresh recording. Without
   `--latest` the sidecar tailed the first one, which had stopped growing —
   and **a sidecar following a dead run looks exactly like a quiet run**.

   Polling faster than the window length buys nothing.

3. **Arm a Monitor on the sidecar's output** so a flagged window wakes you
   without the user prompting. Grep for the `!!` lines. This is what makes
   the tier autonomous, and it silently failed the first time it was tried:
   the sidecar's stdout was block-buffered, eight windows landed on disk and
   ZERO events reached the monitor. `watch_sheets` is line-buffered now, but
   if a monitor stays quiet for a long stretch, check the sidecar's output
   file directly before believing the run is calm.

4. **Judge on two clocks:**

   - **A FLAGGED window you read YOURSELF, immediately** — that window and
     the one before it. The free triage tier costs nothing and fires the
     moment a window completes, so a real block is in front of your eyes
     inside ~40-70 s. On the 2026-08-10 party-board incident the triage
     fired on the very window the block began.
   - **Unflagged windows accumulate** and you read them in bulk, in order,
     every ten or so. Only past ~100 windows in a session does this go to
     `qa-watcher` in batches of 40 or more; below that, reading them
     yourself is both cheaper and more accurate.

5. **Notify the user on anything BROKEN** (push), with the window, the time,
   and the blocking cause. Keep a running QA log.

**This tier watches; it does not intervene.** The bot has its own recovery —
unstick, the reset chain, the supervisor's client restarts — and it is far
faster than any model call. Nothing here should ever be wired to press a
key. What this tier is for is the class of failure the bot cannot recover
from because it cannot see it.

## The other sidecar

On branches that have it, `tools/watch_live.py` is a DIFFERENT tool and the
two are complements, not rivals. It classifies the run's live STATE (MODAL /
WORLD-DEAD / …) and prints one line per state CHANGE, which a Monitor turns
into a push notification within seconds — it is the cheap always-on alarm for
a dead client or a modal, and it needs no model at all.

`watch_sheets` is the slower, richer tier: it renders what the screen looked
like so a failure nothing has a detector for can be named. Run BOTH on a
live session — `watch_live` for "is the client alive", `watch_sheets` for
"is the bot doing something stupid". Neither answers the other's question.

## Reading a sheet

Whoever is reading — you or `qa-watcher` — the same three rules apply.

- **The caption is the bot's BELIEF, not the world.** When the caption and
  the frame disagree, the frame wins and the disagreement IS the finding. A
  weak reader repeats the belief instead: shown a window where a full-screen
  panel filled every frame, Haiku reported "toon became wedged on geometry"
  — the bot's own wrong diagnosis — while its uncaptioned twin named the
  panel. If a blocking cause merely restates the mission state, distrust it.
- **Name what is on screen.** "Nothing happens for a long time" is weak;
  "a full-screen Public Parties board covers the game for the whole window"
  is the finding. Full-screen artifacts the bot has no detector for — game
  modals, UI panels, context menus, server dialogs, black screens — are the
  highest-value thing this tier can produce, because nothing else in the
  system can see them.
- **Under-reporting is the failure mode, not over-flagging.** Across 80
  window-judgments in the trial there was exactly one false alarm, and both
  of its observations were real and merely benign. So a run of OKs is not
  evidence of a clean run.

## Cautions

- **Quiet is not fine, and it is the hardest case.** The single window the
  trial's readers most often excused was a toon parked inside Toon HQ doing
  nothing for 36 seconds — Sonnet called it "a normal conversation", three
  times, and the `PARKED <n>s` header did not change its mind. From pixels
  alone a legitimate NPC conversation and a hung visit are the same picture;
  the discriminator is duration and what happens next. When a park runs past
  a couple of windows, zoom it rather than accepting an OK.
- **Whole-window triage cannot see a sub-window event.** A 15 s wedge inside
  a 36 s window does not move the window's totals enough to flag. That is
  the reader's job, not the manifest's.
- **A battle is exempt from the lost-coordinates flag and from nothing
  else.** A fight IS a coordinate loss by design (the battle camera parks
  the F1 bubble outside the ROI), so without the exemption every fight
  flags. Battle windows have never been seen by this tier at all — neither
  trial run contained one — so on the first live run with combat, read the
  battle windows carefully rather than trusting the flags. Same for fishing.
- **Flags point, they never conclude.** Same rule as the storyboard's gap
  lines.
- Wedge → RECOVER_STUCK → freed in seconds is ACCEPTED behavior; report it
  only when it loops or escalates.
- `watch\live\` is regenerated in place and is local-only — never commit it,
  the same as `recordings\`.
