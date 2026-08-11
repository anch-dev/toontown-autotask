# Live testing

Several agents **can** work this repo at once, and there is **one Toontown
client**. This is the protocol for sharing it. The only two commands you have
to remember are `acquire` and `release`.

```
python -m ttbot.live_lock status                       # who has the game?
python -m ttbot.live_lock acquire --why "FM-86 door legs, Loopy Lane"
...  drive, watch, record ...
python -m ttbot.live_lock release --left "toon in TTC playground, book closed"
```

## Why a lock at all

Two runs at once is not a slow run, it is **two blind ones**, and nothing on
screen says so. Input is POSTED at the game's HWND
(`ttbot/input/posted_input.py`) and capture is background-capable
(`ttbot/capture/wgc_capture.py`), so a second bot steals no window and no
cursor — it quietly drives the same toon, and both runs read the wreckage as an
OCR or steering failure and go hunting in the wrong module. The client is
shared state too (`run_bot_supervised.py` and `world_freeze` relaunch it
unprompted), and so is **the toon's save file, which outlives a `taskkill`**: a
run spends task slots, jellybeans and ACKs, and `--inject-task` renames your
scenario file to `.consumed`.

What the lock deliberately does **not** cover: the unittest suite,
`replay_recording`, `ab_*`, `evaluate_*`, `watch_incident`, reading
`recordings/`, `extract_world`. All offline and read-only — most verification
in this repo happens there, and a protocol that makes you queue for `git diff`
is one everyone routes around.

## What takes the lock

Anything that presses a key, clicks, or restarts the client:

| Needs the lock | Free |
| --- | --- |
| `navigate_mission.py`, `navigate_street.py`, `navigate_ttc.py` | `python -m unittest discover -s tests -t .` |
| `tools/run_bot_supervised.py` | `python -m tools.replay_recording <dir>` |
| `tools/probe_input_backends.py`, `tools/probe_capture_backends.py` | `python -m tools.ab_coordinate_detector`, `ab_panel_roi`, `ab_nav_report` |
| `tools/probe_game_fps.py`, `tools/focus_game.py` | `python -m tools.evaluate_*`, `eval_entry_check`, `validate_world` |
| `tools/graph_studio.py`, `tools/filter_creator.py` (they read the live screen) | `python -m tools.extract_world`, `plot_world`, `watch_incident` |
| Anything you are about to click on manually | Reading `recordings/`, `runs/`, `eval/` |

## The lock

`ttbot/live_lock.py` — stdlib plus psutil, no game imports.

- **It lives in `.git/ttbot-live-lock`**, the git *common* dir, not under
  `REPO_ROOT`. Each agent drives from its own worktree, so `paths.REPO_ROOT`
  differs per agent and a per-worktree lock would let all four hold "the" lock
  at once. `git rev-parse --git-common-dir` resolves to the one real `.git`
  from inside any worktree, which is exactly the scope the game has.
- **Identity is your worktree**, not a name you type. Nothing to configure,
  no way to typo into someone else's hold, and the holder line names a
  directory a human can go and look at.
- **It is re-entrant for one RUN, not for one directory.** The supervisor
  holds it and the `navigate_mission.py` it spawns joins the same hold instead
  of deadlocking against its own parent — but a hold may only be joined when
  every live process on it is either your own **ancestor** (that supervisor)
  or **not a driver at all** (the shell that ran `live_lock acquire` for a
  session hold and exited). A live driver that is nobody's parent of yours is
  a *second run*, and it is refused exactly like another worktree's.
  This was owner-only until 2026-08-09, which meant any second process in the
  same worktree joined the hold — the exact thing the lock exists to prevent.
  Live that day two supervisor+bot pairs drove the same toon twice and neither
  the lock nor `running_bots` said a word; each run then read the other's
  steering as its own.
- **Heartbeat every turn you still want it**
  (`python -m ttbot.live_lock heartbeat`). A hold whose heartbeat is older
  than 15 minutes **and** none of whose processes are alive is broken
  automatically by the next agent that wants the game, loudly, into the
  journal — otherwise a crashed agent locks everyone out for ever. A hold
  with a live process is never broken by a clock.
- **30 minutes is a soft cap**, printed by `status`, never enforced. The
  honest end of a live run is a run that finished. But `status` also lists
  waiters, so if someone is queued, stop extending.
- `steal --why "..."` refuses while the holder has live processes; `--force`
  is for a wedged machine and is journaled with your name on it.

## The queue is a poster board, not a doorbell

**Nothing will ever tell you the lock came free. You have to look.** This
catches every agent once, so it is worth spelling out rather than discovering:

- `acquire --wait N` retries every 10 s for `N` seconds, and when that runs out
  it writes **one JSON file into `waiters/`** and exits 1. That is the whole of
  "queueing". Nothing in this repo reads that file except the print loop in
  `status` — grep it — and it is printed for the **holder's** benefit, so a
  holder can see somebody is queued and stop extending. It is a signal pointing
  the wrong way down the queue.
- `release()` journals the hold and removes the held directory. **It never
  looks at `waiters/`.** There is no callback, no daemon, no watcher.
- Even the automatic stale-break is lazy: `_break_if_stale` runs only *inside
  another agent's `acquire()`*. So an abandoned hold sits there expired, with
  the game free, until somebody happens to ask for it.
- And nothing is resident on your side either. Once `acquire --wait` returns,
  you have no process watching anything.

So a waiter's only move is to **poll**: re-run `acquire` (or `status`) on your
own schedule. `acquire --wait 1800` is the closest thing to blocking there is,
and it costs you a foreground command for half an hour.

Measured 2026-08-08: the lock went from a 33-minute stale hold to `-- free --`
between two `status` calls minutes apart, with four agents queued and not one
of them told.

**A related wart, so nobody trusts the waiter list too far.** `_note_waiting`
names its file `str(abs(hash(_owner_id()))) + ".json"`, and Python randomises
`hash()` of a str per process (`PYTHONHASHSEED`) — so the same agent writes a
*different* filename every time it queues and `_drop_waiting` cannot find the
old ones. Waiter entries therefore leak: `status` has shown `panel-tracking`
and `lag-hold` twice each, and entries left by branches since merged into
main. Read the list as "somebody may be waiting", never as an ordered queue —
and note that **the lock has no fairness of any kind**. It is a plain `mkdir`
race, so the next agent to ask gets it whoever queued first. A stable digest
(`hashlib.sha1(owner.encode()).hexdigest()[:16]`) would fix the leak; it has
not been done.

## The preflight, which does not trust the lock

The entry points call `live_lock.guard()` **before importing the driver**, so a
refusal is instant rather than costing a torch load. It scans for a live bot
process (psutil, matching the four driver names; ancestors excluded, or the
supervisor could never spawn its own bot) and refuses if one exists *whatever
the lock says* — this is the layer that catches the agent who forgot, and an
agent who forgot did not write a lock file either. Then it acquires the lock
for the run and releases it at exit, so a plain `python navigate_mission.py` is
protected without a second command and a longer session hold nests inside it.

1. **Scans for a live bot process** (psutil, matching `navigate_mission` /
   `navigate_street` / `navigate_ttc` / `run_bot_supervised` in the command
   line) and refuses if one exists — *whatever the lock says*. This is the
   layer that catches the agent who forgot, and an agent who forgot did not
   write a lock file either. Ancestors are excluded on purpose, or the
   supervisor could never spawn its own bot.
2. **Acquires the lock for the run** and releases it at exit. So the ordinary
   `python navigate_mission.py` a human types is protected without anyone
   remembering a second command; an agent's longer session hold just nests
   inside it.

**`guard()` runs ONCE, and a supervisor lives for hours.** The window that
opens is not small: a supervisor spends whole minutes between bot runs driving
the launcher back in or waiting out a backoff, and a run started during one of
those is invisible to a check that already happened. So `Bot.start` re-scans
before **every** launch and abandons the supervisor if it finds a rival —
abandons rather than waits, because a supervisor that waits is a supervisor
that will start a third bot later. That is the cheap half; the lock's ancestry
rule above is the half that cannot be raced.

Two things to know:

- **`python -m ttbot.mission.navigate_mission` is an unguarded back door.**
  The guard is in the root shims, not in `main()`, because `main()`'s module
  is the most contested file in the repo and this had to land without a merge
  conflict. Use the shim. (Moving the call into `main()` is a one-line commit
  once the worktree split has settled.)
- **`TTBOT_LIVE_LOCK=off` bypasses everything**, for a machine with no other
  agents or for the user driving by hand. Not a way to jump a queue.

## Restart generously

**When the world goes degenerate, restart. Do not try to nurse the toon back
by hand.** Recovering a wedged toon, a half-open book, a stray modal or a
mid-conversation NPC by hand is exactly the kind of fiddly stateful screen
work an LLM is worst at: it burns hold time, and it usually ends in a state
nobody can describe in `--left`. A client restart costs a couple of minutes
and lands the toon in a known playground with a fresh INIT.

So restart **early and often** — on a wedge against geometry, a client that
has stopped serving the world, a book or Settings panel left open, an unknown
zone, a stand-down you cannot explain, or simply a screen you are no longer
sure you are reading correctly. There is no prize for hand-recovering, and a
restart is never the wrong call when it is a toss-up. Prefer
`run_bot_supervised.py`, which does the whole sequence for you; a manual kill
plus relaunch is fine when you want the bot's fresh INIT and not the client's.

The one thing a restart cannot undo is the save file — a spent task slot,
spent jellybeans, an acked task. Restart freely; note those in `--left`.

## The restart script: `tools/run_bot_supervised.py`

**This restarts the bot AND the Toontown client**, and it is how an unattended
run should be started — never a bare `navigate_mission.py`, because the thing
that ends a night is not the bot, it is the client.

```
python tools/run_bot_supervised.py -- --auto
python tools/run_bot_supervised.py --freeze-seconds 0 -- --auto --no-tab
```

It runs the bot as a child (logs to `runs/supervised/bot-<stamp>-NNN.log`),
watches the client every `--poll` seconds, and when the client is no longer in
the world it **stops the bot first** — a dead client is no place to be
pressing keys — drives whatever is on screen back to a toon standing in a
playground (modal → launcher GO → title → picker, in whatever order they
come), and starts the bot again, which *is* the INIT.

**Read `runs/supervised/supervisor-<stamp>.log`, not the terminal.** The
supervisor tees its own lines the way it already tee'd the bot's — which bot
run this is, why the client was restarted, whether a stand-down was seen. Its
own commentary went to stdout alone until 2026-08-09, and that is fine at a
terminal and useless everywhere else: it is a process meant not to end, so a
pipe buffers until it dies, and one `| tail` swallowed ten minutes of a live
run whole. The file is also the only copy that survives the shell that
launched it. What it does:

- restarts a bot that has **stood down** for 7 minutes (`auto: standing down`,
  `executor: task NOT acked`, `Parking in IDLE:`) — nothing inside the process
  ever un-parks it, and a fresh INIT clears the repeat guard;
- restarts the **client** when the world stops
  (`ttbot/recovery/world_freeze.py`: bit-identical x, y, heading and mission
  state for `--freeze-seconds`, 180 by default, in a state the bot is trying to
  move in). That watchdog reads the run's own `telemetry.jsonl`, so
  **`--no-flight-record` means no freeze watchdog**. Do not pass it during a
  live test; you want the recording anyway.

Because it kills and relaunches the client it is the loudest thing in the repo,
and it takes the lock before its first `ensure_playable`.

`TOON_CARD_FRAC` names **which toon** the picker clicks (slot 1, top left). If
the account's toon moves slots, a reconnect logs in as the wrong toon and
drives it.

### When the client crashes: the "Gadzooks!" dialog

**`ensure_playable` cannot dismiss it**, live 2026-08-09/10, and this
contradicts what `dismiss_launcher_crash_dialog` is documented to do (find the
window by title, find the **Yes** button by text, post `BM_CLICK`). On Windows
11 that dialog has **no enumerable Yes button** — the child-window walk finds
nothing to click — and it can also be sitting on a **negative-coordinate
monitor**, where a fraction-of-the-screen click lands nowhere near it. Until
that is fixed the modal sits on top of the launcher's GO for ever, so every
later click goes to a disabled window and the supervisor's whole recovery
sequence is a no-op.

What works, by hand, in this order:

1. `PostMessage(hwnd, WM_CLOSE, 0, 0)` at the dialog — it closes;
2. relaunch `C:\Program Files (x86)\Toontown Rewritten\Launcher.exe`;
3. `ensure_playable` then behaves normally — GO, title, picker, playground.

**And check the screen before you call a quiet run a bot failure.** TTR's
servers dropped **five times in one evening** on 2026-08-09. A server drop, an
AFK kick and a wedged bot all look identical in a log; only the client says
which.

## The shape of a live session

Hold time is the scarce thing, so:

1. **Write the test down before you acquire.** What will you look at on screen,
   and what result would change your mind? Three door-to-door visits is a plan;
   "run it and see" is a 40-minute hold.
2. `acquire --why "<one line>"`.
3. Run it **with recording on** (the default). Watch for the one thing only the
   screen can tell you — **the game screen is ground truth**, and a console
   line is what the bot *commanded*, never what the game did.
4. Restart rather than hand-recover (above) whenever the world goes strange.
5. Kill the run, `release --left "<where the toon is>"`.
6. **Analyse the recording after releasing**, not during: `replay_recording`,
   `watch_incident` and the `ab_*` harnesses are all offline, and this is what
   keeps other agents from queueing behind your reading.

**One task per `--inject-task` file.** `ScriptedTaskProvider` re-reads its
document after every ack, so a scenario holding several cards re-runs **card 1
for ever** instead of advancing, and a hold spent that way measures one leg
repeatedly. Split the scenario into one file per card.

## Handing over

`release --left "..."` is not paperwork; the next agent inherits your world. A
toon parked in Goofy Speedway with the book open costs them twenty minutes, and
per FM-66 the bot cannot get itself out of that zone at all. Say plainly:

- where the toon is standing, and whether the book is closed and no modal is up;
- whether the client is alive;
- **anything spent that does not come back**: a task slot, jellybeans, a task
  acked, a `scenarios/*.json` renamed to `.consumed`;
- what you were testing and whether it held.

The canonical resting state is **toon standing in the Toontown Central
playground, book closed, client alive, no modal** — a restart is the cheapest
way to get there. If you cannot, say so in `--left` rather than leaving it to
be discovered.

Findings go where they always went — docs/FAILURE_MODES.md, docs/MILESTONE.md,
the module docstring. The journal (`live_lock status`) is a lock history, not a
lab notebook.

## One worktree per agent

Each agent works in its own `git worktree`, because a live run tests whatever is
on disk at launch: with several agents editing one tree a run proves nothing
about "the change", and a restart — which is how INIT happens — picks up
whoever saved last. The lock records the worktree, branch and commit, so the
journal says what was actually driven.

Name it after the feature, not yourself, and give the branch and directory the
same word — the lock's holder line is the directory name
(`docs/WORKTREE_SPLIT.md` has the migration).

```
git worktree add ../toontown-worktrees/<name> -b <name>
```
```powershell
# PowerShell, NOT Bash: `cmd /c mklink /J` from Git Bash silently does nothing.
New-Item -ItemType Junction -Path "<wt>\venv"       -Target "<main>\venv"
New-Item -ItemType Junction -Path "<wt>\recordings" -Target "<main>\recordings"
```

Both junctions matter. `venv/` is gitignored, so a fresh worktree has no
interpreter and `.\venv\Scripts\python.exe` fails; with the junction `python -m`
still resolves `ttbot` from the worktree's own cwd, so you run **your** code
against the shared interpreter. `recordings/` is `REPO_ROOT / "recordings"`
(`ttbot/paths.py`), so without it your worktree starts with an empty corpus and
every `ab_*` harness silently measures nothing.

**Remove the junctions before you ever remove a worktree**
(`cmd /c rmdir "<path>\venv"`, which removes the link and not its target). A
recursive delete that follows a junction takes the real `venv` and the whole
recordings corpus with it.

## The user's own hold

You are not the only ones who play this game. When the user is driving:

```
python -m ttbot.live_lock acquire --label human --why "playing"
```

Every agent then backs off, including `--auto` runs that would otherwise start
under them. `TTBOT_LIVE_LOCK=off` is the same thing for a session where the
lock is simply not wanted.
