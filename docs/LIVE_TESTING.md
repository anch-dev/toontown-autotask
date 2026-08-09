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
  `REPO_ROOT`: each agent drives from its own worktree, so a per-worktree lock
  would let everyone hold "the" lock at once. `git rev-parse
  --git-common-dir` resolves to the one real `.git` from inside any worktree,
  which is exactly the scope the game has.
- **Identity is your worktree**, not a name you type — nothing to configure, no
  way to typo into someone else's hold.
- **Re-entrant for one owner**, so the supervisor and the
  `navigate_mission.py` it spawns share a hold instead of deadlocking.
- **Heartbeat every turn you still want it** (`live_lock heartbeat`). A hold
  older than 15 minutes **and** with no live process is broken automatically
  and loudly by the next agent — otherwise a crashed agent locks everyone out
  for ever. A hold with a live process is never broken by a clock.
- **30 minutes is a soft cap**, printed by `status`, never enforced; `status`
  also lists waiters, so if someone is queued, stop extending.
- `steal --why "..."` refuses while the holder has live processes; `--force` is
  for a wedged machine and is journaled with your name on it.

## The preflight, which does not trust the lock

The entry points call `live_lock.guard()` **before importing the driver**, so a
refusal is instant rather than costing a torch load. It scans for a live bot
process (psutil, matching the four driver names; ancestors excluded, or the
supervisor could never spawn its own bot) and refuses if one exists *whatever
the lock says* — this is the layer that catches the agent who forgot, and an
agent who forgot did not write a lock file either. Then it acquires the lock
for the run and releases it at exit, so a plain `python navigate_mission.py` is
protected without a second command and a longer session hold nests inside it.

- **`python -m ttbot.mission.navigate_mission` is an unguarded back door** —
  the guard is in the root shims, not in `main()` (the most contested file in
  the repo). Use the shim.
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
the world it **stops the bot first** — a dead client is no place to be pressing
keys — drives whatever is on screen back to a toon standing in a playground
(modal → launcher GO → title → picker, in whatever order they come), and starts
the bot again, which *is* the INIT. It also:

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
