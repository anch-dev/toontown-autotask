# Splitting four agents' work into four worktrees

**One-time migration, 2026-08-08.** Delete this file when it is done.

Four agents built four features in one working tree: 41 modified files, 19 new
ones, 4 983 insertions, all uncommitted. This is how each agent moves its own
work into its own worktree without any of it being lost and without anyone
stepping on anyone else.

## Nothing can be lost

Everything that was in the working tree — tracked edits, untracked new files,
deletions — is committed at the tag **`wip/pre-split-20260808`** (`04bc4f5`),
whose parent is `f2648c3`. The working tree was then restored to exactly what
it was (`git reset --mixed`), so nothing moved on disk.

If anything goes wrong, `git diff f2648c3 wip/pre-split-20260808` is the whole
of it, for ever. **Do not delete that tag** until all four branches are merged.

## The one rule

> **The main checkout `C:\Users\algan work\Documents\toontown-autotask` is
> READ-ONLY until every agent has finished.**

No `git add`, `git checkout --`, `git restore`, `git stash`, `git clean`, and
no editing files there. Four agents are reading that tree at once; one
`git checkout -- .` wipes the other three's work out from under them. You
**read** from main (or better, from the tag) and you **write** only inside
your own worktree.

The main checkout is also the only one that still has the raw pre-split state,
which is what makes it worth protecting even though the tag exists.

## Your worktree

| Agent's work | Worktree | Branch |
| --- | --- | --- |
| entry / wrong-door identification (FM-86) | `../toontown-worktrees/entry-check` | `entry-check` |
| panel tracking + coord reader (FM-85) | `../toontown-worktrees/panel-tracking` | `panel-tracking` |
| lag hold + book-reset landing (FM-87) | `../toontown-worktrees/lag-hold` | `lag-hold` |
| `--inject-task` / auto-pilot | `../toontown-worktrees/task-injection` | `task-injection` |

All four branch from `main` at `b275efd`, which is `f2648c3` **plus the live
lock** (`ttbot/live_lock.py`, the guarded shims, docs/LIVE_TESTING.md). The
lock touches no file any agent edited, so it cannot conflict with the patch
you are about to apply.

Each worktree has a `venv` and a `recordings` junction into the main checkout,
so `.\venv\Scripts\python.exe` works and every `ab_*` harness still sees all
258 recordings. `python -m ttbot...` from your worktree root runs **your**
code — cwd comes first on `sys.path` — against the shared interpreter.

**The names are a guess**, read off which new files cluster with which. If
yours is wrong: `git branch -m <new>` and `git worktree move <old> <new>`.

## Claim before you cut

Two agents extracting the same file into two branches means the same code
lands twice and merges as a conflict later. Before touching anything, write
what you are taking:

```
# from your worktree -- the git COMMON dir is shared by all four of you
git rev-parse --path-format=absolute --git-common-dir
```

Write one file there, named after your worktree, listing the paths you own:

```
<common-dir>/agent-claims/<your-worktree>.txt
```

One file per agent, so there is nothing to merge, and `cat .git/agent-claims/*`
shows the whole board. **Read the others' claims before you write yours**, and
if a path is already claimed, do not take it silently — the shared files below
are meant to be split, not raced for.

## Extracting a file that is only yours

From **your worktree**, on your branch:

```
git diff f2648c3 wip/pre-split-20260808 -- <path> [<path> ...] > ../mine.patch
git apply ../mine.patch
```

That form carries new files, deletions and mode changes, which
`git diff` against the working tree does not. Check with `git status` and
`git diff --stat`, then commit on your branch.

Faster for a whole file with no thinking required:

```
git checkout wip/pre-split-20260808 -- <path>
```

## Extracting your hunks from a file several of you touched

There is no interactive git here (`git add -p`, `git checkout -p` all need a
terminal this harness does not give you). Do it as text, which is the thing
you are good at:

1. Take the file whole, into your worktree:
   `git checkout wip/pre-split-20260808 -- <path>`
2. See the entire change so you know what is in there:
   `git diff f2648c3 -- <path>`
3. **Delete what is not yours** with the editor, back to the `f2648c3` text
   for those regions (`git show f2648c3:<path>` is the original).
4. `git diff f2648c3 -- <path>` again and read it top to bottom. What is left
   must be only your feature.
5. Commit.

Files known to hold more than one agent's work:

| File | Why |
| --- | --- |
| `CLAUDE.md` (+216) | every one of you documented your feature in it |
| `docs/FAILURE_MODES.md` (+299) | FM-85, FM-86, FM-87 at least |
| `ttbot/mission/navigate_mission.py` (+572) | the FSM seam, plus one CLI flag each (`--lag-hold`, `--no-panel-tracking`, …) |
| `tests/test_navigate_mission.py` (+127) | same |
| `docs/INTEGRATION.md`, `tests/test_drive_tick.py`, `tests/test_mission_integration.py` | contract layer, touched by whoever added a handler |

For `CLAUDE.md` in particular: take only the paragraphs describing **your**
feature. It is the file most likely to end in a four-way conflict, and the
cheapest fix if that happens is for each branch to keep its own paragraphs and
resolve at merge time — which is fine, because the paragraphs are additive and
sit in different sections.

## Nobody has claimed these yet

Somebody has to say whose they are, or they get dropped on the floor when main
is reset:

- `ttbot/mission/street_runtime.py` (+117) — `HeldKey`, i.e. the indoor
  `WIGGLE`/`BACK_OFF` work.
- `docs/NAVIGATION.md` (+102), `docs/RECORDING.md` (+1),
  `docs/TASK_READER.md` (+37).
- `ttbot/tasks/task_executor.py` (+49), `ttbot/tasks/bot_init.py` (+65),
  `ttbot/recovery/localization_recovery.py` (+37) and their tests — each of
  these plausibly belongs to two different features.
- **Five deleted reference captures, and the two halves go opposite ways.**
  Measured, not guessed:
  - The three `assets/reference_ui/tasks/ttr-screenshot-*.png`, deleted there
    and re-added at the top of `assets/reference_ui/`, are a **fix and must be
    carried**. On committed `main` those three make
    `test_indoor_ui.IdentificationTests.test_no_reference_frame_without_a_ui_matches_one`
    fail three times; moving them out of the directory that test sweeps is
    what makes the suite green. Whoever owns the indoor UI takes them.
  - The two `assets/reference_ui/combat/fm68_*_not_a_gag_panel.png` are a
    **loss and should be restored**. `tests/test_combat.py`'s
    `SceneryIsNotTheGagPanelTests` guards each with
    `skipUnless(os.path.exists(...))`, so deleting them did not fail anything
    — it turned FM-68's two regression tests into silent skips (16 → 18).
    They are also cited by name in CLAUDE.md and docs/COMBAT.md as that bug's
    evidence.
- `algans_notes.md` (+21) — the user's own file. Leave it in main.

## When you are done

Per agent:

```
.\venv\Scripts\python.exe -m unittest discover -s tests -t . -p "test_*.py"
```

Measured on this split, 2026-08-08:

| tree | tests | failures | skipped |
| --- | --- | --- | --- |
| committed `main` (`c2cd9a9`) | 3 021 | **7** in 41 s | 16 |
| the combined pre-split working tree | 3 193 | **3** in 45 s | 18 |

Three failures are inherited and expected wherever you are — one
`test_corridor_steering` (imports `corridor_geometry`, which only exists on the
`corridor-field` branch) and two `test_navigate_street` graph assertions.
(CLAUDE.md still says "2 647 tests, three failures"; the count is stale, the
three are not.)

The other **four** are yours to reclaim, and they are the sharpest check that
nobody dropped anything: three `test_indoor_ui` and one
`test_auto_pilot.test_an_injected_task_is_the_users_own_plan` fail on committed
main and pass in the combined tree. If your branch is the one that owns a
fix, that test must go green on your branch. **Watch the skip count too** — a
deleted reference capture turns a regression test into a silent skip rather
than a failure, which is how the two `fm68_*` captures went missing without
anything going red.

Then say so — branch name, commit SHA, the paths you took, and anything you
deliberately left behind.

## The finish (the user, or one agent with the user's say-so)

Only once all four have confirmed:

```
cd "C:\Users\algan work\Documents\toontown-autotask"
git checkout -- . && git clean -fd      # DESTRUCTIVE; recoverable from the tag
git status                              # must be clean
```

Then each branch merges into `main` in whatever order, and
`ttbot/mission/navigate_mission.py`'s `main()` gets the one-line
`live_lock.guard()` call that was deliberately left out of the first commit to
avoid a conflict with all four of you (docs/LIVE_TESTING.md, "the preflight").
