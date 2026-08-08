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

## Make your own worktree, and name it yourself

You know what you were building; nobody else does. So pick the name — an
earlier pass at this guessed four names off the file clusters and they were
guesses, which is exactly the sort of thing that goes on being wrong for a
week.

```
cd "C:\Users\algan work\Documents\toontown-autotask"
git worktree add ../toontown-worktrees/<name> -b <name>
```

Name it after the **feature**, not after yourself: `entry-check`, not
`agent-3`. Kebab-case, and the directory and the branch get the same word,
because the live lock's holder line is the **directory name** and that is what
the other three read when they want to know who is driving. Check
`git branch -a` first — this repo already has sixteen branches and
`coord-detector-v2`, `interiors-model-nav`, `background-capture` and
`main-old` are among them.

`git worktree add` from the main checkout branches from `main` at `f750049`,
which is `f2648c3` **plus the live lock** (`ttbot/live_lock.py`, the guarded
shims, docs/LIVE_TESTING.md, docs/WORKTREE_SPLIT.md). The lock touches no file
any agent edited, so it cannot conflict with the patch you are about to apply.

Then two junctions, and they are not optional. **Use the PowerShell tool for
this, not Bash** — `cmd /c mklink /J ...` from Git Bash silently does nothing,
because MSYS rewrites the `/J` switch into a path and `mklink` then reads the
line as something else entirely. It prints no error; you just find no junction
afterwards. (Rehearsed, 2026-08-08.)

```powershell
$main = "C:\Users\algan work\Documents\toontown-autotask"
$wt   = "C:\Users\algan work\Documents\toontown-worktrees\<name>"
foreach ($l in @("venv","recordings")) {
    New-Item -ItemType Junction -Path (Join-Path $wt $l) -Target (Join-Path $main $l)
}
```

`venv/` is gitignored, so a fresh worktree has **no interpreter at all** and
the documented `.\venv\Scripts\python.exe` simply fails. `recordings/` is
`REPO_ROOT / "recordings"` (`ttbot/paths.py`), so without the junction your
worktree starts with an empty corpus and every `ab_*`/`evaluate_*` harness
silently measures nothing instead of measuring 258 recordings. Confirm both
before you start:

```
.\venv\Scripts\python.exe -c "import ttbot.paths as p; print(p.REPO_ROOT, len(list(p.RECORDINGS.iterdir())))"
```

`REPO_ROOT` must be **your** worktree and the count must be 258 — that pair is
the whole arrangement: your code, the shared interpreter, the shared corpus.

> **Never `git worktree remove` or `Remove-Item -Recurse` while those
> junctions exist.** The delete can follow the link and take the real `venv`
> and all 258 recordings with it. `cmd /c rmdir "<path>\venv"` first — that
> removes the link and not the target — then remove the worktree.

### Which of this work is yours

The new files cluster four ways. A hint for recognising your own, **not** an
assignment, and if your work is a fifth thing then make a fifth worktree:

- `ttbot/mission/entry_check.py`, `tests/test_entry_check.py`,
  `tests/test_wrong_entry_integration.py`, `tools/eval_entry_check.py`,
  `tools/measure_door_entry.py`, with `door_recovery.py` (+476) and its tests
  — FM-86, entry and wrong-door identification.
- `ttbot/perception/panel_locator.py`, `tests/test_panel_locator.py`,
  `tools/ab_panel_roi.py`, with `coordinate_detector.py` (+525) and
  `glyph_matcher.py` — FM-85, panel tracking and the reader that came with it.
- `ttbot/recovery/lag_hold.py`, `tests/test_lag_hold.py`, with
  `book_reset.py` (+448) and its tests — FM-87.
- `scenarios/*.json` with `scripted_tasks.py` and `auto_pilot.py` —
  `--inject-task`.

## Claim before you cut

Two agents extracting the same file into two branches means the same code
lands twice and merges as a conflict later. Before touching anything, write
what you are taking:

```
# from your worktree -- the git COMMON dir is shared by all four of you
git rev-parse --path-format=absolute --git-common-dir
```

Write one file there, named after your worktree — first line the name you
chose and one line saying what the work is, then the paths you own, one per
line:

```
<common-dir>/agent-claims/<your-worktree>.txt
```

One file per agent, so there is nothing to merge, and `cat .git/agent-claims/*`
shows the whole board. Since the names are self-chosen now, this file is also
the **only register of who is called what**, so write it as soon as you have
picked — before you extract anything, and before someone else picks the same
word.

**Read the others' claims before you write yours.** If a path is already
claimed, do not take it silently — the shared files below are meant to be
split, not raced for.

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

## The leftovers — RESOLVED 2026-08-08

Everything that no branch claimed has an owner now, and the reason it mattered
turned out to be sharper than "somebody should take these": **three of them
were the missing halves of code all four branches had already taken.**

`f2648c3` — the agents' own last commit before the split — calls three things
that did not exist, because each caller was committed while its callee stayed
in the working tree:

| `navigate_mission.py` | calls | committed state |
| --- | --- | --- |
| 4368 | `tasks_from_document(..., warn=…)` | signature was `(doc)` |
| 4513, 4562 | `bot_init.location_graph_key(...)` | function did not exist |
| 4609 | `relocated_fn=…` | `LocalizationRecovery` did not accept it |

Every branch took those `navigate_mission.py` hunks, so every branch inherited
a start-up that raises. **The suite ran 3 021 tests through it without
noticing**, because `main()` is the one thing in this repo with no unit tests
— which is the argument for moving code out of it, and is why this stayed
invisible until four checkouts disagreed about a signature.

So they went to `main` (commit `ac9e487`), where the callers already were, and
each worktree took them by **merging main** rather than by four copies of one
patch: `ttbot/tasks/bot_init.py`, `ttbot/recovery/localization_recovery.py`,
`ttbot/tasks/scripted_tasks.py` and their tests.

Also to `main` (`fa5f8c0`), as repo hygiene belonging to no feature: the three
`assets/reference_ui/tasks/ttr-screenshot-*.png` **moved** out of the
directory `test_indoor_ui` sweeps (with them in it, that test failed three
times on every branch), and the two
`assets/reference_ui/combat/fm68_*_not_a_gag_panel.png` **restored** — their
deletion failed nothing, it turned FM-68's two regression tests into silent
skips (16 → 18), which is why the skip count is worth watching and not only
the failures.

To `lag-hold`, which already owned `scripted_tasks.py` and `auto_pilot.py`:
the four `scenarios/*.json` and `docs/TASK_READER.md`.

`algans_notes.md` is the user's and stays in `main`.

**Merging main is now the way to be up to date**, and it is one command per
worktree. Two branches conflicted on `scripted_tasks.py` and both resolutions
are worth knowing: `panel-tracking` had written a stopgap `warn` it labelled
as somebody else's to overwrite, so main's version replaced it whole; while
`lag-hold` and `main` had independently written **different** warnings — a
document with no `tasks` key, and a task carrying keys the schema does not
read — so that one resolved as the union, and both now fire.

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

**Ready as of 2026-08-08**: every path still dirty in the main checkout is one
a branch has committed, except `algans_notes.md`. Nothing would be lost, and
the tag holds it all anyway. Only once all four have confirmed:

```
cd "C:\Users\algan work\Documents\toontown-autotask"
git stash push -- algans_notes.md       # the one file that is not a branch's
git checkout -- . && git clean -fd      # DESTRUCTIVE; recoverable from the tag
git stash pop
git status                              # only algans_notes.md
```

Then each branch merges into `main` in whatever order, and
`ttbot/mission/navigate_mission.py`'s `main()` gets the one-line
`live_lock.guard()` call that was deliberately left out of the first commit to
avoid a conflict with all four of you (docs/LIVE_TESTING.md, "the preflight").
