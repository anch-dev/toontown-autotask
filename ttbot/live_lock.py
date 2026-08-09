"""One agent drives the game at a time, and the lock is what says which.

Several agents work this repo at once and they share one Toontown client.
Two runs at the same time is not a slow run, it is *two* blind ones: input is
POSTED at the game's HWND (``ttbot/input/posted_input.py``), so a second bot
does not steal a window or a cursor the way it would with pyautogui -- it
quietly drives the same toon, and both runs read the wreckage as an OCR
failure.  The client itself is shared state too: ``tools/run_bot_supervised.py``
kills and relaunches it, and ``world_freeze`` does so unprompted after 180 s.

So the lock guards the GAME, never the repo -- offline work (the unittest
suite, ``tools/replay_recording.py``, every ``ab_*``/``evaluate_*``) touches
none of the above and must never wait on it.

Three things are load-bearing.

**The lock lives in the git COMMON dir**, ``.git/ttbot-live-lock``, not under
``REPO_ROOT``: each agent drives from its own worktree, ``paths.REPO_ROOT`` is
therefore a different directory per agent, and a per-worktree lock would let
all four hold "the" lock at once.  ``git rev-parse --git-common-dir`` resolves
to the one real ``.git`` from inside any worktree, which is exactly the scope
the game has.

**Identity is the WORKTREE, not a name anyone types.**  Nothing has to be
configured, an agent cannot typo its way into someone else's hold, and the
holder line names a directory a human can go and look at.

**A held lock is not trusted on its own** -- ``guard`` also scans for a live
bot process, because the failure this exists to stop is an agent that forgot,
and an agent that forgot did not write a lock file either.  Liveness is what
breaks a stale hold, too: a crashed agent leaves its lock behind for ever
otherwise, so a hold whose heartbeat has expired AND none of whose pids are
alive is broken automatically, loudly, into the journal.

Stdlib only, plus psutil for the process scan (degrades to lock-only if it is
missing).  Imported by the entry-point shims, so it must stay cheap and must
not drag in torch, paddle, cv2 or anything else the import-order rules care
about.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

# A hold whose heartbeat is older than this AND none of whose processes are
# alive may be broken by the next agent that wants the game.  Generous: an
# agent thinking between restarts is holding legitimately, and breaking a live
# hold is the one thing worse than waiting for it.
STALE_AFTER_S = 900.0

# Advisory only -- printed by ``status`` so a waiter can see the holder has
# overrun, never enforced, because the honest end of a live run is a run that
# finished, not one a clock killed.
SOFT_CAP_S = 30 * 60.0

# The command lines that mean "this process is driving the game".
BOT_MARKERS = (
    "navigate_mission",
    "navigate_street",
    "navigate_ttc",
    "run_bot_supervised",
)

# Set to "off"/"0" to bypass entirely (the user driving by hand, or a machine
# with no other agents on it).
BYPASS_ENV = "TTBOT_LIVE_LOCK"


# --------------------------------------------------------------------------
# where the lock lives
# --------------------------------------------------------------------------

def _git(*args: str, cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=str(cwd or Path.cwd()),
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def lock_root(cwd: Path | None = None) -> Path:
    """``.git/ttbot-live-lock`` of the MAIN checkout, from inside any worktree."""
    common = _git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=cwd)
    if common is None:                      # not a git checkout at all
        base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ttbot"
    else:
        base = Path(common)
    root = base / "ttbot-live-lock"
    root.mkdir(parents=True, exist_ok=True)
    return root


def worktree_root(cwd: Path | None = None) -> Path:
    top = _git("rev-parse", "--show-toplevel", cwd=cwd)
    if top:
        return Path(top).resolve()
    return Path(cwd or Path.cwd()).resolve()


def _owner_id(cwd: Path | None = None) -> str:
    return str(worktree_root(cwd)).replace("\\", "/").rstrip("/").lower()


def _owner_label(cwd: Path | None = None) -> str:
    return worktree_root(cwd).name


# --------------------------------------------------------------------------
# the lock itself
# --------------------------------------------------------------------------

class LockBusy(RuntimeError):
    """Someone else is driving."""


def _held_dir(root: Path) -> Path:
    return root / "held"


def _holder_file(root: Path) -> Path:
    return _held_dir(root) / "holder.json"


def read_holder(root: Path | None = None) -> dict | None:
    root = root or lock_root()
    path = _holder_file(root)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # A half-written holder file is still a held lock; say so rather than
        # letting a parse error read as "free".  The stand-in is dated by the
        # file's OWN mtime, not by zero: a heartbeat of 0 is infinitely stale,
        # so the next agent along would break a hold that was written a second
        # ago.  With the mtime it ages exactly like a readable one -- respected
        # while it is fresh, breakable once nothing has touched it.
        try:
            stamp = path.stat().st_mtime
        except OSError:
            stamp = time.time()
        return {"owner": "<unreadable>", "label": "<unreadable>", "pids": [],
                "heartbeat": stamp, "acquired": stamp, "session_hold": True}


def _write_holder(root: Path, holder: dict) -> None:
    tmp = _held_dir(root) / "holder.tmp"
    tmp.write_text(json.dumps(holder, indent=2), encoding="utf-8")
    os.replace(tmp, _holder_file(root))


def journal(root: Path, event: str, holder: dict | None = None, **extra) -> None:
    row = {"t": time.time(), "when": time.strftime("%Y-%m-%d %H:%M:%S"),
           "event": event, "host": socket.gethostname()}
    if holder:
        row.update({k: holder.get(k) for k in ("owner", "label", "note", "left")})
    row.update(extra)
    try:
        with (root / "journal.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
    except OSError:
        pass


def _alive(pids) -> list[int]:
    try:
        import psutil
    except ImportError:
        return list(pids)                   # cannot tell: assume alive (safe)
    out = []
    for pid in pids or ():
        try:
            if psutil.pid_exists(int(pid)):
                out.append(int(pid))
        except (ValueError, TypeError):
            continue
    return out


def _break_if_stale(root: Path, holder: dict, log=print) -> bool:
    """True if the hold was abandoned and has been cleared."""
    if _alive(holder.get("pids")):
        return False
    age = time.time() - float(holder.get("heartbeat") or 0.0)
    if age < STALE_AFTER_S:
        return False
    log(f"live-lock: breaking a stale hold by {holder.get('label')} "
        f"({age / 60:.0f} min without a heartbeat, no process alive)")
    journal(root, "broken-stale", holder, age_s=round(age, 1))
    shutil.rmtree(_held_dir(root), ignore_errors=True)
    return True


def driving_pids(pids, *, exclude: set[int] | None = None) -> list[int]:
    """Which of ``pids`` are ALIVE and are actually driving the game.

    "Alive" is not enough to tell a supervisor apart from the shell that took a
    session hold and exited, and the difference is the whole of
    :func:`acquire`'s re-entrancy rule.
    """
    skip = set(exclude or ())
    try:
        import psutil
    except ImportError:                       # pragma: no cover - psutil is a dep
        return [p for p in _alive(pids) if p not in skip]
    out = []
    for candidate in _alive(pids):
        if candidate in skip:
            continue
        try:
            proc = psutil.Process(candidate)
        except Exception:
            # Not a process at all -- a stale pid, or a test's fake one.  It
            # cannot be driving anything, so it is not a rival.
            continue
        try:
            cmd = " ".join(proc.cmdline() or ())
        except Exception:
            # It EXISTS and will not say what it is.  Unreadable-but-alive on a
            # live holder is the case this guard is for, so it counts.
            out.append(candidate)
            continue
        if any(m in cmd for m in BOT_MARKERS):
            out.append(candidate)
    return out


def acquire(*, label: str | None = None, note: str = "", session_hold: bool,
            pid: int | None = None, cwd: Path | None = None,
            log=print) -> dict:
    """Take the lock, or raise ``LockBusy`` naming who has it.

    Re-entrant for the same worktree: the supervisor holds it and the bot it
    spawns joins the same hold rather than deadlocking against its own parent.

    **RE-ENTRANT FOR ONE RUN, NOT FOR ONE DIRECTORY** (2026-08-09).  The test
    used to be the owner alone, so ANY second process in the same worktree
    joined the hold -- which is the case the lock exists to prevent.  Live that
    day, two supervisor+bot pairs drove the same toon twice, and neither the
    lock nor ``running_bots`` said a word: the second pair joined a hold the
    first pair already had, and both runs then read the wreckage as their own
    steering.
    The rule the docstring always meant is ANCESTRY.  A hold may be joined when
    every live process on it is either my own ancestor (the supervisor that
    spawned me) or not a driver at all (the shell that ran ``live_lock
    acquire`` for a session hold and exited).  A live DRIVER that is nobody's
    parent of mine is a second run, and it is refused exactly like another
    worktree's.
    """
    root = lock_root(cwd)
    owner = _owner_id(cwd)
    pid = int(pid or os.getpid())
    for _ in range(2):
        try:
            _held_dir(root).mkdir()
        except FileExistsError:
            holder = read_holder(root)
            if holder is None:              # torn down between the two calls
                continue
            if holder.get("owner") == owner:
                mine = _ancestors(pid)
                rival = driving_pids(holder.get("pids"), exclude=mine)
                if rival:
                    raise LockBusy(
                        f"{describe(holder)} -- and pid {rival[0]} on that hold "
                        f"is a SECOND run in this same worktree, not this "
                        f"process's supervisor. Stop it first."
                    )
                holder["pids"] = sorted(set(_alive(holder.get("pids")) + [pid]))
                holder["heartbeat"] = time.time()
                holder["session_hold"] = bool(holder.get("session_hold")) or session_hold
                if note:
                    holder["note"] = note
                if label:
                    holder["label"] = label
                _write_holder(root, holder)
                return holder
            if _break_if_stale(root, holder, log=log):
                continue
            raise LockBusy(describe(holder))
        holder = {
            "owner": owner,
            "label": label or _owner_label(cwd),
            "worktree": str(worktree_root(cwd)),
            "commit": _git("rev-parse", "--short", "HEAD", cwd=cwd) or "?",
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD", cwd=cwd) or "?",
            "host": socket.gethostname(),
            "note": note,
            "pids": [pid],
            "session_hold": session_hold,
            "acquired": time.time(),
            "heartbeat": time.time(),
        }
        _write_holder(root, holder)
        journal(root, "acquired", holder, session_hold=session_hold)
        return holder
    raise LockBusy("the lock is being contended; try again")


def heartbeat(*, cwd: Path | None = None) -> bool:
    root = lock_root(cwd)
    holder = read_holder(root)
    if holder is None or holder.get("owner") != _owner_id(cwd):
        return False
    holder["heartbeat"] = time.time()
    _write_holder(root, holder)
    return True


def release(*, pid: int | None = None, drop_session: bool = False,
            note: str = "", left: str = "", cwd: Path | None = None,
            log=print) -> bool:
    """Give the lock back.  Only the owner may, and only fully when nothing of
    theirs is still running."""
    root = lock_root(cwd)
    holder = read_holder(root)
    if holder is None:
        return False
    if holder.get("owner") != _owner_id(cwd):
        return False
    pid = int(pid or os.getpid())
    holder["pids"] = [p for p in _alive(holder.get("pids")) if p != pid]
    if drop_session:
        holder["session_hold"] = False
    if note:
        holder["note"] = note
    if left:
        holder["left"] = left
    holder["heartbeat"] = time.time()
    if holder["pids"] or holder.get("session_hold"):
        _write_holder(root, holder)
        return False
    journal(root, "released", holder,
            held_s=round(time.time() - float(holder.get("acquired") or 0), 1))
    shutil.rmtree(_held_dir(root), ignore_errors=True)
    return True


def describe(holder: dict) -> str:
    held = time.time() - float(holder.get("acquired") or 0)
    beat = time.time() - float(holder.get("heartbeat") or 0)
    bits = [f"{holder.get('label')} ({holder.get('owner')})",
            f"held {held / 60:.0f} min", f"heartbeat {beat / 60:.0f} min ago"]
    if holder.get("note"):
        bits.append(f"-- {holder['note']}")
    if held > SOFT_CAP_S:
        bits.append(f"[over the {SOFT_CAP_S / 60:.0f} min soft cap]")
    return ", ".join(bits)


# --------------------------------------------------------------------------
# the check the lock cannot make: is a bot already running?
# --------------------------------------------------------------------------

def _ancestors(pid: int) -> set[int]:
    try:
        import psutil
        proc = psutil.Process(pid)
        return {pid} | {p.pid for p in proc.parents()}
    except Exception:
        return {pid}


def running_bots(exclude: set[int] | None = None) -> list[tuple[int, str]]:
    """Every OTHER process on this machine that is driving the game.

    Ancestors are excluded on purpose: the supervisor spawns the bot, so a bot
    that refused to start beside its own parent could never be supervised.
    """
    try:
        import psutil
    except ImportError:
        return []
    skip = set(exclude or ()) | _ancestors(os.getpid())
    found = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            pid = proc.info["pid"]
            if pid in skip:
                continue
            name = (proc.info.get("name") or "").lower()
            if "python" not in name:
                continue
            cmd = " ".join(proc.info.get("cmdline") or ())
            if any(m in cmd for m in BOT_MARKERS):
                found.append((pid, cmd))
        except Exception:
            continue
    return found


# --------------------------------------------------------------------------
# what the entry points call
# --------------------------------------------------------------------------

def guard(purpose: str = "", *, cwd: Path | None = None, log=print) -> None:
    """Refuse to drive the game unless this checkout may.

    Called from the entry-point shims and the supervisor.  It ACQUIRES on
    success rather than merely checking, so the ordinary
    ``python navigate_mission.py`` a human types is protected without anyone
    having to remember a second command -- an agent's longer session hold
    simply nests inside it.  Exits the process on refusal, because there is no
    safe partial version of "somebody else is driving".
    """
    if os.environ.get(BYPASS_ENV, "").lower() in {"off", "0", "no"}:
        log("live-lock: bypassed by $" + BYPASS_ENV)
        return

    others = running_bots()
    if others:
        pid, cmd = others[0]
        log("")
        log("live-lock: REFUSING to start -- a bot is already running on this "
            f"machine (pid {pid}).")
        log(f"           {cmd[:160]}")
        log("           Two runs drive the same toon.  Stop that one first, or")
        log(f"           set {BYPASS_ENV}=off if you are certain it is dead.")
        raise SystemExit(2)

    try:
        holder = acquire(note=purpose or " ".join(sys.argv[1:])[:200],
                         session_hold=False, cwd=cwd, log=log)
    except LockBusy as exc:
        log("")
        log("live-lock: REFUSING to start -- the game is held by " + str(exc))
        log("           Wait, or `python -m ttbot.live_lock status` to see the "
            "queue.")
        raise SystemExit(2)

    if holder.get("session_hold") and holder.get("owner") == _owner_id(cwd):
        log(f"live-lock: driving under this worktree's session hold "
            f"({holder.get('label')})")
    else:
        log(f"live-lock: held by {holder.get('label')} for this run")
    atexit.register(lambda: release(cwd=cwd, log=log))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _cmd_status(args) -> int:
    root = lock_root()
    holder = read_holder(root)
    print(f"lock:     {root}")
    print(f"you are:  {_owner_label()}  ({_owner_id()})")
    if holder is None:
        print("holder:   -- free --")
    else:
        mine = " (you)" if holder.get("owner") == _owner_id() else ""
        print(f"holder:   {describe(holder)}{mine}")
        print(f"          branch {holder.get('branch')} @ {holder.get('commit')}, "
              f"pids {holder.get('pids')}, "
              f"session hold {bool(holder.get('session_hold'))}")
    bots = running_bots()
    print(f"bot procs: {bots if bots else 'none'}")
    waiters = sorted((root / "waiters").glob("*.json")) if (root / "waiters").exists() else []
    for path in waiters:
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        print(f"waiting:  {row.get('label')} since "
              f"{time.strftime('%H:%M', time.localtime(row.get('t', 0)))} "
              f"-- {row.get('why', '')}")
    path = root / "journal.jsonl"
    if path.exists():
        rows = path.read_text(encoding="utf-8").strip().splitlines()[-args.tail:]
        print("--- journal ---")
        for raw in rows:
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            print(f"  {row.get('when')}  {row.get('event'):<14} "
                  f"{row.get('label') or ''}  {row.get('left') or row.get('note') or ''}")
    return 0


def _cmd_acquire(args) -> int:
    root = lock_root()
    deadline = time.time() + max(0.0, args.wait)
    while True:
        try:
            holder = acquire(label=args.label, note=args.why, session_hold=True)
        except LockBusy as exc:
            if time.time() >= deadline:
                print(f"BUSY: {exc}")
                _note_waiting(root, args.why)
                return 1
            time.sleep(10.0)
            continue
        _drop_waiting(root)
        print(f"acquired by {holder['label']} -- release with "
              f"`python -m ttbot.live_lock release --left \"...\"`")
        return 0


def _note_waiting(root: Path, why: str) -> None:
    (root / "waiters").mkdir(exist_ok=True)
    path = (root / "waiters") / (str(abs(hash(_owner_id()))) + ".json")
    path.write_text(json.dumps(
        {"t": time.time(), "label": _owner_label(), "owner": _owner_id(),
         "why": why}), encoding="utf-8")


def _drop_waiting(root: Path) -> None:
    path = (root / "waiters") / (str(abs(hash(_owner_id()))) + ".json")
    try:
        path.unlink()
    except OSError:
        pass


def _cmd_release(args) -> int:
    freed = release(drop_session=True, note=args.why, left=args.left)
    print("released" if freed else
          "session hold dropped, but something of yours is still running "
          "(see `status`)")
    return 0


def _cmd_heartbeat(args) -> int:
    ok = heartbeat()
    print("heartbeat" if ok else "not the holder")
    return 0 if ok else 1


def _cmd_steal(args) -> int:
    root = lock_root()
    holder = read_holder(root)
    if holder is None:
        print("nothing to steal -- the lock is free")
        return 0
    alive = _alive(holder.get("pids"))
    if alive and not args.force:
        print(f"REFUSED: {holder.get('label')} still has live processes {alive}. "
              "Talk to them, or --force if you know the machine is wedged.")
        return 1
    journal(root, "stolen", holder, by=_owner_label(), reason=args.why)
    shutil.rmtree(_held_dir(root), ignore_errors=True)
    print(f"stole the lock from {holder.get('label')} -- logged in the journal")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ttbot.live_lock",
        description="Who is allowed to drive the Toontown client right now.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("status", help="who holds it, who is waiting, recent history")
    p.add_argument("--tail", type=int, default=8)
    p.set_defaults(func=_cmd_status)

    p = sub.add_parser("acquire", help="take a session hold before a live test")
    p.add_argument("--why", default="", help="one line: what you are testing")
    p.add_argument("--label", default=None, help="defaults to the worktree name")
    p.add_argument("--wait", type=float, default=0.0,
                   help="seconds to keep retrying before giving up")
    p.set_defaults(func=_cmd_acquire)

    p = sub.add_parser("release", help="hand the game to the next agent")
    p.add_argument("--left", default="",
                   help="REQUIRED IN PRACTICE: the state you left the game in")
    p.add_argument("--why", default="", help="what you found")
    p.set_defaults(func=_cmd_release)

    p = sub.add_parser("heartbeat", help="say you are still using it")
    p.set_defaults(func=_cmd_heartbeat)

    p = sub.add_parser("steal", help="break an abandoned hold (logged)")
    p.add_argument("--why", default="")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=_cmd_steal)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
