"""Refuse to let a recording be SCORED before it has been WATCHED.

The failure this exists for, 2026-08-10.  A live run was scored out of
``telemetry.jsonl`` alone and written up as "204 poses threaded the Daisy
Gardens hedge maze, median clearance 3.00".  Reading the storyboard afterwards
showed the toon went *around* the maze: 147 of those 204 poses were on an upper
terrace at z 10 (the footprint test was plan-view and the playground is
split-level), the northbound run happened 266 poses east of the maze entirely,
and the run spent 61% of its life parked in IDLE -- printed at the top of
``run.md``, never read.  Two earlier claims the same evening failed the same
way.  Every one of them was a keyword search standing in for looking.

``/observe`` already says "read EVERY sheet in order"; the skill was invoked and
the shortcut taken anyway, which is why this is a hook and not a note.  The
harness runs it; the model cannot decide to skip it.

Three modes, one state file per session:

``--note-read``   PostToolUse/Read -- record that a storyboard sheet (or a raw
                  frame) of some recording was actually opened.
``--gate-bash``   PreToolUse/Bash  -- DENY a command that reads a recording's
                  telemetry when no sheet of that recording has been opened.
                  Pre rather than Post: the point is to stop the shortcut, not
                  to comment on it afterwards.
``--gate-stop``   Stop -- refuse to end a turn while some recording's telemetry
                  has been read and its sheets never were.  This is the backstop
                  for every route that is not a Bash command (inline python, the
                  Read tool, a subagent's summary).

A raw frame counts as looking, but NOT as a substitute for the sheets: the
sheets carry the model's belief beside the game frame, the pose trail, and the
state captions, and it was exactly those that would have caught all three
mistakes.  So a frame is reported in the refusal as partial credit and does not
clear the gate.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile

# ``recordings/20260810-165808-flight`` and friends.
RECORDING = re.compile(r"recordings[\\/]+(\d{8}-\d{6}[A-Za-z0-9_-]*)")
SHEET = re.compile(r"watch[\\/]+storyboard[\\/]+(sheet_\d+\.jpg|run\.md)", re.I)
FRAME = re.compile(r"rec_\d+\.(jpg|png)$", re.I)
# What counts as "scoring a run from telemetry".
TELEMETRY = re.compile(r"telemetry\.jsonl|events\.jsonl", re.I)


def state_path(session: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", session or "nosession")
    return os.path.join(tempfile.gettempdir(), f"claude-storyboard-{safe}.json")


def load(session: str) -> dict:
    try:
        with open(state_path(session), "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        data = {}
    data.setdefault("sheets", [])
    data.setdefault("frames", [])
    data.setdefault("telemetry", [])
    return data


def save(session: str, data: dict) -> None:
    try:
        with open(state_path(session), "w", encoding="utf-8") as fh:
            json.dump(data, fh)
    except OSError:
        pass


def recordings_in(text: str) -> list:
    return sorted(set(RECORDING.findall(text or "")))


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload))


def refusal(unwatched: list, data: dict) -> str:
    lines = []
    for rec in unwatched:
        base = f"recordings/{rec}/watch/storyboard"
        seen_frame = rec in data["frames"]
        extra = "  (you have opened a raw frame of it, which is not the sheets)" if seen_frame else ""
        lines.append(f"  - {rec}: read {base}/run.md, then EVERY sheet_N.jpg in order{extra}")
    return (
        "You are about to score a run you have not watched. The screen is ground "
        "truth; telemetry can only locate moments.\n"
        + "\n".join(lines)
        + "\n\nOn 2026-08-10 this exact shortcut produced three wrong published claims "
        "in one evening -- a maze traverse that went around the maze, a pose count "
        "that pooled two floors of a split-level playground, and a run reported as "
        "completed that spent 61% of itself parked. run.md names the parked time and "
        "the moments to zoom; the sheets show the game frame beside what the bot "
        "believed. Read them first, then come back to the numbers."
    )


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        payload = json.load(sys.stdin)
    except (ValueError, OSError):
        return 0
    session = str(payload.get("session_id") or "")
    data = load(session)

    if mode == "--note-read":
        path = str((payload.get("tool_input") or {}).get("file_path") or "")
        for rec in recordings_in(path):
            if SHEET.search(path) and rec not in data["sheets"]:
                data["sheets"].append(rec)
            elif FRAME.search(path) and rec not in data["frames"]:
                data["frames"].append(rec)
        save(session, data)
        return 0

    if mode == "--gate-bash":
        command = str((payload.get("tool_input") or {}).get("command") or "")
        if not TELEMETRY.search(command):
            return 0
        unwatched = [r for r in recordings_in(command) if r not in data["sheets"]]
        # Remember the intent even when allowed, so --gate-stop can backstop
        # the routes that never touch a Bash command.
        for rec in recordings_in(command):
            if rec not in data["telemetry"]:
                data["telemetry"].append(rec)
        save(session, data)
        if unwatched:
            emit({
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": refusal(unwatched, data),
                }
            })
        return 0

    if mode == "--gate-stop":
        unwatched = [r for r in data["telemetry"] if r not in data["sheets"]]
        if unwatched:
            # Clear them so a second Stop cannot deadlock the turn: the point is
            # to interrupt once, loudly, not to make the session unendable.
            data["telemetry"] = [r for r in data["telemetry"] if r not in unwatched]
            save(session, data)
            emit({"decision": "block", "reason": refusal(unwatched, data)})
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
