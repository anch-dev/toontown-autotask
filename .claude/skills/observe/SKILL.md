---
name: observe
description: Watch a recording to understand what the bot actually DID — storyboard-first, mechanical zoom rules, subagent delegation for search. Use before forming any hypothesis about behavior and again after any behavior change ships.
---

# Observing a run

Use this for every question shaped like "how did the run go", "improve
navigation in <zone>", "why did X happen", and on BOTH ends of a behavior
change. The screen is ground truth: telemetry may only locate moments, and
no conclusion about the game is valid until a pixel confirmed it.

## The procedure

1. **Pick the recording.** `ls recordings/` — newest matching the goal.
   A `-flight` suffix means ring-mode frames (~1 fps keyframes); no
   suffix means full 15 fps. Both are real runs. If the goal names a
   zone, pick the run whose `run.md` zone table includes it — remembering
   that table is the run's BELIEF and can be wrong.

2. **Storyboard it.**
   `.\venv\Scripts\python.exe -m tools.watch_incident recordings\<dir> --storyboard`

3. **Read `watch\storyboard\run.md` first, then EVERY sheet in order.**
   A five-minute run is ~6 images. Do not skip sheets to save context —
   skipping is exactly how behavior gets missed, and the whole tool exists
   because a bot can look healthy in telemetry while doing something
   visibly stupid.

4. **Zoom mechanically — these are rules, not judgment calls:**
   - every entry in run.md's **"Zoom these"** section (the command is
     provided per entry);
   - every cell whose caption shows a `!!` gap line, `RECOVER *`, `RESET`,
     or `FAILED` — zoom ±30 s around it, or from 30 s before until the
     state exits: for RESET and FAILED the interesting part is usually
     AFTER the transition (where the reset went, what the failure did
     next), not before it;
   - a `LOST` coordinate run over ~10 s OUTSIDE battle (battles hide the
     panel by design; a run that is 40% LOST does not need 30 zooms —
     zoom the longest non-battle runs and say the overall rate once);
   - `keys:none` in a DRIVING-ish state, or an identical pose across two
     or more cells while keys are held;
   - anything you cannot explain in one sentence — and for a moment that
     stays unclear after a normal zoom, re-zoom DENSE:
     `--around-ms <t_ms> --span 8 --cell-s 0.4 --map`.
   When a detail decides the question — reading the F1 bubble's Zone
   line, a building sign, a dialog — pull the full-resolution frame:
   `--frame-at <run_seconds>` copies the nearest raw frame into
   `watch/frames/`. Sheets show THAT something is on screen; the raw
   frame is what it says.
   And read a zoom's FIRST sheet as carefully as the one containing the
   event: the cause usually sits in the seconds before the flag, and the
   two most valuable finds in the trial runs both came from `sheet_0` of
   a zoom window, not from the flagged cell itself.

5. **Reading a cell** — left is the game frame (what HAPPENED), right is
   the model map (what the bot BELIEVED):
   - a circle in the yellow trail = looping; trail pressed against the
     region boundary = hugging or wedged;
   - hollow toon dot = stale or lost pose, not a current report;
   - `leg: <graph>` caption = the pose's zone differs from the leg's;
   - `pose off walkable - wrong zone?` = coordinate-frame mismatch — the
     run believes a zone the pose was never read in;
   - a frame that is one flat color = the camera is inside geometry
     (wedge/tunnel void); black = a door/tunnel transition;
   - the `>> gap ...` line summarizes what the machine saw BETWEEN this
     cell and the previous one (scene shifts, gross/net movement, state
     flips). `!!` means the machine already thinks you should zoom.

6. **Delegate search, keep judgment.** Spawn a subagent (background) for:
   - sweeps across many recordings ("find every Donald's Dock leg and
     list moments worth watching") — it returns POINTERS: recording,
     t_ms, one-line reason;
   - dense reads (`--storyboard --cell-s 2 --max-sheets 40`, ~30 sheets)
     of a single run that is the subject of the current feature work — it
     returns a narrative citing sheet paths.
   Then Read the 1–3 decisive sheets YOURSELF. Never adopt a subagent's
   conclusion about behavior you have not seen a frame of; a secondhand
   account of pixels is telemetry with extra steps.

7. **Report in behavioral terms**, time-ordered, every claim citing
   `recording / sheet_N.jpg / +T s`. Keep WHAT HAPPENED (frames) separate
   from WHAT THE BOT BELIEVED (maps/captions), and say plainly where they
   disagree — that disagreement is usually the finding.

## For a behavior change

Observe → hypothesize in behavioral terms → change → have the user run
the same scenario → observe the new recording the same way → state what
improved and what regressed, with before/after cells cited. A change
whose "after" storyboard nobody read is not verified.

## Cautions

- **Quiet is not fine.** A parked toon that should be driving IS the bug;
  detectors fire on noise, not on wrongful silence.
- Frames are ~1 fps in flight mode; the gap line is what watched the
  seconds between cells. Trust it to point, never to conclude.
- Wedge → RECOVER_STUCK → freed in seconds is ACCEPTED behavior; report
  it only when it loops or escalates (see memory/stall-recovery note).
- Regenerating a storyboard with different flags overwrites
  `watch\storyboard\`; regenerate with defaults when done experimenting.
