# Handover: X coordinate loses its minus sign

Observed live 2026-07-29, four independent reproductions across three bot runs.
**State of the problem only — the fix is yours to find.**

> **RESOLVED 2026-07-29 — see FAILURE_MODES.md FM-42.** The hypothesis below
> was close but the mechanism was simpler: the `(` never touches the minus —
> the X row's minus itself rasterises **5x3 px (aspect 1.67)** against the
> heuristic's `aspect >= 1.8`, on 933 of 1 061 negative-X rows in the
> recordings below (the passing 5x2 raster covers the other 128). The sign
> window is now classified (minus-bar / open-paren / anything-else→abstain),
> and a second mechanism found on the way — a drifted panel clipping the
> minus on the ROI border (`rec_46015859`) — abstains via a border-ink guard.
> All four evidence frames read correctly (the `-129.992` frame abstains on a
> pre-existing weak-glyph rejection, the preferred failure); adjacent-frame
> sign flips are 0 on all four recordings; fixtures in
> `tests/test_coordinate_detector.py::SignFlipFixtureTests`. The estate-strand
> observation (§3) remains open and untouched.

## Symptom

`coordinate_detector` intermittently reports the **X row of the F1 panel with the
wrong sign**: the panel prints `(-58.336` and the bot records `+58.336`. The
magnitude is always correct; only the sign is lost. It is not a transient
one-tick glitch — it persists in runs of tens to hundreds of consecutive ticks,
then flips back.

It is **X-specific**. X is the only row whose minus is preceded by the opening
bracket of the coordinate triple (`(-58.336`); Y and Z print a bare `-`, and H
prints `H: 89.043`.

## Evidence

Frame-vs-telemetry pairs. Read the PNG, compare to the `fix.raw.x` on the tick
with the matching `t_ms` in the same recording's `telemetry.jsonl`.

| recording | frame | panel shows | recorded `raw.x` | |
|---|---|---|---|---|
| `20260729-210642` | `rec_45551968.png` | `(-58.336` | `+58.336` | wrong |
| `20260729-210642` | `rec_45552062.png` | `(-61.177` | `-61.177` | correct |
| `20260729-210642` | `rec_45554000.png` | `(-101.074` | `+101.074` | wrong |
| `20260729-211423` | `rec_46022968.png` | `(-129.992` | `+130.716` (next tick) | wrong |

Two things those pairs settle:

* **It is not ROI framing.** Crop `(411,78)-(537,175)` (`filters.json`
  → `coord-detector`) from all three `210642` frames: the `(`, the `-` and every
  digit are fully inside the box, equally sharp, in the same place. The correct
  read and the wrong reads are visually indistinguishable at the crop level.
* **It is not the toon moving.** Ticks 683–740 of `20260729-210642` walk the
  magnitude smoothly `60 → 61 → … → 88`, and tick 688 reads `+64.024` sitting
  between `-64.024` and `-64.663`. Same geometry, opposite sign, adjacent frames.

### Rate

Adjacent-tick same-magnitude sign flips (a strict lower bound — it cannot see a
sustained wrong-sign run, which is the damaging case):

| recording | x | y | z | h |
|---|---|---|---|---|
| `20260729-210642` (5 619 ticks) | **28** | 8 | 14 | 0 |
| `20260729-143306` (14 102 ticks) | **5** | 6 | 25 | 0 |
| `20260729-111100` (41 201 ticks) | **10** | 10 | 17 | 0 |

X also abstains more than the other rows in the same recordings (x read 73% /
56% / 18% of ticks) — the same `(-` prefix may be costing reads as well as signs.

Script used: `scratchpad/signflip.py` (throwaway; re-derive it if you want it).

## Suspect location

`ttbot/perception/coordinate_detector.py:382`, inside `_numeric_row_slots`:

```python
minus = any(
    h <= 8
    and w / max(h, 1) >= 1.8
    and 0 <= cursor - (x + w) <= 4
    for x, y, w, h, _ in row
)
```

The minus is inferred from a short, wide connected component sitting 0–4 px left
of the leftmost integer digit. On the X row the `(` is the glyph immediately left
of the `-`. Anything that makes those two touch, or that pushes the `-`'s
component outside the height/aspect/gap window, silently yields `minus = False`
rather than an abstention. Stated as a hypothesis, not a diagnosis — verify it
against the four frames above before changing anything.

## Why it matters (the downstream cascade, all observed live)

A wrong-sign X mirrors the toon's position across the Y axis. Nothing downstream
notices, and the failure is silent and total:

1. **Steering inverts.** Run 1's leg had `remaining` climb 120 → 282 units over a
   whole leg while the bot believed it was closing. It drove the toon into the
   Trolley.
2. **Off-graph.** The mirrored pose sat 62 units off `ttc` (max 45) →
   `PLAN_FAILED` → `localization_recovery` wiggled twice → escalated to RESET.
3. **RESET stranded the toon at the estate.** No *Back to Playground* button, so
   the FM-31 Go Home detour fired, the toon teleported to the estate, and the
   handler then reported `book reset failed: already in a playground and Go Home
   did not teleport` — the teleport plainly happened (frame shows "Attaboy
   Johnson's House", Zone 116664). Worth a separate look; it may be its own bug
   or just collateral.
4. **Unbounded loop.** The estate is not graphed, so every plan failed 62 units
   off → RECOVER_LOCALIZATION → RESET → "resuming after reset (n/3)" → same
   failure. `auto` re-read the task list and re-started the same task each lap.
   It ran ~4 laps and never got out; a human had to move the toon.
5. **Dead reckoning hides it rather than catching it.** `coord-lock 52% (reckon
   48%), teleports 100` in one perf window. `_is_teleport` correctly refuses the
   120-unit sign flip — but a refusal neither re-anchors nor restarts the runway,
   so after `max_seconds` the wrong sign wins, exactly the FM-33 mechanism in
   CLAUDE.md. The bridge converted a hard, obvious error into a slow, invisible one.

## What "solved" should look like

* The four frames above read with the correct sign, and the fix is validated on a
  larger hand-checked set — not just those four. Build it from the recordings
  named above by pulling frames where `raw.x > 0` on TTC playground ticks.
* Y, Z and H reads do not regress. `tools/evaluate_dead_reckoning.py` and the FM
  regression recordings (`20260722-025914`, `-034922`, `-042637`) still pass.
* Prefer abstention to a wrong sign. Every consumer already treats a missing fix
  as "keep the last reading"; none of them can survive a mirrored one. If the
  `(`/`-` pair is ambiguous, saying nothing is the correct answer.
* Consider whether a sign flip is detectable downstream at all — a 120-unit
  single-tick jump with an unchanged magnitude is a very distinctive signature,
  and right now nothing in the stack tests for it.
