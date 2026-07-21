# Failure-mode catalogue (M1)

Observed failure modes from stress runs, with status. Add entries as runs
surface them; close them with a mitigation and how it was verified.

## FM-1: heading frozen for long stretches in dry-run logs — CLOSED, not a bug

**Seen:** 2026-07-21, dry run `--target "Shortle Cafe"` on `loopylane`:
heading fixed at 183.5° for ~12 s while the x/y trace curved through turns.
**Resolution (user):** expected and normal — the toon was sprinting, which
moves without the heading changing. Bot-driven runs don't sprint, so this
pattern in a driven run would still be suspicious; in manually-walked dry
runs it is noise, not a heading-OCR fault.
