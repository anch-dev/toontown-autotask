# Task-panel reader (M3)

`task_reader.py` reads the End-key task view into structured `Task` objects.
`task_vocab.py` is the closed-vocabulary registry. `test_task_reader.py`
holds the goldens for every image in `reference_ui/tasks/` and a backend
bake-off (`python test_task_reader.py --bakeoff`).

## CLI

```
.\venv\Scripts\python.exe task_reader.py <image> [--debug-output out.png] [--backend auto|ocr|render]
.\venv\Scripts\python.exe task_reader.py --harvest-headers   # regenerate task_header_templates/
```

Full 800x600 frames with red slot digits are read in panel mode
(`read_task_panel`); anything else is treated as card crops
(`extract_cards` + `parse_card`).

## Pipeline

1. **Slot ROIs** anchored on the red circled slot digits (13x13 px
   saturated red disks on a fixed grid), column-major slots 1-4.
2. **Card normalization**: parchment-region crop, projection-profile
   deskew (handles the rotated reference cards), resize to width 464.
3. **Line finder**: dark ink inside the card region; scroll-curl/roll
   shading removed by stroke-shape + region-boundary + "row of letter
   components" filters; row bands split at weak valleys; segments split at
   column gaps. Icon portraits (saturated squares) and the red slot digit
   are masked out. The "N of M defeated" text is found like any line.
4. **Header**: matched against the five slab-font templates in
   `task_header_templates/` (harvested from the reference images — the
   slab font ships only as a Panda3D .bam, so it cannot be re-rendered
   with Pillow). Structure overrides: green card body → COMPLETE,
   "from:" between icons → RECOVER, "Return to:" → COMPLETE.
5. **Text reading** (`TextReader` interface):
   - `PaddleOcrReader` — **PRIMARY**. True OCR per line, then fuzzy
     snapping onto the closed vocabulary for closed fields only. Lazy
     import: everything else works without PaddleOCR installed.
   - `RenderedLineReader` — optional secondary (dormant): candidates
     rendered in `fonts/impress-bt.ttf` (the game's GUI font — verified:
     0.94 TM score vs 0.32 for the nametag font) + per-digit templates.
     Only consulted when OCR+snap leaves a *closed* field unsure.
6. **Parse** into `Task`: kind (`VISIT` / `DEFEAT_COG` / `RECOVER` /
   `DEFEAT_BUILDING` / `COMPLETE`), target fields, `progress (n, m)`,
   `Location` (building / street / playground / anywhere-flags),
   per-field + overall confidence, `raw_lines`.
   `DEFEAT_BUILDING` parses but carries `supported=False`.

### Open vs closed vocabulary

Closed (snapped): headers, 32 cog names + plurals, playgrounds, streets,
cog HQs, location literals, "N of M &lt;verb&gt;", "Level K+ Cogs/Skelecogs",
"K+ Story [Dept] Buildings", plus **building names harvested from
graphs.json door nodes** (partial, grows as streets get graphed; snapped
only on a decisive >=85 fuzzy match).

Open (RAW OCR text, listed in `Task.raw_fields`, non-actionable): NPC
names, recover-item names, COMPLETE-card task summaries, and buildings
not yet in graphs.json.

## Bake-off (per-line exact matches, all reference images)

| card                       | ocr-raw | ocr+snap | render |
|----------------------------|--------:|---------:|-------:|
| wanted_bloodsuckers        | 4/4     | 4/4      | 3/4    |
| recover_key                | 4/5     | 4/5      | 3/5    |
| defeat_buildings           | 4/5     | 4/4      | 1/4    |
| visit_blake_ice            | 4/5     | 5/5      | 2/5    |
| examples0 (4 WANTED cards) | 16/16   | 16/16    | 6/16   |
| complete_trolley (800x600) | 2/7     | 5/7      | 4/7    |
| **TOTAL**                  | 34/42   | **38/41**| 19/41  |

PaddleOCR + snapping is the primary: every **closed** field (headers, cog
names, counts, levels, locations, progress) is correct on every card.
Its 3 misses are open-vocab tiny captions at native 800x600
("Rid8 On The Trolley", "HQOfficer") and a genuinely blurry plural
("Legal Eagle" for "Legal Eagles" — canonical cog identical either way).
Rendered matching materially loses (19/41) and stays a dormant secondary.
~100-135 ms per card with OCR on this machine.

## Hard-won environment note

`paddle` and `torch` in this venv bundle **incompatible cuDNN 9 builds**;
whichever imports second dies with `WinError 127`. `paddleocr`'s paddlex
dependency imports torch at package-import time, which poisons paddle.
`PaddleOcrReader._import_paddle_first()` therefore imports `paddle`
first and then blocks `torch` (`sys.modules['torch'] = None`) before
importing `paddleocr`. Consequence: **the task-reader process cannot use
torch**; cog detection already uses ONNX, so the bot loop is unaffected.
If torch was already imported by the host process, PaddleOCR reports
unavailable and the reader degrades to rendered-line matching.

## Realms → TTR calibration TODOs

The two 800x600 PNGs are Toontown **Realms** captures (user-confirmed
pixel-accurate to TTR's End-key view), but per MILESTONE.md M3 every
exact number below deserves re-verification on a real TTR capture at the
bot's resolution:

- **Slot marker grid**: centres (169,173), (444,173), (169,353),
  (444,353) at 800x600; 13 px disk; grid tolerance 14 px; red HSV gates
  (`_red_marker_mask`). All scale linearly with frame size.
- **Card offset/size from marker**: (-27,-40), 240x186.
- **Occupancy signals**: blank-scroll art (Realms scrolls have heavy
  roll shading — occupancy deliberately keys on icon/green-body/bar
  presence, not ink fraction); COMPLETE-card green tint thresholds;
  progress-bar hue/sat gates.
- **Header templates**: `complete.png` is harvested from a Realms
  capture; `wanted/recover/defeat/visit` come from TTR-style goldens.
  Re-run `--harvest-headers` against TTR captures once available
  (update `_HARVEST_SPEC`).
- **Icon saturation gate** (s>=90) and caption geometry at 800x600.
- Whether TTR's End view uses the same column-major slot numbering and
  red circled digits at all.

## Known gaps

- NPC-name and item-name vocabularies do not exist (by design); those
  fields are raw OCR text in `raw_fields`. Task→destination resolution
  for VISIT tasks must match `location.building`/street against
  graphs.json instead of trusting `npc`.
- The two-card overlap golden (`25-10-11_...webp`) is parsed via manual
  per-card crops in the tests; `extract_cards` does not split scrolls
  that physically overlap (never happens in the real End-key view).
- Multi-frame agreement is the caller's job; the reader is deterministic
  per frame.
- Tiny 800x600 caption OCR wobbles (see bake-off); a caller needing the
  COMPLETE-card summary exactly should upscale or cross-check frames.
