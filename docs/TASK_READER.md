# Task-panel reader (M3)

`ttbot/tasks/task_reader.py` reads the End-key task view into structured `Task` objects.
`ttbot/tasks/task_vocab.py` is the closed-vocabulary registry. `tests/test_task_reader.py`
holds the goldens for every image in `reference_ui/tasks/` and a backend
bake-off (`python tests/test_task_reader.py --bakeoff`).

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

   The icon mask is **hole-filled**: what is saturated is the coloured backing
   square, and the portrait on it need not be — a Cashbot's grey head leaves
   56% of its square below the gate, dropping the whole icon under the area
   test. A missed icon is not a cosmetic miss: its dark pixels become text ink,
   and on the two-card capture they merged with the `from:` label into one
   67-row band that the line finder discards as taller than `BAND_H_MAX`,
   costing the card the label that says what kind it is (FM-27).
4. **Header**: matched against the slab-font templates in
   `task_header_templates/` (harvested from the reference images — the
   slab font ships only as a Panda3D .bam, so it cannot be re-rendered
   with Pillow). It is a *tie-breaker*, not the authority: the green card body
   and the icon-band label decide the kind first, and the templates are then
   asked only what those leave open (see "Which kind a card is" below).
5. **Text reading** (`TextReader` interface):
   - `PaddleOcrReader` — **PRIMARY**. True OCR per line, then fuzzy
     snapping onto the closed vocabulary for closed fields only. Lazy
     import: everything else works without PaddleOCR installed.
     The engines are **process-wide singletons** (serialized on
     `_engine_lock`) that `book_reset.PaddleLocationOcr` rides too — it
     used to build a second, identically-configured pipeline. The build +
     first predict measured **11.2 s** (2026-08-03), which lazy loading
     paid inside the first book trip that OCRed anything, with the book
     open over the F1 panel; `navigate_mission` now pre-builds via
     `PaddleOcrReader.warm_up()` on a background thread at startup
     (`--no-ocr-warmup` restores first-use). See "OCR engine speed" below
     for the det/rec split that took a warm card parse from ~10 s to
     under half a second.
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

**A RECOVER card's `from:` caption has its own list**
(`vocab.cog_source_candidates()`): the WANTED target language minus the count,
plus the definite article the game prints on the generic and department forms
(`The Cogs`, `The Sellbots`) and never on a specific suit (`Legal Eagles`).
Read against the suit names alone — which cannot say "any cog" — the commonest
recover card of all snapped onto `Big Wigs` (FM-24). `_parse_cog_source` strips
the article (except on `The Mingler` / `The Big Cheese`, whose *names* start
with one) and runs the rest through `_parse_target`, so generic / department /
level-gated / specific all land in the fields `task_resolver` already reads.
The field is set only on an `ocr+snap`: a *guessed* suit name is worse than
none, because it picks the street by that suit's department and arms homing on
that one name.

**VISIT, COMPLETE and DELIVER** all claim the body lines above the recognised
locations as the building name (`claim_building`). COMPLETE did not, so a task
handed in at a named building — the majority of them — resolved to "the card
names nowhere to turn it in" (FM-25).

### Which kind a card is

The **icon-band label** decides, not the heading: it names what the right-hand
portrait is *for*, so it identifies the kind outright (`LABEL_KINDS`).

| label        | kind               | icons                      |
|--------------|--------------------|----------------------------|
| `from:`      | `RECOVER`          | item ← cog it drops from   |
| `to:`        | `DELIVER`          | item → NPC to carry it to  |
| `Return to:` | `COMPLETE`         | summary → NPC to hand in   |
| `by:`        | `RECOVER_ACTIVITY` | item ← activity ("Fishing")|
| *(none)*     | header decides: `WANTED` / `DEFEAT` / `VISIT` | |

A pale-green poster is `COMPLETE` whatever it says, and wins over the label.

`RECOVER_ACTIVITY` is headed **RECOVER** and laid out exactly like a cog
recover (`KIND_HEADING`), so the label is the *only* thing that separates them.
Reading the kind is what routes it: an unrecognised `by:` card is a cog recover
whose source snapped onto nothing, which is a *generic* hunt, and sends the toon
to farm a street for an item no cog carries.

**Which activity decides whether the card is runnable**, so `supported` is set
*after* the activity is read, not before. `vocab.SUPPORTED_ACTIVITIES` is the
short list of activities the bot can actually do — today just `Fishing`
(2026-08-03, FISHING.md) — and it is deliberately separate from
`vocab.ACTIVITIES`, the words the reader RECOGNISES: a word the reader knows is
not a task the bot can do, and a new activity must be implemented before it is
accepted rather than merely spelled.

The `HeaderClassifier` is therefore asked the **narrowest question the rest of
the card leaves open**: one word to corroborate when the label already settled
the kind, otherwise the three `UNLABELLED_HEADERS`. It is a weak matcher — the
slab font ships only as a Panda3D `.bam`, so the templates are harvested pixels
and their scores separate by hundredths — and adding a sixth word (DELIVER) to
an unrestricted six-way vote was enough to outscore DEFEAT on the DEFEAT
fixture, 0.411 to 0.405. The fix is the narrower question, not a better matcher
(`test_task_reader.TestHeaderClassifier` pins both halves).

A **VISIT** card is where the narrower question runs out: it is not green, has
no bar and prints no label, so the header *is* the kind and there is nothing
left to corroborate it. That made it a coin flip (FM-44) — a second capture of
an already-passing card read `DEFEAT_COG`, VISIT 0.3582 to DEFEAT 0.3596, the
two header strips differing by 45 pixels of 3060. Two things came out of it:

* **A template must be harvested at the aspect it is matched on.** VISIT's was
  cut from a Realms webp as the tail of a strip with a neighbouring card's
  corner merged in — 98x38 for a word whose ink is 102x30. `HeaderClassifier`
  scales by HEIGHT alone, so it rendered 0.60 of a real strip's width and could
  only match a piece of the word. From the book poster it scores 0.755.
* **`COVERAGE_FLOOR`** (0.70): a candidate that spans the strip is preferred
  over one that does not. Height-only scaling leaves the correlation blind to
  how much of the word a template explains, and a full-width VISIT template
  lifted VISIT on every other card by 0.06–0.11 — enough to beat DEFEAT on its
  own fixture. Over every fixture the true word covers 0.74–1.03 of its strip
  and the wrong words that outscore it cover 0.42–0.67. It is a *preference*:
  a strip with junk merged in has no candidate that spans it, and there the
  width says nothing.

Still missing: a **margin test**. `parse_card` takes the argmax however close
the top two are, which on an unlabelled card is the whole decision.

`DELIVER` is a `VISIT` carrying something: item caption left, NPC right, the
same building/street/playground block underneath, so it resolves to the same
DOOR, plans the same mission and runs the same INSIDE phase — handing the item
over is part of the NPC conversation, which is the user's half either way.

## The live source: the Shticker book's ToonTasks page

The End-key view this module was written against does not exist in TTR. Live
tasks are read off the book's ToonTasks page (5th tab), by
`live_task_reader.read_tasks_via_book()` / `book_reset.survey_book()`. Only
*locating* the cards differs; `normalize_card` / `parse_card` are unchanged.

- **`detect_task_cards(frame)`** finds the posters by colour. Two bands, not
  one: a live task's poster is cream (`CARD_HUE`/`CARD_SAT`) and a **finished**
  task's is pale green (`DONE_HUE` 38–60, `DONE_SAT` 35–130 — measured H 42–55,
  S 61–92, V 147–236 on `reference_ui/tasks_book/toontasks_1_complete.png`).
  The band is kept tight because playground grass sits at H ≥ 59, and a
  `CARD_SOLIDITY_MIN` gate drops rings and speckle: a poster fills its bounding
  box 0.85, the book's own green border 0.04.
- **`page_title_score(frame, text)`** is how the bot knows it is *on* the page.
  Every book page prints its name at the top of the spread in the GUI font, so
  the title is rendered from `impress-bt.ttf` and template-matched over a scale
  sweep inside `PAGE_TITLE_ROI_FRAC`. Measured: ToonTasks page **0.94**, gag
  page 0.33, map page 0.31, battle 0.34, street 0.34 — `PAGE_TITLE_ACCEPT` 0.60
  sits in the middle of that gap. 2.5 ms/call.

  Counting posters instead (what `is_tasks_page` used to do) conflates "empty
  page" with "the tab click never landed", and before `DONE_HUE` it also made a
  **completed** task look like an empty page: the tab was then clicked until the
  retries ran out and the reader returned nothing. See MILESTONE.md item 11.
- **`classify_posters(frame)`** (2026-08-02) labels each detected poster green
  or cream — a per-box `DONE`-band fraction against
  `COMPLETE_POSTER_GREEN_FRAC` 0.30 (measured 0.79–0.80 green vs ≤ 0.013 cream
  on every fixture). Pure CV, no OCR: it is the completion *census* behind
  `live_task_reader.read_tasks_via_book_ex`'s `quick_probe`, which lets the
  believed-complete verification say "done" the moment the page is captured
  instead of after (or dependent on) the parse. The rule its consumers must
  keep: **all-green means done, but any cream poster makes colour
  inconclusive** — `1_of_3_defeated.png` is a user-completed task's green card
  sitting above the bot's still-running cream hunt.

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

## OCR engine speed (2026-08-03)

All numbers on the CPU paddle wheel, warm engines, this machine. Three
configurations were bake-off'd on the 9 goldens plus the HQ picker
(`fail_task_picker_failed_to_read.png`, 3 WANTED cards force-parsed) and
the `tasks_book/` pages — **every variant scored 41/41 golden lines and
9/9 kinds**, so the swap cost nothing measurable in accuracy:

| configuration                 | goldens total | picker (3 cards) | 2-card book page |
|-------------------------------|--------------:|-----------------:|-----------------:|
| server det + mobile rec (old) | 87.9 s        | 31.1 s           | 19.1 s           |
| mobile det + mobile rec       | 13.2 s        | 3.6 s            | 2.9 s            |
| **rec only (no detection)**   | **3.5 s**     | **1.4 s**        | **0.5 s**        |

What shipped: `raw_text` runs **recognition alone**
(`en_PP-OCRv5_mobile_rec` via `paddleocr.TextRecognition`) — the card
parser's own line finder already located every strip, so the pipeline's
detection stage was re-finding a known single line at ~10x the cost. The
full det+rec **pipeline** is kept (det swapped to `PP-OCRv5_mobile_det`,
4-9x faster than the server det it defaulted to) for the one caller whose
ROI genuinely holds several lines to find: `book_reset`'s location box
(forced-OCR location golden: 6.1 s → 1.6 s, same answer). A rec predictor
that cannot build or ever throws demotes `raw_text` to the pipeline path
permanently (`_rec_broken`); both engines are singletons behind
`_engine_lock` and both are pre-built by `warm_up()`.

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

## Integration status (2026-07-24)

The reader is frame → Task only; **nothing presses End or feeds it live
captures yet**. Nothing outside `tests/test_task_reader.py` imports it. The
missing glue for live use: press End (the runtime already drives
pyautogui), capture, wait until `detect_slot_markers()` fires (that IS
the panel-present check), `read_task_panel()`, press End to close.
Constraint: the reading must happen in a **torch-free process** (see the
environment note below); the bot loop itself is ONNX-only, so a same-
process call is fine as long as torch stays unimported.
Task → destination resolution (Task → graphs.json street/building) is
not started.

## Realms → TTR calibration notes

The two 800x600 PNGs are Toontown **Realms** captures. **2026-07-24:
user confirms Realms graphics are identical to TTR — that is why they
were used.** The client-mismatch concern is retired; constants below are
trusted. What remains is a cheap one-shot sanity check on a live TTR
End-key capture at the bot's resolution (states or rendering paths the
reference set simply never showed):

- **Slot marker grid**: centres (169,173), (444,173), (169,353),
  (444,353) at 800x600; 13 px disk; grid tolerance 14 px; red HSV gates
  (`_red_marker_mask`). All scale linearly with frame size.
- **Card offset/size from marker**: (-27,-40), 240x186.
- **Occupancy signals**: blank-scroll art (Realms scrolls have heavy
  roll shading — occupancy deliberately keys on icon/green-body/bar
  presence, not ink fraction); COMPLETE-card green tint thresholds;
  progress-bar hue/sat gates.
- **Header templates**: `complete.png` is harvested from a Realms
  capture; `wanted/recover/defeat` come from TTR-style goldens and
  `visit/deliver` from live TTR book pages (FM-44 — a template harvested at
  the wrong aspect scores like a piece of its own word). Re-run
  `--harvest-headers` against TTR captures once available (update
  `_HARVEST_SPEC`), and check the coverage figures in
  `test_tasks_book.HeaderTemplateCoverageTests` afterwards.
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

## Live provider + injection + resolution (wave-2 task-pipeline)

Three new modules turn "frame → Task" into "task → where to go", plumbed into
`MissionRunner` through the `TaskProvider` protocol (`ttbot/tasks/task_provider.py`: `poll()`
returns the next Task idempotently, `ack(task)` consumes it). The runner polls a
provider while IDLE.

### `ttbot/tasks/scripted_tasks.py` — inject a Task from a JSON file

`ScriptedTaskProvider(path)` watches a JSON file and delivers the tasks in it.
Wired via `navigate_mission --inject-task <path>` (registered in the integration
seam). `task_to_json` / `task_from_json` are exact round-trip helpers, so a
task read live can be dumped and re-injected offline.

**JSON schema** (mirrors the `Task`/`Location` dataclasses; every field optional
except `kind`, omitted fields take dataclass defaults). A file may hold a single
object `{…}`, a list `[…]`, or `{"tasks":[…]}`:

```json
{
  "kind": "DEFEAT_COG",          // VISIT|DEFEAT_COG|RECOVER|DEFEAT_BUILDING|COMPLETE
  "npc": null, "cog": "Bloodsucker", "item": null, "summary": null,
  "count": 6, "min_level": null, "stories": null, "dept": null,
  "progress": [2, 6],            // [n,m] or null
  "location": { "building": null, "street": "Loopy Lane", "playground": null,
                "anywhere": false, "any_street": false,
                "any_neighborhood": false, "toon_hq": false },
  "slot": 1, "supported": true, "confidence": 1.0,
  "field_confidence": {}, "raw_lines": [], "raw_fields": []   // set<->list
}
```

**File lifecycle**: `poll()` reloads only on mtime change and returns the head
without consuming; `ack()` drops the head and, when the queue drains, renames
the file to `<path>.consumed` (numbered on collision) so a fresh drop at the same
path is picked up. A malformed file is renamed `<path>.invalid` and `poll`
returns None. Rewriting the file replaces any un-acked tasks. See
`scenarios/example_injected_task.json`.

**Nothing about a load is silent any more** (2026-08-07). A provider handed a
path that is not there loads nothing, the picker offers the book's tasks
instead, and the run is indistinguishable from one that ignored the flag —
which is exactly how a mistyped path reads, and it printed not one word:
`--inject-task inject_10_cogs_punchline.json` run from the repo root, for a
file that lives in `scenarios/`. Three things now say so.

* **`--inject-task` is READ AT STARTUP**, before anything is built and by
  `tasks_from_document` directly rather than through the provider (whose
  reload would rename a file it cannot parse — right for a drop watched
  mid-run, wrong for a check that should leave the user's file alone). A
  missing or unparseable path is `parser.error`, the same "resolve everything
  before a key is pressed" rule the leg targets follow; a file that parses to
  **zero** tasks only warns, since an empty document is how a run is armed for
  a task dropped later. A good one prints what it loaded.
* **Every reload logs** — the count, or the failure and where the file was
  moved to, or the `.consumed` rename. That rename matters: it renames the
  user's file, a checked-in `scenarios/*.json` included, so the same command
  run a second time finds nothing there.
* **An unknown key is named** (`unknown_keys`). The schema is closed and
  unknown keys are dropped, which is right and was silent: `"level": 3` next
  to a `count` looks exactly like the `min_level` that was meant, and the hunt
  then carries no floor at all. `_`-prefixed keys are the comment convention
  (`_about`, `_run`) and are exempt. A test asserts every shipped scenario is
  clean.

The field list above is **closed and unknown keys are dropped silently**, so a
hand-written `"level"` / `"type"` parses fine and means nothing. Cog level is
`min_level` — a floor (`"Level 5+ Cogs"`), never an exact level — and cog type
is the department, said either as a plural in `cog` (`"Cashbots"`, what the card
prints) or as `dept` beside a generic cog word (`"cog": "Cogs", "dept":
"Cashbot"`); beside a *named* cog the resolver derives it and `dept` is ignored.
Either form picks the street by suit split when `location.street` is omitted and
arms homing on that department's eight cog **names**, never on the department
word — `task_resolver.homing_spec`, FM-14. The example file works all four
shapes.

### `ttbot/tasks/live_task_reader.py` — the End-key glue

`LiveTaskProvider(capture_fn, key_press_fn, sleep_fn=…, clock_fn=…, reader=…)`:
on `poll()` it presses End, captures until `detect_slot_markers` fires (timeout
`panel_timeout`, one retry), `read_task_panel`s the frame, presses End to close
and verifies the panel is gone, then returns the first occupied slot's Task (all
`SlotReading`s on `last_slots`). `poll` is idempotent (the read is cached until
`ack`) and a `read_cooldown` throttles End presses so an IDLE runner polling
every tick cannot spam the key. No keys are pressed at import/construction — only
inside `poll`. The reader stays **torch-free** (task_reader/OCR imported lazily;
paddle loads first only when OCR actually runs). Caller contract: the toon must
be stationary with no movement key held — guaranteed by IDLE (controls disabled).

### `ttbot/tasks/task_resolver.py` — Task → destination

`resolve(task) -> ResolvedDestination`. Fields: `resolvable`, `target_kind`
(`DOOR`/`COG`/`TUNNEL`/`NONE`), `playground`, `street` (graphs.json key),
`street_name`, `door_node`, `building`, `cog_spec` (`CogSpec(name, dept,
min_level, count)`), `reason`, plus `describe()` for the dashboard target panel.

Rules:
- **VISIT**: map `location.street` → graph key (`"Loopy Lane"`→`loopylane`);
  fuzzy-match `location.building` (rapidfuzz `fuzz.ratio`, cutoff 78, the
  task_vocab convention) against that graph's non-placeholder door-node
  `building` names → `DOOR` + node id. No street but a building → search every
  graphed street. Missing building or ungraphed street → `resolvable=False`.
- **DEFEAT_COG / RECOVER**: honor a pinned `location.street`; otherwise pick the
  best Toontown Central street for the cog's department from
  `street_cog_spawns.json` (cog→dept from the fixed 32-suit table). If the chosen
  street isn't graphed → `resolvable=False` with the street still named.
- **COMPLETE / DEFEAT_BUILDING / unknown** → `NONE` with a reason. `TUNNEL` is a
  reserved kind, not yet produced.

### `street_cog_spawns.json` — TTC suit splits (source-noted, 2026-07-24)

Roaming-cog department split per Toontown Central street (sums to 100):

| street          | Sellbot | Cashbot | Lawbot | Bossbot | graphed |
|-----------------|--------:|--------:|-------:|--------:|---------|
| Loopy Lane      | 10 | 10 | **70** | 10 | yes (`loopylane`) |
| Silly Street    | 25 | 25 | 25 | 25 | no |
| Punchline Place | **40** | **40** | 10 | 10 | no |

Normal street cog levels are 1–3 on all three (field office → a stray level-4
Sellbot; invasions → 1–8; not encoded). Only Loopy Lane is graphed, so Sellbot/
Cashbot/Bossbot-dominant tasks currently resolve to a named-but-ungraphed street.
The `Task`-prompt hint "≈40% Lawbot" for Loopy Lane was an approximation; the
sourced TTR value is 70%. Sources: toontownrewritten.wiki street pages +
StrategyWiki Toontown Central Info.
