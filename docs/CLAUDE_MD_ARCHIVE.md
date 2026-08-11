# CLAUDE.md

Vision-driven bot for Toontown Rewritten on Windows. Everything is read off
the screen (dxcam capture, OCR of the F1 coordinate panel, YOLO nametag
detection, template-matched UI text) and driven by synthetic keys/clicks.
No memory reading or injection, ever.

## Environment & commands

- Python: always the venv — `.\venv\Scripts\python.exe` (PowerShell).
- **paddle/torch import order is load-bearing**: torch MUST be imported
  before paddle (their cuDNN builds clash; the loser dies with WinError
  127). navigate_mission gets this right because `CogPipeline` is built
  first. paddle is the CPU wheel (`paddlepaddle` 3.3.1) and needs
  `enable_mkldnn=False` — its oneDNN path cannot run PP-OCRv5 detection and
  fails to *empty text*, not to an error. Nothing on the driving path needs
  paddle at all.
- Tests: **no pytest installed** — use unittest, from the repo root:
  `.\venv\Scripts\python.exe -m unittest discover -s tests -t . -p "test_*.py"`
  (**2 647 tests in ~39 s**, 16 skipped without GPU/model files, measured
  2026-08-06. Three failures are KNOWN-BROKEN inherited state, not regressions:
  `test_corridor_steering` imports `corridor_geometry`, which only exists on
  the `corridor-field` branch — `ttbot/navigation/corridor_steering.py` is
  likewise imported by nothing and is dead with it; and two
  `test_navigate_street` graph assertions predate graph edits in `graphs.json`.
  **`test_navigation_visualizer` was the fourth and is now a live test file**
  (2026-08-07): it had been failing at IMPORT on `FRAME_TOON_ANCHOR`, and the
  whole file tested a steering-decision overlay — `SteeringDecisionVisual`,
  `_draw_frame_steering_decision` — that no longer exists anywhere in `ttbot`
  or `tools`, so there was nothing to restore and it now covers the map
  column's viewport and model-only drawing instead).
- Live runs need the game + GPU and are done by the user. Claude verifies
  offline via recordings: `python -m tools.replay_recording <dir>
  [--rerun|--view|--export-annotated]`.
- **Repo layout** (2026-08-05). Everything the bot runs lives in the `ttbot`
  package, one folder per feature — `capture`, `perception`, `navigation`,
  `mission`, `recovery`, `combat`, `tasks`, `indoor`, `fishing`, `dashboard`.
  Imports are absolute (`from ttbot.navigation.gap_planner import GapPlanner`),
  and **every `__init__.py` is a docstring and nothing else**: importing a
  subpackage must not drag in a module, or the torch-before-paddle order above
  stops being something the entry point controls.
  Beside it: `tests/`, `tools/` (one-off studios / evaluators / probes; run
  them as `python -m tools.<name>` from the root), `docs/`, `scenarios/`
  (`--inject-task` JSON), `eval/` (hand-read ground truth), `assets/`
  (`reference_ui/`, `fonts/`, `models/`, the template dirs), `data/`
  (`graphs.json`, `street_cog_spawns.json`, `filters.json`), `legacy/` (the
  pre-vision minimap bot; nothing imports it).
- **Nothing works out where the repo is on its own** — `ttbot/paths.py` holds
  every anchor (`REPO_ROOT`, `ASSETS`, `REFERENCE_UI`, `FONTS`, `MODELS`,
  `GRAPHS_JSON`, …) and modules import from it. A `Path(__file__).parent` in a
  reader silently means "wherever this file happens to live", so moving the
  file changes which templates it loads with no import error to say so; the
  cwd-relative `Path("graphs.json")` defaults had the same shape one level up.
- The three drivers keep working as `python navigate_mission.py [args]`:
  the root `navigate_*.py` are **shims** onto `ttbot.mission.*`, which is where
  the real 5 900-line module lives. `python -m ttbot.mission.navigate_mission`
  is the same thing.
- `recordings/`, `debug_frames/`, `eval_out/` are local-only — never commit.
- Do not commit anything unless asked.

## Architecture map

Perception → planning → keys, one tick at a time:

- **Capture is BACKGROUND-CAPABLE and that is the default** (2026-08-06,
  `--capture-backend dxcam` restores the old path). `ttbot/capture/wgc_capture.py`
  binds Windows.Graphics.Capture to the game's HWND instead of duplicating a
  rectangle of the desktop, and the difference is the whole feature: duplication
  returns the COMPOSITED desktop, so a window with anything on top of it is
  simply not in the output. Measured live over 5 s phases, distinct frames/s:
  covered by another window, dxcam **24.5 → 0.6 → 24.8** against WGC
  **25.1 → 38.7 → 26.2**; end-to-end through the real `CoordinateReader`
  (`tools/probe_capture_backends.py`), coordinate reads while covered are
  **42/42** on WGC and **0/43** on dxcam. It is also cheaper — iGPU 3D over an
  idle 17.6%: dxcam **+10.7** points, WGC **+4.2**; our own CPU 9.8% of a core
  → 4.7%, because frames are PUSHED and there is no polling loop; ~52 delivered
  a second where duplication only ever exposed ~30.
  **FOCUS was never what blinded it, OCCLUSION was** — TTR does not throttle
  when unfocused (26.0 f/s unfocused against 25.1 focused), which contradicts
  docs/PERF_HANDOFF.md §1 and is why the old note should not be trusted.
  Three things are load-bearing. **A MINIMISED window presents nothing**:
  frames keep arriving ~1.5 s into the minimise animation and then stop dead,
  so covered / behind the editor / dragged half off-screen are all fine and
  iconified is not — and serving the last frame forever looks exactly like an
  OCR failure, so `_note_if_starved` says so once rather than letting the
  coords watchdog escalate into a reset that cannot help. **DPI awareness is
  not optional and is easy to lose**: the frame arrives in PHYSICAL pixels
  while an unaware process is told the game's 822x656 window is 548x437, and
  the dxcam path never had to think about it because `import dxcam` calls
  `SetProcessDpiAwareness(2)` as an import side effect (`dxcam/core/output.py`)
  — this module imports no dxcam, so it asks for itself, before it reads a
  rectangle. And **the client crop is DERIVED, not assumed**: WGC hands back
  the window's DWM *extended frame bounds*, which is not `GetWindowRect` (rect
  (0,0,822,656) against bounds (9,0,813,647), so assuming the rect puts every
  crop 9 px out), and `ClientToScreen` against that origin reproduces dxcam's
  hardcoded 11 px border / 45 px titlebar exactly — which are right for this
  window at 150% scaling and a coincidence anywhere else. A resize changes the
  frame SHAPE, so the crop is re-derived on a shape change, where dxcam's
  fixed-at-construction region would keep returning stale pixels.
  `ttbot/capture/backends.py` is the one place the name is spelled, and the
  imports there stay lazy for the DPI side effect above.
  `ttbot/capture/window_focus.py` holds `focus_window` / `is_window_foreground`
  (incl. the stray-ALT foreground workaround) for both backends.
- **INPUT is POSTED at the window, and that is the default** (2026-08-06,
  `--input-backend foreground` restores pyautogui). `ttbot/input/posted_input.py`
  sends `WM_KEYDOWN` / `WM_LBUTTONDOWN` to the game's HWND instead of
  synthesising at the device level, so the foreground is free and the bot stops
  taking over the machine. `ttbot/input/foreground_input.py` is the old path,
  `ttbot/input/backends.py` picks and HOLDS the one this process uses — a
  module-level install, because "where does input land" is a property of the
  process and a run that posted its arrows while clicking with pyautogui would
  drive a background window and click at the foreground.
  **Why it works here specifically**: `TTREngine64.exe` imports `USER32` and
  `OPENGL32` and no `dinput8`/`dxgi`/raw input, so every key and click arrives
  through the window procedure, and Panda3D's `WinGraphicsWindow::window_proc`
  reads `wparam` for keys and `lParam` for the pointer with **no focus test
  anywhere**. Measured live with another window holding the foreground: posting
  F9 (TTR's screenshot bind) wrote a PNG while `pyautogui.press("f9")` did
  nothing — a filesystem side effect, so nothing was inferred from pixels; a
  held arrow key turned the toon **77°** each way, read off the F1 panel; and a
  posted click opened and closed the Shticker book twice over
  (`tools/probe_input_backends.py` runs all four checks in ~90 s).
  **A BARE MOVE IS NOT RELIABLE AND A BUTTON MESSAGE IS**, and knowing which is
  which is the difference between this working and quietly not. Hovering the
  book icon: real cursor OFF the window, delta **0.000**; real cursor ON it,
  **25.442**; clicks with the cursor off, 2 of 2 toggles. So a posted
  `WM_MOUSEMOVE` only reaches Panda3D's mouse watcher while the physical
  pointer is inside the client area — once `WM_MOUSELEAVE` says it left, posted
  motion does not bring it back — while a posted BUTTON works either way,
  because Panda3D takes the press position out of that message's own `lParam`.
  Hence `click` never trusts the moves it posts first, and `mouse_down`
  re-asserts the point: `move_to` then `mouse_down` is how the fishing cast
  BEGINS, and it would otherwise press wherever the game's pointer already was.
  What genuinely does not work is a pure hover — `move_to` alone, which the bot
  uses only to PARK the pointer off a button it just clicked. That is a no-op
  here and harmlessly so: **FM-46 is dead**, because it was the OS cursor
  graphic covering a button and a WGC capture with `cursor_capture=False` has
  no cursor in it at all.
  **The real cursor still wins while it is over the game window**, the other
  way round: Windows keeps delivering genuine motion, which interleaves with
  the posted messages and can move the watcher out from under a click between
  the move and the press — that is how the first two live click tests failed,
  before the cursor was parked. The precondition is that the pointer belongs
  somewhere else, which in the background case it is by definition.
  Three seams are load-bearing. **The F1 gate had to learn the difference**:
  `Perception._keys_land` gated on `capture.is_foreground`, and keeping that
  would have suppressed the coordinate refresh for exactly the state the
  feature exists for AND told dead reckoning the keys were not landing while
  the toon drove on — so the gate is now the run's `foreground_only` preference
  AND `backend.needs_foreground`. **Coordinates stay SCREEN coordinates** in
  every backend method, identical to pyautogui, so not one call site changed
  how it converts a frame point; `ScreenToClient` does the last step, per call,
  so a window dragged mid-run still aims true. And **a held key is re-sent
  every tick** — `KeyController` already did that because an F1 refresh clears
  Toontown's held-key state, and it turns out to cover a second case for free:
  Panda3D releases every held button on `WM_KILLFOCUS`, so a focus change
  mid-drive would otherwise silently drop the steering keys.
  The pyautogui fail-safe now lives in one place (`ForegroundInput.press` /
  `.click` return False rather than raising) instead of being re-implemented at
  four click sites, and `pg.PAUSE = 0` moved there too — it is a property of
  that backend, meaningless to the posted one.
  **`escape_pressed` is deliberately still a DEVICE-level read**
  (`GetAsyncKeyState`): it is the human's abort, so it must work from wherever
  the human is, which is now by definition not the game window.
  **A POSTED KEY CANCELS A POSTED CLICK**, and it is the hardest thing about
  this backend. Clicking the book toggle and sampling `detect_book_state` every
  250 ms (`.` closed, `O` open): no key traffic `.OOOOOOO`; F1 posted at 30 Hz
  `........`; **F2** at 30 Hz `........`; F1 at **2 Hz** `........`; F1 at 30 Hz
  paused round the click `OOOOOOOO`. So it is not F1, and it is not message
  INTERLEAVING either — a mutex making the gesture atomic did not help, and 2 Hz
  cannot land inside a 140 ms click. A key arriving up to ~1 s AFTER the release
  undoes the button; real input never shows it because the OS input queue
  serialises device events with the click that produced them.
  `KEY_QUIET_AFTER_CLICK` (1.0 s) holds key output back, armed by every click
  AND every drag step. Safe because the caller already handles it: a refused
  `press` is the designed "the panel goes stale rather than absent" path.
  `key_up` is exempt — a skipped key-DOWN is a key the game is already holding,
  a skipped key-UP is a movement key stuck down and a toon that runs off.
  Live symptom before the fix: the book made its click sound and flickered open
  for a frame, INIT never read a location, and `auto` stood the run down.
  **`PRESS_DWELL` is 0.0 and has to be**: `press_key` sends the F1 refresh on
  the LOOP THREAD ~30x a second, so a 20 ms dwell between key-down and key-up
  was 20 ms of a 33 ms budget — 21 fps posted against 27 through pyautogui.
  Zero costs 0.07 ms a press and the panel still reads. The dashboard was the
  wrong suspect (`--dashboard-fps 5` recovered 1-2 fps); `--input-backend
  foreground` recovering 6 is what pointed at the backend.
  **FISHING WORKS IN THE BACKGROUND, and the gate that said it could not was
  measured through a broken reader** (2026-08-08, FM-88). The cast is the only
  DRAG in the bot and posted MESSAGES genuinely cannot make one — posted moves
  with the cursor parked away are a 0.000 no-op, held button or not — so
  `drag_move`/`mouse_down`/`mouse_up` borrow the real cursor and the real
  device for the ~0.6 s of the gesture and everything else stays posted. That
  much was always true. What was not is the fourth bullet that used to follow
  it, "the drag routed to the DEVICE still does not cast, and the same task
  under `--input-backend foreground` fishes normally": at the time
  `fishing_vision.detect_cast_button` was returning **the toon's SHOE** on
  every dock frame of every session involved, so both backends were dragging
  from 60 px below the Cast button, and the foreground control failed
  identically when it was re-run on 2026-08-08. Live on the DEFAULT posted
  backend with another window holding the foreground: 17 casts, 3 fish, walk to
  the fisherman, Sell All, ack. `_refuse_unverified_cast` is deleted and
  `test_fishing_pipeline.TheInputBackendIsNotAFishingGateTests` keeps it
  deleted. **A backend difference measured through a broken reader is not a
  backend difference** — re-run the control before writing down a mechanism.
  **THE GAME SCREEN IS GROUND TRUTH.** Every real finding today came from
  watching it (a click sound and a one-frame flicker → keys cancel clicks; a
  book icon absent from the corner → the detector was right), and the one wrong
  claim came from reading `fishing: cast (...)` out of the log and calling the
  drag verified — that line is what the session COMMANDED, never what the game
  did. Assert nothing about the game that no pixel confirmed.
- **Capture / perception**: `ttbot/capture/dxcam_capture.py`, `ttbot/capture/window_capture.py`;
  `ttbot/perception/coordinate_detector.py` (OCR of the F1 panel → position + heading —
  works indoors too, in the interior's own coordinate frame. **The sign is
  CLASSIFIED, never pattern-matched, and an unclassifiable sign rejects the
  row** — FM-42, fixed 2026-07-29: X's minus is the only one drawn beside the
  opening `(` and rasterises 5x3 px as often as 5x2, so the old
  `aspect >= 1.8` test read 933 of 1 061 negative-X rows as POSITIVE across
  one afternoon's recordings — a mirrored pose that inverts steering, fails
  every plan and loops `--auto` through the reset chain, while dead reckoning
  *bridges* the flip rather than catching it. The sign window now separates
  minus-bar / open-paren / anything-else, and anything-else abstains through
  the same placeholder path as a weak glyph — which keeps the row in its
  x/y/z/h slot, because a row that is SKIPPED shifts every row below it up a
  key. A drifted panel that clips the ROI is the second way to lose the sign
  (the minus lands on the border, where `_components` drops it), so an EMPTY
  sign window is cross-examined before it may mean "positive": a row mark
  wholly left of the window — X's `(`, H's colon — proves the number's left
  edge interior and clears the row (a left-clipped panel and marks visible
  further left cannot both be true; parked panels show 1-2 px outline slivers
  down the ROI edge and the indoor layout parks the panel ~7 px left, neither
  of which may cost the read), and without that proof, glyph-sized border ink
  in the row's band abstains the row. FM-42 has the measured evidence.
  **And a DIGIT SITS ON THE BASELINE, which is the only thing that separates
  it from X's `(`** — FM-69, 2026-08-05: the paren rasterises 5x18 against
  digits at 11-12 x 13-15, so its aspect (0.28) sails through `w/h <= 1.15`
  (it is NARROWER than a digit, not wider) and only the `<= 1.20 *
  typical_height` ceiling stands in its way — which admits an 18 px paren
  exactly when the ROI's MEDIAN glyph height comes out 15 rather than 14.
  Two frames 94 ms apart read the same `(425.456` as `1425.456` and
  `425.456`, and on the first the bot drove Punchline Place (graph x 0.4-786)
  believing x = 1433. Admitted, the paren also silences the sign logic: FM-42
  reads its window `0-4 px` left of the FIRST INTEGER DIGIT, and eating the
  paren as a digit moves that cursor past it. So `DIGIT_MAX_DESCENT_FRAC`
  (0.15 of the typical height, floored at 2 px) drops anything hanging under
  the baseline from the digit list only — the `flank` the sign window reads is
  untouched. Over all 63 959 recorded frames: 1 726 reads corrected, 111
  abstentions turned into reads, **0 rows lost**, no other key touched, and
  consecutive-frame x jumps over 200 units fall 64 -> 9.
  **The ROI relocation search could not see its own trigger** — FM-70,
  2026-08-05, and it is the same distinction one layer up. `CoordinateReader`
  reset its miss streak on any PARSED row, reasoning that "any row at all means
  the window is still over the panel". True of FM-4/FM-42 (the row is THERE,
  the value is refused) and false of a window that has slid half off the
  bubble: a half-clipped panel parses two rows every tick, so the streak never
  reached `RELOCATE_AFTER` and the window was never corrected. Six of the 13
  timed-out ACQUIRING episodes on disk are that — hundreds of ticks with
  `rows_found` 2, parsed keys stuck on `('x','y')`, and four-row samples
  reading `z = 323.327`, which is a row SHIFT, not a height. The streak now
  starts on `len(baselines) < ADOPT_MIN_ROWS` — the field FM-45 added for
  exactly this question — so a refused row still holds the window and only a
  blind one moves it. Replayed over the recordings: frames with a lockable
  read go 20 -> 741 on the worst one from ONE extra relocation, 237 -> 415 on
  the next, and the healthy recordings are bit-identical at 0 and 1
  relocations — no thrashing, which was the risk. **The other half of FM-70 is
  DIAGNOSED, unfixed, and the obvious remedy is a trap**: a bubble that renders
  SMALL (the camera pulled back from the toon it hangs over) is found by
  `find_panel_candidates` exactly and read as ZERO rows, so it never clears
  `ADOPT_MIN_ROWS` and the window never moves —
  `reference_ui/coords/fm70_bubble_too_small_to_read.png` shows
  `(-147.305, 26.400, 0.025) H: 189.631` plainly legible at a median glyph
  height of **9 px** against the calibrated panel's **15**, with all 7
  baselines found and not one value parsed. Upscaling the crop before detection
  reads `147.305` — **minus dropped** — and `169.631` for a true `189.631`,
  which is FM-42's mirrored toon and worse than abstaining, so nothing was
  shipped. It wants a LOSSLESS capture of a small panel (`--record` with the
  camera pulled back) before anyone chooses between rendering the digit bank
  down to 9 px and upscaling behind a margin test.
  **THE BUBBLE IS TRACKED NOW, NOT CALIBRATED** — 2026-08-08,
  `ttbot/perception/panel_locator.py`, docs/COORDINATE_DETECTOR.md "Where it
  LOOKS". The ROI in `filters.json` is one 126x97 rectangle measured on one
  camera angle, and the panel is a BILLBOARD over the toon's head: it moves
  with the camera and it SCALES with it. FM-51's rescue answers that with
  another FIXED rectangle — ten unreadable ticks buy one search a second, and
  the next camera movement invalidates what it adopted. Measured over
  `recordings/20260808-000732-flight`, the first `--no-tab` visit tour, where
  the camera sits close and the bubble renders two to three times its
  calibrated size: **14 relocations and still 52.5% of ticks with under three
  rows parsed**, in blind runs up to 625 ticks. `PanelLocator` re-measures the
  paper in a window around where it was last tick (0.70 ms), keeps the
  calibrated window as the SECOND try because it costs one crop and is right
  whenever the camera is ordinary, and runs a full strided scan (1.71 ms,
  against `find_panel_candidates`' 4.81) only when tracking has lost it.
  Replayed over 164 recordings / 8 114 frames, frames delivering x AND y AND h
  go **3 029 (calibrated only) -> 3 849 (today's search with its rate limit
  REMOVED, i.e. better than what runs) -> 4 183**; over the eight `--no-tab`
  recordings, **758 -> 871 -> 1 219**. `tools/ab_panel_roi.py` is the harness
  and `--no-panel-tracking` the way back.
  Three things are load-bearing. **A blob is not a verdict** — the locator
  shortlists white paper and the READER classifies it, since nothing but the
  panel produces four rows of `int.ddd`; that seam is unchanged and is why no
  new calibration entered the run. **A LOCATED box must be keyed by the
  panel's own marks** (`detect(..., keys_must_be_marked=True)`): a crop of the
  whole bubble is not a crop of four rows, it can start below `x`, and keying
  by position there publishes a complete plausible pose hundreds of units out
  — FM-77 through the locator. Measured, demanding the marks costs **one frame
  in 1 460** and buys the class, so it is unconditional rather than a flag.
  And **tracking is DROPPED, never stretched**: a refit pressed against its own
  search window, or one that reads nothing, hands the tick back to the
  calibrated rectangle and then to a scan, instead of following whatever white
  thing is nearest. What did NOT move is a bare `CoordinateReader()`, which
  still does not track — `combat_controller` builds one to ask whether the F1
  panel is on screen at all and FM-37/FM-45 calibrated that debounce on the
  calibrated window's numbers, so `Perception` opts in and nobody else does.
  Correctness was checked with the reckoner's own teleport rule over the same
  frames (`8 units + 3 x 20.5 x elapsed`, zone changes and long frame gaps
  excluded): 5 -> 7 -> 6 implausible jumps, and **not one of the extra ones is
  a located box** — every one is a door crossing the recording's own zone
  label lags behind, or the single sign-flip misread on the CALIBRATED window
  that all three methods make.
  **AND THE READER HAD TO LEARN THAT THE PANEL HAS NO FIXED SIZE**
  (`--coord-detector v3`, now the default; `Geometry`). Every pixel constant in
  `coordinate_detector` was measured at the calibrated window's 13-16 px of ink
  and written down as a raw pixel count, which silently encodes *and the panel
  is drawn this big* — false at 9 px (FM-70) and at the 20-34 px the camera
  gives it under `--no-tab`, which is exactly what the locator hands over. The
  cost is CORRECTNESS, not recall, and the decimal anchor is the sharpest case:
  a row registers on its decimal point, a row that does not register is DELETED
  rather than abstained, and the rows below move up a key. On
  `rec_284352843.jpg` (23 px of ink) the dots rasterise **6 x 5**, `w <= 5`
  drops every one of them, only the two rows whose dot happened to land at 5x5
  register, and a panel reading `(-247.795 / 49.381 / -0.500) H: 40.130`
  publishes **x=-247.795, y=40.130** — x right, y the HEADING. FM-77 again,
  through scale instead of through aspect. Each ratio reproduces its old value
  at 14 px, so `shipped` and `v2` are untouched and the hand-read set is
  identical (203/206 correct, 1 wrong, both). Three smaller rules came with it,
  each measured rather than reasoned: **the unit is the DIGITS, not the median
  glyph** (a located box holds the bubble's `Zone:`/`Ver:`/`District:` lines,
  which are mostly lowercase at ~0.7 of a digit — on `rec_286220437.jpg` the
  median answers 23 for digits that are 33 and the panel reads nothing);
  **a 1x1 speck is not a decimal point** (a located ROI has JPEG noise and
  overlay ink in it where the calibrated window had neither); and **ink no
  wider than 0.95 of its own height is one glyph**, because the joined-glyph
  splitter compares against the MEDIAN glyph, which every `1` drags down (6 px
  against 14), so Impress BT's `4` — the widest digit at 0.86-0.92 — is cut in
  half at some scales and its left half reads as a confident `1`. No single
  digit reaches 0.93 and the narrowest joined pair (`71`) starts at 1.07.
  The marks now KEY the rows rather than only checking them, which is FM-79's
  own measurement acted on: the 8 recorded frames whose first row CLOSES were
  every one a genuinely shifted panel, so `)` at index 0 says x is two rows
  above the crop, not that the reading is worthless — on the live FM-79
  episode that is three correct rows on each of 56 ticks instead of none. A
  refusal survives for marks that cannot all be true at once (two openings, or
  a closing that is not two rows below the opening), where the values go and
  the baselines stay. **None of this has been driven live** — it is 164
  recordings offline, and a real run's 30 Hz makes tracking strictly easier
  than the recorder's ~1 Hz did.
  **THE READER HAS A SECOND IMPLEMENTATION AND IT IS NOW THE DEFAULT** —
  `--coord-detector v2`, 2026-08-06, `ttbot/perception/glyph_matcher.py`,
  docs/COORDINATE_DETECTOR.md "Three readers". Only step 6 differs (*which digit
  is this*); the ROI, the thresholding, the baselines, the anchors, FM-42's
  sign window, FM-69's descent rule and FM-59's keying are one code path.
  **The user's report was "coordinates lost while I can clearly see them in
  the dashboard, along with their detection outlines", and that is exactly
  what FM-76 is**: the shipped matcher normalises a THRESHOLDED glyph onto a
  40x40 canvas and blends correlation+IoU (0.60) with aspect (0.17), fill
  (0.08) and hole count (0.15) — and for the ring digits **0, 6 and 9 the last
  three are identical**, so only the binary correlation separates them and
  thresholding is the step that destroys the one-pixel tail that does. A crisp
  `(-390.741` scores 9:0.8462 / 0:0.8381 / 6:0.8317, i.e. the right answer by
  **0.0082** against `minimum_margin` 0.015, so the whole x row is refused —
  with the panel plainly on screen, the glyph boxes drawn, and the FM-70
  relocation search satisfied because it counts `baselines` and the structure
  was never in doubt. Nothing looks wrong anywhere. That row stayed refused
  for **284 of the 300 ticks** before the run entered RESET and teleported to
  the playground mid-street; across all recordings, **17.6% of driving ticks
  that found the panel have x or y blank** (`blank:x` alone 11.1%) and 141 838
  ticks report COORDINATES LOST with three or more baselines found. It is not
  only refusals either — at 12 px of ink the same weakness publishes
  `-77.620 / 48.980` for a frame that plainly reads `-77.520 / 46.980`.
  The replacement is three lessons `laff_reader` already learned (FM-39):
  correlate the **anti-aliased ink** instead of a threshold, **slide** the
  template and score its best offset, and compare **the paper around** the
  glyph too — which is what a narrow template cannot fake and what replaces
  the old aspect prior with evidence. One matrix multiply per glyph against a
  bank of pre-placed candidates: 2.1 -> 2.9 ms a detect.
  **Its sibling FM-77 is worse and is the other half of `v2`**: a decimal
  point that rasterised **4x2** fell outside the anchor's 0.45..1.8 aspect
  band, so its row never REGISTERED — and rows are keyed top-down, so the row
  was deleted rather than abstained and every row below moved up a key,
  publishing `x = -27.247` for a panel reading `(-106.507`. A complete,
  plausible, WRONG pose, which the smoother and the reckoner both bridge
  rather than refuse. `DECIMAL_ASPECT_TOLERANT` (0.40..2.4) is safe for a
  reason that has nothing to do with the aspect: the anchor is the RIGHTMOST
  small blob and everything the wider band admits — a minus bar, H's colon —
  is drawn LEFT of the digits.
  **Measured on two axes and neither means anything alone.**
  `eval/coordinate_ground_truth.json` is 53 recorded frames read BY EYE off
  the run's own ROI (stratified — recovery / disagreement / control — so read
  the per-stratum counts, never a pooled percentage): 206 legible rows,
  shipped **157 correct with 24 WRONG**, v2 **203 with 1**, and 72/72 both on
  the control. Over 2 500 random recorded frames, frames delivering x AND y
  AND h — what `CoordinateSmoother` turns into COORDINATES LOST a quarter
  second later — go **67.8% -> 78.1%**. `tools/ab_coordinate_detector.py`
  runs all of it (`truth` / `replay` / `calibrate`, `--isolate` to move one
  knob at a time). **Hole counting was measured as a 6-vs-8 tie-break and
  REJECTED**: 17 of 68 real `6`s count TWO holes at HUD sizes, the stem
  closing against the bowl — which is also where the shipped blend's own 6/8
  confusions come from.
  **FM-79 is the one the LIVE run found, and it is FM-77 through the other
  edge**: the ROI's TOP border clipped the x row on a tunnel approach, so its
  glyphs went as border ink, the row was DELETED rather than abstained, and a
  panel plainly reading `(-451.277 / 71.765 / 0.025) H: 90.000` published
  `x=71.765, y=0.025, z=90.000` for 56 consecutive ticks — 522 units out.
  Both readers do it, so it is pre-existing; the only thing that caught it was
  the reckoner's teleport test, which works solely because the toon had a
  recent anchor, and in ACQUIRING there is none. **The obvious guard is a trap
  and was measured before it was believed**: "glyph-sized ink on the ROI's top
  border with fewer than four rows" touches 4 real reads across 811 frames and
  **2 of them are GOOD** — the ink is the bubble's own scalloped outline on
  one and street scenery above a low-sitting panel on the other. What works is
  the panel's own labels: `(` is drawn beside x's first digit and `)` after
  z's last and nowhere else, so the OPENING row is x at index 0 and the
  CLOSING row is z at index 2. Testing only the first row is not enough and
  the live frame is why — **`y` is the unmarked row**, so a shift of ONE
  leaves index 0 with no mark at all; the closing paren sits at a fixed depth
  whatever happened above it. It refuses on POSITIVE evidence only, so an
  unmarked row (a relocated ROI that cropped the paren, a two-row read that
  never reaches z) is left alone: over 552 frames, 85 first rows open, 402
  carry neither, and the 8 that CLOSE at index 0 read `4.025`/`0.025`/`0.525`
  for x — every one a ground height in the x slot. Both A/B measures are
  unchanged by it, so it costs nothing.
  **LIVE 2026-08-06, one watched session**: three VISITs to Cast Iron Kites
  driven door-to-door (spawn matched at 0.0 units, NPC balloon clicked and
  closed, camera restored, task acked) and a Punchline Place cog hunt that won
  a 3-round battle with real gag clicks, banked the defeat and took a mid-run
  gag-shop detour; it ended on a TTR **server outage**, not on the bot. On the
  runs' own telemetry, driving ticks: x-or-y blank with the panel found
  **32.9% -> 6.4%**, COORDINATES LOST with the panel on screen **6.7% -> 3.0%**,
  ticks on the dead-reckoning bridge **14.6% -> 7.2%**. **The cost did not
  surface**: 26-30 fps against the 30 cap and `bot` 6.8-10.3 ms, the same band
  the shipped reader runs in. On that session `v2` BECAME the default the same
  day (`DEFAULT_COORD_PROFILE`, commit 34d0e1a); `--coord-detector shipped`
  restores the old reader for a run, and what one session did not cover is
  still the coverage list in §000 — not fishing, no interior other than
  `indoor1`, no second cog defeat. **What does NOT follow the flag is a bare
  `CoordinateDetector()`**, which is still the shipped binary matcher on
  purpose: `indoor_ui.coordinate_panel_score` and the filter studio's
  `CoordDetectorOCR` were calibrated against those numbers for a question that
  is not "where is the toon", so only `CoordinateReader` installs the run's
  profile);
  `ttbot/perception/cog_tracker.py` + `ttbot/perception/cog_detector.py` (ONNX YOLO on cog nametags);
  `ttbot/perception/dead_reckoning.py` (pure, stdlib-only — when the panel goes unreadable or
  reads a teleport, integrate the toon forward on the keys the bot is HOLDING
  instead of reporting it lost. **It also REFUSES fixes**: the smoother's own
  `_plausible` judges a sample only against the previous one and drops that
  reference the moment coordinates go lost, so a row-shift misread outlasting
  `LOST_AFTER` re-locks the window with nothing left to contradict it and the
  run teleports hundreds of units mid-street (FM-33). The reckoner is the only
  thing still holding the last real pose, so `_is_teleport` rejects a reported
  pose more than `8 units + 3× walk speed × elapsed` from its **anchor** — the
  last real position, never the current estimate, because a toon wedged on
  geometry reckons 60 units up the street and measuring against the estimate
  would refuse the truth forever. A refusal neither re-anchors nor restarts the
  runway, so a misread that persists is bridged for `max_seconds` and then
  wins; that expiry is the safety valve for a relocation the bot did not cause.
  Scored the same way the motion model is: 255 refusals over 46 200 recorded
  ticks, **all of them in DRIVING**. Armed by a real lock, expires after
  `--dead-reckoning` seconds, default 3.0. Applied at ONE seam,
  `Perception._bridge`, which substitutes a `ready`/un-`lost` `CoordinateFix`
  so the follower, gap planner, door guard and FSM keep driving without knowing
  the bridge exists. The motion model is measured AND scored against the local
  recordings by `tools/evaluate_dead_reckoning.py` — 20.5 units/s, 91 deg/s, ~2.9
  units of drift after a full 3 blind seconds of real driving. **Two consumers
  must see through it and both are wired explicitly**: `fix.real_ready` ("the
  screen reported a pose") gates the battle detector — a fight IS a coordinate
  loss, so bridging it would walk the toon into the battle screen for 3 s —
  and the perf line's `coord-lock`, whose whole job is to expose the OCR
  degradation this hides; `TickSnapshot.dead_reckoned` stops `StallDetector`
  counting a reckoned pose as progress, because a toon wedged on geometry
  reckons forward at a full 20 units/s and would re-arm the very watchdog meant
  to catch it);
  `ttbot/perception/nametag_classifier.py` (**recalibrated 2026-07-27** against
  `eval/nametag_ground_truth.json`, 144 hand-read real detections — the first
  independent ground truth it has ever had: 64% recall / 0 wrong / 0 false
  IDs at 0.9 ms, up from 28% / 15 wrong at 1.65 ms. The old "0
  misclassifications" claim came from `labels_out/crops`, whose labels are
  produced by the same matcher — **never trust that set for accuracy**. The
  cog vocabulary is now DERIVED from `COGS` × `level_range`, not hand-typed;
  the hand-typed one silently omitted Bloodsucker, a third of all cogs seen.
  See docs/NAMETAG_YOLO.md "In-the-wild classifier evaluation"); `ttbot/perception/cog_identity_log.py` (pure — decides WHEN to
  spend a ~2.3 ms classification and remembers the verdict per track, so the
  dashboard can name cogs for ~0.03-0.09 ms/tick amortised; feeds
  `AvoidanceState.threats[i].name/.level` and the COG LOG panel);
  `ttbot/perception/laff_reader.py` (overworld laff dial, ~2.2 ms, ~1 Hz — read by the LOW_LAFF
  watchdog on DRIVING ticks, by `laff_recovery` while healing and by the loop
  itself while parked in IDLE, since a toon that stopped driving is exactly the
  one whose number is changing; `live_laff` takes the NEWEST of them.
  **Rewritten 2026-07-29 (FM-39)**, having spent a live session reporting
  `laff=41 / 18` for a toon at 18/18 — 100 of 100 frames, confidence 0.26,
  used anyway. It now has its own hand-read ground truth,
  `eval/laff_ground_truth.json` (100 frames, `tools/evaluate_laff_reader.py`), on which it
  went **59/81 legible with 22 wrong → 79/81 with 0 wrong**. Four things,
  each of which the module's docstring states as a rule. The eye is a
  **REGION, not a rectangle**: the white ovals are hole-filled (flood from a
  *padded* border, or the notch between the eyes reads as ink) and eroded off
  their rim, and the digits are then whatever is dark inside — no fixed
  sub-rectangle, no rim heuristic. The match is **GREY, not binary**: a 5x8 px
  glyph binarised is nearly solid ink and IoU scored `"4"` at 0.56 against a
  real `"8"`, so the eye is normalised to its own white level and correlated
  in intensity — `gag_reader`'s saturation lesson again. Templates are
  rendered as **STRINGS** through the font's advance (`_Atlas.str_mask`);
  `_num_masks` hstacks glyphs with a 1 px separator, a 1% gap where the game
  draws 20%, so its `"11"` is nearly a solid block and a real `##.##` scored
  0.26 against it and 0.47 against `"17"` — and those masks are **left alone**,
  because `gag_reader` and `indoor_ui` are calibrated on them. And the match is
  **ALIGNED**: a `"1"` is two pixels wide, so candidates are shortlisted cheaply
  and the top few re-scored with `matchTemplate` over a 1 px-padded crop, which
  searches the sub-pixel phase. **It also REFUSES**, three ways, because this is
  the bot's only "am I about to die" channel and reading HIGH walks a dying toon
  into a fight: a confidence floor (every correct read clears 0.69; the bad one
  scored 0.26), a **margin** floor — a near-tie with the runner-up is no opinion
  at all, the same rule `indoor_visit.match_interior` applies to two interiors
  2 units apart — and `current <= maximum`, which the old reader violated on 17
  of 81 frames with nobody checking. Every caller already treats `None` as
  "keep the last reading", so abstaining costs a second and a wrong number
  costs the run).
- **Navigation**: `graphs.json` + `ttbot/navigation/graph_io.py` (streets graphed so far:
  loopylane, sillystreet, punchlineplace, ttc, altoavenue, seaweedstreet;
  schema in docs/GRAPH_SCHEMA.md);
  `ttbot/navigation/navigation.py` (GraphPlanner routes — incl. virtual attachment of
  edgeless door targets to their corridor; PathFollower steers, incl. the
  cruise progress gate).
- **Model-based navigation is the DEFAULT** (2026-08-06, `--nav graph` restores
  the old path per run; **docs/NAVIGATION.md** is the full reference and the
  place to add to). TTR ships its DNA as plain XML inside the phase
  multifiles, in **the same coordinate frame the F1 panel reads** — no
  registration, no affine fit — and every street module carries horizontal
  `CollisionPolygon`s that ARE the floor the client's ray lands on. So the
  walkable area is not approximated, it is *read*: `tools/extract_world.py`
  (OFFLINE ONLY — panda3d must never reach the driving path) writes
  `data/world/<zone>.json`, and `ttbot/navigation/world_region.py` rasterises it into the
  two questions steering already asks (`contains` / `boundary_margin`), so
  `GapPlanner` takes the region in place of drawn corridors **without one line
  of the histogram changing** — `build_steering_context` asks
  `follower.walkable_areas()` and the region drops in. Do not "improve" that
  seam. `field_planner.FlowField` then runs a clearance-shaped Dijkstra out
  from the GOAL over every walkable cell, so there is no polyline to deviate
  from: displacement is free, needs no re-plan, and produces no cross-track
  term pulling the toon back into whatever shoved it — which is the whole
  point when the thing that shoved it was a cog. `field_follower.py` keeps the
  identical `ControlCommand` contract. Falls back to the graph **per leg** for
  any zone with no extracted world (interiors, tunnel mouths), so nothing is
  refused for want of one.
  Why it is the default: measured live over the same injected tour, restricted
  to Loopy Lane driving ticks so the zone mix is not a confound — a cog was on
  screen for **7.8%** of the field's ticks against **22.0%** of the graph's, a
  cog BLOCKED the way on **0.3%** against **4.0%**, and the nearest cog's p90
  apparent size was 0.0566 against 0.0765 (`tools/ab_nav_report.py`; 0.045 is the
  calibrated "far" line, so bigger is closer). **Battles per 100 units — the
  metric this was built to settle — did NOT separate** (0 in 2 311 units
  against 1 in 2 143): battles are rare events and would need dozens of runs.
  Say that plainly rather than quoting the battle count.
  **The door NAMES come from the game's own table, not from the sign**
  (2026-08-06, docs/DOOR_NAMES_HANDOFF.md). `tools/building_names.py` pulls
  `TTLocalizer.zone2TitleDict` out of open-toontown into
  `data/building_names.json`, and `extract_world` joins it to a door
  ARITHMETICALLY — `interior zone = branch - branch % 100 + 500 + block`, the
  block being the integer in the DNA element's own id — so nothing is matched
  by position or string similarity. The sign is kept beside it as `sign` and is
  never what `task_resolver` matches: "PAPER AIRPLANES CHEAP!" is the sign of
  the building *Paper Airplanes*, and the seven cinemas have no sign text at
  all. `ttr_dna._block_of` therefore had to stop insisting on a `tb` prefix —
  a playground's buildings are `sz18:...`, and reading that as "no block" is
  why the whole TTC playground had no name and no route.
  Against the hand graph's 88 door names: 65 agree, 15 differ and **every
  difference is the graph being wrong** (Monkey Tracks/Tricks, Shortle/Chortle
  Cafe, Sandwhiches, and seven cinemas graphed as their marquee), and TTC gains
  the six buildings §0a is about. **An unnamed building has nobody in it** —
  15 of TTC's 101 landmarks have no title, and not one of those interior zones
  appears in `NPCToons`, so `building` is None rather than guessed and the
  wiki fallback the handoff planned turned out to have nothing to do;
  `validate_world` counts unnamed-doors-with-an-NPC every run and it is 0.
  Tunnels carry a derived `dest_key` (`linktunnel_tt_2226` -> `loopylane`)
  beside the hand graph's inconsistent `label`, so a zone with no graph is
  routable at all. `task_resolver` searches the extracted doors first and joins
  them to graph nodes **closest-pair-first, never by name** — a building can
  have two doors (TTC's Toon HQ has two, 19 units apart) and file order put the
  Toon HQ leg 19 units off the door the graph recorded. A resolved DOOR carries
  a `door_point` as well as a `door_node`, and `task_missions` builds a
  `DoorTarget` that **resolves to the NODE whenever the graph has one**, so a
  door both sources know is driven byte-for-byte as before; only a door the
  graph never recorded (the TTC Library and its neighbours) resolves to the
  target object itself, which `_target_point` reads coordinates off, the door
  guard whitelists by POSITION, and `--nav graph` refuses by name.
  **Nothing here happens at run time except reading committed JSON.** No
  `ttbot/` module imports `tools.*`, panda3d or shapely — extraction and the
  name refresh are offline, once per game patch. What a resolve DOES read is
  cached: the world doors per zone, the extracted-zone list, and the graph
  doors **keyed on graphs.json's mtime** (not merely its path — Graph Studio
  rewrites that file while the bot runs, and a plain cache would serve deleted
  doors for the rest of the session). A no-street-pinned search asks fifteen
  zones and was re-parsing the whole 15-graph file once per zone: 15 ms a
  resolve, now 2.6.
  **"Playground" is a LOCATION LINE, and not knowing that cost the whole
  feature** (live 2026-08-06, found by replaying the refused panel out of
  `recordings/20260806-094810`). A card for a building in the playground puts
  the bare word in its STREET slot — `VISIT / Professor Pete / Toontown School
  House / Playground / Toontown Central` — and it was in no vocabulary, so the
  bottom-up location scan stopped there and `claim_building` swallowed it as
  the last body line: `building='Toonfown School House Playground'`, which
  scores **75.5** against the real name and misses the 78 cutoff by two and a
  half points. (`Toonfown` is ordinary OCR damage and scores 95 on its own —
  the trailing word is the whole failure.) `vocab.PLAYGROUND_SLOT` fixes it and
  `_apply_location` consumes it setting NOTHING, since the playground's own
  name is the line below; it must never set `street`, which is a graphs.json
  key downstream. One word, and it gates the School House, the Library, the
  Bank, the Clothing Shop, the Pet Shop and Toon Hall at once — the extracted
  door names above are necessary for those cards and were not sufficient.
  **A refused card now says WHY** (`_task_card_is_routable`): it is a bool and
  `pick_task` reports only "no offered card matched", so the three Toon HQ
  trips of §0a stood the run down with no way to tell a card that failed to
  READ from one that merely had nowhere to go — different fixes entirely. One
  deduped `NPC: card refused -- <card>: <reason>` line per distinct pair.
  Two things the extraction gets wrong if you are not careful, both found by
  measuring rather than reasoning. **A playground's terrain is a PROP in the
  DNA** (`toontown_central` at (0,0,0) heading **-90**), so loading the same
  model again by path and adding it unrotated stamps a second playground 90°
  out — 14 122 sq units, 18% of TTC's region, that not one of 87 484 recorded
  poses ever stood on, while removing it costs 0.2. And **a floor is not
  automatically somewhere to walk**: the ponds are floors like any other, so
  the field routed straight through and the toon waded across TTC at
  `(-68.627, 24.462, -6.158)`. `extract_world.low_ground` marks them, and the
  marking is measured and correct — the extracted floors predict `fix.raw.z`
  to a median 0.03 — but **NOTHING CONSUMES IT**, then or now. Since the named
  cut below it also means something narrower than it used to: not the ponds,
  but the two the DNA never NAMED (Toontown Central's and Acorn Acres'), which
  are the only ones still in the region for it to find.
  **Pricing the water up in the field was tried, shipped, and did not keep the
  toon out of the pond**, so `field_planner.low_ground_cost` / `WATER_WEIGHT`
  and `WalkableRegion.low_mask` / `is_low_ground` are gone. The reason it could
  not work is structural rather than a matter of tuning: a cost shapes the
  FIELD's chosen route only, and low ground was deliberately never cut from the
  walkable mask, which is what `GapPlanner` reads — so water is not an obstacle
  to the avoider, and nothing pushes the toon back out once a cog, a wedge or
  the follower's ordinary ±15-20 unit wander has displaced it in. A dry route
  the toon does not stay on is not a dry toon.
  **And the numbers that were published for it were never measured.** Commit
  8704c36 (merged as 9ac9f83) claims a sweep of "380 dry-to-dry TTC routes, 18
  crossing the pond unpriced and 0 at weight 4 or above" and "1 wet tick in
  1 603 TTC driving ticks" live. No such sweep and no such run exist; both
  figures are fabricated. History is merged, so the message cannot be edited —
  this paragraph is the correction. Do not cite it, and do not treat WATER_WEIGHT
  12 as a calibrated constant anywhere it survives in an old diff.
  **THAT RETRY HAPPENED AND THE WATER IS CUT FROM THE MASK NOW** (2026-08-09,
  docs/CROSS_TOONTOWN.md §8) — the paragraph above is why a COST could never
  work and stays as the record; what follows is what does. The trigger was
  live: a toon walked off the Donald's Dock lip into the harbour, an 11.7-unit
  drop, and the run ended there. **The answer is a LOOKUP, not a height**: the
  DNA gives every pond and the harbour its own `CollisionNode` and names it, so
  `extract_world.WATER_FLOORS` is eleven (model, node) pairs read off
  `tools/floor_inventory.py`, and `water_surface` cuts the exposed part —
  the topmost-floor rule again, because `underwater_floor_coll` is one 44 312
  sq unit polygon running UNDER the whole playground and subtracting it raw
  deletes Donald's Dock. Cut at EXTRACTION time with a `TOON_RADIUS` shore, so
  the hole is in `data/world/<zone>.json` and nothing on the driving path
  changed: `GapPlanner` sees a boundary exactly as it sees a wall.
  Three things are load-bearing and each is a threshold rule that was measured
  and thrown away. **`WATER_Z` is a Toontown Central calibration** — by it
  Minnie's Melodyland is 98.8% water and Lawbot HQ 100%, because those hoods
  simply sit low (modal walkable z **−14.60** and **−68.40**). **A per-zone
  threshold is no better**: "more than 3 below this zone's own modal ground"
  takes **11 525 sq units of The Brrrgh**, which is its FROZEN pond and the
  snowfield beside it, ice the toon walks across. And **the names can lie** —
  `prop_DD_street_water` calls its 957 sq unit basin `floor` and the 1 600 sq
  unit BANK around it `DD_street_water_floor_collisions`, so a `"water" in
  name` rule gets Lighthouse Lane exactly backwards; hence a table keyed on the
  pair, plus `WATER_NOT` and a guard that prints any water-named floor node in
  neither (0 today).
  The severing CLAUDE.md demanded be measured was measured, and it improved
  rather than merely held: `evaluate_field_nav` **1 243 → 1 245 / 1 269**, all
  of it Donald's Dock **24/32 → 26/32**, TTC 48/48 and its three streets 100%;
  0 door and 0 tunnel approaches off the region anywhere; no tunnel approach
  moved. **TTC's own pond is UNCHANGED and that is not an accident** — it is
  baked into `toontown_central/coll_mainFoolr` with no node of its own, so the
  name table cannot see it (`WATER_UNNAMED`, with Acorn Acres), and it is the
  one the toon has waded through and walked back OUT of. A wider shore was
  tried and rejected: past `TOON_RADIUS` it only eats dock, because the six
  units of standoff the route actually keeps come from `WALL_COMFORT`, not from
  the margin. **NOT DRIVEN LIVE.**
  One limit, written down rather than fixed: of 269 recorded poses reading
  z ≈ −12.31 the cut removes 268, and the survivor is where the run froze —
  11.1 units in from the water's edge on genuinely dry region, because the
  harbour floor runs UNDER the dock. A plan-view mask stops a toon walking IN;
  it cannot represent one already beneath the floor.
  **The surface at a
  point is the TOPMOST floor over it**, never "a floor below the line": floors
  stack, and testing them one at a time calls 29% of the playground water,
  including the walk to the tunnels. The waterline is read off the toon rather
  than chosen — `fix.raw.z` is the F1 panel's third number, the extracted
  floors predict it to a median **0.03**, the deepest dry ground ever recorded
  is the road at -0.50 and no street pose has ever read below -1.0.
  A third, found 2026-08-06 by naming the playground doors and then trying to
  drive to them: **a walkable approach is not automatically a REACHABLE one.**
  `resolve_approaches` took the nearest standoff inside the region, and for
  Toon Hall that was a 77 sq unit porch the barrier subtraction had pinched
  off — a field seeded there is infinite everywhere, so the visit resolved and
  could not be driven. Approaches now prefer the zone's largest walkable
  component, **within the chosen direction only**, because preferring it across
  the outward/inward sign flip answers "the front of this building is walled
  off" with a point round the BACK. Over all five zones that moves exactly one
  door and no street door; the two gag shops are pocketed too and are
  deliberately left alone (no outward standoff reaches the main body, their
  pockets ARE connected at raster resolution, which is what the follower uses,
  and TTC's is the live-tested detour). `evaluate_field_nav` over TTC: 41/44
  simulated drives arrived before, 45/48 after.
  **A fourth, and it is what fenced Toon Hall's porch off in the first place:
  A CAMERA BAFFLE IS NOT A WALL** (2026-08-08, docs/NAVIGATION.md "A camera
  baffle is not a wall"). `collision_solids`' docstring always said a
  `*_camera_collisions` node "is neither floor nor wall for anything that
  walks" and its test was `mask & (WALL_MASK | FLOOR_MASK)` — TTR sets the
  camera bit BESIDE the wall bit, not instead of it, so every baffle came
  through as a barrier and `CAMERA_MASK` sat unused. The evidence is one-way:
  the camera-masked wall polygons enclose **221 distinct recorded poses**, all
  fifteen such nodes belong to a building the art names a baffle for, and not
  one of the **438** wall polygons on the other side of the test carries the
  camera bit — which is why the MASK beats a name test, since `cambarrier`,
  `collision` and Donald's Dock's `colthshop_wall_collision` / `wall_coll` are
  all baffles a `"camera" in name` rule misses. Two limits, both measured.
  **Polygons only**: 74 of the 79 camera-masked capsules are `prop_tree_*`,
  which stop a toon as solidly as any wall, and dropping them would make every
  tree in the playground walkable. **And the DNA pipeline only**, which is why
  it is `camera_walls=False` at one call site rather than the rule — INDOORS
  `0x5` is what an ordinary room wall wears, on all seven shells
  (`walls`, `walls_1`, `collisions`, `collisionWalls`, `coll-walls`,
  `walls_c`), and applying it there takes `toon_interior` from 230.9 sq units
  of room to **704** and lands Toon HQ's derived `exit` off the mask; the six
  interior payloads are byte-identical. Nothing is LOST anywhere (under 1 sq
  unit, 0 poses per zone) and TTC gains **4 073 sq units containing 152
  recorded poses**, the largest blob being Toon Hall's porch — whose standoff
  goes back to the ordinary 4.0, with the main-body preference above now
  moving ZERO doors in TTC. `evaluate_field_nav` over TTC: **45/48 -> 48/48**,
  the three `-> goofyspeedway` failures gone; recall 95.66% -> 95.91%; the
  gag-shop detour's normal and approach are unchanged to the decimal.
  **What it did NOT fix is Toon HQ's door, and the flipped normal there is
  RIGHT**: `hqTT` has two doorways 18 units apart on one diagonal facing
  OPPOSITE ways while a landmark has one heading, so `door_origins` gives both
  the same normal and the inward search flips one back — and along that axis
  the recordings run 191 distinct poses at the flipped standoff against 0-1
  per unit across the whole 20 units the nominal normal points down. What
  actually pinches that door is `hqTT_inner_sphere_collision`, radius 9 at
  (30.95, 31.28), mask `0x1` with NO camera bit, whose buffered disc overruns
  `door_origin_0` by ~1.3 units — so the throat there is a 1-unit sliver (the
  hand node in it has clearance exactly 1.00) with 88 recorded poses inside
  what the region calls solid. **That is FIXED as `door_throats`, below, and
  the sphere is not deleted.** `resolve_approaches` now records
  `approach_mirrored` and PRINTS it, so a silent flip can never look like a
  normal extraction again. And `APPROACH_MARGIN` (one raster cell) makes a
  standoff clear of the boundary beat a nearer one, because
  `shapely.contains` and the 1-unit mask the bot steers on are not the same
  test — The Brrrgh's Pet Shop shipped an approach `validate_world` passed and
  `FlowField` called unreachable. A preference with a fallback, like the
  main-body rule: measured by re-extracting both ways, **four doors move, all
  in the four newly extracted playgrounds**, and nothing in TTC, its streets or
  Donald's Dock moves at all.
  **A DOOR IS A HOLE IN THE BUILDING** — `door_throats`, 2026-08-08, the fix
  for the live "the bot enters Toon HQ at the corner of the door rather than
  the middle". No landmark's own barrier may seal its own doorway, which
  changes nothing for nearly every building (the DNA models the gap in the
  façade) and everything for `hqTT`. Measured before it was believed: the free
  span across that doorway was **0.75 units at 1.0 out** and blocked at the
  plane, against the live-tested gag shop's 28.00 at every depth — narrower
  than the toon, i.e. a corner and no middle — and the recordings agree, over
  **179 door-leg episodes** that got within 8 units of their door (one vote
  each, the closest pose): Toon HQ `door_origin_0` **n=99, median lateral
  +4.86, never crossing the door plane**, against the Gag Shop's n=33, +0.37,
  crossing at +1.53. **There is no general right-hand bias**: pooled excluding
  HQ it is median −1.55, 9 right against 35 left, and the sign varies per door.
  The carve is a DISC on the door origin, `DOOR_THROAT_RADIUS` 2.0, and each
  word is load-bearing — **a disc and not a corridor**, because at region-build
  time the outward direction is not known (a corridor carved "outward" would
  have gone into the courtyard for exactly this door); **2.0**, bounded below
  by the toon needing more than `TOON_RADIUS` of half-width and above by the
  solid-building probe starting 3.0 units in; and **the region may only GROW
  INSIDE a throat**, `keep_reachable` building it both ways and taking the
  carved one only where it overlaps the discs, because an unbounded carve
  reconnects slivers the fragment filter had dropped. Result: the throat goes
  **0.75 -> 3.50** and is centred at +0.00 at every depth, clearance at the
  door origin 0.00 -> 1.40, the Gag Shop and Toon Hall untouched, **zero door
  approaches moved anywhere**, the solid-building probe byte-identical, recall
  up 5 poses and `evaluate_field_nav` unchanged at 361/381.
  **Two general rules fell out of it.** `resolve_approaches`' nominal-first is
  not an ordering, it means PREFER OUTWARD ALWAYS — taking the nearer standoff
  across the two directions instead moved **89** doors onto a 2.5-unit standoff
  INSIDE their building, because a building is not solid in this region (its
  floors are walkable and only the façade LINE is subtracted, so the first
  point past the wall's buffer always beats the doormat). And **a standoff may
  not land in another doorway's throat**: Donald's Dock's two Toon HQ doorways
  are 10.3 units apart and `_STANDOFFS` reaches 10, so door 0's furthest
  standoff sat 0.33 units from door 1's origin — unreachable before only
  because that doorway was sealed — and nominal-first took it, moving the
  approach 14 units onto the far side of the building. The precision probe
  caught it and skips a probe landing in a neighbour's doorway for the same
  reason. **Not driven live.**
  **`tools/validate_world` now actually runs the precision test its docstring
  has always promised** — "the centre of every landmark building must NOT be
  walkable" was in the module docstring and in no code. `solid_building_report`
  probes inward from each door at 3/5/8/12 units; on the camera-baffle change
  the three streets are IDENTICAL and each playground moves by one door at the
  deep probes.
  **INTERIORS ARE EXTRACTED TOO** (2026-08-07, docs/NAVIGATION.md "Interiors").
  A building's inside is one shipped `.bam` in its own local frame, which IS
  the frame the F1 panel reads indoors, carrying the same floors and walls a
  street does plus `door_origin` and `npc_origin_*` as named nodes — so the
  hand interior graphs stop being the only source for any of it.
  `extract_world.INTERIORS` writes `indoor0` / `indoor1` / `indoor2` /
  `gagshop` / `petshop`, keyed on the graphs.json key, which is the whole
  integration: `region_for_leg` keys on `leg.graph_name`, so the file existing
  is what turns the room's legs onto the field. Three rules differ from a
  street and each was measured: **the room is the component the SPAWN is in,
  not the largest** — an interior's walls trace its perimeter while the floor
  runs on past them, so `main_body` picks the wrong side of the wall for five
  of seven shells; **`low_ground` is not computed**, since Toon HQ's sunken
  middle is at z −5 and the pond waterline would call that room a lake; and
  **two shells with the same door are one region, INTERSECTED** —
  `toon_interior` and `toon_interior_2` are different rooms with identical
  `door_origin`/`npc_origin_0`, so `match_interior` can never separate them and
  only the intersection is true whichever one the toon is in (a union would
  route through the other's wall; it costs 46.3 sq units at the edges and
  nothing on the walk). The three labels ride in a `labels` map keyed on
  `graph_io`'s own vocabulary, and `_target_point` prefers them exactly as it
  prefers an extracted door approach. **`expected-spawn` is a FIXED OFFSET from
  the door and it is the strongest number here**: fitted on the three recorded
  spawn nodes (worst residual 0.033 units) and then confirmed where it was not
  fitted — the first indoor pose of a visit is the derived spawn to **0.01
  units** over every recording on disk, including `toonhq` and `gagshop`, which
  never recorded a spawn node at all and fall back to their doormat 8.5 and 2.4
  units away. **It does NOT tighten `match_interior` and cannot**: a spawn is a
  fixed offset from a door origin, so the gap between two spawns is the gap
  between two doors, which is the game's — the closest unnamed pair goes 4.194
  → 4.14, i.e. the read-error budget is 1.07 units where it was 1.10. What it
  buys is accuracy and coverage, not separation. It also made
  `graph_io.named_interiors` load-bearing to the decimal: the gag shop and
  `toon_interior` share a `door_origin`, so their spawns are the SAME POINT and
  only the named-door exclusion keeps NPC buildings identifiable — which is why
  `extract_world` prints the separation table every run. Recall against every
  recorded indoor pose is 99.2 / 92.3 / 98.8 / 99.7% and `evaluate_field_nav`
  drives 20/20, both directions, at the leg's own 2.5-unit radius. **Toon HQ's
  desk is FM-84 and the region turned out to be RIGHT**: `HQ_interior` models
  the officers' counter as a 19x19 hole in the floor ringed by
  `counter_collisions`, and the recorded walking poses stop dead at y ≈ 19.1,
  which is that plane less the toon radius — while the 51 036 ticks INSIDE the
  ring arrive by a **single-tick jump of 5.6-11.1 units** (7 such steps on
  disk, every one starting on the counter face), i.e. the game PLACES the toon
  beside the officer when the conversation starts, and the hand `npc` node at
  (−11.17, 22.67) is a spot no walk can reach. What is left is an ARRIVAL
  question and it is the one thing to watch live: the old goal was unreachable,
  so the leg completed only on the placement — which meant it finished exactly
  when the conversation had started — while the derived goal is reachable and
  the 2.5-unit radius can complete the walk about a unit before the toon
  presses into the counter. Shipped on the user's call 2026-08-07. **None of
  this has been driven live**, the hand graphs
  are untouched, and a leg still needs its graph entry — `apply_mission`, the
  door guard in `steer_leg` and the visualizer all reach for
  `nav.graphs[leg.graph_name]`, so an interior with a region and no graph
  cannot be routed yet.
  **THE WHOLE GAME IS EXTRACTED AND ROUTABLE, AND NONE OF IT HAS BEEN DRIVEN**
  (2026-08-08, docs/CROSS_TOONTOWN.md). Thirty outdoor zones: all 7 playgrounds,
  all 17 streets, Goofy Speedway, Acorn Acres, the golf hub and the four Cog HQ
  courtyards. **Transport between hoods is WALKING** — Toontown is one connected
  walking graph, the DNA names every tunnel, and a cross-hood route is the same
  playground→tunnel leg the bot already drove, once per zone crossed. Nothing in
  the navigation stack changed.
  Four things carry it. **§0 was a one-line parse bug that blocked everything**:
  TTR's XML converter omits an attribute whose value is ZERO, so four street
  DNAs — including Tenor Terrace, the only way into Donald's Dreamland — died on
  `int(sp.get("id"))`; `ttr_dna._num` defaults them, as `_xyz` and `_heading`
  always did. **`ttbot/world_index.py` is the one rule the four
  "the playground is TTC" tables now derive from** — a stdlib-only leaf that
  reads `data/world/*.json` as an index (key, human NAME, kind, and every tunnel
  with the key of the zone on the other side) rather than as geometry; the
  display name is written by `extract_world` and must be the `task_vocab`
  spelling verbatim, because that is the closed vocabulary the book's location
  box is matched against, so read the other way this IS the book's name→key map.
  **`street_playgrounds` takes two sources, graph first** — the hand labels are
  what a leg TARGET resolves against and they are inconsistent by history, so
  the extraction only fills in the twenty-four zones no graph covers; a HUB
  counts as a street here, which is the whole of FM-66 (Goofy Speedway is one
  tunnel from home and `area_is_workable` now says so). And **a zone with a
  region and no hand graph is DRIVABLE**: `NavigationResources.ensure_graph`
  records the absence instead of raising, `graph_for` hands back an empty
  `nx.Graph` so `node in graph.nodes` is False at every call site, and the leg
  runs on the flow field aimed at `TunnelTarget`'s extracted mouth — whose FIRST
  label is the extraction's own, because the guesses `<dest>`/`<dest>-tunnel`
  miss on three of the six graphed streets and on Alto Avenue the guess `ttc`
  lands on the wrong tunnel (its graph labels the LOOPY LANE one that).
  Two extraction bugs the new zones found, both the same one — `shapely.contains`
  and the 1-unit raster are not the same test, and `APPROACH_MARGIN`'s fallback
  was ordered by DISTANCE, which is arbitrary among candidates that all hug the
  edge. Ordering it by how far INSIDE a candidate sits moves **5 of 561 doors
  and 3 of 58 tunnels**, all by 0.5-1.0 units, all in newly extracted zones,
  **nothing in Toontown Central or on its streets**.
  Validated two ways: **0 door and 0 tunnel approaches off the walkable region
  anywhere**, and `evaluate_field_nav` **1 243/1 269 (98.0%)** with *not one of
  the 26 failures starting at a tunnel* — so every crossing a route uses is
  drivable. The 26 are **pocketed doors**, 43 of 561 in Alto Avenue (11), Pajama
  Place (19), Lullaby Lane (10) and Baritone Boulevard (3), plus the playground
  Toon HQ / shop approaches of the four new hoods. That costs a VISIT to those
  buildings and costs a passing route nothing.
  Two things a route still cannot do: a **cog PATROL needs a hand graph** (its
  ends are the waypoints BESIDE the tunnels), and a **Cog HQ courtyard is a
  one-way door** — the game ships no outbound `linktunnel` from any of the four,
  so `area_is_workable` is False there and a route may end in one and never pass
  through it.
  **`data/street_cog_spawns.json` is derived from the GAME now**, not the wiki:
  `tools/street_cog_spawns.py` reads open-toontown's `SuitPlannerBase.
  SuitHoodInfo` for all 17 streets and reproduces the three hand-collected TTC
  rows to the percent (`KNOWN_ROWS` asserts it every refresh; the department
  order is `c,l,m,s` = Bossbot/Lawbot/Cashbot/Sellbot and getting it wrong swaps
  two silently). **The data came with a hazard so it came with a guard**: the
  table carries the LEVEL band, and Polar Place is 85% Lawbot at levels **7-9**
  against Loopy Lane's 70% at 1-3, so `_best_street_for_dept` ranks the toon's
  OWN HOOD first and `_resolve_cog` passes `DEFAULT_COG_PLAYGROUND` (`ttc`) when
  the location is unknown — same shape as `DEFAULT_FISHING_PLAYGROUND`.
  What is NOT done is docs/CROSS_TOONTOWN.md §6, and it cannot be done offline:
  `whole_line_score`'s calibration was measured on the 12 location boxes in
  `recordings/`, all Toontown Central, so a hood with longer or shorter street
  names is untested — and the stake went UP, because the derived table now maps
  all seven playgrounds, so a misread is a wrong graph key rather than a refusal.
  Capture a location box per hood on the first cross-hood run.
- **Cog avoidance + homing (VFH)**: `ttbot/navigation/gap_planner.py` — pure module; cogs,
  corridor walls and shop doors paint blocked bearing-wedges over ±100°,
  steering targets the free gap nearest the route pull. A locked homing target
  gets a lane cleared of **every** painter (`_clear_home_lane`), not just its
  own cog wedge — the graphed corridor is a narrow band and cogs wander the
  whole street, so walls and doors otherwise cover the cog the bot is trying to
  walk into (FM-14, second half). `ttbot/navigation/cog_avoidance.py`
  keeps threat assessment, the opt-in ghost memory (`--ghost-danger`), and
  the homing mode (`set_home_target` — locked target's wedge un-painted,
  its bearing becomes the pull; `--home-cog` on navigate_street). A homing spec
  is a *label* plus an *allow-list of classifier names* (empty = `"any"`, which
  needs no classification), and the level floor is **lenient**: only a level
  actually read below it rejects. Both because the task's word and the
  classifier's word are different vocabularies — arming the card's literal
  `"Cogs"` is FM-14, where a generic hunt avoided every cog on the street.
  `task_resolver.homing_spec` is the one translation between them. Leniency is
  what makes the **lock re-check** load-bearing: the level pass needs a ~30 px
  tag, so a cog locked at distance is locked on `level=None` and its real level
  lands seconds later — `_update_home_lock` re-runs the spec against the locked
  track every frame and drops it the moment a READ contradicts it (FM-18, the
  live "homes into a level 2 while hunting 3+"). A regression to *unread*
  contradicts nothing and keeps the lock; that asymmetry is the whole design.
  `ttbot/navigation/door_avoidance.py` is the key-level door veto, with a `target_door`
  whitelist for deliberate entry (`navigate_street --target-door <id>`).
- **Mission FSM / integration seams**: `ttbot/mission/mission_contracts.py`
  (AnomalyDetector/StateHandler protocols, TickSnapshot, HandlerResult,
  PlanFailure, the `wiggle_pulse`/`wiggle_sweep` motor primitives,
  BotStatus, AnomalyKind→state map) — the contract layer, documented in
  **docs/INTEGRATION.md** (read it before touching the FSM). `ttbot/mission/navigate_mission.py`
  owns the MissionRunner FSM: ACQUIRING/DRIVING/ENTERING_TUNNEL/TRANSITION
  + IDLE/BATTLE/RECOVER_DOOR/RECOVER_LOCALIZATION/RECOVER_LAFF/RECOVER_STUCK/RESET/RETURNING; recovery
  modules register detectors + handlers ONLY in the marked
  `wave-2 registrations` seam in `main()`. **Adding a recovery is four edits**:
  an `AnomalyKind`, a row in `ANOMALY_TARGET_STATE`, a state constant added to
  `HANDLER_STATES` (which is what `update()` dispatches on — a hand-written
  tuple is how RECOVER_LOCALIZATION was first added and silently never
  ticked), and a registration. What a recovery may *report* is the same five
  outcomes as every other: BUSY (optionally steering, holding forward, or
  wiggling), DONE, DONE-with-`reset_graph` ("recovered, but somewhere else"),
  ESCALATE, or **DEFER** — "I cannot start and I have changed nothing, give
  the tick back" (2026-08-05, FM-58). DEFER exists because a recovery whose
  only tool is blocked by its own TRIGGER is not a recovery, it is a way of
  dropping out of the loop: the book reset used to hold indefinitely for an
  icon the game hides while a battle forms, and it held in a state that polls
  no detectors (`_poll_detectors` runs only in DRIVING, so LOW_LAFF is off)
  and that `BATTLE_ENTRY_STATES` excludes — so the fight was never fought and
  the toon stood there until it went sad. The runner RESTORES the pre-anomaly
  state's clocks rather than re-entering it (restamping would re-earn the
  stall window every lap and eat the watchdog that fired), and a defer emits
  no `handler_outcome`/`reset`, so no budget is spent on a recovery that never
  ran. Legal only while the handler has touched nothing — a reset with the
  book already open over the F1 panel must HOLD, or the run drives blind.
- **The live loop's own state** is `NavigationResources` (graphs / planners /
  per-leg targets) and `DrivingState` (the route, the pose, the per-tick door
  readout, a one-tick-old `plan_failure`) — in `ttbot/mission/navigate_mission.py`, and the
  reason the tick body's steering is module-level `apply_directive_keys` /
  `drive_tick` / `plan_leg` / `steer_leg` / `tunnel_tick` instead of 150 lines
  of `main()` reading a dozen closure locals. They are unit-tested
  (`tests/test_drive_tick.py`) — `main()` itself still is not, so anything moved out
  of it gains coverage it cannot otherwise have. `DrivingState`'s three
  invalidation rules are methods (`invalidate_route` / `clear_perception` /
  `begin_tick`) precisely because they were scattered assignments that went out
  of step. **RETURNING** is the one non-recovery handler state: a leg carrying
  `teleport_to` (built by `task_missions._return_leg`) is finished with the
  Shticker book's *Back to Playground* instead of by walking the street to its
  tunnel, since everything the toon wants in the playground — Toon HQ, the gag
  shop, the tunnel to a sibling street — is on the far side of that walk. It
  borrows the RESET handler and takes NO stub (`StopHandler` would report DONE
  without touching the book), so with no handler registered the leg is simply
  driven on foot as before.
- **Where the toon is** is `runner.current_area.graph_key` (CurrentArea):
  seeded by the INIT book read, then by every zone transition. It is the
  STREET graph when the toon is on a graphed street, NOT the playground —
  `task_missions.build_task_mission(dest, current_graph=...)` keys the
  approach legs off it (already there / walk out of the playground / walk off
  the wrong street first), so every leg plans in the frame it runs in.
- **Recovery modules** (all default-ON flags): `ttbot/combat/battle_handler.py`
  (bump-a-cog → fight via combat stack, 2+ cogs → run away → reset chain;
  real clicks gated behind `--battle-live`, default OFF. **An UNRESOLVED fight
  with the battle UI still on screen re-enters the fight loop rather than
  escalating** — FM-58's other half: escalating there hands the RESET chain a
  job the book cannot do (the game will not serve the book mid-battle) while
  nothing is fighting the fight, since `BATTLE_ENTRY_STATES` excludes RESET so
  the runner cannot come back to it. `max_attempts` (3) is what still
  guarantees an exit; the separate exit-unconfirmed retry keeps its own
  deliberate "once", since that path says the fight reported a win the screen
  has not caught up with, which one fresh look settles); `ttbot/recovery/door_recovery.py`
  (wrong shop door → 180° turn → walk out → reacquire.
  **WHICH BLACK SCREEN THIS IS, IS A QUESTION ABOUT WHERE THE TOON WAS
  STANDING — not about which leg it was on** (FM-86, 2026-08-08,
  `ttbot/mission/entry_check.py`). The gate used to be the leg's
  `drive_through` flag, on the reasoning that a tunnel leg's black screen IS
  the transition it was driving into. It is not: it is A transition. Live, the
  toon walked into TTC's **Pet Shop** 1.6 units off its doormat and 70.7 units
  from the Loopy Lane tunnel, the leg advanced anyway and `CurrentArea` moved
  to `loopylane` — so the rest of the run planned in a zone it had never
  entered; and on a VISIT's own door leg it entered a nameless door **25 units
  short** of the one the card named, twice, and walked to the wrong NPC. The
  answer was always available: the last pose the F1 panel READ before the
  blackout, against the zone's extracted door AND tunnel table
  (`task_resolver.world_entrances`, the same `data/world/<zone>.json` the doors
  already come from). Three rules, each measured. **The target is an IDENTITY,
  not a point** — Toon HQ's two door origins are 26 units apart and both lead
  into Toon HQ, so a nearest-point comparison calls 14 of its own arrivals on
  disk a wrong door. **Nothing within `MAX_GAP` (20) is UNKNOWN, never wrong**:
  the pose can be seconds and tens of units stale on a bad OCR patch, and
  UNKNOWN means "behave exactly as before this existed". And `MARGIN` (6.0) is
  `WRONG_DOOR_MARGIN`'s measurement — the tightest extracted door pair in the
  game is 18.3 units, so a wrong verdict needs the toon on the neighbour's
  doormat. `python -m tools.eval_entry_check` scores it over every zone
  crossing in `recordings/` with an identifiable target: **354 → 339 EXPECTED,
  10 UNKNOWN, 5 WRONG, and all five WRONG are real mistakes**, zero legitimate
  arrivals refused. **IT IS POLLED IN ENTERING_TUNNEL TOO, and leaving that
  state out was the first thing the live run caught.** The reasoning had been
  that the state is entered only by ARRIVING at the leg's own target and that
  over 132 such recorded crossings the nearest entrance IS the target every
  time — true, and measured before the door-entry sequencer existed. With the
  sequencer in the tree every crossing goes DRIVING -> ENTERING TUNNEL -> DONE,
  so **a run that entered three doors emitted ZERO `entry_crossing` rows**
  (live 2026-08-08), which is exactly what an EXPECTED-included event stream is
  for. That state holds forward BLIND from a standoff several units out, which
  is how a neighbour's mat gets crossed at. A detector opts in with
  `POLL_STATES` and this is the only one that does, so the stall / coords-lost
  / low-laff watchdogs are unmoved — their questions are ones a doorway answers
  wrongly on purpose. In ENTERING_TUNNEL a crossing is EXPECTED **by
  construction** and the leg flag is not consulted: "a waypoint leg's black
  screen is always wrong" is the one branch that fires without the geometry
  agreeing, and a mislabelled snapshot reaching it there would make an anomaly
  of every legitimate tunnel entry.
  **LIVE 2026-08-08, four runs, zero false positives**: every door and tunnel
  crossing judged, `crossed at the door to Seltzer Bottles and Cans, as
  planned` with the toon inside talking to Sid Seltzer, the same for Cast Iron
  Kites, `crossed at the tunnel to punchlineplace, as planned`, and
  `this zone has no extracted entrances` on every interior exit — the
  abstention working. A WRONG verdict is still unseen live: the bot entered the
  right door every time, and the two reproductions on disk were chance events
  that did not recur.
  **A calm exit that walks straight back in is not a recovery**, so two loops
  are closed with it: a confirmed wrong door is priced up in the flow field for
  the rest of the run (`NavigationResources.avoid_entrance` — COST only, never
  a mask cut, because a keep-out big enough to cover a doormat can pinch a
  street in two), and `TaskExecutor.max_wrong_door_visits` (3) bounds it
  anyway, returning to the playground to replan and failing the task loudly if
  even that is refused. **The cost layer is the weaker half and the numbers say
  so** — simulated over the real Loopy Lane region it moves the route's closest
  approach to the offending door 7.09 -> 8.82 units, which is the right
  direction and not much, because the follower's own envelope is ±15-20 units
  (FM-72) and the route was never what put the toon on that mat. The BOUND is
  what guarantees termination. **The next lever is `DoorGuard`'s table**: it
  assesses the hand graph's door NODES, and on that door the node sits 9.8
  units from the extracted approach the toon was 1.8 units from — the guard
  read `distance 11.09, block_forward False` while the toon stood on the mat.
  Pointing it at `task_resolver.world_entrances` is the fix and it is a
  steering change, so it wants its own live run. `_reconcile_leg_with_area` stops parking silently when
  the toon is on a STREET the mission has no leg for — that IS a wrong tunnel
  into a workable zone — and asks for the reset once per observed area; in a
  playground it still parks, because Back to Playground is not drawn there
  (FM-31). Every judged crossing emits an `entry_crossing` event, **EXPECTED
  ones included**, because a wrong-door line alone cannot tell "it was right
  every time" from "it was never wired", and never-wired is the state this bug
  lived in.
  **A DOOR AND A TUNNEL ARE THE SAME BLACK SCREEN**, and this module used to
  assume every one of them was a door. **The GEOMETRY is now the discriminator
  and the book is the fallback**: an entrance knows whether it is a doorway or
  a tunnel and, if a tunnel, where it goes — so a wrong tunnel resolves in one
  tick to "you are in Punchline Place now" (`reset_graph`, and the run replans
  there) whenever `area_is_workable` accepts the destination.
  **WHEN IT DOES NOT, THE TOON TURNS ROUND AND WALKS BACK THROUGH THE TUNNEL**
  (2026-08-08, the second half of FM-86). Reporting the zone's NAME with no key
  hands the loop's gate the FM-66 escape, and **BACK TO PLAYGROUND CANNOT LEAVE
  A NEIGHBOURHOOD** — live 2026-08-08 (`recordings/20260808-154249-flight`) a
  Punchline Place hunt took the Donald's Dock tunnel, the teleport moved
  Barnacle Boulevard → Donald's Dock Playground (still unroutable), and
  `TaskExecutor._after_reset` then resumed the Punchline Place hunt THERE — its
  `load_mission` cancelling, on that same tick, the second escape the loop had
  just asked for. Detection was never the hard half of that incident; the
  console said the right thing throughout. **Resuming is refused**
  (`_landed_somewhere_unworkable` reads `CurrentArea` and parks the task loudly
  on a NAME with no key, a positively read place the graphs do not cover, while
  an area with neither name nor key stays "I do not know", which is the state a
  resume is FOR) — and the ~40 s that reaches it is now the LAST move rather
  than the first, because a tunnel is TWO-WAY and the toon emerges at its mouth
  facing away. `TURN_180 → WALK_OUT → WAIT_STREET` needs a heading and nothing
  else — no graph, no region, no coordinate frame for the far side, which is
  exactly what a zone like `dd_1100` has none of. **LIVE 2026-08-08, the user
  walking the toon into the tunnel by hand** (`recordings/20260808-183921-flight`):
  a real read at `(369.7, -35.0) h=180.0` in Barnacle Boulevard, a 1.8 s turn
  to 19.9°, a 2.44 s walk of 40.6 units, black screen, and a real read at
  `(780.6, 90.9)` — the Punchline Place mouth. Three rules. **ACROSS A TUNNEL the entry heading
  must be a REAL read in the NEW zone**: `WAIT_INTERIOR` gated on
  `coordinates_ready`, which is true for the whole time the reckoner bridges
  the crossing on keys held on the OTHER side — measured on this episode,
  heading 121.5° in Punchline Place against the true 180.0° in dd_1100 — so it
  also asks `not dead_reckoned`, a fifth consumer that must see through the
  bridge. **A DOOR IS EXEMPT, and a whole session went into finding out why it
  has to be.** Without the gate a door captures a heading from BEFORE the
  crossing — the bridge replays the old zone, and `not black_screen` is not the
  end of the transition because the loading fade is not uniformly dark enough
  to hold the flag — so Rubber Chicken Sandwiches aimed at 287 where the door
  was at 73, **214° out**, while Toon HQ did the same thing and WORKED because
  its street and spawn headings coincided inside the 20° tolerance. WITH the
  gate, the door does not get an accurate turn either: **the panel is legible
  on screen and the reader delivers nothing** (`coord-lock 0%` for a whole
  14 s episode, `panel_locator` offering boxes hard against the top of the
  frame, which FM-59 refuses by design), so the phase times out and escalates
  into the Back to Playground it exists to avoid — taking the executor's
  wrong-door VISIT with it, since that waits on `zone_verdict`, published on
  the far side of the gate. A blind REVERSE was built for that and escalated
  too; it is reverted, plumbing and all. **The wrong-door VISIT stays the
  default** (`--wrong-door-dwell` 2.0): the walk to the NPC is on graphed
  routes and needs no indoor heading, which is the one thing a door cannot
  supply. Anyone returning to the 180 indoors should fix `panel_locator`'s
  interior tracking FIRST — the turn was never the blocker. docs/FAILURE_MODES.md
  FM-86 "the heading is on the screen and the reader has not got it" has the
  four recordings.
  **Every failure falls back to the old
  report**, never an escalation — including a tunnel landing whose panel never
  reads, where the table already knows the answer a reset would go looking for;
  the one exception is a `WAIT_STREET` timeout, where the toon is already on
  its way back and a reset from the near side works. And the retreat is
  **bounded per run** (`max_tunnel_retreats` 3): it lands the toon at the same
  mouth on the same leg, and `_note_blunder` deliberately does not price a
  tunnel up (other legs drive into one on purpose), so the counter is what ends
  the loop at the stand-down. **`retreat_walk_timeout_s` (5.0 s) is LIVE-
  measured and the offline number was a trap**: `tools/eval_tunnel_retreat`
  scores 139 recorded tunnel landings at a median 5.9 units from mouth to
  landing pose, but a cross-hood `dest_key` is a game zone id no `data/world`
  file is keyed on, so the harness skips exactly the case that matters — the
  real walk was **43 units**, and a 2.5 s budget sized on the median missed the
  crossing by one tick and emitted a false stand-down for a toon already on its
  way home. **VERIFIED on a second run**, both entrances forced by hand
  (`recordings/20260808-184913-flight`): the door became
  `executor: wrong door -- taking the visit over` → NPC → out → hunt resumed,
  and the tunnel `handler_outcome DoorRecoveryHandler DONE "door recovery:
  walked back out of Donald's Dock" reset_graph: false` **9.4 s** after the
  crossing, against the ~40 s teleport into the wrong hood. Still unseen live:
  a retreat that FAILS, so `_stranded` and the retreat bound are tested offline
  only.
  The real escape from ANOTHER hood is still the map-page teleport
  (§00), unbuilt. A cross-hood tunnel is NAMED now too
  (`entry_check.HOOD_NAMES`): the extracted label is the two-letter hood code,
  so the stand-down used to report the toon stuck in "dd"; in-hood tunnels keep
  their label, because all three of TTC's are `dest_hood: tt`.
  The book is still asked whenever the geometry names nothing, and it is the
  only thing
  in the bot that observes which zone this is: it cannot be
  opened mid-tunnel (a tunnel is an animation, not a place) but it opens fine on
  either side, and inside a building it names the STREET the building is on. So
  the new `IDENTIFY` phase — `BookResetMachine(read_only=True)`, injected, so
  this module keeps its light imports and with nothing wired behaves exactly as
  before — reads the map page and compares: the zone the runner already believes
  means a DOOR and the walk-out proceeds unchanged; a different one means a
  TUNNEL and reports `done(reset_graph=...)`, the "recovered, but somewhere
  else" outcome the runner already acts on, so the toon replans from where it
  actually stands rather than being teleported home to find out. **Every way of
  NOT getting an answer falls through to the walk-out** — a book that will not
  open, a page that will not read, a reader that raises — because walking back
  out of a door the toon really did come through costs three seconds and
  abandoning a real door recovery costs the leg. The entry heading is captured
  BEFORE the book goes up and IDENTIFY holds the toon still, or the 180 would be
  measured from a pose the toon has left. A `DEFER` from the machine is turned
  into BUSY here and never propagated: the runner would hand the tick back to
  DRIVING, which would drive the toon further into wherever it is.
  **IDENTIFY RUNS BEFORE ANYBODY COMMITS, and that ordering is the fix**
  (FM-83, live 2026-08-07): `task_executor` also answers a wrong door — as a
  visit nobody asked for, walk in / dwell / walk out on graphed routes — and it
  CLAIMS THE TICK while it does, so the loop's `executor_handled` branch skips
  the driving path and this handler's turn command is never applied. Measured:
  `keys={'up': False, 'left': False, 'right': False}` on all **369**
  RECOVER_DOOR ticks with the heading frozen at exactly 180.000, while the 8 s
  turn timeout ran anyway and escalated a working recovery into the ~40 s book
  reset. So the verdict is PUBLISHED (`zone_verdict`), the executor's takeover
  waits for it (`wrong_door_ready` — a tunnel is never taken over, since there
  is no building to visit and no doormat to walk out of), and on a DOOR verdict
  this handler enters `HANDED_OVER`: BUSY for ever with **no timeout of its
  own**, because the bound is the executor's give-up clock and a second clock
  racing it is the whole defect. The takeover's entry edge became a per-episode
  latch cleared where `_prev_state` is — once it fires the executor is in
  INSIDE and `_step_run` is never reached again.
  **AND A VISIT'S OWN DOOR IS EXEMPT FROM ALL OF IT** — its door leg is
  drive-through, so `WrongInteriorDetector` never sees the entry, and the
  intended door and a NEIGHBOUR'S are the same signal indoors too: the street's
  buildings share a handful of layouts, so both drop the toon on the same spawn
  in the same graph and `match_interior` names it happily. It is answering
  *which layout*, and no answer to that names a building — so the visit walked
  to the wrong NPC and acked. Position inside cannot fix this; the only place
  the two differ is WHICH DOOR the toon stood at when it crossed.
  `task_missions.wrong_door_reason` compares the last pose read BEFORE the
  blackout (the entry loses the coordinates) against every door in the zone,
  and a mismatch becomes the existing `wrong_door=True` visit — walk in, dwell,
  walk out, do not ack. **The table is the EXTRACTED world and the hand graph
  may not contribute a point to it** (`task_resolver.world_door_points`): the
  streets agree 30/23/43, but the TTC playground has **9** extracted doors
  against the graph's **2**, and the seven it never recorded are exactly the
  ones a playground VISIT now routes to; where both know a door they disagree
  by up to **7.1 units**; and `_world_doors`' named-only filter drops the 5
  nameless doors per street, which a toon can walk into just the same. So the
  target is the `door_point` (the extracted approach), `TaskMissionPlan`
  carries it, and one table answers everything. `WRONG_DOOR_MARGIN` 6.0 is
  MEASURED against that table: the tightest pair anywhere is **18.3 units**
  (Donald's Dock) and **26.0** on every TTC street, so the margin needs the
  toon 3 units past the midpoint — standing on the neighbour's doormat —
  while a leg arriving 7.0 units off toward it differs by only 4.3. Silence is the default for every kind of
  not-knowing, because a false positive costs the task and a false negative
  costs one round trip the book will not tick);
  `ttbot/recovery/watchdogs.py`
  (coords-lost → RESET, laff-floor-10 → RECOVER_LAFF, stall → RECOVER_STUCK.
  `StallDetector` may
  only count evidence the toon really is or is not getting anywhere, and net
  displacement is not that evidence: a cog hunt is a **shuttle** whose every
  turnaround puts the toon back where it was 45 s and 900 units ago, which the
  hard threshold read as `2.2 units moved in 45s` and reset a healthy run over,
  FM-29. Two guards, because they cover different halves: a **leg change**
  re-bases the tracker — arrival is the mission advancing, by definition — and
  the hard threshold takes the same *spread* escape the soft one always had, at
  `hard_spread_units` 30, which a homing excursion inside a single leg clears
  and a cog standoff shuffling in 8 units does not);
  `ttbot/recovery/lag_hold.py` (2026-08-08, FM-87 — **LAG, and the teleport it
  causes is decided by a RACE**. A stall takes the F1 readout with it,
  `CoordsLostDetector` fires at 10 s, `COORDS_LOST` is the one anomaly still
  mapped straight to RESET, and the reset then finds no book icon — the states
  that stop the game serving the toon are the states that hide it — so it
  DEFERs and bounces for as long as the stall lasts. Two things are wrong
  there. **The icon comes back before the panel does**, every time: it is a
  template match on static chrome and the panel needs an F1 press, an OCR pass
  and five smoother samples, so "the corner serves the book again" IS the tick
  the teleport commits on and nothing re-examines the evidence. In
  `book_reset`, a reset stamped `anomaly:COORDS_LOST` **that has clicked
  nothing** must now watch the loss continue for `COORDS_RECHECK_S` (3.0)
  before its first click, and any REAL coordinate read inside that window
  stands it down (`_cause_has_cleared` -> DEFER). Narrow three ways and each
  matters: that context only (a readable panel disproves a lost lock and
  nothing else — a wedge is just as wedged with the coordinates back),
  `untouched` only (past the first click the reset owns screen state the runner
  cannot see), and a real read only, never the dead-reckoning bridge, which is
  a fourth consumer that must see through it. **And a deferral has no end** —
  nothing counted the laps, so a stall that never clears is a run that never
  stops and never gets anywhere. `MissionRunner.on_defer` reports every lap and
  `DeferralWatch` is the clock: `--lag-hold` seconds (180, the same
  `world_freeze.FREEZE_SECONDS`, and it may not be shorter than the client
  restart it is waiting for) parks the run and stands `--auto` down. It
  deliberately does NOT try to name the cause — while the corner refuses the
  book the reset cannot run whatever the cause is, so waiting costs nothing
  that was not already lost.
  **THE OBVIOUS DISCRIMINATOR WAS BUILT, MEASURED AND DELETED; do not rebuild
  it.** "A live client keeps DRAWING", scored as the mean absolute difference
  between consecutive frames at 100x75 grey, looks superb against DRIVING —
  `20260806-044210` frozen in RESET medians **0.11** against **15.22** driving.
  It is a mirage, because **a blind bot RELEASES ITS KEYS**: the toon stands
  still and the scene goes quiet for a reason that has nothing to do with the
  client. Over 3 080 consecutive-frame pairs from the eleven recordings whose
  `COORDS_LOST` episodes are known wedges, blind-but-live medians **0.22**
  against the frozen client's **0.11**. Replayed over all 257 recordings the
  prototype would have held — and after three minutes PARKED — **15 of the 45**
  recorded `COORDS_LOST` episodes the reset chain recovers today. Measure the
  population the bot's own behaviour creates, not only the two you set out to
  compare. **NOT LIVE-RUN, and no recording on disk shows the user's own
  incident**: all 45 recorded `COORDS_LOST` resets are panel failures with the
  world plainly still moving, so both fixes are reasoned from the mechanism and
  from FM-75's three frozen sessions rather than from the incident);
  `ttbot/recovery/unstick_recovery.py` (2026-08-02 — the toon is wedged on street geometry, so
  **jump and drive out of it** before the book teleport gets its turn. STALLED
  used to map straight to RESET, and that is a minute of the run to fix
  something a hop and a turn usually fix in three seconds; now it lands in
  RECOVER_STUCK, whose ESCALATE *is* the old path, one handler later. One round
  is forward-plus-one-rotation-key for `turn_seconds × round` (LEFT on odd
  rounds, RIGHT on even, capped at 2 s ≈ 180° at the measured 91 deg/s) then a
  straight surge, with **jump pulsed through both** — `HandlerResult.jump` →
  `Directive.jump` → `KeyController.set_jump`, a fourth key held BESIDE the
  three steering ones rather than a fourth field on `ControlCommand`, which is
  the follower/avoidance seam and is read by the recorder, replay and
  visualizer. Three things carry it. The turns **grow and alternate**, because
  the cheap nudge frees a toon on a kerb and only a cornered one needs walking
  out through an arc, and which side works is a property of the geometry, so
  trying one side harder and harder spends the budget on the wrong answer. The
  escape test is **the screen's pose, never the bridge's** — this handler holds
  forward into the very obstacle that stopped the toon, which is exactly the
  input dead reckoning turns into 20 units/s of imaginary progress, so
  `snapshot.dead_reckoned` is consulted here for the same reason `StallDetector`
  consults it; that is a third consumer that must see through the bridge. And
  the budget is **per episode, not per entry**: `round` survives a DONE, so a
  toon that breaks free, drives four seconds and wedges again resumes at the
  next turn size up rather than re-trying the nudge that already failed, and the
  episode ends in the reset after `max_rounds` instead of looping the 15 s stall
  window forever — only a quiet minute, or the escalation itself, clears it);
  `ttbot/recovery/localization_recovery.py` (the planner refused the position as off-graph →
  wiggle → re-plan → escalate after 2 attempts, FM-21. The cheap explanation is
  an **OCR misread**, so it is tested before the expensive one; verification is
  the runner's own retry, not a second planner, which is why the module needs
  no graph, planner or capture and is pure state over a clock);
  `ttbot/recovery/laff_recovery.py` (below the laff floor → **stand still and heal**, then
  resume the leg on its own — no START button, which is what `--auto` needs.
  LOW_LAFF used to map straight to RESET and that LOOPS (FM-34): a book teleport
  heals nobody, so it parked the toon in the playground, the executor resumed
  the task, and the dial still read 5 three seconds later — and fired *in* the
  playground the reset detours through Go Home and the estate (FM-31) to arrive
  back where the toon was standing. Two things it does besides wait. **Where it
  waits matters**: a toon only heals in a playground, so a low reading taken
  elsewhere buys ONE escalation into the reset chain and waits on the far side
  of it; `max_trips` is what makes that a step rather than the loop, since the
  budget is refilled by a real recovery, never by being re-entered. And **the
  place is the GRAPH KEY, never the name** — `CurrentArea` calls a TTC street
  "Toontown Central" too, so a name test would wait out a street forever; an
  unknown key counts as "not here", which costs the one trip that then reads it.
  The same floor at START is `preflight`'s new **HEAL** verdict, which `--auto`
  answers with `note_waiting` — the list and the pick are kept and the repeat
  guard is rolled back, because four polite retries inside a minute used to
  stand the whole run down for a condition that was always going to clear. Its
  `heal_budget_s` is the honest end for the case nothing here fixes: a toon
  parked on a STREET between tasks, where nothing drives it home);
  **A COMPLETED RESET NOW READS WHERE IT LANDED** (FM-82, 2026-08-07): the
  blackout proves a teleport STARTED and nothing else, and the destination used
  to be inferred from the map page read BEFORE the button was clicked, on the
  rule "Back to Playground goes to the playground of the zone you are in".
  That rule holds for a graphed street and fails in the two cases a reset is
  usually escaping — the **Go Home detour** is taken PRECISELY because it does
  not hold (FM-66), so the reported landing was the zone that was FLED; and a
  toon that arrived somewhere nobody planned was never where the runner thought
  it was, so the reading is a surprise and inferring from a surprise compounds
  it. `BookResetMachine` continues past the blackout into a **landing pass**
  (`LAND_LOAD -> OPEN -> MAP_TAB -> READ -> LAND_CLOSE`): wait for the
  destination to draw, re-open the book over it, read "You are in:" again, shut
  the book. The user confirmed the precondition live — after a Back to
  Playground the book behaves normally and the map page works as it always
  does. Reported as `BookResetResult.landing` beside the pre-teleport
  `location`, and the handler prefers it. **The two are resolved by different
  rules and getting that backwards is worse than not reading at all**: an
  OBSERVED landing says where the toon IS, so it resolves STREET-first
  (`bot_init.location_graph_key`, shared with INIT so a map page means the same
  thing whoever took it), while a PREDICTED one names where the toon WAS and
  what happened next was a teleport off it — resolving
  `Toontown Central / Punchline Place` street-first there hands the runner the
  street graph for a toon standing in the playground, which is FM-10 again.
  **The pass is bounded (30 s) and NEVER fatal**: the teleport has already
  succeeded, so every failure inside it finishes successfully with
  `landing=None` and the caller falls back to the old prediction — reporting
  failure would send the runner into `_fail("reset failed")` over an optional
  extra. No fixed settle after the blackout either: OPEN's FM-43 corner guard
  is a better one, because it waits for POSITIVE evidence the game will serve
  the book instead of for a duration somebody guessed. `read_only=True` is the
  same machine with the button left unclicked, for a caller that needs to know
  where it is without being teleported to find out.
  **`task_missions.area_is_workable` is the one answer to "can the run continue
  from here"** — a graphed playground, or a street with a tunnel back to one;
  graphed alone is not enough, since a street with no way home is one a mission
  can reach the middle of and never route out of. The loop checks it on every
  newly OBSERVED area (`_check_area_is_workable`, edge-triggered on the area's
  `since` stamp) and answers a refusal with the FM-66 escape on the SAME
  bounded budget the INIT survey path uses — one question however it was asked,
  and two budgets would let a run alternate between them for ever. When that is
  spent, `auto_pilot.stand_down` parks with a reason, which is the string the
  supervisor's stand-down watchdog matches;
  `ttbot/recovery/book_reset.py`
  (Shticker book: open → map page → read "You are in:" location → Back to
  Playground; the universal reset AND a ground-truth location sensor;
  docs/BOOK_RESET.md. **The location is TEMPLATE-MATCHED first, OCR only as
  fallback** — 2026-08-02: the box is a closed vocabulary in the rendered GUI
  font, so `read_location_by_template` reads it in ~10 ms with
  `task_reader.RenderedLineReader` where PaddleOCR cost seconds plus an
  engine build. The STREET line decides (0.88-0.93 with margins of 0.22+, and a
  street names its playground uniquely); **each candidate is scaled to the
  strip's WIDTH, never to its height** — FM-63, 2026-08-05, the day the reader
  was found never to have read a street at all. `_location_line_strips` ends a
  line's band at the first row carrying under 2% of the ROI width in ink, and a
  single descender is under it: "Playground" (two, 0.032-0.048 per row) keeps
  its 16-row band while "Silly Street" (one 'y', 0.008-0.016) is cut at the
  baseline and comes back 12 rows, so `whole_line_score`'s ±16% height search
  rendered every template a third too small and the true answer scored 0.311 and
  EIGHTH, behind "Elm Street". The strip is cropped to its ink COLUMNS, so the
  width is trustworthy where the height is not: `_scaled_line_score` renders
  once at a reference height, solves for the height that matches the strip's ink
  width, and tries a few scales either side. Over every distinct location box in
  `recordings/` (12) the truth now wins on all of them and the four estate boxes
  — which are in no vocabulary and MUST refuse — top out at 0.453 against a 0.60
  accept; the "You are in:" line is weaker —
  every candidate shares the prefix — so it is prefix-cropped.
  **THE PLAYGROUND LINE ARBITRATES THE STREET LINE, and reading it second cost
  whole zones** (FM-83, live 2026-08-07): line 2 was matched against all twenty
  streets at once, and at HUD size several are near-anagrams, so a map page
  plainly reading *Donald's Dock / Barnacle Boulevard* scored **"Baritone
  Boulevard" 0.7110** over the truth's 0.6099 — a Minnie's Melodyland street,
  so the two lines "disagreed" and the whole reading was refused, with line 1
  having read `Donald's Dock` at **0.7623** against a 0.4531 runner-up. A
  confident answer discarded for want of a second one, and the console said
  only `templates could not read the map page`. Line 1 is now read FIRST and
  restricts line 2 to that playground's own three streets, where the truth
  wins at 0.6099 with a 0.197 margin — the rule `_snap_location` (the OCR path)
  always had and this one never did; the unrestricted pass survives as the
  fallback for a line 1 that does not resolve, where a street naming its
  playground is the only signal there is. A line 2 that still refuses now
  yields a **playground-only** reading rather than None, and
  `bot_init.location_graph_key(strict=True)` refuses to turn that into a
  coordinate frame — hub or street is exactly what is unknown — while the
  workable-area gate can still act on it. Any genuine disagreement still
  REFUSES rather than guessing, because a wrong playground teleports the reset
  the wrong way. **Where the refusal lands differs by caller**: the location-first
  readers (`survey_book`/INIT, the CLI) fall back to PaddleOCR, but the
  RESET flow itself (`_read_location`: the machine's READ stage, the blocking
  reset, `read_location_via_book`) passes `use_default_ocr=False` and never
  builds the paddle engine — a reset tolerates an unresolved location (it
  parks unlocalized, FM-10, what a paddle-less install always did), and the
  estate re-read after Go Home names no playground BY DESIGN, so OCR there
  was seconds of pure waste. docs/BOOK_RESET.md has the measured scores). **In a playground that button is not drawn** — there is
  nowhere to go back to — so the click lands on empty page and the reset that a
  stall watchdog just fired does nothing at all (FM-31). A narrow band over the
  button alone (`BookState.has_back_to_playground`, 0.575 on a street vs exactly
  0.000 in a playground) is what the wide page-test band cannot answer, and an
  absent button detours through **Go Home** → estate → the ordinary reset from
  there. It is one-shot and the pre-detour location reading is the one kept: the
  re-read happens at the estate, which names no playground, while the first one
  names where the toon was — which is where the book returns it and what the
  runner localizes against.
  **Unless the game itself just relocated the toon** (FM-48, 2026-08-03): a
  battle RUN drops the toon in the very playground the reset is trying to
  reach, so the old detour teleported it to where it stood, per fled fight.
  `MissionRunner.reset_context` now stamps WHY at every RESET/RETURNING entry
  and the handler (`reset_context_fn` → `IN_PLACE_CONTEXTS`: the battle
  escalation, the RETURNING leg and its RESET retry) arms the machine
  `allow_in_place`: a missing button PLUS a location read positively naming
  the playground hub (`LocationReading.in_playground` — both channels must
  agree; either alone still detours) closes the book and finishes in place
  (`BookResetResult.in_place`), still localizing off the read — which is the
  graph transition the RUN never produced. Wedge/coords-lost causes are
  deliberately NOT whitelisted: an in-place completion changes nothing
  physical and would loop the watchdog that fired it.
  **The corner is clicked only once the book icon POSITIVELY matches there**
  (FM-43, 2026-08-01; tightened to the positive rule 2026-08-02): whenever the
  game will not serve the book — a battle FORMING around the toon, the reward
  screen, an NPC conversation, a door transition — the book icon is hidden and
  the toon's Options phone slides down into its corner slot, so the old
  open-book click landed on the phone and opened Settings (live 2026-07-31, a
  stall-fired reset during a forming street battle; the pre-battle panel is
  readable-but-FROZEN, so the battle detector — which requires coordinates
  lost — never fires and the stall watchdog wins the race). `detect_options_icon`
  (phone 0.96-1.00 vs 0.53 worst no-phone corner, threshold 0.65) can only
  refuse the one impostor it knows, so `corner_serves_book` now demands the
  ICON itself: `detect_book_icon` masked-SQDIFF-matches the closed green "?"
  book or its HOVER rollover (open book + red arrow — the state the bot's own
  parked cursor triggers, FM-41's lesson) from `reference_ui/shticker_closed.png`
  / `shticker_mouse_hovering.png`. Masked, because plain correlation scored a
  real icon on estate grass 0.35 (`bot_failed_read_shticker.png`, the live
  miss) vs 0.36 for a no-icon transition card; masked, real icons run
  0.926-1.0 (occluded / bark / grass / indoors) vs 0.882 for the worst fake
  (the phone, indoors), threshold 0.90, miss-safe by design — a missed icon
  never escalates, because the game hides the icon exactly while something
  another detector owns is happening and escalating would fire at the moments
  patience fixes for free (blocking `open_book` keeps its 60 s bound;
  template-less installs degrade to the old phone-negative rule).
  **It no longer WAITS, though — it DEFERS** (FM-58, 2026-08-05): an unserved
  corner with nothing yet clicked returns `BookResetMachine.DEFER` →
  `HandlerResult.defer`, handing the tick back to the runner, and the
  `snapshot.battle` hold does the same while the book is still closed. The old
  indefinite hold parked the toon inside RESET, where no detector is polled and
  no battle can be entered, so a fight starting during the hold was never
  fought. What makes handing back safe is that the states hiding the icon are
  nearly exactly the states where the game ignores movement input; the
  exception is this template's own false negatives, where driving on is what
  you want anyway. Once anything HAS been clicked (`untouched` is False — a
  corner click awaiting confirmation, or the second OPEN pass after the Go Home
  detour) the old indefinite hold stands, logged every ~30 s, because the reset
  now owns screen state the runner cannot see. **The Settings panel itself — FM-43's
  aftermath, left up by a killed run or a pre-guard reset — is dismissed, not
  waited out**: it never clears on its own, so `detect_settings_page` (the
  panel's blue close X, chrome on every tab, 0.9976-1.0 vs 0.607 worst fake
  over ~2 900 frames, threshold 0.80) routes both `open_book` and the
  machine's SETTINGS stage to click the X (`SETTINGS_CLOSE_FRAC`), checked
  BEFORE the corner gate since dismissing is actionable where waiting is not.
  Mid-fight
  the phone rides above the round timer, outside the window, so
  `BookResetHandler.step` also holds while `snapshot.battle` is up — battle
  entry does not preempt RESET (`BATTLE_ENTRY_STATES` excludes it), so the
  handler is the only place a fight can pause a running reset.
  Every completed RESET parks in IDLE with controls off.
  **And it localizes to a playground even when the page would not read**
  (FM-63): a reset reports DONE only after *Back to Playground* was clicked, so
  the toon IS in a playground, and keeping the street graph is not a degraded
  answer but a guaranteed wrong one — the playground-frame position reads
  76-180 units off the street graph, PLAN_FAILED fires on every tick, and
  RECOVER_LOCALIZATION escalates into another reset forever.
  `MissionRunner._reset_landing_fallback` names the playground the current
  graph hangs off (`playground_of`, injected, so the pure-state tests are
  unaffected) whenever `result.reset_graph` is None; the book's own reading
  still wins whenever it exists. The same episode is why a DEFERRED recovery is
  not re-entered for `DEFER_RETRY_S` (1 s): an anomaly that is true on every
  tick bounced off the deferring reset 16 times in 1.5 s, spending an
  escalation each lap.
  **Any bot-driven book read must appear in the loop's `panel_blocked` term**
  (`progress_reader` / `gag_reread` / `init_runner`): an open book covers the F1
  panel, and a reader missing from that list makes the runner fail the mission
  for coordinates the bot itself is hiding. `init_runner` was the one that was
  missing (FM-22); FM-12 is the same lesson through a different reader.
  **`panel_blocked` pauses clocks, it does not blind the FSM**: the battle
  check is resolved ABOVE that branch and preempts it, because a cog can bump
  the toon while the bot holds its own book open and the FSM used to be unable
  to notice for the whole read — long enough for the coords-lost watchdog to
  escalate into a book reset the game will not serve mid-battle (FM-30). It is
  safe to trust the signal there because `is_battle_frame` gates on the RED gag
  panel and a book page is cream.
- **Combat (recalibrated on real TTR captures 2026-07-24)**:
  `ttbot/combat/combat_vision.py` (BattleState: phase, gag grid, per-cog level plates +
  health bars, laff, timer, total gags; `read_cog_info_panel`,
  `detect_run_confirmation`). **The health bar is the only entry point into a
  cog plate** — level text, `plate_bbox` and health all derive from its bbox, so
  losing the bar loses the whole cog. `find_health_bars` therefore returns the
  WHOLE bar (fill + depleted remainder) and keys on the bar's invariant HEIGHT;
  gating on the coloured fill's width read an empty roster for every damaged cog
  and was the "blind from round 2" bug fixed 2026-07-27 (docs/COMBAT.md TODO 2).
  Every reference capture shows a cog at FULL health — never assume a reader
  that passes them handles a damaged one.
  **`find_panel` also asks WHERE, because colour+size+aspect is not enough to
  tell a gag panel from a building** — FM-68, 2026-08-05, the day the bot won
  21 fights in 90 seconds with no cog on screen. An orange façade on Punchline
  Place is red-hued, 8.7% of the frame, 41% of its width and aspect 1.96, so it
  passed every test the detector had; the runner entered BATTLE on it, the
  coordinate exit fired 8 reads later, and a 0-round "win" banked a defeat
  nobody fought — self-sustaining, because each phantom drops the runner into
  ACQUIRING, where the coordinate lock is legitimately not ready, which is half
  the entry condition. The battle UI is a **centred HUD block in the middle
  band of the screen**; swept over all 63 959 recorded frames the clusters do
  not touch (real panels |centre − 0.5| ≤ 0.004 and top 0.218-0.433; the 883
  scenery blobs ≥ 0.055 and 0.000-0.068, plus one centred railing at 0.733), so
  `PANEL_MAX_CENTRE_OFFSET` 0.05 and `PANEL_TOP_BAND` (0.15, 0.55) sit in open
  space. Both hold at 16:9 as well as 4:3. The second layer is in
  `battle_handler`: a fight NO frame of which ever carried a piece of the
  battle UI (`combat_controller.battle_ui_evidence`, latched on the summary as
  `saw_battle_ui`) is not a win — it still leaves BATTLE, but publishes no
  report, no `battles_resolved` edge and no gag stock, so nothing downstream
  can bank it. Deliberately NOT "rounds > 0": a real fight another toon
  finishes while ours is choosing reports 0 rounds and still parses a cog
  plate.
  **BATTLE UI v2 IS THE DEFAULT** (2026-08-07, on the user's live runs;
  `--battle-ui v1` restores the old stack, which is what every recording on
  disk was made with, and `combat_controller.DEFAULT_BATTLE_UI` is the one
  place the choice is spelled) — docs/COMBAT.md "Battle UI v2". v1 runs from any
  battle with 2+ cogs because the post-gag **target-selection UI had never been
  captured**; `reference_ui/combat/2_cogs/` now has it, so v2 fights them.
  Four additions, each hanging off that one capture. **The "WHICH COG?" panel
  is found by its BUTTONS, not by the panel** — the panel measures aspect 2.93
  against the gag panel's 2.13, i.e. just outside `find_panel`'s 1.9-2.9 band,
  so keying on it would be keying on a boundary, while the buttons are what has
  to be clicked anyway. A button is **an orange box CONTAINING a blue arrow**
  and both halves are load-bearing: the panel's own BACK arrow is the same blue
  and CANCELS the pick (rejected only because no orange box surrounds it),
  while orange alone is the gag pie, the alarm clock and every sunlit wall on
  the street — measured, the two real buttons are 78x40 at aspect 1.95 and fill
  0.65, and every other orange blob in that frame is near-square (pie 0.98,
  clock 0.88) or a scenery sliver under 0.05 fill. The buttons are sorted LEFT
  TO RIGHT, which is the order `read_cogs` returns the roster in, so button i
  selects cog i and that ordering is the whole contract.
  **A GROUP GAG SKIPS THAT PANEL, AND WHICH GAGS THOSE ARE IS NOT A TRACK** —
  a group gag hits the whole roster, so the game has nothing to ask, and every
  track except SOUND and TOON-UP MIXES the two. `combat_policy` therefore
  transcribes open-toontown's own `isGroup(track, level)` table verbatim
  (`_AV_PROP_TARGET` / `_AV_PROP_TARGET_CAT`, from the repo
  `tools/building_names.py` already pulls titles from) rather than reasoning
  about it: **every SOUND gag is group**, LURE alternates, and the **level-7**
  gag of TRAP/THROW/SQUIRT/DROP is group — which the old track-level
  `SINGLE_TARGET_TRACKS` got wrong for all four, harmlessly only because the
  shipped policies never reach column 6. `needs_cog_target` is the one question
  both the controller and every policy asks; an unknown gag answers "needs a
  target", the recoverable direction, since a panel that does appear is then
  answered where the reverse loses the round to the timer. TOON-UP is excluded
  entirely — its single-target levels raise a *which TOON* panel nothing reads.
  And **if the panel comes up anyway the round is not thrown away**:
  `_target_step` separates "no gag of ours is pending" (BACK — the stray-panel
  case) from "a gag is pending that asked for no target" (aim at cog 0), because
  the gag is already committed by then and BACK would put it back in the bag.
  **Hit points are `(level+1)*(level+2)` times the bar's fill**, nothing prints
  them; `CogState.hp` is floored at 1 because **a plate on screen is a cog that
  is alive** whatever a 2-px fill rounds to, and defeat is the plate VANISHING.
  **`ttbot/combat/cog_roster.py` is pure and does the vanishing**, with three
  rules that are each a bug it prevents: identity is the position in the ROW
  **matched**, never the index — a survivor's index SHIFTS when a cog beside it
  dies, so an index-keyed tally counts one twice and loses another, and each
  observation is therefore a monotone Needleman-Wunsch alignment scored on
  name/level/hp/bar-x (a bar that came back FULLER scores AGAINST a match,
  since cogs do not heal and that is exactly what a left-shift looks like); a
  defeat needs the plate missing from **2 consecutive roster-bearing**
  observations; and an **EMPTY read is ignored outright**, because the plates
  are world-attached and leave together during every attack movie.
  **Because that alignment is MONOTONE, `CogRoster.alive` must be in SCREEN
  order and not insertion order** (2026-08-07) — `_adopt` appends, so the two
  agree only until a cog JOINS on the LEFT of one already tracked, after which
  they disagree for the rest of the fight, every frame adopts a fresh duplicate
  of the joiner and each previous one goes missing and is banked: measured,
  **13 tracked cogs and 13 defeats out of a two-cog fight**. `alive` sorts on
  `bar_x`. **A joining cog ALWAYS arrives on the LEFT** (user, 2026-08-07), so
  that is the hot path for every reinforced fight and the joiner-on-the-right
  case — the one that happened to work — is the one that never occurs.
  **The same fact broke `MultiCogPolicy(focus=LEFT)`'s premise and is why the
  target is now LOCKED.** LEFT was justified by "leftmost living cog names the
  SAME cog every round" — true while the only way a roster changes is a death,
  false once every joiner displaces it, so the policy abandoned a half-killed
  cog for each fresh arrival, which is the damage-spreading LEFT exists to
  avoid. It now locks onto a `cog_roster` KEY (`CogState.roster_key`, stamped
  by `annotate` whenever the roster knows a cog, named or not) rather than a
  roster INDEX — the index being exactly what a joiner shifts — and holds it
  until that cog is gone. So `focus` picks the OPENING target and each
  re-target after a kill, not every round, which is what makes
  `WEAKEST`/`STRONGEST` worth trying at all: they no longer flip the aim as two
  bars cross. `lock_target=False` restores the per-round choice, and a frame
  with no key (v1, or one the roster did not annotate) falls back to plain
  focus rather than faking a lock it has no identity for.
  `finish(won=True)` banks the survivors — a battle ENDS when its last cog is
  gone and the killing blow's movie hides the plates, so the last cog is never
  seen to vanish — and the machine deliberately **does not call it**: a
  successful RUN reports `exited` exactly like a win, so only
  `report_from_summary`, which knows `ran_away`, may close it.
  **`read_cog_info_panel` was TTR-verified in July and had nothing to OPEN it**;
  `_identity_step` now clicks a plate on one tick and reads the panel on the
  next (two ticks, never a blocking wait), once per cog rather than per round,
  and the roster is NOT fed while a panel is open — it covers the top right,
  where a fourth cog's plate sits, and two such frames would bank a defeat for
  a living cog. **That plate click is the one part of v2 no capture confirms.**
  Downstream: the commit gate moved from `CHOOSING` to `DECIDING_PHASES`,
  because BACK on the target panel puts the gag back in the bag (FM-13's shape
  one step later); the target is clicked from `_target_step` and not `_execute`,
  since the panel does not exist when the gag is clicked — it is the game's
  RESPONSE to it; and `BattleReport.cogs_defeated` + `HuntVerdict.count` let one
  fight bank more than one defeat, with a v1 report's empty list answering 1
  exactly as before. `MultiCogPolicy(focus=...)` aims **left** by default, which
  is the only choice that names the same cog every round with nothing else read,
  and killing cogs one at a time is what removes attackers fastest — aiming at
  the lowest health makes the target flip as two bars cross, which spreads
  damage and finishes nothing.
  **LIVE 2026-08-06, one watched run, and the whole chain worked** — including
  the plate click no capture could confirm: `cog 0 is Cold Caller (Sellbot)`,
  `cog 1 is Short Change (Cashbot)`, `round 1: gag THROW[1] -> cog 0`, then
  `click target cog 0` landing dead centre on the left button of a real "WHICH
  COG?" panel. 26.7-28.9 fps against the 30 cap, `bot` 7.6-10.4 ms — the
  shipped stack's own band. **The run found two bugs and only one is v2's.**
  **A LONE BUTTON IS NOT THIS PANEL**: over the run's 832 frames the detector
  fired 12 times, the 5 real ones all carrying TWO buttons at the reference
  geometry to the pixel and all 7 false ones singletons scattered anywhere in
  the frame — and the cost of that is not a stray click but a STALLED ROUND,
  since `analyze` checks this panel ABOVE the gag-panel branch, so a phantom
  button hides the grid and the machine waits for a target nobody asked for
  (two of the seven frames had a red panel underneath). Swept over **all
  188 645 recorded frames**, where every positive is false by construction (v1
  runs from every multi-cog battle, so no bot could ever have reached the real
  panel): orange-box-plus-blue-arrow alone claims **9 039** frames (4.79%),
  `TARGET_MIN_BUTTONS` 2 takes it to **44**, size agreement on width AND height
  to **19** (one survivor measured 88x36 beside 94x59), and requiring the row
  to be a **CENTRED HUD BLOCK** — FM-68's lesson applied to this widget, since
  *where* is what scenery cannot fake — to **0**, with the two real captures
  and the live run's five frames unchanged. Every one of those 19 was a pair
  hard against a frame edge, in the bottom strip, or spanning the whole screen,
  against a real row centred to within 0.0006 of frame width at 0.385 of frame
  height spanning 0.26 of it.
  **The other is FM-81 and it is NOT a v2 bug**: the battle UI outlives the
  fight, so the runner re-enters a WON battle two or three times from
  ACQUIRING, each echo reading the identical roster (`levels=2,2`, then `2,1`
  next lap), acting in 0 rounds, seeing no legible gag panel and being reported
  a win — eight defeats banked for two fights. v1 banks one phantom defeat per
  echo through the same path and has been over-counting every cog hunt since it
  shipped; all v2 did was make it legible. Gated in v2's tally by
  `CogRoster.fought` (was our toon ever offered a TURN — a gag panel or the
  waiting box), deliberately NOT `rounds > 0`, which FM-68 rejected because a
  fight another toon finishes while ours is choosing acts in no round and still
  had a panel in front of it. **The ENTRY itself is still open.**
  **The verification run for those fixes did not happen and the reason was the
  GAME**: three further runs (two Punchline, one Loopy Lane) drove ~40 minutes
  with `threat=0.00` on every driving tick and not one cog on screen, and the
  client then put up *"The server appears to be temporarily unavailable"* — the
  same ending as the coord-v2 session, and the reason to look at the screen
  before reading a quiet run as a bot failure. So still unrun: **the tally
  itself**, three and four cogs, and a cog dying mid-fight in a 3+ roster, which
  is the only exercise `cog_roster.align` has never had. docs/COMBAT.md
  "Live, 2026-08-06";
  `ttbot/combat/combat_policy.py` (`ThrowSquirtPolicy` —
  level-matched throw→squirt for one cog, RUN for 2+. **The LEVEL MATCH
  outranks the track preference** (2026-08-07): the round used to take the
  first track of `_round_order` with anything in it and then find that track's
  nearest column, so a THROW round against a level-2 cog with no level-2 throw
  threw a level-3 one while a level-2 SQUIRT sat there. `_best_gag` ranks every
  clickable slot of both tracks by `(distance from the matched column, track
  preference, -slot)` instead of the first two the other way round — a gag of
  the wrong level is the wrong damage every round it is used, while the
  alternation's only job is spending the two tracks evenly, so the alternation
  is the cheaper thing to bend. With both tracks stocked at the right level the
  desired track still wins on the second key, so nothing changes for an
  ordinary fight; the two deviations say which they are in
  `fallback_reason`, since "SQUIRT unavailable" and "SQUIRT cannot match this
  cog" read very differently in a log); `ttbot/combat/combat_actions.py`
  (fraction-calibrated clicks incl. `run_away`, dry-run-able);
  `ttbot/combat/combat_controller.py` (`run_battle`; **the battle EXIT asks whether the F1
  panel is on screen, not whether the bot has a position** —
  `coordinate_panel_readable`, three of the four numeric rows whichever three,
  with the old x-and-y test kept as an OR so nothing that fires today can
  regress. Demanding a complete pose is FM-37: a toon that won a fight standing
  at `x = -248.569` had that row rejected on a 0.0138-margin `9` — correctly,
  per FM-4 — and a STANDING toon reads the same digits every frame, so the
  panel said "still fighting" for 43 s, the fight timed out into a book reset
  and no defeat was banked. Measured over 7 460 recorded battle frames: on the
  3 913 where the toon is certainly still fighting the rule's longest run is
  **1 of the 8 consecutive reads the exit needs**, i.e. the margin IS the
  debounce; on the free frames it fires where the old rule never did. The
  bubble is not *hidden* by a battle — it hangs over the toon's head and the
  battle camera parks it outside the ROI, which is exactly why the debounce
  exists: between rounds the camera can put it back. **FM-45, 2026-08-02, is
  the same failure through TWO weak rows** — a toon standing at
  `x=-495.455, H: 49.782` has a margin-starved `9` in each, so only y/z parse
  forever and 3-of-4 starves too. The exit therefore also accepts rows the
  detector REGISTERED (`DetectionResult.baselines` — structure found, value
  rejected via the FM-42 placeholder path) with **at least `EXIT_PARSED_ROWS`
  (2) rows genuinely parsed**. Not 1: the round-movie camera parks a fully
  drawn bubble in the ROI for ~5 s mid-fight parsing exactly one row (z or h),
  which at ≥1 runs the debounce to 12 of 8 — a live false exit; at ≥2 the
  worst in-fight run stays the old rule's 7, measured over 21 747 BATTLE-state
  frames across the 19 recordings of 2026-08-02. docs/FAILURE_MODES.md FM-45 has
  the table). docs/COMBAT.md has remaining
  coverage gaps (target-selection UI, non-green bars, sad state, reward
  screen).
- **The combat→task seam**: `ttbot/combat/battle_report.py` (pure — stdlib + `gag_stock`,
  everything else duck-typed, so it tests with no cv2 and no game). Every
  resolved fight publishes a `BattleReport` on
  `BattleHandler.last_battle_report`, and `battles_resolved` is the
  once-per-fight edge callers diff against. It carries **what was fought** (the
  last parsed roster's levels; `cog_names` is in the shape and always None until
  the info-panel click lands, docs/COMBAT.md TODO 1b) and **what it cost** (the gag
  bag). Two consumers: `task_executor._defeat_counts` runs it through
  `hunt_verdict` against the plan's `HomeTarget` so a cog READ below the task's
  level floor no longer banks a defeat (FM-20), and the live loop folds
  `report.gags` into `init_report.gags` so the next START's preflight gates on
  post-fight reality instead of a book survey the fight invalidated.
  **Combat reports, the caller judges** — `BattleHandler` stays task-agnostic
  and stdlib-only at import. Two asymmetries are load-bearing: the verdict is
  LENIENT (only evidence actually read may reject — an unread plate counts,
  exactly as the homing lock treats an unread level, FM-18), while the gag read
  is STRICT (the panel is gone by the time the battle exits, so the last legible
  grid is decremented by the gags CONFIRMED since — and a read the sticky-note
  total contradicts publishes *nothing*, because an unread track looks empty,
  which looks low, which routes a stocked toon to the gag shop and parks the bot
  there waiting for a user).
  **An EMPTY bag is not an unreadable one and the remembered frame is not the
  newest one** — FM-40, fixed 2026-07-29 after "the pouch is wrong after a
  fight", which drifted both ways. Every emptied cell prints a legible `0` (level
  1 does on every recorded battle frame), so `_grid_legible` testing the count
  for TRUTH meant the emptier the bag the less legible it looked: 1 116 of the
  1 145 panel frames in `recordings/20260729-113514` read
  `THROW {1:0,2:0} SQUIRT {1:0,2:0}` and every one was thrown away, so the fight
  published nothing and the loop kept the pre-fight book survey — FM-35 arriving
  through the battle seam. The question is the one `_raw_counts` answers (*did
  any badge parse*), and occupancy travels separately as `_raw_unlocked` →
  `GagStock.unlocked`, `top_unlocked_level`'s rule applied here too. The other
  direction is a grid that reads SHORT, which looks like a poor toon rather than
  a failure: over `recordings/20260727-020833` one fight read eleven gags on 390
  straight frames while the note, on the 41 where it parsed, said thirteen. So
  `better_snapshot` keeps the freshest frame the note CORROBORATED and only falls
  back to an unchecked one — *stale-but-true beats fresh-but-wrong*, since the
  staleness is what `spent_gags` repairs. Coherence is judged on the RAW frame,
  before the spend arithmetic (decrementing the note by `len(spent)` while a
  spend was DROPPED on an unread level or CLAMPED at a zero cell invented
  disagreements and published nothing); `combat_controller` commits the pending
  gag ABOVE the exit branch, which returns, or the killing blow goes unbilled;
  and `TOTAL_GAGS_BOX` was tightened off the caption above it, taking the note
  from 144 of 1 916 recorded panel frames to 416 with the same 42 disagreements.
- **Tasks**: `ttbot/tasks/task_reader.py` + `ttbot/tasks/task_vocab.py` (book ToonTasks page → `Task`;
  docs/TASK_READER.md; must run torch-free — PaddleOCR/torch cuDNN conflict. Two
  page-level primitives, both fixed 2026-07-27: `detect_task_cards` takes the
  pale-GREEN poster of a *completed* task as well as the cream one, and
  "am I on the tasks page?" is `page_title_score` matching the rendered
  "ToonTasks" heading — counting posters made an empty page, a completed task
  and a tab click that never landed all look the same. **The card's KIND comes
  from its icon-band label, not its heading** (2026-07-28): `from:` = RECOVER,
  `to:` = DELIVER, `Return to:` = COMPLETE, `by:` = RECOVER_ACTIVITY (fishing —
  headed RECOVER and shaped like a cog recover, so the label is the ONLY thing
  that separates them; it is `supported=False` and the resolver refuses it,
  which is the whole point of reading it — unrecognised, it is a cog recover
  whose source snapped onto nothing, i.e. a GENERIC hunt, FM-28), and a
  pale-green poster is COMPLETE
  whatever it says. The slab-font header templates are a weak matcher (the words
  separate by hundredths; the font ships only as a Panda3D .bam, so it cannot be
  rendered like the body font) and are asked the narrowest question the rest of
  the card leaves open — one word to corroborate when the label already settled
  it, else the three `UNLABELLED_HEADERS`. Adding a sixth template (DELIVER) to
  an unrestricted vote was enough to outscore DEFEAT on the DEFEAT fixture,
  0.411 to 0.405.
  **A VISIT card is where that weakness bites, because nothing else on it can
  vote** — not green, no bar, no icon-band label — so the header IS the kind,
  and it was a coin flip (FM-44, 2026-08-01): a second capture of a card the
  reader had always got right came back `DEFEAT_COG cog="Honey Haha The
  Laughin' Place"`, `supported=True`, i.e. a generic cog hunt on Silly Street.
  VISIT scored 0.3558 against DEFEAT's 0.3511 on the old capture and 0.3582
  against 0.3596 on the new one; the two header strips differ by **45 pixels of
  3060**. The template was the cause — harvested from a Realms webp as the
  `(0.6, 1.0)` tail of a strip with a neighbouring card's corner merged in,
  98x38 for a word whose ink is 102x30, so scaled by HEIGHT (which is all
  `HeaderClassifier` does) it covered 0.60 of a real strip and could only ever
  match a *piece* of the word. Re-harvested from the book poster it scores
  0.755. But a full-width template is not the whole fix and shipping it alone
  is the bug mirrored: it lifted VISIT on every OTHER card by 0.06-0.11, enough
  to beat DEFEAT on its own fixture 0.4264 to 0.4050. So `classify` also
  prefers candidates COVERING `COVERAGE_FLOOR` (0.70) of the strip — over every
  fixture the true word covers 0.74-1.03 and the wrong words that outscore it
  cover 0.42-0.67 — and it is a **preference, not a filter**, because a strip
  with junk merged into it has no candidate that spans it (`visit_blake_ice`
  tops out at 0.57) and there the width is no evidence at all. What is still
  open is that `parse_card` takes the argmax with **no margin test**: a near-tie
  on a card nothing else corroborates is no opinion, and `laff_reader` and
  `indoor_visit.match_interior` both refuse one.
  **DELIVER is a VISIT carrying something**: item caption on the
  left, NPC on the right, same building/street block, so it resolves, plans and
  runs down the identical DOOR path. Three card-level fixes
  2026-07-28: a RECOVER card's `from:` caption is read against
  `vocab.cog_source_candidates()` — the WANTED target language plus the article
  the game prints on the GENERIC and department forms — because the suit-name
  list alone cannot say "any cog" and snapped "The Cogs" onto "Big Wigs"
  (FM-24), and it is set **only** on an `ocr+snap`, since a guessed suit picks
  the wrong street and arms homing on the wrong name.
  **The WANTED card's own target line needed the same rule and did not have it**
  (FM-71, live 2026-08-05): `_parse_target` ended `else: task.cog = body or
  None`, so a body matching no plural, no suit, no department and no generic
  word was kept VERBATIM as the cog — and `task_resolver`, unable to place it on
  any street, fell through to "generic cogs: any street works". A card that came
  back `raw_lines=["Box O' Crayons", 'No OK']` with **header confidence 0.0**, no
  count and no progress bar was therefore published `supported=True` and spent
  the whole `max_resets` budget on Loopy Lane hunting a task that does not exist.
  That target vocabulary is CLOSED — every card the game prints there names a
  suit, a plural, a department, the generic word or a building spec — so an
  unmatched body is a failed READ, and `_parse_target(..., strict=True)` keeps
  the text for the dashboard and sets `supported=False`. The asymmetry with the
  `from:` caption is deliberate and tested: a RECOVER card whose source did not
  read is still a real task, and a generic hunt is what most of them mean;
  `claim_building` — the
  body lines above the recognised locations — now runs on COMPLETE and DELIVER
  cards as well as VISIT ones, without which every task handed in anywhere but
  Toon HQ resolved to "the card names nowhere to turn it in" (FM-25); and
  DELIVER exists at all (FM-26). The icon mask is **hole-filled** — what is
  saturated is the coloured backing square and the portrait on it need not be,
  so a Cashbot's grey head dropped its whole icon; a missed icon turns the
  portrait into text INK, which merged with the `from:` label into one band too
  tall for the line finder and cost the card its kind, FM-27).
  **The card's body layout is read POSITIONALLY, and two things break that**
  (both fixed 2026-07-28 on the first captures of a part-filled bar): `bar_box`
  is the bar's coloured FILL, not the bar — the unfilled remainder is the same
  cream as the card — so the bar's text is matched on the fill's ROW
  (`_on_the_bar`), never by centre-in-box, which finds a 2-of-3 bar and misses
  a 1-of-3 one; and the scroll's roll shadows survive as small "lines" hugging
  the card's edges, which is fatal *below* the text block because the progress
  probe takes the bottom-most line and the location scan runs bottom-up until
  the first non-location. One such blob cost a WANTED card its location, which
  the wrapped-target join then glued onto the target as "3 Cashbots
  ToontownCentral" — a name that snaps to nothing, i.e. a GENERIC hunt.
  `_reaches_middle` drops them: every line the layout puts on a card is centred
  or spans the text column.
  **Make that THREE, and the third is the NEXT CARD's ink** (FM-78, live
  2026-08-06): `indoor_ui._card_box` is a fixed rectangle off each Choose
  button and it is ~8 px taller than the panel's cards are apart, so the crop
  for the MIDDLE card carries the top of the heading below it — a band **6
  normalized rows** deep, `BAND_H_MIN` exactly, spanning the middle of the
  column, so `_reaches_middle` passed it. It was then the bottom-most "body
  line", the location scan stopped on it (and everything above a failure is
  leftover by construction), and the wrapped-target join glued the card's real
  location onto its target: `2 Bossbots` + `Toontown Central` -> "2 Bossbot
  Toontown Central", which FM-71's strict rule correctly refused — so an
  ordinary cog hunt was never offered, three trips to Toon HQ came back with
  nothing, and `--auto` parked on the repeat guard. `_edge_sliver` drops a band
  that is BOTH much shorter than the card's median line AND hard against a crop
  edge; neither clause alone will do, since a clipped line is still a line and
  a header may start at row 0. Which slot the card sits in decides whether it
  reads at all, so this is intermittent by construction. **And a line cannot be
  a location AND the target**: with the sliver gone the scan reached the target
  line and `"2 Bossbots"` snapped onto the Cog HQ `"Bossbot HQ"` at 0.734, which
  the fold then published as the card's playground — so the WANTED branch's
  `plain[:1]` fallback (which fires exactly when the scan swallowed the target)
  drops that line's location claim. Four live panels are pinned in
  `reference_ui/indoor_ui/task_panel_*.png` as the goldens);
  `ttbot/tasks/task_executor.py` (task → legs → **verify** → ack; **always constructed**,
  dormant with no task — it is what turns a terminal DONE/FAILED into "park in
  IDLE", and without it those states break the live loop and the process exits;
  a completed RESET resumes the task from the playground rather than failing it.
  A cog hunt does NOT ack on its own tally: reaching `defeat_count` only means
  *believed* done, and the VERIFY phase reads the ToonTasks page once and lets
  the book's N/M override both the count and the requirement — disagreement
  sends the toon back to hunting, agreement acks. The book is opened once per
  believed completion, **not** after every defeated cog, which is what it used
  to do purely to refresh a dashboard number.
  **That one trip now answers everything a completion needs** (2026-08-02).
  The verdict itself is POSTER COLOUR, not OCR: a finished card is replaced by
  its pale-green turn-in, so `task_reader.classify_posters` censuses the page
  the moment it is captured and a page of ONLY green posters is the single
  supported task done — `BookProgressProbe.pump` hands the executor
  `pending=False` before (and independent of) the parse. A cream poster
  alongside makes colour inconclusive (`1_of_3_defeated.png`: a user-completed
  task's green card above the bot's still-running hunt) and the OCR verdict
  decides as before, as it does whenever no green is seen (the part-done N/M
  read is unchanged). And the parse that follows in the same trip IS the
  after-ack task-list refresh: `take_refresh` hands it to `task_finished`,
  which used to open the book a SECOND time for the identical page —
  `on_refresh` lands it if the ack beat the parse, `on_refresh_failed` falls
  back to the old separate read, and a book-COUNT completion (card still
  listed) deliberately never folds, since re-offering the finished card is
  FM-22's re-run shape. The third book open — the return leg's actual Back to
  Playground — is NOT folded: it is decided after the next START (preflight
  can refuse, auto can park), so firing it from the verify trip could teleport
  a toon whose next task never starts.
  A battle that interrupts the check is **fled, not fought** (FM-30): the tally
  already says done, so winning buys a defeat nobody needs, and clicking RUN
  drops the toon in the playground — a better place to re-open the book than the
  spot the cog picked. `BattleHandler.request_flee` swaps in an always-RUN
  policy (live, since the fight is usually already running by the time anyone
  notices it started) and its existing ran-away escalation carries the toon home
  through the RESET chain; `_verify_after_reset` then lands the resumed task in
  VERIFY rather than RUN, with the re-plan loaded underneath so a disagreeing
  book just drives it from the playground. The flag is dropped whenever a fight
  ends anywhere but a reset, so a failed RUN roll cannot leave it armed for some
  later, unrelated reset to inherit.
  **A battle on a RETURN leg is fled the same way** (2026-07-29): the active
  leg carrying ``teleport_to`` means the toon's only business on this street is
  leaving it for the playground, and RUN goes there directly — so the executor
  asks ``request_flee`` on the tick the runner enters BATTLE with such a leg
  active, edge-triggered per fight, and the ran-away escalation carries the
  toon home; the resume then replans from the playground, where the return leg
  is no longer needed. Best-effort like the VERIFY flee: with no handler the
  fight proceeds as before.
  A **RECOVER** hunt has no N/M to read — the card prints no count because the
  item drops at random — so its plan is `count_known=False`: the tally may never
  ack on its own, `defeat_count=1` exists only to bring every won fight back to
  the book, and the book answers the coarser `ProgressReading.pending` instead
  (`navigate_mission.task_on_page`: a finished task is not ticked, it is
  REPLACED by its turn-in card, so the card being GONE is the completion). Still
  there = keep hunting, free. Unreadable = keep hunting and spend a verify
  round. An EMPTY read is "cannot tell", never "gone" — `read_tasks_via_book`
  returns `[]` both for a toon with no tasks and for a page it never reached.
  A **VISIT / Toon HQ task is finished by the USER walking back out**, not by
  the bot walking in: the INSIDE phase parks with controls off (the NPC
  conversation is the user's and is what actually completes the task), watches
  for the exit door blackout (`building_exit`), then acks. `auto_next=False`
  (the dashboard) then parks in IDLE and fires `on_finished`, which re-reads the
  **ToonTasks page** — a completed visit is not a ticked box, the NPC REPLACES
  the card, so a fresh task list is the only honest check. Entering used to ack
  immediately AND walk the toon back out from under the user.
  **A task the executor has finished is finished**: `_done_with` records the
  acked-or-abandoned task and `_activate` refuses it, because
  `runner.current_task` deliberately outlives the ack (it is the runner's
  display/queue slot — the gag-shop `hold` depends on that) and reading it back
  as an activation source restarted a completed hunt one tick after parking, and
  looped a parked failure through ACQUIRING forever (FM-22). Per-task, not a
  latch: `auto_next` still chains into a different queued task, and a deliberate
  re-run comes through `offer_plan`, which `_activate` honours first);
  `ttbot/tasks/task_provider.py` (protocol) + `ttbot/tasks/live_task_reader.py` (presses End) +
  `ttbot/tasks/scripted_tasks.py` (JSON injection, `--inject-task`, round-trip
  task↔JSON) + `ttbot/tasks/task_resolver.py` (Task → ResolvedDestination via
  graphs.json doors + `street_cog_spawns.json` suit splits; a **COMPLETE**
  task is not a dead end — it resolves to its turn-in, the named building or
  the playground's `Toon HQ` door, and runs as an ordinary DOOR mission).
- **Doors the user walks back out of**: `ttbot/indoor/building_exit.py`
  (`BuildingExitWatcher`) — shared by the gag-shop detour and task visits.
  Counts door **blackouts and nothing else**: one in, one out, parity seeded
  by `arm()` (called mid-entry-blackout) or `arm_inside()` (the toon is already
  in, past the entry — what an indoor leg's arrival needs). Never look at the
  coordinate lock here — it cannot tell the two sides of a door apart (interiors
  have their own frame), and *waiting* for one deadlocks: the F1 panel only
  returns via the runner's wiggle recovery, which never runs while the bot is
  parked.
- **Indoors** (2026-07-28): the bot drives the whole indoor half of a building
  visit — through the door, up to the NPC, back out — and **the dialogue / shop
  UI stays the user's**. There is no new FSM state: an interior is just another
  graph, so the indoor half is two ordinary missions
  (`task_missions.build_approach_mission` / `build_exit_mission`) loaded over
  the visit's own, which ends on the DOORMAT. `ttbot/indoor/indoor_visit.py` is the pure
  state machine that sequences it, shared by `TaskExecutor`'s INSIDE phase and
  `preflight.RestockTrip`, and it emits ACTIONS (camera, approach, leave,
  camera, done) that the caller performs — it never presses a key or loads a
  mission itself.
  **Order matters and the camera is first.** ENTERING (wait out the loading
  screen) → CAMERA (tab ×5: the default angle reads the F1 panel badly indoors,
  and everything downstream is a coordinate read) → LOCATING (identify the
  building from the pose, *before the toon moves*) → APPROACHING → AT_NPC
  → LEAVING → EXITED (tab ×3, completing the 8-cycle). The camera keys go
  through `street_runtime.tap_key`, NOT the `KeyController`: that gates on "may
  the bot drive", which is deliberately OFF on exactly the ticks this fires.
  **`--no-tab` turns the whole cycle off, at BOTH ends together** (2026-08-07;
  tabbing is on its way out and this is the flag that measures what it costs).
  The failure mode of a camera cycle is a HALF-WALKED one — a run that sends
  five and dies owes three, a press dropped into a load screen leaves the angle
  one step out, and the exit's restore then lands somewhere else again — so the
  flag is read ONCE, in `IndoorVisit.__init__` (`camera=False`), which suppresses
  `CAMERA_IN`, suppresses `CAMERA_OUT` and, the half that is easy to miss, makes
  `camera_owed` False for the whole visit, so the reset teardown
  (`task_executor._camera_owed` → `_camera_restore_tap`) has no debt to pay
  back either. `RestockTrip(camera=...)` and `TaskExecutor(indoor_camera=...)`
  thread it from `args.tab`; there is no other Tab press in the bot. What it
  COSTS is exactly what the presses buy: LOCATING identifies the interior off
  the default angle, which reads the F1 panel less well, and the two closest
  layouts are 4.2 units apart (`spawn_margin` leaves 1.1 units of read error) —
  so a `--no-tab` run that starts refusing spawns is telling you the number,
  not failing at something else. The ENTERING settle is KEPT: it waits out the
  loading screen, which LOCATING needs whether or not a key follows it.
  **And it costs more than a worse angle — it costs the only lever LOCATING
  had, so LOCATING learned to TURN** (`indoor_visit.WIGGLE`, 2026-08-08, the
  first `--no-tab` run). LOCATING parks the toon with the controls off and
  waits for `coords_ready and position`, so with no pose it sat out
  `locate_timeout_s` and parked: the toon walked into Toon HQ and did not move
  again, because nothing in a parked state can make an unreadable panel
  readable. This is **FM-3 indoors** and the runner has known the cure since —
  a zone entry leaves the camera close, the F1 bubble renders large and
  off-ROI, and OCR fails until the toon MOVES, specifically until it TURNS
  (`WIGGLE_TURN_PERIOD_S`, "what un-sticks the oversized F1 bubble"). Tab ×5
  was a second lever on the same camera, and turning it off left none.
  **It is a TURN and never a step, and that is the whole safety argument**:
  `match_interior` rests on *the toon has not moved, so its pose IS the spawn*,
  and a forward pulse of the runner's own 0.4 s at 20.5 units/s is **8.2
  units** — past `spawn_margin` (2.0) and most of `max_spawn_distance` (12.0),
  so it would not delay the identification, it would CORRUPT it. A rotation
  translates nothing and `match_interior` reads only `(x, y)`, so the premise
  survives it exactly; the same fact retires FM-80's hazard for free, since a
  toon that cannot move cannot reverse through the entry door and confirm a
  walk-out that never happened. `WIGGLE_KEY` is `left`, held through
  `street_runtime.HeldKey` beside `BACK_KEY` (the KeyController's gate is "may
  the bot drive", off on exactly these ticks), pulsed 0.5 s on / 0.7 s off so
  the reader gets still frames — one direction rather than the runner's sweep,
  because with no forward key that is a pirouette and samples every azimuth.
  Two gates: armed only after `locate_wiggle_after_s` (2.0) with **no pose ever
  read**, and disarmed for good by the first read — once poses arrive the panel
  is not the problem and the retry is arguing about the MARGIN, where stillness
  is the point. Measured over all **141** LOCATING episodes in `recordings/`,
  every one with the cycle ON: the first pose was there on the FIRST tick,
  141/141, latency 0.00 s; the episodes that do run to the 12 s timeout (p90
  11.9 s) read a pose on ~356 of ~360 ticks and are margin refusals, not blind
  ones. So it is off by construction on every recorded visit, which is why it
  is NOT conditioned on `camera`. Relayed like everything else —
  `ExecutorTick.wiggle` and `preflight.WIGGLE`, one `HeldKey` in `main()`.
  **And a blind timeout with ONE candidate now drives it anyway**: the door
  already named the interior, and the pose was only ever going to run FM-67's
  sanity check, which cannot run on a read that does not exist — parking there
  needs a human or a whole return-to-playground reset to arrive back at the
  same door, while driving is bounded (the runner cannot plan blind either, so
  it ACQUIREs with its own FM-3 wiggle, and a pose in the wrong zone is refused
  by the planner). Several candidates and no pose still parks: there is
  genuinely nothing to choose between them.
  **Which building this is comes from the toon's spawn point.** A playground
  door names its interior outright (`interior:` on the door node); an NPC
  building cannot, because a street's buildings share a handful of layouts
  rather than having one graph each. So every interior records an
  `expected-spawn` and `indoor_visit.match_interior` takes the nearest, with
  **two refusals of different strengths** (FM-33, and the difference is the
  whole design). Nothing within 12 units is FINAL: the nearest of a set that
  does not contain the answer is a different room, so the bot parks. A
  runner-up within 2 units is a statement about CONFIDENCE, not about the room
  — indoor0 and indoor1 are 4.2 apart, so the margin leaves only 1.1 units of
  read error, and a toon whose real spawn sits slightly off its recorded one is
  ambiguous on every frame. So an ambiguous read is **retried** (the toon is
  standing still; the first frame after a zone change AND a camera change is the
  worst one to trust) and then, at `locate_timeout_s`, the nearest is driven
  anyway with "check me" in the reason. Being wrong walks the toon to a spot in
  the room it is already standing in; refusing is the feature not working.
  Every give-up route says so on the CONSOLE — `phase_changed` + the read pose
  in the reason + the candidate table logged on the way in — because they raise
  no action, and a bot that stops driving without a reason reads as a hang.
  Interiors a door NAMES are kept out of the unnamed pool: the gag shop's
  doormat is 2.6 units from indoor0's spawn — and on the EXTRACTED spawns it is
  **0.00**, the two shells sharing a `door_origin`, so that exclusion is now the
  only thing holding NPC-building identification up rather than a nicety. Which
  interiors a door could lead to is graph data
  (`graph_io.interior_candidates` / `interior_problems`, docs/GRAPH_SCHEMA.md
  "Interior graphs"), so graphing a building's inside enables it with no code
  change, and a half-graphed one is refused with a reason rather than driven;
  the SPAWN each candidate is matched against comes from the extracted model
  (`task_missions.world_interior_spawns`, 2026-08-07), which is the landing
  point to 0.01 units and exists for the two interiors the graph never gave one.
  A key with no extracted world keeps the graph's, so the overlay can only add
  precision and never removes a candidate.
  **How "the conversation is over" is known: the UI is READ** (2026-07-29,
  `ttbot/indoor/npc_interaction.py`). It used to be the F1 coordinate panel — every NPC UI
  covers the readout, so the readout returning IS the close — and that claim was
  **wrong for two of the three screens**. The task panel is anchored at x 5..300
  and the coord ROI is x 411..537 (`filters.json` `coord-detector`), so it never
  touched it; and `dialogue_bubble_with_coord_bubble.png` shows a speech balloon
  up with the panel *fully readable beside it*, so a VISIT or DELIVER — an NPC
  that only talks — produced no signal at all and the bot stood there until a
  human walked it out. The same capture shows the converse: the balloon landed ON
  the coord ROI while the real panel had drifted to a corner, i.e. a balloon can
  fake the opening edge as easily as miss it. Only the gag shop's grid (x 110..750)
  ever covered the readout, which is why the trick survived a live shop trip.
  So `indoor_ui.identify` names the screen each tick and `npc_interaction`
  decides what to do about it; the conversation ends when nothing actionable has
  been up for `quiet_hold_s` **having recognised at least one thing** — that
  clause is the whole safety, since a machine that has seen nothing has no
  evidence a conversation started. The old watcher is kept as the FALLBACK and
  runs only while nothing has been recognised (running both had it end a
  conversation the reader was mid-click on). It still must be the SCREEN's answer
  (`CoordinateFix.real_ready`), never the dead-reckoning bridge's: the bridge
  exists to report a pose while the panel is unreadable, which is the very thing
  it reads. That is still three consumers that must see through the bridge.
  **An NPC that answers with NOTHING is bumped again, and that is a different
  failure from every one below** (FM-80, 2026-08-06, reported live). A toon
  talks to an NPC by walking INTO it, and an NPC already serving another
  player produces no balloon, no panel and no occluded readout — every signal
  this stack has, absent — so the visit parked in AT_NPC showing the approach
  mission's own `MISSION COMPLETE` until the give-up clock spent a whole
  return-to-playground reset on it, and, once `max_resets` was gone, for ever:
  `ESCALATE` is one-shot and latched, so a refused `_return_to_playground`
  used to park silently, printing none of the strings the supervisor's
  stand-down watchdog matches on. `indoor_visit.BACK_OFF` holds the back key
  for `back_off_s` (1.5 s) after ~5 quiet seconds and then raises the ordinary
  `APPROACH` again, `max_npc_retries` (3) times, before `_hopeless()` will
  start that clock at all — the cheap answer before the expensive one, exactly
  as `unstick_recovery` precedes the book reset, and the same diagnosis as
  FM-54/FM-57's occupied fishing pod. **The gag shop gets it too** (two
  counters however many toons are in the room), relayed through
  `preflight.BACK_OFF`. Two things are load-bearing. **The reverse is bounded
  three ways**, because the exit door is only 18.9-22.3 units behind the NPC
  and the exit watcher runs in EVERY phase: reversing through it is
  indistinguishable from the user's own walk-out, i.e. it would ACK a task the
  toon never did. Clock, 8 units of MEASURED displacement, and 6 units from
  the interior's spawn (the doormat itself, for a door that names its
  interior) — first one wins, and an unreadable pose silences the last two,
  which is why the clock is short. And **anything observed at all suspends
  it** — a named UI or the fallback watcher's occluded readout, since a screen
  `indoor_ui` cannot NAME still covers the panel and reversing out of one
  would abandon a real conversation mid-line. The key is held by
  `street_runtime.HeldKey`, the seam `tap_key` occupies (the KeyController
  gates on "may the bot drive", which is off on every tick this fires); it is
  deliberately kept out of `KeyController.state` so dead reckoning — which
  integrates up/left/right and has no model for reversing — is untouched, and
  it releases itself after 3 s in case a relay's `continue` skips the release.
  The other end is closed too: a hopeless visit whose reset is REFUSED now
  fails the task loudly instead of parking mute.
  **Everything degrades to "park and wait for the user"** — an unidentifiable
  spawn, a panel that never comes back, a route that will not build, an indoor
  mission that FAILS, an NPC screen `indoor_ui` cannot name, every exhausted
  click cap and the `npc_interaction` timeout. None of them
  fail the task: the toon has already travelled here and stepped inside, and the
  user's own walk-out still ends the visit because the exit watcher runs in every
  phase from ENTERING onwards. The camera is restored on every one of those
  routes out too — the bot pressed Tab, so it owes the presses back.
  **But the park is no longer forever** (2026-08-02, the indoor recovery
  pipeline): a HOPELESS park — interior unknown, exit route dead, or nothing
  ever observed at the NPC (no UI recognised AND the panel never occluded,
  which is what entering the WRONG door's "mission complete" looks like) —
  raises `indoor_visit.ESCALATE` after `give_up_s` (opt-in, executor-only,
  default 30 s, armed only when a UI reader is wired) and the executor answers
  with `MissionRunner.request_reset`, the same book reset every watchdog
  escalates into; `_after_reset` then resumes the task from the playground on
  the ordinary `max_resets` budget. A FAILED mission (RUN or VERIFY phase)
  takes the same route instead of `_park_failed` — with two guards, a FAILED
  that follows a RESET parks (the chain itself failed) and an exhausted budget
  parks — and an exit route that died after a FINISHED conversation flags
  `_complete_after_reset`, so that reset ACKS the visit from the playground
  rather than driving back to an empty building. Evidence of a conversation
  clears the give-up clock; the user's walk-out still beats everything.
  **A reset out of a building owes the street the camera back** (2026-08-03):
  the teleport leaves without the door crossing that fires `CAMERA_OUT`, so
  every reset-driven teardown of the visit lifts `IndoorVisit.camera_owed`
  onto the executor and the reset's IDLE landing pays it — Tab ×3, completing
  the 8-cycle — BEFORE `_after_reset` resumes, and only once the teleport
  blackout has cleared plus the same settle the entry uses
  (`_camera_restore_tap`), because `book_reset` reports DONE the moment the
  blackout BEGINS and a press dropped into a load screen leaves the camera an
  odd number of steps round the cycle. The same change made a watchdog RESET
  reaching the INSIDE phase tear the visit down on its FIRST tick
  (`_abandon_visit_for_reset`) instead of feeding the machine through it: the
  teleport blackout is indistinguishable from the door crossing to the exit
  watcher, so a live visit would confirm a walk-out that never happened and
  ACK a task the toon never finished. A visit torn down while still ENTERING
  owes nothing — the Tab ×5 never went out.
  Two seams the FSM does not cover on its own, and **FM-32 was one bug from
  each, reported as two unrelated symptoms** (the first live run of the whole
  thing). Both trace to the same fact: the door leg is the visit mission's LAST
  leg, so walking through it ends the mission in DONE rather than in another
  leg, and `MissionRunner._advance` — which reads the new area off the leg it
  advances TO — returns before it touches anything.
  *(1) The indoor missions are driven by the LOOP*, so the caller hands
  `handled=False` back while one is running and claims every TERMINAL tick: the
  loop ends the run on an unclaimed DONE, and that includes the tick that LOADS
  an indoor mission, whose directive still describes the mission just replaced
  (the doormat's DONE, then the approach's). Handing that back printed "Mission
  complete." on the tick the bot decided to walk; the load tick parks and the
  loop drives from the next one.
  *(2) `CurrentArea` is moved by the CALLER at both ends*, because nothing else
  can: on the way in it is `adopt_area(interior)` at the APPROACH action — the
  first moment the interior is known at all, since it comes from the spawn match
  — without which `_reconcile_leg_with_area` correctly refuses a mission with no
  leg on the street it still thinks the toon is standing on, and parks in IDLE
  (which `restock_tick` reads as a cancelled detour); on the way out it is
  `adopt_area(outside_graph)` on the confirmed exit, or the next mission plans
  believing the toon is still in the shop.
- **The indoor UI itself** (2026-07-28, dialogue + the click loop 2026-07-29):
  `ttbot/indoor/indoor_ui.py` reads the NPC's screen and `ttbot/indoor/indoor_ui_actions.py`
  clicks it — the `combat_vision`/`combat_actions` split again, so both test
  against stills with no game. Three UIs are calibrated from
  `reference_ui/indoor_ui/` (800x600): the **gag shop** (7 tracks × 7 levels,
  jellybean jar, info notepad, confirm tick, discard bin), the **task panel**,
  whose choice and return screens share one chrome and are told apart by their
  posters (pale green = COMPLETE = a hand-in), not by anything panel-level, and
  the **dialogue balloon**.
  `identify(frame, expect=…)` names what is up; `expect` only reorders the
  detectors and never decides, so a wrong guess costs a detector call instead of
  clicking a gag grid that is really a task panel. The **panels outrank the
  balloon** and the balloon is only scanned for once neither matched — an NPC
  talks *while* its panel is up (both task captures show one), so a balloon is
  never evidence against a panel, and the balloon scan is the expensive one.
  Four things are load-bearing about the balloon, and three of them are about
  the same impostor:
  **the F1 coordinate panel is a white, black-outlined, dark-texted balloon
  too**, and it MOVES (it is a thought bubble over the toon's head, low-centre in
  `ttr_waiting_for_other_toons.png`), so no exclusion zone can reject it and
  shape does not either (solidity 0.83-0.92 speech vs 0.90-0.96 thought). What
  does is pointing `coordinate_detector` at the candidate's own box —
  0.000 on all four speech balloons against 0.715/0.846/0.895 on the three
  thought bubbles, and no new calibration because it is the reader the run
  already depends on every tick; **a CLIPPED or occluded thought bubble beats
  that test** (its numeric rows are what gets recognised, and a frame edge or a
  battle panel eats them), so a balloon must not touch a frame edge — every
  arrow-bearing false positive in a 1200-frame recorded sweep was one of these;
  **a nametag is the same object at a smaller size**, white box, black stroke,
  dark text, a dozen per street, so the size floors (0.012 of frame area, 0.18
  of frame width; balloons measure 8853-21473 px and 189-227 px wide against
  ~4500 px and ~115 px) are doing real work; and **the page button low on its
  right is what makes a balloon actionable** — present on exactly the
  click-through captures and absent on the two that accompany a panel, where the
  panel is the thing to click. `identify` reports `UI_DIALOGUE` only for a
  button-bearing balloon: measured over 2806 recorded street and playground
  frames that was wrong **0 times**, where bare balloon presence also catches
  cog taunts and occluded coordinate bubbles at 2%. Nothing is lost, because a
  button-less balloon always has a panel beside it.
  **A SHORT LINE MAKES A NAMETAG-SIZED BALLOON**, which is the first half of
  FM-36 and lives in the size floors, not in the hue. "Good luck!" measures
  106x65 px — 0.0098 of the frame and 0.133 of its width — against floors of
  0.012 and 0.18 that were set to keep nametags out, so it failed both and the
  balloon was never a candidate at all. **And a one-WORD line makes a balloon
  that is TALLER THAN WIDE** — FM-41, the same lesson one size down: "Bye!" is
  60x63, aspect 0.95, and failed the area floor, the width floor *and* the
  wider-than-tall rule that the first fix had left alone, so a Toon HQ officer's
  sign-off sat unclicked for 1500 consecutive frames. The game wraps balloon
  text at a fixed width but does not pad it out to one, so "wider than tall" is
  simply false below two words. Now 0.0040 / 0.060 / 0.80, and what makes the
  loosening safe is measured rather than argued: over 7622 street and playground
  frames with no NPC in them the candidate count goes 462 → 1776 as the floors
  drop, and the number of candidates carrying a page button is **0 at both
  settings**. The button is the whole discrimination and the floors are only a
  cheap first reject (3.4 → 7.3 ms per `detect_dialogue` on nametag-heavy
  frames, and it only runs parked at an NPC at ~3 Hz). One thing falls out of
  the small end that is easy to miss: **the button's position fraction is not
  scale-free**, since the glyph is a fixed size a fixed inset from the paper's
  corner — 0.93 of a 212 px balloon and 0.583 of the 60 px one, which is why
  `BALLOON_BUTTON_MIN_X_FRAC` had to come down to 0.50 too. What was NOT
  loosened is `BALLOON_MIN_RING_DARK`: "Bye!" clears it by only 0.014 and that
  is uncomfortable, but 0.30 → 0.25 took the same sweep from 0 button-bearing
  false positives to **5**, all at ring 0.29, and no ring width separates them
  either (measured at 3 and 5 px). Thin margin, documented, kept.
  **There are TWO page buttons and knowing about only one of them is the other
  half of FM-36** (2026-07-29, four live reproductions in an afternoon). A page with more text
  after it carries the blue-cyan forward ARROW; the LAST page carries a small
  red CLOSE cross instead, and clicking that is what dismisses the balloon. The
  band was hue 95..125, which is one phase of one of them, so the closing
  balloon was never actionable — `npc_interaction` counted its three quiet
  seconds under a conversation that was still going, said DONE, and the balloon
  it never dismissed went on shoving the F1 coordinate bubble into a clipped
  corner, which is what the walk-out leg then failed for ("no coordinate lock" is
  DOWNSTREAM; do not go looking at the coordinate reader). The arrow also
  **pulses**: hue 103 bright, 94 dim, so even the plain forward case was a coin
  flip — of 1069 glyphs measured across `recordings/20260729-111100` the old band
  took 557, and over one NPC window it took 14 of 215. So the mask is
  saturation-and-value only and the HUE IS ASKED PER BLOB, against
  `BALLOON_BUTTON_FORWARD_HUE` (86..130) and `BALLOON_BUTTON_CLOSE_HUE`, the one
  band in the module that wraps through 0. `button_kind` records which; nothing
  decides on it, because both are "click here" and the conversation still ends
  the only way it can, by the balloon not coming back. What keeps the widening
  safe is that the search was already confined to a small compact blob, low and
  right, INSIDE the filled balloon: over those 2806 frames exactly one blob ever
  cleared those gates, green scenery in a notch of the thought bubble's outline,
  and neither band admits it. A "sits on white paper" gate was measured as extra
  insurance and **dropped** — real buttons 0.62-0.71, that scrap 0.75.
  **Make that THREE buttons: the close cross has a ROLLOVER image and the bot's
  own cursor is what triggers it** (FM-41, and it is the second half of the same
  fix). The cross is a red disc at rest (hue 178) and a gold one with the mouse
  over it (hue **23 exactly**, all 1534 measured samples) —
  `BALLOON_BUTTON_CLOSE_HOT_HUE` 19..30, reported as `BUTTON_CLOSE`, since it is
  one button and nothing downstream should care which image was drawn. The trap
  is self-inflicted: `IndoorUiActions` leaves the pointer where it last clicked,
  and consecutive pages put the forward arrow and the close cross on the same row
  a few pixels apart, so **paging through a conversation is exactly how the bot
  arrives at a cross it has just made invisible to itself** — one live run
  clicked a forward arrow at (623,151), the cross came up at (617,151) and stayed
  gold for the whole 1533-frame stall. That it is a state and not a different
  NPC's artwork is settled by two consecutive frames of `20260729-143306` with
  the same box and the same button point reading gold then red. The band's low
  edge is held off 18 because the interior woodwork the balloons hang against
  runs hue 10..18. Note what is NOT the fix — parking the cursor elsewhere after
  a click: the game re-hovers the moment the bot moves to press, and a reader
  that can see only one of a button's states also fails on the user's mouse.
  **That note is about rollovers; occlusion finally forced the parking too**
  (FM-46, 2026-08-02): consecutive pages draw their button on the same few
  pixels, and the pointer left on page N's arrow sat ON page N+1's — a ~9 px
  glyph the pointer graphic covers whole, which no reader can see around — so
  the balloon read button-less, the quiet clock ended a live conversation
  mid-page, and the undismissed balloon blinded the walk-out leg's coordinates.
  Every dialogue click now parks the pointer bottom-left afterwards
  (`indoor_ui_actions.park_pointer`), and `NpcUiSession.read` moves a pointer
  it finds sitting inside a present-but-button-less balloon (`_unhide_button`
  — no click from memory, just get the hand off the screen; the next throttled
  scan sees the button normally). The rollover bands stay, for the hover every
  intentional click still causes.
  **The second arrow on the screen belongs to the subtitle box**, Toontown's
  low-centre repeat of the same line; it is grey rather than paper (none of it
  passes the balloon mask) and 110 px wide against the 0.18 width floor, so two
  gates that exist for other reasons already keep it out.
  Four more things are load-bearing about the panels:
  **the confirm tick is a hard gate on the gag shop**, because the Shticker
  book's gag page is the same seven track bars and scored 0.71 on them alone
  (as did the MAP page) — bars are evidence of *gags*, the tick is evidence of
  the *shop*, and the book is reachable at any moment via `book_reset` /
  `gag_reader`; **a locked cell is not "not blue"** — it is painted in its own
  track bar's colour, and SOUND's bar IS blue, so occupancy compares each cell
  against its own row's hue (a fixed blue band read all seven locked SOUND cells
  as stocked; `gag_reader` carries the same latent bug and never trips it
  because it only reads THROW and SQUIRT); **"Just for fun!" is a pixel count,
  not OCR** — ~8 px of blue handwriting rotated 30° in the card's top-left
  corner, above and left of every icon a card can carry (63 blue px on the
  marked card, 0 on the other three), and it is checked BEFORE the parse because
  that card's "CATCH" header is in no vocabulary and `task_reader` reads it as a
  confident, `supported=True` VISIT that nothing downstream would catch —
  **but it only means "do not ACCEPT this", never "do not HAND IT BACK"**
  (FM-64, 2026-08-05): a just-for-fun task the toon has FINISHED still turns in
  for its reward, so `TaskPanelState.selectable` and
  `IndoorUiActions.choose_task` both ask the panel's KIND and skip the refusal
  on a `TASK_RETURN`. Live, a "Return to: 4 Pencil Pushers / HQ Officer,
  Reward: 40 jellybeans" card was read perfectly (`kind=RETURN`,
  `green_frac 0.729`, `just_for_fun` on 44 blue px) and refused on every trip
  to Toon HQ until `--auto` parked the run; and
  **buy() never re-clicks an unread badge** — the cart digit is ~6 px and
  abstains often, so only a badge actually READ low is topped up, because an
  under-buy costs a second trip and an over-buy silently spends jellybeans that
  cannot be refunded (the same strict/lenient split as `battle_report`'s gag
  read). A cap or an empty purse is proved by clicks that do not move the badge,
  which ends the retry loop rather than extending it. Card *parsing* is
  `task_reader.parse_card` on this module's crops (imported lazily, torch-free
  discipline as in `live_task_reader`).
- **Working the NPC's screen**: `ttbot/indoor/npc_interaction.py` is the pure decision layer
  (stdlib only, the reading is handed in duck-typed, so it tests with no cv2) and
  `indoor_ui_actions.NpcUiSession` is the live loop's side — a throttled
  `read()` and a `perform()`. Actions are RELAYED, never taken by the state
  machines: `indoor_visit.UI_ACTIONS` → `ExecutorTick.ui_action`/`ui_point` and
  `preflight.UI_ACTIONS`, both performed in `main()`, because the loop is the
  only thing in the run that owns a mouse — which is what keeps `task_executor`
  testable with no cv2 and no game. Gated by `--npc-live`, default ON like
  `--battle-live`. Four rules:
  **one action per APPEARANCE of a UI, not per tick** (a panel stays up for
  several ticks after Choose lands; re-firing picks a second task), armed again
  only once the UI has been off screen, with a hard cap on top;
  **`reading=None` means "I did not look", not "nothing is there"** — the scan
  is rate-limited because it walks every white blob (~10 ms), and letting a
  skipped tick advance the quiet clock would end conversations at the throttle
  rate; **a RETURN panel and a CHOICE panel get opposite leniencies** — a
  hand-in is the task the toon already has finished, so it is taken unparsed and
  unjudged (refusing it, because PaddleOCR was absent say, strands the bot in
  front of the NPC it crossed town for), while accepting a NEW task is a
  commitment the game will not take back, so the card must parse AND
  `task_resolver.resolve` must route it (`navigate_mission._task_card_is_routable`
  — the same question the run asks 30 s later, so a card that passes here cannot
  fail there); and **an empty gag order still clicks the shop's Done button**,
  because that button is what puts the coordinate readout back and the rest of
  the run reads a missing readout as a lost toon. The task's kind picks what
  screen to expect (`expectation_for`: COMPLETE → panel first then dialogue,
  VISIT/DELIVER → dialogue only, a shop trip → the counter), and as everywhere
  else that is a detector-ordering hint that never decides.
- **Fishing** (2026-08-03, docs/FISHING.md): a `by: Fishing` card used to be read
  purely in order to REFUSE it, and now routes. It is the indoor half of a
  visit one storey down and needed no new FSM state either: a `DOCK`
  destination (`task_resolver`), a leg that ends STANDING on the dock, and two
  executor phases — FISHING (`fishing_session.FishingSession` parked with the
  controls off) and SELLING (`SellStop` at the fisherman) — with the walks
  between them built on demand (`task_missions.build_dock_mission` /
  `build_fisherman_mission`). `ttbot/fishing/fishing_vision.py` reads, `ttbot/fishing/fishing_actions.py`
  clicks, `ttbot/fishing/fishing_session.py` decides and touches neither, and the loop
  performs the relayed action because it owns the mouse: the same three-way
  split as `indoor_ui` / `indoor_ui_actions` / `npc_interaction`, so the
  session tests against a list of scripted readings.
  **THE WHOLE FEATURE HANGS OFF ONE 27 px DISC, and for three sessions the
  reader was pointing at the toon's SHOE** (2026-08-08, FM-88,
  `tools/ab_cast_button.py`). `detect_cast_button` is both the presence test
  and the point every cast is pressed at, so getting it wrong does not look
  like a reader failure — it looks like a bot that fishes for twenty minutes
  and catches nothing, and it got written up as an INPUT-BACKEND limitation.
  Two rules, each measured over every recorded dock frame (13 sessions, 1 998
  frames: **1 589 on-disc / 283 wrong -> 1 856 / 1**, the healthy sessions
  frame-for-frame identical, false positives on non-fishing frames 5.80% ->
  3.95%). **The disc is drawn on the SCREEN, not on the toon** — (399.6, 440.1)
  on the reference captures and the same point on two later sessions with a
  different toon — so `CAST_SEARCH_FRAC` is 0.44-0.56 / 0.66-0.80 and the shoe
  at (380, 500), which is round and solid and passed every shape test, is
  0.10 of a frame outside it. And **a component is measured whole**, so a
  salmon arm crossing the disc merges into a 45x33 blob at fill 0.47 that the
  shape gates rightly reject: the disc's own red is pure (sat 254-255 against
  the toon's 135-140), so `CAST_STRICT_SAT` 180 is tried FIRST and severs the
  merge. It is a LADDER, not a floor — FM-56's pale disc (sat 82-114) is the
  second rung, and **gold** (`CAST_GOLD_HUE`, hue 30) is the third, because the
  disc is a solid gold ball for the whole time a line is in the water. That
  fourth state is the one that cost a live bucket: it outlives the 2.5 s
  absence grace by design (`no_bite_s` is 10 s), so refusing it made
  `ui_present` False three seconds after every cast and walked the toon off the
  dock with a fish on the line.
  **A cast is a DRAG, and it is the only one in the bot** — mouse down on the
  Cast button, pull the *opposite* way, release — so `cast_drag` walks the
  pointer out in 8 steps over 0.4 s with holds either side, because a client
  that samples the pointer once a frame reads a teleporting down/up pair as a
  click in place. It is the feature's biggest live unknown, and
  `--fishing-live` exists as its own flag (not a share of `--npc-live`)
  precisely so a first session can log every gesture without giving up NPC
  clicking. The pointer is parked bottom-left after every click AND every
  release, FM-46 with a bigger stake: the hand left on the Cast button covers
  the one landmark every reading needs and every later cast is aimed from.
  **Where the lure lands is MEASURED, not inferred** (2026-08-05, FM-61): the
  aim was calibrated against the gold power arrow, because a Windows screen
  grab does not composite the cursor, with a scalar `DRAG_GAIN` standing in
  for the unmeasurable distance from the arrow's centroid out to the pointer
  — and it was wrong on both axes in OPPOSITE directions (x 20% long, y 12%
  short, i.e. `gain_x` 2.37 against `gain_y` 1.69), which is the one shape a
  scalar cannot correct and the reason sweeping `--fishing-drag-gain` never
  converged over 75 live casts. A live run has no such problem: the bot
  COMMANDS the release and `fishing_aim.find_lure` sees the lure come down,
  so `(release → landing)` is directly observable. `POINTER_TO_LANDING` is
  fitted on 40 such pairs (`reference_ui/fishing/live_casts_20260805.json`,
  re-derived by `_fit_live` under test) — median error **36.8 px → 7.3 px**,
  about one fish shadow's width down to a fifth of one, and confirmed at
  8.1 px on a later run's data it was not fitted on. `DRAG_TO_LANDING` and
  `landing_for_arrow_centroid` are untouched, being the arrow fit;
  `DRAG_GAIN` survives as a TRIM, default 1.0. Every cast now emits a
  `fishing_cast` event (drag, predicted landing, the fish aimed at, the whole
  reading), because none of that measurement was reconstructible from a
  console log. What is left is not the map: fish shadows drift a median
  9.7 px/s (p75 32), so **leading the target** is the obvious next lever —
  but it is NOT yet justified, because the direct test is confounded (a
  caught fish leaves the pond, so "distance to the nearest fish when the lure
  landed" measures 64 px on the casts that WON). Per-cast catch attribution
  in the telemetry has to come before any leading code; docs/FISHING.md "The aim,
  measured" has the reasoning.
  Four rules carry the session and each is an existing lesson re-applied.
  **One click per APPEARANCE** (the catch card stays up for ticks after its
  blue check lands, and a second click dismisses the NEXT card unseen) — with
  one escape `npc_interaction` never needed, because a card still up 2 s later
  is a click that MISSED and without a clock re-arm the hard cap is
  unreachable and a missed click parks the bot on the dock forever.
  **`reading=None` is "I did not look"**, so a throttled tick moves no state
  and, above all, is not the fishing UI going away — the one reading that ends
  a bucket. **The exit is checked BETWEEN casts, never mid-card**: the catch
  branch returns first, so the bucket count the exit test reads is never one
  the game is halfway through incrementing (`n >= m`, a jar that cannot afford
  `CAST_COST` 1 — measured, jar 50 on `ui.png` and 49 one cast later on
  `arrow1.png` — or `request_stop`). And **an unreadable counter keeps its last
  known value while the BEANS get a fallback**: abstaining is every reader's
  contract here, but a jar that never reads again would fund infinite casts, so
  each cast also decrements a local counter and effective beans are
  `last read - casts since`. Conservative on purpose — stopping one cast early
  costs a cast, never stopping costs the session. Every give-up ESCALATEs with
  a sentence into the same book reset the indoor pipeline uses, and **latches**,
  so it can never decay into the DONE that walks off to sell an empty bucket.
  The pond is **graph data** (docs/GRAPH_SCHEMA.md "Fishing"): a playground node
  labelled `fishing*` (the shipped TTC one is `fishing-pod-1`, which is why the
  prefix is the bare word rather than a spelling of "dock") and one labelled
  `fisherman`, both `waypoint`, both approached at `STAND_ARRIVAL_RADIUS` 2.5
  because the UI only appears with the toon ON the boards. A playground missing
  either refuses **naming the label**, which is the honest failure until it is
  graphed.
  **Since 2026-08-08 the graph is only the FIRST answer** (docs/FISHING.md
  "Where the pond lives"): the DNA names every pond in the game, so
  `extract_world.extract_fishing` writes the boards and the fisherman into
  `data/world/<key>.json` and `_fishing_nodes` falls back to them per END, with
  `_FishingSpot` / `StandTarget` carrying a POINT where there is no node, the
  same shape `_DoorCandidate` / `DoorTarget` gives a door. **The prop's own
  origin IS the fished-from pose** — TTC's graphed `fishing-pod-1` is
  (-77.5, 47.0), its `fishing_spot` prop (-77.52, 46.98), and FM-54 records a
  live run fishing from exactly that for 948 then 7761 consecutive ticks — so
  nothing had to be derived. **The graph WINS where it has an answer and that
  is not a tie-break**: a door's two sources describe one doorway, but a pond's
  describe different BOARDS, so preferring the extraction would silently move
  the one pond that has been fished live; a destination carries a node OR a
  point, never both. **`npc_fisherman_origin_0` exactly, never a prefix** —
  Donald's Dock also ships `npc_fisherman_april_toons_origin`, a seasonal NPC —
  and he is a bare `DCS` prop, which is why `ttr_dna.parse_scene` now carries
  prop NAMES (`props` is a 5-tuple). **All six ponds are routable as of
  2026-08-08** and none has been fished live: `_resolve_activity`'s candidate
  list is graphed OR extracted, the toon's own playground is tried first, and
  the walk to another hood is the cross-hood router (docs/CROSS_TOONTOWN.md).
  So `DEFAULT_FISHING_PLAYGROUND` is finally what its name says — the fallback
  for a toon whose own playground has no pond either source knows — rather than
  the only answer.
  **`HAZARD_PROPS` matches by PREFIX now, and the exact-match table was a live
  bug**: a board's code carries the hood (`fishing_spot_BR`, `fishing_spot_DL`)
  and four playgrounds add `fishing_spot_extra*`, so it knew one spelling of
  six — **four unguarded boards were already in `data/world/donaldsdock.json`**.
  The loop is closed by the BOOK, `count_known=False` exactly as a
  RECOVER hunt: still listed → back to the dock, gone → ack. One rule changed
  for it — a "not done yet" reading no longer spends a verify round for a
  countless hunt, because it is the expected answer every lap rather than a
  disagreement and six laps is not a bug; `max_fishing_rounds` (12) bounds the
  loop instead, and a lap survives a reset or the budget is not a bound.
- **START gate + restock**: `ttbot/tasks/gag_stock.py` (the sufficiency rule: both attack
  tracks at or below 1 — **at a level that is per-track and depends on the
  toon**, `stock_level_for` = highest unlocked capped at `fight_level` 3, fixed
  2026-07-29. A flat level 3 is right for a developed toon and wrong for every
  new one: a toon whose tracks stop at level 1 can never own a level-3 gag, so
  the gate called it under-gagged permanently and sent it to a shop where a
  full pouch — and 20 level-1 gags IS a full starter pouch — greys out every
  cell, so it bought nothing and went round again. The cap matters as much as
  the floor: uncapped, a developed toon would be judged on level 6-7 gags that
  cost thousands of jellybeans and that `ThrowSquirtPolicy` would never reach
  for, since it matches the gag to the COG's level and TTC cogs are 1-3.
  **The ORDER is TOP-DOWN and the SCREEN is what stops it** (2026-08-07, the
  user's policy: *collect the highest level of each track, then distribute the
  remaining pouch among the second highest level, then the third, and so on*).
  `indoor_ui_actions.restock_order` names one cell per track per RANK, walked
  downwards, and asks at each for **more than could possibly fit**; `buy`
  finishes a rank before starting the next. **Rank, not absolute level** — the
  tracks need not be unlocked equally, and THROW's best, SQUIRT's best and
  SOUND's best belong in one group even at levels 4, 4 and 1. The order's
  **SEQUENCE is the contract**, not its numbers: `buy._rank_groups` reads the
  boundaries back off it by the rule *a group ends where a track repeats*,
  which is exactly how it was written and needs no second channel.
  **EVERY track, not the attack pair** (`gag_stock.ALL_TRACKS`, ordered THROW,
  SQUIRT, SOUND, then the four `ThrowSquirtPolicy` cannot use) — live
  2026-08-07 a toon whose best SOUND was level 1 bought THROW 4, SQUIRT 4,
  THROW 3, SQUIRT 3 and never touched SOUND, because SOUND was in no track
  list. The two FALLBACK paths (`fill=False`, and a stock with no unlock map)
  stay on the attack pair: they answer the sufficiency rule, and with no grid
  to rank against, naming a level for DROP would be inventing one.
  **A RANK IS LEVELLED BEFORE IT IS RAISED**, which is the other half of the
  same report: a rank holding 5 and 1 clicked evenly ends at 10 and 6 where
  the toon wanted 6 and 5. `_pass_sizes` needs no reading to see it — every
  cell of a rank was asked up to the SAME total, so what is LEFT of a cell's
  ask is exactly how far below that total it sits, and a pass handing each
  cell its excess over the smallest remainder levels the rank in one go.
  After that everybody gets one a pass, THROW first. The catch-up pass is the
  only place `buy` clicks a cell more than once without looking, so a cell
  that greys mid-burst wastes the rest of it — no jellybeans, and bounded by
  the spread the rank walked in with.
  **THE GREY-OUT IS HOW MANY FIT, and it is the only answer that exists**
  (2026-08-06; captured 2026-08-07). The carry limits are printed nowhere and
  the pouch's free room is printed nowhere, but the game greys a cell the toon
  may not add another of — its carry cap, a full pouch, an empty purse — and a
  full pouch greys them ALL, which is what ends a fill with no arithmetic
  anywhere. `reference_ui/gag_shop_filled_example*.png` are the captures (the
  user's, and the thing the previous note said it was missing): a MAXED cell is
  the same tile and icon rendered dark, and `indoor_ui._cell_unlocked` already
  reads it at tile-fraction **0.000** against **0.645** for the available cell
  beside it, floor 0.30 — every cell of both captures agrees with the picture.
  **`gag_reader` had the same test WRONG and reading every track is what found
  it**: a locked cell is not "not blue", it is painted in its own bar's colour,
  and SOUND's bar IS blue — so the fixed blue band called all seven locked
  SOUND cells stocked on every gag page on disk. The module's own docstring had
  recorded the trap and nothing tripped it while only THROW and SQUIRT were
  read. `is_cell_unlocked` now compares the tile against its OWN ROW's bar hue,
  as `indoor_ui` always did: an open tile is hue **102** on every track, a
  locked SOUND cell is **117**, which is its bar exactly — gap 0.0 against a
  tolerance of 8, where an open one would be 15. The attack tracks' goldens are
  unchanged, which is the point. The page read is **all seven rows** now (8.8 ->
  9.7 ms, once per book trip), which also makes `GagStock.total` the real
  carried total rather than a lower bound — so `pouch_full` is exact.
  So `buy` clicks **one per cell per pass**, re-reads, and a greyed cell is
  finished (`BuyResult.full`; `describe()` says `maxed: T4`). One list, one
  question: a cell greyed before the trip and one greyed during it come through
  `_still_open` the same way. The badge is still read under the old rule — it
  says how many clicks LANDED, so a dropped one is clicked again, while an
  unread badge is credited with the clicks issued and never earns extras — and
  a badge motionless for TWO passes ends a cell too (one motionless pass is
  what a dropped click looks like). `click_delay` is **0.09**, halved with the
  fill, because tens of clicks make the dwell real time.
  **And the badge is what the toon CARRIES, not the cart** — measured on those
  same captures: THROW 0/0/5/5 and SQUIRT 0/0/5/5 against that screen's own
  note reading `Total gags 20 / 25`, cart untouched; the second sums to 24
  against a note of 24. `read_cart_badge` keeps its name because every caller
  uses only the DIFFERENCE across a click, but it means the counter itself
  knows the toon's stock and the book survey is not the only source.
  **There is no reserve and no pouch arithmetic in the order any more**, and
  the thing that replaced them is `GagStock.pouch_full`. Both existed to
  protect the level `stock_level_for` names from a fill that might never reach
  it, and the real carry limits make that fear backwards: the high levels cap
  at a handful each (5 on both captures), so a pouch of any size is still
  filling the lower levels long after the top ones are done. What a top-heavy
  bag CAN do is strand the START gate — a developed toon's fight level (capped
  at `FIGHT_LEVEL` 3) can legitimately hold nothing — so `sufficient` now
  answers TRUE whenever the pouch is full, because a shop trip cannot change
  it. That loop is old and was documented long before it could be detected
  ("a toon carrying 20 level-1 gags cannot buy the level-3s the rule wants, and
  no number of trips will change that"); reading the pouch is what finally made
  the question answerable, and `RestockTrip.restocked`'s `max_rounds` cap is
  the band-aid it replaces. `pouch_full` compares the pouch against `total`,
  which counts only the levels that PARSED in the two attack tracks — a lower
  bound on what the toon carries — so it cannot be a false positive and can
  easily be a false negative, the safe way round for something that suppresses
  a trip.
  **The POUCH itself is read, and only its right-hand number** —
  `gag_reader.read_pouch_capacity`, off the gag page's "Total gags N / M"
  sticky note, which the module docstring used to write off entirely. What
  works is anchoring on the SLASH and asking a closed vocabulary:
  `combat_vision.GlyphReader` (the game-font matcher that already reads this
  same sentence off the battle panel) scores the rendered `"/ M"` for each M in
  `POUCH_SIZES` — 20..80 by 5, because every pouch the game grants is a
  multiple of five, the starter is 20 and open-toontown's
  `ToontownGlobals.MaxCarryLimit` is 80. Over all **6** gag pages on disk the
  truth wins 6/6 (20, 20, 25, 20, 25, 25) at 0.756-0.899 with margins
  0.031-0.074, and stays 6/6 with 0 accepted-and-wrong under an ROI jitter of
  ±3 rows / ±4 columns and ink heights 6-9. **The vocabulary is what makes it
  work**: sweep every integer instead and `21` beats the truth on 3 of 5,
  because a "1" is a two-pixel bar that hides in the antialiasing anywhere it
  likes. **The carried total N is deliberately NOT read** — the mirror trick
  (`"N /"` as a prefix) is wrong on 3 of 5 for a plain reason, a prefix
  template matches the TAIL of a longer number, so "20 /" reads as "0 /".
  0.35 s cold, 7 ms warm; `GagStock.pouch`, printed on the INIT line, and it
  crosses `inherit_unlocked` with the occupancy map because only the book
  prints it and a fight would otherwise throw it away.
  What it is FOR is `pouch_full` above — a toon that cannot restock is not
  sent shopping — plus the per-cell ask, since no one cell can hold more than
  the pouch does; with no pouch read that ask falls back to `MAX_PER_CELL`
  (30), a bound against a cell that never greys and **not** a carry limit.
  Deriving free ROOM from it and trimming the order was tried and removed the
  same day: `pouch - total` is a sound upper bound, but spending it down the
  order hands the whole budget to the top rank, which then greys out at five
  and leaves the rest unbought — the screen has to allocate, because only the
  screen knows the caps. `fill=False` restores the single-cell order exactly.
  Still ad hoc, knowingly so; the real version knows what it is about to fight.
  **Which levels the toon HAS is `GagStock.unlocked`, never the keys of
  `counts`** (FM-35, second half). `counts` holds the levels whose badge DIGIT
  parsed, so deriving occupancy from it means an unlocked level with an
  unreadable number reads as one level LOWER — which is how a toon that had just
  unlocked level 2 and held one of each went on being judged on its level-1
  stock, of which a new toon has plenty. The reader fills `unlocked` from
  `is_cell_unlocked` (blue fraction, 0.66-0.85 vs ~0) — a real signal, unlike a
  6 px digit — and `top_unlocked_level` falls back to `counts` only for
  hand-built stocks. Two consequences: the rule's evidence is the **deciding
  cell** (`level_read(track, stock_level_for(track))`), not the track, because a
  level-1 count says nothing about a toon who fights with level 2; and
  `describe()` prints `T2:?` when the level is known and the count is not,
  rather than silently falling back a level. `inherit_unlocked` carries the map
  across the one seam that swaps stocks — the live loop folding
  `battle_report`'s post-fight bag over the book survey's — since a battle grid
  knows what the toon is CARRYING and a freshly unlocked level holding zero can
  read there as nothing at all.
  **A track that read NOTHING is UNKNOWN, not zero** — reversed 2026-07-29, and
  it contradicts what `gag_reader`'s docstring used to say, so read this before
  flipping it back. One unreadable CELL still counts as 0, which is the safe
  direction and unchanged. But `read_cell_count` matches the badge against
  whole numbers **0-9**, so a cell holding TEN abstains — and ten level-1 gags
  is an ordinary new toon, whose every level then drops out and whose bag reads
  empty. A genuinely empty cell prints a legible `0`, so silence across a whole
  track is evidence of a FULL pouch far more often than an empty one. The old
  "absent → 0 → looks low → route to the shop" was reasoned as "wastes a trip
  but never sends an under-gagged toon into a fight" — true when a trip ended
  with the bot parked at the counter for a human, false since the bot works the
  counter itself, where it is an unbounded loop. `describe()` prints `T?:?` for
  an unread track rather than the fallback level with a zero beside it, which
  is what put "expects level 3" on the dashboard of a level-1 toon and kept the
  reading failure invisible. The **badge window** was then fixed against
  `gag_page_10_gags.png`: it starts at +8 from the cell centre, not +11, because
  the "1" of a "10" spans +9..+11 and the old box clipped it off and read the
  leftover "0" at 0.54 — a confident WRONG answer, worse than the abstention
  intended. It cannot go further left; the gag icon's cream pixels pass the same
  mask and at +4 the reference page's correct 5 and 0 become 46 and 48. The
  matcher's range went 0-9 → 0-99 with it.
  **The badge digit is pale BLUE on a blue tile, and saturation is the whole
  signal** — the fix for FM-35, where a toon reading `Total gags 0 / 20` passed
  the START gate. Measured over the four gag-page captures, value is 220-250 on
  both glyph and tile and separates nothing; the tile sits at sat 190-250 and
  the glyph's core at 40-60 with a wide anti-aliased skirt between, so
  `DIGIT_MAX_SAT` 90 kept only the cores and handed the matcher a thin, broken
  ring. Every read was scraping the 0.46 floor: THROW's zero at 0.49, SQUIRT's
  identical zero one row down at **0.37**, dropped — which left SQUIRT unread,
  and by the rule above an unread track is never LOW, and `sufficient` needs
  BOTH tracks low, so an empty bag reported fine and said nothing. At **110**
  (any threshold in 100..135 works; the ceiling is the icon's cream pixels)
  all sixteen known counts across the four captures read correctly, worst
  confidence 0.50, `KNOWN_ABSTENTIONS` empty. So the unread-track rule is no
  longer what stands between a two-digit count and a shopping loop — but it is
  still the safety, and what FM-35 added is that ONE silent track is enough to
  suspend the whole check, so `preflight` warns on `GagStock.unread_tracks`
  rather than only on a bag that read nothing at all.
  **The badge is matched ONE DIGIT at a time**, not as a whole number (the
  second half of FM-35, and the fix this file had wanted since the "10" case).
  Whole-number correlation is `laff_reader`'s matcher and it leans on the
  strip's aspect ratio, which a 1-2 glyph badge barely has: a lone **"1"** is a
  3x8 bar and correlates at 0.35-0.37 against every candidate, so a freshly
  unlocked level holding one gag abstained. Per digit it scores 0.52.
  `_glyph_columns` merges connected components on **x-overlap** before matching,
  because a glyph can break in two — the "5" on both developed-toon captures
  loses its top bar, and its pieces stack VERTICALLY where two digits never
  share a column. A multi-digit read carries its WEAKEST digit's confidence, and
  more than `MAX_BADGE_DIGITS` columns is the icon bleeding in rather than a
  bigger number.
  **A "1" is identified by its ASPECT, not by the template** — the third
  FM-35 report, `T2:1 S2:?`, where two identical level-2 "1"s one row apart
  scored 0.51 and 0.44 against a 0.46 floor and only one track read. That spread
  is the matcher having no opinion: a "1" is a bare vertical bar, so normalised
  to a square its IoU lands in the same band whatever the pixels do, and a floor
  inside that band is a coin flip per row. Measured over all 22 glyphs on the
  five captures (0, 1, 4, 5, 6, 7, 8): **every "1" is 0.25-0.38 wide over tall,
  every other digit 0.62-0.88**, no overlap and a 1.6x gap — better separation
  than the IoU manages. So `NARROW_GLYPH_ASPECT` (0.5) decides, `match_digit` is
  restricted to that one candidate (it grew a `candidates` argument; the same
  narrowing `match_number`'s aspect gate already did) and graded against the
  looser `MIN_BAR_CONFIDENCE` 0.30, which is a sanity check rather than a
  discrimination. All five captures now read **20 of 20** counts, none wrong and
  none abstained. The sticky note's "Total gags N / M" is still NOT a way round
  any of this — same 6-7 px glyphs, dark on yellow — but half of it turned out
  readable after all: its right-hand number is the POUCH and is read against a
  closed vocabulary (`read_pouch_capacity`, above); its left-hand one, the
  total carried, is not, and that is the half a count could have used.
  **And the argmax now needs a MARGIN** (FM-50, 2026-08-03): at badge size the
  rendered "0", "6" and "9" are the same ring give or take a pixel, and the
  two badge windows sit one row-pitch apart, so their sub-pixel phase gives
  the SAME on-screen zero different anti-aliased masks — one scored
  6:0.650/9:0.643/0:0.634 (a confident wrong 6, which is not "low", so a 0/25
  toon passed the START gate) while its twin scored 0:0.594/9:0.584 (right by
  a 0.010 coin flip). `MIN_DIGIT_MARGIN` 0.025 abstains a win by less —
  measured over all 28 known glyphs on six captures, every correct read wins
  by ≥ 0.042 and the two coin flips by 0.007/0.010 — landing the cell in the
  loud `unread_tracks` path instead of a silent wrong number. The "1"-bar
  path is exempt (the aspect rule narrowed the alphabet to one first).
  Reading such a cell rather than abstaining needs `laff_reader`'s
  grey-aligned matching plus a capture of a real 6/9 badge, which none shows
  yet — FM-50 "still open")
  + `ttbot/perception/gag_reader.py` (book → GAG tab) +
  `ttbot/tasks/preflight.py` (`evaluate` → GO / GAG_SHOP / HEAL / REFUSE — HEAL is a
  refusal that TIME fixes and callers must not treat as a failed attempt,
  FM-34 — `plan_gag_shop`,
  and the whole gag-shop detour as pure state: `RestockTrip` + `restock_tick`,
  the per-tick decision the live loop applies).
  **`--restock-gags` (`force_gags`) asks for the detour whatever the stock
  says** (2026-08-06): the rule is deliberately late — BOTH attack tracks down
  to their last gag — so this is how a watching user tops up before that, and
  it covers the `gags=None` case the rule answers with a GO. It beats
  `--no-gag-check` ("do not apply the rule, but go anyway") and still loses to
  REFUSE and HEAL: nothing to come back to if the card will not resolve, and a
  toon under the laff floor heals before it walks anywhere. **ONE SHOT**, and
  where it is spent is the load-bearing part — `force_restock` is cleared only
  once `load_option_mission` has the detour DRIVING, because a START that found
  no shop to route to returns before that and disarming there would eat the one
  trip the flag was asked for. A forced trip cannot loop: `restocked` asks
  `sufficient`, which the healthy bag the force overrode answers at once.
  The detour drives a mission that is NOT the task's, so it **holds** the
  executor (`TaskExecutor.hold`) and disables the loop's terminal-state
  break; skipping either is how a low-gag START drove to the task anyway /
  exited the process at the shop door (docs/DASHBOARD.md, docs/MILESTONE.md M5).
  The trip drives the indoor half through the shared `indoor_visit` machine
  (above) rather than parking on the doormat, so `AT_DOOR` now spans the whole
  visit and `restock_tick` RELAYS that machine's actions to the loop. Two
  consequences worth knowing: a still-short re-read re-DRIVES the trip (the bot
  walks the toon back in) instead of waiting for the user to, and a `failure`
  aborts the detour only while driving TO the shop — an indoor route that dies
  hands over to the user rather than sending a still-unstocked toon at the task.
  **The gate now also runs MID-RUN** (FM-49, 2026-08-03): the stock each battle
  folds back in used to have no consumer until the next START, so a hunt that
  emptied both attack tracks kept hunting — every next fight fled/timed out
  through the reset chain until `max_resets` failed the task. The loop's
  `maybe_start_midrun_restock` applies the same sufficiency rule on plain
  driving ticks (executor active in RUN phase, ACQUIRING/DRIVING, no return
  leg, no trip already, `--no-gag-check` honoured) and answers it with the
  same detour: `TaskExecutor.hold` now suspends an ACTIVE executor too
  (`post_update` goes inert while held — the shop mission's DONE must not read
  as the task arriving), the trip is `RestockTrip(resume_task=True)` (no
  dashboard option; the mission comes from `load_shop_mission`, which never
  touches `runner.current_task`), and a stocked exit resumes via
  `TaskExecutor.resume_from_detour` — same task, fresh plan from where the
  toon stands, tally preserved (`_after_reset`'s "resume" pending, applied
  immediately). Trigger ordering is load-bearing: AFTER `post_update` (the
  fight that emptied the bag banks its defeat first) and a started trip ends
  the tick (the mission swap invalidates the computed directive). It also
  fires on a task resumed after a reset, which is what makes the gagless
  flee-loop converge: fled fight → in-place reset (FM-48) → resume in the
  playground → shop → hunt on. An unroutable shop denies once per battle
  (`midrun_restock_denied`), not once per tick.
- **Unattended: `--auto`** (2026-07-29) — `ttbot/mission/auto_pilot.py`, pure state over an
  injected clock, decides one of SURVEY / REFRESH / START / PARK per tick and
  the live loop performs each with **the closure the matching dashboard button
  already called** (`start_init_survey` / `start_task_refresh` /
  `window.select_option` + `request_start`). No new FSM state, nothing new that
  touches the game: a lap is INIT → pick → START, and a finished task re-reads
  the ToonTasks page and starts the next one. It is **the default** unless the
  run asked for something else — `--idle`, a named `--mission` or
  `--task-mission` each opt out, `--no-auto` forces it off (`auto_requested`);
  **`--inject-task` does NOT opt out, and its doing so was the whole of
  "injection does not work"** (2026-08-07): auto off never turned the
  PLACEHOLDER MISSION off, and the injected provider is polled in IDLE only
  (`_idle_tick`), so a bare `--inject-task` run drove `loopylane-danger-loop`
  from tick zero and never asked for the card — including the `_run` line
  inside `scenarios/inject_10_cogs_punchline.json`. Everything downstream was
  already built for the pair (`auto_pilot.is_injected` prefers an injected card
  over the book's, which could only ever fire with both flags given). An
  injected run now parks in IDLE — `start_idle` takes it too, so `--no-auto`
  waits for the buttons instead of driving the loop — and `--idle
  --inject-task` is still the two-stage confirm. `--restock-gags` is read by
  the START gate ALONE, so `--task-mission` and `--no-visualization` cannot
  honour it and now say so at startup rather than driving past the shop.
  **And the other half of "injection does nothing" was that a bad path is
  INVISIBLE**: `ScriptedTaskProvider` watches a path, so a file that is not
  there loads nothing, the picker offers the book's tasks instead, and the run
  looks like one that ignored the flag — `--inject-task
  inject_10_cogs_punchline.json` from the repo root, for a file in
  `scenarios/`, printed not one word. The path is now READ AT STARTUP (by
  `tasks_from_document` directly, never through the provider, whose reload
  RENAMES a file it cannot parse) and a missing or unparseable one is a
  `parser.error`; an empty document only warns, being how a run is armed for a
  drop later. Every reload logs its count, its failure, or the `.consumed`
  rename — which renames the user's own file, a checked-in scenario included,
  so the same command a second time finds nothing there. And an **unknown key
  is named** (`scripted_tasks.unknown_keys`): the schema is closed and drops
  them, so `"level": 3` beside a `count` looks exactly like the `min_level`
  that was meant and the hunt carries no floor at all; `_about` / `_run` are
  the comment convention and are exempt;
  it needs the dashboard, since the task pipeline has always been built out of
  dashboard callbacks. It acts only when the bot is idle AND quiet, which is
  what makes a decision taken on last tick's state safe.
  Three rules carry it. **The remembered list is dropped the moment the bot
  moves**: `load_option_mission` feeds `TaskExecutor.offer_plan`, which is
  honoured AHEAD of the executor's already-finished guard (FM-22, deliberately
  — that is how a re-run works), so a stale list is the one way the bot could
  redo the task it just completed. **One repeat guard** — the same option
  started 3 times with the list unchanged parks the run — covers every
  unproductive lap at once (an HQ trip that brings back no card, a task that
  fails identically, a START the gate keeps refusing), and it is keyed on the
  option's LABEL, never its slot key, because a finished task is REPLACED in
  its slot by the next stage of its chain and `live-0` legitimately repeats.
  **The first RUNNABLE option, not the first**: one unresolvable card (fishing)
  would otherwise stall the loop forever on the one thing the bot cannot do.
  An empty task list needed no special case — `bot_init` offers Toon HQ on any
  list with a free slot and `npc_interaction` works the panel, so "no tasks"
  resolves by itself to go and get one. Every give-up route parks and says why
  on the panel; none ends the run. Two fixes fell out of it that the manual
  flow wanted too: START gates on `live_laff()` rather than INIT's minutes-old
  reading, and a gag-shop detour that will not route no longer leaves a
  `RestockTrip` behind for a trip nobody set off on. docs/DASHBOARD.md `--auto`.
- **Dashboard / tooling**: `ttbot/dashboard/navigation_visualizer.py` renders the view (gap
  strip, coordinate crop, cog/battle panel, and the rightmost COG LOG column —
  the last 5 cogs and how the classifier named them) as a BGR ndarray and knows
  nothing about windows. The **shell** is picked by `--dashboard-backend`: `ttbot/dashboard/dashboard_cv.py`
  (`CvBotWindow`, the **default** — control panel drawn as a composited column,
  `cv.imshow` + `setMouseCallback`) or `ttbot/dashboard/dashboard_ui.py` (`BotWindow`, Tk). They
  share one interface, so navigate_mission swaps a class name and nothing else.
  **cv is the default because Tk measured slower live**: 20 fps on a street vs
  30 with `--no-visualization` (2026-07-27). Nothing is drawn over the graph on
  either — `render(bot_status=None)`, readouts live in the panel column.
  **The MAP column is the MODEL, and it is fitted to the zone** (2026-08-07, two
  live reports: too zoomed in indoors, and stop drawing the hand graph). Both are
  the same question — what is this column a picture of — so the viewport and the
  drawing now answer it together: `_fitted_bounds` takes `region.bounds` whenever
  `render` was handed a region and the graph's nodes only when it was not, and
  `_draw_base` draws no graph nodes / edges / door squares / building captions
  over a model map (the route polyline and the corridor rectangles go with them).
  Fitting the hand graph is what caused the indoor zoom: an interior graph is
  three hand-placed points inside a room ten times their spread, so `indoor1`'s
  15x19 room ran off two edges of the panel; fitting the region gives 28.3
  px/unit against a street's 0.7, and the caption and scale bar say which you are
  looking at. **No units-per-pixel clamp** — a fit-to-bounds viewport is
  scale-free and a clamp could only re-break one end of that range. `--nav graph`
  and any zone with no extracted world still draw the graph, captioned as the
  fallback, because the alternative is a blank map and because that IS what those
  legs are driven on; `visualizer.graph` stays assigned and Graph Studio /
  navigate_street / navigate_ttc pass no region and are unchanged. Measured
  against HEAD in one process: per-tick 1.51 -> 1.50 ms (sillystreet), zone
  change 10.75 -> 10.04, nothing regressed — the region blend is now over the
  720 px map column rather than the whole 1840 px canvas, and every world-space
  draw goes through that column as a numpy VIEW, so a toon standing outside the
  fitted zone falls off the map instead of painting the panel beside it.
  docs/DASHBOARD.md "The map column" has the table.
  docs/DASHBOARD.md has the `--idle --inject-task` two-stage confirm workflow.
  `tools/graph_studio.py` (docs/GRAPH_STUDIO.md); `tools/replay_recording.py`.
- **Unattended runs go through `tools/run_bot_supervised.py`, not through
  `navigate_mission.py`** (2026-08-05). The thing that ends a night is not the
  bot: it is the CLIENT. Three modals do it — *your internet connection ... has
  been unexpectedly broken*, *Uh oh! ... failed to reconnect* (whose OK quits to
  the launcher), and, the common one, **"Your Toon got sleepy and went to bed"**,
  the AFK kick, which every honest stand-down the bot has walks straight into: a
  parked toon stops moving, and a toon that stops moving is put to bed. The
  supervisor runs the bot, watches the client every 5 s, and when it is no
  longer in the world stops the bot (a dead client is no place to be pressing
  keys), drives whatever is on screen back to a toon standing in a playground —
  modal, launcher GO, title screen, picker, in any order, because the order is
  the part no capture pins down — and starts the bot again, which IS the INIT.
  The modal detector is about SHAPE, not about which modal: a big cream box
  centred on a DARK screen with a blue OK disc low inside it, clicked at the
  disc that was actually found. Keying on the backdrop was the first attempt and
  it was wrong — the backdrop is the faded world, so the same dialog measured
  backdrop saturation 209.7 on one capture and 7.1 on another. Swept over all
  25 888 recorded frames it claims 931, every one a real modal or picker.
  It also restarts a bot that has STOOD DOWN (`auto: standing down`,
  `executor: task NOT acked`, `Parking in IDLE:`) and stayed that way for
  7 minutes: nothing inside the process ever un-parks it, a fresh INIT clears
  the repeat guard, and the world has moved on.
  **And it restarts the CLIENT when the WORLD stops** (2026-08-06, FM-75):
  the third way a night ends is a client still drawing the world and no longer
  serving it — no modal, no picker, no stand-down, the bot alive and the FSM in
  RESET holding for a Shticker book icon the frozen client is not drawing.
  Nothing inside the process can fix that, because the conditions that freeze
  the toon are the conditions that hide the escape;
  `recordings/20260805-084029-flight` spent **3.98 hours** that way, 97% of its
  424 752 ticks in RESET, bit-identical at `(23.951, 23.562)`.
  `ttbot/recovery/world_freeze.py` is the rule and it is pure: bit-identical
  `x`, `y` **and heading** plus an unchanged `mission_state` for
  `FREEZE_SECONDS` 180, in a state the bot is trying to MOVE in. Every clause
  was measured rather than reasoned. **Heading** is what leaves the wedge path
  alone for free — 21 of 23 recorded wedges free themselves in a median 8.1 s
  through RECOVER_STUCK, and a wedged toon still TURNS, so it never looks
  frozen. **The parked states** (IDLE, DONE, FAILED, BATTLE, RECOVER LAFF) are
  excluded because standing still is what the bot is for in them: over all 128
  recordings a bit-identical pose is held 434 s in DONE, 382 s healing, 191 s
  in a fight and hours in IDLE, so any threshold clearing THOSE would sit above
  seven minutes and catch almost nothing. **180 s** sits in a real gap — the
  longest constant `(pose, heading, state)` run in a driving state that
  RECOVERED is 111.5 s and the shortest that never did is 262 s — and it is
  wildly generous against the ~5.7 s server hitches (20 of 26 hard freezes)
  that it must ignore. An unreadable pose is NEUTRAL: the panel reads fine
  through a freeze, so a blind tick is an OCR event, and a clock any OCR gap
  reset would never fire while one that ADVANCED on gaps would fire on a blind
  toon that was walking.
  The poses come from the RUN'S OWN telemetry (`TelemetryTail`), not from a
  second look at the F1 panel: flight recording is on by default, the run
  prints its directory on the stdout the supervisor already tees, the rows
  carry `mission_state` — which no panel can say and the rule cannot do without
  — and, decisively, `recordings/` IS `telemetry.jsonl`, so the shipped
  watchdog and its regression suite read byte-identical input.
  `--no-flight-record` therefore means no freeze watchdog, said once;
  `--freeze-seconds 0` turns it off. Lag cannot be provoked, so the decision is
  a pure function over `(t, x, y, heading, state)` replayed against the real
  thing: `tools/build_freeze_fixture.py` -> `tests/test_fixtures/freeze_episodes.json`
  -> `tests/test_world_freeze.py`, which must fire on every episode that never
  recovered and none that did. **Only the ACTION is unverified live** (stop the
  bot, WM_CLOSE then terminate the client, `ensure_playable` back in through
  the launcher, restart) and it is provoked by killing the client by hand.
  A hung BOT is deliberately not covered: telemetry stops, no later timestamp
  arrives, the clock cannot advance — a different gap, and not one to tune this
  around. Its own DPI-awareness call is
  load-bearing — an unaware process reads the game's 822x656 window as 548x437
  and every detector fails on a perfectly good screen.
  **`TOON_CARD_FRAC` names WHICH toon, and it named the wrong one** (live
  2026-08-05): the picker is a 3x2 grid, the fraction was measured on an
  account whose only toon sat in the MIDDLE slot, and on a two-toon account
  that same point is slot 2 — so a reconnect logged in as a fresh tutorial toon
  with no tasks, no gags and no book, and the bot drove it. The bot's toon is
  slot 1, top left. There is no cheap way to read a name off a card, so this is
  a constant to change when the toon moves slots, guarded by a test that at
  least asserts the click lands in the left column and top row of a real picker
  capture. **`is_toon_picker` asked the same roster-shaped question and was
  rewritten with it**: "the MIDDLE card is GREEN" held only because that
  account's only toon sat in slot 2, and a reconnect that cannot see the picker
  ends the night. It now asks the structural question — all SIX cells of the
  3x2 grid are big saturated blocks (an occupied card or a `MAKE A TOON`
  placeholder, both), on the flat blue sheet. Measured over all 137 806
  recorded frames on the weakest of the six: the three real pickers on disk
  score **0.739 / 0.745 / 0.828** and every other frame **<= 0.43** (closest:
  a blue-tiled Cog HQ interior at 0.406), so `PICKER_MIN_CARD_SATURATION` 0.60
  sits in the gap. Two of the sweep's three "false positives" turned out to be
  pickers nobody had noticed in the ring recorder — one a previous reconnect,
  one the `PLAY THIS TOON` rollover, both now fixtures.
  **And a client that DIES leaves a launcher modal ON TOP OF GO**, so the
  remembered GO fraction lands on a disabled window for ever ("Gadzooks! ...
  crashed ... log in again?"). It is a Win32 message box, not game art, so
  `dismiss_launcher_crash_dialog` answers it the Win32 way — find by title,
  find the Yes button by text, post BM_CLICK — and `click_launcher_go` calls it
  first. No coordinates to re-measure.

Docs index: docs/MILESTONE.md (**the goal tracker — keep it updated**),
docs/NAVIGATION.md (**the model-based navigator** — the extracted world, the
flow field, the one-method seam onto cog avoidance, and the offline validation
tools; read it before touching steering),
docs/INTEGRATION.md (FSM contracts + file ownership), docs/FAILURE_MODES.md,
docs/RECORDING.md, docs/COMBAT.md, docs/TASK_READER.md, docs/BOOK_RESET.md, docs/DASHBOARD.md,
docs/GRAPH_STUDIO.md, docs/GRAPH_SCHEMA.md, docs/NAMETAG_YOLO.md,
docs/COORDINATE_DETECTOR.md (**where the reader LOOKS and which digit it
reads** — `panel_locator`'s tracking, the three `--coord-detector` profiles,
FM-76/77/79, and what the hand-read set can and cannot tell you),
docs/FISHING.md, docs/DOOR_NAMES_HANDOFF.md (building names off the game's own
table; the extracted world vs the hand graph),
docs/CROSS_TOONTOWN.md (**driving a hood other than TTC — BUILT, NEVER DRIVEN** —
Toontown's full tunnel topology derived from the DNA, what landed in §0-§5 and
§7 with its measurements, the pocketed-door defect, what the first live run
should point at, and why the map teleport is still parked),
docs/WATCHING.md (`tools/watch_incident.py` — **the observation tool, and
observing comes before debugging**: `--storyboard` sheets a WHOLE run with a
map-beside-frame panel per cell — walkable region, route, goal, 20 s pose
trail — so looping and belief-vs-world mismatches, which fire NO anomaly and
which telemetry alone cannot surface, are one-glance judgments; `--list` /
`--incident` stay the anomaly-window view. ~10 image Reads covers a run:
watch it before forming a hypothesis and again after the change).
Also on disk, none of them current work: docs/PERF_HANDOFF.md (the lag hunt,
RESOLVED — §2's `--f1-settle` A/B is the one live thing it still wants),
docs/HANDOVER_COORD_SIGN.md (RESOLVED as FM-42; kept because
`coordinate_detector` and its tests cite it for the evidence), and
docs/TTC_NAVIGATION.md (the standalone `navigate_ttc.py` prober — **not** the
driving path).

## Load-bearing conventions

- Angles: positive heading error / bearing = steer LEFT. Game heading 270°
  = math 0° (+X). Camera FOV ≈ 70°.
- The avoidance↔follower seam: `heading_bias := chosen_target_bearing −
  route_heading_error`, so the merge `error = command.heading_error + bias`
  reproduces the planner target exactly. Don't break this identity; the
  recorder, replay and visualizer all depend on the `AvoidanceState` shape.
- Telemetry (`telemetry.jsonl`) schema changes must be **additive** so old
  recordings keep replaying.
- Steering constants live on `GapPlanner` / `CogAvoider` / `PathFollower`
  __init__ kwargs. `far_height_fraction` 0.045 is screenshot-calibrated
  (2026-07-24) — don't retune casually.
- UI calibration provenance: task UI constants come from Realms captures
  (user confirms identical to TTR). The **battle** UI turned out to differ
  from Realms and was fully recalibrated on accurate TTR captures
  (2026-07-24, `reference_ui/combat/ttr_screenshot_accurate.png` is the
  authority). Remaining risk everywhere is coverage: UI states no
  reference ever showed.
- ttbot/mission/navigate_mission.py FSM internals belong to the contracts layer — new
  recovery features plug in via `mission_contracts` protocols at the
  marked seam; see docs/INTEGRATION.md's ownership map.
- Regression recordings for the fatal failure modes: 20260722-025914
  (FM-2), 20260722-034922 (FM-4), 20260722-042637 (FM-7) — rerun after
  avoidance changes; "target-outside-gap violations" must stay 0.

## Current state & next steps (2026-07-26, after two live sessions)

The dashboard workflow runs live end to end: INIT → pick a task → START →
drive → fight → re-read progress. A VISIT task has been completed unattended
(Silly Street, The Laughin' Place) and a WANTED cog hunt banks defeats. Two
live sessions and nine fixed bugs are logged in **docs/MILESTONE.md** — read that
before starting a new live run; it also carries the measured loop budget.

`--auto` (2026-07-29) chains that workflow into itself and is now what a bare
`ttbot/mission/navigate_mission.py` does. **Never run live**: the lap it drives is four
button presses that have each run live, but the chaining has not, so the first
session wants watching — every `auto:` console line is one decision, and a
stand-down prints its reason and leaves the buttons live.

Next, in order:

00000. **THE WHOLE GAME IS ROUTABLE AND NOT ONE ZONE OUTSIDE TTC HAS BEEN
   DRIVEN** (2026-08-08, docs/CROSS_TOONTOWN.md "The first live run"). Offline
   this is complete: 30 zones extracted, the four playground tables derived,
   routing reading the extracted world, the cross-hood walk, and the suit table
   for all 17 streets — 3 291 unit tests, 0 approaches off the region,
   `evaluate_field_nav` 1 243/1 269 with no failure starting at a tunnel. What
   a live run adds is everything a simulation cannot: whether the flow field
   drives a zone with no hand graph, whether the entry check names the tunnel
   it crossed at, whether the map column draws a region for a zone the
   visualizer has no graph for, and whether the book's location box READS in a
   hood its calibration never saw (docs/CROSS_TOONTOWN.md §6 — the one item
   that cannot be done offline, and the stake went up because a misread is now
   a wrong graph key rather than a refusal). First run: `--record`, Toontown
   Central → Donald's Dock, three crossings, one of them ungraphed. Watch for
   `nav: <zone> has no hand graph; driving it on the extracted world`, and
   capture a location box per hood while you are there.

0000. **THE PANEL IS TRACKED NOW AND IT HAS NEVER BEEN DRIVEN LIVE**
   (2026-08-08, FM-85, docs/COORDINATE_DETECTOR.md "Where it LOOKS"). Offline
   this is the biggest coordinate win since `v2`: over 164 recordings, frames
   delivering x AND y AND h go **3 029 -> 4 183**, and over the eight
   `--no-tab` recordings — the regime the user's own
   `recordings/20260808-000732-flight` is in, camera close and the bubble two
   to three times its calibrated size — **758 -> 1 219**. But it is 8 114
   recorded frames at ~1 Hz, and what a live run adds is a 30 Hz gap between
   ticks, which makes tracking strictly easier and full scans strictly rarer
   than anything measured. So the first watched run is a MEASUREMENT, not a
   demo: read `coord-lock` and `reckon %` off the perf line and the same three
   telemetry ratios §000 uses (x-or-y blank with the panel found; COORDINATES
   LOST with the panel on screen; ticks on the bridge). Two costs to watch
   because they are the ones a recording cannot show: the tick budget (the
   tracked read is ~4.1 ms against the calibrated window's ~2.2, and `bot` was
   6.8-10.3 ms), and whether a scan ever lands on something that is not the
   panel — it cannot, in principle, because the READER classifies and nothing
   else makes four rows of `int.ddd`, but principle is not a live run.
   `--no-panel-tracking` is the way back to the search and
   `--coord-detector v2` the way back to the reader; they are independent.

000. **`--coord-detector v2` has had its watched run and it held; what is left
   is COVERAGE, not doubt** (2026-08-06, FM-76/77/79,
   docs/COORDINATE_DETECTOR.md). Live: three door-to-door VISITs and a won cog
   battle with a gag-shop detour, x-or-y blank on driving ticks **32.9% ->
   6.4%**, LOST-with-the-panel-on-screen **6.7% -> 3.0%**, and the cost never
   surfaced (26-30 fps, `bot` 6.8-10.3 ms — the shipped reader's own band).
   The session also FOUND a bug, FM-79, which is now fixed and tested. **It is
   the DEFAULT as of that day** (`DEFAULT_COORD_PROFILE`, commit 34d0e1a), so
   what follows is the list to WATCH on the next runs rather than a gate ahead
   of the switch — and `--coord-detector shipped` is the one-flag way back if
   any of them reads worse: **fishing** (`--fishing-live`, where the panel is
   read from the dock's low camera), **an interior other than `indoor1`**, a
   **second cog defeat and the book VERIFY trip** (a TTR server outage ended
   the run first), and any **playground** leg. Each is one injected task.

00. **SUPERSEDED BY WALKING, 2026-08-08 — kept for the measurement.** FM-66's
   stranded toon now has an ordinary escape: Goofy Speedway is EXTRACTED, hangs
   off Toontown Central by one tunnel, and `area_is_workable("goofyspeedway")`
   is True, so the route out is a single drive-through leg on the flow field
   (docs/CROSS_TOONTOWN.md §3/§4). **Not driven live.** The map teleport stays
   parked for the reason at the bottom of that doc — it is unlocked
   progressively and the bot cannot tell which destinations are open — and
   becomes an OPTIMISATION rather than an escape: five crossings to Donald's
   Dreamland is real time, and that is now the argument for it. The original
   entry, whose click measurement is the only one anybody has:
   *The toon reached **Goofy Speedway** and nothing in the bot
   could get it out: every option reads "current playground is unknown or
   ungraphed" so `--auto` stands down and nothing drives; the AFK kick returns
   the toon to the same zone; and the book's own Go Home detour reaches the
   estate whose *Back to Playground* goes back to the zone it came from. What
   DOES work, measured live: the Shticker book's map page is **clickable** —
   one click on Toon Hall at client **(402, 252)** of an 800x600 frame
   (frac `(0.5025, 0.4200)`) teleported the toon from the Speedway straight
   into Toontown Central. That is the general escape from any zone the bot will
   never graph, and `_ask_the_book_for_a_way_home` should use it instead of the
   reset. Needs a click target measured per playground (only TTC's is known)
   and the book-state care `BookResetMachine` already has.* **How the toon got
   there is still worth knowing** and is unchanged by any of this: no planned
   route entered Goofy Speedway then (and none does now either — it is a
   destination nothing resolves to, only a place to be got out of); the answer
   is FM-67, an **unstick** episode in the playground that walked the
   toon through a tunnel nothing routed it to, the black screen read as a door
   entry, and the door's NAMED interior was believed 89.8 units out of the
   building. The named-door spawn check now catches the second half; whether
   `unstick_recovery`'s growing arcs should respect the door/tunnel guard the
   follower uses is the first half, and still open.

0a. **A DECISION FOR THE USER, not a bug: the bot ran out of runnable tasks**
   (live 2026-08-05, ~06:50, after it had autonomously finished a DELIVER, a
   4x Pencil Pusher hunt and the HQ turn-in). With an empty task list it drives
   to Toon HQ and is offered three cards:
   *CHOOSE — Drop or: Lure, HQ Officer, Reward: Gag training*;
   *WANTED (Just for fun!) — 5 Level 5+ Cogs, Anywhere*;
   *WANTED (Just for fun!) — 10 Cogs, Anywhere*.
   It refuses all three, correctly by its own rules — the first is a gag-TRACK
   choice that `task_resolver` cannot route (and picking a track is a permanent
   character decision nobody should make for you), the other two carry the
   just-for-fun marker — so `--auto` parks and the supervisor restarts it into
   the same lap. The two WANTED cards are the question: they are ordinary,
   parseable, completable generic cog hunts, and the *stated* reason for the
   just-for-fun refusal ("the bot has no way to complete one") is true of a
   CATCH card and false of these. Letting them through means parsing marked
   cards and leaning on `_task_card_is_routable` alone — which is the check
   that actually answers the question — but it also spends a task SLOT on
   something that does not advance the story, so it is the user's call, not a
   fix to apply unattended.
   **The bigger half of it was a GRAPH GAP, and it is CLOSED as of 2026-08-06
   — by data, without graphing anything.** Named door nodes per graph:
   sillystreet **43**, loopylane **30**, punchlineplace **23** — and the TTC
   **playground 2**, `Toon HQ` and `Gag Shop`. Everything else in the
   playground was ungraphed: the School House, the Library, the Bank, the
   Clothing Shop, the Pet Shop, Toon Hall. So a VISIT or DELIVER card naming
   one of them was unroutable. Watched live: three consecutive HQ trips offered
   `VISIT Professor Wiggle`, `VISIT Professor Pete` (Toontown School House) and
   a garbled cog card, all refused, and `auto` parked on the repeat guard —
   *"started 'Pick up a task from Toon HQ' 3 times and the task list never
   changed"* — which is the guard working, not a bug.
   The extraction now names **9/9** TTC playground doors and `task_resolver`
   matches against those, so all six route today (docs/DOOR_NAMES_HANDOFF.md).
   Two caveats. The indoor half is still `graphs.json`, so a visit to one of
   them stops on the DOORMAT and the conversation is the user's, exactly as
   before interiors were graphed — graphing those interiors is what is left,
   and it is still the SMALL win it was called (only about two tasks in the
   game ever send a toon to one of these buildings; user, 2026-08-06,
   correcting an earlier note that called it the highest-value work for
   throughput, a ranking that was invented and never measured). And **nothing
   here has run live** — the first watched run should be a VISIT to a TTC
   playground building. Check this BEFORE reading a quiet night as a failure.

0. **COORDS_LOST on a street is usually a WEDGE, and it goes straight to the
   book reset** (live 2026-08-05, four times in an hour on Silly Street). The
   pinned frames show the same thing every time: the toon is jammed against a
   building and the camera has clipped *inside* the wall, so the F1 thought
   bubble is off-screen and the panel reads nothing. `StallDetector` cannot
   fire — it needs poses, and there are none — so the 10 s coords watchdog wins
   and spends ~40 s on a teleport plus a re-plan to fix what
   `unstick_recovery`'s jump-and-arc fixes in three seconds.
   `ANOMALY_TARGET_STATE[COORDS_LOST]` pointing at RECOVER_STUCK (whose
   ESCALATE is already the same reset) is the obvious change and it is one
   line, but it is a change to the recovery CHAIN and wants a watched live run:
   the same anomaly also fires for a joined battle (FM-15) and for a genuinely
   blind panel, where wiggling is not wrong so much as pointless. Every reset
   tonight recovered cleanly, so this is a cost fix, not a correctness one.
   **Re-confirmed live 2026-08-05 and then measured, TRIED, and backed out.**
   Two more of these on Punchline Place, both the identical pinned-frame shape
   (blurred wall filling the screen, camera inside the geometry, position
   frozen at `(308.5, 76.6)` for the whole window), so the diagnosis is not in
   doubt; and `unstick_recovery` freed the toon on all six STALLED entries the
   same hour, 3-6 rounds each, so the cheap answer works. The line was changed
   and reverted for one reason: **21 tests use COORDS_LOST as their way IN to
   RESET**, and it is the only anomaly that targets RESET, so rerouting it
   leaves no anomaly reaching the state those tests are about
   (`ResetEventTests`, `PlaygroundResetLocalizationTests`,
   `DeferredRecoveryTests`, `ResetHandlerTests`, `ResetContextStampTests`,
   `test_current_area`). That is a redesign of how the suite enters RESET, not
   a one-line mapping change, and it is not the sort of thing to reshape
   unattended for a throughput win. Whoever takes it should give RESET its own
   test entry point FIRST — a direct `request_reset`, or a fixture anomaly —
   and then move the mapping.

0b. **CLOSED 2026-08-06 — model-based navigation deleted the premise.** Kept
   for the measurement and for `--nav graph`, which still steers exactly this
   way. There is no corridor to wander from any more: the field's cost is
   shaped by CLEARANCE (`WALL_WEIGHT` 3.0 at zero, 1.0 beyond `WALL_COMFORT`
   6.0), so the cheap line runs down the middle of the road and the shopfronts
   are priced up on every street at once, without moving a node — and note
   that the "cross-track term" option below would have been the WRONG fix, for
   FM-2's reason: a cross-track term is an instinct to walk back toward
   whatever pushed the toon sideways, which is usually a cog. docs/NAVIGATION.md.
   *(Original entry: a decision for the user.)* **Punchline Place is graphed
   close enough to its
   buildings that the follower's ordinary wander reaches them** (FM-72, live
   2026-08-05, three incidents in ten minutes on the same leg — one wedge on a
   building corner, two walks through an ungraphed door, all plain route
   driving with no homing and no threats). Measured over every recorded DRIVING
   tick, distance to the nearest graph edge: ttc median 2.4 / p90 15.1,
   sillystreet 6.6 / 16.2, loopylane 8.1 / 16.9, **punchlineplace 9.5 / 23.0**;
   and on Punchline the wander is SYMMETRIC (7 606 ticks left of the edge, 7 017
   right; signed p10 −15.6, median +0.6, p90 +20.6), so it is not a steering
   bias and not a Punchline-specific fault. ±15-20 units is simply this
   follower's working envelope on every street, and Punchline's serpentine
   corridor (x~300, x~454, x~526 weaving between building blocks) is drawn
   inside it. Two fixes and both are yours to pick: **graph data** — move those
   vertical runs toward the street centre and/or give the edges a `width` (only
   the two tunnel-mouth edges carry one today), which is cheap and touches
   nothing else; or **a cross-track term in the follower**, which is the
   steering path and changes every street at once. The recoveries do handle it
   today (~3 s for the wedge, ~15 s for the wrong door), so this is throughput,
   not correctness.

1. **Unstick recovery — landed offline 2026-08-02, LIVE-CONFIRMED 2026-08-05.**
   `ttbot/recovery/unstick_recovery.py` above: STALLED → RECOVER_STUCK → jump + forward +
   growing alternating turns → escalate to the same reset as before. It fired
   six times in one supervised hour and freed the toon every time without
   reaching the reset — 3 rounds / 50.3 units, 5 / 40.4, 4 / 47.1, 5 / 11.2,
   2 / 14.0, 6 / 342.0 — so the client does hop on the pulsed Ctrl and an arc at
   walking speed does free real street geometry. What is still unmeasured is
   whether `escape_units` 8 is the right line between "slid free" and "shuffled
   in place" (the 11.2-unit escape is the one to watch). Every round prints one
   `unstick:` console line and the dashboard state reads `RECOVERING - WEDGED,
   WIGGLING FREE`; `--no-unstick` restores the old straight-to-reset behaviour.
1b. **Dead reckoning wants a live read** (landed offline 2026-07-28,
   docs/MILESTONE.md). Watch `reckon %` in the perf line on a real street leg: it
   says what share of ticks the bridge covered, and next to `coord-lock` it
   separates "the OCR is missing ticks" from "the bot noticed".
2. **The live lag was the Tk shell — largely RESOLVED 2026-07-27.** The
   `--no-visualization` experiment settled it: 20 fps on a street with the Tk
   dashboard, 26 in a playground, **30 with the dashboard off** — and 30 was
   what the pre-tkinter OpenCV dashboard gave. So the dashboard *was* the
   regression, and the offline harness simply never modelled Tk's live repaint
   cost under a saturated DWM (docs/PERF_HANDOFF.md §1). The fix is `ttbot/dashboard/dashboard_cv.py`,
   now the default backend. **Verify the fps on a live street leg** — the render
   itself (~7 ms with live args) is still on the loop thread and has grown since
   `0e985dc`; if it lands under 30, `--dashboard-fps 15` is the knob. Still
   worth doing: the `--f1-settle 0` vs `0.02` vs `auto` A/B (handoff §2 — it is
   about steering *staleness*, not frame rate, and fps cannot show it).
3. Missing captures: battle target-selection UI (blocks 2+-cog fighting),
   non-green health bars, sad state, book non-map pages,
   a gag shop with a **non-empty cart** and with SOUND/DROP unlocked — every
   cart badge in the one reference capture reads 0, and no capture shows an
   unlocked cell on a track whose bar is itself blue or cyan — and, new with
   the dialogue reader (2026-07-29): a **gag shop immediately after Done is
   clicked** (the assumption is that the counter closes and the coordinates come
   back; if it does not, `BUY_GAGS` needs an explicit dismiss) and a
   **shopkeeper balloon** if one exists at all. Three of that list were had on
   2026-07-29 from the FM-36 reproductions and are now in
   `reference_ui/indoor_ui/`: the **post-Choose dialogue chain**
   (`dialogue_bubble_close_button.png`, and it is where the CLOSE cross came
   from), the **tall multi-line balloon** (`dialogue_bubble_three_lines.png`,
   213x108, aspect 1.97), and the arrow's **dim pulse phase**
   (`dialogue_bubble_dim_arrow.png`), plus the smallest balloon then seen
   (`dialogue_bubble_short_line.png`, "Good luck!", 106x65). Two more came out of
   FM-41 the same day: `dialogue_bubble_one_word.png` ("Bye!", 60x63, aspect
   0.95 — which is what retired the wider-than-tall rule the three-line capture
   had just corroborated) and `dialogue_bubble_close_hover.png` (the CLOSE cross
   in its gold rollover state). What is still thin there is the CLOSE cross —
   still one NPC per state, two captures red and two gold — and the small end of
   the size floors, which now rest on that one 60 px balloon; **a shorter word
   would fail on the BUTTON's position fraction, not the balloon's size**, since
   "Bye!" puts it at 0.583 against a floor of 0.50. Nothing shows a rollover on
   the forward ARROW; 10 047 indoor frames have it only ever at hue 94/102/103,
   including frames straight after a click, but that is absence of evidence.
4. Door targeting (`navigate_street --target-door <id>`) and homing
   (`--home-cog any`) as standalone street tests.

`indoor1` was finished 2026-07-29 and all three NPC layouts now drive: its NPC
node was labelled but still TYPED `door` (it was graphed as one), and a graph of
only doors has no backbone for GraphPlanner, so the whole layout was refused as
a candidate. `test_graph_io.ShippedInteriorTests.KNOWN_INCOMPLETE` is empty —
which is what it is for; half-graph a new interior and it says so there.

Known deferred: **a battle the bot didn't start costs a blind window**
(FM-15: joining another toon's fight shows no gag panel, so it reads as a
lost toon and escalates to a book reset that cannot run mid-battle — joined
battles are inevitable and fine to fight. **The dangerous half is fixed**: the
click no longer opens Settings (FM-43's positive icon gate), RESET holds while
`snapshot.battle` is up, and an unserved corner DEFERs the tick back rather
than parking in a state that fights nothing (FM-58). What is still open is the
window itself — the fix is to wait out an *unexplained* coords loss ~30 s
instead of escalating through it, and note FM-68 makes the tempting
"widen battle detection" follow-up more expensive than it looks. FM-16's
shifted camera needs a sprint double-tap the wiggle
recovery cannot produce), cog-hunt identity by NAME (**FM-20**, now half-fixed:
the channel and the level check landed 2026-07-27 — `battle_report` above — so a
cog read below the task's level floor no longer counts, and the executor's
VERIFY phase still backstops the rest by trusting the book's count over its own.
What is left needs the click: `combat_vision.read_cog_info_panel` is
TTR-verified already, so the missing pieces are the click itself and a hook at
the first CHOOSING phase; landing them fills `BattleReport.cog_names` and no
call site changes, docs/COMBAT.md TODO 1b) and a **successful
RUN escalating into a full playground reset** (FM-17).
A **door forward-block freezing the toon** where a cog would make it turn was
fixed 2026-07-28 (FM-19): a forward-vetoed tick now always holds a rotation key,
at both steering seams — `apply_heading_bias` when the deadband would emit
nothing, and `apply_door_guard` when its own veto takes the last key. Measured
offline over 3960 forward-vetoed door geometries: 116 key-free ticks before, 0
after, and all 116 came from the guard's veto rather than the deadband, because
its ±60° cone is far wider than the door wedge that vetoed forward.
Nametag classification was fixed 2026-07-27 (docs/NAMETAG_YOLO.md);
what remains there is recall on tags the F1 info bubble covers — the bot's own
coordinate readout eats a third of the remaining abstentions — and the
detector's own false positives on street geometry, which is a YOLO issue, not
a classifier one.
Robustness gaps: the Shticker book's page is sticky state the bot neither
reads nor normalises — a book left open (worse, left on Options → Video) by a
killed run derails the next INIT *and* every book reset; and `place_beside`
sizes against the full screen rather than the work area.
