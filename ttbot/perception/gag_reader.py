"""Read the toon's gag inventory off the Shticker book's gag page.

The vision counterpart to `gag_stock.py` (model + sufficiency rule).  Reuses
`book_reset`'s click/poll primitives to open the book and select the gag tab,
then reads the 7x7 track-by-level grid.

Calibration provenance
----------------------
Geometry measured from ``reference_ui/gag_page_schticker_book.png`` (TTR,
800x600).  The page is a 7-row x 7-column grid:

* rows are the tracks TOON-UP, TRAP, LURE, SOUND, THROW, SQUIRT, DROP, centred
  at y = 106 + 38.667*row (measured by segmenting the bars by HUE -- each track
  bar is a distinct colour);
* columns are levels 1..7, centred at x = 290 + 52*level, cell ~47x38 px;
* an **unlocked** cell is a blue rounded rect holding the gag icon; a locked /
  unavailable cell is the track bar's own darker colour;
* the **count** is a small white digit in the cell's bottom-right corner.

What is reliable, and what is not
---------------------------------
**Occupancy is reliable.**  Unlocked cells read 0.66-0.85 blue fraction against
essentially zero for locked cells -- a wide margin.

**Counts read exactly on every capture we have, since 2026-07-29** -- 16 of 16
across the four gag pages in ``reference_ui``, none wrong and none abstained.
Before that it was 11 of 16, and the reason was the mask, not the glyph size:
**the badge digit is pale BLUE on a blue tile, not white on blue.**  Value is
identical on both (220-250), so saturation carries the entire signal, and the
old ``sat < 90`` kept only the stroke cores -- the matcher was being handed a
thin, broken ring.  See :data:`DIGIT_MAX_SAT`.

That was the live failure of 2026-07-29: a brand-new toon with **0 gags in both
attack tracks** was let through the START gate.  THROW's zero scraped in at
0.49, SQUIRT's identical zero scored 0.37 and was dropped, SQUIRT therefore had
*nothing* readable in it, and the "an unread track is UNKNOWN, not empty" rule
below -- correctly, on its own terms -- declined to call it low.  One track
cannot be low on its own, so the bag read as sufficient and the toon went to
fight with an empty bag.

:func:`read_cell_count` still **abstains** (returns None) below
:data:`MIN_DIGIT_CONFIDENCE` rather than inventing a number, and `GagStock.count`
treats a missing cell as 0.  That is safe for ONE cell: a low/zero count is
exactly the case that reads *well* (a single narrow glyph), so a dropped high
count degrades to "unknown -> 0 -> looks low -> route to the gag shop", which
wastes a trip but never sends an under-gagged toon into a fight.

**It is NOT safe for a whole track**, and the rule that guards that stands
whatever the mask does.  :func:`read_cell_count` matched the badge against whole
numbers 0-9 until 2026-07-29, so a cell holding TEN abstained -- and ten level-1
gags is an ordinary new toon.  Every level of both tracks dropped out, the bag
read empty, and "empty looks low" drove that toon to a shop where a full pouch
greys out every cell, to buy nothing and come straight back.  So `GagStock`
treats a track with *nothing* readable in it as UNKNOWN rather than as zero
(``GagStock.track_read`` / ``readable``); a genuinely empty cell prints a
legible ``0``, so silence across a whole track is evidence of a full pouch far
more often than an empty one.  What the zero-gag toon added is that the same
rule can hide a genuinely spent bag when the silence is only *half* the bag --
so `preflight` now warns on ANY unread attack track (``GagStock.unread_tracks``)
rather than only on a bag that read nothing at all.  A warning, not a verdict:
the rule stays as it is, and the reader is where the fixing belongs.

**The badge box has exactly three pixels of slack, and they were all needed.**
``gag_page_10_gags.png`` put a number on it: the "1" of a "10" spans +9..+11
from the cell centre, so the old window starting at +11 clipped it off and left
a clean "0" -- read at 0.54, a *confident wrong answer* on a full pouch, which
is far worse than the abstention the design intended.  Moving the start to +8
reads the 10 and costs nothing: measured over both gag-page captures, every
count that read correctly before still does, and nothing new reads wrong.  It
cannot go further -- the gag icon's cream pixels pass the same
low-saturation/high-value mask, and at +4 the reference page's correct 5 and 0
become 46 and 48.

With the mask fixed both "10"s on that capture now read at 0.52-0.56, so the
two-digit case is no longer a coin flip.  Headroom is still the thing to watch:
the worst correct read of the sixteen is 0.50 against a floor of 0.46, and only
0, 4, 5, 6, 7, 8 and 10 have ever appeared in a badge.  Per-digit segmentation
(the way `indoor_ui._match_digits` reads the jellybean jar) rather than
whole-number matching is the real fix if it starts slipping.  The sticky note's
"Total gags N / M" is NOT the way out for the COUNTS -- see below; only its
right-hand number is readable, and that one is the pouch, not a track.

The sticky note: the POUCH is readable, the total carried is not
------------------------------------------------------------------
The note prints ``Total gags`` over ``N / M`` -- how many gags the toon is
carrying over how big its pouch is -- in the same 5x7 px glyphs, dark on
yellow.  Segmenting it is hopeless at that size (a "0" breaks into two arcs, a
"2" merges with the slash, and connected components disagree capture to
capture), and so is reading it as one whole string: correlating rendered
``"N / M"`` for every plausible pair gets the truth top on 2 of the 5 gag pages
on disk, with margins in the thousandths.

**What works is anchoring on the slash and asking only about the pouch.**
:func:`read_pouch_capacity` scores the rendered string ``"/ M"`` for each M in
:data:`POUCH_SIZES` with `combat_vision.GlyphReader` -- the game-font matcher
that already reads this exact sentence off the battle panel's sticky note --
and takes the argmax.  The slash is the anchor: it is the one glyph on the line
whose position is unambiguous, and including it forbids a candidate from
locking onto the LEFT number instead.  Over the five gag pages the truth wins
5 of 5 (20, 20, 25, 20, 25) at 0.756-0.899 with margins of 0.031-0.074, and it
stays 5 of 5 -- 0 accepted-and-wrong -- when the ROI is jittered +/-3 rows,
+/-4 columns and the ink height swept 6-9.

**The vocabulary is what makes it work, and it is closed on purpose.**  Sweep
every integer instead and ``21`` beats the truth on 3 of those 5, because a
"1" is a two-pixel bar that hides in the antialiasing anywhere it likes -- the
unrestricted read is measurably worse than useless.  Every pouch the game
grants is a multiple of five, the starter toon's is 20 and open-toontown's
``ToontownGlobals.MaxCarryLimit`` is 80, so :data:`POUCH_SIZES` is 20..80 by 5.

**The carried total N is deliberately NOT read.**  The mirror trick (score
``"M /"`` as a prefix) gets it wrong on 3 of the 5, and for a plain reason: a
prefix template happily matches the *tail* of a longer number, so "20 /" reads
as "0 /".  Nothing here needs it -- the pouch's free room would need it, and
the shop's own grey-out answers that question directly and better
(`indoor_ui_actions.buy`).  Adding it needs a bigger capture, not a cleverer
matcher.

To improve exact counts, capture the gag page at a higher game resolution --
the geometry here is all fractional, so it scales, and the digits stop being
6 px.  Adding captures with 1, 2, 3, 4, 6 and 9 in a count badge would also let
the atlas be replaced with page-specific glyph templates.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from ttbot.tasks.gag_stock import SQUIRT, THROW, GagStock

# Geometry is measured, so the reader is live.
CALIBRATED = True

# Reference frame the fractions below were measured in.
REF_W, REF_H = 800, 600

# The GAG tab is the 4th down (cupcake icon), confirmed against the tab strip
# in both gag-page captures. book_reset owns the strip geometry.
from ttbot.recovery.book_reset import GAG_TAB_FRAC  # noqa: E402  (re-exported for callers)

# Track rows, top to bottom, exactly as the page lists them.
TRACK_ROWS = ("TOON-UP", "TRAP", "LURE", "SOUND", THROW, SQUIRT, "DROP")

# Grid geometry as fractions of the frame (measured, see module docstring).
ROW0_Y_FRAC = 106.0 / REF_H
ROW_PITCH_FRAC = 38.667 / REF_H
COL0_X_FRAC = 290.0 / REF_W
COL_PITCH_FRAC = 52.0 / REF_W
CELL_W_FRAC = 47.0 / REF_W
CELL_H_FRAC = 38.0 / REF_H
GRID_LEVELS = 7

# The count badge, as an offset box from the cell centre (measured: the digit
# occupies in-cell x 36..43, y 22..30 of a 48x38 cell whose origin is
# centre-(24,19)). Kept tight so the gag ICON's own white pixels stay out.
# The count badge, as an offset box from the cell centre.  It starts at +8 and
# not +11 because a TWO-DIGIT count needs the room: measured on
# ``gag_page_10_gags.png``, the "1" of a "10" spans +9..+11, so the old window
# clipped it away and left a clean "0" that matched at 0.54 -- a CONFIDENT
# WRONG answer on a full pouch, which is worse than the abstention it was
# designed to give.  It cannot go much further left: the cupcake icon's cream
# pixels pass the same mask (at +4 the reference page's correct 5 and 0 become
# 46 and 48).
BADGE_X0_FRAC, BADGE_X1_FRAC = 8.0 / REF_W, 20.0 / REF_W
BADGE_Y0_FRAC, BADGE_Y1_FRAC = 2.0 / REF_H, 13.0 / REF_H

# An unlocked cell is blue; hue band and the fraction that must match.
# How far a cell's tile hue must sit from its OWN ROW's bar hue before it
# counts as a tile rather than as painted-over bar. `indoor_ui.BAR_HUE_TOLERANCE`
# is the same constant for the same reason; see :func:`is_cell_unlocked`.
BAR_HUE_TOLERANCE = 8

BLUE_HUE = (95, 125)
BLUE_MIN_SAT = 90
UNLOCKED_MIN_BLUE = 0.35

# Count-digit mask thresholds and the abstention floor (see docstring).
#
# The badge digit is PALE BLUE on the cell's blue tile, not white on blue: value
# separates nothing at all (glyph 220-250, tile 220-250) and saturation is the
# whole signal -- tile 190-250, glyph core 40-60, with a wide anti-aliased skirt
# between.  At the old 90 the mask kept only the core and handed the matcher a
# thin, broken ring, which is why five of the sixteen known counts across the
# four gag-page captures came back wrong or abstained.  Measured 2026-07-29:
# every threshold in 100..135 reads all sixteen correctly; 110 sits mid-band
# with the worst correct read at 0.50, comfortably clear of the floor below.
DIGIT_MAX_SAT = 110
DIGIT_MIN_VAL = 150
MIN_DIGIT_CONFIDENCE = 0.46

# A near-tie is no opinion (FM-50, 2026-08-03) -- laff_reader's MIN_MARGIN and
# indoor_visit.match_interior's runner-up rule, applied here.  At badge size a
# digit is a ~6x8 ring and the rendered "0", "6" and "9" differ by a pixel or
# two, so the IoU argmax can flip on rasterisation phase alone: the two
# IDENTICAL on-screen zeros of gag_page_level3_no_gags.png sit in badge
# windows one row-pitch apart, whose sub-pixel phase gave them different
# anti-aliased skirts, and one scored 6:0.650 over 9:0.643 over 0:0.634 (a
# CONFIDENT wrong 6 -- which is not "low", so a 0/25 toon passed the START
# gate) while the other scored 0:0.594 over 9:0.584 (right, by luck).
# Measured over all 28 known glyphs on the six captures: every CORRECT read
# wins by >= 0.042, the wrong "6" by 0.007 and the lucky "0" by 0.010 -- a
# 4x gap.  0.025 sits mid-gap.  An abstained deciding cell is the loud
# degradation FM-35 built (`GagStock.unread_tracks`, preflight warns), where
# a wrong count is silent everywhere.
MIN_DIGIT_MARGIN = 0.025

# A glyph is at least this many pixels (the smallest real one, a "1", is 10-11)
# and a badge carries at most this many of them.
MIN_GLYPH_PIXELS = 4
MAX_BADGE_DIGITS = 2

# A glyph narrower than this fraction of its own height can only be a "1".
# Measured over 22 glyphs on the five gag-page captures, covering 0, 1, 4, 5, 6,
# 7 and 8: every "1" is 0.25-0.38 wide-over-tall, every other digit 0.62-0.88.
# No overlap and a 1.6x gap, which is a far better separation than the template
# IoU manages on a bare vertical bar -- see :data:`MIN_BAR_CONFIDENCE`.
NARROW_GLYPH_ASPECT = 0.5

# The IoU floor for a glyph the aspect rule has already identified.  It is a
# sanity check, not a discrimination, so it is lower than the general floor: a
# featureless bar scores 0.44-0.52 against the rendered "1" and there is
# nothing else it could be.  0.30 still rejects a blob that is not a glyph.
MIN_BAR_CONFIDENCE = 0.30

# Distinct track-bar hues required before a frame counts as the gag page.
MIN_TRACK_BARS = 5

# The sticky note's "N / M" line (the row under the "Total gags" caption), as
# fractions of the frame.  Generous by a couple of pixels either way: the match
# searches for its own template inside the band, so slack costs nothing and a
# tight box that clips a glyph costs the read.  See the module docstring.
POUCH_ROI_FRAC = (398.0 / REF_W, 446.0 / REF_H, 462.0 / REF_W, 459.0 / REF_H)

# The ink height handed to the matcher.  It sweeps +/- 2 around this by itself,
# so this is the middle of the band rather than a measurement to defend.
POUCH_INK_HEIGHT = 7

# Every pouch the game grants is a multiple of five; the starter toon's is 20
# and open-toontown's ``ToontownGlobals.MaxCarryLimit`` is 80.  The closed
# vocabulary is not a convenience -- an unrestricted integer sweep reads "21"
# over the truth on 3 of the 5 gag pages on disk (module docstring).
POUCH_SIZES = tuple(range(20, 81, 5))

# Accept floors for that read.  Every correct read over the five captures --
# and over an ROI jitter of +/-3 rows, +/-4 columns and ink heights 6-9 --
# scores at least 0.756 and beats its runner-up by at least 0.031.  A tie is
# no opinion, the same rule `laff_reader` and `indoor_visit.match_interior`
# apply: the pouch is worth having and never worth guessing.
MIN_POUCH_CONFIDENCE = 0.70
MIN_POUCH_MARGIN = 0.025


def is_gag_page(frame: Any) -> bool:
    """True when the book is open on the gag page.

    Keys on the seven track bars: each is a wide, strongly saturated band of a
    DISTINCT hue at a known row centre.  Requiring at least
    :data:`MIN_TRACK_BARS` distinct hues is robust against the map page (a
    picture, no banded rows) and against a half-drawn page turn.
    """
    import cv2 as cv

    if frame is None or getattr(frame, "size", 0) == 0:
        return False
    h, w = frame.shape[:2]
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    hues = []
    for row in range(len(TRACK_ROWS)):
        cy = int(round((ROW0_Y_FRAC + ROW_PITCH_FRAC * row) * h))
        if not 0 <= cy < h:
            continue
        # Sample the bar's label area, left of the gag cells.
        band = hsv[max(0, cy - 6):cy + 6, int(0.27 * w):int(0.33 * w)]
        if band.size == 0:
            continue
        if np.median(band[:, :, 1]) > 70 and np.median(band[:, :, 2]) > 70:
            hues.append(float(np.median(band[:, :, 0])))
    distinct = []
    for hue in hues:
        if all(abs(hue - seen) > 8 for seen in distinct):
            distinct.append(hue)
    return len(distinct) >= MIN_TRACK_BARS


def _cell_centre(frame_w: int, frame_h: int, row: int, level: int) -> tuple[int, int]:
    cx = (COL0_X_FRAC + COL_PITCH_FRAC * (level - 1)) * frame_w
    cy = (ROW0_Y_FRAC + ROW_PITCH_FRAC * row) * frame_h
    return int(round(cx)), int(round(cy))


def _bar_hue(frame: np.ndarray, row: int) -> Optional[float]:
    """The hue of one track's own bar, sampled left of the gag cells."""
    import cv2 as cv

    h, w = frame.shape[:2]
    cy = int(round((ROW0_Y_FRAC + ROW_PITCH_FRAC * row) * h))
    if not 0 <= cy < h:
        return None
    band = cv.cvtColor(frame[max(0, cy - 6):cy + 6,
                             int(0.27 * w):int(0.33 * w)], cv.COLOR_BGR2HSV)
    if band.size == 0 or np.median(band[:, :, 1]) <= 70:
        return None
    return float(np.median(band[:, :, 0]))


def _hue_gap(a: float, b: float) -> float:
    """Distance between two OpenCV hues (0..179), the short way round."""
    gap = abs(a - b) % 180.0
    return min(gap, 180.0 - gap)


def is_cell_unlocked(frame: np.ndarray, row: int, level: int) -> bool:
    """True when the cell holds a gag (blue tile) rather than being locked.

    **A LOCKED CELL IS NOT "NOT BLUE".**  It is painted in its own track bar's
    colour, and SOUND's bar IS blue -- so the fixed blue band this used to be
    read all seven locked SOUND cells as stocked.  That was a latent bug for as
    long as only THROW and SQUIRT were read (`indoor_ui` had already learned
    the lesson and carried the fix; this module's docstring recorded it and
    nothing tripped it).  Reading every track for the restock policy trips it
    immediately: every gag page on disk came back with SOUND 1-7 "unlocked".

    So the tile is compared against its OWN ROW's bar hue, exactly as
    `indoor_ui._cell_unlocked` does it.  Both halves are needed: the blue test
    alone passes a locked SOUND cell, and the hue-gap test alone passes any
    row whose bar is not blue at all.
    """
    import cv2 as cv

    h, w = frame.shape[:2]
    cx, cy = _cell_centre(w, h, row, level)
    half_w = int(CELL_W_FRAC * w / 2)
    half_h = int(CELL_H_FRAC * h / 2)
    y0, y1 = max(0, cy - half_h), min(h, cy + half_h)
    x0, x1 = max(0, cx - half_w), min(w, cx + half_w)
    if y1 <= y0 or x1 <= x0:
        return False
    hsv = cv.cvtColor(frame[y0:y1, x0:x1], cv.COLOR_BGR2HSV)
    blue = (
        (hsv[:, :, 0] > BLUE_HUE[0])
        & (hsv[:, :, 0] < BLUE_HUE[1])
        & (hsv[:, :, 1] > BLUE_MIN_SAT)
    )
    if float(blue.mean()) < UNLOCKED_MIN_BLUE:
        return False
    bar = _bar_hue(frame, row)
    if bar is None:
        return True
    tile = float(np.median(hsv[:, :, 0][blue]))
    return _hue_gap(tile, bar) > BAR_HUE_TOLERANCE


def _glyph_columns(mask: np.ndarray) -> list[np.ndarray]:
    """Split a badge mask into one bounding-box crop per DIGIT, left to right.

    Connected components, then a merge of any two whose x-ranges overlap: at
    this size a glyph can break into pieces (the "5" on both developed-toon
    captures loses its top bar), and those pieces stack VERTICALLY, whereas two
    digits never share a column.  So x-overlap is the join rule and it needs no
    threshold tuning.
    """
    import cv2 as cv

    count, labels, stats, _ = cv.connectedComponentsWithStats(
        mask.astype(np.uint8), 8
    )
    boxes = []
    for i in range(1, count):
        if stats[i, cv.CC_STAT_AREA] < MIN_GLYPH_PIXELS:
            continue  # speckle, or the icon's anti-aliased fringe
        left = int(stats[i, cv.CC_STAT_LEFT])
        boxes.append((left, left + int(stats[i, cv.CC_STAT_WIDTH]),
                      labels == i))
    boxes.sort(key=lambda b: b[0])

    merged: list[list] = []
    for left, right, blob in boxes:
        if merged:
            prev = merged[-1]
            overlap = min(right, prev[1]) - max(left, prev[0])
            if overlap > 0.5 * min(right - left, prev[1] - prev[0]):
                prev[0] = min(prev[0], left)
                prev[1] = max(prev[1], right)
                prev[2] = prev[2] | blob
                continue
        merged.append([left, right, blob])

    crops = []
    for _left, _right, blob in merged:
        ys, xs = np.nonzero(blob)
        crops.append(blob[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    return crops


def read_cell_count(
    frame: np.ndarray, row: int, level: int
) -> tuple[Optional[int], float]:
    """(count, confidence) for one cell; (None, 0.0) when it abstains.

    Read one DIGIT at a time (`_Atlas.match_digit`, shape-normalised IoU)
    rather than correlating the whole badge against rendered whole numbers.
    Whole-number correlation is what `laff_reader` does, and it is wrong for
    this badge: the count is 1-2 glyphs of ~6 px, so the strip's aspect ratio
    carries most of the signal, and a lone **"1"** -- a 3x8 bar -- correlates at
    0.35-0.37 against every candidate.  That is under the floor, so a toon who
    had just unlocked level 2 and held one of it lost the cell entirely, and
    with it (before `GagStock.unlocked` existed) the whole level.  Per digit the
    same "1" scores 0.52.

    Measured over all sixteen known counts on the four gag-page captures:
    16/16 correct, worst digit 0.51 against a floor of 0.46.  Whole-number
    matching managed 16/16 too, but only after the mask fix and with the "1"
    case unrepresented in any capture -- it was luck, not headroom.
    """
    import cv2 as cv

    from ttbot.perception.laff_reader import _Atlas

    h, w = frame.shape[:2]
    cx, cy = _cell_centre(w, h, row, level)
    x0 = cx + int(BADGE_X0_FRAC * w)
    x1 = cx + int(BADGE_X1_FRAC * w)
    y0 = cy + int(BADGE_Y0_FRAC * h)
    y1 = cy + int(BADGE_Y1_FRAC * h)
    if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
        return None, 0.0
    hsv = cv.cvtColor(frame[y0:y1, x0:x1], cv.COLOR_BGR2HSV)
    mask = (hsv[:, :, 1] < DIGIT_MAX_SAT) & (hsv[:, :, 2] > DIGIT_MIN_VAL)

    glyphs = _glyph_columns(mask)
    if not glyphs or len(glyphs) > MAX_BADGE_DIGITS:
        # More than two columns is not a bigger number -- a pouch never holds
        # a hundred of one gag -- it is the icon bleeding into the window.
        return None, 0.0

    atlas = _Atlas.get()
    digits, worst = [], 1.0
    for glyph in glyphs:
        gh, gw = glyph.shape
        bar = gw <= NARROW_GLYPH_ASPECT * gh
        if bar:
            # A bare vertical bar is a "1" and cannot be anything else on this
            # page, so the aspect rule decides and the template only
            # corroborates. Asking IoU to DISCRIMINATE it is what stranded a
            # toon at "S2:?": two identical level-2 "1"s scored 0.51 and 0.44
            # against a 0.46 floor, which is the matcher having no opinion,
            # not the digit being unclear.  No margin test either -- the
            # alphabet was narrowed to one before the matcher was asked.
            char, score = atlas.match_digit(glyph, "1")
            margin = None
            floor = MIN_BAR_CONFIDENCE
        else:
            char, score = atlas.match_digit(glyph)
            # The runner-up, for the margin rule (FM-50): score every other
            # candidate rather than growing _Atlas a second return value --
            # ten IoUs over an 8x6 mask cost nothing.
            runner_up = max(
                (atlas.match_digit(glyph, ch)[1]
                 for ch in "0123456789" if ch != char),
                default=0.0,
            )
            margin = float(score) - float(runner_up)
            floor = MIN_DIGIT_CONFIDENCE
        if char is None or score < floor or (
            margin is not None and margin < MIN_DIGIT_MARGIN
        ):
            # The confidence of a multi-digit read is its WEAKEST digit -- "10"
            # read as a confident 1 and a coin-flip 0 is not a confident 10 --
            # but each glyph is judged against the floor for ITS matcher.
            # A near-tie abstains the same way (FM-50): at this size "0", "6"
            # and "9" are the same ring give or take a pixel, and an argmax
            # that wins by hundredths is rasterisation phase, not evidence.
            return None, min(worst, float(score or 0.0))
        digits.append(char)
        worst = min(worst, float(score))
    return int("".join(digits)), worst


def read_pouch_capacity(frame: Any) -> Optional[int]:
    """How many gags the toon's pouch holds, off the page's sticky note.

    ``None`` whenever the line does not read cleanly -- which is most of what
    this function is for.  A wrong pouch is worse than no pouch: it is the
    ceiling `indoor_ui_actions.restock_order` trims its order against, so
    reading it small would quietly stop the bot filling up.

    See the module docstring for why it is the RIGHT-hand number only, why the
    candidate list is closed, and what was measured.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    # Imported here rather than at module scope: this reader is on the INIT
    # path, `combat_vision` is a 1 700-line module, and the glyph renders it
    # memoises on first use are not something a book survey should pay for
    # unless it gets this far.
    from ttbot.combat.combat_vision import _blackness

    h, w = frame.shape[:2]
    x0, y0, x1, y1 = (int(round(f * (w if i % 2 == 0 else h)))
                      for i, f in enumerate(POUCH_ROI_FRAC))
    if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
        return None
    band = _blackness(frame[y0:y1, x0:x1])
    reader = _pouch_reader()
    scored = sorted(
        ((reader.match_word(band, f"/ {size}", bright_ink=True,
                            ink_height=POUCH_INK_HEIGHT)[0], size)
         for size in POUCH_SIZES),
        reverse=True,
    )
    if not scored:
        return None
    best, size = scored[0]
    margin = best - scored[1][0] if len(scored) > 1 else 1.0
    if best < MIN_POUCH_CONFIDENCE or margin < MIN_POUCH_MARGIN:
        return None
    return int(size)


_POUCH_READER: Any = None


def _pouch_reader() -> Any:
    """One `GlyphReader`, because its glyph renders are memoised on it."""
    global _POUCH_READER
    if _POUCH_READER is None:
        from ttbot.combat.combat_vision import GlyphReader

        _POUCH_READER = GlyphReader()
    return _POUCH_READER


def read_gag_stock_from_frame(frame: Any) -> Optional[GagStock]:
    """Parse a gag-page frame into a :class:`GagStock`.

    Split from the navigation half so it golden-tests against a still capture
    with no game, exactly like `combat_vision.analyze`.

    **All seven tracks are read** (2026-08-07).  Only the two attack tracks
    used to be, on the grounds that they are all the sufficiency rule consults
    -- true, and it stopped being the only consumer: the restock policy fills
    the pouch from every track the toon has unlocked, so a SOUND row nobody
    read is a SOUND row nobody buys.  It also makes ``GagStock.total`` the real
    carried total rather than a lower bound, which is what ``pouch_full`` wants.
    The extra five rows cost about 2 ms on a read that happens once per book
    trip; ``scores`` still averages only what parsed.
    """
    if frame is None:
        return None
    counts: dict[str, dict[int, int]] = {}
    unlocked: dict[str, tuple] = {}
    scores: list[float] = []
    for row, track in enumerate(TRACK_ROWS):
        levels: dict[int, int] = {}
        open_levels: list[int] = []
        for level in range(1, GRID_LEVELS + 1):
            if not is_cell_unlocked(frame, row, level):
                continue
            # Occupancy is recorded whatever the badge does. It is a
            # blue-fraction test with a 0.66-0.85 vs ~0 margin, where the badge
            # is a 6 px glyph -- so which levels the toon HAS is settled here
            # and never inferred from which counts happened to parse.
            # `GagStock.top_unlocked_level` is the consumer, and inferring it
            # from `counts` is what hid a freshly unlocked level 2 holding one
            # gag (2026-07-29).
            open_levels.append(level)
            value, score = read_cell_count(frame, row, level)
            if value is None:
                # Abstain rather than guess. An absent count reads as 0 through
                # `GagStock.count`, but the cell the RULE turns on is checked
                # with `level_read` and abstains properly.
                continue
            levels[level] = value
            scores.append(score)
        counts[track] = levels
        unlocked[track] = tuple(open_levels)
    return GagStock(
        counts=counts,
        unlocked=unlocked,
        confidence=float(np.mean(scores)) if scores else 0.0,
        pouch=read_pouch_capacity(frame),
    )


def read_gag_stock(
    *,
    capture_fn: Optional[Callable[[], Any]] = None,
    frame_size: Optional[tuple] = None,
    offset: tuple = (0, 0),
    dry_run: bool = False,
    frame: Any = None,
) -> Optional[GagStock]:
    """Open the book's gag page and read stock (or parse a supplied frame)."""
    if not CALIBRATED:
        return None
    page = frame if frame is not None else _open_gag_page(
        capture_fn, frame_size, offset, dry_run
    )
    if page is None:
        return None
    return read_gag_stock_from_frame(page)


def _open_gag_page(capture_fn, frame_size, offset, dry_run):
    """Book -> GAG tab -> capture the page -> close the book.

    The predicate is :func:`is_gag_page`, NOT merely "the book is open": the
    book remembers its last page, and a predicate that only checks openness
    would let ``_click_until`` return without ever clicking the tab (the exact
    failure that broke the map page -- see book_reset.BUTTON_BAND_FRAC).
    """
    from ttbot.recovery.book_reset import BookResetActions

    actions = BookResetActions(
        capture_fn=capture_fn,
        frame_size=frame_size,
        offset=offset,
        dry_run=dry_run,
    )
    if not actions.open_book():
        return None
    if not actions._click_until(GAG_TAB_FRAC, "goto gag page", is_gag_page):
        actions.close_book()
        return None
    page = capture_fn()
    actions.close_book()
    return page
