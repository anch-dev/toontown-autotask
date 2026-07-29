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

**Exact counts are NOT fully reliable at 800x600.**  The count digit is roughly
6x6 px, which is the same recognition noise floor the nametag level digits sit
at (see NAMETAG_YOLO.md).  On the one reference capture this reader gets 5 of 6
counts right; the "8" in THROW level 2 misreads as 0 at confidence 0.43, while
every correct read scores >= 0.48.  So :func:`read_cell_count` **abstains**
(returns None) below :data:`MIN_DIGIT_CONFIDENCE` rather than inventing a
number, and `GagStock.count` treats a missing cell as 0.

That abstention is safe for ONE cell: a low/zero count is exactly the case that
reads *well* (a single narrow glyph), so a misread high count degrades to
"unknown -> 0 -> looks low -> route to the gag shop", which wastes a trip but
never sends an under-gagged toon into a fight.

**It is NOT safe for a whole track, and that is not a hypothetical**
(2026-07-29).  :func:`read_cell_count` matches the badge against whole numbers
**0-9**, so a cell holding TEN of something abstains -- and ten level-1 gags is
an ordinary new toon.  Every level of both tracks then drops out, the bag reads
empty, and "empty looks low" drove that toon to a shop where a full pouch greys
out every cell, to buy nothing and come straight back.  So `GagStock` now
treats a track with *nothing* readable in it as UNKNOWN rather than as zero
(``GagStock.track_read`` / ``readable``); a genuinely empty cell prints a
legible ``0``, so silence across a whole track is evidence of a full pouch far
more often than an empty one.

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

What is still missing is HEADROOM, not correctness.  SQUIRT's "10" on that
capture reads 16 at 0.30 and is dropped, so a two-digit count is roughly a
coin flip.  Fixing that properly wants per-digit segmentation (the way
`indoor_ui._match_digits` reads the jellybean jar) rather than whole-number
matching, or a capture at a higher game resolution.  The sticky note's
"Total gags N / M" is NOT the way out: its glyphs are the same 6-7 px and dark
on yellow, and every threshold tried read it wrong at 0.12-0.22.

To improve exact counts, capture the gag page at a higher game resolution --
the geometry here is all fractional, so it scales, and the digits stop being
6 px.  Adding captures with 1, 2, 3, 4, 6 and 9 in a count badge would also let
the atlas be replaced with page-specific glyph templates.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from gag_stock import SQUIRT, THROW, GagStock

# Geometry is measured, so the reader is live.
CALIBRATED = True

# Reference frame the fractions below were measured in.
REF_W, REF_H = 800, 600

# The GAG tab is the 4th down (cupcake icon), confirmed against the tab strip
# in both gag-page captures. book_reset owns the strip geometry.
from book_reset import GAG_TAB_FRAC  # noqa: E402  (re-exported for callers)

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
BLUE_HUE = (95, 125)
BLUE_MIN_SAT = 90
UNLOCKED_MIN_BLUE = 0.35

# Count-digit mask thresholds and the abstention floor (see docstring).
DIGIT_MAX_SAT = 90
DIGIT_MIN_VAL = 150
MIN_DIGIT_CONFIDENCE = 0.46

# Distinct track-bar hues required before a frame counts as the gag page.
MIN_TRACK_BARS = 5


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


def is_cell_unlocked(frame: np.ndarray, row: int, level: int) -> bool:
    """True when the cell holds a gag (blue tile) rather than being locked."""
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
    return float(blue.mean()) >= UNLOCKED_MIN_BLUE


def read_cell_count(
    frame: np.ndarray, row: int, level: int
) -> tuple[Optional[int], float]:
    """(count, confidence) for one cell; (None, 0.0) when it abstains."""
    import cv2 as cv

    from laff_reader import _Atlas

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
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None, 0.0
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    # Upscale before matching: the glyph is ~6 px and the atlas normalises to 24.
    big = cv.resize(
        crop.astype(np.uint8),
        (crop.shape[1] * 8, crop.shape[0] * 8),
        interpolation=cv.INTER_NEAREST,
    ).astype(bool)
    # 0..99, not 0..9: a gag cell holds well over nine of the cheap levels, and
    # the old ceiling meant a "10" could only ever be abstained on or misread.
    value, score = _Atlas.get().match_number(big, 0, 99)
    if value is None or score < MIN_DIGIT_CONFIDENCE:
        return None, float(score or 0.0)
    return int(value), float(score)


def read_gag_stock_from_frame(frame: Any) -> Optional[GagStock]:
    """Parse a gag-page frame into a :class:`GagStock`.

    Split from the navigation half so it golden-tests against a still capture
    with no game, exactly like `combat_vision.analyze`.  Only the attack tracks
    are read -- they are all the sufficiency rule consults, and skipping the
    other five rows keeps the read cheap.
    """
    if frame is None:
        return None
    counts: dict[str, dict[int, int]] = {}
    scores: list[float] = []
    for track in (THROW, SQUIRT):
        row = TRACK_ROWS.index(track)
        levels: dict[int, int] = {}
        for level in range(1, GRID_LEVELS + 1):
            if not is_cell_unlocked(frame, row, level):
                continue
            value, score = read_cell_count(frame, row, level)
            if value is None:
                # Abstain rather than guess; absent reads count as 0, which
                # errs toward "restock" (see the module docstring).
                continue
            levels[level] = value
            scores.append(score)
        counts[track] = levels
    return GagStock(
        counts=counts, confidence=float(np.mean(scores)) if scores else 0.0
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
    from book_reset import BookResetActions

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
