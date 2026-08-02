"""Shticker-book primitive: universal reset AND location sensor.

One robust flow, read off the screen and driven by synthetic clicks (no
memory reading): open the Shticker book -> go to its MAP page -> then either
(a) READ the current location ("You are in: <playground> / <street>") or
(b) click "Back to Playground" and confirm the zone teleport happened.

This is the terminal escalation for every recovery failure ("return to
playground") and a ground-truth location sensor for lost-position recovery.

Design mirrors :mod:`combat_actions`: pure geometry + a thin, dependency
injected click layer with a ``dry_run`` mode, so everything is exercisable
offline.  Nothing heavy is imported at module load -- the location text's
template matcher (cv2 + task_reader), its PaddleOCR fallback and pyautogui
(for real clicks) are all lazy, so importing this module never pulls
paddle/torch/cv2 into the process.  The location is template-matched first
(closed vocabulary, milliseconds); PaddleOCR only runs for whatever the
templates refuse.

Calibration provenance (both 800x600 Toontown Realms captures, which the
user confirms are pixel-identical to TTR -- see BOOK_RESET.md):

  * ``reference_ui/return_to_pg/ttr-screenshot-Fri-Jul-24-...png`` -- the
    open book on the MAP page.  Source of every open-book / map-page anchor:
    the green book border, the map page-tab (3rd from the top, selected),
    the "Go Home" / "Back to Playground" yellow buttons, and the
    "You are in:" location text box.
  * ``reference_ui/return_to_pg/ttr-screenshot-Thu-Jul-16-...png`` -- a
    STREET scene (Pet Shop) with the F1 coordinate bubble open and the book
    CLOSED.  A negative golden (book not open) and the source of the
    closed-book toggle icon in the bottom-right corner.
  * ``reference_ui/return_to_pg/battle_wait_options_in_corner.png`` -- a
    street battle FORMING around the toon (recorded live 2026-07-31,
    ``recordings/20260731-183120``).  The book icon is gone and the Options
    phone has slid down into its corner slot; source of
    ``options_phone_icon.png``, the template behind ``detect_options_icon``.

All geometry is stored as FRACTIONS of the frame so other window sizes scale
automatically.  Colour gates are written to be channel-order independent
(they only ever compare the green channel against the max/min of the other
two), so a frame may be RGB or the pipeline's raw BGR -- both work.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np

from mission_contracts import BaseStateHandler, HandlerResult, TickSnapshot
import task_vocab as vocab

# ---------------------------------------------------------------------------
# Geometry -- fractions of the frame (calibrated on the 800x600 captures).
# ---------------------------------------------------------------------------

# Page-tab column on the right edge of the book.  Eleven tabs run top-to-bottom
# at a ~25.5 px pitch starting at y=73, measured on the 800x600 captures:
#   1 box   2 globe   3 MAP   4 GAGS (cupcake)   5 TASKS   6 film
#   7 gear  8 fish    9 building  10 barrel  11 kite
# The MAP index is confirmed by reference_ui/return_to_pg/map_button_highlighted.png,
# which caught the hover tooltip reading "Map" pinned to the 3rd tab.
_TAB_X_FRAC = 682 / 800
_TAB_Y0, _TAB_PITCH = 73.0, 25.5


def _tab_frac(index: int) -> tuple[float, float]:
    """Centre of the 1-based page tab ``index`` as (x, y) fractions."""
    return (_TAB_X_FRAC, (_TAB_Y0 + _TAB_PITCH * (index - 1)) / 600)


MAP_TAB_FRAC = _tab_frac(3)                    # (0.8525, 0.2050)
GAG_TAB_FRAC = _tab_frac(4)                    # cupcake icon
TASKS_TAB_FRAC = _tab_frac(5)                  # (the bot reads tasks via End)
# The two yellow buttons at the bottom-right of the map page (centres).
GO_HOME_FRAC = (443 / 800, 459 / 600)          # (0.5538, 0.7650)
BACK_TO_PLAYGROUND_FRAC = (560 / 800, 459 / 600)   # (0.7000, 0.7650)
# The closed/open book toggle icon in the bottom-right CORNER of the screen.
# Same corner opens the book (closed -> green "?" book icon) and closes it
# (open -> open-book icon); clicking it toggles.
BOOK_TOGGLE_FRAC = (762 / 800, 560 / 600)      # (0.9525, 0.9333)

# The Options phone in the book's corner slot.  The toon's phone is ALWAYS on
# screen, hanging in the icon column down the right edge, and its height
# depends on what else is stacked there (street y~0.65, playground/mid-battle
# y~0.75).  Whenever the game will not serve the Shticker book -- a battle
# forming around the toon, the reward screen, an NPC conversation, a door
# transition -- the BOOK icon is hidden and the phone slides DOWN into the
# book's slot, which is exactly where BOOK_TOGGLE_FRAC clicks.  That click
# opens the Settings panel instead of the book (observed live 2026-07-31: a
# watchdog-fired reset during a forming street battle clicked the phone and
# parked the run on the Gameplay settings page -- FM-43).  So before clicking
# the corner, the phone is template-matched inside this tight window around
# the click point; the phone at any of its NORMAL (book-visible) heights sits
# wholly above it and cannot match.
OPTIONS_ICON_ROI_FRAC = (0.90, 0.86, 1.0, 1.0)          # (x0, y0, x1, y1)
# Measured over recordings 20260731-183120 / 20260729-143306 / 20260727-020833
# (~16 000 frames): phone-in-corner scores 0.96-1.00 on street and battle
# frames (down to 0.57-0.76 only through door-transition fades and indoor
# lighting); the highest NO-phone frame anywhere is the playground's green
# "?" book at 0.53, and every open-book corner sits at or below 0.40.
OPTIONS_ICON_MATCH_THRESHOLD = 0.65
_OPTIONS_ICON_TEMPLATE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "reference_ui", "return_to_pg", "options_phone_icon.png")
# Template geometry provenance: 800x600.  Scaled by frame_width/800 elsewhere.
_OPTIONS_ICON_TEMPLATE_WIDTH = 800

# "You are in:" location text box (x, y, w, h) as fractions.
LOCATION_ROI_FRAC = (158 / 800, 442 / 600, 240 / 800, 36 / 600)

# Vertical book-border sample strips (x0, y0, x1, y1) fractions -- both the
# left and right green frame rails.  Both must be green for "book open".
LEFT_BORDER_FRAC = (95 / 800, 80 / 600, 120 / 800, 470 / 600)
RIGHT_BORDER_FRAC = (690 / 800, 80 / 600, 715 / 800, 470 / 600)
# Bottom button band, wide enough to catch EITHER button layout.
#
# The map page shows two buttons on a street ("Go Home" + "Back to Playground")
# but only ONE in the playground ("Go Home") -- you cannot go back to where you
# already are. Measured yellow fractions in this band:
#
#     map (street) 0.571 | map (playground) 0.200 | GAG page 0.313 | street 0.000
#
# Note the ordering: the gag page's yellow STICKY NOTE (x 382..478, y 372..476)
# outscores a legitimate in-playground map page. So yellow alone cannot identify
# the map page in either direction -- narrowing the band to the
# Back-to-Playground button rejects the gag page but also rejects every
# in-playground map page, and widening it accepts both. The page test therefore
# needs a SECOND, independent signal: see LOCATION_TEXT_THRESHOLD.
BUTTON_BAND_FRAC = (405 / 800, 445 / 600, 640 / 800, 475 / 600)
# The NARROW band over the "Back to Playground" button alone -- the one thing
# the wide band deliberately cannot answer: is that button DRAWN?  It is not,
# in the playground, and clicking where it would be does nothing at all (the
# whole "reset while already in the playground" failure).  Measured yellow:
#
#     map (street) 0.575 | map (playground) 0.000 | GAG page 0.056 | street 0.000
#
# This band is NOT a page test -- it is asked only after the map page is
# already confirmed -- so the gag page's 0.056 is incidental; the live
# separation is 0.575 vs exactly 0.
BACK_BUTTON_BAND_FRAC = (500 / 800, 445 / 600, 640 / 800, 475 / 600)

# Detection thresholds (see BOOK_RESET.md for the measured separation:
# border-green min(L,R) MAP 0.068 vs STREET 0.005; button-yellow MAP 0.57
# vs GAG PAGE 0.05 vs STREET 0.00).
BORDER_OPEN_THRESHOLD = 0.03
# Any yellow button present at all (0.10 clears the one-button in-playground
# map page at 0.200 and rejects a page with no buttons at 0.000).
BUTTON_YELLOW_THRESHOLD = 0.10
# The Back-to-Playground button specifically: 0.20 sits between the street map
# page's 0.575 and the in-playground map page's 0.000.
BACK_BUTTON_YELLOW_THRESHOLD = 0.20
# Black text in the "You are in:" box. THIS is what actually identifies the map
# page -- it is the only page that states your location, which is precisely
# what the reset reads it for. Ink = ALL THREE channels dark (same trick as the
# black-screen detector), which keeps the gate channel-order independent and
# rejects the merely-cream sticky note. Measured ink fraction:
#     map (street) 0.120 | map (playground) 0.120 | GAG page 0.0014
# ~87x separation; 0.05 sits ~36x above the gag page and ~2.4x below the maps.
LOCATION_TEXT_THRESHOLD = 0.05
# A pixel is ink only when every channel is at or below this level.
LOCATION_INK_LEVEL = 100
# Black/zone-transition detection (same trick navigate_mission uses: the
# teleport blanks the screen while the destination playground loads).
BLACK_LEVEL = 12
BLACK_FRACTION_THRESHOLD = 0.85

# Page identifiers.
PAGE_NONE = "none"      # book is closed
PAGE_MAP = "map"        # book open on the map page
PAGE_OTHER = "other"    # book open on some other page (no reference capture)

# Playground display name (as the "You are in:" box reads it, task_vocab
# closed vocabulary) -> graphs.json graph key.  Only Toontown Central is
# graphed today; every other playground stays absent (an ungraphed reset
# destination parks the bot in IDLE, it does not fail -- see FM-10).
PLAYGROUND_GRAPHS = {"Toontown Central": "ttc"}

# The word the book prints on line 2 when the toon is in the playground hub
# rather than on one of its streets.
PLAYGROUND_WORD = "Playground"


# ---------------------------------------------------------------------------
# Colour gates (channel-order independent: green is channel 1 either way).
# ---------------------------------------------------------------------------

def _channels(frame: np.ndarray):
    a = frame.astype(np.int16)
    c0, g, c2 = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    outer_max = np.maximum(c0, c2)
    outer_min = np.minimum(c0, c2)
    return g, outer_max, outer_min


def _book_green_mask(frame: np.ndarray) -> np.ndarray:
    """The book's desaturated sage-green frame rail (~(134,164,130))."""
    g, omax, omin = _channels(frame)
    return ((g >= 140) & (g <= 190) & (omin >= 105) & (omax <= 165)
            & (g - omax >= 4))


def _button_yellow_mask(frame: np.ndarray) -> np.ndarray:
    """Bright button yellow: green high, one outer channel high (red), the
    other low (blue) -- true for yellow regardless of RGB/BGR order."""
    g, omax, omin = _channels(frame)
    return (g > 160) & (omax > 190) & (omin < 110)


def _crop_frac(frame: np.ndarray, frac) -> np.ndarray:
    """Crop a rail region given as (x0, y0, x1, y1) fractions."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = frac
    return frame[round(y0 * h):round(y1 * h), round(x0 * w):round(x1 * w)]


def _roi_xywh(frame: np.ndarray, frac) -> np.ndarray:
    h, w = frame.shape[:2]
    x0, y0, fw, fh = frac
    x, y = round(x0 * w), round(y0 * h)
    return frame[y:y + round(fh * h), x:x + round(fw * w)]


# ---------------------------------------------------------------------------
# State + location dataclasses
# ---------------------------------------------------------------------------

@dataclass
class BookState:
    """What the Shticker book is doing this frame."""

    is_open: bool
    page: str                 # PAGE_NONE / PAGE_MAP / PAGE_OTHER
    border_score: float       # min(left, right) green rail fraction
    button_score: float       # yellow fraction in the button band
    location_score: float = 0.0   # dark-text fraction in the "You are in:" box
    back_button_score: float = 0.0  # yellow over the Back-to-Playground button

    @property
    def is_map(self) -> bool:
        return self.page == PAGE_MAP

    @property
    def has_back_to_playground(self) -> bool:
        """Is the "Back to Playground" button actually DRAWN on this page?

        False in the playground, where the map page draws only "Go Home" --
        there is nowhere to go back to.  Deliberately not gated on
        :attr:`is_map`: the button's own pixels are the evidence, and the
        callers only ask after the map page is already confirmed.
        """
        return self.back_button_score >= BACK_BUTTON_YELLOW_THRESHOLD


@dataclass
class LocationReading:
    """Parsed "You are in:" text, snapped onto the closed vocabulary."""

    playground: Optional[str]
    street: Optional[str]
    raw_text: str = ""
    confidence: float = 0.0
    # True when the book's second line literally reads "Playground" -- i.e. the
    # toon is in the playground hub itself, not on one of its streets. Without
    # this the two cases are indistinguishable downstream: both leave ``street``
    # None (the word "Playground" snaps onto no street vocabulary), so the
    # dashboard could only ever say "Toontown Central" and never say WHERE in
    # Toontown Central.
    in_playground: bool = False

    @property
    def resolved(self) -> bool:
        return self.playground is not None

    @property
    def where(self) -> Optional[str]:
        """'Toontown Central / Playground' or '... / Loopy Lane'."""
        if self.playground is None:
            return None
        if self.street:
            return f"{self.playground} / {self.street}"
        if self.in_playground:
            return f"{self.playground} / {PLAYGROUND_WORD}"
        return self.playground


@dataclass
class BookResetResult:
    """Outcome of a full return-to-playground reset."""

    success: bool
    teleport_initiated: bool
    book_opened: bool
    location: Optional[LocationReading] = None
    detail: str = ""


# ---------------------------------------------------------------------------
# Detectors (pure, frame-in)
# ---------------------------------------------------------------------------

def _location_text_score(frame: np.ndarray) -> float:
    """Black-ink fraction inside the "You are in:" box.

    Ink means EVERY channel is dark, not "the average is dark": a luminance
    grey would weight R and B differently and so depend on channel order, and
    a channel mean rates the cream sticky note nearly as inky as real text
    (0.089 vs 0.130 -- unusably close). Requiring all three channels dark
    separates them ~87x (0.0014 vs 0.120).
    """
    roi = _roi_xywh(frame, LOCATION_ROI_FRAC)
    if roi.size == 0:
        return 0.0
    return float(
        np.all(roi.astype(np.int16) <= LOCATION_INK_LEVEL, axis=-1).mean()
    )


def detect_book_state(frame: Optional[np.ndarray]) -> BookState:
    """Is the book open, and on which page?

    Open-ness anchors on the green book frame rails (both must be green).

    The MAP page needs TWO independent signals, because neither suffices:

      * a yellow button in the bottom band -- but the gag page's sticky note
        is yellow too, and outscores an in-playground map page (which has only
        the "Go Home" button, no "Back to Playground"); and
      * dark text in the "You are in:" box -- the map page is the only page
        that states your location.

    Requiring both accepts the map page whether the toon is on a street or in
    the playground, and rejects the gag page.  Robust to channel order.
    """
    if frame is None or frame.size == 0:
        return BookState(False, PAGE_NONE, 0.0, 0.0, 0.0)
    left = _book_green_mask(_crop_frac(frame, LEFT_BORDER_FRAC)).mean()
    right = _book_green_mask(_crop_frac(frame, RIGHT_BORDER_FRAC)).mean()
    border_score = float(min(left, right))
    is_open = border_score >= BORDER_OPEN_THRESHOLD
    if not is_open:
        return BookState(False, PAGE_NONE, border_score, 0.0, 0.0)
    button_score = float(_button_yellow_mask(
        _crop_frac(frame, BUTTON_BAND_FRAC)).mean())
    back_score = float(_button_yellow_mask(
        _crop_frac(frame, BACK_BUTTON_BAND_FRAC)).mean())
    location_score = _location_text_score(frame)
    page = (
        PAGE_MAP
        if button_score >= BUTTON_YELLOW_THRESHOLD
        and location_score >= LOCATION_TEXT_THRESHOLD
        else PAGE_OTHER
    )
    return BookState(True, page, border_score, button_score, location_score,
                     back_score)


def black_screen_fraction(frame: Optional[np.ndarray]) -> float:
    """Fraction of near-black pixels -- the zone-loading blackout signal."""
    if frame is None or frame.size == 0:
        return 0.0
    dark = np.all(frame.astype(np.int16) <= BLACK_LEVEL, axis=-1)
    return float(dark.mean())


def is_black_screen(frame: Optional[np.ndarray],
                    threshold: float = BLACK_FRACTION_THRESHOLD) -> bool:
    """A teleport (to the playground) blanks the screen while it loads."""
    return black_screen_fraction(frame) > threshold


_options_icon_template: Optional[np.ndarray] = None
_options_icon_template_tried = False


def _get_options_icon_template() -> Optional[np.ndarray]:
    """The Options-phone template (BGR), lazily loaded and cached.

    None when cv2 or the asset is unavailable -- the detector then always
    answers False, i.e. the guard degrades to the old click-and-hope
    behaviour rather than blocking the reset.
    """
    global _options_icon_template, _options_icon_template_tried
    if not _options_icon_template_tried:
        _options_icon_template_tried = True
        try:
            import cv2 as cv
            img = cv.imread(_OPTIONS_ICON_TEMPLATE_PATH)
            if img is not None and img.size:
                _options_icon_template = img
        except Exception:
            _options_icon_template = None
    return _options_icon_template


def options_icon_score(frame: Optional[np.ndarray]) -> float:
    """Best template match for the Options phone inside the book's corner.

    High (>= ~0.78 measured, 0.96+ on the street) exactly when the phone
    occupies the book's slot -- i.e. when clicking BOOK_TOGGLE_FRAC would
    open Settings instead of the book.  0.0 on an unusable frame or when
    cv2 / the template asset is missing, so callers degrade safely.
    """
    if frame is None or frame.size == 0:
        return 0.0
    tmpl = _get_options_icon_template()
    if tmpl is None:
        return 0.0
    import cv2 as cv
    crop = _crop_frac(frame, OPTIONS_ICON_ROI_FRAC)
    w = frame.shape[1]
    if w != _OPTIONS_ICON_TEMPLATE_WIDTH:
        scale = w / _OPTIONS_ICON_TEMPLATE_WIDTH
        tmpl = cv.resize(tmpl, (max(1, round(tmpl.shape[1] * scale)),
                                max(1, round(tmpl.shape[0] * scale))))
    if crop.shape[0] < tmpl.shape[0] or crop.shape[1] < tmpl.shape[1]:
        return 0.0
    return float(cv.matchTemplate(crop, tmpl, cv.TM_CCOEFF_NORMED).max())


def detect_options_icon(frame: Optional[np.ndarray]) -> bool:
    """Is the Options phone parked in the book's corner slot?

    True means the game is not serving the book right now (battle forming /
    reward screen / NPC conversation / door transition) and clicking the
    corner is guaranteed wrong -- FM-43.
    """
    return options_icon_score(frame) >= OPTIONS_ICON_MATCH_THRESHOLD


# ---------------------------------------------------------------------------
# Location text by TEMPLATE MATCHING (primary; the closed vocabulary makes it
# possible) -- OCR below is the fallback
# ---------------------------------------------------------------------------
#
# The "You are in:" box is two centred lines of the game GUI font over a fixed
# ROI, drawn from a vocabulary of 7 playgrounds x ~20 street words -- exactly
# the shape task_reader's RenderedLineReader was built for, and PaddleOCR
# (seconds of CPU per read, plus a many-second first-call engine build) was
# always overkill for it.  Measured on the two real map captures (2026-08-02):
#
#   line 2, whole-line: 'Punchline Place' 0.754 (runner-up 0.516),
#                       'Playground'      0.929 (runner-up 0.454)
#   line 1 is weaker because every candidate shares the "You are in:" prefix
#   (~40% of the line) and the tail sits on the page-spine shading, so it is
#   read in two steps: locate the prefix (scores 0.752 on both captures),
#   crop it off, then whole-line match the remainder against the playground
#   names alone -- 'Toontown Central' 0.451 vs 0.335 for the runner-up.
#
# The acceptance rules lean on the STREET line: every street name belongs to
# exactly one playground, so a confidently-read street IS the playground and
# line 1 is only decisive when line 2 says "Playground".  Any miss, margin
# failure, or line-1/line-2 disagreement returns None and the OCR fallback
# runs exactly as before -- an estate ("...'s Estate" is in no vocabulary), a
# cog HQ, a clipped frame all degrade to today's behaviour, not to a guess.
LOCATION_PREFIX = "You are in:"
# Line-2 accepts sit far under the measured trues (0.754/0.929) and far over
# the measured runner-ups (0.516/0.454).
LOC_TMPL_LINE2_ACCEPT = 0.60
LOC_TMPL_LINE2_MARGIN = 0.10
# Line-1 accepts hug the measured 0.451-vs-0.335 separation more tightly --
# the price of the shared prefix -- which is why the street line outranks it.
LOC_TMPL_PG_ACCEPT = 0.40
LOC_TMPL_PG_MARGIN = 0.06
LOC_TMPL_PREFIX_ACCEPT = 0.55
# A text row must be at least this tall (fraction of frame height) and this
# many ink columns wide before it counts as a line; the map page's text is
# ~0.02 of the frame tall.
LOC_TMPL_MIN_LINE_H_FRAC = 0.008
LOC_TMPL_MIN_INK_COLS = 8

_LINE_READER = None


def _get_line_reader():
    """task_reader's rendered-line matcher, built once (lazy: cv2 + PIL)."""
    global _LINE_READER
    if _LINE_READER is None:
        from task_reader import RenderedLineReader

        _LINE_READER = RenderedLineReader()
    return _LINE_READER


def _location_line_strips(frame: np.ndarray) -> List[np.ndarray]:
    """The "You are in:" box -> one padded gray strip per text line.

    Ink is "every channel dark" (the same channel-order-independent gate as
    :func:`_location_text_score`); rows of ink are grouped into bands and each
    band cropped to its ink columns with the 3 px pad
    ``RenderedLineReader.whole_line_score`` expects around a strip.
    """
    import cv2 as cv

    h, w = frame.shape[:2]
    x0f, y0f, fwf, fhf = LOCATION_ROI_FRAC
    pad = round(0.01 * h)
    y0, y1 = max(0, round(y0f * h) - pad), min(h, round((y0f + fhf) * h) + pad)
    x0, x1 = max(0, round(x0f * w) - pad), min(w, round((x0f + fwf) * w) + pad)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0 or roi.ndim != 3:
        return []
    gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
    ink = np.all(roi.astype(np.int16) <= LOCATION_INK_LEVEL, axis=-1)
    rows = ink.mean(axis=1)
    min_h = max(4, round(LOC_TMPL_MIN_LINE_H_FRAC * h))
    bands: list[tuple[int, int]] = []
    start = None
    for i, row_frac in enumerate(rows):
        if row_frac > 0.02:
            if start is None:
                start = i
        elif start is not None:
            if i - start >= min_h:
                bands.append((start, i))
            start = None
    if start is not None and len(rows) - start >= min_h:
        bands.append((start, len(rows)))
    strips: List[np.ndarray] = []
    for b0, b1 in bands:
        cols = np.where(ink[b0:b1].any(axis=0))[0]
        if len(cols) < LOC_TMPL_MIN_INK_COLS:
            continue
        yy0, yy1 = max(0, b0 - 3), min(gray.shape[0], b1 + 3)
        xx0 = max(0, int(cols.min()) - 3)
        xx1 = min(gray.shape[1], int(cols.max()) + 4)
        strips.append(gray[yy0:yy1, xx0:xx1])
    return strips


def _best_two(reader, strip: np.ndarray,
              candidates: Sequence[str]) -> tuple[tuple[float, str], float]:
    """((best_score, best_text), runner_up_score) over whole-line matches."""
    best, best_text, second = 0.0, "", 0.0
    for cand in candidates:
        s = reader.whole_line_score(strip, cand)
        if s > best:
            best, second, best_text = s, best, cand
        elif s > second:
            second = s
    return (best, best_text), second


def read_location_by_template(
        frame: Optional[np.ndarray]) -> Optional[LocationReading]:
    """Template-match the "You are in:" box; None means "let OCR decide".

    Returns a reading only when BOTH lines resolved (the street line as a
    street or the literal "Playground") and nothing disagreed -- a partial
    answer here would cost the caller the street half of CurrentArea, which
    seeds the graph every plan runs in.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    try:
        reader = _get_line_reader()
        strips = _location_line_strips(frame)
    except Exception:
        return None                      # no cv2/PIL -> OCR's problem
    if len(strips) < 2:
        return None
    # Line 2 first: the strong signal, and it usually settles the playground.
    (l2_score, l2_text), l2_second = _best_two(
        reader, strips[1], list(vocab.ALL_STREETS) + [PLAYGROUND_WORD])
    if (l2_score < LOC_TMPL_LINE2_ACCEPT
            or l2_score - l2_second < LOC_TMPL_LINE2_MARGIN):
        return None
    in_pg = l2_text == PLAYGROUND_WORD
    street = None if in_pg else l2_text
    owner = None
    if street is not None:
        owner = next((pg for pg, streets in vocab.STREETS.items()
                      if street in streets), None)
    # Line 1: crop the shared prefix off, then match the playground names.
    pg_read, pg_score = None, 0.0
    prefix_score, _px0, px1 = reader._locate(strips[0], LOCATION_PREFIX)
    if (prefix_score >= LOC_TMPL_PREFIX_ACCEPT
            and px1 < strips[0].shape[1] - LOC_TMPL_MIN_INK_COLS):
        rest = strips[0][:, px1:]
        cols = np.where((rest <= LOCATION_INK_LEVEL).any(axis=0))[0]
        if len(cols) >= LOC_TMPL_MIN_INK_COLS:
            rest = rest[:, max(0, int(cols.min()) - 3):int(cols.max()) + 4]
            (best, text), second = _best_two(reader, rest, vocab.PLAYGROUNDS)
            if (best >= LOC_TMPL_PG_ACCEPT
                    and best - second >= LOC_TMPL_PG_MARGIN):
                pg_read, pg_score = text, best
    if street is not None:
        if pg_read is not None and pg_read != owner:
            return None                  # the two lines disagree -> OCR
        playground = owner               # the street names its playground
    else:
        playground = pg_read
    if playground is None:
        return None
    scores = [s for s in (l2_score, pg_score) if s > 0]
    confidence = float(sum(scores) / len(scores))
    raw = f"{LOCATION_PREFIX} {playground} / {street or PLAYGROUND_WORD}"
    return LocationReading(playground, street, raw, confidence,
                           in_playground=in_pg)


# ---------------------------------------------------------------------------
# Location text OCR (lazy PaddleOCR; closed-vocabulary snapping) -- the
# fallback for whatever the templates refuse
# ---------------------------------------------------------------------------

_YOU_ARE_IN = re.compile(r"(?i)\byou\s*are\s*in\b\s*:?\s*")


def _snap(text: str, candidates: Sequence[str],
          cutoff: float = 72.0) -> tuple[Optional[str], float]:
    """Fuzzy-snap free OCR text onto a closed vocabulary (rapidfuzz, with a
    difflib fallback).  Mirrors task_reader._snap so behaviour matches the
    task pipeline."""
    if not text or not candidates:
        return None, 0.0
    try:
        from rapidfuzz import fuzz, process
        got = process.extractOne(text, list(candidates), scorer=fuzz.ratio,
                                  score_cutoff=cutoff)
        if got is None:
            return None, 0.0
        return got[0], got[1] / 100.0
    except ImportError:
        import difflib
        got = difflib.get_close_matches(text, list(candidates), n=1,
                                        cutoff=cutoff / 100.0)
        if not got:
            return None, 0.0
        ratio = difflib.SequenceMatcher(None, text, got[0]).ratio()
        return got[0], ratio


class PaddleLocationOcr:
    """Lazy PaddleOCR wrapper that reads the location text lines.

    The import is deferred and follows task_reader's paddle-before-torch
    dance so the two incompatible cuDNN builds never collide.  Construct only
    after :meth:`available` returns True; the module imports fine without it.
    """

    _engine = None

    @staticmethod
    def _import_paddle_first() -> None:
        import sys
        import paddle  # noqa: F401  (must precede paddleocr/torch)
        if "torch" not in sys.modules:
            sys.modules["torch"] = None

    @classmethod
    def available(cls) -> bool:
        try:
            cls._import_paddle_first()
            import paddleocr  # noqa: F401
            return True
        except Exception:
            return False

    @classmethod
    def _get_engine(cls):
        if cls._engine is None:
            cls._import_paddle_first()
            from paddleocr import PaddleOCR
            cls._engine = PaddleOCR(
                use_textline_orientation=False,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                lang="en",
                # Same oneDNN opt-out as task_reader.PaddleOcrReader: the CPU
                # paddle build cannot run PP-OCRv5 detection through oneDNN and
                # fails to empty text rather than to an error.
                enable_mkldnn=False,
            )
        return cls._engine

    def read_lines(self, roi: np.ndarray) -> List[str]:
        import cv2 as cv
        gray = roi.astype(np.float32).mean(axis=2).astype(np.uint8)
        scale = 3
        gray = cv.resize(gray, (gray.shape[1] * scale, gray.shape[0] * scale),
                         interpolation=cv.INTER_LANCZOS4)
        gray = cv.copyMakeBorder(gray, 16, 16, 24, 24, cv.BORDER_CONSTANT,
                                 value=int(np.median(gray)))
        bgr = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
        try:
            results = self._get_engine().predict(bgr)
        except Exception:
            return []
        rows: list[tuple[float, str]] = []
        for res in results:
            texts = res.get("rec_texts") or []
            boxes = res.get("rec_boxes")
            for i, text in enumerate(texts):
                y = float(boxes[i][1]) if boxes is not None and len(boxes) > i \
                    else float(i)
                if text.strip():
                    rows.append((y, text.strip()))
        rows.sort()
        return [t for _, t in rows]


_DEFAULT_OCR: Optional[PaddleLocationOcr] = None
_DEFAULT_OCR_TRIED = False


def get_default_ocr() -> Optional[PaddleLocationOcr]:
    """Return a shared PaddleLocationOcr, or None if paddle is unavailable."""
    global _DEFAULT_OCR, _DEFAULT_OCR_TRIED
    if not _DEFAULT_OCR_TRIED:
        _DEFAULT_OCR_TRIED = True
        if PaddleLocationOcr.available():
            _DEFAULT_OCR = PaddleLocationOcr()
    return _DEFAULT_OCR


def parse_location_lines(lines: Sequence[str]) -> LocationReading:
    """Snap OCR text lines onto (playground, street).

    Format is "You are in: <Playground>" on line 1 and "<Street>" on line 2,
    but we tolerate any order / a single joined line by scoring every line
    against both vocabularies and taking the best assignment.
    """
    cleaned = [_YOU_ARE_IN.sub("", ln).strip() for ln in lines]
    cleaned = [c for c in cleaned if c]
    raw = " / ".join(cleaned)
    best_pg = (None, 0.0, -1)     # (name, score, line_index)
    best_st = (None, 0.0, -1)
    for i, line in enumerate(cleaned):
        pg, pscore = _snap(line, vocab.PLAYGROUNDS, cutoff=60.0)
        if pg and pscore > best_pg[1]:
            best_pg = (pg, pscore, i)
        st, sscore = _snap(line, vocab.ALL_STREETS, cutoff=60.0)
        if st and sscore > best_st[1]:
            best_st = (st, sscore, i)
    playground = best_pg[0]
    # Prefer streets belonging to the resolved playground for the street line.
    if playground and best_st[2] != best_pg[2]:
        pg_streets = vocab.STREETS.get(playground, [])
        if pg_streets and best_st[2] >= 0:
            st2, sc2 = _snap(cleaned[best_st[2]], pg_streets, cutoff=60.0)
            if st2:
                best_st = (st2, sc2, best_st[2])
    # If the same line won both (single-line case), drop the weaker claim.
    if best_pg[2] == best_st[2] and best_pg[2] >= 0:
        if best_pg[1] >= best_st[1]:
            best_st = (None, 0.0, -1)
        else:
            best_pg = (None, 0.0, -1)
    scores = [s for s in (best_pg[1], best_st[1]) if s > 0]
    conf = float(sum(scores) / len(scores)) if scores else 0.0
    # "Playground" as the second line means the hub itself. It snaps onto no
    # street vocabulary, so without this it silently vanished and a playground
    # was indistinguishable from "street unreadable".
    in_pg = False
    if best_st[0] is None:
        for i, line in enumerate(cleaned):
            if i == best_pg[2]:
                continue
            word, score = _snap(line, [PLAYGROUND_WORD], cutoff=70.0)
            if word:
                in_pg = True
                break
    return LocationReading(best_pg[0], best_st[0], raw, conf, in_playground=in_pg)


def read_location(frame: Optional[np.ndarray],
                  ocr: Optional[PaddleLocationOcr] = None
                  ) -> Optional[LocationReading]:
    """Read the "You are in:" box off a map-page frame.

    Template matching first (:func:`read_location_by_template` -- the box is a
    closed vocabulary in a rendered font, and matching it costs milliseconds
    where PaddleOCR costs seconds plus a many-second first-call engine build);
    the OCR runs only for whatever the templates refuse.

    Returns None if the templates refused AND no OCR backend is available
    (paddle not installed) or the frame is empty; otherwise a
    :class:`LocationReading` (possibly with unresolved fields if the text
    could not be snapped).
    """
    if frame is None or frame.size == 0:
        return None
    loc = read_location_by_template(frame)
    if loc is not None:
        return loc
    if ocr is None:
        ocr = get_default_ocr()
    if ocr is None:
        return None
    roi = _roi_xywh(frame, LOCATION_ROI_FRAC)
    lines = ocr.read_lines(roi)
    if not lines:
        return LocationReading(None, None, "", 0.0)
    return parse_location_lines(lines)


# ---------------------------------------------------------------------------
# Action layer (dependency-injected clicks, dry-run-able)
# ---------------------------------------------------------------------------

class BookResetActions:
    """Open the book, drive the map page, read the location, teleport home.

    Everything is injected for testability:
      * ``capture_fn`` -- ``() -> frame`` (BGR or RGB), used to verify screen
        state between clicks.
      * ``click_fn`` -- ``(screen_x, screen_y) -> None``; defaults to a lazy
        pyautogui click.  Never imported unless a real click is issued.
      * ``ocr`` -- a location OCR backend (defaults to the shared paddle one).
      * ``sleep_fn`` / ``time_fn`` -- injectable clocks for polling.

    ``dry_run`` logs clicks instead of issuing them and treats every
    verification wait as instantly satisfied, so a full sequence can be
    exercised with a static ``capture_fn``.
    """

    def __init__(self, *, capture_fn: Callable[[], np.ndarray],
                 click_fn: Optional[Callable[[int, int], None]] = None,
                 frame_size=(800, 600), offset=(0, 0),
                 ocr: Optional[PaddleLocationOcr] = None,
                 dry_run: bool = False, click_delay: float = 0.3,
                 step_timeout: float = 6.0, poll_interval: float = 0.25,
                 retries: int = 3, log=print,
                 zone_load_timeout: float = 30.0, home_settle: float = 1.5,
                 options_wait_timeout: float = 60.0,
                 sleep_fn: Callable[[float], None] = time.sleep,
                 time_fn: Callable[[], float] = time.monotonic) -> None:
        self.capture_fn = capture_fn
        self._click_fn = click_fn
        self.frame_size = frame_size
        self.offset = offset
        self.ocr = ocr
        self.dry_run = dry_run
        self.click_delay = click_delay
        self.step_timeout = step_timeout
        self.poll_interval = poll_interval
        self.retries = retries
        self.log = log
        # A zone teleport is much slower than a click settling, and the estate
        # needs a moment after the blackout clears before the book is usable.
        self.zone_load_timeout = zone_load_timeout
        self.home_settle = home_settle
        # How long the Options phone may occupy the book's corner before the
        # reset gives up (FM-43).  Generous: a forming battle's pre-fight
        # window is what this waits out, and once the fight's gag panel is up
        # the handler's own battle hold takes over.
        self.options_wait_timeout = options_wait_timeout
        self.sleep_fn = sleep_fn
        self.time_fn = time_fn

    # -- clicking ----------------------------------------------------------

    def _click(self, frac, label: str) -> None:
        fw, fh = self.frame_size
        px, py = round(frac[0] * fw), round(frac[1] * fh)
        sx, sy = px + self.offset[0], py + self.offset[1]
        if self.dry_run:
            self.log(f"[dry-run] click {label} at frame=({px},{py}) "
                     f"screen=({sx},{sy})")
            return
        if self._click_fn is not None:
            self.log(f"click {label} at screen=({sx},{sy})")
            self._click_fn(sx, sy)
        else:
            import pyautogui                    # deferred: game-only dependency
            self.log(f"click {label} at screen=({sx},{sy})")
            pyautogui.click(sx, sy)
        if self.click_delay > 0:
            self.sleep_fn(self.click_delay)

    # -- polling -----------------------------------------------------------

    def _wait_until(self, predicate: Callable[[np.ndarray], bool],
                    label: str, timeout: Optional[float] = None) -> bool:
        """Poll capture_fn until predicate holds or ``timeout`` elapses.

        ``timeout`` defaults to ``step_timeout`` (a click settling); a zone
        load is given ``zone_load_timeout`` instead.  In dry-run there is no
        live game to change state, so the wait is treated as instantly
        satisfied (the sequence is what's under test).
        """
        if self.dry_run:
            self.log(f"[dry-run] assume {label}")
            return True
        deadline = self.time_fn() + (self.step_timeout if timeout is None
                                     else timeout)
        while self.time_fn() < deadline:
            frame = self.capture_fn()
            if predicate(frame):
                return True
            self.sleep_fn(self.poll_interval)
        return False

    def _click_until(self, frac, label: str,
                     predicate: Callable[[np.ndarray], bool]) -> bool:
        if predicate(self.capture_fn()):
            return True
        for attempt in range(1, self.retries + 1):
            self._click(frac, f"{label} (try {attempt})")
            if self._wait_until(predicate, f"{label} settled"):
                return True
        self.log(f"FAILED: {label} did not take after {self.retries} tries")
        return False

    # -- steps -------------------------------------------------------------

    def wait_for_book_corner(self) -> bool:
        """Refuse to click the book toggle while the Options phone holds it.

        The phone slides into the book's corner slot whenever the game will
        not serve the book (battle forming, reward screen, NPC conversation,
        door transition), and clicking it opens Settings -- FM-43.  Waiting
        is the only correct answer: the icon clears on its own when the game
        gives the book back.  Returns False when it never does.
        """
        if self.dry_run:
            return True
        if not detect_options_icon(self.capture_fn()):
            return True
        self.log("Options phone in the book corner (battle forming?): "
                 "waiting for the book to come back")
        deadline = self.time_fn() + self.options_wait_timeout
        while self.time_fn() < deadline:
            self.sleep_fn(self.poll_interval)
            if not detect_options_icon(self.capture_fn()):
                return True
        self.log("FAILED: Options phone never left the book corner")
        return False

    def open_book(self) -> bool:
        if not self.wait_for_book_corner():
            return False
        return self._click_until(
            BOOK_TOGGLE_FRAC, "open book",
            lambda f: detect_book_state(f).is_open)

    def goto_map_page(self) -> bool:
        if not self.open_book():
            return False
        return self._click_until(
            MAP_TAB_FRAC, "goto map page",
            lambda f: detect_book_state(f).is_map)

    def close_book(self) -> bool:
        return self._click_until(
            BOOK_TOGGLE_FRAC, "close book",
            lambda f: not detect_book_state(f).is_open)

    def click_back_to_playground(self) -> bool:
        """Click the button and confirm the teleport blackout begins."""
        self._click(BACK_TO_PLAYGROUND_FRAC, "Back to Playground")
        return self._wait_until(is_black_screen, "teleport blackout")

    def click_go_home(self) -> bool:
        """Click "Go Home" (teleport to the estate) and confirm the blackout."""
        self._click(GO_HOME_FRAC, "Go Home")
        return self._wait_until(is_black_screen, "Go Home blackout")

    def wait_for_zone_loaded(self) -> bool:
        """Wait out a teleport blackout: the destination zone has drawn."""
        return self._wait_until(lambda f: not is_black_screen(f),
                                "zone loaded", timeout=self.zone_load_timeout)

    def needs_go_home_first(self) -> bool:
        """Is the toon already in a playground (no Back-to-Playground button)?

        Ask only with the book confirmed on the map page.
        """
        return not detect_book_state(self.capture_fn()).has_back_to_playground

    # -- composites --------------------------------------------------------

    def read_location_via_book(self) -> Optional[LocationReading]:
        """Open -> map page -> read location -> close, WITHOUT teleporting."""
        if not self.goto_map_page():
            return None
        loc = read_location(self.capture_fn(), self.ocr)
        self.close_book()
        return loc

    def run_book_reset(self) -> BookResetResult:
        """Open -> map page -> (read location) -> Back to Playground.

        With the toon ALREADY in a playground the map page draws no "Back to
        Playground" button, so that click lands on empty page and the reset
        never happens.  The detour is "Go Home" first (teleport to the estate,
        where the button exists again), then the ordinary reset -- which is
        also the only way a reset can unstick a toon wedged in the playground
        itself.
        """
        opened = self.open_book()
        if not opened:
            return BookResetResult(False, False, False, None,
                                   "could not open book")
        if not self.goto_map_page():
            return BookResetResult(False, False, True, None,
                                   "could not reach map page")
        location = read_location(self.capture_fn(), self.ocr)
        if self.needs_go_home_first():
            self.log("no Back to Playground button (already in a playground): "
                     "going Home first")
            if not self.click_go_home():
                return BookResetResult(False, False, True, location,
                                       "already in a playground and Go Home "
                                       "did not teleport")
            if not self.wait_for_zone_loaded():
                return BookResetResult(False, False, True, location,
                                       "estate never finished loading")
            if self.home_settle > 0 and not self.dry_run:
                self.sleep_fn(self.home_settle)
            if not self.goto_map_page():
                return BookResetResult(False, False, True, location,
                                       "could not reach map page after Go Home")
        teleport = self.click_back_to_playground()
        detail = ("teleport initiated" if teleport
                  else "clicked Back to Playground; blackout not confirmed")
        return BookResetResult(teleport, teleport, True, location, detail)


# ---------------------------------------------------------------------------
# Tick-based reset machine (one stage-step per advance)
# ---------------------------------------------------------------------------

class BookResetMachine:
    """Tick-based return-to-playground reset: one unit of work per ``advance``.

    This is the structural replacement for the blocking ``run_book_reset``
    loop, mirroring :class:`combat_controller.BattleMachine`.  ``advance()``
    does at most one click OR one capture-check and returns :data:`BUSY` until
    the whole open -> MAP TAB -> read -> Back-to-Playground sequence resolves,
    so :class:`BookResetHandler` never freezes the mission loop for the reset.
    ``run_book_reset`` remains the equivalent blocking flow for the CLI and its
    direct tests; both share the same primitives (``_click``,
    ``detect_book_state``, ``read_location``, ``is_black_screen``) and produce
    the same :class:`BookResetResult`.

    Stages, each with per-stage deadlines from ``actions.time_fn`` (never a
    sleep): OPEN the book, click the **MAP page-tab** (the 3rd tab down -- an
    EXPLICIT stage; the book does not necessarily open on the map page, and the
    click is skipped when already on the map, verified by page detection),
    READ the "You are in:" location, then click **Back to Playground** and
    confirm the teleport blackout.  In ``dry_run`` (no live game to change
    state) each wait is treated as instantly satisfied, exactly as
    ``BookResetActions._wait_until`` does.

    **Already in the playground** the map page draws only "Go Home" -- there is
    nowhere to go back TO -- so the Back-to-Playground click lands on empty page
    and nothing at all happens.  READ therefore checks whether that button is
    drawn (``BookState.has_back_to_playground``) and, when it is not, detours
    through GO_HOME + HOME_LOAD: teleport to the estate, wait out its loading
    blackout, then re-run OPEN -> MAP_TAB from there, where the button exists
    again.  The round trip is also what makes a reset able to unstick a toon
    that is wedged in the playground itself.  It is attempted ONCE
    (``_went_home``); a second pass with the button still missing clicks it
    anyway, so a detector that is wrong somewhere unforeseen degrades to the
    old behaviour rather than to a refusal.
    """

    BUSY = "BUSY"
    DONE = "DONE"

    OPEN, MAP_TAB, READ, BACK = "open", "map-tab", "read", "back"
    GO_HOME, HOME_LOAD = "go-home", "home-load"

    def __init__(self, actions: "BookResetActions", *, time_fn=None) -> None:
        self.a = actions
        self._time_fn = time_fn or actions.time_fn
        self._stage = self.OPEN
        self._attempts = 0
        self._deadline: Optional[float] = None
        self._clicked_back = False
        self._clicked_home = False
        self._settle_until: Optional[float] = None
        # Since when the Options phone has been squatting in the book's corner
        # (FM-43); None while it is not.  Deliberately NOT cleared by
        # _reset_stage: it tracks the icon, not the stage.
        self._options_since: Optional[float] = None
        # Journey-level (survive _reset_stage): the Go Home detour is one-shot,
        # and whether the button was drawn is the useful half of a failure.
        self._went_home = False
        self._saw_back_button = True
        # Outputs (mirror run_book_reset's BookResetResult fields).
        self.book_opened = False
        self.location: Optional[LocationReading] = None
        self.teleport_initiated = False
        self.result: Optional[BookResetResult] = None

    # -- stage helpers -----------------------------------------------------

    def _reset_stage(self) -> None:
        self._attempts = 0
        self._deadline = None
        self._clicked_back = False
        self._clicked_home = False
        self._settle_until = None

    def _finish(self, result: BookResetResult) -> str:
        self.result = result
        return self.DONE

    def _click_until_step(self, frac, label, predicate, now) -> str:
        """One tick of "click ``frac`` until ``predicate`` holds": ``"next"``
        (stage satisfied), ``"failed"`` (retries exhausted), or ``BUSY``."""
        if predicate(self.a.capture_fn()):
            return "next"
        if self.a.dry_run:
            # No live game to change state -> click once and assume it took
            # (mirrors BookResetActions._wait_until's dry-run shortcut).
            if self._attempts >= self.a.retries:
                return "failed"
            self._attempts += 1
            self.a._click(frac, f"{label} (try {self._attempts})")
            return "next"
        if self._deadline is not None and now < self._deadline:
            return self.BUSY                # let the last click settle
        if self._attempts >= self.a.retries:
            return "failed"                 # settle window elapsed, give up
        self._attempts += 1
        self.a._click(frac, f"{label} (try {self._attempts})")
        self._deadline = now + self.a.step_timeout
        return self.BUSY

    # -- the engine --------------------------------------------------------

    def advance(self) -> str:
        if self.result is not None:
            return self.DONE
        now = self._time_fn()

        if self._stage == self.OPEN:
            # The Options phone in the book's corner means the game is not
            # serving the book (battle forming / reward screen) and the click
            # would open Settings -- FM-43.  Hold until it clears; give up if
            # it never does.  Skipped in dry-run (no live game to change
            # state), mirroring _click_until_step's shortcut.
            if not self.a.dry_run:
                frame = self.a.capture_fn()
                if (not detect_book_state(frame).is_open
                        and detect_options_icon(frame)):
                    if self._options_since is None:
                        self._options_since = now
                        self.a.log("Options phone in the book corner (battle "
                                   "forming?): holding the reset")
                    elif (now - self._options_since
                          >= self.a.options_wait_timeout):
                        return self._finish(BookResetResult(
                            False, False, False, None,
                            "Options phone never left the book corner "
                            "(battle UI?)"))
                    return self.BUSY
                self._options_since = None
            step = self._click_until_step(
                BOOK_TOGGLE_FRAC, "open book",
                lambda f: detect_book_state(f).is_open, now)
            if step == "failed":
                return self._finish(BookResetResult(
                    False, False, False, None, "could not open book"))
            if step == "next":
                self.book_opened = True
                self._stage = self.MAP_TAB
                self._reset_stage()
            return self.BUSY

        if self._stage == self.MAP_TAB:
            # EXPLICIT map page-tab click (Part B1): the book may open on
            # another page.  Page detection skips the click when already on the
            # map and verifies the tab landed; a page that never reads as map
            # exhausts retries -> escalate, per existing semantics.
            step = self._click_until_step(
                MAP_TAB_FRAC, "goto map page",
                lambda f: detect_book_state(f).is_map, now)
            if step == "failed":
                return self._finish(BookResetResult(
                    False, False, True, None, "could not reach map page"))
            if step == "next":
                self._stage = self.READ
                self._reset_stage()
            return self.BUSY

        if self._stage == self.READ:
            frame = self.a.capture_fn()
            # Second pass (post-Go-Home) reads the ESTATE, which snaps onto no
            # playground: keep the reading taken before the detour, which names
            # the playground the toon was in -- and is where the book's own
            # "Back to Playground" returns it to.
            if self.location is None or not self.location.resolved:
                fresh = read_location(frame, self.a.ocr)
                if fresh is not None:
                    self.location = fresh
            self._saw_back_button = \
                detect_book_state(frame).has_back_to_playground
            if not self._saw_back_button and not self._went_home:
                self.a.log("no Back to Playground button (already in a "
                           "playground): going Home first")
                self._stage = self.GO_HOME
            else:
                self._stage = self.BACK
            self._reset_stage()
            return self.BUSY

        if self._stage == self.GO_HOME:
            if not self._clicked_home:
                self.a._click(GO_HOME_FRAC, "Go Home")
                self._clicked_home = True
                self._went_home = True
                self._deadline = now + self.a.step_timeout
                if self.a.dry_run:
                    # No live blackout to observe -> assume the teleport
                    # started and the estate is up; re-run the book flow.
                    self._stage = self.OPEN
                    self._reset_stage()
                return self.BUSY
            if is_black_screen(self.a.capture_fn()):
                self._stage = self.HOME_LOAD
                self._reset_stage()
                self._deadline = now + self.a.zone_load_timeout
                return self.BUSY
            if now >= (self._deadline or now):
                return self._finish(BookResetResult(
                    False, False, True, self.location,
                    "already in a playground and Go Home did not teleport"))
            return self.BUSY

        if self._stage == self.HOME_LOAD:
            if is_black_screen(self.a.capture_fn()):
                if now >= (self._deadline or now):
                    return self._finish(BookResetResult(
                        False, False, True, self.location,
                        "estate never finished loading"))
                return self.BUSY
            # The estate has drawn; give it a moment before touching the book.
            if self._settle_until is None:
                self._settle_until = now + self.a.home_settle
            if now < self._settle_until:
                return self.BUSY
            self._stage = self.OPEN
            self._reset_stage()
            return self.BUSY

        # BACK: click Back to Playground once, then confirm the teleport blackout.
        if not self._clicked_back:
            self.a._click(BACK_TO_PLAYGROUND_FRAC, "Back to Playground")
            self._clicked_back = True
            self._deadline = now + self.a.step_timeout
            if self.a.dry_run:
                # No live blackout to observe -> assume the teleport started.
                self.teleport_initiated = True
                return self._finish_back()
            return self.BUSY
        if is_black_screen(self.a.capture_fn()):
            self.teleport_initiated = True
            return self._finish_back()
        if now >= (self._deadline or now):
            self.teleport_initiated = False
            return self._finish_back()
        return self.BUSY

    def _finish_back(self) -> str:
        if self.teleport_initiated:
            detail = "teleport initiated"
        elif not self._saw_back_button:
            detail = ("clicked Back to Playground, which was not drawn on the "
                      "page (still in a playground after Go Home?)")
        else:
            detail = "clicked Back to Playground; blackout not confirmed"
        return self._finish(BookResetResult(
            self.teleport_initiated, self.teleport_initiated, True,
            self.location, detail))


# ---------------------------------------------------------------------------
# MissionRunner RESET-state handler (StateHandler protocol)
# ---------------------------------------------------------------------------

class BookResetHandler(BaseStateHandler):
    """RESET-state body: run a return-to-playground reset, then park.

    Drives a :class:`BookResetMachine` ONE stage-step per ``step`` (tick-based,
    the structural fix -- mirrors :class:`battle_handler.BattleHandler`),
    returning BUSY until the reset resolves so the mission loop never freezes on
    the open/click/read/confirm sequence.  On a confirmed teleport it reports
    DONE (the runner parks in IDLE with controls off, localizing to the
    playground graph -- FM-10) or ESCALATE on failure, which from RESET means
    the runner goes to FAILED.

    NOTE: this class does NOT register itself.  Wiring it as the RESET handler
    in ``navigate_mission.main`` is a later agent's job (see INTEGRATION.md
    section 7 -- book-reset vs watchdogs coordination).
    """

    def __init__(
        self,
        actions: BookResetActions,
        *,
        log=print,
        graph_path=None,
        playground_graphs: Optional[dict] = None,
        available_graphs=None,
    ) -> None:
        self.actions = actions
        self.log = log
        # Where the return lands, resolved so the runner can localize against
        # the playground graph instead of the stale street graph (FM-10):
        #  * ``playground_graphs`` maps the read "You are in:" playground name
        #    to a graphs.json key (defaults to PLAYGROUND_GRAPHS -- TTC only);
        #  * ``available_graphs`` (a set or a zero-arg callable) or, failing
        #    that, ``graph_path`` (graphs.json) says which keys actually exist,
        #    so an ungraphed playground yields no swap (and no failure).
        self.graph_path = graph_path
        self.playground_graphs = dict(
            playground_graphs if playground_graphs is not None
            else PLAYGROUND_GRAPHS
        )
        self._available_graphs = available_graphs
        self._done = False
        self._machine: Optional[BookResetMachine] = None
        self.last_result: Optional[BookResetResult] = None
        self._battle_hold = False

    def enter(self, snapshot: TickSnapshot) -> None:
        self._done = False
        self._machine = None
        self.last_result = None
        self._battle_hold = False

    def _available_graph_names(self) -> Optional[set]:
        """The set of graphs.json keys, or None if it cannot be determined.

        None means "don't filter" (assume the mapped graph exists); a set
        enables the ungraphed-playground guard.
        """
        src = self._available_graphs
        if callable(src):
            try:
                return set(src())
            except Exception:                     # pragma: no cover - defensive
                return None
        if src is not None:
            return set(src)
        if self.graph_path is not None:
            try:
                import json
                from pathlib import Path
                return set(json.loads(Path(self.graph_path).read_text()))
            except (OSError, ValueError):
                return None
        return None

    def _resolve_playground_graph(
        self, location: Optional[LocationReading]
    ) -> tuple[Optional[str], str]:
        """(graph_key, why) for the playground the reset landed in.

        Returns (None, reason) -- park in IDLE without a graph swap -- when the
        location could not be read, has no graph mapping, or maps to a graph
        that is not in graphs.json.
        """
        if location is None or not location.playground:
            return None, "playground unknown (no location reading)"
        graph = self.playground_graphs.get(location.playground)
        if graph is None:
            return None, f"no graph for playground {location.playground!r}"
        available = self._available_graph_names()
        if available is not None and graph not in available:
            return None, f"playground graph {graph!r} is not in graphs.json"
        return graph, f"playground {location.playground!r} -> graph {graph!r}"

    def step(self, snapshot: TickSnapshot) -> HandlerResult:
        if self._done:
            # Defensive: already ran; ask to finish.
            return HandlerResult.done("reset already completed")
        # A fight on screen (red gag panel) preempts the reset the same way
        # the corner guard does: the game will not serve the book mid-battle
        # (FM-30), and battle entry does not preempt RESET (BATTLE_ENTRY_STATES
        # excludes it), so this is the only place the fight can be respected.
        # The signal clears when the fight resolves and the reset resumes
        # where it paused.
        if snapshot is not None and getattr(snapshot, "battle", False):
            if not self._battle_hold:
                self._battle_hold = True
                self.log("battle on screen: holding the book reset until "
                         "it resolves")
            return HandlerResult.busy(release_keys=True)
        self._battle_hold = False
        try:
            if self._machine is None:
                self._machine = BookResetMachine(self.actions)
            status = self._machine.advance()
        except Exception as exc:                  # pragma: no cover - safety
            self._done = True
            self.log(f"book reset raised: {exc!r}")
            return HandlerResult.escalate(f"book reset error: {exc!r}")
        if status == BookResetMachine.BUSY:
            # Reset still in progress: hold position, resume next tick.
            return HandlerResult.busy(release_keys=True)
        self._done = True
        result = self._machine.result
        self.last_result = result
        loc = result.location
        where = ""
        if loc and loc.playground:
            where = f" (was in {loc.playground}"
            where += f" / {loc.street})" if loc.street else ")"
        if result.teleport_initiated:
            graph, why = self._resolve_playground_graph(loc)
            if graph is None:
                self.log(f"reset: parking in IDLE, no graph swap ({why})")
            else:
                self.log(f"reset: localizing to {why}")
            # The playground NAME is the ground-truth CurrentArea label and is
            # reported even when ``graph`` is None (an ungraphed playground still
            # has a readable name), so the dashboard can show it rather than lie.
            # `where` not `playground`: keeps the sub-location ("/ Playground")
            # so the dashboard's AREA row stays as specific after a reset as it
            # is after INIT.
            reset_area = loc.where if loc else None
            return HandlerResult.done(
                f"returned to playground{where}",
                reset_graph=graph,
                reset_area=reset_area,
            )
        return HandlerResult.escalate(f"book reset failed: {result.detail}")


# ---------------------------------------------------------------------------
# CLI -- single-frame calibration aid
# ---------------------------------------------------------------------------

def _load_frame(path: str) -> np.ndarray:
    """Load an image as a BGR frame (matching the live capture convention)."""
    try:
        import cv2 as cv
        img = cv.imread(path)
        if img is not None:
            return img
    except Exception:
        pass
    from PIL import Image
    rgb = np.array(Image.open(path).convert("RGB"))
    return rgb[:, :, ::-1].copy()               # RGB -> BGR


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(
        description="Inspect the Shticker book state + location in one frame.")
    parser.add_argument("image", help="path to an 800x600-ish screenshot")
    parser.add_argument("--no-ocr", action="store_true",
                        help="skip the location OCR (state only)")
    args = parser.parse_args(argv)

    frame = _load_frame(args.image)
    state = detect_book_state(frame)
    print(f"book open : {state.is_open}")
    print(f"page      : {state.page}")
    print(f"border    : {state.border_score:.4f} "
          f"(threshold {BORDER_OPEN_THRESHOLD})")
    print(f"buttons   : {state.button_score:.4f} "
          f"(threshold {BUTTON_YELLOW_THRESHOLD})")
    print(f"black     : {black_screen_fraction(frame):.4f}")
    print(f"options   : {options_icon_score(frame):.4f} "
          f"(threshold {OPTIONS_ICON_MATCH_THRESHOLD}; the phone in the "
          f"book's corner slot)")
    if not args.no_ocr and state.is_map:
        loc = read_location(frame)
        if loc is None:
            print("location  : <no OCR backend available>")
        else:
            print(f"location  : playground={loc.playground!r} "
                  f"street={loc.street!r} conf={loc.confidence:.2f}")
            print(f"raw       : {loc.raw_text!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------
# One-pass book survey (INIT)
# ---------------------------------------------------------------------------

@dataclass
class BookSurvey:
    """Everything one trip into the Shticker book can answer."""

    location: Optional[LocationReading] = None
    gags: Any = None
    task_slots: list = field(default_factory=list)
    pages_reached: tuple = ()
    errors: list = field(default_factory=list)


def survey_book(
    *,
    capture_fn,
    frame_size=None,
    offset=(0, 0),
    dry_run: bool = False,
    want_location: bool = True,
    want_gags: bool = True,
    want_tasks: bool = True,
    log=print,
) -> BookSurvey:
    """Open the book ONCE, visit each page in tab order, then close.

    INIT used to call three independent readers, each of which opened and
    closed the book -- three open/close cycles and three tab hunts for data
    that all lives in the same book. This walks the tabs in their strip order
    (MAP 3rd -> GAGS 4th -> TASKS 5th) inside a single open/close.

    Each page is independently fault-isolated: a page that cannot be reached
    records an error and leaves its field empty rather than aborting the rest,
    so a failed gag read still costs you nothing but the gags.
    """
    from live_task_reader import is_tasks_page
    from task_reader import read_task_page
    import gag_reader

    import os

    survey = BookSurvey()
    debug_dir = os.environ.get("BOT_BOOK_DEBUG")

    def grab(page: str):
        """Capture a page, saving it when BOT_BOOK_DEBUG names a directory.

        A misread page is invisible after the fact -- the book is closed and
        the frame is gone -- so this is the only way to tell "the reader is
        wrong" apart from "the frame was".
        """
        frame = capture_fn()
        if debug_dir:
            try:
                import cv2 as cv

                os.makedirs(debug_dir, exist_ok=True)
                cv.imwrite(os.path.join(debug_dir, f"book_{page}.png"), frame)
            except Exception:                   # debugging must never break INIT
                pass
        return frame

    actions = BookResetActions(
        capture_fn=capture_fn,
        frame_size=frame_size,
        offset=offset,
        dry_run=dry_run,
    )
    if not actions.open_book():
        survey.errors.append("could not open the Shticker book")
        return survey

    reached = []
    try:
        # Tab order matches the strip so the book is paged forward, never back.
        if want_location:
            if actions._click_until(MAP_TAB_FRAC, "goto map page",
                                    lambda f: detect_book_state(f).is_map):
                survey.location = read_location(grab("map"))
                reached.append("map")
            else:
                survey.errors.append("could not reach the map page")
        if want_gags:
            if actions._click_until(GAG_TAB_FRAC, "goto gag page",
                                    gag_reader.is_gag_page):
                survey.gags = gag_reader.read_gag_stock_from_frame(grab("gags"))
                reached.append("gags")
            else:
                survey.errors.append("could not reach the gag page")
        if want_tasks:
            if actions._click_until(TASKS_TAB_FRAC, "goto tasks page",
                                    is_tasks_page):
                survey.task_slots = read_task_page(grab("tasks"))
                reached.append("tasks")
            else:
                # This used to be logged as "tasks (none visible)", because the
                # predicate counted posters and so could not pass for a toon
                # with no tasks. It reads the page title now, so a failure here
                # really is a failure to reach the page.
                survey.errors.append("could not reach the tasks page")
    except Exception as exc:                    # pragma: no cover - defensive
        survey.errors.append(f"book survey error: {exc!r}")
    finally:
        actions.close_book()
    survey.pages_reached = tuple(reached)
    log(f"book survey: visited {', '.join(reached) or 'nothing'}")
    return survey
