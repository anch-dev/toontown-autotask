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

from ttbot.paths import REFERENCE_UI
import re
import time
from dataclasses import dataclass, field, replace
from typing import Callable, List, Optional, Sequence

import numpy as np

from ttbot.input import backends as input_backends
from ttbot.mission.mission_contracts import BaseStateHandler, HandlerResult, TickSnapshot
from ttbot.tasks import task_vocab as vocab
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
    str(REFERENCE_UI),
    "return_to_pg", "options_phone_icon.png")
# Template geometry provenance: 800x600.  Scaled by frame_width/800 elsewhere.
_OPTIONS_ICON_TEMPLATE_WIDTH = 800

# The Settings panel itself -- where a confused run ends up once something HAS
# clicked the Options phone (a killed run, a pre-guard reset, the user).  The
# panel covers the screen centre, swallows the book clicks, and never clears on
# its own, so every subsequent book open (INIT's survey and every reset) stalls
# under it.  The way out is its little blue X, top-right of the panel chrome,
# which is panel-anchored and identical on every tab: the template below is
# harvested from ``reference_ui/settings_page.png`` (GAMEPLAY tab) and scores
# 0.999 on the AUDIO-tab frame the FM-43 live session actually recorded
# (recordings/20260731-080415).  Measured over every reference_ui capture and
# ~2 900 sampled recording frames: true settings pages score 0.999-1.0, the
# worst non-settings frame 0.60, so 0.80 sits mid-gap.
SETTINGS_CLOSE_FRAC = (659 / 800, 135 / 600)
SETTINGS_X_ROI_FRAC = (0.78, 0.17, 0.88, 0.29)   # (x0, y0, x1, y1)
SETTINGS_X_MATCH_THRESHOLD = 0.80
_SETTINGS_X_TEMPLATE_PATH = os.path.join(
    str(REFERENCE_UI),
    "return_to_pg", "settings_close_x.png")

# The book icon ITSELF, confirmed positively before the corner is ever
# clicked.  detect_options_icon can only refuse the one impostor it knows
# about; anything else in the corner -- a fade, an indoor variant, a UI state
# no capture has shown -- was clicked on hope, and hope is how the Settings
# panel gets opened.  So the corner click now requires the book icon to
# MATCH, in either of the two states the corner can draw it: CLOSED (the
# green "?" book, ``reference_ui/shticker_closed.png``) or HOVER (an open
# white book with a red page-turn arrow -- the rollover image the bot's own
# parked cursor triggers, exactly the FM-41 close-cross lesson; harvested
# from ``reference_ui/shticker_mouse_hovering.png``).  The ROI is a little
# wider than the phone's: the hover art overflows the click slot.  When the
# templates cannot be loaded (no cv2 / assets missing) the gate degrades to
# the old negative rule -- "no Options phone detected" -- rather than
# refusing every reset forever.
#
# The match is MASKED SQDIFF, not plain correlation, because the corner's
# BACKDROP is whatever the toon is standing on and plain TM_CCOEFF_NORMED
# scores the template's sandy background as hard as its icon: over ~5 600
# sampled recording frames real icons ranged 0.35 (green book on estate
# grass) to 1.0 while a no-icon transition card scored 0.36 -- no threshold
# separates them.  So each template carries a foreground MASK and the score
# is 1 - TM_SQDIFF_NORMED over masked pixels only: the CLOSED mask keeps
# everything far in colour from the border's sand (the book blob), the HOVER
# mask keeps only the red page-turn arrow (the white pages match any pale
# floor -- the arrow is the only pixels no impostor has).  Measured over the
# same sweep: real closed icons 0.926 (nametag-occluded) / 0.943 (tree bark,
# estate grass) / 0.961 (indoors) up to 1.0, the worst fake 0.882 (the
# Options phone, indoors) -- 0.90 splits the gap, and the safe failure is
# the miss, which merely waits (the FSM's other detectors own whatever is
# actually happening).  Hover: real 0.95-1.0, fakes at or below 0.84.
BOOK_ICON_ROI_FRAC = (0.88, 0.83, 1.0, 1.0)              # (x0, y0, x1, y1)
BOOK_ICON_MATCH_THRESHOLD = 0.90
_BOOK_ICON_CLOSED_TEMPLATE_PATH = os.path.join(
    str(REFERENCE_UI),
    "return_to_pg", "book_icon_closed.png")
_BOOK_ICON_HOVER_TEMPLATE_PATH = os.path.join(
    str(REFERENCE_UI),
    "return_to_pg", "book_icon_hover.png")
# Mask construction constants (see _book_icon_masked_templates).
_BOOK_ICON_BG_COLOUR_DIST = 45     # closed: "not the sandy background" radius
_BOOK_ICON_RED_MIN, _BOOK_ICON_RED_OTHER_MAX = 150, 110   # hover: arrow red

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
# closed vocabulary) -> graphs.json graph key.  DERIVED from the extracted
# world (``ttbot.world_index``) rather than listed: every playground the
# extractor has covered writes its own display name into
# ``data/world/<key>.json``, and that name is the ``task_vocab`` spelling the
# location box is matched against -- so this table and the vocabulary cannot
# drift apart (docs/CROSS_TOONTOWN.md §2).
#
# It used to be the literal ``{"Toontown Central": "ttc"}``, which is the
# fallback kept below for an install with no ``data/world/``: a reset
# destination this table cannot name parks the bot in IDLE rather than
# failing (FM-10), so an empty table degrades exactly as a stripped install
# always did.
_DEFAULT_PLAYGROUND_GRAPHS = {"Toontown Central": "ttc"}


def _playground_graphs() -> dict:
    from ttbot import world_index

    names = world_index.playground_names()
    return {name: key for key, name in names.items()} or dict(
        _DEFAULT_PLAYGROUND_GRAPHS)


PLAYGROUND_GRAPHS = _playground_graphs()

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
    # The reset finished WITHOUT teleporting because the map page proved the
    # toon is already standing in the playground (no Back-to-Playground button
    # AND the location read says "Playground").  Only ever True for a machine
    # armed with ``allow_in_place`` -- the caller vouched that the toon was
    # relocated by the game itself (a battle RUN, a return leg), so closing the
    # book IS the reset.  Additive so old callers keep reading old results.
    in_place: bool = False
    # THE TOON IS AT ITS ESTATE and the reset did not get it out again.  The
    # Go Home detour (FM-31) teleports there on purpose, and every failure
    # after that click leaves the toon standing in a house the bot has no graph
    # for -- while `CurrentArea` still names the playground it started from.
    # Live 2026-08-04: the runner drove that phantom route indoors, walked into
    # the jellybean bank, opened its deposit dialog, lost the coordinate panel
    # behind it and reset in a loop (FM-55).  The bot must never be unaware it
    # is at home, so every such path says so here.
    at_estate: bool = False
    # WHERE THE TELEPORT ACTUALLY LANDED, read off the map page AFTER the
    # destination drew -- as opposed to ``location``, which is the reading taken
    # BEFORE the button was clicked and is therefore a prediction.
    #
    # The prediction is sound for an ordinary graphed street ("Back to
    # Playground" goes to the playground of the zone you are in) and wrong in
    # exactly the cases a reset exists to escape.  The Go Home detour is the
    # sharpest: it is taken PRECISELY because Back to Playground would land the
    # toon in a playground the bot cannot work from (FM-66), so the estate route
    # deliberately ends somewhere ELSE -- and ``location`` still named the zone
    # that was fled.  A wrong-tunnel arrival is the other: the pre-teleport read
    # names a street the bot never planned to be on, and inferring a landing
    # from it is inferring from a surprise.
    #
    # None means the confirming read did not happen or did not resolve; callers
    # fall back to ``location`` exactly as they did before this field existed.
    landing: Optional[LocationReading] = None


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


_template_cache: dict = {}


def _get_template(path: str) -> Optional[np.ndarray]:
    """A corner-guard template (BGR), lazily loaded and cached per path.

    None when cv2 or the asset is unavailable -- the detector then always
    answers False, i.e. the guard degrades to the old click-and-hope
    behaviour rather than blocking the reset.
    """
    if path not in _template_cache:
        img = None
        try:
            import cv2 as cv
            got = cv.imread(path)
            if got is not None and got.size:
                img = got
        except Exception:
            img = None
        _template_cache[path] = img
    return _template_cache[path]


def _get_options_icon_template() -> Optional[np.ndarray]:
    return _get_template(_OPTIONS_ICON_TEMPLATE_PATH)


def _template_score_in_roi(frame: Optional[np.ndarray], roi_frac,
                           template_path: str) -> float:
    """Best TM_CCOEFF_NORMED match for a template inside a fractional ROI.

    Templates are 800x600-provenance and scaled by frame_width/800.  0.0 on
    an unusable frame or when cv2 / the asset is missing, so callers degrade
    safely.
    """
    if frame is None or frame.size == 0:
        return 0.0
    tmpl = _get_template(template_path)
    if tmpl is None:
        return 0.0
    import cv2 as cv
    crop = _crop_frac(frame, roi_frac)
    w = frame.shape[1]
    if w != _OPTIONS_ICON_TEMPLATE_WIDTH:
        scale = w / _OPTIONS_ICON_TEMPLATE_WIDTH
        tmpl = cv.resize(tmpl, (max(1, round(tmpl.shape[1] * scale)),
                                max(1, round(tmpl.shape[0] * scale))))
    if crop.shape[0] < tmpl.shape[0] or crop.shape[1] < tmpl.shape[1]:
        return 0.0
    return float(cv.matchTemplate(crop, tmpl, cv.TM_CCOEFF_NORMED).max())


def options_icon_score(frame: Optional[np.ndarray]) -> float:
    """Best template match for the Options phone inside the book's corner.

    High (>= ~0.78 measured, 0.96+ on the street) exactly when the phone
    occupies the book's slot -- i.e. when clicking BOOK_TOGGLE_FRAC would
    open Settings instead of the book.  0.0 on an unusable frame or when
    cv2 / the template asset is missing, so callers degrade safely.
    """
    return _template_score_in_roi(frame, OPTIONS_ICON_ROI_FRAC,
                                  _OPTIONS_ICON_TEMPLATE_PATH)


def detect_options_icon(frame: Optional[np.ndarray]) -> bool:
    """Is the Options phone parked in the book's corner slot?

    True means the game is not serving the book right now (battle forming /
    reward screen / NPC conversation / door transition) and clicking the
    corner is guaranteed wrong -- FM-43.
    """
    return options_icon_score(frame) >= OPTIONS_ICON_MATCH_THRESHOLD


def settings_page_score(frame: Optional[np.ndarray]) -> float:
    """Best template match for the Settings panel's blue close-X.

    The X is panel-anchored chrome, identical on every settings tab
    (GAMEPLAY / CONTROLS / AUDIO / VIDEO), so one template covers the whole
    panel.  0.0 on an unusable frame or when cv2 / the asset is missing.
    """
    return _template_score_in_roi(frame, SETTINGS_X_ROI_FRAC,
                                  _SETTINGS_X_TEMPLATE_PATH)


def detect_settings_page(frame: Optional[np.ndarray]) -> bool:
    """Is the Settings panel covering the screen?

    True means something clicked the Options phone (FM-43's aftermath -- a
    killed run, a pre-guard reset, the user) and left the panel up.  It never
    clears on its own and swallows the book clicks under it, so recovery must
    click its X (SETTINGS_CLOSE_FRAC) before the book can open.
    """
    return settings_page_score(frame) >= SETTINGS_X_MATCH_THRESHOLD


_book_icon_pairs: Optional[list] = None


def _book_icon_masked_templates() -> list:
    """[(template, mask), ...] for the closed and hover icons, cached.

    A template saved WITH an alpha channel (a transparent-background PNG of
    the icon) is used as-is: its alpha IS the mask, which beats any derived
    one -- especially around the anti-aliased rim.  For the plain-BGR
    harvests shipped today the masks are DERIVED at load time rather than
    shipped as assets, so re-harvesting a template cannot silently outdate
    its mask:

      * CLOSED -- foreground is everything far in colour from the border's
        median (the sandy street the golden was captured on): the green book,
        its yellow cover and the blue "?" survive, the floor does not.
      * HOVER -- only the saturated RED of the page-turn arrow.  The open
        book's white pages match any pale floor (paving, gazebo rails), so
        keeping them is what made the unmasked hover template score 0.88+ on
        frames with no icon at all; the arrow is the one feature nothing
        else in the corner ever draws.

    Empty when cv2 / the assets are unavailable -- the gate then degrades
    (see corner_serves_book).
    """
    global _book_icon_pairs
    if _book_icon_pairs is None:
        pairs = []
        try:
            import cv2 as cv

            def load_rgba(path):
                """(bgr, alpha_mask_or_None); alpha wins over derivation."""
                img = cv.imread(path, cv.IMREAD_UNCHANGED)
                if img is None or not img.size or img.ndim != 3:
                    return None, None
                if img.shape[2] == 4:
                    alpha = (img[:, :, 3] > 127).astype(np.uint8) * 255
                    return np.ascontiguousarray(img[:, :, :3]), alpha
                return img, None

            closed, closed_alpha = load_rgba(_BOOK_ICON_CLOSED_TEMPLATE_PATH)
            if closed is not None and closed_alpha is not None:
                pairs.append((closed, closed_alpha))
            elif closed is not None:
                border = np.concatenate([closed[0, :], closed[-1, :],
                                         closed[:, 0], closed[:, -1]])
                sand = np.median(border, axis=0)
                dist = np.linalg.norm(
                    closed.astype(np.float32) - sand[None, None, :], axis=2)
                mask = (dist > _BOOK_ICON_BG_COLOUR_DIST).astype(np.uint8) * 255
                mask = cv.morphologyEx(mask, cv.MORPH_OPEN,
                                       np.ones((3, 3), np.uint8))
                mask = cv.morphologyEx(mask, cv.MORPH_CLOSE,
                                       np.ones((5, 5), np.uint8))
                pairs.append((closed, mask))
            hover, hover_alpha = load_rgba(_BOOK_ICON_HOVER_TEMPLATE_PATH)
            if hover is not None:
                b = hover[:, :, 0].astype(np.int16)
                g = hover[:, :, 1].astype(np.int16)
                r = hover[:, :, 2].astype(np.int16)
                # "Red" written channel-explicitly: the template is loaded by
                # cv2 and is always BGR, unlike live frames.
                red = ((r > _BOOK_ICON_RED_MIN)
                       & (g < _BOOK_ICON_RED_OTHER_MAX)
                       & (b < _BOOK_ICON_RED_OTHER_MAX))
                mask = red.astype(np.uint8) * 255
                mask = cv.morphologyEx(mask, cv.MORPH_OPEN,
                                       np.ones((3, 3), np.uint8))
                # The red restriction survives an alpha channel: hover alpha
                # would keep the white pages, and pages-on-pale-floor is the
                # 0.88 false match the red mask exists to kill.  Alpha only
                # trims red pixels that are actually outside the icon.
                if hover_alpha is not None:
                    mask = cv.bitwise_and(mask, hover_alpha)
                pairs.append((hover, mask))
        except Exception:
            pairs = []
        _book_icon_pairs = pairs
    return _book_icon_pairs


def book_icon_score(frame: Optional[np.ndarray]) -> float:
    """Best masked match for the book icon in the corner, either state.

    The corner draws the icon CLOSED (green "?" book) or, whenever the mouse
    rests on it -- which the bot's own last click often leaves it doing --
    as the HOVER rollover (open white book, red page-turn arrow).  Both are
    "the book is being served; click here"; the max decides.  Score is
    1 - TM_SQDIFF_NORMED over each template's mask (1.0 = pixel-perfect);
    0.0 on an unusable frame or when cv2 / the assets are missing.
    """
    if frame is None or frame.size == 0:
        return 0.0
    pairs = _book_icon_masked_templates()
    if not pairs:
        return 0.0
    import cv2 as cv
    crop = _crop_frac(frame, BOOK_ICON_ROI_FRAC)
    w = frame.shape[1]
    best = 0.0
    for tmpl, mask in pairs:
        if w != _OPTIONS_ICON_TEMPLATE_WIDTH:
            scale = w / _OPTIONS_ICON_TEMPLATE_WIDTH
            size = (max(1, round(tmpl.shape[1] * scale)),
                    max(1, round(tmpl.shape[0] * scale)))
            tmpl = cv.resize(tmpl, size)
            mask = cv.resize(mask, size, interpolation=cv.INTER_NEAREST)
        if crop.shape[0] < tmpl.shape[0] or crop.shape[1] < tmpl.shape[1]:
            continue
        res = cv.matchTemplate(crop, tmpl, cv.TM_SQDIFF_NORMED, mask=mask)
        res = np.nan_to_num(res, nan=1.0, posinf=1.0, neginf=1.0)
        best = max(best, float(1.0 - res.min()))
    return best


def detect_book_icon(frame: Optional[np.ndarray]) -> bool:
    """Is the Shticker book icon positively drawn in its corner slot?"""
    return book_icon_score(frame) >= BOOK_ICON_MATCH_THRESHOLD


def book_icon_templates_available() -> bool:
    """Can the positive book-icon gate run at all (cv2 + at least one asset)?"""
    return bool(_book_icon_masked_templates())


def dismissable_screen(frame: Optional[np.ndarray]) -> Optional[tuple]:
    """Where to click to close whatever is covering the corner, or None.

    FM-92, and it is FM-43's aftermath one screen over.  Three live screens
    -- Daisy Gardens' Party Planner gazebo dialog, the Pet Shop's "Adopt a
    Doodle" panel, the Clothing Shop's dressing screen -- cover the HUD
    INCLUDING the book's corner slot, so :func:`corner_serves_book` refuses
    (rightly), the machine DEFERs (rightly, FM-58: nothing has been touched),
    and the anomaly re-fires for ever until ``lag_hold.DeferralWatch`` parks
    the run three minutes later reporting LAG.  It is not lag.  **A connection
    stall ends by itself and a panel does not**, which is exactly the
    distinction the Settings panel taught: *dismiss, do not wait out*.

    `indoor_ui.detect_cancel_button` is the reader and it deliberately does
    NOT name the screen -- it finds the game's one cancel control, the red
    disc with the white X, and hands back the point it is drawn at.  That is
    all a stuck reset needs, and it is POSITIVE evidence, which is the whole
    of FM-43: the click goes to a disc that was found, never to a remembered
    fraction.

    **THE TOON MUST BE IN THE WORLD**, and that gate is the one thing here
    that is not about NPCs at all.  The game draws the same red disc on the
    CLIENT's own modals -- *Your internet connection ... has been unexpectedly
    broken* offers OK and **Cancel**, and Cancel there quits to the launcher --
    and those screens belong to ``tools/run_bot_supervised``, which answers
    them by clicking the blue OK.  Nothing about the disc distinguishes the
    two; what does is that a client modal is drawn over a world that is no
    longer there, so the HUD is gone with it.  :func:`detect_options_icon` is
    already the calibrated reader for "the toon is in the world and something
    is covering the book" (FM-43), and it separates them cleanly: the three
    NPC panels score **0.70 / 0.82 / 0.95** against **0.02 / 0.06 / 0.10** for
    every recorded client modal, on a threshold of 0.65.  POSITIVE evidence
    again, so an unrecognised corner refuses rather than guesses.

    Imported lazily, so this module still costs nothing to import: `indoor_ui`
    pulls in cv2 and numpy at module scope, and by the time anything asks this
    question the corner templates have loaded cv2 anyway.  A missing reader
    (no cv2, no asset) answers None and the caller waits exactly as it did
    before this existed.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    if not detect_options_icon(frame):
        return None
    try:
        from ttbot.indoor import indoor_ui
        state = indoor_ui.detect_cancel_button(frame)
    except Exception:                              # pragma: no cover - safety
        return None
    return state.point if state.present else None


def corner_serves_book(frame: Optional[np.ndarray]) -> bool:
    """May the corner be clicked to OPEN the book on this frame?

    The positive rule: the book icon itself must template-match, in either
    its closed or hover state -- anything else in the slot (the Options
    phone, a door fade, a UI state no capture has shown) is not clicked,
    because an unconfirmed corner click is how the Settings panel gets
    opened in the first place (FM-43).  When the icon templates cannot be
    loaded the gate degrades to the old negative rule ("no Options phone
    detected"), never to a permanent refusal.
    """
    if book_icon_templates_available():
        return detect_book_icon(frame)
    return not detect_options_icon(frame)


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
        from ttbot.tasks.task_reader import RenderedLineReader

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


# How far the rendered candidate's width may sit from the strip's ink width
# before the scale is rejected.  This is what ANCHORS the search (see
# :func:`_scaled_line_score`): the strip's height is not trustworthy, its
# width is.
LOC_TMPL_WIDTH_BAND = (0.80, 1.30)


def _scaled_line_score(reader, strip: np.ndarray, text: str) -> float:
    """Whole-line match of ``text``, scaled to the strip's WIDTH not its height.

    ``RenderedLineReader.whole_line_score`` sizes its templates off the strip's
    HEIGHT (+/-16%), which assumes the strip's ink band spans the font's full
    ascender-to-descender extent.  On this box it does not, and that cost the
    reader every street it ever saw (FM-63, 2026-08-05).  The band splitter in
    :func:`_location_line_strips` cuts a row once its ink drops below 2% of the
    ROI width, and a descender's worth of ink is under that: "Playground"
    (two descenders, 0.032-0.048 per row) keeps its full 16-row band while
    "Silly Street" (one 'y', 0.008-0.016) is cut at the baseline and comes back
    12 rows tall.  The templates are then rendered a third too small, so the
    true text scored 0.311 and eighth -- behind "Elm Street" at 0.649 -- and the
    read was refused.  Measured over every distinct location box in
    ``recordings/`` (12 of them): "Playground" 0.928 x7, "Silly Street" 0.908,
    "Loopy Lane" 0.881, and the four estate boxes -- which are in no vocabulary
    and MUST be refused -- top out at 0.453, well under the 0.60 accept.
    Height-scaled, the two streets read 0.311 and 0.377.

    The width is trustworthy because the band is cropped to its ink COLUMNS,
    and a glyph's first and last column carry a full letter's ink where its
    top and bottom rows carry one stroke.  So: render once at a reference
    height, solve for the height that makes the template as wide as the
    strip's ink, and try a few scales either side of it.  Everything else --
    the coverage penalty, the padded TM_CCOEFF_NORMED match -- is
    ``whole_line_score``'s, unchanged.
    """
    import cv2 as cv
    from ttbot.tasks.task_reader import _pad_strip

    sh, sw = strip.shape[:2]
    ink_w = max(1, sw - 6)                 # the strip carries a 3 px pad
    ref_h = 20
    try:
        ref = reader.renderer.template(text, ref_h)
    except Exception:                       # pragma: no cover - no font
        return 0.0
    if ref.shape[1] <= 0:
        return 0.0
    ideal = ref_h * ink_w / ref.shape[1]
    # A band cut at the baseline is SHORTER than the font, never taller, so
    # leave room above the strip for a template the crop did not keep.
    padded = _pad_strip(strip, max(6, round(0.10 * sw)), py=max(4, sh // 2))
    lo, hi = LOC_TMPL_WIDTH_BAND
    best = 0.0
    seen: set[int] = set()
    for factor in (0.90, 0.95, 1.0, 1.05, 1.10):
        th = max(6, round(ideal * factor))
        if th in seen:
            continue
        seen.add(th)
        tpl = reader.renderer.template(text, th)
        ratio = tpl.shape[1] / ink_w
        if not (lo <= ratio <= hi):
            continue
        if tpl.shape[0] >= padded.shape[0] or tpl.shape[1] >= padded.shape[1]:
            continue
        score = float(
            cv.matchTemplate(padded, tpl, cv.TM_CCOEFF_NORMED).max()
        )
        # Same coverage penalty whole_line_score applies: a candidate that
        # explains only part of the line must not win on its perfect
        # sub-window.
        score *= min(1.0, tpl.shape[1] / ink_w) ** 0.5
        best = max(best, score)
    return best


def _best_two(reader, strip: np.ndarray,
              candidates: Sequence[str]) -> tuple[tuple[float, str], float]:
    """((best_score, best_text), runner_up_score) over whole-line matches."""
    best, best_text, second = 0.0, "", 0.0
    for cand in candidates:
        s = _scaled_line_score(reader, strip, cand)
        if s > best:
            best, second, best_text = s, best, cand
        elif s > second:
            second = s
    return (best, best_text), second


def read_location_by_template(
        frame: Optional[np.ndarray]) -> Optional[LocationReading]:
    """Template-match the "You are in:" box; None means "let OCR decide".

    **The playground line ARBITRATES the street line** (FM-83, 2026-08-07), and
    without that the reader loses whole zones. Line 2 was matched against all
    twenty streets at once, and at HUD size several of them are near-anagrams
    of each other: on a live map page plainly reading *Donald's Dock /
    Barnacle Boulevard* the winner was **"Baritone Boulevard" (0.7110)** over
    the truth (0.6099) -- a street belonging to Minnie's Melodyland, so the
    two lines then "disagreed" and the whole reading was refused, with line 1
    having read `Donald's Dock` at **0.7623** against a 0.4531 runner-up. A
    confident answer thrown away for want of a second one.

    Restricted to the read playground's own three streets, the truth wins at
    0.6099 with a 0.197 margin. That is the rule ``_snap_location`` (the OCR
    path) has always applied -- "prefer streets belonging to the resolved
    playground" -- and this path simply never had it. The unrestricted pass
    stays as the fallback for a line 1 that does not resolve, where a street
    naming its own playground is the only signal there is.

    Both lines resolving is still the good case. When only the PLAYGROUND
    does, a playground-only reading is returned rather than None: it cannot
    name a coordinate frame, and ``bot_init.location_graph_key(strict=True)``
    refuses to pretend otherwise, but "which hood is this, and can the bot
    work here at all" is the question a lost toon most needs answered.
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
    # Line 1 FIRST now: it is what narrows line 2's vocabulary from twenty
    # streets to three. Crop the shared prefix off, then match the names.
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

    def _line2(candidates):
        (score, text), second = _best_two(reader, strips[1], candidates)
        if (score < LOC_TMPL_LINE2_ACCEPT
                or score - second < LOC_TMPL_LINE2_MARGIN):
            return None, 0.0
        return text, score

    l2_text, l2_score = None, 0.0
    if pg_read is not None:
        l2_text, l2_score = _line2(
            list(vocab.STREETS.get(pg_read, ())) + [PLAYGROUND_WORD])
    if l2_text is None:
        # No playground to narrow with (or its own streets did not match):
        # ask the whole vocabulary, exactly as before.
        l2_text, l2_score = _line2(
            list(vocab.ALL_STREETS) + [PLAYGROUND_WORD])

    if l2_text is None:
        if pg_read is None:
            return None
        # PLAYGROUND ONLY. Deliberately not in_playground: the second line was
        # not read, so whether the toon is in the hub or on one of its streets
        # is exactly what is unknown.
        return LocationReading(pg_read, None,
                               f"{LOCATION_PREFIX} {pg_read} / ?",
                               float(pg_score), in_playground=False)

    in_pg = l2_text == PLAYGROUND_WORD
    street = None if in_pg else l2_text
    owner = None
    if street is not None:
        owner = next((pg for pg, streets in vocab.STREETS.items()
                      if street in streets), None)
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
            # One engine per process: task_reader.PaddleOcrReader builds an
            # identically-configured PaddleOCR (same flags, same oneDNN
            # opt-out), and each build costs many seconds plus its own model
            # memory -- paid, when lazy, inside an open-book blind window.
            # Sharing it also means navigate_mission's startup warm-up covers
            # this fallback. Import deferred, as everything heavy here is.
            from ttbot.tasks.task_reader import PaddleOcrReader
            cls._engine = PaddleOcrReader._get_engine()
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
            # shared_predict, not a bare predict: serialized on the same lock
            # as the task reader's calls, since it is the same engine.
            from ttbot.tasks.task_reader import PaddleOcrReader
            results = PaddleOcrReader.shared_predict(bgr)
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
                  ocr: Optional[PaddleLocationOcr] = None,
                  *, use_default_ocr: bool = True
                  ) -> Optional[LocationReading]:
    """Read the "You are in:" box off a map-page frame.

    Template matching first (:func:`read_location_by_template` -- the box is a
    closed vocabulary in a rendered font, and matching it costs milliseconds
    where PaddleOCR costs seconds plus a many-second first-call engine build);
    the OCR runs only for whatever the templates refuse.

    ``use_default_ocr=False`` keeps the shared paddle engine out of the
    fallback entirely: only an EXPLICITLY injected ``ocr`` may then be
    consulted.  This is what the return-to-playground flow passes -- a reset
    tolerates an unresolved location (it parks unlocalized, FM-10, the same
    thing a paddle-less install always did), so seconds of OCR mid-recovery
    buy it nothing.  Callers whose whole *output* is the location (INIT's
    ``survey_book``, the CLI) keep the default fallback.

    Returns None if the templates refused AND no OCR backend is available
    (not installed, or barred by ``use_default_ocr=False``) or the frame is
    empty; otherwise a :class:`LocationReading` (possibly with unresolved
    fields if the text could not be snapped).
    """
    if frame is None or frame.size == 0:
        return None
    loc = read_location_by_template(frame)
    if loc is not None:
        return loc
    if ocr is None:
        if not use_default_ocr:
            return None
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
      * ``ocr`` -- an OPTIONAL location OCR backend.  The reset flow reads the
        location by template matching and consults an OCR backend only when one
        is explicitly injected here (tests, the CLI); it never builds the
        shared paddle engine itself (``read_location``'s
        ``use_default_ocr=False``).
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
        # How long the BLOCKING flow may wait for the book icon to be
        # confirmed in its corner (FM-43) before giving up -- a blocking call
        # must return.  Generous: a forming battle's pre-fight window is what
        # this waits out.  The tick-based BookResetMachine deliberately does
        # NOT use it: its hold is indefinite, since whatever hid the icon
        # resolves through its own detector's channel.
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
            self.log(f"click {label} at screen=({sx},{sy})")
            # A refused click is a click that did not land, which every caller
            # here already retries. Only the pyautogui backend can refuse (its
            # screen-corner fail-safe); the posted backend cannot.
            if not input_backends.current().click(sx, sy):
                self.log(f"click {label} REFUSED - the pointer is in a screen corner")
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
        """Refuse to click the corner until the book icon is CONFIRMED there.

        Positive template confirmation (:func:`corner_serves_book`): the icon
        must match in its closed or hover state.  The game hides it -- and
        slides the Options phone into its slot -- whenever it will not serve
        the book (battle forming, reward screen, NPC conversation, door
        transition), and clicking anything unconfirmed there opens Settings,
        FM-43.  Waiting is the only correct answer: the icon returns on its
        own when the game gives the book back.  Returns False when it never
        does.
        """
        if self.dry_run:
            return True
        frame = self.capture_fn()
        if corner_serves_book(frame):
            return True
        why = ("Options phone in the book corner (battle forming?)"
               if detect_options_icon(frame)
               else "book icon not confirmed in its corner")
        self.log(f"{why}: waiting for the book to come back")
        deadline = self.time_fn() + self.options_wait_timeout
        while self.time_fn() < deadline:
            self.sleep_fn(self.poll_interval)
            if corner_serves_book(self.capture_fn()):
                return True
        self.log("FAILED: the book icon never came back to its corner")
        return False

    def dismiss_settings_page(self) -> bool:
        """Close a lingering Settings panel by clicking its X.

        The panel is where a confused run ends up once something has clicked
        the Options phone (FM-43's aftermath), and it never clears on its own
        -- it swallows every book click under it, so INIT and every reset
        stall until it is dismissed.  Checked and closed BEFORE the corner
        guard: with the panel up, waiting on the corner answers nothing.
        Returns False when the panel refuses to close.
        """
        if self.dry_run:
            return True
        if not detect_settings_page(self.capture_fn()):
            return True
        self.log("Settings panel is open (something clicked the Options "
                 "phone?): clicking its close X")
        return self._click_until(
            SETTINGS_CLOSE_FRAC, "close Settings",
            lambda f: not detect_settings_page(f))

    def open_book(self) -> bool:
        # Already open?  Then the corner draws the open-book art, which the
        # positive icon gate deliberately does not know -- skip the guards,
        # there is nothing to click.
        if not self.dry_run and detect_book_state(self.capture_fn()).is_open:
            return True
        if not self.dismiss_settings_page():
            return False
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

    def _read_location(self, frame: np.ndarray) -> Optional[LocationReading]:
        """The reset flow's location read: templates, plus ONLY an injected ocr.

        Never builds the default paddle engine (``use_default_ocr=False``): a
        reset tolerates an unresolved location -- it parks unlocalized exactly
        as a paddle-less install always did (FM-10) -- so the fallback's
        seconds-per-read mid-recovery bought nothing.  Tests and the CLI that
        WANT an OCR fallback inject one via the ``ocr`` ctor argument.
        """
        loc = read_location(frame, self.ocr, use_default_ocr=False)
        if loc is None or not loc.resolved:
            self.log("location: templates could not read the map page "
                     "(the reset path never runs OCR)")
        return loc

    def read_location_via_book(self) -> Optional[LocationReading]:
        """Open -> map page -> read location -> close, WITHOUT teleporting."""
        if not self.goto_map_page():
            return None
        loc = self._read_location(self.capture_fn())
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
        location = self._read_location(self.capture_fn())
        if self.needs_go_home_first():
            self.log("no Back to Playground button (already in a playground): "
                     "going Home first")
            if not self.click_go_home():
                return BookResetResult(False, False, True, location,
                                       "already in a playground and Go Home "
                                       "did not teleport")
            # Past this point the toon IS at the estate, and every way out of
            # here that is not a confirmed teleport leaves it there (FM-55).
            went_home = True
            if not self.wait_for_zone_loaded():
                return BookResetResult(False, False, True, location,
                                       "estate never finished loading",
                                       at_estate=True)
            if self.home_settle > 0 and not self.dry_run:
                self.sleep_fn(self.home_settle)
            if not self.goto_map_page():
                return BookResetResult(False, False, True, location,
                                       "could not reach map page after Go Home",
                                       at_estate=True)
        else:
            went_home = False
        teleport = self.click_back_to_playground()
        detail = ("teleport initiated" if teleport
                  else "clicked Back to Playground; blackout not confirmed")
        return BookResetResult(teleport, teleport, True, location, detail,
                               at_estate=went_home and not teleport)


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

    **Then it reads the map page AGAIN, on the far side** (``verify_landing``,
    stages LAND_LOAD -> OPEN -> MAP_TAB -> READ -> LAND_CLOSE).  The blackout
    proves a teleport STARTED and nothing else; where it ended used to be
    inferred from the reading taken before the click, on the rule that "Back to
    Playground goes to the playground of the zone you are in".  That rule is
    true for an ordinary graphed street and false in the two cases a reset is
    most often escaping: the Go Home detour deliberately lands somewhere the
    pre-teleport reading does not name (FM-66 -- it is taken BECAUSE the
    original zone's playground is unusable), and a toon that arrived by a
    tunnel nobody planned was never where the runner thought it was to begin
    with.  The book is the bot's only sensor for "which zone is this", so the
    honest answer is to ask it once more rather than to reason about it.

    The pass is bounded (``LANDING_BUDGET_S``) and every failure inside it is
    NON-fatal: the teleport has already succeeded, so a landing that will not
    read finishes successfully with ``landing=None`` and the caller falls back
    to the old prediction.  It must never turn a completed reset into a failed
    one.

    ``read_only`` is the same machine with the button left unclicked: OPEN ->
    MAP_TAB -> READ -> LAND_CLOSE, reporting the reading as ``landing``.  It
    exists so a caller that has just been relocated by something it did not
    plan can ask *where am I* without also being teleported to a playground for
    the answer.

    OPEN also owns two guards against the Options phone (FM-43).  The corner
    is clicked only once the book icon is POSITIVELY confirmed there
    (:func:`corner_serves_book` -- closed or hover template); anything else in
    the slot holds the reset INDEFINITELY, because the game hides the icon
    exactly while something another detector owns is happening (a battle
    forming, a door or tunnel transition, the reward screen) and that other
    channel is what resolves the hold -- escalating on a timer would fire at
    precisely the moments patience fixes for free.  The one actionable
    exception is a **Settings panel already covering the screen** -- the
    aftermath of something having clicked that phone; it never clears on its
    own -- which detours through the SETTINGS stage: click the panel's blue
    close X (``SETTINGS_CLOSE_FRAC``) until the panel is gone, then retry the
    book.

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

    **PAST THE GO HOME CLICK THIS MACHINE IS COMMITTED**, and the detour is
    where that stops being obvious: the toon is between two zones, the corner
    serves no book precisely BECAUSE the reset is working, and the handler may
    have rebuilt the machine around the journey (its estate retry).  So
    ``_went_home`` is seeded from the constructor and counts against
    ``untouched``, which is what keeps a rebuilt machine from handing the tick
    back mid-teleport; the indefinite hold that replaces the hand-back is
    bounded by ``ESTATE_BUDGET_S``, because at the estate there is nothing to
    hand back TO and nothing else counting the seconds.  See
    ``GO_HOME_BLACKOUT_S`` for the 60 ms that started all of it.

    **Unless the caller vouched the toon was already relocated**
    (``allow_in_place``): a battle RUN drops the toon in the playground the
    reset is trying to reach, so the Go Home -> estate -> Back to Playground
    round trip spends the better part of a minute teleporting the toon to
    where it is standing.  With the flag armed AND the location read
    positively naming the playground hub (``LocationReading.in_playground`` --
    the missing button alone is not proof, a misdetected button must degrade
    to the old detour), READ goes to CLOSE instead: shut the book and finish
    successfully in place (``BookResetResult.in_place``).  The flag is opt-in
    per reset and granted only for causes where the game itself moved the toon
    (see :class:`BookResetHandler.IN_PLACE_CONTEXTS`), because an in-place
    reset changes nothing physical: granted to a WEDGED toon it would
    "complete" without freeing it and loop the stall watchdog forever.
    """

    BUSY = "BUSY"
    DONE = "DONE"
    # "I cannot start and I have touched nothing" -- see advance()'s OPEN
    # stage and HandlerResult.DEFER. Only ever returned from OPEN with the
    # book still closed; once anything has been clicked the machine holds.
    DEFER = "DEFER"

    OPEN, MAP_TAB, READ, BACK = "open", "map-tab", "read", "back"
    GO_HOME, HOME_LOAD = "go-home", "home-load"
    SETTINGS = "settings-x"
    # Some screen this machine cannot name is over the corner and it is
    # carrying a cancel disc: click the disc (FM-92, :func:`dismissable_screen`).
    DISMISS = "dismiss"
    CLOSE = "close-book"

    # How many times ONE reset episode may try that.  A bound rather than a
    # budget: a dismiss that works is followed by a corner that serves the
    # book, so the only way to spend this is to be clicking something that is
    # not closing anything -- a panel with a decorative disc, or a false
    # positive.  Counted over the JOURNEY, not the object, for the reason
    # ``at_estate`` exists: ``BookResetHandler`` drops the machine on every
    # DEFER, so a per-machine counter would reset once a second and never
    # bound anything.  Each entry is itself worth up to ``retries`` clicks.
    MAX_DISMISSALS = 3
    # The landing pass: wait out the teleport, then re-run OPEN -> MAP_TAB ->
    # READ over the DESTINATION and close the book again.
    LAND_LOAD, LAND_CLOSE = "land-load", "land-close"

    # How long the landing pass may take before it gives up and reports the
    # teleport with no confirming read.  A bound, not a budget: the teleport
    # has already succeeded by then, so every second spent here is spent on an
    # answer the reset can do without -- and the OPEN stage's corner guard
    # holds INDEFINITELY by design, which is right for a reset that has not
    # started and wrong for a read that is only confirming one.
    LANDING_BUDGET_S = 30.0

    # How long the Go Home CLICK may take to produce its teleport blackout.
    #
    # MEASURED, and the old value was a CLICK-SETTLING budget spent on a ZONE
    # TELEPORT.  Over the three Go Home detours on disk -- three separate live
    # runs of 2026-08-09 (``recordings/20260809-114724-flight``,
    # ``-120901-flight``, ``-121616-flight``) -- the blackout arrives
    # **5.67 / 5.70 / 5.69 s** after the LAST frame of the map page, i.e. after
    # the tick that read the page and before the tick that clicked the button.
    # Against ``step_timeout`` 6.0 that is a margin of at most 0.3 s on a loop
    # whose own perf line reports a worst tick of 466 ms, so which side of the
    # deadline the blackout lands on is a COIN FLIP -- which is exactly what
    # "sometimes the detour works and often it does not" looked like from
    # outside.  Losing the flip finished the machine with "already in a
    # playground and Go Home did not teleport" while the toon was mid-teleport;
    # see the estate guards below for what that then cost.
    #
    # 20 s is 3.5x the measured wait and still well under the
    # ``zone_load_timeout`` the module already spends on the load that FOLLOWS
    # this blackout.  What the extra patience costs is a Go Home click that
    # genuinely missed, which is bounded by this same deadline and handled by
    # the estate retry either way.
    GO_HOME_BLACKOUT_S = 20.0

    # How long the corner may refuse to serve the book AT THE ESTATE before the
    # machine gives up on it.  The pre-Go-Home hold is deliberately indefinite
    # (FM-58 hands that tick back instead), but once Go Home has been clicked
    # there is nothing to hand back TO: the toon is at its estate, no mission
    # leg plans there, and a hold emits no deferral, so ``DeferralWatch`` --
    # the run's other end-of-patience clock -- never sees it.  Without a bound
    # here a corner that never comes back is a run that never ends.
    #
    # 60 s against a measured 2.06 s from the teleport blackout to the corner
    # serving the book again on the estate side (``20260809-114724-flight``:
    # black at t=114779.67, ``corner_serves_book`` True at 114781.73).  The
    # whole detour is therefore bounded by
    # ``(MAX_ESTATE_RETRIES + 1) x ESTATE_BUDGET_S`` before the handler
    # escalates and the runner goes to FAILED.
    ESTATE_BUDGET_S = 60.0

    def __init__(self, actions: "BookResetActions", *, time_fn=None,
                 allow_in_place: bool = False,
                 force_go_home: bool = False,
                 verify_landing: bool = True,
                 at_estate: bool = False,
                 dismissals: int = 0,
                 read_only: bool = False) -> None:
        self.a = actions
        self.allow_in_place = allow_in_place
        # Re-read the map page once the destination has drawn, and report THAT
        # as the landing (see BookResetResult.landing).  Off restores the old
        # "finish at the blackout and infer where we must be" behaviour.
        self.verify_landing = verify_landing
        # READ THE LOCATION AND TELEPORT NOWHERE: open -> map page -> read ->
        # close, reported as a BookResetResult whose ``landing`` is the reading.
        # This is the whole machine minus the button, and it exists because the
        # book is the bot's ONLY sensor for "which zone am I in" -- a caller
        # that has just been relocated by something it did not plan (a tunnel
        # walked into by accident) needs the answer without also being
        # teleported to a playground for it.  Tick-based like everything else
        # here, so it never freezes the mission loop.
        self.read_only = read_only
        # Take the ESTATE route even though Back to Playground is drawn.
        # "Back to playground" means the playground of the zone you are IN, so
        # in a zone the bot cannot work from -- Goofy Speedway, live
        # 2026-08-05 -- it is a no-op that lands the toon exactly where it
        # already was. Go Home goes to the toon's ESTATE, and the ordinary
        # reset from there returns it to its own playground, which is the only
        # route out that does not need a graph (FM-66).
        self.force_go_home = force_go_home
        self._time_fn = time_fn or actions.time_fn
        self._stage = self.OPEN
        self._attempts = 0
        self._deadline: Optional[float] = None
        self._clicked_back = False
        self._clicked_home = False
        self._settle_until: Optional[float] = None
        # Since when the corner has failed to confirm the book icon (FM-43);
        # None while it is confirmed.  Deliberately NOT cleared by
        # _reset_stage: it tracks the corner, not the stage.  The hold it
        # times is INDEFINITE -- the game hides the icon exactly while
        # something another detector owns is happening -- so this exists only
        # to timestamp the periodic "still waiting" log.
        self._options_since: Optional[float] = None
        self._corner_log_at: float = 0.0
        # Journey-level (survive _reset_stage): the Go Home detour is one-shot,
        # and whether the button was drawn is the useful half of a failure.
        #
        # ``at_estate`` SEEDS it, which is what makes a machine REBUILT
        # mid-detour honest about the game it inherits.  A caller that already
        # clicked Go Home (BookResetHandler's estate retry) is handing over a
        # toon at its estate, not a fresh screen: seeding this keeps the machine
        # out of ``untouched`` -- so its corner guard HOLDS instead of handing
        # the tick back mid-teleport -- keeps READ from taking the one-shot
        # detour a second time, and makes every failure it can report carry
        # ``at_estate``, which is the only thing that says where the toon
        # actually is.
        self._went_home = bool(at_estate)
        # How many screens this EPISODE has already tried to click away
        # (FM-92).  Seeded like ``at_estate`` and for the identical reason:
        # the handler drops the machine on every DEFER, so the count has to
        # travel with the journey or it is no bound at all.
        self.dismissals = int(dismissals)
        self._saw_back_button = True
        # The landing pass is running (OPEN/MAP_TAB/READ are being re-run over
        # the DESTINATION, not the origin), and when it must give up.
        self._landing_pass = False
        self._landing_deadline: Optional[float] = None
        # Outputs (mirror run_book_reset's BookResetResult fields).
        self.book_opened = False
        self.location: Optional[LocationReading] = None
        self.landing: Optional[LocationReading] = None
        self.teleport_initiated = False
        self.result: Optional[BookResetResult] = None

    @property
    def untouched(self) -> bool:
        """True while the machine has changed nothing about the game.

        The precondition for DEFER (HandlerResult.DEFER): still at OPEN, the
        book never opened, not even a corner click issued and awaiting
        confirmation, and no Go Home behind us.  Once any of those is false the
        reset owns screen state -- most sharply an OPEN book covering the F1
        panel, or a teleport it started and the runner cannot see -- and handing
        the tick back would drive the toon blind.

        **THE GO HOME CLAUSE IS ABOUT A MACHINE THAT IS NOT THE ORIGINAL ONE.**
        A machine reaches its second OPEN pass with ``book_opened`` already
        True, so the first three clauses covered it for as long as the detour
        ran in ONE machine.  It does not: ``BookResetHandler``'s estate retry
        REBUILDS the machine, and a rebuilt one has ``book_opened`` False and
        ``_attempts`` 0 -- untouched by its own reckoning, on a screen the
        episode has already teleported.  That is what put a live run back into
        DRIVING 60 ms before the Go Home blackout landed (2026-08-09; see
        GO_HOME_BLACKOUT_S for the 60 ms).  ``_went_home`` is seeded from the
        constructor for exactly this, so the question is asked of the JOURNEY
        rather than of the object.
        """
        return (
            self._stage == self.OPEN
            and not self.book_opened
            and self._attempts == 0
            and not self._went_home
        )

    # -- stage helpers -----------------------------------------------------

    def _reset_stage(self) -> None:
        self._attempts = 0
        self._deadline = None
        self._clicked_back = False
        self._clicked_home = False
        self._settle_until = None

    def _finish(self, result: BookResetResult) -> str:
        # One place, because there are five ways out of the estate stages and
        # any of them forgetting would be the whole bug back (FM-55).  A
        # CONFIRMED teleport out clears it: the toon left.
        if self._went_home and not result.teleport_initiated:
            result = replace(result, at_estate=True)
        self.result = result
        return self.DONE

    def _finish_landing(self, why: str) -> str:
        """End a landing pass that could not confirm where the toon landed.

        THE TELEPORT ALREADY HAPPENED, so this is never a failed reset: the
        book is back, the toon is in a playground, and the only thing missing
        is the confirming read.  Reporting failure here would send the runner
        into ``_fail("reset failed")`` over an optional extra.  So it finishes
        successfully with ``landing=None`` and the caller falls back to the
        pre-teleport prediction, which is what it used before this pass existed.
        """
        self.a.log(f"landing read: {why} - falling back to the reading taken "
                   "before the teleport")
        return self._finish(BookResetResult(
            True, True, True, self.location,
            f"returned to playground; landing unconfirmed ({why})"))

    def _landing_expired(self, now: float) -> bool:
        return (
            self._landing_pass
            and self._landing_deadline is not None
            and now >= self._landing_deadline
        )

    def _estate_hold_expired(self, now: float) -> bool:
        """Has the corner refused the book AT THE ESTATE for too long?

        Clocked off ``_options_since``, which is the current UNBROKEN hold (it
        is cleared the moment the corner serves again), so a client that
        flickers the icon is a client that is alive and gets the patience back.
        Only after Go Home, where the hold is indefinite and nothing else is
        counting -- see ESTATE_BUDGET_S.
        """
        return (
            self._went_home
            and self._options_since is not None
            and now - self._options_since >= self.ESTATE_BUDGET_S
        )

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
                book_open = detect_book_state(frame).is_open
                if not book_open and detect_settings_page(frame):
                    # The Settings panel is already up (FM-43's aftermath) and
                    # never clears on its own: dismissing it is actionable
                    # where waiting on the corner is not, so it is checked
                    # first.
                    self.a.log("Settings panel is open (something clicked the "
                               "Options phone?): clicking its close X")
                    self._stage = self.SETTINGS
                    self._reset_stage()
                    return self.BUSY
                if not book_open and not corner_serves_book(frame):
                    # SOMETHING IS OVER THE CORNER AND IT HAS A WAY OUT ON IT.
                    # Checked here rather than beside the Settings branch on
                    # purpose: a corner that DOES serve the book needs no
                    # detour, so this costs nothing on the happy path and its
                    # false-positive population is only the frames where the
                    # reset is already stuck.  Dismissing is actionable where
                    # waiting is not -- the Settings panel's lesson (FM-43)
                    # applied to the three NPC screens of FM-92, none of which
                    # ever clears on its own.
                    if self.dismissals < self.MAX_DISMISSALS:
                        point = dismissable_screen(frame)
                        if point is not None:
                            self.dismissals += 1
                            self.a.log(
                                "a screen I cannot name is covering the book's "
                                f"corner and has a cancel button at {point}: "
                                f"clicking it ({self.dismissals}/"
                                f"{self.MAX_DISMISSALS})")
                            self._stage = self.DISMISS
                            self._reset_stage()
                            return self.BUSY
                    # The book icon is not CONFIRMED in its corner (positive
                    # template match, closed or hover state).  Clicking anyway
                    # is FM-43, so the reset cannot start -- but it must not
                    # WAIT here either, which is what it used to do
                    # indefinitely.  The game hides the icon exactly while
                    # something else owns the toon (a battle forming, a tunnel
                    # or door transition, the reward screen), and the runner's
                    # RESET state polls no detectors and cannot enter BATTLE:
                    # a fight that started during that hold was never fought.
                    # So DEFER -- nothing has been clicked, so nothing is lost
                    # by giving the tick back to the state that can observe.
                    # (Movement input is ignored in every one of those states,
                    # which is what makes handing back safe; the exception is
                    # this template's own miss-safe false negatives, where the
                    # toon really can move and really should keep driving.)
                    if self._options_since is None:
                        self._options_since = now
                        self._corner_log_at = now
                        why = ("Options phone in the book corner (battle "
                               "forming?)" if detect_options_icon(frame)
                               else "book icon not confirmed in its corner")
                        self.a.log(f"{why}: the book cannot be opened yet")
                    if self._landing_expired(now):
                        # The landing pass does not get the indefinite hold
                        # below: the reset it is confirming has already
                        # succeeded, and waiting forever for an optional read
                        # keeps the runner in RESET, where it polls no
                        # detectors and cannot enter BATTLE.
                        return self._finish_landing(
                            "the book icon never came back after the teleport")
                    if self._estate_hold_expired(now):
                        # AT THE ESTATE the hold below is not indefinite, and
                        # it is the one place a bound is load-bearing: there is
                        # nothing to hand the tick back to, and a hold emits no
                        # deferral, so the run's other patience clock never sees
                        # it.  Failing here is what lets the handler retry the
                        # reset from the estate and, once that is spent,
                        # escalate with the toon's real whereabouts attached
                        # (``_finish`` stamps ``at_estate``).
                        return self._finish(BookResetResult(
                            False, False, self.book_opened, self.location,
                            "the book icon never came back at the estate "
                            f"({self.ESTATE_BUDGET_S:.0f}s)"))
                    if self.untouched:
                        # Nothing clicked, nothing opened, nowhere teleported:
                        # safe to hand back.
                        return self.DEFER
                    # The machine has already touched the game -- a corner
                    # click awaiting confirmation, or the second OPEN pass
                    # after the Go Home detour teleported the toon to the
                    # estate (whether that pass runs in THIS machine or in one
                    # the handler rebuilt around the same journey -- see
                    # ``untouched``).  There is no earlier state to hand back
                    # TO, so this keeps the old indefinite hold, logged every
                    # ~30 s so it never reads as a hang.
                    if now - self._corner_log_at >= 30.0:
                        self._corner_log_at = now
                        self.a.log("still waiting for the book icon "
                                   f"({now - self._options_since:.0f}s)")
                    return self.BUSY
                self._options_since = None
            step = self._click_until_step(
                BOOK_TOGGLE_FRAC, "open book",
                lambda f: detect_book_state(f).is_open, now)
            if step == "failed":
                if self._landing_pass:
                    return self._finish_landing("could not re-open the book")
                return self._finish(BookResetResult(
                    False, False, False, None, "could not open book"))
            if step == "next":
                self.book_opened = True
                self._stage = self.MAP_TAB
                self._reset_stage()
            return self.BUSY

        if self._stage == self.SETTINGS:
            # Click the Settings panel's X until the panel is gone, then try
            # the book again.  Bounded like every other click stage: a panel
            # that refuses to close exhausts retries -> escalate, because the
            # game is in a state no reset click can fix.
            step = self._click_until_step(
                SETTINGS_CLOSE_FRAC, "close Settings",
                lambda f: not detect_settings_page(f), now)
            if step == "failed":
                return self._finish(BookResetResult(
                    False, False, False, None,
                    "Settings panel would not close"))
            if step == "next":
                self._stage = self.OPEN
                self._reset_stage()
            return self.BUSY

        if self._stage == self.DISMISS:
            # Click the cancel disc until it is gone, then go back and ask the
            # corner again -- which is the whole errand: this stage owns no
            # opinion about what it just closed.
            frame = self.a.capture_fn()
            point = None if self.a.dry_run else dismissable_screen(frame)
            if point is None:
                # Gone (or dry-run, which has no live game to close).  Note the
                # absence of a "did it work" test: the corner gate is that
                # test, one stage along, and it is the only one that matters.
                self._stage = self.OPEN
                self._reset_stage()
                return self.BUSY
            fh, fw = frame.shape[:2]
            frac = (point[0] / float(fw), point[1] / float(fh))
            step = self._click_until_step(
                frac, "dismiss the screen over the book corner",
                lambda f: dismissable_screen(f) is None, now)
            if step == "failed":
                # A disc that will not go is NOT a failed reset -- unlike the
                # Settings panel, whose X is a fixed, certain piece of chrome,
                # this one may be a false positive, and failing a reset over
                # one would be worse than the wait it replaces.  Fall back to
                # the corner guard and behave exactly as before FM-92; the
                # attempt is already counted, so the bound still holds.
                self.a.log("that screen would not close: back to waiting for "
                           "the book icon")
                self._stage = self.OPEN
                self._reset_stage()
                return self.BUSY
            if step == "next":
                self._stage = self.OPEN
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
                if self._landing_pass:
                    return self._finish_landing("could not reach the map page")
                return self._finish(BookResetResult(
                    False, False, True, None, "could not reach map page"))
            if step == "next":
                self._stage = self.READ
                self._reset_stage()
            return self.BUSY

        if self._stage == self.READ:
            frame = self.a.capture_fn()
            if self._landing_pass:
                # The destination's own map page: this is the ANSWER, not a
                # prediction, so it is kept whether or not the pre-teleport
                # reading resolved -- the whole point is that the two can
                # legitimately disagree (the Go Home detour lands somewhere
                # else on purpose).  An unresolved read leaves ``landing``
                # None and the caller falls back, as before.
                fresh = self.a._read_location(frame)
                if fresh is not None and fresh.resolved:
                    self.landing = fresh
                    self.a.log(f"landed in {fresh.where}")
                self._stage = self.LAND_CLOSE
                self._reset_stage()
                return self.BUSY
            if self.read_only:
                # Nowhere to teleport to: the reading IS the errand.  Reported
                # as ``landing`` too, so one caller-side rule ("prefer the
                # landing") covers both machines.
                fresh = self.a._read_location(frame)
                if fresh is not None and fresh.resolved:
                    self.location = fresh
                    self.landing = fresh
                self._stage = self.LAND_CLOSE
                self._reset_stage()
                return self.BUSY
            # Second pass (post-Go-Home) reads the ESTATE, which snaps onto no
            # playground: keep the reading taken before the detour, which names
            # the playground the toon was in -- and is where the book's own
            # "Back to Playground" returns it to.
            if self.location is None or not self.location.resolved:
                fresh = self.a._read_location(frame)
                if fresh is not None:
                    self.location = fresh
            self._saw_back_button = \
                detect_book_state(frame).has_back_to_playground
            if (not self._saw_back_button or self.force_go_home) \
                    and not self._went_home:
                loc = self.location
                if (self.allow_in_place and loc is not None
                        and loc.resolved and loc.in_playground
                        and not self.force_go_home):
                    # The caller vouched the game already relocated the toon
                    # (a battle RUN, a return leg) and the map page agrees on
                    # BOTH channels -- no button to go "back" with, and a
                    # location read that positively names the playground hub.
                    # Teleporting would move the toon to where it is standing;
                    # closing the book IS the reset.
                    self.a.log(f"map page reads {loc.where}: already in the "
                               "playground - closing the book in place")
                    self._stage = self.CLOSE
                else:
                    self.a.log(
                        "going Home first: "
                        + ("this zone's playground is not one the bot can "
                           "work from" if self.force_go_home else
                           "no Back to Playground button (already in a "
                           "playground)")
                    )
                    self._stage = self.GO_HOME
            else:
                self._stage = self.BACK
            self._reset_stage()
            return self.BUSY

        if self._stage == self.CLOSE:
            # In-place finish: the toon is already in the playground, so the
            # only work left is taking the book off the screen (an open book
            # covers the F1 panel, and the runner parks on this DONE expecting
            # to see coordinates again).  A book that will not close is a
            # failure, not a shrug: finishing "successfully" with the panel
            # covered strands the resume blind, while the escalation path
            # re-runs a reset that still knows how to Go Home.
            step = self._click_until_step(
                BOOK_TOGGLE_FRAC, "close book",
                lambda f: not detect_book_state(f).is_open, now)
            if step == "failed":
                return self._finish(BookResetResult(
                    False, False, True, self.location,
                    "already in the playground but the book would not close"))
            if step == "next":
                return self._finish(BookResetResult(
                    True, False, True, self.location,
                    "already in the playground - no teleport needed",
                    in_place=True,
                    # Nothing moved, and the read that authorised the in-place
                    # finish was taken where the toon is STANDING -- so it is
                    # a landing observation in every sense that matters.
                    landing=self.location))
            return self.BUSY

        if self._stage == self.LAND_LOAD:
            # Wait out the teleport blackout; the destination has drawn once
            # the frame is not black.  NO fixed settle after it, unlike
            # HOME_LOAD: the OPEN stage's corner guard is a strictly better
            # one, because it waits for POSITIVE evidence that the game will
            # serve the book (FM-43's icon match) rather than for a duration
            # somebody guessed.  The landing budget is what bounds it.
            if self.a.dry_run:
                self._stage = self.OPEN
                self._reset_stage()
                return self.BUSY
            if is_black_screen(self.a.capture_fn()):
                if now >= (self._deadline or now):
                    return self._finish_landing(
                        "the destination never finished loading")
                return self.BUSY
            self._stage = self.OPEN
            self._reset_stage()
            return self.BUSY

        if self._stage == self.LAND_CLOSE:
            # An open book covers the F1 panel and the runner parks on this
            # DONE expecting to see coordinates again, so the read is not over
            # until the book is shut.
            step = self._click_until_step(
                BOOK_TOGGLE_FRAC, "close book",
                lambda f: not detect_book_state(f).is_open, now)
            if step == "failed":
                if self.read_only:
                    return self._finish(BookResetResult(
                        False, False, True, self.location,
                        "read the location but the book would not close"))
                return self._finish_landing(
                    "the book would not close after the teleport")
            if step == "next":
                if self.read_only:
                    where = (self.location.where if self.location
                             else "an unreadable location")
                    return self._finish(BookResetResult(
                        True, False, True, self.location,
                        f"read the map page: {where}",
                        landing=self.landing))
                where = (self.landing.where if self.landing
                         else "an unreadable location")
                return self._finish(BookResetResult(
                    True, True, True, self.location,
                    f"returned to playground; landed in {where}",
                    landing=self.landing))
            return self.BUSY

        if self._stage == self.GO_HOME:
            if not self._clicked_home:
                self.a._click(GO_HOME_FRAC, "Go Home")
                self._clicked_home = True
                self._went_home = True
                # A ZONE TELEPORT, not a click settling: GO_HOME_BLACKOUT_S,
                # measured, where this used to spend ``step_timeout`` and lose
                # the race by 60 ms.
                self._deadline = now + self.GO_HOME_BLACKOUT_S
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
                    "already in a playground and Go Home did not teleport "
                    f"within {self.GO_HOME_BLACKOUT_S:.0f}s"))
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
        if self.teleport_initiated and self.verify_landing:
            # DO NOT GUESS WHERE THAT WENT.  The blackout says the teleport
            # started, nothing more; the map page on the far side is the only
            # thing that says where it ended, and it is one book open away.
            now = self._time_fn()
            self._landing_pass = True
            self._landing_deadline = now + self.LANDING_BUDGET_S
            self._stage = self.LAND_LOAD
            self._reset_stage()
            self._deadline = now + self.a.zone_load_timeout
            return self.BUSY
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

    ``reset_context_fn`` (optional) answers "WHY is this reset running" --
    ``MissionRunner.reset_context``, stamped at every entry into RESET or
    RETURNING.  It gates the machine's in-place completion: a toon the game
    itself just relocated (a battle RUN lands in the playground; a RETURNING
    leg that is already standing in its destination) may finish a reset by
    closing the book, while every other cause (a wedge, lost coordinates, an
    off-graph pose) NEEDS the physical teleport -- an in-place "completion"
    there changes nothing and loops the watchdog that fired it.
    """

    # reset_context values for which the toon is known to have been moved by
    # the game already, so a reset that finds it standing in a playground may
    # complete in place.  "escalated:BATTLE" is the ran-away escalation (RUN
    # drops the toon in the playground); "returning" is the teleport-to-
    # playground leg, where already-being-there is the leg succeeding; and
    # "escalated:RETURNING" is the RESET retry of that same leg.
    # A reset context CONTAINING any of these takes the estate route even when
    # Back to Playground is drawn (see BookResetMachine.force_go_home).
    GO_HOME_MARKERS = ("no graphed playground",)
    IN_PLACE_CONTEXTS = ("escalated:BATTLE", "returning",
                         "escalated:RETURNING")

    # How many times to re-run the reset from the estate before giving up on
    # it (FM-55).  Small: the estate is where Back to Playground is guaranteed
    # to be drawn, so if two goes cannot leave, a third will not either.
    MAX_ESTATE_RETRIES = 2

    def __init__(
        self,
        actions: BookResetActions,
        *,
        log=print,
        graph_path=None,
        playground_graphs: Optional[dict] = None,
        available_graphs=None,
        reset_context_fn=None,
        graph_key_fn=None,
    ) -> None:
        self.actions = actions
        self.log = log
        self.reset_context_fn = reset_context_fn
        # ``LocationReading -> graphs.json key``, injected so this module keeps
        # its light imports (``bot_init.location_graph_key`` pulls in the task
        # resolver).  None keeps the old playground-only mapping, which is all
        # a Back-to-Playground landing can ever be -- the callback matters for
        # the read-only machine, whose reading can name a STREET.
        self.graph_key_fn = graph_key_fn
        self._allow_in_place = False
        self._force_go_home = False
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
        self._estate_retries = 0
        # THIS EPISODE has clicked Go Home, whatever became of the machine that
        # did it.  Episode-level because the machine is not: the estate retry
        # drops it (``_machine = None``) and the next tick builds a fresh one,
        # and for the tick in between ``_book_untouched`` would otherwise
        # answer "nothing has happened" about a toon the reset has teleported
        # to its estate -- which is a licence for the battle branch and the
        # cause-has-cleared branch to abandon it there.
        self._went_home = False
        # How many screens THIS EPISODE has clicked away (FM-92).  Episode-level
        # for the same reason ``_went_home`` is: the DEFER branch below drops
        # the machine every lap, so a per-machine bound would be no bound.
        self._dismissals = 0
        # Why this reset is running (``MissionRunner.reset_context``), captured
        # at entry.  Read by the cause-has-cleared check in ``step``.
        self._context = ""
        # When this reset first SAW the lost lock it was started for -- the
        # re-check window's clock (COORDS_RECHECK_S).
        self._lost_since: Optional[float] = None

    def enter(self, snapshot: TickSnapshot) -> None:
        self._done = False
        self._machine = None
        self.last_result = None
        self._battle_hold = False
        self._estate_retries = 0
        self._went_home = False
        self._dismissals = 0
        # Decided at ENTRY, not per step: the context describes why THIS reset
        # started and must not drift if some later anomaly restamps it while
        # the machine is mid-flight.
        context = ""
        if self.reset_context_fn is not None:
            try:
                context = self.reset_context_fn() or ""
            except Exception:                 # pragma: no cover - defensive
                context = ""
        self._context = context
        self._lost_since = None
        self._force_go_home = any(
            marker in context for marker in self.GO_HOME_MARKERS
        )
        if self._force_go_home:
            self.log(f"reset: cause {context!r} - Back to Playground would "
                     "land in the same unusable zone, so going Home first")
        self._allow_in_place = (
            context in self.IN_PLACE_CONTEXTS and not self._force_go_home
        )
        if self._allow_in_place:
            self.log(f"reset: cause {context!r} - the toon was relocated by "
                     "the game, so an already-in-playground read may finish "
                     "in place")

    def _available_graph_names(self) -> Optional[set]:
        """Zones the run can plan in, or None if that cannot be determined.

        None means "don't filter" (assume the mapped graph exists); a set
        enables the ungraphed-playground guard.

        **TWO SOURCES, AND ASKING ONLY graphs.json UNDID THE WHOLE CROSS-HOOD
        FEATURE** (2026-08-09, live).  A zone with an extracted region and no
        hand graph is drivable -- ``NavigationResources.ensure_graph`` records
        the absence, ``graph_for`` hands back an empty ``nx.Graph`` and the leg
        runs on the flow field -- which is exactly what
        ``street_graph_key`` and ``task_resolver`` already take both sources
        for.  This guard did not, so the six ungraphed playgrounds were still
        "no graph for this playground" the moment a reset landed in one.

        Measured live in Donald's Dock (``runs/supervised/bot-20260809-124720``):
        INIT read the book, resolved ``donaldsdock``, listed three routable
        VISITs and DROVE the first one across the playground and through the
        Pet Shop door.  The visit then stuck indoors (that interior is not
        extracted), the reset teleported home correctly and read its own
        landing correctly -- ``landed in Donald's Dock / Playground`` -- and
        this line threw it away: ``parking in IDLE, no graph swap (playground
        graph 'donaldsdock' is not in graphs.json)``.  ``CurrentArea`` went to
        None, START refused with "the toon is in no graphed area", the loop
        spent both FM-66 escape teleports trying to leave a hood it was
        perfectly able to work in, and ``--auto`` stood the run down.  Nothing
        else in the run was wrong.
        """
        src = self._available_graphs
        if callable(src):
            try:
                return set(src())
            except Exception:                     # pragma: no cover - defensive
                return None
        if src is not None:
            return set(src)
        keys: set = set()
        if self.graph_path is not None:
            try:
                import json
                from pathlib import Path
                keys |= set(json.loads(Path(self.graph_path).read_text()))
            except (OSError, ValueError):
                return None
        try:
            from ttbot import world_index
            keys |= set(world_index.zones())
        except Exception:                         # pragma: no cover - defensive
            pass
        return keys or None

    def _resolve_playground_graph(
        self, location: Optional[LocationReading], observed: bool = False
    ) -> tuple[Optional[str], str]:
        """(graph_key, why) for the area the reset landed in.

        Returns (None, reason) -- park in IDLE without a graph swap -- when the
        location could not be read, has no graph mapping, or maps to a graph
        that is not in graphs.json.

        **``observed`` decides which question the reading answers**, and
        getting this backwards would be worse than having no landing read at
        all.  An OBSERVED landing says where the toon IS, so it is resolved
        street-first: whatever the second line names is the frame the toon
        stands in.  A PREDICTED one is the reading taken before the button was
        clicked -- it names where the toon WAS, and what happened next was a
        teleport to that zone's PLAYGROUND, so its street half must be
        discarded.  Resolving "Toontown Central / Punchline Place" to
        ``punchlineplace`` here would hand the runner the street graph for a
        toon that has just been teleported off it.
        """
        if location is None or not location.playground:
            return None, "playground unknown (no location reading)"
        graph = None
        if observed and self.graph_key_fn is not None:
            try:
                graph = self.graph_key_fn(location)
            except Exception:                 # pragma: no cover - defensive
                graph = None
        if graph is None:
            graph = self.playground_graphs.get(location.playground)
        if graph is None:
            return None, f"no graph for playground {location.playground!r}"
        available = self._available_graph_names()
        if available is not None and graph not in available:
            return None, f"playground graph {graph!r} is not in graphs.json"
        return graph, f"{location.where or location.playground} -> graph {graph!r}"

    def _landing_reading(
        self, result: BookResetResult
    ) -> tuple[Optional[LocationReading], bool]:
        """(the reading that says where the toon IS, was it OBSERVED there?).

        The landing read wins whenever it exists -- it is the map page of the
        destination, taken after it drew -- and the pre-teleport reading is the
        fallback it always was.  The bool travels with it because the two are
        different KINDS of evidence and the caller must be able to say so: an
        observation can be trusted onward, a prediction is what put the runner
        in the wrong zone in the first place.
        """
        landing = getattr(result, "landing", None)
        if landing is not None and landing.resolved:
            return landing, True
        return result.location, False

    def _book_untouched(self) -> bool:
        """True while this reset has changed nothing about the game.

        No machine yet means no tick has run, which is the most untouched a
        reset can be -- UNLESS this episode has already been to the estate, in
        which case there is no machine because this handler just dropped the one
        that clicked Go Home, and the game is mid-teleport.  A machine that
        cannot answer (a test double) counts as TOUCHED: every caller uses this
        to decide whether the reset may be abandoned, and abandoning one that
        has already clicked something is the expensive mistake.
        """
        if self._went_home:
            return False
        return self._machine is None or bool(
            getattr(self._machine, "untouched", False))

    # The one reset cause a working coordinate panel DISPROVES.  Matched on
    # MissionRunner's own stamp rather than on free text, so a rewording of a
    # failure message can never silently widen it.
    COORDS_LOST_CONTEXT = "anomaly:COORDS_LOST"

    # How long a COORDS_LOST reset must watch the loss CONTINUE before it may
    # click anything.  This is what actually wins the race at the end of a lag
    # stall (FM-87): the coordinate panel and the book icon come back within a
    # tick or two of each other, but the icon wins every time -- it is a
    # template match on a static corner, while the panel needs an F1 press, an
    # OCR pass and five smoother samples.  Without the wait, "the corner serves
    # the book again" IS the tick the teleport commits on, and the evidence for
    # it is never re-examined.
    #
    # Three seconds is chosen against what the panel needs, not against the
    # stall: the smoother locks in ~0.2 s of readable frames once the client
    # resumes, and the run has already spent 10 s in the watchdog plus however
    # long the deferral lasted, so this is a rounding error on the cost of the
    # thing it prevents.  It is spent on every COORDS_LOST reset, including the
    # honest ones -- wedges, clipped cameras -- which is the price of not
    # needing to tell them apart.
    #
    # AND IT IS SIZED AGAINST THE RACE, on measurement rather than on the
    # reasoning above alone.  Over every deferral bounce off the corner in
    # ``recordings/`` (47), the gap between THE CORNER SERVING THE BOOK AGAIN
    # and THE PANEL READING AGAIN is
    #
    #   -1.6 -0.5  0.0 x6  +0.5  +1.7 x3  +1.8  +2.1 x4  +2.5  +2.6 x4
    #        |  +5.7  +5.9  +6.2  +6.2  +8.7 ...
    #
    # -- the icon does come back first, the panel follows inside ~2.6 s, and
    # there is NOTHING between +2.6 and +5.7.  Three seconds sits in that gap
    # with 0.4 s below and 2.7 s above.  A second, independent distribution
    # agrees: time from the anomaly to the next real read over all 49
    # ``COORDS_LOST -> RESET`` events is ``1.88 2.09 | 5.95 6.30 ...``, p50
    # 12.7 s.  Both gaps held when the corpus grew 258 -> 264 recordings under
    # three other agents' live runs.
    #
    # WHAT IT BUYS, honestly: of those 47 bounces only 19 came from a
    # COORDS_LOST anomaly (the rest are stall escalations, requested resets,
    # localization escalations -- causes a returning panel does not touch), and
    # of the 18 whose panel returned inside three seconds only 2 were
    # COORDS_LOST-context.  So this removes 2 wrong teleports on the recorded
    # population, not twenty; and the same narrowing that makes it rare is what
    # stops it abandoning the other 16 resets that ought to run.
    COORDS_RECHECK_S = 3.0

    def _still_lost(self, snapshot: TickSnapshot) -> bool:
        """Has the loss held long enough to be worth a teleport?

        Only for a COORDS_LOST reset that has clicked nothing.  Any other
        cause, or any reset already under way, answers True at once: a wedge is
        just as wedged three seconds later, and a reset past its first click
        owns screen state the runner cannot see.
        """
        if snapshot is None:
            return True
        if self.COORDS_LOST_CONTEXT not in (self._context or ""):
            return True
        if not self._book_untouched():
            return True
        now = getattr(snapshot, "now", None)
        if now is None:
            return True
        if self._lost_since is None:
            self._lost_since = float(now)
            # Say it ONCE, on the tick the window opens.  Three silent seconds
            # in RESET are indistinguishable from a reset that has wedged, and
            # this is the one line that tells a watched run which of the two
            # branches below it is about to take.
            self.log(f"reset: watching the coordinate loss for "
                     f"{self.COORDS_RECHECK_S:.0f}s before spending a "
                     "teleport on it (the panel comes back slower than the "
                     "book icon does)")
        return float(now) - self._lost_since >= self.COORDS_RECHECK_S

    def _cause_has_cleared(self, snapshot: TickSnapshot) -> bool:
        """Is this reset's whole justification gone, with nothing yet clicked?

        ``real`` coordinates only: ``TickSnapshot.coordinates_ready`` is the
        BRIDGED flag, and dead reckoning reports ready for its first few blind
        seconds precisely so the driving path does not notice a gap.  Standing
        a reset down on the bridge would abandon it on the strength of an
        estimate -- the third consumer that has to see through it.
        """
        if snapshot is None:
            return False
        if self.COORDS_LOST_CONTEXT not in (self._context or ""):
            return False
        if not self._book_untouched():
            return False
        return (bool(getattr(snapshot, "coordinates_ready", False))
                and not getattr(snapshot, "dead_reckoned", False))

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
            if self._book_untouched():
                # Nothing has been clicked yet, so this reset can be given
                # back rather than parked in front of the fight.  It MUST be:
                # BATTLE_ENTRY_STATES excludes RESET and detectors are polled
                # only in DRIVING, so holding here meant the runner could
                # neither fight the battle nor watch the laff dial while the
                # cogs worked through it.  Deferring returns to DRIVING, where
                # the already-saturated battle counter enters BATTLE next tick.
                if not self._battle_hold:
                    self._battle_hold = True
                    self.log("battle on screen before the book was opened: "
                             "deferring the reset so the fight can be fought")
                return HandlerResult.defer("battle on screen")
            if not self._battle_hold:
                self._battle_hold = True
                self.log("battle on screen: holding the book reset until "
                         "it resolves")
            return HandlerResult.busy(release_keys=True)
        self._battle_hold = False
        if self._cause_has_cleared(snapshot):
            # THE PANEL CAME BACK BEFORE THE BOOK OPENED, so the only reason
            # this reset exists is gone.  Hand the tick back and drive on.
            #
            # This is the ending of a connection stall, and without the check
            # it is the ending that costs the run.  A stall blanks the
            # coordinate readout AND hides the Shticker book icon, so the
            # watchdog fires, the reset DEFERs off the missing corner (FM-58)
            # and bounces there for as long as the stall lasts -- and then the
            # client comes back and both return together.  Whichever of the two
            # the bot notices FIRST wins the tick: seeing the icon commits the
            # teleport, seeing the panel means there was never anything to fix.
            # Nothing re-asked the question, so the teleport won on a race, and
            # a toon mid-street was walked home for a stall that had already
            # ended (user report, 2026-08-08; FM-87).
            #
            # Only COORDS_LOST qualifies, and the narrowness is the point: a
            # readable panel DISPROVES a lost lock and nothing else.  A stall,
            # an off-graph pose, a failed mission, a wedge -- every other cause
            # is just as true with the coordinates back, and abandoning those
            # would be a way of never resetting at all.
            self._machine = None
            return HandlerResult.defer(
                "the coordinate panel came back before the book opened")
        if not self._still_lost(snapshot):
            # Watching the loss CONTINUE before spending a teleport on it.
            # Cheap, and it is what gives the branch above a window to fire in
            # at all -- see COORDS_RECHECK_S.
            return HandlerResult.busy(release_keys=True)
        try:
            if self._machine is None:
                self._machine = BookResetMachine(
                    self.actions, allow_in_place=self._allow_in_place,
                    force_go_home=self._force_go_home,
                    # A retry from the estate is a NEW machine on an OLD
                    # screen.  Told nothing, it would call itself untouched,
                    # hand the tick back off its corner guard and take the
                    # detour again from a zone that has no playground to go
                    # back to.
                    at_estate=self._went_home,
                    # ...and how many screens this episode has already clicked
                    # away, for the identical reason (FM-92).
                    dismissals=self._dismissals,
                )
            status = self._machine.advance()
        except Exception as exc:                  # pragma: no cover - safety
            self._done = True
            self.log(f"book reset raised: {exc!r}")
            return HandlerResult.escalate(f"book reset error: {exc!r}")
        # Lift the dismiss count off the machine BEFORE the DEFER branch can
        # drop it, or the bound would restart every lap (FM-92).  Defensive
        # ``getattr``: a test double is a legitimate machine here.
        try:
            self._dismissals = int(getattr(self._machine, "dismissals",
                                           self._dismissals))
        except (TypeError, ValueError):           # pragma: no cover - safety
            pass
        if status == BookResetMachine.DEFER:
            if not self._book_untouched():
                # A MACHINE may be untouched while the EPISODE is not, and a
                # deferral here is what killed four live runs: the toon was
                # mid-Go-Home-teleport, the runner took the tick back to
                # DRIVING, consumed the estate blackout as the door leg's
                # arrival and drove a Donald's Dock plan on the estate for the
                # rest of the run.  The machine's own guard covers this now
                # (``untouched`` asks the journey), so this is the belt to that
                # brace and the answer for a machine that cannot answer at all.
                return HandlerResult.busy(release_keys=True)
            # The corner will not serve the book and nothing has been clicked.
            # Drop the machine so the next entry starts clean -- it holds no
            # progress worth keeping, and its corner clock would otherwise
            # carry a stale "waiting since" across unrelated episodes.
            self._machine = None
            return HandlerResult.defer("the book icon is not in its corner")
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
        if result.teleport_initiated or getattr(result, "in_place", False):
            # WHERE THE TOON IS, which is not the same reading as `where`
            # above: that one says where it WAS, and is only ever a prediction
            # of the destination.
            landed_loc, observed = self._landing_reading(result)
            graph, why = self._resolve_playground_graph(landed_loc, observed)
            if observed and result.teleport_initiated:
                self.log(f"reset: the map page on the far side reads "
                         f"{landed_loc.where} - that is where the toon IS")
            elif result.teleport_initiated:
                self.log("reset: the landing did not read; falling back to the "
                         "playground of the zone the toon left")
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
            reset_area = landed_loc.where if landed_loc else None
            done_note = (
                f"already in playground{where} - no teleport needed"
                if getattr(result, "in_place", False)
                else f"returned to playground{where}"
            )
            return HandlerResult.done(
                done_note,
                reset_graph=graph,
                reset_area=reset_area,
            )
        if getattr(result, "at_estate", False):
            # THE TOON IS AT ITS ESTATE and this reset did not get it out.
            # Escalating here is what made FM-55 a loop rather than a stumble:
            # RESET -> FAILED -> park -> `--auto` starts the task again ->
            # the runner plans against the playground graph it still believes
            # it is standing in, drives a phantom route through a house it has
            # no graph for, and walks into the jellybean bank -- whose deposit
            # dialog then covers the F1 panel, so COORDS_LOST fires and the
            # whole thing goes round again.
            #
            # But the estate is also the ONE place the ordinary reset is
            # guaranteed to work: the map page draws Back to Playground there,
            # which is the entire reason the Go Home detour exists. So finish
            # the job from here rather than handing a lost toon back to the
            # mission layer. Bounded, because a reset that cannot leave the
            # estate must still end as an escalation and not a hang.
            self._estate_retries += 1
            # BEFORE the machine is dropped, and it must outlive it: the next
            # tick has no machine to ask, and the tick after that has a fresh
            # one that would call itself untouched.
            self._went_home = True
            if self._estate_retries <= self.MAX_ESTATE_RETRIES:
                self.log(
                    f"reset: the toon is at its ESTATE and did not get out "
                    f"({result.detail}) - retrying the reset from here "
                    f"({self._estate_retries}/{self.MAX_ESTATE_RETRIES}); "
                    f"Back to Playground is drawn at the estate"
                )
                self._done = False
                self._machine = None
                return HandlerResult.busy(release_keys=True)
            return HandlerResult.escalate(
                f"book reset failed at the ESTATE after "
                f"{self._estate_retries} attempts: {result.detail} - the toon "
                f"is at home and not in any graphed area"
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
    print(f"settings  : {settings_page_score(frame):.4f} "
          f"(threshold {SETTINGS_X_MATCH_THRESHOLD}; the Settings panel's "
          f"close X)")
    print(f"book icon : {book_icon_score(frame):.4f} "
          f"(threshold {BOOK_ICON_MATCH_THRESHOLD}; closed or hover state, "
          f"masked match)")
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
    from ttbot.tasks.live_task_reader import is_tasks_page
    from ttbot.tasks.task_reader import read_task_page
    from ttbot.perception import gag_reader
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
