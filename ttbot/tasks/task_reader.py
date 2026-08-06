"""Task-panel reader: crop -> line-find -> read -> structured ToonTasks.

The End-key task view lays 1-4 task cards over the 3D scene.  Each card is
either a blank parchment scroll (owned but empty slot) or a task card:

    WANTED / RECOVER / DEFEAT / VISIT / COMPLETE          (slab-font header)
    icon(s) with caption(s), "from:" / "Return to:"       (icon band)
    target and location lines, centered                   (body)
    "N of M defeated" over a green progress bar           (bar, if started)

Pipeline
  1. Slot ROIs anchored on the red circled slot digits (calibrated on the
     two 800x600 Toontown Realms fixtures; see TASK_READER.md for the
     TTR re-verification list).
  2. Card normalization: parchment-extent crop, projection-profile deskew
     (the reference goldens include rotated cards), resize to a canonical
     width so all thresholds are resolution-independent.
  3. Generic line finder: dark ink over parchment, row-profile banding,
     column-gap splitting.  Icon portraits and the red slot digit are
     masked out first; the progress-bar text is found like any other line.
  4. Header classification against the five slab-font header templates in
     task_header_templates/ (harvested from the reference images with
     --harvest-headers; the slab font ships only as a Panda3D .bam model,
     so it cannot be rendered with Pillow like the body font can).
  5. Text reading through a TextReader backend:
       PaddleOcrReader     (PRIMARY)  - true OCR of every body line; the
           import is lazy so the rest of the module works without
           PaddleOCR installed.  Closed fields (cog names, locations,
           progress) are then fuzzy-snapped onto task_vocab; NPC names,
           item names and unknown buildings keep the RAW OCR text and are
           listed in Task.raw_fields (non-actionable until snapped).
       RenderedLineReader  (secondary, optional) - candidate strings
           rendered in the game's GUI font (fonts/impress-bt.ttf) and
           TM_CCOEFF_NORMED matched at swept scales, with per-digit
           templates for counts.  Only consulted when OCR+snap leaves a
           closed field unsure (and in the bake-off).
  6. Parse into Task dataclasses (kind, target, progress, location,
     per-field confidence).

Reading is deterministic; multi-frame agreement is the caller's job.

CLI:
  python task_reader.py <image> [--debug-output out.png] [--backend auto]
  python task_reader.py --harvest-headers
"""

from __future__ import annotations

import argparse
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

from ttbot.paths import ASSETS, FONTS, TASK_HEADER_TEMPLATES

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ttbot.tasks import task_vocab as vocab
BASE_DIR = ASSETS
FONT_PATH = FONTS / 'impress-bt.ttf'
HEADER_DIR = TASK_HEADER_TEMPLATES

# ---------------------------------------------------------------------------
# Slot geometry, calibrated on the two 800x600 Realms fixtures.  The red
# circled slot digits sit at fixed positions and are the most distinctive
# anchor in the view (13x13 px saturated red disks).  Cards hang off each
# marker at a fixed offset.  All numbers scale with frame size.
# ---------------------------------------------------------------------------
REF_FRAME = (800, 600)
MARKER_COLS = (169.0, 444.0)          # marker-centre x per column
MARKER_ROWS = (173.0, 353.0)          # marker-centre y per row
MARKER_GRID_TOL = 14.0                # max distance to a grid point
CARD_OFFSET = (-27.0, -40.0)          # marker centre -> card crop origin
CARD_SIZE = (240.0, 186.0)            # card crop w, h (slightly padded)

CANON_W = 464                          # normalized card width (2x native)

# Line finder (units relative to the canonical width where not absolute).
INK_ROW_MIN = 4                        # ink pixels for a row to count
BAND_H_MIN, BAND_H_MAX = 6, 60
BAND_GAP = 2                           # blank rows tolerated inside a band
SEG_GAP_FRAC = 1.5                     # column gap (in band heights) that
SEG_GAP_MIN = 18                       # splits a band into segments
LINE_MIN_INK = 30                      # total ink px for a real line

GREEN_CARD_FRAC = 0.25                 # green fraction -> COMPLETE card

# Matching thresholds.
WHOLE_LINE_ASPECT = (0.75, 1.35)       # template/strip ink width ratio gate
ACCEPT = 0.55                          # a reading below this is "unsure"
DIGIT_THRESH = 0.55
LOC_ACCEPT = 0.55                      # location vocab score for a body
                                       # line to count as a location line

HEADER_WORDS = vocab.HEADERS

# Kinds whose icon-band portraits carry CAPTIONS underneath them (an item name,
# an NPC name, a cog name, a task summary).  On a WANTED / DEFEAT card the same
# strip of the card holds the target line instead, so grouping captions there
# would eat it -- which is why the kind has to be decided before the grouping.
CAPTIONED_KINDS = ('RECOVER', 'RECOVER_ACTIVITY', 'VISIT', 'COMPLETE', 'DELIVER')

# What the label between the two icon portraits says the card IS.  It names
# what the right-hand portrait is FOR, so it identifies the kind outright.
LABEL_KINDS = {
    vocab.FROM_LABEL: 'RECOVER',        # ... a cog the item drops from
    vocab.RETURN_TO_LABEL: 'COMPLETE',  # ... the NPC to hand the finished task to
    vocab.TO_LABEL: 'DELIVER',          # ... the NPC to carry the item to
    vocab.BY_LABEL: 'RECOVER_ACTIVITY',  # ... an ACTIVITY that yields the item
}

# The heading a kind prints, where the two differ.  A "by:" card is headed
# RECOVER exactly like a cog one -- only the label tells them apart.
KIND_HEADING = {'RECOVER_ACTIVITY': 'RECOVER'}

# Kinds that can carry an "N of M <verb>" progress bar. An UNSTARTED task
# renders the bar unfilled, which the colour detector misses, so for these
# the bottom-most body line is probed for the pattern as well.
PROGRESS_KINDS = ('WANTED', 'DEFEAT', 'RECOVER', 'RECOVER_ACTIVITY')

# Kinds that print NO such label -- the only ones the header templates have to
# arbitrate.  Every word the card demonstrably ISN'T is one more way for a
# matcher that separates its words by hundredths to be wrong.
UNLABELLED_HEADERS = ('WANTED', 'DEFEAT', 'VISIT')


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TextLine:
    """One found text line, in normalized-card pixels."""
    x0: int
    y0: int
    x1: int
    y1: int
    strip: np.ndarray                  # gray crop, small pad
    role: str = ''

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class LineReading:
    text: str
    confidence: float
    source: str                        # 'render' | 'ocr' | 'ocr+snap' | 'none'


@dataclass
class Location:
    building: str | None = None
    street: str | None = None
    playground: str | None = None      # playground name or a cog HQ
    anywhere: bool = False
    any_street: bool = False
    any_neighborhood: bool = False
    toon_hq: bool = False


@dataclass
class Task:
    kind: str                          # VISIT | DELIVER | DEFEAT_COG |
                                       # RECOVER | RECOVER_ACTIVITY |
                                       # DEFEAT_BUILDING | COMPLETE
    npc: str | None = None
    cog: str | None = None             # canonical cog name, or generic
                                       # 'Cogs'/'Skelecogs'/dept name
    item: str | None = None
    activity: str | None = None        # RECOVER_ACTIVITY: what yields the item
                                       # ('Fishing'). Only the ones in
                                       # vocab.SUPPORTED_ACTIVITIES are run;
                                       # the rest set supported=False
    summary: str | None = None         # COMPLETE card task caption
    count: int | None = None           # required M
    min_level: int | None = None       # "Level K+" targets
    stories: int | None = None         # building targets ("Five+ Story")
    dept: str | None = None            # building/generic target department
    progress: tuple[int, int] | None = None
    location: Location = field(default_factory=Location)
    slot: int | None = None
    supported: bool = True
    confidence: float = 0.0
    field_confidence: dict[str, float] = field(default_factory=dict)
    raw_lines: list[str] = field(default_factory=list)
    # Fields whose value is raw OCR text that snapped onto no vocabulary
    # (npc / item / summary / building).  Non-actionable until the
    # corresponding vocabulary grows to cover them.
    raw_fields: set[str] = field(default_factory=set)


@dataclass
class SlotReading:
    slot: int
    occupied: bool
    task: Task | None
    roi: tuple[int, int, int, int] | None = None   # frame-space x0,y0,x1,y1


@dataclass
class Card:
    """A normalized (deskewed, canonical-width) card image + masks."""
    bgr: np.ndarray
    gray: np.ndarray
    ink: np.ndarray                    # uint8 0/255 usable text ink
    icon_boxes: list[tuple[int, int, int, int]]
    bar_box: tuple[int, int, int, int] | None
    green_frac: float
    ink_frac: float


# ---------------------------------------------------------------------------
# Card normalization
# ---------------------------------------------------------------------------

def _parchment_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
    h, s, v = cv.split(hsv)
    parch = (h > 8) & (h < 42) & (s < 120) & (v > 140)
    # the COMPLETE card body is pale green
    green = (h >= 35) & (h < 85) & (s > 25) & (s < 140) & (v > 140)
    return ((parch | green).astype(np.uint8)) * 255


def _red_marker_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
    h, s, v = cv.split(hsv)
    return (((h < 8) | (h > 172)) & (s > 130) & (v > 70)).astype(np.uint8) * 255


def _ink_threshold(gray: np.ndarray) -> int:
    bright = gray[gray >= 140]
    ref = float(np.median(bright)) if bright.size else 200.0
    return int(np.clip(0.62 * ref, 70, 140))


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed holes (text, icons) of a binary region mask."""
    h, w = mask.shape
    inv = cv.bitwise_not(mask)
    padded = cv.copyMakeBorder(inv, 1, 1, 1, 1, cv.BORDER_CONSTANT, value=255)
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv.floodFill(padded, ff_mask, (0, 0), 0)
    holes = padded[1:-1, 1:-1]
    return cv.bitwise_or(mask, holes)


def _card_region(bgr: np.ndarray) -> np.ndarray:
    """Solid mask of the scroll/card area (parchment or pale green).

    The close kernel is large enough to bridge the dark shading band under
    the scroll's top roll, which would otherwise cut the region in two and
    leave the header sitting on a region edge."""
    mask = _parchment_mask(bgr)
    k = max(9, round(0.055 * bgr.shape[1])) | 1
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((k, k), np.uint8))
    return _fill_holes(mask)


def estimate_skew(ink: np.ndarray, max_angle: float = 12.0) -> float:
    """Projection-profile deskew: the rotation that makes text rows sharpest.

    Returns degrees; positive rotates the image clockwise to fix it.
    """
    ys, xs = np.where(ink > 0)
    if len(xs) < 50:
        return 0.0
    h, w = ink.shape
    scale = 300.0 / max(w, 1)
    small = cv.resize(ink, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv.INTER_AREA)
    best_angle, best_var = 0.0, -1.0
    centre = (small.shape[1] / 2, small.shape[0] / 2)
    for tenth in range(-int(max_angle * 2), int(max_angle * 2) + 1):
        angle = tenth / 2.0
        rot = cv.getRotationMatrix2D(centre, angle, 1.0)
        turned = cv.warpAffine(small, rot, (small.shape[1], small.shape[0]))
        profile = turned.sum(axis=1).astype(np.float64)
        var = float(((profile[1:] - profile[:-1]) ** 2).sum())
        if var > best_var:
            best_var, best_angle = var, angle
    return best_angle


def extract_cards(bgr: np.ndarray) -> list[np.ndarray]:
    """Find parchment card regions in an arbitrary image -> list of crops."""
    mask = _parchment_mask(bgr)
    frac = float(np.count_nonzero(mask)) / mask.size
    if frac > 0.60:
        return [bgr]
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, _, stats, _ = cv.connectedComponentsWithStats(mask)
    crops = []
    min_area = 0.04 * mask.size
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area >= min_area and w > 60 and h > 40:
            boxes.append((x, y, w, h))
    boxes.sort(key=lambda b: (b[1] // max(1, bgr.shape[0] // 3), b[0]))
    for x, y, w, h in boxes:
        pad = round(0.02 * w)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(bgr.shape[1], x + w + pad), min(bgr.shape[0], y + h + pad)
        crops.append(bgr[y0:y1, x0:x1])
    return crops or [bgr]


BORDER_ERODE = 16      # px shaved off the card region: scroll curls and the
                       # card's own border stroke hug the region boundary


def normalize_card(bgr: np.ndarray) -> Card:
    """Deskew, crop to parchment extent, resize to CANON_W, build masks."""
    gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
    region = _card_region(bgr)

    # deskew from the ink INSIDE the card (background must not vote)
    thr = _ink_threshold(gray)
    k = max(3, round(0.03 * bgr.shape[1])) | 1
    inner = cv.erode(region, np.ones((k, k), np.uint8))
    ink = cv.bitwise_and(((gray < thr).astype(np.uint8)) * 255, inner)
    angle = estimate_skew(ink)     # the rotation TO APPLY (same convention
    if abs(angle) >= 1.0:          # as getRotationMatrix2D inside the search)
        centre = (bgr.shape[1] / 2, bgr.shape[0] / 2)
        rot = cv.getRotationMatrix2D(centre, angle, 1.0)
        border = tuple(int(c) for c in np.median(bgr.reshape(-1, 3), axis=0))
        bgr = cv.warpAffine(bgr, rot, (bgr.shape[1], bgr.shape[0]),
                            flags=cv.INTER_LINEAR, borderValue=border)
        gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
        region = _card_region(bgr)

    # tighten to the card extent (drops background around the scroll)
    frac = float(np.count_nonzero(region)) / region.size
    if 0.05 < frac < 0.98:
        cols = np.where(region.mean(axis=0) / 255.0 > 0.35)[0]
        rows = np.where(region.mean(axis=1) / 255.0 > 0.35)[0]
        if len(cols) > 20 and len(rows) > 20:
            bgr = bgr[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
            gray = gray[rows.min():rows.max() + 1, cols.min():cols.max() + 1]

    scale = CANON_W / bgr.shape[1]
    size = (CANON_W, max(1, round(bgr.shape[0] * scale)))
    interp = cv.INTER_AREA if scale < 1 else cv.INTER_CUBIC
    bgr = cv.resize(bgr, size, interpolation=interp)
    gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
    region = _card_region(bgr)
    inner = cv.erode(region,
                     np.ones((BORDER_ERODE, BORDER_ERODE), np.uint8))

    hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
    hch, sch, vch = cv.split(hsv)
    region_area = max(1, int(np.count_nonzero(region)))
    green = (hch >= 35) & (hch < 90) & (sch > 40) & (vch > 110) \
        & (region > 0)
    green_frac = float(np.count_nonzero(green)) / region_area

    # saturated square regions = icon portraits (open first: JPEG chroma
    # noise around text must not bridge into the icon component).
    # Then FILL: what is saturated is the icon's coloured backing square, and
    # the portrait sitting on it need not be -- a Cashbot's grey head leaves
    # 56% of its square below the gate, which drops the whole icon under the
    # area test.  Losing an icon is not a cosmetic miss: the portrait's dark
    # pixels then read as text ink, merging with the "from:" label into one
    # 67-row band that the line finder discards as too tall, so the card loses
    # the very label that says what kind it is (FM-27).
    sat = ((sch >= 90) & (vch > 60)).astype(np.uint8) * 255
    sat = cv.bitwise_and(sat, region)
    sat = cv.morphologyEx(sat, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    sat = cv.morphologyEx(sat, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    sat = _fill_holes(sat)
    n, _, stats, _ = cv.connectedComponentsWithStats(sat)
    icon_boxes: list[tuple[int, int, int, int]] = []
    ch = bgr.shape[0]
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if h == 0 or w == 0:
            continue
        if (0.10 * CANON_W <= w <= 0.45 * CANON_W
                and 0.6 <= w / h <= 1.6 and area > 0.45 * w * h):
            icon_boxes.append((x, y, x + w, y + h))

    # a wide low-saturation green strip in the lower half = progress bar
    bar_box = None
    if green_frac < GREEN_CARD_FRAC:
        bar = ((hch >= 35) & (hch < 95) & (sch >= 35) & (vch >= 120)) \
            .astype(np.uint8) * 255
        bar = cv.bitwise_and(bar, region)
        bar = cv.morphologyEx(bar, cv.MORPH_CLOSE, np.ones((5, 15), np.uint8))
        n2, _, stats2, _ = cv.connectedComponentsWithStats(bar)
        for i in range(1, n2):
            x, y, w, h, area = (int(v) for v in stats2[i])
            if (h >= 10 and w > 0.15 * CANON_W and w / h > 2.5
                    and 0.45 * ch < y and y + h <= ch - BORDER_ERODE
                    and x >= BORDER_ERODE):
                bar_box = (x, y, x + w, y + h)

    # text ink: dark pixels inside the card region ...
    thr = _ink_threshold(gray[region > 0])
    ink0 = ((gray < thr) & (region > 0)).astype(np.uint8) * 255
    # ... minus stroke-like components (scroll-curl and roll shading render
    # as long thin strokes; removing them first also disconnects header
    # glyphs that touch the top-roll shadow) ...
    ncomp, labels, cstats, _ = cv.connectedComponentsWithStats(ink0)
    bad = np.zeros(ncomp, bool)
    for i in range(1, ncomp):
        x, y, w, h, area = (int(v) for v in cstats[i])
        stroke = (w / max(h, 1) > 4 and h < 16) \
            or (h / max(w, 1) > 4 and w < 16)
        if stroke and (w > 0.2 * CANON_W or h > 0.1 * CANON_W):
            bad[i] = True
    ink0 = np.where(bad[labels], 0, ink0).astype(np.uint8)
    # ... minus components living mostly outside the eroded region
    # (curl/border shading hugs the scroll edge; text does not -- but a
    # header printed on the top roll may graze the boundary, so only a
    # substantial outside fraction disqualifies)
    ncomp, labels, cstats, _ = cv.connectedComponentsWithStats(ink0)
    outside_px = np.bincount(labels[inner == 0].ravel(), minlength=ncomp)
    total_px = np.bincount(labels.ravel(), minlength=ncomp)
    bad = outside_px > 0.35 * np.maximum(total_px, 1)
    bad[0] = False
    usable = np.where(bad[labels], 0, ink0).astype(np.uint8)
    # never treat icon interiors or the red slot digit as text ink
    excl = np.zeros_like(usable)
    for x0, y0, x1, y1 in icon_boxes:
        pad = 4
        # small bottom pad: captions sit only a few px under their icon
        excl[max(0, y0 - pad):y1 + 1, max(0, x0 - pad):x1 + pad] = 255
    red = _red_marker_mask(bgr)
    excl |= cv.dilate(red, np.ones((9, 9), np.uint8))
    usable = cv.bitwise_and(usable, cv.bitwise_not(excl))

    if bar_box is not None:
        bx0, by0, bx1, by1 = bar_box
        if np.count_nonzero(usable[by0:by1, bx0:bx1]) < 25:
            bar_box = None       # a bar carries "N of M ..." text ink;
                                 # colour alone can be scenery at the edge
    ink_frac = float(np.count_nonzero(usable)) / region_area
    return Card(bgr, gray, usable, icon_boxes, bar_box, green_frac, ink_frac)


# ---------------------------------------------------------------------------
# Line finder
# ---------------------------------------------------------------------------

def _split_band(rows: np.ndarray, y0: int, y1: int,
                out: list[tuple[int, int]]) -> None:
    """Recursively split a row band at weak internal valleys (lines merged
    by descender antialiasing bridge only a few pixels)."""
    height = y1 - y0
    if height <= BAND_H_MIN:
        return
    profile = rows[y0:y1].astype(np.float64)
    peak = profile.max()
    lo = round(0.25 * height)
    hi = height - lo
    if hi > lo and height > 2 * BAND_H_MIN:
        mid = profile[lo:hi]
        cut = int(np.argmin(mid)) + lo
        if mid.min() <= 0.18 * peak:
            _split_band(rows, y0, y0 + cut, out)
            _split_band(rows, y0 + cut + 1, y1, out)
            return
    if BAND_H_MIN <= height <= BAND_H_MAX:
        out.append((y0, y1))


def find_lines(card: Card) -> list[TextLine]:
    """Cluster text ink into line segments (position-agnostic)."""
    ink = card.ink
    h, w = ink.shape
    rows = (ink > 0).sum(axis=1)
    active = rows >= INK_ROW_MIN

    bands: list[tuple[int, int]] = []
    y = 0
    while y < h:
        if active[y]:
            y0 = y
            gap = 0
            y1 = y
            while y < h and gap <= BAND_GAP:
                if active[y]:
                    y1 = y
                    gap = 0
                else:
                    gap += 1
                y += 1
            _split_band(rows, y0, y1 + 1, bands)
        else:
            y += 1

    lines: list[TextLine] = []
    for y0, y1 in bands:
        band = ink[y0:y1]
        cols = (band > 0).sum(axis=0)
        band_h = y1 - y0
        gap_px = max(SEG_GAP_MIN, round(SEG_GAP_FRAC * band_h))
        xs = np.where(cols > 0)[0]
        if len(xs) == 0:
            continue
        segments = []
        seg_start = xs[0]
        prev = xs[0]
        for x in xs[1:]:
            if x - prev > gap_px:
                segments.append((seg_start, prev + 1))
                seg_start = x
            prev = x
        segments.append((seg_start, prev + 1))
        for sx0, sx1 in segments:
            seg = band[:, sx0:sx1]
            if np.count_nonzero(seg) < LINE_MIN_INK:
                continue
            if sx1 - sx0 > 0.90 * w:       # full-width = scroll shading
                continue
            # a text line is a row of letter-sized components; leftover
            # curl blobs and shading patches are one big component
            seg_h0 = int((seg > 0).any(axis=1).sum())
            ncomp, _, cstats, _ = cv.connectedComponentsWithStats(seg)
            tall = [tuple(int(v) for v in cstats[i])
                    for i in range(1, ncomp)
                    if cstats[i][3] >= max(4, 0.35 * seg_h0)]
            if len(tall) < 2:
                continue
            tx0 = min(c[0] for c in tall)
            tx1 = max(c[0] + c[2] for c in tall)
            ty0 = min(c[1] for c in tall)
            ty1 = max(c[1] + c[3] for c in tall)
            sy0, sy1 = y0 + ty0, y0 + ty1
            if not (BAND_H_MIN <= sy1 - sy0 <= BAND_H_MAX):
                continue
            if tx1 - tx0 < 12:
                continue
            # thin lines hugging the card edge are residual curl shading
            if (sy1 - sy0 <= 10
                    and (sx0 + tx0 <= BORDER_ERODE
                         or sx0 + tx1 >= w - BORDER_ERODE)):
                continue
            pad = 3
            gx0, gy0 = max(0, sx0 + tx0 - pad), max(0, sy0 - pad)
            gx1, gy1 = min(w, sx0 + tx1 + pad), min(h, sy1 + pad)
            strip = card.gray[gy0:gy1, gx0:gx1]
            lines.append(TextLine(sx0 + tx0, sy0, sx0 + tx1, sy1, strip))
    lines.sort(key=lambda l: (l.y0, l.x0))
    return lines


# ---------------------------------------------------------------------------
# Rendered-line matching backend
# ---------------------------------------------------------------------------

class _Renderer:
    """Render candidate strings in the game GUI font; cached masters."""

    def __init__(self, font_path: Path = FONT_PATH, size: int = 64):
        self._font = ImageFont.truetype(str(font_path), size)
        self._cache: dict[str, np.ndarray] = {}

    def master(self, text: str) -> np.ndarray:
        if text not in self._cache:
            img = Image.new('L', (16 + int(self._font.getlength(text)), 110),
                            255)
            ImageDraw.Draw(img).text((8, 8), text, font=self._font, fill=0)
            arr = np.array(img)
            ys, xs = np.where(arr < 200)
            if len(xs) == 0:
                arr = np.full((8, 8), 255, np.uint8)
            else:
                arr = arr[max(0, ys.min() - 2):ys.max() + 3,
                          max(0, xs.min() - 2):xs.max() + 3]
            self._cache[text] = arr
        return self._cache[text]

    def template(self, text: str, height: int) -> np.ndarray:
        master = self.master(text)
        s = height / master.shape[0]
        return cv.resize(master, (max(1, round(master.shape[1] * s)), height),
                         interpolation=cv.INTER_AREA if s < 1
                         else cv.INTER_LINEAR)


_HEIGHT_FACTORS = (0.85, 0.93, 1.0, 1.08, 1.16)

# How much of the header strip's width a scaled template must cover before
# `HeaderClassifier.classify` treats it as an explanation of the whole word
# rather than of a piece of it.  Measured over every header fixture: the true
# word covers 0.74-1.03 of its strip, and the wrong words that outscore it do
# so from 0.42-0.67.  It is a PREFERENCE, not a filter -- a strip with junk
# merged into it (the `visit_blake_ice` golden carries a corner of the card
# beside it) has no candidate that spans it, and there the width says nothing
# and the plain best score is taken.
COVERAGE_FLOOR = 0.70


def _pad_strip(strip: np.ndarray, px: int, py: int = 4) -> np.ndarray:
    if strip.size == 0:
        return np.full((2 * py + 2, 2 * px + 2), 255, np.uint8)
    fill = int(np.median(strip))
    return cv.copyMakeBorder(strip, py, py, px, px, cv.BORDER_CONSTANT,
                             value=fill)


class RenderedLineReader:
    """PRIMARY backend: whole-line / pattern matching of rendered vocab."""

    name = 'render'

    def __init__(self):
        self.renderer = _Renderer()

    # -- scoring primitives -------------------------------------------------
    def whole_line_score(self, strip: np.ndarray, text: str) -> float:
        """Best TM score of `text` rendered to the strip's scale; wrong-width
        candidates are gated out (a short template inside a longer line can
        score deceptively high)."""
        sh, sw = strip.shape
        base_h = max(6, sh - 6)             # strip carries a 3px pad all round
        ink_w = max(1, sw - 6)
        padded = _pad_strip(strip, max(6, round(0.10 * sw)))
        best = 0.0
        for f in _HEIGHT_FACTORS:
            th = max(6, round(base_h * f))
            tpl = self.renderer.template(text, th)
            ratio = tpl.shape[1] / ink_w
            if not (WHOLE_LINE_ASPECT[0] <= ratio <= WHOLE_LINE_ASPECT[1]):
                continue
            if tpl.shape[0] >= padded.shape[0] or tpl.shape[1] >= padded.shape[1]:
                continue
            score = float(cv.matchTemplate(padded, tpl,
                                           cv.TM_CCOEFF_NORMED).max())
            # penalise uncovered strip ink, or a shorter candidate that is
            # a substring of the line wins on its perfect sub-window
            score *= min(1.0, tpl.shape[1] / ink_w) ** 0.5
            best = max(best, score)
        return best

    def best_whole_line(self, strip: np.ndarray,
                        candidates: list[str]) -> tuple[str, float]:
        best_text, best = '', 0.0
        for cand in candidates:
            s = self.whole_line_score(strip, cand)
            if s > best:
                best_text, best = cand, s
        return best_text, best

    def _locate(self, strip: np.ndarray, text: str,
                right_anchored: bool = False) -> tuple[float, int, int]:
        """Best (score, x0, x1) of `text` anywhere inside the strip."""
        sh, sw = strip.shape
        if sh < 4 or sw < 4:
            return (0.0, 0, 0)
        base_h = max(6, sh - 6)
        padded = _pad_strip(strip, 6)
        best = (0.0, 0, 0)
        for f in _HEIGHT_FACTORS:
            th = max(6, round(base_h * f))
            tpl = self.renderer.template(text, th)
            if tpl.shape[0] >= padded.shape[0] or tpl.shape[1] >= padded.shape[1]:
                continue
            res = cv.matchTemplate(padded, tpl, cv.TM_CCOEFF_NORMED)
            _, mx, _, (x, _y) = cv.minMaxLoc(res)
            x0 = x - 6                       # undo pad
            x1 = x0 + tpl.shape[1]
            if right_anchored and x1 < sw - max(8, round(0.06 * sw)):
                continue
            if mx > best[0]:
                best = (float(mx), max(0, x0), min(sw, x1))
        return best

    def read_number(self, strip: np.ndarray) -> tuple[int | None, float]:
        """Per-digit template sweep -> integer.  Whole-line scores cannot
        separate single-digit differences, digits can."""
        ys, xs = np.where(strip < _ink_threshold(strip))
        if len(xs) < 8:
            return None, 0.0
        tight = strip[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        digit_h = tight.shape[0]
        if digit_h < 6:
            return None, 0.0
        padded = _pad_strip(tight, 5, 5)
        hits: list[tuple[float, int, str, int]] = []
        for ch in '0123456789':
            for f in (0.9, 1.0, 1.1):
                th = max(6, round(digit_h * f))
                tpl = self.renderer.template(ch, th)
                if tpl.shape[0] >= padded.shape[0] \
                        or tpl.shape[1] >= padded.shape[1]:
                    continue
                res = cv.matchTemplate(padded, tpl, cv.TM_CCOEFF_NORMED)
                ys2, xs2 = np.where(res >= DIGIT_THRESH)
                for y, x in zip(ys2.tolist(), xs2.tolist()):
                    hits.append((float(res[y, x]), x, ch, tpl.shape[1]))
        if not hits:
            return None, 0.0
        hits.sort(reverse=True)
        kept: list[tuple[float, int, str, int]] = []
        for s, x, ch, w in hits:
            centre = x + w / 2
            if all(abs(centre - (kx + kw / 2)) > 0.55 * max(w, kw)
                   for _, kx, _, kw in kept):
                kept.append((s, x, ch, w))
        kept.sort(key=lambda t: t[1])
        digits = ''.join(ch for _, _, ch, _ in kept)
        if len(digits) > 3:      # task counts are 1-3 digits; more means the
            return None, 0.0     # sweep is reading letters as digits
        conf = float(np.mean([s for s, _, _, _ in kept]))
        try:
            return int(digits), conf
        except ValueError:
            return None, 0.0

    # -- pattern reads ------------------------------------------------------
    def read_counted(self, strip: np.ndarray,
                     suffixes: list[str]) -> tuple[str, float]:
        """Read '<N> <suffix>' lines ('6 Bloodsuckers', '140 Level 10+ Cogs').

        Also accepts a plain whole-line match (no count) so caption-style
        lines can use the same candidate lists.
        """
        sw = strip.shape[1]
        # suffix + digits variant: the suffix must both score well AND end
        # at the line's right edge; digits are read from the remainder only
        ranked = []
        for cand in suffixes:
            s, x0, x1 = self._locate(strip, cand, right_anchored=True)
            if s >= 0.45 and x0 > 0.04 * sw:
                ranked.append((s * ((x1 - x0) / sw) ** 0.5, s, cand, x0))
        ranked.sort(reverse=True)
        counted = ('', 0.0)
        for _, s, cand, x0 in ranked[:4]:
            left = strip[:, :max(0, x0 - 2)]
            if left.shape[1] < 6:
                continue
            num, dconf = self.read_number(left)
            if num is None:
                continue
            combined = min(s, dconf)
            if combined > counted[1]:
                counted = (f'{num} {cand}', combined)
        # a successful count+suffix parse beats a bare-suffix whole-line
        # match, which is exactly the submatch artifact ("Corporate
        # Raiders" scoring high inside "40 Corporate Raiders")
        if counted[1] >= ACCEPT:
            return counted
        text, score = self.best_whole_line(strip, suffixes)
        best = (text, score) if score > 0 else ('', 0.0)
        return counted if counted[1] > best[1] else best

    def read_progress(self, strip: np.ndarray) -> tuple[str, float]:
        """Read '<N> of <M> <verb>' on the progress bar."""
        best = ('', 0.0)
        for verb in vocab.PROGRESS_VERBS:
            sv, vx0, _vx1 = self._locate(strip, verb, right_anchored=True)
            if sv < 0.42:
                continue
            of_region = strip[:, :max(0, vx0)]
            so, ox0, ox1 = self._locate(of_region, 'of')
            if so < 0.42:
                continue
            left = strip[:, :max(0, ox0 - 2)]
            mid = strip[:, ox1 + 2:max(ox1 + 2, vx0 - 2)]
            n, cn = self.read_number(left)
            m, cm = self.read_number(mid)
            if n is None or m is None:
                continue
            conf = min(sv, so, cn, cm)
            if conf > best[1]:
                best = (f'{n} of {m} {verb}', conf)
        return best

    # -- TextReader interface -----------------------------------------------
    def read_line(self, line: TextLine, ctx: 'LineContext') -> LineReading:
        strip = line.strip
        if ctx.progress:
            text, conf = self.read_progress(strip)
        elif ctx.counted:
            text, conf = self.read_counted(strip, ctx.candidates)
        else:
            text, conf = self.best_whole_line(strip, ctx.candidates)
        if not text:
            return LineReading('', 0.0, 'none')
        return LineReading(text, conf, self.name)


# ---------------------------------------------------------------------------
# PaddleOCR fallback backend (lazy import; optional dependency)
# ---------------------------------------------------------------------------

# "N of M <verb>". Two OCR habits this has to survive, both seen on real bars:
# a zero read as the letter O ("O of 4 recovered"), and the space after "of"
# swallowed ("O of4 recovered"). Rejecting either sent the line to the
# rendered-line fallback, which guessed a plausible pair -- and a WRONG N/M is
# worse than none, because VERIFY trusts the book over its own tally.
_PROGRESS_RE = re.compile(r'([\dOo]+)\s*of\s*([\dOo]+)\s*([A-Za-z]+)')
_OCR_DIGITS = str.maketrans({'O': '0', 'o': '0'})


def _as_int(text: str) -> int:
    return int(text.translate(_OCR_DIGITS))


def _snap(text: str, candidates: list[str],
          cutoff: float = 72.0) -> tuple[str | None, float]:
    """Fuzzy-snap free text onto a vocabulary."""
    if not text or not candidates:
        return None, 0.0
    try:
        from rapidfuzz import fuzz, process
        got = process.extractOne(text, candidates, scorer=fuzz.ratio,
                                 score_cutoff=cutoff)
        if got is None:
            return None, 0.0
        return got[0], got[1] / 100.0
    except ImportError:
        import difflib
        got = difflib.get_close_matches(text, candidates, n=1,
                                        cutoff=cutoff / 100.0)
        if not got:
            return None, 0.0
        ratio = difflib.SequenceMatcher(None, text, got[0]).ratio()
        return got[0], ratio


class PaddleOcrReader:
    """PRIMARY backend: PaddleOCR free text + closed-field fuzzy snapping.

    The import is lazy so everything else works without PaddleOCR
    installed -- construct only after available() says True.
    """

    name = 'ocr'
    # TWO engines, one lock (measured 2026-08-03, all numbers on the CPU
    # wheel with a warm engine, scored 41/41 golden lines / 9/9 kinds on
    # every variant -- see TASK_READER.md "OCR engine speed"):
    #   _engine      -- the full det+rec PIPELINE, kept for callers whose ROI
    #                   holds SEVERAL lines that need finding (book_reset's
    #                   location box). Detection is PP-OCRv5_mobile_det: the
    #                   server det model the constructor used to default to
    #                   was 4-9x slower per predict (picker parse 31.1s ->
    #                   3.6s) for identical golden scores.
    #   _rec_engine  -- recognition ALONE, what raw_text uses: the card
    #                   parser's own line finder already located every strip,
    #                   so running paddle's detection over a known single
    #                   line re-did that work at ~10x the cost (picker parse
    #                   3.6s -> 1.4s, a book page 1.4s -> 0.4s).
    _engine = None
    _rec_engine = None
    # A rec predictor that ever THREW demotes raw_text to the pipeline path
    # permanently (a broken/absent TextRecognition must not retry per line).
    _rec_broken = False
    DET_MODEL = 'PP-OCRv5_mobile_det'
    REC_MODEL = 'en_PP-OCRv5_mobile_rec'
    # Guards both builds AND every predict. The builds are guarded because
    # the startup warm-up thread (navigate_mission) races the INIT worker's
    # first read; predicts are serialized because book_reset's location
    # fallback shares the pipeline and PaddleOCR makes no thread-safety
    # promise. The callers never legitimately overlap (the book is one
    # physical resource), so the lock costs nothing in the common case.
    _engine_lock = threading.RLock()

    @staticmethod
    def _import_paddle_first() -> None:
        """paddle and torch bundle INCOMPATIBLE cuDNN builds in this venv;
        whichever imports second dies with WinError 127.  paddleocr's
        paddlex dependency imports torch at package-import time, poisoning
        paddle.  So: load paddle's cuDNN first, then block torch (paddle
        inference never needs it) before paddleocr pulls it in."""
        import sys
        import paddle  # noqa: F401  (must come before paddleocr/torch)
        if 'torch' not in sys.modules:
            sys.modules['torch'] = None   # 'import torch' -> ImportError

    unavailable_reason: str | None = None

    @classmethod
    def available(cls) -> bool:
        try:
            cls._import_paddle_first()
            import paddleocr  # noqa: F401
            return True
        except Exception as exc:
            cls.unavailable_reason = f"{type(exc).__name__}: {exc}"
            return False

    @classmethod
    def _get_engine(cls):
        if cls._engine is None:
            with cls._engine_lock:
                if cls._engine is None:
                    cls._import_paddle_first()
                    from paddleocr import PaddleOCR
                    cls._engine = PaddleOCR(
                        use_textline_orientation=False,
                        use_doc_orientation_classify=False,
                        use_doc_unwarping=False,
                        # Explicit model names, not lang='en': naming the det
                        # model makes the constructor ignore lang, so the rec
                        # model must be named too (this is the same pair
                        # lang='en' used to resolve, bar the mobile det swap).
                        text_detection_model_name=cls.DET_MODEL,
                        text_recognition_model_name=cls.REC_MODEL,
                        # oneDNN off: the CPU paddle build cannot run PP-OCRv5
                        # detection through its oneDNN kernels
                        # (NotImplementedError on
                        # ConvertPirAttribute2RuntimeAttribute) and the failure
                        # surfaces as EMPTY TEXT, not as an error. Harmless on
                        # a GPU build -- oneDNN is a CPU-only backend either
                        # way.
                        enable_mkldnn=False,
                    )
        return cls._engine

    @classmethod
    def _get_rec_engine(cls):
        if cls._rec_engine is None:
            with cls._engine_lock:
                if cls._rec_engine is None:
                    cls._import_paddle_first()
                    from paddleocr import TextRecognition
                    cls._rec_engine = TextRecognition(model_name=cls.REC_MODEL)
        return cls._rec_engine

    @classmethod
    def shared_predict(cls, bgr: np.ndarray):
        """Full det+rec on the process-wide PIPELINE, serialized.

        For ROIs that hold several lines needing FINDING -- book_reset's
        location box is the one live caller. Single pre-cropped line strips
        go through ``shared_rec`` instead: detection there re-finds a line
        the card parser already found, at ~10x the cost.
        """
        engine = cls._get_engine()
        with cls._engine_lock:
            return engine.predict(bgr)

    @classmethod
    def shared_rec(cls, bgr: np.ndarray):
        """Recognition ALONE on the shared rec model, serialized."""
        engine = cls._get_rec_engine()
        with cls._engine_lock:
            return engine.predict(bgr)

    @classmethod
    def warm_up(cls) -> bool:
        """Build both shared engines NOW and pay their first-inference init.

        The builds cost many seconds and, left lazy, were paid inside the
        FIRST book trip that OCRed anything -- with the Shticker book open
        over the F1 panel, i.e. a blind, parked window mid-run.
        navigate_mission calls this from a background daemon thread at
        startup instead, so every book read runs at steady-state speed.
        Returns False (recording ``unavailable_reason``) only when the
        PIPELINE cannot come up; a rec-only failure just demotes raw_text to
        the pipeline path, exactly as it would at read time. Safe to race
        against any reader thanks to _engine_lock.
        """
        if not cls.available():
            return False
        # Dummy predicts flush the one-off kernel/graph setup the
        # constructors defer; content is irrelevant.
        blank = np.full((48, 160, 3), 128, dtype=np.uint8)
        try:
            cls.shared_predict(blank)
        except Exception as exc:
            cls.unavailable_reason = f"{type(exc).__name__}: {exc}"
            return False
        try:
            cls.shared_rec(blank)
        except Exception:
            cls._rec_broken = True
        return True

    def raw_text(self, strip: np.ndarray) -> tuple[str, float]:
        """OCR one gray line strip -> (text, rec confidence).

        Recognition only, no detection: the strip IS one found line, so the
        pipeline's det stage re-located it at ~10x the cost (measured
        2026-08-03; identical 41/41 golden lines both ways). The pipeline
        path below survives as the fallback for a rec predictor that cannot
        be built or ever threw.
        """
        if not PaddleOcrReader._rec_broken:
            try:
                return self._raw_text_rec(strip)
            except Exception:
                PaddleOcrReader._rec_broken = True
        return self._raw_text_pipeline(strip)

    def _raw_text_rec(self, strip: np.ndarray) -> tuple[str, float]:
        target_h = 48
        s = target_h / max(1, strip.shape[0])
        img = cv.resize(strip, (max(8, round(strip.shape[1] * s)), target_h),
                        interpolation=cv.INTER_LANCZOS4)
        # A slimmer border than the pipeline path's: rec normalizes the whole
        # image as one line and needs no room for detection boxes.
        img = cv.copyMakeBorder(img, 4, 4, 8, 8, cv.BORDER_CONSTANT,
                                value=int(np.median(img)))
        bgr = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
        results = self.shared_rec(bgr)
        if not results:
            return '', 0.0
        res = results[0]
        text = (res.get('rec_text') or '').strip()
        score = float(res.get('rec_score') or 0.0)
        if not text:
            return '', 0.0
        return text, score

    def _raw_text_pipeline(self, strip: np.ndarray) -> tuple[str, float]:
        target_h = 48
        s = target_h / max(1, strip.shape[0])
        img = cv.resize(strip, (max(8, round(strip.shape[1] * s)), target_h),
                        interpolation=cv.INTER_LANCZOS4)
        img = cv.copyMakeBorder(img, 16, 16, 24, 24, cv.BORDER_CONSTANT,
                                value=int(np.median(img)))
        bgr = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
        try:
            results = self.shared_predict(bgr)
        except Exception:
            return '', 0.0
        pieces: list[tuple[float, str, float]] = []
        for res in results:
            texts = res.get('rec_texts') or []
            scores = res.get('rec_scores') or []
            boxes = res.get('rec_boxes')
            for i, text in enumerate(texts):
                x = float(boxes[i][0]) if boxes is not None and len(boxes) > i \
                    else float(i)
                score = float(scores[i]) if i < len(scores) else 0.0
                pieces.append((x, text, score))
        if not pieces:
            return '', 0.0
        pieces.sort()
        text = ' '.join(p[1] for p in pieces).strip()
        conf = float(np.mean([p[2] for p in pieces]))
        return text, conf

    def read_line(self, line: TextLine, ctx: 'LineContext') -> LineReading:
        text, conf = self.raw_text(line.strip)
        if not text:
            return LineReading('', 0.0, 'none')
        cleaned = re.sub(r'\s+', ' ', text).strip()
        if ctx.progress:
            m = _PROGRESS_RE.search(cleaned)
            if m:
                verb, ratio = _snap(m.group(3), vocab.PROGRESS_VERBS)
                if verb:
                    return LineReading(
                        f'{_as_int(m.group(1))} of {_as_int(m.group(2))} {verb}',
                        conf * ratio, 'ocr+snap')
            return LineReading(cleaned, 0.3 * conf, self.name)
        if ctx.counted:
            m = re.match(r'(\d+)\s+(.+)', cleaned)
            if m and ctx.candidates:
                snapped, ratio = _snap(m.group(2), ctx.candidates)
                if snapped:
                    return LineReading(f'{int(m.group(1))} {snapped}',
                                       conf * ratio, 'ocr+snap')
        if ctx.candidates:
            # free-text fields snap only on a decisive match (a partial
            # vocabulary must not swallow genuinely new names)
            cutoff = 85.0 if ctx.free_text else 72.0
            snapped, ratio = _snap(cleaned, ctx.candidates, cutoff)
            if snapped:
                return LineReading(snapped, conf * ratio, 'ocr+snap')
        if ctx.free_text:
            return LineReading(cleaned, conf, self.name)
        return LineReading(cleaned, 0.4 * conf, self.name)


# ---------------------------------------------------------------------------
# Reader composition
# ---------------------------------------------------------------------------

@dataclass
class LineContext:
    role: str
    candidates: list[str] = field(default_factory=list)
    counted: bool = False              # '<N> <suffix>' pattern allowed
    progress: bool = False             # '<N> of <M> <verb>' pattern
    free_text: bool = False            # OCR may keep raw text


class CompositeReader:
    """Primary backend, with an optional secondary for CLOSED fields the
    primary leaves unsure.  Free-text fields never fall through -- raw OCR
    text is the wanted answer there."""

    def __init__(self, primary, fallback=None):
        self.primary = primary
        self.fallback = fallback

    @property
    def name(self) -> str:
        return f'{self.primary.name}+{self.fallback.name}' if self.fallback \
            else self.primary.name

    def read_line(self, line: TextLine, ctx: LineContext) -> LineReading:
        got = self.primary.read_line(line, ctx)
        closed = (ctx.candidates or ctx.progress) and not ctx.free_text
        if got.confidence >= ACCEPT or self.fallback is None or not closed:
            return got
        alt = self.fallback.read_line(line, ctx)
        return alt if alt.confidence > got.confidence else got


def default_reader(backend: str = 'auto'):
    """'auto' = PaddleOCR primary (+ dormant rendered-line secondary for
    closed fields); falls back to rendered-line matching alone when
    PaddleOCR is not installed."""
    if backend == 'render':
        return CompositeReader(RenderedLineReader())
    if backend == 'ocr':
        if not PaddleOcrReader.available():
            raise RuntimeError('PaddleOCR is not installed')
        return CompositeReader(PaddleOcrReader())
    if PaddleOcrReader.available():
        return CompositeReader(PaddleOcrReader(), RenderedLineReader())
    # The rendered-line fallback cannot read free text (NPC and building
    # names): it returns whatever vocabulary entry is nearest, so a card comes
    # back looking read rather than unread. Say so ONCE and loudly -- silence
    # here is what turned a broken paddle import into "the task parser is
    # wrong". See _import_paddle_first: importing torch first (cog detection
    # does) makes paddle's cuDNN load fail, and this is where that surfaces.
    _warn_no_ocr(PaddleOcrReader.unavailable_reason)
    return CompositeReader(RenderedLineReader())


_warned_no_ocr = False


def _warn_no_ocr(reason: str | None) -> None:
    global _warned_no_ocr
    if _warned_no_ocr:
        return
    _warned_no_ocr = True
    print(
        "WARNING: PaddleOCR is unavailable -- task/book text will be guessed "
        "from the closed vocabulary and is NOT trustworthy."
        + (f"\n         reason: {reason}" if reason else "")
    )


# ---------------------------------------------------------------------------
# Header classification
# ---------------------------------------------------------------------------

class HeaderClassifier:
    """Match the header strip against the slab-font templates."""

    def __init__(self, directory: Path = HEADER_DIR):
        self.templates: dict[str, np.ndarray] = {}
        for word in HEADER_WORDS:
            path = directory / f'{word.lower()}.png'
            if path.is_file():
                tpl = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
                if tpl is not None:
                    self.templates[word] = tpl

    def classify(self, strip: np.ndarray,
                 words: tuple[str, ...] | None = None) -> tuple[str, float]:
        """Best-scoring header word, optionally restricted to `words`.

        Restricting is not an optimisation: the matcher separates the six
        headings by hundredths, so every word the card demonstrably ISN'T is a
        way for it to be wrong (see parse_card's use of the icon-band label).

        The templates are scaled by HEIGHT alone, which leaves the correlation
        blind to how much of the strip a word actually explains: a template
        scaled to two thirds of the strip's width slides inside it and scores
        like a whole-word match.  So a candidate that spans the strip is
        preferred over one that does not -- see COVERAGE_FLOOR.
        """
        candidates = {w: t for w, t in self.templates.items()
                      if words is None or w in words}
        if not candidates:
            return '', 0.0
        sh, sw = strip.shape
        base_h = max(8, sh - 6)
        padded = _pad_strip(strip, max(8, round(0.12 * sw)))
        scored: list[tuple[float, float, str]] = []   # score, coverage, word
        for word, master in candidates.items():
            best = (0.0, 0.0)
            for f in _HEIGHT_FACTORS:
                th = max(8, round(base_h * f))
                s = th / master.shape[0]
                tpl = cv.resize(master,
                                (max(1, round(master.shape[1] * s)), th),
                                interpolation=cv.INTER_AREA if s < 1
                                else cv.INTER_LINEAR)
                # the strip may carry merged junk to one side, so the
                # template may be much narrower than the strip -- but
                # never wider
                if tpl.shape[1] > 1.30 * sw:
                    continue
                if tpl.shape[0] >= padded.shape[0] \
                        or tpl.shape[1] >= padded.shape[1]:
                    continue
                score = float(cv.matchTemplate(padded, tpl,
                                               cv.TM_CCOEFF_NORMED).max())
                if score > best[0]:
                    best = (score, tpl.shape[1] / sw)
            if best[0] > 0.0:
                scored.append((best[0], best[1], word))
        if not scored:
            return '', 0.0
        spanning = [c for c in scored if c[1] >= COVERAGE_FLOOR]
        score, _coverage, word = max(spanning or scored)
        return word, score


# ---------------------------------------------------------------------------
# Card parsing
# ---------------------------------------------------------------------------

def _inside(line: TextLine, box: tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = box
    return (x0 - 6 <= line.cx <= x1 + 6) and (y0 - 6 <= line.cy <= y1 + 6)


def _on_the_bar(line: TextLine, box: tuple[int, int, int, int]) -> bool:
    """Is ``line`` the "N of M ..." text printed on the progress bar?

    ``Card.bar_box`` is the bar's coloured FILL, not the bar: the unfilled
    remainder is the same cream as the card and nothing detects it.  A task at
    1 of 3 therefore paints only the left third, and the centred "1 of 3
    defeated" has its centre outside that box -- :func:`_inside` misses it, the
    card falls back to the bottom-line probe, and a 2-of-3 card (fill past the
    middle) works while a 1-of-3 card does not.  The fill is exactly as tall as
    the bar and starts at its left edge, so the ROW is the reliable half of the
    match; horizontally it is enough that the line overlaps at all.
    """
    x0, y0, x1, y1 = box
    return (y0 - 6 <= line.cy <= y1 + 6
            and line.x0 <= x1 + 6 and line.x1 >= x0 - 6)


# How much of the card's width the middle band spans.  Every line the layout
# puts on a card -- header, target, location, caption, progress bar -- is
# centred or spans the text column, so a line that never reaches the middle is
# not text (see :func:`_reaches_middle`).
_MIDDLE_BAND = (0.25, 0.75)


def _reaches_middle(line: TextLine, width: int) -> bool:
    """Could ``line`` be a line of body text, or is it scroll furniture?

    The scroll's rolled ends shade into small dark blobs that hug the card's
    left and right edges; one survives the ink filters as a 26 px "line" in the
    bottom-left corner of a real ToonTasks capture.  It is not readable text,
    but BOTH body-layout rules below are positional and a stray line beneath
    the text block breaks them: the progress bar is the bottom-most line, and
    the location block is read bottom-up until the first non-location.  Live
    that one blob cost a WANTED card its whole reading -- the location scan
    stopped before "Toontown Central", which left it in ``leftover``, which the
    wrapped-target join then glued onto the target line as "3 Cashbots
    ToontownCentral" (so the cog snapped to nothing and the hunt went generic),
    and the progress probe read the blob instead of "1 of 3 defeated".
    """
    return (line.x1 > _MIDDLE_BAND[0] * width
            and line.x0 < _MIDDLE_BAND[1] * width)


# A sliver at the very top/bottom of the crop, this much shorter than the
# card's own text, is the NEIGHBOURING card's ink (see :func:`_edge_sliver`).
_EDGE_SLIVER_PX = 3
_EDGE_SLIVER_H_FRAC = 0.6


def _edge_sliver(line: TextLine, card_h: int, typical_h: float) -> bool:
    """Is `line` the top of the NEXT card, clipped into this crop?

    `indoor_ui._card_box` measures a fixed rectangle off each Choose button,
    and on the 3-card panel that rectangle is ~8 px taller than the cards are
    apart -- so the first rows of the card below can land inside this card's
    crop.  Live (2026-08-06) that was six normalized rows of the next card's
    "WANTED" heading, which cleared ``BAND_H_MIN`` exactly, spanned the middle
    of the column, and so became the bottom-most "body line" of a card whose
    real text stops 150 px higher.

    Both body-layout rules are positional and read from the BOTTOM, which is
    `_reaches_middle`'s lesson through a different piece of junk: the location
    scan stopped on the sliver, so "Toontown Central" stayed in ``leftover``,
    the wrapped-target join glued it onto the target as "2 Bossbot Toontown
    Central", and `_parse_target`'s strict rule correctly refused a card that
    reads perfectly ("2 Bossbots" at the top of the same crop) -- so an
    ordinary cog hunt was never offered and ``--auto`` parked on the repeat
    guard.  Height alone is not enough to say this (a clipped line is still a
    line) and neither is touching the edge (a header can start at row 0), so
    it is both: a short band hard against a crop edge.
    """
    if typical_h <= 0 or line.h >= _EDGE_SLIVER_H_FRAC * typical_h:
        return False
    return line.y0 <= _EDGE_SLIVER_PX or line.y1 >= card_h - _EDGE_SLIVER_PX


def _caption_of(line: TextLine,
                icon: tuple[int, int, int, int]) -> bool:
    ix0, iy0, ix1, iy1 = icon
    ih = iy1 - iy0
    if not (iy1 - 4 <= line.y0 <= iy1 + 0.6 * ih):
        return False
    overlap = min(line.x1, ix1 + 40) - max(line.x0, ix0 - 40)
    return overlap > 0.3 * (line.x1 - line.x0)


def _apply_location(loc: Location, text: str) -> bool:
    """Fold one location line into `loc`; True if recognised."""
    if text == vocab.ANYWHERE:
        loc.anywhere = True
    elif text == vocab.ANY_STREET:
        loc.any_street = True
    elif text == vocab.ANY_NEIGHBORHOOD:
        loc.any_neighborhood = True
    elif text == vocab.TOON_HQ:
        loc.toon_hq = True
    elif text == vocab.PLAYGROUND_SLOT:
        # The street slot saying "the building is in the playground". It sets
        # nothing: the playground's own NAME is the line below it and fills
        # `loc.playground` on the next pass. Recognising it is the whole job --
        # unrecognised, the location scan stops here and the word ends up glued
        # to the building name (see vocab.PLAYGROUND_SLOT). It must NOT set
        # `loc.street`, which is a graphs.json key everywhere downstream.
        pass
    elif text in vocab.IN_PLAYGROUND:
        loc.playground = vocab.IN_PLAYGROUND[text]
    elif text in vocab.PLAYGROUNDS:
        loc.playground = text
    elif text in vocab.COG_HQS:
        loc.playground = text
    elif text in vocab.ALL_STREETS:
        loc.street = text
    else:
        return False
    return True


_TARGET_RE = re.compile(r'^(?:(\d+)\s+)?(.*)$')
_LEVEL_RE = re.compile(r'Level (\d+)\+ (.+)$')
_STORY_RE = re.compile(r'(\w+)\+ Story (?:(\w+) )?Buildings?$')
_STORY_NUM = {w: i + 1 for i, w in enumerate(vocab.STORY_WORDS)}


def _parse_target(text: str, task: Task, *, strict: bool = False) -> None:
    """Fill target fields of `task` from a read target string.

    ``strict`` is for the WANTED / DEFEAT card's own target line, where the
    vocabulary is CLOSED: every card the game prints there names a suit, a
    plural, a department, the generic word, or a building spec.  A body that
    matches none of them is therefore a failed READ, not an exotic cog -- and
    keeping it as ``task.cog`` is how a garbled line becomes a runnable
    mission (FM-71, live 2026-08-05: a card that came back
    ``raw_lines=["Box O' Crayons", 'No OK']`` with header confidence 0.0, no
    count and no progress bar was published as ``DEFEAT_COG cog='No OK'``,
    ``supported=True``.  The resolver could not place "No OK" on any street,
    so it fell through to "generic cogs: any street works", sent the toon to
    Loopy Lane, and spent three resets and the whole ``max_resets`` budget on
    a task that does not exist).

    That is FM-28's lesson one card-kind over: the ``from:`` caption is only
    believed on an ``ocr+snap`` because a GUESSED suit picks the wrong street.
    The difference is that a RECOVER card with no readable source is still a
    real task -- a generic hunt is what most of them mean -- while a WANTED
    card whose target did not read is a card nobody read.  So this refuses
    rather than generalising: the text is kept for the dashboard, the task is
    marked unsupported, and ``--auto`` moves to the next runnable option.
    """
    m = _TARGET_RE.match(text)
    if not m:
        return
    if m.group(1):
        task.count = int(m.group(1))
    body = m.group(2).strip()
    sm = _STORY_RE.search(body)
    if sm:
        task.kind = 'DEFEAT_BUILDING'
        task.supported = False
        task.stories = _STORY_NUM.get(sm.group(1))
        task.dept = sm.group(2)
        return
    lm = _LEVEL_RE.search(body)
    if lm:
        task.min_level = int(lm.group(1))
        body = lm.group(2)
    if body in vocab.COG_PLURALS:
        task.cog = vocab.COG_PLURALS[body]
    elif body in vocab.COG_NAMES:
        task.cog = body
    elif body in vocab.DEPT_PLURALS:
        task.cog = vocab.DEPT_PLURALS[body]
    elif body in vocab.GENERIC_COG_WORDS:
        task.cog = body
    else:
        task.cog = body or None
        if strict:
            task.supported = False


_ARTICLE_RE = re.compile(r'^[Tt]he\s+')
# Suit names that START with the article, so it must not be stripped off them.
_ARTICLED_COG_NAMES = frozenset(
    n for n in vocab.COG_NAMES if _ARTICLE_RE.match(n))


def _parse_cog_source(text: str, task: Task) -> None:
    """Fill the cog fields from a RECOVER card's "from:" caption.

    The caption is a WANTED target line without its count, so it goes through
    the same parser -- generic ('The Cogs' -> ``cog='Cogs'``), department
    ('The Sellbots' -> ``cog='Sellbot'``), level-gated and specific forms all
    land in the fields the resolver already reads.  The article is the game's
    own and comes off first, except on the two suits whose NAME begins with it.
    """
    body = text.strip()
    if body not in _ARTICLED_COG_NAMES:
        body = _ARTICLE_RE.sub('', body, count=1)
    _parse_target(body, task)


def _location_candidates() -> list[str]:
    return vocab.location_line_candidates()


def parse_card(card_bgr: np.ndarray, reader=None,
               slot: int | None = None) -> Task | None:
    """Read one card crop (any resolution) into a Task."""
    reader = reader or default_reader()
    card = card_bgr if isinstance(card_bgr, Card) else normalize_card(card_bgr)
    lines = find_lines(card)
    if not lines:
        return None
    ch = card.bgr.shape[0]

    task = Task(kind='')
    fc = task.field_confidence
    readings: list[tuple[TextLine, LineReading]] = []

    def record(line: TextLine, reading: LineReading) -> LineReading:
        readings.append((line, reading))
        return reading

    # ---- header ---- (found here, CLASSIFIED below: which words it can be
    # depends on whether the icon band carries a label)
    header_line = None
    for line in lines:
        if line.cy < 0.22 * ch and line.h >= 0.6 * max(l.h for l in lines):
            header_line = line
            break

    body_lines = [l for l in lines if l is not header_line]

    # ---- structural grouping ----
    bar_line = None
    if card.bar_box:
        for line in body_lines:
            if _on_the_bar(line, card.bar_box):
                bar_line = line
                break
    # a line vertically inside the icon band (not under it) is the card's
    # "from:" / "Return to:" label sitting between the two portraits
    mid_label = None
    if card.icon_boxes:
        iy0 = min(b[1] for b in card.icon_boxes)
        iy1 = max(b[3] for b in card.icon_boxes)
        ih = iy1 - iy0
        for line in body_lines:
            if line is bar_line:
                continue
            if iy0 - 8 <= line.cy <= iy1 - 0.15 * ih:
                mid_label = line
                break

    # ---- kind (needed BEFORE caption grouping: only the CAPTIONED kinds have
    # icon captions; on WANTED cards the target line sits under the icon
    # exactly where a caption would).
    #
    # The mid-band label is a better witness than the header template: it says
    # what the two icons MEAN ("from:" a cog, "to:" an NPC, "Return to:" a
    # turn-in), and the three words are far more separable at caption size than
    # six slab-font headings are. ----
    mid_reading = None
    if mid_label is not None:
        mid_reading = record(mid_label, reader.read_line(
            mid_label, LineContext(
                'label', list(LABEL_KINDS))))
        mid_label.role = 'label'

    # Two strong signals settle the kind before the header is consulted at all:
    # a pale-GREEN poster is a finished task whatever it once was, and the
    # icon-band label names the kind outright.
    kind = ''
    if card.green_frac >= GREEN_CARD_FRAC:
        kind = 'COMPLETE'
    elif mid_reading is not None and mid_reading.confidence >= ACCEPT:
        kind = LABEL_KINDS.get(mid_reading.text, '')

    # The header templates are the only reader for the heading (the slab font
    # ships as a Panda3D .bam and cannot be rendered like the body font), and
    # they are a WEAK matcher -- the words separate by hundredths. So they are
    # asked the narrowest question the rest of the card leaves open: one word to
    # corroborate when the kind is already known, otherwise the three kinds that
    # print no label. Six-way, DELIVER outscores DEFEAT on the DEFEAT fixture,
    # 0.411 to 0.405.
    classifier = _get_header_classifier()
    header_word, header_conf = ('', 0.0)
    if header_line is not None:
        header_word, header_conf = classifier.classify(
            header_line.strip,
            (KIND_HEADING.get(kind, kind),) if kind else
            HEADER_WORDS if mid_label is not None else UNLABELLED_HEADERS)
        header_line.role = 'header'
        record(header_line, LineReading(header_word, header_conf, 'header'))
    fc['header'] = header_conf

    kind = kind or header_word or 'WANTED'

    captions: list[TextLine] = []
    if kind in CAPTIONED_KINDS:
        for icon in sorted(card.icon_boxes, key=lambda b: b[0]):
            for line in body_lines:
                if line is bar_line or line is mid_label \
                        or line in captions:
                    continue
                if _caption_of(line, icon):
                    captions.append(line)
                    break

    middling = [l for l in body_lines
                if l is not bar_line and l is not mid_label
                and l not in captions
                and _reaches_middle(l, card.bgr.shape[1])]
    typical_h = float(np.median([l.h for l in middling])) if middling else 0.0
    plain = [l for l in middling if not _edge_sliver(l, ch, typical_h)]
    # everything below the icon band (or below the header) is body text
    icon_bottom = max((b[3] for b in card.icon_boxes), default=0)
    caption_bottom = max((c.y1 for c in captions), default=icon_bottom)
    plain = [l for l in plain if l.y0 >= caption_bottom - 6]

    # ---- progress ("N of M defeated"): over the green bar when one is
    # detected; otherwise probe the bottom-most body line (an unstarted
    # task renders the bar unfilled, which the colour detector misses) ----
    if bar_line is None and kind in PROGRESS_KINDS \
            and plain:
        probe = max(plain, key=lambda l: l.y0)
        got = reader.read_line(probe, LineContext('progress', progress=True))
        if got.confidence >= ACCEPT and re.match(r'\d+ of \d+', got.text):
            bar_line = probe
            plain.remove(probe)
    if bar_line is not None:
        bar_line.role = 'progress'
        got = record(bar_line, reader.read_line(
            bar_line, LineContext('progress', progress=True)))
        m = re.match(r'(\d+) of (\d+)', got.text)
        if m:
            task.progress = (int(m.group(1)), int(m.group(2)))
            fc['progress'] = got.confidence

    # ---- location block: read plain lines bottom-up ----
    # With a real OCR primary, only an 'ocr+snap' reading may CLAIM a line as
    # a location. A 'render'-sourced answer here means the primary READ
    # different text that snapped onto no location -- and the rendered
    # fallback cannot say "not in vocabulary", it returns the nearest entry
    # whatever the line says (FM-24's lesson, resurfaced 2026-08-03 through
    # this scan: "Toonfown Post Office" -- paddle's read of the Post Office
    # card's building line, 50.0 against every location at cutoff 72 -- was
    # answered 'Toontown Central' at 0.62 by the fallback's rendered
    # "Toontown" prefix, the scan ate the line as a third location, and the
    # VISIT resolved to "no building name to match" with the Post Office
    # sitting in the loopylane graph). Render-only installs keep the old
    # behaviour: there every reading is 'render' and the degradation is
    # already warned about loudly.
    ocr_primary = isinstance(getattr(reader, 'primary', None), PaddleOcrReader)
    loc_cands = _location_candidates()
    location_readings: list[tuple[TextLine, LineReading]] = []
    leftover: list[TextLine] = []
    for line in sorted(plain, key=lambda l: -l.y0):
        got = reader.read_line(line, LineContext('location', loc_cands))
        corroborated = got.source == 'ocr+snap' or not ocr_primary
        if got.confidence >= LOC_ACCEPT and corroborated and not leftover:
            line.role = 'location'
            location_readings.append((line, got))
        else:
            leftover.append(line)
    leftover.reverse()

    # ---- kind-specific fields ----
    def read_open(line: TextLine, role: str, fld: str,
                  candidates: list[str] | None = None) -> LineReading:
        """Open-vocabulary field: raw OCR text, snapped only when a partial
        vocabulary decisively covers it; raw results are flagged."""
        line.role = role
        got = record(line, reader.read_line(line, LineContext(
            role, candidates or [], free_text=True)))
        if got.text and got.source != 'ocr+snap':
            task.raw_fields.add(fld)
        return got

    def claim_building(lines: list[TextLine]) -> None:
        """Body lines above the recognised locations = the building name.

        A building name wraps over as many lines as it needs ("The Chattering /
        Chronicle"), so every leftover line is read and joined.  Shared by
        VISIT and COMPLETE: a finished task is handed in at a named building
        just as often as at Toon HQ, and reading that name is the whole
        difference between driving there and reporting the card unresolvable.
        """
        parts, confs = [], []
        for line in lines:
            got = read_open(line, 'building', 'building',
                            vocab.building_names())
            if got.text:
                parts.append(got.text)
                confs.append(got.confidence)
        if parts:
            task.location.building = ' '.join(parts)
            fc['building'] = float(min(confs))

    if kind == 'COMPLETE':
        task.kind = 'COMPLETE'
        caps = sorted(captions, key=lambda l: l.x0)
        if caps:
            # Whatever the task WAS: a summary ("Ride On The Trolley") on a
            # plain task, the recovered item on a finished RECOVER. Display
            # only -- where to hand it in is the "Return to:" block below.
            got = read_open(caps[0], 'summary', 'summary')
            task.summary = got.text or None
            fc['summary'] = got.confidence
        if len(caps) > 1:
            got = read_open(caps[1], 'npc', 'npc')
            task.npc = got.text or None
            fc['npc'] = got.confidence
        if leftover:
            claim_building(leftover)
            leftover = []
    elif kind == 'RECOVER':
        task.kind = 'RECOVER'
        caps = sorted(captions, key=lambda l: l.x0)
        if caps:
            got = read_open(caps[0], 'item', 'item')
            task.item = got.text or None
            fc['item'] = got.confidence
        if len(caps) > 1:
            caps[1].role = 'cog'
            got = record(caps[1], reader.read_line(caps[1], LineContext(
                'cog', vocab.cog_source_candidates())))
            fc['cog'] = got.confidence
            if got.source == 'ocr+snap':
                _parse_cog_source(got.text, task)
            else:
                # Never INVENT a source.  A guessed suit name is far worse
                # than none: it picks the street by that suit's department and
                # arms homing on that one name, so the toon walks past every
                # cog the item actually drops from.  Left unset the hunt is
                # generic, which is what a RECOVER card most often means -- and
                # the rendered-line fallback, which returns the NEAREST
                # vocabulary entry whatever the line says, is exactly the
                # reader that used to guess here (it answered "Big Wigs" to
                # "The Cogs").
                task.raw_fields.add('cog')
    elif kind == 'RECOVER_ACTIVITY':
        # "Recover 4 Goldfish BY: Fishing". Headed RECOVER like a cog card and
        # laid out like one, so only the label tells them apart -- and getting
        # that wrong is expensive: read as a cog source, "Fishing" snaps onto
        # nothing, which leaves a GENERIC hunt and sends the toon to farm a
        # street for an item no cog carries.
        task.kind = 'RECOVER_ACTIVITY'
        caps = sorted(captions, key=lambda l: l.x0)
        if caps:
            got = read_open(caps[0], 'item', 'item')
            task.item = got.text or None
            fc['item'] = got.confidence
        if len(caps) > 1:
            caps[1].role = 'activity'
            got = record(caps[1], reader.read_line(
                caps[1], LineContext('activity', vocab.ACTIVITIES)))
            task.activity = got.text or None
            fc['activity'] = got.confidence
        # WHICH activity decides whether the card is runnable, so this has to
        # come after the read rather than before it. Fishing the bot can do
        # (`fishing_session.py`); every other "by:" word stays refused, which
        # is what reading the label bought in the first place -- unrecognised,
        # a "by:" card is a cog recover whose source snapped onto nothing, i.e.
        # a GENERIC hunt for an item no cog carries (FM-28).
        task.supported = task.activity in vocab.SUPPORTED_ACTIVITIES
    elif kind in ('VISIT', 'DELIVER'):
        # Same card, one icon apart: a DELIVER card carries the ITEM on the
        # left and the NPC on the right, a VISIT card only the NPC. Both are
        # finished by walking into the building under the captions, so they
        # resolve, plan and run identically from here on.
        task.kind = kind
        caps = sorted(captions, key=lambda l: l.x0)
        if kind == 'DELIVER' and len(caps) > 1:
            got = read_open(caps[0], 'item', 'item')
            task.item = got.text or None
            fc['item'] = got.confidence
            caps = caps[1:]
        if caps:
            got = read_open(caps[0], 'npc', 'npc')
            task.npc = got.text or None
            fc['npc'] = got.confidence
        if leftover:
            claim_building(leftover)
            leftover = []
    else:                                   # WANTED / DEFEAT
        task.kind = 'DEFEAT_COG'
        target_lines = leftover or plain[:1]
        if not leftover and target_lines:
            # The scan CLAIMED the target line as a location, and a line
            # cannot be both: "2 Bossbots" snapped onto the Cog HQ "Bossbot
            # HQ" at 0.73, which outranks the card's real "Toontown Central"
            # in the fold below simply by sitting higher up the card.  The
            # target vocabulary is the narrower question and it is asked
            # right here, so the location claim is the one to drop.
            location_readings = [(l, g) for l, g in location_readings
                                 if l is not target_lines[0]]
        target_cands = vocab.cog_target_candidates() \
            + vocab.building_target_candidates()
        if len(target_lines) == 1:
            got = record(target_lines[0], reader.read_line(
                target_lines[0],
                LineContext('target', target_cands, counted=True)))
            target_lines[0].role = 'target'
            _parse_target(got.text, task, strict=True)
            fc['target'] = got.confidence
        elif len(target_lines) >= 2:
            text, conf = _read_wrapped_target(
                reader, target_lines[:2], target_cands)
            for line in target_lines[:2]:
                line.role = 'target'
            record(target_lines[0], LineReading(text, conf, 'wrapped'))
            _parse_target(text, task, strict=True)
            fc['target'] = conf
        leftover = []

    # ---- fold locations ----
    for line, got in location_readings:
        record(line, got)
        if _apply_location(task.location, got.text):
            fc.setdefault('location', 1.0)
            fc['location'] = min(fc['location'], got.confidence)
    for line in leftover:                   # unclaimed lines: keep raw
        got = record(line, reader.read_line(
            line, LineContext('unknown', loc_cands, free_text=True)))
        if got.text and _apply_location(task.location, got.text):
            fc.setdefault('location', got.confidence)

    if task.progress and task.count is None:
        task.count = task.progress[1]
    task.slot = slot
    readings.sort(key=lambda pair: (pair[0].y0, pair[0].x0))
    task.raw_lines = [r.text for _, r in readings]
    essentials = [v for v in fc.values() if v > 0] or [0.0]
    task.confidence = float(min(essentials))
    task._lines = readings              # for debug overlays
    return task


def _read_wrapped_target(reader, lines: list[TextLine],
                         candidates: list[str]) -> tuple[str, float]:
    """A DEFEAT target can wrap ('7 Five+ Story Lawbot / Buildings')."""
    primary = reader.primary if isinstance(reader, CompositeReader) else reader
    if isinstance(primary, PaddleOcrReader):
        # OCR both fragments raw, join, then snap the joined suffix.
        t1, c1 = primary.raw_text(lines[0].strip)
        t2, c2 = primary.raw_text(lines[1].strip)
        joined = re.sub(r'\s+', ' ', f'{t1} {t2}').strip()
        conf = min(c1, c2) if t1 and t2 else 0.0
        m = re.match(r'(\d+)\s+(.+)', joined)
        if m:
            snapped, ratio = _snap(m.group(2), candidates)
            if snapped:
                return f'{int(m.group(1))} {snapped}', conf * ratio
        snapped, ratio = _snap(joined, candidates)
        if snapped:
            return snapped, conf * ratio
        return joined, 0.4 * conf
    # rendered-line matching: try every 2-line split of every candidate
    best = ('', 0.0)
    for cand in candidates:
        words = cand.split(' ')
        for cut in range(1, len(words)):
            head, tail = ' '.join(words[:cut]), ' '.join(words[cut:])
            t1, c1 = primary.read_counted(lines[0].strip, [head])
            if c1 < 0.4:
                continue
            c2 = primary.whole_line_score(lines[1].strip, tail)
            conf = min(c1, c2)
            if conf > best[1]:
                best = (f'{t1} {tail}', conf)
    return best


_header_classifier: HeaderClassifier | None = None


def _get_header_classifier() -> HeaderClassifier:
    global _header_classifier
    if _header_classifier is None:
        _header_classifier = HeaderClassifier()
    return _header_classifier


# ---------------------------------------------------------------------------
# Full-frame panel reading
# ---------------------------------------------------------------------------

def detect_slot_markers(frame: np.ndarray) -> dict[int, tuple[float, float]]:
    """Find the red circled slot digits -> {slot: (cx, cy)} in frame px."""
    sx = frame.shape[1] / REF_FRAME[0]
    sy = frame.shape[0] / REF_FRAME[1]
    mask = _red_marker_mask(frame)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, cent = cv.connectedComponentsWithStats(mask)
    found: dict[int, tuple[float, float, float]] = {}
    ref_d = 13.0 * (sx + sy) / 2
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not (0.5 * ref_d <= w <= 1.8 * ref_d
                and 0.5 * ref_d <= h <= 1.8 * ref_d):
            continue
        if h == 0 or not (0.65 <= w / h <= 1.5):
            continue
        if area < 0.35 * w * h:
            continue
        cx, cy = float(cent[i][0]), float(cent[i][1])
        col = min(range(2), key=lambda c: abs(cx - MARKER_COLS[c] * sx))
        row = min(range(2), key=lambda r: abs(cy - MARKER_ROWS[r] * sy))
        dist = max(abs(cx - MARKER_COLS[col] * sx),
                   abs(cy - MARKER_ROWS[row] * sy))
        if dist > MARKER_GRID_TOL * max(sx, sy):
            continue
        slot = 1 + col * 2 + row       # column-major: 1 TL, 2 BL, 3 TR, 4 BR
        if slot not in found or dist < found[slot][2]:
            found[slot] = (cx, cy, dist)
    return {slot: (cx, cy) for slot, (cx, cy, _) in found.items()}


def slot_roi(marker: tuple[float, float],
             frame_shape) -> tuple[int, int, int, int]:
    sx = frame_shape[1] / REF_FRAME[0]
    sy = frame_shape[0] / REF_FRAME[1]
    cx, cy = marker
    x0 = round(cx + CARD_OFFSET[0] * sx)
    y0 = round(cy + CARD_OFFSET[1] * sy)
    x1 = round(x0 + CARD_SIZE[0] * sx)
    y1 = round(y0 + CARD_SIZE[1] * sy)
    return (max(0, x0), max(0, y0),
            min(frame_shape[1], x1), min(frame_shape[0], y1))


def read_task_panel(frame: np.ndarray, reader=None) -> list[SlotReading]:
    """Read the End-key task view -> one SlotReading per visible slot."""
    reader = reader or default_reader()
    markers = detect_slot_markers(frame)
    out: list[SlotReading] = []
    for slot in sorted(markers):
        roi = slot_roi(markers[slot], frame.shape)
        crop = frame[roi[1]:roi[3], roi[0]:roi[2]]
        card = normalize_card(crop)
        # blank scrolls have no icon, no green body, no bar: their only
        # "ink" is roll/curl shading, which fools any raw ink-fraction test
        occupied = (bool(card.icon_boxes)
                    or card.green_frac >= GREEN_CARD_FRAC
                    or card.bar_box is not None)
        task = parse_card(card, reader, slot=slot) if occupied else None
        if task is not None and not task.raw_lines:
            occupied, task = False, None
        out.append(SlotReading(slot, occupied, task, roi))
    return out


# ---------------------------------------------------------------------------
# Header harvesting (dev tool)
# ---------------------------------------------------------------------------

_HARVEST_SPEC = [
    # (word, image, crop x0,y0,x1,y1 or None, strip x-fraction sub-range)
    ('WANTED', 'reference_ui/tasks/6_bloodsuckers.jpg', None, None),
    ('RECOVER', 'reference_ui/tasks/key_from_legal_eagle.webp', None, None),
    ('DEFEAT', 'reference_ui/tasks/25-10-11_toonnewshascompetition.webp',
     (0, 0, 560, 330), None),
    # VISIT was harvested from 25-10-11_toonnewshascompetition.webp as the
    # (0.6, 1.0) tail of a strip with a corner of the DEFEAT card merged into
    # it -- 98x38 for a word whose ink is 102x30, i.e. aspect 2.58 against the
    # 3.40 it is matched on.  Scaled by height that template is only 0.60 of a
    # real strip's width, so it could never explain a whole word and VISIT
    # scored 0.356 on a card that plainly says VISIT, against DEFEAT's 0.351.
    # 45 antialiased pixels between two captures of the SAME card were enough
    # to flip it, and one did (2026-08-01, toontasks_1_visit_2.png).  Harvested
    # from the book poster instead it is 102x30 and scores 0.755 there.
    ('VISIT', 'reference_ui/tasks_book/toontasks_1_visit.png',
     (142, 105, 386, 277), None),
    ('COMPLETE',
     'reference_ui/tasks/ttrealms-screenshot-2026-07-22-00-10-48-75326.png',
     (143, 133, 390, 318), None),
    # The only DELIVER capture is a book page, so the crop is the poster box
    # detect_task_cards reports for it.
    ('DELIVER', 'reference_ui/tasks_book/toontasks_1_deliver.png',
     (142, 105, 386, 277), None),
]


def harvest_headers(out_dir: Path = HEADER_DIR) -> None:
    """Cut the header words out of the reference images -> templates."""
    out_dir.mkdir(exist_ok=True)
    for word, rel, crop, sub in _HARVEST_SPEC:
        img = cv.imread(str(BASE_DIR / rel))
        if img is None:
            raise SystemExit(f'missing reference image {rel}')
        if crop:
            img = img[crop[1]:crop[3], crop[0]:crop[2]]
        card = normalize_card(img)
        lines = find_lines(card)
        header = next((l for l in lines
                       if l.cy < 0.25 * card.bgr.shape[0]), None)
        if header is None:
            raise SystemExit(f'no header line found for {word}')
        strip = header.strip
        if sub:
            strip = strip[:, round(sub[0] * strip.shape[1]):
                          round(sub[1] * strip.shape[1])]
        cv.imwrite(str(out_dir / f'{word.lower()}.png'), strip)
        print(f'{word}: {header.strip.shape[1]}x{header.strip.shape[0]} '
              f'-> {out_dir / (word.lower() + ".png")}')


# ---------------------------------------------------------------------------
# Debug overlay + CLI
# ---------------------------------------------------------------------------

_ROLE_COLORS = {
    'header': (200, 0, 200), 'target': (0, 160, 255),
    'location': (0, 200, 0), 'progress': (0, 128, 255),
    'npc': (255, 128, 0), 'item': (255, 0, 128), 'cog': (128, 0, 255),
    'summary': (255, 200, 0), 'label': (128, 128, 128),
    'activity': (0, 90, 255),
    'building': (0, 220, 180), '': (180, 180, 180),
}


def annotate_card(card: Card, task: Task | None) -> np.ndarray:
    out = card.bgr.copy()
    for x0, y0, x1, y1 in card.icon_boxes:
        cv.rectangle(out, (x0, y0), (x1, y1), (255, 200, 100), 1)
    if card.bar_box:
        b = card.bar_box
        cv.rectangle(out, (b[0], b[1]), (b[2], b[3]), (80, 200, 80), 1)
    if task is not None:
        for line, reading in getattr(task, '_lines', []):
            color = _ROLE_COLORS.get(line.role, (180, 180, 180))
            cv.rectangle(out, (line.x0, line.y0), (line.x1, line.y1),
                         color, 1)
            label = f'{reading.text} ({reading.confidence:.2f})'
            ty = line.y0 - 3 if line.y0 > 12 else line.y1 + 12
            cv.putText(out, label, (line.x0, ty), cv.FONT_HERSHEY_SIMPLEX,
                       0.35, (0, 0, 0), 2, cv.LINE_AA)
            cv.putText(out, label, (line.x0, ty), cv.FONT_HERSHEY_SIMPLEX,
                       0.35, color, 1, cv.LINE_AA)
    return out


def _print_task(task: Task | None, prefix: str = '') -> None:
    if task is None:
        print(f'{prefix}(empty)')
        return
    bits = [task.kind]
    if task.count is not None:
        bits.append(f'count={task.count}')
    if task.min_level is not None:
        bits.append(f'min_level={task.min_level}')
    if task.stories is not None:
        bits.append(f'stories={task.stories}+')
    if task.dept:
        bits.append(f'dept={task.dept}')
    for name in ('cog', 'npc', 'item', 'summary'):
        value = getattr(task, name)
        if value:
            bits.append(f'{name}={value!r}')
    if task.progress:
        bits.append(f'progress={task.progress[0]}/{task.progress[1]}')
    loc = task.location
    loc_bits = [f'{k}={getattr(loc, k)!r}' for k in
                ('building', 'street', 'playground') if getattr(loc, k)]
    loc_bits += [k for k in ('anywhere', 'any_street', 'any_neighborhood',
                             'toon_hq') if getattr(loc, k)]
    if loc_bits:
        bits.append('loc[' + ' '.join(loc_bits) + ']')
    if not task.supported:
        bits.append('UNSUPPORTED')
    bits.append(f'conf={task.confidence:.2f}')
    print(prefix + ' '.join(bits))
    print(prefix + '  lines: ' + ' | '.join(task.raw_lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('image', nargs='?')
    ap.add_argument('--debug-output')
    ap.add_argument('--backend', choices=('auto', 'render', 'ocr'),
                    default='auto')
    ap.add_argument('--harvest-headers', action='store_true')
    args = ap.parse_args()

    if args.harvest_headers:
        harvest_headers()
        return
    if not args.image:
        raise SystemExit('image path required (or --harvest-headers)')
    frame = cv.imread(args.image)
    if frame is None:
        raise SystemExit(f'could not read {args.image}')
    reader = default_reader(args.backend)

    markers = detect_slot_markers(frame)
    debug = None
    if markers:
        print(f'panel mode: slots {sorted(markers)}')
        readings = read_task_panel(frame, reader)
        debug = frame.copy()
        for sr in readings:
            state = 'occupied' if sr.occupied else 'empty'
            print(f'slot {sr.slot}: {state}')
            _print_task(sr.task, '  ')
            if sr.roi:
                color = (0, 200, 0) if sr.occupied else (160, 160, 160)
                cv.rectangle(debug, (sr.roi[0], sr.roi[1]),
                             (sr.roi[2], sr.roi[3]), color, 2)
                cv.putText(debug, f'{sr.slot}: '
                           + (sr.task.kind if sr.task else state),
                           (sr.roi[0] + 4, sr.roi[1] - 6),
                           cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    else:
        print('card mode')
        panels = []
        for i, crop in enumerate(extract_cards(frame)):
            card = normalize_card(crop)
            task = parse_card(card, reader)
            print(f'card {i}:')
            _print_task(task, '  ')
            panels.append(annotate_card(card, task))
        if panels:
            width = max(p.shape[1] for p in panels)
            padded = [cv.copyMakeBorder(p, 0, 8, 0, width - p.shape[1],
                                        cv.BORDER_CONSTANT,
                                        value=(40, 40, 40))
                      for p in panels]
            debug = np.vstack(padded)
    if args.debug_output and debug is not None:
        cv.imwrite(args.debug_output, debug)
        print(f'debug overlay -> {args.debug_output}')


if __name__ == '__main__':
    main()


# ---------------------------------------------------------------------------
# Shticker-book ToonTasks page (the live source; the End key does nothing)
# ---------------------------------------------------------------------------
#
# The End-key overlay this module was originally written against does not exist
# in TTR -- pressing End was verified live to do nothing at all.  Tasks live on
# the Shticker book's ToonTasks page (the 5th tab).  Its cards are the same
# parchment posters, so `normalize_card` / `parse_card` work unchanged; only
# LOCATING them differs.
#
# `detect_slot_markers` cannot find them: it keys on a red circled digit which
# is the *item quantity* badge, present on RECOVER-style tasks and absent from
# VISIT ones.  So we locate the parchment poster itself, which is task-kind
# independent, and hand the card's TRUE bounding box to the parser.  Using the
# true box matters: deriving one from CARD_SIZE (240x186) against a real 244x172
# card shifted every internal strip and made the header read "DEFEAT" on a
# "VISIT" card.

# Parchment poster: warm cream, moderately saturated, bright, on a white page.
CARD_HUE = (12, 40)
CARD_SAT = (30, 140)
CARD_VAL_MIN = 140
# A FINISHED task's poster is not parchment at all -- it turns pale green (the
# COMPLETE card `_parchment_mask` already accounts for).  Keying on cream alone
# made a completed task invisible: no card meant no page, so the tab was clicked
# until the retries ran out and the reader handed back an empty page.  Measured
# on reference_ui/tasks_book/toontasks_1_complete.png: H 42..55, S 61..92,
# V 147..236, hence a band tight enough to keep playground grass (H >= 59) and
# scene green out.
DONE_HUE = (38, 60)
DONE_SAT = (35, 130)
# A real card is ~244x172 at 800x600; accept a generous band around that so a
# different task kind (or a slightly different page) still matches.
CARD_MIN_AREA_FRAC = 0.030            # of the whole frame
CARD_ASPECT = (0.9, 2.2)              # w/h
# A poster is a SOLID rectangle.  Rings and speckle (the book's own green
# border, foliage) fill their bounding box far more thinly -- the card measures
# 0.85, the book border 0.04.
CARD_SOLIDITY_MIN = 0.55


def detect_task_cards(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Find ToonTasks posters -> [(x0, y0, x1, y1), ...].

    Task-kind independent (it keys on the poster, not on any badge, and takes
    the pale-green COMPLETE poster as well as the cream one), and ordered
    top-to-bottom then left-to-right so the first card is slot 1.
    """
    if frame is None or frame.size == 0:
        return []
    h, w = frame.shape[:2]
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    parchment = (
        (hue > CARD_HUE[0]) & (hue < CARD_HUE[1])
        & (sat > CARD_SAT[0]) & (sat < CARD_SAT[1])
    )
    done = (
        (hue > DONE_HUE[0]) & (hue < DONE_HUE[1])
        & (sat > DONE_SAT[0]) & (sat < DONE_SAT[1])
    )
    mask = ((parchment | done) & (val > CARD_VAL_MIN)).astype(np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, _, stats, _ = cv.connectedComponentsWithStats(mask)
    min_area = CARD_MIN_AREA_FRAC * w * h
    boxes = []
    for i in range(1, count):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < min_area or bh == 0:
            continue
        if not (CARD_ASPECT[0] <= bw / bh <= CARD_ASPECT[1]):
            continue
        if area < CARD_SOLIDITY_MIN * bw * bh:
            continue
        boxes.append((x, y, x + bw, y + bh))
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


# A finished task's poster (its COMPLETE turn-in card) is pale green over most
# of its area, and an active card over almost none of it.  Measured with the
# DONE band over every tasks_book fixture card (2026-08-02): green posters
# 0.79-0.80, cream posters <= 0.013.  The gap is what makes the poster's
# COLOUR usable as a completion probe on its own, with no normalization and no
# OCR: `parse_card` itself trusts the same signal (green_frac -> COMPLETE
# "whatever it once was").
COMPLETE_POSTER_GREEN_FRAC = 0.30


def classify_posters(frame: np.ndarray) -> list[tuple[tuple[int, int, int, int], bool]]:
    """``[(box, is_complete)]`` for every ToonTasks poster on the page.

    Pure CV -- :func:`detect_task_cards` plus a per-box DONE-hue fraction --
    so a caller can ask "did my only task just finish?" for microseconds
    instead of an OCR parse.  A page whose every poster is green carries
    nothing but finished tasks; a cream poster alongside means SOME task is
    still running, and only the parse can say whose (a toon can carry a
    finished task's turn-in card next to another toon-picked task --
    reference_ui/tasks_book/1_of_3_defeated.png shows exactly that page).
    """
    if frame is None or frame.size == 0:
        return []
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    done = (
        (hue > DONE_HUE[0]) & (hue < DONE_HUE[1])
        & (sat > DONE_SAT[0]) & (sat < DONE_SAT[1])
        & (val > CARD_VAL_MIN)
    )
    out = []
    for box in detect_task_cards(frame):
        x0, y0, x1, y1 = box
        frac = float(done[y0:y1, x0:x1].mean()) if y1 > y0 and x1 > x0 else 0.0
        out.append((box, frac >= COMPLETE_POSTER_GREEN_FRAC))
    return out


# --- page identity ---------------------------------------------------------
# Every Shticker-book page prints its name in the game GUI font at the top of
# the spread ("ToonTasks", "Gags", ...).  That title is the ONLY thing on the
# page that is there whatever the toon is carrying, so it -- not the posters --
# is what says "we are on the tasks page".  Counting posters cannot: a toon with
# no tasks, and (until DONE_HUE) a toon whose only task is finished, both look
# exactly like a tab click that never landed.
PAGE_TITLE_ROI_FRAC = (0.25, 0.09, 0.75, 0.18)   # x0, y0, x1, y1
# Title cap height as a fraction of frame height (26/600 measured), swept wide
# enough that a differently sized window still matches.
PAGE_TITLE_H_FRAC = (0.028, 0.066)
PAGE_TITLE_H_STEPS = 12
# Measured separation on the reference captures: ToonTasks page 0.94, every
# other page/scene <= 0.39.
PAGE_TITLE_ACCEPT = 0.60


def page_title_score(frame: np.ndarray, text: str) -> float:
    """Best template score for `text` rendered as the book's page title."""
    if frame is None or frame.size == 0:
        return 0.0
    h, w = frame.shape[:2]
    x0, y0 = int(PAGE_TITLE_ROI_FRAC[0] * w), int(PAGE_TITLE_ROI_FRAC[1] * h)
    x1, y1 = int(PAGE_TITLE_ROI_FRAC[2] * w), int(PAGE_TITLE_ROI_FRAC[3] * h)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0
    if roi.ndim == 3:
        roi = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
    renderer = _get_page_title_renderer()
    lo, hi = (round(f * h) for f in PAGE_TITLE_H_FRAC)
    best = 0.0
    for step in range(PAGE_TITLE_H_STEPS):
        th = lo + round((hi - lo) * step / max(1, PAGE_TITLE_H_STEPS - 1))
        if th < 6:
            continue
        tpl = renderer.template(text, th)
        if tpl.shape[0] >= roi.shape[0] or tpl.shape[1] >= roi.shape[1]:
            continue
        best = max(best, float(cv.matchTemplate(roi, tpl,
                                                cv.TM_CCOEFF_NORMED).max()))
    return best


_page_title_renderer: _Renderer | None = None


def _get_page_title_renderer() -> _Renderer:
    global _page_title_renderer
    if _page_title_renderer is None:
        _page_title_renderer = _Renderer()
    return _page_title_renderer


def read_task_page(frame: np.ndarray, reader=None) -> list[SlotReading]:
    """Read the book's ToonTasks page -> one SlotReading per visible card.

    SINGLE-TASK SUPPORT ONLY for now: slots are numbered in reading order, but
    the page's multi-card slot grid has never been captured, so with more than
    one card the numbering is positional rather than the game's own slot index.
    See MILESTONE.md ("multi-task carrying").
    """
    reader = reader or default_reader()
    out: list[SlotReading] = []
    for index, box in enumerate(detect_task_cards(frame), start=1):
        crop = frame[box[1]:box[3], box[0]:box[2]]
        if crop.size == 0:
            continue
        card = normalize_card(crop)
        occupied = (bool(card.icon_boxes)
                    or card.green_frac >= GREEN_CARD_FRAC
                    or card.bar_box is not None)
        task = parse_card(card, reader, slot=index) if occupied else None
        if task is not None and not task.raw_lines:
            occupied, task = False, None
        out.append(SlotReading(index, occupied, task, box))
    return out
