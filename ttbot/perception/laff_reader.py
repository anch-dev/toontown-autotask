"""Read the toon's laff from the always-visible overworld laff dial.

Bottom-left of the Toontown HUD sits a blue smiley "laff meter": two small
white oval "eyes" hold the toon's current (left) and maximum (right) laff as
digits, and the mouth is a coloured gauge whose fill tracks current/maximum.
This module reads the two digit groups off any overworld frame so a watchdog
can enforce a laff floor.

Design goals (see CLAUDE.md / the watchdog brief):

  * Pure ``cv2`` + ``numpy`` + a one-off font render -- NO OCR engine, no
    torch, no paddle.  Cheap enough to run ~1x/second in the live loop.
  * Robust to the RGB/BGR channel order (dxcam raw BGR vs a PIL RGB test
    image) -- the greyscale is the channel mean and the "white oval" gate
    compares all three channels, so neither depends on the ordering.
  * Presence-gated: if the dial's twin white ovals are not found (black
    screen, book open over the corner, a non-overworld frame) ``read_laff``
    returns ``None`` rather than a hallucinated number.

The digits are tiny (~6-7 px tall) and rendered in the game's Impress BT font
(``fonts/impress-bt.ttf``).  **Rewritten 2026-07-29** after the reader spent a
whole live session reporting ``41 / 18`` for a toon standing at 18/18 -- on
100 of 100 sampled frames, at confidence 0.26, with nothing checking either
the number or the confidence.  Scored against ``eval/laff_ground_truth.json`` (100
hand-read frames, ``tools/evaluate_laff_reader.py``) the old reader got 59 of 81
legible frames right and returned an *impossible* ``current > maximum`` on 17
of them; this one gets 79 and returns no impossible state.  Four things were
wrong, and every one of them is a rule here now.

**1. Where the ink is.**  The old reader cut two fixed sub-rectangles out of
the blob bounding box and thresholded them at a fixed grey level, then tried
to drop the oval rim by area.  At 6 px the rim, the notch between the two
ovals and the digits are all the same handful of pixels.  Now the eye is
found as a REGION, not a rectangle: the white ovals are hole-filled (flood
from a padded border, so the enclosed digit strokes and the notch between the
eyes are told apart correctly), eroded by one pixel to shed the rim, and the
digits are simply the dark pixels inside what is left.  Nothing else can be
in there, so no rim heuristic is needed at all.

**2. What is matched.**  The old matchers binarised first -- a per-digit IoU
vote and a whole-string correlation on the *mask*.  A 5x8 px glyph binarised
is nearly solid ink, and IoU cannot then tell an 8 from a 4 (measured: 0.56
for "4" against a real "8").  The information is in the ANTIALIASING, so the
eye is normalised to a 0..1 ink-intensity map against its own white level and
correlated in grey.  Same reason ``gag_reader`` reads a badge on saturation
rather than on value.

**3. The templates are rendered as STRINGS.**  ``_Atlas._num_masks`` hstacks
digit masks with a 1 px separator, which at font size 64 is a 1% gap where
the game draws 20%: the template for "11" is nearly a solid block, so a real
``##.##`` scored 0.26 against it and 0.47 against "17".  ``_Atlas.str_mask``
renders the whole number through PIL with the font's own advance widths.
The hstacked masks are LEFT ALONE -- ``gag_reader`` and ``indoor_ui`` match
badges against them and their calibration is not ours to move.

**4. The match is ALIGNED, not just scaled.**  A "1" is two pixels wide, so a
half-pixel of phase between the crop and the template halves the correlation.
Candidates are shortlisted by a cheap resize-to-fit correlation and the top
few are then re-scored with ``matchTemplate`` over a 1 px-padded crop, which
searches the offset.  That alone fixed every "11" in the ground truth.

And the reader now REFUSES.  Three ways, because a confident wrong number is
the one failure this channel cannot afford -- it is what the LOW_LAFF
watchdog, the START gate and ``laff_recovery`` all read:

  * ``MIN_CONFIDENCE`` -- the correlation floor.  Every correct read in the
    ground truth scores 0.69 or better, so 0.5 is a garbage gate rather than a
    discrimination; the old reader's ``41`` scored 0.26 and was used anyway.
  * ``MIN_MARGIN`` -- the gap to the RUNNER-UP.  A near-tie is the reader
    having no opinion, exactly as ``indoor_visit.match_interior`` treats two
    interiors 2 units apart.  Correct reads clear 0.036; the two the reader
    still gets wrong (a blurred "18" that really does look like "16") sit at
    0.013.
  * ``current <= maximum`` -- a toon cannot have more laff than its maximum.
    The old reader published that impossible pair on 17 of 81 frames and no
    caller noticed, which is how ``laff=41 / 18`` reached the dashboard.

Abstaining is safe by design: ``read_laff`` returning ``None`` leaves every
caller on its previous reading (``navigate_mission.live_laff`` keeps the
newest good one) and the dial is read again a second later.

Geometry is anchored to the detected white-oval blob, so it tolerates a few
pixels of drift and scales with the frame; the matchers are scale-free
(templates are resized to the crop).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ttbot.paths import FONTS
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

FONT_PATH = FONTS / "impress-bt.ttf"

# Where to look for the dial: a bottom-left search box, as fractions of the
# frame (the blob is then located precisely inside it).
DIAL_SEARCH_FRAC = (0.015, 0.895, 0.105, 0.99)   # x0, y0, x1, y1

WHITE_MIN = 180        # per-channel threshold for the white oval pixels

# Expected white-oval-blob size at 800x600 (both ovals joined): ~38 x 14 px.
# Accept a generous band so a slightly different live resolution still passes.
_BLOB_MIN_W, _BLOB_MAX_W = 22, 70
_BLOB_MIN_H, _BLOB_MAX_H = 8, 28
_BLOB_MIN_AREA = 120

# Plausible laff ranges (a Toon starts at 15 and tops out around 137).
_CUR_MIN, _CUR_MAX = 0, 199
_MAX_MIN, _MAX_MAX = 10, 199

# --- reading the eye -------------------------------------------------------
# The eye's ink is normalised to 0..1 against its own white level, so these
# are fractions of that range and not grey levels.
_INK_FRACTION = 0.5    # ink bbox: pixels at least half-way to full ink
_BBOX_PAD = 1          # px of white kept round the bbox for the offset search
_UPSCALE = 4           # correlation works on a 4x crop; a 5x8 glyph is tiny
_SHORTLIST = 12        # candidates carried from the cheap pass to the aligned
# A candidate whose rendered aspect is nowhere near the crop's is not worth
# scoring. Wide, because a crop's height moves by a pixel with the antialias.
_ASPECT_GATE = (0.5, 1.8)

# The refusals. See the module docstring; both are measured on
# eval/laff_ground_truth.json, where every correct read clears 0.69 / 0.036.
MIN_CONFIDENCE = 0.5   # a garbage gate, not a discrimination
MIN_MARGIN = 0.02      # a near-tie is "I have no opinion", not an answer


@dataclass
class LaffReading:
    """Parsed laff dial: ``current`` / ``maximum`` health and a confidence."""

    current: int
    maximum: int
    confidence: float = 0.0

    @property
    def fraction(self) -> float:
        """Current as a fraction of maximum (0..1); 0 if maximum is bogus."""
        return self.current / self.maximum if self.maximum > 0 else 0.0


# ---------------------------------------------------------------------------
# Template atlas (built once, lazily -- keeps import cheap and font-optional)
# ---------------------------------------------------------------------------

class _Atlas:
    """Font-rendered digit + whole-number templates, built on first use."""

    _inst: "Optional[_Atlas]" = None

    def __init__(self) -> None:
        import cv2
        from PIL import Image, ImageDraw, ImageFont

        font = ImageFont.truetype(str(FONT_PATH), 64)
        self._digit_masks: dict[str, np.ndarray] = {}
        for ch in "0123456789":
            img = Image.new("L", (90, 100), 255)
            ImageDraw.Draw(img).text((10, 6), ch, font=font, fill=0)
            a = np.array(img)
            ys, xs = np.where(a < 160)
            self._digit_masks[ch] = (a[ys.min():ys.max() + 1,
                                       xs.min():xs.max() + 1] < 128).astype(np.uint8)
        # Normalized (fixed-size, centred) digit masks for IoU matching.
        self._digit_norm = {c: self._normalize(m.astype(bool))
                            for c, m in self._digit_masks.items()}
        # Whole-number ink masks for the resize-to-fit correlation fallback.
        self._num_masks = {n: self._render_number(n) for n in range(0, 200)}
        # match_number rescales up to 200 of those masks to the strip's size
        # and mean-centres each one, EVERY call -- ~380 resizes a frame, which
        # is 7 of the 7.9 ms read_laff used to cost. The strip size is a
        # fraction of the laff dial and so is effectively constant, so the
        # rescaled-and-centred templates are memoised on (number, target
        # shape). Keyed by shape, it self-heals if the dial ever changes size.
        self._num_corr: dict[tuple[int, int, int],
                             tuple[np.ndarray, float]] = {}
        # Whole numbers rendered as STRINGS, through the font's own advance
        # widths, as 0..1 ink intensity (the antialiasing is the signal at 6
        # px -- see the module docstring). `_num_masks` above CANNOT be used
        # for this: it hstacks glyphs with a 1 px separator, which is a 1% gap
        # against the game's 20%, so its "11" is nearly a solid block. Those
        # masks are gag_reader's and indoor_ui's calibration; they stay.
        self._font = font
        self._str_masks: dict[int, np.ndarray] = {}
        # Rescaled-and-mean-centred string templates, memoised on (number,
        # shape) exactly as `_num_corr` is and for the same reason.
        self._str_corr: dict[tuple[int, int, int],
                             tuple[np.ndarray, float]] = {}

    def _correlation_template(self, cand: int, shape: tuple[int, int]):
        """Mean-centred template at ``shape`` plus its norm, memoised."""
        key = (cand, shape[0], shape[1])
        cached = self._num_corr.get(key)
        if cached is None:
            import cv2

            tt = cv2.resize(self._num_masks[cand] * 255, (shape[1], shape[0]),
                            interpolation=cv2.INTER_AREA).astype(np.float32)
            b = tt - tt.mean()
            cached = (b, float(np.sqrt((b * b).sum())))
            if len(self._num_corr) > 4 * len(self._num_masks):
                # The dial resized (window/resolution change): drop the old
                # shapes rather than growing without bound.
                self._num_corr.clear()
            self._num_corr[key] = cached
        return cached

    @classmethod
    def get(cls) -> "_Atlas":
        if cls._inst is None:
            cls._inst = _Atlas()
        return cls._inst

    # -- string templates (the laff dial's own matcher) --------------------

    def str_mask(self, n: int) -> np.ndarray:
        """``n`` rendered as a string; 0..1 ink intensity, tight-cropped."""
        mask = self._str_masks.get(n)
        if mask is None:
            from PIL import Image, ImageDraw

            img = Image.new("L", (420, 150), 255)
            ImageDraw.Draw(img).text((20, 10), str(n), font=self._font, fill=0)
            ink = (255.0 - np.array(img).astype(np.float32)) / 255.0
            ys, xs = np.where(ink > 0.5)
            mask = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            self._str_masks[n] = mask
        return mask

    def str_template(self, n: int, shape: tuple[int, int]):
        """Mean-centred string template at ``shape`` plus its norm, memoised."""
        key = (n, shape[0], shape[1])
        cached = self._str_corr.get(key)
        if cached is None:
            import cv2

            tt = cv2.resize(self.str_mask(n), (shape[1], shape[0]),
                            interpolation=cv2.INTER_AREA).astype(np.float32)
            b = tt - tt.mean()
            cached = (b, float(np.sqrt((b * b).sum())))
            if len(self._str_corr) > 4 * (_MAX_MAX + 1):
                # The dial resized (window/resolution change): drop the old
                # shapes rather than growing without bound. Same rule as
                # `_correlation_template`.
                self._str_corr.clear()
            self._str_corr[key] = cached
        return cached

    @staticmethod
    def _normalize(mask: np.ndarray, size: int = 24) -> Optional[np.ndarray]:
        import cv2
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return None
        m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        h, w = m.shape
        s = (size - 4) / max(h, w)
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        r = cv2.resize(m.astype(np.uint8) * 255, (nw, nh),
                       interpolation=cv2.INTER_AREA) >= 100
        canvas = np.zeros((size, size), bool)
        y0, x0 = (size - nh) // 2, (size - nw) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = r
        return canvas

    def _render_number(self, n: int) -> np.ndarray:
        import cv2
        imgs = [self._digit_masks[c] for c in str(n)]
        H = max(m.shape[0] for m in imgs)
        parts = [cv2.copyMakeBorder(m, H - m.shape[0], 0, 0, 0,
                                    cv2.BORDER_CONSTANT, value=0) for m in imgs]
        sep = np.zeros((H, 1), np.uint8)
        cat = parts[0]
        for p in parts[1:]:
            cat = np.hstack([cat, sep, p])
        return cat

    # -- matchers ----------------------------------------------------------

    def match_digit(self, mask: np.ndarray,
                    candidates: "Optional[str]" = None
                    ) -> tuple[Optional[str], float]:
        """Best-matching digit and its IoU.

        ``candidates`` restricts the alphabet when the caller has already
        narrowed it by other means -- `gag_reader` identifies a "1" by its
        aspect ratio (nothing else on that page is a bare bar) and then asks
        only how well it matches, which is a sanity check rather than a
        discrimination.  The same idea as :meth:`match_number`'s aspect gate.
        """
        n = self._normalize(mask)
        if n is None:
            return None, 0.0
        alphabet = candidates if candidates else self._digit_norm
        best, best_iou = None, -1.0
        for ch in alphabet:
            tn = self._digit_norm.get(ch)
            if tn is None:
                continue
            union = (n | tn).sum()
            iou = (n & tn).sum() / union if union else 0.0
            if iou > best_iou:
                best_iou, best = iou, ch
        return best, float(best_iou)

    def match_number(self, strip: np.ndarray,
                     lo: int, hi: int) -> tuple[Optional[int], float]:
        import cv2
        up = cv2.resize(strip.astype(np.uint8) * 255,
                        (strip.shape[1] * 4, strip.shape[0] * 4),
                        interpolation=cv2.INTER_CUBIC).astype(np.float32)
        ar = strip.shape[1] / strip.shape[0]
        a = up - up.mean()
        na = float(np.sqrt((a * a).sum()))
        best, best_score = None, -1.0
        for cand in range(lo, hi + 1):
            t = self._num_masks[cand]
            tar = t.shape[1] / t.shape[0]
            if not (0.55 * ar <= tar <= 1.7 * ar):   # gross aspect gate
                continue
            b, nb = self._correlation_template(cand, up.shape)
            score = float((a * b).sum() / (na * nb)) if na * nb > 0 else 0.0
            if score > best_score:
                best_score, best = score, cand
        return best, best_score


# ---------------------------------------------------------------------------
# Frame plumbing
# ---------------------------------------------------------------------------

def _to_gray(frame: np.ndarray) -> np.ndarray:
    """Channel-order-independent greyscale (mean of the colour channels)."""
    if frame.ndim == 2:
        return frame.astype(np.uint8)
    return frame[:, :, :3].mean(axis=2).astype(np.uint8)


def _white_mask(bgr: np.ndarray) -> np.ndarray:
    """The dial's white-oval pixels; channel-order independent."""
    if bgr.ndim == 3:
        c = bgr[:, :, :3].astype(np.int16)
        return ((c[:, :, 0] > WHITE_MIN) & (c[:, :, 1] > WHITE_MIN)
                & (c[:, :, 2] > WHITE_MIN)).astype(np.uint8)
    return (bgr > WHITE_MIN).astype(np.uint8)



def _find_dial_blob(frame: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """Locate the twin-white-oval blob; return (x0, y0, w, h) or None."""
    import cv2
    h, w = frame.shape[:2]
    fx0, fy0, fx1, fy1 = DIAL_SEARCH_FRAC
    sx0, sy0 = int(fx0 * w), int(fy0 * h)
    sx1, sy1 = int(fx1 * w), int(fy1 * h)
    region = frame[sy0:sy1, sx0:sx1]
    if region.size == 0:
        return None
    nn, _, stats, _ = cv2.connectedComponentsWithStats(_white_mask(region))
    if nn < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, 4]))
    x, y, bw, bh, area = (int(v) for v in stats[big])
    if not (_BLOB_MIN_W <= bw <= _BLOB_MAX_W and _BLOB_MIN_H <= bh <= _BLOB_MAX_H
            and area >= _BLOB_MIN_AREA):
        return None
    return sx0 + x, sy0 + y, bw, bh


def _eye_interiors(white: np.ndarray) -> np.ndarray:
    """The inside of the white ovals: hole-filled, then eroded off the rim.

    The digits are HOLES in the white blob, so filling them recovers the two
    solid ovals and the digits are then whatever is dark inside.  The fill is
    "dark not reachable from the frame border", which needs a border of dark
    to flood from -- the blob's bounding box does not have one, and the notch
    between the two eyes touches the box's top and bottom edges while being
    fenced off along them by white.  Padding first is what tells the notch
    (open) from a digit's counter (enclosed); without it the notch reads as
    ink and lands in the middle of the crop.
    """
    import cv2

    pad = cv2.copyMakeBorder(white, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    holes = (1 - pad).astype(np.uint8)
    cv2.floodFill(holes, np.zeros((holes.shape[0] + 2, holes.shape[1] + 2),
                                  np.uint8), (0, 0), 0)
    filled = (pad | holes).astype(np.uint8)[1:-1, 1:-1]
    # One pixel of erosion sheds the ovals' dark outline. It has to go: the
    # rim is darker than the digits and would otherwise set the ink scale.
    return cv2.erode(filled, np.ones((3, 3), np.uint8))


def _ink_intensity(gray: np.ndarray,
                   interior: np.ndarray) -> Optional[np.ndarray]:
    """Normalise the eye interiors to 0 (white) .. 1 (full ink).

    Against the eye's OWN white level, not a fixed grey: the dial is drawn
    over the toon's head and its exposure moves with the scene.  Percentiles
    rather than min/max so one stray pixel cannot set the scale.
    """
    values = gray[interior > 0]
    if values.size < 20:
        return None
    white_level = float(np.percentile(values, 85))
    ink_level = float(np.percentile(values, 2))
    span = max(white_level - ink_level, 1.0)
    intensity = np.clip((white_level - gray) / span, 0.0, 1.0)
    return intensity * (interior > 0)


@dataclass
class _EyeCrop:
    """One eye's ink, padded, plus where the glyphs sit inside the padding.

    The offsets are carried rather than assumed to be ``_BBOX_PAD``: the pad
    is clamped at the eye's own edge, so a glyph run that reaches it gets a
    pad on one side only, and slicing at a fixed offset would then take a
    blank column and drop a real one.
    """

    padded: np.ndarray
    offset_y: int
    offset_x: int
    height: int
    width: int

    @property
    def tight(self) -> np.ndarray:
        """The glyphs alone, with the padding sliced back off."""
        return self.padded[self.offset_y:self.offset_y + self.height,
                           self.offset_x:self.offset_x + self.width]


def _eye_crops(intensity: np.ndarray, width: int
               ) -> list[Optional[_EyeCrop]]:
    """Split into left/right eye and crop each to its ink, plus a pad.

    The pad is the room :func:`_read_eye`'s offset search needs.  Splitting at
    the blob's midpoint is safe because the two ovals are the same size and
    the digits are centred in them.
    """
    mid = width // 2
    crops: list[Optional[_EyeCrop]] = []
    for lo, hi in ((0, mid), (mid, width)):
        eye = intensity[:, lo:hi]
        ys, xs = np.where(eye > _INK_FRACTION)
        if len(xs) < 3:
            crops.append(None)
            continue
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        h, w = eye.shape
        py0, py1 = max(0, y0 - _BBOX_PAD), min(h, y1 + _BBOX_PAD)
        px0, px1 = max(0, x0 - _BBOX_PAD), min(w, x1 + _BBOX_PAD)
        crops.append(_EyeCrop(eye[py0:py1, px0:px1], y0 - py0, x0 - px0,
                              y1 - y0, x1 - x0))
    return crops


def _read_eye(crop: _EyeCrop,
              lo: int, hi: int) -> tuple[Optional[int], float, float]:
    """Read one eye. Returns (value, confidence, margin over the runner-up).

    Two passes, because the aligned one is the expensive one: every candidate
    in range gets a cheap resize-to-fit correlation, and only ``_SHORTLIST``
    survivors are re-scored with ``matchTemplate`` over the padded crop, which
    searches the sub-pixel offset the cheap pass cannot.  That offset is not a
    refinement -- a "1" is two pixels wide, so half a pixel of phase is the
    difference between 0.26 and 0.9.
    """
    import cv2

    atlas = _Atlas.get()
    padded, gh, gw = crop.padded, crop.height, crop.width
    if gh < 2 or gw < 1:
        return None, 0.0, 0.0
    shape = (gh * _UPSCALE, gw * _UPSCALE)
    tight = cv2.resize(crop.tight, (shape[1], shape[0]),
                       interpolation=cv2.INTER_CUBIC).astype(np.float32)
    a = tight - tight.mean()
    na = float(np.sqrt((a * a).sum()))
    aspect = gw / gh
    rough: list[tuple[float, int]] = []
    for cand in range(lo, hi + 1):
        t = atlas.str_mask(cand)
        t_aspect = t.shape[1] / t.shape[0]
        if not (_ASPECT_GATE[0] * aspect <= t_aspect
                <= _ASPECT_GATE[1] * aspect):
            continue
        b, nb = atlas.str_template(cand, shape)
        rough.append((float((a * b).sum() / (na * nb)) if na * nb > 0 else 0.0,
                      cand))
    if not rough:
        return None, 0.0, 0.0
    rough.sort(reverse=True)

    big = cv2.resize(padded, (padded.shape[1] * _UPSCALE,
                              padded.shape[0] * _UPSCALE),
                     interpolation=cv2.INTER_CUBIC).astype(np.float32)
    fine: list[tuple[float, int]] = []
    for _, cand in rough[:_SHORTLIST]:
        template = cv2.resize(atlas.str_mask(cand), (shape[1], shape[0]),
                              interpolation=cv2.INTER_AREA).astype(np.float32)
        if template.shape[0] > big.shape[0] or template.shape[1] > big.shape[1]:
            continue
        scores = cv2.matchTemplate(big, template, cv2.TM_CCOEFF_NORMED)
        fine.append((float(scores.max()), cand))
    if not fine:
        return None, 0.0, 0.0
    fine.sort(reverse=True)
    margin = fine[0][0] - fine[1][0] if len(fine) > 1 else 1.0
    return fine[0][1], fine[0][0], float(margin)


def read_laff(frame: Optional[np.ndarray]) -> Optional[LaffReading]:
    """Read current/maximum laff off the overworld dial.

    Returns a :class:`LaffReading` or ``None`` -- when the dial cannot be
    found (a black screen, the book covering the corner, a non-overworld
    frame, the sad state, whose eyes are X'd out and carry no digits), when
    either eye scores below ``MIN_CONFIDENCE`` or ties its runner-up inside
    ``MIN_MARGIN``, or when the pair is impossible (``current > maximum``).
    Abstaining is the safe answer; see the module docstring.  The frame may
    be BGR or RGB.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    blob = _find_dial_blob(frame)
    if blob is None:
        return None
    bx, by, bw, bh = blob
    # Crop to the DIAL before greying: `_to_gray` is a float mean across the
    # colour channels and running it on the whole 800x600 frame cost 6.4 ms of
    # the 14.7 ms this function used to take, to read a 38x14 px box that
    # `_find_dial_blob` has already located.
    dial = frame[by:by + bh, bx:bx + bw]
    gray = _to_gray(dial)
    interior = _eye_interiors(_white_mask(dial))
    intensity = _ink_intensity(gray, interior)
    if intensity is None:
        return None
    left, right = _eye_crops(intensity, bw)
    if left is None or right is None:
        return None
    cur, cur_conf, cur_margin = _read_eye(left, _CUR_MIN, _CUR_MAX)
    mx, mx_conf, mx_margin = _read_eye(right, _MAX_MIN, _MAX_MAX)
    if cur is None or mx is None:
        return None
    confidence = float(min(cur_conf, mx_conf))
    if confidence < MIN_CONFIDENCE:
        return None
    if min(cur_margin, mx_margin) < MIN_MARGIN:
        return None
    if cur > mx:
        # Impossible: a toon cannot carry more laff than its maximum. Whichever
        # eye is wrong the pair is worthless, and publishing it anyway is how
        # "laff=41 / 18" reached the dashboard and the START gate.
        return None
    return LaffReading(cur, mx, confidence)


# ---------------------------------------------------------------------------
# CLI -- single-frame calibration aid (offline only)
# ---------------------------------------------------------------------------

def _load_frame(path: str) -> np.ndarray:
    try:
        import cv2
        img = cv2.imread(path)
        if img is not None:
            return img
    except Exception:
        pass
    from PIL import Image
    return np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(
        description="Read the overworld laff dial from a screenshot.")
    parser.add_argument("image", help="path to an 800x600-ish overworld frame")
    args = parser.parse_args(argv)
    frame = _load_frame(args.image)
    blob = _find_dial_blob(frame)
    print(f"dial blob : {blob}")
    # Print each eye's own verdict as well as the published one, because most
    # of the ways this returns None are refusals rather than a missing dial and
    # "unreadable" alone does not say which.
    if blob is not None:
        bx, by, bw, bh = blob
        dial = frame[by:by + bh, bx:bx + bw]
        intensity = _ink_intensity(_to_gray(dial),
                                   _eye_interiors(_white_mask(dial)))
        if intensity is not None:
            for name, crop, lo, hi in (
                    ("current", _eye_crops(intensity, bw)[0],
                     _CUR_MIN, _CUR_MAX),
                    ("maximum", _eye_crops(intensity, bw)[1],
                     _MAX_MIN, _MAX_MAX)):
                if crop is None:
                    print(f"  {name:8s}: <no ink>")
                    continue
                value, conf, margin = _read_eye(crop, lo, hi)
                print(f"  {name:8s}: {value} (conf {conf:.3f}, "
                      f"margin {margin:.3f}, "
                      f"glyphs {crop.height}x{crop.width} px)")
    reading = read_laff(frame)
    if reading is None:
        print("laff      : <no dial, or refused: see the floors above>")
        return 1
    print(f"laff      : {reading.current} / {reading.maximum} "
          f"(conf {reading.confidence:.2f}, frac {reading.fraction:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
