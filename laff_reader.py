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
(``fonts/impress-bt.ttf``).  Two matchers vote per eye:

  1. **per-digit** -- segment the eye's ink into digit columns and match each
     against font-rendered digit masks by normalized-size IoU.  Primary; used
     whenever it clears a confidence floor and yields a plausible number.
  2. **whole-string** -- a resize-to-fit correlation of the WHOLE eye strip
     against every candidate integer rendered as a string.  Fallback for the
     cases the per-digit segmentation mangles (notably the thin "1" fused to
     its neighbour, e.g. "15"), where matching the full glyph run is steadier.

Calibrated on the 800x600 Toontown Realms reference frames (Realms graphics
are pixel-identical to TTR -- same basis as the combat/task/book calibration).
Validated reads: 20/20, 15/20 (x2), 20/20, 12/18.  Geometry is anchored to the
detected white-oval blob, so it tolerates a few pixels of drift and scales
with the frame; the digit matchers are scale-free (templates are resized to
the strip).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

FONT_PATH = Path(__file__).resolve().parent / "fonts" / "impress-bt.ttf"

# Where to look for the dial: a bottom-left search box, as fractions of the
# frame (the blob is then located precisely inside it).
DIAL_SEARCH_FRAC = (0.015, 0.895, 0.105, 0.99)   # x0, y0, x1, y1

WHITE_MIN = 180        # per-channel threshold for the white oval pixels
INK_LEVEL = 130        # greyscale below this = dark digit ink inside an oval

# Expected white-oval-blob size at 800x600 (both ovals joined): ~38 x 14 px.
# Accept a generous band so a slightly different live resolution still passes.
_BLOB_MIN_W, _BLOB_MAX_W = 22, 70
_BLOB_MIN_H, _BLOB_MAX_H = 8, 28
_BLOB_MIN_AREA = 120

# Digit windows as fractions of the blob bounding box (measured on the
# references: blob x[27-65] y[550-564]; left digits x[29-45], right x[47-64],
# digit rows y[551-562]).
_Y_LO, _Y_HI = 0.07, 0.86
_LEFT_X = (0.05, 0.47)
_RIGHT_X = (0.53, 0.97)

# Plausible laff ranges (a Toon starts at 15 and tops out around 137).
_CUR_MIN, _CUR_MAX = 0, 199
_MAX_MIN, _MAX_MAX = 10, 199

_PERDIGIT_MIN_CONF = 0.5     # below this, defer to the whole-string matcher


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

    def match_digit(self, mask: np.ndarray) -> tuple[Optional[str], float]:
        n = self._normalize(mask)
        if n is None:
            return None, 0.0
        best, best_iou = None, -1.0
        for ch, tn in self._digit_norm.items():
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
    if region.ndim == 3:
        c = region[:, :, :3].astype(np.int16)
        white = ((c[:, :, 0] > WHITE_MIN) & (c[:, :, 1] > WHITE_MIN)
                 & (c[:, :, 2] > WHITE_MIN)).astype(np.uint8)
    else:
        white = (region > WHITE_MIN).astype(np.uint8)
    nn, _, stats, _ = cv2.connectedComponentsWithStats(white)
    if nn < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, 4]))
    x, y, bw, bh, area = (int(v) for v in stats[big])
    if not (_BLOB_MIN_W <= bw <= _BLOB_MAX_W and _BLOB_MIN_H <= bh <= _BLOB_MAX_H
            and area >= _BLOB_MIN_AREA):
        return None
    return sx0 + x, sy0 + y, bw, bh


def _eye_ink(gray: np.ndarray, y0: int, y1: int,
             x0: int, x1: int) -> Optional[np.ndarray]:
    """Extract the digit-ink mask inside one eye window (rim removed)."""
    import cv2
    sub = gray[y0:y1, x0:x1]
    if sub.size == 0:
        return None
    ink = sub < INK_LEVEL
    nn, ll, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    keep = np.zeros_like(ink)
    H = ink.shape[0]
    for i in range(1, nn):
        comp = ll == i
        if st[i, 4] < 2:
            continue
        ys = np.where(comp.any(axis=1))[0]
        # A component that hugs the top/bottom edge is the oval rim, not a
        # digit -- drop it unless it is clearly tall enough to be a numeral.
        if (ys.min() == 0 or ys.max() == H - 1) and st[i, 4] < 6:
            continue
        keep |= comp
    ys, xs = np.where(keep)
    if len(xs) < 3:
        return None
    return keep[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _read_perdigit(strip: np.ndarray) -> tuple[Optional[int], float]:
    """Segment the strip into digit columns and match each digit."""
    atlas = _Atlas.get()
    cols = strip.any(axis=0)
    idx = np.where(cols)[0]
    if len(idx) == 0:
        return None, 0.0
    groups = [[idx[0]]]
    for v in idx[1:]:
        if v - groups[-1][-1] <= 1:      # 1px bridges stay in one group
            groups[-1].append(v)
        else:
            groups.append([v])
    runs = [(g[0], g[-1] + 1) for g in groups]
    rows = np.where(strip.any(axis=1))[0]
    gh = rows.max() - rows.min() + 1
    segments: list[tuple[int, int]] = []
    for a, b in runs:
        if b - a > 1.6 * gh:             # a wide run = two fused digits
            mid = a + (b - a) // 2
            segments.append((a, mid))
            segments.append((mid, b))
        else:
            segments.append((a, b))
    digits, confs = "", []
    for a, b in segments:
        sub = strip[:, a:b]
        if sub.sum() < 2:
            continue
        ch, conf = atlas.match_digit(sub)
        if ch:
            digits += ch
            confs.append(conf)
    if not digits:
        return None, 0.0
    return int(digits), float(np.mean(confs))


def _read_eye(gray: np.ndarray, y0: int, y1: int, x0: int, x1: int,
              lo: int, hi: int) -> tuple[Optional[int], float]:
    """Read one eye: per-digit primary, whole-string fallback."""
    strip = _eye_ink(gray, y0, y1, x0, x1)
    if strip is None:
        return None, 0.0
    val, conf = _read_perdigit(strip)
    if val is not None and conf >= _PERDIGIT_MIN_CONF and lo <= val <= hi:
        return val, conf
    wval, wconf = _Atlas.get().match_number(strip, lo, hi)
    if wval is not None:
        return wval, wconf
    return val, conf


def read_laff(frame: Optional[np.ndarray]) -> Optional[LaffReading]:
    """Read current/maximum laff off the overworld dial.

    Returns a :class:`LaffReading` or ``None`` when the dial cannot be found
    or the digits cannot be read (a black screen, the book covering the
    corner, or any non-overworld frame).  The frame may be BGR or RGB.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    blob = _find_dial_blob(frame)
    if blob is None:
        return None
    bx, by, bw, bh = blob
    # Grey the DIAL, not the screen. `_to_gray` is a float mean across the
    # colour channels, so running it on the whole 800x600 frame cost 6.4 ms
    # of the 14.7 ms this function took -- to read a box that `_find_dial_blob`
    # has already located and that measures about 38x14 px. Cropping first
    # brings that step to 0.09 ms. Every window below is a fraction of bw/bh
    # and therefore lies inside the blob box, so the crop loses nothing; the
    # offsets simply become blob-local.
    gray = _to_gray(frame[by:by + bh, bx:bx + bw])
    y0 = int(round(_Y_LO * bh))
    y1 = int(round(_Y_HI * bh))
    lx0 = int(round(_LEFT_X[0] * bw))
    lx1 = int(round(_LEFT_X[1] * bw))
    rx0 = int(round(_RIGHT_X[0] * bw))
    rx1 = int(round(_RIGHT_X[1] * bw))

    cur, cur_conf = _read_eye(gray, y0, y1, lx0, lx1, _CUR_MIN, _CUR_MAX)
    mx, mx_conf = _read_eye(gray, y0, y1, rx0, rx1, _MAX_MIN, _MAX_MAX)
    if cur is None or mx is None:
        return None
    return LaffReading(cur, mx, float(min(cur_conf, mx_conf)))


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
    reading = read_laff(frame)
    if reading is None:
        print("laff      : <dial not found / unreadable>")
        return 1
    print(f"laff      : {reading.current} / {reading.maximum} "
          f"(conf {reading.confidence:.2f}, frac {reading.fraction:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
