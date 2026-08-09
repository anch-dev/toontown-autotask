"""Grey, paper-aware, sub-pixel-aligned digit matching for the F1 panel.

This is an alternative recogniser for :mod:`ttbot.perception.coordinate_detector`
-- the geometry stays exactly as it is (rows, baselines, decimal anchors, the
FM-42 sign window, FM-69's descent rule); only the question *which digit is
this* is answered differently.  It exists because of what that question was
costing.

**THE BINARY MATCHER HAS NO OPINION ABOUT A `9`.**  The shipped recogniser
thresholds each glyph, normalises the binary mask onto a 40x40 canvas and
blends four features (correlation+IoU, aspect, fill, hole count).  For the
ring digits -- 0, 6, 9 -- those features are the SAME: same aspect, same fill,
one hole each.  Measured on `recordings/20260806-135008/rec_162986515.png`,
a plainly legible `(-390.741`:

    9: total 0.8462  visual 0.7777  aspect 0.9163  fill 0.9226  topo 1.0
    0: total 0.8381  visual 0.7576  aspect 0.9163  fill 0.9718  topo 1.0
    6: total 0.8317  visual 0.7503  aspect 0.9163  fill 0.9469  topo 1.0

The right answer wins, by **0.0082** against a `minimum_margin` of 0.015, so
the whole x row is refused -- correctly by the rule, which exists because a
hair-thin win emits a plausible wrong coordinate (FM-4).  The row stayed
refused for 284 consecutive ticks and the run gave up and teleported to the
playground.  What is wrong is not the margin rule, it is that the matcher
cannot see the difference between a 9 and a 0: the tail that separates them is
a one-pixel gap at 11x15, and `dark_threshold` closes it before anything is
compared.  The blend then divides what little signal survives by five (the
visual margin is 0.020; weighted at 0.60 it reaches the gate as 0.012).

Three things fix it, and all three are lessons this codebase already learned
somewhere else:

**GREY, not binary** -- `laff_reader`'s FM-39 rule.  A 5x8 glyph binarised is
nearly solid ink and scored `"4"` at 0.56 against a real `"8"`; the fix was to
correlate intensities instead.  The same is true here one size up: the
anti-aliased skirt is where the shape lives at 11x15 px, and thresholding is
exactly the step that throws it away.

**ALIGNED** -- also `laff_reader`'s.  A one-pixel phase difference between the
glyph's raster and the template's costs more correlation than the difference
between two digits, so the template is slid over the crop and scored at its
best offset rather than at one arbitrary registration.

**PAPER IS PART OF THE GLYPH.**  The template is placed on a canvas the size
of the observed ink box plus a margin, so the white AROUND the digit is
compared too.  Without that a narrow template (`1`) correlates happily with
some 4-px-wide slice of a wide digit; with it, the columns that should be
paper and are not are counted against.  This is what replaces the old aspect
feature, and it is evidence rather than a prior.

Scores are Pearson correlation (identical to `cv.TM_CCOEFF_NORMED`), so they
are on a different scale from the binary matcher's blend and have their own
floors -- see :data:`MIN_SCORE` and :data:`MIN_MARGIN`.

Cost: one matrix multiply per glyph against a cached bank of pre-placed
candidates, so a frame costs about what the binary matcher costs.  The bank is
keyed on the canvas shape, of which a panel shows a handful.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ttbot.paths import FONTS


DEFAULT_FONT = FONTS / "impress-bt.ttf"
DIGITS = "0123456789"

# How much paper around the ink box is compared, and how far the template may
# slide.  Two pixels each way is 25 offsets at equal size -- enough to cover
# the raster phase, small enough that a neighbouring digit stays outside.
PAD = 2

# Renderings whose ink height is within this many pixels of the observed one
# are candidates.  The panel's own rasteriser rounds, and a threshold can eat
# a row of skirt, so the observed height is worth +-1 of doubt.
HEIGHT_TOLERANCE = 1

# Font sizes swept when building the bank.  The HUD draws the panel at 13-16 px
# of ink at the calibrated ROI and up to the high 20s when the camera is close.
#
# The top end is not slack: a bubble found by `panel_locator` rather than
# cropped by the calibrated window is whatever size the camera made it, and on
# ``recordings/20260808-000732-flight/rec_286220437.jpg`` the digits measure
# **34 px** -- which size 45, the old ceiling, renders at exactly, so half the
# glyphs on that frame had no candidate within the +-1 tolerance and came back
# unrecognised with the panel filling a third of the screen.  Ink height runs
# about 0.75 of the font size, so 8..72 covers 6..54 px of ink, past anything
# the game has been seen to draw.  Renderings are `lru_cache`d per (character,
# size) and only the heights a frame actually shows are ever built, so the
# wider sweep costs nothing a run notices.
FONT_SIZE_RANGE = range(8, 73)

# Floors for this matcher, on the correlation scale.  Both were swept against
# BOTH measures at once -- `eval/coordinate_ground_truth.json` (53 hand-read
# frames, 206 legible rows: is a row that got read RIGHT?) and 933 random
# recorded frames (how often do x, y and h all arrive, i.e. does the run keep
# driving?).  Shipped binary matcher for reference: **157 correct, 24 WRONG**,
# 368/933 pose-complete.
#
#   margin   correct  wrong  pose
#   0.004      203      1     525
#   0.008      203      1     520     <-- MIN_MARGIN (was 0.012, see below)
#   0.012      203      1     486
#   0.020      198      1     455
#   0.030      196      0     419
#   0.040      186      0     366
#
# The single remaining error is a 2-degree heading (`168.191` read for
# `166.191`, a 6-vs-8 at 12 px of ink -- eval tag A100).  0.030 buys that last
# error at the price of 67 pose-complete frames in 933, and the shipped matcher
# -- the thing actually being replaced -- is wrong on **11.7% of the rows it
# reads** against 0.5% here.  Refusing more than 0.030 does not make the reader
# safer, it makes it blind, which is the failure this module exists to end.
#
# **0.012 -> 0.008 on 2026-08-09, and a live run is what moved it.**  Read the
# top three rows of that table again: accuracy is FLAT from 0.004 to 0.012 --
# 203 correct, 1 wrong, at every one -- so 0.012 was never buying correctness,
# it was only refusing rows.  What it refused, live in Donald's Dock: the toon
# wedged against a fence with the F1 panel large, crisp, centred and
# unobstructed, plainly reading `(62.877, 106.112, 3.281) H: 301.398`, and the
# reader delivered **y, z and h and no x** -- because the leading `6` of
# `62.877` won by a margin of **0.0105** against a floor of 0.012.  Short by
# 0.0015.  No x is no position, so the run reported COORDINATES LOST on a
# perfect panel, spun on the spot for 15 s, failed the mission and spent a 40 s
# book teleport recovering from a digit it had already recognised
# (`recordings/20260809-181803-flight`, +203..+216 s; the frame is
# `rec_12367968.jpg` and it reads x correctly at 0.008).  This is FM-76's own
# failure mode -- the ring digits 0/6/9 separating by a hundredth -- surviving
# into the matcher written to end it, because the floor sat inside the band
# where real sixes live.
#
# Re-measured on the corpus as it stands rather than trusting the table above:
# the hand-read set is IDENTICAL at 0.012 and 0.008 (203 read, 1 wrong, 2
# abstained, 2 invented, and the same per-stratum counts), and over 2 500
# random recorded frames pose-complete goes 976 -> 984 and rows parsed
# 4 125 -> 4 134.  A small recall gain for no accuracy at all, which is the
# whole argument: the cost of this floor was never paid in wrong numbers, it
# was paid in blind minutes.
#
# **Hole counting was measured as a way to settle 6-vs-8 and REJECTED**: over
# all 1 025 hand-read glyphs the enclosed-counter count disagrees with the true
# digit's on 23, and 17 of those are `6`s counted as TWO holes -- the stem
# closes against the bowl at HUD sizes.  A quarter of all sixes is not a
# tie-break, it is a new failure mode.  (The binary matcher blends the same
# count in at weight 0.15, which is where its own 6/8 confusions come from.)
#
# MIN_SCORE is a backstop against ink that is not a digit at all rather than a
# discriminator: no glyph in the recorded population scores under 0.649, so
# nothing legitimate has ever come near it and moving it between 0.55 and 0.70
# changes not one read.  It exists for the crop nobody has captured yet.
MIN_SCORE = 0.62
MIN_MARGIN = 0.008


@dataclass(frozen=True)
class GreyMatch:
    character: str
    score: float
    margin: float


@lru_cache(maxsize=None)
def _render(font_path: str, character: str, size: int):
    """One anti-aliased glyph, cropped to its ink, dark on white."""
    font = ImageFont.truetype(font_path, size)
    canvas = Image.new("L", (72, 80), 255)
    ImageDraw.Draw(canvas).text((12, 6), character, font=font, fill=0)
    raw = np.asarray(canvas)
    points = cv.findNonZero((raw < 128).astype(np.uint8))
    if points is None:
        return None
    x, y, w, h = cv.boundingRect(points)
    return raw[y : y + h, x : x + w].astype(np.float32)


@lru_cache(maxsize=None)
def _renderings(font_path: str, ink_height: int) -> tuple[tuple[str, np.ndarray], ...]:
    """Every distinct rendering whose ink is ``ink_height`` px tall (+-1)."""
    out: list[tuple[str, np.ndarray]] = []
    for character in DIGITS:
        seen: set[bytes] = set()
        for size in FONT_SIZE_RANGE:
            glyph = _render(font_path, character, size)
            if glyph is None:
                continue
            if abs(glyph.shape[0] - ink_height) > HEIGHT_TOLERANCE:
                continue
            key = glyph.astype(np.uint8).tobytes() + bytes(glyph.shape)
            if key in seen:
                continue
            seen.add(key)
            out.append((character, glyph))
    return tuple(out)


class GreyGlyphMatcher:
    """Recognise panel digits by correlating grey ink AND the paper round it."""

    def __init__(
        self,
        font_path: str | Path = DEFAULT_FONT,
        *,
        minimum_score: float = MIN_SCORE,
        minimum_margin: float = MIN_MARGIN,
        bank_cache_size: int = 96,
    ) -> None:
        self.font_path = str(Path(font_path))
        self.minimum_score = minimum_score
        self.minimum_margin = minimum_margin
        self._bank_cache: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._bank_cache_size = bank_cache_size

    # -- the candidate bank -------------------------------------------------
    def _bank(
        self, canvas_height: int, canvas_width: int, ink_height: int
    ) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
        """Every candidate rendering, at every offset, on this canvas.

        Returns ``(characters, starts, matrix)``: ``matrix`` is one
        mean-centred, unit-norm row per (character, rendering, offset), grouped
        by character, and ``starts`` indexes the first row of each group.  A
        dot product with a likewise-normalised observation is Pearson
        correlation -- what ``cv.TM_CCOEFF_NORMED`` computes -- so sliding the
        template is baked into the bank and a whole glyph costs one matrix
        multiply plus one segmented maximum.
        """
        key = (canvas_height, canvas_width, ink_height)
        cached = self._bank_cache.get(key)
        if cached is not None:
            return cached

        characters: list[str] = []
        starts: list[int] = []
        rows: list[np.ndarray] = []
        by_character: dict[str, list[np.ndarray]] = {}
        for character, glyph in _renderings(self.font_path, ink_height):
            height, width = glyph.shape
            if height > canvas_height or width > canvas_width:
                # Cannot be this digit at this size: an `8` does not fit the
                # box a `1` drew.  Offering no candidate is the honest answer
                # and is what gives narrow glyphs their large margins.
                continue
            for dy in range(canvas_height - height + 1):
                for dx in range(canvas_width - width + 1):
                    canvas = np.full(
                        (canvas_height, canvas_width), 255.0, dtype=np.float32
                    )
                    canvas[dy : dy + height, dx : dx + width] = glyph
                    by_character.setdefault(character, []).append(canvas.reshape(-1))
        for character in DIGITS:
            group = by_character.get(character)
            if not group:
                continue
            starts.append(len(rows))
            characters.append(character)
            rows.extend(group)
        if not rows:
            empty = (
                (),
                np.zeros(0, dtype=np.intp),
                np.zeros((0, canvas_height * canvas_width), np.float32),
            )
            self._store(key, empty)
            return empty
        matrix = np.stack(rows)
        matrix -= matrix.mean(axis=1, keepdims=True)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-6
        bank = (tuple(characters), np.asarray(starts, dtype=np.intp), matrix)
        self._store(key, bank)
        return bank

    def _store(self, key, value) -> None:
        if len(self._bank_cache) >= self._bank_cache_size:
            # Plain FIFO eviction: a session settles on a handful of canvas
            # shapes, so this only ever runs while the camera is moving.
            self._bank_cache.pop(next(iter(self._bank_cache)))
        self._bank_cache[key] = value

    # -- the observation ----------------------------------------------------
    @staticmethod
    def crop(
        gray: np.ndarray,
        labels: np.ndarray,
        bbox: tuple[int, int, int, int],
        label: int,
        *,
        pad: int = PAD,
    ) -> np.ndarray:
        """The glyph's own grey pixels plus a margin of its own paper.

        Ink that is not this glyph's is painted back to paper before the
        margin is scored, and there are two kinds of it.  A NEIGHBOURING
        component leaning into the pad ring is the obvious one -- the paper is
        evidence now, so a `7`'s tail two pixels away would be read as part of
        this digit's shape.  The other is subtler and would be easy to miss:
        `_split_touching_glyphs` cuts one connected component into several
        glyphs that all carry the SAME label, so "not my label" does not
        exclude the half of the blob that belongs to the digit next door.  Ink
        of this label OUTSIDE the glyph's own box is therefore painted out too,
        which is exactly what the binary matcher got for free by cropping to
        the box with no margin at all.
        """
        x, y, w, h = bbox
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1 = min(gray.shape[1], x + w + pad)
        y1 = min(gray.shape[0], y + h + pad)
        patch = gray[y0:y1, x0:x1].astype(np.float32).copy()
        if patch.size == 0:
            return patch
        neighbours = labels[y0:y1, x0:x1]
        own = np.zeros(patch.shape, dtype=bool)
        own[y - y0 : y - y0 + h, x - x0 : x - x0 + w] = True
        intruder = (neighbours != 0) & (~own | (neighbours != label))
        if intruder.any():
            keep = patch[~intruder]
            patch[intruder] = float(np.percentile(keep, 90)) if keep.size else 255.0
        return patch

    def match(self, patch: np.ndarray, ink_height: int) -> GreyMatch | None:
        """Best digit for one crop, with its margin over the runner-up."""
        if patch.size == 0 or patch.ndim != 2:
            return None
        characters, starts, bank = self._bank(
            patch.shape[0], patch.shape[1], ink_height
        )
        if bank.shape[0] == 0:
            return None
        observed = patch.reshape(-1).astype(np.float32)
        observed = observed - observed.mean()
        norm = float(np.linalg.norm(observed))
        if norm <= 1e-3:
            # Flat paper: nothing to recognise.
            return None
        observed /= norm
        # Best offset and rendering per character, in one pass.
        per_character = np.maximum.reduceat(bank @ observed, starts)
        order = np.argsort(per_character)
        winner = int(order[-1])
        score = float(per_character[winner])
        runner_up = float(per_character[order[-2]]) if order.size > 1 else 0.0
        return GreyMatch(characters[winner], score, score - runner_up)

    def match_glyph(
        self,
        gray: np.ndarray,
        labels: np.ndarray,
        bbox: tuple[int, int, int, int],
        label: int,
    ) -> GreyMatch | None:
        return self.match(self.crop(gray, labels, bbox, label), bbox[3])
