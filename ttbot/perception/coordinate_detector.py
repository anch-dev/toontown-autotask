"""Fast Toontown coordinate OCR using per-glyph template matching.

The coordinate panel shown by F1 uses Impress BT and has a predictable layout:

    (x
     y
     z)
    H: heading

This module thresholds the dark text, separates it into rows and connected
glyphs, then compares every glyph with templates rendered from the game font.
It deliberately has no general-purpose OCR or machine-learning dependency.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from ttbot.paths import FONTS
from typing import Iterable

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_FONT = FONTS / "impress-bt.ttf"
TEMPLATE_CHARACTERS = "0123456789"
NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")

# Which recogniser answers "which digit is this".  The GEOMETRY is shared --
# rows, baselines, decimal anchors, FM-42's sign window, FM-69's descent rule
# -- and only the per-glyph classification differs.
#
#   "binary"  the shipped one: threshold, normalise the mask onto a 40x40
#             canvas, blend correlation/IoU with aspect, fill and hole count.
#   "grey"    ttbot.perception.glyph_matcher: correlate the ANTI-ALIASED ink
#             and the paper around it against renderings slid over the crop.
#
# "binary" stays the default until the A/B has been run live
# (tools/ab_coordinate_detector.py replays recordings; --coord-matcher grey
# selects the new one for a run).  See the glyph_matcher docstring for why the
# blend cannot separate 0/6/9 and what that costs.
GLYPH_MATCHERS = ("binary", "grey")
DEFAULT_GLYPH_MATCHER = "binary"

# How square the rightmost small blob on a row must be to be believed as its
# DECIMAL POINT, as (min, max) of width over height.
#
# This is not a cosmetic tolerance: the decimal is what REGISTERS a row, and
# the rows are keyed top-down, so a row whose dot is not recognised is not
# abstained -- it is DROPPED, and every row below it moves up a key.  `x` then
# reports `y`'s number and the pose is plausible, complete and wrong, which is
# the failure class this whole module is built to avoid.  Measured on
# `recordings/20260805-150731-flight/rec_81075765.jpg` (eval tag A00, a
# perfectly crisp `(-106.507`): that row's dot rasterised **4 x 2** -- aspect
# 2.0, outside the shipped band -- and the frame read `x = -27.247`, which is
# the y row, with H's 200.519 landing in z.
#
# The wider band is safe for a reason that has nothing to do with the aspect:
# the anchor is the RIGHTMOST small blob on the row, and everything a wider
# band lets in -- a minus bar, a colon's dots -- is drawn to the LEFT of the
# digits.  A row that offers nothing but a minus registers with no digit slots,
# which holds its key and emits nothing: exactly FM-59's rule and the outcome
# that was wanted anyway.
DECIMAL_ASPECT = (0.45, 1.8)
DECIMAL_ASPECT_TOLERANT = (0.40, 2.4)

# The two knobs above are independent on purpose -- tools/ab_coordinate_detector.py
# can move one at a time -- but a RUN wants one switch, so the profiles below
# are what `--coord-detector` selects.  "shipped" must stay byte-for-byte the
# behaviour of every recording on disk; it is the default until the A/B has
# been watched live.
COORD_DETECTOR_PROFILES = {
    "shipped": {
        "matcher": "binary",
        "decimal_aspect": DECIMAL_ASPECT,
        "verify_row_keys": False,
    },
    "v2": {
        "matcher": "grey",
        "decimal_aspect": DECIMAL_ASPECT_TOLERANT,
        "verify_row_keys": True,
    },
}
# **`v2` IS THE DEFAULT** (2026-08-06, after the live session in FM-79).
# `--coord-detector shipped` restores the old reader for a run.
#
# What the constructor defaults do NOT do is follow it: a bare
# `CoordinateDetector()` is still the shipped reader, because two callers build
# one for a question that is not "where is the toon" and were calibrated
# against its numbers -- `indoor_ui.coordinate_panel_score` (0.000 for every
# speech balloon against 0.715/0.846/0.895 for thought bubbles, which is how a
# balloon reader tells the F1 bubble apart) and the filter studio's
# `CoordDetectorOCR`.  A profile is a property of a RUN's coordinate reading;
# quietly recalibrating someone else's detector from a flag it cannot see is
# how a fix becomes two bugs.  `CoordinateReader` installs the run's choice
# explicitly, which is the seam that keeps both true.
DEFAULT_COORD_PROFILE = "v2"


def detector_for_profile(name: str, **overrides) -> "CoordinateDetector":
    """Build the detector a ``--coord-detector`` value names."""
    if name not in COORD_DETECTOR_PROFILES:
        raise ValueError(
            f"unknown coordinate detector profile {name!r}; expected one of "
            f"{sorted(COORD_DETECTOR_PROFILES)}"
        )
    settings = dict(COORD_DETECTOR_PROFILES[name])
    settings.update(overrides)
    return CoordinateDetector(**settings)

# How far below its row's baseline a component may hang and still be offered
# as a digit slot, as a fraction of the ROI's typical glyph height.  Digits sit
# ON the baseline; X's `(` and z's `)` hang ~4 px (0.27 of a 15 px glyph)
# under it.  See _numeric_row_slots -- this is FM-69's whole fix.
DIGIT_MAX_DESCENT_FRAC = 0.15

# --- locating the panel ----------------------------------------------------
# The bubble is white paper, so a candidate is a big near-white blob. The
# bounds below only have to be loose enough to admit every bubble the game has
# ever drawn and tight enough that a search returns a handful of boxes rather
# than every cloud in the sky: the real discrimination is done by pointing the
# reader itself at each candidate (see find_panel_candidates).
PANEL_WHITE_LEVEL = 205
PANEL_MIN_WIDTH = 70
PANEL_MIN_HEIGHT = 70
PANEL_MAX_WIDTH_FRAC = 0.60
PANEL_MAX_HEIGHT_FRAC = 0.70
PANEL_SEARCH_BAND = (0.0, 0.85)          # fractions of frame height


def find_panel_candidates(
    image: np.ndarray,
    *,
    limit: int = 4,
    pad: int = 2,
) -> list[tuple[int, int, int, int]]:
    """Boxes that might be the F1 coordinate bubble, biggest first.

    The shipped ROI is a FIXED rectangle calibrated on one camera, and the
    bubble is a billboard over the toon's head: it moves and it SCALES.  When
    it renders somewhere else the reader sees an empty window and reports the
    coordinates lost forever, which is FM-51 -- so a caller that has come up
    empty asks here for somewhere else to look.

    This is deliberately a cheap, generous shortlist of white blobs and NOT a
    classifier.  Telling the coordinate bubble from a speech balloon, a
    nametag or a book page is a solved problem in this codebase -- run
    :meth:`CoordinateDetector.detect` on the box and see whether four rows of
    ``int.ddd`` come out, which is the same trick ``indoor_ui.detect_dialogue``
    uses in reverse to reject the coordinate bubble.  Nothing but the real
    panel produces those rows.

    One blob IS rejected here, and it is geometry rather than classification:
    a bubble whose paper runs off the TOP of the frame.  The rows are keyed
    top-down -- first numeric row is x, then y, z, h -- so a first row that is
    not in the image at all does not abstain, it shifts every row below it one
    key up, and the reader has nothing to notice with (FM-59: a mid-jump toon
    put the bubble at y=0 and `93.104` -- the y row -- was read as x).  FM-42's
    and FM-4's guards cannot cover this: they abstain a row whose glyph or sign
    is unreadable, which KEEPS it in its slot; here there is no row to abstain
    on.  A bubble cut off at the top is unkeyable, so it is not offered.  The
    other three edges are safe by construction: the band's own bottom is at
    0.85 of the frame, so a blob that reaches it is truncated by the BAND and
    only loses trailing rows (h), which is the ordinary 3-row read; and a
    left/right clip loses digits inside a row, which is exactly what FM-42's
    border-ink abstention already refuses.
    """
    if image is None or image.size == 0:
        return []
    height, width = image.shape[:2]
    top = int(height * PANEL_SEARCH_BAND[0])
    bottom = int(height * PANEL_SEARCH_BAND[1])
    band = image[top:bottom]
    if band.size == 0:
        return []
    if band.ndim == 3:
        white = np.all(band >= PANEL_WHITE_LEVEL, axis=2)
    else:
        white = band >= PANEL_WHITE_LEVEL
    mask = white.astype(np.uint8)
    # The text punches holes in the paper; close them so the paper is one blob.
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, _, stats, _ = cv.connectedComponentsWithStats(mask, 8)
    boxes: list[tuple[int, tuple[int, int, int, int]]] = []
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index][:5])
        if w < PANEL_MIN_WIDTH or h < PANEL_MIN_HEIGHT:
            continue
        if w > width * PANEL_MAX_WIDTH_FRAC or h > height * PANEL_MAX_HEIGHT_FRAC:
            continue
        if y + top <= 0:
            # Runs off the top of the frame: unkeyable, see the docstring.
            continue
        box = (
            max(0, x - pad),
            max(0, y + top - pad),
            min(width, x + w + pad),
            min(height, y + top + h + pad),
        )
        boxes.append((area, box))
    boxes.sort(key=lambda item: item[0], reverse=True)
    return [box for _, box in boxes[:limit]]


@dataclass(frozen=True)
class GlyphMatch:
    character: str
    score: float
    bbox: tuple[int, int, int, int]
    # Best score minus the best score of any OTHER character: how decisively
    # this glyph beat the runner-up (6 vs 8 flips have tiny margins).
    margin: float = 1.0


@dataclass(frozen=True)
class DetectionResult:
    coordinates: dict[str, float]
    lines: tuple[str, ...]
    confidence: float
    glyphs: tuple[GlyphMatch, ...]
    roi: tuple[int, int, int, int] | None = None
    baselines: tuple[int, ...] = ()
    decimal_anchors: tuple[tuple[int, int, int, int], ...] = ()
    threshold_mask: np.ndarray | None = None


class CoordinateDetector:
    """Recognise the four numeric rows in Toontown's coordinate panel."""

    def __init__(
        self,
        font_path: str | Path = DEFAULT_FONT,
        *,
        dark_threshold: int = 120,
        minimum_score: float | None = None,
        minimum_margin: float | None = None,
        matcher: str = DEFAULT_GLYPH_MATCHER,
        decimal_aspect: tuple[float, float] = DECIMAL_ASPECT,
        verify_row_keys: bool = False,
    ) -> None:
        self.font_path = Path(font_path)
        if not self.font_path.is_file():
            raise FileNotFoundError(f"Impress BT font not found: {self.font_path}")
        if matcher not in GLYPH_MATCHERS:
            raise ValueError(
                f"unknown glyph matcher {matcher!r}; expected one of "
                f"{GLYPH_MATCHERS}"
            )
        self.dark_threshold = dark_threshold
        self.matcher = matcher
        self.decimal_aspect = tuple(decimal_aspect)
        self.verify_row_keys = bool(verify_row_keys)
        # The two matchers score on different scales -- a blend of four
        # features against a Pearson correlation -- so each brings its own
        # floors and an explicit argument still overrides them.
        if matcher == "grey":
            from ttbot.perception.glyph_matcher import (
                MIN_MARGIN,
                MIN_SCORE,
                GreyGlyphMatcher,
            )

            self.minimum_score = MIN_SCORE if minimum_score is None else minimum_score
            self.minimum_margin = (
                MIN_MARGIN if minimum_margin is None else minimum_margin
            )
            self._grey = GreyGlyphMatcher(
                self.font_path,
                minimum_score=self.minimum_score,
                minimum_margin=self.minimum_margin,
            )
        else:
            self.minimum_score = 0.28 if minimum_score is None else minimum_score
            self.minimum_margin = (
                0.015 if minimum_margin is None else minimum_margin
            )
            self._grey = None
        self._templates = self._make_templates()
        self._digit_bank_cache: dict[int, tuple[np.ndarray, ...]] = {}

    @staticmethod
    def _normalise_glyph(glyph: np.ndarray, size: int = 40) -> np.ndarray:
        """Place a tightly cropped binary glyph on a fixed, padded canvas."""
        points = cv.findNonZero(glyph)
        if points is None:
            return np.zeros((size, size), dtype=np.uint8)
        x, y, w, h = cv.boundingRect(points)
        glyph = glyph[y : y + h, x : x + w]
        target = size - 8
        scale = min(target / max(w, 1), target / max(h, 1))
        resized = cv.resize(
            glyph,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR,
        )
        canvas = np.zeros((size, size), dtype=np.uint8)
        oy = (size - resized.shape[0]) // 2
        ox = (size - resized.shape[1]) // 2
        canvas[oy : oy + resized.shape[0], ox : ox + resized.shape[1]] = resized
        return canvas

    def _make_templates(
        self,
    ) -> dict[str, tuple[tuple[np.ndarray, float, float, int, int], ...]]:
        # FreeType hinting changes small glyphs appreciably. Keeping templates
        # at the actual HUD font-size range is both faster and more accurate
        # than trying to make one large outline represent every raster size.
        templates: dict[str, list[tuple[np.ndarray, float, float, int, int]]] = {
            character: [] for character in TEMPLATE_CHARACTERS
        }
        for size in range(14, 29):
            font = ImageFont.truetype(str(self.font_path), size)
            for character in templates:
                canvas = Image.new("L", (48, 48), 0)
                draw = ImageDraw.Draw(canvas)
                draw.text((8, 2), character, font=font, fill=255)
                raw = np.asarray(canvas)
                _, mask = cv.threshold(raw, 105, 255, cv.THRESH_BINARY)
                points = cv.findNonZero(mask)
                if points is None:
                    continue
                _, _, w, h = cv.boundingRect(points)
                templates[character].append(
                    (
                        self._normalise_glyph(mask),
                        w / max(h, 1),
                        float(cv.countNonZero(mask)) / (w * h),
                        h,
                        self._hole_count(mask),
                    )
                )
        return {character: tuple(variants) for character, variants in templates.items()}

    @staticmethod
    def _hole_count(glyph: np.ndarray) -> int:
        """Count enclosed counters (6 has one; 8 has two)."""
        contours, hierarchy = cv.findContours(
            (glyph > 0).astype(np.uint8),
            cv.RETR_CCOMP,
            cv.CHAIN_APPROX_SIMPLE,
        )
        if not contours or hierarchy is None:
            return 0
        return sum(1 for item in hierarchy[0] if item[3] >= 0)

    @staticmethod
    def _as_gray(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image
        if image.shape[2] == 4:
            return cv.cvtColor(image, cv.COLOR_BGRA2GRAY)
        return cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    def _components(
        self, image: np.ndarray
    ) -> tuple[
        np.ndarray,
        list[tuple[int, int, int, int, int]],
        list[tuple[int, int, int, int]],
    ]:
        gray = self._as_gray(image)
        mask = np.where(gray < self.dark_threshold, 255, 0).astype(np.uint8)
        count, labels, stats, _ = cv.connectedComponentsWithStats(mask, 8)
        height, width = mask.shape
        components: list[tuple[int, int, int, int, int]] = []
        border_glyphs: list[tuple[int, int, int, int]] = []
        for label in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[label])
            # Curves from the panel border touch the ROI edges or are much larger
            # than an individual character.
            if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
                # Glyph-sized ink cut by the LEFT border is remembered even
                # though it cannot be read: a drifted panel's clipped minus
                # or leading digit lives there, and the row it belongs to
                # must abstain rather than read an unsigned, shortened
                # number (rec_46015859: -62.943 read as +62.943).
                if x <= 1 and w <= 30 and h <= 35 and area <= 550:
                    border_glyphs.append((x, y, w, h))
                continue
            if not (1 <= w <= 30 and 1 <= h <= 35 and 1 <= area <= 550):
                continue
            components.append((x, y, w, h, label))
        return labels, components, border_glyphs

    @staticmethod
    def _row_baselines(
        components: Iterable[tuple[int, int, int, int, int]]
    ) -> list[int]:
        # Full-height glyphs establish baselines; dots and minus signs are
        # attached afterwards.
        bottoms = sorted(y + h for _, y, w, h, _ in components if h >= 7 and w >= 2)
        groups: list[list[int]] = []
        for bottom in bottoms:
            if not groups or bottom - round(float(np.median(groups[-1]))) > 4:
                groups.append([bottom])
            else:
                groups[-1].append(bottom)
        rows = [
            round(float(np.median(group)))
            for group in groups
            if len(group) >= 2
        ]
        return rows

    def _digit_bank(self, height: int) -> tuple[np.ndarray, ...]:
        """Vectorized digit templates nearest to an observed ink height."""
        if height in self._digit_bank_cache:
            return self._digit_bank_cache[height]
        records = []
        characters = []
        for character in "0123456789":
            variants = sorted(
                self._templates[character],
                key=lambda variant: abs(variant[3] - height),
            )[:2]
            for record in variants:
                records.append(record)
                characters.append(character)
        images = np.stack([record[0] for record in records]).astype(np.float32) / 255.0
        flat = images.reshape(len(records), -1)
        centred = flat - flat.mean(axis=1, keepdims=True)
        centred /= np.linalg.norm(centred, axis=1, keepdims=True) + 1e-6
        bank = (
            np.asarray(characters),
            centred,
            (flat > (80 / 255)).astype(np.float32),
            np.asarray([record[1] for record in records], dtype=np.float32),
            np.asarray([record[2] for record in records], dtype=np.float32),
            np.asarray([record[4] for record in records], dtype=np.float32),
        )
        self._digit_bank_cache[height] = bank
        return bank

    def _recognise_digit_batch(
        self,
        glyphs: list[tuple[np.ndarray, tuple[int, int, int, int]]],
    ) -> list[GlyphMatch]:
        """Classify all same-height glyphs with one matrix operation per height."""
        results: list[GlyphMatch | None] = [None] * len(glyphs)
        by_height: dict[int, list[int]] = {}
        for index, (_, bbox) in enumerate(glyphs):
            by_height.setdefault(bbox[3], []).append(index)

        for height, indices in by_height.items():
            normalised = np.stack(
                [self._normalise_glyph(glyphs[index][0]) for index in indices]
            ).astype(np.float32) / 255.0
            flat = normalised.reshape(len(indices), -1)
            centred = flat - flat.mean(axis=1, keepdims=True)
            centred /= np.linalg.norm(centred, axis=1, keepdims=True) + 1e-6
            observed_on = (flat > (80 / 255)).astype(np.float32)
            characters, templates, template_on, aspects, fills, holes = (
                self._digit_bank(height)
            )

            correlation = centred @ templates.T
            intersection = observed_on @ template_on.T
            union = (
                observed_on.sum(axis=1, keepdims=True)
                + template_on.sum(axis=1)[None, :]
                - intersection
            )
            visual = 0.72 * correlation + 0.28 * (
                intersection / np.maximum(union, 1.0)
            )
            observed_aspects = np.asarray(
                [
                    glyphs[index][1][2] / max(glyphs[index][1][3], 1)
                    for index in indices
                ],
                dtype=np.float32,
            )[:, None]
            observed_fills = np.asarray(
                [
                    cv.countNonZero(glyphs[index][0])
                    / max(glyphs[index][1][2] * glyphs[index][1][3], 1)
                    for index in indices
                ],
                dtype=np.float32,
            )[:, None]
            observed_holes = np.asarray(
                [self._hole_count(glyphs[index][0]) for index in indices],
                dtype=np.float32,
            )[:, None]
            aspect_score = np.exp(
                -1.4
                * np.abs(
                    np.log((observed_aspects + 0.08) / (aspects[None, :] + 0.08))
                )
            )
            fill_score = np.exp(-2.0 * np.abs(observed_fills - fills[None, :]))
            topology_score = np.exp(
                -1.8 * np.abs(observed_holes - holes[None, :])
            )
            scores = (
                0.60 * visual
                + 0.17 * aspect_score
                + 0.08 * fill_score
                + 0.15 * topology_score
            )
            # The bank holds up to two size variants per character, so the
            # runner-up must be the best OTHER character, not the same
            # character's second variant.
            unique_characters = sorted(set(characters))
            per_character = np.stack(
                [
                    scores[:, characters == character].max(axis=1)
                    for character in unique_characters
                ],
                axis=1,
            )
            winners = per_character.argmax(axis=1)
            sorted_scores = np.sort(per_character, axis=1)
            margins = sorted_scores[:, -1] - sorted_scores[:, -2]
            for row, index in enumerate(indices):
                winner = int(winners[row])
                results[index] = GlyphMatch(
                    str(unique_characters[winner]),
                    float(per_character[row, winner]),
                    glyphs[index][1],
                    float(margins[row]),
                )
        return [result for result in results if result is not None]

    def _recognise_grey_batch(
        self,
        glyphs: list[tuple[np.ndarray, tuple[int, int, int, int]]],
        gray: np.ndarray,
        labels: np.ndarray,
        glyph_labels: list[int],
    ) -> list[GlyphMatch]:
        """Classify each glyph against grey renderings (see glyph_matcher).

        A glyph the matcher cannot judge -- no rendering of any digit fits the
        box, or the crop is flat paper -- comes back with score 0.0, which the
        row-level gate refuses exactly as it refuses a weak binary match.
        Abstaining is always the safe direction here: a rejected row is a
        degraded tick, a wrong digit is a wrong pose.
        """
        matches: list[GlyphMatch] = []
        for (_, bbox), label in zip(glyphs, glyph_labels):
            result = self._grey.match_glyph(gray, labels, bbox, label)
            if result is None:
                matches.append(GlyphMatch("", 0.0, bbox, 0.0))
                continue
            matches.append(
                GlyphMatch(result.character, result.score, bbox, result.margin)
            )
        return matches

    @staticmethod
    def _numeric_row_slots(
        components: list[tuple[int, int, int, int, int]],
        baseline: int,
        typical_height: float,
        border_glyphs: tuple[tuple[int, int, int, int], ...] = (),
        decimal_aspect: tuple[float, float] = DECIMAL_ASPECT,
    ) -> tuple[
        list[tuple[int, int, int, int, int]],
        bool | None,
        tuple[int, int, int, int, int] | None,
    ]:
        """Find digit slots around the row's rightmost decimal-point anchor.

        The middle element of the return value is the row's sign: ``True``
        (minus), ``False`` (positive), or ``None`` — the sign window held
        something that is neither a minus bar nor X's opening ``(``, so the
        sign cannot be told and the row must be rejected. A wrong sign
        mirrors the toon across an axis and nothing downstream can tell
        (HANDOVER_COORD_SIGN.md); a missing fix is just a degraded tick.
        """
        row = [
            component
            for component in components
            if (
                abs((component[1] + component[3]) - baseline) <= 4
                if component[3] >= 7
                else baseline - typical_height
                <= component[1] + component[3] / 2
                <= baseline + 2
            )
        ]
        dots = [
            component
            for component in row
            if component[2] <= 5
            and component[3] <= 5
            and decimal_aspect[0]
            <= component[2] / max(component[3], 1)
            <= decimal_aspect[1]
        ]
        if not dots:
            return [], False, None
        decimal = max(dots, key=lambda component: component[0])
        dx, _, dw, _, _ = decimal
        # A DIGIT SITS ON THE BASELINE; X's opening `(` HANGS BELOW IT.
        # The height band alone cannot separate them and it was never more
        # than a pixel from failing (FM-69, live 2026-08-05): the paren
        # rasterises 5 x 18-19 against digits at 11-12 x 13-15, so it clears
        # the `w/h <= 1.15` test outright and the `<= 1.20 * typical_height`
        # ceiling only rejects it while the ROI's MEDIAN glyph height is 14 --
        # at 15 the ceiling is 18.0 and an 18 px paren is admitted, walks into
        # the integer run one gap of 1 px left of the leading digit, and reads
        # as a `1`.  Two frames 94 ms apart read the same `(425.456` as
        # `1425.456` and `425.456`, and the run drove a thousand units off its
        # own street on the first.  The descent is the invariant the height is
        # not: measured on those frames every digit's bottom lands EXACTLY on
        # the row baseline (deviation 0) while both parens -- X's opener and
        # z's closer -- hang 4 px under it.  Relative to the glyph height so a
        # rescaled HUD degrades the same way everything else here does.
        digits = [
            component
            for component in row
            if 0.68 * typical_height <= component[3] <= 1.20 * typical_height
            and component[2] / component[3] <= 1.15
            and component[1] + component[3]
            <= baseline + max(2.0, DIGIT_MAX_DESCENT_FRAC * typical_height)
        ]

        # Three fixed fractional slots, walking right from the decimal.
        right: list[tuple[int, int, int, int, int]] = []
        cursor = dx + dw
        for component in sorted(
            (item for item in digits if item[0] >= cursor),
            key=lambda item: item[0],
        ):
            gap = component[0] - cursor
            if gap > 6:
                break
            right.append(component)
            cursor = component[0] + component[2]
            if len(right) == 3:
                break
        if len(right) != 3:
            return [], False, decimal

        # Variable-width integer slots form a contiguous run to the left.
        left_reversed: list[tuple[int, int, int, int, int]] = []
        cursor = dx
        for component in sorted(
            (item for item in digits if item[0] + item[2] <= dx),
            key=lambda item: item[0],
            reverse=True,
        ):
            gap = cursor - (component[0] + component[2])
            if gap > 5:
                break
            left_reversed.append(component)
            cursor = component[0]
            if len(left_reversed) == 6:
                break
        if not left_reversed:
            return [], False, decimal

        # The sign is whatever ends 0-4 px left of the first integer digit.
        # Measured over 2 371 recorded frames (2026-07-29): a real minus is a
        # 5-6 x 2-3 px bar at gap 1-3 — its height varies with anti-aliasing,
        # and the old `aspect >= 1.8` test read the 5x3 raster as "no sign"
        # on 933 of 1 061 negative-X frames. X's opening `(` (5 x 18-19)
        # lands at gap 1 only when x is positive; the H colon's dots
        # (3-4 px square) stay at gap 8, outside the window. Both shape
        # tests scale with the row height so a resized HUD degrades to
        # abstention rather than to a silently dropped sign.
        # `row` membership is strict about the baseline, which a real minus
        # always satisfies — but the `(` descends below it and can miss the
        # cut by a pixel, so paren evidence (and the interior proof below)
        # is gathered from everything overlapping the row's band instead.
        # Half the component must overlap: the row's own paren overlaps its
        # band by ~80% of its height, the row ABOVE's descending paren by
        # 1-2 px, and counting the latter reads y as minus-and-paren.
        band_top = round(baseline - typical_height) - 2
        flank = [
            component
            for component in components
            if component[0] + component[2] <= cursor + 1
            and min(component[1] + component[3], baseline + 2)
            - max(component[1], band_top)
            >= max(2, component[3] // 2)
        ]
        sign_window = [
            component
            for component in row
            if 0 <= cursor - (component[0] + component[2]) <= 4
        ]
        minus_like = [
            component
            for component in sign_window
            if component[3] <= 0.32 * typical_height
            and component[2] >= 4
            and component[2] / max(component[3], 1) >= 1.4
        ]
        paren_like = [
            component
            for component in flank
            if 0 <= cursor - (component[0] + component[2]) <= 4
            and component[3] >= 0.68 * typical_height
            and component[2] / max(component[3], 1) <= 0.45
        ]
        unexplained = [
            component
            for component in sign_window
            if component not in minus_like and component not in paren_like
        ]
        minus: bool | None
        if unexplained or (minus_like and paren_like):
            minus = None
        elif minus_like or paren_like:
            minus = bool(minus_like)
        else:
            # An EMPTY window reads "positive by absence" — which is exactly
            # what a border-clipped minus looks like: a drifting panel puts
            # the sign on the ROI border, where _components drops it, and
            # -62.943 reads as a confident +62.943 (rec_46015859). Two
            # proofs of innocence, because parked panels can show a 1-2 px
            # sliver of bubble outline down the ROI edge (rec_21158109) and
            # indoor layouts park the digits themselves further left: a row
            # mark wholly left of the window (X's `(`, H's colon) proves the
            # number's left edge is interior — a left-shifted panel and
            # visible scenery cannot both be true — and failing that, border
            # ink in the row's band condemns the row when it is glyph-wide
            # (>= 3 px) or the digits start left of a parked panel's 13-22.
            minus = False
            interior_proof = any(
                cursor - (component[0] + component[2]) > 4
                for component in flank
            )
            if not interior_proof:
                clipped = [
                    glyph
                    for glyph in border_glyphs
                    if glyph[1] <= baseline + 2
                    and glyph[1] + glyph[3] >= band_top
                ]
                if any(w >= 3 for _, _, w, _ in clipped) or (
                    clipped and cursor < 16
                ):
                    minus = None
        return list(reversed(left_reversed)) + right, minus, decimal

    @staticmethod
    def _row_parens(
        components: list[tuple[int, int, int, int, int]],
        baseline: int,
        typical_height: float,
        slots: list[tuple[int, int, int, int, int]],
    ) -> tuple[bool, bool]:
        """Does this row OPEN with ``(`` and/or CLOSE with ``)``?

        The panel labels its own rows and nothing else in this module reads
        the label: ``(`` is drawn only beside x's first digit and ``)`` only
        after z's last.  Those two marks are what make :meth:`_row_keys_shifted`
        possible.  Shape test is FM-42's paren rule -- tall (>= 0.68 of the
        row's ink height) and narrow (w/h <= 0.45), which separates a paren
        from every digit and from the H colon's dots.
        """
        if not slots:
            return False, False
        first = min(slot[0] for slot in slots)
        last = max(slot[0] + slot[2] for slot in slots)
        band_top = round(baseline - typical_height) - 2
        tall = [
            component
            for component in components
            if component[3] >= 0.68 * typical_height
            and component[2] / max(component[3], 1) <= 0.45
            and min(component[1] + component[3], baseline + 4)
            - max(component[1], band_top)
            >= max(2, component[3] // 2)
        ]
        opens = any(
            component[0] + component[2] <= first + 1
            and first - (component[0] + component[2]) <= 6
            for component in tall
        )
        closes = any(
            component[0] >= last - 1 and component[0] - last <= 6
            for component in tall
        )
        return opens, closes

    @staticmethod
    def _split_touching_glyphs(
        labels: np.ndarray,
        components: Iterable[tuple[int, int, int, int, int]],
    ) -> list[tuple[int, int, int, int, int]]:
        """Split adjacent glyphs joined by small-font rasterisation.

        At some hinted sizes Impress BT's digits touch diagonally. The resulting
        component is much wider than it is tall and has clear low-density
        vertical valleys between glyphs.
        """
        components = list(components)
        ordinary_widths = [
            w
            for _, _, w, h, _ in components
            if h >= 7 and 0.30 <= w / h <= 1.05
        ]
        typical_width = (
            float(np.median(ordinary_widths)) if ordinary_widths else 9.0
        )
        output: list[tuple[int, int, int, int, int]] = []
        for x, y, w, h, label in components:
            looks_joined = w / h >= 1.35 or w > 1.32 * typical_width
            if h < 7 or not looks_joined:
                output.append((x, y, w, h, label))
                continue
            parts = max(2, round(w / (0.9 * h)))
            projection = np.count_nonzero(
                labels[y : y + h, x : x + w] == label, axis=0
            )
            cuts = [0]
            for part in range(1, parts):
                target = round(part * w / parts)
                search_span = max(3, round(0.4 * w / parts))
                low = max(cuts[-1] + 2, target - search_span)
                high = min(w - 2, target + search_span)
                if low > high:
                    continue
                cut = min(range(low, high + 1), key=lambda column: projection[column])
                cuts.append(cut)
            cuts.append(w)
            if len(cuts) != parts + 1:
                output.append((x, y, w, h, label))
                continue
            for left, right in zip(cuts, cuts[1:]):
                submask = labels[y : y + h, x + left : x + right] == label
                points = cv.findNonZero(submask.astype(np.uint8))
                if points is None:
                    continue
                sx, sy, sw, sh = cv.boundingRect(points)
                output.append((x + left + sx, y + sy, sw, sh, label))
        return output

    @staticmethod
    def _number_from_line(line: str) -> float | None:
        # Labels/parentheses can precede a value, so select the final numeric
        # token on each row. A decimal point consists of its own glyph.
        matches = NUMBER_RE.findall(line)
        if not matches:
            return None
        try:
            return float(matches[-1])
        except ValueError:
            return None

    def detect(
        self,
        image: np.ndarray,
        roi: tuple[int, int, int, int] | None = None,
    ) -> DetectionResult:
        """Detect coordinates.

        ``roi`` is ``(x1, y1, x2, y2)`` in image pixels. Bounding boxes in the
        returned glyph diagnostics are translated back into image coordinates.
        """
        if image is None or image.size == 0:
            return DetectionResult({}, (), 0.0, ())

        offset_x = offset_y = 0
        working = image
        if roi is not None:
            x1, y1, x2, y2 = roi
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
            if x2 <= x1 or y2 <= y1:
                return DetectionResult({}, (), 0.0, ())
            working = image[y1:y2, x1:x2]
            offset_x, offset_y = x1, y1

        labels, components, border_glyphs = self._components(working)
        baselines = self._row_baselines(components)
        components = self._split_touching_glyphs(labels, components)
        major_heights = [h for _, _, _, h, _ in components if h >= 7]
        typical_height = (
            float(np.median(major_heights)) if major_heights else 14.0
        )
        pending_glyphs: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
        # The component label behind each pending glyph.  The binary matcher
        # has already baked it into the mask; the grey one needs it to know
        # which ink in its padded crop is the glyph's own (glyph_matcher.crop).
        pending_labels: list[int] = []
        row_indices: list[list[int]] = []
        row_signs: list[bool | None] = []
        row_left_counts: list[int] = []
        decimal_anchors: list[tuple[int, int, int, int]] = []
        selected_baselines: list[int] = []
        # A row is identified by its DECIMAL ANCHOR, not by its baseline, and
        # a row whose anchor is there but whose digits are not still occupies
        # its slot.  Both halves are FM-59 (3), measured on
        # `recordings/20260805-003040-flight/rec_28875578.jpg`: another toon's
        # speech balloon overlapped the bubble from the left, its black
        # outline merged with the `2` of the `2.503` row, and that row came
        # back with a decimal anchor and no usable digits.  The old `continue`
        # dropped it -- and the rows are keyed top-down by POSITION, so `z`
        # became `y` and `H` became `z`, which reads as a plausible pose with
        # no heading in it.  Fifteen seconds of `COORDINATES LOST` on a leg
        # that had the numbers plainly on screen followed.
        #
        # This is the same rule FM-42 already applies one stage later (a row
        # whose sign or glyphs are refused emits "" and keeps its key); it was
        # simply not applied to a row that fails EARLIER, on its digit slots.
        # The decimal is what makes that safe: `int.ddd` three-deep is the
        # shape of a coordinate row and of nothing else in the bubble, so an
        # anchor is evidence a row is THERE even when its value is unreadable.
        #
        # The dedupe is the second half.  A row split by an overlap yields two
        # baselines (41 and 53 on that frame) resolving to the SAME anchor,
        # and registering both would shift the rows below down a key -- the
        # very fault this is fixing, mirrored.
        rows: list[tuple[int, list, bool | None, tuple]] = []
        anchor_at: dict[tuple[int, int, int, int, int], int] = {}
        for baseline in baselines:
            slots, minus, decimal = self._numeric_row_slots(
                components,
                baseline,
                typical_height,
                tuple(border_glyphs),
                self.decimal_aspect,
            )
            if decimal is None:
                continue
            previous = anchor_at.get(decimal)
            if previous is not None:
                # Same row, seen twice. Prefer the reading that has digits.
                if slots and not rows[previous][1]:
                    rows[previous] = (baseline, slots, minus, decimal)
                continue
            anchor_at[decimal] = len(rows)
            rows.append((baseline, slots, minus, decimal))
            if len(rows) == 4:
                break

        # THE PANEL LABELS ITS OWN ROWS, AND THE FIRST ONE HAS TO BE x.
        #
        # Keys are assigned top-down, so a row lost off the TOP is not
        # abstained, it is deleted and everything below moves up a key -- the
        # FM-77 fault, reached the other way.  Live 2026-08-06, driving into a
        # Loopy Lane tunnel: the ROI's top edge clipped the x row, `_components`
        # dropped its glyphs as border ink, and a panel plainly reading
        # `(-451.277 / 71.765 / 0.025) H: 90.000` came back
        # `x=71.765, y=0.025, z=90.000` for 56 consecutive ticks.  Nothing
        # downstream can refuse that on its face; only the reckoner's teleport
        # test caught it, and only because the toon had a recent anchor.
        #
        # `(` is drawn beside x's first digit, `)` after z's last, and nowhere
        # else on the panel.  So the marks NAME two of the four rows: the row
        # that opens is x and belongs at index 0, the row that closes is z and
        # belongs at index 2.  Either landing anywhere else means rows above it
        # are missing and the keys are a guess.
        #
        # Testing only the FIRST row is not enough and the live frame above is
        # why: `y` is the unmarked row, so a shift of ONE leaves index 0 with
        # no mark at all.  The closing paren is the reliable one -- it is at a
        # fixed depth whatever happened above it.
        #
        # It refuses on POSITIVE evidence only, which is the whole design: rows
        # carrying no mark (a relocated ROI that cropped the paren, a
        # half-drawn bubble, a 2-row read that never reaches z) prove nothing
        # and are left alone.  Measured over 552 recorded frames, 85 first rows
        # open and 402 carry neither; the 8 that CLOSE at index 0 read `4.025`,
        # `4.025`, `0.025`, `4.025`, `0.025`, `0.025`, `4.025`, `0.525` for x --
        # every one a GROUND HEIGHT in the x slot.
        #
        # The values are dropped and the BASELINES are kept, so this reads
        # downstream as FM-42's "structure found, value refused" and holds the
        # ROI where it is.  Whether a persistently clipped panel should instead
        # start FM-51's relocation search is open: it would be right when the
        # window is genuinely misplaced and wrong for the transient tunnel case
        # above, and nothing on disk separates them yet.
        if self.verify_row_keys and rows:
            marks = [
                self._row_parens(components, baseline, typical_height, slots)
                for baseline, slots, _, _ in rows
            ]
            opening = [i for i, (opens, closes) in enumerate(marks) if opens]
            closing = [i for i, (opens, closes) in enumerate(marks) if closes]
            mis_keyed = (opening and opening[0] != 0) or (
                closing and closing[0] != 2
            )
            if mis_keyed:
                rows = [(baseline, [], None, decimal)
                        for baseline, _, _, decimal in rows]

        for baseline, slots, minus, decimal in rows:
            if not slots:
                # Structure found, value unreadable: hold the slot and emit
                # nothing, so the rows below keep their keys.
                row_indices.append([])
                row_signs.append(minus)
                row_left_counts.append(0)
                selected_baselines.append(baseline)
                decimal_anchors.append(
                    (decimal[0] + offset_x, decimal[1] + offset_y,
                     decimal[2], decimal[3])
                )
                continue
            indices: list[int] = []
            left_count = 0
            for x, y, w, h, label in slots:
                glyph = np.where(labels[y : y + h, x : x + w] == label, 255, 0).astype(
                    np.uint8
                )
                indices.append(len(pending_glyphs))
                pending_glyphs.append((glyph, (x, y, w, h)))
                pending_labels.append(label)
                if decimal is not None and x < decimal[0]:
                    left_count += 1
            row_indices.append(indices)
            row_signs.append(minus)
            row_left_counts.append(left_count)
            selected_baselines.append(baseline)
            if decimal is not None:
                decimal_anchors.append(
                    (
                        decimal[0] + offset_x,
                        decimal[1] + offset_y,
                        decimal[2],
                        decimal[3],
                    )
                )

        if self.matcher == "grey":
            local_matches = self._recognise_grey_batch(
                pending_glyphs, self._as_gray(working), labels, pending_labels
            )
        else:
            local_matches = self._recognise_digit_batch(pending_glyphs)
        all_matches = [
            GlyphMatch(
                match.character,
                match.score,
                (
                    match.bbox[0] + offset_x,
                    match.bbox[1] + offset_y,
                    match.bbox[2],
                    match.bbox[3],
                ),
                match.margin,
            )
            for match in local_matches
        ]
        lines: list[str] = []
        values: list[float | None] = []
        for indices, minus, left_count in zip(
            row_indices, row_signs, row_left_counts
        ):
            row_matches = [local_matches[index] for index in indices]
            # One weak or ambiguous glyph invalidates the WHOLE row: an
            # empty slot silently turns -433.9 into -33.9, and a hair-thin
            # 6-vs-8 win emits a plausible-looking wrong coordinate
            # (recording 20260722-042637). A rejected row is a degraded
            # tick the smoother absorbs; a wrong number poisons the
            # follower.
            usable = all(
                match.score >= self.minimum_score
                and match.margin >= self.minimum_margin
                for match in row_matches
            )
            # minus is None means the sign window was ambiguous: the row is
            # rejected here, AFTER registration, so it still occupies its
            # x/y/z/h slot and cannot shift the rows below it up a key.
            if minus is None or not usable or len(row_matches) - left_count != 3:
                lines.append("")
                values.append(None)
                continue
            line = (
                ("-" if minus else "")
                + "".join(match.character for match in row_matches[:left_count])
                + "."
                + "".join(match.character for match in row_matches[left_count:])
            )
            lines.append(line)
            values.append(self._number_from_line(line))

        coordinates: dict[str, float] = {}
        for key, value in zip(("x", "y", "z", "h"), values):
            if value is not None:
                coordinates[key] = value
        accepted_scores = [match.score for match in all_matches if match.score >= self.minimum_score]
        confidence = float(np.mean(accepted_scores)) if accepted_scores else 0.0
        threshold_mask = np.where(
            self._as_gray(working) < self.dark_threshold, 255, 0
        ).astype(np.uint8)
        return DetectionResult(
            coordinates,
            tuple(lines),
            confidence,
            tuple(all_matches),
            roi,
            tuple(baseline + offset_y for baseline in selected_baselines),
            tuple(decimal_anchors),
            threshold_mask,
        )

    @staticmethod
    def visualise(image: np.ndarray, result: DetectionResult) -> np.ndarray:
        output = image.copy()
        if output.ndim == 2:
            output = cv.cvtColor(output, cv.COLOR_GRAY2BGR)
        for match in result.glyphs:
            x, y, w, h = match.bbox
            colour = (0, 210, 0) if match.score >= 0.28 else (0, 0, 255)
            cv.rectangle(output, (x, y), (x + w, y + h), colour, 1)
            cv.putText(
                output,
                match.character,
                (x, max(8, y - 2)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.35,
                colour,
                1,
                cv.LINE_AA,
            )
        for baseline in result.baselines:
            cv.line(output, (0, baseline), (output.shape[1] - 1, baseline), (255, 180, 0), 1)
        for x, y, w, h in result.decimal_anchors:
            cv.rectangle(output, (x - 2, y - 2), (x + w + 2, y + h + 2), (255, 0, 255), 1)
        return output


def _parse_roi(value: str) -> tuple[int, int, int, int]:
    values = tuple(int(part) for part in value.split(","))
    if len(values) != 4:
        raise argparse.ArgumentTypeError("ROI must be x1,y1,x2,y2")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--roi", type=_parse_roi, help="x1,y1,x2,y2")
    parser.add_argument("--font", default=str(DEFAULT_FONT))
    parser.add_argument("--debug-output")
    args = parser.parse_args()

    image = cv.imread(args.image, cv.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")
    detector = CoordinateDetector(args.font)
    result = detector.detect(image, args.roi)
    print(result.coordinates)
    print(f"lines={result.lines} confidence={result.confidence:.3f}")
    if args.debug_output:
        cv.imwrite(args.debug_output, detector.visualise(image, result))


if __name__ == "__main__":
    main()
