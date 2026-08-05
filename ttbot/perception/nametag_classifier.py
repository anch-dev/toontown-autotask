"""Fast template classification for YOLO-detected TTC nametag crops.

The YOLO detector answers "there is a nametag there"; this module answers
"which cog". It renders each candidate tag with
:func:`generate_nametags.render_nametag`, scales it to a canonical height and
correlates it against the detected crop — no model, no GPU, ~0.8 ms per
detection on CPU.

Measured behaviour (2026-07-27, 144 hand-read detections from
``recordings/20260722-042637`` + ``20260724-011748`` + ``20260722-170506``,
the first in-the-wild ground truth this classifier has ever had — see
NAMETAG_YOLO.md "In-the-wild evaluation"):

===============================  ========  =======  ==========
variant                          recall    wrong    false-ID
===============================  ========  =======  ==========
previous (10-cog, free-slide)    28%       15       0/45
this module                      64%       0        0/45
===============================  ========  =======  ==========

"recall" is over the 95 detections whose tag a human could read; "false-ID"
is over the 45 detections that are not cog tags at all (the F1 coordinate
thought-bubble, toon nametags, the off-screen edge indicator) and so must be
abstained on. Three things account for the difference, all of them found by
that ground truth and none visible without it:

**1. The vocabulary was missing the most common cog.** The old hand-typed
ten-name set omitted Bloodsucker (Lawbot tier 2) and Name Dropper (Sellbot
tier 3). Bloodsucker alone is 31 of the 95 readable tags — Loopy Lane is 70%
Lawbot (``street_cog_spawns.json``) — so a third of all cogs were unnameable
by construction, and the classifier spent them on wrong answers instead of
abstentions. The set is now DERIVED from ``COGS`` and ``level_range`` (a
tier-t cog spans levels t..t+4, TTC streets roam 1-3, so tiers 1-3 of each
department = 12 cogs) and cannot silently drift again.

**2. Short templates were winning by free-sliding.** ``matchTemplate`` takes
the max over every offset, so a narrow template ("Yesman") got far more
chances at a lucky correlation than a wide one ("Bottom Feeder"). Every one
of the 15 wrong names was Yesman. A real tag is centred in its detection box,
so the true offset is known to within box jitter: the search is now cropped
to ``search_tolerance`` of the expected position before matching, which
removes the free lunch AND is most of the speed-up.

**3. The full-tag term was underweighted.** The old score was
``0.25 * full + 0.75 * name_band``; the name band alone is the shortest,
most confusable evidence. 0.5/0.5 measured strictly better once the search
was constrained.

Failure mode remains ABSTENTION, not misclassification: the gates
(``min_score`` / ``min_margin``) are set where the hand-labelled set shows
zero wrong names, and distant, occluded or clipped tags fall short of them
rather than being guessed.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from PIL import Image

from ttbot.perception.generate_nametags import COGS, render_nametag


# Roaming cog levels on the three Toontown Central streets
# (``street_cog_spawns.json``: level_range [1, 3] for Loopy Lane, Silly
# Street and Punchline Place). Cog INVASIONS raise a whole street to levels
# 1-8 and a Sellbot field office can push a stray Sellbot to 4; neither is
# reflected here, so under an invasion the vocabulary is too small and the
# classifier abstains rather than misnaming.
TTC_LEVEL_RANGE = (1, 3)


def cog_vocabulary(
    level_range: tuple[int, int] = TTC_LEVEL_RANGE
) -> list[tuple[str, str, int]]:
    """``(name, dept, tier)`` for every cog that can roam at these levels.

    A tier-t cog exists at levels t..t+4, so it is reachable iff that band
    intersects ``level_range``. Derived rather than hand-listed: the previous
    hand-typed set silently omitted Bloodsucker, the single most common cog
    on the streets this bot drives.
    """
    low, high = level_range
    return [
        (name, dept, tier)
        for dept, names in COGS.items()
        for tier, name in enumerate(names, start=1)
        if tier <= high and tier + 4 >= low
    ]


def cog_levels(tier: int, level_range: tuple[int, int] = TTC_LEVEL_RANGE) -> list[int]:
    """The levels a tier-t cog can actually be seen at on these streets."""
    low, high = level_range
    return [level for level in range(tier, tier + 5) if low <= level <= high]


# Kept as a module constant because ``tools/evaluate_nametag_classifier.py`` and
# older tooling import it; now derived, so it can no longer drift from COGS.
TTC_COG_NAMES = {name for name, _, _ in cog_vocabulary()}


@dataclass(frozen=True)
class NametagIdentity:
    name: str | None
    dept: str | None
    level: int | None
    score: float
    margin: float
    level_margin: float


class TTCNametagClassifier:
    """Classify a detected panel without repeating a global scale sweep.

    Parameters
    ----------
    canonical_height:
        Height every tag (detected or rendered) is scaled to before matching.
    min_score / min_margin:
        Accept gates on the winning score and its lead over the runner-up.
        Calibrated on the hand-labelled set at the point where wrong names
        reach zero; lowering them trades abstentions for errors.
    level_margin:
        The same gate for the level digit. Every wrong level on the
        hand-labelled set led its runner-up by 0.010-0.015, so 0.02 buys
        "0 wrong" for the level field too — at 22 correct levels instead of
        the 36 that 0.008 produces alongside 4 errors. Kept strict because
        the level is consumed as a gate (``CogAvoider.set_home_target``'s
        ``min_level``) where a confident wrong answer is worse than none.
    search_tolerance:
        How far, as a fraction of ``canonical_height``, a template may be
        displaced from its expected (horizontally centred, box-aligned)
        position. This is the fix for the short-template bias described in
        the module docstring — do not raise it much: at 0.40 the Yesman
        false matches come back.
    aspect_tolerance:
        Candidates whose rendered width/height differs from the detection
        box's by more than this are skipped, which is both a speed-up and a
        second guard against short templates. Never allowed to cut the field
        below ``min_candidates`` (a margin needs a runner-up, and a clipped
        or occluded box has a distorted aspect).
    scales:
        Extra scale multipliers to try around the box-derived one, best score
        winning. Costs a full pass each: ``(1.0,)`` measures 0.78 ms/detection
        and 64% recall, ``(0.85, 1.0, 1.2, 1.45)`` 6.7 ms and 68%. The
        default buys the recall that is nearly free.
    level_range:
        Levels that roam these streets; sets both the vocabulary and the
        level-digit candidates (see :func:`cog_vocabulary`).
    read_levels:
        Enable the level-digit read. Off by default — see ``_read_level``.
    """

    def __init__(
        self,
        canonical_height: int = 48,
        min_score: float = 0.44,
        min_margin: float = 0.03,
        min_level_height: int = 30,
        level_margin: float = 0.02,
        read_levels: bool = False,
        *,
        search_tolerance: float = 0.25,
        aspect_tolerance: float = 0.35,
        min_candidates: int = 3,
        scales: tuple[float, ...] = (1.0,),
        level_range: tuple[int, int] = TTC_LEVEL_RANGE,
    ) -> None:
        self.height = canonical_height
        self.min_score = min_score
        self.min_margin = min_margin
        self.min_level_height = min_level_height
        self.level_margin = level_margin
        self.read_levels = read_levels
        self.search_tolerance = search_tolerance
        self.aspect_tolerance = aspect_tolerance
        self.min_candidates = max(2, min_candidates)
        self.scales = tuple(scales) or (1.0,)
        self.level_range = level_range
        self.cogs = cog_vocabulary(level_range)
        self.templates: dict[tuple[str, int], np.ndarray] = {}
        self.scaled_templates: dict[tuple[str, str, int, int], np.ndarray] = {}
        # Rendered aspect ratio per cog, for the prefilter. Taken from the
        # mid-band template; the panel's width is set by its longest line
        # (the name), so it barely moves with level.
        self.aspects: dict[str, float] = {}
        for name, dept, tier in self.cogs:
            for level in range(tier, tier + 5):
                self.templates[(name, level)] = self._template(
                    name, dept, level, canonical_height
                )
            reference = self.templates[(name, tier + 2)]
            self.aspects[name] = reference.shape[1] / reference.shape[0]

    @staticmethod
    def _template(name: str, dept: str, level: int, height: int) -> np.ndarray:
        tag = render_nametag(name, dept, level)
        width = max(1, round(tag.width * height / tag.height))
        tag = tag.resize((width, height), Image.Resampling.LANCZOS)
        flat = Image.alpha_composite(
            Image.new("RGBA", tag.size, (255, 255, 255, 255)), tag
        ).convert("L")
        return np.asarray(flat)

    @staticmethod
    def _max_match(image: np.ndarray, template: np.ndarray) -> float:
        if (
            template.shape[0] > image.shape[0]
            or template.shape[1] > image.shape[1]
        ):
            return -1.0
        return float(cv.matchTemplate(image, template, cv.TM_CCOEFF_NORMED).max())

    def _windowed_match(
        self, image: np.ndarray, template: np.ndarray, tolerance: float, top: float
    ) -> float:
        """Best correlation with the template near its EXPECTED position.

        The tag is centred in its detection box and starts ``top`` pixels down
        the padded ROI, so only offsets within ``tolerance`` of that need
        searching. Cropping the search region before ``matchTemplate`` (rather
        than masking its output) is what makes this cheaper than the
        unconstrained match it replaces, not just more accurate.
        """
        t_h, t_w = template.shape[:2]
        i_h, i_w = image.shape[:2]
        if t_h > i_h or t_w > i_w:
            return -1.0
        centered = (i_w - t_w) / 2.0
        x0 = max(0, int(round(centered - tolerance)))
        y0 = max(0, int(round(top - tolerance)))
        x1 = min(i_w, int(round(centered + tolerance)) + t_w)
        y1 = min(i_h, int(round(top + tolerance)) + t_h)
        window = image[y0:y1, x0:x1]
        if window.shape[0] < t_h or window.shape[1] < t_w:
            return -1.0
        return float(cv.matchTemplate(window, template, cv.TM_CCOEFF_NORMED).max())

    def _candidates(self, box_aspect: float) -> list[tuple[str, str, int]]:
        """Cogs whose rendered shape is compatible with this detection box.

        A clipped or occluded box has a distorted aspect, so the filter is
        never allowed to starve the field: at least ``min_candidates`` (the
        nearest by aspect) always survive, both so a runner-up margin exists
        and so an odd box degrades to "less pruning", not "wrong answer".
        """
        if self.aspect_tolerance is None:
            return self.cogs
        near = [
            cog
            for cog in self.cogs
            if abs(self.aspects[cog[0]] - box_aspect) <= self.aspect_tolerance
        ]
        if len(near) >= self.min_candidates:
            return near
        ordered = sorted(
            self.cogs, key=lambda cog: abs(self.aspects[cog[0]] - box_aspect)
        )
        return ordered[: self.min_candidates]

    def _rank(
        self,
        roi: np.ndarray,
        scale: float,
        top: float,
        candidates: list[tuple[str, str, int]],
    ) -> list[tuple[float, str, str, int]]:
        """Score every candidate against the ROI resized by ``scale``."""
        resized = cv.resize(
            roi,
            (max(1, round(roi.shape[1] * scale)), max(1, round(roi.shape[0] * scale))),
            interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_CUBIC,
        )
        tolerance = self.search_tolerance * self.height
        tag_top = top * scale
        name_band_h = max(8, round(self.height * 0.36))
        ranked: list[tuple[float, str, str, int]] = []
        for name, dept, tier in candidates:
            template = self.templates[(name, tier + 2)]
            full_score = self._windowed_match(resized, template, tolerance, tag_top)
            band_score = self._windowed_match(
                resized, template[:name_band_h, :], tolerance, tag_top
            )
            ranked.append((0.5 * full_score + 0.5 * band_score, name, dept, tier))
        ranked.sort(reverse=True)
        return ranked

    def classify(
        self, frame: np.ndarray, box: tuple[float, float, float, float]
    ) -> NametagIdentity:
        """Classify one xyxy detection from a BGR or grayscale frame."""
        frame_h, frame_w = frame.shape[:2]
        x0, y0, x1, y1 = box
        x0 = max(0, min(frame_w - 1, round(x0)))
        y0 = max(0, min(frame_h - 1, round(y0)))
        x1 = max(x0 + 1, min(frame_w, round(x1)))
        y1 = max(y0 + 1, min(frame_h, round(y1)))
        box_h = y1 - y0
        box_w = x1 - x0
        pad = max(4, round(box_h * 0.25))
        rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
        rx1, ry1 = min(frame_w, x1 + pad), min(frame_h, y1 + pad)

        roi = frame[ry0:ry1, rx0:rx1]
        if roi.ndim == 3:
            roi = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
        # Where the tag itself starts inside the padded ROI: the anchor the
        # windowed match searches around (clamped near a frame edge, hence
        # measured rather than assumed to be ``pad``).
        top = y0 - ry0
        candidates = self._candidates(box_w / max(1, box_h))

        base_scale = self.height / box_h
        ranked: list[tuple[float, str, str, int]] = []
        for multiplier in self.scales:
            attempt = self._rank(roi, base_scale * multiplier, top, candidates)
            if len(attempt) >= 2 and (not ranked or attempt[0][0] > ranked[0][0]):
                ranked = attempt
        if len(ranked) < 2:
            return NametagIdentity(None, None, None, 0.0, 0.0, 0.0)

        score, name, dept, tier = ranked[0]
        margin = score - ranked[1][0]
        if score < self.min_score or margin < self.min_margin:
            return NametagIdentity(None, None, None, score, margin, 0.0)

        if self.read_levels:
            level, level_margin = self._read_level(
                frame, name, dept, tier, (x0, y0, x1, y1)
            )
        else:
            level, level_margin = None, 0.0
        return NametagIdentity(name, dept, level, score, margin, level_margin)

    def _scaled_template(
        self, name: str, dept: str, level: int, height: int
    ) -> np.ndarray:
        key = (name, dept, level, height)
        if key not in self.scaled_templates:
            self.scaled_templates[key] = self._template(name, dept, level, height)
        return self.scaled_templates[key]

    def _read_level(
        self,
        frame: np.ndarray,
        name: str,
        dept: str,
        tier: int,
        box: tuple[int, int, int, int],
    ) -> tuple[int | None, float]:
        """Read the level digit, given the already-decided cog name.

        Knowing the name pins the tier, and a tier-t cog only exists at levels
        t..t+4, so ``level_range`` usually leaves fewer than five candidates —
        and for a tier-3 cog on a TTC street exactly one, which is then an
        inference from the spawn table rather than a pixel read (reported with
        an infinite margin to say so). That matters because the digit itself
        is the weakest signal on the tag: it is one glyph in a band the five
        templates otherwise share, and its winner-vs-runner-up margin sits an
        order of magnitude below the name's (NAMETAG_YOLO.md). Pixels only
        ever have to break a 2- or 3-way tie here, never a 5-way one.
        """
        levels = cog_levels(tier, self.level_range)
        if not levels:
            return None, 0.0
        if len(levels) == 1:
            return levels[0], float("inf")

        x0, y0, x1, y1 = box
        height = y1 - y0
        if height < self.min_level_height:
            return None, 0.0

        if frame.ndim == 3:
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        else:
            gray = frame
        frame_h, frame_w = gray.shape
        band_h = max(8, round(height * 0.36))
        band_roi = gray[
            max(0, y1 - band_h - 4) : min(frame_h, y1 + 4),
            max(0, x0 - 4) : min(frame_w, x1 + 4),
        ]

        scores: list[tuple[float, int]] = []
        for level in levels:
            strip = self._scaled_template(name, dept, level, height)[-band_h:, :]
            scores.append((self._max_match(band_roi, strip), level))
        scores.sort(reverse=True)
        margin = scores[0][0] - scores[1][0]
        if scores[0][0] < 0 or margin < self.level_margin:
            return None, margin
        return scores[0][1], margin
