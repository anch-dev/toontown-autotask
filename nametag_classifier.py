"""Fast template classification for YOLO-detected TTC nametag crops."""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from PIL import Image

from generate_nametags import COGS, render_nametag


TTC_COG_NAMES = {
    "Cold Caller",
    "Telemarketer",
    "Short Change",
    "Penny Pincher",
    "Tightwad",
    "Bottom Feeder",
    "Double Talker",
    "Flunky",
    "Pencil Pusher",
    "Yesman",
}


@dataclass(frozen=True)
class NametagIdentity:
    name: str | None
    dept: str | None
    level: int | None
    score: float
    margin: float
    level_margin: float


class TTCNametagClassifier:
    """Classify a detected panel without repeating a global scale sweep."""

    def __init__(
        self,
        canonical_height: int = 48,
        min_score: float = 0.52,
        min_margin: float = 0.04,
        min_level_height: int = 30,
        level_margin: float = 0.008,
        read_levels: bool = False,
    ) -> None:
        self.height = canonical_height
        self.min_score = min_score
        self.min_margin = min_margin
        self.min_level_height = min_level_height
        self.level_margin = level_margin
        self.read_levels = read_levels
        self.cogs = [
            (name, dept, tier)
            for dept, names in COGS.items()
            for tier, name in enumerate(names, start=1)
            if name in TTC_COG_NAMES
        ]
        self.templates: dict[tuple[str, int], np.ndarray] = {}
        self.scaled_templates: dict[tuple[str, str, int, int], np.ndarray] = {}
        for name, dept, tier in self.cogs:
            for level in range(tier, tier + 5):
                self.templates[(name, level)] = self._template(
                    name, dept, level, canonical_height
                )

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

    def classify(self, frame: np.ndarray, box: tuple[float, float, float, float]) -> NametagIdentity:
        """Classify one xyxy detection from a BGR or grayscale frame."""
        frame_h, frame_w = frame.shape[:2]
        x0, y0, x1, y1 = box
        x0 = max(0, min(frame_w - 1, round(x0)))
        y0 = max(0, min(frame_h - 1, round(y0)))
        x1 = max(x0 + 1, min(frame_w, round(x1)))
        y1 = max(y0 + 1, min(frame_h, round(y1)))
        box_h = y1 - y0
        pad = max(4, round(box_h * 0.25))
        rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
        rx1, ry1 = min(frame_w, x1 + pad), min(frame_h, y1 + pad)

        roi = frame[ry0:ry1, rx0:rx1]
        if roi.ndim == 3:
            roi = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
        scale = self.height / box_h
        roi = cv.resize(
            roi,
            (max(1, round(roi.shape[1] * scale)), max(1, round(roi.shape[0] * scale))),
            interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_CUBIC,
        )

        ranked: list[tuple[float, str, str, int]] = []
        name_band_h = max(8, round(self.height * 0.36))
        for name, dept, tier in self.cogs:
            template = self.templates[(name, tier + 2)]
            full_score = self._max_match(roi, template)
            band_score = self._max_match(roi, template[:name_band_h, :])
            score = 0.25 * full_score + 0.75 * band_score
            ranked.append((score, name, dept, tier))
        ranked.sort(reverse=True)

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
        for level in range(tier, tier + 5):
            strip = self._scaled_template(name, dept, level, height)[-band_h:, :]
            scores.append((self._max_match(band_roi, strip), level))
        scores.sort(reverse=True)
        margin = scores[0][0] - scores[1][0]
        if scores[0][0] < 0 or margin < self.level_margin:
            return None, margin
        return scores[0][1], margin
