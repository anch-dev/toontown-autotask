"""Find the F1 coordinate bubble in a frame, every tick, wherever it is.

**THE PANEL IS NOT A HUD ELEMENT.**  It is a thought bubble billboarded over
the toon's head, so it moves with the camera and it SCALES with it: the
calibrated ROI in ``filters.json`` is one 126 x 97 rectangle measured on one
camera angle, and everything outside that angle is a run that reports the
coordinates lost with the numbers plainly legible on screen.

:func:`~ttbot.perception.coordinate_detector.find_panel_candidates` already
answers "where else might it be", and ``CoordinateReader`` already asks -- but
only as a RESCUE: ten consecutive unreadable ticks buy one search a second,
and what the search adopts is another FIXED rectangle, which the next camera
movement invalidates.  Measured over ``recordings/20260808-000732-flight``
(the first ``--no-tab`` visit tour, where the camera sits close and the bubble
renders two to three times its calibrated size), the run relocated 14 times
and still spent **52.5%** of its ticks with fewer than three rows parsed, in
blind streaks up to 625 ticks.

So this module does the same job the other way round: the bubble is TRACKED,
cheaply, every tick.  Three things make that affordable and safe.

**The scan is strided, and the refit is local.**  A full search thresholds
every pixel of an 800x600 frame and closes it with a 5x5 kernel -- 4.6 ms,
which is half the tick budget.  Taking every second row and column is a free
numpy view and costs a quarter of that, and once the bubble is FOUND the next
frame only has to re-measure it in a window around where it was, which is a
tenth again.  A full scan then happens on the tick the panel appears, and
after that only when tracking loses it.

**A blob is not a verdict.**  This module shortlists white paper and ranks it;
it never decides that a box IS the panel.  That question is answered by
pointing the reader at the box and seeing whether rows of ``int.ddd`` come
out, which is the trick the codebase already relies on in both directions
(``indoor_ui.detect_dialogue`` rejects the coordinate bubble the same way).
Speech balloons, nametags, book pages and the gag shop's paper all look like
this and none of them produces those rows.

**A CLIPPED BUBBLE IS OFFERED, WHICH THE OLD SHORTLIST REFUSED.**  Its
docstring is right about the danger -- rows are keyed top-down, so a row lost
off the top of the frame is not abstained but DELETED, and every row below it
moves up a key (FM-59) -- but that is now the reader's own
``verify_row_keys``, which keys the rows off the ``(`` and ``)`` the panel
draws round x and z instead of off their position.  Refusing the box costs the
whole panel; offering it costs nothing, because a reader that cannot key the
rows drops their values.  Callers that do not have that rule (the ``shipped``
profile) pass ``allow_clipped=False`` and get the old behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np


# The paper is the brightest thing in the frame that is not a specular
# highlight, and this level is inherited from `find_panel_candidates`, where
# it has been correct for every bubble on disk.
WHITE_LEVEL = 205

# A bubble smaller than this is FM-70's "too small to read" -- kept, because
# the reader is what decides, and its geometry is scale-relative now.  Well
# under a nametag's ~115 px width so nothing is ruled out by size that the
# reader could have read.
MIN_SIDE = 34

# Paper covering more than this much of the frame is a loading screen, a book
# page or a white-out, not a bubble.
MAX_AREA_FRAC = 0.55

# Every second row and column: the mask is a quarter the work and the bubble
# is hundreds of pixels across, so nothing that matters is lost.  The box that
# comes out is refined at full resolution.
STRIDE = 2

# How far outside the last known box the local refit looks, as a fraction of
# that box.  The bubble moves with the camera; over the recordings a tick
# moves it by a few pixels and a fast turn by a few tens.
TRACK_MARGIN = 0.35

# **A REMEASUREMENT IS NOT A MOVEMENT.**  The box is the bounding box of an
# anti-aliased, JPEG-blurred sheet of paper thresholded at one level, so its
# edges breathe by a pixel or two from frame to frame with nothing in the world
# having moved: measured over the four `--no-tab` recordings, half of all
# consecutive tracked pairs move an edge and the median move is 1 px.  That
# costs more than it looks, because the ROI's edges are what `_components`
# calls border ink and what `Geometry` measures the panel's scale from -- so a
# one-pixel breath can change which glyphs exist and what size the reader
# thinks they are, which is a row appearing and disappearing on a toon that is
# standing still.  Below this, the previously held box is returned UNCHANGED,
# so the crop is bit-identical and so is the read.
#
# Against the HELD box rather than against the last measurement, which is what
# makes it drift-free: a bubble creeping a pixel a tick is ignored until it has
# crept `STICKY_PX`, and then the new measurement is taken whole.
STICKY_PX = 3


@dataclass(frozen=True)
class PanelCandidate:
    """One shortlisted piece of white paper."""

    box: tuple[int, int, int, int]
    area: int
    clipped: bool          # touches a frame edge, so rows may be missing

    @property
    def width(self) -> int:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> int:
        return self.box[3] - self.box[1]


def _white(image: np.ndarray, level: int) -> np.ndarray:
    """The paper mask, as 0/1.

    ``cv.inRange`` rather than ``np.all(image >= level, axis=2)``: the two
    compute the same mask and the numpy form costs about three times as much,
    which on a per-tick locator is the difference between measuring the bubble
    and not being able to afford to.  It also wants a contiguous array, which
    a strided view is not -- hence the copy at the one call site that strides.
    """
    if image.ndim == 3:
        return cv.inRange(image, (level, level, level), (255, 255, 255)) // 255
    return cv.inRange(image, level, 255) // 255


def _boxes(mask: np.ndarray, kernel: int) -> list[tuple[int, int, int, int, int]]:
    """(x, y, w, h, area) of every blob, text holes closed."""
    if kernel > 1:
        mask = cv.morphologyEx(
            mask, cv.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8)
        )
    count, _, stats, _ = cv.connectedComponentsWithStats(mask, 8)
    return [tuple(int(v) for v in stats[index][:5]) for index in range(1, count)]


class PanelLocator:
    """Track the coordinate bubble's paper across frames."""

    def __init__(
        self,
        *,
        white_level: int = WHITE_LEVEL,
        min_side: int = MIN_SIDE,
        max_area_frac: float = MAX_AREA_FRAC,
        stride: int = STRIDE,
        allow_clipped: bool = True,
        sticky_px: int = STICKY_PX,
    ) -> None:
        self.white_level = white_level
        self.min_side = min_side
        self.max_area_frac = max_area_frac
        self.stride = max(1, stride)
        self.allow_clipped = allow_clipped
        self.sticky_px = max(0, sticky_px)
        # Reporting only: how the last frame's box was arrived at.
        self.last_source: str = "none"

    # -- the full search ----------------------------------------------------
    def scan(self, frame: np.ndarray, *, limit: int = 4) -> list[PanelCandidate]:
        """Every plausible sheet of paper in the frame, biggest first."""
        if frame is None or frame.size == 0:
            return []
        height, width = frame.shape[:2]
        step = self.stride
        mask = _white(np.ascontiguousarray(frame[::step, ::step]), self.white_level)
        out: list[PanelCandidate] = []
        for x, y, w, h, area in _boxes(mask, kernel=max(1, 5 // step)):
            if w * step < self.min_side or h * step < self.min_side:
                continue
            if area * step * step > width * height * self.max_area_frac:
                continue
            box = self._refine(
                frame,
                (
                    max(0, x * step - step),
                    max(0, y * step - step),
                    min(width, (x + w) * step + step),
                    min(height, (y + h) * step + step),
                ),
            )
            if box is None:
                continue
            candidate = self._as_candidate(box, area * step * step, width, height)
            if candidate is not None:
                out.append(candidate)
        out.sort(key=lambda item: -item.area)
        return out[:limit]

    # -- the cheap per-tick path -------------------------------------------
    def track(
        self, frame: np.ndarray, previous: tuple[int, int, int, int] | None
    ) -> PanelCandidate | None:
        """Re-measure the bubble around where it was on the last frame.

        ``None`` means the window no longer holds anything bubble-shaped, and
        the caller should :meth:`scan`.  Deliberately conservative: the paper
        must still be the dominant blob in its own neighbourhood, so a bubble
        that vanished (a loading screen, a battle camera) is reported gone on
        the tick it goes rather than tracking whatever white thing is nearest.
        """
        if frame is None or frame.size == 0 or previous is None:
            return None
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = previous
        margin_x = max(8, int((x2 - x1) * TRACK_MARGIN))
        margin_y = max(8, int((y2 - y1) * TRACK_MARGIN))
        wx1, wy1 = max(0, x1 - margin_x), max(0, y1 - margin_y)
        wx2, wy2 = min(width, x2 + margin_x), min(height, y2 + margin_y)
        window = frame[wy1:wy2, wx1:wx2]
        if window.size == 0:
            return None
        # Strided here too: this runs on EVERY tick, and the bubble is
        # hundreds of pixels across, so half the rows and columns locate it
        # just as well for a quarter of the work.  The box that comes out is
        # then re-measured at full resolution, because the ROI's edges decide
        # which ink `_components` throws away as border.
        step = self.stride
        blobs = _boxes(
            _white(np.ascontiguousarray(window[::step, ::step]), self.white_level),
            kernel=max(1, 5 // step),
        )
        if not blobs:
            return None
        x, y, w, h, area = max(blobs, key=lambda item: item[4])
        if w * step < self.min_side or h * step < self.min_side:
            return None
        refined = self._refine(
            frame,
            (
                max(0, wx1 + x * step - step),
                max(0, wy1 + y * step - step),
                min(width, wx1 + (x + w) * step + step),
                min(height, wy1 + (y + h) * step + step),
            ),
        )
        if refined is None:
            return None
        box = refined
        area *= step * step
        # Pressed against the window it was measured in: the bubble has grown
        # or moved further than the margin allows, so the box is a crop of it
        # rather than a measurement.  Let the caller scan instead of steering
        # by half a panel.
        touches = (
            (box[0] <= wx1 and wx1 > 0)
            or (box[1] <= wy1 and wy1 > 0)
            or (box[2] >= wx2 and wx2 < width)
            or (box[3] >= wy2 and wy2 < height)
        )
        if touches:
            return None
        if max(abs(a - b) for a, b in zip(box, previous)) <= self.sticky_px:
            # Same paper, re-measured: hand back the box the caller already
            # has, so the crop -- and therefore the read -- is unchanged.
            box = previous
        return self._as_candidate(box, area, width, height)

    # -- shared -------------------------------------------------------------
    def _refine(
        self, frame: np.ndarray, coarse: tuple[int, int, int, int]
    ) -> tuple[int, int, int, int] | None:
        """Full-resolution bbox of the paper inside a strided box."""
        x1, y1, x2, y2 = coarse
        window = frame[y1:y2, x1:x2]
        if window.size == 0:
            return None
        blobs = _boxes(_white(window, self.white_level), kernel=5)
        if not blobs:
            return None
        x, y, w, h, _ = max(blobs, key=lambda item: item[4])
        return (x1 + x, y1 + y, x1 + x + w, y1 + y + h)

    def _as_candidate(
        self,
        box: tuple[int, int, int, int],
        area: int,
        width: int,
        height: int,
    ) -> PanelCandidate | None:
        x1, y1, x2, y2 = box
        if x2 - x1 < self.min_side or y2 - y1 < self.min_side:
            return None
        clipped = x1 <= 0 or y1 <= 0 or x2 >= width or y2 >= height
        if clipped and not self.allow_clipped:
            # The old shortlist's rule, kept for readers with no
            # `verify_row_keys` -- see the module docstring.
            if y1 <= 0:
                return None
        return PanelCandidate(box, int(area), clipped)
