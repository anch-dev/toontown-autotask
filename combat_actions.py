"""Clickable-region map + click layer for the Toontown battle UI.

All coordinates are stored as FRACTIONS -- either of the red gag-panel bbox
(gag cells, FIRE/PASS/RUN/SOS) or of the frame -- calibrated from
``reference_ui/combat/accurate_screenshot_all_gags_buttons.png`` (800x600,
pixel-accurate).  Other window sizes scale automatically; when the vision
module has detected the actual panel bbox, pass it in for exact placement.

The click layer is a thin pyautogui wrapper with a ``dry_run`` mode that
logs instead of clicking, so everything above it can be exercised without
the game.

UNVERIFIED / TODO -- target selection:
    After picking a single-target gag, TTR shows a cog-choice step.  There
    is NO reference screenshot of that UI state yet.  ``click_cog_target``
    is built on the ASSUMPTION that clicking the cog's status plate (or the
    cog underneath it) selects it; the exact clickable region needs a
    capture before live use.  See COMBAT.md TODO list.
"""

from __future__ import annotations

import time

from combat_vision import (
    _ACC_PANEL, _ACC_W, _ACC_H,
    GRID_X0, GRID_Y0, GRID_DX, GRID_DY, CELL_W, CELL_H,
    BTN_FIRE, BTN_PASS, BTN_RUN, BTN_SOS,
    NUM_TRACKS, NUM_SLOTS, TRACKS,
)

# Where the panel assembly sits when the window is the calibrated 800x600
# layout, as fractions of the frame; used when no detected bbox is given.
EXPECTED_PANEL_FRAC = (_ACC_PANEL[0] / _ACC_W, _ACC_PANEL[1] / _ACC_H,
                       _ACC_PANEL[2] / _ACC_W, _ACC_PANEL[3] / _ACC_H)

BUTTON_FRACS = {
    "fire": BTN_FIRE,
    "pass": BTN_PASS,
    "run": BTN_RUN,
    "sos": BTN_SOS,
}


class CombatActions:
    """Maps battle-UI elements to click points and performs the clicks.

    ``frame_size``: capture client-area size in pixels.
    ``offset``: screen position of the client area's top-left corner
    (``DXCamCapture.offset_x/offset_y``), so click points can be issued in
    screen coordinates.
    ``panel_bbox``: the red panel bbox in frame pixels as detected by
    ``combat_vision.find_panel``; falls back to the calibrated expected
    position scaled to ``frame_size``.
    """

    def __init__(self, *, frame_size=(800, 600), offset=(0, 0),
                 panel_bbox=None, dry_run: bool = False,
                 click_delay: float = 0.15,
                 log=print) -> None:
        self.frame_size = frame_size
        self.offset = offset
        self.dry_run = dry_run
        self.click_delay = click_delay
        self.log = log
        if panel_bbox is None:
            fw, fh = frame_size
            fx, fy, fpw, fph = EXPECTED_PANEL_FRAC
            panel_bbox = (round(fx * fw), round(fy * fh),
                          round(fpw * fw), round(fph * fh))
        self.panel_bbox = panel_bbox

    @classmethod
    def from_capture(cls, capture, **kwargs) -> "CombatActions":
        return cls(frame_size=(capture.w, capture.h),
                   offset=(capture.offset_x, capture.offset_y), **kwargs)

    def set_panel_bbox(self, panel_bbox) -> None:
        """Adopt the panel bbox the vision module actually detected."""
        if panel_bbox is not None:
            self.panel_bbox = panel_bbox

    # -- geometry ----------------------------------------------------------

    def _panel_point(self, fx: float, fy: float) -> tuple[int, int]:
        px, py, pw, ph = self.panel_bbox
        return round(px + fx * pw), round(py + fy * ph)

    def gag_cell_point(self, track_index: int, slot_index: int) -> tuple[int, int]:
        """Center of gag cell (track row, slot column), frame pixels."""
        if not 0 <= track_index < NUM_TRACKS:
            raise ValueError(f"track_index {track_index} out of range")
        if not 0 <= slot_index < NUM_SLOTS:
            raise ValueError(f"slot_index {slot_index} out of range")
        return self._panel_point(
            GRID_X0 + GRID_DX * slot_index + CELL_W / 2,
            GRID_Y0 + GRID_DY * track_index + CELL_H / 2)

    def button_point(self, name: str) -> tuple[int, int]:
        fx, fy, fw, fh = BUTTON_FRACS[name]
        return self._panel_point(fx + fw / 2, fy + fh / 2)

    def cog_plate_point(self, plate_bbox) -> tuple[int, int]:
        """Center of a cog status plate (frame pixels).

        UNVERIFIED: assumed click region for target selection; the
        target-choice UI has not been captured yet.
        """
        x, y, w, h = plate_bbox
        return round(x + w / 2), round(y + h / 2)

    # -- clicking ----------------------------------------------------------

    def _click(self, point: tuple[int, int], label: str) -> None:
        sx, sy = point[0] + self.offset[0], point[1] + self.offset[1]
        if self.dry_run:
            self.log(f"[dry-run] click {label} at frame={point} screen=({sx},{sy})")
            return
        import pyautogui                     # deferred: game-only dependency
        self.log(f"click {label} at screen=({sx},{sy})")
        pyautogui.click(sx, sy)
        if self.click_delay > 0:
            time.sleep(self.click_delay)

    def click_gag(self, track_index: int, slot_index: int) -> None:
        self._click(self.gag_cell_point(track_index, slot_index),
                    f"gag {TRACKS[track_index]}[{slot_index}]")

    def click_fire(self) -> None:
        self._click(self.button_point("fire"), "FIRE")

    def click_pass(self) -> None:
        self._click(self.button_point("pass"), "PASS")

    def click_run(self) -> None:
        self._click(self.button_point("run"), "RUN")

    def click_sos(self) -> None:
        self._click(self.button_point("sos"), "SOS")

    def click_cog_target(self, cog_index: int, plate_bbox=None) -> None:
        """Select a cog in the target-choice step.

        TODO / UNVERIFIED: the post-gag target-selection UI has never been
        captured.  This ASSUMES clicking the cog's status plate selects it.
        Until a screenshot of that state exists, treat this as a stub:
        it logs loudly and clicks the plate center (or, without a bbox,
        an evenly-spaced upper-screen position for ``cog_index``).
        """
        self.log("WARNING: click_cog_target is UNVERIFIED -- the "
                 "target-selection UI has no reference capture yet")
        if plate_bbox is not None:
            self._click(self.cog_plate_point(plate_bbox),
                        f"cog target {cog_index} (plate, UNVERIFIED)")
            return
        # Fallback: assume 1-4 cogs evenly arranged around the screen
        # center-top, mirroring the plate layout in the reference images.
        fw, fh = self.frame_size
        x = round(fw * (0.5 + 0.18 * (cog_index - 1.5)))
        y = round(fh * 0.25)
        self._click((x, y), f"cog target {cog_index} (guessed, UNVERIFIED)")
