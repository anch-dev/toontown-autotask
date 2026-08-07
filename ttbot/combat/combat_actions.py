"""Clickable-region map + click layer for the Toontown battle UI.

All coordinates are stored as FRACTIONS -- either of the red gag-panel bbox
(gag cells, PASS/RUN) or of the frame (run-confirmation dialog, cog-info
panel close X) -- calibrated from the TTR captures in
``reference_ui/combat/`` (``ttr_screenshot_accurate.png``,
``run_back_to_pg_are_you_sure.png``, ``cog_info_panel.png``; all 800x600,
user-confirmed).  Other window sizes scale automatically; when the vision
module has detected the actual panel bbox, pass it in for exact placement.

The click layer is a thin pyautogui wrapper with a ``dry_run`` mode that
logs instead of clicking, so everything above it can be exercised without
the game.

TTR's gag menu has only PASS (circle-slash) and RUN (paw); there is no FIRE
or SOS button (gags fire on click).  Two auxiliary flows:

* Run-away: ``click_run`` -> the confirmation dialog appears -> ``click_run_ok``
  (the controller verifies the dialog with ``combat_vision.detect_run_confirmation``
  between the two clicks; ``run_away`` wires this together).
* Cog identity (OPTIONAL): ``click_cog_face`` opens the top-right info panel,
  ``click_info_close`` closes it -- since TTR hides the overworld nametag in
  battle, this click-face -> read-panel flow is the identity-confirmation path.

Target selection (battle UI v2, calibrated 2026-08-06 from
``reference_ui/combat/2_cogs/``): after picking a single-target gag with 2+
cogs, TTR replaces the gag panel with a "WHICH COG?" panel carrying one orange
button per cog.  ``click_target_button`` clicks the button
``combat_vision.detect_target_selection`` actually found, so nothing here is
guessed -- and it is a click on a DETECTED point rather than a stored fraction
because the button row is laid out per battle (two buttons sit where three
would not).  ``click_cog_target`` is the old, still-unverified plate-clicking
stub and is only reached when no target panel was detected.
"""

from __future__ import annotations

import time

from ttbot.input import backends as input_backends
from ttbot.combat.combat_vision import (
    _ACC_PANEL, _ACC_W, _ACC_H,
    GRID_X0, GRID_Y0, GRID_DX, GRID_DY, CELL_W, CELL_H,
    BTN_PASS, BTN_RUN,
    NUM_TRACKS, NUM_SLOTS, TRACKS,
)

# Where the panel assembly sits when the window is the calibrated 800x600
# layout, as fractions of the frame; used when no detected bbox is given.
EXPECTED_PANEL_FRAC = (_ACC_PANEL[0] / _ACC_W, _ACC_PANEL[1] / _ACC_H,
                       _ACC_PANEL[2] / _ACC_W, _ACC_PANEL[3] / _ACC_H)

BUTTON_FRACS = {
    "pass": BTN_PASS,
    "run": BTN_RUN,
}

# Run-confirmation dialog buttons, as fractions of the frame (the dialog is
# centered, so fixed fractions are exact): OK (366,372) and Cancel (432,373)
# on the 800x600 capture.
RUN_OK_FRAC = (366.0 / _ACC_W, 372.0 / _ACC_H)
RUN_CANCEL_FRAC = (432.0 / _ACC_W, 373.0 / _ACC_H)
# Cog-info-panel close X (bottom-right corner), frame fractions (789,240).
INFO_CLOSE_FRAC = (789.0 / _ACC_W, 240.0 / _ACC_H)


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

    def _frame_point(self, frac: tuple[float, float]) -> tuple[int, int]:
        fw, fh = self.frame_size
        return round(frac[0] * fw), round(frac[1] * fh)

    def cog_plate_point(self, plate_bbox) -> tuple[int, int]:
        """Center of a cog status plate (frame pixels)."""
        x, y, w, h = plate_bbox
        return round(x + w / 2), round(y + h / 2)

    # -- clicking ----------------------------------------------------------

    def _click(self, point: tuple[int, int], label: str) -> None:
        sx, sy = point[0] + self.offset[0], point[1] + self.offset[1]
        if self.dry_run:
            self.log(f"[dry-run] click {label} at frame={point} screen=({sx},{sy})")
            return
        self.log(f"click {label} at screen=({sx},{sy})")
        # A refused click is treated as a click that did not land, which every
        # caller here already retries. Only the pyautogui backend can refuse
        # (its screen-corner fail-safe, which ended a live run on 2026-08-05
        # because the game window sat flush against the screen's top-left, so
        # the game's OWN corner is a fail-safe point); the posted backend has
        # no such abort channel.
        if not input_backends.current().click(sx, sy):
            self.log(f"click {label} REFUSED - the pointer is in a screen corner")
        if self.click_delay > 0:
            time.sleep(self.click_delay)

    def click_gag(self, track_index: int, slot_index: int) -> None:
        self._click(self.gag_cell_point(track_index, slot_index),
                    f"gag {TRACKS[track_index]}[{slot_index}]")

    def click_pass(self) -> None:
        self._click(self.button_point("pass"), "PASS")

    def click_run(self) -> None:
        """Click the RUN (paw) button -- opens the run-confirmation dialog."""
        self._click(self.button_point("run"), "RUN")

    # -- run-away flow -----------------------------------------------------

    def click_run_ok(self) -> None:
        """Confirm 'Run all the way back to the playground?' -> OK."""
        self._click(self._frame_point(RUN_OK_FRAC), "RUN-confirm OK")

    def click_run_cancel(self) -> None:
        self._click(self._frame_point(RUN_CANCEL_FRAC), "RUN-confirm Cancel")

    def run_away(self, *, detect=None, grab=None, retries: int = 4,
                 poll_delay: float = 0.25) -> bool:
        """Click RUN, wait for the confirmation dialog, then click OK.

        ``detect``: ``frame -> combat_vision.RunConfirmation`` (verifies the
        dialog appeared).  ``grab``: ``() -> frame`` (fresh capture).  When
        both are given the OK click waits for the dialog; otherwise it clicks
        OK optimistically after a short delay.  Returns True if the dialog was
        confirmed (or verification was skipped).
        """
        self.click_run()
        confirmed = detect is None or grab is None
        if not confirmed:
            for _ in range(retries):
                if not self.dry_run and poll_delay > 0:
                    time.sleep(poll_delay)
                conf = detect(grab())
                if getattr(conf, "present", False):
                    confirmed = True
                    break
            if not confirmed:
                self.log("run_away: confirmation dialog not detected")
                return False
        self.click_run_ok()
        return True

    # -- cog identity panel (OPTIONAL) -------------------------------------

    def click_cog_face(self, cog_or_bbox) -> None:
        """Open the top-right cog-info panel by clicking a cog's face/plate.

        Accepts a ``CogState`` (uses its ``plate_bbox``) or a raw
        (x, y, w, h) plate bbox.  Optional identity-confirmation path.
        """
        plate = getattr(cog_or_bbox, "plate_bbox", cog_or_bbox)
        if plate is None:
            raise ValueError("no plate_bbox to click")
        self._click(self.cog_plate_point(plate), "cog face (open info panel)")

    def click_info_close(self, close_point=None) -> None:
        """Close the cog-info panel via its red X.

        ``close_point``: the ``CogInfoPanel.close_button`` (frame pixels) when
        known; falls back to the calibrated bottom-right fraction.
        """
        point = close_point or self._frame_point(INFO_CLOSE_FRAC)
        self._click(tuple(point), "info panel close X")

    # -- target selection (battle UI v2) -----------------------------------

    def click_target_button(self, selection, cog_index: int) -> bool:
        """Pick cog ``cog_index`` on the "WHICH COG?" panel.

        ``selection`` is a ``combat_vision.TargetSelection``.  Its buttons are
        sorted left to right, the same order ``read_cogs`` returns the roster
        in, so the roster index IS the button index.  Returns False when the
        panel has no button at that index -- which is a real case rather than a
        bug: a cog that died since the gag was chosen takes its button with it,
        and clicking a neighbour's instead would aim the gag at the wrong cog.
        The caller re-chooses.
        """
        point = selection.point_for(cog_index) if selection is not None else None
        if point is None:
            count = getattr(selection, "count", 0)
            self.log(f"combat: no target button for cog {cog_index} "
                     f"({count} button(s) on the panel)")
            return False
        self._click(tuple(point), f"target cog {cog_index}")
        return True

    def click_target_back(self, selection) -> bool:
        """Cancel a target pick (puts the gag back in the bag).

        Only for the case where the panel is up and the machine no longer has an
        action for it -- otherwise the round sits on this panel until the timer
        runs out and the turn is lost.
        """
        point = getattr(selection, "back_button", None) if selection else None
        if point is None:
            return False
        self._click(tuple(point), "target BACK")
        return True

    def click_cog_target(self, cog_index: int, plate_bbox=None) -> None:
        """Select a cog in the target-choice step -- the pre-v2 GUESS.

        Superseded by :meth:`click_target_button`, which clicks a button that
        was actually detected.  This remains only as the fallback for a frame
        where the target panel did not read: it ASSUMES clicking the cog's
        status plate selects it, which no capture has ever confirmed, so it
        still logs loudly.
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
