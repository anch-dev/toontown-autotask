"""Battle-state vision for Toontown Rewritten combat.

Turns one captured frame into a :class:`BattleState`: battle phase, the gag
panel grid (per-slot occupancy / count / clickability), track XP, the cog
roster (level + health-light color), laff readings, button states and the
turn timer.

Calibration provenance
----------------------
All pixel geometry comes from
``reference_ui/combat/accurate_screenshot_all_gags_buttons.png`` (800x600,
user-confirmed pixel-accurate) and is stored as *fractions* -- either of the
frame or of the detected red gag-panel bbox -- so other resolutions scale.
The two widescreen reference images (``multicogs_multitoons_example.png``,
``multitoons_example.png``) are structure references only; they validated
that the panel-relative fractions transfer across resolutions (both panels
measure the same 2.36 aspect as the 800x600 one).

Text is read LOCALLY with a small closed vocabulary (digits, '/') via
template matching of glyphs rendered from the game's own fonts:

* ``fonts/impress-bt.ttf`` -- the toon-UI font (gag counts, laff "N/M",
  track XP, the cog plate "Level N", turn timer digits).
* ``fonts/vtRemingtonPortable.ttf`` -- the suit font (overhead nametags);
  kept available for completeness but the battle UI itself is Impress BT.
  (Empirically verified: "137/137" whole-string TM scores 0.83 with
  Impress BT vs 0.25 with Remington on the accurate screenshot.)

Rendering follows the geometry conventions established in
``generate_nametags.py``: hi-res render then LANCZOS/AREA downscale for
distance-matched antialiasing, with a small horizontal-stretch search
because the game squeezes UI text slightly per aspect.

CLI (repo-standard pattern)::

    .\\venv\\Scripts\\python.exe combat_vision.py <image> [--debug-output out.png]
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Fonts

_HERE = os.path.dirname(os.path.abspath(__file__))
FONT_IMPRESS = os.path.join(_HERE, "fonts", "impress-bt.ttf")
FONT_REMINGTON = os.path.join(_HERE, "fonts", "vtRemingtonPortable.ttf")

TRACKS = ("TOON-UP", "TRAP", "LURE", "SOUND", "THROW", "SQUIRT", "DROP")
NUM_TRACKS = 7
NUM_SLOTS = 7

# Battle phases
CHOOSING = "CHOOSING"                    # red gag panel on screen
IN_BATTLE_WAITING = "IN_BATTLE_WAITING"  # cog plates visible, no panel
NOT_IN_BATTLE = "NOT_IN_BATTLE"

# ---------------------------------------------------------------------------
# Calibration constants.
#
# "acc" numbers are raw pixels measured on the accurate 800x600 screenshot;
# they are converted to fractions right here so nothing downstream ever
# assumes 800x600.

_ACC_W, _ACC_H = 800.0, 600.0
# Red panel assembly bbox as detected by the red mask on the accurate shot.
_ACC_PANEL = (94.0, 144.0, 615.0, 259.0)

def _panel_frac(x, y, w, h):
    px, py, pw, ph = _ACC_PANEL
    return ((x - px) / pw, (y - py) / ph, w / pw, h / ph)

# Gag grid: 7 columns x 7 rows of 44x29 cells, verified by overlay on the
# accurate shot and re-verified via panel-relative probes on both widescreen
# reference images.
GRID_X0, GRID_Y0 = (207.0 - 94.0) / 615.0, (161.0 - 144.0) / 259.0
GRID_DX, GRID_DY = 48.5 / 615.0, 32.33 / 259.0
CELL_W, CELL_H = 44.0 / 615.0, 29.0 / 259.0
# Track label area (name on top, XP bar underneath), panel-relative.
LABEL_X0, LABEL_W = (110.0 - 94.0) / 615.0, (205.0 - 110.0) / 615.0
XP_DY, XP_H = 12.0 / 259.0, 17.0 / 259.0        # XP sub-band within a row
# Buttons, panel-relative (FIRE/PASS top row, RUN/SOS bottom row).
BTN_FIRE = _panel_frac(574, 321, 47, 28)
BTN_PASS = _panel_frac(636, 321, 47, 28)
BTN_RUN = _panel_frac(574, 364, 47, 28)
BTN_SOS = _panel_frac(636, 364, 47, 28)

# The XP bar under each track name is drawn with a two-line 3D border whose
# vertical edges template-match '1' perfectly; digit reading must stay inside
# the bar interior (fractions of the label-band width).
XP_BAR_INNER_X0, XP_BAR_INNER_X1 = 0.13, 0.93

# Text ink heights (fractions of the panel height / frame height).
BADGE_H_FRAC = 9.5 / 259.0        # count-badge digits, of panel h
XP_INK_FRAC = 9.0 / 259.0         # track XP digits, of panel h
LAFF_INK_FRAC = 12.0 / 600.0      # bottom "N/M" digits, of frame h
TIMER_INK_FRAC = 26.0 / 600.0     # turn-timer digits, of frame h

# Bottom strip where toon panels with "N/M" live, frame fractions.
LAFF_STRIP_Y0 = 0.915
# Turn timer (alarm clock) search box, frame fractions.
TIMER_BOX = (0.87, 0.0, 0.13, 0.16)

# Health light: high-sat circular blob on a cog status plate.  Diameter as a
# fraction of frame height (accurate 24/600, widescreen ~33/1035).
LIGHT_D_MIN, LIGHT_D_MAX = 0.022, 0.062
# "Level N" plate text: ink height ~= 0.5 x light diameter (both refs).
LEVEL_INK_PER_LIGHT_D = 0.5

# Standard Toontown health-light semantics.  VERIFY-ON-TTR: the exact
# hue thresholds and the blink states have not been verified against live
# TTR captures yet; green (healthy) is the only state present in the
# reference images.
HEALTH_HUE_BANDS = (
    ("green", 41, 80),
    ("yellow", 25, 40),
    ("orange", 9, 24),
    ("red", 0, 8),        # also wraps 175..180
)

# ---------------------------------------------------------------------------
# Dataclasses


@dataclass
class SlotState:
    """One gag cell of the panel grid."""

    occupied: bool = False
    count: int | None = None          # None = badge unreadable / empty slot
    clickable: bool = False           # has a gag and count != 0
    active: bool = False              # bright-blue cell (usable w/ credit)
    confidence: float = 0.0


@dataclass
class TrackState:
    name: str = ""
    unlocked: bool = False
    xp: tuple[int, int] | None = None      # "n / m" bar
    xp_to_go: int | None = None            # "N to Go!" (maxed-track display)
    slots: list[SlotState] = field(default_factory=list)


@dataclass
class CogState:
    index: int = 0                          # roster position, left to right
    level: int | None = None
    level_confidence: float = 0.0
    health_color: str | None = None         # green/yellow/orange/red
    plate_bbox: tuple[int, int, int, int] | None = None
    light_center: tuple[int, int] | None = None


@dataclass
class ButtonsState:
    fire_visible: bool = False
    fire_active: bool = False
    pass_visible: bool = False
    run_visible: bool = False
    sos_visible: bool = False


@dataclass
class BattleState:
    phase: str = NOT_IN_BATTLE
    panel_bbox: tuple[int, int, int, int] | None = None
    tracks: list[TrackState] = field(default_factory=list)
    cogs: list[CogState] = field(default_factory=list)
    own_laff: tuple[int, int] | None = None
    own_laff_confidence: float = 0.0
    party_laff: list[tuple[int, int]] = field(default_factory=list)
    buttons: ButtonsState = field(default_factory=ButtonsState)
    timer_seconds: int | None = None
    timer_confidence: float = 0.0

    def track(self, name: str) -> TrackState | None:
        for t in self.tracks:
            if t.name == name:
                return t
        return None

    def summary(self) -> str:
        lines = [f"phase: {self.phase}"]
        if self.panel_bbox:
            lines.append(f"panel: {self.panel_bbox}")
        for t in self.tracks:
            slots = " ".join(
                ("[%s%s]" % ("B" if s.active else ("x" if s.occupied else "."),
                             s.count if s.count is not None else ""))
                for s in t.slots
            )
            xp = f" xp={t.xp}" if t.xp else (
                f" to_go={t.xp_to_go}" if t.xp_to_go else "")
            lock = "" if t.unlocked else " (locked)"
            lines.append(f"{t.name:8s}{lock}{xp}  {slots}")
        for c in self.cogs:
            lines.append(
                f"cog {c.index}: level={c.level} "
                f"(conf {c.level_confidence:.2f}) light={c.health_color} "
                f"plate={c.plate_bbox}")
        lines.append(
            f"own_laff={self.own_laff} (conf {self.own_laff_confidence:.2f}) "
            f"party={self.party_laff}")
        b = self.buttons
        lines.append(
            f"buttons: FIRE={'ACTIVE' if b.fire_active else ('greyed' if b.fire_visible else '-')}"
            f" PASS={b.pass_visible} RUN={b.run_visible} SOS={b.sos_visible}")
        lines.append(
            f"timer: {self.timer_seconds} (conf {self.timer_confidence:.2f})")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Closed-vocabulary text reading


class GlyphReader:
    """Digit/slash reading by template-matching game-font glyph renders.

    Glyphs are rendered hi-res with PIL then downscaled (the
    ``generate_nametags.py`` convention) to the expected ink height of each
    calibrated text site; a small stretch sweep absorbs the game's
    aspect-dependent horizontal squeeze.
    """

    STRETCHES = (0.9, 0.95, 1.0, 1.05)

    def __init__(self, font_path: str = FONT_IMPRESS) -> None:
        self.font_path = font_path
        self._cache: dict = {}

    # The game renders spaces narrower than the font's own space advance
    # (measured 0.4 cells for Panda3D/Remington in generate_nametags.py;
    # match_word searches both styles since the UI font is unmeasured).
    SPACE_ADV_FRAC = 0.4

    def glyph(self, ch: str, height: int, stretch: float = 1.0,
              space_frac: float | None = None) -> np.ndarray | None:
        key = (ch, height, stretch, space_frac)
        if key not in self._cache:
            fs = 96
            font = ImageFont.truetype(self.font_path, fs)
            img = Image.new("L", (fs * (2 + len(ch)), fs * 3), 0)
            draw = ImageDraw.Draw(img)
            if space_frac is None or " " not in ch:
                draw.text((fs, fs), ch, font=font, fill=255)
            else:
                x = float(fs)
                space_adv = space_frac * font.getlength(" ")
                for word in ch.split(" "):
                    draw.text((x, fs), word, font=font, fill=255)
                    x += font.getlength(word) + space_adv
            a = np.array(img)
            ys, xs = np.where(a > 60)
            if len(xs) == 0:
                self._cache[key] = None
            else:
                a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                w = max(2, round(a.shape[1] * height / a.shape[0] * stretch))
                self._cache[key] = cv2.resize(
                    a, (w, height), interpolation=cv2.INTER_AREA
                ).astype(np.float32)
        return self._cache[key]

    @staticmethod
    def normalize_ink(gray: np.ndarray, bright_ink: bool) -> np.ndarray | None:
        """Map a region to 0..255 'inkness' (glyph ink bright)."""
        g = gray.astype(np.float32)
        if not bright_ink:
            g = 255.0 - g
        g = np.clip(g - np.percentile(g, 25), 0, None)
        mx = g.max()
        if mx < 50:
            return None
        return g * (255.0 / mx)

    @staticmethod
    def _std_integrals(band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s, sq = cv2.integral2(band)
        return s, sq

    @staticmethod
    def _window_std(integrals, x: int, y: int, w: int, h: int) -> float:
        s, sq = integrals
        area = w * h
        if area <= 0:
            return 0.0
        def box(m):
            return float(m[y + h, x + w] - m[y, x + w]
                         - m[y + h, x] + m[y, x])
        mean = box(s) / area
        var = box(sq) / area - mean * mean
        return float(np.sqrt(max(0.0, var)))

    def detect_glyphs(
        self,
        gray: np.ndarray,
        *,
        bright_ink: bool,
        ink_height: int,
        vocab: str = "0123456789/",
        thresh: float = 0.6,
        height_slack: int = 2,
        align_y: bool = False,
        prenormalized: bool = False,
    ) -> list[tuple[float, str, int, int, int]]:
        """All glyph hits in a region: list of (score, char, x, w, y).

        ``align_y`` keeps only hits on the dominant text baseline (median y
        of the strongest hits) -- essential in open regions where scenery
        texture produces stray matches at other heights.
        """
        if prenormalized:
            band = gray.astype(np.float32)
        else:
            band = self.normalize_ink(gray, bright_ink)
        if band is None:
            return []
        # TM_CCOEFF_NORMED degenerates toward 1.0 on near-flat windows
        # (0/0); every hit's window must show real glyph-scale contrast.
        integrals = self._std_integrals(band)
        heights = range(max(5, ink_height - height_slack),
                        ink_height + height_slack + 1)
        hits: list[tuple[float, str, int, int, int]] = []
        for ch in vocab:
            for st in self.STRETCHES:
                for th in heights:
                    t = self.glyph(ch, th, st)
                    if (t is None or band.shape[0] < t.shape[0]
                            or band.shape[1] < t.shape[1]):
                        continue
                    r = cv2.matchTemplate(band, t, cv2.TM_CCOEFF_NORMED)
                    for _ in range(24):
                        _mn, mx, _mnl, loc = cv2.minMaxLoc(r)
                        if mx < thresh:
                            break
                        x, y = loc
                        if self._window_std(
                                integrals, x, y, t.shape[1], t.shape[0]) >= 30:
                            hits.append((float(mx), ch, x, t.shape[1], y))
                        r[:, max(0, x - 2):x + 3] = -1.0
        # x-overlap NMS, best score wins.  max() of the two widths so a
        # narrow glyph ('1') cannot survive inside a wider one ('5').
        hits.sort(key=lambda z: -z[0])
        kept: list[tuple[float, str, int, int, int]] = []
        for score, ch, x, w, y in hits:
            cx = x + w / 2.0
            if all(abs(cx - (k[2] + k[3] / 2.0)) > 0.58 * max(w, k[3])
                   for k in kept):
                kept.append((score, ch, x, w, y))
        if align_y and kept:
            anchor = sorted(kept, key=lambda z: -z[0])[:max(1, len(kept) // 2)]
            base = float(np.median([k[4] for k in anchor]))
            kept = [k for k in kept if abs(k[4] - base) <= 0.3 * ink_height]
        kept.sort(key=lambda z: z[2])
        return kept

    def read_string(self, gray, **kwargs) -> tuple[str, float]:
        """Glyph hits assembled left-to-right; returns (text, min score)."""
        kept = self.detect_glyphs(gray, **kwargs)
        if not kept:
            return "", 0.0
        return "".join(k[1] for k in kept), min(k[0] for k in kept)

    def match_word(self, gray, word: str, *, bright_ink: bool, ink_height: int,
                   height_slack: int = 2,
                   ) -> tuple[float, tuple[int, int, int, int] | None]:
        """Best whole-word match: (score, (x, y, w, h)) in region coords.

        Whole strings are far more specific than per-glyph matches (many
        more pixels), so this is the anchor of choice wherever the text is
        known ("Level") or verifiable (a candidate "N/M")."""
        band = self.normalize_ink(gray, bright_ink)
        if band is None:
            return 0.0, None
        integrals = self._std_integrals(band)
        space_fracs = (None,) if " " not in word else (self.SPACE_ADV_FRAC, None)
        best: tuple[float, tuple[int, int, int, int] | None] = (0.0, None)
        for sf in space_fracs:
            for st in self.STRETCHES:
                for th in range(max(5, ink_height - height_slack),
                                ink_height + height_slack + 1):
                    t = self.glyph(word, th, st, sf)
                    if (t is None or band.shape[0] < t.shape[0]
                            or band.shape[1] < t.shape[1]):
                        continue
                    r = cv2.matchTemplate(band, t, cv2.TM_CCOEFF_NORMED)
                    _mn, mx, _mnl, loc = cv2.minMaxLoc(r)
                    if mx > best[0] and self._window_std(
                            integrals, loc[0], loc[1],
                            t.shape[1], t.shape[0]) >= 30:
                        best = (float(mx),
                                (loc[0], loc[1], t.shape[1], t.shape[0]))
        return best

    def classify_glyph(self, crop: np.ndarray, vocab: str = "0123456789",
                       ) -> tuple[str | None, float]:
        """Best vocab char for one isolated glyph crop (ink bright).

        The crop is matched both at its own scale and (when small)
        cubic-upscaled to 24 px, taking the best score overall: on the
        800x600 badges the native scale discriminates best ('5' scores
        0.83 native vs 0.49 upscaled) while the widescreen refs' 13-14 px
        digits prefer the upscaled comparison.  Neither wins everywhere.
        """
        h, w = crop.shape[:2]
        if h < 4 or w < 1:
            return None, 0.0
        crop = crop.astype(np.float32)
        variants = [crop]
        if h < 16:
            scale = 24.0 / h
            variants.append(cv2.resize(
                crop, (max(2, round(w * scale)), 24),
                interpolation=cv2.INTER_CUBIC))
        best: tuple[str | None, float] = (None, 0.0)
        for var in variants:
            vh, vw = var.shape[:2]
            pad = max(3, vh // 4)
            big = cv2.copyMakeBorder(var, pad, pad, pad, pad,
                                     cv2.BORDER_CONSTANT, value=0)
            for ch in vocab:
                for st in self.STRETCHES:
                    for th in (vh - 2, vh - 1, vh, vh + 1):
                        t = self.glyph(ch, th, st)
                        if (t is None or big.shape[0] < t.shape[0]
                                or big.shape[1] < t.shape[1]):
                            continue
                        # the template must explain the WHOLE crop: a
                        # narrow '1' would otherwise score highly on just
                        # the vertical stem of a '5'
                        if not 0.6 * vw <= t.shape[1] <= 1.6 * vw + 2:
                            continue
                        r = cv2.matchTemplate(big, t, cv2.TM_CCOEFF_NORMED)
                        mx = float(r.max())
                        if mx > best[1]:
                            best = (ch, mx)
        return best

    def read_outlined_digits(self, whiteness: np.ndarray, ink_height: int,
                             *, min_score: float = 0.45,
                             bottom_frac: float = 0.0,
                             core_thresh: int = 160,
                             require_dark_ring: bool = True,
                             ) -> tuple[str, float]:
        """Read white-with-dark-outline digits (gag count badges, plate
        levels).

        Works on isolated white connected components instead of sliding
        templates: icons inside gag cells are full of white speckle that
        defeats open matching, but real badge digits are compact white
        cores of a known height sitting on the badge baseline.  Components
        that overlap in x are merged first -- thin strokes drop below the
        core threshold and split one digit into stacked fragments.
        ``bottom_frac``: glyph bottom must lie below this fraction of the
        region height (badge digits are bottom-aligned in their cell).
        """
        core = (whiteness >= core_thresh).astype(np.uint8)
        n, _labels, stats, _cent = cv2.connectedComponentsWithStats(core)
        rh = whiteness.shape[0]
        all_core = core.astype(bool)
        raw = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < 3 or h < 3:
                continue
            if x <= 1 or y <= 0:
                # touches the zone boundary: white icon artwork continuing
                # from outside, not an isolated badge digit
                continue
            raw.append((x, y, w, h))
        # merge fragments that overlap in x into single glyph boxes
        raw.sort(key=lambda c: c[0])
        groups: list[list[tuple[int, int, int, int]]] = []
        for c in raw:
            merged = False
            if groups:
                g = groups[-1]
                x_overlap = c[0] <= max(b[0] + b[2] for b in g) - 1
                y_gap = max(0, max(c[1] - max(b[1] + b[3] for b in g),
                                   min(b[1] for b in g) - (c[1] + c[3])))
                if x_overlap and y_gap <= 3:
                    g.append(c)
                    merged = True
            if not merged:
                groups.append([c])
        text, scores = "", []
        for g in groups:
            x0 = min(c[0] for c in g); x1 = max(c[0] + c[2] for c in g)
            y0 = min(c[1] for c in g); y1 = max(c[1] + c[3] for c in g)
            w, h = x1 - x0, y1 - y0
            if not ink_height * 0.55 <= h <= ink_height * 1.5:
                continue
            if w > h * 1.3:
                continue
            if y1 < bottom_frac * rh:
                continue
            if require_dark_ring:
                # badge digits carry a dark outline; require a dark ring
                # (excluding any neighbouring digit's own white core).
                # Not valid for plate "Level N" digits, whose surroundings
                # (cog suit in the blackness map) can be bright.
                box = np.zeros_like(core)
                box[y0:y1, x0:x1] = core[y0:y1, x0:x1]
                ring = cv2.dilate(box, np.ones((3, 3), np.uint8),
                                  iterations=2).astype(bool) & ~all_core
                if ring.any() and float(whiteness[ring].mean()) > 130:
                    continue
            glyph = whiteness[max(0, y0 - 1):y1 + 1, max(0, x0 - 1):x1 + 1]
            ch, score = self.classify_glyph(glyph)
            if ch is not None and score >= min_score:
                text += ch
                scores.append(score)
        if not text:
            return "", 0.0
        return text, min(scores)


def parse_n_of_m(text: str) -> tuple[int, int] | None:
    if text.count("/") == 1:
        a, b = text.split("/")
        if a.isdigit() and b.isdigit():
            return int(a), int(b)
    return None


def _pick_longest(candidates, abs_floor: float, slack: float = 0.04):
    """Choose among whole-string verification candidates.

    ``candidates``: [(score, value, glyph_count)].  A shorter string that is
    a substring of the true one matches near-perfectly (e.g. "7/137" inside
    "137/137") while the longer true render accumulates small advance
    errors, so raw argmax is biased short.  Instead: everything within
    ``slack`` of the best and above ``abs_floor`` competes, longest wins.
    ``slack`` is deliberately tight: a junk-extended candidate ("1500" from
    a bar edge plus "500") scores clearly below the true string, while the
    true string scores only marginally below its own substrings.
    Returns (score, value) or (0.0, None).
    """
    ok = [c for c in candidates
          if c[0] >= abs_floor and c[0] >= max(x[0] for x in candidates) - slack]
    if not ok:
        return 0.0, None
    ok.sort(key=lambda c: (c[2], c[0]))
    return ok[-1][0], ok[-1][1]


# ---------------------------------------------------------------------------
# Region helpers


def _rect(frame: np.ndarray, origin_wh, frac) -> np.ndarray:
    ox, oy, ow, oh = origin_wh
    fx, fy, fw, fh = frac
    x0 = int(round(ox + fx * ow))
    y0 = int(round(oy + fy * oh))
    x1 = int(round(ox + (fx + fw) * ow))
    y1 = int(round(oy + (fy + fh) * oh))
    h, w = frame.shape[:2]
    return frame[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]


def _blue_frac(bgr: np.ndarray) -> float:
    """Fraction of the TTR bright-blue UI color (buttons, active gag cells)."""
    if bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = ((hsv[:, :, 0] >= 98) & (hsv[:, :, 0] <= 112)
         & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 150))
    return float(m.mean())


def _whiteness(bgr: np.ndarray) -> np.ndarray:
    """Continuous 'white text' map: bright and unsaturated."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    return (hsv[:, :, 2] * (1.0 - hsv[:, :, 1] / 255.0)).astype(np.uint8)


def _blackness(bgr: np.ndarray) -> np.ndarray:
    """Continuous 'black ink' map: dark in EVERY channel.

    Colored UI backgrounds (XP bars, toon panels) stay bright in their
    dominant channel, so 255 - max(B,G,R) gives far better ink contrast
    than plain grayscale.
    """
    return (255 - bgr.max(axis=2)).astype(np.uint8)


# ---------------------------------------------------------------------------
# Detection stages


def find_panel(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Locate the red gag-panel assembly.  Returns (x, y, w, h) or None."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red = (((hsv[:, :, 0] <= 6) | (hsv[:, :, 0] >= 174))
           & (hsv[:, :, 1] >= 150) & (hsv[:, :, 2] >= 120)).astype(np.uint8)
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(red)
    fh, fw = frame.shape[:2]
    best = None
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 0.015 * fw * fh:
            continue
        if w < 0.35 * fw:
            continue
        aspect = w / max(h, 1)
        if not 1.9 <= aspect <= 2.9:
            continue
        if best is None or area > best[1]:
            best = ((x, y, w, h), area)
    return best[0] if best else None


def find_health_lights(frame: np.ndarray) -> list[tuple[int, int, int, str]]:
    """Cog health lights in the upper 60%% of the frame.

    Returns [(cx, cy, diameter, color)] sorted left to right.
    """
    fh, fw = frame.shape[:2]
    top = frame[: int(fh * 0.6)]
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
    h_, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    sat = (s >= 170) & (v >= 140)
    out = []
    for color, lo, hi in HEALTH_HUE_BANDS:
        m = (sat & (h_ >= lo) & (h_ <= hi))
        if color == "red":
            m = m | (sat & (h_ >= 175))
        mask = m.astype(np.uint8)
        n, _labels, stats, cent = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            x, y, w, hh, area = (int(v_) for v_ in stats[i])
            d = (w + hh) / 2.0
            if not (LIGHT_D_MIN * fh <= d <= LIGHT_D_MAX * fh):
                continue
            if not 0.75 <= w / max(hh, 1) <= 1.33:       # roundish
                continue
            if area < 0.55 * (np.pi / 4) * w * hh:       # filled circle
                continue
            out.append((int(cent[i][0]), int(cent[i][1]), int(round(d)), color))
    out.sort(key=lambda t: t[0])
    return out


def read_cogs(frame: np.ndarray, suit_reader: GlyphReader,
              ui_reader: GlyphReader | None = None) -> list[CogState]:
    """Cog roster from health lights + confirmed "Level N" text below.

    A saturated round blob alone is not proof of a status plate (alarm-clock
    bells, scenery); the "Level" word underneath is the confirming anchor.
    Two plate renderings exist across the reference set and both are tried:

    * accurate 800x600 shot: WHITE outlined text in the SUIT font
      (vtRemingtonPortable; "Level" word 0.66 vs 0.50 for Impress BT)
    * widescreen structure shots: DARK text in the bold UI font

    Overhead cog nametags also say "Level" but in black-on-white-panel
    Remington, which neither map+font combination anchors on within the
    plate band.  VERIFY-ON-TTR: which rendering the live client uses.
    """
    fh, fw = frame.shape[:2]
    white = _whiteness(frame)
    dark = _blackness(frame)
    ui_reader = ui_reader or suit_reader
    cogs: list[CogState] = []
    for cx, cy, d, color in find_health_lights(frame):
        # Level text sits below the light, roughly centered on the plate.
        x0 = max(0, int(cx - 4.5 * d)); x1 = min(fw, int(cx + 4.5 * d))
        y0 = int(cy + 0.45 * d); y1 = min(fh, int(cy + 2.6 * d))
        ink_h = max(6, int(round(LEVEL_INK_PER_LIGHT_D * d)))
        word_score, word_box, band, level_reader = 0.0, None, None, None
        for reader_, map_ in ((suit_reader, white), (ui_reader, dark)):
            band_ = map_[y0:y1, x0:x1]
            s_, b_ = reader_.match_word(
                band_, "Level", bright_ink=True, ink_height=ink_h)
            if s_ > word_score:
                word_score, word_box = s_, b_
                band, level_reader = band_, reader_
        if word_score < 0.5 or word_box is None:
            continue        # light without a Level plate -> not a cog
        # Read the digits right of the word from isolated ink components
        # ("Level N" whole-string enumeration is too blunt: the digit is a
        # small share of the template so all N score within noise of each
        # other over the plate texture).
        wx, wy, ww, wh = word_box
        dx0 = wx + ww
        dband = band[max(0, wy - 2):wy + wh + 3,
                     dx0:min(band.shape[1], dx0 + int(2.6 * ink_h))]
        # plate text brightness varies with the translucent grey behind it;
        # adapt the ink-core threshold to the band's own maximum
        core_thresh = int(max(120, 0.72 * float(dband.max() or 0)))
        text, conf = level_reader.read_outlined_digits(
            dband, ink_h, min_score=0.4, core_thresh=core_thresh,
            require_dark_ring=False)
        level = None
        if text.isdigit() and text and 1 <= int(text) <= 20:
            level = int(text)
        else:
            conf = 0.0
        # Approximate plate bbox from light geometry (structure refs).
        plate = (int(cx - 1.6 * d), int(cy - 1.0 * d),
                 int(4.9 * d), int(3.4 * d))
        cogs.append(CogState(
            index=len(cogs), level=level,
            level_confidence=conf if level is not None else 0.0,
            health_color=color, plate_bbox=plate, light_center=(cx, cy)))
    for i, c in enumerate(cogs):
        c.index = i
    return cogs


def read_grid(frame: np.ndarray, panel: tuple[int, int, int, int],
              reader: GlyphReader) -> list[TrackState]:
    px, py, pw, ph = panel
    origin = (px, py, pw, ph)
    badge_h = max(6, int(round(BADGE_H_FRAC * ph)))
    xp_h = max(6, int(round(XP_INK_FRAC * ph)))
    tracks: list[TrackState] = []
    for r in range(NUM_TRACKS):
        t = TrackState(name=TRACKS[r])
        row_y = GRID_Y0 + GRID_DY * r
        # --- XP band under the track name.  Says either "n / m" or
        # "N to Go!" (maxed display); letters are included in the vocab so
        # they don't alias to digits, then stripped during parsing.
        xp_band = _rect(frame, origin,
                        (LABEL_X0, row_y + XP_DY, LABEL_W, XP_H))
        gray = _blackness(xp_band)          # black ink on a colored bar
        bw = gray.shape[1]
        gray = gray[:, int(bw * XP_BAR_INNER_X0):int(bw * XP_BAR_INNER_X1)]
        xp_text_present = False
        togo_score, togo_box = reader.match_word(
            gray, "to Go!", bright_ink=True, ink_height=xp_h)
        if togo_score >= 0.55 and togo_box is not None:
            # maxed-track display: "<N> to Go!" -- digits left of the word
            xp_text_present = True
            digits = gray[:, :max(0, togo_box[0] - 2)]
            hits = reader.detect_glyphs(
                digits, bright_ink=True, ink_height=xp_h,
                vocab="0123456789", thresh=0.55, align_y=True)
            run = "".join(h[1] for h in hits)
            cands = []
            for i in range(len(run)):
                n = int(run[i:]) if run[i:].isdigit() and run[i:] else None
                if n is None or not 0 < n <= 10000:
                    continue
                vscore, _b = reader.match_word(
                    gray, f"{n} to Go!", bright_ink=True, ink_height=xp_h)
                cands.append((vscore, n, len(str(n))))
            if cands and hits:
                _score, value = _pick_longest(cands, abs_floor=0.55)
                if value is not None:
                    # the accepted number must span the detected ink run;
                    # a partial read ("10" out of a smudged "500") renders
                    # narrower than the ink it claims to explain
                    extent = (hits[-1][2] + hits[-1][3]) - hits[0][2]
                    tmpl = reader.glyph(str(value), xp_h)
                    if tmpl is not None and tmpl.shape[1] >= 0.8 * extent:
                        t.xp_to_go = value
        else:
            # progress display: "n / m"
            hits = reader.detect_glyphs(
                gray, bright_ink=True, ink_height=xp_h,
                thresh=0.6, align_y=True)
            chars = [h[1] for h in hits]

            def verify(n, m):
                # the game writes "n / m" with spaces; try both
                return max(
                    reader.match_word(gray, f"{n} / {m}",
                                      bright_ink=True, ink_height=xp_h)[0],
                    reader.match_word(gray, f"{n}/{m}",
                                      bright_ink=True, ink_height=xp_h)[0])

            # candidate (left_run, right_run) splits of the glyph string:
            # a real '/', else the widest inter-glyph gap plus every '7'
            # (at these sizes '/' regularly matches as '7')
            splits: list[tuple[str, str, bool]] = []
            if chars.count("/") == 1:
                i = chars.index("/")
                splits.append(("".join(chars[:i]), "".join(chars[i + 1:]),
                               True))
            elif "/" not in chars and len(hits) >= 2:
                gaps = [(hits[i + 1][2] - (hits[i][2] + hits[i][3]), i)
                        for i in range(len(hits) - 1)]
                gap, i = max(gaps)
                if gap > 0.6 * xp_h:
                    splits.append(("".join(chars[:i + 1]),
                                   "".join(chars[i + 1:]), False))
                for i, ch in enumerate(chars):
                    if ch == "7" and 0 < i < len(chars) - 1:
                        splits.append(("".join(chars[:i]),
                                       "".join(chars[i + 1:]), False))
            value = None
            cands = []
            for left, right, trusted in splits:
                left = "".join(c for c in left if c.isdigit())
                right = "".join(c for c in right if c.isdigit())
                if not (left and right):
                    continue
                n, m = int(left), int(right)
                if trusted and 0 <= n < m <= 10000 and verify(n, m) >= 0.62:
                    # trust a clean assembled read over enumeration (see
                    # read_laff for why substrings would win otherwise)
                    value = (n, m)
                    break
                for i in range(max(0, len(left) - 4), len(left)):
                    for j in range(1, min(4, len(right)) + 1):
                        n, m = int(left[i:]), int(right[:j])
                        if not 0 <= n < m <= 10000:
                            continue
                        cands.append((verify(n, m), (n, m),
                                      len(f"{n}/{m}")))
            if value is None and cands:
                _score, value = _pick_longest(cands, abs_floor=0.62)
            if value is not None:
                t.xp = value
                xp_text_present = True
        # --- slots
        any_occupied = False
        for k in range(NUM_SLOTS):
            cell = _rect(frame, origin,
                         (GRID_X0 + GRID_DX * k, row_y, CELL_W, CELL_H))
            slot = SlotState()
            slot.active = _blue_frac(cell) > 0.30
            # count badge: white outlined digits, bottom-right of the cell,
            # bottom-aligned.  Component-based reading -- icons are full of
            # white speckle that defeats open template sliding.  The zone
            # extends slightly below and right of the nominal cell into the
            # inter-cell gaps: rounding can otherwise clip a digit's bottom
            # row or right column, which turns '5' into '1'/'2' into '7'.
            badge_rect = _rect(frame, origin,
                               (GRID_X0 + GRID_DX * k + 0.36 * CELL_W,
                                row_y + 0.40 * CELL_H,
                                0.76 * CELL_W, 0.78 * CELL_H))
            badge = _whiteness(badge_rect)
            # adapt to the softer, dimmer digits of scaled-down clients
            badge_core = int(max(140, 0.62 * float(badge.max() or 0)))
            btext, bconf = reader.read_outlined_digits(
                badge, badge_h, bottom_frac=0.55,
                core_thresh=min(160, badge_core))
            if btext.isdigit() and btext:
                slot.count = int(btext[-2:]) if len(btext) > 2 else int(btext)
                slot.occupied = True
                slot.confidence = bconf
            elif slot.active:
                slot.occupied = True     # blue cell but badge unread
                slot.confidence = 0.3
            slot.clickable = slot.occupied and slot.count != 0
            t.slots.append(slot)
        # Gag levels unlock strictly in order, so occupied slots form a
        # left-aligned prefix.  A lone "occupied" slot after an empty one
        # is scenery bleeding through (e.g. a cog's white cuff hanging
        # over the panel reads as a badge digit) -- clear it unless the
        # cell itself is the unmistakable bright-blue active state.
        seen_empty = False
        for slot in t.slots:
            if seen_empty and slot.occupied and not slot.active:
                slot.occupied = False
                slot.count = None
                slot.clickable = False
                slot.confidence = 0.0
            if not slot.occupied:
                seen_empty = True
        any_occupied = any(s.occupied for s in t.slots)
        t.unlocked = xp_text_present or any_occupied
        tracks.append(t)
    return tracks


def read_buttons(frame: np.ndarray, panel: tuple[int, int, int, int]) -> ButtonsState:
    origin = panel
    b = ButtonsState()
    fire = _rect(frame, origin, BTN_FIRE)
    fire_blue = _blue_frac(fire)
    b.fire_active = fire_blue > 0.25
    if b.fire_active:
        b.fire_visible = True
    else:
        # greyed FIRE: flat grey button with white text
        hsv = cv2.cvtColor(fire, cv2.COLOR_BGR2HSV)
        grey = (hsv[:, :, 1] < 50) & (hsv[:, :, 2] > 70) & (hsv[:, :, 2] < 180)
        white = _whiteness(fire) > 190
        b.fire_visible = grey.mean() > 0.3 and white.mean() > 0.02
    b.pass_visible = _blue_frac(_rect(frame, origin, BTN_PASS)) > 0.25
    b.run_visible = _blue_frac(_rect(frame, origin, BTN_RUN)) > 0.25
    b.sos_visible = _blue_frac(_rect(frame, origin, BTN_SOS)) > 0.25
    return b


def read_laff(frame: np.ndarray, reader: GlyphReader
              ) -> tuple[tuple[int, int] | None, float, list[tuple[int, int]]]:
    """Toon-panel "N/M" strings along the bottom strip.

    Returns (own_laff, own_confidence, party_laff).  ``own`` is only claimed
    when exactly one panel is visible (solo battle); with several toons the
    panels are not distinguishable yet (see COMBAT.md TODO).
    """
    fh, fw = frame.shape[:2]
    # Exclude the laff-meter head (bottom-left corner) and the bottom-right
    # gadget corner: their curved graphics fake digit/slash hits, and toon
    # panels never reach either corner in the reference set.
    strip = frame[int(fh * LAFF_STRIP_Y0):, int(fw * 0.13):int(fw * 0.9)]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    ink_h = max(6, int(round(LAFF_INK_FRAC * fh)))
    # Stage 1: '/' anchors.  The cobblestone floor produces plenty of stray
    # single-glyph matches, but every real laff string contains a slash.
    anchors = reader.detect_glyphs(
        gray, bright_ink=False, ink_height=ink_h, vocab="/", thresh=0.62)
    laffs: list[tuple[tuple[int, int], float, int]] = []
    for _score, _ch, ax, aw, ay in anchors:
        # Stage 2: tight local crop around the anchor, locally normalized.
        x0 = max(0, ax - 5 * ink_h); x1 = min(gray.shape[1], ax + aw + 5 * ink_h)
        y0 = max(0, ay - ink_h); y1 = min(gray.shape[0], ay + 2 * ink_h)
        local = gray[y0:y1, x0:x1]
        hits = reader.detect_glyphs(
            local, bright_ink=False, ink_height=ink_h,
            thresh=0.6, align_y=True)
        text = "".join(h[1] for h in hits)
        if text.count("/") != 1:
            continue
        left, right = text.split("/")
        left = "".join(c for c in left if c.isdigit())
        right = "".join(c for c in right if c.isdigit())
        # Stage 3: whole-string verification.  If the assembled read parses
        # cleanly, trust it (substring candidates like "1/1" inside
        # "101/101" verify sharply and would beat the truth in a pure
        # score contest).  Only when the assembly is junk-wrapped
        # ("11137/137" from panel borders) fall back to trying suffixes of
        # the left run against prefixes of the right run.
        best: tuple[float, tuple[int, int] | None] = (0.0, None)
        if left.isdigit() and right.isdigit() and left and right:
            n, m = int(left), int(right)
            if 1 <= n <= m <= 200:
                vscore, _box = reader.match_word(
                    local, f"{n}/{m}", bright_ink=False, ink_height=ink_h)
                if vscore >= 0.68:
                    best = (vscore, (n, m))
        if best[1] is None:
            cands = []
            for i in range(max(0, len(left) - 3), len(left)):
                for j in range(1, min(3, len(right)) + 1):
                    n, m = int(left[i:]), int(right[:j])
                    if not (1 <= n <= m <= 200):
                        continue
                    vscore, _box = reader.match_word(
                        local, f"{n}/{m}", bright_ink=False, ink_height=ink_h)
                    cands.append((vscore, (n, m), len(f"{n}/{m}")))
            if not cands:
                continue
            best = _pick_longest(cands, abs_floor=0.68)
        if best[1] is None:
            continue
        if all(abs((x0 + ax) - prev_x) > 6 * ink_h for _nm, _c, prev_x in laffs):
            laffs.append((best[1], best[0], x0 + ax))
    laffs.sort(key=lambda z: z[2])
    party = [nm for nm, _c, _x in laffs]
    if len(laffs) == 1:
        return laffs[0][0], laffs[0][1], party
    return None, 0.0, party


def read_timer(frame: np.ndarray, reader: GlyphReader) -> tuple[int | None, float]:
    """Turn-timer seconds from the alarm clock, top-right.

    UNVERIFIED-FONT: the clock digits look like Impress BT and "22" reads
    correctly on the accurate screenshot, but this has not been verified on
    live TTR across all values; treat None as "unknown".
    """
    fh, fw = frame.shape[:2]
    box = _rect(frame, (0, 0, fw, fh), TIMER_BOX)
    # Anchor on the white clock face first: the orange ring's edges match
    # '1' templates disturbingly well, so only read inside the face.
    white = (_whiteness(box) >= 190).astype(np.uint8)
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(white)
    ink_h = max(8, int(round(TIMER_INK_FRAC * fh)))
    best = None
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if h < 1.2 * ink_h or w < 1.2 * ink_h:
            continue
        if not 0.6 <= w / max(h, 1) <= 1.7:
            continue
        if best is None or area > best[1]:
            best = ((x, y, w, h), area)
    if best is None:
        return None, 0.0
    x, y, w, h = best[0]
    inset = max(1, int(0.08 * w))
    face = box[y + inset:y + h - inset, x + inset:x + w - inset]
    gray = _blackness(face)
    text, conf = reader.read_string(
        gray, bright_ink=True, ink_height=ink_h,
        vocab="0123456789", thresh=0.62, height_slack=3, align_y=True)
    if text.isdigit() and text and len(text) <= 2:
        return int(text), conf
    return None, 0.0


# ---------------------------------------------------------------------------
# Top level


class CombatVision:
    """Reusable analyzer holding the glyph caches for both game fonts."""

    def __init__(self) -> None:
        self.ui_reader = GlyphReader(FONT_IMPRESS)        # toon UI text
        self.suit_reader = GlyphReader(FONT_REMINGTON)    # cog plate text

    def analyze(self, frame: np.ndarray) -> BattleState:
        return analyze(frame, self)


def analyze(frame: np.ndarray, vision: CombatVision | None = None) -> BattleState:
    """Frame (BGR) -> BattleState."""
    vision = vision or CombatVision()
    reader = vision.ui_reader
    state = BattleState()
    state.panel_bbox = find_panel(frame)
    state.cogs = read_cogs(frame, vision.suit_reader, vision.ui_reader)
    if state.panel_bbox is not None:
        state.phase = CHOOSING
        state.tracks = read_grid(frame, state.panel_bbox, reader)
        state.buttons = read_buttons(frame, state.panel_bbox)
    elif state.cogs:
        state.phase = IN_BATTLE_WAITING
    else:
        state.phase = NOT_IN_BATTLE
        return state
    own, own_conf, party = read_laff(frame, reader)
    state.own_laff, state.own_laff_confidence = own, own_conf
    state.party_laff = party
    state.timer_seconds, state.timer_confidence = read_timer(frame, reader)
    return state


# ---------------------------------------------------------------------------
# Debug overlay + CLI


def draw_debug(frame: np.ndarray, state: BattleState) -> np.ndarray:
    vis = frame.copy()
    if state.panel_bbox:
        px, py, pw, ph = state.panel_bbox
        cv2.rectangle(vis, (px, py), (px + pw, py + ph), (0, 255, 255), 2)
        for r, t in enumerate(state.tracks):
            for k, s in enumerate(t.slots):
                x0 = int(px + (GRID_X0 + GRID_DX * k) * pw)
                y0 = int(py + (GRID_Y0 + GRID_DY * r) * ph)
                x1 = int(x0 + CELL_W * pw); y1 = int(y0 + CELL_H * ph)
                color = ((255, 200, 0) if s.active
                         else (0, 255, 0) if s.occupied else (90, 90, 90))
                cv2.rectangle(vis, (x0, y0), (x1, y1), color, 1)
                if s.count is not None:
                    cv2.putText(vis, str(s.count), (x0 + 2, y1 - 3),
                                cv2.FONT_HERSHEY_PLAIN, 0.9, (255, 255, 255), 1)
            label = t.name[:2] + ("+" if t.unlocked else "-")
            if t.xp:
                label += f" {t.xp[0]}/{t.xp[1]}"
            cv2.putText(vis, label,
                        (int(px + LABEL_X0 * pw),
                         int(py + (GRID_Y0 + GRID_DY * r) * ph) - 2),
                        cv2.FONT_HERSHEY_PLAIN, 0.9, (255, 255, 255), 1)
        for name, frac, on in (
                ("FIRE", BTN_FIRE, state.buttons.fire_active),
                ("PASS", BTN_PASS, state.buttons.pass_visible),
                ("RUN", BTN_RUN, state.buttons.run_visible),
                ("SOS", BTN_SOS, state.buttons.sos_visible)):
            x0 = int(px + frac[0] * pw); y0 = int(py + frac[1] * ph)
            x1 = int(x0 + frac[2] * pw); y1 = int(y0 + frac[3] * ph)
            cv2.rectangle(vis, (x0, y0), (x1, y1),
                          (0, 255, 0) if on else (0, 0, 255), 1)
    for c in state.cogs:
        if c.plate_bbox:
            x, y, w, h = c.plate_bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 255), 2)
            cv2.putText(vis, f"L{c.level} {c.health_color}", (x, y - 4),
                        cv2.FONT_HERSHEY_PLAIN, 1.1, (255, 0, 255), 1)
    cv2.putText(vis, state.phase, (10, 20),
                cv2.FONT_HERSHEY_PLAIN, 1.3, (0, 255, 255), 2)
    return vis


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Analyze a battle screenshot into a BattleState")
    ap.add_argument("image")
    ap.add_argument("--debug-output", help="write annotated overlay PNG")
    args = ap.parse_args()
    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit(f"could not read {args.image}")
    state = analyze(frame)
    print(state.summary())
    if args.debug_output:
        cv2.imwrite(args.debug_output, draw_debug(frame, state))
        print(f"debug overlay -> {args.debug_output}")


if __name__ == "__main__":
    main()
