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

from ttbot.paths import FONTS
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Fonts

FONT_IMPRESS = str(FONTS / "impress-bt.ttf")
FONT_REMINGTON = str(FONTS / "vtRemingtonPortable.ttf")

TRACKS = ("TOON-UP", "TRAP", "LURE", "SOUND", "THROW", "SQUIRT", "DROP")
NUM_TRACKS = 7
NUM_SLOTS = 7

# Battle phases
CHOOSING = "CHOOSING"                    # red gag panel on screen
CHOOSING_TARGET = "CHOOSING_TARGET"      # "WHICH COG?" panel (v2 only)
IN_BATTLE_WAITING = "IN_BATTLE_WAITING"  # cog plates visible, no panel
NOT_IN_BATTLE = "NOT_IN_BATTLE"

# The phases in which the round's decision is still being made -- CHOOSING is
# the gag pick and CHOOSING_TARGET is the cog pick that a single-target gag
# raises after it.  Both are "the click has not been committed yet": pressing
# BACK on the target panel puts the gag back in the bag, so a commit on the
# CHOOSING -> CHOOSING_TARGET edge would bill a gag that may never be spent.
DECIDING_PHASES = (CHOOSING, CHOOSING_TARGET)

# ---------------------------------------------------------------------------
# Calibration constants.
#
# "acc" numbers are raw pixels measured on the accurate 800x600 screenshot;
# they are converted to fractions right here so nothing downstream ever
# assumes 800x600.

_ACC_W, _ACC_H = 800.0, 600.0
# Red panel assembly bbox as detected by the red mask on the TTR shot
# (ttr_screenshot_accurate.png); the panel now spans the gag grid AND the
# yellow Shticky-Notes sticky note on the right, so it is wider/lower-aspect
# than the retired Realms panel (was (94,144,615,259), aspect 2.36 -> now
# (54,133,694,312), aspect 2.22).
_ACC_PANEL = (54.0, 133.0, 694.0, 312.0)

def _panel_frac(x, y, w, h):
    px, py, pw, ph = _ACC_PANEL
    return ((x - px) / pw, (y - py) / ph, w / pw, h / ph)

# Gag grid: 7 columns x 7 rows of ~47x31 cells, measured on the TTR shot by
# contour-detecting every cell (column lefts 183/237/291/345/400/454/508,
# row centers 168.5/210/249.5/290.8/330.4/370.4/411 at 800x600).
#   old Realms -> new TTR:  X0 0.184->0.186  DX 0.0789->0.0781
#                           Y0 0.0656->0.0641  DY 0.1248->0.1293
#                           CELL_W 0.0715->0.0677  CELL_H 0.112->0.0994
GRID_X0, GRID_Y0 = (183.0 - 54.0) / 694.0, (153.0 - 133.0) / 312.0
GRID_DX, GRID_DY = 54.17 / 694.0, 40.33 / 312.0
CELL_W, CELL_H = 47.0 / 694.0, 31.0 / 312.0
# Track label area (name on top, XP bar underneath), panel-relative.  The XP
# bar "n / m" sits at x=[87,169], y just below the track name.
LABEL_X0, LABEL_W = (87.0 - 54.0) / 694.0, (169.0 - 87.0) / 694.0
XP_DY, XP_H = 0.037, 0.060        # XP sub-band within a row (below the name)
# Buttons.  TTR's gag menu has only PASS (circle-slash) and RUN (paw); there
# is no FIRE or SOS button in this state (gags fire on click), so those
# legacy fields are always reported absent.  panel-relative.
BTN_PASS = _panel_frac(600, 315, 47, 31)
BTN_RUN = _panel_frac(670, 315, 48, 31)

# The XP bar under each track name is drawn with a two-line 3D border whose
# vertical edges template-match '1' perfectly; digit reading must stay inside
# the bar interior (fractions of the label-band width).
XP_BAR_INNER_X0, XP_BAR_INNER_X1 = 0.10, 0.95

# Text ink heights (fractions of the panel height / frame height).
BADGE_H_FRAC = 10.5 / 312.0       # count-badge digits, of panel h
XP_INK_FRAC = 10.0 / 312.0        # track XP digits, of panel h
LAFF_INK_FRAC = 13.0 / 600.0      # bottom "N/M" digits, of frame h
TIMER_INK_FRAC = 26.0 / 600.0     # turn-timer digits, of frame h

# Bottom strip where toon panels with "N/M" live, frame fractions.
LAFF_STRIP_Y0 = 0.93
# Turn timer (alarm clock) search box, frame fractions.  On TTR the clock is
# BOTTOM-right (was top-right on Realms).
TIMER_BOX = (0.85, 0.85, 0.15, 0.15)
# Sticky-note "Total gags N / M" digits, frame fractions (yellow note, right
# of the gag grid; digits at ~x[620,705] y[258,285] on the 800x600 shot).
#
# Tightened 2026-07-29 off the top: the old band started at 0.42 and caught the
# bottom row and descenders of the *caption* "Total gags" sitting above the
# number, and that extra ink is enough to lose the whole "N / M" -- ``0 / 20``
# on a toon with an empty bag read as nothing at all.  This is the ONLY
# cross-check the battle-frame gag read has (`battle_report.grid_confidence`
# and, through it, which frame the fight remembers), so its coverage decides
# how often a SHORT grid read can be caught at all.  Measured over the 1 916
# recorded battle frames whose gag panel was up, scoring the note against the
# summed grid: the old band parsed 144 of them (102 agreeing, 42 disagreeing),
# this one parses **416** (374 agreeing) and the disagreements stay at exactly
# the same 42 -- i.e. nearly three times the corroboration and not one new
# quarrel.  Both reference captures (`TotalGagsTests`) are unaffected.
TOTAL_GAGS_BOX = (0.775, 0.43, 0.12, 0.04)

# Cog health BAR (TTR replaced the Realms round status light with a
# rectangular health bar on the cog's metal plate): a saturated coloured
# horizontal rectangle above the gag panel.  Width as a fraction of frame
# width (accurate 42/800 = 0.053) and aspect band -- these describe the WHOLE
# bar (coloured fill + depleted remainder), which is what find_health_bars
# returns.
HEALTH_BAR_W_MIN, HEALTH_BAR_W_MAX = 0.035, 0.11
HEALTH_BAR_ASPECT_MIN, HEALTH_BAR_ASPECT_MAX = 2.2, 6.5
# The bar's coloured FILL shrinks as the cog takes damage; only its HEIGHT is
# invariant, so the fill is matched on height and then grown across the
# depleted remainder to recover the whole bar (see find_health_bars).  Every
# reference capture shows a cog at FULL health, where fill == bar, which is why
# the old width-gated search passed the goldens and still went blind on every
# real fight from round 2 onward.  Measured on recordings/20260727-020833 at
# 800x600: bar height 9-12 px, i.e. 0.015-0.020 of frame height.
HEALTH_BAR_H_MIN, HEALTH_BAR_H_MAX = 0.012, 0.028
# The depleted part of the bar, as distinct from BOTH the bright fill and the
# lighter metal plate around it.  Same recording: fill V>=182 S=255, depleted
# interior V 60-76 S~37, plate metal / bar border V 86-190.  V alone separates
# them cleanly; the saturation cap is a second guard.
HEALTH_BAR_EMPTY_V_MAX = 80
HEALTH_BAR_EMPTY_S_MAX = 90
# Fraction of the bar's rows that must read "depleted" for a column to count as
# empty while growing (guards against a single dark scanline).
HEALTH_BAR_EMPTY_ROW_FRAC = 0.6
# "Level N" plate text ink height ~= the health-bar height (both ~11px).
LEVEL_INK_PER_BAR_H = 1.0

# Standard Toontown health-bar semantics.  VERIFY-ON-TTR: only GREEN (full
# health) appears in the reference set; the yellow/orange/red hue bands and
# the partial-fill fractions are encoded from standard Toontown behaviour and
# need live confirmation.
HEALTH_HUE_BANDS = (
    ("green", 41, 85),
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


def cog_hit_points(level: int | None) -> int | None:
    """Maximum hit points of a level-N cog: ``(N + 1) * (N + 2)``.

    Toontown's own table -- level 1 has 6 hp, level 2 has 12, level 3 has 20,
    level 4 has 30, level 12 has 182.  Nothing on screen prints a cog's hit
    points, so this closed formula plus the health bar's fill fraction is the
    ONLY way to turn "the bar is a third full" into "4 hp left", which is what a
    policy needs to know whether one more gag finishes the cog.

    Returns None for an unread level -- an unknown maximum is not 0, and a
    caller that treated it as one would think every unread cog was already
    dead.
    """
    if level is None:
        return None
    level = int(level)
    if level < 1:
        return None
    return (level + 1) * (level + 2)


@dataclass
class CogState:
    index: int = 0                          # roster position, left to right
    level: int | None = None
    level_confidence: float = 0.0
    health_color: str | None = None         # green/yellow/orange/red
    health_fraction: float | None = None    # remaining health, 0..1
    plate_bbox: tuple[int, int, int, int] | None = None
    # The WHOLE health bar (coloured fill + depleted remainder), so it does not
    # shrink as the cog is damaged; health_fraction carries the fill.
    bar_bbox: tuple[int, int, int, int] | None = None
    light_center: tuple[int, int] | None = None          # health-bar center
    # --- v2 identity + hit points (additive; v1 leaves them all None).
    #
    # ``name``/``department`` are filled in by the caller, not by read_cogs:
    # naming a cog costs a CLICK on its plate and a read of the top-right info
    # panel (``read_cog_info_panel``), which is the controller's business, not a
    # frame reader's.  ``max_hp``/``hp`` are pure arithmetic off the level and
    # the bar fill and so are computed here.
    name: str | None = None
    name_confidence: float = 0.0
    department: str | None = None
    # This cog's STABLE identity for the length of the battle
    # (``cog_roster.TrackedCog.key``), stamped by ``cog_roster.annotate``.
    #
    # ``index`` cannot do this job: it is the position in the row, so it shifts
    # whenever a cog beside this one dies OR a cog joins to its left -- and a
    # joining cog always DOES arrive on the left.  A policy that wants to keep
    # hitting one cog until it falls therefore has to remember this, not the
    # index.  None under v1 and on any frame the roster did not annotate, which
    # every reader must treat as "no stable identity available".
    roster_key: int | None = None
    max_hp: int | None = None               # (level+1)*(level+2)
    # Remaining hit points, floored at 1: a plate ON SCREEN is a cog that is
    # still alive, whatever a 2-px fill rounds to, so this field never says
    # "dead".  Defeat is the plate VANISHING and is judged one layer up, by
    # cog_roster, which is the only thing that sees more than one frame.
    hp: int | None = None                   # max(1, round(max_hp * fraction))

    def describe(self) -> str:
        who = self.name or f"cog {self.index}"
        lvl = f"L{self.level}" if self.level is not None else "L?"
        if self.hp is not None and self.max_hp:
            return f"{who} {lvl} {self.hp}/{self.max_hp}hp"
        if self.health_fraction is not None:
            return f"{who} {lvl} {self.health_fraction:.0%}"
        return f"{who} {lvl}"


@dataclass
class ButtonsState:
    # TTR's gag menu only has PASS and RUN; FIRE/SOS are legacy fields kept
    # for API compatibility and are never populated (always absent).
    pass_visible: bool = False
    run_visible: bool = False
    fire_visible: bool = False
    fire_active: bool = False
    sos_visible: bool = False


@dataclass
class CogInfoPanel:
    """The optional top-right identity panel opened by clicking a cog's face.

    Read WITHOUT any clicking is impossible -- the panel only exists after the
    click -- so this is the identity-confirmation path: open it, read it,
    close it.  See ``read_cog_info_panel`` and ``CombatActions``.
    """

    present: bool = False
    name: str | None = None                 # snapped to task_vocab cog names
    name_confidence: float = 0.0
    level: int | None = None
    department: str | None = None            # Sellbot/Cashbot/Lawbot/Bossbot
    health_color: str | None = None
    health_fraction: float | None = None
    panel_bbox: tuple[int, int, int, int] | None = None
    close_button: tuple[int, int] | None = None    # red X, frame pixels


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
    total_gags: tuple[int, int] | None = None    # sticky-note "N / M"
    # Multi-toon battles only: our gag is locked in and the "Waiting for other
    # Toons..." box is up in place of the gag panel (see is_waiting_panel).
    waiting_for_toons: bool = False
    # v2 only: the "WHICH COG?" panel raised by a single-target gag with 2+
    # cogs.  ``analyze`` only looks for it when asked (``detect_targets=True``),
    # so a v1 run is bit-identical to what it always was -- and, since a
    # targeting frame carries no gag grid, phase is CHOOSING_TARGET whenever
    # this is present.
    target_selection: TargetSelection | None = None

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
            frac = "" if c.health_fraction is None else f" {c.health_fraction:.0%}"
            lines.append(
                f"cog {c.index}: level={c.level} "
                f"(conf {c.level_confidence:.2f}) health={c.health_color}{frac} "
                f"plate={c.plate_bbox}")
        lines.append(
            f"own_laff={self.own_laff} (conf {self.own_laff_confidence:.2f}) "
            f"party={self.party_laff}")
        b = self.buttons
        lines.append(f"buttons: PASS={b.pass_visible} RUN={b.run_visible}")
        lines.append(
            f"timer: {self.timer_seconds} (conf {self.timer_confidence:.2f})")
        if self.total_gags is not None:
            lines.append(f"total_gags: {self.total_gags[0]}/{self.total_gags[1]}")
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


# The game's own ceiling.  A cog is levels 1-12 -- v2.0 Cog HQ bosses are the
# top of it and nothing on a street comes close (TTC is 1-3, its buildings up
# to ~6).  The gate used to be 20, which is not a level the game can draw, so
# every two-digit misread the plate produced was ACCEPTED: swept over the
# frames inside recorded battle windows, 5 of 38 level reads came back **11**
# on Toontown Central streets, and ``battle_end`` events carry ``levels=[11]``
# twice in recordings/20260806-032824.
#
# Why a wrong level costs more than an abstained one, in BOTH directions:
# ``battle_report.hunt_verdict`` is deliberately LENIENT -- only a level
# actually READ below the task's floor rejects a defeat (FM-18/FM-20) -- so a
# plate misread HIGH banks a defeat the task never earned, and one misread LOW
# throws away a real one.  An unread plate is the safe answer and already has a
# path; a fabricated one does not.
MAX_COG_LEVEL = 12


def _parse_level(text: str) -> int | None:
    """Cog level (1..12) from a possibly junk-suffixed digit read.

    The metal plate's right-edge rivet occasionally reads as a trailing
    stray digit ("Level 2" -> "24"); accept the longest leading run that
    lands in the valid level range.
    """
    if not text or not text.isdigit():
        return None
    for cand in (text, text[:2], text[:1]):
        if cand.isdigit() and 1 <= int(cand) <= MAX_COG_LEVEL:
            return int(cand)
    return None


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


# WHERE the battle UI is drawn, and it is not a preference -- it is what the
# colour/size/aspect tests above cannot say (FM-68).  The gag panel and the
# "Waiting for other Toons" box are HUD blocks the game centres horizontally
# and parks in the middle band of the screen; a red-orange building fills a
# corner.  Swept over all 63 959 recorded frames the two do not overlap and
# they do not come close:
#
#   accepted blob                     |centre - 0.5|      top edge / height
#   ----------------------------------------------------------------------
#   gag panel      (7 037 blobs)      0.000 - 0.004       0.218 - 0.232
#   waiting box      (289 blobs)      0.001               0.433
#   scenery          (883 blobs)      0.055 - 0.325       0.000 - 0.068
#                                     (and one centred red railing at 0.733)
#
# The gaps are 0.037 -> 0.055 across and 0.068 -> 0.218 down, so the bounds
# below sit in open space rather than on a boundary.  Every one of the 883
# rejected blobs was inspected by eye in the states that matter: Punchline
# Place's orange façade (578, the FM-68 loop), a Toontown Central roofline
# (77, mission_state BATTLE -- the SAME failure on 2026-07-31, unnoticed at
# the time), and the reward screen's brick wall (3).  None is a gag panel.
# Both bounds hold at 16:9 as well as 4:3: the 1956x1036 multi-toon captures
# measure offset 0.001 and top 0.240.
PANEL_MAX_CENTRE_OFFSET = 0.05
PANEL_TOP_BAND = (0.15, 0.55)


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
        if abs((x + w / 2) / fw - 0.5) > PANEL_MAX_CENTRE_OFFSET:
            continue
        if not PANEL_TOP_BAND[0] <= y / fh <= PANEL_TOP_BAND[1]:
            continue
        if best is None or area > best[1]:
            best = ((x, y, w, h), area)
    return best[0] if best else None


# A "Waiting for other Toons..." box is a red rounded panel almost the same
# shade and aspect as the gag panel, so find_panel matches it.  It is told apart
# by the big white text box filling its middle: measured on TTR captures
# (2026-07-26) the largest near-white blob is 39.7% of that panel and <= 0.4% of
# every real gag panel -- a 100x margin, so the threshold is not delicate.
WAITING_WHITE_BLOB_FRACTION = 0.10


def is_waiting_panel(frame: np.ndarray, panel_bbox) -> bool:
    """Is the red panel at ``panel_bbox`` the "Waiting for other Toons" box?

    In a multi-toon battle the gag panel is replaced by this box after YOU pick,
    while the others are still choosing.  Reading it as CHOOSING is what made
    the controller decide its gag click had not registered and re-click -- onto
    the box's BACK arrow, which CANCELS the pick.  With three toons that loop
    never resolved and the stall watchdog eventually hauled the toon out of the
    fight and back to the playground.
    """
    if panel_bbox is None:
        return False
    x, y, w, h = panel_bbox
    crop = frame[y:y + h, x:x + w]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 1] < 40) & (hsv[:, :, 2] > 200)).astype(np.uint8)
    count, _labels, stats, _cent = cv2.connectedComponentsWithStats(white)
    biggest = max((int(stats[i][4]) for i in range(1, count)), default=0)
    return biggest / float(w * h) >= WAITING_WHITE_BLOB_FRACTION


# ---------------------------------------------------------------------------
# Target selection -- the "WHICH COG?" panel (v2)
#
# Captured 2026-08-06 (reference_ui/combat/2_cogs/), which is the screenshot
# COMBAT.md TODO 1 had been waiting for since the module was written.  After a
# single-target gag is picked with 2+ cogs on screen, the gag panel is replaced
# by a red panel carrying ONE orange button per cog in a horizontal row, a blue
# BACK arrow on its left and a yellow "WHICH COG?" caption.
#
# What is detected is the BUTTONS, not the panel, for two reasons.  The buttons
# are what has to be clicked, so finding them IS the answer rather than a step
# toward it; and the panel itself is not distinctive -- it measures aspect 2.93
# against the gag panel's 2.13, i.e. just outside ``find_panel``'s 1.9-2.9 band,
# so keying on it would be keying on a boundary.
#
# The button's signature is an orange rounded box CONTAINING a blue arrow.  Both
# halves are load-bearing: the panel's BACK arrow is the same blue and would be
# clicked as a target (it CANCELS the pick), and it is rejected because no
# orange box surrounds it; while orange alone is the gag pie icon, the alarm
# clock and every sunlit wall on the street.  Measured on the capture, the two
# real buttons are (296,231,78,40) and (426,231,77,40) at 800x600 -- aspect
# 1.95, fill 0.65 -- and every other orange blob in the frame is either
# near-square (the pie 0.98, the clock 0.88) or a sliver of scenery whose fill
# is under 0.05.
TARGET_BTN_HUE = (8, 27)
TARGET_BTN_SAT_MIN, TARGET_BTN_VAL_MIN = 110, 140
TARGET_BTN_W_FRAC = (0.055, 0.170)      # of frame width  (measured 0.098)
TARGET_BTN_H_FRAC = (0.038, 0.115)      # of frame height (measured 0.067)
TARGET_BTN_ASPECT = (1.30, 2.80)        # measured 1.95
TARGET_BTN_FILL_MIN = 0.40              # measured 0.65
# The blue arrow inside, as a fraction of the button's box area (measured 0.37
# for the glyph's bbox, 0.22 for its ink).
TARGET_ARROW_HUE = (96, 134)
TARGET_ARROW_SAT_MIN, TARGET_ARROW_VAL_MIN = 110, 90
TARGET_ARROW_AREA_MIN = 0.08
# Buttons sit in one horizontal row, like the cog plates they stand for.
TARGET_ROW_TOLERANCE = 0.03             # of frame height
# A LONE button is never this panel, and requiring two is what makes the
# detector safe (live 2026-08-06).  The panel exists to disambiguate BETWEEN
# cogs, so TTR does not raise it for a single cog -- a single-target gag with one
# cog fires straight away.  Over the 832 frames of the first live v2 run the
# detector fired 12 times: the 5 real ones all carried exactly two buttons at
# (296,231,78,42) and (426,231,78,42) -- the reference geometry to the pixel --
# and all 7 false ones were singletons scattered anywhere in the frame.
#
# The cost of a false positive here is not a stray click, it is a STALLED ROUND:
# ``analyze`` checks for this panel ABOVE the gag-panel branch, so a phantom
# button hides the gag grid and the machine waits for a target it will never be
# asked for.  Two of those 7 frames did have a red panel underneath.
TARGET_MIN_BUTTONS = 2
# The buttons are copies of one UI widget, so they measure the same; a pair that
# does not agree is two unrelated things that happened to line up.  BOTH
# dimensions, because scenery pairs off often enough on one alone: the real pair
# is 78x40 and 77x40, and a survivor of the width test measured 88x36 beside
# 94x59.  Generous because a JPEG-compressed frame moves an edge.
TARGET_SIZE_AGREEMENT = 0.25
# ...and the row they form is a CENTRED HUD BLOCK, the same thing FM-68 had to
# teach ``find_panel`` about a red rectangle.  Swept over all 188 645 recorded
# frames -- none of which any bot could have reached the real panel in, since v1
# runs from every multi-cog battle -- the two-button rule alone leaves 19 false
# positives, and every one of them is a pair sitting against a frame edge, in
# the bottom strip, or spanning the whole screen.  The real row is centred to
# within 0.0006 of frame width, sits at 0.385 of frame height, and spans 0.26.
TARGET_ROW_CENTRE_MAX = 0.08        # |row centre - 0.5|, of frame width
TARGET_ROW_BAND = (0.15, 0.60)      # button top, of frame height
TARGET_ROW_SPAN_MAX = 0.62          # row width, of frame width (panel is 0.64)


@dataclass
class TargetSelection:
    """The post-gag "WHICH COG?" panel: one button per targetable cog.

    ``buttons`` are the orange button boxes sorted LEFT TO RIGHT, which is the
    same order ``read_cogs`` returns the roster in, so index i selects cog i.
    ``points`` are their centres in frame pixels -- what ``CombatActions``
    clicks.  ``back_button`` is the blue BACK arrow (cancels the pick) when it
    was found; it is never required, since a panel is proven by its buttons.
    """

    present: bool = False
    buttons: list[tuple[int, int, int, int]] = field(default_factory=list)
    points: list[tuple[int, int]] = field(default_factory=list)
    back_button: tuple[int, int] | None = None

    @property
    def count(self) -> int:
        return len(self.points)

    def point_for(self, index: int) -> tuple[int, int] | None:
        """Click point for roster index ``index``, or None if out of range."""
        if index is None or not (0 <= int(index) < len(self.points)):
            return None
        return self.points[int(index)]


def _target_row(boxes):
    """Keep the largest horizontal ROW of candidate buttons.

    The panel lays its buttons out in one row, so anything on another row is
    something else that happened to be an orange box with a blue thing in it.
    Same rule and the same reason as :func:`_one_plate_row`.
    """
    if len(boxes) < 2:
        return boxes
    rows: list[list] = []
    for box in sorted(boxes, key=lambda b: b[1]):
        for row in rows:
            if abs(box[1] - row[0][1]) <= max(4, box[3]):
                row.append(box)
                break
        else:
            rows.append([box])
    return max(rows, key=lambda r: (len(r), -r[0][1]))


def _agreeing_sizes(boxes):
    """Keep the largest group of boxes that agree on BOTH width and height.

    The buttons are copies of one UI widget, so they measure the same; a pair
    that does not agree is two unrelated things that happened to share a row.
    """
    if len(boxes) < 2:
        return boxes
    best: list = []
    for anchor in boxes:
        group = [b for b in boxes
                 if abs(b[2] - anchor[2]) <= TARGET_SIZE_AGREEMENT * anchor[2]
                 and abs(b[3] - anchor[3]) <= TARGET_SIZE_AGREEMENT * anchor[3]]
        if len(group) > len(best):
            best = group
    return best


def _row_is_a_hud_block(boxes, fw: int, fh: int) -> bool:
    """Is this button row where a centred HUD panel would put one?

    The same question FM-68 had to make ``find_panel`` ask, for the same reason:
    colour and size alone pair up scenery often enough to matter, and WHERE is
    what scenery cannot fake.  See the constants for the measurement.
    """
    left = min(b[0] for b in boxes)
    right = max(b[0] + b[2] for b in boxes)
    span = right - left
    if span > TARGET_ROW_SPAN_MAX * fw:
        return False
    if abs((left + right) / 2.0 / fw - 0.5) > TARGET_ROW_CENTRE_MAX:
        return False
    top = min(b[1] for b in boxes) / float(fh)
    return TARGET_ROW_BAND[0] <= top <= TARGET_ROW_BAND[1]


def detect_target_selection(frame: np.ndarray) -> TargetSelection:
    """Find the "WHICH COG?" target buttons, left to right.

    Returns ``TargetSelection(present=False)`` when the panel is not up.  See
    the calibration note above for why this keys on the buttons rather than on
    the panel, and why the orange box AND the blue arrow are both required.
    """
    fh, fw = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h_, s_, v_ = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    orange = ((h_ >= TARGET_BTN_HUE[0]) & (h_ <= TARGET_BTN_HUE[1])
              & (s_ >= TARGET_BTN_SAT_MIN)
              & (v_ >= TARGET_BTN_VAL_MIN)).astype(np.uint8)
    blue = ((h_ >= TARGET_ARROW_HUE[0]) & (h_ <= TARGET_ARROW_HUE[1])
            & (s_ >= TARGET_ARROW_SAT_MIN)
            & (v_ >= TARGET_ARROW_VAL_MIN))
    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(orange)
    boxes: list[tuple[int, int, int, int]] = []
    for i in range(1, n):
        x, y, w, h, area = (int(t) for t in stats[i])
        if not (TARGET_BTN_W_FRAC[0] * fw <= w <= TARGET_BTN_W_FRAC[1] * fw):
            continue
        if not (TARGET_BTN_H_FRAC[0] * fh <= h <= TARGET_BTN_H_FRAC[1] * fh):
            continue
        if not (TARGET_BTN_ASPECT[0] <= w / max(h, 1) <= TARGET_BTN_ASPECT[1]):
            continue
        if area < TARGET_BTN_FILL_MIN * w * h:
            continue
        # The arrow: a blue blob INSIDE the box.  Without this the alarm clock's
        # gold rim and the gag pie pass, and so does the BACK arrow's own
        # surround on some backgrounds.
        inner = blue[y:y + h, x:x + w]
        if inner.size == 0 or inner.sum() < TARGET_ARROW_AREA_MIN * w * h:
            continue
        boxes.append((x, y, w, h))
    boxes = _target_row(boxes)
    boxes = _agreeing_sizes(boxes)
    if len(boxes) < TARGET_MIN_BUTTONS:
        return TargetSelection(present=False)
    if not _row_is_a_hud_block(boxes, fw, fh):
        return TargetSelection(present=False)
    boxes.sort(key=lambda b: b[0])
    points = [(b[0] + b[2] // 2, b[1] + b[3] // 2) for b in boxes]
    return TargetSelection(present=True, buttons=boxes, points=points,
                           back_button=_target_back_button(blue, boxes, fw, fh))


def _target_back_button(blue: np.ndarray, boxes, fw: int, fh: int):
    """The blue BACK arrow: a blue blob LEFT of and BELOW the button row.

    Best-effort -- nothing requires it, and it is only ever clicked to abandon
    a target pick the machine no longer has an action for.
    """
    if not boxes:
        return None
    row_y = boxes[0][1] + boxes[0][3]
    left_x = boxes[0][0]
    n, _lab, stats, cent = cv2.connectedComponentsWithStats(
        blue.astype(np.uint8))
    best = None
    for i in range(1, n):
        x, y, w, h, area = (int(t) for t in stats[i])
        if area < 0.0015 * fw * fh or y < row_y:
            continue
        if x + w > left_x:              # must sit left of the first button
            continue
        if best is None or area > best[1]:
            best = ((int(cent[i][0]), int(cent[i][1])), area)
    return best[0] if best else None


def _bar_color(bgr: np.ndarray) -> str | None:
    """Dominant health-bar colour of a filled bar crop, or None."""
    if bgr.size == 0:
        return None
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = (hsv[:, :, 1] >= 150) & (hsv[:, :, 2] >= 120)
    if sat.mean() < 0.15:
        return None
    hh = hsv[:, :, 0][sat]
    if hh.size == 0:
        return None
    best, best_frac = None, 0.0
    for color, lo, hi in HEALTH_HUE_BANDS:
        m = (hh >= lo) & (hh <= hi)
        if color == "red":
            m = m | (hh >= 175)
        frac = float(m.mean())
        if frac > best_frac:
            best, best_frac = color, frac
    return best if best_frac >= 0.4 else None


def _health_fraction(frame: np.ndarray, bar_bbox) -> float:
    """Filled fraction of a health bar: coloured fill / (fill + empty slot).

    The depleted part of a TTR health bar is near-black inside the same dark
    frame.  Measuring the contiguous dark-empty run immediately right of the
    colour fill (past the ~3px frame border) gives the remaining fraction.
    Only full-health (green) bars appear in the reference set, so this reads
    ~1.0 there; the depleted path is encoded from standard behaviour --
    VERIFY-ON-TTR.
    """
    bx, by, bw, bh = bar_bbox
    fh, fw = frame.shape[:2]
    y0 = by + bh // 4; y1 = max(y0 + 1, by + (3 * bh) // 4)
    x0 = bx + bw + 3                       # skip the fill's right frame border
    x1 = min(fw, bx + 3 * bw)
    if x0 >= x1:
        return 1.0
    strip = frame[y0:y1, x0:x1]
    value = strip.max(axis=2)              # brightness per pixel
    col_dark = (value < 70).mean(axis=0) > 0.5    # a column that is empty slot
    empty_w = 0
    for is_dark in col_dark:
        if not is_dark:
            break
        empty_w += 1
    return float(min(1.0, bw / (bw + empty_w)))


def _grow_bar_over_empty(empty: np.ndarray, x: int, y: int, w: int, h: int,
                         fw: int) -> tuple[int, int] | None:
    """Widen a colour fill across the bar's depleted remainder.

    ``empty`` is the frame-wide "depleted bar interior" mask.  Walks out from
    both ends of the fill along the fill's own rows for as long as the columns
    read depleted, and returns the whole bar's ``(x, width)`` -- or None when
    the result is not a plausible bar width (which is also what stops a fill
    that happens to sit on a dark background from growing without bound).
    """
    rows = empty[y:y + h, :]
    if rows.size == 0:
        return None
    col_empty = rows.mean(axis=0) > HEALTH_BAR_EMPTY_ROW_FRAC
    x1 = x + w
    while x1 < fw and col_empty[x1]:
        x1 += 1
    x0 = x
    while x0 > 0 and col_empty[x0 - 1]:
        x0 -= 1
    width = x1 - x0
    if not (HEALTH_BAR_W_MIN * fw <= width <= HEALTH_BAR_W_MAX * fw):
        return None
    return x0, width


def _dedupe_bars(candidates):
    """One bar per plate: drop grown bars that overlap a bigger-fill one.

    Anti-aliasing at the fill's edge leaves a sliver of the neighbouring hue
    band, which grows into the SAME bar rectangle.  Left in, each sliver would
    become an extra ``CogState`` -- and a phantom second cog makes
    ``ThrowSquirtPolicy`` run away from a solo fight, so this is load-bearing,
    not tidiness.  Keeps the candidate with the largest fill (the true colour).
    """
    kept: list[tuple[tuple[int, int, int, int], str]] = []
    for (bx, by, bw, bh), color, _fill in sorted(
        candidates, key=lambda c: -c[2]
    ):
        clash = False
        for (kx, ky, kw, kh), _kc in kept:
            rows_overlap = by < ky + kh and ky < by + bh
            cols_overlap = min(bx + bw, kx + kw) - max(bx, kx)
            if rows_overlap and cols_overlap > 0.5 * min(bw, kw):
                clash = True
                break
        if not clash:
            kept.append(((bx, by, bw, bh), color))
    kept = _one_plate_row(kept)
    kept.sort(key=lambda t: t[0][0])
    return kept


def _one_plate_row(bars):
    """Keep a single horizontal ROW of bars -- a battle's plates are aligned.

    ``read_cogs`` is a per-bar scan precisely because 1-4 plates "line up
    horizontally", and the battle camera is fixed during CHOOSING, so every real
    bar shares a y within a few pixels.  Anything on another row is scenery that
    happened to match (street signs and greenery match the hue+size gates on a
    minority of frames -- unavoidable at this stage, and downstream the "Level"
    word rejects most of it).

    This matters because of ONE asymmetry: a stray bar does not merely add noise,
    it adds a ``CogState``, and ``ThrowSquirtPolicy`` runs away from any battle
    with 2+ cogs.  So a single phantom turns a winnable solo fight into a trip
    back to the playground.  Keeping one row makes that need TWO phantoms that
    also agree on y.

    Ties go to the topmost row: real plates float above the cog, and during
    CHOOSING the gag panel occupies the middle of the frame, so a lower "row" is
    the more likely impostor.
    """
    if len(bars) < 2:
        return bars
    rows: list[list] = []
    for bar in sorted(bars, key=lambda b: b[0][1]):
        (_x, y, _w, h) = bar[0]
        for row in rows:
            ry = row[0][0][1]
            if abs(y - ry) <= max(4, h):
                row.append(bar)
                break
        else:
            rows.append([bar])
    return max(rows, key=lambda r: (len(r), -r[0][0][1]))


def _bar_fill_fraction(frame: np.ndarray, bar_bbox) -> float:
    """Remaining health of a WHOLE-bar bbox: coloured columns / bar width.

    The companion to :func:`find_health_bars`, whose bbox spans fill +
    depleted remainder, so the fill can simply be measured inside it.  (The
    older :func:`_health_fraction` takes a FILL-only bbox and looks right for
    the empty run; it is still what ``read_cog_info_panel`` needs, since
    ``_find_bar_in`` returns a fill.)

    Sanity-checked on recordings/20260727-020833: a level-2 cog (12 hp) after
    one Fruit Pie Slice (10 dmg) measures 0.18 against the true 2/12 = 0.17.
    """
    bx, by, bw, bh = bar_bbox
    fh, fw = frame.shape[:2]
    x0, x1 = max(0, bx), min(fw, bx + bw)
    y0 = max(0, by + bh // 4)
    y1 = min(fh, max(y0 + 1, by + (3 * bh) // 4))
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return 1.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    filled = (hsv[:, :, 1] >= 150) & (hsv[:, :, 2] >= 120)
    columns = filled.mean(axis=0) > 0.5
    if columns.size == 0:
        return 1.0
    return float(min(1.0, columns.sum() / float(columns.size)))


def find_health_bars(frame: np.ndarray) -> list[tuple[tuple[int, int, int, int], str]]:
    """Cog health bars in the upper frame, whole-bar (fill + depleted).

    Returns [((x, y, w, h), color)] sorted left to right, where the bbox is the
    ENTIRE bar and ``color`` is the hue of its remaining fill.  Returning the
    whole bar keeps every plate measurement that hangs off it (the "Level N"
    search band, ``plate_bbox``) invariant as the cog takes damage -- see
    read_cogs, whose geometry is calibrated against a full-health bar.

    The fill is the only coloured thing to search for, and it shrinks with the
    cog's health (a hit takes a level-2 cog's 42x11 px green bar down to a 7x9
    px red sliver), so it is gated on HEIGHT and then grown over the depleted
    remainder.  Gating on the fill's WIDTH -- as this did until the live session
    of 2026-07-27 -- returns [] for every damaged cog, which made read_cogs
    report an empty roster from round 2 of every fight onward: the policy then
    saw no cog, returned ``retry``, and the controller blind-replayed the
    previous gag (no throw/squirt alternation, no level matching, and enough
    idle ticks to trip the 60 s stall).  It passed the reference set because
    every capture in it shows a cog at full health.
    """
    fh, fw = frame.shape[:2]
    top = frame[: int(fh * 0.5)]
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
    h_, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    sat = (s >= 150) & (v >= 120)
    empty = (v <= HEALTH_BAR_EMPTY_V_MAX) & (s <= HEALTH_BAR_EMPTY_S_MAX)
    candidates: list[tuple[tuple[int, int, int, int], str, int]] = []
    for color, lo, hi in HEALTH_HUE_BANDS:
        m = (sat & (h_ >= lo) & (h_ <= hi))
        if color == "red":
            m = m | (sat & (h_ >= 175))
        mask = m.astype(np.uint8)
        n, _labels, stats, cent = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            x, y, w, hh, area = (int(v_) for v_ in stats[i])
            if not (HEALTH_BAR_H_MIN * fh <= hh <= HEALTH_BAR_H_MAX * fh):
                continue
            if w > HEALTH_BAR_W_MAX * fw:         # the wide coloured track rows
                continue
            if area < 0.45 * w * hh:              # reasonably filled rectangle
                continue
            grown = _grow_bar_over_empty(empty, x, y, w, hh, fw)
            if grown is None:
                continue
            bx, bw = grown
            aspect = bw / max(hh, 1)
            if not (HEALTH_BAR_ASPECT_MIN <= aspect <= HEALTH_BAR_ASPECT_MAX):
                continue
            candidates.append(((bx, y, bw, hh), color, area))
    return _dedupe_bars(candidates)


def find_toon_panels(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Toon battle panels (bottom-center pale-green laff panels).

    The panels are screen-fixed UI, so unlike the cog plates (world-attached,
    they leave the frame during attack-movie camera swings) they persist
    through every battle phase — which makes them the anchor for battle-exit
    detection.  Discriminator vs street/playground grass (which defeated a
    pure green-geometry check): the panel green is PALE while grass is vivid
    — measured 2026-07-24 on the TTR references vs recorded playground
    frames: panel median S≈70–80, H≈50–52; grass median S≈153, H≈38.  A
    dialog overlay dims the scene (panel medV drops to ~96), so the V gate
    stays loose.  Returns panel bounding boxes in frame coordinates.
    """
    fh, fw = frame.shape[:2]
    y0 = int(fh * 0.80)
    x0, x1 = int(fw * 0.20), int(fw * 0.80)
    roi = frame[y0:, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    pale_green = (
        (h_ >= 40) & (h_ <= 64) & (s >= 30) & (s <= 120) & (v >= 55)
    )
    mask = pale_green.astype(np.uint8)
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(mask)
    out: list[tuple[int, int, int, int]] = []
    for i in range(1, n):
        x, y, w, hh, area = (int(v_) for v_ in stats[i])
        # One panel head ≈ 0.07–0.16 of frame width, roughly round.
        if not (0.05 * fw <= w <= 0.22 * fw):
            continue
        if not (0.05 * fh <= hh <= 0.22 * fh):
            continue
        aspect = w / max(hh, 1)
        if not (0.55 <= aspect <= 2.2):
            continue
        if area < 0.35 * w * hh:
            continue
        # Laff-badge check: other toons' pale-green CHAT BUBBLES / nametags
        # in the bottom band pass every gate above (measured FP source,
        # 2026-07-24).  The panel's laff badge is white-on-DARK — a large
        # contiguous dark blob (~"18/18" rounded rect) — while bubble text
        # is thin dark strokes on light.  Require the largest connected
        # dark component inside the box to be badge-sized.
        box = roi[y:y + hh, x:x + w]
        # V<=110: the badge/head navy sits at V~87-110 in daylight scenes
        # (measured on the reference), well below the pale panel green.
        dark = (
            cv2.cvtColor(box, cv2.COLOR_BGR2HSV)[:, :, 2] <= 110
        ).astype(np.uint8)
        n_d, _l, d_stats, _c = cv2.connectedComponentsWithStats(dark)
        biggest_dark = max(
            (int(d_stats[j][4]) for j in range(1, n_d)), default=0
        )
        if biggest_dark < 0.015 * w * hh:
            continue
        out.append((x + x0, y + y0, w, hh))
    out.sort(key=lambda box: box[0])
    return out


def toon_panels_present(frame: np.ndarray) -> bool:
    """Cheap positive "battle UI on screen" cue (see find_toon_panels)."""
    return bool(find_toon_panels(frame))


def read_cogs(frame: np.ndarray, suit_reader: GlyphReader,
              ui_reader: GlyphReader | None = None) -> list[CogState]:
    """Cog roster from the metal-plate health bars + "Level N" text.

    TTR draws a grey metal status plate above each cog with a portrait, dark
    "Level N" text (bold UI font) and a coloured rectangular health bar
    (green full).  The bar is the anchor; the "Level" word just above/right
    of it is the confirmation that this coloured rectangle really is a plate
    (not a stray UI element).  Designed for 1-4 cogs -- plates line up
    horizontally, so this is a per-bar scan, not fixed slots.
    """
    fh, fw = frame.shape[:2]
    dark = _blackness(frame)
    ui_reader = ui_reader or suit_reader
    cogs: list[CogState] = []
    for (bx, by, bw, bh), color in find_health_bars(frame):
        # "Level N" text sits just above the bar, left-aligned with it.
        ink_h = max(7, int(round(LEVEL_INK_PER_BAR_H * bh)))
        x0 = max(0, int(bx - 0.4 * bw)); x1 = min(fw, int(bx + 1.8 * bw))
        y0 = max(0, int(by - 3.6 * bh)); y1 = max(0, int(by - 1.1 * bh))
        band = dark[y0:y1, x0:x1]
        word_score, word_box = 0.0, None
        if band.size:
            word_score, word_box = ui_reader.match_word(
                band, "Level", bright_ink=True, ink_height=ink_h)
        if word_score < 0.5 or word_box is None:
            continue        # coloured bar without a Level plate -> not a cog
        wx, wy, ww, wh = word_box
        dx0 = wx + ww
        dband = band[max(0, wy - 2):wy + wh + 3,
                     dx0:min(band.shape[1], dx0 + int(2.0 * ink_h))]
        if dband.size == 0:
            continue        # "Level" hugs the frame edge; no room for digits
        core_thresh = int(max(120, 0.72 * float(dband.max())))
        text, conf = ui_reader.read_outlined_digits(
            dband, ink_h, min_score=0.4, core_thresh=core_thresh,
            require_dark_ring=False)
        level = _parse_level(text)
        if level is None:
            conf = 0.0
        frac = _bar_fill_fraction(frame, (bx, by, bw, bh))
        # Plate bbox from bar geometry: bar is the bottom-right of the plate.
        plate = (int(bx - 1.3 * bw), int(by - 3.6 * bh),
                 int(2.6 * bw), int(5.3 * bh))
        max_hp = cog_hit_points(level)
        hp = None if max_hp is None else max(1, int(round(max_hp * frac)))
        cogs.append(CogState(
            index=len(cogs), level=level,
            level_confidence=conf if level is not None else 0.0,
            health_color=color, health_fraction=frac,
            plate_bbox=plate, bar_bbox=(bx, by, bw, bh),
            light_center=(int(bx + bw / 2), int(by + bh / 2)),
            max_hp=max_hp, hp=hp))
    for i, c in enumerate(cogs):
        c.index = i
    return cogs


def _read_badge_count(reader: GlyphReader, badge: np.ndarray, badge_h: int,
                      ) -> tuple[str, float]:
    """Read a gag count badge, voting across white-core thresholds.

    A low badge threshold with a dark-ring guard rejects icon speckle; higher
    thresholds thin the glyph to its clean white core (no ring guard needed --
    speckle is already gone) and disambiguate low-res digits ('2' vs '4' on a
    coloured cell).  Highest-confidence digit read wins.
    """
    best: tuple[str, float] = ("", 0.0)
    mx = float(badge.max() or 0)
    for factor, dark_ring in ((0.62, True), (0.72, False), (0.80, False)):
        core = min(185, int(max(140, factor * mx)))
        text, conf = reader.read_outlined_digits(
            badge, badge_h, bottom_frac=0.40, core_thresh=core,
            require_dark_ring=dark_ring)
        if text and text.isdigit() and conf > best[1]:
            best = (text, conf)
    return best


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
            btext, bconf = _read_badge_count(reader, badge, badge_h)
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
    """PASS (circle-slash) and RUN (paw) -- the only two gag-menu buttons on
    TTR.  Both are bright-blue round buttons."""
    origin = panel
    b = ButtonsState()
    b.pass_visible = _blue_frac(_rect(frame, origin, BTN_PASS)) > 0.20
    b.run_visible = _blue_frac(_rect(frame, origin, BTN_RUN)) > 0.20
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
    """Turn-timer seconds from the alarm clock, BOTTOM-right on TTR.

    UNVERIFIED-FONT: the clock digits look like Impress BT and "27" reads
    correctly on the TTR screenshot, but this has not been verified on live
    TTR across all values; treat None as "unknown".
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


def _read_n_of_m(band_gray: np.ndarray, reader: GlyphReader, ink_h: int,
                 *, hi: int = 999) -> tuple[int, int] | None:
    """Read a small "n / m" string from an ink-bright band."""
    hits = reader.detect_glyphs(
        band_gray, bright_ink=True, ink_height=ink_h, thresh=0.6, align_y=True)
    chars = [h[1] for h in hits]
    if chars.count("/") != 1:
        return None
    i = chars.index("/")
    left = "".join(c for c in chars[:i] if c.isdigit())
    right = "".join(c for c in chars[i + 1:] if c.isdigit())
    if not (left and right):
        return None
    n, m = int(left), int(right)
    vscore, _b = reader.match_word(
        band_gray, f"{n}/{m}", bright_ink=True, ink_height=ink_h)
    if vscore < 0.55 or not (0 <= n <= m <= hi):
        return None
    return n, m


def read_total_gags(frame: np.ndarray, reader: GlyphReader) -> tuple[int, int] | None:
    """Sticky-note "Total gags  N / M" (dark ink on the yellow note)."""
    fh, fw = frame.shape[:2]
    band = _blackness(_rect(frame, (0, 0, fw, fh), TOTAL_GAGS_BOX))
    ink_h = max(6, int(round(XP_INK_FRAC * _ACC_PANEL[3] / _ACC_H * fh)))
    return _read_n_of_m(band, reader, ink_h, hi=99)


# ---------------------------------------------------------------------------
# Cog info panel (optional identity-confirmation path)


def find_info_panel(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Locate the grey metal cog-info panel in the top-right quadrant.

    Appears only after clicking a cog's face/plate; identified by a large
    low-saturation grey region top-right that contains a coloured health bar.
    """
    fh, fw = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grey = ((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 110)
            & (hsv[:, :, 2] < 240)).astype(np.uint8)
    grey[:, : int(fw * 0.72)] = 0            # top-right quadrant only
    grey[int(fh * 0.6):, :] = 0
    grey = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    n, _lab, stats, _c = cv2.connectedComponentsWithStats(grey)
    best = None
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 0.02 * fw * fh:
            continue
        if h < w:                            # panel is taller than wide
            continue
        if best is None or area > best[1]:
            best = ((x, y, w, h), area)
    if best is None:
        return None
    bbox = best[0]
    # confirm: a coloured health bar somewhere inside
    if not _find_bar_in(frame, bbox):
        return None
    return bbox


def _find_bar_in(frame, bbox):
    x, y, w, h = bbox
    sub = frame[y:y + h, x:x + w]
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    sat = (hsv[:, :, 1] >= 150) & (hsv[:, :, 2] >= 120)
    for _color, lo, hi in HEALTH_HUE_BANDS:
        m = (sat & (hsv[:, :, 0] >= lo) & (hsv[:, :, 0] <= hi)).astype(np.uint8)
        nn, _l, st, _c = cv2.connectedComponentsWithStats(m)
        for i in range(1, nn):
            bw, bh = int(st[i][2]), int(st[i][3])
            if bw > 0.25 * w and 2.0 <= bw / max(bh, 1) <= 6.5:
                return (x + int(st[i][0]), y + int(st[i][1]), bw, bh)
    return None


def read_cog_info_panel(frame: np.ndarray, vision: "CombatVision | None" = None,
                        ) -> CogInfoPanel:
    """Read the top-right cog-info panel: name, level, department, health.

    Optional identity-confirmation path.  Name and department are snapped to
    the closed cog vocabulary (``task_vocab``) by whole-word template match in
    the suit font.  Returns ``CogInfoPanel(present=False)`` when the panel is
    not on screen.
    """
    vision = vision or CombatVision()
    bbox = find_info_panel(frame)
    if bbox is None:
        return CogInfoPanel(present=False)
    x, y, w, h = bbox
    dark = _blackness(frame)
    suit = vision.suit_reader
    ui = vision.ui_reader
    # name band: top ~8-22% of panel height
    name_band = dark[y + int(0.06 * h):y + int(0.20 * h), x + int(0.06 * w):x + int(0.96 * w)]
    ink_h = max(7, int(round(0.045 * h)))
    name, name_conf = _match_vocab_word(name_band, suit, ink_h, _cog_names())
    # department band: bottom ~ 82-92%
    dept_band = dark[y + int(0.80 * h):y + int(0.93 * h), x + int(0.06 * w):x + int(0.96 * w)]
    dept, _dc = _match_vocab_word(dept_band, suit, ink_h, _cog_depts())
    if dept is None and name is not None:
        dept = _dept_of(name)
    # level band: "Level: N" ~ 58-72% (suit font -- pick the reader that
    # anchors the word best, then read the digit right of it)
    lvl_band = dark[y + int(0.58 * h):y + int(0.72 * h), x + int(0.06 * w):x + int(0.96 * w)]
    level = None
    lvl_reader, ls, lb = suit, 0.0, None
    for rd in (suit, ui):
        s, b = rd.match_word(lvl_band, "Level:", bright_ink=True, ink_height=ink_h)
        if s > ls:
            lvl_reader, ls, lb = rd, s, b
    if lb is not None and ls >= 0.5:
        dx0 = lb[0] + lb[2]
        dband = lvl_band[max(0, lb[1] - 2):lb[1] + lb[3] + 3,
                         dx0:min(lvl_band.shape[1], dx0 + int(2.5 * ink_h))]
        core = int(max(120, 0.72 * float(dband.max() or 0)))
        txt, _c = lvl_reader.read_outlined_digits(
            dband, ink_h, min_score=0.4, core_thresh=core, require_dark_ring=False)
        level = _parse_level(txt)
    bar = _find_bar_in(frame, bbox)
    color = _bar_color(frame[bar[1]:bar[1] + bar[3], bar[0]:bar[0] + bar[2]]) if bar else None
    frac = _health_fraction(frame, bar) if bar else None
    # red X close button: bottom-right corner of the panel
    close = (int(x + 0.94 * w), int(y + 0.96 * h))
    return CogInfoPanel(
        present=True, name=name, name_confidence=name_conf, level=level,
        department=dept, health_color=color, health_fraction=frac,
        panel_bbox=bbox, close_button=close)


def _match_vocab_word(band, reader, ink_h, vocab):
    """Best whole-word template match of ``band`` against a word list."""
    best, best_word = 0.0, None
    for word in vocab:
        s, _b = reader.match_word(band, word, bright_ink=True, ink_height=ink_h)
        if s > best:
            best, best_word = s, word
    if best < 0.42:
        return None, best
    return best_word, best


_VOCAB_CACHE: dict = {}


def _cog_names():
    if "names" not in _VOCAB_CACHE:
        _load_vocab()
    return _VOCAB_CACHE["names"]


def _cog_depts():
    if "depts" not in _VOCAB_CACHE:
        _load_vocab()
    return _VOCAB_CACHE["depts"]


def _dept_of(name):
    if "dept_of" not in _VOCAB_CACHE:
        _load_vocab()
    return _VOCAB_CACHE["dept_of"].get(name)


def _load_vocab():
    # lazy: task_vocab must stay torch-free, so only imported on demand
    try:
        from ttbot.tasks import task_vocab as tv
        names = list(tv.COG_NAMES)
        depts = list(tv.COG_DEPTS)
        dept_of = {n: d for d, ns in tv.COGS.items() for n in ns}
    except Exception:
        names, depts, dept_of = [], [], {}
    _VOCAB_CACHE.update(names=names, depts=depts, dept_of=dept_of)


# ---------------------------------------------------------------------------
# Run-away confirmation dialog


@dataclass
class RunConfirmation:
    present: bool = False
    box_bbox: tuple[int, int, int, int] | None = None
    ok_button: tuple[int, int] | None = None
    cancel_button: tuple[int, int] | None = None


def detect_run_confirmation(frame: np.ndarray) -> RunConfirmation:
    """Detect the "Run all the way back to the playground?" dialog.

    The dialog is a large cream/light-yellow rounded box (green border),
    centered, with an OK (blue check) and Cancel (red X) button.  Detection
    keys on the centered cream box plus both buttons so the sticky note (also
    yellow, but small and top-right) cannot trigger it.
    """
    fh, fw = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    cream = ((hsv[:, :, 0] >= 24) & (hsv[:, :, 0] <= 42)
             & (hsv[:, :, 1] >= 35) & (hsv[:, :, 1] <= 150)
             & (hsv[:, :, 2] >= 195)).astype(np.uint8)
    cream = cv2.morphologyEx(cream, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _lab, stats, cent = cv2.connectedComponentsWithStats(cream)
    box = None
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 0.04 * fw * fh:
            continue
        cx = x + w / 2.0
        if not (0.3 * fw <= cx <= 0.7 * fw):        # centered horizontally
            continue
        if not (1.2 <= w / max(h, 1) <= 2.4):
            continue
        box = (x, y, w, h)
        break
    if box is None:
        return RunConfirmation(present=False)
    x, y, w, h = box
    # OK (blue) and Cancel (red) in the lower half of the box
    lo = frame[y + int(0.55 * h):y + h, x:x + w]
    lhsv = cv2.cvtColor(lo, cv2.COLOR_BGR2HSV)
    blue = ((lhsv[:, :, 0] >= 100) & (lhsv[:, :, 0] <= 120)
            & (lhsv[:, :, 1] >= 80) & (lhsv[:, :, 2] >= 90)).astype(np.uint8)
    red = (((lhsv[:, :, 0] <= 10) | (lhsv[:, :, 0] >= 170))
           & (lhsv[:, :, 1] >= 120) & (lhsv[:, :, 2] >= 100)).astype(np.uint8)
    ok = _biggest_center(blue, x, y + int(0.55 * h))
    cancel = _biggest_center(red, x, y + int(0.55 * h))
    if ok is None or cancel is None:
        return RunConfirmation(present=False)
    return RunConfirmation(present=True, box_bbox=box,
                           ok_button=ok, cancel_button=cancel)


def _biggest_center(mask, ox, oy, min_area=120):
    n, _l, stats, cent = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        if int(stats[i][4]) < min_area:
            continue
        if best is None or int(stats[i][4]) > best[0]:
            best = (int(stats[i][4]), (int(cent[i][0]) + ox, int(cent[i][1]) + oy))
    return best[1] if best else None


# ---------------------------------------------------------------------------
# Top level


class CombatVision:
    """Reusable analyzer holding the glyph caches for both game fonts.

    ``detect_targets`` turns on the v2 "WHICH COG?" reader for every analysis
    this instance performs, so the controller sets it once instead of threading
    a keyword through the tick loop.  Off by default: a v1 machine must read
    exactly what it always read.
    """

    def __init__(self, *, detect_targets: bool = False) -> None:
        self.ui_reader = GlyphReader(FONT_IMPRESS)        # toon UI text
        self.suit_reader = GlyphReader(FONT_REMINGTON)    # cog plate text
        self.detect_targets = bool(detect_targets)

    def analyze(self, frame: np.ndarray, *,
                detect_targets: bool | None = None) -> BattleState:
        if detect_targets is None:
            detect_targets = self.detect_targets
        return analyze(frame, self, detect_targets=detect_targets)


def analyze(frame: np.ndarray, vision: CombatVision | None = None,
            *, detect_targets: bool = False) -> BattleState:
    """Frame (BGR) -> BattleState.

    ``detect_targets`` additionally looks for the v2 target-selection panel;
    when it is up the phase is :data:`CHOOSING_TARGET` and there is no gag grid
    to read (the panel replaced it).
    """
    vision = vision or CombatVision()
    reader = vision.ui_reader
    state = BattleState()
    state.panel_bbox = find_panel(frame)
    state.cogs = read_cogs(frame, vision.suit_reader, vision.ui_reader)
    if detect_targets:
        targets = detect_target_selection(frame)
        if targets.present:
            # Checked FIRST, above the gag-panel branch: the target panel is red
            # too, and reading a frame with no gag grid on it as CHOOSING is how
            # the controller decides its click failed and re-clicks (which here
            # would land on BACK and cancel the pick -- the same shape of bug
            # ``is_waiting_panel`` exists to prevent).
            state.target_selection = targets
            state.panel_bbox = None
            state.phase = CHOOSING_TARGET
            own, own_conf, party = read_laff(frame, reader)
            state.own_laff, state.own_laff_confidence = own, own_conf
            state.party_laff = party
            state.timer_seconds, state.timer_confidence = read_timer(frame, reader)
            return state
    if state.panel_bbox is not None and is_waiting_panel(frame, state.panel_bbox):
        # Our gag IS chosen; the other toons are still picking. Not CHOOSING --
        # nothing to click, and the controller must not treat the still-red
        # screen as a click that failed to register.
        state.waiting_for_toons = True
        state.panel_bbox = None
        state.phase = IN_BATTLE_WAITING
    elif state.panel_bbox is not None:
        state.phase = CHOOSING
        state.tracks = read_grid(frame, state.panel_bbox, reader)
        state.buttons = read_buttons(frame, state.panel_bbox)
        state.total_gags = read_total_gags(frame, reader)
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
                ("PASS", BTN_PASS, state.buttons.pass_visible),
                ("RUN", BTN_RUN, state.buttons.run_visible)):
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
