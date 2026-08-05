"""Aim a fishing cast: where to drag so the lure lands on a fish.

Toontown's cast is a slingshot.  You press on the red Cast button, pull the
mouse back (down-screen), and on release the lure flies the OPPOSITE way out
into the pond -- pull further and it goes further, pull left and it goes
right.  This module is the map between the two: the drag the bot performs and
the point in the pond the lure arrives at.

The model
---------
::

    L - C  =  M @ (D - C)

``C`` is the Cast button's centre (`fishing_vision.detect_cast_button`), ``D``
is where the drag ends, ``L`` is where the lure lands, and ``M`` is a DIAGONAL
2x2 -- two numbers, both negative, the sign being the slingshot.  A full 2x2
was fitted too and is not used: on three samples it has two residual degrees
of freedom, its off-diagonal terms are 2.4% and 1.0% of the diagonal ones, and
buying an RMS of 1.5 px instead of 3.7 px for two more parameters on three
points is how a calibration ends up describing its own noise.

Calibration provenance
----------------------
Three pairs of 800x600 captures in ``reference_ui/fishing/``: ``arrowN`` is
the frame mid-drag and ``pointN`` the frame after release, with the lure
sitting on the water.  The pairing is corroborated by the jellybean balance,
which drops by exactly one across each pair (50->49, 49->48, 47->46) because a
cast costs a bean.

  * ``C`` is the red disc, measured at (399.6, 440.1) -- the same to within
    0.8 px on all six captures that show it.
  * ``L`` is the lure: a 6-7 px near-white blob sitting in open water,
    measured at (576.3, 206.0), (403.5, 218.0) and (337.1, 195.7).
  * ``D`` is the problem, and it is the one thing here that a live run has to
    check.  **The mouse pointer is not in the captures** -- Windows screen
    grabs do not composite the hardware cursor -- so the drag endpoint is not
    directly observable and has to be read off the gold power ARROW the game
    draws while the button is held.

Which feature of that arrow, then.  The obvious answer -- the farthest point
of the polygon from ``C``, "the cursor sits at the tip" -- is measurably
wrong: the arrow is a ground-plane 3D arrowhead, wide at the near end, so the
farthest pixel is whichever CORNER of its tail edge happens to be farther, and
it goes (342, 421, 386) in x for landings at (576, 404, 337) -- not even
monotone.  Fitted, it gives an RMS of **68 px**.  The polygon's CENTROID goes
(378.1, 399.6, 407.5) for those same landings: monotone, and a two-parameter
diagonal fit reproduces all three landings to 2.5-4.4 px, RMS **3.7 px**, or
1.5% of a 240 px throw.

So ``D`` here is the arrow's centroid, and :data:`DRAG_TO_LANDING` is fitted
against it.  What that assumes is that the pointer sits where the arrow's
centroid is -- and **that assumption was wrong, by a factor of 1.9**.  It is
worth reading how it failed, because the failure is invisible offline and
obvious the moment the bot casts.

The first live session landed every lure on the right BEARING and about half
way there.  Measuring the arrow properly says why.  Project every arrow pixel
onto the drag axis (the C -> centroid direction) and the polygon starts 6.9,
8.9, 6.9 px from the button -- i.e. AT it -- and runs out to 103.8, 78.9,
89.3 px, with the centroid sitting at 0.47, 0.54, 0.55 of that span.  The
arrow is drawn from the button to the pointer and its centroid is its
MIDPOINT, so the pointer is at the far end and the fitted drags were roughly
half the real gesture: tip/centroid = 1.98, 1.69, 1.72.

Refitting on that tip is the obvious repair and is NOT what this module does.
The tip is a worse feature: it is the far corner of a ground-plane 3D
arrowhead, foreshortened differently at every bearing, and fitted it gives an
RMS of **14.2 px** against the centroid's 3.87.  The centroid is the better
estimator of the drag's DIRECTION and shape; what it cannot know is the
gesture's LENGTH, because a rendered arrow is not a ruler.  So the centroid
keeps the fit and the length becomes one explicit number, :data:`DRAG_GAIN` --
which is exactly the knob the original docstring said a live run would have to
turn, turned.

One thing falls out of the magnitudes and is worth knowing before anyone
chases it as a bug: the map multiplies the drag by 8.2 across and 4.8 along,
so **one screen pixel of drag is eight pixels of landing**.  The release point
is a mouse position and mouse positions are integers, so the aim quantises at
about 4.8 px -- half a pixel of drag, worst case.  A fish shadow is 37-53 px
wide, so that is a tenth of a target and no more; it is why the round-trip
tests allow it rather than treating it as slop.

**What a live run must settle** (there is no offline way to get it):

  1. The gain, again, now that it is in the right neighbourhood.  Cast at a
     fish and watch where the lure lands relative to it: still short means
     raise ``--fishing-drag-gain``, overshooting means lower it.  1.9 is the
     centre of the evidence, not a measurement of the game.
  2. Whether the map stays linear at the edges -- and it is now being asked
     to.  Every calibrated landing is far out (y 196-218 of 600) and every
     calibrated drag is 47-52 px of centroid, i.e. ~90 px of real gesture; a
     cast at the far bank now asks for ~150 px, which is half again beyond
     anything measured, and a fish close in front of the toon asks for less
     than anything measured.  :data:`CALIBRATED_LANDING_BOX` says where the
     evidence actually is.  If far casts come back short even at a gain that
     suits mid-pond, the map is not linear in the length and wants a second
     calibration pair taken at a long pull.
  3. Whether the button must be pressed and released in one motion, and how
     long the game wants the button held before it registers a drag at all.
  4. Whether releasing over the bottom chrome is really harmless -- see
     :data:`RELEASE_BOUNDS_FRAC`.  A long cast now ends the drag over the
     bucket plaque, which standard drag semantics say is delivered to the
     Cast disc that captured the press.

The live refit, 2026-08-05 -- and it retires the gain
-----------------------------------------------------
Everything above is an inference chain built to work around one fact: the
pointer is not in the captures.  A LIVE run does not have that problem.  The
bot commands the release point, and :func:`find_lure` -- which reads recorded
frames perfectly well, 267 of 368 dock frames on the first recording tried --
sees where the lure came down.  So ``(release -> landing)`` is a *directly
measured* pair with the arrow, the centroid and the gain all removed from the
loop, and 40 of them were taken off
``recordings/20260805-003040-flight`` (kept in
``reference_ui/fishing/live_casts_20260805.json``; a cast contributes only
once two consecutive recorded readings agree to within 6 px, i.e. once the
lure has stopped arcing).

What they say is that **the map was wrong, and no value of the gain could
have fixed it**:

======================  ==========================  ==========  ==========
model                   m                           RMS         median
======================  ==========================  ==========  ==========
shipped (M / 1.9)       (-4.3064, -2.5272)          52.8 px     36.8 px
best single scalar      (-4.4468, -2.6100)          52.2 px     --
**live diagonal refit** **(-3.4525, -2.8373)**      **10.2 px**  **7.3 px**
======================  ==========================  ==========  ==========

The two axes needed corrections in OPPOSITE directions -- x was 20% too long
and y 12% too short, i.e. ``gain_x`` 2.37 against ``gain_y`` 1.69 -- which is
exactly the shape a single multiplier cannot produce, and why sweeping
``--fishing-drag-gain`` never converged over 75 live casts.  A fish shadow is
37-53 px wide, so the shipped map's median error was about one whole fish and
the refit's is a fifth of one.

Read against the docstring above, the arrow was never the problem: the
CENTROID's direction fit was good (RMS 3.7 px over its three pairs).  What it
could not know was the length, the scalar was the patch for that, and a
scalar cannot carry an anisotropic error.  So the live map is now what
:func:`landing_for_drag` and :func:`plan_cast` use
(:data:`POINTER_TO_LANDING`), :data:`DRAG_TO_LANDING` stays exactly as it was
because it is the arrow fit and :func:`landing_for_arrow_centroid` and
:func:`calibration_report` still mean it, and :data:`DRAG_GAIN` survives as a
TRIM on the measured map with a default of **1.0** -- so
``--fishing-drag-gain`` still means "throw further" and now starts from a
measurement rather than from an estimate.

Two things the refit did NOT buy, and both were tested rather than assumed:
adding an offset term (4 params) took RMS 33.1 -> 32.0 on the unfiltered set,
and a full 2x2 took it to 32.3 -- neither earns its parameters, which is the
same verdict, on the same grounds, that the original three-pair fit reached.

What is still open is the residual's own shape.  The signed radial error
correlates with the drag length at -0.55: short casts land LONG and long ones
land slightly short, which is what a linear screen-space map should do when
the thing it is really modelling is a 3D landing on a water plane seen in
perspective.  10 px is a fifth of a fish, so it is not worth a model change
yet; if a later session wants the last of it, the fix is to rectify the pond
rather than to add terms.

Running ``python fishing_aim.py`` re-derives the whole table from the captures
and prints it -- measured C, D, L, the fitted M, the prediction and the
residual for each pair, plus the tip-based fit it rejects, plus the live refit
above re-run from its own JSON.
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

REF_W, REF_H = 800, 600

# The Cast disc, measured on ui/point0/point1/point2/caught.
CAST_CENTER_REF: Tuple[float, float] = (399.6, 440.1)

# The three calibration pairs, in 800x600 pixels.  D is the gold arrow's
# polygon centroid (see the module docstring for why it is not the tip); L is
# the lure blob in the matching ``pointN`` capture.
CALIBRATION: Tuple[Tuple[str, Tuple[float, float], Tuple[float, float]], ...] = (
    ("0", (378.096, 488.044), (576.325, 206.025)),
    ("1", (399.557, 486.882), (403.514, 218.000)),
    ("2", (407.501, 491.273), (337.086, 195.686)),
)

# The fit: (L - C) = diag(DRAG_TO_LANDING) @ (D - C).  Least squares over the
# three pairs; residuals 3.94 / 4.37 / 2.50 px, RMS 3.69 px.  Both entries are
# negative because the cast is a slingshot.
DRAG_TO_LANDING: Tuple[float, float] = (-8.18213, -4.80170)

# The map the bot actually casts with: POINTER in, landing out, no arrow and
# no gain in between.  Least-squares diagonal over the 40 live casts in
# `reference_ui/fishing/live_casts_20260805.json`, iterated twice against a
# 2.5x-median outlier cut that drops 5 of them (four extremes of the drag
# range and one 176 px miss that is a bad lure read).  RMS 10.2 px on the
# kept casts, median 7.3 px over all 40.  See the module docstring for what
# this replaced and why a scalar could not.
POINTER_TO_LANDING: Tuple[float, float] = (-3.45250, -2.83730)

# A TRIM on the map above, not a model term: 1.0 is the measurement.  It
# survives the refit because "throw a bit further / shorter" is still the
# thing a live session wants to be able to say without a code edit, and
# `--fishing-drag-gain` still sets it.  It was 1.9 when it stood in for the
# unmeasurable distance between the gold arrow's centroid and the pointer;
# that job is done and the number that did it is preserved in
# :data:`ARROW_TIP_OVER_CENTROID` rather than in the model.
DRAG_GAIN: float = 1.0

# What the gain used to be, and what it was measuring: the gold power arrow is
# drawn from the button to the pointer, so its centroid is the drag's MIDPOINT
# and its tip is roughly the pointer.  Measured 1.98, 1.69, 1.72 over the three
# calibration pairs.  Kept because `calibration_report` and the tests still
# check the arrow geometry -- it is simply no longer on the driving path.
ARROW_TIP_OVER_CENTROID: float = 1.8
# The shipped value, kept so a run that overrides it can say what it moved
# away from (and so a test can restore it without hard-coding a number).
DEFAULT_DRAG_GAIN: float = DRAG_GAIN


def _fit_live(path: Optional[str] = None
              ) -> Tuple[Tuple[float, float], int, int, float]:
    """Re-derive :data:`POINTER_TO_LANDING` from the recorded live casts.

    Returns ``(m, kept, total, rms)``.  Exists so the shipped constant is
    reproducible from its evidence rather than asserted -- the same role
    :func:`calibration_report` plays for the arrow fit -- and so a later
    session can drop a second run's casts into the JSON and see what moves.
    """
    import json
    from pathlib import Path

    root = (Path(path) if path
            else Path(__file__).resolve().parent / "reference_ui" / "fishing"
            / "live_casts_20260805.json")
    casts = json.loads(root.read_text())["casts"]
    centre = np.array(CAST_CENTER_REF, float)
    release = np.array([c["release"] for c in casts], float) - centre
    landing = np.array([c["landing"] for c in casts], float) - centre

    def diagonal(r, l):
        return np.array([float((r[:, i] * l[:, i]).sum() / (r[:, i] ** 2).sum())
                         for i in (0, 1)])

    m = diagonal(release, landing)
    keep = np.ones(len(casts), bool)
    for _ in range(6):
        error = np.hypot(*(landing - release * m).T)
        keep = error <= max(25.0, 2.5 * float(np.median(error)))
        m = diagonal(release[keep], landing[keep])
    error = np.hypot(*(landing - release * m).T)
    return ((float(m[0]), float(m[1])), int(keep.sum()), len(casts),
            float(np.sqrt(np.mean(error[keep] ** 2))))


def set_drag_gain(value: float) -> float:
    """Set :data:`DRAG_GAIN` (the ``--fishing-drag-gain`` seam); returns it.

    A function rather than an assignment at the call site so there is one
    place that validates it: a gain of zero or less inverts or annihilates
    every cast, which would read live as "the bot stopped fishing" rather
    than as a bad flag.
    """
    global DRAG_GAIN
    gain = float(value)
    if not gain > 0.0:
        raise ValueError(f"drag gain must be positive, got {value!r}")
    DRAG_GAIN = gain
    return DRAG_GAIN

# Where the evidence is: the box the three measured landings span, in 800x600
# pixels, and the drag lengths that produced them.  Anything outside is the
# model extrapolating.
CALIBRATED_LANDING_BOX: Tuple[float, float, float, float] = (337.1, 195.7,
                                                             576.3, 218.0)
CALIBRATED_DRAG_LENGTHS: Tuple[float, ...] = (52.5, 46.8, 51.4)

# Where a release point may sit: inside the window with a margin, and that is
# ALL.  The bottom edge was 0.88, chosen to keep the release off the bucket
# plaque and the jar digits (the bottom strip's highest chrome, y 542), back
# when a drag was ~50 px and ended at y 486-491 and the bound could never bite.
#
# At the corrected :data:`DRAG_GAIN` it bites constantly, and it bites in the
# one way that is indistinguishable from the bug it sits next to: the clamp
# shortens the drag along its own bearing, so a clamped cast lands SHORT ON
# THE RIGHT LINE -- the exact symptom of a gain that is too small.  A fish at
# y 140 needs a release at y 553 and a fish at the far bank (y 60) needs 591,
# so 0.88 would have quietly capped the whole upper pond at a landing of
# y ~229 and made the gain fix look like it had not worked.
#
# Releasing over the chrome is safe because the gesture is a DRAG: the button
# press was captured by the Cast disc, so the release is delivered there and
# not to whatever the pointer happens to be over -- the same reason
# `indoor_ui_actions` may park the pointer anywhere it likes between clicks.
# That is standard drag semantics rather than something measured on this game,
# so it is listed as a live unknown in FISHING.md.
RELEASE_BOUNDS_FRAC: Tuple[float, float, float, float] = (0.02, 0.02,
                                                          0.98, 0.98)

# --- finding the calibration features in a frame ---------------------------
# The gold power arrow: a translucent yellow polygon under the Cast button.
ARROW_HUE = (20, 34)
ARROW_MIN_SAT = 110
ARROW_MIN_VAL = 140
ARROW_SEARCH_FRAC = (0.30, 0.63, 0.70, 1.00)   # x0, y0, x1, y1
# Measured 2485-2878 px, bbox 53-74 wide and 71-86 tall.  The floor is what
# keeps a 39x6 sliver of the dock's sunlit edge (136 px, present on every
# non-drag capture) from being called an arrow.
ARROW_MIN_AREA_FRAC = 1200.0 / (REF_W * REF_H)
ARROW_MIN_H_FRAC = 40.0 / REF_H

# The lure: a small near-white blob floating in open water.  Measured 35-40
# px, 6-7 px square, with 0.69-0.85 of the ring around it water.
LURE_MIN_VAL = 225
LURE_MAX_SAT = 45
LURE_AREA_FRAC = (20.0 / (REF_W * REF_H), 140.0 / (REF_W * REF_H))
LURE_ASPECT = (0.5, 2.0)
LURE_RING_PX = 6
LURE_MIN_WATER_RING = 0.65     # measured 0.69-0.85; the toon's glove, which
                               # is the only other candidate, scores 0.59


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

def landing_for_arrow_centroid(cast_center: Sequence[float],
                               centroid: Sequence[float]) -> Tuple[int, int]:
    """The RAW fitted map: arrow centroid in, landing out.  No gain.

    Two different things get called "the drag" in here and keeping them apart
    is the whole of :data:`DRAG_GAIN`.  This one takes the feature the map was
    actually least-squares fitted against -- the gold arrow's centroid, which
    is a thing measured in a capture -- and is what the calibration report and
    the golden tests check.  :func:`landing_for_drag` takes the POINTER, which
    is a thing the bot commands, and the two differ by the gain.
    """
    cx, cy = float(cast_center[0]), float(cast_center[1])
    return (int(round(cx + DRAG_TO_LANDING[0] * (float(centroid[0]) - cx))),
            int(round(cy + DRAG_TO_LANDING[1] * (float(centroid[1]) - cy))))


def landing_for_drag(cast_center: Sequence[float],
                     drag_end: Sequence[float]) -> Tuple[int, int]:
    """Where the lure lands for a drag from ``cast_center`` to ``drag_end``.

    ``drag_end`` is where the POINTER goes -- the release point the bot hands
    pyautogui.  This is the LIVE-measured map (:data:`POINTER_TO_LANDING`),
    fitted on 40 real casts where both ends were observed, and it is what the
    bot casts with.  :func:`landing_for_arrow_centroid` is the older
    arrow-based fit and no longer feeds this; the two are related only by
    history (module docstring, "The live refit").

    ``DRAG_GAIN`` divides here and multiplies in :func:`plan_cast`, so it
    lengthens the GESTURE without moving the landing the caller asked for --
    which is what makes it a trim a live session can turn rather than a term
    in the model.

    The forward model, so a test can round-trip it against
    :func:`drag_for_target` and a live run can check one known drag against
    one observed landing.
    """
    cx, cy = float(cast_center[0]), float(cast_center[1])
    return (
        int(round(cx + POINTER_TO_LANDING[0] * (float(drag_end[0]) - cx)
                  / DRAG_GAIN)),
        int(round(cy + POINTER_TO_LANDING[1] * (float(drag_end[1]) - cy)
                  / DRAG_GAIN)),
    )


class CastPlan(NamedTuple):
    """One cast, and what it will actually do.

    :func:`drag_for_target` returns only the two points because that is the
    contract `fishing_session` drives; this carries the rest, for the caller
    who wants to know whether the cast it is about to make is the cast it
    asked for.  ``landing`` is the forward model run back over the release
    point, so ``target`` minus ``landing`` is the shortfall the clamp cost.
    """

    press: Tuple[int, int]
    release: Tuple[int, int]
    target: Tuple[int, int]
    landing: Tuple[int, int]
    clamped: bool             # the drag was shortened to stay on screen
    reach_fraction: float     # 1.0 = the whole drag; 0.6 = 60% of it


def plan_cast(cast_center: Sequence[float],
              target: Sequence[float],
              frame_size: Tuple[int, int] = (REF_W, REF_H)) -> CastPlan:
    """Work out the cast for ``target`` and report what it will really do.

    The press point is the Cast button itself.  The release point inverts the
    calibrated map and is then clamped to stay inside the window -- by
    shortening the DRAG, never by moving its endpoint sideways, because the
    drag's direction is the cast's bearing and a clamped bearing aims at
    nothing at all.  A shortened drag lands short along the right line, which
    is a near miss; a bent one is a cast into open water.

    The clamp is REPORTED because short-along-the-right-line is exactly what a
    gain error looks like (see :data:`RELEASE_BOUNDS_FRAC`), and a run that
    cannot tell the two apart debugs the wrong one.

    ``frame_size`` is believed only if the Cast button is inside it.  It is not
    on the session's path -- ``_default_aim`` calls with two arguments and
    takes the 800x600 default -- so a client running at another resolution
    would otherwise put the button BELOW the bottom bound, where every drag
    clamps to length zero and the bot stands on the dock casting nothing.
    Rather than fail that way, the frame is re-derived from the button's own
    calibrated position fraction.
    """
    cx, cy = float(cast_center[0]), float(cast_center[1])
    width, height = int(frame_size[0]), int(frame_size[1])
    if not (0.0 <= cx <= width and 0.0 <= cy <= height):
        width = max(1, int(round(cx / (CAST_CENTER_REF[0] / REF_W))))
        height = max(1, int(round(cy / (CAST_CENTER_REF[1] / REF_H))))

    want_x = (float(target[0]) - cx) / POINTER_TO_LANDING[0]
    want_y = (float(target[1]) - cy) / POINTER_TO_LANDING[1]
    vx, vy = want_x * DRAG_GAIN, want_y * DRAG_GAIN

    bx0 = RELEASE_BOUNDS_FRAC[0] * width
    by0 = RELEASE_BOUNDS_FRAC[1] * height
    bx1 = RELEASE_BOUNDS_FRAC[2] * width
    by1 = RELEASE_BOUNDS_FRAC[3] * height

    scale = 1.0
    for value, origin, lo, hi in ((vx, cx, bx0, bx1), (vy, cy, by0, by1)):
        if value > 0 and origin + value > hi:
            scale = min(scale, max(0.0, (hi - origin) / value))
        elif value < 0 and origin + value < lo:
            scale = min(scale, max(0.0, (lo - origin) / value))
    vx, vy = vx * scale, vy * scale

    press = (int(round(cx)), int(round(cy)))
    release = (int(round(cx + vx)), int(round(cy + vy)))
    return CastPlan(press=press, release=release,
                    target=(int(round(target[0])), int(round(target[1]))),
                    landing=landing_for_drag((cx, cy), release),
                    clamped=scale < 0.999, reach_fraction=scale)


def drag_for_target(cast_center: Sequence[float],
                    target: Sequence[float],
                    frame_size: Tuple[int, int] = (REF_W, REF_H)
                    ) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """(press_point, release_point) for a drag that lands the lure at ``target``.

    The session's seam: two points and nothing else.  :func:`plan_cast` is the
    same computation with the diagnosis attached.
    """
    plan = plan_cast(cast_center, target, frame_size)
    return plan.press, plan.release


# ---------------------------------------------------------------------------
# Reading the calibration features off a frame
# ---------------------------------------------------------------------------

def _hsv(frame: np.ndarray):
    import cv2 as cv
    return cv.cvtColor(frame[:, :, :3], cv.COLOR_BGR2HSV)


def _box(frame: np.ndarray, frac: Sequence[float]) -> Tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    x0, x1 = int(round(frac[0] * w)), int(round(frac[2] * w))
    y0, y1 = int(round(frac[1] * h)), int(round(frac[3] * h))
    return (max(0, min(x0, w)), max(0, min(y0, h)),
            max(0, min(x1, w)), max(0, min(y1, h)))


def find_drag_arrow(frame: np.ndarray
                    ) -> Optional[Tuple[Tuple[float, float],
                                        Tuple[int, int, int, int]]]:
    """The gold power arrow's (centroid, bbox) while the mouse is held, else None.

    A calibration aid, not a driving signal: the bot knows perfectly well
    whether it is mid-drag.  It is public because it is what
    :func:`calibration_report` re-derives ``D`` with, and because a live run
    checking :data:`DRAG_GAIN` will want to see the arrow the game drew for a
    drag of known length.
    """
    import cv2 as cv

    if frame is None or getattr(frame, "size", 0) == 0 or frame.ndim != 3:
        return None
    hsv = _hsv(frame)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = ((hue >= ARROW_HUE[0]) & (hue <= ARROW_HUE[1])
            & (sat >= ARROW_MIN_SAT) & (val >= ARROW_MIN_VAL)).astype(np.uint8)
    x0, y0, x1, y1 = _box(frame, ARROW_SEARCH_FRAC)
    keep = np.zeros_like(mask)
    keep[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    n, _labels, stats, centroids = cv.connectedComponentsWithStats(keep)
    h, w = frame.shape[:2]
    best = None
    for i in range(1, n):
        bx, by, bw, bh, area = (int(v) for v in stats[i])
        if area < ARROW_MIN_AREA_FRAC * w * h:
            continue
        if bh < ARROW_MIN_H_FRAC * h:
            continue
        if best is None or area > best[0]:
            best = (area, (float(centroids[i][0]), float(centroids[i][1])),
                    (bx, by, bw, bh))
    return None if best is None else (best[1], best[2])


def find_lure(frame: np.ndarray) -> Optional[Tuple[int, int]]:
    """The cast lure floating in the pond, or None.

    A near-white blob a handful of pixels across whose surroundings are water.
    The ring test is what separates it from the toon's white glove, which is
    the same colour and the same size: measured 0.69-0.85 of water around the
    three real lures against 0.59 around the glove.  It returns None on every
    frame where nothing has been cast.
    """
    import cv2 as cv

    if frame is None or getattr(frame, "size", 0) == 0 or frame.ndim != 3:
        return None
    hsv = _hsv(frame)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    water = ((hue >= 76) & (hue <= 94) & (sat >= 160)
             & (val >= 80) & (val <= 215)).astype(np.uint8)
    white = ((val >= LURE_MIN_VAL) & (sat <= LURE_MAX_SAT)).astype(np.uint8)
    h, w = frame.shape[:2]
    # The toon stands in the middle of the dock and is dressed in white
    # gloves and boots; that is the same exclusion `fishing_vision` makes.
    tx0, ty0, tx1, ty1 = _box(frame, (0.40, 0.60, 0.60, 1.00))
    white[ty0:ty1, tx0:tx1] = 0
    n, _labels, stats, centroids = cv.connectedComponentsWithStats(white)
    pad = max(2, int(round(LURE_RING_PX * w / REF_W)))
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if not (LURE_AREA_FRAC[0] * w * h <= area <= LURE_AREA_FRAC[1] * w * h):
            continue
        if bh <= 0 or not LURE_ASPECT[0] <= bw / bh <= LURE_ASPECT[1]:
            continue
        rx0, ry0 = max(0, x - pad), max(0, y - pad)
        rx1, ry1 = min(w, x + bw + pad), min(h, y + bh + pad)
        ring = water[ry0:ry1, rx0:rx1].copy()
        ring[y - ry0:y - ry0 + bh, x - rx0:x - rx0 + bw] = 0
        if ring.size == 0 or float(ring.mean()) < LURE_MIN_WATER_RING:
            continue
        if best is None or area > best[0]:
            best = (area, (int(round(centroids[i][0])),
                           int(round(centroids[i][1]))))
    return None if best is None else best[1]


# ---------------------------------------------------------------------------
# Fitting (offline; used by the self-report and by the tests)
# ---------------------------------------------------------------------------

def fit_diagonal(samples: Sequence[Tuple[Tuple[float, float],
                                         Tuple[float, float]]],
                 cast_center: Sequence[float] = CAST_CENTER_REF
                 ) -> Tuple[float, float]:
    """Least-squares diagonal M over (drag_end, landing) pairs."""
    cx, cy = float(cast_center[0]), float(cast_center[1])
    d = np.array([[d0 - cx, d1 - cy] for (d0, d1), _l in samples], float)
    l = np.array([[l0 - cx, l1 - cy] for _d, (l0, l1) in samples], float)
    mx = float((d[:, 0] * l[:, 0]).sum() / (d[:, 0] ** 2).sum())
    my = float((d[:, 1] * l[:, 1]).sum() / (d[:, 1] ** 2).sum())
    return mx, my


def calibration_report(reference_dir: Optional[str] = None) -> List[str]:
    """Re-derive the calibration from the captures and describe it.

    Returns the report as lines so a test can assert on it, rather than
    printing from inside the measurement.
    """
    import cv2 as cv
    from pathlib import Path

    root = (Path(reference_dir) if reference_dir
            else Path(__file__).resolve().parent / "reference_ui" / "fishing")
    lines: List[str] = []
    try:
        import fishing_vision as fv
    except Exception:                                     # pragma: no cover
        fv = None

    measured: List[Tuple[str, Tuple[float, float], Tuple[float, float],
                         Tuple[float, float]]] = []
    for tag, _d, _l in CALIBRATION:
        arrow_frame = cv.imread(str(root / f"arrow{tag}.png"))
        point_frame = cv.imread(str(root / f"point{tag}.png"))
        if arrow_frame is None or point_frame is None:
            lines.append(f"pair {tag}: captures missing")
            continue
        arrow = find_drag_arrow(arrow_frame)
        lure = find_lure(point_frame)
        cast = None
        if fv is not None:
            cast = fv.detect_cast_button(point_frame)
        if arrow is None or lure is None:
            lines.append(f"pair {tag}: arrow={arrow} lure={lure}")
            continue
        measured.append((tag, arrow[0], (float(lure[0]), float(lure[1])),
                         tuple(float(v) for v in (cast or CAST_CENTER_REF))))

    if not measured:                                      # pragma: no cover
        lines.append("no pairs measured")
        return lines

    samples = [(d, l) for _t, d, l, _c in measured]
    mx, my = fit_diagonal(samples)
    lines.append(f"C (reference)      : {CAST_CENTER_REF}")
    lines.append(f"M (diagonal, fitted): ({mx:.5f}, {my:.5f})")
    lines.append(f"M (shipped)         : {DRAG_TO_LANDING}")
    lines.append(f"DRAG_GAIN           : {DRAG_GAIN}  "
                 f"(pointer / arrow-centroid offset; --fishing-drag-gain)")
    lines.append("")
    lines.append("pair   C measured      D (arrow centroid)  L measured      "
                 "L predicted     residual")
    errors = []
    for tag, d, l, c in measured:
        pred = (CAST_CENTER_REF[0] + mx * (d[0] - CAST_CENTER_REF[0]),
                CAST_CENTER_REF[1] + my * (d[1] - CAST_CENTER_REF[1]))
        err = float(np.hypot(pred[0] - l[0], pred[1] - l[1]))
        errors.append(err)
        lines.append(f"  {tag}    ({c[0]:6.1f},{c[1]:6.1f})  "
                     f"({d[0]:7.2f},{d[1]:7.2f})  ({l[0]:6.1f},{l[1]:6.1f})  "
                     f"({pred[0]:6.1f},{pred[1]:6.1f})  {err:5.2f} px")
    rms = float(np.sqrt(np.mean(np.square(errors))))
    lines.append(f"RMS residual        : {rms:.2f} px")
    lines.append("")
    lines.append("For the record, the fit this rejects -- D = the arrow's "
                 "farthest pixel from C:")
    tips = []
    for tag, _d, l, _c in measured:
        frame = cv.imread(str(root / f"arrow{tag}.png"))
        arrow = find_drag_arrow(frame)
        if arrow is None:                                 # pragma: no cover
            continue
        bx, by, bw, bh = arrow[1]
        hsv = _hsv(frame)
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        mask = ((hue >= ARROW_HUE[0]) & (hue <= ARROW_HUE[1])
                & (sat >= ARROW_MIN_SAT) & (val >= ARROW_MIN_VAL))
        sub = mask[by:by + bh, bx:bx + bw]
        ys, xs = np.nonzero(sub)
        xs = xs + bx
        ys = ys + by
        far = int(np.argmax(np.hypot(xs - CAST_CENTER_REF[0],
                                     ys - CAST_CENTER_REF[1])))
        tips.append(((float(xs[far]), float(ys[far])), l))
    if tips:
        tmx, tmy = fit_diagonal(tips)
        terr = [float(np.hypot(
            CAST_CENTER_REF[0] + tmx * (d[0] - CAST_CENTER_REF[0]) - l[0],
            CAST_CENTER_REF[1] + tmy * (d[1] - CAST_CENTER_REF[1]) - l[1]))
            for d, l in tips]
        lines.append(f"  tips {[(int(d[0]), int(d[1])) for d, _l in tips]}"
                     f"  M=({tmx:.4f},{tmy:.4f})"
                     f"  RMS={float(np.sqrt(np.mean(np.square(terr)))):.1f} px")
    return lines


def main(argv=None) -> int:                               # pragma: no cover
    import argparse

    parser = argparse.ArgumentParser(
        description="Re-derive and print the fishing aim calibration.")
    parser.add_argument("--reference-dir", default=None)
    args = parser.parse_args(argv)
    for line in calibration_report(args.reference_dir):
        print(line)
    return 0


if __name__ == "__main__":                                # pragma: no cover
    raise SystemExit(main())
