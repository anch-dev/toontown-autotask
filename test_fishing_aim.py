"""Tests for `fishing_aim`: the drag-to-landing map and its calibration.

Two halves again, and they test different things:

* the **golden** half re-derives the calibration from the three ``arrowN`` /
  ``pointN`` capture pairs and checks that the shipped :data:`DRAG_TO_LANDING`
  still reproduces the three measured landings inside the measured residual.
  If a change to `fishing_vision`'s Cast-disc reader or to this module's arrow
  and lure finders moves a feature, this is what says so.
* the **model** half needs no captures at all: the forward map, its inverse,
  the round trip, the slingshot's sign, and the clamp.

The residual to beat is 3.87 px RMS, worst pair 4.73 px.  That is the fit's
own scatter, not an accuracy claim about the game: see the module docstring
for what the calibration assumes about where the mouse pointer is, which no
offline test can check.
"""

import unittest
from pathlib import Path

import numpy as np

import fishing_aim as fa

REF = Path(__file__).resolve().parent / "reference_ui"
FISHING = REF / "fishing"

_HAVE_CV = True
try:
    import cv2 as cv
except Exception:                                        # pragma: no cover
    _HAVE_CV = False


needs_refs = unittest.skipUnless(
    _HAVE_CV and FISHING.is_dir(), "reference captures / cv2 unavailable")


def _load(path: Path):
    frame = cv.imread(str(path))
    if frame is None:
        raise unittest.SkipTest(f"missing reference capture: {path}")
    return frame


# Hand-read, before the finders were written; the lure is the small white
# circle at the end of the line and the arrow is the gold power wedge.
LURE_TRUTH = {"point0": (576, 206), "point1": (404, 218), "point2": (337, 196)}
ARROW_CENTROID_TRUTH = {"arrow0": (378.1, 488.0), "arrow1": (399.6, 486.9),
                        "arrow2": (407.5, 491.3)}

WORST_RESIDUAL_PX = 5.0
LURE_TOLERANCE = 4
CENTROID_TOLERANCE = 2.0


@needs_refs
class FeatureTests(unittest.TestCase):
    """The two things the calibration is measured off."""

    def test_the_lure_is_found_where_it_was_hand_read(self) -> None:
        for name, want in LURE_TRUTH.items():
            with self.subTest(name):
                found = fa.find_lure(_load(FISHING / f"{name}.png"))
                self.assertIsNotNone(found)
                self.assertLessEqual(abs(found[0] - want[0]), LURE_TOLERANCE)
                self.assertLessEqual(abs(found[1] - want[1]), LURE_TOLERANCE)

    def test_no_lure_before_the_cast_or_after_the_catch(self) -> None:
        """``ui`` and ``caught`` have no line in the water; the arrow frames
        are mid-drag, before the lure exists."""
        for name in ("ui", "caught", "arrow0", "arrow1", "arrow2"):
            with self.subTest(name):
                self.assertIsNone(fa.find_lure(_load(FISHING / f"{name}.png")))

    def test_the_toons_white_glove_is_not_a_lure(self) -> None:
        """It is the same colour and the same size; the water ring is not."""
        self.assertIsNone(fa.find_lure(_load(FISHING / "ui.png")))

    def test_the_power_arrow_is_found_only_mid_drag(self) -> None:
        for name in ("arrow0", "arrow1", "arrow2"):
            with self.subTest(name):
                found = fa.find_drag_arrow(_load(FISHING / f"{name}.png"))
                self.assertIsNotNone(found)
                (cx, cy), _bbox = found
                want = ARROW_CENTROID_TRUTH[name]
                self.assertLessEqual(abs(cx - want[0]), CENTROID_TOLERANCE)
                self.assertLessEqual(abs(cy - want[1]), CENTROID_TOLERANCE)

    def test_the_arrow_centroid_is_its_midpoint_not_its_tip(self) -> None:
        """Why the arrow could never have measured the drag's LENGTH.

        Project the arrow onto its own drag axis: it starts AT the button and
        the centroid lands mid-span, so the pointer -- the far end -- is
        roughly twice as far out as the feature the arrow map is fitted
        against.  Fitting the centroid and then dragging to it is what made
        the first live casts land half way.

        This is no longer on the driving path: the pointer's real distance out
        stopped being an inference the moment a live run measured
        (release -> lure) directly (:data:`fishing_aim.POINTER_TO_LANDING`).
        The geometry is still true and still worth pinning, so the assertion
        now checks it against :data:`ARROW_TIP_OVER_CENTROID`, which is what
        it was always measuring, rather than against ``DRAG_GAIN``, which has
        become a trim on a different map.
        """
        ratios = []
        for name in ("arrow0", "arrow1", "arrow2"):
            frame = _load(FISHING / f"{name}.png")
            found = fa.find_drag_arrow(frame)
            self.assertIsNotNone(found)
            (cx, cy), (bx, by, bw, bh) = found
            hsv = cv.cvtColor(frame[:, :, :3], cv.COLOR_BGR2HSV)
            hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            mask = ((hue >= fa.ARROW_HUE[0]) & (hue <= fa.ARROW_HUE[1])
                    & (sat >= fa.ARROW_MIN_SAT) & (val >= fa.ARROW_MIN_VAL))
            sub = np.zeros_like(mask)
            sub[by:by + bh, bx:bx + bw] = mask[by:by + bh, bx:bx + bw]
            ys, xs = np.nonzero(sub)
            pts = np.stack([xs, ys], 1).astype(float)
            origin = np.array(fa.CAST_CENTER_REF, float)
            axis = np.array([cx, cy], float) - origin
            unit = axis / np.linalg.norm(axis)
            proj = (pts - origin) @ unit
            near, far = float(proj.min()), float(proj.max())
            centroid = float(axis @ unit)
            with self.subTest(name):
                # It starts at the button (measured 6.9, 8.9, 6.9 px out).
                self.assertLess(near, 12.0)
                # ...and the centroid is the middle of the span, not the end.
                self.assertAlmostEqual((centroid - near) / (far - near), 0.5,
                                       delta=0.1)
            ratios.append(far / centroid)
        # Measured 1.98, 1.69, 1.72.
        self.assertTrue(all(1.5 <= r <= 2.2 for r in ratios), ratios)
        self.assertAlmostEqual(float(np.mean(ratios)),
                               fa.ARROW_TIP_OVER_CENTROID, delta=0.25)

    def test_no_power_arrow_when_the_mouse_is_not_held(self) -> None:
        for name in ("ui", "point0", "point1", "point2", "caught",
                     "fisherman_dialogue"):
            with self.subTest(name):
                self.assertIsNone(
                    fa.find_drag_arrow(_load(FISHING / f"{name}.png")))


@needs_refs
class CalibrationTests(unittest.TestCase):
    """The shipped map against the captures it was fitted on."""

    def test_the_shipped_map_reproduces_every_measured_landing(self) -> None:
        """The RAW map against the feature it was fitted on: arrow centroids.

        Deliberately not `landing_for_drag`, which takes the POINTER and so
        applies the gain -- feeding it a centroid asks it the wrong question
        and it answers a cast 1.9x shorter than the one the capture shows.
        """
        for tag, centroid, landing in fa.CALIBRATION:
            with self.subTest(tag):
                got = fa.landing_for_arrow_centroid(fa.CAST_CENTER_REF,
                                                    centroid)
                err = float(np.hypot(got[0] - landing[0], got[1] - landing[1]))
                self.assertLessEqual(err, WORST_RESIDUAL_PX,
                                     f"pair {tag}: {got} vs {landing}")

    def test_the_pointer_map_and_the_arrow_map_are_different_maps(self) -> None:
        """The two entry points answer different questions and must not be swapped.

        `landing_for_arrow_centroid` takes a feature measured in a capture;
        `landing_for_drag` takes the point the bot hands pyautogui.  They were
        once the same map with a scalar between them, and are now two separate
        fits with separate evidence -- so the thing worth pinning is that
        feeding a centroid to the pointer map still under-throws badly, which
        is the mistake the split exists to prevent.
        """
        centroid = fa.CALIBRATION[0][1]
        raw = fa.landing_for_arrow_centroid(fa.CAST_CENTER_REF, centroid)
        as_pointer = fa.landing_for_drag(fa.CAST_CENTER_REF, centroid)
        origin = np.array(fa.CAST_CENTER_REF)
        far = np.linalg.norm(np.array(raw, float) - origin)
        near = np.linalg.norm(np.array(as_pointer, float) - origin)
        self.assertGreater(far / near, 1.4)

    def test_the_live_fit_reproduces_the_shipped_pointer_map(self) -> None:
        """:data:`POINTER_TO_LANDING` is re-derivable from its own evidence.

        The constant is 40 measured casts, not a choice, so the JSON and the
        module must not drift apart -- and a later session adding a second
        run's casts finds out here rather than live.
        """
        m, kept, total, rms = fa._fit_live()
        self.assertEqual(total, 40)
        self.assertGreaterEqual(kept, 30)
        self.assertLess(rms, 15.0)
        for got, shipped in zip(m, fa.POINTER_TO_LANDING):
            self.assertAlmostEqual(got, shipped, places=3)

    def test_the_live_map_beats_the_arrow_map_on_the_live_casts(self) -> None:
        """The reason for the refit, as a number rather than a claim.

        The old map is the arrow fit divided by the old 1.9 gain.  On the 40
        casts where both ends were observed it is out by about a fish; the
        shipped map is out by a fifth of one.
        """
        import json
        from pathlib import Path

        casts = json.loads(
            (Path(fa.__file__).resolve().parent / "reference_ui" / "fishing"
             / "live_casts_20260805.json").read_text())["casts"]
        origin = np.array(fa.CAST_CENTER_REF, float)
        release = np.array([c["release"] for c in casts], float) - origin
        landing = np.array([c["landing"] for c in casts], float) - origin
        old = np.array(fa.DRAG_TO_LANDING, float) / 1.9
        new = np.array(fa.POINTER_TO_LANDING, float)
        old_err = np.median(np.hypot(*(landing - release * old).T))
        new_err = np.median(np.hypot(*(landing - release * new).T))
        self.assertGreater(old_err, 25.0)
        self.assertLess(new_err, 12.0)
        self.assertLess(new_err * 3, old_err)

    def test_refitting_from_the_captures_agrees_with_the_shipped_map(self) -> None:
        """The finders still measure what the constants were fitted on."""
        samples = []
        for tag, _d, _l in fa.CALIBRATION:
            arrow = fa.find_drag_arrow(_load(FISHING / f"arrow{tag}.png"))
            lure = fa.find_lure(_load(FISHING / f"point{tag}.png"))
            self.assertIsNotNone(arrow)
            self.assertIsNotNone(lure)
            samples.append((arrow[0], (float(lure[0]), float(lure[1]))))
        mx, my = fa.fit_diagonal(samples)
        # Within 1% of the shipped numbers; the difference is the sub-pixel
        # lure centroid the constants were fitted against.
        self.assertAlmostEqual(mx / fa.DRAG_TO_LANDING[0], 1.0, delta=0.01)
        self.assertAlmostEqual(my / fa.DRAG_TO_LANDING[1], 1.0, delta=0.01)

    def test_the_report_names_the_fit_it_rejects(self) -> None:
        lines = fa.calibration_report()
        text = "\n".join(lines)
        self.assertIn("RMS residual", text)
        self.assertIn("farthest pixel", text)
        rms = [float(l.split(":")[1].strip().split()[0])
               for l in lines if l.startswith("RMS residual")]
        self.assertEqual(len(rms), 1)
        self.assertLess(rms[0], WORST_RESIDUAL_PX)


class ModelTests(unittest.TestCase):
    """The map itself. No captures, no cv2 -- pure arithmetic."""

    C = (400.0, 440.0)

    def test_the_cast_is_a_slingshot(self) -> None:
        """Pull down and back; the lure goes up and the other way."""
        self.assertLess(fa.DRAG_TO_LANDING[0], 0)
        self.assertLess(fa.DRAG_TO_LANDING[1], 0)
        down = fa.landing_for_drag(self.C, (self.C[0], self.C[1] + 40))
        self.assertLess(down[1], self.C[1])
        left = fa.landing_for_drag(self.C, (self.C[0] - 20, self.C[1] + 40))
        self.assertGreater(left[0], self.C[0])

    def test_the_press_point_is_the_button(self) -> None:
        press, _release = fa.drag_for_target(self.C, (500, 250))
        self.assertEqual(press, (400, 440))

    # The release point is a screen pixel, and the map multiplies it by
    # (-8.18, -4.80): half a pixel of drag is 4.1 px of landing across and
    # 2.4 px along, so 4.8 px is the quantisation floor, not slop.
    QUANTISATION_PX = 4.8

    def test_inverse_then_forward_recovers_the_target(self) -> None:
        for target in ((576, 206), (404, 218), (337, 196), (250, 300),
                       (620, 260), (400, 350)):
            with self.subTest(target):
                _press, release = fa.drag_for_target(self.C, target)
                landed = fa.landing_for_drag(self.C, release)
                self.assertLessEqual(
                    float(np.hypot(landed[0] - target[0],
                                   landed[1] - target[1])),
                    self.QUANTISATION_PX)

    def test_forward_then_inverse_recovers_the_drag(self) -> None:
        for drag in ((380, 480), (400, 490), (410, 470), (395, 465)):
            with self.subTest(drag):
                landing = fa.landing_for_drag(self.C, drag)
                _press, release = fa.drag_for_target(self.C, landing)
                self.assertLessEqual(abs(release[0] - drag[0]), 1)
                self.assertLessEqual(abs(release[1] - drag[1]), 1)

    def test_a_target_needing_an_off_screen_drag_is_shortened(self) -> None:
        """Far up the pond needs a long pull; the strip at the bottom is the
        limit, and the drag is shortened along its own line rather than bent."""
        target = (200, -400)
        _press, release = fa.drag_for_target(self.C, target, (800, 600))
        self.assertLessEqual(release[1], fa.RELEASE_BOUNDS_FRAC[3] * 600)
        self.assertGreaterEqual(release[0], fa.RELEASE_BOUNDS_FRAC[0] * 800)
        # The clamped drag must be a SHORTENING of the drag the map asked for,
        # not a different drag: same direction, smaller length.  (It is the
        # DRAG that must stay parallel, not the landing offset -- the map is
        # anisotropic, so the two are never parallel to each other.)
        want = np.array([(200 - self.C[0]) / fa.POINTER_TO_LANDING[0],
                         (-400 - self.C[1]) / fa.POINTER_TO_LANDING[1]])
        got = np.array([release[0] - self.C[0], release[1] - self.C[1]],
                       float)
        self.assertLess(np.linalg.norm(got), np.linalg.norm(want))
        self.assertAlmostEqual(
            float(want[0] * got[1] - want[1] * got[0])
            / float(np.linalg.norm(want) * np.linalg.norm(got)), 0.0, places=2)

    def test_a_reachable_target_is_not_clamped(self) -> None:
        for target in ((576, 206), (337, 196), (404, 218)):
            with self.subTest(target):
                _press, release = fa.drag_for_target(self.C, target)
                landed = fa.landing_for_drag(self.C, release)
                self.assertLessEqual(
                    float(np.hypot(landed[0] - target[0],
                                   landed[1] - target[1])),
                    self.QUANTISATION_PX)

    def test_the_clamp_scales_with_the_frame(self) -> None:
        target = (200, -400)
        bound = fa.RELEASE_BOUNDS_FRAC[3]
        _p, small = fa.drag_for_target(self.C, target, (800, 600))
        _p, big = fa.drag_for_target((800.0, 880.0), (400, -800), (1600, 1200))
        self.assertLessEqual(small[1], bound * 600 + 1)
        self.assertLessEqual(big[1], bound * 1200 + 1)

    def test_the_gain_is_the_one_knob_a_live_run_turns(self) -> None:
        """Doubling DRAG_GAIN doubles the drag and leaves the landing alone."""
        original = fa.DRAG_GAIN
        try:
            # A mid-pond target, so neither gain runs into the clamp -- this
            # test is about the gain and nothing else.
            target = (500, 300)
            _p, one = fa.drag_for_target(self.C, target)
            first = fa.landing_for_drag(self.C, one)
            fa.set_drag_gain(original * 2.0)
            plan = fa.plan_cast(self.C, target)
            self.assertFalse(plan.clamped, "the probe target must stay free")
            two = plan.release
            self.assertAlmostEqual((two[0] - self.C[0]) / (one[0] - self.C[0]),
                                   2.0, places=1)
            second = fa.landing_for_drag(self.C, two)
            for got in (first, second):
                self.assertLessEqual(
                    float(np.hypot(got[0] - target[0], got[1] - target[1])),
                    self.QUANTISATION_PX)
        finally:
            fa.DRAG_GAIN = original

    def test_the_gain_ships_neutral_because_the_map_is_measured(self) -> None:
        """1.0 means "cast exactly what the live fit says".

        The gain used to be 1.9 because it stood in for the unmeasurable
        distance from the gold arrow's centroid out to the pointer.  Once a
        live run measured (release -> lure) directly that distance is inside
        :data:`POINTER_TO_LANDING`, and a default of anything but 1.0 would be
        a deliberate detune of a measurement.  It stays as the knob
        ``--fishing-drag-gain`` turns.
        """
        self.assertAlmostEqual(fa.DRAG_GAIN, 1.0, places=6)
        self.assertAlmostEqual(fa.DEFAULT_DRAG_GAIN, 1.0, places=6)

    def test_a_gain_that_would_kill_every_cast_is_refused(self) -> None:
        original = fa.DRAG_GAIN
        try:
            for bad in (0.0, -1.0):
                with self.subTest(bad), self.assertRaises(ValueError):
                    fa.set_drag_gain(bad)
            self.assertEqual(fa.DRAG_GAIN, original)
        finally:
            fa.DRAG_GAIN = original

    def test_the_whole_pond_is_reachable_without_clamping(self) -> None:
        """The bound that made the gain fix look like it had not worked.

        A clamped drag is shortened along its own bearing, so it lands SHORT
        ON THE RIGHT LINE -- indistinguishable from too small a gain.  At the
        old 0.88 bottom bound every fish above mid-pond clamped once the gain
        was corrected, capping the upper pond at a landing of y ~229.  The
        pond spans y 60..380 on the references; all of it must be free down
        to the far bank, where the WINDOW rather than the bound runs out.
        """
        for y in (70, 100, 140, 200, 280, 380):
            for x in (120, 400, 680):
                with self.subTest(x=x, y=y):
                    plan = fa.plan_cast(self.C, (x, y), (800, 600))
                    self.assertFalse(
                        plan.clamped,
                        f"({x},{y}) clamps to {plan.reach_fraction:.2f} and "
                        f"would land at {plan.landing}")
                    self.assertLessEqual(
                        float(np.hypot(plan.landing[0] - x,
                                       plan.landing[1] - y)),
                        self.QUANTISATION_PX)

    def test_the_far_bank_is_the_screens_limit_and_costs_almost_nothing(self):
        """The deepest cast an 800x600 client can make lands at y ~20.

        The bottom bound puts the drag's end at y 588 and the live map turns
        that into a landing at y 20 -- past the far bank (y 60 on the
        references) and past the top of the pond, so nothing castable clamps
        at all.  It moved: the arrow-derived map bottomed out at y 66, and the
        live one is steeper along y (-2.84 against -2.53), so the same gesture
        reaches further.  Below y 20 the clamp still bites, and it still says
        so, because a silently shortened cast is the failure this reporting
        exists for.
        """
        self.assertFalse(fa.plan_cast(self.C, (400, 60), (800, 600)).clamped)
        plan = fa.plan_cast(self.C, (400, 0), (800, 600))
        self.assertTrue(plan.clamped)
        self.assertLessEqual(abs(plan.landing[1] - 20), 12)
        self.assertGreater(plan.reach_fraction, 0.95)

    def test_a_clamped_cast_says_so_rather_than_silently_landing_short(self) -> None:
        plan = fa.plan_cast(self.C, (200, -400), (800, 600))
        self.assertTrue(plan.clamped)
        self.assertLess(plan.reach_fraction, 1.0)
        # ...and it reports where it will REALLY land, which is the whole point.
        self.assertGreater(plan.landing[1], -400)
        self.assertEqual(plan.target, (200, -400))

    def test_a_frame_size_the_button_cannot_be_in_is_re_derived(self) -> None:
        """Otherwise every drag clamps to length zero and the bot casts nothing.

        `fishing_session._default_aim` calls with two arguments, so the frame
        size is the 800x600 default whatever the client is really running.  A
        1600x1200 client puts the Cast button at y 880, below the 800x600
        bottom bound of 588 -- where a downward drag has no room at all.
        """
        big_c = (800.0, 880.0)
        plan = fa.plan_cast(big_c, (800.0, 400.0))      # NO frame_size passed
        self.assertFalse(plan.clamped)
        self.assertGreater(plan.release[1], big_c[1] + 10)
        press, release = fa.drag_for_target(big_c, (800.0, 400.0))
        self.assertEqual(press, (800, 880))
        self.assertNotEqual(release, press)

    def test_the_calibrated_envelope_is_stated(self) -> None:
        """Every measured landing sits inside the box the module advertises."""
        x0, y0, x1, y1 = fa.CALIBRATED_LANDING_BOX
        for _tag, _d, (lx, ly) in fa.CALIBRATION:
            self.assertTrue(x0 - 1 <= lx <= x1 + 1)
            self.assertTrue(y0 - 1 <= ly <= y1 + 1)

    def test_the_fit_is_least_squares(self) -> None:
        """Refitting the embedded pairs returns the embedded constants."""
        mx, my = fa.fit_diagonal([(d, l) for _t, d, l in fa.CALIBRATION])
        self.assertAlmostEqual(mx, fa.DRAG_TO_LANDING[0], places=3)
        self.assertAlmostEqual(my, fa.DRAG_TO_LANDING[1], places=3)


if __name__ == "__main__":                               # pragma: no cover
    unittest.main()
