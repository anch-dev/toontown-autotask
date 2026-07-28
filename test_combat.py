"""Tests for the combat API: vision (against the TTR reference screenshots),
click-region geometry, the placeholder + level-matched policies, and the
controller loop.

Calibration authority (2026-07-24): the TTR captures in
reference_ui/combat/ -- ``ttr_screenshot_accurate.png`` (in-battle gag
menu), ``cog_info_panel.png`` (identity panel) and
``run_back_to_pg_are_you_sure.png`` (run dialog).  The Realms widescreen
shots (``multicogs_multitoons_example.png``, ``multitoons_example.png``)
are kept ONLY as cross-resolution checks that the panel-relative GAG-GRID
fractions still transfer; their cog lights, button layout, timer position
and toon-panel geometry are Realms-specific and no longer match TTR, so
those elements are not asserted here (see COMBAT.md).

Ground truth was hand-verified from zoomed crops of every badge row, label
band, plate, health bar and dialog.
"""

import inspect
import os
import unittest

import numpy as np

import combat_vision as cv_mod
from combat_vision import (
    BattleState, ButtonsState, CogState, SlotState, TrackState,
    CombatVision, CHOOSING, IN_BATTLE_WAITING, NOT_IN_BATTLE, TRACKS,
    read_cog_info_panel, detect_run_confirmation, read_total_gags,
)
from combat_actions import CombatActions
from combat_policy import (
    CombatAction, SimpleTTCPolicy, ThrowSquirtPolicy,
    TOON_UP, THROW, SQUIRT,
)
from combat_controller import BattleMachine, PhaseTracker, run_battle

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "reference_ui", "combat")

TTR = os.path.join(REF, "ttr_screenshot_accurate.png")
COG_INFO = os.path.join(REF, "cog_info_panel.png")
RUN_DIALOG = os.path.join(REF, "run_back_to_pg_are_you_sure.png")
MULTICOGS = os.path.join(REF, "multicogs_multitoons_example.png")
MULTITOONS = os.path.join(REF, "multitoons_example.png")


def _analyze(path):
    import cv2
    frame = cv2.imread(path)
    assert frame is not None, path
    return cv_mod.analyze(frame, _analyze.vision)


_analyze.vision = None


def setUpModule():
    _analyze.vision = CombatVision()


# ---------------------------------------------------------------------------
# Vision: TTR accurate 800x600 screenshot (calibration-grade)


class TTRAccurateTests(unittest.TestCase):
    state: BattleState

    # hand-verified: only THROW and SQUIRT are unlocked; every other track is
    # locked (no gags).  Counts read left-to-right, None past the last owned.
    COUNTS = {
        "THROW": [0, 5, 2, None, None, None, None],
        "SQUIRT": [0, 0, 2, None, None, None, None],
    }
    CLICKABLE = {
        "THROW": [False, True, True, False, False, False, False],
        "SQUIRT": [False, False, True, False, False, False, False],
    }

    @classmethod
    def setUpClass(cls):
        cls.state = _analyze(TTR)

    def test_phase_choosing(self):
        self.assertEqual(self.state.phase, CHOOSING)

    def test_panel_bbox(self):
        self.assertEqual(self.state.panel_bbox, (54, 133, 694, 312))

    def test_track_unlock_state(self):
        unlocked = {"THROW", "SQUIRT"}
        for t in self.state.tracks:
            self.assertEqual(t.unlocked, t.name in unlocked, t.name)

    def test_xp_progress(self):
        self.assertEqual(self.state.track("THROW").xp, (123, 400))
        self.assertEqual(self.state.track("SQUIRT").xp, (112, 400))

    def test_gag_counts(self):
        for name, expected in self.COUNTS.items():
            got = [s.count for s in self.state.track(name).slots]
            self.assertEqual(got, expected, name)

    def test_clickable(self):
        for name, expected in self.CLICKABLE.items():
            got = [s.clickable for s in self.state.track(name).slots]
            self.assertEqual(got, expected, name)

    def test_active_blue_cell(self):
        # THROW slot 1 (the whole cream pie) is the one bright-blue cell
        throw = self.state.track("THROW")
        self.assertTrue(throw.slots[1].active)
        active = [(t.name, k) for t in self.state.tracks
                  for k, s in enumerate(t.slots) if s.active]
        self.assertEqual(active, [("THROW", 1)])

    def test_locked_tracks_have_no_gags(self):
        for name in ("TOON-UP", "TRAP", "LURE", "SOUND", "DROP"):
            for s in self.state.track(name).slots:
                self.assertFalse(s.occupied, name)

    def test_single_level2_cog_full_green(self):
        self.assertEqual(len(self.state.cogs), 1)
        cog = self.state.cogs[0]
        self.assertEqual(cog.level, 2)
        self.assertEqual(cog.health_color, "green")
        self.assertGreaterEqual(cog.health_fraction, 0.9)

    def test_own_laff(self):
        self.assertEqual(self.state.own_laff, (20, 20))
        self.assertGreaterEqual(self.state.own_laff_confidence, 0.5)

    def test_buttons_pass_and_run_only(self):
        b = self.state.buttons
        self.assertTrue(b.pass_visible)
        self.assertTrue(b.run_visible)
        # TTR gag menu has no FIRE / SOS
        self.assertFalse(b.fire_visible)
        self.assertFalse(b.sos_visible)

    def test_timer(self):
        self.assertEqual(self.state.timer_seconds, 27)

    def test_total_gags(self):
        self.assertEqual(self.state.total_gags, (9, 25))


# ---------------------------------------------------------------------------
# Cog plate reading (health bar + level, no clicking)


class CogPlateTests(unittest.TestCase):
    def test_reads_level_and_health_without_clicking(self):
        state = _analyze(TTR)
        self.assertEqual(len(state.cogs), 1)
        cog = state.cogs[0]
        self.assertEqual(cog.level, 2)
        self.assertEqual(cog.health_color, "green")
        self.assertIsNotNone(cog.bar_bbox)
        self.assertIsNotNone(cog.plate_bbox)

    def test_full_health_reads_near_one(self):
        cog = _analyze(TTR).cogs[0]
        self.assertGreaterEqual(cog.health_fraction, 0.9)
        self.assertLessEqual(cog.health_fraction, 1.0)


class DamagedHealthBarTests(unittest.TestCase):
    """A DAMAGED cog must still be read -- the live 2026-07-27 blindness.

    Every reference capture shows a cog at FULL health, where the bar's coloured
    fill IS the whole bar.  ``find_health_bars`` used to gate the fill on the
    bar's width, so one hit (fill down to a 7x9 px sliver on a 42x11 px bar)
    made it return [] -- ``read_cogs`` then reported an EMPTY roster from round
    2 of every real fight onward, ``ThrowSquirtPolicy`` returned ``retry``, and
    the controller blind-replayed the previous gag (no alternation, no level
    match, idle ticks toward the 60 s stall).  Measured on
    recordings/20260727-020833: 0 of 650 CHOOSING frames past round 1 parsed a
    cog; all 650 do now.

    These tests repaint the golden frame's bar to a known remaining fraction
    using the depleted-interior colour measured off that recording (HSV
    ~(8, 37, 68)), so they need no recording of their own.
    """

    FULL_BAR = (393, 102, 42, 11)      # the golden's bar, both goldens agree

    @staticmethod
    def _deplete(frame, fraction, hue):
        """Golden frame with its health bar repainted to ``fraction`` in ``hue``."""
        import cv2
        out = frame.copy()
        bx, by, bw, bh = DamagedHealthBarTests.FULL_BAR
        filled = max(1, int(round(fraction * bw)))
        patch = np.zeros((bh, bw, 3), np.uint8)
        patch[:, :filled] = (hue, 255, 230)          # remaining health
        patch[:, filled:] = (8, 37, 68)              # depleted interior
        out[by:by + bh, bx:bx + bw] = cv2.cvtColor(patch, cv2.COLOR_HSV2BGR)
        return out

    @classmethod
    def setUpClass(cls):
        import cv2
        cls.frame = cv2.imread(TTR)
        assert cls.frame is not None, TTR

    def _cogs(self, fraction, hue):
        return cv_mod.read_cogs(
            self._deplete(self.frame, fraction, hue),
            _analyze.vision.suit_reader, _analyze.vision.ui_reader)

    def test_a_hit_cog_is_still_found(self):
        # 2/12 hp on a level-2 cog: the exact case that read as "no cogs".
        cogs = self._cogs(0.17, 4)               # hue 4 = red band
        self.assertEqual(len(cogs), 1, "a damaged cog must still be one cog")
        self.assertEqual(cogs[0].health_color, "red")

    def test_level_survives_damage(self):
        # The plate geometry hangs off the bar bbox, so a shrinking bar used to
        # take the "Level N" read down with it.
        self.assertEqual(self._cogs(0.17, 4)[0].level, 2)

    def test_bar_bbox_is_the_whole_bar_not_the_fill(self):
        for fraction in (1.0, 0.5, 0.17):
            with self.subTest(fraction=fraction):
                bbox = self._cogs(fraction, 4)[0].bar_bbox
                self.assertAlmostEqual(bbox[0], self.FULL_BAR[0], delta=2)
                self.assertAlmostEqual(bbox[2], self.FULL_BAR[2], delta=3)

    def test_health_fraction_tracks_the_fill(self):
        for fraction, hue in ((0.17, 4), (0.33, 16), (0.75, 30), (1.0, 60)):
            with self.subTest(fraction=fraction):
                self.assertAlmostEqual(
                    self._cogs(fraction, hue)[0].health_fraction,
                    fraction, delta=0.12)

    def test_no_phantom_second_cog(self):
        # Anti-aliasing at the fill's edge leaves a sliver of the neighbouring
        # hue band that grows into the SAME bar; un-deduped it becomes an extra
        # CogState, and a phantom second cog makes the policy RUN from a solo
        # fight.  Every hue is checked because the sliver's band depends on it.
        for hue in (4, 16, 30, 60):
            with self.subTest(hue=hue):
                self.assertEqual(len(self._cogs(0.4, hue)), 1)


# ---------------------------------------------------------------------------
# Cog info panel (optional identity path)


class CogInfoPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        cls.panel = read_cog_info_panel(cv2.imread(COG_INFO), _analyze.vision)

    def test_present(self):
        self.assertTrue(self.panel.present)

    def test_name(self):
        self.assertEqual(self.panel.name, "Pencil Pusher")
        self.assertGreaterEqual(self.panel.name_confidence, 0.5)

    def test_level(self):
        self.assertEqual(self.panel.level, 2)

    def test_department(self):
        self.assertEqual(self.panel.department, "Bossbot")

    def test_health(self):
        self.assertEqual(self.panel.health_color, "green")

    def test_close_button_bottom_right(self):
        x, y = self.panel.close_button
        px, py, pw, ph = self.panel.panel_bbox
        self.assertGreater(x, px + 0.7 * pw)
        self.assertGreater(y, py + 0.7 * ph)

    def test_absent_on_plain_battle_frame(self):
        import cv2
        p = read_cog_info_panel(cv2.imread(TTR), _analyze.vision)
        self.assertFalse(p.present)


# ---------------------------------------------------------------------------
# Run-away confirmation dialog


class RunConfirmationTests(unittest.TestCase):
    def test_detects_dialog_with_buttons(self):
        import cv2
        rc = detect_run_confirmation(cv2.imread(RUN_DIALOG))
        self.assertTrue(rc.present)
        # OK left of Cancel, both in the lower half of a centered box
        self.assertLess(rc.ok_button[0], rc.cancel_button[0])
        bx, by, bw, bh = rc.box_bbox
        for pt in (rc.ok_button, rc.cancel_button):
            self.assertGreater(pt[0], bx)
            self.assertLess(pt[0], bx + bw)
            self.assertGreater(pt[1], by + 0.4 * bh)

    def test_ok_button_location(self):
        import cv2
        rc = detect_run_confirmation(cv2.imread(RUN_DIALOG))
        self.assertLessEqual(abs(rc.ok_button[0] - 366), 6)
        self.assertLessEqual(abs(rc.ok_button[1] - 372), 6)

    def test_not_present_in_gag_menu(self):
        import cv2
        # the yellow sticky note must not fake a run dialog
        self.assertFalse(detect_run_confirmation(cv2.imread(TTR)).present)

    def test_not_present_in_info_panel(self):
        import cv2
        self.assertFalse(detect_run_confirmation(cv2.imread(COG_INFO)).present)


# ---------------------------------------------------------------------------
# Sticky-note total gags


class TotalGagsTests(unittest.TestCase):
    def test_reads_totals(self):
        import cv2
        self.assertEqual(read_total_gags(cv2.imread(TTR), _analyze.vision.ui_reader),
                         (9, 25))
        self.assertEqual(read_total_gags(cv2.imread(COG_INFO), _analyze.vision.ui_reader),
                         (6, 25))


# ---------------------------------------------------------------------------
# Realms widescreen: cross-resolution GAG-GRID transfer only


class RealmsGridTransferTests(unittest.TestCase):
    """The panel-relative gag-grid fractions calibrated on the 800x600 TTR
    shot must still parse the ~1950x1035 Realms panels (same 2.3-ish aspect).
    Only phase + grid are asserted -- Realms cogs/buttons/timer/laff geometry
    is retired (see module docstring)."""

    def test_multicogs_grid(self):
        s = _analyze(MULTICOGS)
        self.assertEqual(s.phase, CHOOSING)
        for name in ("TOON-UP", "TRAP", "LURE", "SOUND", "DROP"):
            self.assertFalse(s.track(name).unlocked, name)
        self.assertEqual(s.track("THROW").xp, (14, 50))
        self.assertEqual([sl.count for sl in s.track("THROW").slots],
                         [4, 3, None, None, None, None, None])
        self.assertEqual(s.track("SQUIRT").xp, (59, 400))
        self.assertEqual([sl.count for sl in s.track("SQUIRT").slots],
                         [4, 0, 3, None, None, None, None])

    def test_multitoons_grid(self):
        s = _analyze(MULTITOONS)
        self.assertEqual(s.phase, CHOOSING)
        self.assertEqual(s.track("THROW").xp, (11, 50))
        self.assertEqual([sl.count for sl in s.track("THROW").slots],
                         [5, 5, None, None, None, None, None])
        self.assertEqual(s.track("SQUIRT").xp, (43, 50))
        self.assertEqual([sl.count for sl in s.track("SQUIRT").slots],
                         [10, 4, None, None, None, None, None])


# ---------------------------------------------------------------------------
# Phase detection


class PhaseTests(unittest.TestCase):
    def test_plates_without_panel_is_waiting(self):
        import cv2
        frame = cv2.imread(TTR)
        # paint over the gag panel: the cog plate above it stays visible
        frame[133:445, 54:748] = (185, 200, 210)
        state = cv_mod.analyze(frame, _analyze.vision)
        self.assertIsNone(state.panel_bbox)
        self.assertEqual(len(state.cogs), 1)
        self.assertEqual(state.phase, IN_BATTLE_WAITING)

    def test_empty_scene_is_not_in_battle(self):
        frame = np.full((600, 800, 3), 190, np.uint8)
        state = cv_mod.analyze(frame, _analyze.vision)
        self.assertEqual(state.phase, NOT_IN_BATTLE)


# ---------------------------------------------------------------------------
# Actions: grid geometry + buttons


class ActionsGeometryTests(unittest.TestCase):
    def setUp(self):
        self.actions = CombatActions(frame_size=(800, 600), dry_run=True,
                                     log=lambda *_: None)
        self.panel = self.actions.panel_bbox

    def test_expected_panel_matches_calibration(self):
        self.assertEqual(self.panel, (54, 133, 694, 312))

    def test_every_cell_point_inside_panel_and_row_band(self):
        px, py, pw, ph = self.panel
        for r in range(7):
            row_top = py + (cv_mod.GRID_Y0 + cv_mod.GRID_DY * r) * ph
            row_bottom = row_top + cv_mod.CELL_H * ph
            for k in range(7):
                x, y = self.actions.gag_cell_point(r, k)
                self.assertGreater(x, px, (r, k))
                self.assertLess(x, px + pw, (r, k))
                self.assertGreater(y, row_top, (r, k))
                self.assertLess(y, row_bottom, (r, k))

    def test_cell_point_lands_on_blue_active_cell(self):
        import cv2
        frame = cv2.imread(TTR)
        x, y = self.actions.gag_cell_point(THROW, 1)   # the blue pie cell
        cell = frame[y - 10:y + 10, x - 16:x + 16]
        self.assertGreater(cv_mod._blue_frac(cell), 0.25)

    def test_squirt_row_click_lands_below_throw_row_on_ttr(self):
        # Part B4 sanity check (throw-twice failure mode (b)): a SQUIRT command
        # must click the SQUIRT row, never fall back onto THROW. Against the TTR
        # calibration authority's DETECTED panel bbox, each squirt-row cell sits
        # exactly one grid pitch below the matching throw-row cell, same column,
        # and inside the panel -- so squirt and throw are genuinely distinct
        # click targets and alternation actually reaches different rows.
        state = _analyze(TTR)
        actions = CombatActions(frame_size=(800, 600), dry_run=True,
                                log=lambda *_: None)
        actions.set_panel_bbox(state.panel_bbox)
        px, py, pw, ph = state.panel_bbox
        for slot in range(3):
            tx, ty = actions.gag_cell_point(THROW, slot)
            sx, sy = actions.gag_cell_point(SQUIRT, slot)
            self.assertEqual(sx, tx)                    # same column
            self.assertAlmostEqual(
                sy - ty, cv_mod.GRID_DY * ph * (SQUIRT - THROW), delta=1)
            self.assertGreater(sy, ty)                  # squirt row sits lower
            self.assertGreater(sy, py)
            self.assertLess(sy, py + ph)                # still inside the panel

    def test_button_points(self):
        for name, (cx, cy) in {"pass": (624, 330), "run": (694, 330)}.items():
            x, y = self.actions.button_point(name)
            self.assertLessEqual(abs(x - cx), 2, name)
            self.assertLessEqual(abs(y - cy), 2, name)

    def test_dry_run_logs_instead_of_clicking(self):
        lines = []
        actions = CombatActions(frame_size=(800, 600), dry_run=True,
                                log=lines.append)
        actions.click_gag(4, 2)
        actions.click_pass()
        actions.click_run()
        self.assertEqual(
            len([l for l in lines if l.startswith("[dry-run] click")]), 3)

    def test_range_checks(self):
        with self.assertRaises(ValueError):
            self.actions.gag_cell_point(7, 0)
        with self.assertRaises(ValueError):
            self.actions.gag_cell_point(0, -1)

    def test_scaling_with_frame_size(self):
        big = CombatActions(frame_size=(1600, 1200), dry_run=True,
                            log=lambda *_: None)
        x, y = big.gag_cell_point(0, 0)
        sx, sy = self.actions.gag_cell_point(0, 0)
        self.assertLessEqual(abs(x - 2 * sx), 3)
        self.assertLessEqual(abs(y - 2 * sy), 3)


class RunAwayActionTests(unittest.TestCase):
    def _actions(self):
        lines = []
        return CombatActions(frame_size=(800, 600), dry_run=True,
                             log=lines.append), lines

    def test_run_ok_cancel_points(self):
        a, _ = self._actions()
        self.assertEqual(a._frame_point((366 / 800, 372 / 600)), (366, 372))

    def test_run_away_clicks_run_then_ok_when_confirmed(self):
        a, lines = self._actions()
        seen = {"n": 0}

        class _Conf:
            present = True

        def detect(_frame):
            seen["n"] += 1
            return _Conf()

        ok = a.run_away(detect=detect, grab=lambda: None, poll_delay=0)
        self.assertTrue(ok)
        clicks = [l for l in lines if "click" in l]
        self.assertTrue(any("RUN " in l or "RUN a" in l or "RUN" in l for l in clicks))
        self.assertTrue(any("OK" in l for l in clicks))

    def test_run_away_bails_when_dialog_never_appears(self):
        a, lines = self._actions()

        class _Conf:
            present = False

        ok = a.run_away(detect=lambda _f: _Conf(), grab=lambda: None,
                        retries=2, poll_delay=0)
        self.assertFalse(ok)
        self.assertFalse(any("OK" in l for l in lines))

    def test_run_away_optimistic_without_detector(self):
        a, lines = self._actions()
        self.assertTrue(a.run_away(poll_delay=0))
        self.assertTrue(any("OK" in l for l in lines))


class InfoPanelActionTests(unittest.TestCase):
    def test_open_close_clicks(self):
        lines = []
        a = CombatActions(frame_size=(800, 600), dry_run=True, log=lines.append)
        a.click_cog_face(CogState(index=0, plate_bbox=(338, 62, 109, 58)))
        a.click_info_close((789, 240))
        self.assertTrue(any("cog face" in l for l in lines))
        self.assertTrue(any("close" in l for l in lines))

    def test_open_accepts_raw_bbox(self):
        lines = []
        a = CombatActions(frame_size=(800, 600), dry_run=True, log=lines.append)
        a.click_cog_face((338, 62, 109, 58))
        self.assertTrue(any("cog face" in l for l in lines))


# ---------------------------------------------------------------------------
# Policy helpers


def _slot(count=None, active=False, occupied=None, clickable=None):
    occupied = occupied if occupied is not None else count is not None
    clickable = (clickable if clickable is not None
                 else occupied and count != 0)
    return SlotState(occupied=occupied, count=count, clickable=clickable,
                     active=active, confidence=0.9)


def _tracks(spec):
    """spec: {track_index: [counts...]} -> 7 TrackStates."""
    tracks = []
    for r in range(7):
        counts = spec.get(r)
        slots = [_slot(counts[k] if counts and k < len(counts) else None)
                 for k in range(7)]
        tracks.append(TrackState(
            name=TRACKS[r], unlocked=counts is not None, slots=slots))
    return tracks


def _cog(index, level=1, color="green"):
    return CogState(index=index, level=level, health_color=color,
                    health_fraction=1.0,
                    plate_bbox=(100 + 100 * index, 80, 90, 60))


def _state(spec, cogs, own=(100, 100), party=None):
    return BattleState(
        phase=CHOOSING, panel_bbox=(54, 133, 694, 312),
        tracks=_tracks(spec), cogs=cogs, own_laff=own,
        own_laff_confidence=0.9,
        party_laff=party if party is not None else ([own] if own else []),
        buttons=ButtonsState(pass_visible=True, run_visible=True))


class SimpleTTCPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = SimpleTTCPolicy(toonup_below=0.5)

    def test_picks_highest_damage_attack(self):
        state = _state({THROW: [3, 2], SQUIRT: [1, 1, 4]}, [_cog(0)])
        action = self.policy.choose(state)
        self.assertEqual(action.kind, "gag")
        self.assertEqual((action.track, action.slot), (SQUIRT, 2))

    def test_zero_count_slot_not_chosen(self):
        state = _state({THROW: [2, 0]}, [_cog(0)])
        action = self.policy.choose(state)
        self.assertEqual((action.track, action.slot), (THROW, 0))

    def test_targets_lowest_health_cog(self):
        cogs = [_cog(0, level=1, color="green"),
                _cog(1, level=4, color="red"),
                _cog(2, level=2, color="yellow")]
        state = _state({THROW: [5]}, cogs)
        self.assertEqual(self.policy.choose(state).target, 1)

    def test_single_cog_needs_no_target_choice(self):
        state = _state({THROW: [5]}, [_cog(0)])
        self.assertIsNone(self.policy.choose(state).target)

    def test_toonup_when_hurt_in_group(self):
        state = _state({TOON_UP: [2, 1], THROW: [5]}, [_cog(0)],
                       own=(20, 100), party=[(20, 100), (80, 80)])
        action = self.policy.choose(state)
        self.assertEqual((action.track, action.slot), (TOON_UP, 1))

    def test_pass_when_nothing_available(self):
        state = _state({}, [_cog(0)])
        self.assertEqual(self.policy.choose(state).kind, "pass")

    def test_pass_when_no_cogs(self):
        state = _state({THROW: [5]}, [])
        self.assertEqual(self.policy.choose(state).kind, "pass")


class ThrowSquirtPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = ThrowSquirtPolicy()

    def test_runs_when_multiple_cogs(self):
        state = _state({THROW: [5, 5, 5]}, [_cog(0), _cog(1)])
        self.assertEqual(self.policy.choose(state).kind, "run")

    def test_level_matched_throw_slot(self):
        # level-3 cog -> desired slot 2; all THROW slots stocked
        state = _state({THROW: [5, 5, 5, 5]}, [_cog(0, level=3)])
        action = self.policy.choose(state)
        self.assertEqual(action.kind, "gag")
        self.assertEqual((action.track, action.slot), (THROW, 2))
        self.assertIsNone(action.target)

    def test_nearest_slot_when_exact_level_missing(self):
        # level-4 cog wants slot 3, only slots 0 and 1 stocked -> slot 1
        state = _state({THROW: [5, 5]}, [_cog(0, level=4)])
        self.assertEqual(self.policy.choose(state).slot, 1)

    def test_falls_back_to_squirt(self):
        # THROW empty, SQUIRT stocked -> squirt, level-2 cog -> slot 1
        state = _state({SQUIRT: [3, 3, 3]}, [_cog(0, level=2)])
        action = self.policy.choose(state)
        self.assertEqual(action.track, SQUIRT)
        self.assertEqual(action.slot, 1)

    def test_prefers_throw_over_squirt(self):
        state = _state({THROW: [3], SQUIRT: [3, 3]}, [_cog(0, level=1)])
        self.assertEqual(self.policy.choose(state).track, THROW)

    def test_zero_count_slot_skipped(self):
        # level-2 cog wants slot 1 but it is out of stock -> nearest is slot 0
        state = _state({THROW: [3, 0]}, [_cog(0, level=2)])
        self.assertEqual(self.policy.choose(state).slot, 0)

    def test_retry_not_silent_pass_when_no_gags(self):
        # Panel up but no attack gag clickable -> retry (never a silent PASS).
        state = _state({}, [_cog(0)])
        self.assertEqual(self.policy.choose(state).kind, "retry")

    def test_retry_not_silent_pass_when_no_cogs(self):
        # A panel-up frame with no readable cog plate is a read failure.
        state = _state({THROW: [5]}, [])
        self.assertEqual(self.policy.choose(state).kind, "retry")

    def test_offset_parameter_shifts_mapping(self):
        # offset 0 -> level-1 cog maps to slot 1
        policy = ThrowSquirtPolicy(level_slot_offset=0)
        state = _state({THROW: [5, 5, 5]}, [_cog(0, level=1)])
        self.assertEqual(policy.choose(state).slot, 1)

    def test_alternates_throw_squirt_across_rounds(self):
        # Both tracks fully stocked; level-3 cog -> desired slot 2 either track.
        # Round 1 THROW, round 2 SQUIRT, round 3 THROW, round 4 SQUIRT.
        # The parity advances on commit() (the controller calls it once the gag
        # registers), NOT on choose(), so each confirmed round is committed.
        tracks = {THROW: [5, 5, 5, 5], SQUIRT: [5, 5, 5, 5]}
        seq = []
        for _ in range(4):
            a = self.policy.choose(_state(tracks, [_cog(0, level=3)]))
            self.assertEqual(a.kind, "gag")
            self.assertEqual(a.slot, 2)          # level-matched every round
            seq.append(a.track)
            self.policy.commit()                 # round confirmed
        self.assertEqual(seq, [THROW, SQUIRT, THROW, SQUIRT])

    def test_alternation_parity_survives_retry(self):
        # A retry round (grid unreadable) must NOT advance the throw/squirt
        # parity: round 1 THROW (committed), then an unreadable round (never
        # committed), then round 2 SQUIRT.  An uncommitted round leaves the
        # parity put -- this is also what a failed click does (FM-13).
        tracks = {THROW: [5, 5], SQUIRT: [5, 5]}
        self.assertEqual(
            self.policy.choose(_state(tracks, [_cog(0, level=1)])).track, THROW)
        self.policy.commit()
        self.assertEqual(
            self.policy.choose(_state({}, [_cog(0)])).kind, "retry")
        self.assertEqual(
            self.policy.choose(_state(tracks, [_cog(0, level=1)])).track, SQUIRT)

    def test_choose_does_not_advance_parity_without_commit(self):
        # A chosen-but-uncommitted gag (e.g. a click that never registered)
        # returns the SAME track on the next choose -- the throw-twice fix
        # relies on this (FM-13).
        tracks = {THROW: [5, 5], SQUIRT: [5, 5]}
        self.assertEqual(
            self.policy.choose(_state(tracks, [_cog(0, level=1)])).track, THROW)
        self.assertEqual(
            self.policy.choose(_state(tracks, [_cog(0, level=1)])).track, THROW)

    def test_falls_back_to_other_track_when_desired_empty(self):
        # Round 2 desires SQUIRT, but SQUIRT is empty -> falls back to THROW,
        # and records a fallback_reason so the deviation is explained (FM-13).
        tracks_full = {THROW: [5, 5], SQUIRT: [5, 5]}
        self.policy.choose(_state(tracks_full, [_cog(0, level=1)]))   # round1
        self.policy.commit()
        action = self.policy.choose(_state({THROW: [5, 5]}, [_cog(0, level=1)]))
        self.assertEqual(action.kind, "gag")
        self.assertEqual(action.track, THROW)
        self.assertIsNotNone(action.fallback_reason)

    def test_no_fallback_reason_on_preferred_track(self):
        tracks = {THROW: [5, 5], SQUIRT: [5, 5]}
        action = self.policy.choose(_state(tracks, [_cog(0, level=1)]))
        self.assertIsNone(action.fallback_reason)

    def test_reset_clears_parity(self):
        tracks = {THROW: [5], SQUIRT: [5]}
        self.policy.choose(_state(tracks, [_cog(0, level=1)]))        # THROW
        self.policy.commit()
        self.policy.reset()
        # After reset the next round is THROW again (parity back to 0).
        self.assertEqual(
            self.policy.choose(_state(tracks, [_cog(0, level=1)])).track, THROW)


# ---------------------------------------------------------------------------
# Controller


class PhaseTrackerTests(unittest.TestCase):
    def test_requires_consecutive_agreement(self):
        t = PhaseTracker(agreement=3)
        self.assertIsNone(t.update(CHOOSING))
        self.assertIsNone(t.update(CHOOSING))
        self.assertEqual(t.update(CHOOSING), CHOOSING)

    def test_flicker_does_not_flip_stable(self):
        t = PhaseTracker(agreement=2)
        t.update(CHOOSING); t.update(CHOOSING)
        self.assertEqual(t.stable, CHOOSING)
        t.update(NOT_IN_BATTLE)
        self.assertEqual(t.stable, CHOOSING)
        t.update(NOT_IN_BATTLE)
        self.assertEqual(t.stable, NOT_IN_BATTLE)

    def test_agreement_run_resets_on_change(self):
        t = PhaseTracker(agreement=2)
        t.update(CHOOSING)
        t.update(NOT_IN_BATTLE)
        self.assertIsNone(t.stable)


class _ScriptedVision:
    """Feeds a scripted list of phases (last one repeats)."""

    def __init__(self, phases, timer=None):
        self.phases = list(phases)
        self.timer = timer
        self.i = 0
        self.last_phase = None

    def analyze(self, _frame):
        phase = self.phases[min(self.i, len(self.phases) - 1)]
        self.i += 1
        self.last_phase = phase
        state = _state({THROW: [5]}, [_cog(0)]) if phase == CHOOSING else \
            BattleState(phase=phase)
        state.phase = phase
        if self.timer is not None and phase == CHOOSING:
            state.timer_seconds, state.timer_confidence = self.timer, 0.9
        return state


class _FakeCapture:
    w, h = 800, 600
    offset_x = offset_y = 0

    def get_screenshot(self):
        return np.zeros((600, 800, 3), np.uint8)


class _CountingActions(CombatActions):
    def __init__(self):
        super().__init__(frame_size=(800, 600), dry_run=True,
                         log=lambda *_: None)
        self.clicks = []

    def _click(self, point, label):
        self.clicks.append(label)


class ControllerTests(unittest.TestCase):
    def _run(self, phases, timer=None, agreement=2, policy=None, **kw):
        vision = _ScriptedVision(phases, timer=timer)
        actions = _CountingActions()
        # Coordinate-based exit: the F1 panel reads a position only once the
        # battle is over (phase NOT_IN_BATTLE), mirroring the real signal.
        kw.setdefault(
            "coords_probe", lambda _f: vision.last_phase == NOT_IN_BATTLE)
        kw.setdefault("exit_coords_reads", 3)
        summary = run_battle(
            _FakeCapture(), policy or SimpleTTCPolicy(), actions,
            vision=vision, agreement=agreement, tick=0,
            escape_fn=lambda: False,
            log=lambda *_: None, **kw)
        return summary, actions

    def test_full_battle_flow(self):
        phases = ([NOT_IN_BATTLE]
                  + [CHOOSING] * 4
                  + [IN_BATTLE_WAITING] * 3
                  + [CHOOSING] * 4
                  + [IN_BATTLE_WAITING] * 3
                  + [NOT_IN_BATTLE] * 6)
        summary, actions = self._run(phases)
        self.assertEqual(summary.outcome, "exited")
        self.assertEqual(summary.rounds, 2)
        self.assertEqual(len(actions.clicks), 2)
        self.assertTrue(all("THROW" in c for c in actions.clicks))

    def test_single_frame_flicker_does_not_trigger_action(self):
        phases = ([NOT_IN_BATTLE, NOT_IN_BATTLE, CHOOSING]
                  + [NOT_IN_BATTLE] * 8)
        summary, actions = self._run(phases)
        self.assertEqual(summary.rounds, 0)
        self.assertEqual(actions.clicks, [])

    def test_low_timer_forces_action_without_agreement(self):
        phases = ([NOT_IN_BATTLE, NOT_IN_BATTLE, CHOOSING]
                  + [NOT_IN_BATTLE] * 8)
        summary, actions = self._run(phases, timer=3)
        self.assertEqual(summary.rounds, 1)
        self.assertEqual(len(actions.clicks), 1)

    def test_one_action_per_choosing_phase(self):
        phases = [CHOOSING] * 30 + [NOT_IN_BATTLE] * 6
        summary, actions = self._run(phases)
        self.assertEqual(summary.rounds, 1)

    def test_escape_stops_loop(self):
        summary = run_battle(
            _FakeCapture(), SimpleTTCPolicy(), _CountingActions(),
            vision=_ScriptedVision([CHOOSING] * 100), tick=0,
            coords_probe=lambda _f: False,
            escape_fn=lambda: True, log=lambda *_: None)
        self.assertEqual(summary.outcome, "escape")

    def test_stall_guard(self):
        summary, _actions = self._run(
            [IN_BATTLE_WAITING] * 500, max_wait_ticks=20)
        self.assertEqual(summary.outcome, "stalled")

    # -- coordinate-based exit (Part 1) ------------------------------------

    def test_exit_requires_consecutive_coord_reads(self):
        # A lone coord read (OCR fluke) mid-battle must NOT declare exit;
        # only exit_coords_reads consecutive reads do.
        reads = iter([True, False, True, True, True, True, True])
        calls = {"n": 0}

        def probe(_f):
            calls["n"] += 1
            return next(reads, False)

        summary, _actions = self._run(
            [IN_BATTLE_WAITING] * 20, coords_probe=probe,
            exit_coords_reads=3, max_wait_ticks=50)
        self.assertEqual(summary.outcome, "exited")
        # Reads: T,F,T,T,T -> exit on the 5th read (3 in a row), never on the
        # isolated first True.
        self.assertEqual(calls["n"], 5)

    def test_default_debounce_survives_an_inter_round_camera_swing(self):
        # Live regression ("battle over after 1 round(s) (coordinates readable
        # x3)"): the battle camera swings between rounds and some angles
        # uncover the F1 panel for a beat, so SEVERAL consecutive reads are
        # reachable mid-fight.  The shipped default must ride those bursts out
        # and only fire on a sustained run -- so this test passes NO
        # exit_coords_reads and leans on the default.
        self.assertEqual(
            inspect.signature(run_battle).parameters["exit_coords_reads"].default,
            8)
        # two 3-read camera swings, then the real thing.
        pattern = [True] * 3 + [False] + [True] * 3 + [False] + [True] * 20
        reads = iter(pattern)
        calls = {"n": 0}

        def probe(_f):
            calls["n"] += 1
            return next(reads, False)

        vision = _ScriptedVision([IN_BATTLE_WAITING] * 200)
        summary = run_battle(
            _FakeCapture(), SimpleTTCPolicy(), _CountingActions(),
            vision=vision, agreement=2, tick=0, escape_fn=lambda: False,
            coords_probe=probe, max_wait_ticks=100, log=lambda *_: None)
        self.assertEqual(summary.outcome, "exited")
        # 3 + 1 + 3 + 1 consumed by the swings, then 8 in a row.
        self.assertEqual(calls["n"], 16)

    def test_no_exit_while_coords_unreadable(self):
        # Battle evidence absent (phase NOT_IN_BATTLE) but coords never read:
        # the old rule would have falsely exited; the new one does not.
        summary, _actions = self._run(
            [NOT_IN_BATTLE] * 40, coords_probe=lambda _f: False,
            max_wait_ticks=20)
        self.assertEqual(summary.outcome, "stalled")

    def test_debug_sink_receives_snapshot(self):
        seen = []
        self._run([IN_BATTLE_WAITING] * 5 + [NOT_IN_BATTLE] * 4,
                  debug_sink=seen.append, exit_coords_reads=3)
        self.assertTrue(seen)
        last = seen[-1]
        self.assertEqual(last.coords_reads_needed, 3)
        self.assertTrue(any(d.coords_consecutive >= 1 for d in seen))

    def test_debug_keeps_sticky_last_parsed_roster(self):
        # During an attack movie (IN_BATTLE_WAITING) the cog plates vanish, so
        # the live BattleState parses no cogs -- but the debug snapshot must
        # still carry the last successfully-parsed roster, timestamped, so the
        # dashboard can keep the detected cog(s) on screen (Issue 2).
        seen = []
        self._run([CHOOSING] * 2 + [IN_BATTLE_WAITING] * 3 + [NOT_IN_BATTLE] * 4,
                  debug_sink=seen.append, exit_coords_reads=3)
        # A movie tick: the live state parsed no cogs, yet a sticky roster
        # (with a timestamp) is carried forward from the CHOOSING ticks.
        movie = [
            d for d in seen
            if not (d.last_state and d.last_state.cogs) and d.last_parsed
        ]
        self.assertTrue(movie, "expected a no-cog tick with a sticky roster")
        d = movie[0]
        self.assertTrue(d.last_parsed.cogs)        # remembered roster present
        self.assertGreater(d.last_parsed_ts, 0.0)  # and timestamped

    # -- gag-grid retry / no silent PASS (Part 2) --------------------------

    def test_unreadable_grid_retries_then_best_guesses(self):
        # A policy that can never read the grid -> the controller retries then
        # best-guess clicks (blind THROW slot 0), never a silent pass.
        class _AlwaysRetry:
            def choose(self, _state):
                return CombatAction(kind="retry")

        summary, actions = self._run(
            [CHOOSING] * 40, policy=_AlwaysRetry(),
            coords_probe=lambda _f: False,
            grid_retry_ticks=3, max_wait_ticks=30)
        self.assertEqual(len(actions.clicks), 1)          # exactly one commit
        self.assertIn("THROW", actions.clicks[0])         # blind best guess
        self.assertEqual(summary.rounds, 1)

    def test_delayed_grid_read_is_acted_not_passed(self):
        # Grid unreadable for two ticks, then readable -> the real gag fires
        # (no PASS lost in between).
        class _RetryThenGag:
            def __init__(self):
                self.n = 0

            def choose(self, _state):
                self.n += 1
                if self.n <= 2:
                    return CombatAction(kind="retry")
                return CombatAction(kind="gag", track=SQUIRT, slot=1)

        summary, actions = self._run(
            [CHOOSING] * 40, policy=_RetryThenGag(),
            coords_probe=lambda _f: False,
            grid_retry_ticks=8, max_wait_ticks=30)
        self.assertEqual(len(actions.clicks), 1)
        self.assertIn("SQUIRT", actions.clicks[0])

    # -- throw-twice fix (Part B4 / FM-13) ---------------------------------

    def test_fallback_reason_recorded_in_debug(self):
        # When the policy deviates from its preferred track it stamps a
        # fallback_reason; the controller must surface it on the debug snapshot
        # (dashboard shows WHY the alternation deviated).
        class _FallbackPolicy:
            def choose(self, _state):
                return CombatAction(kind="gag", track=SQUIRT, slot=0,
                                    fallback_reason="THROW unavailable")

        seen = []
        self._run([CHOOSING] * 4 + [NOT_IN_BATTLE] * 4,
                  policy=_FallbackPolicy(), debug_sink=seen.append)
        self.assertTrue(any(d.fallback_reason for d in seen))


class SpentGagBookkeepingTests(unittest.TestCase):
    """What a fight COST, recorded for battle_report (the gag half of the seam).

    The gag panel is the toon's inventory, but it is gone by the time the battle
    exits -- so the machine remembers the last legible grid AND every gag whose
    click was confirmed, and the report subtracts the ones committed since that
    snapshot.  Confirmed, not chosen: a gag whose click never registered has not
    left the bag, and the retry re-issues the same track (FM-13).
    """

    TWO_ROUNDS = ([NOT_IN_BATTLE]
                  + [CHOOSING] * 4
                  + [IN_BATTLE_WAITING] * 3
                  + [CHOOSING] * 4
                  + [IN_BATTLE_WAITING] * 3
                  + [NOT_IN_BATTLE] * 6)

    def _run(self, phases, **kw):
        vision = _ScriptedVision(phases)
        kw.setdefault(
            "coords_probe", lambda _f: vision.last_phase == NOT_IN_BATTLE)
        kw.setdefault("exit_coords_reads", 3)
        return run_battle(
            _FakeCapture(), SimpleTTCPolicy(), _CountingActions(),
            vision=vision, tick=0, escape_fn=lambda: False,
            log=lambda *_: None, **kw)

    def test_confirmed_gags_are_recorded_in_order(self) -> None:
        summary = self._run(self.TWO_ROUNDS)
        self.assertEqual(summary.rounds, 2)
        self.assertEqual(summary.spent_gags, [(THROW, 0), (THROW, 0)])

    def test_a_click_the_phase_never_confirms_is_not_billed(self) -> None:
        """Stuck in CHOOSING: the gag was clicked but never actually thrown."""
        summary = self._run([CHOOSING] * 500, max_wait_ticks=20)
        self.assertEqual(summary.outcome, "stalled")
        self.assertEqual(summary.rounds, 1)         # chosen and clicked
        self.assertEqual(summary.spent_gags, [])    # but never confirmed

    def test_the_snapshot_remembers_how_many_spends_predate_it(self) -> None:
        summary = self._run(self.TWO_ROUNDS)
        # The last legible panel is in the SECOND choosing block, by which time
        # round 1's gag was already out of the grid the game drew.
        self.assertIsNotNone(summary.last_grid_state)
        self.assertEqual(summary.last_grid_spent, 1)

    def test_the_report_reads_the_bag_back_off_the_fight(self) -> None:
        """End to end: five level-1 throws, two thrown, four still on the panel.

        The scripted panel never redraws, so the grid the last legible frame
        showed still says five -- exactly the staleness the decrement exists
        for, and exactly why only the spend AFTER the snapshot may be taken off.
        """
        from battle_report import report_from_summary

        report = report_from_summary(self._run(self.TWO_ROUNDS))
        self.assertTrue(report.won)
        self.assertEqual(report.gags.count("THROW", 1), 4)      # 5 - 1, not 5 - 2


class ClickRetryTests(unittest.TestCase):
    """A gag click that never registers (phase stays CHOOSING) is re-issued on
    the SAME track, parity NOT advanced -- the throw-twice fix (FM-13)."""

    def _machine(self, clock, actions, **kw):
        vision = _ScriptedVision([CHOOSING] * 60)   # phase never leaves CHOOSING
        return BattleMachine(
            _FakeCapture(), ThrowSquirtPolicy(), actions, vision=vision,
            agreement=2, tick=0, coords_probe=lambda _f: False,
            escape_fn=lambda: False, log=lambda *_: None,
            time_fn=lambda: clock[0], click_confirm_s=3.0,
            max_click_retries=2, max_wait_ticks=100, **kw)

    def test_failed_click_retries_same_track(self):
        clock = [0.0]
        actions = _CountingActions()
        m = self._machine(clock, actions)
        m.advance(); m.advance()                    # -> stable CHOOSING, act
        self.assertEqual(len(actions.clicks), 1)
        self.assertIn("THROW", actions.clicks[0])   # round 1 THROW
        # Before the confirm deadline: no re-click.
        m.advance(); m.advance()
        self.assertEqual(len(actions.clicks), 1)
        # Past click_confirm_s and the phase is STILL CHOOSING -> re-click the
        # SAME track (THROW), never SQUIRT (parity was never committed).
        clock[0] = 4.0
        m.advance()
        self.assertEqual(len(actions.clicks), 2)
        self.assertIn("THROW", actions.clicks[1])
        # A second retry, then no more (max_click_retries=2).
        clock[0] = 8.0
        m.advance()
        self.assertEqual(len(actions.clicks), 3)
        self.assertIn("THROW", actions.clicks[2])
        clock[0] = 12.0
        m.advance()
        self.assertEqual(len(actions.clicks), 3)

    def test_retry_is_recorded_in_debug(self):
        clock = [0.0]
        actions = _CountingActions()
        seen = []
        m = self._machine(clock, actions, debug_sink=seen.append)
        m.advance(); m.advance()
        clock[0] = 4.0
        m.advance()
        self.assertTrue(any(d.click_retries >= 1 for d in seen))

    def test_a_running_round_clock_suppresses_the_retry(self):
        """Multi-toon battles: the panel stays up while others choose.

        Live (2026-07-26, 3-toon Loopy Lane battle) the panel stayed CHOOSING
        for ~4 s after a gag that HAD registered; the retry re-clicked it, which
        on the "Waiting for other Toons" box hits BACK and cancels the pick.
        A confidently-counting round timer means waiting is correct.
        """
        clock = [0.0]
        actions = _CountingActions()
        vision = _ScriptedVision([CHOOSING] * 60, timer=25)
        m = BattleMachine(
            _FakeCapture(), ThrowSquirtPolicy(), actions, vision=vision,
            agreement=2, tick=0, coords_probe=lambda _f: False,
            escape_fn=lambda: False, log=lambda *_: None,
            time_fn=lambda: clock[0], click_confirm_s=3.0,
            max_click_retries=2, max_wait_ticks=100, act_below_timer=6)
        m.advance(); m.advance()
        self.assertEqual(len(actions.clicks), 1)
        clock[0] = 20.0                 # long past the confirm deadline
        m.advance(); m.advance()
        self.assertEqual(len(actions.clicks), 1, "retried while the clock ran")

    def test_an_expiring_round_clock_still_allows_the_retry(self):
        """A genuinely lost click (FM-13) must still be recovered."""
        clock = [0.0]
        actions = _CountingActions()
        vision = _ScriptedVision([CHOOSING] * 60, timer=3)
        m = BattleMachine(
            _FakeCapture(), ThrowSquirtPolicy(), actions, vision=vision,
            agreement=2, tick=0, coords_probe=lambda _f: False,
            escape_fn=lambda: False, log=lambda *_: None,
            time_fn=lambda: clock[0], click_confirm_s=3.0,
            max_click_retries=2, max_wait_ticks=100, act_below_timer=6)
        m.advance(); m.advance()
        clock[0] = 4.0
        m.advance()
        self.assertEqual(len(actions.clicks), 2)
        self.assertIn("THROW", actions.clicks[1])


class WaitingForToonsTests(unittest.TestCase):
    """The "Waiting for other Toons..." box is a red panel of nearly the same
    shade and aspect as the gag panel, so find_panel matches it.  Reading it as
    CHOOSING is what made the controller re-click a gag it had already picked
    (live, 2026-07-26)."""

    REF = os.path.join("reference_ui", "combat",
                       "ttr_waiting_for_other_toons.png")

    @unittest.skipUnless(os.path.exists(REF), "reference capture missing")
    def test_the_waiting_box_is_not_the_gag_panel(self):
        import cv2

        frame = cv2.imread(self.REF)
        bbox = cv_mod.find_panel(frame)
        self.assertIsNotNone(bbox, "find_panel still matches the waiting box")
        self.assertTrue(cv_mod.is_waiting_panel(frame, bbox))
        state = cv_mod.analyze(frame, CombatVision())
        self.assertEqual(state.phase, IN_BATTLE_WAITING)
        self.assertTrue(state.waiting_for_toons)
        # No panel bbox means nothing downstream can click a gag cell in it.
        self.assertIsNone(state.panel_bbox)

    @unittest.skipUnless(
        os.path.exists(os.path.join("reference_ui", "combat",
                                    "ttr_screenshot_accurate.png")),
        "reference capture missing")
    def test_the_real_gag_panel_is_untouched(self):
        import cv2

        frame = cv2.imread(os.path.join("reference_ui", "combat",
                                        "ttr_screenshot_accurate.png"))
        bbox = cv_mod.find_panel(frame)
        self.assertFalse(cv_mod.is_waiting_panel(frame, bbox))
        state = cv_mod.analyze(frame, CombatVision())
        self.assertEqual(state.phase, CHOOSING)
        self.assertFalse(state.waiting_for_toons)


class BattleMachineTickTests(unittest.TestCase):
    """The machine advances one cycle per call and gates by wall-clock time."""

    def test_early_call_returns_busy_without_capturing(self):
        clock = [0.0]
        calls = {"shots": 0}

        class _CountingCapture(_FakeCapture):
            def get_screenshot(self_inner):
                calls["shots"] += 1
                return np.zeros((600, 800, 3), np.uint8)

        vision = _ScriptedVision([IN_BATTLE_WAITING] * 10)
        m = BattleMachine(
            _CountingCapture(), SimpleTTCPolicy(), _CountingActions(),
            vision=vision, tick=0.5, coords_probe=lambda _f: False,
            escape_fn=lambda: False, log=lambda *_: None,
            time_fn=lambda: clock[0], max_wait_ticks=100)
        self.assertEqual(m.advance(), BattleMachine.BUSY)   # first cycle runs
        self.assertEqual(calls["shots"], 1)
        # Called again immediately (before tick elapses): a no-op BUSY, no
        # capture, no analyze.
        self.assertEqual(m.advance(), BattleMachine.BUSY)
        self.assertEqual(calls["shots"], 1)
        # Once the tick elapses, the next cycle runs.
        clock[0] = 0.6
        self.assertEqual(m.advance(), BattleMachine.BUSY)
        self.assertEqual(calls["shots"], 2)

    def test_advance_reaches_terminal_then_latches(self):
        vision = _ScriptedVision([NOT_IN_BATTLE] * 20)
        m = BattleMachine(
            _FakeCapture(), SimpleTTCPolicy(), _CountingActions(),
            vision=vision, tick=0, coords_probe=lambda _f: True,
            escape_fn=lambda: False, log=lambda *_: None,
            exit_coords_reads=3)
        outcomes = [m.advance() for _ in range(6)]
        self.assertIn("exited", outcomes)
        # After a terminal outcome the machine latches (no further work).
        self.assertEqual(m.advance(), "exited")


if __name__ == "__main__":
    unittest.main()
