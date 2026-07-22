"""Tests for the combat API: vision (against the reference screenshots),
click-region geometry, the placeholder policy, and the controller loop.

Ground truth was hand-verified by visual inspection of the images in
reference_ui/combat/ (zoomed crops of every badge row, label band, plate
and panel).  Values that could not be verified by eye were left out.
"""

import os
import unittest

import numpy as np

import combat_vision as cv_mod
from combat_vision import (
    BattleState, ButtonsState, CogState, SlotState, TrackState,
    CombatVision, CHOOSING, IN_BATTLE_WAITING, NOT_IN_BATTLE, TRACKS,
)
from combat_actions import CombatActions
from combat_policy import (
    CombatAction, SimpleTTCPolicy, TOON_UP, THROW, SQUIRT,
)
from combat_controller import PhaseTracker, run_battle

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "reference_ui", "combat")

ACCURATE = os.path.join(REF, "accurate_screenshot_all_gags_buttons.png")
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
# Vision: accurate 800x600 screenshot (calibration-grade)


class AccurateScreenshotTests(unittest.TestCase):
    state: BattleState

    # hand-verified from zoomed crops of every row
    COUNTS = {
        "TOON-UP": [1, 1, 1, 1, 5, 3, 1],
        "TRAP": [1, 1, 1, 2, 5, 2, 1],
        "LURE": [1, 1, 1, 1, 4, 3, 1],
        "SOUND": [1, 1, 1, 1, 4, 3, 1],
        "THROW": [1, 1, 1, 1, 4, 3, 1],
        "SQUIRT": [1, 1, 1, 1, 4, 3, 1],
        "DROP": [1, 1, 1, 1, 4, 3, 1],
    }

    @classmethod
    def setUpClass(cls):
        cls.state = _analyze(ACCURATE)

    def test_phase_choosing(self):
        self.assertEqual(self.state.phase, CHOOSING)

    def test_panel_bbox(self):
        self.assertEqual(self.state.panel_bbox, (94, 144, 615, 259))

    def test_all_tracks_unlocked(self):
        for t in self.state.tracks:
            self.assertTrue(t.unlocked, t.name)

    def test_no_track_shows_progress_xp(self):
        # every track shows the maxed "500 to Go!" display, never "n / m"
        for t in self.state.tracks:
            self.assertIsNone(t.xp, t.name)

    def test_gag_counts(self):
        for name, expected in self.COUNTS.items():
            track = self.state.track(name)
            got = [s.count for s in track.slots]
            self.assertEqual(got, expected, name)

    def test_all_slots_occupied_and_clickable(self):
        for t in self.state.tracks:
            for k, s in enumerate(t.slots):
                self.assertTrue(s.occupied, f"{t.name}[{k}]")
                self.assertTrue(s.clickable, f"{t.name}[{k}]")

    def test_first_three_slots_blue_except_throw(self):
        # slots 1-3 render bright blue in every row except THROW (all-dim)
        for t in self.state.tracks:
            expected = t.name != "THROW"
            for k in range(3):
                self.assertEqual(t.slots[k].active, expected,
                                 f"{t.name}[{k}]")

    def test_single_level3_cog_with_green_light(self):
        self.assertEqual(len(self.state.cogs), 1)
        cog = self.state.cogs[0]
        self.assertEqual(cog.level, 3)
        self.assertEqual(cog.health_color, "green")

    def test_own_laff(self):
        self.assertEqual(self.state.own_laff, (137, 137))
        self.assertGreaterEqual(self.state.own_laff_confidence, 0.5)

    def test_buttons(self):
        b = self.state.buttons
        self.assertTrue(b.fire_visible)
        self.assertTrue(b.fire_active)
        self.assertTrue(b.pass_visible)
        self.assertTrue(b.run_visible)
        self.assertTrue(b.sos_visible)

    def test_timer(self):
        self.assertEqual(self.state.timer_seconds, 22)

    def test_maxed_xp_reads_500_where_reported(self):
        # "500 to Go!" -- the value is optional per-row (small text), but
        # any value the reader does claim must be the correct 500
        claimed = [t.xp_to_go for t in self.state.tracks
                   if t.xp_to_go is not None]
        self.assertGreaterEqual(len(claimed), 4)
        for name in ("TOON-UP", "THROW", "SQUIRT", "DROP"):
            self.assertEqual(self.state.track(name).xp_to_go, 500, name)


# ---------------------------------------------------------------------------
# Vision: widescreen structure references


class MulticogsScreenshotTests(unittest.TestCase):
    state: BattleState

    @classmethod
    def setUpClass(cls):
        cls.state = _analyze(MULTICOGS)

    def test_phase_choosing(self):
        self.assertEqual(self.state.phase, CHOOSING)

    def test_three_cogs_levels_1_1_2(self):
        self.assertEqual(len(self.state.cogs), 3)
        self.assertEqual([c.level for c in self.state.cogs], [1, 1, 2])
        for c in self.state.cogs:
            self.assertEqual(c.health_color, "green")

    def test_cogs_ordered_left_to_right(self):
        xs = [c.light_center[0] for c in self.state.cogs]
        self.assertEqual(xs, sorted(xs))

    def test_locked_tracks(self):
        for name in ("TOON-UP", "TRAP", "LURE", "SOUND", "DROP"):
            self.assertFalse(self.state.track(name).unlocked, name)

    def test_throw_track(self):
        t = self.state.track("THROW")
        self.assertTrue(t.unlocked)
        self.assertEqual(t.xp, (14, 50))
        self.assertEqual([s.count for s in t.slots],
                         [4, 3, None, None, None, None, None])
        self.assertTrue(t.slots[0].clickable)
        self.assertTrue(t.slots[1].clickable)
        for k in range(2, 7):
            self.assertFalse(t.slots[k].occupied, k)

    def test_squirt_track(self):
        t = self.state.track("SQUIRT")
        self.assertTrue(t.unlocked)
        self.assertEqual(t.xp, (59, 400))
        self.assertEqual([s.count for s in t.slots],
                         [4, 0, 3, None, None, None, None])
        self.assertTrue(t.slots[0].clickable)
        self.assertFalse(t.slots[1].clickable)     # 0 gags left
        self.assertTrue(t.slots[1].occupied)
        self.assertTrue(t.slots[2].clickable)

    def test_fire_greyed(self):
        self.assertTrue(self.state.buttons.fire_visible)
        self.assertFalse(self.state.buttons.fire_active)
        self.assertTrue(self.state.buttons.pass_visible)

    def test_party_laff(self):
        self.assertEqual(self.state.party_laff,
                         [(93, 101), (93, 101), (17, 19), (120, 121)])

    def test_timer(self):
        self.assertEqual(self.state.timer_seconds, 19)


class MultitoonsScreenshotTests(unittest.TestCase):
    state: BattleState

    @classmethod
    def setUpClass(cls):
        cls.state = _analyze(MULTITOONS)

    def test_phase_choosing(self):
        self.assertEqual(self.state.phase, CHOOSING)

    def test_one_level2_cog(self):
        self.assertEqual(len(self.state.cogs), 1)
        self.assertEqual(self.state.cogs[0].level, 2)
        self.assertEqual(self.state.cogs[0].health_color, "green")

    def test_throw_track(self):
        t = self.state.track("THROW")
        self.assertTrue(t.unlocked)
        self.assertEqual(t.xp, (11, 50))
        self.assertEqual([s.count for s in t.slots],
                         [5, 5, None, None, None, None, None])

    def test_squirt_track(self):
        t = self.state.track("SQUIRT")
        self.assertEqual(t.xp, (43, 50))
        self.assertEqual([s.count for s in t.slots],
                         [10, 4, None, None, None, None, None])

    def test_locked_tracks(self):
        for name in ("TOON-UP", "TRAP", "LURE", "SOUND", "DROP"):
            self.assertFalse(self.state.track(name).unlocked, name)

    def test_fire_greyed(self):
        self.assertTrue(self.state.buttons.fire_visible)
        self.assertFalse(self.state.buttons.fire_active)

    def test_party_laff(self):
        self.assertEqual(self.state.party_laff,
                         [(101, 101), (121, 121), (17, 17)])

    def test_timer(self):
        self.assertEqual(self.state.timer_seconds, 19)


class PhaseWithoutPanelTests(unittest.TestCase):
    def test_plates_without_panel_is_waiting(self):
        import cv2
        frame = cv2.imread(ACCURATE)
        # paint over the gag panel: cog plate stays, panel disappears
        frame[140:410, 90:715] = (180, 200, 210)
        state = cv_mod.analyze(frame, _analyze.vision)
        self.assertIsNone(state.panel_bbox)
        self.assertEqual(len(state.cogs), 1)
        self.assertEqual(state.phase, IN_BATTLE_WAITING)

    def test_empty_scene_is_not_in_battle(self):
        frame = np.full((600, 800, 3), 190, np.uint8)
        state = cv_mod.analyze(frame, _analyze.vision)
        self.assertEqual(state.phase, NOT_IN_BATTLE)


# ---------------------------------------------------------------------------
# Actions: grid geometry


class ActionsGeometryTests(unittest.TestCase):
    def setUp(self):
        self.actions = CombatActions(frame_size=(800, 600), dry_run=True,
                                     log=lambda *_: None)
        self.panel = self.actions.panel_bbox

    def test_expected_panel_matches_calibration(self):
        self.assertEqual(self.panel, (94, 144, 615, 259))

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

    def test_cell_points_land_on_blue_cells_in_reference(self):
        # independent check against the rendered screenshot: the cell
        # region around each click point of a known-blue cell (slots 1-3
        # of every row but THROW) must actually be the blue active color
        import cv2
        frame = cv2.imread(ACCURATE)
        for r in (0, 1, 2, 3, 5, 6):
            for k in range(3):
                x, y = self.actions.gag_cell_point(r, k)
                cell = frame[y - 12:y + 12, x - 18:x + 18]
                self.assertGreater(cv_mod._blue_frac(cell), 0.25, (r, k))

    def test_button_points(self):
        for name, (cx, cy) in {
            "fire": (597, 335), "pass": (659, 335),
            "run": (597, 378), "sos": (659, 378),
        }.items():
            x, y = self.actions.button_point(name)
            self.assertLessEqual(abs(x - cx), 2, name)
            self.assertLessEqual(abs(y - cy), 2, name)

    def test_dry_run_logs_instead_of_clicking(self):
        lines = []
        actions = CombatActions(frame_size=(800, 600), dry_run=True,
                                log=lines.append)
        actions.click_gag(4, 2)
        actions.click_fire()
        actions.click_cog_target(0, plate_bbox=(380, 70, 100, 70))
        self.assertEqual(
            len([l for l in lines if l.startswith("[dry-run] click")]), 3)
        self.assertTrue(any("UNVERIFIED" in l for l in lines))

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


# ---------------------------------------------------------------------------
# Policy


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
                    plate_bbox=(100 + 100 * index, 80, 90, 60))


def _state(spec, cogs, own=(100, 100), party=None):
    return BattleState(
        phase=CHOOSING, panel_bbox=(94, 144, 615, 259),
        tracks=_tracks(spec), cogs=cogs, own_laff=own,
        own_laff_confidence=0.9,
        party_laff=party if party is not None else ([own] if own else []),
        buttons=ButtonsState(fire_visible=True, pass_visible=True,
                             run_visible=True, sos_visible=True))


class SimpleTTCPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = SimpleTTCPolicy(toonup_below=0.5)

    def test_picks_highest_damage_attack(self):
        # THROW slots 0-1 and SQUIRT slots 0-2 -> squirt slot2 (12 dmg)
        # loses to throw slot1 (10 dmg)?  No: squirt[2]=12 > throw[1]=10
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
        action = self.policy.choose(state)
        self.assertEqual(action.target, 1)

    def test_level_breaks_health_tie(self):
        cogs = [_cog(0, level=3), _cog(1, level=1), _cog(2, level=5)]
        state = _state({THROW: [5]}, cogs)
        self.assertEqual(self.policy.choose(state).target, 1)

    def test_single_cog_needs_no_target_choice(self):
        state = _state({THROW: [5]}, [_cog(0)])
        self.assertIsNone(self.policy.choose(state).target)

    def test_toonup_when_hurt_in_group(self):
        state = _state({TOON_UP: [2, 1], THROW: [5]}, [_cog(0)],
                       own=(20, 100),
                       party=[(20, 100), (80, 80)])
        action = self.policy.choose(state)
        self.assertEqual(action.kind, "gag")
        self.assertEqual(action.track, TOON_UP)
        self.assertEqual(action.slot, 1)

    def test_no_toonup_when_solo(self):
        # TTR disables toon-up with no other toons; policy must attack
        state = _state({TOON_UP: [2], THROW: [5]}, [_cog(0)],
                       own=(20, 100), party=[(20, 100)])
        self.assertEqual(self.policy.choose(state).track, THROW)

    def test_pass_when_nothing_available(self):
        state = _state({}, [_cog(0)])
        self.assertEqual(self.policy.choose(state).kind, "pass")

    def test_pass_when_no_cogs(self):
        state = _state({THROW: [5]}, [])
        self.assertEqual(self.policy.choose(state).kind, "pass")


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
        t.update(NOT_IN_BATTLE)              # single flicker frame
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

    def analyze(self, _frame):
        phase = self.phases[min(self.i, len(self.phases) - 1)]
        self.i += 1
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
    def _run(self, phases, timer=None, agreement=2, **kw):
        vision = _ScriptedVision(phases, timer=timer)
        actions = _CountingActions()
        summary = run_battle(
            _FakeCapture(), SimpleTTCPolicy(), actions,
            vision=vision, agreement=agreement, tick=0,
            exit_stable_s=0, escape_fn=lambda: False,
            log=lambda *_: None, **kw)
        return summary, actions

    def test_full_battle_flow(self):
        phases = ([NOT_IN_BATTLE]           # pre-battle flicker
                  + [CHOOSING] * 4          # round 1 panel
                  + [IN_BATTLE_WAITING] * 3
                  + [CHOOSING] * 4          # round 2 panel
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
        # CHOOSING appears once with a nearly-expired clock: act anyway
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
            escape_fn=lambda: True, log=lambda *_: None)
        self.assertEqual(summary.outcome, "escape")

    def test_stall_guard(self):
        summary, _actions = self._run(
            [IN_BATTLE_WAITING] * 500, max_wait_ticks=20)
        self.assertEqual(summary.outcome, "stalled")


if __name__ == "__main__":
    unittest.main()
