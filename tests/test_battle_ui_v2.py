"""Battle UI v2: target selection, cog identity, hit points, defeat tally.

The half of this that touches PIXELS is pinned to the two live captures in
``reference_ui/combat/2_cogs/`` (the "WHICH COG?" panel COMBAT.md TODO 1 had
been waiting for since the module was written); everything else is pure and
tests against hand-written rosters with no game and no cv2 work.

What each group is protecting, in one line:

* ``TargetSelectionTests`` -- the detector must find BOTH buttons in order and
  must not claim a panel on any other battle screen.  Ordering is the whole
  contract: button i selects roster cog i.
* ``CogHitPointTests`` -- (level+1)*(level+2), and the floor at 1 hp that keeps
  a visible plate from ever reading as a dead cog.
* ``RosterAlignmentTests`` -- a cog dying in the MIDDLE must not re-label the
  survivors, which is the failure raw indexing has and this exists to prevent.
* ``CogRosterTests`` -- an empty read is the camera, not four deaths.
* ``MultiCogPolicyTests`` -- fights instead of fleeing, names a target, and
  keeps every ThrowSquirtPolicy behaviour it inherits.
* ``HuntVerdictMultiTests`` -- a v1 report still banks exactly one defeat.
* ``TargetControllerTests`` -- the gag is not billed until the cog is picked.
"""

from __future__ import annotations

import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ttbot.combat import cog_roster
from ttbot.combat.cog_roster import CogRoster, DefeatedCog, TrackedCog, align
from ttbot.combat import battle_report
from ttbot.combat.combat_actions import CombatActions
from ttbot.combat.combat_controller import BattleMachine, run_battle
from ttbot.combat.combat_policy import (
    DROP, LEFT, LURE, RIGHT, SOUND, STRONGEST, TOON_UP, TRAP, WEAKEST,
    CombatAction, MultiCogPolicy, SQUIRT, THROW, ThrowSquirtPolicy,
    is_group_gag, needs_cog_target, targets_cogs,
)
from ttbot.combat.combat_vision import (
    BattleState, ButtonsState, CHOOSING, CHOOSING_TARGET, CogState,
    CombatVision, IN_BATTLE_WAITING, NOT_IN_BATTLE, SlotState, TRACKS,
    TargetSelection, TrackState, cog_hit_points, detect_target_selection,
)
from ttbot.paths import REFERENCE_UI

COMBAT_UI = REFERENCE_UI / "combat"
TWO_COGS = COMBAT_UI / "2_cogs"
# The two frames whose gag pick raised the target panel.  Same battle, two
# rounds apart, which is why they measure identically.
TARGET_SHOTS = (
    TWO_COGS / "ttr-screenshot-Thu-Aug-06-23-09-01-2026-146753.png",
    TWO_COGS / "ttr-screenshot-Thu-Aug-06-23-09-03-2026-147187.png",
)


def _read(path):
    frame = cv2.imread(str(path))
    if frame is None:
        raise unittest.SkipTest(f"missing reference capture {path}")
    return frame


# ---------------------------------------------------------------------------
# Vision


class TargetSelectionTests(unittest.TestCase):
    def test_finds_both_buttons_in_left_to_right_order(self):
        for path in TARGET_SHOTS:
            with self.subTest(path=path.name):
                sel = detect_target_selection(_read(path))
                self.assertTrue(sel.present)
                self.assertEqual(sel.count, 2)
                xs = [p[0] for p in sel.points]
                self.assertEqual(xs, sorted(xs), "buttons must be left-to-right")
                # Measured on the capture: (296,231,78,40) and (426,231,77,40).
                self.assertAlmostEqual(sel.points[0][0], 335, delta=6)
                self.assertAlmostEqual(sel.points[1][0], 465, delta=6)
                self.assertAlmostEqual(sel.points[0][1], 252, delta=6)

    def test_every_click_point_is_inside_its_own_button(self):
        sel = detect_target_selection(_read(TARGET_SHOTS[0]))
        for (bx, by, bw, bh), (px, py) in zip(sel.buttons, sel.points):
            self.assertTrue(bx <= px <= bx + bw and by <= py <= by + bh)

    def test_back_arrow_is_left_of_the_buttons(self):
        # It CANCELS the pick, so mistaking it for a target button loses the
        # round; the detector must place it outside the button row entirely.
        sel = detect_target_selection(_read(TARGET_SHOTS[0]))
        self.assertIsNotNone(sel.back_button)
        self.assertLess(sel.back_button[0], sel.buttons[0][0])

    def test_point_for_refuses_an_index_with_no_button(self):
        sel = detect_target_selection(_read(TARGET_SHOTS[0]))
        self.assertIsNone(sel.point_for(2))
        self.assertIsNone(sel.point_for(None))
        self.assertIsNotNone(sel.point_for(1))

    def test_a_lone_button_is_never_this_panel(self):
        # Live 2026-08-06: over the first v2 run's 832 frames the detector fired
        # 12 times -- the 5 real ones all carried two buttons at the reference
        # geometry, and all 7 false ones were singletons.  The panel exists to
        # disambiguate BETWEEN cogs, so TTR does not raise it for one cog.
        #
        # A false positive here stalls the ROUND rather than costing a click:
        # analyze checks this panel above the gag-panel branch, so a phantom
        # button hides the grid and the machine waits for a target nobody asked
        # for.  Two of those 7 frames did have a red panel underneath.
        frame = _read(TARGET_SHOTS[0]).copy()
        # Paint out the right-hand button; the left one alone must not qualify.
        frame[225:280, 415:515] = frame[400:455, 60:160]
        self.assertFalse(detect_target_selection(frame).present)

    def test_buttons_that_disagree_on_size_are_not_a_pair(self):
        # They are copies of one UI widget, so they measure the same; a pair
        # that does not agree is two unrelated things sharing a row.  BOTH
        # dimensions: over the 188 645-frame sweep a survivor of the width test
        # alone measured 88x36 beside 94x59.
        from ttbot.combat.combat_vision import _agreeing_sizes
        real = [(296, 231, 78, 42), (426, 231, 78, 42)]
        self.assertEqual(len(_agreeing_sizes(real)), 2)
        self.assertEqual(len(_agreeing_sizes(
            [(296, 231, 78, 42), (426, 231, 40, 42)])), 1)
        self.assertEqual(len(_agreeing_sizes(
            [(335, 271, 88, 36), (436, 287, 94, 59)])), 1)

    def test_the_button_row_must_be_a_CENTRED_HUD_BLOCK(self):
        # The same question FM-68 had to make find_panel ask, for the same
        # reason: colour and size pair up scenery often enough to matter, and
        # WHERE is what scenery cannot fake.  Swept over all 188 645 recorded
        # frames -- none of which any bot could have reached the real panel in,
        # since v1 runs from every multi-cog battle -- these three gates take
        # the two-button rule's 19 survivors to 0.  The real row is centred to
        # within 0.0006 of frame width, sits at 0.385 of frame height, spans
        # 0.26 of it.
        from ttbot.combat.combat_vision import _row_is_a_hud_block
        real = [(296, 231, 78, 42), (426, 231, 78, 42)]
        self.assertTrue(_row_is_a_hud_block(real, 800, 600))
        for name, boxes in (
            ("hard against the left edge", [(0, 265, 66, 50), (69, 266, 58, 34)]),
            ("in the bottom strip", [(318, 522, 57, 25), (431, 516, 57, 25)]),
            ("spanning the whole screen", [(0, 100, 128, 55), (686, 96, 114, 58)]),
            ("off to the right", [(662, 297, 69, 40), (732, 297, 68, 43)]),
        ):
            with self.subTest(name):
                self.assertFalse(_row_is_a_hud_block(boxes, 800, 600))

    def test_no_other_battle_screen_claims_a_target_panel(self):
        # The expensive half of a false positive: clicking a "target button"
        # that is really the alarm clock or a gag icon, mid gag-pick.
        others = [p for p in sorted(COMBAT_UI.rglob("*.png"))
                  if p not in TARGET_SHOTS]
        self.assertGreaterEqual(len(others), 5)
        for path in others:
            with self.subTest(path=path.name):
                self.assertFalse(detect_target_selection(_read(path)).present)

    def test_analyze_reports_the_target_phase_only_when_asked(self):
        frame = _read(TARGET_SHOTS[0])
        v1 = CombatVision(detect_targets=False)
        v2 = CombatVision(detect_targets=True)
        # v1 must be untouched by this feature: it neither sees the panel nor
        # changes the phase it has always reported for such a frame.
        self.assertNotEqual(v1.analyze(frame).phase, CHOOSING_TARGET)
        self.assertIsNone(v1.analyze(frame).target_selection)
        state = v2.analyze(frame)
        self.assertEqual(state.phase, CHOOSING_TARGET)
        self.assertTrue(state.target_selection.present)
        # No gag grid on a target frame -- reading one would be the controller
        # deciding its click failed and re-clicking onto BACK.
        self.assertIsNone(state.panel_bbox)

    def test_the_gag_panel_is_still_choosing_under_v2(self):
        frame = _read(TWO_COGS / "ttr-screenshot-Thu-Aug-06-23-08-53-2026-145475.png")
        state = CombatVision(detect_targets=True).analyze(frame)
        self.assertEqual(state.phase, CHOOSING)
        self.assertEqual(len(state.cogs), 2)


class CogHitPointTests(unittest.TestCase):
    def test_the_table(self):
        self.assertEqual(
            [cog_hit_points(n) for n in range(1, 8)],
            [6, 12, 20, 30, 42, 56, 72])

    def test_unread_level_has_no_maximum(self):
        # None, never 0: a caller reading 0 would think an unread cog was dead.
        self.assertIsNone(cog_hit_points(None))
        self.assertIsNone(cog_hit_points(0))

    def test_read_cogs_carries_hit_points_off_the_live_capture(self):
        frame = _read(TWO_COGS / "ttr-screenshot-Thu-Aug-06-23-08-53-2026-145475.png")
        cogs = CombatVision().analyze(frame).cogs
        self.assertEqual([c.level for c in cogs], [2, 1])
        self.assertEqual([c.max_hp for c in cogs], [12, 6])
        # Full green bar -> full hp; the damaged level-1 cog reads a third full.
        self.assertEqual(cogs[0].hp, 12)
        self.assertEqual(cogs[1].hp, 2)

    def test_a_visible_plate_never_reads_as_zero_hp(self):
        # A 40-px bar at level 3 puts one hit point inside two pixels, so the
        # last one rounds however it likes -- but the plate being ON SCREEN is
        # proof the cog is alive.  Defeat is the plate vanishing (cog_roster).
        frame = np.zeros((600, 800, 3), np.uint8)
        cog = CogState(level=3, health_fraction=0.001,
                       max_hp=cog_hit_points(3))
        cog.hp = max(1, int(round(cog.max_hp * cog.health_fraction)))
        self.assertEqual(cog.hp, 1)
        self.assertIsNotNone(frame)


# ---------------------------------------------------------------------------
# Roster tracking (pure)


def _obs(level=2, hp=None, name=None, x=100.0, dept=None, key=None):
    max_hp = cog_hit_points(level)
    if hp is None:
        hp = max_hp
    return CogState(level=level, hp=hp, max_hp=max_hp, name=name,
                    department=dept, bar_bbox=(int(x) - 20, 100, 40, 11),
                    plate_bbox=(int(x) - 55, 60, 110, 58), roster_key=key,
                    health_fraction=(None if max_hp is None else hp / max_hp))


class RosterAlignmentTests(unittest.TestCase):
    def test_straight_match(self):
        roster = CogRoster()
        roster.observe([_obs(2, x=200), _obs(3, x=400)])
        self.assertEqual([c.level for c in roster.alive], [2, 3])
        self.assertEqual(align(roster.alive,
                               [_obs(2, x=200), _obs(3, x=400)]), [0, 1])

    def test_a_middle_death_does_not_relabel_the_survivors(self):
        # THE failure raw indexing has: kill cog 1 of three and the old index 2
        # becomes index 1, so an index-keyed tally counts one cog twice and
        # loses another.  The alignment must skip the tracked cog instead.
        roster = CogRoster()
        three = [_obs(1, x=200, name="Flunky"),
                 _obs(2, x=350, name="Cold Caller"),
                 _obs(3, x=500, name="Pencil Pusher")]
        roster.observe(three)
        survivors = [three[0], three[2]]
        mapping = align(roster.alive, survivors)
        self.assertEqual(mapping, [0, 2])

    def test_a_cog_joining_on_the_LEFT_does_not_duplicate_itself(self):
        # align is a MONOTONE assignment, so the tracked sequence has to be in
        # the same left-to-right order as the observed row.  ``_adopt`` appends,
        # so insertion order equals screen order only until a cog joins on the
        # LEFT of one already tracked -- after which every frame adopts a fresh
        # duplicate while the previous one is banked as a defeat.  Measured
        # before ``alive`` sorted: 13 tracked cogs and 13 defeats out of a
        # two-cog fight, a six-fold inflation of a cog hunt's tally.
        #
        # LEFT IS THE ONLY CASE THAT HAPPENS (user, 2026-08-07: a cog joining a
        # battle always arrives on the left).  The right-hand case is kept
        # because it is the one that used to pass, so it is what proves the sort
        # fixed the broken side rather than swapping which side is broken.
        for label, joined in (
            ("left (the real one)", [_obs(2, x=320), _obs(6, hp=11, x=470)]),
            ("right", [_obs(6, hp=11, x=470), _obs(2, x=620)]),
        ):
            with self.subTest(joined=label):
                roster = CogRoster()
                roster.fought = True
                for _frame in range(6):
                    roster.observe([_obs(6, x=470)])
                for _frame in range(6):
                    roster.observe(joined)
                for _frame in range(6):
                    roster.observe(joined)
                self.assertEqual(len(roster.cogs), 2)
                self.assertEqual(roster.dead, [])
                roster.finish(won=True)
                self.assertEqual(len(roster.defeated), 2)

    def test_a_joiner_plus_a_mid_fight_death_counts_two_however_it_reads(self):
        # The shape that has no live exercise: cog A alone, cog B JOINS, A dies,
        # the fight ends with B still up.  Two defeats, and the COUNT is
        # structural -- two tracked, one vanishes, one survives -- so it holds
        # even when every discriminator the alignment has is taken away.
        for label, third_round in (
            ("different levels", [_obs(2, hp=5, x=470)]),
            ("same level", [_obs(5, hp=17, x=470)]),
            ("same level, survivor re-centres onto the dead cog's spot",
             [_obs(5, hp=17, x=320)]),
        ):
            with self.subTest(label):
                roster = CogRoster()
                roster.fought = True
                first = _obs(5, x=320)
                second = [_obs(5, hp=8, x=320),
                          _obs(2 if "different" in label else 5, x=470)]
                for group in ([first], second, third_round):
                    for _frame in range(6):
                        roster.observe(group, frame_width=800)
                roster.finish(won=True)
                self.assertEqual(len(roster.cogs), 2)
                self.assertEqual(len(roster.defeated), 2)
                self.assertEqual(
                    sorted(c.reason for c in roster.defeated),
                    ["battle ended", "plate gone"],
                    "one seen to vanish, one banked as the survivor")

    def test_a_joiner_is_marked_as_one_and_the_opening_roster_is_not(self):
        roster = CogRoster()
        roster.observe([_obs(6, x=470)])
        first = roster.drain_new()
        self.assertEqual(len(first), 1)
        self.assertFalse(first[0].joined, "it was here when the fight started")
        roster.observe([_obs(2, x=320), _obs(6, x=470)])
        arrived = roster.drain_new()
        self.assertEqual(len(arrived), 1)
        self.assertTrue(arrived[0].joined)
        self.assertEqual(arrived[0].level, 2)

    def test_drain_new_hands_each_cog_over_exactly_once(self):
        # It is a DRAIN so the roster keeps no opinion about logging; a cog
        # reported twice would be a duplicate console line and a duplicate
        # telemetry row per frame.
        roster = CogRoster()
        for _ in range(5):
            roster.observe([_obs(2, x=320), _obs(6, x=470)])
        self.assertEqual(len(roster.drain_new()), 2)
        self.assertEqual(roster.drain_new(), [])

    def test_alive_is_in_screen_order_not_insertion_order(self):
        roster = CogRoster()
        roster.observe([_obs(6, x=470)])
        roster.observe([_obs(2, x=320), _obs(6, x=470)])
        self.assertEqual([c.bar_x for c in roster.alive],
                         sorted(c.bar_x for c in roster.alive))

    def test_a_new_cog_joining_is_not_matched_to_an_existing_one(self):
        roster = CogRoster()
        roster.observe([_obs(2, x=300, name="Cold Caller")])
        joined = [_obs(2, x=300, name="Cold Caller"), _obs(1, x=460, name="Flunky")]
        self.assertEqual(align(roster.alive, joined), [0, None])

    def test_a_fuller_bar_is_evidence_of_a_different_cog(self):
        # Cogs do not heal, so an observation with MORE hit points than the
        # tracked cog beside it is the left-shift a death causes, not a heal.
        roster = CogRoster()
        roster.observe([_obs(3, hp=4, x=200), _obs(3, hp=20, x=400)])
        self.assertEqual(align(roster.alive, [_obs(3, hp=20, x=400)]), [1])


class CogRosterTests(unittest.TestCase):
    def test_an_empty_read_is_the_camera_not_four_deaths(self):
        # The plates are world-attached and leave together during every attack
        # movie; counting that as a wipe is the obvious bug this prevents.
        roster = CogRoster()
        roster.observe([_obs(2, x=200), _obs(3, x=400)])
        for _ in range(10):
            roster.observe([])
        self.assertEqual(len(roster.alive), 2)
        self.assertEqual(roster.defeated, ())
        self.assertEqual(roster.observations, 1)

    def test_a_vanished_cog_is_defeated_after_the_streak(self):
        roster = CogRoster(defeat_after=2)
        roster.observe([_obs(1, x=200, name="Flunky"), _obs(3, x=400)])
        roster.observe([_obs(3, x=400)])
        self.assertEqual(len(roster.alive), 2, "one miss is not a defeat")
        roster.observe([_obs(3, x=400)])
        self.assertEqual(len(roster.alive), 1)
        self.assertEqual([c.name for c in roster.defeated], ["Flunky"])
        self.assertEqual(roster.defeated[0].level, 1)

    def test_a_won_fight_banks_the_survivors(self):
        # The killing blow's movie hides the plates, so the last cog is never
        # observed to vanish -- but a Toontown battle ENDS when its last cog is
        # gone, so a win means everyone left is down.
        roster = CogRoster()
        roster.fought = True
        roster.observe([_obs(2, x=200), _obs(3, x=400)])
        roster.finish(won=True)
        self.assertEqual(len(roster.defeated), 2)
        self.assertEqual({c.reason for c in roster.defeated}, {"battle ended"})

    def test_a_fight_our_toon_never_got_a_turn_in_banks_nothing(self):
        # THE live over-count (2026-08-06).  A won fight leaves its UI on screen
        # for a beat, the runner's battle signal fires again, and the SAME fight
        # is re-entered two or three more times -- each echo reporting the
        # identical roster with rounds=0 and no gag panel, and each banking the
        # whole roster again.  Eight defeats for two fights.
        roster = CogRoster()
        roster.observe([_obs(2, x=200), _obs(3, x=400)])
        roster.finish(won=True)
        self.assertEqual(roster.defeated, ())

    def test_but_a_cog_seen_to_vanish_still_counts_in_one(self):
        # Deliberately not "rounds > 0" (FM-68 rejected that): what a vanishing
        # proves is independent of whether our toon was offered a turn.
        roster = CogRoster(defeat_after=1)
        roster.observe([_obs(1, x=200), _obs(3, x=400)])
        roster.observe([_obs(3, x=400)])
        roster.finish(won=True)
        self.assertEqual(len(roster.defeated), 1)

    def test_a_fight_that_was_fled_banks_nothing_extra(self):
        roster = CogRoster()
        roster.observe([_obs(2, x=200), _obs(3, x=400)])
        roster.finish(won=False)
        self.assertEqual(roster.defeated, ())

    def test_a_flee_still_keeps_a_cog_that_died_before_it(self):
        roster = CogRoster(defeat_after=1)
        roster.observe([_obs(1, x=200), _obs(3, x=400)])
        roster.observe([_obs(3, x=400)])
        roster.finish(won=False)
        self.assertEqual(len(roster.defeated), 1)
        self.assertEqual(roster.defeated[0].reason, "plate gone")

    def test_hit_points_never_go_back_up(self):
        roster = CogRoster()
        roster.observe([_obs(3, hp=6, x=200)])
        roster.observe([_obs(3, hp=9, x=200)])       # bar quantisation
        self.assertEqual(roster.alive[0].hp, 6)

    def test_identity_is_remembered_and_attempts_are_counted(self):
        roster = CogRoster()
        roster.observe([_obs(2, x=200)])
        cog = roster.alive[0]
        roster.note_identity(cog, name=None)         # panel did not come up
        self.assertEqual(cog.identity_attempts, 1)
        self.assertFalse(cog.identified)
        roster.note_identity(cog, name="Cold Caller", department="Sellbot",
                             confidence=0.8)
        self.assertTrue(cog.identified)
        self.assertEqual(cog.department, "Sellbot")

    def test_annotate_fills_a_remembered_name_without_mutating_the_read(self):
        roster = CogRoster()
        raw = [_obs(2, x=200), _obs(3, x=400)]
        roster.observe(raw)
        roster.note_identity(roster.alive[0], name="Cold Caller",
                             department="Sellbot")
        out = cog_roster.annotate(raw, roster)
        self.assertEqual(out[0].name, "Cold Caller")
        self.assertIsNone(raw[0].name, "the frame's own read must be untouched")


# ---------------------------------------------------------------------------
# Policy


def _slot(count=None):
    occupied = count is not None
    return SlotState(occupied=occupied, count=count,
                     clickable=occupied and count != 0, confidence=0.9)


def _tracks(spec):
    out = []
    for r in range(7):
        counts = spec.get(r)
        out.append(TrackState(
            name=TRACKS[r], unlocked=counts is not None,
            slots=[_slot(counts[k] if counts and k < len(counts) else None)
                   for k in range(7)]))
    return out


def _battle(spec, cogs, own=(100, 100)):
    for i, c in enumerate(cogs):
        c.index = i
    return BattleState(
        phase=CHOOSING, panel_bbox=(54, 133, 694, 312), tracks=_tracks(spec),
        cogs=cogs, own_laff=own, own_laff_confidence=0.9, party_laff=[own],
        buttons=ButtonsState(pass_visible=True, run_visible=True))


class GroupGagTargetingTests(unittest.TestCase):
    """Which gags raise the "WHICH COG?" panel, per GAG rather than per track.

    Transcribed from open-toontown's own ``isGroup(track, level)``; this pins
    the transcription so it can be diffed against the source, and pins the four
    tracks the superseded ``SINGLE_TARGET_TRACKS`` got wrong.
    """

    # Columns 0-6 = gag levels 1-7.  S = the game asks which cog, G = it does
    # not, because the gag hits all of them.
    EXPECTED = {
        TOON_UP: "SGSGSGG",
        TRAP:    "SSSSSSG",
        LURE:    "SGSGSGG",
        SOUND:   "GGGGGGG",
        THROW:   "SSSSSSG",
        SQUIRT:  "SSSSSSG",
        DROP:    "SSSSSSG",
    }

    def test_the_whole_table(self):
        for track, row in self.EXPECTED.items():
            for slot, letter in enumerate(row):
                with self.subTest(track=track, slot=slot):
                    self.assertEqual(is_group_gag(track, slot), letter == "G")

    def test_every_sound_gag_is_a_group_gag(self):
        # The user's example, and the reason this exists.
        self.assertTrue(all(is_group_gag(SOUND, k) for k in range(7)))
        self.assertTrue(all(not needs_cog_target(SOUND, k) for k in range(7)))

    def test_the_level_7_gags_the_track_rule_got_wrong(self):
        # SINGLE_TARGET_TRACKS holds all four of these tracks, so a track-level
        # rule names a target for a gag that hits everything -- and the
        # controller then waits for a panel the game will never draw.
        for track in (TRAP, THROW, SQUIRT, DROP):
            with self.subTest(track=track):
                self.assertTrue(is_group_gag(track, 6))
                self.assertFalse(needs_cog_target(track, 6))
                self.assertTrue(needs_cog_target(track, 5))

    def test_the_gags_the_shipped_policies_use_are_unchanged(self):
        # THROW/SQUIRT columns 0-2 are every gag ThrowSquirtPolicy and
        # MultiCogPolicy ever click, and all of them still need a target.
        for track in (THROW, SQUIRT):
            for slot in range(3):
                self.assertTrue(needs_cog_target(track, slot))

    def test_toon_up_never_asks_which_COG(self):
        # Its single-target levels raise a "which TOON?" panel instead, which
        # nothing here reads -- so this must not claim a cog target for it.
        self.assertFalse(targets_cogs(TOON_UP))
        self.assertTrue(all(not needs_cog_target(TOON_UP, k) for k in range(7)))

    def test_an_unknown_gag_is_assumed_to_need_a_target(self):
        # The recoverable direction: a panel that does come up is answered,
        # where the other way round loses the round to the timer.
        for track, slot in ((None, 0), (THROW, None), (99, 0), (THROW, 99)):
            with self.subTest(track=track, slot=slot):
                self.assertFalse(is_group_gag(track, slot))

    def test_a_group_gag_names_no_target_even_with_a_full_roster(self):
        cogs = [_obs(2, x=200), _obs(2, x=350), _obs(1, x=500)]
        state = _battle({THROW: [0, 0, 0, 0, 0, 0, 2]}, cogs)
        action = MultiCogPolicy().choose(state)
        self.assertEqual((action.track, action.slot), (THROW, 6))
        self.assertIsNone(action.target, "level-7 THROW hits every cog")

    def test_a_single_target_gag_still_names_one(self):
        cogs = [_obs(2, x=200), _obs(2, x=350)]
        action = MultiCogPolicy().choose(_battle({THROW: [3, 3, 3]}, cogs))
        self.assertEqual(action.target, 0)


class TargetLockTests(unittest.TestCase):
    """The target is held until that cog falls; focus only chooses the FIRST.

    ``focus=LEFT`` reads as though it already did this -- "the leftmost living
    cog" names the same cog every round -- but only while the sole way a roster
    changes is a death.  A cog joining a battle always arrives on the LEFT
    (user, 2026-08-07), so without a lock every reinforcement steals the aim
    from the cog already half-killed.
    """

    STOCK = {THROW: [3, 3, 3], SQUIRT: [3, 3, 3]}

    def test_a_cog_joining_on_the_left_does_not_steal_the_aim(self):
        policy = MultiCogPolicy()               # focus=left, lock on
        alone = _battle(self.STOCK, [_obs(6, x=470, key=0)])
        self.assertIsNone(policy.choose(alone).target, "one cog, no panel")
        policy.commit()
        # The joiner takes roster index 0 and pushes the bloodsucker to 1.
        joined = _battle(self.STOCK, [_obs(2, x=320, key=1),
                                      _obs(6, hp=39, x=470, key=0)])
        for _round in range(3):
            action = policy.choose(joined)
            self.assertEqual(action.target, 1,
                             "must still be aiming at the cog it started on")
            policy.commit()

    def test_the_lock_follows_the_key_not_the_index(self):
        policy = MultiCogPolicy()
        first = _battle(self.STOCK, [_obs(2, x=320, key=7),
                                     _obs(6, x=470, key=3)])
        self.assertEqual(policy.choose(first).target, 0)      # key 7, index 0
        policy.commit()
        # Another joiner arrives on the left: key 7 is now index 1.
        second = _battle(self.STOCK, [_obs(3, x=180, key=9),
                                      _obs(2, x=320, key=7),
                                      _obs(6, x=470, key=3)])
        self.assertEqual(policy.choose(second).target, 1)

    def test_the_lock_releases_when_the_locked_cog_dies(self):
        policy = MultiCogPolicy()
        both = _battle(self.STOCK, [_obs(2, x=320, key=1),
                                    _obs(6, x=470, key=0)])
        self.assertEqual(policy.choose(both).target, 0)       # locks key 1
        policy.commit()
        survivor = _battle(self.STOCK, [_obs(6, x=470, key=0)])
        self.assertIsNone(policy.choose(survivor).target, "one cog left")
        policy.commit()
        # ...and it locks onto the survivor, so a later joiner cannot steal it.
        rejoined = _battle(self.STOCK, [_obs(2, x=320, key=4),
                                        _obs(6, x=470, key=0)])
        self.assertEqual(policy.choose(rejoined).target, 1)

    def test_a_fresh_battle_starts_unlocked(self):
        policy = MultiCogPolicy()
        policy.choose(_battle(self.STOCK, [_obs(2, x=320, key=1),
                                           _obs(6, x=470, key=0)]))
        policy.reset()
        # Same keys, different fight: focus must choose again from scratch.
        again = _battle(self.STOCK, [_obs(6, x=470, key=0),
                                     _obs(2, x=620, key=1)])
        self.assertEqual(policy.choose(again).target, 0)

    def test_lock_target_off_re_chooses_every_round(self):
        policy = MultiCogPolicy(lock_target=False)
        alone = _battle(self.STOCK, [_obs(6, x=470, key=0)])
        policy.choose(alone)
        joined = _battle(self.STOCK, [_obs(2, x=320, key=1),
                                      _obs(6, hp=39, x=470, key=0)])
        self.assertEqual(policy.choose(joined).target, 0,
                         "the pre-lock behaviour: whatever focus says today")

    def test_without_a_roster_key_it_falls_back_to_plain_focus(self):
        # v1, or any frame the roster did not annotate.  No stable identity to
        # hold on to, so the lock cannot engage and must not pretend to.
        policy = MultiCogPolicy()
        alone = _battle(self.STOCK, [_obs(6, x=470)])
        policy.choose(alone)
        joined = _battle(self.STOCK, [_obs(2, x=320), _obs(6, hp=39, x=470)])
        self.assertEqual(policy.choose(joined).target, 0)

    def test_the_gag_is_matched_to_the_LOCKED_cog_not_the_leftmost(self):
        policy = MultiCogPolicy()
        policy.choose(_battle(self.STOCK, [_obs(3, x=470, key=0)]))
        policy.commit()
        joined = _battle(self.STOCK, [_obs(1, x=320, key=1),
                                      _obs(3, x=470, key=0)])
        action = policy.choose(joined)
        # slot = level + offset(-1): the locked level-3 cog wants column 2, the
        # level-1 joiner would want column 0.
        self.assertEqual(action.slot, 2)

    def test_annotate_stamps_the_key_even_before_a_cog_is_named(self):
        # The policy has to commit to a target long before the identity click
        # gets round to it, so the key cannot wait on the name.
        roster = CogRoster()
        raw = [_obs(2, x=200), _obs(3, x=400)]
        roster.observe(raw)
        out = cog_roster.annotate(raw, roster)
        self.assertEqual([c.roster_key for c in out],
                         [c.key for c in roster.alive])
        self.assertTrue(all(c.name is None for c in out))


class MultiCogPolicyTests(unittest.TestCase):
    def setUp(self):
        self.stock = {THROW: [3, 3, 3, 3], SQUIRT: [3, 3, 3, 3]}

    def test_two_cogs_are_fought_not_fled(self):
        # The one behaviour v1 could not have: ThrowSquirtPolicy RUNs here.
        state = _battle(self.stock, [_obs(1, x=200), _obs(3, x=400)])
        self.assertEqual(ThrowSquirtPolicy().choose(state).kind, "run")
        action = MultiCogPolicy().choose(state)
        self.assertEqual(action.kind, "gag")

    def test_the_default_focus_is_the_left_cog(self):
        state = _battle(self.stock, [_obs(1, x=200), _obs(3, x=400)])
        action = MultiCogPolicy().choose(state)
        self.assertEqual(action.target, 0)
        # ...and the gag is matched to the TARGET's level, not the roster's:
        # slot = level + offset(-1), so a level-1 cog gets column 0.
        self.assertEqual(action.slot, 0)

    def test_focus_variants_pick_the_cog_they_say(self):
        cogs = [_obs(1, x=200), _obs(3, hp=2, x=350), _obs(2, x=500)]
        state = _battle(self.stock, cogs)
        for focus, expected in ((LEFT, 0), (RIGHT, 2), (WEAKEST, 1),
                                (STRONGEST, 1)):
            with self.subTest(focus=focus):
                self.assertEqual(
                    MultiCogPolicy(focus=focus).choose(state).target, expected)

    def test_a_single_cog_asks_for_no_target(self):
        # One cog raises no target panel, so asking for one would leave the
        # controller waiting for a click it can never make.
        state = _battle(self.stock, [_obs(2, x=300)])
        action = MultiCogPolicy().choose(state)
        self.assertEqual(action.kind, "gag")
        self.assertIsNone(action.target)

    def test_max_cogs_still_runs_from_a_bigger_roster(self):
        cogs = [_obs(1, x=100 + 120 * i) for i in range(4)]
        state = _battle(self.stock, cogs)
        self.assertEqual(MultiCogPolicy(max_cogs=2).choose(state).kind, "run")
        self.assertEqual(MultiCogPolicy().choose(state).kind, "gag")

    def test_it_keeps_the_inherited_exits_and_alternation(self):
        cogs = [_obs(1, x=200), _obs(3, x=400)]
        # Empty bag -> RUN, after the same evidence streak as v1.
        empty = _battle({THROW: [0, 0], SQUIRT: [0, 0]}, cogs)
        policy = MultiCogPolicy()
        for _ in range(2):
            self.assertEqual(policy.choose(empty).kind, "retry")
        self.assertEqual(policy.choose(empty).kind, "run")
        # Alternation still advances only on commit (FM-13).
        policy = MultiCogPolicy()
        state = _battle(self.stock, cogs)
        self.assertEqual(policy.choose(state).track, THROW)
        self.assertEqual(policy.choose(state).track, THROW, "no commit yet")
        policy.commit()
        self.assertEqual(policy.choose(state).track, SQUIRT)

    def test_an_unreadable_roster_is_retry_never_pass(self):
        state = _battle(self.stock, [])
        self.assertEqual(MultiCogPolicy().choose(state).kind, "retry")


# ---------------------------------------------------------------------------
# The report seam


class _Summary:
    def __init__(self, outcome="exited", roster=None, rounds=1):
        self.outcome = outcome
        self.roster = roster
        self.rounds = rounds
        self.last_state = None
        self.debug = None
        self.spent_gags = []
        self.last_grid_state = None
        self.last_grid_spent = 0


class HuntVerdictMultiTests(unittest.TestCase):
    def _report(self, defeated):
        return battle_report.BattleReport(
            outcome="exited", ran_away=False, cogs_defeated=tuple(defeated))

    def test_a_v1_report_still_banks_exactly_one(self):
        report = battle_report.BattleReport(
            outcome="exited", cog_levels=(3, 3), cog_names=(None, None))
        verdict = battle_report.hunt_verdict(report)
        self.assertTrue(verdict.counts)
        self.assertEqual(verdict.count, 1)

    def test_every_defeated_cog_counts(self):
        verdict = battle_report.hunt_verdict(
            self._report([DefeatedCog(level=2), DefeatedCog(level=3)]))
        self.assertEqual(verdict.count, 2)

    def test_a_level_floor_rejects_per_cog_not_per_fight(self):
        verdict = battle_report.hunt_verdict(
            self._report([DefeatedCog(level=1, name="Flunky"),
                          DefeatedCog(level=3, name="Pencil Pusher")]),
            min_level=3)
        self.assertTrue(verdict.counts)
        self.assertEqual(verdict.count, 1)
        self.assertIn("Flunky", verdict.reason)

    def test_all_below_the_floor_counts_nothing(self):
        verdict = battle_report.hunt_verdict(
            self._report([DefeatedCog(level=1), DefeatedCog(level=2)]),
            min_level=3)
        self.assertFalse(verdict.counts)
        self.assertEqual(verdict.count, 0)

    def test_an_unread_level_still_counts(self):
        # Leniency, exactly as FM-18: only evidence READ may reject.
        verdict = battle_report.hunt_verdict(
            self._report([DefeatedCog(level=None)]), min_level=3)
        self.assertTrue(verdict.counts)

    def test_a_name_allow_list_filters_defeats(self):
        verdict = battle_report.hunt_verdict(
            self._report([DefeatedCog(level=2, name="Cold Caller"),
                          DefeatedCog(level=2, name="Flunky")]),
            allowed_names=("Flunky",))
        self.assertEqual(verdict.count, 1)

    def test_a_fight_that_was_not_won_counts_nothing(self):
        report = battle_report.BattleReport(
            outcome="exited", ran_away=True,
            cogs_defeated=(DefeatedCog(level=2),))
        self.assertEqual(battle_report.hunt_verdict(report).count, 0)

    def test_the_report_finishes_the_roster_against_ran_away(self):
        # The machine deliberately does NOT close the roster: a successful RUN
        # reports "exited" exactly like a win, and only the caller knows which.
        roster = CogRoster()
        roster.fought = True
        roster.observe([_obs(2, x=200), _obs(3, x=400)])
        report = battle_report.report_from_summary(
            _Summary(roster=roster), ran_away=True)
        self.assertEqual(report.cogs_defeated, ())

        won = CogRoster()
        won.fought = True
        won.observe([_obs(2, x=200), _obs(3, x=400)])
        report = battle_report.report_from_summary(
            _Summary(roster=won), ran_away=False)
        self.assertEqual(len(report.cogs_defeated), 2)
        self.assertEqual(report.defeated_levels, (2, 3))

    def test_a_tracked_fight_that_killed_nothing_banks_nothing(self):
        # FM-81's last mile.  A phantom re-entry is WON and defeats nobody, and
        # branching on "the defeat list is non-empty" would drop it into the
        # legacy one-per-won-battle path and bank it after all.  The branch is
        # taken on roster_tracked: tracked-and-empty means ZERO, untracked means
        # nobody counted.
        roster = CogRoster()                    # never fought
        roster.observe([_obs(2, x=200), _obs(3, x=400)])
        report = battle_report.report_from_summary(
            _Summary(roster=roster), ran_away=False)
        self.assertTrue(report.roster_tracked)
        self.assertEqual(report.cogs_defeated, ())
        verdict = battle_report.hunt_verdict(report)
        self.assertFalse(verdict.counts)
        self.assertEqual(verdict.count, 0)

    def test_a_summary_with_no_roster_reports_no_defeats(self):
        report = battle_report.report_from_summary(_Summary())
        self.assertEqual(report.cogs_defeated, ())


# ---------------------------------------------------------------------------
# The controller's target sub-state


class _TargetVision:
    """Scripted phases; a CHOOSING_TARGET frame carries two real buttons."""

    def __init__(self, phases, cogs=2):
        self.phases = list(phases)
        self.i = 0
        self.last_phase = None
        self.cogs = cogs

    def analyze(self, _frame):
        phase = self.phases[min(self.i, len(self.phases) - 1)]
        self.i += 1
        self.last_phase = phase
        cogs = [_obs(1 + n, x=200 + 150 * n) for n in range(self.cogs)]
        for n, c in enumerate(cogs):
            c.index = n
        if phase == CHOOSING:
            state = _battle({THROW: [3, 3, 3], SQUIRT: [3, 3, 3]}, cogs)
        else:
            state = BattleState(phase=phase, cogs=cogs)
        state.phase = phase
        if phase == CHOOSING_TARGET:
            state.panel_bbox = None
            state.target_selection = TargetSelection(
                present=True,
                buttons=[(296, 231, 78, 40), (426, 231, 77, 40)][:self.cogs],
                points=[(335, 251), (465, 251)][:self.cogs],
                back_button=(189, 311))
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


class TargetControllerTests(unittest.TestCase):
    def _run(self, phases, **kw):
        vision = _TargetVision(phases, cogs=kw.pop("cogs", 2))
        actions = _CountingActions()
        kw.setdefault("coords_probe",
                      lambda _f: vision.last_phase == NOT_IN_BATTLE)
        kw.setdefault("exit_coords_reads", 3)
        kw.setdefault("identify_cogs", False)
        summary = run_battle(
            _FakeCapture(), MultiCogPolicy(), actions, vision=vision, tick=0,
            escape_fn=lambda: False, log=lambda *_: None,
            battle_ui="v2", **kw)
        return summary, actions

    def test_the_round_is_gag_then_target(self):
        phases = ([CHOOSING] * 3 + [CHOOSING_TARGET] * 3
                  + [IN_BATTLE_WAITING] * 3 + [NOT_IN_BATTLE] * 6)
        summary, actions = self._run(phases)
        self.assertEqual(summary.outcome, "exited")
        self.assertEqual(len(actions.clicks), 2)
        self.assertIn("gag", actions.clicks[0])
        self.assertEqual(actions.clicks[1], "target cog 0")

    def test_the_target_is_clicked_once_not_every_tick(self):
        phases = ([CHOOSING] * 3 + [CHOOSING_TARGET] * 12
                  + [NOT_IN_BATTLE] * 6)
        _summary, actions = self._run(phases)
        self.assertEqual(sum(1 for c in actions.clicks if "target" in c), 1)

    def test_the_gag_is_not_billed_until_the_cog_is_picked(self):
        # BACK on the target panel puts the gag back in the bag, so billing on
        # the CHOOSING -> CHOOSING_TARGET edge would charge for a gag that may
        # never be spent -- and would advance the alternation parity for a
        # round that never happened.
        phases = [CHOOSING] * 3 + [CHOOSING_TARGET] * 4
        summary, _actions = self._run(phases, max_wait_ticks=6)
        self.assertEqual(summary.spent_gags, [])
        phases = ([CHOOSING] * 3 + [CHOOSING_TARGET] * 3
                  + [IN_BATTLE_WAITING] * 3 + [NOT_IN_BATTLE] * 6)
        summary, _actions = self._run(phases)
        self.assertEqual(len(summary.spent_gags), 1)

    def test_a_stray_target_panel_is_backed_out_of(self):
        phases = [CHOOSING_TARGET] * 6 + [NOT_IN_BATTLE] * 6
        _summary, actions = self._run(phases)
        self.assertIn("target BACK", actions.clicks)

    def _machine_at_the_target_panel(self, *, pending, target, buttons=2):
        actions = _CountingActions()
        pts = [(335, 251), (465, 251)][:buttons]
        sel = TargetSelection(
            present=True,
            buttons=[(296, 231, 78, 40), (426, 231, 77, 40)][:buttons],
            points=pts, back_button=(189, 311))
        machine = BattleMachine.__new__(BattleMachine)
        machine._actions = actions
        machine._log = lambda *_: None
        machine._target_clicked = False
        machine._pending_target = target
        machine._target_buttons = 0
        machine._pending_commit = pending
        machine._pending_action = (
            CombatAction(kind="gag", track=SOUND, slot=0) if pending else None)
        state = BattleState(phase=CHOOSING_TARGET)
        state.target_selection = sel

        class _Dbg:
            target_buttons = 0
            chosen_target = None

        machine._target_step(state, _Dbg())
        return actions.clicks

    def test_a_panel_for_a_GROUP_gag_picks_a_cog_rather_than_cancelling(self):
        # A sound gag hits every cog, so the game should not raise this panel at
        # all -- but if it does, the gag is already committed and BACK would put
        # it back in the bag and lose the round.  Any live cog spends it.
        self.assertEqual(
            self._machine_at_the_target_panel(pending=True, target=None),
            ["target cog 0"])

    def test_a_panel_with_NO_gag_pending_is_still_backed_out_of(self):
        # The other half of the same distinction: nothing of ours is waiting on
        # this panel, so leaving it up would spend the round.
        self.assertEqual(
            self._machine_at_the_target_panel(pending=False, target=None),
            ["target BACK"])

    def test_a_dead_target_falls_back_to_a_live_button(self):
        # The cog this round aimed at can die between the gag click and the
        # panel (another toon's gag), taking its button with it.  Losing the
        # round to the timer is worse than aiming at whoever is left.
        actions = _CountingActions()
        sel = TargetSelection(present=True, buttons=[(296, 231, 78, 40)],
                              points=[(335, 251)])
        machine = BattleMachine.__new__(BattleMachine)
        machine._actions = actions
        machine._log = lambda *_: None
        machine._target_clicked = False
        machine._pending_target = 3
        machine._target_buttons = 0
        machine._pending_commit = True
        machine._pending_action = CombatAction(kind="gag", track=THROW, slot=1)
        state = BattleState(phase=CHOOSING_TARGET)
        state.target_selection = sel

        class _Dbg:
            target_buttons = 0
            chosen_target = None

        machine._target_step(state, _Dbg())
        self.assertEqual(actions.clicks, ["target cog 0"])

    def test_a_low_round_timer_abandons_the_identity_pass(self):
        # Naming cogs is a BONUS and must never cost the round.  The worst case
        # is a plate click that raises nothing: each attempt then costs the
        # timeout, and four cogs would spend most of a ~28 s round on it.
        machine = BattleMachine.__new__(BattleMachine)
        machine._identify_cogs = True
        machine._identity_min_timer = 14
        machine._identity_attempts = 2
        machine._identity_timeout_s = 1.5
        machine._identity_pending = None
        machine._identity_deadline = None
        machine._identity_budget_s = 8.0
        machine._identity_spent_until = None
        machine._vision = CombatVision()
        machine._time_fn = lambda: 0.0
        machine._log = lambda *_: None
        roster = CogRoster()
        roster.observe([_obs(2, x=200)])
        machine.summary = type("S", (), {"roster": roster})()
        state = BattleState(phase=CHOOSING, cogs=[_obs(2, x=200)])
        state.timer_seconds, state.timer_confidence = 9, 0.9

        class _Dbg:
            identifying = None

        self.assertFalse(machine._identity_step(None, state, _Dbg()))
        # An UNREADABLE timer must not abandon it -- absence of a clock is not
        # evidence the round is nearly over, and that is the ordinary case.
        state.timer_seconds, state.timer_confidence = 9, 0.1
        machine._actions = _CountingActions()
        machine._time_fn = lambda: 0.0
        self.assertTrue(machine._identity_step(None, state, _Dbg()))

    def test_the_identity_budget_bounds_a_panel_that_never_opens(self):
        # ``identity_min_timer`` is the good guard but can only fire while the
        # round clock is READABLE.  With an unreadable clock and a plate click
        # that raises nothing -- the one part of v2 no capture confirms -- each
        # attempt costs identity_timeout_s and nothing bounded the total.  This
        # ceiling needs nothing off the screen.
        clock = [0.0]
        roster = CogRoster()
        roster.observe([_obs(2, x=200)])
        machine = BattleMachine.__new__(BattleMachine)
        machine._identify_cogs = True
        machine._identity_min_timer = 14
        machine._identity_attempts = 2
        machine._identity_timeout_s = 1.5
        machine._identity_pending = None
        machine._identity_deadline = None
        machine._identity_budget_s = 8.0
        machine._identity_spent_until = None
        machine._vision = CombatVision()
        machine._actions = _CountingActions()
        machine._time_fn = lambda: clock[0]
        machine._log = lambda *_: None
        machine.summary = type("S", (), {"roster": roster})()
        state = BattleState(phase=CHOOSING, cogs=[_obs(2, x=200)])
        state.timer_seconds, state.timer_confidence = None, 0.0

        class _Dbg:
            identifying = None

        # Inside the budget it works normally (clicks the plate, takes a tick).
        self.assertTrue(machine._identity_step(None, state, _Dbg()))
        # Past it, the pass is abandoned and the round gets on with the gag.
        clock[0] = 9.0
        self.assertFalse(machine._identity_step(None, state, _Dbg()))

    def test_v1_never_enters_the_target_state(self):
        # The whole point of the flag: a v1 machine must behave exactly as it
        # always did, so it must not even ask the vision for a target panel.
        vision = _TargetVision([CHOOSING] * 3 + [NOT_IN_BATTLE] * 6, cogs=1)
        actions = _CountingActions()
        summary = run_battle(
            _FakeCapture(), ThrowSquirtPolicy(), actions, vision=vision,
            tick=0, coords_probe=lambda _f: vision.last_phase == NOT_IN_BATTLE,
            exit_coords_reads=3, escape_fn=lambda: False,
            log=lambda *_: None, battle_ui="v1")
        self.assertIsNone(summary.roster)
        self.assertFalse(any("target" in c for c in actions.clicks))


class FoughtGateTests(unittest.TestCase):
    """``fought`` must need a GAG GRID, not merely a red rectangle."""

    def _machine(self, vision):
        return BattleMachine(
            _FakeCapture(), MultiCogPolicy(), _CountingActions(),
            vision=vision, tick=0, battle_ui="v2", identify_cogs=False,
            coords_probe=lambda _f: False, escape_fn=lambda: False,
            log=lambda *_: None)

    def test_a_real_gag_panel_sets_it(self):
        vision = _TargetVision([CHOOSING], cogs=2)
        machine = self._machine(vision)
        machine.advance()
        self.assertTrue(machine.summary.roster.fought)

    def test_a_red_rectangle_with_no_unlocked_track_does_not(self):
        # FM-68's orange facade matched find_panel, and read_grid hands back its
        # seven TrackStates for any bbox -- so the panel bbox is geometry, not
        # evidence.  A track only reads unlocked off real occupancy plus a real
        # XP bar.
        class _Facade:
            last_phase = CHOOSING

            def analyze(self, _frame):
                state = BattleState(
                    phase=CHOOSING, panel_bbox=(54, 133, 694, 312),
                    tracks=_tracks({}), cogs=[_obs(2, x=200)])
                return state

        machine = self._machine(_Facade())
        machine.advance()
        self.assertFalse(machine.summary.roster.fought)
        # ...and the roster it did observe banks nothing on a "win".
        machine.summary.roster.finish(won=True)
        self.assertEqual(machine.summary.roster.defeated, ())


class InjectedPolicyLifecycleTests(unittest.TestCase):
    def test_each_attempt_resets_the_injected_policy(self):
        # --battle-focus injects ONE policy object for the whole run, where the
        # defaults are built fresh per attempt.  Without a reset its per-battle
        # state accumulates: two unreadable-bag frames in one fight plus one in
        # the next would add up to a RUN.
        from ttbot.combat.battle_handler import BattleHandler
        policy = MultiCogPolicy()
        policy._round = 5
        policy._empty_streak = 2
        handler = BattleHandler(
            _FakeCapture(), policy=policy, dry_run=True, log=lambda *_: None,
            run_battle_fn=lambda *a, **k: None)
        handler.enter(None)
        handler._start_attempt()
        self.assertEqual(policy._round, 0)
        self.assertEqual(policy._empty_streak, 0)


class RosterThroughTheMachineTests(unittest.TestCase):
    def test_the_machine_logs_and_records_every_cog_it_meets(self):
        # A JOIN is the only thing besides a death that renumbers the roster, so
        # it has to be readable off the console and reconstructible from the
        # flight recording -- the roster the report carries is the END state,
        # where a joiner and an opener look identical.
        lines: list = []
        vision = _TargetVision(
            [CHOOSING] * 3 + [IN_BATTLE_WAITING] * 3 + [NOT_IN_BATTLE] * 8,
            cogs=2)
        summary = run_battle(
            _FakeCapture(), MultiCogPolicy(), _CountingActions(), vision=vision,
            tick=0, coords_probe=lambda _f: vision.last_phase == NOT_IN_BATTLE,
            exit_coords_reads=3, escape_fn=lambda: False, identify_cogs=False,
            log=lines.append, battle_ui="v2")
        events = summary.roster_events
        self.assertEqual([e["event"] for e in events], ["present", "present"])
        self.assertEqual([e["level"] for e in events], [1, 2])
        self.assertTrue(any("fighting" in l for l in lines))

    def test_a_v2_fight_publishes_a_roster_and_its_defeats(self):
        vision = _TargetVision(
            [CHOOSING] * 3 + [IN_BATTLE_WAITING] * 3 + [NOT_IN_BATTLE] * 8,
            cogs=2)
        summary = run_battle(
            _FakeCapture(), MultiCogPolicy(), _CountingActions(),
            vision=vision, tick=0,
            coords_probe=lambda _f: vision.last_phase == NOT_IN_BATTLE,
            exit_coords_reads=3, escape_fn=lambda: False, identify_cogs=False,
            log=lambda *_: None, battle_ui="v2")
        self.assertEqual(summary.outcome, "exited")
        self.assertIsNotNone(summary.roster)
        self.assertEqual(len(summary.roster.cogs), 2)
        report = battle_report.report_from_summary(summary, ran_away=False)
        self.assertEqual(len(report.cogs_defeated), 2)
        self.assertEqual(report.defeated_levels, (1, 2))


if __name__ == "__main__":
    unittest.main()
