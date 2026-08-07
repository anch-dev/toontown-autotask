"""Tests for the mission dashboard: status/battle panels + Start-Stop control.

The render helpers in :mod:`navigation_visualizer` are plain
``(image, data) -> ...`` functions (like ``draw_gap_strip``), so they are
asserted here on the drawn pixels / returned rect without ever opening a cv2
window.  The Start/Stop toggle logic is likewise a plain function exercised
against a fake runner.  ``MissionRunner.status()`` is checked for the fields the
dashboard consumes (battle_info / laff population).
"""

from __future__ import annotations

import unittest

import cv2 as cv
import numpy as np

from ttbot.dashboard import navigation_visualizer as viz
from ttbot.mission.mission_contracts import (
    BATTLE,
    DONE,
    DRIVING,
    FAILED,
    IDLE,
    AnomalyEvent,
    AnomalyKind,
    BotStatus,
)


def blank() -> np.ndarray:
    return np.zeros((720, 1840, 3), np.uint8)


def button_center(rect):
    x0, y0, x1, y1 = rect
    return ((x0 + x1) // 2, (y0 + y1) // 2)


class FakeRunner:
    """Minimal stand-in for MissionRunner's dashboard-facing surface."""

    def __init__(self, state: str = IDLE) -> None:
        self.state = state
        self.starts = 0
        self.stops = 0

    def start(self) -> None:
        self.starts += 1
        if self.state == IDLE:
            self.state = DRIVING

    def stop(self) -> None:
        self.stops += 1
        self.state = IDLE


# ---------------------------------------------------------------------------
# Button geometry + toggle logic
# ---------------------------------------------------------------------------

class ButtonGeometryTests(unittest.TestCase):
    def test_button_rect_deterministic(self) -> None:
        self.assertEqual(viz.start_button_rect(), viz.start_button_rect())
        x0, y0, x1, y1 = viz.start_button_rect()
        self.assertEqual(x1 - x0, viz.BUTTON_WIDTH)
        self.assertEqual(y1 - y0, viz.BUTTON_HEIGHT)

    def test_visualizer_property_matches_helper(self) -> None:
        import networkx as nx

        graph = nx.Graph()
        graph.add_node(0, pos=(0.0, 0.0))
        graph.add_node(1, pos=(1.0, 1.0))
        graph.add_edge(0, 1)
        self.assertEqual(
            viz.GraphVisualizer(graph).start_button_rect,
            viz.start_button_rect(),
        )

    def test_point_in_rect(self) -> None:
        rect = viz.start_button_rect()
        self.assertTrue(viz.point_in_rect(button_center(rect), rect))
        self.assertFalse(viz.point_in_rect((0, 0), rect))

    def test_button_label(self) -> None:
        self.assertEqual(viz.start_button_label(True), "STOP")
        self.assertEqual(viz.start_button_label(False), "START")


class ToggleLogicTests(unittest.TestCase):
    def test_running_predicate(self) -> None:
        self.assertTrue(viz.runner_is_running(FakeRunner(DRIVING)))
        self.assertTrue(viz.runner_is_running(FakeRunner(BATTLE)))
        for parked in (IDLE, DONE, FAILED):
            self.assertFalse(viz.runner_is_running(FakeRunner(parked)))

    def test_toggle_from_idle_starts(self) -> None:
        runner = FakeRunner(IDLE)
        viz.toggle_runner(runner)
        self.assertEqual((runner.starts, runner.stops), (1, 0))
        self.assertEqual(runner.state, DRIVING)

    def test_toggle_from_running_stops(self) -> None:
        runner = FakeRunner(DRIVING)
        viz.toggle_runner(runner)
        self.assertEqual((runner.starts, runner.stops), (0, 1))
        self.assertEqual(runner.state, IDLE)

    def test_click_inside_button_toggles(self) -> None:
        runner = FakeRunner(IDLE)
        rect = viz.start_button_rect()
        handled = viz.dashboard_click_toggles(
            runner, rect, cv.EVENT_LBUTTONDOWN, *button_center(rect)
        )
        self.assertTrue(handled)
        self.assertEqual(runner.starts, 1)

    def test_click_outside_button_ignored(self) -> None:
        runner = FakeRunner(IDLE)
        rect = viz.start_button_rect()
        handled = viz.dashboard_click_toggles(
            runner, rect, cv.EVENT_LBUTTONDOWN, 0, 0
        )
        self.assertFalse(handled)
        self.assertEqual(runner.starts, 0)

    def test_non_left_click_ignored(self) -> None:
        runner = FakeRunner(IDLE)
        rect = viz.start_button_rect()
        handled = viz.dashboard_click_toggles(
            runner, rect, cv.EVENT_MOUSEMOVE, *button_center(rect)
        )
        self.assertFalse(handled)
        self.assertEqual(runner.starts, 0)


# ---------------------------------------------------------------------------
# Status panel rendering
# ---------------------------------------------------------------------------

class StatusPanelTests(unittest.TestCase):
    def _panel_region(self, image):
        return image[
            viz.STATUS_PANEL_Y : viz.STATUS_PANEL_Y + 120,
            viz.STATUS_PANEL_X : viz.STATUS_PANEL_X + viz.STATUS_PANEL_WIDTH,
        ]

    def test_none_status_draws_nothing_returns_rect(self) -> None:
        image = blank()
        rect = viz.draw_status_panel(image, status=None)
        self.assertEqual(rect, viz.start_button_rect())
        self.assertEqual(int(image.max()), 0)

    def test_idle_with_task_draws_panel(self) -> None:
        image = blank()
        status = BotStatus(
            state=IDLE,
            controls_enabled=False,
            task_summary="DEFEAT_COG 6 Bloodsucker",
            leg_index=0,
            leg_count=2,
        )
        rect = viz.draw_status_panel(
            image, status=status, resolved_text="Loopy Lane: defeat 6x cogs"
        )
        self.assertEqual(rect, viz.start_button_rect())
        self.assertGreater(int(self._panel_region(image).max()), 0)

    def test_button_colour_reflects_running_state(self) -> None:
        # Idle -> START button is green (G channel dominant); running -> STOP
        # button is red (R channel dominant). BGR order.
        idle = blank()
        viz.draw_status_panel(
            idle, status=BotStatus(state=IDLE, controls_enabled=False)
        )
        running = blank()
        viz.draw_status_panel(
            running, status=BotStatus(state=DRIVING, controls_enabled=True)
        )
        # Sample the button fill near a corner, off the centred white label.
        x0, y0, _x1, _y1 = viz.start_button_rect()
        px, py = x0 + 5, y0 + 5
        b_i, g_i, r_i = (int(v) for v in idle[py, px])
        b_r, g_r, r_r = (int(v) for v in running[py, px])
        self.assertGreater(g_i, r_i)  # START is green
        self.assertGreater(r_r, g_r)  # STOP is red

    def test_driving_with_homing_and_door(self) -> None:
        image = blank()
        status = BotStatus(
            state=DRIVING,
            controls_enabled=True,
            task_summary="VISIT Jest for Laughs",
            leg_index=1,
            leg_count=3,
            leg_progress=0.5,
            last_anomaly=None,
        )
        rect = viz.draw_status_panel(
            image,
            status=status,
            resolved_text="Loopy Lane: enter 'Jest for Laughs'",
            homing_text="Bloodsucker lvl3 @ 12deg L",
            door_target="Jest for Laughs (node 5)",
        )
        self.assertEqual(rect, viz.start_button_rect())
        self.assertGreater(int(image.max()), 0)

    def test_controls_off_banner_renders(self) -> None:
        image = blank()
        viz.draw_status_panel(
            image, status=BotStatus(state=IDLE, controls_enabled=False)
        )
        # The CONTROLS: OFF row is red; some red pixel must exist in the panel.
        region = self._panel_region(image)
        self.assertTrue((region[:, :, 2] > 150).any())


# ---------------------------------------------------------------------------
# Battle panel rendering
# ---------------------------------------------------------------------------

class BattlePanelTests(unittest.TestCase):
    LEFT = 1120  # graph_width (720) + coordinate_width (400)

    def test_summary_renders(self) -> None:
        image = blank()
        viz.draw_battle_panel(
            image,
            x=self.LEFT,
            y=38,
            width=1840 - self.LEFT,
            height=682,
            summary="outcome=exited | rounds=3 | levels=2,3",
            dry_run=True,
        )
        self.assertGreater(int(image[:, self.LEFT :].max()), 0)

    def test_placeholder_when_no_summary(self) -> None:
        image = blank()
        viz.draw_battle_panel(
            image,
            x=self.LEFT,
            y=38,
            width=1840 - self.LEFT,
            height=682,
            summary=None,
            dry_run=False,
        )
        self.assertGreater(int(image[:, self.LEFT :].max()), 0)

    def test_render_swaps_cog_for_battle_panel(self) -> None:
        import networkx as nx

        graph = nx.Graph()
        graph.add_node(0, pos=(0.0, 0.0))
        graph.add_node(1, pos=(1.0, 1.0))
        graph.add_edge(0, 1)
        visualizer = viz.GraphVisualizer(graph)
        image = visualizer.render(
            status="X",
            bot_status=BotStatus(state=BATTLE, controls_enabled=True),
            battle_active=True,
            battle_summary="outcome=exited | rounds=2",
            battle_dry_run=True,
        )
        self.assertEqual(image.shape, (720, 1840, 3))


class RouteLayerCacheTests(unittest.TestCase):
    """The cached corridor layer must be invisible in the output.

    Corridor shading is a full-frame ``addWeighted`` plus one ``fillPoly`` per
    corridor -- 2.6 ms of a 7.2 ms render (measured 2026-07-26) -- and it is
    identical on every tick spent inside one segment. Caching it is worth that
    2.6 ms only if a cache hit renders exactly what a fresh draw would.
    """

    def _route_and_visualizer(self):
        import networkx as nx
        from ttbot.navigation.navigation import GraphPlanner

        graph = nx.Graph()
        graph.add_node(0, pos=(0.0, 0.0))
        graph.add_node(1, pos=(100.0, 0.0))
        graph.add_node(2, pos=(100.0, 100.0))
        graph.add_edge(0, 1)
        graph.add_edge(1, 2)
        route = GraphPlanner(graph).plan((0.0, 0.0), target_id=2)
        return route, viz.GraphVisualizer(graph)

    def test_a_cache_hit_renders_what_a_fresh_draw_would(self) -> None:
        import numpy as np

        route, visualizer = self._route_and_visualizer()
        cached = visualizer.render(route=route, position=(10.0, 0.0))
        visualizer._route_layer = None                    # force a cache miss
        visualizer._route_layer_key = (None, None)
        fresh = visualizer.render(route=route, position=(10.0, 0.0))
        self.assertTrue(np.array_equal(cached, fresh))

    def test_the_layer_is_reused_across_ticks_on_the_same_segment(self) -> None:
        route, visualizer = self._route_and_visualizer()
        visualizer.render(route=route, position=(10.0, 0.0))
        layer = visualizer._route_layer
        self.assertIsNotNone(layer)
        visualizer.render(route=route, position=(20.0, 0.0))
        self.assertIs(visualizer._route_layer, layer)

    def test_refresh_invalidates_the_layer(self) -> None:
        """The layer sits on top of _base, so a base redraw must drop it."""
        route, visualizer = self._route_and_visualizer()
        visualizer.render(route=route, position=(10.0, 0.0))
        self.assertIsNotNone(visualizer._route_layer)
        visualizer.refresh()
        self.assertIsNone(visualizer._route_layer)

    def test_a_different_route_object_redraws(self) -> None:
        route, visualizer = self._route_and_visualizer()
        visualizer.render(route=route, position=(10.0, 0.0))
        layer = visualizer._route_layer
        other, _ = self._route_and_visualizer()
        visualizer.render(route=other, position=(10.0, 0.0))
        self.assertIsNot(visualizer._route_layer, layer)


# ---------------------------------------------------------------------------
# Battle PERCEPTION panel (rich debug view from a BattleDebugState)
# ---------------------------------------------------------------------------

def _full_debug_state():
    """A fully-parsed BattleDebugState: grid, one cog, laff/timer/gags."""
    from ttbot.combat.combat_controller import BattleDebugState
    from ttbot.combat.combat_vision import (
        BattleState,
        CHOOSING,
        CogState,
        SlotState,
        TrackState,
    )

    def track(name, unlocked, counts):
        slots = []
        for c in counts:
            if c is None:
                slots.append(SlotState(occupied=False))
            else:
                slots.append(
                    SlotState(occupied=True, count=c, clickable=c > 0,
                              active=(name == "THROW" and c > 0))
                )
        return TrackState(name=name, unlocked=unlocked, xp=(10, 20), slots=slots)

    tracks = [
        track("TOON-UP", False, [None] * 7),
        track("TRAP", False, [None] * 7),
        track("LURE", False, [None] * 7),
        track("SOUND", False, [None] * 7),
        track("THROW", True, [0, 5, 2, None, None, None, None]),
        track("SQUIRT", True, [0, 0, 2, None, None, None, None]),
        track("DROP", False, [None] * 7),
    ]
    state = BattleState(
        phase=CHOOSING,
        tracks=tracks,
        cogs=[CogState(index=0, level=2, health_color="green",
                       health_fraction=1.0)],
        own_laff=(20, 20),
        timer_seconds=27,
        total_gags=(9, 25),
    )
    return BattleDebugState(
        phase=CHOOSING,
        round=3,
        chosen_track=5,        # SQUIRT
        chosen_slot=2,
        chosen_level=2,
        coords_readable=False,
        coords_consecutive=0,
        coords_reads_needed=3,
        toon_panels_present=True,
        grid_retries=0,
        outcome="unknown",
        last_state=state,
    )


class BattlePerceptionPanelTests(unittest.TestCase):
    LEFT = 1120

    def _draw(self, **kwargs):
        image = blank()
        viz.draw_battle_panel(
            image, x=self.LEFT, y=38, width=1840 - self.LEFT, height=682,
            **kwargs,
        )
        return image

    def test_full_debug_renders(self) -> None:
        image = self._draw(debug=_full_debug_state(), dry_run=True)
        self.assertGreater(int(image[:, self.LEFT:].max()), 0)

    def test_a_v2_snapshot_renders_everything_the_fight_knows(self) -> None:
        # The v2 half of the panel is the only place a watched run can see the
        # names, hit points, the held target, who walked in and who is down
        # without reading the console.  A smoke test: it must not raise on a
        # fully populated snapshot, and it must paint.
        from ttbot.combat.combat_controller import BattleDebugState
        from ttbot.combat.combat_vision import (
            BattleState, CogState, cog_hit_points)
        from ttbot.combat.cog_roster import CogRoster

        def cog(level, frac, x, **kw):
            mx = cog_hit_points(level)
            return CogState(level=level, max_hp=mx, hp=max(1, round(mx * frac)),
                            health_fraction=frac, bar_bbox=(x - 21, 102, 43, 11),
                            **kw)

        roster = CogRoster()
        roster.fought = True
        roster.observe([cog(6, 1.0, 470)])
        for _ in range(3):                       # a joiner, then a death
            roster.observe([cog(2, 1.0, 320), cog(6, 0.3, 470)])
        for _ in range(3):
            roster.observe([cog(2, 1.0, 320)])
        live = [cog(2, 0.55, 320, name="Cold Caller", department="Sellbot",
                    health_color="yellow", roster_key=roster.alive[0].key)]
        live[0].index = 0
        debug = BattleDebugState(
            phase="CHOOSING", round=3, chosen_target=0, target_buttons=2,
            roster=roster, identifying="Bloodsucker L6",
            last_state=BattleState(phase="CHOOSING", cogs=live,
                                   own_laff=(46, 56), timer_seconds=19),
        )
        image = self._draw(debug=debug, dry_run=False)
        self.assertGreater(int(image[:, self.LEFT:].max()), 0)
        self.assertTrue(roster.dead, "the fixture should have a defeated cog")
        self.assertTrue(any(c.joined for c in roster.cogs),
                        "the fixture should have a joiner")

    def test_a_v1_snapshot_still_renders_without_a_roster(self) -> None:
        # Everything v2 adds is read with getattr and absent under v1; the panel
        # must not depend on any of it.
        debug = _full_debug_state()
        self.assertIsNone(getattr(debug, "roster", None))
        image = self._draw(debug=debug, dry_run=False)
        self.assertGreater(int(image[:, self.LEFT:].max()), 0)

    def test_partial_no_cogs_grid_unreadable(self) -> None:
        # A snapshot mid-glitch: no cogs parsed and every track slot-less
        # (unreadable grid). Must render without error and still paint pixels.
        from ttbot.combat.combat_controller import BattleDebugState
        from ttbot.combat.combat_vision import BattleState, TrackState

        state = BattleState(
            phase="CHOOSING",
            tracks=[TrackState(name=n, unlocked=(n in ("THROW", "SQUIRT")),
                               slots=[])
                    for n in ("TOON-UP", "TRAP", "LURE", "SOUND",
                              "THROW", "SQUIRT", "DROP")],
            cogs=[],
        )
        debug = BattleDebugState(
            phase="CHOOSING", round=1, grid_retries=4, outcome="unknown",
            last_state=state,
        )
        image = self._draw(debug=debug, dry_run=False)
        self.assertGreater(int(image[:, self.LEFT:].max()), 0)

    def test_debug_none_no_battle_yet(self) -> None:
        image = self._draw(debug=None, summary=None, dry_run=True)
        self.assertGreater(int(image[:, self.LEFT:].max()), 0)

    def test_finished_outcome_greys_last_battle(self) -> None:
        debug = _full_debug_state()
        debug.outcome = "exited"
        image = self._draw(debug=debug, dry_run=True)
        self.assertGreater(int(image[:, self.LEFT:].max()), 0)

    def test_no_last_state_renders(self) -> None:
        from ttbot.combat.combat_controller import BattleDebugState

        image = self._draw(
            debug=BattleDebugState(phase="NOT_IN_BATTLE", last_state=None),
            dry_run=True,
        )
        self.assertGreater(int(image[:, self.LEFT:].max()), 0)

    def test_sticky_roster_shown_during_attack_movie(self) -> None:
        # Issue 2: the live tick parsed no cogs (attack movie), but the debug
        # snapshot carries a sticky last-known roster -> the panel renders it
        # (dimmed, with a staleness cue) instead of only "none parsed".
        from ttbot.combat.combat_controller import BattleDebugState
        from ttbot.combat.combat_vision import BattleState, CogState

        remembered = BattleState(
            phase="IN_BATTLE_WAITING",
            cogs=[CogState(index=0, level=3, health_color="green",
                           health_fraction=1.0)],
        )
        live = BattleState(phase="IN_BATTLE_WAITING", cogs=[])  # movie: no cogs
        debug = BattleDebugState(
            phase="IN_BATTLE_WAITING", round=2, outcome="unknown",
            last_state=live, last_parsed=remembered,
            last_parsed_ts=100.0, timestamp=103.2,
        )
        image = self._draw(debug=debug, dry_run=True)
        self.assertGreater(int(image[:, self.LEFT:].max()), 0)

    def test_sticky_roster_helper_logic(self) -> None:
        from ttbot.combat.combat_controller import BattleDebugState
        from ttbot.combat.combat_vision import BattleState, CogState

        live_cog = CogState(index=0, level=2, health_color="green",
                            health_fraction=1.0)
        remembered_cog = CogState(index=0, level=3, health_color="green",
                                  health_fraction=0.5)

        # Live parse wins: current state's cogs are returned, not sticky.
        live_state = BattleState(phase="CHOOSING", cogs=[live_cog])
        debug = BattleDebugState(
            last_state=live_state,
            last_parsed=BattleState(phase="CHOOSING", cogs=[remembered_cog]),
            last_parsed_ts=100.0, timestamp=105.0,
        )
        cogs, sticky, age = viz._sticky_cog_roster(debug, live_state)
        self.assertEqual([c.level for c in cogs], [2])
        self.assertFalse(sticky)
        self.assertIsNone(age)

        # No live cogs: fall back to the remembered roster, flagged sticky with
        # an age derived from the two timestamps.
        movie_state = BattleState(phase="IN_BATTLE_WAITING", cogs=[])
        debug2 = BattleDebugState(
            last_state=movie_state,
            last_parsed=BattleState(phase="CHOOSING", cogs=[remembered_cog]),
            last_parsed_ts=100.0, timestamp=103.2,
        )
        cogs, sticky, age = viz._sticky_cog_roster(debug2, movie_state)
        self.assertEqual([c.level for c in cogs], [3])
        self.assertTrue(sticky)
        self.assertAlmostEqual(age, 3.2, places=5)

        # Nothing ever parsed: empty, not sticky (panel keeps amber "none").
        empty_state = BattleState(phase="CHOOSING", cogs=[])
        debug3 = BattleDebugState(last_state=empty_state, last_parsed=None)
        cogs, sticky, age = viz._sticky_cog_roster(debug3, empty_state)
        self.assertEqual(cogs, [])
        self.assertFalse(sticky)
        self.assertIsNone(age)

    def test_render_threads_battle_debug(self) -> None:
        import networkx as nx

        graph = nx.Graph()
        graph.add_node(0, pos=(0.0, 0.0))
        graph.add_node(1, pos=(1.0, 1.0))
        graph.add_edge(0, 1)
        visualizer = viz.GraphVisualizer(graph)
        image = visualizer.render(
            status="X",
            bot_status=BotStatus(state=BATTLE, controls_enabled=True),
            battle_active=True,
            battle_debug=_full_debug_state(),
            battle_dry_run=True,
        )
        self.assertEqual(image.shape, (720, 1840, 3))


# ---------------------------------------------------------------------------
# The blocking-fight OpenCV-event pump (_ui_pump_sleep + set_pump_refresh) and
# its PumpRefreshTests were DELETED (Part A4): the battle and book-reset
# handlers are now tick-based state machines that never block the main loop, so
# there is nothing to pump and the normal per-tick render already feeds the
# live BattleHandler.debug_state to the dashboard.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# MissionRunner.status() field population (battle_info / laff)
# ---------------------------------------------------------------------------

class MissionStatusTests(unittest.TestCase):
    def _runner(self, **kwargs):
        from ttbot.mission.navigate_mission import (
            AdjacentTarget,
            Leg,
            Mission,
            MissionRunner,
        )

        mission = Mission(
            name="street-only",
            legs=(
                Leg("loopylane", AdjacentTarget("mml-tunnel")),
                Leg("loopylane", AdjacentTarget("ttc-tunnel")),
            ),
        )
        return MissionRunner(mission, **kwargs)

    def test_idle_status_defaults(self) -> None:
        runner = self._runner(start_idle=True)
        status = runner.status()
        self.assertEqual(status.state, IDLE)
        self.assertFalse(status.controls_enabled)
        self.assertIsNone(status.battle_info)
        self.assertIsNone(status.laff)
        self.assertEqual(status.leg_count, 2)

    def test_battle_info_from_handler_summary(self) -> None:
        class FakeBattleHandler:
            last_battle_summary = "outcome=exited | rounds=2"

            def step(self, snapshot):  # pragma: no cover - not exercised
                raise NotImplementedError

        from ttbot.mission.navigate_mission import MissionRunner

        runner = self._runner(handlers={MissionRunner.BATTLE: FakeBattleHandler()})
        # Not in battle yet: summary surfaces as a "last:" prefix.
        self.assertEqual(
            runner.status().battle_info, "last: outcome=exited | rounds=2"
        )
        runner.state = MissionRunner.BATTLE
        self.assertEqual(
            runner.status().battle_info, "outcome=exited | rounds=2"
        )

    def test_laff_from_low_laff_anomaly(self) -> None:
        runner = self._runner()
        runner._last_anomaly = AnomalyEvent(
            AnomalyKind.LOW_LAFF, detail="laff 8", data={"laff": 8}
        )
        status = runner.status()
        self.assertEqual(status.laff, 8)
        self.assertEqual(status.last_anomaly, "LOW_LAFF")

    def test_non_laff_anomaly_leaves_laff_none(self) -> None:
        runner = self._runner()
        runner._last_anomaly = AnomalyEvent(
            AnomalyKind.STALLED, detail="stalled", data={"net": 0.0}
        )
        self.assertIsNone(runner.status().laff)


if __name__ == "__main__":
    unittest.main()
