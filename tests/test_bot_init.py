"""Tests for the INIT survey and the dashboard task-option list."""

from __future__ import annotations

import unittest
from unittest import mock

from ttbot.tasks import bot_init
from ttbot.tasks import task_resolver
from ttbot.tasks.bot_init import (
    HQ_OPTION_KEY,
    SOURCE_HQ,
    SOURCE_JSON,
    SOURCE_LIVE,
    InitReport,
    build_task_options,
    hq_pickup_option,
    run_init,
    target_text,
    task_headline,
    where_text,
)


class FakeTask:
    def __init__(self, kind="DEFEAT_COG", cog=None, count=None, progress=None,
                 npc=None):
        self.kind = kind
        self.cog = cog
        self.count = count
        self.progress = progress
        self.npc = npc
        self.item = None
        self.summary = None


class FakeSlot:
    def __init__(self, slot, task=None):
        self.slot = slot
        self.task = task
        self.occupied = task is not None


def cog_dest(street="loopylane", name="Bloodsucker", count=5):
    return task_resolver.ResolvedDestination(
        resolvable=True,
        target_kind=task_resolver.COG,
        street=street,
        street_name="Loopy Lane",
        cog_spec=task_resolver.CogSpec(name=name, count=count),
    )


def door_dest(building="Bottled Cans", node=32):
    return task_resolver.ResolvedDestination(
        resolvable=True,
        target_kind=task_resolver.DOOR,
        street="loopylane",
        street_name="Loopy Lane",
        door_node=node,
        building=building,
    )


def unresolvable(reason="street not graphed"):
    return task_resolver.ResolvedDestination(resolvable=False, reason=reason)


# ---------------------------------------------------------------------------
# Pure text helpers
# ---------------------------------------------------------------------------

class TextHelperTests(unittest.TestCase):
    def test_headline_includes_count_and_subject(self):
        task = FakeTask(kind="DEFEAT_COG", cog="Bloodsucker", count=5)
        self.assertEqual(task_headline(task), "Defeat Cog 5 Bloodsucker")

    def test_headline_survives_a_bare_task(self):
        self.assertEqual(task_headline(FakeTask(kind="VISIT")), "Visit")
        self.assertEqual(task_headline(None), "task")

    def test_target_text_picks_building_for_a_door(self):
        self.assertEqual(target_text(door_dest()), "Bottled Cans")

    def test_target_text_describes_the_cog_spec(self):
        self.assertIn("Bloodsucker", target_text(cog_dest()))

    def test_target_and_where_are_dashes_when_unresolved(self):
        self.assertEqual(target_text(unresolvable()), "-")
        self.assertEqual(where_text(None), "-")

    def test_where_text_prefers_the_street_name(self):
        self.assertEqual(where_text(cog_dest()), "Loopy Lane")


# ---------------------------------------------------------------------------
# Option building
# ---------------------------------------------------------------------------

class BuildTaskOptionsTests(unittest.TestCase):
    def test_live_tasks_become_options_with_where_and_target(self):
        slots = [FakeSlot(0, FakeTask(cog="Bloodsucker", count=5))]
        options = build_task_options(slots=slots, max_slots=1,
                                     resolve_fn=lambda t, p: cog_dest())
        self.assertEqual(len(options), 1)
        option = options[0]
        self.assertEqual(option.source, SOURCE_LIVE)
        self.assertIn("Loopy Lane", option.label)
        self.assertIn("Bloodsucker", option.label)
        self.assertTrue(option.runnable)

    def test_detail_lines_carry_where_target_and_progress(self):
        slots = [FakeSlot(0, FakeTask(cog="Bloodsucker", count=5, progress=(2, 5)))]
        options = build_task_options(slots=slots, resolve_fn=lambda t, p: cog_dest())
        lines = " ".join(options[0].detail_lines)
        self.assertIn("Loopy Lane", lines)
        self.assertIn("Bloodsucker", lines)
        self.assertIn("2 / 5", lines)

    def test_free_slot_adds_the_hq_pickup_option(self):
        slots = [FakeSlot(0, FakeTask(cog="Bloodsucker")), FakeSlot(1, None)]
        options = build_task_options(
            slots=slots, playground_graph="ttc", playground_name="Toontown Central",
            resolve_fn=lambda t, p: cog_dest(),
        )
        keys = [o.key for o in options]
        self.assertIn(HQ_OPTION_KEY, keys)
        hq = next(o for o in options if o.key == HQ_OPTION_KEY)
        self.assertEqual(hq.source, SOURCE_HQ)

    def test_a_full_task_book_offers_no_hq_option(self):
        """Four carried tasks = no capacity, so no pickup option."""
        slots = [FakeSlot(i, FakeTask(cog=c)) for i, c in enumerate("ABCD")]
        options = build_task_options(slots=slots, resolve_fn=lambda t, p: cog_dest())
        self.assertNotIn(HQ_OPTION_KEY, [o.key for o in options])

    def test_fewer_cards_than_slots_offers_the_hq_option(self):
        """An empty ToonTasks slot draws no poster, so free capacity is
        inferred from the CARD COUNT, not from an unoccupied slot record."""
        slots = [FakeSlot(0, FakeTask(cog="A"))]
        options = build_task_options(slots=slots, playground_graph="ttc",
                                     resolve_fn=lambda t, p: cog_dest())
        self.assertIn(HQ_OPTION_KEY, [o.key for o in options])

    def test_json_tasks_are_always_offered(self):
        options = build_task_options(
            json_tasks=[FakeTask(cog="Bloodsucker")], max_slots=0,
            resolve_fn=lambda t, p: cog_dest()
        )
        self.assertEqual([o.source for o in options], [SOURCE_JSON])

    def test_ordering_is_live_then_hq_then_json(self):
        slots = [FakeSlot(0, FakeTask(cog="A")), FakeSlot(1, None)]
        options = build_task_options(
            slots=slots, json_tasks=[FakeTask(cog="B")], playground_graph="ttc",
            resolve_fn=lambda t, p: cog_dest(),
        )
        self.assertEqual(
            [o.source for o in options], [SOURCE_LIVE, SOURCE_HQ, SOURCE_JSON]
        )

    def test_unresolvable_task_is_offered_but_not_runnable(self):
        slots = [FakeSlot(0, FakeTask(cog="Bloodsucker"))]
        options = build_task_options(
            slots=slots, resolve_fn=lambda t, p: unresolvable("Silly Street ungraphed")
        )
        self.assertFalse(options[0].runnable)
        self.assertIn("UNRESOLVED", options[0].label)
        self.assertIn("Silly Street ungraphed", " ".join(options[0].detail_lines))

    def test_a_raising_resolver_does_not_kill_the_list(self):
        def boom(task, path):
            raise RuntimeError("resolver exploded")

        slots = [FakeSlot(0, FakeTask(cog="Bloodsucker"))]
        options = build_task_options(slots=slots, max_slots=1, resolve_fn=boom)
        self.assertEqual(len(options), 1)
        self.assertFalse(options[0].runnable)
        self.assertIn("resolver exploded", options[0].destination.reason)


class HqOptionTests(unittest.TestCase):
    def test_resolves_to_the_toon_hq_door_of_the_playground(self):
        option = hq_pickup_option("ttc", playground_name="Toontown Central")
        self.assertTrue(option.runnable)
        self.assertEqual(option.destination.target_kind, task_resolver.DOOR)
        self.assertEqual(option.destination.building, bot_init.TOON_HQ_BUILDING)
        self.assertEqual(option.destination.door_node, 11)
        self.assertIn("Toontown Central", option.label)

    def test_unknown_playground_is_offered_but_unavailable(self):
        option = hq_pickup_option(None)
        self.assertFalse(option.runnable)
        self.assertIn("UNAVAILABLE", option.label)
        self.assertIn("unknown", option.destination.reason)

    def test_a_playground_with_no_toon_hq_is_unavailable_with_reason(self):
        # Acorn Acres is a safe zone with a pond and no Toon HQ -- every other
        # playground has one, so this is the only key that states the rule.
        option = hq_pickup_option("acornacres")
        self.assertFalse(option.runnable)
        self.assertIn("Toon HQ", option.destination.reason)

    def test_an_ungraphed_playground_resolves_off_the_extracted_door(self):
        """Six of the seven playgrounds have no hand graph at all.

        Two of them -- Donald's Dock and Minnie's Melodyland -- also call the
        building "Toon Headquarters" rather than "Toon HQ", which is the game's
        own table and not a typo (task_resolver.TOON_HQ_BUILDINGS).
        """
        option = hq_pickup_option("donaldsdock")
        self.assertTrue(option.runnable)
        self.assertIsNone(option.destination.door_node)
        self.assertIsNotNone(option.destination.door_point)
        self.assertEqual(option.destination.building, "Toon Headquarters")


# ---------------------------------------------------------------------------
# The survey
# ---------------------------------------------------------------------------

class FakeLocation:
    def __init__(self, playground="Toontown Central", street=None):
        self.playground = playground
        self.street = street


class FakeLaff:
    def __init__(self, current=42, maximum=45):
        self.current = current
        self.maximum = maximum


class RunInitTests(unittest.TestCase):
    def survey(self, **kwargs):
        kwargs.setdefault("location_fn", lambda: FakeLocation())
        kwargs.setdefault("laff_fn", lambda: FakeLaff())
        kwargs.setdefault("slots_fn", lambda: [FakeSlot(0, FakeTask(cog="Bloodsucker"))])
        kwargs.setdefault("resolve_fn", lambda t, p: cog_dest())
        kwargs.setdefault("log", lambda *a, **k: None)
        return run_init(**kwargs)

    def test_reads_area_laff_and_tasks(self):
        report = self.survey()
        self.assertEqual(report.area_name, "Toontown Central")
        self.assertEqual(report.area_graph, "ttc")
        self.assertEqual(report.laff.current, 42)
        self.assertEqual(len(report.options), 2)   # task + Toon HQ
        self.assertTrue(report.ok)

    def test_a_toon_on_a_street_reports_the_STREET_graph(self):
        """area_graph is the frame the toon is actually standing in.

        Reporting the playground graph for a toon out on Silly Street is what
        let a Loopy Lane cog task start planning ttc-graph routes against Silly
        Street coordinates and drive off the graph.
        """
        report = self.survey(
            location_fn=lambda: FakeLocation(street="Silly Street"))
        self.assertEqual(report.area_graph, "sillystreet")
        self.assertEqual(report.playground_graph, "ttc")
        self.assertEqual(report.errors, [])

    def test_an_extracted_street_is_its_own_frame(self):
        """Every street in the game has a region now, so every one of them IS
        a coordinate frame the bot can plan in -- and rounding a toon up to its
        playground's frame is FM-10 (docs/CROSS_TOONTOWN.md §3)."""
        report = self.survey(
            location_fn=lambda: FakeLocation(street="Maple Street"))
        self.assertEqual(report.area_graph, "maplestreet")

    def test_a_street_nobody_has_heard_of_falls_back_to_the_playground(self):
        report = self.survey(
            location_fn=lambda: FakeLocation(street="Nowhere Street"))
        self.assertEqual(report.area_graph, "ttc")

    def test_the_toon_hq_option_still_targets_the_playground(self):
        report = self.survey(
            location_fn=lambda: FakeLocation(street="Silly Street"))
        hq = [o for o in report.options if o.source == SOURCE_HQ]
        self.assertEqual(len(hq), 1)
        self.assertEqual(hq[0].destination.street, "ttc")

    def test_area_text_flags_an_unknown_playground(self):
        report = self.survey(location_fn=lambda: FakeLocation("Nowhere Town"))
        self.assertIsNone(report.area_graph)
        self.assertIn("ungraphed", report.area_text)
        self.assertTrue(any("no graph mapping" in e for e in report.errors))

    def test_a_failing_laff_read_does_not_cost_the_task_list(self):
        def boom():
            raise RuntimeError("dial unreadable")

        report = self.survey(laff_fn=boom)
        self.assertEqual(report.laff_text, "unknown")
        self.assertEqual(len(report.options), 2)      # tasks still surveyed
        self.assertTrue(any("laff read failed" in e for e in report.errors))

    def test_a_failing_location_read_still_lists_tasks(self):
        report = self.survey(location_fn=lambda: None)
        self.assertIsNone(report.area_name)
        self.assertEqual(len(report.options), 2)
        self.assertTrue(any("book location" in e for e in report.errors))

    def test_absent_gag_reader_leaves_stock_unknown(self):
        report = self.survey(gag_fn=None)
        self.assertIsNone(report.gags)
        self.assertEqual(report.gags_text, "unknown")

    def test_free_slot_offers_hq_pickup_against_the_read_playground(self):
        report = self.survey(
            slots_fn=lambda: [FakeSlot(0, None)],
        )
        hq = next(o for o in report.options if o.key == HQ_OPTION_KEY)
        self.assertTrue(hq.runnable)
        self.assertEqual(hq.destination.street, "ttc")

    def test_a_tasks_only_survey_still_offers_toon_hq(self):
        """The after-a-finished-task refresh reads no map page (FM-22).

        It re-reads the ToonTasks page and nothing else, so it states the
        playground it already knows.  Without that the Toon HQ pickup -- the
        ONLY option a toon whose last task just finished may have left -- came
        back UNAVAILABLE for want of a location nobody asked it to re-read.
        """
        report = run_init(
            location_fn=None, laff_fn=None, gag_fn=None,
            slots_fn=lambda: [FakeSlot(0, None)],
            resolve_fn=lambda t, p: cog_dest(),
            known_playground_graph="ttc",
            known_playground_name="Toontown Central",
            log=lambda *a, **k: None,
        )
        hq = next(o for o in report.options if o.key == HQ_OPTION_KEY)
        self.assertTrue(hq.runnable)
        self.assertEqual(hq.destination.street, "ttc")
        # It read no location and must not claim otherwise: the live loop keeps
        # its CurrentArea (a zone transition knows better than a stale INIT).
        self.assertIsNone(report.area_name)
        self.assertIsNone(report.area_graph)

    def test_a_read_location_still_wins_over_the_known_one(self):
        report = self.survey(
            location_fn=lambda: FakeLocation("Toontown Central"),
            known_playground_graph="dd",
            known_playground_name="Donald's Dock",
        )
        hq = next(o for o in report.options if o.key == HQ_OPTION_KEY)
        self.assertEqual(hq.destination.street, "ttc")

    def test_json_tasks_join_the_live_list(self):
        report = self.survey(json_tasks=[FakeTask(cog="Injected")])
        self.assertEqual(
            [o.source for o in report.options],
            [SOURCE_LIVE, SOURCE_HQ, SOURCE_JSON],
        )

    def test_laff_text_without_a_maximum(self):
        report = self.survey(laff_fn=lambda: FakeLaff(30, None))
        self.assertEqual(report.laff_text, "30")


class InitReportTests(unittest.TestCase):
    def test_empty_report_is_not_ok(self):
        self.assertFalse(InitReport().ok)

    def test_area_text_unknown_without_a_reading(self):
        self.assertEqual(InitReport().area_text, "unknown")

    def test_area_text_includes_the_street_when_known(self):
        report = InitReport(area_name="Toontown Central", area_graph="ttc",
                            area_street="Loopy Lane")
        self.assertIn("Loopy Lane", report.area_text)


class InitRunnerDelayTests(unittest.TestCase):
    """The settle pause is taken on the WORKER, not on the caller's thread."""

    def test_delay_is_slept_before_the_survey_and_off_the_caller(self):
        from ttbot.tasks.bot_init import InitRunner

        order = []
        runner = InitRunner()
        with mock.patch.object(bot_init.time, "sleep",
                               side_effect=lambda s: order.append(("sleep", s))), \
                mock.patch.object(bot_init, "run_init",
                                  side_effect=lambda **kw: order.append(("run",))
                                  or InitReport()):
            self.assertTrue(runner.start(delay=0.5))
            runner._thread.join(5)
            runner.poll()

        self.assertEqual(order, [("sleep", 0.5), ("run",)])

    def test_no_delay_by_default(self):
        from ttbot.tasks.bot_init import InitRunner

        runner = InitRunner()
        with mock.patch.object(bot_init.time, "sleep") as sleep, \
                mock.patch.object(bot_init, "run_init",
                                  return_value=InitReport()):
            runner.start()
            runner._thread.join(5)
            runner.poll()

        sleep.assert_not_called()


class LocationGraphKeyTests(unittest.TestCase):
    """The one translation from "You are in:" to a graphs.json key.

    Shared by INIT, by the RESET landing read and by wrong-zone identify, so
    that a map page means the same thing whoever took it.
    """

    class Reading:
        def __init__(self, playground=None, street=None, in_playground=False):
            self.playground = playground
            self.street = street
            self.in_playground = in_playground

    def key(self, playground=None, street=None, in_playground=None, **kwargs):
        if in_playground is None:
            in_playground = street is None
        return bot_init.location_graph_key(
            self.Reading(playground, street, in_playground),
            task_resolver.GRAPHS_JSON, **kwargs)

    def test_a_graphed_street_names_the_street(self) -> None:
        # A toon on a street is in that STREET's coordinate frame, not its
        # playground's.
        self.assertEqual(
            self.key("Toontown Central", "Loopy Lane"), "loopylane")

    def test_the_playground_hub_names_the_playground(self) -> None:
        self.assertEqual(self.key("Toontown Central", "Playground"), "ttc")
        self.assertEqual(self.key("Toontown Central", None), "ttc")

    def test_every_playground_now_has_a_key(self) -> None:
        # docs/CROSS_TOONTOWN.md §2: the name->key table is derived from the
        # extracted world, so all seven playgrounds resolve. It used to be
        # Toontown Central and nothing else.
        self.assertEqual(self.key("Donald's Dock", "Playground"), "donaldsdock")

    def test_a_place_the_bot_has_never_heard_of_has_no_key(self) -> None:
        self.assertIsNone(self.key("Nowhere Town", "Playground"))

    def test_an_unknown_street_rounds_up_only_when_lenient(self) -> None:
        # Lenient is right for a dashboard label ("somewhere in Toontown
        # Central") and wrong as a coordinate frame, which is what a caller
        # establishing where to PLAN from is asking for.
        self.assertEqual(self.key("Toontown Central", "Nowhere Street"), "ttc")
        self.assertIsNone(
            self.key("Toontown Central", "Nowhere Street", strict=True))

    def test_an_extracted_street_needs_no_rounding_at_all(self) -> None:
        """Since every street is extracted there is no street this has to
        round up: Elm Street is Daisy Gardens', has a region, and is the frame
        a toon standing on it is in."""
        for strict in (False, True):
            self.assertEqual(
                self.key("Daisy Gardens", "Elm Street", strict=strict),
                "elmstreet")

    def test_a_graphed_street_is_unaffected_by_strict(self) -> None:
        self.assertEqual(
            self.key("Toontown Central", "Silly Street", strict=True),
            "sillystreet")

    def test_no_reading_is_no_key(self) -> None:
        self.assertIsNone(
            bot_init.location_graph_key(None, task_resolver.GRAPHS_JSON))

    def test_a_playground_only_reading_names_no_frame_when_strict(self) -> None:
        # The box named the hood but its second line did not read (FM-83's
        # partial reading), so hub-or-street -- two different coordinate
        # frames -- is exactly what is unknown. Good enough to answer "can the
        # bot work in this hood", never good enough to plan in.
        self.assertIsNone(
            self.key("Toontown Central", None, in_playground=False,
                     strict=True))
        self.assertEqual(
            self.key("Toontown Central", None, in_playground=True,
                     strict=True), "ttc")


if __name__ == "__main__":
    unittest.main()
