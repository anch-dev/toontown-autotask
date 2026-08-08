"""Tests for scripted_tasks: JSON round-trip + file-watching provider."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from ttbot.tasks import scripted_tasks as st
from ttbot.tasks.task_reader import Location, Task


def _write(path: Path, obj, mtime_ns: int) -> None:
    Path(path).write_text(json.dumps(obj), encoding="utf-8")
    os.utime(path, ns=(mtime_ns, mtime_ns))


# ---------------------------------------------------------------------------
# Round-trip
# ---------------------------------------------------------------------------

class TestRoundTrip(unittest.TestCase):
    def test_full_task_round_trips(self):
        task = Task(
            kind="DEFEAT_COG", cog="Bloodsucker", count=6, min_level=4,
            progress=(2, 6),
            location=Location(street="Loopy Lane", any_street=False),
            slot=1, supported=True, confidence=0.87,
            field_confidence={"target": 0.9, "location": 0.8},
            raw_lines=["6 Bloodsuckers", "Loopy Lane"],
            raw_fields={"building"},
        )
        doc = st.task_to_json(task)
        # survives a real JSON serialise/parse
        again = st.task_from_json(json.loads(json.dumps(doc)))
        self.assertEqual(again, task)

    def test_minimal_task_round_trips(self):
        task = Task(kind="COMPLETE")
        again = st.task_from_json(json.loads(json.dumps(st.task_to_json(task))))
        self.assertEqual(again, task)

    def test_location_flags_round_trip(self):
        task = Task(kind="DEFEAT_COG", cog="Cogs",
                    location=Location(any_street=True, toon_hq=True))
        again = st.task_from_json(st.task_to_json(task))
        self.assertTrue(again.location.any_street)
        self.assertTrue(again.location.toon_hq)
        self.assertFalse(again.location.anywhere)

    def test_from_json_requires_kind(self):
        with self.assertRaises(ValueError):
            st.task_from_json({"cog": "Flunky"})

    def test_example_file_parses(self):
        doc = json.loads((Path(__file__).resolve().parent.parent / "scenarios"
                          / "example_injected_task.json").read_text())
        tasks = st.tasks_from_document(doc)
        self.assertEqual(len(tasks), 5)
        self.assertEqual(tasks[0].kind, "DEFEAT_COG")
        self.assertEqual(tasks[0].cog, "Bloodsucker")
        self.assertEqual(tasks[-1].kind, "VISIT")
        self.assertEqual(tasks[-1].location.building, "Jest for Laughs")

    def test_example_file_documents_level_and_department(self):
        """The example is the schema doc for 'min_level' / 'dept'; it must
        actually carry both, and the ``_about`` keys beside them must be the
        ignored-unknown-key case rather than something that parses."""
        doc = json.loads((Path(__file__).resolve().parent.parent / "scenarios"
                          / "example_injected_task.json").read_text())
        tasks = st.tasks_from_document(doc)
        self.assertIn(3, [t.min_level for t in tasks])          # 'Level 3+ Cogs'
        self.assertIn("Cashbots", [t.cog for t in tasks])       # department plural
        self.assertIn("Sellbot", [t.dept for t in tasks])       # generic word + dept
        # every task object in the file carries an _about that must not survive
        self.assertTrue(all("_about" in entry for entry in doc["tasks"]))
        self.assertFalse(any(hasattr(t, "_about") for t in tasks))

    def test_document_shapes(self):
        one = {"kind": "VISIT"}
        self.assertEqual(len(st.tasks_from_document(one)), 1)
        self.assertEqual(len(st.tasks_from_document([one, one])), 2)
        self.assertEqual(len(st.tasks_from_document({"tasks": [one]})), 1)


class TestUnknownKeysAreNamed(unittest.TestCase):
    """A key that does nothing looks exactly like one that does something.

    The schema is CLOSED and unknown keys are dropped, which is right; dropping
    them in silence is what let `"level": 1` sit in a shipped scenario meaning
    nothing, two characters away from the ``min_level`` that was meant.
    """

    def test_a_stray_field_is_reported(self):
        self.assertEqual(
            st.unknown_keys({"kind": "DEFEAT_COG", "level": 1,
                             "type": "Cashbot"}),
            ["level", "type"],
        )

    def test_the_comment_convention_is_exempt(self):
        # `_about` / `_run` are how the shipped scenarios carry prose: JSON has
        # no comments, and warning about them would train the warning away.
        self.assertEqual(
            st.unknown_keys({"kind": "VISIT", "_about": "x", "_run": "y"}), []
        )

    def test_a_stray_location_field_is_reported_by_path(self):
        self.assertEqual(
            st.unknown_keys({"kind": "VISIT",
                             "location": {"street": "Loopy Lane",
                                          "neighborhood": "TTC"}}),
            ["location.neighborhood"],
        )

    def test_every_shipped_scenario_is_clean(self):
        scenarios = Path(__file__).resolve().parent.parent / "scenarios"
        for path in sorted(scenarios.glob("*.json")):
            doc = json.loads(path.read_text(encoding="utf-8"))
            entries = (doc["tasks"] if isinstance(doc, dict) and "tasks" in doc
                       else doc if isinstance(doc, list) else [doc])
            for index, entry in enumerate(entries):
                self.assertEqual(st.unknown_keys(entry), [],
                                 f"{path.name} task {index}")

    def test_the_document_parser_warns_and_still_parses(self):
        said: list[str] = []
        tasks = st.tasks_from_document(
            {"tasks": [{"kind": "VISIT"}, {"kind": "DEFEAT_COG", "level": 3}]},
            warn=said.append,
        )
        self.assertEqual(len(tasks), 2)
        self.assertEqual(len(said), 1)
        self.assertIn("task 1", said[0])
        self.assertIn("level", said[0])


# ---------------------------------------------------------------------------
# File-watching provider
# ---------------------------------------------------------------------------

class TestScriptedProvider(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.path = self.dir / "inject.json"

    def tearDown(self):
        for p in self.dir.glob("*"):
            p.unlink()
        self.dir.rmdir()

    def test_absent_file_polls_none(self):
        p = st.ScriptedTaskProvider(self.path)
        self.assertIsNone(p.poll())

    def test_poll_is_idempotent_until_ack(self):
        _write(self.path, [{"kind": "DEFEAT_COG", "cog": "Flunky"},
                           {"kind": "VISIT", "npc": "x"}], 1_000)
        p = st.ScriptedTaskProvider(self.path)
        a = p.poll()
        self.assertIs(p.poll(), a)          # same object, no advance
        self.assertEqual(len(p), 2)
        self.assertEqual(a.cog, "Flunky")

    def test_ack_advances_then_consumes_file(self):
        _write(self.path, [{"kind": "DEFEAT_COG", "cog": "Flunky"},
                           {"kind": "VISIT", "npc": "x"}], 1_000)
        p = st.ScriptedTaskProvider(self.path)
        a = p.poll()
        p.ack(a)
        b = p.poll()
        self.assertEqual(b.kind, "VISIT")
        self.assertEqual(len(p), 1)
        p.ack(b)
        self.assertEqual(len(p), 0)
        self.assertIsNone(p.poll())
        # file retired so it is not reloaded
        self.assertFalse(self.path.exists())
        self.assertTrue((self.dir / "inject.json.consumed").exists())

    def test_stale_ack_is_noop(self):
        _write(self.path, {"kind": "VISIT"}, 1_000)
        p = st.ScriptedTaskProvider(self.path)
        p.poll()
        p.ack(Task(kind="RECOVER"))          # not the head
        self.assertEqual(len(p), 1)

    def test_pending_lists_every_task_without_consuming(self):
        """navigate_mission's INIT survey lists the whole file in the dropdown.

        poll() only ever exposes the head, so the dashboard needs pending();
        an empty result here is what makes injected tasks silently vanish
        from the task list.
        """
        _write(self.path, [{"kind": "DEFEAT_COG", "cog": "Bloodsucker"},
                           {"kind": "VISIT", "npc": "Flippy"}], 1_000)
        p = st.ScriptedTaskProvider(self.path)
        p._reload()
        pending = p.pending()
        self.assertEqual([t.kind for t in pending],
                         ["DEFEAT_COG", "VISIT"])
        self.assertEqual(len(p), 2)          # listing consumes nothing
        self.assertTrue(self.path.exists())

    def test_new_file_after_consume_is_picked_up(self):
        _write(self.path, {"kind": "VISIT"}, 1_000)
        p = st.ScriptedTaskProvider(self.path)
        p.ack(p.poll())
        self.assertIsNone(p.poll())
        _write(self.path, {"kind": "DEFEAT_COG", "cog": "Yesman"}, 2_000)
        got = p.poll()
        self.assertIsNotNone(got)
        self.assertEqual(got.cog, "Yesman")

    def test_rewrite_replaces_queue(self):
        _write(self.path, {"kind": "VISIT", "npc": "a"}, 1_000)
        p = st.ScriptedTaskProvider(self.path)
        self.assertEqual(p.poll().kind, "VISIT")
        _write(self.path, {"kind": "DEFEAT_COG", "cog": "Tightwad"}, 2_000)
        self.assertEqual(p.poll().cog, "Tightwad")

    def test_invalid_file_quarantined(self):
        self.path.write_text("{ this is not json", encoding="utf-8")
        os.utime(self.path, ns=(1_000, 1_000))
        p = st.ScriptedTaskProvider(self.path)
        self.assertIsNone(p.poll())
        self.assertFalse(self.path.exists())
        self.assertTrue((self.dir / "inject.json.invalid").exists())


class TestTheProviderSaysWhatItDid(unittest.TestCase):
    """Every load outcome reaches the console.

    An injected run cannot notice a failed load for itself: the queue just
    stays empty, the picker offers the book's tasks, and the run is
    indistinguishable from one that ignored the flag -- which is how a mistyped
    path reads (user, 2026-08-07).
    """

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.path = self.dir / "inject.json"
        self.said: list[str] = []

    def tearDown(self):
        for p in self.dir.glob("*"):
            p.unlink()
        self.dir.rmdir()

    def _provider(self):
        return st.ScriptedTaskProvider(self.path, log=self.said.append)

    def test_a_load_says_how_many_it_found(self):
        _write(self.path, [{"kind": "VISIT"}, {"kind": "VISIT"}], 1_000)
        self._provider().poll()
        self.assertTrue(any("2 task(s)" in line for line in self.said),
                        self.said)

    def test_a_path_that_is_not_there_says_so(self):
        # The startup check is what makes this fatal; the provider's job is
        # only never to fail quietly.
        self._provider()._reload()
        self.assertTrue(any("could not read" in line for line in self.said),
                        self.said)

    def test_retiring_the_file_says_so(self):
        # It RENAMES the user's file -- a checked-in scenarios/*.json included
        # -- so the same command run again finds nothing there.
        _write(self.path, {"kind": "VISIT"}, 1_000)
        provider = self._provider()
        provider.ack(provider.poll())
        self.assertTrue(any("renamed to" in line for line in self.said),
                        self.said)

    def test_a_stray_field_reaches_the_same_log(self):
        _write(self.path, {"kind": "DEFEAT_COG", "level": 3}, 1_000)
        self._provider().poll()
        self.assertTrue(any("unknown field" in line for line in self.said),
                        self.said)


if __name__ == "__main__":
    unittest.main()


class TestAckAdvancesTheQueue(unittest.TestCase):
    """An injected task the executor finished must never come back.

    Live 2026-08-06: a VISIT completed, the ack matched neither ``is`` nor
    ``==`` (the task had been rebuilt by the dashboard round trip), the file
    was never retired, and the next INIT survey offered the same building
    again -- three laps in and out of Cast Iron Kites before ``--auto``'s
    repeat guard stood the run down.
    """

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.path = self.dir / "inject.json"

    def tearDown(self):
        for f in self.dir.glob("*"):
            try: f.unlink()
            except OSError: pass
        try: self.dir.rmdir()
        except OSError: pass

    def _write_two(self):
        doc = {"tasks": [
            {"kind": "VISIT", "location": {"building": "Cast Iron Kites",
                                           "street": "Loopy Lane"}},
            {"kind": "VISIT", "location": {"building": "The Laughin' Place",
                                           "street": "Silly Street"}},
        ]}
        self.path.write_text(json.dumps(doc), encoding="utf-8")

    def test_a_rebuilt_instance_still_consumes_the_head(self):
        self._write_two()
        provider = st.ScriptedTaskProvider(self.path)
        first = provider.poll()
        self.assertEqual(first.location.building, "Cast Iron Kites")
        # A separately parsed copy: same job, different object.
        rebuilt = st.tasks_from_document(
            json.loads(self.path.read_text(encoding="utf-8"))
        )[0]
        provider.ack(rebuilt)
        second = provider.poll()
        self.assertIsNotNone(second)
        self.assertEqual(second.location.building, "The Laughin' Place")

    def test_the_queue_advances_even_when_nothing_matches(self):
        self._write_two()
        provider = st.ScriptedTaskProvider(self.path)
        provider.poll()
        provider.ack(Task(kind="VISIT"))     # same kind, no location at all
        second = provider.poll()
        self.assertEqual(second.location.building, "The Laughin' Place")

    def test_a_foreign_kind_is_still_a_noop(self):
        self._write_two()
        provider = st.ScriptedTaskProvider(self.path)
        provider.poll()
        provider.ack(Task(kind="RECOVER"))
        self.assertEqual(len(provider), 2)


class TheWarnHookTests(unittest.TestCase):
    """`tasks_from_document(doc, warn=...)` -- a parameter main already passed.

    `navigate_mission`'s startup validation (the fix for "a bad --inject-task
    path is invisible") calls this with `warn=`, and on committed main the
    function took no such argument -- so EVERY `--inject-task` run died with a
    TypeError before it reached the game. These are the callee's side of a call
    that already existed.
    """

    def test_the_keyword_is_accepted_at_all(self) -> None:
        # The regression, stated at its bluntest.
        st.tasks_from_document({"tasks": []}, warn=lambda _msg: None)

    def test_it_is_optional(self) -> None:
        # ScriptedTaskProvider._load and every existing caller pass nothing.
        self.assertEqual(len(st.tasks_from_document({"tasks": [{"kind": "VISIT"}]})), 1)

    def test_a_document_with_no_tasks_key_says_it_read_one_task(self) -> None:
        # Legal (the one-task shorthand) and also exactly what a mistyped
        # "task": [...] looks like, which is the whole reason to say it out loud.
        said: list = []
        st.tasks_from_document({"kind": "VISIT"}, warn=said.append)
        self.assertTrue(said and "ONE task" in said[0], said)

    def test_a_proper_document_says_nothing(self) -> None:
        said: list = []
        st.tasks_from_document({"tasks": [{"kind": "VISIT"}]}, warn=said.append)
        self.assertEqual(said, [])
