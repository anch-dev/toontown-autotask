"""The lock that says which agent may drive the client.

Every path here is pure state over a temp directory: no git, no psutil, no
game.  ``lock_root`` and ``_owner_id`` are the two seams -- the real ones shell
out to git, and what is being tested is what happens once they have answered.
"""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

from ttbot import live_lock


class LockTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._real_root = live_lock.lock_root
        self._real_owner = live_lock._owner_id
        self._real_label = live_lock._owner_label
        self._real_alive = live_lock._alive
        self.owner = "c:/wt/entry-check"
        self.alive_pids = {os.getpid()}
        live_lock.lock_root = lambda cwd=None: self.root
        live_lock._owner_id = lambda cwd=None: self.owner
        live_lock._owner_label = lambda cwd=None: self.owner.rsplit("/", 1)[-1]
        live_lock._alive = lambda pids: [int(p) for p in (pids or ())
                                         if int(p) in self.alive_pids]
        self.addCleanup(self._restore)

    def _restore(self):
        live_lock.lock_root = self._real_root
        live_lock._owner_id = self._real_owner
        live_lock._owner_label = self._real_label
        live_lock._alive = self._real_alive
        self._tmp.cleanup()

    # -- the ordinary round trip ------------------------------------------

    def test_acquire_then_release(self):
        holder = live_lock.acquire(session_hold=True, note="a live test")
        self.assertEqual(holder["owner"], self.owner)
        self.assertIsNotNone(live_lock.read_holder(self.root))
        self.assertTrue(live_lock.release(drop_session=True, left="TTC pg"))
        self.assertIsNone(live_lock.read_holder(self.root))

    def test_a_second_worktree_is_refused(self):
        live_lock.acquire(session_hold=True)
        self.owner = "c:/wt/panel-tracking"
        with self.assertRaises(live_lock.LockBusy):
            live_lock.acquire(session_hold=True)

    def test_the_same_worktree_joins_its_own_hold(self):
        """The supervisor holds it and the bot it spawns must not deadlock
        against its own parent."""
        live_lock.acquire(session_hold=True, pid=111)
        self.alive_pids = {111, 222}
        holder = live_lock.acquire(session_hold=False, pid=222)
        self.assertEqual(holder["pids"], [111, 222])

    def test_a_session_hold_outlives_the_run_inside_it(self):
        live_lock.acquire(session_hold=True, pid=111)
        self.alive_pids = {111, 222}
        live_lock.acquire(session_hold=False, pid=222)
        # The bot exits; the agent's session hold must survive it.
        self.assertFalse(live_lock.release(pid=222))
        self.assertIsNotNone(live_lock.read_holder(self.root))
        self.assertTrue(live_lock.release(pid=111, drop_session=True))
        self.assertIsNone(live_lock.read_holder(self.root))

    def test_a_foreign_release_is_ignored(self):
        live_lock.acquire(session_hold=True)
        self.owner = "c:/wt/lag-hold"
        self.assertFalse(live_lock.release(drop_session=True))
        self.owner = "c:/wt/entry-check"
        self.assertIsNotNone(live_lock.read_holder(self.root))

    # -- staleness --------------------------------------------------------

    def test_a_live_hold_is_never_broken_by_the_clock(self):
        """A hold with a running process is legitimate however old it is."""
        live_lock.acquire(session_hold=True, pid=111)
        self.alive_pids = {111}
        holder = live_lock.read_holder(self.root)
        holder["heartbeat"] = time.time() - 10 * live_lock.STALE_AFTER_S
        live_lock._write_holder(self.root, holder)
        self.owner = "c:/wt/panel-tracking"
        with self.assertRaises(live_lock.LockBusy):
            live_lock.acquire(session_hold=True)

    def test_an_abandoned_hold_is_broken(self):
        """A crashed agent must not lock the game out for ever."""
        live_lock.acquire(session_hold=True, pid=111)
        self.alive_pids = set()             # the agent died
        holder = live_lock.read_holder(self.root)
        holder["heartbeat"] = time.time() - live_lock.STALE_AFTER_S - 1
        live_lock._write_holder(self.root, holder)
        self.owner = "c:/wt/panel-tracking"
        taken = live_lock.acquire(session_hold=True, log=lambda *_: None)
        self.assertEqual(taken["owner"], "c:/wt/panel-tracking")
        events = [row for row in
                  (self.root / "journal.jsonl").read_text(encoding="utf-8").splitlines()
                  if "broken-stale" in row]
        self.assertEqual(len(events), 1, "a broken hold must be journaled")

    def test_a_dead_but_recent_hold_is_kept(self):
        """Between an agent's turns nothing of its own is running, and that is
        not the same as an agent that has gone away."""
        live_lock.acquire(session_hold=True, pid=111)
        self.alive_pids = set()
        self.owner = "c:/wt/panel-tracking"
        with self.assertRaises(live_lock.LockBusy):
            live_lock.acquire(session_hold=True)

    def test_heartbeat_only_from_the_holder(self):
        live_lock.acquire(session_hold=True)
        before = live_lock.read_holder(self.root)["heartbeat"]
        self.owner = "c:/wt/lag-hold"
        self.assertFalse(live_lock.heartbeat())
        self.owner = "c:/wt/entry-check"
        time.sleep(0.01)
        self.assertTrue(live_lock.heartbeat())
        self.assertGreater(live_lock.read_holder(self.root)["heartbeat"], before)

    # -- reporting --------------------------------------------------------

    def test_an_unreadable_holder_file_still_reads_as_held(self):
        """A half-written holder file must never read as "free"."""
        live_lock.acquire(session_hold=True)
        live_lock._holder_file(self.root).write_text("{not json", encoding="utf-8")
        holder = live_lock.read_holder(self.root)
        self.assertIsNotNone(holder)
        self.owner = "c:/wt/panel-tracking"
        with self.assertRaises(live_lock.LockBusy):
            live_lock.acquire(session_hold=True)

    def test_describe_names_the_holder_and_the_overrun(self):
        holder = live_lock.acquire(session_hold=True, note="FM-86 door legs")
        self.assertIn("entry-check", live_lock.describe(holder))
        self.assertIn("FM-86", live_lock.describe(holder))
        holder["acquired"] = time.time() - live_lock.SOFT_CAP_S - 60
        self.assertIn("soft cap", live_lock.describe(holder))


class ProcessScanTests(unittest.TestCase):
    """``guard`` does not trust the lock, because an agent that forgot to take
    it also did not write one."""

    def test_the_markers_cover_every_driving_entry_point(self):
        for name in ("navigate_mission", "navigate_street", "navigate_ttc",
                     "run_bot_supervised"):
            self.assertIn(name, live_lock.BOT_MARKERS)

    def test_our_own_process_is_never_a_conflict(self):
        # This test process has no bot marker in its command line, but the
        # ancestor exclusion is what stops the supervisor blocking its own
        # child, so assert the set at least contains us.
        self.assertIn(os.getpid(), live_lock._ancestors(os.getpid()))


if __name__ == "__main__":
    unittest.main()
