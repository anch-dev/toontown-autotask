"""Tests for the "the world has stopped" watchdog.

Client lag cannot be provoked, so the decision was written as a PURE function
over a stream of ``(t, x, y, heading, state)`` and this replays it against the
real thing: ``tests/test_fixtures/freeze_episodes.json``, harvested out of
``recordings/`` by ``tools/build_freeze_fixture.py``.  Every episode in it is
a maximal run of bit-identical pose+state that a live run really produced.
The ones labelled ``fatal`` never recovered -- the run was still sitting in
them when the recording stopped, and the worst is 3.98 hours -- and the ones
labelled ``recovered`` cleared on their own, so firing on any of them would
have restarted a client that was perfectly fine.

The fixture is run-length encoded and expanded back at 1 Hz here.  That is
lossless as far as the rule is concerned: it only ever compares a sample with
its anchor and subtracts two timestamps.
"""

import json
import math
import unittest
from pathlib import Path

from ttbot.recovery.world_freeze import (
    FREEZE_SECONDS,
    PARKED_STATES,
    PoseSample,
    WorldFreezeWatch,
    sample_from_record,
)

FIXTURE = (Path(__file__).resolve().parent / "test_fixtures"
           / "freeze_episodes.json")


def expand(runs, hz: float = 1.0):
    """RLE rows -> PoseSamples: both endpoints of every run, plus 1 Hz inside."""
    step = 1.0 / hz
    for t0, t1, _n, x, y, heading, state in runs:
        t = t0
        while t < t1:
            yield PoseSample(t=t, x=x, y=y, heading=heading, state=state)
            t += step
        yield PoseSample(t=t1, x=x, y=y, heading=heading, state=state)


def frozen_stream(seconds: float, *, state: str = "RESET", hz: float = 10.0):
    step = 1.0 / hz
    n = int(seconds * hz) + 1
    return [PoseSample(t=i * step, x=1.5, y=-2.25, heading=134.0, state=state)
            for i in range(n)]


class PureRuleTests(unittest.TestCase):
    def test_a_moving_toon_never_freezes(self) -> None:
        watch = WorldFreezeWatch()
        stream = [
            PoseSample(t=i * 0.1, x=1.5 + i * 0.4, y=-2.25, heading=134.0,
                       state="DRIVING")
            for i in range(6000)                     # ten minutes of driving
        ]
        self.assertFalse(watch.feed_all(stream).fire)

    def test_a_frozen_toon_fires_at_the_threshold_and_not_before(self) -> None:
        watch = WorldFreezeWatch()
        self.assertFalse(watch.feed_all(
            frozen_stream(FREEZE_SECONDS - 1.0)).fire)
        watch.reset()
        verdict = watch.feed_all(frozen_stream(FREEZE_SECONDS + 1.0))
        self.assertTrue(verdict.fire)
        # It fires AT the threshold: feed_all stops on the first firing sample.
        self.assertAlmostEqual(verdict.seconds, FREEZE_SECONDS, delta=0.2)
        self.assertIn("RESET", verdict.describe())

    def test_a_wedge_is_left_alone_because_its_heading_still_moves(self) -> None:
        """The whole reason heading is in the key.

        21 of 23 recorded wedges freed themselves in a median 8.1 s, nearly all
        through RECOVER_STUCK, and its escape arcs are exactly a toon whose
        position is pinned while its heading sweeps.  Restarting the client
        under that would throw away a working recovery.
        """
        watch = WorldFreezeWatch()
        stream = [
            PoseSample(t=i * 0.1, x=1.5, y=-2.25, heading=(i * 3.0) % 360.0,
                       state="RECOVER STUCK")
            for i in range(6000)
        ]
        self.assertFalse(watch.feed_all(stream).fire)

    def test_standing_still_on_purpose_is_not_a_frozen_world(self) -> None:
        """A fight, a heal, a park: an hour of them may not fire."""
        for state in sorted(PARKED_STATES):
            with self.subTest(state=state):
                watch = WorldFreezeWatch()
                verdict = watch.feed_all(frozen_stream(3600.0, state=state))
                self.assertFalse(verdict.fire)
                self.assertFalse(verdict.frozen)

    def test_leaving_a_driving_state_clears_the_freeze(self) -> None:
        watch = WorldFreezeWatch()
        watch.feed_all(frozen_stream(FREEZE_SECONDS - 10.0))
        self.assertGreater(watch.seconds, 100.0)
        watch.feed(PoseSample(t=200.0, x=1.5, y=-2.25, heading=134.0,
                              state="BATTLE"))
        self.assertEqual(watch.seconds, 0.0)

    def test_an_unreadable_pose_neither_extends_nor_clears_the_freeze(self) -> None:
        """"I did not look" is not "nothing moved" -- and not movement either.

        A three-minute clock that any OCR gap resets would never fire; one that
        a gap ADVANCES would fire on a blind toon that was walking the whole
        time.  So a blind tick does nothing at all.
        """
        watch = WorldFreezeWatch()
        watch.feed_all(frozen_stream(60.0))
        self.assertAlmostEqual(watch.seconds, 60.0, delta=0.2)
        for i in range(600):                          # a minute of blindness
            watch.feed(PoseSample(t=60.0 + i * 0.1, x=None, y=None,
                                  heading=None, state="RESET"))
        self.assertAlmostEqual(watch.seconds, 60.0, delta=0.2,
                               msg="a blind tick advanced the freeze clock")
        # ...and the pose on the far side of it still counts, from the anchor.
        watch.feed(PoseSample(t=200.0, x=1.5, y=-2.25, heading=134.0,
                              state="RESET"))
        self.assertAlmostEqual(watch.seconds, 200.0, delta=0.2)

    def test_a_blind_stretch_cannot_fire_on_its_own(self) -> None:
        watch = WorldFreezeWatch()
        stream = [PoseSample(t=i * 0.1, x=None, y=None, heading=None,
                             state="RESET") for i in range(6000)]
        self.assertFalse(watch.feed_all(stream).fire)

    def test_a_freeze_proved_by_a_handful_of_samples_is_not_proved(self) -> None:
        watch = WorldFreezeWatch()
        sparse = [PoseSample(t=i * 60.0, x=1.5, y=-2.25, heading=134.0,
                             state="RESET") for i in range(5)]
        verdict = watch.feed_all(sparse)
        self.assertTrue(verdict.frozen)
        self.assertGreater(verdict.seconds, FREEZE_SECONDS)
        self.assertFalse(verdict.fire, "fired on four minutes of silence")

    def test_reset_forgets_the_freeze(self) -> None:
        watch = WorldFreezeWatch()
        self.assertTrue(watch.feed_all(frozen_stream(FREEZE_SECONDS + 5)).fire)
        watch.reset()
        self.assertEqual(watch.seconds, 0.0)
        self.assertFalse(watch.feed(
            PoseSample(t=0.0, x=1.5, y=-2.25, heading=134.0,
                       state="RESET")).fire)


class TelemetryRecordTests(unittest.TestCase):
    def test_a_telemetry_row_becomes_a_sample(self) -> None:
        sample = sample_from_record({
            "t_ms": 135428900.0,
            "position": [-167.702, -144.71],
            "heading": 96.5,
            "mission_state": "RESET",
        })
        self.assertEqual(sample.t, 135428.9)
        self.assertEqual(sample.pose, (-167.702, -144.71, 96.5))
        self.assertEqual(sample.state, "RESET")

    def test_a_row_with_no_pose_is_a_sample_with_no_pose(self) -> None:
        sample = sample_from_record({
            "t_ms": 1000.0, "position": None, "heading": None,
            "mission_state": "ACQUIRING",
        })
        self.assertIsNone(sample.pose)
        self.assertEqual(sample.state, "ACQUIRING")

    def test_a_row_with_no_clock_is_refused(self) -> None:
        self.assertIsNone(sample_from_record({"position": [1, 2]}))


@unittest.skipUnless(FIXTURE.exists(),
                     "no freeze fixture (tools/build_freeze_fixture.py)")
class RecordedEpisodeTests(unittest.TestCase):
    """The real thing, replayed.  Every positive; none of the negatives."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.episodes = cls.fixture["episodes"]

    def _replay(self, episode):
        watch = WorldFreezeWatch()
        return watch.feed_all(expand(episode["runs"]))

    def test_the_fixture_holds_both_kinds(self) -> None:
        labels = {e["label"] for e in self.episodes}
        self.assertEqual(labels, {"fatal", "recovered"})
        self.assertGreaterEqual(
            sum(1 for e in self.episodes if e["label"] == "fatal"), 3)
        self.assertGreaterEqual(
            sum(1 for e in self.episodes if e["label"] == "recovered"), 20)

    def test_every_episode_that_never_recovered_fires(self) -> None:
        seen = 0
        for episode in self.episodes:
            if episode["label"] != "fatal":
                continue
            seen += 1
            with self.subTest(recording=episode["recording"],
                              at=episode["at"]):
                verdict = self._replay(episode)
                self.assertTrue(
                    verdict.fire,
                    f"missed {episode['seconds']}s frozen in "
                    f"{episode['state']}: {verdict.describe()}")
                self.assertEqual(verdict.state, episode["state"])
        self.assertTrue(seen)

    def test_no_episode_that_recovered_fires(self) -> None:
        for episode in self.episodes:
            if episode["label"] != "recovered":
                continue
            with self.subTest(recording=episode["recording"],
                              state=episode["state"], at=episode["at"]):
                verdict = self._replay(episode)
                self.assertFalse(
                    verdict.fire,
                    f"would have restarted the client over "
                    f"{episode['seconds']}s in {episode['state']} "
                    f"({episode['recording']} @{episode['at']}), which "
                    f"cleared by itself")

    def test_the_threshold_sits_in_a_real_gap(self) -> None:
        """The margin, stated as a number so it cannot rot quietly.

        Over every recording on disk the longest constant (pose, heading,
        state) run in a driving state that RECOVERED is ~111 s, and the
        shortest that never did is 262 s.  If a future recording narrows that,
        this is where it shows up.
        """
        worst_negative = 0.0
        for episode in self.episodes:
            if episode["label"] != "recovered":
                continue
            if episode["state"] in PARKED_STATES:
                continue                              # never counted at all
            worst_negative = max(worst_negative, episode["seconds"])
        best_positive = min(e["seconds"] for e in self.episodes
                            if e["label"] == "fatal")
        self.assertLess(worst_negative, FREEZE_SECONDS,
                        "a self-clearing freeze now outlasts the threshold")
        self.assertGreater(best_positive, FREEZE_SECONDS,
                           "a fatal freeze is now shorter than the threshold")
        self.assertGreater(FREEZE_SECONDS / worst_negative, 1.5,
                           "less than 1.5x margin over the worst healthy "
                           f"episode ({worst_negative:.1f}s)")

    def test_the_parked_states_are_what_make_the_gap_possible(self) -> None:
        """Not a redundant test: it prices the exclusion.

        Without it the threshold would have to clear a 434 s finished mission
        and a 376 s heal -- i.e. sit above seven minutes, which no fatal
        episode under 726 s would ever reach.
        """
        parked = [e for e in self.episodes
                  if e["state"] in PARKED_STATES and e["label"] == "recovered"]
        self.assertTrue(parked, "fixture has no parked episodes to price")
        self.assertGreater(max(e["seconds"] for e in parked), FREEZE_SECONDS)

    def test_expanding_the_fixture_loses_nothing_the_rule_reads(self) -> None:
        """1 Hz expansion must not shorten a freeze below the threshold."""
        for episode in self.episodes:
            if episode["label"] != "fatal":
                continue
            with self.subTest(recording=episode["recording"]):
                samples = list(expand(episode["runs"]))
                self.assertGreater(len(samples), 100)
                span = samples[-1].t - samples[0].t
                self.assertTrue(math.isfinite(span))
                self.assertGreater(span, FREEZE_SECONDS)


if __name__ == "__main__":                            # pragma: no cover
    unittest.main()
