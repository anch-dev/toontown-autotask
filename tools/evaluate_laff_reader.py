"""Score :mod:`laff_reader` against hand-read ground truth.

The laff dial is the bot's only "am I about to die" channel -- the LOW_LAFF
watchdog, the START gate and ``laff_recovery`` all read it -- so a confident
wrong number is the one failure it cannot afford.  Unit tests prove the
plumbing; they cannot prove the matcher reads *18* as 18.  This does, against
``laff_ground_truth.json``: 100 frames from local recordings, every label read
by eye off a magnified crop and NEVER from the reader's own output (CLAUDE.md's
nametag lesson -- a label set produced by the matcher under test proves
nothing).

Four outcomes per legible frame, and they are deliberately not one number:

  * **correct**   -- both eyes match the hand-read pair.
  * **wrong**     -- a number was returned and it is not the hand-read pair.
    The only outcome that can hurt the run; a HIGH current is worse still, so
    it is broken out separately.
  * **abstain**   -- the reader returned ``None``.  Acceptable and often
    correct: the caller can wait a tick, and ``live_laff`` keeps the last
    good reading.
  * On a frame whose ground truth is null (loading screen, sad state) a
    reading is a **false read** and ``None`` is correct.

Offline: needs only the recordings and cv2.  Usage::

    .\\venv\\Scripts\\python.exe evaluate_laff_reader.py
    .\\venv\\Scripts\\python.exe evaluate_laff_reader.py --verbose
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GROUND_TRUTH = Path(__file__).resolve().parent.parent / "eval" / "laff_ground_truth.json"
RECORDINGS = Path(__file__).resolve().parent.parent / "recordings"


def load_ground_truth(path: Path = GROUND_TRUTH) -> list[dict]:
    with path.open() as fh:
        return json.load(fh)["frames"]


def _frame_path(entry: dict) -> Path:
    return RECORDINGS / entry["recording"] / entry["frame"]


def evaluate(entries: list[dict], read) -> dict:
    """Run ``read(frame)`` over every entry; return a result dict.

    ``read`` is injected so a candidate reader can be scored without editing
    this file (and so the tests can score a stub).
    """
    import cv2

    rows = []
    for entry in entries:
        path = _frame_path(entry)
        image = cv2.imread(str(path))
        if image is None:
            rows.append({**entry, "outcome": "missing"})
            continue
        reading = read(image)
        got = None if reading is None else (reading.current, reading.maximum)
        want = (entry["current"], entry["maximum"])
        legible = want[0] is not None
        if not legible:
            outcome = "false_read" if got is not None else "correct_abstain"
        elif got is None:
            outcome = "abstain"
        elif got == want:
            outcome = "correct"
        else:
            outcome = "wrong"
        rows.append({
            **entry,
            "got_current": None if got is None else got[0],
            "got_maximum": None if got is None else got[1],
            "confidence": None if reading is None else round(
                float(reading.confidence), 3),
            "outcome": outcome,
        })
    return summarise(rows)


def summarise(rows: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
    legible = [r for r in rows if r["current"] is not None
               and r["outcome"] != "missing"]
    illegible = [r for r in rows if r["current"] is None
                 and r["outcome"] != "missing"]
    wrong = [r for r in rows if r["outcome"] == "wrong"]
    # Reading HIGH is the dangerous direction: it is what walks a dying toon
    # past the laff floor and into a fight.
    reads_high = [r for r in wrong if r["got_current"] > r["current"]]
    impossible = [r for r in rows
                  if r.get("got_current") is not None
                  and r["got_current"] > r["got_maximum"]]
    return {
        "rows": rows,
        "counts": counts,
        "legible": len(legible),
        "illegible": len(illegible),
        "correct": counts.get("correct", 0),
        "wrong": len(wrong),
        "reads_high": len(reads_high),
        "abstain": counts.get("abstain", 0),
        "false_read": counts.get("false_read", 0),
        "correct_abstain": counts.get("correct_abstain", 0),
        "impossible": len(impossible),
        "missing": counts.get("missing", 0),
    }


def report(result: dict, verbose: bool = False) -> None:
    n = result["legible"]
    correct = result["correct"]
    print(f"legible frames   : {n}")
    if n:
        print(f"  correct        : {correct}  ({100.0 * correct / n:.1f}%)")
        print(f"  WRONG          : {result['wrong']}"
              f"   (of which reads HIGH: {result['reads_high']})")
        print(f"  abstained      : {result['abstain']}")
    print(f"illegible frames : {result['illegible']}")
    print(f"  correct abstain: {result['correct_abstain']}")
    print(f"  FALSE READ     : {result['false_read']}")
    print(f"impossible (cur > max) returned : {result['impossible']}")
    if result["missing"]:
        print(f"frames not on disk: {result['missing']}")
    if verbose:
        print()
        for row in result["rows"]:
            if row["outcome"] in ("correct", "correct_abstain"):
                continue
            print(f"  #{row['id']:3d} {row['recording']}/{row['frame']}"
                  f"  want {row['current']}/{row['maximum']}"
                  f"  got {row.get('got_current')}/{row.get('got_maximum')}"
                  f"  conf {row.get('confidence')}  [{row['outcome']}]")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ground-truth", type=Path, default=GROUND_TRUTH)
    parser.add_argument("--verbose", action="store_true",
                        help="list every frame the reader did not get right")
    args = parser.parse_args(argv)

    from ttbot.perception.laff_reader import read_laff

    entries = load_ground_truth(args.ground_truth)
    result = evaluate(entries, read_laff)
    report(result, verbose=args.verbose)
    return 0 if result["wrong"] == 0 and result["false_read"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
