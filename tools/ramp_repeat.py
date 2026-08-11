"""Repeat-sample the Daisy Gardens ramp.

Alternates a HIGH target (Gag Shop, doormat z=10.03) and a LOW one (Pet Shop,
z=0.03) so every traverse must change level, runs the bot once per traverse,
and stops each run as soon as the task resolves.  One run per traverse rather
than one run with a queue, because ScriptedTaskProvider reloads its file after
every ack and would just repeat the head.

    python runs/scratch/ramp_repeat.py 6
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = os.path.join(ROOT, "venv", "Scripts", "python.exe")
SCEN = os.path.join(ROOT, "scenarios")
LOGDIR = os.path.join(ROOT, "runs", "scratch")

TARGETS = [
    ("Gag Shop", "high"),
    ("Pet Shop", "low"),
]
DONE = ("task complete --", "task NOT acked", "standing down")
TIMEOUT_S = 300.0


def write_scenario(path, building):
    doc = {
        "_about": "ramp repeat sample -- one traverse per run",
        "tasks": [{
            "kind": "VISIT",
            "location": {"building": building, "playground": "Daisy Gardens"},
            "slot": 1,
        }],
    }
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=4)


def newest_recording():
    recs = os.path.join(ROOT, "recordings")
    dirs = [d for d in os.listdir(recs) if d.startswith("2026")]
    return max(dirs, key=lambda d: os.path.getmtime(os.path.join(recs, d)))


def run_one(i, building):
    path = os.path.join(SCEN, "scratch_ramp.json")
    write_scenario(path, building)
    log = os.path.join(LOGDIR, "ramp_%02d.log" % i)
    with open(log, "w") as fh:
        proc = subprocess.Popen(
            [PY, "navigate_mission.py", "--auto", "--inject-task",
             "scenarios/scratch_ramp.json"],
            cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
        )
    start = time.time()
    verdict = "timeout"
    while time.time() - start < TIMEOUT_S:
        time.sleep(5.0)
        if proc.poll() is not None:
            verdict = "exited"
            break
        try:
            text = open(log, "rb").read().decode("utf-8", "replace")
        except OSError:
            continue
        hit = next((d for d in DONE if d in text), None)
        if hit:
            verdict = hit
            break
    try:
        proc.terminate()
        proc.wait(timeout=20)
    except Exception:
        pass
    subprocess.run([PY, "-m", "tools.release_keys"], cwd=ROOT,
                   capture_output=True)
    time.sleep(2.0)
    return verdict, newest_recording()


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    for i in range(n):
        building, level = TARGETS[i % len(TARGETS)]
        verdict, rec = run_one(i, building)
        print("%d\t%s\t%s\t%s\t%s" % (i, building, level, verdict, rec),
              flush=True)


if __name__ == "__main__":
    main()
