# -*- coding: utf-8 -*-
"""A stand-in of a resumable trainer for the tests of the engine: counts iterations, writes state and progress.json, stops with code 75
on the file STOP_REQUESTED, continues from state.json, writes DONE_MARK when finished.
    python fake_trainer.py <run_dir> <total> <delay> [startup_seconds] [mode]
startup_seconds: a pause before the loop (the real training loads the cases for the first minutes and does not look at the flag).
mode 'token' (default): like the real training now, the flag counts only with the token of the run (environment variable TRAIN_STOP_TOKEN); a flag
with another content is a stale one and is removed.  mode 'legacy': like the training before the fix, it deletes the flag at its start and obeys any later one.  mode 'deaf': never looks at the flag."""
import json
import os
import sys
import time
from pathlib import Path

run_dir, total, delay = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
startup = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
mode = sys.argv[5] if len(sys.argv) > 5 else "token"
state, flag, marker = run_dir / "state.json", run_dir / "STOP_REQUESTED", run_dir / "DONE_MARK"
token = os.environ.get("TRAIN_STOP_TOKEN")
if mode == "legacy":
    time.sleep(startup * 0.5)
    flag.unlink(missing_ok=True)
    time.sleep(startup * 0.5)
else:
    time.sleep(startup)
it0 = json.loads(state.read_text())["iter"] if state.exists() else 0
with open(run_dir / "starts.log", "a") as f:
    f.write(f"{it0}\n")


def progress(it, phase):
    (run_dir / "progress.json").write_text(json.dumps(dict(iter=it, total=total, phase=phase, checkpoint=True)))


def requested():
    try:
        text = flag.read_text().strip()
    except OSError:
        return False
    if mode == "deaf":
        return False
    if mode == "legacy" or token is None or text == token:
        return True
    flag.unlink(missing_ok=True)
    return False


for it in range(it0 + 1, total + 1):
    time.sleep(delay)
    stop = requested()
    if it % 5 == 0 or stop:
        state.write_text(json.dumps(dict(iter=it)))
        progress(it, "train")
    if stop:
        flag.unlink(missing_ok=True)
        sys.exit(75)
marker.write_text("done")
progress(total, "done")
