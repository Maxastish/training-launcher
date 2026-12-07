# -*- coding: utf-8 -*-
"""A toy trainer that follows the protocol of docs/PROTOCOL.md, so that the launcher can be tried and tested without any real training.

    python toy_trainer.py --fold 0 --name demo --resumable [--iters 2000] [--delay 0.01] [--ckpt-every 100] [--startup 0] [--seed 0]

It "trains" by computing a decreasing loss curve, writes the checkpoint, progress.json and train_log.txt in $TRAIN_RUN_DIR, stops with code 75 when the
launcher asks (the file STOP_REQUESTED with the token of the run), continues from its checkpoint, and writes results.txt into $TRAIN_RESULT_DIR at the end.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

RESUME_EXIT = 75


def stop_requested(flag, token):
    """True when the launcher asked this run to stop: the flag file holds the token of the run (a flag of an earlier run is removed and ignored)."""
    try:
        text = Path(flag).read_text(encoding="utf-8").strip()
    except OSError:
        return False
    if token is None or text == token:
        return True
    Path(flag).unlink(missing_ok=True)
    return False


def loss_at(it, iters, seed):
    rng = random.Random(seed * 1000003 + it)
    return 1.6 * math.exp(-4.0 * it / iters) + 0.08 + 0.03 * rng.random()


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--name", default="demo")
    ap.add_argument("--resumable", action="store_true")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--delay", type=float, default=0.01, help="seconds per iteration")
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--startup", type=float, default=0.0, help="seconds of 'loading data' before the first iteration (the stop flag is not read meanwhile)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fail", action="store_true", help="fail at once with an error (to see how the launcher reports it)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)

    run_dir = Path(os.environ.get("TRAIN_RUN_DIR") or Path("runs") / a.name / f"fold{a.fold}")
    result_dir = Path(os.environ.get("TRAIN_RESULT_DIR") or Path("results") / a.name / f"fold{a.fold}")
    token = os.environ.get("TRAIN_STOP_TOKEN")
    run_dir.mkdir(parents=True, exist_ok=True)
    flag, ckpt = run_dir / "STOP_REQUESTED", run_dir / "checkpoint.json"
    log = open(run_dir / "train_log.txt", "a", encoding="utf-8")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    def progress(it, phase):
        (run_dir / "progress.json").write_text(json.dumps(dict(iter=it, total=a.iters, phase=phase, saved=time.strftime("%Y-%m-%d %H:%M:%S"),
                                                               checkpoint=ckpt.exists())), encoding="utf-8")

    if a.fail:
        raise RuntimeError("a deliberate failure of the toy trainer")
    time.sleep(a.startup)
    it0, config = 0, dict(iters=a.iters, seed=a.seed)
    if ckpt.exists():
        saved = json.loads(ckpt.read_text(encoding="utf-8"))
        if saved["config"] != config:
            raise SystemExit(f"the checkpoint was made with other settings {saved['config']}, not {config}")
        it0 = saved["iter"]
        say(f"resumed from the checkpoint at iteration {it0} of {a.iters}")
    elif token is None:
        flag.unlink(missing_ok=True)                                        # started by hand: a flag left from an earlier run must not stop this one
    progress(it0, "train")
    t1 = time.time()
    for it in range(it0 + 1, a.iters + 1):
        time.sleep(a.delay)
        if it % 50 == 0:
            say(f"it {it}/{a.iters} loss {loss_at(it, a.iters, a.seed):.4f} lr {0.01 * (1 - it / a.iters):.5f} {(time.time() - t1) / 50:.2f}s/it")
            t1 = time.time()
        if a.resumable and (it % a.ckpt_every == 0 or it == a.iters or (it % 10 == 0 and stop_requested(flag, token))):
            stop = it < a.iters and stop_requested(flag, token)
            ckpt.write_text(json.dumps(dict(iter=it, config=config)), encoding="utf-8")
            progress(it, "train" if it < a.iters else "eval")
            if stop:
                flag.unlink(missing_ok=True)
                say(f"stop requested: checkpoint saved at iteration {it} of {a.iters}")
                sys.exit(RESUME_EXIT)
    time.sleep(a.delay * 20)                                                  # the "evaluation" at the end
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "results.txt").write_text(f"{a.name}, fold {a.fold}: final loss {loss_at(a.iters, a.iters, a.seed):.4f}\n", encoding="utf-8")
    progress(a.iters, "done")
    ckpt.unlink(missing_ok=True)
    flag.unlink(missing_ok=True)
    say("done")


if __name__ == "__main__":
    main()
