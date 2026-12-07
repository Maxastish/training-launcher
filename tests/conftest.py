# -*- coding: utf-8 -*-
import os
import sys
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

from trainlauncher import config, engine  # noqa: E402


@pytest.fixture
def project(tmp_path, monkeypatch):
    """The settings of a throw-away project in a temporary folder: the toy trainer, its own runs, results and logs, no waiting for memory or disk."""
    for key, value in dict(base=str(tmp_path), runs_dir="runs", results_dir="results", queue_dir="logs", catalog="experiments.json", done_marker="results.txt",
                           trainer=str(ROOT / "examples" / "toy_trainer.py"), trainer_cwd=str(ROOT / "examples"), python=sys.executable,
                           macros={"$FULL": ["--iters", "300", "--delay", "0.005"]}, n_folds=5, default_ram_gb=0.0, default_commit_gb=0.0,
                           sec_per_it=0.1, overhead_min=1.0, default_iters=300).items():
        monkeypatch.setattr(config.cfg, key, value)
    monkeypatch.setattr(engine, "RUNS", config.cfg.runs)
    monkeypatch.setattr(engine, "QDIR", config.cfg.queue)
    monkeypatch.setattr(engine, "DEFAULT_RAM_GB", 0.0)
    monkeypatch.setattr(engine, "DEFAULT_COMMIT_GB", 0.0)
    return tmp_path


def controller(jobs, monkeypatch, limits=(100, 320)):
    """A controller whose nvidia-smi, free memory and free disk are under the control of the test."""
    ctl = engine.Controller(jobs, log=lambda s: None, limits=limits)
    monkeypatch.setattr(ctl, "_smi", lambda *a: (True, str(limits[1]) if limits else ""))
    ctl.ram_probe, ctl.disk_probe = (lambda: 100.0), (lambda: 1000.0)
    ctl.retry_delay_s = 0.2
    return ctl


def wait(cond, timeout=20, step=0.1):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(step)
    return False
