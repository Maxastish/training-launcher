# -*- coding: utf-8 -*-
"""The controller of run_control.py on a dummy process: runs, pauses and resumes it, changes its priority, stops it; the window rules."""
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from trainlauncher import engine as rc  # noqa: E402


def make(tmp_path, monkeypatch, seconds=30):
    monkeypatch.setattr(rc, "QDIR", tmp_path)
    ctl = rc.Controller([], log=lambda s: None, limits=(100, 320))
    monkeypatch.setattr(ctl, "_smi", lambda *a: (True, "320"))
    ctl.ram_probe, ctl.disk_probe = (lambda: 100.0), (lambda: 1000.0)                  # the tests do not depend on how busy this computer is
    job = rc.Job("dummy", [sys.executable, "-c", f"import time; time.sleep({seconds})"], lambda: False, tmp_path / "dummy.log", cwd=tmp_path)
    ctl.jobs = [job]
    return ctl, job


def wait(cond, timeout=15):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.2)
    return False


def test_pause_resume_priority_abort(tmp_path, monkeypatch):
    ctl, job = make(tmp_path, monkeypatch)
    ctl.prio = "ниже обычного"
    ctl.start()
    assert wait(lambda: ctl.proc is not None)
    p = psutil.Process(ctl.proc.pid)
    assert p.nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS
    ctl.prio, ctl.load_dirty = "низкий (idle)", True                  # changed while it runs
    assert wait(lambda: p.nice() == psutil.IDLE_PRIORITY_CLASS)
    ctl.manual_pause = True
    assert wait(lambda: p.status() == psutil.STATUS_STOPPED)         # suspended, still alive
    ctl.manual_pause = False
    assert wait(lambda: p.status() != psutil.STATUS_STOPPED)
    ctl.abort = True
    assert wait(lambda: ctl.finished)
    assert not p.is_running()
    assert job.status == "прервано"


def test_stop_timer_after_fold_finishes_current_run(tmp_path, monkeypatch):
    ctl, job = make(tmp_path, monkeypatch, seconds=3)
    ctl.stop_on, ctl.stop_at, ctl.stop_action = True, dt.datetime.now() + dt.timedelta(seconds=1), "fold"
    ctl.jobs.append(rc.Job("second", job.cmd, lambda: False, tmp_path / "second.log", cwd=tmp_path))
    ctl.start()
    assert wait(lambda: ctl.finished, 30)
    assert ctl.stop_after_fold
    assert ctl.jobs[1].status == "в очереди"                          # the second run never started


@pytest.mark.parametrize("now,expected", [
    (dt.datetime(2026, 12, 1, 23, 30), True),                          # night window crossing midnight, 1.7 h fit before 08:00
    (dt.datetime(2026, 12, 2, 7, 0), False),                           # 1 hour left: would not finish
    (dt.datetime(2026, 12, 2, 3, 0), True),
    (dt.datetime(2026, 12, 1, 14, 0), False),                          # daytime, outside
])
def test_window_across_midnight(now, expected):
    assert rc.in_window(now, dt.time(23, 0), dt.time(8, 0), 1.7) is expected


def test_window_same_day_and_too_late():
    assert rc.in_window(dt.datetime(2026, 12, 1, 10, 0), dt.time(9, 0), dt.time(18, 0), 1.7)
    assert not rc.in_window(dt.datetime(2026, 12, 1, 17, 0), dt.time(9, 0), dt.time(18, 0), 1.7)


# ---------------------------------------------------------------------------------------------------------------- resumable runs
FAKE = Path(__file__).resolve().parent / "fake_trainer.py"


def fake_job(tmp_path, total=400, delay=0.05, label="fake"):
    run_dir = tmp_path / label
    run_dir.mkdir(exist_ok=True)
    return rc.Job(label, [sys.executable, str(FAKE), str(run_dir), str(total), str(delay)], lambda: (run_dir / "DONE_MARK").exists(),
                  tmp_path / f"{label}.log", cwd=tmp_path, run_dir=run_dir, resumable=True)


def starts(job):
    return [int(x) for x in (job.run_dir / "starts.log").read_text().split()]


def new_controller(tmp_path, monkeypatch, jobs):
    monkeypatch.setattr(rc, "QDIR", tmp_path)
    ctl = rc.Controller(jobs, log=lambda s: None, limits=(100, 320))
    monkeypatch.setattr(ctl, "_smi", lambda *a: (True, "320"))
    ctl.ram_probe, ctl.disk_probe = (lambda: 100.0), (lambda: 1000.0)
    return ctl


def test_save_and_stop_then_continue_on_another_day(tmp_path, monkeypatch):
    job = fake_job(tmp_path)
    ctl = new_controller(tmp_path, monkeypatch, [job])
    ctl.start()
    assert wait(lambda: (job.run_dir / "state.json").exists())
    ctl.request_save("user")
    assert wait(lambda: ctl.finished)
    assert job.status.startswith("приостановлен на") and not job.done()
    assert 0 < job.percent() < 100
    saved_at = json.loads((job.run_dir / "state.json").read_text())["iter"]
    assert starts(job) == [0]
    ctl2 = new_controller(tmp_path, monkeypatch, [job])                    # another day: a new controller, the same run
    ctl2.start()
    assert wait(lambda: ctl2.finished, 60)
    assert job.done() and job.status == "готово"
    assert starts(job) == [0, saved_at]                                    # continued from the saved iteration, not from the start


def test_window_closing_saves_and_the_next_window_continues(tmp_path, monkeypatch):
    job = fake_job(tmp_path, total=600)
    ctl = new_controller(tmp_path, monkeypatch, [job])
    now = [dt.datetime(2026, 12, 1, 23, 30)]
    ctl.clock = lambda: now[0]
    ctl.window_on, ctl.win_start, ctl.win_end = True, dt.time(23, 0), dt.time(8, 0)
    ctl.start()
    assert wait(lambda: (job.run_dir / "state.json").exists())
    now[0] = dt.datetime(2026, 12, 2, 8, 30)                               # the window has closed
    assert wait(lambda: not ctl.proc and ctl.status.startswith("ждет окна"))
    assert ctl.running() and not job.done()
    saved = json.loads((job.run_dir / "state.json").read_text())["iter"]
    assert 0 < saved < 600 and starts(job) == [0]
    now[0] = dt.datetime(2026, 12, 2, 23, 30)                              # the next evening
    assert wait(lambda: ctl.finished, 60)
    assert job.done() and starts(job) == [0, saved]


def test_save_request_on_a_run_that_cannot_save_stops_the_queue_after_it(tmp_path, monkeypatch):
    first = rc.Job("first", [sys.executable, "-c", "import time; time.sleep(2)"], lambda: False, tmp_path / "f.log", cwd=tmp_path)
    second = rc.Job("second", [sys.executable, "-c", "pass"], lambda: False, tmp_path / "s.log", cwd=tmp_path)
    ctl = new_controller(tmp_path, monkeypatch, [first, second])
    ctl.start()
    assert wait(lambda: ctl.proc is not None)
    ctl.request_save("user")
    assert wait(lambda: ctl.finished, 30)
    assert second.status == "в очереди"


def test_saved_status_and_percent(tmp_path):
    job = fake_job(tmp_path, total=200)
    assert job.initial_status() == "в очереди" and job.percent() is None
    (job.run_dir / "progress.json").write_text(json.dumps(dict(iter=50, total=200, phase="train", checkpoint=True)), encoding="utf-8")
    assert job.percent() == 25.0 and job.initial_status() == "приостановлен на 25 %"
    (job.run_dir / "DONE_MARK").write_text("x")
    assert job.initial_status() == "готово"


def test_power_percent_to_watts():
    lim = (100, 320)
    assert rc.watts_of_percent(100, lim) == 320 and rc.watts_of_percent(75, lim) == 240 and rc.watts_of_percent(50, lim) == 160
    assert rc.watts_of_percent(10, lim) == 100 and rc.watts_of_percent(150, lim) == 320
    assert rc.percent_of_watts(240, lim) == 75.0


# ---------------------------------------------------------------------------------------------------------------- the stop request in every phase
def slow_start_job(tmp_path, startup, mode, total=400, label="slow"):
    run_dir = tmp_path / label
    run_dir.mkdir(exist_ok=True)
    return rc.Job(label, [sys.executable, str(FAKE), str(run_dir), str(total), "0.05", str(startup), mode], lambda: (run_dir / "DONE_MARK").exists(),
                  tmp_path / f"{label}.log", cwd=tmp_path, run_dir=run_dir, resumable=True)


def test_a_stop_requested_while_the_cases_are_loading_is_not_lost(tmp_path, monkeypatch):
    """The bug of the first version: the button pressed during the start-up of the training was deleted by the training and the run went on."""
    job = slow_start_job(tmp_path, startup=3, mode="token")
    ctl = new_controller(tmp_path, monkeypatch, [job])
    ctl.start()
    assert wait(lambda: ctl.proc is not None)
    time.sleep(0.5)                                                        # the training is still "loading"
    ctl.request_save("user")
    assert wait(lambda: ctl.finished, 40)
    assert job.status.startswith("приостановлен на") and not job.done()
    assert starts(job) == [0]


def test_a_flag_removed_unread_by_an_older_training_is_written_again(tmp_path, monkeypatch):
    job = slow_start_job(tmp_path, startup=2, mode="legacy")
    ctl = new_controller(tmp_path, monkeypatch, [job])
    ctl.start()
    assert wait(lambda: ctl.proc is not None)
    time.sleep(0.3)
    ctl.request_save("user")
    assert wait(lambda: ctl.finished, 60)
    assert job.status.startswith("приостановлен на") and not job.done()


def test_a_stale_flag_of_another_run_does_not_stop_a_new_one(tmp_path):
    run_dir = tmp_path / "stale"
    run_dir.mkdir()
    (run_dir / "STOP_REQUESTED").write_text("token-of-an-earlier-run", encoding="utf-8")
    r = subprocess.run([sys.executable, str(FAKE), str(run_dir), "30", "0.01", "0", "token"], env={**os.environ, "TRAIN_STOP_TOKEN": "mine"}, timeout=60)
    assert r.returncode == 0 and (run_dir / "DONE_MARK").exists() and not (run_dir / "STOP_REQUESTED").exists()


def test_the_stop_flag_carries_the_token_of_the_run(tmp_path, monkeypatch):
    job = fake_job(tmp_path, total=600)
    ctl = new_controller(tmp_path, monkeypatch, [job])
    ctl.start()
    assert wait(lambda: (job.run_dir / "state.json").exists())
    seen = []
    orig = Path.write_text

    def spy(self, data, *a, **k):
        if self.name == "STOP_REQUESTED":
            seen.append(data)
        return orig(self, data, *a, **k)
    monkeypatch.setattr(Path, "write_text", spy)
    ctl.request_save("user")
    assert wait(lambda: ctl.finished, 30)
    assert len(seen) >= 1 and len(seen[0]) == 32 and all(c in "0123456789abcdef" for c in seen[0])   # a uuid hex, not a fixed word
