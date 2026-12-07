# -*- coding: utf-8 -*-
"""Memory and disk in the controller of run_control.py: the run waits for the memory it needs, is saved and stopped when memory or disk run short and
continues by itself, a training that cannot save in time is killed when the memory is almost gone, the disk priority is low, the hard limit of the
memory of the process works. A dummy trainer (fake_trainer.py) and probes of the free memory and disk that the tests control."""
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from trainlauncher import engine as rc  # noqa: E402

FAKE = Path(__file__).resolve().parent / "fake_trainer.py"


def wait(cond, timeout=15):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.1)
    return False


def fake_job(tmp_path, total=400, delay=0.05, label="fake", mode="token"):
    run_dir = tmp_path / label
    run_dir.mkdir(exist_ok=True)
    return rc.Job(label, [sys.executable, str(FAKE), str(run_dir), str(total), str(delay), "0", mode], lambda: (run_dir / "DONE_MARK").exists(),
                  tmp_path / f"{label}.log", cwd=tmp_path, run_dir=run_dir, resumable=True)


def starts(job):
    return [int(x) for x in (job.run_dir / "starts.log").read_text().split()]


def controller(tmp_path, monkeypatch, jobs):
    monkeypatch.setattr(rc, "QDIR", tmp_path)
    ctl = rc.Controller(jobs, log=lambda s: None, limits=(100, 320))
    monkeypatch.setattr(ctl, "_smi", lambda *a: (True, "320"))
    ctl.ram_probe, ctl.disk_probe = (lambda: 100.0), (lambda: 1000.0)
    return ctl


def test_hard_memory_limit_makes_an_allocation_fail_instead_of_eating_the_memory():
    code = "import time; time.sleep(1.5); x = bytearray(1500 * 2**20); print('allocated')"
    results = {}
    for cap in (1, 4):
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=rc.CREATE_NO_WINDOW)
        job = rc.limit_process_memory(p.pid, cap)
        out, err = p.communicate(timeout=60)
        rc.close_job(job)
        results[cap] = (bool(job), p.returncode, out.decode().strip(), err.decode())
    assert results[1][0] and results[1][1] != 0 and "MemoryError" in results[1][3]
    assert results[4] == (True, 0, "allocated", "")


def test_the_memory_limit_is_applied_to_the_training_process_and_logged(tmp_path, monkeypatch):
    job = fake_job(tmp_path, total=200)
    job.commit_gb = 1.0                                                       # this dummy needs little: the limit of 4 GB is enough
    ctl = controller(tmp_path, monkeypatch, [job])
    ctl.hard_cap_gb = 4.0
    logged = []
    ctl.log_cb = logged.append
    ctl.start()
    assert wait(lambda: ctl.finished, 60)
    assert job.done() and any("предел памяти процесса 4 ГБ задан" in line for line in logged)


@pytest.mark.parametrize("low, expected", [(True, psutil.IOPRIO_VERYLOW), (False, psutil.IOPRIO_NORMAL)])
def test_disk_priority_is_low_by_default_and_normal_when_switched_off(tmp_path, monkeypatch, low, expected):
    job = fake_job(tmp_path, total=400)
    ctl = controller(tmp_path, monkeypatch, [job])
    ctl.low_io = low
    ctl.start()
    assert wait(lambda: ctl.proc is not None)
    assert wait(lambda: ctl.proc is not None and psutil.Process(ctl.proc.pid).ionice() == expected, 10)
    ctl.abort = True
    assert wait(lambda: ctl.finished, 30)


def test_a_run_waits_for_the_memory_it_needs_and_then_starts(tmp_path, monkeypatch):
    job = fake_job(tmp_path, total=60)
    job.ram_gb = 12
    ctl = controller(tmp_path, monkeypatch, [job])
    free = [3.0]
    ctl.ram_probe = lambda: free[0]
    ctl.start()
    assert wait(lambda: ctl.status.startswith("ждет свободной памяти"), 10)
    assert ctl.proc is None and "≈ 12" in ctl.status
    free[0] = 40.0
    assert wait(lambda: ctl.finished, 60)
    assert job.done()


def test_the_memory_gate_can_be_switched_off(tmp_path, monkeypatch):
    job = fake_job(tmp_path, total=40)
    ctl = controller(tmp_path, monkeypatch, [job])
    ctl.ram_probe, ctl.ram_gate = (lambda: 1.0), False
    ctl.hold_s = 10 ** 6                                                     # the shortage guard does not interfere in this test
    ctl.start()
    assert wait(lambda: ctl.finished, 60)
    assert job.done()


def test_a_run_does_not_start_when_the_disk_is_nearly_full(tmp_path, monkeypatch):
    job = fake_job(tmp_path, total=40)
    ctl = controller(tmp_path, monkeypatch, [job])
    disk = [2.0]
    ctl.disk_probe = lambda: disk[0]
    ctl.start()
    assert wait(lambda: ctl.status.startswith("мало места на диске"), 10) and ctl.proc is None
    disk[0] = 500.0
    assert wait(lambda: ctl.finished, 60)
    assert job.done()


@pytest.mark.parametrize("what", ["ram", "disk"])
def test_a_shortage_while_running_saves_and_the_run_continues_when_there_is_enough_again(tmp_path, monkeypatch, what):
    job = fake_job(tmp_path, total=600)
    job.ram_gb = 12                                                            # the run needs 12 GB free to start again after the save
    ctl = controller(tmp_path, monkeypatch, [job])
    ctl.hold_s = 0.5
    ram, disk = [100.0], [1000.0]
    ctl.ram_probe, ctl.disk_probe = (lambda: ram[0]), (lambda: disk[0])
    ctl.start()
    assert wait(lambda: (job.run_dir / "state.json").exists())
    (ram if what == "ram" else disk)[0] = 0.5                               # below the floor (1.5 GB of memory, 5 GB of disk)
    word = "ждет свободной памяти" if what == "ram" else "мало места на диске"
    assert wait(lambda: ctl.proc is None and word in ctl.status, 30)
    assert ctl.running() and not job.done() and job.saved_status()
    saved = json.loads((job.run_dir / "state.json").read_text())["iter"]
    ram[0], disk[0] = 100.0, 1000.0
    assert wait(lambda: ctl.finished, 90)
    assert job.done() and starts(job) == [0, saved]


def test_a_training_that_cannot_save_in_time_is_killed_when_the_memory_is_almost_gone(tmp_path, monkeypatch):
    job = fake_job(tmp_path, total=200, mode="deaf")
    ctl = controller(tmp_path, monkeypatch, [job])
    ctl.hold_s, ctl.kill_after_s, ctl.ram_gate = 0.5, 2.0, False
    ram = [100.0]
    ctl.ram_probe = lambda: ram[0]
    logged = []
    ctl.log_cb = logged.append
    ctl.start()
    assert wait(lambda: (job.run_dir / "state.json").exists())
    ram[0] = 0.2                                                               # far below the floor: the memory is almost gone
    assert wait(lambda: any("остановлено принудительно, продолжится" in line for line in logged), 60)
    ram[0] = 100.0
    assert wait(lambda: ctl.finished, 90)
    assert job.done()                                                           # the second run started again and finished


def test_resources_snapshot_and_folder_size(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"x" * 1024 * 1024)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"x" * 1024 * 1024)
    assert rc.folder_size_gb(tmp_path) == pytest.approx(2 / 1024)
    r = rc.resources_snapshot(None, tmp_path)
    assert r["ram_total"] > 1 and 0 < r["ram_free"] <= r["ram_total"] and r["proc"] == 0 and r["disk_free"] > 0


# ---------------------------------------------------------------------------------------------------------------- failures: the reason is shown and the queue does not repeat them
def failing_job(tmp_path, label, message="torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 192.00 MiB"):
    code = f"import sys; sys.stderr.write('Traceback (most recent call last):\\n  File x\\n{message}\\n'); sys.exit(1)"
    return rc.Job(label, [sys.executable, "-c", code], lambda: False, tmp_path / f"{label}.log", cwd=tmp_path)


def test_a_limit_below_what_the_training_needs_is_not_applied(tmp_path, monkeypatch):
    """The failure of 2026-12-07: a hard limit of 10 GB made every run fail with an out-of-memory error of the video card."""
    job = fake_job(tmp_path, total=60)
    job.commit_gb = 18.0                                                       # what this run needs
    ctl = controller(tmp_path, monkeypatch, [job])
    ctl.hard_cap_gb = 10.0
    logged = []
    ctl.log_cb = logged.append
    ctl.start()
    assert wait(lambda: ctl.finished, 60)
    assert job.done()
    assert any("НЕ применен" in line and "10 ГБ" in line for line in logged) and not any("предел памяти процесса 10 ГБ задан" in line for line in logged)


def test_a_failed_run_shows_why_and_hints_at_the_limit(tmp_path, monkeypatch):
    job = failing_job(tmp_path, "oom")
    ctl = controller(tmp_path, monkeypatch, [job])
    ctl.retry_delay_s = 0.1
    ctl.hard_cap_gb = 30.0                                                      # a limit is set (large enough to be applied), so the hint applies
    logged = []
    ctl.log_cb = logged.append
    ctl.start()
    assert wait(lambda: ctl.finished, 60)
    assert job.status.startswith("ошибка: torch.OutOfMemoryError")
    assert "CUDA out of memory" in job.error_note and "жесткий предел памяти процесса 30 ГБ" in job.error_note
    assert any("ошибка: torch.OutOfMemoryError" in line for line in logged)


def test_a_failed_run_without_a_limit_has_no_hint(tmp_path, monkeypatch):
    job = failing_job(tmp_path, "plain", message="RuntimeError: something else")
    ctl = controller(tmp_path, monkeypatch, [job])
    ctl.retry_delay_s = 0.1
    ctl.start()
    assert wait(lambda: ctl.finished, 60)
    assert job.error_note == "RuntimeError: something else"


def test_two_failed_runs_in_a_row_stop_the_queue(tmp_path, monkeypatch):
    jobs = [failing_job(tmp_path, "a"), failing_job(tmp_path, "b"), fake_job(tmp_path, total=20, label="c")]
    ctl = controller(tmp_path, monkeypatch, jobs)
    ctl.retry_delay_s = 0.1
    logged = []
    ctl.log_cb = logged.append
    ctl.start()
    assert wait(lambda: ctl.finished, 90)
    assert jobs[0].status.startswith("ошибка") and jobs[1].status.startswith("ошибка")
    assert jobs[2].status == "в очереди" and not jobs[2].done()                 # the third run was not started
    assert any("два прогона подряд завершились ошибкой" in line for line in logged)


def test_a_success_in_between_resets_the_count_of_failures(tmp_path, monkeypatch):
    jobs = [failing_job(tmp_path, "a"), fake_job(tmp_path, total=20, label="ok"), failing_job(tmp_path, "b"), fake_job(tmp_path, total=20, label="ok2")]
    ctl = controller(tmp_path, monkeypatch, jobs)
    ctl.retry_delay_s = 0.1
    ctl.start()
    assert wait(lambda: ctl.finished, 90)
    assert jobs[3].done()                                                       # one failure, a success, one failure: the queue went on
