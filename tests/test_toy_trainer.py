# -*- coding: utf-8 -*-
"""The protocol of docs/PROTOCOL.md end to end: the engine starts the toy trainer through job_for, saves and stops it, continues it, and reports failures."""
import json
import time

import pytest

import toy_trainer
from conftest import controller, wait
from trainlauncher import catalog, config, engine


def job(args, name="demo", fold=0):
    return engine.job_for(name, args, fold, resumable=True)


def test_a_run_goes_through_and_leaves_its_result(project, monkeypatch):
    j = job(["--iters", "200", "--delay", "0.002"])
    ctl = controller([j], monkeypatch)
    ctl.start()
    assert wait(lambda: ctl.finished, 60)
    assert j.done() and j.status == "готово"
    assert (config.cfg.results / "demo" / "fold0" / "results.txt").exists()
    assert json.loads((config.cfg.runs / "demo" / "fold0" / "progress.json").read_text())["phase"] == "done"
    assert not (config.cfg.runs / "demo" / "fold0" / "checkpoint.json").exists()                # cleaned up when finished


def test_save_and_stop_then_continue_from_the_same_iteration(project, monkeypatch):
    j = job(["--iters", "800", "--delay", "0.01", "--ckpt-every", "100"])
    ctl = controller([j], monkeypatch)
    ctl.start()
    assert wait(lambda: (config.cfg.runs / "demo" / "fold0" / "progress.json").exists() and (j.percent() or 0) > 5, 30)
    ctl.request_save("user")
    assert wait(lambda: ctl.finished, 30)
    assert j.status.startswith("приостановлен на") and not j.done()
    saved = json.loads((config.cfg.runs / "demo" / "fold0" / "checkpoint.json").read_text())["iter"]
    assert 0 < saved < 800
    ctl2 = controller([j], monkeypatch)                                                          # another day: a new controller, the same run
    ctl2.start()
    assert wait(lambda: ctl2.finished, 60)
    assert j.done()
    log = (config.cfg.runs / "demo" / "fold0" / "train_log.txt").read_text(encoding="utf-8")
    assert f"resumed from the checkpoint at iteration {saved} of 800" in log


def test_a_stop_requested_while_the_data_are_loading_is_not_lost(project, monkeypatch):
    j = job(["--iters", "400", "--delay", "0.01", "--startup", "3"])
    ctl = controller([j], monkeypatch)
    ctl.start()
    assert wait(lambda: ctl.proc is not None)
    time.sleep(0.5)
    ctl.request_save("user")
    assert wait(lambda: ctl.finished, 40)
    assert j.status.startswith("приостановлен на") and not j.done()


def test_a_failed_run_shows_the_reason_and_two_in_a_row_stop_the_queue(project, monkeypatch):
    jobs = [job(["--fail"], "bad", 0), job(["--fail"], "bad", 1), job(["--iters", "50", "--delay", "0.001"], "good", 0)]
    ctl = controller(jobs, monkeypatch)
    ctl.start()
    assert wait(lambda: ctl.finished, 60)
    assert "a deliberate failure" in jobs[0].error_note and jobs[0].status.startswith("ошибка: RuntimeError")
    assert not jobs[2].done() and jobs[2].status == "в очереди"


def test_the_environment_tells_the_trainer_where_to_write(project, monkeypatch):
    j = job(["--iters", "60", "--delay", "0.001"], "envcheck", 2)
    assert j.run_dir == config.cfg.runs / "envcheck" / "fold2" and j.result_dir == config.cfg.results / "envcheck" / "fold2"
    ctl = controller([j], monkeypatch)
    ctl.start()
    assert wait(lambda: ctl.finished, 60)
    assert j.done() and (j.run_dir / "train_log.txt").exists()


def test_the_flag_of_another_run_is_ignored_and_removed(tmp_path):
    flag = tmp_path / "STOP_REQUESTED"
    flag.write_text("token-of-an-earlier-run", encoding="utf-8")
    assert toy_trainer.stop_requested(flag, "mine") is False and not flag.exists()
    flag.write_text("mine", encoding="utf-8")
    assert toy_trainer.stop_requested(flag, "mine") is True
    assert toy_trainer.stop_requested(tmp_path / "none", "mine") is False


def test_the_example_catalog_is_valid_and_its_runs_are_accepted_by_the_trainer(project, monkeypatch):
    from pathlib import Path
    ex = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.setattr(config, "LOADED", None)
    config.reload(ex / "trainlauncher.json")                                                    # the settings of the example (restored after the test)
    es = catalog.load(ex / "experiments.json")
    assert len(es) >= 4 and all(e.error is None for e in es)
    assert [e.rank for e in es] == list(range(1, len(es) + 1))
    for e in es:
        for j in e.jobs():
            toy_trainer.build_parser().parse_args(j.cmd[2:])                                    # the parser of the trainer accepts every run of the catalog
    ds = catalog.load_deferred(ex / "experiments.json")
    assert ds and all(d.error is None for d in ds)
