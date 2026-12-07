# -*- coding: utf-8 -*-
"""The catalog of the experiments: parsing, macros, order, errors that are shown instead of crashing, the entries that wait for results."""
import json
import re
from pathlib import Path

import pytest

from trainlauncher import catalog, config, engine


def write_catalog(path, experiments, deferred=None):
    data = {"experiments": experiments}
    if deferred is not None:
        data["deferred"] = deferred
    Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def exp(id_="exp_a", folds=(0, 1), args=("$FULL", "--seed", "3"), runs=None, **kw):
    return dict(id=id_, title="Тест " + id_, description="описание", status="предложено", baseline="база", why_independent="один фактор",
                runs=runs or [dict(name=id_ + "_run", args=list(args), folds=list(folds))], **kw)


def test_macros_are_expanded_and_jobs_go_fold_by_fold(project, tmp_path):
    f = tmp_path / "c.json"
    write_catalog(f, [exp(runs=[dict(name="a", args=["$FULL", "--seed", "1"], folds=[0, 1]), dict(name="b", args=["$FULL", "--seed", "2"], folds=[0, 1])])])
    (e,) = catalog.load(f)
    assert e.error is None
    assert [j.label for j in e.jobs()] == ["a, разбиение 0", "b, разбиение 0", "a, разбиение 1", "b, разбиение 1"]
    cmd = e.jobs()[0].cmd
    assert cmd[1].endswith("toy_trainer.py") and cmd[-1] == "--resumable" and cmd[cmd.index("--name") + 1] == "a" and cmd[cmd.index("--iters") + 1] == "300"
    assert all(j.resumable and j.run_dir and j.result_dir for j in e.jobs())


@pytest.mark.parametrize("bad", [
    dict(id="bad id!"),
    dict(runs=[dict(name="x", args=["--fold", "3"], folds=[0])]),
    dict(runs=[dict(name="x", args=["--resumable"], folds=[0])]),
    dict(runs=[dict(name="x", args=["--name", "y"], folds=[0])]),
    dict(runs=[dict(name="x", args=[5], folds=[0])]),
    dict(runs=[dict(name="x", args=[], folds=[7])]),
    dict(runs=[dict(name="кириллица", args=[], folds=[0])]),
    dict(runs=[]),
    dict(rank=0),
])
def test_a_broken_entry_is_marked_and_the_others_are_kept(project, tmp_path, bad):
    f = tmp_path / "c.json"
    write_catalog(f, [exp("ok_one"), {**exp("bad_one"), **bad}])
    good, broken = catalog.load(f)
    assert good.error is None and broken.error


def test_duplicate_ids_and_a_broken_file(project, tmp_path):
    f = tmp_path / "c.json"
    write_catalog(f, [exp("same"), exp("same")])
    first, second = catalog.load(f)
    assert first.error is None and "twice" in second.error
    f.write_text("{not json", encoding="utf-8")
    (only,) = catalog.load(f)
    assert only.error and only.id == "catalog_error"
    (only,) = catalog.load(tmp_path / "missing.json")
    assert only.error


def test_rank_orders_the_list_and_an_unranked_entry_goes_last(project, tmp_path):
    f = tmp_path / "c.json"
    write_catalog(f, [exp("c3", rank=3), exp("unranked"), exp("a1", rank=1)])
    assert [e.id for e in catalog.load(f)] == ["a1", "c3", "unranked"]


def test_hours_left_counts_a_saved_run_partly(project, tmp_path, monkeypatch):
    f = tmp_path / "c.json"
    write_catalog(f, [exp(folds=[0], args=["--iters", "1000"])])
    (e,) = catalog.load(f)
    full = (1000 * config.cfg.sec_per_it / 60 + config.cfg.overhead_min) / 60
    assert e.hours_left() == pytest.approx(full)
    job = e.jobs()[0]
    job.run_dir.mkdir(parents=True)
    (job.run_dir / "progress.json").write_text(json.dumps(dict(iter=500, total=1000, phase="train", checkpoint=True)), encoding="utf-8")
    assert e.hours_left() == pytest.approx((500 * config.cfg.sec_per_it / 60 + config.cfg.overhead_min) / 60)


def test_deferred_entries_are_checked_and_never_runnable(project, tmp_path):
    f = tmp_path / "c.json"
    write_catalog(f, [exp("one")], deferred=[dict(id="later", title="x", kind="results", waits_for=["one"], fill_in="y"),
                                             dict(id="d1", title="x", kind="results", waits_for=["one"], fill_in="y", runs=[1]),
                                             dict(id="d2", title="x", kind="soon", waits_for=["a"], fill_in="y"),
                                             dict(id="d3", title="x", kind="code", waits_for=[], fill_in="y")])
    ok, with_runs, bad_kind, no_wait = catalog.load_deferred(f)
    assert ok.error is None and with_runs.error and bad_kind.error and no_wait.error
    assert "later" not in [e.id for e in catalog.load(f)]


def test_settings_file_is_checked_for_misspelt_keys(tmp_path):
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"trainer": "t.py", "run_dir": "runs"}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown settings"):
        config.load(f)
    f.write_text(json.dumps({"trainer": "t.py", "runs_dir": "r"}), encoding="utf-8")
    c = config.load(f)
    assert c.runs == tmp_path / "r" and c.trainer_path == tmp_path / "t.py"          # relative paths start at the folder of the file


def test_the_independence_rule_on_a_catalog(project, tmp_path):
    """Every runnable experiment names its baseline and does not mention another runnable one; the run names are all different."""
    ex = Path(__file__).resolve().parents[1] / "examples" / "experiments.json"
    es = catalog.load(ex)
    for e in es:
        assert e.baseline and e.why_independent, e.id
        for o in es:
            if o is not e:
                text = " ".join([e.title, e.description, e.baseline, e.why_independent])
                assert o.id not in text or o.id in ("baseline",), f"{e.id} refers to {o.id}"        # the baseline run is what all of them are compared with
    names = [r["name"] for e in es for r in e.runs]
    assert len(names) == len(set(names))
    assert all(re.match(r"^[A-Za-z0-9_]+$", n) for n in names)
