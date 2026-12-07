# -*- coding: utf-8 -*-
"""The window without a screen (offscreen): the load, the catalog that is re-read, the buttons on the toy trainer, memory and disk, administrator rights."""
import json
import os
import time
from pathlib import Path

import pytest
from PyQt5.QtWidgets import QApplication, QMessageBox

from conftest import wait
from trainlauncher import catalog, config, engine
from trainlauncher import launcher as L

app = QApplication.instance() or QApplication([])


def pump(cond, timeout=20):
    return wait(lambda: (app.processEvents() or True) and cond(), timeout)


def write_catalog(path, experiments, deferred=None):
    data = {"experiments": experiments}
    if deferred is not None:
        data["deferred"] = deferred
    Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def exp(id_, rank=None, args=("$FULL",), folds=(0,), **kw):
    d = dict(id=id_, title="Тест " + id_, description="описание " + id_, status="предложено", baseline="база", why_independent="один фактор",
             runs=[dict(name=id_ + "_run", args=list(args), folds=list(folds))], **kw)
    if rank:
        d["rank"] = rank
    return d


def window(project, monkeypatch, experiments=None, deferred=None, limits=(100, 320)):
    cat = project / "experiments.json"
    write_catalog(cat, experiments or [exp("alpha", 1), exp("beta", 2)], deferred)
    w = L.Launcher(catalog_path=cat, limits=limits)
    monkeypatch.setattr(w.ctl, "_smi", lambda *a: (True, "320"))
    w.ctl.ram_probe, w.ctl.disk_probe = (lambda: 100.0), (lambda: 1000.0)
    w.ctl.retry_delay_s = 0.2
    return w, cat


# ---------------------------------------------------------------------------------------------------------------- the load
def test_load_percent_watts_and_energy_are_linked():
    ld = L.Load((100, 320))
    got = {}
    ld.wattsChanged.connect(lambda v: got.update(w=v))
    ld.percentChanged.connect(lambda v: got.update(p=v))
    ld.kwhChanged.connect(lambda v: got.update(k=v))
    ld.setPercent(75)
    assert got == {"p": 75, "w": 240, "k": 0.24}
    ld.setWatts(160)
    assert ld.percent == 50 and got["w"] == 160
    ld.setPercent(5)                                                          # the card does not go below its lowest limit: the slider stops at 32 %
    assert ld.percent == ld.min_percent == 32 and ld.watts == 102


def test_a_card_with_other_limits_and_no_card_at_all():
    assert L.Load((60, 200)).min_percent == 30 and L.Load((60, 200), 50).watts == 100
    none = L.Load(None)
    none.setPercent(50)
    assert none.watts == 0 and none.min_percent == 100


def test_speed_note_and_calibration(tmp_path):
    assert "замеров" in L.speed_note({}, 240, 320)
    note = L.speed_note({320: 0.24, 240: 0.264}, 240, 320)
    assert "0,26 с на итерацию" in note and "+10 %" in note
    assert L.speed_note({320: 0.24}, 320, 320) == "по замерам 0,24 с на итерацию"
    f = tmp_path / "cal.json"
    L.save_calibration({320: 0.24, 240: 0.26}, f)
    assert L.load_calibration(f) == {320: 0.24, 240: 0.26} and L.load_calibration(tmp_path / "none.json") == {}


def test_without_an_nvidia_card_the_load_slider_is_off_and_says_why(project, monkeypatch):
    w, _ = window(project, monkeypatch, limits=None)
    assert not w.slider.isEnabled() and "недоступен" in w.load_label.text() and "nvidia-smi" in w.load_note.text()
    w.close()


# ---------------------------------------------------------------------------------------------------------------- the curve
def test_curve_saved_only_when_changed(tmp_path):
    c = L.CurveWidget()
    c.folder = tmp_path
    c.resize(600, 320)
    assert not c.save()
    c.setData([(100, 1.4), (200, 1.1), (300, 0.9)], 1000, "test", "t")
    assert c.save() and (tmp_path / "t.png").stat().st_size > 1000
    assert not c.save()
    c.setData([(100, 1.4), (200, 1.1), (300, 0.9), (400, 0.8)], 1000, "test", "t")
    assert c.save()


def test_train_log_of_a_resumed_run_keeps_the_last_value_of_an_iteration(tmp_path):
    f = tmp_path / "train_log.txt"
    f.write_text("it 100/10000 loss 1.4244 lr 0.00198 0.25s/it\nit 200/10000 loss 1.0772 lr 0.00196 0.24s/it\n"
                 "resumed from the checkpoint at iteration 100 of 10000\nit 200/10000 loss 1.0800 lr 0.00196 0.24s/it\nit 300/10000 loss 0.9 lr 0.00195 0.24s/it\n", encoding="utf-8")
    assert L.read_train_log(f) == ([(100, 1.4244), (200, 1.08), (300, 0.9)], 10000)
    assert L.read_train_log(tmp_path / "none.txt") == ([], 0)


def test_nice_ticks_are_round():
    t = L.nice_ticks(0, 10000)
    assert t[0] == 0 and t[-1] == 10000 and all(v % 1000 == 0 for v in t) and 4 <= len(t) <= 7
    t = L.nice_ticks(0.44, 1.49)
    assert t[0] >= 0.44 and t[-1] <= 1.49 and len(t) >= 3 and all(abs(v * 4 - round(v * 4)) < 1e-9 for v in t)


def test_the_curve_tab_lists_the_logs_of_the_runs_on_the_disk(project, monkeypatch):
    log = config.cfg.runs / "somerun" / "fold1" / "train_log.txt"
    log.parent.mkdir(parents=True)
    log.write_text("it 50/100 loss 0.9 lr 0.001 0.01s/it\nit 100/100 loss 0.5 lr 0.0 0.01s/it\n", encoding="utf-8")
    w, _ = window(project, monkeypatch)
    assert ("somerun, разбиение 1", log) in w.curve_sources()
    w.curve_sources_cache = w.curve_sources()
    w.update_curve()                                                          # fills the list of the sources
    w.curve_src.setCurrentIndex(1)
    w.update_curve()
    assert w.curve.points == [(50, 0.9), (100, 0.5)] and "somerun" in w.curve.title
    w.close()


# ---------------------------------------------------------------------------------------------------------------- the catalog in the window
def test_the_list_follows_the_catalog_and_the_checks_make_the_queue(project, monkeypatch):
    w, _ = window(project, monkeypatch)
    assert w.exp_list.count() == 2 and w.jobs_table.rowCount() == 0 and w.exp_list.item(0).text().startswith("1. ")
    w.exp_list.item(0).setCheckState(L.Qt.Checked)
    assert w.jobs_table.rowCount() == 1 and "в очереди 1" in w.queue_label.text()
    w.close()


def test_a_new_experiment_appears_without_restart_and_the_button_does_the_same(project, monkeypatch):
    w, cat = window(project, monkeypatch)
    w.exp_list.item(1).setCheckState(L.Qt.Checked)
    write_catalog(cat, [exp("alpha", 1), exp("beta", 2), exp("gamma", 3)])
    os.utime(cat, (time.time() + 5, time.time() + 5))
    w.refresh()
    assert w.exp_list.count() == 3 and w.checked_ids() == ["beta"]
    write_catalog(cat, [exp("alpha", 1)])
    w.b_sync.click()
    assert w.exp_list.count() == 1 and w.checked_ids() == []
    w.close()


def test_a_broken_entry_is_shown_and_the_deferred_ones_are_listed_but_not_checkable(project, monkeypatch):
    w, _ = window(project, monkeypatch, [exp("alpha", 1), {**exp("beta", 2), "runs": []}],
                  [dict(id="later", title="Позже", kind="results", waits_for=["alpha"], fill_in="лучшее значение", description="после alpha")])
    assert not (w.exp_list.item(1).flags() & L.Qt.ItemIsUserCheckable) and "ошибка" in w.exp_list.item(1).text()
    assert w.exp_list.count() == 4                                           # two experiments, the heading, the deferred entry
    assert not (w.exp_list.item(3).flags() & L.Qt.ItemIsUserCheckable)
    w.exp_list.item(0).setCheckState(L.Qt.Checked)
    assert w.checked_ids() == ["alpha"]
    w.exp_list.setCurrentRow(3)
    assert "Ждет: alpha" in w.exp_desc.text() and "лучшее значение" in w.exp_desc.text()
    w.exp_list.setCurrentRow(1)
    assert "Ошибка в каталоге" in w.exp_desc.text()
    w.close()


# ---------------------------------------------------------------------------------------------------------------- the buttons
def test_buttons_start_pause_save_and_continue_on_the_toy_trainer(project, monkeypatch):
    import psutil
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    w, _ = window(project, monkeypatch, [exp("slow", 1, args=("--iters", "800", "--delay", "0.01", "--ckpt-every", "100"))])
    w.exp_list.item(0).setCheckState(L.Qt.Checked)
    w.slider.setValue(50)                                                     # 50 % = 160 W
    assert "160 Вт" in w.load_label.text()
    w.on_start()
    assert pump(lambda: w.ctl.proc is not None) and w.ctl.power_w == 160
    p = psutil.Process(w.ctl.proc.pid)
    w.on_pause()
    assert pump(lambda: p.status() == psutil.STATUS_STOPPED)
    w.refresh()
    assert w.b_pause.text() == "Продолжить" and w.state.text().startswith("пауза")
    w.on_pause()
    assert pump(lambda: p.status() != psutil.STATUS_STOPPED and (w.ctl.current.percent() or 0) > 5)
    w.on_save()
    assert pump(lambda: w.ctl.finished, 30)
    w.refresh()
    job = w.ctl.jobs[0]
    assert job.status.startswith("приостановлен на") and not job.done()
    assert w.jobs_table.item(0, 1).text().startswith("приостановлен на") and w.jobs_table.item(0, 2).text().endswith("%")
    w.label_experiments()
    assert "приостановлено 1" in w.exp_list.item(0).text()
    w.on_start()                                                              # the next day: the same button continues the run
    assert pump(lambda: w.ctl.finished and job.done(), 60)
    w.close()


def test_the_settings_of_memory_and_disk_reach_the_controller_and_the_defaults_protect(project, monkeypatch):
    w, _ = window(project, monkeypatch)
    w.read_resources()
    c = w.ctl
    assert c.ram_gate and c.low_io and c.hard_cap_gb is None and c.ram_floor_gb >= 1.0 and c.disk_floor_gb >= 2.0
    w.ram_gate.setChecked(False)
    w.low_io.setChecked(False)
    w.ram_floor.setValue(3.0)
    w.disk_floor.setValue(20.0)
    w.cap_on.setChecked(True)
    w.cap_gb.setValue(30)
    w.read_resources()
    assert (c.ram_gate, c.low_io, c.ram_floor_gb, c.disk_floor_gb, c.hard_cap_gb) == (False, False, 3.0, 20.0, 30.0)
    w.cap_on.setChecked(False)
    w.read_resources()
    assert c.hard_cap_gb is None
    w.close()


def test_the_hard_limit_cannot_be_set_below_what_the_runs_need(project, monkeypatch):
    monkeypatch.setattr(config.cfg, "default_commit_gb", 18.0)
    monkeypatch.setattr(engine, "DEFAULT_COMMIT_GB", 18.0)
    w, _ = window(project, monkeypatch)
    assert w.cap_gb.minimum() == 18.0
    w.close()


def test_the_readout_shows_memory_disk_and_what_the_training_holds(project, monkeypatch):
    w, _ = window(project, monkeypatch)
    w.res = dict(ram_total=31.9, ram_free=14.6, proc=9.3, disk_free=22.4, disk_total=894.0)
    w.models_gb = 1.02
    w.refresh()
    text = w.res_label.text()
    assert "занято 17,3 из 32 ГБ" in text and "свободно 14,6 ГБ" in text and "обучение держит 9,3 ГБ" in text
    assert "свободно 22 из 894 ГБ" in text and "файлы обучения 1,0 ГБ" in text
    w.close()


# ---------------------------------------------------------------------------------------------------------------- administrator rights
def test_elevation_is_needed_only_without_rights_and_only_once():
    assert L.needs_elevation(False, ["x"]) and not L.needs_elevation(True, ["x"]) and not L.needs_elevation(False, ["x", "--elevated"])


def test_the_elevation_command_runs_the_package_with_the_settings_and_the_mark(monkeypatch):
    monkeypatch.setattr(config, "LOADED", r"D:\some dir\trainlauncher.json")
    exe, params = L.elevation_command(args=["--x"])
    assert Path(exe).name.lower() in ("pythonw.exe", "python.exe")
    assert params == '-m trainlauncher --x --config "D:\\some dir\\trainlauncher.json" --elevated'


@pytest.mark.parametrize("answer, accepted", [(42, True), (33, True), (5, False), (0, False)])
def test_relaunch_reports_whether_windows_accepted_it(answer, accepted):
    calls = []
    assert L.relaunch_as_admin(lambda *a: calls.append(a) or answer) is accepted
    hwnd, verb, exe, params, cwd, show = calls[0]
    assert verb == "runas" and "--elevated" in params and Path(cwd) == Path.cwd() and show == 1
