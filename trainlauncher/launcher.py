# -*- coding: utf-8 -*-
"""Launcher of a resumable training: choose the experiments, start, pause, save and stop them, set the load of the video card in percent and the timers,
the limits of memory and disk, look at the loss curve. PyQt5, Windows. The engine is `Controller` of engine.py (the queue, the load, the pauses, the saving,
the timers, the resources); the experiments are taken from the catalog (catalog.py), which is re-read when it changes.

    python -m trainlauncher [--config trainlauncher.json]

The launcher asks for administrator rights at its start (the power limit of the video card needs them): Windows shows its question once; if it is
refused, the launcher works without the power limit.
"""
import collections
import ctypes
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

from PyQt5.QtCore import QDateTime, QObject, QPointF, QRectF, Qt, QTime, QTimer, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (QApplication, QCheckBox, QComboBox, QDateTimeEdit, QDoubleSpinBox, QGroupBox, QHBoxLayout, QLabel, QListWidget,
                             QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSlider, QSpinBox, QTableWidget,
                             QTableWidgetItem, QTabWidget, QTimeEdit, QVBoxLayout, QWidget)

from . import catalog, config
from . import engine as RC

CURVES_DIR = RC.QDIR / "curves"
CALIBRATION = RC.QDIR / "load_calibration.json"
STOP_ACTIONS = [("сохранить и остановить", "save"), ("после текущего разбиения", "fold"), ("пауза", "pause"), ("остановить сразу, без сохранения", "now")]


# ---------------------------------------------------------------------------------------------------------------------- administrator rights
def pythonw_exe():
    """The interpreter without a console window next to the current one (the launcher is a window, not a console program)."""
    exe = Path(sys.executable)
    cand = exe.with_name("pythonw.exe")
    return str(cand) if exe.name.lower() == "python.exe" and cand.exists() else str(exe)


def elevation_command(args=None):
    """(program, parameters) for ShellExecute 'runas': this launcher again (python -m trainlauncher) with the same arguments, the settings file that is in
    use and the mark --elevated (so that a system without the question of Windows, where the new process stays without rights, does not start itself
    over and over)."""
    rest = list(sys.argv[1:] if args is None else args)
    if "--config" not in rest and config.LOADED:
        rest += ["--config", config.LOADED]
    return pythonw_exe(), subprocess.list2cmdline(["-m", "trainlauncher"] + rest + ["--elevated"])


def needs_elevation(admin, argv=None):
    return not admin and "--elevated" not in (sys.argv if argv is None else argv)


def relaunch_as_admin(shell_execute=None):
    """Starts the launcher again with administrator rights. True when Windows accepted it (the user answered yes); False when it was refused."""
    exe, params = elevation_command()
    call = shell_execute or ctypes.windll.shell32.ShellExecuteW
    return int(call(None, "runas", exe, params, os.getcwd(), 1)) > 32


# ---------------------------------------------------------------------------------------------------------------------- linked values
class Load(QObject):
    """The load of the video card: percent, watts and the energy are linked (a change of one recalculates the others). `limits` are the lowest and the
    highest power limit of the card in watts (None without an NVIDIA card: then the values stay at 100 % and 0 W)."""
    percentChanged = pyqtSignal(int)
    wattsChanged = pyqtSignal(int)
    kwhChanged = pyqtSignal(float)

    def __init__(self, limits=None, percent=100):
        super().__init__()
        self.limits, self.percent = limits, percent

    @property
    def min_percent(self):
        """The smallest percent the card accepts: the lowest limit rounded up."""
        return int(RC.percent_of_watts(self.limits[0], self.limits) + 0.999) if self.limits else 100

    @property
    def watts(self):
        return RC.watts_of_percent(self.percent, self.limits) if self.limits else 0

    @pyqtSlot(int)
    def setPercent(self, value):
        self.percent = max(self.min_percent, min(100, int(value)))
        self.percentChanged.emit(self.percent)
        self.wattsChanged.emit(self.watts)
        self.kwhChanged.emit(self.watts / 1000.0)

    @pyqtSlot(int)
    def setWatts(self, value):
        if self.limits:
            self.setPercent(round(RC.percent_of_watts(value, self.limits)))


def load_calibration(path=CALIBRATION):
    try:
        return {int(k): float(v) for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items()}
    except (OSError, ValueError):
        return {}


def save_calibration(cal, path=CALIBRATION):
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({str(k): v for k, v in sorted(cal.items())}), encoding="utf-8")
    except OSError:
        pass


def speed_note(cal, watts, full=None):
    """Text about the speed at a power limit from the measurements (seconds per iteration), compared with the full power when both are known."""
    if watts in cal:
        s = f"по замерам {cal[watts]:.2f} с на итерацию".replace(".", ",")
        base = cal.get(full) if full else None
        if base and watts != full:
            s += f", это {100 * (cal[watts] / base - 1):+.0f} % ко времени при полной мощности"
        return s
    return "замеров при этой мощности еще нет: появятся после первого прогона"


# ---------------------------------------------------------------------------------------------------------------------- the curve and its autosave
RE_ITER = re.compile(r"it (\d+)/(\d+) loss ([\d.]+) lr")


def nice_ticks(lo, hi, n=6):
    """Round tick values between lo and hi (about n of them): steps of 1, 2, 2.5 or 5 times a power of ten."""
    span = max(hi - lo, 1e-12)
    raw = span / max(n - 1, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    first = math.ceil(lo / step - 1e-9) * step
    return [first + k * step for k in range(int((hi - first) / step + 1e-9) + 1)]


def read_train_log(path):
    """[(iteration, loss), ...] and the planned number of iterations from the training log of a run."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [], 0
    found = RE_ITER.findall(text)
    pts = {int(a): float(c) for a, _, c in found}              # a resumed run writes the iterations after the checkpoint again: the last value wins
    return sorted(pts.items()), (int(found[-1][1]) if found else 0)


class CurveWidget(QWidget):
    """The loss against the iteration. The picture is saved to a file by a timer when it has changed since the last save."""
    saved = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(520, 300)
        self.points, self.total, self.title = [], 0, "нет данных"
        self.changed, self.folder, self.stem = False, CURVES_DIR, "curve"
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.save)

    def setData(self, points, total, title, stem):
        if points != self.points or total != self.total or title != self.title:
            self.points, self.total, self.title, self.stem = list(points), total, title, stem
            self.changed = True
            self.update()

    def startAutosave(self, seconds):
        self.timer.start(int(seconds * 1000))

    def save(self):
        if not self.changed or not self.points:
            return False
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{self.stem}.png"
        if not self.grab().save(str(path)):
            return False
        self.changed = False
        self.saved.emit(str(path))
        return True

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), Qt.white)
        left, right, top, bottom = 56, 16, 34, 40
        plot = QRectF(left, top, self.width() - left - right, self.height() - top - bottom)
        p.setPen(QColor("#1F3A5F"))
        p.setFont(QFont("Arial", 10))
        p.drawText(QRectF(0, 4, self.width(), 24), Qt.AlignCenter, self.title)
        p.drawRect(plot)
        if not self.points:
            p.drawText(plot, Qt.AlignCenter, "нет данных")
            return
        xs, ys = [a for a, _ in self.points], [b for _, b in self.points]
        xmax = max(self.total, max(xs))
        ymin, ymax = min(ys), max(ys)
        if ymax - ymin < 1e-9:
            ymax = ymin + 1.0
        pad = (ymax - ymin) * 0.08
        ymin, ymax = ymin - pad, ymax + pad

        def pos(x, y):
            return QPointF(plot.left() + plot.width() * x / xmax, plot.bottom() - plot.height() * (y - ymin) / (ymax - ymin))

        for v in nice_ticks(ymin, ymax):
            y = pos(0, v).y()
            p.setPen(QPen(QColor("#cccccc"), 1))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(QColor("#1F3A5F"))
            p.drawText(QRectF(0, y - 10, left - 6, 20), Qt.AlignRight | Qt.AlignVCenter, f"{v:.2f}".replace(".", ","))
        p.setPen(QColor("#1F3A5F"))
        for v in nice_ticks(0, xmax):
            x = pos(v, ymin).x()
            p.drawText(QRectF(x - 30, plot.bottom() + 4, 60, 20), Qt.AlignCenter, f"{v:.0f}")
        p.drawText(QRectF(plot.left(), self.height() - 20, plot.width(), 18), Qt.AlignCenter, "итерация")
        p.setPen(QPen(QColor("#0A89CE"), 2))
        p.drawPolyline(QPolygonF([pos(x, y) for x, y in self.points]))


# ---------------------------------------------------------------------------------------------------------------------- the window
class Launcher(QMainWindow):
    def __init__(self, catalog_path=None, limits="auto"):
        super().__init__()
        self.setWindowTitle("Управление обучением")
        self.resize(940, 900)
        self.limits = RC.power_limits() if limits == "auto" else limits
        self.ctl = RC.Controller([], limits=self.limits)
        self.lines = collections.deque()
        self.ctl.log_cb = self.lines.append
        self.catalog_path = Path(catalog_path or catalog.default_catalog_path())
        self.load = Load(self.limits)
        self.cal_path = RC.QDIR / "load_calibration.json"
        self.cal = load_calibration(self.cal_path)
        self.experiments, self.deferred, self.catalog_mtime = [], [], 0.0
        tabs = QTabWidget()
        tabs.addTab(self.build_run_tab(), "Запуск")
        tabs.addTab(self.build_curve_tab(), "Кривая обучения")
        self.setCentralWidget(tabs)
        self.statusBar().showMessage("Права администратора: " + ("есть" if RC.is_admin() else "нет, лимит мощности не сработает (приоритет процесса работает)"))
        self.gpu, self.res, self.models_gb = None, None, None
        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self.refresh)
        self.poll_timer.start(1000)
        self.gpu_timer = QTimer(self)
        self.gpu_timer.timeout.connect(self.poll_gpu)
        self.gpu_timer.start(5000)
        self.reload_catalog(announce=False)
        self.curve_sources_cache = self.curve_sources()
        self.curve.startAutosave(60)

    # ---- tab 1
    def build_run_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)

        box = QGroupBox("Эксперименты по важности (отметьте, что запускать)")
        v = QVBoxLayout(box)
        self.exp_list = QListWidget()
        self.exp_list.setMinimumHeight(150)
        self.exp_list.setMaximumHeight(200)
        self.exp_list.itemChanged.connect(lambda *_: self.preview())
        self.exp_list.currentItemChanged.connect(lambda *_: self.show_description())
        v.addWidget(self.exp_list)
        self.exp_desc = QLabel("")
        self.exp_desc.setWordWrap(True)
        self.exp_desc.setStyleSheet("color: #444;")
        v.addWidget(self.exp_desc)
        row = QHBoxLayout()
        self.b_sync = QPushButton("Обновить каталог")
        self.b_sync.clicked.connect(lambda: self.reload_catalog(announce=True))
        self.catalog_label = QLabel("")
        self.queue_label = QLabel("")
        self.queue_label.setStyleSheet("font-weight: bold;")
        row.addWidget(self.b_sync)
        row.addWidget(self.catalog_label)
        row.addStretch(1)
        row.addWidget(self.queue_label)
        v.addLayout(row)
        lay.addWidget(box)

        self.jobs_table = QTableWidget(0, 3)
        self.jobs_table.setHorizontalHeaderLabels(["Прогон", "Состояние", "Выполнено"])
        self.jobs_table.horizontalHeader().setStretchLastSection(True)
        self.jobs_table.setColumnWidth(0, 480)
        self.jobs_table.setColumnWidth(1, 250)
        self.jobs_table.setMaximumHeight(130)
        self.jobs_table.setEditTriggers(QTableWidget.NoEditTriggers)
        lay.addWidget(self.jobs_table)

        # load (linked values)
        box = QGroupBox("Нагрузка видеокарты")
        v = QVBoxLayout(box)
        row = QHBoxLayout()
        for pct in (100, 75, 50):
            btn = QPushButton(f"{pct} %")
            btn.clicked.connect(lambda _, x=pct: self.slider.setValue(x))
            row.addWidget(btn)
        row.addSpacing(20)
        row.addWidget(QLabel("Приоритет процесса"))
        self.prio = QComboBox()
        self.prio.addItems(list(RC.PRIO))
        row.addWidget(self.prio)
        apply_btn = QPushButton("Применить")
        apply_btn.clicked.connect(self.apply_load)
        row.addWidget(apply_btn)
        row.addStretch(1)
        v.addLayout(row)
        row = QHBoxLayout()
        self.load_label = QLabel()
        self.load_label.setMinimumWidth(250)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(self.load.min_percent, 100)
        self.slider.setEnabled(bool(self.limits))
        self.slider.valueChanged.connect(self.load.setPercent)
        row.addWidget(self.load_label)
        row.addWidget(self.slider, 1)
        v.addLayout(row)
        self.load_note = QLabel()
        self.load_note.setWordWrap(True)
        self.load_note.setStyleSheet("color: #444;")
        v.addWidget(self.load_note)
        self.load.percentChanged.connect(lambda _: self.show_load())
        self.slider.setValue(100)
        self.show_load()
        lay.addWidget(box)

        # memory and disk
        box = QGroupBox("Память и диск")
        v = QVBoxLayout(box)
        self.res_label = QLabel("Память и диск: нет данных")
        self.res_label.setWordWrap(True)
        v.addWidget(self.res_label)
        row = QHBoxLayout()
        self.ram_gate = QCheckBox("Не запускать прогон, пока свободно меньше памяти, чем ему нужно" + (f" (≈ {RC.DEFAULT_RAM_GB:g} ГБ)" if RC.DEFAULT_RAM_GB else " (объем задает настройка default_ram_gb)"))
        self.ram_gate.setChecked(True)
        self.low_io = QCheckBox("Низкий приоритет диска для обучения")
        self.low_io.setChecked(True)
        row.addWidget(self.ram_gate)
        row.addWidget(self.low_io)
        row.addStretch(1)
        v.addLayout(row)
        row = QHBoxLayout()
        self.ram_floor, self.disk_floor = QDoubleSpinBox(), QDoubleSpinBox()
        for box_, lo, hi, step, val in ((self.ram_floor, 0.5, 16.0, 0.5, 1.5), (self.disk_floor, 1.0, 500.0, 1.0, 5.0)):
            box_.setRange(lo, hi)
            box_.setSingleStep(step)
            box_.setValue(val)
            box_.setSuffix(" ГБ")
            box_.setDecimals(1)
        row.addWidget(QLabel("Сохранять и останавливать, если свободно памяти меньше"))
        row.addWidget(self.ram_floor)
        row.addWidget(QLabel("или места на диске меньше"))
        row.addWidget(self.disk_floor)
        row.addStretch(1)
        v.addLayout(row)
        row = QHBoxLayout()
        self.cap_on = QCheckBox("Жесткий предел памяти процесса")
        self.cap_gb = QDoubleSpinBox()
        self.cap_gb.setRange(max(RC.DEFAULT_COMMIT_GB, 1.0), 1024.0)               # less than the training needs makes it fail
        self.cap_gb.setValue(24.0)
        self.cap_gb.setSuffix(" ГБ")
        self.cap_gb.setDecimals(0)
        b_res = QPushButton("Применить")
        b_res.clicked.connect(self.read_resources)
        cap_note = QLabel("по выделенной памяти (у обучения на видеокарте она больше занятой: CUDA резервирует адреса)"
                          + (f", поэтому меньше {RC.DEFAULT_COMMIT_GB:g} ГБ поставить нельзя: обучение упадет с ошибкой памяти видеокарты" if RC.DEFAULT_COMMIT_GB else "; слишком малый предел ломает обучение")
                          + "; действует с запуска прогона")
        cap_note.setStyleSheet("color: #444;")
        cap_note.setWordWrap(True)
        for x in (self.cap_on, self.cap_gb, b_res):
            row.addWidget(x)
        v.addLayout(row)
        v.addWidget(cap_note)
        lay.addWidget(box)

        # timers
        box = QGroupBox("Таймеры")
        v = QVBoxLayout(box)
        row = QHBoxLayout()
        self.win_on = QCheckBox("Работать только в окне с")
        self.win_start, self.win_end = QTimeEdit(QTime(23, 0)), QTimeEdit(QTime(8, 0))
        self.win_note = QLabel("в конце окна прогон сохраняется, в следующем окне продолжается сам")
        self.win_note.setStyleSheet("color: #444;")
        for x in (self.win_on, self.win_start, QLabel("по"), self.win_end, self.win_note):
            row.addWidget(x)
        row.addStretch(1)
        v.addLayout(row)
        row = QHBoxLayout()
        self.stop_on = QCheckBox("Остановить в")
        self.stop_at = QDateTimeEdit(QDateTime.currentDateTime().addSecs(2 * 3600))
        self.stop_at.setDisplayFormat("dd.MM HH:mm")
        self.stop_act = QComboBox()
        self.stop_act.addItems([t for t, _ in STOP_ACTIONS])
        for x in (self.stop_on, self.stop_at, QLabel("действие"), self.stop_act):
            row.addWidget(x)
        row.addStretch(1)
        v.addLayout(row)
        row = QHBoxLayout()
        self.idle_on = QCheckBox("Работать, только пока я не за компьютером; продолжать после")
        self.idle_min = QSpinBox()
        self.idle_min.setRange(1, 240)
        self.idle_min.setValue(5)
        self.idle_min.setSuffix(" мин без клавиатуры и мыши")
        row.addWidget(self.idle_on)
        row.addWidget(self.idle_min)
        row.addStretch(1)
        v.addLayout(row)
        lay.addWidget(box)

        # buttons and state
        row = QHBoxLayout()
        self.b_start, self.b_pause = QPushButton("Старт"), QPushButton("Пауза")
        self.b_save = QPushButton("Сохранить и остановить")
        self.b_fold, self.b_now = QPushButton("Стоп после разбиения"), QPushButton("Стоп сейчас")
        self.b_start.clicked.connect(self.on_start)
        self.b_pause.clicked.connect(self.on_pause)
        self.b_save.clicked.connect(self.on_save)
        self.b_fold.clicked.connect(self.on_fold)
        self.b_now.clicked.connect(self.on_now)
        for x in (self.b_start, self.b_pause, self.b_save, self.b_fold, self.b_now):
            row.addWidget(x)
        lay.addLayout(row)
        self.state = QLabel("не запущено")
        self.state.setStyleSheet("font-weight: bold; font-size: 14px; padding: 4px;")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.prog = QLabel("")
        self.gpu_label = QLabel("Видеокарта: нет данных")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        for x in (self.state, self.bar, self.prog, self.gpu_label, self.log):
            lay.addWidget(x)
        return w

    # ---- the catalog
    def checked_ids(self):
        items = [self.exp_list.item(i) for i in range(self.exp_list.count())]
        return [it.data(Qt.UserRole) for it in items if (it.flags() & Qt.ItemIsUserCheckable) and it.checkState() == Qt.Checked]

    def reload_catalog(self, announce=False):
        """Reads experiments.json; the checks of the list are kept. A running queue is not changed."""
        try:
            self.catalog_mtime = self.catalog_path.stat().st_mtime
        except OSError:
            self.catalog_mtime = 0.0
        keep = set(self.checked_ids())
        current = self.exp_list.currentItem().data(Qt.UserRole) if self.exp_list.currentItem() else None
        self.experiments = catalog.load(self.catalog_path)
        self.exp_list.blockSignals(True)
        self.exp_list.clear()
        for e in self.experiments:
            item = QListWidgetItem()
            item.setData(Qt.UserRole, e.id)
            if e.error:
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                item.setForeground(QColor("#b00020"))
            else:
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if e.id in keep else Qt.Unchecked)
            self.exp_list.addItem(item)
            if e.id == current:
                self.exp_list.setCurrentItem(item)
        self.deferred = catalog.load_deferred(self.catalog_path)
        if self.deferred:
            sep = QListWidgetItem("Ждут результатов других экспериментов (не запускаются, параметры станут известны после результатов):")
            sep.setFlags(Qt.NoItemFlags)
            sep.setForeground(QColor("#777777"))
            self.exp_list.addItem(sep)
            for d in self.deferred:
                item = QListWidgetItem(d.short() if not d.error else f"{d.title}: ошибка в каталоге")
                item.setData(Qt.UserRole, d.id)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                item.setForeground(QColor("#b00020" if d.error else "#777777"))
                self.exp_list.addItem(item)
                if d.id == current:
                    self.exp_list.setCurrentItem(item)
        self.exp_list.blockSignals(False)
        self.label_experiments()
        self.catalog_label.setText(f"каталог: {len(self.experiments)} экспериментов, обновлен {dt.datetime.now():%H:%M:%S}")
        if announce:
            self.lines.append(f"[{dt.datetime.now():%H:%M:%S}] каталог обновлен: {len(self.experiments)} экспериментов")
        self.show_description()
        self.preview()

    def label_experiments(self):
        for i, e in enumerate(self.experiments):
            item = self.exp_list.item(i)
            if e.error:
                item.setText(f"{e.title}: ошибка в каталоге")
                continue
            done, saved, total = e.counts()
            parts = [f"готово {done} из {total}"] + ([f"приостановлено {saved}"] if saved else [])
            left = e.hours_left()
            item.setText((f"{e.rank}. " if e.rank else "") + f"{e.title}   [{', '.join(parts)}]" + (f"   осталось ≈ {left:.1f} ч".replace(".", ",") if left > 0 else ""))

    def show_description(self):
        item = self.exp_list.currentItem()
        key = item.data(Qt.UserRole) if item else None
        e = next((x for x in self.experiments if x.id == key), None)
        d = next((x for x in self.deferred if x.id == key), None)
        if e is not None and e.error or d is not None and d.error:
            self.exp_desc.setText("Ошибка в каталоге: " + (e or d).error)
        elif e is not None:
            text = e.description + (f" Сравнивается с: {e.baseline}." if e.baseline else "") + (f" [{e.status}]" if e.status else "")
            self.exp_desc.setText(text)
        elif d is not None:
            self.exp_desc.setText(f"{d.description} Ждет: {', '.join(d.waits_for)}. Что подставить: {d.fill_in} [не запускается]")
        else:
            self.exp_desc.setText("")

    def queue_jobs(self):
        ids = self.checked_ids()
        jobs = []
        for e in self.experiments:
            if e.id in ids and not e.error:
                jobs += e.jobs()
        return jobs

    def preview(self):
        if self.ctl.running():
            return
        self.ctl.jobs = self.queue_jobs()
        for j in self.ctl.jobs:
            j.status = j.initial_status()
        self.fill_jobs()
        n = sum(1 for j in self.ctl.jobs if not j.done())
        ids = self.checked_ids()
        hours = sum(e.hours_left() for e in self.experiments if e.id in ids and not e.error)
        self.queue_label.setText(f"в очереди {n} прогонов, ≈ {hours:.1f} ч".replace(".", ",") if n else "в очереди ничего нет")

    # ---- the load
    def show_load(self):
        if not self.limits:
            self.load_label.setText("Лимит мощности недоступен")
            self.load_note.setText("Не найдена видеокарта NVIDIA или программа nvidia-smi: нагрузку видеокарты можно только ограничить приоритетом процесса.")
            return
        w = self.load.watts
        self.load_label.setText(f"Нагрузка {self.load.percent} % = {w} Вт")
        cal = speed_note(self.cal, w, self.limits[1])
        kwh = f"{w / 1000:.2f}".replace(".", ",")
        self.load_note.setText(f"Расход видеокарты не выше {w} Вт: до {kwh} кВт·ч за час работы (процессор и остальной компьютер не считаются). {cal[0].upper() + cal[1:]}.")

    def apply_load(self):
        self.ctl.power_w = self.load.watts
        self.ctl.prio = self.prio.currentText()
        if self.ctl.running():
            self.ctl.load_dirty = True
            return
        msg = self.ctl.apply_load()
        if msg:
            QMessageBox.warning(self, "Лимит мощности", msg + "\n\nЗапустите лаунчер от администратора. Приоритет процесса применится при старте.")

    # ---- the buttons
    def read_timers(self):
        c = self.ctl
        c.window_on = self.win_on.isChecked()
        c.win_start, c.win_end = (dt.time(t.hour(), t.minute()) for t in (self.win_start.time(), self.win_end.time()))
        c.idle_on, c.idle_min = self.idle_on.isChecked(), float(self.idle_min.value())
        c.stop_action = dict(STOP_ACTIONS)[self.stop_act.currentText()]
        if self.stop_on.isChecked() and not c.stop_on:
            c.stop_at = self.stop_at.dateTime().toPyDateTime()
            c.stop_on = True
            c.log(f"таймер остановки: {c.stop_at:%d.%m %H:%M}, действие «{self.stop_act.currentText()}»")
        elif not self.stop_on.isChecked():
            c.stop_on = False

    def read_resources(self):
        c = self.ctl
        c.ram_gate, c.low_io = self.ram_gate.isChecked(), self.low_io.isChecked()
        c.ram_floor_gb, c.disk_floor_gb = self.ram_floor.value(), self.disk_floor.value()
        c.hard_cap_gb = self.cap_gb.value() if self.cap_on.isChecked() else None
        if c.running():
            c.load_dirty = True                                                    # the disk priority is applied to the running process at once

    def on_start(self):
        self.read_timers()
        self.read_resources()
        if self.ctl.running():
            self.apply_load()
            return
        jobs = self.queue_jobs()
        if not any(not j.done() for j in jobs):
            QMessageBox.information(self, "Запуск", "Отметьте в списке эксперименты, которые нужно запустить (все отмеченные уже выполнены или ничего не отмечено).")
            return
        self.ctl.jobs = jobs
        for j in jobs:
            j.status = j.initial_status()
        self.fill_jobs()
        self.apply_load()
        self.ctl.start()

    def on_pause(self):
        self.ctl.manual_pause = not self.ctl.manual_pause

    def on_save(self):
        if self.ctl.running():
            self.ctl.request_save("user")

    def on_fold(self):
        self.ctl.stop_after_fold = True
        self.ctl.log("после текущего разбиения очередь остановится")

    def on_now(self):
        if self.ctl.running() and QMessageBox.question(self, "Стоп сейчас", "Прогон будет остановлен без сохранения: продолжение начнется с последней автоматической точки "
                                                       "(не больше нескольких минут работы будет потеряно). Остановить?") == QMessageBox.Yes:
            self.ctl.abort = True

    def fill_jobs(self):
        self.jobs_table.setRowCount(len(self.ctl.jobs))
        for i, j in enumerate(self.ctl.jobs):
            self.jobs_table.setItem(i, 0, QTableWidgetItem(j.label))
            self.jobs_table.setItem(i, 1, QTableWidgetItem(j.status))
            self.jobs_table.setItem(i, 2, QTableWidgetItem(self.percent_text(j)))

    @staticmethod
    def percent_text(job):
        if job.done():
            return "100 %"
        p = job.percent()
        return "" if p is None else f"{p:.0f} %"

    def poll_gpu(self):
        self.gpu = RC.gpu_state()
        self._res_ticks = getattr(self, "_res_ticks", 0) + 1
        try:
            self.res = RC.resources_snapshot(self.ctl.proc, RC.RUNS)
            if self._res_ticks % 12 == 1:                                          # the size of the folder of the results once a minute
                self.models_gb = RC.folder_size_gb(RC.RUNS)
        except Exception:
            pass

    def refresh(self):
        c = self.ctl
        try:
            if self.catalog_path.stat().st_mtime != self.catalog_mtime:
                self.reload_catalog(announce=True)
        except OSError:
            pass
        for i, j in enumerate(c.jobs):
            for col, text in ((1, j.status), (2, self.percent_text(j))):
                item = self.jobs_table.item(i, col)
                if item is not None and item.text() != text:
                    item.setText(text)
        self.state.setText(c.status)
        color = "#b36b00" if c.status.startswith(("пауза", "ждет", "сохраняет")) else "#1a7f37" if c.status.startswith("идет") else "#555555"
        self.state.setStyleSheet(f"font-weight: bold; font-size: 14px; padding: 4px; color: {color};")
        self.b_pause.setText("Продолжить" if c.manual_pause else "Пауза")
        p = c.progress()
        if p and c.proc is not None:
            it, total, spi = p
            self.bar.setValue(int(1000 * it / total))
            self.prog.setText(f"итерация {it} из {total}, {spi:.2f} с на итерацию, до конца обучения ≈ {(total - it) * spi / 60:.0f} мин")
            if not c.suspended and c.save_request is None and c.power_w and 0.05 < spi < 5:
                if self.cal.get(c.power_w) != spi:
                    self.cal[c.power_w] = spi                              # measurements of the speed at this power limit, kept for the next runs
                    save_calibration(self.cal, self.cal_path)
                    self.show_load()
        else:
            self.bar.setValue(0)
            self.prog.setText("")
        g = self.gpu
        self.gpu_label.setText(f"Видеокарта: загрузка {g[0]:.0f} %, сейчас потребляет {g[1]:.0f} Вт, {g[2]:.0f} °C, память {g[3]:.0f} МБ" if g else "Видеокарта: нет данных")
        r = self.res
        if r:
            def n(x, nd=1):
                return f"{x:.{nd}f}".replace(".", ",")
            disk = f"Диск {RC.RUNS.drive} свободно {n(r['disk_free'], 0)} из {n(r['disk_total'], 0)} ГБ" + (f"; файлы обучения {n(self.models_gb)} ГБ" if self.models_gb is not None else "")
            self.res_label.setText(f"Память: занято {n(r['ram_total'] - r['ram_free'])} из {n(r['ram_total'], 0)} ГБ, свободно {n(r['ram_free'])} ГБ; обучение держит {n(r['proc'])} ГБ. {disk}.")
        while self.lines:
            self.log.appendPlainText(self.lines.popleft())
        self._curve_scan = getattr(self, "_curve_scan", 0) + 1
        if c.finished and not getattr(self, "_was_finished", False):
            self.label_experiments()
            self._curve_scan = 1
        self._was_finished = c.finished
        if self._curve_scan % 60 == 1:
            self.curve_sources_cache = self.curve_sources()
        self.update_curve()

    # ---- tab 2
    def build_curve_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        self.curve_src = QComboBox()
        self.curve_src.setMinimumWidth(320)
        self.curve_src.activated.connect(lambda _: self.update_curve(force=True))
        self.curve_label = QLabel("")
        row.addWidget(QLabel("Что показать"))
        row.addWidget(self.curve_src)
        row.addWidget(self.curve_label, 1)
        lay.addLayout(row)
        self.curve = CurveWidget()
        self.curve.saved.connect(lambda p: self.curve_label.setText(f"{dt.datetime.now():%H:%M:%S}  сохранено: {Path(p).name}"))
        lay.addWidget(self.curve, 1)
        self.curve_sources_cache = [("Текущий прогон", None)]
        return w

    def curve_sources(self):
        """The curve of the current run and the training logs of the runs that are on the disk: [(title, path or None)]."""
        src = [("Текущий прогон", None)]
        for log in sorted(Path(RC.RUNS).glob("*/fold*/train_log.txt")):
            src.append((f"{log.parent.parent.name}, разбиение {log.parent.name[4:]}", log))
        return src

    def update_curve(self, force=False):
        names = [t for t, _ in self.curve_sources_cache]
        if self.curve_src.count() != len(names):
            current = self.curve_src.currentText()
            self.curve_src.clear()
            self.curve_src.addItems(names)
            if current in names:
                self.curve_src.setCurrentText(current)
        sel = self.curve_src.currentIndex()
        title, key = self.curve_sources_cache[max(sel, 0)]
        if key is None:
            job = self.ctl.current
            if job is not None and job.progress_file is not None:
                pts, total = read_train_log(job.progress_file)
                self.curve.setData(pts, total, f"Потеря: {job.label}", re.sub(r"[^\w-]+", "_", job.label))
            else:
                self.curve.setData([], 0, "нет идущего прогона", "curve")
        else:
            pts, total = read_train_log(key)
            self.curve.setData(pts, total, f"Потеря: {title}", re.sub(r"[^\w-]+", "_", title))
        if force:
            self.curve.save()

    def closeEvent(self, event):
        if self.ctl.running():
            box = QMessageBox(self)
            box.setWindowTitle("Закрыть")
            box.setText("Идет обучение.")
            b_save = box.addButton("Сохранить и закрыть", QMessageBox.AcceptRole)
            b_kill = box.addButton("Закрыть без сохранения", QMessageBox.DestructiveRole)
            box.addButton("Отмена", QMessageBox.RejectRole)
            box.exec()
            clicked = box.clickedButton()
            if clicked is b_save:
                self.ctl.request_save("user")
                t0 = dt.datetime.now()
                while self.ctl.thread and self.ctl.thread.is_alive() and (dt.datetime.now() - t0).total_seconds() < 180:
                    QApplication.processEvents()
                    self.ctl.thread.join(timeout=0.2)
                if self.ctl.running():
                    self.ctl.abort = True                                  # did not manage in 3 minutes (a final evaluation): the last periodic checkpoint stays
                    self.ctl.thread.join(timeout=20)
            elif clicked is b_kill:
                self.ctl.abort = True
                if self.ctl.thread:
                    self.ctl.thread.join(timeout=20)
            else:
                event.ignore()
                return
        self.ctl.restore_power()
        event.accept()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--config" in argv:                                                          # the settings file: also passed on to the window with administrator rights
        i = argv.index("--config")
        config.reload(argv[i + 1])
        RC.configure()
        del argv[i:i + 2]
    asked_in_vain = False
    if needs_elevation(RC.is_admin(), argv):
        if relaunch_as_admin():
            sys.exit(0)                                                              # the new window with administrator rights replaces this one
        asked_in_vain = True
    app = QApplication([sys.argv[0]] + [a for a in argv if a != "--elevated"])
    win = Launcher()
    if asked_in_vain:
        win.statusBar().showMessage("Права администратора не получены: лимит мощности видеокарты не сработает (остальное работает)")
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
