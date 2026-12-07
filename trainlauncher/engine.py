# -*- coding: utf-8 -*-
"""Engine of the launcher (no window): runs the training runs one after another and controls them. The window is launcher.py.

What it does
  * a queue of runs (Job), never two at once; a run whose done marker exists is skipped;
  * RESUMABLE runs (the trainer started with --resumable, see docs/PROTOCOL.md): SAVE AND STOP asks the trainer to write a checkpoint and exit (code 75);
    started again, the run continues from that iteration, also on another day. The queue can be stopped this way by a button, by a timer, or by the end
    of the daily window (then it waits for the next window and continues by itself);
  * PAUSE suspends the whole process tree without losing anything (the video card idles, the processor is free; the memory stays occupied);
    STOP AFTER THE RUN lets the current run finish; STOP NOW kills the run (a resumable run is continued from its last periodic checkpoint);
  * LOAD: the power limit of the NVIDIA video card (nvidia-smi -pl, needs administrator rights, restored at the end) and the priority of the training
    process (normal / below normal / idle) - both can be changed while it runs;
  * TIMERS: the daily window, a stop timer (at a time: save and stop / after the run / pause / stop now), and "work only while I am away" (pause when
    the keyboard or mouse is used, resume after N minutes without input);
  * MEMORY AND DISK: a run is not started before the memory it needs is free; a running one is saved and stopped when the free memory of the system or the
    free space of the disk of the runs falls below a threshold (and continues by itself when there is enough again); the disk priority of the training is
    low; an optional hard limit of the committed memory of the process (a job object of Windows).
Log: <queue_dir>/control_log.txt; one log per run next to it. The tests check all this on a dummy trainer.
"""
import ctypes
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import psutil

from .config import cfg

HERE = Path(__file__).resolve().parent
RUNS = cfg.runs                                       # <RUNS>/<name>/fold<k>/: checkpoint, progress.json, train_log.txt, the stop flag
QDIR = cfg.queue                                      # logs of the launcher and of the runs, speed measurements
CREATE_NO_WINDOW = 0x08000000
RESUME_EXIT = 75                                      # exit code of a training that stopped on request after writing a checkpoint
MIN_RESUME_H = 0.17                                   # a resumable run is started in a window only if about 10 minutes of it remain
PRIO = {"обычный": psutil.NORMAL_PRIORITY_CLASS, "ниже обычного": psutil.BELOW_NORMAL_PRIORITY_CLASS, "низкий (idle)": psutil.IDLE_PRIORITY_CLASS}
GB = 2 ** 30
DEFAULT_COMMIT_GB = cfg.default_commit_gb             # committed (allocated) memory of a training; a hard limit below it makes the training fail (0 = unknown)
DEFAULT_RAM_GB = cfg.default_ram_gb                   # free memory a training needs to start (0 = do not wait)
_limits_cache = []


def configure():
    """Takes the paths and the memory defaults from the settings again (after config.reload)."""
    global RUNS, QDIR, DEFAULT_COMMIT_GB, DEFAULT_RAM_GB
    RUNS, QDIR = cfg.runs, cfg.queue
    DEFAULT_COMMIT_GB, DEFAULT_RAM_GB = cfg.default_commit_gb, cfg.default_ram_gb


def power_limits(refresh=False):
    """(lowest, highest) power limit of the NVIDIA video card in watts from nvidia-smi, or None when there is no such card or no nvidia-smi."""
    if _limits_cache and not refresh:
        return _limits_cache[0]
    limits = None
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=power.min_limit,power.max_limit", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           creationflags=CREATE_NO_WINDOW, timeout=10)
        lo, hi = (float(x) for x in r.stdout.strip().splitlines()[0].split(","))
        limits = (int(round(lo)), int(round(hi)))
    except Exception:
        limits = None
    _limits_cache[:] = [limits]
    return limits


def watts_of_percent(pct, limits):
    """Power limit in watts for a share of the full power of the card (the card does not go below its lowest limit)."""
    lo, hi = limits
    return int(min(hi, max(lo, round(hi * pct / 100.0))))


def percent_of_watts(w, limits):
    return 100.0 * w / limits[1]


class Job:
    """One run of the training (one fold of one experiment)."""

    def __init__(self, label, cmd, done, log_file, progress_file=None, cwd=HERE, run_dir=None, resumable=False, ram_gb=None, commit_gb=None, result_dir=None):
        self.label, self.cmd, self.done, self.log_file, self.progress_file, self.cwd = label, cmd, done, log_file, progress_file, cwd
        self.run_dir, self.resumable, self.result_dir = run_dir, resumable, result_dir
        self.ram_gb = DEFAULT_RAM_GB if ram_gb is None else ram_gb
        self.commit_gb = DEFAULT_COMMIT_GB if commit_gb is None else commit_gb
        self.error_note = ""
        self.status = "в очереди"

    @property
    def stop_flag(self):
        return None if self.run_dir is None else Path(self.run_dir) / "STOP_REQUESTED"

    def info(self):
        """Content of progress.json of the run (iteration, total, phase, saved), or None."""
        if self.run_dir is None:
            return None
        try:
            return json.loads((Path(self.run_dir) / "progress.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def percent(self):
        d = self.info()
        return None if not d or not d.get("total") else 100.0 * d["iter"] / d["total"]

    def saved_status(self):
        """'приостановлен на N %' when the run has a checkpoint and is not finished, otherwise None."""
        d = self.info()
        if self.resumable and d and d.get("checkpoint") and d.get("phase") in ("train", "eval") and d.get("iter", 0) > 0:
            return f"приостановлен на {self.percent():.0f} %"
        return None

    def initial_status(self):
        return "готово" if self.done() else (self.saved_status() or "в очереди")


def job_for(name, args, fold, resumable=True, ram_gb=None, commit_gb=None):
    """A run of the trainer: result folder `name`, fold, extra arguments; resumable runs can be saved and continued. The command line and the files the
    trainer has to write are in docs/PROTOCOL.md."""
    cmd = [cfg.python, str(cfg.trainer_path), "--fold", str(fold), *args, "--name", name] + (["--resumable"] if resumable else [])
    run_dir = RUNS / name / f"fold{fold}"
    result_dir = cfg.results / name / f"fold{fold}"
    marker = result_dir / cfg.done_marker
    return Job(f"{name}, разбиение {fold}", cmd, marker.exists, QDIR / f"{name}_fold{fold}.log", run_dir / "train_log.txt", cfg.trainer_folder, run_dir,
               resumable, ram_gb, commit_gb, result_dir)


def in_window(now, start, end, need_h):
    """True when `now` is inside the daily window [start, end) (it may cross midnight) and a run of `need_h` hours started now ends inside it."""
    s, e = dt.datetime.combine(now.date(), start), dt.datetime.combine(now.date(), end)
    if e <= s:
        if now >= s:
            e += dt.timedelta(days=1)
        else:
            s -= dt.timedelta(days=1)
    return s <= now and now + dt.timedelta(hours=need_h) <= e


class _LastInput(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


def idle_seconds():
    """Seconds since the last keyboard or mouse input of the user (Windows)."""
    info = _LastInput()
    info.cbSize = ctypes.sizeof(info)
    ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info))
    return ((ctypes.windll.kernel32.GetTickCount() - info.dwTime) & 0xFFFFFFFF) / 1000.0


def is_admin():
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def tree(popen):
    """The process and all its descendants as psutil processes (empty when it has already ended)."""
    try:
        p = psutil.Process(popen.pid)
        return [p] + p.children(recursive=True)
    except psutil.Error:
        return []


class _IoCounters(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount",
                                                  "WriteTransferCount", "OtherTransferCount")]


class _BasicLimit(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong), ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32), ("SchedulingClass", ctypes.c_uint32)]


class _ExtendedLimit(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BasicLimit), ("IoInfo", _IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


def _kernel32():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = ctypes.c_void_p
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    k.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k.OpenProcess.restype = ctypes.c_void_p
    k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    return k


def limit_process_memory(pid, gb):
    """Puts the process into a job object of Windows that limits the COMMITTED memory (private bytes) of every process of the job to `gb`; an allocation
    beyond it fails (MemoryError in Python) instead of eating the memory of the computer. Returns the handle of the job (keep it until the process ends,
    then close_job) or None. Note: the committed memory of a training is larger than the memory it occupies (CUDA reserves address space): several GB
    more than the data it holds (about 9 GB measured on a PyTorch training)."""
    k = _kernel32()
    job = k.CreateJobObjectW(None, None)
    if not job:
        return None
    info = _ExtendedLimit()
    info.BasicLimitInformation.LimitFlags = 0x00000100                       # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.ProcessMemoryLimit = int(gb * GB)
    handle = k.OpenProcess(0x0100 | 0x0001, False, pid)                      # PROCESS_SET_QUOTA | PROCESS_TERMINATE
    ok = bool(handle) and k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) and k.AssignProcessToJobObject(job, handle)
    if handle:
        k.CloseHandle(handle)
    if not ok:
        k.CloseHandle(job)
        return None
    return job


def close_job(job):
    if job:
        _kernel32().CloseHandle(job)


def resources_snapshot(proc=None, disk_path=RUNS):
    """Memory and disk now, in GB: total and free memory of the computer, memory held by the training (working set of its processes), free and total
    space of the disk of the results."""
    vm = psutil.virtual_memory()
    try:
        du = shutil.disk_usage(disk_path)
        disk_free, disk_total = du.free / GB, du.total / GB
    except OSError:
        disk_free = disk_total = float("nan")
    held = 0
    if proc is not None:
        for q in tree(proc):
            try:
                held += q.memory_info().rss
            except psutil.Error:
                pass
    return dict(ram_total=vm.total / GB, ram_free=vm.available / GB, proc=held / GB, disk_free=disk_free, disk_total=disk_total)


def folder_size_gb(path):
    """Size of a folder in GB (the files of the results of the training)."""
    total = 0
    for f in Path(path).rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            pass
    return total / GB


class Controller:
    """Runs the jobs one after another in a worker thread; every setting is a plain attribute that may be changed while it works."""

    def __init__(self, jobs, log=print, limits="auto"):
        self.jobs, self.log_cb = jobs, log
        self.limits = power_limits() if limits == "auto" else limits           # (lowest, highest) power limit in watts, or None without an NVIDIA card
        self.clock = dt.datetime.now
        self.power_w, self.prio = (self.limits[1] if self.limits else 0), "обычный"
        self.window_on, self.win_start, self.win_end, self.fold_hours = False, dt.time(23, 0), dt.time(8, 0), 1.7
        self.stop_on, self.stop_at, self.stop_action = False, None, "save"
        self.idle_on, self.idle_min = False, 5.0
        self.manual_pause = self.stop_after_fold = self.abort = self.halt = False
        self.save_request = None                          # None, "user" (save, then leave the queue) or "window" (save, wait for the next window)
        self.proc, self.current, self.suspended, self.started_at = None, None, False, 0.0
        self.status, self.finished, self.load_dirty = "не запущено", False, True
        self.power_applied, self.power_original, self.user_active, self.thread = False, None, False, None
        # memory and disk
        self.ram_gate, self.ram_floor_gb, self.disk_floor_gb = True, 1.5, 5.0       # wait for the memory a run needs; save and stop below these free amounts
        self.hard_cap_gb, self.low_io, self.disk_path = None, True, RUNS          # hard limit of committed memory per process (None = no limit); low disk priority
        self.retry_delay_s, self.failed_jobs = 10.0, 0                               # pause before the second attempt of a failed run; failed runs in a row
        self.hold_s, self.kill_after_s = 10.0, 90.0                                 # how long a shortage must last; how long to wait for the save before killing
        self.ram_probe = lambda: psutil.virtual_memory().available / GB
        self.disk_probe = self._disk_free_gb
        self._low_since, self._job_handle = None, None

    # ---- helpers
    def log(self, msg):
        line = f"[{self.clock():%Y-%m-%d %H:%M:%S}] {msg}"
        try:
            QDIR.mkdir(parents=True, exist_ok=True)
            with open(QDIR / "control_log.txt", "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass
        self.log_cb(line)

    def start(self):
        self.manual_pause = self.stop_after_fold = self.abort = self.halt = self.finished = False
        self.save_request, self.failed_jobs = None, 0
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def _disk_free_gb(self):
        try:
            return shutil.disk_usage(self.disk_path).free / GB
        except OSError:
            return float("inf")

    def request_save(self, reason="user", note=""):
        """Ask the running training to write a checkpoint and stop. 'user': the queue stops after it; 'window': it waits for the next window;
        'resources': it waits until there is enough memory and disk again."""
        self.save_request = reason
        if reason == "user":
            self.halt = True
        self.log({"user": "запрошено сохранение и остановка", "window": "окно работы закрыто: запрошено сохранение",
                  "resources": f"не хватает ресурсов ({note}): запрошено сохранение, прогон продолжится сам, когда их будет достаточно"}.get(reason, reason))

    # ---- the load
    def _smi(self, *args):
        r = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, creationflags=CREATE_NO_WINDOW)
        return r.returncode == 0, (r.stdout + r.stderr).strip()

    def apply_load(self):
        """Power limit of the card and priority of the running process tree. Returns a message when the limit could not be set."""
        self.load_dirty = False
        msg = ""
        if self.limits and self.power_w and self.power_w != self._current_limit():
            if self.power_original is None:
                ok, out = self._smi("--query-gpu=power.limit", "--format=csv,noheader,nounits")
                self.power_original = float(out.splitlines()[0]) if ok else self.limits[1]
            ok, out = self._smi("-pl", str(int(self.power_w)))
            if ok:
                self.power_applied = True
                self.log(f"лимит мощности видеокарты: {int(self.power_w)} Вт")
            else:
                msg = ("лимит мощности не применен (нужны права администратора): " + out.splitlines()[0][:150]) if out else "лимит мощности не применен"
                self.log(msg)
        if self.proc is not None and self.proc.poll() is None:
            self._tune(self.proc)
        return msg

    def _tune(self, proc):
        """Priority of the processor and of the disk for the training process (and its children)."""
        for p in tree(proc):
            try:
                p.nice(PRIO[self.prio])
            except psutil.Error:
                pass
            try:
                p.ionice(psutil.IOPRIO_VERYLOW if self.low_io else psutil.IOPRIO_NORMAL)
            except (psutil.Error, AttributeError, OSError, ValueError):
                pass

    def _current_limit(self):
        ok, out = self._smi("--query-gpu=power.limit", "--format=csv,noheader,nounits")
        try:
            return float(out.splitlines()[0]) if ok else None
        except ValueError:
            return None

    def restore_power(self):
        if self.power_applied and self.power_original:
            self._smi("-pl", str(int(self.power_original)))
            self.log(f"лимит мощности возвращен: {int(self.power_original)} Вт")
        self.power_applied = False

    # ---- the rules of the timers
    def want_pause(self):
        if self.idle_on:
            idle = idle_seconds()
            if idle < 10:
                self.user_active = True
            elif idle > self.idle_min * 60:
                self.user_active = False
        else:
            self.user_active = False
        return self.manual_pause or self.user_active

    def window_open(self, need_h=0.0):
        return not self.window_on or in_window(self.clock(), self.win_start, self.win_end, need_h)

    def can_start(self, job):
        if self.want_pause():
            self.status = "пауза: " + ("вы за компьютером" if self.user_active and not self.manual_pause else "по кнопке")
            return False
        if not self.window_open(MIN_RESUME_H if job.resumable else self.fold_hours):
            self.status = f"ждет окна работы {self.win_start:%H:%M}–{self.win_end:%H:%M}" + (f" ({job.saved_status()})" if job.saved_status() else "")
            return False
        ram, disk = self.ram_probe(), self.disk_probe()
        if self.ram_gate and job.ram_gb and ram < job.ram_gb:
            self.status = f"ждет свободной памяти: свободно {ram:.1f} ГБ, прогону нужно ≈ {job.ram_gb:g} ГБ" + (f" ({job.saved_status()})" if job.saved_status() else "")
            return False
        if self.disk_floor_gb and disk < self.disk_floor_gb * 1.2:
            self.status = f"мало места на диске: свободно {disk:.1f} ГБ, порог {self.disk_floor_gb:g} ГБ" + (f" ({job.saved_status()})" if job.saved_status() else "")
            return False
        return True

    def _low_resources(self):
        """Text about a shortage of free memory or disk space that has lasted `hold_s` seconds, or None."""
        ram, disk = self.ram_probe(), self.disk_probe()
        text = None
        if self.ram_floor_gb and ram < self.ram_floor_gb:
            text = f"свободно памяти {ram:.1f} ГБ, порог {self.ram_floor_gb:g} ГБ"
        elif self.disk_floor_gb and disk < self.disk_floor_gb:
            text = f"на диске свободно {disk:.1f} ГБ, порог {self.disk_floor_gb:g} ГБ"
        if text is None:
            self._low_since = None
            return None
        self._low_since = self._low_since or time.time()
        return text if time.time() - self._low_since >= self.hold_s else None

    def tick(self):
        """Stop timer; called about once a second."""
        if self.stop_on and self.stop_at and self.clock() >= self.stop_at:
            self.stop_on = False
            self.log(f"сработал таймер остановки: {self.stop_action}")
            if self.stop_action == "save":
                self.request_save("user")
            elif self.stop_action == "fold":
                self.stop_after_fold = True
            elif self.stop_action == "pause":
                self.manual_pause = True
            else:
                self.abort = True

    # ---- the worker
    def _stopping(self):
        return self.abort or self.stop_after_fold or self.halt

    def _work(self):
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)        # keep Windows awake while the queue runs
        try:
            self.log(f"запуск: {len(self.jobs)} прогонов")
            for job in self.jobs:
                if self._stopping():
                    break
                if job.done():
                    job.status = "готово"
                    continue
                result, failures = None, 0
                while not self._stopping():
                    while not self._stopping():
                        self.tick()
                        if self.can_start(job):
                            break
                        time.sleep(2)
                    if self._stopping():
                        break
                    result = self._run_job(job)
                    if result in ("done", "aborted"):
                        break
                    if result == "saved":                           # stopped with a checkpoint: leave (halt) or wait for the next window (loop)
                        continue
                    failures += 1
                    if failures >= 2:
                        break
                    time.sleep(self.retry_delay_s)
                job.status = ({"done": "готово", "failed": "ошибка" + (f": {job.error_note[:70]}" if job.error_note else "")}.get(result) or job.saved_status()
                              or ("прервано" if result == "aborted" else job.status))
                if result == "failed":
                    self.failed_jobs += 1
                    if self.failed_jobs >= 2 and not self._stopping():
                        self.halt = True
                        self.log("два прогона подряд завершились ошибкой: очередь остановлена, чтобы не повторять одно и то же (причина в журнале выше)")
                elif result in ("done", "saved"):
                    self.failed_jobs = 0
                if result == "aborted":
                    job.status = "прервано" + (f", сохранено на {job.percent():.0f} %" if job.saved_status() else "")
            self.log("очередь остановлена" if self._stopping() else "очередь закончена")
        finally:
            self.current, self.proc, self.finished = None, None, True
            self.status = "остановлено"
            self.restore_power()
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

    def _run_job(self, job):
        """Runs `job` until it ends. Returns 'done', 'saved' (stopped with a checkpoint), 'aborted' or 'failed'."""
        QDIR.mkdir(parents=True, exist_ok=True)
        self.current, self.started_at = job, time.time()
        self.save_request = None
        job.status = "идет"
        self.status = f"идет: {job.label}"
        if job.resumable and job.run_dir is not None:
            Path(job.run_dir).mkdir(parents=True, exist_ok=True)
            job.stop_flag.unlink(missing_ok=True)
            if job.saved_status():
                self.log(f"{job.label}: продолжение с сохраненного места ({job.saved_status()})")
        self.apply_load()
        flag_written, flag_at, missing_since, killed = False, 0.0, None, False
        self._low_since = None
        token = uuid.uuid4().hex                                                  # the stop flag of this run carries it (see docs/PROTOCOL.md)
        with open(job.log_file, "a", encoding="utf-8") as lf:
            self.proc = subprocess.Popen(job.cmd, cwd=job.cwd, stdout=lf, stderr=subprocess.STDOUT, creationflags=CREATE_NO_WINDOW | PRIO[self.prio],
                                         env={**os.environ, "PYTHONIOENCODING": "utf-8", "TRAIN_STOP_TOKEN": token, "TRAIN_RUN_DIR": str(job.run_dir or ""),
                                              "TRAIN_RESULT_DIR": str(job.result_dir or "")})
            self.log(f"{job.label}: запущено, процесс {self.proc.pid}")
            self._tune(self.proc)
            cap = self.hard_cap_gb
            if cap and cap < job.commit_gb:
                self.log(f"{job.label}: предел памяти {cap:g} ГБ меньше нужных прогону ≈{job.commit_gb:g} ГБ (видеокарта резервирует память), НЕ применен: с ним обучение упало бы")
                cap = None
            self._job_handle = limit_process_memory(self.proc.pid, cap) if cap else None
            if cap:
                self.log(f"предел памяти процесса {cap:g} ГБ " + ("задан" if self._job_handle else "НЕ задан (не удалось создать задание Windows)"))
            self.suspended = False
            while self.proc.poll() is None:
                self.tick()
                if self.load_dirty:
                    self.apply_load()
                if self.abort:
                    self._kill()
                    break
                if self.save_request is None and job.resumable and not self.window_open():
                    self.request_save("window")
                if self.save_request is None and job.resumable:
                    low = self._low_resources()
                    if low:
                        self.request_save("resources", low)
                if self.save_request and not job.resumable:                     # cannot be saved: let the run end and stop after it
                    self.save_request, self.halt, self.stop_after_fold = None, False, True
                    self.log(f"{job.label}: прогон не умеет сохраняться, очередь остановится после него")
                if self.save_request and not flag_written:
                    if self.suspended:
                        self._suspend(False)
                    job.stop_flag.write_text(token, encoding="utf-8")
                    flag_written, flag_at = True, time.time()
                if flag_written:
                    # the training reads the flag every 10 iterations, but not while it loads the cases (the first minutes) or evaluates at the end;
                    # if the flag disappeared and the process is still alive, it was removed unread (an older training deletes it at its start): write it again
                    if not job.stop_flag.exists():
                        missing_since = missing_since or time.time()
                        if time.time() - missing_since >= 3:
                            job.stop_flag.write_text(token, encoding="utf-8")
                            missing_since = None
                            self.log(f"{job.label}: флаг остановки пропал, записан снова")
                    else:
                        missing_since = None
                    d = job.info() or {}
                    waited = time.time() - flag_at
                    if d.get("phase") == "eval":
                        self.status = f"ждет конца итоговой оценки, потом остановится: {job.label}"
                    elif waited > 180:
                        self.status = f"не останавливается уже {waited / 60:.0f} мин: загрузка снимков или старая версия обучения; можно нажать «Стоп сейчас»: {job.label}"
                    else:
                        self.status = f"сохраняет и останавливается ({waited:.0f} с; сначала дожидается конца загрузки снимков): {job.label}"
                    if self.save_request == "resources" and waited > self.kill_after_s and d.get("phase") != "eval" and self.ram_probe() < self.ram_floor_gb * 0.6:
                        self.log(f"{job.label}: памяти почти не осталось, а обучение не успевает сохраниться: остановлено принудительно, продолжится с последней контрольной точки")
                        self._kill()
                        killed = True
                        break
                else:
                    want = self.want_pause()
                    if want and not self.suspended:
                        self._suspend(True)
                        self.status = "пауза: " + ("вы за компьютером" if self.user_active and not self.manual_pause else "по кнопке")
                    elif not want and self.suspended:
                        self._suspend(False)
                        self.status = f"идет: {job.label}"
                time.sleep(1)
        code = self.proc.poll()
        close_job(self._job_handle)
        self._job_handle = None
        self.log(f"{job.label}: завершено с кодом {code} через {(time.time() - self.started_at) / 60:.1f} мин")
        self.proc = None
        if killed:
            job.status = job.saved_status() or "приостановлен"
            return "saved"
        if self.abort:
            return "aborted"
        if code == RESUME_EXIT:
            job.status = job.saved_status() or "приостановлен"
            self.log(f"{job.label}: {job.status}")
            return "saved"
        if code == 0 and job.done():
            return "done"
        job.error_note = self.failure_note(job)
        self.log(f"{job.label}: ошибка: {job.error_note}")
        return "failed"

    def failure_note(self, job):
        """Why a run failed, from the end of its log: the last line of the error, and a hint when the memory limit of the process is the likely cause."""
        try:
            tail = Path(job.log_file).read_text(encoding="utf-8", errors="replace")[-4000:]
        except OSError:
            return "нет журнала прогона"
        lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
        error = next((ln for ln in reversed(lines) if "Error" in ln or "Exception" in ln or "out of memory" in ln.lower()), lines[-1] if lines else "без сообщения")
        note = error[:200]
        if self.hard_cap_gb and ("out of memory" in tail.lower() or "MemoryError" in tail):
            note += f"  [вероятная причина: жесткий предел памяти процесса {self.hard_cap_gb:g} ГБ; обучению нужно не меньше ≈{job.commit_gb:g} ГБ: уберите предел или поставьте больше]"
        return note

    def _suspend(self, on):
        for p in tree(self.proc):
            try:
                p.suspend() if on else p.resume()
            except psutil.Error:
                pass
        self.suspended = on
        self.log("пауза: процесс приостановлен" if on else "продолжение: процесс запущен снова")

    def _kill(self):
        for p in tree(self.proc):
            try:
                p.kill()
            except psutil.Error:
                pass
        self.log("процесс остановлен принудительно")

    def progress(self):
        """(iteration, total, seconds per iteration) from the training log of the current run, or None."""
        job = self.current
        if job is None or job.progress_file is None or not job.progress_file.exists() or job.progress_file.stat().st_mtime < self.started_at - 5:
            return None
        with open(job.progress_file, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 6000))
            tail = f.read().decode("utf-8", "replace")
        m = re.findall(r"it (\d+)/(\d+) loss [\d.]+ lr [\d.e-]+ ([\d.]+)s/it", tail)
        return (int(m[-1][0]), int(m[-1][1]), float(m[-1][2])) if m else None


def gpu_state():
    """(utilization %, power W, temperature C, memory MB) of the video card, or None."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,temperature.gpu,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, creationflags=CREATE_NO_WINDOW, timeout=10)
        return [float(x) for x in r.stdout.strip().splitlines()[0].split(",")]
    except Exception:
        return None
