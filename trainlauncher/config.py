# -*- coding: utf-8 -*-
"""Paths and defaults of the launcher.

The settings are read from a JSON file: the path in the environment variable TRAINLAUNCHER_CONFIG, otherwise `trainlauncher.json` in the current folder,
otherwise the defaults below are used. Every key of the file is optional. Relative paths are relative to the folder of the file.

    {
      "python": "python",                      # interpreter that runs the trainer (default: the one that runs the launcher)
      "trainer": "train.py",                   # script of the trainer, see docs/PROTOCOL.md for what it has to do
      "trainer_cwd": ".",                      # working folder of the trainer
      "runs_dir": "runs",                      # checkpoints, progress.json, train_log.txt and the stop flag: <runs_dir>/<name>/fold<k>/
      "results_dir": "results",                # <results_dir>/<name>/fold<k>/<done_marker> exists when a run has finished
      "done_marker": "results.txt",
      "queue_dir": "launcher_logs",            # logs of the launcher and of the runs, speed measurements, pictures of the curves
      "catalog": "experiments.json",
      "macros": {"$FULL": ["--iters", "10000"]},   # an argument "$FULL" in the catalog is replaced by these arguments
      "n_folds": 5,                            # folds in a catalog entry are numbers 0 .. n_folds - 1
      "default_ram_gb": 0,                     # free memory a run needs before it starts (0 = do not wait)
      "default_commit_gb": 0,                  # smallest hard memory limit that is allowed (0 = any); a CUDA training needs about 9 GB more than it holds
      "sec_per_it": 0.1, "overhead_min": 5,    # only for the estimate of the time left: seconds per iteration, minutes of evaluation and loading per run
      "default_iters": 1000
    }
"""
import json
import os
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path

ENV = "TRAINLAUNCHER_CONFIG"
LOADED = None                                         # the settings file that was read (None: the defaults are in use)
FILE_NAME = "trainlauncher.json"


@dataclass
class Config:
    python: str = sys.executable
    trainer: str = "train.py"
    trainer_cwd: str = "."
    runs_dir: str = "runs"
    results_dir: str = "results"
    done_marker: str = "results.txt"
    queue_dir: str = "launcher_logs"
    catalog: str = "experiments.json"
    macros: dict = field(default_factory=lambda: {"$FULL": ["--iters", "10000"]})
    n_folds: int = 5
    default_ram_gb: float = 0.0
    default_commit_gb: float = 0.0
    sec_per_it: float = 0.1
    overhead_min: float = 5.0
    default_iters: int = 1000
    base: str = "."                                   # the folder the relative paths refer to (set when the file is read)

    def path(self, value):
        """A path of the settings as an absolute one: '~' is the home folder, a relative path starts at the folder of the settings file."""
        p = Path(value).expanduser()
        return p if p.is_absolute() else Path(self.base) / p

    @property
    def runs(self):
        return self.path(self.runs_dir)

    @property
    def results(self):
        return self.path(self.results_dir)

    @property
    def queue(self):
        return self.path(self.queue_dir)

    @property
    def catalog_path(self):
        return self.path(self.catalog)

    @property
    def trainer_path(self):
        return self.path(self.trainer)

    @property
    def trainer_folder(self):
        return self.path(self.trainer_cwd)


def load(path=None):
    """The settings from a file (see the top of this file); unknown keys are an error, so that a misspelt key does not silently do nothing."""
    global LOADED
    path = path or os.environ.get(ENV) or (Path.cwd() / FILE_NAME)
    cfg = Config()
    p = Path(path)
    LOADED = str(p.resolve()) if p.exists() else None
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        known = {f.name for f in fields(Config)} - {"base"}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"{p}: unknown settings {unknown}; known ones: {sorted(known)}")
        for k, v in data.items():
            setattr(cfg, k, v)
        cfg.base = str(p.resolve().parent)
    else:
        cfg.base = str(Path.cwd())
    return cfg


cfg = load()


def reload(path=None):
    """Reads the settings again into the shared object `cfg` (the modules keep a reference to it)."""
    new = load(path)
    for f in fields(Config):
        setattr(cfg, f.name, getattr(new, f.name))
    return cfg
