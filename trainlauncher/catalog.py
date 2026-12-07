# -*- coding: utf-8 -*-
"""Catalog of the experiments of the launcher: a JSON file (the setting `catalog`, see config.py). An experiment is a group of runs of the trainer
(a name of the result folder, the arguments, the folds). A new experiment is added by writing it into the file; the launcher notices the change by
itself (and has a button "Обновить каталог"), nothing has to be restarted.

    {"experiments": [                                  # runnable, in the order of importance
        {"id": "wider_net",                            # unique; letters, digits and _ only
         "rank": 2,                                    # importance, 1 = the most important (the order of the list)
         "title": "Wider network, five folds",         # shown in the list
         "description": "what is checked and why",
         "status": "proposed",                         # free text
         "baseline": "baseline_net on the same folds", # what the result is compared with: it already has results, so no experiment waits for another
         "why_independent": "one factor, the value is fixed in advance",
         "runs": [{"name": "wider_net_run",            # result folder; letters, digits and _ only
                   "args": ["$FULL", "--width", "64"], # "$FULL" and other macros of the settings are replaced by their arguments
                   "folds": [0, 1, 2, 3, 4],
                   "sec_per_it": 0.2}]}],              # optional: seconds per iteration, only for the estimate of the time
     "deferred": [                                     # NOT runnable: the parameters depend on results of other experiments (or code/data is missing)
        {"id": "best_config", "title": "...", "kind": "results",                # results | code | data
         "waits_for": ["wider_net", "other_lr"], "fill_in": "what to put in after the results", "description": "..."}]}

The rule of the catalog: a runnable experiment changes ONE thing against a fixed baseline that already exists, with values fixed in advance, so that its
necessity and its parameters do not depend on the result of any other experiment. What does depend on results (combinations of the best settings, repeats
of the best configuration, ...) is written into "deferred" and moved into "experiments" with concrete parameters when the results are there.
The queue of an experiment goes fold by fold, the runs of one fold one after another, so that if it is stopped, every run has the same folds done.
All runs are started with --resumable: they can be saved and stopped and continued later (also on another day).
"""
import json
import re
from pathlib import Path

from . import engine as RC
from .config import cfg

NAME = re.compile(r"^[A-Za-z0-9_]+$")
KINDS = {"results": "ждет результатов", "code": "нужен код", "data": "ждет данных"}


def default_catalog_path():
    return cfg.catalog_path


class Experiment:
    def __init__(self, data):
        self.id = str(data.get("id", ""))
        self.title = str(data.get("title", self.id))
        self.description = str(data.get("description", ""))
        self.status = str(data.get("status", ""))
        self.baseline = str(data.get("baseline", ""))
        self.why_independent = str(data.get("why_independent", ""))
        self.rank = data.get("rank")
        self.runs = []
        self.error = None
        try:
            self._parse(data)
        except (KeyError, TypeError, ValueError) as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def _parse(self, data):
        if not NAME.match(self.id):
            raise ValueError(f"id {self.id!r}: only letters, digits and _ are allowed")
        if self.rank is not None and (isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1):
            raise ValueError(f"rank {self.rank!r}: a whole number from 1")
        runs = data["runs"]
        if not runs:
            raise ValueError("no runs")
        for r in runs:
            name, folds = str(r["name"]), [int(f) for f in r["folds"]]
            if not NAME.match(name):
                raise ValueError(f"run name {name!r}: only letters, digits and _ are allowed")
            if not folds or any(f < 0 or f >= cfg.n_folds for f in folds):
                raise ValueError(f"run {name}: folds must be numbers 0..{cfg.n_folds - 1}")
            args = []
            for a in r["args"]:
                if not isinstance(a, str):
                    raise TypeError(f"run {name}: every argument must be a string, got {a!r}")
                args += cfg.macros[a] if a in cfg.macros else [a]
            if "--name" in args or "--fold" in args or "--resumable" in args:
                raise ValueError(f"run {name}: --name, --fold and --resumable are set by the launcher")
            self.runs.append(dict(name=name, args=args, folds=folds, sec_per_it=float(r.get("sec_per_it", cfg.sec_per_it))))

    def jobs(self):
        """Runs of the experiment as Job objects: fold by fold, the runs of one fold one after another."""
        out = []
        folds = sorted({f for r in self.runs for f in r["folds"]})
        for f in folds:
            for r in self.runs:
                if f in r["folds"]:
                    out.append(RC.job_for(r["name"], r["args"], f, resumable=True))
        return out

    def hours_left(self):
        """Rough time to the end: seconds per iteration of the run and the minutes of evaluation and loading per run (settings); a saved run counts what is left."""
        total = 0.0
        for r in self.runs:
            iters = next((int(r["args"][i + 1]) for i, a in enumerate(r["args"]) if a == "--iters"), cfg.default_iters)
            for f in r["folds"]:
                j = RC.job_for(r["name"], r["args"], f)
                if j.done():
                    continue
                train = iters * r["sec_per_it"] / 60.0 * ((1 - (j.percent() or 0) / 100.0) if j.saved_status() else 1)
                total += train + cfg.overhead_min
        return total / 60.0

    def counts(self):
        """(finished, saved, all) runs of the experiment."""
        jobs = self.jobs()
        return sum(j.done() for j in jobs), sum(1 for j in jobs if not j.done() and j.saved_status()), len(jobs)


class Deferred:
    """An experiment that cannot be started yet: its parameters depend on results of others, or code or data is missing. Never runnable."""

    def __init__(self, data):
        self.id = str(data.get("id", ""))
        self.title = str(data.get("title", self.id))
        self.description = str(data.get("description", ""))
        self.kind = str(data.get("kind", ""))
        self.waits_for = data.get("waits_for", [])
        self.fill_in = str(data.get("fill_in", ""))
        self.error = None
        try:
            if not NAME.match(self.id):
                raise ValueError(f"id {self.id!r}: only letters, digits and _ are allowed")
            if self.kind not in KINDS:
                raise ValueError(f"kind {self.kind!r}: one of {', '.join(KINDS)}")
            if not isinstance(self.waits_for, list) or not self.waits_for or not all(isinstance(w, str) for w in self.waits_for):
                raise ValueError("waits_for: a list of what it waits for (experiment ids or words)")
            if "runs" in data:
                raise ValueError("a deferred entry has no runs: move it to 'experiments' with concrete parameters when the results are there")
        except ValueError as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def short(self):
        return f"{self.title}: {KINDS.get(self.kind, '?')} ({', '.join(self.waits_for)})"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load(path=None):
    """List of runnable experiments from the file, ordered by rank (entries without a rank keep their place after the ranked ones); a broken entry is
    kept with .error (shown, not started); a broken file gives one entry with the error."""
    path = path or cfg.catalog_path
    try:
        entries = _read(path)["experiments"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        bad = Experiment({"id": "catalog_error", "title": "Ошибка каталога", "runs": []})
        bad.error = f"{path}: {type(exc).__name__}: {exc}"
        return [bad]
    out, seen = [], set()
    for d in entries:
        e = Experiment(d if isinstance(d, dict) else {})
        if e.id in seen and not e.error:
            e.error = f"id {e.id!r} is used twice"
        seen.add(e.id)
        out.append(e)
    return sorted(out, key=lambda e: e.rank if not e.error and isinstance(e.rank, int) and not isinstance(e.rank, bool) else 10 ** 6)


def load_deferred(path=None):
    """The experiments that wait for results of others (see the module text); [] when there are none or the file cannot be read."""
    path = path or cfg.catalog_path
    try:
        entries = _read(path).get("deferred", [])
    except (OSError, ValueError, AttributeError):
        return []
    return [Deferred(d if isinstance(d, dict) else {}) for d in entries]
