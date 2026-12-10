"""Follow-up 3: larger tree search. Every choice (hyper-parameters, feature subsets) is made on
two inner quarters that end before the scored fold starts."""

from __future__ import annotations

import dataclasses
import json
import time

import numpy as np

from agrihungry_ml.research import evalr
from agrihungry_ml.research.core import IDS, FoldData, Spec
from agrihungry_ml.research.folds import HORIZONS, Fold
from agrihungry_ml.research.learners import fit_predict
from agrihungry_ml.research.runner import Run, _price, write_json
from agrihungry_ml.research.search import BASE_LGBM, _inner_folds

WH_ALL = Spec(extras=("wh_basic", "wh_spread", "wh_comp"))

# name -> (spec, kind, trials, number of inner quarters)
STUDIES: dict[str, tuple[Spec, str, int, int]] = {
    "lgbm_price": (Spec(), "lgbm", 100, 2),
    "lgbm_wh": (WH_ALL, "lgbm", 100, 2),
    "xgb_price": (Spec(), "xgb", 30, 2),
    "xgb_wh": (WH_ALL, "xgb", 30, 2),
}
VARIANTS = ("best", "per_h", "per_item_h", "top5")
DEFAULTS = {
    "lgbm": {"objective": "l1", "leaves": 7, "trees": 100, "lr": 0.05, "min_child": 50,
             "colsample": 0.8, "l2": 1.0, "bagging": 0.8, "unit": "pooled"},
    "xgb": {"depth": 3, "trees": 150, "lr": 0.05, "min_child": 20, "colsample": 0.8, "l2": 1.0,
            "bagging": 0.8},
}  # fmt: skip


def suggest(trial, kind: str) -> dict:
    if kind == "lgbm":
        return {
            "objective": trial.suggest_categorical("objective", ["l1", "huber", "quantile"]),
            "leaves": trial.suggest_int("leaves", 3, 63, log=True),
            "trees": trial.suggest_int("trees", 50, 500, step=25),
            "lr": trial.suggest_float("lr", 0.01, 0.15, log=True),
            "min_child": trial.suggest_int("min_child", 10, 400, log=True),
            "colsample": trial.suggest_float("colsample", 0.4, 1.0),
            "l2": trial.suggest_float("l2", 0.01, 30.0, log=True),
            "bagging": trial.suggest_float("bagging", 0.5, 1.0),
            "unit": trial.suggest_categorical("unit", ["pooled", "per_item"]),
        }
    if kind != "xgb":
        raise ValueError(f"no search space for {kind}")
    return {
        "depth": trial.suggest_int("depth", 2, 7),
        "trees": trial.suggest_int("trees", 50, 450, step=50),
        "lr": trial.suggest_float("lr", 0.01, 0.15, log=True),
        "min_child": trial.suggest_int("min_child", 1, 300, log=True),
        "colsample": trial.suggest_float("colsample", 0.4, 1.0),
        "l2": trial.suggest_float("l2", 0.05, 30.0, log=True),
        "bagging": trial.suggest_float("bagging", 0.5, 1.0),
    }


def learner_of(kind: str, params: dict) -> dict:
    obj = params.get("objective", "l1")
    return {"kind": kind, **params, "objective": obj, "alpha": 0.5}


def subset(fd: FoldData, rows_h: int | None = None, cols: list[str] | None = None) -> FoldData:
    """A fold restricted to one horizon and/or a feature subset (ids are always kept)."""
    mt = np.ones(len(fd.y_tr), bool) if rows_h is None else fd.h_tr == rows_h
    me = np.ones(len(fd.h_te), bool) if rows_h is None else fd.h_te == rows_h
    names = fd.names if cols is None else [n for n in fd.names if n in cols or n in IDS]
    ci = [fd.names.index(n) for n in names]
    return dataclasses.replace(
        fd,
        names=names,
        x_tr=fd.x_tr[mt][:, ci],
        y_tr=fd.y_tr[mt],
        h_tr=fd.h_tr[mt],
        item_tr=fd.item_tr[mt],
        w_tr=None if fd.w_tr is None else fd.w_tr[mt],
        x_te=fd.x_te[me][:, ci],
        h_te=fd.h_te[me],
        item_te=fd.item_te[me],
        anchor_te=fd.anchor_te[me],
        lam_te=fd.lam_te[me],
    )


def _cells(ftab, pred: np.ndarray, n_items: int) -> dict[str, float]:
    cells = evalr.cell_table([ftab], [pred], n_items)
    return {f"{i}|{h}": c["ratio_mean"] for (i, h), c in cells.items()}


def inner_data(run: Run, spec: Spec, outer: Fold, n_inner: int):
    """The last ``n_inner`` inner quarters before the outer fold (data and reference table)."""
    return [(run.fold_data(spec, f), run.table(f)[0]) for f in _inner_folds(run, outer)[-n_inner:]]


def study_fold(run: Run, name: str, outer: Fold, trials: int | None = None) -> dict:
    """All trials of one study for one outer fold, each with its inner score per (item, h)."""
    import optuna

    spec, kind, n, n_inner = STUDIES[name]
    n = trials or n
    path = run.path("trees", name, outer).with_suffix(".json")
    if path.is_file():
        done = json.loads(path.read_text(encoding="utf-8"))
        if len(done["trials"]) >= n:
            return done
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.perf_counter()
    data = inner_data(run, spec, outer, n_inner)
    n_items = len(run.pp.panel.item_names)
    log: list[dict] = []
    # Resumable inside a fold: finished trials are stored, and a restart replays them. The sampler
    # is seeded, so replaying the stored scores yields the same sequence of suggestions.
    partial = path.with_suffix(".partial")
    seen: dict[str, dict] = {}
    if partial.is_file():
        for entry in json.loads(partial.read_text(encoding="utf-8")):
            seen[json.dumps(entry["params"], sort_keys=True)] = entry

    def objective(trial) -> float:
        params = suggest(trial, kind)
        stored = seen.get(json.dumps(params, sort_keys=True))
        if stored is not None:
            log.append(stored)
            return stored["score"]
        per: dict[str, list[float]] = {}
        for fd, ftab in data:
            pred = _price(fd, fit_predict(learner_of(kind, params), fd), ftab.last)
            for k, v in _cells(ftab, pred, n_items).items():
                per.setdefault(k, []).append(v)
        cells = {k: float(np.mean(v)) for k, v in per.items()}
        score = float(np.mean(list(cells.values())))
        log.append({"params": params, "cells": cells, "score": score})
        write_json(partial, log)
        return score

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=115))
    study.enqueue_trial(DEFAULTS[kind])  # the untuned setting is always one of the candidates
    study.optimize(objective, n_trials=n)
    out = {"trials": log, "seconds": round(time.perf_counter() - t0, 1)}
    write_json(path, out)
    partial.unlink(missing_ok=True)
    return out


def best_by(trials: list[dict], keys: list[str]) -> int:
    return int(
        np.argmin([np.mean([t["cells"][k] for k in keys if k in t["cells"]]) for t in trials])
    )


def apply_fold(run: Run, name: str, outer: Fold) -> None:
    """Predict the outer fold with the choices made from the inner trials."""
    spec, kind, _, _ = STUDIES[name]
    paths = {v: run.path("trees", f"{name}_{v}", outer) for v in VARIANTS}
    if all(p.exists() for p in paths.values()):
        return
    trials = study_fold(run, name, outer)["trials"]
    ftab, _ = run.table(outer)
    fd = run.fold_data(spec, outer)
    cache: dict[int, np.ndarray] = {}

    def full(i: int) -> np.ndarray:
        if i not in cache:
            cache[i] = _price(fd, fit_predict(learner_of(kind, trials[i]["params"]), fd), ftab.last)
        return cache[i]

    order = np.argsort([t["score"] for t in trials])
    preds = {
        "best": full(int(order[0])),
        "top5": np.mean([full(int(i)) for i in order[:5]], axis=0),
    }
    per_h = preds["best"].copy()
    per_ih = preds["best"].copy()
    n_items = len(run.pp.panel.item_names)
    chosen = {}
    for h in HORIZONS:
        i = best_by(trials, [f"{it}|{h}" for it in range(n_items)])
        chosen[f"h{h}"] = i
        per_h[ftab.h == h] = full(i)[ftab.h == h]
        for it in range(n_items):
            j = best_by(trials, [f"{it}|{h}"])
            chosen[f"i{it}h{h}"] = j
            m = (ftab.h == h) & (ftab.item == it)
            per_ih[m] = full(j)[m]
    preds |= {"per_h": per_h, "per_item_h": per_ih}
    for v, p in preds.items():
        np.savez_compressed(paths[v], pred=p)
    write_json(
        paths["best"].with_suffix(".json"),
        {"best": trials[int(order[0])]["params"], "chosen_trial": chosen},
    )


def stage_tune(run: Run, folds: list[Fold], names: list[str]) -> None:
    for name in names:
        for f in folds:
            t0 = time.perf_counter()
            study_fold(run, name, f)
            apply_fold(run, name, f)
            print(f"tune {name} {f.name} {time.perf_counter() - t0:.0f}s", flush=True)


# --- feature selection by inner permutation importance ----------------------------------------
def permutation_importance(
    fd: FoldData, ftab, learner: dict, h: int, repeats: int = 3, seed: int = 115
) -> dict[str, float]:
    """Increase of the absolute price error on ``fd``'s test rows when a column is shuffled."""
    import lightgbm as lgb

    from agrihungry_ml.research.learners import _lgb_params

    sub = subset(fd, h)
    m = ftab.h == h
    actual = ftab.actual[m]
    cat = [sub.names.index(c) for c in IDS if c in sub.names]
    model = lgb.train(
        _lgb_params(learner),
        lgb.Dataset(sub.x_tr, label=sub.y_tr, feature_name=sub.names, categorical_feature=cat),
        num_boost_round=learner.get("trees", 100),
    )
    rng = np.random.default_rng(seed)

    def err(x) -> float:
        return float(np.mean(np.abs(sub.price(model.predict(x)) - actual) / actual))

    base = err(sub.x_te)
    out = {}
    for j, name in enumerate(sub.names):
        if name in IDS:
            continue
        vals = []
        for _ in range(repeats):
            x = sub.x_te.copy()
            x[:, j] = x[rng.permutation(len(x)), j]
            vals.append(err(x) - base)
        out[name] = float(np.mean(vals))
    return out


SELECT_RULES = ("positive", "top8", "top14")


def select_columns(importance: dict[str, float], rule: str) -> list[str]:
    ranked = sorted(importance, key=lambda k: -importance[k])
    if rule == "positive":
        return [k for k in ranked if importance[k] > 0] or ranked[:1]
    return ranked[: int(rule[3:])]


def stage_select(run: Run, folds: list[Fold]) -> None:
    for tag, spec in (("price", Spec()), ("wh", WH_ALL)):
        for f in folds:
            paths = {r: run.path("trees", f"select_{tag}_{r}", f) for r in SELECT_RULES}
            if all(p.exists() for p in paths.values()):
                continue
            inner = inner_data(run, spec, f, 2)
            fd = run.fold_data(spec, f)
            ftab, _ = run.table(f)
            preds = {r: np.array(ftab.last, dtype=float) for r in SELECT_RULES}
            record = {}
            for h in HORIZONS:
                imps = [permutation_importance(d, t, BASE_LGBM, h) for d, t in inner]
                imp = {k: float(np.mean([x[k] for x in imps])) for k in imps[0]}
                record[str(h)] = imp
                m = ftab.h == h
                for r in SELECT_RULES:
                    sub = subset(fd, h, select_columns(imp, r))
                    preds[r][m] = _price(sub, fit_predict(BASE_LGBM, sub), ftab.last[m])
            for r in SELECT_RULES:
                np.savez_compressed(paths[r], pred=preds[r])
            write_json(paths["positive"].with_suffix(".json"), record)
            print(f"select {tag} {f.name}", flush=True)


# --- monotone constraints and seed bagging -----------------------------------------------------
MONOTONE = {"dev_mean28": -1, "dev_mean91": -1, "wh_spread": -1, "wh_spread_dev": -1}
HUBER = {**BASE_LGBM, "objective": "huber"}


def stage_variants(run: Run, folds: list[Fold]) -> None:
    for tag, spec in (("price", Spec()), ("wh", WH_ALL)):
        run.tabular("trees", f"huber_{tag}", spec, HUBER, folds)
        run.tabular("trees", f"huber_mono_{tag}", spec, {**HUBER, "monotone": MONOTONE}, folds)
        seeds = [run.tabular("trees", f"seed{s}_{tag}", spec, {**BASE_LGBM, "seed": s}, folds)
                 for s in range(1, 6)]  # fmt: skip
        for i, f in enumerate(folds):
            np.savez_compressed(
                run.path("trees", f"bag5_{tag}", f), pred=np.mean([s[i] for s in seeds], axis=0)
            )
        print(f"variants {tag} done", flush=True)
