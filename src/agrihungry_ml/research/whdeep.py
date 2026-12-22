"""Follow-up 3: wholesale inputs in depth - learners, which features carry the gain,
later publication, collection outages and intervals."""

from __future__ import annotations

import dataclasses

import numpy as np

from agrihungry_ml.research import search
from agrihungry_ml.research.core import Spec
from agrihungry_ml.research.folds import Fold
from agrihungry_ml.research.learners import fit_predict
from agrihungry_ml.research.runner import Run, _price, write_json
from agrihungry_ml.research.search import BASE_LGBM
from agrihungry_ml.research.trees import WH_ALL, subset

LEARNERS = {
    "lgbm": BASE_LGBM,
    "cat": {"kind": "cat", "objective": "l1"},
    "xgb": {"kind": "xgb", "objective": "l1"},
}
WH_SPREAD = Spec(extras=("wh_spread",))
GROUPS = {
    "level": ["wh_p7"],
    "change": ["wh_chg7", "wh_chg14_28", "wh_chg7_28"],
    "volume": ["wh_vol7", "wh_vol_dev", "wh_vol_clim_dev"],
    "spread": ["wh_spread", "wh_spread_dev"],
    "grade": ["wh_top_share14", "wh_top_price_ratio14"],
    "origin": ["wh_hhi14", "wh_origin_shift", "wh_import_share14"],
}
DELAYS = (1, 2)  # extra days of publication delay: lag 2 and lag 3
OUTAGES = (1, 2, 3, 7, 14)


def _save(run: Run, folds: list[Fold], name: str, preds: list[np.ndarray]) -> None:
    for f, p in zip(folds, preds, strict=True):
        np.savez_compressed(run.path("whdeep", name, f), pred=p)


def _median3(run: Run, folds, name: str, spec: Spec) -> None:
    parts = [run.tabular("whdeep", f"{name}_{k}", spec, v, folds) for k, v in LEARNERS.items()]
    _save(
        run,
        folds,
        f"{name}_median3",
        [np.median([p[i] for p in parts], axis=0) for i in range(len(folds))],
    )


def stage_models(run: Run, folds: list[Fold]) -> None:
    for name, spec in (("price", Spec()), ("all", WH_ALL), ("spread", WH_SPREAD)):
        _median3(run, folds, name, spec)
        print(f"whdeep models {name}", flush=True)


def stage_lag(run: Run, folds: list[Fold]) -> None:
    for d in DELAYS:
        for name, spec in (("all", WH_ALL), ("spread", WH_SPREAD)):
            late = dataclasses.replace(spec, extras=(*spec.extras, f"wh_delay={d}"))
            _median3(run, folds, f"lag{d + 1}_{name}", late)
            print(f"whdeep lag {d + 1} {name}", flush=True)


def stage_outage(run: Run, folds: list[Fold]) -> None:
    """Fit on healthy data, serve with the last k settlement days missing (``gap``: windows
    skip them; ``stale``: the features of k days earlier are reused)."""
    variants = [(mode, k) for mode in ("gap", "stale") for k in OUTAGES]
    for f in folds:
        todo = [
            (m, k, ln)
            for m, k in variants
            for ln in LEARNERS
            if not run.path("whdeep", f"out_{m}{k}_{ln}", f).exists()
        ]
        if not todo:
            continue
        ftab, _ = run.table(f)
        healthy = run.fold_data(WH_ALL, f)
        xs = []
        for m, k in variants:
            spec = Spec(extras=(*WH_ALL.extras, f"wh_{m}={k}"))
            bad = run.fold_data(spec, f)
            order = [bad.names.index(n) for n in healthy.names]
            xs.append(bad.x_te[:, order])
        n = len(variants)
        stacked = dataclasses.replace(
            healthy,
            x_te=np.concatenate(xs),
            h_te=np.tile(healthy.h_te, n),
            item_te=np.tile(healthy.item_te, n),
            anchor_te=np.tile(healthy.anchor_te, n),
            lam_te=np.tile(healthy.lam_te, n),
        )
        for ln, learner in LEARNERS.items():
            raw = fit_predict(learner, stacked).reshape(n, -1)
            for j, (m, k) in enumerate(variants):
                pred = _price(healthy, raw[j], ftab.last)
                np.savez_compressed(run.path("whdeep", f"out_{m}{k}_{ln}", f), pred=pred)
        for m, k in variants:
            med = np.median(
                [np.load(run.path("whdeep", f"out_{m}{k}_{ln}", f))["pred"] for ln in LEARNERS],
                axis=0,
            )
            np.savez_compressed(run.path("whdeep", f"out_{m}{k}_median3", f), pred=med)
        print(f"whdeep outage {f.name}", flush=True)


def stage_ablation(run: Run, folds: list[Fold]) -> None:
    """LightGBM with only one wholesale group added, and with one group removed from all."""
    for f in folds:
        ftab, _ = run.table(f)
        fd = None
        for g, cols in GROUPS.items():
            for mode in ("only", "without"):
                path = run.path("whdeep", f"abl_{mode}_{g}", f)
                if path.exists():
                    continue
                if fd is None:
                    fd = run.fold_data(WH_ALL, f)
                wh = [n for n in fd.names if n.startswith("wh_")]
                drop = set(wh) - set(cols) if mode == "only" else set(cols)
                sub = subset(fd, cols=[n for n in fd.names if n not in drop])
                np.savez_compressed(path, pred=_price(sub, fit_predict(BASE_LGBM, sub), ftab.last))
        print(f"whdeep ablation {f.name}", flush=True)


def stage_importance(run: Run, folds: list[Fold]) -> None:
    """Descriptive permutation importance of every wholesale column on the scored folds (not used
    for any choice)."""
    from agrihungry_ml.research.trees import permutation_importance

    out: dict[str, list[float]] = {}
    for f in folds:
        fd = run.fold_data(WH_ALL, f)
        ftab, _ = run.table(f)
        for h in (7, 14, 28):
            imp = permutation_importance(fd, ftab, BASE_LGBM, h)
            for k, v in imp.items():
                if k.startswith("wh_") or k in ("dev_mean28", "dev_mean91", "ret_28d"):
                    out.setdefault(f"{k}|h{h}", []).append(v)
        print(f"whdeep importance {f.name}", flush=True)
    write_json(run.out / "wh_importance.json", {k: float(np.mean(v)) for k, v in out.items()})


def stage_intervals(run: Run, folds: list[Fold]) -> None:
    search.stage_intervals(run, folds, {}, spec=WH_ALL, tag="_wh")
    search.stage_intervals(run, folds, {}, tag="_price")
    print("whdeep intervals", flush=True)


def report(run: Run, folds: list[Fold], boot: int) -> dict:
    """Tables of the wholesale experiments over every eligible task: score, ratio by horizon and
    item, and the paired bootstrap against the matching price-only median ensemble."""
    from agrihungry_ml.research import evalr

    tables = [run.table(f)[0] for f in folds]
    items = run.pp.panel.item_names

    def load(name: str) -> list[np.ndarray]:
        return [np.load(run.out / "whdeep" / name / f"{f.name}.npz")["pred"] for f in folds]

    price = load("price_median3")
    names = ["price_median3", "all_median3", "spread_median3", "all_lgbm", "all_cat", "all_xgb"]
    names += [f"lag{d + 1}_{s}" for d in DELAYS for s in ("all_median3", "spread_median3")]
    names += [f"lag{d + 1}_all_lgbm" for d in DELAYS]
    names += [f"out_{m}{k}_median3" for m in ("gap", "stale") for k in OUTAGES]
    names += [f"abl_{m}_{g}" for m in ("only", "without") for g in GROUPS]
    out = {}
    for name in names:
        preds = load(name)
        cells = evalr.cell_table(tables, preds, len(items))
        out[name] = {
            "score": evalr.score(cells),
            "by_h": {
                h: float(np.mean([c["ratio_mean"] for (_, hh), c in cells.items() if hh == h]))
                for h in (1, 7, 14, 28)
            },
            "cells": {f"{items[i]}|h{h}": c["ratio_mean"] for (i, h), c in cells.items()},
        }
        if name != "price_median3":
            out[name]["vs_price"] = evalr.paired_bootstrap(
                tables, preds, price, len(items), "all", boot
            )
    write_json(run.out / "followup_wholesale.json", out)
    return out


PARTS = {
    "models": stage_models,
    "lag": stage_lag,
    "outage": stage_outage,
    "ablation": stage_ablation,
    "importance": stage_importance,
    "intervals": stage_intervals,
}
