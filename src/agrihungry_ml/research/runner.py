"""Run directory, resumable per-fold evaluation and the baseline forecasters."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from agrihungry_ml.research import features as ft
from agrihungry_ml.research.core import FoldData, PreparedPanel, Spec, build_fold, test_tasks
from agrihungry_ml.research.evalr import FoldTable
from agrihungry_ml.research.folds import LAG, Fold, Tasks, weekly_grid
from agrihungry_ml.research.learners import fit_predict


def years_before(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year - years)
    except ValueError:  # 29 Feb
        return d.replace(year=d.year - years, day=28)


class Run:
    """Holds the prepared panel and the on-disk cache (``out/<stage>/<name>/<fold>.npz``)."""

    def __init__(self, pp: PreparedPanel, out: Path, extra_provider=None):
        self.pp = pp
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.extra_provider = extra_provider
        self._tables: dict[str, tuple[FoldTable, Tasks]] = {}
        self.timing: dict[str, float] = {}

    # -- fold tables -------------------------------------------------------------------------
    def table(self, fold: Fold) -> tuple[FoldTable, Tasks]:
        if fold.name in self._tables:
            return self._tables[fold.name]
        pp = self.pp
        t = test_tasks(pp, fold)
        last = pp.raw[t.s, pp.ri[t.s, t.cut]]
        ft_ = FoldTable(
            fold.name, t.s, t.h, t.target, t.cut, pp.raw[t.s, t.target], last,
            pp.panel.item[t.s], np.array([sorted(set(pp.panel.region)).index(pp.panel.region[s]) for s in t.s]),
            weekly_grid(pp.panel, t),
        )  # fmt: skip
        self._tables[fold.name] = (ft_, t)
        return ft_, t

    def path(self, stage: str, name: str, fold: Fold) -> Path:
        d = self.out / stage / name
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{fold.name}.npz"

    def cached(self, stage: str, name: str, fold: Fold, compute: Callable[[], dict]) -> dict:
        p = self.path(stage, name, fold)
        if p.exists():
            with np.load(p) as z:
                return {k: z[k] for k in z.files}
        t0 = time.perf_counter()
        res = compute()
        self.timing[f"{stage}/{name}"] = (
            self.timing.get(f"{stage}/{name}", 0.0) + time.perf_counter() - t0
        )
        np.savez_compressed(p, **res)
        return res

    # -- tabular models ----------------------------------------------------------------------
    def tabular(
        self, stage: str, name: str, spec: Spec, learner: dict, folds: list[Fold], quantiles=None
    ):
        """Per-fold price predictions of a tabular learner (lists aligned with ``folds``)."""
        preds, los, his = [], [], []
        for fold in folds:
            ftab, tasks = self.table(fold)

            def compute(fold=fold, tasks=tasks, ftab=ftab) -> dict:
                fd = build_fold(self.pp, spec, fold, tasks, self.extra_provider)
                out = {"pred": _price(fd, fit_predict(learner, fd), ftab.last)}
                if quantiles:
                    for tag, a in quantiles.items():
                        q = {**learner, "objective": "quantile", "alpha": a}
                        out[tag] = _price(fd, fit_predict(q, fd), ftab.last)
                return out

            r = self.cached(stage, name, fold, compute)
            preds.append(r["pred"])
            if quantiles:
                los.append(r["lo"])
                his.append(r["hi"])
        return (preds, los, his) if quantiles else preds

    def fold_data(self, spec: Spec, fold: Fold) -> FoldData:
        return build_fold(self.pp, spec, fold, self.table(fold)[1], self.extra_provider)

    # -- baselines ---------------------------------------------------------------------------
    def baselines(self, fold: Fold) -> dict[str, np.ndarray]:
        ftab, t = self.table(fold)

        def compute() -> dict:
            return baseline_predictions(self.pp, fold, t)

        r = self.cached("baselines", "all", fold, compute)
        return {k: v for k, v in r.items()}


def _price(fd: FoldData, yhat: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    p = (
        fd.price(np.where(np.isnan(yhat), 0.0, yhat))
        if fd.spec.target in ("logratio", "diff", "boxcox")
        else fd.price(yhat)
    )
    p = np.where(np.isnan(yhat), fallback, p)
    p = np.where(np.isfinite(p) & (p > 0), p, fallback)
    return np.clip(p, fallback / 5.0, fallback * 5.0)  # sanity guard against transform blow-ups


def baseline_predictions(pp: PreparedPanel, fold: Fold, t: Tasks) -> dict[str, np.ndarray]:
    raw = pp.raw
    p = pp.panel
    last = raw[t.s, pp.ri[t.s, t.cut]]
    st = ft.state_features(raw, raw, pp.groups)
    mean28 = last / np.exp(st["dev_mean28"][t.s, t.cut])
    pad = np.concatenate([np.full((raw.shape[0], 27), np.nan), raw], axis=1)
    from numpy.lib.stride_tricks import sliding_window_view

    win = sliding_window_view(pad, 28, axis=1)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med28 = np.nanmedian(win[t.s, t.cut], axis=1)
    # seasonal naive: observation nearest to target-364 within +-3 (ties: earlier)
    seas = np.full(len(t), np.nan)
    order = [0]
    for d in range(1, 4):
        order += [-d, d]
    for off in order:
        day = t.target - 364 + off
        ok = (day >= 0) & (day <= t.cut) & np.isnan(seas)
        v = np.where(ok, raw[t.s, np.clip(day, 0, raw.shape[1] - 1)], np.nan)
        seas = np.where(np.isnan(seas), v, seas)
    # mean reversion: log(y/last) = a + b log(last/mean28) per (item, h), 3-year window
    label_cut = p.idx(fold.test_start) - LAG
    lo = p.idx(years_before(fold.test_start - timedelta(days=1), 3) + timedelta(days=1))
    from agrihungry_ml.research.folds import HORIZONS, make_tasks

    lo = max(lo, 0)
    rc = raw.copy()
    rc[:, :lo] = np.nan  # legacy: observations before the window start are dropped everywhere
    stc = ft.state_features(rc, rc, pp.groups)
    elig_c = ft.eligible_state(rc)
    tr = make_tasks(p, HORIZONS, LAG, p.day(lo), p.day(label_cut), None)
    tr = tr.take(elig_c[tr.s, tr.cut])
    ltr = rc[tr.s, ft.last_index(~np.isnan(rc))[tr.s, tr.cut]]
    x_tr = stc["dev_mean28"][tr.s, tr.cut]
    y_tr = np.log(raw[tr.s, tr.target] / ltr)
    mr = np.array(last, dtype=float)
    x_te = st["dev_mean28"][t.s, t.cut]
    for item in range(len(p.item_names)):
        for h in HORIZONS:
            m = (p.item[tr.s] == item) & (tr.h == h)
            if m.sum() < 30:
                mr[(p.item[t.s] == item) & (t.h == h)] = np.nan
                continue
            x, y = x_tr[m], y_tr[m]
            sxx = ((x - x.mean()) ** 2).sum()
            b = 0.0 if sxx == 0 else ((x - x.mean()) * (y - y.mean())).sum() / sxx
            a = y.mean() - b * x.mean()
            mt = (p.item[t.s] == item) & (t.h == h)
            mr[mt] = last[mt] * np.exp(a + b * x_te[mt])
    return {
        "persistence": last,
        "rolling_mean_28d": mean28,
        "rolling_median_28d": med28,
        "seasonal_naive_52w": seas,
        "mean_reversion": mr,
    }


def write_json(path: Path, obj) -> None:
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=1, default=default),
        encoding="utf-8",
        newline="\n",
    )
