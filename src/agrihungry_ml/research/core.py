"""Preprocessing factors, fold datasets and target transforms.

Everything a fold fits (Box-Cox lambda, winsorize bounds, scaler, climatology, sample weights,
the training window) is computed from data at or before the fold's information date; causal
transforms (Hampel, fills, smoothing) use only values at or before each day.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from agrihungry_ml.research import features as ft
from agrihungry_ml.research.folds import HORIZONS, LAG, SEARCH_END, Fold, Tasks, make_tasks
from agrihungry_ml.research.panel import Panel

LEGACY_NAMES = [*ft.LEGACY_STATE, "target_doy_sin", "target_doy_cos", "target_dow", *ft.CROSS]
IDS = ["item_id", "region_id"]
CAL_EXT = ["month", "weekofyear", "d_seollal", "d_chuseok", "gimjang"]
CROP = ["days_since_harvest", "crop_stage"]
CROSS_EXT = ["nat_level", "grp_level", "grp_dev", "cross_ret7"]
NORM = ["dev_clim", "dev_ly", "vol_regime"]


@dataclass(frozen=True)
class Spec:
    target: str = "logratio"  # raw | log | logratio | diff | boxcox
    outlier: str = "none"  # none | hampel | winsor (label quantiles of the training window)
    fill: str = "none"  # none | ffill | bday
    smooth: str = "none"  # none | median | ewma  (input features only)
    scale: str = "none"  # none | standardize (train statistics)
    cal: str = "base"  # base | ext
    cross: str = "cur"  # none | cur | ext
    crop: bool = False
    norm: bool = False
    window_years: float | None = None
    half_life_days: float | None = None
    unit: str = "pooled"  # pooled | per_item | joint
    extras: tuple[str, ...] = ()

    def key(self) -> str:
        d = asdict(self)
        base = Spec()
        parts = [f"{k}={v}" for k, v in d.items() if v != getattr(base, k)]
        return "base" if not parts else "+".join(parts).replace(" ", "")


def feature_names(spec: Spec, extra_names: list[str] | None = None) -> list[str]:
    names = list(LEGACY_NAMES)
    if spec.cross == "none":
        names = [n for n in names if n not in ft.CROSS]
    names += IDS
    if spec.cal == "ext":
        names += CAL_EXT
    if spec.cross == "ext":
        names += CROSS_EXT
    if spec.crop:
        names += CROP
    if spec.norm:
        names += NORM
    if spec.outlier == "hampel_flag":
        names += ["n_flag28", "flag_last7"]
    if spec.target in ("raw", "log", "diff"):
        names += ["log_last"]
    return names + list(extra_names or [])


# --- target transforms ----------------------------------------------------------------------
def boxcox(x: np.ndarray, lam: float) -> np.ndarray:
    return np.log(x) if abs(lam) < 1e-9 else (np.power(x, lam) - 1.0) / lam


def boxcox_inv(y: np.ndarray, lam: float) -> np.ndarray:
    return np.exp(y) if abs(lam) < 1e-9 else np.power(np.maximum(lam * y + 1.0, 1e-9), 1.0 / lam)


def fit_boxcox_lambda(x: np.ndarray) -> float:
    x = x[x > 0]
    if len(x) < 30:
        return 0.0
    lx = np.log(x)
    best, best_ll = 0.0, -np.inf
    for lam in np.arange(-1.0, 1.501, 0.05):
        z = boxcox(x, float(lam))
        v = z.var()
        if v <= 0:
            continue
        ll = -len(x) / 2 * math.log(v) + (lam - 1.0) * lx.sum()
        if ll > best_ll:
            best, best_ll = float(lam), ll
    return round(best, 2)


def to_label(spec: Spec, actual: np.ndarray, anchor: np.ndarray, lam: np.ndarray) -> np.ndarray:
    t = spec.target
    if t == "logratio":
        return np.log(actual / anchor)
    if t == "raw":
        return actual
    if t == "log":
        return np.log(actual)
    if t == "diff":
        return actual - anchor
    return np.array(
        [boxcox(a, l_) - boxcox(b, l_) for a, b, l_ in zip(actual, anchor, lam, strict=True)]
    )


def from_label(spec: Spec, y: np.ndarray, anchor: np.ndarray, lam: np.ndarray) -> np.ndarray:
    t = spec.target
    if t == "logratio":
        return anchor * np.exp(y)
    if t == "raw":
        return y
    if t == "log":
        return np.exp(y)
    if t == "diff":
        return anchor + y
    return np.array(
        [boxcox_inv(boxcox(b, l_) + v, l_) for b, v, l_ in zip(anchor, y, lam, strict=True)]
    )


# --- fold dataset ----------------------------------------------------------------------------
@dataclass
class FoldData:
    spec: Spec
    names: list[str]
    x_tr: np.ndarray
    y_tr: np.ndarray
    h_tr: np.ndarray
    item_tr: np.ndarray
    w_tr: np.ndarray | None
    x_te: np.ndarray
    h_te: np.ndarray
    item_te: np.ndarray
    anchor_te: np.ndarray
    lam_te: np.ndarray
    tasks_te: Tasks
    params: dict[str, Any] = field(default_factory=dict)

    def price(self, yhat: np.ndarray) -> np.ndarray:
        return from_label(self.spec, yhat, self.anchor_te, self.lam_te)


class PreparedPanel:
    """Panel-level (fold independent) arrays: raw, eligibility, calendar table, groups."""

    def __init__(self, panel: Panel, exact: bool = False):
        self.exact = exact
        self.panel = panel
        self.raw = panel.price
        self.elig = ft.eligible_state(self.raw)
        self.cal = ft.calendar_table(panel)
        self.groups = panel.groups()
        self.ri = ft.last_index(~np.isnan(self.raw))
        self.open = ft.open_days(self.raw)
        self._cache: dict[tuple, Any] = {}

    def state(self, spec: Spec, fold: Fold):
        """(A, st, ext) for the panel under ``spec``; cached by the factors that matter."""
        info = self.panel.idx(fold.info_date)
        fit_dep = spec.norm
        key = (
            spec.outlier if spec.outlier != "winsor" else "none",
            spec.fill,
            spec.smooth,
            spec.cross == "ext",
            info if fit_dep else None,
        )
        if key in self._cache:
            return self._cache[key]
        a = self.raw
        flag = None
        if spec.outlier in ("hampel", "hampel_flag"):
            cleaned, flag = ft.hampel(a)
            if spec.outlier == "hampel":
                a = cleaned
        q = a
        if spec.smooth == "median":
            q = ft.smooth_median(q)
        elif spec.smooth == "ewma":
            q = ft.smooth_ewma(q)
        if spec.fill == "ffill":
            q = ft.fill_forward(q)
        elif spec.fill == "bday":
            q = ft.fill_forward(q, calendar=self.open)
        st = ft.state_features(q, self.raw, self.groups, self.exact)
        ext: dict[str, np.ndarray] = {}
        if spec.cross == "ext":
            ext.update(ft.extended_cross(q, st, self.panel))
        if flag is not None and spec.outlier == "hampel_flag":
            f = flag.astype(float)
            ext["n_flag28"] = ft._wsum(f, 28)
            ext["flag_last7"] = (ft._wsum(f, 7) > 0).astype(float)
        if spec.norm:
            ext.update(ft.clim_deviation(self.panel, q, info))
        if len(self._cache) > 6:
            self._cache.clear()
        self._cache[key] = (a, st, ext)
        return a, st, ext


def test_tasks(pp: PreparedPanel, fold: Fold, horizons=HORIZONS) -> Tasks:
    t = make_tasks(pp.panel, horizons, LAG, fold.test_start, fold.test_end, fold.test_start)
    keep = pp.elig[t.s, t.cut]
    return t.take(keep)


def _matrix(pp: PreparedPanel, names, st, ext, extra, tasks: Tasks, a_anchor) -> np.ndarray:
    p = pp.panel
    cols = []
    item = p.item[tasks.s]
    region_ids = {r: i for i, r in enumerate(sorted(set(p.region)))}
    for n in names:
        if n in st and not n.startswith("_"):
            cols.append(st[n][tasks.s, tasks.cut])
        elif n in ext:
            cols.append(ext[n][tasks.s, tasks.cut])
        elif n in extra:
            cols.append(extra[n][tasks.s, tasks.cut])
        elif n in pp.cal:
            cols.append(pp.cal[n][item, tasks.target])
        elif n == "item_id":
            cols.append(item.astype(float))
        elif n == "region_id":
            cols.append(np.array([region_ids[p.region[s]] for s in tasks.s], dtype=float))
        elif n == "log_last":
            cols.append(np.log(a_anchor))
        else:
            raise KeyError(n)
    return np.stack(cols, axis=1)


def build_fold(
    pp: PreparedPanel, spec: Spec, fold: Fold, tasks_te: Tasks, extra_provider=None
) -> FoldData:
    p = pp.panel
    if fold.name not in ("FINAL", "LEGACY") and fold.test_end > SEARCH_END:
        raise ValueError("SEARCH_STAGE_FOLD_REACHES_SEALED_WINDOW")
    a, st, ext = pp.state(spec, fold)
    extra: dict[str, np.ndarray] = {}
    if extra_provider is not None and spec.extras:
        extra = extra_provider(spec.extras, p, fold)
        if not extra:
            raise FileNotFoundError(f"no features for extras {spec.extras} (data source missing)")
    names = feature_names(spec, list(extra))
    label_cut = p.idx(fold.test_start) - LAG
    # training tasks: observed targets with label available at the first origin
    lo = p.idx(fold.test_start) - int(365.25 * spec.window_years) if spec.window_years else 0
    tr = make_tasks(p, HORIZONS, LAG, p.day(max(lo, 0)), p.day(label_cut), None)
    tr = tr.take(pp.elig[tr.s, tr.cut])
    anchor_all = pp.raw[np.arange(len(p.keys))[:, None], np.maximum(pp.ri, 0)]  # raw last obs
    anc_tr = anchor_all[tr.s, tr.cut]
    act_tr = a[tr.s, tr.target]  # cleaned label source (== raw without Hampel)
    good = ~np.isnan(anc_tr) & ~np.isnan(act_tr) & (anc_tr > 0) & (act_tr > 0)
    tr = tr.take(good)
    anc_tr, act_tr = anc_tr[good], act_tr[good]
    # Box-Cox lambda per item from training-window observations only
    lam_item = np.zeros(len(p.item_names))
    if spec.target == "boxcox":
        for i in range(len(p.item_names)):
            vals = a[p.item == i][:, : label_cut + 1].ravel()
            lam_item[i] = fit_boxcox_lambda(vals[~np.isnan(vals)])
    item_tr = p.item[tr.s]
    y = to_label(spec, act_tr, anc_tr, lam_item[item_tr])
    params: dict[str, Any] = {"n_train": int(len(y)), "boxcox_lambda": lam_item.tolist()}
    if spec.outlier == "winsor":
        for h in HORIZONS:
            for i in range(len(p.item_names)):
                m = (tr.h == h) & (item_tr == i)
                if m.sum() >= 50:
                    lo_q, hi_q = np.quantile(y[m], [0.01, 0.99])
                    y[m] = np.clip(y[m], lo_q, hi_q)
    x_tr = _matrix(pp, names, st, ext, extra, tr, anc_tr)
    w = None
    if spec.half_life_days:
        w = 0.5 ** ((label_cut - tr.target) / spec.half_life_days)
    anc_te = anchor_all[tasks_te.s, tasks_te.cut]
    x_te = _matrix(pp, names, st, ext, extra, tasks_te, anc_te)
    if spec.scale == "standardize":
        mu = np.nanmean(x_tr, axis=0)
        sd = np.nanstd(x_tr, axis=0)
        sd[sd == 0] = 1.0
        cat = [names.index(c) for c in IDS]
        mu[cat], sd[cat] = 0.0, 1.0
        x_tr = np.nan_to_num((x_tr - mu) / sd)
        x_te = np.nan_to_num((x_te - mu) / sd)
        params["scaler"] = "standardize(train)"
    return FoldData(
        spec, names, x_tr, y, tr.h, item_tr, w, x_te, tasks_te.h, p.item[tasks_te.s],
        anc_te, lam_item[p.item[tasks_te.s]], tasks_te, params,
    )  # fmt: skip
