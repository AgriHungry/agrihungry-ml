"""Stages of the model search. Every stage is resumable (per-fold ``.npz`` cache) and writes a
JSON summary next to it. Selection uses cross-validation scores on the search folds only; the
sealed final window is touched exclusively by :func:`stage_final`."""

from __future__ import annotations

import os
import time

import numpy as np

from agrihungry_ml.research import evalr
from agrihungry_ml.research.core import Spec
from agrihungry_ml.research.folds import Fold
from agrihungry_ml.research.runner import Run, write_json

BASE_LGBM = {"kind": "lgbm", "objective": "l1", "leaves": 7, "trees": 100}


def cell_key(item: int, h: int, names: list[str]) -> str:
    return f"{names[item]}|h{h}"


def summarize(
    run: Run, name: str, preds: list[np.ndarray], folds: list[Fold], sample: str = "all",
    ref: list[np.ndarray] | None = None, boot: int = 500,
) -> dict:  # fmt: skip
    tables = [run.table(f)[0] for f in folds]
    names = run.pp.panel.item_names
    cells = evalr.cell_table(tables, preds, len(names), sample)
    out = {
        "name": name,
        "sample": sample,
        "score": evalr.score(cells),
        "cells": {cell_key(i, h, names): v for (i, h), v in cells.items()},
        "vs_persistence": evalr.paired_bootstrap(tables, preds, None, len(names), sample, boot),
        "direction": {str(h): v for h, v in evalr.direction_metrics(tables, preds, sample).items()},
    }
    if ref is not None:
        out["vs_reference"] = evalr.paired_bootstrap(tables, preds, ref, len(names), sample, boot)
    return out


def baseline_preds(run: Run, folds: list[Fold]) -> dict[str, list[np.ndarray]]:
    out: dict[str, list[np.ndarray]] = {}
    for f in folds:
        b = run.baselines(f)
        last = b["persistence"]
        for k, v in b.items():
            out.setdefault(k, []).append(np.where(np.isnan(v), last, v))  # fallback = persistence
    return out


def stage_baselines(run: Run, folds: list[Fold]) -> dict:
    res = {}
    for k, v in baseline_preds(run, folds).items():
        res[k] = summarize(run, k, v, folds)
    write_json(run.out / "baselines.json", res)
    return res


# --- preprocessing factors (one factor at a time against the legacy configuration) ------------
PREPROC: list[tuple[str, str, Spec]] = [
    ("base", "reference", Spec()),
    ("target", "raw", Spec(target="raw")),
    ("target", "log", Spec(target="log")),
    ("target", "diff", Spec(target="diff")),
    ("target", "boxcox", Spec(target="boxcox")),
    ("outlier", "hampel", Spec(outlier="hampel")),
    ("outlier", "hampel_flag", Spec(outlier="hampel_flag")),
    ("outlier", "winsor", Spec(outlier="winsor")),
    ("fill", "ffill", Spec(fill="ffill")),
    ("fill", "bday", Spec(fill="bday")),
    ("smooth", "median3", Spec(smooth="median")),
    ("smooth", "ewma", Spec(smooth="ewma")),
    ("calendar", "ext", Spec(cal="ext")),
    ("calendar", "crop", Spec(crop=True)),
    ("cross", "none", Spec(cross="none")),
    ("cross", "ext", Spec(cross="ext")),
    ("level", "norm_dev", Spec(norm=True)),
    ("window", "3y", Spec(window_years=3.0)),
    ("window", "2y", Spec(window_years=2.0)),
    ("weight", "hl365", Spec(half_life_days=365.0)),
    ("unit", "per_item", Spec(unit="per_item")),
    ("unit", "joint_h", Spec(unit="joint")),
]


def stage_preproc(run: Run, folds: list[Fold], boot: int = 500) -> dict:
    res: dict = {}
    ref = None
    for factor, level, spec in PREPROC:
        name = f"{factor}-{level}"
        t0 = time.perf_counter()
        p = run.tabular("preproc", name, spec, BASE_LGBM, folds)
        if ref is None:
            ref = p
        res[name] = {
            "factor": factor, "level": level, "spec": spec.key(),
            **summarize(run, name, p, folds, ref=None if name == "base-reference" else ref, boot=boot),
        }  # fmt: skip
        res[name]["seconds"] = round(time.perf_counter() - t0, 1)
        print(f"preproc {name}: score {res[name]['score']:.4f}", flush=True)
    # scaler factor needs a scale-sensitive model: ridge with and without standardisation
    for lvl, spec in (("none", Spec()), ("standardize", Spec(scale="standardize"))):
        name = f"scale-ridge-{lvl}"
        p = run.tabular("preproc", name, spec, {"kind": "ridge", "alpha": 100.0}, folds)
        res[name] = {
            "factor": "scale(ridge)",
            "level": lvl,
            "spec": spec.key(),
            **summarize(run, name, p, folds, boot=boot),
        }
    write_json(run.out / "preproc.json", res)
    return res


# --- technique families ------------------------------------------------------------------------
def with_fallback(preds: list[np.ndarray], lasts: list[np.ndarray]) -> list[np.ndarray]:
    return [np.where(np.isnan(p), last, p) for p, last in zip(preds, lasts, strict=True)]


TABULAR_FAMILY: list[tuple[str, Spec, dict]] = [
    ("lgbm_l1", Spec(), BASE_LGBM),
    ("lgbm_l2", Spec(), {**BASE_LGBM, "objective": "l2"}),
    ("lgbm_huber", Spec(), {**BASE_LGBM, "objective": "huber"}),
    ("lgbm_q50", Spec(), {**BASE_LGBM, "objective": "quantile", "alpha": 0.5}),
    ("lgbm_l1_per_item", Spec(unit="per_item"), BASE_LGBM),
    ("lgbm_l1_300t", Spec(), {**BASE_LGBM, "trees": 300, "leaves": 15}),
    ("xgb_l1", Spec(), {"kind": "xgb", "objective": "l1"}),
    ("xgb_l2", Spec(), {"kind": "xgb", "objective": "l2"}),
    ("cat_l1", Spec(), {"kind": "cat", "objective": "l1"}),
    ("ridge_std", Spec(scale="standardize"), {"kind": "ridge", "alpha": 100.0}),
    ("enet_std", Spec(scale="standardize"), {"kind": "enet", "alpha": 1e-3, "l1_ratio": 0.5}),
]


def _cached_arrays(run: Run, stage: str, folds: list[Fold], names: list[str], compute) -> dict:
    """``compute(fold, tasks, grid, missing_names) -> {name: array}``; caches each name per fold."""
    out: dict[str, list[np.ndarray]] = {n: [] for n in names}
    for f in folds:
        ftab, tasks = run.table(f)
        have = {n: run.path(stage, n, f) for n in names}
        missing = [n for n in names if not have[n].exists()]
        if missing:
            t0 = time.perf_counter()
            res = compute(f, tasks, ftab.grid, missing)
            for n in missing:
                np.savez_compressed(have[n], pred=res[n])
            for n in missing:
                run.timing[f"{stage}/{n}"] = run.timing.get(f"{stage}/{n}", 0.0) + (
                    time.perf_counter() - t0
                ) / len(missing)
        for n in names:
            with np.load(have[n]) as z:
                out[n].append(z["pred"])
    return out


def stage_family(run: Run, folds: list[Fold], cfg: dict, boot: int = 500) -> dict:
    """Technique families on the weekly-origin common sample. ``cfg['parts']`` selects which of
    ``tab, stats, nn, optuna`` to compute in this call (parts can run in parallel processes);
    the summary is written when ``summary`` is among them."""
    from agrihungry_ml.research import seqmodels

    parts = set(cfg.get("parts", ["tab", "stats", "nn", "optuna", "summary"]))
    lasts = [run.table(f)[0].last for f in folds]
    preds: dict[str, list[np.ndarray]] = dict(baseline_preds(run, folds))
    if "tab" in parts or "summary" in parts:
        for name, spec, learner in TABULAR_FAMILY:
            t0 = time.perf_counter()
            preds[name] = run.tabular("family", name, spec, learner, folds)
            print(f"family {name} {time.perf_counter() - t0:.0f}s", flush=True)
    stat_names = [f"stat_{m}" for m in seqmodels.STAT_MODELS]
    if "stats" in parts:
        preds.update(
            _cached_arrays(
                run, "family", folds, stat_names,
                lambda f, t, g, miss: {
                    f"stat_{m}": seqmodels.stats_predictions(run.pp, f, t, g, [m])[m]
                    for m in (n[5:] for n in miss)
                },
            )
        )  # fmt: skip
        print("family stats done", flush=True)
    seeds = cfg.get("nn_seeds", [1, 2, 3])
    if "nn" in parts:
        for kind in cfg.get("nn_kinds", ["nhits", "lstm"]):
            nn_names = [f"nn_{kind}_s{s}" for s in seeds]
            preds.update(
                _cached_arrays(
                    run, "family", folds, nn_names,
                    lambda f, t, g, miss, kind=kind: {
                        n: seqmodels.nn_predictions(run.pp, f, t, g, kind, int(n.rsplit("_s", 1)[1]), cfg.get("nn_steps", 400))
                        for n in miss
                    },
                )
            )  # fmt: skip
            print(f"family nn {kind} done", flush=True)
    if "optuna" in parts:
        preds.update(optuna_family(run, folds, cfg))
    if "summary" not in parts:
        return {}
    # summary reads whatever is cached (all parts must have been run before)
    names = (
        stat_names
        + [f"nn_{k}_s{s}" for k in cfg.get("nn_kinds", ["nhits", "lstm"]) for s in seeds]
        + ["lgbm_optuna"]
    )
    for n in names:
        if all(run.path("family", n, f).exists() for f in folds):
            preds[n] = [np.load(run.path("family", n, f))["pred"] for f in folds]
        else:
            print(f"family summary: {n} not available (missing parts)", flush=True)
    grid_preds = {k: with_fallback(v, lasts) for k, v in preds.items()}
    res = {}
    ref = grid_preds["lgbm_l1"]
    for k, v in grid_preds.items():
        res[k] = summarize(
            run, k, v, folds, sample="grid", ref=None if k == "lgbm_l1" else ref, boot=boot
        )
        res[k]["seconds_per_fold_mean"] = round(
            run.timing.get(f"family/{k}", float("nan")) / len(folds), 2
        )
    write_json(run.out / "family.json", res)
    return res


# --- nested Optuna on LightGBM -----------------------------------------------------------------
def _inner_folds(run: Run, outer: Fold) -> list[Fold]:
    from datetime import timedelta

    from agrihungry_ml.research.folds import _add_months

    ts = outer.test_start
    return [
        Fold(f"{outer.name}i1", _add_months(ts, -6), _add_months(ts, -3) - timedelta(days=1)),
        Fold(f"{outer.name}i2", _add_months(ts, -3), ts - timedelta(days=1)),
    ]


def optuna_best(run: Run, outer: Fold, trials: int, seed: int = 115) -> dict:
    """Tune LightGBM on two inner folds that end before the outer fold starts."""
    import optuna

    from agrihungry_ml.research.learners import fit_predict

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    inner = _inner_folds(run, outer)
    fds = [(run.fold_data(Spec(), f), run.table(f)[0]) for f in inner]

    def objective(trial) -> float:
        cfg = {
            "kind": "lgbm",
            "objective": trial.suggest_categorical("objective", ["l1", "huber"]),
            "leaves": trial.suggest_int("leaves", 4, 31),
            "trees": trial.suggest_int("trees", 50, 400, step=50),
            "lr": trial.suggest_float("lr", 0.02, 0.1, log=True),
            "min_child": trial.suggest_int("min_child", 20, 200),
            "colsample": trial.suggest_float("colsample", 0.5, 1.0),
            "l2": trial.suggest_float("l2", 0.1, 10.0, log=True),
        }
        scores = []
        for fd, ftab in fds:
            pred = fd.price(np.nan_to_num(fit_predict(cfg, fd)))
            pred = np.where(np.isfinite(pred) & (pred > 0), pred, ftab.last)
            cells = evalr.cell_table(
                [ftab], [np.clip(pred, ftab.last / 5, ftab.last * 5)], len(run.pp.panel.item_names)
            )
            scores.append(evalr.score(cells))
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return {"kind": "lgbm", **study.best_params, "inner_score": study.best_value}


def optuna_family(run: Run, folds: list[Fold], cfg: dict) -> dict:
    trials = int(cfg.get("optuna_trials", 15))
    if trials <= 0:
        return {}
    out, chosen = [], {}
    for f in folds:
        pth = run.path("family", "lgbm_optuna", f)
        jpth = pth.with_suffix(".json")
        if pth.exists():
            with np.load(pth) as z:
                out.append(z["pred"])
            continue
        t0 = time.perf_counter()
        best = optuna_best(run, f, trials)
        ftab, tasks = run.table(f)
        learner = {k: v for k, v in best.items() if k != "inner_score"}
        p = run.tabular("family_optuna_tmp", f"lgbm_optuna_{f.name}", Spec(), learner, [f])[0]
        np.savez_compressed(pth, pred=p)
        write_json(jpth, best)
        out.append(p)
        chosen[f.name] = best
        run.timing["family/lgbm_optuna"] = (
            run.timing.get("family/lgbm_optuna", 0.0) + time.perf_counter() - t0
        )
        print(f"optuna {f.name} inner {best['inner_score']:.4f}", flush=True)
    return {"lgbm_optuna": out}


# --- ensembles ---------------------------------------------------------------------------------
def stage_ensembles(
    run: Run, folds: list[Fold], family: dict, top_k: int = 3, boot: int = 500
) -> dict:
    """Simple mean / median of the top-k members by CV score (excluding persistence) and a
    persistence blend whose weight is fixed on earlier folds only."""
    lasts = [run.table(f)[0].last for f in folds]
    member_pool = [k for k in family if k not in ("persistence",) and not k.startswith("seasonal")]
    ranked = sorted(member_pool, key=lambda k: family[k]["score"])
    # one representative per technique family (avoid seeds/duplicates dominating the top list)
    seen, tops = set(), []
    for k in ranked:
        fam = k.split("_s")[0] if k.startswith("nn_") else k.split("_")[0]
        if fam in seen:
            continue
        seen.add(fam)
        tops.append(k)
        if len(tops) == top_k:
            break
    preds_all: dict[str, list[np.ndarray]] = {}
    for k in tops:
        preds_all[k] = _load_family(run, folds, k, lasts)
    mean_p = [np.mean([preds_all[k][i] for k in tops], axis=0) for i in range(len(folds))]
    med_p = [np.median([preds_all[k][i] for k in tops], axis=0) for i in range(len(folds))]
    # persistence blend: weight chosen on folds before the current one (fold 1: 0.5)
    tables = [run.table(f)[0] for f in folds]
    blend, weights = [], []
    for i in range(len(folds)):
        if i == 0:
            w = 0.5
        else:
            best_w, best = 0.5, np.inf
            for cand in np.linspace(0, 1, 11):
                err = []
                for j in range(i):
                    m = tables[j].grid
                    p = cand * mean_p[j][m] + (1 - cand) * lasts[j][m]
                    err.append(np.abs(p - tables[j].actual[m]) / tables[j].last[m])
                e = float(np.concatenate(err).mean())
                if e < best:
                    best, best_w = e, float(cand)
            w = best_w
        weights.append(w)
        blend.append(w * mean_p[i] + (1 - w) * lasts[i])
    res = {}
    for name, p in (
        ("ens_mean_top", mean_p),
        ("ens_median_top", med_p),
        ("ens_blend_persistence", blend),
    ):
        res[name] = summarize(run, name, p, folds, sample="grid", boot=boot)
    res["ens_blend_persistence"]["weights_by_fold"] = weights
    res["members"] = tops
    write_json(run.out / "ensembles.json", res)
    for name, p in (
        ("ens_mean_top", mean_p),
        ("ens_median_top", med_p),
        ("ens_blend_persistence", blend),
    ):
        for i, f in enumerate(folds):
            np.savez_compressed(run.path("ensembles", name, f), pred=p[i])
    return res


def _load_family(run: Run, folds: list[Fold], name: str, lasts) -> list[np.ndarray]:
    out = []
    for f, last in zip(folds, lasts, strict=True):
        if name in (
            "rolling_mean_28d",
            "rolling_median_28d",
            "mean_reversion",
            "persistence",
            "seasonal_naive_52w",
        ):
            p = run.baselines(f)[name]
        else:
            with np.load(run.path("family", name, f)) as z:
                p = z["pred"]
        out.append(np.where(np.isnan(p), last, p))
    return out


# --- interval calibration ----------------------------------------------------------------------
def _resid(table: evalr.FoldTable, pred: np.ndarray) -> np.ndarray:
    return np.log(table.actual / pred)


def _past_q(tables, preds, k: int, item: int, h: int, recent: int | None):
    rs = []
    for j in range(max(0, k - recent) if recent else 0, k):
        m = (tables[j].item == item) & (tables[j].h == h)
        rs.append(_resid(tables[j], preds[j])[m])
    return np.concatenate(rs) if rs else np.array([])


def stage_intervals(
    run: Run,
    folds: list[Fold],
    family: dict,
    boot: int = 500,
    spec: Spec | None = None,
    tag: str = "",
) -> dict:
    """Compare native quantile models, empirical-residual quantiles and conformal calibration
    (split, rolling) for the base LightGBM and persistence. Calibration of fold k uses only the
    residuals of folds < k, so fold 1 is not scored."""
    tables = [run.table(f)[0] for f in folds]
    n_items = len(run.pp.panel.item_names)
    point, lo_n, hi_n = run.tabular(
        "interval",
        f"lgbm_l1_q{tag}",
        spec or Spec(),
        BASE_LGBM,
        folds,
        quantiles={"lo": 0.1, "hi": 0.9},
    )
    pers = [t.last for t in tables]
    methods: dict[str, tuple[list, list]] = {}
    for label, pred in (("lgbm", point), ("persistence", pers)):
        emp_lo, emp_hi, cf_all, cf_rec = [], [], [], []
        for k in range(len(folds)):
            lo_e = np.full(len(pred[k]), np.nan)
            hi_e = lo_e.copy()
            lo_a, hi_a, lo_r, hi_r = lo_e.copy(), lo_e.copy(), lo_e.copy(), lo_e.copy()
            for item in range(n_items):
                for h in (1, 7, 14, 28):
                    m = (tables[k].item == item) & (tables[k].h == h)
                    for recent, (a_lo, a_hi) in ((None, (lo_a, hi_a)), (2, (lo_r, hi_r))):
                        r = _past_q(tables, pred, k, item, h, recent)
                        if len(r) < 30:
                            continue
                        n = len(r)
                        q = np.quantile(np.abs(r), min(1.0, np.ceil((n + 1) * 0.8) / n))
                        a_lo[m], a_hi[m] = pred[k][m] * np.exp(-q), pred[k][m] * np.exp(q)
                        if recent is None:
                            lo_e[m] = pred[k][m] * np.exp(np.quantile(r, 0.1))
                            hi_e[m] = pred[k][m] * np.exp(np.quantile(r, 0.9))
            (
                emp_lo.append(lo_e),
                emp_hi.append(hi_e),
                cf_all.append((lo_a, hi_a)),
                cf_rec.append((lo_r, hi_r)),
            )
        methods[f"{label}+empirical_residual"] = (emp_lo, emp_hi)
        methods[f"{label}+conformal_all_folds"] = ([c[0] for c in cf_all], [c[1] for c in cf_all])
        methods[f"{label}+conformal_last2_folds"] = ([c[0] for c in cf_rec], [c[1] for c in cf_rec])
    methods["lgbm+native_quantile"] = ([a.copy() for a in lo_n], [a.copy() for a in hi_n])
    # conformalised quantile regression (CQR): widen the native band by the (1-alpha) quantile of
    # the past nonconformity max(lo - a, a - hi)
    cqr_lo, cqr_hi = [], []
    for k in range(len(folds)):
        lo, hi = lo_n[k].copy(), hi_n[k].copy()
        out_lo, out_hi = np.full(len(lo), np.nan), np.full(len(lo), np.nan)
        for item in range(n_items):
            for h in (1, 7, 14, 28):
                m = (tables[k].item == item) & (tables[k].h == h)
                sc = []
                for j in range(k):
                    mj = (tables[j].item == item) & (tables[j].h == h)
                    lj, uj, aj = (
                        np.minimum(lo_n[j], hi_n[j])[mj],
                        np.maximum(lo_n[j], hi_n[j])[mj],
                        tables[j].actual[mj],
                    )
                    sc.append(np.maximum(lj - aj, aj - uj))
                if not sc:
                    continue
                sc = np.concatenate(sc)
                if len(sc) < 30:
                    continue
                q = np.quantile(sc, min(1.0, np.ceil((len(sc) + 1) * 0.8) / len(sc)))
                out_lo[m], out_hi[m] = np.minimum(lo[m], hi[m]) - q, np.maximum(lo[m], hi[m]) + q
        cqr_lo.append(out_lo), cqr_hi.append(out_hi)
    methods["lgbm+cqr_all_folds"] = (cqr_lo, cqr_hi)
    names_items = run.pp.panel.item_names
    res = {}
    sub = slice(1, None)
    for name, (lo, hi) in methods.items():
        met = evalr.interval_metrics(tables[sub], lo[sub], hi[sub], n_items)
        per_fold = []
        for k in range(1, len(folds)):
            mk = evalr.interval_metrics([tables[k]], [lo[k]], [hi[k]], n_items)
            per_fold.append(
                float(np.mean([v["coverage"] for v in mk.values()])) if mk else float("nan")
            )
        res[name] = {
            "cells": {cell_key(i, h, names_items): v for (i, h), v in met.items()},
            "mean_coverage": float(np.mean([v["coverage"] for v in met.values()])),
            "mean_abs_gap_to_80": float(np.mean([abs(v["coverage"] - 0.8) for v in met.values()])),
            "mean_rel_width": float(np.mean([v["rel_width"] for v in met.values()])),
            "mean_pinball": float(np.mean([v["pinball"] for v in met.values()])),
            "fold_coverage_sd": float(np.nanstd(per_fold, ddof=1)),
            "scored_folds": [f.name for f in folds[1:]],
        }
    write_json(run.out / f"intervals{tag}.json", res)
    return res


# --- external inputs and hypothesis bundles -----------------------------------------------------
BUNDLES: list[tuple[str, str, Spec, dict]] = [
    (
        "wx_short",
        "price + short-term weather (earlier experiment)",
        Spec(extras=("wx_short",)),
        BASE_LGBM,
    ),
    (
        "wx_lagcum",
        "price + delayed/cumulative weather (consumer stations)",
        Spec(extras=("wx_lagcum",)),
        BASE_LGBM,
    ),
    (
        "wx_origin",
        "price + delayed/cumulative weather (production-area stations)",
        Spec(extras=("wx_origin",)),
        BASE_LGBM,
    ),
    (
        "wx_growth",
        "price + production-area growth-phase summary",
        Spec(extras=("wx_growth",)),
        BASE_LGBM,
    ),
    (
        "wx_lag_origin_growth",
        "price + all delayed weather bundles",
        Spec(extras=("wx_lagcum", "wx_origin", "wx_growth")),
        BASE_LGBM,
    ),
    (
        "rel_items",
        "price + related-item KAMIS prices (garlic/green onion; pear/mandarin)",
        Spec(extras=("rel_items",)),
        BASE_LGBM,
    ),
    (
        "search_trend",
        "price + search-trend features (per-fold renormalised)",
        Spec(extras=("search_trend",)),
        BASE_LGBM,
    ),
    ("wh_basic", "price + wholesale level/volume", Spec(extras=("wh_basic",)), BASE_LGBM),
    ("wh_spread", "price + retail-wholesale spread (H3)", Spec(extras=("wh_spread",)), BASE_LGBM),
    ("wh_comp", "price + origin/grade composition (H4)", Spec(extras=("wh_comp",)), BASE_LGBM),
    (
        "wh_all",
        "price + all wholesale bundles",
        Spec(extras=("wh_basic", "wh_spread", "wh_comp")),
        BASE_LGBM,
    ),
    ("H1_crop_calendar", "crop-calendar position (H1)", Spec(crop=True), BASE_LGBM),
    (
        "H2_normal_level",
        "level vs normal / last year / volatility regime (H2)",
        Spec(norm=True),
        BASE_LGBM,
    ),
    ("H5_leadlag", "lead region's recent change (H5)", Spec(extras=("leadlag",)), BASE_LGBM),
    (
        "H6_twostage_hard",
        "change-or-not x size (H6, hard)",
        Spec(),
        {"kind": "twostage", "mode": "hard"},
    ),
    (
        "H6_twostage_soft",
        "change-or-not x size (H6, soft)",
        Spec(),
        {"kind": "twostage", "mode": "soft"},
    ),
    ("rel_items", "related-item prices (KAMIS)", Spec(extras=("rel_items",)), BASE_LGBM),
]


def stage_external(
    run: Run, folds: list[Fold], cfg: dict, boot: int = 500, only: set[str] | None = None
) -> dict:
    """Each bundle against the price-only model, per horizon, same folds and rows."""
    base = run.tabular("external", "base", Spec(), BASE_LGBM, folds)
    tables = [run.table(f)[0] for f in folds]
    n_items = len(run.pp.panel.item_names)
    res: dict = {"base": summarize(run, "base", base, folds, boot=boot)}
    for name, desc, spec, learner in BUNDLES:
        if only and name not in only:
            continue
        try:
            p = run.tabular("external", name, spec, learner, folds)
        except (FileNotFoundError, KeyError) as exc:
            res[name] = {"skipped": f"{type(exc).__name__}: {exc}"}
            print(f"external {name} skipped: {exc}", flush=True)
            continue
        s = summarize(run, name, p, folds, boot=boot, ref=base)
        s["description"] = desc
        s["by_h"] = {}
        for h in (1, 7, 14, 28):
            b = evalr.paired_bootstrap(tables, p, base, n_items, "all", boot, only_h=h)
            verdict = (
                "supported"
                if b["ci95"][1] < 1
                else ("opposite" if b["ci95"][0] > 1 else "indistinguishable")
            )
            s["by_h"][str(h)] = {**b, "verdict": verdict}
        res[name] = s
        print(
            f"external {name}: score {s['score']:.4f} (base {res['base']['score']:.4f})", flush=True
        )
    write_json(run.out / "external.json", res)
    return res


# --- sealed final window -------------------------------------------------------------------------
def stage_final(run: Run, cfg: dict, boot: int = 500) -> dict:
    """Score the named candidates once on the sealed window. Candidates come from
    ``[final] candidates`` in the config (decided from search-fold scores before this call)."""
    from agrihungry_ml.research.folds import final_fold

    f = final_fold()
    cands = cfg["final"]["candidates"]
    ftab, tasks = run.table(f)
    grid = ftab.grid
    preds: dict[str, np.ndarray] = {"persistence": ftab.last}
    ref_specs = {name: (spec, learner) for name, _, spec, learner in BUNDLES}
    ref_specs |= {n: (sp, ln) for n, sp, ln in TABULAR_FAMILY}
    ref_specs["base"] = (Spec(), BASE_LGBM)
    members: dict[str, np.ndarray] = {}

    def get(name: str) -> np.ndarray:
        if name in members:
            return members[name]
        from agrihungry_ml.research import seqmodels

        if name in ref_specs:
            spec, learner = ref_specs[name]
            p = run.tabular("final", name, spec, learner, [f])[0]
        elif name.startswith("stat_"):
            p = _final_cached(
                run,
                name,
                f,
                lambda: seqmodels.stats_predictions(run.pp, f, tasks, grid, [name[5:]])[name[5:]],
            )
        elif name.startswith("nn_"):
            kind, seed = name[3:].rsplit("_s", 1)
            p = _final_cached(
                run,
                name,
                f,
                lambda: seqmodels.nn_predictions(
                    run.pp,
                    f,
                    tasks,
                    grid,
                    kind,
                    int(seed),
                    cfg.get("family", {}).get("nn_steps", 400),
                ),
            )
        else:
            raise KeyError(f"unknown final candidate {name}")
        members[name] = np.where(np.isnan(p), ftab.last, p)
        return members[name]

    for name in cands:
        if name.startswith("ens_"):  # ens_mean:a+b+c / ens_median:a+b+c
            kind, rest = name.split(":", 1)
            arr = np.stack([get(m) for m in rest.split("+")])
            preds[name] = arr.mean(axis=0) if kind == "ens_mean" else np.median(arr, axis=0)
        else:
            preds[name] = get(name)
    res = {}
    for name, p in preds.items():
        res[name] = summarize(
            run,
            name,
            [p],
            [f],
            sample="grid",
            boot=boot,
            ref=None if name == "persistence" else [preds["persistence"]],
        )
    write_json(run.out / "final.json", res)
    return res


def _final_cached(run: Run, name: str, f: Fold, compute) -> np.ndarray:
    pth = run.path("final", name, f)
    if pth.exists():
        return np.load(pth)["pred"]
    p = compute()
    np.savez_compressed(pth, pred=p)
    return p


# --- operational cost ----------------------------------------------------------------------------
OPS_CANDIDATES = ["persistence", "lgbm_l1", "lgbm_l1+quantiles", "lgbm_optuna_cfg", "xgb_l1", "cat_l1", "ridge_std", "enet_std",
                  "stat_ets", "stat_arima", "stat_theta", "stat_mstl", "nn_nhits", "nn_lstm"]  # fmt: skip


def ops_one(run: Run, name: str, cfg: dict) -> dict:
    """Wall time of one *daily batch* for a candidate on the last search fold's information date
    (all series, all four horizons): feature build + fit + predict. Run with few threads and,
    for the networks, without the GPU to mimic the CPU-only server."""
    from agrihungry_ml.research import seqmodels
    from agrihungry_ml.research.learners import fit_predict

    fold = Fold(
        "OPS",
        run.table(search_folds_last(run))[0].name and search_folds_last(run).test_start,
        search_folds_last(run).test_end,
    )
    ftab, tasks = run.table(fold)
    t0 = time.perf_counter()
    out: dict = {"candidate": name}
    if name == "persistence":
        out["fit_seconds"] = 0.0
    elif name.startswith("stat_"):
        one = np.zeros(len(tasks), bool)
        cut = np.unique(tasks.cut[ftab.grid])[0]
        one[np.flatnonzero(ftab.grid & (tasks.cut == cut))] = True
        seqmodels.stats_predictions(run.pp, fold, tasks, one, [name[5:]])
        out["fit_seconds"] = round(time.perf_counter() - t0, 2)
        out["note"] = "one cutoff, 28 series, fit+forecast per series (no stored weights)"
    elif name.startswith("nn_"):
        one = np.zeros(len(tasks), bool)
        cut = np.unique(tasks.cut[ftab.grid])[0]
        one[np.flatnonzero(ftab.grid & (tasks.cut == cut))] = True
        seqmodels.nn_predictions(run.pp, fold, tasks, one, name[3:], 1, cfg.get("nn_steps", 400))
        out["fit_seconds"] = round(time.perf_counter() - t0, 2)
        out["note"] = (
            f"{cfg.get('nn_steps', 400)} steps, device={'cpu' if os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' else 'gpu'}"
        )
    else:
        spec, learner = Spec(), BASE_LGBM
        quant = name.endswith("+quantiles")
        key = name.replace("+quantiles", "")
        for n, sp, ln in TABULAR_FAMILY:
            if n == key:
                spec, learner = sp, ln
        fd = run.fold_data(spec, fold)
        out["feature_seconds"] = round(time.perf_counter() - t0, 2)
        t1 = time.perf_counter()
        fit_predict(learner, fd)
        if quant:
            for a in (0.1, 0.9):
                fit_predict({**learner, "objective": "quantile", "alpha": a}, fd)
        out["fit_predict_seconds"] = round(time.perf_counter() - t1, 2)
        out["train_rows"] = int(len(fd.y_tr))
        out["fit_seconds"] = round(time.perf_counter() - t0, 2)
    from agrihungry_ml.models.boosting_compare import peak_memory_mb

    out["peak_memory_mib"] = peak_memory_mb()
    return out


def search_folds_last(run: Run) -> Fold:
    from agrihungry_ml.research.folds import search_folds

    return search_folds()[-1]
