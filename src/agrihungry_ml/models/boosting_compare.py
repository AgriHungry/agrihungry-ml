"""Boosting candidate versus persistence and the existing baselines (offline, SCRUM-115).

Split (calendar, inclusive; all three windows are *target and origin* windows):

* train ``[data start, train_end]``: fit labels for tuning;
* tune ``[train_end + 1, tune_end]``: hyper-parameters and feature set are chosen here;
* test ``[tune_end + 1, test_end]``: scored once, after the configuration is fixed. The final
  model is refit on every label available at the first test origin (train + tune) with the
  chosen configuration, exactly like the existing ``mean_reversion_fitted`` is fit on the
  window that ends one day before the test period.

Everything else follows ``baseline-compare``: targets are observed ``TRADED`` region daily
aggregates, information cutoff = ``base_date - lag``, common-cohort MAE / ``WAPE_V1`` per item
group and horizon, wins/losses and regions better than persistence. The boosting model
abstains exactly when ``mean_reversion_fitted`` does, so the persistence and baseline cells
are the same rows (and numbers) as ``baseline-compare --candidate`` on the same snapshot.
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import Any

from agrihungry_ml import __version__
from agrihungry_ml.models import backtest as bt
from agrihungry_ml.models.baselines import (
    MeanReversion,
    Persistence,
    RollingObserved,
    SeasonalNaive,
)
from agrihungry_ml.models.boosting import (
    DEFAULT_SEED,
    FEATURE_NAMES,
    FEATURE_SETS,
    NOMINAL_COVERAGE,
    QUANTILES,
    BoostingConfig,
    BoostingLogRatio,
    FeatureContext,
    build_features,
    require_lightgbm,
)
from agrihungry_ml.models.validation_coverage import (
    scored_by_series,
    series_coverage,
    train_window_start,
)
from agrihungry_ml.preprocessing.region_daily import (
    RULE_VERSION,
    DailyAggregate,
    SeriesKey,
    aggregate,
)

EXPERIMENT_SCHEMA = 1
EXPERIMENT_ID = "scrum115-boosting-v1"
DEFAULT_TRAIN_END = date(2024, 11, 29)
DEFAULT_TUNE_END = date(2025, 11, 29)
DEFAULT_TEST_END = date(2026, 11, 29)
DEFAULT_HORIZONS = (1, 7, 14, 28)
DEFAULT_LAGS = (1, 3)
MODEL = "boosting_lgbm"
ORIGINAL_REGIONS = ("3211", "3214", "3311", "3511", "3711")  # SCRUM-39 sample regions
MIN_TUNE_CELL = 30  # tuning-window rows a (item group, horizon) cell needs to enter the score

# Tuning grid, fixed before any score was seen (24 configurations).
GRID: tuple[tuple[int, int, str, str], ...] = tuple(
    product((7, 15, 31), (100, 300), ("regression", "regression_l1"), ("full", "no_cross"))
)


@dataclass
class Sample:
    """One forecasting task with the features known at its cutoff."""

    task: bt.Task
    last: float
    vec: list[float]

    @property
    def label(self) -> float:
        return math.log(self.task.actual / self.last)


def _features(ctx: FeatureContext, tasks: Sequence[bt.Task]) -> list[Sample | None]:
    out: list[Sample | None] = []
    for t in tasks:
        f = build_features(ctx, t.key, t.cutoff, t.target)
        out.append(None if f is None else Sample(t, f[0], f[1]))
    return out


def _by_horizon(samples: Sequence[Sample]) -> dict[int, tuple[list[list[float]], list[float]]]:
    out: dict[int, tuple[list[list[float]], list[float]]] = {}
    for s in samples:
        rows, labels = out.setdefault(s.task.horizon, ([], []))
        rows.append(s.vec)
        labels.append(s.label)
    return out


def _predict_all(
    model: BoostingLogRatio, samples: Sequence[Sample], kind: str = "point"
) -> list[float | None]:
    """Log-ratio prediction per sample (``None`` when its horizon has no fitted model)."""
    out: list[float | None] = [None] * len(samples)
    by_h: dict[int, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        by_h[s.task.horizon].append(i)
    for h, idx in by_h.items():
        pred = model.predict(h, [samples[i].vec for i in idx], kind)
        if pred is not None:
            for i, p in zip(idx, pred, strict=True):
                out[i] = p
    return out


def _grid(seed: int) -> list[BoostingConfig]:
    return [
        BoostingConfig(
            num_leaves=leaves, n_estimators=trees, objective=obj, feature_set=fs, seed=seed
        )
        for leaves, trees, obj, fs in GRID
    ]


def _cell_ratios(samples: Sequence[Sample], preds: Sequence[float | None]) -> dict[str, Any]:
    """Boosting / persistence MAE per (item group, horizon) on rows that have a prediction."""
    cells: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
    for s, p in zip(samples, preds, strict=True):
        if p is None:
            continue
        err_b = abs(s.last * math.exp(p) - s.task.actual)
        cells[(bt.item_group(s.task.key), s.task.horizon)].append(
            (err_b, abs(s.last - s.task.actual))
        )
    out: dict[str, Any] = {}
    for (group, h), pairs in sorted(cells.items()):
        mb = fmean(p[0] for p in pairs)
        mp = fmean(p[1] for p in pairs)
        out[f"{group}|h{h}"] = {
            "n": len(pairs),
            "mae_boost_krw": round(mb),
            "mae_persistence_krw": round(mp),
            "ratio": None if mp == 0 else round(mb / mp, 4),
        }
    return out


def _score(cells: dict[str, Any]) -> float | None:
    ratios = [c["ratio"] for c in cells.values() if c["n"] >= MIN_TUNE_CELL and c["ratio"]]
    return fmean(ratios) if ratios else None


def _interval_stats(rows: Sequence[tuple[float, float, float, float]]) -> dict[str, Any]:
    """``(actual, point, lower, upper)`` rows -> coverage of the nominal 80 % interval."""
    n = len(rows)
    if n == 0:
        return {"n": 0, "coverage": None, "below": None, "above": None, "rel_width": None}
    below = sum(1 for a, _, lo, _ in rows if a < lo)
    above = sum(1 for a, _, _, hi in rows if a > hi)
    return {
        "n": n,
        "coverage": round((n - below - above) / n, 4),
        "below_lower": below,
        "above_upper": above,
        "rel_width": round(fmean((hi - lo) / a for a, _, lo, hi in rows), 4),
        "point_inside": round(sum(1 for _, p, lo, hi in rows if lo <= p <= hi) / n, 4),
    }


def _tune(
    ctx: FeatureContext,
    train: list[Sample],
    tune_tasks: list[bt.Task],
    horizons: Sequence[int],
    lag: int,
    train_end: date,
    seed: int,
    *,
    grid: Sequence[BoostingConfig] | None = None,
    featurize: Callable[[Sequence[bt.Task]], list[Sample | None]] | None = None,
) -> tuple[dict[str, Any], BoostingConfig]:
    """Choose a configuration on the tuning window only (labels <= tune_start - lag).

    ``grid`` and ``featurize`` default to the price-only grid and price features; the weather
    experiment passes its own (``boosting_weather_compare``).
    """
    tune_start = train_end + timedelta(days=1)
    label_cutoff = bt.fit_label_cutoff(tune_start, lag)
    fit_samples = [s for s in train if s.task.target <= label_cutoff]
    if any(s.task.cutoff >= s.task.target for s in fit_samples):
        raise AssertionError("TUNE_FEATURE_CUTOFF_NOT_BEFORE_TARGET")
    make = featurize or (lambda tasks: _features(ctx, tasks))
    eval_samples = [s for s in make(tune_tasks) if s is not None]
    by_h = _by_horizon(fit_samples)
    table: list[dict[str, Any]] = []
    best: tuple[float, BoostingConfig, dict[str, Any]] | None = None
    for cfg in grid if grid is not None else _grid(seed):
        model = BoostingLogRatio(cfg, intervals=False)
        model.fit(by_h)
        preds = _predict_all(model, eval_samples)
        cells = _cell_ratios(eval_samples, preds)
        score = _score(cells)
        table.append(
            {
                "config": cfg.label(),
                "score_mean_mae_ratio": None if score is None else round(score, 4),
            }
        )
        if score is not None and (best is None or score < best[0]):
            best = (score, cfg, cells)
    if best is None:
        raise ValueError("TUNING_WINDOW_HAS_NO_SCORABLE_CELLS")
    score, cfg, cells = best

    # Calibration of the quantile models on the tuning window (reported, not tuned).
    model = BoostingLogRatio(cfg, intervals=True)
    model.fit(by_h)
    point = _predict_all(model, eval_samples)
    low = _predict_all(model, eval_samples, "q_low")
    high = _predict_all(model, eval_samples, "q_high")
    rows = [
        (
            s.task.actual,
            s.last * math.exp(p),
            s.last * math.exp(min(lo, hi)),
            s.last * math.exp(max(lo, hi)),
        )
        for s, p, lo, hi in zip(eval_samples, point, low, high, strict=True)
        if p is not None and lo is not None and hi is not None
    ]
    report = {
        "lag_days": lag,
        "window": [tune_start.isoformat(), None],
        "fit_label_cutoff": label_cutoff.isoformat(),
        "fit_samples": len(fit_samples),
        "tune_samples": len(eval_samples),
        "criterion": f"mean over (item group, horizon) cells with >= {MIN_TUNE_CELL} tuning rows "
        "of MAE(boosting) / MAE(persistence); lowest wins, ties keep the first grid entry",
        "grid": table,
        "selected": cfg.label(),
        "selected_score": round(score, 4),
        "selected_cells": cells,
        "interval_on_tuning_window": _interval_stats(rows),
    }
    return report, cfg


def _run_lag(
    series: dict[SeriesKey, list[DailyAggregate]],
    ctx: FeatureContext,
    *,
    tune_end: date,
    test_end: date,
    horizons: Sequence[int],
    lag: int,
    cfg: BoostingConfig,
    train: list[Sample],
) -> dict[str, Any]:
    test_start = tune_end + timedelta(days=1)
    label_cutoff = bt.fit_label_cutoff(test_start, lag)
    fit_samples = [s for s in train if s.task.target <= label_cutoff]
    model = BoostingLogRatio(cfg, intervals=True)
    model.fit(_by_horizon(fit_samples))

    persistence = Persistence()
    roll_mean = RollingObserved("mean")
    roll_median = RollingObserved("median")
    seasonal = SeasonalNaive()
    reversion = MeanReversion(persistence=persistence, rolling=roll_mean)
    mr_train = bt.fit_mean_reversion(
        reversion, series, ctx.histories, horizons, lag, label_cutoff, train_window_start(tune_end)
    )

    tasks = bt.make_tasks(series, horizons, lag, test_start, test_end, test_start)
    if any(t.cutoff < label_cutoff for t in tasks):
        raise AssertionError("TEST_ORIGIN_BEFORE_FIT_LABELS_AVAILABLE")
    names = [
        persistence.name,
        roll_mean.name,
        roll_median.name,
        seasonal.name,
        reversion.name,
        MODEL,
    ]
    feats = _features(ctx, tasks)
    present = [(i, s) for i, s in enumerate(feats) if s is not None]
    samples = [s for _, s in present]
    point = dict(zip((i for i, _ in present), _predict_all(model, samples), strict=True))
    low = dict(zip((i for i, _ in present), _predict_all(model, samples, "q_low"), strict=True))
    high = dict(zip((i for i, _ in present), _predict_all(model, samples, "q_high"), strict=True))

    preds: list[dict[str, float | None]] = []
    bands: list[tuple[float, float] | None] = []
    for i, (t, f) in enumerate(zip(tasks, feats, strict=True)):
        view = ctx.histories[t.key].until(t.cutoff)
        group = (bt.item_group(t.key), t.horizon)
        p_b: float | None = None
        band = None
        if f is not None and point[i] is not None:
            p_b = f.last * math.exp(point[i])  # type: ignore[arg-type]
            lo, hi = low[i], high[i]
            if lo is not None and hi is not None:
                band = (f.last * math.exp(min(lo, hi)), f.last * math.exp(max(lo, hi)))
        preds.append(
            {
                persistence.name: persistence.predict(view, t.target),
                roll_mean.name: roll_mean.predict(view, t.target),
                roll_median.name: roll_median.predict(view, t.target),
                seasonal.name: seasonal.predict(view, t.target),
                reversion.name: reversion.predict_group(view, t.target, group),
                MODEL: p_b,
            }
        )
        bands.append(band)

    common_all = {i for i in range(len(tasks)) if all(preds[i][m] is not None for m in names)}
    cells: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i, t in enumerate(tasks):
        cells[(bt.item_group(t.key), t.horizon)].append(i)
    extra_regions = {k.country_code for k in series} - set(ORIGINAL_REGIONS)
    results: dict[str, dict[str, Any]] = {}
    for (group, h), idx in sorted(cells.items()):
        common = [i for i in idx if i in common_all]
        cell: dict[str, Any] = {
            "targets": len(idx),
            "boosting_predicted": sum(1 for i in idx if preds[i][MODEL] is not None),
            "common": bt._cohort_metrics(common, tasks, preds, names),
            "interval_common": _interval_stats(
                [
                    (tasks[i].actual, preds[i][MODEL], bands[i][0], bands[i][1])  # type: ignore[index,misc]
                    for i in common
                    if bands[i] is not None
                ]
            ),
        }
        if extra_regions:
            sub = [i for i in common if tasks[i].key.country_code in ORIGINAL_REGIONS]
            cell["common_original5"] = bt._cohort_metrics(sub, tasks, preds, names)
            cell["interval_original5"] = _interval_stats(
                [
                    (tasks[i].actual, preds[i][MODEL], bands[i][0], bands[i][1])  # type: ignore[index,misc]
                    for i in sub
                    if bands[i] is not None
                ]
            )
        results.setdefault(group, {})[str(h)] = cell

    train_used = [s.task for s in fit_samples]
    return {
        "lag_days": lag,
        "test_start": test_start.isoformat(),
        "fit_label_cutoff": label_cutoff.isoformat(),
        "boosting_train_samples": {str(h): n for h, n in sorted((model.n_train or {}).items())},
        "mean_reversion_train_targets": len(mr_train),
        "test_tasks": len(tasks),
        "common_rows": len(common_all),
        "leakage_checks": bt.leakage_checks(train_used, tasks, label_cutoff, test_start),
        "test_window_by_horizon": bt.validation_window_by_horizon(
            tasks, horizons, test_start, test_end
        ),
        "scored_by_series": scored_by_series(
            sorted(series), horizons, [(t.key, t.horizon) for t in tasks], common_all
        ),
        "models": names,
        "results": results,
        "results_by_series": bt._results_by_series(
            sorted(series), horizons, tasks, preds, names, common_all
        ),
        "feature_importance_gain_share": model.importance(),
    }


def run_experiment(
    snapshot_dir: Path,
    *,
    train_end: date = DEFAULT_TRAIN_END,
    tune_end: date = DEFAULT_TUNE_END,
    test_end: date = DEFAULT_TEST_END,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    lags: Sequence[int] = DEFAULT_LAGS,
    seed: int = DEFAULT_SEED,
    tune_only: bool = False,
) -> dict[str, Any]:
    """Tune on the tuning window, then (unless ``tune_only``) score the test window once."""
    require_lightgbm()
    if not train_end < tune_end < test_end:
        raise ValueError("SPLIT_DATES_NOT_INCREASING")
    snap = bt.load_snapshot(snapshot_dir)
    series = aggregate(snap.rows)
    ctx = FeatureContext.build(series)
    first = min(a.obs_date for v in series.values() for a in v)
    tune_start = train_end + timedelta(days=1)
    test_start = tune_end + timedelta(days=1)

    runs: list[dict[str, Any]] = []
    tuning: dict[str, Any] | None = None
    cfg: BoostingConfig | None = None
    for lag in lags:
        label_cutoff = bt.fit_label_cutoff(test_start, lag)
        train_tasks = bt.make_tasks(series, horizons, lag, first, label_cutoff, date.min)
        train = [s for s in _features(ctx, train_tasks) if s is not None]
        if cfg is None:  # tune once, on the primary lag
            tune_tasks = bt.make_tasks(series, horizons, lag, tune_start, tune_end, tune_start)
            tuning, cfg = _tune(ctx, train, tune_tasks, horizons, lag, train_end, seed)
            tuning["window"][1] = tune_end.isoformat()
            if tune_only:
                break
        if cfg is None:
            raise AssertionError("CONFIG_NOT_SELECTED")
        runs.append(
            _run_lag(
                series,
                ctx,
                tune_end=tune_end,
                test_end=test_end,
                horizons=horizons,
                lag=lag,
                cfg=cfg,
                train=train,
            )
        )
    after = bt.snapshot_hashes(snapshot_dir)
    if after != snap.file_sha256:
        raise bt.SnapshotError("SNAPSHOT_CHANGED_DURING_RUN")
    np, lgb = require_lightgbm()
    return {
        "experiment_schema": EXPERIMENT_SCHEMA,
        "experiment_id": EXPERIMENT_ID,
        "package_version": __version__,
        "tune_only": tune_only,
        "input": {
            "snapshot_id": snap.snapshot_id,
            "file_sha256": snap.file_sha256,
            "market_rows": len(snap.rows),
            "unchanged_after_run": True,
        },
        "environment": {
            "python": sys.version.split()[0],
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
        },
        "rules": {
            "region_rule_version": RULE_VERSION,
            "target": "observed TRADED region daily median; label log(actual / last observation)",
            "availability_assumption": "observation of day d usable from base date d + lag "
            "(date-level; historical replay assumption)",
            "split": {
                "first_observation": first.isoformat(),
                "train": [first.isoformat(), train_end.isoformat()],
                "tune": [tune_start.isoformat(), tune_end.isoformat()],
                "test": [test_start.isoformat(), test_end.isoformat()],
                "final_fit": "train + tune labels available at the first test origin "
                "(target <= test_start - lag), configuration fixed on the tuning window",
            },
            "horizons_days": list(horizons),
            "primary_lag_days": lags[0],
            "seed": seed,
            "quantiles": list(QUANTILES),
            "nominal_interval_coverage": NOMINAL_COVERAGE,
            "features": list(FEATURE_NAMES),
            "feature_sets": {k: list(v) for k, v in FEATURE_SETS.items()},
            "grid_size": len(GRID),
            "abstention": "exactly like mean_reversion_fitted (last observation <= 7 days old and "
            ">= 3 observations in 28 days)",
        },
        "metric_definitions": bt.METRIC_DEFINITIONS,
        "data": bt.data_summary(series),
        "series_coverage": series_coverage(series, train_end=tune_end, test_end=test_end),
        "tuning": tuning,
        "runs": runs,
    }


def peak_memory_mb() -> float | None:
    """Peak working set of this process in MiB (Windows or POSIX); ``None`` if unknown."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [  # noqa: RUF012
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            kernel = ctypes.windll.kernel32  # type: ignore[attr-defined]
            psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(Counters),
                wintypes.DWORD,
            ]
            handle = kernel.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(counters.PeakWorkingSetSize / 2**20, 1)
            return None
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(peak / (1024 if sys.platform != "darwin" else 2**20), 1)
    except Exception:  # noqa: BLE001 - diagnostics must never fail the run
        return None


def _pct(w: dict[str, Any]) -> str:
    return "n/a" if w["ratio"] is None else f"{w['ratio'] * 100:.2f}"


def _cell(models: dict[str, Any], name: str) -> str:
    m = models[name]
    return "n/a" if m["mae_krw"] is None else f"{m['mae_krw']:,} / {_pct(m['wape_common'])}"


def _cohort_rows(results: dict[str, Any], key: str) -> list[str]:
    lines = [
        "| item group | h | common n | persistence | mean_reversion | boosting | "
        "boosting vs persistence (MAE ratio, W/L/T, regions better) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for group, by_h in results.items():
        for h, cell in by_h.items():
            c = cell.get(key)
            if c is None:
                continue
            if not c["n"]:
                lines.append(f"| {group} | {h} | 0 | EMPTY_SAMPLE | | | |")
                continue
            m = c["models"]
            b = m[MODEL]
            lines.append(
                f"| {group} | {h} | {c['n']} | {_cell(m, 'persistence')} | "
                f"{_cell(m, 'mean_reversion_fitted')} | {_cell(m, MODEL)} | "
                f"{b['rel_mae_vs_persistence']}, {b['wins']}/{b['losses']}/{b['ties']}, "
                f"{b['regions_better']}/{c['regions']} |"
            )
    return lines


def _interval_rows(results: dict[str, Any], key: str) -> list[str]:
    lines = [
        "| item group | h | n | coverage | below lower | above upper | rel. width | point inside |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for group, by_h in results.items():
        for h, cell in by_h.items():
            i = cell.get(key)
            if i is None or not i["n"]:
                continue
            lines.append(
                f"| {group} | {h} | {i['n']} | {i['coverage'] * 100:.1f}% | {i['below_lower']} | "
                f"{i['above_upper']} | {i['rel_width']} | {i['point_inside'] * 100:.1f}% |"
            )
    return lines


def render_markdown(result: dict[str, Any]) -> str:
    inp = result["input"]
    rules = result["rules"]
    out = [
        f"# Boosting candidate vs persistence ({result['experiment_id']})",
        "",
        f"snapshot `{inp['snapshot_id']}` rows {inp['market_rows']:,}; "
        f"lightgbm {result['environment']['lightgbm']}; seed {rules['seed']}; "
        "offline experiment, not a production model.",
        "",
        f"split: train {rules['split']['train']}, tune {rules['split']['tune']}, "
        f"test {rules['split']['test']}. {rules['split']['final_fit']}.",
        "",
    ]
    t = result["tuning"]
    out += [
        "## Tuning window (configuration selection)",
        "",
        f"selected `{t['selected']}` (score {t['selected_score']}: {t['criterion']}).",
        "",
        "| config | score |",
        "| --- | --- |",
    ]
    ranked = sorted(
        (g for g in t["grid"] if g["score_mean_mae_ratio"] is not None),
        key=lambda g: g["score_mean_mae_ratio"],
    )
    out += [f"| {g['config']} | {g['score_mean_mae_ratio']} |" for g in ranked[:5]]
    out += [
        "",
        f"interval on tuning window: {t['interval_on_tuning_window']}",
        "",
        "| tuning cell | n | MAE boosting | MAE persistence | ratio |",
        "| --- | --- | --- | --- | --- |",
    ]
    out += [
        f"| {k} | {c['n']} | {c['mae_boost_krw']:,} | {c['mae_persistence_krw']:,} | {c['ratio']} |"
        for k, c in t["selected_cells"].items()
    ]
    for r in result["runs"]:
        lag = r["lag_days"]
        lc = r["leakage_checks"]
        out += [
            "",
            f"## lag {lag}{' (primary)' if lag == rules['primary_lag_days'] else ' (sensitivity)'}",
            "",
            f"test tasks {r['test_tasks']}, common rows {r['common_rows']}, "
            f"boosting train samples {r['boosting_train_samples']}, leakage ok = {lc['ok']}.",
            "",
            "Cells: MAE (KRW) / WAPE_V1 (%) on the common cohort where every model forecasts.",
            "",
            *_cohort_rows(r["results"], "common"),
        ]
        if any("common_original5" in c for by_h in r["results"].values() for c in by_h.values()):
            out += [
                "",
                "Same rows restricted to the 5 SCRUM-39 regions (3211, 3214, 3311, 3511, 3711):",
                "",
                *_cohort_rows(r["results"], "common_original5"),
            ]
        out += [
            "",
            "Boosting 10%-90% interval on the common cohort (nominal coverage 80%):",
            "",
            *_interval_rows(r["results"], "interval_common"),
        ]
        if any("interval_original5" in c for by_h in r["results"].values() for c in by_h.values()):
            out += [
                "",
                "Interval, 5 SCRUM-39 regions only:",
                "",
                *_interval_rows(r["results"], "interval_original5"),
            ]
        if lag == rules["primary_lag_days"]:
            out += [
                "",
                "Boosting MAE / persistence MAE per series (common rows; <1 is better):",
                "",
            ]
            hs = [str(h) for h in rules["horizons_days"]]
            out += ["| series | " + " | ".join(f"h{h}" for h in hs) + " |"]
            out += ["| --- |" + " --- |" * len(hs)]
            for label, by_h in r["results_by_series"].items():
                cols = []
                for h in hs:
                    c = by_h[h]["common"]
                    cols.append(
                        "-"
                        if not c["n"]
                        else f"{c['models'][MODEL]['rel_mae_vs_persistence']} (n={c['n']})"
                    )
                out.append(f"| {label} | " + " | ".join(cols) + " |")
            out += ["", "Top gain share per horizon (point model):", ""]
            for h, shares in r["feature_importance_gain_share"].items():
                top = sorted(shares.items(), key=lambda kv: -kv[1])[:5]
                out.append(f"- h{h}: " + ", ".join(f"{k} {v}" for k, v in top))
    out.append("")
    return "\n".join(out)
