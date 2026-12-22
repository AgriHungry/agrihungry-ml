"""Boosting with and without past-weather features, same split and criterion (SCRUM-115).

Everything except the weather columns is the SCRUM-115 boosting experiment
(:mod:`boosting_compare`): same split, same availability lag, same abstention, same price
features, same label, same selection criterion and same seed. Two models are tuned and scored:

* ``boosting_lgbm`` -- price features only, the original 24-configuration grid. It must
  reproduce the earlier ``boosting-compare`` numbers (checked by the caller, see the docs);
* ``boosting_lgbm_weather`` -- the same price features plus weather, grid = the same
  ``num_leaves x trees x objective`` combinations over the two added feature bundles
  ``weather_local`` and ``weather_local+origin`` (24 configurations).

The union of both grids is the 48-configuration grid of the experiment; ``tuning.overall``
says which bundle wins on the tuning window. The test window is scored once per model, after
both configurations are fixed. Weather is read only through :class:`WeatherContext`
(days ``<= cutoff``; normals from days ``<= train_end``).
"""

from __future__ import annotations

import hashlib
import math
import sys
from collections import defaultdict
from collections.abc import Sequence
from datetime import date, timedelta
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import Any

from agrihungry_ml import __version__
from agrihungry_ml.models import backtest as bt
from agrihungry_ml.models import boosting_compare as bc
from agrihungry_ml.models.baselines import (
    MeanReversion,
    Persistence,
    RollingObserved,
    SeasonalNaive,
)
from agrihungry_ml.models.boosting import (
    DEFAULT_SEED,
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
from agrihungry_ml.models.weather import (
    COLD_MAX_C,
    HOT_MIN_C,
    PER_WINDOW,
    RAIN_DAY_MM,
    WEATHER_LOCAL_NAMES,
    WEATHER_ORIGIN_NAMES,
    WINDOWS,
    WeatherContext,
)
from agrihungry_ml.preprocessing.region_daily import RULE_VERSION, SeriesKey, aggregate

EXPERIMENT_SCHEMA = 1
EXPERIMENT_ID = "scrum115-boosting-weather-v1"
PRICE_MODEL = bc.MODEL  # "boosting_lgbm": price features only
WEATHER_MODEL = "boosting_lgbm_weather"
WEATHER_BUNDLES = ("weather_local", "weather_local+origin")
WEATHER_GRID = tuple(
    product((7, 15, 31), (100, 300), ("regression", "regression_l1"), WEATHER_BUNDLES)
)


def _weather_grid(seed: int) -> list[BoostingConfig]:
    return [
        BoostingConfig(
            num_leaves=leaves, n_estimators=trees, objective=obj, feature_set=fs, seed=seed
        )
        for leaves, trees, obj, fs in WEATHER_GRID
    ]


def _featurizer(ctx: FeatureContext, wctx: WeatherContext):
    """tasks -> samples whose vector is the price vector followed by the weather vector."""

    def make(tasks: Sequence[bt.Task]) -> list[bc.Sample | None]:
        out: list[bc.Sample | None] = []
        for t in tasks:
            f = build_features(ctx, t.key, t.cutoff, t.target)
            if f is None:
                out.append(None)
                continue
            weather = wctx.vector(t.key.country_code, t.key.item_key, t.cutoff)
            out.append(bc.Sample(t, f[0], [*f[1], *weather]))
        return out

    return make


def _pair_stats(
    idx: list[int],
    tasks: list[bt.Task],
    preds: list[dict[str, float | None]],
    new: str,
    ref: str,
) -> dict[str, Any]:
    """``new`` versus ``ref`` on the same rows (row-level wins, region-level wins, MAE ratio)."""
    if not idx:
        return {"n": 0}
    err_n = {i: abs(preds[i][new] - tasks[i].actual) for i in idx}  # type: ignore[operator]
    err_r = {i: abs(preds[i][ref] - tasks[i].actual) for i in idx}  # type: ignore[operator]
    by_region: dict[str, list[int]] = defaultdict(list)
    for i in idx:
        by_region[tasks[i].key.country_code].append(i)
    mr = fmean(err_r.values())
    return {
        "n": len(idx),
        "mae_ratio": None if mr == 0 else round(fmean(err_n.values()) / mr, 4),
        "wins": sum(1 for i in idx if err_n[i] < err_r[i]),
        "losses": sum(1 for i in idx if err_n[i] > err_r[i]),
        "ties": sum(1 for i in idx if err_n[i] == err_r[i]),
        "regions": len(by_region),
        "regions_better": sum(
            1 for r in by_region.values() if fmean(err_n[i] for i in r) < fmean(err_r[i] for i in r)
        ),
    }


def _weather_share(importance: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Gain share per horizon split into price / local weather / origin weather."""
    local, origin = set(WEATHER_LOCAL_NAMES), set(WEATHER_ORIGIN_NAMES)
    out: dict[str, dict[str, float]] = {}
    for h, shares in importance.items():
        wl = sum(v for k, v in shares.items() if k in local)
        wo = sum(v for k, v in shares.items() if k in origin)
        out[h] = {
            "price": round(1 - wl - wo, 4),
            "weather_local": round(wl, 4),
            "weather_origin": round(wo, 4),
        }
    return out


def _fit(cfg: BoostingConfig, samples: list[bc.Sample]) -> BoostingLogRatio:
    model = BoostingLogRatio(cfg, intervals=True)
    model.fit(bc._by_horizon(samples))
    return model


def _run_lag(
    series: dict[SeriesKey, list],
    ctx: FeatureContext,
    featurize,
    *,
    tune_end: date,
    test_end: date,
    horizons: Sequence[int],
    lag: int,
    cfgs: dict[str, BoostingConfig],
    train: list[bc.Sample],
) -> dict[str, Any]:
    test_start = tune_end + timedelta(days=1)
    label_cutoff = bt.fit_label_cutoff(test_start, lag)
    fit_samples = [s for s in train if s.task.target <= label_cutoff]
    models = {name: _fit(cfg, fit_samples) for name, cfg in cfgs.items()}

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
        *cfgs,
    ]
    feats = featurize(tasks)
    present = [(i, s) for i, s in enumerate(feats) if s is not None]
    samples = [s for _, s in present]
    idx_present = [i for i, _ in present]
    point: dict[str, dict[int, float | None]] = {}
    bands: dict[str, dict[int, tuple[float, float] | None]] = {}
    for name, model in models.items():
        p = dict(zip(idx_present, bc._predict_all(model, samples), strict=True))
        lo = dict(zip(idx_present, bc._predict_all(model, samples, "q_low"), strict=True))
        hi = dict(zip(idx_present, bc._predict_all(model, samples, "q_high"), strict=True))
        point[name] = p
        bands[name] = {}
        for i, f in zip(idx_present, samples, strict=True):
            lo_i, hi_i = lo[i], hi[i]
            bands[name][i] = (
                None
                if lo_i is None or hi_i is None
                else (f.last * math.exp(min(lo_i, hi_i)), f.last * math.exp(max(lo_i, hi_i)))
            )

    preds: list[dict[str, float | None]] = []
    for i, (t, f) in enumerate(zip(tasks, feats, strict=True)):
        view = ctx.histories[t.key].until(t.cutoff)
        group = (bt.item_group(t.key), t.horizon)
        row: dict[str, float | None] = {
            persistence.name: persistence.predict(view, t.target),
            roll_mean.name: roll_mean.predict(view, t.target),
            roll_median.name: roll_median.predict(view, t.target),
            seasonal.name: seasonal.predict(view, t.target),
            reversion.name: reversion.predict_group(view, t.target, group),
        }
        for name in cfgs:
            p = point[name].get(i)
            row[name] = None if f is None or p is None else f.last * math.exp(p)
        preds.append(row)

    common_all = {i for i in range(len(tasks)) if all(preds[i][m] is not None for m in names)}
    cells: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i, t in enumerate(tasks):
        cells[(bt.item_group(t.key), t.horizon)].append(i)
    results: dict[str, dict[str, Any]] = {}
    for (group, h), idx in sorted(cells.items()):
        common = [i for i in idx if i in common_all]
        cell: dict[str, Any] = {
            "targets": len(idx),
            "predicted": {m: sum(1 for i in idx if preds[i][m] is not None) for m in cfgs},
            "common": bt._cohort_metrics(common, tasks, preds, names),
            "weather_vs_price": _pair_stats(common, tasks, preds, WEATHER_MODEL, PRICE_MODEL),
            "interval_common": {
                m: bc._interval_stats(
                    [
                        (tasks[i].actual, preds[i][m], bands[m][i][0], bands[m][i][1])  # type: ignore[index,misc]
                        for i in common
                        if bands[m].get(i) is not None
                    ]
                )
                for m in cfgs
            },
        }
        results.setdefault(group, {})[str(h)] = cell

    by_series = bt._results_by_series(sorted(series), horizons, tasks, preds, names, common_all)
    series_cells: dict[tuple[SeriesKey, int], list[int]] = defaultdict(list)
    for i, t in enumerate(tasks):
        if i in common_all:
            series_cells[(t.key, t.horizon)].append(i)
    for key in sorted(series):
        for h in horizons:
            by_series[key.label()][str(h)]["weather_vs_price"] = _pair_stats(
                series_cells.get((key, h), []), tasks, preds, WEATHER_MODEL, PRICE_MODEL
            )

    importance = models[WEATHER_MODEL].importance()
    train_used = [s.task for s in fit_samples]
    return {
        "lag_days": lag,
        "test_start": test_start.isoformat(),
        "fit_label_cutoff": label_cutoff.isoformat(),
        "train_samples": {
            m: {str(h): n for h, n in sorted((models[m].n_train or {}).items())} for m in models
        },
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
        "results_by_series": by_series,
        "feature_importance_gain_share": {m: models[m].importance() for m in models},
        "weather_gain_share": _weather_share(importance),
        "weather_model_top_features": {
            h: sorted(shares.items(), key=lambda kv: -kv[1])[:8] for h, shares in importance.items()
        },
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_experiment(
    snapshot_dir: Path,
    weather_csv: Path,
    stations_config: Path,
    *,
    train_end: date = bc.DEFAULT_TRAIN_END,
    tune_end: date = bc.DEFAULT_TUNE_END,
    test_end: date = bc.DEFAULT_TEST_END,
    horizons: Sequence[int] = bc.DEFAULT_HORIZONS,
    lags: Sequence[int] = bc.DEFAULT_LAGS,
    seed: int = DEFAULT_SEED,
    tune_only: bool = False,
) -> dict[str, Any]:
    require_lightgbm()
    if not train_end < tune_end < test_end:
        raise ValueError("SPLIT_DATES_NOT_INCREASING")
    snap = bt.load_snapshot(snapshot_dir)
    series = aggregate(snap.rows)
    ctx = FeatureContext.build(series)
    wctx = WeatherContext.from_files(weather_csv, stations_config, normals_end=train_end)
    featurize = _featurizer(ctx, wctx)
    first = min(a.obs_date for v in series.values() for a in v)
    tune_start = train_end + timedelta(days=1)
    test_start = tune_end + timedelta(days=1)

    runs: list[dict[str, Any]] = []
    tuning: dict[str, Any] | None = None
    cfgs: dict[str, BoostingConfig] | None = None
    for lag in lags:
        label_cutoff = bt.fit_label_cutoff(test_start, lag)
        train_tasks = bt.make_tasks(series, horizons, lag, first, label_cutoff, date.min)
        train = [s for s in featurize(train_tasks) if s is not None]
        if cfgs is None:  # tune once, on the primary lag
            tune_tasks = bt.make_tasks(series, horizons, lag, tune_start, tune_end, tune_start)
            price_rep, price_cfg = bc._tune(ctx, train, tune_tasks, horizons, lag, train_end, seed)
            wx_rep, wx_cfg = bc._tune(
                ctx,
                train,
                tune_tasks,
                horizons,
                lag,
                train_end,
                seed,
                grid=_weather_grid(seed),
                featurize=featurize,
            )
            for rep in (price_rep, wx_rep):
                rep["window"][1] = tune_end.isoformat()
            cfgs = {PRICE_MODEL: price_cfg, WEATHER_MODEL: wx_cfg}
            tuning = {
                "price_only": price_rep,
                "weather": wx_rep,
                "overall": {
                    "grid_size": len(bc.GRID) + len(WEATHER_GRID),
                    "best_price_only": [price_rep["selected"], price_rep["selected_score"]],
                    "best_weather": [wx_rep["selected"], wx_rep["selected_score"]],
                    "winner": "weather"
                    if wx_rep["selected_score"] < price_rep["selected_score"]
                    else "price_only",
                },
            }
            if tune_only:
                break
        runs.append(
            _run_lag(
                series,
                ctx,
                featurize,
                tune_end=tune_end,
                test_end=test_end,
                horizons=horizons,
                lag=lag,
                cfgs=cfgs,
                train=train,
            )
        )
    if bt.snapshot_hashes(snapshot_dir) != snap.file_sha256:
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
            "weather_csv_sha256": _sha256(weather_csv),
            "weather_stations_config_sha256": _sha256(stations_config),
            "weather_station_days": {s: len(d) for s, d in sorted(wctx.days.items())},
        },
        "environment": {
            "python": sys.version.split()[0],
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
        },
        "rules": {
            "region_rule_version": RULE_VERSION,
            "target": "observed TRADED region daily median; label log(actual / last observation)",
            "availability_assumption": "price and weather of day d usable from base date d + lag",
            "split": {
                "first_observation": first.isoformat(),
                "train": [first.isoformat(), train_end.isoformat()],
                "tune": [tune_start.isoformat(), tune_end.isoformat()],
                "test": [test_start.isoformat(), test_end.isoformat()],
            },
            "horizons_days": list(horizons),
            "primary_lag_days": lags[0],
            "seed": seed,
            "quantiles": list(QUANTILES),
            "nominal_interval_coverage": NOMINAL_COVERAGE,
            "weather": {
                "windows_days": list(WINDOWS),
                "per_window": list(PER_WINDOW),
                "cold_day": f"daily minimum <= {COLD_MAX_C} C",
                "hot_day": f"daily maximum >= {HOT_MIN_C} C",
                "rain_day": f"precipitation >= {RAIN_DAY_MM} mm",
                "normals": f"day-of-year means over days <= {train_end.isoformat()}, +-7 day "
                "smoothing; anomaly = window value - same-window normal",
                "local_features": list(WEATHER_LOCAL_NAMES),
                "origin_features": list(WEATHER_ORIGIN_NAMES),
                "bundles": list(WEATHER_BUNDLES),
            },
            "abstention": "exactly like mean_reversion_fitted",
        },
        "metric_definitions": bt.METRIC_DEFINITIONS,
        "data": bt.data_summary(series),
        "series_coverage": series_coverage(series, train_end=tune_end, test_end=test_end),
        "tuning": tuning,
        "runs": runs,
    }


# --- markdown -----------------------------------------------------------------------------


def _mw(m: dict[str, Any]) -> str:
    if m["mae_krw"] is None:
        return "n/a"
    w = m["wape_common"]["ratio"]
    return f"{m['mae_krw']:,} / {'n/a' if w is None else f'{w * 100:.2f}'}"


def render_markdown(result: dict[str, Any]) -> str:
    inp, rules = result["input"], result["rules"]
    t = result["tuning"]
    out = [
        f"# Boosting with weather features ({result['experiment_id']})",
        "",
        f"snapshot `{inp['snapshot_id']}` rows {inp['market_rows']:,}; weather csv sha256 "
        f"`{inp['weather_csv_sha256'][:16]}`; lightgbm {result['environment']['lightgbm']}; "
        f"seed {rules['seed']}; offline experiment, not a production model.",
        "",
        f"split: train {rules['split']['train']}, tune {rules['split']['tune']}, "
        f"test {rules['split']['test']}.",
        "",
        "## Tuning window",
        "",
        f"- price only (24 configs): `{t['price_only']['selected']}` score "
        f"{t['price_only']['selected_score']}",
        f"- with weather (24 configs): `{t['weather']['selected']}` score "
        f"{t['weather']['selected_score']}",
        f"- winner over the {t['overall']['grid_size']}-config grid: **{t['overall']['winner']}**",
        f"- tuning-window interval, price only: {t['price_only']['interval_on_tuning_window']}",
        f"- tuning-window interval, weather: {t['weather']['interval_on_tuning_window']}",
        "",
        "| config (weather grid, best 5) | score |",
        "| --- | --- |",
    ]
    ranked = sorted(
        (g for g in t["weather"]["grid"] if g["score_mean_mae_ratio"] is not None),
        key=lambda g: g["score_mean_mae_ratio"],
    )
    out += [f"| {g['config']} | {g['score_mean_mae_ratio']} |" for g in ranked[:5]]
    for r in result["runs"]:
        lag = r["lag_days"]
        out += [
            "",
            f"## lag {lag}{' (primary)' if lag == rules['primary_lag_days'] else ' (sensitivity)'}",
            "",
            f"test tasks {r['test_tasks']}, common rows {r['common_rows']}, "
            f"leakage ok = {r['leakage_checks']['ok']}.",
            "",
            "MAE (KRW) / WAPE_V1 (%) on the common cohort; ratio = MAE / persistence MAE.",
            "",
            "| item group | h | n | persistence | boosting (price) | boosting + weather | "
            "price ratio | weather ratio | weather vs price (ratio, W/L, regions) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for group, by_h in r["results"].items():
            for h, cell in by_h.items():
                c = cell["common"]
                if not c["n"]:
                    out.append(f"| {group} | {h} | 0 | EMPTY_SAMPLE | | | | | |")
                    continue
                m, pw = c["models"], cell["weather_vs_price"]
                out.append(
                    f"| {group} | {h} | {c['n']} | {_mw(m['persistence'])} | {_mw(m[PRICE_MODEL])} "
                    f"| {_mw(m[WEATHER_MODEL])} | {m[PRICE_MODEL]['rel_mae_vs_persistence']} | "
                    f"{m[WEATHER_MODEL]['rel_mae_vs_persistence']} | {pw['mae_ratio']}, "
                    f"{pw['wins']}/{pw['losses']}/{pw['ties']}, {pw['regions_better']}/"
                    f"{pw['regions']} |"
                )
        out += [
            "",
            "Regions better than persistence (price / weather) and 10%-90% interval coverage "
            "(price / weather):",
            "",
            "| item group | h | regions better (price) | regions better (weather) | "
            "coverage (price) | coverage (weather) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for group, by_h in r["results"].items():
            for h, cell in by_h.items():
                c = cell["common"]
                if not c["n"]:
                    continue
                m, iv = c["models"], cell["interval_common"]

                def cov(x: dict[str, Any]) -> str:
                    return "n/a" if not x["n"] else f"{x['coverage'] * 100:.1f}%"

                out.append(
                    f"| {group} | {h} | {m[PRICE_MODEL]['regions_better']}/{c['regions']} | "
                    f"{m[WEATHER_MODEL]['regions_better']}/{c['regions']} | "
                    f"{cov(iv[PRICE_MODEL])} | {cov(iv[WEATHER_MODEL])} |"
                )
        if lag == rules["primary_lag_days"]:
            hs = [str(h) for h in rules["horizons_days"]]
            out += [
                "",
                "Per series, weather MAE / price-only MAE (<1: weather better), common rows:",
                "",
                "| series | " + " | ".join(f"h{h}" for h in hs) + " |",
                "| --- |" + " --- |" * len(hs),
            ]
            for label, by_h in r["results_by_series"].items():
                cols = []
                for h in hs:
                    pw = by_h[h]["weather_vs_price"]
                    cols.append("-" if not pw["n"] else f"{pw['mae_ratio']} (n={pw['n']})")
                out.append(f"| {label} | " + " | ".join(cols) + " |")
            out += [
                "",
                "Gain share of the weather model (price / local weather / origin weather):",
                "",
            ]
            for h, s in r["weather_gain_share"].items():
                top = ", ".join(f"{k} {v}" for k, v in r["weather_model_top_features"][h][:5])
                out.append(
                    f"- h{h}: price {s['price']}, local {s['weather_local']}, "
                    f"origin {s['weather_origin']}; top: {top}"
                )
    out.append("")
    return "\n".join(out)
