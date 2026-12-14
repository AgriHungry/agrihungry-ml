"""Swappable forecasting models behind ``service-forecast`` (SCRUM-116).

The production path does not know which model produces the numbers. A model is anything with

* ``name``: the ``model_version`` of the artifact and the prefix of the ``batch_key``;
* ``evaluation_id``: the fixed evidence label the v2 header points to;
* ``run(history, base_date=, lag=)``: train on ``history`` and forecast every series for the four
  horizons, returning point / lower / upper per series and horizon (``lower`` and ``upper`` both
  ``None`` for a model without an interval).

``history`` already contains only observations dated ``<= base_date - lag`` (the runner cuts it;
the model never sees a later row). The runner, not the model, validates what comes back
(``service_forecast.check_export``), so a new model cannot weaken the pre-export checks.

Implementations: :class:`LgbmSpreadV1` (default, SCRUM-125: price features plus the
retail-wholesale spread), :class:`LgbmPriceV1` (price features only, which the former falls back
to) and :class:`LgbmPriceV2` (SCRUM-127: price features plus the change over the same span in
earlier years). Adding a model means writing a class like them and registering it in
:data:`MODELS`.
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol

HORIZONS = (1, 7, 14, 28)
MAX_LAST_OBSERVATION_AGE_DAYS = 7  # same rule as Persistence.max_age_days and MeanReversion

# Reasons a model may give for not forecasting a series (the series is then counted as missing).
NO_OBSERVATION = "NO_OBSERVATION_BY_CUTOFF"
LAST_OBSERVATION_OLD = "LAST_OBSERVATION_OLDER_THAN_LIMIT"
TOO_FEW_OBSERVATIONS = "TOO_FEW_OBSERVATIONS_IN_28D"
NO_MODEL_FOR_HORIZON = "NO_MODEL_FOR_HORIZON"
SKIP_REASONS = (NO_OBSERVATION, LAST_OBSERVATION_OLD, TOO_FEW_OBSERVATIONS, NO_MODEL_FOR_HORIZON)


@dataclass(frozen=True, order=True)
class SeriesRef:
    """One forecast series: item identity (from the catalog) and region."""

    category_code: str
    product_code: str  # catalog ``item_code``
    variety_code: str  # catalog ``kind_code``
    grade_code: str  # catalog ``rank_code``
    unit: str
    source_region_code: str
    item_key: str  # catalog ``key`` (internal, e.g. onion)


@dataclass(frozen=True)
class Forecast:
    point: float
    lower: float | None = None
    upper: float | None = None


@dataclass
class ModelOutput:
    forecasts: dict[SeriesRef, dict[int, Forecast]]
    skipped: dict[SeriesRef, str]  # series without a forecast -> one of SKIP_REASONS
    info: dict[str, Any]  # goes to the artifact's ``model`` section
    interval: dict[str, Any] | None  # ``interval`` section; ``None`` = the model has no interval


class ServiceModel(Protocol):
    name: str
    evaluation_id: str

    def run(
        self,
        history: Mapping[SeriesRef, Sequence[tuple[date, float]]],
        *,
        base_date: date,
        lag: int,
    ) -> ModelOutput: ...


# --- lgbm-price-v1 -------------------------------------------------------------------------

# Fixed configuration: the one SCRUM-115 selected on its tuning window (2024-11-30..2025-11-29,
# price features only), see docs/scrum115-boosting-candidate.md section 4
# (`leaves7_trees100_l1_full`, score 0.9736). Nothing is tuned here; the values are constants
# so a run is reproducible.
# Threads are fixed by BoostingConfig.params (num_threads=4, deterministic=True, row-wise).
LGBM_CONFIG_FIELDS = {
    "num_leaves": 7,
    "n_estimators": 100,
    "objective": "regression_l1",
    "feature_set": "full",
}
LGBM_SEED = 115
LGBM_EVALUATION_ID = "scrum115-boosting-v1-test-20251130-20261129"
LGBM_INTERVAL = {
    "lower_quantile": 0.1,
    "upper_quantile": 0.9,
    "nominal_coverage": 0.8,
    "calibrated": False,
}


@dataclass
class LgbmPriceV1:
    """Price-only LightGBM ``BoostingLogRatio``: point + 10 % / 90 % quantile models.

    Trained once per run on every observation up to the information cutoff (labels are
    ``log(actual / last observation)`` of targets ``<= cutoff``, features are read at
    ``target - h - lag``), pooled over all series, one model per horizon.

    Interval rule (documented in ``docs/service-forecast-contract.md``): the quantile models are
    fitted separately, so the point can fall outside ``[lower, upper]``. In that case the
    interval is widened to contain the point (never narrowed, the point is never moved). Crossed
    quantiles (``lower > upper``) are left as they are and rejected by the pre-export check.
    """

    name: str = "lgbm-price-v1"
    evaluation_id: str = LGBM_EVALUATION_ID
    config_fields: dict[str, Any] = field(default_factory=lambda: dict(LGBM_CONFIG_FIELDS))

    def run(
        self,
        history: Mapping[SeriesRef, Sequence[tuple[date, float]]],
        *,
        base_date: date,
        lag: int,
    ) -> ModelOutput:
        fit = _fit_and_forecast(history, base_date=base_date, lag=lag, fields=self.config_fields)
        info = {
            "name": "lgbm_log_ratio_price_only",
            "description": "LightGBM BoostingLogRatio (SCRUM-115), price features only, "
            "retrained from the whole history up to the cutoff on every run",
            **fit.info,
        }
        return ModelOutput(fit.forecasts, fit.skipped, info, dict(LGBM_INTERVAL))


# --- lgbm-price-v2 -------------------------------------------------------------------------

PRICE_V2_EVALUATION_ID = "scrum127-price-v2-sealed-20260601-20261210"
# h -> k of ``point = last * exp(k * predicted log ratio)``, selected on folds F1-F6 (SCRUM-127).
# With k = 0 the h1 point is the last observation itself; the quantile models are not scaled.
PRICE_V2_SHRINK = {1: 0.0, 7: 1.0, 14: 1.0, 28: 1.0}


@dataclass
class LgbmPriceV2:
    """``lgbm-price-v1`` plus ``seas_chg`` / ``seas_years`` and ``PRICE_V2_SHRINK`` (SCRUM-127).

    Same settings, training samples, abstention and interval rule as ``lgbm-price-v1``; see
    ``models.seasonal_change`` for the two features.
    """

    name: str = "lgbm-price-v2"
    evaluation_id: str = PRICE_V2_EVALUATION_ID
    config_fields: dict[str, Any] = field(default_factory=lambda: dict(LGBM_CONFIG_FIELDS))

    def run(
        self,
        history: Mapping[SeriesRef, Sequence[tuple[date, float]]],
        *,
        base_date: date,
        lag: int,
    ) -> ModelOutput:
        fit = _fit_and_forecast(
            history,
            base_date=base_date,
            lag=lag,
            fields=self.config_fields,
            seasonal=True,
            shrink=PRICE_V2_SHRINK,
        )
        info = {
            "name": "lgbm_log_ratio_price_seasonal",
            "description": "lgbm-price-v1 plus the price change over the same span in earlier "
            "years; the h1 point is the last observation",
            **fit.info,
            "point_shrink_by_horizon": {str(h): k for h, k in PRICE_V2_SHRINK.items()},
        }
        return ModelOutput(fit.forecasts, fit.skipped, info, dict(LGBM_INTERVAL))


# --- shared training and prediction --------------------------------------------------------


@dataclass(frozen=True)
class _Spread:
    """What the spread model needs on top of the price features.

    ``arrays[ref] = (first day, wh_spread, wh_spread_dev)``; a series without an entry has missing
    spread. ``price_only`` are the series that are forecast by the price-only model instead.
    """

    arrays: Mapping[SeriesRef, tuple[date, Any, Any]]
    price_only: frozenset[SeriesRef]

    def values(self, ref: SeriesRef, day: date) -> list[float]:
        entry = self.arrays.get(ref)
        if entry is not None:
            first, spread, deviation = entry
            i = (day - first).days
            if 0 <= i < len(spread):
                return [float(spread[i]), float(deviation[i])]
        return [math.nan, math.nan]


@dataclass(frozen=True)
class _Fit:
    forecasts: dict[SeriesRef, dict[int, Forecast]]
    skipped: dict[SeriesRef, str]
    info: dict[str, Any]  # config, features, training samples, widened points, libraries


def _fit_and_forecast(
    history: Mapping[SeriesRef, Sequence[tuple[date, float]]],
    *,
    base_date: date,
    lag: int,
    fields: Mapping[str, Any],
    spread: _Spread | None = None,
    seasonal: bool = False,
    shrink: Mapping[int, float] | None = None,
) -> _Fit:
    """Train per horizon on everything up to the cutoff and forecast every series.

    Without ``spread`` this is ``lgbm-price-v1``. With it, a second model with the same settings
    and the two spread columns is trained; each series is forecast by one of the two.
    ``seasonal`` (``lgbm-price-v2``, not combined with ``spread``) adds the two earlier-year
    columns; ``shrink`` scales the point log ratio per horizon.
    """
    # Heavy imports only when a model is actually run.
    from agrihungry_ml.models import backtest as bt
    from agrihungry_ml.models import boosting as bo
    from agrihungry_ml.models import boosting_compare as bc
    from agrihungry_ml.models.seasonal_change import SEASONAL_FEATURES, SeasonalChange
    from agrihungry_ml.models.wholesale_spread import SPREAD_FEATURES
    from agrihungry_ml.preprocessing.region_daily import (
        STATUS_TRADED,
        DailyAggregate,
        SeriesKey,
    )

    np, lgb = bo.require_lightgbm()
    cutoff = base_date - timedelta(days=lag)
    cfg = bo.BoostingConfig(seed=LGBM_SEED, **fields)

    keys: dict[SeriesRef, SeriesKey] = {}
    series: dict[SeriesKey, list[DailyAggregate]] = {}
    for ref, points in history.items():
        if any(d > cutoff for d, _ in points):
            raise AssertionError("HISTORY_AFTER_CUTOFF")  # the runner's cut must hold
        key = SeriesKey(
            item_key=ref.item_key,
            country_code=ref.source_region_code,
            category_code=ref.category_code,
            item_code=ref.product_code,
            kind_code=ref.variety_code,
            rank_code=ref.grade_code,
            unit=ref.unit,
        )
        keys[ref] = key
        series[key] = [
            DailyAggregate(key, d, Fraction(p), STATUS_TRADED, 1, 0, 0, ())
            for d, p in sorted(points)
        ]
    ctx = bo.FeatureContext.build(series)
    refs = {key: ref for ref, key in keys.items()}

    if seasonal and spread is not None:
        raise AssertionError("SEASONAL_AND_SPREAD_NOT_COMBINED")
    earlier = SeasonalChange(ctx) if seasonal else None
    models: dict[str, Any] = {}
    if earlier is not None:
        models["price"] = bo.BoostingLogRatio(cfg, intervals=True, extra_features=SEASONAL_FEATURES)
    elif spread is None or spread.price_only:
        models["price"] = bo.BoostingLogRatio(cfg, intervals=True)
    if spread is not None and set(history) - spread.price_only:
        models["spread"] = bo.BoostingLogRatio(cfg, intervals=True, extra_features=SPREAD_FEATURES)

    # One horizon at a time: the training rows of all horizons together are ~4x the memory
    # (SCRUM-121, 166 series). Each horizon's rows and order are the same as in one pass.
    fitted: dict[str, dict[int, dict[str, Any]]] = {name: {} for name in models}
    n_train: dict[int, int] = {}
    first_target = last_target = None
    for h in HORIZONS:
        tasks = bt.make_tasks(series, (h,), lag, date.min, cutoff, date.min)
        if any(t.cutoff >= t.target or t.target > cutoff for t in tasks):
            raise AssertionError("TRAINING_LABEL_NOT_AVAILABLE_AT_CUTOFF")
        for t in tasks:
            first_target = min(first_target or t.target, t.target)
            last_target = max(last_target or t.target, t.target)
        samples = [s for s in bc._features(ctx, tasks) if s is not None]
        del tasks
        if samples:
            labels = [s.label for s in samples]
            for name, model in models.items():
                if name == "spread":
                    rows = [
                        s.vec + spread.values(refs[s.task.key], s.task.cutoff)  # type: ignore[union-attr]
                        for s in samples
                    ]
                elif earlier is not None:
                    rows = [
                        s.vec + earlier.values(s.task.key, s.task.cutoff, s.task.target)
                        for s in samples
                    ]
                else:
                    rows = [s.vec for s in samples]
                model.fit({h: (rows, labels)})
                fitted[name].update(model.models or {})
                n_train.update(model.n_train or {})
                del rows
        del samples
    for name, model in models.items():
        model.models, model.n_train = fitted[name], n_train

    # Feature rows of every forecastable series, per horizon and model.
    skipped: dict[SeriesRef, str] = {}
    last_price: dict[SeriesRef, float] = {}
    batch: dict[tuple[str, int], list[tuple[SeriesRef, list[float]]]] = {
        (name, h): [] for name in models for h in HORIZONS
    }
    for ref in sorted(history):
        hist = ctx.histories[keys[ref]].until(cutoff)
        last = hist.last()
        if last is None:
            skipped[ref] = NO_OBSERVATION
        elif (cutoff - last[0]).days > MAX_LAST_OBSERVATION_AGE_DAYS:
            skipped[ref] = LAST_OBSERVATION_OLD
        else:
            feats = [
                bo.build_features(ctx, keys[ref], cutoff, base_date + timedelta(days=h))
                for h in HORIZONS
            ]
            if any(f is None for f in feats):
                skipped[ref] = TOO_FEW_OBSERVATIONS
                continue
            last_price[ref] = feats[0][0]  # type: ignore[index]
            use_price = spread is None or ref in spread.price_only
            extra = [] if use_price else spread.values(ref, cutoff)  # type: ignore[union-attr]
            for h, f in zip(HORIZONS, feats, strict=True):
                row = f[1] + extra  # type: ignore[index]
                if earlier is not None:
                    row += earlier.values(keys[ref], cutoff, base_date + timedelta(days=h))
                batch["price" if use_price else "spread", h].append((ref, row))

    log_ratios: dict[tuple[SeriesRef, int], tuple[float, float, float]] = {}
    unfit = {
        h for model in models.values() for h in HORIZONS if model.predict(h, [], "point") is None
    }
    for (name, h), rows_h in batch.items():
        if h in unfit or not rows_h:
            continue
        vecs = [v for _, v in rows_h]
        point, low, high = (models[name].predict(h, vecs, k) for k in ("point", "q_low", "q_high"))
        for (ref, _), p, lo, hi in zip(rows_h, point, low, high, strict=True):
            log_ratios[(ref, h)] = (p, lo, hi)

    forecasts: dict[SeriesRef, dict[int, Forecast]] = {}
    widened = 0
    for ref in sorted(last_price):
        if unfit:
            skipped[ref] = NO_MODEL_FOR_HORIZON
            continue
        last = last_price[ref]
        per_h: dict[int, Forecast] = {}
        for h in HORIZONS:
            point, low, high = log_ratios[(ref, h)]
            if shrink is not None:
                point *= shrink[h]
            p, lo, hi = (last * math.exp(v) for v in (point, low, high))
            if lo <= hi and not lo <= p <= hi:
                lo, hi = min(lo, p), max(hi, p)
                widened += 1
            per_h[h] = Forecast(p, lo, hi)
        forecasts[ref] = per_h

    features = [bo.ALL_FEATURE_NAMES[i] for i in cfg.columns()]
    if "spread" in models:
        features += list(SPREAD_FEATURES)
    if earlier is not None:
        features += list(SEASONAL_FEATURES)
    info = {
        "config": {**asdict(cfg), "num_threads": cfg.params(cfg.objective)["num_threads"]},
        "config_source": "SCRUM-115 tuning window, docs/scrum115-boosting-candidate.md",
        "features": features,
        "train_samples_by_horizon": {str(h): n for h, n in sorted(n_train.items())},
        "train_label_window": {
            "first_target_date": first_target.isoformat() if first_target else None,
            "last_target_date": last_target.isoformat() if last_target else None,
        },
        "interval_points_widened_to_contain_point": widened,
        "libraries": {"lightgbm": lgb.__version__, "numpy": np.__version__},
    }
    return _Fit(forecasts, skipped, info)


# --- lgbm-spread-v1 ------------------------------------------------------------------------

SPREAD_EVALUATION_ID = "scrum125-spread-cv9-20240301-20260531"
MAX_REUSE_DAYS = 7  # an item's last wholesale price is reused at most this many days
# Trading days an item needs before its spread is used (about ten months). With only the daily
# collector's lookback the model would meet a column it has hardly trained on.
MIN_HISTORY_DAYS = 250
DEFAULT_WHOLESALE_LAG = 1
DEFAULT_MAPPING = Path("config/wholesale_items.json")

# route of a series (``model.wholesale.series_by_route``)
SPREAD_CURRENT = "SPREAD_CURRENT"  # spread model, features of the cutoff
SPREAD_REUSED = "SPREAD_REUSED"  # spread model, the item's last wholesale price (<= 7 days old)
SPREAD_NOT_MAPPED = "SPREAD_NOT_MAPPED"  # spread model, item without wholesale: missing values
PRICE_ONLY_STALE = "PRICE_ONLY_STALE_ITEM"  # price-only model: no feature within 7 days
PRICE_ONLY_SHORT = "PRICE_ONLY_SHORT_HISTORY"  # price-only model: too little wholesale history
PRICE_ONLY_ITEM = (PRICE_ONLY_STALE, PRICE_ONLY_SHORT)
PRICE_ONLY_ALL = "PRICE_ONLY_ALL"  # price-only model for every series (see ``status``)


@dataclass
class LgbmSpreadV1:
    """``lgbm-price-v1`` plus ``wh_spread`` / ``wh_spread_dev`` (SCRUM-125).

    Wholesale problems never fail a run: a missing or unusable file, or no mapped item with a
    price in the last ``MAX_REUSE_DAYS`` days and ``MIN_HISTORY_DAYS`` of history, gives the
    price-only forecast for every series; a single such item gives it for its series. Settlements
    dated after ``min(base_date - wholesale_lag, information cutoff)`` never reach a feature.
    """

    wholesale_csv: Path | None = None
    wholesale_lag: int = DEFAULT_WHOLESALE_LAG
    mapping_path: Path = DEFAULT_MAPPING
    name: str = "lgbm-spread-v1"
    evaluation_id: str = SPREAD_EVALUATION_ID
    config_fields: dict[str, Any] = field(default_factory=lambda: dict(LGBM_CONFIG_FIELDS))

    def run(
        self,
        history: Mapping[SeriesRef, Sequence[tuple[date, float]]],
        *,
        base_date: date,
        lag: int,
    ) -> ModelOutput:
        try:
            spread, wholesale = self._prepare(history, base_date=base_date, lag=lag)
        except Exception as exc:  # noqa: BLE001 - the wholesale input must not fail the batch
            spread = None
            wholesale = {
                "status": f"UNEXPECTED_{type(exc).__name__}",
                "series_by_route": {PRICE_ONLY_ALL: len(history)},
            }
        return self._output(history, base_date, lag, spread, wholesale)

    def fallback_output(
        self,
        history: Mapping[SeriesRef, Sequence[tuple[date, float]]],
        previous: ModelOutput,
        *,
        base_date: date,
        lag: int,
        reason: str,
    ) -> ModelOutput | None:
        """Price-only output after ``previous`` failed a pre-export check, ``None`` when it was
        price-only already."""
        wholesale = previous.info["wholesale"]
        if wholesale["series_by_route"].keys() <= {PRICE_ONLY_ALL}:
            return None
        wholesale = {
            **wholesale,
            "status": f"SPREAD_FAILED_CHECK_{reason}",
            "series_by_route": {PRICE_ONLY_ALL: len(history)},
        }
        return self._output(history, base_date, lag, None, wholesale)

    def _output(self, history, base_date, lag, spread, wholesale) -> ModelOutput:  # type: ignore[no-untyped-def]
        fit = _fit_and_forecast(
            history, base_date=base_date, lag=lag, fields=self.config_fields, spread=spread
        )
        info = {
            "name": "lgbm_log_ratio_price_spread",
            "description": "lgbm-price-v1 plus the retail-wholesale spread of Seoul-Garak "
            "settlements; price-only where the wholesale data is missing or late",
            **fit.info,
            "wholesale": wholesale,
        }
        return ModelOutput(fit.forecasts, fit.skipped, info, dict(LGBM_INTERVAL))

    def _prepare(
        self,
        history: Mapping[SeriesRef, Sequence[tuple[date, float]]],
        *,
        base_date: date,
        lag: int,
    ) -> tuple[_Spread | None, dict[str, Any]]:
        from agrihungry_ml.collection import wholesale_daily as wd
        from agrihungry_ml.models import wholesale_spread as ws

        if self.wholesale_lag < 1:
            raise AssertionError("WHOLESALE_LAG_MUST_BE_POSITIVE")
        cutoff = base_date - timedelta(days=lag)
        delay = max(self.wholesale_lag - lag, 0)
        wholesale_cutoff = cutoff - timedelta(days=delay)
        summary: dict[str, Any] = {
            "status": "OK",
            "lag_days": self.wholesale_lag,
            "cutoff": wholesale_cutoff.isoformat(),
            "max_reuse_days": MAX_REUSE_DAYS,
            "rows_used": 0,
            "lines_skipped": 0,
            "used_rows_sha256": None,
            "items": {},
            "series_by_route": {PRICE_ONLY_ALL: len(history)},
        }
        if self.wholesale_csv is None:
            return None, {**summary, "status": "NOT_PROVIDED"}
        try:
            mapping = wd.load_mapping(self.mapping_path)
        except wd.MappingError as exc:
            return None, {**summary, "status": str(exc)}
        try:
            daily = wd.read_daily_csv(self.wholesale_csv)
        except (OSError, ValueError, csv.Error):
            return None, {**summary, "status": "FILE_UNUSABLE"}
        summary["lines_skipped"] = daily.lines_skipped

        mapped = sorted(
            {r.item_key for r in history if r.item_key in mapping}
            & {k for k, v in mapping.items() if v.use_in_model}
        )
        items: dict[str, Any] = {}
        built: dict[str, Any] = {}
        used_lines: list[str] = []
        for key in mapped:
            rows = daily.rows.get(key, {})
            item = ws.build_item(rows, cutoff=wholesale_cutoff, hold_days=MAX_REUSE_DAYS)
            used_lines += [
                f"{key},{d.isoformat()},{q:.3f},{a:.0f}"
                for d, (q, a) in sorted(rows.items())
                if d <= wholesale_cutoff
            ]
            summary["rows_used"] += item.rows_used
            age = None if item.last_day is None else (wholesale_cutoff - item.last_day).days
            traded = sum(1 for d, (q, _) in rows.items() if d <= wholesale_cutoff and q > 0)
            if age is None or age > MAX_REUSE_DAYS:
                route = PRICE_ONLY_STALE
            elif traded < MIN_HISTORY_DAYS:
                route = PRICE_ONLY_SHORT
            else:
                route = SPREAD_CURRENT if age == 0 else SPREAD_REUSED
            items[key] = {
                "last_day": None if item.last_day is None else item.last_day.isoformat(),
                "age_days": age,
                "history_days": traded,
                "route": route,
            }
            built[key] = item
        summary["used_rows_sha256"] = hashlib.sha256("\n".join(used_lines).encode()).hexdigest()
        summary["items"] = items
        if all(entry["route"] in PRICE_ONLY_ITEM for entry in items.values()):
            for entry in items.values():
                entry["route"] = PRICE_ONLY_ALL
            return None, {**summary, "status": "NO_USABLE_ITEM"}

        arrays: dict[SeriesRef, tuple[date, Any, Any]] = {}
        price_only: set[SeriesRef] = set()
        routes: Counter[str] = Counter()
        for ref, points in history.items():
            entry = items.get(ref.item_key)
            if entry is None:
                routes[SPREAD_NOT_MAPPED] += 1
                continue
            routes[entry["route"]] += 1
            if entry["route"] in PRICE_ONLY_ITEM:
                price_only.add(ref)
            # A price-only item keeps its past spreads as training rows of the spread model.
            item = built[ref.item_key]
            if points and item.last_day is not None:
                arrays[ref] = ws.series_features(sorted(points), item, cutoff=cutoff, delay=delay)
        summary["series_by_route"] = dict(sorted(routes.items()))
        return _Spread(arrays, frozenset(price_only)), summary


MODELS: dict[str, Callable[[], ServiceModel]] = {
    "lgbm-price-v1": LgbmPriceV1,
    "lgbm-price-v2": LgbmPriceV2,
    "lgbm-spread-v1": LgbmSpreadV1,
}
DEFAULT_MODEL = "lgbm-spread-v1"
