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

Only one implementation exists today, :class:`LgbmPriceV1`. It is the current default and
**provisional**: the model that finally serves is decided after further experiments. Adding a
model means writing a class like it and registering it in :data:`MODELS`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from fractions import Fraction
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
    ``target - h - lag``), pooled over all series, one model per horizon. Provisional.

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
        # Heavy imports only when a model is actually run.
        from agrihungry_ml.models import backtest as bt
        from agrihungry_ml.models import boosting as bo
        from agrihungry_ml.models import boosting_compare as bc
        from agrihungry_ml.preprocessing.region_daily import (
            STATUS_TRADED,
            DailyAggregate,
            SeriesKey,
        )

        np, lgb = bo.require_lightgbm()
        cutoff = base_date - timedelta(days=lag)
        cfg = bo.BoostingConfig(seed=LGBM_SEED, **self.config_fields)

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

        # One horizon at a time: the training rows of all horizons together are ~4x the memory
        # (SCRUM-121, 166 series). Each horizon's rows and order are the same as in one pass.
        model = bo.BoostingLogRatio(cfg, intervals=True)
        fitted: dict[int, dict[str, Any]] = {}
        n_train: dict[int, int] = {}
        first_target = last_target = None
        for h in HORIZONS:
            tasks = bt.make_tasks(series, (h,), lag, date.min, cutoff, date.min)
            if any(t.cutoff >= t.target or t.target > cutoff for t in tasks):
                raise AssertionError("TRAINING_LABEL_NOT_AVAILABLE_AT_CUTOFF")
            for t in tasks:
                first_target = min(first_target or t.target, t.target)
                last_target = max(last_target or t.target, t.target)
            model.fit(bc._by_horizon([s for s in bc._features(ctx, tasks) if s is not None]))
            fitted.update(model.models or {})
            n_train.update(model.n_train or {})
            del tasks
        model.models, model.n_train = fitted, n_train

        # Feature rows of every forecastable series, per horizon.
        skipped: dict[SeriesRef, str] = {}
        last_price: dict[SeriesRef, float] = {}
        rows: dict[int, list[tuple[SeriesRef, list[float]]]] = {h: [] for h in HORIZONS}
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
                for h, f in zip(HORIZONS, feats, strict=True):
                    rows[h].append((ref, f[1]))  # type: ignore[index]

        log_ratios: dict[tuple[SeriesRef, int], tuple[float, float, float]] = {}
        unfit = {h for h in HORIZONS if model.predict(h, [], "point") is None}
        for h in HORIZONS:
            if h in unfit or not rows[h]:
                continue
            vecs = [v for _, v in rows[h]]
            point, low, high = (model.predict(h, vecs, k) for k in ("point", "q_low", "q_high"))
            for (ref, _), p, lo, hi in zip(rows[h], point, low, high, strict=True):  # type: ignore[arg-type]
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
                p, lo, hi = (last * math.exp(v) for v in log_ratios[(ref, h)])
                if lo <= hi and not lo <= p <= hi:
                    lo, hi = min(lo, p), max(hi, p)
                    widened += 1
                per_h[h] = Forecast(p, lo, hi)
            forecasts[ref] = per_h

        info = {
            "name": "lgbm_log_ratio_price_only",
            "description": "LightGBM BoostingLogRatio (SCRUM-115), price features only, "
            "retrained from the whole history up to the cutoff on every run",
            "config": {**asdict(cfg), "num_threads": cfg.params(cfg.objective)["num_threads"]},
            "config_source": "SCRUM-115 tuning window, docs/scrum115-boosting-candidate.md",
            "features": [bo.ALL_FEATURE_NAMES[i] for i in cfg.columns()],
            "train_samples_by_horizon": {
                str(h): n for h, n in sorted((model.n_train or {}).items())
            },
            "train_label_window": {
                "first_target_date": first_target.isoformat() if first_target else None,
                "last_target_date": last_target.isoformat() if last_target else None,
            },
            "interval_points_widened_to_contain_point": widened,
            "libraries": {"lightgbm": lgb.__version__, "numpy": np.__version__},
        }
        return ModelOutput(forecasts, skipped, info, dict(LGBM_INTERVAL))


MODELS: dict[str, Callable[[], ServiceModel]] = {"lgbm-price-v1": LgbmPriceV1}
DEFAULT_MODEL = "lgbm-price-v1"
