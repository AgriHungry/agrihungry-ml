"""Gradient-boosting forecaster of ``log(actual / last)`` (offline experiment, SCRUM-115).

Same interface family as :class:`~agrihungry_ml.models.baselines.RidgeLogRatio`: features are
computed from an :class:`~agrihungry_ml.models.baselines.AvailableHistory` cut off at the
information cutoff (``base_date - lag``), the label is ``log(actual / last observation)`` and
the model abstains exactly when :class:`~agrihungry_ml.models.baselines.MeanReversion` does
(last observation older than 7 days, or fewer than 3 observations in the 28-day window).

Differences, all deliberate: one model per horizon (not per item group) pooled over every
item and region, with item and region as categorical features; features of the *other*
regions of the same item are read at the same cutoff, so they obey the same leakage boundary.
Besides the point model (squared or absolute error) two quantile models give a 10 %-90 %
interval.

Feature extraction is pure Python. LightGBM and NumPy are runtime dependencies since SCRUM-116
(``service-forecast`` ships in the image) but are still imported only when a model is fit or used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from statistics import fmean, pstdev
from typing import Any

from agrihungry_ml.models.baselines import (
    Persistence,
    RollingObserved,
    SeriesHistory,
)
from agrihungry_ml.models.weather import WEATHER_LOCAL_NAMES, WEATHER_ORIGIN_NAMES
from agrihungry_ml.preprocessing.region_daily import DailyAggregate, SeriesKey

NAN = float("nan")
QUANTILES = (0.1, 0.9)
NOMINAL_COVERAGE = 0.8
DEFAULT_SEED = 115

FEATURE_NAMES = (
    "age_days",  # cutoff - date of the last observation (0..7)
    "dev_mean7",  # log(last / mean of observations in the 7 days ending at cutoff)
    "dev_mean28",  # log(last / mean of observations in 28 days)
    "dev_mean91",  # log(last / mean of observations in 91 days)
    "dev_last3",  # log(last / mean of the 3 latest observations in 28 days)
    "ret_prev_obs",  # log(last / previous observation within 91 days)
    "ret_7d",  # log(last / observation nearest cutoff-7 days, +-3)
    "ret_14d",
    "ret_28d",
    "vol28",  # population std of log prices in 28 days
    "range28",  # log(max / min) in 28 days
    "n_obs28",  # observations in 28 days
    "target_doy_sin",
    "target_doy_cos",
    "target_dow",
    "cross_level",  # log(last / mean of the other regions' last, same item, same cutoff)
    "cross_dev28",  # mean over the other regions of log(their last / their mean28)
    "cross_n",  # other regions that had a usable observation
    "item_id",  # categorical
    "region_id",  # categorical
)
CATEGORICAL = ("item_id", "region_id")
CROSS_FEATURES = ("cross_level", "cross_dev28", "cross_n")
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "full": FEATURE_NAMES,
    "no_cross": tuple(f for f in FEATURE_NAMES if f not in CROSS_FEATURES),
}

# Weather feature columns follow the price columns, so column indexes of the price features are
# the same with and without weather and a price-only run is bit-identical to before.
WEATHER_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "weather_local": (*FEATURE_NAMES, *WEATHER_LOCAL_NAMES),
    "weather_local+origin": (*FEATURE_NAMES, *WEATHER_LOCAL_NAMES, *WEATHER_ORIGIN_NAMES),
}
ALL_FEATURE_NAMES = (*FEATURE_NAMES, *WEATHER_LOCAL_NAMES, *WEATHER_ORIGIN_NAMES)
ALL_FEATURE_SETS = {**FEATURE_SETS, **WEATHER_FEATURE_SETS}

_PERSISTENCE = Persistence()
_ROLLING = RollingObserved("mean")


class BoostingUnavailableError(RuntimeError):
    """The optional ``experiment`` dependency group (LightGBM, NumPy) is not installed."""


def require_lightgbm() -> tuple[Any, Any]:
    """Return ``(numpy, lightgbm)`` or raise :class:`BoostingUnavailableError`."""
    try:
        import lightgbm
        import numpy
    except (ImportError, OSError) as exc:  # OSError: LightGBM cannot load libgomp (slim image)
        raise BoostingUnavailableError(
            "LightGBM/NumPy are not installed (runtime dependencies of this project). "
            "Install with: uv sync --locked"
        ) from exc
    return numpy, lightgbm


def item_group_id(key: SeriesKey) -> str:
    """Item identity + unit, without region (same grouping as ``backtest.item_group``)."""
    ident = f"{key.category_code}-{key.item_code}-{key.kind_code}"
    return f"{key.item_key}/{ident}/rank{key.rank_code}/{key.unit}"


@dataclass(frozen=True)
class FeatureContext:
    """Static lookups for feature extraction. Contains no prices of its own beyond the
    histories it wraps; every price read goes through a cutoff-bounded view."""

    histories: dict[SeriesKey, SeriesHistory]
    item_ids: dict[str, int]
    region_ids: dict[str, int]
    peers: dict[SeriesKey, tuple[SeriesKey, ...]]

    @classmethod
    def build(cls, series: dict[SeriesKey, list[DailyAggregate]]) -> FeatureContext:
        keys = sorted(series)
        items = sorted({item_group_id(k) for k in keys})
        regions = sorted({k.country_code for k in keys})
        by_item: dict[str, list[SeriesKey]] = {}
        for k in keys:
            by_item.setdefault(item_group_id(k), []).append(k)
        return cls(
            histories={k: SeriesHistory(series[k]) for k in keys},
            item_ids={g: i for i, g in enumerate(items)},
            region_ids={r: i for i, r in enumerate(regions)},
            peers={k: tuple(p for p in by_item[item_group_id(k)] if p != k) for k in keys},
        )


def _log_ratio(a: float, b: float | None) -> float:
    return NAN if b is None or b <= 0 or a <= 0 else math.log(a / b)


def build_features(
    ctx: FeatureContext, key: SeriesKey, cutoff: date, target: date
) -> tuple[float, list[float]] | None:
    """``(last, feature vector in FEATURE_NAMES order)`` known at ``cutoff``, or ``None``.

    Reads observations dated ``<= cutoff`` only (own series and the other regions of the same
    item). ``target`` contributes calendar features, which are known in advance, never a price.
    Abstains exactly when ``MeanReversion`` would.
    """
    hist = ctx.histories[key].until(cutoff)
    last = _PERSISTENCE.predict(hist, target)
    mean28 = _ROLLING.predict(hist, target)
    if last is None or mean28 is None:
        return None
    last_date = hist.last()[0]  # type: ignore[index]
    w28 = hist.window(cutoff - timedelta(days=27))
    w7 = hist.window(cutoff - timedelta(days=6))
    w91 = hist.window(cutoff - timedelta(days=90))
    logs28 = [math.log(p) for p in w28]
    angle = 2 * math.pi * target.timetuple().tm_yday / 365.25

    levels: list[float] = []
    devs: list[float] = []
    for peer in ctx.peers[key]:
        view = ctx.histories[peer].until(cutoff)
        peer_last = _PERSISTENCE.predict(view, target)
        if peer_last is None:
            continue
        levels.append(peer_last)
        peer_mean = _ROLLING.predict(view, target)
        if peer_mean is not None:
            devs.append(math.log(peer_last / peer_mean))

    vec = [
        float((cutoff - last_date).days),
        _log_ratio(last, fmean(w7)) if w7 else NAN,
        math.log(last / mean28),
        _log_ratio(last, fmean(w91)) if len(w91) >= 3 else NAN,
        math.log(last / fmean(w28[-3:])),
        _log_ratio(last, w91[-2]) if len(w91) >= 2 else NAN,
        _log_ratio(last, hist.nearest(cutoff - timedelta(days=7), 3)),
        _log_ratio(last, hist.nearest(cutoff - timedelta(days=14), 3)),
        _log_ratio(last, hist.nearest(cutoff - timedelta(days=28), 3)),
        pstdev(logs28) if len(logs28) >= 2 else NAN,
        max(logs28) - min(logs28),
        float(len(w28)),
        math.sin(angle),
        math.cos(angle),
        float(target.weekday()),
        _log_ratio(last, fmean(levels)) if levels else NAN,
        fmean(devs) if devs else NAN,
        float(len(levels)),
        float(ctx.item_ids[item_group_id(key)]),
        float(ctx.region_ids[key.country_code]),
    ]
    return last, vec


@dataclass(frozen=True)
class BoostingConfig:
    """One point in the tuning grid (fixed in advance, see ``boosting_compare.GRID``)."""

    num_leaves: int
    n_estimators: int
    objective: str  # "regression" (squared error) or "regression_l1"
    feature_set: str  # key of FEATURE_SETS
    learning_rate: float = 0.05
    min_child_samples: int = 50
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    bagging_freq: int = 1
    reg_lambda: float = 1.0
    seed: int = DEFAULT_SEED

    def label(self) -> str:
        return (
            f"leaves{self.num_leaves}_trees{self.n_estimators}_"
            f"{'l1' if self.objective == 'regression_l1' else 'l2'}_{self.feature_set}"
        )

    def columns(self) -> list[int]:
        names = ALL_FEATURE_SETS[self.feature_set]
        return [i for i, f in enumerate(ALL_FEATURE_NAMES) if f in names]

    def params(self, objective: str, alpha: float | None = None) -> dict[str, Any]:
        p: dict[str, Any] = {
            "objective": objective,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_freq,
            "lambda_l2": self.reg_lambda,
            "seed": self.seed,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": 4,
            "verbosity": -1,
        }
        if alpha is not None:
            p["alpha"] = alpha
        return p


@dataclass
class BoostingLogRatio:
    """Per-horizon LightGBM models of ``y = log(actual / last)``.

    ``fit(samples)`` takes ``samples[h] = (rows, labels)`` with ``rows`` in FEATURE_NAMES
    order and fits the point model and, with ``intervals``, the 10 % and 90 % quantile models
    on the same rows. ``predict(h, rows)`` returns log-ratios. Labels must already be
    restricted to targets whose information was available at the fit origin (the caller's
    responsibility, checked by ``backtest.leakage_checks``).
    """

    config: BoostingConfig
    intervals: bool = True
    min_train: int = 100
    name: str = "boosting_lgbm"
    models: dict[int, dict[str, Any]] | None = None
    n_train: dict[int, int] | None = None
    # Columns appended after FEATURE_NAMES in every row (price feature sets only), SCRUM-125.
    extra_features: tuple[str, ...] = ()

    def _columns(self) -> list[int]:
        extra = range(len(FEATURE_NAMES), len(FEATURE_NAMES) + len(self.extra_features))
        if extra and self.config.feature_set not in FEATURE_SETS:
            raise ValueError("EXTRA_FEATURES_NEED_A_PRICE_FEATURE_SET")
        return [*self.config.columns(), *extra]

    def fit(self, samples: dict[int, tuple[Sequence[Sequence[float]], Sequence[float]]]) -> None:
        np, lgb = require_lightgbm()
        cols = self._columns()
        cat = [ALL_FEATURE_SETS[self.config.feature_set].index(c) for c in CATEGORICAL]
        names = [ALL_FEATURE_NAMES[i] for i in self.config.columns()] + list(self.extra_features)
        models: dict[int, dict[str, Any]] = {}
        counts: dict[int, int] = {}
        for h, (rows, labels) in sorted(samples.items()):
            counts[h] = len(labels)
            if len(labels) < self.min_train:
                continue
            x = np.asarray(rows, dtype=float)[:, cols]
            y = np.asarray(labels, dtype=float)

            def dataset(x: Any = x, y: Any = y) -> Any:
                return lgb.Dataset(
                    x,
                    label=y,
                    feature_name=names,
                    categorical_feature=cat,
                    free_raw_data=False,
                )

            kinds: dict[str, tuple[str, float | None]] = {"point": (self.config.objective, None)}
            if self.intervals:
                kinds["q_low"] = ("quantile", QUANTILES[0])
                kinds["q_high"] = ("quantile", QUANTILES[1])
            models[h] = {
                kind: lgb.train(
                    self.config.params(obj, alpha),
                    dataset(),
                    num_boost_round=self.config.n_estimators,
                )
                for kind, (obj, alpha) in kinds.items()
            }
        self.models = models
        self.n_train = counts

    def predict(
        self, h: int, rows: Sequence[Sequence[float]], kind: str = "point"
    ) -> list[float] | None:
        """Log-ratio predictions for ``rows``; ``None`` when horizon ``h`` was not fit."""
        if self.models is None:
            raise RuntimeError("MODEL_NOT_FIT")
        group = self.models.get(h)
        if group is None or kind not in group:
            return None
        if not rows:
            return []
        np, _ = require_lightgbm()
        x = np.asarray(rows, dtype=float)[:, self._columns()]
        return [float(v) for v in group[kind].predict(x)]

    def importance(self) -> dict[str, dict[str, float]]:
        """Share of total split gain per feature of each horizon's point model (sums to 1)."""
        out: dict[str, dict[str, float]] = {}
        for h, group in sorted((self.models or {}).items()):
            booster = group["point"]
            gains = booster.feature_importance(importance_type="gain")
            total = float(sum(gains)) or 1.0
            out[str(h)] = {
                n: round(float(g) / total, 4)
                for n, g in zip(booster.feature_name(), gains, strict=True)
            }
        return out


def to_price(last: float, log_ratio: float) -> float:
    return last * math.exp(log_ratio)
