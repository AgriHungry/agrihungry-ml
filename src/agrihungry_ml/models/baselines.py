"""Baseline forecasters over a cutoff-bounded history view (offline, pure Python).

Leakage boundary: every forecaster only receives an :class:`AvailableHistory`, which exposes
observations with ``obs_date <= cutoff`` and nothing else. ``cutoff`` is ``base_date - lag``
under the *assumed* availability rule (observation of day d is usable from day d + lag).
Actual historical publication/revision times are unknown, so this is a replay assumption.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from statistics import fmean, median
from typing import Protocol

from agrihungry_ml.preprocessing.region_daily import STATUS_TRADED, DailyAggregate, MarketId


class SeriesHistory:
    """TRADED observations of one series, ordered by date (MISSING days carry no price)."""

    def __init__(self, aggregates: Sequence[DailyAggregate]) -> None:
        traded = [a for a in aggregates if a.status == STATUS_TRADED]
        dates = [a.obs_date for a in traded]
        if dates != sorted(dates) or len(set(dates)) != len(dates):
            raise ValueError("HISTORY_NOT_STRICTLY_ORDERED")
        self.dates: list[date] = dates
        self.prices: list[float] = [float(a.price) for a in traded]  # type: ignore[arg-type]
        self.markets: list[tuple[MarketId, ...]] = [a.markets for a in traded]

    def until(self, cutoff: date) -> AvailableHistory:
        return AvailableHistory(self, cutoff)


class AvailableHistory:
    """Read-only view of a :class:`SeriesHistory` truncated at ``cutoff`` (inclusive)."""

    __slots__ = ("_h", "_n", "cutoff")

    def __init__(self, history: SeriesHistory, cutoff: date) -> None:
        self._h = history
        self._n = bisect_right(history.dates, cutoff)
        self.cutoff = cutoff

    def __len__(self) -> int:
        return self._n

    def last(self) -> tuple[date, float, tuple[MarketId, ...]] | None:
        if self._n == 0:
            return None
        i = self._n - 1
        return self._h.dates[i], self._h.prices[i], self._h.markets[i]

    def window(self, start: date) -> list[float]:
        """Prices with ``start <= obs_date <= cutoff``."""
        lo = bisect_left(self._h.dates, start)
        return self._h.prices[lo : self._n]

    def window_dates(self, start: date) -> list[date]:
        """Dates with ``start <= obs_date <= cutoff`` (same slice as :meth:`window`)."""
        lo = bisect_left(self._h.dates, start)
        return self._h.dates[lo : self._n]

    def nearest(self, day: date, tolerance_days: int) -> float | None:
        """Price of the available observation closest to ``day`` (ties: earlier date)."""
        best: tuple[int, date, float] | None = None
        lo = bisect_left(self._h.dates, day - timedelta(days=tolerance_days))
        hi = min(bisect_right(self._h.dates, day + timedelta(days=tolerance_days)), self._n)
        for i in range(lo, hi):
            cand = (abs((self._h.dates[i] - day).days), self._h.dates[i], self._h.prices[i])
            if best is None or cand[:2] < best[:2]:
                best = cand
        return None if best is None else best[2]


class Forecaster(Protocol):
    name: str

    def predict(self, hist: AvailableHistory, target: date) -> float | None: ...


@dataclass(frozen=True)
class Persistence:
    """Last observed aggregate; abstains if it is older than ``max_age_days`` at cutoff."""

    max_age_days: int = 7
    name: str = "persistence"

    def predict(self, hist: AvailableHistory, target: date) -> float | None:
        last = hist.last()
        if last is None or (hist.cutoff - last[0]).days > self.max_age_days:
            return None
        return last[1]


@dataclass(frozen=True)
class RollingObserved:
    """Mean or median of observed aggregates in the ``window_days`` ending at cutoff.

    Only observed days count (no calendar filling); abstains below ``min_obs``.
    """

    stat: str = "mean"
    window_days: int = 28
    min_obs: int = 3

    @property
    def name(self) -> str:
        return f"rolling_{self.stat}_{self.window_days}d"

    def predict(self, hist: AvailableHistory, target: date) -> float | None:
        values = hist.window(hist.cutoff - timedelta(days=self.window_days - 1))
        if len(values) < self.min_obs:
            return None
        return fmean(values) if self.stat == "mean" else float(median(values))


@dataclass(frozen=True)
class SeasonalNaive:
    """Observation nearest to ``target - lag_days`` (52 weeks) within ``tolerance_days``."""

    lag_days: int = 364
    tolerance_days: int = 3
    name: str = "seasonal_naive_52w"

    def predict(self, hist: AvailableHistory, target: date) -> float | None:
        return hist.nearest(target - timedelta(days=self.lag_days), self.tolerance_days)


@dataclass(frozen=True)
class MeanReversionParams:
    intercept: float
    slope: float
    n_train: int


@dataclass
class MeanReversion:
    """Fitted log-ratio mean reversion toward the rolling observed mean.

    ``log(y / last) = a + b * log(last / rolling_mean)``. ``a``/``b`` are fitted by OLS per
    group (item identity + unit + horizon, pooled over regions) on **training-period targets
    only**. Abstains when persistence or the rolling mean abstains, or the group was not fit.
    """

    persistence: Persistence
    rolling: RollingObserved
    min_train: int = 30
    params: dict[tuple[str, int], MeanReversionParams] | None = None
    name: str = "mean_reversion_fitted"

    def features(self, hist: AvailableHistory, target: date) -> tuple[float, float] | None:
        last = self.persistence.predict(hist, target)
        mean = self.rolling.predict(hist, target)
        if last is None or mean is None:
            return None
        return last, math.log(last / mean)

    def fit(self, samples: dict[tuple[str, int], list[tuple[float, float]]]) -> None:
        """``samples[group] = [(x, y), ...]`` with ``y = log(actual / last)``."""
        params: dict[tuple[str, int], MeanReversionParams] = {}
        for group, pts in samples.items():
            if len(pts) < self.min_train:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            mx, my = fmean(xs), fmean(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            slope = 0.0 if sxx == 0 else sum((x - mx) * (y - my) for x, y in pts) / sxx
            params[group] = MeanReversionParams(my - slope * mx, slope, len(pts))
        self.params = params

    def predict_group(
        self, hist: AvailableHistory, target: date, group: tuple[str, int]
    ) -> float | None:
        if self.params is None:
            raise RuntimeError("MODEL_NOT_FIT")
        p = self.params.get(group)
        feats = self.features(hist, target)
        if p is None or feats is None:
            return None
        last, x = feats
        return last * math.exp(p.intercept + p.slope * x)


@dataclass(frozen=True)
class RidgeParams:
    intercept: float  # mean training label
    coef: tuple[float, ...]  # per standardized feature
    center: tuple[float, ...]
    scale: tuple[float, ...]  # 1.0 for a constant feature
    n_train: int


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (``a`` is small and positive definite)."""
    n = len(b)
    m = [[*row, v] for row, v in zip(a, b, strict=True)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            m[r] = [x - f * y for x, y in zip(m[r], m[col], strict=True)]
    out = [0.0] * n
    for r in range(n - 1, -1, -1):
        out[r] = (m[r][n] - sum(m[r][c] * out[c] for c in range(r + 1, n))) / m[r][r]
    return out


@dataclass
class RidgeLogRatio:
    """Candidate: ridge regression of ``log(y / last)`` on four features.

    Features: ``log(last / rolling_mean)``, ``log(last / mean of the 3 latest observations in
    the rolling window)`` and sin/cos of the target's day of year (known in advance). Fitted per
    group (item identity + unit + horizon, pooled over regions) on training-period targets only.
    It abstains exactly when :class:`MeanReversion` does, so it adds no rows to and removes none
    from the common cohort. ``penalty`` applies to standardized features (not the intercept) and
    is fixed in advance; it is never tuned on the holdout.
    """

    persistence: Persistence
    rolling: RollingObserved
    penalty: float = 1.0
    min_train: int = 30
    params: dict[tuple[str, int], RidgeParams] | None = None
    name: str = "ridge_candidate"

    feature_names = ("dev_mean28", "dev_last3", "target_doy_sin", "target_doy_cos")

    def features(
        self, hist: AvailableHistory, target: date
    ) -> tuple[float, tuple[float, ...]] | None:
        last = self.persistence.predict(hist, target)
        mean = self.rolling.predict(hist, target)
        if last is None or mean is None:
            return None
        recent = hist.window(hist.cutoff - timedelta(days=self.rolling.window_days - 1))[-3:]
        angle = 2 * math.pi * target.timetuple().tm_yday / 365.25
        return last, (
            math.log(last / mean),
            math.log(last / fmean(recent)),
            math.sin(angle),
            math.cos(angle),
        )

    def fit(self, samples: dict[tuple[str, int], list[tuple[tuple[float, ...], float]]]) -> None:
        """``samples[group] = [(x, y), ...]`` with ``y = log(actual / last)``."""
        params: dict[tuple[str, int], RidgeParams] = {}
        k = len(self.feature_names)
        for group, pts in samples.items():
            if len(pts) < self.min_train:
                continue
            columns = list(zip(*(x for x, _ in pts), strict=True))
            center = tuple(fmean(c) for c in columns)
            scale = tuple(
                math.sqrt(fmean((v - mu) ** 2 for v in c)) or 1.0
                for c, mu in zip(columns, center, strict=True)
            )
            my = fmean(y for _, y in pts)
            z = [[(x[j] - center[j]) / scale[j] for j in range(k)] for x, _ in pts]
            gram = [
                [sum(r[i] * r[j] for r in z) + (self.penalty if i == j else 0.0) for j in range(k)]
                for i in range(k)
            ]
            rhs = [sum(r[i] * (y - my) for r, (_, y) in zip(z, pts, strict=True)) for i in range(k)]
            params[group] = RidgeParams(my, tuple(_solve(gram, rhs)), center, scale, len(pts))
        self.params = params

    def predict_group(
        self, hist: AvailableHistory, target: date, group: tuple[str, int]
    ) -> float | None:
        if self.params is None:
            raise RuntimeError("MODEL_NOT_FIT")
        p = self.params.get(group)
        feats = self.features(hist, target)
        if p is None or feats is None:
            return None
        last, x = feats
        z = ((v - mu) / sd for v, mu, sd in zip(x, p.center, p.scale, strict=True))
        return last * math.exp(p.intercept + sum(c * v for c, v in zip(p.coef, z, strict=True)))
