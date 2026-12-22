"""Retail-wholesale spread features (``wh_spread``, ``wh_spread_dev``), SCRUM-125.

The one definition used by ``lgbm-spread-v1`` and by the offline research code:

* wholesale price of day ``d`` = volume-weighted price per kg of the settlements of days
  ``(d - 7, d]``;
* ``wh_spread(t) = log(retail last observation at t / wholesale price of day t - delay)``;
* ``wh_spread_dev(t)`` = that value standardized by the mean and standard deviation of the same
  series' spreads on the days used for fitting (at least ``MIN_REFERENCE_DAYS`` of them).

``delay`` is how many days later than the retail price a settlement becomes usable. Every
feature at day ``t`` reads settlements of days ``<= t - delay`` only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

SPREAD_FEATURES = ("wh_spread", "wh_spread_dev")
WINDOW_DAYS = 7
MIN_REFERENCE_DAYS = 51


def trailing_price(quantity: np.ndarray, amount: np.ndarray, window: int = WINDOW_DAYS):
    """Price per kg over the ``window`` days ending at each index (NaN without any trade).

    ``quantity`` / ``amount`` are daily sums on a gap-free day index, 0 (or NaN) on days
    without data.
    """

    def total(x: np.ndarray) -> np.ndarray:
        cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x))])
        lo = np.concatenate([np.zeros(min(window, len(x))), cs[1 : max(len(x) - window + 1, 1)]])
        return cs[1:] - lo

    with np.errstate(all="ignore"):
        return total(amount) / total(quantity)


def spread_and_deviation(
    retail_last: np.ndarray, price: np.ndarray, reference_price: np.ndarray, fit: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(wh_spread, wh_spread_dev)`` of one series on a day index.

    ``price`` is the wholesale price each day's feature sees; ``reference_price`` is the one the
    mean and deviation are estimated from, on the days where ``fit`` is true (the two differ only
    in the research outage simulations).
    """
    with np.errstate(all="ignore"):
        spread = np.log(retail_last / price)
        healthy = np.log(retail_last / reference_price)
        reference = healthy[fit & np.isfinite(healthy)]
        if len(reference) >= MIN_REFERENCE_DAYS:
            mean, std = reference.mean(), reference.std()
        else:
            mean = std = np.nan
        deviation = (spread - mean) / (std if std > 0 else np.nan)
    return spread, deviation


@dataclass(frozen=True)
class ItemWholesale:
    """Daily wholesale price of one item on the day index starting at ``start`` and ending at the
    wholesale cutoff. Settlements after the cutoff are never put into the arrays."""

    start: date
    price: np.ndarray  # trailing 7-day price per kg, NaN without a trade in the window
    last_day: date | None  # latest collected day that has a price, None without one
    rows_used: int
    rows_ignored_after_cutoff: int


def build_item(
    rows: Mapping[date, tuple[float, float]], *, cutoff: date, hold_days: int = 0
) -> ItemWholesale:
    """``rows[day] = (quantity_kg, amount_krw)`` of one item -> arrays up to ``cutoff``.

    Days after the last collected one (at most ``hold_days`` of them) keep its price: a late
    collection reuses the last wholesale price while the retail price stays current.
    """
    used = {d: v for d, v in rows.items() if d <= cutoff}
    ignored = len(rows) - len(used)
    if not used:
        return ItemWholesale(cutoff, np.full(1, np.nan), None, 0, ignored)
    start = min(used)
    n = (cutoff - start).days + 1
    quantity, amount = np.zeros(n), np.zeros(n)
    for day, (q, a) in used.items():
        if day > cutoff:
            raise AssertionError("WHOLESALE_AFTER_CUTOFF")
        quantity[(day - start).days] = q
        amount[(day - start).days] = a
    price = trailing_price(quantity, amount)
    last_day = max((d for d in used if np.isfinite(price[(d - start).days])), default=None)
    if last_day is not None and hold_days > 0:
        i = (last_day - start).days
        price[i + 1 : i + 1 + hold_days] = price[i]
    return ItemWholesale(start, price, last_day, len(used), ignored)


def series_features(
    points: Sequence[tuple[date, float]],
    item: ItemWholesale,
    *,
    cutoff: date,
    delay: int,
    fit_until: date | None = None,
) -> tuple[date, np.ndarray, np.ndarray]:
    """``(first day, spread, deviation)`` of one retail series for every day up to ``cutoff``.

    ``points`` are the retail observations (ascending, all ``<= cutoff``). The feature of day
    ``t`` uses the retail observations ``<= t`` and the wholesale price of day ``t - delay``; the
    standardization uses every day of the series up to ``fit_until`` (default: ``cutoff``, as
    the service model; cross-validation passes the fold's information date).
    """
    if delay < 0:
        raise AssertionError("WHOLESALE_DELAY_NEGATIVE")
    first = points[0][0]
    n = (cutoff - first).days + 1
    retail = np.full(n, np.nan)
    for day, value in points:
        if day > cutoff:
            raise AssertionError("HISTORY_AFTER_CUTOFF")
        retail[(day - first).days] = value
    index = np.maximum.accumulate(np.where(np.isnan(retail), 0, np.arange(n)))
    last = retail[index]
    # wholesale price of day t - delay, on the retail day index
    offset = (first - item.start).days - delay
    position = np.arange(n) + offset
    inside = (position >= 0) & (position < len(item.price))
    price = np.full(n, np.nan)
    price[inside] = item.price[position[inside]]
    fit = np.arange(n) <= (n - 1 if fit_until is None else (fit_until - first).days)
    spread, deviation = spread_and_deviation(last, price, price, fit)
    return first, spread, deviation
