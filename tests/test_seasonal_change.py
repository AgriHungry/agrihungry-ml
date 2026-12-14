"""SCRUM-127 earlier-year features (research only): no future information and missing values.
Synthetic data only."""

from __future__ import annotations

import math
from datetime import date, timedelta
from fractions import Fraction

import pytest

from agrihungry_ml.models import boosting as bo
from agrihungry_ml.preprocessing.region_daily import STATUS_TRADED, DailyAggregate, SeriesKey
from agrihungry_ml.research import seasonal_change as sc

CUT = date(2026, 6, 1)


def _key(region: str) -> SeriesKey:
    return SeriesKey("onion", region, "200", "245", "00", "04", "1kg")


def _context(points: dict[str, dict[date, float]]) -> bo.FeatureContext:
    return bo.FeatureContext.build(
        {
            _key(r): [
                DailyAggregate(_key(r), d, Fraction(p), STATUS_TRADED, 1, 0, 0, ())
                for d, p in sorted(v.items())
            ]
            for r, v in points.items()
        }
    )


def _years(ratios: dict[int, float], horizon: int = 28, offset: int = 0) -> dict[date, float]:
    """One pair of observations per past year ``y``: the price moves by ``ratios[y]``."""
    target = CUT + timedelta(days=horizon + 1)
    out = {CUT: 100.0}
    for y, ratio in ratios.items():
        shift = timedelta(days=364 * y - offset)
        out[CUT - shift] = 1000.0
        out[target - shift] = 1000.0 * ratio
    return out


def _values(points: dict[str, dict[date, float]], horizon: int = 28) -> list[float]:
    target = CUT + timedelta(days=horizon + 1)
    return sc.SeasonalChange(_context(points)).values(_key(min(points)), CUT, target)


@pytest.mark.parametrize("years", [(1,), (1, 2), (1, 2, 3), (2,), (3,)])
def test_change_is_the_mean_over_the_years_that_have_both_prices(years: tuple[int, ...]) -> None:
    ratios = {1: 1.1, 2: 1.3, 3: 0.8}
    change, count = _values({"1101": _years({y: ratios[y] for y in years})})
    assert count == len(years)
    assert change == pytest.approx(sum(math.log(ratios[y]) for y in years) / len(years))


def test_without_a_usable_year_the_change_is_missing() -> None:
    for points in (
        {CUT: 100.0},
        _years({1: 2.0}, offset=4),  # 4 days off: outside the 3-day window
        {CUT: 100.0, CUT - timedelta(days=364): 90.0},  # only one end of the span
    ):
        change, count = _values({"1101": points})
        assert math.isnan(change) and count == 0.0
    assert _values({"1101": _years({1: 2.0}, offset=3)})[1] == 1.0


def test_a_year_is_the_median_of_the_item_regions_with_both_prices() -> None:
    points = {r: _years({1: x}) for r, x in (("1101", 1.1), ("2100", 1.2), ("2200", 2.0))}
    points["2300"] = {CUT: 100.0, CUT - timedelta(days=364): 5.0}  # one end only
    for region in points:  # every region of the item gets the same value
        change, _ = sc.SeasonalChange(_context(points)).values(
            _key(region), CUT, CUT + timedelta(days=29)
        )
        assert change == pytest.approx(math.log(1.2))


def test_nothing_after_the_information_cutoff_is_read() -> None:
    past = _years({1: 1.5, 2: 1.5})
    future = {**past, **{CUT + timedelta(days=i): 9999.0 for i in range(1, 60)}}
    assert _values({"1101": past}) == _values({"1101": future})
    # a window reaching past the cutoff is refused, not silently read
    with pytest.raises(AssertionError, match="SEASONAL_WINDOW_AFTER_CUTOFF"):
        sc.SeasonalChange(_context({"1101": future})).values(
            _key("1101"), CUT, CUT + timedelta(days=400)
        )
