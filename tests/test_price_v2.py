"""SCRUM-127 ``lgbm-price-v2``: the earlier-year features (no future information, missing
values), the h1 point, the range invariants, determinism and unchanged older models. Synthetic
data only."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from agrihungry_ml.models import boosting as bo
from agrihungry_ml.models import seasonal_change as sc
from agrihungry_ml.models import service_forecast as sf
from agrihungry_ml.models import service_models as sm
from agrihungry_ml.preprocessing.region_daily import STATUS_TRADED, DailyAggregate, SeriesKey
from test_service_forecast import BASE, history_rows, write_csv
from test_spread_model import PRICE_V1_BODY_SHA256, forecast, wholesale_csv

# Body hash of lgbm-spread-v1 on ``history_rows()`` and ``wholesale_csv()``, produced by the code
# before SCRUM-127.
SPREAD_V1_BODY_SHA256 = "05373277160e74e6a2678ed87644df866d086add2b9f3417cfba92b8dabd5299"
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


# --- the model ------------------------------------------------------------------------------


def _load(out: Path) -> dict[str, Any]:
    return json.loads((out / sf.BODY_FILE).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("v2")
    history = write_csv(root / "h.csv", history_rows())
    forecast(history, root / "a", model="lgbm-price-v2")
    forecast(history, root / "b", model="lgbm-price-v2")
    return {"root": root, "history": history, "body": _load(root / "a")}


def test_same_input_and_time_give_byte_identical_files(runs: dict[str, Any]) -> None:
    for name in (sf.BODY_FILE, sf.HEADER_FILE):
        assert (runs["root"] / "a" / name).read_bytes() == (runs["root"] / "b" / name).read_bytes()


def test_header_and_model_section(runs: dict[str, Any]) -> None:
    header = json.loads((runs["root"] / "a" / sf.HEADER_FILE).read_text(encoding="utf-8"))
    assert len(header) == 10
    assert header["batch_key"] == f"lgbm-price-v2-{BASE:%Y%m%d}"
    assert header["evaluation_id"] == sm.PRICE_V2_EVALUATION_ID
    body = runs["body"]
    assert body["model"]["features"] == [*bo.FEATURE_NAMES, *sc.SEASONAL_FEATURES]
    assert body["model"]["point_shrink_by_horizon"] == {"1": 0.0, "7": 1.0, "14": 1.0, "28": 1.0}
    assert body["interval"] == sm.LGBM_INTERVAL


def test_h1_is_the_last_observation_and_the_range_contains_every_point(
    runs: dict[str, Any],
) -> None:
    last: dict[tuple[str, str], tuple[str, float]] = {}
    for region, product, day, price in history_rows():
        if day < BASE.isoformat():
            last[region, product] = max(last.get((region, product), ("", 0.0)), (day, float(price)))
    series = [s for s in runs["body"]["series"] if s["predictions"]]
    assert series
    moved = 0
    for s in series:
        observed = last[s["source_region_code"], s["product_code"]][1]
        for p in s["predictions"]:
            assert 0 < p["lower_bound"] <= p["predicted_price"] <= p["upper_bound"]
            if p["horizon_days"] == 1:
                assert p["predicted_price"] == pytest.approx(observed, abs=1e-4)
            else:
                moved += abs(p["predicted_price"] - observed) > 1e-4
    assert moved  # the other horizons are not scaled to zero


def test_the_older_models_are_unchanged(runs: dict[str, Any]) -> None:
    root, history = runs["root"], runs["history"]
    wholesale = wholesale_csv(root / "wh.csv")
    for model, extra, expected in (
        ("lgbm-price-v1", (), PRICE_V1_BODY_SHA256),
        ("lgbm-spread-v1", ("--wholesale-csv", str(wholesale)), SPREAD_V1_BODY_SHA256),
    ):
        forecast(history, root / model, *extra, model=model)
        assert hashlib.sha256((root / model / sf.BODY_FILE).read_bytes()).hexdigest() == expected
    assert sm.DEFAULT_MODEL == "lgbm-spread-v1"
