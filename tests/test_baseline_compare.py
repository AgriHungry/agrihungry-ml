"""Deterministic synthetic tests for the region daily aggregate and the baseline backtest."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path

import pytest

from agrihungry_ml.cli import main
from agrihungry_ml.models import backtest as bt
from agrihungry_ml.models import validation_coverage as vc
from agrihungry_ml.models.baselines import (
    MeanReversion,
    Persistence,
    RollingObserved,
    SeasonalNaive,
    SeriesHistory,
)
from agrihungry_ml.preprocessing.region_daily import (
    REQUIRED_COLUMNS,
    STATUS_MISSING,
    STATUS_TRADED,
    AggregationError,
    SeriesKey,
    aggregate,
    exact_median,
)

ITEMS = {
    "onion": ("200", "245", "00", "1kg"),
    "cabbage": ("200", "211", "03", "1포기"),
}


def row(
    day: str,
    price: int | None,
    *,
    item: str = "onion",
    country: str = "3311",
    market: str = "A",
    code: str = "0330001",
    code_status: str = "OFFICIAL_TABLE",
    unit: str | None = None,
    kind: str | None = None,
    rank: str = "04",
    status: str | None = None,
) -> dict[str, str]:
    cat, itm, knd, unt = ITEMS[item]
    if code_status == "UNKNOWN":
        code = ""
    price_status = status or ("VALID" if price is not None else "DASH")
    return {
        "item_key": item,
        "request_country_code": country,
        "request_category_code": cat,
        "request_item_code": itm,
        "request_kind_code": kind or knd,
        "request_rank_code": rank,
        "unit": unit or unt,
        "row_type": "MARKET",
        "date_status": "VALID",
        "obs_date": day,
        "src_marketname": market,
        "market_code": code,
        "market_code_status": code_status,
        "price_status": price_status,
        "price_krw": "" if price is None else str(price),
        "disposition": "OBSERVATION" if price_status == "VALID" else "NULL_PRICE",
    }


def only(series: dict[SeriesKey, list]) -> list:
    assert len(series) == 1
    return next(iter(series.values()))


# --- aggregation ---------------------------------------------------------------------------


def test_exact_median_odd_even_and_half() -> None:
    assert exact_median([3, 1, 2]) == 2
    assert exact_median([933, 5330]) == Fraction(6263, 2)
    assert exact_median([10, 1, 4, 100]) == 7  # robust to the outlier, unlike the mean


def test_unknown_market_included_not_merged() -> None:
    rows = [
        row("2026-07-20", 1000, market="C-유통", code_status="UNKNOWN"),
        row("2026-07-20", 3000, market="C-유통", code="0350401"),  # same name, official
        row("2026-07-21", 1500, market="C-유통", code_status="UNKNOWN"),
    ]
    aggs = only(aggregate(rows))
    assert aggs[0].valid_market_count == 2  # two distinct markets, not merged
    assert aggs[0].unknown_valid_count == 1
    assert aggs[0].price == 2000
    assert aggs[1].price == 1500 and aggs[1].unknown_valid_count == 1  # UNKNOWN-only day kept


def test_dash_excluded_from_median_and_all_dash_is_missing() -> None:
    rows = [
        row("2026-01-02", 1000, market="A"),
        row("2026-01-02", None, market="B", code="0330002"),
        row("2026-01-03", None, market="A"),
        row("2026-01-03", None, market="B", code="0330002"),
    ]
    first, second = only(aggregate(rows))
    assert first.price == 1000 and first.dash_count == 1 and first.status == STATUS_TRADED
    assert second.price is None and second.status == STATUS_MISSING and second.dash_count == 2
    assert second.valid_market_count == 0


def test_no_calendar_filling() -> None:
    aggs = only(aggregate([row("2026-01-02", 1), row("2026-01-09", 2)]))
    assert [a.obs_date.isoformat() for a in aggs] == ["2026-01-02", "2026-01-09"]


@pytest.mark.parametrize(
    ("bad", "code"),
    [
        (row("2026-01-02", 0), "NONPOSITIVE_PRICE"),
        (row("2026-01-02", None, status="VALID"), "VALID_WITHOUT_INTEGER_PRICE"),
        ({**row("2026-01-02", None), "price_krw": "5"}, "DASH_WITH_PRICE"),
        ({**row("2026-01-02", 5), "row_type": "SOURCE_AVERAGE"}, "NOT_MARKET_ROW"),
        ({**row("2026-01-02", 5), "date_status": "OUT_OF_RANGE"}, "DATE_NOT_VALID"),
        ({**row("2026-01-02", 5), "price_status": "ZERO"}, "UNKNOWN_PRICE_STATUS"),
        (row("2026-01-02", 5, unit=" "), "EMPTY_UNIT"),
        ({**row("2026-01-02", 5, code_status="UNKNOWN"), "market_code": "1"}, "UNKNOWN_MARKET"),
    ],
)
def test_invariant_violations_are_refused(bad: dict[str, str], code: str) -> None:
    with pytest.raises(AggregationError, match=code):
        aggregate([bad])


@pytest.mark.parametrize(
    "disposition",
    [
        "QUARANTINE_IDENTITY_MISMATCH",
        "QUARANTINE_UNIT_MISMATCH",
        "QUARANTINE_CONFLICT",
        "QUARANTINE_INVALID_PRICE",
        "DUPLICATE_COLLAPSED",
        "CANDIDATE",
    ],
)
def test_rows_not_accepted_upstream_never_enter_the_median(disposition: str) -> None:
    # market_rows.csv keeps quarantined MARKET rows with a VALID-looking price (e.g. a row whose
    # countyname/kindname did not match the request). Such a price must not be silently merged
    # into the regional median (D17 no inferred merge, D18 median of valid market prices).
    good = row("2026-01-02", 1000, market="A")
    stray = {**row("2026-01-02", 9000, market="X", code="0330009"), "disposition": disposition}
    with pytest.raises(AggregationError, match=f"NOT_ACCEPTED_DISPOSITION:{disposition}"):
        aggregate([good, stray])
    assert only(aggregate([good]))[0].price == 1000


@pytest.mark.parametrize(
    ("price", "disposition", "status"),
    [(1000, "NULL_PRICE", "VALID"), (None, "OBSERVATION", "DASH")],
)
def test_disposition_must_agree_with_price_status(
    price: int | None, disposition: str, status: str
) -> None:
    bad = {**row("2026-01-02", price), "disposition": disposition}
    assert bad["price_status"] == status
    with pytest.raises(AggregationError, match="DISPOSITION_PRICE_STATUS_MISMATCH"):
        aggregate([bad])


def test_missing_column_and_duplicate_market_day_refused() -> None:
    broken = row("2026-01-02", 5)
    del broken["unit"]
    with pytest.raises(AggregationError, match="MISSING_COLUMNS"):
        aggregate([broken])
    with pytest.raises(AggregationError, match="DUPLICATE_MARKET_DAY"):
        aggregate([row("2026-01-02", 5), row("2026-01-02", 5)])
    assert set(REQUIRED_COLUMNS) == set(row("2026-01-02", 1))


def test_units_varieties_grades_and_regions_are_separate_series() -> None:
    rows = [
        row("2026-01-02", 1000),
        row("2026-01-02", 9000, unit="20kg"),
        row("2026-01-02", 1100, kind="01"),
        row("2026-01-02", 1200, rank="05"),
        row("2026-01-02", 1300, country="3511"),
    ]
    series = aggregate(rows)
    assert len(series) == 5
    assert all(len(v) == 1 and v[0].valid_market_count == 1 for v in series.values())
    groups = {bt.item_group(k) for k in series}
    assert len(groups) == 4  # region is not part of the reporting group, unit/kind/rank are


# --- leakage boundary and models ------------------------------------------------------------


def _history(points: dict[str, float]) -> SeriesHistory:
    rows = [row(d, int(p)) for d, p in sorted(points.items())]
    return SeriesHistory(only(aggregate(rows)))


def _daily(start: date, days: int, f) -> dict[str, float]:  # noqa: ANN001
    return {(start + timedelta(days=i)).isoformat(): f(i) for i in range(days)}


def test_available_history_hides_future() -> None:
    h = _history({"2026-01-01": 100, "2026-01-02": 200, "2026-01-05": 900})
    view = h.until(date(2026, 1, 3))
    assert len(view) == 2
    assert view.last()[:2] == (date(2026, 1, 2), 200.0)
    assert view.window(date(2025, 12, 1)) == [100.0, 200.0]
    assert view.nearest(date(2026, 1, 5), 3) == 200.0  # 01-05 exists but is after cutoff
    assert h.until(date(2025, 12, 31)).last() is None


@pytest.mark.parametrize(
    "model",
    [Persistence(), RollingObserved("mean"), RollingObserved("median"), SeasonalNaive()],
    ids=lambda m: m.name,
)
def test_predictions_do_not_depend_on_future_values(model) -> None:  # noqa: ANN001
    base = _daily(date(2025, 1, 1), 500, lambda i: 1000 + (i * 37) % 400)
    cutoff = date(2026, 3, 1)
    target = date(2026, 3, 8)
    perturbed = {d: (p * 50 if d > cutoff.isoformat() else p) for d, p in base.items()}
    a = model.predict(_history(base).until(cutoff), target)
    b = model.predict(_history(perturbed).until(cutoff), target)
    assert a is not None and a == b


def test_persistence_staleness_and_rolling_min_obs() -> None:
    h = _history({"2026-01-01": 100, "2026-01-02": 110})
    assert Persistence(max_age_days=7).predict(h.until(date(2026, 1, 9)), date(2026, 1, 10)) == 110
    assert (
        Persistence(max_age_days=7).predict(h.until(date(2026, 1, 10)), date(2026, 1, 11)) is None
    )
    assert (
        RollingObserved("mean", 28, 3).predict(h.until(date(2026, 1, 9)), date(2026, 1, 10)) is None
    )
    h3 = _history({"2026-01-01": 100, "2026-01-02": 110, "2026-01-20": 400})
    assert (
        RollingObserved("mean", 28, 3).predict(h3.until(date(2026, 1, 20)), date(2026, 2, 1))
        == 610 / 3
    )
    assert (
        RollingObserved("median", 28, 3).predict(h3.until(date(2026, 1, 20)), date(2026, 2, 1))
        == 110
    )
    # window is in calendar days ending at cutoff: 01-01 drops out on 01-29
    assert (
        RollingObserved("mean", 28, 2).predict(h3.until(date(2026, 1, 29)), date(2026, 2, 1)) == 255
    )


def test_seasonal_naive_tolerance_and_tie_prefers_earlier() -> None:
    h = _history({"2025-01-04": 100, "2025-01-08": 300})
    target = date(2026, 1, 5)  # minus 364 days = 2025-01-06
    model = SeasonalNaive(tolerance_days=2)
    assert model.predict(h.until(date(2026, 1, 1)), target) == 100  # both 2 days away
    assert SeasonalNaive(tolerance_days=1).predict(h.until(date(2026, 1, 1)), target) is None


def test_mean_reversion_fit_recovers_line_and_respects_min_train() -> None:
    model = MeanReversion(Persistence(), RollingObserved(), min_train=3)
    pts = [(x / 10, 0.05 - 0.5 * x / 10) for x in range(-5, 6)]
    model.fit({("g", 7): pts, ("small", 7): pts[:2]})
    p = model.params[("g", 7)]
    assert math.isclose(p.intercept, 0.05, abs_tol=1e-12)
    assert math.isclose(p.slope, -0.5, abs_tol=1e-12)
    assert ("small", 7) not in model.params
    with pytest.raises(RuntimeError):
        MeanReversion(Persistence(), RollingObserved()).predict_group(None, date.today(), ("g", 1))  # type: ignore[arg-type]


# --- tasks, split and backtest ---------------------------------------------------------------


def test_make_tasks_alignment_and_missing_targets_not_scored() -> None:
    rows = [
        row("2026-01-01", 100),
        row("2026-01-05", 110),
        row("2026-01-06", None),  # MISSING: no task
        row("2026-01-12", 120),
    ]
    series = aggregate(rows)
    tasks = bt.make_tasks(series, [1, 7], 2, date(2026, 1, 2), date(2026, 1, 31), date(2026, 1, 2))
    got = sorted(
        (t.target.isoformat(), t.horizon, t.base.isoformat(), t.cutoff.isoformat()) for t in tasks
    )
    assert got == [
        ("2026-01-05", 1, "2026-01-04", "2026-01-02"),
        ("2026-01-12", 1, "2026-01-11", "2026-01-09"),
        ("2026-01-12", 7, "2026-01-05", "2026-01-03"),
    ]  # 2026-01-05 h7 dropped: origin before origin_min
    assert all(t.cutoff < t.target for t in tasks)
    with pytest.raises(ValueError):
        bt.make_tasks(series, [0], 1, date(2026, 1, 1), date(2026, 1, 31), date.min)


def _synthetic_rows(perturb_after: date | None = None) -> list[dict[str, str]]:
    rows = []
    start = date(2023, 1, 2)
    for i in range(730):
        d = start + timedelta(days=i)
        if d.weekday() >= 5:
            continue  # weekends: no source rows
        for country, offset in (("3311", 0), ("3511", 50)):
            price = 1000 + offset + (i * 13) % 200
            if perturb_after and d > perturb_after:
                price *= 7
            rows.append(row(d.isoformat(), price, country=country))
            rows.append(row(d.isoformat(), price + 20, country=country, market="B", code="2"))
        if d.month in (10, 11, 12):  # seasonal item with a second unit
            rows.append(row(d.isoformat(), 3000 + (i % 50), item="cabbage"))
    return rows


def test_backtest_fit_ignores_test_period_and_origins_after_train_end() -> None:
    train_end = date(2024, 6, 30)
    kwargs = {"train_end": train_end, "test_end": date(2024, 12, 31), "horizons": (1, 7), "lag": 1}
    clean = bt.run_backtest(aggregate(_synthetic_rows()), **kwargs)
    perturbed = bt.run_backtest(aggregate(_synthetic_rows(perturb_after=train_end)), **kwargs)
    assert clean["fitted_mean_reversion"] == perturbed["fitted_mean_reversion"]
    assert clean["fitted_mean_reversion"]  # something was fit
    assert clean["test_start"] == "2024-07-01"
    assert clean["results"] != perturbed["results"]  # test actuals do matter for evaluation


BOUNDARY_TRAIN_END = date(2024, 7, 3)  # Wednesday; synthetic rows exist on weekdays only
BOUNDARY_HORIZONS = (1, 7)


def _scale_days(
    rows: list[dict[str, str]], days: set[date], factor: int, countries: tuple[str, ...]
) -> list[dict[str, str]]:
    out = []
    for r in rows:
        if date.fromisoformat(r["obs_date"]) in days and r["request_country_code"] in countries:
            r = {**r, "price_krw": str(int(r["price_krw"]) * factor)}
        out.append(r)
    return out


def _fit_and_first_origin(rows: list[dict[str, str]], lag: int):  # noqa: ANN202
    """Fit as the backtest does and forecast from the first test origin."""
    series = aggregate(rows)
    hist = {k: SeriesHistory(v) for k, v in series.items()}
    model = MeanReversion(Persistence(), RollingObserved("mean"))
    first_origin = BOUNDARY_TRAIN_END + timedelta(days=1)
    label_cutoff = bt.fit_label_cutoff(first_origin, lag)
    train = bt.fit_mean_reversion(model, series, hist, BOUNDARY_HORIZONS, lag, label_cutoff)
    view_cutoff = first_origin - timedelta(days=lag)
    preds = {
        (k, h): model.predict_group(
            hist[k].until(view_cutoff), first_origin + timedelta(days=h), (bt.item_group(k), h)
        )
        for k in sorted(hist)
        for h in BOUNDARY_HORIZONS
    }
    return model.params, preds, train, label_cutoff


def test_fit_label_cutoff_semantics_inclusive() -> None:
    first_origin = date(2024, 7, 4)
    assert bt.fit_label_cutoff(first_origin, 1) == date(2024, 7, 3)  # = train_end
    assert bt.fit_label_cutoff(first_origin, 3) == date(2024, 7, 1)  # 07-02, 07-03 unavailable
    with pytest.raises(ValueError):
        bt.fit_label_cutoff(first_origin, 0)


@pytest.mark.parametrize("countries", [("3311",), ("3511",), ("3311", "3511")])
def test_lag3_fit_ignores_labels_unavailable_at_first_origin(countries: tuple[str, ...]) -> None:
    """Training-period labels after first_origin - lag must not influence the fixed fit.

    Independent of run_backtest's own assertions: mutates the last two training days
    (inside the training period, but published after the first test origin under lag 3),
    in one or all regions (the fit pools regions).
    """
    lag = 3
    unavailable = {BOUNDARY_TRAIN_END - timedelta(days=1), BOUNDARY_TRAIN_END}
    clean = _synthetic_rows()
    mutated = _scale_days(clean, unavailable, 7, countries)
    assert mutated != clean
    p0, f0, train0, cutoff = _fit_and_first_origin(clean, lag)
    p1, f1, train1, _ = _fit_and_first_origin(mutated, lag)
    assert cutoff == date(2024, 7, 1)
    assert p0 and p0 == p1  # exact, unrounded parameters
    assert any(v is not None for v in f0.values()) and f0 == f1
    assert max(t.target for t in train0) == cutoff
    assert all(t.cutoff < t.target <= cutoff for t in train0 + train1)
    # through the public entry point as well
    kwargs = {
        "train_end": BOUNDARY_TRAIN_END,
        "test_end": date(2024, 12, 31),
        "horizons": BOUNDARY_HORIZONS,
        "lag": lag,
    }
    a = bt.run_backtest(aggregate(clean), **kwargs)
    b = bt.run_backtest(aggregate(mutated), **kwargs)
    assert a["fit_label_cutoff"] == "2024-07-01"
    assert a["fitted_mean_reversion"] == b["fitted_mean_reversion"]


@pytest.mark.parametrize(
    ("lag", "available_day"),
    [(3, date(2024, 7, 1)), (1, BOUNDARY_TRAIN_END)],
)
def test_available_boundary_label_does_affect_fit(lag: int, available_day: date) -> None:
    """Contrast: the last label available at the first origin is used (inclusive)."""
    clean = _synthetic_rows()
    mutated = _scale_days(clean, {available_day}, 7, ("3311", "3511"))
    p0, _, train, cutoff = _fit_and_first_origin(clean, lag)
    p1, _, _, _ = _fit_and_first_origin(mutated, lag)
    assert cutoff == available_day
    assert any(t.target == available_day for t in train)
    assert p0 != p1


def test_lag1_first_test_day_label_does_not_affect_fit() -> None:
    clean = _synthetic_rows()
    first_origin = BOUNDARY_TRAIN_END + timedelta(days=1)
    mutated = _scale_days(clean, {first_origin}, 7, ("3311", "3511"))
    p0, f0, _, _ = _fit_and_first_origin(clean, 1)
    p1, f1, _, _ = _fit_and_first_origin(mutated, 1)
    assert p0 == p1 and f0 == f1


@pytest.mark.parametrize("lag", [1, 3])
def test_every_test_origin_sees_all_fit_labels(lag: int) -> None:
    series = aggregate(_synthetic_rows())
    result = bt.run_backtest(
        series,
        train_end=BOUNDARY_TRAIN_END,
        test_end=date(2024, 12, 31),
        horizons=BOUNDARY_HORIZONS,
        lag=lag,
    )
    cutoff = date.fromisoformat(result["fit_label_cutoff"])
    test_start = date.fromisoformat(result["test_start"])
    assert cutoff == test_start - timedelta(days=lag)
    tasks = bt.make_tasks(
        series, BOUNDARY_HORIZONS, lag, test_start, date(2024, 12, 31), test_start
    )
    assert tasks and min(t.cutoff for t in tasks) == cutoff


def test_backtest_coverage_common_cohort_and_units_not_pooled() -> None:
    result = bt.run_backtest(
        aggregate(_synthetic_rows()),
        train_end=date(2024, 6, 30),
        test_end=date(2024, 12, 31),
        horizons=(1, 28),
        lag=1,
    )
    groups = set(result["results"])
    assert any("/1kg" in g for g in groups) and any("/1포기" in g for g in groups)
    for by_h in result["results"].values():
        for cell in by_h.values():
            n_common = cell["common"]["n"]
            for m, own in cell["models"].items():
                assert own["predicted"] <= cell["targets"]
                assert n_common <= own["predicted"]
                assert own["coverage"] == round(own["predicted"] / cell["targets"], 2)
                assert m in cell["common"]["models"]
            stable = cell["common_stable_markets"]["n"]
            assert stable + cell["common_changed_markets"]["n"] == n_common
    # seasonal item: season start after a long gap -> persistence abstains at h=28
    cab = next(v for g, v in result["results"].items() if g.startswith("cabbage"))
    assert cab["28"]["models"]["persistence"]["coverage"] < 1
    assert cab["28"]["models"]["seasonal_naive_52w"]["predicted"] > 0
    # persistence is the reference: relative MAE exactly 1 whenever the cohort is non-empty
    onion = next(v for g, v in result["results"].items() if g.startswith("onion"))
    assert onion["1"]["common"]["models"]["persistence"]["rel_mae_vs_persistence"] == 1.0


# --- snapshot IO, raw immutability, CLI ---------------------------------------------------


def _write_snapshot(path: Path, rows: list[dict[str, str]]) -> Path:
    path.mkdir(parents=True)
    with (path / "market_rows.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sha = hashlib.sha256((path / "market_rows.csv").read_bytes()).hexdigest()
    manifest = {
        "snapshot_id": "synthetic_v1",
        "outputs_sha256": {"market_rows.csv": sha},
        "counts": {"market_rows": len(rows)},
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _tree_hashes(path: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(path.iterdir())}


def test_checksum_mismatch_and_missing_snapshot(tmp_path: Path) -> None:
    snap = _write_snapshot(tmp_path / "snap", _synthetic_rows()[:50])
    with (snap / "market_rows.csv").open("a", encoding="utf-8") as fh:
        fh.write("\n")
    with pytest.raises(bt.SnapshotError, match="CHECKSUM_MISMATCH"):
        bt.load_snapshot(snap)
    with pytest.raises(bt.SnapshotError, match="SNAPSHOT_FILES_MISSING"):
        bt.load_snapshot(tmp_path / "absent")


def test_cli_end_to_end_deterministic_and_raw_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    snap = _write_snapshot(tmp_path / "snap", _synthetic_rows())
    before = _tree_hashes(snap)
    args = [
        "baseline-compare",
        "--snapshot-dir",
        str(snap),
        "--train-end",
        "2024-06-30",
        "--test-end",
        "2024-12-31",
        "--horizons",
        "1,7",
        "--lags",
        "1,2",
    ]
    assert main([*args, "--out-dir", str(tmp_path / "out1")]) == 0
    assert main([*args, "--out-dir", str(tmp_path / "out2")]) == 0
    assert _tree_hashes(snap) == before
    for name in ("baseline_comparison.json", "baseline_comparison.md"):
        a = (tmp_path / "out1" / "synthetic_v1" / name).read_bytes()
        assert a == (tmp_path / "out2" / "synthetic_v1" / name).read_bytes()
    result = json.loads(
        (tmp_path / "out1" / "synthetic_v1" / "baseline_comparison.json").read_text("utf-8")
    )
    assert result["input"]["file_sha256"] == before
    assert [r["lag_days"] for r in result["runs"]] == [1, 2]
    assert "offline only" in capsys.readouterr().out


def test_cli_refuses_output_inside_snapshot_and_bad_args(tmp_path: Path) -> None:
    snap = _write_snapshot(tmp_path / "snap", _synthetic_rows()[:50])
    before = _tree_hashes(snap)
    assert (
        main(["baseline-compare", "--snapshot-dir", str(snap), "--out-dir", str(snap / "x")]) == 2
    )
    assert main(["baseline-compare", "--snapshot-dir", str(snap), "--horizons", "0"]) == 2
    assert main(["baseline-compare", "--snapshot-dir", str(tmp_path / "absent")]) == 3
    assert _tree_hashes(snap) == before


def test_markdown_has_single_trailing_newline(tmp_path: Path) -> None:
    snap = _write_snapshot(tmp_path / "snap", _synthetic_rows())
    result = bt.run_experiment(
        snap, train_end=date(2024, 6, 30), test_end=date(2024, 12, 31), horizons=(1,), lags=(1,)
    )
    text = bt.render_markdown(result)
    assert text.endswith("|\n")
    assert not text.endswith("\n\n")


# --- WAPE (SCRUM-68, Notion D20/D21) ----------------------------------------------------


def test_wape_formula_and_rounding() -> None:
    # |110-100| + |90-200| = 120 ; 100 + 200 = 300 -> 0.4
    assert bt.wape([(110.0, 100.0), (90.0, 200.0)]) == {
        "n": 2,
        "sum_abs_actual_krw": 300.0,
        "ratio": 0.4,
        "null_reason": None,
    }
    # 1/3 -> rounded to 4 decimals (ratio, not percent)
    assert bt.wape([(4.0, 3.0)])["ratio"] == 0.3333
    # not the mean of per-target percentage errors (that would be (0.5 + 0.01)/2)
    assert bt.wape([(3.0, 2.0), (1001.0, 1000.0)])["ratio"] == round(2 / 1002, 4)
    # perfect forecast
    assert bt.wape([(5.0, 5.0)])["ratio"] == 0.0


def test_wape_empty_and_zero_denominator_are_null_with_reason() -> None:
    assert bt.wape([]) == {
        "n": 0,
        "sum_abs_actual_krw": None,
        "ratio": None,
        "null_reason": "EMPTY_SAMPLE",
    }
    zero = bt.wape([(3.0, 0.0), (0.0, 0.0)])
    assert zero == {
        "n": 2,
        "sum_abs_actual_krw": 0.0,
        "ratio": None,
        "null_reason": "ZERO_DENOMINATOR",
    }
    # a single non-zero actual is enough: no epsilon, exact comparison
    tiny = bt.wape([(1.0, 0.0), (0.0, 1e-9)])
    assert tiny["null_reason"] is None and tiny["ratio"] == round(1.000000001 / 1e-9, 4)
    with pytest.raises(ValueError, match="WAPE_NON_FINITE_VALUE"):
        bt.wape([(math.nan, 1.0)])
    with pytest.raises(ValueError, match="WAPE_NON_FINITE_VALUE"):
        bt.wape([(1.0, math.inf)])


def _wape_result() -> dict:
    return bt.run_backtest(
        aggregate(_synthetic_rows()),
        train_end=date(2024, 6, 30),
        test_end=date(2024, 12, 31),
        horizons=(1, 28),
        lag=1,
    )


def test_backtest_wape_common_and_own_samples_are_separate_and_consistent() -> None:
    result = _wape_result()
    for by_h in result["results"].values():
        for cell in by_h.values():
            n_common = cell["common"]["n"]
            base_common = cell["common"]["models"][bt.BASELINE]["wape_common"]
            for m, own in cell["models"].items():
                wc = cell["common"]["models"][m]["wape_common"]
                wo = own["wape_own"]
                # n of each sample is reported and matches its definition
                assert wc["n"] == n_common
                assert wo["n"] == own["predicted"]
                # the common denominator is the same sample for every model
                assert wc["sum_abs_actual_krw"] == base_common["sum_abs_actual_krw"]
                if n_common == 0:
                    assert wc["ratio"] is None and wc["null_reason"] == "EMPTY_SAMPLE"
                    assert cell["common"]["models"][m]["mae_krw"] is None
                else:
                    assert wc["ratio"] is not None and wc["null_reason"] is None
                    # WAPE * sum|actual| / n == MAE (up to rounding of both)
                    mae = cell["common"]["models"][m]["mae_krw"]
                    approx = wc["ratio"] * wc["sum_abs_actual_krw"] / n_common
                    assert abs(approx - mae) <= 1 + 1e-4 * wc["sum_abs_actual_krw"] / n_common
                if wo["n"] == 0:
                    assert wo["null_reason"] == "EMPTY_SAMPLE"


def test_empty_common_cohort_reports_null_wape_not_a_ranking() -> None:
    names = ["persistence", "rolling_mean_28d"]
    out = bt._cohort_metrics([], [], [], names)
    assert out["n"] == 0 and "mean_actual_krw" not in out
    for m in names:
        assert out["models"][m]["wape_common"] == {
            "n": 0,
            "sum_abs_actual_krw": None,
            "ratio": None,
            "null_reason": "EMPTY_SAMPLE",
        }
        assert out["models"][m]["mae_krw"] is None
        assert out["models"][m]["rel_mae_vs_persistence"] is None
    assert out["models"]["rolling_mean_28d"]["wins"] == 0


def test_wape_is_per_item_unit_and_matches_recomputation() -> None:
    series = aggregate(_synthetic_rows())
    result = _wape_result()
    # recompute persistence common-cohort WAPE for one cell from tasks and predictions
    group, h = next(
        (g, h) for g, by_h in result["results"].items() for h, c in by_h.items() if c["common"]["n"]
    )
    tasks = bt.make_tasks(
        series, (int(h),), 1, date(2024, 7, 1), date(2024, 12, 31), date(2024, 7, 1)
    )
    tasks = [t for t in tasks if bt.item_group(t.key) == group]
    p = Persistence()
    pairs = [
        (p.predict(SeriesHistory(series[t.key]).until(t.cutoff), t.target), t.actual) for t in tasks
    ]
    pairs = [(a, b) for a, b in pairs if a is not None]
    own = result["results"][group][h]["models"]["persistence"]["wape_own"]
    assert own == bt.wape(pairs)
    # units are never pooled: every group key ends with exactly one unit, no global WAPE
    assert all(g.count("/") == 3 for g in result["results"])
    assert "wape" not in result["summary_groups_better_than_persistence"]


def test_existing_json_fields_unchanged_by_wape(tmp_path: Path) -> None:
    result = _wape_result()
    for by_h in result["results"].values():
        for cell in by_h.values():
            for own in cell["models"].values():
                assert set(own) == {"predicted", "coverage", "mae_own_krw", "wape_own"}
            for m, entry in cell["common"]["models"].items():
                expected = {"mae_krw", "rel_mae_vs_persistence", "wape_common"}
                if m != bt.BASELINE:
                    expected |= {"wins", "losses", "ties", "regions_better"}
                assert set(entry) == expected
    snap = _write_snapshot(tmp_path / "snap", _synthetic_rows())
    full = bt.run_experiment(
        snap, train_end=date(2024, 6, 30), test_end=date(2024, 12, 31), horizons=(1,), lags=(1,)
    )
    assert full["experiment_schema"] == 1 and full["experiment_id"] == "scrum68-baseline-v1"
    assert full["metric_definitions"]["wape"]["version"] == "WAPE_V1"
    md = bt.render_markdown(full)
    assert "WAPE (WAPE_V1" in md and "%" in md


def test_markdown_wape_formatting() -> None:
    assert bt._fmt_wape(bt.wape([(110.0, 100.0), (90.0, 200.0)])) == "40.00% (n=2)"
    assert bt._fmt_wape(bt.wape([(4.0, 3.0)])) == "33.33% (n=1)"
    assert bt._fmt_wape(bt.wape([])) == "— EMPTY_SAMPLE (n=0)"
    assert bt._fmt_wape(bt.wape([(1.0, 0.0)])) == "— ZERO_DENOMINATOR (n=1)"


def test_cli_prints_wape_definition_and_null_cells(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    snap = _write_snapshot(tmp_path / "snap", _synthetic_rows())
    args = ["baseline-compare", "--snapshot-dir", str(snap), "--out-dir", str(tmp_path / "o")]
    args += ["--train-end", "2024-06-30", "--test-end", "2024-12-31", "--horizons", "1,28"]
    assert main([*args, "--lags", "1"]) == 0
    out = capsys.readouterr().out
    assert "WAPE_V1 = sum(abs(predicted - actual)) / sum(abs(actual))" in out
    assert "common-cohort WAPE null in" in out and "EMPTY_SAMPLE=" in out


# --- WAPE denominator precision (independent review fix) --------------------------------


def test_wape_fractional_denominator_is_reported_exactly() -> None:
    # region medians can end in .5 KRW: the reported denominator must be the one divided by
    w = bt.wape([(2.0, 1.5)])
    assert w == {"n": 1, "sum_abs_actual_krw": 1.5, "ratio": 0.3333, "null_reason": None}
    assert type(w["sum_abs_actual_krw"]) is float
    # reproducible from the report alone (before the 4-decimal rounding of the ratio)
    assert w["ratio"] == round(abs(2.0 - 1.5) / w["sum_abs_actual_krw"], bt.WAPE_DECIMALS)
    # several half-KRW actuals: exact sum, not rounded (banker's rounding would give 1002)
    w2 = bt.wape([(1000.0, 1000.5), (1.0, 1.5), (0.0, 0.5)])
    assert w2["sum_abs_actual_krw"] == 1002.5


def test_wape_tiny_positive_denominator_never_shown_as_zero() -> None:
    w = bt.wape([(1.0, 0.0), (0.0, 1e-9)])
    assert w["null_reason"] is None
    assert w["sum_abs_actual_krw"] == 1e-9 and w["sum_abs_actual_krw"] > 0
    assert w["ratio"] == round(1.000000001 / 1e-9, bt.WAPE_DECIMALS)
    # the JSON text keeps it lossless (shortest round-trip repr), not "0"
    text = bt.dump_json({"w": w})
    assert '"sum_abs_actual_krw": 1e-09' in text
    assert json.loads(text)["w"]["sum_abs_actual_krw"] == 1e-9
    # smallest positive float still distinct from an exact zero
    assert bt.wape([(0.0, 5e-324)])["sum_abs_actual_krw"] == 5e-324


def test_wape_exact_zero_and_empty_stay_distinct() -> None:
    zero = bt.wape([(3.0, 0.0), (0.0, -0.0)])
    assert zero["null_reason"] == "ZERO_DENOMINATOR" and zero["ratio"] is None
    assert zero["sum_abs_actual_krw"] == 0.0 and type(zero["sum_abs_actual_krw"]) is float
    assert zero["n"] == 2
    empty = bt.wape([])
    assert empty["null_reason"] == "EMPTY_SAMPLE" and empty["n"] == 0
    assert empty["sum_abs_actual_krw"] is None
    assert json.loads(bt.dump_json([zero, empty])) == [zero, empty]
    assert bt._fmt_wape(zero) == "— ZERO_DENOMINATOR (n=2)"
    assert bt._fmt_wape(empty) == "— EMPTY_SAMPLE (n=0)"


def _half_krw_rows() -> list[dict[str, str]]:
    # like _synthetic_rows, but market B is 21 KRW above A -> every region median ends in .5
    rows = []
    start = date(2023, 1, 2)
    for i in range(730):
        d = start + timedelta(days=i)
        if d.weekday() >= 5:
            continue
        for country, offset in (("3311", 0), ("3511", 50)):
            if country == "3511" and d == date(2024, 8, 1):
                continue  # one missing region-day -> odd sample sizes -> sums ending in .5
            price = 1000 + offset + (i * 13) % 200
            rows.append(row(d.isoformat(), price, country=country))
            rows.append(row(d.isoformat(), price + 21, country=country, market="B", code="2"))
    return rows


def test_backtest_half_krw_medians_keep_exact_wape_denominator() -> None:
    series = aggregate(_half_krw_rows())
    assert all(a.price.denominator == 2 for v in series.values() for a in v)
    result = bt.run_backtest(
        series, train_end=date(2024, 6, 30), test_end=date(2024, 12, 31), horizons=(1, 7), lag=1
    )
    result = json.loads(bt.dump_json(result))  # check the values as written to disk
    fractional = 0
    for group, by_h in result["results"].items():
        for h, cell in by_h.items():
            tasks = bt.make_tasks(
                series, (int(h),), 1, date(2024, 7, 1), date(2024, 12, 31), date(2024, 7, 1)
            )
            tasks = [t for t in tasks if bt.item_group(t.key) == group]
            p = Persistence()
            pairs = [
                (p.predict(SeriesHistory(series[t.key]).until(t.cutoff), t.target), t.actual)
                for t in tasks
            ]
            pairs = [(a, b) for a, b in pairs if a is not None]
            own = cell["models"]["persistence"]["wape_own"]
            denom = math.fsum(abs(b) for _, b in pairs)
            assert own["sum_abs_actual_krw"] == denom
            num = math.fsum(abs(a - b) for a, b in pairs)
            assert own["ratio"] == round(num / own["sum_abs_actual_krw"], bt.WAPE_DECIMALS)
            for entry in cell["common"]["models"].values():
                wc = entry["wape_common"]
                assert isinstance(wc["sum_abs_actual_krw"], float)
                if wc["sum_abs_actual_krw"] != round(wc["sum_abs_actual_krw"]):
                    fractional += 1
    # the old rounding would have hidden these .5 KRW denominators
    assert fractional > 0


def _cohort_case(base_err: float, model_err: float) -> tuple[list, list, list[str]]:
    key = SeriesKey("onion", "1101", "200", "245", "00", "04", "1kg")
    day = date(2026, 1, 10)
    task = bt.Task(key, day, 28, day - timedelta(days=28), day - timedelta(days=29), 1000.0, ())
    preds = [{"persistence": 1000.0 + base_err, "rolling_median_28d": 1000.0 - model_err}]
    return [task], preds, ["persistence", "rolling_median_28d"]


@pytest.mark.parametrize(
    ("model_err", "rounded_rel", "beats"),
    [
        (199.1, 1.0, True),  # true ratio 0.9955 -> shown 1.00 but strictly better
        (198.9, 0.99, True),  # 0.9945 -> shown 0.99
        (200.0, 1.0, False),  # exact tie is not better
        (200.9, 1.0, False),  # 1.0045 -> shown 1.00, worse
    ],
)
def test_summary_better_uses_unrounded_mae_not_rounded_ratio(
    model_err: float, rounded_rel: float, beats: bool
) -> None:
    """Regression (SCRUM-68 cross-review): the summary used the 2-dp rounded ratio, so a true
    ratio of 0.9951 (onion h28 med28, lag 1) was counted "not better" while 0.9947 counted."""
    tasks, preds, names = _cohort_case(200.0, model_err)
    common = bt._cohort_metrics([0], tasks, preds, names)
    assert common["models"]["rolling_median_28d"]["rel_mae_vs_persistence"] == rounded_rel
    better = {("g", 28): bt.models_beating_baseline([0], tasks, preds, names)}
    results = {"g": {"28": {"common": common}}}
    summary = bt._summary(results, names, [28], better)
    assert summary == {"28": {"rolling_median_28d": f"{int(beats)}/1"}}


def test_summary_empty_cohort_is_not_compared() -> None:
    names = ["persistence", "rolling_median_28d"]
    assert bt.models_beating_baseline([], [], [], names) == set()
    results = {"g": {"28": {"common": bt._cohort_metrics([], [], [], names)}}}
    assert bt._summary(results, names, [28], {("g", 28): set()}) == {
        "28": {"rolling_median_28d": "0/0"}
    }


# --- per-combination split coverage and recorded leakage boundaries (SCRUM-67) -------------


def test_train_year_windows_are_anniversaries_ending_at_train_end() -> None:
    assert vc.train_year_windows(date(2025, 11, 29)) == [
        (date(2022, 11, 30), date(2023, 11, 29)),
        (date(2023, 11, 30), date(2024, 11, 29)),
        (date(2024, 11, 30), date(2025, 11, 29)),
    ]
    # Feb 29 train end: earlier anniversaries fall back to Feb 28
    leap = vc.train_year_windows(date(2024, 2, 29))
    assert leap[0] == (date(2021, 3, 1), date(2022, 2, 28))
    assert leap[-1] == (date(2023, 3, 1), date(2024, 2, 29))


def _coverage_rows() -> list[dict[str, str]]:
    return [
        row("2021-06-30", 900),  # before the 3-year window
        row("2021-07-01", 1000),  # train year 1
        row("2022-07-01", 1100),  # train year 2
        row("2023-07-01", 1200),  # train year 3
        row("2024-07-01", 1300),  # test
        row("2024-07-03", None),  # test, MISSING (all markets '-')
        row("2024-07-05", 1310),  # test
        row("2023-08-01", 1500, country="3511"),  # train year 3 only
        row("2024-08-01", 1600, country="3511"),
        row("2023-10-02", 3000, item="cabbage"),  # train only, no test season
    ]


def test_series_coverage_per_combination_counts_and_support() -> None:
    cov = vc.series_coverage(
        aggregate(_coverage_rows()), train_end=date(2024, 6, 30), test_end=date(2025, 6, 30)
    )
    assert cov["train_year_windows"][0] == ["2021-07-01", "2022-06-30"]
    assert cov["test_window"] == ["2024-07-01", "2025-06-30"]
    combos = cov["combinations"]
    assert len(combos) == 3  # region x item identity x unit, never pooled
    onion = next(c for k, c in combos.items() if k.startswith("onion/3311/"))
    assert onion["train_traded_days_by_year"] == [1, 1, 1]
    assert onion["traded_days_before_train_window"] == 1
    assert (onion["train_traded_days"], onion["test_traded_days"]) == (3, 2)
    assert onion["test_missing_days"] == 1 and onion["train_missing_days"] == 0
    assert onion["test_months_observed"] == [7]
    assert (onion["train_max_gap_days"], onion["test_max_gap_days"]) == (365, 4)
    # one observation per window is enough for this descriptive label (not eligibility)
    assert onion["window_presence"] == vc.PRESENCE_ALL and onion["empty_windows"] == []
    assert "not an eligibility" in cov["window_presence_note"]
    short = next(c for k, c in combos.items() if k.startswith("onion/3511/"))
    assert short["window_presence"] == vc.PRESENCE_GAP
    assert short["empty_windows"] == ["train_year_1", "train_year_2"]
    assert short["train_max_gap_days"] is None  # one training observation
    cab = next(c for k, c in combos.items() if k.startswith("cabbage/"))
    assert cab["empty_windows"] == ["train_year_1", "train_year_2", "test"]
    assert cab["test_months_observed"] == [] and cab["test_max_gap_days"] is None
    assert cov["window_presence_counts"] == {vc.PRESENCE_ALL: 1, vc.PRESENCE_GAP: 2}
    with pytest.raises(ValueError):
        vc.series_coverage({}, train_end=date(2024, 6, 30), test_end=date(2024, 6, 30))


@pytest.mark.parametrize("lag", [1, 3])
def test_run_records_leakage_boundaries_windows_and_per_series_scoring(lag: int) -> None:
    series = aggregate(_synthetic_rows())
    horizons = (1, 7, 28)
    train_end, test_end = date(2024, 6, 30), date(2024, 12, 31)
    result = bt.run_backtest(
        series, train_end=train_end, test_end=test_end, horizons=horizons, lag=lag
    )
    lc = result["leakage_checks"]
    assert lc["ok"] is True and lc["all_information_cutoffs_before_target"] is True
    assert lc["max_fit_label_date"] <= result["fit_label_cutoff"]
    assert lc["min_test_information_cutoff"] >= result["fit_label_cutoff"]
    assert lc["min_test_origin"] >= result["test_start"]
    test_start = train_end + timedelta(days=1)
    by_series = result["scored_by_series"]
    assert set(by_series) == {k.label() for k in series}  # every combination, explicit zeros
    for h in horizons:
        w = result["test_window_by_horizon"][str(h)]
        assert w["possible_targets"] == [
            (test_start + timedelta(days=h)).isoformat(),
            test_end.isoformat(),
        ]
        assert w["first_scored_target"] >= w["possible_targets"][0]
        assert w["scored_targets"] == sum(c[str(h)]["targets"] for c in by_series.values())
        for group, by_h in result["results"].items():
            keys = [k for k in series if bt.item_group(k) == group]
            cell = by_h[str(h)]
            assert cell["targets"] == sum(by_series[k.label()][str(h)]["targets"] for k in keys)
            assert cell["common"]["n"] == sum(
                by_series[k.label()][str(h)]["common_n"] for k in keys
            )
            for k in keys:
                c = by_series[k.label()][str(h)]
                assert 0 <= c["common_n"] <= c["targets"]


def test_leakage_checks_flag_violations() -> None:
    key = SeriesKey("onion", "3311", "200", "245", "00", "04", "1kg")
    cutoff = date(2024, 6, 30)

    def task(target: date, base: date, info_cutoff: date) -> bt.Task:
        return bt.Task(key, target, (target - base).days, base, info_cutoff, 1.0, ())

    good_train = [task(date(2024, 6, 30), date(2024, 6, 29), date(2024, 6, 28))]
    good_test = [task(date(2024, 7, 2), date(2024, 7, 1), date(2024, 6, 30))]
    start = date(2024, 7, 1)
    assert bt.leakage_checks(good_train, good_test, cutoff, start)["ok"] is True
    late_label = [task(date(2024, 7, 1), date(2024, 6, 30), date(2024, 6, 29))]
    assert bt.leakage_checks(late_label, good_test, cutoff, start)["ok"] is False
    early_cutoff = [task(date(2024, 7, 2), date(2024, 7, 1), date(2024, 6, 29))]
    assert bt.leakage_checks(good_train, early_cutoff, cutoff, start)["ok"] is False
    early_origin = [task(date(2024, 7, 2), date(2024, 6, 30), date(2024, 6, 30))]
    assert bt.leakage_checks(good_train, early_origin, cutoff, start)["ok"] is False
    same_day = [task(date(2024, 7, 2), date(2024, 7, 1), date(2024, 7, 2))]
    out = bt.leakage_checks(good_train, same_day, cutoff, start)
    assert out["all_information_cutoffs_before_target"] is False and out["ok"] is False
    # a fit label before the declared train window start is flagged too
    capped = bt.leakage_checks(good_train, good_test, cutoff, start, date(2024, 7, 1))
    assert capped["ok"] is False and capped["min_fit_label_date"] == "2024-06-30"
    empty = bt.leakage_checks([], [], cutoff, start)
    assert empty["ok"] is True and empty["max_fit_label_date"] is None


def test_experiment_reports_series_coverage_in_json_and_markdown(tmp_path: Path) -> None:
    snap = _write_snapshot(tmp_path / "snap", _synthetic_rows())
    before = _tree_hashes(snap)
    result = bt.run_experiment(
        snap, train_end=date(2024, 6, 30), test_end=date(2024, 12, 31), horizons=(1,), lags=(1,)
    )
    assert _tree_hashes(snap) == before
    cov = result["series_coverage"]
    assert len(cov["combinations"]) == result["data"]["series"]
    # synthetic history starts 2023-01-02: < 3 years before 2024-06-30 -> train year 1 empty
    assert all(c["empty_windows"][:1] == ["train_year_1"] for c in cov["combinations"].values())
    md = bt.render_markdown(result)
    assert "## per-combination split coverage" in md
    assert "Leakage boundaries:" in md and "ok True" in md
    assert "Fit window (labels and features): 2021-07-01" in md
    assert md.endswith("|\n") and not md.endswith("\n\n")


CAP_TRAIN_END = date(2024, 6, 30)  # declared 3-year window starts 2021-07-01 (Thursday)
CAP_TEST_END = date(2024, 12, 31)
CAP_HORIZONS = (1, 7)


def _long_rows(old_factor: int = 1, drop_old: bool = False) -> list[dict[str, str]]:
    """Weekday rows from 2021-03-01, i.e. ~4 months older than the declared window.

    Prices depend on the day index from 2021-03-01, so dropping or scaling the older rows
    leaves every in-window value identical.
    """
    window = vc.train_window_start(CAP_TRAIN_END)
    start = date(2021, 3, 1)
    rows = []
    for i in range((CAP_TEST_END - start).days + 1):
        d = start + timedelta(days=i)
        if d.weekday() >= 5:
            continue
        old = d < window
        if old and drop_old:
            continue
        for country, offset in (("3311", 0), ("3511", 50)):
            price = 1000 + offset + (i * 13) % 200
            rows.append(row(d.isoformat(), price * (old_factor if old else 1), country=country))
    return rows


def _capped_fit(rows: list[dict[str, str]], lag: int, train_start: date | None):  # noqa: ANN202
    series = aggregate(rows)
    hist = {k: SeriesHistory(v) for k, v in series.items()}
    model = MeanReversion(Persistence(), RollingObserved("mean"))
    cutoff = bt.fit_label_cutoff(CAP_TRAIN_END + timedelta(days=1), lag)
    train = bt.fit_mean_reversion(model, series, hist, CAP_HORIZONS, lag, cutoff, train_start)
    return model.params, train


@pytest.mark.parametrize("lag", [1, 3])
def test_fit_is_capped_to_declared_three_year_window(lag: int) -> None:
    """Regression (SCRUM-67 review): rows older than the declared 3 calendar years must not
    change the fitted model, neither as labels nor as feature history of early window
    targets, while test-time forecasts (as-of cutoff, rolling history) stay unchanged."""
    window = vc.train_window_start(CAP_TRAIN_END)
    assert window == date(2021, 7, 1)
    clean, scaled, dropped = _long_rows(), _long_rows(old_factor=7), _long_rows(drop_old=True)
    assert len(dropped) < len(clean)

    # exact, unrounded parameters
    p0, train0 = _capped_fit(clean, lag, window)
    p1, _ = _capped_fit(scaled, lag, window)
    p2, _ = _capped_fit(dropped, lag, window)
    assert p0 and p0 == p1 == p2
    assert min(t.target for t in train0) == window
    # contrast: without the cap the older rows do change the fit, so the check is meaningful
    u0, _ = _capped_fit(clean, lag, None)
    u1, _ = _capped_fit(scaled, lag, None)
    assert u0 != u1

    # through the public entry point: fit, test forecasts and metrics all identical
    kwargs = {
        "train_end": CAP_TRAIN_END,
        "test_end": CAP_TEST_END,
        "horizons": CAP_HORIZONS,
        "lag": lag,
    }
    base = bt.run_backtest(aggregate(clean), **kwargs)
    for rows in (scaled, dropped):
        other = bt.run_backtest(aggregate(rows), **kwargs)
        assert other["fitted_mean_reversion"] == base["fitted_mean_reversion"]
        assert other["train_targets"] == base["train_targets"]
        assert other["results"] == base["results"]
    assert base["fit_train_window"] == ["2021-07-01", base["fit_label_cutoff"]]
    lc = base["leakage_checks"]
    assert lc["ok"] is True and lc["min_fit_label_date"] == "2021-07-01"


def test_fit_cap_feature_history_also_excludes_older_rows() -> None:
    """Scaling only the 4 weeks just before the window (never labels in the capped fit, but
    inside the 28-day feature window of early targets) must not change the capped fit."""
    window = vc.train_window_start(CAP_TRAIN_END)
    near = {window - timedelta(days=d) for d in range(1, 29)}
    clean = _long_rows()
    mutated = _scale_days(clean, near, 7, ("3311", "3511"))
    assert mutated != clean
    p0, _ = _capped_fit(clean, 1, window)
    p1, _ = _capped_fit(mutated, 1, window)
    assert p0 and p0 == p1
