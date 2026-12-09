"""Leakage and behaviour tests for the SCRUM-115 boosting candidate on synthetic data.

Feature extraction needs no optional dependency; everything that fits a model is skipped
unless LightGBM/NumPy (dependency group ``experiment``) is installed.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
from datetime import date, timedelta
from pathlib import Path

import pytest

from agrihungry_ml.cli import main
from agrihungry_ml.models import backtest as bt
from agrihungry_ml.models import boosting as bo
from agrihungry_ml.models import boosting_compare as bc
from agrihungry_ml.models.baselines import MeanReversion, Persistence, RollingObserved
from agrihungry_ml.preprocessing.region_daily import aggregate
from test_baseline_compare import _tree_hashes, _write_snapshot, row

HAS_LGBM = importlib.util.find_spec("lightgbm") is not None and importlib.util.find_spec("numpy")
needs_lgbm = pytest.mark.skipif(not HAS_LGBM, reason="optional group 'experiment' not installed")

START = date(2022, 11, 30)
END = date(2026, 11, 29)
TUNE_END = date(2025, 11, 29)
REGIONS = ("3311", "3211", "3111")


def _rows(
    *, scale_after: date | None = None, factor: float = 3.0, regions: tuple[str, ...] = REGIONS
) -> list[dict[str, str]]:
    """Weekday prices: slow wave + trend + region offset + noise (deterministic).

    With ``scale_after`` every price dated strictly after it is multiplied by ``factor``, i.e.
    the "future" is replaced by something very different.
    """
    out = []
    rng = random.Random(7)  # noqa: S311 - deterministic test data
    day = START
    while day <= END:
        if day.weekday() < 5:
            for i, region in enumerate(regions):
                t = (day - START).days
                price = 2000 + 3 * t / 30 + 300 * math.sin(t / 25) + 40 * i + rng.gauss(0, 20)
                if scale_after is not None and day > scale_after:
                    price *= factor
                out.append(row(day.isoformat(), round(price), country=region))
        day += timedelta(days=1)
    return out


def _same(a: list[float], b: list[float]) -> bool:
    return len(a) == len(b) and all(
        (math.isnan(x) and math.isnan(y)) or x == y for x, y in zip(a, b, strict=True)
    )


def _ctx(rows):
    return bo.FeatureContext.build(aggregate(rows))


def _key(ctx: bo.FeatureContext, region: str):
    return next(k for k in ctx.histories if k.country_code == region)


# --- features: no optional dependency needed ---------------------------------------------


def test_features_ignore_everything_after_the_cutoff() -> None:
    cutoff, target = date(2024, 6, 14), date(2024, 6, 21)
    base = _ctx(_rows())
    future = _ctx(_rows(scale_after=cutoff))
    for region in REGIONS:
        a = bo.build_features(base, _key(base, region), cutoff, target)
        b = bo.build_features(future, _key(future, region), cutoff, target)
        assert a is not None and b is not None
        assert a[0] == b[0]
        assert _same(a[1], b[1])
    # the harness itself is sensitive: a different cutoff inside the changed region differs
    late = date(2024, 6, 20)
    a = bo.build_features(base, _key(base, "3311"), late, target)
    b = bo.build_features(future, _key(future, "3311"), late, target)
    assert a is not None and b is not None
    assert a[0] != b[0]


def test_features_use_the_peers_at_the_same_cutoff_only() -> None:
    cutoff, target = date(2024, 6, 14), date(2024, 6, 21)
    ctx = _ctx(_rows())
    last, vec = bo.build_features(ctx, _key(ctx, "3311"), cutoff, target)  # type: ignore[misc]
    names = dict(zip(bo.FEATURE_NAMES, vec, strict=True))
    assert names["cross_n"] == 2  # the other two regions of the same item
    peers = []
    for region in ("3211", "3111"):
        view = ctx.histories[_key(ctx, region)].until(cutoff)
        peers.append(Persistence().predict(view, target))
    assert names["cross_level"] == pytest.approx(math.log(last / (sum(peers) / 2)))
    assert (
        names["age_days"]
        == (cutoff - ctx.histories[_key(ctx, "3311")].until(cutoff).last()[0]).days
    )  # type: ignore[index]
    assert names["target_dow"] == target.weekday()


def test_abstains_exactly_like_mean_reversion() -> None:
    rows = [
        r
        for r in _rows(regions=("3311",))
        if not date(2024, 6, 1) <= date.fromisoformat(r["obs_date"]) <= date(2024, 6, 20)
    ]
    ctx = _ctx(rows)
    key = _key(ctx, "3311")
    persistence, rolling = Persistence(), RollingObserved("mean")
    reversion = MeanReversion(persistence=persistence, rolling=rolling)
    abstained = answered = 0
    for offset in range(0, 120):
        cutoff = date(2024, 5, 1) + timedelta(days=offset)
        target = cutoff + timedelta(days=8)
        view = ctx.histories[key].until(cutoff)
        expected = reversion.features(view, target) is None
        got = bo.build_features(ctx, key, cutoff, target) is None
        assert got == expected
        abstained += got
        answered += not got
    assert abstained and answered  # the gap really exercises both outcomes


# --- fitted model ---------------------------------------------------------------------------


@needs_lgbm
def test_fit_ignores_labels_after_the_fit_label_cutoff() -> None:
    """Replacing every price after the label cutoff must not change a fitted model's output
    on information that existed at that time."""
    lag, horizons = 1, (1, 7)
    label_cutoff = bt.fit_label_cutoff(date(2025, 11, 30), lag)
    cfg = bo.BoostingConfig(
        num_leaves=7, n_estimators=30, objective="regression", feature_set="full"
    )
    outputs = []
    for rows in (_rows(), _rows(scale_after=label_cutoff)):
        series = aggregate(rows)
        ctx = bo.FeatureContext.build(series)
        tasks = bt.make_tasks(series, horizons, lag, START, label_cutoff, date.min)
        samples = [s for s in bc._features(ctx, tasks) if s is not None]
        assert samples and all(s.task.target <= label_cutoff for s in samples)
        model = bo.BoostingLogRatio(cfg)
        model.fit(bc._by_horizon(samples))
        probe = [s for s in samples if s.task.cutoff <= label_cutoff - timedelta(days=30)][-200:]
        outputs.append(
            [
                bc._predict_all(model, probe),
                bc._predict_all(model, probe, "q_low"),
                bc._predict_all(model, probe, "q_high"),
            ]
        )
    assert outputs[0] == outputs[1]
    assert all(p is not None for p in outputs[0][0])


@needs_lgbm
def test_quantile_models_bracket_a_noisy_signal() -> None:
    cfg = bo.BoostingConfig(
        num_leaves=7, n_estimators=60, objective="regression", feature_set="no_cross"
    )
    rng = random.Random(3)  # noqa: S311 - deterministic test data
    rows = [[float(i % 7)] + [0.0] * (len(bo.FEATURE_NAMES) - 1) for i in range(600)]
    labels = [rng.gauss(0, 0.1) for _ in rows]
    model = bo.BoostingLogRatio(cfg)
    model.fit({1: (rows, labels)})
    low = model.predict(1, rows[:50], "q_low")
    high = model.predict(1, rows[:50], "q_high")
    assert low is not None and high is not None
    assert all(lo < hi for lo, hi in zip(low, high, strict=True))
    assert model.predict(7, rows[:5]) is None  # horizon never fit
    with pytest.raises(RuntimeError, match="MODEL_NOT_FIT"):
        bo.BoostingLogRatio(cfg).predict(1, rows[:1])


@pytest.fixture
def small_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        bc, "GRID", ((7, 30, "regression", "full"), (7, 30, "regression_l1", "no_cross"))
    )


def _run(path: Path, rows, **kw):
    snap = _write_snapshot(path, rows)
    return snap, bc.run_experiment(snap, horizons=(1, 7), lags=(1, 3), **kw)


@needs_lgbm
def test_experiment_matches_baseline_compare_and_is_deterministic(
    tmp_path: Path, small_grid: None
) -> None:
    snap, first = _run(tmp_path / "a", _rows())
    again = bc.run_experiment(snap, horizons=(1, 7), lags=(1, 3))
    assert bt.dump_json(first) == bt.dump_json(again)  # same seed, same bytes

    other = bc.run_experiment(snap, horizons=(1, 7), lags=(1, 3), seed=116)
    assert other["rules"]["seed"] == 116

    ref = bt.run_experiment(snap, horizons=(1, 7), lags=(1, 3), candidate=True)
    for run, ref_run in zip(first["runs"], ref["runs"], strict=True):
        assert run["leakage_checks"]["ok"] and ref_run["leakage_checks"]["ok"]
        assert run["common_rows"] > 0
        for group, by_h in run["results"].items():
            for h, cell in by_h.items():
                c, rc = cell["common"], ref_run["results"][group][h]["common"]
                assert c["n"] == rc["n"]  # boosting abstains exactly like the other fitted models
                for name in ("persistence", "mean_reversion_fitted"):
                    assert c["models"][name]["mae_krw"] == rc["models"][name]["mae_krw"]
                    assert c["models"][name]["wape_common"] == rc["models"][name]["wape_common"]
                i = cell["interval_common"]
                assert i["n"] == c["n"] and 0.0 <= i["coverage"] <= 1.0
    assert first["tuning"]["selected"] in {g["config"] for g in first["tuning"]["grid"]}


@needs_lgbm
def test_tuning_never_sees_the_test_window(tmp_path: Path, small_grid: None) -> None:
    _, base = _run(tmp_path / "a", _rows(), tune_only=True)
    _, changed = _run(tmp_path / "b", _rows(scale_after=TUNE_END), tune_only=True)
    assert base["tune_only"] and base["runs"] == []
    assert base["tuning"] == changed["tuning"]


@needs_lgbm
def test_test_scores_do_change_when_the_test_window_changes(
    tmp_path: Path, small_grid: None
) -> None:
    _, base = _run(tmp_path / "a", _rows())
    _, changed = _run(tmp_path / "b", _rows(scale_after=TUNE_END))
    assert base["tuning"] == changed["tuning"]
    assert base["runs"][0]["results"] != changed["runs"][0]["results"]


# --- CLI -------------------------------------------------------------------------------------


def test_cli_stops_with_a_reason_without_the_optional_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def missing() -> None:
        raise bo.BoostingUnavailableError("LightGBM/NumPy are not installed")

    monkeypatch.setattr(bo, "require_lightgbm", missing)
    code = main(
        ["boosting-compare", "--snapshot-dir", str(tmp_path), "--out-dir", str(tmp_path / "o")]
    )
    assert code == 6
    assert "OPTIONAL_DEPENDENCY_MISSING" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


@needs_lgbm
def test_cli_writes_reports_and_leaves_the_snapshot_untouched(
    tmp_path: Path, small_grid: None, capsys: pytest.CaptureFixture[str]
) -> None:
    snap = _write_snapshot(tmp_path / "snap", _rows())
    before = _tree_hashes(snap)
    out = tmp_path / "out"
    args = ["boosting-compare", "--snapshot-dir", str(snap), "--out-dir", str(out)]
    args += ["--horizons", "1,7", "--lags", "1"]
    assert main(args) == 0
    assert _tree_hashes(snap) == before
    target = out / "synthetic_v1"
    result = json.loads((target / "boosting_compare.json").read_text(encoding="utf-8"))
    assert result["experiment_id"] == bc.EXPERIMENT_ID
    assert "boosting vs persistence" in (target / "boosting_compare.md").read_text(encoding="utf-8")
    meta = json.loads((target / "boosting_compare_run.json").read_text(encoding="utf-8"))
    assert meta["elapsed_seconds"] >= 0
    assert "leakage ok=True" in capsys.readouterr().out
    # --tune-only does not score or write the test window
    assert main([*args, "--tune-only"]) == 0
    assert (target / "boosting_tuning.json").is_file()


def test_cli_rejects_output_inside_the_snapshot(tmp_path: Path) -> None:
    pytest.importorskip("lightgbm")
    snap = _write_snapshot(tmp_path / "snap", _rows()[:200])
    assert (
        main(["boosting-compare", "--snapshot-dir", str(snap), "--out-dir", str(snap / "x")]) == 2
    )
