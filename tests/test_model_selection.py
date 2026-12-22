"""SCRUM-69 ridge candidate: fitting, cutoffs, common rows and opt-in output (synthetic)."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import pytest

from agrihungry_ml.cli import main
from agrihungry_ml.models import backtest as bt
from agrihungry_ml.models.baselines import Persistence, RidgeLogRatio, RollingObserved
from agrihungry_ml.preprocessing.region_daily import aggregate
from test_baseline_compare import _synthetic_rows, _write_snapshot

KWARGS = {"train_end": date(2024, 7, 3), "test_end": date(2024, 12, 31), "horizons": (1, 7)}


def _model(penalty: float) -> RidgeLogRatio:
    return RidgeLogRatio(Persistence(), RollingObserved("mean"), penalty=penalty, min_train=2)


def test_ridge_fit_recovers_linear_signal_and_penalty_shrinks() -> None:
    xs = [(i / 10, (i % 3) / 10, math.sin(i), math.cos(i)) for i in range(40)]
    samples = {("g", 1): [(x, 0.5 + 2 * x[0] - 3 * x[1]) for x in xs]}
    exact, shrunk = _model(1e-9), _model(100.0)
    exact.fit(samples)
    shrunk.fit(samples)
    p = exact.params[("g", 1)]
    slopes = [c / s for c, s in zip(p.coef, p.scale, strict=True)]
    assert slopes == pytest.approx([2.0, -3.0, 0.0, 0.0], abs=1e-6)
    assert p.intercept - sum(b * m for b, m in zip(slopes, p.center, strict=True)) == pytest.approx(
        0.5, abs=1e-6
    )
    assert abs(shrunk.params[("g", 1)].coef[0]) < abs(p.coef[0])


def test_ridge_constant_feature_and_too_few_samples() -> None:
    model = _model(1.0)
    model.fit({("g", 1): [((i, 0.0, 0.0, 0.0), i) for i in range(5)], ("h", 1): [((0,) * 4, 0)]})
    assert model.params[("g", 1)].coef[1:] == (0.0, 0.0, 0.0)
    assert ("h", 1) not in model.params


@pytest.mark.parametrize("lag", [1, 3])
def test_candidate_shares_common_rows_and_leaves_baselines_unchanged(lag: int) -> None:
    series = aggregate(_synthetic_rows())
    base = bt.run_backtest(series, lag=lag, **KWARGS)
    cand = bt.run_backtest(series, lag=lag, candidate=True, **KWARGS)
    assert "fitted_ridge" not in base and "results_by_series" not in base
    assert cand["models"] == [*base["models"], "ridge_candidate"]
    assert cand["fitted_ridge"]
    for group, by_h in base["results"].items():
        for h, cell in by_h.items():
            other = cand["results"][group][h]
            assert other["common"]["n"] == cell["common"]["n"]
            for m in base["models"]:
                assert other["models"][m] == cell["models"][m]
                assert other["common"]["models"][m] == cell["common"]["models"][m]
    for label, by_h in cand["results_by_series"].items():
        for h, cell in by_h.items():
            scored = cand["scored_by_series"][label][h]
            assert (cell["targets"], cell["common"]["n"]) == (scored["targets"], scored["common_n"])


@pytest.mark.parametrize("lag", [1, 3])
def test_ridge_fit_ignores_labels_unavailable_at_first_origin(lag: int) -> None:
    cutoff = bt.fit_label_cutoff(KWARGS["train_end"] + timedelta(days=1), lag)
    clean = bt.run_backtest(aggregate(_synthetic_rows()), lag=lag, candidate=True, **KWARGS)
    later = bt.run_backtest(
        aggregate(_synthetic_rows(perturb_after=cutoff)), lag=lag, candidate=True, **KWARGS
    )
    assert later["fitted_ridge"] == clean["fitted_ridge"]
    assert later["results"] != clean["results"]


def test_cli_candidate_writes_separate_deterministic_files(tmp_path: Path) -> None:
    snap = _write_snapshot(tmp_path / "snap", _synthetic_rows())
    args = ["baseline-compare", "--candidate", "--snapshot-dir", str(snap)]
    args += ["--train-end", "2024-07-03", "--test-end", "2024-12-31", "--horizons", "1"]
    for out in ("a", "b"):
        assert main([*args, "--out-dir", str(tmp_path / out)]) == 0
    for name in ("model_selection.json", "model_selection.md"):
        first = (tmp_path / "a" / "synthetic_v1" / name).read_bytes()
        assert first == (tmp_path / "b" / "synthetic_v1" / name).read_bytes()
    assert not (tmp_path / "a" / "synthetic_v1" / "baseline_comparison.json").exists()
    path = tmp_path / "a" / "synthetic_v1" / "model_selection.json"
    result = json.loads(path.read_text("utf-8"))
    assert result["experiment_id"] == bt.CANDIDATE_EXPERIMENT_ID
    assert "ridge_candidate" in result["rules"]["models"]
