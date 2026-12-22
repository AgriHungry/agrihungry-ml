"""Synthetic tests for the weekly long-horizon post-hoc evaluation (SCRUM-69)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from agrihungry_ml.cli import main
from agrihungry_ml.models import backtest as bt
from agrihungry_ml.models import long_horizon as lh
from agrihungry_ml.preprocessing.region_daily import aggregate
from test_baseline_compare import _tree_hashes, _write_snapshot, row

TRAIN_END = date(2025, 11, 29)
TEST_END = date(2026, 11, 29)
START = date(2022, 11, 30)  # == train_window_start(TRAIN_END)


def _linear_rows(item: str = "onion", country: str = "3311", months: set[int] | None = None):
    """Daily price = 1000 + days since START, so every error is a known day distance."""
    rows = []
    d = START
    while d <= TEST_END:
        if months is None or d.month in months:
            rows.append(row(d.isoformat(), 1000 + (d - START).days, item=item, country=country))
        d += timedelta(days=1)
    return rows


def _run(rows, lag: int, horizons=lh.LONG_HORIZONS):
    return lh.run_long_horizon(
        aggregate(rows), train_end=TRAIN_END, test_end=TEST_END, horizons=horizons, lag=lag
    )


def _seasonal_error(h: int, lag: int) -> int | None:
    """Expected seasonal-naive error on the linear series: nearest to T-364 within +-3 days
    among observations <= T-h-lag."""
    if h + lag <= 364:
        return 364
    if h + lag <= 367:
        return h + lag
    return None


def test_horizon_grid_and_bands_are_fixed() -> None:
    assert lh.LONG_HORIZONS[:3] == (7, 14, 21)
    assert lh.LONG_HORIZONS[-2:] == (364, 365)
    assert len(lh.LONG_HORIZONS) == 53
    for h in lh.LONG_HORIZONS:
        assert sum(lo <= h <= hi for lo, hi in lh.HORIZON_BANDS) == 1


@pytest.mark.parametrize("lag", [1, 3])
def test_errors_match_cutoff_boundary_exactly(lag: int) -> None:
    result = _run(_linear_rows(), lag)
    assert result["leakage_checks"]["ok"] is True
    assert result["leakage_checks"]["min_origin"] >= START.isoformat()
    by_h = next(iter(result["by_horizon"].values()))
    for h in lh.LONG_HORIZONS:
        cell = by_h[str(h)]
        assert cell["targets"] == (TEST_END - TRAIN_END).days
        com = cell["common"]["models"]
        expected = _seasonal_error(h, lag)
        if expected is None:  # h=365, lag 3: seasonal window lies entirely after the cutoff
            assert cell["predicted"]["seasonal_naive_52w"] == 0
            assert cell["common"]["n"] == 0
            continue
        assert cell["predicted"]["persistence"] == cell["targets"]
        assert com["persistence"]["mae_krw"] == h + lag  # last value is the cutoff day
        assert com["seasonal_naive_52w"]["mae_krw"] == expected  # never the post-cutoff T-364
    assert result["seasonal_naive_window_empty_horizons"] == ([365] if lag == 3 else [])


def test_observation_after_every_cutoff_does_not_change_results() -> None:
    # h=365, lag 1: cutoffs are target - 366 in [2024-11-28, 2025-11-28]; TRAIN_END
    # (2025-11-29) is after every cutoff and before every target.
    rows = _linear_rows()
    edited = [
        {**r, "price_krw": str(int(r["price_krw"]) * 7)} if r["obs_date"] == "2025-11-29" else r
        for r in rows
    ]
    assert _run(edited, 1, horizons=(365,)) == _run(rows, 1, horizons=(365,))
    # the same edit is visible at a shorter horizon whose cutoffs reach it
    assert _run(edited, 1, horizons=(7,)) != _run(rows, 1, horizons=(7,))


def test_seasonal_item_abstains_and_fixed_cohort_is_subset() -> None:
    rows = _linear_rows() + _linear_rows("cabbage", months={9, 10, 11})
    result = _run(rows, 1)
    cab_group = next(g for g in result["by_horizon"] if g.startswith("cabbage"))
    cab = result["by_horizon"][cab_group]
    for h in lh.LONG_HORIZONS:
        cell = cab[str(h)]
        assert cell["common"]["n"] <= min(cell["predicted"].values()) <= cell["targets"]
    # base dates outside Sep-Nov leave persistence without a recent value
    assert cab["182"]["predicted"]["persistence"] == 0
    assert cab["182"]["predicted"]["seasonal_naive_52w"] > 0
    fixed = result["fixed_target_cohort"][cab_group]
    assert fixed["targets"] == 0
    onion = next(g for g in result["fixed_target_cohort"] if g.startswith("onion"))
    assert result["fixed_target_cohort"][onion]["targets"] == (TEST_END - TRAIN_END).days
    band = result["by_band"][onion]["h365"]
    assert band["n"] == (TEST_END - TRAIN_END).days
    assert band["persistence"]["mae_krw"] == 366
    assert band["seasonal_naive_52w"]["rel_mae_vs_persistence"] == 1.0


def test_zero_tasks_is_not_reported_as_leakage_ok(tmp_path: Path) -> None:
    history_only = [r for r in _linear_rows() if date.fromisoformat(r["obs_date"]) <= TRAIN_END]
    result = _run(history_only, 1)
    lc = result["leakage_checks"]
    assert result["tasks"] == 0
    assert lc["tasks_checked"] == 0
    assert lc["ok"] is False and lc["not_ok_reason"] == lh.NO_TASKS
    assert lc["cutoff_equals_target_minus_h_minus_lag"] is False
    assert lc["all_information_cutoffs_before_target"] is False
    assert lc["all_targets_in_test_window"] is False
    # a normal run reports no reason
    assert _run(_linear_rows(), 1, horizons=(7,))["leakage_checks"]["not_ok_reason"] is None
    # the CLI writes the outputs for inspection but exits with the input-error status
    snap = _write_snapshot(tmp_path / "snap", history_only)
    out = tmp_path / "out"
    argv = ["long-horizon-compare", "--snapshot-dir", str(snap), "--out-dir", str(out)]
    assert main([*argv, "--lags", "1"]) == 3
    assert (out / "synthetic_v1" / "long_horizon.json").is_file()


@pytest.mark.parametrize(
    "snapshot_id", ["../escape", "..", ".", "", "a/b", "a\\b", "C:x", "CON", "nul.txt", "x.", 5]
)
def test_cli_rejects_unsafe_manifest_snapshot_id(tmp_path: Path, snapshot_id: object) -> None:
    snap = _write_snapshot(tmp_path / "snap", _linear_rows()[:400])
    manifest = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
    manifest["snapshot_id"] = snapshot_id
    (snap / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    before = _tree_hashes(snap)
    out = tmp_path / "out"
    out.mkdir()
    argv = ["long-horizon-compare", "--snapshot-dir", str(snap), "--out-dir", str(out)]
    assert main([*argv, "--lags", "1"]) == 3
    assert list(out.iterdir()) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "snap"]
    assert _tree_hashes(snap) == before


def test_loader_keeps_str_conversion_unless_strict_id_requested(tmp_path: Path) -> None:
    snap = _write_snapshot(tmp_path / "snap", _linear_rows()[:10])
    manifest = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
    manifest["snapshot_id"] = 5
    (snap / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert bt.load_snapshot(snap).snapshot_id == "5"  # existing commands: unchanged
    with pytest.raises(bt.SnapshotError, match="INVALID_SNAPSHOT_ID"):
        bt.load_snapshot(snap, require_str_snapshot_id=True)


def test_cli_rejects_output_folder_equal_to_snapshot(tmp_path: Path) -> None:
    # --out-dir is the snapshot's parent and the manifest id names the snapshot folder itself
    snap = _write_snapshot(tmp_path / "synthetic_v1", _linear_rows())  # leakage ok on its own
    before = _tree_hashes(snap)
    argv = ["long-horizon-compare", "--snapshot-dir", str(snap), "--out-dir", str(tmp_path)]
    assert main([*argv, "--lags", "1"]) == 3
    assert _tree_hashes(snap) == before


def test_cli_writes_outputs_and_keeps_snapshot(tmp_path: Path) -> None:
    snap = _write_snapshot(tmp_path / "snap", _linear_rows())
    before = _tree_hashes(snap)
    out = tmp_path / "out"
    argv = ["long-horizon-compare", "--snapshot-dir", str(snap), "--out-dir", str(out)]
    assert main([*argv, "--lags", "1"]) == 0
    js = out / "synthetic_v1" / "long_horizon.json"
    md = out / "synthetic_v1" / "long_horizon.md"
    first = (js.read_bytes(), md.read_bytes())
    assert main([*argv, "--lags", "1"]) == 0
    assert (js.read_bytes(), md.read_bytes()) == first
    assert _tree_hashes(snap) == before
    data = json.loads(first[0])
    assert data["status"] == "OFFLINE_POST_HOC_EVALUATION_ONLY"
    assert data["rules"]["horizons_days"] == list(lh.LONG_HORIZONS)
    assert "h365" in md.read_text(encoding="utf-8")
    assert main([*argv, "--lags", "0"]) == 2
    assert main([*argv[:3], "--out-dir", str(snap / "inside")]) == 2
