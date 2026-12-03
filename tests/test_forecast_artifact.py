"""SCRUM-70 offline forecast artifact: provisional policy boundaries (synthetic rows)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from agrihungry_ml.cli import main
from agrihungry_ml.models import forecast_artifact as fa
from test_baseline_compare import _tree_hashes, _write_snapshot, row

BASE = date(2026, 12, 3)  # lag 1 -> cutoff 2026-12-02 (policy section 5)
FUJI = {"request_category_code": "400", "request_item_code": "411", "request_kind_code": "05"}
ONION = {"request_category_code": "200", "request_item_code": "245", "request_kind_code": "00"}
CABBAGE = {"request_category_code": "200", "request_item_code": "211", "request_kind_code": "03"}


def _row(day: str, price: int | None, ids: dict[str, str], unit: str, region: str = "3211") -> Any:
    return {
        **row(day, price, country=region, unit=unit),
        **ids,
        "item_key": ids["request_item_code"],
    }


def _build(tmp_path: Path, rows: list[dict[str, str]], lag: int = 1) -> dict[str, Any]:
    return fa.build_artifact(_write_snapshot(tmp_path / "snap", rows), base_date=BASE, lag=lag)


def _find(artifact: dict[str, Any], product: str, unit: str, region: str = "3211") -> Any:
    (found,) = [
        s
        for s in artifact["series"]
        if (s["product_code"], s["unit"], s["source_region_code"]) == (product, unit, region)
    ]
    return found


def test_seven_day_limit_is_measured_at_cutoff_and_ignores_missing_and_later_rows(
    tmp_path: Path,
) -> None:
    fresh = _find(_build(tmp_path / "a1", [_row("2026-11-25", 3000, FUJI, "10개")]), "411", "10개")
    assert fresh["age_days_at_cutoff"] == 7
    assert [(p["target_date"], p["predicted_price"]) for p in fresh["predictions"]] == [
        ("2026-12-04", 3000.0),
        ("2026-12-10", 3000.0),
        ("2026-12-17", 3000.0),
        ("2026-12-31", 3000.0),
    ]
    assert all(p["lower_bound"] is None and p["upper_bound"] is None for p in fresh["predictions"])

    stale_rows = [
        _row("2026-11-24", 3000, FUJI, "10개"),
        _row("2026-12-01", None, FUJI, "10개"),  # MISSING is not an observation
        _row("2026-12-03", 9000, FUJI, "10개"),  # after the cutoff
    ]
    stale = _find(_build(tmp_path / "a2", stale_rows), "411", "10개")
    assert stale["predictions"] == []
    assert stale["internal_no_result_reason"] == fa.REASON_STALE
    assert (stale["last_valid_observed_date"], stale["age_days_at_cutoff"]) == ("2026-11-24", 8)


def test_scope_horizons_and_unissued_service_fields(tmp_path: Path) -> None:
    artifact = _build(
        tmp_path,
        [
            _row("2026-12-02", 2000, ONION, "1kg"),
            _row("2026-12-02", 2100, ONION, "1kg", region="3511"),
            _row("2026-12-02", 4000, CABBAGE, "1포기"),
            _row("2026-12-02", 9000, ONION, "20kg"),  # unit outside the policy
        ],
    )
    for region, price in (("3211", 2000.0), ("3511", 2100.0)):
        points = _find(artifact, "245", "1kg", region)["predictions"]
        assert [p["horizon_days"] for p in points] == [1, 7, 14, 28]
        assert {p["predicted_price"] for p in points} == {price}
    expected = [
        (("245", "1kg", "3214"), fa.REASON_NO_OBSERVATION),  # no borrowing from other regions
        (("211", "1포기", "3211"), fa.REASON_HELD),
        (("245", "20kg", "3211"), fa.REASON_NOT_ELIGIBLE),
    ]
    for key, reason in expected:
        series = _find(artifact, *key)
        assert (series["predictions"], series["internal_no_result_reason"]) == ([], reason)
    assert artifact["model"]["model_version"] is None
    assert artifact["generated_at"] is None and artifact["interval"] is None
    assert artifact["one_year_forecast"]["status"] == "UNMET"
    assert artifact["summary"]["series"] == 21  # 4 policy items x 5 regions + the 20kg series
    assert artifact["summary"]["prediction_points"] == 8


def test_cli_is_deterministic_and_refuses_bad_input(tmp_path: Path) -> None:
    snap = _write_snapshot(tmp_path / "snap", [_row("2026-12-02", 2000, ONION, "1kg")])
    before = _tree_hashes(snap)
    args = ["forecast-artifact", "--snapshot-dir", str(snap), "--base-date", BASE.isoformat()]
    for out in ("a", "b"):
        assert main([*args, "--out-dir", str(tmp_path / out)]) == 0
    run = Path("synthetic_v1") / "base-2026-12-03-lag1"
    for name in ("forecast_artifact.json", "forecast_artifact.md"):
        assert (tmp_path / "a" / run / name).read_bytes() == (
            tmp_path / "b" / run / name
        ).read_bytes()
    written = json.loads((tmp_path / "a" / run / "forecast_artifact.json").read_text("utf-8"))
    assert written["status"] == fa.STATUS
    assert main([*args, "--out-dir", str(snap / "out")]) == 2
    assert main([*args, "--lag", "0", "--out-dir", str(tmp_path / "c")]) == 2
    assert _tree_hashes(snap) == before
    with (snap / "market_rows.csv").open("a", encoding="utf-8") as fh:
        fh.write("\n")
    assert main([*args, "--out-dir", str(tmp_path / "d")]) == 3
    assert not (tmp_path / "c").exists() and not (tmp_path / "d").exists()
