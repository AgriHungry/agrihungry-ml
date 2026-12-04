"""SCRUM-70 offline 52-week frame: nothing past the accepted horizons (synthetic rows)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from agrihungry_ml.cli import main
from agrihungry_ml.models import forecast_artifact as fa
from agrihungry_ml.models import weekly_year_artifact as wy
from test_baseline_compare import _tree_hashes, _write_snapshot
from test_forecast_artifact import CABBAGE, ONION, _row

BASE = date(2026, 12, 3)  # lag 1 -> cutoff 2026-12-02


def _daily_rows(first: date, last: date) -> list[dict[str, str]]:
    """Onion in one region, price = 1000 + days since ``first`` (error of persistence = h + lag)."""
    return [
        _row((first + timedelta(days=i)).isoformat(), 1000 + i, ONION, "1kg")
        for i in range((last - first).days + 1)
    ]


def _build(tmp_path: Path, rows: list[dict[str, str]], base: date = BASE) -> dict[str, Any]:
    return wy.build_year_artifact(_write_snapshot(tmp_path / "snap", rows), base_date=base, lag=1)


def _find(artifact: dict[str, Any], product: str, region: str = "3211") -> Any:
    (found,) = [
        s
        for s in artifact["series"]
        if (s["product_code"], s["source_region_code"]) == (product, region)
    ]
    return found


def test_only_accepted_weekly_horizons_hold_values_even_with_long_horizon_evidence(
    tmp_path: Path,
) -> None:
    snap = _write_snapshot(tmp_path / "snap", _daily_rows(date(2024, 11, 1), date(2026, 12, 2)))
    artifact = wy.build_year_artifact(snap, base_date=BASE, lag=1)
    short = fa.build_artifact(snap, base_date=BASE, lag=1)

    series = _find(artifact, "245")
    slots = series["weekly_slots"]
    assert [s["horizon_days"] for s in slots] == [7 * w for w in range(1, 53)]
    assert (slots[0]["target_date"], slots[-1]["target_date"]) == ("2026-12-10", "2027-12-02")
    assert all(
        s["target_date"] == (BASE + timedelta(days=s["horizon_days"])).isoformat() for s in slots
    )
    expected = {p["horizon_days"]: p["predicted_price"] for p in _find(short, "245")["predictions"]}
    valued = {s["horizon_days"]: s["predicted_price"] for s in slots if s["predicted_price"]}
    assert valued == {h: expected[h] for h in (7, 14, 28)}
    assert {s["no_value_reason"] for s in slots if s["horizon_days"] in valued} == {None}
    assert {s["no_value_reason"] for s in slots if s["horizon_days"] not in valued} == {
        wy.REASON_HORIZON
    }
    assert all(s["lower_bound"] is None and s["upper_bound"] is None for s in slots)

    # The post-hoc record scores h=35 and h=364, and still neither slot gets a value.
    evidence = artifact["post_hoc_evidence"]
    (rows,) = evidence["by_item_group"].values()
    by_h = {r["horizon_days"]: r for r in rows}
    for h in (35, 364):
        assert by_h[h]["common_n"] > 0
        assert by_h[h]["persistence_mae_krw"] == h + 1
    assert evidence["leakage_checks_ok"] is True
    assert evidence["uses_targets_after_information_cutoff"] is False  # window ends 11-29

    assert artifact["one_year_forecast"]["status"] == "UNMET"
    assert artifact["one_year_forecast"]["last_target_date_that_can_hold_a_value"] == "2026-12-31"
    assert artifact["model"]["model_version"] is None
    assert artifact["model"]["offline_reproduction_id"].startswith("offline-persistence-age7-")
    assert artifact["generated_at"] is None and artifact["interval"] is None
    assert artifact["display_freshness"]["last_displayable_service_date"] == "2026-12-10"


def test_series_without_values_keep_every_week_with_their_own_reason(tmp_path: Path) -> None:
    artifact = _build(
        tmp_path,
        [
            _row("2026-11-24", 2000, ONION, "1kg"),  # 8 days old at the cutoff
            _row("2026-12-02", 4000, CABBAGE, "1포기"),  # held item
        ],
    )
    expected = [
        (("245", "3211"), fa.REASON_STALE),
        (("245", "3214"), fa.REASON_NO_OBSERVATION),
        (("211", "3211"), fa.REASON_HELD),
    ]
    for key, reason in expected:
        series = _find(artifact, *key)
        assert (series["series_no_result_reason"], series["slots_with_value"]) == (reason, 0)
        assert len(series["weekly_slots"]) == 52
        assert {(s["predicted_price"], s["no_value_reason"]) for s in series["weekly_slots"]} == {
            (None, reason)
        }
    assert artifact["result_status"] == wy.NO_VALUES
    assert artifact["summary"]["slots"] == 20 * 52
    assert artifact["summary"]["slots_with_value"] == 0
    onion = next(i for i in artifact["items"] if i["product_code"] == "245")
    assert onion["regions_with_values"] == []
    assert onion["regions_without_values"]["3211"] == fa.REASON_STALE


def test_observations_after_the_cutoff_never_reach_a_slot(tmp_path: Path) -> None:
    rows = _daily_rows(date(2024, 11, 1), date(2025, 12, 31))
    base = date(2025, 12, 3)
    later = [{**r, "price_krw": "999999"} for r in rows if r["obs_date"] > "2025-12-02"]
    changed = [r for r in rows if r["obs_date"] <= "2025-12-02"] + later
    first = _build(tmp_path / "a", rows, base)
    second = _build(tmp_path / "b", changed, base)
    assert first["series"] == second["series"]
    assert first["result_status"] == wy.HAS_VALUES
    # The separate post-hoc record does read the later targets, and says so.
    assert first["post_hoc_evidence"]["uses_targets_after_information_cutoff"] is True
    assert first["post_hoc_evidence"] != second["post_hoc_evidence"]


def test_cli_is_deterministic_and_refuses_bad_input(tmp_path: Path) -> None:
    snap = _write_snapshot(tmp_path / "snap", [_row("2026-12-02", 2000, ONION, "1kg")])
    before = _tree_hashes(snap)
    args = ["forecast-year-artifact", "--snapshot-dir", str(snap), "--base-date", BASE.isoformat()]
    for out in ("a", "b"):
        assert main([*args, "--out-dir", str(tmp_path / out)]) == 0
    run = Path("synthetic_v1") / "base-2026-12-03-lag1"
    for name in ("forecast_year_artifact.json", "forecast_year_artifact.md"):
        assert (tmp_path / "a" / run / name).read_bytes() == (
            tmp_path / "b" / run / name
        ).read_bytes()
    written = json.loads((tmp_path / "a" / run / "forecast_year_artifact.json").read_text("utf-8"))
    assert written["summary"]["slots_with_value"] == 3
    assert main([*args, "--out-dir", str(snap / "out")]) == 2
    assert main([*args, "--lag", "0", "--out-dir", str(tmp_path / "c")]) == 2
    assert main([*args[:-1], "9999-12-01", "--out-dir", str(tmp_path / "c")]) == 2
    assert _tree_hashes(snap) == before
    manifest = json.loads((snap / "manifest.json").read_text("utf-8"))
    (snap / "manifest.json").write_text(
        json.dumps({**manifest, "snapshot_id": "../escape"}), encoding="utf-8"
    )
    assert main([*args, "--out-dir", str(tmp_path / "d")]) == 3
    with (snap / "market_rows.csv").open("a", encoding="utf-8") as fh:
        fh.write("\n")
    assert main([*args, "--out-dir", str(tmp_path / "d")]) == 3
    assert not (tmp_path / "c").exists() and not (tmp_path / "d").exists()
    assert not (tmp_path / "escape").exists()
