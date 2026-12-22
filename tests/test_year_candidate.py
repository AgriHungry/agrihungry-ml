"""SCRUM-70 offline 52-week candidate: time-ordered selection, holdout and abstention
(synthetic rows)."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from agrihungry_ml.cli import main
from agrihungry_ml.models import forecast_artifact as fa
from agrihungry_ml.models import year_candidate as yc
from test_baseline_compare import _tree_hashes, _write_snapshot
from test_forecast_artifact import CABBAGE, ONION, _row

BASE = date(2026, 12, 3)  # lag 1 -> cutoff 12-02, selection cutoff 2025-12-03, replay 2025-12-04
CUTOFF = date(2026, 12, 2)
SELECTION_CUTOFF = date(2025, 12, 3)
REPLAY_BASE = date(2025, 12, 4)
FIRST = date(2023, 1, 1)
P, S = "persistence", "seasonal_naive_52w"


def _yearly(day: date) -> int:
    """Repeats every 364 days, so seasonal naive is exact."""
    return 1000 + 10 * ((day - FIRST).days % 364)


def _trend(day: date) -> int:
    """Persistence error is h + lag, seasonal naive error is 364."""
    return 1000 + (day - FIRST).days


def _rows(
    price: Callable[[date], int], first: date = FIRST, last: date = CUTOFF
) -> list[dict[str, str]]:
    days = (first + timedelta(days=i) for i in range((last - first).days + 1))
    return [_row(d.isoformat(), price(d), ONION, "1kg") for d in days]


def _build(tmp_path: Path, rows: list[dict[str, str]], base: date = BASE) -> dict[str, Any]:
    return yc.build_year_candidate(_write_snapshot(tmp_path / "snap", rows), base_date=base, lag=1)


def _series(artifact: dict[str, Any], product: str = "245", region: str = "3211") -> Any:
    (found,) = [
        s
        for s in artifact["candidate_series"]
        if (s["product_code"], s["source_region_code"]) == (product, region)
    ]
    return found


def _group(artifact: dict[str, Any]) -> str:
    (group,) = artifact["evaluation"]["selection"]
    return group


def _selected(artifact: dict[str, Any]) -> list[str | None]:
    bands = artifact["evaluation"]["selection"][_group(artifact)]
    return [bands[b]["selected_model"] for b in yc.BAND_LABELS]


def test_every_week_gets_a_candidate_from_the_model_selected_on_older_targets(
    tmp_path: Path,
) -> None:
    artifact = _build(tmp_path, _rows(_yearly))
    assert _selected(artifact) == [S] * 5
    series = _series(artifact)
    slots = series["weekly_slots"]
    assert [s["horizon_days"] for s in slots] == [7 * w for w in range(1, 53)]
    assert series["weeks_with_candidate_value"] == 52
    for slot in slots[:-1]:
        assert slot["candidate_model"] == S
        assert slot["candidate_value"] == _yearly(date.fromisoformat(slot["target_date"]))
    # h=364 with lag 1: the seasonal window is cut at the cutoff and reads the persistence input
    last = slots[-1]
    assert last["seasonal_window_truncated"] is True
    assert last["baseline_values"][S] == last["baseline_values"][P] == _yearly(CUTOFF)
    assert all(s["accepted"] is False for s in slots)
    assert all(s["lower_bound"] is None and s["upper_bound"] is None for s in slots)

    ev = artifact["evaluation"]
    assert (ev["selection_cutoff"], ev["replay_base_date"]) == ("2025-12-03", "2025-12-04")
    assert ev["holdout_target_window"] == ["2025-12-04", "2026-12-02"]
    assert ev["leakage_checks"]["ok"] is True
    replay = ev["holdout"]["replay_origin"]["trajectories"]
    (trajectory,) = replay.values()
    # 52 slots, one year earlier; the last target is the base date itself and not yet known
    assert trajectory["states"] == {yc.SCORED: 51, yc.TARGET_NOT_YET: 1}
    totals = ev["holdout"]["replay_origin"]["totals_by_item_group"][_group(artifact)]
    assert (totals["n"], totals["max_horizon_days"]) == (51, 357)
    assert totals["candidate"]["mae_krw"] == 0
    # a perfect synthetic result still accepts nothing
    assert artifact["acceptance"]["status"] == yc.NOT_ACCEPTED
    assert artifact["acceptance"]["standing_reasons"]
    assert artifact["model"]["model_version"] is None
    assert artifact["generated_at"] is None and artifact["interval"] is None


def test_selection_sees_nothing_after_its_cutoff_and_a_failed_selection_is_reported(
    tmp_path: Path,
) -> None:
    changed = _rows(lambda d: _yearly(d) if d <= SELECTION_CUTOFF else 5000)
    first = _build(tmp_path / "a", _rows(_yearly))
    second = _build(tmp_path / "b", changed)
    assert first["evaluation"]["selection"] == second["evaluation"]["selection"]
    assert first["evaluation"]["holdout"] != second["evaluation"]["holdout"]
    # flat after the selection data closed: persistence wins the holdout the selection never saw
    (reasons,) = second["acceptance"]["reasons_by_item_group_and_band"].values()
    assert "SELECTED_NOT_LOWER_ON_HOLDOUT" in reasons["h35-91"]
    assert "SELECTED_NOT_LOWER_ON_ROWS_ISSUED_AFTER_SELECTION" in reasons["h35-91"]
    assert "SELECTED_NOT_LOWER_ON_REPLAY_ORIGIN" in reasons["h35-91"]


def test_nothing_after_the_candidate_cutoff_reaches_values_or_evidence(tmp_path: Path) -> None:
    base = date(2026, 6, 4)
    cutoff = base - timedelta(days=1)
    rows = _rows(_trend)
    later = _rows(lambda d: _trend(d) if d <= cutoff else 999999)
    first = _build(tmp_path / "a", rows, base)
    second = _build(tmp_path / "b", later, base)
    for key in ("candidate_series", "evaluation", "acceptance", "summary"):
        assert first[key] == second[key], key
    # short horizons beat a one-year lag on a trend: persistence everywhere, a flat line
    assert _selected(first) == [P] * 5
    values = {s["candidate_value"] for s in _series(first)["weekly_slots"]}
    assert values == {float(_trend(cutoff))}
    cell = first["evaluation"]["holdout"]["all_origins"]["by_horizon"][_group(first)]["35"]
    assert cell["common"][P]["mae_krw"] == 36
    assert cell["common"][S]["mae_krw"] == 364


def test_abstention_is_by_reason_and_never_filled_by_the_other_model(tmp_path: Path) -> None:
    # onion: a 60-day hole in the year the candidate's seasonal values come from
    hole = (date(2026, 3, 1), date(2026, 4, 29))
    rows = [
        r for r in _rows(_yearly) if not hole[0].isoformat() <= r["obs_date"] <= hole[1].isoformat()
    ]
    # held item with current data: evaluated, never given a candidate value
    rows += [_row("2026-12-02", 4000, CABBAGE, "1포기")]
    # another region whose last observation is 8 days old at the cutoff
    rows += [_row("2026-11-24", 2000, ONION, "1kg", region="3511")]
    artifact = _build(tmp_path, rows)

    onion = _series(artifact)
    missing = [s for s in onion["weekly_slots"] if s["candidate_value"] is None]
    assert missing
    assert {s["candidate_no_value_reason"] for s in missing} == {yc.REASON_NO_SEASONAL}
    assert all(s["baseline_values"][P] is not None for s in missing)

    stale = _series(artifact, "245", "3511")
    assert stale["weeks_with_candidate_value"] == 0
    assert {s["candidate_no_value_reason"] for s in stale["weekly_slots"]} == {yc.REASON_STALE}
    assert all(s["baseline_values"] == {P: None, S: None} for s in stale["weekly_slots"])

    cabbage = _series(artifact, "211")
    assert {
        (s["candidate_value"], s["candidate_no_value_reason"]) for s in cabbage["weekly_slots"]
    } == {(None, fa.REASON_HELD)}
    # one observation: nothing to select on, in any band
    group = cabbage["item_group"]
    reasons = artifact["acceptance"]["reasons_by_item_group_and_band"][group]
    assert set(map(tuple, reasons.values())) == {(yc.REASON_NO_SELECTION,)}
    assert artifact["summary"]["slots"] == 20 * 52

    trajectory = next(
        t
        for label, t in artifact["evaluation"]["holdout"]["replay_origin"]["trajectories"].items()
        if "/3211/200-245-" in label
    )
    assert sum(trajectory["states"].values()) == 52
    assert trajectory["states"][yc.TARGET_NO_ROW] > 0


def test_cli_is_deterministic_and_fails_when_there_is_nothing_to_select(tmp_path: Path) -> None:
    snap = _write_snapshot(tmp_path / "snap", _rows(_trend, first=date(2024, 6, 1)))
    before = _tree_hashes(snap)
    args = ["forecast-year-candidate", "--snapshot-dir", str(snap), "--base-date", BASE.isoformat()]
    for out in ("a", "b"):
        assert main([*args, "--out-dir", str(tmp_path / out)]) == 0
    run = Path("synthetic_v1") / "base-2026-12-03-lag1"
    for name in ("year_candidate.json", "year_candidate.md"):
        assert (tmp_path / "a" / run / name).read_bytes() == (
            tmp_path / "b" / run / name
        ).read_bytes()
    assert main([*args, "--out-dir", str(snap / "out")]) == 2
    assert main([*args, "--lag", "0", "--out-dir", str(tmp_path / "c")]) == 2
    assert _tree_hashes(snap) == before
    assert not (tmp_path / "c").exists()

    recent = _write_snapshot(tmp_path / "recent", _rows(_trend, first=date(2026, 1, 1)))
    args[2] = str(recent)
    assert main([*args, "--out-dir", str(tmp_path / "d")]) == 3
    written = json.loads((tmp_path / "d" / run / "year_candidate.json").read_text("utf-8"))
    assert written["evaluation"]["leakage_checks"]["not_ok_reason"] == "NO_TASKS"
    assert written["summary"]["slots_with_candidate_value"] == 0
    assert REPLAY_BASE.isoformat() == written["evaluation"]["replay_base_date"]
