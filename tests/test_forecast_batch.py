"""SCRUM-72 run ledger: duplicates, failures, freshness, missing predictions (synthetic)."""

from __future__ import annotations

import copy
import json
import threading
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from agrihungry_ml.cli import main
from agrihungry_ml.models import forecast_artifact as fa
from agrihungry_ml.models import forecast_batch as fb
from test_baseline_compare import _tree_hashes, _write_snapshot
from test_forecast_artifact import FUJI, ONION, _row

BASE = date(2026, 12, 3)  # lag 1 -> cutoff 2026-12-02
SLOT = "base-2026-12-03-lag1"


def _snap(path: Path, day: str = "2026-12-02", price: int = 2000) -> Path:
    return _write_snapshot(path, [_row(day, price, ONION, "1kg")])


def _cli(snap: Path, ledger: Path, *extra: str) -> int:
    args = ["forecast-batch", "--snapshot-dir", str(snap), "--ledger-dir", str(ledger)]
    return main([*args, "--base-date", BASE.isoformat(), *extra])


def _result(ledger: Path, number: int) -> dict[str, Any]:
    return json.loads((ledger / SLOT / f"attempt-{number:04d}.result.json").read_text("utf-8"))


def _claim(ledger: Path, number: int) -> dict[str, Any]:
    return json.loads((ledger / SLOT / f"attempt-{number:04d}.claim.json").read_text("utf-8"))


def _ledger_hashes(ledger: Path) -> dict[str, str]:
    return _tree_hashes(ledger / SLOT)


def _names(ledger: Path) -> list[str]:
    return sorted(p.name for p in (ledger / SLOT).iterdir())


def _interrupt(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
    raise KeyboardInterrupt


def _tampering(change: Callable[[dict[str, Any]], None]) -> Callable[..., dict[str, Any]]:
    def build(snapshot_dir: Path, **kwargs: Any) -> dict[str, Any]:
        artifact = copy.deepcopy(fa.build_artifact(snapshot_dir, **kwargs))
        change(artifact)
        return artifact

    return build


def _series(artifact: dict[str, Any], with_points: bool) -> dict[str, Any]:
    return next(
        s
        for s in artifact["series"]
        if bool(s["predictions"]) is with_points and s["scope"] in fa.PRODUCING_SCOPES
    )


def test_rerun_is_a_verified_no_op_and_changed_input_appends(tmp_path: Path) -> None:
    snap, ledger = _snap(tmp_path / "snap"), tmp_path / "ledger"
    before = _tree_hashes(snap)
    assert _cli(snap, ledger) == 0
    first = _ledger_hashes(ledger)
    assert _names(ledger) == [
        "attempt-0001.claim.json",
        "attempt-0001.forecast_artifact.json",
        "attempt-0001.result.json",
    ]
    assert _cli(snap, ledger) == 0
    assert _ledger_hashes(ledger) == first
    assert _tree_hashes(snap) == before

    result = _result(ledger, 1)
    assert (result["outcome"], result["status"]) == (fb.COMPLETED, fb.LEDGER_STATUS)
    assert _claim(ledger, 1)["trigger"] == fb.FIRST_ATTEMPT

    changed = _snap(tmp_path / "snap2", price=2100)
    assert _cli(changed, ledger) == 0
    assert _claim(ledger, 2)["trigger"] == fb.INPUT_OR_CODE_CHANGED
    assert first.items() <= _ledger_hashes(ledger).items()
    # the earlier input is still recognised after a newer attempt
    both = _ledger_hashes(ledger)
    assert _cli(snap, ledger) == 0
    assert _ledger_hashes(ledger) == both


def test_changed_recorded_artifact_is_not_accepted_as_duplicate(tmp_path: Path) -> None:
    snap, ledger = _snap(tmp_path / "snap"), tmp_path / "ledger"
    assert _cli(snap, ledger) == 0
    with (ledger / SLOT / "attempt-0001.forecast_artifact.json").open("a") as fh:
        fh.write(" ")
    assert _cli(snap, ledger) == 3
    assert len(_names(ledger)) == 3


def test_input_failures_are_recorded_and_retried_as_new_attempts(tmp_path: Path) -> None:
    snap, ledger = _snap(tmp_path / "snap"), tmp_path / "ledger"
    rows = snap / "market_rows.csv"
    good = rows.read_bytes()
    rows.write_bytes(good + b"\n")
    assert _cli(snap, ledger) == 3
    assert _cli(snap, ledger) == 3
    for number in (1, 2):
        result = _result(ledger, number)
        assert (result["outcome"], result["error_code"]) == (
            fb.FAILED,
            "CHECKSUM_MISMATCH:market_rows.csv",
        )
    assert _claim(ledger, 2)["trigger"] == fb.RETRY_AFTER_FAILURE
    assert not list((ledger / SLOT).glob("*forecast_artifact*"))

    rows.write_bytes(good)
    assert _cli(snap, ledger) == 0
    assert _result(ledger, 3)["outcome"] == fb.COMPLETED


def test_missing_snapshot_is_a_recorded_failure(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger"
    assert _cli(tmp_path / "absent", ledger) == 3
    assert _result(ledger, 1)["error_code"] == "SNAPSHOT_FILES_MISSING"
    assert _claim(ledger, 1)["fingerprint"]["input_file_sha256"] is None


def test_unexpected_error_is_recorded_without_its_message(tmp_path: Path) -> None:
    def build(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise KeyError("price 12345")

    snap = _snap(tmp_path / "snap")
    report = fb.run_batch(snap, tmp_path / "ledger", base_date=BASE, build=build)
    assert report.result["error_code"] == "UNEXPECTED_KeyError"
    assert "12345" not in (report.slot / "attempt-0001.result.json").read_text("utf-8")


def test_interrupted_attempt_blocks_the_slot_until_explicitly_closed(tmp_path: Path) -> None:
    snap, ledger = _snap(tmp_path / "snap"), tmp_path / "ledger"
    with pytest.raises(KeyboardInterrupt):
        fb.run_batch(snap, ledger, base_date=BASE, build=_interrupt)
    assert _names(ledger) == ["attempt-0001.claim.json"]
    open_state = _ledger_hashes(ledger)
    assert _cli(snap, ledger) == 5
    assert _cli(snap, ledger, "--close-open-attempt", "2") == 2
    assert _ledger_hashes(ledger) == open_state

    assert _cli(snap, ledger, "--close-open-attempt", "1") == 0
    assert _result(ledger, 1)["error_code"] == fb.OPERATOR_CLOSED
    assert _result(ledger, 2)["outcome"] == fb.COMPLETED
    assert _cli(snap, ledger, "--close-open-attempt", "2") == 2  # already closed


def test_stop_between_artifact_and_result_is_not_a_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snap, ledger = _snap(tmp_path / "snap"), tmp_path / "ledger"
    publish = fb.publish_exclusive

    def stop_at_result(path: Path, text: str) -> bool:
        if path.name.endswith(".result.json"):
            raise KeyboardInterrupt
        return publish(path, text)

    monkeypatch.setattr(fb, "publish_exclusive", stop_at_result)
    with pytest.raises(KeyboardInterrupt):
        fb.run_batch(snap, ledger, base_date=BASE)
    monkeypatch.undo()
    assert _names(ledger) == ["attempt-0001.claim.json", "attempt-0001.forecast_artifact.json"]
    assert _cli(snap, ledger) == 5
    assert _cli(snap, ledger, "--close-open-attempt", "1") == 0
    assert (_result(ledger, 1)["outcome"], _result(ledger, 2)["outcome"]) == (
        fb.FAILED,
        fb.COMPLETED,
    )


def test_closed_attempt_cannot_be_completed_by_its_late_process(tmp_path: Path) -> None:
    snap, ledger = _snap(tmp_path / "snap"), tmp_path / "ledger"

    def build(snapshot_dir: Path, **kwargs: Any) -> dict[str, Any]:
        # an operator closes the attempt and reruns while this process is still working
        assert _cli(snapshot_dir, ledger, "--close-open-attempt", "1") == 0
        return fa.build_artifact(snapshot_dir, **kwargs)

    with pytest.raises(fb.LedgerError, match="ATTEMPT_CLOSED_BY_ANOTHER_PROCESS:1"):
        fb.run_batch(snap, ledger, base_date=BASE, build=build)
    assert _result(ledger, 1)["outcome"] == fb.FAILED
    assert _result(ledger, 2)["outcome"] == fb.COMPLETED


def test_losing_the_claim_race_runs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snap, ledger = _snap(tmp_path / "snap"), tmp_path / "ledger"
    assert _cli(snap, ledger) == 0
    state = _ledger_hashes(ledger)
    monkeypatch.setattr(fb, "read_attempts", lambda _slot: [])  # a read taken before the winner
    with pytest.raises(fb.SlotBusyError, match="CLAIM_LOST:1"):
        fb.run_batch(snap, ledger, base_date=BASE, build=_interrupt)
    assert _ledger_hashes(ledger) == state


def test_concurrent_runs_produce_one_result(tmp_path: Path) -> None:
    snap, ledger = _snap(tmp_path / "snap"), tmp_path / "ledger"
    barrier = threading.Barrier(8)
    seen: list[str] = []

    def worker() -> None:
        barrier.wait()
        try:
            report = fb.run_batch(snap, ledger, base_date=BASE)
        except fb.SlotBusyError:
            seen.append("busy")
        else:
            seen.append("duplicate" if report.duplicate else report.result["outcome"])

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(seen) == 8
    assert seen.count(fb.COMPLETED) == 1
    assert set(seen) <= {fb.COMPLETED, "busy", "duplicate"}
    assert len(_names(ledger)) == 3


@pytest.mark.parametrize(
    "damage",
    [
        lambda slot: (slot / "attempt-0001.claim.json").unlink(),
        lambda slot: (slot / "attempt-0001.result.json").write_text("{", encoding="utf-8"),
        lambda slot: (slot / "attempt-0003.claim.json").write_text("{}", encoding="utf-8"),
    ],
)
def test_inconsistent_ledger_is_refused(tmp_path: Path, damage: Callable[[Path], Any]) -> None:
    snap, ledger = _snap(tmp_path / "snap"), tmp_path / "ledger"
    assert _cli(snap, ledger) == 0
    damage(ledger / SLOT)
    state = _ledger_hashes(ledger)
    assert _cli(snap, ledger) == 3
    assert _ledger_hashes(ledger) == state


@pytest.mark.parametrize(
    ("observed", "code", "outcome", "points", "without"),
    [
        ("2026-11-25", 0, fb.COMPLETED, 4, {fa.REASON_NO_OBSERVATION: 9}),  # age 7 at cutoff
        (
            "2026-11-24",  # age 8
            4,
            fb.COMPLETED_NO_PREDICTIONS,
            0,
            {fa.REASON_STALE: 1, fa.REASON_NO_OBSERVATION: 9},
        ),
        ("2026-12-03", 4, fb.COMPLETED_NO_PREDICTIONS, 0, {fa.REASON_NO_OBSERVATION: 10}),
    ],
)
def test_freshness_boundary_and_run_without_any_prediction(
    tmp_path: Path, observed: str, code: int, outcome: str, points: int, without: dict[str, int]
) -> None:
    snap = _write_snapshot(tmp_path / "snap", [_row(observed, 3000, FUJI, "10개")])
    ledger = tmp_path / "ledger"
    assert _cli(snap, ledger) == code
    result = _result(ledger, 1)
    freshness = result["freshness"]
    assert (result["outcome"], freshness["prediction_points"]) == (outcome, points)
    assert freshness["producing_scope_series"] == 10
    assert freshness["producing_series_without_predictions"] == without
    assert freshness["last_source_date"] == observed
    state = _ledger_hashes(ledger)
    assert _cli(snap, ledger) == code  # a rerun keeps reporting the same outcome
    assert _ledger_hashes(ledger) == state


@pytest.mark.parametrize(
    ("value", "code"),
    [
        (None, "PREDICTION_NOT_FINITE"),
        (True, "PREDICTION_NOT_FINITE"),
        (float("nan"), "PREDICTION_NOT_FINITE"),
        (float("inf"), "PREDICTION_NOT_FINITE"),
        (0.0, "PREDICTION_NONPOSITIVE"),
        (-12.5, "PREDICTION_NONPOSITIVE"),
        (0.00004, "PREDICTION_ROUNDS_NONPOSITIVE"),
        (9999999999.99995, "PREDICTION_OUT_OF_RANGE"),
        (1e30, "PREDICTION_OUT_OF_RANGE"),
    ],
)
def test_invalid_value_is_rejected_not_treated_as_missing(value: Any, code: str) -> None:
    with pytest.raises(fb.OutputCheckError, match=code):
        fb.check_price(value)


@pytest.mark.parametrize("value", [3, 1234.5, 0.00005, 9999999999.99994])
def test_valid_value_boundaries(value: float) -> None:
    fb.check_price(value)


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (
            lambda a: _series(a, True)["predictions"][0].update(predicted_price=0.0),
            "PREDICTION_NONPOSITIVE",
        ),
        (
            lambda a: _series(a, True)["predictions"].pop(),
            "HORIZON_SET_INVALID",
        ),
        (
            lambda a: _series(a, True)["predictions"][3].update(horizon_days=365),
            "HORIZON_SET_INVALID",
        ),
        (
            lambda a: _series(a, True)["predictions"][0].update(target_date="2026-12-05"),
            "TARGET_DATE_MISMATCH",
        ),
        (
            lambda a: _series(a, True)["predictions"][0].update(upper_bound=2500.0),
            "UNVALIDATED_BOUND_PRESENT",
        ),
        (
            lambda a: _series(a, True).update(predictions=[]),
            "PREDICTION_PRESENCE_VIOLATES_SCOPE_OR_AGE",
        ),
        (
            lambda a: _series(a, False).update(predictions=_series(a, True)["predictions"]),
            "PREDICTION_PRESENCE_VIOLATES_SCOPE_OR_AGE",
        ),
        (
            lambda a: _series(a, False).update(internal_no_result_reason=None),
            "NO_RESULT_REASON_INCONSISTENT",
        ),
        (lambda a: a["series"].remove(_series(a, False)), "POLICY_SERIES_MISSING"),
        (lambda a: a["series"].append(a["series"][0]), "DUPLICATE_SERIES"),
        (lambda a: a.update(information_cutoff="2026-12-03"), "REQUEST_MISMATCH"),
    ],
)
def test_boundary_violation_fails_the_whole_attempt(
    tmp_path: Path, change: Callable[[dict[str, Any]], None], code: str
) -> None:
    report = fb.run_batch(
        _snap(tmp_path / "snap"), tmp_path / "ledger", base_date=BASE, build=_tampering(change)
    )
    assert (report.result["outcome"], report.result["error_code"]) == (fb.FAILED, code)
    assert not list(report.slot.glob("*forecast_artifact*"))


def test_usage_errors_write_nothing(tmp_path: Path) -> None:
    snap, ledger = _snap(tmp_path / "snap"), tmp_path / "ledger"
    assert _cli(snap, ledger, "--lag", "0") == 2
    assert _cli(snap, ledger, "--close-open-attempt", "1") == 2
    assert _cli(snap, snap / "ledger") == 2
    args = ["forecast-batch", "--snapshot-dir", str(snap), "--ledger-dir", str(ledger)]
    assert main([*args, "--base-date", "9999-12-31"]) == 2
    assert not ledger.exists() and not (snap / "ledger").exists()
