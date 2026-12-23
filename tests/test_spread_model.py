"""SCRUM-125 ``lgbm-spread-v1``: no future information, the late-collection rules, artifacts
without wholesale data, and the unchanged output of ``lgbm-price-v1``. Synthetic data only."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agrihungry_ml.cli import main
from agrihungry_ml.models import service_forecast as sf
from agrihungry_ml.models import service_models as sm
from agrihungry_ml.models import wholesale_spread as ws
from test_service_forecast import BASE, CATALOG, CUTOFF, GENERATED, history_rows, write_csv

# Body hash of lgbm-price-v1 on ``history_rows()``, produced by the code before SCRUM-125.
PRICE_V1_BODY_SHA256 = "a4c22fb0d8272c3ecd946f5da5df05edef2a9f50da85cb9bc615ba3c77d330f1"
# Body hash of lgbm-spread-v1 on ``history_rows()`` and ``wholesale_csv()``, produced by the code
# before SCRUM-127.
SPREAD_V1_BODY_SHA256 = "05373277160e74e6a2678ed87644df866d086add2b9f3417cfba92b8dabd5299"
MAPPING = Path(__file__).resolve().parents[1] / "config" / "wholesale_items.json"
START = CUTOFF - timedelta(days=330)


def wholesale_csv(
    path: Path, *, last: dict[str, int] | None = None, future_factor: float | None = None
) -> Path:
    """Daily rows (no Sundays) for onion and apple; ``last[item] = n`` ends the item ``n`` days
    before the cutoff. ``future_factor`` adds days after the cutoff with scaled prices."""
    lines = ["item_key,trade_date,quantity_kg,amount_krw,row_count"]
    for item, base in (("onion", 900.0), ("apple", 3000.0)):
        end = CUTOFF - timedelta(days=(last or {}).get(item, 0))
        if future_factor is not None:
            end = CUTOFF + timedelta(days=5)
        day, t = START, 0
        while day <= end:
            if day.weekday() != 6:
                price = base * (1 + 0.2 * math.sin(t / 15))
                if future_factor is not None and day > CUTOFF:
                    price *= future_factor
                lines.append(f"{item},{day.isoformat()},1000.000,{price * 1000:.0f},3")
            day, t = day + timedelta(days=1), t + 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def forecast(csv: Path, out: Path, *extra: str, model: str = "lgbm-spread-v1") -> dict[str, Any]:
    argv = ["service-forecast", "--history-csv", str(csv), "--out-dir", str(out)]
    argv += ["--base-date", BASE.isoformat(), "--generated-at", GENERATED]
    argv += ["--catalog", str(CATALOG), "--wholesale-mapping", str(MAPPING)]
    if model:
        argv += ["--model", model]
    assert main([*argv, *extra]) == 0
    return json.loads((out / sf.BODY_FILE).read_text(encoding="utf-8"))


def header(out: Path) -> dict[str, Any]:
    return json.loads((out / sf.HEADER_FILE).read_text(encoding="utf-8"))


def assert_recorded_as(out: Path, body: dict[str, Any], name: str, evaluation_id: str) -> None:
    h = header(out)
    assert (h["model_version"], h["evaluation_id"]) == (name, evaluation_id)
    assert h["batch_key"] == f"{name}-{BASE:%Y%m%d}" and len(h) == 10
    assert body["model_version"] == name


def assert_recorded_as_price(out: Path, body: dict[str, Any]) -> None:
    assert_recorded_as(out, body, "lgbm-price-v1", sm.LGBM_EVALUATION_ID)
    assert body["model"]["wholesale"]["requested_model_version"] == "lgbm-spread-v1"


def assert_recorded_as_spread(out: Path, body: dict[str, Any]) -> None:
    assert_recorded_as(out, body, "lgbm-spread-v1", sm.SPREAD_EVALUATION_ID)
    assert "requested_model_version" not in body["model"]["wholesale"]


def predictions(body: dict[str, Any], item: str) -> list[Any]:
    return [s["predictions"] for s in body["series"] if s["item_key"] == item]


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("spread")
    history = write_csv(root / "h.csv", history_rows())
    healthy = wholesale_csv(root / "wh.csv")
    return {
        "root": root,
        "history": history,
        "wholesale": healthy,
        "price": forecast(history, root / "price", model="lgbm-price-v1"),
        "spread": forecast(history, root / "spread", "--wholesale-csv", str(healthy), model=""),
    }


# --- features -------------------------------------------------------------------------------


def test_trailing_price_is_the_seven_day_volume_weighted_price() -> None:
    qty = np.array([1.0, 0, 0, 0, 0, 0, 0, 3.0, 0, 0, 0, 0, 0, 0, 0])
    amount = qty * np.array([10.0] + [0] * 6 + [20.0] + [0] * 7)
    price = ws.trailing_price(qty, amount)
    assert price[0] == price[6] == 10 and price[7] == price[13] == 20
    assert np.isnan(price[14])  # no trade in the last seven days


def test_features_never_use_settlements_after_the_cutoff() -> None:
    days = [START + timedelta(days=i) for i in range(200)]
    rows = {d: (10.0, 100.0 + i) for i, d in enumerate(days)}
    cutoff = days[150]
    changed = {d: (q, a * 9 if d > cutoff else a) for d, (q, a) in rows.items()}
    points = [(d, 50.0) for d in days[:151]]
    a = ws.build_item(rows, cutoff=cutoff, hold_days=7)
    b = ws.build_item(changed, cutoff=cutoff, hold_days=7)
    assert a.last_day == b.last_day == cutoff and a.rows_ignored_after_cutoff == 49
    assert len(a.price) == 151
    for delay in (0, 2):
        x = ws.series_features(points, a, cutoff=cutoff, delay=delay)
        y = ws.series_features(points, b, cutoff=cutoff, delay=delay)
        np.testing.assert_array_equal(x[1], y[1])
        np.testing.assert_array_equal(x[2], y[2])
    # a day's feature reads the wholesale price of ``delay`` days earlier
    _, spread, _ = ws.series_features(points, a, cutoff=cutoff, delay=2)
    assert spread[100] == pytest.approx(math.log(50.0 / a.price[98]))
    with pytest.raises(AssertionError, match="HISTORY_AFTER_CUTOFF"):
        ws.series_features([*points, (days[160], 1.0)], a, cutoff=cutoff, delay=0)


def test_late_collection_holds_the_last_wholesale_price_only() -> None:
    rows = {START + timedelta(days=i): (10.0, 100.0 + i * i) for i in range(100)}
    cutoff = START + timedelta(days=120)
    item = ws.build_item(rows, cutoff=cutoff, hold_days=7)
    last = item.price[99]
    assert item.last_day == START + timedelta(days=99)
    assert (item.price[100:107] == last).all() and np.isnan(item.price[-1])
    # the retail part stays current
    points = [(START + timedelta(days=i), 40.0 if i < 100 else 80.0) for i in range(105)]
    _, spread, _ = ws.series_features(points, item, cutoff=START + timedelta(days=104), delay=0)
    assert spread[104] == pytest.approx(math.log(80.0 / last))


def test_wholesale_rows_after_the_cutoff_do_not_change_the_artifact(
    runs: dict[str, Any], tmp_path: Path
) -> None:
    changed = wholesale_csv(tmp_path / "wh.csv", future_factor=5.0)
    body = forecast(runs["history"], tmp_path / "out", "--wholesale-csv", str(changed))
    assert body == runs["spread"]
    assert body["model"]["wholesale"]["cutoff"] == CUTOFF.isoformat()


def test_wholesale_lag_moves_the_wholesale_cutoff(runs: dict[str, Any], tmp_path: Path) -> None:
    extra = ("--wholesale-csv", str(runs["wholesale"]), "--wholesale-lag", "3")
    body = forecast(runs["history"], tmp_path / "out", *extra)
    info = body["model"]["wholesale"]
    assert info["cutoff"] == (CUTOFF - timedelta(days=2)).isoformat()
    assert all(e["last_day"] <= info["cutoff"] for e in info["items"].values())


# --- the service model ------------------------------------------------------------------------


def test_default_model_uses_the_spread(runs: dict[str, Any]) -> None:
    body = runs["spread"]
    assert body["model_version"] == "lgbm-spread-v1" == sm.DEFAULT_MODEL
    assert body["model"]["features"][-2:] == list(ws.SPREAD_FEATURES)
    info = body["model"]["wholesale"]
    assert info["status"] == "OK" and sum(info["series_by_route"].values()) == 28
    assert predictions(body, "onion") != predictions(runs["price"], "onion")
    assert_recorded_as_spread(runs["root"] / "spread", body)
    assert set(body) == set(runs["price"])  # no new top-level key for the BE


def test_path_reuse_of_the_last_wholesale_price(runs: dict[str, Any], tmp_path: Path) -> None:
    late = wholesale_csv(tmp_path / "wh.csv", last={"onion": 3, "apple": 7})
    # the market-closed Sunday 7 days before the cutoff was collected: apple is exactly 7 days old
    with late.open("a", encoding="utf-8") as fh:
        fh.write(f"apple,{(CUTOFF - timedelta(days=7)).isoformat()},0.000,0,0\n")
    body = forecast(runs["history"], tmp_path / "out", "--wholesale-csv", str(late))
    info = body["model"]["wholesale"]
    assert {k: e["age_days"] for k, e in info["items"].items()} == {"apple": 7, "onion": 3}
    assert info["series_by_route"] == {sm.SPREAD_REUSED: 28}
    assert body["summary"]["series_with_predictions"] == 28


def test_eight_days_is_past_the_reuse_limit(runs: dict[str, Any], tmp_path: Path) -> None:
    late = wholesale_csv(tmp_path / "wh.csv", last={"apple": 7})  # last row 8 days old
    info = forecast(runs["history"], tmp_path / "out", "--wholesale-csv", str(late))["model"]
    assert info["wholesale"]["items"]["apple"]["age_days"] == 8
    assert info["wholesale"]["items"]["apple"]["route"] == sm.PRICE_ONLY_STALE


def test_path_stale_item_switches_that_item_to_price_only(
    runs: dict[str, Any], tmp_path: Path
) -> None:
    late = wholesale_csv(tmp_path / "wh.csv", last={"apple": 12})
    body = forecast(runs["history"], tmp_path / "out", "--wholesale-csv", str(late))
    info = body["model"]["wholesale"]
    assert info["items"]["apple"]["route"] == sm.PRICE_ONLY_STALE
    assert info["series_by_route"][sm.PRICE_ONLY_STALE] == 14
    assert predictions(body, "apple") == predictions(runs["price"], "apple")
    assert predictions(body, "onion") != predictions(runs["price"], "onion")
    assert_recorded_as_spread(tmp_path / "out", body)  # only some series are price-only


@pytest.mark.parametrize(
    ("case", "status"),
    [
        ("stale", "NO_USABLE_ITEM"),
        ("none", "NOT_PROVIDED"),
        ("absent", "FILE_UNUSABLE"),
        ("garbage", "FILE_UNUSABLE"),
        ("binary", "FILE_UNUSABLE"),
        ("empty", "NO_USABLE_ITEM"),
    ],
)
def test_path_everything_price_only_still_writes_the_artifact(
    runs: dict[str, Any],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case: str,
    status: str,
) -> None:
    path = tmp_path / "wh.csv"
    if case == "stale":
        wholesale_csv(path, last={"onion": 9, "apple": 30})
    elif case == "garbage":
        path.write_text("not,the,header\n", encoding="utf-8")
    elif case == "binary":
        path.write_bytes(b"\xff\xfe\x00broken")
    elif case == "empty":
        path.write_text("item_key,trade_date,quantity_kg,amount_krw,row_count\n", "utf-8")
    extra = () if case == "none" else ("--wholesale-csv", str(path))
    capsys.readouterr()
    body = forecast(runs["history"], tmp_path / "out", *extra)
    summary = json.loads(capsys.readouterr().out)
    assert body["model"]["wholesale"]["status"] == status
    assert body["model"]["wholesale"]["series_by_route"] == {sm.PRICE_ONLY_ALL: 28}
    assert_recorded_as_price(tmp_path / "out", body)
    assert summary["model_version"] == "lgbm-price-v1"
    assert summary["requested_model_version"] == "lgbm-spread-v1"
    assert summary["batch_key"] == f"lgbm-price-v1-{BASE:%Y%m%d}"
    # the same forecast as lgbm-price-v1 on the same input: only the model description differs
    same = ("model_version", "model")
    assert {k: v for k, v in body.items() if k not in same} == {
        k: v for k, v in runs["price"].items() if k not in same
    }


def test_an_item_with_a_short_wholesale_history_is_price_only(
    runs: dict[str, Any], tmp_path: Path
) -> None:
    path = wholesale_csv(tmp_path / "wh.csv")
    recent = (CUTOFF - timedelta(days=20)).isoformat()
    kept = [
        line
        for line in path.read_text("utf-8").splitlines()
        if not line.startswith("apple,") or line.split(",")[1] > recent
    ]
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    body = forecast(runs["history"], tmp_path / "out", "--wholesale-csv", str(path))
    assert body["model"]["wholesale"]["items"]["apple"]["route"] == sm.PRICE_ONLY_SHORT
    assert predictions(body, "apple") == predictions(runs["price"], "apple")
    assert predictions(body, "onion") != predictions(runs["price"], "onion")


def test_an_unexpected_wholesale_error_does_not_fail_the_batch(
    runs: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ws, "build_item", lambda *a, **k: 1 / 0)
    extra = ("--wholesale-csv", str(runs["wholesale"]))
    body = forecast(runs["history"], tmp_path / "out", *extra)
    assert body["model"]["wholesale"]["status"] == "UNEXPECTED_ZeroDivisionError"
    assert body["series"] == runs["price"]["series"]
    assert_recorded_as_price(tmp_path / "out", body)


def test_a_spread_output_that_fails_a_check_falls_back_to_price_only(
    runs: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, calls = sf.check_export, []

    def first_fails(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise sf.ExportCheckError("PREDICTION_RATIO_OUT_OF_RANGE")
        return real(*args, **kwargs)

    monkeypatch.setattr(sf, "check_export", first_fails)
    extra = ("--wholesale-csv", str(runs["wholesale"]))
    body = forecast(runs["history"], tmp_path / "out", *extra)
    assert body["series"] == runs["price"]["series"]
    status = body["model"]["wholesale"]["status"]
    assert status == "SPREAD_FAILED_CHECK_PREDICTION_RATIO_OUT_OF_RANGE"
    assert_recorded_as_price(tmp_path / "out", body)


def test_lgbm_price_v1_output_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGRIHUNGRY_ML_COMMIT", raising=False)
    path = write_csv(tmp_path / "h.csv", history_rows())
    result = sf.run(
        model=sm.LgbmPriceV1(),
        history_csv=path,
        catalog_path=CATALOG,
        out_dir=tmp_path / "out",
        base_date=date(2026, 11, 30),
        lag=1,
        generated_at=GENERATED,
    )
    assert result.written.header == {
        "artifact_schema": 2,
        "artifact_id": "agrihungry-forecast-batch-v2",
        "batch_key": "lgbm-price-v1-20261130",
        "model_version": "lgbm-price-v1",
        "generated_at": GENERATED,
        "base_date": "2026-11-30",
        "prediction_interval": "D1_D7_D14_D28",
        "forecast_file": "forecast_artifact.json",
        "forecast_sha256": PRICE_V1_BODY_SHA256,
        "evaluation_id": "scrum115-boosting-v1-test-20251130-20261129",
    }


def test_the_spread_model_output_is_unchanged(runs: dict[str, Any]) -> None:
    body = (runs["root"] / "spread" / sf.BODY_FILE).read_bytes()
    assert hashlib.sha256(body).hexdigest() == SPREAD_V1_BODY_SHA256
