"""SCRUM-116 ``service-forecast``: leakage, determinism, pre-export checks, CSV contract, header.

Synthetic prices only. The real ``lgbm-price-v1`` model runs on a small synthetic history
(module fixtures, a few seconds each); checks and CSV handling use a fake persistence model.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from agrihungry_ml.cli import main
from agrihungry_ml.models import service_forecast as sf
from agrihungry_ml.models import service_models as sm

# The 2-item service (SCRUM-116) as a fixed fixture: the 28-series behaviour must not regress.
CATALOG = Path(__file__).resolve().parent / "fixtures" / "kamis_service_catalog_two_items.json"
SERVICE = Path(__file__).resolve().parents[1] / "config" / "kamis_service_catalog.json"
BASE = date(2026, 11, 30)
CUTOFF = BASE - timedelta(days=1)
GENERATED = "2026-12-09T10:00:00"
DAYS = 330
PRODUCTS = {"245": "onion", "411": "apple"}
HEADER = ["source_region_code", "product_code", "price_date", "price"]


def _catalog() -> sf.ServiceCatalog:
    return sf.load_catalog(CATALOG)


def history_rows(
    *,
    after_cutoff_factor: float | None = None,
    stop_before: dict[tuple[str, str], int] | None = None,
    extra_future_days: int = 3,
) -> list[list[str]]:
    """Daily prices for the 28 series ending at the cutoff (+ ``extra_future_days`` after it).

    ``after_cutoff_factor`` multiplies every price dated after the cutoff (the "future").
    ``stop_before[(region, product)] = n`` ends that series ``n`` days before the cutoff.
    """
    rng = random.Random(11)  # noqa: S311 - deterministic test data
    cat = _catalog()
    rows: list[list[str]] = []
    start = CUTOFF - timedelta(days=DAYS)
    for ref in cat.refs:
        base = 2000 if ref.product_code == "245" else 20000
        off = int(ref.source_region_code) % 7
        stop = (stop_before or {}).get((ref.source_region_code, ref.product_code), 0)
        for t in range(DAYS + 1 + extra_future_days):
            day = start + timedelta(days=t)
            if day > CUTOFF - timedelta(days=stop) and day <= CUTOFF:
                continue
            if day <= CUTOFF and rng.random() < 0.08:
                continue
            price = base * (1 + 0.1 * math.sin(t / 20 + off)) + off * 10 + rng.gauss(0, base / 100)
            if after_cutoff_factor is not None and day > CUTOFF:
                price *= after_cutoff_factor
            rows.append([ref.source_region_code, ref.product_code, day.isoformat(), f"{price:.2f}"])
    return rows


def write_csv(path: Path, rows: list[list[str]], header: list[str] | None = None) -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header or HEADER)
        w.writerows(rows)
    return path


def cli(csv_path: Path, out: Path, *extra: str) -> list[str]:
    return [
        "service-forecast",
        "--history-csv",
        str(csv_path),
        "--out-dir",
        str(out),
        "--base-date",
        BASE.isoformat(),
        "--generated-at",
        GENERATED,
        "--catalog",
        str(CATALOG),
        "--model",  # these tests are the lgbm-price-v1 contract; the default model is tested
        "lgbm-price-v1",  # in test_spread_model.py
        *extra,
    ]


def load(out: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    body = json.loads((out / sf.BODY_FILE).read_text(encoding="utf-8"))
    header = json.loads((out / sf.HEADER_FILE).read_text(encoding="utf-8"))
    return body, header


@pytest.fixture(scope="module")
def baseline(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("svc")
    path = write_csv(root / "h.csv", history_rows())
    assert main(cli(path, root / "a")) == 0
    assert main(cli(path, root / "b")) == 0
    return {"root": root, "csv": path}


# --- real model: leakage and determinism ----------------------------------------------------


def test_prices_after_the_cutoff_do_not_change_the_forecast(
    baseline: dict[str, Any], tmp_path: Path
) -> None:
    changed = write_csv(tmp_path / "h.csv", history_rows(after_cutoff_factor=3.0))
    assert main(cli(changed, tmp_path / "out")) == 0
    ref_body, ref_header = load(baseline["root"] / "a")
    body, header = load(tmp_path / "out")
    assert body["input"]["rows_ignored_after_cutoff"] == 28 * 3
    assert body["input"]["csv_sha256"] != ref_body["input"]["csv_sha256"]  # the file differs ...
    body["input"]["csv_sha256"] = ref_body["input"]["csv_sha256"]
    assert body == ref_body  # ... and nothing else, down to the used-rows hash
    assert header["forecast_sha256"] != ref_header["forecast_sha256"]  # only via csv_sha256
    assert body["input"]["used_rows_sha256"] == ref_body["input"]["used_rows_sha256"]


def test_prices_after_the_cutoff_are_not_even_read_into_the_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[date] = []

    class Spy(FakeModel):
        def run(self, history, *, base_date, lag):  # type: ignore[no-untyped-def]
            seen.extend(d for pts in history.values() for d, _ in pts)
            return super().run(history, base_date=base_date, lag=lag)

    path = write_csv(tmp_path / "h.csv", history_rows(after_cutoff_factor=5.0))
    sf.run(**run_args(path, tmp_path / "out", Spy()))
    assert seen and max(seen) == CUTOFF


def test_same_input_twice_is_byte_identical(baseline: dict[str, Any]) -> None:
    for name in (sf.BODY_FILE, sf.HEADER_FILE):
        assert (baseline["root"] / "a" / name).read_bytes() == (
            baseline["root"] / "b" / name
        ).read_bytes()


def test_rerun_into_the_same_folder_is_unchanged_and_a_changed_input_conflicts(
    baseline: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = baseline["root"] / "a"
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    capsys.readouterr()
    assert main(cli(baseline["csv"], out)) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "UNCHANGED"
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert main(cli(baseline["csv"], out, "--generated-at", "2026-12-09T10:00:01")) == 3
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_body_and_header_contract(baseline: dict[str, Any]) -> None:
    body, header = load(baseline["root"] / "a")
    raw = (baseline["root"] / "a" / sf.BODY_FILE).read_bytes()
    assert list(header) == sorted(header)  # sorted keys, stable bytes
    assert set(header) == {
        "artifact_schema",
        "artifact_id",
        "batch_key",
        "model_version",
        "generated_at",
        "base_date",
        "prediction_interval",
        "forecast_file",
        "forecast_sha256",
        "evaluation_id",
    }
    assert header["artifact_schema"] == 2
    assert header["artifact_id"] == "agrihungry-forecast-batch-v2"
    assert header["model_version"] == "lgbm-price-v1"
    assert header["batch_key"] == "lgbm-price-v1-20261130"
    assert header["prediction_interval"] == "D1_D7_D14_D28"
    assert header["generated_at"] == GENERATED
    assert header["base_date"] == "2026-11-30"
    assert header["forecast_file"] == sf.BODY_FILE
    assert header["forecast_sha256"] == hashlib.sha256(raw).hexdigest()
    for key, limit in (("batch_key", 64), ("model_version", 64), ("evaluation_id", 128)):
        assert (
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", header[key]) and len(header[key]) <= limit
        )
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", header["generated_at"])

    assert body["artifact_id"] == "agrihungry-service-forecast-v1"
    assert body["status"] == "SERVICE_REFERENCE"
    assert body["model_version"] == "lgbm-price-v1"
    assert body["information_cutoff"] == "2026-11-29"
    assert body["availability_lag_days"] == 1
    assert body["interval"] == {
        "lower_quantile": 0.1,
        "upper_quantile": 0.9,
        "nominal_coverage": 0.8,
        "calibrated": False,
    }
    assert body["summary"]["series"] == 28 and body["summary"]["prediction_points"] == 112
    assert len(body["series"]) == 28
    identities = {tuple(s[f] for f in sf_identity()) for s in body["series"]}
    assert len(identities) == 28
    for s in body["series"]:
        assert [p["horizon_days"] for p in s["predictions"]] == [1, 7, 14, 28]
        for p in s["predictions"]:
            assert p["target_date"] == (BASE + timedelta(days=p["horizon_days"])).isoformat()
            assert p["lower_bound"] <= p["predicted_price"] <= p["upper_bound"]
            for v in (p["predicted_price"], p["lower_bound"], p["upper_bound"]):
                assert v > 0 and round(v, 4) == v  # DECIMAL(14,4)
    assert body["model"]["train_label_window"]["last_target_date"] <= "2026-11-29"
    assert body["model"]["config"]["seed"] == 115


def sf_identity() -> tuple[str, ...]:
    return (
        "category_code",
        "product_code",
        "variety_code",
        "grade_code",
        "unit",
        "source_region_code",
    )


def test_a_series_that_stopped_long_ago_is_recorded_with_a_reason(tmp_path: Path) -> None:
    stop = {("3111", "245"): 20, ("3112", "411"): 20, ("3211", "245"): 20}
    path = write_csv(tmp_path / "h.csv", history_rows(stop_before=stop))
    assert main(cli(path, tmp_path / "out")) == 0
    body, _ = load(tmp_path / "out")
    assert body["summary"]["series_with_predictions"] == 25
    assert body["summary"]["no_result_reasons"] == {"LAST_OBSERVATION_OLDER_THAN_LIMIT": 3}
    missing = [s for s in body["series"] if not s["predictions"]]
    assert len(missing) == 3 and all(s["age_days_at_cutoff"] >= 20 for s in missing)


# --- fake model: pre-export checks ----------------------------------------------------------


class FakeModel:
    name = "fake-v1"
    evaluation_id = "fake-evaluation"

    def __init__(self, tweak: Any = None, interval: bool = True) -> None:
        self.tweak = tweak
        self.interval = interval

    def run(self, history, *, base_date, lag):  # type: ignore[no-untyped-def]
        out: dict[sm.SeriesRef, dict[int, sm.Forecast]] = {}
        skipped: dict[sm.SeriesRef, str] = {}
        for ref, pts in history.items():
            if not pts:
                skipped[ref] = sm.NO_OBSERVATION
                continue
            last = pts[-1][1]
            out[ref] = {
                h: sm.Forecast(last, last * 0.9, last * 1.1) if self.interval else sm.Forecast(last)
                for h in sm.HORIZONS
            }
        if self.tweak:
            self.tweak(out, skipped)
        interval = {"lower_quantile": 0.1, "upper_quantile": 0.9} if self.interval else None
        return sm.ModelOutput(out, skipped, {"name": "fake"}, interval)


def run_args(path: Path, out: Path, model: Any) -> dict[str, Any]:
    return {
        "model": model,
        "history_csv": path,
        "catalog_path": CATALOG,
        "out_dir": out,
        "base_date": BASE,
        "lag": 1,
        "generated_at": GENERATED,
    }


@pytest.fixture(scope="module")
def small_csv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_csv(tmp_path_factory.mktemp("small") / "h.csv", history_rows())


def first(out: dict[Any, dict[int, sm.Forecast]]) -> tuple[Any, dict[int, sm.Forecast]]:
    ref = sorted(out)[0]
    return ref, out[ref]


def _set(h: int, **kw: Any):  # type: ignore[no-untyped-def]
    def tweak(out, skipped):  # type: ignore[no-untyped-def]
        ref, per_h = first(out)
        f = per_h[h]
        per_h[h] = sm.Forecast(
            kw.get("point", f.point), kw.get("lower", f.lower), kw.get("upper", f.upper)
        )

    return tweak


def _drop_horizon(out, skipped):  # type: ignore[no-untyped-def]
    del first(out)[1][28]


def _drop_series_silently(out, skipped):  # type: ignore[no-untyped-def]
    ref, _ = first(out)
    del out[ref]


def _drop_series_n(n: int, reason: str = sm.TOO_FEW_OBSERVATIONS):  # type: ignore[no-untyped-def]
    def tweak(out, skipped):  # type: ignore[no-untyped-def]
        for ref in sorted(out)[:n]:
            del out[ref]
            skipped[ref] = reason

    return tweak


def _ratio(h: int, k: float):  # type: ignore[no-untyped-def]
    def tweak(out, skipped):  # type: ignore[no-untyped-def]
        ref, per_h = first(out)
        p = per_h[h].point * k
        per_h[h] = sm.Forecast(p, p * 0.99, p * 1.01)

    return tweak


@pytest.mark.parametrize(
    ("tweak", "code"),
    [
        (_set(1, point=-1.0), "PREDICTION_NONPOSITIVE"),
        (_set(1, point=0.0), "PREDICTION_NONPOSITIVE"),
        (_set(1, point=float("nan")), "PREDICTION_NOT_FINITE"),
        (_set(1, point=float("inf")), "PREDICTION_NOT_FINITE"),
        (_set(1, point=1e12, lower=1e11, upper=2e12), "PREDICTION_OUT_OF_RANGE"),
        (_set(1, point=0.00001, lower=0.000001, upper=0.0001), "PREDICTION_ROUNDS_NONPOSITIVE"),
        (_set(1, lower=-5.0), "LOWER_BOUND_NONPOSITIVE"),
        (_set(1, upper=float("nan")), "UPPER_BOUND_NOT_FINITE"),
        (_set(1, lower=3000.0, upper=1000.0), "LOWER_BOUND_ABOVE_UPPER_BOUND"),  # reversed
        (_set(1, lower=1.0, upper=2.0), "PREDICTION_OUTSIDE_INTERVAL"),
        (_set(1, upper=None), "INTERVAL_ONLY_ONE_BOUND"),
        (_set(1, lower=None), "INTERVAL_ONLY_ONE_BOUND"),
        (_ratio(7, 0.49), "PREDICTION_RATIO_OUT_OF_RANGE"),
        (_ratio(7, 2.01), "PREDICTION_RATIO_OUT_OF_RANGE"),
        (_drop_horizon, "HORIZON_SET_INVALID"),
        (_drop_series_silently, "MISSING_SERIES_WITHOUT_REASON"),
        (_drop_series_n(1, "SOMETHING_ELSE"), "UNKNOWN_SKIP_REASON"),
        (_drop_series_n(5), "TOO_FEW_SERIES_WITH_FORECAST"),
    ],
)
def test_pre_export_check_rejects_and_writes_nothing(
    small_csv: Path, tmp_path: Path, tweak: Any, code: str
) -> None:
    out = tmp_path / "out"
    with pytest.raises(sf.ExportCheckError, match=f"^{code}$"):
        sf.run(**run_args(small_csv, out, FakeModel(tweak)))
    assert not out.exists()


def test_ratio_boundaries_and_missing_threshold_are_inclusive(
    small_csv: Path, tmp_path: Path
) -> None:
    sf.run(**run_args(small_csv, tmp_path / "a", FakeModel(_ratio(7, 2.0))))
    sf.run(**run_args(small_csv, tmp_path / "b", FakeModel(_ratio(7, 0.5))))
    result = sf.run(**run_args(small_csv, tmp_path / "c", FakeModel(_drop_series_n(4))))
    assert result.artifact["summary"]["series_with_predictions"] == 24
    assert result.artifact["summary"]["no_result_reasons"] == {sm.TOO_FEW_OBSERVATIONS: 4}


def test_a_stale_series_with_a_forecast_is_rejected(tmp_path: Path) -> None:
    rows = history_rows(stop_before={("3111", "245"): 20})
    path = write_csv(tmp_path / "h.csv", rows)

    # the fake forecasts every series that has any observation, however old
    with pytest.raises(sf.ExportCheckError, match="^LAST_OBSERVATION_TOO_OLD$"):
        sf.run(**run_args(path, tmp_path / "out", FakeModel()))
    assert not (tmp_path / "out").exists()


def test_model_without_interval_exports_null_bounds(small_csv: Path, tmp_path: Path) -> None:
    result = sf.run(**run_args(small_csv, tmp_path / "out", FakeModel(interval=False)))
    body, header = load(tmp_path / "out")
    assert body["interval"] is None
    assert all(
        p["lower_bound"] is None and p["upper_bound"] is None
        for s in body["series"]
        for p in s["predictions"]
    )
    assert header["model_version"] == "fake-v1" and header["batch_key"] == "fake-v1-20261130"
    assert result.written.created


def test_interval_declaration_must_match_the_bounds(small_csv: Path, tmp_path: Path) -> None:
    class Liar(FakeModel):
        def run(self, history, *, base_date, lag):  # type: ignore[no-untyped-def]
            out = super().run(history, base_date=base_date, lag=lag)
            out.interval = None  # declares "no interval" but bounds are present
            return out

    with pytest.raises(sf.ExportCheckError, match="^INTERVAL_DECLARATION_MISMATCH$"):
        sf.run(**run_args(small_csv, tmp_path / "out", Liar()))


def test_cli_check_failure_exit_code_and_stdout(
    small_csv: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(sm.MODELS, "fake-v1", lambda: FakeModel(_set(1, point=-1.0)))
    code = main(cli(small_csv, tmp_path / "out", "--model", "fake-v1"))
    captured = capsys.readouterr()
    assert code == 4 and not (tmp_path / "out").exists()
    lines = captured.out.strip().splitlines()
    assert len(lines) == 1
    summary = json.loads(lines[0])
    assert summary["status"] == "CHECK_FAILED" and summary["reason"] == "PREDICTION_NONPOSITIVE"
    assert summary["exit_code"] == 4 and summary["prediction_points"] is None
    assert "-1.0" not in captured.out + captured.err


def test_cli_success_summary_has_counts_and_no_prices(
    small_csv: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(sm.MODELS, "fake-v1", lambda: FakeModel(_drop_series_n(2)))
    assert main(cli(small_csv, tmp_path / "out", "--model", "fake-v1")) == 0
    out = capsys.readouterr().out
    summary = json.loads(out)
    assert summary["status"] == "CREATED" and out.count("\n") == 1
    assert (summary["series_total"], summary["series_with_predictions"]) == (28, 26)
    assert (summary["series_missing"], summary["prediction_points"]) == (2, 104)
    assert summary["elapsed_seconds"] >= 0 and summary["batch_key"] == "fake-v1-20261130"
    assert set(summary) >= {"peak_memory_mb", "forecast_sha256", "reason", "exit_code"}


def test_unknown_model_and_bad_usage(small_csv: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        main(cli(small_csv, tmp_path / "out", "--model", "nope"))
    assert exc.value.code == 2
    assert main(cli(small_csv, tmp_path / "out", "--lag", "0")) == 2
    with pytest.raises(SystemExit) as exc:
        main(["service-forecast", "--history-csv", str(small_csv)])
    assert exc.value.code == 2


def test_invalid_generated_at_is_an_input_error(small_csv: Path, tmp_path: Path) -> None:
    for bad in ("2026-12-09", "2026-12-09T10:00:00+09:00", "2026-13-09T10:00:00", "x"):
        assert main(cli(small_csv, tmp_path / "out", "--generated-at", bad)) == 3
    assert not (tmp_path / "out").exists()


# --- input CSV contract ---------------------------------------------------------------------


def _csv_case(tmp_path: Path, mutate: Any, header: list[str] | None = None) -> Path:
    rows = history_rows()
    mutate(rows)
    return write_csv(tmp_path / "bad.csv", rows, header)


@pytest.mark.parametrize(
    ("mutate", "code", "line"),
    [
        (lambda r: r[4].__setitem__(3, ""), "EMPTY_VALUE", 6),
        (lambda r: r[4].__setitem__(0, "9999"), "UNKNOWN_REGION_CODE", 6),
        (lambda r: r[4].__setitem__(1, "211"), "UNKNOWN_PRODUCT_CODE", 6),  # cabbage: not served
        (lambda r: r[4].__setitem__(1, "999"), "UNKNOWN_PRODUCT_CODE", 6),
        (lambda r: r[4].__setitem__(2, "2026-13-01"), "INVALID_DATE", 6),
        (lambda r: r[4].__setitem__(2, "20261101"), "INVALID_DATE", 6),
        (lambda r: r[4].__setitem__(3, "abc"), "INVALID_PRICE", 6),
        (lambda r: r[4].__setitem__(3, "NaN"), "INVALID_PRICE", 6),
        (lambda r: r[4].__setitem__(3, "Infinity"), "INVALID_PRICE", 6),
        (lambda r: r[4].__setitem__(3, "0"), "NONPOSITIVE_PRICE", 6),
        (lambda r: r[4].__setitem__(3, "-100"), "NONPOSITIVE_PRICE", 6),
        (lambda r: r[4].__setitem__(3, "1e12"), "PRICE_OUT_OF_RANGE", 6),
        (lambda r: r.append(list(r[4])), "DUPLICATE_ROW", None),
        (lambda r: r[4].append("x"), "WRONG_COLUMN_COUNT", 6),
        # malformed rows are rejected even when dated after the cutoff
        (lambda r: r[-1].__setitem__(3, "-1"), "NONPOSITIVE_PRICE", None),
    ],
)
def test_malformed_rows_reject_the_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mutate: Any,
    code: str,
    line: int | None,
) -> None:
    path = _csv_case(tmp_path, mutate)
    assert main(cli(path, tmp_path / "out")) == 3
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["status"] == "INPUT_ERROR" and summary["reason"] == code
    assert f"error: {code}" in captured.err
    if line:
        assert f"(line {line})" in captured.err
    assert not (tmp_path / "out").exists()


def test_header_and_file_level_problems(tmp_path: Path) -> None:
    catalog = _catalog()
    cutoff = CUTOFF
    wrong = write_csv(tmp_path / "w.csv", [], ["region", "product", "date", "price"])
    with pytest.raises(sf.ServiceInputError, match="HEADER_MISMATCH"):
        sf.read_history(wrong, catalog, cutoff=cutoff)
    extra = write_csv(tmp_path / "e.csv", [], [*HEADER, "extra"])
    with pytest.raises(sf.ServiceInputError, match="HEADER_MISMATCH"):
        sf.read_history(extra, catalog, cutoff=cutoff)
    empty = write_csv(tmp_path / "n.csv", [])
    with pytest.raises(sf.ServiceInputError, match="HISTORY_CSV_HAS_NO_ROWS"):
        sf.read_history(empty, catalog, cutoff=cutoff)
    binary = tmp_path / "b.csv"
    binary.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(sf.ServiceInputError, match="HISTORY_CSV_NOT_UTF8"):
        sf.read_history(binary, catalog, cutoff=cutoff)
    with pytest.raises(sf.ServiceInputError, match="HISTORY_CSV_UNREADABLE"):
        sf.read_history(tmp_path / "missing.csv", catalog, cutoff=cutoff)


def test_valid_rows_after_the_cutoff_are_counted_but_not_used(tmp_path: Path) -> None:
    rows = history_rows(extra_future_days=5)
    path = write_csv(tmp_path / "h.csv", rows)
    inp = sf.read_history(path, _catalog(), cutoff=CUTOFF)
    assert inp.rows_total == len(rows)
    assert inp.rows_ignored_after_cutoff == 28 * 5
    assert inp.rows_used == inp.rows_total - 28 * 5
    assert inp.last_price_date == CUTOFF
    assert all(d <= CUTOFF for pts in inp.history.values() for d, _ in pts)
    # crlf line endings and a BOM are accepted; blank lines are skipped
    data = ("\ufeff" + ",".join(HEADER) + "\r\n" + "3111,245,2026-11-01,2000\r\n\r\n").encode()
    (tmp_path / "c.csv").write_bytes(data)
    assert sf.read_history(tmp_path / "c.csv", _catalog(), cutoff=CUTOFF).rows_used == 1


def test_catalog_maps_codes_to_the_artifact_identity() -> None:
    cat = _catalog()
    assert len(cat.regions) == 14 and len(cat.refs) == 28
    onion = cat.products["245"]
    apple = cat.products["411"]
    assert (onion.category_code, onion.variety_code, onion.grade_code, onion.unit) == (
        "200",
        "00",
        "04",
        "1kg",
    )
    assert (apple.category_code, apple.variety_code, apple.grade_code) == ("400", "05", "04")
    assert set(cat.products) == set(PRODUCTS)


def test_history_does_not_depend_on_row_order(tmp_path: Path) -> None:
    rows = history_rows()
    shuffled = list(rows)
    random.Random(3).shuffle(shuffled)  # noqa: S311
    a = sf.read_history(write_csv(tmp_path / "a.csv", rows), _catalog(), cutoff=CUTOFF)
    b = sf.read_history(write_csv(tmp_path / "b.csv", shuffled), _catalog(), cutoff=CUTOFF)
    assert a.history == b.history and a.used_rows_sha256 == b.used_rows_sha256


# --- the real service catalog (SCRUM-121): 12 items, 166 combinations -------------------------

NEW_PRODUCTS = {"418", "232", "258", "225", "151", "246", "213", "242", "214", "316"}


def wide_rows(days: int, *, extra: list[tuple[str, str]] | None = None) -> list[list[str]]:
    """Daily rows ending at the cutoff for every service combination (+ ``extra`` pairs)."""
    catalog = sf.load_catalog(SERVICE)
    pairs = [(r.source_region_code, r.product_code) for r in catalog.refs] + (extra or [])
    rng = random.Random(121)  # noqa: S311 - deterministic test data
    return [
        [region, product, (CUTOFF - timedelta(days=t)).isoformat(), f"{rng.uniform(990, 1010):.2f}"]
        for region, product in pairs
        for t in range(days)
    ]


def wide_args(path: Path, out: Path, model: Any) -> dict[str, Any]:
    return {**run_args(path, out, model), "catalog_path": SERVICE}


def test_service_catalog_series_are_the_service_combinations() -> None:
    catalog = sf.load_catalog(SERVICE)
    assert set(catalog.products) == set(PRODUCTS) | NEW_PRODUCTS
    assert len(catalog.refs) == len(set(catalog.refs)) == 166
    assert catalog.excluded == {("3112", "418"), ("3211", "213")}
    pairs = {(r.source_region_code, r.product_code) for r in catalog.refs}
    assert not pairs & catalog.excluded and len(pairs) == 166
    for product in ("245", "411"):  # kept items stay in all 14 regions, identity unchanged
        assert sum(r.product_code == product for r in catalog.refs) == 14
        assert catalog.products[product] == _catalog().products[product]


def test_min_series_rule_keeps_24_of_28() -> None:
    assert sf.min_series_with_forecast(28) == 24
    assert sf.min_series_with_forecast(166) == 143  # ceil(166 * 24 / 28)
    for n in range(1, 400):
        need = sf.min_series_with_forecast(n)
        assert need * 28 >= n * 24 > (need - 1) * 28


def test_proportional_threshold_on_the_service_catalog(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "h.csv", wide_rows(3))
    ok = sf.run(**wide_args(path, tmp_path / "ok", FakeModel(_drop_series_n(23))))
    assert ok.artifact["summary"]["series"] == 166
    assert ok.artifact["summary"]["series_with_predictions"] == 143
    with pytest.raises(sf.ExportCheckError, match="^TOO_FEW_SERIES_WITH_FORECAST$"):
        sf.run(**wide_args(path, tmp_path / "no", FakeModel(_drop_series_n(24))))
    assert not (tmp_path / "no").exists()


def test_rows_of_an_excluded_region_are_validated_but_not_used(tmp_path: Path) -> None:
    rows = wide_rows(2, extra=[("3112", "418"), ("3211", "213")])
    inp = sf.read_history(
        write_csv(tmp_path / "h.csv", rows), sf.load_catalog(SERVICE), cutoff=CUTOFF
    )
    assert inp.rows_total == len(rows) == 168 * 2
    assert inp.rows_used == 166 * 2 and inp.rows_ignored_after_cutoff == 0
    assert len(inp.history) == 166
    bad = [*rows, ["3112", "418", CUTOFF.isoformat(), "1"]]  # duplicate of an excluded row
    with pytest.raises(sf.ServiceInputError, match="DUPLICATE_ROW"):
        sf.read_history(write_csv(tmp_path / "d.csv", bad), sf.load_catalog(SERVICE), cutoff=CUTOFF)


def test_real_model_forecasts_every_service_combination(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_csv(tmp_path / "h.csv", wide_rows(60))
    argv = cli(path, tmp_path / "out", "--catalog", str(SERVICE))  # the later --catalog wins
    assert main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["series_total"], summary["series_with_predictions"]) == (166, 166)
    assert summary["prediction_points"] == 166 * 4
    body, _ = load(tmp_path / "out")
    assert {s["product_code"] for s in body["series"]} == set(PRODUCTS) | NEW_PRODUCTS


def test_catalog_without_service_items_is_an_input_error(tmp_path: Path) -> None:
    sample = SERVICE.parent / "kamis_sample_catalog.json"
    with pytest.raises(sf.ServiceInputError, match="CATALOG_INVALID"):
        sf.load_catalog(sample)
    with pytest.raises(sf.ServiceInputError, match="CATALOG_UNREADABLE"):
        sf.load_catalog(tmp_path / "missing.json")
