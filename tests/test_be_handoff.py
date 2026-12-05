"""SCRUM-71 ML -> BE handoff package (``be-handoff``). SYNTHETIC input only, network blocked."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from agrihungry_ml import handoff_synthetic as synthetic
from agrihungry_ml.cli import main
from agrihungry_ml.models import be_handoff as bh
from agrihungry_ml.models import forecast_batch as fb
from agrihungry_ml.preprocessing import region_daily as rd
from agrihungry_ml.preprocessing import region_daily_export as export
from test_kamis_collector import CATALOG, no_network  # noqa: F401 - autouse: blocks sockets


def _run(out: Path, *extra: str) -> int:
    return main(["be-handoff", "--out-dir", str(out), "--catalog", str(CATALOG), *extra])


def _files(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _handoff(out: Path, attempt: int = 1) -> dict[str, Any]:
    return _json(out / "package" / f"attempt-{attempt:02d}" / bh.HANDOFF_FILE)


def test_sample_keeps_legacy_formats_and_declares_test_values(tmp_path: Path) -> None:
    assert _run(tmp_path, "--region-daily") == 0
    package = tmp_path / "package"
    handoff = _handoff(tmp_path)

    for name, digest in handoff["files_sha256"].items():
        assert hashlib.sha256((package / name).read_bytes()).hexdigest() == digest
    source = tmp_path / "synthetic-input" / "frozen" / synthetic.SNAPSHOT_ID
    assert _files(package / "snapshot") == _files(source)  # byte copy

    artifact = _json(package / bh.ARTIFACT_FILE)
    assert (artifact["artifact_id"], artifact["status"]) == (
        "scrum70-offline-forecast-v1",
        "OFFLINE_PROVISIONAL_NOT_FOR_SERVICE",
    )
    assert artifact["generated_at"] is artifact["interval"] is None
    assert artifact["model"]["model_version"] is None

    p = handoff["predictions"]
    assert handoff["status"] == bh.STATUS
    assert (handoff["data_origin"], handoff["team_approval"]) == ("synthetic", None)
    assert (p["generated_at"], p["information_cutoff"], p["points"]) == (
        "2026-11-07T09:30:00",
        "2026-11-06",
        4,
    )
    assert p["prediction_intervals"] == {str(h): f"VERIFY_H{h}D" for h in (1, 7, 14, 28)}
    assert p["batch_key"].startswith("verify-20261107-l1-") and p["batch_key"].endswith("-a01")
    assert len(p["batch_key"]) <= 64 and len(p["model_version"]) <= 64
    assert handoff["actuals"]["calc_rule_version"] == rd.RULE_VERSION
    assert handoff["collection"]["collected_at"] is None
    assert handoff["catalog_requirements"] == [
        {
            "category_code": "200",
            "product_code": "245",
            "variety_code": "00",
            "grade_code": "04",
            "unit": "1kg",
            "source_region_code": "3211",
        }
    ]

    config = (package / "attempt-01" / bh.BE_CONFIG_FILE).read_text(encoding="utf-8")
    assert f'batch-key: "{p["batch_key"]}"' in config
    assert 'generated-at: "2026-11-07T09:30:00"' in config
    assert (package / "snapshot").resolve().as_posix() in config


def test_region_daily_export_is_exact_and_invents_no_rows(tmp_path: Path) -> None:
    assert _run(tmp_path, "--region-daily") == 0
    exported = _json(tmp_path / "package" / bh.REGION_DAILY_FILE)
    assert [
        (
            r["price_date"],
            r["status"],
            r["price"],
            r["valid_market_count"],
            r["missing_market_count"],
        )
        for r in exported["rows"]
    ] == [
        ("2026-11-02", "TRADED", "2000.0000", 1, 0),
        ("2026-11-03", "TRADED", "2102.5000", 2, 0),  # exact even median, no rounding
        ("2026-11-05", "MISSING", None, 0, 1),  # 11-04 has no source row and no entry
        ("2026-11-06", "TRADED", "2200.0000", 1, 1),
    ]
    assert exported["counts"] == {"rows": 4, "by_status": {"MISSING": 1, "TRADED": 3}}
    assert {r["source_region_code"] for r in exported["rows"]} == {"3211"}


def test_exact_decimal_refuses_instead_of_rounding() -> None:
    assert export.exact_decimal(Fraction(5971, 2)) == "2985.5000"
    assert export.exact_decimal(Fraction(9999999999)) == "9999999999.0000"
    with pytest.raises(rd.AggregationError, match="PRICE_EXCEEDS_SCALE"):
        export.exact_decimal(Fraction(1, 3))
    with pytest.raises(rd.AggregationError, match="PRICE_OUT_OF_RANGE"):
        export.exact_decimal(Fraction(10**10))


def test_rerun_is_a_noop_and_fresh_directory_reproduces_the_key(tmp_path: Path) -> None:
    assert _run(tmp_path / "a") == 0
    before = _files(tmp_path / "a")
    assert _run(tmp_path / "a") == 0
    assert _files(tmp_path / "a") == before
    assert _run(tmp_path / "b") == 0
    assert _handoff(tmp_path / "a") == _handoff(tmp_path / "b")


def test_new_attempt_gets_a_new_key_and_leaves_the_first_untouched(tmp_path: Path) -> None:
    assert _run(tmp_path) == 0
    first = _files(tmp_path / "package")
    assert _run(tmp_path, "--attempt", "2") == 0
    after = _files(tmp_path / "package")
    assert {k: after[k] for k in first} == first
    a, b = _handoff(tmp_path, 1)["predictions"], _handoff(tmp_path, 2)["predictions"]
    assert a["batch_key"] != b["batch_key"] and b["batch_key"].endswith("-a02")
    same = ("model_version", "generated_at", "base_date", "prediction_intervals")
    assert [a[k] for k in same] == [b[k] for k in same]

    assert _run(tmp_path, "--attempt", "3", "--batch-key", a["batch_key"]) == 3
    assert not (tmp_path / "package" / "attempt-03").exists()


def test_changed_metadata_on_the_same_attempt_is_a_conflict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(tmp_path) == 0
    before = _files(tmp_path)
    assert _run(tmp_path, "--generated-at", "2026-11-07T10:00:00") == 3
    assert "HANDOFF_CONFLICT" in capsys.readouterr().err
    assert _files(tmp_path) == before


def test_handoff_json_is_published_last(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    published: list[str] = []
    real = fb.publish_exclusive

    def record(path: Path, text: str) -> bool:
        if "package" in path.parts:
            published.append(path.name)
            if path.name == bh.HANDOFF_FILE:
                raise OSError("interrupted")
        return real(path, text)

    monkeypatch.setattr(fb, "publish_exclusive", record)
    assert _run(tmp_path, "--region-daily") == 3
    assert published[-1] == bh.HANDOFF_FILE
    attempt = tmp_path / "package" / "attempt-01"
    assert not (attempt / bh.HANDOFF_FILE).exists()  # no completion marker on partial output

    monkeypatch.setattr(fb, "publish_exclusive", real)
    assert _run(tmp_path, "--region-daily") == 0
    assert (attempt / bh.HANDOFF_FILE).is_file()


@pytest.mark.parametrize(
    "extra",
    [
        ["--generated-at", "2026-11-07T09:30:00+09:00"],
        ["--generated-at", "2026-13-07T09:30:00"],
        ["--generated-at", "2026-11-07T09:30:00.1234567"],
        ["--batch-key", "x" * 65],
        ["--model-version", " padded"],
        ["--attempt", "0"],
    ],
)
def test_invalid_metadata_writes_no_package(tmp_path: Path, extra: list[str]) -> None:
    assert _run(tmp_path, *extra) == 3
    assert not (tmp_path / "package").exists()
    assert not (tmp_path / "ledger").exists()


def test_synthetic_input_cannot_be_declared_kamis(tmp_path: Path) -> None:
    assert _run(tmp_path, "--data-origin", "kamis") == 2
    assert not list(tmp_path.iterdir())


def test_existing_snapshot_is_read_only_and_needs_explicit_declarations(tmp_path: Path) -> None:
    snapshot = synthetic.ensure_snapshot(tmp_path / "input", CATALOG)
    before = _files(snapshot)
    out = tmp_path / "out"
    base = ["--snapshot-dir", str(snapshot)]
    assert _run(out, *base) == 2
    declared = [
        *base,
        *("--base-date", "2026-11-07"),
        *("--generated-at", "2026-11-07T11:00:00.123456"),
        *("--data-origin", "synthetic"),
    ]
    assert _run(snapshot / "nested", *declared) == 2
    assert _run(out, *declared) == 0
    assert _handoff(out)["predictions"]["generated_at_source"] == "EXPLICIT_ARGUMENT"
    assert _files(snapshot) == before


def test_stale_input_and_broken_snapshot_produce_no_package(tmp_path: Path) -> None:
    snapshot = synthetic.ensure_snapshot(tmp_path / "input", CATALOG)

    def request(base_date: date) -> bh.Request:
        return bh.Request(base_date, 1, "synthetic", "2026-12-01T09:00:00", "EXPLICIT_ARGUMENT")

    with pytest.raises(bh.HandoffError, match="NO_PREDICTION_POINTS"):
        bh.build_package(snapshot, tmp_path / "stale", request(date(2026, 12, 1)))
    rows = snapshot / "market_rows.csv"
    rows.write_bytes(rows.read_bytes() + b"\n")
    with pytest.raises(bh.HandoffError, match="ML_BATCH_FAILED:CHECKSUM_MISMATCH"):
        bh.build_package(snapshot, tmp_path / "broken", request(synthetic.BASE_DATE))
    assert not (tmp_path / "stale" / "package").exists()
    assert not (tmp_path / "broken" / "package").exists()
