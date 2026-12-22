"""MARKET-only frozen snapshot: exclusion rules, null preservation, input checks, immutability."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agrihungry_ml import config
from agrihungry_ml.cli import main
from agrihungry_ml.collection import kamis_collector as kc
from agrihungry_ml.preprocessing import kamis_freeze as kf
from agrihungry_ml.preprocessing import kamis_quality as kq
from test_kamis_collector import (
    CREDS,
    FakeClock,
    Fetcher,
    _csv,
    _row,
    _run_with_rows,
    new_run,
    settings,
)

ROWS = [
    _row("평균", None, "11/02", "2,970"),
    _row("평년", None, "11/02", "3,457"),
    _row("평년", None, "11/03", "-"),  # null aggregate: still excluded
    _row("춘천", "중앙", "11/02", "2,970"),
    _row("춘천", "중앙", "11/03", "-"),  # null market price: kept as null, never 0
    _row("춘천", "중앙", "11/09", "1,000"),  # outside the request fragment
    _row("춘천", "신규시장", "11/02", "2,500"),  # no official market code
]


@pytest.fixture
def src(tmp_path: Path) -> tuple[kc.Run, Path]:
    run, pdir, _ = _run_with_rows(tmp_path, ROWS)
    return run, pdir


def _freeze(run: kc.Run, pdir: Path, out: Path) -> tuple[str, dict[str, str]]:
    return kf.freeze(run.run_dir, pdir, out)


def test_snapshot_keeps_in_range_market_rows_only(src: tuple[kc.Run, Path], tmp_path: Path) -> None:
    run, pdir = src
    out = tmp_path / "frozen" / "snap_v1"
    status, _ = _freeze(run, pdir, out)
    assert status == "CREATED"

    rows = _csv(out / kf.ROWS_FILE)
    assert [(r["src_marketname"], r["obs_date"]) for r in rows] == [
        ("중앙", "2026-11-02"),
        ("중앙", "2026-11-03"),
        ("신규시장", "2026-11-02"),
    ]
    assert {r["row_type"] for r in rows} == {kq.MARKET}
    null = rows[1]
    assert (null["price_krw"], null["price_status"], null["src_price"], null["disposition"]) == (
        "",
        "DASH",
        "-",
        "NULL_PRICE",
    )
    unknown = rows[2]
    assert (unknown["market_code"], unknown["market_code_status"]) == ("", "UNKNOWN")
    assert rows[0]["source_artifact"] and rows[0]["source_row_index"] == "3"

    obs = _csv(out / kf.OBSERVATIONS_FILE)
    assert [(o["market_name"], o["price_krw"]) for o in obs] == [
        ("신규시장", "2500"),
        ("중앙", "2970"),
    ]
    assert {o["row_type"] for o in obs} == {kq.MARKET}

    m = json.loads((out / kf.MANIFEST_FILE).read_text(encoding="utf-8"))
    c = m["counts"]
    assert (c["source_rows"], c["market_rows"], c["market_observations"]) == (7, 3, 2)
    assert c["excluded_rows"] == {
        "SOURCE_AVERAGE": 1,
        "SOURCE_NORMAL_YEAR": 2,
        "OTHER": 0,
        "MARKET_OUTSIDE_REQUEST_RANGE": 1,
        "MARKET_NONPOSITIVE_PRICE": 0,
    }
    assert c["market_rows_by_disposition"] == {"NULL_PRICE": 1, "OBSERVATION": 2}
    assert m["run"]["run_fingerprint"] == run.fingerprint
    assert m["outputs_sha256"][kf.ROWS_FILE] == kc.sha256_file(out / kf.ROWS_FILE)
    assert m["upstream"]["processed_files_sha256"]["rows.csv"] == kc.sha256_file(pdir / "rows.csv")
    assert [s["market_name"] for s in m["series"]] == ["신규시장", "중앙"]


def test_rerun_is_byte_identical_and_conflicts_are_refused(
    src: tuple[kc.Run, Path], tmp_path: Path
) -> None:
    run, pdir = src
    out = tmp_path / "snap"
    _, first = _freeze(run, pdir, out)
    before = {n: (out / n).read_bytes() for n in kf.SNAPSHOT_FILES}

    # A later code revision with identical modules/inputs keeps the recorded provenance.
    manifest = json.loads(before[kf.MANIFEST_FILE])
    manifest["provenance"] = {"created_by_source": {"revision": "older", "dirty": False}}
    (out / kf.MANIFEST_FILE).write_bytes(kf._dump(manifest).encode("utf-8"))
    kept = (out / kf.MANIFEST_FILE).read_bytes()
    assert _freeze(run, pdir, out)[0] == "UNCHANGED"
    assert (out / kf.MANIFEST_FILE).read_bytes() == kept
    (out / kf.MANIFEST_FILE).write_bytes(before[kf.MANIFEST_FILE])

    assert _freeze(run, pdir, out) == ("UNCHANGED", first)
    assert {n: (out / n).read_bytes() for n in kf.SNAPSHOT_FILES} == before

    # Interrupted write (no manifest yet): completed from the same bytes.
    (out / kf.MANIFEST_FILE).unlink()
    assert _freeze(run, pdir, out) == ("CREATED", first)

    for mutate in (
        lambda: (out / kf.ROWS_FILE).write_bytes(before[kf.ROWS_FILE].replace(b"\n", b"\r\n")),
        lambda: (out / kf.MANIFEST_FILE).write_bytes(before[kf.MANIFEST_FILE] + b" "),
        lambda: (out / "notes.txt").write_text("x", encoding="utf-8"),
    ):
        mutate()
        with pytest.raises(kc.CollectError, match="SNAPSHOT_CONFLICT"):
            _freeze(run, pdir, out)
        for n in kf.SNAPSHOT_FILES:
            (out / n).write_bytes(before[n])
        (out / "notes.txt").unlink(missing_ok=True)

    # Upstream run changed after freezing (valid, but a different checkpoint): refused.
    ck = run.run_dir / "checkpoint.json"
    data = json.loads(ck.read_text(encoding="utf-8"))
    data["sessions"].append({"requests_sent": 0})
    ck.write_text(kf._dump(data), encoding="utf-8")
    with pytest.raises(kc.CollectError, match="SNAPSHOT_CONFLICT"):
        _freeze(run, pdir, out)
    assert {n: (out / n).read_bytes() for n in kf.SNAPSHOT_FILES} == before


def _tamper_raw(run: kc.Run, pdir: Path) -> None:
    raw = next(run.raw_dir.glob("*.response.sanitized.json"))
    raw.write_bytes(raw.read_bytes() + b" ")


def _tamper_rows(run: kc.Run, pdir: Path) -> None:
    p = pdir / "rows.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("2970", "2971", 1), encoding="utf-8")


def _tamper_recorded(run: kc.Run, pdir: Path) -> None:
    p = pdir / "sample_metadata.json"
    meta = json.loads(p.read_text(encoding="utf-8"))
    meta["outputs"]["processed/observations.csv"] = "0" * 64
    p.write_text(json.dumps(meta), encoding="utf-8")


def _drop_metadata(run: kc.Run, pdir: Path) -> None:
    (pdir / "sample_metadata.json").unlink()


@pytest.mark.parametrize(
    ("tamper", "err"),
    [
        (_tamper_raw, "COMPLETED_ARTIFACT_MISSING_OR_CHANGED"),
        (_tamper_rows, "UPSTREAM_OUTPUT_MISSING_OR_CHANGED"),
        (_tamper_recorded, "UPSTREAM_OUTPUT_MISMATCH"),
        (_drop_metadata, "UPSTREAM_METADATA_MISSING"),
    ],
)
def test_changed_upstream_is_refused_before_writing(
    src: tuple[kc.Run, Path],
    tmp_path: Path,
    tamper,
    err: str,  # noqa: ANN001
) -> None:
    run, pdir = src
    tamper(run, pdir)
    out = tmp_path / "snap"
    with pytest.raises(kc.CollectError, match=err):
        _freeze(run, pdir, out)
    assert not out.exists()


def test_incomplete_run_is_refused(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock, regions=["3211", "3311"])
    kc.collect(run, CREDS, settings(max_requests=1), clock=clock, fetch=Fetcher())
    kq.build_outputs(run, tmp_path / "p", tmp_path / "r")
    with pytest.raises(kc.CollectError, match="RUN_NOT_COMPLETE"):
        _freeze(run, tmp_path / "p", tmp_path / "snap")
    assert not (tmp_path / "snap").exists()


def test_cli_freeze_reads_no_credentials(
    src: tuple[kc.Run, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _forbidden(*a: object, **k: object) -> None:
        raise AssertionError("credentials/dotenv must not be read")

    monkeypatch.setattr(config, "load_config", _forbidden)
    monkeypatch.setattr(config, "dotenv_values", _forbidden)
    run, pdir = src
    args = ["kamis-freeze-market", "--run-dir", str(run.run_dir), "--processed-dir", str(pdir),
            "--out", str(tmp_path / "snap")]  # fmt: skip
    assert main(args) == 0
    assert main(args) == 0
    assert "(UNCHANGED)" in capsys.readouterr().out
    _tamper_rows(run, pdir)
    assert main(args) == 3
    assert "UPSTREAM_OUTPUT_MISSING_OR_CHANGED" in capsys.readouterr().err
