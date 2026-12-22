"""SCRUM-71 opt-in v2 side output of ``be-handoff`` (``--evaluation-id``). SYNTHETIC input only."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from agrihungry_ml import handoff_synthetic as synthetic
from agrihungry_ml.models import be_handoff as bh
from agrihungry_ml.models import forecast_batch as fb
from test_be_handoff import _files, _handoff, _json, _run
from test_kamis_collector import CATALOG, no_network  # noqa: F401 - autouse: blocks sockets

EVAL = "eval-2026.12.07_local"
V2 = Path("package") / "attempt-01" / bh.V2_DIR
V2_FILES = {
    f"package/attempt-01/{bh.V2_DIR}/{bh.ARTIFACT_FILE}",
    f"package/attempt-01/{bh.V2_DIR}/{bh.V2_MARKER_FILE}",
}


def _v2(out: Path) -> tuple[dict[str, Any], bytes]:
    return _json(out / V2 / bh.V2_MARKER_FILE), (out / V2 / bh.ARTIFACT_FILE).read_bytes()


def test_without_evaluation_id_no_v2_output(tmp_path: Path) -> None:
    assert _run(tmp_path) == 0
    assert not (tmp_path / V2).exists()


def test_v2_header_reuses_attempt_values_and_body_is_the_package_bytes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(tmp_path, "--evaluation-id", EVAL) == 0
    header, body = _v2(tmp_path)
    assert body == (tmp_path / "package" / bh.ARTIFACT_FILE).read_bytes()
    p = _handoff(tmp_path)["predictions"]
    assert header == {
        "artifact_schema": 2,
        "artifact_id": "agrihungry-forecast-batch-v2",
        "batch_key": p["batch_key"],
        "model_version": p["model_version"],
        "generated_at": "2026-11-07T09:30:00",
        "base_date": "2026-11-07",
        "prediction_interval": "D1_D7_D14_D28",
        "forecast_file": "forecast_artifact.json",
        "forecast_sha256": hashlib.sha256(body).hexdigest(),
        "evaluation_id": EVAL,
    }
    out = capsys.readouterr().out
    assert f"forecast v2 manifest: {(tmp_path / V2 / bh.V2_MARKER_FILE).resolve()}" in out


def test_existing_v1_attempt_gains_v2_and_reruns_are_conservative(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(tmp_path) == 0
    v1 = _files(tmp_path)
    assert _run(tmp_path, "--evaluation-id", EVAL) == 0
    after = _files(tmp_path)
    assert {k: after[k] for k in v1} == v1  # v1 bytes untouched
    assert set(after) - set(v1) == V2_FILES

    assert _run(tmp_path, "--evaluation-id", EVAL) == 0  # identical replay
    assert "result: UNCHANGED" in capsys.readouterr().out
    assert _files(tmp_path) == after

    assert _run(tmp_path, "--evaluation-id", "other-eval") == 3  # divergent: no overwrite
    assert "HANDOFF_CONFLICT" in capsys.readouterr().err
    assert _files(tmp_path) == after

    assert _run(tmp_path) == 0  # a v1 rerun ignores the side output
    assert _files(tmp_path) == after


def test_marker_is_last_and_an_interrupted_attempt_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    published: list[str] = []
    real = fb.publish_exclusive

    def interrupt_marker(path: Path, text: str) -> bool:
        if "package" in path.parts:
            published.append(path.relative_to(tmp_path / "package").as_posix())
            if path.name == bh.V2_MARKER_FILE:
                raise OSError("interrupted")
        return real(path, text)

    monkeypatch.setattr(fb, "publish_exclusive", interrupt_marker)
    assert _run(tmp_path, "--evaluation-id", EVAL) == 3
    assert published[-3:] == [
        f"attempt-01/{bh.HANDOFF_FILE}",
        f"attempt-01/{bh.V2_DIR}/{bh.ARTIFACT_FILE}",
        f"attempt-01/{bh.V2_DIR}/{bh.V2_MARKER_FILE}",
    ]
    assert not (tmp_path / V2 / bh.V2_MARKER_FILE).exists()

    monkeypatch.setattr(fb, "publish_exclusive", real)
    assert _run(tmp_path, "--evaluation-id", EVAL) == 0
    header, body = _v2(tmp_path)
    assert header["forecast_sha256"] == hashlib.sha256(body).hexdigest()


def test_tampered_body_of_an_incomplete_attempt_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = fb.publish_exclusive

    def interrupt_marker(path: Path, text: str) -> bool:
        if path.name == bh.V2_MARKER_FILE:
            raise OSError("interrupted")
        return real(path, text)

    monkeypatch.setattr(fb, "publish_exclusive", interrupt_marker)
    assert _run(tmp_path, "--evaluation-id", EVAL) == 3
    monkeypatch.setattr(fb, "publish_exclusive", real)
    body = tmp_path / V2 / bh.ARTIFACT_FILE
    body.write_bytes(body.read_bytes().replace(b"\n", b"\r\n"))
    before = _files(tmp_path)
    assert _run(tmp_path, "--evaluation-id", EVAL) == 3  # byte preflight, nothing written
    assert f"HANDOFF_CONFLICT:attempt-01/{bh.V2_DIR}/{bh.ARTIFACT_FILE}" in capsys.readouterr().err
    assert _files(tmp_path) == before


def test_body_changed_on_disk_before_the_marker_withholds_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = fb.publish_exclusive

    def tamper_after_body(path: Path, text: str) -> bool:
        created = real(path, text)
        if path.name == bh.ARTIFACT_FILE and bh.V2_DIR in path.parts:
            path.write_bytes(path.read_bytes() + b" ")  # changed after publish, before marker
        return created

    monkeypatch.setattr(fb, "publish_exclusive", tamper_after_body)
    assert _run(tmp_path, "--evaluation-id", EVAL) == 3
    assert "FORECAST_V2_BODY_CHANGED" in capsys.readouterr().err
    assert not (tmp_path / V2 / bh.V2_MARKER_FILE).exists()


@pytest.mark.parametrize(
    "extra",
    [
        ["--evaluation-id", ""],
        ["--evaluation-id", " eval"],
        ["--evaluation-id", "eval "],
        ["--evaluation-id=-eval"],  # "=" so argparse passes it to the validator
        ["--evaluation-id", "../eval"],
        ["--evaluation-id", "평가"],
        ["--evaluation-id", "e" * 129],
        ["--evaluation-id", EVAL, "--batch-key", "key with space"],
        ["--evaluation-id", EVAL, "--model-version", "model/1"],
        ["--evaluation-id", EVAL, "--generated-at", "0999-12-07T10:00:00"],
        ["--evaluation-id", EVAL, "--generated-at", "2026-11-07T09:30"],
        ["--evaluation-id", EVAL, "--generated-at", "2026-11-07T09:30:00+09:00"],
        ["--evaluation-id", EVAL, "--base-date", "0999-11-07"],
    ],
)
def test_invalid_v2_inputs_write_nothing(tmp_path: Path, extra: list[str]) -> None:
    assert _run(tmp_path, *extra) == 3
    assert not (tmp_path / "package").exists()
    assert not (tmp_path / "ledger").exists()


@pytest.mark.parametrize(
    "extra",
    [["--batch-key", "key with space"], ["--generated-at", "0999-12-07T10:00:00"]],
)
def test_v1_alone_keeps_its_wider_rules(tmp_path: Path, extra: list[str]) -> None:
    assert _run(tmp_path, *extra) == 0
    assert not (tmp_path / V2).exists()


def test_boundary_values_are_accepted(tmp_path: Path) -> None:
    extra = ("--evaluation-id", "E" * 128, "--generated-at", "1000-01-01T00:00:00.000001")
    assert _run(tmp_path, *extra) == 0
    header, _ = _v2(tmp_path)
    assert (header["evaluation_id"], header["generated_at"]) == (
        "E" * 128,
        "1000-01-01T00:00:00.000001",
    )


def test_zero_point_result_gets_no_package_and_no_marker(tmp_path: Path) -> None:
    snapshot = synthetic.ensure_snapshot(tmp_path / "input", CATALOG)
    request = bh.Request(
        date(2026, 12, 1), 1, "synthetic", "2026-12-01T09:00:00", "EXPLICIT_ARGUMENT",
        evaluation_id=EVAL,
    )  # fmt: skip
    with pytest.raises(bh.HandoffError, match="NO_PREDICTION_POINTS"):
        bh.build_package(snapshot, tmp_path / "out", request)
    assert not (tmp_path / "out" / "package").exists()
