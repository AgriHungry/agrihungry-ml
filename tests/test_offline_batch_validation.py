"""SCRUM-71 offline acceptance: collection result -> frozen sample -> local forecast batch.

Integration only. Every stage is the existing public entry point (``kamis_collector.collect``,
``kamis_quality.build_outputs``, ``kamis_freeze.freeze``, ``forecast_batch.run_batch`` and the
``forecast-batch`` CLI); nothing here reimplements or changes them. All KAMIS responses are
SYNTHETIC (fake transport, fixed clock, invented prices), all paths live under ``tmp_path`` and
the network is blocked by the collector tests' ``no_network`` fixture.

It does not decide closures, SLAs or retry counts: a day without source rows stays without a
row, and a failed collection stays a failed attempt in the collector's own records.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from agrihungry_ml.cli import main
from agrihungry_ml.collection import kamis_collector as kc
from agrihungry_ml.collection import kamis_probe as kp
from agrihungry_ml.models import forecast_artifact as fa
from agrihungry_ml.models import forecast_batch as fb
from agrihungry_ml.preprocessing import kamis_freeze as kf
from agrihungry_ml.preprocessing import kamis_quality as kq
from agrihungry_ml.preprocessing import region_daily as rd
from test_kamis_collector import (
    CREDS,
    FakeClock,
    Fetcher,
    _csv,
    _q,
    _row,
    body,
    new_run,
    no_network,  # noqa: F401 - autouse fixture: blocks sockets in this module too
    raise_,
    reopen,
    settings,
)

# Period Mon 2026-11-02 .. Fri 2026-11-06; base date Sat 2026-11-07, lag 1 -> cutoff 11-06.
START, END = date(2026, 11, 2), date(2026, 11, 6)
BASE = date(2026, 11, 7)
SLOT = fb.slot_name(BASE, 1)
REGIONS = ["3211", "3311"]  # both in the SCRUM-44 policy regions
ONION = ("200", "245", "00", "04", "1kg")  # SUPPORTED in the provisional policy


def _onion(market: str, regday: str, price: str | None) -> dict[str, Any]:
    return _row("춘천", market, regday, price, kind="양파(1kg)", item="양파")


# 춘천 (3211) answers 000. 11-04 has no source row at all; on 11-05 every market row is "-";
# on 11-06 one of two markets is "-". 평균/평년 rows are present and must stay out.
CHUNCHEON_ROWS = [
    _row("평균", None, "11/02", "2,000"),
    _row("평년", None, "11/02", "2,300"),
    _onion("중앙", "11/02", "2,000"),
    _onion("중앙", "11/03", "2,100"),
    _onion("중앙", "11/05", "-"),
    _onion("중앙", "11/06", "2,200"),
    _onion("춘천", "11/06", "-"),
]


def _source(url: str) -> kp.HttpResult:
    """3211 -> 000 with the rows above; 3311 -> 001 (collection succeeded, no source rows)."""
    if _q(url)["p_countrycode"] == "3211":
        return kp.HttpResult(200, "text/plain", body(url, rows=CHUNCHEON_ROWS), 0.01)
    return kp.HttpResult(200, "text/plain", body(url, "001"), 0.01)


class RoutedFetcher(Fetcher):
    """Routes by region; ``fail_3311`` scripted failures are consumed by 3311 requests first."""

    def __init__(self, fail_3311: list[Any] | None = None) -> None:
        super().__init__()
        self.fail_3311 = list(fail_3311 or [])

    def __call__(self, url: str, timeout_s: float, max_bytes: int) -> kp.HttpResult:
        self.calls.append(_q(url))
        if _q(url)["p_countrycode"] == "3311" and self.fail_3311:
            return self.fail_3311.pop(0)(url)
        return _source(url)


def _files(root: Path) -> dict[str, str]:
    """Relative path -> sha256 of every file under ``root`` (recursive)."""
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _query_state(run: kc.Run, region: str) -> dict[str, Any]:
    (pq,) = [q for q in run.plan if q.query.country_code == region]
    return run.checkpoint["queries"][pq.query_id]


def _series(artifact: dict[str, Any], identity: tuple[str, ...]) -> dict[str, Any]:
    (s,) = [s for s in artifact["series"] if tuple(s[f] for f in fa.IDENTITY_FIELDS) == identity]
    return s


def _pipeline(root: Path) -> tuple[kc.Run, Path, Path, fb.RunReport]:
    clock = FakeClock()
    run = new_run(root, clock, start=START, end=END, regions=REGIONS, items=["onion"])
    res = kc.collect(run, CREDS, settings(), clock=clock, fetch=RoutedFetcher())
    assert (res.status, res.requests_sent) == (kc.COMPLETE, 2)
    kq.build_outputs(run, root / "processed", root / "reports")
    snap = root / "frozen" / "snap_v1"
    assert kf.freeze(run.run_dir, root / "processed", snap)[0] == "CREATED"
    report = fb.run_batch(snap, root / "ledger", base_date=BASE)
    return run, snap, root / "ledger", report


# ------------------------------------------------------------------ happy path, row semantics


def test_no_source_rows_are_not_invented_and_only_dash_is_missing(tmp_path: Path) -> None:
    run, snap, _ledger, report = _pipeline(tmp_path)

    # Collection success without source rows is DONE_001, not a failure and not a closure.
    assert _query_state(run, "3311")["state"] == kc.DONE_001
    assert _query_state(run, "3211")["state"] == kc.DONE_000

    rows = _csv(snap / kf.ROWS_FILE)
    assert {r["request_country_code"] for r in rows} == {"3211"}  # nothing made up for 3311
    assert [(r["obs_date"], r["src_marketname"], r["price_status"]) for r in rows] == [
        ("2026-11-02", "중앙", "VALID"),
        ("2026-11-03", "중앙", "VALID"),
        ("2026-11-05", "중앙", "DASH"),
        ("2026-11-06", "중앙", "VALID"),
        ("2026-11-06", "춘천", "DASH"),
    ]  # 11-04 has no source row and gets none
    dash = [r for r in rows if r["price_status"] == "DASH"]
    assert {(r["src_price"], r["price_krw"], r["disposition"]) for r in dash} == {
        ("-", "", "NULL_PRICE")
    }  # kept as "-", never 0
    manifest = json.loads((snap / kf.MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["counts"]["excluded_rows"]["SOURCE_AVERAGE"] == 1
    assert manifest["counts"]["excluded_rows"]["SOURCE_NORMAL_YEAR"] == 1
    assert manifest["run"]["state_counts"][kc.DONE_001] == 1

    # Region daily view used by the batch: only the all-"-" day is MISSING, no 11-04 entry.
    (series,) = rd.aggregate(rows).values()
    assert [(a.obs_date.isoformat(), a.status, a.dash_count) for a in series] == [
        ("2026-11-02", rd.STATUS_TRADED, 0),
        ("2026-11-03", rd.STATUS_TRADED, 0),
        ("2026-11-05", rd.STATUS_MISSING, 1),
        ("2026-11-06", rd.STATUS_TRADED, 1),
    ]

    # Batch on the frozen sample: predictions only where observations exist.
    assert (report.duplicate, report.result["outcome"]) == (False, fb.COMPLETED)
    artifact = json.loads((report.slot / report.result["artifact_file"]).read_text("utf-8"))
    chuncheon = _series(artifact, (*ONION, "3211"))
    assert chuncheon["last_valid_observed_date"] == "2026-11-06"
    assert [p["predicted_price"] for p in chuncheon["predictions"]] == [2200.0] * 4
    cheongju = _series(artifact, (*ONION, "3311"))
    assert cheongju["predictions"] == []
    assert cheongju["last_valid_observed_date"] is None
    assert cheongju["internal_no_result_reason"] == fa.REASON_NO_OBSERVATION
    assert artifact["input"]["file_sha256"] == _files(snap)


# ------------------------------------------------------------------ duplicate execution


def test_duplicate_reruns_add_no_outputs(tmp_path: Path) -> None:
    run, snap, ledger, report = _pipeline(tmp_path)
    before = _files(tmp_path)

    # Freeze and batch again on the same inputs: verified no-op, every byte unchanged.
    assert kf.freeze(run.run_dir, tmp_path / "processed", snap)[0] == "UNCHANGED"
    again = fb.run_batch(snap, ledger, base_date=BASE)
    assert (again.duplicate, again.attempt) == (True, report.attempt)
    args = ["forecast-batch", "--snapshot-dir", str(snap), "--ledger-dir", str(ledger)]
    assert main([*args, "--base-date", BASE.isoformat()]) == 0
    assert _files(tmp_path) == before
    assert sorted(p.name for p in (ledger / SLOT).iterdir()) == [
        "attempt-0001.claim.json",
        "attempt-0001.forecast_artifact.json",
        "attempt-0001.result.json",
    ]


def test_resumed_collection_sends_nothing_and_existing_snapshot_is_not_rewritten(
    tmp_path: Path,
) -> None:
    run, snap, ledger, _report = _pipeline(tmp_path)
    frozen, recorded = _files(snap), _files(ledger)
    clock = FakeClock()
    fetch = RoutedFetcher()
    res = kc.collect(reopen(run, clock), CREDS, settings(), clock=clock, fetch=fetch)
    assert (res.status, res.requests_sent, fetch.calls) == (kc.COMPLETE, 0, [])
    # The resume appended a session to checkpoint.json, which the snapshot manifest hashes.
    # Existing behaviour: the frozen sample refuses instead of being rewritten or duplicated.
    with pytest.raises(kc.CollectError, match="SNAPSHOT_CONFLICT"):
        kf.freeze(run.run_dir, tmp_path / "processed", snap)
    assert _files(snap) == frozen
    assert fb.run_batch(snap, ledger, base_date=BASE).duplicate
    assert _files(ledger) == recorded


def test_same_fixture_reproduces_identical_snapshot_and_artifact(tmp_path: Path) -> None:
    _, snap_a, _, report_a = _pipeline(tmp_path / "a")
    _, snap_b, _, report_b = _pipeline(tmp_path / "b")
    assert _files(snap_a) == _files(snap_b)
    assert report_a.result["artifact_sha256"] == report_b.result["artifact_sha256"]


# ------------------------------------------------------------------ failure and retry


def test_collection_failure_stays_a_failure_and_output_appears_only_after_retry(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock, start=START, end=END, regions=REGIONS, items=["onion"])
    failing = RoutedFetcher(fail_3311=[raise_("HTTP_503")] * 3)
    res = kc.collect(
        run, CREDS, settings(max_attempts=3, backoff_base_s=0), clock=clock, fetch=failing
    )
    assert (res.status, res.reason) == (kc.STOPPED, "RETRY_EXHAUSTED")
    failed = _query_state(run, "3311")
    assert failed["state"] == kc.FAILED
    assert [a["outcome"] for a in failed["attempts"]] == ["HTTP_503"] * 3

    # Each failed request left its own probe manifest with the real failure outcome.
    def manifests_3311() -> list[dict[str, Any]]:
        found = [json.loads(p.read_text("utf-8")) for p in run.raw_dir.glob("*.manifest.json")]
        return [m for m in found if m["params"]["p_countrycode"] == "3311"]

    assert [m["outcome"] for m in manifests_3311()] == ["HTTP_503"] * 3
    failure_evidence = {
        p.name: p.read_bytes() for p in run.raw_dir.iterdir() if "3311" in p.read_text("utf-8")
    }

    # The failure never becomes rows: no 3311 row, no MISSING or closure row is created.
    kq.build_outputs(run, tmp_path / "p1", tmp_path / "r1")
    assert {r["request_country_code"] for r in _csv(tmp_path / "p1" / "rows.csv")} == {"3211"}

    # No frozen sample from an incomplete run, so the batch can only record a failure.
    snap = tmp_path / "frozen" / "snap_v1"
    with pytest.raises(kc.CollectError, match="RUN_NOT_COMPLETE"):
        kf.freeze(run.run_dir, tmp_path / "p1", snap)
    assert not snap.exists()
    ledger = tmp_path / "ledger"
    first = fb.run_batch(snap, ledger, base_date=BASE)
    assert (first.result["outcome"], first.result["error_code"]) == (
        fb.FAILED,
        "SNAPSHOT_FILES_MISSING",
    )
    assert not list((ledger / SLOT).glob("*forecast_artifact*"))

    # Without an explicit retry nothing is sent; with it the failed query completes.
    fetch = RoutedFetcher()
    blocked = kc.collect(reopen(run, clock), CREDS, settings(), clock=clock, fetch=fetch)
    assert (blocked.reason, fetch.calls) == ("PREVIOUS_FAILURE", [])
    run = reopen(run, clock)
    retried = kc.collect(run, CREDS, settings(retry_failed=True), clock=clock, fetch=fetch)
    assert retried.status == kc.COMPLETE
    assert [c["p_countrycode"] for c in fetch.calls] == ["3311"]
    assert [a["outcome"] for a in _query_state(run, "3311")["attempts"]] == [
        *["HTTP_503"] * 3,
        "REQUEUED_BY_RETRY_FAILED",
        "SOURCE_001",
    ]
    for name, data in failure_evidence.items():  # earlier failure records are kept as they were
        assert (run.raw_dir / name).read_bytes() == data

    kq.build_outputs(run, tmp_path / "p2", tmp_path / "r2")
    assert kf.freeze(run.run_dir, tmp_path / "p2", snap)[0] == "CREATED"
    second = fb.run_batch(snap, ledger, base_date=BASE)
    assert (second.attempt, second.result["outcome"]) == (2, fb.COMPLETED)
    claim = json.loads((ledger / SLOT / "attempt-0002.claim.json").read_text("utf-8"))
    assert claim["trigger"] == fb.INPUT_OR_CODE_CHANGED
    assert [p.name for p in (ledger / SLOT).glob("*forecast_artifact*")] == [
        "attempt-0002.forecast_artifact.json"
    ]
    recorded = _files(ledger)
    assert fb.run_batch(snap, ledger, base_date=BASE).duplicate
    assert _files(ledger) == recorded


def test_batch_failure_on_frozen_sample_then_retry_yields_one_artifact(tmp_path: Path) -> None:
    run, snap, _, _ = _pipeline(tmp_path / "src")
    ledger = tmp_path / "ledger"
    rows = snap / kf.ROWS_FILE
    good = rows.read_bytes()
    rows.write_bytes(good + b"\n")  # sample no longer matches its manifest checksum
    for number in (1, 2):
        report = fb.run_batch(snap, ledger, base_date=BASE)
        assert (report.attempt, report.result["outcome"], report.result["error_code"]) == (
            number,
            fb.FAILED,
            f"CHECKSUM_MISMATCH:{kf.ROWS_FILE}",
        )
    assert not list((ledger / SLOT).glob("*forecast_artifact*"))

    rows.write_bytes(good)
    assert kf.freeze(run.run_dir, tmp_path / "src" / "processed", snap)[0] == "UNCHANGED"
    ok = fb.run_batch(snap, ledger, base_date=BASE)
    assert (ok.attempt, ok.result["outcome"]) == (3, fb.COMPLETED)
    claim = json.loads((ledger / SLOT / "attempt-0003.claim.json").read_text("utf-8"))
    assert claim["trigger"] == fb.INPUT_OR_CODE_CHANGED
    assert len(list((ledger / SLOT).glob("*forecast_artifact*"))) == 1
