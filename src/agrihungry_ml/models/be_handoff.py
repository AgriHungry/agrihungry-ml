"""Versioned ML -> BE handoff package for the BE local/test price loader (SCRUM-71).

Contract: ``docs/scrum71-be-handoff.md``. The BE loader keeps reading the existing formats
(``manifest.json`` + ``market_rows.csv`` and the legacy ``forecast_artifact.json``, whose
``model_version``/``generated_at``/``interval`` stay null). The values BE takes from run
configuration are declared next to them in ``handoff.json`` and ``be-load.application.yml``.

Every declared value here is for **local/test verification only**: no team approval, no
service batch key or model version, no numeric item/region ID, no database access.

Layout under ``out_dir`` (nothing is ever overwritten)::

    ledger/                      local run records (forecast_batch)
    package/snapshot/            byte copy of the frozen snapshot
    package/forecast_artifact.json
    package/region_daily.json    only on request
    package/attempt-NN/handoff.json, be-load.application.yml
    package/attempt-NN/forecast-v2/forecast_artifact.json   only with an evaluation ID
    package/attempt-NN/forecast-v2/forecast-batch.json      v2 marker, published last

The v2 side output (``agrihungry-forecast-batch-v2``) is opt-in: without an evaluation ID
nothing about the v1 package changes. The v2 payload is the byte-identical package forecast;
the header carries the attempt's existing batch key, model version and generation time.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from agrihungry_ml import __version__
from agrihungry_ml.models import forecast_artifact as fa
from agrihungry_ml.models import forecast_batch as fb
from agrihungry_ml.models.backtest import (
    DEFAULT_HORIZONS,
    MANIFEST_FILE,
    ROWS_FILE,
    Snapshot,
    SnapshotError,
    dump_json,
    load_snapshot,
)
from agrihungry_ml.preprocessing import region_daily_export as export
from agrihungry_ml.preprocessing.region_daily import RULE_VERSION, aggregate

HANDOFF_SCHEMA = 1
CONTRACT_ID = "scrum71-be-handoff-v1"
STATUS = "LOCAL_TEST_VERIFICATION_ONLY_NOT_FOR_SERVICE"
DATA_ORIGINS = ("synthetic", "kamis")

HANDOFF_FILE = "handoff.json"
BE_CONFIG_FILE = "be-load.application.yml"
ARTIFACT_FILE = "forecast_artifact.json"
REGION_DAILY_FILE = "region_daily.json"
SNAPSHOT_DIR = "snapshot"

# Verification-only names. The allowed service values are undecided (mapping M7, D21/D22).
VERIFY_INTERVALS = {h: f"VERIFY_H{h}D" for h in DEFAULT_HORIZONS}
MAX_ATTEMPT = 99

_GENERATED_AT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]{1,6})?")

# v2 side output (team contract draft, SCRUM-71). The interval label is shared by every point;
# it implies no service approval.
V2_DIR = "forecast-v2"
V2_MARKER_FILE = "forecast-batch.json"
V2_ARTIFACT_ID = "agrihungry-forecast-batch-v2"
V2_PREDICTION_INTERVAL = "D1_D7_D14_D28"
_V2_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_V2_ID_LIMITS = {"batch_key": 64, "model_version": 64, "evaluation_id": 128}
_V2_YEARS = range(1000, 10000)  # BE DATE/DATETIME columns; v1 keeps its wider rule


class HandoffError(ValueError):
    """The package cannot be produced; the code says why."""


@dataclass(frozen=True)
class Request:
    base_date: date
    lag: int
    data_origin: str
    generated_at: str  # KST wall clock, ISO-8601 without offset
    generated_at_source: str
    attempt: int = 1
    batch_key: str | None = None  # None: derived, see derive_batch_key
    model_version: str | None = None  # None: derived, see derive_model_version
    region_daily: bool = False
    evaluation_id: str | None = None  # evidence reference; None: no v2 side output (v1 only)


@dataclass(frozen=True)
class Package:
    root: Path
    attempt_dir: Path
    handoff: dict[str, Any]
    created: tuple[str, ...]  # files written by this call; empty for a verified rerun
    forecast_batch: dict[str, Any] | None = None  # v2 header when an evaluation ID was given


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest(value: Any) -> str:
    return _sha(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8"))[:12]


def derive_model_version(artifact: dict[str, Any]) -> str:
    """Test value tied to the producing code bytes. Not a service model version."""
    return f"verify-{artifact['model']['name']}-{_digest(artifact['code']['source_sha256'])}"


def derive_batch_key(
    *, base_date: date, lag: int, attempt: int, artifact_sha256: str, model_version: str,
    generated_at: str,
) -> str:  # fmt: skip
    """Test key: same artifact bytes and metadata give the same key; a new attempt a new one."""
    content = _digest([artifact_sha256, model_version, generated_at, VERIFY_INTERVALS])
    return f"verify-{base_date:%Y%m%d}-l{lag}-{content}-a{attempt:02d}"


def _check_label(value: str, max_length: int, code: str) -> None:
    """The BE label rule: non-empty, untrimmed-safe, bounded, no control characters."""
    if not value or value != value.strip() or len(value) > max_length or not value.isprintable():
        raise HandoffError(code)


def _check_request(req: Request) -> None:
    if req.data_origin not in DATA_ORIGINS:
        raise HandoffError("INVALID_DATA_ORIGIN")
    if not 1 <= req.attempt <= MAX_ATTEMPT:
        raise HandoffError("INVALID_ATTEMPT")
    if not _GENERATED_AT.fullmatch(req.generated_at):
        raise HandoffError("INVALID_GENERATED_AT")
    try:
        datetime.fromisoformat(req.generated_at)
    except ValueError:
        raise HandoffError("INVALID_GENERATED_AT") from None
    if req.batch_key is not None:
        _check_label(req.batch_key, 64, "INVALID_BATCH_KEY")
    if req.model_version is not None:
        _check_label(req.model_version, 64, "INVALID_MODEL_VERSION")
    if req.evaluation_id is not None:
        _check_v2_request(req)


def _check_v2_label(field: str, value: str) -> None:
    if not (1 <= len(value) <= _V2_ID_LIMITS[field] and _V2_ID.fullmatch(value)):
        raise HandoffError(f"INVALID_V2_{field.upper()}")


def _check_v2_request(req: Request) -> None:
    """Stricter v2 rules on explicit inputs, before any file (ledger included) is written."""
    for field, value in (
        ("evaluation_id", req.evaluation_id),
        ("batch_key", req.batch_key),
        ("model_version", req.model_version),
    ):
        if value is not None:
            _check_v2_label(field, value)
    # Target dates follow base_date by 1..28 days; Python dates end at year 9999.
    if datetime.fromisoformat(req.generated_at).year not in _V2_YEARS:
        raise HandoffError("INVALID_V2_GENERATED_AT")
    if req.base_date.year not in _V2_YEARS:
        raise HandoffError("INVALID_V2_BASE_DATE")


def _forecast_batch(
    handoff: dict[str, Any], artifact: dict[str, Any], body: bytes, evaluation_id: str
) -> dict[str, Any]:
    """v2 header for the generator's own output: the attempt's IDs and time, no new IDs."""
    p = handoff["predictions"]
    header = {
        "artifact_schema": 2,
        "artifact_id": V2_ARTIFACT_ID,
        "batch_key": p["batch_key"],
        "model_version": p["model_version"],
        "generated_at": p["generated_at"],
        "base_date": artifact["base_date"],
        "prediction_interval": V2_PREDICTION_INTERVAL,
        "forecast_file": ARTIFACT_FILE,
        "forecast_sha256": _sha(body),
        "evaluation_id": evaluation_id,
    }
    for field in _V2_ID_LIMITS:  # derived labels too
        _check_v2_label(field, header[field])
    if artifact["summary"]["prediction_points"] < 1:
        raise HandoffError("NO_PREDICTION_POINTS")
    return header


def _exact_bytes_gate(path: Path, expected: bytes) -> Callable[[], None]:
    """Before the v2 marker: the published body must still be the exact hashed bytes."""

    def gate() -> None:
        if path.read_bytes() != expected:
            raise HandoffError("FORECAST_V2_BODY_CHANGED")

    return gate


def _check_be_manifest(snapshot_dir: Path) -> None:
    """Manifest declarations the BE loader requires; a declaration, not proof of origin."""
    manifest = json.loads((snapshot_dir / MANIFEST_FILE).read_bytes().decode("utf-8"))
    source = manifest.get("source") or {}
    declared = tuple(source.get(k) for k in ("name", "action", "price_type", "currency"))
    if (
        manifest.get("snapshot_schema") != 1
        or declared != ("KAMIS", "periodRetailProductList", "RETAIL", "KRW")
        or (manifest.get("fixed_params") or {}).get("p_convert_kg_yn") != "N"
    ):
        raise HandoffError("SNAPSHOT_NOT_BE_LOADABLE")


def _run_ml_batch(snapshot_dir: Path, ledger: Path, req: Request) -> tuple[int, bytes]:
    report = fb.run_batch(snapshot_dir, ledger, base_date=req.base_date, lag=req.lag)
    outcome = report.result["outcome"]
    if outcome == fb.FAILED:
        raise HandoffError(f"ML_BATCH_FAILED:{report.result['error_code']}")
    if outcome != fb.COMPLETED:
        # BE rejects an artifact without points; how to record such a batch is undecided.
        raise HandoffError("NO_PREDICTION_POINTS")
    return report.attempt, (report.slot / report.result["artifact_file"]).read_bytes()


def _snapshot_files(snapshot_dir: Path, artifact: dict[str, Any]) -> dict[str, bytes]:
    """Bytes of exactly the files the artifact was computed from."""
    files = {}
    for name, expected in artifact["input"]["file_sha256"].items():
        data = (snapshot_dir / name).read_bytes()
        if _sha(data) != expected:
            raise SnapshotError("SNAPSHOT_CHANGED_DURING_RUN")
        files[f"{SNAPSHOT_DIR}/{name}"] = data
    return files


def _catalog_requirements(snapshot: Snapshot, artifact: dict[str, Any]) -> list[dict[str, str]]:
    """Source codes BE must find in its catalog: observed series plus series with points."""
    needed = {
        (k.category_code, k.item_code, k.kind_code, k.rank_code, k.unit, k.country_code)
        for k in aggregate(snapshot.rows)
    }
    needed |= {
        tuple(s[f] for f in fa.IDENTITY_FIELDS) for s in artifact["series"] if s["predictions"]
    }
    return [dict(zip(fa.IDENTITY_FIELDS, identity, strict=True)) for identity in sorted(needed)]


def _handoff(
    req: Request,
    artifact: dict[str, Any],
    artifact_sha: str,
    snapshot: Snapshot,
    files: dict[str, bytes],
    ledger_attempt: int,
) -> dict[str, Any]:
    model_version = req.model_version or derive_model_version(artifact)
    batch_key = req.batch_key or derive_batch_key(
        base_date=req.base_date,
        lag=req.lag,
        attempt=req.attempt,
        artifact_sha256=artifact_sha,
        model_version=model_version,
        generated_at=req.generated_at,
    )
    return {
        "handoff_schema": HANDOFF_SCHEMA,
        "contract_id": CONTRACT_ID,
        "status": STATUS,
        "team_approval": None,
        "data_origin": req.data_origin,
        "files_sha256": {name: _sha(data) for name, data in sorted(files.items())},
        "actuals": {
            "snapshot_dir": SNAPSHOT_DIR,
            "calc_rule_version": RULE_VERSION,
            "calc_rule_status": "EXPERIMENTAL_RULE_NAME_SERVICE_VALUE_UNDECIDED",
            "region_daily_audit": REGION_DAILY_FILE if req.region_daily else None,
        },
        "predictions": {
            "artifact": ARTIFACT_FILE,
            "artifact_status": artifact["status"],
            "base_date": artifact["base_date"],
            "availability_lag_days": artifact["availability_lag_days"],
            "information_cutoff": artifact["information_cutoff"],
            "points": artifact["summary"]["prediction_points"],
            "attempt": req.attempt,
            "batch_key": batch_key,
            "batch_key_status": "TEST_VALUE_FORMAT_NOT_APPROVED",
            "model_version": model_version,
            "model_version_status": "TEST_VALUE_ISSUANCE_RULE_UNDECIDED",
            "generated_at": req.generated_at,
            "generated_at_timezone": "Asia/Seoul wall clock, no offset",
            "generated_at_source": req.generated_at_source,
            "prediction_intervals": {str(h): name for h, name in VERIFY_INTERVALS.items()},
            "prediction_intervals_status": "VERIFICATION_ONLY_ALLOWED_VALUES_UNDECIDED",
        },
        "catalog_requirements": _catalog_requirements(snapshot, artifact),
        "collection": {
            "collection_failed_input": "NOT_TRANSPORTED",
            "collected_at": None,
            "collected_at_status": "NOT_SUPPLIED_AND_NOT_STORED_BY_CURRENT_BE",
            "collection_ref": None,
        },
        "provenance": {
            "ml_package_version": __version__,
            "snapshot_id": snapshot.snapshot_id,
            "ml_source_sha256": artifact["code"]["source_sha256"],
            "ledger_attempt": ledger_attempt,
        },
        "service_blockers": artifact["service_blockers"],
    }


def _be_config(handoff: dict[str, Any], package_root: Path, attempt_dir: Path) -> str:
    """Spring configuration for one load run. Strings are JSON-quoted, which YAML accepts."""

    def q(value: object) -> str:
        return json.dumps(str(value), ensure_ascii=False)

    def path(p: Path) -> str:
        return q(p.resolve().as_posix())

    p = handoff["predictions"]
    lines = [
        f"# {CONTRACT_ID}: BE local/test verification only. Values are not team-approved.",
        "app:",
        "  price:",
        "    load:",
        "      enabled: true",
        f"      data-origin: {q(handoff['data_origin'])}",
        f"      report-dir: {path(attempt_dir / 'be-reports')}",
        "      actuals:",
        f"        snapshot-dir: {path(package_root / SNAPSHOT_DIR)}",
        f"        calc-rule-version: {q(handoff['actuals']['calc_rule_version'])}",
        "      predictions:",
        f"        artifact: {path(package_root / ARTIFACT_FILE)}",
        f"        batch-key: {q(p['batch_key'])}",
        f"        model-version: {q(p['model_version'])}",
        f"        generated-at: {q(p['generated_at'])}",
        "        intervals:",
        *(f"          {h}: {q(name)}" for h, name in p["prediction_intervals"].items()),
    ]
    return "\n".join(lines) + "\n"


def _check_key_unused(package_root: Path, attempt_dir: Path, batch_key: str) -> None:
    for other in package_root.glob(f"attempt-*/{HANDOFF_FILE}"):
        if other.parent == attempt_dir:
            continue
        recorded = json.loads(other.read_text(encoding="utf-8"))
        if recorded["predictions"]["batch_key"] == batch_key:
            raise HandoffError("BATCH_KEY_ALREADY_USED_BY_ANOTHER_ATTEMPT")


def _publish(
    package_root: Path,
    files: dict[str, bytes],
    gates: dict[str, Callable[[], None]] | None = None,
) -> tuple[str, ...]:
    """Create missing files in order; refuse before writing anything if an existing one differs.

    ``gates[name]`` runs right before ``name`` is created, so a failing check leaves that
    marker unpublished and the attempt resumable.
    """
    missing = []
    for name, data in files.items():
        target = package_root / name
        if not target.exists():
            missing.append(name)
        elif target.read_bytes() != data:
            raise HandoffError(f"HANDOFF_CONFLICT:{name}")
    for name in missing:
        if gates and name in gates:
            gates[name]()
        target = package_root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not fb.publish_exclusive(target, files[name].decode("utf-8")):
            raise HandoffError(f"HANDOFF_CONFLICT:{name}")
    return tuple(missing)


def build_package(snapshot_dir: Path, out_dir: Path, req: Request) -> Package:
    """Run the offline batch on ``snapshot_dir`` (read only) and publish one attempt package.

    The same inputs, code and request are a verified no-op. Anything that would change an
    existing file is ``HANDOFF_CONFLICT``.
    """
    _check_request(req)
    ledger_attempt, artifact_bytes = _run_ml_batch(snapshot_dir, out_dir / "ledger", req)
    _check_be_manifest(snapshot_dir)
    artifact = json.loads(artifact_bytes.decode("utf-8"))
    snapshot = load_snapshot(snapshot_dir)
    if snapshot.file_sha256 != artifact["input"]["file_sha256"]:
        raise SnapshotError("SNAPSHOT_CHANGED_DURING_RUN")
    files = _snapshot_files(snapshot_dir, artifact)
    if f"{SNAPSHOT_DIR}/{ROWS_FILE}" not in files:
        raise HandoffError("SNAPSHOT_NOT_BE_LOADABLE")
    files[ARTIFACT_FILE] = artifact_bytes
    if req.region_daily:
        files[REGION_DAILY_FILE] = dump_json(export.build_export(snapshot)).encode("utf-8")

    package_root = out_dir / "package"
    attempt_name = f"attempt-{req.attempt:02d}"
    attempt_dir = package_root / attempt_name
    handoff = _handoff(
        req, artifact, _sha(artifact_bytes), snapshot, files, ledger_attempt
    )  # fmt: skip
    _check_key_unused(package_root, attempt_dir, handoff["predictions"]["batch_key"])
    files[f"{attempt_name}/{BE_CONFIG_FILE}"] = _be_config(
        handoff, package_root, attempt_dir
    ).encode("utf-8")
    files[f"{attempt_name}/{HANDOFF_FILE}"] = dump_json(handoff).encode("utf-8")
    if req.evaluation_id is None:
        return Package(package_root, attempt_dir, handoff, _publish(package_root, files))

    # v2 side output after the complete v1 attempt: the v1 bytes stay identical, so an existing
    # v1 attempt may gain it later. _publish's byte preflight refuses any divergent existing
    # file before writing; the gate rechecks the on-disk body right before the marker.
    header = _forecast_batch(handoff, artifact, artifact_bytes, req.evaluation_id)
    v2 = f"{attempt_name}/{V2_DIR}"
    files[f"{v2}/{ARTIFACT_FILE}"] = artifact_bytes
    files[f"{v2}/{V2_MARKER_FILE}"] = dump_json(header).encode("utf-8")
    gate = _exact_bytes_gate(package_root / v2 / ARTIFACT_FILE, artifact_bytes)
    created = _publish(package_root, files, {f"{v2}/{V2_MARKER_FILE}": gate})
    return Package(package_root, attempt_dir, handoff, created, header)
