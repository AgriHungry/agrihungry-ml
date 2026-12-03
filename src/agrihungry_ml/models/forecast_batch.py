"""Local run ledger around the offline ``forecast-artifact`` producer (SCRUM-72 / SCRUM-45).

It makes duplicate execution, failure records, input freshness and missing predictions
checkable on local files. It is **not** the service prediction batch: nothing here is a BE
``batch_key``, ``model_version`` or batch status, no database is touched, and the ledger is not
the collection manifest that issues ``collection_ref``.

One *slot* is ``(base_date, availability lag)``. Attempts in a slot are numbered, append-only
files, each published atomically and never overwritten::

    attempt-0001.claim.json              who is running, with the input/code fingerprint
    attempt-0001.forecast_artifact.json  written only after the checks below pass
    attempt-0001.result.json             written last; its presence closes the attempt

* A completed attempt with the same fingerprint makes a rerun a verified no-op.
* A claim without a result is running or was interrupted. It blocks the slot and is never
  cleared automatically.
* A failure closes its attempt with a fixed code; a rerun appends a new attempt.
"""

from __future__ import annotations

import json
import math
import os
import re
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from agrihungry_ml import __version__
from agrihungry_ml.models import forecast_artifact as fa
from agrihungry_ml.models.backtest import (
    DEFAULT_HORIZONS,
    SnapshotError,
    dump_json,
    sha256_file,
    snapshot_hashes,
)
from agrihungry_ml.models.baselines import Persistence
from agrihungry_ml.preprocessing.region_daily import AggregationError

LEDGER_SCHEMA = 1
LEDGER_STATUS = "LOCAL_OFFLINE_RECORD_NOT_A_SERVICE_BATCH"

# Local outcome words, deliberately different from the BE batch status strings: whether a run
# without any prediction may become a service SUCCEEDED batch is undecided.
COMPLETED = "COMPLETED"
COMPLETED_NO_PREDICTIONS = "COMPLETED_NO_PREDICTIONS"
FAILED = "FAILED"
COMPLETED_OUTCOMES = (COMPLETED, COMPLETED_NO_PREDICTIONS)

FIRST_ATTEMPT = "FIRST_ATTEMPT"
RETRY_AFTER_FAILURE = "RETRY_AFTER_FAILURE"
INPUT_OR_CODE_CHANGED = "INPUT_OR_CODE_CHANGED"
OPERATOR_CLOSED = "OPERATOR_CLOSED_OPEN_ATTEMPT"

# Stored amount limit of BE DECIMAL(14,4): at or above this, HALF_UP would overflow it.
_OVERFLOW_FROM = Decimal("9999999999.99995")
_SCALE = Decimal("0.0001")

_ATTEMPT_FILE = re.compile(r"^attempt-(\d{4,})\.(claim|result)\.json$")


class LedgerError(ValueError):
    """The ledger cannot be trusted; nothing new is recorded on top of it."""


class SlotBusyError(RuntimeError):
    """Another attempt holds the slot (running, interrupted, or just claimed)."""


class OutputCheckError(ValueError):
    """The produced artifact violates a boundary; the attempt fails as a whole."""


@dataclass(frozen=True)
class Attempt:
    number: int
    claim: dict[str, Any]
    result: dict[str, Any] | None


@dataclass(frozen=True)
class RunReport:
    slot: Path
    attempt: int
    duplicate: bool
    result: dict[str, Any]


def slot_name(base_date: date, lag: int) -> str:
    return f"base-{base_date.isoformat()}-lag{lag}"


def _attempt_path(slot: Path, number: int, kind: str) -> Path:
    return slot / f"attempt-{number:04d}.{kind}.json"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def publish_exclusive(path: Path, text: str) -> bool:
    """Create ``path`` with its full content, or return ``False`` if it already exists.

    The content is written to a temporary file and hard-linked into place, so a reader never
    sees a partial file and an existing file is never replaced.
    """
    tmp = path.with_name(f".tmp-{uuid.uuid4().hex}")
    try:
        with tmp.open("x", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
        return True
    finally:
        tmp.unlink(missing_ok=True)


def _read_record(path: Path) -> dict[str, Any]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LedgerError(f"LEDGER_RECORD_UNREADABLE:{path.name}") from exc
    if not isinstance(record, dict) or record.get("ledger_schema") != LEDGER_SCHEMA:
        raise LedgerError(f"LEDGER_RECORD_UNKNOWN_SHAPE:{path.name}")
    return record


def read_attempts(slot: Path) -> list[Attempt]:
    """Attempts of one slot in order. Gaps, orphans or an open earlier attempt are corrupt."""
    if not slot.is_dir():
        return []
    found: dict[str, set[int]] = {"claim": set(), "result": set()}
    for p in slot.iterdir():
        match = _ATTEMPT_FILE.match(p.name)
        if match:
            found[match.group(2)].add(int(match.group(1)))
    claims, results = found["claim"], found["result"]
    if claims != set(range(1, len(claims) + 1)) or not results <= claims:
        raise LedgerError("LEDGER_ATTEMPTS_INCONSISTENT")
    attempts = []
    for n in sorted(claims):
        result = _read_record(_attempt_path(slot, n, "result")) if n in results else None
        if result is None and n != len(claims):
            raise LedgerError("LEDGER_ATTEMPTS_INCONSISTENT")
        attempts.append(Attempt(n, _read_record(_attempt_path(slot, n, "claim")), result))
    return attempts


def fingerprint(snapshot_dir: Path, base_date: date, lag: int) -> dict[str, Any]:
    """What makes two runs of a slot the same run: input bytes and producing code bytes.

    A reproduction fingerprint only; it is not a model version or a batch key.
    """
    package_dir = Path(__file__).resolve().parents[1]
    sources = (*fa.SOURCE_FILES, "models/forecast_batch.py")
    try:
        inputs: dict[str, str] | None = snapshot_hashes(snapshot_dir)
    except OSError:
        inputs = None  # the build then fails and that failure is recorded
    return {
        "base_date": base_date.isoformat(),
        "availability_lag_days": lag,
        "input_file_sha256": inputs,
        "package_version": __version__,
        "source_sha256": {name: sha256_file(package_dir / name) for name in sources},
    }


def check_price(value: Any) -> None:
    """Working rule W5 / mapping 6.2: a supplied but invalid number is a failure, not "missing"."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise OutputCheckError("PREDICTION_NOT_FINITE")
    if value <= 0:
        raise OutputCheckError("PREDICTION_NONPOSITIVE")
    exact = Decimal(str(value))
    if exact >= _OVERFLOW_FROM:
        raise OutputCheckError("PREDICTION_OUT_OF_RANGE")
    if exact.quantize(_SCALE, rounding=ROUND_HALF_UP) <= 0:
        raise OutputCheckError("PREDICTION_ROUNDS_NONPOSITIVE")


def check_artifact(artifact: dict[str, Any], *, base_date: date, lag: int) -> None:
    """Re-check the produced artifact against the SCRUM-44 boundaries before recording it.

    Every policy combination appears exactly once. A series has either all validated horizons
    or no point at all with an internal reason, and it has points exactly when it is in a
    producing scope and its last valid observation is within the age limit at the cutoff.
    """
    cutoff = base_date - timedelta(days=lag)
    if (artifact["base_date"], artifact["information_cutoff"]) != (
        base_date.isoformat(),
        cutoff.isoformat(),
    ):
        raise OutputCheckError("REQUEST_MISMATCH")
    max_age = Persistence().max_age_days
    scopes = {(*item, region): s for item, s in fa.POLICY_ITEMS for region in fa.POLICY_REGIONS}
    identities = [tuple(s[f] for f in fa.IDENTITY_FIELDS) for s in artifact["series"]]
    if len(set(identities)) != len(identities):
        raise OutputCheckError("DUPLICATE_SERIES")
    if not scopes.keys() <= set(identities):
        raise OutputCheckError("POLICY_SERIES_MISSING")
    for identity, series in zip(identities, artifact["series"], strict=True):
        if series["scope"] != scopes.get(identity, fa.NOT_ELIGIBLE):
            raise OutputCheckError("SCOPE_MISMATCH")
        last = series["last_valid_observed_date"]
        age = None if last is None else (cutoff - date.fromisoformat(last)).days
        if age != series["age_days_at_cutoff"] or (age is not None and age < 0):
            raise OutputCheckError("INPUT_AGE_INCONSISTENT")
        due = series["scope"] in fa.PRODUCING_SCOPES and age is not None and age <= max_age
        points = series["predictions"]
        if bool(points) != due:
            raise OutputCheckError("PREDICTION_PRESENCE_VIOLATES_SCOPE_OR_AGE")
        if bool(points) == bool(series["internal_no_result_reason"]):
            raise OutputCheckError("NO_RESULT_REASON_INCONSISTENT")
        if not points:
            continue
        if [p["horizon_days"] for p in points] != list(DEFAULT_HORIZONS):
            raise OutputCheckError("HORIZON_SET_INVALID")
        for p in points:
            if p["target_date"] != (base_date + timedelta(days=p["horizon_days"])).isoformat():
                raise OutputCheckError("TARGET_DATE_MISMATCH")
            if p["lower_bound"] is not None or p["upper_bound"] is not None:
                raise OutputCheckError("UNVALIDATED_BOUND_PRESENT")
            check_price(p["predicted_price"])


def _freshness(artifact: dict[str, Any]) -> dict[str, Any]:
    producing = [s for s in artifact["series"] if s["scope"] in fa.PRODUCING_SCOPES]
    return {
        "information_cutoff": artifact["information_cutoff"],
        "max_age_days_at_cutoff": artifact["model"]["max_age_days_at_cutoff"],
        "last_source_date": artifact["input"]["last_source_date"],
        "cutoff_days_after_last_source_date": artifact["input"][
            "cutoff_days_after_last_source_date"
        ],
        "producing_scope_series": len(producing),
        "producing_series_with_predictions": sum(1 for s in producing if s["predictions"]),
        "producing_series_without_predictions": dict(
            sorted(
                Counter(
                    s["internal_no_result_reason"] for s in producing if not s["predictions"]
                ).items()
            )
        ),
        "prediction_points": sum(len(s["predictions"]) for s in artifact["series"]),
        "no_result_reasons_all_series": artifact["summary"]["no_result_reasons"],
    }


def _record(**fields: Any) -> str:
    return dump_json({"ledger_schema": LEDGER_SCHEMA, "status": LEDGER_STATUS, **fields})


def _verified_duplicate(slot: Path, attempt: Attempt) -> RunReport:
    assert attempt.result is not None  # noqa: S101 - caller selected a closed attempt
    artifact = _attempt_path(slot, attempt.number, "forecast_artifact")
    if not artifact.is_file() or sha256_file(artifact) != attempt.result.get("artifact_sha256"):
        raise LedgerError(f"RECORDED_ARTIFACT_CHANGED:{artifact.name}")
    return RunReport(slot, attempt.number, True, attempt.result)


def run_batch(
    snapshot_dir: Path,
    ledger_dir: Path,
    *,
    base_date: date,
    lag: int = 1,
    close_open_attempt: int | None = None,
    build: Callable[..., dict[str, Any]] = fa.build_artifact,
) -> RunReport:
    """Run one slot once. Returns the recorded (or already recorded) result, also on failure.

    Raises ``ValueError`` for an unusable request (nothing written), :class:`SlotBusyError` when
    an attempt holds the slot, and :class:`LedgerError` when the ledger itself is inconsistent.
    """
    if lag < 1:
        raise ValueError("LAG_MUST_BE_POSITIVE")
    # Overflowing dates are a usage error, so they are rejected before anything is claimed.
    base_date - timedelta(days=lag)
    base_date + timedelta(days=max(DEFAULT_HORIZONS))

    slot = ledger_dir / slot_name(base_date, lag)
    attempts = read_attempts(slot)
    if close_open_attempt is not None:
        if not attempts or attempts[-1].number != close_open_attempt or attempts[-1].result:
            raise ValueError("NO_SUCH_OPEN_ATTEMPT")
        publish_exclusive(
            _attempt_path(slot, close_open_attempt, "result"),
            _record(outcome=FAILED, error_code=OPERATOR_CLOSED, finished_at=_now()),
        )
        attempts = read_attempts(slot)
    if attempts and attempts[-1].result is None:
        raise SlotBusyError(f"OPEN_ATTEMPT:{attempts[-1].number}")

    current = fingerprint(snapshot_dir, base_date, lag)
    completed = [a for a in attempts if a.result and a.result.get("outcome") in COMPLETED_OUTCOMES]
    for attempt in completed:
        if attempt.claim.get("fingerprint") == current:
            return _verified_duplicate(slot, attempt)

    if not attempts:
        trigger = FIRST_ATTEMPT
    elif attempts[-1].claim.get("fingerprint") == current:
        trigger = RETRY_AFTER_FAILURE
    else:
        trigger = INPUT_OR_CODE_CHANGED
    number = len(attempts) + 1
    slot.mkdir(parents=True, exist_ok=True)
    claim = _record(
        attempt=number, trigger=trigger, fingerprint=current, claimed_at=_now(), pid=os.getpid()
    )
    if not publish_exclusive(_attempt_path(slot, number, "claim"), claim):
        raise SlotBusyError(f"CLAIM_LOST:{number}")

    # From here on every ordinary error closes the attempt. A kill or Ctrl-C leaves it open.
    try:
        artifact = build(snapshot_dir, base_date=base_date, lag=lag)
        if artifact["input"]["file_sha256"] != current["input_file_sha256"]:
            raise SnapshotError("SNAPSHOT_CHANGED_DURING_RUN")
        check_artifact(artifact, base_date=base_date, lag=lag)
        path = _attempt_path(slot, number, "forecast_artifact")
        if not publish_exclusive(path, dump_json(artifact)):
            raise LedgerError(f"ARTIFACT_PATH_OCCUPIED:{path.name}")
        freshness = _freshness(artifact)
        fields: dict[str, Any] = {
            "outcome": COMPLETED if freshness["prediction_points"] else COMPLETED_NO_PREDICTIONS,
            "error_code": None,
            "artifact_file": path.name,
            "artifact_sha256": sha256_file(path),
            "freshness": freshness,
        }
    except (SnapshotError, AggregationError, OutputCheckError, LedgerError) as exc:
        fields = {"outcome": FAILED, "error_code": str(exc)}
    except Exception as exc:  # noqa: BLE001 - recorded without text, which may quote source values
        fields = {"outcome": FAILED, "error_code": f"UNEXPECTED_{type(exc).__name__}"}
    result = _record(attempt=number, finished_at=_now(), **fields)
    result_path = _attempt_path(slot, number, "result")
    if not publish_exclusive(result_path, result):
        raise LedgerError(f"ATTEMPT_CLOSED_BY_ANOTHER_PROCESS:{number}")
    return RunReport(slot, number, False, _read_record(result_path))
