"""Resumable, serial KAMIS sample collector built on the validated probe transport.

Run directory layout (all git-ignored under ``data/raw``)::

    <run-dir>/run.json          frozen run identity: period, filters, catalog hash, plan
    <run-dir>/catalog.json      byte copy of the catalog the run was created with
    <run-dir>/checkpoint.json   per-query state + attempt evidence + session log (atomic)
    <run-dir>/raw/              one sanitized response + manifest per attempt (probe format)

Rules:

* Every request goes through :func:`kamis_probe.run_probe` (HTTPS www.kamis.or.kr:443
  origin checks, credential redaction, exclusive per-attempt artifacts).
* One request at a time, at least ``min_interval_s`` between request starts, at most
  ``max_requests`` per invocation, at most ``max_attempts`` per query in total. The wall
  clock start of the latest request is checkpointed *before* it is sent, so the interval
  also holds across invocations (budget stop, crash or kill followed by an immediate resume).
* ``000`` (validated shape) and ``001`` (no data) complete a query. ``200``/``900``,
  unknown codes/shapes, malformed ``000``, TLS/origin/redirect failures stop the run.
  Only timeouts, network errors, HTTP 429 and 5xx are retried, honoring ``Retry-After``.
  Every retry wait is first checkpointed as ``DEFERRED`` with its full, unshortened
  not-before deadline, then waited for in-process only if the remaining time is at most
  ``max_wait_s``; otherwise the run exits incomplete. A resumed run obeys the remaining
  deadline and never clears it before a request may legally start. A ``Retry-After`` whose
  deadline cannot be represented stops the query (``RETRY_AFTER_UNREPRESENTABLE``) instead of
  substituting an earlier time.
* A query is ``DONE`` only after its artifact is written and hashed and the checkpoint has
  been atomically replaced. On resume, a ``DONE`` query is skipped only if its artifact
  still exists with the recorded SHA-256; otherwise the run refuses unless
  ``requeue_invalid`` is set. A changed catalog/period/filter/plan is always refused.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess  # noqa: S404 - fixed git argv only, for revision metadata
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from agrihungry_ml import __version__
from agrihungry_ml.collection import kamis_probe as kp
from agrihungry_ml.collection.kamis_catalog import (
    Catalog,
    PlannedQuery,
    build_plan,
    canonical_sha256,
    parse_catalog,
    plan_fingerprint,
)
from agrihungry_ml.config import KamisCredentials

RUN_SCHEMA = 1
CHECKPOINT_SCHEMA = 2  # 2 adds last_request_started_at; 1 is upgraded on open
_UPGRADABLE_CHECKPOINT_SCHEMAS = frozenset({1, CHECKPOINT_SCHEMA})

# Project-chosen conservative defaults; KAMIS publishes no quota/interval (unverified).
DEFAULT_MIN_INTERVAL_S = 2.0
MIN_INTERVAL_FLOOR_S = 1.0
MIN_INTERVAL_CAP_S = 600.0
DEFAULT_MAX_ATTEMPTS = 3
MAX_ATTEMPTS_CAP = 5
DEFAULT_MAX_WAIT_S = 60.0
MAX_WAIT_CAP_S = 600.0
DEFAULT_BACKOFF_BASE_S = 5.0
BACKOFF_BASE_CAP_S = 3600.0
TIMEOUT_CAP_S = 60.0
MAX_REQUESTS_CAP = 1000
# In-process waits per gate before deferring (guards against a wall clock that does not
# advance while sleeping); never an early request.
MAX_GATE_SLEEPS = 3

PENDING = "PENDING"
IN_PROGRESS = "IN_PROGRESS"
DONE_000 = "DONE_000"
DONE_001 = "DONE_001"
DEFERRED = "DEFERRED"
FAILED = "FAILED"
DONE_STATES = frozenset({DONE_000, DONE_001})
STATES = (PENDING, IN_PROGRESS, DONE_000, DONE_001, DEFERRED, FAILED)

TRANSIENT_CODES = frozenset(
    {"TIMEOUT", "NETWORK_ERROR", "HTTP_429", "HTTP_500", "HTTP_502", "HTTP_503", "HTTP_504"}
)

# Collect results (also the CLI's fixed status words).
COMPLETE = "COMPLETE"
INCOMPLETE_BUDGET = "INCOMPLETE_BUDGET"
INCOMPLETE_DEFERRED = "INCOMPLETE_DEFERRED"
STOPPED = "STOPPED"


class CollectError(kp.ProbeError):
    """Refusal/failure with a fixed, non-sensitive code."""


class Clock(Protocol):
    def now(self) -> datetime: ...  # timezone-aware
    def monotonic(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now().astimezone()

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def iso(dt: datetime) -> str:
    """Offset ISO-8601 timestamp, second precision (e.g. ``2026-11-30T10:00:00+09:00``)."""
    return dt.isoformat(timespec="seconds")


def iso_exact(dt: datetime) -> str:
    """Offset ISO-8601 instant without truncation (microseconds only when nonzero).

    Used for not-before deadlines and request starts, where rounding down to whole seconds
    would allow an early request.
    """
    return dt.isoformat()


def parse_instant(value: Any) -> datetime | None:
    """Parse a checkpointed aware timestamp; ``None`` stays ``None``; anything else is corrupt."""
    if value is None:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        raise CollectError("CHECKPOINT_CORRUPT") from None
    if dt.utcoffset() is None:
        raise CollectError("CHECKPOINT_CORRUPT")
    return dt


def git_info() -> dict[str, Any]:
    """Revision and dirty flag of the checkout containing this module ("unknown" if none)."""
    root = Path(__file__).resolve().parents[3]
    if not (root / "pyproject.toml").is_file():  # installed copy, not a source checkout
        return {"revision": "unknown", "dirty": None}
    try:
        rev = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        status = subprocess.run(  # noqa: S603
            ["git", "status", "--porcelain"],  # noqa: S607
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {"revision": "unknown", "dirty": None}
    return {"revision": rev or "unknown", "dirty": bool(status.strip())}


# --------------------------------------------------------------------------- files


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def write_atomic(path: Path, text: str, secrets: Iterable[str] = ()) -> None:
    """Write via a temp file + ``os.replace`` so a crash never leaves a partial file."""
    kp.assert_no_secret(text, secrets)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_exclusive(path: Path, data: bytes | str, secrets: Iterable[str] = ()) -> None:
    text = data if isinstance(data, str) else data.decode("utf-8")
    kp.assert_no_secret(text, secrets)
    try:
        with path.open("xb") as fh:
            fh.write(data.encode("utf-8") if isinstance(data, str) else data)
    except FileExistsError:
        raise CollectError("OUTPUT_EXISTS") from None


def _read_json(path: Path, missing: str, corrupt: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CollectError(missing) from None
    except (OSError, ValueError):
        raise CollectError(corrupt) from None


def _safe_name(name: Any) -> str:
    """Artifact names in the checkpoint must be bare file names inside ``raw/``."""
    if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
        raise CollectError("CHECKPOINT_ARTIFACT_NAME_INVALID")
    return name


# --------------------------------------------------------------------------- run identity


@dataclass(frozen=True)
class RunSpec:
    """Everything that defines a run. Changing any of it requires a new run directory."""

    catalog: Catalog
    catalog_bytes: bytes
    start: date
    end: date
    regions: tuple[str, ...] | None
    items: tuple[str, ...] | None
    service_only: bool = False  # only the catalog's service combinations

    def plan(self) -> list[PlannedQuery]:
        return build_plan(
            self.catalog,
            self.start,
            self.end,
            regions=self.regions,
            items=self.items,
            service_only=self.service_only,
        )

    def identity(self, plan: list[PlannedQuery]) -> dict[str, Any]:
        return {
            "run_schema": RUN_SCHEMA,
            "source": {
                "name": "KAMIS",
                "action": kp.ACTION,
                "price_type": "RETAIL",
                "currency": "KRW",
                "endpoint": f"{kp.KAMIS_SCHEME}://{kp.KAMIS_HOST}{kp.KAMIS_PATH}",
            },
            "fixed_params": {"p_returntype": "json", "p_convert_kg_yn": "N"},
            "period": {"start": self.start.isoformat(), "end": self.end.isoformat()},
            "filters": {
                "regions": list(self.regions) if self.regions is not None else None,
                "items": list(self.items) if self.items is not None else None,
                # Added only when set, so run identities created before it stay unchanged.
                **({"service_only": True} if self.service_only else {}),
            },
            "catalog": {"catalog_id": self.catalog.catalog_id, "sha256": self.catalog.sha256},
            "plan": {"fingerprint": plan_fingerprint(plan), "query_count": len(plan)},
        }


def make_spec(
    catalog_path: Path,
    start: date,
    end: date,
    regions: Iterable[str] | None = None,
    items: Iterable[str] | None = None,
    *,
    today: date | None = None,
    service_only: bool = False,
) -> RunSpec:
    try:
        raw_bytes = catalog_path.read_bytes()
    except FileNotFoundError:
        raise CollectError("CATALOG_NOT_FOUND") from None
    except OSError:
        raise CollectError("CATALOG_UNREADABLE") from None
    try:
        raw = json.loads(raw_bytes.decode("utf-8"))
    except ValueError:
        raise CollectError("CATALOG_UNREADABLE") from None
    if end < start:
        raise CollectError("INVALID_PERIOD_ORDER")
    if today is not None and end >= today:
        # Only closed days: the frozen period must not include today or the future.
        raise CollectError("PERIOD_END_NOT_IN_PAST")
    spec = RunSpec(
        catalog=parse_catalog(raw),
        catalog_bytes=raw_bytes,
        start=start,
        end=end,
        regions=tuple(regions) if regions is not None else None,
        items=tuple(items) if items is not None else None,
        service_only=service_only,
    )
    spec.plan()  # validates filters / duplicate query specs early
    return spec


@dataclass
class Run:
    run_dir: Path
    spec: RunSpec
    plan: list[PlannedQuery]
    manifest: dict[str, Any]
    checkpoint: dict[str, Any]
    notes: list[str]

    @property
    def raw_dir(self) -> Path:
        return self.run_dir / "raw"

    @property
    def fingerprint(self) -> str:
        return self.manifest["run_fingerprint"]

    def state_counts(self) -> dict[str, int]:
        counts = dict.fromkeys(STATES, 0)
        for q in self.plan:
            counts[self.checkpoint["queries"][q.query_id]["state"]] += 1
        return counts


def _new_query_state() -> dict[str, Any]:
    return {
        "state": PENDING,
        "attempts": [],
        "transient_failures": 0,
        "retry_not_before": None,
        "completed": None,
    }


def _validate_and_repair(run: Run, *, requeue_invalid: bool, fix: bool) -> None:
    """Check DONE artifacts and interrupted attempts; requeue only when explicitly allowed.

    ``fix=False`` (plan preview) never changes state but reports what would happen.
    """
    queries = run.checkpoint.get("queries")
    if not isinstance(queries, dict):
        raise CollectError("CHECKPOINT_CORRUPT")
    parse_instant(run.checkpoint.get("last_request_started_at"))
    known = {q.query_id for q in run.plan}
    if set(queries) - known:
        raise CollectError("CHECKPOINT_UNKNOWN_QUERY")
    for q in run.plan:
        st = queries.setdefault(q.query_id, _new_query_state())
        if not isinstance(st, dict) or st.get("state") not in STATES:
            raise CollectError("CHECKPOINT_CORRUPT")
        parse_instant(st.get("retry_not_before"))
        if st["state"] == IN_PROGRESS:
            # Crash/kill during a request: the attempt is not done; its probe manifest
            # stays on disk as IN_PROGRESS evidence. Requeue explicitly and say so. A
            # recorded retry deadline is kept: an interruption never erases a cooldown.
            run.notes.append(f"interrupted attempt requeued: {q.query_id[:12]}")
            if fix:
                st["attempts"].append({"outcome": "INTERRUPTED", "at": None})
                st["state"] = PENDING
        elif st["state"] in DONE_STATES:
            done = st.get("completed") or {}
            name = _safe_name(done.get("artifact"))
            path = run.raw_dir / name
            ok = path.is_file() and sha256_file(path) == done.get("sha256")
            if not ok:
                if not requeue_invalid:
                    raise CollectError("COMPLETED_ARTIFACT_MISSING_OR_CHANGED")
                run.notes.append(f"invalid completed artifact requeued: {q.query_id[:12]}")
                if fix:
                    st["attempts"].append(
                        {"outcome": "REQUEUED_INVALID_ARTIFACT", "artifact": name}
                    )
                    st["state"] = PENDING
                    st["completed"] = None


def open_run(
    run_dir: Path,
    spec: RunSpec,
    *,
    create: bool,
    clock: Clock,
    requeue_invalid: bool = False,
    secrets: Iterable[str] = (),
) -> Run | None:
    """Load (and validate) an existing run, or create it when ``create`` is set.

    Returns ``None`` when the run does not exist and ``create`` is false (plan preview).
    """
    plan = spec.plan()
    identity = spec.identity(plan)
    fingerprint = canonical_sha256(identity)
    manifest_path = run_dir / "run.json"
    secrets = tuple(secrets)

    if manifest_path.exists():
        manifest = _read_json(manifest_path, "RUN_MANIFEST_MISSING", "RUN_MANIFEST_CORRUPT")
        if not isinstance(manifest, dict) or manifest.get("run_schema") != RUN_SCHEMA:
            raise CollectError("RUN_MANIFEST_CORRUPT")
        if manifest.get("run_fingerprint") != fingerprint:
            # Different catalog, period, filters, endpoint or plan: never mix into this run.
            raise CollectError("RUN_IDENTITY_MISMATCH")
        frozen = run_dir / "catalog.json"
        if not frozen.is_file() or sha256_file(frozen) != manifest["catalog"]["file_sha256"]:
            raise CollectError("RUN_CATALOG_COPY_CHANGED")
        checkpoint = _read_json(
            run_dir / "checkpoint.json", "CHECKPOINT_MISSING", "CHECKPOINT_CORRUPT"
        )
        if (
            not isinstance(checkpoint, dict)
            or checkpoint.get("checkpoint_schema") not in _UPGRADABLE_CHECKPOINT_SCHEMAS
            or checkpoint.get("run_fingerprint") != fingerprint
        ):
            raise CollectError("CHECKPOINT_CORRUPT")
        # Schema 1 had no persisted request start: upgraded in memory, saved on next write.
        checkpoint["checkpoint_schema"] = CHECKPOINT_SCHEMA
        checkpoint.setdefault("last_request_started_at", None)
        run = Run(run_dir, spec, plan, manifest, checkpoint, [])
        _validate_and_repair(run, requeue_invalid=requeue_invalid, fix=create)
        return run

    if not create:
        return None
    if run_dir.exists() and any(run_dir.iterdir()):
        raise CollectError("RUN_DIR_NOT_EMPTY")
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    manifest = {
        **identity,
        "run_fingerprint": fingerprint,
        "run_id": run_dir.name,
        "created_at": iso(clock.now()),
        "tool": f"agrihungry-ml {__version__} kamis-collect",
        "code": {"version": __version__, **git_info()},
        "catalog": {
            **identity["catalog"],
            "file_name": "catalog.json",
            "file_sha256": hashlib.sha256(spec.catalog_bytes).hexdigest(),
        },
        "credential_params": {p: kp.REDACTED for p in kp.CREDENTIAL_PARAMS},
        "queries": [q.record() for q in plan],
    }
    checkpoint = {
        "checkpoint_schema": CHECKPOINT_SCHEMA,
        "run_fingerprint": fingerprint,
        "queries": {q.query_id: _new_query_state() for q in plan},
        "last_request_started_at": None,
        "sessions": [],
    }
    # run.json is written last: its presence means the run is fully initialized. A crash
    # before that leaves a non-empty directory that is refused (RUN_DIR_NOT_EMPTY).
    write_exclusive(run_dir / "catalog.json", spec.catalog_bytes, secrets)
    write_atomic(run_dir / "checkpoint.json", _dump(checkpoint), secrets)
    write_exclusive(run_dir / "run.json", _dump(manifest), secrets)
    return Run(run_dir, spec, plan, manifest, checkpoint, [])


def spec_from_run_dir(run_dir: Path) -> RunSpec:
    """Rebuild the frozen spec from ``run.json`` + ``catalog.json`` (offline report path)."""
    manifest = _read_json(run_dir / "run.json", "RUN_MANIFEST_MISSING", "RUN_MANIFEST_CORRUPT")
    try:
        period, filters = manifest["period"], manifest["filters"]
        start = date.fromisoformat(period["start"])
        end = date.fromisoformat(period["end"])
    except (KeyError, TypeError, ValueError):
        raise CollectError("RUN_MANIFEST_CORRUPT") from None
    return make_spec(
        run_dir / "catalog.json",
        start,
        end,
        filters.get("regions"),
        filters.get("items"),
        service_only=bool(filters.get("service_only", False)),
    )


def save_checkpoint(run: Run, secrets: Iterable[str] = ()) -> None:
    write_atomic(run.run_dir / "checkpoint.json", _dump(run.checkpoint), secrets)


# --------------------------------------------------------------------------- collection


@dataclass(frozen=True)
class CollectSettings:
    max_requests: int
    min_interval_s: float = DEFAULT_MIN_INTERVAL_S
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    timeout_s: float = kp.DEFAULT_TIMEOUT_S
    max_wait_s: float = DEFAULT_MAX_WAIT_S
    backoff_base_s: float = DEFAULT_BACKOFF_BASE_S
    retry_failed: bool = False

    def __post_init__(self) -> None:
        for value, code in (
            (self.max_requests, "INVALID_MAX_REQUESTS"),
            (self.max_attempts, "INVALID_MAX_ATTEMPTS"),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise CollectError(code)
        # Timing controls must be finite real numbers (NaN/inf would bypass pacing or
        # overflow a deadline). Each bound below is also written so that NaN fails it.
        for value, code in (
            (self.min_interval_s, "INVALID_MIN_INTERVAL"),
            (self.timeout_s, "INVALID_TIMEOUT"),
            (self.max_wait_s, "INVALID_MAX_WAIT"),
            (self.backoff_base_s, "INVALID_BACKOFF"),
        ):
            if (
                not isinstance(value, int | float)
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise CollectError(code)
        if not 1 <= self.max_requests <= MAX_REQUESTS_CAP:
            raise CollectError("INVALID_MAX_REQUESTS")
        if not self.min_interval_s >= MIN_INTERVAL_FLOOR_S:
            raise CollectError("MIN_INTERVAL_TOO_SMALL")
        if not self.min_interval_s <= MIN_INTERVAL_CAP_S:
            raise CollectError("INVALID_MIN_INTERVAL")
        if not 1 <= self.max_attempts <= MAX_ATTEMPTS_CAP:
            raise CollectError("INVALID_MAX_ATTEMPTS")
        if not 0 < self.timeout_s <= TIMEOUT_CAP_S:
            raise CollectError("INVALID_TIMEOUT")
        if not 0 <= self.max_wait_s <= MAX_WAIT_CAP_S:
            raise CollectError("INVALID_MAX_WAIT")
        if not 0 <= self.backoff_base_s <= BACKOFF_BASE_CAP_S:
            raise CollectError("INVALID_BACKOFF")


@dataclass(frozen=True)
class CollectResult:
    status: str  # COMPLETE / INCOMPLETE_BUDGET / INCOMPLETE_DEFERRED / STOPPED
    reason: str | None  # fixed code, e.g. SOURCE_900, RETRY_EXHAUSTED, PREVIOUS_FAILURE
    requests_sent: int
    state_counts: dict[str, int]
    retry_not_before: str | None = None


def pending_requests(run: Run) -> int:
    """Queries that still need a request (upper bound for the next invocation)."""
    return sum(
        1 for q in run.plan if run.checkpoint["queries"][q.query_id]["state"] not in DONE_STATES
    )


def collect(
    run: Run,
    credentials: KamisCredentials,
    settings: CollectSettings,
    *,
    clock: Clock,
    fetch: kp.Fetcher | None = None,
) -> CollectResult:
    secrets = (credentials.cert_key, credentials.cert_id)
    kp.secret_variants(secrets)  # refuse unredactable (too short) secrets before any request
    session: dict[str, Any] = {
        "started_at": iso(clock.now()),
        "code": {"version": __version__, **git_info()},
        "settings": {
            "max_requests": settings.max_requests,
            "min_interval_s": settings.min_interval_s,
            "max_attempts": settings.max_attempts,
            "timeout_s": settings.timeout_s,
            "max_wait_s": settings.max_wait_s,
            "backoff_base_s": settings.backoff_base_s,
            "retry_failed": settings.retry_failed,
        },
        "notes": list(run.notes),
        "requests_sent": 0,
    }
    run.checkpoint["sessions"].append(session)
    save_checkpoint(run, secrets)

    sent = 0
    last_start_mono: float | None = None  # this invocation; the wall start is checkpointed

    def finish(status: str, reason: str | None, not_before: str | None = None) -> CollectResult:
        session.update(
            {
                "finished_at": iso(clock.now()),
                "requests_sent": sent,
                "result": status,
                "reason": reason,
                "state_counts": run.state_counts(),
            }
        )
        if not_before is not None:
            session["retry_not_before"] = not_before
        save_checkpoint(run, secrets)
        return CollectResult(status, reason, sent, run.state_counts(), not_before)

    def stamp() -> str:
        return clock.now().strftime("%Y%m%dT%H%M%S%z")

    def next_deadline(outcome: kp.ProbeOutcome, failures: int) -> datetime | None:
        """Full not-before time of the next attempt (never shortened); None if unrepresentable."""
        now = clock.now()
        ra = outcome.retry_after
        try:
            if ra is not None and ra.at_utc is not None:
                return max(now, ra.at_utc.astimezone(now.tzinfo))
            if ra is not None and ra.seconds is not None:
                return now + timedelta(seconds=ra.seconds)
            if ra is not None:
                return now
            return now + timedelta(seconds=settings.backoff_base_s * 2 ** (failures - 1))
        except (OverflowError, ValueError):
            return None

    def gate(st: dict[str, Any], defer_reason: str | None) -> CollectResult | None:
        """Wait (bounded) until the query's retry deadline and the request spacing both allow a
        request start. Returns a deferred result instead of waiting longer than allowed."""
        for sleeps in range(MAX_GATE_SLEEPS + 1):
            now = clock.now()
            retry_nb = parse_instant(st["retry_not_before"])
            last = parse_instant(run.checkpoint["last_request_started_at"])
            pace_nb = last + timedelta(seconds=settings.min_interval_s) if last else None
            retry_wait = (retry_nb - now).total_seconds() if retry_nb else 0.0
            pace_wait = (pace_nb - now).total_seconds() if pace_nb else 0.0
            if last_start_mono is not None:
                elapsed = clock.monotonic() - last_start_mono
                pace_wait = max(pace_wait, settings.min_interval_s - elapsed)
            wait = max(retry_wait, pace_wait)
            if wait <= 0:
                return None
            if retry_wait > 0 and (retry_wait > settings.max_wait_s or sleeps == MAX_GATE_SLEEPS):
                return finish(
                    INCOMPLETE_DEFERRED, defer_reason or "RETRY_NOT_BEFORE", st["retry_not_before"]
                )
            if pace_wait > settings.min_interval_s or sleeps == MAX_GATE_SLEEPS:
                # Wall clock moved backwards or does not advance: defer, never send early.
                return finish(
                    INCOMPLETE_DEFERRED,
                    "MIN_INTERVAL_NOT_ELAPSED",
                    iso_exact(pace_nb) if pace_nb is not None else None,
                )
            clock.sleep(wait)
        return None  # pragma: no cover - the last iteration always returns

    for pq in run.plan:
        st = run.checkpoint["queries"][pq.query_id]
        if st["state"] in DONE_STATES:
            continue
        if st["state"] == FAILED:
            if not settings.retry_failed:
                return finish(STOPPED, "PREVIOUS_FAILURE")
            if st.get("retry_blocked"):
                # The server asked for a wait we cannot represent: never retried automatically.
                return finish(STOPPED, st["retry_blocked"])
            # A recorded server deadline survives the requeue; gate() still obeys it.
            st.update(
                {
                    "state": DEFERRED if st["retry_not_before"] else PENDING,
                    "transient_failures": 0,
                }
            )
            st["attempts"].append({"outcome": "REQUEUED_BY_RETRY_FAILED"})

        defer_reason: str | None = None
        while True:
            if st["transient_failures"] >= settings.max_attempts:
                st["state"] = FAILED
                return finish(STOPPED, "RETRY_EXHAUSTED")
            if sent >= settings.max_requests:
                return finish(INCOMPLETE_BUDGET, "MAX_REQUESTS_REACHED")
            blocked = gate(st, defer_reason)
            if blocked is not None:
                return blocked
            started = clock.now()
            st["state"] = IN_PROGRESS
            run.checkpoint["last_request_started_at"] = iso_exact(started)
            # Saved before sending: a crash from here on never looks DONE, and the spacing to
            # the next request holds even if this process dies.
            save_checkpoint(run, secrets)

            last_start_mono = clock.monotonic()
            requested_at = iso(started)
            try:
                outcome = kp.run_probe(
                    pq.query,
                    credentials,
                    run.raw_dir,
                    fetch=fetch,
                    timeout_s=settings.timeout_s,
                    now=stamp,
                )
            except kp.ProbeError as exc:
                # Local failures (sanitize, output name) before/after sending: stop.
                sent += 1
                st["attempts"].append({"outcome": exc.code, "requested_at": requested_at})
                st.update({"state": FAILED, "retry_not_before": None})
                return finish(STOPPED, exc.code)
            sent += 1
            attempt: dict[str, Any] = {
                "outcome": outcome.status,
                "source_code": outcome.source_code,
                "requested_at": requested_at,
                "probe_manifest": outcome.manifest.name if outcome.manifest else None,
                "artifact": outcome.artifact.name if outcome.artifact else None,
                "artifact_sha256": sha256_file(outcome.artifact) if outcome.artifact else None,
            }
            if outcome.retry_after is not None:
                attempt["retry_after"] = outcome.retry_after.as_record()
            st["attempts"].append(attempt)

            if outcome.status in ("SOURCE_000", "SOURCE_001") and outcome.artifact:
                st["state"] = DONE_000 if outcome.status == "SOURCE_000" else DONE_001
                st["retry_not_before"] = None
                st["completed"] = {
                    "artifact": attempt["artifact"],
                    "sha256": attempt["artifact_sha256"],
                    "source_code": outcome.source_code,
                    "row_count": outcome.summary.get("row_count"),
                    "collected_at": requested_at,
                }
                save_checkpoint(run, secrets)
                break
            if outcome.status not in TRANSIENT_CODES:
                st.update({"state": FAILED, "retry_not_before": None})
                return finish(STOPPED, outcome.status)

            st["transient_failures"] += 1
            deadline = next_deadline(outcome, st["transient_failures"])
            if deadline is None:
                attempt["retry_not_before"] = "UNREPRESENTABLE"
                st.update(
                    {
                        "state": FAILED,
                        "retry_not_before": None,
                        "retry_blocked": "RETRY_AFTER_UNREPRESENTABLE",
                    }
                )
                return finish(STOPPED, "RETRY_AFTER_UNREPRESENTABLE")
            attempt["retry_not_before"] = iso_exact(deadline)
            # Recorded even when retries are exhausted, so a later --retry-failed obeys it.
            st["retry_not_before"] = iso_exact(deadline)
            if st["transient_failures"] >= settings.max_attempts:
                st["state"] = FAILED
                return finish(STOPPED, "RETRY_EXHAUSTED")
            st["state"] = DEFERRED
            save_checkpoint(run, secrets)  # the full deadline is durable before any wait
            defer_reason = outcome.status

    return finish(COMPLETE, None)


def record_outputs(run: Run, checksums: dict[str, str]) -> None:
    """Attach derived-output checksums to this invocation's (latest) session."""
    sessions = run.checkpoint["sessions"]
    if sessions:
        sessions[-1]["output_checksums"] = checksums
        save_checkpoint(run)
