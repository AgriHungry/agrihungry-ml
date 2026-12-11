"""``kamis-collect`` and ``kamis-report`` subcommands (registered by :mod:`agrihungry_ml.cli`).

Output is limited to fixed status words, codes, counts, paths and checksums. Credentials,
request URLs and exception messages are never printed.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path
from typing import Any

from agrihungry_ml.config import EnvFileNotFoundError, load_config

EXIT_READY = 0
EXIT_MISSING = 1
EXIT_USAGE = 2
EXIT_FAILED = 3
EXIT_INCOMPLETE = 5

DEFAULT_CATALOG = Path("config/kamis_sample_catalog.json")
DEFAULT_PROCESSED_ROOT = Path("data/processed/kamis_runs")
DEFAULT_REPORTS_ROOT = Path("reports/kamis_runs")

# Refusals caused by on-disk evidence (not by arguments) exit as failures, not usage errors.
_EVIDENCE_ERRORS = frozenset(
    {
        "COMPLETED_ARTIFACT_MISSING_OR_CHANGED",
        "CHECKPOINT_CORRUPT",
        "CHECKPOINT_MISSING",
        "CHECKPOINT_UNKNOWN_QUERY",
        "CHECKPOINT_ARTIFACT_NAME_INVALID",
        "RUN_MANIFEST_CORRUPT",
        "RUN_CATALOG_COPY_CHANGED",
    }
)


def _csv_list(value: str) -> list[str]:
    parts = [v.strip() for v in value.split(",")]
    if not all(parts):
        raise argparse.ArgumentTypeError("empty value in comma-separated list")
    return parts


def _add_output_dirs(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help=f"Derived CSV/metadata dir (default: {DEFAULT_PROCESSED_ROOT}/<run-id>).",
    )
    p.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help=f"Quality report dir (default: {DEFAULT_REPORTS_ROOT}/<run-id>).",
    )


def add_parsers(subparsers: Any) -> None:
    collect = subparsers.add_parser(
        "kamis-collect",
        help="Plan (default) or run (--send) a resumable serial KAMIS sample collection.",
        description=(
            "Deterministic request plan from a checked-in catalog of officially verified "
            "codes. The period is frozen in <run-dir>/run.json; re-running with the same "
            "arguments resumes from the checkpoint and skips completed queries whose "
            "artifacts still match their SHA-256. A different catalog/period/filter is "
            "refused. Without --send nothing is sent, nothing is written and no credentials "
            "are read. Exit status: 0 complete (or plan printed), 5 incomplete (request "
            "budget reached or deferred by Retry-After), 3 stopped (source 200/900, unknown "
            "shape, TLS/origin error, retries exhausted, invalid artifact), 1 missing "
            "credentials, 2 usage error or run identity mismatch."
        ),
    )
    collect.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_CATALOG,
        help=f"Sample catalog JSON (default: {DEFAULT_CATALOG}).",
    )
    collect.add_argument("--start", required=True, type=date.fromisoformat, help="YYYY-MM-DD")
    collect.add_argument(
        "--end", required=True, type=date.fromisoformat, help="YYYY-MM-DD, before today"
    )
    collect.add_argument(
        "--run-dir", required=True, type=Path, help="Run directory, e.g. data/raw/kamis_runs/X"
    )
    collect.add_argument("--regions", type=_csv_list, help="Subset of catalog region codes.")
    collect.add_argument("--items", type=_csv_list, help="Subset of catalog item keys.")
    collect.add_argument(
        "--service",
        action="store_true",
        help="Plan only the catalog's service combinations (--items must be service items).",
    )
    collect.add_argument("--list-queries", action="store_true", help="Print every query.")
    collect.add_argument("--send", action="store_true", help="Send requests (default: plan).")
    collect.add_argument(
        "--max-requests",
        type=int,
        help="Required with --send: request budget for this invocation (retries count).",
    )
    collect.add_argument(
        "--min-interval-s",
        type=float,
        help="Seconds between request starts (project choice; default 2.0, minimum 1.0).",
    )
    collect.add_argument("--max-attempts", type=int, help="Attempts per query (default 3, max 5).")
    collect.add_argument("--timeout-s", type=float, help="Request timeout (default 30, max 60).")
    collect.add_argument(
        "--max-wait-s",
        type=float,
        help=(
            "Longest in-process wait for a recorded retry deadline; longer remaining waits "
            "are checkpointed and exit 5 (default 60, max 600)."
        ),
    )
    collect.add_argument(
        "--retry-failed",
        action="store_true",
        help="Requeue the query that stopped an earlier invocation (after fixing the cause).",
    )
    collect.add_argument(
        "--requeue-invalid",
        action="store_true",
        help="Requeue completed queries whose artifact is missing or changed.",
    )
    collect.add_argument("--env-file", type=Path, help="Dotenv file with credentials.")
    _add_output_dirs(collect)

    report = subparsers.add_parser(
        "kamis-report",
        help="Regenerate normalized CSV and quality report of a run (offline).",
        description=(
            "Rebuild rows/observations/quarantine CSV, sample metadata and the quality "
            "report from the validated completed artifacts of <run-dir>. No network, no "
            "credentials, checkpoint not modified. Output is deterministic. Exit status: "
            "0 ok, 3 invalid run or artifact, 2 usage error."
        ),
    )
    report.add_argument("--run-dir", required=True, type=Path, help="Existing run directory.")
    _add_output_dirs(report)

    freeze = subparsers.add_parser(
        "kamis-freeze-market",
        help="Freeze a MARKET-only experimental snapshot of a completed run (offline).",
        description=(
            "Validate a completed run (raw artifact SHA-256, run/catalog/checkpoint identity) "
            "and its derived rows/observations CSV, then write market_rows.csv (in-range "
            "MARKET rows incl. null prices), market_observations.csv (valid MARKET "
            "observations) and manifest.json into --out. 평균/평년/out-of-range rows are "
            "excluded. No network, no credentials. Re-running on the same inputs and code "
            "changes nothing; any other difference is refused. Exit status: 0 created or "
            "unchanged, 3 invalid input or snapshot conflict, 2 usage error."
        ),
    )
    freeze.add_argument("--run-dir", required=True, type=Path, help="Completed run directory.")
    freeze.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help=f"Derived CSV dir of the run (default: {DEFAULT_PROCESSED_ROOT}/<run-id>).",
    )
    freeze.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Snapshot dir; its name is the snapshot id, e.g. data/processed/frozen/<id>.",
    )


def _output_dirs(args: argparse.Namespace) -> tuple[Path, Path]:
    run_id = args.run_dir.name
    return (
        args.processed_dir or DEFAULT_PROCESSED_ROOT / run_id,
        args.reports_dir or DEFAULT_REPORTS_ROOT / run_id,
    )


def _states(counts: dict[str, int]) -> str:
    return "states: " + " ".join(f"{k}={v}" for k, v in counts.items())


def _print_plan(args: argparse.Namespace, plan: list[Any], run: Any) -> None:
    from agrihungry_ml.collection import kamis_collector as kc
    from agrihungry_ml.collection import kamis_probe as kp

    print(f"endpoint: {kp.KAMIS_SCHEME}://{kp.KAMIS_HOST}{kp.KAMIS_PATH} action={kp.ACTION}")
    print(f"credentials: {', '.join(kp.CREDENTIAL_PARAMS)}={kp.REDACTED} (never printed)")
    fragments = sorted({(p.query.start_day, p.query.end_day) for p in plan})
    print(f"fragments: {len(fragments)}")
    for a, b in fragments:
        print(f"  {a.isoformat()}..{b.isoformat()} ({(b - a).days + 1} days)")
    combos = {(p.item_key, p.query.country_code) for p in plan}
    print(f"item x region combinations: {len(combos)}")
    print(f"planned queries: {len(plan)}")
    if args.list_queries:
        for p in plan:
            q = p.query
            print(
                f"  {p.query_id[:12]} {p.item_key} {q.country_code} "
                f"{q.item_category_code}/{q.item_code}/{q.kind_code} rank{q.product_rank_code} "
                f"{q.start_day.isoformat()}..{q.end_day.isoformat()}"
            )
    if run is None:
        print(f"run dir: {args.run_dir} (new; created on --send)")
        return
    print(f"run dir: {args.run_dir} (existing, identity matches)")
    print(_states(run.state_counts()))
    for note in run.notes:
        print(f"  note: {note}")
    print(f"queries still needing a request: {kc.pending_requests(run)} (retries extra)")


def _fail(prefix: str, code: str) -> int:
    print(f"{prefix}: {code}", file=sys.stderr)
    return EXIT_FAILED if code in _EVIDENCE_ERRORS else EXIT_USAGE


def run_collect(args: argparse.Namespace) -> int:
    # Imported lazily so help/check-config never load network code paths.
    from agrihungry_ml.collection import kamis_collector as kc
    from agrihungry_ml.collection import kamis_probe as kp

    clock = kc.SystemClock()
    try:
        spec = kc.make_spec(
            args.catalog,
            args.start,
            args.end,
            args.regions,
            args.items,
            today=clock.now().date(),
            service_only=args.service,
        )
        plan = spec.plan()
        preview = kc.open_run(
            args.run_dir, spec, create=False, clock=clock, requeue_invalid=args.requeue_invalid
        )
    except kp.ProbeError as exc:
        return _fail("error", exc.code)
    _print_plan(args, plan, preview)
    if not args.send:
        print("dry run: no request sent, no file written (add --send --max-requests N).")
        return EXIT_READY
    if args.max_requests is None:
        print("error: --send requires --max-requests", file=sys.stderr)
        return EXIT_USAGE
    overrides = {
        k: v
        for k, v in {
            "min_interval_s": args.min_interval_s,
            "max_attempts": args.max_attempts,
            "timeout_s": args.timeout_s,
            "max_wait_s": args.max_wait_s,
        }.items()
        if v is not None
    }
    try:
        settings = kc.CollectSettings(
            max_requests=args.max_requests, retry_failed=args.retry_failed, **overrides
        )
    except kp.ProbeError as exc:
        return _fail("error", exc.code)

    try:
        status = load_config(args.env_file)
    except EnvFileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if not status.ready:
        print("error: missing " + ", ".join(status.missing), file=sys.stderr)
        return EXIT_MISSING
    creds = status.credentials()

    try:
        run = kc.open_run(
            args.run_dir,
            spec,
            create=True,
            clock=clock,
            requeue_invalid=args.requeue_invalid,
            secrets=(creds.cert_key, creds.cert_id),
        )
        assert run is not None  # noqa: S101 - create=True always returns a run
        result = kc.collect(run, creds, settings, clock=clock)
    except kp.ProbeError as exc:
        print(f"collect: {exc.code}", file=sys.stderr)
        return EXIT_FAILED
    except Exception as exc:  # noqa: BLE001 - never echo exception text (may hold secrets)
        print(f"collect: UNEXPECTED_{type(exc).__name__}", file=sys.stderr)
        return EXIT_FAILED

    print(f"result: {result.status}" + (f" ({result.reason})" if result.reason else ""))
    print(f"requests sent: {result.requests_sent}")
    print(_states(result.state_counts))
    if result.retry_not_before:
        print(f"retry not before: {result.retry_not_before}")
    if result.status == kc.STOPPED:
        print("stop: investigate before resuming (see attempts in checkpoint.json).")
    code = _write_outputs(run, args, record=True)
    if code != EXIT_READY:
        return code
    if result.status == kc.COMPLETE:
        return EXIT_READY
    return EXIT_FAILED if result.status == kc.STOPPED else EXIT_INCOMPLETE


def _write_outputs(run: Any, args: argparse.Namespace, *, record: bool) -> int:
    from agrihungry_ml.collection import kamis_collector as kc
    from agrihungry_ml.collection import kamis_probe as kp
    from agrihungry_ml.preprocessing import kamis_quality as kq

    processed, reports = _output_dirs(args)
    try:
        checksums = kq.build_outputs(run, processed, reports)
        if record:
            kc.record_outputs(run, checksums)
    except kp.ProbeError as exc:
        print(f"outputs: {exc.code}", file=sys.stderr)
        return EXIT_FAILED
    print(f"processed: {processed}")
    print(f"reports: {reports}")
    for name, digest in checksums.items():
        print(f"  {name} sha256={digest}")
    return EXIT_READY


def run_freeze(args: argparse.Namespace) -> int:
    from agrihungry_ml.collection import kamis_probe as kp
    from agrihungry_ml.preprocessing import kamis_freeze as kf

    processed = args.processed_dir or DEFAULT_PROCESSED_ROOT / args.run_dir.name
    try:
        status, checksums = kf.freeze(args.run_dir, processed, args.out)
    except kp.ProbeError as exc:
        print(f"freeze: {exc.code}", file=sys.stderr)
        return EXIT_FAILED
    print(f"snapshot: {args.out} ({status})")
    for name, digest in checksums.items():
        print(f"  {name} sha256={digest}")
    return EXIT_READY


def run_report(args: argparse.Namespace) -> int:
    from agrihungry_ml.collection import kamis_collector as kc
    from agrihungry_ml.collection import kamis_probe as kp

    try:
        spec = kc.spec_from_run_dir(args.run_dir)
        run = kc.open_run(args.run_dir, spec, create=False, clock=kc.SystemClock())
    except kp.ProbeError as exc:
        print(f"error: {exc.code}", file=sys.stderr)
        return EXIT_FAILED
    if run is None:
        print("error: RUN_MANIFEST_MISSING", file=sys.stderr)
        return EXIT_FAILED
    print(_states(run.state_counts()))
    for note in run.notes:
        print(f"  note: {note}")
    return _write_outputs(run, args, record=False)
