"""``kamis-daily`` subcommand: one unattended "collect -> freeze" run (SCRUM-80).

Reuses the existing collector, normalizer and freeze functions in-process (no subprocess).
Collection logic, retries, pacing and the freeze rules are not changed here.

stdout is exactly one JSON line (dates, counts, status, paths; never a price value, a
credential or an exception text). Diagnostics go to stderr as fixed codes.

"Yesterday" and "today" are computed on the Asia/Seoul calendar from the clock's absolute
instant, and ``today`` is passed to ``make_spec`` explicitly, so the host time zone (UTC on
the production server) does not decide which days are closed. KST is a fixed UTC+9 offset
(Korea has no DST), so no time zone database is needed.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, date, timedelta, timezone
from pathlib import Path
from typing import Any

from agrihungry_ml.config import EnvFileNotFoundError, load_config

EXIT_READY = 0  # snapshot created, at least one market row
EXIT_MISSING = 1  # credentials missing (no request was sent)
EXIT_USAGE = 2
EXIT_FAILED = 3  # collection stopped / invalid evidence / freeze failed
EXIT_INCOMPLETE = 5  # request budget reached or retry deferred
EXIT_NOTHING_TO_LOAD = 10  # nothing to load: no market rows, or no day left to collect

KST = timezone(timedelta(hours=9), "KST")
DEFAULT_CATALOG = Path("config/kamis_sample_catalog.json")
DEFAULT_ITEMS = ("onion", "apple")
DEFAULT_MAX_REQUESTS = 60  # 10 queries x up to 3 attempts = 30, with headroom


def add_parser(subparsers: Any) -> None:
    from agrihungry_ml.collect_cli import _csv_list

    daily = subparsers.add_parser(
        "kamis-daily",
        help="One run: collect closed days from KAMIS (sends requests), then freeze a snapshot.",
        description=(
            "Collect the KAMIS retail sample for --start..--end (default: yesterday in "
            "Asia/Seoul) into a NEW run directory under --out-root, and when the collection "
            "is complete freeze the MARKET snapshot the BE reads. This command ALWAYS sends "
            "requests. Resuming an incomplete run is not part of it: the next day's run "
            "collects again. stdout is one JSON line without price values. Exit status: "
            "0 snapshot created (market rows >= 1), 10 nothing to load (collection complete "
            "with 0 market rows, or --start after --end so no request is made), 5 incomplete, "
            "3 stopped/failed, 1 missing credentials, 2 usage error or run directory exists."
        ),
    )
    daily.add_argument(
        "--start", type=date.fromisoformat, help="YYYY-MM-DD (default: yesterday KST)"
    )
    daily.add_argument("--end", type=date.fromisoformat, help="YYYY-MM-DD (default: yesterday KST)")
    daily.add_argument(
        "--out-root",
        required=True,
        type=Path,
        help="Parent folder for runs/, processed/, reports/ and frozen/ (new names per run).",
    )
    daily.add_argument(
        "--items",
        type=_csv_list,
        default=list(DEFAULT_ITEMS),
        help=f"Catalog item keys (default: {','.join(DEFAULT_ITEMS)}).",
    )
    daily.add_argument(
        "--max-requests",
        type=int,
        default=DEFAULT_MAX_REQUESTS,
        help=f"Request budget of this run, retries count (default: {DEFAULT_MAX_REQUESTS}).",
    )
    daily.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_CATALOG,
        help=f"Sample catalog JSON (default: {DEFAULT_CATALOG}, relative to the working dir).",
    )


def _emit(code: int, status: str, base: dict[str, Any], **extra: Any) -> int:
    summary: dict[str, Any] = {
        "command": "kamis-daily",
        "status": status,
        "start": None,
        "end": None,
        "queries": None,
        "complete": False,
        "run_id": None,
        "snapshot": None,
        "market_rows": None,
        "exit_code": code,
    }
    summary.update(base)
    summary.update(extra)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return code


def run_daily(args: argparse.Namespace, *, clock: Any = None, fetch: Any = None) -> int:
    # Imported lazily so help/check-config never load network code paths.
    from agrihungry_ml.collection import kamis_collector as kc
    from agrihungry_ml.collection import kamis_probe as kp
    from agrihungry_ml.preprocessing import kamis_freeze as kf
    from agrihungry_ml.preprocessing import kamis_quality as kq

    clock = clock or kc.SystemClock()
    now = clock.now()
    today = now.astimezone(KST).date()
    yesterday = today - timedelta(days=1)
    start = args.start or yesterday
    end = args.end or yesterday
    base: dict[str, Any] = {"start": start.isoformat(), "end": end.isoformat()}

    # Closed days only; validated before anything else so a bad end is a usage error.
    if end >= today:
        print("error: PERIOD_END_NOT_IN_PAST", file=sys.stderr)
        return _emit(EXIT_USAGE, "USAGE_ERROR", base)
    if start > end:
        # Already up to date: the caller asked for days after the last closed day.
        print("note: START_AFTER_END, nothing to collect, no request sent", file=sys.stderr)
        return _emit(
            EXIT_NOTHING_TO_LOAD,
            "NOTHING_TO_COLLECT",
            base,
            reason="START_AFTER_END",
            complete=True,
            queries=0,
        )

    run_id = f"daily_{start:%Y%m%d}_{end:%Y%m%d}_{now.astimezone(UTC):%Y%m%dT%H%M%SZ}"
    root = args.out_root
    run_dir, processed, reports, frozen = (
        root / name / run_id for name in ("runs", "processed", "reports", "frozen")
    )
    base["run_id"] = run_id
    if any(p.exists() for p in (run_dir, processed, reports, frozen)):
        print("error: RUN_ALREADY_EXISTS", file=sys.stderr)
        return _emit(EXIT_USAGE, "USAGE_ERROR", base, reason="RUN_ALREADY_EXISTS")

    try:
        settings = kc.CollectSettings(max_requests=args.max_requests)
        spec = kc.make_spec(args.catalog, start, end, None, args.items, today=today)
        plan = spec.plan()
    except kp.ProbeError as exc:
        print(f"error: {exc.code}", file=sys.stderr)
        return _emit(EXIT_USAGE, "USAGE_ERROR", base, reason=exc.code)
    base["queries"] = len(plan)

    try:
        status = load_config(None)
    except EnvFileNotFoundError:  # unreachable for the default path; kept for symmetry
        print("error: ENV_FILE_NOT_FOUND", file=sys.stderr)
        return _emit(EXIT_USAGE, "USAGE_ERROR", base)
    if not status.ready:
        print("error: missing " + ", ".join(status.missing), file=sys.stderr)
        return _emit(EXIT_MISSING, "MISSING_CREDENTIALS", base)
    creds = status.credentials()

    try:
        run = kc.open_run(
            run_dir, spec, create=True, clock=clock, secrets=(creds.cert_key, creds.cert_id)
        )
        assert run is not None  # noqa: S101 - create=True always returns a run
        result = kc.collect(run, creds, settings, clock=clock, fetch=fetch)
        base["collect_status"] = result.status
        if result.reason:
            base["reason"] = result.reason
        if result.status != kc.COMPLETE:
            print(f"collect: {result.status}", file=sys.stderr)
            code = EXIT_FAILED if result.status == kc.STOPPED else EXIT_INCOMPLETE
            return _emit(code, "STOPPED" if code == EXIT_FAILED else "INCOMPLETE", base)
        checksums = kq.build_outputs(run, processed, reports)
        kc.record_outputs(run, checksums)
        kf.freeze(run_dir, processed, frozen)
        manifest = json.loads((frozen / kf.MANIFEST_FILE).read_text(encoding="utf-8"))
        market_rows = int(manifest["counts"]["market_rows"])
    except kp.ProbeError as exc:
        print(f"daily: {exc.code}", file=sys.stderr)
        return _emit(EXIT_FAILED, "FAILED", base, reason=exc.code)
    except Exception as exc:  # noqa: BLE001 - never echo exception text (may hold secrets)
        print(f"daily: UNEXPECTED_{type(exc).__name__}", file=sys.stderr)
        return _emit(EXIT_FAILED, "FAILED", base, reason=f"UNEXPECTED_{type(exc).__name__}")

    fields = {**base, "complete": True, "snapshot": str(frozen), "market_rows": market_rows}
    if market_rows == 0:
        return _emit(EXIT_NOTHING_TO_LOAD, "NO_MARKET_ROWS", fields)
    return _emit(EXIT_READY, "SNAPSHOT_CREATED", fields)
