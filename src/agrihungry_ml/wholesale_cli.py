"""``wholesale-collect`` subcommand: Garak settlements -> daily aggregates (SCRUM-125).

With only ``--data-dir`` (the daily run) it fills the days missing in the last ``--lookback-days``
up to yesterday (Asia/Seoul). ``--start`` / ``--end`` collect a past period with the same rules.
stdout is exactly one JSON line (dates, counts, status; never a price, key, URL or response
text); diagnostics go to stderr as fixed codes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

EXIT_OK = 0  # rows added, or already up to date
EXIT_MISSING = 1  # a request is needed and there is no service key
EXIT_USAGE = 2
EXIT_FAILED = 3  # the source failed / blocked / limit signal, or an unexpected error
EXIT_INCOMPLETE = 5  # request budget reached; run again to continue
EXIT_NOTHING_NEW = 10  # requests sent, only not-yet-published days came back

KST = timezone(timedelta(hours=9), "KST")
DEFAULT_MAPPING = Path("config/wholesale_items.json")
DEFAULT_LOOKBACK_DAYS = 14
DEFAULT_MAX_REQUESTS = 600


def add_parser(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "wholesale-collect",
        help="Collect Seoul-Garak wholesale daily aggregates (sends requests).",
        description=(
            "Fill the missing (item, day) rows of --data-dir/wholesale_daily.csv, newest first. "
            "Without --start/--end: the last --lookback-days up to yesterday (Asia/Seoul). "
            "Key: KMA_SERVICE_KEY from the environment, else .env.local or --env-file. "
            "Exit status: 0 updated or up to date, 1 missing key, "
            "2 usage error (including a missing --env-file), "
            "3 source failure/limit/unexpected error, "
            "5 request budget reached, 10 only unpublished days. "
            "See docs/scrum125-wholesale-spread-model.md."
        ),
    )
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--start", type=date.fromisoformat, help="YYYY-MM-DD")
    p.add_argument("--end", type=date.fromisoformat, help="YYYY-MM-DD (default: yesterday KST)")
    p.add_argument("--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS)
    p.add_argument(
        "--items",
        type=lambda v: [x.strip() for x in v.split(",") if x.strip()],
        help="Mapped item keys (default: every mapped item).",
    )
    p.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    p.add_argument("--env-file", type=Path)
    p.add_argument(
        "--max-requests",
        type=int,
        default=DEFAULT_MAX_REQUESTS,
        help=f"Request budget of this run, retries count (default {DEFAULT_MAX_REQUESTS}).",
    )
    p.add_argument(
        "--max-per-day",
        type=int,
        help="Cap of requests per calendar day, counted from calls.jsonl (default 5000).",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Requests in flight (1-4); they still start at least 0.5 s apart.",
    )


def _emit(code: int, status: str, base: dict[str, Any], **extra: Any) -> int:
    summary: dict[str, Any] = {
        "command": "wholesale-collect",
        "status": status,
        "reason": None,
        "start": None,
        "end": None,
        "items": None,
        "requests": 0,
        "rows_added": 0,
        "rows_from_stored_pages": 0,
        "unpublished": 0,
        "missing": None,
        "elapsed_seconds": None,
        "exit_code": code,
    }
    summary.update(base)
    summary.update(extra)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return code


def run(args: argparse.Namespace, *, today: date | None = None, fetch: Any = None) -> int:
    base: dict[str, Any] = {}
    try:
        return _run(args, base, today, fetch)
    except Exception as exc:  # noqa: BLE001 - never echo exception text (may hold secrets)
        name = f"UNEXPECTED_{type(exc).__name__}"
        print(f"wholesale-collect: {name}", file=sys.stderr)
        return _emit(EXIT_FAILED, "FAILED", base, reason=name)


def _run(args: argparse.Namespace, base: dict[str, Any], today: date | None, fetch: Any) -> int:
    from agrihungry_ml.collection import wholesale_daily as wd
    from agrihungry_ml.collection.kma_asos import KmaError, http_fetch, load_key

    started = time.perf_counter()
    today = today or datetime.now(KST).date()
    end = args.end or today - timedelta(days=1)
    start = args.start or end - timedelta(days=args.lookback_days - 1)
    base.update({"start": start.isoformat(), "end": end.isoformat()})

    def usage(code: str) -> int:
        print(f"error: {code}", file=sys.stderr)
        return _emit(EXIT_USAGE, "USAGE_ERROR", base, reason=code)

    if end >= today:
        return usage("PERIOD_END_NOT_IN_PAST")
    if start > end:
        return usage("START_AFTER_END")
    if args.max_requests < 1 or args.lookback_days < 1 or not 1 <= args.workers <= wd.MAX_WORKERS:
        return usage("INVALID_LIMIT")
    # As config.load_config: an explicit file must exist, whether or not a request is needed.
    if args.env_file is not None and not args.env_file.is_file():
        return usage("ENV_FILE_NOT_FOUND")
    try:
        mapping = wd.load_mapping(args.mapping)
    except wd.MappingError as exc:
        return usage(str(exc))
    if args.items:
        if not set(args.items) <= set(mapping):
            return usage("UNMAPPED_ITEM")
        mapping = {k: v for k, v in mapping.items() if k in args.items}
    base["items"] = len(mapping)
    key_problem: list[str] = []

    def key() -> str:
        try:
            return load_key(args.env_file)
        except KmaError as exc:  # its text names the variable, never a value
            key_problem.append(str(exc))
            raise

    report = wd.collect(
        args.data_dir,
        mapping,
        start,
        end,
        key=key,
        today=today,
        max_requests=args.max_requests,
        max_per_day=wd.MAX_PER_DAY if args.max_per_day is None else args.max_per_day,
        workers=args.workers,
        fetch=fetch or http_fetch,
    )
    fields = {
        "requests": report.requests,
        "rows_added": report.added,
        "rows_from_stored_pages": report.from_stored,
        "unpublished": report.unpublished,
        "missing": report.missing,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "reason": report.stopped,
    }
    if report.stopped:
        print(f"wholesale-collect: {report.stopped}", file=sys.stderr)
        if key_problem:
            print(f"error: {key_problem[0]}", file=sys.stderr)
        if report.stopped == "MISSING_CREDENTIALS":
            return _emit(EXIT_MISSING, "MISSING_CREDENTIALS", base, **fields)
        if report.budget:
            return _emit(EXIT_INCOMPLETE, "INCOMPLETE", base, **fields)
        return _emit(EXIT_FAILED, "STOPPED", base, **fields)
    if report.added:
        return _emit(EXIT_OK, "UPDATED", base, **fields)
    if report.unpublished:
        return _emit(EXIT_NOTHING_NEW, "NOTHING_NEW", base, **fields)
    return _emit(EXIT_OK, "UP_TO_DATE", base, **fields)
