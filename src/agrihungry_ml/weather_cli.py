"""``weather-collect``: fetch KMA ASOS daily observations for the SCRUM-115 weather experiment.

The only command of this package that talks to the KMA service. Needs ``KMA_SERVICE_KEY``
(environment, ``.env.local`` or ``--env-file``); the key is never printed or stored.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_FAILED = 3

DEFAULT_STATIONS = Path("config/kma_asos_stations.json")
DEFAULT_RUN_DIR = Path("data/raw/kma_asos/s115_weather_v1")
DEFAULT_OUT_DIR = Path("data/processed/weather")
DEFAULT_START = date(2019, 9, 1)
DEFAULT_END = date(2026, 11, 29)


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "weather-collect",
        help="Fetch KMA ASOS daily weather for the stations of the SCRUM-115 experiment.",
        description=(
            "Request daily ASOS observations (mean/min/max temperature, precipitation) for every "
            "station of the stations config, 1000 rows per request, at least 1 s apart, one retry "
            "per failed request and a hard cap on requests per run directory (retries included). "
            "Raw pages and the merged asos_daily.csv go to git-ignored data/. Already stored "
            "pages are not requested again. Exit status: 0 done, 2 usage error (no key, bad "
            "arguments), 3 incomplete or failed (request cap reached, request failed)."
        ),
    )
    p.add_argument("--stations", type=Path, default=DEFAULT_STATIONS)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START)
    p.add_argument("--end", type=date.fromisoformat, default=DEFAULT_END)
    p.add_argument("--max-requests", type=int, default=200)
    p.add_argument(
        "--min-interval", type=float, default=1.0, help="Seconds between requests (>=1)."
    )
    p.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Env file with KMA_SERVICE_KEY (default: .env.local; not printed). "
        "The environment variable takes precedence.",
    )


def run(args: argparse.Namespace) -> int:
    from agrihungry_ml.collection import kma_asos as ka
    from agrihungry_ml.config import EnvFileNotFoundError

    try:
        key = ka.load_key(args.env_file)
    except (ka.KmaError, EnvFileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    config = json.loads(args.stations.read_text(encoding="utf-8"))
    expected: dict[str, str] = config["stations"]
    if args.start > args.end or args.max_requests < 1:
        print("error: bad --start/--end/--max-requests", file=sys.stderr)
        return EXIT_USAGE
    try:
        report = ka.collect(
            args.run_dir,
            key,
            sorted(expected),
            args.start,
            args.end,
            max_requests=args.max_requests,
            min_interval_s=args.min_interval,
            rows_per_page=ka.MAX_ROWS,
        )
    except ka.KmaError as exc:
        print(f"error: {ka.redact(str(exc), key)}", file=sys.stderr)
        print(f"requests so far (run total): {ka.count_calls(args.run_dir)}", file=sys.stderr)
        return EXIT_FAILED
    print(
        f"requests this invocation: {report.requests}; run total: {report.requests_total} "
        f"(cap {args.max_requests}); pages already stored: {report.skipped_pages}"
    )
    if report.stopped:
        print(f"stopped: {report.stopped}", file=sys.stderr)
        return EXIT_FAILED
    summary = ka.build_daily_csv(args.run_dir, args.out_dir / ka.DAILY_CSV, sorted(expected))
    print(f"asos_daily.csv rows: {summary['rows']}")
    bad = {
        s: n
        for s, n in summary["station_names"].items()
        if n != [expected[s]]  # name reported by the API must equal the configured one
    }
    missing = sorted(set(expected) - set(summary["station_names"]))
    print(f"station name mismatches: {bad or 'none'}; stations without rows: {missing or 'none'}")
    return EXIT_OK
