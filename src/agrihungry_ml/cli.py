"""Command-line entry point: ``agrihungry-ml``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from agrihungry_ml import (
    __version__,
    collect_cli,
    daily_cli,
    experiment_cli,
    handoff_cli,
    service_cli,
    weather_cli,
    wholesale_cli,
)
from agrihungry_ml.config import DEFAULT_ENV_FILE, EnvFileNotFoundError, load_config
from agrihungry_ml.research import cli as research_cli

if TYPE_CHECKING:
    from agrihungry_ml.db_config import DbTarget

EXIT_READY = 0
EXIT_MISSING = 1
EXIT_USAGE = 2
EXIT_PROBE_FAILED = 3
EXIT_NO_DATA = 4
EXIT_UNSUPPORTED_TARGET = 3  # check-db-config: non-loopback host
EXIT_DB_CONNECT_FAILED = 5  # check-db-config --connect: connection or version query failed

DEFAULT_PROBE_DIR = Path("data/raw/kamis_probe")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agrihungry-ml",
        description="AgriHungry ML tooling (collection preparation stage).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    check = subparsers.add_parser(
        "check-config",
        help="Report whether required KAMIS variables are set (no network request).",
        description=(
            "Check that KAMIS_CERT_KEY and KAMIS_CERT_ID are set in the process "
            "environment or the env file. Only variable names are printed, never values. "
            "This does NOT contact KAMIS and does NOT verify that the credentials work. "
            "Exit status: 0 ready, 1 missing variables, 2 usage or env-file error."
        ),
    )
    check.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help=(
            f"Path to a dotenv file (default: {DEFAULT_ENV_FILE} in the current directory). "
            "Process environment variables take precedence over the file."
        ),
    )
    db_check = subparsers.add_parser(
        "check-db-config",
        help=(
            "Validate local MySQL settings for the ML writer (offline by default; "
            "--connect runs a read-only connectivity check)."
        ),
        description=(
            "Read ML_DB_HOST/ML_DB_PORT/ML_DB_NAME (defaults 127.0.0.1/3306/agrihungry, "
            "matching the BE compose.yaml) and ML_DB_USERNAME/ML_DB_PASSWORD from the process "
            "environment or the env file. Only variable names are printed for credentials. "
            "Without --connect no socket is opened. With --connect one connection is made to "
            "the loopback target, only SELECT VERSION() is run, and the connection is closed; "
            "no DDL, data change, migration or account statement is ever run. Only a loopback "
            "host (this machine) is accepted at the local development stage. Exit status: "
            "0 ready (offline) / connected (--connect), 1 missing variables, "
            "2 usage/env-file/invalid value, 3 non-loopback host, 5 connection check failed."
        ),
    )
    db_check.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help=f"Path to a dotenv file (default: {DEFAULT_ENV_FILE} in the current directory).",
    )
    db_check.add_argument(
        "--connect",
        action="store_true",
        help="Opt in: connect to the loopback MySQL and run only SELECT VERSION() (read-only).",
    )
    db_check.add_argument(
        "--timeout",
        type=int,
        default=None,
        metavar="SECONDS",
        help=(
            "Per-step network timeout for --connect (connect/read/write), "
            "1-30 seconds, default 5. Requires --connect."
        ),
    )
    probe = subparsers.add_parser(
        "kamis-probe",
        help="Plan (default) or send ONE KAMIS daily retail price request (--send).",
        description=(
            "Bounded source probe for KAMIS periodRetailProductList. All codes are required "
            "and must come from the official KAMIS code table (see "
            "docs/kamis-source-contract.md). Without --send nothing is sent: only the "
            "non-secret request plan is printed. With --send exactly one HTTPS request is "
            "made and a sanitized response plus manifest are written to --out-dir. "
            "Exit status: 0 source 000 with the expected row shape, 4 source 001 (no data), "
            "3 any other outcome (including 200/900, a malformed 000 body, HTTP/TLS/network "
            "errors, unknown shape), 1 missing "
            "credentials, 2 usage error."
        ),
    )
    probe.add_argument("--country", required=True, help="p_countrycode, e.g. 3211")
    probe.add_argument("--category", required=True, help="p_itemcategorycode, e.g. 200")
    probe.add_argument("--item", required=True, help="p_itemcode, e.g. 211")
    probe.add_argument("--kind", required=True, help="p_kindcode, e.g. 03")
    probe.add_argument("--rank", required=True, help="p_productrankcode, e.g. 04")
    probe.add_argument("--start", required=True, type=date.fromisoformat, help="YYYY-MM-DD")
    probe.add_argument("--end", required=True, type=date.fromisoformat, help="YYYY-MM-DD")
    probe.add_argument(
        "--convert-kg",
        action="store_true",
        help="Send p_convert_kg_yn=Y (default N: original survey unit).",
    )
    probe.add_argument("--env-file", type=Path, default=None, help="Dotenv file with credentials.")
    probe.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_PROBE_DIR,
        help=f"Directory for sanitized artifacts (default: {DEFAULT_PROBE_DIR}, git-ignored).",
    )
    probe.add_argument(
        "--send", action="store_true", help="Actually send the request (default: plan only)."
    )
    collect_cli.add_parsers(subparsers)
    daily_cli.add_parser(subparsers)
    experiment_cli.add_parser(subparsers)
    research_cli.add_parser(subparsers)
    handoff_cli.add_parser(subparsers)
    service_cli.add_parser(subparsers)
    weather_cli.add_parser(subparsers)
    wholesale_cli.add_parser(subparsers)
    return parser


def _kamis_probe(args: argparse.Namespace) -> int:
    # Imported lazily so help/check-config never load network code paths.
    from agrihungry_ml.collection import kamis_probe as kp

    try:
        query = kp.RetailQuery(
            country_code=args.country,
            item_category_code=args.category,
            item_code=args.item,
            kind_code=args.kind,
            product_rank_code=args.rank,
            start_day=args.start,
            end_day=args.end,
            convert_kg=args.convert_kg,
        )
    except kp.ProbeError as exc:
        print(f"error: {exc.code}", file=sys.stderr)
        return EXIT_USAGE

    print(f"endpoint: {kp.KAMIS_SCHEME}://{kp.KAMIS_HOST}{kp.KAMIS_PATH}")
    for k, v in query.params().items():
        print(f"  {k}={v}")
    for k in kp.CREDENTIAL_PARAMS:
        print(f"  {k}={kp.REDACTED}")
    if not args.send:
        print("dry run: no request sent (add --send to send exactly one request).")
        return EXIT_READY

    try:
        status = load_config(args.env_file)
    except EnvFileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if not status.ready:
        print("error: missing " + ", ".join(status.missing), file=sys.stderr)
        return EXIT_MISSING

    try:
        outcome = kp.run_probe(query, status.credentials(), args.out_dir)
    except kp.ProbeError as exc:
        print(f"probe: {exc.code}", file=sys.stderr)
        return EXIT_PROBE_FAILED
    except Exception as exc:  # noqa: BLE001 - never echo exception text (may hold secrets)
        print(f"probe: UNEXPECTED_{type(exc).__name__}", file=sys.stderr)
        return EXIT_PROBE_FAILED

    print(f"outcome: {outcome.status}")
    if outcome.artifact:
        print(f"artifact: {outcome.artifact}")
    if outcome.manifest:
        print(f"manifest: {outcome.manifest}")
    s = outcome.summary
    if s:
        print(f"rows: {s['row_count']} (missing/dash price: {s['missing_or_dash_price_rows']})")
        for market, m in s["markets"].items():
            span = f"{m['first']}..{m['last']}"
            print(f"  {market}: rows={m['rows']} dates={m['distinct_dates']} {span}")
        if s["non_date_rows"]:
            print(f"  non-date rows: {len(s['non_date_rows'])}")
    if outcome.stop:
        print("stop: do not send further requests until this outcome is investigated.")
    # Decide on the validated status, not the raw code: a malformed 000 body is a failure.
    if outcome.status == "SOURCE_000":
        return EXIT_READY
    if outcome.status == "SOURCE_001":
        return EXIT_NO_DATA
    return EXIT_PROBE_FAILED


def _check_config(env_file: Path | None) -> int:
    try:
        status = load_config(env_file)
    except EnvFileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    file_note = "found" if status.env_file_found else "not found (using process environment only)"
    print(f"env file: {status.env_file} [{file_note}]")
    for name in status.present:
        print(f"  {name}: set")
    for name in status.missing:
        print(f"  {name}: missing")
    print("note: presence check only; no KAMIS API request was made, credentials not verified.")

    if status.ready:
        print("status: ready")
        return EXIT_READY
    print("status: missing " + ", ".join(status.missing))
    return EXIT_MISSING


def _check_db_config(
    env_file: Path | None, connect: bool = False, timeout: int | None = None
) -> int:
    from agrihungry_ml.db_config import DbConfigError, load_db_config

    if timeout is not None and not connect:
        print("error: --timeout requires --connect", file=sys.stderr)
        return EXIT_USAGE

    try:
        status = load_db_config(env_file)
    except EnvFileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    file_note = "found" if status.env_file_found else "not found (using process environment only)"
    print(f"env file: {status.env_file} [{file_note}]")
    for name in status.present:
        print(f"  {name}: set")
    for name in status.defaulted:
        print(f"  {name}: default")
    for name in status.missing:
        print(f"  {name}: missing")
    if not connect:
        print(
            "note: settings check only; no database connection was attempted, no DDL or "
            "migration is run by this tool (schema is owned by BE Flyway)."
        )
    if not status.ready:
        print("status: missing " + ", ".join(status.missing))
        return EXIT_MISSING
    try:
        target = status.target()
    except DbConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if not target.loopback:
        # The host value is not echoed: only local (this machine) targets are in scope now.
        print(
            "status: unsupported target: ML_DB_HOST is not a loopback address. "
            "Local development uses the MySQL on this machine only.",
            file=sys.stderr,
        )
        return EXIT_UNSUPPORTED_TARGET
    print(f"target: {target.host}:{target.port}/{target.database} (loopback: this machine only)")
    if not connect:
        print("status: ready")
        return EXIT_READY
    return _connect_db(target, timeout)


def _connect_db(target: DbTarget, timeout: int | None) -> int:
    # Imported lazily so the default offline check never loads the driver.
    from agrihungry_ml import db_connect

    seconds = db_connect.DEFAULT_TIMEOUT_SECONDS if timeout is None else timeout
    try:
        db_connect.validate_timeout(seconds)
    except db_connect.TimeoutOutOfRangeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print(
        f"note: read-only connectivity check; only {db_connect.VERSION_QUERY} is run, "
        "no DDL, data change, migration or account statement; no table is read, so this "
        "does not show whether any schema exists."
    )
    result = db_connect.check_connection(target, seconds)
    print(f"connection: {result.code} ({result.elapsed_ms} ms, timeout {seconds}s per step)")
    if not result.ok:
        print(f"status: connection failed: {result.code}", file=sys.stderr)
        return EXIT_DB_CONNECT_FAILED
    print(f"server version: {result.server_version}")
    print("status: connected")
    return EXIT_READY


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "check-config":
        return _check_config(args.env_file)
    if args.command == "check-db-config":
        return _check_db_config(args.env_file, args.connect, args.timeout)
    if args.command == "kamis-probe":
        return _kamis_probe(args)
    if args.command == "kamis-collect":
        return collect_cli.run_collect(args)
    if args.command == "kamis-daily":
        return daily_cli.run_daily(args)
    if args.command == "kamis-report":
        return collect_cli.run_report(args)
    if args.command == "kamis-freeze-market":
        return collect_cli.run_freeze(args)
    if args.command == "baseline-compare":
        return experiment_cli.run(args)
    if args.command == "forecast-artifact":
        return experiment_cli.run_artifact(args)
    if args.command == "forecast-year-artifact":
        return experiment_cli.run_year_artifact(args)
    if args.command == "forecast-year-candidate":
        return experiment_cli.run_year_candidate(args)
    if args.command == "forecast-batch":
        return experiment_cli.run_batch(args)
    if args.command == "model-search":
        return research_cli.run(args)
    if args.command == "boosting-compare":
        return experiment_cli.run_boosting(args)
    if args.command == "long-horizon-compare":
        return experiment_cli.run_long_horizon(args)
    if args.command == "weather-collect":
        return weather_cli.run(args)
    if args.command == "wholesale-collect":
        return wholesale_cli.run(args)
    if args.command == "service-forecast":
        return service_cli.run(args)
    if args.command == "be-handoff":
        return handoff_cli.run(args)
    parser.print_help(sys.stderr)
    return EXIT_USAGE
