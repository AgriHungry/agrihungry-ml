"""Command-line entry point: ``agrihungry-ml``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from agrihungry_ml import __version__
from agrihungry_ml.config import DEFAULT_ENV_FILE, EnvFileNotFoundError, load_config

EXIT_READY = 0
EXIT_MISSING = 1
EXIT_USAGE = 2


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
    return parser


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


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "check-config":
        return _check_config(args.env_file)
    parser.print_help(sys.stderr)
    return EXIT_USAGE
