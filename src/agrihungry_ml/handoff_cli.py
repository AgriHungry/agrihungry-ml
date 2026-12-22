"""``be-handoff``: write one BE local/test handoff package (SCRUM-71, offline)."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from agrihungry_ml.collect_cli import DEFAULT_CATALOG

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_INPUT = 3

DEFAULT_OUT_DIR = Path("artifacts/be-handoff")


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "be-handoff",
        help="Offline ML->BE handoff package for the BE local/test loader (not for service).",
        description=(
            "Write a frozen snapshot, forecast artifact, handoff.json and BE load configuration "
            "for local/test verification. Without --snapshot-dir the input is SYNTHETIC. No "
            "network, credentials or database. Rerunning with the same arguments is a verified "
            "no-op; existing files are never overwritten. Output holds prices: keep it "
            "git-ignored. Exit status: 0 done, 2 usage error, 3 input, batch or conflict error. "
            "See docs/scrum71-be-handoff.md."
        ),
    )
    p.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR, help=f"Default: {DEFAULT_OUT_DIR}."
    )
    p.add_argument(
        "--snapshot-dir",
        type=Path,
        help="Existing frozen snapshot, read only, and only if its local use is approved. "
        "Requires --base-date, --generated-at and --data-origin.",
    )
    p.add_argument("--base-date", type=date.fromisoformat, help="YYYY-MM-DD")
    p.add_argument("--lag", type=int, default=1, help="Availability lag in days (default: 1).")
    p.add_argument("--data-origin", choices=("synthetic", "kamis"), help="With --snapshot-dir.")
    p.add_argument("--generated-at", help="KST wall clock, YYYY-MM-DDTHH:MM:SS[.ffffff].")
    p.add_argument(
        "--attempt",
        type=int,
        default=1,
        help="Load attempt 1-99. Use the next number after a FAILED or abandoned batch key.",
    )
    p.add_argument("--batch-key", help="Explicit test batch key (default: derived).")
    p.add_argument("--model-version", help="Explicit test model version (default: derived).")
    p.add_argument(
        "--region-daily", action="store_true", help="Also write the region daily audit export."
    )
    p.add_argument(
        "--evaluation-id",
        help="Opt in to the v2 side output attempt-NN/forecast-v2/ (forecast-batch.json marker). "
        "Evidence reference label, 1-128 of [A-Za-z0-9._-] starting alphanumeric; no default. "
        "Without it the v1 package is written exactly as before.",
    )
    p.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_CATALOG,
        help=f"Catalog for the synthetic input (default: {DEFAULT_CATALOG}).",
    )


def _usage_error(args: argparse.Namespace) -> str | None:
    if args.lag < 1:
        return "LAG_MUST_BE_POSITIVE"
    if args.snapshot_dir is None:
        # The synthetic label and its fixed input period are not negotiable.
        if args.data_origin not in (None, "synthetic"):
            return "SYNTHETIC_INPUT_CANNOT_BE_DECLARED_KAMIS"
        return None
    if args.base_date is None or args.generated_at is None or args.data_origin is None:
        return "SNAPSHOT_DIR_REQUIRES_BASE_DATE_GENERATED_AT_DATA_ORIGIN"
    snapshot, out = args.snapshot_dir.resolve(), args.out_dir.resolve()
    if out == snapshot or snapshot in out.parents or out in snapshot.parents:
        return "OUT_DIR_OVERLAPS_SNAPSHOT"
    return None


def run(args: argparse.Namespace) -> int:
    from agrihungry_ml import handoff_synthetic as synthetic
    from agrihungry_ml.collection import kamis_probe as kp
    from agrihungry_ml.models import be_handoff as bh
    from agrihungry_ml.models import forecast_batch as fb
    from agrihungry_ml.models.backtest import SnapshotError
    from agrihungry_ml.preprocessing.region_daily import AggregationError

    problem = _usage_error(args)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return EXIT_USAGE
    try:
        if args.snapshot_dir is None:
            snapshot = synthetic.ensure_snapshot(args.out_dir / "synthetic-input", args.catalog)
            origin = "synthetic"
            generated = args.generated_at or synthetic.GENERATED_AT
        else:
            snapshot, origin, generated = args.snapshot_dir, args.data_origin, args.generated_at
        request = bh.Request(
            base_date=args.base_date or synthetic.BASE_DATE,
            lag=args.lag,
            data_origin=origin,
            generated_at=generated,
            generated_at_source="EXPLICIT_ARGUMENT"
            if args.generated_at
            else "FIXED_SYNTHETIC_TEST_VALUE",
            attempt=args.attempt,
            batch_key=args.batch_key,
            model_version=args.model_version,
            region_daily=args.region_daily,
            evaluation_id=args.evaluation_id,
        )
        package = bh.build_package(snapshot, args.out_dir, request)
    except (ValueError, OverflowError, OSError, kp.ProbeError, fb.SlotBusyError) as exc:
        # Project errors carry fixed codes; other exception text could quote input values.
        coded = (
            bh.HandoffError,
            SnapshotError,
            AggregationError,
            fb.LedgerError,
            fb.SlotBusyError,
            kp.ProbeError,
        )
        code = str(exc) if isinstance(exc, coded) else type(exc).__name__
        print(f"error: {code}", file=sys.stderr)
        return EXIT_INPUT

    p = package.handoff["predictions"]
    print(f"status: {package.handoff['status']} (data origin: {origin})")
    print(f"result: {'CREATED ' + str(len(package.created)) if package.created else 'UNCHANGED'}")
    print(f"package: {package.root.resolve()}")
    print(f"handoff: {(package.attempt_dir / bh.HANDOFF_FILE).resolve()}")
    print(f"be config: {(package.attempt_dir / bh.BE_CONFIG_FILE).resolve()}")
    print(f"batch_key: {p['batch_key']}")
    print(f"model_version: {p['model_version']}")
    print(f"generated_at (KST): {p['generated_at']}  points: {p['points']}")
    if package.forecast_batch is not None:
        marker = package.attempt_dir / bh.V2_DIR / bh.V2_MARKER_FILE
        print(f"forecast v2 manifest: {marker.resolve()}")
        print(f"evaluation_id: {package.forecast_batch['evaluation_id']}")
    return EXIT_OK
