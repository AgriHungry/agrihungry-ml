"""Offline commands on a frozen MARKET snapshot: ``baseline-compare``, ``long-horizon-compare``,
``boosting-compare``,
``forecast-artifact``, ``forecast-year-artifact``, ``forecast-year-candidate`` and
``forecast-batch``.

Reads only local files (no network, no credentials, no database) and writes aggregate
results to ``--out-dir`` (git-ignored ``reports/`` by default). The snapshot is never
modified; its checksums are verified against its manifest before and after the run.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_INPUT = 3
EXIT_NO_PREDICTIONS = 4  # forecast-batch: completed, but no series had a prediction
EXIT_SLOT_BUSY = 5  # forecast-batch: another attempt holds the slot
EXIT_DEPENDENCY = 6  # boosting-compare: optional dependency group 'experiment' not installed

DEFAULT_OUT_DIR = Path("reports/baseline_comparison")
DEFAULT_ARTIFACT_DIR = Path("reports/forecast_artifact")
DEFAULT_LEDGER_DIR = Path("reports/forecast_batch")
DEFAULT_YEAR_ARTIFACT_DIR = Path("reports/forecast_year_artifact")
DEFAULT_LONG_HORIZON_DIR = Path("reports/long_horizon")
DEFAULT_YEAR_CANDIDATE_DIR = Path("reports/forecast_year_candidate")
DEFAULT_BOOSTING_DIR = Path("reports/boosting_compare")
DEFAULT_WEATHER_CSV = Path("data/processed/weather/asos_daily.csv")
DEFAULT_WEATHER_STATIONS = Path("config/kma_asos_stations.json")


def _add_artifact_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "forecast-artifact",
        help="Offline baseDate/targetDate forecast file from a frozen snapshot (not for service).",
        description=(
            "Apply the persistence baseline under the provisional SCRUM-44 policy to a frozen "
            "MARKET snapshot and write forecast_artifact.{json,md} for one base date, validated "
            "horizons only. Offline and not loadable as a service batch: modelVersion is null. "
            "Exit status: 0 done, 2 usage error, 3 snapshot missing/checksum mismatch/invariant "
            "violation."
        ),
    )
    p.add_argument("--snapshot-dir", type=Path, required=True, help="Frozen snapshot directory.")
    p.add_argument("--base-date", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    p.add_argument(
        "--lag",
        type=int,
        default=1,
        help="Availability lag in days; cutoff = base date - lag (default: 1, provisional).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help=f"Output directory (default: {DEFAULT_ARTIFACT_DIR}).",
    )


def _add_batch_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "forecast-batch",
        help="Run forecast-artifact once per base date with a local run record (not for service).",
        description=(
            "Run the offline forecast artifact for one (base date, lag) slot and keep an "
            "append-only local record: a rerun with identical input and code is a verified "
            "no-op, failures are recorded, and an unfinished attempt blocks the slot. No "
            "network, no database, not a service batch. Exit status: 0 completed (or already "
            "completed), 2 usage error, 3 attempt failed or ledger inconsistent, 4 completed "
            "without any prediction, 5 slot held by an unfinished attempt."
        ),
    )
    p.add_argument("--snapshot-dir", type=Path, required=True, help="Frozen snapshot directory.")
    p.add_argument("--base-date", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    p.add_argument(
        "--lag",
        type=int,
        default=1,
        help="Availability lag in days; cutoff = base date - lag (default: 1, provisional).",
    )
    p.add_argument(
        "--ledger-dir",
        type=Path,
        default=DEFAULT_LEDGER_DIR,
        help=f"Local run record directory (default: {DEFAULT_LEDGER_DIR}, git-ignored).",
    )
    p.add_argument(
        "--close-open-attempt",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Record unfinished attempt N as failed, then run. Use only after confirming that "
            "its process is no longer running."
        ),
    )


def _add_long_horizon_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "long-horizon-compare",
        help="Offline weekly h=7..364 and h=365 post-hoc check of persistence vs seasonal naive.",
        description=(
            "Score persistence and seasonal naive on the latest-year test targets of a frozen "
            "MARKET snapshot at weekly horizons 7..364 and 365 (origin = target - h, history "
            "capped to the 3-year window, observations <= cutoff only) and write "
            "long_horizon.{json,md}. Offline evaluation only: no forecast, no service output. "
            "Exit status: 0 done, 2 usage error, 3 snapshot missing/checksum mismatch, unsafe "
            "manifest snapshot_id (nothing written), or a lag whose leakage check is not ok "
            "(including zero tasks; outputs are still written for inspection)."
        ),
    )
    p.add_argument("--snapshot-dir", type=Path, required=True, help="Frozen snapshot directory.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_LONG_HORIZON_DIR,
        help=f"Output directory (default: {DEFAULT_LONG_HORIZON_DIR}).",
    )
    p.add_argument(
        "--lags",
        default=None,
        help="Comma-separated availability lags in days; first is primary (default 1,3).",
    )


def _add_boosting_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "boosting-compare",
        help="Offline LightGBM candidate vs persistence on a frozen snapshot (SCRUM-115).",
        description=(
            "Tune a gradient-boosting forecaster of log(actual / last) on the tuning window, "
            "refit it on train + tune, score the test window once next to persistence and the "
            "baselines on the same common rows, and write boosting_compare.{json,md} plus "
            "boosting_compare_run.json (elapsed time, peak memory). Offline experiment only: "
            "no forecast artifact, no service output, no network. Needs the optional "
            "dependency group: uv sync --locked --group experiment. Exit status: 0 done, "
            "2 usage error, 3 snapshot missing/checksum mismatch/leakage check not ok, "
            "6 optional dependency missing (nothing is run)."
        ),
    )
    p.add_argument("--snapshot-dir", type=Path, required=True, help="Frozen snapshot directory.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_BOOSTING_DIR,
        help=f"Output directory (default: {DEFAULT_BOOSTING_DIR}).",
    )
    p.add_argument("--train-end", type=date.fromisoformat, default=None, help="YYYY-MM-DD")
    p.add_argument("--tune-end", type=date.fromisoformat, default=None, help="YYYY-MM-DD")
    p.add_argument("--test-end", type=date.fromisoformat, default=None, help="YYYY-MM-DD")
    p.add_argument("--horizons", default=None, help="Comma-separated horizons (default 1,7,14,28).")
    p.add_argument(
        "--lags",
        default=None,
        help="Comma-separated availability lags in days; first is primary (default 1,3).",
    )
    p.add_argument("--seed", type=int, default=None, help="Model seed (default 115).")
    p.add_argument(
        "--tune-only",
        action="store_true",
        help="Stop after the tuning window: the test window is not scored or written.",
    )
    p.add_argument(
        "--with-weather",
        action="store_true",
        help=(
            "Also tune and score a model with past-weather features (KMA ASOS, from "
            "weather-collect) next to the price-only model. If the weather file is missing the "
            "reason is printed and the price-only experiment runs instead."
        ),
    )
    p.add_argument(
        "--weather-csv",
        type=Path,
        default=DEFAULT_WEATHER_CSV,
        help=f"Merged ASOS daily file (default: {DEFAULT_WEATHER_CSV}).",
    )
    p.add_argument(
        "--weather-stations",
        type=Path,
        default=DEFAULT_WEATHER_STATIONS,
        help=f"Region/origin to station mapping (default: {DEFAULT_WEATHER_STATIONS}).",
    )


def _add_year_artifact_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "forecast-year-artifact",
        help="Offline 52-week frame for one base date; unvalidated weeks stay null.",
        description=(
            "Write forecast_year_artifact.{json,md} listing 52 weekly target dates after one "
            "base date for every series of a frozen MARKET snapshot. Values exist only at the "
            "weekly horizons accepted by the provisional SCRUM-44 policy (7, 14, 28); every "
            "other slot and every interval bound is null. NOT a validated one-year forecast and "
            "not loadable as a service batch. Exit status: 0 done (also with no value at all), "
            "2 usage error, 3 snapshot missing/checksum mismatch/invariant violation/unsafe "
            "manifest snapshot_id."
        ),
    )
    p.add_argument("--snapshot-dir", type=Path, required=True, help="Frozen snapshot directory.")
    p.add_argument("--base-date", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    p.add_argument(
        "--lag",
        type=int,
        default=1,
        help="Availability lag in days; cutoff = base date - lag (default: 1, provisional).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_YEAR_ARTIFACT_DIR,
        help=f"Output directory (default: {DEFAULT_YEAR_ARTIFACT_DIR}).",
    )


def _add_year_candidate_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "forecast-year-candidate",
        help="Offline 52-week candidate for one base date, checked in time order (not accepted).",
        description=(
            "Write year_candidate.{json,md}: candidate values for 52 weekly target dates after "
            "one base date, chosen per item unit and horizon band between persistence and "
            "seasonal naive on data up to one year before the information cutoff, and scored on "
            "the year after it. Nothing after base date - lag is read. NOT accepted, validated "
            "or loadable as a service batch: modelVersion and interval bounds are null. Exit "
            "status: 0 done, 2 usage error, 3 snapshot missing/checksum mismatch/invariant "
            "violation/unsafe manifest snapshot_id (nothing written), or the leakage check is "
            "not ok, including nothing to select or score (outputs are still written)."
        ),
    )
    p.add_argument("--snapshot-dir", type=Path, required=True, help="Frozen snapshot directory.")
    p.add_argument("--base-date", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    p.add_argument(
        "--lag",
        type=int,
        default=1,
        help="Availability lag in days; cutoff = base date - lag (default: 1, provisional).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_YEAR_CANDIDATE_DIR,
        help=f"Output directory (default: {DEFAULT_YEAR_CANDIDATE_DIR}).",
    )


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    _add_artifact_parser(subparsers)
    _add_year_artifact_parser(subparsers)
    _add_year_candidate_parser(subparsers)
    _add_batch_parser(subparsers)
    _add_long_horizon_parser(subparsers)
    _add_boosting_parser(subparsers)
    p = subparsers.add_parser(
        "baseline-compare",
        help="Offline baseline forecast comparison on a frozen MARKET snapshot (opt-in).",
        description=(
            "Aggregate the frozen MARKET snapshot with the provisional region median rule and "
            "run a chronological rolling-origin backtest of baseline models. Local files only: "
            "no network, no credentials, no database. The snapshot is read-only and verified "
            "against its manifest checksums before and after the run. Exit status: 0 done, "
            "2 usage error, 3 snapshot missing/checksum mismatch/invariant violation."
        ),
    )
    p.add_argument("--snapshot-dir", type=Path, required=True, help="Frozen snapshot directory.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for aggregate results (default: {DEFAULT_OUT_DIR}).",
    )
    p.add_argument(
        "--candidate",
        action="store_true",
        help="Also fit and score the SCRUM-69 ridge candidate; writes model_selection.*",
    )
    p.add_argument("--train-end", type=date.fromisoformat, default=None, help="YYYY-MM-DD")
    p.add_argument("--test-end", type=date.fromisoformat, default=None, help="YYYY-MM-DD")
    p.add_argument(
        "--horizons", default=None, help="Comma-separated horizons in days (default 1,7,14,28)."
    )
    p.add_argument(
        "--lags",
        default=None,
        help="Comma-separated availability lags in days; first is primary (default 1,3).",
    )


def _ints(text: str) -> tuple[int, ...]:
    values = tuple(int(x) for x in text.split(",") if x.strip())
    if not values or any(v < 1 for v in values) or len(set(values)) != len(values):
        raise ValueError("expected distinct positive integers")
    return values


def _outside_snapshot(snapshot: Path, out_dir: Path, option: str = "--out-dir") -> bool:
    if out_dir == snapshot or snapshot in out_dir.parents:
        print(f"error: {option} must not be inside the snapshot directory", file=sys.stderr)
        return False
    return True


_SAFE_SNAPSHOT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def _snapshot_output_dir(out_dir: Path, snapshot: Path, snapshot_id: object) -> Path | None:
    """``out_dir / snapshot_id`` if it is a direct child of ``out_dir`` and outside the snapshot.

    The manifest's ``snapshot_id`` is not checked by the snapshot loader, so it must not be
    trusted as a path component: separators, ``..``, drive or reserved names, and names that
    the OS would rewrite (for example trailing dots on Windows) are rejected.
    """
    if not isinstance(snapshot_id, str) or not _SAFE_SNAPSHOT_ID.fullmatch(snapshot_id):
        return None
    if snapshot_id.endswith(".") or snapshot_id.split(".")[0].upper() in _RESERVED_NAMES:
        return None
    target = (out_dir / snapshot_id).resolve()
    if target.parent != out_dir or target.name != snapshot_id:
        return None
    if target == snapshot or snapshot in target.parents or target in snapshot.parents:
        return None
    return target


def run_artifact(args: argparse.Namespace) -> int:
    # Imported lazily so other commands never load the experiment code.
    from agrihungry_ml.models import backtest as bt
    from agrihungry_ml.models import forecast_artifact as fa
    from agrihungry_ml.preprocessing.region_daily import AggregationError

    snapshot = args.snapshot_dir.resolve()
    out_dir = args.out_dir.resolve()
    if not _outside_snapshot(snapshot, out_dir):
        return EXIT_USAGE
    try:
        result = fa.build_artifact(snapshot, base_date=args.base_date, lag=args.lag)
    except (bt.SnapshotError, AggregationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT
    except (ValueError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    run_name = f"base-{result['base_date']}-lag{args.lag}"
    target = out_dir / result["input"]["snapshot_id"] / run_name
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "forecast_artifact.json"
    md_path = target / "forecast_artifact.md"
    json_path.write_text(bt.dump_json(result), encoding="utf-8", newline="\n")
    md_path.write_text(fa.render_markdown(result), encoding="utf-8", newline="\n")
    s = result["summary"]
    print(
        f"status: {result['status']} baseDate={result['base_date']} "
        f"cutoff={result['information_cutoff']} modelVersion=null"
    )
    print(
        f"series={s['series']} with_predictions={s['series_with_predictions']} "
        f"points={s['prediction_points']} no_result={s['no_result_reasons']}"
    )
    print(
        f"input last source date={result['input']['last_source_date']} "
        f"(cutoff is {result['input']['cutoff_days_after_last_source_date']} day(s) after)"
    )
    print(f"json: {json_path}")
    print(f"markdown: {md_path}")
    return EXIT_OK


def run_year_artifact(args: argparse.Namespace) -> int:
    # Imported lazily so other commands never load the experiment code.
    from agrihungry_ml.models import backtest as bt
    from agrihungry_ml.models import weekly_year_artifact as wy
    from agrihungry_ml.preprocessing.region_daily import AggregationError

    snapshot = args.snapshot_dir.resolve()
    out_dir = args.out_dir.resolve()
    if not _outside_snapshot(snapshot, out_dir):
        return EXIT_USAGE
    try:
        result = wy.build_year_artifact(snapshot, base_date=args.base_date, lag=args.lag)
    except (bt.SnapshotError, AggregationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT
    except (ValueError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    snapshot_target = _snapshot_output_dir(out_dir, snapshot, result["input"]["snapshot_id"])
    if snapshot_target is None:
        print("error: INVALID_SNAPSHOT_ID", file=sys.stderr)
        return EXIT_INPUT
    target = snapshot_target / f"base-{result['base_date']}-lag{args.lag}"
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "forecast_year_artifact.json"
    md_path = target / "forecast_year_artifact.md"
    json_path.write_text(bt.dump_json(result), encoding="utf-8", newline="\n")
    md_path.write_text(wy.render_markdown(result), encoding="utf-8", newline="\n")
    s = result["summary"]
    grid = result["weekly_grid"]
    print(
        f"status: {result['status']} {result['result_status']} baseDate={result['base_date']} "
        f"cutoff={result['information_cutoff']} modelVersion=null"
    )
    print(f"model reproduction id: {result['model']['offline_reproduction_id']}")
    print(f"targets: {grid['first_target_date']}..{grid['last_target_date']} weekly")
    print(
        f"series={s['series']} with_values={s['series_with_values']} slots={s['slots']} "
        f"with_value={s['slots_with_value']} without={s['slots_without_value_by_reason']}"
    )
    print(
        f"one-year forecast: {result['one_year_forecast']['status']} "
        f"(accepted weekly horizons {result['horizon_support']['accepted_in_weekly_grid_days']})"
    )
    print(f"json: {json_path}")
    print(f"markdown: {md_path}")
    return EXIT_OK


def run_year_candidate(args: argparse.Namespace) -> int:
    # Imported lazily so other commands never load the experiment code.
    from agrihungry_ml.models import backtest as bt
    from agrihungry_ml.models import year_candidate as yc
    from agrihungry_ml.preprocessing.region_daily import AggregationError

    snapshot = args.snapshot_dir.resolve()
    out_dir = args.out_dir.resolve()
    if not _outside_snapshot(snapshot, out_dir):
        return EXIT_USAGE
    try:
        result = yc.build_year_candidate(snapshot, base_date=args.base_date, lag=args.lag)
    except (bt.SnapshotError, AggregationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT
    except (ValueError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    snapshot_target = _snapshot_output_dir(out_dir, snapshot, result["input"]["snapshot_id"])
    if snapshot_target is None:
        print("error: INVALID_SNAPSHOT_ID", file=sys.stderr)
        return EXIT_INPUT
    target = snapshot_target / f"base-{result['base_date']}-lag{args.lag}"
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "year_candidate.json"
    md_path = target / "year_candidate.md"
    json_path.write_text(bt.dump_json(result), encoding="utf-8", newline="\n")
    md_path.write_text(yc.render_markdown(result), encoding="utf-8", newline="\n")
    s = result["summary"]
    ev = result["evaluation"]
    lc = ev["leakage_checks"]
    print(
        f"status: {result['status']} {result['result_status']} baseDate={result['base_date']} "
        f"cutoff={result['information_cutoff']} modelVersion=null"
    )
    print(
        f"series={s['series']} with_candidate_values={s['series_with_candidate_values']} "
        f"slots={s['slots']} with_value={s['slots_with_candidate_value']} "
        f"without={s['slots_without_value_by_reason']}"
    )
    print(
        f"selection targets <= {ev['selection_cutoff']}; holdout targets "
        f"{ev['holdout_target_window'][0]}..{ev['holdout_target_window'][1]}; tasks "
        f"{lc['selection_tasks']}/{lc['holdout_tasks']}; leakage ok={lc['ok']}"
    )
    print(f"acceptance: {result['acceptance']['status']}")
    print(f"json: {json_path}")
    print(f"markdown: {md_path}")
    if not lc["ok"]:
        print("error: LEAKAGE_CHECK_NOT_OK", file=sys.stderr)
        return EXIT_INPUT
    return EXIT_OK


def run_batch(args: argparse.Namespace) -> int:
    # Imported lazily so other commands never load the experiment code.
    from agrihungry_ml.models import forecast_batch as fb

    snapshot = args.snapshot_dir.resolve()
    ledger = args.ledger_dir.resolve()
    if not _outside_snapshot(snapshot, ledger, "--ledger-dir"):
        return EXIT_USAGE
    try:
        report = fb.run_batch(
            snapshot,
            ledger,
            base_date=args.base_date,
            lag=args.lag,
            close_open_attempt=args.close_open_attempt,
        )
    except fb.SlotBusyError as exc:
        print(f"error: {exc}; nothing was run", file=sys.stderr)
        return EXIT_SLOT_BUSY
    except fb.LedgerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT
    except OSError as exc:
        # The attempt, if claimed, stays open and blocks the slot until an operator looks.
        print(f"error: LEDGER_IO_ERROR:{type(exc).__name__}", file=sys.stderr)
        return EXIT_INPUT
    except (ValueError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    result = report.result
    kind = "already recorded, nothing written" if report.duplicate else "new"
    print(f"record: {report.slot}")
    print(f"attempt {report.attempt}: {result['outcome']} ({kind})")
    print("note: local offline record only; no batch_key, modelVersion or database write.")
    if result["outcome"] == fb.FAILED:
        print(f"error: {result['error_code']}", file=sys.stderr)
        return EXIT_INPUT
    f = result["freshness"]
    print(
        f"cutoff={f['information_cutoff']} last_source_date={f['last_source_date']} "
        f"max_age_days={f['max_age_days_at_cutoff']}"
    )
    print(
        f"producing-scope series with predictions "
        f"{f['producing_series_with_predictions']}/{f['producing_scope_series']} "
        f"points={f['prediction_points']} without={f['producing_series_without_predictions']}"
    )
    return EXIT_NO_PREDICTIONS if result["outcome"] == fb.COMPLETED_NO_PREDICTIONS else EXIT_OK


def run_long_horizon(args: argparse.Namespace) -> int:
    # Imported lazily so other commands never load the experiment code.
    from agrihungry_ml.models import backtest as bt
    from agrihungry_ml.models import long_horizon as lh
    from agrihungry_ml.preprocessing.region_daily import AggregationError

    try:
        lags = _ints(args.lags) if args.lags else bt.DEFAULT_LAGS
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    snapshot = args.snapshot_dir.resolve()
    out_dir = args.out_dir.resolve()
    if not _outside_snapshot(snapshot, out_dir):
        return EXIT_USAGE
    try:
        result = lh.run_experiment(snapshot, lags=lags)
    except (bt.SnapshotError, AggregationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    target = _snapshot_output_dir(out_dir, snapshot, result["input"]["snapshot_id"])
    if target is None:
        print("error: INVALID_SNAPSHOT_ID", file=sys.stderr)
        return EXIT_INPUT
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "long_horizon.json"
    md_path = target / "long_horizon.md"
    json_path.write_text(bt.dump_json(result), encoding="utf-8", newline="\n")
    md_path.write_text(lh.render_markdown(result), encoding="utf-8", newline="\n")
    print(f"snapshot: {result['input']['snapshot_id']} rows={result['input']['market_rows']}")
    for r in result["runs"]:
        lc = r["leakage_checks"]
        reason = f" ({lc['not_ok_reason']})" if lc["not_ok_reason"] else ""
        print(
            f"lag {r['lag_days']}: tasks={r['tasks']} common rows={r['common_rows']} "
            f"leakage ok={lc['ok']}{reason}"
        )
    print(f"json: {json_path}")
    print(f"markdown: {md_path}")
    print("note: offline post-hoc evaluation only; snapshot checksums unchanged after run.")
    if not all(r["leakage_checks"]["ok"] for r in result["runs"]):
        print("error: LEAKAGE_CHECK_NOT_OK", file=sys.stderr)
        return EXIT_INPUT
    return EXIT_OK


def run_boosting(args: argparse.Namespace) -> int:
    # Imported lazily so other commands never load the experiment code or the optional deps.
    import time

    from agrihungry_ml.models import backtest as bt
    from agrihungry_ml.models import boosting as bo
    from agrihungry_ml.models import boosting_compare as bc
    from agrihungry_ml.models import boosting_weather_compare as bw
    from agrihungry_ml.preprocessing.region_daily import AggregationError

    try:
        bo.require_lightgbm()
    except bo.BoostingUnavailableError as exc:
        print(f"error: OPTIONAL_DEPENDENCY_MISSING: {exc}", file=sys.stderr)
        return EXIT_DEPENDENCY
    try:
        horizons = _ints(args.horizons) if args.horizons else bc.DEFAULT_HORIZONS
        lags = _ints(args.lags) if args.lags else bc.DEFAULT_LAGS
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    snapshot = args.snapshot_dir.resolve()
    out_dir = args.out_dir.resolve()
    if not _outside_snapshot(snapshot, out_dir):
        return EXIT_USAGE
    kwargs: dict[str, object] = {}
    for name in ("train_end", "tune_end", "test_end", "seed"):
        if getattr(args, name) is not None:
            kwargs[name] = getattr(args, name)
    use_weather = args.with_weather
    if use_weather and not (args.weather_csv.is_file() and args.weather_stations.is_file()):
        print(
            f"note: WEATHER_FILE_MISSING ({args.weather_csv} or {args.weather_stations}); run "
            "weather-collect first. Running the price-only experiment instead.",
            file=sys.stderr,
        )
        use_weather = False
    started = time.perf_counter()
    try:
        if use_weather:
            result = bw.run_experiment(
                snapshot,
                args.weather_csv,
                args.weather_stations,
                horizons=horizons,
                lags=lags,
                tune_only=args.tune_only,
                **kwargs,
            )
        else:
            result = bc.run_experiment(
                snapshot, horizons=horizons, lags=lags, tune_only=args.tune_only, **kwargs
            )
    except (bt.SnapshotError, AggregationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    elapsed = time.perf_counter() - started

    target = _snapshot_output_dir(out_dir, snapshot, result["input"]["snapshot_id"])
    if target is None:
        print("error: INVALID_SNAPSHOT_ID", file=sys.stderr)
        return EXIT_INPUT
    target.mkdir(parents=True, exist_ok=True)
    stem = "boosting_tuning" if args.tune_only else "boosting_compare"
    if use_weather:
        stem = "boosting_weather_tuning" if args.tune_only else "boosting_weather_compare"
    json_path = target / f"{stem}.json"
    md_path = target / f"{stem}.md"
    meta_path = target / f"{stem}_run.json"
    json_path.write_text(bt.dump_json(result), encoding="utf-8", newline="\n")
    render = bw.render_markdown if use_weather else bc.render_markdown
    md_path.write_text(render(result), encoding="utf-8", newline="\n")
    meta = {
        "elapsed_seconds": round(elapsed, 1),
        "peak_memory_mib": bc.peak_memory_mb(),
        "python": result["environment"]["python"],
        "lightgbm": result["environment"]["lightgbm"],
        "note": "wall-clock and process peak working set; not part of the deterministic result",
    }
    meta_path.write_text(bt.dump_json(meta), encoding="utf-8", newline="\n")
    t = result["tuning"]
    print(f"snapshot: {result['input']['snapshot_id']} rows={result['input']['market_rows']}")
    if use_weather:
        for name in ("price_only", "weather"):
            print(
                f"tuning {name}: selected {t[name]['selected']} score={t[name]['selected_score']}"
            )
        print(f"tuning winner over the combined grid: {t['overall']['winner']}")
    else:
        print(f"tuning (lag {t['lag_days']}): selected {t['selected']} score={t['selected_score']}")
        print(f"tuning interval: {t['interval_on_tuning_window']}")
    for r in result["runs"]:
        lc = r["leakage_checks"]
        print(
            f"lag {r['lag_days']}: tasks={r['test_tasks']} common rows={r['common_rows']} "
            f"leakage ok={lc['ok']}"
        )
    print(f"elapsed: {elapsed:.1f}s peak memory: {meta['peak_memory_mib']} MiB")
    print(f"json: {json_path}")
    print(f"markdown: {md_path}")
    print("note: offline experiment only; snapshot checksums unchanged after run.")
    if not all(r["leakage_checks"]["ok"] for r in result["runs"]):
        print("error: LEAKAGE_CHECK_NOT_OK", file=sys.stderr)
        return EXIT_INPUT
    return EXIT_OK


def run(args: argparse.Namespace) -> int:
    # Imported lazily so other commands never load the experiment code.
    from agrihungry_ml.models import backtest as bt
    from agrihungry_ml.preprocessing.region_daily import AggregationError

    try:
        horizons = _ints(args.horizons) if args.horizons else bt.DEFAULT_HORIZONS
        lags = _ints(args.lags) if args.lags else bt.DEFAULT_LAGS
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    snapshot = args.snapshot_dir.resolve()
    out_dir = args.out_dir.resolve()
    if not _outside_snapshot(snapshot, out_dir):
        return EXIT_USAGE
    kwargs = {}
    if args.train_end:
        kwargs["train_end"] = args.train_end
    if args.test_end:
        kwargs["test_end"] = args.test_end
    try:
        result = bt.run_experiment(
            snapshot, horizons=horizons, lags=lags, candidate=args.candidate, **kwargs
        )
    except (bt.SnapshotError, AggregationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    target = out_dir / result["input"]["snapshot_id"]
    target.mkdir(parents=True, exist_ok=True)
    stem = "model_selection" if args.candidate else "baseline_comparison"
    json_path = target / f"{stem}.json"
    md_path = target / f"{stem}.md"
    json_path.write_text(bt.dump_json(result), encoding="utf-8", newline="\n")
    md_path.write_text(bt.render_markdown(result), encoding="utf-8", newline="\n")
    d = result["data"]
    print(f"snapshot: {result['input']['snapshot_id']} rows={result['input']['market_rows']}")
    print(f"aggregates: {d['aggregates']} {d['by_status']} series={d['series']}")
    for r in result["runs"]:
        print(
            f"lag {r['lag_days']}: train targets={r['train_targets']} test tasks={r['test_tasks']}"
        )
    w = result["metric_definitions"]["wape"]
    print(
        f"metrics: MAE (KRW per item unit) and {w['version']} = {w['formula']}, per item unit "
        f"(never pooled); ratio rounded to {bt.WAPE_DECIMALS} decimals, markdown shows percent"
    )
    for r in result["runs"]:
        reasons = Counter(
            cell["common"]["models"][bt.BASELINE]["wape_common"]["null_reason"]
            for by_h in r["results"].values()
            for cell in by_h.values()
        )
        cells = sum(reasons.values())
        empty = reasons.get(bt.WAPE_EMPTY, 0)
        zero = reasons.get(bt.WAPE_ZERO_DENOMINATOR, 0)
        print(
            f"lag {r['lag_days']}: common-cohort WAPE null in {empty + zero}/{cells} "
            f"item x horizon cells ({bt.WAPE_EMPTY}={empty}, {bt.WAPE_ZERO_DENOMINATOR}={zero}); "
            "empty cells are not comparable"
        )
    print(f"json: {json_path}")
    print(f"markdown: {md_path}")
    print("note: offline only; snapshot checksums unchanged after run.")
    return EXIT_OK
