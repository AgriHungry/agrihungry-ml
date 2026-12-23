"""``service-forecast`` subcommand: price history CSV -> BE forecast artifact (SCRUM-116).

stdout is exactly one JSON line (status, counts, seconds, peak memory; never a price value);
diagnostics go to stderr as fixed codes. Like ``kamis-daily``, any unexpected error ends as exit
3 (never Python's 1). Contract: ``docs/service-forecast-contract.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, timedelta, timezone
from pathlib import Path
from typing import Any

EXIT_OK = 0  # files written, or identical files already there
EXIT_USAGE = 2
EXIT_INPUT = 3  # unusable CSV / catalog, output conflict, unexpected error
EXIT_CHECK_FAILED = 4  # pre-export check failed: no file written
EXIT_DEPENDENCY = 6  # LightGBM / NumPy missing (same code as boosting-compare)

KST = timezone(timedelta(hours=9), "KST")
DEFAULT_CATALOG = Path("config/kamis_service_catalog.json")


def add_parser(subparsers: Any) -> None:
    from agrihungry_ml.models.service_models import DEFAULT_MODEL, MODELS

    p = subparsers.add_parser(
        "service-forecast",
        help="Write the operational forecast artifact (+ v2 header) from a price history CSV.",
        description=(
            "Train the chosen model on --history-csv (columns source_region_code, product_code, "
            "price_date, price) with information up to --base-date minus --lag, forecast every "
            "catalog service combination for +1/+7/+14/+28 days, run the pre-export checks and "
            "write forecast_artifact.json and forecast-batch.json into --out-dir. No network, "
            "credentials or database. stdout is one JSON line without price values. Exit status: "
            "0 written (or identical files already there), 2 usage error, 3 input/conflict/"
            "unexpected error, 4 pre-export check failed (nothing written), 6 LightGBM missing. "
            "See docs/service-forecast-contract.md."
        ),
    )
    p.add_argument("--history-csv", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument(
        "--base-date",
        type=date.fromisoformat,
        help="YYYY-MM-DD, the day the forecast is made (default: today, Asia/Seoul).",
    )
    p.add_argument("--lag", type=int, default=1, help="Availability lag in days (default: 1).")
    p.add_argument(
        "--generated-at",
        help="KST wall clock YYYY-MM-DDTHH:MM:SS (default: now). Fix it for byte-identical reruns.",
    )
    p.add_argument(
        "--model",
        choices=sorted(MODELS),
        default=DEFAULT_MODEL,
        help="Model implementation; its name is the model_version, except that lgbm-spread-v1 "
        "with every series price-only is recorded as lgbm-price-v1 "
        f"(default: {DEFAULT_MODEL}).",
    )
    p.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    p.add_argument(
        "--wholesale-csv",
        type=Path,
        help="wholesale_daily.csv of wholesale-collect (lgbm-spread-v1). Without it, or when it "
        "is unusable or too old, the forecast is price-only.",
    )
    p.add_argument(
        "--wholesale-lag",
        type=int,
        default=1,
        help="Days after which a settlement is usable (default: 1, as retail prices).",
    )
    p.add_argument(
        "--wholesale-mapping",
        type=Path,
        help="Item mapping (default: config/wholesale_items.json).",
    )


def _emit(code: int, status: str, base: dict[str, Any], **extra: Any) -> int:
    summary: dict[str, Any] = {
        "command": "service-forecast",
        "status": status,
        "reason": None,
        "model_version": None,
        "requested_model_version": None,
        "base_date": None,
        "batch_key": None,
        "series_total": None,
        "series_with_predictions": None,
        "series_missing": None,
        "prediction_points": None,
        "forecast_sha256": None,
        "elapsed_seconds": None,
        "peak_memory_mb": None,
        "wholesale_status": None,
        "series_by_route": None,
        "exit_code": code,
    }
    summary.update(base)
    summary.update(extra)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return code


def run(args: argparse.Namespace) -> int:
    base: dict[str, Any] = {}
    started = time.perf_counter()
    try:
        return _run(args, base, started)
    except Exception as exc:  # noqa: BLE001 - never echo exception text (may quote input)
        name = f"UNEXPECTED_{type(exc).__name__}"
        print(f"service-forecast: {name}", file=sys.stderr)
        return _emit(EXIT_INPUT, "FAILED", base, reason=name)


def _run(args: argparse.Namespace, base: dict[str, Any], started: float) -> int:
    # Imported lazily so help / other commands never load the model code.
    from datetime import datetime

    from agrihungry_ml.models import service_forecast as sf
    from agrihungry_ml.models.boosting import BoostingUnavailableError
    from agrihungry_ml.models.boosting_compare import peak_memory_mb
    from agrihungry_ml.models.service_models import MODELS, LgbmSpreadV1

    def timing() -> dict[str, Any]:
        return {
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "peak_memory_mb": peak_memory_mb(),
        }

    base_date = args.base_date or datetime.now(KST).date()
    base.update({"base_date": base_date.isoformat(), "model_version": args.model})
    base["requested_model_version"] = args.model
    if args.lag < 1:
        print("error: LAG_MUST_BE_POSITIVE", file=sys.stderr)
        return _emit(EXIT_USAGE, "USAGE_ERROR", base, reason="LAG_MUST_BE_POSITIVE")
    if args.wholesale_lag < 1:
        print("error: WHOLESALE_LAG_MUST_BE_POSITIVE", file=sys.stderr)
        return _emit(EXIT_USAGE, "USAGE_ERROR", base, reason="WHOLESALE_LAG_MUST_BE_POSITIVE")
    model = MODELS[args.model]()
    if isinstance(model, LgbmSpreadV1):
        model.wholesale_csv = args.wholesale_csv
        model.wholesale_lag = args.wholesale_lag
        if args.wholesale_mapping:
            model.mapping_path = args.wholesale_mapping
    try:
        result = sf.run(
            model=model,
            history_csv=args.history_csv,
            catalog_path=args.catalog,
            out_dir=args.out_dir,
            base_date=base_date,
            lag=args.lag,
            generated_at=args.generated_at or sf.kst_now(),
        )
    except BoostingUnavailableError:
        print("error: OPTIONAL_DEPENDENCY_MISSING (lightgbm, numpy)", file=sys.stderr)
        return _emit(EXIT_DEPENDENCY, "DEPENDENCY_MISSING", base, **timing())
    except sf.ServiceInputError as exc:
        where = "" if exc.line is None else f" (line {exc.line})"
        print(f"error: {exc.code}{where}", file=sys.stderr)
        return _emit(EXIT_INPUT, "INPUT_ERROR", base, reason=exc.code, **timing())
    except sf.ExportCheckError as exc:
        print(f"error: EXPORT_CHECK_FAILED: {exc}", file=sys.stderr)
        return _emit(EXIT_CHECK_FAILED, "CHECK_FAILED", base, reason=str(exc), **timing())
    except sf.OutputConflictError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _emit(EXIT_INPUT, "OUTPUT_CONFLICT", base, reason=str(exc), **timing())

    summary = result.artifact["summary"]
    wholesale = result.artifact["model"].get("wholesale")
    if wholesale:
        base["wholesale_status"] = wholesale["status"]
        base["series_by_route"] = wholesale["series_by_route"]
        if wholesale["status"] != "OK":
            print(f"service-forecast: WHOLESALE_{wholesale['status']}", file=sys.stderr)
    return _emit(
        EXIT_OK,
        "CREATED" if result.written.created else "UNCHANGED",
        base,
        model_version=result.written.header["model_version"],
        batch_key=result.written.header["batch_key"],
        series_total=summary["series"],
        series_with_predictions=summary["series_with_predictions"],
        series_missing=summary["series_without_predictions"],
        prediction_points=summary["prediction_points"],
        forecast_sha256=result.written.header["forecast_sha256"],
        **timing(),
    )
