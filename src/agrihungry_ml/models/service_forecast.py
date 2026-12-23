"""Operational price forecast: history CSV -> BE artifact (SCRUM-116).

Contract: ``docs/service-forecast-contract.md``. This module owns everything that does not
depend on the model: the input CSV contract, the cut at the information cutoff, the pre-export
checks, the two output files and their byte-stable serialization. The model sits behind
``service_models.ServiceModel`` and can be replaced.

Leakage boundary: a row dated after ``base_date - lag`` is parsed (the file must be well formed)
but dropped before any model sees it; it contributes nothing to the artifact except the
``input.csv_sha256`` of the whole file and the ``rows_ignored_after_cutoff`` count.

Outputs (written only when every check passed; the marker last)::

    forecast_artifact.json   body, ``agrihungry-service-forecast-v1``
    forecast-batch.json      v2 header, ``agrihungry-forecast-batch-v2`` (10 keys)
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from agrihungry_ml import __version__
from agrihungry_ml.collection import kamis_catalog as kcat
from agrihungry_ml.models import be_handoff as bh
from agrihungry_ml.models import forecast_batch as fb
from agrihungry_ml.models.backtest import dump_json
from agrihungry_ml.models.service_models import (
    HORIZONS,
    MAX_LAST_OBSERVATION_AGE_DAYS,
    SKIP_REASONS,
    ModelOutput,
    SeriesRef,
    ServiceModel,
)

ARTIFACT_SCHEMA = 1
ARTIFACT_ID = "agrihungry-service-forecast-v1"
STATUS = "SERVICE_REFERENCE"
BODY_FILE = "forecast_artifact.json"
HEADER_FILE = "forecast-batch.json"
CSV_COLUMNS = ("source_region_code", "product_code", "price_date", "price")
RATIO_MIN, RATIO_MAX = Decimal("0.5"), Decimal("2")  # point / last valid observation
# Share of the service series that must have a complete forecast: 24/28 (the strictness of the
# 2-item service), rounded up. Series without one must carry a model reason (SKIP_REASONS).
MIN_FORECAST_SHARE = (24, 28)
PRICE_SCALE = Decimal("0.0001")  # BE DECIMAL(14,4)

_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_GENERATED_AT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]{1,6})?")
_COMMIT = re.compile(r"[0-9a-f]{7,40}")
_MAX_PRICE = Decimal("9999999999")


class ServiceInputError(ValueError):
    """The history CSV, catalog or request is unusable; ``code`` is a fixed string."""

    def __init__(self, code: str, line: int | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.line = line


class ExportCheckError(ValueError):
    """A pre-export check failed: nothing is written."""


class OutputConflictError(ValueError):
    """An existing output file differs from what this run would write."""


# --- catalog -------------------------------------------------------------------------------


def min_series_with_forecast(series_total: int) -> int:
    """``ceil(series_total * 24 / 28)`` in integers."""
    num, den = MIN_FORECAST_SHARE
    return -(-series_total * num // den)


@dataclass(frozen=True)
class ServiceCatalog:
    regions: tuple[str, ...]
    products: dict[str, SeriesRef]  # product_code -> identity template (region filled later)
    refs: tuple[SeriesRef, ...]  # every service combination, sorted
    excluded: frozenset[tuple[str, str]]  # (region, product_code) of a service item, not served


def load_catalog(path: Path) -> ServiceCatalog:
    """Service items and combinations as the collection catalog defines them."""
    try:
        catalog = kcat.load_catalog(path)
    except kcat.CatalogError as exc:
        unreadable = exc.code in ("CATALOG_NOT_FOUND", "CATALOG_UNREADABLE")
        raise ServiceInputError("CATALOG_UNREADABLE" if unreadable else "CATALOG_INVALID") from None
    products = {
        i.item_code: SeriesRef(
            category_code=i.category_code,
            product_code=i.item_code,
            variety_code=i.kind_code,
            grade_code=i.rank_code,
            unit=i.unit,
            source_region_code="",
            item_key=i.key,
        )
        for i in catalog.service_items()
    }
    if not products:
        raise ServiceInputError("CATALOG_INVALID")
    refs = sorted(
        SeriesRef(**{**products[i.item_code].__dict__, "source_region_code": r.country_code})
        for i, r in catalog.service_combinations()
    )
    excluded = frozenset(
        (region, i.item_code) for i in catalog.service_items() for region in i.excluded_regions
    )
    regions = tuple(sorted(r.country_code for r in catalog.regions))
    return ServiceCatalog(regions, products, tuple(refs), excluded)


# --- history CSV ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HistoryInput:
    history: dict[SeriesRef, list[tuple[date, float]]]  # rows <= cutoff only, ascending
    csv_sha256: str
    used_rows_sha256: str
    rows_total: int
    rows_used: int
    rows_ignored_after_cutoff: int
    first_price_date: date | None  # of the used rows
    last_price_date: date | None


def read_history(path: Path, catalog: ServiceCatalog, *, cutoff: date) -> HistoryInput:
    """Parse the whole file strictly, then keep only service rows dated ``<= cutoff``.

    Any malformed row (wrong header, empty value, unknown region or product code, bad date,
    non-numeric / non-finite / zero / negative price, duplicate (region, product, date)) rejects
    the file with a fixed code and the line number; no value is repaired or skipped. Rows dated
    after the cutoff, and rows of a region excluded for that item, are valid rows that are not
    used (``rows_total - rows_used - rows_ignored_after_cutoff`` counts the latter).
    """
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8-sig")
    except OSError:
        raise ServiceInputError("HISTORY_CSV_UNREADABLE") from None
    except UnicodeDecodeError:
        raise ServiceInputError("HISTORY_CSV_NOT_UTF8") from None
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = next(reader, None)
        if header is None or tuple(header) != CSV_COLUMNS:
            raise ServiceInputError("HEADER_MISMATCH", 1)
        history: dict[SeriesRef, list[tuple[date, float]]] = {r: [] for r in catalog.refs}
        seen: set[tuple[str, str, date]] = set()
        used: list[str] = []
        total = ignored = 0
        for number, fields in enumerate(reader, start=2):
            if not fields:
                continue  # blank line
            if len(fields) != len(CSV_COLUMNS):
                raise ServiceInputError("WRONG_COLUMN_COUNT", number)
            if any(f == "" for f in fields):
                raise ServiceInputError("EMPTY_VALUE", number)
            region, product, day_text, price_text = fields
            if region not in catalog.regions:
                raise ServiceInputError("UNKNOWN_REGION_CODE", number)
            if product not in catalog.products:
                raise ServiceInputError("UNKNOWN_PRODUCT_CODE", number)
            day = _parse_date(day_text, number)
            price = _parse_price(price_text, number)
            if (region, product, day) in seen:
                raise ServiceInputError("DUPLICATE_ROW", number)
            seen.add((region, product, day))
            total += 1
            if (region, product) in catalog.excluded:
                continue
            if day > cutoff:
                ignored += 1
                continue
            ref = SeriesRef(**{**catalog.products[product].__dict__, "source_region_code": region})
            history[ref].append((day, float(price)))
            used.append(f"{region},{product},{day.isoformat()},{format(price.normalize(), 'f')}")
    except csv.Error:
        raise ServiceInputError("CSV_SYNTAX") from None
    if total == 0:
        raise ServiceInputError("HISTORY_CSV_HAS_NO_ROWS")
    for points in history.values():
        points.sort()
    used.sort()
    days = [d for pts in history.values() for d, _ in pts]
    return HistoryInput(
        history=history,
        csv_sha256=hashlib.sha256(raw).hexdigest(),
        used_rows_sha256=hashlib.sha256("\n".join(used).encode("utf-8")).hexdigest(),
        rows_total=total,
        rows_used=len(used),
        rows_ignored_after_cutoff=ignored,
        first_price_date=min(days, default=None),
        last_price_date=max(days, default=None),
    )


def _parse_date(text: str, line: int) -> date:
    try:
        if not _DATE.fullmatch(text):
            raise ValueError
        return date.fromisoformat(text)
    except ValueError:
        raise ServiceInputError("INVALID_DATE", line) from None


def _parse_price(text: str, line: int) -> Decimal:
    try:
        price = Decimal(text)
    except InvalidOperation:
        raise ServiceInputError("INVALID_PRICE", line) from None
    if not price.is_finite():
        raise ServiceInputError("INVALID_PRICE", line)
    if price <= 0:
        raise ServiceInputError("NONPOSITIVE_PRICE", line)
    if price >= _MAX_PRICE:
        raise ServiceInputError("PRICE_OUT_OF_RANGE", line)
    return price


# --- pre-export checks ---------------------------------------------------------------------


def _q(value: float) -> Decimal:
    """BE DECIMAL(14,4) amount (HALF_UP), computed from the shortest repr of the float."""
    return Decimal(repr(value)).quantize(PRICE_SCALE, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class CheckedForecast:
    """Quantized, checked forecasts: ``series -> horizon -> (point, lower, upper)``."""

    values: dict[SeriesRef, dict[int, tuple[Decimal, Decimal | None, Decimal | None]]]
    missing: dict[SeriesRef, str]  # series without forecast -> reason


def check_export(
    output: ModelOutput,
    history: dict[SeriesRef, list[tuple[date, float]]],
    catalog: ServiceCatalog,
    *,
    base_date: date,
    lag: int,
) -> CheckedForecast:
    """Every rule that must hold before a file is written; the first violation raises.

    Rules: only catalog series; each series has all of ``HORIZONS`` or none, and a series
    without forecast carries a known reason; every amount finite and positive and representable
    in DECIMAL(14,4) after rounding; bounds both set or both null, and as declared by the
    model's ``interval``; ``lower <= point <= upper``; the point within 0.5-2x of the series'
    last valid observation, which is at most ``MAX_LAST_OBSERVATION_AGE_DAYS`` before the
    cutoff; at least ``min_series_with_forecast`` (24/28 of the series) with a forecast.
    """
    cutoff = base_date - timedelta(days=lag)
    expected = set(catalog.refs)
    if not (set(output.forecasts) | set(output.skipped)) <= expected:
        raise ExportCheckError("UNKNOWN_SERIES_IN_OUTPUT")
    if set(output.forecasts) & set(output.skipped):
        raise ExportCheckError("SERIES_BOTH_FORECAST_AND_SKIPPED")
    missing: dict[SeriesRef, str] = {}
    for ref in catalog.refs:
        if ref in output.forecasts:
            continue
        reason = output.skipped.get(ref)
        if reason is None:
            raise ExportCheckError("MISSING_SERIES_WITHOUT_REASON")
        if reason not in SKIP_REASONS:
            raise ExportCheckError("UNKNOWN_SKIP_REASON")
        missing[ref] = reason
    has_interval = output.interval is not None
    values: dict[SeriesRef, dict[int, tuple[Decimal, Decimal | None, Decimal | None]]] = {}
    for ref in catalog.refs:
        per_h = output.forecasts.get(ref)
        if per_h is None:
            continue
        if sorted(per_h) != list(HORIZONS):
            raise ExportCheckError("HORIZON_SET_INVALID")
        points = history.get(ref) or []
        if not points:
            raise ExportCheckError("FORECAST_WITHOUT_OBSERVATION")
        last_day, last_price = points[-1]
        if last_day > cutoff:
            raise ExportCheckError("HISTORY_AFTER_CUTOFF")
        if (cutoff - last_day).days > MAX_LAST_OBSERVATION_AGE_DAYS:
            raise ExportCheckError("LAST_OBSERVATION_TOO_OLD")
        out: dict[int, tuple[Decimal, Decimal | None, Decimal | None]] = {}
        for h in HORIZONS:
            f = per_h[h]
            point = _checked_amount(f.point, "PREDICTION")
            if (f.lower is None) != (f.upper is None):
                raise ExportCheckError("INTERVAL_ONLY_ONE_BOUND")
            if (f.lower is not None) != has_interval:
                raise ExportCheckError("INTERVAL_DECLARATION_MISMATCH")
            lower = upper = None
            if f.lower is not None and f.upper is not None:
                lower = _checked_amount(f.lower, "LOWER_BOUND")
                upper = _checked_amount(f.upper, "UPPER_BOUND")
                if lower > upper:
                    raise ExportCheckError("LOWER_BOUND_ABOVE_UPPER_BOUND")
                if not lower <= point <= upper:
                    raise ExportCheckError("PREDICTION_OUTSIDE_INTERVAL")
            ratio = point / _q(last_price)
            if not RATIO_MIN <= ratio <= RATIO_MAX:
                raise ExportCheckError("PREDICTION_RATIO_OUT_OF_RANGE")
            out[h] = (point, lower, upper)
        values[ref] = out
    if len(values) < min_series_with_forecast(len(catalog.refs)):
        raise ExportCheckError("TOO_FEW_SERIES_WITH_FORECAST")
    return CheckedForecast(values, missing)


def _checked_amount(value: object, name: str) -> Decimal:
    try:
        fb.check_price(value)
    except fb.OutputCheckError as exc:
        raise ExportCheckError(str(exc).replace("PREDICTION", name, 1)) from None
    return _q(float(value))  # type: ignore[arg-type]


# --- artifact ------------------------------------------------------------------------------


def kst_now() -> str:
    from datetime import timezone

    kst = timezone(timedelta(hours=9), "KST")
    return datetime.now(kst).replace(tzinfo=None, microsecond=0).isoformat()


def check_generated_at(value: str) -> None:
    if not _GENERATED_AT.fullmatch(value):
        raise ServiceInputError("INVALID_GENERATED_AT")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise ServiceInputError("INVALID_GENERATED_AT") from None
    if parsed.year not in bh._V2_YEARS:
        raise ServiceInputError("INVALID_GENERATED_AT")


def code_commit() -> str | None:
    """Commit the image/checkout was built from (env ``AGRIHUNGRY_ML_COMMIT``), else ``None``."""
    value = os.environ.get("AGRIHUNGRY_ML_COMMIT", "").strip().lower()
    return value if _COMMIT.fullmatch(value) else None


def _amount(value: Decimal | None) -> float | None:
    return None if value is None else float(value)


def build_artifact(
    *,
    model: ServiceModel,
    output: ModelOutput,
    checked: CheckedForecast,
    inp: HistoryInput,
    catalog: ServiceCatalog,
    base_date: date,
    lag: int,
    generated_at: str,
) -> dict[str, Any]:
    cutoff = base_date - timedelta(days=lag)
    series: list[dict[str, Any]] = []
    for ref in catalog.refs:
        points = inp.history[ref]
        last = points[-1][0] if points else None
        per_h = checked.values.get(ref, {})
        series.append(
            {
                "category_code": ref.category_code,
                "product_code": ref.product_code,
                "variety_code": ref.variety_code,
                "grade_code": ref.grade_code,
                "unit": ref.unit,
                "source_region_code": ref.source_region_code,
                "item_key": ref.item_key,
                "last_valid_observed_date": None if last is None else last.isoformat(),
                "age_days_at_cutoff": None if last is None else (cutoff - last).days,
                "observations_used": len(points),
                "internal_no_result_reason": checked.missing.get(ref),
                "predictions": [
                    {
                        "target_date": (base_date + timedelta(days=h)).isoformat(),
                        "horizon_days": h,
                        "predicted_price": _amount(per_h[h][0]),
                        "lower_bound": _amount(per_h[h][1]),
                        "upper_bound": _amount(per_h[h][2]),
                    }
                    for h in HORIZONS
                    if h in per_h
                ],
            }
        )
    with_forecast = [s for s in series if s["predictions"]]
    return {
        "artifact_schema": ARTIFACT_SCHEMA,
        "artifact_id": ARTIFACT_ID,
        "status": STATUS,
        "status_meaning": "reference forecast for service display; not an accuracy guarantee",
        "model_version": model.name,
        "generated_at": generated_at,
        "base_date": base_date.isoformat(),
        "availability_lag_days": lag,
        "information_cutoff": cutoff.isoformat(),
        "horizons_days": list(HORIZONS),
        "interval": output.interval,
        "model": output.info,
        "input": {
            "csv_sha256": inp.csv_sha256,
            "used_rows_sha256": inp.used_rows_sha256,
            "rows_total": inp.rows_total,
            "rows_used": inp.rows_used,
            "rows_ignored_after_cutoff": inp.rows_ignored_after_cutoff,
            "first_price_date": None
            if inp.first_price_date is None
            else inp.first_price_date.isoformat(),
            "last_price_date": None
            if inp.last_price_date is None
            else inp.last_price_date.isoformat(),
        },
        "code": {"package_version": __version__, "git_commit": code_commit()},
        "summary": {
            "series": len(series),
            "series_with_predictions": len(with_forecast),
            "series_without_predictions": len(series) - len(with_forecast),
            "prediction_points": sum(len(s["predictions"]) for s in series),
            "no_result_reasons": dict(sorted(Counter(checked.missing.values()).items())),
        },
        "series": series,
    }


def build_header(
    model: ServiceModel, body: bytes, *, base_date: date, generated_at: str
) -> dict[str, Any]:
    """v2 header (the 10 keys of ``be_handoff``); ``batch_key`` is ``<model>-<yyyymmdd>``."""
    header = {
        "artifact_schema": 2,
        "artifact_id": bh.V2_ARTIFACT_ID,
        "batch_key": f"{model.name}-{base_date:%Y%m%d}",
        "model_version": model.name,
        "generated_at": generated_at,
        "base_date": base_date.isoformat(),
        "prediction_interval": bh.V2_PREDICTION_INTERVAL,
        "forecast_file": BODY_FILE,
        "forecast_sha256": hashlib.sha256(body).hexdigest(),
        "evaluation_id": model.evaluation_id,
    }
    try:
        for field in ("batch_key", "model_version", "evaluation_id"):
            bh._check_v2_label(field, header[field])
    except bh.HandoffError as exc:
        raise ServiceInputError(str(exc)) from None
    if base_date.year not in bh._V2_YEARS:
        raise ServiceInputError("INVALID_BASE_DATE")
    return header


@dataclass(frozen=True)
class Written:
    body_path: Path
    header_path: Path
    header: dict[str, Any]
    created: bool  # False: identical files already there


def write_outputs(out_dir: Path, body: bytes, header: dict[str, Any]) -> Written:
    """Body first, header last. Existing identical files are a no-op; different ones a conflict."""
    marker = dump_json(header).encode("utf-8")
    body_path, header_path = out_dir / BODY_FILE, out_dir / HEADER_FILE
    for path, data in ((body_path, body), (header_path, marker)):
        if path.exists() and path.read_bytes() != data:
            raise OutputConflictError("OUTPUT_CONFLICT")
    out_dir.mkdir(parents=True, exist_ok=True)
    created = False
    for path, data in ((body_path, body), (header_path, marker)):
        if not path.exists():
            if not fb.publish_exclusive(path, data.decode("utf-8")):
                raise OutputConflictError("OUTPUT_CONFLICT")
            created = True
    return Written(body_path, header_path, header, created)


@dataclass(frozen=True)
class RunResult:
    written: Written
    artifact: dict[str, Any]


def run(
    *,
    model: ServiceModel,
    history_csv: Path,
    catalog_path: Path,
    out_dir: Path,
    base_date: date,
    lag: int,
    generated_at: str,
) -> RunResult:
    """CSV -> model -> checks -> files. Nothing is written unless every check passed."""
    if lag < 1:
        raise ServiceInputError("LAG_MUST_BE_POSITIVE")
    check_generated_at(generated_at)
    catalog = load_catalog(catalog_path)
    inp = read_history(history_csv, catalog, cutoff=base_date - timedelta(days=lag))
    output = model.run(inp.history, base_date=base_date, lag=lag)
    try:
        checked = check_export(output, inp.history, catalog, base_date=base_date, lag=lag)
    except ExportCheckError as exc:
        # A model with an extra input may offer its output without it (lgbm-spread-v1: price
        # only). The same checks apply to it.
        fallback = getattr(model, "fallback_output", None)
        if fallback is None:
            raise
        output = fallback(inp.history, output, base_date=base_date, lag=lag, reason=str(exc))
        if output is None:
            raise
        checked = check_export(output, inp.history, catalog, base_date=base_date, lag=lag)
    recorded = output.recorded_as or model  # the model that made the forecasts
    artifact = build_artifact(
        model=recorded,
        output=output,
        checked=checked,
        inp=inp,
        catalog=catalog,
        base_date=base_date,
        lag=lag,
        generated_at=generated_at,
    )
    body = dump_json(artifact).encode("utf-8")
    header = build_header(recorded, body, base_date=base_date, generated_at=generated_at)
    return RunResult(write_outputs(out_dir, body, header), artifact)
