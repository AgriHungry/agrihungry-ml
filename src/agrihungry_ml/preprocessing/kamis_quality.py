"""Deterministic normalization and quality summary for a KAMIS collector run.

Inputs are only the validated, completed artifacts referenced by the run checkpoint
(SHA-256 re-checked here). Raw artifacts are never modified. Every output is regenerated
from scratch, sorted, and free of timestamps, so the same completed run always yields
byte-identical files and checksums.

Outputs (``processed_dir``): ``rows.csv`` (every source row with per-field statuses),
``observations.csv`` (derived sample: valid rows, identical duplicates collapsed with a
count), ``quarantine.csv`` (rows that must not become observations, with a reason) and
``sample_metadata.json`` (inputs, output checksums and the identity of the normalization
implementation that produced them). Reports (``reports_dir``): ``quality.csv``,
``quality.json``, ``quality.md``.

Unexpected JSON types in source fields (numbers, booleans, lists, objects) never raise: they
fail the strict date/price/kindname checks, the row is quarantined, and ``rows.csv`` keeps the
raw value (non-strings as compact JSON).

What this deliberately does NOT do: average markets, build a regional daily price, treat
``평균``/``평년`` rows as market observations, convert ``평년`` into a historical price,
impute, drop outliers, score pass/fail, or infer CLOSED/NO_TRADE from absent dates.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from agrihungry_ml import __version__
from agrihungry_ml.collection import kamis_collector as kc
from agrihungry_ml.collection import kamis_probe as kp
from agrihungry_ml.collection.kamis_catalog import Catalog, PlannedQuery

NORMALIZE_SCHEMA = 2  # 2: per-field quality counts, unique quarantine count, implementation id

# Modules whose code decides normalized/quality output bytes; hashed into sample_metadata.
IMPLEMENTATION_MODULES: tuple[Path, ...] = (
    Path(__file__),
    Path(kc.__file__),
    Path(kp.__file__),
    Path(__file__).resolve().parents[1] / "collection" / "kamis_catalog.py",
)

MARKET = "MARKET"
SOURCE_AVERAGE = "SOURCE_AVERAGE"  # countyname "평균": source aggregate, not a market
SOURCE_NORMAL_YEAR = "SOURCE_NORMAL_YEAR"  # countyname "평년": definition unverified
OTHER = "OTHER"
ROW_TYPES = (MARKET, SOURCE_AVERAGE, SOURCE_NORMAL_YEAR, OTHER)

SOURCE_FIELDS = ("itemname", "kindname", "countyname", "marketname", "yyyy", "regday", "price")

_PRICE_RE = re.compile(r"^(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
_YYYY_RE = re.compile(r"^\d{4}$")
_REGDAY_RE = re.compile(r"^\d{2}/\d{2}$")
# "<kind>(<unit>)": the unit is the LAST bracket; the kind itself may contain brackets
# ("깐마늘(국산)(1kg)", "무세척(국산)(1kg)") and must still equal the catalog kind name exactly.
_KINDNAME_RE = re.compile(r"^(?P<kind>.+)\((?P<unit>[^()]+)\)$")


# --------------------------------------------------------------------------- row parsing


def classify_row(row: dict[str, Any]) -> str:
    market, county = row.get("marketname"), row.get("countyname")
    if market is None and county == "평균":
        return SOURCE_AVERAGE
    if market is None and county == "평년":
        return SOURCE_NORMAL_YEAR
    if isinstance(market, str) and market.strip():
        return MARKET
    return OTHER


def parse_price(raw: Any) -> tuple[Decimal | None, str]:
    """Strict KRW parse: digits with optional thousands commas. Never maps missing to 0."""
    if raw is None:
        return None, "NULL"
    if not isinstance(raw, str):
        return None, "INVALID"
    if raw == "":
        return None, "EMPTY"
    if raw.strip() == "-":
        return None, "DASH"
    if not _PRICE_RE.fullmatch(raw):
        return None, "INVALID"
    try:
        return Decimal(raw.replace(",", "")), "VALID"
    except InvalidOperation:  # pragma: no cover - regex already guarantees a number
        return None, "INVALID"


def is_nonpositive_price(raw: Any) -> bool:
    """A readable number that is zero or negative (``"-"`` alone is the missing marker)."""
    if not isinstance(raw, str):
        return False
    digits = raw.removeprefix("-")
    if not _PRICE_RE.fullmatch(digits):
        return False
    return digits != raw or Decimal(digits.replace(",", "")) == 0


def parse_date(row: dict[str, Any], query: kp.RetailQuery) -> tuple[date | None, str]:
    """``yyyy`` + ``regday`` (``MM/DD``), strictly; must fall in the request fragment."""
    yyyy, regday = row.get("yyyy"), row.get("regday")
    if not (isinstance(yyyy, str) and _YYYY_RE.fullmatch(yyyy)):
        return None, "INVALID_DATE"
    if not (isinstance(regday, str) and _REGDAY_RE.fullmatch(regday)):
        return None, "INVALID_DATE"
    try:
        d = datetime.strptime(f"{yyyy}/{regday}", "%Y/%m/%d").date()
    except ValueError:
        return None, "INVALID_DATE"
    if not query.start_day <= d <= query.end_day:
        return d, "OUT_OF_REQUEST_RANGE"
    return d, "VALID"


@dataclass(frozen=True)
class RowRecord:
    query: PlannedQuery
    artifact: str
    index: int
    row_type: str
    src: dict[str, Any]
    extra: str
    obs_date: date | None
    date_status: str
    price: Decimal | None
    price_status: str
    unit: str
    unit_source: str
    unit_status: str
    identity_status: str
    market_code: str
    market_code_status: str

    def key(self) -> tuple[str, ...]:
        q = self.query.query
        return (
            self.query.item_key,
            q.country_code,
            q.item_category_code,
            q.item_code,
            q.kind_code,
            q.product_rank_code,
            "Y" if q.convert_kg else "N",
            self.unit,
            self.row_type,
            _src_str(self.src.get("countyname")),
            _src_str(self.src.get("marketname")),
            self.obs_date.isoformat() if self.obs_date else "",
        )


def _src_str(v: Any) -> str:
    """Source value for CSV: strings verbatim, null empty, other JSON types as compact JSON."""
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def build_row(
    pq: PlannedQuery, artifact: str, index: int, row: dict[str, Any], catalog: Catalog
) -> RowRecord:
    item = catalog.item(pq.item_key)
    region = catalog.region(pq.query.country_code)
    rtype = classify_row(row)
    d, dstat = parse_date(row, pq.query)
    price, pstat = parse_price(row.get("price"))
    # A source anomaly, not "no trade": never an observation, never merged with ``-``.
    if rtype == MARKET and is_nonpositive_price(row.get("price")):
        price, pstat = None, "NONPOSITIVE"
    extra = {k: row[k] for k in sorted(row) if k not in SOURCE_FIELDS}

    identity = "NOT_APPLICABLE"
    if rtype == MARKET:
        kindname = row.get("kindname")
        # A non-string kindname (number, bool, list, object) is unparseable, never coerced.
        m = _KINDNAME_RE.fullmatch(kindname) if isinstance(kindname, str) else None
        unit = m.group("unit") if m else ""
        unit_source = "KINDNAME"
        unit_status = "UNPARSEABLE" if not m else ("MATCH" if unit == item.unit else "MISMATCH")
        identity = (
            "MATCH"
            if m
            and m.group("kind") == item.kind_name
            and row.get("itemname") == item.item_name
            and row.get("countyname") == region.name
            else "MISMATCH"
        )
        code = region.market_code_for(row.get("marketname"))
        market_code = code or ""
        market_status = "OFFICIAL_TABLE" if code else "UNKNOWN"
    else:
        # Aggregate/other rows have null kindname: the unit is inherited from the request
        # (catalog) and flagged as such, never read from the source row.
        unit, unit_source, unit_status = item.unit, "INHERITED_FROM_REQUEST", "INHERITED"
        market_code, market_status = "", "NOT_APPLICABLE"
    return RowRecord(
        query=pq,
        artifact=artifact,
        index=index,
        row_type=rtype,
        src={k: row.get(k) for k in SOURCE_FIELDS},
        extra=json.dumps(extra, ensure_ascii=False, sort_keys=True) if extra else "",
        obs_date=d,
        date_status=dstat,
        price=price,
        price_status=pstat,
        unit=unit,
        unit_source=unit_source,
        unit_status=unit_status,
        identity_status=identity,
        market_code=market_code,
        market_code_status=market_status,
    )


def disposition(r: RowRecord) -> str:
    """Why a row is or is not an observation candidate (before duplicate handling)."""
    if r.row_type == OTHER:
        return "QUARANTINE_UNCLASSIFIED_ROW"
    if r.date_status != "VALID":
        return f"QUARANTINE_{r.date_status}"
    if r.unit_status in ("MISMATCH", "UNPARSEABLE"):
        return "QUARANTINE_UNIT_MISMATCH"
    if r.identity_status == "MISMATCH":
        return "QUARANTINE_IDENTITY_MISMATCH"
    if r.price_status == "INVALID":
        return "QUARANTINE_INVALID_PRICE"
    if r.price_status == "NONPOSITIVE":
        return "QUARANTINE_NONPOSITIVE_PRICE"
    if r.price is None:
        return "NULL_PRICE"  # kept in rows.csv with its reason; never 0
    return "CANDIDATE"


# --------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class Inputs:
    run: kc.Run
    rows: list[RowRecord]
    artifacts: list[dict[str, Any]]


def load_inputs(run: kc.Run) -> Inputs:
    """Rows of every validated DONE_000 artifact, in plan order then source order."""
    queries = run.checkpoint["queries"]
    rows: list[RowRecord] = []
    artifacts: list[dict[str, Any]] = []
    for pq in run.plan:
        st = queries[pq.query_id]
        entry: dict[str, Any] = {"query_id": pq.query_id, "state": st["state"]}
        if st["state"] in kc.DONE_STATES:
            done = st["completed"]
            path = run.raw_dir / kc._safe_name(done["artifact"])
            if not path.is_file() or kc.sha256_file(path) != done["sha256"]:
                raise kc.CollectError("COMPLETED_ARTIFACT_MISSING_OR_CHANGED")
            entry.update({"artifact": done["artifact"], "sha256": done["sha256"]})
            if st["state"] == kc.DONE_000:
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except ValueError:
                    raise kc.CollectError("COMPLETED_ARTIFACT_UNREADABLE") from None
                src_rows = kp.success_rows(payload)
                if kp.extract_source_code(payload) != "000" or src_rows is None:
                    raise kc.CollectError("COMPLETED_ARTIFACT_NOT_VALID_000")
                for i, row in enumerate(src_rows):
                    rows.append(build_row(pq, done["artifact"], i, dict(row), run.spec.catalog))
                entry["row_count"] = len(src_rows)
        artifacts.append(entry)
    return Inputs(run, rows, artifacts)


# --------------------------------------------------------------------------- derivation


@dataclass(frozen=True)
class Derived:
    dispositions: list[str]  # parallel to inputs.rows
    observations: list[dict[str, str]]


def derive(inputs: Inputs) -> Derived:
    disp = [disposition(r) for r in inputs.rows]
    groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, (r, d) in enumerate(zip(inputs.rows, disp, strict=True)):
        if d == "CANDIDATE":
            groups[r.key()].append(i)
    observations: list[dict[str, str]] = []
    for key in sorted(groups):
        idxs = groups[key]
        prices = {inputs.rows[i].price for i in idxs}
        if len(prices) > 1:
            for i in idxs:
                disp[i] = "QUARANTINE_CONFLICT"
            continue
        first = inputs.rows[idxs[0]]
        disp[idxs[0]] = "OBSERVATION"
        for i in idxs[1:]:
            disp[i] = "DUPLICATE_COLLAPSED"
        q = first.query.query
        observations.append(
            {  # keys in OBSERVATION_COLUMNS order
                "item_key": first.query.item_key,
                "country_code": q.country_code,
                "category_code": q.item_category_code,
                "item_code": q.item_code,
                "kind_code": q.kind_code,
                "rank_code": q.product_rank_code,
                "convert_kg_yn": "Y" if q.convert_kg else "N",
                "unit": first.unit,
                "unit_source": first.unit_source,
                "row_type": first.row_type,
                "county_name": _src_str(first.src["countyname"]),
                "market_name": _src_str(first.src["marketname"]),
                "market_code": first.market_code,
                "market_code_status": first.market_code_status,
                "obs_date": first.obs_date.isoformat() if first.obs_date else "",
                "price_krw": str(first.price),
                "price_raw": _src_str(first.src["price"]),
                "source_row_count": str(len(idxs)),
                "query_id": first.query.query_id,
                "source_artifact": first.artifact,
                "source_row_indexes": ";".join(str(inputs.rows[i].index) for i in idxs),
            }
        )
    return Derived(disp, observations)


OBSERVATION_COLUMNS = (
    "item_key", "country_code", "category_code", "item_code", "kind_code", "rank_code",
    "convert_kg_yn", "unit", "unit_source", "row_type", "county_name", "market_name",
    "market_code", "market_code_status", "obs_date", "price_krw", "price_raw",
    "source_row_count", "query_id", "source_artifact", "source_row_indexes",
)  # fmt: skip

ROW_COLUMNS = (
    "query_id", "item_key", "request_country_code", "request_category_code",
    "request_item_code", "request_kind_code", "request_rank_code", "request_convert_kg_yn",
    "request_start", "request_end", "source_artifact", "source_row_index", "row_type",
    *(f"src_{f}" for f in SOURCE_FIELDS), "src_extra_json", "obs_date", "date_status",
    "price_krw", "price_status", "unit", "unit_source", "unit_status", "identity_status",
    "market_code", "market_code_status", "disposition",
)  # fmt: skip


def row_dict(r: RowRecord, disp: str) -> dict[str, str]:
    q = r.query.query
    out = {
        "query_id": r.query.query_id,
        "item_key": r.query.item_key,
        "request_country_code": q.country_code,
        "request_category_code": q.item_category_code,
        "request_item_code": q.item_code,
        "request_kind_code": q.kind_code,
        "request_rank_code": q.product_rank_code,
        "request_convert_kg_yn": "Y" if q.convert_kg else "N",
        "request_start": q.start_day.isoformat(),
        "request_end": q.end_day.isoformat(),
        "source_artifact": r.artifact,
        "source_row_index": str(r.index),
        "row_type": r.row_type,
        "src_extra_json": r.extra,
        "obs_date": r.obs_date.isoformat() if r.obs_date else "",
        "date_status": r.date_status,
        "price_krw": "" if r.price is None else str(r.price),
        "price_status": r.price_status,
        "unit": r.unit,
        "unit_source": r.unit_source,
        "unit_status": r.unit_status,
        "identity_status": r.identity_status,
        "market_code": r.market_code,
        "market_code_status": r.market_code_status,
        "disposition": disp,
    }
    for f in SOURCE_FIELDS:
        out[f"src_{f}"] = _src_str(r.src[f])
    return out


# --------------------------------------------------------------------------- quality


def _days(a: date, b: date) -> list[date]:
    return [a + timedelta(days=i) for i in range((b - a).days + 1)]


def _ratio(n: int, d: int) -> str | None:
    if d == 0:
        return None
    return str((Decimal(n) / Decimal(d)).quantize(Decimal("0.0001")))


def _season(month: int) -> str:
    # Meteorological seasons (descriptive grouping only).
    return {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM"}.get(
        month, "JJA" if month in (6, 7, 8) else "SON"
    )


def day_status(run: kc.Run) -> dict[tuple[str, str], dict[date, str]]:
    """Per (item_key, region) day classification from request states.

    ACQUIRED (000 fragment), SOURCE_NO_DATA (001 fragment), NOT_ACQUIRED (pending,
    deferred, failed). A day without a row inside an ACQUIRED fragment is MISSING
    (unexplained) - it does not prove CLOSED or NO_TRADE.
    """
    out: dict[tuple[str, str], dict[date, str]] = defaultdict(dict)
    for pq in run.plan:
        state = run.checkpoint["queries"][pq.query_id]["state"]
        label = {kc.DONE_000: "ACQUIRED", kc.DONE_001: "SOURCE_NO_DATA"}.get(state, "NOT_ACQUIRED")
        for d in _days(pq.query.start_day, pq.query.end_day):
            out[(pq.item_key, pq.query.country_code)][d] = label
    return out


QUALITY_COLUMNS = (
    "item_key", "country_code", "category_code", "item_code", "kind_code", "rank_code",
    "unit", "unit_source", "row_type", "county_name", "market_name", "market_code",
    "raw_rows", "valid_observations", "duplicate_rows_collapsed", "distinct_valid_dates",
    "first_valid_date", "last_valid_date", "quarantined_rows", "rows_with_field_issues",
    "null_price_rows", "invalid_price_rows", "invalid_date_rows", "out_of_range_rows",
    "conflict_rows", "unit_mismatch_rows", "identity_mismatch_rows",
    "zero_price_observations", "period_calendar_days",
    "acquired_calendar_days", "source_no_data_days", "not_acquired_days",
    "missing_days_in_acquired", "longest_missing_run_days", "longest_missing_run_start",
    "calendar_coverage_of_acquired", "weekdays_in_acquired", "valid_dates_on_weekdays",
    "valid_dates_on_weekends", "valid_dates_by_year", "valid_dates_by_season",
)  # fmt: skip


NULL_PRICE_STATUSES = frozenset({"NULL", "EMPTY", "DASH"})


def field_issues(r: RowRecord) -> dict[str, bool]:
    """Independent per-field flags of one row. A row may carry several at once.

    ``unit_mismatch`` covers MISMATCH and UNPARSEABLE units; an unparseable kindname also
    makes the identity unverifiable, so it raises both ``unit_mismatch`` and
    ``identity_mismatch``. ``null_price`` is informative (null/empty/dash, never 0), not a
    field error.
    """
    return {
        "invalid_date": r.date_status == "INVALID_DATE",
        "out_of_range": r.date_status == "OUT_OF_REQUEST_RANGE",
        "invalid_price": r.price_status in ("INVALID", "NONPOSITIVE"),
        "null_price": r.price_status in NULL_PRICE_STATUSES,
        "unit_mismatch": r.unit_status in ("MISMATCH", "UNPARSEABLE"),
        "identity_mismatch": r.identity_status == "MISMATCH",
    }


_ERROR_FLAGS = ("invalid_date", "out_of_range", "invalid_price", "unit_mismatch",
                "identity_mismatch")  # fmt: skip


def _longest_missing_run(acquired: list[date], valid: set[date]) -> tuple[int, date | None]:
    """Longest run of consecutive acquired calendar days without a valid observation."""
    longest, longest_start = 0, None
    cur, cur_start, prev = 0, None, None
    for d in acquired:
        if d in valid:
            cur = 0
        else:
            if cur and prev == d - timedelta(days=1):
                cur += 1
            else:
                cur, cur_start = 1, d
            if cur > longest:
                longest, longest_start = cur, cur_start
        prev = d
    return longest, longest_start


def quality(inputs: Inputs, derived: Derived) -> list[dict[str, Any]]:
    spec = inputs.run.spec
    period_days = (spec.end - spec.start).days + 1
    dstat = day_status(inputs.run)
    groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, r in enumerate(inputs.rows):
        q = r.query.query
        gkey = (
            r.query.item_key, q.country_code, q.item_category_code, q.item_code,
            q.kind_code, q.product_rank_code, r.unit, r.unit_source, r.row_type,
            _src_str(r.src["countyname"]), _src_str(r.src["marketname"]), r.market_code,
        )  # fmt: skip
        groups[gkey].append(i)

    out: list[dict[str, Any]] = []
    for gkey in sorted(groups):
        idxs = groups[gkey]
        disp = Counter(derived.dispositions[i] for i in idxs)
        flags = [field_issues(inputs.rows[i]) for i in idxs]
        flag_count = Counter(k for f in flags for k, v in f.items() if v)
        obs = [inputs.rows[i] for i in idxs if derived.dispositions[i] == "OBSERVATION"]
        valid_dates = sorted({r.obs_date for r in obs if r.obs_date})
        days = dstat[(gkey[0], gkey[1])]
        acquired = sorted(d for d, s in days.items() if s == "ACQUIRED")
        vset = set(valid_dates)
        longest, longest_start = _longest_missing_run(acquired, vset)
        out.append(
            {
                **dict(zip(QUALITY_COLUMNS[:12], gkey, strict=True)),
                "raw_rows": len(idxs),
                "valid_observations": len(obs),
                "duplicate_rows_collapsed": disp["DUPLICATE_COLLAPSED"],
                "distinct_valid_dates": len(valid_dates),
                "first_valid_date": valid_dates[0].isoformat() if valid_dates else None,
                "last_valid_date": valid_dates[-1].isoformat() if valid_dates else None,
                # Unique rows (each row counted once, whatever its reasons).
                "quarantined_rows": sum(n for k, n in disp.items() if k.startswith("QUARANTINE_")),
                "rows_with_field_issues": sum(1 for f in flags if any(f[k] for k in _ERROR_FLAGS)),
                # Independent per-field counts: overlapping, do not sum them as rows.
                "null_price_rows": flag_count["null_price"],
                "invalid_price_rows": flag_count["invalid_price"],
                "invalid_date_rows": flag_count["invalid_date"],
                "out_of_range_rows": flag_count["out_of_range"],
                "unit_mismatch_rows": flag_count["unit_mismatch"],
                "identity_mismatch_rows": flag_count["identity_mismatch"],
                # Cross-row outcomes (disposition-based).
                "conflict_rows": disp["QUARANTINE_CONFLICT"],
                "zero_price_observations": sum(1 for r in obs if r.price == 0),
                "period_calendar_days": period_days,
                "acquired_calendar_days": len(acquired),
                "source_no_data_days": sum(1 for s in days.values() if s == "SOURCE_NO_DATA"),
                "not_acquired_days": sum(1 for s in days.values() if s == "NOT_ACQUIRED"),
                "missing_days_in_acquired": sum(1 for d in acquired if d not in vset),
                "longest_missing_run_days": longest,
                "longest_missing_run_start": longest_start.isoformat() if longest_start else None,
                "calendar_coverage_of_acquired": _ratio(len(valid_dates), len(acquired)),
                "weekdays_in_acquired": sum(1 for d in acquired if d.weekday() < 5),
                "valid_dates_on_weekdays": sum(1 for d in valid_dates if d.weekday() < 5),
                "valid_dates_on_weekends": sum(1 for d in valid_dates if d.weekday() >= 5),
                "valid_dates_by_year": dict(
                    sorted(Counter(str(d.year) for d in valid_dates).items())
                ),
                "valid_dates_by_season": dict(
                    sorted(Counter(_season(d.month) for d in valid_dates).items())
                ),
            }
        )
    return out


def request_summary(inputs: Inputs) -> list[dict[str, Any]]:
    by: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for pq in inputs.run.plan:
        by[(pq.item_key, pq.query.country_code)][
            inputs.run.checkpoint["queries"][pq.query_id]["state"]
        ] += 1
    return [
        {"item_key": k[0], "country_code": k[1], **{s: c[s] for s in kc.STATES}}
        for k, c in sorted(by.items())
    ]


# --------------------------------------------------------------------------- writing


def _csv_text(columns: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(columns), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: _cell(r.get(c)) for c in columns})
    return buf.getvalue()


def _cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return str(v)


def _markdown(run: kc.Run, req: list[dict[str, Any]], qual: list[dict[str, Any]]) -> str:
    m = run.manifest
    lines = [
        f"# KAMIS sample quality report: {m['run_id']}",
        "",
        "Descriptive measurements only. No pass/fail thresholds, imputation or outlier removal.",
        "",
        f"- Source: KAMIS `{kp.ACTION}` RETAIL, KRW, `p_convert_kg_yn=N`",
        f"- Frozen period: {m['period']['start']} .. {m['period']['end']}",
        f"- Catalog: `{m['catalog']['catalog_id']}` sha256 `{m['catalog']['sha256']}`"
        " (provisional sample; not final supported items)",
        f"- Run fingerprint: `{m['run_fingerprint']}`",
        "",
        "Notes:",
        "- `SOURCE_AVERAGE` (평균) and `SOURCE_NORMAL_YEAR` (평년) rows are source aggregates,"
        " not market observations; their official definition/rounding is unverified.",
        "- `calendar_coverage_of_acquired` = distinct valid dates / calendar days inside"
        " fragments that returned 000. Weekday counts are descriptive; official survey days"
        " are unknown, so weekends are not marked CLOSED and absent dates are MISSING, not"
        " NO_TRADE.",
        "- `SOURCE_NO_DATA` days come from 001 responses; `NOT_ACQUIRED` days are requests"
        " not completed (pending, deferred or failed) and are not source gaps.",
        "- One kind/grade per item is a seasonal slice; limited coverage here does not show"
        " that the crop is unsupported.",
        "- `quarantined` and `field issues` count unique rows. The per-field counts in"
        " quality.csv/json (`invalid_date_rows`, `invalid_price_rows`, `out_of_range_rows`,"
        " `unit_mismatch_rows`, `identity_mismatch_rows`, `null_price_rows`) are independent"
        " and overlap: one row can raise several, so they must not be summed as rows. An"
        " unparseable kindname raises both unit and identity mismatch. `conflict` rows are"
        " quarantined; `null` rows (null/empty/`-` price, never 0) are kept in rows.csv.",
        "",
        "## Requests by item and region",
        "",
        "| item | region | " + " | ".join(kc.STATES) + " |",
        "| --- | --- | " + " | ".join("---" for _ in kc.STATES) + " |",
    ]
    for r in req:
        cells = " | ".join(str(r[s]) for s in kc.STATES)
        lines.append(f"| {r['item_key']} | {r['country_code']} | {cells} |")
    lines += [
        "",
        "## Series (item / region / row type / market)",
        "",
        "| item | region | unit | row type | county | market | raw | valid | dates | first |"
        " last | null | quarantined | field issues | conflict | coverage | longest gap |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
        " --- | --- | --- |",
    ]
    for q in qual:
        lines.append(
            f"| {q['item_key']} | {q['country_code']} | {q['unit']} | {q['row_type']} |"
            f" {q['county_name']} | {q['market_name'] or '-'} | {q['raw_rows']} |"
            f" {q['valid_observations']} | {q['distinct_valid_dates']} |"
            f" {q['first_valid_date'] or '-'} | {q['last_valid_date'] or '-'} |"
            f" {q['null_price_rows']} | {q['quarantined_rows']} |"
            f" {q['rows_with_field_issues']} | {q['conflict_rows']} |"
            f" {q['calendar_coverage_of_acquired'] or '-'} | {q['longest_missing_run_days']} |"
        )
    return "\n".join(lines) + "\n"


def implementation_identity() -> dict[str, Any]:
    """Deterministic identity of the code that produced the derived outputs.

    SHA-256 of each normalization module (line endings normalized to LF, so a CRLF checkout
    hashes the same) plus the source git revision/dirty flag of this checkout. Separate from
    ``collection_code`` (the revision that created the run). No timestamps.
    """
    modules: dict[str, str] = {}
    for path in IMPLEMENTATION_MODULES:
        try:
            data = path.read_bytes().replace(b"\r\n", b"\n")
        except OSError:
            modules[path.name] = "unreadable"
            continue
        modules[path.name] = hashlib.sha256(data).hexdigest()
    return {
        "package_version": __version__,
        "normalize_schema": NORMALIZE_SCHEMA,
        "modules_sha256": dict(sorted(modules.items())),
        "source": kc.git_info(),
    }


def build_outputs(run: kc.Run, processed_dir: Path, reports_dir: Path) -> dict[str, str]:
    """Regenerate every derived output from the run's validated artifacts.

    Returns ``{relative output name: sha256}``. Deterministic for a given run state.
    """
    inputs = load_inputs(run)
    derived = derive(inputs)
    rows = [row_dict(r, d) for r, d in zip(inputs.rows, derived.dispositions, strict=True)]
    quarantine = [r for r in rows if r["disposition"].startswith("QUARANTINE_")]
    req = request_summary(inputs)
    qual = quality(inputs, derived)

    texts = {
        "processed/rows.csv": _csv_text(ROW_COLUMNS, rows),
        "processed/observations.csv": _csv_text(OBSERVATION_COLUMNS, derived.observations),
        "processed/quarantine.csv": _csv_text(ROW_COLUMNS, quarantine),
        "reports/quality.csv": _csv_text(QUALITY_COLUMNS, qual),
        "reports/quality.json": json.dumps(
            {
                "normalize_schema": NORMALIZE_SCHEMA,
                "run_id": run.manifest["run_id"],
                "run_fingerprint": run.fingerprint,
                "requests": req,
                "series": qual,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        "reports/quality.md": _markdown(run, req, qual),
    }
    checksums = {
        name: hashlib.sha256(t.encode("utf-8")).hexdigest() for name, t in sorted(texts.items())
    }
    metadata = {
        "normalize_schema": NORMALIZE_SCHEMA,
        "code_version": __version__,
        "implementation": implementation_identity(),
        "collection_code": run.manifest.get("code"),
        "run_id": run.manifest["run_id"],
        "run_fingerprint": run.fingerprint,
        "period": run.manifest["period"],
        "catalog": run.manifest["catalog"],
        "inputs": inputs.artifacts,
        "counts": {
            "source_rows": len(rows),
            "observations": len(derived.observations),
            "quarantined_rows": len(quarantine),
            "dispositions": dict(sorted(Counter(derived.dispositions).items())),
        },
        "outputs": checksums,
    }
    texts["processed/sample_metadata.json"] = (
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    checksums["processed/sample_metadata.json"] = hashlib.sha256(
        texts["processed/sample_metadata.json"].encode("utf-8")
    ).hexdigest()

    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        base, fname = name.split("/", 1)
        kc.write_atomic((processed_dir if base == "processed" else reports_dir) / fname, text)
    return checksums
