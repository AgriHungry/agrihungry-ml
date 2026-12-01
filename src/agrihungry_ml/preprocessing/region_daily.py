"""Provisional region daily aggregate from the frozen MARKET sample (offline, read-only).

Rule ``REGION_MEDIAN_V1_PROVISIONAL`` (SCRUM-66 draft section 8.4, Notion D18 status
"결정완료(변경 가능)" on 2026-11-30 — changeable, not final):

* group key: region (country code) + item identity (category/item/kind=variety/rank=grade)
  + unit text. Different units are different series and are never mixed.
* value: exact median of ``VALID`` market prices of that key and date. Markets whose code is
  ``UNKNOWN`` are included as their own market (never merged with another market).
* ``DASH`` (``-``/null) rows are counted, never turned into 0 and never enter the median.
  If every market row of a date is ``DASH`` the aggregate has ``price=None`` and status
  ``MISSING``.
* a date without any source row produces **no** aggregate (no invented calendar status).
* only rows the upstream normalizer accepted enter the aggregate: ``OBSERVATION`` (a VALID
  price) and ``NULL_PRICE`` (``-``). ``market_rows.csv`` keeps every in-range MARKET row with
  its disposition, so quarantined rows (identity/unit mismatch, conflicting duplicates,
  invalid price) or collapsed duplicates are refused instead of silently entering a median.

The value is an empirical median over whichever markets reported that day. The market set
changes over time, so the series is *not* a literal transaction price of one market.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from fractions import Fraction

RULE_VERSION = "REGION_MEDIAN_V1_PROVISIONAL"
STATUS_TRADED = "TRADED"
STATUS_MISSING = "MISSING"

REQUIRED_COLUMNS = (
    "item_key",
    "request_country_code",
    "request_category_code",
    "request_item_code",
    "request_kind_code",
    "request_rank_code",
    "unit",
    "row_type",
    "date_status",
    "obs_date",
    "src_marketname",
    "market_code",
    "market_code_status",
    "price_status",
    "price_krw",
    "disposition",
)
# kamis_quality dispositions this rule accepts, with the price status each one must carry.
ACCEPTED_DISPOSITIONS = {"OBSERVATION": "VALID", "NULL_PRICE": "DASH"}


class AggregationError(ValueError):
    """Input violates the frozen-sample invariants; nothing is silently repaired."""


@dataclass(frozen=True, order=True)
class SeriesKey:
    item_key: str
    country_code: str
    category_code: str
    item_code: str
    kind_code: str
    rank_code: str
    unit: str

    def label(self) -> str:
        return (
            f"{self.item_key}/{self.country_code}/{self.category_code}-{self.item_code}-"
            f"{self.kind_code}/rank{self.rank_code}/{self.unit}"
        )


@dataclass(frozen=True, order=True)
class MarketId:
    name: str
    code: str
    code_status: str  # OFFICIAL_TABLE or UNKNOWN; UNKNOWN keeps an empty code


@dataclass(frozen=True)
class DailyAggregate:
    key: SeriesKey
    obs_date: date
    price: Fraction | None  # exact median; None when no VALID market
    status: str
    valid_market_count: int
    dash_count: int
    unknown_valid_count: int
    markets: tuple[MarketId, ...]  # VALID markets used, sorted

    @property
    def price_float(self) -> float | None:
        return None if self.price is None else float(self.price)


def exact_median(values: Iterable[int]) -> Fraction:
    ordered = sorted(values)
    if not ordered:
        raise AggregationError("EMPTY_MEDIAN")
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return Fraction(ordered[mid])
    return Fraction(ordered[mid - 1] + ordered[mid], 2)


def _key(row: Mapping[str, str]) -> SeriesKey:
    unit = row["unit"].strip()
    if not unit:
        raise AggregationError("EMPTY_UNIT")
    return SeriesKey(
        item_key=row["item_key"],
        country_code=row["request_country_code"],
        category_code=row["request_category_code"],
        item_code=row["request_item_code"],
        kind_code=row["request_kind_code"],
        rank_code=row["request_rank_code"],
        unit=unit,
    )


def _market(row: Mapping[str, str]) -> MarketId:
    status = row["market_code_status"]
    if status not in ("OFFICIAL_TABLE", "UNKNOWN"):
        raise AggregationError(f"BAD_MARKET_CODE_STATUS:{status}")
    if status == "UNKNOWN" and row["market_code"]:
        raise AggregationError("UNKNOWN_MARKET_WITH_CODE")
    return MarketId(name=row["src_marketname"], code=row["market_code"], code_status=status)


def aggregate(rows: Iterable[Mapping[str, str]]) -> dict[SeriesKey, list[DailyAggregate]]:
    """Aggregate frozen ``market_rows.csv`` rows into per-series daily aggregates.

    Raises :class:`AggregationError` on any invariant violation (non-MARKET row, date outside
    the request fragment, a disposition other than ``OBSERVATION``/``NULL_PRICE`` or one that
    disagrees with the price status, a VALID row without a positive integer price, a DASH row
    with a price, unknown price status, or two rows for the same series/date/market).
    """
    cells: dict[tuple[SeriesKey, date], dict[MarketId, int | None]] = defaultdict(dict)
    for row in rows:
        missing = [c for c in REQUIRED_COLUMNS if c not in row]
        if missing:
            raise AggregationError("MISSING_COLUMNS:" + ",".join(missing))
        if row["row_type"] != "MARKET":
            raise AggregationError(f"NOT_MARKET_ROW:{row['row_type']}")
        if row["date_status"] != "VALID":
            raise AggregationError(f"DATE_NOT_VALID:{row['date_status']}")
        disp = row["disposition"]
        if disp not in ACCEPTED_DISPOSITIONS:
            raise AggregationError(f"NOT_ACCEPTED_DISPOSITION:{disp}")
        key = _key(row)
        day = date.fromisoformat(row["obs_date"])
        market = _market(row)
        status = row["price_status"]
        if status in ("VALID", "DASH") and status != ACCEPTED_DISPOSITIONS[disp]:
            raise AggregationError(f"DISPOSITION_PRICE_STATUS_MISMATCH:{disp}:{status}")
        raw = row["price_krw"].strip()
        value: int | None
        if status == "VALID":
            if not raw.isdigit():
                raise AggregationError("VALID_WITHOUT_INTEGER_PRICE")
            value = int(raw)
            if value <= 0:
                # 0 is never a missing marker (SCRUM-66 10.2); refuse instead of guessing.
                raise AggregationError("NONPOSITIVE_PRICE")
        elif status == "DASH":
            if raw:
                raise AggregationError("DASH_WITH_PRICE")
            value = None
        else:
            raise AggregationError(f"UNKNOWN_PRICE_STATUS:{status}")
        cell = cells[(key, day)]
        if market in cell:
            raise AggregationError(f"DUPLICATE_MARKET_DAY:{key.label()}:{day}")
        cell[market] = value

    out: dict[SeriesKey, list[DailyAggregate]] = defaultdict(list)
    for (key, day), cell in sorted(cells.items()):
        valid = {m: v for m, v in cell.items() if v is not None}
        dash = len(cell) - len(valid)
        if valid:
            agg = DailyAggregate(
                key=key,
                obs_date=day,
                price=exact_median(valid.values()),
                status=STATUS_TRADED,
                valid_market_count=len(valid),
                dash_count=dash,
                unknown_valid_count=sum(1 for m in valid if m.code_status == "UNKNOWN"),
                markets=tuple(sorted(valid)),
            )
        else:
            agg = DailyAggregate(
                key=key,
                obs_date=day,
                price=None,
                status=STATUS_MISSING,
                valid_market_count=0,
                dash_count=dash,
                unknown_valid_count=0,
                markets=(),
            )
        out[key].append(agg)
    return dict(out)
