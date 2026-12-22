"""Audit export of the region daily aggregates of one frozen MARKET snapshot (SCRUM-71).

A readable view of what :func:`region_daily.aggregate` computes, for cross-checking a load.
It is **not** a production actual feed and the current BE loader does not read it (BE
aggregates ``market_rows.csv`` itself). The output contains prices: keep it in git-ignored
directories.
"""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from fractions import Fraction
from typing import Any

from agrihungry_ml.models.backtest import Snapshot
from agrihungry_ml.preprocessing.region_daily import RULE_VERSION, AggregationError, aggregate

EXPORT_SCHEMA = 1
EXPORT_ID = "scrum71-region-daily-audit-v1"

_SCALE_DIGITS = 4
_MAX_SCALED = 10**14 - 1  # BE DECIMAL(14,4)

SEMANTICS = {
    "price": "exact median of VALID market prices as a decimal string with 4 places; never "
    "rounded; null when status is MISSING",
    "TRADED": "at least one VALID market on that date",
    "MISSING": "source rows exist for that date and all of them are '-'; never 0",
    "absent_date": "no source row: no entry. Not a holiday, no-trade or failure claim",
    "COLLECTION_FAILED": "never emitted; a frozen snapshot only comes from a completed run",
    "dates": "KAMIS survey dates (KST calendar dates) as given by the source",
}


def exact_decimal(price: Fraction) -> str:
    """``price`` as an exact 4-place decimal string, or refuse. No rounding, no float."""
    scaled = price * 10**_SCALE_DIGITS
    if scaled.denominator != 1:
        raise AggregationError("PRICE_EXCEEDS_SCALE")
    if abs(scaled.numerator) > _MAX_SCALED:
        raise AggregationError("PRICE_OUT_OF_RANGE")
    return format(Decimal(scaled.numerator).scaleb(-_SCALE_DIGITS), "f")


def build_export(snapshot: Snapshot) -> dict[str, Any]:
    """Deterministic export of ``snapshot`` (already checksum-verified by the caller's load)."""
    rows: list[dict[str, Any]] = []
    for key, aggregates in sorted(aggregate(snapshot.rows).items()):
        for a in aggregates:
            rows.append(
                {
                    "source_region_code": key.country_code,
                    "category_code": key.category_code,
                    "product_code": key.item_code,
                    "variety_code": key.kind_code,
                    "grade_code": key.rank_code,
                    "unit": key.unit,
                    "price_date": a.obs_date.isoformat(),
                    "status": a.status,
                    "price": None if a.price is None else exact_decimal(a.price),
                    "valid_market_count": a.valid_market_count,
                    "missing_market_count": a.dash_count,
                    "unknown_valid_count": a.unknown_valid_count,
                    "valid_markets": [
                        {
                            "source_market_name": m.name,
                            "market_code": m.code or None,
                            "code_status": m.code_status,
                        }
                        for m in a.markets
                    ],
                }
            )
    return {
        "export_schema": EXPORT_SCHEMA,
        "export_id": EXPORT_ID,
        "rule_version": RULE_VERSION,
        "source": {
            "snapshot_id": snapshot.snapshot_id,
            "file_sha256": snapshot.file_sha256,
            "market_rows": len(snapshot.rows),
        },
        "semantics": SEMANTICS,
        "counts": {
            "rows": len(rows),
            "by_status": dict(sorted(Counter(r["status"] for r in rows).items())),
        },
        "rows": rows,
    }
