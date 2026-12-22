"""Checked-in KAMIS sample catalog and the deterministic request plan built from it.

The catalog (``config/kamis_sample_catalog.json``) holds only non-secret, officially
verified codes (KAMIS 품목 및 등급 코드표). It is a provisional exploration sample, not the
final list of supported items, and it carries no product ``itemId`` values.

The plan is a pure function of (catalog, start, end, filters): every query is identified
by :func:`kamis_probe.request_digest` over its full non-secret parameters, periods are split
into inclusive fragments with no gap or overlap, each fragment is at most
:data:`MAX_FRAGMENT_DAYS` long and lies inside one calendar year (so the response ``yyyy``
never has to be guessed across a year boundary).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from agrihungry_ml.collection.kamis_probe import (
    ACTION,
    MAX_PERIOD_DAYS,
    ProbeError,
    RetailQuery,
    request_digest,
)

CATALOG_SCHEMA = 1
PLAN_SCHEMA = 1
# Project-chosen bound (<= official "max 1 year"); same bound as the probe.
MAX_FRAGMENT_DAYS = MAX_PERIOD_DAYS
VERIFIED = "OFFICIAL_CODE_TABLE"
# SCRUM-115 research catalogs: codes confirmed by a live probe whose response item/kind names match.
VERIFIED_LIVE_NAMES = "LIVE_PROBE_NAME_CONFIRMED"

_CODE_RE = re.compile(r"^\d{2,4}$")
_MARKET_CODE_RE = re.compile(r"^\d{7}$")
_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class CatalogError(ProbeError):
    """Catalog/plan validation failure with a fixed, non-sensitive code."""


@dataclass(frozen=True)
class Market:
    market_code: str
    name: str
    market_type: str


@dataclass(frozen=True)
class Region:
    country_code: str
    name: str
    markets: tuple[Market, ...]

    def market_code_for(self, market_name: str | None) -> str | None:
        """Official market code for a response ``marketname`` in this region, if listed."""
        for m in self.markets:
            if m.name == market_name:
                return m.market_code
        return None


@dataclass(frozen=True)
class CatalogItem:
    key: str
    category_code: str
    item_code: str
    item_name: str
    kind_code: str
    kind_name: str
    rank_code: str
    unit: str
    # Service target (``items[].service`` in the catalog): the single definition of which item x
    # region combinations ``kamis-daily`` collects by default and ``service-forecast`` forecasts.
    service: bool = False
    excluded_regions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Catalog:
    catalog_id: str
    regions: tuple[Region, ...]
    items: tuple[CatalogItem, ...]
    sha256: str  # canonical-JSON digest (independent of whitespace/line endings)

    def region(self, code: str) -> Region:
        for r in self.regions:
            if r.country_code == code:
                return r
        raise CatalogError("UNKNOWN_REGION")

    def item(self, key: str) -> CatalogItem:
        for i in self.items:
            if i.key == key:
                return i
        raise CatalogError("UNKNOWN_ITEM")

    def service_items(self) -> tuple[CatalogItem, ...]:
        return tuple(i for i in self.items if i.service)

    def service_combinations(self) -> list[tuple[CatalogItem, Region]]:
        """Service item x region pairs (catalog order) without each item's excluded regions."""
        return [
            (i, r)
            for i in self.service_items()
            for r in self.regions
            if r.country_code not in i.excluded_regions
        ]


def canonical_sha256(obj: Any) -> str:
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _code(value: Any, error: str, pattern: re.Pattern[str] = _CODE_RE) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise CatalogError(error)
    return value


def _text(value: Any, error: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CatalogError(error)
    return value


def _service(raw: Any, region_codes: set[str]) -> tuple[bool, tuple[str, ...]]:
    """``items[].service``: absent = not a service item; else its excluded regions."""
    if raw is None:
        return False, ()
    excluded = raw.get("excluded_regions") if isinstance(raw, dict) else None
    if (
        not isinstance(excluded, list)
        or not all(isinstance(c, str) and c in region_codes for c in excluded)
        or len(set(excluded)) != len(excluded)
        or len(excluded) >= len(region_codes)
    ):
        raise CatalogError("CATALOG_SERVICE_INVALID")
    return True, tuple(sorted(excluded))


def parse_catalog(raw: Any) -> Catalog:
    """Validate a parsed catalog document. Errors are fixed codes only."""
    if not isinstance(raw, dict) or raw.get("catalog_schema") != CATALOG_SCHEMA:
        raise CatalogError("CATALOG_SCHEMA_UNSUPPORTED")
    source = raw.get("source")
    if not isinstance(source, dict) or (
        source.get("name"),
        source.get("action"),
        source.get("price_type"),
        source.get("currency"),
        source.get("convert_kg_yn"),
    ) != ("KAMIS", ACTION, "RETAIL", "KRW", "N"):
        raise CatalogError("CATALOG_SOURCE_MISMATCH")
    table = raw.get("code_table")
    if not isinstance(table, dict) or not _SHA_RE.fullmatch(str(table.get("sha256", ""))):
        raise CatalogError("CATALOG_CODE_TABLE_PROVENANCE_MISSING")

    regions: list[Region] = []
    for r in raw.get("regions") or []:
        if not isinstance(r, dict):
            raise CatalogError("CATALOG_REGION_INVALID")
        markets: list[Market] = []
        for m in r.get("markets") or []:
            if not isinstance(m, dict):
                raise CatalogError("CATALOG_MARKET_INVALID")
            markets.append(
                Market(
                    _code(m.get("market_code"), "CATALOG_MARKET_CODE_INVALID", _MARKET_CODE_RE),
                    _text(m.get("name"), "CATALOG_MARKET_NAME_INVALID"),
                    _text(m.get("market_type"), "CATALOG_MARKET_TYPE_INVALID"),
                )
            )
        if len({m.name for m in markets}) != len(markets):
            raise CatalogError("CATALOG_DUPLICATE_MARKET_NAME")
        if len({m.market_code for m in markets}) != len(markets):
            raise CatalogError("CATALOG_DUPLICATE_MARKET_CODE")
        regions.append(
            Region(
                _code(r.get("country_code"), "CATALOG_REGION_CODE_INVALID"),
                _text(r.get("name"), "CATALOG_REGION_NAME_INVALID"),
                tuple(markets),
            )
        )
    if not regions:
        raise CatalogError("CATALOG_NO_REGIONS")
    if len({r.country_code for r in regions}) != len(regions):
        raise CatalogError("CATALOG_DUPLICATE_REGION")

    items: list[CatalogItem] = []
    for i in raw.get("items") or []:
        if not isinstance(i, dict):
            raise CatalogError("CATALOG_ITEM_INVALID")
        if i.get("verification") not in (VERIFIED, VERIFIED_LIVE_NAMES):
            # Only codes read from the official table may be planned; never guess codes.
            raise CatalogError("CATALOG_ITEM_NOT_VERIFIED")
        service, excluded = _service(i.get("service"), {r.country_code for r in regions})
        item = CatalogItem(
            service=service,
            excluded_regions=excluded,
            key=_code(i.get("key"), "CATALOG_ITEM_KEY_INVALID", _KEY_RE),
            category_code=_code(i.get("category_code"), "CATALOG_CATEGORY_CODE_INVALID"),
            item_code=_code(i.get("item_code"), "CATALOG_ITEM_CODE_INVALID"),
            item_name=_text(i.get("item_name"), "CATALOG_ITEM_NAME_INVALID"),
            kind_code=_code(i.get("kind_code"), "CATALOG_KIND_CODE_INVALID"),
            kind_name=_text(i.get("kind_name"), "CATALOG_KIND_NAME_INVALID"),
            rank_code=_code(i.get("rank_code"), "CATALOG_RANK_CODE_INVALID"),
            unit=_text(i.get("unit"), "CATALOG_UNIT_INVALID"),
        )
        allowed = i.get("retail_ranks_in_table")
        if not isinstance(allowed, list) or item.rank_code not in allowed:
            raise CatalogError("CATALOG_RANK_NOT_IN_TABLE")
        items.append(item)
    if not items:
        raise CatalogError("CATALOG_NO_ITEMS")
    if len({i.key for i in items}) != len(items):
        raise CatalogError("CATALOG_DUPLICATE_ITEM_KEY")
    combos = {(i.category_code, i.item_code, i.kind_code, i.rank_code) for i in items}
    if len(combos) != len(items):
        raise CatalogError("CATALOG_DUPLICATE_ITEM_SPEC")
    served = [i.item_code for i in items if i.service]
    if len(set(served)) != len(served):
        # service-forecast identifies a service item by its product (item) code alone.
        raise CatalogError("CATALOG_SERVICE_PRODUCT_CODE_NOT_UNIQUE")

    return Catalog(
        catalog_id=_text(raw.get("catalog_id"), "CATALOG_ID_INVALID"),
        regions=tuple(regions),
        items=tuple(items),
        sha256=canonical_sha256(raw),
    )


def load_catalog(path: Path) -> Catalog:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CatalogError("CATALOG_NOT_FOUND") from None
    except (OSError, ValueError):
        raise CatalogError("CATALOG_UNREADABLE") from None
    return parse_catalog(raw)


# --------------------------------------------------------------------------- periods


def split_period(start: date, end: date) -> list[tuple[date, date]]:
    """Inclusive fragments covering ``start..end`` exactly, no gap or overlap.

    Each fragment stays inside one calendar year and spans at most
    :data:`MAX_FRAGMENT_DAYS` days, so a full leap year becomes 365 days + 1 day.
    """
    if end < start:
        raise CatalogError("INVALID_PERIOD_ORDER")
    out: list[tuple[date, date]] = []
    cur = start
    while cur <= end:
        year_end = date(cur.year, 12, 31)
        frag_end = min(end, year_end, cur + timedelta(days=MAX_FRAGMENT_DAYS - 1))
        out.append((cur, frag_end))
        cur = frag_end + timedelta(days=1)
    return out


# --------------------------------------------------------------------------- plan


@dataclass(frozen=True)
class PlannedQuery:
    query_id: str  # request_digest over all non-secret parameters
    item_key: str
    query: RetailQuery

    def record(self) -> dict[str, Any]:
        return {"query_id": self.query_id, "item_key": self.item_key, **self.query.params()}


def _select(values: Sequence[str] | None, known: Sequence[str], error: str) -> list[str]:
    if values is None:
        return list(known)
    if len(set(values)) != len(values):
        raise CatalogError(f"DUPLICATE_{error}")
    for v in values:
        if v not in known:
            raise CatalogError(f"UNKNOWN_{error}")
    # Keep catalog order, independent of the order given on the command line.
    return [k for k in known if k in values]


def build_plan(
    catalog: Catalog,
    start: date,
    end: date,
    *,
    regions: Sequence[str] | None = None,
    items: Sequence[str] | None = None,
    service_only: bool = False,
) -> list[PlannedQuery]:
    """Deterministic plan: catalog item order x catalog region order x fragment order.

    With ``service_only`` the plan covers the catalog's service combinations only: ``items``
    (default: every service item) must be service items, and excluded regions are skipped.
    """
    region_codes = _select(regions, [r.country_code for r in catalog.regions], "REGION")
    known = catalog.service_items() if service_only else catalog.items
    if not known:
        raise CatalogError("CATALOG_NO_SERVICE_ITEMS")
    item_keys = _select(items, [i.key for i in known], "ITEM")
    fragments = split_period(start, end)
    plan: list[PlannedQuery] = []
    seen: set[str] = set()
    for key in item_keys:
        it = catalog.item(key)
        for code in region_codes:
            if service_only and code in it.excluded_regions:
                continue
            for f_start, f_end in fragments:
                q = RetailQuery(
                    country_code=code,
                    item_category_code=it.category_code,
                    item_code=it.item_code,
                    kind_code=it.kind_code,
                    product_rank_code=it.rank_code,
                    start_day=f_start,
                    end_day=f_end,
                )
                qid = request_digest(q)
                if qid in seen:
                    raise CatalogError("DUPLICATE_QUERY_SPEC")
                seen.add(qid)
                plan.append(PlannedQuery(qid, key, q))
    if not plan:
        raise CatalogError("EMPTY_PLAN")
    return plan


def plan_fingerprint(plan: Sequence[PlannedQuery]) -> str:
    return canonical_sha256({"plan_schema": PLAN_SCHEMA, "queries": [p.record() for p in plan]})
