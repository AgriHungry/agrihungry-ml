"""Operational wholesale collection: Seoul-Garak settlements -> one row per item and day.

Source: aT ``katSale/trades`` (data.go.kr), one request per item and trading day (more only when
a day has over 1,000 rows). The item -> wholesale classification mapping is
``config/wholesale_items.json``; a request filters by large and middle class, the small-class
(variety) rule is applied when aggregating, so a mapping change never needs a new request.

Data folder::

    wholesale_daily.csv   append-only: item_key, trade_date, quantity_kg, amount_krw, row_count
    raw/110001/<day>_<item>_p<page>.json   responses, verbatim
    calls.jsonl           append-only request log (no key, no URL)

Rules:

* an (item, day) already in the CSV is skipped; a day whose raw pages are stored but is not in the
  CSV is aggregated from them without a request;
* Sundays are not requested (the market has no auction; SCRUM-115 samples had no rows);
* an empty response for a recent day (``EMPTY_GRACE_DAYS``) may only be unpublished yet: nothing
  is stored and the next run asks again. An older empty day is recorded with quantity 0;
* newest days first, all items of a day before the previous day, so a budget stop leaves every
  item with the same covered length;
* requests *start* at least ``MIN_INTERVAL_S`` apart; the per-calendar-day cap counts the log;
* the first source failure stops the run (a connection error or 5xx is retried once);
* no message contains the key, a URL or response text - only fixed codes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import threading
import time
import urllib.error
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from agrihungry_ml.collection import kat_sale
from agrihungry_ml.collection.kma_asos import KmaError, http_fetch

CSV_FILE = "wholesale_daily.csv"
CSV_COLUMNS = ("item_key", "trade_date", "quantity_kg", "amount_krw", "row_count")
MARKET = kat_sale.MARKET_SEOUL_GARAK
EMPTY_GRACE_DAYS = 3  # today - day <= this: an empty response is not recorded
MIN_INTERVAL_S = kat_sale.MIN_INTERVAL_S
MAX_PER_DAY = kat_sale.MAX_PER_DAY
PAGE_ROWS = kat_sale.ROWS
MAX_WORKERS = 4
RETRY_WAIT_S = 5.0  # before the one retry of a connection error or a 5xx answer
SUNDAY = 6
_LIMIT_SIGNALS = ("LIMITED_NUMBER_OF_SERVICE", "SERVICE_ACCESS_DENIED", "SERVICE_KEY_IS_NOT")
_LIMIT_CODES = re.compile(r"returnReasonCode>\s*(2[0-9]|3[0-9])\s*<|RESULT_(2[0-9]|3[0-9]):")


class MappingError(ValueError):
    """The mapping file cannot be used; the message is a fixed code."""


@dataclass(frozen=True)
class WholesaleItem:
    item_key: str
    lclsf: str
    mclsf: str
    include_sclsf: tuple[str, ...] = ()  # empty = every small class not excluded
    exclude_sclsf: tuple[str, ...] = ()
    use_in_model: bool = True  # False: collected, but the model treats the item as unmapped

    def filters(self) -> dict[str, str]:
        return {"gds_lclsf_cd": self.lclsf, "gds_mclsf_cd": self.mclsf}

    def takes(self, small_class: str) -> bool:
        if self.include_sclsf:
            return small_class in self.include_sclsf
        return small_class not in self.exclude_sclsf


def load_mapping(path: Path) -> dict[str, WholesaleItem]:
    """Items of the mapping file that have a wholesale counterpart (``mapped`` true)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["market_code"] != MARKET:
            raise MappingError("MAPPING_MARKET_UNSUPPORTED")
        out: dict[str, WholesaleItem] = {}
        for entry in data["items"]:
            if not entry["mapped"]:
                continue
            item = WholesaleItem(
                item_key=str(entry["item_key"]),
                lclsf=str(entry["lclsf"]),
                mclsf=str(entry["mclsf"]),
                include_sclsf=tuple(entry.get("include_sclsf", ())),
                exclude_sclsf=tuple(entry.get("exclude_sclsf", ())),
                use_in_model=bool(entry.get("use_in_model", True)),
            )
            if not re.fullmatch(r"[a-z0-9]+", item.item_key) or item.item_key in out:
                raise MappingError("MAPPING_INVALID")
            out[item.item_key] = item
    except OSError:
        raise MappingError("MAPPING_UNREADABLE") from None
    except MappingError:
        raise
    except (ValueError, KeyError, TypeError):
        raise MappingError("MAPPING_INVALID") from None
    if not out:
        raise MappingError("MAPPING_INVALID")
    return out


def aggregate(rows: Sequence[dict[str, Any]], item: WholesaleItem) -> tuple[float, float, int]:
    """``(quantity_kg, amount_krw, rows used)`` of one day's settlement rows of one item."""
    qty = amount = 0.0
    used = 0
    for row in rows:
        if not item.takes(str(row["gds_sclsf_cd"])):
            continue
        q, a = float(row["unit_tot_qty"]), float(row["totprc"])
        if row.get("unit_nm", "kg") != "kg" or q <= 0 or a <= 0:
            continue  # only positive kg settlements make a price per kg
        qty += q
        amount += a
        used += 1
    return qty, amount, used


# --- daily file ------------------------------------------------------------------------------


@dataclass(frozen=True)
class DailyFile:
    """``rows[item_key][day] = (quantity_kg, amount_krw)``; the last line of a day wins."""

    rows: dict[str, dict[date, tuple[float, float]]]
    lines_skipped: int  # malformed lines, e.g. a line cut off by a crash
    sha256: str


def read_daily_csv(path: Path) -> DailyFile:
    """Raises ``OSError`` / ``ValueError`` when the file as a whole is unusable."""
    raw = path.read_bytes()
    reader = csv.reader(raw.decode("utf-8-sig").splitlines())
    if tuple(next(reader, ())) != CSV_COLUMNS:
        raise ValueError("WHOLESALE_HEADER_MISMATCH")
    rows: dict[str, dict[date, tuple[float, float]]] = {}
    skipped = 0
    for fields in reader:
        if not fields:
            continue
        try:
            key, day_text, qty_text, amount_text, count_text = fields
            qty, amount = float(qty_text), float(amount_text)
            int(count_text)
            ok = 0 <= qty < 1e12 and 0 <= amount < 1e15 and (qty > 0) == (amount > 0)
            if not ok:
                raise ValueError
            day = date.fromisoformat(day_text)
        except ValueError:
            skipped += 1
            continue
        rows.setdefault(key, {})[day] = (qty, amount)
    return DailyFile(rows, skipped, hashlib.sha256(raw).hexdigest())


def _append_line(path: Path, line: str) -> None:
    new = not path.exists() or path.stat().st_size == 0
    cut = False
    if not new:
        with path.open("rb") as fh:
            fh.seek(-1, 2)
            cut = fh.read(1) != b"\n"
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        if new:
            fh.write(",".join(CSV_COLUMNS) + "\n")
        elif cut:
            fh.write("\n")  # an interrupted write must not swallow the next row
        fh.write(line + "\n")


# --- collection ------------------------------------------------------------------------------


@dataclass
class Report:
    requests: int = 0
    added: int = 0  # (item, day) rows appended
    from_stored: int = 0  # of those, aggregated from stored pages without a request
    unpublished: int = 0  # recent (item, day) with an empty response, left for the next run
    missing: int = 0  # (item, day) of the range still not in the file at the end
    stopped: str | None = None  # a fixed code
    budget: bool = False  # stopped by a request budget, not by the source


def _days(start: date, end: date) -> list[date]:
    days = (end - timedelta(days=i) for i in range((end - start).days + 1))
    return [d for d in days if d.weekday() != SUNDAY]


def _failure_code(exc: BaseException) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code in (401, 403, 429):
            return f"SOURCE_LIMIT_OR_BLOCKED_HTTP_{exc.code}"
        return f"HTTP_{exc.code}"
    if isinstance(exc, (urllib.error.URLError, TimeoutError, OSError)):
        return "NETWORK_ERROR"
    return "RESPONSE_NOT_UNDERSTOOD"


def _parse(text: str) -> tuple[int, list[dict[str, Any]]]:
    if any(s in text for s in _LIMIT_SIGNALS) or _LIMIT_CODES.search(text):
        raise _Stop("SOURCE_LIMIT_OR_BLOCKED")
    try:
        return kat_sale.parse(text)
    except (KmaError, ValueError) as exc:
        message = str(exc)
        if _LIMIT_CODES.search(message):
            raise _Stop("SOURCE_LIMIT_OR_BLOCKED") from None
        if message.startswith("RESULT_"):
            code = re.match(r"RESULT_([0-9A-Za-z]{1,8})", message)
            raise _Stop(f"SOURCE_RESULT_{code[1] if code else 'UNKNOWN'}") from None
        raise _Stop("RESPONSE_NOT_UNDERSTOOD") from None


class _Stop(Exception):
    def __init__(self, code: str, budget: bool = False) -> None:
        super().__init__(code)
        self.code = code
        self.budget = budget


def collect(
    data_dir: Path,
    mapping: dict[str, WholesaleItem],
    start: date,
    end: date,
    *,
    key: Callable[[], str],
    today: date,
    max_requests: int,
    max_per_day: int = MAX_PER_DAY,
    min_interval_s: float = MIN_INTERVAL_S,
    workers: int = 1,
    fetch: Callable[[str], str] = http_fetch,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> Report:
    """Fill every missing (item, non-Sunday day) of ``start..end``, newest first.

    ``key`` is called only when a request is actually needed, so an up-to-date folder needs no
    credential.
    """
    if min_interval_s < MIN_INTERVAL_S:
        raise ValueError("MIN_INTERVAL_BELOW_FLOOR")
    raw_dir = data_dir / "raw" / MARKET
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / CSV_FILE
    log_path = data_dir / "calls.jsonl"
    have: dict[str, dict[date, Any]] = read_daily_csv(csv_path).rows if csv_path.is_file() else {}
    wanted = [
        (d, item)
        for d in _days(start, end)
        for item in mapping.values()
        if d not in have.get(item.item_key, {})
    ]
    day_text = datetime.now().astimezone().date().isoformat()
    used_today = 0
    if log_path.is_file():
        used_today = sum(
            f'"at": "{day_text}' in line
            for line in log_path.read_text(encoding="utf-8").splitlines()
        )
    report = Report()
    lock = threading.Lock()
    stop = threading.Event()
    state: dict[str, Any] = {"today": used_today, "last": None}
    secret: list[str] = []

    def halt(code: str, budget: bool = False) -> None:
        with lock:
            if report.stopped is None:
                report.stopped, report.budget = code, budget
            stop.set()

    def start_request() -> None:
        with lock:
            if report.requests >= max_requests:
                raise _Stop("MAX_REQUESTS_REACHED", budget=True)
            if state["today"] >= max_per_day:
                raise _Stop("MAX_PER_DAY_REACHED", budget=True)
            if not secret:
                secret.append(key())
            if state["last"] is not None:
                wait = min_interval_s - (monotonic() - state["last"])
                if wait > 0:
                    sleep(wait)  # sleeping under the lock keeps the global start spacing
            state["last"] = monotonic()
            state["today"] += 1
            report.requests += 1

    def log(day: date, tag: str, page: int, status: str) -> None:
        entry = {
            "at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "day": day.isoformat(),
            "tag": tag,
            "page": page,
            "status": status,
        }
        with lock, log_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(entry) + "\n")

    def request(day: date, item: WholesaleItem, page: int) -> str:
        for attempt in (1, 2):
            start_request()
            try:
                text = fetch(
                    kat_sale.build_url(secret[0], day, MARKET, page, PAGE_ROWS, item.filters())
                )
                _parse(text)
            except _Stop as exc:
                log(day, item.item_key, page, exc.code)
                raise
            except Exception as exc:  # noqa: BLE001 - the text may hold the URL: keep a code only
                code = _failure_code(exc)
                log(day, item.item_key, page, code)
                if attempt == 1 and (code == "NETWORK_ERROR" or code.startswith("HTTP_5")):
                    sleep(RETRY_WAIT_S)
                    continue
                raise _Stop(code) from None
            log(day, item.item_key, page, "ok")
            return text
        raise AssertionError("unreachable")

    def one(day: date, item: WholesaleItem) -> None:
        pages: list[tuple[Path, str, bool]] = []
        rows: list[dict[str, Any]] = []
        page = 1
        while True:
            path = raw_dir / f"{day.isoformat()}_{item.item_key}_p{page}.json"
            fetched = not path.is_file()
            text = request(day, item, page) if fetched else path.read_text(encoding="utf-8")
            total, items = _parse(text)
            pages.append((path, text, fetched))
            rows += items
            if not items or page * PAGE_ROWS >= total:
                break
            page += 1
        if not rows and (today - day).days <= EMPTY_GRACE_DAYS:
            with lock:
                report.unpublished += 1
            return
        for path, text, fetched in pages:
            if fetched:
                path.write_text(text, encoding="utf-8", newline="\n")
        qty, amount, used = aggregate(rows, item)
        with lock:
            _append_line(
                csv_path, f"{item.item_key},{day.isoformat()},{qty:.3f},{amount:.0f},{used}"
            )
            report.added += 1
            report.from_stored += not any(fetched for _, _, fetched in pages)

    def guarded(job: tuple[date, WholesaleItem]) -> None:
        if stop.is_set():
            return
        try:
            one(*job)
        except _Stop as exc:
            halt(exc.code, exc.budget)
        except (KmaError, MappingError):
            halt("MISSING_CREDENTIALS")
        except Exception as exc:  # noqa: BLE001 - never echo exception text
            halt(f"UNEXPECTED_{type(exc).__name__}")

    with ThreadPoolExecutor(max_workers=max(1, min(workers, MAX_WORKERS))) as pool:
        list(pool.map(guarded, wanted))
    report.missing = len(wanted) - report.added
    return report
