"""Public-wholesale-market settlement collector (aT ``katSale/trades``, data.go.kr).

One request returns one trading day of one market (optionally filtered by product class), so
the history is collected one day at a time. Safety rules (SCRUM-115 external-input stage):

* service key from the environment / env file, never stored, logged or put in messages
  (reuses ``kma_asos.redact``);
* append-only ``calls.jsonl`` (no key) counts every request: total cap ``max_total`` (9,000),
  per-calendar-day cap ``max_per_day`` (5,000), requests >= ``min_interval_s`` (0.5 s) apart;
* raw pages are stored verbatim under ``raw/<market>/<day>_<tag>_p<page>.json`` and a stored
  page is never requested again.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from agrihungry_ml.collection.kma_asos import KmaError, http_fetch, redact

ENDPOINT = "https://apis.data.go.kr/B552845/katSale/trades"
MARKET_SEOUL_GARAK = "110001"
MIN_INTERVAL_S = 0.5
MAX_TOTAL = 9000
MAX_PER_DAY = 5000
ROWS = 1000


def build_url(
    key: str, day: date, market: str, page: int, rows: int, filters: dict[str, str]
) -> str:
    q: dict[str, Any] = {
        "serviceKey": key,
        "pageNo": page,
        "numOfRows": rows,
        "returnType": "json",
        "cond[trd_clcln_ymd::EQ]": day.isoformat(),
        "cond[whsl_mrkt_cd::EQ]": market,
    }
    q.update({f"cond[{k}::EQ]": v for k, v in filters.items()})
    return f"{ENDPOINT}?{urllib.parse.urlencode(q)}"


def parse(text: str) -> tuple[int, list[dict[str, Any]]]:
    try:
        body = json.loads(text)
        head = body["response"]["header"]
        content = body["response"]["body"]
    except (ValueError, KeyError, TypeError) as exc:
        raise KmaError("RESPONSE_NOT_JSON_OR_SHAPE") from exc
    if str(head.get("resultCode")) not in ("00", "0"):
        raise KmaError(f"RESULT_{head.get('resultCode')}: {head.get('resultMsg')}")
    items = content.get("items") or []
    if isinstance(items, dict):
        items = items.get("item", [])
    if isinstance(items, dict):
        items = [items]
    return int(content.get("totalCount", 0)), list(items)


@dataclass
class Report:
    requests: int = 0
    skipped: int = 0
    stopped: str | None = None


def _calls(run_dir: Path) -> list[dict]:
    p = run_dir / "calls.jsonl"
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def collect_days(
    run_dir: Path,
    key: str,
    days: Iterable[date],
    market: str,
    tag: str,
    filters: dict[str, str],
    *,
    max_total: int = MAX_TOTAL,
    max_per_day: int = MAX_PER_DAY,
    min_interval_s: float = MIN_INTERVAL_S,
    rows: int = ROWS,
    workers: int = 1,
    fetch: Callable[[str], str] = http_fetch,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> Report:
    """Fetch every missing day. With ``workers > 1`` requests overlap in flight but still *start*
    at least ``min_interval_s`` apart (global lock), and the caps are checked under the lock."""
    if min_interval_s < MIN_INTERVAL_S:
        raise KmaError("MIN_INTERVAL_BELOW_FLOOR")
    out = run_dir / "raw" / market
    out.mkdir(parents=True, exist_ok=True)
    log = run_dir / "calls.jsonl"
    prior = _calls(run_dir)
    today = datetime.now().astimezone().date().isoformat()
    state = {
        "total": len(prior),
        "today": sum(1 for c in prior if c["at"].startswith(today)),
        "last": None,
    }
    lock = threading.Lock()
    rep = Report()
    stop = threading.Event()

    def start_request() -> bool:
        with lock:
            if stop.is_set():
                return False
            if state["total"] >= max_total:
                rep.stopped = "MAX_TOTAL_REACHED"
                stop.set()
                return False
            if state["today"] >= max_per_day:
                rep.stopped = "MAX_PER_DAY_REACHED"
                stop.set()
                return False
            if (
                state["last"] is not None
                and (w := min_interval_s - (monotonic() - state["last"])) > 0
            ):
                sleep(w)  # sleeping under the lock keeps the global start spacing
            state["last"] = monotonic()
            state["total"] += 1
            state["today"] += 1
            rep.requests += 1
            return True

    def one_day(day: date) -> None:
        page = 1
        while True:
            path = out / f"{day.isoformat()}_{tag}_p{page}.json"
            if path.is_file():
                n_total, _ = parse(path.read_text(encoding="utf-8"))
                rep.skipped += 1
            else:
                if not start_request():
                    return
                status = "ok"
                try:
                    text = fetch(build_url(key, day, market, page, rows, filters))
                    n_total, _ = parse(text)
                except (urllib.error.URLError, TimeoutError, OSError, KmaError) as exc:
                    status = redact(f"{type(exc).__name__}: {exc}", key)[:200]
                    stop.set()
                    raise KmaError(f"REQUEST_FAILED day={day} page={page}: {status}") from None
                finally:
                    with lock, log.open("a", encoding="utf-8", newline="\n") as fh:
                        fh.write(
                            json.dumps(
                                {"at": datetime.now().astimezone().isoformat(timespec="seconds"),
                                 "day": day.isoformat(), "tag": tag, "page": page, "status": status}
                            )
                            + "\n"
                        )  # fmt: skip
                path.write_text(text, encoding="utf-8", newline="\n")
            if page * rows >= n_total:
                return
            page += 1

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for fut in [pool.submit(one_day, d) for d in days]:
            fut.result()
    return rep


def daterange(a: date, b: date) -> list[date]:
    return [a + timedelta(days=i) for i in range((b - a).days + 1)]
