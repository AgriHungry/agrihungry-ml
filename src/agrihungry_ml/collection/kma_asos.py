"""KMA ASOS daily-observation collector (SCRUM-115 weather experiment).

Public data portal service ``AsosDalyInfoService/getWthrDataList`` (data.go.kr). One station
per request, paged. Safety rules:

* the service key (``KMA_SERVICE_KEY``) is read by the rule of :mod:`agrihungry_ml.config`
  (process environment, else ``.env.local`` or an explicit env file) and is never written to
  disk, logged or put in an error message (every message goes through :func:`redact`);
* total requests per run directory are capped (``max_requests``, retries included) and counted
  in an append-only ``calls.jsonl`` that holds no key, so the cap also holds across restarts;
* requests start at least ``min_interval_s`` apart; a failed request is retried once;
* every successful page is stored verbatim (``raw/<stn>_p<page>.json``) and a finished page is
  never requested again, so a restart only fetches what is missing.

Missing values stay missing: the processed CSV keeps blank cells blank. Whether a blank
precipitation means "no rain" is decided by the reader (see ``weather.py``), not here.
"""

from __future__ import annotations

import csv
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from agrihungry_ml.config import read_variables

ENDPOINT = "https://apis.data.go.kr/1360000/AsosDalyInfoService/getWthrDataList"
KEY_VARIABLE = "KMA_SERVICE_KEY"
MAX_REQUESTS_DEFAULT = 200
MIN_INTERVAL_FLOOR_S = 1.0
RETRIES = 1
TIMEOUT_S = 30.0
MAX_ROWS = 999  # 1000 is rejected (resultCode 99, "at most 1,000 rows"): measured 2026-12-09
DEFAULT_ROWS = MAX_ROWS
FIELDS = ("avgTa", "minTa", "maxTa", "sumRn")
CSV_COLUMNS = ("stn_id", "date", "avg_ta", "min_ta", "max_ta", "sum_rn")
DAILY_CSV = "asos_daily.csv"


class KmaError(RuntimeError):
    """Failure with a message that never contains the service key."""


def load_key(env_file: Path | None) -> str:
    """Return the service key (never printed), read as :func:`config.load_config` reads its keys.

    An explicit ``env_file`` that does not exist raises ``config.EnvFileNotFoundError``.
    """
    path, _, values = read_variables((KEY_VARIABLE,), env_file)
    if KEY_VARIABLE not in values:
        raise KmaError(
            f"{KEY_VARIABLE} is not set: set the environment variable, or add it to {path} "
            "(without --env-file: .env.local in the current directory). A defined "
            "environment variable, even blank, overrides the file."
        )
    return values[KEY_VARIABLE]


def redact(text: str, key: str) -> str:
    """Remove the key (plain, URL-quoted and double-quoted forms) from ``text``."""
    for form in {key, urllib.parse.quote(key, safe=""), urllib.parse.quote_plus(key)}:
        if form:
            text = text.replace(form, "<KEY>")
    return text


def build_url(
    key: str, stn: str, start: date, end: date, page: int, rows: int = DEFAULT_ROWS
) -> str:
    query = urllib.parse.urlencode(
        {
            "serviceKey": key,
            "pageNo": page,
            "numOfRows": rows,
            "dataType": "JSON",
            "dataCd": "ASOS",
            "dateCd": "DAY",
            "startDt": start.strftime("%Y%m%d"),
            "endDt": end.strftime("%Y%m%d"),
            "stnIds": stn,
        }
    )
    return f"{ENDPOINT}?{query}"


Fetcher = Callable[[str], str]
# Service-side errors worth one more try; every other resultCode (quota, key, bad parameter) is
# deterministic and would only burn the request cap.
RETRYABLE_RESULTS = ("RESULT_01", "RESULT_04", "RESULT_05")


def _retryable(exc: Exception) -> bool:
    if isinstance(exc, KmaError):
        return str(exc).startswith(RETRYABLE_RESULTS)
    return True


def http_fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})  # noqa: S310
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:  # noqa: S310
        return response.read().decode("utf-8")


def parse_page(text: str) -> tuple[int, list[dict[str, Any]]]:
    """``(totalCount, items)`` of a response, or :class:`KmaError` for any non-00 result."""
    try:
        body = json.loads(text)["response"]
        header = body["header"]
    except (ValueError, KeyError, TypeError) as exc:
        raise KmaError("RESPONSE_NOT_JSON_OR_SHAPE") from exc
    if header.get("resultCode") != "00":
        raise KmaError(f"RESULT_{header.get('resultCode')}: {header.get('resultMsg')}")
    content = body.get("body", {})
    items = content.get("items") or {}
    rows = items.get("item", []) if isinstance(items, dict) else []
    if isinstance(rows, dict):
        rows = [rows]
    return int(content.get("totalCount", 0)), list(rows)


@dataclass
class CollectReport:
    requests: int = 0
    requests_total: int = 0
    skipped_pages: int = 0
    stations: dict[str, int] = field(default_factory=dict)
    stopped: str | None = None


def _calls_path(run_dir: Path) -> Path:
    return run_dir / "calls.jsonl"


def count_calls(run_dir: Path) -> int:
    path = _calls_path(run_dir)
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def collect(
    run_dir: Path,
    key: str,
    stations: Sequence[str],
    start: date,
    end: date,
    *,
    max_requests: int = MAX_REQUESTS_DEFAULT,
    min_interval_s: float = MIN_INTERVAL_FLOOR_S,
    rows_per_page: int = DEFAULT_ROWS,
    fetch: Fetcher = http_fetch,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> CollectReport:
    """Fetch every missing page of every station. Stops (never exceeds) at ``max_requests``."""
    if min_interval_s < MIN_INTERVAL_FLOOR_S:
        raise KmaError("MIN_INTERVAL_BELOW_FLOOR")
    raw = run_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    report = CollectReport(requests_total=count_calls(run_dir))
    last_start: float | None = None

    def request(stn: str, page: int) -> tuple[int, list[dict[str, Any]], str] | None:
        nonlocal last_start
        for attempt in range(RETRIES + 1):
            if report.requests_total >= max_requests:
                report.stopped = "MAX_REQUESTS_REACHED"
                return None
            if last_start is not None:
                wait = min_interval_s - (monotonic() - last_start)
                if wait > 0:
                    sleep(wait)
            last_start = monotonic()
            report.requests += 1
            report.requests_total += 1
            status = "ok"
            try:
                text = fetch(build_url(key, stn, start, end, page, rows_per_page))
                total, items = parse_page(text)
                return total, items, text
            except (urllib.error.URLError, TimeoutError, OSError, KmaError) as exc:
                status = redact(f"{type(exc).__name__}: {exc}", key)[:200]
                if attempt == RETRIES or not _retryable(exc):
                    raise KmaError(f"REQUEST_FAILED stn={stn} page={page}: {status}") from None
            finally:
                with _calls_path(run_dir).open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "at": datetime.now().astimezone().isoformat(timespec="seconds"),
                                "stn": stn,
                                "page": page,
                                "attempt": attempt + 1,
                                "status": status,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        return None

    for stn in stations:
        page = 1
        while True:
            path = raw / f"{stn}_p{page}.json"
            if path.is_file():
                total = parse_page(path.read_text(encoding="utf-8"))[0]
                report.skipped_pages += 1
            else:
                result = request(stn, page)
                if result is None:
                    return report
                total, _items, text = result
                path.write_text(text, encoding="utf-8", newline="\n")
            report.stations[stn] = total
            if page * rows_per_page >= total:
                break
            page += 1
    return report


def build_daily_csv(run_dir: Path, out_path: Path, stations: Iterable[str]) -> dict[str, Any]:
    """Merge the stored pages into one CSV (blank = missing) and return coverage counts."""
    rows: dict[tuple[str, str], dict[str, str]] = {}
    names: dict[str, set[str]] = {}
    for stn in stations:
        for path in sorted((run_dir / "raw").glob(f"{stn}_p*.json")):
            for item in parse_page(path.read_text(encoding="utf-8"))[1]:
                names.setdefault(stn, set()).add(str(item.get("stnNm", "")))
                day = str(item["tm"])
                if (stn, day) in rows:
                    raise KmaError(f"DUPLICATE_DAY stn={stn} date={day}")
                rows[(stn, day)] = {
                    "avg_ta": str(item.get("avgTa", "")).strip(),
                    "min_ta": str(item.get("minTa", "")).strip(),
                    "max_ta": str(item.get("maxTa", "")).strip(),
                    "sum_rn": str(item.get("sumRn", "")).strip(),
                }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for (stn, day), r in sorted(rows.items()):
            writer.writerow(
                [stn, day, r["avg_ta"], r["min_ta"], r["max_ta"], r["sum_rn"]],
            )
    return {
        "rows": len(rows),
        "station_names": {k: sorted(v) for k, v in sorted(names.items())},
    }
