"""NAVER API HUB search-trend collector (SCRUM-115 external-input stage).

``POST https://naverapihub.apigw.ntruss.com/search-trend/v1/search`` with the two
``X-NCP-APIGW-API-KEY*`` headers. The returned ``ratio`` is relative to the maximum over *all
groups and the whole requested period* (= 100), so a value depends on the requested period.
The reader therefore renormalises every stored series by the maximum inside a fold's training
window (``renormalise``), never by the full-period maximum.

Safety: keys come from the environment or an env file and are never stored, logged or put in
messages (errors go through ``redact``); every request is appended to ``calls.jsonl`` (no key)
and the total is capped (``max_requests``, default 50, also across restarts); responses are
stored verbatim and a finished request is not repeated.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import dotenv_values

from agrihungry_ml.collection.kma_asos import KmaError

ENDPOINT = "https://naverapihub.apigw.ntruss.com/search-trend/v1/search"
ID_VAR, SECRET_VAR = "NAVER_CLIENT_ID", "NAVER_CLIENT_SECRET"
MAX_REQUESTS = 50
MIN_INTERVAL_S = 1.0

# One request per item so each item is normalised only against its own groups.
REQUESTS: dict[str, list[dict[str, Any]]] = {
    "onion": [
        {"groupName": "onion_price", "keywords": ["양파 가격", "양파값", "양파 시세"]},
        {"groupName": "onion", "keywords": ["양파"]},
    ],
    "apple": [
        {"groupName": "apple_price", "keywords": ["사과 가격", "사과값", "사과 시세"]},
        {"groupName": "apple", "keywords": ["사과"]},
    ],
}


def load_keys(env_file: Path | None) -> tuple[str, str]:
    vals = {k: os.environ.get(k) for k in (ID_VAR, SECRET_VAR)}
    if env_file is not None and env_file.is_file():
        file_vals = dotenv_values(env_file)
        vals = {k: v or file_vals.get(k) for k, v in vals.items()}
    if not vals[ID_VAR] or not vals[SECRET_VAR]:
        raise KmaError(f"{ID_VAR}/{SECRET_VAR} are not set")
    return str(vals[ID_VAR]).strip(), str(vals[SECRET_VAR]).strip()


def redact(text: str, *secrets: str) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "<KEY>")
    return text


def http_post(url: str, headers: dict[str, str], body: bytes) -> str:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")  # noqa: S310
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        return resp.read().decode("utf-8")


def collect(
    run_dir: Path,
    key_id: str,
    secret: str,
    start: date,
    end: date,
    *,
    requests: dict[str, list[dict[str, Any]]] = REQUESTS,
    max_requests: int = MAX_REQUESTS,
    post: Callable[[str, dict[str, str], bytes], str] = http_post,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Fetch every missing request; return the number of requests sent."""
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    log = run_dir / "calls.jsonl"
    done = (
        sum(1 for x in log.read_text(encoding="utf-8").splitlines() if x.strip())
        if log.is_file()
        else 0
    )
    sent = 0
    for name, groups in requests.items():
        path = run_dir / "raw" / f"{name}_{start}_{end}.json"
        if path.is_file():
            continue
        if done >= max_requests:
            break
        body = json.dumps(
            {
                "startDate": start.isoformat(),
                "endDate": end.isoformat(),
                "timeUnit": "date",
                "keywordGroups": groups,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {
            "X-NCP-APIGW-API-KEY-ID": key_id,
            "X-NCP-APIGW-API-KEY": secret,
            "Content-Type": "application/json",
        }
        if sent:
            sleep(MIN_INTERVAL_S)
        done += 1
        sent += 1
        status = "ok"
        try:
            text = post(ENDPOINT, headers, body)
            json.loads(text)["results"]
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            status = redact(f"{type(exc).__name__}: {exc}", key_id, secret)[:200]
            raise KmaError(f"REQUEST_FAILED {name}: {status}") from None
        finally:
            with log.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(
                    json.dumps(
                        {
                            "at": datetime.now().astimezone().isoformat(timespec="seconds"),
                            "name": name,
                            "status": status,
                        }
                    )
                    + "\n"
                )
        path.write_text(text, encoding="utf-8", newline="\n")
    return sent


def load_series(run_dir: Path, name: str, start: date, n_days: int) -> dict[str, np.ndarray]:
    """group name -> daily array over ``start .. start + n_days - 1`` (NaN where missing)."""
    out: dict[str, np.ndarray] = {}
    for p in sorted((run_dir / "raw").glob(f"{name}_*.json")):
        for res in json.loads(p.read_text(encoding="utf-8"))["results"]:
            arr = np.full(n_days, np.nan)
            for d in res["data"]:
                i = (date.fromisoformat(d["period"]) - start).days
                if 0 <= i < n_days:
                    arr[i] = float(d["ratio"])
            out[res["title"]] = arr
    return out


def renormalise(series: np.ndarray, train_end_idx: int) -> np.ndarray:
    """Rescale so the maximum over days ``<= train_end_idx`` is 100. The stored values are
    proportional to the true volume, so this equals re-requesting with ``end = train end``
    without ever using a later maximum. A zero training maximum yields all-NaN (undefined)."""
    mx = (
        np.nanmax(series[: train_end_idx + 1])
        if np.isfinite(series[: train_end_idx + 1]).any()
        else 0.0
    )
    return series * (100.0 / mx) if mx > 0 else np.full_like(series, np.nan)
