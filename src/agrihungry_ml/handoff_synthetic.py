"""SYNTHETIC input for the BE handoff sample (SCRUM-71). All prices are invented.

Runs the existing pipeline (``collect`` -> ``build_outputs`` -> ``freeze``) with an in-process
fake transport and a fixed clock: no network, no credentials, no dotenv. The resulting
manifest says ``KAMIS`` because it records the request format; the data is not KAMIS data.
"""

from __future__ import annotations

import json
import urllib.parse
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from agrihungry_ml.collection import kamis_collector as kc
from agrihungry_ml.collection import kamis_probe as kp
from agrihungry_ml.config import KamisCredentials
from agrihungry_ml.preprocessing import kamis_freeze as kf
from agrihungry_ml.preprocessing import kamis_quality as kq

SNAPSHOT_ID = "synthetic-handoff-v1"
START, END = date(2026, 11, 2), date(2026, 11, 6)
BASE_DATE = date(2026, 11, 7)
GENERATED_AT = "2026-11-07T09:30:00"  # fixed test value, not a real production time
REGIONS = ("3211", "3311")
ITEMS = ("onion",)

# 3211: 11-02 one market; 11-03 two markets (even median, .5); 11-04 no source row;
# 11-05 only "-" (MISSING); 11-06 one price and one "-". 3311 answers 001 (no source rows).
_ROWS_3211 = (
    ("중앙", "11/02", "2,000"),
    ("중앙", "11/03", "2,100"),
    ("춘천", "11/03", "2,105"),
    ("중앙", "11/05", "-"),
    ("중앙", "11/06", "2,200"),
    ("춘천", "11/06", "-"),
)
_FAKE = KamisCredentials(cert_key="synthetic-not-a-key", cert_id="synthetic-not-an-id")


class _FixedClock:
    def __init__(self) -> None:
        self._now = datetime(2026, 11, 7, 9, 0, tzinfo=timezone(timedelta(hours=9)))
        self._mono = 0.0

    def now(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return self._mono

    def sleep(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)
        self._mono += seconds


def _fetch(url: str, timeout_s: float, max_bytes: int) -> kp.HttpResult:
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
    condition = {
        "p_startday": q["p_startday"],
        "p_endday": q["p_endday"],
        "p_countycode": q["p_countrycode"],
        "p_key": q["p_cert_key"],
        "p_id": q["p_cert_id"],
    }
    data: dict[str, object] = {"error_code": "001"}
    if q["p_countrycode"] == "3211":
        data = {
            "error_code": "000",
            "item": [
                {
                    "itemname": "양파",
                    "kindname": "양파(1kg)",
                    "countyname": "춘천",
                    "marketname": market,
                    "yyyy": "2026",
                    "regday": day,
                    "price": price,
                }
                for market, day, price in _ROWS_3211
            ],
        }
    body = json.dumps({"condition": {"item": condition}, "data": data}, ensure_ascii=False)
    return kp.HttpResult(200, "text/plain;charset=UTF-8", body.encode("utf-8"), 0.0)


def ensure_snapshot(work_dir: Path, catalog: Path) -> Path:
    """Frozen synthetic snapshot under ``work_dir``; an existing complete one is reused as is.

    Re-collecting is avoided on purpose: resuming a run changes its checkpoint, which the
    immutable snapshot then refuses.
    """
    snapshot = work_dir / "frozen" / SNAPSHOT_ID
    if (snapshot / kf.MANIFEST_FILE).is_file():
        return snapshot
    clock = _FixedClock()
    spec = kc.make_spec(catalog, START, END, list(REGIONS), list(ITEMS))
    run = kc.open_run(work_dir / "run", spec, create=True, clock=clock)
    if run is None:
        raise kc.CollectError("RUN_MANIFEST_MISSING")
    settings = kc.CollectSettings(max_requests=len(REGIONS), min_interval_s=1.0)
    result = kc.collect(run, _FAKE, settings, clock=clock, fetch=_fetch)
    if result.status != kc.COMPLETE:
        raise kc.CollectError("RUN_NOT_COMPLETE")
    kq.build_outputs(run, work_dir / "processed", work_dir / "reports")
    kf.freeze(run.run_dir, work_dir / "processed", snapshot)
    return snapshot
