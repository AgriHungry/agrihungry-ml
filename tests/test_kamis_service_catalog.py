"""Service catalog (SCRUM-41): 14 regions, kamis-daily default. Fake transport only."""

from __future__ import annotations

import contextlib
import csv
import io
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from agrihungry_ml import cli, daily_cli
from agrihungry_ml.collection import kamis_catalog as cat
from agrihungry_ml.collection import kamis_probe as kp
from test_kamis_collector import (
    CATALOG,
    FAKE_CERT_ID,
    FAKE_CERT_KEY,
    FakeClock,
    _q,
    _row,
    body,
    no_network,  # noqa: F401 - autouse fixture: blocks sockets in this module too
)

REPO = Path(__file__).resolve().parent.parent
SERVICE = REPO / "config" / "kamis_service_catalog.json"
OLD = ["3211", "3214", "3311", "3511", "3711"]
NEW = {
    "3111": "수원", "3112": "성남", "3138": "고양", "3145": "용인", "3411": "천안",
    "3613": "순천", "3714": "안동", "3814": "창원", "3911": "제주",
}  # fmt: skip
NAMES = {"3211": "춘천", "3214": "강릉", "3311": "청주", "3511": "전주", "3711": "포항", **NEW}
PRICE = "7,777"  # invented
# response market name per region: an official one for the old regions, an unlisted one for new
MARKET_OF = {**{c: "죽도" for c in OLD}, **dict.fromkeys(NEW, "신규시장")}
MARKET_OF.update({"3211": "중앙", "3214": "강릉", "3311": "청주", "3511": "전주"})


@pytest.fixture(autouse=True)
def creds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KAMIS_CERT_KEY", FAKE_CERT_KEY)
    monkeypatch.setenv("KAMIS_CERT_ID", FAKE_CERT_ID)


def test_service_catalog_has_14_regions_without_duplicates() -> None:
    c = cat.load_catalog(SERVICE)
    codes = [r.country_code for r in c.regions]
    assert codes == OLD + list(NEW) and len(set(codes)) == 14
    assert {r.country_code: r.name for r in c.regions} == NAMES
    all_codes = [m.market_code for r in c.regions for m in r.markets]
    assert len(all_codes) == len(set(all_codes)) == 14 and all(
        not r.markets for r in c.regions if r.country_code in NEW
    )
    assert c.catalog_id != cat.load_catalog(CATALOG).catalog_id


def test_original_five_regions_identical_to_sample_catalog() -> None:
    old = cat.load_catalog(CATALOG)
    new = cat.load_catalog(SERVICE)
    assert new.regions[:5] == old.regions and new.items == old.items


def test_sample_catalog_unchanged_for_reproducibility() -> None:
    assert [r.country_code for r in cat.load_catalog(CATALOG).regions] == OLD
    assert cat.load_catalog(CATALOG).catalog_id == "scrum39-provisional-sample-v1"


def test_daily_default_catalog_is_service_catalog_and_budget_fits() -> None:
    assert Path("config/kamis_service_catalog.json") == daily_cli.DEFAULT_CATALOG
    queries = 14 * len(daily_cli.DEFAULT_ITEMS)
    assert queries == 28
    assert queries * 3 <= daily_cli.DEFAULT_MAX_REQUESTS  # every query may use all 3 attempts


class _Fetch:
    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    def __call__(self, url: str, timeout_s: float, max_bytes: int) -> kp.HttpResult:
        q = _q(url)
        self.calls.append(q)
        day = date.fromisoformat(q["p_startday"])
        regday = day.strftime("%m/%d")
        county = NAMES[q["p_countrycode"]]
        onion = q["p_itemcode"] == "245"
        rows = [
            _row(
                county, MARKET_OF[q["p_countrycode"]], regday, PRICE,
                kind="양파(1kg)" if onion else "후지(10개)", item="양파" if onion else "사과",
            )
        ]  # fmt: skip
        return kp.HttpResult(200, "text/plain", body(url, rows=rows), 0.01)


def test_default_daily_plans_and_collects_14_regions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO)  # default catalog path is relative to the working directory
    clock = FakeClock()
    clock.t = datetime(2026, 12, 6, 3, 0, tzinfo=UTC)
    args = cli._build_parser().parse_args(["kamis-daily", "--out-root", str(tmp_path / "out")])
    fetch = _Fetch()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = daily_cli.run_daily(args, clock=clock, fetch=fetch)
    summary: dict[str, Any] = json.loads(buf.getvalue())
    assert rc == 0 and summary["queries"] == 28 == len(fetch.calls)
    assert {c["p_countrycode"] for c in fetch.calls} == set(NAMES)
    assert summary["market_observations"] == 28 and summary["market_quarantined"] == 0
    obs = tmp_path / "out" / "frozen" / summary["run_id"] / "market_observations.csv"
    with obs.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_status: dict[str, set[str]] = {}
    for r in rows:
        by_status.setdefault(r["market_code_status"], set()).add(r["county_name"])
    # new regions stay valid observations with an UNKNOWN market code; old ones resolve
    assert by_status["UNKNOWN"] == set(NEW.values())
    assert by_status["OFFICIAL_TABLE"] == {NAMES[c] for c in OLD}
    assert PRICE not in buf.getvalue()


def test_new_region_market_name_is_unknown_and_old_region_resolves() -> None:
    c = cat.load_catalog(SERVICE)
    assert c.region("3111").market_code_for("신규시장") is None
    assert c.region("3211").market_code_for("중앙") == "0320001"
