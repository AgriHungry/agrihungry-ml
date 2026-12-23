"""Service catalog (SCRUM-41): 14 regions, kamis-daily default. Fake transport only."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import time
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from agrihungry_ml import cli, daily_cli
from agrihungry_ml.collection import kamis_catalog as cat
from agrihungry_ml.collection import kamis_collector as kc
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
# (category, product, variety, grade, unit) handed to the BE
IDENTITY = {
    "onion": ("200", "245", "00", "04", "1kg"),
    "apple": ("400", "411", "05", "04", "10개"),
    "banana": ("400", "418", "02", "04", "100g"),
    "carrot": ("200", "232", "01", "04", "1kg"),
    "garlic": ("200", "258", "01", "04", "1kg"),
    "tomato": ("200", "225", "00", "04", "1kg"),
    "sweetpotato": ("100", "151", "00", "04", "1kg"),
    "greenonion": ("200", "246", "00", "04", "1kg"),
    "spinach": ("200", "213", "00", "04", "100g"),
    "cheongyang": ("200", "242", "03", "04", "100g"),
    "lettuce": ("200", "214", "01", "04", "100g"),
    "enoki": ("300", "316", "00", "04", "150g"),
}
EXCLUDED = {("banana", "3112"), ("spinach", "3211")}


@pytest.fixture(autouse=True)
def creds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Some tests run from the repository root: never open a developer's own .env.local.
    monkeypatch.setattr("agrihungry_ml.config.DEFAULT_ENV_FILE", tmp_path / ".env.local")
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
    assert new.regions[:5] == old.regions
    # the 4 original items keep their identity; only onion and apple are served
    for before, after in zip(old.items, new.items[:4], strict=True):
        assert replace(after, service=False) == before
    assert [i.key for i in new.items[:4] if i.service] == ["onion", "apple"]


def test_sample_catalog_unchanged_for_reproducibility() -> None:
    assert [r.country_code for r in cat.load_catalog(CATALOG).regions] == OLD
    assert cat.load_catalog(CATALOG).catalog_id == "scrum39-provisional-sample-v1"
    assert cat.load_catalog(CATALOG).service_items() == ()


def test_service_definition_items_combinations_and_exclusions() -> None:
    c = cat.load_catalog(SERVICE)
    assert c.catalog_id == "scrum121-service-items-v1"
    assert {i.key: (i.category_code, i.item_code, i.kind_code, i.rank_code, i.unit)
            for i in c.service_items()} == IDENTITY  # fmt: skip
    pairs = [(i.key, r.country_code) for i, r in c.service_combinations()]
    assert len(pairs) == len(set(pairs)) == 166
    assert {(k, r) for k in IDENTITY for r in NAMES} - set(pairs) == EXCLUDED
    per_region = {r: sum(p[1] == r for p in pairs) for r in NAMES}
    assert min(per_region.values()) >= 11 and per_region["3112"] == per_region["3211"] == 11
    assert len({i.item_code for i in c.service_items()}) == 12


@pytest.mark.parametrize(
    ("service", "error"),
    [
        ({"excluded_regions": ["9999"]}, "CATALOG_SERVICE_INVALID"),
        ({"excluded_regions": ["3211", "3211"]}, "CATALOG_SERVICE_INVALID"),
        ({"excluded_regions": list(NAMES)}, "CATALOG_SERVICE_INVALID"),
        ({}, "CATALOG_SERVICE_INVALID"),
        (True, "CATALOG_SERVICE_INVALID"),
    ],
)
def test_invalid_service_definition_is_refused(service: Any, error: str) -> None:
    raw = json.loads(SERVICE.read_text(encoding="utf-8"))
    raw["items"][2]["service"] = service
    with pytest.raises(cat.CatalogError, match=error):
        cat.parse_catalog(raw)


def test_service_product_codes_must_be_unique() -> None:
    raw = json.loads(SERVICE.read_text(encoding="utf-8"))
    twin = {**raw["items"][2], "key": "onion2", "kind_code": "02"}
    raw["items"].append(twin)
    with pytest.raises(cat.CatalogError, match="CATALOG_SERVICE_PRODUCT_CODE_NOT_UNIQUE"):
        cat.parse_catalog(raw)


def test_service_plan_skips_excluded_regions_and_refuses_other_items() -> None:
    c = cat.load_catalog(SERVICE)
    day = date(2026, 12, 5)
    plan = cat.build_plan(c, day, day, service_only=True)
    assert len(plan) == len(c.service_combinations()) == 166
    some = cat.build_plan(c, day, day, items=["banana", "spinach"], service_only=True)
    assert len(some) == 26
    with pytest.raises(cat.CatalogError, match="UNKNOWN_ITEM"):
        cat.build_plan(c, day, day, items=["cabbage"], service_only=True)
    with pytest.raises(cat.CatalogError, match="EMPTY_PLAN"):
        cat.build_plan(c, day, day, items=["banana"], regions=["3112"], service_only=True)
    with pytest.raises(cat.CatalogError, match="CATALOG_NO_SERVICE_ITEMS"):
        cat.build_plan(cat.load_catalog(CATALOG), day, day, service_only=True)
    # without service_only every catalog item and region is planned, as before
    assert len(cat.build_plan(c, day, day, items=["banana"])) == 14


def test_service_run_identity_survives_reopening(tmp_path: Path) -> None:
    day = date(2026, 12, 5)
    spec = kc.make_spec(SERVICE, day, day, service_only=True)
    clock = FakeClock()
    kc.open_run(tmp_path / "run", spec, create=True, clock=clock)
    again = kc.spec_from_run_dir(tmp_path / "run")
    assert again.service_only and again.plan() == spec.plan()
    plain = kc.make_spec(SERVICE, day, day)
    assert "service_only" not in plain.identity(plain.plan())["filters"]


def test_kamis_collect_service_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["kamis-collect", "--catalog", str(SERVICE), "--service", "--start", "2026-11-01",
            "--end", "2026-11-02", "--run-dir", "unused-dry-run"]  # fmt: skip
    assert cli.main(argv) == 0
    assert "planned queries: 166" in capsys.readouterr().out


def test_daily_default_catalog_is_service_catalog_and_has_no_item_constants() -> None:
    assert Path("config/kamis_service_catalog.json") == daily_cli.DEFAULT_CATALOG
    args = cli._build_parser().parse_args(["kamis-daily", "--out-root", "x"])
    assert args.items is None and args.max_requests is None
    assert not hasattr(daily_cli, "DEFAULT_ITEMS")


class _Fetch:
    """Answers every query with one market row carrying the catalog's names and unit."""

    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []
        self.items = {i.item_code: i for i in cat.load_catalog(SERVICE).service_items()}

    def __call__(self, url: str, timeout_s: float, max_bytes: int) -> kp.HttpResult:
        q = _q(url)
        self.calls.append(q)
        item = self.items[q["p_itemcode"]]
        assert (q["p_itemcategorycode"], q["p_kindcode"]) == (item.category_code, item.kind_code)
        regday = date.fromisoformat(q["p_startday"]).strftime("%m/%d")
        rows = [
            _row(
                NAMES[q["p_countrycode"]], MARKET_OF[q["p_countrycode"]], regday, PRICE,
                kind=f"{item.kind_name}({item.unit})", item=item.item_name,
            )
        ]  # fmt: skip
        return kp.HttpResult(200, "text/plain", body(url, rows=rows), 0.01)


def _retry_replace(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Windows file scanner can briefly hold the checkpoint during its atomic replace; this
    run rewrites it hundreds of times. Retries only ``PermissionError`` (never seen on CI)."""
    real = os.replace

    def replace_retrying(src: Any, dst: Any) -> None:
        for _ in range(50):
            try:
                return real(src, dst)
            except PermissionError:
                time.sleep(0.02)
        return real(src, dst)

    monkeypatch.setattr(os, "replace", replace_retrying)


def test_default_daily_plans_and_collects_every_service_combination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO)  # default catalog path is relative to the working directory
    _retry_replace(monkeypatch)
    clock = FakeClock()
    clock.t = datetime(2026, 12, 6, 3, 0, tzinfo=UTC)
    args = cli._build_parser().parse_args(["kamis-daily", "--out-root", str(tmp_path / "out")])
    fetch = _Fetch()
    buf = io.StringIO()
    started = clock.now()
    with contextlib.redirect_stdout(buf):
        rc = daily_cli.run_daily(args, clock=clock, fetch=fetch)
    summary: dict[str, Any] = json.loads(buf.getvalue())
    assert rc == 0 and summary["queries"] == 166 == len(fetch.calls)
    called = {(c["p_itemcode"], c["p_countrycode"]) for c in fetch.calls}
    assert len(called) == 166 and ("418", "3112") not in called and ("213", "3211") not in called
    # serial, at least 2 s between request starts
    assert (clock.now() - started).total_seconds() >= 165 * 2
    # bracketed kind names ("깐마늘(국산)", "무세척(국산)") are accepted, nothing is quarantined
    assert summary["market_observations"] == 166 and summary["market_quarantined"] == 0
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


def test_default_daily_budget_allows_every_query_all_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO)
    seen: list[int] = []
    real = kc.CollectSettings

    def spy(**kw: Any) -> Any:
        seen.append(kw["max_requests"])
        return real(**kw)

    monkeypatch.setattr(kc, "CollectSettings", spy)
    monkeypatch.delenv("KAMIS_CERT_KEY")  # stops before any request
    clock = FakeClock()
    clock.t = datetime(2026, 12, 6, 3, 0, tzinfo=UTC)
    args = cli._build_parser().parse_args(["kamis-daily", "--out-root", str(tmp_path / "out")])
    with contextlib.redirect_stdout(io.StringIO()):
        assert daily_cli.run_daily(args, clock=clock) == daily_cli.EXIT_MISSING
    assert seen == [166 * 3]


def test_daily_without_items_needs_service_items(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = cli._build_parser().parse_args(
        ["kamis-daily", "--out-root", str(tmp_path / "out"), "--catalog", str(CATALOG)]
    )
    assert daily_cli.run_daily(args) == daily_cli.EXIT_USAGE
    assert json.loads(capsys.readouterr().out)["reason"] == "CATALOG_NO_SERVICE_ITEMS"


def test_new_region_market_name_is_unknown_and_old_region_resolves() -> None:
    c = cat.load_catalog(SERVICE)
    assert c.region("3111").market_code_for("신규시장") is None
    assert c.region("3211").market_code_for("중앙") == "0320001"
