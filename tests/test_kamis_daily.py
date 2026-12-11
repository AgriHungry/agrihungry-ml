"""``kamis-daily``: KST default dates, collect -> freeze, exit codes, no price values in stdout.

Fake transport and clock only (SYNTHETIC rows, invented prices); the network is blocked by the
collector tests' ``no_network`` fixture. Existing collector/freeze behavior is not exercised
differently here: this file only adds the new entry point's tests.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from agrihungry_ml import cli, daily_cli
from agrihungry_ml.collection import kamis_probe as kp
from agrihungry_ml.preprocessing.region_daily import aggregate
from test_kamis_collector import (
    CATALOG,
    FAKE_CERT_ID,
    FAKE_CERT_KEY,
    FakeClock,
    Fetcher,
    _q,
    _row,
    assert_no_secret_in_tree,
    body,
    code,
    no_network,  # noqa: F401 - autouse fixture: blocks sockets in this module too
    raise_,
)

PRICE = "7,777"  # invented; must never reach stdout
COUNTY = {"3211": "춘천", "3214": "강릉", "3311": "청주", "3511": "전주", "3711": "포항"}


@pytest.fixture(autouse=True)
def creds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("KAMIS_CERT_KEY", FAKE_CERT_KEY)
    monkeypatch.setenv("KAMIS_CERT_ID", FAKE_CERT_ID)
    monkeypatch.chdir(tmp_path)  # no .env.local, default catalog path not resolvable here


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _clock(utc: str = "2026-12-06T03:00:00") -> FakeClock:
    clock = FakeClock()
    clock.t = datetime.fromisoformat(utc).replace(tzinfo=UTC)
    return clock


def _market_rows(url: str) -> bytes:
    q = _q(url)
    day = date.fromisoformat(q["p_startday"])
    base = {"yyyy": str(day.year), "regday": day.strftime("%m/%d")}
    county = COUNTY[q["p_countrycode"]]
    if q["p_itemcode"] == "245":
        market = _row(county, "중앙", base["regday"], PRICE, kind="양파(1kg)", item="양파")
    else:
        market = _row(county, "중앙", base["regday"], PRICE, kind="후지(10개)", item="사과")
    return body(url, rows=[_row("평균", None, base["regday"], PRICE), market])


def _with_rows(url: str) -> kp.HttpResult:
    return kp.HttpResult(200, "text/plain", _market_rows(url), 0.01)


def _no_rows(url: str) -> kp.HttpResult:
    return kp.HttpResult(200, "text/plain", body(url, rows=[]), 0.01)


def _run(
    tmp_path: Path, clock: FakeClock, fetch: Fetcher, *extra: str
) -> tuple[int, dict[str, Any], str]:
    args = cli._build_parser().parse_args(
        # The sample catalog defines no service items, so the items are named here.
        ["kamis-daily", "--out-root", str(tmp_path / "out"), "--catalog", str(CATALOG),
         "--items", "onion,apple", *extra]
    )  # fmt: skip
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = daily_cli.run_daily(args, clock=clock, fetch=fetch)
    lines = buf.getvalue().splitlines()
    assert len(lines) == 1, "stdout must be exactly one JSON line"
    return rc, json.loads(lines[0]), lines[0]


class Always:
    def __init__(self, step: Any, clock: FakeClock) -> None:
        self.inner = Fetcher([], clock)
        self.step = step

    @property
    def calls(self) -> list[dict[str, str]]:
        return self.inner.calls

    def __call__(self, url: str, timeout_s: float, max_bytes: int) -> kp.HttpResult:
        self.inner.calls.append(_q(url))
        return self.step(url)


@pytest.mark.parametrize(
    ("utc", "expected"),
    [
        ("2026-12-06T03:00:00", "2026-12-05"),  # 12:00 KST
        ("2026-12-05T14:59:59", "2026-12-04"),  # 23:59:59 KST on 12-05: 12-05 is not closed yet
        ("2026-12-05T15:00:00", "2026-12-05"),  # 00:00 KST on 12-06: yesterday is 12-05
        ("2026-12-05T23:59:59", "2026-12-05"),  # 08:59:59 KST on 12-06 (host UTC still 12-05)
        ("2026-12-06T14:59:59", "2026-12-05"),  # 23:59:59 KST on 12-06
        ("2026-12-06T15:00:00", "2026-12-06"),  # 00:00 KST on 12-07
        ("2026-12-06T23:59:59", "2026-12-06"),  # 08:59:59 KST on 12-07, host date is still 12-06
    ],
)
def test_default_dates_are_kst_yesterday(tmp_path: Path, utc: str, expected: str) -> None:
    clock = _clock(utc)
    rc, summary, _ = _run(tmp_path, clock, Always(_with_rows, clock))
    assert (rc, summary["start"], summary["end"]) == (0, expected, expected)


def test_yesterday_not_rejected_on_utc_host_during_kst_early_morning(tmp_path: Path) -> None:
    # Host UTC date is 12-05 while KST is already 12-06 00:30: yesterday (KST) = 12-05 is closed
    # for the collector, but "today" by host-local date (12-05) would have refused it.
    clock = _clock("2026-12-05T15:30:00")
    assert clock.now().date() == date(2026, 12, 5)
    rc, summary, _ = _run(tmp_path, clock, Always(_with_rows, clock))
    assert (rc, summary["end"]) == (0, "2026-12-05")


def test_success_creates_snapshot_and_exit_0(tmp_path: Path) -> None:
    clock = _clock()
    fetch = Always(_with_rows, clock)
    rc, summary, line = _run(tmp_path, clock, fetch)
    assert rc == 0 and summary["exit_code"] == 0
    assert summary["status"] == "SNAPSHOT_CREATED" and summary["complete"] is True
    assert summary["queries"] == 10 == len(fetch.calls)
    assert summary["market_rows"] == 10 and summary["market_observations"] == 10
    assert summary["market_quarantined"] == 0 and summary["market_quarantined_by_reason"] == {}
    frozen = Path(summary["snapshot"])
    assert frozen.parent == tmp_path / "out" / "frozen" and frozen.name == summary["run_id"]
    assert sorted(p.name for p in frozen.iterdir()) == [
        "manifest.json",
        "market_observations.csv",
        "market_rows.csv",
    ]
    assert (tmp_path / "out" / "runs" / summary["run_id"] / "run.json").is_file()
    assert PRICE not in line and PRICE.replace(",", "") not in line
    assert_no_secret_in_tree(tmp_path / "out")


def test_zero_market_rows_exits_10_with_snapshot(tmp_path: Path) -> None:
    clock = _clock()
    rc, summary, _ = _run(tmp_path, clock, Always(_no_rows, clock))
    assert rc == 10 and summary["status"] == "NO_MARKET_OBSERVATIONS"  # was NO_MARKET_ROWS
    assert summary["complete"] is True and summary["market_rows"] == 0
    assert summary["market_observations"] == 0 and summary["snapshot"]


def _fixed_price(price: str, *, regday_shift: int = 0):  # noqa: ANN202
    def step(url: str) -> kp.HttpResult:
        q = _q(url)
        day = date.fromisoformat(q["p_startday"]) + timedelta(days=regday_shift)
        regday = day.strftime("%m/%d")
        county = COUNTY[q["p_countrycode"]]
        if q["p_itemcode"] == "245":
            market = _row(county, "중앙", regday, price, kind="양파(1kg)", item="양파")
        else:
            market = _row(county, "중앙", regday, price, kind="후지(10개)", item="사과")
        rows = [_row("평균", None, regday, price), market]
        return kp.HttpResult(200, "text/plain", body(url, rows=rows), 0.01)

    return step


def test_all_dash_prices_exit_10_not_0(tmp_path: Path) -> None:
    # Rows exist (price "-") but no valid observation: loading would freeze the day as MISSING.
    clock = _clock()
    rc, summary, line = _run(tmp_path, clock, Always(_fixed_price("-"), clock))
    assert rc == 10 and summary["status"] == "NO_MARKET_OBSERVATIONS"
    assert summary["market_rows"] == 10 and summary["market_observations"] == 0
    assert summary["reason"] == "NO_VALID_MARKET_OBSERVATIONS"
    assert Path(summary["snapshot"]).is_dir() and summary["complete"] is True
    assert "7,777" not in line


@pytest.mark.parametrize("bad", ["0", "0.0", "0,000", "-0", "-5", "-1,000"])
def test_nonpositive_market_price_is_quarantined_and_left_out(tmp_path: Path, bad: str) -> None:
    # Per region: onion has a priced, a "-" and a nonpositive market; apple only a nonpositive one.
    def step(url: str) -> kp.HttpResult:
        q = _q(url)
        regday = date.fromisoformat(q["p_startday"]).strftime("%m/%d")
        county = COUNTY[q["p_countrycode"]]
        if q["p_itemcode"] == "245":
            rows = [
                _row(county, market, regday, price, kind="양파(1kg)", item="양파")
                for market, price in (("중앙", PRICE), ("남부", "-"), ("북부", bad))
            ]
        else:
            rows = [_row(county, "중앙", regday, bad, kind="후지(10개)", item="사과")]
        return kp.HttpResult(200, "text/plain", body(url, rows=rows), 0.01)

    clock = _clock()
    rc, summary, _ = _run(tmp_path, clock, Always(step, clock))
    assert rc == 0
    assert summary["market_quarantined_by_reason"] == {"QUARANTINE_NONPOSITIVE_PRICE": 10}
    assert (summary["market_rows"], summary["market_observations"]) == (10, 5)

    frozen = Path(summary["snapshot"])
    rows = _csv(frozen / "market_rows.csv")
    # Only what the BE loader accepts; the apple series has no row at all (not a MISSING one).
    assert {r["disposition"] for r in rows} == {"OBSERVATION", "NULL_PRICE"}
    assert {r["item_key"] for r in rows} == {"onion"}
    days = [d for series in aggregate(rows).values() for d in series]
    assert [(d.valid_market_count, d.dash_count) for d in days] == [(1, 1)] * 5
    assert len(_csv(frozen / "market_observations.csv")) == 5
    counts = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))["counts"]
    assert counts["excluded_rows"]["MARKET_NONPOSITIVE_PRICE"] == 10

    quarantined = _csv(tmp_path / "out" / "processed" / summary["run_id"] / "quarantine.csv")
    assert len(quarantined) == 10
    assert {(r["src_price"], r["price_krw"], r["price_status"]) for r in quarantined} == {
        (bad, "", "NONPOSITIVE")
    }


def test_all_nonpositive_prices_exit_10(tmp_path: Path) -> None:
    clock = _clock()
    rc, summary, _ = _run(tmp_path, clock, Always(_fixed_price("0"), clock))
    assert rc == 10 and summary["status"] == "NO_MARKET_OBSERVATIONS"
    assert (summary["market_rows"], summary["market_observations"]) == (0, 0)
    assert summary["market_quarantined_by_reason"] == {"QUARANTINE_NONPOSITIVE_PRICE": 10}


def test_all_001_responses_exit_10(tmp_path: Path) -> None:
    clock = _clock()
    rc, summary, _ = _run(tmp_path, clock, Always(code("001"), clock))
    assert rc == 10 and summary["status"] == "NO_MARKET_OBSERVATIONS"
    assert summary["market_rows"] == 0 and summary["market_observations"] == 0


def test_only_out_of_range_rows_exit_10_with_reason_and_counts(tmp_path: Path) -> None:
    # Source widened the day to other days: every row is outside the request and quarantined.
    clock = _clock()
    rc, summary, line = _run(tmp_path, clock, Always(_fixed_price(PRICE, regday_shift=-3), clock))
    assert rc == 10 and summary["status"] == "NO_MARKET_OBSERVATIONS"
    assert summary["market_rows"] == 0 and summary["market_observations"] == 0
    assert summary["market_quarantined"] == 10
    assert summary["market_quarantined_by_reason"] == {"QUARANTINE_OUT_OF_REQUEST_RANGE": 10}
    assert "OUT_OF_REQUEST_RANGE" in summary["reason"]
    assert PRICE not in line and PRICE.replace(",", "") not in line


def test_multi_day_period_with_only_some_days_observed_exits_0(tmp_path: Path) -> None:
    # One response covers 12-04 (priced) and 12-05 ("-"): the observed day is loaded (exit 0).
    def step(url: str) -> kp.HttpResult:
        q = _q(url)
        county = COUNTY[q["p_countrycode"]]
        onion = q["p_itemcode"] == "245"
        rows = []
        for day, price in ((date(2026, 12, 4), PRICE), (date(2026, 12, 5), "-")):
            regday = day.strftime("%m/%d")
            if onion:
                rows.append(_row(county, "중앙", regday, price, kind="양파(1kg)", item="양파"))
            else:
                rows.append(_row(county, "중앙", regday, price, kind="후지(10개)", item="사과"))
        return kp.HttpResult(200, "text/plain", body(url, rows=rows), 0.01)

    clock = _clock()
    fetch = Always(step, clock)
    rc, summary, _ = _run(tmp_path, clock, fetch, "--start", "2026-12-04", "--end", "2026-12-05")
    assert rc == 0 and summary["status"] == "SNAPSHOT_CREATED"
    assert summary["market_rows"] == 20 and summary["market_observations"] == 10


def test_unexpected_exception_is_3_with_one_line_and_no_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    exc_text = "SECRET-EXC-TEXT-7,777"
    from agrihungry_ml.collection import kamis_collector as kc

    def boom(*a: Any, **k: Any) -> None:
        raise RuntimeError(exc_text)

    monkeypatch.setattr(kc, "make_spec", boom)  # outside the inner try blocks' ProbeError path
    monkeypatch.setattr(daily_cli, "load_config", boom)
    clock = _clock()
    rc, summary, line = _run(tmp_path, clock, Always(_with_rows, clock))
    err = capsys.readouterr().err
    assert rc == 3 and summary["exit_code"] == 3 and summary["status"] == "FAILED"
    assert summary["reason"] == "UNEXPECTED_RuntimeError"
    assert exc_text not in line and exc_text not in err and "7,777" not in err


def test_failure_paths_never_print_prices_or_exception_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = _clock()
    for step in (code("900"), raise_("TLS_ERROR")):
        rc, _, line = _run(tmp_path / str(id(step)), clock, Always(step, clock))
        err = capsys.readouterr().err
        assert rc == 3
        for text in (line, err):
            assert PRICE not in text and PRICE.replace(",", "") not in text
            assert "Traceback" not in text


def test_start_after_end_is_nothing_to_do_without_requests(tmp_path: Path) -> None:
    clock = _clock()
    fetch = Always(_with_rows, clock)
    rc, summary, _ = _run(tmp_path, clock, fetch, "--start", "2026-12-05", "--end", "2026-12-04")
    assert rc == 10 and summary["reason"] == "START_AFTER_END" and fetch.calls == []
    assert not (tmp_path / "out").exists()


def test_end_today_or_future_is_usage_error(tmp_path: Path) -> None:
    clock = _clock("2026-12-05T15:30:00")  # KST 12-06 00:30
    fetch = Always(_with_rows, clock)
    rc, summary, _ = _run(tmp_path, clock, fetch, "--start", "2026-12-06", "--end", "2026-12-06")
    assert rc == 2 and fetch.calls == [] and not (tmp_path / "out").exists()
    assert summary["status"] == "USAGE_ERROR"


@pytest.mark.parametrize(
    ("step", "expected"),
    [(code("900"), 3), (raise_("TLS_ERROR"), 3)],
)
def test_stopped_collection_fails_without_snapshot(
    tmp_path: Path, step: Any, expected: int
) -> None:
    clock = _clock()
    fetch = Always(step, clock)
    rc, summary, _ = _run(tmp_path, clock, fetch)
    assert rc == expected and summary["status"] == "STOPPED" and summary["complete"] is False
    assert summary["snapshot"] is None and summary["market_rows"] is None
    assert not (tmp_path / "out" / "frozen").exists()
    assert len(fetch.calls) == 1  # stop conditions never retry


def test_request_budget_reached_is_incomplete_exit_5(tmp_path: Path) -> None:
    clock = _clock()
    fetch = Always(_with_rows, clock)
    rc, summary, _ = _run(tmp_path, clock, fetch, "--max-requests", "3")
    assert rc == 5 and summary["status"] == "INCOMPLETE" and len(fetch.calls) == 3
    assert not (tmp_path / "out" / "frozen").exists()


def test_existing_run_folder_is_refused_not_overwritten(tmp_path: Path) -> None:
    clock = _clock()
    rc, first, _ = _run(tmp_path, clock, Always(_with_rows, clock))
    assert rc == 0
    marker = Path(first["snapshot"]) / "manifest.json"
    before = marker.read_bytes()
    clock.t = datetime.fromisoformat("2026-12-06T03:00:00").replace(tzinfo=UTC)  # same second
    fetch = Always(_with_rows, clock)
    rc2, second, _ = _run(tmp_path, clock, fetch)
    assert rc2 == 2 and second["reason"] == "RUN_ALREADY_EXISTS" and fetch.calls == []
    assert marker.read_bytes() == before


def test_missing_credentials_send_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KAMIS_CERT_KEY")
    clock = _clock()
    fetch = Always(_with_rows, clock)
    rc, summary, _ = _run(tmp_path, clock, fetch)
    assert rc == 1 and fetch.calls == [] and summary["status"] == "MISSING_CREDENTIALS"
    assert not (tmp_path / "out").exists()


def test_main_help_lists_command_and_unknown_items_are_usage_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = _clock()
    rc, summary, _ = _run(tmp_path, clock, Always(_with_rows, clock), "--items", "nope")
    assert rc == 2 and summary["status"] == "USAGE_ERROR"
    with pytest.raises(SystemExit):
        cli.main(["kamis-daily", "--help"])
    assert "kamis-daily" in capsys.readouterr().out
