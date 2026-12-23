"""SCRUM-125 ``wholesale-collect``: resume, skipping, exit codes, no secrets. Fake transport."""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.parse
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from agrihungry_ml import wholesale_cli as wc
from agrihungry_ml.cli import main
from agrihungry_ml.collection import wholesale_daily as wd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "wholesale_items.json"
KEY = "SECRET+KEY/value=="
TODAY = date(2026, 12, 11)  # Friday; yesterday is Thursday


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # never a developer's own .env.local
    monkeypatch.setenv("KMA_SERVICE_KEY", KEY)
    monkeypatch.setattr("time.sleep", lambda s: None)


def row(small: str, qty: float, amount: float) -> dict[str, str]:
    return {
        "gds_sclsf_cd": small,
        "unit_nm": "kg",
        "unit_tot_qty": str(qty),
        "totprc": str(amount),
    }


def body(rows: list[dict[str, str]]) -> str:
    return json.dumps(
        {
            "response": {
                "header": {"resultCode": "0", "resultMsg": "ok"},
                "body": {"totalCount": len(rows), "items": {"item": rows}},
            }
        }
    )


class Source:
    """Answers every request; ``answers[day]`` overrides a day with text or an exception."""

    def __init__(self, answers: dict[str, Any] | None = None) -> None:
        self.answers = answers or {}
        self.requests: list[tuple[str, str]] = []

    def __call__(self, url: str) -> str:
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        day = query["cond[trd_clcln_ymd::EQ]"]
        self.requests.append((day, query["cond[gds_mclsf_cd::EQ]"]))
        answer = self.answers.get(day)
        if isinstance(answer, list):
            answer = answer.pop(0) if answer else None
        if isinstance(answer, BaseException):
            raise answer
        if answer is not None:
            return answer
        return body([row("01", 100, 90000), row("98", 50, 10000)])


def args(tmp: Path, *extra: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    wc.add_parser(parser.add_subparsers(dest="command"))
    return parser.parse_args(
        ["wholesale-collect", "--data-dir", str(tmp), "--mapping", str(CONFIG), *extra]
    )


def run(tmp: Path, source: Source, capsys: Any, *extra: str) -> tuple[int, dict[str, Any], str]:
    code = wc.run(args(tmp, *extra), today=TODAY, fetch=source)
    out = capsys.readouterr()
    assert len(out.out.strip().splitlines()) == 1
    return code, json.loads(out.out), out.out + out.err


def csv_rows(tmp: Path) -> dict[str, dict[date, tuple[float, float]]]:
    return wd.read_daily_csv(tmp / wd.CSV_FILE).rows


TWO = ("--items", "onion,apple", "--lookback-days", "7")


def test_default_run_fills_the_lookback_and_a_rerun_sends_nothing(
    tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = Source()
    code, summary, _ = run(tmp_path, source, capsys, *TWO)
    assert (code, summary["status"]) == (0, "UPDATED")
    assert (summary["start"], summary["end"]) == ("2026-12-04", "2026-12-10")
    assert len(source.requests) == 12 == summary["requests"]  # 6 days (no Sunday) x 2 items
    assert source.requests[0][0] == source.requests[1][0] == "2026-12-10"  # newest first
    assert date(2026, 12, 6) not in csv_rows(tmp_path)["onion"]
    # onion excludes the imported small class, apple takes every variety
    assert csv_rows(tmp_path)["onion"][date(2026, 12, 10)] == (100.0, 90000.0)
    assert csv_rows(tmp_path)["apple"][date(2026, 12, 10)] == (150.0, 100000.0)

    monkeypatch.delenv("KMA_SERVICE_KEY")  # nothing to ask for: no key needed
    again = Source()
    code, summary, _ = run(tmp_path, again, capsys, *TWO)
    assert (code, summary["status"], again.requests) == (0, "UP_TO_DATE", [])


def test_only_missing_days_are_requested_and_stored_pages_are_reused(
    tmp_path: Path, capsys: Any
) -> None:
    run(tmp_path, Source(), capsys, "--items", "onion", "--lookback-days", "2")
    source = Source()
    run(tmp_path, source, capsys, "--items", "onion", "--lookback-days", "4")
    assert [d for d, _ in source.requests] == ["2026-12-08", "2026-12-07"]
    before = csv_rows(tmp_path)
    (tmp_path / wd.CSV_FILE).unlink()  # e.g. after a mapping change: rebuilt from raw pages
    source = Source()
    code, summary, _ = run(tmp_path, source, capsys, "--items", "onion", "--lookback-days", "4")
    assert (code, source.requests, summary["rows_from_stored_pages"]) == (0, [], 4)
    assert csv_rows(tmp_path) == before


def test_empty_answers_are_final_only_for_old_days(tmp_path: Path, capsys: Any) -> None:
    empty = {"2026-12-10": body([]), "2026-12-01": body([])}
    one = ("--items", "onion", "--start", "2026-12-10", "--end", "2026-12-10")
    code, summary, _ = run(tmp_path, Source(dict(empty)), capsys, *one)
    assert (code, summary["status"], summary["unpublished"]) == (10, "NOTHING_NEW", 1)
    assert not (tmp_path / wd.CSV_FILE).exists()
    code, _, _ = run(tmp_path, Source(), capsys, *one)  # published later: asked again
    assert code == 0 and date(2026, 12, 10) in csv_rows(tmp_path)["onion"]
    run(
        tmp_path,
        Source(dict(empty)),
        capsys,
        "--items",
        "onion",
        "--start",
        "2026-12-01",
        "--end",
        "2026-12-01",
    )
    assert csv_rows(tmp_path)["onion"][date(2026, 12, 1)] == (0.0, 0.0)


def test_budget_stop_keeps_equal_lengths_and_resumes(tmp_path: Path, capsys: Any) -> None:
    code, summary, _ = run(tmp_path, Source(), capsys, *TWO, "--max-requests", "4")
    assert (code, summary["status"], summary["missing"]) == (5, "INCOMPLETE", 8)
    rows = csv_rows(tmp_path)
    assert sorted(rows["onion"]) == sorted(rows["apple"]) and len(rows["onion"]) == 2
    code, summary, _ = run(tmp_path, Source(), capsys, *TWO)
    assert (code, summary["requests"]) == (0, 8)


def test_per_day_cap_counts_earlier_runs(tmp_path: Path, capsys: Any) -> None:
    run(tmp_path, Source(), capsys, *TWO, "--max-requests", "4")
    source = Source()
    code, summary, _ = run(tmp_path, source, capsys, *TWO, "--max-per-day", "5")
    assert (code, summary["reason"], len(source.requests)) == (5, "MAX_PER_DAY_REACHED", 1)


def _http(status: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(f"https://x/?serviceKey={KEY}", status, "no", None, None)


@pytest.mark.parametrize(
    ("answer", "reason", "attempts"),
    [
        (_http(429), "SOURCE_LIMIT_OR_BLOCKED_HTTP_429", 1),
        ("<x><returnReasonCode>22</returnReasonCode></x>", "SOURCE_LIMIT_OR_BLOCKED", 1),
        ("LIMITED_NUMBER_OF_SERVICE_REQUESTS_EXCEEDS_ERROR", "SOURCE_LIMIT_OR_BLOCKED", 1),
        (_http(503), "HTTP_503", 2),
        (urllib.error.URLError(f"failed {KEY}"), "NETWORK_ERROR", 2),
        (f"<html>{KEY}</html>", "RESPONSE_NOT_UNDERSTOOD", 1),
        (
            json.dumps({"response": {"header": {"resultCode": "99", "resultMsg": KEY}, "body": 0}}),
            "SOURCE_RESULT_99",
            1,
        ),
    ],
)
def test_source_failures_stop_with_a_fixed_code_and_no_secret(
    tmp_path: Path, capsys: Any, answer: Any, reason: str, attempts: int
) -> None:
    source = Source({"2026-12-10": answer})
    code, summary, text = run(tmp_path, source, capsys, *TWO)
    assert (code, summary["status"], summary["reason"]) == (3, "STOPPED", reason)
    assert len(source.requests) == attempts  # stopped at the first failing request
    files = "".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*") if p.is_file())
    for secret in (KEY, urllib.parse.quote_plus(KEY), "serviceKey", "https://"):
        assert secret not in text + files


def test_a_single_503_is_retried_once(tmp_path: Path, capsys: Any) -> None:
    source = Source({"2026-12-10": [_http(503)]})
    code, summary, _ = run(tmp_path, source, capsys, *TWO)
    assert (code, summary["requests"]) == (0, 13)


def test_missing_key_and_usage_errors(
    tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    for extra in (
        ("--end", "2026-12-11"),
        ("--start", "2026-12-10", "--end", "2026-12-01"),
        ("--items", "lettuce"),
        ("--workers", "9"),
    ):
        code, summary, _ = run(tmp_path, Source(), capsys, *extra)
        assert (code, summary["status"]) == (2, "USAGE_ERROR")
    # Blank wins over the file, so no key is found even next to a .env.local that has one.
    monkeypatch.setenv("KMA_SERVICE_KEY", "")
    (tmp_path / ".env.local").write_text("KMA_SERVICE_KEY=from-file\n", encoding="utf-8")
    source = Source()
    code, summary, _ = run(tmp_path, source, capsys, *TWO)
    assert (code, summary["status"], source.requests) == (1, "MISSING_CREDENTIALS", [])


def test_a_cut_off_line_does_not_swallow_the_next_row(tmp_path: Path, capsys: Any) -> None:
    run(tmp_path, Source(), capsys, "--items", "onion", "--lookback-days", "1")
    with (tmp_path / wd.CSV_FILE).open("a", encoding="utf-8") as fh:
        fh.write("onion,2026-12-0")
    run(tmp_path, Source(), capsys, "--items", "onion", "--lookback-days", "2")
    daily = wd.read_daily_csv(tmp_path / wd.CSV_FILE)
    assert daily.lines_skipped == 1 and len(daily.rows["onion"]) == 2


def test_the_command_is_registered(tmp_path: Path, capsys: Any) -> None:
    end = date.today() + timedelta(days=30)
    assert main(["wholesale-collect", "--data-dir", str(tmp_path), "--end", end.isoformat()]) == 2
    assert json.loads(capsys.readouterr().out)["command"] == "wholesale-collect"


def test_the_service_mapping() -> None:
    mapping = wd.load_mapping(CONFIG)
    catalog = json.loads((ROOT / "config" / "kamis_service_catalog.json").read_text("utf-8"))
    service = {i["key"] for i in catalog["items"] if "service" in i}
    listed = {i["item_key"] for i in json.loads(CONFIG.read_text("utf-8"))["items"]}
    assert listed == service  # every service item says whether it has a wholesale counterpart
    assert service - set(mapping) == {"lettuce"}
    assert {k for k, v in mapping.items() if v.use_in_model} == {"onion", "apple"}
    assert [mapping["garlic"].takes(c) for c in ("42", "43", "07")] == [True, True, False]
