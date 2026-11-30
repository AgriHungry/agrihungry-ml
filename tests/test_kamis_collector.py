"""Offline tests for the KAMIS sample catalog, plan, resumable collector and quality outputs.

All responses here are SYNTHETIC (shaped like the observed 2026-11-30 000 response:
``data.error_code`` + ``data.item`` rows, credentials echoed as ``condition.item.p_key/p_id``).
Prices/dates are invented. 001/200/900 bodies were never observed live; their shapes here
follow the probe's documented assumption (``data.error_code``). No network is used.
"""

import json
import socket
import urllib.parse
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from agrihungry_ml.cli import main
from agrihungry_ml.collection import kamis_catalog as cat
from agrihungry_ml.collection import kamis_collector as kc
from agrihungry_ml.collection import kamis_probe as kp
from agrihungry_ml.config import KAMIS_CERT_ID, KAMIS_CERT_KEY, KamisCredentials
from agrihungry_ml.preprocessing import kamis_quality as kq

REPO = Path(__file__).resolve().parents[1]
CATALOG = REPO / "config" / "kamis_sample_catalog.json"
FAKE_CERT_KEY = "fake-key/SENTINEL+7f3a-0000-1111"
FAKE_CERT_ID = "fake.id@SENTINEL_91bc"
CREDS = KamisCredentials(cert_key=FAKE_CERT_KEY, cert_id=FAKE_CERT_ID)
KST = timezone(timedelta(hours=9))


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


class FakeClock:
    def __init__(self) -> None:
        self.t = datetime(2026, 11, 30, 10, 0, 0, tzinfo=KST)
        self.mono = 1000.0
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        return self.t

    def monotonic(self) -> float:
        return self.mono

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.advance(seconds)

    def advance(self, seconds: float) -> None:
        self.t += timedelta(seconds=seconds)
        self.mono += seconds


# ------------------------------------------------------------- synthetic responses


def _q(url: str) -> dict[str, str]:
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))


def synthetic_rows(q: dict[str, str]) -> list[dict[str, object]]:
    """평균/평년 + one market row per weekday in the requested fragment (synthetic)."""
    start, end = date.fromisoformat(q["p_startday"]), date.fromisoformat(q["p_endday"])
    names = {"211": ("배추", "가을(1포기)"), "411": ("사과", "후지(10개)")}
    county = {"3211": ("춘천", "중앙"), "3311": ("청주", "육거리")}
    item, kind = names.get(q["p_itemcode"], ("무", "가을(1개)"))
    cname, market = county.get(q["p_countrycode"], ("강릉", "중앙"))
    rows: list[dict[str, object]] = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            base = {"yyyy": str(d.year), "regday": d.strftime("%m/%d")}
            agg = {"itemname": None, "kindname": None, "marketname": None}
            rows.append({**agg, "countyname": "평균", **base, "price": "2,970"})
            rows.append({**agg, "countyname": "평년", **base, "price": "3,457"})
            rows.append(
                {
                    "itemname": item,
                    "kindname": kind,
                    "countyname": cname,
                    "marketname": market,
                    **base,
                    "price": "2,970",
                }
            )
        d += timedelta(days=1)
    return rows


def body(url: str, code: str = "000", rows: list | None = None) -> bytes:
    q = _q(url)
    cond = {
        "item": {
            "p_startday": q["p_startday"],
            "p_endday": q["p_endday"],
            "p_countycode": q["p_countrycode"],
            "p_key": q["p_cert_key"],
            "p_id": q["p_cert_id"],
        }
    }
    data: dict[str, object] = {"error_code": code}
    if code == "000":
        data["item"] = synthetic_rows(q) if rows is None else rows
    return json.dumps({"condition": cond, "data": data}, ensure_ascii=False).encode()


class Fetcher:
    """Scripted fetcher: each script entry is a callable(url) -> HttpResult or raises."""

    def __init__(self, script=None, clock: FakeClock | None = None) -> None:  # noqa: ANN001
        self.script = list(script or [])
        self.calls: list[dict[str, str]] = []
        self.call_monos: list[float] = []
        self.clock = clock

    def __call__(self, url: str, timeout_s: float, max_bytes: int) -> kp.HttpResult:
        self.calls.append(_q(url))
        if self.clock:
            self.call_monos.append(self.clock.mono)
        step = self.script.pop(0) if self.script else ok
        return step(url)


def ok(url: str) -> kp.HttpResult:
    return kp.HttpResult(200, "text/plain;charset=UTF-8", body(url), 0.01)


def code(c: str):  # noqa: ANN201
    return lambda url: kp.HttpResult(200, "text/plain", body(url, c), 0.01)


def raise_(c: str, retry_after: kp.RetryAfter | None = None):  # noqa: ANN201
    def f(url: str) -> kp.HttpResult:
        raise kp.ProbeError(c, retry_after)

    return f


def new_run(
    tmp_path: Path,
    clock: FakeClock,
    *,
    start: date = date(2026, 11, 2),
    end: date = date(2026, 11, 6),
    regions: list[str] | None = None,
    items: list[str] | None = None,
) -> kc.Run:
    spec = kc.make_spec(CATALOG, start, end, regions or ["3211"], items or ["cabbage"])
    run = kc.open_run(tmp_path / "run", spec, create=True, clock=clock)
    assert run is not None
    return run


def reopen(run: kc.Run, clock: FakeClock, **kw: object) -> kc.Run:
    again = kc.open_run(run.run_dir, run.spec, create=True, clock=clock, **kw)  # type: ignore[arg-type]
    assert again is not None
    return again


def settings(**kw: object) -> kc.CollectSettings:
    base: dict[str, object] = {"max_requests": 50, "min_interval_s": 1.0}
    base.update(kw)
    return kc.CollectSettings(**base)  # type: ignore[arg-type]


def assert_no_secret_in_tree(root: Path) -> None:
    forms = []
    for s in (FAKE_CERT_KEY, FAKE_CERT_ID):
        forms += [s, urllib.parse.quote(s, safe=""), urllib.parse.quote_plus(s, safe="")]
    for p in root.rglob("*"):
        if p.is_file():
            text = p.read_text(encoding="utf-8")
            for f in forms:
                assert f not in text, p.name
        for f in forms:
            assert f not in str(p)


# ------------------------------------------------------------- periods and plan


def test_split_period_within_years_no_gap_no_overlap() -> None:
    frags = cat.split_period(date(2022, 11, 30), date(2026, 11, 29))
    assert frags[0] == (date(2022, 11, 30), date(2022, 12, 31))
    assert (date(2024, 1, 1), date(2024, 12, 30)) in frags  # leap year: 365 + 1
    assert (date(2024, 12, 31), date(2024, 12, 31)) in frags
    assert frags[-1] == (date(2026, 1, 1), date(2026, 11, 29))
    assert len(frags) == 6
    for (_, a_end), (b_start, _) in zip(frags, frags[1:], strict=False):
        assert b_start == a_end + timedelta(days=1)
    for a, b in frags:
        assert a.year == b.year and (b - a).days + 1 <= cat.MAX_FRAGMENT_DAYS
    assert (
        sum((b - a).days + 1 for a, b in frags)
        == (date(2026, 11, 29) - date(2022, 11, 30)).days + 1
    )


def test_split_period_single_day_and_invalid_order() -> None:
    assert cat.split_period(date(2025, 3, 1), date(2025, 3, 1)) == [
        (date(2025, 3, 1), date(2025, 3, 1))
    ]
    with pytest.raises(cat.CatalogError, match="INVALID_PERIOD_ORDER"):
        cat.split_period(date(2025, 3, 2), date(2025, 3, 1))


def test_actual_catalog_plan_counts_and_determinism() -> None:
    catalog = cat.load_catalog(CATALOG)
    assert [i.key for i in catalog.items] == ["cabbage", "radish", "onion", "apple"]
    assert [r.country_code for r in catalog.regions] == ["3211", "3214", "3311", "3511", "3711"]
    full = cat.build_plan(catalog, date(2022, 11, 30), date(2026, 11, 29))
    pilot = cat.build_plan(catalog, date(2026, 10, 31), date(2026, 11, 29))
    assert (len(full), len(pilot)) == (120, 20)
    again = cat.build_plan(catalog, date(2022, 11, 30), date(2026, 11, 29))
    assert cat.plan_fingerprint(full) == cat.plan_fingerprint(again)
    # Filter order does not change the plan.
    a = cat.build_plan(catalog, date(2026, 11, 2), date(2026, 11, 6), regions=["3311", "3211"])
    b = cat.build_plan(catalog, date(2026, 11, 2), date(2026, 11, 6), regions=["3211", "3311"])
    assert [p.query_id for p in a] == [p.query_id for p in b]


@pytest.mark.parametrize(
    ("kw", "err"),
    [
        ({"regions": ["3211", "3211"]}, "DUPLICATE_REGION"),
        ({"regions": ["9999"]}, "UNKNOWN_REGION"),
        ({"items": ["banana"]}, "UNKNOWN_ITEM"),
    ],
)
def test_plan_rejects_bad_filters(kw: dict, err: str) -> None:
    catalog = cat.load_catalog(CATALOG)
    with pytest.raises(cat.CatalogError, match=err):
        cat.build_plan(catalog, date(2026, 11, 2), date(2026, 11, 6), **kw)


def _raw_catalog() -> dict:
    return json.loads(CATALOG.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("mutate", "err"),
    [
        (lambda c: c["items"][0].update(verification="PENDING"), "CATALOG_ITEM_NOT_VERIFIED"),
        (lambda c: c["items"][0].update(kind_code="3"), "CATALOG_KIND_CODE_INVALID"),
        (lambda c: c["items"][1].update(key="cabbage"), "CATALOG_DUPLICATE_ITEM_KEY"),
        (
            lambda c: c["items"].append(dict(c["items"][0], key="dup")),
            "CATALOG_DUPLICATE_ITEM_SPEC",
        ),
        (lambda c: c["items"][0].update(rank_code="06"), "CATALOG_RANK_NOT_IN_TABLE"),
        (lambda c: c["regions"].append(c["regions"][0]), "CATALOG_DUPLICATE_REGION"),
        (lambda c: c["source"].update(price_type="WHOLESALE"), "CATALOG_SOURCE_MISMATCH"),
    ],
)
def test_catalog_validation(mutate, err: str) -> None:  # noqa: ANN001
    raw = _raw_catalog()
    mutate(raw)
    with pytest.raises(cat.CatalogError, match=err):
        cat.parse_catalog(raw)


def test_make_spec_rejects_today_or_future_end() -> None:
    with pytest.raises(kc.CollectError, match="PERIOD_END_NOT_IN_PAST"):
        kc.make_spec(CATALOG, date(2026, 11, 1), date(2026, 11, 30), today=date(2026, 11, 30))


# ------------------------------------------------------------- retry-after parsing


def test_parse_retry_after() -> None:
    assert kp.parse_retry_after("120") == kp.RetryAfter(seconds=120)
    ra = kp.parse_retry_after("Mon, 30 Nov 2026 01:05:00 GMT")
    assert ra is not None and ra.at_utc == datetime(2026, 11, 30, 1, 5, tzinfo=UTC)
    now = datetime(2026, 11, 30, 10, 0, tzinfo=KST)  # 01:00 UTC
    assert ra.delay_from(now) == 300.0
    for bad in (None, "", "soon", "-5", "1.5", "x" * 100):
        assert kp.parse_retry_after(bad) is None


# ------------------------------------------------------------- collection outcomes


def test_complete_run_and_resume_sends_nothing_and_outputs_identical(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(
        tmp_path, clock, start=date(2024, 12, 30), end=date(2025, 1, 2), regions=["3211", "3311"]
    )
    fetch = Fetcher(clock=clock)
    res = kc.collect(run, CREDS, settings(), clock=clock, fetch=fetch)
    assert res.status == kc.COMPLETE and res.requests_sent == 4
    assert {(c["p_startday"], c["p_endday"]) for c in fetch.calls} == {
        ("2024-12-30", "2024-12-31"),
        ("2025-01-01", "2025-01-02"),
    }
    out1 = kq.build_outputs(run, tmp_path / "p1", tmp_path / "r1")

    clock.advance(3600)
    run2 = reopen(run, clock)
    fetch2 = Fetcher()
    res2 = kc.collect(run2, CREDS, settings(), clock=clock, fetch=fetch2)
    assert res2.status == kc.COMPLETE and res2.requests_sent == 0 and fetch2.calls == []
    out2 = kq.build_outputs(run2, tmp_path / "p2", tmp_path / "r2")
    assert out1 == out2
    for name in ("rows.csv", "observations.csv", "quarantine.csv", "sample_metadata.json"):
        assert (tmp_path / "p1" / name).read_bytes() == (tmp_path / "p2" / name).read_bytes()
    assert_no_secret_in_tree(tmp_path)


def test_source_001_is_recorded_and_collection_continues(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock, regions=["3211", "3311"])
    fetch = Fetcher([code("001"), ok])
    res = kc.collect(run, CREDS, settings(), clock=clock, fetch=fetch)
    assert res.status == kc.COMPLETE and len(fetch.calls) == 2
    assert res.state_counts[kc.DONE_001] == 1 and res.state_counts[kc.DONE_000] == 1
    kq.build_outputs(run, tmp_path / "p", tmp_path / "r")
    report = json.loads((tmp_path / "r" / "quality.json").read_text(encoding="utf-8"))
    by_region = {r["country_code"]: r for r in report["requests"]}
    assert by_region["3211"]["DONE_001"] == 1  # no-data is neither failure nor closure


@pytest.mark.parametrize(
    "step",
    [code("200"), code("900"), code("777"), raise_("TLS_ERROR"), raise_("REDIRECT_REFUSED"),
     raise_("HTTP_404"), raise_("NON_JSON_RESPONSE")],
)  # fmt: skip
def test_stop_conditions_never_retry(tmp_path: Path, step) -> None:  # noqa: ANN001
    clock = FakeClock()
    run = new_run(tmp_path, clock, regions=["3211", "3311"])
    fetch = Fetcher([step])
    res = kc.collect(run, CREDS, settings(), clock=clock, fetch=fetch)
    assert res.status == kc.STOPPED and len(fetch.calls) == 1
    assert res.state_counts[kc.FAILED] == 1 and res.state_counts[kc.PENDING] == 1
    # Resume without --retry-failed refuses to send anything.
    fetch2 = Fetcher()
    res2 = kc.collect(reopen(run, clock), CREDS, settings(), clock=clock, fetch=fetch2)
    assert (res2.status, res2.reason, fetch2.calls) == (kc.STOPPED, "PREVIOUS_FAILURE", [])
    # Explicit requeue after fixing the cause.
    res3 = kc.collect(
        reopen(run, clock), CREDS, settings(retry_failed=True), clock=clock, fetch=Fetcher()
    )
    assert res3.status == kc.COMPLETE


def test_malformed_000_stops(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock)
    bad = lambda url: kp.HttpResult(200, "text/plain", body(url, rows={"x": 1}), 0.01)  # noqa: E731
    res = kc.collect(run, CREDS, settings(), clock=clock, fetch=Fetcher([bad]))
    assert (res.status, res.reason) == (kc.STOPPED, "MALFORMED_SOURCE_000")


def test_transient_retry_with_backoff_then_success(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock)
    fetch = Fetcher([raise_("TIMEOUT"), raise_("HTTP_502"), ok], clock)
    res = kc.collect(run, CREDS, settings(backoff_base_s=5.0), clock=clock, fetch=fetch)
    assert res.status == kc.COMPLETE and res.requests_sent == 3
    assert clock.sleeps == [5.0, 10.0]
    attempts = run.checkpoint["queries"][run.plan[0].query_id]["attempts"]
    assert [a["outcome"] for a in attempts] == ["TIMEOUT", "HTTP_502", "SOURCE_000"]
    # Every attempt keeps its own evidence file.
    assert len(list(run.raw_dir.glob("*.manifest.json"))) == 3


def test_retry_after_seconds_honored(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock)
    fetch = Fetcher([raise_("HTTP_429", kp.RetryAfter(seconds=30)), ok], clock)
    res = kc.collect(run, CREDS, settings(), clock=clock, fetch=fetch)
    assert res.status == kc.COMPLETE
    assert clock.sleeps == [30.0]
    assert fetch.call_monos[1] - fetch.call_monos[0] >= 30.0
    first = run.checkpoint["queries"][run.plan[0].query_id]["attempts"][0]
    assert first["retry_after"] == {"seconds": 30, "at_utc": None}


def test_retry_after_beyond_wait_budget_defers_and_does_not_retry_early(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock)
    at = (clock.now() + timedelta(seconds=900)).astimezone(UTC)
    fetch = Fetcher([raise_("HTTP_503", kp.RetryAfter(at_utc=at))])
    res = kc.collect(run, CREDS, settings(max_wait_s=60), clock=clock, fetch=fetch)
    assert res.status == kc.INCOMPLETE_DEFERRED and len(fetch.calls) == 1
    assert clock.sleeps == []  # no unbounded sleep
    assert datetime.fromisoformat(res.retry_not_before) == clock.now() + timedelta(seconds=900)

    clock.advance(100)  # still before not-before
    fetch2 = Fetcher()
    res2 = kc.collect(reopen(run, clock), CREDS, settings(), clock=clock, fetch=fetch2)
    assert res2.status == kc.INCOMPLETE_DEFERRED and fetch2.calls == []

    clock.advance(800)
    res3 = kc.collect(reopen(run, clock), CREDS, settings(), clock=clock, fetch=Fetcher())
    assert res3.status == kc.COMPLETE


def test_retries_are_capped(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock)
    fetch = Fetcher([raise_("HTTP_500")] * 10)
    res = kc.collect(
        run, CREDS, settings(max_attempts=3, backoff_base_s=0), clock=clock, fetch=fetch
    )
    assert (res.status, res.reason, len(fetch.calls)) == (kc.STOPPED, "RETRY_EXHAUSTED", 3)


def test_pacing_and_request_budget(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock, regions=["3211", "3311"], items=["cabbage", "apple"])
    fetch = Fetcher(clock=clock)
    res = kc.collect(
        run, CREDS, settings(max_requests=3, min_interval_s=2.5), clock=clock, fetch=fetch
    )
    assert (res.status, res.requests_sent) == (kc.INCOMPLETE_BUDGET, 3)
    gaps = [b - a for a, b in zip(fetch.call_monos, fetch.call_monos[1:], strict=False)]
    assert gaps and all(g >= 2.5 for g in gaps)
    res2 = kc.collect(reopen(run, clock), CREDS, settings(), clock=clock, fetch=Fetcher())
    assert (res2.status, res2.requests_sent) == (kc.COMPLETE, 1)


def test_settings_bounds() -> None:
    for kw in ({"min_interval_s": 0.5}, {"max_requests": 0}, {"max_attempts": 9},
               {"timeout_s": 120}, {"max_wait_s": 10_000}):  # fmt: skip
        with pytest.raises(kc.CollectError):
            settings(**kw)


# ------------------------------------------------------------- crash / resume / integrity


def test_interrupted_request_is_not_marked_done_and_is_requeued(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock, regions=["3211", "3311"])

    def crash(url: str) -> kp.HttpResult:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        kc.collect(run, CREDS, settings(), clock=clock, fetch=Fetcher([ok, crash]))
    saved = json.loads((run.run_dir / "checkpoint.json").read_text(encoding="utf-8"))
    states = [saved["queries"][q.query_id]["state"] for q in run.plan]
    assert states == [kc.DONE_000, kc.IN_PROGRESS]

    run2 = reopen(run, clock)
    assert any("interrupted" in n for n in run2.notes)
    fetch = Fetcher()
    res = kc.collect(run2, CREDS, settings(), clock=clock, fetch=fetch)
    assert res.status == kc.COMPLETE and len(fetch.calls) == 1  # only the interrupted one
    assert fetch.calls[0]["p_countrycode"] == "3311"
    assert not list(run.run_dir.glob(".*tmp*"))


def test_changed_artifact_refused_unless_requeued(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock)
    kc.collect(run, CREDS, settings(), clock=clock, fetch=Fetcher())
    done = run.checkpoint["queries"][run.plan[0].query_id]["completed"]
    artifact = run.raw_dir / done["artifact"]
    artifact.write_bytes(artifact.read_bytes() + b" ")
    with pytest.raises(kc.CollectError, match="COMPLETED_ARTIFACT_MISSING_OR_CHANGED"):
        reopen(run, clock)
    with pytest.raises(kc.CollectError, match="COMPLETED_ARTIFACT_MISSING_OR_CHANGED"):
        kq.build_outputs(run, tmp_path / "p", tmp_path / "r")
    run2 = reopen(run, clock, requeue_invalid=True)
    fetch = Fetcher()
    assert kc.collect(run2, CREDS, settings(), clock=clock, fetch=fetch).status == kc.COMPLETE
    assert len(fetch.calls) == 1
    assert artifact.exists()  # earlier attempt evidence is never deleted or overwritten


def test_run_identity_changes_are_refused(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock)
    other = kc.make_spec(CATALOG, date(2026, 11, 2), date(2026, 11, 7), ["3211"], ["cabbage"])
    with pytest.raises(kc.CollectError, match="RUN_IDENTITY_MISMATCH"):
        kc.open_run(run.run_dir, other, create=True, clock=clock)
    changed = _raw_catalog()
    changed["items"][0]["unit"] = "2포기"
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
    spec = kc.make_spec(path, date(2026, 11, 2), date(2026, 11, 6), ["3211"], ["cabbage"])
    with pytest.raises(kc.CollectError, match="RUN_IDENTITY_MISMATCH"):
        kc.open_run(run.run_dir, spec, create=True, clock=clock)


def test_run_manifest_contents(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock)
    kc.collect(run, CREDS, settings(), clock=clock, fetch=Fetcher())
    m = json.loads((run.run_dir / "run.json").read_text(encoding="utf-8"))
    assert m["source"]["price_type"] == "RETAIL" and m["source"]["currency"] == "KRW"
    assert m["period"] == {"start": "2026-11-02", "end": "2026-11-06"}
    assert m["created_at"] == "2026-11-30T10:00:00+09:00"
    assert {"version", "revision", "dirty"} <= set(m["code"])
    assert m["credential_params"] == {"p_cert_key": "<REDACTED>", "p_cert_id": "<REDACTED>"}
    session = json.loads((run.run_dir / "checkpoint.json").read_text(encoding="utf-8"))["sessions"][
        -1
    ]
    assert session["result"] == kc.COMPLETE and session["state_counts"][kc.DONE_000] == 1
    artifact = (
        run.raw_dir / run.checkpoint["queries"][run.plan[0].query_id]["completed"]["artifact"]
    )
    echoed = json.loads(artifact.read_text(encoding="utf-8"))["condition"]["item"]
    assert echoed["p_key"] == echoed["p_id"] == "<REDACTED>"
    assert_no_secret_in_tree(tmp_path)


# ------------------------------------------------------------- normalization rules


def _row(county, market, regday, price, kind="가을(1포기)", item="배추", yyyy="2026"):  # noqa: ANN001, ANN201
    is_agg = market is None
    return {
        "itemname": None if is_agg else item,
        "kindname": None if is_agg else kind,
        "countyname": county,
        "marketname": market,
        "yyyy": yyyy,
        "regday": regday,
        "price": price,
    }


def _run_with_rows(tmp_path: Path, rows: list[dict]) -> tuple[kc.Run, Path, Path]:
    clock = FakeClock()
    run = new_run(tmp_path, clock)
    step = lambda url: kp.HttpResult(200, "text/plain", body(url, rows=rows), 0.01)  # noqa: E731
    kc.collect(run, CREDS, settings(), clock=clock, fetch=Fetcher([step]))
    kq.build_outputs(run, tmp_path / "p", tmp_path / "r")
    return run, tmp_path / "p", tmp_path / "r"


def _csv(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_normalization_rules(tmp_path: Path) -> None:
    rows = [
        _row("평균", None, "11/02", "2,970"),
        _row("평년", None, "11/02", "3,457"),
        _row("춘천", "중앙", "11/02", "2,970"),
        _row("춘천", "중앙", "11/02", "2,970"),  # identical duplicate -> collapsed
        _row("춘천", "중앙", "11/03", "3,000"),
        _row("춘천", "중앙", "11/03", "3,100"),  # conflict -> both quarantined
        _row("춘천", "중앙", "11/04", None),  # null -> null, never 0
        _row("춘천", "중앙", "11/05", "-"),
        _row("춘천", "중앙", "11/06", "12a"),  # invalid price
        _row("춘천", "중앙", "11/31", "1,000"),  # invalid date
        _row("춘천", "중앙", "11/09", "1,000"),  # outside request fragment
        _row("춘천", "중앙", "11/02", "1,000", kind="가을(2포기)"),  # unit mismatch
        _row("춘천", "신규시장", "11/02", "2,500"),  # market not in official table
        {"countyname": None, "marketname": None, "yyyy": "2026", "regday": "11/02", "price": "1"},
    ]
    _, pdir, rdir = _run_with_rows(tmp_path, rows)
    all_rows = _csv(pdir / "rows.csv")
    assert len(all_rows) == len(rows)  # every source row preserved
    disp = [r["disposition"] for r in all_rows]
    assert disp == [
        "OBSERVATION", "OBSERVATION", "OBSERVATION", "DUPLICATE_COLLAPSED",
        "QUARANTINE_CONFLICT", "QUARANTINE_CONFLICT", "NULL_PRICE", "NULL_PRICE",
        "QUARANTINE_INVALID_PRICE", "QUARANTINE_INVALID_DATE",
        "QUARANTINE_OUT_OF_REQUEST_RANGE", "QUARANTINE_UNIT_MISMATCH", "OBSERVATION",
        "QUARANTINE_UNCLASSIFIED_ROW",
    ]  # fmt: skip
    assert [r["row_type"] for r in all_rows[:3]] == [
        kq.SOURCE_AVERAGE,
        kq.SOURCE_NORMAL_YEAR,
        kq.MARKET,
    ]
    assert all_rows[6]["price_krw"] == "" and all_rows[6]["price_status"] == "NULL"
    assert all_rows[7]["price_status"] == "DASH"

    obs = _csv(pdir / "observations.csv")
    by = {(o["row_type"], o["market_name"], o["obs_date"]): o for o in obs}
    assert by[(kq.MARKET, "중앙", "2026-11-02")]["source_row_count"] == "2"
    assert by[(kq.MARKET, "중앙", "2026-11-02")]["market_code"] == "0320001"
    assert by[(kq.MARKET, "신규시장", "2026-11-02")]["market_code_status"] == "UNKNOWN"
    avg = by[(kq.SOURCE_AVERAGE, "", "2026-11-02")]
    assert (avg["unit"], avg["unit_source"], avg["price_krw"]) == (
        "1포기",
        "INHERITED_FROM_REQUEST",
        "2970",
    )
    assert avg["market_code_status"] == "NOT_APPLICABLE"
    assert (kq.MARKET, "중앙", "2026-11-03") not in by  # conflicting key never observed
    assert len(obs) == 4

    quarantine = _csv(pdir / "quarantine.csv")
    assert len(quarantine) == 7
    q = json.loads((rdir / "quality.json").read_text(encoding="utf-8"))
    market = next(s for s in q["series"] if s["market_name"] == "중앙" and s["unit"] == "1포기")
    assert market["conflict_rows"] == 2 and market["null_price_rows"] == 2
    assert market["distinct_valid_dates"] == 1
    assert market["acquired_calendar_days"] == 5 and market["missing_days_in_acquired"] == 4
    assert market["longest_missing_run_days"] == 4
    assert market["longest_missing_run_start"] == "2026-11-03"
    assert market["calendar_coverage_of_acquired"] == "0.2000"
    assert (rdir / "quality.md").read_text(encoding="utf-8").startswith("# KAMIS sample")


def test_price_and_kindname_parsers() -> None:
    from decimal import Decimal

    assert kq.parse_price("25,550") == (Decimal("25550"), "VALID")
    assert kq.parse_price("970") == (Decimal("970"), "VALID")
    for raw, status in [(None, "NULL"), ("", "EMPTY"), (" - ", "DASH"), ("1,00", "INVALID"),
                        ("-5", "INVALID"), ("1 000", "INVALID"), (5, "INVALID")]:  # fmt: skip
        assert kq.parse_price(raw) == (None, status)


def test_year_boundary_rows_use_their_own_yyyy(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock, start=date(2024, 12, 30), end=date(2025, 1, 2))
    kc.collect(run, CREDS, settings(), clock=clock, fetch=Fetcher())
    kq.build_outputs(run, tmp_path / "p", tmp_path / "r")
    rows = _csv(tmp_path / "p" / "rows.csv")
    assert {r["date_status"] for r in rows} == {"VALID"}
    dates = sorted({r["obs_date"] for r in rows})
    assert dates == ["2024-12-30", "2024-12-31", "2025-01-01", "2025-01-02"]


# ------------------------------------------------------------- CLI


def test_cli_dry_run_writes_nothing_and_needs_no_credentials(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(KAMIS_CERT_KEY, raising=False)
    monkeypatch.delenv(KAMIS_CERT_ID, raising=False)
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "run"
    rc = main(["kamis-collect", "--catalog", str(CATALOG), "--start", "2026-10-31",
               "--end", "2026-11-29", "--run-dir", str(run_dir)])  # fmt: skip
    out = capsys.readouterr().out
    assert rc == 0 and "planned queries: 20" in out and "dry run" in out
    assert not run_dir.exists() and list(tmp_path.iterdir()) == []


def test_cli_send_requires_budget_and_credentials(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(KAMIS_CERT_KEY, raising=False)
    monkeypatch.delenv(KAMIS_CERT_ID, raising=False)
    monkeypatch.chdir(tmp_path)
    args = ["kamis-collect", "--catalog", str(CATALOG), "--start", "2026-11-02",
            "--end", "2026-11-06", "--run-dir", str(tmp_path / "run"), "--send"]  # fmt: skip
    assert main(args) == 2
    assert main([*args, "--max-requests", "5"]) == 1
    assert main([*args, "--max-requests", "5", "--min-interval-s", "0.1"]) == 2
    assert not (tmp_path / "run").exists()


def test_cli_send_and_report_with_fake_transport(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(KAMIS_CERT_KEY, FAKE_CERT_KEY)
    monkeypatch.setenv(KAMIS_CERT_ID, FAKE_CERT_ID)
    monkeypatch.chdir(tmp_path)
    fetch = Fetcher()
    monkeypatch.setattr(kp, "https_fetch", fetch)
    clock = FakeClock()  # sleeps advance the shared fake wall clock across invocations
    monkeypatch.setattr(kc, "SystemClock", lambda: clock)
    common = ["--catalog", str(CATALOG), "--start", "2026-11-02", "--end", "2026-11-06",
              "--run-dir", "data/raw/kamis_runs/t1", "--regions", "3211,3311",
              "--items", "cabbage"]  # fmt: skip
    assert main(["kamis-collect", *common, "--send", "--max-requests", "1"]) == 5
    assert main(["kamis-collect", *common, "--send", "--max-requests", "5"]) == 0
    assert len(fetch.calls) == 2
    meta = tmp_path / "data/processed/kamis_runs/t1/sample_metadata.json"
    first = meta.read_bytes()
    assert main(["kamis-report", "--run-dir", "data/raw/kamis_runs/t1"]) == 0
    assert meta.read_bytes() == first and len(fetch.calls) == 2
    out = capsys.readouterr()
    for s in (FAKE_CERT_KEY, FAKE_CERT_ID):
        assert s not in out.out and s not in out.err
    assert_no_secret_in_tree(tmp_path)


def test_actual_source_shaped_fixture_normalizes(tmp_path: Path) -> None:
    """ACTUAL-SOURCE-SHAPED: trimmed sanitized 2026-11-30 response #2 (3311 cabbage)."""
    fixture = json.loads(
        (REPO / "tests/fixtures/kamis_period_retail_sample.json").read_text(encoding="utf-8")
    )
    clock = FakeClock()
    run = new_run(tmp_path, clock, start=date(2026, 10, 31), end=date(2026, 11, 29),
                  regions=["3311"])  # fmt: skip
    step = lambda url: kp.HttpResult(  # noqa: E731
        200, "text/plain", json.dumps(fixture, ensure_ascii=False).encode(), 0.01
    )
    kc.collect(run, CREDS, settings(), clock=clock, fetch=Fetcher([step]))
    kq.build_outputs(run, tmp_path / "p", tmp_path / "r")
    obs = _csv(tmp_path / "p" / "observations.csv")
    assert len(obs) == 8 and not _csv(tmp_path / "p" / "quarantine.csv")
    types = sorted({(o["row_type"], o["market_name"], o["market_code"]) for o in obs})
    assert types == [
        (kq.MARKET, "B-유통", "0330401"),
        (kq.MARKET, "육거리", "0330001"),
        (kq.SOURCE_AVERAGE, "", ""),
        (kq.SOURCE_NORMAL_YEAR, "", ""),
    ]
    assert {o["unit"] for o in obs} == {"1포기"}


# ------------------------------------------------------------- review regressions (durable waits)


class CrashClock(FakeClock):
    """Process dies (KeyboardInterrupt) at the first sleep, before time advances."""

    def sleep(self, seconds: float) -> None:
        raise KeyboardInterrupt


def _saved(run: kc.Run) -> dict:
    return json.loads((run.run_dir / "checkpoint.json").read_text(encoding="utf-8"))


def _later_clock(clock: FakeClock, seconds: float = 0.0) -> FakeClock:
    """A new process: same wall clock (+seconds), fresh monotonic origin."""
    c = FakeClock()
    c.t = clock.t + timedelta(seconds=seconds)
    c.mono = 5.0
    return c


def test_short_retry_after_is_durable_across_interruption_during_wait(tmp_path: Path) -> None:
    clock = CrashClock()
    run = new_run(tmp_path, clock)
    fetch = Fetcher([raise_("HTTP_429", kp.RetryAfter(seconds=30))], clock)
    with pytest.raises(KeyboardInterrupt):
        kc.collect(run, CREDS, settings(), clock=clock, fetch=fetch)
    entry = _saved(run)["queries"][run.plan[0].query_id]
    deadline = clock.now() + timedelta(seconds=30)
    assert entry["state"] == kc.DEFERRED
    assert datetime.fromisoformat(entry["retry_not_before"]) == deadline

    # Resume at the same wall time with a wait budget below the remaining 30 s: no request.
    c2 = _later_clock(clock)
    fetch2 = Fetcher(clock=c2)
    res = kc.collect(reopen(run, c2), CREDS, settings(max_wait_s=10), clock=c2, fetch=fetch2)
    assert (res.status, fetch2.calls, c2.sleeps) == (kc.INCOMPLETE_DEFERRED, [], [])
    assert datetime.fromisoformat(res.retry_not_before) == deadline
    after = _saved(run)["queries"][run.plan[0].query_id]
    assert after["retry_not_before"] == entry["retry_not_before"]  # never cleared early

    # Resume 10 s later with a sleepable remaining wait: waits exactly the remaining 20 s.
    c3 = _later_clock(clock, 10)
    sent_at: list[datetime] = []

    def record(url: str) -> kp.HttpResult:
        sent_at.append(c3.now())
        return ok(url)

    fetch3 = Fetcher([record], c3)
    res3 = kc.collect(reopen(run, c3), CREDS, settings(), clock=c3, fetch=fetch3)
    assert res3.status == kc.COMPLETE and len(fetch3.calls) == 1
    assert c3.sleeps == [20.0] and sent_at[0] >= deadline


def test_min_interval_is_durable_across_budget_stop_and_crash(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock, regions=["3211", "3311"], items=["cabbage", "apple"])
    s = settings(max_requests=1, min_interval_s=2.5)
    res = kc.collect(run, CREDS, s, clock=clock, fetch=Fetcher())
    assert (res.status, res.requests_sent) == (kc.INCOMPLETE_BUDGET, 1)
    first_start = datetime.fromisoformat(_saved(run)["last_request_started_at"])

    # Immediate resume in a new process (fresh monotonic clock) still honors the interval.
    c2 = _later_clock(clock, 0.5)
    res2 = kc.collect(reopen(run, c2), CREDS, s, clock=c2, fetch=Fetcher())
    assert res2.requests_sent == 1 and c2.sleeps == [2.0]
    assert c2.now() - first_start >= timedelta(seconds=2.5)

    # Crash during the request (after IN_PROGRESS): the start is already durable.
    c3 = _later_clock(c2)

    def crash(url: str) -> kp.HttpResult:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        kc.collect(reopen(run, c3), CREDS, s, clock=c3, fetch=Fetcher([crash]))
    assert c3.sleeps == [2.5]
    c4 = _later_clock(c3)
    run4 = reopen(run, c4)
    assert any("interrupted" in n for n in run4.notes)
    res4 = kc.collect(run4, CREDS, s, clock=c4, fetch=Fetcher())
    assert res4.requests_sent == 1 and c4.sleeps == [2.5]


def test_interrupted_request_keeps_pending_retry_deadline(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock)
    qid = run.plan[0].query_id
    kc.collect(
        run,
        CREDS,
        settings(max_wait_s=0),
        clock=clock,
        fetch=Fetcher([raise_("HTTP_503", kp.RetryAfter(seconds=120))]),
    )
    deadline = run.checkpoint["queries"][qid]["retry_not_before"]
    assert deadline is not None
    # Simulate a kill that left the query IN_PROGRESS with its deadline still recorded.
    saved = _saved(run)
    saved["queries"][qid]["state"] = kc.IN_PROGRESS
    (run.run_dir / "checkpoint.json").write_text(json.dumps(saved), encoding="utf-8")
    c2 = _later_clock(clock, 60)
    run2 = reopen(run, c2)
    assert run2.checkpoint["queries"][qid]["retry_not_before"] == deadline
    fetch2 = Fetcher()
    res = kc.collect(run2, CREDS, settings(max_wait_s=10), clock=c2, fetch=fetch2)
    assert (res.status, fetch2.calls) == (kc.INCOMPLETE_DEFERRED, [])


def test_long_retry_after_is_never_shortened(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock)
    sixty_days = 60 * 24 * 3600
    fetch = Fetcher([raise_("HTTP_429", kp.RetryAfter(seconds=sixty_days))])
    res = kc.collect(run, CREDS, settings(), clock=clock, fetch=fetch)
    deadline = clock.now() + timedelta(seconds=sixty_days)
    assert res.status == kc.INCOMPLETE_DEFERRED and clock.sleeps == []
    assert datetime.fromisoformat(res.retry_not_before) == deadline

    c2 = _later_clock(clock, 31 * 24 * 3600)  # past the old 30-day clamp
    fetch2 = Fetcher()
    res2 = kc.collect(reopen(run, c2), CREDS, settings(), clock=c2, fetch=fetch2)
    assert (res2.status, fetch2.calls) == (kc.INCOMPLETE_DEFERRED, [])
    assert datetime.fromisoformat(res2.retry_not_before) == deadline

    c3 = _later_clock(clock, sixty_days)
    res3 = kc.collect(reopen(run, c3), CREDS, settings(), clock=c3, fetch=Fetcher())
    assert res3.status == kc.COMPLETE


def test_unrepresentable_retry_after_stops_without_retry(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock)
    fetch = Fetcher([raise_("HTTP_429", kp.RetryAfter(seconds=10**30))])
    res = kc.collect(run, CREDS, settings(), clock=clock, fetch=fetch)
    assert (res.status, res.reason) == (kc.STOPPED, "RETRY_AFTER_UNREPRESENTABLE")
    assert res.state_counts[kc.FAILED] == 1 and clock.sleeps == []
    for kw in ({}, {"retry_failed": True}):
        fetch2 = Fetcher()
        res2 = kc.collect(reopen(run, clock), CREDS, settings(**kw), clock=clock, fetch=fetch2)
        assert res2.status == kc.STOPPED and fetch2.calls == []
    assert res2.reason == "RETRY_AFTER_UNREPRESENTABLE"


def test_exhausted_retries_keep_server_deadline_for_retry_failed(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock)
    fetch = Fetcher([raise_("HTTP_429", kp.RetryAfter(seconds=600))])
    res = kc.collect(run, CREDS, settings(max_attempts=1), clock=clock, fetch=fetch)
    assert (res.status, res.reason) == (kc.STOPPED, "RETRY_EXHAUSTED")
    fetch2 = Fetcher()
    res2 = kc.collect(
        reopen(run, clock), CREDS, settings(retry_failed=True), clock=clock, fetch=fetch2
    )
    assert (res2.status, fetch2.calls) == (kc.INCOMPLETE_DEFERRED, [])


def test_corrupt_deadline_and_schema1_checkpoint(tmp_path: Path) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock)
    saved = _saved(run)
    saved["checkpoint_schema"] = 1
    del saved["last_request_started_at"]
    path = run.run_dir / "checkpoint.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    upgraded = reopen(run, clock)
    assert upgraded.checkpoint["checkpoint_schema"] == kc.CHECKPOINT_SCHEMA
    saved["queries"][run.plan[0].query_id]["retry_not_before"] = "2026-12-01T00:00:00"  # naive
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(kc.CollectError, match="CHECKPOINT_CORRUPT"):
        reopen(run, clock)


@pytest.mark.parametrize("field", ["min_interval_s", "backoff_base_s", "timeout_s", "max_wait_s"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), True, "2"])
def test_settings_require_finite_numbers(field: str, value: object) -> None:
    with pytest.raises(kc.CollectError):
        settings(**{field: value})


def test_settings_upper_bounds_for_timing() -> None:
    for kw in ({"min_interval_s": 1e300}, {"backoff_base_s": 1e300}, {"max_requests": True}):
        with pytest.raises(kc.CollectError):
            settings(**kw)


@pytest.mark.parametrize(
    "extra",
    [["--min-interval-s", "nan"], ["--min-interval-s", "inf"], ["--max-wait-s", "nan"],
     ["--max-wait-s", "inf"], ["--timeout-s", "nan"]],
)  # fmt: skip
def test_cli_non_finite_settings_are_usage_errors_before_any_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str]
) -> None:
    monkeypatch.setenv(KAMIS_CERT_KEY, FAKE_CERT_KEY)
    monkeypatch.setenv(KAMIS_CERT_ID, FAKE_CERT_ID)
    monkeypatch.chdir(tmp_path)
    fetch = Fetcher()
    monkeypatch.setattr(kp, "https_fetch", fetch)
    clock = FakeClock()
    monkeypatch.setattr(kc, "SystemClock", lambda: clock)
    args = ["kamis-collect", "--catalog", str(CATALOG), "--start", "2026-11-02",
            "--end", "2026-11-06", "--run-dir", str(tmp_path / "run"), "--send",
            "--max-requests", "1", *extra]  # fmt: skip
    assert main(args) == 2
    assert fetch.calls == [] and clock.sleeps == [] and list(tmp_path.iterdir()) == []


# ------------------------------------------------------------- review regressions (normalization)


def test_unexpected_json_types_are_quarantined_not_raised(tmp_path: Path) -> None:
    good = _row("춘천", "중앙", "11/02", "2,970")
    rows = [
        good,
        {**good, "kindname": 123},
        {**good, "kindname": True},
        {**good, "kindname": [1, "a"]},
        {**good, "kindname": {"k": "가을(1포기)"}},
        {**good, "kindname": 1.5, "regday": "11/03"},
        {**good, "itemname": 7, "regday": "11/04"},
        {**good, "countyname": ["춘천"], "regday": "11/05"},
        {**good, "yyyy": 2026},
        {**good, "regday": 1102},
        {**good, "price": 2970, "regday": "11/06"},
        {**good, "marketname": 5},
    ]
    _, pdir, rdir = _run_with_rows(tmp_path, rows)
    all_rows = _csv(pdir / "rows.csv")
    assert len(all_rows) == len(rows)
    assert all_rows[0]["disposition"] == "OBSERVATION"
    assert all(r["disposition"].startswith("QUARANTINE_") for r in all_rows[1:])
    assert [r["src_kindname"] for r in all_rows[1:5]] == [
        "123",
        "true",
        '[1,"a"]',
        '{"k":"가을(1포기)"}',
    ]
    assert {r["unit_status"] for r in all_rows[1:6]} == {"UNPARSEABLE"}
    assert {r["identity_status"] for r in all_rows[1:8]} == {"MISMATCH"}
    assert all_rows[8]["src_yyyy"] == "2026" and all_rows[8]["date_status"] == "INVALID_DATE"
    assert all_rows[10]["src_price"] == "2970" and all_rows[10]["price_status"] == "INVALID"
    assert len(_csv(pdir / "observations.csv")) == 1
    assert len(_csv(pdir / "quarantine.csv")) == len(rows) - 1
    assert (rdir / "quality.md").is_file()


def test_quality_counts_every_field_issue_independently(tmp_path: Path) -> None:
    rows = [
        _row("춘천", "중앙", "11/02", "2,970"),
        _row("춘천", "중앙", "11/02", "2,970"),  # duplicate
        _row("춘천", "중앙", "11/03", "3,000"),
        _row("춘천", "중앙", "11/03", "3,100"),  # conflict pair
        _row("춘천", "중앙", "11/04", None),  # null price (kept, not quarantined)
        _row("춘천", "중앙", "bad", "bad", yyyy="bad"),  # date AND price invalid
        _row("춘천", "중앙", "11/09", "bad"),  # out of range AND price invalid
    ]
    _, pdir, rdir = _run_with_rows(tmp_path, rows)
    q = json.loads((rdir / "quality.json").read_text(encoding="utf-8"))
    (s,) = [x for x in q["series"] if x["market_name"] == "중앙"]
    assert (s["invalid_date_rows"], s["invalid_price_rows"], s["out_of_range_rows"]) == (1, 2, 1)
    assert s["quarantined_rows"] == 4  # 2 conflict + 2 bad rows, each counted once
    assert s["rows_with_field_issues"] == 2
    assert (s["conflict_rows"], s["duplicate_rows_collapsed"], s["null_price_rows"]) == (2, 1, 1)
    disp = [r["disposition"] for r in _csv(pdir / "rows.csv")]
    assert disp[5] == "QUARANTINE_INVALID_DATE"  # deterministic primary reason kept
    assert disp[6] == "QUARANTINE_OUT_OF_REQUEST_RANGE"
    md = (rdir / "quality.md").read_text(encoding="utf-8")
    assert "| quarantined | field issues |" in md and "must not be summed" in md
    line = next(x for x in md.splitlines() if x.startswith("| cabbage | 3211 | 1포기 | MARKET"))
    assert "| 1 | 4 | 2 | 2 |" in line  # null | quarantined | field issues | conflict


def test_sample_metadata_identifies_normalization_implementation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    run = new_run(tmp_path, clock)
    kc.collect(run, CREDS, settings(), clock=clock, fetch=Fetcher())
    a = kq.build_outputs(run, tmp_path / "a", tmp_path / "ra")
    b = kq.build_outputs(run, tmp_path / "b", tmp_path / "rb")
    assert a == b
    meta = json.loads((tmp_path / "a" / "sample_metadata.json").read_text(encoding="utf-8"))
    impl = meta["implementation"]
    assert impl["normalize_schema"] == kq.NORMALIZE_SCHEMA == meta["normalize_schema"]
    assert set(impl["modules_sha256"]) == {
        "kamis_quality.py", "kamis_collector.py", "kamis_probe.py", "kamis_catalog.py"
    }  # fmt: skip
    assert {"revision", "dirty"} <= set(impl["source"])
    assert meta["collection_code"] == run.manifest["code"]  # original collection revision

    module = tmp_path / "normalizer_copy.py"
    module.write_bytes(Path(kq.__file__).read_bytes())
    monkeypatch.setattr(kq, "IMPLEMENTATION_MODULES", (module,))
    c1 = kq.build_outputs(run, tmp_path / "c1", tmp_path / "rc1")
    module.write_bytes(module.read_bytes().replace(b"\n", b"\r\n"))  # CRLF only: same
    assert kq.build_outputs(run, tmp_path / "c2", tmp_path / "rc2") == c1
    module.write_bytes(module.read_bytes() + b"# changed\n")
    c3 = kq.build_outputs(run, tmp_path / "c3", tmp_path / "rc3")
    key = "processed/sample_metadata.json"
    assert c3[key] != c1[key]
    assert {k: v for k, v in c3.items() if k != key} == {k: v for k, v in c1.items() if k != key}
