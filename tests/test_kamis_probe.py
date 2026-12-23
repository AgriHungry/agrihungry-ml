import hashlib
import json
import socket
import urllib.parse
from datetime import date
from pathlib import Path

import pytest

from agrihungry_ml.cli import EXIT_NO_DATA, EXIT_PROBE_FAILED, EXIT_READY, EXIT_USAGE, main
from agrihungry_ml.collection import kamis_probe as kp
from agrihungry_ml.config import KAMIS_CERT_ID, KAMIS_CERT_KEY, KamisCredentials

# Synthetic sentinels with characters that change under URL/JSON escaping.
FAKE_CERT_KEY = "fake-key/SENTINEL+7f3a-0000-1111"
FAKE_CERT_ID = "fake.id@SENTINEL_91bc"
CREDS = KamisCredentials(cert_key=FAKE_CERT_KEY, cert_id=FAKE_CERT_ID)
FIXTURE = Path(__file__).parent / "fixtures" / "kamis_period_retail_sample.json"


def all_secret_forms() -> list[str]:
    forms = []
    for s in (FAKE_CERT_KEY, FAKE_CERT_ID):
        forms += [s, urllib.parse.quote(s, safe=""), urllib.parse.quote_plus(s, safe="")]
    return forms


def make_query(**overrides: object) -> kp.RetailQuery:
    base: dict[str, object] = {
        "country_code": "3211",
        "item_category_code": "200",
        "item_code": "211",
        "kind_code": "03",
        "product_rank_code": "04",
        "start_day": date(2026, 10, 31),
        "end_day": date(2026, 11, 29),
    }
    base.update(overrides)
    return kp.RetailQuery(**base)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


@pytest.fixture(autouse=True)
def no_local_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never open a developer's own .env.local."""
    monkeypatch.setattr("agrihungry_ml.config.DEFAULT_ENV_FILE", tmp_path / ".env.local")


def echoing_fetcher(body_for_url):  # noqa: ANN001, ANN201
    calls: list[str] = []

    def fetch(url: str, timeout_s: float, max_bytes: int) -> kp.HttpResult:
        calls.append(url)
        return kp.HttpResult(200, "application/json", body_for_url(url).encode(), 0.01)

    return fetch, calls


def echo_condition_body(url: str, data: object) -> str:
    """Response shaped like the observed one, echoing credentials as KAMIS does.

    Real KAMIS echoed them as ``condition.item.p_key``/``p_id``. Extra synthetic echoes
    (URL-encoded, embedded in text, as a dict key) cover a less careful server.
    """
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
    cond = {
        "item": {
            "p_startday": q["p_startday"],
            "p_countycode": q["p_countrycode"],
            "p_key": q["p_cert_key"],
            "p_id": q["p_cert_id"],
            "note": f"raw={q['p_cert_key']} enc={urllib.parse.quote(q['p_cert_id'])}",
        }
    }
    return json.dumps({"condition": cond, "data": data, q["p_cert_id"]: "key-echo"})


# ---------------------------------------------------------------- request building


def test_params_exclude_credentials_and_use_documented_names() -> None:
    params = make_query().params()

    assert params == {
        "action": "periodRetailProductList",
        "p_countrycode": "3211",
        "p_returntype": "json",
        "p_startday": "2026-10-31",
        "p_endday": "2026-11-29",
        "p_productrankcode": "04",
        "p_convert_kg_yn": "N",
        "p_itemcategorycode": "200",
        "p_itemcode": "211",
        "p_kindcode": "03",
    }


def test_build_url_is_https_kamis_and_carries_credentials() -> None:
    url = kp.build_url(make_query(), CREDS)
    parts = urllib.parse.urlsplit(url)
    q = dict(urllib.parse.parse_qsl(parts.query))

    assert (parts.scheme, parts.hostname, parts.path) == (
        "https",
        "www.kamis.or.kr",
        "/service/price/xml.do",
    )
    assert q["p_cert_key"] == FAKE_CERT_KEY
    assert q["p_cert_id"] == FAKE_CERT_ID


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"kind_code": "3"}, "INVALID_KIND_CODE"),
        ({"item_code": "21a"}, "INVALID_ITEM_CODE"),
        ({"country_code": ""}, "INVALID_COUNTRY_CODE"),
        ({"end_day": date(2026, 10, 30)}, "INVALID_PERIOD_ORDER"),
        ({"start_day": date(2025, 11, 29)}, "PERIOD_TOO_LONG"),
    ],
)
def test_query_validation(overrides: dict[str, object], code: str) -> None:
    with pytest.raises(kp.ProbeError) as info:
        make_query(**overrides)
    assert info.value.code == code


def test_inclusive_365_day_period_is_allowed() -> None:
    q = make_query(start_day=date(2025, 11, 30), end_day=date(2026, 11, 29))
    assert q.params()["p_startday"] == "2025-11-30"


REFUSED_ORIGINS = [
    "http://www.kamis.or.kr/service/price/xml.do",
    "https://evil.example/x",
    "https://kamis.or.kr.evil/x",
    "https://www.kamis.or.kr:8443/x",
    "https://www.kamis.or.kr:80/x",
    "https://user@www.kamis.or.kr/x",
    "https://user:pw@www.kamis.or.kr/x",
    "https://www.kamis.or.kr@evil.example/x",
    "https://www.kamis.or.kr:abc/x",
    "https://www.kamis.or.kr:99999/x",
    "https://[www.kamis.or.kr/x",
]
ACCEPTED_ORIGINS = [
    "https://www.kamis.or.kr/service/price/xml.do?a=1",
    "https://www.kamis.or.kr:443/service/price/xml.do?a=1",
]


class _FakeResponse:
    status = 200
    headers = {"Content-Type": "application/json"}

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self, n: int) -> bytes:
        return b"{}"


@pytest.fixture
def fake_opener(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the real opener so no connection can happen; records opened URLs."""
    opened: list[str] = []

    class Opener:
        def open(self, request, timeout):  # noqa: ANN001, ANN202
            opened.append(request.full_url)
            return _FakeResponse()

    monkeypatch.setattr(kp, "_default_opener", Opener)
    return opened


@pytest.mark.parametrize("url", REFUSED_ORIGINS)
def test_https_fetch_refuses_non_origin_before_network(url: str, fake_opener: list[str]) -> None:
    with pytest.raises(kp.ProbeError) as info:
        kp.https_fetch(url, 1.0, 10)

    assert info.value.code == "INSECURE_OR_FOREIGN_URL"
    assert str(info.value) == "INSECURE_OR_FOREIGN_URL"
    assert fake_opener == []


@pytest.mark.parametrize("url", ACCEPTED_ORIGINS)
def test_https_fetch_accepts_implicit_and_explicit_443(url: str, fake_opener: list[str]) -> None:
    result = kp.https_fetch(url, 1.0, 10)

    assert result.status == 200
    assert fake_opener == [url]


def _redirect(target: str):  # noqa: ANN202
    import urllib.request

    handler = kp._SameOriginRedirectHandler()
    req = urllib.request.Request("https://www.kamis.or.kr/service/price/xml.do?a=1")
    return handler.redirect_request(req, None, 302, "Found", {}, target)


@pytest.mark.parametrize("target", [*REFUSED_ORIGINS, "//evil.example/x"])
def test_redirect_to_other_origin_port_userinfo_or_malformed_is_refused(target: str) -> None:
    with pytest.raises(kp.ProbeError) as info:
        _redirect(target)
    assert info.value.code == "REDIRECT_REFUSED"


@pytest.mark.parametrize(
    "target", ["/service/price/xml.do?b=2", "https://www.kamis.or.kr:443/service/x?b=2"]
)
def test_same_origin_https_redirect_is_allowed(target: str) -> None:
    new = _redirect(target)
    assert new is not None
    assert kp.is_kamis_origin(new.full_url)


# ---------------------------------------------------------------- sanitization


def test_sanitize_redacts_nested_keys_values_and_encoded_forms() -> None:
    variants = kp.secret_variants([FAKE_CERT_KEY, FAKE_CERT_ID])
    obj = {
        "condition": {"item": {"p_key": "truncated", "P_ID": "x", "u": f"a{FAKE_CERT_KEY}b"}},
        "deep": [[{"v": urllib.parse.quote_plus(FAKE_CERT_ID, safe="")}]],
        FAKE_CERT_ID: 1,
    }
    out = json.dumps(kp.sanitize(obj, variants))

    for form in all_secret_forms():
        assert form not in out
    assert '"p_key": "<REDACTED>"' in out
    assert '"P_ID": "<REDACTED>"' in out
    assert '"deep": [[{"v": "<REDACTED>"}]]' in out


def test_short_secret_is_refused_rather_than_corrupting_data() -> None:
    with pytest.raises(kp.ProbeError) as info:
        kp.secret_variants(["abc"])
    assert info.value.code == "SECRET_TOO_SHORT_TO_REDACT"


def test_assert_no_secret_blocks_write() -> None:
    with pytest.raises(kp.ProbeError):
        kp.assert_no_secret(f"x{FAKE_CERT_ID}y", [FAKE_CERT_KEY, FAKE_CERT_ID])


def test_probe_artifacts_and_stdout_never_contain_echoed_secrets(tmp_path: Path) -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    fetch, calls = echoing_fetcher(lambda url: echo_condition_body(url, fixture["data"]))

    outcome = kp.run_probe(make_query(), CREDS, tmp_path, fetch=fetch, now=lambda: "T")

    assert len(calls) == 1
    assert outcome.status == "SOURCE_000"
    assert not outcome.stop
    written = "".join(p.read_text(encoding="utf-8") for p in tmp_path.iterdir())
    for form in all_secret_forms():
        assert form not in written
    manifest = json.loads(outcome.manifest.read_text(encoding="utf-8"))
    assert manifest["sanitized"] is True
    assert manifest["credential_params"] == {"p_cert_key": "<REDACTED>", "p_cert_id": "<REDACTED>"}
    assert "p_cert_key" not in manifest["params"]


def test_non_json_body_is_sanitized_and_stops(tmp_path: Path) -> None:
    fetch, _ = echoing_fetcher(lambda url: f"<html>error for {url}</html>")

    outcome = kp.run_probe(make_query(), CREDS, tmp_path, fetch=fetch, now=lambda: "T")

    assert outcome.status == "NON_JSON_RESPONSE"
    assert outcome.stop
    text = outcome.artifact.read_text(encoding="utf-8")
    for form in all_secret_forms():
        assert form not in text


def test_transport_error_writes_manifest_only_with_fixed_code(tmp_path: Path) -> None:
    def fetch(url: str, timeout_s: float, max_bytes: int) -> kp.HttpResult:
        raise kp.ProbeError("TIMEOUT")

    outcome = kp.run_probe(make_query(), CREDS, tmp_path, fetch=fetch, now=lambda: "T")

    assert (outcome.status, outcome.stop, outcome.artifact) == ("TIMEOUT", True, None)
    assert [p.name for p in tmp_path.iterdir()] == [outcome.manifest.name]


# ---------------------------------------------------------------- status/shape


# Only the 000 shape was observed live; list/str shapes are unverified fallbacks and any
# other shape must stop the probe.
@pytest.mark.parametrize(
    ("data", "status", "stop"),
    [
        ({"error_code": "000", "item": []}, "SOURCE_000", False),
        (["001"], "SOURCE_001", False),
        (["200"], "SOURCE_200", True),
        (["900"], "SOURCE_900", True),
        ({"error_code": "900"}, "SOURCE_900", True),
        (["777"], "SOURCE_777", True),
        ({"unexpected": 1}, "UNKNOWN_SHAPE", True),
        (None, "UNKNOWN_SHAPE", True),
    ],
)
def test_source_status_classification(
    tmp_path: Path, data: object, status: str, stop: bool
) -> None:
    fetch, _ = echoing_fetcher(lambda url: echo_condition_body(url, data))

    outcome = kp.run_probe(make_query(), CREDS, tmp_path, fetch=fetch, now=lambda: "T")

    assert (outcome.status, outcome.stop) == (status, stop)


VALID_ROW = {"countyname": "청주", "marketname": "육거리", "yyyy": "2026", "regday": "11/02"}


@pytest.mark.parametrize(
    "data",
    [
        {"error_code": "000"},
        {"error_code": "000", "item": "none"},
        {"error_code": "000", "item": [VALID_ROW, "row", None]},
    ],
    ids=["missing-item", "string-item", "mixed-invalid-rows"],
)
def test_malformed_000_is_a_stop_not_empty_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    data: object,
) -> None:
    monkeypatch.setenv(KAMIS_CERT_KEY, FAKE_CERT_KEY)
    monkeypatch.setenv(KAMIS_CERT_ID, FAKE_CERT_ID)
    fetch, _ = echoing_fetcher(lambda url: echo_condition_body(url, data))
    monkeypatch.setattr(kp, "https_fetch", fetch)

    code = main([*PROBE_ARGS, "--send", "--out-dir", str(tmp_path)])

    out = capsys.readouterr().out
    assert code == EXIT_PROBE_FAILED
    assert "outcome: MALFORMED_SOURCE_000" in out
    assert "stop:" in out
    (manifest_path,) = tmp_path.glob("*.manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert (manifest["outcome"], manifest["source_code"]) == ("MALFORMED_SOURCE_000", "000")


def test_valid_empty_000_list_is_observed_zero_success(tmp_path: Path) -> None:
    fetch, _ = echoing_fetcher(
        lambda url: echo_condition_body(url, {"error_code": "000", "item": []})
    )

    outcome = kp.run_probe(make_query(), CREDS, tmp_path, fetch=fetch, now=lambda: "T")

    assert (outcome.status, outcome.stop) == ("SOURCE_000", False)
    assert outcome.summary["row_count"] == 0


# ---------------------------------------------------------------- evidence identity


def _empty_success_fetch(url: str, timeout_s: float, max_bytes: int) -> kp.HttpResult:
    return kp.HttpResult(200, "application/json", b'{"data":{"error_code":"000","item":[]}}', 0)


def _assert_evidence_consistent(out_dir: Path) -> None:
    """Every manifest references an existing artifact whose hash still matches."""
    for mpath in out_dir.glob("*.manifest.json"):
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        artifact = out_dir / manifest["artifact"]
        assert artifact.name.split(".")[0] == mpath.name.split(".")[0]
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == manifest["artifact_sha256"]


def test_runs_in_same_second_never_overwrite_evidence(tmp_path: Path) -> None:
    queries = [
        make_query(),
        make_query(start_day=date(2025, 10, 31), end_day=date(2025, 11, 29)),
        make_query(convert_kg=True),
        make_query(),  # repeated identical query
    ]
    outcomes = [
        kp.run_probe(q, CREDS, tmp_path, fetch=_empty_success_fetch, now=lambda: "fixed")
        for q in queries
    ]

    paths = [p for o in outcomes for p in (o.artifact, o.manifest)]
    assert len(set(paths)) == 8
    assert len(list(tmp_path.iterdir())) == 8
    _assert_evidence_consistent(tmp_path)
    first, _, kg, repeat = (json.loads(o.manifest.read_text(encoding="utf-8")) for o in outcomes)
    assert first["request_sha256"] == repeat["request_sha256"] != kg["request_sha256"]
    assert (first["attempt"], repeat["attempt"]) == (1, 2)
    assert "20251031-20251129" in outcomes[1].artifact.name
    assert "_kgY_" in outcomes[2].artifact.name
    for p in paths:
        for form in all_secret_forms():
            assert form not in p.name


def test_pre_existing_files_with_same_name_are_untouched(tmp_path: Path) -> None:
    q = make_query()
    base = f"fixed_{kp.request_stem(q, kp.request_digest(q))}"
    # A lone artifact without manifest (e.g. an interrupted earlier run) must also block reuse.
    squatter = tmp_path / f"{base}.response.sanitized.json"
    squatter.write_bytes(b"prior evidence")

    outcome = kp.run_probe(q, CREDS, tmp_path, fetch=_empty_success_fetch, now=lambda: "fixed")

    assert squatter.read_bytes() == b"prior evidence"
    assert outcome.artifact.name == f"{base}_n2.response.sanitized.json"
    assert not (tmp_path / f"{base}.manifest.json").exists()


def test_fixture_is_sanitized_real_shape() -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))

    assert fixture["condition"]["item"]["p_key"] == kp.REDACTED
    assert fixture["condition"]["item"]["p_id"] == kp.REDACTED
    assert kp.extract_source_code(fixture) == "000"


def test_summary_keeps_markets_and_source_aggregates_separate() -> None:
    rows = kp.item_rows(json.loads(FIXTURE.read_text(encoding="utf-8")))

    summary = kp.summarize_rows(rows)

    assert summary["row_count"] == 8
    assert summary["row_kinds"] == {"aggregate": 4, "market": 4}
    assert sorted(summary["markets"]) == [
        "aggregate:평균|None",
        "aggregate:평년|None",
        "market:청주|B-유통",
        "market:청주|육거리",
    ]
    m = summary["markets"]["market:청주|육거리"]
    assert (m["rows"], m["first"], m["last"]) == (2, "2026-11-02", "2026-11-03")
    assert summary["kindnames"] == ["가을(1포기)"]
    assert summary["missing_or_dash_price_rows"] == 0


def test_summary_flags_dash_price_and_non_date_rows_synthetic() -> None:
    # Synthetic edge cases (not observed live): dash price and an unparseable date row.
    rows = [
        {
            "countyname": "청주",
            "marketname": "육거리",
            "yyyy": "2026",
            "regday": "11/02",
            "price": "-",
        },
        {"countyname": "평균", "marketname": None, "yyyy": "", "regday": "", "price": "1,000"},
    ]

    summary = kp.summarize_rows(rows)

    assert summary["missing_or_dash_price_rows"] == 1
    assert len(summary["non_date_rows"]) == 1
    assert summary["markets"]["market:청주|육거리"]["rows"] == 1


def test_parse_row_date_formats() -> None:
    assert kp.parse_row_date({"yyyy": "2026", "regday": "11/02"}) == date(2026, 11, 2)
    assert kp.parse_row_date({"yyyy": "평균", "regday": "11/02"}) is None
    assert kp.parse_row_date({"yyyy": "2026"}) is None


# ---------------------------------------------------------------- CLI


PROBE_ARGS = [
    "kamis-probe",
    "--country",
    "3211",
    "--category",
    "200",
    "--item",
    "211",
    "--kind",
    "03",
    "--rank",
    "04",
    "--start",
    "2026-10-31",
    "--end",
    "2026-11-29",
]


def test_cli_default_is_dry_run_without_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(kp, "https_fetch", lambda *a: pytest.fail("must not send"))

    code = main(PROBE_ARGS)

    out = capsys.readouterr().out
    assert code == EXIT_READY
    assert "dry run: no request sent" in out
    assert "p_cert_key=<REDACTED>" in out
    assert not (tmp_path / "data").exists()


def test_cli_invalid_code_is_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    args = list(PROBE_ARGS)
    args[args.index("--kind") + 1] = "x"
    assert main(args) == EXIT_USAGE
    assert "INVALID_KIND_CODE" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("data", "exit_code"),
    [({"x": 1}, EXIT_PROBE_FAILED), (["001"], EXIT_NO_DATA), (["900"], EXIT_PROBE_FAILED)],
)
def test_cli_send_uses_env_and_never_prints_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    data: object,
    exit_code: int,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(KAMIS_CERT_KEY, FAKE_CERT_KEY)
    monkeypatch.setenv(KAMIS_CERT_ID, FAKE_CERT_ID)
    fetch, calls = echoing_fetcher(lambda url: echo_condition_body(url, data))
    monkeypatch.setattr(kp, "https_fetch", fetch)

    code = main([*PROBE_ARGS, "--send", "--out-dir", str(tmp_path / "out")])

    captured = capsys.readouterr()
    assert code == exit_code
    assert len(calls) == 1
    for form in all_secret_forms():
        assert form not in captured.out + captured.err


def test_cli_send_success_exit_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(KAMIS_CERT_KEY, FAKE_CERT_KEY)
    monkeypatch.setenv(KAMIS_CERT_ID, FAKE_CERT_ID)
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    fetch, _ = echoing_fetcher(lambda url: echo_condition_body(url, fixture["data"]))
    monkeypatch.setattr(kp, "https_fetch", fetch)

    code = main([*PROBE_ARGS, "--send", "--out-dir", str(tmp_path)])

    out = capsys.readouterr().out
    assert code == EXIT_READY
    assert "outcome: SOURCE_000" in out


def test_cli_unexpected_exception_text_is_not_echoed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(KAMIS_CERT_KEY, FAKE_CERT_KEY)
    monkeypatch.setenv(KAMIS_CERT_ID, FAKE_CERT_ID)

    def boom(url: str, timeout_s: float, max_bytes: int) -> kp.HttpResult:
        raise RuntimeError(f"failed for {url}")

    monkeypatch.setattr(kp, "https_fetch", boom)

    code = main([*PROBE_ARGS, "--send", "--out-dir", str(tmp_path)])

    captured = capsys.readouterr()
    assert code == EXIT_PROBE_FAILED
    assert "UNEXPECTED_RuntimeError" in captured.err
    for form in all_secret_forms():
        assert form not in captured.out + captured.err
