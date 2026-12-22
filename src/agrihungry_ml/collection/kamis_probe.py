"""Bounded single-request probe for KAMIS ``periodRetailProductList`` (daily retail prices).

This is a source-verification tool, not a collector: one invocation sends at most one
request, only when explicitly asked to, and stores a *sanitized* copy of the response.

Safety rules implemented here:

* HTTPS to ``www.kamis.or.kr`` on port 443 only (implicit or explicit), no userinfo; TLS
  verification is never disabled. The same origin check applies to the initial URL and to
  every redirect destination; malformed URLs/ports are refused with a fixed code.
* Credentials are only placed into the request URL inside :func:`send_request`. The URL,
  raw body, headers and exception messages are never printed or stored.
* Every stored or printed text is sanitized: credential values (and their URL-encoded
  forms) are replaced with :data:`REDACTED` anywhere in the structure, and values of
  credential-named keys (``p_cert_key``/``p_cert_id`` and the echoed ``p_key``/``p_id``)
  are redacted regardless of content. A final
  check refuses to write if a credential substring survives.
* Errors surface as fixed :class:`ProbeError` codes, never as exception text.
* Output files are created exclusively and named by request identity (all non-secret
  parameters plus their digest) and attempt number, so no run overwrites earlier evidence.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from agrihungry_ml import __version__
from agrihungry_ml.config import KamisCredentials

KAMIS_SCHEME = "https"
KAMIS_HOST = "www.kamis.or.kr"
KAMIS_PORT = 443
KAMIS_PATH = "/service/price/xml.do"
ACTION = "periodRetailProductList"
USER_AGENT = f"agrihungry-ml/{__version__} (KAMIS source probe)"

REDACTED = "<REDACTED>"
CREDENTIAL_PARAMS = ("p_cert_key", "p_cert_id")
# Keys whose values are always redacted. ``p_key``/``p_id`` are the names KAMIS used when
# echoing the credentials in ``condition.item`` (observed 2026-11-30).
ECHO_CREDENTIAL_KEYS = frozenset({*CREDENTIAL_PARAMS, "p_key", "p_id"})
# Rows with ``marketname`` null and one of these ``countyname`` labels are source
# aggregate rows (observed 2026-11-30), not markets.
AGGREGATE_LABELS = frozenset({"평균", "평년"})

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_BYTES = 5 * 1024 * 1024
# Project-chosen conservative bound; the official page says "max 1 year" per request.
MAX_PERIOD_DAYS = 365
MIN_SECRET_LEN = 6
# Manifest schema revision. 2 adds request_sha256, attempt, the IN_PROGRESS reservation,
# validated 000 shape and the row-kind-prefixed summary. Manifests without it predate it.
MANIFEST_SCHEMA = 2
MAX_ATTEMPTS_PER_NAME = 1000

SOURCE_CODES: Mapping[str, str] = {
    "000": "success",
    "001": "no data",
    "200": "wrong parameters",
    "900": "unauthenticated request",
}
# Codes after which further requests in the same probe must not be sent.
STOP_CODES = frozenset({"200", "900"})

_CODE_RE = re.compile(r"^\d{2,4}$")


class ProbeError(Exception):
    """Failure with a fixed, non-sensitive code. ``str()`` is the code only.

    ``retry_after`` optionally carries a :class:`RetryAfter` parsed from an HTTP 429/503
    ``Retry-After`` header (never the raw header text).
    """

    def __init__(self, code: str, retry_after: RetryAfter | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.retry_after = retry_after

    def __str__(self) -> str:
        return self.code


@dataclass(frozen=True)
class RetryAfter:
    """Safe parsed ``Retry-After``: delay seconds, or an absolute UTC time (HTTP-date)."""

    seconds: int | None = None
    at_utc: datetime | None = None

    def delay_from(self, now: datetime) -> float:
        """Seconds to wait from aware ``now`` (never negative)."""
        if self.seconds is not None:
            return float(self.seconds)
        if self.at_utc is not None:
            return max(0.0, (self.at_utc - now).total_seconds())
        return 0.0

    def as_record(self) -> dict[str, Any]:
        return {
            "seconds": self.seconds,
            "at_utc": self.at_utc.isoformat() if self.at_utc else None,
        }


_RETRY_AFTER_STATUSES = frozenset({429, 503})
_MAX_RETRY_AFTER_TEXT = 64


def parse_retry_after(value: str | None) -> RetryAfter | None:
    """Parse ``Retry-After`` (delta seconds or HTTP-date). Invalid/absent values yield None."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or len(value) > _MAX_RETRY_AFTER_TEXT:
        return None
    if value.isascii() and value.isdigit():
        return RetryAfter(seconds=int(value))
    try:
        at = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if at is None or at.tzinfo is None:
        return None
    return RetryAfter(at_utc=at.astimezone(UTC))


@dataclass(frozen=True)
class RetailQuery:
    """Non-secret parameters of one ``periodRetailProductList`` request."""

    country_code: str
    item_category_code: str
    item_code: str
    kind_code: str
    product_rank_code: str
    start_day: date
    end_day: date
    convert_kg: bool = False

    def __post_init__(self) -> None:
        for name in (
            "country_code",
            "item_category_code",
            "item_code",
            "kind_code",
            "product_rank_code",
        ):
            if not _CODE_RE.fullmatch(getattr(self, name)):
                raise ProbeError(f"INVALID_{name.upper()}")
        if self.end_day < self.start_day:
            raise ProbeError("INVALID_PERIOD_ORDER")
        if (self.end_day - self.start_day).days + 1 > MAX_PERIOD_DAYS:
            raise ProbeError("PERIOD_TOO_LONG")

    def params(self) -> dict[str, str]:
        """Request parameters without credentials (safe to log/store)."""
        return {
            "action": ACTION,
            "p_countrycode": self.country_code,
            "p_returntype": "json",
            "p_startday": self.start_day.isoformat(),
            "p_endday": self.end_day.isoformat(),
            "p_productrankcode": self.product_rank_code,
            "p_convert_kg_yn": "Y" if self.convert_kg else "N",
            "p_itemcategorycode": self.item_category_code,
            "p_itemcode": self.item_code,
            "p_kindcode": self.kind_code,
        }


def build_url(query: RetailQuery, credentials: KamisCredentials) -> str:
    """Full request URL including credentials. Internal use only: never print or store."""
    params = query.params()
    params["p_cert_key"] = credentials.cert_key
    params["p_cert_id"] = credentials.cert_id
    return urllib.parse.urlunsplit(
        (KAMIS_SCHEME, KAMIS_HOST, KAMIS_PATH, urllib.parse.urlencode(params), "")
    )


# --------------------------------------------------------------------------- sanitizing


def secret_variants(secrets: Iterable[str]) -> list[str]:
    """Credential strings plus URL/JSON-escaped forms, longest first."""
    out: set[str] = set()
    for s in secrets:
        if not s:
            continue
        if len(s) < MIN_SECRET_LEN:
            # Too short to redact by substring without corrupting source data.
            raise ProbeError("SECRET_TOO_SHORT_TO_REDACT")
        out.update(
            {
                s,
                urllib.parse.quote(s, safe=""),
                urllib.parse.quote_plus(s, safe=""),
                json.dumps(s)[1:-1],
                s.replace("/", "\\/"),
            }
        )
    return sorted(out, key=len, reverse=True)


def redact_text(text: str, variants: Iterable[str]) -> str:
    for v in variants:
        text = text.replace(v, REDACTED)
    return text


def sanitize(obj: Any, variants: list[str]) -> Any:
    """Recursively redact credential substrings in keys and values.

    Values of keys in :data:`ECHO_CREDENTIAL_KEYS` are always redacted.
    """
    if isinstance(obj, Mapping):
        result: dict[str, Any] = {}
        for k, v in obj.items():
            key = redact_text(str(k), variants)
            if str(k).lower() in ECHO_CREDENTIAL_KEYS:
                result[key] = REDACTED
            else:
                result[key] = sanitize(v, variants)
        return result
    if isinstance(obj, list):
        return [sanitize(v, variants) for v in obj]
    if isinstance(obj, str):
        return redact_text(obj, variants)
    return obj


def assert_no_secret(text: str, secrets: Iterable[str]) -> None:
    for s in secrets:
        if s and s in text:
            raise ProbeError("SANITIZE_FAILED")


# --------------------------------------------------------------------------- transport


def is_kamis_origin(url: str) -> bool:
    """True only for ``https://www.kamis.or.kr`` with effective port 443 and no userinfo.

    Malformed URLs or ports yield ``False``, never an exception carrying URL text.
    """
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    return (
        parts.scheme == KAMIS_SCHEME
        and parts.hostname == KAMIS_HOST
        and "@" not in parts.netloc
        and port in (None, KAMIS_PORT)
    )


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        try:
            absolute = urllib.parse.urljoin(req.full_url, newurl)
        except ValueError:
            raise ProbeError("REDIRECT_REFUSED") from None
        if not is_kamis_origin(absolute):
            raise ProbeError("REDIRECT_REFUSED")
        return super().redirect_request(req, fp, code, msg, headers, absolute)


@dataclass(frozen=True)
class HttpResult:
    status: int
    content_type: str
    body: bytes = field(repr=False)
    elapsed_s: float


Fetcher = Callable[[str, float, int], HttpResult]


def _default_opener() -> urllib.request.OpenerDirector:
    context = ssl.create_default_context()  # verifies certificates and hostname
    return urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=context), _SameOriginRedirectHandler()
    )


def https_fetch(url: str, timeout_s: float, max_bytes: int) -> HttpResult:
    """GET ``url`` with fixed-code errors only. ``url`` must be the KAMIS HTTPS:443 origin."""
    if not is_kamis_origin(url):
        raise ProbeError("INSECURE_OR_FOREIGN_URL")
    request = urllib.request.Request(  # noqa: S310 - origin checked above
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json, */*"}
    )
    started = time.monotonic()
    try:
        with _default_opener().open(request, timeout=timeout_s) as resp:
            body = resp.read(max_bytes + 1)
            status = resp.status
            ctype = resp.headers.get("Content-Type", "")
    except ProbeError:
        raise
    except urllib.error.HTTPError as exc:
        # Do not keep exc (its url may contain credentials); only the parsed, fixed-shape
        # Retry-After value is taken from its headers.
        code = exc.code
        retry_after = None
        if code in _RETRY_AFTER_STATUSES and exc.headers is not None:
            retry_after = parse_retry_after(exc.headers.get("Retry-After"))
        exc.close()
        raise ProbeError(f"HTTP_{code}", retry_after) from None
    except (ssl.SSLError, ssl.CertificateError):
        raise ProbeError("TLS_ERROR") from None
    except TimeoutError:
        raise ProbeError("TIMEOUT") from None
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, ssl.SSLError | ssl.CertificateError):
            raise ProbeError("TLS_ERROR") from None
        if isinstance(reason, TimeoutError):
            raise ProbeError("TIMEOUT") from None
        raise ProbeError("NETWORK_ERROR") from None
    except (OSError, http.client.HTTPException):
        raise ProbeError("NETWORK_ERROR") from None
    if len(body) > max_bytes:
        raise ProbeError("RESPONSE_TOO_LARGE")
    return HttpResult(status, ctype, body, round(time.monotonic() - started, 3))


# --------------------------------------------------------------------------- interpreting


def extract_source_code(payload: Any) -> str | None:
    """Return the KAMIS result code found in a parsed JSON response, if any.

    Observed live (2026-11-30, docs/kamis-source-contract.md): the success response is
    ``{"condition": {...}, "data": {"error_code": "000", "item": [...]}}``. Shapes for
    001/200/900 were NOT observed; ``data`` as a one-element list or a bare code string is
    accepted only as an unverified fallback. Anything else yields ``None`` (unknown shape),
    which callers treat as a stop condition.
    """
    if not isinstance(payload, Mapping):
        return None
    data = payload.get("data")
    if isinstance(data, Mapping):
        code = data.get("error_code")
        return code if isinstance(code, str) else None
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], str):
        return data[0]
    if isinstance(data, str) and _CODE_RE.fullmatch(data):
        return data
    return None


def success_rows(payload: Any) -> list[Mapping[str, Any]] | None:
    """Rows of a ``000`` response, or ``None`` when its shape is not the observed one.

    Observed (2026-11-30): ``data.item`` is a list of row objects. A missing ``item``, a
    non-list ``item`` (including a single object, never observed) or any non-object row is
    malformed and must not be reported as successful data. An empty list is accepted as an
    observed-zero result.
    """
    if not isinstance(payload, Mapping):
        return None
    data = payload.get("data")
    if not isinstance(data, Mapping):
        return None
    items = data.get("item")
    if not isinstance(items, list) or not all(isinstance(r, Mapping) for r in items):
        return None
    return list(items)


def item_rows(payload: Any) -> list[Mapping[str, Any]]:
    """Lenient row extraction, used only to describe non-``000`` responses."""
    if not isinstance(payload, Mapping):
        return []
    data = payload.get("data")
    if not isinstance(data, Mapping):
        return []
    items = data.get("item")
    if isinstance(items, Mapping):
        items = [items]
    if not isinstance(items, list):
        return []
    return [r for r in items if isinstance(r, Mapping)]


def parse_row_date(row: Mapping[str, Any]) -> date | None:
    """Date of a row from ``yyyy`` + ``regday`` (``MM/DD``); ``None`` when not a date row."""
    yyyy, regday = row.get("yyyy"), row.get("regday")
    if not isinstance(yyyy, str) or not isinstance(regday, str):
        return None
    try:
        return datetime.strptime(f"{yyyy}/{regday}", "%Y/%m/%d").date()
    except ValueError:
        return None


def row_kind(row: Mapping[str, Any]) -> str:
    """``"market"``, ``"aggregate"`` (source 평균/평년 rows) or ``"other"``."""
    if row.get("marketname") is not None:
        return "market"
    if row.get("countyname") in AGGREGATE_LABELS:
        return "aggregate"
    return "other"


def summarize_rows(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Descriptive counts only. Nothing is averaged, filled, or deduplicated."""
    by_market: dict[str, dict[str, Any]] = {}
    kinds: dict[str, int] = {}
    non_date_rows: list[dict[str, Any]] = []
    missing_price = 0
    for r in rows:
        kind = row_kind(r)
        kinds[kind] = kinds.get(kind, 0) + 1
        key = f"{kind}:{r.get('countyname')}|{r.get('marketname')}"
        d = parse_row_date(r)
        price = r.get("price")
        if not isinstance(price, str) or price.strip() in ("", "-"):
            missing_price += 1
        if d is None:
            ident = ("countyname", "marketname", "yyyy", "regday")
            non_date_rows.append({k: r.get(k) for k in ident})
            continue
        m = by_market.setdefault(key, {"rows": 0, "first": d, "last": d, "dates": set()})
        m["rows"] += 1
        m["first"] = min(m["first"], d)
        m["last"] = max(m["last"], d)
        m["dates"].add(d)
    return {
        "row_count": len(rows),
        "row_kinds": dict(sorted(kinds.items())),
        "missing_or_dash_price_rows": missing_price,
        "non_date_rows": non_date_rows,
        "markets": {
            k: {
                "rows": v["rows"],
                "distinct_dates": len(v["dates"]),
                "first": v["first"].isoformat(),
                "last": v["last"].isoformat(),
            }
            for k, v in sorted(by_market.items())
        },
        "kindnames": sorted({str(r.get("kindname")) for r in rows if row_kind(r) == "market"}),
        "itemnames": sorted({str(r.get("itemname")) for r in rows if row_kind(r) == "market"}),
        "field_names": sorted({str(k) for r in rows for k in r}),
    }


# --------------------------------------------------------------------------- probe


@dataclass(frozen=True)
class ProbeOutcome:
    # e.g. "SOURCE_000", "SOURCE_001", "SOURCE_900", "MALFORMED_SOURCE_000", "UNKNOWN_SHAPE",
    # "HTTP_503". Only "SOURCE_000" means validated successful data.
    status: str
    source_code: str | None
    stop: bool
    artifact: Path | None
    manifest: Path | None
    summary: dict[str, Any]
    retry_after: RetryAfter | None = None


def _timestamp() -> str:
    return datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")


def request_digest(query: RetailQuery) -> str:
    """SHA-256 of the canonical non-secret request parameters (stable request identity)."""
    canonical = json.dumps(query.params(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def request_stem(query: RetailQuery, digest: str) -> str:
    """Readable, credential-free file stem covering every varying request parameter."""
    p = query.params()
    return (
        f"{query.country_code}_{query.item_category_code}-{query.item_code}"
        f"-{query.kind_code}_rank{query.product_rank_code}"
        f"_{p['p_startday'].replace('-', '')}-{p['p_endday'].replace('-', '')}"
        f"_kg{p['p_convert_kg_yn']}_{digest[:12]}"
    )


def _reserve_base(
    out_dir: Path, prefix: str, manifest: dict[str, Any], secrets: Iterable[str]
) -> str:
    """Claim an unused base name by exclusively creating its manifest.

    A name is skipped if *any* file with that base already exists, so neither a prior
    manifest nor a prior artifact can be overwritten, even for repeated identical queries
    within the same second.
    """
    existing = {p.name for p in out_dir.iterdir()}
    for attempt in range(1, MAX_ATTEMPTS_PER_NAME + 1):
        base = prefix if attempt == 1 else f"{prefix}_n{attempt}"
        if any(name.startswith(f"{base}.") for name in existing):
            continue
        manifest["attempt"] = attempt
        try:
            _write_checked(out_dir / f"{base}.manifest.json", manifest, secrets, exclusive=True)
        except ProbeError as exc:
            if exc.code != "OUTPUT_EXISTS":
                raise
            continue
        return base
    raise ProbeError("OUTPUT_NAME_EXHAUSTED")


def run_probe(
    query: RetailQuery,
    credentials: KamisCredentials,
    out_dir: Path,
    *,
    fetch: Fetcher | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_bytes: int = DEFAULT_MAX_BYTES,
    now: Callable[[], str] = _timestamp,
) -> ProbeOutcome:
    """Send exactly one request and store a sanitized response plus a manifest."""
    secrets = (credentials.cert_key, credentials.cert_id)
    variants = secret_variants(secrets)
    stamp = now()
    digest = request_digest(query)
    manifest: dict[str, Any] = {
        "tool": f"agrihungry-ml {__version__} kamis-probe",
        "manifest_schema": MANIFEST_SCHEMA,
        "requested_at": stamp,
        "endpoint": f"{KAMIS_SCHEME}://{KAMIS_HOST}{KAMIS_PATH}",
        "params": query.params(),
        "request_sha256": digest,
        "credential_params": {p: REDACTED for p in CREDENTIAL_PARAMS},
        "sanitized": True,
        "sanitization": (
            "credential values and URL/JSON-escaped forms replaced with "
            f"{REDACTED!r} in all keys/values; values of {sorted(ECHO_CREDENTIAL_KEYS)} "
            "always redacted; otherwise content and structure unchanged"
        ),
        "outcome": "IN_PROGRESS",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    # Reserved before sending: a crash after the request still leaves an IN_PROGRESS record.
    base = _reserve_base(out_dir, f"{stamp}_{request_stem(query, digest)}", manifest, secrets)
    mpath = out_dir / f"{base}.manifest.json"
    try:
        url = build_url(query, credentials)
        result = (fetch or https_fetch)(url, timeout_s, max_bytes)
        del url
    except ProbeError as exc:
        manifest.update({"outcome": exc.code})
        if exc.retry_after is not None:
            manifest["retry_after"] = exc.retry_after.as_record()
        _write_checked(mpath, manifest, secrets)
        return ProbeOutcome(exc.code, None, True, None, mpath, {}, exc.retry_after)

    text = redact_text(result.body.decode("utf-8", errors="replace"), variants)
    manifest.update(
        {
            "http_status": result.status,
            "content_type": result.content_type,
            "elapsed_s": result.elapsed_s,
            "response_bytes": len(result.body),
        }
    )
    try:
        payload: Any = json.loads(text)
    except ValueError:
        payload = None

    if payload is None:
        artifact = out_dir / f"{base}.response.sanitized.txt"
        _write_text_checked(artifact, text, secrets, exclusive=True)
        status, code, stop, summary = "NON_JSON_RESPONSE", None, True, {}
    else:
        payload = sanitize(payload, variants)
        artifact = out_dir / f"{base}.response.sanitized.json"
        _write_checked(artifact, payload, secrets, exclusive=True)
        code = extract_source_code(payload)
        rows = item_rows(payload)
        if code is None:
            status, stop = "UNKNOWN_SHAPE", True
        elif code == "000":
            valid = success_rows(payload)
            if valid is None:
                # Never report a malformed 000 body as (empty) successful data.
                status, stop = "MALFORMED_SOURCE_000", True
            else:
                status, stop, rows = "SOURCE_000", False, valid
        else:
            status, stop = f"SOURCE_{code}", code in STOP_CODES or code not in SOURCE_CODES
        summary = summarize_rows(rows)
        manifest["top_level_keys"] = sorted(payload) if isinstance(payload, Mapping) else None

    manifest.update(
        {
            "outcome": status,
            "source_code": code,
            "source_message": SOURCE_CODES.get(code or "", None),
            "artifact": artifact.name,
            "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "summary": summary,
        }
    )
    _write_checked(mpath, manifest, secrets)
    return ProbeOutcome(status, code, stop, artifact, mpath, summary)


def _write_text_checked(
    path: Path, text: str, secrets: Iterable[str], *, exclusive: bool = False
) -> None:
    """Write after the secret check. ``exclusive`` never touches an existing file.

    Non-exclusive writes are only used to finalize this run's own reserved manifest.
    """
    assert_no_secret(text, secrets)
    if not exclusive:
        path.write_text(text, encoding="utf-8")
        return
    try:
        with path.open("x", encoding="utf-8") as fh:
            fh.write(text)
    except FileExistsError:
        raise ProbeError("OUTPUT_EXISTS") from None


def _write_checked(
    path: Path, obj: Any, secrets: Iterable[str], *, exclusive: bool = False
) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n"
    _write_text_checked(path, text, secrets, exclusive=exclusive)
