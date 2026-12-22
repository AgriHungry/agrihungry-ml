"""Explicit, opt-in, read-only connectivity check for the local MySQL (SCRUM-66).

Used only by ``agrihungry-ml check-db-config --connect``. The default ``check-db-config``
stays offline and never imports this module.

What the check does, and nothing more:

1. Opens one TCP connection to a target that :mod:`agrihungry_ml.db_config` already
   validated (the CLI refuses non-loopback hosts before calling this module).
2. Lets the driver authenticate and run its own session setup (``SET NAMES``). Autocommit is
   left untouched (``autocommit=None``) so the driver sends no ``SET AUTOCOMMIT``.
3. Runs exactly one statement, :data:`VERSION_QUERY` (``SELECT VERSION()``).
4. Closes the connection in every outcome.

It never runs DDL, DML, migrations or account statements, never enables ``LOCAL INFILE``,
and never reads a table, so it says nothing about whether any schema exists.

Every network step is bounded by ``timeout_seconds`` (driver ``connect_timeout``,
``read_timeout`` and ``write_timeout``). Failures are reported as fixed codes derived from
the exception type and MySQL error number only: driver messages are never shown because they
can contain the username or host (for example ``Access denied for user '...'``).

Driver: PyMySQL (pure Python) with its ``rsa`` extra (``cryptography``), which MySQL 8.4's
default ``caching_sha2_password`` needs for a full authentication when TLS is not used.
PyMySQL's default TLS mode is "preferred": TLS is used when the server offers it, without
certificate verification. That is acceptable only because the target is this machine's
loopback interface; a remote target would need verified TLS and is out of scope.
"""

from __future__ import annotations

import contextlib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agrihungry_ml.db_config import DbTarget

VERSION_QUERY = "SELECT VERSION()"

DEFAULT_TIMEOUT_SECONDS = 5
MIN_TIMEOUT_SECONDS = 1
MAX_TIMEOUT_SECONDS = 30

CONNECTED = "DB_CONNECTED"
TIMEOUT = "DB_TIMEOUT"
CONNECT_FAILED = "DB_CONNECT_FAILED"  # e.g. connection refused: nothing listening on the port
CONNECTION_LOST = "DB_CONNECTION_LOST"  # the peer closed the connection or is not MySQL
AUTH_FAILED = "DB_AUTH_FAILED"  # wrong username/password, or no access to the database
UNKNOWN_DATABASE = "DB_UNKNOWN_DATABASE"
AUTH_PLUGIN_ERROR = "DB_AUTH_PLUGIN_ERROR"
DRIVER_UNAVAILABLE = "DB_DRIVER_UNAVAILABLE"
UNEXPECTED_VERSION_RESULT = "DB_UNEXPECTED_VERSION_RESULT"

# MySQL server error numbers (ER_*) and client error numbers (CR_*). Numbers are not secret.
_AUTH_ERRNOS = frozenset({1044, 1045, 1698})  # DBACCESS_DENIED, ACCESS_DENIED, ..._NO_PASSWORD
_UNKNOWN_DB_ERRNOS = frozenset({1049})
_CONNECT_ERRNOS = frozenset({2002, 2003})  # CONNECTION_ERROR, CONN_HOST_ERROR
_LOST_ERRNOS = frozenset({2006, 2013})  # SERVER_GONE_ERROR, SERVER_LOST
_AUTH_PLUGIN_ERRNOS = frozenset({2059, 2061})  # AUTH_PLUGIN_CANNOT_LOAD, AUTH_PLUGIN_ERR

_VERSION_RE = re.compile(r"[0-9A-Za-z.+_-]{1,64}")

ConnectFn = Callable[..., Any]


class TimeoutOutOfRangeError(ValueError):
    def __init__(self) -> None:
        super().__init__(
            "timeout must be an integer from "
            f"{MIN_TIMEOUT_SECONDS} to {MAX_TIMEOUT_SECONDS} seconds"
        )


@dataclass(frozen=True)
class ConnectionCheck:
    """Result of one check. Contains no credential, host or driver message."""

    code: str
    server_version: str | None = None
    elapsed_ms: int = 0

    @property
    def ok(self) -> bool:
        return self.code == CONNECTED


def validate_timeout(seconds: int) -> int:
    if isinstance(seconds, bool) or not isinstance(seconds, int):
        raise TimeoutOutOfRangeError()
    if not MIN_TIMEOUT_SECONDS <= seconds <= MAX_TIMEOUT_SECONDS:
        raise TimeoutOutOfRangeError()
    return seconds


def _default_connect() -> ConnectFn:
    import pymysql  # lazy: the offline config check must not import the driver

    return pymysql.connect


def _caused_by_timeout(exc: BaseException) -> bool:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, TimeoutError):
            return True
        original = getattr(current, "original_exception", None)
        if isinstance(original, TimeoutError):
            return True
        current = current.__cause__ or current.__context__
    return False


def _errno_of(exc: BaseException) -> int | None:
    args = getattr(exc, "args", ())
    if args and isinstance(args[0], int) and not isinstance(args[0], bool):
        return args[0]
    return None


def classify_error(exc: BaseException) -> str:
    """Map an exception to a fixed code. Never uses the exception message."""
    if _caused_by_timeout(exc):
        return TIMEOUT
    number = _errno_of(exc)
    if number in _AUTH_ERRNOS:
        return AUTH_FAILED
    if number in _UNKNOWN_DB_ERRNOS:
        return UNKNOWN_DATABASE
    if number in _CONNECT_ERRNOS:
        return CONNECT_FAILED
    if number in _LOST_ERRNOS:
        return CONNECTION_LOST
    if number in _AUTH_PLUGIN_ERRNOS:
        return AUTH_PLUGIN_ERROR
    if number is not None:
        return f"DB_ERROR_{number}"
    return f"DB_UNEXPECTED_{type(exc).__name__}"


def _clean_version(value: object) -> str | None:
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="replace")
    if isinstance(value, str) and _VERSION_RE.fullmatch(value):
        return value
    return None


def check_connection(
    target: DbTarget,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    connect: ConnectFn | None = None,
) -> ConnectionCheck:
    """Connect once, run ``SELECT VERSION()``, close. Never raises for connection errors."""
    timeout = validate_timeout(timeout_seconds)
    started = time.monotonic()

    def done(code: str, version: str | None = None) -> ConnectionCheck:
        return ConnectionCheck(code, version, int((time.monotonic() - started) * 1000))

    if connect is None:
        try:
            connect = _default_connect()
        except ImportError:
            return done(DRIVER_UNAVAILABLE)

    conn = None
    try:
        conn = connect(
            host=target.host.strip("[]"),
            port=target.port,
            user=target.username,
            password=target.password,
            database=target.database,
            connect_timeout=timeout,
            read_timeout=timeout,
            write_timeout=timeout,
            autocommit=None,
            local_infile=False,
            charset="utf8mb4",
        )
        with conn.cursor() as cursor:
            cursor.execute(VERSION_QUERY)
            row = cursor.fetchone()
    except Exception as exc:  # noqa: BLE001 - classified into a fixed code, message dropped
        return done(classify_error(exc))
    finally:
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()

    version = _clean_version(row[0]) if row else None
    if version is None:
        return done(UNEXPECTED_VERSION_RESULT)
    return done(CONNECTED, version)
