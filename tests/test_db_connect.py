"""Tests for the opt-in read-only MySQL connectivity check (check-db-config --connect).

Unit tests use a fake driver. The ``real driver`` tests use PyMySQL against tiny TCP servers
bound to 127.0.0.1 inside the test (no MySQL, no external network) to prove that timeouts,
refused ports and non-MySQL peers end in bounded time with fixed codes.
"""

from __future__ import annotations

import logging
import socket
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pymysql
import pytest

import agrihungry_ml
from agrihungry_ml import db_connect
from agrihungry_ml.cli import (
    EXIT_DB_CONNECT_FAILED,
    EXIT_MISSING,
    EXIT_READY,
    EXIT_UNSUPPORTED_TARGET,
    EXIT_USAGE,
    main,
)
from agrihungry_ml.db_config import (
    ALL_DB_VARIABLES,
    ML_DB_HOST,
    ML_DB_PASSWORD,
    ML_DB_PORT,
    ML_DB_USERNAME,
    DbTarget,
)

FAKE_USER = "db-user-SENTINEL-7d20"
FAKE_PASSWORD = " db-pass-SENTINEL-e51f "  # noqa: S105 - test sentinel (with spaces)
REMOTE_HOST = "db-host-SENTINEL.example.invalid"
SECRETS = (FAKE_USER, FAKE_PASSWORD.strip())

TARGET = DbTarget(
    host="127.0.0.1", port=3306, database="agrihungry", username=FAKE_USER, password=FAKE_PASSWORD
)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ALL_DB_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def assert_no_secrets(*texts: str) -> None:
    for text in texts:
        for secret in SECRETS:
            assert secret not in text


# --------------------------------------------------------------------------- fake driver


class FakeCursor:
    def __init__(self, conn: FakeConnection) -> None:
        self.conn = conn

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        self.conn.cursor_closed = True

    def execute(self, sql: str) -> None:
        self.conn.executed.append(sql)
        if self.conn.query_error is not None:
            raise self.conn.query_error

    def fetchone(self) -> Any:
        return self.conn.row


class FakeConnection:
    def __init__(
        self,
        row: Any = ("8.4.5",),
        query_error: BaseException | None = None,
        close_error: BaseException | None = None,
    ) -> None:
        self.row = row
        self.query_error = query_error
        self.close_error = close_error
        self.executed: list[str] = []
        self.closed = 0
        self.cursor_closed = False

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def close(self) -> None:
        self.closed += 1
        if self.close_error is not None:
            raise self.close_error


class FakeConnect:
    def __init__(self, conn: FakeConnection | None = None, error: BaseException | None = None):
        self.conn = conn
        self.error = error
        self.kwargs: dict[str, Any] = {}
        self.calls = 0

    def __call__(self, **kwargs: Any) -> FakeConnection:
        self.calls += 1
        self.kwargs = kwargs
        if self.error is not None:
            raise self.error
        assert self.conn is not None
        return self.conn


def test_success_runs_only_version_query_and_closes() -> None:
    conn = FakeConnection(row=("8.4.5",))
    connect = FakeConnect(conn)

    result = db_connect.check_connection(TARGET, 7, connect=connect)

    assert result.ok
    assert result.code == db_connect.CONNECTED
    assert result.server_version == "8.4.5"
    assert conn.executed == ["SELECT VERSION()"]
    assert conn.cursor_closed
    assert conn.closed == 1


def test_driver_gets_bounded_timeouts_and_safe_options() -> None:
    connect = FakeConnect(FakeConnection())

    db_connect.check_connection(TARGET, 7, connect=connect)

    kw = connect.kwargs
    assert kw["connect_timeout"] == kw["read_timeout"] == kw["write_timeout"] == 7
    assert kw["local_infile"] is False
    assert kw["autocommit"] is None  # driver sends no SET AUTOCOMMIT
    assert "init_command" not in kw and "client_flag" not in kw
    assert kw["user"] == FAKE_USER
    assert kw["password"] == FAKE_PASSWORD  # credentials passed exactly as configured
    assert (kw["host"], kw["port"], kw["database"]) == ("127.0.0.1", 3306, "agrihungry")


def test_bracketed_ipv6_host_is_unwrapped_for_the_driver() -> None:
    connect = FakeConnect(FakeConnection())
    target = DbTarget("[::1]", 3306, "agrihungry", FAKE_USER, FAKE_PASSWORD)

    db_connect.check_connection(target, connect=connect)

    assert connect.kwargs["host"] == "::1"
    assert connect.kwargs["connect_timeout"] == db_connect.DEFAULT_TIMEOUT_SECONDS


def test_query_failure_still_closes_connection() -> None:
    conn = FakeConnection(query_error=pymysql.err.OperationalError(2013, "Lost connection"))

    result = db_connect.check_connection(TARGET, connect=FakeConnect(conn))

    assert result.code == db_connect.CONNECTION_LOST
    assert conn.closed == 1


def test_close_error_is_suppressed() -> None:
    conn = FakeConnection(close_error=pymysql.err.Error("Already closed"))

    result = db_connect.check_connection(TARGET, connect=FakeConnect(conn))

    assert result.ok
    assert conn.closed == 1


@pytest.mark.parametrize("row", [None, (), ("8.4.5; DROP",), (b"\xff" * 3,), (None,), ("",)])
def test_unexpected_version_result_is_not_echoed(row: Any) -> None:
    conn = FakeConnection(row=row)

    result = db_connect.check_connection(TARGET, connect=FakeConnect(conn))

    assert result.code == db_connect.UNEXPECTED_VERSION_RESULT
    assert result.server_version is None
    assert conn.closed == 1


def test_bytes_version_is_decoded() -> None:
    result = db_connect.check_connection(TARGET, connect=FakeConnect(FakeConnection((b"8.4.5",))))

    assert result.server_version == "8.4.5"


def _timeout_wrapped() -> BaseException:
    # Shape PyMySQL produces for a read timeout: OperationalError raised while handling
    # the socket's TimeoutError (so the TimeoutError is the implicit __context__).
    exc = pymysql.err.OperationalError(2013, "Lost connection to MySQL server (timed out)")
    exc.__context__ = TimeoutError("timed out")
    return exc


def _with_original(exc: pymysql.err.OperationalError, original: BaseException) -> BaseException:
    exc.original_exception = original  # type: ignore[attr-defined]
    return exc


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (
            pymysql.err.OperationalError(
                1045, f"Access denied for user '{FAKE_USER}'@'localhost' (using password: YES)"
            ),
            db_connect.AUTH_FAILED,
        ),
        (
            pymysql.err.OperationalError(1044, f"Access denied for user '{FAKE_USER}' to db"),
            db_connect.AUTH_FAILED,
        ),
        (pymysql.err.OperationalError(1049, "Unknown database 'x'"), db_connect.UNKNOWN_DATABASE),
        (
            _with_original(
                pymysql.err.OperationalError(2003, f"Can't connect to {REMOTE_HOST}"),
                ConnectionRefusedError(),
            ),
            db_connect.CONNECT_FAILED,
        ),
        (
            _with_original(
                pymysql.err.OperationalError(2003, "Can't connect (timed out)"), TimeoutError()
            ),
            db_connect.TIMEOUT,
        ),
        (_timeout_wrapped(), db_connect.TIMEOUT),
        (pymysql.err.OperationalError(2006, "gone away"), db_connect.CONNECTION_LOST),
        (pymysql.err.OperationalError(2059, "plugin"), db_connect.AUTH_PLUGIN_ERROR),
        (pymysql.err.OperationalError(1130, f"Host '{REMOTE_HOST}' not allowed"), "DB_ERROR_1130"),
        (RuntimeError(f"boom {FAKE_PASSWORD} {FAKE_USER}"), "DB_UNEXPECTED_RuntimeError"),
        (pymysql.err.InternalError(f"Packet sequence {FAKE_USER}"), "DB_UNEXPECTED_InternalError"),
    ],
)
def test_connect_errors_map_to_fixed_codes_without_messages(
    error: BaseException, code: str
) -> None:
    result = db_connect.check_connection(TARGET, connect=FakeConnect(error=error))

    assert result.code == code
    assert not result.ok
    assert result.server_version is None
    assert_no_secrets(repr(result), result.code)
    assert REMOTE_HOST not in repr(result)


@pytest.mark.parametrize("value", [0, 31, -1, True, 2.5, "5"])
def test_timeout_out_of_range_is_rejected_before_connecting(value: Any) -> None:
    connect = FakeConnect(FakeConnection())

    with pytest.raises(db_connect.TimeoutOutOfRangeError):
        db_connect.check_connection(TARGET, value, connect=connect)
    assert connect.calls == 0


def test_missing_driver_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_driver() -> Any:
        raise ImportError("no module")

    monkeypatch.setattr(db_connect, "_default_connect", no_driver)

    assert db_connect.check_connection(TARGET).code == db_connect.DRIVER_UNAVAILABLE


def test_target_repr_and_result_hide_credentials() -> None:
    result = db_connect.check_connection(TARGET, connect=FakeConnect(FakeConnection()))

    assert_no_secrets(repr(TARGET), repr(result), str(result))


# --------------------------------------------------------------------------- real driver


@pytest.fixture
def loopback_server() -> Iterator[Any]:
    """Start a 127.0.0.1 TCP server; ``mode`` decides what it does with each client."""
    servers: list[tuple[socket.socket, threading.Event, list[socket.socket]]] = []

    def start(mode: str) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        srv.settimeout(0.2)
        stop = threading.Event()
        clients: list[socket.socket] = []

        def run() -> None:
            while not stop.is_set():
                try:
                    client, _ = srv.accept()
                except OSError:
                    continue
                if mode == "close":
                    client.close()
                else:  # "silent": accept and never send a handshake
                    clients.append(client)

        threading.Thread(target=run, daemon=True).start()
        servers.append((srv, stop, clients))
        return srv.getsockname()[1]

    yield start
    for srv, stop, clients in servers:
        stop.set()
        for client in clients:
            client.close()
        srv.close()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _target(port: int) -> DbTarget:
    return DbTarget("127.0.0.1", port, "agrihungry", FAKE_USER, FAKE_PASSWORD)


def test_real_driver_silent_server_times_out_within_bound(loopback_server: Any) -> None:
    port = loopback_server("silent")
    started = time.monotonic()

    result = db_connect.check_connection(_target(port), 1)

    elapsed = time.monotonic() - started
    assert result.code == db_connect.TIMEOUT
    assert elapsed < 5  # one 1 s read timeout plus slack, never the driver's unbounded default


def test_real_driver_peer_that_closes_is_connection_lost(loopback_server: Any) -> None:
    port = loopback_server("close")

    result = db_connect.check_connection(_target(port), 2)

    assert result.code == db_connect.CONNECTION_LOST


def test_real_driver_closed_port_is_connect_failed() -> None:
    result = db_connect.check_connection(_target(_free_port()), 2)

    assert result.code in {db_connect.CONNECT_FAILED, db_connect.TIMEOUT}
    # Windows may report a refused loopback connect slowly but still within the bound.
    assert result.elapsed_ms < 5000


# --------------------------------------------------------------------------- CLI


def creds_env(monkeypatch: pytest.MonkeyPatch, **extra: str) -> None:
    for name, value in {ML_DB_USERNAME: FAKE_USER, ML_DB_PASSWORD: FAKE_PASSWORD, **extra}.items():
        monkeypatch.setenv(name, value)


def _forbid_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("connection attempted")

    monkeypatch.setattr(db_connect, "check_connection", fail)
    monkeypatch.setattr(socket, "create_connection", fail)


def test_default_check_stays_offline_and_does_not_load_driver(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    creds_env(monkeypatch)
    _forbid_connection(monkeypatch)
    for name in ("agrihungry_ml.db_connect", "pymysql"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delattr(agrihungry_ml, "db_connect", raising=False)

    assert main(["check-db-config"]) == EXIT_READY

    out = capsys.readouterr().out
    assert "no database connection was attempted" in out
    assert "status: ready" in out
    assert "agrihungry_ml.db_connect" not in sys.modules
    assert "pymysql" not in sys.modules


def test_timeout_without_connect_is_usage_error(monkeypatch: pytest.MonkeyPatch) -> None:
    creds_env(monkeypatch)
    _forbid_connection(monkeypatch)

    assert main(["check-db-config", "--timeout", "3"]) == EXIT_USAGE


@pytest.mark.parametrize("value", ["0", "31"])
def test_connect_timeout_out_of_range_is_usage_error(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    creds_env(monkeypatch)
    _forbid_connection(monkeypatch)

    assert main(["check-db-config", "--connect", "--timeout", value]) == EXIT_USAGE


def test_connect_refuses_remote_host_before_connecting(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    creds_env(monkeypatch, **{ML_DB_HOST: REMOTE_HOST})
    _forbid_connection(monkeypatch)

    assert main(["check-db-config", "--connect"]) == EXIT_UNSUPPORTED_TARGET

    captured = capsys.readouterr()
    assert REMOTE_HOST not in captured.out + captured.err


def test_connect_with_missing_credentials_does_not_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_connection(monkeypatch)

    assert main(["check-db-config", "--connect"]) == EXIT_MISSING


def test_connect_success_prints_version_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    creds_env(monkeypatch, **{ML_DB_PORT: "3399"})
    seen: dict[str, Any] = {}

    def fake_check(target: DbTarget, timeout_seconds: int) -> db_connect.ConnectionCheck:
        seen["target"], seen["timeout"] = target, timeout_seconds
        return db_connect.ConnectionCheck(db_connect.CONNECTED, "8.4.5", 12)

    monkeypatch.setattr(db_connect, "check_connection", fake_check)
    caplog.set_level(logging.DEBUG)

    assert main(["check-db-config", "--connect", "--timeout", "4"]) == EXIT_READY

    captured = capsys.readouterr()
    assert seen["timeout"] == 4
    assert seen["target"].port == 3399
    assert seen["target"].password == FAKE_PASSWORD
    assert "server version: 8.4.5" in captured.out
    assert "status: connected" in captured.out
    assert "only SELECT VERSION() is run" in captured.out
    assert "no database connection was attempted" not in captured.out
    assert_no_secrets(captured.out, captured.err, caplog.text)


def test_connect_failure_returns_5_with_code_only(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    creds_env(monkeypatch)
    error = pymysql.err.OperationalError(
        1045, f"Access denied for user '{FAKE_USER}'@'localhost' (using password: YES)"
    )
    real_check = db_connect.check_connection

    def failing_check(target: DbTarget, timeout_seconds: int) -> db_connect.ConnectionCheck:
        return real_check(target, timeout_seconds, connect=FakeConnect(error=error))

    monkeypatch.setattr(db_connect, "check_connection", failing_check)
    caplog.set_level(logging.DEBUG)

    assert main(["check-db-config", "--connect"]) == EXIT_DB_CONNECT_FAILED

    captured = capsys.readouterr()
    assert "connection failed: DB_AUTH_FAILED" in captured.err
    assert "Access denied" not in captured.out + captured.err
    assert_no_secrets(captured.out, captured.err, caplog.text)


def test_connect_real_driver_against_closed_port_end_to_end(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    creds_env(monkeypatch, **{ML_DB_PORT: str(_free_port())})

    assert main(["check-db-config", "--connect", "--timeout", "2"]) == EXIT_DB_CONNECT_FAILED

    captured = capsys.readouterr()
    assert "127.0.0.1" in captured.out  # loopback target line is printed as before
    assert_no_secrets(captured.out, captured.err)
