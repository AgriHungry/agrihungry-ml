import logging
import socket
from pathlib import Path

import pytest

from agrihungry_ml.cli import EXIT_MISSING, EXIT_READY, EXIT_UNSUPPORTED_TARGET, EXIT_USAGE, main
from agrihungry_ml.config import EnvFileNotFoundError
from agrihungry_ml.db_config import (
    ALL_DB_VARIABLES,
    ML_DB_HOST,
    ML_DB_NAME,
    ML_DB_PASSWORD,
    ML_DB_PORT,
    ML_DB_USERNAME,
    DbConfigError,
    is_loopback_host,
    load_db_config,
)

FAKE_USER = "db-user-SENTINEL-4a1e"
FAKE_PASSWORD = "db-pass-SENTINEL-c93b"  # noqa: S105 - test sentinel
REMOTE_HOST = "db-host-SENTINEL.example.invalid"


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Empty working directory, no ML_DB_* variables, and any socket use fails the test."""
    for name in ALL_DB_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)

    def _no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    return tmp_path


def creds_env(**extra: str) -> dict[str, str]:
    return {ML_DB_USERNAME: FAKE_USER, ML_DB_PASSWORD: FAKE_PASSWORD, **extra}


def test_defaults_match_be_local_compose() -> None:
    status = load_db_config(environ=creds_env())

    assert status.ready
    assert status.defaulted == (ML_DB_HOST, ML_DB_PORT, ML_DB_NAME)
    target = status.target()
    assert (target.host, target.port, target.database) == ("127.0.0.1", 3306, "agrihungry")
    assert target.loopback


def test_missing_credentials_are_reported_by_name() -> None:
    status = load_db_config(environ={})

    assert not status.ready
    assert status.missing == (ML_DB_USERNAME, ML_DB_PASSWORD)
    with pytest.raises(ValueError, match="Missing required variables"):
        status.target()


def test_process_environment_wins_over_file_and_blank_counts_as_missing(tmp_path: Path) -> None:
    env_file = tmp_path / "db.env"
    env_file.write_text(
        f"{ML_DB_USERNAME}=file-user\n{ML_DB_PASSWORD}=file-pass\n{ML_DB_PORT}=3307\n",
        encoding="utf-8",
    )

    status = load_db_config(env_file, environ={ML_DB_PASSWORD: "  ", ML_DB_PORT: "3308"})

    assert status.missing == (ML_DB_PASSWORD,)
    assert status._values[ML_DB_PORT] == "3308"
    assert status._values[ML_DB_USERNAME] == "file-user"


def test_bom_file_is_accepted(tmp_path: Path) -> None:
    env_file = tmp_path / "bom.env"
    env_file.write_text(
        f"{ML_DB_USERNAME}={FAKE_USER}\n{ML_DB_PASSWORD}={FAKE_PASSWORD}\n", encoding="utf-8-sig"
    )

    assert load_db_config(env_file, environ={}).ready


def test_explicit_missing_env_file_raises(tmp_path: Path) -> None:
    with pytest.raises(EnvFileNotFoundError):
        load_db_config(tmp_path / "nope.env", environ={})


def test_repr_never_contains_secret_values() -> None:
    status = load_db_config(environ=creds_env())
    text = repr(status) + repr(status.target())

    assert FAKE_PASSWORD not in text
    assert FAKE_USER not in text


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        (ML_DB_PORT, "0"),
        (ML_DB_PORT, "65536"),
        (ML_DB_PORT, "33o6"),
        (ML_DB_PORT, "-1"),
        (ML_DB_NAME, "agri;drop"),
        (ML_DB_NAME, "a" * 65),
        (ML_DB_HOST, "127.0.0.1/evil"),
        (ML_DB_HOST, "local host"),
    ],
)
def test_invalid_values_name_the_variable_only(variable: str, value: str) -> None:
    status = load_db_config(environ=creds_env(**{variable: value}))

    with pytest.raises(DbConfigError) as excinfo:
        status.target()
    assert excinfo.value.variable == variable
    assert value not in str(excinfo.value)


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("localhost", True),
        ("LOCALHOST", True),
        ("127.0.0.1", True),
        ("127.1.2.3", True),
        ("::1", True),
        ("[::1]", True),
        ("10.0.0.5", False),
        ("192.168.0.10", False),
        ("db.example.invalid", False),
        ("0.0.0.0", False),  # noqa: S104 - parsed as data, never bound
    ],
)
def test_loopback_detection(host: str, expected: bool) -> None:
    assert is_loopback_host(host) is expected


def test_cli_ready_prints_target_without_secrets(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ML_DB_USERNAME, FAKE_USER)
    monkeypatch.setenv(ML_DB_PASSWORD, FAKE_PASSWORD)
    monkeypatch.setenv(ML_DB_PORT, "3307")

    code = main(["check-db-config"])

    out = capsys.readouterr()
    assert code == EXIT_READY
    assert "target: 127.0.0.1:3307/agrihungry (loopback: this machine only)" in out.out
    assert f"{ML_DB_PASSWORD}: set" in out.out
    assert f"{ML_DB_HOST}: default" in out.out
    assert "no database connection was attempted" in out.out
    assert FAKE_PASSWORD not in out.out + out.err
    assert FAKE_USER not in out.out + out.err


def test_cli_missing_returns_1(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check-db-config"]) == EXIT_MISSING
    assert f"status: missing {ML_DB_USERNAME}, {ML_DB_PASSWORD}" in capsys.readouterr().out


def test_cli_remote_host_is_refused_without_echoing_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ML_DB_USERNAME, FAKE_USER)
    monkeypatch.setenv(ML_DB_PASSWORD, FAKE_PASSWORD)
    monkeypatch.setenv(ML_DB_HOST, REMOTE_HOST)

    code = main(["check-db-config"])

    out = capsys.readouterr()
    assert code == EXIT_UNSUPPORTED_TARGET
    assert "not a loopback address" in out.err
    assert REMOTE_HOST not in out.out + out.err
    assert "status: ready" not in out.out


def test_cli_invalid_value_returns_usage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ML_DB_USERNAME, FAKE_USER)
    monkeypatch.setenv(ML_DB_PASSWORD, FAKE_PASSWORD)
    monkeypatch.setenv(ML_DB_PORT, "not-a-port")

    assert main(["check-db-config"]) == EXIT_USAGE
    assert f"Invalid value for {ML_DB_PORT}" in capsys.readouterr().err


def test_cli_explicit_missing_env_file_returns_usage(tmp_path: Path) -> None:
    assert main(["check-db-config", "--env-file", str(tmp_path / "absent.env")]) == EXIT_USAGE


def test_cli_reads_default_env_local(
    isolated_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (isolated_env / ".env.local").write_text(
        f"{ML_DB_USERNAME}={FAKE_USER}\n{ML_DB_PASSWORD}={FAKE_PASSWORD}\n", encoding="utf-8"
    )

    assert main(["check-db-config"]) == EXIT_READY
    assert "[found]" in capsys.readouterr().out


SPACED_PASSWORD = "  db-pass-SENTINEL-7d2f \t"  # noqa: S105 - test sentinel
SPACED_USER = " db-user-SENTINEL-91aa "


def test_credentials_keep_surrounding_whitespace_from_environment() -> None:
    status = load_db_config(environ={ML_DB_USERNAME: SPACED_USER, ML_DB_PASSWORD: SPACED_PASSWORD})

    assert status.ready
    target = status.target()
    assert target.password == SPACED_PASSWORD
    assert target.username == SPACED_USER


def test_quoted_file_credentials_keep_surrounding_whitespace(tmp_path: Path) -> None:
    env_file = tmp_path / "quoted.env"
    env_file.write_text(
        f'{ML_DB_USERNAME}="{SPACED_USER}"\n{ML_DB_PASSWORD}="{SPACED_PASSWORD}"\n',
        encoding="utf-8",
    )

    target = load_db_config(env_file, environ={}).target()

    assert target.password == SPACED_PASSWORD
    assert target.username == SPACED_USER


@pytest.mark.parametrize("blank", ["", " ", "\t", " \t\n "])
@pytest.mark.parametrize("variable", [ML_DB_USERNAME, ML_DB_PASSWORD])
def test_empty_or_whitespace_only_credential_is_missing(variable: str, blank: str) -> None:
    status = load_db_config(environ=creds_env(**{variable: blank}))

    assert status.missing == (variable,)
    assert variable not in status.present
    assert not status.ready


def test_non_secret_settings_are_still_trimmed() -> None:
    status = load_db_config(
        environ=creds_env(**{ML_DB_HOST: " localhost ", ML_DB_PORT: " 3307\t", ML_DB_NAME: " ah "})
    )

    target = status.target()
    assert (target.host, target.port, target.database) == ("localhost", 3307, "ah")


def test_spaced_credentials_never_appear_in_repr_logs_or_cli_output(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    status = load_db_config(environ={ML_DB_USERNAME: SPACED_USER, ML_DB_PASSWORD: SPACED_PASSWORD})
    text = repr(status) + repr(status.target()) + str(status.target())
    for secret in (SPACED_PASSWORD, SPACED_USER, SPACED_PASSWORD.strip(), SPACED_USER.strip()):
        assert secret not in text

    monkeypatch.setenv(ML_DB_USERNAME, SPACED_USER)
    monkeypatch.setenv(ML_DB_PASSWORD, SPACED_PASSWORD)
    assert main(["check-db-config"]) == EXIT_READY
    out = capsys.readouterr()
    for secret in (SPACED_PASSWORD.strip(), SPACED_USER.strip()):
        assert secret not in out.out + out.err + caplog.text
