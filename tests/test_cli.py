import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from agrihungry_ml.cli import EXIT_MISSING, EXIT_READY, EXIT_USAGE, main
from agrihungry_ml.config import KAMIS_CERT_ID, KAMIS_CERT_KEY, REQUIRED_VARIABLES

FAKE_CERT_KEY = "cli-key-SENTINEL-55d1"
FAKE_CERT_ID = "cli-id-SENTINEL-0e29"


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run every test in an empty directory without KAMIS variables and without network."""
    for name in REQUIRED_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)

    def _no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    return tmp_path


def test_check_config_reports_missing_names_without_env_file(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["check-config"])

    out = capsys.readouterr().out
    assert code == EXIT_MISSING
    assert f"{KAMIS_CERT_KEY}: missing" in out
    assert f"{KAMIS_CERT_ID}: missing" in out
    assert "status: missing" in out
    assert "no KAMIS API request was made" in out


def test_check_config_ready_does_not_print_values(
    isolated_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (isolated_env / ".env.local").write_text(
        f"{KAMIS_CERT_KEY}={FAKE_CERT_KEY}\n{KAMIS_CERT_ID}={FAKE_CERT_ID}\n", encoding="utf-8"
    )

    code = main(["check-config"])

    captured = capsys.readouterr()
    assert code == EXIT_READY
    assert "status: ready" in captured.out
    assert "credentials not verified" in captured.out
    for fake in (FAKE_CERT_KEY, FAKE_CERT_ID):
        assert fake not in captured.out
        assert fake not in captured.err


def test_check_config_partial_does_not_print_present_value(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(KAMIS_CERT_KEY, FAKE_CERT_KEY)

    code = main(["check-config"])

    captured = capsys.readouterr()
    assert code == EXIT_MISSING
    assert f"{KAMIS_CERT_KEY}: set" in captured.out
    assert f"{KAMIS_CERT_ID}: missing" in captured.out
    assert FAKE_CERT_KEY not in captured.out + captured.err


def test_check_config_explicit_env_file_from_other_directory(
    isolated_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env_dir = isolated_env / "elsewhere"
    env_dir.mkdir()
    env_file = env_dir / "kamis.env"
    env_file.write_text(
        f"{KAMIS_CERT_KEY}={FAKE_CERT_KEY}\n{KAMIS_CERT_ID}={FAKE_CERT_ID}\n", "utf-8"
    )

    code = main(["check-config", "--env-file", str(env_file)])

    assert code == EXIT_READY
    assert FAKE_CERT_KEY not in capsys.readouterr().out


def test_check_config_missing_explicit_env_file_is_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["check-config", "--env-file", "nope.env"])

    captured = capsys.readouterr()
    assert code == EXIT_USAGE
    assert "Env file not found" in captured.err


def test_no_command_prints_help_with_usage_status(capsys: pytest.CaptureFixture[str]) -> None:
    code = main([])

    assert code == EXIT_USAGE
    assert "check-config" in capsys.readouterr().err


def test_module_help_works_without_credentials(isolated_env: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k not in REQUIRED_VARIABLES}
    result = subprocess.run(
        [sys.executable, "-m", "agrihungry_ml", "check-config", "--help"],
        capture_output=True,
        text=True,
        env=env,
        cwd=isolated_env,
        check=False,
    )

    assert result.returncode == 0
    assert "--env-file" in result.stdout
