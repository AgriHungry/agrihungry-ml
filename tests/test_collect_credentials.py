"""SCRUM-176: the ``KMA_SERVICE_KEY`` commands read it by the rule of ``config.py``.

Every case runs in a temporary working directory with the variable set explicitly (or removed
there), so a developer's own ``.env.local`` is never read. Transports are fakes: no network.
"""

from __future__ import annotations

import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agrihungry_ml.cli import main
from agrihungry_ml.collection import kat_sale
from agrihungry_ml.collection import kma_asos as ka
from agrihungry_ml.research import cli as research_cli

ROOT = Path(__file__).resolve().parents[1]
NAME = "KMA_SERVICE_KEY"
FROM_ENV = "env-SENTINEL+1a2b/=="
FROM_FILE = "file-SENTINEL-3c4d"
OTHER = "other-SENTINEL-9f8e"

# Runs one command and returns (exit code, keys that reached the transport).
Runner = Callable[[Path | None], tuple[int, list[str]]]


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("network access in a test")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.delenv(NAME, raising=False)
    monkeypatch.chdir(tmp_path)


def _wholesale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Runner:
    def run(env_file: Path | None) -> tuple[int, list[str]]:
        used: list[str] = []

        def fetch(url: str) -> str:
            query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
            used.append(query["serviceKey"])
            raise ValueError("stop after the first request")

        monkeypatch.setattr(ka, "http_fetch", fetch)
        argv = ["wholesale-collect", "--data-dir", str(tmp_path / "wholesale")]
        argv += ["--mapping", str(ROOT / "config" / "wholesale_items.json")]
        argv += ["--items", "onion", "--lookback-days", "1"]
        if env_file is not None:
            argv += ["--env-file", str(env_file)]
        return main(argv), used

    return run


def _weather(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Runner:
    def run(env_file: Path | None) -> tuple[int, list[str]]:
        used: list[str] = []

        def collect(run_dir: Path, key: str, *args: Any, **kwargs: Any) -> None:
            used.append(key)
            raise ka.KmaError("stop before any request")

        monkeypatch.setattr(ka, "collect", collect)
        argv = ["weather-collect", "--run-dir", str(tmp_path / "run")]
        argv += ["--stations", str(ROOT / "config" / "kma_asos_stations.json")]
        if env_file is not None:
            argv += ["--env-file", str(env_file)]
        return main(argv), used

    return run


def _model_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Runner:
    # The stage function itself: the command around it needs the optional research dependencies.
    def run(env_file: Path | None) -> tuple[int, list[str]]:
        used: list[str] = []

        def collect_days(run_dir: Path, key: str, *args: Any, **kwargs: Any) -> None:
            used.append(key)
            raise ka.KmaError("stop before any request")

        monkeypatch.setattr(kat_sale, "collect_days", collect_days)
        cfg = {"data": {"wholesale_dir": str(tmp_path / "search")}}
        return research_cli._collect("collect-wholesale", cfg, env_file), used

    return run


# command -> (runner factory, exit code without a key, exit code for a missing --env-file)
COMMANDS = {
    "wholesale-collect": (_wholesale, 1, 2),
    "weather-collect": (_weather, 2, 2),
    "model-search": (_model_search, 3, 3),
}


@pytest.fixture(params=list(COMMANDS))
def command(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Runner, int, int]:
    factory, missing, no_file = COMMANDS[request.param]
    return factory(tmp_path, monkeypatch), missing, no_file


def _write(path: Path, value: str, encoding: str = "utf-8") -> Path:
    path.write_text(f"{NAME}={value}\n", encoding=encoding)
    return path


def test_environment_only(
    command: tuple[Runner, int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _, _ = command
    monkeypatch.setenv(NAME, f"  {FROM_ENV}\n")
    assert run(None)[1] == [FROM_ENV]


def test_default_env_file_only(command: tuple[Runner, int, int], tmp_path: Path) -> None:
    run, _, _ = command
    _write(tmp_path / ".env.local", FROM_FILE)
    assert run(None)[1] == [FROM_FILE]


def test_explicit_env_file_replaces_the_default(
    command: tuple[Runner, int, int], tmp_path: Path
) -> None:
    run, _, _ = command
    _write(tmp_path / ".env.local", OTHER)
    assert run(_write(tmp_path / "custom.env", FROM_FILE))[1] == [FROM_FILE]


@pytest.mark.parametrize("explicit", [False, True])
def test_environment_wins_over_the_file(
    command: tuple[Runner, int, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
) -> None:
    run, _, _ = command
    path = _write(tmp_path / ".env.local", FROM_FILE)
    monkeypatch.setenv(NAME, FROM_ENV)
    assert run(path if explicit else None)[1] == [FROM_ENV]


@pytest.mark.parametrize("explicit", [False, True])
def test_env_file_with_bom(
    command: tuple[Runner, int, int], tmp_path: Path, explicit: bool
) -> None:
    run, _, _ = command
    path = _write(tmp_path / ".env.local", FROM_FILE, encoding="utf-8-sig")
    assert run(path if explicit else None)[1] == [FROM_FILE]


def test_dollar_in_the_file_is_taken_literally(
    command: tuple[Runner, int, int], tmp_path: Path
) -> None:
    run, _, _ = command
    value = "file-SENTINEL-${HOME}-5e6f"
    assert run(_write(tmp_path / "custom.env", value))[1] == [value]


def test_missing_explicit_env_file_is_an_error(
    command: tuple[Runner, int, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run, _, no_file = command
    monkeypatch.setenv(NAME, FROM_ENV)  # even so, as in check-config
    code, used = run(tmp_path / "absent.env")
    captured = capsys.readouterr()
    assert (code, used) == (no_file, [])
    assert FROM_ENV not in captured.out + captured.err


@pytest.mark.parametrize(
    ("environment", "content"),
    [
        (None, None),  # nothing anywhere
        (None, f"OTHER_SECRET={OTHER}\n"),  # a file without the variable
        (None, f'{NAME}="   "\nOTHER_SECRET={OTHER}\n'),  # blank in the file
        ("", f"{NAME}={FROM_FILE}\n"),  # a defined environment variable, even blank, wins
        ("   ", f"{NAME}={FROM_FILE}\n"),
    ],
)
def test_without_a_key_the_message_names_it_and_shows_no_value(
    command: tuple[Runner, int, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    environment: str | None,
    content: str | None,
) -> None:
    run, missing, _ = command
    if environment is not None:
        monkeypatch.setenv(NAME, environment)
    if content is not None:
        (tmp_path / ".env.local").write_text(content, encoding="utf-8")
    code, used = run(None)
    captured = capsys.readouterr()
    assert (code, used) == (missing, [])
    assert NAME in captured.err and ".env.local" in captured.err
    assert "SENTINEL" not in captured.out + captured.err
