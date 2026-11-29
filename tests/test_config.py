import os
from pathlib import Path

import pytest

from agrihungry_ml.config import (
    KAMIS_CERT_ID,
    KAMIS_CERT_KEY,
    REQUIRED_VARIABLES,
    EnvFileNotFoundError,
    load_config,
)

FAKE_CERT_KEY = "test-key-SENTINEL-7f3a"
FAKE_CERT_ID = "test-id-SENTINEL-91bc"


def write_env(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_values_loaded_from_explicit_env_file(tmp_path: Path) -> None:
    env_file = write_env(
        tmp_path / "custom.env",
        f"{KAMIS_CERT_KEY}={FAKE_CERT_KEY}\n{KAMIS_CERT_ID}={FAKE_CERT_ID}\n",
    )

    status = load_config(env_file, environ={})

    assert status.ready
    assert status.env_file_found
    assert status.missing == ()
    creds = status.credentials()
    assert (creds.cert_key, creds.cert_id) == (FAKE_CERT_KEY, FAKE_CERT_ID)


def test_default_env_file_is_resolved_from_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_env(tmp_path / ".env.local", f"{KAMIS_CERT_KEY}={FAKE_CERT_KEY}\n")
    monkeypatch.chdir(tmp_path)

    status = load_config(environ={})

    assert status.env_file_found
    assert status.present == (KAMIS_CERT_KEY,)
    assert status.missing == (KAMIS_CERT_ID,)


def test_missing_default_env_file_is_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    status = load_config(environ={})

    assert not status.env_file_found
    assert status.missing == REQUIRED_VARIABLES
    assert not status.ready


def test_missing_explicit_env_file_raises(tmp_path: Path) -> None:
    with pytest.raises(EnvFileNotFoundError):
        load_config(tmp_path / "does-not-exist.env", environ={})


def test_process_environment_wins_over_file(tmp_path: Path) -> None:
    env_file = write_env(
        tmp_path / "custom.env",
        f"{KAMIS_CERT_KEY}=from-file\n{KAMIS_CERT_ID}=from-file\n",
    )

    status = load_config(env_file, environ={KAMIS_CERT_KEY: "from-process"})

    creds = status.credentials()
    assert creds.cert_key == "from-process"
    assert creds.cert_id == "from-file"


def test_blank_process_variable_still_takes_precedence(tmp_path: Path) -> None:
    # Defined-but-blank in the process environment is not silently replaced by the file.
    env_file = write_env(tmp_path / "custom.env", f"{KAMIS_CERT_KEY}=from-file\n")

    status = load_config(env_file, environ={KAMIS_CERT_KEY: "  "})

    assert KAMIS_CERT_KEY in status.missing


@pytest.mark.parametrize("raw", ["", "   ", "\t", '""', "' '"])
def test_empty_or_whitespace_values_are_missing(tmp_path: Path, raw: str) -> None:
    env_file = write_env(
        tmp_path / "custom.env",
        f"{KAMIS_CERT_KEY}={raw}\n{KAMIS_CERT_ID}={FAKE_CERT_ID}\n",
    )

    status = load_config(env_file, environ={})

    assert status.missing == (KAMIS_CERT_KEY,)
    with pytest.raises(ValueError, match=KAMIS_CERT_KEY):
        status.credentials()


def test_surrounding_whitespace_is_stripped(tmp_path: Path) -> None:
    env_file = write_env(tmp_path / "custom.env", f'{KAMIS_CERT_KEY}=" {FAKE_CERT_KEY} "\n')

    status = load_config(env_file, environ={KAMIS_CERT_ID: f"  {FAKE_CERT_ID}\n"})

    creds = status.credentials()
    assert (creds.cert_key, creds.cert_id) == (FAKE_CERT_KEY, FAKE_CERT_ID)


def test_env_file_with_utf8_bom_is_read(tmp_path: Path) -> None:
    env_file = tmp_path / "bom.env"
    env_file.write_text(
        f"{KAMIS_CERT_KEY}={FAKE_CERT_KEY}\n{KAMIS_CERT_ID}={FAKE_CERT_ID}\n", encoding="utf-8-sig"
    )

    assert load_config(env_file, environ={}).ready


def test_dollar_values_are_not_interpolated(tmp_path: Path) -> None:
    env_file = write_env(
        tmp_path / "custom.env",
        f"{KAMIS_CERT_KEY}=ab${{HOME}}cd\n{KAMIS_CERT_ID}={FAKE_CERT_ID}\n",
    )

    status = load_config(env_file, environ={"HOME": "expanded"})

    assert status.credentials().cert_key == "ab${HOME}cd"


def test_load_config_does_not_mutate_process_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in REQUIRED_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    env_file = write_env(tmp_path / "custom.env", f"{KAMIS_CERT_KEY}={FAKE_CERT_KEY}\n")

    load_config(env_file)

    assert KAMIS_CERT_KEY not in os.environ


def test_repr_never_contains_credential_values(tmp_path: Path) -> None:
    env_file = write_env(
        tmp_path / "custom.env",
        f"{KAMIS_CERT_KEY}={FAKE_CERT_KEY}\n{KAMIS_CERT_ID}={FAKE_CERT_ID}\n",
    )

    status = load_config(env_file, environ={})
    rendered = repr(status) + str(status) + repr(status.credentials())

    assert FAKE_CERT_KEY not in rendered
    assert FAKE_CERT_ID not in rendered
