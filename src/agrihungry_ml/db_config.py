"""Local MySQL target settings for the future ML writer (SCRUM-66 / SCRUM-40 draft).

This module only *reads and validates* connection settings. It never opens a socket, never
imports a database driver, never runs DDL or migrations, and never includes the password in
``repr`` output or status reports.

Scope (local development stage):

* Each developer points ML at the MySQL on **their own machine** (the BE repository's
  ``compose.yaml`` service). One machine's loopback address is not reachable from another
  machine, so a non-loopback host is reported as unsupported instead of being used.
* The schema is owned by BE Flyway. Table names, columns and the ML account's grants are
  not decided yet, so nothing here refers to a table.

Precedence and file handling match :mod:`agrihungry_ml.config`: the process environment
(even a blank value) wins over the dotenv file, blank values count as missing, and an
explicitly requested env file must exist.

Whitespace handling differs by kind of value:

* Host, port and database name are trimmed before validation (they are not secrets and
  surrounding whitespace is never meaningful there).
* ``ML_DB_USERNAME`` and ``ML_DB_PASSWORD`` are credentials and are kept **exactly as
  read**, including leading/trailing whitespace, so a valid password is never silently
  changed. A credential that is empty or whitespace-only counts as missing. Note that the
  dotenv parser itself drops trailing whitespace from *unquoted* file values; quote the
  value in the file (``ML_DB_PASSWORD=" secret "``) to keep it.
"""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

from agrihungry_ml.config import DEFAULT_ENV_FILE, EnvFileNotFoundError

ML_DB_HOST = "ML_DB_HOST"
ML_DB_PORT = "ML_DB_PORT"
ML_DB_NAME = "ML_DB_NAME"
ML_DB_USERNAME = "ML_DB_USERNAME"
ML_DB_PASSWORD = "ML_DB_PASSWORD"  # noqa: S105 - variable name, not a value

REQUIRED_DB_VARIABLES: tuple[str, ...] = (ML_DB_USERNAME, ML_DB_PASSWORD)
OPTIONAL_DB_DEFAULTS: Mapping[str, str] = {
    # Defaults mirror the BE repository's local compose.yaml (host port 3306, database
    # "agrihungry"). They are not secrets.
    ML_DB_HOST: "127.0.0.1",
    ML_DB_PORT: "3306",
    ML_DB_NAME: "agrihungry",
}
ALL_DB_VARIABLES: tuple[str, ...] = (*OPTIONAL_DB_DEFAULTS, *REQUIRED_DB_VARIABLES)
# Credentials are preserved byte-for-byte (never trimmed); see the module docstring.
CREDENTIAL_DB_VARIABLES: frozenset[str] = frozenset(REQUIRED_DB_VARIABLES)

_DB_NAME_RE = re.compile(r"[A-Za-z0-9_]{1,64}")


class DbConfigError(ValueError):
    """Raised for an invalid (not missing) setting. The message names the variable only."""

    def __init__(self, variable: str) -> None:
        super().__init__(f"Invalid value for {variable}")
        self.variable = variable


def is_loopback_host(host: str) -> bool:
    """True for ``localhost`` or a loopback IP literal (127.0.0.0/8, ::1)."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class DbTarget:
    """Validated connection target. Username and password are hidden from ``repr``."""

    host: str
    port: int
    database: str
    username: str = field(repr=False)
    password: str = field(repr=False)

    @property
    def loopback(self) -> bool:
        return is_loopback_host(self.host)


@dataclass(frozen=True)
class DbConfigStatus:
    """Outcome of loading DB settings. Holds variable names, never secret values."""

    env_file: Path
    env_file_found: bool
    present: tuple[str, ...]
    missing: tuple[str, ...]
    defaulted: tuple[str, ...]
    _values: Mapping[str, str] = field(repr=False, compare=False)

    @property
    def ready(self) -> bool:
        return not self.missing

    def target(self) -> DbTarget:
        """Return the validated target. Raises if required values are missing or invalid."""
        if self.missing:
            raise ValueError("Missing required variables: " + ", ".join(self.missing))
        host = self._values[ML_DB_HOST]
        if any(ch.isspace() for ch in host) or "/" in host:
            raise DbConfigError(ML_DB_HOST)
        port_text = self._values[ML_DB_PORT]
        if not port_text.isascii() or not port_text.isdigit():
            raise DbConfigError(ML_DB_PORT)
        port = int(port_text)
        if not 1 <= port <= 65535:
            raise DbConfigError(ML_DB_PORT)
        database = self._values[ML_DB_NAME]
        if not _DB_NAME_RE.fullmatch(database):
            raise DbConfigError(ML_DB_NAME)
        return DbTarget(
            host=host,
            port=port,
            database=database,
            username=self._values[ML_DB_USERNAME],
            password=self._values[ML_DB_PASSWORD],
        )


def load_db_config(
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> DbConfigStatus:
    """Load ML DB settings without connecting anywhere."""
    explicit = env_file is not None
    path = Path(env_file) if explicit else DEFAULT_ENV_FILE
    env = os.environ if environ is None else environ

    found = path.is_file()
    if explicit and not found:
        raise EnvFileNotFoundError(f"Env file not found: {path}")
    file_values = dotenv_values(path, interpolate=False, encoding="utf-8-sig") if found else {}

    values: dict[str, str] = {}
    present: list[str] = []
    missing: list[str] = []
    defaulted: list[str] = []
    for name in ALL_DB_VARIABLES:
        raw = env[name] if name in env else file_values.get(name)
        raw = raw or ""
        if not raw.strip():
            value = ""
        elif name in CREDENTIAL_DB_VARIABLES:
            value = raw
        else:
            value = raw.strip()
        if value:
            values[name] = value
            present.append(name)
        elif name in OPTIONAL_DB_DEFAULTS:
            values[name] = OPTIONAL_DB_DEFAULTS[name]
            defaulted.append(name)
        else:
            missing.append(name)

    return DbConfigStatus(
        env_file=path,
        env_file_found=found,
        present=tuple(present),
        missing=tuple(missing),
        defaulted=tuple(defaulted),
        _values=values,
    )
