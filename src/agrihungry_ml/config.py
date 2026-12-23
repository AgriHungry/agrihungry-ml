"""Local configuration loading for API credentials.

Values are read from an explicit dotenv file (default: ``.env.local`` in the current
working directory) and from the process environment. The process environment always
wins over the file. Nothing here performs network I/O, and credential values are never
included in ``repr`` output or status reports.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

DEFAULT_ENV_FILE = Path(".env.local")
KAMIS_CERT_KEY = "KAMIS_CERT_KEY"
KAMIS_CERT_ID = "KAMIS_CERT_ID"
REQUIRED_VARIABLES: tuple[str, ...] = (KAMIS_CERT_KEY, KAMIS_CERT_ID)


class EnvFileNotFoundError(FileNotFoundError):
    """Raised when an explicitly requested env file does not exist."""


@dataclass(frozen=True)
class KamisCredentials:
    """KAMIS authentication values. Values are hidden from ``repr``."""

    cert_key: str = field(repr=False)
    cert_id: str = field(repr=False)


@dataclass(frozen=True)
class ConfigStatus:
    """Outcome of loading configuration. Holds variable names, never values."""

    env_file: Path
    env_file_found: bool
    present: tuple[str, ...]
    missing: tuple[str, ...]
    _values: Mapping[str, str] = field(repr=False, compare=False)

    @property
    def ready(self) -> bool:
        return not self.missing

    def credentials(self) -> KamisCredentials:
        """Return credentials for later collector use. Raises if any are missing."""
        if self.missing:
            raise ValueError("Missing required variables: " + ", ".join(self.missing))
        return KamisCredentials(
            cert_key=self._values[KAMIS_CERT_KEY],
            cert_id=self._values[KAMIS_CERT_ID],
        )


def read_variables(
    names: tuple[str, ...],
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[Path, bool, dict[str, str]]:
    """``(env file, whether it exists, values)`` for ``names``; the rule of :func:`load_config`.

    ``values`` holds only the names that have a non-blank value, stripped.
    """
    explicit = env_file is not None
    path = Path(env_file) if explicit else DEFAULT_ENV_FILE
    env = os.environ if environ is None else environ

    found = path.is_file()
    if explicit and not found:
        raise EnvFileNotFoundError(f"Env file not found: {path}")

    # utf-8-sig tolerates a BOM (e.g. files written by PowerShell 5.1 Out-File);
    # interpolation is disabled so values containing "$" are taken literally.
    file_values = dotenv_values(path, interpolate=False, encoding="utf-8-sig") if found else {}

    values: dict[str, str] = {}
    for name in names:
        raw = env[name] if name in env else file_values.get(name)
        value = (raw or "").strip()
        if value:
            values[name] = value
    return path, found, values


def load_config(
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> ConfigStatus:
    """Load required KAMIS variables.

    ``env_file=None`` means the default ``.env.local`` relative to the current working
    directory; a missing default file is allowed (process environment may suffice).
    An explicitly given ``env_file`` must exist, otherwise ``EnvFileNotFoundError``.

    Precedence: a variable defined in the process environment (even if blank) wins over
    the file, matching python-dotenv's ``override=False`` semantics. Values that are
    empty or whitespace-only are treated as missing. The process environment is not
    modified.
    """
    path, found, values = read_variables(REQUIRED_VARIABLES, env_file, environ)
    return ConfigStatus(
        env_file=path,
        env_file_found=found,
        present=tuple(name for name in REQUIRED_VARIABLES if name in values),
        missing=tuple(name for name in REQUIRED_VARIABLES if name not in values),
        _values=values,
    )
