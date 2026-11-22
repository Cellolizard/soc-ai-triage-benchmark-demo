"""Load provider settings from files or mounted named pipes."""

from __future__ import annotations

import io
import stat
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

from .domain import SchemaError


class ProviderEnvironmentError(SchemaError):
    """Report a mounted environment that could not be read completely."""


def load_provider_environment(path: Path, *, timeout_seconds: float = 60) -> None:
    """Load settings without overriding process values or waiting on a pipe indefinitely."""
    try:
        if path.exists() and stat.S_ISFIFO(path.stat().st_mode):
            content = _read_pipe(path, timeout_seconds)
            load_dotenv(stream=io.StringIO(content), override=False)
        else:
            load_dotenv(path, override=False)
    except (OSError, UnicodeError, subprocess.CalledProcessError):
        raise ProviderEnvironmentError(
            "Could not read provider settings from .env. Check the environment mount "
            "and access permissions. No provider request was made."
        ) from None


def _read_pipe(path: Path, timeout_seconds: float) -> str:
    # Keep the normal FIFO handshake while bounding both open and read operations.
    reader = (
        "from pathlib import Path; import sys; "
        "sys.stdout.buffer.write(Path(sys.argv[1]).read_bytes())"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", reader, str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout_seconds,
            check=True,
        )
    except subprocess.TimeoutExpired:
        raise ProviderEnvironmentError(
            f"Timed out after {timeout_seconds:g} seconds waiting for the mounted .env "
            "to finish. Unlock 1Password and approve access, then retry. "
            "No provider request was made."
        ) from None
    if not result.stdout:
        raise ProviderEnvironmentError(
            "The mounted .env returned no data. Close other readers and check the "
            "1Password environment destination before retrying. "
            "No provider request was made."
        )
    return result.stdout.decode("utf-8")
