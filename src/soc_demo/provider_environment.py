"""Load provider settings from files or mounted named pipes."""

from __future__ import annotations

import io
import os
import stat
import time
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
    except (OSError, UnicodeError):
        raise ProviderEnvironmentError(
            "Could not read provider settings from .env. Check the environment mount "
            "and access permissions. No provider request was made."
        ) from None


def _read_pipe(path: Path, timeout_seconds: float) -> str:
    deadline = time.monotonic() + timeout_seconds
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    chunks = []
    try:
        while time.monotonic() < deadline:
            try:
                chunk = os.read(descriptor, 65536)
            except BlockingIOError:
                chunk = None
            if chunk:
                chunks.append(chunk)
                continue
            if chunk == b"" and chunks:
                return b"".join(chunks).decode("utf-8")
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))
    finally:
        os.close(descriptor)
    raise ProviderEnvironmentError(
        f"Timed out after {timeout_seconds:g} seconds waiting for the mounted .env "
        "to finish. Unlock 1Password and approve access, then retry. "
        "No provider request was made."
    )
