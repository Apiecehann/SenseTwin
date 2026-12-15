"""Canonical scientific artifact provenance owned by the audio producer."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from functools import lru_cache
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import subprocess


def file_sha256(path) -> str:
    """Hash a file in fixed-size sequential blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_policy_hash(policy) -> str:
    """Hash canonical JSON policy data without runtime-only objects."""
    return _json_hash(_plain(policy))


def code_hash(policy_hash: str) -> str:
    """Bind package, contact schema and policy to the source revision."""
    from .automatic_contact_io_schema import SCHEMA_VERSION

    return _json_hash({
        "package_version": _package_version(),
        "contact_schema_version": SCHEMA_VERSION,
        "policy_hash": policy_hash,
        "git_commit": _git_commit(),
    })


def _plain(value):
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    return _plain_sequence(value)


def _plain_sequence(value):
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    return value


def _json_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _package_version():
    try:
        return version("sensetwin")
    except PackageNotFoundError:
        return "source"


@lru_cache(maxsize=1)
def _git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            check=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()
