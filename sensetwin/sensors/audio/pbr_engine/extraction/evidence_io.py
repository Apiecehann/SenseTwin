"""Tolerant reading of evidence documents and the caches built from them."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable


def _read_bytes(path) -> bytes | None:
    """File content, a missing or unreadable path counting as absent."""
    try:
        return Path(path).read_bytes()
    except Exception:
        # Untrusted evidence: an unreadable file is an absence, not an error.
        return None


def _json_bytes(raw: bytes | None) -> Any | None:
    """One parsed document from bytes already read, malformed content absent."""
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return None


def _json_document(path) -> Any | None:
    """One parsed document; an unreadable or malformed file counts as absent."""
    return _json_bytes(_read_bytes(path))


def _json_records(paths) -> list[tuple[Path, Any]]:
    """Every readable document among `paths`, with the file it came from."""
    records = []
    for path in paths:
        document = _json_document(path)
        if document is not None:
            records.append((Path(path), document))
    return records


def _hex_digest(raw: bytes | None) -> str | None:
    """SHA-256 hex digest of a payload, absent when the payload is."""
    return None if raw is None else hashlib.sha256(raw).hexdigest()


def _hash_differs(raw: bytes | None, expected: str) -> bool:
    """True when a digest is declared and the payload does not match it."""
    if not expected:
        return False
    return raw is None or hashlib.sha256(raw).hexdigest() != expected


def _folder_documents(root) -> list[Path]:
    """The JSON files of an evidence folder, empty when the folder is absent."""
    if root is None:
        return []
    return list(Path(root).glob("*.json")) if Path(root).is_dir() else []


def _cached(cache: dict, key: str, build: Callable[[], dict]) -> dict:
    """The indexed map held under `key`, built once per key."""
    if key not in cache:
        cache[key] = build()
    return cache[key]
