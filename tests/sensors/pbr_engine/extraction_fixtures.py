"""Shared filesystem and array fixture writers for extraction tests."""
import hashlib
import json
from pathlib import Path

import numpy as np


def _write_npz(path: Path, **arrays) -> str:
    np.savez(path, **arrays)
    return str(path)


def _roots(tmp_path: Path) -> dict[str, Path]:
    return {"canonical": tmp_path, "contacts": tmp_path}


def _write_source_json(tmp_path: Path, name: str, doc: dict) -> str:
    p = tmp_path / name
    raw = json.dumps(doc).encode("utf-8")
    p.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()
