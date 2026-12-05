"""Read the installed PyTorch build tag without importing torch."""

from __future__ import annotations

import importlib.metadata as metadata
import re
from pathlib import Path


_VERSION_RE = re.compile(
    r"^__version__\s*=\s*['\"]([^'\"]+)['\"]",
    re.MULTILINE,
)


def torch_build_version(fallback: str) -> str:
    """Returns torch's local build tag, falling back to distribution metadata."""
    try:
        distribution = metadata.distribution("torch")
        path = Path(distribution.locate_file("torch/version.py"))
        text = path.read_text(encoding="utf-8")
    except (metadata.PackageNotFoundError, OSError):
        return fallback
    match = _VERSION_RE.search(text)
    return match.group(1) if match else fallback
