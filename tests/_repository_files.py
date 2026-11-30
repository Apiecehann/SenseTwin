"""Files owned by the repository, excluding environments and generated output before traversal."""

from __future__ import annotations

import os
from pathlib import Path

SKIP_DIRECTORIES = frozenset(
    {"thrid-party", "third-party", ".pytest_cache", ".git", "runs", "outputs", "models", "videos", "temp", "__pycache__", ".venv"}
)


def repository_files(root: Path, suffixes: tuple[str, ...] = (".md", ".py")) -> list[Path]:
    """Include owned files regardless of Git status, without walking mutable installation trees."""
    found: list[Path] = []
    for directory, children, names in os.walk(root):
        children[:] = [name for name in children if name not in SKIP_DIRECTORIES]
        base = Path(directory)
        found.extend(base / name for name in names if Path(name).suffix in suffixes)
    return sorted(found)
