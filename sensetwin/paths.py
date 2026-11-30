"""Canonical filesystem paths for the SenseTwin repository."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
ASSETS_DIR: Path = REPO_ROOT / "assets"
CONFIGS_DIR: Path = REPO_ROOT / "configs"
