"""Run identity and the code revision that produced it."""

from __future__ import annotations

import os
import platform
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sensetwin.paths import REPO_ROOT

__all__ = ["RunInfo", "code_revision"]


def code_revision(
    repo_root: str | os.PathLike[str] | None = None,
) -> str:
    """Returns a short identifier of the code the run is using."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    try:
        result = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--tags"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    revision = result.stdout.strip()
    if result.returncode == 0 and revision:
        return revision
    try:
        modified = max(path.stat().st_mtime for path in root.glob("*/*.py"))
        return f"mtime:{int(modified)}"
    except (OSError, ValueError):
        return "unknown"


@dataclass(slots=True)
class RunInfo:
    """Identity of one run."""

    task_id: str
    mode: str
    seed: int | None = None
    num_envs: int | None = None
    tag: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        """Returns the identity as a JSON-able dictionary."""
        return {
            "task_id": self.task_id,
            "mode": self.mode,
            "seed": self.seed,
            "num_envs": self.num_envs,
            "tag": self.tag,
            "code_revision": code_revision(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "host": socket.gethostname(),
            "started_at": datetime.now(timezone.utc).isoformat(),
            **self.extra,
        }
