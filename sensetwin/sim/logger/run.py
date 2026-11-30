"""Run directories and the artefacts a run leaves behind.

A run directory is created once, at the start, under ``<root>/<task_id>/<timestamp>_<tag>/`` and contains:

=========================================  ==========================================================
``run.json``                               identity: task id, mode, seed, host, code revision, start/end
``config.json``                            the resolved configuration, as a JSON-able snapshot
``spec.json``                              the task spec manifest and hash (see Module 02)
``assets.json``                            which asset sets the run needed, and their verified status
``metrics.jsonl``                          one JSON object per finished episode
``summary.json``                           the aggregate written at the end
``stdout.log``                             (optional) a copy of the process output
=========================================  ==========================================================

Nothing here reaches into the simulator: the caller passes plain dictionaries, which keeps the logger testable
without a GPU and keeps the framework's dependency rule intact.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = ["RunDir", "RunInfo", "code_revision"]

from sensetwin.paths import REPO_ROOT as _REPO_ROOT


def code_revision(repo_root: str | os.PathLike[str] | None = None) -> str:
    """Returns a short identifier of the code the run is using.

    Tries ``git describe --always --dirty`` first (so a dirty tree is visible in the record), and falls back to the
    package directory's modification time when git is unavailable.

    Args:
        repo_root: Repository root; defaults to the directory containing this package's parent.

    Returns:
        A short revision string, or ``"unknown"``.
    """
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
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
        return f"mtime:{int(max(p.stat().st_mtime for p in root.glob('*/*.py')))}"
    except (OSError, ValueError):
        return "unknown"


@dataclass(slots=True)
class RunInfo:
    """Identity of a run.

    Attributes:
        task_id: Gym task id, e.g. ``OSL-MoveCup-Franka-Warp-v0``.
        mode: What the run does — ``"smoke"``, ``"eval"``, ``"collect"`` or ``"train"``.
        seed: Environment seed.
        num_envs: Number of vectorised environments.
        tag: Optional user label appended to the directory name.
        extra: Anything else worth recording verbatim.
    """

    task_id: str
    mode: str
    seed: int | None = None
    num_envs: int | None = None
    tag: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        """Returns the identity as a JSON-able dictionary.

        Returns:
            The identity dictionary.
        """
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


class RunDir:
    """A run's directory and the writers for its artefacts.

    The class is a thin, explicit file writer: every method takes plain data and writes exactly one file, so a
    partially written run is still readable.
    """

    def __init__(self, root: str | os.PathLike[str], info: RunInfo) -> None:
        """Creates the run directory.

        Args:
            root: Parent directory for runs; the run directory is created inside ``root/<task_id>/``.
            info: Run identity, recorded in ``run.json``.
        """
        self.info = info
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        suffix = f"_{info.tag}" if info.tag else ""
        self.path = Path(root) / info.task_id / f"{stamp}{suffix}"
        self.path.mkdir(parents=True, exist_ok=True)
        self._metrics_path = self.path / "metrics.jsonl"
        self._metrics_file = self._metrics_path.open("w", encoding="utf-8")
        self.write_json("run.json", info.to_json_dict())

    # ------------------------------------------------------------------ writers

    def write_json(self, name: str, payload: Any) -> Path:
        """Writes one JSON document.

        Args:
            name: File name inside the run directory.
            payload: JSON-able payload.

        Returns:
            The path written.
        """
        path = self.path / name
        path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        return path

    def append_metrics(self, record: dict[str, Any]) -> None:
        """Appends one episode record to ``metrics.jsonl`` and flushes it.

        Flushing per record keeps a crashed run's data usable, which matters for long training runs.

        Args:
            record: JSON-able episode record.
        """
        self._metrics_file.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        self._metrics_file.flush()

    def close(self, summary: Any | None = None) -> None:
        """Writes the optional summary and closes the metrics file.

        Args:
            summary: JSON-able summary payload, written to ``summary.json``.
        """
        if summary is not None:
            self.write_json("summary.json", summary)
        if not self._metrics_file.closed:
            self._metrics_file.close()
        run_path = self.path / "run.json"
        payload = json.loads(run_path.read_text(encoding="utf-8"))
        payload["finished_at"] = datetime.now(timezone.utc).isoformat()
        run_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")

    def __enter__(self) -> "RunDir":
        """Enters the context manager.

        Returns:
            This run directory.
        """
        return self

    def __exit__(self, *exc_info: Any) -> None:
        """Closes the run directory, writing a summary only on a clean exit.

        Args:
            *exc_info: Exception information, ignored.
        """
        self.close()

    def __repr__(self) -> str:
        """Returns a debug representation.

        Returns:
            The representation.
        """
        return f"RunDir({self.path})"
