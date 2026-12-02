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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sensetwin.runs.identity import RunInfo

__all__ = ["RunDir"]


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
