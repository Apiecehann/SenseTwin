"""Inspect declared source revisions and acquire only missing source trees."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from sensetwin.sim.install.installer_process import OutputSink
from sensetwin.sim.install.pin_base import Pin
from sensetwin.sim.install.source_archive import RECEIPT, fetch_archive, receipt
from sensetwin.sim.install.source_pins import SOURCES, Source


@dataclass(frozen=True)
class SourcePlan:
    root: Path
    sources: tuple[Source, ...]
    missing: tuple[Source, ...] = ()
    blockers: tuple[str, ...] = ()

    def __str__(self) -> str:
        lines = ["[deps] Source dependencies:"]
        for source in self.sources:
            state = "download" if source in self.missing else "present"
            if any(source.path in b for b in self.blockers):
                state = "blocked"
            lines.append(f"  {source.name}: {source.revision} -> {source.path} ({state})")
            if source in self.missing:
                lines.append(f"    {source.url}\n    SHA-256: {source.sha256}")
        lines.extend(f"  BLOCKED: {message}" for message in self.blockers)
        return "\n".join(lines)


def plan_sources(
    pins: Sequence[Pin], *, root: Path | None = None, sources: Sequence[Source] = SOURCES,
) -> SourcePlan:
    """Read local provenance only: no network, directories, fetches or resets."""
    if root is None:
        from sensetwin.sim.install.pin_base import REPO_ROOT
        root = REPO_ROOT
    chosen = tuple(source for source in sources if any(
        pin.editable == source.path or pin.editable.startswith(source.path + "/") for pin in pins
    ))
    missing = []
    blockers = []
    for source in chosen:
        target = root / source.path
        if not target.resolve().is_relative_to(root.resolve()):
            blockers.append(f"{source.path}: resolves outside the project; it will not be modified.")
        elif not target.exists() or (target.is_dir() and not any(target.iterdir())):
            missing.append(source)
        elif (target / RECEIPT).is_file():
            try:
                matches = json.loads((target / RECEIPT).read_text(encoding="utf-8")) == receipt(source)
            except (OSError, ValueError):
                matches = False
            if not matches:
                blockers.append(f"{source.path}: source receipt does not match the declared revision/checksum.")
        elif (target / ".git").exists():
            if not shutil.which("git"):
                blockers.append(f"{source.path}: Git is required to inspect this existing checkout.")
                continue
            try:
                result = subprocess.run(
                    ["git", "--no-optional-locks", "-C", str(target), "rev-parse", "--verify", "HEAD"],
                    capture_output=True, text=True, timeout=15,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                blockers.append(f"{source.path}: cannot inspect checkout: {exc}")
                continue
            actual = result.stdout.strip()
            if result.returncode or actual != source.revision:
                blockers.append(f"{source.path}: HEAD is {actual or 'unavailable'}; expected {source.revision}. "
                                "Existing files are preserved; review this checkout before continuing.")
        else:
            blockers.append(f"{source.path}: existing files have no matching source receipt or Git revision. "
                            "Use the declared checkout, or move your existing tree before rerunning.")
    return SourcePlan(root, chosen, tuple(missing), tuple(blockers))


def acquire_sources(plan: SourcePlan, *, on_output: OutputSink, interactive: bool = False) -> None:
    """Download missing immutable archives; any error stops before uv."""
    if plan.blockers:
        raise RuntimeError("\n".join(plan.blockers))
    for source in plan.missing:
        fetch_archive(source, plan.root, on_output=on_output, interactive=interactive)


@contextmanager
def source_build_environment(plan: SourcePlan):
    """Supply cuRobo's recorded archive version to its setuptools-scm build only.

    GitHub archives have no Git tags. The pinned revision's version is recorded
    with that source; an existing Git checkout keeps deriving its own version.
    """
    key = "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO"
    previous = os.environ.get(key)
    archive = next((source for source in plan.sources if source.build_version
                    and (plan.root / source.path / RECEIPT).is_file()), None)
    try:
        if archive is not None:
            os.environ[key] = archive.build_version
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
