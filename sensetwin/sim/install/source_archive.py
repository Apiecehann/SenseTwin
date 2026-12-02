"""Download pinned GitHub archives with real byte progress and checked extraction."""

from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from sensetwin.sim.install.installer_process import OutputSink
from sensetwin.sim.install.source_pins import Source

RECEIPT = ".osl-source.json"


def receipt(source: Source) -> dict[str, str]:
    return {"repository": source.repository, "revision": source.revision, "sha256": source.sha256}


def fetch_archive(
    source: Source, root: Path, *, on_output: OutputSink, interactive: bool = False,
) -> None:
    """Publish a complete checked tree; download failures leave the destination alone."""
    target = root / source.path
    if not target.resolve().is_relative_to(root.resolve()):
        raise RuntimeError(f"{source.path}: destination resolves outside the project.")
    scratch = root / "temp" / "source-downloads"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=source.name + "-", dir=scratch) as work:
        work = Path(work)
        archive = work / "source.zip"
        digest = hashlib.sha256()
        size = 0
        started = last = time.monotonic()

        def progress(final: bool = False) -> None:
            nonlocal last
            now = time.monotonic()
            if not final and now - last < (0.2 if interactive else 5):
                return
            last = now
            elapsed = max(now - started, 0.001)
            fraction = min(size / max(source.size, 1), 1)
            filled = int(fraction * 24)
            bar = "=" * filled + " " * (24 - filled)
            line = (f"[deps] {source.name} [{bar}] {fraction:6.1%} "
                    f"{size / 1048576:.1f}/{source.size / 1048576:.1f} MiB "
                    f"{size / 1048576 / elapsed:.2f} MiB/s")
            on_output("stderr", ("\r" if interactive else "") + line + ("\n" if final or not interactive else ""))

        on_output("stderr", f"[deps] Downloading {source.name} at {source.revision}\n")
        try:
            request = urllib.request.Request(source.url, headers={"User-Agent": "Observation-Scaling-Law-installer"})
            with urllib.request.urlopen(request, timeout=30) as response, archive.open("wb") as output:
                while chunk := response.read1(64 * 1024):
                    output.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
                    progress()
        except (OSError, urllib.error.URLError, http.client.HTTPException) as exc:
            if interactive:
                on_output("stderr", "\n")
            raise RuntimeError(f"{source.name}: download failed: {exc}. "
                               f"Check access to {source.url} and rerun the installer.") from exc
        except KeyboardInterrupt:
            if interactive:
                on_output("stderr", "\n")
            raise
        progress(final=True)
        if digest.hexdigest() != source.sha256:
            raise RuntimeError(f"{source.name}: archive SHA-256 mismatch; no source was installed.")
        on_output("stderr", f"[deps] {source.name}: checksum verified; extracting source...\n")
        extracted = work / "tree"
        extracted.mkdir()
        expected_prefix = f"{source.repository.split('/')[-1]}-{source.revision}"
        try:
            with zipfile.ZipFile(archive) as zipped:
                for member in zipped.infolist():
                    parts = PurePosixPath(member.filename).parts
                    if not parts or parts[0] != expected_prefix or ".." in parts or "\\" in member.filename:
                        raise RuntimeError(f"{source.name}: unexpected archive path {member.filename!r}.")
                    relative = Path(*parts[1:])
                    output = extracted / relative
                    if not output.resolve().is_relative_to(extracted.resolve()):
                        raise RuntimeError(f"{source.name}: archive path escapes its destination.")
                    if member.is_dir():
                        output.mkdir(parents=True, exist_ok=True)
                    else:
                        output.parent.mkdir(parents=True, exist_ok=True)
                        with zipped.open(member) as src, output.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        mode = member.external_attr >> 16
                        if mode & 0o111:
                            output.chmod(output.stat().st_mode | 0o111)
        except zipfile.BadZipFile as exc:
            raise RuntimeError(f"{source.name}: invalid ZIP archive.") from exc
        (extracted / RECEIPT).write_text(json.dumps(receipt(source), indent=2) + "\n", encoding="utf-8")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if not target.is_dir() or any(target.iterdir()):
                raise RuntimeError(f"{source.path}: destination now contains files; nothing was overwritten.")
            target.rmdir()
        extracted.rename(target)
    on_output("stderr", f"[deps] {source.name}: source ready at {source.path}.\n")
