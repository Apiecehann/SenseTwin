"""Canonical scientific artifact provenance owned by the audio producer."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from functools import lru_cache
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
STAGE_PATTERNS = {
    "capture": ("sensetwin/sensors/audio/automatic_contact*.py",
                "sensetwin/envs/audio_motion/*.py",
                "sensetwin/envs/automatic_contact_cfg.py"),
    "apply": ("sensetwin/sensors/audio/automatic_contact_apply*.py",
              "sensetwin/sensors/audio/automatic_contact_stream*.py",
              "sensetwin/sensors/audio/pbr_engine/core/friction_stream.py"),
    "render": ("sensetwin/learning/visualization/render_driver.py",
               "sensetwin/learning/visualization/render_validation.py",
               "sensetwin/learning/visualization/render_driver_metrics.py",
               "sensetwin/sensors/audio/pbr_engine/render/**/*.py"),
    "acceptance": ("scripts/benchmark_sonic_collide*.py",),
}


def source_identity(stage: str) -> dict:
    """Hash one stage's sources plus the complete working-tree identity."""
    if stage not in STAGE_PATTERNS:
        raise ValueError(f"unknown provenance stage: {stage}")
    files = {}
    for pattern in STAGE_PATTERNS[stage]:
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file() and "__pycache__" not in path.parts:
                files[path.relative_to(ROOT).as_posix()] = file_sha256(path)
    if stage in ("render", "acceptance"):
        native = ROOT / "build/native/Release/pbr_principled.dll"
        if native.is_file():
            files["build/native/Release/pbr_principled.dll"] = file_sha256(
                native)
    dirty, dirty_hash = _working_tree_identity()
    identity = {"stage": stage, "files": files, "dirty": dirty,
                "working_tree_hash": dirty_hash}
    return {**identity, "sha256": _json_hash(identity)}


def _working_tree_identity():
    status = _git(["status", "--porcelain=v1", "-z",
                   "--untracked-files=normal"])
    diff = _git(["diff", "--binary", "HEAD", "--"])
    staged = _git(["diff", "--cached", "--binary", "HEAD", "--"])
    identity = {"status": status, "diff": diff, "staged": staged}
    return bool(status), _json_hash(identity)


def _git(arguments):
    try:
        result = subprocess.run(
            ["git", *arguments], cwd=ROOT, capture_output=True, text=True,
            errors="replace", check=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout


def file_sha256(path) -> str:
    """Hash a file in fixed-size sequential blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_policy_hash(policy) -> str:
    """Hash canonical JSON policy data without runtime-only objects."""
    return _json_hash(_plain(policy))


def code_hash(policy_hash: str) -> str:
    """Bind package, contact schema and policy to the source revision."""
    from .automatic_contact_io_schema import SCHEMA_VERSION

    return _json_hash({
        "package_version": _package_version(),
        "contact_schema_version": SCHEMA_VERSION,
        "policy_hash": policy_hash,
        "git_commit": _git_commit(),
        "capture_source": source_identity("capture")["sha256"],
    })


def _plain(value):
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    return _plain_sequence(value)


def _plain_sequence(value):
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    return value


def _json_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _package_version():
    try:
        return version("sensetwin")
    except PackageNotFoundError:
        return "source"


@lru_cache(maxsize=1)
def _git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            check=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()
