"""RTX replay regression in a fresh process (``docs/11-recording`` §9).

The pytest worker never imports a renderer or initializes CUDA for this test.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow


def test_ovrtx_replay_tracks_joint_rows_without_physics(tmp_path: Path) -> None:
    """A/A/B/B/A must move the image only when transform invalidation is enabled."""
    missing = [name for name in ("ovrtx", "isaaclab_ov") if importlib.util.find_spec(name) is None]
    if missing:
        pytest.skip("optional RTX replay dependencies are missing: " + ", ".join(missing))
    root = Path(__file__).resolve().parents[2]
    child = Path(__file__).with_name("_ovrtx_replay_scene.py")
    out = tmp_path / "ovrtx-replay"
    out.mkdir()
    log = out / "stdout.txt"
    try:
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run(
                [sys.executable, "-u", str(child), "--out", str(out)],
                cwd=root,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=360,
                check=False,
            )
    except subprocess.TimeoutExpired:
        pytest.fail(f"isolated RTX replay exceeded 360 s; output: {log}\n{log.read_text()[-16000:]}")
    output = log.read_text(encoding="utf-8", errors="replace")
    if result.returncode == 77:
        pytest.skip(output.strip().splitlines()[-1])
    assert result.returncode == 0, f"isolated RTX replay failed; output: {log}\n{output[-16000:]}"
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["passed"], metrics
