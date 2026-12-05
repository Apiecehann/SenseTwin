"""A real scene build recorded through Warp's own capture window.

The static half of the invariant lives in ``test_capture_body.py``: the
captured step is Warp-only by shape. This is the dynamic half — it builds one
scene, records it through the manager's *own* window (Warp's blocking device
stream, thread-local, no torch routing), and expects the run to finish. If a
torch call ever lands inside the step, that window refuses it with
``cudaErrorStreamCaptureImplicit`` (906) instead of silently losing the call,
which is exactly why it is the audit: any appearance of torch in the captured
region turns this test red.

It needs a GPU, the pinned stack and a scene, so it only runs on request::

    SENSETWIN_CAPTURE_AUDIT=1 pytest tests/sim/test_capture_audit.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TASK = "SenseTwin-CubePlate-v0"

_AUDIT_SCRIPT = """
import sys

import warp as wp

wp.init()

import sensetwin.sim.backends.newton_capture as newton_capture


def upstream_window(target):
    with wp.ScopedCapture() as capture:
        target()
    return capture.graph


newton_capture._capture = upstream_window

from scripts.collect import main

raise SystemExit(
    main(
        [
            "--task", {task!r},
            "--num-envs", "1",
            "--episodes", "1",
            "--max-steps", "3",
            "--renderer", "ovrtx",
            "--no-tactile",
            "--no-audio",
            "--out", {out!r},
        ]
    )
)
"""


@pytest.mark.skipif(
    os.environ.get("SENSETWIN_CAPTURE_AUDIT") != "1",
    reason="a real scene build; set SENSETWIN_CAPTURE_AUDIT=1 to run it",
)
def test_upstream_window_captures_a_real_scene_build(tmp_path: Path) -> None:
    out = tmp_path / "capture_audit"
    script = textwrap.dedent(_AUDIT_SCRIPT).format(task=TASK, out=str(out))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=1800,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-4000:]
    assert "CUDA graph took" in output, "the run never opened the capture window"
    assert list((out / "dataset").glob("*.h5")), output[-4000:]
