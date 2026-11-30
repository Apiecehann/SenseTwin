"""Official bubble-trajectory synthesis, with raw numerical output (docs/04-hardware §17)."""
from __future__ import annotations

from pathlib import Path
import subprocess
import time

import numpy as np


class FluidSoundAudio:
    """File-based CPU source renderer, not an online fluid solver."""

    def __init__(self, executable="assets/tools/fluid-sound/runFluidSound", *, sample_rate=48000, scheme=1):
        self.executable = Path(executable).resolve()
        if not self.executable.is_file():
            raise FileNotFoundError(f"{self.executable}; run tools/audio_assets.py --build first")
        if sample_rate <= 0 or int(sample_rate) != sample_rate or scheme not in (0, 1):
            raise ValueError("positive integer sample rate and scheme 0/1 required")
        self.sample_rate, self.scheme = int(sample_rate), int(scheme)

    def render(self, bubble_file, output_dir, *, timeout=180.):
        source = Path(bubble_file).resolve()
        if not source.is_file() or not source.read_text().strip():
            raise ValueError("bubble input must be a nonempty trajectory file")
        folder = Path(output_dir).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        command = [str(self.executable), str(source), str(self.sample_rate), str(self.scheme)]
        started = time.perf_counter()
        try:
            result = subprocess.run(command, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            (folder / "solver.log").write_bytes(exc.stdout or b"")
            raise TimeoutError(f"FluidSound exceeded {timeout} seconds") from exc
        elapsed = time.perf_counter() - started
        (folder / "solver.log").write_bytes(result.stdout)
        if result.returncode:
            raise RuntimeError(f"FluidSound exit {result.returncode}: {result.stdout.decode(errors='replace')[-1000:]}")
        data = np.loadtxt(folder / "output.txt", ndmin=1)
        if not np.isfinite(data).all() or not len(data):
            raise ValueError("FluidSound returned empty or non-finite audio")
        return data, {"wall_s": elapsed, "audio_s": len(data) / self.sample_rate,
                      "sample_rate_hz": self.sample_rate, "scheme": self.scheme, "command": command}
