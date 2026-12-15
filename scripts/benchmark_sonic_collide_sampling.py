"""Process CPU/GPU sampling for the Sonic Collide benchmark worker."""
from __future__ import annotations

import shutil
import subprocess
import threading
import time

MAX_SAMPLES = 4096


def gpu_sample():
    """Return the first NVIDIA GPU's utilization and memory when available."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    try:
        output = subprocess.run(
            [executable, "--query-gpu=utilization.gpu,memory.used,"
             "memory.total,name", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=2,
        ).stdout.splitlines()[0]
        utilization, memory, total, name = output.split(",", 3)
        return {"gpu_available": True,
                "utilization_percent": float(utilization),
                "memory_used_mib": float(memory),
                "memory_total_mib": float(total), "name": name.strip()}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class Sampler:
    """Sample one worker process until the caller stops this thread."""

    def __init__(self, process, interval):
        self.process = process
        self.interval = interval
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        try:
            import psutil
            self.cpu = psutil.Process(self.process.pid)
        except ImportError:
            self.cpu = None
        self.started = time.perf_counter()
        self.thread.start()

    def _cpu_memory_sample(self):
        try:
            return self.cpu.cpu_percent(), self.cpu.memory_info().rss
        except Exception:
            return None, None

    def _run_once(self):
        sample = {"elapsed_s": time.perf_counter() - self.started}
        if self.cpu is not None:
            cpu, memory = self._cpu_memory_sample()
            sample.update(cpu_percent=cpu, memory_rss_bytes=memory)
        sample.update(gpu_sample() or {"gpu_available": False})
        self.samples.append(sample)

    def _run(self):
        while not self.stop.is_set():
            if len(self.samples) < MAX_SAMPLES:
                self._run_once()
            self.stop.wait(self.interval)

    def stop_sampling(self):
        self.stop.set()
        self.thread.join(timeout=5)
        return self.samples
