"""Optional host wall times for one Bench preview."""

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np


_samples: ContextVar[dict[str, list[int]] | None] = ContextVar(
    "capture_samples", default=None,
)


def _summary(values):
    milliseconds = np.asarray(values) / 1e6
    median, p95 = np.percentile(milliseconds, [50, 95])
    return {
        "count": len(values),
        "total_ms": float(milliseconds.sum()),
        "median_ms": float(median),
        "p95_ms": float(p95),
    }


@contextmanager
def capture_profile(output: Path):
    """Collect independent samples for each preview and restore on error."""
    if os.getenv("SENSETWIN_CAPTURE_PROFILE") != "1":
        yield
        return
    samples = defaultdict(list)
    token = _samples.set(samples)
    try:
        start = perf_counter_ns()
        yield
        elapsed = perf_counter_ns() - start
    finally:
        _samples.reset(token)
    profile = {
        "capture_ms": elapsed / 1e6,
        "stages": {k: _summary(v) for k, v in samples.items()},
    }
    (output / "capture_profile.json").write_text(
        json.dumps(profile, indent=2) + "\n", encoding="utf-8",
    )


@contextmanager
def _measure(values):
    start = perf_counter_ns()
    yield
    values.append(perf_counter_ns() - start)


def stage(name: str):
    """Skip clock reads and sample allocation outside profiled captures."""
    samples = _samples.get()
    if samples is None:
        return nullcontext()
    return _measure(samples[name])


def write_frame(writer, frame):
    with stage("ffmpeg_write"):
        writer.write(frame)
