"""Module 05 — Logger: run directories, config snapshots and episode metrics.

The logger's job is to make a run *reproducible and comparable*: every run writes the exact configuration it ran
with, the code/assets it depended on, and one record per finished episode. It is deliberately filesystem-only —
no tracker, no network, no GPU. TensorBoard/Weights&Biases fan-out is a later tier and consumes the same records.

Design: ``docs/05-logger.md``. The two objects are:

* :class:`~logger.run.RunDir` — where a run's files live, created once, and what is written at start and end.
* :class:`~logger.metrics.MetricsRecorder` — the per-episode records and their aggregate.

Pure stdlib plus (for the config snapshot) whatever the caller hands in as a JSON-able dict.
"""

from __future__ import annotations

from sensetwin.sim.logger.metrics import EpisodeRecord, MetricsRecorder, MetricsSummary
from sensetwin.sim.logger.run import RunDir, RunInfo, code_revision

__all__ = [
    "EpisodeRecord",
    "MetricsRecorder",
    "MetricsSummary",
    "RunDir",
    "RunInfo",
    "code_revision",
]
