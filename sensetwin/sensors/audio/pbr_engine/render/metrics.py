"""Fixed-size incremental audio and modal-state metrics."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math

import numpy as np


_ENERGY_METRICS = (
    "input_work_j", "radiated_energy_j", "loss_energy_j",
    "unradiated_energy_j", "friction_input_work_j",
    "friction_radiated_energy_j", "friction_loss_energy_j",
    "friction_unradiated_energy_j", "impact_input_work_j",
    "impact_radiated_energy_j", "impact_loss_energy_j",
    "impact_unradiated_energy_j",
)


@dataclass
class MetricsReducer:
    """Aggregate scalar metrics without retaining sample or event arrays."""

    sample_count: int = 0
    peak: float = 0.0
    sum_squares: float = 0.0
    state: dict = field(default_factory=dict)
    _hasher: object = field(default_factory=hashlib.sha256, repr=False)
    active_count: int = 0
    active_runs: int = 0
    _previous_active: bool = False
    active_samples: int = 0
    active_sum_squares: float = 0.0
    active_peak: float = 0.0
    active_silent: int = 0
    input_work_j: float = 0.0
    energy_balance_residual_j: float = 0.0
    radiated_energy_j: float = 0.0
    loss_energy_j: float = 0.0
    unradiated_energy_j: float = 0.0
    friction_input_work_j: float = 0.0
    friction_radiated_energy_j: float = 0.0
    friction_loss_energy_j: float = 0.0
    friction_unradiated_energy_j: float = 0.0
    impact_input_work_j: float = 0.0
    impact_radiated_energy_j: float = 0.0
    impact_loss_energy_j: float = 0.0
    impact_unradiated_energy_j: float = 0.0

    def add(self, audio, start_sample: int, state_checksum: str = "", *,
            active_friction: bool = False, energy: dict | None = None) -> None:
        values = np.asarray(audio, dtype=np.float32)
        if values.ndim != 2 or start_sample != self.sample_count:
            raise ValueError("metrics windows must be consecutive channels")
        _require_finite(values)
        self._record_audio(values)
        self._hasher.update(values.tobytes())
        self.state["checksum"] = state_checksum
        if active_friction:
            self._record_active(values)
            self.add_activity(1, int(not self._previous_active))
        self._previous_active = active_friction
        self._record_energy(energy or {})

    def _record_audio(self, values) -> None:
        self.sample_count += values.shape[1]
        if values.size:
            self.peak = max(self.peak, float(np.max(np.abs(values))))
            self.sum_squares += float(np.sum(
                values.astype(np.float64) ** 2))

    def add_activity(self, windows: int, runs: int, audio=None) -> None:
        self.active_count += max(0, int(windows))
        self.active_runs += max(0, int(runs))
        if audio is not None:
            self._record_active(audio)

    def _record_active(self, values) -> None:
        self.active_samples += values.shape[1]
        self.active_silent += int(np.count_nonzero(
            np.all(values == 0.0, axis=0)))
        if values.size:
            self.active_peak = max(
                self.active_peak, float(np.max(np.abs(values))))
            self.active_sum_squares += float(np.sum(
                values.astype(np.float64) ** 2))

    def _record_energy(self, energy: dict) -> None:
        self.energy_balance_residual_j += float(
            energy.get("energy_balance_residual_j", 0.0))
        for name in _ENERGY_METRICS:
            setattr(self, name, getattr(self, name)
                    + float(energy.get(name, 0.0)))

    @property
    def rms(self) -> float:
        if not self.sample_count:
            return 0.0
        return math.sqrt(self.sum_squares / self.sample_count)

    @property
    def active_rms(self) -> float:
        if not self.active_samples:
            return 0.0
        return math.sqrt(self.active_sum_squares / self.active_samples)

    def as_dict(self) -> dict:
        return {"sample_count": self.sample_count, "peak": self.peak,
                "rms": self.rms, "pcm_sha256": self._hasher.hexdigest(),
                "peak_dbfs": _dbfs(self.peak), "rms_dbfs": _dbfs(self.rms),
                "active_friction_rms_dbfs": _dbfs(self.active_rms),
                "active_friction_peak_dbfs": _dbfs(self.active_peak),
                "friction_silence_ratio": (
                    self.active_silent / self.active_samples
                    if self.active_samples else 0.0),
                "energy_balance_residual_j": self.energy_balance_residual_j,
                **{name: getattr(self, name) for name in _ENERGY_METRICS},
                "active_friction_window_count": self.active_count,
                "active_friction_contiguous_runs": self.active_runs,
                "state_checksum": self.state.get("checksum", "")}


def _dbfs(value: float) -> float:
    return 20.0 * math.log10(max(value, 1.0e-12))


def _require_finite(values) -> None:
    if not np.isfinite(values).all():
        raise ValueError("metrics received non-finite audio")
