"""Fixed-size incremental audio and modal-state metrics."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import sys

import numpy as np

from .statistical_friction_energy import describe_statistics


_ENERGY_METRICS = (
    "input_work_j", "radiated_energy_j", "loss_energy_j",
    "unradiated_energy_j", "friction_input_work_j",
    "friction_radiated_energy_j", "friction_loss_energy_j",
    "friction_unradiated_energy_j", "impact_input_work_j",
    "impact_radiated_energy_j", "impact_loss_energy_j",
    "impact_unradiated_energy_j", "statistical_captured_j",
    "statistical_expected_j", "statistical_radiated_j",
)

_IMPACT_LEDGER_FIELDS = (
    "modal_radiated_j", "modal_reserved_j", "direct_radiated_j",
    "event_energy_j", "impact_cap_j",
)
_IMPACT_RESERVATION_TOLERANCE = 64.0 * sys.float_info.epsilon


@dataclass
class MetricsReducer:
    """Aggregate scalar metrics without retaining sample or event arrays."""

    sample_count: int = 0
    channels: int = 0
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
    statistical_captured_j: float = 0.0
    statistical_radiated_j: float = 0.0
    statistical_expected_j: float = 0.0
    impact_direct: dict = field(default_factory=dict, repr=False)
    impact_owner_limit: int | None = field(default=None, repr=False)
    pre_clip_peak: float = 0.0
    clipped_samples: int = 0
    sample_energy: float = 0.0
    clipped_energy: float = 0.0
    impact_clusters: dict | None = field(default=None, repr=False)

    def add(self, audio, start_sample: int, state_checksum: str = "", *,
            active_friction: bool = False, energy: dict | None = None,
            delivery: np.ndarray | None = None) -> None:
        values = np.asarray(audio, dtype=np.float32)
        if values.ndim != 2 or start_sample != self.sample_count:
            raise ValueError("metrics windows must be consecutive channels")
        self.channels = values.shape[0]
        _require_finite(values)
        self._record_audio(values)
        self._hasher.update(values.tobytes())
        self.state["checksum"] = state_checksum
        if active_friction:
            self.add_activity(1, int(not self._previous_active), values)
        self._previous_active = active_friction
        self._record_energy(energy or {})
        self._record_delivery(delivery)

    def _record_delivery(self, values) -> None:
        if values is None or not values.size:
            return
        self.pre_clip_peak = max(
            self.pre_clip_peak, float(np.max(np.abs(values))))
        over = np.abs(values) > 1.0
        self.clipped_samples += int(np.count_nonzero(over))
        energy = values.astype(np.float64) ** 2
        self.sample_energy += float(np.sum(energy))
        self.clipped_energy += float(np.sum(energy[over]))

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
        for name in _ENERGY_METRICS:
            value = float(energy.get(name, 0.0))
            _require_energy(value, name)
            setattr(self, name, getattr(self, name) + value)
        self.energy_balance_residual_j = _residual(self)
        self.record_impact_direct(energy.get("impact_direct"))
        self.record_impact_clusters(energy.get("impact_clusters"))

    def configure_impact_owners(self, count: int | None) -> None:
        """Freeze the owner bound to the fixed scene's object count."""
        if count is None:
            return
        _require_owner_count(count)
        self._require_owner_limit_compatible(count)
        self.impact_owner_limit = count

    def _require_owner_limit_compatible(self, count: int) -> None:
        if self.impact_owner_limit not in (None, count):
            raise ValueError("fixed scene impact owner count changed")
        if len(self.impact_direct) > count:
            raise ValueError("impact ledger exceeds fixed scene owner count")

    def record_impact_direct(self, ledger: dict | None) -> None:
        """Aggregate bounded owner scalars without retaining event history."""
        if ledger is None:
            return
        rows = _impact_ledger_rows(ledger)
        self._require_owner_capacity(set(rows) | set(self.impact_direct))
        _accumulate_impact_rows(self.impact_direct, rows)

    def record_impact_clusters(self, clusters: dict | None) -> None:
        """Aggregate bounded collision-cluster cap evidence per window."""
        if clusters is not None:
            self.impact_clusters = _merge_clusters(self.impact_clusters,
                                                   clusters)

    def _require_owner_capacity(self, owners: set) -> None:
        if self.impact_owner_limit is None:
            return
        if len(owners) > self.impact_owner_limit:
            raise ValueError("impact ledger exceeds fixed scene owner count")

    @property
    def rms(self) -> float:
        return math.sqrt(_ratio(self.sum_squares, self.sample_count))

    @property
    def active_rms(self) -> float:
        return math.sqrt(_ratio(self.active_sum_squares, self.active_samples))

    def as_dict(self) -> dict:
        result = {"sample_count": self.sample_count, "peak": self.peak,
                "rms": self.rms, "pcm_sha256": self._hasher.hexdigest(),
                "peak_dbfs": _dbfs(self.peak), "rms_dbfs": _dbfs(self.rms),
                "active_friction_rms_dbfs": _dbfs(self.active_rms),
                "active_friction_peak_dbfs": _dbfs(self.active_peak),
                "friction_silence_ratio": _ratio(
                    self.active_silent, self.active_samples),
                "energy_balance_residual_j": self.energy_balance_residual_j,
                **{name: getattr(self, name) for name in _ENERGY_METRICS},
                "active_friction_window_count": self.active_count,
                "active_friction_contiguous_runs": self.active_runs,
                "physical_pre_clip_peak": self.pre_clip_peak,
                "pre_clip_peak": self.pre_clip_peak,
                "clipped_sample_count": self.clipped_samples,
                "clipped_sample_fraction": _ratio(
                    self.clipped_samples, self.sample_count * self.channels),
                "clipped_energy_fraction": _ratio(
                    self.clipped_energy, self.sample_energy),
                "state_checksum": self.state.get("checksum", "")}
        if self.impact_direct:
            result["impact_direct"] = {
                owner: dict(self.impact_direct[owner])
                for owner in sorted(self.impact_direct)}
        if self.impact_clusters is not None:
            result["impact_clusters"] = dict(self.impact_clusters)
        return describe_statistics(result)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def _merge_clusters(previous, current):
    if previous is None:
        return dict(current)
    merged = dict(previous)
    merged["prescribed_count"] = (previous.get("prescribed_count", 0)
                                  + current.get("prescribed_count", 0))
    for name in ("count", "allowance_j", "modal_work_j",
                 "direct_self_energy_j", "total_work_j"):
        merged[name] += current[name]
    merged["max_utilization"] = max(previous["max_utilization"],
                                    current["max_utilization"])
    merged["cap_ok"] = bool(previous["cap_ok"] and current["cap_ok"])
    return merged


def _impact_ledger_row(row) -> dict:
    if not isinstance(row, dict):
        raise ValueError("impact_direct rows must be mappings")
    values = {name: _impact_energy(row.get(name), name)
              for name in _IMPACT_LEDGER_FIELDS}
    modal, reserved = values["modal_radiated_j"], values["modal_reserved_j"]
    tolerance = _IMPACT_RESERVATION_TOLERANCE * max(modal, reserved)
    if reserved > modal + tolerance:
        raise ValueError("impact modal reservation exceeds modal radiation")
    return values


def _require_owner_count(count) -> None:
    if type(count) is not int or count < 0:
        raise ValueError("impact owner limit must be a nonnegative integer")


def _impact_ledger_rows(ledger) -> dict:
    if not isinstance(ledger, dict):
        raise ValueError("impact_direct must be an owner ledger")
    rows = {}
    for owner, row in ledger.items():
        _require_impact_owner(owner)
        rows[owner] = _impact_ledger_row(row)
    return rows


def _require_impact_owner(owner) -> None:
    if not isinstance(owner, str) or not owner:
        raise ValueError("impact_direct owners must be nonempty strings")


def _impact_energy(value, name: str) -> float:
    _require_impact_number(value, name)
    if not 0.0 <= value < math.inf:
        raise ValueError(f"invalid impact ledger field: {name}")
    return float(value)


def _require_impact_number(value, name: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"invalid impact ledger field: {name}")


def _accumulate_impact_rows(target: dict, rows: dict) -> None:
    for owner, row in rows.items():
        totals = target.setdefault(
            owner, dict.fromkeys(_IMPACT_LEDGER_FIELDS, 0.0))
        for name, value in row.items():
            totals[name] += value


def _dbfs(value: float) -> float:
    return 20.0 * math.log10(max(value, 1.0e-12))


def _residual(metrics) -> float:
    return (metrics.input_work_j - metrics.radiated_energy_j
            - metrics.loss_energy_j - metrics.unradiated_energy_j)


def _require_energy(value, name) -> None:
    signed = name.endswith(("input_work_j", "unradiated_energy_j"))
    if not math.isfinite(value) or (value < 0.0 and not signed):
        raise ValueError(
            f"energy components must be finite/nonnegative: {name}")


def _require_finite(values) -> None:
    if not np.isfinite(values).all():
        raise ValueError("metrics received non-finite audio")
