"""Constant-memory v6 manifest accumulation for sequential capture."""
from __future__ import annotations

from .automatic_contact_io_manifest import (
    cfg_values, consecutive, policy_values,
)
from .automatic_contact_io_schema import (
    ARRAY_KEYS, PAIR_IMPACT_RUN_UNITS, PAIR_SUMMARY_UNITS, SCHEMA_VERSION,
    UNITS, WIDTHS,
)


class ManifestAccumulator:
    """Retain only counters and endpoint state, never capture batches."""

    def __init__(self, cfg, source_observation_hash=None):
        self.cfg = cfg
        from .automatic_contact_provenance import (
            canonical_policy_hash, code_hash,
        )

        policy = policy_values(cfg.runtime_policy())
        policy_hash = canonical_policy_hash(policy)
        self.policy_hash = policy_hash
        self.code_hash = code_hash(policy_hash)
        self.source_observation_hash = source_observation_hash
        self.row_counts = dict.fromkeys(WIDTHS, 0)
        self.first = {}
        self.last = {}
        self.previous = None
        self.dropped = 0
        self.gap_count = 0
        self.count = 0

    def accept(self, batch):
        from .automatic_contact_io_manifest import batch_values, consecutive
        from .automatic_contact_io_manifest import samples

        self._check_order(batch)
        for name in WIDTHS:
            self.row_counts[name] += len(samples(batch, name))
        for name in ("sample_index", "capture_sequence"):
            value = getattr(batch, name)
            self.first.setdefault(name, value)
            self.last[name] = value
        self.dropped += int(batch.dropped_samples)
        self.previous = batch
        self.count += 1
        return batch_values(batch)

    def _check_order(self, batch):
        if self.previous is None:
            return
        if batch.sample_index <= self.previous.sample_index:
            raise ValueError("artifact samples are out of order")
        self._check_gap(batch)

    def _check_gap(self, batch):
        if not consecutive(self.previous, batch):
            self.gap_count += 1

    def header(self):
        return {
            "schema_version": SCHEMA_VERSION, "array_widths": WIDTHS,
            "policy_hash": self.policy_hash, "code_hash": self.code_hash,
            "source_observation_hash": self.source_observation_hash,
            "pair_summary_units": PAIR_SUMMARY_UNITS,
            "pair_impact_run_units": PAIR_IMPACT_RUN_UNITS,
            "array_keys": ARRAY_KEYS, "row_counts": self.row_counts,
            "solver": getattr(self.cfg, "solver", None),
            "backend": getattr(self.cfg, "backend", None),
            "units": UNITS,
            "time_semantics": {
                "batch_time": "control_end", "duration": "sampling_interval",
                "window": "half_open_sample_range"},
            "world_semantics": {"body_id_-1": "global_static",
                                "shape_id_-1": "unresolved_sentinel",
                                "world": "newton_world_index"},
            "cfg": cfg_values(self.cfg),
            "policy": policy_values(self.cfg.runtime_policy()),
            "first_sample_index": self.first.get("sample_index"),
            "last_sample_index": self.last.get("sample_index"),
            "first_capture_sequence": self.first.get("capture_sequence"),
            "last_capture_sequence": self.last.get("capture_sequence"),
            "missing": {"capture_gap_count": self.gap_count,
                        "dropped_samples": self.dropped},
        }
