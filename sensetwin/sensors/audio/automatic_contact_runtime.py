"""CPU capture history for the automatic-contact producer."""
from __future__ import annotations

from dataclasses import is_dataclass, replace
from typing import TYPE_CHECKING

from .automatic_contact_registry import ContactIdentityRegistry

if TYPE_CHECKING:
    from pathlib import Path

    from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg


class AutomaticContactRuntime:
    """Resolve authored labels at capture time and retain immutable batches."""

    def __init__(self, cfg: AutomaticContactCfg, recorder, *,
                 spool_factory=None, record_factory=None):
        self.cfg = cfg
        self.recorder = recorder
        self._batches: list[object] = []
        self._spool_factory = spool_factory
        self._spool = None
        self._spool_seq = 0
        self._last_batch = None
        self._record_factory = record_factory
        self._telemetry = None
        self.resolved_registry: ContactIdentityRegistry | None = None
        self._registry_labels: tuple[
            tuple[str, ...], tuple[str, ...]] | None = None

    @property
    def batches(self) -> tuple[object, ...]:
        """Return an immutable episode snapshot at an explicit boundary."""
        return tuple(self._batches)

    def capture(self, manager, time_s: float, duration_s: float):
        """Drain one control interval, ignoring repeated same-time reads."""
        if self._last_batch is not None:
            if self._last_batch.time_s == time_s:
                return self._last_batch
        batch = self.recorder.read(manager, time_s, duration_s)
        batch = self._with_pair_summaries(batch, time_s)
        self._resolve(batch)
        self._append(batch)
        self._diagnostic("automatic_contact.capture_duration_s", duration_s)
        return batch

    def _append(self, batch) -> None:
        if self._spool_factory is None:
            self._batches.append(batch)
            self._last_batch = batch
            return
        if self._spool is None:
            self._spool = self._spool_factory()
        record = self._record_factory(
            "automatic_contact.batch", _batch_payload(batch),
            seq=self._spool_seq)
        self._spool_seq += 1
        self._spool.append(record)
        self._last_batch = batch

    def set_telemetry(self, telemetry) -> None:
        """Inject runtime diagnostics without changing capture semantics."""
        self._telemetry = telemetry

    def _diagnostic(self, name, value) -> None:
        try:
            if self._telemetry is not None:
                self._telemetry.scalar(name, value)
        except Exception:
            return

    def _with_pair_summaries(self, batch, time_s):
        drain = getattr(self.recorder, "read_acoustic_summary", None)
        if drain is None:
            return batch
        summary = _summary_batch(batch, drain(time_s), self.cfg)
        return summary

    def _resolve(self, batch) -> None:
        labels = (batch.shape_labels, batch.body_labels)
        if labels == self._registry_labels:
            return
        shapes = _indices(batch.shape_labels, "shape")
        bodies = _indices(batch.body_labels, "body")
        from .automatic_contact_model import FrameTransform

        self.resolved_registry = ContactIdentityRegistry(
            shape_members=_mapped(self.cfg.shape_members, shapes),
            body_members=_mapped(self.cfg.body_members, bodies),
            external_shapes=frozenset(
                shapes[label] for label in self.cfg.external_shapes),
            ignored_shapes=frozenset(
                shapes[label] for label in self.cfg.ignored_shapes),
            external_radii_m={
                shapes[label]: radius
                for label, radius in self.cfg.external_radii_m.items()},
            body_to_member=_transforms(self.cfg.body_to_member),
        )
        self._registry_labels = labels

    def reset(self) -> None:
        """Release history and finalize any strict streamed artifact."""
        self._batches.clear()
        self._last_batch = None
        self._close_spool()
        self.resolved_registry = None
        self._registry_labels = None
        self.recorder.reset()

    def save(self, path: Path) -> None:
        """Finalize streaming evidence or write the NPZ snapshot."""
        try:
            if self._spool is not None:
                self._close_spool()
                return
            from .automatic_contact_io import save_automatic_contacts

            save_automatic_contacts(self.cfg, self.batches, path)
        finally:
            self._batches.clear()

    def close(self) -> None:
        """Release retained history, artifact and recorder resources."""
        self._batches.clear()
        self._last_batch = None
        try:
            self._close_spool()
        finally:
            self.recorder.close()

    def _close_spool(self) -> None:
        spool, self._spool = self._spool, None
        self._spool_seq = 0
        if spool is not None:
            spool.close()


def _batch_payload(batch) -> dict:
    from dataclasses import asdict

    return _json_value(asdict(batch))


def _json_value(value):
    import numpy as np

    if is_dataclass(value):
        return _batch_payload(value)
    return _json_nonrecord(value)


def _json_nonrecord(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return _json_sequence(value)


def _json_sequence(value):
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return _json_array(value)


def _json_array(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _summary_batch(batch, summary, cfg):
    _reject_incomplete(summary)
    _check_capacities(summary, cfg)
    if not is_dataclass(batch):
        raise TypeError("automatic capture needs a dataclass batch")
    return replace(
        batch, pair_summaries=_audio_summaries(summary.summaries),
        pair_impact_runs=_audio_impacts(
            summary.impact_runs, batch.sample_index))


def _reject_incomplete(summary):
    if (summary.overflowed or summary.dropped_impact_runs
            or summary.dropped_contact_rows):
        raise RuntimeError("acoustic pair acquisition capacity exceeded")


def _check_capacities(summary, cfg):
    if len(summary.summaries) > cfg.summary_capacity:
        raise RuntimeError("acoustic pair summary capacity exceeded")
    if len(summary.impact_runs) > cfg.impact_run_capacity:
        raise RuntimeError("acoustic impact run capacity exceeded")


def _audio_summaries(rows):
    from .automatic_contact_model import PairAcousticSummary

    names = PairAcousticSummary.__dataclass_fields__
    return tuple(PairAcousticSummary(**{
        name: getattr(row, name) for name in names}) for row in rows)


def _audio_impacts(rows, sample_index):
    from .automatic_contact_model import PairImpactRun

    return tuple(PairImpactRun(**{
        name: sample_index if name == "sample_index" else getattr(row, name)
        for name in PairImpactRun.__dataclass_fields__}) for row in rows)


def _transforms(records: dict[str, dict]) -> dict[str, object]:
    from .automatic_contact_model import FrameTransform

    return {
        member: FrameTransform(
            position_m=record.get("position_m", (0.0, 0.0, 0.0)),
            quaternion_world_xyzw=record.get(
                "quaternion_world_xyzw", (0.0, 0.0, 0.0, 1.0)),
        )
        for member, record in records.items()
    }


def _indices(labels: tuple[str, ...], kind: str) -> dict[str, int]:
    found: dict[str, int] = {}
    for index, label in enumerate(labels):
        if label in found:
            raise ValueError(f"duplicate {kind} label {label!r}")
        found[label] = index
    return found


def _mapped(declared: dict[str, str],
            indices: dict[str, int]) -> dict[int, str]:
    missing = sorted(set(declared) - set(indices))
    if missing:
        raise ValueError(f"configured labels absent from model: {missing}")
    return {indices[label]: member for label, member in declared.items()}
