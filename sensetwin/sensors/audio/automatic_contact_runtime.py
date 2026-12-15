"""CPU capture history for the automatic-contact producer."""
from __future__ import annotations

from dataclasses import is_dataclass, replace
from typing import TYPE_CHECKING

from .automatic_contact_registry import ContactIdentityRegistry

if TYPE_CHECKING:
    from pathlib import Path

    from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg


class AutomaticContactRuntime:
    """Resolve labels and stream capture; non-spool mode retains one batch."""

    def __init__(self, cfg: AutomaticContactCfg, recorder, *,
                 spool_factory=None, record_factory=None, record_reader=None):
        self.cfg = cfg
        self.recorder = recorder
        self._snapshot = None
        self._spool_factory = spool_factory
        self._spool = None
        self._spool_seq = 0
        self._last_batch = None
        self._motion_poses = None
        self._pose_history = []
        self._source_observation_path = None
        self._record_factory = (
            _neutral_record if record_factory is None else record_factory)
        self._record_reader = record_reader
        self._telemetry = None
        self.resolved_registry: ContactIdentityRegistry | None = None
        self._registry_labels: tuple[
            tuple[str, ...], tuple[str, ...]] | None = None

    @property
    def batches(self) -> tuple[object, ...]:
        """Return at most the latest batch, never episode history."""
        return () if self._snapshot is None else (self._snapshot,)

    def capture(self, manager, time_s: float, duration_s: float):
        """Drain one control interval, ignoring repeated same-time reads."""
        if self._last_batch is not None:
            if self._last_batch.time_s == time_s:
                return self._last_batch
        batch = self.recorder.read(manager, time_s, duration_s)
        batch = self._with_pair_summaries(batch, time_s)
        self._resolve(batch)
        batch = self._with_motion(manager, batch, time_s)
        self._append(batch)
        self._diagnostic("automatic_contact.capture_duration_s", duration_s)
        return batch

    def _append(self, batch) -> None:
        if self._spool_factory is None:
            self._snapshot = batch
            self._last_batch = batch
            return
        self._append_spooled(batch)

    def _append_spooled(self, batch) -> None:
        from .automatic_contact_runtime_records import record_batch_payload

        if self._spool is None:
            self._spool = self._spool_factory()
        record = self._record_factory(
            "automatic_contact.batch", record_batch_payload(batch),
            seq=self._spool_seq)
        self._spool_seq += 1
        self._spool.append(record)
        self._last_batch = batch

    def set_telemetry(self, telemetry) -> None:
        """Inject runtime diagnostics without changing capture semantics."""
        self._telemetry = telemetry

    def attach_spool_factory(self, factory, *, record_reader,
                             record_factory) -> None:
        """Install production durable storage before the first capture."""
        if self._spool is not None or self._snapshot is not None:
            raise RuntimeError("cannot replace active automatic-contact spool")
        self._spool_factory = factory
        self._record_reader = record_reader
        self._record_factory = record_factory

    def set_source_observation_path(self, path) -> None:
        """Bind the source observation artifact hash before finalization."""
        from pathlib import Path

        self._source_observation_path = Path(path)

    def _with_motion(self, manager, batch, time_s):
        if not is_dataclass(batch) or not hasattr(batch, "event_body_poses"):
            return batch
        from .automatic_contact_runtime_motion import member_states
        states = member_states(
            manager, self.cfg, batch, _transforms(self.cfg.body_to_member))
        record = self._motion_record(batch, states, time_s)
        self._motion_poses = states
        return replace(batch, member_motion=record)

    def _motion_record(self, batch, states, time_s):
        from .automatic_contact_motion import (
            build_motion_record, build_state_motion_record,
        )
        from .automatic_contact_runtime_motion import (
            member_pose_states, merge_state_pose_motion,
        )

        record = build_state_motion_record(states, self._motion_poses, time_s)
        poses = member_pose_states(batch, self.cfg)
        if poses is None:
            return record
        previous, older = self._pose_inputs()
        posed = build_motion_record(
            poses, previous, batch.duration_s, time_s=time_s, older=older,
            source="simulator_pose")
        self._pose_history = [*self._pose_history, poses][-2:]
        return merge_state_pose_motion(record, posed)

    def _pose_inputs(self):
        previous = self._pose_history[-1] if self._pose_history else None
        older = self._pose_history[0] if len(self._pose_history) > 1 else None
        return previous, older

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
        self._snapshot = None
        self._motion_poses = None
        self._pose_history = []
        self._last_batch = None
        self._close_spool()
        self.resolved_registry = None
        self._registry_labels = None
        self.recorder.reset()

    def save(self, path: Path) -> None:
        """Finalize streaming evidence or write the NPZ snapshot."""
        try:
            if self._spool is not None:
                self._save_spooled(path)
                return
            from .automatic_contact_io import save_automatic_contacts

            save_automatic_contacts(self.cfg, self.batches, path)
        finally:
            self._snapshot = None

    def _save_spooled(self, path) -> None:
        from .automatic_contact_io import save_v5
        from .automatic_contact_runtime_records import spool_batches
        from .automatic_contact_provenance import file_sha256

        if self._record_reader is None:
            raise ValueError("streaming capture requires a reader")
        root = self._spool.root
        self._close_spool()
        source = self._source_observation_path
        digest = file_sha256(source) if source is not None else None
        save_v5(self.cfg, lambda: spool_batches(
            root, self._record_reader), path, source_observation_hash=digest)

    def close(self) -> None:
        """Release retained history, artifact and recorder resources."""
        self._snapshot = None
        self._last_batch = None
        self._pose_history = []
        try:
            self._close_spool()
        finally:
            self.recorder.close()

    def _close_spool(self) -> None:
        spool, self._spool = self._spool, None
        self._spool_seq = 0
        if spool is not None:
            spool.close()


def _neutral_record(name, fields, *, seq):
    from sensetwin.runtime.telemetry.records import event_record, with_seq

    return with_seq(event_record(name, fields), seq)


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
