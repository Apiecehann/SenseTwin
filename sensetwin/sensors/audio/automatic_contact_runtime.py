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

    def __init__(self, cfg: AutomaticContactCfg, recorder):
        self.cfg = cfg
        self.recorder = recorder
        self.batches: tuple[object, ...] = ()
        self.resolved_registry: ContactIdentityRegistry | None = None
        self._registry_labels: tuple[
            tuple[str, ...], tuple[str, ...]] | None = None

    def capture(self, manager, time_s: float, duration_s: float):
        """Drain one control interval, ignoring repeated same-time reads."""
        if self.batches and self.batches[-1].time_s == time_s:
            return self.batches[-1]
        batch = self.recorder.read(manager, time_s, duration_s)
        batch = self._with_pair_summaries(batch, time_s)
        self._resolve(batch)
        self.batches = (*self.batches, batch)
        return batch

    def _with_pair_summaries(self, batch, time_s):
        drain = getattr(self.recorder, "read_acoustic_summary", None)
        if drain is None:
            return batch
        return _summary_batch(batch, drain(time_s))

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
        """Start a fresh capture history and reset the snapshot sequence."""
        self.batches = ()
        self.resolved_registry = None
        self._registry_labels = None
        self.recorder.reset()

    def save(self, path: Path) -> None:
        """Delegate persistence to WP4b's automatic-contact IO contract."""
        from .automatic_contact_io import save_automatic_contacts

        save_automatic_contacts(self.cfg, self.batches, path)

    def close(self) -> None:
        """Release recorder callbacks and device resources."""
        self.recorder.close()


def _summary_batch(batch, summary):
    if summary.overflowed:
        raise RuntimeError("acoustic pair summary capacity exceeded")
    if not is_dataclass(batch):
        raise TypeError("automatic capture needs a dataclass batch")
    return replace(batch, pair_summaries=_audio_summaries(summary.summaries))


def _audio_summaries(rows):
    from .automatic_contact_model import PairAcousticSummary

    fields = PairAcousticSummary.__dataclass_fields__
    names = tuple(name for name in fields if fields[name].init)
    return tuple(PairAcousticSummary(**{
        name: getattr(row, name, fields[name].default) for name in names
    }) for row in rows)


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
