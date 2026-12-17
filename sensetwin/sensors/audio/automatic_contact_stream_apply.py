"""Bounded streaming automatic-contact apply telemetry entry point."""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path

_METRICS = ("window_count", "batch_count", "event_count",
            "friction_chunk_count", "captured_work_j", "allowance_work_j",
            "active_friction_samples", "push_onset_count",
            "motion_unknown_count")


@dataclass(frozen=True)
class ApplyManifest:
    """Linear metadata only; no arrays, events, or friction source lists."""
    path: str
    observation_path: str
    contacts_path: str
    telemetry_root: str
    input_hash: str
    policy_hash: str
    code_hash: str
    sample_rate: float
    n_samples: int
    channel_count: int
    window: dict
    event_count: int
    friction_chunk_count: int
    metrics: dict


class _EventWriter:
    def __init__(self, spool, record_factory):
        self.spool = spool
        self.record_factory = record_factory
        self.count = 0

    def write_event(self, event):
        payload = _plain(asdict(event))
        self.spool.append(self.record_factory(
            "event", "automatic_contact.event", seq=self.spool.record_count,
            fields=tuple(payload.items())))
        self.count += 1


class _FrictionWriter:
    def __init__(self, spool, record_factory):
        self.spool = spool
        self.record_factory = record_factory
        self.count = 0

    def write_chunk(self, chunk):
        payload = _plain(asdict(chunk))
        self.spool.append(self.record_factory(
            "event", "automatic_contact.friction_chunk",
            seq=self.spool.record_count, fields=tuple(payload.items())))
        self.count += 1


class _WindowedContactReader:
    """Adapt a lazy batch reader to the streaming transformer's window API."""

    def __init__(self, reader, *, core_s=1.0, pre_roll_s=0.0, tail_s=0.0,
                 substep_friction_block_size=1):
        from .automatic_contact_stream import ContactBatchReader, WindowReader

        self.path = reader.path
        self.cfg = reader.cfg
        self.manifest = reader.manifest
        self.core_s = float(core_s)
        self.pre_roll_s = float(pre_roll_s)
        self.tail_s = float(tail_s)
        self.substep_friction_block_size = substep_friction_block_size
        batches = ContactBatchReader(reader.iter_batches)
        self._windows = WindowReader(
            batches, core_s=self.core_s, pre_roll_s=self.pre_roll_s,
            tail_s=self.tail_s, max_batches=256)

    def iter_windows(self):
        return self._windows.iter_windows()


def run_streaming_apply(contact_reader, telemetry_root, *,
                          observation_reader, spool_factory,
                          record_factory,
                          substep_friction_block_size=1) -> ApplyManifest:
    """Apply bounded windows and persist only sequential telemetry records."""
    from .automatic_contact_apply import StreamingApplyTransformer

    contact_reader = windowed_contact_reader(
        contact_reader, observation_reader,
        substep_friction_block_size=substep_friction_block_size)
    root = Path(telemetry_root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("streaming apply telemetry directory must be empty")
    spool = spool_factory(root, chunk_size=128)
    events = _EventWriter(spool, record_factory)
    friction = _FrictionWriter(spool, record_factory)
    transformer = StreamingApplyTransformer(
        observation_reader, contact_reader, events, friction)
    metrics = dict.fromkeys(_METRICS, 0)
    _consume(transformer, metrics)
    spool.close()
    for name in _METRICS[4:]:
        metrics[name] = float(transformer.metrics.get(name, 0.0))
    metrics["event_count"] = events.count
    metrics["friction_chunk_count"] = friction.count
    observation_path = getattr(observation_reader, "path", "")
    return ApplyManifest(
        str(root / "manifest.jsonl"), str(observation_path),
        str(contact_reader.path), str(root),
        _file_hash(contact_reader.path),
        contact_reader.manifest["policy_hash"],
        contact_reader.manifest["code_hash"],
        float(getattr(observation_reader, "sample_rate", 0.0)),
        int(getattr(observation_reader, "n_samples", 0)),
        int(getattr(observation_reader, "channel_count", 0)),
        {"core_s": transformer.core_s,
         "pre_roll_s": transformer.pre_roll_s,
         "tail_s": transformer.tail_s},
        events.count, friction.count, metrics)


def windowed_contact_reader(reader, observation, *,
                            substep_friction_block_size=1):
    if hasattr(reader, "iter_windows") or not hasattr(reader, "iter_batches"):
        return reader
    return _WindowedContactReader(
        reader,
        core_s=getattr(reader, "core_s", getattr(observation, "core_s", 1.0)),
        pre_roll_s=getattr(
            reader, "pre_roll_s", getattr(observation, "pre_roll_s", 2.0)),
        tail_s=getattr(reader, "tail_s", getattr(observation, "tail_s", 4.0)),
        substep_friction_block_size=substep_friction_block_size)


def _plain(value):
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return _plain_dict(value)
    return _plain_sequence(value)


def _plain_sequence(value):
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    return value


def _plain_dict(value):
    return {str(key): _plain(item) for key, item in value.items()}


def _consume(transformer, metrics):
    for applied in transformer.iter_windows():
        metrics["window_count"] += 1
        metrics["batch_count"] += len(applied.window.batches)


def _file_hash(path):
    from .automatic_contact_provenance import file_sha256

    return file_sha256(path)
