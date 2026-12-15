"""Telemetry-backed sinks for bounded automatic-contact render windows."""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path

@contextmanager
def render_sinks(manifest, value, *, spool_factory, record_factory):
    if not value(manifest, "path"):
        yield (None, None)
        return
    root = Path(value(manifest, "telemetry_root")) / "render"
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("render telemetry directory must be empty")
    with closing(spool_factory(root, chunk_size=128)) as spool:
        yield (_TelemetrySink(spool, record_factory,
                              "automatic_contact.event"),
               _TelemetrySink(spool, record_factory,
                              "automatic_contact.friction_chunk"))


class _TelemetrySink:
    def __init__(self, spool, record_factory, record_type) -> None:
        self.spool = spool
        self.record_factory = record_factory
        self.record_type = record_type

    def __getattr__(self, name):
        if name not in ("write_event", "write_chunk"):
            raise AttributeError(name)
        return self._write

    def _write(self, value) -> None:
        self.spool.append(self.record_factory(
            "event", self.record_type, seq=self.spool.record_count,
            fields=tuple(asdict(value).items())))
