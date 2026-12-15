"""Structured runtime telemetry, bounded diagnostics, and chunk artifacts."""
from __future__ import annotations

from sensetwin.runtime.telemetry.core import RuntimeTelemetry
from sensetwin.runtime.telemetry.protocols import DiagnosticSink, Telemetry
from sensetwin.runtime.telemetry.records import Record
from sensetwin.runtime.telemetry.ring import BoundedRing
from sensetwin.runtime.telemetry.spool import (
    ArtifactIncompleteError,
    ChunkSpool,
)
from sensetwin.runtime.telemetry.framed import (
    BinaryChunkSpool, iter_spool_records,
)

__all__ = [
    "ArtifactIncompleteError",
    "BoundedRing",
    "BinaryChunkSpool",
    "ChunkSpool",
    "DiagnosticSink",
    "Record",
    "RuntimeTelemetry",
    "Telemetry",
    "iter_spool_records",
]
