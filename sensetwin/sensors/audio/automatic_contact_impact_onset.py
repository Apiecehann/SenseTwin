"""Bounded per-pair onset and one-capture motion-lookahead state."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ImpactPairState:
    """One canonical pair's consumed onset and pending motion capture."""

    pending: ImpactPending | None = None
    onset_row: object | None = None
    latch: str | None = None
    release_s: float | None = None
    absent_since: float | None = None
    last_release_s: float | None = None


@dataclass(frozen=True)
class ImpactPending:
    """The original onset row and its single retained motion capture."""

    sample_index: int
    motion: object
    row: object
    release_s: float
