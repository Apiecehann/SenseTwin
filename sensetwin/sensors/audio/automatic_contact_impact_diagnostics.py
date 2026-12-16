"""Bounded diagnostics for motion-first automatic impact detection."""
from dataclasses import dataclass, field

DIAGNOSTIC_CAPACITY = 16


@dataclass(frozen=True)
class ImpactStreamDiagnostics:
    """Fixed-size diagnostics; counts remain bounded integers."""

    left_truncated_motion: int = 0
    motion_unknown_members: int = 0
    motion_gated: int = 0
    push_onsets: int = 0
    impacts: int = 0
    lookahead_used: int = 0
    rejection_counts: dict = field(default_factory=dict)
    recent: tuple = ()
