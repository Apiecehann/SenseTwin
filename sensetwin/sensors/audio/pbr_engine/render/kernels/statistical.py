"""Shared-event identity and phase-free statistical track combination."""
from __future__ import annotations

import numpy as np

from .modes import statistical_power_sum


def component_key(event, fallback):
    """Stable coherence key; equal time or role never implies sharing."""
    shared = getattr(event, "shared_event_id", None)
    if shared is not None:
        return "shared", shared
    return "independent", fallback


def statistical_sum(tracks) -> np.ndarray:
    """Add independent track powers while retaining a deterministic sign."""
    return statistical_power_sum(tracks)
