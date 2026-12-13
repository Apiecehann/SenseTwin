"""Explicit host conversion for recording the prepared audio view."""
from __future__ import annotations

from sensetwin.sim.audio.runtime import AudioStepRuntime

__all__ = ["audio_host_view"]


def audio_host_view(runtime: AudioStepRuntime):
    """Copy the prepared device view to NumPy at the recording boundary."""
    return runtime.view().detach().cpu().numpy()
