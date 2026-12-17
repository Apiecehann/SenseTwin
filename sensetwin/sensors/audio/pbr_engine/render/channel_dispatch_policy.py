"""CUDA gate and explicit serial policy for automatic channel dispatch."""
from __future__ import annotations


def _cuda_available():
    try:
        import torch
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "automatic channel dispatch backend=cuda device=cuda "
            f"unavailable; reason={error!r}") from error
    try:
        available = torch.cuda.is_available()
    except RuntimeError as error:
        raise RuntimeError(
            "automatic channel dispatch backend=cuda device=cuda "
            f"unavailable; reason={error!r}") from error
    if not available:
        raise RuntimeError(
            "automatic channel dispatch backend=cuda device=cuda "
            "unavailable; reason=torch.cuda.is_available() is False")
    return True


def parallel_automatic(renderer, obs, track, source_plan, automatic,
                       cuda_available):
    """Select parallel channels without silently substituting serial execution."""
    if len(track.contexts) <= 1 or not automatic(obs, source_plan):
        return False
    mode = getattr(renderer, "channel_dispatch", "auto")
    if mode == "serial":
        return False
    if mode not in ("auto", "parallel"):
        raise ValueError(
            "channel_dispatch must be 'auto', 'parallel' or 'serial'")
    if not cuda_available():
        raise RuntimeError(
            "automatic channel dispatch backend=cuda device=cuda "
            "unavailable; reason=CUDA runtime is unavailable")
    return True
