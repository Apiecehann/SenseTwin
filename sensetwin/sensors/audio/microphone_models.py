"""Resolve explicit microphone models for the 48 kHz sensor path."""
from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType

from .pbr_engine.core.microphone_model import MicrophoneModel, REFERENCE


MICROPHONE_MODELS = MappingProxyType({REFERENCE.model: REFERENCE})


def resolve_microphone(
    model: str, overrides: Mapping | None = None,
) -> MicrophoneModel:
    """Apply isolated overrides while preserving library provenance."""
    if not isinstance(model, str) or model not in MICROPHONE_MODELS:
        raise ValueError(f"unknown microphone model {model!r}")
    base = MICROPHONE_MODELS[model]
    if overrides is None:
        return base
    return _customize(base, overrides)


def _customize(base, overrides):
    if not isinstance(overrides, Mapping) or "model" in overrides:
        raise ValueError("invalid microphone overrides")
    try:
        return replace(base, **overrides)
    except TypeError as exc:
        raise ValueError("invalid microphone overrides") from exc
