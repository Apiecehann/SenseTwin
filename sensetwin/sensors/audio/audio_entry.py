"""Audio sensor entry identity and offline renderer policy."""

from __future__ import annotations

from .microphone_models import resolve_microphone

AUDIO_ENTITY_PREFIX: str = "audio_"
AUDIO_RENDERERS: tuple[str, ...] = ("pbr",)


def audio_entity_name(name: str) -> str:
    """Return the scene entity name for one audio sensor entry."""
    text = str(name)
    if not text.isidentifier():
        raise ValueError(
            f"{text!r} is not an audio sensor name: use letters, digits, and "
            f"underscores (becomes scene entity audio_{text})"
        )
    return f"{AUDIO_ENTITY_PREFIX}{text}"


def resolve_audio_renderer(value: str | None) -> str:
    """Resolve an audio entry's renderer, defaulting to PBR."""
    if value is None or value == "":
        return "pbr"
    if value not in AUDIO_RENDERERS:
        raise ValueError(
            f"unknown audio renderer {value!r}; choose one of "
            f"{list(AUDIO_RENDERERS)}"
        )
    return value


def measurement_model(cfg):
    """Resolve one microphone for the summed pressure interface."""
    rate = getattr(cfg, "sample_rate", None)
    if rate not in (None, 48000):
        raise ValueError("automatic microphone acquisition requires 48000 Hz")
    model = resolve_microphone(
        getattr(cfg, "microphone_model", "empirical_reference"),
        getattr(cfg, "microphone_overrides", None))
    return require_omni(model)


def require_omni(model):
    if model.polar_pressure != 1:
        raise ValueError("directional microphone requires arrival directions")
    return model
