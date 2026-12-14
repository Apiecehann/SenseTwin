"""Audio sensor entry identity and offline renderer policy."""

from __future__ import annotations

AUDIO_ENTITY_PREFIX: str = "audio_"
AUDIO_RENDERERS: tuple[str, ...] = ("worldsonus", "pbr")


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
    """Resolve an audio entry's renderer, defaulting to WorldSonus."""
    if value is None or value == "":
        return "worldsonus"
    if value not in AUDIO_RENDERERS:
        raise ValueError(
            f"unknown audio renderer {value!r}; choose one of "
            f"{list(AUDIO_RENDERERS)}"
        )
    return value
