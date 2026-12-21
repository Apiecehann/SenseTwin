"""Physical event identity for grouping coherent sources."""


from random import Random


def component_phase(seed, key):
    """A deterministic sign that cannot shift with later packet counts."""
    return Random(f"{seed}:{key!r}").choice((-1., 1.))


def component_key(event, fallback):
    """Stable coherence key; equal time or role never implies sharing."""
    shared = getattr(event, "shared_event_id", None)
    if shared is not None:
        return "shared", shared
    return "independent", fallback
