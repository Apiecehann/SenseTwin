"""Select the explicit OVRTX cleanup API (docs/01-dependencies §11)."""

import pytest

from deps.ovrtx_lifetime import destroy_renderer


def test_prefers_public_destroy_over_the_legacy_finalizer():
    events = []

    class Renderer:
        def destroy(self):
            events.append("destroy")

        def __del__(self):
            events.append("finalizer")

    renderer = Renderer()
    destroy_renderer(renderer)
    assert events == ["destroy"]


def test_destruction_failure_is_reported_to_the_caller():
    class Renderer:
        def destroy(self):
            raise RuntimeError("native cleanup failed")

    with pytest.raises(RuntimeError, match="native cleanup failed"):
        destroy_renderer(Renderer())
