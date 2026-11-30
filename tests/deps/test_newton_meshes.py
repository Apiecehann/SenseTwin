"""Critical concavities survive replication (docs/02-tasks §14)."""

from types import SimpleNamespace
import pytest
from deps import newton_meshes


def test_protected_meshes_are_excluded_and_method_restored(monkeypatch):
    calls = []

    class Builder:
        shape_label = [
            "/World/envs/env_0/Bulb/thread",
            "/World/envs/env_0/Socket/nut",
            "/World/envs/env_0/Robot/finger",
            "/World/envs/env_0/Visual",
        ]
        shape_flags = [2, 2, 2, 0]

        def approximate_meshes(
            self, method, indices, raise_on_failure, keep_visual_shapes, **kwargs
        ):
            calls.append((method, indices, keep_visual_shapes))
            return set(indices)

    original = Builder.approximate_meshes

    def symbol(name):
        return (
            Builder if name == "ModelBuilder" else SimpleNamespace(COLLIDE_SHAPES=2),
            "",
        )

    monkeypatch.setattr(newton_meshes, "resolve_symbol", symbol)
    with newton_meshes.preserve_collision_meshes(("*/Bulb/thread", "*/Socket/nut")):
        assert Builder().approximate_meshes(keep_visual_shapes=True) == {2}
    assert calls == [("convex_hull", [2], True)]
    assert Builder.approximate_meshes is original
    with pytest.raises(RuntimeError, match="scene failed"):
        with newton_meshes.preserve_collision_meshes(("*/Bulb/thread",)):
            raise RuntimeError("scene failed")
    assert Builder.approximate_meshes is original


def test_a_missing_protected_shape_is_reported(monkeypatch):
    class Builder:
        shape_label = []
        shape_flags = []

        def approximate_meshes(self, *args, **kwargs):
            return set()

    monkeypatch.setattr(
        newton_meshes,
        "resolve_symbol",
        lambda name: (
            Builder if name == "ModelBuilder" else SimpleNamespace(COLLIDE_SHAPES=2),
            "",
        ),
    )
    with pytest.raises(ValueError, match="not found"):
        with newton_meshes.preserve_collision_meshes(("*/Missing/thread",)):
            Builder().approximate_meshes()
