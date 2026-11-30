"""Both real pad callbacks are released after an early failed build (docs/02-tasks §3)."""

from types import SimpleNamespace

import pytest

pytest.importorskip("isaaclab")
pytest.importorskip("newton")

from deps import PhysicsEvent  # noqa: E402
from deps.newton_pad import bind_pads  # noqa: E402
from deps.scene_lifecycle import _stack, scene_construction  # noqa: E402
from hardware.sensors.gel import PadSpec  # noqa: E402


def test_an_early_failure_removes_both_pad_events_and_preserves_existing_callbacks():
    """No model is built: the binder's second, unreturned handle must still be released."""
    context, physics, _ = _stack()
    assert context.instance() is None
    assert physics._sim is None
    initial = set(physics._callbacks)
    retained = physics.register_callback(lambda payload: None, PhysicsEvent.MODEL_INIT)
    before = set(physics._callbacks)
    env = SimpleNamespace()
    failure = RuntimeError("scene construction refused before simulation")
    pad = PadSpec(
        name="pad_left",
        pad="franka_pad_1e-05",
        bind="panda_leftfinger",
        pos=(0.0, -0.0069253, 0.027),
        rot=(-0.7071067811865476, 0.0, 0.0, 0.7071067811865476),
    )
    try:
        with pytest.raises(RuntimeError, match="refused before simulation") as caught:
            with scene_construction(env):
                returned = bind_pads((pad,))
                added = set(physics._callbacks) - before
                assert len(added) == 2
                assert returned.id in added
                assert {physics._callbacks[key][0] for key in added} == {
                    PhysicsEvent.MODEL_INIT, PhysicsEvent.PHYSICS_READY,
                }
                raise failure
        assert caught.value is failure
        assert set(physics._callbacks) == before
        assert retained.id in physics._callbacks
        assert context.instance() is None and physics._sim is None
        assert env._is_closed
    finally:
        # A failed regression must not leave its own callbacks for subsequent tests.
        for callback_id in set(physics._callbacks) - initial:
            physics.deregister_callback(callback_id)
