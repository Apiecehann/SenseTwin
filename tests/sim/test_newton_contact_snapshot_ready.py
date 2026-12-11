"""GPU recorder binding and manager resolution contracts."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends.newton_contact_snapshot import LatestContactRecorder


def _array(values, dtype):
    return wp.array(np.asarray(values), dtype=dtype, device="cpu")


def _manager():
    model = SimpleNamespace(
        device="cpu", body_count=1,
        shape_label=("cube",), body_label=("Cube",),
        shape_body=_array([0], wp.int32),
        shape_world=_array([0], wp.int32),
        body_world=_array([0], wp.int32),
    )
    manager = SimpleNamespace(
        model=model, _contacts=None, get_model=lambda: model,
        state=SimpleNamespace(body_q=_array(
            [[0, 0, 0, 0, 0, 0, 1]], wp.transform)),
    )
    manager.get_state_0 = lambda: manager.state
    return manager


def _recorder(manager):
    event = SimpleNamespace(PHYSICS_READY="ready")
    manager.register_callback = lambda *args, **kwargs: SimpleNamespace(
        deregister=lambda: None)
    return LatestContactRecorder(manager, event)


def test_physics_ready_defers_binding_until_contacts_exist():
    manager = _manager()
    recorder = _recorder(manager)
    recorder._ready()
    assert not recorder.ready
    manager._contacts = SimpleNamespace(rigid_contact_max=4)
    assert recorder.bind_ready()
    assert recorder.ready


def test_drain_uses_the_bound_manager_not_an_unresolved_caller():
    manager = _manager()
    recorder = _recorder(manager)
    manager._contacts = SimpleNamespace(rigid_contact_max=4)
    recorder.bind_ready()
    batch = recorder.read(object(), 0.02, 0.02)
    assert batch.contacts == ()
    assert batch.event_body_poses[0].body_id == 0
    assert batch.capture_sequence == 0


def test_bind_ready_is_idempotent_after_the_buffer_exists():
    manager = _manager()
    recorder = _recorder(manager)
    manager._contacts = SimpleNamespace(rigid_contact_max=4)
    assert recorder.bind_ready()
    sequence = recorder.capture_sequence
    assert recorder.bind_ready()
    assert recorder.capture_sequence is sequence


@pytest.mark.parametrize("capacity", [0, -1])
def test_invalid_contact_capacity_is_rejected(capacity):
    manager = _manager()
    recorder = _recorder(manager)
    manager._contacts = SimpleNamespace(rigid_contact_max=capacity)
    with pytest.raises(ValueError, match="positive"):
        recorder.bind_ready()
