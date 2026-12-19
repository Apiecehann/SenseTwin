"""Normal excitation through the frozen automatic bilateral mapping."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_impact_event import (
    Confirmation, Rise,
)
from sensetwin.sensors.audio.automatic_contact_impact_lineage import (
    ImpactCursor,
)
from sensetwin.sensors.audio.automatic_contact_model import (
    AutomaticContactPolicy, FrameTransform,
)
from sensetwin.sensors.audio.automatic_contact_normal_ports import map_normals
from sensetwin.sensors.audio.automatic_contact_registry import (
    ContactIdentityRegistry,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.point_trial import fixed_step
from test_native_parity import native_lib
from test_point_trial import (
    DT, PAIR, POINT_VECTORS, _bind, _data, _row, scene,
)


def _map(scene, data, rows=(), cursor=None, events=(), binding=None):
    names = {0: "bench", 1: "A", 2: "A"}
    registry = ContactIdentityRegistry(
        names, names, frozenset(), frozenset(), {},
        dict.fromkeys(names.values(), FrameTransform()))
    return map_normals(
        binding or _bind(data, rows), {0: scene}, registry,
        AutomaticContactPolicy(), cursor or ImpactCursor(), events)


def _run(lib, mapped, index=0, previous=None, rows=()):
    return fixed_step(NativeBatch(lib), mapped.binding, index, rows,
                      mapped.scenes, previous=previous, normals=mapped)


def _equal(first, second):
    for key, terminal in first.measurement.terminal.items():
        np.testing.assert_array_equal(
            terminal, second.measurement.terminal[key])
        np.testing.assert_array_equal(first.audio[key], second.audio[key])


def test_measured_load_and_reversal(native_lib, scene):
    data = _data()
    mapped = _map(scene, data)
    assert mapped.refs == {0: PAIR, 1: PAIR}
    a, b = mapped.capture.steps[0].increments
    assert a.impulse_ns == b.impulse_ns == DT
    first = _run(native_lib, mapped)
    sources, = first.drives.values()
    for drive in sources.values():
        assert np.any(drive.normal)
        assert not np.any(drive.friction)
    data["shape0"], data["shape1"] = data["shape1"], data["shape0"]
    for name in set(POINT_VECTORS) - {"point_world_m"}:
        data[name] *= -1
    _equal(first, _run(native_lib, _map(scene, data)))


def test_oblique_impulse_without_friction_leakage(native_lib, scene):
    data = _data()
    axis = np.array([.1, 0., np.sqrt(.99)])
    data["normal_a_to_b"][:] = axis
    mapped = _map(scene, data)
    first, second = mapped.capture.steps[0].increments
    np.testing.assert_allclose(
        [first.impulse_ns, second.impulse_ns],
        -DT * (data["force_on_body0_world_n"] @ axis))
    result = _run(native_lib, mapped)
    sources, = result.drives.values()
    for drive in sources.values():
        assert not np.any(drive.friction)


def test_moment_arm_and_free_couple(native_lib, scene):
    data = _data()
    first = _run(native_lib, _map(scene, data))
    data["torque_on_body0_contact_nm"][:, 1] = .002
    _equal(first, _run(native_lib, _map(scene, data)))
    data["point_world_m"][:, 0] = .002
    shifted = _run(native_lib, _map(scene, data))
    key, = first.basis
    assert not np.array_equal(first.audio[key], shifted.audio[key])
    data["force_on_body0_world_n"][:, 0] = 0.
    data["torque_on_body0_contact_nm"][:] = 0.
    rows = (_row(),)
    _equal(shifted, _run(native_lib, _map(scene, data, rows), rows=rows))


def test_mixed_ownership(native_lib, scene):
    rows = (replace(_row(), shape_pairs=((0, 1),)),)
    mapped = _map(scene, _data(), rows)
    assert mapped.refs == {1: PAIR}
    result = _run(native_lib, mapped, rows=rows)
    sources, = result.drives.values()
    first, second = sources.values()
    assert np.any(first.friction)
    assert not np.any(second.friction)
    np.testing.assert_array_equal(first.normal, second.normal)


def test_missing_and_distant_ports(scene):
    cursor = ImpactCursor()
    with pytest.raises(ValueError, match="mapping"):
        _map(replace(scene, shape_members={}), _data(), cursor=cursor)
    data = _data()
    data["point_world_m"][:, 0] = .2
    with pytest.raises(ValueError, match="0 bilateral"):
        _map(scene, data, cursor=cursor)
    assert cursor.previous is None


def _moving():
    data = _data()
    data["shape1"][:] = 1
    data["force_on_body0_world_n"][0] = 0.
    data["point_world_m"][0, 0] = .2
    return data


def test_unloaded_neighbor_retains_evidence(native_lib, scene):
    data = _moving()
    mapped = _map(scene, data)
    assert mapped.refs == {1: PAIR}
    unloaded, loaded = mapped.capture.steps[0].increments
    assert unloaded.point == mapped.binding.clock[0].points[0]
    assert unloaded.point.status == "ignored"
    assert unloaded.impulse_ns == 0.
    assert loaded.impulse_ns == DT
    assert _run(native_lib, mapped).drives
    data["shape1"][0] = 2
    with pytest.raises(ValueError, match="mapping"):
        _map(replace(scene, shape_members={0: "bench", 1: "A"}), data)


def test_unloaded_step_preserves_onset(scene):
    data = _moving()
    data["point_count"][:] = 1
    first, last = _map(scene, data).capture.steps
    assert first.increments[0].identity == (5, 0)
    assert last.increments[0].onset_s == first.start_s


@pytest.mark.parametrize("column", [
    "force_on_body0_world_n", "torque_on_body0_contact_nm",
])
def test_nonzero_wrench_at_rest_requires_geometry(scene, column):
    data = _moving()
    data[column][0, 2] = -1.e-30
    data["relative_velocity_m_s"][:] = 0.
    data["post_relative_velocity_m_s"][:] = 0.
    with pytest.raises(ValueError, match="0 bilateral"):
        _map(scene, data)


def _later(binding):
    data = binding.contact_points()
    data["sample_index"] = data["sample_index"] + 1
    data["substep_time_s"] = data["substep_time_s"] + 2 * DT
    columns = tuple(replace(c, data=data[c.name].tobytes())
                    for c in binding.columns)
    clock = tuple(replace(s, start_s=s.start_s + 2 * DT,
                          end_s=s.end_s + 2 * DT) for s in binding.clock)
    return replace(binding, sample_index=6, clock=clock, columns=columns)


def test_late_classification_has_no_drive(native_lib, scene):
    cursor = ImpactCursor()
    first = _map(scene, _data(), cursor=cursor)
    opening = _run(native_lib, first)
    previous = _run(native_lib, first, 1, opening)
    info = Confirmation(0, 1., 1. + 4 * DT, (Rise((0, 1), DT, DT),))
    event = SimpleNamespace(confirmation=info,
                            contact=SimpleNamespace(impulse_ns=DT))
    later = _later(_bind(_data(), ()))
    mapped = _map(scene, None, cursor=cursor, events=(event,), binding=later)
    assert mapped.capture.classifications[0].identities == ((5, 0),)
    plain = _map(scene, None, binding=later)
    _equal(_run(native_lib, mapped, previous=previous),
           _run(native_lib, plain, previous=previous))
