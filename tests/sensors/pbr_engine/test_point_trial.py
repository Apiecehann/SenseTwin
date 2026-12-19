"""Physical fixed-history projection on a compiled plate and block."""

from dataclasses import replace

import numpy as np
import pytest

import group_cases as cases
from sensetwin.sensors.audio.automatic_contact_acoustics import (
    AutomaticContactFrictionSource,
)
from sensetwin.sensors.audio.automatic_contact_io import AutomaticContactBatch
from sensetwin.sensors.audio.automatic_contact_point_binding import (
    bind_increment,
)
from sensetwin.sensors.audio.automatic_contact_points import POINT_VECTORS
from sensetwin.sensors.audio.newton_contact import GroupFrame
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import AssemblySpec
from sensetwin.sensors.audio.pbr_engine.physics.group import compile_group_plan
from sensetwin.sensors.audio.pbr_engine.physics.prefix_balance import (
    Infeasible,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.point_trial import (
    Scene, _sample, _span, fixed_step,
)
from test_native_parity import native_lib
from test_traction_ports import _vector_scene

DT = 1 / 128
PAIR = ("bench.plate.p", "A.block.p")
POSE = (0., 0., 0., 0., 0., 0., 1.)


@pytest.fixture
def scene(monkeypatch):
    plan = _plan(monkeypatch, PAIR)
    return Scene(plan, GroupFrame(), {0: "bench", 1: "A", 2: "A"})


def _plan(monkeypatch, pair):
    from sensetwin.sensors.audio.pbr_engine.physics import radiation_warp
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 10**30)
    plate, block = _vector_scene().elements
    a, first, _ = pair[0].split(".")
    b, second, _ = pair[1].split(".")
    top = AssemblySpec(
        (replace(plate, id=first),), (), contact_ports=(first + ".p",),
        support_ports=(first + ".p", first + ".mount"))
    base = AssemblySpec(
        (replace(block, id=second),), (), contact_ports=(second + ".p",),
        support_ports=(second + ".p",))
    objects = (cases.member(a, top),
               cases.member(b, base, position=(0., 0., .02)))
    hold = cases.hold(*pair, normal=(0., 0., -1.))
    preload = cases.preload(hold, 1., position=(0., 0., .01))
    return compile_group_plan(
        objects, (hold,), preloads=(preload,),
        tangential_contact={pair: (1.e4, 2.)})


def test_applied_observation_drives_trial(native_lib, monkeypatch):
    from sensetwin.sensors.audio.automatic_contact_impact_lineage import (
        ImpactCursor,
    )
    from sensetwin.sensors.audio.automatic_contact_normal_ports import (
        map_normals,
    )
    from tests.sensors.audio.test_point_transport import (
        _apply, _captures_with_points,
    )

    batches = _captures_with_points()
    data = batches[2].contact_points
    data["force_on_body0_world_n"][:] = [-1., 0., -1.]
    data["relative_velocity_m_s"][:] = [2., 0., 2.]
    data["post_relative_velocity_m_s"][:] = [2., 0., 2.]
    _, observation = _apply(batches)
    binding = observation.point_bindings[0]
    context = binding.context
    plan = _plan(monkeypatch, ("A.face.p", "B.face.p"))
    scene = Scene(plan, context.policy.group_frame or GroupFrame(),
                  context.registry.shape_members)
    mapped = map_normals(binding, {context.world: scene}, context.registry,
                         context.policy, ImpactCursor())
    result = fixed_step(NativeBatch(native_lib), mapped.binding, 0,
                        binding.original_rows, mapped.scenes,
                        previous=None, normals=mapped)
    assert result.span == slice(960, 1040)
    drives, = result.drives.values()
    assert np.any(drives[0, (0, 1)].friction)


def _row():
    return AutomaticContactFrictionSource(
        "pair", "first", 0, 0, 1, *PAIR, 1., 1. + DT, 1., 5.,
        (3., 0., 0.), 1., DT, (0., 0., .01), (0., 0., 1.), 2.,
        "hardwood", "hardwood", True, POSE, POSE,
        shape_pairs=((0, 1), (0, 2)))


def _data():
    data = {
        "sample_index": np.full(2, 5, np.int32),
        "sequence": np.full(2, 24, np.int32),
        "substep_index": np.arange(2, dtype=np.int32),
        "point_count": np.array([2, 0], np.int32),
        "substep_time_s": np.array([1. + DT, 1. + 2 * DT]),
        "duration_s": np.full(2, DT),
        "world": np.zeros(2, np.int32),
        "shape0": np.array([0, 0], np.int32),
        "shape1": np.array([1, 2], np.int32),
    }
    data.update({name: np.zeros((2, 3)) for name in POINT_VECTORS})
    data["normal_a_to_b"][:, 2] = 1.
    data["point_world_m"][:, 2] = .01
    data["force_on_body0_world_n"][:] = [[-1., 0., -1.], [-2., 0., -1.]]
    data["relative_velocity_m_s"][:] = [2., 0., 2.]
    data["post_relative_velocity_m_s"][:] = [2., 0., 2.]
    return data


def _bind(data, rows):
    data["body0"] = data["shape0"].copy()
    data["body1"] = data["shape1"].copy()
    worlds = dict.fromkeys(range(3), 0)
    batch = AutomaticContactBatch(
        5, 24, 1. + 2 * DT, 2 * DT, (), (), (), {}, {},
        dict(enumerate(range(3))), worlds, worlds, contact_points=data)
    return bind_increment(batch, rows, sample_index=5, start_s=1.,
                          substeps=2, funding_interval=(1., 1. + 2 * DT))


def _run(lib, scene, data, rows=None, previous=None):
    rows = rows or (_row(),)
    return fixed_step(NativeBatch(lib), _bind(data, rows), int(
        previous is not None), rows, {0: scene}, previous=previous)


def test_shared_pairs_decay_and_absolute_span(native_lib, scene):
    first = _run(native_lib, scene, _data())
    assert first.span == slice(48000, 48000 + round(48000 * DT))
    sources, = first.drives.values()
    a, b = sources.values()
    assert set(sources) == {(0, (0, 1)), (0, (0, 2))}
    assert np.any(a.normal)
    assert np.any(a.friction)
    np.testing.assert_array_equal(a.normal, b.normal)
    np.testing.assert_array_equal(2 * a.friction, b.friction)
    second = _run(native_lib, scene, _data(), previous=first)
    assert second.span.start == first.span.stop
    assert not second.drives
    assert 0 < second.state.banks[0][1] < first.state.banks[0][1]


def test_retained_rows_drive_both_sources(native_lib, scene):
    rows = tuple(replace(_row(), source_id=str(i), shape_pairs=((0, i),),
                         shape1=i) for i in (1, 2))
    binding = _bind(_data(), rows)
    result = fixed_step(NativeBatch(native_lib), binding, 0,
                        binding.original_rows, {0: scene}, previous=None)
    drives, = result.drives.values()
    assert set(drives) == {(0, (0, 1)), (0, (0, 2))}
    assert all(np.any(d.friction) for d in drives.values())


def test_capture_roundoff_and_sample_gaps(native_lib, scene):
    ends = np.cumsum(np.full(200, 1 / 6000))
    assert list(map(_sample, ends)) == list(range(8, 1601, 8))
    with pytest.raises(ValueError, match="sample grid"):
        _sample(ends[-1] + .01 / 48000)
    data = _data()
    step = _bind(data, (_row(),)).clock[0]
    data["duration_s"][0] += .01 / 48000
    with pytest.raises(ValueError, match="duration"):
        _span(data, step)
    first = _run(native_lib, scene, _data())
    end = first.state.time_s
    shifted = replace(first.state, time_s=np.nextafter(end, 0.))
    _run(native_lib, scene, _data(), previous=replace(first, state=shifted))
    gap = replace(first.state, time_s=end - 1 / 48000)
    with pytest.raises(ValueError, match="discontinuous"):
        _run(native_lib, scene, _data(), previous=replace(first, state=gap))


def test_reversed_and_independent_sources(native_lib, scene):
    data = _data()
    first = _run(native_lib, scene, data)
    data["shape0"], data["shape1"] = data["shape1"], data["shape0"]
    for name in set(POINT_VECTORS) - {"point_world_m"}:
        data[name] *= -1
    rows = tuple(replace(_row(), source_id=str(i), shape_pairs=((0, i),))
                 for i in (1, 2))
    reversed_trial = _run(native_lib, scene, data, rows)
    for key, audio in first.audio.items():
        np.testing.assert_array_equal(reversed_trial.audio[key], audio)


def test_angular_virtual_work(native_lib, scene):
    data = _data()
    base = _run(native_lib, scene, data)
    data["point_world_m"][:, 2] += .002
    shifted = _run(native_lib, scene, data)
    data["point_world_m"][:, 2] -= .002
    data["torque_on_body0_contact_nm"][:, 1] = [-.002, -.004]
    couple = _run(native_lib, scene, data)
    for key, audio in shifted.audio.items():
        assert not np.array_equal(base.audio[key], audio)
        np.testing.assert_allclose(couple.audio[key], audio, atol=1e-15)


def test_mapping_clock_and_work_rejections(native_lib, scene):
    with pytest.raises(ValueError, match="mapping"):
        _run(native_lib, replace(scene, shape_members={}), _data())
    with pytest.raises(ValueError, match="timestamp"):
        _run(native_lib, scene, _data(), (replace(_row(), sample_time_s=0.),))
    data = _data()
    data["relative_velocity_m_s"][:] *= -2
    with pytest.raises(Infeasible):
        _run(native_lib, scene, data)


def test_bank_collision_and_basis_rejection(native_lib, scene):
    plan = scene.plan
    duplicate = replace(plan, groups=plan.groups * 2)
    with pytest.raises(ValueError, match="duplicate physical"):
        _run(native_lib, replace(scene, plan=duplicate), _data())
    first = _run(native_lib, scene, _data())
    group, = plan.groups
    bank = group.compiled.bank
    altered = replace(bank, rt60_s=bank.rt60_s * 2.)
    other = replace(group, compiled=replace(group.compiled, bank=altered))
    changed = replace(scene, plan=replace(plan, groups=(other,)))
    with pytest.raises(ValueError, match="basis change"):
        _run(native_lib, changed, _data(), previous=first)


def test_world_rotation_translation(native_lib, scene):
    original = _run(native_lib, scene, _data())
    data = _data()
    frame = GroupFrame((1., 2., 0.), ((0., 1., 0.), (-1., 0., 0.),
                                      (0., 0., 1.)))
    for name in POINT_VECTORS:
        data[name] = data[name] @ frame.world_to_group_rotation
    data["point_world_m"] += frame.origin_world_m
    rotated = _run(native_lib, replace(scene, frame=frame), data)
    for key, audio in original.audio.items():
        np.testing.assert_array_equal(rotated.audio[key], audio)


def test_identical_groups_in_distinct_worlds(native_lib, scene):
    rows = (_row(),)
    result = fixed_step(NativeBatch(native_lib), _bind(_data(), rows),
                        0, rows, {0: scene, 1: scene}, previous=None)
    assert len(result.basis) == 2
    active, passive = result.basis
    assert active[0] != passive[0]
    assert active[1] == passive[1]
    assert np.any(result.measurement.terminal[active])
    assert not np.any(result.measurement.terminal[passive])


def test_unmapped_normal_only_rejected(native_lib, scene):
    binding = _bind(_data(), ())
    step, gap = binding.clock
    first, other = step.points
    selected = replace(first, status="normal_only")
    current = replace(step, points=(selected, other))
    binding = replace(binding, clock=(current, gap))
    with pytest.raises(ValueError, match="ports for normal_only"):
        fixed_step(NativeBatch(native_lib), binding, 0, (), {0: scene},
                   previous=None)
