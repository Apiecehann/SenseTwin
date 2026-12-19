"""Joint stationary histories from applied and mixed point captures."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_impact_event import (
    Confirmation, Rise,
)
from sensetwin.sensors.audio.automatic_contact_model import (
    AutomaticContactPolicy, FrameTransform,
)
from sensetwin.sensors.audio.automatic_contact_point_stream import (
    render_point_interval,
)
from sensetwin.sensors.audio.automatic_contact_registry import (
    ContactIdentityRegistry,
)
from sensetwin.sensors.audio.automatic_contact_solve import seal
from sensetwin.sensors.audio.newton_contact import GroupFrame
from sensetwin.sensors.audio.pbr_engine.physics.prefix_balance import (
    Infeasible,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.point_trial import Scene
from tests.sensors.audio.test_point_transport import (
    _apply, _captures_with_points, _silent,
)
from test_modal_transfer import _permuted, _scene
from test_native_parity import native_lib
from test_point_readout import _mics
from test_point_trial import POINT_VECTORS, _bind, _data, _plan, _row, scene


def _applied(fail=False):
    batches = _captures_with_points()
    for batch in batches[:3]:
        data = batch.contact_points
        data["force_on_body0_world_n"][:] = [-1., 0., -1.]
        data["relative_velocity_m_s"][:] = [2., 0., 2.]
        data["post_relative_velocity_m_s"][:] = [2., 0., 2.]
    if fail:
        data["relative_velocity_m_s"][-1] *= -3
    return _apply((*batches[:3], _silent(batches[-1])))


def _scenes(monkeypatch, first):
    context = first.point_bindings[0].context
    plan = _plan(monkeypatch, ("A.face.p", "B.face.p"))
    frozen = Scene(plan, context.policy.group_frame or GroupFrame(),
                   context.registry.shape_members)
    return {0: _mics(frozen)}


def _compare(left, right):
    assert left.span == right.span
    for name, values in left.pressure.items():
        np.testing.assert_array_equal(values, right.pressure[name])
    for key, values in left.measurement.terminal.items():
        np.testing.assert_array_equal(values, right.measurement.terminal[key])


def test_grouping_quiet_and_retry(native_lib, monkeypatch):
    first, second = _applied()
    batch = NativeBatch(native_lib)
    scenes = _scenes(monkeypatch, first)
    combined = first.point_bindings + second.point_bindings
    whole = render_point_interval(
        batch, replace(first, point_bindings=combined), scenes)
    assert len(whole) == 24
    assert whole[-1].verified.span.stop == 1920
    split = render_point_interval(batch, first, scenes)
    _, bad = _applied(True)
    message = r"capture 2 substep 5 .*\(0, 1\).*exceeds work.*tolerance"
    with pytest.raises(Infeasible, match=message):
        render_point_interval(batch, bad, scenes, previous=split[-1])
    retry = render_point_interval(batch, second, scenes, previous=split[-1])
    for a, b in zip(whole, split + retry, strict=True):
        _compare(a.verified, b.verified)
    assert not retry[-1].verified.drives
    assert np.any(retry[-1].verified.pressure[0, "near"])
    assert retry[-1].verified.state.banks[0][1] < (
        retry[5].verified.state.banks[0][1])


def test_recompiled_continuation(native_lib, monkeypatch):
    first, second = _applied()
    batch = NativeBatch(native_lib)
    scenes = _scenes(monkeypatch, first)
    prior = render_point_interval(batch, first, scenes)[-1]
    group, = scenes[0].plan.groups
    moved = _scene(scenes[0], _permuted(group.compiled))
    actual = render_point_interval(batch, second, {0: moved}, previous=prior)
    same = render_point_interval(batch, second, scenes, previous=prior)
    for a, b in zip(actual, same, strict=True):
        np.testing.assert_allclose(a.verified.pressure[0, "near"],
                                   b.verified.pressure[0, "near"], atol=1e-14)
    with pytest.raises(ValueError, match="skipped capture"):
        render_point_interval(batch, first, scenes, previous=prior)


def _observation(scene, data):
    names = scene.shape_members
    registry = ContactIdentityRegistry(
        names, names, frozenset(), frozenset(), {},
        dict.fromkeys(names.values(), FrameTransform()))
    context = SimpleNamespace(
        world=0, policy=AutomaticContactPolicy(), registry=registry,
        shape_world=dict.fromkeys(names, 0))
    row = replace(_row(), shape_pairs=((0, 1),))
    binding = replace(_bind(data, (row,)), context=context)
    return SimpleNamespace(point_bindings=(binding,), events=(object(),))


def test_mixed_joint_and_normal_evidence(native_lib, scene):
    data = _data()
    for key in (*POINT_VECTORS, "shape0", "shape1", "world"):
        data[key] = data[key][[0, 0, 0, 0, 1]]
    data["point_count"][0] = 5
    data["body0"] = data["shape0"].copy()
    data["body1"] = data["shape1"].copy()
    data["solver_row"] = np.arange(5, dtype=np.int32)
    data["solve_sequence"] = np.full(5, 23, np.int32)
    data["horizontal_face_chord"] = np.full(5, 1e-6)
    seal(data)
    obs = _observation(scene, data)
    step, quiet = render_point_interval(NativeBatch(native_lib), obs,
                                        {0: _mics(scene)})
    mapped = step.normals.binding.clock[0]
    assert mapped.faces == obs.point_bindings[0].clock[0].faces
    face, = mapped.faces
    assert face.solve == mapped.coupled_solves[0]
    assert mapped.coupled_solves[1].points[0].status == "normal_only"
    sources, = step.verified.drives.values()
    assert np.any(sources[0, (0, 1)].friction)
    assert not np.any(sources[0, (0, 2)].friction)
    assert step.residuals()
    assert quiet.verified.opening == step.verified.state


def test_missing_geometry(native_lib, scene):
    data = _data()
    data["point_world_m"][1, 0] = .2
    message = r"capture 5 substep 0 .*\(0, 2\).*bilateral"
    with pytest.raises(ValueError, match=message):
        render_point_interval(NativeBatch(native_lib),
                              _observation(scene, data), {0: scene})


def test_late_confirmation_retry_has_no_drive(native_lib, monkeypatch):
    first, second = _applied()
    batch = NativeBatch(native_lib)
    scenes = _scenes(monkeypatch, first)
    prior = render_point_interval(batch, first, scenes)[-1]
    onset = prior.normals.capture.steps[-1]
    increment, = onset.increments
    end = second.point_bindings[0].clock[-1].end_s
    rise = Rise((0, 1), onset.end_s - onset.start_s, increment.impulse_ns)
    info = Confirmation(0, onset.start_s, end, (rise,))
    contact = SimpleNamespace(impulse_ns=increment.impulse_ns)
    event = SimpleNamespace(confirmation=info, contact=contact)
    options = dict(previous=prior, confirmations={2: (event,)})
    _, invalid = _applied(True)
    with pytest.raises(Infeasible):
        render_point_interval(batch, invalid, scenes, **options)
    retry = render_point_interval(batch, second, scenes, **options)
    plain = render_point_interval(batch, second, scenes, previous=prior)
    link, = retry[0].normals.capture.classifications
    assert link.identities == (increment.identity,)
    for a, b in zip(plain, retry, strict=True):
        _compare(a.verified, b.verified)


def test_scene_and_context_required(native_lib, scene):
    batch = NativeBatch(native_lib)
    obs = _observation(scene, _data())
    full = _bind(_data(), (_row(),))
    context = obs.point_bindings[0].context
    obs.point_bindings = (replace(full, context=context),)
    group, = scene.plan.groups
    duplicated = replace(scene.plan, groups=(group, group))
    with pytest.raises(ValueError, match="duplicate physical"):
        render_point_interval(batch, obs, {0: replace(scene, plan=duplicated)})
    obs.point_bindings = (replace(obs.point_bindings[0], context=None),)
    with pytest.raises(ValueError, match="missing frozen point context"):
        render_point_interval(batch, obs, {0: scene})
