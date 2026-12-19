"""Measured normal replacement through the continuous point stream."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_io import AutomaticContactBatch
from sensetwin.sensors.audio.automatic_contact_point_binding import (
    bind_increment,
)
from sensetwin.sensors.audio.automatic_contact_point_stream import (
    render_point_interval,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import compile_group_plan
from sensetwin.sensors.audio.pbr_engine.render.point_patch import (
    Measurement, PatchSeries, prepare,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from test_modal_patch import H, SITE
from test_native_parity import native_lib
from test_point_readout import _mics
from test_point_stream import _compare, _observation
from test_point_trial import POINT_VECTORS, _data, scene

CLOSE = Measurement(48, H, .0001, -2.e-6, 2.e-6)
OPEN = Measurement(48, H, 1.e-5, 12.e-6, 11.99e-6)
AGAIN = Measurement(48, H, 1.e-5, -5.e-6, 5.e-6)
QUIET = Measurement(48, H, 0., 12.e-6, 0.)


@pytest.fixture
def frozen(scene):
    held, = scene.plan.groups
    plan = compile_group_plan(held.group.members)
    return _mics(replace(scene, plan=plan))


def _capture(index, item, count, velocity):
    data = _data()
    for name in (*POINT_VECTORS, "shape0", "shape1", "world"):
        data[name] = data[name][[0] * count]
    data["body0"] = data["shape0"].copy()
    data["body1"] = data["shape1"].copy()
    data["force_on_body0_world_n"][:] = (0., 0., -item.impulse_ns * 1000)
    for name in ("relative_velocity_m_s", "post_relative_velocity_m_s"):
        data[name][:] = (0., 0., velocity)
    end = (index + 1) / 1000
    data.update(sample_index=np.array([index], np.int32),
                sequence=np.array([index], np.int32),
                substep_index=np.zeros(1, np.int32),
                point_count=np.array([count], np.int32),
                substep_time_s=np.array([end]), duration_s=np.array([.001]))
    worlds = dict.fromkeys(range(3), 0)
    batch = AutomaticContactBatch(
        index, index, end, .001, (), (), (), {}, {},
        dict(enumerate(range(3))), worlds, worlds, contact_points=data)
    return bind_increment(batch, (), sample_index=index, start_s=index/1000,
                          substeps=1, funding_interval=(end - .001, end))


def _run(batch, scene, items, previous=None, count=1, velocity=1.):
    context = _observation(scene, _data()).point_bindings[0].context
    bindings = []
    for (index, _), item in items.items():
        n = count if item.impulse_ns else 0
        binding = _capture(index, item, n, velocity)
        bindings.append(replace(binding, context=context))
    obs = SimpleNamespace(point_bindings=bindings)
    return render_point_interval(batch, obs, {0: scene}, previous=previous,
                                 patches=PatchSeries(SITE, 0., items))


def test_stream(native_lib, frozen):
    batch = NativeBatch(native_lib)
    items = {(0, 0): CLOSE, (1, 0): OPEN, (2, 0): QUIET, (3, 0): AGAIN}
    steps = _run(batch, frozen, items)
    loaded, released, decay, again = [step.verified for step in steps]
    assert loaded.state.compression
    assert not released.state.compression
    assert not decay.drives
    assert np.any(decay.pressure[0, "near"])
    assert sum(dict(decay.state.banks).values()) < sum(
        dict(released.state.banks).values())
    assert again.history.force_n[0] == 0 < again.history.force_n[-1]
    for step, item in zip(steps, items.values(), strict=True):
        _check(step, item)
    for key, row in prepare(frozen, SITE).pickups.items():
        drive = loaded.drives[key][SITE.event]
        np.testing.assert_allclose(drive.normal.sum(axis=1) * H,
                                   row * CLOSE.impulse_ns, atol=1.e-18)
        assert not np.any(drive.friction)


def _check(step, item):
    result = step.verified
    assert all(x <= limit for x, limit in step.residuals().values())
    assert result.history.force_n.sum() * H == pytest.approx(item.impulse_ns)
    change = sum(dict(result.state.banks).values())
    change -= sum(dict(result.opening.banks).values())
    loss = sum(b.loss_j + b.radiated_j for _, b in result.measurement.banks)
    total = change + loss + result.history.storage_change(SITE.law)
    assert total == pytest.approx(result.history.closing_work_j, abs=1.e-19)


def test_retry(native_lib, frozen):
    batch = NativeBatch(native_lib)
    first, second = _run(batch, frozen, {(0, 0): CLOSE, (1, 0): OPEN})
    with pytest.raises(ValueError, match="conflicts"):
        _run(batch, frozen, {(1, 0): replace(OPEN, gap_error_m=0.)}, first)
    retry, = _run(batch, frozen, {(1, 0): OPEN}, first)
    _compare(retry.verified, second.verified)


def test_reject(native_lib, scene, frozen):
    batch = NativeBatch(native_lib)
    items = {(0, 0): CLOSE}
    with pytest.raises(ValueError, match="independent"):
        _run(batch, scene, items)
    with pytest.raises(ValueError, match="isolated"):
        _run(batch, frozen, items, count=2)
    with pytest.raises(ValueError, match="exceeds work"):
        _run(batch, frozen, items, velocity=0.)


@pytest.mark.parametrize("site,items,message", [
    (SITE, {}, "missing patch measurement"),
    (replace(SITE, law=None), {(0, 0): CLOSE}, "calibrated"),
    (replace(SITE, point_world_m=(0., 0., 0.)), {(0, 0): CLOSE}, "position"),
    (SITE, {(0, 0): OPEN}, "impulse differs"),
])
def test_evidence(native_lib, frozen, site, items, message):
    context = _observation(frozen, _data()).point_bindings[0].context
    binding = replace(_capture(0, CLOSE, 1, 1.), context=context)
    obs = SimpleNamespace(point_bindings=(binding,))
    with pytest.raises(ValueError, match=message):
        render_point_interval(NativeBatch(native_lib), obs, {0: frozen},
                              patches=PatchSeries(site, 0., items))
