"""Transfer evidence for recompilation and changes of modal coordinates."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph.assemble import _compile
from sensetwin.sensors.audio.pbr_engine.physics.modal_transfer import (
    _mass, _projection, retain, transfer,
)
from test_native_parity import native_lib
from test_point_trial import _bind, _data, _row, _run, scene
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.point_trial import fixed_step


def _scene(scene, assembly):
    item, = scene.plan.groups
    groups = (replace(item, compiled=assembly),)
    return replace(scene, plan=replace(scene.plan, groups=groups))


def _relabel(assembly, rotation, order):
    a = assembly.bank
    source = assembly.radiation_source
    blocks = tuple(block @ rotation for block in source.blocks)
    source = replace(source, blocks=blocks, frequencies=a.frequency_hz[order])
    bank = replace(
        a, frequency_hz=source.frequencies, rt60_s=a.rt60_s[order],
        radiation_resistance=a.radiation_resistance[order],
        radiation_gain=a.radiation_gain @ rotation,
        per_event_pickup_gains=a.per_event_pickup_gains @ rotation,
        loss_eta=a.loss_eta[order], radiation_source=source)
    ports = {k: rotation.T @ v for k, v in assembly.port_vectors.items()}
    return replace(assembly, radiation_source=source, bank=bank,
                   port_vectors=ports)


def _permuted(assembly):
    n = len(assembly.bank.mass_kg)
    order = np.arange(n)[::-1]
    rotation = np.eye(n)[:, order]
    rotation[:, ::2] *= -1.
    return _relabel(assembly, rotation, order)


def test_recompile_and_permute(native_lib, scene):
    first = _run(native_lib, scene, _data())
    key, = first.basis
    old = first.basis[key]
    rebuilt = _compile(old.spec)
    assert old.bank is not rebuilt.bank
    expected = _run(native_lib, scene, _data(), previous=first)
    repeat = _run(native_lib, _scene(scene, rebuilt), _data(), previous=first)
    np.testing.assert_array_equal(expected.audio[key], repeat.audio[key])
    moved = _permuted(rebuilt)
    trial = _run(native_lib, _scene(scene, moved), _data(), previous=first)
    assert trial.state.banks[0][1] == pytest.approx(
        expected.state.banks[0][1], rel=1.e-11, abs=0.)
    np.testing.assert_allclose(trial.audio[key], expected.audio[key],
                               atol=1.e-14, rtol=1.e-10)
    qv = first.measurement.terminal[key]
    old_shapes = np.vstack(old.radiation_source.blocks)
    new_shapes = np.vstack(moved.radiation_source.blocks)
    mass = _mass(old.spec, len(old_shapes))
    before = old_shapes @ qv.T
    after = new_shapes @ transfer(old, retain(moved), qv).T
    np.testing.assert_allclose(before[:, 0], after[:, 0], atol=1.e-18)
    np.testing.assert_allclose(mass @ before[:, 1], mass @ after[:, 1],
                               atol=1.e-14)


def test_degenerate_rotation_and_shape_rejection():
    mass = np.diag([4., 9., 1.])
    shapes = np.diag([.5, 1./3, 1.])[:, :2]
    rotation = np.array([[.6, -.8], [.8, .6]])
    change = _projection(shapes, shapes @ rotation, mass)
    np.testing.assert_allclose(change, rotation.T)
    with pytest.raises(ValueError, match="basis change"):
        _projection(shapes, shapes[::-1], mass)


def test_isospectral_passive_rejection_and_retry(native_lib, scene):
    rows = (_row(),)
    binding = _bind(_data(), rows)
    batch = NativeBatch(native_lib)
    first = fixed_step(batch, binding, 0, rows, {0: scene, 1: scene},
                       previous=None)
    active, passive = first.basis
    old = first.basis[passive]
    snapshot = first.measurement.terminal[active].copy()
    blocks = tuple(block.copy() for block in old.radiation_source.blocks)
    blocks[0][:] = 0.
    changed = replace(old.radiation_source, blocks=blocks)
    invalid = _scene(scene, replace(old, radiation_source=changed))
    with pytest.raises(ValueError, match="basis change"):
        fixed_step(batch, binding, 1, rows, {0: scene, 1: invalid},
                   previous=first)
    np.testing.assert_array_equal(snapshot, first.measurement.terminal[active])
    second = fixed_step(batch, binding, 1, rows,
                        {0: scene, 1: _scene(scene, _permuted(old))},
                        previous=first)
    assert not second.drives
    assert not np.any(second.measurement.terminal[passive])
    assert 0 < second.state.banks[0][1] < first.state.banks[0][1]


def test_degenerate_operators(scene):
    item, = scene.plan.groups
    old = item.compiled
    n = len(old.bank.mass_kg)
    bank = replace(old.bank, frequency_hz=np.full(n, 100.),
                   rt60_s=np.ones(n), radiation_resistance=np.full(n, .1))
    source = replace(old.radiation_source, frequencies=bank.frequency_hz)
    old = retain(replace(old, bank=bank, radiation_source=source))
    rotation = np.eye(n)
    rotation[:2, :2] = [[.6, -.8], [.8, .6]]
    moved = retain(_relabel(old, rotation, np.arange(n)))
    qv = np.arange(2 * n).reshape(2, n) + 1.
    after = transfer(old, moved, qv)
    np.testing.assert_allclose(after, qv @ rotation, atol=1.e-12)
    changed = replace(moved.bank, rt60_s=np.arange(n) + 1.)
    with pytest.raises(ValueError, match="basis change"):
        transfer(old, replace(moved, bank=changed), qv)


def test_boundary_rank_material_and_energy_rejected(native_lib, scene):
    first = _run(native_lib, scene, _data())
    key, = first.basis
    old = first.basis[key]
    spec = replace(old.spec, support_ports=())
    rank = replace(old.diagnostics, rank=old.diagnostics.rank + 1)
    for invalid in (replace(old, spec=spec), replace(old, diagnostics=rank),
                    replace(old, primary_material=None)):
        with pytest.raises(ValueError, match="basis change"):
            _run(native_lib, _scene(scene, invalid), _data(), previous=first)
    state = replace(first.state, banks=((key, 0.),))
    with pytest.raises(ValueError, match="unbalanced modal bank"):
        _run(native_lib, scene, _data(), previous=replace(first, state=state))
