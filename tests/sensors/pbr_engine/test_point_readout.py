"""Independent candidates and stationary pressure on shared physical banks."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.admissible_solve import Family
from sensetwin.sensors.audio.pbr_engine.physics.prefix_balance import (
    Contact, Infeasible,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.point_trial import fixed_step
from sensetwin.sensors.audio.pbr_engine.physics.point_arrivals import (
    arrivals,
)
from test_native_forced import _state_matrices
from test_native_parity import SR, native_lib
from test_point_trial import DT, _bind, _data, _row, scene


def _mics(scene):
    near = MicrophoneSpec("near", MicrophonePose((0., 0., .5)))
    far = MicrophoneSpec("far", MicrophonePose((.1, 0., 2.)))
    return replace(scene, microphones=(near, far))


def _trial(lib, scenes, *, family=None, previous=None, data=None):
    rows = (_row(),)
    binding = _bind(_data() if data is None else data, rows)
    return fixed_step(NativeBatch(lib), binding, int(previous is not None),
                      rows, scenes, previous=previous, family=family)


def _profile(x):
    # Leave endpoints fixed. Each interior sample pair sums to two.
    return (1.,) + (1. + x, 1. - x) * 186 + (1., 1.)


def _family():
    contacts = tuple(((0, (0, i)), Contact(0.)) for i in (1, 2))
    return Family(_profile(-.25), _profile(.75), 48000, contacts)


def test_retry_from_clean_opening(native_lib, scene):
    data = _data()
    # Each normal force is 1 N. Allow 5 microjoules per interaction.
    for name in ("relative_velocity_m_s", "post_relative_velocity_m_s"):
        data[name][:, 2] = 5.e-6 / DT
    family = _family()
    scenes = {0: _mics(scene)}

    def run(model):
        return _trial(native_lib, scenes, family=model, data=data)

    for x in (-.25, .25, .75):
        with pytest.raises(Infeasible):
            run(replace(family, first=_profile(x), second=_profile(x)))
    accepted = run(family)
    assert accepted.fraction > 0
    assert accepted.fraction < .5
    a = accepted.fraction
    blend = (1 - a) * np.array(family.first) + a * np.array(family.second)
    expected = run(replace(family, first=tuple(blend), second=tuple(blend)))
    _same_result(accepted, expected)


def _same_result(accepted, expected):
    assert accepted.state == expected.state
    key, = accepted.drives
    for event, load in accepted.drives[key].items():
        np.testing.assert_array_equal(load, expected.drives[key][event])
    for mic, pressure in accepted.pressure.items():
        np.testing.assert_array_equal(pressure, expected.pressure[mic])


def test_two_worlds_decay_and_readouts(native_lib, scene):
    active = _mics(scene)
    scenes = {0: active, 1: active}
    first = _trial(native_lib, scenes)
    reference = _trial(native_lib, {0: scene, 1: scene})
    assert first.state == reference.state
    assert not first.audio
    assert first.drives.keys() == reference.drives.keys()
    assert len(first.drives) == 1
    assert len(first.pressure) == 4
    assert not np.any(first.pressure[1, "near"])
    assert not np.any(first.pressure[1, "far"])
    assert np.any(first.pressure[0, "near"] != first.pressure[0, "far"])
    _check_pressure(first, active)
    second = _trial(native_lib, scenes, previous=first)
    assert not second.drives
    assert np.any(second.pressure[0, "near"])
    assert np.any(second.pressure[0, "far"])
    assert not np.any(second.pressure[1, "near"])
    assert second.state == _trial(
        native_lib, {0: scene, 1: scene}, previous=reference).state


def test_invalid_model_or_receiver(native_lib, scene):
    with pytest.raises(ValueError, match="48 kHz"):
        _trial(native_lib, {0: scene}, family=replace(_family(),
                                                     sample_rate=24000))
    parent = MicrophoneSpec("attached", parent_id="robot")
    with pytest.raises(ValueError, match="stationary"):
        _trial(native_lib, {0: replace(scene, microphones=(parent,))})
    first = _trial(native_lib, {0: scene})
    with pytest.raises(ValueError, match="stationary"):
        _trial(native_lib, {0: _mics(scene)}, previous=first)
    with pytest.raises(ValueError, match="without current"):
        _trial(native_lib, {0: scene}, previous=first, family=_family())


def _check_pressure(first, scene):
    key, = first.drives
    compiled = first.basis[key]
    bank = compiled.bank
    force = sum(d.normal + d.friction for d in first.drives[key].values())
    motion = np.array([_velocity(f, t, drive)
                       for f, t, drive in zip(bank.frequency_hz,
                                              bank.rt60_s, force)])
    for spec in scene.microphones:
        taps = arrivals(compiled.radiation_source, spec.pose.position,
                        bank.rt60_s)
        actual = first.pressure[0, spec.id]
        assert not np.any(actual[:min(taps)])
        expected = sum(g.conj() @ motion[:, -1 - d] for d, g in taps.items())
        assert actual[-1] == pytest.approx(expected.real, abs=1e-14,
                                           rel=1e-12)


def _velocity(frequency, decay, drive):
    a, transition, impulse = _state_matrices((frequency, decay), SR)
    state = np.zeros(2)
    motion = np.zeros(len(drive), complex)
    for i, force in enumerate(drive):
        acceleration = a[1] @ state + force
        motion[i] = state[1] + 1j * acceleration / (2 * np.pi * frequency)
        state = transition @ state + impulse * force
    return motion


def test_last_receiver_divergence_aborts(native_lib, scene, monkeypatch):
    first = _trial(native_lib, {0: _mics(scene)})
    key, = first.drives
    prior = first.measurement.terminal[key].copy()
    original = NativeBatch.run

    def corrupt(self, jobs, **kwargs):
        items = list(jobs)
        statuses = original(self, items, **kwargs)
        if hasattr(items[-1], "_final_v"):
            items[-1]._final_v[0] += 1.
        return statuses

    monkeypatch.setattr(NativeBatch, "run", corrupt)
    with pytest.raises(ValueError, match="diverged"):
        _trial(native_lib, {0: _mics(scene)}, previous=first)
    np.testing.assert_array_equal(first.measurement.terminal[key], prior)
