"""One nonlinear contact must see even weakly radiating body modes."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from fixtures import make_renderer
from test_lugre_warp import (
    AUDIO_ATOL, AUDIO_RTOL, PARAMS, _assert_parity, _gpu, _host,
    _tracks, cuda_runtime, oracle,
)
from test_sdt_batch import _BatchSpy
from sensetwin.sensors.audio.online_pbr import contact_renderer
from sensetwin.sensors.audio.pbr_engine.render import sdt_batch
from sensetwin.sensors.audio.pbr_engine.render.joint import mechanisms


def _bank(count=257):
    return np.column_stack((
        np.linspace(240., 3700., count), np.full(count, 0.1),
        np.linspace(0.3, 0.8, count), np.linspace(1., 0.5, count)))


def test_joint_submits_one_complete_bank(monkeypatch):
    renderer = make_renderer()
    renderer.native_batch = _BatchSpy()
    renderer._mount_pressure = lambda velocity, *_: velocity
    monkeypatch.setattr(mechanisms, "project_source", lambda y, *_: y)
    slip, normal = _tracks("separation", 512)
    freq, rt60, mass, gains = _bank().T
    bank = SimpleNamespace(
        frequency_hz=freq, rt60_s=rt60, mass_kg=mass,
        per_event_pickup_gains=-gains[None, :],
        radiation_magnitude=np.zeros_like(gains))
    obs = SimpleNamespace(
        specimen_dims_m=None, support_dims_m=None, slip_speed_48k=slip,
        contact_mu=0.2, seed=7)
    state = SimpleNamespace(
        bank=bank, obs=obs, sub="bearing", y=np.zeros_like(slip))
    mechanisms._render_joint_lugre(
        renderer, state, "steel", None, 0.1, 0.01, normal)
    (job,), = renderer.native_batch.calls
    data = job.data.lugre
    assert data.n_modes == len(gains)
    actual = np.ctypeslib.as_array(data.gains, shape=gains.shape)
    np.testing.assert_array_equal(actual, gains)


def _energy(modes, state):
    omega = 2 * np.pi * modes[:, 0]
    return 0.5 * modes[:, 2] * (
        (omega * state[1:, 0])**2 + state[1:, 2]**2)


def test_large_bank_permutation_and_work(cuda_runtime):
    torch, _ = cuda_runtime
    tracks = _tracks("separation", 512)
    modes = _bank()
    audio, state, scalars = _host(_gpu(torch, *tracks, modes))
    energy = _energy(modes, state)
    assert np.all(energy > 0.0)
    order = np.random.default_rng(32).permutation(len(modes))
    result = _host(_gpu(torch, *tracks, modes[order]))
    rows = np.r_[0, 1 + order]
    _assert_parity((audio, state[rows], scalars), result)
    reduced = _host(_gpu(torch, *tracks, modes[:128]))
    assert not np.allclose(reduced[0], audio, rtol=1e-3, atol=1e-12)
    assert not np.isclose(energy.sum(), _energy(modes[:128], reduced[1]).sum(),
                          rtol=1e-3, atol=0)


@pytest.mark.parametrize("count", [129, 257])
def test_large_bank_sdt_state_and_energy(cuda_runtime, oracle, count):
    torch, _ = cuda_runtime
    tracks = _tracks("separation", 512)
    modes = _bank(count)
    params = np.array(list(PARAMS.values()))
    expected = oracle(*tracks, modes, params, 48000.)
    actual = _host(_gpu(torch, *tracks, modes))
    _assert_parity(expected, actual)
    np.testing.assert_allclose(
        _energy(modes, actual[1]), _energy(modes, expected[1]),
        rtol=1e-9, atol=1e-20)


def _guide_work(velocity, history):
    # Invert the loaded contact's quasi-static filter to recover the
    # force on the guide before the mounting path removes its DC part.
    alpha = -np.expm1(-1 / (0.004 * 48000))
    force = history[:-1] + np.diff(history) / alpha
    return -np.dot(force, velocity) / 48000


def test_large_bank_guide_work(cuda_runtime, oracle):
    torch, _ = cuda_runtime
    modes = _bank()
    velocity = np.linspace(0.02, 0.24, 32)
    params = np.array(list(PARAMS.values()))
    native, warp = [0.], [0.]
    checkpoint, device = (None, None), None
    for speed in velocity:
        tracks = np.array([speed]), np.array([2.])
        _, state, scalars = oracle(*tracks, modes, params, 48000., *checkpoint)
        checkpoint = state, scalars
        native.append(scalars[2])
        device = _gpu(torch, *tracks, modes, initial=device).state
        warp.append(device.scalars[2].item())
    expected = _guide_work(velocity, np.array(native))
    assert expected > 0
    np.testing.assert_allclose(
        _guide_work(velocity, np.array(warp)), expected, rtol=1e-10, atol=0)


def test_large_bank_native_bridge(cuda_runtime):
    if not os.getenv("SENSETWIN_PBR_SDT_LIBRARY"):
        pytest.skip("requires the SDT-enabled production bridge")
    torch, _ = cuda_runtime
    slip, load = _tracks("separation", 512)
    modes = _bank()
    expected = _host(_gpu(torch, slip, load, modes))[0]
    renderer = contact_renderer()
    for bank in (modes, modes[::-1]):
        freq, rt60, mass, gains = np.ascontiguousarray(bank.T)
        fields = dict(
            PARAMS, frequency_hz=freq, rt60_s=rt60, modal_mass_kg=mass,
            gains=gains, n_modes=len(bank), seed=7, slip_vel_m_s=slip,
            normal_force_n=load)
        actual = sdt_batch.lugre(renderer, fields, np.zeros_like(slip))
        np.testing.assert_allclose(
            actual, expected, rtol=AUDIO_RTOL, atol=AUDIO_ATOL)
