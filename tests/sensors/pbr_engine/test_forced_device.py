"""Small-data GPU friction parity, transaction and fallback contracts."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from test_native_parity import _library, native_lib  # noqa: F401
import test_friction_parallel as parallel_tests
import test_friction_render as render_tests
from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine import physics
from sensetwin.sensors.audio.pbr_engine.physics import radiation_geometry_warp
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import pose_track
from sensetwin.sensors.audio.pbr_engine.render import forced_device as device
from sensetwin.sensors.audio.pbr_engine.render import friction_batch
from sensetwin.sensors.audio.pbr_engine.render import friction as friction_path
from sensetwin.sensors.audio.pbr_engine.render import listener as listener_api
from sensetwin.sensors.audio.pbr_engine.render import windows
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.friction_prepared import (
    FrictionRenderError, prepare_friction_source,
)

ListenerContext = listener_api.ListenerContext
active_listener = listener_api.active_listener

@pytest.fixture
def cuda_runtime():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    warp = pytest.importorskip("warp")
    if warp.get_cuda_device_count() < 1:
        pytest.skip("Warp has no CUDA device")
    return torch, warp
def _case(n=512):
    frequencies = np.array([220.0, 530.0])
    aperture = physics.radiation.SurfaceAperture(
        np.array([[0., 0., 0.], [.02, -.01, .01], [-.01, .02, 0.]]),
        np.array([.4, -.1, .5]),
        [(float(value), 1.) for value in frequencies],
        lambda index, points: (index + 1.) * (1. + points[:, 0]))
    block = np.array([[1. + .2j, -.3 + .1j], [.4 - .2j, .8 + .3j]])
    base = physics.listener.AssemblyRadiationSource(
        (aperture,), {}, (block,), frequencies, (np.zeros(2),),
        (None,), 2, np.array([.7, 1.2]))
    angles = np.arange(n) / 80.
    poses = pose_track(np.column_stack((
        np.linspace(0., .006, n), .001 * np.sin(np.arange(n) / 40.),
        np.zeros(n), np.sin(angles / 2.),
        np.zeros(n), np.zeros(n), np.cos(angles / 2.))))
    positions = np.column_stack((
        .24 + .002 * np.sin(np.arange(n) / 50.), np.zeros(n),
        np.full(n, .03)))
    listener = ListenerContext(
        SimpleNamespace(id="mic"), positions,
        np.tile((0., 0., 0., 1.), (n, 1)), True)
    source = physics.posed_radiation.PosedRadiationSource(base, poses)
    bank = ModalBank(
        frequencies, np.array([.004, .006]), np.ones(2),
        np.array([.2 + .1j, -.1 + .05j]), np.zeros((0, 2)),
        ("a", "b"), np.array([.01, .02]), radiation_source=source)
    drive = np.zeros((2, 192))
    drive[:, 8:96] = np.sin(np.linspace(0., np.pi, 88))
    drive[1] *= -.4
    return SimpleNamespace(
        bank=bank, drive=drive, offset=64, n=n, listener=listener)

def _cpu_reference(case):
    bank, drive, offset = case.bank, case.drive, case.offset
    start, stop, margin = friction_path._bank_window(
        bank, drive, offset, case.n)
    first, _ = windows.geometry_span(start, stop, margin, case.n)
    local = windows.bank_window(bank, first, stop, offset)
    context = windows.listener_window(case.listener, first, stop)
    source = local.radiation_source
    surface = device._single_surface(
        source.base.apertures[0], source.base.frequencies)
    times = np.arange(stop - first) / SR
    receiver_at = windows.receiver_sampler(context)
    geometry = device._TrackGeometry(
        source.poses[0], times, receiver_at(times), SR)
    distance = radiation_geometry_warp.cpu_tracked_distance(
        surface.points, context.positions, times, receiver_at, SR, geometry)
    real, imag, delay = _cpu_gain(local, surface, distance)
    trim = start - first
    real, imag, delay = real[:, trim:], imag[:, trim:], delay[:, trim:]
    forcing = friction_path._local_drive(drive, offset, start, stop)
    velocity, accel = _cpu_forced(bank, forcing)
    values = _cpu_delayed(real, imag, velocity, accel, delay)
    audio = np.zeros(case.n)
    audio[start:stop] = values
    return audio

def _cpu_gain(bank, surface, distance):
    source = bank.radiation_source
    kernel = physics.radiation_kernel.propagation_kernel(
        distance.T[None], source.base.frequencies[:, None, None],
        physics.radiation_kernel.ABSOLUTE_PHASE)
    track = np.einsum("ftn,n,cn->ftc", kernel, surface.weights, surface.modes)
    factor = surface.prefactor * source.base.frequencies
    block = source.base.blocks[0] * factor[:, None]
    gain = np.einsum("ftc,fc->tc", track, block) * source.base.scale
    magnitude = np.abs(surface.weights)
    total = magnitude.sum()
    mean = ((distance * magnitude[:, None]).sum(axis=0) / total
            if total > np.finfo(float).eps else distance.min(axis=0))
    delay = np.broadcast_to(mean * SR / C_AIR, gain.T.shape)
    return gain.real.T, gain.imag.T, delay

def _cpu_forced(bank, forcing):
    coefficients = physics.modal_forced_coefficients.forced_coefficients(
        device._native_modes(bank), SR)
    velocity, accel = np.zeros_like(forcing), np.zeros_like(forcing)
    for mode, row in enumerate(coefficients):
        q = v = 0.
        a00, a01, a10, a11, iq, iv, omega, gamma = row
        for sample, force in enumerate(forcing[mode]):
            q, v = a00*q + a01*v + iq*force, a10*q + a11*v + iv*force
            velocity[mode, sample] = v
            accel[mode, sample] = (force - 2.*gamma*v - omega**2*q) / omega
    return velocity, accel
def _cpu_delayed(real, imag, velocity, accel, delay):
    samples = velocity.shape[1]
    axis = np.arange(samples)
    out = np.zeros(samples)
    for mode in range(velocity.shape[0]):
        source = axis - delay[mode]
        valid = source >= 0.
        left = np.floor(source[valid]).astype(int)
        fraction = source[valid] - left
        right = np.minimum(left + 1, samples - 1)
        v = velocity[mode, left] * (1. - fraction)
        a = accel[mode, left] * (1. - fraction)
        v += velocity[mode, right] * fraction
        a += accel[mode, right] * fraction
        out[valid] += real[mode, valid]*v + imag[mode, valid]*a
    return out
def test_compiled_fixed_and_moving_banks_match_cpu(cuda_runtime, monkeypatch):
    monkeypatch.setattr(
        render_tests, "_radiation", parallel_tests._aperture_radiation)
    renderer = render_tests._renderer(_library())
    source = render_tests.replace(
        render_tests._source(local=True), start_s=.02, end_s=.06,
        sample_times_s=(.02, .04))
    prepared = prepare_friction_source(
        renderer, render_tests._observation((source,)),
        plans=((0., .1, render_tests._cross_plan()),))
    banks = prepared.sources[0].banks
    assert len(banks) == 2
    listener = render_tests._listener()
    token = active_listener.set(listener)
    try:
        expected = np.zeros(prepared.n_samples)
        margins = []
        for item in banks:
            case = SimpleNamespace(
                bank=item.bank, drive=item.drive, offset=item.start,
                n=prepared.n_samples, listener=listener)
            window = device._windows(
                [(item.bank, item.drive, item.start)],
                prepared.n_samples, listener)[0]
            margins.append(window.start > window.first)
            assert len(window.source.poses[0]) == window.stop - window.first
            expected += _cpu_reference(case)
        assert any(margins)
        audio = np.zeros(prepared.n_samples)
        friction_batch.render_prepared(renderer, prepared, audio, device=True)
    finally:
        active_listener.reset(token)
    np.testing.assert_allclose(audio, expected, rtol=2e-12, atol=2e-14)
def test_zero_delay_matches_native_forced(cuda_runtime, native_lib,
                                         monkeypatch):
    torch, _ = cuda_runtime
    case = _case()
    real, imag = case.bank.radiation_gain.real, case.bank.radiation_gain.imag
    def gain(_surface, _frequencies, _block, _scale, distance, _rate):
        count = distance.distances.shape[1]
        values = (real[:, None], imag[:, None], np.zeros((2, 1)))
        return tuple(torch.as_tensor(
            value, dtype=torch.float64, device="cuda").expand(2, count)
            for value in values)

    monkeypatch.setattr(device, "component_gain_device", gain)
    def static_gains(*_args):
        assert real.shape == imag.shape == (len(case.bank.frequency_hz),)
        return real.copy(), imag.copy(), 0
    monkeypatch.setattr(friction_batch, "_window_gains", static_gains)
    token = active_listener.set(case.listener)
    try:
        actual, expected = np.zeros(case.n), np.zeros(case.n)
        plans = [(case.bank, case.drive, case.offset)]
        friction_batch.render_banks(
            None, plans, actual, case.n, device=True)
        renderer = SimpleNamespace(native_batch=NativeBatch(native_lib))
        friction_batch.render_banks(renderer, plans, expected, case.n)
    finally:
        active_listener.reset(token)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-14)
def _precommit_guard(monkeypatch, torch, warp):
    state = {"synced": False}
    cpu, numpy = torch.Tensor.cpu, torch.Tensor.numpy
    synchronize = torch.cuda.Stream.synchronize

    def transfer(name, function):
        def call(*args, **kwargs):
            if not state["synced"]:
                raise AssertionError(f"{name} before stream barrier")
            return function(*args, **kwargs)
        return call

    def synchronized(stream):
        state["synced"] = True
        return synchronize(stream)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("global synchronization is forbidden")

    monkeypatch.setattr(torch.Tensor, "cpu", transfer("D2H", cpu))
    monkeypatch.setattr(torch.Tensor, "numpy", transfer("D2H", numpy))
    monkeypatch.setattr(torch.cuda.Stream, "synchronize", synchronized)
    for owner, name in ((torch.cuda, "synchronize"),
                        (warp, "synchronize"), (warp, "synchronize_stream"),
                        (warp, "synchronize_device")):
        monkeypatch.setattr(owner, name, forbidden)

def test_one_explicit_stream_and_no_presync_transfer(cuda_runtime,
                                                     monkeypatch):
    torch, warp = cuda_runtime
    case = _case()
    stream = torch.cuda.Stream()
    launches, workers = [], set()
    original = warp.launch

    def launch(kernel, **kwargs):
        current = torch.cuda.current_stream().cuda_stream
        assert current != stream.cuda_stream
        workers.add(current)
        launches.append(kernel.key)
        return original(kernel, **kwargs)

    token = active_listener.set(case.listener)
    try:
        _precommit_guard(monkeypatch, torch, warp)
        monkeypatch.setattr(warp, "launch", launch)
        device.render_banks_device(
            [(case.bank, case.drive, case.offset)], np.zeros(case.n),
            case.n, stream=stream)
    finally:
        active_listener.reset(token)
    assert len(workers) == 1
    assert "moving_distances" in launches
    assert "forced_channels" in launches
    assert "reduce_mode_blocks" in launches
def test_nan_sentinel_is_atomic_without_fallback(cuda_runtime, monkeypatch):
    torch, _ = cuda_runtime
    case = _case()
    original = device.fused_modal_readout_delayed

    def invalid(*args):
        return torch.full_like(original(*args), np.nan)

    monkeypatch.setattr(device, "fused_modal_readout_delayed", invalid)
    monkeypatch.setattr(friction_batch, "_render_native",
                        lambda *_args: pytest.fail("silent CPU fallback"))
    audio = np.full(case.n, 7.)
    token = active_listener.set(case.listener)
    try:
        with pytest.raises(FrictionRenderError, match="finite"):
            friction_batch.render_banks(
                None, [(case.bank, case.drive, case.offset)], audio,
                case.n, device=True)
    finally:
        active_listener.reset(token)
    np.testing.assert_array_equal(audio, 7.)

@pytest.mark.parametrize("missing_cuda", [False, True])
def test_unsupported_falls_back_but_missing_cuda_is_diagnostic(
        monkeypatch, missing_cuda):
    torch = pytest.importorskip("torch")
    case = _case()
    bank = case.bank
    if missing_cuda:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    else:
        bank = SimpleNamespace(**{**bank.__dict__, "radiation_source": None})
    seen = []
    monkeypatch.setattr(friction_batch, "_render_native",
                        lambda _r, plans, _a, _n: seen.extend(plans))
    token = active_listener.set(case.listener)
    try:
        plans = iter([(bank, case.drive, case.offset)])
        if missing_cuda:
            with pytest.raises(
                    FrictionRenderError, match="backend=cuda device=cuda"):
                friction_batch.render_banks(
                    None, plans, np.zeros(case.n), case.n, device=True)
            assert not seen
        else:
            friction_batch.render_banks(
                None, plans, np.zeros(case.n), case.n, device=True)
    finally:
        active_listener.reset(token)
    assert seen == ([] if missing_cuda else [(bank, case.drive, case.offset)])
