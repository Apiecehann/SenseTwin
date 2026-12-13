"""FP64 CUDA parity against the explicit authoritative SDT C snapshot."""
from __future__ import annotations

from contextlib import contextmanager
import shutil

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import lugre_warp

from lugre_oracle import build_oracle

PARAMS = {
    "k_static": 0.8, "k_dynamic": 0.4, "stribeck_vel": 0.1,
    "break_away": 0.2, "bristle_stiffness": 1000.0,
    "bristle_dissipation": 10.0, "viscosity": 1.0, "noisiness": 0.0,
}
MODES = np.array([[300.0, 0.2, 1.0, 1.0], [730.0, 0.08, 0.4, 0.6]])
AUDIO_RTOL, AUDIO_ATOL = 5.0e-12, 5.0e-14
STATE_RTOL, STATE_ATOL = 5.0e-12, 5.0e-13
SCALAR_RTOL, SCALAR_ATOL = 2.0e-10, 2.0e-8
# Contact energy subtracts large resonator energies; libm/GPU rounding is
# amplified by that cancellation even while audio and modal state agree.
ENERGY_RTOL, ENERGY_ATOL = 1.0e-8, 1.0e-6


@pytest.fixture(scope="session")
def cuda_runtime():
    warp = pytest.importorskip("warp")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or warp.get_cuda_device_count() < 1:
        pytest.skip("LuGre Warp parity requires CUDA")
    return torch, warp


@pytest.fixture(scope="session")
def oracle():
    built, build = build_oracle()
    try:
        yield built
    finally:
        built.close()
        shutil.rmtree(build)


def _stick_slip(time, count):
    slip = np.where(time < 0.02, 0.0, 0.4 * np.sin(2 * np.pi * 3 * time))
    return slip, np.full(count, 2.0)


def _stribeck(time, count):
    slip = np.geomspace(1.0e-5, 2.0, count)
    slip[count // 2:] *= -1.0
    return slip, np.full(count, 1.5)


def _separation(time, count):
    slip = 0.2 * np.sin(2 * np.pi * 7 * time)
    normal = np.full(count, 2.0)
    normal[300:320] = 0.0
    normal[320:340] = -1.0
    normal[340:360] = 1.0e-8
    normal[360:380] = 1.0e-7
    normal[380:400] = 1.0001e-7
    return slip, normal


def _zero_normal(time, count):
    return np.zeros(count), np.zeros(count)


def _nonfinite_raw(time, count):
    return np.full(count, 1.0e308), np.full(count, 1.0e308)


_TRACKS = {
    "stick_slip": _stick_slip, "stribeck": _stribeck,
    "separation": _separation, "zero_normal": _zero_normal,
    "nonfinite_raw": _nonfinite_raw,
}


def _tracks(case, count=2048):
    time = np.arange(count, dtype=np.float64) / 48000.0
    return _TRACKS[case](time, count)


def _gpu(torch, slip, normal, modes=MODES, params=PARAMS, rate=48000.0,
         initial=None):
    arrays = [torch.as_tensor(value, dtype=torch.float64, device="cuda")
              for value in (slip, normal, modes)]
    return lugre_warp.lugre_voice_device(*arrays, params, rate, initial)


def _host(result):
    return (result.audio.cpu().numpy(), result.state.resonators.cpu().numpy(),
            result.state.scalars.cpu().numpy())


def _assert_parity(expected, actual):
    for reference, value, rtol, atol in (
        (expected[0], actual[0], AUDIO_RTOL, AUDIO_ATOL),
        (expected[1], actual[1], STATE_RTOL, STATE_ATOL),
    ):
        assert np.isfinite(value).all()
        np.testing.assert_allclose(value, reference, rtol=rtol, atol=atol)
    for index, rtol, atol in ((0, SCALAR_RTOL, SCALAR_ATOL),
                              (1, ENERGY_RTOL, ENERGY_ATOL),
                              (2, SCALAR_RTOL, SCALAR_ATOL),
                              (3, SCALAR_RTOL, SCALAR_ATOL),
                              (4, SCALAR_RTOL, SCALAR_ATOL)):
        np.testing.assert_allclose(actual[2][index], expected[2][index],
                                   rtol=rtol, atol=atol)


@pytest.mark.parametrize("case", ["stick_slip", "stribeck", "separation",
                                  "zero_normal", "nonfinite_raw"])
def test_compiled_sdt_parity(cuda_runtime, oracle, case):
    torch, _ = cuda_runtime
    slip, normal = _tracks(case)
    expected = oracle(slip, normal, MODES, np.array(list(PARAMS.values())),
                      48000.0)
    _assert_parity(expected, _host(_gpu(torch, slip, normal)))


def test_frictionless_silence(cuda_runtime):
    torch, _ = cuda_runtime
    params = dict(PARAMS, k_static=0.0, k_dynamic=0.0)
    slip, normal = _tracks("stick_slip")
    result = _gpu(torch, slip, normal, params=params)
    audio, state, scalars = _host(result)
    assert np.count_nonzero(audio) == 0
    assert np.count_nonzero(state) == 0
    assert np.count_nonzero(scalars) == 0


def test_native_parameter_and_mode_clamps(cuda_runtime, oracle):
    torch, _ = cuda_runtime
    params = dict(PARAMS, k_static=2.0, k_dynamic=3.0, stribeck_vel=0.0,
                  break_away=0.0, bristle_stiffness=0.0,
                  bristle_dissipation=0.0, viscosity=-1.0)
    modes = np.array([[1.0, 1.0e-9, 1.0e-9, -1.0],
                      [1.0e7, 10.0, 100.0, 2.0]])
    slip, normal = _tracks("stick_slip", 512)
    expected = oracle(slip, normal, modes, np.array(list(params.values())),
                      48000.0)
    _assert_parity(expected, _host(_gpu(torch, slip, normal, modes, params)))


def test_checkpoint_continuity_matches_sdt(cuda_runtime, oracle):
    torch, _ = cuda_runtime
    slip, normal = _tracks("separation", 1024)
    split = 377
    chunks = []
    state = None
    host_state = None
    expected_audio = []
    for start, stop in ((0, split), (split, len(slip))):
        part = slip[start:stop], normal[start:stop]
        result = _gpu(torch, *part, initial=state)
        audio, resonators, scalars = _host(result)
        initial = (None, None) if host_state is None else host_state
        expected = oracle(*part, MODES, np.array(list(PARAMS.values())),
                          48000.0, initial[0], initial[1])
        _assert_parity(expected, (audio, resonators, scalars))
        state = lugre_warp.LugreState(result.state.resonators,
                                      result.state.scalars)
        host_state = resonators, scalars
        chunks.append(audio)
        expected_audio.append(expected[0])
    full = _host(_gpu(torch, slip, normal))
    np.testing.assert_allclose(np.concatenate(chunks), full[0],
                               rtol=AUDIO_RTOL, atol=AUDIO_ATOL)
    np.testing.assert_allclose(full[0], np.concatenate(expected_audio),
                               rtol=AUDIO_RTOL, atol=AUDIO_ATOL)
    np.testing.assert_allclose(state.resonators.cpu().numpy(), full[1],
                               rtol=STATE_RTOL, atol=STATE_ATOL)
    np.testing.assert_allclose(state.scalars.cpu().numpy(), full[2],
                               rtol=SCALAR_RTOL, atol=SCALAR_ATOL)


@contextmanager
def _forbid_transfer(monkeypatch, torch, warp):
    def forbidden(*args, **kwargs):
        raise AssertionError("device primitive transferred or synchronized")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", forbidden)
        patch.setattr(torch.Tensor, "numpy", forbidden)
        patch.setattr(torch.Tensor, "item", forbidden)
        patch.setattr(torch.cuda, "synchronize", forbidden)
        patch.setattr(warp, "synchronize", forbidden)
        patch.setattr(warp, "synchronize_stream", forbidden)
        patch.setattr(warp, "synchronize_device", forbidden)
        yield


def test_current_stream_without_host_tensor_reads(cuda_runtime, monkeypatch):
    torch, warp = cuda_runtime
    slip, normal = _tracks("stick_slip", 64)
    arrays = [torch.as_tensor(value, dtype=torch.float64, device="cuda")
              for value in (slip, normal, MODES)]
    stream = torch.cuda.Stream(device=arrays[0].device)
    launches = []
    original = warp.launch

    def record(kernel, **kwargs):
        current = warp.get_stream("cuda:0")
        expected = warp.stream_from_torch(stream)
        assert current.cuda_stream == expected.cuda_stream
        launches.append((kernel.key, kwargs["dim"]))
        return original(kernel, **kwargs)

    with torch.cuda.stream(stream):
        with _forbid_transfer(monkeypatch, torch, warp):
            monkeypatch.setattr(warp, "launch", record)
            lugre_warp.lugre_voice_device(*arrays, PARAMS, 48000.0)
    assert launches == [("lugre_voice", 1)]


@pytest.mark.parametrize("change", [
    {"noisiness": 0.1}, {"k_static": -0.1}, {"k_dynamic": -0.1},
    {"stribeck_vel": float("nan")},
])
def test_reject_invalid_friction_parameters(cuda_runtime, change):
    torch, _ = cuda_runtime
    slip, normal = _tracks("stick_slip", 8)
    params = dict(PARAMS, **change)
    with pytest.raises(ValueError):
        _gpu(torch, slip, normal, params=params)


@pytest.mark.parametrize("rate", [999.0, 1.0e7 + 1.0, float("inf")])
def test_reject_invalid_sample_rate(cuda_runtime, rate):
    torch, _ = cuda_runtime
    slip, normal = _tracks("stick_slip", 8)
    with pytest.raises(ValueError):
        _gpu(torch, slip, normal, rate=rate)


@pytest.mark.parametrize("count", [0, 129])
def test_reject_invalid_mode_count(cuda_runtime, count):
    torch, _ = cuda_runtime
    slip, normal = _tracks("stick_slip", 8)
    modes = np.repeat(MODES[:1], count, axis=0)
    with pytest.raises(ValueError):
        _gpu(torch, slip, normal, modes=modes)


def test_reject_mismatched_lengths(cuda_runtime):
    torch, _ = cuda_runtime
    slip, normal = _tracks("stick_slip", 8)
    with pytest.raises(ValueError):
        _gpu(torch, slip, normal[:-1])


def test_reject_non_fp64_tensor(cuda_runtime):
    torch, _ = cuda_runtime
    slip, normal = _tracks("stick_slip", 8)
    tensors = [torch.as_tensor(value, dtype=torch.float32, device="cuda")
               for value in (slip, normal, MODES)]
    with pytest.raises(ValueError):
        lugre_warp.lugre_voice_device(*tensors, PARAMS, 48000.0)
