"""Device-only robot speed fallback and lane-local history regressions."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from sensetwin.envs.audio_source import (  # noqa: E402
    _DeviceAudioInputs,
    reset_audio_source,
)

_DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA unavailable"
        ),
    ),
]


def _adapter(device, *, positions=True, velocities=True):
    data = _robot_data(device, positions, velocities)
    env = SimpleNamespace(
        num_envs=2,
        cfg=SimpleNamespace(
            sim=SimpleNamespace(dt=0.02), decimation=1
        ),
        scene={"robot": SimpleNamespace(data=data)},
    )
    adapter = _DeviceAudioInputs(env, SimpleNamespace(), _target(device))
    return adapter, data


def _robot_data(device, positions, velocities):
    data = SimpleNamespace()
    if positions:
        data.body_link_pos_w = torch.zeros(
            (2, 1, 3), dtype=torch.float32, device=device
        )
    if velocities:
        data.body_link_lin_vel_w = torch.zeros(
            (2, 1, 3), dtype=torch.float32, device=device
        )
    return data


def _target(device):
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return target


@pytest.mark.parametrize("device", _DEVICES)
def test_zero_velocity_uses_moving_body_positions(device):
    adapter, data = _adapter(device)
    torch.testing.assert_close(adapter._speed(), torch.zeros(2, device=device))
    data.body_link_pos_w[:, 0, 0] = 0.04
    torch.testing.assert_close(
        adapter._speed(), torch.full((2,), 2.0, device=device)
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_nonzero_velocity_wins_and_position_history_advances(device):
    adapter, data = _adapter(device)
    adapter._speed()
    data.body_link_pos_w[:, 0, 0] = 0.04
    data.body_link_lin_vel_w[:] = torch.tensor(
        [3.0, 4.0, 0.0], device=device
    )
    torch.testing.assert_close(
        adapter._speed(), torch.full((2,), 5.0, device=device)
    )
    data.body_link_lin_vel_w.zero_()
    data.body_link_pos_w[:, 0, 0] += 0.02
    torch.testing.assert_close(
        adapter._speed(), torch.full((2,), 1.0, device=device)
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_missing_positions_preserves_velocity_result(device):
    adapter, data = _adapter(device, positions=False)
    data.body_link_lin_vel_w[:] = torch.tensor(
        [3.0, 4.0, 0.0], device=device
    )
    torch.testing.assert_close(
        adapter._speed(), torch.full((2,), 5.0, device=device)
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_partial_history_reset_is_lane_local_without_host_reads(
    monkeypatch, device
):
    adapter, data = _adapter(device)
    adapter._speed()
    data.body_link_pos_w[:, 0, 0] = 0.04
    adapter._speed()
    runtime = SimpleNamespace(
        source=SimpleNamespace(device=adapter.device),
        reset=lambda selected: None,
    )
    adapter.env._audio_source_runtime = runtime
    adapter.env._audio_source_adapter = adapter
    env_ids = torch.tensor([0], device=device)

    def forbidden(*args, **kwargs):
        pytest.fail("device speed fallback performed a host read")

    with monkeypatch.context() as patch:
        for name in ("cpu", "numpy", "item", "__bool__"):
            patch.setattr(torch.Tensor, name, forbidden)
        reset_audio_source(adapter.env, env_ids)
        data.body_link_pos_w[:, 0, 0] += 0.04
        speed = adapter._speed()
        data.body_link_pos_w[:, 0, 0] += 0.02
        following = adapter._speed()
    torch.testing.assert_close(
        speed, torch.tensor([0.0, 2.0], device=device)
    )
    torch.testing.assert_close(
        following, torch.tensor([1.0, 1.0], device=device)
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_zero_velocity_fallback_never_reads_cuda_on_host(monkeypatch, device):
    adapter, data = _adapter(device)
    adapter._speed()
    data.body_link_pos_w[:, 0, 0] = 0.04

    def forbidden(*args, **kwargs):
        pytest.fail("device speed fallback performed a host read")

    with monkeypatch.context() as patch:
        for name in ("cpu", "numpy", "item", "__bool__"):
            patch.setattr(torch.Tensor, name, forbidden)
        speed = adapter._speed()
    torch.testing.assert_close(
        speed, torch.full((2,), 2.0, device=device)
    )
