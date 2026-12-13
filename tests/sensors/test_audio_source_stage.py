"""CPU/GPU and boundary tests for the optional audio source stage."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sensetwin.sensors.audio import audio_driver  # noqa: E402
from sensetwin.sim.audio import (  # noqa: E402
    AudioSourceFrame,
    AudioSourceSimulator,
    materials,
)

_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"
)


def _reference(force, speed, dt, prev_force, energy, material):
    force = np.maximum(
        0.0, np.nan_to_num(force, nan=0.0, posinf=0.0, neginf=0.0)
    )
    speed = np.maximum(
        0.0, np.nan_to_num(speed, nan=0.0, posinf=0.0, neginf=0.0)
    )
    dt = float(np.clip(dt, 1.0e-4, 0.25))
    rise = np.maximum(0.0, force - prev_force)
    impulse = np.where(
        rise > 0.65,
        np.clip(0.0025 * rise * (0.12 + speed), 1.0e-4, 0.5),
        0.0,
    ).astype(np.float32)
    activity = np.where(
        (force > 0.25) & (speed > 0.015),
        np.clip(force * speed / 1.5, 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    spectrum, decay = audio_driver.material_spectrum(
        audio_driver.mel_center_freqs(8), material
    )
    next_energy = energy * math.exp(-decay * dt) + impulse * 28.0
    next_energy = (next_energy + activity * 0.45).astype(np.float32)
    friction = np.linspace(0.2, 1.0, 8, dtype=np.float32)
    linear = np.maximum(
        1.0e-8,
        next_energy[:, None] * spectrum
        + friction * activity[:, None] * 0.35,
    )
    return force, speed, impulse, activity, next_energy, linear


def _sequence(device):
    sim = AudioSourceSimulator(3, n_mels=8, device=device)
    poses = torch.tensor(
        [[0, 0, 0, 0, 0, 0, 1], [1, 2, 3, 0, 0, 0, 1],
         [4, 5, 6, 0, 0, 0, 1]], dtype=torch.float32, device=device,
    )
    forces = ([1.0, 3.0, 0.0], [1.2, 2.0, 4.0], [0.0, 0.0, 0.0])
    speeds = ([0.2, 0.4, 0.0], [0.3, 0.1, 0.5], [0.0, 0.0, 0.0])
    durations = (1 / 30, 0.0, 1.0)
    frames = []
    for index, (force, speed, dt) in enumerate(
        zip(forces, speeds, durations)
    ):
        frame = sim.update(
            torch.tensor(force, dtype=torch.float32, device=device),
            torch.tensor(speed, dtype=torch.float32, device=device),
            dt, poses, index,
        )
        frames.append(tuple(
            getattr(frame, name).clone() for name in (
                "force", "speed", "impulse", "activity", "energy",
                "spectrum", "pose", "valid_mask",
            )
        ))
    return frames


def _assert_frame(frame, expected):
    names = ("force", "speed", "impulse", "activity", "energy", "spectrum")
    for name, reference in zip(names, expected):
        torch.testing.assert_close(
            getattr(frame, name), torch.from_numpy(reference),
            rtol=2.0e-5, atol=2.0e-6, check_device=False,
        )


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=_CUDA)]
)
def test_device_sequence_matches_numpy_reference(device) -> None:
    sim = AudioSourceSimulator(3, n_mels=8, device=device)
    pose = torch.tensor(
        [[0, 0, 0, 0, 0, 0, 1]] * 3,
        dtype=torch.float32, device=device,
    )
    force = np.array([1.0, 3.0, 0.0], dtype=np.float32)
    speed = np.array([0.2, 0.4, 0.0], dtype=np.float32)
    previous = np.zeros(3, dtype=np.float32)
    energy = np.zeros(3, dtype=np.float32)
    for step_id, dt in enumerate((1 / 30, 0.0, 1.0, 0.02)):
        expected = _reference(
            force, speed, dt, previous, energy, "plastic_hard_2"
        )
        frame = sim.update(
            torch.tensor(force, device=device),
            torch.tensor(speed, device=device), dt, pose, step_id,
        )
        _assert_frame(frame, expected)
        previous, energy = expected[0], expected[4]
        force = np.array([1.2, 2.0, 4.0], dtype=np.float32)
        speed = np.array([0.3, 0.1, 0.5], dtype=np.float32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cpu_and_cuda_frames_match() -> None:
    cpu_frames = _sequence("cpu")
    cuda_frames = _sequence("cuda")
    for cpu, cuda in zip(cpu_frames, cuda_frames):
        for left, right in zip(cpu, cuda):
            torch.testing.assert_close(
                left, right.cpu(), rtol=2.0e-5, atol=2.0e-6
            )


def test_nonfinite_negative_and_threshold_behavior() -> None:
    sim = AudioSourceSimulator(8, n_mels=8, device="cpu")
    force = np.array(
        [np.nan, np.inf, -np.inf, -2, 0.65, 0.66, 0.25, 2],
        dtype=np.float32,
    )
    speed = np.array(
        [np.nan, np.inf, -np.inf, -1, 1, 0, 0.015, 1],
        dtype=np.float32,
    )
    pose = torch.zeros((8, 7), dtype=torch.float32)
    pose[:, 6] = 1.0
    expected = _reference(
        force, speed, 0.25, np.zeros(8, np.float32),
        np.zeros(8, np.float32), "unknown_material",
    )
    frame = sim.update(
        torch.from_numpy(force), torch.from_numpy(speed),
        0.25, pose, 0,
    )
    _assert_frame(frame, expected)
    assert frame.impulse[4].item() == 0.0
    assert frame.impulse[5].item() == pytest.approx(0.000198, rel=1e-5)
    assert frame.activity[6].item() == 0.0
    assert frame.activity[7].item() == 1.0


def test_step_id_duplicate_does_not_advance() -> None:
    sim = AudioSourceSimulator(2, n_mels=8, device="cpu")
    pose = torch.zeros((2, 7), dtype=torch.float32)
    pose[:, 6] = 1.0
    first = sim.update(torch.ones(2), torch.ones(2), 0.02, pose, 7)
    names = ("force", "speed", "impulse", "activity", "energy",
             "spectrum", "pose", "valid_mask")
    snapshot = {name: getattr(first, name).clone() for name in names}
    previous = sim.prev_force.clone()
    energy = sim.energy.clone()
    duplicate = sim.update(
        torch.full((2,), 9.0), torch.full((2,), 8.0), 0.25, pose + 1, 7,
    )
    assert duplicate is first
    assert sim.generation == 0
    for name, value in snapshot.items():
        torch.testing.assert_close(getattr(first, name), value)
    torch.testing.assert_close(sim.prev_force, previous)
    torch.testing.assert_close(sim.energy, energy)
    second = sim.update(torch.zeros(2), torch.zeros(2), 0.02, pose, 8)
    assert second is first
    assert first.step_id == 8
    assert torch.count_nonzero(first.force) == 0


def test_partial_reset_preserves_other_lanes() -> None:
    sim = AudioSourceSimulator(3, n_mels=8, device="cpu")
    pose = torch.zeros((3, 7), dtype=torch.float32)
    pose[:, 6] = 1.0
    sim.update(torch.tensor([1.0, 2.0, 3.0]), torch.full((3,), 0.2),
               0.05, pose, 1)
    retained_force = sim.prev_force[1].clone()
    retained_energy = sim.energy[1].clone()
    mask = torch.tensor([True, False, True])
    sim.reset(mask)
    assert sim.generation == 1
    assert sim.frame.generation == 1
    assert sim.prev_force[1].item() == retained_force.item()
    assert sim.energy[1].item() == retained_energy.item()
    assert torch.count_nonzero(sim.prev_force[mask]) == 0
    assert torch.count_nonzero(sim.energy[mask]) == 0
    assert not sim.frame.valid_mask[mask].any()
    assert sim.frame.valid_mask[1]
    frame = sim.update(
        torch.tensor([4.0, 0.0, 5.0]), torch.full((3,), 0.1),
        0.05, pose, 2,
    )
    expected = _reference(
        np.array([4.0, 0.0, 5.0], np.float32),
        np.full(3, 0.1, np.float32), 0.05,
        np.array([0.0, 2.0, 0.0], np.float32),
        np.array([0.0, retained_energy.item(), 0.0], np.float32),
        "plastic_hard_2",
    )
    _assert_frame(frame, expected)


def test_shapes_dtype_device_and_no_host_reads(monkeypatch) -> None:
    sim = AudioSourceSimulator(2, n_mels=8, device="cpu")
    pose = torch.zeros((2, 7), dtype=torch.float32)
    pose[:, 6] = 1.0
    with monkeypatch.context() as patch:
        for name in ("cpu", "numpy", "item"):
            patch.setattr(
                torch.Tensor, name,
                lambda *args, **kwargs: pytest.fail("host read"),
            )
        frame = sim.update(
            torch.ones(2), torch.ones(2), 0.02, pose, 0,
            torch.tensor([True, False]),
        )
    assert isinstance(frame, AudioSourceFrame)
    assert frame.step_id == 0
    assert frame.generation == 0
    assert frame.valid_mask.dtype == torch.bool
    assert frame.valid_mask.tolist() == [True, False]
    for name in ("force", "speed", "impulse", "activity", "energy",
                 "spectrum", "pose"):
        value = getattr(frame, name)
        assert value.dtype == torch.float32
        assert value.device == sim.device
    assert frame.force.shape == (2,)
    assert frame.spectrum.shape == (2, 8)
    assert frame.pose.shape == (2, 7)
    assert torch.count_nonzero(frame.spectrum[1]) == 0


def test_nonfinite_pose_is_invalid_without_host_reads() -> None:
    sim = AudioSourceSimulator(2, n_mels=8, device="cpu")
    pose = torch.zeros((2, 7), dtype=torch.float32)
    pose[:, 6] = 1.0
    pose[0, 0] = torch.nan
    frame = sim.update(torch.ones(2), torch.ones(2), 0.02, pose, 0)
    assert frame.valid_mask.tolist() == [False, True]
    assert torch.isfinite(frame.pose).all()


def test_invalid_inputs_do_not_mutate_state() -> None:
    sim = AudioSourceSimulator(2, n_mels=8, device="cpu")
    pose = torch.zeros((2, 7), dtype=torch.float32)
    pose[:, 6] = 1.0
    sim.update(torch.ones(2), torch.ones(2), 0.02, pose, 0)
    previous = sim.prev_force.clone()
    energy = sim.energy.clone()
    cases = (
        (TypeError, torch.ones(2, dtype=torch.float64), torch.ones(2),
         0.02, pose, None),
        (ValueError, torch.ones(3), torch.ones(2), 0.02, pose, None),
        (ValueError, torch.ones(2), torch.ones(2), 0.02,
         torch.zeros((2, 3)), None),
        (TypeError, torch.ones(2), torch.ones(2), 0.02, pose,
         torch.ones(2)),
        (ValueError, torch.ones(2), torch.ones(2), 0.02, pose,
         torch.ones(3, dtype=torch.bool)),
    )
    for error, force, speed, dt, current_pose, mask in cases:
        with pytest.raises(error):
            sim.update(force, speed, dt, current_pose, 1, mask)
        torch.testing.assert_close(sim.prev_force, previous)
        torch.testing.assert_close(sim.energy, energy)
        assert sim.last_step_id == 0


def test_source_has_no_host_reads_ring_or_log_mel() -> None:
    path = Path("sensetwin/sim/audio/source.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = {
        node.attr for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
    }
    imports = {
        node.module for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert not any(name.startswith("sensetwin.sensors") for name in imports)
    assert not calls.intersection({"cpu", "numpy", "item"})
    assert "mel_ring" not in path.read_text(encoding="utf-8")
    assert "log10" not in path.read_text(encoding="utf-8")
    assert audio_driver.MATERIAL_PROFILES is materials.MATERIAL_PROFILES
    assert audio_driver.material_spectrum is materials.material_spectrum
    assert audio_driver.mel_center_freqs is materials.mel_center_freqs
