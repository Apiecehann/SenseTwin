"""Shared excitation duration and source reset-mask boundary tests."""
from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sensetwin.sim.audio.excitation import (  # noqa: E402
    normalize_duration,
    resolve_excitation_config,
)
from sensetwin.sim.audio.materials import (  # noqa: E402
    material_spectrum,
    mel_center_freqs,
)
from sensetwin.sim.audio.source import AudioSourceSimulator  # noqa: E402


@pytest.mark.parametrize(
    "value,expected",
    [
        (float("nan"), 1.0 / 30.0),
        (float("inf"), 0.25),
        (float("-inf"), 1.0e-4),
        (0.0, 1.0e-4),
        (1.0, 0.25),
        (0.02, 0.02),
    ],
)
def test_source_duration_uses_shared_finite_boundaries(value, expected):
    sim = AudioSourceSimulator(1, n_mels=4, device="cpu")
    pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    force = torch.ones(1)
    speed = torch.ones(1)
    first = sim.update(force, speed, value, pose, 0)
    first_energy = first.energy.clone()
    second = sim.update(force, speed, value, pose, 1)
    _, decay = material_spectrum(mel_center_freqs(4), sim.material)
    expected_energy = first_energy * math.exp(-decay * expected) + 0.30
    torch.testing.assert_close(
        second.energy, expected_energy, rtol=2.0e-5, atol=2.0e-6
    )


def test_duration_normalization_preserves_backend_dtype():
    values = np.array([np.nan, np.inf, -np.inf, 0.0], dtype=np.float32)
    actual = normalize_duration(values, np)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(
        actual, np.array([1 / 30, 0.25, 1e-4, 1e-4], dtype=np.float32)
    )
    tensor = torch.from_numpy(values)
    assert normalize_duration(tensor, torch).dtype == torch.float32


def test_source_accumulates_reset_mask_and_empty_reset_is_noop():
    sim = AudioSourceSimulator(3, n_mels=4, device="cpu")
    first = torch.tensor([True, False, False])
    second = torch.tensor([False, True, False])
    sim.reset(first)
    sim.reset(second)
    sim.reset(torch.zeros(3, dtype=torch.bool))
    assert torch.equal(sim.consume_reset_mask(), first | second)
    generation = sim.generation
    sim.reset(torch.zeros(3, dtype=torch.bool))
    assert sim.generation == generation
    assert not sim.consume_reset_mask().any()


def test_optional_excitation_config_resolves_each_field_independently():
    assert resolve_excitation_config(
        None, None, "wood_2", 0.4
    ) == ("wood_2", 0.4)
    assert resolve_excitation_config(
        "metal_2", None, "wood_2", 0.4
    ) == ("metal_2", 0.4)
    assert resolve_excitation_config(
        None, 0.8, "wood_2", 0.4
    ) == ("wood_2", 0.8)
