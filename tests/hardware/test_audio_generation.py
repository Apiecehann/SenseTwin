"""Physical modal invariants, causality, state isolation and pinned source adapters."""
import numpy as np
import pytest
import torch

from hardware.sensors.audio_modal import ModalStream
from hardware.sensors.audio_bubbles import FluidSoundAudio
from hardware.sensors.audio_pouring import PouringAudio


def test_modal_signal_matches_scalar_oscillator_and_stays_causal():
    stream = ModalStream([400., 900.], [10., 40.], sample_rate=8000, num_envs=2)
    wave = stream.render(800, [(80, 0, [1., -.5])]).numpy()
    t = np.arange(720)/8000
    expected = np.exp(-10*t)*np.sin(2*np.pi*400*t)-.5*np.exp(-40*t)*np.sin(2*np.pi*900*t)
    assert not wave[:, :80].any() and not wave[1].any()
    np.testing.assert_allclose(wave[0, 80:], expected, atol=2e-5)


def test_split_blocks_match_whole_and_reset_is_per_environment():
    whole = ModalStream([400.], [10.], sample_rate=8000, num_envs=2)
    chunks = ModalStream([400.], [10.], sample_rate=8000, num_envs=2)
    expected = whole.render(1600, [(0, 0, [1.]), (0, 1, [2.]), (950, 0, [.3])])
    first = chunks.render(800, [(0, 0, [1.]), (0, 1, [2.])])
    second = chunks.render(800, [(150, 0, [.3])])
    torch.testing.assert_close(torch.cat((first, second), dim=1), expected, atol=2e-5, rtol=2e-4)
    chunks.reset([0])
    tail = chunks.render(400)
    assert torch.count_nonzero(tail[0]) == 0 and torch.count_nonzero(tail[1]) > 0
    assert chunks.sample_cursor == 2000


def test_invalid_event_does_not_advance_stream():
    stream = ModalStream([400.], [10.], sample_rate=8000)
    for event in [(10, 0, [1.]), (-1, 0, [1.]), (0, 1, [1.]), (0, 0, [float('nan')])]:
        with pytest.raises(ValueError):
            stream.render(10, [event])
    assert stream.sample_cursor == 0 and not stream.state.any()
    with pytest.raises(ValueError, match='Nyquist'):
        ModalStream([4000.], [10.], sample_rate=8000)


def test_batched_start_impulses_match_sparse_events_and_validate_before_mutation():
    batch = ModalStream([400., 700.], [10., 15.], sample_rate=8000, num_envs=3)
    sparse = ModalStream([400., 700.], [10., 15.], sample_rate=8000, num_envs=3)
    gains = torch.tensor([[1., -.3], [0., 0.], [.5, 1.]])
    for _ in range(3):
        torch.testing.assert_close(batch.render_batch(400, gains),
            sparse.render(400, [(0, index, row) for index, row in enumerate(gains)]))
    state, cursor = batch.state.clone(), batch.sample_cursor
    for invalid in [torch.zeros(2, 2), torch.full((3, 2), float('nan'))]:
        with pytest.raises(ValueError):
            batch.render_batch(400, invalid)
    with pytest.raises(ValueError):
        batch.render_batch(0, gains)
    torch.testing.assert_close(batch.state, state)
    assert batch.sample_cursor == cursor


def test_empty_bubble_input_is_rejected_before_native_solver(tmp_path):
    executable = tmp_path/'solver'
    executable.touch()
    source = tmp_path/'bubbles.txt'
    source.write_text('')
    with pytest.raises(ValueError, match='nonempty'):
        FluidSoundAudio(executable).render(source, tmp_path/'out')


def test_bubble_bank_physical_scaling_and_passive_decay():
    bank = PouringAudio(sample_rate=48000)
    # Minnaert's independent invariant: frequency times radius is constant.
    np.testing.assert_allclose(bank.frequencies*bank.radii, np.full(24, 3.2865542), rtol=2e-4)
    assert np.all(bank.damping > 0)
    quiet = bank.gains(np.array([2, 8]), [0., 0.])
    assert not quiet.any()
    gains = bank.gains(np.array([2, 8]), [1., 4.])
    np.testing.assert_allclose(bank.gains(np.array([2, 8]), [4., 16.]), 2*gains)
    wave = bank.stream.render(24000, [(0, 0, gains)]).numpy()[0]
    assert np.max(np.abs(wave[-4800:])) < np.max(np.abs(wave[:4800]))*1e-6


def test_bubble_bank_rejects_nonphysical_energy_and_bins():
    bank = PouringAudio()
    for bins, energy in [(np.array([0]), [-1.]), (np.array([0]), [np.nan]),
                         (np.array([24]), [1.]), (np.array([1.5]), [1.])]:
        with pytest.raises(ValueError):
            bank.gains(bins, energy)
