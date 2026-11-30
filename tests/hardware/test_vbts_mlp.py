"""The colour network's own description: its positional encoding, its checkpoint and its reference picture.

`hardware/sensors/vbts_mlp.py` is the subject, and `tests/hardware/test_vbts.py` is the file this was split out of:
these cases need no ray and no GPU, and they state what `pixel_encoding` makes of a pixel and what `load_mlp` and
`read_reference` demand of the weights and the picture — the inputs every picture case in `test_vbts.py` is handed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from hardware.sensors.vbts import VbtsMlp, load_mlp, pixel_encoding, read_reference

pytestmark = pytest.mark.slow


def test_the_positional_encoding_is_the_one_the_weights_were_trained_with() -> None:
    """Two terms per axis plus the index itself, sines on ``x`` and cosines on ``y`` — and the size the encoding is at."""
    coordinates = torch.tensor([[0.0, 0.0], [10.0, 20.0]], dtype=torch.float32)
    encoded = pixel_encoding(coordinates, 400, 400, 2)
    assert encoded.shape == (2, 6)
    expected = [
        0.0,
        0.0,
        0.0,
        0.0,
        np.cos(0.0),
        np.cos(0.0),
    ]
    assert encoded[0].tolist() == pytest.approx(expected, abs=1e-7)
    assert encoded[0, 0] == 0.0 and encoded[0, 3] == 0.0, "the index itself is the first term of each axis"
    assert encoded[1, 4].item() == pytest.approx(np.cos(20 * np.pi / 400), rel=1e-6)
    assert VbtsMlp(in_len=9, n_pe=2).in_len == 9
    assert VbtsMlp(in_len=3 + 2 * 3, n_pe=2).encoding(coordinates).shape[1] == 6


def test_a_checkpoint_states_its_own_architecture(tmp_path: Path) -> None:
    """The input's width is read off the weights: ``fc1``'s width states the encoding and whether a depth is one of them."""
    mlp = VbtsMlp(in_len=9, out_len=3, n_pe=2)
    path = tmp_path / "n2rgb.pth"
    torch.save(mlp.state_dict(), path)
    loaded = load_mlp(path, device="cpu")
    assert loaded.n_pe == 2 and loaded.input_depth is False
    assert loaded.in_len == 9
    assert not loaded.training, "a colour network is loaded to be run, not trained through a render"

    torch.save(VbtsMlp(in_len=13, out_len=3, n_pe=4).state_dict(), path)
    assert load_mlp(path, device="cpu").n_pe == 4

    broken = dict(mlp.state_dict())
    broken["fc1.0.weight"] = torch.zeros(256, 10)
    torch.save(broken, path)
    with pytest.raises(ValueError) as refused:
        load_mlp(path, device="cpu")
    assert "even number of encoding terms" in str(refused.value)

    mismatched = dict(mlp.state_dict())
    mismatched["fc2.0.weight"] = torch.zeros(256, 200)
    torch.save(mismatched, path)
    with pytest.raises(ValueError) as refused:
        load_mlp(path, device="cpu")
    assert "256 features" in str(refused.value)

    torch.save({"something": torch.zeros(3, 3)}, path)
    with pytest.raises(ValueError) as refused:
        load_mlp(path, device="cpu")
    assert "fc1.0.weight" in str(refused.value)


def test_a_reference_picture_of_another_resolution_is_refused(tmp_path: Path) -> None:
    """The network's answer is reshaped to the reference's shape in Taccel's own renderer, so the two must agree."""
    path = tmp_path / "reference.npy"
    np.save(path, np.zeros((100, 100, 3), dtype=np.float32))
    with pytest.raises(ValueError) as refused:
        read_reference(path, height=400, width=400)
    assert "different sensor" in str(refused.value)

    np.save(path, np.zeros((400, 400), dtype=np.float32))
    with pytest.raises(ValueError) as refused:
        read_reference(path, height=400, width=400)
    assert "colour image" in str(refused.value)

    np.save(path, np.full((400, 400, 3), 0.5, dtype=np.float32))
    assert read_reference(path, height=400, width=400).shape == (400, 400, 3)
