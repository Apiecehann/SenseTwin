"""Assembly and posed fallbacks share the fixed-receiver contract."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.posed_radiation import (
    PosedRadiationSource,
)
from test_posed_radiation import _fixed, _pose, _source


def _fallback(amplitude):
    return _source(
        (None,), anchors=((0.0, 0.0, 0.0),),
        amplitudes=(np.asarray([amplitude]),),
        blocks=(np.ones((1, 2)),))


def _posed(base, count):
    return PosedRadiationSource(base, np.tile(_pose(), (count, 1)))


@pytest.mark.parametrize("wrapper", [lambda base, n: base, _posed])
@pytest.mark.parametrize("amplitude", [0.0, 1.0])
def test_fallback_receiver_contract_is_shared(wrapper, amplitude):
    base = _fallback(amplitude)
    source = wrapper(base, 2)
    moving = np.asarray([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    if amplitude == 0.0:
        actual = source.gain_track(moving, _fixed(moving[0]), 1000.0)
        np.testing.assert_array_equal(actual, np.zeros((2, 2)))
        return
    with pytest.raises(ValueError, match="moving-listener propagation delay"):
        source.gain_track(moving, _fixed(moving[0]), 1000.0)
    fixed = np.tile([3.0, 0.0, 0.0], (2, 1))
    actual = source.gain_track(fixed, _fixed(fixed[0]), 1000.0)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, 1.0 / 3.0)
