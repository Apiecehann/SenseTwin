"""Independent measured work on a shared pair and absolute sample clock."""
from dataclasses import replace

import numpy as np
import pytest

from test_friction_render import _observation, _prepare, _renderer, _source
from test_native_parity import native_lib
from test_statistical_friction import OBJECTS, _chunk, _row

from sensetwin.sensors.audio.pbr_engine.render.friction import (
    render_prepared_raw,
)
from sensetwin.sensors.audio.pbr_engine.render.statistical_friction import (
    StatisticalFrictionRenderer,
)


def angular(rolling, spin, start=0.0, end=0.5):
    row = _row(start, end, power=rolling + spin, force=0., speed=0.)
    row.rolling_power_w = rolling
    row.spin_power_w = spin
    row.rolling_speed_rad_s = 6.
    row.spin_speed_rad_s = 15.
    row.power_evidence = "interval_integrated"
    return row


def render(rolling, spin, windows=1):
    pcm = np.zeros((24000, 1))
    renderer = StatisticalFrictionRenderer(OBJECTS)
    length = len(pcm) // windows
    for index in range(windows):
        first = length * index
        last = first + length
        row = angular(rolling, spin, first / 48000, last / 48000)
        renderer.render_chunk(_chunk((row,), first, last, index), pcm)
    work = sum(a["captured_j"] for a in renderer.audits)
    assert work == pytest.approx(0.5 * (rolling + spin))
    return pcm


def test_angular_texture_is_independent_additive_and_absolute():
    roll, spin = render(1.e-4, 0), render(0, 2.e-4)
    assert np.any(roll) and np.any(spin)
    assert not np.array_equal(roll, spin)
    assert not np.any(render(0, 0))
    np.testing.assert_allclose(render(1.e-4, 2.e-4), roll + spin)
    np.testing.assert_allclose(render(1.e-4, 2.e-4, 2), roll + spin,
                               atol=1.e-13)


@pytest.mark.parametrize("roll,spin", [(1.e-4, 0.), (0., 2.e-4)])
def test_pure_rotation_drives_both_banks_without_slip(native_lib, roll, spin):
    source = replace(
        _source(force=0., power=roll + spin), slip_speed_m_s=np.zeros(2),
        rolling_power_w=np.full(2, roll), spin_power_w=np.full(2, spin),
        rolling_speed_rad_s=np.full(2, 6.), spin_speed_rad_s=np.full(2, 15.))
    renderer = _renderer(native_lib)
    plan = _prepare(renderer, _observation((source,)))
    a, b = plan.sources[0].banks
    assert np.any(a.drive)
    np.testing.assert_allclose(b.drive, -2 * a.drive)
    pcm, _ = render_prepared_raw(renderer, plan, False)
    assert np.any(pcm)
    assert np.isfinite(pcm).all()


def test_motion_cannot_exceed_total_work():
    with pytest.raises(ValueError, match="Excess angular"):
        replace(_source(power=0.), rolling_power_w=np.ones(2),
                spin_power_w=np.zeros(2), rolling_speed_rad_s=np.ones(2),
                spin_speed_rad_s=np.zeros(2))
