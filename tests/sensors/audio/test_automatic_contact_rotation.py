"""Measured rotation survives control, sidecar and audio-rate projection."""
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_friction_sources import (
    continuous_friction_sources,
)
from tests.sensors.audio.test_automatic_contact_acoustics import capture
from tests.sensors.audio.test_automatic_contact_substep_compaction import (
    _replay, _work,
)
from tests.sensors.audio.test_automatic_contact_substep_friction import (
    _derive, _summary,
)


@pytest.mark.parametrize("block", [1, 2])
def test_rotation_without_slip_is_funded_once(tmp_path, block):
    pair = replace(
        _summary(), friction_work_j=0., slip_distance_m=0.,
        slip_speed_m_s=0., tangential_impulse_ns=(0., 0., 0.),
        rolling_work_j=2.e-5, spin_work_j=3.e-5,
        rolling_speed_rad_s=1., spin_speed_rad_s=2.)
    captures = (capture(0, pair),)
    control = _derive(captures)
    measured = _replay(tmp_path, captures, block)
    assert control.strikes == measured.strikes
    for result in (control, measured):
        assert _work(result) == pytest.approx(5.e-5)
        source, = continuous_friction_sources(result.friction_sources)
        expected = source.rolling_power_w + source.spin_power_w
        np.testing.assert_allclose(source.power_w, expected)
        np.testing.assert_allclose(source.rolling_speed_rad_s, 1.)
        np.testing.assert_allclose(source.spin_speed_rad_s, 2.)
        assert not np.any(source.slip_speed_m_s)
    audit = measured.diagnostics
    assert audit["substep_friction_work_j"] == pytest.approx(5.e-5)
    assert audit["substep_unrendered_work_j"] == pytest.approx(0.)
