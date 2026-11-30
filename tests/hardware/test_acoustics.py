"""Independent onset, placement, silence and amplitude checks."""
import numpy as np
import pytest
from hardware.sensors.acoustics import ContactOnset, ImpactEvent, synthesize


def event(time=.123):
    return ImpactEvent(time, ("cube", "ground"), (0., 0., 0.), 1.,
                       (0., 0., 20.), (0., 0., 20/240), 1/240)


def test_onset_rearms_after_release_and_ignores_support():
    detector = ContactOnset(1.)
    def read(force, speed=1.):
        return detector.sample(time_s=.1, pair=("cube", "ground"), position_world_m=(0., 0., 0.),
                               speed_m_s=speed, force_world_n=(0., 0., force), physics_dt_s=1/240)
    assert read(0.) is None
    hit = read(20.)
    assert hit.impulse_estimate_ns[2] == pytest.approx(20/240)
    assert read(10.) is None
    assert read(0.) is None
    assert read(20.) is not None


def test_silence_placement_and_repeat():
    calls = []
    def pulse(hit, seed):
        calls.append(seed)
        return np.array([.5, -.5])
    silence, placements = synthesize([], pulse, duration_s=1.)
    assert not silence.any() and placements == [] and calls == []
    wave, placements = synthesize([event()], pulse, duration_s=1., seed=7)
    assert np.flatnonzero(wave).tolist() == [5424, 5425]
    assert abs(placements[0]["placement_error_s"]) <= .5/44100
    again, _ = synthesize([event()], pulse, duration_s=1., seed=7)
    np.testing.assert_array_equal(wave, again)
    assert calls == [7, 7]


def test_refuses_clipping_tail_and_invalid_events():
    with pytest.raises(ValueError, match="PCM range"):
        synthesize([event()], lambda *_: np.ones(10)*8, duration_s=1.)
    with pytest.raises(ValueError, match="tail"):
        synthesize([event(.99)], lambda *_: np.ones(1000), duration_s=1.)
    with pytest.raises(ValueError, match="sorted"):
        synthesize([event(.2), event(.1)], lambda *_: np.zeros(1), duration_s=1.)
    with pytest.raises(ValueError, match="finite"):
        event(float("nan"))
