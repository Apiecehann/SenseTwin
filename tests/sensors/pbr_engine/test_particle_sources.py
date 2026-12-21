"""Synthetic metrology fixtures. No physical validation implied."""
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, SR,
)
from sensetwin.sensors.audio.pbr_engine.render.particle_calibration import (
    Mark, Reference,
)
from sensetwin.sensors.audio.pbr_engine.render.particle_sources import (
    Bead, Parcel, Surface, Wall,
)
from sensetwin.sensors.audio.pbr_engine.render.particle_stream import (
    ParticleStream,
)


CONTACT = ("a", (1, 0, 0), (.01, -.01, 0), (-1, 1, 0))
GRAIN = Parcel(*CONTACT, .02, .001)
WALL = Wall(*CONTACT, .02)
SURFACE = Surface(*CONTACT, .02, .001, .0002)
BEAD = Bead(*CONTACT, .03, .002, (0, 0, -.001), (0, 0, 10))


def _reference(drive, hz):
    count = 1 if drive.process == "bead" else 8
    return Reference("fixture", drive, drive.work_j * .001,
                     (Mark(hz, 480),) * count)


def _refs(row, hz=2000):
    return [_reference(d, hz) for d in row.drives()]


def _energy(audio):
    return audio @ audio * (4 * np.pi) / (AIR_IMPEDANCE * SR)


@pytest.mark.parametrize("row", [GRAIN, WALL, SURFACE, BEAD])
def test_chunk_replay(row):
    stream = ParticleStream(_refs(row), "test", 78)
    wave, events = stream.render(600, {90: [row]})
    other = ParticleStream(_refs(row), "test", 78)
    start, first = other.render(120, {90: [row]})
    end, last = other.render(480, {})
    np.testing.assert_array_equal(wave, np.r_[start, end])
    assert first + last == events
    assert {e.process for e in events} == {d.process for d in row.drives()}
    assert np.count_nonzero(wave[:90]) == 0
    nominal = sum(e.nominal_j for e in events)
    assert nominal == pytest.approx(row.loss_j * .001)
    assert stream.audit.nominal_j == pytest.approx(nominal)
    assert stream.audit.radiated_j == pytest.approx(_energy(wave))
    assert other.audit.radiated_j == pytest.approx(_energy(end))
    assert other.audit.nominal_j == 0.


@pytest.mark.parametrize("polarity", [-1., 1.])
def test_coincident_tails_measure_interference(polarity):
    stream = ParticleStream(_refs(GRAIN), "test", 42)
    pulse = np.array([2., -1., 3.])
    stream.tails = [(0, pulse), (0, pulse * polarity)]
    wave, events = stream.render(3, {})
    assert not events
    expected = (1 + polarity) * pulse
    np.testing.assert_array_equal(wave, expected)
    assert stream.audit.radiated_j == pytest.approx(_energy(expected))
    assert not stream.audit.nominal_j


def test_readout_cannot_control_pressure(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render import particle_stream

    reference = ParticleStream(_refs(GRAIN), "test", 78)
    expected, _ = reference.render(480, {0: [GRAIN]})
    monkeypatch.setattr(particle_stream, "radiated_energy", lambda _: 1.e12)
    stream = ParticleStream(_refs(GRAIN), "test", 78)
    first, _ = stream.render(120, {0: [GRAIN]})
    tail, _ = stream.render(360, {})
    assert stream.audit.radiated_j == 1.e12
    np.testing.assert_array_equal(np.r_[first, tail], expected)


@pytest.mark.parametrize("row", [GRAIN, WALL, SURFACE])
def test_split_rotated_representatives(row):
    def render(rows):
        stream = ParticleStream(_refs(row), "test", 10)
        return stream.render(500, {0: rows})

    half = replace(row, normal=(0, 0, 1), relative_velocity_m_s=(0, 1, -1),
                   impulse_ns=(0, -.005, .005), loss_j=.01)
    if isinstance(row, Surface):
        half = replace(half, crossing_m3=.0005, entrained_m3=.0001)
    wave, events = render([row])
    split, marks = render([half, replace(half, identity="b")])
    np.testing.assert_array_equal(wave, split)
    assert events == marks


def test_reject_before_spending():
    stream = ParticleStream(_refs(GRAIN), "test", 78)
    bad = (
        replace(GRAIN, loss_j=.01),
        replace(GRAIN, radius_m=.01),
        replace(GRAIN, relative_velocity_m_s=(-.5, 1, 0)),
        replace(GRAIN, normal=(1, 1, 0)),
        replace(GRAIN, impulse_ns=(np.nan, 0, 0)),
    )
    for row in bad:
        with pytest.raises(ValueError):
            stream.render(10, {0: [row]})
    stream.render(10, {0: [GRAIN]})
    with pytest.raises(ValueError, match="duplicate"):
        stream.render(10, {10: [GRAIN]})


def test_independence():
    with pytest.raises(ValueError):
        ParticleStream([], "test", 5)
    with pytest.raises(ValueError, match="leakage"):
        ParticleStream(_refs(WALL), "fixture", 5)


def test_slosh_reversal():
    other = replace(WALL, identity="b", normal=(-1, 0, 0),
                    impulse_ns=(-.01, -.01, 0))
    assert [d.process for d in other.drives()] == ["wall_flow"]
    closing = replace(other, relative_velocity_m_s=(1, 1, 0))
    assert closing.drives() == WALL.drives()


def test_moving_wall_interval():
    row = Wall.from_interval(
        "a", (1, 0, 0), (.01, -.01, 0), .02,
        before=(1, 2, 0), after=(4, 0, 0),
        boundary_before=(3, 0, 0), boundary_after=(4, 0, 0))
    assert row.drives() == WALL.drives()
    still = Wall.from_interval(
        "b", (1, 0, 0), (.01, 0, 0), 0.,
        before=(2, 0, 0), after=(2, 0, 0),
        boundary_before=(2, 0, 0), boundary_after=(2, 0, 0))
    assert still.drives() == ()


def test_size_specific_spectrum_and_discrete_count():
    bead = replace(BEAD, omega_rad_s=(0, 0, 0), impulse_ns=(.01, 0, 0))
    large = replace(bead, radius_m=.005)
    refs = _refs(bead, 4000) + _refs(large, 1000)
    for row, hz in ((bead, 4000), (large, 1000)):
        wave, events = ParticleStream(refs, "test", 7).render(480, {0: [row]})
        assert len(events) == 1
        peak = np.argmax(abs(np.fft.rfft(wave))) * SR / len(wave)
        assert peak == hz


def test_count_distribution():
    row = replace(GRAIN, impulse_ns=(.01, 0, 0))
    stream = ParticleStream(_refs(row), "test", 42)
    groups = {i: [replace(row, identity=str(i))] for i in range(500)}
    _, events = stream.render(1000, groups)
    counts = np.bincount([e.sample for e in events], minlength=500)
    assert counts.mean() == pytest.approx(8, abs=.5)
    assert counts.var() == pytest.approx(8, abs=2)
