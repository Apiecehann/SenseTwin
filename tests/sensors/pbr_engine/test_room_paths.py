"""Room pressure, causal scene updates and angular calibration."""
import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import SR, C_AIR
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophonePose,
)
from sensetwin.sensors.audio.pbr_engine.core.polar import (
    FirstOrder, Measured,
)
from sensetwin.sensors.audio.pbr_engine.physics.room_geometry import (
    Panel, cpu_hits,
)
from sensetwin.sensors.audio.pbr_engine.physics.room_paths import (
    HIGH, LOW, LATENCY,
)
from sensetwin.sensors.audio.pbr_engine.physics.room_stream import (
    RoomStream,
)

MIC = MicrophonePose()
BACK = MicrophonePose(quaternion_xyzw=(0., 0., 1., 0.))
SOURCE = (1., 0., 0.)
FLIGHT = int(np.ceil(SR / C_AIR)) + LATENCY
PULSE = np.eye(1, 1024)[0]
SILENCE = PULSE * 0


def _panel(x, reflection=.8):
    return Panel(str(x), (x, -.4, -.4), (x, .4, .4), reflection)


def _stream(**kwargs):
    return RoomStream(MIC.position, **kwargs)


def test_direct_and_air_loss():
    pressure = _stream().process(PULSE, SOURCE, MIC)
    expected = np.roll(PULSE, FLIGHT)
    np.testing.assert_array_equal(pressure, expected)
    loss = _stream(air_db_m=6).process(PULSE, SOURCE, MIC)
    spectrum = abs(np.fft.rfft(loss))
    assert spectrum[0] == pytest.approx(1.)
    assert spectrum[-1] == pytest.approx(10 ** (-6 / 20))


def test_crossover():
    phase = np.fft.rfft(LOW + HIGH, 4096)
    hz = np.fft.rfftfreq(4096)
    exact = np.exp(-2j * np.pi * hz * LATENCY)
    np.testing.assert_allclose(phase, exact, atol=1e-12)
    assert abs(np.fft.rfft(LOW, SR)[2000]) < .01


def test_measured_wall_and_rotation():
    front = Measured([SOURCE, (-1, 0, 0)], [[1., .5], [0., 0.]])
    wall = (_panel(-1),)
    out = _stream(polar=front).process(PULSE, SOURCE, MIC, wall)
    assert out[FLIGHT] == 1.
    assert out[FLIGHT + 1] == .5
    assert np.count_nonzero(out) == 2
    rear = _stream(polar=front).process(PULSE, SOURCE, BACK, wall)
    peak = int(np.ceil(3 * SR / C_AIR)) + LATENCY
    assert rear.argmax() == peak
    assert rear[peak] == pytest.approx(.8 / 3, rel=.05)
    assert not rear[:peak - LATENCY].any()


def test_orientation_at_reception():
    stream = _stream(polar=FirstOrder(.5))
    start = stream.process(PULSE[:80], SOURCE, MIC)
    assert not start.any()
    assert not stream.process(SILENCE, SOURCE, BACK).any()
    signed = _stream(polar=FirstOrder(0)).process(PULSE, SOURCE, BACK)
    assert signed[FLIGHT] == -1.


def test_obstacle_moves_after_emission():
    obstacle = (_panel(.5, 0.),)
    stream = _stream()
    start = stream.process(PULSE[:70], SOURCE, MIC, obstacle)
    before = start.copy()
    tail = stream.process(SILENCE[70:], SOURCE, MIC)
    reference = _stream().process(PULSE, SOURCE, MIC, obstacle)
    np.testing.assert_array_equal(start, before)
    np.testing.assert_allclose(np.r_[start, tail], reference)
    assert 0 < np.max(abs(reference)) < .1
    assert abs(np.fft.rfft(reference)[0]) > .1
    clear = stream.process(PULSE, SOURCE, MIC, (_panel(2., 0.),))
    assert clear[FLIGHT] == 1.


def test_partitioned_filter_and_wave_replay():
    polar = Measured([SOURCE], [[.8, -.2, .1]])
    wall = (_panel(-1),)
    x = np.random.default_rng(7).normal(size=1024)
    expected = _stream(polar=polar).process(x, SOURCE, MIC, wall)
    stream = _stream(polar=polar)
    parts = [stream.process(block, SOURCE, MIC, wall)
             for block in np.split(x, [3, 204, 205, 500, 911])]
    np.testing.assert_allclose(np.concatenate(parts), expected,
                               atol=1e-12)


def test_repeated_echo_decay():
    walls = (_panel(-1), _panel(2))
    out = _stream(order=4).process(np.r_[PULSE, SILENCE],
                                   SOURCE, MIC, walls)
    coincident = int(np.ceil(9 * SR / C_AIR)) + LATENCY
    assert out[coincident] == pytest.approx(2 * .8**3 / 9)
    for length, order in [(5, 2), (7, 2), (11, 4)]:
        index = int(np.ceil(length * SR / C_AIR)) + LATENCY
        assert out[index] == pytest.approx(.8**order / length)


def test_query_nearest_open_segment():
    panels = (_panel(2), _panel(1))
    start = np.array([[0, 0, 0], [3, 0, 0], [0, 1, 0], [1, 0, 0]])
    end = np.array([[3, 0, 0], [0, 0, 0], [3, 1, 0], [2, 0, 0]])
    batch = cpu_hits(panels, start, end)
    assert batch.tolist() == [1, 0, -1, -1]
    for a, b, hit in zip(start, end, batch):
        assert cpu_hits(panels, [a], [b])[0] == hit


def test_ownership_and_limits():
    wall = _panel(-1)
    with pytest.raises(ValueError, match="exterior"):
        _stream(nearby=[wall.name]).process(PULSE, SOURCE, MIC, [wall])
    with pytest.raises(ValueError, match="duplicate"):
        _stream().process(PULSE, SOURCE, MIC, [wall, wall])
    with pytest.raises(ValueError, match="quadrature"):
        _stream(pitch_m=.001).process(PULSE, SOURCE, MIC, [wall])
    with pytest.raises(ValueError, match="flight"):
        _stream().process(PULSE, (700, 0, 0), MIC)
    with pytest.raises(ValueError, match="unit directions"):
        Measured([[2, 0, 0]], [[1.]])


def test_screen_dc_converges_to_square_integral():
    # Integrate b/(2 pi r^4) over eight triangular sectors by radius.
    a, b = .4, .5
    ratio = a / np.hypot(a, b)
    expected = 1 - 2 * ratio * np.arctan(ratio) / (np.pi * b)
    errors = []
    for pitch in (.08, .04, .02):
        pressure = _stream(pitch_m=pitch).process(
            PULSE, SOURCE, MIC, [_panel(.5, 0.)])
        errors.append(abs(pressure.sum() - expected))
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < .0001
