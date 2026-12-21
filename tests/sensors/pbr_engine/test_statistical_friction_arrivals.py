"""Causal statistical pressure at full-buffer and streamed receivers."""
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.render.statistical_friction import (
    StatisticalFrictionRenderer,
)
from sensetwin.sensors.audio.pbr_engine.render import (
    statistical_friction_energy as energy,
)
from tests.sensors.pbr_engine.test_statistical_friction import (
    OBJECTS, _chunk, _row, _window,
)


def _listener(distance):
    return SimpleNamespace(receiver_at=lambda times: (distance, 0., .02))


def _burst(first, stop, speed=.1, cutoff=0.):
    row = _row(start=first / SR, end=stop / SR, speed=speed)
    row.texture_cutoff_hz = cutoff
    return row


def _render(rows, listeners=(), count=512):
    renderer = StatisticalFrictionRenderer(OBJECTS, listeners=listeners)
    pcm = np.zeros((count, len(listeners) or 1))
    chunk = _chunk(rows, round(rows[0].start_s * SR),
                   round(rows[-1].end_s * SR))
    renderer.render_chunk(chunk, pcm)
    return pcm, _energy(renderer)


def _energy(renderer):
    return renderer.meta["energy"]["pair_energy"][0]


def _assert_energy(row, source, pcm):
    for key in ("W_captured", "R_tex", "expected_radiation_j"):
        assert row[key] == pytest.approx(source[key], rel=1.e-11, abs=0.)
    observed = row["listener_diagnostic"]["listener_total_j"]
    expected = energy.radiated_pcm_energy(pcm, SR)
    assert observed == pytest.approx(expected, rel=1.e-11, abs=0.)


def _delayed(source, distance):
    axis = np.arange(len(source))
    samples = axis - distance * (SR / C_AIR)
    return np.interp(samples, axis, source[:, 0], left=0., right=0.) / distance


@pytest.mark.parametrize("length", [1, 12])
def test_short_burst_reaches_each_listener_only_after_flight(length):
    rows = (_burst(15, 15 + length),)
    source, ledger = _render(rows)
    distances = (1., 2.)
    listeners = tuple(map(_listener, distances))
    pcm, measured = _render(rows, listeners)
    for channel, distance in enumerate(distances):
        first = 15 + int(distance * SR / C_AIR)
        np.testing.assert_array_equal(pcm[:first, channel], 0.)
        assert pcm[first, channel] != 0.
        expected = _delayed(source, distance)
        np.testing.assert_allclose(pcm[:, channel], expected, atol=1.e-15)
    _assert_energy(measured, ledger, pcm)


def test_zero_distance_keeps_zero_delay_with_finite_spreading_floor():
    rows = (_burst(15, 29),)
    source, ledger = _render(rows)
    pcm, measured = _render(rows, (_listener(0.),))
    np.testing.assert_allclose(pcm, source / 1.e-6, atol=1.e-15)
    _assert_energy(measured, ledger, pcm)


def _steps():
    return (_burst(8, 59, cutoff=40.), _burst(59, 80, cutoff=600.),
            _burst(80, 95, speed=.4), _burst(112, 131))


def test_fragment_power_and_cutoff_apply_only_at_emission():
    source, ledger = _render(_steps())
    expected = sum(_render((row,))[0] for row in _steps())
    np.testing.assert_allclose(source, expected, atol=1.e-15)
    pcm, measured = _render(_steps(), (_listener(1.),))
    np.testing.assert_allclose(pcm[:, 0], _delayed(expected, 1.), atol=1.e-15)
    _assert_energy(measured, ledger, pcm)


def test_separate_chunks_contribute_to_the_same_fractional_arrival():
    listeners = (_listener(1.),)
    expected, ledger = _render(_steps(), listeners)
    renderer = StatisticalFrictionRenderer(OBJECTS, listeners=listeners)
    pcm = np.zeros_like(expected)
    for row in _steps():
        chunk = _chunk((row,), round(row.start_s * SR), round(row.end_s * SR))
        renderer.render_chunk(chunk, pcm)
        renderer.render_chunk(chunk, pcm)
    np.testing.assert_allclose(pcm, expected, atol=1.e-15)
    _assert_energy(_energy(renderer), ledger, pcm)


def _core(renderer, start, count, chunks):
    window = _window(4, 4 + count, index=start)
    window.absolute_start_sample = start - 4
    pcm = np.full((count + 8, 1), .5)
    renderer.render_window(window, chunks, pcm)
    np.testing.assert_array_equal(pcm[:4], .5)
    np.testing.assert_array_equal(pcm[-4:], .5)
    return pcm[4:-4] - .5


def test_empty_cores_drain_one_burst_once_with_live_receiver_geometry():
    origin = 123
    count = 64
    signal = (_burst(5, 23),)
    renderer = StatisticalFrictionRenderer(OBJECTS, listeners=(_listener(1.),))
    chunks = (_chunk(signal, 4, 68),)
    first = _core(renderer, origin, count, chunks)
    np.testing.assert_array_equal(first, 0.)
    np.testing.assert_array_equal(_core(renderer, origin, count, chunks), 0.)
    output = [first]
    renderer.listeners = (SimpleNamespace(receiver_at=_moving),)
    for index in range(1, 6):
        output.append(_core(renderer, origin + count * index, count, ()))
    source, ledger = _render((_burst(origin + 1, origin + 19),))
    times = np.arange(len(source)) / SR
    expected = _delayed(source, _moving(times)[:, 0])
    actual = np.vstack(output)
    target = expected[origin:origin + len(actual)]
    assert np.any(target)
    np.testing.assert_allclose(actual[:, 0], target, atol=1.e-15)
    _assert_energy(_energy(renderer), ledger, actual)


def _moving(times):
    return np.column_stack((1. + 10. * times, np.zeros_like(times),
                            np.full_like(times, .02)))


def test_overlap_at_stream_boundary_preserves_signed_arrivals_and_energy():
    listeners = (_listener(1.),)
    renderer = StatisticalFrictionRenderer(OBJECTS, listeners=listeners)
    chunks = (_chunk((_burst(4, 68),), 4, 68),)
    first = _core(renderer, 4, 64, chunks)
    next_chunks = (_chunk((_burst(4, 90, speed=.4),), 4, 90),)
    second = _core(renderer, 68, 400, next_chunks)
    actual = np.vstack((first, second))
    rows = (_burst(4, 68), _burst(68, 154, speed=.4))
    expected, ledger = _render(rows, listeners)
    np.testing.assert_allclose(actual, expected[4:468], atol=1.e-15)
    _assert_energy(_energy(renderer), ledger, actual)


def test_inactive_row_keeps_in_flight_pressure_at_original_position():
    renderer = StatisticalFrictionRenderer(OBJECTS, listeners=(_listener(1.),))
    signal = _burst(50, 68)
    initial = (_chunk((signal,), 4, 68),)
    first = _core(renderer, 4, 64, initial)
    inactive = _row(start=4 / SR, end=404 / SR, power=0., force=.01)
    inactive.position_world_m = (1000., 0., .02)
    quiet = (_chunk((inactive,), 4, 404),)
    second = _core(renderer, 68, 400, quiet)
    actual = np.vstack((first, second))
    source, ledger = _render((signal,))
    expected = _delayed(source, 1.)
    np.testing.assert_allclose(actual[:, 0], expected[4:468], atol=1.e-15)
    _assert_energy(_energy(renderer), ledger, actual)
    assert _energy(renderer)["active_windows"] == 1
    audit = renderer.meta["audits"][-1]
    assert audit["P_eq_0_F_nonzero_samples"] == 400
    assert audit["source_radiated_j"] == 0.
