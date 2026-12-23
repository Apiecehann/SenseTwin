"""Empirical A03 keeps solved loads separate from assumed acoustics."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.aud03_adapter import FillDrive
from sensetwin.envs.sim2real_bench.aud03_adapter import replay_fill
from sensetwin.envs.sim2real_bench.empirical_a03 import (
    Impact, RollingHistory, TIN, factory, impact,
)
from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, SR,
)
from sensetwin.sensors.audio.pbr_engine.render.tin_shell import (
    DiagnosticStream, SandStream, ShearStream, TinStream,
)
from sensetwin.envs.sim2real_bench.strict_recording import WIDTH
from tests.envs.test_a03_evidence import extract, inventory, summary


def _drive(point):
    model = inventory()
    return impact(point, model, model.bind(), factory(None).grain_radius_m)


def test_budget():
    sand, bead = extract(summary())
    for point in (sand, bead):
        drive = _drive(point)
        assert 0 < drive.work_j < 1 / 60
    assert _drive(sand).work_j < _drive(bead).work_j
    assert _drive(replace(bead, duration=1e-7)).work_j == pytest.approx(1e-7)


@pytest.mark.parametrize("speed,post,shear", [
    (-2, 0, 0), (2, -2, 0), (.02, 0, 0), (2, 0, 3),
])
def test_no_excitation(speed, post, shear):
    sample = summary()
    p = sample.substep_forces.contact_points
    p["relative_velocity_m_s"][:] = (1, 0, speed)
    p["post_relative_velocity_m_s"][:, 2] = post
    p["force_on_body0_world_n"][:, 0] = shear
    assert all(_drive(point) is None for point in extract(sample))


def test_empirical_replay():
    sample = summary()
    model = factory(None)
    p = sample.substep_forces.contact_points
    p["point_world_m"][:] = model.paths[0].center_m
    blocks = []
    drive = FillDrive(inventory(), model, blocks.append, 2)
    drive.capture(sample)
    payload, digest = drive.finish(WIDTH)
    replay = replay_fill(payload, digest, WIDTH, model.reference)
    actual, = replay
    np.testing.assert_array_equal(actual, blocks[0].pressure_pa)
    report, = drive.mixer.radiation
    assert report.radiated_j > 0
    gain = model.paths[0].taps[-1]
    assert report.radiated_j >= np.sum(actual**2) * (
        4 * np.pi / (SR * AIR_IMPEDANCE * gain**2))
    assert {e.sample for e in drive.mixer.events} == {WIDTH // 2}
    delay = len(model.paths[0].taps) - 1
    # Both the tin sine modes and the sand envelope start at zero.
    assert np.flatnonzero(actual)[0] == WIDTH // 2 + delay + 1


def test_shell_loading_and_size():
    _, sand = TIN.modes(True)
    hz, beads = TIN.modes(False)
    wide = replace(TIN, radius=TIN.radius * 1.1)
    assert wide.bending_hz() < TIN.bending_hz()
    assert np.all(sand < beads)
    assert 150 < hz[0] < 500


def _overlap(width, stream=TinStream):
    model = factory(None)
    source = stream(model.references, model.target, 31, TIN)
    sand, bead = map(_drive, extract(summary()))
    groups = {120: [Impact("a", bead), Impact("b", bead)],
              125: [Impact("c", replace(sand, work_j=2e-6))]}
    first, events = source.render(width, groups)
    start = source.audit
    tail, more = source.render(SR - width, {})
    measured = start.radiated_j + source.audit.radiated_j
    assert source.audit.nominal_j == 0
    assert not more
    return np.r_[first, tail], events, measured


@pytest.mark.parametrize("stream", [TinStream, SandStream, ShearStream])
def test_overlap_radiation_and_decay(stream):
    x, events, measured = _overlap(WIDTH, stream)
    assert {e.process for e in events} == {"bead", "grain"}
    assert not np.any(x[:120])
    assert np.any(x[WIDTH:2 * WIDTH])
    assert not np.any(x[SR // 2:])
    energy = (x @ x) * 4 * np.pi / (SR * AIR_IMPEDANCE)
    nominal = sum(e.nominal_j for e in events)
    assert energy == pytest.approx(measured, rel=1e-12, abs=0)
    assert energy != pytest.approx(nominal, rel=1e-6, abs=0)
    np.testing.assert_array_equal(_overlap(126, stream)[0], x)
    power = abs(np.fft.rfft(x)) ** 2
    assert power[4000:].sum() < .04 * power.sum()


def _sand_then_bead(stream):
    model = factory(None)
    source = stream(model.references, model.target, 31, TIN)
    sand, bead = map(_drive, extract(summary()))
    groups = {0: [Impact("a", replace(sand, work_j=2e-6))],
              SR // 2: [Impact("b", bead)]}
    x, _ = source.render(SR, groups)
    return np.split(x, 2)


def test_distributed_sand_keeps_later_beads():
    old, bead = _sand_then_bead(TinStream)
    new, later = _sand_then_bead(SandStream)
    np.testing.assert_array_equal(bead, later)
    # Energy reaches the settling phase without one sharp attack.
    assert np.linalg.norm(new[SR // 12:]) > .15 * np.linalg.norm(new)
    assert abs(new).max() < abs(old).max()
    assert not new[SR // 4:].any()


def test_shear_suppresses_low_modes_and_preserves_beads():
    sand, bead = _sand_then_bead(ShearStream)
    _, original = _sand_then_bead(TinStream)
    np.testing.assert_array_equal(bead, original)
    power = abs(np.fft.rfft(sand)) ** 2
    assert power[:400].sum() < .005 * power.sum()
    assert np.linalg.norm(sand[SR // 8:]) > .4 * np.linalg.norm(sand)
    assert not sand[round(.46 * SR):].any()


@pytest.mark.parametrize("growth,height,expected", [
    (.2, .006, True), (0, .006, False), (.2, .10, False),
])
def test_tabletop_drift(growth, height, expected):
    history = RollingHistory()
    model = inventory()
    groups = model.bind()
    _, bead = extract(summary())
    vectors = np.array(bead.vectors)
    vectors[0, 2] = height
    vectors[4] = 0.
    for tick in range(21):
        vectors[5, 0] = 5 + growth * tick
        p = replace(bead, vectors=vectors, sequence=tick, duration=.01)
        assert not history.suspect(p, model, groups)
    vectors[1] = (1, 0, 0)
    assert history.suspect(p, model, groups) == expected
    assert not history.suspect(replace(p, sequence=23), model, groups)


def test_exclusions_preserve_later_strikes():
    model = factory(None)
    _, bead = map(_drive, extract(summary()))
    groups = {0: [Impact("a", bead, True)],
              SR // 2: [Impact("b", bead)]}
    args = model.references, model.target, 31, TIN
    x, events = DiagnosticStream(*args).render(SR, groups)
    original, _ = ShearStream(*args).render(SR, groups)
    assert len(events) == 1
    assert not x[:SR // 2].any()
    assert original[:SR // 2].any()
    np.testing.assert_array_equal(x[SR // 2:], original[SR // 2:])


def test_tin_strike_gain_ignores_ringing_tail():
    model = factory(None)
    args = model.references, model.target, 31, TIN
    _, bead = map(_drive, extract(summary()))
    pair = {0: [Impact("a", bead)], 5: [Impact("b", bead)]}
    both, _ = TinStream(*args).render(SR, pair)
    first, _ = TinStream(*args).render(SR, {0: pair[0]})
    skipped = {0: [Impact("a", bead, True)], 5: pair[5]}
    second, _ = DiagnosticStream(*args).render(SR, skipped)
    np.testing.assert_array_equal(both, first + second)
