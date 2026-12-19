"""Cross-model CPU tests on synthetic SI fixtures."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.physics.exterior import piston
from sensetwin.sensors.audio.pbr_engine.render.exterior_field import (
    ExteriorField,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.publication import (
    Owner, Session,
)
from sensetwin.sensors.audio.pbr_engine.render.publication_sources import (
    Chain, Particles, Patch, Points, Strings,
)
from test_air_pumping import END, PUMP
from test_native_parity import native_lib
from test_particle_sources import BEAD, ParticleStream, _refs
from test_point_readout import _mics, _trial
from test_point_trial import _bind, _data, _row, scene
from test_prefix_balance import bind, point
from test_robot import HIT, robot
from test_room_paths import FLIGHT, MIC, SOURCE
from test_soft_response import DT, FOLD, SCENE, Trial
from test_string_session import path, session


def _particles(n):
    stream = ParticleStream(_refs(BEAD), "run", 78)
    route = Particles(stream, SOURCE, [MIC] * n)
    return Owner("drops", ("transfer",), ("fluid",), route)


def _chain(n):
    data = piston(np.linspace(100, 1500, 16), .05, [1.] * n)
    route = Chain(robot(), ExteriorField(data, np.ones((n, 1))))
    return Owner("arm", ("hit",), ("structure",), route)


def _records(n, active):
    groups = {0: [BEAD]} if active else {}
    frames = [((), ())] * n
    if active:
        frames[0] = ((HIT,), ())
    return {"drops": (groups, ()), "arm": frames}


def test_pressure_is_read_only_and_tails_survive():
    s = Session([_particles(1), _chain(1)], ["a"])
    records = _records(720, True)
    result = s.replay(0, 720, records, [1])
    assert s.position == 0
    assert not result.pressure_pa[:FLIGHT].any()
    assert result.pressure_pa[FLIGHT:].any()
    head = s.render(0, 53, _records(53, True), [1])
    tail = s.render(53, 667, _records(667, False), [1])
    np.testing.assert_allclose(result.pressure_pa, np.vstack(
        (head.pressure_pa, tail.pressure_pa)), atol=1e-15)
    stereo = Session([_particles(2), _chain(2)], ["a", "b"])
    other = stereo.render(0, 720, records, [0, 3])
    assert not other.pressure_pa[:, 0].any()
    np.testing.assert_allclose(other.pressure_pa[:, 1:],
                               3 * result.pressure_pa)
    assert other.evidence["drops"] == result.evidence["drops"]
    for a, b in zip(result.evidence["arm"], other.evidence["arm"]):
        assert a.pairs_j == b.pairs_j
        assert a.radiated_j == b.radiated_j
    assert sum(x.radiated_j for x in other.evidence["arm"]) > 0


def test_no_borrowing_and_rng_rollback():
    s = Session([_particles(1), _chain(1)], ["a"])
    records = _records(400, True)
    reference = s.replay(0, 400, records, [1])
    invalid = replace(HIT, point=replace(HIT.point, signed_work_j=(0.,)*4))
    bad = _records(400, True)
    bad["arm"][-1] = ((invalid,), ())
    with pytest.raises(ValueError, match="unfunded"):
        s.render(0, 400, bad, [1])
    assert s.position == 0
    actual = s.render(0, 400, records, [1])
    np.testing.assert_array_equal(actual.pressure_pa, reference.pressure_pa)


def test_exclusive_identity_and_supply():
    a = _particles(1)
    for b in (replace(a, name=""), replace(a, name="alias"),
              replace(_chain(1), radiators=a.radiators)):
        with pytest.raises(ValueError):
            Session([a, b], ["a"])
    b = Owner("alias", ("other",), ("second",), _particles(1).route)
    s = Session([a, b], ["a"])
    record = ({0: [BEAD]}, ())
    with pytest.raises(ValueError, match="overlapping"):
        s.render(0, 300, {"drops": record, "alias": record}, [1])
    assert s.position == 0


def test_strings_and_particle_pressure(session):
    strings = Owner("body", ("pick",), ("soundboard",), Strings(session))
    s = Session([strings, _particles(2)], ["left", "right"])
    trajectory = tuple(x[:500] for x in path())
    records = {"body": trajectory, "drops": ({0: [BEAD]}, ())}
    combined = s.render(0, 500, records, [1, 1])
    block = session.render(0, *trajectory)
    assert block.closing == combined.evidence["body"].closing
    stream = Session([_particles(2)], ["left", "right"])
    drops = stream.render(0, 500, {"drops": records["drops"]}, [1, 1])
    delay = s.latency_samples
    raw = block.pressure_pa[:-delay]
    assert raw.any()
    expected = np.pad(raw, ((delay, 0), (0, 0))) + drops.pressure_pa
    np.testing.assert_array_equal(combined.pressure_pa, expected)


def test_joint_vent_and_patch():
    air = replace(SCENE.air, pumps=(PUMP,))
    route = Patch(replace(SCENE, air=air), [.1])
    s = Session([Owner("patch", ("press",), ("skin",), route)], ["a"])
    bound = bind([point(normal=-2e-6)], *([[]] * 99), dt=DT)
    records = [(bound, Trial(i, (i+1)*DT, (), ()), None, (END,))
               for i in range(100)]
    records[0] = (bound, records[0][1], FOLD, (END,))
    result = s.render(0, 100, {"patch": records}, [1])
    first = result.evidence["patch"][0]
    assert first.pulses[0].work_j > 0
    assert first.waves.strain < 0
    assert not result.pressure_pa[:77].any()
    assert result.pressure_pa[78:].any()


def test_native_pressure_once(native_lib, scene):
    mics = ((0, "near"), (0, "far"))
    owner = Owner("plate", ("load",), ("plate bank",), Points(mics))
    s = Session([owner], ["near", "far"], opening=SR)
    rows = (_row(),)
    binding = _bind(_data(), rows)
    batch = NativeBatch(native_lib)
    records = [(batch, binding, i, rows, {0: _mics(scene)}) for i in (0, 1)]
    full = s.replay(SR, 750, {"plate": records}, [1, 1])
    assert full.pressure_pa.any()
    raw = _trial(native_lib, {0: _mics(scene)})
    np.testing.assert_array_equal(
        full.pressure_pa[s.latency_samples:375 + s.latency_samples],
        np.stack([raw.pressure[k] for k in mics]).T)
    head = s.render(SR, 375, {"plate": records[:1]}, [1, 1])
    tail = s.render(SR + 375, 375, {"plate": records[1:]}, [1, 1])
    np.testing.assert_array_equal(full.pressure_pa, np.vstack(
        (head.pressure_pa, tail.pressure_pa)))


def test_measured_pair_cannot_also_drive_robot(native_lib, scene):
    mics = ((0, "near"), (0, "far"))
    owner = Owner("plate", ("load",), ("plate bank",), Points(mics))
    s = Session([owner, _chain(2)], ["near", "far"], opening=SR)
    rows = (_row(),)
    args = (NativeBatch(native_lib), _bind(_data(), rows), 0, rows,
            {0: _mics(scene)})
    duplicate = replace(HIT, point=replace(HIT.point, shapes=(1, 0)))
    frames = [((duplicate,), ())] + [((), ())] * 374
    with pytest.raises(ValueError, match="overlapping ownership"):
        s.render(SR, 375, {"plate": [args], "arm": frames}, [1, 1])
    assert s.position == SR
    frames[0] = ((HIT,), ())
    result = s.render(SR, 375, {"plate": [args], "arm": frames}, [1, 1])
    assert result.pressure_pa.any()
