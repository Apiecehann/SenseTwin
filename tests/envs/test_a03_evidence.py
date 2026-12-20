"""CPU fixtures for measured fill evidence, not physical calibration."""

from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import strict_audio
from sensetwin.envs.sim2real_bench.aud03_acoustics import (
    Calibration, Measurement, Response,
)
from sensetwin.envs.sim2real_bench.aud03_fill import FILLS
from sensetwin.envs.sim2real_bench.aud03_points import (
    Inventory, bind, contacts,
)
from sensetwin.envs.sim2real_bench.aud03_sorting import shake_sort
from sensetwin.envs.sim2real_bench.strict_recording import MIC, SR, replay
from sensetwin.sensors.audio.automatic_contact_points import (
    POINT_IDS, POINT_VECTORS,
)
from sensetwin.sensors.audio.pbr_engine.render.particle_calibration import (
    Drive, Mark, Reference,
)
from sensetwin.sim.backends.newton_contact_accumulator_records import (
    PairSubstepForces,
)
from tests.envs.test_benchmark_strict_audio import environment


def inventory():
    names = [f"OpaqueTin_{j}" for j in range(3)]
    names.extend(f"sand_{j}" for j in range(27))
    names.extend(f"beads_{j}" for j in range(5))
    return Inventory(tuple(names), tuple(range(len(names))))


def calibration():
    refs = []
    for process, size in (("grain", .0002), ("bead", FILLS[2].radius)):
        d = Drive(process, .001, 1., size)
        refs.append(Reference("isolated", d, .0001, (Mark(500, 8),)))
    path = Response("anechoic", (0., 0., 0.), 0., MIC, SR,
                    (0.,) * 200 + (.1,))
    return Calibration("loss test", "blind", 101, .0002, tuple(refs),
                       (path,), lambda key: Measurement(key, .02, 0))


def summary():
    # Sand against shell 1, shell 0 against bead, and a bead pair.
    a = [3, 0, 30]
    b = [1, 30, 31]
    ids = ([0] * 3, a, b, a, b)
    data = {k: np.array(v, np.int32) for k, v in zip(POINT_IDS, ids)}
    data.update({k: np.zeros((3, 3)) for k in POINT_VECTORS})
    data["normal_a_to_b"][:, 2] = 1
    data["force_on_body0_world_n"][:, 2] = -1
    data["relative_velocity_m_s"][:, 2] = 2
    data.update(
        point_count=np.array([3, 0], np.int32),
        duration_s=np.full(2, 1 / 60), substep_index=np.arange(2, dtype="i"),
        solver_row=np.arange(3, dtype="i"),
        solve_sequence=np.ones(3, dtype="i"),
    )
    pairs = {k: data[k] for k in POINT_IDS}
    pairs.update(substep_index=np.zeros(3, dtype="i"),
                 sequence=np.full(3, 2), substep_time_s=np.full(3, 1 / 60))
    forces = PairSubstepForces(pairs, contact_points=data)
    return NS(time_s=1 / 30, last_sequence=2, substep_forces=forces)


def extract(s):
    model = inventory()
    return list(contacts(model, model.bind(), bind(s, 0, 2), 0))


def test_wrong_interval():
    from sensetwin.envs.sim2real_bench.aud03_acoustics import Mixer

    mixer = Mixer(inventory(), calibration())
    point = extract(summary())[0]
    mixer.render()
    with pytest.raises(ValueError, match="outside control interval"):
        mixer.admit(point, calibration().measurements(point.identity))


def test_projection():
    model = inventory()
    sand, bead = extract(summary())
    rows = [p.transfer(model, model.bind(), .0002, .02)
            for p in (sand, bead)]
    assert rows[0].impulse_ns[2] == -1 / 60
    assert rows[1].impulse_ns[2] == 1 / 60
    grain, hit = [r.drives()[0] for r in rows]
    assert grain.process == "grain" and hit.process == "bead"
    assert grain.work_j == hit.work_j == 1 / 60
    assert grain.radius_m == .0002
    with pytest.raises(ValueError, match="independent loss"):
        replace(rows[0], loss_j=0.).drives()


def test_unverified():
    s = summary()
    s.substep_forces.contact_points["solve_sequence"][0] = -1
    with pytest.raises(ValueError, match="unverified"):
        extract(s)
    s = summary()
    s.substep_forces.contact_points["solver_row"][1] = 0
    with pytest.raises(ValueError, match="duplicate"):
        extract(s)
    s = summary()
    s.substep_forces.contact_points["body1"][0] = 0
    s.substep_forces.arrays["body1"][0] = 0
    with pytest.raises(ValueError, match="shape owner"):
        extract(s)


def test_rolling():
    s = summary()
    p = s.substep_forces.contact_points
    p["torque_on_body0_contact_nm"][1, 0] = -.1
    p["relative_angular_velocity_rad_s"][1, 0] = 2
    model = inventory()
    row = extract(s)[1].transfer(model, model.bind(), .0002, .02)
    hit, roll = row.drives()
    assert hit.process == "bead"
    assert roll.process == "rolling"
    assert roll.work_j == pytest.approx(.1 / 60)


def run(contents, model, **options):
    ctx = NS(scene={}, ep_spec=NS(params={"contents": contents}))
    env = environment(ctx)
    env.cfg.decimation = 2
    env.cfg.sim = NS(physics=NS(num_substeps=1))
    env._automatic_contact_runtime = None
    env._automatic_contact_recorder = NS(
        capture_substeps=True, body_labels=inventory().labels,
        _shape_body_cpu=inventory().owners,
    )
    env._append_work = lambda forces: None
    task = strict_audio.configure(shake_sort(), lambda ctx: model, **options)
    assert strict_audio.start(env, ctx, task)
    ctx.strict_receiver.capture(env, summary())
    env.sim.step += 2
    strict_audio.publish(env, ctx)
    events = ctx.strict_receiver.drive.mixer.events
    assert sum(event.process == "bead" for event in events) == 1
    assert sum(event.process == "grain" for event in events) > 1
    return strict_audio.finish(ctx, 1)


def test_blind_replay(tmp_path):
    recording = run((1, 2, 0), calibration())
    blind = run((0, 1, 2), calibration())
    np.testing.assert_array_equal(blind.pressure, recording.pressure)
    assert not np.any(recording.pressure[:, :1000])
    assert np.any(recording.pressure[:, 1000:])
    path = tmp_path / "fill.npz"
    recording.save(path)
    actual = replay(path)
    np.testing.assert_array_equal(actual.patches, blind.patches)
    with pytest.raises(ValueError, match="checksum"):
        replace(actual, digest="bad").verify()


def test_missing():
    with pytest.raises(ValueError, match="independent losses"):
        run((), None)
    with pytest.raises(ValueError, match="receiver"):
        run((), replace(calibration(), paths=()))
    with pytest.raises(ValueError, match="grain"):
        refs = calibration().references[1:]
        run((), replace(calibration(), references=refs))
