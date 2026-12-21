"""Exercise the A04 solver-to-microphone path with Newton CPU evidence."""

from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace as NS
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import audio_archive as archive
from sensetwin.envs.sim2real_bench.audio_replay import replay
from sensetwin.envs.sim2real_bench.audio_preview import BenchSession, MIC
from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.envs.sim2real_bench.audio_solver import drive
from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv
from sensetwin.envs.sim2real_bench.collector_audio_pbr import (
    _BenchLibrary, _BenchRenderer, _library_path, _voice, render_contacts,
)
from sensetwin.sim.backends.newton_contact_accumulator import (
    PairAcousticAccumulator,
)
from tests.envs.test_benchmark_audio_ports import _header
from tests.envs.test_benchmark_audio_preview import _preview, _read
from tests.sim.test_newton_contact_accumulator import _contacts, _model, _state

PAIR = "blade_plate"
STEPS = 32
DT = 1 / (30 * STEPS)
POS = (.495, -.075, .013)


def _environment():
    env, state, contacts = _preview(substeps=STEPS)
    env.task.task_id = _header()["task"]
    env.task.verify_a04_preview = True
    observer = env._contact_audio_observer
    observer.reset()
    observer.specs = {PAIR: ([0], [1])}
    model = observer.model
    rows = _header()["colliders"][:2]
    model.shape_type = [x["kind"] for x in rows]
    model.shape_scale = [x["scale"] for x in rows]
    model.shape_transform = [x["transform"] for x in rows]
    return env, state, contacts


def _capture(env, *, speed=.12, fault=False):
    options = BenchmarkEnv._recorder(dict, None, False, True, env.task)
    acc = PairAcousticAccumulator(
        "cpu", 4, capture_substeps=options["capture_substeps"],
        substep_force_capacity=32,
        tolerate_invalid=options["tolerate_invalid"])
    acc.bind(_model(shape_world=(0, 0, 1, 1)))
    evidence = env._preview_audio.evidence
    acc.seek(evidence.start_s, evidence.index)
    before = _state((speed, 0, -.06), positions=[POS] * 4)
    after = _state((speed, 0, 0), positions=[POS] * 4)
    slip = _contacts([(0, 1)], [(-.25, 0, 4., 0, 0, 0)])
    empty = _empty(fault)
    try:
        for i in range(STEPS):
            rows = slip if i == 12 else empty
            acc.capture(rows, before, None, DT, state_post=after)
        return acc.read_summary(evidence.start_s + 1 / 30)
    finally:
        acc.close()


def _empty(fault):
    if fault:
        return _contacts([(0, 1)], [(0,) * 6], normals=[(np.nan, 0, 0)])
    return _contacts([], [])


def _record(tmp_path, *, fault, verify=True):
    env, _, _ = _environment()
    env.task.verify_a04_preview = verify
    observer = env._contact_audio_observer
    with ExitStack() as stack:
        archive.start(env, tmp_path, stack, False)
        env._episodes[0].context.time_s = 0.
        env.sim.step += 1
        observer.capture_pre_step()
        observer.sample(0., world=0)
        env._read_work(_capture(env, fault=fault))
        preview = env._preview_audio
        if verify:
            frame = {"audio:mic": {"values": _read(env)}}
            preview.archive.verify(preview, frame)
        archive.finish(env)
    hits, _ = env.drain_contact_audio()
    return preview, hits, env.drain_contact_work()


@pytest.mark.parametrize("fault", [False, True])
def test_solved_replay_preserves_raw_faults_and_strike(tmp_path, fault):
    preview, hits, work = _record(tmp_path, fault=fault)
    impact, = hits
    assert impact.time_s == 12 * DT
    assert impact.energy_j == pytest.approx(.5 * .06 * 4 * DT)
    assert impact.energy_j < .002
    assert work[0].friction_work_j == pytest.approx(.25 * .12 * DT)
    path = tmp_path / archive.ARCHIVE
    with ZipFile(path) as z:
        batch = archive.decode(z.read("0.npz"), preview.evidence.header, 0)
    assert len(batch.contact_points["fault_code"]) == 31 * fault
    assert np.isnan(batch.contact_points["fault_normal_a_to_b"][:, 0]).all()
    online, *_ = _record(tmp_path, fault=fault, verify=False)
    np.testing.assert_array_equal(online.pressure, preview.pressure)
    wave, details = replay(path, 1, rigid_work="trace")
    np.testing.assert_array_equal(wave, preview.pressure)
    flight = int(np.linalg.norm(np.subtract(POS, MIC)) * SR / C_AIR)
    first = 600 + flight
    assert not wave[:first].any() and wave[first:first + 5].any()
    mix, hit, slip, _ = render_contacts(None, 1/30, 42, hits, work)
    for channel in (hit, slip):
        assert not channel[:first].any() and channel[first:first + 5].any()
    np.testing.assert_allclose(wave, mix, atol=1e-9)
    assert details["mel_max_abs_error"] == 0
    audit = details["source_audit"]
    assert audit["complete"] is not fault
    assert audit["fault_rows"] == 31 * fault
    assert audit["signed_normal_j"] == pytest.approx(-impact.energy_j)
    assert audit["signed_slide_j"] == pytest.approx(-.25 * .12 * DT)
    assert audit["exposure_pa2_s"] > 0
    assert len(audit["strikes"]) == 1


def _solve(data, *, observer=None, start=0.):
    if observer is None:
        observer = NS(solved={}, specs={PAIR: ([0], [1])},
                      friction={0: []}, events={0: []})
    episode = NS(context=NS(time_s=start))
    drive(observer, [episode], {}, DT, data)
    return observer


def _points():
    env, *_ = _environment()
    return _capture(env).substep_forces.contact_points


def test_gap_delay_rearm_and_quiet_baseline():
    points = _points()
    points["gap_valid"][:] = 1
    points["signed_gap_m"][:] = .06 * DT / 2
    observer = _solve(points)
    first, = observer.events[0]
    assert first.time_s == pytest.approx(12.5 * DT)
    for i in (1, 2):
        _solve(points, observer=observer, start=i / 30)
        assert not observer.events[0]
    _solve(points, observer=observer, start=.2)
    assert len(observer.events[0]) == 1
    points["signed_gap_m"][:] = .06 * DT * 2
    assert not _solve(points).events[0]
    points["point_count"][:] = np.roll(points["point_count"], -12)
    points["signed_gap_m"][:] = 0
    assert not _solve(points).events[0]


def _field(renderer, points):
    row, = _solve(points).friction[0]
    obs, _ = _voice(None, 1 / 30, 42, (PAIR, "surface"),
                    [row], batch=renderer.native_batch)
    return obs._bench_excitation[600:650]


def test_retrace_neighbor_and_speed_use_local_surface():
    renderer = _BenchRenderer(_BenchLibrary(), _library_path())
    points = _points()
    initial = _field(renderer, points)
    assert initial.std() > 0
    points["point_world_m"] += 1
    np.testing.assert_array_equal(_field(renderer, points), initial)
    points["point1_local_m"][0, 1] += .0001
    assert not np.array_equal(_field(renderer, points), initial)
    points["point1_local_m"][0, 1] = 0
    for name in ("relative_velocity_m_s", "post_relative_velocity_m_s"):
        points[name][0, 0] *= 2
    assert not np.array_equal(_field(renderer, points), initial)
    for name in ("relative_velocity_m_s", "post_relative_velocity_m_s"):
        points[name][0, 0] *= -.5
    points["force_on_body0_world_n"][0, 0] *= -1
    points["point0_local_m"][0, 0] = -.12 * DT
    points["point1_local_m"][0, 0] = .12 * DT
    np.testing.assert_allclose(_field(renderer, points)[::-1], initial,
                               rtol=1e-4, atol=1e-6)


def test_field_repeats_at_later_time_without_a_second_voice():
    row, = _solve(_points()).friction[0]
    later = replace(row, time_s=row.time_s + 1 / 30)
    audio, _, _, info = render_contacts(None, .1, 42, [], [row])
    shifted, *_ = render_contacts(None, .1, 42, [], [later])
    assert len(info["voices"]) == 1
    assert info["surface_evidence"]
    assert audio.any()
    np.testing.assert_allclose(audio[:-1600], shifted[1600:], atol=1e-9)


def test_warm_surface_voice_and_tail_match_whole_clip():
    row, = _solve(_points()).friction[0]
    session = BenchSession(64, 16)
    chunks, records = [], []
    for frame in range(3):
        rows = [_moving(row, frame * STEPS + i) for i in range(STEPS)]
        audio, _ = session.render(None, frame / 30, 1 / 30, [], rows)
        chunks.append(audio)
        records.extend(rows)
    full, *_ = render_contacts(None, .1, 42, [], records)
    np.testing.assert_allclose(np.concatenate(chunks), full, atol=1e-8)


def _moving(row, index):
    from copy import deepcopy
    item = replace(deepcopy(row), time_s=index * DT)
    _, plate = item.surfaces[0]["faces"]
    plate["anchor"][0] += index * DT * .12
    return item
