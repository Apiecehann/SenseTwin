"""A04 collider identity, solver clock and port coordinates."""

from types import SimpleNamespace as NS

import numpy as np
from newton import GeoType
import pytest

from sensetwin.envs.sim2real_bench import audio_archive as archive
from sensetwin.envs.sim2real_bench.audio_ports import (
    collider_inputs, contacts, surfaces,
)
from tests.envs.test_benchmark_audio_archive import _batches


def _header():
    model = NS(
        shape_type=[GeoType.BOX, GeoType.CYLINDER, GeoType.BOX],
        shape_scale=[(.017, .008, .00023), (.0875, .0025, 0),
                     (.017, .008, .00023)],
        shape_transform=[(.127, -.024, -.04577, 0, 0, 0, 1),
                         (0, 0, .0025, 0, 0, 0, 1),
                         (.127, .024, -.04577, 0, 0, 0, 1)])
    specs = {"blade_plate": ([0, 2], [1])}
    observer = NS(model=model, specs=specs)
    return dict(task="aud_04_spatula_scrape", specs=specs,
                observer_model=dict(shape_body=[4, 2, 4]),
                colliders=collider_inputs(observer))


def _binding():
    owner = NS(source_id="blade_plate")
    points = (NS(world=0, owner=owner, shapes=(0, 1), bodies=(4, 2),
                 ordinal=0),
              NS(world=0, owner=owner, shapes=(1, 2), bodies=(2, 4),
                 ordinal=1))
    data = dict(pose_body=[2, 4], body_pose_pre=[
        [(0, 0, 0, 0, 0, 0, 1), (.127, 0, .051, 0, 0, 1, 0)]],
        point_world_m=[(0, .024, .005), (0, -.024, .005)],
        force_on_body0_world_n=np.array([[0, 0, 1], [0, 0, 0]]),
        torque_on_body0_contact_nm=np.array([[0, 0, 0], [0, 0, 1]]))
    return NS(clock=[NS(substep_index=0, points=points)],
              contact_points=lambda: data)


def test_reversed_pair_and_two_tines_share_one_spatula():
    right, left = contacts(_header(), _binding())
    a, floor = right.ports
    b = left.ports[1]
    assert a.owner == b.owner == (0, 4)
    assert floor.owner == left.ports[0].owner == (0, 2)
    assert a.surface.name == "right_tine"
    assert b.surface.name == "left_tine"
    assert a.point_shape_m == pytest.approx((0, 0, -.00023))
    assert b.point_shape_m == pytest.approx(a.point_shape_m)
    assert floor.point_shape_m == pytest.approx((0, .024, .0025))


def test_wrong_geometry_or_ownership_rejected():
    header = _header()
    header["observer_model"]["shape_body"][2] = 5
    with pytest.raises(ValueError, match="ownership"):
        surfaces(header)
    header["colliders"][1]["scale"][0] = .09
    with pytest.raises(ValueError, match="geometry"):
        surfaces(header)


def test_no_pose_fallback():
    binding = _binding()
    del binding.contact_points()["body_pose_pre"]
    with pytest.raises(ValueError, match="step poses"):
        tuple(contacts(_header(), binding))


def test_loaded_unknown_collider_rejected():
    binding = _binding()
    binding.clock[0].points[0].shapes = (3, 1)
    with pytest.raises(ValueError, match="unsupported"):
        tuple(contacts(_header(), binding))
    binding.contact_points()["force_on_body0_world_n"].fill(0)
    assert len(tuple(contacts(_header(), binding))) == 1


@pytest.mark.parametrize("offset", [0, -1])
def test_local_drain_and_absolute_solver_clock(tmp_path, monkeypatch, offset):
    bind = archive._bind_sequence

    def verified(forces, batch, previous, index, count):
        points = forces.contact_points
        sequence = index * count + count // 2 + 1
        points["solve_sequence"] = np.array(
            [sequence, sequence + offset], dtype=np.int32)
        points["solver_row"] = np.arange(2, dtype=np.int32)
        return bind(forces, batch, previous, index, count)

    monkeypatch.setattr(archive, "_bind_sequence", verified)
    if offset:
        with pytest.raises(ValueError, match="mixed solve sequences"):
            _batches(tmp_path, monkeypatch)
        return
    _, batches = _batches(tmp_path, monkeypatch)
    assert [b.capture_sequence for b in batches] == [4, 8, 12]
    assert batches[1].contact_points["solve_sequence"].tolist() == [7, 7]


def _paired_capture(start):
    import warp as wp
    from tests.envs.test_benchmark_audio_solver import DT, STEPS, POS
    from tests.sim.test_newton_contact_accumulator import (
        PairAcousticAccumulator, _array, _contacts, _model,
    )

    def state(speed):
        poses = [(*POS, 0, 0, 0, 1)] * 2
        poses += [(.495, .165, .005, 0, 0, 0, 1)] * 2
        v = (.12, 0, speed, 0, 0, 0)
        twists = [v, (0,) * 6, (0,) * 6, v]
        return NS(body_q=_array(poses, wp.transform),
                  body_qd=_array(twists, wp.spatial_vector))

    acc = PairAcousticAccumulator(
        "cpu", 4, capture_substeps=True, substep_force_capacity=16,
        tolerate_invalid=True)
    acc.bind(_model(shape_world=(0,) * 4))
    before, after = state(-.06), state(0.)
    empty = _contacts([], [])
    rows = _contacts(
        [(0, 1), (3, 2)], [(-.25, 0, 4., 0, 0, 0)] * 2,
        points0=[(.127, -.024, -.046), (0, 0, 0)],
        points1=[(0, 0, .005), (0, 0, .005)])
    try:
        acc.seek(start, 0)
        for i in range(STEPS):
            acc.capture(rows if i == 12 else empty, before, None, DT,
                        state_post=after)
        return acc.read_summary(start + 1 / 30)
    finally:
        acc.close()


def _paired_archive(tmp_path):
    from contextlib import ExitStack
    from tests.envs.test_benchmark_audio_solver import _environment

    env, _, _ = _environment()
    observer = env._contact_audio_observer
    observer.world[:] = 0
    observer.specs["patty_target"] = ([3], [2])
    env._episodes[0].context.time_s = 0.
    with ExitStack() as stack:
        archive.start(env, tmp_path, stack, False)
        env.sim.step += 1
        observer.capture_pre_step()
        observer.sample(0., world=0)
        preview = env._preview_audio
        env._read_work(_paired_capture(preview.evidence.start_s))
        archive.finish(env)
    return preview, observer.events[0], observer.friction[0]


def test_production_graph_both_pairs_and_signed_replay(tmp_path):
    from sensetwin.envs.sim2real_bench.audio_replay import replay
    from sensetwin.envs.sim2real_bench.collector_audio_pbr import (
        render_contacts,
    )
    from tests.envs.test_benchmark_audio_solver import DT

    preview, hits, work = _paired_archive(tmp_path)
    graph = preview.session.graph
    assert list(graph.edges) == ["blade_plate", "patty_target"]
    assert [h.pair_id for h in hits] == list(graph.edges)
    assert [w.pair_id for w in work] == list(graph.edges)
    assert work[1].surfaces[0]["reverse"]
    wave, audit = replay(tmp_path / archive.ARCHIVE, 1)
    np.testing.assert_array_equal(wave, preview.pressure)
    signed = audit["source_audit"]
    assert signed["signed_slide_j"] == pytest.approx(-2 * .25 * .12 * DT)
    assert signed["signed_normal_j"] == pytest.approx(-2 * .03 * 4 * DT)
    mix, hit, slip, info = render_contacts(None, 1/30, 42, hits, work)
    assert info["engine"] == "PhysicalGraph"
    assert hit.any() and slip.any()
    np.testing.assert_array_equal(wave, mix)
    trial = preview.session.trial()
    tail, _ = trial.render(None, 1/30, 1/30, [], [])
    assert tail.any()
    assert graph.strike.window.checkpoint().stop == 1600
    again, _ = preview.session.render(None, 1/30, 1/30, [], [])
    np.testing.assert_array_equal(tail, again)


def test_port_work_covariance_and_impulse(tmp_path):
    from scipy.spatial.transform import Rotation
    from sensetwin.envs.sim2real_bench.aud04_graph_render import (
        _relative, _strikes,
    )
    from tests.envs.test_benchmark_audio_solver import DT

    preview, hits, work = _paired_archive(tmp_path)
    graph = preview.session.graph
    rot = Rotation.from_rotvec([.2, .3, .1])
    for pair, _, point, force, profile in _strikes(hits):
        edge = graph.edges[pair]
        direct = _relative(graph.traces, edge, point)
        quats = (rot * Rotation.from_quat(point["rotations"])).as_quat()
        changed = dict(point, rotations=quats)
        trace = _relative(graph.traces, edge, changed)
        np.testing.assert_allclose(trace @ rot.apply(force),
                                   direct @ force, atol=1e-12)
        velocity = np.arange(len(direct)) / 100
        assert velocity @ direct @ force == pytest.approx(
            velocity @ (trace @ rot.apply(force)))
        assert np.linalg.norm(force) * profile.sum() / 48000 == (
            pytest.approx(4 * DT))


def test_moving_point_and_in_flight_retry(tmp_path):
    from copy import deepcopy
    from dataclasses import replace
    from sensetwin.envs.sim2real_bench.audio_preview import BenchSession
    from sensetwin.envs.sim2real_bench.collector_audio_pbr import (
        MIC, render_contacts,
    )
    from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR

    _, hits, _ = _paired_archive(tmp_path)
    first = replace(deepcopy(hits[0]), time_s=1590 / SR)
    second = replace(deepcopy(first), time_s=1600 / SR)
    first.surfaces[0]["position"] = (MIC[0] + C_AIR * 80 / SR, *MIC[1:])
    second.surfaces[0]["position"] = (MIC[0] + C_AIR * 25 / SR, *MIC[1:])
    session = BenchSession(64, 16)
    opening, _ = session.render(None, 0, 1/30, [first], [])
    assert not opening.any()
    candidate = session.trial()
    broken = deepcopy(second)
    broken.surfaces[0]["bodies"][0] = 49
    with pytest.raises(ValueError, match="owners"):
        candidate.render(None, 1/30, 1/30, [broken], [])
    actual, _ = session.render(None, 1/30, 1/30, [second], [])
    assert not actual[:24].any() and actual[25:28].any()
    clip, *_ = render_contacts(None, 2/30, 42, [first, second], [])
    np.testing.assert_array_equal(actual, clip[1600:])


def test_asset_mass_and_both_tines():
    from sensetwin.envs.sim2real_bench.aud04_graph import compile_scene
    from sensetwin.sensors.audio.pbr_engine.physics.graph import element_plate

    scene = compile_scene()
    elements = scene.assembly.spec.elements
    masses = {e.id: element_plate.build_plate(e).total_mass_kg
              for e in elements}
    assert masses.pop("disc") == pytest.approx(.026)
    assert masses.pop("source") == masses.pop("target") > 0
    assert sum(masses.values()) == pytest.approx(.062)
    ports = scene.assembly.port_vectors
    assert np.linalg.norm(ports["left.face11"] - ports["right.face11"]) > 0


def test_solved_driver_payload_and_seed(tmp_path):
    from sensetwin.envs.sim2real_bench.collector_audio import render_driver
    from sensetwin.envs.sim2real_bench.collector_record import (
        friction_json, impact_export,
    )

    preview, hits, work = _paired_archive(tmp_path)
    path = tmp_path / "driver.npz"
    np.savez(path, duration_s=1 / 30, audio_seed=42,
             impulse_times=[h.time_s for h in hits],
             impulse_energy_j=[h.energy_j for h in hits],
             friction_json=friction_json(work), **impact_export(hits))
    mix, hit, slip, _ = render_driver(path, None)
    np.testing.assert_array_equal(preview.pressure, mix)
    _, other, change, _ = render_driver(path, None, seed=7)
    np.testing.assert_array_equal(hit, other)
    assert not np.array_equal(slip, change)
