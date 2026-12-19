"""Bounded native contact readback for the A04 blade on stoneware."""

import os

import numpy as np
import pytest

from sensetwin.sim.backends.newton_solver_diagnostics import diagnose_point


class _Observed(Exception):
    """The first rejected energy prefix has been published."""


def _materials(solver, point, shapes):
    model = solver.mjw_model
    contact = solver.mjw_data.contact
    geom = contact.geom.numpy()[point]
    print("Newton mu", solver.model.shape_material_mu.numpy()[shapes])
    priority = model.geom_priority.numpy()[geom]
    friction = model.geom_friction.numpy()[0, geom]
    print("geom", geom, priority, friction)
    print("geom reference", model.geom_solref.numpy()[0, geom])
    print("solref", contact.solref.numpy()[point],
          "solreffriction", contact.solreffriction.numpy()[point],
          "solimp", contact.solimp.numpy()[point])
    print("dt", model.opt.timestep.numpy(),
          "impratio", model.opt.impratio_invsqrt.numpy() ** -2)
    mu = contact.friction.numpy()[point, :2]
    assert priority[0] == priority[1]
    np.testing.assert_allclose(mu, max(friction[:, 0]))
    return mu


def _cone(force, mu, gap):
    # Regularized dual feasibility and complementarity for an ellipse.
    primal = force[0] - np.linalg.norm(force[1:] / mu)
    dual = gap[0] - np.linalg.norm(gap[1:] * mu)
    print("cone margin N", primal, "dual margin m/s^2", dual,
          "complementarity", force @ gap)
    assert primal >= -1e-5 * max(1., force[0])


def _point(solver, contacts, i, dt, shapes):
    data = solver.mjw_data
    contact = data.contact
    frame = contact.frame.numpy()[i].astype(float)
    xyz = contacts.force.numpy()[i, :3].astype(float)
    print("point", i, shapes, contact.pos.numpy()[i],
          "gap", contact.dist.numpy()[i], contact.includemargin.numpy()[i])
    print("frame", frame, "world force on first", xyz)
    mu = _materials(solver, i, shapes)
    force = -frame @ xyz
    print("local", force, "mu", mu, "scaled tangent",
          np.linalg.norm(force[1:] / mu))
    p = diagnose_point(solver, contacts, i, dt)
    _cone(force, mu, p.reference_gap)
    print("efc", p.rows, "state", p.state, "iterations", p.iterations)
    print("vel", p.velocity, p.post_projection, "work J", p.midpoint_work)
    print("reference", p.reference, "D", p.weight,
          "reference gap", p.reference_gap)
    print("max impulse errors (export, assembly, dynamics)",
          np.max(abs(p.export_error)),
          np.max(abs(p.assembly_error)), np.max(abs(p.dynamics_error)))
    np.testing.assert_allclose(p.impulse, force * dt, atol=1e-8)
    return p, frame, shapes


def _pair(solver, contacts, dt, specs):
    n = int(contacts.rigid_contact_count.numpy()[0])
    a = contacts.rigid_contact_shape0.numpy()[:n]
    b = contacts.rigid_contact_shape1.numpy()[:n]
    blade, plate = specs["blade_plate"]
    pair = np.flatnonzero(
        (np.isin(a, list(blade)) & np.isin(b, list(plate)))
        | (np.isin(b, list(blade)) & np.isin(a, list(plate))))
    address = solver.mjw_data.contact.efc_address.numpy()
    np.testing.assert_allclose(solver.mjw_model.opt.timestep.numpy(), dt)
    return {
        i: _point(solver, contacts, i, dt, [a[i], b[i]])
        for i in pair if address[i, 0] >= 0
    }


def _compare(batch, current, failure):
    sub = failure["substep"]
    data = batch.contact_points
    bounds = np.cumsum(np.r_[0, data["point_count"]])
    print("failure", failure)
    assert batch.sample_index == failure["sample_index"]
    for i in range(bounds[sub], bounds[sub + 1]):
        row = data["solver_row"][i]
        if row in current[sub]:
            yield _compare_row(data, i, current[sub][row])


def _compare_row(data, i, native):
    p, frame, shapes = native
    sign = -1 if shapes[0] == data["shape0"][i] else 1
    before = sign * frame @ data["relative_velocity_m_s"][i]
    after = sign * frame @ data["post_relative_velocity_m_s"][i]
    print("joined", data["solver_row"][i], shapes, p.rows,
          "velocity differences", before - p.velocity,
          after - p.post_projection, "native work J", p.midpoint_work)
    np.testing.assert_allclose(before, p.velocity, atol=1e-5)
    np.testing.assert_allclose(after, p.post_projection, atol=1e-5)
    return p


def _install(env, observations):
    from sensetwin.sim.backends.newton_contact_snapshot import _rigid_solver

    recorder = env._automatic_contact_recorder
    solver = _rigid_solver(env.sim.physics_manager)
    capture = recorder.capture
    preview = env._preview_audio
    publish = preview.publish
    current = []

    def record(contacts, before, dt, **kwargs):
        capture(contacts, before, dt, **kwargs)
        specs = preview.evidence.header["specs"]
        print("sample and substep", preview.evidence.index, len(current))
        current.append(_pair(solver, contacts, dt, specs))

    def check(scene):
        batch = preview.evidence.pending
        publish(scene)
        failure = preview.evidence.cursor.failure
        if failure is not None:
            observations.extend(_compare(batch, current, failure))
            raise _Observed
        current.clear()

    recorder.capture = record
    preview.publish = check


@pytest.mark.skipif(
    os.environ.get("SENSETWIN_A04_CONSTRAINTS") != "1",
    reason="requires A04 assets, CUDA and OVRTX",
)
def test_a04_constraints(monkeypatch, tmp_path):
    from sensetwin.envs.sim2real_bench import harness_env, harness_run
    from sensetwin.envs.sim2real_bench.aud04_spatula_scrape import (
        spatula_scrape,
    )
    from sensetwin.envs.sim2real_bench.harness import run_benchmark_task

    configure = harness_env.benchmark_cfg
    enable = harness_run._enable_audio
    observations = []

    def eager(*args, **kwargs):
        cfg = configure(*args, **kwargs)
        cfg.sim.physics.use_cuda_graph = False
        return cfg

    def observe(env, headless):
        enable(env, headless)
        _install(env, observations)

    monkeypatch.setattr(harness_env, "benchmark_cfg", eager)
    monkeypatch.setattr(harness_run, "_enable_audio", observe)
    with pytest.raises(_Observed):
        run_benchmark_task(
            spatula_scrape(), out_dir=tmp_path, seed=42, max_steps=340,
            width=640, height=640, tactile_type="xense",
        )
    assert observations
    work = np.sum([p.midpoint_work for p in observations], axis=0)
    print("normal and tangent work J", work)
    assert work[0] > 0
