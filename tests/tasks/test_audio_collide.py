"""A moved receiver alone does not prove a released impact (tasks section 20)."""

from collections import Counter
import numpy as np
import pytest

from tasks.audio_motion.collide import EVIDENCE_FIELDS, STATE_DIM, CollideCfg, CollideTask, collision_conditions
from tasks.audio_motion.collide_geometry import BLOCKS, block_geometry


@pytest.mark.parametrize("change", [
    {"free_collision": 0}, {"receiver_travel_m": 0.03}, {"max_speed_m_s": 0.02},
    {"max_angular_speed_rad_s": 0.2}, {"min_upright": 0.9},
    {"max_height_error_m": 0.01}, {"tool_clearance_m": 0.03}, {"robot_load_n": 1.0},
    {"invalid": 1}, {"total_impulse_n_s": float("nan")}, {"free_collision": float("inf")},
])
def test_free_impact_and_both_bodies_settling_are_required(change):
    values = dict.fromkeys(EVIDENCE_FIELDS, 0.0)
    values.update(free_collision=1, receiver_travel_m=0.1, min_upright=1, tool_clearance_m=0.2)
    assert all(collision_conditions(values).values())
    assert not all(collision_conditions(values | change).values())
    assert not all(collision_conditions({}).values())


@pytest.mark.parametrize("name", BLOCKS)
def test_visual_and_collision_geometry_has_correct_mass_and_closed_topology(name):
    (points, faces), (mass, centre, inertia) = block_geometry(name)
    spec = BLOCKS[name]
    np.testing.assert_allclose(np.ptp(points, axis=0), spec["size"])
    upper = np.prod(spec["size"]) * spec["density"]
    assert 0.98 * upper < mass < upper
    np.testing.assert_allclose(centre, 0, atol=1e-12)
    assert np.linalg.eigvalsh(inertia).min() > 0
    edges = Counter(tuple(sorted((a, b))) for face in faces for a, b in zip(face, np.roll(face, 1)))
    assert set(edges.values()) == {2}


def test_registered_variant_records_all_evidence_and_owns_its_presentation():
    from tasks.registry import registration
    from tasks.audio_physical.catalog import TASKS

    cfg = CollideCfg()
    task = CollideTask(cfg)
    state = next(g for g in task.spec.observations.groups if g.name == "privileged")
    assert state.dim == STATE_DIM == 45
    fields = task.spec.metadata["state_fields"]
    assert fields["free_collision"] == [33, 34]
    assert fields["invalid"] == [44, 45]
    assert cfg.episode.success_hold_steps(cfg.sim.dt * cfg.decimation) == 15
    assert cfg.scenery == "factory" and cfg.sensors.renderer == "ovrtx"
    assert TASKS["collide"].selector_args == ("--task", cfg.meta.task_id)
    assert TASKS["collide"].controller == "audio_collide"
    assert registration(cfg.meta.task_id).env_entry == "tasks.audio_motion.collide:CollideEnv"
