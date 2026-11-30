"""Goal arrival alone cannot complete a push (tasks section 21)."""

from collections import Counter
from pathlib import Path
import numpy as np
import pytest
from pxr import Usd, UsdPhysics
from tasks.push.audio import AudioPushCfg, AudioPushTask, EVIDENCE_FIELDS, STATE_DIM, pushing_conditions
from tasks.push.audio_geometry import SIZE, DENSITY, block_geometry


@pytest.fixture(scope="module")
def cfg():
    return AudioPushCfg()


@pytest.mark.parametrize("change", [
    {"goal_error_m": 0.009}, {"yaw_error_rad": 0.15}, {"upright": 0.99},
    {"height_m": 0.024}, {"speed_m_s": 0.02}, {"angular_speed_rad_s": 0.2},
    {"robot_peak_load_n": 1.0}, {"tool_clearance_m": 0.15},
    {"pushed_distance_m": 0.05}, {"table_peak_load_n": 0.0}, {"invalid": 1.0},
    {"pushed_distance_m": float("nan")}, {"tool_clearance_m": float("inf")},
])
def test_push_requires_supported_contact_travel_and_real_withdrawal(cfg, change):
    good = dict.fromkeys(EVIDENCE_FIELDS, 0.0)
    good.update(upright=1.0, height_m=0.02, table_peak_load_n=0.9,
                tool_clearance_m=0.2, pushed_distance_m=0.2)
    assert all(pushing_conditions(good, cfg).values())
    assert not all(pushing_conditions(good | change, cfg).values())
    assert not all(pushing_conditions({}, cfg).values())


def test_block_mesh_is_closed_and_nominal_density_sets_mass():
    (points, faces), (mass, centre, inertia) = block_geometry()
    np.testing.assert_allclose(np.ptp(points, axis=0), SIZE)
    assert 0.98 * np.prod(SIZE) * DENSITY < mass < np.prod(SIZE) * DENSITY
    np.testing.assert_allclose(centre, 0, atol=1e-12)
    assert np.linalg.eigvalsh(inertia).min() > 0
    edges = Counter(tuple(sorted((a, b))) for face in faces for a, b in zip(face, np.roll(face, 1)))
    assert set(edges.values()) == {2}


def test_painted_goal_has_no_collision_or_rigid_body(cfg):
    stage = Usd.Stage.Open(cfg.scene.goal.spawn.usd_path)
    assert len([p for p in stage.Traverse() if p.GetName().startswith("line_")]) == 4
    assert not any(p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI)
                   for p in stage.Traverse())


def test_registered_variant_owns_presentation_and_records_evidence(cfg):
    from tasks.registry import registration
    from tasks.audio_physical.catalog import TASKS
    from tasks.audio_physical.place import PlaceCfg

    task = AudioPushTask(cfg)
    assert next(g.dim for g in task.spec.observations.groups if g.name == "privileged") == STATE_DIM == 27
    assert task.spec.metadata["state_fields"]["pushed_distance_m"] == [24, 25]
    assert cfg.block_mass == block_geometry()[1][0]
    assert cfg.episode.success_hold_steps(cfg.sim.dt * cfg.decimation) == 15
    assert cfg.scenery == "factory" and cfg.sensors.renderer == "ovrtx"
    scene = cfg.sensors.of_kind("camera")[0]
    place = PlaceCfg().sensors.of_kind("camera")[0]
    assert (scene.eye, scene.lookat, scene.fov_deg) == (place.eye, place.lookat, place.fov_deg)
    assert TASKS["push"].selector_args == ("--task", cfg.meta.task_id)
    assert TASKS["push"].controller == "push_scripted"
    assert registration(cfg.meta.task_id).env_entry == "tasks.push.audio:AudioPushEnv"
    assert not (Path(__file__).resolve().parents[2]/"examples/configs/audio-push.yml").exists()
