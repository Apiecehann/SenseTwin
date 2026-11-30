"""World-force signs and reset zeros survive the declared six-channel MDP."""
from types import SimpleNamespace
import numpy as np
import warp as wp

from tasks.mdp.force import contact_vectors
from tasks.config_file import load_task_config

def named_env(**kwargs):
    return SimpleNamespace(
        scene={"contact": SimpleNamespace(sensor_names=["left", "right"])},
        robot_profile=SimpleNamespace(finger_bodies=("left", "right")), **kwargs)



def test_signed_world_force_components_and_no_contact():
    forces = wp.array(np.array([[[1, -2, 3], [-4, 5, -6]], [[0, 0, 0], [0, 0, 0]]], np.float32),
                      dtype=wp.vec3, device="cpu")
    out = wp.zeros((2, 6), dtype=wp.float32, device="cpu")
    env = named_env(num_envs=2, device="cpu", contact_force_warps=lambda: forces)
    contact_vectors(env, out)
    np.testing.assert_array_equal(out.numpy(), [[1, -2, 3, -4, 5, -6], [0, 0, 0, 0, 0, 0]])
    forces.zero_()
    contact_vectors(env, out)
    np.testing.assert_array_equal(out.numpy(), 0)


def test_force_is_opt_in_and_describes_its_physical_quantity():
    from tasks.spec_observation import force_groups
    cfg = load_task_config("examples/configs/cube-plate-rgbd.yml")
    assert cfg.sensors.force_observe is True
    cfg.sensors.force_observe = False
    assert force_groups(cfg) == ()
    cfg.sensors.force_observe = True
    group, = force_groups(cfg)
    assert group.metadata["units"] == "N"
    assert group.metadata["coordinate_frame"] == "world"
    assert group.metadata["torque"] == "unsupported"
    assert group.metadata["privileged"] is False
    assert len(group.metadata["body_order"]) == 2


def test_reset_has_explicit_invalidity_until_a_new_physics_step():
    from tasks.mdp.force import contact_validity
    forces = wp.array(np.ones((2, 2, 3), np.float32) * 50, dtype=wp.vec3, device="cpu")
    env = named_env(num_envs=2, device="cpu", contact_force_warps=lambda: forces,
                          _force_reset_step=np.array([100, 99]),
                          sim=SimpleNamespace(get_physics_step_count=lambda: 100))
    values = wp.zeros((2, 6), dtype=wp.float32, device="cpu")
    valid = wp.zeros((2, 1), dtype=wp.float32, device="cpu")
    contact_vectors(env, values)
    contact_validity(env, valid)
    np.testing.assert_array_equal(values.numpy()[0], 0)
    np.testing.assert_array_equal(values.numpy()[1], 50)
    np.testing.assert_array_equal(valid.numpy().ravel(), [0, 1])


def test_named_bodies_exclude_extra_matches_and_preserve_declared_order():
    import pytest
    forces = wp.array(np.array([[[90,90,90], [-4,5,-6], [1,-2,3], [80,80,80]]], np.float32),
                      dtype=wp.vec3, device="cpu")
    env = named_env(num_envs=1, device="cpu", contact_force_warps=lambda: forces)
    env.scene["contact"].sensor_names = ["extra_a", "right", "left", "extra_b"]
    out = wp.zeros((1,6), dtype=wp.float32, device="cpu")
    contact_vectors(env,out)
    np.testing.assert_array_equal(out.numpy(), [[1,-2,3,-4,5,-6]])
    del env._force_body_indices
    env.scene["contact"].sensor_names = ["left", "left", "right", "extra"]
    with pytest.raises(ValueError, match="unique bodies"):
        contact_vectors(env,out)



def test_controller_jaw_loads_use_the_same_two_named_bodies_as_observations():
    from tasks.env_channels import _Channels
    forces = wp.array(np.array([[[0, 0, 0], [0, 0, 5], [3, 4, 0], [0, 0, 0]]], np.float32),
                      dtype=wp.vec3, device="cpu")
    env = named_env(num_envs=1, device="cpu", contact_force_warps=lambda: forces)
    env.scene["contact"].sensor_names = ["linkage_left", "right", "left", "linkage_right"]
    np.testing.assert_array_equal(_Channels.jaw_forces(env).numpy(), [[5, 5]])


def test_magnitude_observation_does_not_write_linkage_matches_past_two_columns():
    from tasks.mdp.observations import gripper_contact_forces
    forces = wp.array(np.array([[[70, 0, 0], [0, 0, 12], [3, 4, 0], [80, 0, 0]]], np.float32),
                      dtype=wp.vec3, device="cpu")
    env = named_env(num_envs=1, device="cpu", contact_force_warps=lambda: forces)
    env.scene["contact"].sensor_names = ["linkage_left", "right", "left", "linkage_right"]
    out = wp.zeros((1, 2), dtype=wp.float32, device="cpu")
    gripper_contact_forces(env, out)
    np.testing.assert_array_equal(out.numpy(), [[5, 12]])
