"""Signed three-axis resultant per jaw, in world newtons, with reset validity."""
import numpy as np
import warp as wp
from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable


@wp.kernel
def _vectors(forces: wp.array(dtype=wp.vec3, ndim=2), valid: wp.array(dtype=wp.float32),
             indices: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.float32, ndim=2)):
    world, jaw, axis = wp.tid()
    out[world, 3 * jaw + axis] = forces[world, indices[jaw]][axis] * valid[world]


def jaw_body_indices(env):
    """Resolve the two gripping bodies by profile name, excluding linkage matches."""
    names = list(env.scene["contact"].sensor_names)
    required = env.robot_profile.finger_bodies
    if len(required) != 2 or any(names.count(name) != 1 for name in required):
        raise ValueError(f"force group requires unique bodies {required}, sensor reports {names}")
    return [names.index(name) for name in required]


def jaw_indices_warp(env):
    if not hasattr(env, "_force_body_indices"):
        env._force_body_indices = wp.array(jaw_body_indices(env), dtype=wp.int32, device=env.device)
    return env._force_body_indices


def _validity(env):
    reset = getattr(env, "_force_reset_step", None)
    if reset is None:
        return np.ones(int(env.num_envs), np.float32)
    return (int(env.sim.get_physics_step_count()) > reset).astype(np.float32)


@generic_io_descriptor_warp(out_dim=6, observation_type="GripperState")
@warp_capturable(False)
def contact_vectors(env, out):
    forces = env.contact_force_warps()
    indices = jaw_indices_warp(env)
    if forces.shape[0] != env.num_envs:
        raise ValueError(f"force sensor environment count differs: {forces.shape}")
    valid = wp.array(_validity(env), dtype=wp.float32, device=env.device)
    wp.launch(_vectors, dim=(env.num_envs, 2, 3), inputs=[forces, valid, indices, out], device=env.device)


@generic_io_descriptor_warp(out_dim=1, observation_type="GripperState")
@warp_capturable(False)
def contact_validity(env, out):
    wp.copy(out, wp.array(_validity(env).reshape(-1, 1), dtype=wp.float32, device=env.device))
