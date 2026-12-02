"""Metric camera arrays in the existing observation manager."""
import numpy as np
import warp as wp

from sensetwin.sim.backends import warp_capturable
from sensetwin.sensors.vision.camera import camera_entity_name
from sensetwin.sensors.vision.camera_sample import sample_camera
from sensetwin.envs.sensed import simulation_time


@warp_capturable(False)
def camera_geometry(env, out, *, views, height, width, out_dim, modality):
    mounts = {mount.name: mount for mount in env.cfg.sensors.resolved_mounts()}
    now = simulation_time(env)
    step_id = int(env.sim.get_physics_step_count())
    depth_profile = str(getattr(env.cfg.sensors, "depth_profile", "clean") or "clean")
    values = [
        sample_camera(
            env.scene[camera_entity_name(view)],
            mounts[view].lens,
            now,
            step_id=step_id,
            depth_profile=depth_profile,
            view_name=view,
        ).values(modality)
        for view in views
    ]
    row = np.stack(values, axis=1).reshape(int(env.num_envs), -1)
    if row.shape != (int(env.num_envs), int(out_dim)):
        raise ValueError(f"{modality} observation shape {row.shape} differs from declared {out_dim}")
    wp.copy(out, wp.array(np.ascontiguousarray(row), dtype=wp.float32, device=env.device))
