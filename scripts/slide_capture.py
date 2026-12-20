"""Save pair evidence for a controlled Slide friction diagnostic."""

from pathlib import Path

import numpy as np

TASK = "SenseTwin-Sonic-Slide-v0"
OUT = Path("outputs/pbr_acoustic_preview/empirical/slide")


def position(env, name):
    return env.scene[name].data.root_link_pose_w.torch[0, :3].cpu().numpy()


def forces(pair):
    import warp as wp

    contacts = pair.manager.get_contacts()
    n = int(contacts.rigid_contact_count.numpy()[0])
    if n > contacts.rigid_contact_max:
        raise RuntimeError("contact overflow")
    a = wp.to_torch(contacts.rigid_contact_shape0)[:n].long()
    b = wp.to_torch(contacts.rigid_contact_shape1)[:n].long()
    sign = (pair.first[a] & pair.second[b]).float()
    sign -= (pair.first[b] & pair.second[a]).float()
    force = wp.to_torch(contacts.force)[:n, :3]
    return (sign[:, None] * force).sum(0).cpu().numpy()


def push(env, delta):
    import torch

    body = env.scene["specimen"]
    vel = body.data.root_com_vel_w.torch.clone()
    vel[:, 0] += delta
    vel[:, 3:] = 0
    ids = torch.tensor([0], device=env.device)
    body.write_root_link_velocity_to_sim_index(
        root_velocity=vel, env_ids=ids)


def record(env):
    """Post-step rows contain both centers, pair force and applied delta vx.

    Specimen precedes support. Force acts on specimen. All vectors use
    world xyz in SI. For each step after the first, the measured relative
    displacement ends at that row and uses that row's solved force.
    """
    env.reset(seed=42)
    dt = env.cfg.sim.dt
    rows = []
    for step in range(round(2.65 / dt)):
        t = step * dt
        phase = np.clip(t - 0.1, 0, 2.4) / 1.2
        goal = 0.5 - 0.053 * np.cos(2 * np.pi * phase)
        x = position(env, "specimen")[0]
        vx = env.scene["specimen"].data.root_com_vel_w.torch[0, 0].item()
        delta = np.clip(1600 * (goal - x) - 80 * vx, -7, 7) * dt
        push(env, delta)
        env.sim.step(render=False)
        env.scene.update(dt)
        rows.append((*position(env, "specimen"), *position(env, "support"),
                     *forces(env.pair_force), delta))
    return np.array(rows)


def main():
    import torch
    from sensetwin.envs import registry

    cfg = registry.load_cfg(TASK)()
    cfg.robot = "franka_panda"
    cfg.sim.dt = 1 / 600
    cfg.sim.physics.num_substeps = 1
    cfg.sim.physics.solver_cfg.impratio = 0.1
    cfg.sim.physics.solver_cfg.update_data_interval = 1
    cfg.surface_friction = 0.12
    cfg.contact_materials["*/AudioSupport/*"].update(mu=cfg.surface_friction)
    cfg.hydroelastic_grasp = False
    cfg.scene.specimen.init_state.pos = (0.447, 0.1, 0.05)
    cfg.sensors.entries = tuple(
        s for s in cfg.sensors.entries if s.kind == "contact")
    env = registry.load_env(TASK)(cfg)
    try:
        with torch.inference_mode():
            rows = record(env)
        print("Captured", len(rows), "steps on", env.device)
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(OUT / "capture.npz", rows=rows, mu=cfg.surface_friction,
                 dt=cfg.sim.dt, device=str(env.device))
    finally:
        env.close()


if __name__ == "__main__":
    main()
