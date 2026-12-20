"""Record specimen to support drop trials in a registered GPU scene."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from scripts.collect_args import build_parser
from scripts.collect_setup import _configure_task
from sensetwin.envs.registry import load_env, register_all
from sensetwin.sim.backends.newton_pair_force import PairNormalForce


def configure(task):
    register_all()
    args = build_parser().parse_args([
        "--task", task, "--seed", "42", "--robot", "franka_panda",
        "--no-tactile", "--no-audio",
    ])
    cfg = _configure_task(args, task, 1)
    cfg.sensors.entries = tuple(
        e for e in cfg.sensors.entries if e.kind != "camera")
    cfg.sim.dt /= cfg.sim.physics.num_substeps
    cfg.sim.physics.num_substeps = 1
    cfg.validate()
    return load_env(task)(cfg=cfg)


def state(env, name):
    obj = env.scene[name].data
    pose = obj.root_link_pose_w.torch[0]
    return torch.cat([pose, obj.root_com_vel_w.torch[0]])


def record(env, height, seconds):
    env.cfg.scene.specimen.init_state.pos = (0.48, 0.11, height)
    env.reset(seed=42, env_ids=[0])
    meter = PairNormalForce(
        env.sim.physics_manager, ("AudioSpecimen",), ("AudioSupport",),
        1, env.device)
    dt = float(env.cfg.sim.dt)
    records = []
    for _ in range(round(seconds / dt)):
        before = torch.cat([state(env, "specimen"), state(env, "support")])
        env.sim.step(render=False)
        env.scene.update(dt)
        records.append(torch.cat([before, meter.read()]))
    return torch.stack(records).cpu().numpy()


def masses(model):
    mass = model.body_mass.numpy()
    for name in ("AudioSpecimen", "AudioSupport"):
        index, = [i for i, s in enumerate(model.body_label) if name in s]
        yield float(mass[index])


def support_dimensions(env):
    from sensetwin.content.audio_geometry.tap import BOARD_SIZE

    if env.cfg.interaction == "tap":
        return BOARD_SIZE
    return env.cfg.scene.support.spawn.size


@torch.inference_mode()
def trial(task, height, seconds):
    env = configure(task)
    try:
        model = env.sim.physics_manager.get_model()
        if not model.device.is_cuda:
            raise RuntimeError("Need CUDA for this listening probe")
        data = record(env, height, seconds)
        dims = support_dimensions(env)
        return data, dict(
            dt=float(env.cfg.sim.dt), task=task, masses=list(masses(model)),
            device=str(model.device), seed=42, support_m=dims,
        )
    finally:
        env.close()


def capture(name, out):
    task = f"SenseTwin-Sonic-{name}-v0"
    if name == "Tap":
        prior = "wood_medium"
        heights, duration = [0.11, 0.14, 0.165], 0.65
    else:
        prior = "mineral_stone"
        heights, duration = [0.18], 3.0
    trials = []
    for z in heights:
        # Isolate solver state between releases.
        with ProcessPoolExecutor(1) as pool:
            result = pool.submit(trial, task, z, duration)
            data, metadata = result.result()
            trials.append(data)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "capture.npz", trials=trials, **metadata,
        support_prior=prior, release_z_m=heights,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["Tap", "Bounce"])
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    capture(options.name, options.out)
