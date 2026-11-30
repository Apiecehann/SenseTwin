"""Isolated real-RTX scene for test_ovrtx_replay; no GPU imports before argument parsing."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def run(out: Path) -> int:
    """Measure the same pose sequence with and without transform invalidation."""
    import importlib.util
    import json
    from dataclasses import replace
    from unittest.mock import patch

    missing = [name for name in ("ovrtx", "isaaclab_ov") if importlib.util.find_spec(name) is None]
    if missing:
        print("SKIP: missing optional dependencies: " + ", ".join(missing))
        return 77

    sys.path.insert(0, str(ROOT))
    import numpy as np
    from PIL import Image
    import torch
    import warp as wp

    from assets.cache import CacheStatus, verify_asset
    from assets.manifest import get_spec
    from hardware.sensors.camera import CAMERA_KIND
    from hardware.sensors.renderers import RENDERER_OVRTX
    from isaaclab_newton.physics.newton_manager import NewtonManager
    from runtime.cfg import InstanceCfg
    from tasks.cfg import SensorsCfg
    from tasks.config_file import load_task_config
    from tasks.move_cup.cfg import MoveCupPlayCfg
    from tasks.move_cup.env import MoveCupEnv
    from tools.replay_render_scene import _draw_frames

    if not wp.get_cuda_devices():
        print("SKIP: real RTX replay needs a CUDA device")
        return 77
    status, _ = verify_asset(get_spec("franka_panda"))
    if status is not CacheStatus.COMPLETE:
        print(f"SKIP: franka_panda is {status.value}; run: uv run python -m assets fetch franka_panda")
        return 77

    sheet = load_task_config(ROOT / "examples/configs/move-cup.yml").sensors
    fixed = replace(sheet.entry("scene"), renderer=RENDERER_OVRTX)
    assert fixed.bind == "world", "the replay regression requires a fixed camera"
    others = tuple(entry for entry in sheet.entries if entry.kind != CAMERA_KIND.name)
    cfg = MoveCupPlayCfg(sensors=SensorsCfg(entries=(*others, fixed), renderer=RENDERER_OVRTX))
    InstanceCfg(num_envs=1, seed=7).apply(cfg)
    env = MoveCupEnv(cfg)
    try:
        action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
        action[:, -1] = 1.0
        env.step(action)
        robot = env.scene["robot"]
        arm = env.arm_joint_ids_torch
        ids = torch.arange(1, dtype=torch.int64, device=env.device)
        held = robot.data.joint_pos.torch.clone()
        limits = robot.data.joint_pos_limits.torch[0, arm[0]]
        start = float(held[0, arm[0]])
        lower, upper = (float(value) for value in limits)
        assert lower <= start <= upper, (start, lower, upper)
        offset = 0.8 if start + 0.8 <= upper else -0.8
        assert lower <= start + offset <= upper, (start, offset, lower, upper)
        bent = held.clone()
        bent[:, arm[0]] += offset
        sensors = {"scene": env.scene["camera_scene"]}
        types = {"scene": ("rgb",)}
        context = env.scene.sim.render_context
        count = int(env.scene.sim.get_physics_step_count())

        def draw(position):
            robot.write_joint_position_to_sim_index(position=position[:, arm], joint_ids=arm, env_ids=ids)
            NewtonManager.forward()
            pose = NewtonManager.get_state_0().body_q.numpy().copy()
            frame = _draw_frames(env, sensors, types)["scene"]
            if hasattr(frame, "detach"):
                frame = frame.detach().cpu().numpy()
            image = np.asarray(frame)[0].copy()
            assert image.shape == (fixed.height, fixed.width, 3) and image.dtype == np.uint8
            assert int(env.scene.sim.get_physics_step_count()) == count, "a replay draw advanced physics"
            return image, pose

        # Load the stage and let the renderer's initial image history settle at A.
        for _ in range(4):
            draw(held)
        sequence = (held, held, bent, bent, held)
        with patch.object(type(context), "reset_transform_cadence", lambda self: None):
            stale = [draw(position) for position in sequence]
        fresh = [draw(position) for position in sequence]
        # Keep first-frame acceptance separate from the renderer's temporal history.
        held_a = [draw(held) for _ in range(4)]
        held_b = [draw(bent) for _ in range(4)]

        def changed(first, second):
            delta = np.abs(first.astype(np.int16) - second.astype(np.int16)).max(axis=-1)
            return float((delta > 8).mean())

        def delta_body(first, second):
            return float(np.linalg.norm(first[:, :3] - second[:, :3], axis=-1).max())

        noise = max(
            changed(stale[0][0], stale[1][0]),
            changed(stale[2][0], stale[3][0]),
            changed(fresh[0][0], fresh[1][0]),
            changed(fresh[2][0], fresh[3][0]),
        )
        # Bounds are image fractions: at most a 0.05% floor for repeat noise;
        # motion must change >0.5% of pixels and exceed the measured noise tenfold.
        quiet_limit = max(0.0005, 3.0 * noise)
        motion_floor = max(0.005, 10.0 * noise)
        metrics = {
            "passed": False,
            "seed": 7,
            "joint_offset_rad": offset,
            "joint_a_rad": start,
            "joint_b_rad": start + offset,
            "joint_limits_rad": [lower, upper],
            "held_a_repeat_fractions": [changed(a[0], b[0]) for a, b in zip(held_a, held_a[1:])],
            "held_b_repeat_fractions": [changed(a[0], b[0]) for a, b in zip(held_b, held_b[1:])],
            "held_b_first_to_last_fraction": changed(held_b[0][0], held_b[-1][0]),
            "physics_step_count": count,
            "physics_steps_during_replay": int(env.scene.sim.get_physics_step_count()) - count,
            "repeat_noise_fraction": noise,
            "quiet_limit_fraction": quiet_limit,
            "motion_floor_fraction": motion_floor,
            "stale_motion_fraction": changed(stale[1][0], stale[2][0]),
            "fresh_motion_fraction": changed(fresh[1][0], fresh[2][0]),
            "return_a_fraction": changed(fresh[1][0], fresh[4][0]),
            "stale_body_displacement_m": delta_body(stale[1][1], stale[2][1]),
            "fresh_body_displacement_m": delta_body(fresh[1][1], fresh[2][1]),
        }
        out.mkdir(parents=True, exist_ok=True)
        for name, frame in (
            ("stale_a", stale[1][0]), ("stale_b", stale[2][0]),
            ("fresh_a", fresh[1][0]), ("fresh_b", fresh[2][0]), ("return_a", fresh[4][0]),
            ("held_a_last", held_a[-1][0]), ("held_b_last", held_b[-1][0]),
        ):
            Image.fromarray(frame).save(out / (name + ".png"))
        metrics_path = out / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        assert len(np.unique(fresh[0][0].reshape(-1, 3), axis=0)) > 8, "RTX produced a flat image"
        assert metrics["stale_body_displacement_m"] > 0.02, metrics
        assert metrics["fresh_body_displacement_m"] > 0.02, metrics
        for rows in (stale, fresh):
            np.testing.assert_allclose(rows[0][1], rows[1][1], atol=1e-6, rtol=0)
            np.testing.assert_allclose(rows[2][1], rows[3][1], atol=1e-6, rtol=0)
            np.testing.assert_allclose(rows[0][1], rows[4][1], atol=1e-6, rtol=0)
        assert metrics["stale_motion_fraction"] <= quiet_limit, metrics
        assert metrics["fresh_motion_fraction"] > motion_floor, metrics
        assert metrics["return_a_fraction"] <= quiet_limit, metrics
        assert metrics["return_a_fraction"] < metrics["fresh_motion_fraction"] / 5.0, metrics
        metrics["passed"] = True
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(metrics, sort_keys=True))
        return 0
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("temp/ovrtx-review"), help="diagnostic directory (default: temp/ovrtx-review)")
    args = parser.parse_args()
    return run(args.out.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
