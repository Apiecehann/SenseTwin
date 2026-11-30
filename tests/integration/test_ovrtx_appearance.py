"""Appearance edits reach both live renderers (docs/04-hardware §9.1)."""

import json
from dataclasses import replace
import pytest

pytestmark = pytest.mark.slow


def test_seeded_paint_reaches_ovrtx_and_warp_without_moving_physics(tmp_path):
    pytest.importorskip("ovrtx")
    pytest.importorskip("isaaclab_ov")
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from assets.cache import CacheStatus, verify_asset
    from assets.manifest import get_spec

    if verify_asset(get_spec("franka_panda"))[0] is not CacheStatus.COMPLETE:
        pytest.skip("requires franka_panda assets")
    from tasks.appearance import AppearanceCfg, PaintCfg
    from tasks.cfg import SensorsCfg
    from tasks.config_file import load_task_config
    from tasks.move_cup.cfg import MoveCupPlayCfg
    from tasks.move_cup.env import MoveCupEnv
    from runtime.cfg import InstanceCfg
    from tools.replay_render_scene import _draw_frames

    sheet = load_task_config("examples/configs/move-cup.yml").sensors
    fixed = replace(sheet.entry("scene"), renderer="ovrtx", width=480, height=360)
    warp = replace(fixed, name="warp_scene", renderer="newton_warp")
    contacts = tuple(e for e in sheet.entries if e.kind != "camera")
    cfg = MoveCupPlayCfg(
        sensors=SensorsCfg(entries=(*contacts, fixed, warp)),
        appearance=AppearanceCfg(paint={"Cup_": PaintCfg(hue_deg=170.0)}),
    )
    InstanceCfg(num_envs=1, seed=7).apply(cfg)
    env = MoveCupEnv(cfg)
    try:
        views = ("scene", "warp_scene")
        sensors = {name: env.scene["camera_" + name] for name in views}
        types = {name: ("rgb",) for name in views}
        before = env.scene["robot"].data.body_link_pose_w.torch.clone()
        count = env.scene.sim.get_physics_step_count()
        frames = []
        for seed in (8, 4, 8):
            env.draw_appearance(generator=torch.Generator().manual_seed(seed))
            for _ in range(64):
                batch = _draw_frames(env, sensors, types)
            image = {}
            for name, value in batch.items():
                if hasattr(value, "detach"):
                    value = value.detach().cpu().numpy()
                image[name] = np.asarray(value)[0].copy()
            frames.append(image)
        assert env.scene.sim.get_physics_step_count() == count
        torch.testing.assert_close(
            env.scene["robot"].data.body_link_pose_w.torch, before, atol=0, rtol=0
        )
        from PIL import Image
        metrics = {}
        for index, frame in enumerate(frames):
            for name, value in frame.items():
                Image.fromarray(value).save(tmp_path / f"{name}-{index}.png")
        for name in views:
            a, b, repeated = (f[name].astype(np.float32) for f in frames)
            change = float(np.abs(a - b).mean())
            noise = float(np.abs(a - repeated).mean())
            coloured = np.stack([f[name].max(-1).astype(float) - f[name].min(-1).astype(float) > 40 for f in frames]).any(0)
            metrics[name] = {"change": change, "repeat": noise,
                             "coloured_pixels": int(coloured.sum()),
                             "coloured_change": float(np.abs(a[coloured] - b[coloured]).mean()),
                             "coloured_repeat": float(np.abs(a[coloured] - repeated[coloured]).mean())}
        (tmp_path / "appearance.json").write_text(json.dumps(metrics, indent=2))
        # The coloured cubes occupy less than 1% of the frame. Measure their
        # paint rather than letting progressive noise on the white robot and
        # background dominate a whole-image mean.
        for values in metrics.values():
            assert values["coloured_pixels"] > 100, metrics
            assert values["coloured_change"] > max(1., values["coloured_repeat"] * 5), metrics
    finally:
        env.close()
