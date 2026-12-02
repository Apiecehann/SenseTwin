"""Unit tests verifying ACT, DP, DP3, ODE-Policy, and VLA/WAM multimodal training, checkpointing, and Sim2Real runner."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from real_world.deploy import RealWorldPolicyRunner
from real_world.robots import default_camera_calibrations, make_dry_run_arm, MockRGBDCamera, MockTactileSensor
from sensetwin.learning.policies import (
    ACTConfig,
    CheckpointIdentity,
    DenoiserCfg,
    DiffusionConfig,
    DP3Config,
    EncoderCfg,
    MODEL_BUILDERS,
    MODEL_CONFIGS,
    Normalizer,
    ODEConfig,
    SensorsCfg,
    VLAWAMConfig,
    build_model,
    load_policy,
    save_checkpoint,
)


def _dummy_normalizer(obs_dim: int = 8, act_dim: int = 8) -> Normalizer:
    rng = np.random.default_rng(42)
    obs = rng.normal(size=(32, obs_dim)).astype(np.float32)
    act = rng.uniform(-0.8, 0.8, size=(32, act_dim)).astype(np.float32)
    return Normalizer.from_arrays(obs, act)


def _multimodal_sensors() -> SensorsCfg:
    return SensorsCfg(
        cameras=(),
        encoders=(
            EncoderCfg(source="workspace", group="pointcloud_fused", name="pointnet", in_chans=6, resize=False),
            EncoderCfg(source="pad_left", group="tactile", name="tactile_cnn", in_chans=3, resize=False),
            EncoderCfg(source="pad_right", group="tactile", name="tactile_cnn", in_chans=3, resize=False),
            EncoderCfg(source="mic", group="audio", name="audio_mel", in_chans=1, resize=False),
        ),
    )


def _dummy_sensed(batch: int = 4) -> dict[str, torch.Tensor]:
    return {
        "pointcloud_fused": torch.randn(batch, 1, 64, 1, 6),
        "tactile": torch.randint(0, 255, (batch, 2, 32, 32, 3), dtype=torch.uint8),
        "audio": torch.randn(batch, 1, 64, 12, 1),
    }


@pytest.mark.parametrize("model_name", ["act", "dp", "dp3", "ode", "vla_wam"])
def test_all_five_multimodal_policies_train_checkpoint_and_infer(tmp_path: Path, model_name: str) -> None:
    assert model_name in MODEL_BUILDERS
    assert model_name in MODEL_CONFIGS

    obs_dim, act_dim, chunk = 8, 8, 8
    norm = _dummy_normalizer(obs_dim, act_dim)
    sens = _multimodal_sensors()

    if model_name == "act":
        cfg = ACTConfig(
            observation_dim=obs_dim,
            action_dim=act_dim,
            chunk_size=chunk,
            hidden_dim=64,
            dim_feedforward=128,
            encoder_layers=1,
            decoder_layers=1,
            nheads=4,
            latent_dim=16,
            cameras=sens.cameras,
            encoders=sens.encoders,
        )
    elif model_name == "dp":
        cfg = DiffusionConfig(
            observation_dim=obs_dim,
            action_dim=act_dim,
            chunk_size=chunk,
            denoiser=DenoiserCfg(name="unet", width=64, depth=2),
            embed_dim=32,
            diffusion_steps=10,
            inference_steps=4,
            sensors=sens,
        )
    elif model_name == "dp3":
        cfg = DP3Config(
            observation_dim=obs_dim,
            action_dim=act_dim,
            chunk_size=chunk,
            denoiser=DenoiserCfg(name="unet", width=64, depth=2),
            embed_dim=32,
            point_dim=64,
            diffusion_steps=10,
            inference_steps=4,
            sensors=sens,
        )
    elif model_name == "ode":
        cfg = ODEConfig(
            observation_dim=obs_dim,
            action_dim=act_dim,
            chunk_size=chunk,
            denoiser=DenoiserCfg(name="unet", width=64, depth=2),
            embed_dim=32,
            ode_steps=4,
            solver="midpoint",
            sensors=sens,
        )
    else:
        cfg = VLAWAMConfig(
            observation_dim=obs_dim,
            action_dim=act_dim,
            chunk_size=chunk,
            hidden_dim=64,
            nheads=4,
            fast_layers=1,
            slow_stride=3,
            ode_steps=4,
            sensors=sens,
        )

    policy = build_model(model_name, config=cfg, normalizer=norm, groups=("policy",))
    obs = {"policy": torch.randn(4, obs_dim)}
    sensed = _dummy_sensed(4)
    actions = torch.randn(4, chunk, act_dim) * 0.2
    is_pad = torch.zeros(4, chunk, dtype=torch.bool)
    is_pad[:, -2:] = True

    out = policy(obs, sensed=sensed, actions=actions, is_pad=is_pad)
    assert isinstance(out, dict) and "loss" in out
    out["loss"].backward()

    ckpt = save_checkpoint(
        tmp_path / f"{model_name}.pt",
        policy,
        identity=CheckpointIdentity(groups=("policy",), chunk_size=chunk, fps=30.0),
    )
    reloaded = load_policy(ckpt, device="cpu")
    pred1 = reloaded.act({"policy": obs["policy"][:2]}, sensed=_dummy_sensed(2))
    assert pred1.shape == (2, chunk, act_dim)
    assert torch.isfinite(pred1).all()


@pytest.mark.parametrize("embodiment", ["franka", "flexiv", "aloha2"])
def test_real_world_runner_executes_across_franka_flexiv_and_aloha2(tmp_path: Path, embodiment: str) -> None:
    obs_dim = 14 if embodiment == "aloha2" else 8
    act_dim = 14 if embodiment == "aloha2" else 8
    norm = _dummy_normalizer(obs_dim, act_dim)
    cfg = ODEConfig(
        observation_dim=obs_dim,
        action_dim=act_dim,
        chunk_size=8,
        denoiser=DenoiserCfg(name="unet", width=64, depth=2),
        embed_dim=32,
        ode_steps=3,
        sensors=_multimodal_sensors(),
    )
    policy = build_model("ode", config=cfg, normalizer=norm, groups=("policy",))
    ckpt = save_checkpoint(
        tmp_path / f"ode_{embodiment}.pt",
        policy,
        identity=CheckpointIdentity(groups=("policy",), chunk_size=8, fps=30.0),
    )

    arm = make_dry_run_arm(embodiment, state_dim=obs_dim)
    runner = RealWorldPolicyRunner(
        ckpt,
        arm=arm,
        cameras={"scene": MockRGBDCamera()},
        tactile_pads={"pad_left": MockTactileSensor("xense"), "pad_right": MockTactileSensor("xense")},
        device="cpu",
    )
    cals = default_camera_calibrations(("scene",))
    mel = np.full((64, 12), -3.0, dtype=np.float32)
    for _ in range(10):
        cmd = runner.step_once(calibrations=cals, audio_mel=mel)
        assert cmd.shape == (act_dim,)
        assert np.all(np.isfinite(cmd))
    assert runner.prediction_steps == 8
    assert runner.execution_steps == 4
    assert runner.plans == 3
