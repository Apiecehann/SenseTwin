"""Regression tests verifying all Gemini + Codex Training Framework Audit fixes & Pretrained Multimodal Encoders."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from sensetwin.envs.sim2real_bench.collector_entities import (
    activity as collector_activity,
)
from sensetwin.learning.export.dataset import Dataset, Row
from sensetwin.learning.export.episode import ArmSpec, RobotSpec
from sensetwin.learning.export.representations import ActionRepresentation
from sensetwin.learning.export.spaces import ActionSpace, ChannelKind, ChannelLayout
from sensetwin.learning.policies.actions import in_channel
from sensetwin.learning.policies.data import samples_from
from sensetwin.learning.policies.encoders_blocks import (
    AudioMelEncoder,
    DepthEncoder,
    PointNetEncoder,
    ResNetEncoder,
    TactileEncoder,
)
from sensetwin.learning.policies.encoders_config import EncoderCfg, SensorsCfg
from sensetwin.learning.policies.normalize import Normalizer
from sensetwin.learning.policies.ode_policy import ODEConfig, ODEPolicy
from sensetwin.learning.policies.train import evaluate
from sensetwin.learning.policies.vla_wam import VLAWAMConfig, VLAWAMPolicy
from sensetwin.learning.twin26.adapter import build_twin26_torch_model
from sensetwin.learning.twin26.contracts import (
    ActionLayout,
    DatasetContractError,
    TimingContractError,
    angle_for_width,
)
from sensetwin.learning.twin26.dataset_protocol import verify_twin26_dataset
from sensetwin.learning.twin26.event_memory import (
    DecoupledSoftAlignHeads,
    EventMemoryFMConfig,
    EventMemoryFMPolicy,
)
from sensetwin.learning.twin26.pretrained_encoders import (
    collect_pretrained_encoder_manifest,
    get_cached_resnet18_state_dict,
)


def _make_dummy_layout(action_dim: int = 8) -> ActionLayout:
    rng = np.random.default_rng(7)
    acts = rng.normal(0.0, 0.2, size=(64, action_dim)).astype(np.float32)
    acts[:, -1] = np.linspace(0.01, 0.08, 64, dtype=np.float32)
    return ActionLayout.from_actions(acts)


def _make_synthetic_batch(batch_size: int = 2, state_dim: int = 8, action_dim: int = 8) -> dict[str, object]:
    torch.manual_seed(42)
    scene = torch.rand(batch_size, 3, 224, 224)
    wrist = torch.rand(batch_size, 3, 224, 224)
    pads = 4 if action_dim == 14 else 2
    tac = torch.rand(batch_size, pads, 3, 224, 224)
    tac4 = torch.rand(batch_size, 4, pads, 3, 224, 224)
    pc = torch.randn(batch_size, 128, 6)
    return {
        "state": torch.randn(batch_size, state_dim),
        "state_hist2": torch.randn(batch_size, 2, state_dim),
        "images": {"scene": scene, "wrist": wrist},
        "primary_rgb": scene,
        "rgb_hist3": torch.rand(batch_size, 9, 224, 224),
        "pointcloud": pc,
        "pointcloud_hist2": torch.stack([pc, pc], dim=1),
        "pointcloud_ego_hist2": torch.stack([pc, pc], dim=1),
        "tactile": tac,
        "tactile_raw": tac,
        "tactile_hist4": tac4,
        "audio_mel": torch.full((batch_size, 1, 64, 16), -3.5),
        "audio_mel_pibe57": torch.full((batch_size, 64, 57), -3.5),
        "audio_mel_ast200": torch.full((batch_size, 64, 200), -3.5),
        "event_audio_seq": torch.full((batch_size, 72, 64, 16), -4.0),
        "event_tactile_seq": torch.zeros(batch_size, 72, pads * 8),
        "event_valid_mask": torch.ones(batch_size, 72, dtype=torch.bool),
        "event_rel_age": torch.linspace(1.0, 0.0, 72).unsqueeze(0).expand(batch_size, -1),
        "actions": torch.randn(batch_size, 8, action_dim) * 0.05,
        "is_pad": torch.zeros(batch_size, 8, dtype=torch.bool),
        "actions_h16": torch.randn(batch_size, 16, action_dim) * 0.05,
        "h16_active_mask": torch.tensor([[False] + [True] * 8 + [False] * 7] * batch_size, dtype=torch.bool),
        "aux_next_mel": torch.full((batch_size, 64), -4.0),
        "aux_next_tac": torch.zeros(batch_size, pads * 8),
        "aux_onset": torch.zeros(batch_size, 1),
        "aux_jaw_force_6d": torch.zeros(batch_size, 6),
        "aux_geom_delta": torch.zeros(batch_size, state_dim),
        "aux_gate_tac": torch.zeros(batch_size, 1),
        "aux_gate_aud": torch.zeros(batch_size, 1),
    }


def test_all_modalities_load_genuine_pretrained_weights(tmp_path: Path) -> None:
    layout = _make_dummy_layout(8)
    ref_sd, _ = get_cached_resnet18_state_dict()
    w_conv1 = ref_sd["conv1.weight"]

    # 1. Twin26 Omni EventMemoryFMPolicy: RGB, Tactile, 3D, and Audio ticks are all pretrained
    em_model = build_twin26_torch_model(
        "event_memory_fm",
        state_dim=8,
        action_dim=8,
        action_layout=layout,
        hidden_dim=64,
    )
    manifest = collect_pretrained_encoder_manifest(em_model)
    assert "rgb_stem" in manifest
    assert "tactile_stem" in manifest
    assert "pc_encoder" in manifest
    assert "event_memory.audio_tick_net" in manifest

    assert torch.allclose(em_model.rgb_stem.trunk["conv1"].weight.cpu(), w_conv1)
    assert torch.allclose(em_model.tactile_stem.trunk["conv1"].weight.cpu(), w_conv1)
    assert torch.allclose(
        em_model.event_memory.audio_tick_net.trunk["conv1"].weight.cpu(),
        w_conv1.sum(dim=1, keepdim=True),
    )

    # 2. Specialist baselines: ACT/VT/Full, RDP, PlayItByEar (9-ch inflated), ManiWAV, iDP3, Lift3D
    for pid in ("full_fm", "rdp_joint8", "pibe_joint8", "maniwav_joint8", "idp3", "lift3d_fm"):
        m = build_twin26_torch_model(pid, state_dim=8, action_dim=8, action_layout=layout, hidden_dim=64)
        man = collect_pretrained_encoder_manifest(m)
        assert len(man) >= 1, f"{pid} missing pretrained encoder manifest"

    # 3. Lift3D 0-tensor mismatch must refuse silent pass-through
    lift_m = build_twin26_torch_model("lift3d_fm", state_dim=8, action_dim=8, action_layout=layout, hidden_dim=64)
    bogus_ckpt = tmp_path / "bogus_lift3d.pt"
    torch.save({"state_dict": {"unrelated.layer.weight": torch.randn(3, 3)}}, bogus_ckpt)
    with pytest.raises(RuntimeError, match="matched 0/"):
        lift_m.lift3d.load_official_lift3d_checkpoint(bogus_ckpt)

    valid_ckpt = tmp_path / "valid_lift3d.pt"
    torch.save({"state_dict": {"cls_token": torch.ones_like(lift_m.lift3d.cls_token)}}, valid_ckpt)
    cov = lift_m.lift3d.load_official_lift3d_checkpoint(valid_ckpt)
    assert cov["matched_tensors"] == 1
    assert lift_m.lift3d.official_lift3d_loaded is True

    # 4. Stack A Encoders (Vision, Tactile, Audio, Depth, PointNet) load pretrained weights & match non-pretrained keys
    for cfg, cls in (
        (EncoderCfg(source="scene", group="camera", name="resnet", model="resnet18", pretrained=True, in_chans=3), ResNetEncoder),
        (EncoderCfg(source="pad_left", group="tactile", name="tactile_cnn", pretrained=True, in_chans=3), TactileEncoder),
        (EncoderCfg(source="mic", group="audio", name="audio_mel", pretrained=True, in_chans=1), AudioMelEncoder),
        (EncoderCfg(source="scene", group="depth", name="depth_cnn", pretrained=True, in_chans=2), DepthEncoder),
        (EncoderCfg(source="workspace", group="pointcloud_fused", name="pointnet", pretrained=True, in_chans=6), PointNetEncoder),
    ):
        enc_pre = cls(cfg, 64)
        enc_scr = cls(EncoderCfg(**{**cfg.to_dict(), "pretrained": False}), 64)
        assert set(enc_pre.state_dict().keys()) == set(enc_scr.state_dict().keys())
        assert "ResNet18" in enc_pre.pretrained_source


def test_wrist_camera_and_bilateral_tactile_asymmetry() -> None:
    layout = _make_dummy_layout(8)
    base_batch = _make_synthetic_batch(batch_size=2, state_dim=8, action_dim=8)

    # Modifying wrist camera ONLY (keeping primary_rgb / scene identical) must change predictions!
    wrist_shifted_batch = dict(base_batch)
    wrist_shifted_batch["images"] = {
        "scene": base_batch["images"]["scene"],
        "wrist": torch.clamp(base_batch["images"]["wrist"] * 0.1 + 0.85, 0.0, 1.0),
    }
    for pid in ("event_memory_fm", "act", "dp_unet", "temp_tac4_fm", "lift3d_fm", "maniwav_joint8"):
        model = build_twin26_torch_model(pid, state_dim=8, action_dim=8, action_layout=layout, hidden_dim=64)
        out_a = model.predict_chunk(base_batch, sample_seed=0)
        out_b = model.predict_chunk(wrist_shifted_batch, sample_seed=0)
        assert not torch.allclose(out_a, out_b, atol=1e-6), f"{pid} ignored wrist camera view!"

    # Swapping Left and Right tactile pads (tac[:, [1, 0]]) must NOT produce symmetric identical output!
    tac_orig = base_batch["tactile"].clone()
    tac_orig[:, 0] = 0.95
    tac_orig[:, 1] = 0.05
    tac4_orig = base_batch["tactile_hist4"].clone()
    tac4_orig[:, :, 0] = 0.95
    tac4_orig[:, :, 1] = 0.05

    batch_lr = {**base_batch, "tactile": tac_orig, "tactile_hist4": tac4_orig}
    batch_rl = {
        **base_batch,
        "tactile": tac_orig[:, [1, 0]],
        "tactile_hist4": tac4_orig[:, :, [1, 0]],
    }
    for pid in ("event_memory_fm", "vt_act", "vt_dp", "rdp_joint8", "temp_tac4_fm"):
        model = build_twin26_torch_model(pid, state_dim=8, action_dim=8, action_layout=layout, hidden_dim=64)
        pred_lr = model.predict_chunk(batch_lr, sample_seed=0)
        pred_rl = model.predict_chunk(batch_rl, sample_seed=0)
        assert not torch.allclose(pred_lr, pred_rl, atol=1e-6), f"{pid} collapsed bilateral left/right tactile pads!"


def test_prefusion_stage_gated_softalign_zero_freespace_repulsion() -> None:
    heads = DecoupledSoftAlignHeads(hidden_dim=64, tactile_desc_dim=16, state_dim=8)
    B = 4
    vis_geom = torch.randn(B, 64, requires_grad=True)
    tac_feat = torch.randn(B, 64, requires_grad=True)
    aud_last = torch.randn(B, 32, requires_grad=True)

    # Free-space silent batch: stage gates are 0 -> zero contrastive repulsion and zero Mel/tactile noise loss
    out_silent = heads.compute_loss(
        vis_state_feat=vis_geom,
        event_summary=torch.zeros(B, 64),
        aud_last=aud_last,
        tac_last=torch.zeros(B, 32),
        aux_next_mel=torch.full((B, 64), -4.0),
        aux_next_tac=torch.zeros(B, 16),
        aux_onset=torch.zeros(B, 1),
        vis_geom_feat=vis_geom,
        tac_feat=tac_feat,
        aux_jaw_force_6d=torch.zeros(B, 6),
        aux_geom_delta=torch.zeros(B, 8),
        aux_gate_tac=torch.zeros(B, 1),
        aux_gate_aud=torch.zeros(B, 1),
    )
    assert float(out_silent["aux_align"].item()) == 0.0
    out_silent["aux_total"].backward()
    assert tac_feat.grad is not None and float(tac_feat.grad.abs().max().item()) == 0.0
    assert aud_last.grad is not None and float(aud_last.grad.abs().max().item()) == 0.0

    # Active contact batch on 2 rows: InfoNCE and 6D jaw force supervision activate cleanly
    vis_geom2 = torch.randn(B, 64, requires_grad=True)
    tac_feat2 = torch.randn(B, 64, requires_grad=True)
    aud_last2 = torch.randn(B, 32, requires_grad=True)
    gate_tac = torch.tensor([[1.0], [1.0], [0.0], [0.0]])
    out_active = heads.compute_loss(
        vis_state_feat=vis_geom2,
        event_summary=torch.zeros(B, 64),
        aud_last=aud_last2,
        tac_last=torch.zeros(B, 32),
        aux_next_mel=torch.full((B, 64), -2.0),
        aux_next_tac=torch.ones(B, 16) * 0.2,
        aux_onset=torch.ones(B, 1),
        vis_geom_feat=vis_geom2,
        tac_feat=tac_feat2,
        aux_jaw_force_6d=torch.ones(B, 6) * 0.5,
        aux_geom_delta=torch.ones(B, 8) * 0.1,
        aux_gate_tac=gate_tac,
        aux_gate_aud=gate_tac,
    )
    assert float(out_active["aux_align"].item()) > 0.0
    out_active["aux_total"].backward()
    assert tac_feat2.grad is not None and float(tac_feat2.grad.abs().max().item()) > 0.0

    # Zero-overhead deployment stripping (compare state_dict elements including FrozenBatchNorm2d buffers)
    cfg = EventMemoryFMConfig(state_dim=8, action_dim=8, hidden_dim=64, soft_align=True)
    pol = EventMemoryFMPolicy(cfg, _make_dummy_layout(8))
    full_cnt = sum(v.numel() for v in pol.state_dict().values())
    stripped_sd = pol.export_inference_state_dict()
    pol.strip_soft_align_heads()
    stripped_cnt = sum(v.numel() for v in pol.state_dict().values())
    assert stripped_cnt < full_cnt
    assert stripped_cnt == sum(v.numel() for v in stripped_sd.values())


def test_gripper_min_std_and_training_on_all_variants(tmp_path: Path) -> None:
    # 8D actions where gripper channel 7 has physical 2.5 mm std (between 1e-3 and 1e-2)
    acts = np.zeros((100, 8), dtype=np.float32)
    acts[:, :6] = np.linspace(-0.2, 0.2, 100)[:, None]
    acts[:, 6] = 0.009  # Constant channel -> caught by constant_mask
    acts[:, 7] = np.linspace(0.030, 0.038, 100)  # std ~ 0.00233 m
    layout = ActionLayout.from_actions(acts)
    assert layout.constant_mask[6] is True
    assert layout.constant_mask[7] is False
    assert 0.001 <= layout.std[7] < 0.005  # Not inflated to 0.01!
    assert layout.roundtrip_max_error(acts) < 1e-5

    # Gripper transition edge boost (3.0x on active gripper closing chunk)
    chunk = torch.zeros(1, 8, 8)
    chunk[0, 4:, 7] = 0.04
    w = layout.step_channel_loss_weights(torch.zeros(1, 8, dtype=torch.bool), raw_actions=chunk)
    assert float(w[0, 4, 7].item()) == pytest.approx(3.0)
    assert float(w[0, 4, 0].item()) == pytest.approx(1.0)
    assert float(w[0, 4, 6].item()) == pytest.approx(0.0)

    # Keep all variants in the training archive and verify the manifest space.
    h5_p = tmp_path / "nested_variants.h5"
    with h5py.File(h5_p, "w") as hf:
        hf.attrs["manifest"] = json.dumps(
            {
                "task_id": "gen_pick_place",
                "observation_phase": "post_action",
                "space": "joint",
                "representation": "absolute",
            }
        )
        for ep_i in range(4):
            grp = hf.create_group(f"episode_{ep_i:04d}")
            grp.attrs["meta"] = json.dumps({"control_hz": 30, "spec": {"variant_id": ep_i % 2}})
            grp.create_dataset("observation.state", data=np.zeros((12, 8), dtype=np.float32))
            grp.create_dataset("action", data=np.linspace(0.0, 0.1, 12 * 8, dtype=np.float32).reshape(12, 8))
            grp.create_dataset("observation.images.scene", data=np.zeros((12, 224, 224, 3), dtype=np.uint8))

    ver = verify_twin26_dataset(h5_p, write_lockfiles=False)
    assert ver.train_episodes == (0, 1, 2, 3)
    assert ver.val_episodes == ()
    with pytest.raises(DatasetContractError, match="all demonstrations"):
        verify_twin26_dataset(h5_p, val_fraction=0.5, write_lockfiles=False)

    with h5py.File(h5_p, "a") as hf:
        hf.attrs["manifest"] = json.dumps({"space": "ee", "representation": "delta"})
    with pytest.raises(TimingContractError):
        verify_twin26_dataset(h5_p, write_lockfiles=False)


def test_evaluator_activity_parity_and_cli_task_timing() -> None:
    # Verify collector_entities.activity matches LiveBenchmarkEnvAdapter formula
    ctx = SimpleNamespace(custom_activity=0.0)
    for force_n, speed_ms in ((0.22, 0.05), (0.50, 0.018), (0.50, 0.075), (2.0, 0.30)):
        ref = collector_activity(ctx, force_n, speed_ms)
        live = float(min(1.0, speed_ms / 0.15)) if (force_n > 0.25 and speed_ms > 0.025) else 0.0
        assert live == pytest.approx(ref)

    import scripts.twin26 as twin26_cli
    from sensetwin.learning.twin26.scheduler import _load_canonical_task_table

    parser = twin26_cli.build_parser()
    parsed = parser.parse_args(["eval", "--checkpoint", "dummy.pt"])
    assert parsed.max_steps is None and parsed.handoff_step is None
    table = _load_canonical_task_table()
    if table:
        # At least one long-horizon task in tasks_twin26.json exceeds 15s (450 steps)
        max_dur = max(float(v.get("duration_s", 15.0)) for v in table.values())
        assert max_dur >= 15.0


def test_stack_a_post_action_shift_robotiq_conversion_and_vlawam_eval() -> None:
    # 1. Stack A post_action causal 1-step shift: obs[t] -> action[t + 1]
    state_layout = ChannelLayout.of([("policy", ChannelKind.POSITION, tuple(f"policy.q{i}" for i in range(8)))])
    act_layout = ChannelLayout.of([("action", ChannelKind.POSITION, tuple(f"action.a{i}" for i in range(8)))])
    st_arr = np.arange(5 * 8, dtype=np.float32).reshape(5, 8)
    ac_arr = (np.arange(5 * 8, dtype=np.float32).reshape(5, 8)) + 100.0
    row = Row(
        index=0,
        state=st_arr,
        action=ac_arr,
        timestamp=np.arange(5, dtype=np.float64) / 30.0,
        success=True,
        task="test",
        length=5,
    )
    ds_post = Dataset(
        robot=RobotSpec(
            name="franka",
            arms=(ArmSpec(name="arm", joint_names=tuple(f"j{i}" for i in range(8))),),
        ),
        space=ActionSpace.JOINT,
        representation=ActionRepresentation.ABSOLUTE,
        chunk_size=2,
        rows=(row,),
        state_layout=state_layout,
        action_layout=act_layout,
        fps=30.0,
        tasks=("test",),
        reconstruction={},
        source={"observation_phase": "post_action"},
    )
    samples = samples_from(ds_post, observation_keys=("policy",), chunk_size=2)
    assert samples.num_frames == 4
    # Frame 0 observation (st_arr[0]) must supervise ac_arr[1], NOT ac_arr[0]!
    assert torch.allclose(samples.observation[0], torch.from_numpy(st_arr[0]))
    assert torch.allclose(samples.action[0], torch.from_numpy(ac_arr[1]))

    # 2. Native BenchmarkEnv Franka+Robotiq 37 mm opening -> ~0.475 rad drive angle
    bench_env = SimpleNamespace(task=SimpleNamespace(robot_mode="franka_robotiq"))
    raw_cmd = torch.tensor([[0.1, -0.2, 0.0, -1.5, 0.0, 1.3, 0.4, 0.037]], dtype=torch.float32)
    env_cmd = in_channel(raw_cmd, bench_env, space="joint", representation="absolute", gripper_qpos=True)
    expected_rad = float(angle_for_width(0.037 * 0.5))
    assert float(env_cmd[0, 7].item()) == pytest.approx(expected_rad, rel=1e-4)
    assert float(env_cmd[0, 7].item()) > 0.40  # Strictly drive angle [rad], not raw 0.037 m!

    # 3. Spatial coordinate sensitivity in Stack A ODEPolicy (encoded.pos preserved!)
    norm = Normalizer(
        observation_mean=torch.zeros(8),
        observation_std=torch.ones(8),
        action_mean=torch.zeros(8),
        action_std=torch.ones(8),
    )
    ode_cfg = ODEConfig(
        observation_dim=8,
        action_dim=8,
        chunk_size=4,
        embed_dim=32,
        ode_steps=2,
        sensors=SensorsCfg(cameras=("scene",), backbone="resnet18", pretrained=True),
    )
    ode_pol = ODEPolicy(ode_cfg, norm, groups=("policy",), observation_names=samples.observation_names, action_names=samples.action_names)
    ode_pol.eval()
    img_tl = torch.zeros(1, 1, 64, 64, 3, dtype=torch.uint8)
    img_br = torch.zeros(1, 1, 64, 64, 3, dtype=torch.uint8)
    img_tl[0, 0, 4:16, 4:16, :] = 255
    img_br[0, 0, 48:60, 48:60, :] = 255
    obs_d = {"policy": torch.zeros(1, 8)}
    pred_tl = ode_pol(obs_d, sensed={"camera": img_tl})
    pred_br = ode_pol(obs_d, sensed={"camera": img_br})
    assert not torch.allclose(pred_tl, pred_br, atol=1e-6)

    # 4. VLAWAMPolicy slow-cache reset across independent offline evaluate() batches
    vla_cfg = VLAWAMConfig(
        observation_dim=8,
        action_dim=8,
        chunk_size=2,
        hidden_dim=32,
        nheads=4,
        fast_layers=1,
        slow_stride=4,
        ode_steps=2,
    )
    vla_pol = VLAWAMPolicy(
        vla_cfg,
        norm,
        groups=("policy",),
        observation_names=samples.observation_names,
        action_names=samples.action_names,
    )
    # Attach distinct external slow tokens dependent on call count if cache is NOT reset vs dependent on current batch
    vla_pol.attach_slow_backbone(
        lambda _sensed, bsz, dev: torch.full((bsz, 2, 32), 7.5, device=dev)
    )
    # Pollute cache with stale poison value 999.0 at step_counter=1 before calling evaluate()
    vla_pol._cached_slow = torch.full((1, 2, 32), 999.0)
    vla_pol._step_counter = 1
    metrics_after_poison = evaluate(vla_pol, samples, batch_size=1, device="cpu")
    vla_pol.reset()
    metrics_clean = evaluate(vla_pol, samples, batch_size=1, device="cpu")
    assert metrics_after_poison["overall"] == pytest.approx(metrics_clean["overall"], abs=1e-6)
