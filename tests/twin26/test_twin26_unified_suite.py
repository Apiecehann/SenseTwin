"""Comprehensive test suite for Twin26 Unified Baselines, >=224x224 Gate, EventMemory+SoftAlign, Bridges & 16-GPU Scheduler."""

from __future__ import annotations

import json
import math
import queue
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from real_world.aligner import SenseTwinObservationAligner
from real_world.robots import (
    EMBODIMENT_SPECS,
    BimanualPiperNeoteRealArm,
    make_dry_run_arm,
    validate_policy_for_embodiment,
)
from real_world.specs import RealObservationFrame
from scripts.lan_demo_control import LANCoordinatorState, make_http_server, post_json
from sensetwin.envs.sim2real_bench.collector_audio_fallback import (
    _interpolate as causal_zoh_interp,
    analytic_audio,
)
from sensetwin.envs.sim2real_bench.collector_audio_mel import (
    MEL_SILENCE_LOG10,
    CausalMelStream,
    waveform_to_causal_logmel,
)
from sensetwin.learning.twin26 import (
    CAUSAL_INTERVENTIONS,
    EXTERNAL_FOUNDATION_SPECS,
    ActionContract,
    ActionDecodeError,
    ActionLayout,
    DatasetContractError,
    ExternalFoundationBridge,
    FoundationWorkerClient,
    ImageContract,
    LiveBenchmarkEnvAdapter,
    ResolutionContractError,
    StrictFASTDecoder,
    SyntheticBenchEnv,
    TimingContractError,
    Twin26ClosedLoopEvaluator,
    Twin26TrainConfig,
    Twin26WindowDataset,
    UnifiedTwin26PolicyAdapter,
    acquire_exclusive_lockfile,
    apply_batch_intervention,
    audit_external_foundation,
    build_decoupled_splits,
    build_twin26_torch_model,
    codec_for_robot_mode,
    collate_twin26_batch,
    concat_fastwam_full224_views,
    intervene_raw_sensor_window,
    load_twin26_checkpoint,
    serve_foundation_worker_once_or_loop,
    train_twin26_policy,
    verify_twin26_dataset,
)
from sensetwin.learning.twin26.evaluator import (
    TaskPhysicsMonitor,
    extract_episode_causal_stratum,
)
from sensetwin.learning.twin26.scheduler import (
    GPUSlot,
    Twin26DAGScheduler,
    export_icml_markdown_tables,
    validate_suite_config,
)
from sensetwin.paths import CONFIGS_DIR, REPO_ROOT
from sensetwin.sensors.tactile.tactile_frame import TactileFrame


def _write_synthetic_twin26_h5(
    path: Path,
    *,
    task_id: str = "omni_03_bimanual_latches",
    robot_mode: str = "franka_robotiq",
    num_episodes: int = 4,
    steps_per_ep: int = 12,
    image_hw: tuple[int, int] = (224, 224),
    tactile_hw: tuple[int, int] = (224, 224),
    constant_channel_idx: int | None = None,
    constant_channel_val: float = 0.009,
    observation_phase: str = "pre_action",
    use_real_collector_quad_names: bool = False,
    include_synthetic_combined_wrist: bool = False,
) -> Path:
    codec = codec_for_robot_mode(robot_mode)
    rng = np.random.default_rng(42)
    h, w = image_hw
    th, tw = tactile_hw
    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "w") as hf:
        manifest = {
            "source": {"task_id": task_id},
            "robot": {"name": "aloha_vx300s_xense" if codec.action_dim == 14 else "franka_robotiq_xense"},
            "observation_phase": observation_phase,
            "sim2real_contract": {
                "state_mode": "real8",
                "observation_phase": observation_phase,
                "image_size_wh": [w, h],
                "tactile_size_wh": [tw, th],
                "tactile_repr": "diff",
            },
        }
        hf.attrs["manifest"] = json.dumps(manifest)
        for ep in range(num_episodes):
            grp = hf.create_group(f"episode_{ep:04d}")
            st = rng.uniform(-0.4, 0.4, size=(steps_per_ep, codec.state_dim)).astype(np.float32)
            st[:, -1] = 0.04
            ac = st + rng.normal(0.0, 0.03, size=st.shape).astype(np.float32)
            ac[:, -1] = np.clip(ac[:, -1], 0.005, codec.gripper_max_width_m)
            if codec.action_dim == 14:
                ac[:, 6] = np.clip(ac[:, 6], 0.005, codec.gripper_max_width_m)
            if constant_channel_idx is not None:
                ac[:, constant_channel_idx] = constant_channel_val

            grp.create_dataset("observation.state", data=st)
            grp.create_dataset("action", data=ac)
            grp.create_dataset("timestamp", data=np.arange(steps_per_ep, dtype=np.float64) / 30.0)
            grp.attrs["meta"] = json.dumps({"index": ep, "variant_id": ep % 2, "control_hz": 30})

            cams = list(codec.cameras)
            if include_synthetic_combined_wrist and "wrist" not in cams:
                cams.append("wrist")
            for cam in cams:
                frames = rng.integers(20, 235, size=(steps_per_ep, h, w, 3), dtype=np.uint8)
                grp.create_dataset(f"observation.images.{cam}", data=frames)

            sens = grp.create_group("observation.sensors")
            pc_g = sens.create_group("pointcloud_fused:workspace")
            pc_g.create_dataset("values", data=rng.uniform(-0.3, 0.3, size=(steps_per_ep, 128, 6)).astype(np.float32))

            aud_g = sens.create_group("audio:mic")
            mel = rng.uniform(-7.5, -2.0, size=(steps_per_ep, 64, 16, 1)).astype(np.float32)
            aud_g.create_dataset("values", data=mel)

            pad_names = (
                ("screen_left_l", "screen_left_r", "screen_right_l", "screen_right_r")
                if (use_real_collector_quad_names and codec.action_dim == 14)
                else codec.tactile_pads
            )
            for pad in pad_names:
                raw_t = rng.integers(80, 180, size=(steps_per_ep, th, tw, 3), dtype=np.uint8)
                diff_t = rng.integers(100, 160, size=(steps_per_ep, th, tw, 3), dtype=np.uint8)
                sens.create_group(f"tactile_raw:{pad}").create_dataset("values", data=raw_t)
                sens.create_group(f"tactile_diff:{pad}").create_dataset("values", data=diff_t)
                sens.create_group(f"tactile:{pad}").create_dataset("values", data=diff_t)
    return path


def test_minimum_224_resolution_hard_law_rejects_sub224_everywhere(tmp_path: Path) -> None:
    ic = ImageContract()
    assert ic.validate_hw(224, 224) == (224, 224)
    assert ic.validate_hw(240, 320) == (240, 320)

    for bad_hw in ((120, 160), (128, 128), (223, 224), (224, 223)):
        with pytest.raises(ResolutionContractError):
            ic.validate_hw(*bad_hw, source="test")

    # ManiWAV 0.95 random crop on 224x224 -> 212x212 MUST be refused!
    with pytest.raises(ResolutionContractError):
        ic.validate_crop((224, 224), crop_ratio=0.95, source="ManiWAV.RandomCrop")

    # Suite JSON with 128x128 tactile or RGB MUST be refused!
    with pytest.raises(ResolutionContractError):
        validate_suite_config(
            {
                "protocol": {"image_resolution_hw": [224, 224], "tactile_resolution_hw": [128, 128]},
                "tasks": ["tac_01_fragile_chip"],
                "policies": ["act"],
            }
        )

    # Real-world Twin26 aligner refuses <224
    with pytest.raises(ValueError, match="224"):
        SenseTwinObservationAligner.for_twin26(image_size_wh=(160, 120))
    al_224 = SenseTwinObservationAligner.for_twin26()
    assert al_224.image_size_wh == (224, 224) and al_224.tactile_size_wh == (224, 224)

    # Dataset verifier refuses 160x120 HDF5 archive
    bad_h5 = _write_synthetic_twin26_h5(tmp_path / "bad_160.h5", image_hw=(120, 160), tactile_hw=(224, 224))
    with pytest.raises(ResolutionContractError):
        verify_twin26_dataset(bad_h5)


def test_action_timing_8_4_30_embodiment_codecs_constant_jaw_and_strict_fast() -> None:
    ac = ActionContract(action_dim=8)
    assert ac.chunk_size == 8 and ac.execute_steps == 4 and ac.replan_hz == 7.5
    ac.validate_chunk(torch.zeros((2, 8, 8)))

    with pytest.raises(TimingContractError):
        ActionContract(action_dim=8, chunk_size=16, execute_steps=4)
    with pytest.raises(TimingContractError):
        ActionContract(action_dim=7)

    # Franka 22D <-> 8D width_m <-> driver_angle round-trip
    franka = codec_for_robot_mode("franka_robotiq")
    policy_act = np.array([0.1, -0.4, 0.0, -2.1, 0.0, 2.5, 0.7, 0.052], dtype=np.float32)
    sim_tgt = franka.policy_action_to_sim_target(policy_act)
    sim_raw22 = np.concatenate([sim_tgt, np.zeros(14, dtype=np.float32)])
    rec_state = franka.sim_state_to_policy_state(sim_raw22)
    np.testing.assert_allclose(rec_state, policy_act, atol=1e-4)

    # Bimanual PiPER 40D <-> 14D + N0-VTLA explicit 2-arm delta mask (fixing 14 // 8 == 1 bug!)
    piper = codec_for_robot_mode("piper_neote")
    assert piper.action_dim == 14
    assert piper.n0_joint_delta_mask == (True,) * 6 + (False,) + (True,) * 6 + (False,)
    assert len(piper.tactile_pads) == 4
    assert validate_policy_for_embodiment(
        embodiment="piper_neote",
        space="joint",
        representation="absolute",
        obs_dim=14,
        action_dim=14,
        action_names=("left.j0", "right.j0"),
    ) is None
    assert isinstance(make_dry_run_arm("piper_neote", state_dim=14), BimanualPiperNeoteRealArm)
    assert "piper_neote" in EMBODIMENT_SPECS

    # ActionLayout constant-channel guard (A05 constant 9mm left gripper at index 6)
    rng = np.random.default_rng(7)
    demo_act = rng.uniform(-0.5, 0.5, size=(64, 14)).astype(np.float32)
    demo_act[:, 6] = 0.009
    layout = ActionLayout.from_actions(demo_act)
    assert layout.constant_mask[6] is True
    assert float(layout.active_loss_weights()[6].item()) == 0.0
    assert layout.roundtrip_max_error(demo_act) == pytest.approx(0.0, abs=1e-7)
    noisy_pred = torch.randn((3, 8, 14), dtype=torch.float32) * 5.0
    denorm = layout.denormalize_torch(noisy_pred)
    torch.testing.assert_close(denorm[..., 6], torch.full((3, 8), 0.009))

    # StrictFASTDecoder exact 64 / 112 DCT coefficient grammar & official 151665..153712 range
    fast = StrictFASTDecoder(action_dim=14, chunk_size=8, layout=layout)
    assert fast.token_offset == 151665 and fast.eos_token_id == 151645
    assert fast.expected_coeffs == 112
    mask_start = fast.allowed_next_token_mask([], vocab_size=155000)
    assert not mask_start[fast.eos_token_id]
    toks = fast.encode_chunk(demo_act[:8])
    assert len(toks) == 113 and toks[-1] == fast.eos_token_id
    mask_done = fast.allowed_next_token_mask(toks[:-1], vocab_size=155000)
    assert bool(mask_done[fast.eos_token_id]) and int(mask_done.sum()) == 1
    decoded = fast.decode_tokens(toks)
    assert decoded.shape == (8, 14)
    np.testing.assert_allclose(decoded[:, 6], 0.009, atol=1e-7)
    with pytest.raises(ActionDecodeError, match="refusing zero-fill"):
        fast.decode_tokens(toks[:50])


def test_causal_stft_zero_future_leakage_and_streaming_mel_parity() -> None:
    # Enforce sr == 48000 guard
    with pytest.raises(ValueError, match="48000"):
        waveform_to_causal_logmel(np.zeros(1600, dtype=np.float32), total_steps=1, sr=16000)

    # Step 0 covers samples [0 .. 1599]. Any impulse at >= 1600 MUST produce exact 0.0 change in step 0!
    base_wave = np.zeros((4 * 1600,), dtype=np.float32)
    mel_base = waveform_to_causal_logmel(base_wave, total_steps=4)
    assert mel_base.shape == (4, 64, 16, 1)
    np.testing.assert_allclose(mel_base[0, :, :8, 0], MEL_SILENCE_LOG10, atol=1e-7)

    for future_sample in (1600, 1601, 1750, 1911, 3200):
        perturbed = base_wave.copy()
        perturbed[future_sample : future_sample + 32] = 1.0
        mel_pert = waveform_to_causal_logmel(perturbed, total_steps=4)
        assert float(np.max(np.abs(mel_pert[0] - mel_base[0]))) == 0.0

    # Online 30 Hz CausalMelStream must match offline waveform_to_causal_logmel within 1e-5!
    rng = np.random.default_rng(99)
    wave = rng.normal(0.0, 0.15, size=(8 * 1600,)).astype(np.float32)
    offline = waveform_to_causal_logmel(wave, total_steps=8)
    stream = CausalMelStream(sr=48000)
    online = np.stack([stream.push_step_waveform(wave[k * 1600 : (k + 1) * 1600]) for k in range(8)], axis=0)
    np.testing.assert_allclose(online, offline, atol=1e-5)

    # Causal ZOH interpolation in fallback audio must never leak future force at t=1.0 into t=0.5!
    zoh = causal_zoh_interp(np.array([0.0, 1.0]), np.array([0.0, 10.0]), np.array([0.0, 0.5, 0.999, 1.0]))
    np.testing.assert_array_equal(zoh, [0.0, 0.0, 0.0, 10.0])


@pytest.mark.parametrize(
    "policy_id",
    [
        "act",
        "dp_unet",
        "dp_vit",
        "scratch_fm",
        "vla_wam",
        "dp3",
        "idp3",
        "point_fm",
        "lift3d_fm",
        "vt_act",
        "vt_dp",
        "rdp_joint8",
        "temp_tac4_fm",
        "pibe_joint8",
        "maniwav_joint8",
        "full_act",
        "full_dp",
        "full_fm",
        "ours_short_67ms",
        "ours_full_pool",
        "ours_energy_peak",
        "ours_event_query_sa",
    ],
)
def test_all_inprocess_policies_forward_backward_and_8step_prediction(
    tmp_path: Path,
    policy_id: str,
) -> None:
    h5_p = _write_synthetic_twin26_h5(
        tmp_path / "bimanual_224.h5",
        task_id="aud_05_bimanual_ukulele_tuning",
        robot_mode="piper_neote",
        num_episodes=3,
        steps_per_ep=10,
        constant_channel_idx=6,
        constant_channel_val=0.009,
    )
    ds = Twin26WindowDataset(h5_p, split="train", split_seed=2026)
    batch = collate_twin26_batch([ds[0], ds[1]])
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def _to_dev(b):
        return {
            k: (v.to(dev) if isinstance(v, torch.Tensor) else {sk: sv.to(dev) for sk, sv in v.items()})
            for k, v in b.items()
        }

    batch_d = _to_dev(batch)
    model = build_twin26_torch_model(
        policy_id,
        state_dim=ds.codec.state_dim,
        action_dim=ds.codec.action_dim,
        action_layout=ds.action_layout,
        hidden_dim=64,
        state_mean=ds.state_mean,
        state_std=ds.state_std,
    ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_out = model.compute_loss(batch_d)
    assert torch.isfinite(loss_out["loss"])
    loss_out["loss"].backward()
    opt.step()

    chunk = model.predict_chunk(batch_d, sample_seed=7)
    assert chunk.shape == (2, 8, 14)
    assert torch.isfinite(chunk).all()
    torch.testing.assert_close(chunk[..., 6], torch.full((2, 8), 0.009, device=dev))


def test_idp3_zero_future_label_leakage_outside_8step_horizon(tmp_path: Path) -> None:
    h5_p = _write_synthetic_twin26_h5(tmp_path / "d01.h5", task_id="3d_01_stack_blocks_three", num_episodes=2)
    ds = Twin26WindowDataset(h5_p, split="all")
    b1 = collate_twin26_batch([ds[0], ds[1]])
    b2 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b1.items()}
    b2["actions_h16"][:, 9:, :] = 1e6
    b2["actions_h16"][:, 0, :] = -1e6

    model = build_twin26_torch_model(
        "idp3",
        state_dim=8,
        action_dim=8,
        action_layout=ds.action_layout,
        hidden_dim=64,
    )
    torch.manual_seed(123)
    l1 = model.compute_loss(b1)["loss"]
    torch.manual_seed(123)
    l2 = model.compute_loss(b2)["loss"]
    torch.testing.assert_close(l1, l2)


def test_decoupled_splits_exact_steps_zero_overhead_export_and_causal_eval(tmp_path: Path) -> None:
    h5_p = _write_synthetic_twin26_h5(tmp_path / "omni_o03.h5", num_episodes=5, steps_per_ep=10)

    s0 = train_twin26_policy(
        Twin26TrainConfig(
            experiment_mode="debug",
            policy_id="ours_event_query_sa",
            dataset_path=str(h5_p),
            out_dir=str(tmp_path / "run_s0"),
            train_seed=0,
            split_seed=2026,
            max_steps=5,
            batch_size=4,
            hidden_dim=64,
            log_every_steps=5,
        )
    )
    s1 = train_twin26_policy(
        Twin26TrainConfig(
            experiment_mode="debug",
            policy_id="ours_event_query_sa",
            dataset_path=str(h5_p),
            out_dir=str(tmp_path / "run_s1"),
            train_seed=1,
            split_seed=2026,
            max_steps=5,
            batch_size=4,
            hidden_dim=64,
            log_every_steps=5,
        )
    )
    assert s0["exact_steps_completed"] == 5 and s1["exact_steps_completed"] == 5
    for summary in (s0, s1):
        assert summary["train_episodes"] == list(range(5))
        assert summary["val_episodes"] == []
        assert summary["checkpoint_selection"] == "final_ema"
        assert set(summary["checkpoints"]) == {"last", "deploy_zero_overhead"}
        assert all("val_loss" not in item for item in summary["history"])
        payload = torch.load(summary["checkpoints"]["deploy_zero_overhead"], map_location="cpu", weights_only=False)
        assert payload["step"] == 5 and "val_loss" not in payload
    assert s0["stripped_aux_params"] > 0
    assert s0["deploy_inference_params"] < s0["train_params"]

    adapter, _ = load_twin26_checkpoint(s0["checkpoints"]["deploy_zero_overhead"], for_inference=True)
    assert adapter.model.soft_align_heads is None

    evaluator = Twin26ClosedLoopEvaluator(
        lambda: SyntheticBenchEnv(max_steps=16, handoff_step=8),
        task_id="omni_03_bimanual_latches",
        robot_mode="franka_robotiq",
        max_steps=16,
        handoff_step=8,
    )
    rep = evaluator.evaluate_suite(
        adapter,
        seeds=(10, 11),
        mode="paired_contact_start",
        interventions=("clean", "mute_audio", "mask_touch", "swap_mismatch", "delay_audio_4", "shuffle_history"),
        out_json=tmp_path / "run_s0" / "eval_paired.json",
    )
    assert rep["publication_eligible"] is False  # SyntheticBenchEnv is explicitly non-publication!
    for intv_name, block in rep["results_by_intervention"].items():
        assert block["handoff_mismatches"] == 0, f"Handoff mismatch in {intv_name}"
        assert block["pairing_coverage_rate"] == 1.0
        assert all(
            tr["replans"] == math.ceil((tr["steps"] - 8) / 4) and tr["replans"] >= 1
            for tr in block["trials"]
        )

    ds = Twin26WindowDataset(h5_p, split="train")
    b = collate_twin26_batch([ds[0], ds[1]])
    for mode in CAUSAL_INTERVENTIONS:
        mod_b = apply_batch_intervention(b, mode, seed=3)
        assert mod_b["event_audio_seq"].shape == b["event_audio_seq"].shape


def test_all_14_external_foundation_sources_bridges_and_tcp_worker(tmp_path: Path) -> None:
    for pid in EXTERNAL_FOUNDATION_SPECS:
        aud = audit_external_foundation(pid)
        assert aud["source_verified"] is True, f"Missing upstream checkout for {pid}: {aud}"
        assert aud["commit_matches"] is True, f"Commit SHA drift for {pid}: {aud}"

    rgb = np.full((240, 320, 3), 100, dtype=np.uint8)
    cat_1arm = concat_fastwam_full224_views({"scene": rgb, "wrist": rgb})
    cat_2arm = concat_fastwam_full224_views({"scene": rgb, "wrist_left": rgb, "wrist_right": rgb})
    assert cat_1arm.shape == (224, 448, 3)
    assert cat_2arm.shape == (224, 672, 3)

    h5_2arm = _write_synthetic_twin26_h5(tmp_path / "tac08.h5", task_id="tac_08_bimanual_bottle_cap", robot_mode="piper_neote")
    for ext_id in ("fastwam", "ftp1", "n0_vtla", "hear", "roboomni"):
        bridge = ExternalFoundationBridge(ext_id)
        job = bridge.build_train_job_spec(h5_path=h5_2arm, run_dir=tmp_path / f"job_{ext_id}", max_steps=100)
        assert job["contracts"]["chunk_size"] == 8 and job["contracts"]["execute_steps"] == 4
        exp_doc = json.loads(Path(job["export_manifest"]).read_text(encoding="utf-8"))
        if ext_id == "n0_vtla":
            assert exp_doc["n0_vtla_contract"]["num_arms"] == 2
            assert exp_doc["n0_vtla_contract"]["joint_delta_mask"] == [True] * 6 + [False] + [True] * 6 + [False]

    # Live persistent multimodal binary-framed TCP worker round-trip (images + tactile + pointcloud + audio_mel)
    port_q: queue.Queue[int] = queue.Queue()

    def _fake_foundation(op: str, packet, _hdr):
        if op in ("reset", "observe"):
            return None
        assert packet["images"]["scene"].shape == (224, 224, 3)
        assert packet["images"]["wrist"].shape == (224, 224, 3)
        assert packet["tactile"].shape == (2, 224, 224, 3)
        assert packet["pointcloud"].shape == (128, 6)
        assert packet["audio_mel"].shape == (64, 16, 1)
        st = packet["state"]
        return np.tile(st[None, :], (8, 1)).astype(np.float32)

    th = threading.Thread(
        target=serve_foundation_worker_once_or_loop,
        args=(_fake_foundation,),
        kwargs={"ready_queue": port_q},
        daemon=True,
    )
    th.start()
    port = port_q.get(timeout=5.0)
    client = FoundationWorkerClient("127.0.0.1", port, action_dim=8)
    try:
        assert client.reset()["status"] == "ok"
        assert client.observe_and_predict(
            state=np.ones(8, dtype=np.float32),
            primary_rgb=np.zeros((224, 224, 3), dtype=np.uint8),
            predict=False,
        ) is None
        pred = client.observe_and_predict(
            state=np.ones(8, dtype=np.float32) * 0.25,
            primary_rgb=np.zeros((224, 224, 3), dtype=np.uint8),
            images={"wrist": np.zeros((224, 224, 3), dtype=np.uint8)},
            tactile=np.full((2, 224, 224, 3), 128, dtype=np.uint8),
            pointcloud=np.zeros((128, 6), dtype=np.float32),
            audio_mel=np.full((64, 16, 1), -8.0, dtype=np.float32),
            predict=True,
        )
        assert pred is not None and pred.shape == (8, 8)
        np.testing.assert_allclose(pred, 0.25)
    finally:
        client.shutdown_server()
        th.join(timeout=5.0)


def test_16gpu_dag_scheduler_cli_doctor_and_lan_controller(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "twin26.py"), "doctor", "--strict-sources"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"twin26.py doctor failed:\n{proc.stdout}\n{proc.stderr}"
    doc_out = json.loads(proc.stdout)
    assert doc_out["sim26_tasks_registered"] == 26
    assert doc_out["external_sources_verified"] == len(EXTERNAL_FOUNDATION_SPECS)
    assert len(doc_out["validated_suite_jsons"]) >= 5

    main_sched = Twin26DAGScheduler(CONFIGS_DIR / "twin26" / "main_table1_16gpus.json", run_root=tmp_path / "plan_main")
    plan = main_sched.plan_summary()
    assert plan["cluster_gpus"] == 16
    assert plan["jobs_by_gpu_pool"]["pro5000_48gb"] > 0
    assert plan["jobs_by_gpu_pool"]["rtx4090_24gb"] > 0

    h5_mini = _write_synthetic_twin26_h5(tmp_path / "mini_data.h5", num_episodes=3, steps_per_ep=10)
    mini_suite = {
        "suite_id": "mini_e2e",
        "cluster": {"pools": [{"name": "rtx4090_24gb", "host": "localhost", "gpu_ids": [0], "vram_gb": 24}]},
        "protocol": {
            "image_resolution_hw": [224, 224],
            "tactile_resolution_hw": [224, 224],
            "chunk_size": 8,
            "execute_steps": 4,
            "control_hz": 30,
            "split_seed": 2026,
            "train_seeds": [0],
            "experiment_mode": "debug",
            "max_steps": 3,
            "batch_size": 4,
            "eval_modes": ["paired_contact_start"],
            "eval_episodes": 2,
            "eval_max_steps": 16,
        },
        "dataset_paths": {"omni_03_bimanual_latches": str(h5_mini)},
        "policies": ["ours_event_query_sa"],
        "tasks": ["omni_03_bimanual_latches"],
        "causal_interventions": ["clean", "mute_audio"],
    }
    suite_p = tmp_path / "mini_suite.json"
    suite_p.write_text(json.dumps(mini_suite), encoding="utf-8")

    mini_sched = Twin26DAGScheduler(suite_p, run_root=tmp_path / "mini_runs", synthetic_eval=True)
    # Override handoff_step in task_table for fast 16-step mini smoke test
    mini_sched.task_table["omni_03_bimanual_latches"] = {"handoff_step": 8, "duration_s": 0.54}
    mini_sched.jobs = mini_sched._compile_dag()
    res1 = mini_sched.execute(max_parallel=1)
    assert res1["failed_count"] == 0 and res1["completed_count"] == 4
    assert mini_sched.plan_summary()["pending_jobs"] == 0

    # Round-10/11: backward-compatible resume lookup + authoritative shortened marker precedence
    long_jobs = [j for j in mini_sched.jobs if len(j.job_id) > 50]
    assert len(long_jobs) >= 1
    lj = long_jobs[0]
    short_done = mini_sched.job_state_dir(lj.job_id) / "done.json"
    valid_doc_raw = short_done.read_text(encoding="utf-8")
    legacy_dir = mini_sched._legacy_job_state_dir(lj.job_id)
    legacy_dir.mkdir(parents=True, exist_ok=True)
    (legacy_dir / "done.json").write_text(valid_doc_raw, encoding="utf-8")
    short_done.unlink()
    assert mini_sched.is_job_done(lj) is True
    # When shortened marker is present (mismatched sha, in_progress, malformed JSON, or invalid UTF-8), it MUST override stale legacy marker!
    for bad_payload in ('{"spec_sha256": "newer_30k_run"}', '{"status": "in_progress", "spec_sha256": null}', "[]", "null", "{"):
        short_done.write_text(bad_payload, encoding="utf-8")
        assert mini_sched.is_job_done(lj) is False
    short_done.write_bytes(b"\xff\xfe\x00\x81")
    assert mini_sched.is_job_done(lj) is False
    assert mini_sched.plan_summary()["pending_jobs"] >= 1
    short_done.unlink()
    (legacy_dir / "done.json").write_bytes(b"\xff\xfe\x00\x81")
    assert mini_sched.is_job_done(lj) is False
    (legacy_dir / "done.json").write_text(valid_doc_raw, encoding="utf-8")
    assert mini_sched.is_job_done(lj) is True

    # Round-12/13: failed replacement run MUST atomically stage incomplete marker before launch AND transitively invalidate downstream eval/intervene!
    mini_suite_5 = json.loads(json.dumps(mini_suite))
    mini_suite_5["protocol"]["max_steps"] = 5
    suite_p5 = tmp_path / "mini_suite_5.json"
    suite_p5.write_text(json.dumps(mini_suite_5), encoding="utf-8")
    sched_fail = Twin26DAGScheduler(suite_p5, run_root=tmp_path / "mini_runs", synthetic_eval=True)
    sched_fail.task_table["omni_03_bimanual_latches"] = {"handoff_step": 8, "duration_s": 0.54}
    sched_fail.jobs = sched_fail._compile_dag()
    sched_fail.build_job_command = lambda _job, _slot, **kw: ([sys.executable, "-c", "import sys; sys.exit(1)"], {})  # type: ignore[assignment]
    res_fail = sched_fail.execute(max_parallel=1)
    assert res_fail["failed_count"] >= 1
    # Rolling back to original 3-step suite MUST see ALL affected train, eval, AND intervene jobs as NOT done!
    assert all(not mini_sched.is_job_done(j) for j in mini_sched.jobs if j.stage in ("train", "eval", "intervene"))
    # Even after train finishes with a new completion_id, downstream eval/intervene remain invalid until rerun against the new checkpoint!
    train_j = next(j for j in mini_sched.jobs if j.stage == "train")
    verify_j = next(j for j in mini_sched.jobs if j.stage == "verify")
    verify_cid = json.loads((mini_sched.job_state_dir(verify_j.job_id) / "done.json").read_text(encoding="utf-8")).get("completion_id")
    (mini_sched.job_state_dir(train_j.job_id) / "done.json").write_text(
        json.dumps(
            {
                "job_id": train_j.job_id,
                "status": "done",
                "spec_sha256": train_j.spec_sha256(),
                "completion_id": "fresh_recovered_train_cid",
                "upstream_completion_ids": {verify_j.job_id: verify_cid},
            }
        ),
        encoding="utf-8",
    )
    assert mini_sched.is_job_done(train_j) is True
    assert all(not mini_sched.is_job_done(j) for j in mini_sched.jobs if j.stage in ("eval", "intervene"))
    eval_j = next(j for j in mini_sched.jobs if j.stage == "eval")
    prev_eval_cid = json.loads((mini_sched.job_state_dir(eval_j.job_id) / "done.json").read_text(encoding="utf-8")).get("completion_id")
    # Stage authoritative in_progress marker on train (never unlink, which would uncover legacy_dir!) and verify 3 pending jobs!
    (mini_sched.job_state_dir(train_j.job_id) / "done.json").write_text(
        json.dumps({"job_id": train_j.job_id, "status": "in_progress", "spec_sha256": None}),
        encoding="utf-8",
    )
    assert mini_sched.plan_summary()["pending_jobs"] == 3
    res_recover = mini_sched.execute(max_parallel=1)
    assert res_recover["failed_count"] == 0 and res_recover["completed_count"] == 4
    assert mini_sched.plan_summary()["pending_jobs"] == 0
    rec_train_cid = json.loads((mini_sched.job_state_dir(train_j.job_id) / "done.json").read_text(encoding="utf-8"))["completion_id"]
    rec_eval_doc = json.loads((mini_sched.job_state_dir(eval_j.job_id) / "done.json").read_text(encoding="utf-8"))
    assert rec_train_cid != "fresh_recovered_train_cid"
    assert rec_eval_doc["completion_id"] != prev_eval_cid
    assert rec_eval_doc["upstream_completion_ids"][train_j.job_id] == rec_train_cid

    # Round-14: concurrent writer replacing upstream train completion_id mid-eval MUST fail eval with upstream_changed!
    (mini_sched.job_state_dir(eval_j.job_id) / "done.json").write_text(
        json.dumps({"job_id": eval_j.job_id, "status": "in_progress", "spec_sha256": None}),
        encoding="utf-8",
    )
    orig_builder = mini_sched.build_job_command
    train_done_path = mini_sched.job_state_dir(train_j.job_id) / "done.json"
    concurrent_script = (
        "import json, pathlib; p = pathlib.Path(r'"
        + str(train_done_path)
        + "'); d = json.loads(p.read_text(encoding='utf-8')); d['completion_id'] = 'concurrent_writer_cid'; p.write_text(json.dumps(d), encoding='utf-8')"
    )
    mini_sched.build_job_command = (  # type: ignore[assignment]
        lambda j, slot, **kw: ([sys.executable, "-c", concurrent_script], {})
        if j.job_id == eval_j.job_id
        else orig_builder(j, slot, **kw)
    )
    res_race = mini_sched.execute(max_parallel=1)
    assert res_race["failed_count"] >= 1 and res_race["failed_jobs"].get(eval_j.job_id) == "upstream_changed"
    assert mini_sched.is_job_done(eval_j) is False
    # Round-15: rejected eval_j report (98% stale) MUST NOT contaminate publication or smoke tables before recovery!
    intervene_j = next(j for j in mini_sched.jobs if j.stage == "intervene")
    Path(eval_j.expected_outputs[0]).write_text(
        json.dumps(
            {
                "schema_version": "twin26.eval_report.v2",
                "task_id": eval_j.task_id,
                "policy_id": eval_j.policy_id,
                "mode": "paired_contact_start",
                "train_seed": eval_j.train_seed,
                "publication_eligible": True,
                "results_by_intervention": {"clean": {"success_rate": 0.98, "mean_progress_score": 0.98}},
            }
        ),
        encoding="utf-8",
    )
    Path(intervene_j.expected_outputs[0]).write_text(
        json.dumps(
            {
                "schema_version": "twin26.eval_report.v2",
                "task_id": intervene_j.task_id,
                "policy_id": intervene_j.policy_id,
                "mode": "paired_contact_start",
                "train_seed": intervene_j.train_seed,
                "publication_eligible": True,
                "results_by_intervention": {
                    "clean": {"success_rate": 0.24, "mean_progress_score": 0.24},
                    "mute_audio": {"success_rate": 0.24, "mean_progress_score": 0.24},
                },
            }
        ),
        encoding="utf-8",
    )
    (mini_sched.job_state_dir(intervene_j.job_id) / "done.json").write_text(
        json.dumps(
            {
                "job_id": intervene_j.job_id,
                "status": "done",
                "spec_sha256": intervene_j.spec_sha256(),
                "completion_id": "intervene_against_concurrent_cid",
                "upstream_completion_ids": {train_j.job_id: "concurrent_writer_cid"},
                "job": {
                    "job_id": intervene_j.job_id,
                    "stage": intervene_j.stage,
                    "task_id": intervene_j.task_id,
                    "policy_id": intervene_j.policy_id,
                    "train_seed": intervene_j.train_seed,
                    "split_seed": intervene_j.split_seed,
                    "gpu_pool": intervene_j.gpu_pool,
                    "depends_on": intervene_j.depends_on,
                    "params": intervene_j.params,
                    "expected_outputs": intervene_j.expected_outputs,
                    "assigned_slot": intervene_j.assigned_slot,
                },
            }
        ),
        encoding="utf-8",
    )
    md_race_strict = export_icml_markdown_tables(tmp_path / "mini_runs")
    assert "98.0" not in md_race_strict and "24.0" not in md_race_strict
    md_race_debug = export_icml_markdown_tables(tmp_path / "mini_runs", include_non_publication=True)
    assert "98.0" not in md_race_debug and "24.0" in md_race_debug
    # Round-16 P1-1: parent folder, task subfolder, and relative DAG root MUST all enforce the same owning-DAG provenance!
    md_race_parent = export_icml_markdown_tables(tmp_path, include_non_publication=True)
    md_race_task = export_icml_markdown_tables(tmp_path / "mini_runs" / eval_j.task_id, include_non_publication=True)
    assert "98.0" not in md_race_parent and "24.0" in md_race_parent
    assert "98.0" not in md_race_task and "24.0" in md_race_task
    import os as _os

    prev_cwd = _os.getcwd()
    try:
        _os.chdir(tmp_path)
        md_race_rel = export_icml_markdown_tables(Path("mini_runs"), include_non_publication=True)
        assert "98.0" not in md_race_rel and "24.0" in md_race_rel
    finally:
        _os.chdir(prev_cwd)

    # Round-16 P1-2: mid-export writer invalidating provenance between before_prov and after_prov MUST discard torn report!
    orig_read_text = Path.read_text
    intervene_out_res = Path(intervene_j.expected_outputs[0]).resolve()
    fired_mid_export = {"hit": False}

    def _racing_read_text(self_p: Path, *r_args, **r_kwargs):  # type: ignore[no-untyped-def]
        content = orig_read_text(self_p, *r_args, **r_kwargs)
        if not fired_mid_export["hit"] and self_p.resolve() == intervene_out_res:
            fired_mid_export["hit"] = True
            td = json.loads(orig_read_text(train_done_path, encoding="utf-8"))
            td["completion_id"] = "mid_export_replacement_cid"
            train_done_path.write_text(json.dumps(td), encoding="utf-8")
        return content

    Path.read_text = _racing_read_text  # type: ignore[method-assign]
    try:
        md_torn = export_icml_markdown_tables(tmp_path / "mini_runs", include_non_publication=True)
    finally:
        Path.read_text = orig_read_text  # type: ignore[method-assign]
    assert fired_mid_export["hit"] is True and "24.0" not in md_torn and "98.0" not in md_torn

    (mini_sched.job_state_dir(intervene_j.job_id) / "done.json").write_text(
        json.dumps({"job_id": intervene_j.job_id, "status": "in_progress", "spec_sha256": None}),
        encoding="utf-8",
    )
    # Subsequent clean resume re-evaluates both eval and intervene against concurrent_writer_cid and converges!
    mini_sched.build_job_command = orig_builder  # type: ignore[assignment]
    res_race_fix = mini_sched.execute(max_parallel=1)
    assert res_race_fix["failed_count"] == 0 and res_race_fix["completed_count"] == 4
    assert mini_sched.plan_summary()["pending_jobs"] == 0

    # Strict publication export skips synthetic runs; include_non_publication=True exports smoke table
    md_strict = export_icml_markdown_tables(tmp_path / "mini_runs")
    assert "ours_event_query_sa" not in md_strict
    md_smoke = export_icml_markdown_tables(
        tmp_path / "mini_runs",
        out_md=tmp_path / "mini_runs" / "tables.md",
        include_non_publication=True,
    )
    assert "ours_event_query_sa" in md_smoke and "mute_audio" in md_smoke

    # Round-17: relative --run-root canonicalization + REPO_ROOT-relative persisted marker CWD independence
    prev_cwd2 = _os.getcwd()
    try:
        _os.chdir(tmp_path)
        rel_sched = Twin26DAGScheduler(suite_p, run_root=Path("rel_check_runs"), synthetic_eval=True)
        assert rel_sched.run_root.is_absolute()
        assert all(Path(op).is_absolute() for rj in rel_sched.jobs for op in rj.expected_outputs)
    finally:
        _os.chdir(prev_cwd2)

    # Simulate an existing persisted REPO_ROOT-relative expected_outputs marker exported from a non-REPO_ROOT working directory!
    import sensetwin.learning.twin26.scheduler as _sched_mod

    orig_repo_root = _sched_mod.REPO_ROOT
    _sched_mod.REPO_ROOT = tmp_path
    try:
        ev_done_p = mini_sched.job_state_dir(eval_j.job_id) / "done.json"
        ev_done_orig = ev_done_p.read_text(encoding="utf-8")
        ev_doc_rel = json.loads(ev_done_orig)
        rel_out_str = str(Path(eval_j.expected_outputs[0]).resolve().relative_to(tmp_path.resolve()))
        ev_doc_rel["job"]["expected_outputs"] = [rel_out_str]
        ev_done_p.write_text(json.dumps(ev_doc_rel), encoding="utf-8")
        sub_cwd = tmp_path / "other_cwd"
        sub_cwd.mkdir(parents=True, exist_ok=True)
        prev_cwd3 = _os.getcwd()
        try:
            _os.chdir(sub_cwd)
            md_from_sub = export_icml_markdown_tables(tmp_path / "mini_runs", include_non_publication=True)
            assert "ours_event_query_sa" in md_from_sub
        finally:
            _os.chdir(prev_cwd3)
        ev_done_p.write_text(ev_done_orig, encoding="utf-8")

        # Round-18 upgrade regression: pre-canonicalization markers with REPO_ROOT-relative params & relative spec_sha256
        # MUST resume with ZERO relaunched jobs (preserving train completion_id & checkpoint), while still rejecting real param changes!
        def _relativize(abs_str: str) -> str:
            return str(Path(abs_str).resolve().relative_to(tmp_path.resolve()))

        pre_upg_train_cid = json.loads((mini_sched.job_state_dir(train_j.job_id) / "done.json").read_text(encoding="utf-8"))["completion_id"]
        rel_train_sha: str | None = None
        for mj in mini_sched.jobs:
            mp = mini_sched.job_state_dir(mj.job_id) / "done.json"
            mdoc = json.loads(mp.read_text(encoding="utf-8"))
            rel_params = dict(mj.params)
            for pk in ("dataset_path", "out_dir", "checkpoint", "out_json"):
                if pk in rel_params:
                    rel_params[pk] = _relativize(str(rel_params[pk]))
            if mj.stage in ("eval", "intervene") and rel_train_sha is not None:
                rel_params["upstream_train_spec_sha256"] = rel_train_sha
            rel_outs = [_relativize(op) for op in mj.expected_outputs]
            rel_job_dict = {
                "job_id": mj.job_id,
                "stage": mj.stage,
                "task_id": mj.task_id,
                "policy_id": mj.policy_id,
                "train_seed": mj.train_seed,
                "split_seed": mj.split_seed,
                "gpu_pool": mj.gpu_pool,
                "depends_on": list(mj.depends_on),
                "params": rel_params,
                "expected_outputs": rel_outs,
                "assigned_slot": mj.assigned_slot,
            }
            from sensetwin.learning.twin26.scheduler import DAGJob as _DAGJob

            rel_job_obj = _DAGJob(**rel_job_dict)
            if mj.stage == "train":
                rel_train_sha = rel_job_obj.spec_sha256()
                assert rel_train_sha != mj.spec_sha256()
            mdoc["spec_sha256"] = rel_job_obj.spec_sha256()
            mdoc["job"] = rel_job_dict
            mp.write_text(json.dumps(mdoc), encoding="utf-8")

        upg_sched = Twin26DAGScheduler(suite_p, run_root=tmp_path / "mini_runs", synthetic_eval=True)
        upg_sched.task_table["omni_03_bimanual_latches"] = {"handoff_step": 8, "duration_s": 0.54}
        upg_sched.jobs = upg_sched._compile_dag()
        assert upg_sched.plan_summary()["pending_jobs"] == 0
        launched_on_upgrade: list[str] = []
        upg_sched.build_job_command = (  # type: ignore[assignment]
            lambda j, _slot, **kw: (launched_on_upgrade.append(j.job_id) or [sys.executable, "-c", "pass"], {})
        )
        res_upg = upg_sched.execute(max_parallel=1, resume=True)
        assert res_upg["failed_count"] == 0 and res_upg["completed_count"] == 4 and launched_on_upgrade == []
        post_upg_train_cid = json.loads((mini_sched.job_state_dir(train_j.job_id) / "done.json").read_text(encoding="utf-8"))["completion_id"]
        assert post_upg_train_cid == pre_upg_train_cid

        # Round-19 mixed-version export regression: reusing Round-17 relative train marker while rerunning eval & intervene
        # under canonical Round-19/20 scheduler MUST validate and export both new reports (while preserving train CID)!
        for dj in upg_sched.jobs:
            if dj.stage in ("eval", "intervene"):
                (upg_sched.job_state_dir(dj.job_id) / "done.json").write_text(
                    json.dumps({"job_id": dj.job_id, "status": "in_progress", "spec_sha256": None}),
                    encoding="utf-8",
                )
        launched_mixed: list[str] = []
        upg_sched.build_job_command = (  # type: ignore[assignment]
            lambda j, _slot, **kw: (launched_mixed.append(j.stage) or [sys.executable, "-c", "pass"], {})
        )
        res_mixed = upg_sched.execute(max_parallel=1, resume=True)
        assert res_mixed["failed_count"] == 0 and res_mixed["completed_count"] == 4 and sorted(launched_mixed) == ["eval", "intervene"]
        mixed_train_doc = json.loads((mini_sched.job_state_dir(train_j.job_id) / "done.json").read_text(encoding="utf-8"))
        assert mixed_train_doc["completion_id"] == pre_upg_train_cid and mixed_train_doc["spec_sha256"] == rel_train_sha
        is_dag_mixed, allowed_mixed = Twin26DAGScheduler.allowed_eval_report_paths(tmp_path / "mini_runs")
        assert is_dag_mixed is True and len(allowed_mixed) == 2
        md_mixed = export_icml_markdown_tables(tmp_path / "mini_runs", include_non_publication=True)
        assert "ours_event_query_sa" in md_mixed and "mute_audio" in md_mixed
    finally:
        _sched_mod.REPO_ROOT = orig_repo_root

    srv = make_http_server("127.0.0.1", 0, LANCoordinatorState())
    lan_port = srv.server_address[1]
    srv_th = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_th.start()
    try:
        hb = post_json(
            f"http://127.0.0.1:{lan_port}/api/heartbeat",
            {"station_id": "franka_node_01", "task_id": "omni_03_bimanual_latches", "state": "ready", "ack_epoch": 0},
        )
        assert hb["status"] == "ok"
        bc = post_json(f"http://127.0.0.1:{lan_port}/api/broadcast", {"action": "start"})
        assert bc["command"]["action"] == "start" and bc["command"]["epoch"] == 1
        snap = srv.coordinator_state.snapshot()  # type: ignore[attr-defined]
        assert len(snap["stations"]) == 1 and snap["stations"][0]["ack_epoch"] == 0
    finally:
        srv.shutdown()
        srv.server_close()


# ==============================================================================
# Round-3 Adversarial Audit Regression Tests (12 Hardened Contracts)
# ==============================================================================


def test_live_benchmark_env_adapter_protocol() -> None:
    """Verifies LiveBenchmarkEnvAdapter handles native BenchmarkEnv None reset, scalar False step, root_link_pose_w & 3D gate."""
    import inspect

    sig = inspect.signature(LiveBenchmarkEnvAdapter.from_task_id)
    assert {"width", "height", "tactile_res", "device"}.issubset(sig.parameters.keys())

    class _FakeEntity:
        def __init__(self, pos_xyz: tuple[float, float, float]) -> None:
            pose = torch.tensor([[*pos_xyz, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
            # Native collector_entities.py uses root_link_pose_w!
            self.data = SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=pose))

    class _FakeScene:
        def __init__(self) -> None:
            self.benchmark_entity_names = ("chip",)
            self._ents = {"chip": _FakeEntity((0.42, 0.01, 0.10))}

        def __getitem__(self, key: str):
            return self._ents[key]

    from sensetwin.envs.sim2real_bench.harness_assets import TaskAudioMeta

    class _FakeNativeBenchmarkEnv:
        def __init__(self, *, modality: str = "tactile", task_id: str = "tac_01_fragile_chip") -> None:
            self.device = torch.device("cpu")
            self.task = SimpleNamespace(
                task_id=task_id,
                modality=modality,
                robot_mode="franka_robotiq",
                audio_meta=TaskAudioMeta(),
                controller_factory=lambda _ctx: SimpleNamespace(step=lambda c: setattr(c, "expert_called", True)),
            )
            self.cfg = SimpleNamespace(
                sensors=SimpleNamespace(width=224, height=224, observe=("scene", "wrist"))
            )
            self.scene = _FakeScene()
            self.visual_tactile = True
            self._last_pair_forces = {"chip": torch.tensor([1.25], dtype=torch.float32)}
            self._last_pad_forces = {"left": torch.tensor([1.10], dtype=torch.float32)}
            self._ctx = SimpleNamespace(
                scripted=False,
                step_idx=0,
                time_s=0.0,
                custom_events=[],
                custom_speed=0.0,
                custom_activity=0.0,
                ep_spec=SimpleNamespace(variant_id=1),
            )
            self.settled_ticks = 0
            self.last_step_targets: torch.Tensor | None = None
            self.closed = False

        def context(self, idx: int = 0):
            assert idx == 0
            return self._ctx

        def reset(self, seed: int | None = None, env_ids=None):
            assert env_ids == [0]
            return None  # Native BenchmarkEnv.reset returns None!

        def settle(self, ticks: int) -> None:
            self.settled_ticks = ticks

        def advance(self, render: bool = True) -> None:
            assert render is True

        def read_state(self) -> torch.Tensor:
            raw = torch.zeros((1, 22), dtype=torch.float32)
            raw[0, 7] = 0.35
            return raw

        def read_cameras(self) -> torch.Tensor:
            return torch.full((1, 2 * 224 * 224 * 3), 0.5, dtype=torch.float32)

        def tactile_read(self, env_idx: int, force_n: float = 0.0, pad_forces=None):
            pad_rgb = np.full((224, 224, 3), 130, dtype=np.uint8)
            snap_pad = SimpleNamespace(frame=TactileFrame(rgb=pad_rgb))
            return {"left": snap_pad, "right": snap_pad}

        def step(self, targets: torch.Tensor):
            assert targets.shape == (1, 8)
            self.last_step_targets = targets.detach().clone()
            # Native benchmark_lifecycle.py:47 returns scalar Python False, False (NOT tensors!)
            return (None, torch.zeros((1,)), False, False, {"log": {}})

        def check_episode(self, env_idx: int = 0):
            return True, {"progress_score": 0.95}

        def close(self) -> None:
            self.closed = True

    fake_raw = _FakeNativeBenchmarkEnv()
    live = LiveBenchmarkEnvAdapter(fake_raw)
    assert live.IS_SYNTHETIC is False
    obs0 = live.reset(seed=10000)
    assert fake_raw.settled_ticks == 8
    assert obs0["state"].shape == (8,)
    assert obs0["images"]["scene"].shape == (224, 224, 3) and obs0["images"]["wrist"].shape == (224, 224, 3)
    assert obs0["tactile"].shape == (2, 224, 224, 3)
    np.testing.assert_allclose(obs0["object_poses"][:3], [0.42, 0.01, 0.10], atol=1e-6)

    obs_e, _, _ = live.step_expert()
    assert obs_e["audio_mel"].shape == (64, 16, 1)
    fake_raw.context(0).phase = "contact"  # Simulate retained expert waypoint phase at contact handoff

    act = np.array([0.0, -0.4, 0.0, -2.0, 0.0, 2.2, 0.5, 0.040], dtype=np.float32)
    obs1, done1, info1 = live.step(act)
    assert fake_raw.context(0).scripted is False
    assert fake_raw.context(0).phase == "policy_rollout"
    assert done1 is True and info1["progress_score"] == pytest.approx(0.95)
    assert fake_raw.last_step_targets is not None
    assert float(fake_raw.last_step_targets[0, 7].item()) > 0.30
    live.close()
    assert fake_raw.closed is True

    # Required 3D/Omni task MUST fail loudly (never silently returning zero pointcloud) when sensed 3D capture fails!
    fake_3d = _FakeNativeBenchmarkEnv(modality="geometric", task_id="3d_01_stack_blocks_three")
    live_3d = LiveBenchmarkEnvAdapter(fake_3d)
    with pytest.raises(RuntimeError, match="3D pointcloud capture"):
        live_3d.reset(seed=10000)


def test_post_action_observation_alignment(tmp_path: Path) -> None:
    """Verifies post_action rows (o_{t+1}, a_t) supervise a_{t+1..t+8} and drop t == T - 1."""
    h5_post = _write_synthetic_twin26_h5(
        tmp_path / "post_act.h5",
        num_episodes=2,
        steps_per_ep=10,
        observation_phase="post_action",
    )
    with h5py.File(h5_post, "a") as hf:
        ac = np.zeros((10, 8), dtype=np.float32)
        for t in range(10):
            ac[t, 0] = float(t) * 0.05
            ac[t, 7] = 0.04
        hf["episode_0000"]["action"][...] = ac
        hf["episode_0001"]["action"][...] = ac

    ds_post = Twin26WindowDataset(h5_post, split="all")
    assert len(ds_post) == 18  # 2 episodes * 9 valid steps (t == 9 dropped in each episode!)
    # Row 0 holds o_1 (post a_0) and MUST supervise [a_1, a_2, ..., a_8], NEVER a_0 (0.0)!
    assert float(ds_post[0]["actions"][0, 0].item()) == pytest.approx(0.05, abs=1e-6)
    assert float(ds_post[0]["actions"][7, 0].item()) == pytest.approx(8 * 0.05, abs=1e-6)


def test_training_uses_all_demos_and_ignores_independent_test_data(tmp_path: Path) -> None:
    h5_p = _write_synthetic_twin26_h5(
        tmp_path / "train.h5", robot_mode="piper_neote", num_episodes=5, steps_per_ep=10,
        constant_channel_idx=6, constant_channel_val=0.009,
    )
    independent = _write_synthetic_twin26_h5(
        tmp_path / "test.h5", robot_mode="piper_neote", num_episodes=1, steps_per_ep=10,
        constant_channel_idx=6, constant_channel_val=0.068,
    )
    assert build_decoupled_splits([0]) == ((0,), ())
    assert verify_twin26_dataset(independent, write_lockfiles=False).num_episodes == 1
    with h5py.File(independent, "a") as hf:
        manifest = json.loads(hf.attrs["manifest"])
        manifest["sim2real_contract"] = {"collection_split": "test"}
        hf.attrs["manifest"] = json.dumps(manifest)
    with pytest.raises(DatasetContractError, match="collection_split='test'"):
        Twin26WindowDataset(independent)
    assert build_decoupled_splits(range(5), split_seed=42) == (tuple(range(5)), ())
    ds = Twin26WindowDataset(h5_p)
    assert len(ds.episodes) == 5 and ds.action_layout.constant_mask[6] is True
    with pytest.raises(ValueError, match="independent tests"):
        Twin26WindowDataset(h5_p, split="val")


def test_real_collector_quad_pad_mapping_and_fastwam_3view_672(tmp_path: Path) -> None:
    """Verifies real collector screen_left_l/r + screen_right_l/r quad pads & FastWAM 224x672 3-camera strip."""
    h5_quad = _write_synthetic_twin26_h5(
        tmp_path / "real_quad.h5",
        task_id="tac_08_bimanual_bottle_cap",
        robot_mode="piper_neote",
        num_episodes=2,
        steps_per_ep=10,
        use_real_collector_quad_names=True,
        include_synthetic_combined_wrist=True,
    )
    ds = Twin26WindowDataset(h5_quad, split="all")
    item = ds[0]
    assert item["tactile"].shape == (4, 3, 224, 224)
    assert item["event_tactile_seq"].shape == (72, 32)
    # Must NOT be neutral 128 constant gray!
    assert float(item["tactile"].std().item()) > 0.02

    rgb = np.full((224, 224, 3), 90, dtype=np.uint8)
    strip = concat_fastwam_full224_views({"scene": rgb, "wrist": rgb, "wrist_left": rgb, "wrist_right": rgb})
    assert strip.shape == (224, 672, 3)


def test_all_intervention_input_paths_no_bypass(tmp_path: Path) -> None:
    """Verifies shuffle_history stays within <=72-step window and delay_audio_4/delay_touch_4 affect all specialist paths."""
    h5_p = _write_synthetic_twin26_h5(tmp_path / "intv.h5", num_episodes=2, steps_per_ep=10)
    ds = Twin26WindowDataset(h5_p, split="all")
    model = build_twin26_torch_model("ours_event_query_sa", state_dim=8, action_dim=8, action_layout=ds.action_layout, hidden_dim=64)

    ad_shuf = UnifiedTwin26PolicyAdapter(
        "ours_event_query_sa",
        model,
        robot_mode="franka_robotiq",
        intervention="shuffle_history",
        seed=17,
    )
    ad_shuf.reset(seed=17)
    base_obs = {
        "state": np.zeros(8, dtype=np.float32),
        "images": {"scene": np.zeros((224, 224, 3), dtype=np.uint8), "wrist": np.zeros((224, 224, 3), dtype=np.uint8)},
        "tactile": np.full((2, 224, 224, 3), 128, dtype=np.uint8),
        "pointcloud": np.zeros((128, 6), dtype=np.float32),
        "audio_mel": np.full((64, 16, 1), -4.0, dtype=np.float32),
    }
    # Step 0 has sentinel +77.0 audio, then steps 1..95 have -4.0 audio
    obs_sentinel = dict(base_obs, audio_mel=np.full((64, 16, 1), 77.0, dtype=np.float32))
    ad_shuf.observe_tick(obs_sentinel)
    for _ in range(95):
        ad_shuf.observe_tick(base_obs)
    b_shuf = ad_shuf._assemble_live_batch()
    # Sentinel from step 0 is >72 steps old and MUST NEVER reappear under shuffle_history!
    assert float(b_shuf["event_audio_seq"].max().item()) < 10.0

    # Verify delay_audio_4 delays audio_mel_pibe57 / audio_mel_ast200 and delay_touch_4 delays tactile specialist inputs
    ad_clean = UnifiedTwin26PolicyAdapter("ours_event_query_sa", model, robot_mode="franka_robotiq", intervention="clean", seed=17)
    ad_da = UnifiedTwin26PolicyAdapter("ours_event_query_sa", model, robot_mode="franka_robotiq", intervention="delay_audio_4", seed=17)
    ad_dt = UnifiedTwin26PolicyAdapter("ours_event_query_sa", model, robot_mode="franka_robotiq", intervention="delay_touch_4", seed=17)
    for ad in (ad_clean, ad_da, ad_dt):
        for _ in range(8):
            ad.observe_tick(base_obs)
    spike_obs = dict(
        base_obs,
        audio_mel=np.full((64, 16, 1), -0.5, dtype=np.float32),
        tactile=np.full((2, 224, 224, 3), 240, dtype=np.uint8),
    )
    for ad in (ad_clean, ad_da, ad_dt):
        ad.observe_tick(spike_obs)
    bc = ad_clean._assemble_live_batch()
    bda = ad_da._assemble_live_batch()
    bdt = ad_dt._assemble_live_batch()
    assert float(bc["audio_mel"].mean().item()) == pytest.approx(-0.5, abs=1e-5)
    assert float(bda["audio_mel"].mean().item()) == pytest.approx(-4.0, abs=1e-5)  # Delayed by 4 steps!
    assert float(bda["audio_mel_ast200"].max().item()) == pytest.approx(-4.0, abs=1e-5)
    assert float(bc["tactile"].mean().item()) == pytest.approx(240.0 / 255.0, abs=1e-4)
    assert float(bdt["tactile"].mean().item()) == pytest.approx(128.0 / 255.0, abs=1e-4)  # Delayed by 4 steps!


def test_unmatched_handoff_excluded_and_clean_always_runs_first(tmp_path: Path) -> None:
    """Verifies clean always runs first even when omitted/reordered, and handoff_mismatch is excluded from paired SR."""
    h5_p = _write_synthetic_twin26_h5(tmp_path / "pair.h5", num_episodes=2, steps_per_ep=10)
    ds = Twin26WindowDataset(h5_p, split="all")
    model = build_twin26_torch_model("act", state_dim=8, action_dim=8, action_layout=ds.action_layout, hidden_dim=32)
    adapter = UnifiedTwin26PolicyAdapter("act", model, robot_mode="franka_robotiq")

    call_counter = {"seed11_runs": 0}

    class _PerturbedSecondRunEnv(SyntheticBenchEnv):
        def step_expert(self):
            obs, done, info = super().step_expert()
            if self._seed == 11 and call_counter["seed11_runs"] > 1 and self._step == self.handoff_step:
                obs = dict(obs)
                obs["object_poses"] = obs["object_poses"] + 0.05  # Trigger HandoffFingerprint mismatch!
            return obs, done, info

        def reset(self, *, seed: int = 0):
            if seed == 11:
                call_counter["seed11_runs"] += 1
            return super().reset(seed=seed)

    ev = Twin26ClosedLoopEvaluator(
        lambda: _PerturbedSecondRunEnv(max_steps=16, handoff_step=8),
        task_id="omni_03_bimanual_latches",
        robot_mode="franka_robotiq",
        max_steps=16,
        handoff_step=8,
    )
    # Pass mute_audio BEFORE clean -> evaluator MUST reorder clean first and catch seed 11 mismatch!
    rep = ev.evaluate_suite(
        adapter,
        seeds=(10, 11),
        mode="paired_contact_start",
        interventions=("mute_audio", "clean"),
    )
    assert list(rep["results_by_intervention"].keys())[0] == "clean"
    mute_blk = rep["results_by_intervention"]["mute_audio"]
    assert mute_blk["handoff_mismatches"] == 1
    assert mute_blk["paired_matched_episodes"] == 1
    assert mute_blk["unpaired_excluded_episodes"] == 1
    assert mute_blk["pairing_coverage_rate"] == pytest.approx(0.5)


def test_external_real_backend_refuses_silent_surrogate_fallback(tmp_path: Path) -> None:
    """Verifies external_mode='real' refuses silent surrogate training, and surrogate checkpoints block without opt-in."""
    h5_p = _write_synthetic_twin26_h5(tmp_path / "ext.h5", num_episodes=2, steps_per_ep=10)
    with pytest.raises(RuntimeError, match="SENSETWIN_PYTHON_FASTWAM"):
        train_twin26_policy(
            Twin26TrainConfig(
                experiment_mode="debug",
                policy_id="fastwam",
                dataset_path=str(h5_p),
                out_dir=str(tmp_path / "real_fail"),
                max_steps=2,
                batch_size=2,
                hidden_dim=32,
                external_mode="real",
            )
        )

    smoke = train_twin26_policy(
        Twin26TrainConfig(
            experiment_mode="debug",
            policy_id="fastwam",
            dataset_path=str(h5_p),
            out_dir=str(tmp_path / "smoke_ok"),
            max_steps=2,
            batch_size=2,
            hidden_dim=32,
            external_mode="smoke_surrogate",
        )
    )
    assert smoke["publication_eligible"] is False
    with pytest.raises(RuntimeError, match="surrogate"):
        load_twin26_checkpoint(smoke["checkpoints"]["deploy_zero_overhead"], allow_external_surrogate=False)
    ad_ok, _ = load_twin26_checkpoint(smoke["checkpoints"]["deploy_zero_overhead"], allow_external_surrogate=True)
    assert ad_ok.policy_id == "fastwam"


def test_gpu_visibility_nonzero_device_maps_to_cuda0_and_ssh_wrap(tmp_path: Path) -> None:
    """Verifies CUDA_VISIBLE_DEVICES=3 pairs with --device cuda:0 across train/eval/intervene and SSH wraps remote hosts."""
    sched = Twin26DAGScheduler(
        CONFIGS_DIR / "twin26" / "track_omni_ablation_and_causal.json",
        run_root=tmp_path / "gpu_map",
    )
    local_slot3 = GPUSlot("localhost:3", "pro5000_48gb", "localhost", 3, 48)
    remote_slot5 = GPUSlot(
        "gpu-node-b:5",
        "rtx4090_24gb",
        "gpu-node-b",
        5,
        24,
        remote_repo_root="/workspace/SenseTwin",
        remote_python="/opt/conda/bin/python",
    )

    for stage_name in ("train", "eval", "intervene"):
        job = next(j for j in sched.jobs if j.stage == stage_name)
        argv, env = sched.build_job_command(job, local_slot3, use_cuda=True)
        assert env["CUDA_VISIBLE_DEVICES"] == "3"
        dev_idx = argv.index("--device")
        assert argv[dev_idx + 1] == "cuda:0"  # NEVER cuda:3 inside CUDA_VISIBLE_DEVICES=3!

        r_argv, r_env = sched.build_job_command(job, remote_slot5, use_cuda=True)
        assert r_argv[:4] == ["ssh", "-o", "BatchMode=yes", "gpu-node-b"]
        assert "CUDA_VISIBLE_DEVICES=5" in r_argv[4] and "--device cuda:0" in r_argv[4]
        assert r_env == {}


def test_scheduler_exclusive_lock_and_spec_sha_resume(tmp_path: Path) -> None:
    """Verifies O_CREAT|O_EXCL atomic lockfile, output/spec_sha256 resume validation, and _synthetic job separation."""
    lock_p = tmp_path / "job" / "running.lock"
    assert acquire_exclusive_lockfile(lock_p, {"pid": 1}) is True
    assert acquire_exclusive_lockfile(lock_p, {"pid": 2}) is False

    sched_real = Twin26DAGScheduler(CONFIGS_DIR / "twin26" / "main_table1_16gpus.json", run_root=tmp_path / "r", synthetic_eval=False)
    sched_syn = Twin26DAGScheduler(CONFIGS_DIR / "twin26" / "main_table1_16gpus.json", run_root=tmp_path / "r", synthetic_eval=True)
    eval_real = next(j for j in sched_real.jobs if j.stage == "eval")
    eval_syn = next(j for j in sched_syn.jobs if j.stage == "eval")
    assert eval_real.job_id != eval_syn.job_id and "_synthetic" in eval_syn.job_id

    # Fake done.json WITH output vs missing upstream ancestors vs WITH upstream ancestors vs WITHOUT output
    out_file = Path(eval_real.expected_outputs[0])
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("{}", encoding="utf-8")
    done_p = sched_real.job_state_dir(eval_real.job_id) / "done.json"
    done_p.parent.mkdir(parents=True, exist_ok=True)
    done_p.write_text(json.dumps({"spec_sha256": eval_real.spec_sha256()}), encoding="utf-8")
    # Without completed upstream verify/train ancestors, downstream eval MUST NOT be considered done!
    assert sched_real.is_job_done(eval_real) is False

    jmap_real = {j.job_id: j for j in sched_real.jobs}
    train_anc = jmap_real[eval_real.depends_on[0]]
    verify_anc = jmap_real[train_anc.depends_on[0]]
    for anc in (verify_anc, train_anc):
        for anc_out in anc.expected_outputs:
            ap = Path(anc_out)
            ap.parent.mkdir(parents=True, exist_ok=True)
            ap.write_text("{}", encoding="utf-8")
        ad = sched_real.job_state_dir(anc.job_id) / "done.json"
        ad.parent.mkdir(parents=True, exist_ok=True)
        ad.write_text(json.dumps({"spec_sha256": anc.spec_sha256()}), encoding="utf-8")
    assert sched_real.is_job_done(eval_real) is True

    out_file.unlink()
    assert sched_real.is_job_done(eval_real) is False


def test_publication_table_unique_train_seeds_no_double_clean(tmp_path: Path) -> None:
    """Verifies paired_contact_start + causal_interventions clean reports across 3 seeds report exact Seeds = 3."""
    for s in (0, 1, 2):
        sdir = tmp_path / "pub_runs" / "omni_03_bimanual_latches" / "ours_event_query_sa" / f"seed_{s}"
        sdir.mkdir(parents=True, exist_ok=True)
        base_doc = {
            "schema_version": "twin26.eval_report.v2",
            "task_id": "omni_03_bimanual_latches",
            "policy_id": "ours_event_query_sa",
            "mode": "paired_contact_start",
            "train_seed": s,
            "publication_eligible": True,
        }
        (sdir / "eval_paired_contact_start.json").write_text(
            json.dumps({**base_doc, "results_by_intervention": {"clean": {"success_rate": 0.8, "mean_progress_score": 0.9}}}),
            encoding="utf-8",
        )
        (sdir / "eval_causal_interventions.json").write_text(
            json.dumps(
                {
                    **base_doc,
                    "results_by_intervention": {
                        "clean": {"success_rate": 0.8, "mean_progress_score": 0.9},
                        "mute_audio": {"success_rate": 0.4, "mean_progress_score": 0.6},
                    },
                }
            ),
            encoding="utf-8",
        )
    assert "ours_event_query_sa" not in export_icml_markdown_tables(tmp_path / "pub_runs")
    md = export_icml_markdown_tables(tmp_path / "pub_runs", include_non_publication=True)
    assert "| `omni_03_bimanual_latches` | `ours_event_query_sa` | `paired_contact_start` | `clean` | 3 |" in md
    assert "| 6 |" not in md


def test_full_checkpoint_load_then_strip_and_vla_wam_gate_active(tmp_path: Path) -> None:
    """Verifies full last.pt loads & strips cleanly, VLA-WAM slow_gate affects inference, and RDP runs 2 stages."""
    h5_p = _write_synthetic_twin26_h5(tmp_path / "full_ckpt.h5", num_episodes=3, steps_per_ep=10)
    s_ours = train_twin26_policy(
        Twin26TrainConfig(
            experiment_mode="debug",
            policy_id="ours_event_query_sa",
            dataset_path=str(h5_p),
            out_dir=str(tmp_path / "ours_last"),
            max_steps=4,
            batch_size=2,
            hidden_dim=32,
            log_every_steps=2,
        )
    )
    ad_last, _ = load_twin26_checkpoint(s_ours["checkpoints"]["last"], for_inference=True)
    assert ad_last.model.soft_align_heads is None

    # RDP 2-stage transition (stage1_ae -> stage2_ldm)
    s_rdp = train_twin26_policy(
        Twin26TrainConfig(
            experiment_mode="debug",
            policy_id="rdp_joint8",
            dataset_path=str(h5_p),
            out_dir=str(tmp_path / "rdp_2stage"),
            max_steps=4,
            batch_size=2,
            hidden_dim=32,
            log_every_steps=2,
        )
    )
    ad_rdp, _ = load_twin26_checkpoint(s_rdp["checkpoints"]["deploy_zero_overhead"], for_inference=True)
    assert ad_rdp.model.training_stage == "stage2_ldm"

    # VLA-WAM slow_gate must measurably alter inference prediction when non-zero!
    ds = Twin26WindowDataset(h5_p, split="train")
    batch = collate_twin26_batch([ds[0]])
    wam = build_twin26_torch_model("vla_wam", state_dim=8, action_dim=8, action_layout=ds.action_layout, hidden_dim=32)
    with torch.no_grad():
        for p in wam.slow_proj.parameters():
            p.fill_(0.25)
        wam.slow_gate.fill_(0.0)
        pred_zero = wam.predict_chunk(batch, sample_seed=5)
        wam.slow_gate.fill_(2.0)
        pred_gated = wam.predict_chunk(batch, sample_seed=5)
    assert float((pred_gated - pred_zero).abs().max().item()) > 1e-4


def test_piper_gripper_meter_roundtrip_and_twin26_aligner_checkpoint_restore(tmp_path: Path) -> None:
    """Verifies piper_neote commands physical meters directly (0.009 m -> 0.009 m) and Twin26 aligner restores 224x224."""
    arm = make_dry_run_arm("piper_neote", state_dim=14)
    cmd = np.zeros(14, dtype=np.float32)
    cmd[6] = 0.009
    cmd[13] = 0.021
    arm.send_action(cmd)
    q13, right_grip, _ = arm.read_state()
    assert float(q13[6]) == pytest.approx(0.009, abs=1e-6)
    assert float(right_grip) == pytest.approx(0.021, abs=1e-6)

    h5_p = _write_synthetic_twin26_h5(tmp_path / "al.h5", num_episodes=2, steps_per_ep=10)
    s = train_twin26_policy(
        Twin26TrainConfig(
            experiment_mode="debug",
            policy_id="act",
            dataset_path=str(h5_p),
            out_dir=str(tmp_path / "act_ckpt"),
            max_steps=2,
            batch_size=2,
            hidden_dim=32,
        )
    )
    _, payload = load_twin26_checkpoint(s["checkpoints"]["deploy_zero_overhead"])
    aligner = SenseTwinObservationAligner.from_checkpoint_payload(payload)
    assert aligner.image_size_wh == (224, 224)
    assert aligner.tactile_size_wh == (224, 224)
    assert aligner.tactile_repr == "diff"

    bad_frame = RealObservationFrame(
        timestamp_s=0.0,
        joint_pos=np.zeros(7, dtype=np.float32),
        gripper_width=0.04,
        rgb={"scene": np.zeros((120, 160, 3), dtype=np.uint8)},
    )
    with pytest.raises(ValueError, match="224"):
        aligner.align_frame(bad_frame)


def test_round4_donor_causality_tactile_diff_res_full_sha_ssh_and_real_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers all Round-4 audit items: causal donor slicing, swap_mismatch guard, tactile_diff res, full SHA, POSIX SSH, real weights."""
    # 1. P1-1: Zero future donor leakage with a 150-tick donor!
    donor_150 = [np.full((64, 16), float(k), dtype=np.float32) for k in range(150)]
    tac_dummy = [np.full((2, 4, 4, 3), 128, dtype=np.uint8) for _ in range(150)]
    # Recipient tick 0 (1 frame accumulated) MUST receive donor tick 0 (0.0), NEVER donor tick 78!
    aud_t0, _ = intervene_raw_sensor_window(
        [np.zeros((64, 16), dtype=np.float32)],
        tac_dummy[:1],
        intervention="swap_mismatch",
        window_limit=72,
        tactile_neutral_fn=lambda x: np.full_like(x, 128),
        rng=np.random.default_rng(0),
        donor_audio=donor_150,
    )
    assert len(aud_t0) == 1 and float(aud_t0[0].mean()) == pytest.approx(0.0)
    # Recipient tick 44 (45 frames accumulated) MUST receive donor ticks 0..44 (last = 44.0), NEVER tick 122!
    aud_t44, _ = intervene_raw_sensor_window(
        [np.zeros((64, 16), dtype=np.float32) for _ in range(45)],
        tac_dummy[:45],
        intervention="swap_mismatch",
        window_limit=72,
        tactile_neutral_fn=lambda x: np.full_like(x, 128),
        rng=np.random.default_rng(0),
        donor_audio=donor_150,
    )
    assert len(aud_t44) == 45 and float(aud_t44[-1].mean()) == pytest.approx(44.0)

    # 2. P1-2: Missing valid mismatch donor MUST raise ValueError (no silent arbitrary fallback!)
    h5_p = _write_synthetic_twin26_h5(tmp_path / "r4.h5", num_episodes=3, steps_per_ep=10)
    ds = Twin26WindowDataset(h5_p, split="all")
    act_m = build_twin26_torch_model("act", state_dim=8, action_dim=8, action_layout=ds.action_layout, hidden_dim=32)
    ad = UnifiedTwin26PolicyAdapter("act", act_m, robot_mode="franka_robotiq")
    ev = Twin26ClosedLoopEvaluator(
        lambda: SyntheticBenchEnv(max_steps=12, handoff_step=4),
        task_id="omni_03_bimanual_latches",
        robot_mode="franka_robotiq",
        max_steps=12,
        handoff_step=4,
    )
    # Seeds 10 and 12 both have seed % 2 == 0 -> variant_id == 0 -> no variant_id != 0 donor exists!
    with pytest.raises(ValueError, match="swap_mismatch"):
        ev.evaluate_suite(ad, seeds=(10, 12), mode="paired_contact_start", interventions=("swap_mismatch",))

    # 3. P1-5 & P1-6: Full interior point-cloud SHA-256 + 224x224 raw alongside 120x160 tactile_diff rejection!
    m_before = verify_twin26_dataset(h5_p)
    with h5py.File(h5_p, "a") as hf:
        # Mutate ONLY interior frame 5 (not frame 0 or -1!) of pointcloud
        hf["episode_0001"]["observation.sensors"]["pointcloud_fused:workspace"]["values"][5, 0, 0] += 0.1234
    m_after = verify_twin26_dataset(h5_p)
    assert m_before.dataset_sha256 != m_after.dataset_sha256

    h5_bad_diff = _write_synthetic_twin26_h5(tmp_path / "bad_diff.h5", num_episodes=2, steps_per_ep=8)
    with h5py.File(h5_bad_diff, "a") as hf:
        sens = hf["episode_0000"]["observation.sensors"]
        del sens["tactile_diff:pad_left"]["values"]
        sens["tactile_diff:pad_left"].create_dataset(
            "values",
            data=np.full((8, 120, 160, 3), 128, dtype=np.uint8),
        )
    with pytest.raises(ResolutionContractError):
        verify_twin26_dataset(h5_bad_diff)
    with pytest.raises(ResolutionContractError):
        Twin26WindowDataset(h5_bad_diff, split="all")

    # 4. P1-7: Remote Linux SSH command from Windows contains ZERO Windows backslashes + train budget invalidates eval SHA!
    suite_doc_a = json.loads((CONFIGS_DIR / "twin26" / "track_omni_ablation_and_causal.json").read_text(encoding="utf-8"))
    p_a = tmp_path / "s_a.json"
    p_b = tmp_path / "s_b.json"
    suite_doc_a["protocol"]["max_steps"] = 20000
    p_a.write_text(json.dumps(suite_doc_a), encoding="utf-8")
    suite_doc_b = json.loads(json.dumps(suite_doc_a))
    suite_doc_b["protocol"]["max_steps"] = 30000
    p_b.write_text(json.dumps(suite_doc_b), encoding="utf-8")
    sc_a = Twin26DAGScheduler(p_a, run_root=tmp_path / "ra")
    sc_b = Twin26DAGScheduler(p_b, run_root=tmp_path / "ra")
    ev_a = next(j for j in sc_a.jobs if j.stage == "eval")
    ev_b = next(j for j in sc_b.jobs if j.stage == "eval")
    assert ev_a.spec_sha256() != ev_b.spec_sha256()

    rem_slot = GPUSlot(
        "linux:2",
        "pro5000_48gb",
        "gpu-linux-01",
        2,
        48,
        remote_repo_root="/workspace/SenseTwin",
        remote_python="/opt/conda/bin/python",
    )
    r_argv, _ = sc_a.build_job_command(ev_a, rem_slot, use_cuda=True)
    assert "\\" not in r_argv[4]
    assert "/workspace/SenseTwin/scripts/twin26.py" in r_argv[4]

    # 5. P1-8: Real BimanualPiperNeoteRealArm validates physical meter jaw range BEFORE calling send_hook!
    sent_cmds: list[np.ndarray] = []
    real_piper = BimanualPiperNeoteRealArm(dry_run=False, send_hook=lambda c: sent_cmds.append(c.copy()))
    bad_norm_cmd = np.zeros(14, dtype=np.float32)
    bad_norm_cmd[6] = -1.0  # Invalid normalized [-1, 1] value instead of meters [0, 0.072]!
    with pytest.raises(ValueError, match="physical meter range"):
        real_piper.send_action(bad_norm_cmd)
    assert len(sent_cmds) == 0

    # O03 delegates physics to its native implementation and preserves its verdict.
    monitor = TaskPhysicsMonitor("omni_03_bimanual_latches")
    updates = []
    raw = SimpleNamespace(update_policy_physics=lambda *args: updates.append(args))
    monitor.update_live_policy_physics(raw, {}, None, 1.0)
    assert updates == [({}, None, 1.0)]
    metrics = {"branches": 4}
    assert monitor.evaluate_policy_mode_override(raw, False, metrics, None) == (False, metrics)

    # 7. P0-4 & Round-5 P0-2: Reject zero weights AND reject fake garbage .safetensors; accept real tensors + worker SHA handshake!
    monkeypatch.setenv("SENSETWIN_PYTHON_FASTWAM", sys.executable)
    monkeypatch.setenv("SENSETWIN_UPSTREAM_CMD_FASTWAM", f'"{sys.executable}" -c "pass"')
    with pytest.raises(RuntimeError, match="ZERO non-empty loadable weight files"):
        train_twin26_policy(
            Twin26TrainConfig(
                experiment_mode="debug",
                policy_id="fastwam",
                dataset_path=str(h5_p),
                out_dir=str(tmp_path / "ext_fake_zero"),
                max_steps=2,
                batch_size=2,
                external_mode="real",
            )
        )

    garbage_script = tmp_path / "garbage_safetensors.py"
    garbage_script.write_text(
        "import pathlib, sys\n"
        "out = pathlib.Path(sys.argv[1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'adapter_model.safetensors').write_bytes(b'TWIN26_VERIFIED_WEIGHTS' * 16)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(
        "SENSETWIN_UPSTREAM_CMD_FASTWAM",
        f'"{sys.executable}" "{garbage_script}" "{{output_checkpoint_dir}}"',
    )
    with pytest.raises(RuntimeError, match="Corrupt or unloadable upstream weight artifact"):
        train_twin26_policy(
            Twin26TrainConfig(
                experiment_mode="debug",
                policy_id="fastwam",
                dataset_path=str(h5_p),
                out_dir=str(tmp_path / "ext_garbage_st"),
                max_steps=2,
                batch_size=2,
                external_mode="real",
            )
        )

    writer_script = tmp_path / "real_safetensors_trainer.py"
    writer_script.write_text(
        "import json, pathlib, struct, sys\n"
        "import numpy as np\n"
        "out = pathlib.Path(sys.argv[1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "w = np.ones((16, 8), dtype=np.float32)\n"
        "raw = w.tobytes()\n"
        "hdr = json.dumps({'action_head.weight': {'dtype': 'F32', 'shape': [16, 8], 'data_offsets': [0, len(raw)]}}).encode('utf-8')\n"
        "(out / 'adapter_model.safetensors').write_bytes(struct.pack('<Q', len(hdr)) + hdr + raw)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(
        "SENSETWIN_UPSTREAM_CMD_FASTWAM",
        f'"{sys.executable}" "{writer_script}" "{{output_checkpoint_dir}}"',
    )
    real_res = train_twin26_policy(
        Twin26TrainConfig(
            experiment_mode="debug",
            policy_id="fastwam",
            dataset_path=str(h5_p),
            out_dir=str(tmp_path / "ext_real_verified"),
            max_steps=2,
            batch_size=2,
            external_mode="real",
        )
    )
    assert real_res["status"] == "completed_external_real"
    assert real_res["publication_eligible"] is False
    assert real_res["pretrained_weights_loaded"] is False
    assert real_res["official_evidence"] is None
    assert real_res["upstream_weights_manifest"]["total_params"] == 128
    bundle_sha = real_res["upstream_weights_manifest"]["bundle_sha256"]
    ckpt_real = real_res["checkpoints"]["deploy_zero_overhead"]

    # Round-5 P0-2 & Round-6 P1-4: Worker SHA mismatch rejected WITHOUT killing persistent worker server!
    bad_q: queue.Queue[int] = queue.Queue()
    bad_th = threading.Thread(
        target=serve_foundation_worker_once_or_loop,
        args=(lambda *_a: None,),
        kwargs={"ready_queue": bad_q, "loaded_weights_sha256": "wrong_sha256"},
        daemon=True,
    )
    bad_th.start()
    bad_port = bad_q.get(timeout=5.0)
    try:
        monkeypatch.setenv("SENSETWIN_WORKER_ENDPOINT_FASTWAM", f"127.0.0.1:{bad_port}")
        with pytest.raises(RuntimeError, match="digest mismatch|reset failed"):
            load_twin26_checkpoint(ckpt_real)
        # Digest-mismatch cleanup MUST NOT terminate the persistent worker server!
        assert bad_th.is_alive() is True
    finally:
        FoundationWorkerClient("127.0.0.1", bad_port).shutdown_server()
        bad_th.join(timeout=5.0)

    # Round-6 P1-2: BF16 NaN, F16 NaN, and overlapping data_offsets in .safetensors MUST be rejected!
    import struct as _struct

    from sensetwin.learning.twin26.external_bridges import (
        _validate_loadable_weight_file,
    )

    bf16_nan_st = tmp_path / "bf16_nan.safetensors"
    bf16_raw = np.array([0x3F80, 0x7FC0, 0x3F80, 0x3F80], dtype=np.dtype("<u2")).tobytes()  # 0x7FC0 = BF16 qNaN
    bf16_hdr = json.dumps({"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode("utf-8")
    bf16_nan_st.write_bytes(_struct.pack("<Q", len(bf16_hdr)) + bf16_hdr + bf16_raw)
    with pytest.raises(RuntimeError, match="Non-finite.*BF16"):
        _validate_loadable_weight_file(bf16_nan_st)

    f16_nan_st = tmp_path / "f16_nan.safetensors"
    f16_raw = np.array([1.0, np.nan, 2.0, 3.0], dtype=np.dtype("<f2")).tobytes()
    f16_hdr = json.dumps({"w": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode("utf-8")
    f16_nan_st.write_bytes(_struct.pack("<Q", len(f16_hdr)) + f16_hdr + f16_raw)
    with pytest.raises(RuntimeError, match="Non-finite.*F16"):
        _validate_loadable_weight_file(f16_nan_st)

    overlap_st = tmp_path / "overlap.safetensors"
    ov_raw = np.ones(6, dtype=np.dtype("<f4")).tobytes()  # 24 bytes
    ov_hdr = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "b": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]},
        }
    ).encode("utf-8")
    overlap_st.write_bytes(_struct.pack("<Q", len(ov_hdr)) + ov_hdr + ov_raw)
    with pytest.raises(RuntimeError, match="Overlapping safetensors data_offsets"):
        _validate_loadable_weight_file(overlap_st)

    worker_events: list[tuple[str, list[str]]] = []

    def _real_worker_fn(op: str, packet, _hdr):
        worker_events.append((op, sorted(packet.keys())))
        if op in ("reset", "observe"):
            return None
        assert packet["event_audio_seq"].shape == (72, 64, 16)
        assert packet["event_tactile_seq"].shape == (72, 16)
        return np.tile(packet["state"][None, :], (8, 1)).astype(np.float32)

    ok_q: queue.Queue[int] = queue.Queue()
    ok_th = threading.Thread(
        target=serve_foundation_worker_once_or_loop,
        args=(_real_worker_fn,),
        kwargs={"ready_queue": ok_q, "loaded_weights_sha256": bundle_sha},
        daemon=True,
    )
    ok_th.start()
    ok_port = ok_q.get(timeout=5.0)
    monkeypatch.setenv("SENSETWIN_WORKER_ENDPOINT_FASTWAM", f"127.0.0.1:{ok_port}")
    try:
        # Session 1 (e.g. eval_full_episode) closes cleanly without killing server
        ext_adapter, _ = load_twin26_checkpoint(ckpt_real)
        try:
            ext_adapter.reset(seed=99)
            obs_sample = {
                "state": np.full(8, 0.12, dtype=np.float32),
                "images": {"scene": np.zeros((224, 224, 3), dtype=np.uint8), "wrist": np.zeros((224, 224, 3), dtype=np.uint8)},
                "tactile": np.full((2, 224, 224, 3), 128, dtype=np.uint8),
                "pointcloud": np.zeros((128, 6), dtype=np.float32),
                "audio_mel": np.full((64, 16, 1), -8.0, dtype=np.float32),
            }
            for step_i in range(5):
                ext_adapter.observe_tick(obs_sample)
                _ = ext_adapter.act_step(sample_seed=step_i)
            ops_seen = [op for op, _ in worker_events]
            assert ops_seen.count("reset") >= 2  # Initial handshake + episode reset()
            assert ops_seen.count("observe") == 5  # Every 30 Hz tick observed!
            assert ops_seen.count("predict") == 2  # 7.5 Hz replans at steps 0 and 4!
        finally:
            ext_adapter.close()
        assert ok_th.is_alive() is True

        # Session 2 (e.g. eval_paired_contact_start) connects to the same persistent worker server!
        ext_adapter_2, _ = load_twin26_checkpoint(ckpt_real)
        try:
            ext_adapter_2.reset(seed=100)
            ext_adapter_2.observe_tick(obs_sample)
            pred2 = ext_adapter_2.act_step(sample_seed=0)
            assert pred2.shape == (8,)
        finally:
            ext_adapter_2.close()
    finally:
        FoundationWorkerClient("127.0.0.1", ok_port).shutdown_server()
        ok_th.join(timeout=5.0)
    assert ok_th.is_alive() is False

    # Use the native condition fields from trial.json, episode.json and metrics.json.
    assert extract_episode_causal_stratum("aud_05_bimanual_ukulele_tuning", 0, {"offset": -18.0}) == "pitch_flat"
    assert extract_episode_causal_stratum("aud_05_bimanual_ukulele_tuning", 0, {"offset": 18.5}) == "pitch_sharp"
    assert extract_episode_causal_stratum("aud_02_steel_bead_dosing", 0, {"score": {"target": 2}}) == "beads_2"
    assert extract_episode_causal_stratum("aud_02_steel_bead_dosing", 0, {"target": 4}) == "beads_4"
    assert extract_episode_causal_stratum("aud_04_coffee_grinding", 0, {"drift": 0}) == "grinder_drift_0"
    assert extract_episode_causal_stratum("omni_01_horizontal_screwdriver", 0, {"condition": "random"}) == "approach_random"

    t_axis = np.array([0.033, 0.066, 0.100, 0.133], dtype=np.float64)
    zeros4 = np.zeros(4, dtype=np.float64)
    mel_400 = analytic_audio(None, t_axis, zeros4, zeros4, zeros4, [(0.01, 0.006, "pluck_400.000Hz")], 0.15, 4, seed=1)
    mel_450 = analytic_audio(None, t_axis, zeros4, zeros4, zeros4, [(0.01, 0.006, "pluck_450.000Hz")], 0.15, 4, seed=1)
    assert float(np.max(np.abs(mel_400 - mel_450))) > 0.25

    ad_swap = UnifiedTwin26PolicyAdapter("act", act_m, robot_mode="franka_robotiq", intervention="swap_mismatch", seed=5)
    ad_swap.reset(seed=5)
    ad_swap.attach_raw_swap_donors(
        [np.full((64, 16, 1), -3.0, dtype=np.float32)],
        [np.full((2, 224, 224, 3), 140, dtype=np.uint8)],
        [np.zeros(16, dtype=np.float32)],
        donor_tac_raw_frames=[np.full((2, 224, 224, 3), 215, dtype=np.uint8)],
    )
    ad_swap.observe_tick(
        {
            "state": np.zeros(8, dtype=np.float32),
            "images": {"scene": np.zeros((224, 224, 3), dtype=np.uint8), "wrist": np.zeros((224, 224, 3), dtype=np.uint8)},
            "tactile": np.full((2, 224, 224, 3), 128, dtype=np.uint8),
            "tactile_raw": np.full((2, 224, 224, 3), 90, dtype=np.uint8),
            "audio_mel": np.full((64, 16, 1), -8.0, dtype=np.float32),
        }
    )
    b_sw = ad_swap._assemble_live_batch()
    assert float(b_sw["tactile"].mean().item()) == pytest.approx(140.0 / 255.0, abs=1e-4)
    assert float(b_sw["tactile_raw"].mean().item()) == pytest.approx(215.0 / 255.0, abs=1e-4)
