"""Twin26 dataset verification gate (>=224x224, SHA-256 version manifest, train-only ActionLayout, post-action alignment) & loader."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from sensetwin.envs.sim2real_bench.collector_audio_mel import (
    MEL_BINS,
    MEL_SILENCE_LOG10,
    MEL_STEP_COLS,
    MEL_WINDOW_COLS,
)
from sensetwin.learning.twin26.contracts import (
    ActionContract,
    ActionLayout,
    CANONICAL_CHUNK_SIZE,
    CANONICAL_CONTROL_HZ,
    CANONICAL_EXECUTE_STEPS,
    DatasetContractError,
    ImageContract,
    MIN_RESOLUTION_PX,
    codec_for_robot_mode,
)

HISTORY_STEPS_72: int = 72  # 2.4 s @ 30 Hz
REAL_QUAD_PAD_SUFFIXES: tuple[str, ...] = (
    "screen_left_l",
    "screen_left_r",
    "screen_right_l",
    "screen_right_r",
)
CANONICAL_QUAD_PAD_SUFFIXES: tuple[str, ...] = (
    "left_pad_left",
    "left_pad_right",
    "right_pad_left",
    "right_pad_right",
)
SINGLE_ARM_PAD_SUFFIXES: tuple[str, ...] = ("pad_left", "pad_right")


@dataclass(frozen=True, slots=True)
class DatasetVersionManifest:
    """Immutable cryptographic & contract identity of a verified Twin26 HDF5 archive."""

    task_id: str
    track: str
    robot_mode: str
    observation_phase: str
    num_episodes: int
    total_frames: int
    raw_state_dim: int
    state_dim: int
    action_dim: int
    control_hz: int
    num_tactile_pads: int
    camera_resolutions_hw: dict[str, tuple[int, int]]
    tactile_resolutions_hw: dict[str, tuple[int, int]]
    has_pointcloud: bool
    has_tactile: bool
    has_audio: bool
    dataset_sha256: str
    roundtrip_max_error: float
    action_layout: dict[str, Any]
    split_seed: int
    train_episodes: tuple[int, ...]
    val_episodes: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "twin26.dataset.v2",
            "task_id": self.task_id,
            "track": self.track,
            "robot_mode": self.robot_mode,
            "observation_phase": self.observation_phase,
            "num_episodes": self.num_episodes,
            "total_frames": self.total_frames,
            "raw_state_dim": self.raw_state_dim,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "control_hz": self.control_hz,
            "num_tactile_pads": self.num_tactile_pads,
            "chunk_contract": {
                "chunk_size": CANONICAL_CHUNK_SIZE,
                "execute_steps": CANONICAL_EXECUTE_STEPS,
                "control_hz": CANONICAL_CONTROL_HZ,
                "min_resolution_px": MIN_RESOLUTION_PX,
            },
            "camera_resolutions_hw": {k: list(v) for k, v in self.camera_resolutions_hw.items()},
            "tactile_resolutions_hw": {k: list(v) for k, v in self.tactile_resolutions_hw.items()},
            "modalities": {
                "pointcloud": self.has_pointcloud,
                "tactile": self.has_tactile,
                "audio": self.has_audio,
            },
            "dataset_sha256": self.dataset_sha256,
            "roundtrip_max_error": self.roundtrip_max_error,
            "action_layout": self.action_layout,
            "splits": {
                "split_seed": self.split_seed,
                "train_episodes": list(self.train_episodes),
                "val_episodes": list(self.val_episodes),
            },
        }


def infer_track_from_task_id(task_id: str) -> str:
    tid = str(task_id).lower().strip()
    if tid.startswith(("3d_", "d0")):
        return "geometric"
    if tid.startswith(("tac_", "t0")):
        return "tactile"
    if tid.startswith(("aud_", "a0")):
        return "acoustic"
    if tid.startswith(("omni_", "o0")):
        return "omni"
    return "general"


def build_decoupled_splits(
    episode_indices: Sequence[int],
    variant_ids: Sequence[int] | None = None,
    *,
    split_seed: int = 2026,
    val_fraction: float = 0.2,
    allow_single_episode: bool = False,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Builds deterministic episode-level train/val splits strictly disjoint and decoupled from ``train_seed``."""
    eps = [int(e) for e in episode_indices]
    if not eps:
        raise DatasetContractError("Dataset contains zero episodes")
    if len(eps) == 1:
        if not allow_single_episode:
            raise DatasetContractError(
                "Twin26 requires at least 2 episodes for disjoint train/val splits (got 1 episode)"
            )
        return (eps[0],), (eps[0],)

    rng = np.random.default_rng(int(split_seed) & 0xFFFFFFFF)
    if variant_ids is not None and len(variant_ids) == len(eps):
        by_var: dict[int, list[int]] = {}
        for ep, vid in zip(eps, variant_ids):
            by_var.setdefault(int(vid), []).append(ep)
        train_list: list[int] = []
        val_list: list[int] = []
        for vid in sorted(by_var):
            bucket = list(by_var[vid])
            rng.shuffle(bucket)
            if len(bucket) == 1:
                train_list.append(bucket[0])
            else:
                n_val = max(1, int(round(len(bucket) * float(val_fraction))))
                n_val = min(n_val, len(bucket) - 1)
                val_list.extend(bucket[:n_val])
                train_list.extend(bucket[n_val:])
        if not val_list:
            val_list.append(train_list.pop())
        if not train_list:
            train_list.append(val_list.pop())
        return tuple(sorted(train_list)), tuple(sorted(val_list))

    perm = list(eps)
    rng.shuffle(perm)
    n_val = max(1, int(round(len(perm) * float(val_fraction))))
    n_val = min(n_val, len(perm) - 1)
    val_eps = tuple(sorted(perm[:n_val]))
    train_eps = tuple(sorted(perm[n_val:]))
    return train_eps, val_eps


def resolve_physical_tactile_keys(sens_group: h5py.Group, *, expected_pads: int) -> tuple[list[str], list[str]]:
    """Selects exact physical tactile pad keys (`2` for Franka, `4` for Bimanual PiPER/ALOHA).

    Supports both real collector quad keys (`tactile:screen_left_l/r`, `tactile:screen_right_l/r`)
    and canonical named quad keys (`tactile_raw:left_pad_left`, etc.), refusing silent 2-pad fallback on 4-pad arms.
    """
    available = set(sens_group.keys())
    if expected_pads == 4:
        for suffixes in (REAL_QUAD_PAD_SUFFIXES, CANONICAL_QUAD_PAD_SUFFIXES):
            raw_cand = [
                f"tactile_raw:{s}" if f"tactile_raw:{s}" in available else f"tactile:{s}"
                for s in suffixes
                if (f"tactile_raw:{s}" in available or f"tactile:{s}" in available)
            ]
            if len(raw_cand) == 4:
                diff_cand = [
                    f"tactile_diff:{s}" if f"tactile_diff:{s}" in available else rk
                    for s, rk in zip(suffixes, raw_cand)
                ]
                return raw_cand, diff_cand
        return [], []

    raw_cand = [
        f"tactile_raw:{s}" if f"tactile_raw:{s}" in available else f"tactile:{s}"
        for s in SINGLE_ARM_PAD_SUFFIXES
        if (f"tactile_raw:{s}" in available or f"tactile:{s}" in available)
    ]
    if len(raw_cand) == 2:
        diff_cand = [
            f"tactile_diff:{s}" if f"tactile_diff:{s}" in available else rk
            for s, rk in zip(SINGLE_ARM_PAD_SUFFIXES, raw_cand)
        ]
        return raw_cand, diff_cand
    return [], []


def _decode_policy_actions(raw_actions: np.ndarray, raw_state_dim: int, codec: Any) -> np.ndarray:
    ac = np.asarray(raw_actions, dtype=np.float32)
    if raw_state_dim == 22 and codec.action_dim == 8:
        padded = np.pad(ac, ((0, 0), (0, 14)))
        return np.asarray(codec.sim_state_to_policy_state(padded), dtype=np.float32)
    return ac.copy()


def verify_twin26_dataset(
    h5_path: str | Path,
    *,
    track: str | None = None,
    split_seed: int = 2026,
    val_fraction: float = 0.2,
    min_hw: tuple[int, int] = (MIN_RESOLUTION_PX, MIN_RESOLUTION_PX),
    require_track_modalities: bool = True,
    write_lockfiles: bool = True,
) -> DatasetVersionManifest:
    """Strict per-episode verification gate (`>=224x224`, 30 Hz, modalities, full SHA-256, train-only ActionLayout)."""
    path = Path(h5_path)
    if not path.is_file():
        raise FileNotFoundError(f"Twin26 HDF5 archive not found: {path}")

    img_contract = ImageContract(min_hw=min_hw)
    hasher = hashlib.sha256()

    with h5py.File(path, "r") as hf:
        raw_manifest = hf.attrs.get("manifest")
        if raw_manifest is None and "meta" in hf and "manifest" in hf["meta"].attrs:
            raw_manifest = hf["meta"].attrs["manifest"]
        manifest_doc = json.loads(raw_manifest) if raw_manifest is not None else {}
        hasher.update(json.dumps(manifest_doc, sort_keys=True).encode("utf-8"))

        # SenseTwin collector records (o_{t+1}, a_t) after env.advance() -> default "post_action"
        obs_phase = str(
            manifest_doc.get("observation_phase")
            or manifest_doc.get("sim2real_contract", {}).get("observation_phase")
            or "post_action"
        ).lower().strip()
        if obs_phase not in ("post_action", "pre_action"):
            raise DatasetContractError(f"Invalid observation_phase {obs_phase!r}; expected 'post_action' or 'pre_action'")

        ep_keys = sorted([k for k in hf.keys() if k.startswith("episode_")])
        if not ep_keys:
            raise DatasetContractError(f"Archive {path} contains no 'episode_XXXX' groups")

        task_id = str(
            manifest_doc.get("source", {}).get("task_id")
            or manifest_doc.get("task_id")
            or path.stem.removesuffix("_episodes")
        )
        eff_track = track or infer_track_from_task_id(task_id)
        robot_name = str(manifest_doc.get("robot", {}).get("name", ""))

        ep_indices: list[int] = []
        variant_ids: list[int] = []
        per_ep_raw_actions: dict[int, np.ndarray] = {}
        total_frames = 0
        raw_state_dim: int | None = None
        action_dim: int | None = None
        expected_cam_set: set[str] | None = None

        camera_hw: dict[str, tuple[int, int]] = {}
        tactile_hw: dict[str, tuple[int, int]] = {}
        all_eps_have_pc = True
        all_eps_have_tactile = True
        all_eps_have_audio = True

        # Determine expected codec from first episode
        first_ac = np.asarray(hf[ep_keys[0]]["action"][:], dtype=np.float32)
        first_act_dim = int(first_ac.shape[1]) if first_ac.ndim == 2 else 0
        if not robot_name:
            robot_mode = "aloha_bimanual" if first_act_dim == 14 else "franka_robotiq"
        else:
            robot_mode = (
                "aloha_bimanual"
                if ("aloha" in robot_name or "piper" in robot_name or first_act_dim == 14)
                else "franka_robotiq"
            )
        codec = codec_for_robot_mode(robot_mode)
        expected_pads = len(codec.tactile_pads)

        for key in ep_keys:
            grp = hf[key]
            ep_idx = int(key.split("_")[-1])
            ep_indices.append(ep_idx)
            meta_raw = grp.attrs.get("meta")
            meta_doc = json.loads(meta_raw) if meta_raw is not None else {}
            variant_ids.append(int(meta_doc.get("variant_id", 0)))

            ep_hz = int(round(float(meta_doc.get("control_hz", CANONICAL_CONTROL_HZ))))
            if ep_hz != CANONICAL_CONTROL_HZ:
                raise DatasetContractError(
                    f"{key} control_hz={ep_hz} violates Twin26 {CANONICAL_CONTROL_HZ} Hz contract"
                )

            if "observation.state" not in grp or "action" not in grp:
                raise DatasetContractError(f"{key} missing 'observation.state' or 'action'")
            st = np.asarray(grp["observation.state"][:], dtype=np.float32)
            ac = np.asarray(grp["action"][:], dtype=np.float32)
            min_ep_len = 3 if obs_phase == "post_action" else 2
            if st.ndim != 2 or ac.ndim != 2 or st.shape[0] != ac.shape[0] or st.shape[0] < min_ep_len:
                raise DatasetContractError(
                    f"{key} invalid state/action shapes ({st.shape} vs {ac.shape}); need >= {min_ep_len} steps"
                )
            if not (np.isfinite(st).all() and np.isfinite(ac).all()):
                raise DatasetContractError(f"{key} contains non-finite state or action values")

            if "timestamp" in grp:
                ts = np.asarray(grp["timestamp"][:], dtype=np.float64)
                if ts.shape != (st.shape[0],) or not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0.0):
                    raise DatasetContractError(f"{key}/timestamp must be strictly increasing finite 1D array")
                hasher.update(np.ascontiguousarray(ts).tobytes())

            if raw_state_dim is None:
                raw_state_dim = int(st.shape[1])
                action_dim = int(ac.shape[1])
            elif int(st.shape[1]) != raw_state_dim or int(ac.shape[1]) != action_dim:
                raise DatasetContractError(f"{key} state/action dim mismatch against episode_0000")

            # Verify codec decodes raw state cleanly to policy state_dim (8 or 14)
            decoded_st = codec.sim_state_to_policy_state(st)
            if decoded_st.shape != (st.shape[0], codec.state_dim):
                raise DatasetContractError(f"{key} decoded state shape {decoded_st.shape} != expected {(st.shape[0], codec.state_dim)}")

            total_frames += int(st.shape[0])
            per_ep_raw_actions[ep_idx] = ac
            hasher.update(key.encode("utf-8"))
            hasher.update(np.ascontiguousarray(st).tobytes())
            hasher.update(np.ascontiguousarray(ac).tobytes())

            img_keys = sorted([k for k in grp.keys() if k.startswith("observation.images.")])
            if not img_keys:
                raise DatasetContractError(f"{key} contains no camera views ('observation.images.*')")
            cam_names = {ik.removeprefix("observation.images.") for ik in img_keys}
            if expected_cam_set is None:
                expected_cam_set = cam_names
            elif cam_names != expected_cam_set:
                raise DatasetContractError(f"{key} camera set {sorted(cam_names)} != {sorted(expected_cam_set)}")

            for ik in img_keys:
                view_name = ik.removeprefix("observation.images.")
                ds_img = grp[ik]
                if len(ds_img.shape) != 4 or ds_img.shape[0] != st.shape[0] or ds_img.shape[-1] != 3:
                    raise DatasetContractError(f"{key}/{ik} expected (T, H, W, 3), got {ds_img.shape}")
                h, w = img_contract.validate_hw(ds_img.shape[1], ds_img.shape[2], source=f"{key}/{ik}")
                camera_hw[view_name] = (h, w)
                img_arr = np.asarray(ds_img[:], dtype=np.uint8)
                hasher.update(np.ascontiguousarray(img_arr).tobytes())

            ep_has_pc = False
            ep_has_tac = False
            ep_has_aud = False
            if "observation.sensors" in grp:
                sens = grp["observation.sensors"]
                if "pointcloud_fused:workspace" in sens:
                    pc_arr = np.asarray(sens["pointcloud_fused:workspace"]["values"][:], dtype=np.float32)
                    if pc_arr.ndim == 3 and pc_arr.shape[0] == st.shape[0] and pc_arr.shape[2] >= 3 and np.isfinite(pc_arr).all():
                        ep_has_pc = True
                        hasher.update(np.ascontiguousarray(pc_arr).tobytes())

                # Validate resolution & shape on EVERY tactile dataset present (raw, diff, and canonical) with zero bypass!
                for sk in sorted(sens.keys()):
                    if sk.startswith(("tactile:", "tactile_raw:", "tactile_diff:")):
                        t_arr = np.asarray(sens[sk]["values"][:], dtype=np.uint8)
                        if t_arr.ndim != 4 or t_arr.shape[0] != st.shape[0] or t_arr.shape[-1] != 3:
                            raise DatasetContractError(f"{key}/{sk} invalid tactile shape {t_arr.shape}")
                        th, tw = img_contract.validate_hw(t_arr.shape[1], t_arr.shape[2], source=f"{key}/{sk}")
                        tactile_hw[sk] = (th, tw)
                        hasher.update(np.ascontiguousarray(t_arr).tobytes())

                raw_pad_keys, diff_pad_keys = resolve_physical_tactile_keys(sens, expected_pads=expected_pads)
                if len(raw_pad_keys) == expected_pads and len(diff_pad_keys) == expected_pads:
                    ep_has_tac = True

                if "audio:mic" in sens:
                    aud_arr = np.asarray(sens["audio:mic"]["values"][:], dtype=np.float32)
                    valid_mel_shape = (
                        (aud_arr.ndim == 4 and aud_arr.shape[1:] == (MEL_BINS, MEL_WINDOW_COLS, 1))
                        or (aud_arr.ndim == 3 and aud_arr.shape[1:] == (MEL_BINS, MEL_WINDOW_COLS))
                    )
                    if not valid_mel_shape or aud_arr.shape[0] != st.shape[0] or not np.isfinite(aud_arr).all():
                        raise DatasetContractError(
                            f"{key}/audio:mic must be finite (T, {MEL_BINS}, {MEL_WINDOW_COLS}, 1), got {aud_arr.shape}"
                        )
                    ep_has_aud = True
                    hasher.update(np.ascontiguousarray(aud_arr).tobytes())

            all_eps_have_pc = all_eps_have_pc and ep_has_pc
            all_eps_have_tactile = all_eps_have_tactile and ep_has_tac
            all_eps_have_audio = all_eps_have_audio and ep_has_aud

        assert raw_state_dim is not None and action_dim is not None
        ActionContract(
            action_dim=action_dim,
            chunk_size=CANONICAL_CHUNK_SIZE,
            execute_steps=CANONICAL_EXECUTE_STEPS,
            control_hz=CANONICAL_CONTROL_HZ,
        )

        if require_track_modalities:
            if eff_track in ("geometric", "omni") and not all_eps_have_pc:
                raise DatasetContractError(f"Track {eff_track!r} requires finite 'pointcloud_fused:workspace' in EVERY episode")
            if eff_track in ("tactile", "omni") and not all_eps_have_tactile:
                raise DatasetContractError(
                    f"Track {eff_track!r} requires all {expected_pads} >=224x224 physical tactile pads in EVERY episode"
                )
            if eff_track in ("acoustic", "omni") and not all_eps_have_audio:
                raise DatasetContractError(f"Track {eff_track!r} requires (T, 64, 16, 1) 'audio:mic' in EVERY episode")

        # Split episodes FIRST, then fit ActionLayout STRICTLY on train_episodes' policy-space actions (zero val leakage!)
        train_eps, val_eps = build_decoupled_splits(
            ep_indices,
            variant_ids,
            split_seed=split_seed,
            val_fraction=val_fraction,
            allow_single_episode=False,
        )
        train_policy_actions = np.concatenate(
            [_decode_policy_actions(per_ep_raw_actions[ep_i], raw_state_dim, codec) for ep_i in train_eps],
            axis=0,
        )
        layout = ActionLayout.from_actions(train_policy_actions)
        rt_err = layout.roundtrip_max_error(train_policy_actions)
        if rt_err > 1e-5:
            raise DatasetContractError(
                f"Train ActionLayout normalize->denormalize round-trip max error {rt_err:.3e} exceeds 1e-5 gate"
            )

        ver = DatasetVersionManifest(
            task_id=task_id,
            track=eff_track,
            robot_mode=robot_mode,
            observation_phase=obs_phase,
            num_episodes=len(ep_indices),
            total_frames=total_frames,
            raw_state_dim=raw_state_dim,
            state_dim=codec.state_dim,
            action_dim=action_dim,
            control_hz=CANONICAL_CONTROL_HZ,
            num_tactile_pads=expected_pads,
            camera_resolutions_hw=camera_hw,
            tactile_resolutions_hw=tactile_hw,
            has_pointcloud=all_eps_have_pc,
            has_tactile=all_eps_have_tactile,
            has_audio=all_eps_have_audio,
            dataset_sha256=hasher.hexdigest(),
            roundtrip_max_error=rt_err,
            action_layout=layout.to_dict(),
            split_seed=int(split_seed),
            train_episodes=train_eps,
            val_episodes=val_eps,
        )

    if write_lockfiles:
        ver_path = path.with_suffix(".version.json")
        splits_path = path.parent / f"{path.stem}.splits.json"
        ver_path.write_text(json.dumps(ver.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        splits_path.write_text(
            json.dumps(
                {
                    "dataset_sha256": ver.dataset_sha256,
                    "split_seed": ver.split_seed,
                    "train_episodes": list(ver.train_episodes),
                    "val_episodes": list(ver.val_episodes),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return ver


def reconstruct_causal_mel_columns(episode_mel: np.ndarray, step: int, num_cols: int) -> np.ndarray:
    """Reconstructs a strictly causal ``(64, num_cols)`` spectrogram up to ``step`` without duplicating overlap."""
    mel = episode_mel[..., 0] if episode_mel.ndim == 4 else episode_mel  # (T, 64, 16)
    max_step = min(int(step), mel.shape[0] - 1)
    needed_steps = (int(num_cols) + MEL_STEP_COLS - 1) // MEL_STEP_COLS
    first_step = max(0, max_step - needed_steps + 1)
    slices = [mel[s, :, MEL_STEP_COLS:] for s in range(first_step, max_step + 1)]
    cat = np.concatenate(slices, axis=1) if slices else np.empty((MEL_BINS, 0), dtype=np.float32)
    if cat.shape[1] >= num_cols:
        return cat[:, -num_cols:].astype(np.float32, copy=False)
    out = np.full((MEL_BINS, num_cols), MEL_SILENCE_LOG10, dtype=np.float32)
    if cat.shape[1] > 0:
        out[:, -cat.shape[1] :] = cat
    return out


def reconstruct_causal_2s_ast200(episode_mel: np.ndarray, step: int) -> np.ndarray:
    """Reconstructs a full 2.0-second (`60 * 8 = 480` columns @ 240 cols/s) causal Mel resampled onto AST's 200 columns."""
    mel_480 = reconstruct_causal_mel_columns(episode_mel, step, 480)  # (64, 480) = exact 2.0 s @ 30 Hz
    t_mel = torch.from_numpy(mel_480).unsqueeze(0)  # (1, 64, 480)
    pooled = F.interpolate(t_mel, size=200, mode="linear", align_corners=False).squeeze(0)
    return pooled.numpy().astype(np.float32)


def transform_points_to_egocentric(points_xyzrgb: np.ndarray, state_vec: np.ndarray) -> np.ndarray:
    """Applies a deterministic robot-state-anchored egocentric coordinate centering proxy for iDP3."""
    pts = np.asarray(points_xyzrgb, dtype=np.float32).copy()
    if pts.size == 0:
        return pts
    xyz = pts[:, :3]
    valid = np.linalg.norm(xyz, axis=-1) > 1e-5
    anchor = xyz[valid].mean(axis=0) if np.any(valid) else np.array([0.45, 0.0, 0.25], dtype=np.float32)
    yaw = float(state_vec[0]) if state_vec.size > 0 else 0.0
    c, s = np.cos(-yaw), np.sin(-yaw)
    rel = xyz - anchor[None, :]
    pts[:, 0] = c * rel[:, 0] - s * rel[:, 1]
    pts[:, 1] = s * rel[:, 0] + c * rel[:, 1]
    pts[:, 2] = rel[:, 2]
    return pts


class Twin26WindowDataset(Dataset):
    """Unified causal multimodal PyTorch Dataset serving all Twin26 baselines & EventMemory models (`H=8`)."""

    def __init__(
        self,
        h5_path: str | Path,
        *,
        split: str = "train",
        split_seed: int = 2026,
        val_fraction: float = 0.2,
        chunk_size: int = CANONICAL_CHUNK_SIZE,
        history_steps: int = HISTORY_STEPS_72,
        min_hw: tuple[int, int] = (MIN_RESOLUTION_PX, MIN_RESOLUTION_PX),
        require_track_modalities: bool = False,
        tactile_mode: str = "diff",
    ) -> None:
        super().__init__()
        if split not in ("train", "val", "all"):
            raise ValueError(f"split must be 'train', 'val', or 'all'; got {split!r}")
        self.h5_path = Path(h5_path)
        self.manifest = verify_twin26_dataset(
            self.h5_path,
            split_seed=split_seed,
            val_fraction=val_fraction,
            min_hw=min_hw,
            require_track_modalities=require_track_modalities,
            write_lockfiles=False,
        )
        self.codec = codec_for_robot_mode(self.manifest.robot_mode)
        self.action_layout = ActionLayout.from_dict(self.manifest.action_layout)
        self.observation_phase = self.manifest.observation_phase
        self.chunk_size = int(chunk_size)
        self.history_steps = int(history_steps)
        self.tactile_mode = str(tactile_mode).lower().strip()

        train_set = set(self.manifest.train_episodes)
        if split == "train":
            selected = train_set
        elif split == "val":
            selected = set(self.manifest.val_episodes)
        else:
            selected = train_set | set(self.manifest.val_episodes)

        self.episodes: list[dict[str, Any]] = []
        self.index_map: list[tuple[int, int]] = []
        self._load_episodes(selected, train_set)

    def _load_episodes(self, selected_indices: set[int], train_indices: set[int]) -> None:
        train_states: list[np.ndarray] = []
        expected_pads = len(self.codec.tactile_pads)

        with h5py.File(self.h5_path, "r") as hf:
            for key in sorted([k for k in hf.keys() if k.startswith("episode_")]):
                ep_num = int(key.split("_")[-1])
                raw_st = np.asarray(hf[key]["observation.state"][:], dtype=np.float32)
                st_decoded = np.asarray(self.codec.sim_state_to_policy_state(raw_st), dtype=np.float32)
                if ep_num in train_indices:
                    train_states.append(st_decoded)
                if ep_num not in selected_indices:
                    continue

                grp = hf[key]
                ac = _decode_policy_actions(
                    np.asarray(grp["action"][:], dtype=np.float32),
                    raw_st.shape[-1],
                    self.codec,
                )
                T = st_decoded.shape[0]
                images: dict[str, np.ndarray] = {}
                for ik in sorted([k for k in grp.keys() if k.startswith("observation.images.")]):
                    vname = ik.removeprefix("observation.images.")
                    images[vname] = np.asarray(grp[ik][:], dtype=np.uint8)
                # Drop collector's synthetic combined "wrist" view when real dual wrist views exist
                if "wrist_left" in images and "wrist_right" in images and "wrist" in images:
                    del images["wrist"]

                primary_cam = images.get("scene", next(iter(images.values())))
                img_h, img_w = int(primary_cam.shape[1]), int(primary_cam.shape[2])

                pc = np.zeros((T, 512, 6), dtype=np.float32)
                audio_mel = np.full((T, MEL_BINS, 16, 1), MEL_SILENCE_LOG10, dtype=np.float32)
                tac_pads_raw: list[np.ndarray] = []
                tac_pads_diff: list[np.ndarray] = []

                if "observation.sensors" in grp:
                    sens = grp["observation.sensors"]
                    if "pointcloud_fused:workspace" in sens:
                        pc = np.asarray(sens["pointcloud_fused:workspace"]["values"][:], dtype=np.float32)
                    if "audio:mic" in sens:
                        am = np.asarray(sens["audio:mic"]["values"][:], dtype=np.float32)
                        audio_mel = am[..., None] if am.ndim == 3 else am

                    img_contract = ImageContract()
                    raw_keys, diff_keys = resolve_physical_tactile_keys(sens, expected_pads=expected_pads)
                    for rk, dk in zip(raw_keys, diff_keys):
                        arr_r = np.asarray(sens[rk]["values"][:], dtype=np.uint8)
                        img_contract.validate_hw(arr_r.shape[1], arr_r.shape[2], source=f"{key}/{rk}")
                        tac_pads_raw.append(arr_r)
                        if dk != rk and dk in sens:
                            arr_d = np.asarray(sens[dk]["values"][:], dtype=np.uint8)
                            img_contract.validate_hw(arr_d.shape[1], arr_d.shape[2], source=f"{key}/{dk}")
                            tac_pads_diff.append(arr_d)
                        else:
                            base0 = arr_r[0:1].astype(np.float32)
                            df = np.clip(np.rint((arr_r.astype(np.float32) - base0) * 2.0 + 128.0), 0.0, 255.0).astype(np.uint8)
                            tac_pads_diff.append(df)

                if len(tac_pads_raw) == expected_pads:
                    tactile_raw = np.stack(tac_pads_raw, axis=1)
                    tactile_diff = np.stack(tac_pads_diff, axis=1)
                else:
                    tactile_raw = np.full((T, expected_pads, img_h, img_w, 3), 128, dtype=np.uint8)
                    tactile_diff = np.full((T, expected_pads, img_h, img_w, 3), 128, dtype=np.uint8)

                td_float = (tactile_diff.astype(np.float32) - 128.0) / 128.0
                abs_td = np.abs(td_float)
                tac_event_desc = np.concatenate(
                    [
                        td_float.mean(axis=(2, 3)),
                        abs_td.max(axis=(2, 3)),
                        abs_td.mean(axis=(2, 3, 4), keepdims=False)[..., None],
                        td_float.std(axis=(2, 3, 4), keepdims=False)[..., None],
                    ],
                    axis=-1,
                ).reshape(T, -1).astype(np.float32)

                ep_idx = len(self.episodes)
                self.episodes.append(
                    {
                        "episode_id": ep_num,
                        "state": st_decoded,
                        "action": ac,
                        "images": images,
                        "primary_cam": primary_cam,
                        "pointcloud": pc,
                        "audio_mel": audio_mel,
                        "tactile_raw": tactile_raw,
                        "tactile_diff": tactile_diff,
                        "tac_event_desc": tac_event_desc,
                    }
                )
                # For post_action HDF5 rows (o_{t+1}, a_t), drop t == T-1 which has zero future actions a_{t+1..}!
                usable_T = (T - 1) if self.observation_phase == "post_action" else T
                for t in range(usable_T):
                    self.index_map.append((ep_idx, t))

        stacked_st = np.concatenate(train_states, axis=0)
        self.state_mean = stacked_st.mean(axis=0).astype(np.float32)
        self.state_std = np.clip(stacked_st.std(axis=0), 1e-2, np.inf).astype(np.float32)

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_i, t = self.index_map[idx]
        ep = self.episodes[ep_i]
        st_all: np.ndarray = ep["state"]
        ac_all: np.ndarray = ep["action"]
        T = st_all.shape[0]

        t_prev1 = max(0, t - 1)
        t_prev2 = max(0, t - 2)

        # Post-action alignment: row t holds o_{t+1} (after a_t), so next command to execute is ac_all[t + 1]!
        action_start = (t + 1) if self.observation_phase == "post_action" else t
        actions = np.zeros((self.chunk_size, ac_all.shape[1]), dtype=np.float32)
        is_pad = np.ones((self.chunk_size,), dtype=bool)
        end_t = min(T, action_start + self.chunk_size)
        valid_len = max(0, end_t - action_start)
        if valid_len > 0:
            actions[:valid_len] = ac_all[action_start:end_t]
        if valid_len < self.chunk_size:
            actions[valid_len:] = ac_all[-1]
        is_pad[:valid_len] = False

        # 16-step internal horizon aligned at To=2: index 1 == action_start, active supervision strictly on [1:9]
        actions_h16 = np.zeros((16, ac_all.shape[1]), dtype=np.float32)
        h16_active_mask = np.zeros((16,), dtype=bool)
        for k in range(16):
            src_t = action_start - 1 + k
            clamped_t = min(max(0, src_t), T - 1)
            actions_h16[k] = ac_all[clamped_t]
            if 1 <= k < 1 + self.chunk_size and src_t < T:
                h16_active_mask[k] = True

        cam_tensors: dict[str, torch.Tensor] = {}
        for vname, frames in ep["images"].items():
            cam_tensors[vname] = torch.from_numpy(frames[t]).permute(2, 0, 1).to(torch.float32) / 255.0
        primary = ep["primary_cam"]
        rgb_hist3 = np.concatenate([primary[t_prev2], primary[t_prev1], primary[t]], axis=-1)
        rgb_hist3_t = torch.from_numpy(rgb_hist3).permute(2, 0, 1).to(torch.float32) / 255.0

        # 4-step causal sequence for PlayItByEar LSTM (offsets [-45, -30, -15, 0] @ 30 Hz)
        pibe_steps = [max(0, t - 45), max(0, t - 30), max(0, t - 15), t]
        pibe_rgb_seq = []
        pibe_mel_seq = []
        pibe_st_seq = []
        for ps in pibe_steps:
            ps1, ps2 = max(0, ps - 1), max(0, ps - 2)
            r9 = np.concatenate([primary[ps2], primary[ps1], primary[ps]], axis=-1)
            pibe_rgb_seq.append(torch.from_numpy(r9).permute(2, 0, 1).to(torch.float32) / 255.0)
            pibe_mel_seq.append(torch.from_numpy(reconstruct_causal_mel_columns(ep["audio_mel"], ps, 57)))
            pibe_st_seq.append(torch.from_numpy(st_all[ps]))

        pc_cur = ep["pointcloud"][t]
        pc_prev = ep["pointcloud"][t_prev1]
        pc_hist2 = np.stack([pc_prev, pc_cur], axis=0)
        pc_ego_hist2 = np.stack(
            [
                transform_points_to_egocentric(pc_prev, st_all[t_prev1]),
                transform_points_to_egocentric(pc_cur, st_all[t]),
            ],
            axis=0,
        )

        tac_src = ep["tactile_raw"] if self.tactile_mode == "raw" else ep["tactile_diff"]
        tac_cur = torch.from_numpy(tac_src[t]).permute(0, 3, 1, 2).to(torch.float32) / 255.0
        tac_raw_cur = torch.from_numpy(ep["tactile_raw"][t]).permute(0, 3, 1, 2).to(torch.float32) / 255.0
        t_idx4 = [max(0, t - 3), max(0, t - 2), max(0, t - 1), t]
        tac_hist4 = torch.from_numpy(tac_src[t_idx4]).permute(0, 1, 4, 2, 3).to(torch.float32) / 255.0

        mel_cur = torch.from_numpy(ep["audio_mel"][t, :, :, 0]).unsqueeze(0).to(torch.float32)
        mel_pibe57 = pibe_mel_seq[-1]
        mel_ast200 = torch.from_numpy(reconstruct_causal_2s_ast200(ep["audio_mel"], t))

        H = self.history_steps
        ev_audio = np.full((H, MEL_BINS, 16), MEL_SILENCE_LOG10, dtype=np.float32)
        ev_tac = np.zeros((H, ep["tac_event_desc"].shape[1]), dtype=np.float32)
        ev_valid = np.zeros((H,), dtype=bool)
        ev_age = np.ones((H,), dtype=np.float32)

        start_h = max(0, t - H + 1)
        span = t - start_h + 1
        ev_audio[H - span :] = ep["audio_mel"][start_h : t + 1, :, :, 0]
        ev_tac[H - span :] = ep["tac_event_desc"][start_h : t + 1]
        ev_valid[H - span :] = True
        ev_age[H - span :] = np.arange(span - 1, -1, -1, dtype=np.float32) / max(1.0, float(H - 1))

        t_next = min(T - 1, t + 1)
        next_mel = ep["audio_mel"][t_next, :, 8:, 0].mean(axis=-1)
        cur_mel_half = ep["audio_mel"][t, :, 8:, 0].mean(axis=-1)
        mel_jump = float(np.maximum(0.0, next_mel - cur_mel_half).mean())
        next_tac_desc = ep["tac_event_desc"][t_next]
        tac_jump = float(np.abs(next_tac_desc - ep["tac_event_desc"][t]).mean())
        onset_label = 1.0 if (mel_jump > 0.25 or tac_jump > 0.03) else 0.0

        return {
            "state": torch.from_numpy(st_all[t]),
            "state_hist2": torch.from_numpy(np.stack([st_all[t_prev1], st_all[t]], axis=0)),
            "images": cam_tensors,
            "primary_rgb": cam_tensors.get("scene", next(iter(cam_tensors.values()))),
            "rgb_hist3": rgb_hist3_t,
            "pibe_rgb_seq4": torch.stack(pibe_rgb_seq, dim=0),
            "pibe_mel_seq4": torch.stack(pibe_mel_seq, dim=0),
            "pibe_state_seq4": torch.stack(pibe_st_seq, dim=0),
            "pointcloud": torch.from_numpy(pc_cur),
            "pointcloud_hist2": torch.from_numpy(pc_hist2),
            "pointcloud_ego_hist2": torch.from_numpy(pc_ego_hist2),
            "tactile": tac_cur,
            "tactile_raw": tac_raw_cur,
            "tactile_hist4": tac_hist4,
            "audio_mel": mel_cur,
            "audio_mel_pibe57": mel_pibe57,
            "audio_mel_ast200": mel_ast200,
            "event_audio_seq": torch.from_numpy(ev_audio),
            "event_tactile_seq": torch.from_numpy(ev_tac),
            "event_valid_mask": torch.from_numpy(ev_valid),
            "event_rel_age": torch.from_numpy(ev_age),
            "actions": torch.from_numpy(actions),
            "is_pad": torch.from_numpy(is_pad),
            "actions_h16": torch.from_numpy(actions_h16),
            "h16_active_mask": torch.from_numpy(h16_active_mask),
            "aux_next_mel": torch.from_numpy(next_mel.astype(np.float32)),
            "aux_next_tac": torch.from_numpy(next_tac_desc.astype(np.float32)),
            "aux_onset": torch.tensor([onset_label], dtype=torch.float32),
        }
