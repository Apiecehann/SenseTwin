"""Build aligned sensor windows for Twin26 training from verified demonstrations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from sensetwin.envs.sim2real_bench.catalog import (
    infer_track_from_task_id as infer_track_from_task_id,
)
from sensetwin.envs.sim2real_bench.collector_audio_mel import (
    MEL_BINS,
    MEL_SILENCE_LOG10,
    MEL_STEP_COLS,
)
from sensetwin.learning.twin26.contracts import (
    CANONICAL_CHUNK_SIZE,
    MIN_RESOLUTION_PX,
    ActionLayout,
    ImageContract,
    codec_for_robot_mode,
)
from sensetwin.learning.twin26.data_manifest import (
    CANONICAL_QUAD_PAD_SUFFIXES as CANONICAL_QUAD_PAD_SUFFIXES,
    HISTORY_STEPS_72 as HISTORY_STEPS_72,
    REAL_QUAD_PAD_SUFFIXES as REAL_QUAD_PAD_SUFFIXES,
    SINGLE_ARM_PAD_SUFFIXES as SINGLE_ARM_PAD_SUFFIXES,
    DatasetVersionManifest as DatasetVersionManifest,
    _decode_policy_actions,
    build_decoupled_splits as build_decoupled_splits,
    resolve_physical_tactile_keys as resolve_physical_tactile_keys,
    verify_twin26_dataset as verify_twin26_dataset,
)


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
        val_fraction: float = 0.0,
        chunk_size: int = CANONICAL_CHUNK_SIZE,
        history_steps: int = HISTORY_STEPS_72,
        min_hw: tuple[int, int] = (MIN_RESOLUTION_PX, MIN_RESOLUTION_PX),
        require_track_modalities: bool = False,
        tactile_mode: str = "diff",
        inspect_pilot: bool = False,
    ) -> None:
        super().__init__()
        if split not in ("train", "all"):
            raise ValueError(f"split must be 'train' or 'all' (independent tests use separate data); got {split!r}")
        self.h5_path = Path(h5_path)
        self.manifest = verify_twin26_dataset(
            self.h5_path,
            split_seed=split_seed,
            val_fraction=val_fraction,
            min_hw=min_hw,
            require_track_modalities=require_track_modalities,
            write_lockfiles=False,
            inspect_pilot=inspect_pilot,
        )
        self.geometry_only = (
            self.manifest.track == "geometric"
            and self.manifest.has_pointcloud
            and not (self.manifest.has_tactile or self.manifest.has_audio)
        )
        self.codec = codec_for_robot_mode(self.manifest.robot_mode)
        self.action_layout = ActionLayout.from_dict(self.manifest.action_layout)
        self.observation_phase = self.manifest.observation_phase
        self.chunk_size = int(chunk_size)
        self.history_steps = int(history_steps)
        self.tactile_mode = str(tactile_mode).lower().strip()

        self.episodes: list[dict[str, Any]] = []
        self.index_map: list[tuple[int, int]] = []
        self._load_episodes()

    def _load_episodes(self) -> None:
        train_states: list[np.ndarray] = []
        expected_pads = len(self.codec.tactile_pads)

        with h5py.File(self.h5_path, "r") as hf:
            for key in sorted([k for k in hf.keys() if k.startswith("episode_")]):
                ep_num = int(key.split("_")[-1])
                raw_st = np.asarray(hf[key]["observation.state"][:], dtype=np.float32)
                st_decoded = np.asarray(self.codec.sim_state_to_policy_state(raw_st), dtype=np.float32)
                train_states.append(st_decoded)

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

                ep_idx = len(self.episodes)
                episode = dict(
                    episode_id=ep_num, state=st_decoded, action=ac,
                    images=images, primary_cam=primary_cam,
                )
                self.episodes.append(episode)
                # For post_action HDF5 rows (o_{t+1}, a_t), drop t == T-1 which has zero future actions a_{t+1..}!
                usable_T = (T - 1) if self.observation_phase == "post_action" else T
                for t in range(usable_T):
                    self.index_map.append((ep_idx, t))

                if self.geometry_only:
                    episode["pointcloud"] = np.asarray(
                        grp["observation.sensors/pointcloud_fused:workspace/values"][:], dtype=np.float32
                    )
                    continue

                pc = np.zeros((T, 512, 6), dtype=np.float32)
                audio_mel = np.full((T, MEL_BINS, 16, 1), MEL_SILENCE_LOG10, dtype=np.float32)
                tac_pads_raw: list[np.ndarray] = []
                tac_pads_diff: list[np.ndarray] = []
                jaw_force_6d: np.ndarray | None = None
                contact_aux: np.ndarray | None = None

                if "observation.sensors" in grp:
                    sens = grp["observation.sensors"]
                    if "pointcloud_fused:workspace" in sens:
                        pc = np.asarray(sens["pointcloud_fused:workspace"]["values"][:], dtype=np.float32)
                    if "audio:mic" in sens:
                        am = np.asarray(sens["audio:mic"]["values"][:], dtype=np.float32)
                        audio_mel = am[..., None] if am.ndim == 3 else am
                    if "force:jaw_6d" in sens:
                        jf = np.asarray(sens["force:jaw_6d"]["values"][:], dtype=np.float32)
                        if jf.shape == (T, 6) and np.isfinite(jf).all():
                            jaw_force_6d = jf
                    if "diagnostics:contact_aux" in sens:
                        ca = np.asarray(sens["diagnostics:contact_aux"]["values"][:], dtype=np.float32)
                        if ca.ndim == 2 and ca.shape[0] == T and ca.shape[1] >= 4 and np.isfinite(ca).all():
                            contact_aux = ca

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

                episode["pointcloud"] = pc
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

                if jaw_force_6d is None:
                    # Fallback 6D pad force proxy from signed optical elastomer deformation when force:jaw_6d is absent
                    pad_means = td_float.mean(axis=(2, 3))  # (T, P, 3)
                    left_proxy = pad_means[:, 0, :] * 5.0
                    right_proxy = pad_means[:, min(1, pad_means.shape[1] - 1), :] * 5.0
                    jaw_force_6d = np.concatenate([left_proxy, right_proxy], axis=-1).astype(np.float32)

                episode.update(
                    audio_mel=audio_mel,
                    tactile_raw=tactile_raw,
                    tactile_diff=tactile_diff,
                    tac_event_desc=tac_event_desc,
                    jaw_force_6d=jaw_force_6d,
                    contact_aux=contact_aux,
                )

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

        geom_delta = (actions[min(3, self.chunk_size - 1)] - st_all[t]) / self.state_std
        sample = {
            "state": torch.from_numpy(st_all[t]),
            "state_hist2": torch.from_numpy(np.stack([st_all[t_prev1], st_all[t]], axis=0)),
            "images": cam_tensors,
            "primary_rgb": cam_tensors.get("scene", next(iter(cam_tensors.values()))),
            "rgb_hist3": rgb_hist3_t,
            "pointcloud": torch.from_numpy(pc_cur),
            "pointcloud_hist2": torch.from_numpy(pc_hist2),
            "pointcloud_ego_hist2": torch.from_numpy(pc_ego_hist2),
            "actions": torch.from_numpy(actions),
            "is_pad": torch.from_numpy(is_pad),
            "actions_h16": torch.from_numpy(actions_h16),
            "h16_active_mask": torch.from_numpy(h16_active_mask),
            "aux_geom_delta": torch.from_numpy(geom_delta.astype(np.float32)),
        }
        if self.geometry_only:
            return sample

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
        mel_energy_above_floor = float(np.maximum(0.0, cur_mel_half - MEL_SILENCE_LOG10).mean())
        next_tac_desc = ep["tac_event_desc"][t_next]
        cur_tac_desc = ep["tac_event_desc"][t]
        tac_jump = float(np.abs(next_tac_desc - cur_tac_desc).mean())
        tac_mag = float(np.abs(cur_tac_desc).mean())
        onset_label = 1.0 if (mel_jump > 0.25 or tac_jump > 0.03) else 0.0

        jf_cur = ep["jaw_force_6d"][t]
        force_norm_n = float(np.linalg.norm(jf_cur))
        c_aux = ep["contact_aux"]
        if c_aux is not None:
            peak_pad_n = float(c_aux[t, 0])
            peak_pair_n = float(c_aux[t, 1])
            tac_active = (force_norm_n > 0.25) or (peak_pad_n > 0.25) or (peak_pair_n > 0.35) or (tac_mag > 0.025)
        else:
            tac_active = (force_norm_n > 0.25) or (tac_mag > 0.025) or (tac_jump > 0.02)
        aud_active = (mel_energy_above_floor > 0.15) or (mel_jump > 0.20)
        return {
            **sample,
            "pibe_rgb_seq4": torch.stack(pibe_rgb_seq, dim=0),
            "pibe_mel_seq4": torch.stack(pibe_mel_seq, dim=0),
            "pibe_state_seq4": torch.stack(pibe_st_seq, dim=0),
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
            "aux_next_mel": torch.from_numpy(next_mel.astype(np.float32)),
            "aux_next_tac": torch.from_numpy(next_tac_desc.astype(np.float32)),
            "aux_onset": torch.tensor([onset_label], dtype=torch.float32),
            "aux_jaw_force_6d": torch.from_numpy((jf_cur / 10.0).astype(np.float32)),
            "aux_gate_tac": torch.tensor([1.0 if tac_active else 0.0], dtype=torch.float32),
            "aux_gate_aud": torch.tensor([1.0 if aud_active else 0.0], dtype=torch.float32),
        }
