"""Combine multiple cached FP16 16x16 DINOv3 spatial datasets with fast startup and uniform sampling."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from policy.charger_action_heads import (
    aligned_targets,
    chunk_start,
    grip_history_length,
    gripper_context,
    tracking_state,
)
from policy.charger_data import device_batch, spatial_host_batch
from policy.charger_features import check_file, load_spatial_cache

ROOT = Path(__file__).resolve().parents[1]


class MultiSpatialFeatureStore:
    """Memory-map FP16 spatial caches across multiple audited datasets without rehashing 85 GB on init."""

    def __init__(self, cache_specs):
        self.arrays = []
        self.file_paths = []
        shape = None
        for cache_root, metadata in cache_specs:
            item_shape = (len(metadata["cameras"]), *metadata["feature_shape"])
            if shape is None:
                shape = item_shape
            elif shape != item_shape:
                raise ValueError(f"Incompatible spatial feature shapes: {shape} vs {item_shape}")
            for row in metadata["episodes"]:
                self.file_paths.append(cache_root / row["feature_file"])
                self.arrays.append(check_file(cache_root, row, shape, verify_hash=False))
        self.ends = np.cumsum([len(a) for a in self.arrays])
        self.starts = np.r_[0, self.ends[:-1]]
        self.shape = (int(self.ends[-1]), *shape)
        self.dtype = np.dtype("float16")

    def evict_page_cache(self):
        if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
            return
        for path in self.file_paths:
            with path.open("rb") as stream:
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def combined_spatial_batches(data, indices, device):
    iterator = iter(indices)
    pinned = str(device).startswith("cuda")
    step_count = 0
    with ThreadPoolExecutor(max_workers=1) as worker:
        rows = next(iterator, None)
        pending = None if rows is None else worker.submit(data.host_batch, rows, pinned=pinned)
        while pending is not None:
            host = pending.result()
            step_count += 1
            if step_count % 2000 == 0:
                data.features.evict_page_cache()
            rows = next(iterator, None)
            pending = None if rows is None else worker.submit(data.host_batch, rows, pinned=pinned)
            yield device_batch(host, device)


class CombinedSpatialExpertBatches:
    """Merge diverse-100 (hover-filtered) + funnel-60 cached 16x16 spatial grids for DP / ODE / FM."""

    def __init__(self, config, method):
        self.method = method
        self.history = int(config["history_frames"])
        self.chunk = int(config["execute_steps"])
        self.horizon = int(config.get("horizon", self.history + self.chunk))
        if method == "dp":
            self.pred_steps = self.horizon - self.history + 1
            if self.pred_steps < self.chunk:
                raise ValueError("DP horizon must cover at least history_frames - 1 + execute_steps")
        else:
            self.pred_steps = self.chunk

        state_dim = int(config.get("state_dim", 23))
        grip_history = grip_history_length(config)
        self.expert_prefix = bool(config.get("expert_prefix", False))
        if self.expert_prefix and not config.get("action_mask"):
            raise ValueError("Expert prefixes require action_mask=True")
        self.start_lag = config.get("max_joint_lag") if config.get("align_ode_start") else None

        specs = config.get("combined_spatial_caches")
        if not specs:
            raise ValueError("CombinedSpatialExpertBatches requires combined_spatial_caches")

        cache_entries = []
        audits = []
        encoder_sha = None
        vision_prep = None
        total_frames = 0
        total_episodes = 0

        for spec in specs:
            sub_cfg = dict(
                config,
                dataset_root=spec["dataset_root"],
                feature_cache=spec["feature_cache"],
            )
            cache_root, meta = load_spatial_cache(sub_cfg, ROOT)
            if encoder_sha is None:
                encoder_sha = meta["encoder_sha256"]
                vision_prep = {k: meta[k] for k in ("input_size", "image_mean", "image_std")}
            elif meta["encoder_sha256"] != encoder_sha:
                raise ValueError("Combined spatial caches use different frozen encoders")
            base = ROOT / spec["dataset_root"]
            audit = json.loads((base / "audit.json").read_text())
            if len(meta["episodes"]) != len(audit["episodes"]):
                raise ValueError(f"Spatial cache episode count mismatch in {base}")
            cache_entries.append((cache_root, meta))
            audits.append((base, spec, audit, meta))
            total_frames += int(audit["total_frames"])
            total_episodes += len(audit["episodes"])

        self.encoder_sha256 = encoder_sha
        self.vision_preprocessing = vision_prep
        self.features = MultiSpatialFeatureStore(cache_entries)
        assert self.features.shape[0] == total_frames

        self.measured = torch.empty(total_frames, 7) if self.start_lag is not None else None
        self.states = torch.empty(total_frames, state_dim)
        self.supervised = torch.empty(total_frames, dtype=torch.bool) if config.get("action_mask") else None
        self.commands = torch.empty(total_frames, 8)
        self.initial = torch.empty(total_episodes, 7)

        starts, times, episodes, ds_ids = [], [], [], []
        offset = 0
        global_ep = 0
        hover_removed_total = 0

        for ds_idx, (base, spec, audit, meta) in enumerate(audits):
            mask_field = spec.get("action_mask_field", "supervised_action")
            external = mask_field in ("supervised_action_v2", "supervised_action_funnel")
            mask_path = base / "dataset" / (mask_field + ".npz") if external else None
            with ExitStack() as stack:
                source = stack.enter_context(h5py.File(base / "dataset/franka_panda.h5", "r"))
                sidecar = None
                if self.supervised is not None and external:
                    sidecar = stack.enter_context(np.load(mask_path, allow_pickle=False))
                    expected_seeds = [row["seed"] for row in audit["episodes"]]
                    audit_sha = hashlib.sha256((base / "audit.json").read_bytes()).hexdigest()
                    if sidecar["audit_sha256"].item() != audit_sha or sidecar["seeds"].tolist() != expected_seeds:
                        raise ValueError(f"Action mask sidecar mismatch in {base}")

                for local_idx, episode in enumerate(audit["episodes"]):
                    group_name = f"episode_{local_idx:04d}"
                    raw = source[group_name]
                    assert json.loads(raw.attrs["meta"])["seed"] == episode["seed"]
                    count = int(episode["frames"])
                    cached_row = meta["episodes"][local_idx]
                    if (cached_row["name"], cached_row["seed"], cached_row["length"]) != (group_name, episode["seed"], count):
                        raise ValueError("Spatial cache episode ordering mismatch")
                    full_state = raw["observation.state"][:]
                    state = torch.from_numpy(full_state[:, 9:25])
                    joints = torch.from_numpy(full_state[:, :7])
                    if self.measured is not None:
                        self.measured[offset:offset + count] = joints
                    if state_dim in (23, 25):
                        prior = torch.cat((joints[:1], torch.from_numpy(raw["action"][:-1, :7])))
                        state = tracking_state(state, joints, prior)
                    if grip_history:
                        grip = torch.from_numpy(raw["action"][:, 7])
                        past = torch.cat((grip.new_ones(grip_history), grip[:-1]))
                        state = torch.cat((state, gripper_context(past.unfold(0, grip_history, 1))), dim=-1)
                    self.states[offset:offset + count] = state
                    self.commands[offset:offset + count] = torch.from_numpy(raw["action"][:])
                    self.initial[global_ep] = joints[0]

                    length = count - self.pred_steps + 1
                    if length <= 0:
                        raise ValueError("Expert trajectory shorter than prediction window")
                    sample_times = np.arange(length)
                    if self.supervised is not None:
                        mask = (
                            np.asarray(raw[mask_field]).copy()
                            if sidecar is None
                            else np.asarray(sidecar[group_name]).copy()
                        )
                        if spec.get("filter_flat_hover", False):
                            plug_xyz_mm = full_state[:, 25:28] * 1000.0
                            goal_xyz_mm = plug_xyz_mm[-1]
                            xy_mm = np.linalg.norm(plug_xyz_mm[:, :2] - goal_xyz_mm[:2], axis=1)
                            dz_mm = plug_xyz_mm[:, 2] - goal_xyz_mm[2]
                            dstep_z = np.abs(np.diff(plug_xyz_mm[:, 2], prepend=plug_xyz_mm[0, 2]))
                            flat_hover = mask & (xy_mm < 25.0) & (dz_mm >= 24.0) & (dz_mm <= 35.0) & (dstep_z < 0.05)
                            hover_removed_total += int(flat_hover.sum())
                            mask[flat_hover] = False
                        self.supervised[offset:offset + count] = torch.from_numpy(mask)
                        windows = np.lib.stride_tricks.sliding_window_view(mask, self.pred_steps)
                        sample_times = np.flatnonzero(windows[:, 0] if self.expert_prefix else windows.any(axis=1))

                    starts.extend([offset] * len(sample_times))
                    times.extend(sample_times.tolist())
                    episodes.extend([global_ep] * len(sample_times))
                    ds_ids.extend([ds_idx] * len(sample_times))
                    offset += count
                    global_ep += 1
            h5_file = base / "dataset/franka_panda.h5"
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                with h5_file.open("rb") as stream:
                    os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

        assert offset == total_frames and global_ep == total_episodes
        self.starts = torch.tensor(starts, dtype=torch.long)
        self.times = torch.tensor(times, dtype=torch.long)
        self.episodes = torch.tensor(episodes, dtype=torch.long)
        self.hover_removed_total = hover_removed_total

        # Uniform across trajectory phases (never starving pickup!), 1:1 balanced across datasets
        ds_arr = np.asarray(ds_ids, dtype=np.int64)
        weights = np.ones(len(ds_arr), dtype=np.float64)
        for d in range(len(audits)):
            sel = ds_arr == d
            cnt = sel.sum()
            if cnt > 0:
                weights[sel] /= float(cnt)
        weights /= weights.sum()
        self.sample_weights = torch.from_numpy(weights)

    def sample_epoch_batches(self, updates_per_epoch: int, batch_size: int, seed: int, epoch: int):
        gen = torch.Generator().manual_seed(int(seed) + int(epoch) * 10007)
        total = int(updates_per_epoch) * int(batch_size)
        chosen = torch.multinomial(self.sample_weights, total, replacement=True, generator=gen)
        return chosen.split(int(batch_size))

    def host_batch(self, indices, *, pinned=False):
        indices = torch.as_tensor(indices, dtype=torch.long)
        t = self.times[indices]
        starts = self.starts[indices]
        obs_rows = starts[:, None] + (t[:, None] + torch.arange(1 - self.history, 1)).clamp_min(0)
        if self.method == "ode":
            command_rows = starts[:, None] + (t[:, None] + torch.arange(-1, self.chunk)).clamp_min(0)
            commands = self.commands[command_rows]
            reset = t == 0
            commands[reset, 0, 7] = 1
            absolute = self.initial[self.episodes[indices]].masked_fill(~reset[:, None], float("nan"))
            action = aligned_targets(self.method, self.history, commands, absolute, self.chunk)
        elif self.method == "dp":
            # horizon = (history - 1) + pred_steps; index (history - 1) is action[t]!
            offsets = torch.arange(1 - self.history, self.pred_steps)
            command_rows = starts[:, None] + (t[:, None] + offsets).clamp_min(0)
            action = self.commands[command_rows].clone()
            reset = (t[:, None] + offsets[None, :]) < 0
            if bool(reset.any()):
                init_arm = self.initial[self.episodes[indices]][:, None, :].expand(-1, self.horizon, -1)
                action[..., :7] = torch.where(reset.unsqueeze(-1), init_arm, action[..., :7])
                action[..., 7] = torch.where(reset, torch.ones_like(action[..., 7]), action[..., 7])
        else:
            command_rows = starts[:, None] + (t[:, None] + torch.arange(1 - self.history, self.chunk)).clamp_min(0)
            action = self.commands[command_rows]

        if self.start_lag is not None and self.method == "ode":
            start = action[:, self.history - 1, :7]
            start.copy_(chunk_start(self.measured[starts + t], start, self.start_lag))

        features = spatial_host_batch(self.features, obs_rows, pinned)
        batch = {"obs": {"features": features, "agent_pos": self.states[obs_rows]}, "action": action}
        if self.supervised is not None:
            if self.method == "dp":
                fut_rows = starts[:, None] + t[:, None] + torch.arange(self.pred_steps)
                fut_mask = self.supervised[fut_rows]
                if self.expert_prefix:
                    fut_mask = fut_mask.long().cumprod(dim=1).bool()
                if self.history > 1:
                    past_offsets = torch.arange(1 - self.history, 0)
                    past_rows = starts[:, None] + (t[:, None] + past_offsets).clamp_min(0)
                    past_mask = self.supervised[past_rows] & fut_mask[:, :1]
                    mask = torch.cat((past_mask, fut_mask), dim=1)
                else:
                    mask = fut_mask
            else:
                rows = starts[:, None] + t[:, None] + torch.arange(self.chunk)
                mask = self.supervised[rows]
                if self.expert_prefix:
                    mask = mask.long().cumprod(dim=1).bool()
            batch["action_mask"] = mask
        return batch

    def close(self):
        self.features.evict_page_cache()
