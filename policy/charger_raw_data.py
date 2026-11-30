"""Stream combined raw RGB ChargerSocket demonstrations directly from audited HDF5 files."""
from concurrent.futures import ThreadPoolExecutor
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

ROOT = Path(__file__).resolve().parents[1]


def evict_file_cache(path: Path):
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    with Path(path).open("rb") as stream:
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def raw_device_batch(batch, device):
    obs = {name: value.to(device, non_blocking=True).float() for name, value in batch["obs"].items()}
    result = {"obs": obs, "action": batch["action"].to(device, non_blocking=True)}
    if "action_mask" in batch:
        result["action_mask"] = batch["action_mask"].to(device, non_blocking=True)
    return result


def raw_training_batches(data, indices, device):
    iterator = iter(indices)
    pinned = str(device).startswith("cuda")
    step_count = 0
    with ThreadPoolExecutor(max_workers=1) as worker:
        rows = next(iterator, None)
        pending = None if rows is None else worker.submit(data.host_batch, rows, pinned=pinned)
        while pending is not None:
            host = pending.result()
            step_count += 1
            if step_count % 500 == 0:
                data.evict_page_cache()
            rows = next(iterator, None)
            pending = None if rows is None else worker.submit(data.host_batch, rows, pinned=pinned)
            yield raw_device_batch(host, device)


class RawCombinedExpertBatches:
    """Combine diverse-100 (hover-filtered) + funnel-60 raw RGB HDF5 datasets without disk caches."""

    def __init__(self, config, method):
        self.config = config
        self.method = method
        self.history = int(config["history_frames"])
        self.chunk = int(config["execute_steps"])
        self.cameras = list(config["cameras"])
        self.raw_h, self.raw_w = map(int, config.get("raw_image_size", (240, 320)))
        self.expert_prefix = bool(config.get("expert_prefix", False))
        if self.expert_prefix and (not config.get("action_mask") or method != "ode"):
            raise ValueError("Expert prefixes require masked ODE training")
        state_dim = int(config.get("state_dim", 23))
        grip_history = grip_history_length(config)
        self.start_lag = config.get("max_joint_lag") if config.get("align_ode_start") else None

        specs = config.get("combined_datasets")
        if not specs:
            specs = [
                dict(
                    dataset_root=config["dataset_root"],
                    action_mask_field=config.get("action_mask_field", "supervised_action_v2"),
                    filter_flat_hover=bool(config.get("filter_flat_hover", False)),
                )
            ]

        self.hdf_files = []
        self.hdf_paths = []
        self.episode_sources = []  # list of (hdf_index, group_name)
        self.encoder_sha256 = "unfrozen-dinov3-hybrid-v2"
        self.vision_preprocessing = dict(
            crop_size=list(config.get("crop_size", (224, 304))),
            raw_image_size=[self.raw_h, self.raw_w],
        )

        total_frames = 0
        audits = []
        for spec in specs:
            base = ROOT / spec["dataset_root"]
            audit = json.loads((base / "audit.json").read_text())
            audits.append((base, spec, audit))
            total_frames += int(audit["total_frames"])

        self.measured = torch.empty(total_frames, 7) if self.start_lag is not None else None
        self.states = torch.empty(total_frames, state_dim)
        self.supervised = torch.empty(total_frames, dtype=torch.bool) if config.get("action_mask") else None
        self.commands = torch.empty(total_frames, 8)
        total_episodes = sum(len(a[2]["episodes"]) for a in audits)
        self.initial = torch.empty(total_episodes, 7)

        starts, times, episodes, ds_ids, near_flags = [], [], [], [], []
        offset = 0
        global_ep = 0
        hover_removed_total = 0

        for ds_idx, (base, spec, audit) in enumerate(audits):
            h5_path = base / "dataset/franka_panda.h5"
            self.hdf_paths.append(h5_path)
            h5_handle = h5py.File(h5_path, "r")
            self.hdf_files.append(h5_handle)

            mask_field = spec.get("action_mask_field", "supervised_action")
            external = mask_field in ("supervised_action_v2", "supervised_action_funnel")
            sidecar = None
            if self.supervised is not None and external:
                mask_path = base / "dataset" / (mask_field + ".npz")
                sidecar = np.load(mask_path, allow_pickle=False)
                expected_seeds = [row["seed"] for row in audit["episodes"]]
                audit_sha = hashlib.sha256((base / "audit.json").read_bytes()).hexdigest()
                if sidecar["audit_sha256"].item() != audit_sha or sidecar["seeds"].tolist() != expected_seeds:
                    raise ValueError(f"Action mask sidecar mismatch in {base}")

            try:
                for local_idx, episode in enumerate(audit["episodes"]):
                    group_name = f"episode_{local_idx:04d}"
                    raw = h5_handle[group_name]
                    assert json.loads(raw.attrs["meta"])["seed"] == episode["seed"]
                    count = int(episode["frames"])
                    assert len(raw["action"]) == count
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
                    self.episode_sources.append((ds_idx, group_name))

                    # Offline privileged plug XYZ (columns 25:28 in meters) ONLY for hover filter & window weighting
                    plug_xyz_mm = full_state[:, 25:28] * 1000.0
                    goal_xyz_mm = plug_xyz_mm[-1]
                    xy_mm = np.linalg.norm(plug_xyz_mm[:, :2] - goal_xyz_mm[:2], axis=1)
                    dz_mm = plug_xyz_mm[:, 2] - goal_xyz_mm[2]
                    dstep_z = np.abs(np.diff(plug_xyz_mm[:, 2], prepend=plug_xyz_mm[0, 2]))

                    length = count - self.chunk + 1
                    if length <= 0:
                        raise ValueError("Expert trajectory shorter than action chunk")
                    sample_times = np.arange(length)
                    if self.supervised is not None:
                        mask = (
                            np.asarray(raw[mask_field]).copy()
                            if sidecar is None
                            else np.asarray(sidecar[group_name]).copy()
                        )
                        if spec.get("filter_flat_hover", False):
                            flat_hover = mask & (xy_mm < 25.0) & (dz_mm >= 24.0) & (dz_mm <= 35.0) & (dstep_z < 0.05)
                            hover_removed_total += int(flat_hover.sum())
                            mask[flat_hover] = False
                        self.supervised[offset:offset + count] = torch.from_numpy(mask)
                        windows = np.lib.stride_tricks.sliding_window_view(mask, self.chunk)
                        sample_times = np.flatnonzero(windows[:, 0] if self.expert_prefix else windows.any(axis=1))

                    near_socket = (xy_mm[sample_times] < 65.0) & (dz_mm[sample_times] < 55.0)
                    starts.extend([offset] * len(sample_times))
                    times.extend(sample_times.tolist())
                    episodes.extend([global_ep] * len(sample_times))
                    ds_ids.extend([ds_idx] * len(sample_times))
                    near_flags.extend(near_socket.tolist())

                    offset += count
                    global_ep += 1
            finally:
                if sidecar is not None:
                    sidecar.close()

        assert offset == total_frames and global_ep == total_episodes
        self.starts = torch.tensor(starts, dtype=torch.long)
        self.times = torch.tensor(times, dtype=torch.long)
        self.episodes = torch.tensor(episodes, dtype=torch.long)
        self.hover_removed_total = hover_removed_total

        near_boost = float(config.get("near_socket_weight", 2.5))
        ds_arr = np.asarray(ds_ids, dtype=np.int64)
        near_arr = np.asarray(near_flags, dtype=bool)
        weights = np.where(near_arr, near_boost, 1.0).astype(np.float64)
        for d in range(len(audits)):
            sel = ds_arr == d
            s = weights[sel].sum()
            if s > 0:
                weights[sel] /= s
        weights /= weights.sum()
        self.sample_weights = torch.from_numpy(weights)

    def sample_epoch_batches(self, updates_per_epoch: int, batch_size: int, seed: int, epoch: int):
        gen = torch.Generator().manual_seed(int(seed) + int(epoch) * 10007)
        total = int(updates_per_epoch) * int(batch_size)
        chosen = torch.multinomial(self.sample_weights, total, replacement=True, generator=gen)
        return chosen.split(int(batch_size))

    def _read_rgb_window(self, ep_idx: int, t: int, out_buf: np.ndarray):
        ds_idx, group_name = self.episode_sources[ep_idx]
        grp = self.hdf_files[ds_idx][group_name]
        t0 = max(0, t - self.history + 1)
        pad = (self.history - 1) - (t - t0)
        for c_idx, cam in enumerate(self.cameras):
            arr = grp[f"observation.images.{cam}"][t0:t + 1]
            if pad > 0:
                out_buf[:pad, c_idx] = arr[0]
                out_buf[pad:, c_idx] = arr
            else:
                out_buf[:, c_idx] = arr

    def host_batch(self, indices, *, pinned=False):
        indices = torch.as_tensor(indices, dtype=torch.long)
        bsz = len(indices)
        t = self.times[indices]
        starts = self.starts[indices]
        ep_ids = self.episodes[indices]
        obs_rows = starts[:, None] + (t[:, None] + torch.arange(1 - self.history, 1)).clamp_min(0)
        if self.method == "ode":
            command_rows = starts[:, None] + (t[:, None] + torch.arange(-1, self.chunk)).clamp_min(0)
            commands = self.commands[command_rows]
            reset = t == 0
            commands[reset, 0, 7] = 1
            absolute = self.initial[ep_ids].masked_fill(~reset[:, None], float("nan"))
        else:
            command_rows = starts[:, None] + (t[:, None] + torch.arange(1 - self.history, self.chunk)).clamp_min(0)
            commands = self.commands[command_rows]
            absolute = None
        action = aligned_targets(self.method, self.history, commands, absolute, self.chunk)
        if self.start_lag is not None:
            start = action[:, self.history - 1, :7]
            start.copy_(chunk_start(self.measured[starts + t], start, self.start_lag))

        rgb_tensor = torch.empty(
            (bsz, self.history, len(self.cameras), self.raw_h, self.raw_w, 3),
            dtype=torch.uint8,
            pin_memory=pinned,
        )
        rgb_np = rgb_tensor.numpy()
        ep_list = ep_ids.tolist()
        t_list = t.tolist()
        for row_i in range(bsz):
            self._read_rgb_window(ep_list[row_i], t_list[row_i], rgb_np[row_i])

        batch = {"obs": {"rgb": rgb_tensor, "agent_pos": self.states[obs_rows]}, "action": action}
        if self.supervised is not None:
            rows = starts[:, None] + t[:, None] + torch.arange(self.chunk)
            mask = self.supervised[rows]
            if self.expert_prefix:
                mask = mask.long().cumprod(dim=1).bool()
            batch["action_mask"] = mask
        return batch

    def evict_page_cache(self):
        for h5_handle in self.hdf_files:
            h5_handle.flush()
        for path in self.hdf_paths:
            evict_file_cache(path)

    def close(self):
        while self.hdf_files:
            handle = self.hdf_files.pop()
            try:
                handle.close()
            except Exception:
                pass
        for path in self.hdf_paths:
            evict_file_cache(path)
