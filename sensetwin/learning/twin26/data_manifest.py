"""Check HDF5 demonstrations, timing, sensor coverage and action normalization."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np

from sensetwin.envs.sim2real_bench.catalog import infer_track_from_task_id
from sensetwin.envs.sim2real_bench.collector_audio_mel import (
    MEL_BINS,
    MEL_WINDOW_COLS,
)
from sensetwin.learning.twin26.contracts import (
    CANONICAL_CHUNK_SIZE,
    CANONICAL_CONTROL_HZ,
    CANONICAL_EXECUTE_STEPS,
    MIN_RESOLUTION_PX,
    ActionContract,
    ActionLayout,
    DatasetContractError,
    ImageContract,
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
                "policy": "all_demonstrations",
                "split_seed": self.split_seed,
                "train_episodes": list(self.train_episodes),
                "val_episodes": list(self.val_episodes),
            },
        }


def build_decoupled_splits(
    episode_indices: Sequence[int],
    variant_ids: Sequence[int] | None = None,
    *,
    split_seed: int = 2026,
    val_fraction: float = 0.0,
    allow_single_episode: bool = False,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return every demonstration for training, plus an empty legacy holdout.

    The old split options remain accepted for callers reading previous manifests.
    Independent tests are supplied to the evaluator separately.
    """
    if val_fraction != 0:
        raise DatasetContractError("Twin26 uses all demonstrations for training. Set val_fraction=0.")
    eps = tuple(sorted(int(e) for e in episode_indices))
    if not eps:
        raise DatasetContractError("Dataset contains zero episodes")
    if len(set(eps)) != len(eps):
        raise DatasetContractError("Duplicate episode indices in training data")
    if variant_ids is not None and len(variant_ids) != len(eps):
        raise DatasetContractError("Expected one variant ID per episode")
    return eps, ()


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


def _read_manifest(hf: h5py.File) -> dict:
    raw = hf.attrs.get("manifest")
    if raw is None and "meta" in hf:
        raw = hf["meta"].attrs.get("manifest")
    return json.loads(raw) if raw is not None else {}


def require_current_dataset(path: Path) -> None:
    """Reject ambiguous slot reuse and unversioned archives before official dispatch."""
    from sensetwin.envs.sim2real_bench.catalog import load_native_tasks

    with h5py.File(path, "r") as hf:
        manifest = _read_manifest(hf)
    source = manifest.get("source", {})
    task_id = source.get("task_id") or manifest.get("task_id")
    task = load_native_tasks().get(task_id)
    if (task is None or task["mode"] != "simulate"
            or manifest.get("task_id", task_id) != task_id
            or source.get("task_version") != task["version"]):
        raise DatasetContractError(f"Expected the current Twin26 task ID and source.task_version for {task_id!r}")
    if manifest.get("sim2real_contract", {}).get("collection_split") != "train":
        raise DatasetContractError("Official training requires an explicit train collection")


def verify_twin26_dataset(
    h5_path: str | Path,
    *,
    track: str | None = None,
    split_seed: int = 2026,
    val_fraction: float = 0.0,
    min_hw: tuple[int, int] = (MIN_RESOLUTION_PX, MIN_RESOLUTION_PX),
    require_track_modalities: bool = True,
    write_lockfiles: bool = True,
    inspect_pilot: bool = False,
) -> DatasetVersionManifest:
    """Strict per-episode verification gate (`>=224x224`, 30 Hz, modalities, full SHA-256, train-only ActionLayout)."""
    path = Path(h5_path)
    if not path.is_file():
        raise FileNotFoundError(f"Twin26 HDF5 archive not found: {path}")

    img_contract = ImageContract(min_hw=min_hw)
    hasher = hashlib.sha256()

    with h5py.File(path, "r") as hf:
        manifest_doc = _read_manifest(hf)
        if manifest_doc.get("space") == "jaw_fixture":
            raise DatasetContractError("Use FixtureDataset to inspect a local jaw fixture")
        collection_split = manifest_doc.get("sim2real_contract", {}).get("collection_split")
        if collection_split not in (None, "train") and not (inspect_pilot and collection_split == "pilot"):
            raise DatasetContractError(
                f"Training requires a demonstration archive, got collection_split={collection_split!r}"
            )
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
        geometry_only = manifest_doc.get("sim2real_contract", {}).get("modality_requirement") == "geometry_only"
        if geometry_only and (eff_track != "geometric" or infer_track_from_task_id(task_id) != "geometric"):
            raise DatasetContractError("Geometry-only data requires a geometric task")
        robot_name = str(manifest_doc.get("robot", {}).get("name", ""))

        ep_indices: list[int] = []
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
                if geometry_only and set(sens) != {"pointcloud_fused:workspace", *("depth:" + name for name in cam_names)}:
                    raise DatasetContractError(f"{key} requires only aligned RGB-D and a fused point cloud")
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
        declared_space = str(manifest_doc.get("space", "joint") or "joint").lower().strip()
        declared_repr = str(manifest_doc.get("representation", "absolute") or "absolute").lower().strip()
        ActionContract(
            action_dim=action_dim,
            chunk_size=CANONICAL_CHUNK_SIZE,
            execute_steps=CANONICAL_EXECUTE_STEPS,
            control_hz=CANONICAL_CONTROL_HZ,
            space=declared_space,
            representation=declared_repr,
        )

        if require_track_modalities or geometry_only:
            if eff_track in ("geometric", "omni") and not all_eps_have_pc:
                raise DatasetContractError(f"Track {eff_track!r} requires finite 'pointcloud_fused:workspace' in EVERY episode")
            if eff_track in ("tactile", "omni") and not all_eps_have_tactile:
                raise DatasetContractError(
                    f"Track {eff_track!r} requires all {expected_pads} >=224x224 physical tactile pads in EVERY episode"
                )
            if eff_track in ("acoustic", "omni") and not all_eps_have_audio:
                raise DatasetContractError(f"Track {eff_track!r} requires (T, 64, 16, 1) 'audio:mic' in EVERY episode")

        train_eps, val_eps = build_decoupled_splits(ep_indices, val_fraction=val_fraction)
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
            num_tactile_pads=expected_pads if all_eps_have_tactile else 0,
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
                    **ver.to_dict()["splits"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return ver
