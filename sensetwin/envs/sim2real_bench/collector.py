"""Collect Sim2Real Bench episodes through the native Bench environment."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import time
from typing import Any

import h5py

from sensetwin.envs.sim2real_bench.benchmark_config import benchmark_cfg
from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv
from sensetwin.envs.sim2real_bench.benchmark_render import BenchmarkRenderCfg
from sensetwin.envs.sim2real_bench.collector_runtime import (
    run_collection_variant,
)
from sensetwin.envs.sim2real_bench.collector_summary import (
    write_summary,
)
from sensetwin.envs.sim2real_bench.harness import OUT_ROOT
from sensetwin.envs.sim2real_bench.harness_assets import (
    normalize_tactile_type,
)


def collect_benchmark_dataset(
    task: Any,
    *,
    num_episodes: int = 10,
    collection_split: str | None = None,
    base_seed: int = 1000,
    headless: bool = False,
    out_dir: Path | None = None,
    max_attempts_per_ep: int = 3,
    record_all_modalities: bool = True,
    tactile_res: int | tuple[int, int] | None = None,
    tactile_repr: str = "diff",
    tactile_diff_gain: float = 2.0,
    state_mode: str = "real8",
    camera_profile: str = "lab_real2sim",
    tactile_type: str = "xense",
    pc_points: int = 512,
    variant_ids: list[int] | None = None,
    camera_width: int = 320,
    camera_height: int = 240,
) -> dict[str, Any]:
    """Collects successful episodes with the unchanged HDF5 schema."""
    if isinstance(num_episodes, bool) or int(num_episodes) <= 0:
        raise ValueError(f"num_episodes must be positive; got {num_episodes!r}")
    if isinstance(max_attempts_per_ep, bool) or int(max_attempts_per_ep) <= 0:
        raise ValueError(
            f"max_attempts_per_ep must be positive; got {max_attempts_per_ep!r}"
        )
    BenchmarkRenderCfg(dataset_width=camera_width, dataset_height=camera_height)
    tactile_kind = normalize_tactile_type(tactile_type)
    record_tactile = (
        tactile_kind != "none"
        and bool(
            record_all_modalities
            or task.modality in ("tactile", "omni")
        )
    )
    if state_mode not in ("real8", "full22") or tactile_repr not in ("raw", "diff"):
        raise ValueError("Unsupported state mode or tactile representation")
    if collection_split is not None:
        from .collection_v2 import SPLITS, task_code
        task_code(task.task_id)
        if collection_split not in SPLITS or base_seed < 0:
            raise ValueError("unknown collection split or negative seed")
        if variant_ids is not None and (not variant_ids or len(set(variant_ids)) != len(variant_ids)
                or any(v < 0 or v >= int(task.num_variants) for v in variant_ids)):
            raise ValueError("empty, duplicate or out-of-range variant selection")
        if not headless:
            if min(camera_width, camera_height) < 224:
                raise ValueError("v2 cameras need at least 224 px on each axis")
            if not record_tactile and task.modality in ("tactile", "omni"):
                raise ValueError("v2 contact tasks require touch")
            if record_tactile:
                if tactile_res is None:
                    tactile_res = (224, 392) if tactile_kind == "xense" else (300, 224)
                if (min(tactile_res) if isinstance(tactile_res, tuple) else tactile_res) < 224:
                    raise ValueError("v2 tactile images require min side 224")
        if out_dir is None:
            out_dir = _default_output(task, headless) / "collection_v2" / collection_split
    if tactile_res is None:
        tactile_res = (96, 168) if tactile_kind == "xense" else (160, 120)
    size = list(tactile_res) if isinstance(tactile_res, tuple) else [tactile_res, tactile_res]
    contract = {
        "state_mode": state_mode,
        "gripper_unit": ("finger_joint_m" if task.robot_mode == "aloha_bimanual" else
                         "width_m" if state_mode == "real8" else "driver_rad"),
        "camera_profile": camera_profile,
        "image_size_wh": [camera_width, camera_height],
        "tactile_type": tactile_kind if record_tactile else "none",
        "tactile_repr": tactile_repr,
        "tactile_diff_gain": float(tactile_diff_gain),
        "tactile_size_wh": size,
        "tactile_hz": 30.0,
        "pc_points": int(pc_points),
    }
    started = time.monotonic()
    out_dir, driver_dir, visuals, h5_path = _paths(
        task,
        out_dir,
        headless,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    driver_dir.mkdir(parents=True, exist_ok=True)
    visuals.mkdir(parents=True, exist_ok=True)
    variants = _variant_plan(task, num_episodes, variant_ids)
    if collection_split is not None:
        from .collection_v2 import PROTOCOL
        if ((out_dir / "collection_summary.json").exists() or h5_path.exists()
                or any(driver_dir.iterdir()) or any(visuals.iterdir())):
            raise FileExistsError(f"v2 requires a fresh output directory: {out_dir}")
        contract.update(collection_protocol=PROTOCOL, collection_split=collection_split,
                        observation_phase="post_action", collection_seed=int(base_seed),
                        planned_counts={str(k): n for k, n in variants.items()})
    archive = _open_archive(h5_path, headless, exclusive=collection_split is not None)
    try:
        saved, attempts, summaries = _collect_variants(
            task,
            variants,
            archive,
            out_dir=out_dir,
            driver_dir=driver_dir,
            base_seed=int(base_seed),
            max_attempts=max_attempts_per_ep,
            headless=headless,
            pc_points=int(pc_points),
            tactile_type=tactile_kind,
            tactile_res=tactile_res,
            contract=contract,
            record_tactile=record_tactile,
            camera_width=int(camera_width),
            camera_height=int(camera_height),
        )
    finally:
        if archive is not None:
            archive.close()
    return write_summary(
        task,
        out_dir,
        h5_path,
        num_episodes,
        saved,
        attempts,
        headless,
        summaries,
        time.monotonic() - started,
        contract=contract,
    )


def _paths(
    task: Any,
    out_dir: Path | None,
    headless: bool,
) -> tuple[Path, Path, Path, Path]:
    output = out_dir or _default_output(task, headless)
    return (
        output,
        output / "contact_drivers",
        output / "visuals",
        output / f"{task.task_id}_episodes.h5",
    )


def _default_output(task: Any, headless: bool) -> Path:
    mode = "stress_test" if headless else "dataset_osl"
    return OUT_ROOT / task.task_id / mode


def _open_archive(h5_path: Path, headless: bool, *, exclusive: bool = False) -> Any | None:
    if headless:
        return None
    return h5py.File(h5_path, "x" if exclusive else "w")


def _collect_variants(
    task: Any,
    variants: dict[int, int],
    archive: Any | None,
    *,
    out_dir: Path,
    driver_dir: Path,
    base_seed: int,
    max_attempts: int,
    headless: bool,
    pc_points: int,
    tactile_type: str,
    tactile_res: int | tuple[int, int],
    record_tactile: bool,
    camera_width: int,
    camera_height: int,
    contract: dict,
) -> tuple[int, int, list[dict[str, Any]]]:
    saved = 0
    attempts = 0
    summaries: list[dict[str, Any]] = []
    for variant_id, need in sorted(variants.items()):
        passed, tried, episodes = _collect_one(
            task,
            variant_id,
            need,
            archive,
            episode_offset=saved,
            out_dir=out_dir,
            driver_dir=driver_dir,
            base_seed=base_seed,
            max_attempts=max_attempts,
            headless=headless,
            pc_points=pc_points,
            tactile_type=tactile_type,
            tactile_res=tactile_res,
            contract=contract,
            record_tactile=record_tactile,
            camera_width=camera_width,
            camera_height=camera_height,
        )
        saved += passed
        attempts += tried
        summaries.extend(episodes)
    return saved, attempts, summaries


def _collect_one(
    task: Any,
    variant_id: int,
    need: int,
    archive: Any | None,
    *,
    episode_offset: int,
    out_dir: Path,
    driver_dir: Path,
    base_seed: int,
    max_attempts: int,
    headless: bool,
    pc_points: int,
    tactile_type: str,
    tactile_res: int | tuple[int, int],
    record_tactile: bool,
    camera_width: int,
    camera_height: int,
    contract: dict,
) -> tuple[int, int, list[dict[str, Any]]]:
    env = _build_env(
        task,
        variant_id,
        headless=headless,
        camera_profile=contract["camera_profile"],
        collection_v2=bool(contract.get("collection_split")),
        tactile_type=tactile_type,
        tactile_res=tactile_res,
        record_tactile=record_tactile,
        camera_width=camera_width,
        camera_height=camera_height,
    )
    env.sim2real_contract = contract
    try:
        return run_collection_variant(
            env,
            task,
            need=need,
            episode_offset=episode_offset,
            variant_id=variant_id,
            writer=archive,
            base_seed=base_seed,
            max_attempts_per_ep=max_attempts,
            out_dir=out_dir,
            driver_dir=driver_dir,
            headless=headless,
            pc_points=pc_points,
            tactile_type=tactile_type,
            record_tactile=record_tactile,
        )
    finally:
        env.close()


def _variant_plan(
    task: Any,
    num_episodes: int,
    variant_ids: list[int] | None,
) -> dict[int, int]:
    count = max(1, int(getattr(task, "num_variants", 1)))
    selected = (
        [int(value) % count for value in variant_ids]
        if variant_ids
        else list(range(count))
    )
    selected = list(dict.fromkeys(selected))
    plan: dict[int, int] = defaultdict(int)
    for index in range(int(num_episodes)):
        plan[selected[index % len(selected)]] += 1
    return dict(plan)


def _build_env(
    task: Any,
    variant_id: int,
    *,
    headless: bool,
    tactile_type: str,
    tactile_res: int | tuple[int, int],
    record_tactile: bool,
    camera_width: int = 320,
    camera_height: int = 240,
    camera_profile: str = "auto",
    collection_v2: bool = False,
) -> BenchmarkEnv:
    cfg = benchmark_cfg(
        task,
        num_envs=1,
        variant_id=int(variant_id),
        camera_profile=camera_profile,
        width=int(camera_width),
        height=int(camera_height),
        tactile_type=tactile_type,
        device="cuda:0",
        include_cameras=not headless,
        include_wrist=True,
        dual_wrist=task.robot_mode == "aloha_bimanual",
        tactile_enabled=record_tactile,
        tactile_res=tactile_res,
    )
    if collection_v2:
        cfg.benchmark_collection_v2 = True
    return BenchmarkEnv(cfg)
