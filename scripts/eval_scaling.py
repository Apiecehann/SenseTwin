"""CLI entry point for Observation Scaling Law & Multimodal Encoder Probing (`sensetwin.learning.scaling`)."""
from __future__ import annotations

from _cuda_env import ensure_venv_cuda_ld_path

ensure_venv_cuda_ld_path()

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from sensetwin.paths import REPO_ROOT
from sensetwin.learning.scaling import analyze_embedding_archive


def _build_synthetic_archive(path: Path, n: int = 240, seed: int = 42) -> Path:
    """Create a structured 4-modality test archive where each modality unlocks its corresponding physical factor."""
    rng = np.random.default_rng(seed)
    shared = rng.standard_normal((n, 4)).astype(np.float32)
    f_geom = rng.standard_normal((n, 3)).astype(np.float32)
    f_force = rng.standard_normal((n, 6)).astype(np.float32)
    f_tac = rng.standard_normal((n, 2)).astype(np.float32)
    f_aud = rng.standard_normal((n, 2)).astype(np.float32)

    def embed(factors: list[np.ndarray], dim: int = 48) -> np.ndarray:
        src = np.concatenate(factors, axis=1)
        w = rng.standard_normal((src.shape[1], dim)).astype(np.float32) / np.sqrt(src.shape[1])
        return src @ w + 0.08 * rng.standard_normal((n, dim)).astype(np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        split_sync=np.int32(int(0.75 * n)),
        z_rgb=embed([shared, 0.55 * f_geom]),
        z_3d=embed([shared, 1.35 * f_geom]),
        z_tactile=embed([shared, 1.25 * f_force, 1.40 * f_tac]),
        z_audio=embed([shared, 1.50 * f_aud]),
        gt_3d=f_geom,
        gt_force=f_force,
        gt_tactile=f_tac[:, :1],
        gt_audio=f_aud[:, :1],
    )
    return path


def _extract_from_h5(h5_path: Path, out_npz: Path) -> Path:
    """Statistical raw-sensor baseline extractor on episode-split SenseTwin HDF5 datasets (train/test split by episode)."""
    import h5py

    rgb_l, pc_l, tac_l, aud_l = [], [], [], []
    gt_3d, gt_f, gt_t, gt_a = [], [], [], []
    ep_lengths: list[int] = []

    with h5py.File(h5_path, "r") as f:
        ep_keys = sorted(k for k in f.keys() if k.startswith("episode_"))
        for ek in ep_keys:
            ep = f[ek]
            T = len(ep["action"])
            ep_lengths.append(T)
            sc_im = ep["observation.images.scene"][:].astype(np.float32).reshape(T, -1) / 255.0
            step_s = max(1, sc_im.shape[1] // 96)
            rgb_l.append(sc_im[:, ::step_s][:, :96])

            sens = ep["observation.sensors"]
            pc = sens["pointcloud_fused:workspace/values"][:].astype(np.float32)  # (T, N, 6)
            st_p = max(1, pc.shape[1] // 16)
            pc_l.append(pc[:, ::st_p, :][:, :16, :].reshape(T, -1))
            gt_3d.append(pc[:, :, :3].max(axis=1) - pc[:, :, :3].min(axis=1))

            tl = sens["tactile:pad_left/values"][:].astype(np.float32).reshape(T, -1) / 255.0
            st_t = max(1, tl.shape[1] // 96)
            tac_l.append(tl[:, ::st_t][:, :96])
            if "tactile_depth:pad_left" in sens:
                td = sens["tactile_depth:pad_left/values"][:].astype(np.float32).reshape(T, -1)
                gt_t.append(np.column_stack([td.max(axis=1), td.mean(axis=1)]))
            else:
                gt_t.append(np.abs(tl - tl[0:1]).max(axis=1, keepdims=True))

            jf = sens["force:jaw_6d/values"][:].astype(np.float32)
            gt_f.append(jf[:, :6])

            am = sens["audio:mic/values"][:].astype(np.float32).reshape(T, -1)
            st_a = max(1, am.shape[1] // 96)
            aud_l.append(am[:, ::st_a][:, :96])
            gt_a.append(np.column_stack([am.max(axis=1), am.mean(axis=1)]))

    z_rgb = np.concatenate(rgb_l, axis=0)
    z_3d = np.concatenate(pc_l, axis=0)
    z_tac = np.concatenate(tac_l, axis=0)
    z_aud = np.concatenate(aud_l, axis=0)

    if len(ep_lengths) >= 2:
        n_tr_eps = max(1, int(round(0.75 * len(ep_lengths))))
        if n_tr_eps >= len(ep_lengths):
            n_tr_eps = len(ep_lengths) - 1
        split_idx = sum(ep_lengths[:n_tr_eps])
    else:
        split_idx = max(8, int(0.75 * len(z_rgb)))

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        split_sync=np.int32(split_idx),
        z_rgb=z_rgb,
        z_3d=z_3d,
        z_tactile=z_tac,
        z_audio=z_aud,
        gt_3d=np.concatenate(gt_3d, axis=0),
        gt_force=np.concatenate(gt_f, axis=0),
        gt_tactile=np.concatenate(gt_t, axis=0),
        gt_audio=np.concatenate(gt_a, axis=0),
    )
    return out_npz


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Evaluate Multimodal Encoder Alignment & Observation Scaling Laws (`--embeddings` for foundation encoders, `--dataset` for raw-sensor statistical baseline)."
    )
    ap.add_argument("--embeddings", type=Path, default=None, help="Path to pre-extracted `.npz` foundation-encoder embedding archive")
    ap.add_argument("--dataset", type=Path, default=None, help="Path to SenseTwin `.h5` dataset (runs episode-split statistical baseline)")
    ap.add_argument("--self-test", action="store_true", help="Run deterministic 4-modality scaling-law verification")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "scaling_report")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    mode_tag = "foundation_embeddings"
    if args.embeddings is not None:
        arch_path = args.embeddings
    elif args.dataset is not None:
        mode_tag = "hdf5_statistical_baseline"
        arch_path = _extract_from_h5(args.dataset, args.out / "_extracted_embeddings.npz")
    elif args.self_test:
        mode_tag = "synthetic_selftest"
        arch_path = _build_synthetic_archive(args.out / "_selftest_embeddings.npz")
    else:
        ap.print_help()
        return 2

    report = analyze_embedding_archive(arch_path, device=args.device)
    report["mode"] = mode_tag
    out_json = args.out / "scaling_summary.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lad = report["scaling_ladder"]
    print(
        f"[Observation Scaling Law | {mode_tag}] JointRank={report['ajive_joint_rank']} "
        f"OrthoErr={report['ajive_max_orthogonality_error']:.2e} | "
        f"EffRank={[round(x, 2) for x in lad['effective_ranks']]} | "
        f"MeanR2={[round(x, 3) for x in lad['mean_r2']]} -> {out_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
