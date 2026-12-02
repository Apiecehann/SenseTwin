"""Tests for SenseTwin-SonicBench (91 scenes, 348 drivers, 26 Sonic envs) & Observation Scaling Laws."""
from __future__ import annotations

import importlib
import subprocess
import sys
import numpy as np
import torch

from sensetwin.envs.registry import LEGACY_TASK_ALIASES, TASKS, registration
from sensetwin.envs.sonic_bench import (
    SONIC_FAMILIES,
    SONIC_VARIANTS,
    all_sonic_scenes,
    evaluate_sonic_scene,
    load_sonic_driver,
    sonic_scenes_by_family,
    synthesize_sonic_variant,
)
from sensetwin.learning.scaling import (
    ajive_decomposition,
    cca_shared_unique,
    effective_rank,
    evaluate_scaling_ladder,
    linear_cka,
    mutual_knn,
    spatiotemporal_leakage_ratio,
    subspace_svd,
)
from sensetwin.paths import REPO_ROOT


def test_sonic_bench_catalog_and_all_348_drivers_exist() -> None:
    scenes = all_sonic_scenes()
    assert len(scenes) == 91
    grouped = sonic_scenes_by_family()
    assert tuple(grouped.keys()) == SONIC_FAMILIES
    assert [len(grouped[f]) for f in SONIC_FAMILIES] == [15, 22, 8, 17, 8, 11, 10]

    total_variants = 0
    for sc in scenes.values():
        v_keys = tuple(sc.variants.keys())
        assert {"A", "C"}.issubset(v_keys) and set(v_keys).issubset(SONIC_VARIANTS)
        total_variants += len(v_keys)
        for v_spec in sc.variants.values():
            assert v_spec.driver_path.is_file(), f"Missing driver {v_spec.driver_path}"
    assert total_variants == 348


def test_sonic_bench_synthesis_and_variant_causality() -> None:
    drv_a = load_sonic_driver("P1/01_tap", "A")
    assert len(drv_a["times"]) > 10

    rep = evaluate_sonic_scene("P1/01_tap")
    # Stronger taps (B) must be louder than gentle taps (A) and missed middle tap (D) must differ from A!
    assert rep["variants"]["B"]["rms_dbfs"] > rep["variants"]["A"]["rms_dbfs"]
    assert rep["contrasts"]["A_vs_D"]["waveform_rmse"] > 1e-4
    assert rep["mean_envelope_corr"] > 0.45

    # Also evaluate a 3-variant P6 scene (P6/05_slosh) to confirm dynamic subset handling
    rep_slosh = evaluate_sonic_scene("P6/05_slosh")
    assert "A" in rep_slosh["variants"] and "C" in rep_slosh["variants"]
    assert "A_vs_C" in rep_slosh["contrasts"]

    # Cloth (P4), Fluid pouring (P6) & Granular funnel (P7) synthesize finite 48 kHz audio + 64-bin Log-Mel
    for sid in ("P4/10_sheet_snap", "P6/04_swirl_pour_setdown", "P7/03_granular_funnel"):
        res = synthesize_sonic_variant(sid, "A")
        assert res["waveform"].ndim == 1 and np.isfinite(res["waveform"]).all()
        assert res["log_mel_64"].shape[0] == 64 and np.isfinite(res["log_mel_64"]).all()


def test_sonic_sim_envs_registered_with_valid_modules() -> None:
    sonic_ids = [tid for tid in TASKS if tid.startswith("SenseTwin-Sonic-")]
    assert len(sonic_ids) == 26
    for tid in sonic_ids:
        reg = TASKS[tid]
        assert not reg.cfg_entry.startswith("tasks."), f"Stale OSL module path in {tid}: {reg.cfg_entry}"
        mod_name, _, _ = reg.cfg_entry.partition(":")
        assert importlib.util.find_spec(mod_name) is not None, f"Missing module {mod_name} for {tid}"
    # Legacy OSL-Audio* aliases resolve to SenseTwin-Sonic-*
    assert registration("OSL-AudioTap-Warp-v0").task_id == "SenseTwin-Sonic-Tap-v0"
    assert registration("OSL-AudioPour-Warp-v0").task_id == "SenseTwin-Sonic-Pour-v0"


def test_observation_scaling_law_metrics_and_invariants() -> None:
    rng = np.random.default_rng(123)
    n = 160
    shared = torch.from_numpy(rng.standard_normal((n, 3)).astype(np.float32))
    f1 = torch.from_numpy(rng.standard_normal((n, 3)).astype(np.float32))
    f2 = torch.from_numpy(rng.standard_normal((n, 3)).astype(np.float32))
    f3 = torch.from_numpy(rng.standard_normal((n, 3)).astype(np.float32))
    f4 = torch.from_numpy(rng.standard_normal((n, 3)).astype(np.float32))

    def lin_proj(cols: list[torch.Tensor], d: int = 32) -> torch.Tensor:
        z = torch.cat(cols, dim=1)
        w = torch.from_numpy(rng.standard_normal((z.shape[1], d)).astype(np.float32))
        return z @ w + 0.05 * torch.from_numpy(rng.standard_normal((n, d)).astype(np.float32))

    b_rgb = lin_proj([shared, f1])
    b_3d = lin_proj([shared, f1, f2])
    b_tac = lin_proj([shared, f3])
    b_aud = lin_proj([shared, f4])

    assert abs(linear_cka(b_rgb, b_rgb) - 1.0) < 1e-5
    assert abs(mutual_knn(b_rgb, b_rgb, k=10) - 1.0) < 1e-5
    assert linear_cka(b_rgb, b_3d) > linear_cka(b_rgb, b_aud)
    assert effective_rank(b_rgb) > 1.5

    svd_out = subspace_svd(b_rgb, k=4)
    assert svd_out["projections_top_k"].shape == (n, 4)

    cca_out = cca_shared_unique(b_rgb, b_tac, n_shared=3)
    assert cca_out["rhos"][0] > 0.75

    aj = ajive_decomposition([b_rgb, b_3d, b_tac, b_aud])
    assert aj["max_orthogonality_error"] < 1e-5

    ladder = evaluate_scaling_ladder(
        [b_rgb, b_3d, b_tac, b_aud],
        [("geom", f2), ("touch", f3), ("audio", f4)],
        split_idx=120,
    )
    # Cumulative mean R² and effective rank strictly expand across the 4-modality ladder!
    assert ladder["mean_r2"][-1] > ladder["mean_r2"][0] + 0.35
    assert ladder["effective_ranks"][-1] > ladder["effective_ranks"][0]

    # Spatiotemporal leakage check
    toks = torch.zeros((8, 6, 6, 16), dtype=torch.float32)
    fg = torch.zeros((6, 6), dtype=torch.bool)
    fg[2:4, 2:4] = True
    toks[1:, 2:4, 2:4, :] = 2.0
    toks[1:, 0:2, 0:2, :] = 0.1
    assert spatiotemporal_leakage_ratio(toks, fg) < 0.15


def test_sonic_and_scaling_cli_entrypoints() -> None:
    p_sonic = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "bench.py"), "--suite", "sonic", "--list"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_sonic.returncode == 0
    assert "SenseTwin-SonicBench: 91 physical-acoustic scenes (348 controlled variants)" in p_sonic.stdout

    p_scale = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "eval_scaling.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_scale.returncode == 0
    assert "usage:" in p_scale.stdout.lower()


def test_fresh_machine_installer_and_audio_materials() -> None:
    import py_compile
    from sensetwin.content.audio_tap_assets import require_maps
    from sensetwin.sim.install.session import RuntimeDepsCfg
    from sensetwin.sim.install.session_process import check_fresh

    # 1. Bare interpreter (-S) setup_env.py --plan --shallow must succeed without site-packages
    p_plan = subprocess.run(
        [sys.executable, "-S", str(REPO_ROOT / "scripts" / "setup_env.py"), "--plan", "--shallow", "--renderers", "ovrtx"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_plan.returncode == 0, f"setup_env.py -S failed:\n{p_plan.stderr}"

    # 2. Post-install child verifier subprocess must resolve sensetwin.sim.install.session
    sess = check_fresh(RuntimeDepsCfg(deep=False, renderers=("ovrtx",)))
    assert sess.ok

    # 3. All 7 Metal027/Wood001 surface maps for Sonic-Tap & Sonic-Collide exist in Git
    require_maps()

    # 4. Optional dubbing modules compile cleanly
    py_compile.compile(str(REPO_ROOT / "sensetwin/envs/sim2real_bench/dub_worldsonus.py"), doraise=True)
    py_compile.compile(str(REPO_ROOT / "scripts/dub_audio.py"), doraise=True)
