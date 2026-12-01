"""Quantitative Physical Causality & Controlled Variant Contrast Evaluator for SenseTwin-SonicBench."""
from __future__ import annotations

from typing import Any
import numpy as np

from sensetwin.envs.sonic_bench.catalog import SONIC_VARIANTS, all_sonic_scenes, get_sonic_scene
from sensetwin.envs.sonic_bench.synthesizer import synthesize_sonic_variant


def _frame_rms(wav: np.ndarray, sr: int, times: np.ndarray) -> np.ndarray:
    win = max(64, int(0.020 * sr))
    out = np.zeros(len(times), dtype=np.float64)
    for i, t in enumerate(times):
        c = int(round(float(t) * sr))
        s0 = max(0, c - win // 2)
        s1 = min(len(wav), s0 + win)
        if s1 > s0:
            out[i] = float(np.sqrt(np.mean(wav[s0:s1].astype(np.float64) ** 2)))
    return out


def _spectral_centroid_hz(wav: np.ndarray, sr: int) -> float:
    x = np.asarray(wav, dtype=np.float64)
    if np.max(np.abs(x)) < 1e-7:
        return 0.0
    mag = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.linspace(0.0, sr * 0.5, len(mag))
    return float(np.sum(freqs * mag) / (np.sum(mag) + 1e-12))


def evaluate_sonic_scene(scene_id: str, *, sr: int = 48000) -> dict[str, Any]:
    """Evaluate physical causality & controlled variant separation on one SonicBench scene."""
    sc = get_sonic_scene(scene_id)
    var_keys = tuple(sc.variants.keys())
    renders = {v: synthesize_sonic_variant(sc.scene_id, v, sr=sr) for v in var_keys}

    variant_metrics: dict[str, dict[str, float]] = {}
    mel_vecs: dict[str, np.ndarray] = {}

    for v, res in renders.items():
        wav = res["waveform"]
        drv = res["driver"]
        times = drv["times"]
        phys_act = np.sqrt(np.maximum(drv["power_w"], 0.0)) + 12.0 * np.sqrt(np.maximum(drv["event_energy_j"], 0.0))
        ac_rms = _frame_rms(wav, sr, times)

        if len(times) > 4 and np.std(phys_act) > 1e-9 and np.std(ac_rms) > 1e-9:
            # Smooth physical impulse train over 60ms causal decay window for envelope correlation
            k = np.exp(-np.arange(0, 6) * 0.55)
            phys_sm = np.convolve(phys_act, k, mode="full")[: len(phys_act)]
            corr = float(np.corrcoef(phys_sm, ac_rms)[0, 1])
            if not np.isfinite(corr):
                corr = 0.0
        else:
            corr = 1.0 if np.max(ac_rms) < 1e-5 else 0.0

        quiet_mask = phys_act <= 1e-9
        # Exclude 250ms ring-down tail after active impacts when measuring true quiet-window silence leakage
        if np.any(~quiet_mask):
            act_idx = np.flatnonzero(~quiet_mask)
            for ai in act_idx:
                quiet_mask[ai : min(len(quiet_mask), ai + 9)] = False
        quiet_rms = float(np.mean(ac_rms[quiet_mask])) if np.any(quiet_mask) else 0.0
        quiet_dbfs = float(20.0 * np.log10(max(quiet_rms, 1e-7)))
        total_rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
        total_dbfs = float(20.0 * np.log10(max(total_rms, 1e-7)))

        variant_metrics[v] = {
            "rms_dbfs": round(total_dbfs, 2),
            "peak": round(float(np.max(np.abs(wav))), 4),
            "centroid_hz": round(_spectral_centroid_hz(wav, sr), 1),
            "envelope_corr": round(corr, 4),
            "silence_leakage_dbfs": round(quiet_dbfs, 2),
        }
        mv = res["log_mel_64"].mean(axis=1)
        mel_vecs[v] = mv / (np.linalg.norm(mv) + 1e-8)

    # Pairwise variant contrast against baseline A
    contrasts = {}
    for v in var_keys:
        if v == "A":
            continue
        d_db = abs(variant_metrics[v]["rms_dbfs"] - variant_metrics["A"]["rms_dbfs"])
        d_cent = abs(variant_metrics[v]["centroid_hz"] - variant_metrics["A"]["centroid_hz"])
        n_common = min(len(renders[v]["waveform"]), len(renders["A"]["waveform"]))
        l2_wav = float(
            np.sqrt(np.mean((renders[v]["waveform"][:n_common] - renders["A"]["waveform"][:n_common]) ** 2))
        )
        contrasts[f"A_vs_{v}"] = {
            "delta_rms_db": round(d_db, 2),
            "delta_centroid_hz": round(d_cent, 1),
            "waveform_rmse": round(l2_wav, 5),
        }

    return {
        "scene_id": sc.scene_id,
        "family": sc.family,
        "mechanism": sc.mechanism,
        "title_en": sc.title_en,
        "variants": variant_metrics,
        "contrasts": contrasts,
        "mean_envelope_corr": round(float(np.mean([m["envelope_corr"] for m in variant_metrics.values()])), 4),
    }


def evaluate_sonic_bench(
    scenes: list[str] | None = None,
    *,
    sr: int = 48000,
) -> dict[str, Any]:
    """Run full SenseTwin-SonicBench evaluation across all 91 scenes (348 variants) or a subset."""
    target_ids = list(all_sonic_scenes().keys()) if scenes is None else scenes
    reports = [evaluate_sonic_scene(sid, sr=sr) for sid in target_ids]
    total_vars = sum(len(r["variants"]) for r in reports)
    mean_corr = float(np.mean([r["mean_envelope_corr"] for r in reports]))
    mean_quiet = float(
        np.mean([v["silence_leakage_dbfs"] for r in reports for v in r["variants"].values()])
    )
    by_family: dict[str, dict[str, Any]] = {}
    for fam in sorted({r["family"] for r in reports}):
        sub = [r for r in reports if r["family"] == fam]
        by_family[fam] = {
            "num_scenes": len(sub),
            "num_variants": sum(len(r["variants"]) for r in sub),
            "mean_envelope_corr": round(float(np.mean([r["mean_envelope_corr"] for r in sub])), 4),
        }
    return {
        "benchmark": "SenseTwin-SonicBench",
        "evaluated_scenes": len(reports),
        "evaluated_variants": total_vars,
        "mean_envelope_corr": round(mean_corr, 4),
        "mean_silence_leakage_dbfs": round(mean_quiet, 2),
        "by_family": by_family,
        "scenes": reports,
    }
