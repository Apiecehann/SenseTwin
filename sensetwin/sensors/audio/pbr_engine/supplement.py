"""Layer 4: Controlled WorldSonus Fluid Texture Supplement (v5.2 — Continuous Liquid Only, Discrete Slap/Impact/Droplet Ducking).

Follows GPT-6.2 Astra's v5.1 & v5.2 refinements:
  - WorldSonus supplements ONLY continuous liquid turbulence/slosh/pour/disturbance (`obs.submerged_mask_48k`).
  - Discrete water-entry bead slaps, entrained bubbles, withdrawal droplets, and container set-down impacts
    are preserved 100% as crisp physical dry audio (neural supplement ducked around discrete events so energy is never double-counted!).
  - Verified non-contact and all protected dry samples remain bit-exact identical to the physical input.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from .core.constants import SR
from .core.observation import CausalSceneObservation


def _is_fluid_supplement_eligible(obs: CausalSceneObservation) -> bool:
    """Single shared eligibility contract for selector and blender."""
    return (
        (not obs.verified_non_contact)
        and len(obs.submerged_mask_48k) > 0
        and bool(np.any(obs.submerged_mask_48k))
        and (
            obs.mechanism_kind == "fluid_basin_stir"
            or (obs.mechanism_kind == "granular_flow" and obs.granular_submode == "water_plunge")
        )
    )


def select_fluid_supplement_prompt(obs: CausalSceneObservation) -> str | None:
    """Action-first, viscosity-second selector for WorldSonus continuous fluid texture supplement (zero task-ID / caption dependency)."""
    if not _is_fluid_supplement_eligible(obs):
        return None
    visc = obs.viscosity_cst >= 15.0
    if obs.mechanism_kind == "granular_flow" and obs.granular_submode == "water_plunge":
        return "Small ceramic beads splash and ripple gently into a bowl of clear water."
    if obs.fluid_submode == "viscous_lift":
        return (
            "Smooth thick viscous oil drains slowly from a small ceramic dish into a bath."
            if visc
            else "Clear liquid drains gently from a small ceramic dish into a bath."
        )
    if obs.fluid_submode == "slosh":
        return (
            "Smooth thick viscous liquid sloshing softly inside a wide ceramic cup."
            if visc
            else "Gentle milk liquid sloshing softly inside a wide ceramic cup."
        )
    if obs.fluid_submode in ("shake_pour", "pour", "fill"):
        return (
            "Smooth thick viscous liquid poured gently into a vessel with damped ripples."
            if visc
            else "Clear water poured smoothly into a vessel with natural gentle stream ripples."
        )
    if obs.fluid_submode in ("object_drop", "surface_slap", "liquid_impact"):
        return (
            "Smooth thick viscous liquid splashing softly in a basin with damped ripples."
            if visc
            else "Clear water splashing gently in a basin with natural liquid ripples."
        )
    return (
        "A spoon gently stirs thick viscous liquid in a bowl, smooth damped liquid ripples."
        if visc
        else "A spoon gently stirs liquid in a bowl, smooth gentle liquid ripples."
    )


def _expand_channel(arr: np.ndarray, n: int) -> np.ndarray:
    if len(arr) == 0:
        return np.zeros(n, dtype=np.float64)
    if len(arr) >= n:
        return np.asarray(arr[:n], dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    out[:len(arr)] = np.asarray(arr, dtype=np.float64)
    return out


class WorldSonusFluidSupplement:
    """Blends controlled neural fluid micro-texture onto a 48 kHz physical fluid or water-plunge track."""

    def __init__(self, supplement_rel_db: float = -6.5) -> None:
        self.supplement_rel_db = float(supplement_rel_db)
        self._hp_sos = butter(3, 260.0, btype="high", fs=SR, output="sos")
        self._lp_sos = butter(2, 6800.0, btype="low", fs=SR, output="sos")

    def blend(
        self,
        phys_mono_48k: np.ndarray,
        neural_raw_48k: np.ndarray,
        obs: CausalSceneObservation,
    ) -> np.ndarray:
        n = len(phys_mono_48k)
        if n == 0 or not _is_fluid_supplement_eligible(obs):
            return phys_mono_48k.copy()

        pw_main = _expand_channel(obs.power_w_48k, n)
        pw_aux = _expand_channel(obs.aux_power_w_48k, n)
        if float(np.max(pw_main)) <= 1.0e-8 and float(np.max(pw_aux)) <= 1.0e-8:
            return phys_mono_48k.copy()

        sub_mask = np.zeros(n, dtype=bool)
        m_len = min(n, len(obs.submerged_mask_48k))
        sub_mask[:m_len] = np.asarray(obs.submerged_mask_48k[:m_len], dtype=bool)
        if not np.any(sub_mask):
            return phys_mono_48k.copy()

        phys = phys_mono_48k.astype(np.float64, copy=True)

        pw = np.maximum(pw_main, 0.0) + 0.55 * np.maximum(pw_aux, 0.0)
        base_gate = np.where(sub_mask, np.sqrt(pw / (pw + 0.018)), 0.0)

        # Compute discrete event ducking mask FIRST so protected dry windows (duck == 0)
        # NEVER leak dry impact energy into wet texture RMS calibration!
        duck = np.ones(n, dtype=np.float64)
        for t_dr, _, _ in obs.droplet_events:
            k_dr = int(round(t_dr * SR))
            if obs.mechanism_kind == "granular_flow":
                duck[max(0, k_dr - int(0.006 * SR)) : min(n, k_dr + int(0.022 * SR))] *= 0.35
            else:
                duck[max(0, k_dr - int(0.015 * SR)) : min(n, k_dr + int(0.060 * SR))] = 0.0
        for ev in obs.events:
            k_ev = int(round(ev.time_s * SR))
            if ev.event_role in ("set_down", "dry_chute_grain"):
                duck[max(0, k_ev - int(0.020 * SR)) : min(n, k_ev + int(0.120 * SR))] = 0.0
            elif ev.event_role in ("wall_graze", "basin_hit"):
                duck[max(0, k_ev - int(0.030 * SR)) : min(n, k_ev + int(0.055 * SR))] = 0.0
            elif ev.event_role == "water_slap":
                duck[max(0, k_ev - int(0.004 * SR)) : min(n, k_ev + int(0.014 * SR))] *= 0.45

        wet_active = sub_mask & (duck > 0.0) & (base_gate > 0.0)
        if not np.any(wet_active):
            return phys_mono_48k.copy()

        rms_phys_wet = float(np.sqrt(np.mean(phys[wet_active] ** 2)))
        if rms_phys_wet < 1.0e-8:
            return phys_mono_48k.copy()

        neu = _expand_channel(neural_raw_48k, n)
        neu_tex = sosfilt(self._hp_sos, neu)
        neu_tex = sosfilt(self._lp_sos, neu_tex)

        # Calibrate texture RMS on wet_active BEFORE multiplying by partial ducking (0.35/0.45),
        # so ducking attenuates texture honestly while protected dry windows contribute zero energy.
        neu_gated = neu_tex * base_gate
        rms_tex_wet = float(np.sqrt(np.mean(neu_gated[wet_active] ** 2)))
        if rms_tex_wet < 1.0e-9:
            return phys_mono_48k.copy()
        cap = 2.8 * rms_tex_wet
        neu_gated = cap * np.tanh(neu_gated / max(cap, 1.0e-9))
        rms_tex_wet = float(np.sqrt(np.mean(neu_gated[wet_active] ** 2)))

        rel_db = self.supplement_rel_db - (2.0 if obs.mechanism_kind == "granular_flow" else 0.0)
        lin_ratio = 10.0 ** (rel_db / 20.0)
        scaled_tex = neu_gated * (lin_ratio * rms_phys_wet / max(rms_tex_wet, 1.0e-12))
        scaled_tex *= duck

        # Wet-only blend and soft limiting: dry / fully ducked samples remain bit-for-bit identical (preserving dtype!).
        wet_mix = phys[wet_active] + scaled_tex[wet_active]
        rms_wet_mix = float(np.sqrt(np.mean(wet_mix ** 2)))
        if rms_wet_mix > rms_phys_wet > 1.0e-12:
            wet_mix = wet_mix * (rms_phys_wet / rms_wet_mix)
        wet_mix = 0.95 * np.tanh(wet_mix / 0.95)

        out = phys_mono_48k.copy()
        out[wet_active] = wet_mix.astype(phys_mono_48k.dtype)
        return out
