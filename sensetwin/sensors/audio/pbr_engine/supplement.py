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


_DuckWindow = tuple[float, float, float]

# Protected windows (before, after, factor) around discrete dry events, so the
# neural texture never leaks energy into a sample the physical layer owns.
_DUCK_WINDOWS: tuple[tuple[tuple[str, ...], _DuckWindow], ...] = (
    (("set_down", "dry_chute_grain"), (0.020, 0.120, 0.0)),
    (("wall_graze", "basin_hit"), (0.030, 0.055, 0.0)),
    (("water_slap",), (0.004, 0.014, 0.45)),
)


def _relative_db(base_db: float, obs: CausalSceneObservation) -> float:
    """Supplement level, a little quieter through a grain bed."""
    if obs.mechanism_kind == "granular_flow":
        return base_db - 2.0
    return base_db


def _blendable(obs: CausalSceneObservation, n: int) -> bool:
    """A non-empty physical clip that the supplement contract covers."""
    return n > 0 and _is_fluid_supplement_eligible(obs)


def _rms(values: np.ndarray) -> float:
    """Root-mean-square of a selected window; zero for an empty selection."""
    if np.size(values) == 0:
        return 0.0
    return float(np.sqrt(np.mean(values ** 2)))


def _submerged_mask(obs: CausalSceneObservation, n: int) -> np.ndarray:
    """Wet sample mask clipped or padded to the physical track length."""
    mask = np.zeros(n, dtype=bool)
    m_len = min(n, len(obs.submerged_mask_48k))
    mask[:m_len] = np.asarray(obs.submerged_mask_48k[:m_len], dtype=bool)
    return mask


def _duck_window(role: str | None) -> _DuckWindow | None:
    """Protected window carried by a discrete event role."""
    for roles, window in _DUCK_WINDOWS:
        if role in roles:
            return window
    return None


def _soften(duck: np.ndarray, at: int, before: float, after: float, n: int,
            factor: float) -> None:
    """Scale one protected window around a discrete event."""
    start = max(0, at - int(before * SR))
    stop = min(n, at + int(after * SR))
    duck[start:stop] *= factor


def _duck_events(duck: np.ndarray, obs: CausalSceneObservation,
                 n: int) -> None:
    """Zero or soften the texture around protected discrete events."""
    for ev in obs.events:
        window = _duck_window(ev.event_role)
        if window is None:
            continue
        before, after, factor = window
        _soften(duck, int(round(ev.time_s * SR)), before, after, n, factor)


def _duck_droplets(duck: np.ndarray, obs: CausalSceneObservation,
                   n: int) -> None:
    """Droplet impacts own a short window before the texture resumes."""
    if obs.mechanism_kind == "granular_flow":
        before, after, factor = 0.006, 0.022, 0.35
    else:
        before, after, factor = 0.015, 0.060, 0.0
    for t_dr, _, _ in obs.droplet_events:
        _soften(duck, int(round(t_dr * SR)), before, after, n, factor)


def _submerged_gate(obs: CausalSceneObservation, n: int):
    """Flow gate, ducking mask and wet window; None when nothing is wet."""
    pw_main = _expand_channel(obs.power_w_48k, n)
    pw_aux = _expand_channel(obs.aux_power_w_48k, n)
    if float(np.max(pw_main)) <= 1.0e-8 and float(np.max(pw_aux)) <= 1.0e-8:
        return None
    sub_mask = _submerged_mask(obs, n)
    if not np.any(sub_mask):
        return None
    flow = np.maximum(pw_main, 0.0) + 0.55 * np.maximum(pw_aux, 0.0)
    base_gate = np.where(sub_mask, np.sqrt(flow / (flow + 0.018)), 0.0)
    duck = np.ones(n, dtype=np.float64)
    _duck_droplets(duck, obs, n)
    _duck_events(duck, obs, n)
    wet_active = sub_mask & (duck > 0.0) & (base_gate > 0.0)
    if not np.any(wet_active):
        return None
    return base_gate, duck, wet_active


def _limited_mix(wet_mix: np.ndarray, rms_phys_wet: float) -> np.ndarray:
    """Match the wet window RMS and soft-limit it to the physical ceiling."""
    rms_mix = _rms(wet_mix)
    if rms_mix > rms_phys_wet > 1.0e-12:
        wet_mix = wet_mix * (rms_phys_wet / rms_mix)
    return 0.95 * np.tanh(wet_mix / 0.95)


class WorldSonusFluidSupplement:
    """Blends controlled neural fluid micro-texture onto a 48 kHz physical fluid or water-plunge track."""

    def __init__(self, supplement_rel_db: float = -6.5) -> None:
        self.supplement_rel_db = float(supplement_rel_db)
        self._hp_sos = butter(3, 260.0, btype="high", fs=SR, output="sos")
        self._lp_sos = butter(2, 6800.0, btype="low", fs=SR, output="sos")

    def _filtered_texture(self, neural_raw_48k: np.ndarray,
                          n: int) -> np.ndarray:
        """Band-limit the neural texture to the audible macro-flow band."""
        neu = _expand_channel(neural_raw_48k, n)
        return sosfilt(self._lp_sos, sosfilt(self._hp_sos, neu))

    def _wet_levels(self, phys: np.ndarray, neural_raw_48k: np.ndarray,
                    n: int, base_gate: np.ndarray, wet_active: np.ndarray):
        """Gated texture and both wet RMS values; None when either is silent."""
        rms_phys = _rms(phys[wet_active])
        gated = self._filtered_texture(neural_raw_48k, n) * base_gate
        rms_tex = _rms(gated[wet_active])
        if rms_phys < 1.0e-8 or rms_tex < 1.0e-9:
            return None, 0.0, 0.0
        cap = 2.8 * rms_tex
        gated = cap * np.tanh(gated / max(cap, 1.0e-9))
        return gated, rms_phys, _rms(gated[wet_active])

    def blend(
        self,
        phys_mono_48k: np.ndarray,
        neural_raw_48k: np.ndarray,
        obs: CausalSceneObservation,
    ) -> np.ndarray:
        n = len(phys_mono_48k)
        if not _blendable(obs, n):
            return phys_mono_48k.copy()

        gate = _submerged_gate(obs, n)
        if gate is None:
            return phys_mono_48k.copy()
        base_gate, duck, wet_active = gate

        phys = phys_mono_48k.astype(np.float64, copy=True)
        gated, rms_phys_wet, rms_tex_wet = self._wet_levels(
            phys, neural_raw_48k, n, base_gate, wet_active)
        if gated is None:
            return phys_mono_48k.copy()
        # Calibrate on wet_active BEFORE the partial duck factors, so ducking
        # attenuates texture honestly and protected windows contribute nothing.
        rel_db = _relative_db(self.supplement_rel_db, obs)
        ratio = 10.0 ** (rel_db / 20.0) * rms_phys_wet / max(rms_tex_wet, 1e-12)
        wet = phys[wet_active] + (gated * ratio * duck)[wet_active]
        wet_mix = _limited_mix(wet, rms_phys_wet)

        # Dry and fully ducked samples stay bit-for-bit identical to the input.
        out = phys_mono_48k.copy()
        out[wet_active] = wet_mix.astype(phys_mono_48k.dtype)
        return out
