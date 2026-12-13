"""Causal audio synthesis helpers for Sim2Real Bench collection."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from sensetwin.paths import REPO_ROOT
from sensetwin.envs.sim2real_bench.collector_audio_fallback import (
    analytic_audio,
    overlay_pitched_plucks,
)
from sensetwin.envs.sim2real_bench.collector_audio_mel import (
    waveform_to_causal_logmel,
)

WS_ROOT = Path(
    os.environ.get(
        "WORLDSONUS_ROOT",
        str(REPO_ROOT / "third-party" / "worldsonus-physics"),
    )
)
MAPPER_ROOT = Path(
    os.environ.get(
        "PHYSICAL_MAPPER_ROOT",
        str(REPO_ROOT / "third-party" / "physical-mapper"),
    )
)
if WS_ROOT.is_dir() and str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))


def synthesize_fast_audio_mel(
    audio_meta,
    times: np.ndarray,
    forces: np.ndarray,
    speeds: np.ndarray,
    activities: np.ndarray,
    impulses: list[tuple[float, float, str]],
    duration_s: float,
    total_steps: int,
    seed: int,
) -> np.ndarray:
    """Synthesizes the collector's causal WorldSonus Log-Mel driver."""
    available = _worldsonus_available()
    if not available:
        return analytic_audio(
            audio_meta,
            times,
            forces,
            speeds,
            activities,
            impulses,
            duration_s,
            total_steps,
            seed,
        )
    return _synthesize_world(
        audio_meta,
        times,
        forces,
        speeds,
        activities,
        impulses,
        duration_s,
        total_steps,
        seed,
    )


def _worldsonus_available() -> bool:
    try:
        from worldsonus.physical_synthesis import SR

        del SR
        return MAPPER_ROOT.is_dir()
    except Exception:
        return False


def _synthesize_world(
    audio_meta,
    times: np.ndarray,
    forces: np.ndarray,
    speeds: np.ndarray,
    activities: np.ndarray,
    impulses: list[tuple[float, float, str]],
    duration_s: float,
    total_steps: int,
    seed: int,
) -> np.ndarray:
    from worldsonus.physical_synthesis import (
        SR,
        PhysicalSynthesizer,
        SynthesisConfig,
        causal_hold,
        impulse_train,
    )

    chunks = (int(round(duration_s * SR)) + 4799) // 4800
    count = chunks * 4800
    sample_times = np.arange(count, dtype=np.float64) / float(SR)
    held_force = causal_hold(
        times,
        forces,
        sample_times,
        end_time=duration_s,
    )
    held_speed = causal_hold(
        times,
        speeds,
        sample_times,
        end_time=duration_s,
    )
    held_activity = causal_hold(
        times,
        activities,
        sample_times,
        end_time=duration_s,
    )
    inputs = np.zeros((count, 4), dtype=np.float64)
    inputs[:, 0] = np.where(held_activity > 0.05, held_force, 0.0)
    inputs[:, 1] = np.where(held_activity > 0.05, held_speed, 0.0)
    inputs[:, 2] = held_activity
    inputs[:, 3] = 0.0002
    event_train = impulse_train(_valid_impulses(impulses, duration_s), count)
    synth = PhysicalSynthesizer(
        MAPPER_ROOT,
        SynthesisConfig(
            material=audio_meta.material,
            mechanism=audio_meta.mechanism,
            seed=int(seed),
            mass_kg=float(audio_meta.mass_kg),
            damping_scale=float(audio_meta.damping_scale),
            source_gain=1.2,
            shaker_preset=int(audio_meta.shaker_preset),
            texture_cutoff_hz=float(audio_meta.texture_cutoff_hz),
        ),
    )
    try:
        wave = np.concatenate(
            [
                synth.push(
                    event_train[index : index + 4800],
                    inputs[index : index + 4800],
                )
                for index in range(0, count, 4800)
            ]
        )
    finally:
        synth.close()
    wave_f64 = np.asarray(wave, dtype=np.float64).copy()
    overlay_pitched_plucks(wave_f64, impulses, sr=SR)
    return waveform_to_causal_logmel(wave_f64.astype(np.float32), total_steps, sr=SR)


def _valid_impulses(
    impulses: list[tuple[float, float, str]],
    duration_s: float,
) -> list[tuple[float, float]]:
    return [
        (float(time_s), float(energy))
        for time_s, energy, _ in impulses
        if 0.0 <= time_s < duration_s and energy > 0.0
    ]
