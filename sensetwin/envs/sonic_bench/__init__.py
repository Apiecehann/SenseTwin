"""SenseTwin-SonicBench: 91 physical-acoustic scenes (348 controlled physical variants) across P1-P7."""
from __future__ import annotations

from sensetwin.envs.sonic_bench.catalog import (
    SONIC_FAMILIES,
    SONIC_VARIANTS,
    SonicSceneSpec,
    SonicVariantSpec,
    all_sonic_scenes,
    get_sonic_scene,
    load_sonic_driver,
    sonic_scenes_by_family,
)
from sensetwin.envs.sonic_bench.evaluator import evaluate_sonic_bench, evaluate_sonic_scene
from sensetwin.envs.sonic_bench.synthesizer import (
    compute_log_mel_64,
    save_wav_pcm16,
    synthesize_sonic_variant,
)

__all__ = [
    "SONIC_FAMILIES",
    "SONIC_VARIANTS",
    "SonicSceneSpec",
    "SonicVariantSpec",
    "all_sonic_scenes",
    "get_sonic_scene",
    "load_sonic_driver",
    "sonic_scenes_by_family",
    "synthesize_sonic_variant",
    "compute_log_mel_64",
    "save_wav_pcm16",
    "evaluate_sonic_scene",
    "evaluate_sonic_bench",
]
