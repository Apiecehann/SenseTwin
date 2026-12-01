"""Deformable cloth, elastomer, snap, peel, and tear physical-acoustic tasks."""
from __future__ import annotations

NAMES = (
    "Wipe",
    "SheetRub",
    "SheetFold",
    "SheetCrumple",
    "SheetDrag",
    "SoftCompress",
    "SoftStretch",
    "SoftTwist",
    "Latch",
    "Peel",
    "Tear",
)
AUDIO_SOFT_TASKS = {
    f"SenseTwin-Sonic-{name}-v0": (
        f"sensetwin.envs.audio_soft.cfg:{name}Cfg",
        "sensetwin.envs.audio_soft.env:SoftEnv",
    )
    for name in NAMES
}


def register():
    import gymnasium as gym

    for task_id, (cfg, env) in AUDIO_SOFT_TASKS.items():
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point=env,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": cfg},
            )
    return tuple(AUDIO_SOFT_TASKS)
