"""Vessel fluid and granular contents physical-acoustic tasks."""
from __future__ import annotations

NAMES = ("Pour", "Fill", "Stir", "Slosh", "Shake", "GranularPour")
AUDIO_CONTENTS_TASKS = {
    f"SenseTwin-Sonic-{name}-v0": (
        f"sensetwin.envs.audio_contents.cfg:{name}Cfg",
        "sensetwin.envs.audio_contents.env:ContentsEnv",
    )
    for name in NAMES
}


def register():
    import gymnasium as gym

    for task_id, (cfg, env) in AUDIO_CONTENTS_TASKS.items():
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point=env,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": cfg},
            )
    return tuple(AUDIO_CONTENTS_TASKS)
