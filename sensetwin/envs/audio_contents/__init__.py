"""Robot-operated vessels and their physical contents."""

NAMES = ("Pour", "Fill", "Stir", "Slosh", "Shake", "GranularPour")
AUDIO_CONTENTS_TASKS = {
    f"OSL-Audio{name}-Warp-v0": (
        f"tasks.audio_contents.cfg:{name}Cfg",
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
