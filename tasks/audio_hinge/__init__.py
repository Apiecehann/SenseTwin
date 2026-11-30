"""Passive hinged panel declaration."""

AUDIO_HINGE_TASKS = {
    "OSL-AudioHinge-Warp-v0": (
        "tasks.audio_hinge.cfg:HingeCfg",
        "tasks.audio_hinge.env:HingeEnv",
    )
}


def register():
    import gymnasium as gym

    for task_id, (cfg, env) in AUDIO_HINGE_TASKS.items():
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point=env,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": cfg},
            )
    return tuple(AUDIO_HINGE_TASKS)
