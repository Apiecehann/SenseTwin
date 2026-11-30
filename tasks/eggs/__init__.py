EGGS_TASKS = {
    "OSL-EggCarton-Warp-v0": (
        "tasks.eggs.cfg:EggCartonCfg",
        "tasks.eggs.env:EggCartonEnv",
    )
}


def register():
    import gymnasium as gym

    for task_id, (cfg, env) in EGGS_TASKS.items():
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point=env,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": cfg},
            )
    return tuple(EGGS_TASKS)
