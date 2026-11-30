"""Threaded light-bulb assembly (docs/02-tasks §14)."""

BULB_TASKS = {
    "OSL-Bulb-Warp-v0": ("tasks.bulb.cfg:BulbCfg", "tasks.bulb.env:BulbEnv"),
}


def register():
    import gymnasium as gym

    for task_id, (cfg, env) in BULB_TASKS.items():
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point=env,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": cfg},
            )
    return tuple(BULB_TASKS)
