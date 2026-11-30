"""Light-bulb socket seating task."""
BULB_TASKS = {
    "SenseTwin-Bulb-v0": ("sensetwin.envs.bulb.cfg:BulbCfg", "sensetwin.envs.bulb.env:BulbEnv"),
}

def register():
    import gymnasium as gym
    for task_id, (cfg, env) in BULB_TASKS.items():
        if task_id not in gym.registry:
            gym.register(id=task_id, entry_point=env, disable_env_checker=True, kwargs={"env_cfg_entry_point": cfg})
    return tuple(BULB_TASKS)
