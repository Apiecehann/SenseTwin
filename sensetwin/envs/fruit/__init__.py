"""Compliant fruit slicing task."""
FRUIT_TASKS = {
    "SenseTwin-SliceFruit-v0": ("sensetwin.envs.fruit.cfg:SliceFruitCfg", "sensetwin.envs.fruit.env:SliceFruitEnv"),
}

def register():
    import gymnasium as gym
    for task_id, (cfg, env) in FRUIT_TASKS.items():
        if task_id not in gym.registry:
            gym.register(id=task_id, entry_point=env, disable_env_checker=True, kwargs={"env_cfg_entry_point": cfg})
    return tuple(FRUIT_TASKS)
