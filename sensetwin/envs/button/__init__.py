"""Spring-loaded button press task."""
BUTTON_TASKS = {
    "SenseTwin-SpringButton-v0": ("sensetwin.envs.button.cfg:ButtonCfg", "sensetwin.envs.button.env:ButtonEnv"),
}

def register():
    import gymnasium as gym
    for task_id, (cfg, env) in BUTTON_TASKS.items():
        if task_id not in gym.registry:
            gym.register(id=task_id, entry_point=env, disable_env_checker=True, kwargs={"env_cfg_entry_point": cfg})
    return tuple(BUTTON_TASKS)
