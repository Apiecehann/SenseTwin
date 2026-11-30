"""Multi-part table leg assembly task."""
IKEA_TASKS = {
    "SenseTwin-IkeaTable-v0": ("sensetwin.envs.ikea.cfg:IkeaTableCfg", "sensetwin.envs.ikea.env:IkeaTableEnv"),
}

def register():
    import gymnasium as gym
    for task_id, (cfg, env) in IKEA_TASKS.items():
        if task_id not in gym.registry:
            gym.register(id=task_id, entry_point=env, disable_env_checker=True, kwargs={"env_cfg_entry_point": cfg})
    return tuple(IKEA_TASKS)
