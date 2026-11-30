"""Planar block pushing task."""
PUSH_TASKS = {
    "SenseTwin-PushBlock-v0": ("sensetwin.envs.push.cfg:PushCfg", "sensetwin.envs.push.env:PushEnv"),
}

def register():
    import gymnasium as gym
    for task_id, (cfg, env) in PUSH_TASKS.items():
        if task_id not in gym.registry:
            gym.register(id=task_id, entry_point=env, disable_env_checker=True, kwargs={"env_cfg_entry_point": cfg})
    return tuple(PUSH_TASKS)
