"""Threaded nut/bolt mating task."""
THREAD_TASKS = {
    "SenseTwin-ThreadCycle-v0": ("sensetwin.envs.thread.cfg:ThreadCycleCfg", "sensetwin.envs.thread.env:ThreadCycleEnv"),
}

def register():
    import gymnasium as gym
    for task_id, (cfg, env) in THREAD_TASKS.items():
        if task_id not in gym.registry:
            gym.register(id=task_id, entry_point=env, disable_env_checker=True, kwargs={"env_cfg_entry_point": cfg})
    return tuple(THREAD_TASKS)
