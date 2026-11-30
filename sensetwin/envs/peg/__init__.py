"""Peg-in-hole precision insertion task."""
PEG_TASKS = {
    "SenseTwin-PegInsert-v0": ("sensetwin.envs.peg.cfg:PegCfg", "sensetwin.envs.peg.env:PegEnv"),
}

def register():
    import gymnasium as gym
    for task_id, (cfg, env) in PEG_TASKS.items():
        if task_id not in gym.registry:
            gym.register(id=task_id, entry_point=env, disable_env_checker=True, kwargs={"env_cfg_entry_point": cfg})
    return tuple(PEG_TASKS)
