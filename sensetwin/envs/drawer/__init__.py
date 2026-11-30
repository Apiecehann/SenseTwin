"""Articulated prismatic drawer open/close task."""
DRAWER_TASKS = {
    "SenseTwin-DrawerCycle-v0": ("sensetwin.envs.drawer.cfg:DrawerCfg", "sensetwin.envs.drawer.env:DrawerEnv"),
}

def register():
    import gymnasium as gym
    for task_id, (cfg, env) in DRAWER_TASKS.items():
        if task_id not in gym.registry:
            gym.register(id=task_id, entry_point=env, disable_env_checker=True, kwargs={"env_cfg_entry_point": cfg})
    return tuple(DRAWER_TASKS)
