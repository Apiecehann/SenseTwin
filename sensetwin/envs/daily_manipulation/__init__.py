"""Daily household manipulation tasks (HangMug, ObstaclePickPlace, ClothFold)."""
DAILY_TASKS = {
    "SenseTwin-HangMug-v0": ("sensetwin.envs.daily_manipulation.rigid_cfg:MugCfg", "sensetwin.envs.daily_manipulation.rigid_env:DailyEnv"),
    "SenseTwin-ObstaclePickPlace-v0": ("sensetwin.envs.daily_manipulation.rigid_cfg:PickPlaceCfg", "sensetwin.envs.daily_manipulation.rigid_env:DailyEnv"),
    "SenseTwin-ClothFold-v0": ("sensetwin.envs.daily_manipulation.cloth:ClothCfg", "sensetwin.envs.daily_manipulation.cloth:ClothEnv"),
}

def register():
    import gymnasium as gym
    for task_id, (cfg, env) in DAILY_TASKS.items():
        if task_id not in gym.registry:
            gym.register(id=task_id, entry_point=env, disable_env_checker=True, kwargs={"env_cfg_entry_point": cfg})
    return tuple(DAILY_TASKS)
