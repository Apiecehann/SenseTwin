"""Daily manipulation registrations (docs/02-tasks §52)."""
DAILY_TASKS = {
    'OSL-ClothQuarterFold-Warp-v0': ('tasks.daily_manipulation.cloth:ClothCfg', 'tasks.daily_manipulation.cloth:ClothEnv'),
    'OSL-ChargerSocket-Warp-v0': ('tasks.daily_manipulation.rigid_cfg:ChargerCfg', 'tasks.daily_manipulation.rigid_env:DailyEnv'),
    'OSL-HangMug-Warp-v0': ('tasks.daily_manipulation.rigid_cfg:MugCfg', 'tasks.daily_manipulation.rigid_env:DailyEnv'),
    'OSL-ObstaclePickPlace-Warp-v0': ('tasks.daily_manipulation.rigid_cfg:PickPlaceCfg', 'tasks.daily_manipulation.rigid_env:DailyEnv'),
}

def register():
    import gymnasium as gym
    for task_id, (cfg, env) in DAILY_TASKS.items():
        if task_id not in gym.registry:
            gym.register(id=task_id, entry_point=env, disable_env_checker=True,
                         kwargs={'env_cfg_entry_point': cfg})
    return tuple(DAILY_TASKS)
