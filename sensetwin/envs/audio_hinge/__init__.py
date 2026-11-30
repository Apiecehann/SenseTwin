"""Revolute hinge door arc manipulation task."""
AUDIO_HINGE_TASKS = {
    "SenseTwin-HingeDoor-v0": ("sensetwin.envs.audio_hinge.cfg:HingeCfg", "sensetwin.envs.audio_hinge.env:HingeEnv"),
}

def register():
    import gymnasium as gym
    for task_id, (cfg, env) in AUDIO_HINGE_TASKS.items():
        if task_id not in gym.registry:
            gym.register(id=task_id, entry_point=env, disable_env_checker=True, kwargs={"env_cfg_entry_point": cfg})
    return tuple(AUDIO_HINGE_TASKS)
