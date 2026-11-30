"""Contact pushing task (docs/02-tasks §15)."""

PUSH_TASKS = {
    "OSL-PushBlock-Warp-v0": ("tasks.push.cfg:PushCfg", "tasks.push.env:PushEnv"),
    "OSL-AudioPush-Warp-v0": ("tasks.push.audio:AudioPushCfg", "tasks.push.audio:AudioPushEnv"),
}


def register():
    import gymnasium as gym

    for task_id, (cfg, env) in PUSH_TASKS.items():
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point=env,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": cfg},
            )
    return tuple(PUSH_TASKS)
