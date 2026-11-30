"""Thread advance, released retention and removal (docs/02-tasks §15)."""

THREAD_TASKS = {
    "OSL-ThreadCycle-Warp-v0": (
        "tasks.thread.cfg:ThreadCycleCfg",
        "tasks.thread.env:ThreadCycleEnv",
    ),
}


def register():
    import gymnasium as gym

    for task_id, (cfg, env) in THREAD_TASKS.items():
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point=env,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": cfg},
            )
    return tuple(THREAD_TASKS)
