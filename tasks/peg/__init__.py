"""Round peg insertion task (docs/02-tasks §15)."""

PEG_TASKS = {
    "OSL-PegInsert-Warp-v0": ("tasks.peg.cfg:PegCfg", "tasks.peg.env:PegEnv"),
}


def register():
    import gymnasium as gym

    for task_id, (cfg, env) in PEG_TASKS.items():
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point=env,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": cfg},
            )
    return tuple(PEG_TASKS)
