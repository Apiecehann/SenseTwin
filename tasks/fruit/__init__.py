FRUIT_TASKS = {
    "OSL-SliceFruit-Warp-v0": (
        "tasks.fruit.cfg:SliceFruitCfg",
        "tasks.fruit.env:SliceFruitEnv",
    )
}


def register():
    import gymnasium as gym

    for name, (cfg, env) in FRUIT_TASKS.items():
        if name not in gym.registry:
            gym.register(
                id=name,
                entry_point=env,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": cfg},
            )
    return tuple(FRUIT_TASKS)
