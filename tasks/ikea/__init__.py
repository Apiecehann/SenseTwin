IKEA_TASKS = {
    "OSL-IkeaTable-Warp-v0": (
        "tasks.ikea.cfg:IkeaTableCfg",
        "tasks.ikea.env:IkeaTableEnv",
    )
}


def register():
    import gymnasium as gym

    for name, (cfg, env) in IKEA_TASKS.items():
        if name not in gym.registry:
            gym.register(
                id=name,
                entry_point=env,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": cfg},
            )
    return tuple(IKEA_TASKS)
