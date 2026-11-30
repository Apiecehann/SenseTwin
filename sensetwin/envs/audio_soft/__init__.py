"""Robot deformable tasks; declarations do not import the simulator."""

NAMES = (
    "Wipe",
    "SheetRub",
    "SheetFold",
    "SheetCrumple",
    "SheetDrag",
    "SoftCompress",
    "SoftStretch",
    "SoftTwist",
    "Latch",
    "Peel",
    "Tear",
)
AUDIO_SOFT_TASKS = {
    f"OSL-Audio{name}-Warp-v0": (
        f"tasks.audio_soft.cfg:{name}Cfg",
        "sensetwin.envs.audio_soft.env:SoftEnv",
    )
    for name in NAMES
}


def register():
    import gymnasium as gym

    for task_id, (cfg, env) in AUDIO_SOFT_TASKS.items():
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point=env,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": cfg},
            )
    return tuple(AUDIO_SOFT_TASKS)
