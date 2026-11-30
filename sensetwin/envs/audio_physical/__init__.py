"""Robot audio interactions (docs/02-tasks §17), enumerable without the stack."""

AUDIO_PHYSICAL_TASKS = {
    f"OSL-Audio{name}-Warp-v0": (
        f"tasks.audio_physical.cfg:{name}Cfg",
        "sensetwin.envs.audio_physical.env:AudioPhysicalEnv",
    )
    for name in ("Tap", "Place", "Slide", "Scrape")
}
AUDIO_PHYSICAL_TASKS["OSL-AudioTap-Warp-v0"] = (
    "sensetwin.envs.audio_physical.tap:TapCfg", "sensetwin.envs.audio_physical.tap:TapEnv"
)
AUDIO_PHYSICAL_TASKS["OSL-AudioPlace-Warp-v0"] = (
    "sensetwin.envs.audio_physical.place:PlaceCfg", "sensetwin.envs.audio_physical.place:PlaceEnv"
)


def register():
    import gymnasium as gym

    for task_id, (cfg, env) in AUDIO_PHYSICAL_TASKS.items():
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point=env,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": cfg},
            )
    return tuple(AUDIO_PHYSICAL_TASKS)
