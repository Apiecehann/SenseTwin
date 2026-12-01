"""Robot physical-acoustic contact interactions (Tap, Place, Slide, Scrape)."""
from __future__ import annotations

AUDIO_PHYSICAL_TASKS = {
    f"SenseTwin-Sonic-{name}-v0": (
        f"sensetwin.envs.audio_physical.cfg:{name}Cfg",
        "sensetwin.envs.audio_physical.env:AudioPhysicalEnv",
    )
    for name in ("Tap", "Place", "Slide", "Scrape")
}
AUDIO_PHYSICAL_TASKS["SenseTwin-Sonic-Tap-v0"] = (
    "sensetwin.envs.audio_physical.tap:TapCfg",
    "sensetwin.envs.audio_physical.tap:TapEnv",
)
AUDIO_PHYSICAL_TASKS["SenseTwin-Sonic-Place-v0"] = (
    "sensetwin.envs.audio_physical.place:PlaceCfg",
    "sensetwin.envs.audio_physical.place:PlaceEnv",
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
