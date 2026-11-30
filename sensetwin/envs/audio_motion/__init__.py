"""Rigid audio motion variants, enumerable without loading the simulator."""

AUDIO_MOTION_TASKS = {
    f"OSL-Audio{name}-Warp-v0": (
        f"tasks.audio_motion.cfg:{name}Cfg",
        "sensetwin.envs.audio_motion.env:MotionEnv",
    )
    for name in ("Collide", "Roll", "RollRamp", "Bounce", "Spin")
}
AUDIO_MOTION_TASKS["OSL-AudioCollide-Warp-v0"] = (
    "sensetwin.envs.audio_motion.collide:CollideCfg", "sensetwin.envs.audio_motion.collide:CollideEnv"
)


def register():
    import gymnasium as gym

    for name, (cfg, env) in AUDIO_MOTION_TASKS.items():
        if name not in gym.registry:
            gym.register(
                id=name,
                entry_point=env,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": cfg},
            )
    return tuple(AUDIO_MOTION_TASKS)
