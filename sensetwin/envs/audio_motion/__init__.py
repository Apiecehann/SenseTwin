"""Rigid physical-acoustic motion interactions (Collide, Roll, RollRamp, Bounce, Spin)."""
from __future__ import annotations

AUDIO_MOTION_TASKS = {
    f"SenseTwin-Sonic-{name}-v0": (
        f"sensetwin.envs.audio_motion.cfg:{name}Cfg",
        "sensetwin.envs.audio_motion.env:MotionEnv",
    )
    for name in ("Collide", "Roll", "RollRamp", "Bounce", "Spin")
}
AUDIO_MOTION_TASKS["SenseTwin-Sonic-Collide-v0"] = (
    "sensetwin.envs.audio_motion.collide:CollideCfg",
    "sensetwin.envs.audio_motion.collide:CollideEnv",
)


def register():
    import gymnasium as gym

    for task_id, (cfg, env) in AUDIO_MOTION_TASKS.items():
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point=env,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": cfg},
            )
    return tuple(AUDIO_MOTION_TASKS)
