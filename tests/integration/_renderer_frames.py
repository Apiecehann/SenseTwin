"""Render-only image warmup for integration checks (docs/11-recording §9)."""

def warm_frames(env, views):
    """Let progressive RTX frames settle without advancing physical state."""
    from tools.replay_render_scene import _draw_frames

    sensors = {view: env.scene[f"camera_{view}"] for view in views}
    types = {view: tuple(sensor.cfg.data_types) for view, sensor in sensors.items()}
    before = env.scene.sim.get_physics_step_count()
    for _ in range(64):
        _draw_frames(env, sensors, types)
    assert env.scene.sim.get_physics_step_count() == before
