"""The cantilever stays raised under gravity and rebounds after an end load."""

from types import SimpleNamespace as NS
import numpy as np
import pytest
import warp as wp


@pytest.mark.slow
def test_latch_gravity_load_and_release(monkeypatch):
    import newton
    import deps.newton_audio_soft as adapter
    from tasks.audio_soft.cfg import LatchCfg

    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("VBD cantilever regression requires CUDA")
    cfg = LatchCfg()
    builder = newton.ModelBuilder()
    builder.begin_world()
    builder.add_body(label="AudioSpecimen", is_kinematic=True)
    builder.end_world()
    monkeypatch.setattr(adapter, "resolve_symbol", lambda name: (NS(_builder=builder),))
    binding = adapter.SoftBinding.__new__(adapter.SoftBinding)
    binding.mode = "latch"
    binding.handles = [NS(deregister=lambda: None)]
    binding._build()
    model = builder.finalize(device="cuda:0")
    solver = newton.solvers.SolverVBD(
        model, iterations=cfg.sim.physics.solver_cfg.soft_solver_cfg.iterations
    )
    state, output = model.state(), model.state()
    tip = binding.rest[:, 1] < binding.rest[:, 1].min() + 0.002
    rest_height = binding.rest[tip, 2].mean()
    force = wp.zeros(binding.count, dtype=wp.vec3, device="cuda:0")
    # The same 1/6000 s substep as the coupled scene, without the robot.
    # External loading acts through force, never through particle pose edits.
    with wp.ScopedCapture(device="cuda:0") as capture:
        for _ in range(20):
            state.clear_forces()
            wp.copy(state.particle_f, force)
            solver.step(state, output, None, None, 1 / 6000)
            state, output = output, state

    def advance(steps, load):
        applied = np.zeros((binding.count, 3), dtype=np.float32)
        applied[tip, 2] = -load / tip.sum()
        force.assign(applied)
        for _ in range(steps // 20):
            wp.capture_launch(capture.graph)
        points = state.particle_q.numpy()
        assert np.isfinite(points).all()
        return rest_height - points[tip, 2].mean()

    assert abs(advance(6000, 0.0)) < 0.003
    assert advance(3000, 1.0) > 0.005
    advance(6000, 0.0)
    # Recovery must persist for the task's 0.5 s acceptance hold.
    for _ in range(15):
        assert abs(advance(200, 0.0)) < 0.003
