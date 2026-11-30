"""A falling bead must settle above the thin receiver floor, not tunnel through it."""

import numpy as np
import pytest
import warp as wp


@pytest.mark.slow
def test_granular_receiver_retains_a_freely_falling_bead():
    import newton
    from pxr import Usd, UsdGeom
    from deps.newton_materials import apply_materials
    from tasks.audio_contents.cfg import GranularPourCfg

    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("MJWarp receiver regression requires CUDA")
    cfg = GranularPourCfg()
    stage = Usd.Stage.Open(cfg.scene.support.spawn.usd_path)
    floor = stage.GetDefaultPrim().GetChild("base")
    half = np.array(floor.GetAttribute("xformOp:scale").Get())
    half *= float(UsdGeom.Cube(floor).GetSizeAttr().Get()) / 2
    offset = floor.GetAttribute("xformOp:translate").Get()
    receiver_position = cfg.scene.support.init_state.pos
    radius = cfg.scene.bead_00.spawn.radius
    mass = cfg.scene.bead_00.spawn.mass_props.mass
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.add_ground_plane(height=-0.005)
    receiver = builder.add_body(
        xform=wp.transform(receiver_position, wp.quat_identity()), is_kinematic=True
    )
    builder.add_shape_box(
        receiver,
        xform=wp.transform(tuple(offset), wp.quat_identity()),
        hx=float(half[0]),
        hy=float(half[1]),
        hz=float(half[2]),
        label="/World/envs/env_0/AudioSupport/base",
    )
    bead = builder.add_body(
        xform=wp.transform((0.478, 0.056, 0.18), wp.quat_identity())
    )
    builder.add_shape_sphere(
        bead,
        radius=radius,
        cfg=newton.ModelBuilder.ShapeConfig(density=mass / (4 / 3 * np.pi * radius**3)),
        label="/World/envs/env_0/AudioBead_00/geometry/mesh",
    )
    apply_materials(
        builder,
        {
            key: cfg.contact_materials[key]
            for key in ("*/AudioSupport/*", "*/AudioBead*/*")
        },
    )
    model = builder.finalize(device="cuda:0")
    solver = newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_contacts=False,
        iterations=cfg.sim.physics.solver_cfg.iterations,
        tolerance=1e-6,
        nconmax=64,
        njmax=128,
    )
    state, output, control = model.state(), model.state(), model.control()
    contacts = model.collide(state)
    with wp.ScopedCapture(device="cuda:0") as capture:
        for _ in range(20):
            state.clear_forces()
            model.collide(state, contacts)
            solver.step(state, output, control, contacts, 1 / 6000)
            state, output = output, state
    for _ in range(150):
        wp.capture_launch(capture.graph)
    pose = state.body_q.numpy()[bead]
    velocity = state.body_qd.numpy()[bead]
    expected_height = receiver_position[2] + offset[2] + half[2] + radius
    assert np.isfinite(pose).all() and np.isfinite(velocity).all()
    assert abs(pose[2] - expected_height) < 0.0005
    assert np.linalg.norm(velocity[:3]) < 0.01
