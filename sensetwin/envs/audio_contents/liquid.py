"""Existing implicit MPM material driven by measured robot-boundary motion.

This initial adapter is one-way (tasks §17.7); it does not apply fluid reaction
wrenches to the robot. No prescribed robot trajectories or audio model live here.
"""

import numpy as np
import warp as wp
from sensetwin.sim.backends import ModelBuilder, ParticleFlags, SolverImplicitMPM
from sensetwin.envs.pour_audio.fluid import add_container
from sensetwin.content.audio_geometry.contents import funnel_panels

MAX_CONTENT_PARTICLES = 1024


class LiquidContents:
    def __init__(self, mode, pose, device):
        self.mode = mode
        self.substeps = 20
        self.dt = 1 / (30 * self.substeps)
        builder = ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)
        body = builder.add_body(
            xform=wp.transform(pose[:3], pose[3:]),
            label="measured_robot_boundary",
            is_kinematic=True,
        )
        if mode == "stir":
            builder.add_shape_box(
                body=body,
                hx=0.0175,
                hy=0.0175,
                hz=0.07,
                cfg=ModelBuilder.ShapeConfig(density=0.0, mu=0.0),
            )
        else:
            add_container(
                builder, body, (0.0, 0.0, -0.037), 0.025, 0.025, 0.077, wall=0.006
            )
        add_container(builder, -1, (0.5, 0.1, 0.007), 0.09, 0.09, 0.077, wall=0.006)
        if mode == "fill":
            for center, half, rotation in funnel_panels():
                builder.add_shape_box(
                    body=-1,
                    xform=wp.transform(wp.vec3(*center), wp.quat(*rotation)),
                    hx=half[0],
                    hy=half[1],
                    hz=half[2],
                    cfg=ModelBuilder.ShapeConfig(density=0.0, mu=0.0),
                )
        builder.add_ground_plane(height=-0.006)
        spacing = 0.009 if mode == "stir" else 0.006
        if mode == "stir":
            lo = np.array((0.4325, 0.0325, 0.009))
            dims = (16, 16, 4)
        else:
            lo = pose[:3] + np.array((-0.018, -0.018, -0.03))
            dims = (6, 6, 7)
        self.mass = 998.0 * spacing**3
        builder.add_particle_grid(
            pos=wp.vec3(*lo),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=dims[0],
            dim_y=dims[1],
            dim_z=dims[2],
            cell_x=spacing,
            cell_y=spacing,
            cell_z=spacing,
            mass=self.mass,
            jitter=0.0,
            radius_mean=spacing / 2,
            flags=ParticleFlags.ACTIVE,
        )
        points = np.asarray(builder.particle_q, dtype=np.float32)
        self.initial_base = points.copy()
        points += np.random.uniform(-0.001, 0.001, points.shape)
        builder.particle_q = points.tolist()
        self.initial = points.copy()
        self.count = len(points)
        if self.count > MAX_CONTENT_PARTICLES:
            raise ValueError("liquid particle capacity exceeded")
        self.model = builder.finalize(device=device)
        self.model.set_gravity((0.0, 0.0, -9.81))
        self.model.mpm.friction.fill_(0.0)
        self.model.mpm.tensile_yield_ratio.fill_(1.0)
        self.model.mpm.viscosity.fill_(0.0)
        config = SolverImplicitMPM.Config()
        config.voxel_size = 2 * spacing
        config.max_iterations = 50
        config.tolerance = 1e-6
        config.warmstart_mode = "particles"
        config.strain_basis = "P0"
        config.collider_basis = "pic"
        config.velocity_basis = "Q1"
        self.solver = SolverImplicitMPM(self.model, config=config)
        self.state, self.output = self.model.state(), self.model.state()
        self.state.mpm.particle_Jp.fill_(1.0)
        self.previous = np.asarray(pose, dtype=np.float32).copy()

    def reset(self, pose):
        # Reset all MPM constitutive state, not just point locations.
        self.state, self.output = self.model.state(), self.model.state()
        self.state.mpm.particle_Jp.fill_(1.0)
        self.state.particle_q.assign(
            (
                self.initial_base
                + np.random.uniform(-0.001, 0.001, self.initial_base.shape)
            ).astype(np.float32)
        )
        self.state.body_q.assign(np.asarray(pose, dtype=np.float32)[None])
        self.previous = np.asarray(pose, dtype=np.float32).copy()

    def advance(self, pose, velocity):
        pose = np.asarray(pose, dtype=np.float32)
        end = pose.copy()
        if np.dot(self.previous[3:], end[3:]) < 0:
            end[3:] *= -1
        for step in range(self.substeps):
            a = self.previous + (end - self.previous) * (step / self.substeps)
            b = self.previous + (end - self.previous) * ((step + 1) / self.substeps)
            a[3:] /= np.linalg.norm(a[3:])
            b[3:] /= np.linalg.norm(b[3:])
            self.state.body_q.assign(a[None])
            v = np.asarray(velocity, dtype=np.float32).copy()
            v[:3] = (end[:3] - self.previous[:3]) * 30
            self.state.body_qd.assign(v[None])
            self.output.body_q.assign(a[None])
            self.output.body_qd.assign(v[None])
            self.solver.step(self.state, self.output, None, None, self.dt)
            self.solver.project_outside(self.output, self.output, self.dt)
            self.output.body_q.assign(b[None])
            self.state, self.output = self.output, self.state
        self.previous = end
        return self.state.particle_q.numpy(), self.state.particle_qd.numpy()


def particle_mesh(points, radius=0.003):
    """Explicit particle view, without inventing a smooth liquid surface."""
    axes = np.array(
        ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)),
        dtype=np.float32,
    )
    faces = np.array(
        (
            (0, 2, 4),
            (2, 1, 4),
            (1, 3, 4),
            (3, 0, 4),
            (2, 0, 5),
            (1, 2, 5),
            (3, 1, 5),
            (0, 3, 5),
        ),
        dtype=np.int32,
    )
    return (np.asarray(points)[:, None, :] + radius * axes).reshape(-1, 3), (
        faces[None] + 6 * np.arange(len(points))[:, None, None]
    ).reshape(-1, 3)
