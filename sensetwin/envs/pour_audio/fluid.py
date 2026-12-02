"""Prescribed cup motion with Newton's water-like implicit MPM (docs/02-tasks §16)."""
from __future__ import annotations

import math
import numpy as np
import warp as wp

from sensetwin.sim.backends import ModelBuilder, Mesh, ParticleFlags, SolverImplicitMPM


def cup_pose(angle):
    """Rotation around the pouring lip: world pivot (0,0,0.22) m."""
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    position = np.array([0., 0., .22]) - rotation @ np.array([.03, 0., .10])
    return position, np.array([0., math.sin(angle/2), 0., math.cos(angle/2)])


def add_container(builder, body, center, hx, hy, height, wall=.008):
    """One watertight wall mesh, open cavity at the top; dimensions in m."""
    vertices, triangles = [], []
    for x, y, z in [(hx, hy, 0.), (hx, hy, height),
                    (hx+wall, hy+wall, -wall), (hx+wall, hy+wall, height)]:
        vertices.extend([(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)])

    def quad(a, b, c, d):
        triangles.extend([a, b, c, a, c, d])

    quad(0, 1, 2, 3)
    quad(8, 11, 10, 9)
    for i in range(4):
        j = (i+1) % 4
        quad(j, i, i+4, j+4)
        quad(i+8, j+8, j+12, i+12)
        quad(i+4, i+12, j+12, j+4)
    mesh = Mesh(np.asarray(vertices, dtype=np.float32), np.asarray(triangles, dtype=np.int32),
                compute_inertia=False, is_solid=False)
    builder.add_shape_mesh(body=body, mesh=mesh, xform=wp.transform(center, wp.quat_identity()),
                           cfg=ModelBuilder.ShapeConfig(density=0., mu=0.))


class PourFluid:
    """One kinematic cup and a receiving basin; particles are never scripted."""

    def __init__(self, *, device="cuda:0", dt=1/240, voxel_size=.01, seed=7):
        wp.init()
        self.dt, self.angle = dt, 0.
        self.receiver_center = np.array([.07, 0.])
        self.receiver_half = np.array([.13, .08])
        self.base_height = .012
        builder = ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)
        position, quaternion = cup_pose(0.)
        self.cup = builder.add_body(xform=wp.transform(position, quaternion),
                                    label="pouring_cup", is_kinematic=True)
        add_container(builder, self.cup, (0., 0., 0.), .03, .03, .10)
        add_container(builder, -1, (*self.receiver_center, 0.), *self.receiver_half, .08)
        builder.add_ground_plane(height=-.008)
        spacing = voxel_size/2
        self.particle_volume = spacing**3
        self.particle_mass = 998.*self.particle_volume

        def emit(lo, hi):
            dims = np.maximum(1, np.floor((np.array(hi)-lo)/spacing).astype(int))
            builder.add_particle_grid(pos=wp.vec3(np.array(lo)+spacing/2),
                rot=wp.quat_identity(), vel=wp.vec3(0.), dim_x=int(dims[0]),
                dim_y=int(dims[1]), dim_z=int(dims[2]), cell_x=spacing, cell_y=spacing,
                cell_z=spacing, mass=self.particle_mass, jitter=0.,
                radius_mean=spacing/2, flags=ParticleFlags.ACTIVE)
            return int(np.prod(dims))

        self.source_count = emit(position+[-.022, -.022, .007], position+[.022, .022, .065])
        self.pool_count = emit(np.array([-.045, -.065, .004]), np.array([.185, .065, self.base_height]))
        # Seeded stratified samples, as in Newton's water example, without its
        # internal hardcoded jitter seed. No sampling occurs during stepping.
        points = np.asarray(builder.particle_q)
        points += np.random.default_rng(seed).uniform(-spacing/2, spacing/2, points.shape)
        builder.particle_q = points.tolist()
        self.model = builder.finalize(device=device)
        self.model.set_gravity((0., 0., -9.81))
        self.model.mpm.friction.fill_(0.)
        self.model.mpm.tensile_yield_ratio.fill_(1.)
        self.model.mpm.viscosity.fill_(0.)
        config = SolverImplicitMPM.Config()
        config.voxel_size = voxel_size
        config.max_iterations = 50
        config.tolerance = 1e-6
        config.warmstart_mode = "particles"
        config.strain_basis = "P0"
        config.collider_basis = "pic"
        config.velocity_basis = "Q1"
        self.solver = SolverImplicitMPM(self.model, config=config)
        self.state = self.model.state()
        self.output = self.model.state()
        self.state.mpm.particle_Jp.fill_(1.)
        self.solver.project_outside(self.state, self.state, dt)

    def step(self, angle):
        angle = float(angle)
        if not math.isfinite(angle) or not 0 <= angle <= math.pi:
            raise ValueError("cup angle must be finite and in [0, pi] radians")
        position, quaternion = cup_pose(angle)
        speed = (angle-self.angle)/self.dt
        omega = np.array([0., speed, 0.])
        previous_position, _ = cup_pose(self.angle)
        linear = (position-previous_position)/self.dt
        # MPM's forward collider mode extrapolates from the START pose using qd.
        # Publishing the target pose here would move the collider one step ahead.
        self.state.body_qd.assign(np.array([[*linear, *omega]], dtype=np.float32))
        self.output.body_q.assign(self.state.body_q)
        self.output.body_qd.assign(self.state.body_qd)
        self.solver.step(self.state, self.output, None, None, self.dt)
        self.solver.project_outside(self.output, self.output, self.dt)
        self.output.body_q.assign(np.array([[*position, *quaternion]], dtype=np.float32))
        self.state, self.output = self.output, self.state
        self.angle = angle
        return self.state.particle_q.numpy(), self.state.particle_qd.numpy()
