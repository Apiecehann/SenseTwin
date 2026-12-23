"""Independent analytical checks of the frozen pole and history integrals."""

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.continuous_string import (
    Fields, Material, propagation,
)

from tests.sensors.pbr_engine.string_reference_case import (
    EA, EI, K, L, M, MU, NORMAL, RATE, T,
)
from tests.sensors.pbr_engine.string_reference_linear import (
    dalembert, free, green, omega,
)


def poles(n, tension=T, bending=EI):
    law = Material(L, MU, tension, EA, bending, M, K, 0)
    patch = np.zeros(1), np.ones(1)
    fields = Fields(law, 1, n, patch, NORMAL)
    _, stiffness = fields.matrices(np.array([tension]))
    return fields.parts(stiffness)[0, 2]/fields.mass


def test_ideal_reflections():
    x = np.linspace(0., L, 107)
    t = .05841
    squared = poles(7, bending=0.)
    q, v = propagation.green(squared, np.array(t), 0.)
    k = np.arange(1, 8)*np.pi/L
    amplitude = 1/np.arange(1, 8)**2

    def profile(p):
        return np.sin(p[:, None]*k) @ amplitude

    result = np.sin(x[:, None]*k) @ (amplitude*v)
    np.testing.assert_allclose(result, dalembert(x, t, profile), atol=1e-12)
    np.testing.assert_allclose(v*v+squared*q*q, 1., atol=1e-14)


def transfer(n, x, source, s):
    k = np.arange(1, n+1)*np.pi/L
    shape = np.sin(k*x) * np.sin(k*source)
    return 2/(MU*L) * (shape @ (1/(s*s+poles(n))))


def test_laplace_point_green():
    args = .17, .38, 1600.
    target = green(*args)
    a = transfer(128, *args)
    b = transfer(256, *args)
    assert abs(b-target) < abs(a-target)
    np.testing.assert_allclose(b, target, rtol=2e-4)


def linear_map(tension):
    """Integrate the compensating linear load for two initial conditions."""
    nodes, _ = propagation.rule(6)
    squared = poles(17, tension)[-1:]
    flow = propagation.Propagator(squared, 0., 1/RATE, nodes)
    correction = squared-poles(17)[-1]
    resolvent = np.eye(len(nodes))-correction*flow.integral[:-1, :, 0]
    motion = []
    for start in np.eye(2):
        q, v = flow.free(*start)
        rhs = correction*np.linalg.solve(resolvent, q[:-1])
        motion.append([flow.forced(q, rhs)[-1, 0],
                       flow.velocities(v, rhs)[-1, 0]])
    return np.array(motion).T


def test_long_phase_across_forced_reference_changes():
    # Alternate two frozen tensions every sample for 10 seconds.
    period = linear_map(1.25*T) @ linear_map(.87*T)
    motion = np.linalg.matrix_power(period, 5*RATE)[:, 0]
    target = np.asarray(free(17, 10.))
    scaled = motion / [1., omega(17)]
    assert abs(scaled @ scaled-1) < 1e-9
    np.testing.assert_allclose(scaled, target/[1., omega(17)],
                               rtol=0., atol=1e-8)


def test_linear_drag_power():
    squared = poles(7)
    nodes, weights = propagation.rule(12)
    flow = propagation.Propagator(squared, 4., 1/RATE, nodes)
    q, v = flow.free(0., 1.)
    heat = 4.*weights @ (v[:-1]**2)/RATE
    assert np.all(heat > 0.)
    np.testing.assert_allclose((squared*q[-1]**2+v[-1]**2)/2+heat, .5,
                               rtol=1e-14)
