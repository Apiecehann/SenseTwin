"""Check viscous loss against the analytic held-force velocity."""

import numpy as np
from scipy.integrate import quad

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.render.solved_modal import _operators


def _reference(phase, decay, state):
    displacement_speed, velocity, impulse_speed = state
    damped = np.sqrt(phase**2 - decay**2)
    slope = impulse_speed - phase * displacement_speed - decay * velocity

    def power(t):
        speed = velocity * np.cos(damped * t)
        speed += slope / damped * np.sin(damped * t)
        return 2 * decay * np.exp(-2 * decay * t) * speed**2

    return quad(power, 0., 1., epsabs=1e-13, epsrel=1e-13, limit=1024)[0]


def test_loss_resolves_multiple_cycles_per_hold():
    phase = np.array([.4, 22., 1857.])
    decay = np.array([.01, .2, 28.])
    state = np.array([.3, -.5, .8])
    _, loss = _operators(phase * SR, decay * SR, np.ones(3))
    expected = [_reference(w, d, state) for w, d in zip(phase, decay)]
    np.testing.assert_allclose(state @ loss @ state, expected, rtol=1e-11)
