"""Independent dense coefficient checks for a compiled driven graph."""

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import SR

DT = 1 / SR


def parameters(b, u):
    ports = [(np.asarray(a.trace), *a.state.reaction(DT)) for a in b.loads]
    z = np.zeros((b.mesh.modes, b.mesh.modes))
    for trace, _, impedance in ports:
        z += trace.T @ impedance @ trace
    pick = b.pick
    blade = (pick.radius_m, pick.stiffness_n_m, pick.friction,
             pick.slip_m_s, pick.progressive_m, pick.damping_s_m)
    node = b.node[:, :len(u)] @ u
    return np.concatenate((node, z, blade, *_air(b, ports)), axis=None)


def _air(b, ports):
    cavity, exterior = (load.state for load in b.loads)
    phase, gain = cavity._rotation(DT)
    modes = cavity.modes
    transform = modes.area_m2[:, None] * modes.pressure
    coupling = (transform * gain).T @ ports[0][0]
    half_k = (DT / 2) * exterior._w**2
    denom = 1 + (DT / 2) * (exterior._d + half_k)
    trace, _, impedance = ports[1]
    return (phase.real, phase.imag, coupling, trace, impedance,
            exterior._b, half_k, denom, (DT / 2) / denom, exterior._d)


def coordinates(b):
    cavity, exterior = (load.state for load in b.loads)
    return (b.q, b.v, b.tip, cavity._x.real, cavity._x.imag,
            exterior._x, exterior._v)
