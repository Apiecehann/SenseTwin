"""Linear structural evolution under prescribed support motion."""

from dataclasses import dataclass

import numpy as np

from ..string_mesh import array, require


@dataclass(frozen=True)
class Response:
    """Absolute component motion and loads on anchors at one instant."""

    displacement: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    modal_acceleration: np.ndarray
    wrenches: dict[str, np.ndarray]
    input_power_w: float


@dataclass(frozen=True)
class Step:
    """New modal coordinates and work supplied by prescribed motion."""

    displacement: np.ndarray
    velocity: np.ndarray
    midpoint: Response
    input_work_j: float


def _drives(ref, drives):
    samples = {} if drives is None else drives
    required = {s.anchor for s in ref.supports if s.driven}
    require(required == set(samples), "missing or extra prescribed motion")
    return {key: array(samples[key], (3, 6)) for key in required}


def _motion(trace, samples):
    if trace.driven:
        return samples[trace.anchor] @ trace.wrench
    return np.zeros((3, len(trace.rows)))


def support_wrenches(ref, residual, q, v, samples):
    loads = ref.reactions @ residual
    result = {}
    for trace in ref.supports:
        if trace.fixed:
            size = len(trace.rows)
            force, loads = loads[:size], loads[size:]
        else:
            x, u, _ = _motion(trace, samples)
            force = trace.stiffness * (trace.rows @ q - trace.target - x)
            force += trace.damping * (trace.rows @ v - u)
        wrench = result.setdefault(trace.anchor, np.zeros(6))
        wrench += trace.wrench @ force
    return result


def _lift(ref, samples):
    targets = np.zeros((3, len(ref.targets)))
    start = len(ref.targets) - len(ref.reactions)
    index = start
    for trace in ref.supports:
        if trace.fixed:
            stop = index + len(trace.rows)
            targets[:, index:stop] = _motion(trace, samples)
            index = stop
    lift = targets[:, start:] @ ref.reactions
    require(np.allclose(lift @ ref.constraints.T, targets,
                        atol=1e-12, rtol=1e-10),
            "inconsistent prescribed motion")
    return lift


def _drive_force(ref, samples):
    force = np.zeros_like(ref.equilibrium)
    for trace in ref.supports:
        if not trace.fixed:
            x, v, _ = _motion(trace, samples)
            force += trace.rows.T @ (trace.stiffness*x + trace.damping*v)
    return force


def _stage(ref, modes, x, u, applied, samples):
    q, v, a = _lift(ref, samples)
    q += modes @ x
    v += modes @ u
    f = array(applied, ref.equilibrium.shape) + ref.preload
    f += _drive_force(ref, samples)
    f -= ref.stiffness @ q + ref.damping @ v + ref.mass @ a
    return ref.equilibrium + q, v, a, f


def _response(ref, modes, stage, samples):
    q, v, a, f = stage
    acceleration = modes.T @ f
    free = modes @ acceleration
    residual = f - ref.mass @ free
    wrenches = support_wrenches(ref, residual, q, v, samples)
    power = -sum(wrenches[k] @ sample[1] for k, sample in samples.items())
    return Response(q, v, a + free, acceleration, wrenches, float(power))


def _state(ref, displacement, velocity):
    modes = ref.motion_modes
    width = (modes.shape[1],)
    return modes, array(displacement, width), array(velocity, width)


def response(ref, displacement, velocity, applied, drives):
    modes, x, u = _state(ref, displacement, velocity)
    samples = _drives(ref, drives)
    stage = _stage(ref, modes, x, u, applied, samples)
    return _response(ref, modes, stage, samples)


def advance(ref, displacement, velocity, applied, drives, dt):
    require(np.isfinite(dt) and dt > 0, "expected positive time step")
    modes, x, u = _state(ref, displacement, velocity)
    samples = _drives(ref, drives)
    h = dt / 2
    stage = _stage(ref, modes, x + h*u, u, applied, samples)
    impedance = h * (ref.damping + h * ref.stiffness)
    lhs = np.eye(len(u)) + modes.T @ impedance @ modes
    change = np.linalg.solve(lhs, h * (modes.T @ stage[-1]))
    mid_v = u + change
    mid_q = x + h * mid_v
    stage = _stage(ref, modes, mid_q, mid_v, applied, samples)
    mid = _response(ref, modes, stage, samples)
    return Step(x + dt*mid_v, u + 2*change, mid, dt*mid.input_power_w)
