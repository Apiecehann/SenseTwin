"""Device-resident FP64 SDT LuGre contact and radiation recurrence."""
from __future__ import annotations

import warp as wp

from .lugre_warp_force import initial_energy, solve_force
from .lugre_warp_resonators import clip, dsp_body, isnormal_value
from .lugre_warp_setup import initialize_coefficients

_PI = wp.constant(wp.float64(3.141592653589793))


@wp.struct
class ContactState:
    z: wp.float64
    energy: wp.float64
    quasi_static: wp.float64
    hp_ic1: wp.float64
    hp_ic2: wp.float64


@wp.struct
class FrictionFrame:
    force: wp.float64
    z: wp.float64


@wp.struct
class RadiatedFrame:
    audio: wp.float64
    hp_ic1: wp.float64
    hp_ic2: wp.float64


@wp.func
def _signum(value: wp.float64) -> wp.int32:
    if value < wp.float64(0.0):
        return -1
    if value == wp.float64(0.0):
        return 0
    return 1


@wp.func
def _transition_alpha(z: wp.float64, zba: wp.float64,
                      zss: wp.float64) -> wp.float64:
    if wp.abs(z) < wp.abs(zss):
        phase = _PI * (z - wp.float64(0.5) * (zss + zba)) / (zss - zba)
        return wp.float64(0.5) + wp.float64(0.5) * wp.sin(phase)
    return wp.float64(1.0)


@wp.func
def _friction_alpha(v_sign: wp.int32, z_sign: wp.int32, z: wp.float64,
                    zba: wp.float64, zss: wp.float64) -> wp.float64:
    if v_sign != z_sign:
        return wp.float64(0.0)
    if wp.abs(z) < wp.abs(zba):
        return wp.float64(0.0)
    return _transition_alpha(z, zba, zss)


@wp.func
def _noise_term(v: wp.float64, normal: wp.float64) -> wp.float64:
    scale = wp.sqrt(wp.abs(v) * normal)
    if wp.isfinite(scale):
        return wp.float64(0.0)
    return wp.float64(wp.nan)


@wp.func
def _friction_frame(v: wp.float64, normal: wp.float64, z: wp.float64,
                    dt: wp.float64, vs: wp.float64, fs: wp.float64,
                    fc: wp.float64, kba: wp.float64, s0: wp.float64,
                    s1: wp.float64, s2: wp.float64) -> FrictionFrame:
    result = FrictionFrame()
    result.force = wp.float64(0.0)
    result.z = wp.float64(0.0)
    if normal <= wp.float64(0.0):
        return result
    ratio = v / vs
    sign = _signum(v)
    zss = wp.float64(sign) * (fc + (fs - fc) * wp.exp(-ratio * ratio)) / s0
    zba = wp.float64(sign) * kba * fc / s0
    alpha = _friction_alpha(sign, _signum(z), z, zba, zss)
    dz = v * (wp.float64(1.0) - alpha * z / zss)
    if not isnormal_value(dz):
        dz = wp.float64(0.0)
    result.force = s0 * z + s1 * dz + s2 * v + _noise_term(v, normal)
    result.z = z + dz * dt
    return result


@wp.func
def _set_guide_velocity(state: wp.array(dtype=wp.float64, ndim=2),
                        velocity: wp.float64, dt: wp.float64):
    state[0, 2] = velocity
    state[0, 1] = (velocity - state[0, 0] / dt) / (-wp.float64(1.0) / dt)


@wp.func
def _separate(state: wp.array(dtype=wp.float64, ndim=2),
              contact: ContactState, dt: wp.float64,
              coefficients: wp.array(dtype=wp.float64, ndim=2)
              ) -> ContactState:
    contact.quasi_static *= wp.float64(0.98)
    _set_guide_velocity(state, wp.float64(0.0), dt)
    normal = wp.float64(0.0)
    frame = _friction_frame(
        state[0, 2], normal, contact.z, dt, wp.float64(0.1),
        wp.float64(0.0), wp.float64(0.0), wp.float64(0.1),
        wp.float64(1000.0), wp.float64(10.0), wp.float64(10.0))
    h = initial_energy(state, coefficients)
    result = solve_force(frame.force, h, state, coefficients, dt)
    contact.z = frame.z
    contact.energy = result.energy
    return contact


@wp.func
def _body_velocity(state: wp.array(dtype=wp.float64, ndim=2),
                   coefficients: wp.array(dtype=wp.float64, ndim=2)
                   ) -> wp.float64:
    velocity = wp.float64(0.0)
    for mode in range(coefficients.shape[0] - 1):
        velocity += state[mode + 1, 2] * coefficients[mode + 1, 7]
    return velocity


@wp.func
def _apply_body_force(state: wp.array(dtype=wp.float64, ndim=2),
                      coefficients: wp.array(dtype=wp.float64, ndim=2),
                      force: wp.float64):
    total_gain = wp.float64(0.0)
    for mode in range(coefficients.shape[0] - 1):
        total_gain += coefficients[mode + 1, 7]
    for mode in range(coefficients.shape[0] - 1):
        distributed = force * coefficients[mode + 1, 7] / total_gain
        state[mode + 1, 3] += distributed


@wp.func
def _loaded(state: wp.array(dtype=wp.float64, ndim=2),
            contact: ContactState, dt: wp.float64,
            coefficients: wp.array(dtype=wp.float64, ndim=2),
            velocity: wp.float64, normal: wp.float64,
            params: wp.array(dtype=wp.float64, ndim=1)) -> ContactState:
    _set_guide_velocity(state, velocity, dt)
    fs = normal * params[3]
    fc = normal * params[4]
    relative = _body_velocity(state, coefficients) - state[0, 2]
    frame = _friction_frame(relative, normal, contact.z, dt, params[5], fs,
                            fc, params[6], params[7], params[8], params[9])
    h = initial_energy(state, coefficients)
    result = solve_force(frame.force, h, state, coefficients, dt)
    raw = result.force
    bounded = raw if wp.isfinite(raw) else wp.float64(0.0)
    cap = wp.float64(2.5) * params[2] * normal + wp.float64(0.5)
    force = clip(bounded, -cap, cap)
    alpha = params[1]
    contact.quasi_static += alpha * (force - contact.quasi_static)
    dynamic = force - contact.quasi_static
    _apply_body_force(state, coefficients, -dynamic)
    contact.z = frame.z
    contact.energy = result.energy
    return contact


@wp.func
def _radiated(state: wp.array(dtype=wp.float64, ndim=2),
              coefficients: wp.array(dtype=wp.float64, ndim=2),
              contact: ContactState) -> RadiatedFrame:
    result = RadiatedFrame()
    velocity = wp.float64(0.0)
    for mode in range(coefficients.shape[0] - 1):
        velocity += state[mode + 1, 2] * coefficients[mode + 1, 7]
    bounded = velocity if wp.isfinite(velocity) else wp.float64(0.0)
    v3 = bounded - contact.hp_ic2
    v1 = coefficients[0, 8] * contact.hp_ic1 + coefficients[0, 9] * v3
    v2 = (contact.hp_ic2 + coefficients[0, 9] * contact.hp_ic1
          + coefficients[0, 10] * v3)
    result.hp_ic1 = wp.float64(2.0) * v1 - contact.hp_ic1
    result.hp_ic2 = wp.float64(2.0) * v2 - contact.hp_ic2
    result.audio = bounded - v2
    return result


@wp.func
def _initial_scalar(values: wp.array(dtype=wp.float64, ndim=1),
                    index: wp.int32, has_initial: wp.bool) -> wp.float64:
    if has_initial:
        return values[index]
    return wp.float64(0.0)


@wp.func
def _initial_contact(values: wp.array(dtype=wp.float64, ndim=1),
                     has_initial: wp.bool) -> ContactState:
    contact = ContactState()
    contact.z = _initial_scalar(values, 0, has_initial)
    contact.energy = _initial_scalar(values, 1, has_initial)
    contact.quasi_static = _initial_scalar(values, 2, has_initial)
    contact.hp_ic1 = _initial_scalar(values, 3, has_initial)
    contact.hp_ic2 = _initial_scalar(values, 4, has_initial)
    return contact


@wp.func
def _restore_state(initial: wp.array(dtype=wp.float64, ndim=2),
                   state: wp.array(dtype=wp.float64, ndim=2),
                   has_initial: wp.bool):
    for row in range(state.shape[0]):
        for column in range(4):
            state[row, column] = _initial_scalar_2d(initial, row, column,
                                                     has_initial)


@wp.func
def _initial_scalar_2d(values: wp.array(dtype=wp.float64, ndim=2),
                       row: wp.int32, column: wp.int32,
                       has_initial: wp.bool) -> wp.float64:
    if has_initial:
        return values[row, column]
    return wp.float64(0.0)


@wp.func
def _advance_frame(state: wp.array(dtype=wp.float64, ndim=2),
                   contact: ContactState, dt: wp.float64,
                   coefficients: wp.array(dtype=wp.float64, ndim=2),
                   slip: wp.float64, normal: wp.float64,
                   params: wp.array(dtype=wp.float64, ndim=1)) -> ContactState:
    normal = wp.max(normal, wp.float64(0.0))
    if normal <= wp.float64(1.0e-7):
        return _separate(state, contact, dt, coefficients)
    return _loaded(state, contact, dt, coefficients, slip, normal, params)


@wp.kernel(enable_backward=False, module="unique",
           module_options={"fuse_fp": False})
def lugre_voice(
    slip_vel: wp.array(dtype=wp.float64, ndim=1),
    normal_force: wp.array(dtype=wp.float64, ndim=1),
    modes: wp.array(dtype=wp.float64, ndim=2),
    params: wp.array(dtype=wp.float64, ndim=1),
    initial_state: wp.array(dtype=wp.float64, ndim=2),
    initial_scalars: wp.array(dtype=wp.float64, ndim=1),
    audio: wp.array(dtype=wp.float64, ndim=1),
    state: wp.array(dtype=wp.float64, ndim=2),
    scalars: wp.array(dtype=wp.float64, ndim=1),
    coefficients: wp.array(dtype=wp.float64, ndim=2),
    has_initial: wp.bool,
    valid: wp.array(dtype=wp.bool, ndim=1),
):
    if not valid[0]:
        return
    initialize_coefficients(modes, coefficients, params)
    contact = _initial_contact(initial_scalars, has_initial)
    _restore_state(initial_state, state, has_initial)
    dt = wp.float64(1.0) / params[0]
    for sample in range(slip_vel.shape[0]):
        contact = _advance_frame(
            state, contact, dt, coefficients, slip_vel[sample],
            normal_force[sample], params)
        dsp_body(state, coefficients)
        radiated = _radiated(state, coefficients, contact)
        audio[sample] = radiated.audio
        contact.hp_ic1 = radiated.hp_ic1
        contact.hp_ic2 = radiated.hp_ic2
    scalars[0] = contact.z
    scalars[1] = contact.energy
    scalars[2] = contact.quasi_static
    scalars[3] = contact.hp_ic1
    scalars[4] = contact.hp_ic2
