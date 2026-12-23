"""Device-resident FP64 SDT LuGre contact and radiation recurrence."""
from __future__ import annotations

import warp as wp

from .lugre_warp_force import _friction_frame, initial_energy, solve_force
from .lugre_warp_resonators import clip, dsp_body
from .lugre_warp_setup import initialize_coefficients
from .lugre_warp_rate import prepare_rate, prepare_receiver, receive


@wp.struct
class ContactState:
    z: wp.float64
    energy: wp.float64
    quasi_static: wp.float64
    hp_ic1: wp.float64
    hp_ic2: wp.float64


@wp.struct
class RadiatedFrame:
    audio: wp.float64
    hp_ic1: wp.float64
    hp_ic2: wp.float64


@wp.func
def _set_guide_velocity(state: wp.array(dtype=wp.float64, ndim=2),
                        velocity: wp.float64, dt: wp.float64):
    state[0, 2] = velocity
    state[0, 1] = (velocity - state[0, 0] / dt) / (-wp.float64(1.0) / dt)


@wp.func
def _separate(state: wp.array(dtype=wp.float64, ndim=2),
              contact: ContactState, dt: wp.float64,
              coefficients: wp.array(dtype=wp.float64, ndim=2),
              release: wp.float64) -> ContactState:
    contact.quasi_static *= release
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
    if not wp.isfinite(raw):
        contact.z = wp.float64(wp.nan)
        return contact
    cap = wp.float64(2.5) * params[2] * normal + wp.float64(0.5)
    force = clip(raw, -cap, cap)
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
    velocity = _body_velocity(state, coefficients)
    v3 = velocity - contact.hp_ic2
    v1 = coefficients[0, 8] * contact.hp_ic1 + coefficients[0, 9] * v3
    v2 = (contact.hp_ic2 + coefficients[0, 9] * contact.hp_ic1
          + coefficients[0, 10] * v3)
    result.hp_ic1 = wp.float64(2.0) * v1 - contact.hp_ic1
    result.hp_ic2 = wp.float64(2.0) * v2 - contact.hp_ic2
    result.audio = velocity - v2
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
        return _separate(state, contact, dt, coefficients, params[10])
    return _loaded(state, contact, dt, coefficients, slip, normal, params)


@wp.func
def _finite(contact: ContactState, audio: wp.float64) -> bool:
    return (wp.isfinite(contact.z) and wp.isfinite(contact.energy)
            and wp.isfinite(audio))


@wp.func
def _interval(state: wp.array2d(dtype=wp.float64),
              contact: ContactState, dt: wp.float64,
              coefficients: wp.array2d(dtype=wp.float64),
              slip: wp.float64, normal: wp.float64,
              params: wp.array(dtype=wp.float64),
              receiver: wp.array2d(dtype=wp.float64),
              steps: wp.int32, audio: wp.array(dtype=wp.float64),
              sample: wp.int32, valid: wp.array(dtype=wp.bool)):
    for substep in range(steps):
        contact = _advance_frame(
            state, contact, dt, coefficients, slip, normal, params)
        dsp_body(state, coefficients)
        radiated = _radiated(state, coefficients, contact)
        audio[sample] = receive(radiated.audio, receiver, steps)
        contact.hp_ic1 = radiated.hp_ic1
        contact.hp_ic2 = radiated.hp_ic2
        if not _finite(contact, audio[sample]):
            valid[0] = False
            return contact
    return contact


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
    receiver: wp.array2d(dtype=wp.float64),
    has_initial: wp.bool,
    valid: wp.array(dtype=wp.bool, ndim=1),
):
    steps = prepare_rate(modes, params, valid)
    if steps == 0:
        valid[0] = False
        return
    prepare_receiver(receiver, steps)
    initialize_coefficients(modes, coefficients, params)
    contact = _initial_contact(initial_scalars, has_initial)
    _restore_state(initial_state, state, has_initial)
    dt = wp.float64(1.0) / params[0]
    for sample in range(slip_vel.shape[0]):
        contact = _interval(
            state, contact, dt, coefficients, slip_vel[sample],
            normal_force[sample], params, receiver, steps, audio, sample,
            valid)
    scalars[0] = contact.z
    scalars[1] = contact.energy
    scalars[2] = contact.quasi_static
    scalars[3] = contact.hp_ic1
    scalars[4] = contact.hp_ic2
