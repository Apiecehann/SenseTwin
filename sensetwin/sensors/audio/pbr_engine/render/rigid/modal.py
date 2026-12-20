"""Pure Python modal fallback for the principled impulse renderer."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE, SR
from ...core.contact_law import hertz_duration, reduced_modulus
from ..listener import (
    active_listener, listener_gain, listener_gain_track,
    register_source_position,
)
from ..listener_geometry import retarded_geometry


def render_modal_impacts(bank, events, n_samples, moving_mass, material,
                          receiver, *, include_direct: bool = True,
                          seating=None):
    """Excite a bank with energy-bounded SI velocity pickups."""
    out = np.zeros(n_samples)
    if n_samples <= 0:
        return out
    impedance = math.sqrt(
        receiver.density_kg_m3 * receiver.contact_modulus_pa)
    air = AIR_IMPEDANCE
    transmission = 4 * air * impedance / (air + impedance) ** 2
    radius = (3 * moving_mass
              / (4 * math.pi * material.density_kg_m3)) ** (1 / 3)
    params = dict(
        moving_mass=moving_mass, clip_end=n_samples / float(SR), air=air,
        transmission=transmission, radius=radius,
        stiffness=reduced_modulus(material, receiver),
        pickups=np.asarray(bank.per_event_pickup_gains, dtype=np.float64),
        track=_modal_gain_track(bank, n_samples), out=out,
        include_direct=include_direct,
        seating=_seating_values(seating, n_samples),
    )
    for index, event in enumerate(events):
        _render_event(bank, event, index, params)
    return out


def _render_event(bank, event, index, params):
    prepared = _event_pulse(event, params)
    if prepared is None:
        return
    at, pulse, impulse = prepared
    if params["include_direct"]:
        event = _direct_event(event, params, impulse)
        _accumulate_direct(
            params["out"], event, pulse, at, params["air"],
            params["transmission"])
    _render_modal_event(bank, event, index, at, pulse, impulse, params)


def _direct_event(event, params, impulse):
    """Use the recoil of the moving mass for the transmission model."""
    from dataclasses import replace

    if getattr(event, "measured_load", None) is None:
        return event
    mass = _event_mass(event, params["moving_mass"])
    return replace(event, energy_j=impulse**2 / (2 * mass))


def _event_pulse(event, params):
    if not _event_in_clip(event, params["clip_end"]):
        return None
    at = int(round(event.time_s * SR))
    if at < 0 or at >= len(params["out"]):
        return None
    return _pulse_at(event, params, at)


def _pulse_at(event, params, at):
    measured = getattr(event, "measured_load", None)
    if measured is not None:
        from ...physics.loaded.kernels import _reconstruct_residual_pulse
        return at, _reconstruct_residual_pulse(*measured, SR), measured[0]
    return _hertz(event, params, at)


def _hertz(event, params, at):
    mass = _event_mass(event, params["moving_mass"])
    speed = _event_speed(event, mass)
    tau = event.tau_c_s or _hertz_tau(event, params, speed)
    width = max(2, math.ceil(tau * SR))
    pulse = np.sin(math.pi * (np.arange(width) + 0.5) / width)
    impulse = math.sqrt(2 * mass * event.energy_j)
    return at, pulse, impulse


def _event_in_clip(event, clip_end):
    measured = getattr(event, "measured_load", None)
    active = measured[0] if measured is not None else event.energy_j
    return 0.0 <= event.time_s < clip_end and active > 0.


def _event_speed(event, mass):
    return abs(event.v_impact_m_s
               or math.sqrt(2 * event.energy_j / mass))


def _event_mass(event, moving_mass):
    """Prefer the compiled native reduced mass when the event states it."""
    mass = float(getattr(event, "mass_eff_kg", moving_mass))
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError("impact reduced mass must be finite and positive")
    return mass


def _seating_values(seating, n_samples):
    if seating is None:
        return None
    values = np.asarray(seating, dtype=float)
    if values.shape != (n_samples,) or not np.all(np.isfinite(values)):
        raise ValueError("seating decay must align with rendered samples")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("seating decay must remain in [0, 1]")
    return values


def _hertz_tau(event, params, speed):
    return hertz_duration(
        params["moving_mass"], params["radius"], params["stiffness"], speed)


def _render_modal_event(bank, event, index, at, pulse, impulse, params):
    if not len(bank.frequency_hz):
        return
    pickups = params["pickups"]
    rows = _pickup_rows(pickups)
    if not rows:
        return
    row = _pickup_row(pickups, index, rows)
    effort = _bounded_impulse(bank, row, impulse, event)
    _accumulate_modes(bank, row, effort, at, pulse, params)


def _pickup_rows(pickups):
    return pickups.shape[0] if pickups.ndim == 2 else 0


def _pickup_row(pickups, index, rows):
    return pickups[index] if index < rows else pickups[0]


def _bounded_impulse(bank, row, impulse, event):
    if getattr(event, "measured_load", None) is not None:
        return impulse
    total = float(np.sum(row ** 2 / bank.mass_kg))
    if total <= 0.0:
        return 0.0
    bound = math.sqrt(2 * event.energy_j / total)
    return min(impulse, bound)


def _mode_active(pickup, gain, track):
    return pickup != 0.0 and (track is not None or gain != 0.0)


def _active_modes(bank, row, track):
    modes = zip(bank.frequency_hz, bank.rt60_s, bank.mass_kg,
                bank.radiation_gain, row)
    return ((index, mode) for index, mode in enumerate(modes)
            if _mode_active(mode[4], mode[3], track))


def _accumulate_modes(bank, row, impulse, at, pulse, params):
    if impulse <= 0.0:
        return
    out, track = params["out"], params["track"]
    pulse_norm = pulse / pulse.sum()
    for index, mode in _active_modes(bank, row, track):
        hz, rt, mass, gain, pickup = mode
        size = min(len(out) - at, math.ceil(rt * SR) + len(pulse))
        velocity, accel = _mode_response(hz, rt, size)
        response = _readout_response(
            gain, track, index, at, size, velocity, accel, pulse_norm)
        contribution = impulse * pickup / mass * response
        seating = params["seating"]
        if seating is not None:
            contribution *= seating[at:at + size]
        out[at:at + size] += contribution


def _readout_response(gain, track, index, at, size, velocity, accel,
                      pulse_norm):
    if track is None:
        response = gain.real * velocity + gain.imag * accel
        return np.convolve(response, pulse_norm)[:size]
    velocity = np.convolve(velocity, pulse_norm)[:size]
    accel = np.convolve(accel, pulse_norm)[:size]
    gains = track[index, at:at + size]
    return gains.real * velocity + gains.imag * accel


def _mode_response(hz, rt, size):
    t = np.arange(size) / SR
    gamma = math.log(1000.0) / rt
    omega = 2.0 * math.pi * hz
    ratio = gamma / omega
    envelope = np.exp(-gamma * t)
    velocity = envelope * (np.cos(omega * t) - ratio * np.sin(omega * t))
    accel = envelope * (
        -2.0 * ratio * np.cos(omega * t)
        - (1.0 - ratio * ratio) * np.sin(omega * t))
    return velocity, accel


def _modal_gain_track(bank, n: int):
    if not len(bank.frequency_hz):
        return None
    listener = active_listener.get()
    if listener is None:
        return None
    if listener.moving:
        return listener_gain_track(bank, n)
    gains = np.asarray(listener_gain(bank), dtype=complex)
    return np.repeat(gains[:, None], n, axis=1)


def _accumulate_direct(out, event, pulse, at, air, transmission):
    edge = np.diff(pulse, prepend=0.0, append=0.0)
    size = min(len(edge), len(out) - at)
    strength = (edge[:size] / np.linalg.norm(edge)
                * math.sqrt(SR * event.energy_j * air * transmission
                            / (4 * math.pi)))
    if active_listener.get() is None:
        out[at:at + size] += strength
        return
    source = np.zeros(len(out))
    source[at:at + size] = strength
    out += _event_listener_source(source, event)


def _event_listener_source(source, event):
    position = getattr(event, "position_m", None)
    if position is None:
        raise ValueError("A spatial direct event needs position_m")
    register_source_position(position, event.time_s)
    listener = active_listener.get()
    distance, retarded = retarded_geometry(
        np.asarray(position, dtype=float), listener, len(source))
    delayed = np.interp(retarded, np.arange(len(source)), source,
                        left=0.0, right=0.0)
    normal = getattr(event, "normal", None)
    if normal is None:
        return delayed / distance
    axis = np.asarray(normal, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0:
        raise ValueError("contact normal must be nonzero")
    direction = listener.positions - np.asarray(position)
    cosine = np.sum(direction * axis, axis=1) / (norm * distance)
    return delayed * cosine / distance
