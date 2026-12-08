"""Granular pose track: discharge, skin drag and landing packets."""
import math

import numpy as np

from ...core.constants import SR
from ...core.flow import StageFinished
from .surface import G, _discharge


def _pose_arrays(state):
    """Driver pose times, tilt history and rim geometry."""
    state.mt = np.array([s["time_s"] for s in state.poses])
    rotations = np.array([s["rotation"] for s in state.poses])
    axis = rotations[:, 2, :]
    alignment = np.clip(axis @ rotations[0, 2, :], -1.0, 1.0)
    state.tilt = np.arccos(alignment)
    state.emptied = np.maximum.accumulate(state.tilt) >= math.pi / 2
    state.heights = np.array([s["contact"][2] for s in state.poses])
    state.widths = np.array([s["width"] for s in state.poses])


def _arrival_packets(state):
    """One downstream arrival meter supersedes the compressed proxy."""
    for packet in state.arrivals:
        state.t = float(packet["time_s"])
        if not (0 <= state.t < state.obs.duration_s):
            continue
        state.energy = packet["kinetic_arrival_j"]
        fallback = state.energy / (state.mass * G * state.rh)
        number = packet.get("arrival_count", fallback)
        if number == 1:
            speed = math.sqrt(2 * state.energy / state.mass)
            role = "grain_pair" if state.bed_count else "grain"
            state.strike(state.t, state.energy, speed, role)
            continue
        state.deposit(state.obs.power_w_48k, state.t, state.energy)
        state.deposit(state.obs.grain_rate_hz_48k, state.t, number)


def _skin_drag(state, angle, landed):
    """The surface layer rearranges against the rotating cup."""
    layer = math.pi * state.cup_r ** 2 * 2 * state.radius * state.mass
    skin_mass = min(state.source_count * state.mass, layer / state.volume)
    travel = state.cup_r * abs(angle - state.tilt[state.i - 1])
    share = 1 - landed / state.source_count
    work = skin_mass * G * state.obs.contact_mu * travel * share
    state.deposit(state.obs.aux_power_w_48k, state.t, work)


def _rim_geometry(state, angle, z):
    """Grip offset rotated to the world rim elevation."""
    offset = (state.cup_h - state.heights[0]) * math.cos(angle)
    state.rim_z = z + offset - state.cup_r * math.sin(angle)
    surface_z = state.water_depth if state.wet else state.bed_depth
    if state.funnel is not None:
        surface_z = state.rh + state.funnel
    state.head = max(state.radius, state.rim_z - surface_z)
    state.speed = math.sqrt(2 * G * state.head)


def _funnel_packets(state, count, upstream, delay):
    """Split the wall packet between first contact and the throat."""
    length = math.hypot(state.rx, state.funnel)
    net = state.funnel - state.grain.mu_dynamic * state.rx
    acceleration = G * net / length
    entry_speed = state.speed * state.funnel / length
    launch = entry_speed ** 2 + 2 * acceleration * length
    exit_speed = math.sqrt(max(0.0, launch))
    transit = 2 * length / max(entry_speed + exit_speed, 1.0e-8)
    energy = 0.5 * count * state.mass * G * upstream
    for arrival in (state.t + delay, state.t + delay + transit):
        state.deposit(state.obs.aux_power_w_48k, arrival, energy)
        state.deposit(state.obs.grain_rate_hz_48k, arrival, 0.5 * count)
    # Rice crosses the dry rim before its ballistic transit to the wall.
    rim_speed = math.sqrt(4 * G * state.radius * state.obs.contact_mu)
    state.strike(
        state.t,
        0.5 * count * state.mass * rim_speed ** 2,
        rim_speed,
        "rim_packet",
    )


def _traced_frame(state, count, arriving):
    """Funnel wall and rim shear for a traced or fine discharge."""
    if state.funnel is not None:
        area = state.rx ** 2 + state.funnel ** 2
        upstream = state.head * state.rx ** 2 / area
        delay = state.speed / G
        _funnel_packets(state, count, upstream, delay)
        return
    upstream = 2 * state.radius * state.obs.contact_mu
    if not state.arrivals or arriving:
        work = count * state.mass * G * upstream
        state.deposit(state.obs.aux_power_w_48k, state.t, work)
    if state.arrivals:
        return
    arrival = state.t + state.speed / G
    work = count * state.mass * G * state.head
    state.deposit(state.obs.power_w_48k, arrival, work)
    state.deposit(state.obs.grain_rate_hz_48k, arrival, count)


def _landing(state, impact, landed):
    """Wet drag or dry floor coverage at the impact sample."""
    if not state.wet:
        exposed = math.exp(-landed * (state.radius / state.rx) ** 2)
        roll = state.pour_rng.random()
        role = "grain" if roll < exposed else "grain_pair"
        state.strike(impact, state.work, state.speed, role)
        return
    drag_length = state.mass / (0.47 * 998.0 * math.pi * state.radius ** 2)
    residual = math.exp(-state.water_depth / drag_length)
    state.strike(
        impact,
        state.work * (1 - residual),
        state.speed,
        "water_slap",
    )
    bottom_speed = state.speed * math.sqrt(residual)
    delay = 2 * state.water_depth / (state.speed + bottom_speed)
    state.strike(
        impact + delay,
        state.work * residual,
        bottom_speed,
        "submerged_floor",
    )


def _rim_frame(state, count, landed):
    """A single row rolls over asperities and clears the lip."""
    lanes = max(1.0, state.cup_r / state.radius)
    row_flux = lanes * math.sqrt(2 * G * state.cup_r) / (2 * state.radius)
    crowded = max(0.0, 1.0 - row_flux * state.frame / count)
    roughness = min(state.radius, state.grain.surface_roughness_m)
    crowd_share = crowded ** 2 + (roughness / state.radius) ** 2
    rim_work = state.mass * G * state.radius * state.obs.contact_mu
    rim_work *= min(1.0, crowd_share)
    for state.offset in state.pour_rng.random(count) * state.frame:
        release = state.t + state.offset
        state.strike(
            release,
            rim_work,
            math.sqrt(2 * rim_work / state.mass),
            "dry_chute_grain",
        )
        # The centre clears the lip within one particle diameter.
        fall = state.head + state.radius * state.pour_rng.uniform(-1.0, 1.0)
        state.speed = math.sqrt(2 * G * fall)
        impact = release + state.speed / G
        state.work = state.mass * G * fall
        _landing(state, impact, landed)
        landed += 1
    return landed


def _pour_frame(state, angle, z, count, landed):
    """One pose sample: skin drag, rim geometry and discharged grains."""
    index = min(state.obs.n_samples - 1, math.ceil(state.t * SR))
    arriving = bool(state.arrivals) and state.obs.power_w_48k[index] > 0
    if arriving and state.i and count:
        _skin_drag(state, angle, landed)
    if not count:
        return landed
    _rim_geometry(state, angle, z)
    traced = state.arrivals or state.funnel is not None or state.radius < 0.003
    if traced:
        _traced_frame(state, count, arriving)
        return landed + count
    return _rim_frame(state, count, landed)


def _stage_pose_track(state):
    """Build the pose track and rotation tilt."""
    if not state.poses:
        state.obs.verified_non_contact = True
        raise StageFinished((state.obs))
    _pose_arrays(state)
    if state.arrivals:
        _arrival_packets(state)
    excluded = {"cup_shake", "shake_pour"}
    pouring = state.source_count and state.fill > 0
    pouring = pouring and state.sub not in excluded
    if not pouring:
        return
    discharged = _discharge(
        state.tilt,
        state.mt,
        state.cup_r,
        state.cup_h,
        state.fill,
        state.source_count,
        state.radius,
        state.grain.mu_static,
        state.grain.mu_dynamic,
        state.geom.get("half_length", 0.0),
    )
    landed = 0
    frames = zip(state.mt, state.tilt, state.heights, discharged)
    for state.i, (state.t, angle, z, state.count) in enumerate(frames):
        landed = _pour_frame(state, angle, z, state.count, landed)
