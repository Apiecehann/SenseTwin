"""Granular solver stages: poses, pour and metering."""
import math
import re
import numpy as np
from ...evidence.vessels import funnel_head
from ...evidence.materials import material_name
from ...core.contact_law import hertz_duration, reduced_modulus
from ...material.si.catalog import resolve_si_material

from ...core.flow import StageFinished

from ...core.observation import DiscreteStrikeEvent
from ...core.constants import SR
from .surface import G, _discharge, _surface_materials

def _stage_pose_track(state):
    """Build the pose track and rotation tilt."""
    if not state.poses:
        state.obs.verified_non_contact = True
        raise StageFinished((state.obs))
    state.mt = np.array([s["time_s"] for s in state.poses])
    rotations = np.array([s["rotation"] for s in state.poses])
    state.tilt = np.arccos(np.clip(rotations[:, 2, :] @ rotations[0, 2, :], -1., 1.))
    state.emptied = np.maximum.accumulate(state.tilt) >= math.pi/2
    state.heights = np.array([s["contact"][2] for s in state.poses])
    state.widths = np.array([s["width"] for s in state.poses])
    if state.arrivals:
        # One downstream arrival meter supersedes the compressed landing proxy.
        for packet in state.arrivals:
            state.t = float(packet["time_s"])
            if 0 <= state.t < state.obs.duration_s:
                state.energy = packet["kinetic_arrival_j"]
                number = packet.get("arrival_count", state.energy/(state.mass*G*state.rh))
                if number == 1:
                    state.strike(state.t, state.energy, math.sqrt(2*state.energy/state.mass), "grain_pair" if state.bed_count else "grain")
                else:
                    state.deposit(state.obs.power_w_48k, state.t, state.energy)
                    state.deposit(state.obs.grain_rate_hz_48k, state.t, number)
    pouring = state.source_count and state.fill > 0 and state.sub not in {"cup_shake", "shake_pour"}
    if pouring:
        discharged = _discharge(state.tilt, state.mt, state.cup_r, state.cup_h, state.fill, state.source_count, state.radius,
                                state.grain.mu_static, state.grain.mu_dynamic, state.geom.get("half_length", 0.))
        landed = 0
        for state.i, (state.t, angle, z, state.count) in enumerate(zip(state.mt, state.tilt, state.heights, discharged)):
            arriving = state.arrivals and state.obs.power_w_48k[min(state.obs.n_samples-1, math.ceil(state.t*SR))] > 0
            if arriving and state.i and state.count:
                # The surface layer rearranges against the rotating cup even
                # between isolated arrivals at the basin. Its swept distance
                # is R*dtheta; the participating mass is one grain layer.
                skin_mass = min(state.source_count*state.mass, math.pi*state.cup_r**2*2*state.radius*state.mass/state.volume)
                travel = state.cup_r*abs(angle-state.tilt[state.i-1])
                state.deposit(state.obs.aux_power_w_48k, state.t, skin_mass*G*state.obs.contact_mu*travel*(1-landed/state.source_count))
            if not state.count:
                continue
            # Relative to the grip on the side of the upright cup; rotate the
            # axial grip-to-lip offset to estimate the world rim elevation.
            state.rim_z = z + (state.cup_h-state.heights[0])*math.cos(angle) - state.cup_r*math.sin(angle)
            surface_z = state.water_depth if state.wet else state.bed_depth
            if state.funnel is not None:
                surface_z = state.rh + state.funnel
            state.head = max(state.radius, state.rim_z-surface_z)
            state.speed = math.sqrt(2*G*state.head)
            if state.arrivals or state.funnel is not None or state.radius < .003:
                # Shearing across the rim costs work over one grain diameter.
                # The measured receiver stream remains an independent contact.
                # The normal component v*n of a vertical landing excites the
                # sloping funnel wall. Tangential motion continues to the spout.
                upstream = state.head*state.rx**2/(state.rx**2+state.funnel**2) if state.funnel is not None else 2*state.radius*state.obs.contact_mu
                delay = state.speed/G if state.funnel is not None else 0.
                if state.funnel is not None:
                    # Split the wall packet between first contact and the
                    # throat. Gravity accelerates the tangential component
                    # along the wall against kinetic friction.
                    length = math.hypot(state.rx, state.funnel)
                    acceleration = G*(state.funnel-state.grain.mu_dynamic*state.rx)/length
                    entry_speed = state.speed*state.funnel/length
                    exit_speed = math.sqrt(max(0., entry_speed**2+2*acceleration*length))
                    transit = 2*length/max(entry_speed+exit_speed, 1.e-8)
                    for arrival in (state.t+delay, state.t+delay+transit):
                        state.deposit(state.obs.aux_power_w_48k, arrival, .5*state.count*state.mass*G*upstream)
                        state.deposit(state.obs.grain_rate_hz_48k, arrival, .5*state.count)
                    # Rice crosses the dry rim before its ballistic transit to
                    # the wall. Keep the many equal-speed contacts as one
                    # metered packet; their individual times resolve at audio rate.
                    rim_speed = math.sqrt(4*G*state.radius*state.obs.contact_mu)
                    state.strike(state.t, .5*state.count*state.mass*rim_speed**2, rim_speed, "rim_packet")
                else:
                    if not state.arrivals or arriving:
                        state.deposit(state.obs.aux_power_w_48k, state.t, state.count*state.mass*G*upstream)
                    if not state.arrivals:
                        state.deposit(state.obs.power_w_48k, state.t+state.speed/G, state.count*state.mass*G*state.head)
                        state.deposit(state.obs.grain_rate_hz_48k, state.t+state.speed/G, state.count)
                landed += state.count
                continue
            # A single row rolls over asperities. At higher discharge rates
            # grains crowd the lip and redirect some tangential work normally.
            lanes = max(1., state.cup_r/state.radius)
            row_flux = lanes*math.sqrt(2*G*state.cup_r)/(2*state.radius)
            crowded = max(0., 1.-row_flux*state.frame/state.count)
            roughness = min(state.radius, state.grain.surface_roughness_m)
            rim_work = state.mass*G*state.radius*state.obs.contact_mu*min(1., crowded**2+(roughness/state.radius)**2)
            for state.offset in state.pour_rng.random(state.count)*state.frame:
                release = state.t + state.offset
                state.strike(release, rim_work, math.sqrt(2*rim_work/state.mass), "dry_chute_grain")
                # The centre clears the lip within one particle diameter.
                fall = state.head + state.radius*state.pour_rng.uniform(-1., 1.)
                state.speed = math.sqrt(2*G*fall)
                impact = release + state.speed/G
                state.work = state.mass*G*fall
                if state.wet:
                    # Quadratic drag through the water column removes kinetic
                    # energy exponentially with immersed travel (Cd ~ 0.47).
                    drag_length = state.mass/(.47*998.*math.pi*state.radius**2)
                    residual = math.exp(-state.water_depth/drag_length)
                    state.strike(impact, state.work*(1-residual), state.speed, "water_slap")
                    bottom_speed = state.speed*math.sqrt(residual)
                    state.strike(impact+2*state.water_depth/(state.speed+bottom_speed), state.work*residual, bottom_speed, "submerged_floor")
                else:
                    # Random projected grain coverage of the receiver floor.
                    exposed = math.exp(-landed*(state.radius/state.rx)**2)
                    state.role = "grain" if state.pour_rng.random() < exposed else "grain_pair"
                    state.strike(impact, state.work, state.speed, state.role)
                landed += 1


def _stage_pouring(state):
    """Deposit the pouring work into strike events."""
    state.received = 0


def _stage_metered_strikes(state):
    """Deposit the metered work and finish the observation."""
    for state.t, power, state.energy in zip(state.times, state.watts, state.joules):
        if state.t < 0 or state.t >= state.obs.duration_s or not (power or state.energy):
            continue
        state.i = np.searchsorted(state.mt, state.t, side="right")-1
        if state.i < 0:
            continue
        if state.sub == "fine_funnel":
            # Spout/receiver work starts on its own measured clock.
            state.deposit(state.obs.power_w_48k, state.t, max(power*state.frame, state.energy))
            continue
        if state.arrivals:
            continue
        if state.sub in {"mineral_pour", "bead_dry_bowl", "water_plunge"}:
            # A compressed receiver meter is not an independent cup contact.
            continue
        if state.sub == "block_drop" and state.widths[state.i] <= state.widths[0]:
            continue
        if state.sub == "shake_pour":
            if state.tilt[state.i] > math.atan2(state.cup_h*(1-state.fill), state.cup_r):
                state.head = max(state.radius, state.heights[state.i]+(state.cup_h-state.heights[0])*math.cos(state.tilt[state.i])-state.cup_r*math.sin(state.tilt[state.i]))
                per_grain = state.mass*G*state.head
                state.work = max(state.energy, power*state.frame)
                state.count = min(state.source_count-state.received, round(state.work/per_grain))
                if state.count > 0:
                    share = min(per_grain, state.work/state.count)
                    for state.offset in state.contact_rng.random(state.count)*state.frame:
                        state.role = "grain" if state.contact_rng.random() < math.exp(-state.received*(state.radius/state.rx)**2) else "grain_pair"
                        state.strike(state.t+state.offset, share, math.sqrt(2*share/state.mass), state.role)
                        state.received += 1
                continue
            if state.emptied[state.i]:
                if state.heights[state.i] <= state.heights[0]+state.radius and "impact" in state.kind:
                    state.strike(state.t, state.energy, None, "set_down")
                continue
        state.role = "grain"
        state.speed = math.sqrt(2*G*state.radius)
        state.work = max(state.energy, power*state.frame)
        if state.sub in {"scoop", "rake"}:
            if state.heights[state.i] >= state.heights[0] and state.tilt[state.i] == 0:
                continue
            if state.sub == "scoop" and state.tilt[state.i] > math.atan(state.params.get("scoop_friction", state.obs.contact_mu)):
                # The raised tool is unloading. Free-flight power is not
                # a friction force against the bed. Only arriving joules land.
                state.work = state.energy
                # Grip height includes the handle. Project the tool reach
                # and the scoop floor into the vertical at the measured tilt.
                reach = max(state.obs.specimen_dims_m or (state.cup_h,))
                state.rim_z = state.heights[state.i] - reach*math.cos(state.tilt[state.i]) - state.props["tool_span_m"]*math.sin(state.tilt[state.i])
                state.head = max(state.radius, state.rim_z-state.bed_depth)
                state.speed = math.sqrt(2*G*min(state.head, state.params.get("scoop_drop_m") or state.head))
                state.role = "grain_pair"
            else:
                state.deposit(state.obs.power_w_48k, state.t, power*state.frame)
                state.role = "tool_grain"
                state.work = state.energy
        elif state.sub in {"shake_pour", "cup_shake"}:
            state.role = "dry_chute_grain"
        elif state.sub == "block_drop":
            # The steel face loads the first layer immediately. The bed
            # rearranges under the remaining dissipated work during the frame.
            # Work in the surface layer can eject grains; deeper layers load
            # in series beneath the block face and carry its compression mode.
            surface_work = state.work*min(1., 2*state.radius/max(2*state.radius, state.bed_depth))
            state.strike(state.t, state.work-surface_work, math.sqrt(2*state.work/state.obs.mass_kg), "bed_compression")
            state.work = surface_work
            state.role = "bed_scatter"
        if state.work <= 0:
            continue
        contacts = min(max(state.source_count, state.bed_count, 1), max(1, round(state.work/(.5*state.mass*state.speed**2))))
        for state.offset in state.contact_rng.random(contacts)*state.frame:
            state.strike(state.t+state.offset, state.work/contacts, math.sqrt(2*state.work/(state.mass*contacts)), state.role)
    state.obs.events.sort(key=lambda e: e.time_s)
    state.obs.verified_non_contact = not (state.obs.events or np.any(state.obs.power_w_48k) or np.any(state.obs.aux_power_w_48k))
    raise StageFinished((state.obs))
