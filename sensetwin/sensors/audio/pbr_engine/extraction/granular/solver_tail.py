"""Granular solver stages: pour accounting and metered strikes."""
import math
import numpy as np

from ...core.flow import StageFinished
from .surface import G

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
