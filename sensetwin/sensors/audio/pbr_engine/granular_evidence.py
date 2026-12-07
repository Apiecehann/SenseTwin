"""Reconstruct granular contact work from solver geometry, arrivals and sampled tool poses."""
import math
import re

import numpy as np

from .evidence_geometry import funnel_head, material_name
from .layer2_principled import hertz_duration, reduced_modulus
from .si_materials import resolve_si_material

G = 9.81


def _surface_materials(row, scene):
    # Bind only a material immediately qualifying a physical object. Background
    # descriptions, motion instructions and release labels carry no acoustic work.
    roles = {"bead": "particle", "basin": "receiver", "bowl": "receiver",
             "cup": "source", "funnel": "funnel", "rake": "tool", "scoop": "tool"}
    result = dict(row.get("material_hints") or {})
    for field in ("prompt", "variant_prompt", "variant_desc"):
        for match in re.finditer(r"\b(frosted glass|[a-z_]+)\s+(?:receiving\s+)?(bead|basin|bowl|cup|funnel|rake|scoop)s?\b",
                                 str(row.get(field, "")).lower()):
            word, body = match.groups()
            name = material_name(word) or {"enamel": "steel"}.get(word)
            if name:
                result[roles[body]] = name
    # Canonical solver manifests also carry the authored object finish. This
    # evidence travels with the scene even when release captions are absent.
    materials = {"磨砂玻璃": "frosted_glass", "玻璃": "glass", "陶瓷": "ceramic", "陶土": "terracotta",
                 "木质": "wood_medium", "木": "wood_medium", "聚合物": "rigid_chute", "搪瓷": "steel"}
    bodies = {"珠": "particle", "盆": "receiver", "杯": "source", "漏斗": "funnel", "耙": "tool", "铲": "tool"}
    pattern = "("+"|".join(materials)+")(?:承接)?("+"|".join(bodies)+")"
    for material, body in re.findall(pattern, scene.get("description", "")):
        result[bodies[body]] = materials[material]
    return result


def _discharge(angles, times, radius, height, fill, count, grain_radius, static_friction, dynamic_friction,
               half_length=0.):
    """Capacity below the low rim of a tilted open cylinder, in whole grains.

    Integrate vertical slices over the circular base. Only grains above this
    free surface can leave. They drain on the gravity transit time across the
    cup. Holding the tilt thus exhausts the exposed wedge without refilling it.
    """
    x = (np.arange(48) + .5) / 24 - 1.
    widths = np.sqrt(1 - x*x)
    exposed = 0.
    in_transit = []
    released = 0
    # The moving free-surface sheet crosses a chord one grain wide.
    # Lanes across the lip times particles passing each lane per second.
    clear_radius = max(grain_radius, radius-grain_radius)
    lip_rate = max(1., radius/grain_radius)*math.sqrt(2*G*radius)/(2*grain_radius)
    carried = 0.
    for i, angle in enumerate(angles):
        # Static equilibrium applies even with a full inventory. A grain
        # centre travels from below the packed surface to above the lip.
        slope = math.tan(np.clip(angle-math.atan(static_friction), 0., math.pi/2-1.e-8))
        depth = np.clip(height + 2*grain_radius - clear_radius*(1+x)*slope, 0., height)
        level = height*fill
        capacity = count*np.average(depth, weights=widths)/level
        # A single surface row at the rim can empty locally before the
        # entire wedge overflows. Opposite-side voids cannot instantly
        # capture these grains when the cup pauses partway through a tilt.
        skin = 2*(grain_radius+half_length)
        # A capsule tip can project beyond its centre in the direction of
        # flow, while a sphere must carry its centre over the rounded rim.
        reach = half_length*math.sin(angle)
        surface_row = count*min(1., skin/level)*np.average(
            np.clip((level-depth-grain_radius+2*reach)/skin, 0., 1.), weights=widths)
        acceleration = G*max(0., math.sin(angle)-dynamic_friction*math.cos(angle))
        excess = min(count, max(surface_row, count-capacity))-exposed
        if excess > 0. and acceleration > 0.:
            loose = min(excess, max(0., surface_row-exposed))
            exposed += excess
            # A newly exposed wedge spans at most the diameter. With travel
            # x=a*t²/2 its last grain reaches the lip in a finite time.
            transit = math.sqrt(4*radius/acceleration)
            if loose:
                in_transit.append((times[i], transit, loose))
            if excess > loose:
                # Replenishing the surface from the bulk requires collapse
                # from the mean depth of the remaining packed inventory.
                settle = math.sqrt(level*(1.-released/count)/G)
                in_transit.append((times[i]+settle, transit, excess-loose))
        in_transit = [(start, transit, grains) for start, transit, grains in in_transit
                      if times[i]-start < transit]
        pending = sum(grains*(1-(max(0., times[i]-start)/transit)**2) for start, transit, grains in in_transit)
        dt = times[i]-times[i-1] if i else 0.
        # At supercritical tilt multiple layers clear the mouth at once.
        layers = max(1., min(1+math.sqrt(radius/(2*grain_radius)), slope))
        carried = min(exposed-pending, carried + dt*lip_rate*layers*math.sqrt(acceleration/G))
        total = round(carried)
        yield total - released
        released = total


def solver_contacts(obs, scene, samples, row, metadata, channels, times, watts, joules, arrivals):
    """Resolve contact partners, deposit delivered work and schedule ballistic landings."""
    from .layer1_extractor import DiscreteStrikeEvent, SR

    sim = scene["simulation"]
    geom = sim["source_geometry"]
    radius = geom.get("radius")
    if (not radius or radius <= 0 or not samples or "rotation" not in samples[0]
            or not all(geom.get(k, 0) > 0 for k in ("cup_radius", "cup_height", "receiver_radius", "receiver_height"))
            or not all(k in sim for k in ("fps", "source_count", "bed_count", "settled_source_fill_height_fraction",
                                          "settled_bed_fill_height_fraction"))):
        return None
    params = metadata.get("declared_physical_parameters", {})
    hints = _surface_materials(row, scene)
    grain_name = hints.get("particle") or {
        "rice": "fine_grain", "stone": "mineral_stone", "sand": "mineral_stone", "bead": "ceramic",
        "sunflower": "seed_grain", "chickpea": "bean_grain", "kidney": "bean_grain",
    }.get(geom.get("material")) or material_name(geom.get("material"))
    if not grain_name:
        return None
    grain = resolve_si_material(grain_name)
    volume = math.pi*radius**2*(4*radius/3 + 2*geom.get("half_length", 0.))
    source_count = sim["source_count"]
    bed_count = sim["bed_count"]
    if not sim.get("particle_count", source_count+bed_count):
        obs.verified_non_contact = True
        return obs
    rx = geom["receiver_radius"]
    rh = geom["receiver_height"]
    bed_depth = rh*sim["settled_bed_fill_height_fraction"]
    cup_r, cup_h = geom["cup_radius"], geom["cup_height"]
    fill = sim["settled_source_fill_height_fraction"]
    # Convex stone/seed envelopes can contain substantial empty volume.
    # Bound their solid volume by the packed inventory in the starting vessel.
    packed_volume = math.pi*(cup_r**2*cup_h*fill if source_count else rx**2*bed_depth)
    inventory = source_count or bed_count
    if packed_volume > 0 and inventory:
        volume = min(volume, .64*packed_volume/inventory)
    mass = volume * params.get("grain_density_kg_m3", grain.density_kg_m3)
    material_channels = {m for _, materials in channels for m in materials}
    kind = {k for k, _ in channels}
    funnel = funnel_head(obs.scene_bodies)
    wet = bool(scene.get("water_coupling", "fluid" in kind))
    water_depth = geom.get("water_depth_m", rh/2)
    wall = hints.get("receiver") or obs.receiver_body_material or "ceramic"
    source = hints.get("source") or obs.source_body_material or "glass"
    tool = hints.get("tool") or "steel"
    if wet:
        sub = "water_plunge"
    elif "steel block" in material_channels:
        sub = "block_drop"
    elif "cup wall" in material_channels:
        sub = "cup_shake"
    elif params.get("has_scoop"):
        sub = "scoop"
    elif params.get("has_cup"):
        sub = "shake_pour"
    elif funnel is not None:
        sub = "fine_funnel"
    elif "tray" in material_channels and not source_count:
        sub = "tray_roll"
        wall = hints.get("receiver") or obs.receiver_body_material or "hardwood"
    elif "bead" in material_channels and source_count:
        sub = "bead_dry_bowl"
    elif not source_count and bed_count:
        sub = "rake"
    else:
        sub = "mineral_pour"
    obs.primary_material = grain.name
    obs.secondary_material = "water_coffee" if wet else wall
    obs.source_body_material = source
    obs.receiver_body_material = wall
    obs.granular_submode = sub
    obs.grain_radius_m, obs.grain_mass_kg = radius, mass
    specimen = obs.scene_bodies.get("specimen", {})
    floor = specimen.get("floor_dims_m")
    cup_gauge = floor[2] if floor else obs.vessel_floor_thickness_m
    if specimen.get("mass_kg"):
        shell_area = math.pi*cup_r*(cup_r+2*cup_h)
        cup_gauge = min(cup_gauge, specimen["mass_kg"]/(resolve_si_material(source).density_kg_m3*shell_area))
    blade = next((p["dims_m"] for p in specimen.get("bound_parts", ())
                  if p.get("name", "").lower() == "blade" and p.get("dims_m")), None)
    tool_dims = floor or blade or obs.specimen_dims_m
    panels = [sorted(body["dims_m"], reverse=True) for name, body in obs.scene_bodies.items()
              if name.startswith("funnel_") and body.get("dims_m")]
    panel = max(panels, key=lambda d: d[0]*d[1]) if panels else None
    props = dict(frame_duration_s=1/sim["fps"], receiver_span_m=2*rx, cup_span_m=2*cup_r,
                 cup_gauge_m=cup_gauge, tool_span_m=max(tool_dims) if tool_dims else 2*cup_r,
                 tool_gauge_m=min(tool_dims) if tool_dims else obs.vessel_floor_thickness_m,
                 funnel_span_m=panel[0] if panel else 2*rx,
                 funnel_gauge_m=panel[2] if panel else obs.vessel_floor_thickness_m,
                 bed_depth_m=bed_depth, tool_material=tool,
                 funnel_material=hints.get("funnel") or "steel")
    obs.scene_bodies = dict(obs.scene_bodies, grain_contacts=props)
    obs.power_w_48k = np.zeros(obs.n_samples)
    obs.aux_power_w_48k = np.zeros(obs.n_samples)
    obs.grain_rate_hz_48k = np.zeros(obs.n_samples)
    pour_rng, contact_rng = (np.random.default_rng(seq) for seq in np.random.SeedSequence(obs.seed).spawn(2))
    frame = 1 / sim["fps"]
    partners = {"grain": wall, "submerged_floor": wall, "dry_chute_grain": source, "rim_packet": source,
                "grain_pair": grain.name, "tool_grain": tool, "bed_scatter": wall}
    moduli = {role: reduced_modulus(grain, resolve_si_material(name)) for role, name in partners.items()}

    def deposit(track, t, quantity):
        start = max(0, math.ceil(t*SR))
        stop = min(obs.n_samples, start + round(frame*SR))
        if stop > start:
            track[start:stop] += quantity / frame

    def strike(t, work, speed, role):
        at = math.ceil(t*SR)
        if work > 0 and 0 <= at < obs.n_samples:
            tau = None
            if role in moduli and speed:
                # Equal spheres have reduced mass m/2 and curvature radius r/2.
                scale = .5 if role == "grain_pair" else 1.
                tau = hertz_duration(scale*mass, scale*radius, moduli[role], speed)
            obs.events.append(DiscreteStrikeEvent(at/SR, work, speed, tau, event_role=role))

    poses = [s for s in samples if 0 <= s["time_s"] < obs.duration_s]
    if not poses:
        obs.verified_non_contact = True
        return obs
    mt = np.array([s["time_s"] for s in poses])
    rotations = np.array([s["rotation"] for s in poses])
    # Project the initial vertical onto the current tool frame.
    tilt = np.arccos(np.clip(rotations[:, 2, :] @ rotations[0, 2, :], -1., 1.))
    emptied = np.maximum.accumulate(tilt) >= math.pi/2
    heights = np.array([s["contact"][2] for s in poses])
    widths = np.array([s["width"] for s in poses])
    if arrivals:
        # One downstream arrival meter supersedes the compressed landing proxy.
        for packet in arrivals:
            t = float(packet["time_s"])
            if 0 <= t < obs.duration_s:
                energy = packet["kinetic_arrival_j"]
                number = packet.get("arrival_count", energy/(mass*G*rh))
                if number == 1:
                    strike(t, energy, math.sqrt(2*energy/mass), "grain_pair" if bed_count else "grain")
                else:
                    deposit(obs.power_w_48k, t, energy)
                    deposit(obs.grain_rate_hz_48k, t, number)

    # A coupled shake/transfer DEM meters both agitation and landing work.
    # Advecting a second inferred stream would sound residual seeds on return.
    pouring = source_count and fill > 0 and sub not in {"cup_shake", "shake_pour"}
    if pouring:
        discharged = _discharge(tilt, mt, cup_r, cup_h, fill, source_count, radius,
                                grain.mu_static, grain.mu_dynamic, geom.get("half_length", 0.))
        landed = 0
        for i, (t, angle, z, count) in enumerate(zip(mt, tilt, heights, discharged)):
            arriving = arrivals and obs.power_w_48k[min(obs.n_samples-1, math.ceil(t*SR))] > 0
            if arriving and i and count:
                # The surface layer rearranges against the rotating cup even
                # between isolated arrivals at the basin. Its swept distance
                # is R*dtheta; the participating mass is one grain layer.
                skin_mass = min(source_count*mass, math.pi*cup_r**2*2*radius*mass/volume)
                travel = cup_r*abs(angle-tilt[i-1])
                deposit(obs.aux_power_w_48k, t, skin_mass*G*obs.contact_mu*travel*(1-landed/source_count))
            if not count:
                continue
            # Relative to the grip on the side of the upright cup; rotate the
            # axial grip-to-lip offset to estimate the world rim elevation.
            rim_z = z + (cup_h-heights[0])*math.cos(angle) - cup_r*math.sin(angle)
            surface_z = water_depth if wet else bed_depth
            if funnel is not None:
                surface_z = rh + funnel
            head = max(radius, rim_z-surface_z)
            speed = math.sqrt(2*G*head)
            if arrivals or funnel is not None or radius < .003:
                # Shearing across the rim costs work over one grain diameter.
                # The measured receiver stream remains an independent contact.
                # The normal component v*n of a vertical landing excites the
                # sloping funnel wall. Tangential motion continues to the spout.
                upstream = head*rx**2/(rx**2+funnel**2) if funnel is not None else 2*radius*obs.contact_mu
                delay = speed/G if funnel is not None else 0.
                if funnel is not None:
                    # Split the wall packet between first contact and the
                    # throat. Gravity accelerates the tangential component
                    # along the wall against kinetic friction.
                    length = math.hypot(rx, funnel)
                    acceleration = G*(funnel-grain.mu_dynamic*rx)/length
                    entry_speed = speed*funnel/length
                    exit_speed = math.sqrt(max(0., entry_speed**2+2*acceleration*length))
                    transit = 2*length/max(entry_speed+exit_speed, 1.e-8)
                    for arrival in (t+delay, t+delay+transit):
                        deposit(obs.aux_power_w_48k, arrival, .5*count*mass*G*upstream)
                        deposit(obs.grain_rate_hz_48k, arrival, .5*count)
                    # Rice crosses the dry rim before its ballistic transit to
                    # the wall. Keep the many equal-speed contacts as one
                    # metered packet; their individual times resolve at audio rate.
                    rim_speed = math.sqrt(4*G*radius*obs.contact_mu)
                    strike(t, .5*count*mass*rim_speed**2, rim_speed, "rim_packet")
                else:
                    if not arrivals or arriving:
                        deposit(obs.aux_power_w_48k, t, count*mass*G*upstream)
                    if not arrivals:
                        deposit(obs.power_w_48k, t+speed/G, count*mass*G*head)
                        deposit(obs.grain_rate_hz_48k, t+speed/G, count)
                landed += count
                continue
            # A single row rolls over asperities. At higher discharge rates
            # grains crowd the lip and redirect some tangential work normally.
            lanes = max(1., cup_r/radius)
            row_flux = lanes*math.sqrt(2*G*cup_r)/(2*radius)
            crowded = max(0., 1.-row_flux*frame/count)
            roughness = min(radius, grain.surface_roughness_m)
            rim_work = mass*G*radius*obs.contact_mu*min(1., crowded**2+(roughness/radius)**2)
            for offset in pour_rng.random(count)*frame:
                release = t + offset
                strike(release, rim_work, math.sqrt(2*rim_work/mass), "dry_chute_grain")
                # The centre clears the lip within one particle diameter.
                fall = head + radius*pour_rng.uniform(-1., 1.)
                speed = math.sqrt(2*G*fall)
                impact = release + speed/G
                work = mass*G*fall
                if wet:
                    # Quadratic drag through the water column removes kinetic
                    # energy exponentially with immersed travel (Cd ~ 0.47).
                    drag_length = mass/(.47*998.*math.pi*radius**2)
                    residual = math.exp(-water_depth/drag_length)
                    strike(impact, work*(1-residual), speed, "water_slap")
                    bottom_speed = speed*math.sqrt(residual)
                    strike(impact+2*water_depth/(speed+bottom_speed), work*residual, bottom_speed, "submerged_floor")
                else:
                    # Random projected grain coverage of the receiver floor.
                    exposed = math.exp(-landed*(radius/rx)**2)
                    role = "grain" if pour_rng.random() < exposed else "grain_pair"
                    strike(impact, work, speed, role)
                landed += 1

    received = 0
    for t, power, energy in zip(times, watts, joules):
        if t < 0 or t >= obs.duration_s or not (power or energy):
            continue
        i = np.searchsorted(mt, t, side="right")-1
        if i < 0:
            continue
        if sub == "fine_funnel":
            # Spout/receiver work starts on its own measured clock.
            deposit(obs.power_w_48k, t, max(power*frame, energy))
            continue
        if arrivals:
            continue
        if sub in {"mineral_pour", "bead_dry_bowl", "water_plunge"}:
            # A compressed receiver meter is not an independent cup contact.
            continue
        if sub == "block_drop" and widths[i] <= widths[0]:
            continue
        if sub == "shake_pour":
            if tilt[i] > math.atan2(cup_h*(1-fill), cup_r):
                head = max(radius, heights[i]+(cup_h-heights[0])*math.cos(tilt[i])-cup_r*math.sin(tilt[i]))
                per_grain = mass*G*head
                work = max(energy, power*frame)
                count = min(source_count-received, round(work/per_grain))
                if count > 0:
                    share = min(per_grain, work/count)
                    for offset in contact_rng.random(count)*frame:
                        role = "grain" if contact_rng.random() < math.exp(-received*(radius/rx)**2) else "grain_pair"
                        strike(t+offset, share, math.sqrt(2*share/mass), role)
                        received += 1
                continue
            if emptied[i]:
                if heights[i] <= heights[0]+radius and "impact" in kind:
                    strike(t, energy, None, "set_down")
                continue
        role = "grain"
        speed = math.sqrt(2*G*radius)
        work = max(energy, power*frame)
        if sub in {"scoop", "rake"}:
            if heights[i] >= heights[0] and tilt[i] == 0:
                continue
            if sub == "scoop" and tilt[i] > math.atan(params.get("scoop_friction", obs.contact_mu)):
                # The raised tool is unloading. Free-flight power is not
                # a friction force against the bed. Only arriving joules land.
                work = energy
                # Grip height includes the handle. Project the tool reach
                # and the scoop floor into the vertical at the measured tilt.
                reach = max(obs.specimen_dims_m or (cup_h,))
                rim_z = heights[i] - reach*math.cos(tilt[i]) - props["tool_span_m"]*math.sin(tilt[i])
                head = max(radius, rim_z-bed_depth)
                speed = math.sqrt(2*G*min(head, params.get("scoop_drop_m") or head))
                role = "grain_pair"
            else:
                deposit(obs.power_w_48k, t, power*frame)
                role = "tool_grain"
                work = energy
        elif sub in {"shake_pour", "cup_shake"}:
            role = "dry_chute_grain"
        elif sub == "block_drop":
            # The steel face loads the first layer immediately. The bed
            # rearranges under the remaining dissipated work during the frame.
            # Work in the surface layer can eject grains; deeper layers load
            # in series beneath the block face and carry its compression mode.
            surface_work = work*min(1., 2*radius/max(2*radius, bed_depth))
            strike(t, work-surface_work, math.sqrt(2*work/obs.mass_kg), "bed_compression")
            work = surface_work
            role = "bed_scatter"
        if work <= 0:
            continue
        contacts = min(max(source_count, bed_count, 1), max(1, round(work/(.5*mass*speed**2))))
        for offset in contact_rng.random(contacts)*frame:
            strike(t+offset, work/contacts, math.sqrt(2*work/(mass*contacts)), role)

    obs.events.sort(key=lambda e: e.time_s)
    obs.verified_non_contact = not (obs.events or np.any(obs.power_w_48k) or np.any(obs.aux_power_w_48k))
    return obs
