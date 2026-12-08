"""Granular surface materials and discharge models."""
import math
import re
import numpy as np
from ...evidence.vessels import funnel_head
from ...evidence.materials import material_name
from ...core.contact_law import hertz_duration, reduced_modulus
from ...material.si.catalog import resolve_si_material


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
