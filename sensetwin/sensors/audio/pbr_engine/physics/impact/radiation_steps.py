"""Per-event direct radiation assembled from the two contact endpoints."""
from __future__ import annotations

import math

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI, RHO_AIR
from .fields import _dipole_cross_integral, _volume_radiators


def _event_radiation(state, law, m, v, dynamic, indentation, peak_force,
                      patch, radius):
    """Resolve directivity, texture, radiators and bending fronts."""
    cutoff = min(.8/law.tau_c_s, 8500.)
    direct, direct_cutoff = _direct_amplitude(state, law)
    texture = _texture(state, law, direct, radius)
    compliances = _surface_compliances(state, dynamic)
    radiators, fronts, skin = [], [], 0.
    endpoints = _endpoints(state)
    for index, (mat, geom, other, mass, bank) in enumerate(endpoints):
        side = _radiate_side(state, mat, geom, other, mass, bank, law, v,
                             indentation, peak_force, patch, radius)
        side_radiators, side_fronts, side_skin = side
        radiators.extend(side_radiators)
        fronts.extend(side_fronts)
        skin += _skin(mat, geom, patch, compliances, index, side_skin)
    puff = math.hypot(*(port.puff_pa_per_n for port in radiators))
    return (cutoff, direct, direct_cutoff, texture, puff, radiators,
            skin, fronts)


def _direct_amplitude(state, law):
    """Use projected-body radiation for measured strikes, dipole otherwise."""
    if (state.ev.measured_load is None or state.rail_punch
            or not state.resolved):
        return _dipole_amplitude(state, law), 0.0
    return _measured_amplitude(state, law), _measured_cutoff(state)


def _measured_amplitude(state, law):
    """Coherent compact-body pressure per force from projected face areas."""
    normal = state.ev.normal
    first = _area_per_mass(state.geom_a, state.ma, state.geom_a.is_static,
                           normal)
    second = _area_per_mass(state.geom_b, state.mb, state.geom_b.is_static,
                            normal)
    alpha = PI * _dipole_separation(state) / max(C_AIR * law.tau_c_s,
                                                1.0e-12)
    mean_sq = max(
        0.0, first * first + second * second
        - 2.0 * first * second * math.exp(-0.3 * alpha * alpha))
    return RHO_AIR * (1.0 - state.pore) ** 2 * math.sqrt(mean_sq) / (
        4.0 * PI)


def _area_per_mass(geom, mass, is_static, normal):
    if is_static:
        return 0.0
    return _projected_area(geom, normal) / mass


def _projected_area(geom, normal):
    if geom.contact_model != "block" or normal is None:
        return geom.area_m2
    x, y, z = geom.dims_m
    nx, ny, nz = (abs(value) for value in normal)
    return nx * y * z + ny * x * z + nz * x * y


def _measured_cutoff(state):
    areas = [_projected_area(geom, state.ev.normal)
             for geom, static in ((state.geom_a, state.geom_a.is_static),
                                  (state.geom_b, state.geom_b.is_static))
             if not static]
    radius = math.sqrt(max(areas) / PI)
    return C_AIR / (2.0 * PI * radius)


def piston_radiation_resistance(area_m2: float, frequency_hz: float) -> float:
    """Free-field piston resistance closing the power as R times v^2."""
    if area_m2 <= 0.0 or frequency_hz <= 0.0:
        raise ValueError("Piston area and frequency must be positive")
    radius = math.sqrt(area_m2 / PI)
    wavenumber = 2.0 * PI * frequency_hz / C_AIR
    ka = wavenumber * radius
    return (AIR_IMPEDANCE * area_m2 * area_m2 * wavenumber ** 2
            / (4.0 * PI * (1.0 + ka * ka)))


def _texture(state, law, direct, radius):
    rough = min(1., state.roughness/radius)
    return (direct/law.tau_c_s * math.sqrt(rough)*(1-state.pore)
            / (1+(state.transit/law.tau_c_s)**2))


def _surface_compliances(state, dynamic):
    geometries = (state.geom_a, state.geom_b)
    return [
        (1.0-mat.poisson**2)
        / (mat.contact_modulus_perp_pa if geom.face_indentation
           else mat.contact_modulus_pa)
        for mat, geom in zip(dynamic, geometries)
    ]


def _endpoints(state):
    return (
        (state.mat_a, state.geom_a, state.geom_b, state.ma, state.banks[0]),
        (state.mat_b, state.geom_b, state.geom_a, state.mb, state.banks[1]),
    )


def _radiate_side(state, mat, geom, other, mass, bank, law, v, indentation,
                  force, patch, radius):
    from .panel_fronts import _bending_front

    state.mat, state.bank = mat, bank
    acoustic_patch = _acoustic_patch(geom, patch, indentation, radius)
    other_mat = state.mat_b if mat is state.mat_a else state.mat_a
    radiators = _volume_radiators(
        mat, geom, other, mass, bank, acoustic_patch, other_mat=other_mat)
    front = _bending_front(state, mat, geom, other, law, v, force, patch)
    fronts = () if front is None else front
    return radiators, fronts, _elastomer_skin(mat, geom, patch)


def _acoustic_patch(geom, patch, indentation, radius):
    # In a thin bonded layer the backing carries part of the force.
    # Footprint follows indentation geometry, not half-space force alone.
    porous = geom.contact_model == "porous_layer"
    if geom.is_static and porous:
        return min(patch, math.sqrt(radius*indentation))
    return patch


def _elastomer_skin(mat, geom, patch):
    if geom.contact_model == "sphere" and mat.category == "elastomer":
        return min(geom.radius_m, patch)
    return 0.


def _skin(mat, geom, patch, compliances, index, skin_patch):
    if skin_patch == 0.:
        return 0.
    total = sum(compliances)
    share = compliances[index]/total if total > 0.0 else 0.5
    return RHO_AIR*geom.radius_m*skin_patch*share/(4*geom.mass_kg)


def _dipole_amplitude(state, law):
    """Signed compact dipole pressure at one metre."""
    # Signed compact accelerating-body dipole at 1 m with equal-and-opposite
    # forces (+F on A, -F on B) and center-to-center propagation phase delay.
    # A shell reduces only its own displaced-volume contribution.
    if state.rail_punch:
        return RHO_AIR/(2*C_AIR)*3*state.u_a/(4*PI*math.sqrt(3))
    separation = _dipole_separation(state)
    alpha = PI*separation/max(C_AIR*law.tau_c_s, 1.0e-12)
    # The cross term is the coherent interference of the two centres. The
    # square root that follows is a broadband pulse average, not a magnitude
    # sum: a contact pulse has no single phase to carry at one frequency.
    mean_sq = max(
        0.0, (state.u_a*state.u_a + state.u_b*state.u_b)/3.0
        - 2.0*state.u_a*state.u_b*_dipole_cross_integral(alpha))
    direct = ((RHO_AIR/(2*C_AIR) * 3/(4*PI)) * (1-state.pore)**2
              * math.sqrt(mean_sq))
    if _rolling_spheres(state):
        direct *= _rolling_aperture_factor(state, law)
    return direct


def _dipole_separation(state):
    if state.geom_a.support_boundary == "nested_in_vessel":
        return abs(state.dipole_radii[1]-state.dipole_radii[0])
    return state.dipole_radii[0]+state.dipole_radii[1]


def _rolling_spheres(state):
    spheres = (state.geom_a.contact_model
               == state.geom_b.contact_model == "sphere")
    resting = (state.geom_a.support_boundary
               == state.geom_b.support_boundary == "table_resting")
    return spheres and (state.support_table or resting)


def _rolling_aperture_factor(state, law):
    cutoff = min(.8/law.tau_c_s, 8500.)
    aperture = _rolling_aperture(state, cutoff)
    ka = 2*PI*cutoff*aperture/C_AIR
    return 1+ka**2/(1+ka**2)


def _rolling_aperture(state, cutoff):
    if state.support_table:
        return state.support_table.radius_m
    return math.sqrt(2*C_AIR*state.geom_a.radius_m/cutoff)
