"""Body resonator mode families for shells."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import C_AIR, PI, RHO_AIR
from ...core.shapes import SHELLS
from ..faces import cap, disk, disk_piston, wall
from ..modal.plate import _plate_scale
from ..modal.shell import _shell_modes


def _add_shell(state, add, bowl: bool):
    """Add ring, axial and vessel-floor families of a shell body."""
    r, height, gauge = state.geom.dims_m
    ring, axial, ring_mass, state.normal_area_ratio = _shell_modes(state.mat, state.geom, state.support_table)

    def shell_face(order, axial_mode):
        if bowl:
            return cap(r, height, (order, axial_mode))
        return wall(r, height, (order, axial_mode))

    r_norm = np.linalg.norm(state.points[:, :2], axis=1)/r
    z_norm = np.abs(state.points[:, 2])/height
    floor = (r_norm < .45) & (z_norm < .35)
    exposed_wall = not bowl and state.geom.support_boundary != "nested_in_vessel"
    for order, (fr, fa) in enumerate(zip(ring, axial), start=2):
        # Magnitude envelope of the degenerate sin/cos circumferential pair;
        # centered axisymmetric floor loads have zero projection onto n >= 2.
        shell = np.where(floor, .65*np.minimum(r_norm, 1.)**2, 1.)
        # A circumferential half-wave occupies a fraction 2/n of
        # the lowest mode's rim. The pressure readout already includes
        # the participating area and the modal velocity.
        coherence = 2/order if state.resolved_contact and not (state.contact_load and state.contact_load[0].shape in SHELLS) else (2/order)**3
        wall_area = state.radiation_area
        inertia = ring_mass
        if exposed_wall:
            # Integral of the squared standing-wave velocity on the wall:
            # azimuthal and base-to-lip half-wave averages are both 1/2.
            # The inextensional ring carries tangential velocity v_r/n.
            wall_area = 2*PI*r*height/4
            inertia = state.mat.density_kg_m3*gauge*wall_area*(1+1/order**2)
            # A coherent lobe spans pi*r/n along the circumference.
            coherence = 2/order
        bend = _plate_scale(state.mat, gauge)/(2*PI*r*r)*((PI*r/(2*height))**2+order**2)
        add("shell", fr, shell, inertia=inertia, weight=coherence, area=wall_area,
            face=shell_face(order, 0))
        add("axial_shell", fa, shell*math.sqrt(bend/fa), weight=.5*coherence,
            area=wall_area, face=shell_face(order, 1))
    if bowl:
        # Lowest axisymmetric cap mode with meridional curvature and bending.
        curvature = 2*height/(r*r+height*height)
        breath = state.mat.wave_speed_m_s*curvature/(2*PI*math.sqrt(1-state.mat.poisson**2))
        add("axisymmetric", math.hypot(breath, _plate_scale(state.mat, gauge)/r**2),
            weight=gauge/r, face=cap(r, height, (0, 0)))
    if not bowl:
        _add_vessel_floor(state, add, r, height, gauge, floor)


def _add_vessel_floor(state, add, r, height, gauge, floor):
    """Add floor-plate, wall-junction and air-column families of a vessel."""
    state.floor_r = state.geom.floor_radius_m or r
    state.floor_area = PI*state.floor_r**2
    floor_r_norm = np.linalg.norm(state.points[:, :2], axis=1)/state.floor_r
    floor_mass = state.mat.density_kg_m3 * state.floor_area*state.geom.wall_thickness_m/3
    # Circular plate dimensionless eigenvalues for the first simply
    # supported axisymmetric and nonaxisymmetric floor families.
    floor_deflection = np.maximum(0., 1-floor_r_norm**2)*floor
    families = ((4.98, floor_deflection),
                (13.94, floor_deflection*np.minimum(floor_r_norm, 1.)*3*math.sqrt(3)/2))
    for index, (eigenvalue, participation) in enumerate(families):
        add("floor", eigenvalue*_plate_scale(state.mat, state.geom.wall_thickness_m)/(2*PI*state.floor_r**2),
            participation, floor_mass, weight=(4.98/eigenvalue)**2, area=state.floor_area,
            face=disk(state.floor_r, index))
    if state.geom.support_boundary == "table_resting":
        # The axisymmetric longitudinal quarter-wave strains the wall at
        # its foot. Poisson contraction converts axial to radial motion.
        k_axial = PI/(2*height)
        radial = state.mat.poisson*r*k_axial
        add("wall_junction", state.mat.wave_speed_m_s*k_axial/(2*PI),
            floor_deflection, inertia=state.mat.density_kg_m3*PI*r*gauge*height,
            area=2*PI*r*height*radial**2/2,
            face=wall(r, height, (0, 1)))
    add("air_column", C_AIR/(4*(height+.61*r)), floor.astype(float),
        RHO_AIR*PI*r*r*(height+.61*r)/2, face=disk_piston(r))
