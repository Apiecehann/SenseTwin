"""Body resonator mode families for hollow boxes and shells."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import C_AIR, PI, RHO_AIR
from ...core.shapes import SHELLS
from ..faces import cap, cosine_tread, disk, disk_piston, panel, wall
from ..modal.plate import (
    _lid_modal_mass,
    _plate_f,
    _plate_is_clamped,
    _plate_phi,
    _plate_scale,
    _sealed_lid_modes,
)
from ..modal.shell import _shell_modes
from .environment import enclosed_face


def _add_hollow_box(state, add):
    """Add sealed-lid, panel and frame families of a closed box."""
    panel_mass = _lid_modal_mass(state.mat, state.geom)
    # Perimeter seam shear samples a strip one panel thickness wide.
    # Refer its loss impedance to panel bending using c_L/c_shear.
    state.seam_share = min(1., 2*state.geom.wall_thickness_m*(1/state.x+1/state.y))
    joint_eta = state.mat.loss_factor_eta*state.seam_share/math.sqrt(state.shear_axes[-1])
    center = _plate_phi(state.geom, state.points, 1, 1)
    coupled_hz, modal_mass = _sealed_lid_modes(state.mat, state.geom, panel_mass)
    shares = panel_mass / modal_mass
    lid_idx = 0 if shares[0] >= shares[1] else 1
    boundary = "clamped" if _plate_is_clamped(state.geom) else "supported"
    # The panels radiate outward; their other side is the box's own cavity.
    back = enclosed_face(state.geom.dims_m[2])
    for k_c, (hz, inertia) in enumerate(zip(coupled_hz, modal_mass)):
        label = "plate_11" if k_c == lid_idx else "cavity"
        share = float(shares[k_c])
        add(label, hz, center, inertia, weight=share, extra_eta=share*joint_eta,
            face=panel(state.geom.dims_m, (1, 1), boundary, back=back))
    orders = [(2,1), (1,2), (2,2), (3,1), (1,3), (3,2), (2,3)]
    if state.resolved_contact:
        # Include the next symmetric families, which a central point
        # excites even with perfectly aligned bodies.
        orders.extend(((3,3),(1,5),(5,1),(3,5),(5,3),(1,7),(7,1)))
    for m, n in orders:
        add(f"plate_{m}{n}", _plate_f(state.mat, state.geom, m, n), _plate_phi(state.geom, state.points, m, n),
            _lid_modal_mass(state.mat, state.geom, m, n), extra_eta=joint_eta,
            face=panel(state.geom.dims_m, (m, n), boundary, back=back))
    # First lateral rail flexure about the thin axis of each perimeter wall.
    # In-plane braces constrain the half-wave between corners.
    for span in (state.x, state.y):
        f_frame = _plate_scale(state.mat, state.geom.wall_thickness_m)*(4.73/span)**2/(2*PI)
        rail_mass = state.mat.density_kg_m3*span*state.z*state.geom.wall_thickness_m/2
        add("frame", f_frame, 1-center, rail_mass, extra_eta=.04,
            face=cosine_tread(span, state.z, 0))


def _add_shell(state, add):
    """Add ring, axial and vessel-floor families of a shell body."""
    r, height, gauge = state.geom.dims_m
    ring, axial, ring_mass, state.normal_area_ratio = _shell_modes(state.mat, state.geom, state.support_table)
    bowl = state.geom.shape == "thin_bowl_shell"

    def shell_face(order, axial_mode):
        if bowl:
            return cap(r, height, (order, axial_mode))
        return wall(r, height, (order, axial_mode))

    r_norm = np.linalg.norm(state.points[:, :2], axis=1)/r
    z_norm = np.abs(state.points[:, 2])/height
    floor = (r_norm < .45) & (z_norm < .35)
    exposed_wall = state.geom.shape == "open_cyl_vessel" and state.geom.support_boundary != "nested_in_vessel"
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
    if state.geom.shape == "open_cyl_vessel":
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
