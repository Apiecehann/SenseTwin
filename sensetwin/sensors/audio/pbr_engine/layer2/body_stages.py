"""Body resonator stages: geometry, modes and shares."""
from __future__ import annotations
from .common import *  # noqa: F401,F403
from .body import BodyGeometrySpec, _body_material
from .modal.plate import *  # noqa: F401,F403
from .modal.plate import (_block_frequencies, _lid_modal_mass,
                          _loaded_cushion_modes, _participating_mass,
                          _plate_area_mean, _plate_f,
                          _plate_modal_mass, _plate_phi, _plate_scale,
                          _sealed_lid_modes, _table_modes, _wood_axes,
                          cantilever_bank, plate_work_fraction)
from .modal.rail import _rail_resonator, _wall_resonator
from .modal.shell import _shell_modes, _shear_patch

from ..flow import StageFinished



def _stage_geometry(state):
    """Resolve body geometry, mass and mode labels."""
    if not math.isfinite(state.structural_damping_scale) or state.structural_damping_scale <= 0.0:
        raise ValueError("Invalid structural damping scale")
    if state.strike_points is None:
        state.strike_points = [(state.geom.radius_m, 0., state.geom.dims_m[1])] if state.geom.shape in SHELLS else [(0., 0., 0.)]
    state.points = np.asarray(state.strike_points, dtype=float).reshape(-1, 3)
    if not np.all(np.isfinite(state.points)):
        raise ValueError("Nonfinite contact position")
    state.modes = []
    state.x, state.y, state.z = state.geom.dims_m
    state.body_mass = state.geom.mass_kg
    state.radiation_area = state.geom.area_m2
    state.normal_area_ratio = 1.
    state.seam_share = 0.0


def _stage_body_modes(state):
    """Resolve body mode frequencies and modal mass."""
    _, state.shear_axes = _wood_axes(state.mat)
    state.floor_area = state.radiation_area
    state.table_mat = _body_material(state.support_table) if state.support_table is not None else None
    def add(label, hz, pickup=1., inertia=None, weight=1., extra_eta=0., area=None, wavenumbers=None):
        if 0 < hz <= AUDIO_BAND_HZ:
            state.modes.append((label, hz, np.broadcast_to(pickup, (len(state.points),)), inertia or state.body_mass/2,
                          weight, extra_eta, area or state.radiation_area, wavenumbers))
    state.porous = state.geom.shape in {"flat_table", "porous_mat"} and state.mat.porosity_fibrous > .5 and state.mat.loss_factor_eta > .35
    state.backed_rubber = (state.geom.shape in {"flat_plate", "flat_table", "porous_mat", "solid_block", "stair_tread"}
                     and state.geom.support_boundary in {"table_resting", "fixed_static"}
                     and state.mat.category == "elastomer"
                     and state.mat.contact_modulus_pa < 30e6 and state.contact_load is not None)
    if state.backed_rubber:
        # Shear deformation and lateral bulging dominate the response
        # of a nearly incompressible layer on a rigid backing.
        shear_speed = math.sqrt(state.mat.contact_modulus_pa/(2*(1+state.mat.poisson)*state.mat.density_kg_m3))
        load, _ = state.contact_load
        # The bench supports normal stress but permits tangential bulging.
        # Bound the coherent half-wave by the pad edges and by the spreading
        # load footprint (one layer depth beyond each side).
        state.depth, span, area = _shear_patch(state.geom, load)
        # A slipping bench supports normal stress. Its zero tangential
        # traction gives the depth profile cosh(k*z)/cosh(k*h).
        # Integrate its squared velocity, using tanh to avoid overflow.
        kh = PI*state.depth/span
        tangent = math.tanh(kh)
        depth_share = .5*(1-tangent**2 + tangent/kh)
        inertia = state.mat.density_kg_m3*area*state.depth*depth_share/4
        add("pad_shear", shear_speed/(2*span), inertia=inertia, area=area)
    elif state.porous:
        state.phi = state.mat.porosity_fibrous
        modal_mass = state.body_mass/2
        if state.contact_load and state.geom.support_boundary == "table_resting":
            load, load_mat = state.contact_load
            frequencies, modal_mass = _loaded_cushion_modes(state.mat, state.geom, load, load_mat)
            state.radiation_area = min(state.geom.area_m2, PI*(load.radius_m+state.z)**2)
        else:
            # Unloaded drained-frame slow waves can vent across the whole pad.
            c_slow = state.mat.wave_speed_m_s*math.sqrt(1-state.phi)
            drainage = math.sqrt(state.z*state.geom.radius_m)
            frequencies = c_slow*np.sqrt(np.arange(1, 5))/(4*drainage)
        for order, hz in enumerate(frequencies, start=1):
            add("compression", hz, inertia=modal_mass/order, weight=1/order, extra_eta=state.phi)
    elif state.geom.shape == "solid_block":
        # For isotropic stock with unknown contact orientation, a standing
        # mode samples mean-square displacement 1/2 and normal polarization
        # 1/3. Orthotropic stock uses the resolved principal-axis families.
        overlap = 1. if state.mat.category == "wood" else 1/math.sqrt(6)
        if state.geom.face_indentation and state.geom.support_boundary == "table_resting":
            # At low frequency the whole stock can heave and rock on its supporting
            # asperities even when the bench envelope has not been measured.
            footprint = min(state.x, state.y)
            corner_r = math.sqrt(footprint*state.mat.surface_roughness_m)
            compliance = (1-state.mat.poisson**2)/state.mat.contact_modulus_perp_pa
            if state.support_table:
                bench = state.table_mat
                compliance += (1-bench.poisson**2)/(bench.contact_modulus_perp_pa or bench.contact_modulus_pa)
            kh = 4*math.sqrt(corner_r)/(3*compliance)
            stiffness = 4*1.5*kh**(2/3)*(state.body_mass*9.81/4)**(1/3)
            state.heave = math.sqrt(stiffness/state.body_mass)/(2*PI)
            state.joint_loss = math.sqrt(state.mat.loss_factor_eta)
            add("support_heave", state.heave, inertia=state.body_mass, extra_eta=state.joint_loss)
            for axis, span in enumerate((state.x, state.y)):
                # I about the horizontal centroid axis, driven by a signed moment arm.
                lever = np.clip(state.points[:,axis]/(span/2), -1., 1.)
                rock = state.heave*math.sqrt(3/(1+(state.z/span)**2))
                add("support_rock", rock, lever, inertia=state.body_mass*(1+(state.z/span)**2)/3,
                    extra_eta=state.joint_loss)
        for label, state.f in _block_frequencies(state.mat, state.geom.dims_m):
            taper = 1/(1+(state.f/5800.)**4) if label == "weyl" else 1.
            add(label, state.f, pickup=overlap, weight=taper)
    elif state.geom.shape == "stair_tread":
        shear_speed = state.mat.wave_speed_m_s/math.sqrt(2*(1+state.mat.poisson))
        for order in range(1, 5):
            # A tread can flex between its constrained ends as well as
            # carry surface waves. Include shear/rotary inertia for thick stock.
            k = (order+.5)*PI/state.x
            slenderness = (k*state.z)**2/12
            correction = math.sqrt(1+slenderness*(1+2*(1+state.mat.poisson)/(5/6)))
            bend = k*k*state.z*state.mat.wave_speed_m_s/(math.sqrt(12)*2*PI*correction)
            add("tread_bend", bend, weight=1/order**2, extra_eta=state.z/state.x)
            add("surface_wave", .92*shear_speed*order/(2*state.x), weight=1/order**2,
                extra_eta=min(1., state.z/state.x))
    elif state.geom.shape in {"wire_rack", "solid_cylinder"}:
        state.length, diameter = (state.x, state.y) if state.geom.shape == "wire_rack" else (state.y, 2*state.x)
        for order in range(1, 5):
            k = (order+.5)*PI/state.length
            freq = k*k*diameter*state.mat.wave_speed_m_s/(8*PI*math.sqrt(1+(k*diameter/4)**2))
            add("rod_bend", freq, weight=1/order, extra_eta=.035 if state.geom.is_static else 0.)
        add("rod_axial", state.mat.wave_speed_m_s/(2*state.length))
    elif state.geom.shape == "closed_hollow_box":
        panel_mass = _lid_modal_mass(state.mat, state.geom)
        # Perimeter seam shear samples a strip one panel thickness wide.
        # Refer its loss impedance to panel bending using c_L/c_shear.
        state.seam_share = min(1., 2*state.geom.wall_thickness_m*(1/state.x+1/state.y))
        joint_eta = state.mat.loss_factor_eta*state.seam_share/math.sqrt(state.shear_axes[-1])
        center = _plate_phi(state.geom, state.points, 1, 1)
        coupled_hz, modal_mass = _sealed_lid_modes(state.mat, state.geom, panel_mass)
        shares = panel_mass / modal_mass
        lid_idx = 0 if shares[0] >= shares[1] else 1
        for k_c, (hz, inertia) in enumerate(zip(coupled_hz, modal_mass)):
            label = "plate_11" if k_c == lid_idx else "cavity"
            share = float(shares[k_c])
            add(label, hz, center, inertia, weight=share, extra_eta=share*joint_eta)
        orders = [(2,1), (1,2), (2,2), (3,1), (1,3), (3,2), (2,3)]
        if state.resolved_contact:
            # Include the next symmetric families, which a central point
            # excites even with perfectly aligned bodies.
            orders.extend(((3,3),(1,5),(5,1),(3,5),(5,3),(1,7),(7,1)))
        for m, n in orders:
            add(f"plate_{m}{n}", _plate_f(state.mat, state.geom, m, n), _plate_phi(state.geom, state.points, m, n),
                _lid_modal_mass(state.mat, state.geom, m, n), extra_eta=joint_eta)
        # First lateral rail flexure about the thin axis of each perimeter wall.
        # In-plane braces constrain the half-wave between corners.
        for span in (state.x, state.y):
            f_frame = _plate_scale(state.mat, state.geom.wall_thickness_m)*(4.73/span)**2/(2*PI)
            rail_mass = state.mat.density_kg_m3*span*state.z*state.geom.wall_thickness_m/2
            add("frame", f_frame, 1-center, rail_mass, extra_eta=.04)
    elif state.geom.shape in SHELLS:
        r, height, gauge = state.geom.dims_m
        ring, axial, ring_mass, state.normal_area_ratio = _shell_modes(state.mat, state.geom, state.support_table)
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
            add("shell", fr, shell, inertia=inertia, weight=coherence, area=wall_area)
            add("axial_shell", fa, shell*math.sqrt(bend/fa), weight=.5*coherence, area=wall_area)
        if state.geom.shape == "thin_bowl_shell":
            # Lowest axisymmetric cap mode with meridional curvature and bending.
            curvature = 2*height/(r*r+height*height)
            breath = state.mat.wave_speed_m_s*curvature/(2*PI*math.sqrt(1-state.mat.poisson**2))
            add("axisymmetric", math.hypot(breath, _plate_scale(state.mat, gauge)/r**2), weight=gauge/r)
        if state.geom.shape == "open_cyl_vessel":
            state.floor_r = state.geom.floor_radius_m or r
            state.floor_area = PI*state.floor_r**2
            floor_r_norm = np.linalg.norm(state.points[:, :2], axis=1)/state.floor_r
            floor_mass = state.mat.density_kg_m3 * state.floor_area*state.geom.wall_thickness_m/3
            # Circular plate dimensionless eigenvalues for the first simply
            # supported axisymmetric and nonaxisymmetric floor families.
            floor_deflection = np.maximum(0., 1-floor_r_norm**2)*floor
            for eigenvalue, participation in ((4.98, floor_deflection),
                                              (13.94, floor_deflection*np.minimum(floor_r_norm, 1.)*3*math.sqrt(3)/2)):
                add("floor", eigenvalue*_plate_scale(state.mat, state.geom.wall_thickness_m)/(2*PI*state.floor_r**2),
                    participation, floor_mass, weight=(4.98/eigenvalue)**2, area=state.floor_area)
            if state.geom.support_boundary == "table_resting":
                # The axisymmetric longitudinal quarter-wave strains the wall at
                # its foot. Poisson contraction converts axial to radial motion.
                k_axial = PI/(2*height)
                radial = state.mat.poisson*r*k_axial
                add("wall_junction", state.mat.wave_speed_m_s*k_axial/(2*PI),
                    floor_deflection, inertia=state.mat.density_kg_m3*PI*r*gauge*height,
                    area=2*PI*r*height*radial**2/2)
            add("air_column", C_AIR/(4*(height+.61*r)), floor.astype(float), RHO_AIR*PI*r*r*(height+.61*r)/2)
    elif state.geom.shape == "solid_sphere":
        cs = state.mat.wave_speed_m_s/math.sqrt(2*(1+state.mat.poisson))
        for order in range(2, 6):
            add("spheroidal", cs*math.sqrt((order-1)*(order+2))/(2*PI*state.x), weight=1/order)
    elif state.geom.support_boundary == "rail_supported" and state.resolved_contact and state.geom.shape in {"flat_plate", "flat_table"}:
        raise StageFinished((_rail_resonator(state.mat, state.geom, state.points, state.support_table, state.contact_load, state.strike_radii,
                               structural_damping_scale=state.structural_damping_scale)))
    elif state.geom.shape == "fixed_wall":
        raise StageFinished((_wall_resonator(state.mat, state.geom, state.points, state.support_table, state.structural_damping_scale)))
    elif state.geom.shape == "flat_plate":
        # Plate bending mobility is concentrated in the lowest spatial orders.
        # Apply the point load with its actual sign at each strike coordinate.
        for m,n,hz in _table_modes(state.mat, state.geom):
            add("plate", hz, _plate_phi(state.geom, state.points, m, n), inertia=_plate_modal_mass(state.geom, state.body_mass, m, n),
                weight=1. if state.resolved_contact else 1/(m*n)**2, area=state.geom.area_m2/(m*n))
    else:
        for m, n, hz in _table_modes(state.mat, state.geom):
            add("plate", hz, inertia=state.body_mass/4, wavenumbers=(m*PI/state.x, n*PI/state.y))
    if (state.support_table and state.geom.support_boundary == "table_resting"
            and state.geom.shape in {"solid_sphere", "solid_block", "thin_bowl_shell"} and not state.backed_rubber):
        table_modal_mass = state.support_table.mass_kg/4
        coupling = state.body_mass/(state.body_mass+table_modal_mass)
        if state.geom.shape == "thin_bowl_shell":
            # A cap transfers normal work to its base over a narrow foot ring.
            coupling *= min(1., 2*state.geom.dims_m[2]/state.geom.radius_m)
        if state.mat != state.table_mat:
            # Transmitted work across a dissimilar stock/bench interface.
            z1 = state.mat.density_kg_m3*state.mat.wave_speed_m_s
            z2 = state.table_mat.density_kg_m3*state.table_mat.wave_speed_m_s
            coupling *= 4*z1*z2/(z1+z2)**2
        state.length, width, thickness = state.support_table.dims_m
        edge_share = min(1., 2*thickness*(1/state.length+1/width))
        # The edge joint is loaded in shear by flexure in the grain direction.
        shear_ratio = _wood_axes(state.table_mat)[1][0]
        edge_loss = edge_share*math.sqrt(state.table_mat.loss_factor_eta/shear_ratio)
        for m, n, state.f in _table_modes(state.table_mat, state.support_table):
            # The coupled receiver radiates from a tabletop lobe. Average
            # the mode shape over the block's contact face.
            foot = np.prod(np.sinc(np.array([m*state.x, n*state.y])/(2*np.array(state.support_table.dims_m[:2]))))
            if state.geom.shape == "solid_sphere":
                # Tangential impulse of a rolling solid sphere, I=2mR^2/5,
                # is limited by both contact friction and tangential inertia.
                foot *= min(state.mat.mu_dynamic, 2/7)
            add("table", state.f, inertia=table_modal_mass, weight=math.sqrt(coupling),
                # RMS of sin(m*pi*x/L) sin(n*pi*y/W) for an unknown
                # tabletop location. One point cannot excite every antinode.
                pickup=.5*foot, extra_eta=edge_loss, area=state.support_table.area_m2/(4*m*n))
    state.modes.sort(key=lambda row: row[1])
    state.labels = tuple(row[0] for row in state.modes)
