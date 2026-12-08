"""Body_compiler for the layer2 physics package."""
from __future__ import annotations

from .common import *  # noqa: F401,F403
from .body import BodyGeometrySpec, _body_material, _participating_mass
from .modal.plate import *  # noqa: F401,F403
from .modal.plate import (_block_frequencies, _lid_modal_mass,
                          _loaded_cushion_modes, _plate_area_mean, _plate_f,
                          _plate_modal_mass, _plate_phi, _plate_scale,
                          _sealed_lid_modes, _table_modes, _wood_axes,
                          cantilever_bank, plate_work_fraction)
from .modal.rail import _rail_resonator, _wall_resonator
from .modal.shell import _shell_modes, _shear_patch

def compile_body_resonator(mat: SIMaterialPrior, geom: BodyGeometrySpec,
                           support_table: BodyGeometrySpec | None = None,
                           strike_points: Sequence[tuple[float, float, float]] | None = None,
                           *, contact_load: tuple[BodyGeometrySpec, SIMaterialPrior] | None = None,
                           resolved_contact=False, strike_radii=None,
                           structural_damping_scale: float = 1.0):
    """Compile modal pressure readout and force pickups at each strike.

    Vessels measure z from their floor. Upright walls use centre-relative
    world (dx, dy, dz), with their foot at dz = -height/2.
    """
    if not math.isfinite(structural_damping_scale) or structural_damping_scale <= 0.0:
        raise ValueError("Invalid structural damping scale")
    if strike_points is None:
        strike_points = [(geom.radius_m, 0., geom.dims_m[1])] if geom.shape in SHELLS else [(0., 0., 0.)]
    points = np.asarray(strike_points, dtype=float).reshape(-1, 3)
    if not np.all(np.isfinite(points)):
        raise ValueError("Nonfinite contact position")
    modes = []
    x, y, z = geom.dims_m
    body_mass = geom.mass_kg
    radiation_area = geom.area_m2
    normal_area_ratio = 1.
    seam_share = 0.0
    _, shear_axes = _wood_axes(mat)
    floor_area = radiation_area
    table_mat = _body_material(support_table) if support_table is not None else None

    def add(label, hz, pickup=1., inertia=None, weight=1., extra_eta=0., area=None, wavenumbers=None):
        if 0 < hz <= AUDIO_BAND_HZ:
            modes.append((label, hz, np.broadcast_to(pickup, (len(points),)), inertia or body_mass/2,
                          weight, extra_eta, area or radiation_area, wavenumbers))

    porous = geom.shape in {"flat_table", "porous_mat"} and mat.porosity_fibrous > .5 and mat.loss_factor_eta > .35
    backed_rubber = (geom.shape in {"flat_plate", "flat_table", "porous_mat", "solid_block", "stair_tread"}
                     and geom.support_boundary in {"table_resting", "fixed_static"}
                     and mat.category == "elastomer"
                     and mat.contact_modulus_pa < 30e6 and contact_load is not None)
    if backed_rubber:
        # Shear deformation and lateral bulging dominate the response
        # of a nearly incompressible layer on a rigid backing.
        shear_speed = math.sqrt(mat.contact_modulus_pa/(2*(1+mat.poisson)*mat.density_kg_m3))
        load, _ = contact_load
        # The bench supports normal stress but permits tangential bulging.
        # Bound the coherent half-wave by the pad edges and by the spreading
        # load footprint (one layer depth beyond each side).
        depth, span, area = _shear_patch(geom, load)
        # A slipping bench supports normal stress. Its zero tangential
        # traction gives the depth profile cosh(k*z)/cosh(k*h).
        # Integrate its squared velocity, using tanh to avoid overflow.
        kh = PI*depth/span
        tangent = math.tanh(kh)
        depth_share = .5*(1-tangent**2 + tangent/kh)
        inertia = mat.density_kg_m3*area*depth*depth_share/4
        add("pad_shear", shear_speed/(2*span), inertia=inertia, area=area)
    elif porous:
        phi = mat.porosity_fibrous
        modal_mass = body_mass/2
        if contact_load and geom.support_boundary == "table_resting":
            load, load_mat = contact_load
            frequencies, modal_mass = _loaded_cushion_modes(mat, geom, load, load_mat)
            radiation_area = min(geom.area_m2, PI*(load.radius_m+z)**2)
        else:
            # Unloaded drained-frame slow waves can vent across the whole pad.
            c_slow = mat.wave_speed_m_s*math.sqrt(1-phi)
            drainage = math.sqrt(z*geom.radius_m)
            frequencies = c_slow*np.sqrt(np.arange(1, 5))/(4*drainage)
        for order, hz in enumerate(frequencies, start=1):
            add("compression", hz, inertia=modal_mass/order, weight=1/order, extra_eta=phi)
    elif geom.shape == "solid_block":
        # For isotropic stock with unknown contact orientation, a standing
        # mode samples mean-square displacement 1/2 and normal polarization
        # 1/3. Orthotropic stock uses the resolved principal-axis families.
        overlap = 1. if mat.category == "wood" else 1/math.sqrt(6)
        if geom.face_indentation and geom.support_boundary == "table_resting":
            # At low frequency the whole stock can heave and rock on its supporting
            # asperities even when the bench envelope has not been measured.
            footprint = min(x, y)
            corner_r = math.sqrt(footprint*mat.surface_roughness_m)
            compliance = (1-mat.poisson**2)/mat.contact_modulus_perp_pa
            if support_table:
                bench = table_mat
                compliance += (1-bench.poisson**2)/(bench.contact_modulus_perp_pa or bench.contact_modulus_pa)
            kh = 4*math.sqrt(corner_r)/(3*compliance)
            stiffness = 4*1.5*kh**(2/3)*(body_mass*9.81/4)**(1/3)
            heave = math.sqrt(stiffness/body_mass)/(2*PI)
            joint_loss = math.sqrt(mat.loss_factor_eta)
            add("support_heave", heave, inertia=body_mass, extra_eta=joint_loss)
            for axis, span in enumerate((x, y)):
                # I about the horizontal centroid axis, driven by a signed moment arm.
                lever = np.clip(points[:,axis]/(span/2), -1., 1.)
                rock = heave*math.sqrt(3/(1+(z/span)**2))
                add("support_rock", rock, lever, inertia=body_mass*(1+(z/span)**2)/3,
                    extra_eta=joint_loss)
        for label, f in _block_frequencies(mat, geom.dims_m):
            taper = 1/(1+(f/5800.)**4) if label == "weyl" else 1.
            add(label, f, pickup=overlap, weight=taper)
    elif geom.shape == "stair_tread":
        shear_speed = mat.wave_speed_m_s/math.sqrt(2*(1+mat.poisson))
        for order in range(1, 5):
            # A tread can flex between its constrained ends as well as
            # carry surface waves. Include shear/rotary inertia for thick stock.
            k = (order+.5)*PI/x
            slenderness = (k*z)**2/12
            correction = math.sqrt(1+slenderness*(1+2*(1+mat.poisson)/(5/6)))
            bend = k*k*z*mat.wave_speed_m_s/(math.sqrt(12)*2*PI*correction)
            add("tread_bend", bend, weight=1/order**2, extra_eta=z/x)
            add("surface_wave", .92*shear_speed*order/(2*x), weight=1/order**2,
                extra_eta=min(1., z/x))
    elif geom.shape in {"wire_rack", "solid_cylinder"}:
        length, diameter = (x, y) if geom.shape == "wire_rack" else (y, 2*x)
        for order in range(1, 5):
            k = (order+.5)*PI/length
            freq = k*k*diameter*mat.wave_speed_m_s/(8*PI*math.sqrt(1+(k*diameter/4)**2))
            add("rod_bend", freq, weight=1/order, extra_eta=.035 if geom.is_static else 0.)
        add("rod_axial", mat.wave_speed_m_s/(2*length))
    elif geom.shape == "closed_hollow_box":
        panel_mass = _lid_modal_mass(mat, geom)
        # Perimeter seam shear samples a strip one panel thickness wide.
        # Refer its loss impedance to panel bending using c_L/c_shear.
        seam_share = min(1., 2*geom.wall_thickness_m*(1/x+1/y))
        joint_eta = mat.loss_factor_eta*seam_share/math.sqrt(shear_axes[-1])
        center = _plate_phi(geom, points, 1, 1)
        coupled_hz, modal_mass = _sealed_lid_modes(mat, geom, panel_mass)
        shares = panel_mass / modal_mass
        lid_idx = 0 if shares[0] >= shares[1] else 1
        for k_c, (hz, inertia) in enumerate(zip(coupled_hz, modal_mass)):
            label = "plate_11" if k_c == lid_idx else "cavity"
            share = float(shares[k_c])
            add(label, hz, center, inertia, weight=share, extra_eta=share*joint_eta)
        orders = [(2,1), (1,2), (2,2), (3,1), (1,3), (3,2), (2,3)]
        if resolved_contact:
            # Include the next symmetric families, which a central point
            # excites even with perfectly aligned bodies.
            orders.extend(((3,3),(1,5),(5,1),(3,5),(5,3),(1,7),(7,1)))
        for m, n in orders:
            add(f"plate_{m}{n}", _plate_f(mat, geom, m, n), _plate_phi(geom, points, m, n),
                _lid_modal_mass(mat, geom, m, n), extra_eta=joint_eta)
        # First lateral rail flexure about the thin axis of each perimeter wall.
        # In-plane braces constrain the half-wave between corners.
        for span in (x, y):
            f_frame = _plate_scale(mat, geom.wall_thickness_m)*(4.73/span)**2/(2*PI)
            rail_mass = mat.density_kg_m3*span*z*geom.wall_thickness_m/2
            add("frame", f_frame, 1-center, rail_mass, extra_eta=.04)
    elif geom.shape in SHELLS:
        r, height, gauge = geom.dims_m
        ring, axial, ring_mass, normal_area_ratio = _shell_modes(mat, geom, support_table)
        r_norm = np.linalg.norm(points[:, :2], axis=1)/r
        z_norm = np.abs(points[:, 2])/height
        floor = (r_norm < .45) & (z_norm < .35)
        exposed_wall = geom.shape == "open_cyl_vessel" and geom.support_boundary != "nested_in_vessel"
        for order, (fr, fa) in enumerate(zip(ring, axial), start=2):
            # Magnitude envelope of the degenerate sin/cos circumferential pair;
            # centered axisymmetric floor loads have zero projection onto n >= 2.
            shell = np.where(floor, .65*np.minimum(r_norm, 1.)**2, 1.)
            # A circumferential half-wave occupies a fraction 2/n of
            # the lowest mode's rim. The pressure readout already includes
            # the participating area and the modal velocity.
            coherence = 2/order if resolved_contact and not (contact_load and contact_load[0].shape in SHELLS) else (2/order)**3
            wall_area = radiation_area
            inertia = ring_mass
            if exposed_wall:
                # Integral of the squared standing-wave velocity on the wall:
                # azimuthal and base-to-lip half-wave averages are both 1/2.
                # The inextensional ring carries tangential velocity v_r/n.
                wall_area = 2*PI*r*height/4
                inertia = mat.density_kg_m3*gauge*wall_area*(1+1/order**2)
                # A coherent lobe spans pi*r/n along the circumference.
                coherence = 2/order
            bend = _plate_scale(mat, gauge)/(2*PI*r*r)*((PI*r/(2*height))**2+order**2)
            add("shell", fr, shell, inertia=inertia, weight=coherence, area=wall_area)
            add("axial_shell", fa, shell*math.sqrt(bend/fa), weight=.5*coherence, area=wall_area)
        if geom.shape == "thin_bowl_shell":
            # Lowest axisymmetric cap mode with meridional curvature and bending.
            curvature = 2*height/(r*r+height*height)
            breath = mat.wave_speed_m_s*curvature/(2*PI*math.sqrt(1-mat.poisson**2))
            add("axisymmetric", math.hypot(breath, _plate_scale(mat, gauge)/r**2), weight=gauge/r)
        if geom.shape == "open_cyl_vessel":
            floor_r = geom.floor_radius_m or r
            floor_area = PI*floor_r**2
            floor_r_norm = np.linalg.norm(points[:, :2], axis=1)/floor_r
            floor_mass = mat.density_kg_m3 * floor_area*geom.wall_thickness_m/3
            # Circular plate dimensionless eigenvalues for the first simply
            # supported axisymmetric and nonaxisymmetric floor families.
            floor_deflection = np.maximum(0., 1-floor_r_norm**2)*floor
            for eigenvalue, participation in ((4.98, floor_deflection),
                                              (13.94, floor_deflection*np.minimum(floor_r_norm, 1.)*3*math.sqrt(3)/2)):
                add("floor", eigenvalue*_plate_scale(mat, geom.wall_thickness_m)/(2*PI*floor_r**2),
                    participation, floor_mass, weight=(4.98/eigenvalue)**2, area=floor_area)
            if geom.support_boundary == "table_resting":
                # The axisymmetric longitudinal quarter-wave strains the wall at
                # its foot. Poisson contraction converts axial to radial motion.
                k_axial = PI/(2*height)
                radial = mat.poisson*r*k_axial
                add("wall_junction", mat.wave_speed_m_s*k_axial/(2*PI),
                    floor_deflection, inertia=mat.density_kg_m3*PI*r*gauge*height,
                    area=2*PI*r*height*radial**2/2)
            add("air_column", C_AIR/(4*(height+.61*r)), floor.astype(float), RHO_AIR*PI*r*r*(height+.61*r)/2)
    elif geom.shape == "solid_sphere":
        cs = mat.wave_speed_m_s/math.sqrt(2*(1+mat.poisson))
        for order in range(2, 6):
            add("spheroidal", cs*math.sqrt((order-1)*(order+2))/(2*PI*x), weight=1/order)
    elif geom.support_boundary == "rail_supported" and resolved_contact and geom.shape in {"flat_plate", "flat_table"}:
        return _rail_resonator(mat, geom, points, support_table, contact_load, strike_radii,
                               structural_damping_scale=structural_damping_scale)
    elif geom.shape == "fixed_wall":
        return _wall_resonator(mat, geom, points, support_table, structural_damping_scale)
    elif geom.shape == "flat_plate":
        # Plate bending mobility is concentrated in the lowest spatial orders.
        # Apply the point load with its actual sign at each strike coordinate.
        for m,n,hz in _table_modes(mat, geom):
            add("plate", hz, _plate_phi(geom, points, m, n), inertia=_plate_modal_mass(geom, body_mass, m, n),
                weight=1. if resolved_contact else 1/(m*n)**2, area=geom.area_m2/(m*n))
    else:
        for m, n, hz in _table_modes(mat, geom):
            add("plate", hz, inertia=body_mass/4, wavenumbers=(m*PI/x, n*PI/y))

    if (support_table and geom.support_boundary == "table_resting"
            and geom.shape in {"solid_sphere", "solid_block", "thin_bowl_shell"} and not backed_rubber):
        table_modal_mass = support_table.mass_kg/4
        coupling = body_mass/(body_mass+table_modal_mass)
        if geom.shape == "thin_bowl_shell":
            # A cap transfers normal work to its base over a narrow foot ring.
            coupling *= min(1., 2*geom.dims_m[2]/geom.radius_m)
        if mat != table_mat:
            # Transmitted work across a dissimilar stock/bench interface.
            z1 = mat.density_kg_m3*mat.wave_speed_m_s
            z2 = table_mat.density_kg_m3*table_mat.wave_speed_m_s
            coupling *= 4*z1*z2/(z1+z2)**2
        length, width, thickness = support_table.dims_m
        edge_share = min(1., 2*thickness*(1/length+1/width))
        # The edge joint is loaded in shear by flexure in the grain direction.
        shear_ratio = _wood_axes(table_mat)[1][0]
        edge_loss = edge_share*math.sqrt(table_mat.loss_factor_eta/shear_ratio)
        for m, n, f in _table_modes(table_mat, support_table):
            # The coupled receiver radiates from a tabletop lobe. Average
            # the mode shape over the block's contact face.
            foot = np.prod(np.sinc(np.array([m*x, n*y])/(2*np.array(support_table.dims_m[:2]))))
            if geom.shape == "solid_sphere":
                # Tangential impulse of a rolling solid sphere, I=2mR^2/5,
                # is limited by both contact friction and tangential inertia.
                foot *= min(mat.mu_dynamic, 2/7)
            add("table", f, inertia=table_modal_mass, weight=math.sqrt(coupling),
                # RMS of sin(m*pi*x/L) sin(n*pi*y/W) for an unknown
                # tabletop location. One point cannot excite every antinode.
                pickup=.5*foot, extra_eta=edge_loss, area=support_table.area_m2/(4*m*n))

    modes.sort(key=lambda row: row[1])
    labels = tuple(row[0] for row in modes)
    f = np.array([row[1] for row in modes], dtype=float)
    mass = np.array([row[3] for row in modes], dtype=float)
    weights = np.array([row[4] for row in modes], dtype=float)
    if geom.shape in {"solid_block", "flat_plate", "stair_tread", "wire_rack"} and f.size:
        # Local mobility weakens above the first transverse transit band.
        corner = mat.wave_speed_m_s/(2*max(geom.dims_m)*math.sqrt(2*(1+mat.poisson)))
        if "support_heave" in labels and not resolved_contact:
            shear_band = mat.wave_speed_m_s*math.sqrt(min(_wood_axes(mat)[1]))/(2*PI*max(geom.dims_m))
            corner = math.hypot(heave, shear_band)
        weights /= 1+(f/corner)**2
    weights /= max(weights.sum(), 1.)
    phi = np.array([row[2] for row in modes], dtype=float).T.reshape(len(points), len(modes)) if modes else np.empty((len(points), 0))
    # For impulse J <= 2*m_red*v, sum(pickup^2/m_mode) <= 1/(4*m_body)
    # bounds the two banks' total kinetic energy by the incoming relative energy.
    local_mass = _participating_mass(mat, geom, contact_load[0]) if contact_load else body_mass
    if geom.is_static and contact_load:
        local_mass = max(local_mass, contact_load[0].mass_kg)
    pickup = phi * .5*np.sqrt(weights*mass/local_mass) if modes else phi
    areas = np.array([row[6] for row in modes], dtype=float)
    ka = 2*PI*f*np.sqrt(areas/PI)/C_AIR
    sigma = ka**2/(1+ka**2)
    # Patch coherence decreases with modal order. Energy weights sum to unity.
    # An impermeable backing returns pore flow to the radiating face.
    velocity_fraction = 1. if porous and geom.support_boundary == "table_resting" else 1-mat.porosity_fibrous
    resistance = AIR_IMPEDANCE*areas*sigma*weights*velocity_fraction**2
    base_motion = np.isin(labels, ("support_heave","support_rock"))
    resistance[base_motion] = AIR_IMPEDANCE*areas[base_motion]*sigma[base_motion]*velocity_fraction**2
    if geom.shape == "flat_plate" and not backed_rubber:
        # Each lobe radiates across its area. The excitation weights have
        # already partitioned the impulse between the modes.
        resistance = AIR_IMPEDANCE*areas*sigma*velocity_fraction**2
    tabletop = np.asarray(labels, dtype=str) == "table"
    # A receiving plate lobe has its own radiation resistance derived purely from table_mat.
    if np.any(tabletop) and table_mat is not None:
        vf_table = 1. - table_mat.porosity_fibrous
        resistance[tabletop] = AIR_IMPEDANCE*areas[tabletop]*sigma[tabletop]*vf_table**2
    mouth = np.asarray(labels, dtype=str) == "air_column"
    if np.any(mouth):
        # A bottom piston accelerates the column across its actual floor disk area.
        floor_stock = mat.density_kg_m3*floor_area*geom.wall_thickness_m
        piston_mass = 4/3*floor_stock
        if geom.support_boundary == "table_resting":
            # Axial displacement falling linearly from base to rim has
            # mean-square participation 1/3. Backing motion is local to the foot.
            piston_mass += max(0., geom.mass_kg-floor_stock)/3
            if support_table:
                depth = min(support_table.dims_m[2], math.sqrt(floor_area/PI))
                piston_mass += table_mat.density_kg_m3*floor_area*depth/3
            floor_modes = np.asarray(labels) == "floor"
            pickup[:, floor_modes] *= np.sqrt(mass[floor_modes]/(mass[floor_modes]+piston_mass))
        piston = 4*mass[mouth]/(PI*(piston_mass+2*mass[mouth]))
        if geom.support_boundary == "table_resting":
            # The 4/3 floor inertance is referred to mean disk velocity
            # (mean square = 1/3, squared mean = 1/4). Continuity transfers
            # this velocity to the larger mouth through their area ratio.
            piston *= floor_area/(PI*x*x)
        pickup[:, mouth] = phi[:, mouth]*np.minimum(piston, .5*np.sqrt(weights[mouth]*mass[mouth]/local_mass))
    # Full unflanged mouth, low-ka monopole resistance rho*c*A*(ka)^2/4.
    resistance[mouth] = AIR_IMPEDANCE*radiation_area*ka[mouth]**2/(4+ka[mouth]**2)
    if normal_area_ratio != 1.:
        resistance[np.isin(labels, ("shell", "axial_shell"))] *= normal_area_ratio
    if geom.shape == "open_cyl_vessel":
        # Mean of the parabolic floor deflection across the disk reduces effective radiating area by 1/2.
        floor_modes = np.asarray(labels, dtype=str) == "floor"
        resistance[floor_modes] *= .25
        if geom.support_boundary == "table_resting" and np.any(floor_modes):
            # The floor and wall share the lowest axisymmetric coordinate.
            # Its rim slope is 2/R. Wall motion z*exp(-z/L) per unit
            # rotation has squared integral L^3/4 on a tall shell.
            length = math.sqrt(x*z)/(3*(1-mat.poisson**2))**.25
            h = 2*y/length
            integral = length**3/4 * (1-math.exp(-h)*(1+h+h*h/2))
            side_area = 2*PI*x*(2/floor_r)**2*integral
            j = np.flatnonzero(floor_modes)[0]
            resistance[j] += AIR_IMPEDANCE*side_area*sigma[j]*weights[j]
    # True hemispherical radiation resistance includes image-source interference (1 + sinc(4*f*H/c))
    # for wall radiation above a rigid table; solid-angle focusing (4pi -> 2pi) enters pressure gain separately.
    resistance_power = resistance.copy()
    if geom.shape == "open_cyl_vessel" and geom.support_boundary == "table_resting":
        wall = np.isin(labels, ("shell", "axial_shell", "wall_junction", "air_column", "floor"))
        resistance_power[wall] *= np.maximum(0.0, 1.0 + np.sinc(4.0 * f[wall] * geom.dims_m[1] / C_AIR))

    # Separate structural loss from radiation loss; table modes use table_mat purely (order-invariant!).
    eta_struct = mat.loss_factor_eta*(np.maximum(f, 1.)/250.)**mat.eta_freq_exp + np.array([row[5] for row in modes], dtype=float)
    if np.any(tabletop) and table_mat is not None:
        eta_struct[tabletop] = (
            table_mat.loss_factor_eta*(np.maximum(f[tabletop], 1.)/250.)**table_mat.eta_freq_exp
            + np.array([row[5] for row in modes], dtype=float)[tabletop]
            + table_mat.loss_factor_eta + .004
        )
    non_table = ~tabletop
    if geom.shape == "open_cyl_vessel" and geom.support_boundary == "table_resting":
        # Base contact samples the bending boundary layer of the upright wall.
        edge_length = math.sqrt(x*z)/(3*(1-mat.poisson**2))**.25
        base_share = min(1., edge_length/y)
        eta_struct[non_table] += base_share*math.sqrt(2*mat.loss_factor_eta)
        if table_mat is not None:
            eta_struct[non_table] += base_share*table_mat.loss_factor_eta

    elif geom.support_boundary in {"table_resting", "edge_clamped"}:
        eta_struct[non_table] += mat.loss_factor_eta + .004
    if geom.support_boundary in {"fixed_static", "wire_rack", "rail_supported"} and geom.shape not in SHELLS:
        eta_struct[non_table] += min(.15, geom.dims_m[2]/max(geom.dims_m))
    if geom.shape == "thin_bowl_shell" and mat.category in {"ceramic", "glass"}:
        joint_loss = {"table_resting": .025, "wire_rack": .014, "fixed_static": .025}.get(geom.support_boundary, 0.)
        if joint_loss:
            # Flexural strain near the foot occupies a boundary layer of width sqrt(R*h).
            eta_struct[non_table] += joint_loss + math.sqrt(mat.loss_factor_eta*geom.dims_m[2]/geom.radius_m)
    if geom.shape == "closed_hollow_box" and not backed_rubber:
        # Flexural work cycles across four glued edges; account for the returning bending wave.
        eta_struct[non_table] += 2*seam_share*math.sqrt(2*mat.loss_factor_eta/shear_axes[-1])

    # Scale ONLY structural loss on non-table, non-air-column modes before combining with radiation loss.
    structural_mask = ~np.isin(labels, ("table", "air_column"))
    if geom.support_boundary != "free":
        eta_struct[structural_mask] *= structural_damping_scale
    if geom.shape == "open_cyl_vessel" and geom.support_boundary == "table_resting":
        eta_struct[non_table] += base_share*geom.mount_damping_ns_m/(2*PI*f[non_table]*mass[non_table])
    eta_rad = np.divide(resistance_power, 2*PI*f*mass, out=np.zeros_like(f), where=(f > 0) & (mass > 0))
    eta = eta_struct + eta_rad
    rt = np.log(1000.)/(PI*eta*f) if len(f) else np.zeros(0, dtype=float)
    if geom.support_boundary == "nested_in_vessel" or (contact_load and contact_load[0].support_boundary == "nested_in_vessel"):
        # Leakage into air and rim support bounds the free shell lifetime.
        rt = np.minimum(rt, .26)
    if porous:
        # Enforce the measured-amplitude pole Q as well as the loss-factor bound.
        eta = np.maximum(eta, 1/2.2)
        rt = np.minimum(np.log(1000.)/(PI*eta*f), .018)
    if np.any(mouth):
        # Plane-wave boundary-layer attenuation in a circular tube (dry air at
        # room temperature), plus power carried away through its open end.
        omega = 2*PI*f[mouth]
        viscothermal_rate = np.sqrt(1.5e-5*omega/2)/x*(1+.4/math.sqrt(.71))
        rate = viscothermal_rate + resistance[mouth]/(2*mass[mouth])
        rt[mouth] = np.log(1000.)/rate
    # Keep total loss_eta strictly consistent with final rt60_s across every mode.
    if len(f):
        eta = np.log(1000.)/(PI*f*rt)
    # A modal radiator cannot emit more power than is lost by that oscillator.
    damping = 2*mass*np.log(1000.)/rt if len(f) else np.zeros(0, dtype=float)
    resistance_bounded = np.minimum(resistance_power, damping)
    pressure_norm = max(1., float(np.sum(np.divide(resistance_bounded, damping, out=np.zeros_like(damping), where=damping > 0))))
    gain = np.sqrt(AIR_IMPEDANCE/(4*PI)*resistance_bounded/pressure_norm)
    if np.any(tabletop) and support_table is not None:
        # Solid-angle focusing into upper hemisphere (2*pi) at high ka; total radiated power stays bounded.
        ka_table = 2*PI*f[tabletop]*support_table.radius_m/C_AIR
        gain[tabletop] *= np.sqrt(1. + ka_table**2/(1.+ka_table**2))
    if geom.shape == "open_cyl_vessel" and geom.support_boundary == "table_resting":
        # Upper-hemisphere solid-angle focusing factor (sqrt(2) for 2*pi vs 4*pi);
        # interference factor (1 + sinc(4*f*H/c)) is already inside resistance_bounded!
        wall = np.isin(labels, ("shell", "axial_shell", "wall_junction", "air_column", "floor"))
        gain[wall] *= math.sqrt(2.0)
    wavevectors = (np.array([row[7] or (0., 0.) for row in modes])
                   if any(row[7] is not None for row in modes) else None)
    return ModalBank(f, rt, mass, gain, pickup, labels, eta, plate_wavenumbers=wavevectors)
