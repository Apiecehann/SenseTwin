"""Slide for the layer2 physics package."""
from __future__ import annotations

from .common import *  # noqa: F401,F403
from .bank import ModalBank
from .body import BodyGeometrySpec, _body_material
from .body_compiler import compile_body_resonator
from .contact import _contact_radius, hertz_duration, reduced_modulus
from .modal.plate import _plate_scale, _table_modes, plate_work_fraction

@dataclass(frozen=True)
class CompiledSlidePlan:
    mu: float
    strip: str
    roughness_m: float
    grain_depth: float
    cutoff_hz: float
    pressure_per_sqrt_w: float
    receiver: ModalBank
    structural_share: float
    baffle_radius_m: float
    rolling_work_fraction: float = 1.
    bump_slope: float = 0.
    pressure_corner_hz: float = 0.
    normal_pressure_per_sqrt_w: float = 0.
    plate_work_share: float = 1.
    click_corner_hz: float = 0.
    click_share: float = 0.
    correlation_m: float = 0.
    roll_radius_m: float = 0.
    roll_slope: float = 0.
    edge_pressure_per_sqrt_w: float = 0.
    slider: ModalBank | None = None
    slider_share: float = 0.
    hertz_m_per_cuberoot_n: float = 0.
    footprint_width_m: float = 0.
    reference_load_n: float = 0.
    release_corner_hz: float = 0.
    summit_hertz_m_per_cuberoot_n: float = 0.
    surface_profiles: tuple = ()
    pressure_credit_per_w: float | None = None

def _slide_plate_efficiency(mat, geom, cutoff):
    # Band-averaged plate point impedance, 8 sqrt(D rho h), in N s/m.
    h = geom.wall_thickness_m or geom.dims_m[2]
    z_plate = 8*mat.density_kg_m3*h*_plate_scale(mat, h)
    total = weight_sum = 0.
    for m, n, hz in _table_modes(mat, geom):
        # In one lobe the mean squared normal velocity of sin(mx) sin(ny)
        # is 1/4 of its antinode value. Opposed lobes lose far-field coherence.
        area = geom.area_m2/(4*m*n)
        ka_sq = (2*PI*hz/C_AIR)**2 * area/PI
        z_air = AIR_IMPEDANCE*area*ka_sq/(1+ka_sq)
        weight = 1/(1+(hz/cutoff)**8)  # fourth-order patch filter, squared magnitude
        total += weight*4*z_air*z_plate/(z_air+z_plate)**2
        weight_sum += weight
    return total/weight_sum if weight_sum else 0.

def panel_radiation(material, dimensions, mass, frequency):
    """Fraction of stored flexural energy lost into air on a vibrating face."""
    length, width, gauge = sorted((float(d) for d in dimensions), reverse=True)
    if length <= 0.0 or width <= 0.0 or gauge <= 0.0 or mass <= 0.0 or frequency <= 0.0:
        return 0.0
    area = length * width / 4.0  # mean-square mode shape on a rectangular face
    ka2 = (2.0 * PI * frequency / C_AIR) ** 2 * area / PI
    radiation = AIR_IMPEDANCE * area * ka2 / (1.0 + ka2)
    modal_mass = min(float(mass), material.density_kg_m3 * length * width * gauge) / 4.0
    eta_eff = material.loss_factor_eta * (max(float(frequency), 1.0) / 250.0) ** material.eta_freq_exp
    internal = 2.0 * PI * frequency * modal_mass * eta_eff
    denom = radiation + internal
    return radiation / denom if denom > 0.0 else 0.0

def _panel_radiation_efficiency(mat, dims, mass, cutoff):
    """Resonant stored-energy flexural panel radiation efficiency for edge/curved-track excitation."""
    return panel_radiation(mat, dims, mass, cutoff)

def compile_two_body_slide_plan(mat_a, mat_b, geom_a, geom_b, contact_mu, *,
                                support_table=None, rolling=False, guided=False,
                                fixture_mass_kg: float = 0.,
                                contact_kd: float | None = None,
                                preload_n: float | None = None,
                                smooth_patch: bool = False,
                                edge_contact: bool = False,
                                rolling_friction_m: float | None = None,
                                roll_radius_m: float | None = None,
                                slider_material: SIMaterialPrior | None = None):
    if contact_kd is not None and (not math.isfinite(contact_kd) or contact_kd < 0.0):
        raise ValueError("Invalid slide contact dashpot")
    if preload_n is not None and (not math.isfinite(preload_n) or preload_n < 0.0):
        raise ValueError("Invalid slide preload")
    rough = math.hypot(mat_a.surface_roughness_m, mat_b.surface_roughness_m)
    mu = math.sqrt(mat_a.mu_dynamic*mat_b.mu_dynamic) if contact_mu is None else max(0., float(contact_mu))
    e_star = reduced_modulus(mat_a, mat_b)
    impedance = math.sqrt(e_star*math.sqrt(mat_a.density_kg_m3*mat_b.density_kg_m3))
    local = 4*AIR_IMPEDANCE*impedance/(AIR_IMPEDANCE+impedance)**2
    pore = max(mat_a.porosity_fibrous, mat_b.porosity_fibrous)
    length = max(geom_b.dims_m[:2])
    load_eff = preload_n if (preload_n is not None and preload_n > 0.0) else geom_a.mass_kg * 9.81
    # The load-bearing summit is bounded by the nominal contact face. Spatial
    # averaging broadens the roughness correlation over its Hertz diameter.
    radius = _contact_radius(geom_a, geom_b)
    patch = min((3*load_eff*radius/(4*e_star))**(1/3),
                geom_a.radius_m, geom_b.radius_m)
    # Use the geometric mean of the ball and support travel scales for roll.
    speed_scale = math.sqrt(9.81*(math.sqrt(geom_a.radius_m*length) if rolling else length))
    spatial_scale = 2*patch
    is_flat_receiver = geom_b.shape in {"flat_table", "flat_plate"}
    # Keep Hertz diameter spatial scale 2*patch invariant to whether contact_radius_m repeats sphere radius.
    cutoff = min(8500., speed_scale/(2*PI*math.hypot(rough, spatial_scale)))
    rolling_fraction = 1/3 if rolling else 1.
    bump_slope = rough/math.hypot(patch, rough)
    strip = mat_b.scrape_strip or mat_a.scrape_strip
    corner_ratio = 0.5 if rolling else 0.0
    if guided:
        # A guided tool also drives the receiver normal to the mean surface.
        # The contact renews across a summit rather than a full block footprint.
        if pore > .5:
            texture_mat = mat_a if mat_a.porosity_fibrous >= mat_b.porosity_fibrous else mat_b
            strip = texture_mat.scrape_strip
            frame_compliance = 3*(1-2*texture_mat.poisson)/texture_mat.youngs_pa
            pore_bulk = 1/(pore/(RHO_AIR*C_AIR**2)+(1-pore)*frame_compliance)
            pore_speed = math.sqrt(pore_bulk/texture_mat.density_kg_m3)
            width = 2*math.sqrt(texture_mat.surface_roughness_m*patch)
            cutoff = min(8500., pore_speed/(2*PI*width))
            corner_ratio = 0.5
        elif geom_a.contact_radius_m is not None:
            if mat_a.category == "stone":
                strip = mat_a.scrape_strip
            cutoff = min(8500., speed_scale/(2*PI*math.hypot(patch, rough/2)))
            if mat_a.category == "metal":
                width = max(geom_a.dims_m) if geom_a.shape == "flat_table" else sorted(geom_a.dims_m)[1]
                cutoff = min(cutoff, C_AIR/(2*width))
            corner_ratio = 0.5
        else:
            cutoff = min(8500., speed_scale/(2*PI*math.hypot(rough, patch/2)))
            corner_ratio = bump_slope / 2.0
    # Close contact dashpot cutoff BEFORE computing pressure_corner_hz, plate efficiency,
    # structural_share, and pressure gains so all dependent fields agree in ONE pass.
    if smooth_patch and contact_kd and contact_kd > 0.0:
        r_kd = geom_a.contact_radius_m or min(geom_a.dims_m) / 2.0
        k_t = (6.0 * (e_star ** 2) * r_kd * load_eff) ** (1.0 / 3.0)
        f_d = k_t / (2.0 * PI * contact_kd)
        if f_d > 0.0:
            cutoff = 1.0 / math.hypot(1.0 / cutoff, 1.0 / f_d)
    pressure_corner = cutoff * corner_ratio

    load = (geom_a, mat_a) if geom_b.is_static and mat_b.category == "elastomer" else None
    bank = compile_body_resonator(mat_b, geom_b, support_table, contact_load=load)
    flexural = 0.
    if is_flat_receiver and ("plate" in bank.labels or (rolling and "pad_shear" in bank.labels)):
        flexural = (1-local)*_slide_plate_efficiency(mat_b, geom_b, cutoff)
    if rolling and geom_b.shape == "thin_bowl_shell" and len(bank.frequency_hz):
        # Normal point mobility of the curved wall. Bending resistance is
        # in quadrature with membrane stiffness from the shell curvature.
        h = geom_b.wall_thickness_m or geom_b.dims_m[2]
        omega = 2*PI*bank.frequency_hz
        cap_radius = (geom_b.dims_m[0]**2 + geom_b.dims_m[1]**2)/(2*geom_b.dims_m[1])
        stiffness = mat_b.youngs_pa*h*(h/cap_radius)
        impedance = np.hypot(8*mat_b.density_kg_m3*h*_plate_scale(mat_b, h), stiffness/omega)
        area = geom_b.area_m2/4
        ka = omega*math.sqrt(area/PI)/C_AIR
        air = AIR_IMPEDANCE*area*ka**2/(1+ka**2)
        transmission = 4*air*impedance/(air+impedance)**2
        weights = bank.gain_rad**2/(1+(bank.frequency_hz/cutoff)**4)
        flexural = (1-local)*float(np.dot(weights, transmission))/max(float(weights.sum()), 1.e-30)
    slider = None
    slider_eff = 0.
    if smooth_patch:
        # Equal traction acts at both ports. Average modal mobility is
        # proportional to inverse point impedance. Air loading consumes a
        # fraction of the available work at each port.
        slider_shape = geom_a
        if geom_a.shape == "solid_block" and min(geom_a.dims_m) < max(geom_a.dims_m)/4:
            slider_shape = replace(geom_a, shape="flat_plate", dims_m=tuple(sorted(geom_a.dims_m, reverse=True)))
        bank = replace(bank, gain_rad=bank.gain_rad*abs(bank.per_event_pickup_gains[0]))
        stock = slider_material or mat_a
        slider_shape = replace(slider_shape, material=stock.name, material_prior=stock)
        slider = compile_body_resonator(stock, slider_shape)
        if not len(slider.frequency_hz):
            # Short stiff stock can have no audible free modes. Its inertia
            # still rocks on the tangent stiffness of the loaded summits.
            stiffness = 2*e_star*patch
            omega = math.sqrt(stiffness/geom_a.mass_kg)
            hz = omega/(2*PI)
            eta = stock.loss_factor_eta + (contact_kd or 0.)/(geom_a.mass_kg*omega)
            if 0 < hz < AUDIO_BAND_HZ and 0 < eta < 2:
                slider = ModalBank(np.array([hz]), np.array([math.log(1000)/(PI*hz*eta)]),
                    np.array([geom_a.mass_kg]), np.array([RHO_AIR*geom_a.area_m2*hz]),
                    np.ones((1, 1)), ("contact_compliance",), np.array([eta]))
        def conductance(mat, geom, modes):
            if not len(modes.frequency_hz):
                return 0.
            h = geom.wall_thickness_m or min(geom.dims_m)
            impedance = 8*mat.density_kg_m3*h*_plate_scale(mat, h)
            return AIR_IMPEDANCE*geom.area_m2/impedance
        ga = conductance(stock, slider_shape, slider)
        gb = conductance(mat_b, geom_b, bank)
        slider_eff = ga/(1+ga+gb)
        flexural = min(1-local, max(flexural, gb/(1+ga+gb)))
        slider_eff = min(slider_eff, 1-local-flexural)
    elif guided and geom_a.contact_radius_m and mat_a.category == "metal":
        blade = replace(geom_a, shape="flat_table")
        blade_bank = compile_body_resonator(mat_a, blade)
        blade_eff = (1-local-flexural)*_slide_plate_efficiency(mat_a, blade, cutoff)
        if len(blade_bank.frequency_hz) and blade_eff > 0.:
            def face_gains(face, efficiency):
                return math.sqrt(efficiency)*face.gain_rad/max(face.gain_rad.sum(), 1.e-15)
            bank = ModalBank(np.r_[bank.frequency_hz, blade_bank.frequency_hz],
                             np.r_[bank.rt60_s, blade_bank.rt60_s], np.r_[bank.mass_kg, blade_bank.mass_kg],
                             np.r_[face_gains(bank, flexural), face_gains(blade_bank, blade_eff)],
                             np.column_stack((bank.per_event_pickup_gains, blade_bank.per_event_pickup_gains)),
                             bank.labels+blade_bank.labels, np.r_[bank.loss_eta, blade_bank.loss_eta])
            flexural += blade_eff
    free_block = not guided and not rolling and geom_a.shape == "solid_block" and geom_b.shape == "flat_table"
    if free_block and bank.plate_wavenumbers is not None:
        # Top-face traction applies a bending moment F*h/2. Average the
        # unresolved heading in power, then integrate over the loaded face.
        plate = np.asarray(bank.labels) == "plate"
        kx, ky = bank.plate_wavenumbers[plate].T
        l, w = geom_a.dims_m[:2]
        h = geom_b.wall_thickness_m or geom_b.dims_m[2]
        slope = rough*math.sqrt(2/(l*w))
        footprint = np.abs(np.sinc(kx*l/(2*PI))*np.sinc(ky*w/(2*PI)))
        projection = np.minimum(1., footprint*np.hypot(slope, h*np.hypot(kx, ky)/math.sqrt(8)))
        weights = bank.gain_rad[plate]**2/(1+(bank.frequency_hz[plate]/cutoff)**8)
        flexural *= float(weights @ projection**2/weights.sum()) if weights.any() else 0.
        gains = bank.gain_rad.copy()
        gains[plate] *= projection
        bank = replace(bank, gain_rad=gains)
    transmission = local+flexural+slider_eff
    ratio = math.sqrt(mat_a.mu_dynamic*mat_b.mu_dynamic/(mat_a.mu_static*mat_b.mu_static))
    release = max(0., 1-ratio**2)
    elastic_share = release/(release+2*ratio) if release else 0.
    elastic_share *= math.exp(-PI*max(mat_a.loss_factor_eta, mat_b.loss_factor_eta))
    if rolling:
        elastic_share *= rolling_fraction
    elif guided:
        normal_share = bump_slope**2
        elastic_share += (1-elastic_share)*normal_share
    # A distributed traction loses coherence as the footprint moves away.
    rt_bank = bank.rt60_s
    if len(rt_bank):
        transit = min(geom_a.dims_m[:2])/math.sqrt(9.81*length)
        # Patch transit is an amplitude correlation time. Convert to the
        # bank's 60 dB decay convention before adding independent loss rates.
        if smooth_patch:
            transit *= math.log(1000.)
        rt_bank = 1.0 / (1.0 / rt_bank + 1.0 / transit)
    radiating_fraction = 1-pore
    if guided and pore > .5:
        loss = max(mat_a.loss_factor_eta, mat_b.loss_factor_eta)
        if len(rt_bank):
            rt_bank = 1.0 / (1.0 / rt_bank + PI * bank.frequency_hz * pore * loss / math.log(1000))
        radiating_fraction = math.hypot(1-pore, pore*math.exp(-PI*max(mat_a.loss_factor_eta, mat_b.loss_factor_eta)))
    # Contact dashpot modal loading closed in Layer 2.
    if contact_kd and contact_kd > 0.0 and len(rt_bank):
        damping = contact_kd
        if smooth_patch:
            # The solver damper measures relative normal motion at the port.
            # Refer it to modal coordinates through the local mode shapes.
            damping = damping*bank.per_event_pickup_gains[0]**2
        rate_kd = math.log(1000.0) / rt_bank + damping / (2.0 * bank.mass_kg)
        rt_bank = math.log(1000.0) / rate_kd
    # Keep bank loss_eta strictly consistent with final rt60_s.
    eta_bank = np.log(1000.0) / (PI * bank.frequency_hz * rt_bank) if len(bank.frequency_hz) else bank.loss_eta
    bank = replace(bank, rt60_s=rt_bank, loss_eta=eta_bank)

    blade_edge = (mat_a.category == "metal" and geom_a.contact_radius_m is not None
                  and geom_a.contact_radius_m <= .005 and geom_a.shape != "flat_table")
    if guided and (blade_edge or mat_a.category == "porous_soft" and pore > .5):
        radiating_fraction *= math.sqrt(2*PI)

    tangential_work = transmission*elastic_share
    if not rolling and geom_a.shape == geom_b.shape == "solid_block":
        # On thick stock there is little panel mobility. Summit height
        # variations lift the slider against its weight. Use the Hertz
        # tangent stiffness and the exposed top's baffled piston resistance.
        omega = math.sqrt(2*e_star*patch/geom_a.mass_kg)
        area = geom_a.area_m2
        ka = omega*geom_a.radius_m/C_AIR
        resistance = AIR_IMPEDANCE*area*ka**2/(1+ka**2)
        loss = geom_a.mass_kg*omega*(mat_a.loss_factor_eta+mat_b.loss_factor_eta)
        normal_work = bump_slope**2 * resistance/(resistance+loss+(contact_kd or 0.))
        tangential_work += (1-elastic_share)*normal_work
    p_tang = math.sqrt(AIR_IMPEDANCE*tangential_work/(4*PI))*radiating_fraction
    # Rolling losses and summit compression both consume normal work. The
    # fluctuating elastic moment cannot exceed N*a times the local slope
    # (a is the Hertz radius). An authored resistance arm b can also
    # represent bulk losses outside this coherent contact patch.
    r_roll = float(roll_radius_m or geom_a.contact_radius_m or geom_a.radius_m)
    summit_slope = min(bump_slope, rough/(4*r_roll))
    r_slope = math.hypot(summit_slope, max(0., rolling_friction_m or 0.)/r_roll)
    recoverable = math.exp(-PI*max(mat_a.loss_factor_eta, mat_b.loss_factor_eta))
    elastic_arm = patch*bump_slope
    loss_arm = max(0., rolling_friction_m or 0.)
    # Only the fluctuating elastic force radiates. Its mean-square share
    # in the quadrature rolling moment precedes the impedance transmission.
    coherent = elastic_arm/max(math.hypot(elastic_arm, loss_arm), 1e-15)
    normal_transfer = coherent**2 * recoverable * rough/math.hypot(rough, patch**2/r_roll)
    p_norm = radiating_fraction*math.sqrt(AIR_IMPEDANCE*flexural*normal_transfer/(2*PI)) if rolling else 0.0
    struct_share = (flexural+slider_eff) / transmission if transmission > 0.0 else 0.0
    edge_p = 0.0
    if edge_contact and len(bank.frequency_hz) > 0:
        h_rec = geom_b.wall_thickness_m or min(geom_b.dims_m)
        eff_edge = _panel_radiation_efficiency(mat_b, (geom_b.dims_m[0], geom_b.dims_m[1], h_rec), geom_b.mass_kg, cutoff)
        angle = bump_slope if rolling else min(1.0, max(geom_a.dims_m) / max(geom_b.dims_m[:2])) / math.sqrt(6.0)
        edge_p = math.sqrt(AIR_IMPEDANCE * eff_edge / (2.0 * PI)) * angle
        p_tang_new = math.hypot(p_tang, edge_p)
        if p_tang_new > 0.0:
            struct_share = (struct_share * p_tang**2 + edge_p**2) / (p_tang_new**2)
        p_tang = p_tang_new
        p_norm = math.hypot(p_norm, edge_p*math.sqrt(normal_transfer)) if rolling else 0.0

    if (rolling and is_flat_receiver and geom_b.support_boundary == "table_resting"
            and not geom_b.is_static and "plate" in bank.labels):
        # Normal rolling work already enters the panel mechanically. The ball
        # and panel mobilities divide that work before internal and air losses
        # compete. The thin wall's bending impedance scales as gauge squared.
        h = geom_b.wall_thickness_m or geom_b.dims_m[2]
        z_panel = 8*mat_b.density_kg_m3*h*_plate_scale(mat_b, h)
        omega = 2*PI*cutoff
        inertance = geom_a.mass_kg*omega
        coupled = inertance**2/(math.hypot(inertance, z_panel, omega*fixture_mass_kg)**2)
        efficiency = panel_radiation(mat_b, geom_b.dims_m, geom_b.mass_kg, cutoff)
        extra = (1-flexural)*coupled*efficiency/2  # two panel faces
        p_norm = math.hypot(p_norm, radiating_fraction*math.sqrt(AIR_IMPEDANCE*extra*normal_transfer/(2*PI)))
    elif rolling and geom_b.shape == "thin_bowl_shell" and len(bank.frequency_hz):
        # Energy placed in the fundamental wall motion radiates through the
        # bowl aperture. Use the participating wall mass, not the mass of a
        # block filling the bowl. The contact patch limits the incident band.
        i = np.argmin(bank.frequency_hz)
        m_wall = bank.mass_kg[i]
        matched = 4*geom_a.mass_kg*m_wall/(geom_a.mass_kg+m_wall)**2
        bandwidth = cutoff**2/(cutoff**2+bank.frequency_hz[i]**2)
        air_loss = air[i]/(air[i]+omega[i]*m_wall*mat_b.loss_factor_eta)
        # A moving normal reaction also bends the curved wall as its line of
        # action rotates. This work need not overcome the ball's hysteretic
        # rolling moment a second time to radiate through the aperture.
        # On a spherical cap, area is uniform in cos(theta). The mean
        # squared transverse component of the unit normal is <sin²(theta)>.
        sag = geom_b.dims_m[1]/cap_radius
        turning = sag*(1-sag/3)
        normal_eff = flexural*normal_transfer + (1-flexural)*matched*bandwidth*air_loss*recoverable*turning
        p_norm = radiating_fraction*math.sqrt(AIR_IMPEDANCE*normal_eff/(2*PI))

    cutting = smooth_patch and (mat_a.category == "stone" or
                                (mat_a.category == "metal" and geom_a.shape == "flat_plate"
                                 and geom_a.contact_radius_m))
    if cutting:
        # Roughness redirects traction through the local slope. Independent
        # cutting junctions scatter this share into broadband board motion.
        struct_share *= mu**2 / max(mu**2 + bump_slope**2, 1.e-30)
        # A loaded junction sees the opposite body's point impedance through
        # the Hertz spring. Its real part damps both driven modal banks.
        def loaded_modes(modes, other, geometry, port_dashpot=0.):
            h = geometry.wall_thickness_m or min(geometry.dims_m)
            resistance = 8*other.density_kg_m3*h*_plate_scale(other, h)
            omega = 2*PI*modes.frequency_hz
            damping = resistance / (1+(omega*resistance/(2*e_star*patch))**2)
            if port_dashpot and len(omega):
                damping += port_dashpot*modes.per_event_pickup_gains[0]**2
            eta = modes.loss_eta + damping/(modes.mass_kg*omega)
            return replace(modes, loss_eta=eta, rt60_s=2*math.log(1000)/(omega*eta))
        bank = loaded_modes(bank, stock, slider_shape)
        # The normal dashpot also sees motion of the tool at this port. A
        # lumped contact-compliance mode already contains its solver damping.
        slider_kd = 0. if "contact_compliance" in slider.labels else contact_kd
        slider = loaded_modes(slider, mat_b, geom_b, slider_kd)

    # Closed receiver plate work fraction (always using receiver gauge h_b, NEVER moving tool width).
    h_receiver = geom_b.wall_thickness_m or geom_b.dims_m[2]
    dashpot = contact_kd or 0.
    if rolling:
        # The solver dashpot acts on normal approach. A rolling centre climbs
        # a summit of height h over a chord ~sqrt(2*R*h), so its squared
        # normal velocity is bounded by 2*h/R times the travel speed squared.
        dashpot *= min(bump_slope**2, 2*rough/r_roll)
    pw_share = plate_work_fraction(mat_b, h_receiver, dashpot) if dashpot > 0. else 1.0

    # Closed summit compression pulse corner frequency & correlation spacing.
    spacing = rough / max(bump_slope, np.finfo(float).eps)
    corr_m = (float(np.clip(math.sqrt(rough * spacing), 50.0e-6, 300.0e-6)) / math.hypot(1.0, mu)
              if (smooth_patch and pore < 0.5) else spacing * (1.0 - pore))
    m_asp = (4.0 * PI / 3.0) * mat_a.density_kg_m3 * (rough ** 3)
    tau_asp = hertz_duration(m_asp, rough, e_star, math.sqrt(2.0 * 9.81 * rough))
    tool_width = min(geom_a.dims_m[:2])
    click_corner = min(0.45 * 48_000.0, 1.0 / (2.0 * (tau_asp + tool_width / C_AIR)))
    release_corner = click_corner
    if smooth_patch:
        click_corner = min(click_corner, cutoff) * math.sqrt(pw_share) / math.hypot(1.0, mu)
    click_share = (bump_slope ** 2) * (1.0 - mat_a.porosity_fibrous) * (1.0 - mat_b.porosity_fibrous)

    surface_profiles = []
    if smooth_patch:
        # Treat interlocking slopes on the two faces as independent. The
        # friction angle bounds each slope, and pores reduce its solid area.
        for face in (mat_a, mat_b):
            slope = math.sqrt(max(face.mu_static**2-face.mu_dynamic**2, 0.))*(1-face.porosity_fibrous)
            if slope > 0:
                surface_profiles.append((face.scrape_strip, slope, face.surface_roughness_m/slope))
        strip = (mat_a if mat_a.surface_roughness_m > mat_b.surface_roughness_m else mat_b).scrape_strip
        if mat_a.category == "stone":
            strip = mat_a.scrape_strip
        # RMS summit spacing and parallel contact paths are separate lengths.
        corr_m = math.hypot(rough, math.sqrt(rough*spacing)*(1-pore))
        # Elastic unloading competes with bending. Asperities submerged by
        # the mean indentation no longer produce distinct compression pulses.
        indentation = patch**2/radius
        burst = click_share*rough/math.hypot(rough, indentation, patch)
        click_share = struct_share*burst/(1+burst)
    # Direct normal radiation from the upper table face occupies a hemisphere.
    return CompiledSlidePlan(
        mu, strip, rough, math.sqrt(mu)*(1-pore), cutoff,
        p_tang, bank, struct_share,
        geom_b.radius_m if (flexural > 0.0 or edge_p > 0.0) else 0.,
        rolling_fraction, bump_slope, pressure_corner, p_norm,
        pw_share, click_corner, click_share, corr_m, r_roll, r_slope, edge_p,
        slider, slider_eff/max(slider_eff+flexural, 1.e-30),
        (3*radius/(4*e_star))**(1/3), min(geom_a.dims_m[:2]), load_eff, release_corner,
        (3*corr_m**2/(4*e_star*rough))**(1/3), tuple(surface_profiles),
        p_tang**2 if free_block else None,
    )
