"""Impact for the layer2 physics package."""
from __future__ import annotations

from .common import *  # noqa: F401,F403
from .bank import ModalBank
from .body import BodyGeometrySpec, _body_material, _participating_mass
from .body_compiler import compile_body_resonator
from .contact import (ContactLaw, _contact_radius,
                      _hc_b_from_restitution, _restitution_from_hc_b,
                      compute_two_body_contact_law, hertz_duration,
                      reduced_modulus)
from .modal.plate import (_lid_modal_mass, _plate_area_mean, _plate_f,
                          _plate_is_clamped, _plate_phi, _plate_scale,
                          _sealed_lid_modes, _wood_axes)
from .modal.shell import _shear_patch

@dataclass(frozen=True)
class ImpactEvent:
    time_s: float
    v_impact_m_s: float
    point_b: tuple[float, float, float] = (0., 0., 0.)
    energy_j: float | None = None
    point_a: tuple[float, float, float] | None = None
    a_on_support: bool = False
    contact_kd: float | None = None
    measured_load: tuple[float,float,float] | None = None
    load_intervals: tuple[tuple[float,float,float,float], ...] = ()

class VolumeRadiator(NamedTuple):
    frequency_hz: float
    rt60_s: float
    pressure_per_n: float
    vent_time_s: float = 0.0
    puff_pa_per_n: float = 0.
    breath_band_hz: tuple[float, float] = (0., 0.)
    coherent_bandwidth_hz: float = math.inf

@dataclass(frozen=True)
class CompiledContact:
    time_s: float
    velocity_m_s: float
    mass_eff_kg: float
    law: ContactLaw
    cutoff_hz: float
    direct_pa_per_n_s: float    # pressure per (N/s)
    texture_pa_per_n: float
    puff_pa_per_n: float
    volume_radiators: tuple[VolumeRadiator, ...]
    skin_pa_per_n: float = 0.
    panel_fronts: tuple[tuple[float,float,float], ...] = ()
    measured_load: tuple[float,float,float] | None = None
    load_intervals: tuple[tuple[float,float,float,float], ...] = ()
    engaged_radius_m: float = 0.
    slab_contact_shape: np.ndarray | None = field(default=None, repr=False, compare=False)

@dataclass(frozen=True)
class CompiledImpactPlan:
    body_a: ModalBank
    body_b: ModalBank
    contacts: tuple[CompiledContact, ...]
    acoustic_transit_s: float
    resolved_contact: bool = False
    punch_mass_kg: float = 0.
    enclosure_work_j: tuple[float, ...] = ()

def _surface_compliance(mat, geom, point, tau, resolved):
    if geom.shape == "thin_bowl_shell" and geom.support_boundary != "nested_in_vessel":
        # A shallow cap deflects under a local transverse force. Opposed
        # conformal shells are handled separately from a point on dishware.
        r, h, gauge = geom.dims_m
        curvature_radius = (r*r+h*h)/(2*h)
        bending = mat.youngs_pa*gauge**3/(12*(1-mat.poisson**2))
        # A short pulse launches a bending wave before the entire cap can
        # deflect. Infinite-plate driving-point impedance is 8 sqrt(D rho h).
        spring = 8*math.sqrt(bending*mat.youngs_pa*gauge)/curvature_radius
        impedance = 8*math.sqrt(bending*mat.density_kg_m3*gauge)
        return 1/(spring + impedance*2*PI/tau) if resolved else 1/spring
    if geom.shape != "closed_hollow_box":
        return 0.
    phi = _plate_phi(geom, np.asarray([point]), 1, 1)[0]
    mass = _lid_modal_mass(mat, geom)
    # Positive dynamic receptance at the pulse bandwidth (Laplace s=2pi/tau).
    hz, inertia = _sealed_lid_modes(mat, geom, mass)
    return float(phi**2 * np.sum(1/(inertia*((2*PI*hz)**2+(2*PI/tau)**2))))

def _volume_radiators(mat, geom, other, local_mass, bank, event_index, patch, other_mat=None):
    # Baffled surface pressure at 1 m is rho_air * dU/dt /(2*pi).
    # Drive each moving area through its own force-to-acceleration transfer.
    if geom.shape == "closed_hollow_box":
        ports = []
        pickup = bank.per_event_pickup_gains[event_index]
        area = _plate_area_mean(geom, 1, 1)*geom.area_m2
        # Project BOTH coupled lid-cavity eigenvectors onto the lid's volume velocity.
        for j, label in enumerate(bank.labels):
            if label in {"plate_11", "cavity"}:
                ports.append((j, area, max(geom.dims_m[:2])))
            elif label in {"plate_31", "plate_13"}:
                mean = _plate_area_mean(geom, int(label[-2]), int(label[-1]))
                ports.append((j, geom.area_m2*mean, max(geom.dims_m[:2])/3))
            elif label == "frame":
                rail_area = 2*bank.mass_kg[j]/(mat.density_kg_m3*geom.wall_thickness_m)
                ports.append((j, 2*rail_area/PI, max(geom.dims_m[2], rail_area/geom.dims_m[2])))
        # At each modal frequency the baffled volume source has radiation
        # resistance rho*(omega*A)^2/(2*pi*c). Cauchy-Schwarz bounds the
        # coherent pressure sum by the modes' combined dissipated power
        # when sum(R_rad / R_loss) <= 1, including coincident frame modes.
        resistance_ratio = 0.
        for j, area, _ in ports:
            omega = 2*PI*bank.frequency_hz[j]
            loss = 2*math.log(1000)*bank.mass_kg[j]/bank.rt60_s[j]
            resistance_ratio += RHO_AIR*(omega*area)**2/(2*PI*C_AIR*loss)
        scale = 1/math.sqrt(max(1., resistance_ratio))
        return [VolumeRadiator(bank.frequency_hz[j], bank.rt60_s[j],
                               RHO_AIR*(pickup[j]*area/bank.mass_kg[j])/(2*PI)*scale,
                               coherent_bandwidth_hz=min(3.5*bank.frequency_hz[j], C_AIR/(2*span)))
                for j, area, span in ports if pickup[j]*area != 0.]
    elif "pad_shear" in bank.labels:
        # Normal stress is reacted by the backing. Poisson expansion drives
        # shear at the exposed perimeter. Its projected area scales as h/r.
        j = bank.labels.index("pad_shear")
        depth, _, area = _shear_patch(geom, other)
        patch_share = min(1., patch/math.sqrt(area/PI))
        moving_area = (4/PI**2)*area*np.sinc(patch_share/2)**2
        aspect = depth/math.sqrt(area/PI)
        bulge = mat.poisson*aspect/math.hypot(1., aspect)
        pressure = RHO_AIR*moving_area*bulge/(2*PI*bank.mass_kg[j])
        freq = bank.frequency_hz[j]
        return [VolumeRadiator(freq, bank.rt60_s[j], pressure, coherent_bandwidth_hz=3.5*freq)]
    elif "compression" in bank.labels:
        # Air exits through the pores and the solid fraction sweeps the boundary
        # layer. On an impermeable support both contribute to normal volume flow.
        area = min(geom.area_m2, other.area_m2)
        # For a backed, linearly compressed layer the generalized frame
        # inertia is integral rho*(z/h)^2 dV. Pore volume exhaust is spread over
        # a through-depth transit of the drained frame.
        frame_mass = local_mass/3
        # Under the load the air must also escape radially. The area mean of
        # the squared distance to a disk's perimeter is R^2/6.
        path = math.sqrt(geom.dims_m[2]**2 + area/(6*PI))
        phi = mat.porosity_fibrous
        # Isotropic rigid-inclusion tortuosity estimate (1+phi)/(2*phi)
        # lengthens the open-pore path through the frame.
        fast_speed = mat.wave_speed_m_s*math.sqrt(2*phi/(1+phi)) if phi > 0.0 else 0.0
        slow_speed = fast_speed*math.sqrt(max(0.0, 1.0 - phi))
        if slow_speed > 0.0:
            vent_time = path/slow_speed
            # Fast and drained traversal rates bound the spectrum of exposed
            # pore jets. Loss at their geometric-mean frequency feeds the breath.
            band = (slow_speed/(2*PI*geom.dims_m[2]), fast_speed/(2*PI*geom.dims_m[2]))
            loss = mat.loss_factor_eta*(math.sqrt(band[0]*band[1])/250.)**mat.eta_freq_exp
        else:
            # Zero-frame-fraction limit (phi -> 1) or zero porosity: no drained pore-frame breath.
            vent_time = 0.0
            band = (0.0, 0.0)
            loss = 0.0
        pressure = RHO_AIR*area/(2*PI*frame_mass)
        if geom.is_static:
            # A backed layer shares normal displacement with the incident body's skin.
            load_mat = other_mat if other_mat is not None else _body_material(other)
            c_layer = geom.dims_m[2]*(1-mat.poisson**2)/mat.contact_modulus_pa
            c_load = 2*other.radius_m*(1-load_mat.poisson**2)/load_mat.contact_modulus_pa
            # Only the loaded footprint accelerates coherently at the contact
            # bandwidth. Refer the impactor's areal inertia to that footprint.
            area_fraction = min(1., PI*patch**2/area)
            driving_mass = frame_mass + other.mass_kg*area_fraction
            pressure *= frame_mass/driving_mass * c_layer/(c_layer+c_load)
        breath_p = pressure*(1-phi)*math.sqrt(phi*loss) if (slow_speed > 0.0 and phi < 1.0) else 0.0
        return [VolumeRadiator(bank.frequency_hz[0], bank.rt60_s[0], pressure, vent_time,
                               breath_p, band)]
    return []

def _displaced_volume_per_kg(geom, material):
    if geom.is_static:
        return 0.
    x, y, z = geom.dims_m
    share = 1.
    if geom.shape == "solid_sphere":
        volume = 4*PI*x**3/3
    elif geom.shape == "solid_cylinder":
        volume = PI*x*x*y
    elif geom.shape == "wire_rack":
        volume = PI*(y/2)**2*x
    elif geom.shape == "closed_hollow_box":
        # Sum disjoint pairs of wall slabs, including the solid limit. Avoid
        # subtracting nearly equal outer and inner volumes for very thin walls.
        dx, dy, dz = (min(side, 2*geom.wall_thickness_m) for side in (x, y, z))
        walls = dx*y*z + (x-dx)*dy*z + (x-dx)*(y-dy)*dz
        volume = min(walls, geom.mass_kg/material.density_kg_m3)
    elif geom.shape in SHELLS:
        # The cavity is open to air. Use solid wall and floor displacement.
        share = min(1., z/x)
        volume = (PI*(x*x+y*y)*z if geom.shape == "thin_bowl_shell" else
                  PI*(geom.floor_radius_m or x)**2*geom.wall_thickness_m + 2*PI*x*y*z)
    else:
        volume = x*y*z
    specific = volume/geom.mass_kg if volume > 0 and geom.mass_kg > 0 else 1/material.density_kg_m3
    return math.sqrt(share)*specific

def _dipole_cross_integral(alpha: float) -> float:
    """Broadband pulse-averaged spherical dipole cross-term (1/3) * exp(-0.3 * alpha^2).

    Matches the exact leading quadrupole expansion (1/3 - alpha^2/10) as alpha -> 0
    for equal-and-opposite colliding dipoles, and decays smoothly to the incoherent
    limit 0 for large center separation without monochromatic standing-wave peaks.
    """
    a = float(alpha)
    return (1.0 / 3.0) * math.exp(-0.3 * a * a)

def compile_two_body_impact_plan(mat_a, mat_b, geom_a, geom_b, events: Sequence[ImpactEvent],
                                 support_table=None, contact_kd=None, *, pair_contact_radius_m=None, resolved_geometry=False,
                                 pair_damping_scale=None):
    if pair_damping_scale is not None:
        if not math.isfinite(pair_damping_scale) or pair_damping_scale <= 0.0:
            raise ValueError("Invalid interface damping scale")
    damping_scale = 1.0 if pair_damping_scale is None else float(pair_damping_scale)
    resolved = pair_contact_radius_m is not None or resolved_geometry
    contacts = []
    raw_events = [ev for ev in events if ev.energy_j != 0]
    ma = _participating_mass(mat_a, geom_a, geom_b)
    mb = _participating_mass(mat_b, geom_b, geom_a)
    inv_mass = (0. if geom_a.is_static else 1/ma) + (0. if geom_b.is_static else 1/mb)
    if inv_mass <= 0 and raw_events:
        raise ValueError("Two fixed bodies have no impact degree of freedom")
    reduced_mass = 1/inv_mass if inv_mass else None

    # Validate event times/energies and coalesce coincident same-port impulses into a
    # single generalized drive conserving total work (preventing N^2 coherent energy blowup).
    events = []
    for ev in raw_events:
        if not math.isfinite(ev.time_s) or ev.time_s < 0:
            raise ValueError("Invalid strike time")
        if ev.energy_j is not None and (not math.isfinite(ev.energy_j) or ev.energy_j < 0):
            raise ValueError("Invalid impact energy")
        if not math.isfinite(ev.v_impact_m_s):
            raise ValueError("Invalid sampled impact speed")
        merged = False
        ev_sample = int(math.floor(ev.time_s * 48000.0))
        for k_prev, prev in enumerate(events):
            if (int(math.floor(prev.time_s * 48000.0)) == ev_sample
                    and abs(ev.time_s - prev.time_s) <= 1.0e-6
                    and prev.point_a == ev.point_a and prev.point_b == ev.point_b
                    and prev.a_on_support == ev.a_on_support and prev.contact_kd == ev.contact_kd
                    and prev.measured_load == ev.measured_load and prev.load_intervals == ev.load_intervals):
                e_prev = prev.energy_j if prev.energy_j is not None else 0.5 * reduced_mass * prev.v_impact_m_s**2
                e_curr = ev.energy_j if ev.energy_j is not None else 0.5 * reduced_mass * ev.v_impact_m_s**2
                e_tot = e_prev + e_curr
                v_tot = math.sqrt(2.0 * e_tot / reduced_mass) if (reduced_mass and e_tot > 0.0) else max(prev.v_impact_m_s, ev.v_impact_m_s)
                events[k_prev] = replace(prev, energy_j=e_tot, v_impact_m_s=v_tot)
                merged = True
                break
        if not merged:
            events.append(ev)

    roughness = math.hypot(mat_a.surface_roughness_m, mat_b.surface_roughness_m)
    pore = max(mat_a.porosity_fibrous, mat_b.porosity_fibrous)
    dipole_radii = [(3*np.prod(g.dims_m)/(4*PI))**(1/3) if g.shape == "solid_block"
                    else g.radius_m for g in (geom_a, geom_b)]
    transit = 2*max((r for r, g in zip(dipole_radii, (geom_a, geom_b)) if not g.is_static),default=0.)/C_AIR
    rail_punch = (resolved and geom_b.support_boundary == "rail_supported"
                  and geom_b.shape in {"flat_plate", "flat_table"}
                  and geom_a.shape == "solid_cylinder")
    if rail_punch:
        # The supported slab's velocity field is already represented by its
        # bending and bench modes. Only the free punch has rigid dipole motion.
        transit = geom_a.dims_m[1]/C_AIR
    default_point_a = (geom_a.radius_m, 0., geom_a.dims_m[1]) if geom_a.shape in SHELLS else (0., 0., 0.)
    points_a = [ev.point_a if ev.point_a is not None else default_point_a for ev in events]
    points_b = [ev.point_b for ev in events]
    banks = []
    for mat, geom, points, load in (
        (mat_a, geom_a, points_a, (geom_b, mat_b)), (mat_b, geom_b, points_b, (geom_a, mat_a))
    ):
        strike_radii = None
        if rail_punch and geom is geom_b and events:
            held = [any(start <= 0 < start + duration and force > 0
                        for start, duration, force, _ in ev.load_intervals) for ev in events]
            if any(held):
                pair_r = pair_contact_radius_m or _contact_radius(geom_a, geom_b)
                inverse = ((1-mat_a.poisson**2)/mat_a.contact_modulus_pa
                           +(1-mat_b.poisson**2)/mat_b.contact_modulus_perp_pa)
                kh = 4*math.sqrt(pair_r)/(3*inverse)
                strike_radii = np.full(len(events), geom_a.dims_m[0], dtype=float)
                for i in np.flatnonzero(held):
                    ev = events[i]
                    w_ev = ev.energy_j if ev.energy_j is not None else .5*reduced_mass*ev.v_impact_m_s**2
                    depth_ev = (2.5*max(w_ev, 0.)/kh)**.4
                    strike_radii[i] *= math.sqrt(depth_ev/(depth_ev+roughness))
        bank = compile_body_resonator(mat, geom, support_table, points, contact_load=load,
                                      resolved_contact=resolved, strike_radii=strike_radii,
                                      structural_damping_scale=damping_scale)
        if resolved and geom.shape == "closed_hollow_box":
            # Both coupled lid-cavity modes and higher symmetric/frame modes radiate via volume velocity.
            ports = ("plate_11", "cavity", "frame")
            if not _plate_is_clamped(geom):
                ports += ("plate_31", "plate_13")
            radiating = np.isin(bank.labels, ports)
            bank = replace(bank, gain_rad=np.where(radiating, 0., bank.gain_rad))
        if not banks and support_table and geom.shape == "solid_block" and geom.support_boundary == "free":
            seated = np.array([ev.a_on_support for ev in events], dtype=bool)
            if np.any(seated):
                resting = compile_body_resonator(mat, replace(geom, support_boundary="table_resting"),
                                                 support_table, points, contact_load=load,
                                                 resolved_contact=resolved,
                                                 structural_damping_scale=damping_scale)
                if np.all(seated):
                    bank = resting
                else:
                    # Keep ringing states for both boundaries across lift-off.
                    # Each row excites only the bank supported at that instant.
                    bank = ModalBank(
                        np.r_[bank.frequency_hz, resting.frequency_hz], np.r_[bank.rt60_s, resting.rt60_s],
                        np.r_[bank.mass_kg, resting.mass_kg], np.r_[bank.gain_rad, resting.gain_rad],
                        np.column_stack((bank.per_event_pickup_gains*(~seated[:, None]),
                                         resting.per_event_pickup_gains*seated[:, None])),
                        bank.labels+resting.labels, np.r_[bank.loss_eta, resting.loss_eta])
        banks.append(bank)
    # A shared physical table has one order-invariant, causal driven set of modes per event.
    a_table = np.asarray(banks[0].labels) == "table"
    b_table = np.asarray(banks[1].labels) == "table"
    if a_table.any() and b_table.any() and np.sum(a_table) == np.sum(b_table):
        p_a = banks[0].per_event_pickup_gains.copy()
        p_b = banks[1].per_event_pickup_gains.copy()
        g_a = banks[0].gain_rad[a_table]
        g_b = banks[1].gain_rad[b_table]
        m_a = banks[0].mass_kg[a_table]
        m_b = banks[1].mass_kg[b_table]
        for i in range(len(events)):
            pa_i = p_a[i, a_table]
            pb_i = p_b[i, b_table]
            # Only combine when BOTH bodies are actually seated on the shared table on event i;
            # single-body table drives remain untouched on their own bank (strictly causal across lift-off!).
            if np.any(pa_i != 0.0) and np.any(pb_i != 0.0):
                ra = pa_i * g_a / m_a
                rb = pb_i * g_b / m_b
                rtot = np.hypot(ra, rb)
                p_a[i, a_table] = np.where(g_a > 0.0, 0.5 * rtot * m_a / np.maximum(g_a, 1.0e-30), 0.0)
                p_b[i, b_table] = np.where(g_b > 0.0, 0.5 * rtot * m_b / np.maximum(g_b, 1.0e-30), 0.0)
        banks[0] = replace(banks[0], per_event_pickup_gains=p_a)
        banks[1] = replace(banks[1], per_event_pickup_gains=p_b)

    # Pre-resolve per-event effective mass, impact speed, energy, and impulse for passivity bounds.
    ev_kin = []
    for ev in events:
        m_e = reduced_mass
        v_e = ev.v_impact_m_s
        if ev.energy_j is not None and m_e:
            work_speed = math.sqrt(2.0 * ev.energy_j / m_e)
            if v_e < work_speed:
                v_e = work_speed
            else:
                m_e = 2.0 * ev.energy_j / (v_e ** 2) if v_e > 0.0 else m_e
        e_in = ev.energy_j if ev.energy_j is not None else (0.5 * m_e * v_e * v_e if m_e else 0.0)
        imp_e = math.sqrt(2.0 * m_e * e_in) if (m_e and e_in > 0.0) else 0.0
        ev_kin.append((m_e, v_e, e_in, imp_e))

    # Shared two-bank per-event mobility budget + impulse-weighted simultaneous-event cluster energy bound.
    # Preserve reciprocal mobility for the contact solve before bounding
    # the two banks' acoustic excitation by the recorded impact work.
    def bound_pickups():
        p0 = banks[0].per_event_pickup_gains.copy()
        p1 = banks[1].per_event_pickup_gains.copy()
        m0 = banks[0].mass_kg
        m1 = banks[1].mass_kg
        for i in range(len(events)):
            m_e = ev_kin[i][0] or reduced_mass
            y_budget = 1.0 / (4.0 * m_e)
            y_a = float(np.sum(p0[i] ** 2 / m0)) if len(m0) else 0.0
            y_b = float(np.sum(p1[i] ** 2 / m1)) if len(m1) else 0.0
            y_tot = y_a + y_b
            if y_tot > y_budget * (1.0 + 1.0e-12):
                sc = math.sqrt(y_budget / y_tot)
                p0[i] *= sc
                p1[i] *= sc
        # Impulse-weighted coherent cluster energy bound within the same audio sample:
        # even under full elastic rebound (impulse <= 2*I_j), total modal kinetic energy
        # 2 * sum_k (sum_{j in grp} I_j * phi_{j,k})^2 / M_k never exceeds sum_{j in grp} E_j!
        visited = set()
        for i in range(len(events)):
            if i in visited:
                continue
            s_i = int(math.floor(events[i].time_s * 48000.0))
            grp = [
                j for j in range(len(events))
                if int(math.floor(events[j].time_s * 48000.0)) == s_i and abs(events[j].time_s - events[i].time_s) <= 1.0e-6
            ]
            visited.update(grp)
            if len(grp) > 1:
                imps = np.array([ev_kin[j][3] for j in grp], dtype=float)
                e_in_tot = sum(ev_kin[j][2] for j in grp)
                if e_in_tot > 0.0:
                    g0_w = (imps[:, None] * p0[grp]).sum(axis=0) if len(m0) else np.zeros(0)
                    g1_w = (imps[:, None] * p1[grp]).sum(axis=0) if len(m1) else np.zeros(0)
                    e_mod_max = 2.0 * (
                        (float(np.sum(g0_w ** 2 / m0)) if len(m0) else 0.0)
                        + (float(np.sum(g1_w ** 2 / m1)) if len(m1) else 0.0)
                    )
                    if e_mod_max > e_in_tot * (1.0 + 1.0e-12):
                        sc_c = math.sqrt(e_in_tot / e_mod_max)
                        for j in grp:
                            p0[j] *= sc_c
                            p1[j] *= sc_c
        banks[0] = replace(banks[0], per_event_pickup_gains=p0)
        banks[1] = replace(banks[1], per_event_pickup_gains=p1)

    if events and not rail_punch:
        bound_pickups()
    # A frame-constrained surface moves through its elastic coordinates.
    # Only rigid translation contributes to the accelerating-volume dipole.
    u_a, u_b = (0. if g.support_boundary in {"edge_clamped", "fixed_static"}
                else _displaced_volume_per_kg(g, mat) for g, mat in ((geom_a, mat_a), (geom_b, mat_b)))
    radius = _contact_radius(geom_a, geom_b) if pair_contact_radius_m is None else pair_contact_radius_m
    hardness = min(mat_a.indentation_hardness_pa, mat_b.indentation_hardness_pa)
    for i, ev in enumerate(events):
        m = reduced_mass
        v = ev.v_impact_m_s
        if ev.energy_j is not None:
            # Normal work includes the work of a drive between sampled frames.
            # Keep the reduced mass for an undersampled approach. At higher
            # measured speeds only a fraction of that mass participates.
            work_speed = math.sqrt(2*ev.energy_j/m)
            if v < work_speed:
                v = work_speed
            else:
                m = 2*ev.energy_j/v**2
        point_a = points_a[i]
        kd = contact_kd if ev.contact_kd is None else ev.contact_kd
        dynamic = (mat_a, mat_b)
        law = compute_two_body_contact_law(*dynamic, geom_a, geom_b, v, m, kd, pair_contact_radius_m=radius)
        if resolved and "porous_mat" not in (geom_a.shape,geom_b.shape):
            # A constant-loss viscoelastic solid has E'(f) proportional to
            # f^alpha, tan(pi*alpha/2)=eta. Treat the elastomer indentation
            # prior as a low-rate (1 Hz) modulus; keep radiating-body moduli.
            if any(mat.category=="elastomer" for mat in dynamic):
                for _ in range(3):
                    hz = max(1., .5/law.tau_c_s)
                    dynamic = tuple(replace(mat,contact_modulus_pa=mat.contact_modulus_pa*
                        hz**(2*math.atan(mat.loss_factor_eta)/PI)) if mat.category=="elastomer" else mat
                        for mat in (mat_a,mat_b))
                    law = compute_two_body_contact_law(*dynamic,geom_a,geom_b,v,m,kd,pair_contact_radius_m=radius)
        if resolved and geom_a.shape == "solid_cylinder" and geom_b.shape == "flat_plate":
            # An axial flat-ended punch progressively seats on the face.
            # Roughness restricts the engaged fraction of the punch radius.
            # Match its linear indentation work with the native Hertz law
            # at maximum compression, preserving measured event work.
            def punch_law(mass, speed):
                hertz = compute_two_body_contact_law(*dynamic,geom_a,geom_b,speed,mass,kd,
                                                     pair_contact_radius_m=radius)
                indentation = (1.25*mass*speed**2/hertz.k_hertz)**.4
                face = geom_a.dims_m[0]*indentation/(indentation+roughness)
                punch_k = 2*hertz.e_star_pa*face
                punch_travel = speed*math.sqrt(mass/punch_k)
                equivalent = max(hertz.k_hertz,1.25*mass*speed**2/punch_travel**2.5)
                return hertz._replace(k_hertz=equivalent,tau_c_s=hertz.tau_c_s*(hertz.k_hertz/equivalent)**.4)

            law = punch_law(m,v)
            if geom_b.support_boundary == "rail_supported" and not geom_b.is_static:
                # The slab does not recoil as a rigid lump. Match the final
                # kinetic energy of its driven modes to J^2/(2*M_drive).
                # A finite half-sine pulse weights each mobility by |F(f)/J|^2.
                bank = banks[1]
                mobility = bank.per_event_pickup_gains[i]**2/bank.mass_kg
                # The incoming approach speed is fixed before collision.
                # Only the relative degree of freedom accepts rebound work.
                incident_mass = m
                for _ in range(8):
                    ft = bank.frequency_hz*law.tau_c_s
                    spectrum = PI/4*(np.sinc(ft+.5)+np.sinc(ft-.5))
                    inv = (0. if geom_a.is_static else 1/ma) + mobility @ spectrum**2
                    if inv <= 0.:
                        break
                    m = min(incident_mass,1/inv)
                    if ev.measured_load and ev.energy_j is not None and ev.measured_load[0] > 0:
                        # An actuator can continue to do normal work during
                        # loading. The elastic pulse is bounded by both the
                        # recorded work and the integrated normal reaction.
                        impulse = ev.measured_load[0]
                        v = min(math.sqrt(2*ev.energy_j/m),impulse/(2*m))
                    law = punch_law(m,v)
        compliance = 0.
        if not (geom_a.shape in SHELLS and geom_b.shape in SHELLS):
            compliance = (_surface_compliance(mat_a, geom_a, point_a, law.tau_c_s, resolved)
                          + _surface_compliance(mat_b, geom_b, ev.point_b, law.tau_c_s, resolved))
        if geom_a.shape in SHELLS and geom_b.shape in SHELLS:
            # Beyond one wall gauge of local indentation the shell flexes in series.
            force = law.k_hertz**.4*(1.25*m*v*v)**.6
            for shell, stock in ((geom_a, mat_a), (geom_b, mat_b)):
                r, _, gauge = shell.dims_m
                bending_k = 8*stock.youngs_pa*gauge**2/(r*math.sqrt(12*(1-stock.poisson**2)))
                # Average the yielded annular area over the growing indentation.
                yield_fraction = max(0., 1-(bending_k*gauge/force)**2)
                compliance += yield_fraction/bending_k
        if compliance:
            law = compute_two_body_contact_law(*dynamic, geom_a, geom_b, v, m, kd, compliance, pair_contact_radius_m=radius)
        # Hertz trial pressure compared with mean indentation hardness at
        # gross plastic flow. Above onset the rebounding elastic contact
        # carries a smaller fraction of the work into coherent vibration.
        indentation = (1.25*m*v*v/law.k_hertz)**.4
        peak_force = law.k_hertz*indentation**1.5
        patch = (3*peak_force*radius/(4*law.e_star_pa))**(1/3)
        mean_pressure = peak_force/(PI*patch**2)
        if mean_pressure > hardness:
            # A fully plastic impression supports F = H*pi*R*delta.
            # Its additional local travel is in series with any panel flex.
            extra_travel = patch**2/radius*(mean_pressure/hardness-1.)
            law = compute_two_body_contact_law(*dynamic, geom_a, geom_b, v, m, kd,
                                               compliance + extra_travel/peak_force, pair_contact_radius_m=radius)
            recoil = (hardness/mean_pressure)**.625
            restitution = _restitution_from_hc_b(law.diss_hc * v)
            law = law._replace(diss_hc=_hc_b_from_restitution(restitution * recoil) / v)
            for bank in banks:
                bank.per_event_pickup_gains[i] *= recoil
            # Derive post-plastic force and plastic contact footprint from final constitutive state.
            indentation = (1.25*m*v*v/law.k_hertz)**.4
            peak_force = law.k_hertz*indentation**1.5
            patch = math.sqrt(peak_force/(PI*hardness))
        cutoff = min(.8/law.tau_c_s, 8500.)
        # Signed compact accelerating-body dipole at 1 m with equal-and-opposite
        # forces (+F on A, -F on B) and center-to-center propagation phase delay.
        # A shell reduces only its own displaced-volume contribution.
        if rail_punch:
            direct = RHO_AIR/(2*C_AIR)*3*u_a/(4*PI*math.sqrt(3))
        else:
            sep_m = (abs(dipole_radii[1] - dipole_radii[0])
                     if geom_a.support_boundary == "nested_in_vessel"
                     else (dipole_radii[0] + dipole_radii[1]))
            alpha_dip = PI * sep_m / max(C_AIR * law.tau_c_s, 1.0e-12)
            mean_sq_dip = max(0.0, (u_a*u_a + u_b*u_b)/3.0 - 2.0*u_a*u_b*_dipole_cross_integral(alpha_dip))
            direct = (RHO_AIR/(2*C_AIR) * 3/(4*PI)) * (1-pore)**2 * math.sqrt(mean_sq_dip)
        rolling_pair = geom_a.support_boundary == geom_b.support_boundary == "table_resting"
        if geom_a.shape == geom_b.shape == "solid_sphere" and (support_table or rolling_pair):
            aperture = support_table.radius_m if support_table else math.sqrt(2*C_AIR*geom_a.radius_m/cutoff)
            ka = 2*PI*cutoff*aperture/C_AIR
            direct *= 1+ka**2/(1+ka**2)
        rough_fraction = min(1., roughness/radius)
        texture = (direct/law.tau_c_s * math.sqrt(rough_fraction)*(1-pore)
                   / (1+(transit/law.tau_c_s)**2))
        skin = 0.
        # Dynamic surface compliances matching law.e_star_pa identically so C_i/(C_a+C_b) in [0, 1].
        c_pair = [
            (1.0 - dm.poisson**2) / (dm.contact_modulus_perp_pa if gg.face_indentation else dm.contact_modulus_pa)
            for dm, gg in zip(dynamic, (geom_a, geom_b))
        ]
        c_total = c_pair[0] + c_pair[1]
        radiators = []
        fronts = []
        for idx_b, (mat, g, other, local_mass, bank) in enumerate((
            (mat_a, geom_a, geom_b, ma, banks[0]), (mat_b, geom_b, geom_a, mb, banks[1])
        )):
            # In a thin bonded layer the backing carries part of the force.
            # Footprint follows indentation geometry, not half-space force alone.
            acoustic_patch = min(patch, math.sqrt(radius*indentation)) if g.is_static and g.shape == "porous_mat" else patch
            other_mat = mat_b if mat is mat_a else mat_a
            radiators.extend(_volume_radiators(mat, g, other, local_mass, bank, i, acoustic_patch, other_mat=other_mat))
            if resolved and g.shape in {"flat_plate","closed_hollow_box","thin_bowl_shell"} and other.shape not in SHELLS:
                # Early outgoing bending wave. The first J0 lobe sweeps
                # 2*pi*j01*J1(j01)/k_b^2 of surface, k_b^2 = omega/beta.
                # Rayleigh pressure rho_air*dU/dt/(2*pi*r), divided by the
                # point impedance 8*rho*h*beta, gives Pa/N at one metre.
                h = g.wall_thickness_m or g.dims_m[2]
                beta = _plate_scale(mat,h)
                span = 2*g.radius_m if g.shape in SHELLS else min(g.dims_m[:2])
                if h < span/4:
                    areal_mass = mat.density_kg_m3*h
                    if g.support_boundary == "rail_supported":
                        areal_mass = g.mass_kg/g.area_m2
                        axes,shear = _wood_axes(mat)
                        et = axes[2]
                        ex = g.flexural_modulus_pa or mat.youngs_pa
                        d11 = ex*h**3/(12*(1-mat.poisson**2*et))
                        theta = (np.arange(32)+.5)*PI/64
                        cx,sy = np.cos(theta)**2,np.sin(theta)**2
                        cross = mat.poisson*et+2*shear[2]*(1-mat.poisson**2*et)
                        rigidity = d11*(cx**2+2*cross*cx*sy+et*sy**2)
                        beta = 1/np.mean(np.sqrt(areal_mass/rigidity))
                    impedance = 8*areal_mass*beta
                    transmission = impedance/(impedance + peak_force/v)
                    pressure = 1.24846*RHO_AIR*transmission/(8*areal_mass)
                    if g.shape in SHELLS:
                        r, depth, _ = g.dims_m
                        pressure *= math.sin(2*math.atan(depth/r))
                    elif g.shape == "flat_plate" and g.is_static:
                        pressure *= min(1., 2*PI*h/(C_AIR*law.tau_c_s))
                    elif g.shape == "flat_plate":
                        pressure /= math.sqrt(3)  # angle-averaged free-panel dipole
                    low = beta*(PI/span)**2/(2*PI)
                    footprint = max(patch,h)
                    high = min(beta/(2*PI*footprint**2), C_AIR/(2*footprint))
                    if g.support_boundary == "rail_supported":
                        cs = math.sqrt(5/6*ex*math.sqrt(shear[0]*shear[1])*h/areal_mass)
                        high = min(beta/(2*PI*patch**2*math.hypot(1.,beta/(cs*patch))),
                                   C_AIR/(2*patch))
                    if g.shape == "flat_plate":
                        aperture = span
                        if g.support_boundary == "rail_supported":
                            aperture = min(span,2*math.sqrt(beta*law.tau_c_s))
                        high = min(high,C_AIR/aperture)
                    if high > low:
                        fronts.append((pressure,low,high))
            if g.shape == "solid_sphere" and mat.category == "elastomer":
                skin_patch = min(g.radius_m, patch)
                compliance_share = c_pair[idx_b] / c_total if c_total > 0.0 else 0.5
                skin += RHO_AIR*g.radius_m*skin_patch*compliance_share/(2*g.mass_kg)
        puff = math.hypot(*(port.puff_pa_per_n for port in radiators))
        engaged_radius = 0.
        if rail_punch:
            work = .5*m*v*v
            ev_kin[i] = (m, v, work, m*v)
            hertz_k = 4/3*law.e_star_pa*math.sqrt(radius)
            ind_eng = (1.25*m*v*v/hertz_k)**.4
            engaged_radius = geom_a.dims_m[0]*ind_eng/(ind_eng+roughness)
        contacts.append(CompiledContact(ev.time_s, v, m, law, cutoff, direct, texture, puff,
                                        tuple(radiators), skin, tuple(fronts), ev.measured_load, ev.load_intervals, engaged_radius,
                                        banks[1].per_event_pickup_gains[i] if rail_punch else None))
    if events and rail_punch:
        bound_pickups()
    box_work = tuple(kin[2] for kin in ev_kin) if "closed_hollow_box" in (geom_a.shape, geom_b.shape) else ()
    return CompiledImpactPlan(*banks, tuple(contacts), transit, resolved,
                              geom_a.mass_kg if rail_punch else 0., box_work)
