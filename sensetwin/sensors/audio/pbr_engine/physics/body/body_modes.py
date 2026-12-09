"""Body resonator mode families: geometry shape to modal table."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import AUDIO_BAND_HZ, PI
from ..faces import (
    block,
    cosine_rod,
    cosine_tread,
    disk_pair,
    disk_piston,
    panel,
    piston,
    piston_pair,
    sphere,
    tilt,
    torsion,
)
from ..modal.plate import (
    _block_mode_specs,
    _loaded_cushion_modes,
    _plate_is_clamped,
    _plate_modal_mass,
    _plate_phi,
    _table_modes,
)
from ..modal.shell import _shear_patch
from .body_modes_shapes import _add_hollow_box, _add_shell
from .environment import stated_face
from .graph_source import plate_orders, scene_assembly
from .mode_row import ModeRow


def _mode_adder(state, target=None):
    """Build the audited mode appender for this body."""
    sink = state.modes if target is None else target

    def add(label, hz, pickup=1., inertia=None, weight=1., extra_eta=0.,
            area=None, wavenumbers=None, face=None):
        if 0 < hz <= AUDIO_BAND_HZ:
            sink.append(ModeRow(
                label, hz, np.broadcast_to(pickup, (len(state.points),)),
                inertia or state.body_mass/2, weight, extra_eta,
                area or state.radiation_area, wavenumbers, face))
    return add


def _add_backed_rubber(state, add):
    """Add the shear mode of a nearly incompressible layer on a rigid backing."""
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
    add("pad_shear", shear_speed/(2*span), inertia=inertia, area=area,
        face=piston((math.sqrt(area), math.sqrt(area))))


def _add_porous(state, add):
    """Add drained-frame compression modes of a fibrous pad."""
    state.phi = state.mat.porosity_fibrous
    modal_mass = state.body_mass/2
    radiating_area = state.geom.area_m2
    if state.contact_load and state.geom.support_boundary == "table_resting":
        load, load_mat = state.contact_load
        frequencies, modal_mass = _loaded_cushion_modes(state.mat, state.geom, load, load_mat)
        radiating_area = min(state.geom.area_m2, PI*(load.radius_m+state.z)**2)
        state.radiation_area = radiating_area
    else:
        # Unloaded drained-frame slow waves can vent across the whole pad.
        c_slow = state.mat.wave_speed_m_s*math.sqrt(1-state.phi)
        drainage = math.sqrt(state.z*state.geom.radius_m)
        frequencies = c_slow*np.sqrt(np.arange(1, 5))/(4*drainage)
    side = math.sqrt(radiating_area)
    for order, hz in enumerate(frequencies, start=1):
        # The compressed footprint, not the whole pad, is the moving surface.
        add("compression", hz, inertia=modal_mass/order, weight=1/order,
            extra_eta=state.phi, face=piston((side, side)))


def _add_block(state, add):
    """Add standing-mode families of an isotropic or orthotropic block."""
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
        add("support_heave", state.heave, inertia=state.body_mass,
            extra_eta=state.joint_loss, face=piston((state.x, state.y)))
        for axis, span in enumerate((state.x, state.y)):
            # I about the horizontal centroid axis, driven by a signed moment arm.
            lever = np.clip(state.points[:,axis]/(span/2), -1., 1.)
            rock = state.heave*math.sqrt(3/(1+(state.z/span)**2))
            add("support_rock", rock, lever, inertia=state.body_mass*(1+(state.z/span)**2)/3,
                extra_eta=state.joint_loss,
                face=tilt((state.x, state.y), axis))
    lengths = np.sort(state.geom.dims_m)[::-1]
    for label, hz, spec in _block_mode_specs(state.mat, state.geom.dims_m):
        taper = 1/(1+(hz/5800.)**4) if label == "weyl" else 1.
        add(label, hz, pickup=overlap, weight=taper,
            face=_block_face(lengths, label, spec))


def _block_face(lengths, label, spec):
    """The face a block bulk mode actually moves."""
    if label == "axial":
        axis = spec[0]
        others = [value for value in range(3) if value != axis]
        # A free-free stretch moves both ends outward, so both end faces
        # radiate and the separation sets their retarded phase.
        return piston_pair((lengths[others[0]], lengths[others[1]]),
                           lengths[axis])
    if label == "torsion":
        return torsion((lengths[0], lengths[1], lengths[2]), spec[0])
    if label == "bend":
        axis, polarization, order = spec
        third = 3 - axis - polarization
        return block((lengths[axis], lengths[third]), "bend", (order,))
    return block((lengths[0], lengths[1]), "bend", (spec[0],))


def _add_tread(state, add):
    """Add tread bending and surface-wave families."""
    shear_speed = state.mat.wave_speed_m_s/math.sqrt(2*(1+state.mat.poisson))
    for order in range(1, 5):
        # A tread can flex between its constrained ends as well as
        # carry surface waves. Include shear/rotary inertia for thick stock.
        k = (order+.5)*PI/state.x
        slenderness = (k*state.z)**2/12
        correction = math.sqrt(1+slenderness*(1+2*(1+state.mat.poisson)/(5/6)))
        bend = k*k*state.z*state.mat.wave_speed_m_s/(math.sqrt(12)*2*PI*correction)
        add("tread_bend", bend, weight=1/order**2, extra_eta=state.z/state.x,
            face=cosine_tread(state.x, state.y, order))
        add("surface_wave", .92*shear_speed*order/(2*state.x), weight=1/order**2,
            extra_eta=min(1., state.z/state.x),
            face=cosine_tread(state.x, state.y, order))


def _add_wire(state, add):
    """Add bending and axial modes of a fixed wire rack."""
    _add_rod(state, add, wire=True)


def _add_cylinder(state, add):
    """Add bending and axial modes of a free cylinder."""
    _add_rod(state, add, wire=False)


def _add_rod(state, add, wire):
    """Add bending and axial modes of a thin rod."""
    if wire:
        state.length, diameter = state.x, state.y
    else:
        state.length, diameter = state.y, 2 * state.x
    for order in range(1, 5):
        k = (order+.5)*PI/state.length
        freq = k*k*diameter*state.mat.wave_speed_m_s/(8*PI*math.sqrt(1+(k*diameter/4)**2))
        fixed = .035 if wire and state.geom.is_static else 0.
        add("rod_bend", freq, weight=1/order, extra_eta=fixed,
            face=cosine_rod(state.length, diameter, order))
    add("rod_axial", state.mat.wave_speed_m_s/(2*state.length),
        face=disk_pair(diameter/2.0, state.length))


def _add_sphere(state, add):
    """Add spheroidal modes of a solid sphere."""
    cs = state.mat.wave_speed_m_s/math.sqrt(2*(1+state.mat.poisson))
    for order in range(2, 6):
        add("spheroidal", cs*math.sqrt((order-1)*(order+2))/(2*PI*state.x),
            weight=1/order, face=sphere(state.x, (order,)))


def _add_vessel(state, add):
    """Add the open-cylinder shell and floor families."""
    _add_shell(state, add, bowl=False)


def _add_bowl(state, add):
    """Add the spherical-cap shell and axisymmetric families."""
    _add_shell(state, add, bowl=True)


def _plate_orders(state):
    """The plate's modal orders: the scene's once the family has migrated."""
    compiled = scene_assembly(state)
    if compiled is None:
        return _table_modes(state.mat, state.geom)
    return plate_orders(compiled)


def _add_plate(state, add):
    """Add point-loaded bending modes of a flat plate."""
    # Plate bending mobility is concentrated in the lowest spatial orders.
    # Apply the point load with its actual sign at each strike coordinate.
    boundary = "clamped" if _plate_is_clamped(state.geom) else "supported"
    for m, n, hz in _plate_orders(state):
        add("plate", hz, _plate_phi(state.geom, state.points, m, n), inertia=_plate_modal_mass(state.geom, state.body_mass, m, n),
            weight=1. if state.resolved_contact else 1/(m*n)**2, area=state.geom.area_m2/(m*n),
            wavenumbers=(m*PI/state.x, n*PI/state.y),
            face=panel(state.geom.dims_m, (m, n), boundary))


def _table_orders(state):
    """The table plate's orders: the scene's once the family has migrated."""
    compiled = scene_assembly(state)
    if compiled is None:
        return _table_modes(state.mat, state.geom)
    return plate_orders(compiled)


def _add_table_plate(state, add):
    """Add generic table-top bending modes with explicit wavenumbers."""
    for m, n, hz in _table_orders(state):
        add("plate", hz, inertia=state.body_mass/4, wavenumbers=(m*PI/state.x, n*PI/state.y),
            face=panel(state.geom.dims_m, (m, n), back=stated_face(state.geom)))


ROW_BUILDERS = {
    "backed_rubber": _add_backed_rubber,
    "porous": _add_porous,
    "solid_block": _add_block,
    "stair_tread": _add_tread,
    "wire_rack": _add_wire,
    "solid_cylinder": _add_cylinder,
    "closed_hollow_box": _add_hollow_box,
    "open_cyl_vessel": _add_vessel,
    "thin_bowl_shell": _add_bowl,
    "solid_sphere": _add_sphere,
    "flat_plate": _add_plate,
    "table": _add_table_plate,
}
