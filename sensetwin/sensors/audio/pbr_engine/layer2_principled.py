"""Compatibility facade for the layer2 physics package."""
from .layer2.bank import ModalBank
from .layer2.body import BodyGeometrySpec, _body_material
from .layer2.body_compiler import compile_body_resonator
from .layer2.common import (
    AIR_IMPEDANCE,
    AUDIO_BAND_HZ,
    C_AIR,
    PI,
    RHO_AIR,
    SHAPES,
    SHELLS,
)
from .layer2.contact import (
    ContactLaw,
    _contact_radius,
    _hc_b_from_restitution,
    _restitution_from_hc_b,
    _solve_monotone_work_root,
    compute_two_body_contact_law,
    hertz_duration,
    reduced_modulus,
)
from .layer2.impact import (
    CompiledContact,
    CompiledImpactPlan,
    ImpactEvent,
    VolumeRadiator,
    _dipole_cross_integral,
    _displaced_volume_per_kg,
    _participating_mass,
    _surface_compliance,
    _volume_radiators,
    compile_two_body_impact_plan,
)
from .layer2.modal.plate import (
    _block_frequencies,
    _lid_modal_mass,
    _loaded_cushion_modes,
    _plate_area_mean,
    _plate_f,
    _plate_is_clamped,
    _plate_modal_mass,
    _plate_phi,
    _plate_scale,
    _sealed_lid_modes,
    _table_modes,
    _wood_axes,
    cantilever_bank,
    plate_work_fraction,
)
from .layer2.modal.rail import _rail_resonator, _wall_resonator
from .layer2.modal.shell import _shell_modes, _shear_patch
from .layer2.slide import (
    CompiledSlidePlan,
    _panel_radiation_efficiency,
    _slide_plate_efficiency,
    compile_two_body_slide_plan,
    panel_radiation,
)

__all__ = [name for name in globals() if not name.startswith("__")]
