"""Compatibility facade for the layer2 physics package."""
from .physics.bank import ModalBank
from .physics.bodies import BodyGeometrySpec, _body_material
from .physics.body import compile_body_resonator
from .core.constants import (AIR_IMPEDANCE, AUDIO_BAND_HZ, C_AIR, PI,
                             RHO_AIR)
from .core.shapes import SHAPES, SHELLS
from .physics.contact import (
    ContactLaw,
    _contact_radius,
    _hc_b_from_restitution,
    _restitution_from_hc_b,
    _solve_monotone_work_root,
    compute_two_body_contact_law,
    hertz_duration,
    reduced_modulus,
)
from .physics.impact import (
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
from .physics.modal.plate import (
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
from .physics.modal.rail import _rail_resonator, _wall_resonator
from .physics.modal.shell import _shell_modes, _shear_patch
from .physics.slide import (
    CompiledSlidePlan,
    _panel_radiation_efficiency,
    _slide_plate_efficiency,
    compile_two_body_slide_plan,
    panel_radiation,
)

__all__ = [name for name in globals() if not name.startswith("__")]
