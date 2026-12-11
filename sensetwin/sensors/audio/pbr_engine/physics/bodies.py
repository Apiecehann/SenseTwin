"""Body geometry specification and material resolution."""
from __future__ import annotations

import math
from ..core.constants import PI
from ..core.shapes import SHAPES, SHELLS
from ..material.si.prior import SIMaterialPrior
from dataclasses import dataclass, field
from ..material.si.catalog import resolve_si_material
from ..core.shapes import SUPPORT_BOUNDARIES
from .sided_kernel import ENVIRONMENTS

@dataclass(frozen=True)
class BodyGeometrySpec:
    material: str
    shape: str
    mass_kg: float
    dims_m: tuple[float, float, float]
    wall_thickness_m: float = 0.0
    support_boundary: str = "free"
    contact_radius_m: float | None = None
    mount_damping_ns_m: float = field(default=0.0, repr=False)

    is_static: bool = field(default=False, repr=False)
    face_indentation: bool = field(default=False, repr=False)
    modal_mass_kg: float | None = field(default=None, repr=False)
    floor_radius_m: float | None = field(default=None, repr=False)
    rail_spacing_m: float | None = field(default=None, repr=False)
    rail_sep_axis: int = field(default=0, repr=False)
    fixture_offset_m: tuple[float,float] = field(default=(0.,0.), repr=False)
    rail_radius_m: float | None = field(default=None, repr=False)
    fixture_thickness_m: float | None = field(default=None, repr=False)
    fixture_footprint_m: tuple[float,float] | None = field(default=None, repr=False)
    fixture_mass_kg: float = field(default=0., repr=False)
    flexural_modulus_pa: float | None = field(default=None, repr=False)
    material_prior: SIMaterialPrior | None = field(default=None, repr=False, compare=False)
    environment: str = field(default="", repr=False)
    """The air this body's faces radiate into, or empty when it states none."""
    grain_axis: int | None = field(default=None, repr=False)
    """Local x/y/z axis of wood grain; None keeps descending length order."""

    def __post_init__(self):
        if isinstance(self.material, SIMaterialPrior):
            prior_obj = self.material
            object.__setattr__(self, "material", prior_obj.name)
            if self.material_prior is None:
                object.__setattr__(self, "material_prior", prior_obj)
        elif self.material_prior is not None and self.material_prior.name != self.material:
            object.__setattr__(self, "material_prior", None)
        if (self.shape not in SHAPES
                or self.support_boundary not in SUPPORT_BOUNDARIES):
            raise ValueError("Unknown body shape or mechanical boundary")
        if len(self.dims_m) != 3 or not all(math.isfinite(x) and x > 0 for x in (*self.dims_m, self.mass_kg)):
            raise ValueError("A body needs positive finite mass and three positive dimensions")
        if not math.isfinite(self.wall_thickness_m) or self.wall_thickness_m < 0:
            raise ValueError("Invalid wall thickness")
        if self.shape in SHELLS | {"closed_hollow_box"} and self.wall_thickness_m <= 0:
            raise ValueError("A shell requires a positive wall thickness")
        if self.contact_radius_m is not None and (not math.isfinite(self.contact_radius_m) or self.contact_radius_m <= 0):
            raise ValueError("Invalid contact curvature radius")
        if self.modal_mass_kg is not None and (not math.isfinite(self.modal_mass_kg) or self.modal_mass_kg <= 0):
            raise ValueError("Invalid modal mass")
        if self.floor_radius_m is not None and (not math.isfinite(self.floor_radius_m) or self.floor_radius_m <= 0):
            raise ValueError("Invalid floor radius")
        if self.flexural_modulus_pa is not None and (not math.isfinite(self.flexural_modulus_pa) or self.flexural_modulus_pa <= 0):
            raise ValueError("Invalid flexural modulus")
        if not math.isfinite(self.mount_damping_ns_m) or self.mount_damping_ns_m < 0:
            raise ValueError("Invalid mount damping")
        if self.environment and self.environment not in ENVIRONMENTS:
            raise ValueError(f"Unknown face environment {self.environment!r}")
        self._validate_grain_axis()

    def _validate_grain_axis(self) -> None:
        if self.grain_axis is None:
            return
        if self.grain_axis not in (0, 1, 2) or self.shape != "solid_block":
            raise ValueError("grain_axis is a local solid-block axis")
        if _body_material(self).category != "wood":
            raise ValueError("grain_axis requires a wood block")

    @property
    def contact_model(self) -> str:
        """The body's shape in the neutral contact-model vocabulary."""
        from .contact_models import contact_model_for_shape
        return contact_model_for_shape(self.shape)

    @property
    def area_m2(self):
        x, y, _ = self.dims_m
        return PI * x*x if self.shape in SHELLS | {"solid_sphere", "solid_cylinder"} else x*y

    @property
    def radius_m(self):
        return math.sqrt(self.area_m2 / PI)

    @property
    def curvature_m(self):
        if self.contact_radius_m is not None:
            return self.contact_radius_m
        if self.shape in SHELLS | {"solid_sphere"}:
            return self.dims_m[0]
        if self.shape == "solid_block":
            return min(self.dims_m[:2]) * .5  # equivalent face curvature without edge metrology
        return math.inf

    @classmethod
    def cylinder(cls, mat, mass, radius, height, floor, boundary="free", *, mount_damping_ns_m=0.):
        # dims[2] is cylindrical wall gauge. wall_thickness_m specifies the end plate.
        wall = (mass / mat.density_kg_m3 - PI*radius**2*floor) / (2*PI*radius*height)
        if not 0 < wall < radius:
            raise ValueError("Vessel mass is inconsistent with the specified floor, radius and height")
        return cls(mat.name, "open_cyl_vessel", mass, (radius, height, wall), floor, boundary,
                   mount_damping_ns_m=mount_damping_ns_m, material_prior=mat)

def _body_material(geom: BodyGeometrySpec) -> SIMaterialPrior:
    if geom.material_prior is not None and geom.material_prior.name == geom.material:
        return geom.material_prior
    return resolve_si_material(geom.material)
