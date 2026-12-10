"""Scene layer: the ordered table that maps a body description to a template.

The legacy compiler resolves a body with a chain of shape conditions. This
module is that chain's successor and its only legal reader of a shape name.
It walks the same conditions in the same order, so a body that satisfies two
of them resolves to the earlier one exactly as before, and it answers with a
scene template and a calibration value instead of a mode list.

Two properties are deliberate:

- A rule is matched, not guessed. ``body_spec`` raises when nothing matches,
  because a silent fallback is how a second shape bucket starts.
- ``MIGRATED`` names the rules whose template is already authoritative. The
  body compiler consults it, so a family moves in one commit and the legacy
  branch for it can be deleted rather than shadowed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ...core.shapes import SHELLS
from . import body_builders as builders
from .spec import AssemblySpec

_ELASTOMER = "elastomer"
_BACKED_MODULUS_PA = 30.0e6
_BACKED_FRACTION = 0.5
_BACKED_LOSS = 0.35
_BACKED_SHAPES = frozenset({
    "flat_plate", "flat_table", "porous_mat", "solid_block", "stair_tread",
})
_BACKED_BOUNDARIES = frozenset({"table_resting", "fixed_static"})
_POROUS_SHAPES = frozenset({"flat_table", "porous_mat"})
_RAIL_SHAPES = frozenset({"flat_plate", "flat_table"})
_TABLE_SHAPES = frozenset({
    "flat_table", "isotropic_plate", "orthotropic_plate",
})
_TRANSIT_SHAPES = frozenset({
    "solid_block", "flat_plate", "stair_tread", "wire_rack",
})


class SceneUnavailable(LookupError):
    """A body description no scene rule accepts."""


@dataclass(frozen=True)
class BodyContext:
    """Everything a scene rule may read about one body."""

    geom: object
    mat: object
    points: tuple[tuple[float, float, float], ...]
    support_table: object = None
    contact_load: object = None
    resolved_contact: bool = False
    strike_radii: object = None
    contact_radius_m: float | None = None
    structural_damping_scale: float = 1.0
    bound: bool = False
    """The object is a member of a group, so the group's contacts, not its own
    ground, carry it: a scene states its foot but does not bind it itself."""


@dataclass(frozen=True)
class SceneRule:
    """One shape bucket: what it accepts and which template builds it.

    ``bench_coupled`` states that a body of this family borrows the table
    object's modes when it rests on one. ``whole_bank`` states that the
    scene's compiled bank is the body's final bank, because the family's
    legacy compiler was itself a whole resonator rather than a row list.
    ``shell_section`` states a closed section, whose thickness is not a
    bending gauge. ``wall_base_foot`` states an upright wall standing on its
    own floor, which meets the bench through a boundary layer. Both are facts
    about the family, so the body can ask its matched rule instead of reading
    a shape name.
    """

    name: str
    accepts: Callable[[BodyContext], bool]
    build: Callable[[BodyContext], AssemblySpec]
    bench_coupled: bool = False
    whole_bank: bool = False
    shell_section: bool = False
    wall_base_foot: bool = False


def default_strike_point(geom) -> tuple[float, float, float]:
    """Where a body with no stated strike point is hit.

    A shell is tapped on its lip, where a finger meets the rim. A body with
    no rim is tapped at its own origin.
    """
    if geom.shape in SHELLS:
        return (geom.radius_m, 0.0, geom.dims_m[1])
    return (0.0, 0.0, 0.0)


def has_transit_band(geom) -> bool:
    """True when the body's form carries a transverse transit band.

    A block, plate, tread or rack is thin across its section, so its local
    mobility falls away above the shear transit band. The shape family is
    the one place that fact is stated.
    """
    return geom.shape in _TRANSIT_SHAPES


def contact_points(geom, strike_points) -> tuple[tuple[float, ...], ...]:
    """The contact points a body compiles for, as hashable triples.

    An assembly spec is a cache key, so a point must leave here as plain
    floats: a numpy row would make the spec unhashable. A body with no stated
    strike points keeps the default above.
    """
    if strike_points is None:
        return (default_strike_point(geom),)
    rows = np.asarray(strike_points, dtype=float).reshape(-1, 3)
    return tuple(tuple(float(v) for v in row) for row in rows)


def match_rule(context: BodyContext) -> SceneRule:
    """The first rule that accepts this body."""
    for rule in RULES:
        if rule.accepts(context):
            return rule
    raise SceneUnavailable(
        f"No scene for shape {context.geom.shape!r} with boundary "
        f"{context.geom.support_boundary!r}"
    )


def body_spec(context: BodyContext) -> AssemblySpec:
    """The assembly spec a body description compiles from."""
    return match_rule(context).build(context)


def binds(context: BodyContext) -> bool:
    """Whether this body's scene states a place another object may meet it.

    The group layer asks this instead of knowing which shapes are tables: the
    scene owns the shape knowledge, and a body that declares no support port
    is one no group can bind, whatever it is called.
    """
    return bool(body_spec(context).support_ports)



def _is_backed_rubber(context: BodyContext) -> bool:
    if not _on_backing(context):
        return False
    return _is_soft_elastomer(context.mat) and context.contact_load


def _on_backing(context: BodyContext) -> bool:
    return (context.geom.shape in _BACKED_SHAPES
            and context.geom.support_boundary in _BACKED_BOUNDARIES)


def _is_soft_elastomer(mat) -> bool:
    return (mat.category == _ELASTOMER
            and mat.contact_modulus_pa < _BACKED_MODULUS_PA)


def _is_porous(context: BodyContext) -> bool:
    if context.geom.shape not in _POROUS_SHAPES:
        return False
    # A pad is a fibrous frame that carries slow compression waves. The
    # frame occupies the solid fraction of the volume, so a material with no
    # stiffness or no solid fraction has no wave to compress: the body is a
    # panel that happens to describe its material as porous, not a pad.
    return (context.mat.wave_speed_m_s > 0.0
            and context.mat.porosity_fibrous < 1.0
            and context.mat.porosity_fibrous > _BACKED_FRACTION
            and context.mat.loss_factor_eta > _BACKED_LOSS)


def _is_rail(context: BodyContext) -> bool:
    if context.geom.support_boundary != "rail_supported":
        return False
    return bool(context.resolved_contact
                and context.geom.shape in _RAIL_SHAPES)


def _of_shape(*names: str):
    """A rule that accepts one of the named shapes."""

    def accepts(context: BodyContext) -> bool:
        return context.geom.shape in names

    return accepts


RULES: tuple[SceneRule, ...] = (
    SceneRule("backed_rubber", _is_backed_rubber,
              builders.build_backed_rubber),
    SceneRule("porous", _is_porous, builders.build_porous),
    SceneRule("solid_block", _of_shape("solid_block"), builders.build_block,
              bench_coupled=True),
    SceneRule("stair_tread", _of_shape("stair_tread"), builders.build_tread),
    SceneRule("wire_rack", _of_shape("wire_rack"),
              builders.build_wire_rack),
    SceneRule("solid_cylinder", _of_shape("solid_cylinder"),
              builders.build_cylinder),
    SceneRule("closed_hollow_box", _of_shape("closed_hollow_box"),
              builders.build_box, whole_bank=True),
    SceneRule("open_cyl_vessel", _of_shape("open_cyl_vessel"),
              builders.build_vessel, shell_section=True,
              wall_base_foot=True, whole_bank=True),
    SceneRule("thin_bowl_shell", _of_shape("thin_bowl_shell"),
              builders.build_bowl, bench_coupled=True,
              shell_section=True),
    SceneRule("solid_sphere", _of_shape("solid_sphere"),
              builders.build_sphere, bench_coupled=True),
    SceneRule("rail_supported", _is_rail, builders.build_rail,
              whole_bank=True),
    SceneRule("fixed_wall", _of_shape("fixed_wall"), builders.build_wall,
              whole_bank=True),
    # A mat described with a stiff material is a thin panel: the porous rule
    # above declines it, and a plate is what that description physically is.
    SceneRule("flat_plate", _of_shape("flat_plate", "porous_mat"),
              builders.build_plate),
    SceneRule("table", _of_shape(*_TABLE_SHAPES), builders.build_table),
)

# Rules whose scene is already authoritative. The body compiler routes a body
# to the graph exactly when its rule is listed here, so this set only ever
# grows and the legacy chain only ever shrinks. A family whose scene cannot yet
# express one of its inputs stays out until it can: the open vessel's floor rim
# still stands in for the missing table contact.
MIGRATED: frozenset[str] = frozenset({
    "flat_plate", "porous", "backed_rubber", "solid_sphere", "stair_tread",
    "wire_rack", "solid_cylinder", "thin_bowl_shell", "fixed_wall", "table",
    "solid_block", "closed_hollow_box", "rail_supported",
    "open_cyl_vessel",
})
