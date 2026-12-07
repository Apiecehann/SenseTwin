"""The elastomer a gel pad is made of, and the three numbers a rigid shape reads of it.

This is the material half of the gel tier (`sensetwin.sensors.gel`): the two Lamé parameters VBD is handed, the viscosity
the declared Newton's ``k_damp`` is, and the particle-against-shape pair a contact is built from — each stated per unit
*area* of the pad's own surface wherever a discretisation would otherwise make it a property of the mesh. What a pad's
particles are, and how they are written into a model, is :mod:`sensetwin.sensors.gel_body`'s.

**The material is a conversion, not a copy.** Taccel states a Young's modulus and a Poisson ratio (5e5 Pa and 0.4); VBD
takes the two Lamé parameters, so the pair is converted rather than copied — ``k_mu = E / (2 (1 + nu))`` = **1.786e5 Pa**
and ``k_lambda = E nu / ((1 + nu) (1 - 2 nu))`` = **7.143e5 Pa** for those two numbers. The damping has no Taccel
counterpart at all, and the one this tier carries is *not* a ported number either: the **unit of ``k_damp`` moved between
the two Newtons**, so the ``0.1`` this tier carried is a viscosity of 0.1 Pa s on the declared one and the gel it states
is ``GEL_RELAXATION`` over the shear modulus, **1.7857e4 Pa s** (:data:`GEL_VISCOSITY`) — which is the number the material
**states**, and which the tier's own attachment carries. A pad **pinned** to its finger is measured not to survive it,
which is why the pin is not that attachment (`sensetwin.sensors.gel_attachment`, `docs/sensors_and_calibration.md`).

**What is measured, and what is not.** On the shipped pad a 2 mm push from a rigid box indents the coat by **0.0562 mm**
at the defaults below, and on Taccel's own coarse mesh — 98 particles — the same push reads **0.0465 mm**: the two are
the same *surface* (`GEL_CONTACT_PRESSURE`) and the difference is the resolution, because the coarse mesh's linear tets
are stiffer than the elastomer they stand for. What the number is *not* is the gel's modulus: two orders of magnitude of
modulus move it by more than an order of magnitude (**0.4108 mm** at ``k_mu = 5e3`` against **0.0062 mm** at
``k_mu = 1.79e6``), which is the measurement that says the two are not separable at a pad's resolution
(:mod:`tools.diag_tactile`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "GEL_CONTACT_PRESSURE",
    "GEL_DENSITY",
    "GEL_PARTICLE_RADIUS",
    "GEL_POISSON",
    "GEL_RELAXATION",
    "GEL_SOFT_CONTACT_KD",
    "GEL_SOFT_CONTACT_MU",
    "GEL_VISCOSITY",
    "GEL_YOUNG",
    "GelMaterial",
    "apply_gel_contacts",
    "lame_from_young",
]

GEL_YOUNG: float = 5.0e5
"""The pad's Young's modulus [Pa] — Taccel's own number for its gel, and the one the material is converted from."""

GEL_POISSON: float = 0.4
"""The pad's Poisson ratio [-] — Taccel's own, and near-incompressible (0.5 is rubber at its limit)."""

GEL_DENSITY: float = 1.0e3
"""The pad's density [kg/m^3]: a silicone gel, which is the same number Taccel states."""

GEL_RELAXATION: float = 1.0e-1
"""How long the gel takes to relax a shear [s] — **what the line this branch started from meant by ``0.1``**.

1.2.1 read the tet damping as a coefficient **against the elastic stiffness**: it documents ``k_damp`` as a "Rayleigh
damping coefficient [-] (dimensionless)" on the asset and builds ``hessian * (1 + damping / dt)``, which makes the number
a *time* — while that same version's own ``Model`` array already documents the same numbers as ``[Pa s]``. So this is the
gel's relaxation time as the old line stated it, and the viscosity that time is on the declared Newton is
``GEL_RELAXATION * k_mu`` = **1.7857e4 Pa s**, which is :data:`GEL_VISCOSITY` and what the material is built with.
"""

GEL_VISCOSITY: float = GEL_RELAXATION * (GEL_YOUNG / (2.0 * (1.0 + GEL_POISSON)))
"""The gel's own viscosity [Pa s] — :data:`GEL_RELAXATION` over its shear modulus, **1.7857e4 Pa s**, and the number
:class:`GelMaterial` is built with.

**A viscosity is a material property, so this one is the gel's, and what refuses it is the glue.** Measured at it on the
tier's own scene, a pad whose glued face is the pinned boundary is **not carried at all**: over the arm's own **9.25 mm**
the coat ends **9.0501 mm** from where the rigid increment would put the shape the gel was in — a pad-sized 9.05 mm of a
9.25 mm carry — and after the frame stops the coat does not settle but **multiplies**, reading **300.7 um** thirty
sub-steps past the stop, **1.05 mm** at 100 and **2.67 mm** at 300. The anchored glue — the tier's own attachment
(`docs/sensors_and_calibration.md`) — carries the same gel over the same carry to **0.0096 mm** and settles it to **0.79 um** 300
sub-steps later, and the velocity the seam states is not what separates them: the same anchored pad with the frame's
motion written as a velocity as well settles to **0.75 um**. So the viscosity a pad may be built with is a function of its
**attachment** and not of its material alone, and this is the one a run is handed
(`tests/hardware/test_gel_coast.py::test_a_coast_at_the_gels_own_viscosity_is_the_attachment_and_not_the_trajectory`,
`tests/hardware/test_gel_glue.py::test_an_anchored_glue_is_a_boundary_the_solver_integrates`).
"""


GEL_PARTICLE_RADIUS: float = 5.0e-4
"""A particle's contact radius [m] — how close a rigid shape must come before it touches the gel.

**It changes the reading, not just the resolution.** The contact begins at this distance from a particle's *centre*, so
the same push indents the coat **0.0226 mm** at **0.2 mm**, **0.0562 mm** at **0.5 mm** and **0.1935 mm** at **1.5 mm**
(:mod:`tools.diag_tactile`, `tests/hardware/test_gel.py`). A quarter of the shipped lattice's **2.8571 mm** cell, and that
is what keeps it a property of the *contact* rather than of the mesh: with the pipeline's **0.25 mm** margin the reach is
**0.75 mm** — half a cell — where a reach at or above the cell would let one particle feel a shape its neighbour cannot,
and the surface would stop being sampled at all.
"""

GEL_CONTACT_PRESSURE: float = 2.9666e7
"""How stiff the gel is against a rigid shape, **per unit area of its own surface** [N/m^3] — the tier's fitted number.

**Newton's soft contact is a spring per particle, and a spring per particle is not a material.** The law is
``F = soft_contact_ke * overlap`` for each particle within ``radius + margin`` of a shape, so a coat sampled more finely
is a *stiffer surface* by the ratio of the squares of the two spacings: measured, the same ``1e3 N/m`` reads a
**0.1692 mm** press on the shipped lattice where the pressure it states reads **0.0562 mm**, and the force that press puts on
a rigid body grows with the particle count until the coupled solve leaves the representable range — measured, the shipped
cube grasp dies at control step **109** with the lattice at 1e3 N/m and runs its whole cycle at the pressure. A stiffness
per unit area is what survives a change of resolution, and that is what a gel has.

The number is Taccel's own mesh, read as an area: its coat samples the pad's 40 mm face with 43 vertices every
**5.8067 mm**, and the tier's fitted ``1e3 N/m`` per particle is that over one such patch — ``1e3 / (5.8067 mm)^2`` =
**2.9666e7 N/m^3**. Measured on the shipped lattice, whose coat is sampled every **2.8571 mm**: a 2 mm push from a
16 mm indenter indents it **0.0562 mm** at the pressure, against **0.0465 mm** on Taccel's own mesh, which is the
resolution and not the material (:mod:`tools.diag_tactile`, :meth:`GelMaterial.contact_ke`).
"""

GEL_SOFT_CONTACT_KD: float = 1.0e-2
"""The particle-against-shape contact damping, **as a ratio to the stiffness** [-] — so a resolution does not move it.

**A ratio, because the number is a discretisation.** Newton applies this on each *particle's* own spring, so the damping
a surface carries is the per-particle coefficient times how many particles are in reach — and that count moves with the
inverse square of the coat's spacing while the material does not. Stated against the stiffness, the aggregate drag over a
surface is what a resolution leaves alone, and :func:`apply_gel_contacts` is where the ratio becomes the absolute
coefficient the model is handed: ``contact_ke(spacing) * this``.

**That absolute coefficient is in the declared Newton's unit, and the ratio is the one this tier already ran.** VBD
builds its damping Hessian as ``kd / dt`` where the line this branch started from built ``kd * ke / dt``, so
``soft_contact_kd`` on the model is a **[N s/m]** coefficient here and a relative factor there. At Taccel's own
**5.8067 mm** spacing :meth:`GelMaterial.contact_ke` is **1.0003e3 N/m**, so **1e-2** of it is **10 N s/m** — the number
the coarse pad shipped with, and the same coefficient the declared Newton's own reading of the old ``1e1`` gives, which is
what makes this a reconciliation rather than a re-fit. On the shipped **2.8571 mm** lattice the same ratio is
**2.4217 N s/m**, and that is the point: a finer coat is a smaller spring per particle and the same drag over the surface.
"""

GEL_SOFT_CONTACT_MU: float = 0.5
"""The particle-against-shape friction coefficient [-]."""


def lame_from_young(young: float, poisson: float) -> tuple[float, float]:
    """Returns the two Lamé parameters ``(k_mu, k_lambda)`` [Pa] of an isotropic elastic solid.

    The conversion VBD's material wants, in closed form: ``k_mu = E / (2 (1 + nu))`` is the shear modulus and
    ``k_lambda = E nu / ((1 + nu) (1 - 2 nu))`` the second parameter. At ``nu = 0`` the second is zero — a solid with no
    resistance to volumetric change beyond its shear — and at the incompressible limit ``nu -> 0.5`` it diverges, which
    is the one place a Poisson ratio cannot be stated as a number.

    Args:
        young: Young's modulus [Pa].
        poisson: Poisson's ratio [-], in ``(-1, 0.5)``.

    Returns:
        ``(k_mu, k_lambda)`` [Pa].

    Raises:
        ValueError: If the ratio is outside the range an isotropic solid has, where the conversion has no answer.
    """
    if not -1.0 < poisson < 0.5:
        raise ValueError(
            f"a Poisson ratio is in (-1, 0.5) for an isotropic solid, and {poisson} is not; at 0.5 the second Lamé "
            f"parameter diverges, which is what incompressible means"
        )
    return (
        young / (2.0 * (1.0 + poisson)),
        young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)),
    )


@dataclass(frozen=True, slots=True)
class GelMaterial:
    """What a pad's elastomer is: a Neo-Hookean solid and how it behaves against a rigid shape.

    Attributes:
        density: Mass per unit volume [kg/m^3].
        k_mu: The first Lamé parameter [Pa]; build from a Young's modulus with :func:`lame_from_young`.
        k_lambda: The second Lamé parameter [Pa].
        k_damp: The tet viscosity [Pa s] the declared Newton's VBD reads (see :data:`GEL_VISCOSITY`); the material
            property behind it is the relaxation time :data:`GEL_RELAXATION`.
        particle_radius: A particle's contact radius [m] (see :data:`GEL_PARTICLE_RADIUS`).
        soft_contact_pressure: How stiff the gel is against a rigid shape per unit area of its surface [N/m^3] (see
            :data:`GEL_CONTACT_PRESSURE`); :meth:`contact_ke` is what a solver is handed, and it is this times the
            square of the pad's own contact spacing.
        soft_contact_kd: The particle-against-shape damping [-], relative to the stiffness (see
            :data:`GEL_SOFT_CONTACT_KD`).
        soft_contact_mu: The particle-against-shape friction coefficient [-].
    """

    density: float = GEL_DENSITY
    k_mu: float = 1.786e5
    k_lambda: float = 7.143e5
    k_damp: float = GEL_VISCOSITY
    particle_radius: float = GEL_PARTICLE_RADIUS
    soft_contact_pressure: float = GEL_CONTACT_PRESSURE
    soft_contact_kd: float = GEL_SOFT_CONTACT_KD
    soft_contact_mu: float = GEL_SOFT_CONTACT_MU

    def contact_ke(self, spacing: float) -> float:
        """Returns the per-particle stiffness a coat sampled every ``spacing`` metres needs [N/m].

        Newton's number, not the material's: ``F = ke * overlap`` acts on each particle that is in reach, so the same
        surface stiffness is a smaller spring the more finely the surface is sampled — :data:`GEL_CONTACT_PRESSURE` over
        one particle's own patch, ``pressure * spacing^2``.

        Args:
            spacing: The pad's contact spacing [m], from :meth:`sensetwin.sensors.pad.PadRig.contact_spacing`.

        Returns:
            The per-particle stiffness [N/m] to state on the model and on any shape the gel touches.
        """
        return self.soft_contact_pressure * float(spacing) ** 2

    @classmethod
    def from_young(cls, young: float = GEL_YOUNG, poisson: float = GEL_POISSON, **rest: Any) -> "GelMaterial":
        """Returns the material a Young's modulus and a Poisson ratio state [Pa].

        Args:
            young: Young's modulus [Pa].
            poisson: Poisson's ratio [-].
            **rest: Any other field of :class:`GelMaterial`, stated as it is.

        Returns:
            The material, with its two Lamé parameters converted rather than copied.
        """
        k_mu, k_lambda = lame_from_young(young, poisson)
        return cls(k_mu=k_mu, k_lambda=k_lambda, **rest)


def apply_gel_contacts(model: Any, material: GelMaterial, spacing: float) -> None:
    """Writes a material's three contact numbers onto a finalized Newton model [-].

    Newton keeps ``soft_contact_ke``/``kd``/``mu`` on the model, not on the builder, so a pad's contact behaviour is
    stated in two places unless a caller is told: this is the second half of :func:`add_gel_pad`. And **two** of the three
    are *discretisations* rather than material properties: the stiffness is stated per unit area and the damping as a
    ratio to it, so this is where both become the per-particle numbers Newton reads
    (:meth:`GelMaterial.contact_ke`, :data:`GEL_SOFT_CONTACT_KD`).

    **And it writes the stiffness and the damping onto the shapes as well, because a gel is both halves of every pair it
    is in — and only those two.** Newton builds the particle-against-shape coefficient as the *mean* of the two materials,
    so the model's scalar alone states half a law and the other half is each rigid shape's own number — Newton's default
    ``ShapeConfig.ke`` of **2.5e3 N/m**, which knows nothing about a pad's resolution. Measured, a shape left there puts
    the pair at **1.75x** the material on Taccel's **5.8067 mm** mesh and **5.66x** it on the shipped **2.8571 mm**
    lattice, and the discrepancy grows without bound as a coat is refined — the opposite of what a statement per unit
    area is for. Writing those two arrays is what makes the mean the material (`docs/sensors_and_calibration.md`,
    `tests/hardware/test_gel_material.py::test_the_pair_a_gel_meets_is_the_materials_own_number`).

    **The friction is the third number and it is not the model's to state.** ``ke`` and ``kd`` are means; ``mu`` is a
    **geometric mean**, ``sqrt(soft_contact_mu * shape_material_mu[shape])``
    (``_average_contact_material``, and the same mixing in the rigid-side wrapper ``evaluate_body_particle_contact``), so
    the shape's number is the *object's* own friction and not a missing half. Writing the gel's over it replaces the pair
    with the gel against itself: measured on the coupled play cycle, **every** shape in the scene read the gel's **0.5** —
    the one shape that scene states **3.0** for included — where leaving the scene as it stands keeps that shape at 3.0 and
    makes the pair on it **1.2247**. And ``shape_material_mu`` is what the MuJoCo solver reads as each geom's sliding
    friction (``newton/_src/solvers/mujoco/kernels.py``, ``geom_friction = vec3f(shape_mu[shape], ..)``), so the write
    reached a padded run's *rigid* contacts too
    (`tests/hardware/test_gel_material.py::test_a_padded_model_does_not_restate_the_scenes_friction`).

    Args:
        model: A finalized :class:`newton.Model`.
        material: The material the pad was added with.
        spacing: The pad's own contact spacing [m] — ``soft_contact_ke`` on a model whose gel is a lattice is not the
            number a coarse mesh's is, and a model that is handed the wrong one is a gel of the wrong stiffness and the
            wrong damping.
    """
    stiffness = material.contact_ke(spacing)
    damping = stiffness * material.soft_contact_kd
    model.soft_contact_ke = stiffness
    # The ratio becomes the coefficient here, once, so that neither number has to be re-fitted when a coat's spacing
    # changes - which is the whole reason the material states one of them as a ratio.
    model.soft_contact_kd = damping
    model.soft_contact_mu = material.soft_contact_mu
    # **Two arrays and not three.** The friction the law mixes with this one is a geometric mean, so a shape's own mu is
    # the *object's* material rather than a missing half of the gel's; see this function's docstring.
    for attribute, value in (
        ("shape_material_ke", stiffness),
        ("shape_material_kd", damping),
    ):
        shapes = getattr(model, attribute, None)
        if shapes is not None and shapes.size > 0:
            shapes.fill_(float(value))
