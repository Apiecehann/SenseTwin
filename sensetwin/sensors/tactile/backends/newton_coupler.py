"""The Newton coupler SenseTwin runs, and the seams upstream's manager leaves open.

A padded task and a soft-acoustic specimen are the same shape of problem: one model partitioned into a rigid entry and
a VBD entry, coupled by Newton's ``isaaclab_contrib.coupling`` package. What upstream does not serve is this
framework's contract at three points. Its :meth:`_build_solver` refuses a run that reports contacts, while every
padded task declares two contact sensors before the solver is built
(``sensetwin.sensors.tactile.contact``). Its step has no per-substep seam, and a gel's carry and a specimen's
attachment loads both have to be written **before** the coupler distributes the state to its entries. And its
``particle_contact_buffer`` sizing is a property of the finalized model, so it cannot be stated on a config.

This module is the subclass that closes those gaps, plus the model queries its selectors need. The pad and the audio
specimen each subclass it and add one hook: a gel carries itself from the sub-step seam
(:func:`sensetwin.sensors.tactile.backends.newton_pad.carry_pads`), and a specimen writes its spring loads into the
state the coupler is about to distribute (:mod:`sensetwin.sensors.tactile.backends.newton_audio_coupler`). A run that
carries neither pays for neither.

Nothing here imports the stack: the manager class is built on first use through :mod:`sensetwin.sim.upstream`, and the
two feature subclasses are built by their own modules.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from sensetwin.sim.upstream import resolve_symbol

__all__ = [
    "ENTRY_RIGID",
    "ENTRY_SOFT",
    "FINGER_BODY_NAMES",
    "HAND_BODY_NAME",
    "PRESSABLE_BODIES",
    "ROBOT_BODY_PREFIX",
    "coupler_base_class",
    "pressable_bodies",
    "rigid_entry_solver_cfg",
    "vbd_particle_contact_buffer",
    "vbd_rigid_contact_buffer",
]

ENTRY_RIGID: str = "rigid"
"""The entry that owns every body, joint and shape, solved by the task's own MuJoCo block [-]. """

ENTRY_SOFT: str = "soft"
"""The entry that owns every particle, solved by VBD, and that receives the proxy bodies [-]. """

HAND_BODY_NAME: str = "panda_hand"
"""The palm, by literal body name — the same body :data:`sensetwin.sensors.contact.HAND_BODY_EXPR` names [-].

Spelled out rather than imported, and asserted equal by the coupler tests: this module is imported on the physics path,
and the sensor tier's kind registry is a graph a solver does not need.
"""

FINGER_BODY_NAMES: tuple[str, ...] = ("panda_leftfinger", "panda_rightfinger")
"""The two jaws, by literal body name — the pair :data:`sensetwin.sensors.contact.FINGER_BODIES` names [-].

A proxy that named only the palm would leave the gel's contact with the jaw that presses it outside the soft solve,
which is the contact a grasp is *made* of.
"""

ROBOT_BODY_PREFIX: str = "panda_"
"""What every link of this task's robot is named [-], and the rule that tells a link from what a pad may press.

A *name*, not a structure: Newton knows which bodies an articulation owns, but the proxy is built while the model is
being partitioned and the coupler's own entries are the articulations. A robot whose links are not ``panda_*`` is a
robot whose proxy list changes, and the name is the same kind of statement every other body-selected term in this
framework makes (``sensetwin.sensors.contact.FINGER_BODY_EXPR``).
"""

PRESSABLE_BODIES: str = "*"
"""Proxy-body sentinel: every body a pad or a specimen may press, resolved against the finalized model [-].

A ``CouplerProxyMappingCfg.bodies`` list is a static selector, but this framework's rule is dynamic — "the palm, the
jaws, and every body that is not a robot link" depends on what the task spawned. :meth:`_resolve_proxy` expands this
sentinel with :func:`pressable_bodies` at build time; a literal ``"*"`` is not a valid regex to hand upstream.
"""

_BASE: Any = None
"""The manager class :func:`coupler_base_class` builds, cached [-]; see that function for why it is built lazily."""


def pressable_bodies(model: Any) -> list[int]:
    """Returns the rows of every world's palm, jaws and free objects in ``model.body_q`` [-].

    **Every world**, because a proxy is a mapping per world and the coupler refuses a source and a destination proxy in
    different ones: this framework builds one Newton world per environment, so a one-environment list would leave every
    other environment's pads unheld. Selected by the **last segment** of the body label, which is the name a task states
    a bind with.

    **The palm and the jaws are the pad's own attachment; every other non-link body is what a pad can press.** A
    particle solver can only contact geometry that is inside it, and a body's shape reaches the destination view only
    with its body: measured on the sheet's own close, an object whose *shape* was owned by the soft entry but whose
    *body* was not arrived as geometry with no transform, and the pad that met it scattered to **153 mm** on the first
    contact step. So a proxy is one list naming both, and "not a link of the robot" is the rule that puts an object in
    it.

    A kinematic body is included on purpose: a soft specimen's support is kinematic (infinite mass), and the particles
    have to meet it as geometry. The coupler's own resolver filters the list to bodies that carry a colliding shape.
    """
    wanted = {HAND_BODY_NAME, *FINGER_BODY_NAMES}
    rows: list[int] = []
    for row, label in enumerate(getattr(model, "body_label", None) or []):
        name = str(label).rsplit("/", 1)[-1]
        if name in wanted or not name.startswith(ROBOT_BODY_PREFIX):
            rows.append(int(row))
    return rows


def vbd_particle_contact_buffer(model: Any, minimum: int = 256) -> int:
    """Returns the per-body particle-contact list a **finalized** model needs [-].

    ``SolverVBD`` allocates one list *per rigid body* of a fixed capacity and drops what does not fit, reporting it
    from inside the kernel ("Per-body particle contact buffer overflowed 2712 > 256"). The capacity a gel or a specimen
    needs is the number of particles a body can touch, and at this tier's resolution that is most of them: a **60 mm**
    cube covers both **40 mm** pads at once, and the smallest press this tier measures — one flat indenter on one
    pinned pad — already reaches **2,928** contacts (``tools/diag_tactile.py``). The press itself is the same to four
    digits at 256 and at 3,920, so what the default drops is not what holds the gel up; an overflowing list is an
    *unstated* behaviour rather than a wrong number here.

    The cap is therefore the model's own particle count: a body only meets the particles of its own world, so any
    larger number is a per-world factor of wasted allocation and any smaller one is a contact that disappears.
    """
    return max(int(minimum), int(getattr(model, "particle_count", 0) or 0))


def vbd_rigid_contact_buffer(model: Any, minimum: int = 256) -> int:
    """Returns the per-body **body-body** contact list a finalized model needs [-].

    The sibling of :func:`vbd_particle_contact_buffer`, and it overflowed for the same reason: ``SolverVBD``'s
    ``rigid_body_contact_buffer_size`` defaults to **64** per body and drops the rest, reporting "Per-body rigid contact
    buffer overflowed 172 > 64" from inside the kernel. The demand is not a shape count — a **hydroelastic** pair writes
    one contact per pressure facet, so one body against the table reaches **172** — which is why the bound here is the
    model's own particle count rather than its shape count: no shape count describes a facet decomposition, and a
    dropped entry is a contact that silently stops carrying load.

    Measured on the cube-in-plate scene once its table took the hydroelastic model: 172 per body, against a default of
    64, from a run whose plate then read 4.000 mm for 300 steps anyway — which is exactly why the overflow has to be
    sized out rather than inferred from the outcome.
    """
    return max(int(minimum), int(getattr(model, "particle_count", 0) or 0))


def rigid_entry_solver_cfg(solver_cfg: Any) -> Any:
    """Returns the rigid sub-solver config a coupled block carries, for the fields stated on it [-].

    ``nconmax`` and the contact-buffer budget are properties of the MJWarp block, and a coupled config holds it one
    level down in ``entries``. A legacy config states it directly as ``rigid_solver_cfg``, and a plain MJWarp block is
    the block itself; both fall back to the value they are given so callers do not branch on the coupling.
    """
    for entry in getattr(solver_cfg, "entries", ()) or ():
        nested = getattr(entry, "solver_cfg", None)
        if nested is not None and hasattr(nested, "nconmax"):
            return nested
    return getattr(solver_cfg, "rigid_solver_cfg", solver_cfg)


def coupler_base_class() -> Any:
    """Returns the manager class SenseTwin's pad and audio managers subclass, built once [-].

    ``isaaclab_contrib``'s coupler is the contract, and this class adds only what the framework's sensors and its
    per-substep hooks need:

    * :meth:`_build_solver` sizes every VBD entry's particle-contact list from the finalized model, bypasses the
      base's refusal of a run that reports contacts, and publishes the coupled solver in the canonical ``_solver``
      slot — which is where ``step``, ``reset`` and ``prepare_contacts`` expect it.
    * :meth:`_update_sensors` reports contact forces through the **rigid entry's** solver, because the coupled
      solver's ``update_contacts`` raises. It swaps the slot for the length of one sensor update, so the base's own
      frame/IMU/contact loops stay the single implementation of "what a sensor update is".
    * :meth:`_step_solver` is the per-substep seam: a subclass writes the state it needs to write *before* the coupler
      distributes it, and reads what it needs to read after the solve.
    * :meth:`_build_entry` records the solver each entry's factory builds, which is how the rigid half is found
      without importing ``SolverMuJoCo`` here.
    * :meth:`_resolve_proxy` expands :data:`PRESSABLE_BODIES` against the model.

    Built here rather than declared at module scope because it subclasses an upstream class, and this module is
    imported by every ``SensorCfg`` construction (through the kind registry): a class is cheap and the import behind it
    is not, so a config that declares no pad and no specimen must not pay for a solver.
    """
    global _BASE
    if _BASE is None:
        base = resolve_symbol("NewtonCouplerManager")[0]

        class NewtonCouplerBase(_CouplerSeams, base):  # type: ignore[misc, valid-type]
            """The coupler manager, with the contact slot and the per-substep hooks upstream leaves to its caller."""

        NewtonCouplerBase.__module__ = __name__
        _BASE = NewtonCouplerBase
        globals()["NewtonCouplerBase"] = _BASE
    return _BASE


class _CouplerSeams:
    """The mixin that carries each seam, kept separate from the lazily built upstream subclass.

    The methods are stated on a plain class so they can be read without importing the stack; the class returned by
    :func:`coupler_base_class` puts this one before the upstream manager in its MRO, so every ``super()`` below reaches
    upstream's implementation.
    """

    _entry_solvers: dict[str, Any] = {}
    """Solver instance each entry's factory built, keyed by entry name [-]; reset per build."""

    @classmethod
    def _build_solver(cls, model: Any, solver_cfg: Any) -> None:
        """Sizes the soft entries, builds the coupler, and publishes the rigid half for the sensors.

        The particle-contact capacity is written **before** the build: the entry factories construct their solvers
        inside it, and the capacity is a property of the finalized model, which is in hand only here.
        """
        NewtonManager = resolve_symbol("NewtonManager")[0]
        VBDSolverCfg = resolve_symbol("VBDSolverCfg")[0]
        cls._entry_solvers = {}
        capacity = vbd_particle_contact_buffer(model)
        rigid_capacity = vbd_rigid_contact_buffer(model)
        for entry in getattr(solver_cfg, "entries", ()) or ():
            nested = getattr(entry, "solver_cfg", None)
            if isinstance(nested, VBDSolverCfg):
                nested.rigid_body_particle_contact_buffer_size = capacity
                nested.rigid_body_contact_buffer_size = rigid_capacity

        # The base refuses a run that reports contacts, because its own slots cannot answer one. This subclass
        # replaces that one slot, so the refusal describes a class that is not on this path; the flag is restored
        # because the contact sensors that set it are constructed before this build and read after it.
        reporting = bool(NewtonManager._report_contacts)
        NewtonManager._report_contacts = False
        try:
            super()._build_solver(model, solver_cfg)
        finally:
            NewtonManager._report_contacts = reporting

        if ENTRY_RIGID not in cls._entry_solvers:
            raise RuntimeError(
                "the coupler manager needs a 'rigid' entry; a coupled run without one has no contact-sensor slot"
            )
        NewtonManager._supports_contact_sensors = True

    @classmethod
    def _build_entry(cls, entry: Any) -> Any:
        """Records the solver each entry's factory builds, then hands the factory back unchanged.

        The coupler builds its entries from the config itself, so this is the one place a solver instance is visible
        while it is being constructed. The recorded rigid half is what :meth:`_update_sensors` reports through.
        """
        built = super()._build_entry(entry)
        factory = built.solver
        name = entry.config.name

        def recording_factory(view: Any) -> Any:
            solver = factory(view)
            cls._entry_solvers[name] = solver
            return solver

        return replace(built, solver=recording_factory)

    @classmethod
    def _update_sensors(cls, contacts: Any) -> None:
        """Reports contact forces through the rigid entry's solver, not the coupled one.

        ``NewtonManager._update_sensors`` calls ``cls._solver.update_contacts(...)``, and the coupled solver inherits
        ``SolverBase.update_contacts`` — which raises. The rigid entry's solver is the one that *does* implement it, so
        the canonical slot is swapped for the length of one sensor update and restored afterwards. ``step`` and
        ``reset`` never look at the slot from here, so the swap cannot reach the solve.
        """
        NewtonManager = resolve_symbol("NewtonManager")[0]
        rigid = cls._entry_solvers.get(ENTRY_RIGID)
        if rigid is None:
            return super()._update_sensors(contacts)
        coupled = NewtonManager._solver
        NewtonManager._solver = rigid
        try:
            super()._update_sensors(contacts)
        finally:
            NewtonManager._solver = coupled

    @classmethod
    def _step_solver(
        cls, state_in: Any, state_out: Any, control: Any, contacts: Any, substep_dt: float
    ) -> None:
        """Runs one coupled sub-step between the feature's before/after hooks."""
        cls._before_coupled_step(state_in, substep_dt)
        super()._step_solver(state_in, state_out, control, contacts, substep_dt)
        cls._after_coupled_step(state_in, state_out, substep_dt)

    @classmethod
    def _before_coupled_step(cls, state_in: Any, substep_dt: float) -> None:
        """Writes the state this sub-step's solve must read; no-op for a run with no such feature."""

    @classmethod
    def _after_coupled_step(cls, state_in: Any, state_out: Any, substep_dt: float) -> None:
        """Reads what the solve produced; no-op for a run with no such feature."""

    @classmethod
    def _resolve_proxy(cls, model: Any, proxy_cfg: Any) -> Any:
        """Expands :data:`PRESSABLE_BODIES` against the finalized model, then resolves as upstream does."""
        if list(getattr(proxy_cfg, "bodies", ())) == [PRESSABLE_BODIES]:
            proxy_cfg.bodies = pressable_bodies(model)
        return super()._resolve_proxy(model, proxy_cfg)

    @classmethod
    def _solver_specific_clear(cls) -> None:
        """Drops the per-entry solver handles a hard reset would otherwise keep alive."""
        cls._entry_solvers = {}
        super()._solver_specific_clear()
