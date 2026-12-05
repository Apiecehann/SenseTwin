"""Cloth's legacy coupled manager: the vendored hand-rolled loop, kept for one consumer.

The coupler migration moved every pad and every soft-acoustic specimen onto
``isaaclab_contrib.coupling``. Cloth is explicitly outside that migration, and it builds on the vendored
``custom_coupling`` manager's two private slots — ``cls._soft_solver`` for its reciprocal edge filter, and a
``_step_two_way`` it overrides itself. This module is that loop, stated once and named for what it is: a legacy path with
one consumer, kept until the cloth task is migrated.

Nothing here is new behaviour. The build, the step, the rigid half's contact-buffer hand-off and the pre-step load meter
are the ones the old pad manager shipped; what changed is that they no longer sit on the pad path, where the coupler now
owns them. Deleting this module is the cloth migration's work, not this one's.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from sensetwin.sim.upstream import resolve_symbol
from sensetwin.sim.backends.newton_tendon import create_fixed_tendon_control
from sensetwin.sensors.tactile.backends.newton_audio_kernels import (
    apply_attachment_forces,
    launch_legacy_tool_load,
)
from sensetwin.sensors.tactile.backends.newton_audio_soft import (
    AUDIO_SELF_CONTACT_RADIUS,
)
from sensetwin.sensors.tactile.backends.newton_pad_solver import (
    PAD_SOFT_CONTACT_MARGIN,
)

__all__ = [
    "MANAGER_CLASS_NAME",
    "MANAGER_CLASS_TYPE",
    "audio_manager",
    "configure",
    "legacy_physics",
]

_MANAGER: Any = None
"""The manager class :func:`audio_manager` builds, cached [-]; see that function."""

MANAGER_CLASS_NAME: str = "NewtonClothLegacyManager"
"""The name the manager is published under, and the ``class_type`` cloth's physics block states [-]. """

MANAGER_CLASS_TYPE: str = f"{__name__}:{MANAGER_CLASS_NAME}"
"""``module:attribute`` for that name [-], the form every other solver in this stack states its manager in."""


def audio_manager() -> Any:
    """Returns cloth's legacy manager, built on first use [-].

    It is the vendored ``NewtonCoupledMJWarpVBDManager`` with the two seams the old audio adapter needed: a rigid half
    that reads Newton's contact buffer, and a canonical ``_solver`` slot that can answer a contact sensor. Cloth
    subclasses it and overrides :meth:`_apply_reactions` / :meth:`_apply_attachments` with its own kernels.
    """
    global _MANAGER
    if _MANAGER is None:
        base = resolve_symbol("NewtonCoupledMJWarpVBDManager")[0]

        class NewtonClothLegacyManager(base):  # type: ignore[misc, valid-type]
            """The vendored two-solver loop, with the two slots the old pad manager replaced."""

            audio_binding: Any = None

            @classmethod
            def _build_solver(cls, model: Any, solver_cfg: Any) -> None:
                """Builds both sub-solvers and publishes the slots the loop and the sensors read."""
                if solver_cfg.coupling_mode not in ("one_way", "two_way"):
                    raise ValueError("coupling_mode must be 'one_way' or 'two_way'.")
                if not solver_cfg.soft_solver_cfg.integrate_with_external_rigid_solver:
                    raise ValueError(
                        "The custom coupling manager requires VBD external rigid-body integration."
                    )
                cls._coupling_mode = solver_cfg.coupling_mode
                rigid_cfg = solver_cfg.rigid_solver_cfg
                soft_cfg = solver_cfg.soft_solver_cfg
                cls._rigid_solver = rigid_cfg.class_type._create_solver(
                    model, rigid_cfg
                )
                cls._soft_solver = soft_cfg.class_type._create_solver(model, soft_cfg)
                NewtonManager = resolve_symbol("NewtonManager")[0]
                NewtonManager._solver = cls._rigid_solver
                NewtonManager._use_single_state = False
                NewtonManager._needs_collision_pipeline = True
                NewtonManager._supports_rigid_body_force_input = True
                NewtonManager._supports_contact_sensors = True

            @classmethod
            def _rigid_step(
                cls, state_in: Any, state_out: Any, control: Any, dt: float
            ) -> None:
                """Advances the rigid bodies with the buffer the pipeline just filled."""
                model = cls.get_model()
                saved = model.particle_count
                model.particle_count = 0
                try:
                    cls._rigid_solver.step(
                        state_in, state_out, control, cls._contacts, dt
                    )
                finally:
                    model.particle_count = saved

            @classmethod
            def _step_two_way(
                cls, state_in: Any, state_out: Any, control: Any, dt: float
            ) -> None:
                """One sub-step of cloth's loop: springs, load meter, rigid solve, particle solve."""
                state_in.clear_forces()
                state_out.clear_forces()
                cls._collision_pipeline.collide(state_in, cls._contacts)
                cls._apply_reactions(state_in, state_out, dt)
                binding = cls.audio_binding
                binding.force.zero_()
                cls._apply_attachments(binding, state_in)
                launch_legacy_tool_load(binding, state_in, dt)
                cls._rigid_step(state_in, state_out, control, dt)
                apply_attachment_forces(binding, state_in)
                cls._soft_solver.step(
                    state_in, state_out, control, cls._contacts, dt
                )

            @classmethod
            def _apply_reactions(cls, state: Any, state_prev: Any, dt: float) -> None:
                """Cloth's own contact reaction; overridden by :class:`NewtonClothManager`."""
                raise NotImplementedError(
                    "the legacy coupled manager requires an _apply_reactions override"
                )

            @classmethod
            def _apply_attachments(cls, binding: Any, state: Any) -> None:
                """Cloth's own attachment kernel; overridden by :class:`NewtonClothManager`."""
                raise NotImplementedError(
                    "the legacy coupled manager requires an _apply_attachments override"
                )

            @classmethod
            def create_fixed_tendon_control(cls, articulation: Any) -> Any:
                """Drive tendons through the legacy manager's MJWarp half."""
                return create_fixed_tendon_control(cls, articulation)

        _MANAGER = NewtonClothLegacyManager
        globals()[MANAGER_CLASS_NAME] = _MANAGER
    return _MANAGER


def legacy_physics(physics: Any, *, iterations: int) -> Any:
    """Returns a ``CoupledMJWarpVBDSolverCfg`` block on the legacy manager [-].

    The same fields the old pad path copied, including the pad's soft-contact margin: cloth's contact law was measured
    through that margin and moving it would change the task rather than the plumbing.
    """
    NewtonCfg = resolve_symbol("NewtonCfg")[0]
    CoupledMJWarpVBDSolverCfg = resolve_symbol("CoupledMJWarpVBDSolverCfg")[0]
    VBDSolverCfg = resolve_symbol("VBDSolverCfg")[0]
    collision = physics.collision_cfg
    if collision is not None and hasattr(collision, "soft_contact_margin"):
        collision = replace(collision, soft_contact_margin=PAD_SOFT_CONTACT_MARGIN)
    return NewtonCfg(
        num_substeps=physics.num_substeps,
        debug_mode=physics.debug_mode,
        use_cuda_graph=physics.use_cuda_graph,
        solver_cfg=CoupledMJWarpVBDSolverCfg(
            class_type=MANAGER_CLASS_TYPE,
            rigid_solver_cfg=physics.solver_cfg,
            soft_solver_cfg=VBDSolverCfg(
                iterations=int(iterations),
                integrate_with_external_rigid_solver=True,
                particle_enable_self_contact=False,
            ),
            coupling_mode="two_way",
        ),
        collision_cfg=collision,
        default_shape_cfg=physics.default_shape_cfg,
    )


def configure(
    physics: Any,
    *,
    iterations: int = 12,
    self_contact_radius: float = AUDIO_SELF_CONTACT_RADIUS,
) -> Any:
    """Returns a task's physics block on the legacy loop, with self-contact stated on its soft half [-].

    Cloth's signature, kept as it was: the cloth module calls this and then layers its own solver config on top.
    """
    audio_manager()
    value = legacy_physics(physics, iterations=iterations)
    value.solver_cfg.soft_solver_cfg.particle_enable_self_contact = True
    value.solver_cfg.soft_solver_cfg.particle_self_contact_radius = self_contact_radius
    value.solver_cfg.soft_solver_cfg.particle_self_contact_margin = self_contact_radius
    return value
