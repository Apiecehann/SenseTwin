"""The single seam between the framework and the third-party stack.

Per the Module 01 design, exactly one module is allowed to import ``isaaclab*`` / ``newton`` / ``warp`` / ``omni`` /
``pxr``. That module is ``deps``; until Module 01 is implemented, this file is its stand-in for the Tasks module.

``curobo`` is held to the same rule for the same reason, even though the rule was written before it was vendored:
it is the planner (Module 04's H3), and a second third-party stack reachable from anywhere would make the seam
decorative. Note that cuRobo is importable but was, until the ``cu13`` recipe below, **not runnable** — see
``tools/diag_curobo_ik.py``.

It is deliberately a **lazy symbol table**: nothing is imported at module import time, so ``import tasks`` stays
cheap and stays importable on a machine with no simulator. Every symbol is resolved on first attribute access, and
the resolution is cached.

Resolving a symbol is also where the stack's own renames are repaired: the declared Newton is newer than the one the
vendored checkout was built against, so a name the checkout imports may no longer exist until :mod:`deps._compat` puts
it back — and that has to happen before the first ``isaaclab*`` import, which is exactly here.

Where the warp-first and stable packages disagree about where a name lives (the warp envs reuse the stable config
classes, but the manager term configs are duplicated), several candidate modules are listed and the first that
provides the symbol wins. :func:`resolve_upstream` reports what actually resolved, which is what a verifier should
assert against.
"""

from __future__ import annotations

import importlib
from typing import Any, NamedTuple

import sensetwin.sim.isaaclab_compat as _isaaclab_compat
import sensetwin.sim.stack_compat as _compat

__all__ = [
    "UpstreamSymbol",
    "available_symbols",
    "register_warp_roots",
    "resolve_symbol",
    "resolve_upstream",
]

WARP_ENVS = "isaaclab_experimental.envs"
STABLE_MANAGERS = "isaaclab.managers"
WARP_MANAGERS = "isaaclab_experimental.managers"


class UpstreamSymbol(NamedTuple):
    """A symbol to import, with the modules that may provide it, in priority order."""

    candidates: tuple[str, ...]
    """Candidate modules, most specific first."""


#: Symbol name -> candidate modules. The first module that defines the symbol wins.
_SYMBOLS: dict[str, UpstreamSymbol] = {
    # ---- config mechanism ---------------------------------------------------------------------------------
    "configclass": UpstreamSymbol(("isaaclab.utils.configclass",)),
    "class_to_dict": UpstreamSymbol(("isaaclab.utils.dict",)),
    # ---- warp-first environments --------------------------------------------------------------------------
    "ManagerBasedEnvWarp": UpstreamSymbol((WARP_ENVS,)),
    "ManagerBasedRLEnvWarp": UpstreamSymbol((WARP_ENVS,)),
    "DirectRLEnvWarp": UpstreamSymbol((WARP_ENVS,)),
    "ManagerBasedEnvCfg": UpstreamSymbol(("isaaclab.envs",)),
    "ManagerBasedRLEnvCfg": UpstreamSymbol(("isaaclab.envs",)),
    "DirectRLEnvCfg": UpstreamSymbol(("isaaclab.envs",)),
    # ---- manager term configs (warp-first preferred, stable fallback) --------------------------------------
    "ObservationTermCfg": UpstreamSymbol((WARP_MANAGERS, STABLE_MANAGERS)),
    "ObservationGroupCfg": UpstreamSymbol((WARP_MANAGERS, STABLE_MANAGERS)),
    "RewardTermCfg": UpstreamSymbol((WARP_MANAGERS, STABLE_MANAGERS)),
    "TerminationTermCfg": UpstreamSymbol((WARP_MANAGERS, STABLE_MANAGERS)),
    "EventTermCfg": UpstreamSymbol((WARP_MANAGERS, STABLE_MANAGERS)),
    "CurriculumTermCfg": UpstreamSymbol((WARP_MANAGERS, STABLE_MANAGERS)),
    "ActionTermCfg": UpstreamSymbol((WARP_MANAGERS, STABLE_MANAGERS)),
    "JointPositionActionCfg": UpstreamSymbol(
        ("isaaclab_experimental.envs.mdp.actions.actions_cfg", "isaaclab_experimental.envs.mdp.actions")
    ),
    "SceneEntityCfg": UpstreamSymbol((WARP_MANAGERS, STABLE_MANAGERS)),
    "ActionTerm": UpstreamSymbol(
        (
            "isaaclab_experimental.managers.action_manager",
            "isaaclab_experimental.managers",
            "isaaclab.managers",
        )
    ),
    "zero_masked_2d": UpstreamSymbol(("isaaclab_experimental.utils.warp", "isaaclab_experimental.utils.warp.utils")),
    "resolve_1d_mask": UpstreamSymbol(("isaaclab_experimental.utils.warp", "isaaclab_experimental.utils.warp.utils")),
    # ---- capturability (a manager stage that cannot be CUDA-graph captured) -------------------------------
    "warp_capturable": UpstreamSymbol(("isaaclab_experimental.utils.warp", "isaaclab_experimental.utils.warp.utils")),
    "is_warp_capturable": UpstreamSymbol(
        ("isaaclab_experimental.utils.warp", "isaaclab_experimental.utils.warp.utils")
    ),
    # ---- io descriptors (the declared observation dimension mechanism) -------------------------------------
    "generic_io_descriptor_warp": UpstreamSymbol(
        (
            "isaaclab_experimental.envs.utils.io_descriptors",
            "isaaclab_experimental.envs.utils",
            "isaaclab_experimental.envs",
        )
    ),
    # ---- scene + assets -----------------------------------------------------------------------------------
    "InteractiveSceneCfg": UpstreamSymbol(("isaaclab.scene",)),
    "ArticulationCfg": UpstreamSymbol(("isaaclab.assets",)),
    "ImplicitActuatorCfg": UpstreamSymbol(("isaaclab.actuators",)),
    "RigidObjectCfg": UpstreamSymbol(("isaaclab.assets",)),
    "RigidObjectCollectionCfg": UpstreamSymbol(("isaaclab.assets",)),
    "AssetBaseCfg": UpstreamSymbol(("isaaclab.assets",)),
    "Articulation": UpstreamSymbol(("isaaclab.assets",)),
    "RigidObjectCollection": UpstreamSymbol(("isaaclab.assets",)),
    "RigidBodyPropertiesCfg": UpstreamSymbol(("isaaclab.sim", "isaaclab.sim.schemas")),
    "MujocoRigidBodyPropertiesCfg": UpstreamSymbol(
        ("isaaclab_newton.sim.schemas", "isaaclab_newton.sim.schemas.schemas_cfg", "isaaclab.sim")
    ),
    "RigidBodyMaterialCfg": UpstreamSymbol(("isaaclab.sim", "isaaclab.sim.schemas")),
    "MassPropertiesCfg": UpstreamSymbol(("isaaclab.sim", "isaaclab.sim.schemas")),
    "CollisionPropertiesCfg": UpstreamSymbol(("isaaclab.sim", "isaaclab.sim.schemas")),
    "UsdFileCfg": UpstreamSymbol(("isaaclab.sim", "isaaclab.sim.spawners")),
    "PreviewSurfaceCfg": UpstreamSymbol(("isaaclab.sim", "isaaclab.sim.spawners")) ,
    "CuboidCfg": UpstreamSymbol(("isaaclab.sim", "isaaclab.sim.spawners")),
    "CylinderCfg": UpstreamSymbol(("isaaclab.sim", "isaaclab.sim.spawners")),
    "SphereCfg": UpstreamSymbol(("isaaclab.sim", "isaaclab.sim.spawners")),
    "DomeLightCfg": UpstreamSymbol(("isaaclab.sim", "isaaclab.sim.spawners")),
    # The two light spawners a rig's prims are built from. ``DistantLightCfg`` is the base of both because a spot is the
    # same statement — a direction, and where it stands — with a cone added, and ``LightCfg``'s own ``inputs:`` writer
    # camel-cases a field name, which cannot express ``inputs:shaping:cone:angle``; so the spot's prim is authored by
    # this framework's spawner instead (``hardware.sensors.stage_appearance``).
    "LightCfg": UpstreamSymbol(("isaaclab.sim", "isaaclab.sim.spawners")),
    "DistantLightCfg": UpstreamSymbol(("isaaclab.sim", "isaaclab.sim.spawners")),
    "FRANKA_PANDA_CFG": UpstreamSymbol(("isaaclab_assets.robots.franka", "isaaclab_assets")),
    "FRANKA_PANDA_HIGH_PD_CFG": UpstreamSymbol(("isaaclab_assets.robots.franka", "isaaclab_assets")),
    # ---- simulation + Newton physics ----------------------------------------------------------------------
    # The physics event bus. ``MODEL_INIT`` is dispatched by ``NewtonManager.start_simulation`` *after* the builder is
    # populated and *before* ``builder.finalize()``, which makes it the one seam from a task config to a built-but-not-
    # yet-finalized ``ModelBuilder``. That matters because per-shape Newton settings which have no USD schema (the
    # hydroelastic flag and its SDF parameters) can only be set on the builder, and ``finalize`` is what turns them
    # into the model: setting them on the finalized model would be too late for the SDF to be generated.
    "PhysicsEvent": UpstreamSymbol(("isaaclab.physics",)),
    "PhysicsManager": UpstreamSymbol(("isaaclab.physics",)),
    "SimulationCfg": UpstreamSymbol(("isaaclab.sim",)),
    "NewtonCfg": UpstreamSymbol(("isaaclab_newton.physics",)),
    "MJWarpSolverCfg": UpstreamSymbol(("isaaclab_newton.physics",)),
    "NewtonCollisionPipelineCfg": UpstreamSymbol(("isaaclab_newton.physics",)),
    "HydroelasticSDFCfg": UpstreamSymbol(("isaaclab_newton.physics",)),
    "NewtonShapeCfg": UpstreamSymbol(("isaaclab_newton.physics",)),
    # The two halves of the solver a run with a gel pad names. A pad is a volumetric soft body, which no rigid solver
    # integrates, and ``isaaclab_contrib``'s coupled manager is the one in this stack that runs a rigid solver and VBD
    # against one model: ``CoupledMJWarpVBDSolverCfg.class_type`` is what ``NewtonCfg.__post_init__`` derives the
    # manager from, so a task config names this class and nothing else changes. ``VBDSolverCfg`` is its soft half, and
    # is reached separately because its iteration count is the knob that decides what a pad costs
    # (``deps/newton_pad.py``).
    "CoupledMJWarpVBDSolverCfg": UpstreamSymbol(
        (
            "isaaclab_contrib.custom_coupling.newton_manager_cfg",
            "isaaclab_contrib.custom_coupling",
        )
    ),
    "VBDSolverCfg": UpstreamSymbol(
        (
            "isaaclab_contrib.custom_coupling.newton_manager_cfg",
            "isaaclab_contrib.custom_coupling",
        )
    ),
    # The manager that class names. Reached separately because it has to be **subclassed**: its ``_rigid_step`` hands
    # the rigid sub-solver no contact buffer, which is a contract only a sub-solver that generates its own contacts
    # satisfies, and this framework's MJWarp block is measured with Newton's own pipeline instead
    # (``deps/newton_pad.py``).
    "NewtonCoupledMJWarpVBDManager": UpstreamSymbol(
        (
            "isaaclab_contrib.custom_coupling.coupled_mjwarp_vbd_manager",
            "isaaclab_contrib.custom_coupling",
        )
    ),
    # The particle-rigid contact law the coupled law's reaction kernel calls. It has no public export — the vendored
    # ``isaaclab_contrib`` reaches it at this same private path — and this framework launches its own reaction against
    # it, because the declared Newton added a ``shape_margin`` argument the vendored kernel does not pass
    # (``deps/newton_reaction.py``).
    "evaluate_body_particle_contact": UpstreamSymbol(("newton._src.solvers.vbd.rigid_vbd_kernels",)),
    # The per-shape half of the hydroelastic contact model. Its switch is ``ShapeConfig.is_hydroelastic``, a field with
    # no USD schema behind it — ``isaaclab_newton``'s ``NewtonShapeCfg`` declares only ``margin`` and ``gap``, and the
    # USD importer builds every collision shape field-by-field with ``builder.default_shape_cfg`` as the per-field
    # fallback, so a scene-wide default would not reach an imported shape either. Setting the flag therefore needs the
    # builder itself, which is why ``PhysicsEvent`` above is part of this same seam.
    "ShapeFlags": UpstreamSymbol(("newton",)),
    "GeoType": UpstreamSymbol(("newton",)),
    "Mesh": UpstreamSymbol(("newton",)),
    # The two sub-solvers a coupled run is made of. The vendored manager imports both by name (``from newton.solvers
    # import SolverBase, SolverMuJoCo, SolverVBD``) and builds them against a **model view** rather than the model, so
    # ``deps/newton_proxy.py`` constructs them itself and needs the classes rather than the manager's already-built
    # halves. They are the only names this seam reaches that the framework's own modules do not also name.
    "SolverMuJoCo": UpstreamSymbol(("newton.solvers",)),
    "SolverVBD": UpstreamSymbol(("newton.solvers",)),
    # The builder class itself, for its **nested** ``ShapeConfig``: a shape added from ``deps`` states its own flags
    # rather than inheriting a scene-wide default, and the config class is reachable only through the builder that
    # declares it (``newton.ModelBuilder.ShapeConfig``). The sky ball is what needs it; the contact hooks take a builder
    # as an argument and never name the class.
    "ModelBuilder": UpstreamSymbol(("newton",)),
    "ParticleFlags": UpstreamSymbol(("newton",)),
    "Contacts": UpstreamSymbol(("newton",)),
    "SensorContact": UpstreamSymbol(("newton.sensors",)),
    "SolverImplicitMPM": UpstreamSymbol(("newton.solvers",)),
    # Read back rather than assumed: ``CollisionPipeline.hydroelastic_sdf`` is ``None`` unless the model actually
    # produced a hydroelastic pair, which is a silent failure mode worth an assertion in the diagnostics.
    "HydroelasticSDF": UpstreamSymbol(("newton.geometry",)),
    # The manager is the only handle on the *built* model, which is where a physics parameter can be checked to have
    # reached the solver rather than merely the USD. Used by ``tools/diag_friction.py`` and the tests that assert it.
    "NewtonManager": UpstreamSymbol(("isaaclab_newton.physics", "isaaclab_newton.physics.newton_manager")),
    # ---- geometry -----------------------------------------------------------------------------------------
    # **Newton's own ray cast against the model's shapes**, which is what a gel pad's rays meet when its entry
    # states ``cast_at: shapes`` (``docs/04-hardware`` §14.9). It is the public half of the tracer's own query: a
    # ray per pixel, each against its own world's shapes and the shapes shared by every world, answering a
    # distance, a shape index and a normal. The vendored Warp renderer reaches the same BVH through
    # ``newton.sensors.SensorTiledCamera``, which a pad cannot use — that one is bound to a camera count and
    # renders every world for each camera, and a pad is one environment's.
    "intersect_ray": UpstreamSymbol(("newton",)),
    # ---- sensors ------------------------------------------------------------------------------------------
    # The Newton modules come first where both stacks expose the same name: their configs carry a ``class_type``
    # that resolves *within* the Newton package. The stable path's equivalent config points at a PhysX class, and
    # the scene substitutes the backend class only at build time — so a run works either way, while a config-level
    # check of "which sensor will this build" can only be answered by the explicit Newton symbol.
    "ContactSensorCfg": UpstreamSymbol(("isaaclab_newton.sensors", "isaaclab.sensors")),
    "FrameTransformerCfg": UpstreamSymbol(("isaaclab_newton.sensors", "isaaclab.sensors")),
    # What every sensor config has in common, which is how a scene tells a frame a camera may be bolted to from a
    # sensor that *reads* one: a sensor's ``prim_path`` is often a body expression rather than one prim
    # (``{ENV_REGEX_NS}/Robot/panda_.*finger``), and a bind is a path to a prim. ``tasks.kit.scene_entity_names`` is
    # the reader.
    "SensorBaseCfg": UpstreamSymbol(("isaaclab.sensors",)),
    # The base class a sensor *is*. The camera and the contact sensor are upstream classes this framework configures; a
    # gel pad is not — its surface is a soft body's, so no upstream sensor can read it — and this is what the third kind
    # subclasses instead (``hardware/sensors/tactile.py``).
    "SensorBase": UpstreamSymbol(("isaaclab.sensors",)),
    # ---- cameras + the renderer behind them -----------------------------------------------------------------
    # A camera is a sensor and a spawner: ``CameraCfg`` carries the pose, the resolution and the data types, while
    # the lens (``focal_length``, ``horizontal_aperture``, ``clipping_range``) lives on ``CameraCfg.spawn``. Both are
    # USD-only, so both are reachable with no renderer at all.
    "CameraCfg": UpstreamSymbol(("isaaclab.sensors",)),
    "PinholeCameraCfg": UpstreamSymbol(("isaaclab.sim", "isaaclab.sim.spawners")),
    # ``CameraCfg.renderer_cfg`` has a default of its own - the RTX backend - so a camera that does not name a
    # renderer selects a backend this stack does not carry. This is the one it does: Newton's Warp ray tracer, reached
    # through ``hardware.sensors.camera``, which is why ``deps`` has to know about a *renderer* at all.
    "NewtonWarpRendererCfg": UpstreamSymbol(("isaaclab_newton.renderers",)),
    # The second renderer this framework carries, and the same reason for it existing here: it is what a camera names
    # to be drawn by Omniverse RTX instead of by the Warp tracer. Reachable only where the RTX runtime wheel is
    # installed, which is why the feature probe publishes ``renderer.ovrtx`` rather than the name being assumed.
    "OVRTXRendererCfg": UpstreamSymbol(("isaaclab_ov.renderers",)),
    # The third backend, and the only one whose runtime is an **application** rather than a wheel. Isaac Sim's own
    # renderer lives in ``isaaclab_physx`` and draws through a running Kit app: the class is importable anywhere, but
    # everything it does — the settings manager, the RTX Hydra engine, Replicator's annotators — needs that app up, so
    # what makes this symbol *usable* is ``deps.app`` having launched the app rather than this import succeeding
    # (``docs/01-dependencies`` §11).
    "IsaacRtxRendererCfg": UpstreamSymbol(("isaaclab_physx.renderers",)),
    # ---- visualizers --------------------------------------------------------------------------------------
    # ``isaaclab_visualizers`` is a *front-end* package: each backend's cfg is a plain dataclass in its own module and
    # the set of them is resolved by name at boot (``_create_default_visualizer_configs``). All three below are
    # served by this process - one opens a native window, two serve over HTTP - which is what makes watching a run
    # possible with no app to boot. Upstream's fourth, ``kit``, needs an Isaac Sim app and is deliberately absent.
    "NewtonVisualizerCfg": UpstreamSymbol(("isaaclab_visualizers.newton",)),
    "RerunVisualizerCfg": UpstreamSymbol(("isaaclab_visualizers.rerun",)),
    "ViserVisualizerCfg": UpstreamSymbol(("isaaclab_visualizers.viser",)),
    # ---- utilities ----------------------------------------------------------------------------------------
    "resolve_matching_names_values": UpstreamSymbol(("isaaclab.utils.string",)),
    "dump_yaml": UpstreamSymbol(("isaaclab.utils.io",)),
    "ISAAC_NUCLEUS_DIR": UpstreamSymbol(("isaaclab.utils.assets",)),
    "ISAACLAB_NUCLEUS_DIR": UpstreamSymbol(("isaaclab.utils.assets",)),
    # ---- motion planning (cuRobo) ---------------------------------------------------------------------------
    # Only the curated public modules under ``curobo/`` are listed. The implementation lives in ``curobo._src``, but
    # reaching into it would pin this seam to private names that 0.8 renamed wholesale; the public modules are the
    # vendor's own stability promise. ``curobo.types`` re-exports the 0.7 names (``curobo.types.robot.JointState``
    # used to be the path) which is exactly why the reference's planner cannot be ported and this one is written.
    "InverseKinematics": UpstreamSymbol(("curobo.inverse_kinematics",)),
    "InverseKinematicsCfg": UpstreamSymbol(("curobo.inverse_kinematics",)),
    "Kinematics": UpstreamSymbol(("curobo.kinematics",)),
    "KinematicsCfg": UpstreamSymbol(("curobo.kinematics",)),
    "JointState": UpstreamSymbol(("curobo.types",)),
    "Pose": UpstreamSymbol(("curobo.types",)),
    "GoalToolPose": UpstreamSymbol(("curobo.types",)),
    "get_robot_path": UpstreamSymbol(("curobo.content",)),
}

_CACHE: dict[str, Any] = {}
_RESOLVED: dict[str, str] = {}


def available_symbols() -> tuple[str, ...]:
    """Returns the names this seam can provide."""
    return tuple(sorted(_SYMBOLS))


def register_warp_roots(*roots: str) -> tuple[str, ...]:
    """Declares Warp-native package roots to IsaacLab's frontend.

    Registration uses exact prefix equality, so calling this function repeatedly has
    no effect after the first call.

    Args:
        roots: Import prefixes whose symbols are already Warp-native.

    Returns:
        The complete, ordered prefix tuple in effect.
    """
    frontend_module = importlib.import_module(
        "isaaclab_experimental.envs.frontend"
    )
    frontend = frontend_module.WarpFrontend
    current = tuple(frontend.WARP_ROOT_PREFIXES)
    additions = tuple(
        root for root in dict.fromkeys(roots) if root and root not in current
    )
    if additions:
        frontend.WARP_ROOT_PREFIXES = (*current, *additions)
    return tuple(frontend.WARP_ROOT_PREFIXES)


def resolve_symbol(name: str) -> tuple[Any, str]:
    """Imports and returns one symbol.

    Args:
        name: Symbol name, one of :func:`available_symbols`.

    Returns:
        The resolved object and the module it came from.

    Raises:
        KeyError: If the name is not in the table.
        ImportError: If no candidate module provides it.
    """
    if name in _CACHE:
        return _CACHE[name], _RESOLVED[name]
    if name not in _SYMBOLS:
        raise KeyError(f"{name!r} is not a known upstream symbol; known: {available_symbols()}")
    # Before the first ``isaaclab*`` module of the process is imported, and not one moment later: those packages bind
    # the names :mod:`deps._compat` puts back at *their* module scope, so a shim applied afterwards would be too late.
    _compat.apply()
    _isaaclab_compat.apply()
    errors: list[str] = []
    for module_name in _SYMBOLS[name].candidates:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:  # candidate package not installed
            errors.append(f"{module_name}: {exc}")
            continue
        if hasattr(module, name):
            value = getattr(module, name)
            _CACHE[name] = value
            _RESOLVED[name] = module_name
            # A symbol the framework subclasses or wraps gets its window at the moment it is handed out, never by
            # importing it here: :mod:`deps.newton_capture` says why that import has to be the caller's.
            import sensetwin.sim.backends.newton_capture as newton_capture

            newton_capture.patch_symbol(name, value)
            return value, module_name
        errors.append(f"{module_name}: no attribute {name!r}")
    raise ImportError(f"could not resolve upstream symbol {name!r}:\n  " + "\n  ".join(errors))


def resolve_upstream(*names: str) -> dict[str, str]:
    """Reports which module each symbol resolves to, without importing anything not already cached.

    Args:
        *names: Symbols to resolve. Defaults to every symbol in the table.

    Returns:
        Symbol name to ``"<module>.<name>"``.
    """
    report: dict[str, str] = {}
    for name in names or available_symbols():
        try:
            _, module_name = resolve_symbol(name)
        except (ImportError, KeyError) as exc:
            report[name] = f"UNRESOLVED ({exc})"
        else:
            report[name] = f"{module_name}.{name}"
    return report


def warp_mdp() -> Any:
    """Returns the upstream **warp-first** MDP module (``isaaclab_experimental.envs.mdp``).

    Exposed as a function rather than a symbol because it is a module, not an attribute. It provides the terms we
    reuse verbatim (``last_action``, ``joint_pos_rel``, ``time_out``, ...).

    Returns:
        The imported warp MDP module.
    """
    _compat.apply()
    return importlib.import_module("isaaclab_experimental.envs.mdp")


def __getattr__(name: str) -> Any:
    """Resolves a known upstream symbol lazily (PEP 562)."""
    if name in _SYMBOLS:
        return resolve_symbol(name)[0]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
