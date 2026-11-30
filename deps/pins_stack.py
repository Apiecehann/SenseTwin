"""The simulator section of the declaration: the seam — Warp, Newton, MuJoCo, USD and the vendored checkouts.

Split out of :mod:`deps.pins`, which concatenates this tuple with the three beside it into the one table
:func:`deps.pins.declared_pins` returns. Every pin here is either exact-pinned by the stack or an editable
install of :data:`~deps.pin_base.VENDOR`, which is why the feature probes carry more weight than the version
numbers do.
"""

from __future__ import annotations

from deps.pin_base import (
    ANY,
    APP_ENV,
    NVIDIA_INDEX,
    PATH_ISAAC_SIM,
    PATH_OVRTX,
    STACK,
    VENDOR,
    Pin,
    Tier,
    _f,
)

_STACK_PINS: tuple[Pin, ...] = (
    # ------------------------------------------------------------------------------------------------------------
    # The stack — the seam. Everything here is either exact-pinned by the stack or an editable install of the
    # vendored checkout, which is why the feature probes carry more weight than the version numbers do. The six
    # `isaaclab*` checkouts are all *roots* and are named one by one: `isaaclab`'s own `all` extra names
    # `isaacsim[all,extscache]==6.0.1.0` — the second rendering path's app, which is named here as its own pin under a
    # path rather than reached through `isaaclab[all]` — so `isaaclab[all]` is exactly the requirement not to write.
    # (The checkout's installer is stricter still: `./isaaclab.sh -i all` reaches Isaac Sim only under its explicit
    # `isaacsim` token.) Two checkouts then need an extra of their own, because `isaaclab_newton`'s every requirement is
    # behind `all` and the visualizers' viewer backends are behind `all` too.
    # ------------------------------------------------------------------------------------------------------------
    Pin(
        dist="warp-lang",
        imports=("warp",),
        specifier=">=1.17.0",
        source=STACK,
        why=(
            "newton 1.6.0 requires warp-lang>=1.17.0, and that floor is what this table declares. isaaclab pins "
            "warp-lang==1.13.0 exactly, and the two cannot both hold: the Newton this branch moved to is the one "
            "that carries the coupled solver, so the exact pin is knowingly overridden and the closure pass reports "
            "isaaclab against the installed 1.17.0 as a finding. No ceiling, because the package that sets the floor "
            "sets only a floor - an upper bound here would be this framework's own guess"
        ),
        carried="isaaclab",
        tier=Tier.STACK,
        features=(
            _f("warp", "kernel", "every MDP term is a warp kernel"),
            _f("warp", "func", "the shared device functions the terms call"),
            _f("warp", "launch", "the only way a kernel runs"),
            _f("warp", "array", "the device buffers the environment owns"),
            _f("warp", "zeros", "the buffers an action term allocates once"),
            _f("warp", "to_torch", "reading a warp buffer from torch"),
            _f("warp", "from_torch", "the zero-copy bridge for the task's slot arrays"),
            _f("warp", "rand_init", "upstream's configure_seed calls it, so a run is reproducible"),
            _f("warp", "vec3f", "the typed aliases the kernels are written in"),
            _f("warp", "quatf", "a rotation in a kernel signature"),
            _f("warp", "transformf", "a pose in a kernel signature"),
            _f("warp", "spatial_vectorf", "a twist in a kernel signature"),
            _f("warp", "spatial_top", "the linear half of a twist"),
            _f("warp", "transform_get_rotation", "reading a pose's rotation"),
            _f("warp", "quat_rotate_inv", "a point in a body frame"),
        ),
    ),
    Pin(
        dist="newton",
        imports=("newton",),
        specifier="==1.6.0",
        source=STACK,
        why=(
            "the Newton this branch moved to, for the coupled-solver framework it carries (docs/04-hardware §14.7). "
            "isaaclab_newton pins newton[sim]==1.2.1, which is the pair it was built against and not the pair this "
            "framework runs: the 1.5 rename of SolverNotifyFlags to ModelFlags is bridged in deps/_compat.py, and "
            "docs/01-dependencies §9 states the rest"
        ),
        carried="isaaclab_newton",
        carried_extra="all",
        tier=Tier.STACK,
        extras=("sim",),
        features=(
            _f("newton", "ModelBuilder", "the builder the MODEL_INIT hooks write per-shape settings to"),
            _f("newton", "ShapeFlags", "the hydroelastic flag has no USD schema, so it is set here"),
            _f("newton", "GeoType", "a shape's geometry kind, of a collision shape or of the sky ball"),
            _f("newton", "Mesh", "the mesh class a hull and the sky ball are built into"),
            _f("newton.geometry", "HydroelasticSDF", "read back to prove a hydroelastic pair was really produced"),
            _f("newton", "intersect_ray", "the model's own shapes, cast as the surface a pad's rays can meet"),
        ),
    ),
    Pin(
        dist="newton-usd-schemas",
        imports=("newton_usd_schemas",),
        specifier=">=0.5.0",
        source=STACK,
        why=(
            "newton 1.6.0 declares >=0.5.0 under its importers extra, and ModelBuilder.add_usd requires "
            "this schema plugin even for the ordinary robot scene. It is a direct simulation root: "
            "IsaacLab requests only newton[sim], and the converter worker cannot supply this interpreter's plugin"
        ),
        tier=Tier.STACK,
    ),
    Pin(
        dist="mujoco",
        imports=("mujoco",),
        specifier="~=3.12.0",
        source=STACK,
        why=(
            "newton[sim]==1.6.0 declares mujoco~=3.12.0. This is the solver's own binding layer, and Newton warns at "
            "every solve when it is newer, so it is declared and checked but never repaired automatically. Nothing here "
            "imports it directly: the MJWarp solver reaches it through mujoco-warp. Model converter requirements "
            "are resolved in their separate worker environment"
        ),
        carried="newton",
        carried_extra="sim",
        tier=Tier.STACK,
        features=(
            _f("mujoco", "MjModel", "the model MJWarp solves"),
            _f("mujoco", "MjData", "its state"),
        ),
        auto=False,
    ),
    Pin(
        dist="mujoco-warp",
        imports=("mujoco_warp",),
        specifier="~=3.12.0",
        source=STACK,
        why=(
            "newton[sim]==1.6.0 declares mujoco-warp~=3.12.0; it is the GPU-resident MuJoCo. The ceiling is Newton's "
            "own, and mujoco-warp 3.12.0 in turn requires mujoco>=3.11.0 and warp-lang>=1.15"
        ),
        carried="newton",
        carried_extra="sim",
        tier=Tier.STACK,
        features=(_f("mujoco_warp", "put_model", "the device-side model the solver is handed"),),
    ),
    Pin(
        dist="usd-core",
        imports=("pxr",),
        specifier=">=25.11,<26.0",
        source=STACK,
        why="isaaclab declares usd-core>=25.11,<26.0 for the solver-only tier; every scene is USD before it is a model",
        carried="isaaclab",
        tier=Tier.STACK,
        features=(
            _f("pxr.Usd", "Stage", "the stage a scene is built on"),
            _f("pxr.UsdGeom", "Cylinder", "the procedural plate"),
            _f("pxr.UsdGeom", "Primvar", "the display colour the ray tracer reads"),
            _f("pxr.UsdPhysics", "RigidBodyAPI", "the physics schema the assets are read through"),
            _f("pxr.Sdf", "Path", "prim paths"),
            _f("pxr.Gf", "Vec3d", "the math types the spawners take"),
            _f("pxr.UsdUtils", "ComputeAllDependencies", "the asset closure a fetch resolves"),
        ),
    ),
    Pin(
        dist="isaaclab",
        imports=("isaaclab",),
        source=ANY,
        why=(
            "an editable install of the vendored checkout, so the version it reports is that checkout's own. A floor "
            "here would be a floor on a wheel nobody installs; the feature probes are the contract instead"
        ),
        tier=Tier.STACK,
        editable=f"{VENDOR}/isaaclab",
        extra_index=NVIDIA_INDEX,
        features=(
            _f("isaaclab.utils", "configclass", "every schema in the framework is one"),
            _f("isaaclab.utils.assets", "ISAAC_NUCLEUS_DIR", "a remote asset root the scene can name"),
            _f("isaaclab.assets", "ArticulationCfg", "the robot's config"),
            _f("isaaclab.assets", "RigidObjectCfg", "the manipulated object's config"),
            _f("isaaclab.sim", "SimulationCfg", "the physics block a task declares"),
            _f("isaaclab.sim.spawners.shapes", "spawn_cuboid", "the stock spawner the painted cuboid wraps"),
            _f("isaaclab.sim.spawners.shapes", "spawn_cylinder", "the stock spawner the painted plate wraps"),
            _f("isaaclab.physics", "PhysicsEvent", "MODEL_INIT, the one seam onto a built model"),
            _f("isaaclab.sensors", "SensorBase", "the base class a gel pad's own sensor is"),
        ),
    ),
    Pin(
        dist="isaaclab_newton",
        imports=("isaaclab_newton",),
        source=ANY,
        why="an editable install of the vendored checkout; it is the Newton physics backend and the ray tracer",
        tier=Tier.STACK,
        extras=("all",),
        editable=f"{VENDOR}/isaaclab_newton",
        extra_index=NVIDIA_INDEX,
        features=(
            _f("isaaclab_newton.physics", "NewtonCfg", "the physics a task names"),
            _f("isaaclab_newton.physics", "NewtonManager", "the handle on the built model"),
            _f("isaaclab_newton.physics", "MJWarpSolverCfg", "the solver, declared as data"),
            _f("isaaclab_newton.physics", "HydroelasticSDFCfg", "the contact model's SDF parameters"),
            _f("isaaclab_newton.physics", "NewtonShapeCfg", "the per-shape Newton settings"),
            _f("isaaclab_newton.renderers", "NewtonWarpRendererCfg", "the renderer this framework draws with"),
            _f("isaaclab_newton.sensors", "ContactSensorCfg", "the only signal that separates a grasp from a miss"),
        ),
    ),
    Pin(
        dist="isaaclab_physx",
        imports=("isaaclab_physx",),
        source=ANY,
        why=(
            "an editable install of the vendored checkout, and **not** the physics this framework runs — that is "
            "isaaclab_newton's MJWarp. It is declared because isaaclab_assets 0.3.5 reaches a material config through "
            "it: 'isaaclab.sim.spawners.materials' forwards 'RigidBodyMaterialCfg' to "
            "'isaaclab_physx.sim.spawners.materials' and raises when the extension is absent, which is what "
            "hardware.robots.franka hits on the way to the robot's own configuration. Measured: an environment built "
            "from this table without it cannot 'import hardware' at all, and cannot run 'python tools/deps.py' either, "
            "because the tool's report imports the framework"
        ),
        tier=Tier.STACK,
        editable=f"{VENDOR}/isaaclab_physx",
        extra_index=NVIDIA_INDEX,
        features=(
            _f(
                "isaaclab_physx.sim.spawners.materials",
                "RigidBodyMaterialCfg",
                "the material config isaaclab_assets builds for the robot's bodies",
            ),
        ),
    ),
    Pin(
        dist="isaaclab_contrib",
        imports=("isaaclab_contrib",),
        source=ANY,
        why=(
            "an editable install of the vendored checkout, declared for the same reason as isaaclab_physx one layer "
            "deeper: the vendored 'isaaclab' package imports it from its own scene module — "
            "'isaaclab/scene/interactive_scene.py' does 'from isaaclab_contrib.sensors.tacsl_sensor import "
            "VisuoTactileSensorCfg' at module level — so everything that reaches a scene needs it. Measured: the "
            "declared feature 'isaaclab_experimental.envs.manager_based_env_warp' fails with 'No module named "
            "isaaclab_contrib' without it, and imports once the checkout is installed"
        ),
        tier=Tier.STACK,
        editable=f"{VENDOR}/isaaclab_contrib",
        extra_index=NVIDIA_INDEX,
        features=(
            _f(
                "isaaclab_contrib.sensors.tacsl_sensor",
                "VisuoTactileSensorCfg",
                "the tactile sensor config the vendored scene imports whether or not a camera is used",
            ),
            _f(
                "isaaclab_contrib.deformable.newton_manager_cfg",
                "CoupledMJWarpVBDSolverCfg",
                "the only solver in this stack that integrates a gel pad beside a rigid body",
            ),
            _f(
                "isaaclab_contrib.deformable.newton_manager_cfg",
                "VBDSolverCfg",
                "the soft half of that pair, whose iteration count is what a pad costs",
            ),
            _f(
                "isaaclab_contrib.deformable.coupled_mjwarp_vbd_manager",
                "NewtonCoupledMJWarpVBDManager",
                "the manager a pad's task subclasses, to hand its rigid solver Newton's own contacts",
            ),
        ),
    ),
    Pin(
        dist="isaaclab_ov",
        imports=("isaaclab_ov",),
        source=ANY,
        why="an editable install of the vendored checkout; it is the RTX camera backend this framework can render with",
        tier=Tier.STACK,
        extras=("ovrtx",),
        extra_index=NVIDIA_INDEX,
        editable=f"{VENDOR}/isaaclab_ov",
        path=PATH_OVRTX,
        features=(
            _f("isaaclab_ov.renderers", "OVRTXRendererCfg", "the RTX backend a camera can be rendered by"),
        ),
    ),
    Pin(
        dist="ovrtx",
        imports=("ovrtx",),
        specifier=">=0.3.0,<0.4.0",
        source=STACK,
        why=(
            "the RTX runtime that backend renders through. Both ends of the range are the stack's own: isaaclab_ov "
            "declares ovrtx>=0.3.0,<0.4.0 in its 'ov[ovrtx]' extra, and 0.5.0 moves the renderer-owned scene APIs to "
            "ovstage, whose ordinal-keyed step() isaaclab_ov does not call and this environment does not carry — "
            "which renders every frame one flat colour and raises nothing (docs/04-hardware §10.2). "
            "PyPI serves a *stub* of it whose build downloads the platform wheel from the vendor's index after reading "
            "the driver out of nvidia-smi, which is why the index is stated rather than left to the resolver: measured, "
            "uving it from PyPI alone builds the stub, and the stub reports 'Driver version not found in nvidia-smi "
            "output' on driver 616.92 and fails the whole step"
        ),
        carried="isaaclab_ov",
        carried_extra="ovrtx",
        tier=Tier.STACK,
        path=PATH_OVRTX,
        extra_index=NVIDIA_INDEX,
        features=(
            _f("ovrtx", "Renderer", "the RTX renderer a camera's frames are stepped through"),
            _f("ovrtx", "RendererConfig", "its log and transform settings, which the backend configures"),
            _f("ovrtx", "Device", "the device a rendered output is mapped to and read from"),
        ),
    ),
    Pin(
        dist="isaacsim",
        specifier="==6.0.1.0",
        source=STACK,
        why=(
            "the app the isaac_rtx renderer draws through, and the whole of the second rendering path. isaaclab "
            "declares it twice - under its `all` and its `isaacsim` extras, both as isaacsim[all,extscache]==6.0.1.0, "
            "which is what the installed 6.1.18's own metadata says - so the exact version is the stack's. What is "
            "declared here is that bundle's *version* and not a package this environment installs, because installing "
            "it beside this stack is not possible: measured with `uv pip install --dry-run`, the requirement resolves "
            "149 packages and would uninstall 41, replacing torch 2.14.0+cu132 with PyPI's default wheel at 2.11.0 - a "
            "build that sees no CUDA device - and dropping numpy, scipy and both model converters below what this "
            "framework calls. So the app is a standalone release, located by ISAACSIM_PATH and compared by its own "
            "VERSION file, and what this framework does with it is start inside it (Pin.app, deps.app)"
        ),
        tier=Tier.STACK,
        extras=("all", "extscache"),
        extra_index=NVIDIA_INDEX,
        app=APP_ENV,
        path=PATH_ISAAC_SIM,
    ),
    Pin(
        dist="isaaclab_experimental",
        imports=("isaaclab_experimental",),
        source=ANY,
        why="an editable install of the vendored checkout; it holds the warp-first environments this framework runs",
        tier=Tier.STACK,
        editable=f"{VENDOR}/isaaclab_experimental",
        extra_index=NVIDIA_INDEX,
        features=(
            _f("isaaclab_experimental.envs", "ManagerBasedEnvWarp", "the warp-first environment"),
            _f("isaaclab_experimental.envs", "ManagerBasedRLEnvWarp", "the one a task actually subclasses"),
            _f("isaaclab_experimental.managers", "ObservationTermCfg", "the observation group mechanism"),
            _f("isaaclab_experimental.managers", "EventTermCfg", "the reset events"),
            _f("isaaclab_experimental.envs.mdp", "last_action", "the terms reused verbatim from upstream"),
            _f("isaaclab_experimental.utils.warp", "zero_masked_2d", "the masked write an action term does"),
        ),
    ),
    Pin(
        dist="isaaclab_assets",
        imports=("isaaclab_assets",),
        source=ANY,
        why="an editable install of the vendored checkout; it carries the Franka definition both families share",
        tier=Tier.STACK,
        editable=f"{VENDOR}/isaaclab_assets",
        extra_index=NVIDIA_INDEX,
        features=(
            _f("isaaclab_assets.robots.franka", "FRANKA_PANDA_CFG", "the robot"),
            _f("isaaclab_assets.robots.franka", "FRANKA_PANDA_HIGH_PD_CFG", "the stiff variant the scripted tier uses"),
        ),
    ),
    Pin(
        dist="isaaclab_tasks",
        imports=("isaaclab_tasks",),
        source=ANY,
        why=(
            "an editable install of the vendored checkout; the launcher's own runtime-compatibility rule comes from "
            "it. **Its preset system is deliberately not declared**, and that is a correction rather than an omission: "
            "'preset' and 'PresetCfg' live in 'isaaclab_tasks/utils/hydra.py', which imports hydra and omegaconf at "
            "module level, and nothing in this repository calls either one — measured, no module here imports "
            "'isaaclab_tasks.utils' at all, and this framework's own 'preset' is InstanceCfg's physics preset. Two "
            "features nothing used were the whole of a 67-distribution gap: a from-scratch build failed its own check "
            "on 'No module named hydra'"
        ),
        tier=Tier.STACK,
        editable=f"{VENDOR}/isaaclab_tasks",
        extra_index=NVIDIA_INDEX,
        features=(
            _f(
                "isaaclab_tasks.utils.sim_launcher",
                "validate_runtime_compatibility",
                "what refuses RTX beside Kit physics, which is why this framework's two renderer paths are alternatives",
            ),
        ),
    ),
    Pin(
        dist="isaaclab_visualizers",
        imports=("isaaclab_visualizers",),
        source=ANY,
        why="an editable install of the vendored checkout; each viewer backend is a config it resolves by name",
        tier=Tier.CAPABILITY,
        extras=("all",),
        editable=f"{VENDOR}/isaaclab_visualizers",
        extra_index=NVIDIA_INDEX,
        features=(
            _f("isaaclab_visualizers.newton", "NewtonVisualizerCfg", "the windowed viewer"),
            _f("isaaclab_visualizers.rerun", "RerunVisualizerCfg", "the recorded viewer"),
            _f("isaaclab_visualizers.viser", "ViserVisualizerCfg", "the browser viewer"),
        ),
    ),
)
