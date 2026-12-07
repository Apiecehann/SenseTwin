"""The simulator section of the declaration: the seam — Warp, Newton, MuJoCo, USD and the vendored checkouts.

Split out of :mod:`deps.pins`, which concatenates this tuple with the three beside it into the one table
:func:`deps.pins.declared_pins` returns. Every pin here is either exact-pinned by the stack or an editable
install of :data:`~deps.pin_base.VENDOR`, which is why the feature probes carry more weight than the version
numbers do.
"""

from __future__ import annotations

from sensetwin.sim.install.pin_base import ANY, APP_ENV, NVIDIA_INDEX, PATH_ISAAC_SIM, PATH_OVRTX, STACK, VENDOR, Pin, Tier, _f

_STACK_PINS: tuple[Pin, ...] = (
    # ------------------------------------------------------------------------------------------------------------
    # The stack — the seam. Everything here is either exact-pinned by the stack or an editable install of the
    # vendored checkout, which is why the feature probes carry more weight than the version numbers do. The eight
    # `isaaclab*` checkouts are all *roots* and are named one by one: `isaaclab`'s own `all` extra names
    # `isaacsim[all,extscache]==6.2.0.0` - the second rendering path's app, which is named here as its own pin under a
    # path rather than reached through `isaaclab[all]` — so `isaaclab[all]` is exactly the requirement not to write.
    # (The checkout's installer is stricter still: `./isaaclab.sh -i all` reaches Isaac Sim only under its explicit
    # `isaacsim` token.) IsaacLab v3 centralizes third-party requirements in the repository root, so capability
    # requirements are named explicitly instead of assuming subpackage extras that no longer exist.
    # ------------------------------------------------------------------------------------------------------------
    Pin(
        dist="warp-lang",
        imports=("warp",),
        specifier=">=1.17.0",
        source=STACK,
        why=(
            "newton 1.6.1 requires warp-lang>=1.17.0, and that floor is what this table declares. IsaacLab v3 "
            "centralizes warp-lang==1.17.0 in a workspace root that is not installed, so Warp is an explicit root. "
            "No ceiling is added here because Newton itself declares only a floor"
        ),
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
        specifier="==1.6.1",
        source=STACK,
        why=(
            "IsaacLab v3's Newton, for the coupled-solver framework it carries (docs/sim/physics.md). "
            "isaaclab_newton pins newton[sim]==1.2.1, which is the pair it declares and not the pair this framework "
            "runs: the vendored v3 sources already use the 1.6 names (`ModelFlags`, `joint_target_q`), so the 1.5 "
            "renames need no bridge"
        ),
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
            "newton 1.6.1 declares >=0.5.0 under its importers extra, and ModelBuilder.add_usd requires "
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
            "newton[sim]==1.6.1 declares mujoco~=3.12.0. This is the solver's own binding layer, and Newton warns at "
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
            "newton[sim]==1.6.1 declares mujoco-warp~=3.12.0; it is the GPU-resident MuJoCo. The ceiling is Newton's "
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
        specifier=">=26.5,<27.0",
        source=STACK,
        why=(
            "IsaacLab v3 centralizes dependencies in the workspace root and selects usd-exchange there. "
            "SenseTwin retains usd-core as its kitless provider, so the main simulation interpreter does not "
            "install the full usd-exchange bundle. The floor is a crash, not a feature: on the Windows wheel "
            "UsdPhysics.LoadUsdPhysicsFromRange faults inside the process on a rigid body carrying many "
            "collision prims — 4/8, 5/8 and 6/8 parses of a 40-shape body in 25.8, 25.11 and 26.3 against "
            "0/8 in 26.5 and 26.8 and 0/20 in 26.11, one parse per process — and Newton's USD import runs "
            "that call for every source prim while a scene is built"
        ),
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
        dist="isaaclab_ppisp",
        imports=("isaaclab_ppisp",),
        specifier="==0.3.1",
        source=STACK,
        why=(
            "the vendored IsaacLab v3 checkout's editable PPISP source; "
            "it turns the renderer's HDR scene-linear colour into the LDR "
            "image a calibrated RGB camera provides"
        ),
        tier=Tier.STACK,
        editable=f"{VENDOR}/isaaclab_ppisp",
        extra_index=NVIDIA_INDEX,
        features=(
            _f("isaaclab_ppisp", "PpispCfg", "the per-camera ISP parameters"),
            _f(
                "isaaclab_ppisp",
                "PpispPipeline",
                "the post-render HDR-to-LDR stage",
            ),
            _f(
                "isaaclab_ppisp",
                "resolve_and_normalize",
                "USD discovery and config normalization",
            ),
        ),
    ),
    Pin(
        dist="isaaclab_physx",
        imports=("isaaclab_physx",),
        source=ANY,
        why=(
            "an editable install of the vendored checkout, and **not** the physics this framework runs — that is "
            "isaaclab_newton's MJWarp. It is declared because isaaclab_assets 0.3.5 reaches a material config through "
            "it: 'isaaclab.sim.spawners.materials' forwards 'PhysxRigidBodyMaterialCfg' to "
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
                "PhysxRigidBodyMaterialCfg",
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
                "isaaclab_contrib.coupling",
                "CouplerProxyCfg",
                "the named-entry proxy coupling a gel pad or a soft specimen is run through",
            ),
            _f(
                "isaaclab_contrib.coupling",
                "CouplerAdmmCfg",
                "the ADMM coupling a two-way pad run states as 'coupled'",
            ),
            _f(
                "isaaclab_contrib.coupling.coupler",
                "NewtonCouplerManager",
                "the manager those configs derive, and that this framework subclasses for pad and audio hooks",
            ),
            _f(
                "isaaclab_contrib.custom_coupling.newton_manager_cfg",
                "CoupledMJWarpVBDSolverCfg",
                "cloth's legacy hand-rolled coupling, retained only until the cloth task is migrated",
            ),
            _f(
                "isaaclab_contrib.custom_coupling.coupled_mjwarp_vbd_manager",
                "NewtonCoupledMJWarpVBDManager",
                "the manager cloth's legacy path subclasses",
            ),
        ),
    ),
    Pin(
        dist="isaaclab_ov",
        imports=("isaaclab_ov",),
        source=ANY,
        why="an editable install of the vendored checkout; it is the RTX camera backend this framework can render with",
        tier=Tier.STACK,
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
        specifier="==0.6.0.1791947691",
        source=STACK,
        why=(
            "the RTX runtime that backend renders through. SenseTwin pins ovrtx==0.6.0.1791947691 and "
            "ovstage==0.3.0.1791986420 so Blackwell drivers do not enter the 0.5.1 shader-compiler crash. Both "
            "runtime packages are explicit roots here because editable subpackages do not propagate the root "
            "requirements. The installer overrides the vendored isaaclab_ov metadata pin on ovstage. "
            "PyPI serves a *stub* of it whose build downloads the platform wheel from the vendor's index after reading "
            "the driver out of nvidia-smi, which is why the index is stated rather than left to the resolver: measured, "
            "uving it from PyPI alone builds the stub, and the stub reports 'Driver version not found in nvidia-smi "
            "output' on driver 616.92 and fails the whole step"
        ),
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
        specifier="==6.2.0.0",
        source=STACK,
        why=(
            "the app the isaac_rtx renderer draws through, and the whole of the second rendering path. IsaacLab "
            "v3 declares isaacsim[all,extscache]==6.2.0.0 under its `isaacsim` extra, so the exact version is "
            "the stack's. What is declared here is that bundle's *version* and not a package this environment "
            "installs, because installing it beside this stack is not possible: measured with "
            "`uv pip install --dry-run`, the requirement resolves 149 packages and would uninstall 41, replacing "
            "torch 2.14.0+cu132 with a build that sees no CUDA device and dropping required converters. So the app "
            "is a standalone release, located by ISAACSIM_PATH and compared by its own VERSION file"
        ),
        tier=Tier.STACK,
        extras=("all", "extscache"),
        extra_index=NVIDIA_INDEX,
        app=APP_ENV,
        path=PATH_ISAAC_SIM,
    ),
    Pin(
        dist="ovstage",
        imports=("ovstage",),
        specifier="==0.3.0.1791986420",
        source=STACK,
        why=(
            "OVRTX 0.6's scene and renderer data layer. The explicit root and installer override keep the optional "
            "RTX runtime self-contained despite isaaclab_ov 5.1.5's older direct pin on OVStage 0.2.1"
        ),
        tier=Tier.STACK,
        path=PATH_OVRTX,
        extra_index=NVIDIA_INDEX,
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
        dist="isaaclab_visualizers",
        imports=("isaaclab_visualizers",),
        source=ANY,
        why="an editable install of the vendored checkout; each viewer backend is a config it resolves by name",
        tier=Tier.CAPABILITY,
        editable=f"{VENDOR}/isaaclab_visualizers",
        extra_index=NVIDIA_INDEX,
        features=(
            _f("isaaclab_visualizers.newton", "NewtonVisualizerCfg", "the windowed viewer"),
            _f("isaaclab_visualizers.rerun", "RerunVisualizerCfg", "the recorded viewer"),
            _f("isaaclab_visualizers.viser", "ViserVisualizerCfg", "the browser viewer"),
        ),
    ),
)
