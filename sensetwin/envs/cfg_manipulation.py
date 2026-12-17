"""The manipulation task config: the plant and the scene every family starts from.

:class:`ManipulationTaskCfg` is the family base — the robot's plant, the gripper channel, the contact model, the
scene, the sensors and the measured Newton solver block — and its fields are what a family adds its own objects to.
The vocabulary constants, the action and event blocks it declares and the ``__post_init__`` it runs are in
:mod:`tasks.cfg_manipulation_shared`, which this class mixes in.
"""

from __future__ import annotations

from sensetwin.sim.backends import HydroelasticSDFCfg, MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg, SimulationCfg, configclass
from sensetwin.sim.backends.newton_contact import CONTACT_CONDIM, CONTACT_KE, CONTACT_KD, CONTACT_MU_ROLLING, CONTACT_MU_TORSIONAL, HYDROELASTIC_KH, HYDROELASTIC_MAX_RESOLUTION
from sensetwin.sensors.tactile.contact import CONTACT_KIND, FINGER_BODY_EXPR, HAND_BODY_EXPR
from sensetwin.sensors.kinds import SensorCfg
from sensetwin.envs.appearance import AppearanceCfg, paint_entries, texture_entries
from sensetwin.envs.cfg_manipulation_shared import ActionsCfg, CONTACT_FREQUENCY, CONTACT_SENSOR, CONTROL_HZ, EventCfg, GRIPPER_OPEN_Q, HAND_CONTACT_SENSOR, ManipulationPostInit
from sensetwin.envs.cfg_meta import ManagerTaskCfg, PhysicsRequirementCfg
from sensetwin.envs.cfg_sensors import SensorsCfg
from sensetwin.envs.kit import TABLE_BODY, VASE_BODY, TaskSceneCfg, cube_grasp_width


@configclass
class ManipulationTaskCfg(ManipulationPostInit, ManagerTaskCfg):
    robot: str = "franka_panda"
    scenery: str = ""
    preserve_collision_meshes: tuple[str, ...] = ()
    """The half of a manipulation task config that does not depend on what is being manipulated.

    A task family subclasses this and adds its objects, its MDP groups and its success semantics. What lives here is the
    *plant* and the *scene*: which robot it runs (the physical one, or the stiff scripted one a demonstration uses), how
    the pads and the objects collide, how finely the contact has to be resolved, which cameras it carries, and the
    measured Newton solver block.

    **The solver block's comments are written where its numbers were measured** — largely against the cup family, which
    is the scene they were tuned on. That is deliberate rather than untidy: the settings are the manipulation scene's,
    and the reasoning that produced them is evidence about a *contact* rather than about a cup, so it is kept verbatim
    beside the settings rather than paraphrased away from them.
    """

    # ---- plant ------------------------------------------------------------------------------------------
    robot_high_pd: bool = True
    """Use the stiff Franka — upstream's ``FRANKA_PANDA_HIGH_PD_CFG`` — as **the task's arm**, for every controller.

    On by default, and it is the arm every measurement in this repository was taken on: stiffness **400** N·m/rad and
    damping **80**, against upstream's 80/4. The task ships the stiff arm because its contact chain is what makes a
    demonstration repeatable. Measured on the cube task, the scripted expert solves **8 of 8** layouts on it three runs
    running and **50 of 52** over a 32-environment collection, while the soft arm is a lottery — the same command on
    the same eight seeds solved 5, 0 and 0 of 8 — and a collection on the soft arm produced nothing at all.

    Off, the task runs upstream's own gains, which is worth doing as a *contrast* and not as a task: the arm is then
    5x more compliant, and a scripted plan's waypoints land where contact deflection puts them rather than where the
    plan asked. `tools/diag_robot_plant.py` is where the two are compared.

    It is a **task** field rather than a controller's choice on purpose. A collection and an evaluation have to run the
    same arm or the demonstrations are of a different plant than the policy meets — which is what this used to do, and
    what cost the first hundred evaluations of the cube task every one of their episodes.
    """

    robot_gravity_compensated: bool = False
    """Cancel the arm's own weight **in the plant**, making it weightless (Module 04).

    Off by default: the arm carries its own weight, and the scripted expert models that load itself
    (:mod:`hardware.robots.gravity`), which is what lets a demonstration be a demonstration of the plant a policy is
    evaluated on. On, the arm is the expert's *tuning* arm — it holds its command to 0.000 rad with 0.000 N·m of
    effort — and it is a diagnostic: a policy trained on it meets a plant that sags 0.220 rad (152 mm at the tool)
    under its commands.

    The weight is removed with Newton's per-body ``mjc:gravcomp`` rather than ``disable_gravity``, which the Newton
    path silently drops; see :data:`hardware.robots.franka.FRANKA_SCRIPTED_GRAVCOMP`. Only the robot is compensated:
    the objects keep their weight and still rest on the table.
    """

    robot_settle_at_reset: bool = True
    """Start the arm where its own servo holds it, rather than where the task names it (Module 04).

    A position servo is a spring with no model of the arm's weight, so it rests where its force balances the load
    instead of where it was commanded. Measured on this plant at upstream's Franka gains, that is **0.220 rad** below
    the command — **152 mm** at the tool — and the under-damped servo needs over two seconds to arrive. A reset that
    writes the grasp-ready pose therefore drops the hand 152 mm at the start of *every* episode and rings there, which
    is a disturbance the task never asked for.

    On, each reset writes the plant's own measured hold pose, keeping the reset event's random joint offsets but
    re-basing them onto a pose the servo can hold; the physics is untouched — the same weight, the same gains, the same
    command. Off, the reset writes exactly what the event asks for, which is what a test of that event wants.
    """

    # ---- gripper ----------------------------------------------------------------------------------------
    gripper_closed_q: float = cube_grasp_width()
    gripper_open_q: float = GRIPPER_OPEN_Q
    grasp_width_base: float | None = None
    """The grasp width the task's object alone asks for, before any gel pad narrows it [m, per jaw]; ``None`` unauthored.

    A family whose grasps may carry pads publishes this in its ``__post_init__``, and
    :func:`sensetwin.envs.kit_binding.bind_grasp_width` adds the pads' own standoff to it once the run's sensor sheet is
    **final** — which is not the same moment as ``__post_init__``: a caller that installs its own sheet after building
    the config (every collection run does) is invisible to the family, and the 60 mm cube was commanded to a jaw width
    8 mm past what its pads could reach for exactly that reason. ``None`` means the family derives its own width and
    nothing is re-derived for it.
    """
    grasp_press: float = 0.0
    """How far past the object's outer surface each pad is commanded to stop [m, per side]; ``0`` until derived.

    Resolved in the family's ``__post_init__`` from its own object's press, i.e. it is the same number
    :attr:`gripper_closed_q` is built from and not a second opinion about it. It is published separately because it is
    also *where the object's surface is*: the pads touch the object exactly this far before the closed endpoint, so the
    scripted close uses it to start its slow crawl early enough to be able to stop on a force at all. See
    :data:`~control.scripted.GRIPPER_CRAWL_MARGIN` for the measurement that made that a distance rather than a force.
    """
    grasp_contact_force_max: float | None = None
    """Optional contact-force ceiling [N]; ``None`` uses effort limits.

    An explicit value must be finite and greater than ``grasp_force``.
    """
    grasp_closing_axis: str = "auto"
    """Where the jaws' **closing axis** is aimed: ``"auto"`` (the default), ``"free"`` or ``"object"``.

    The axis the two jaws are separated along, which for a top-down grasp is a *free* spin about the approach unless
    something states it — see :data:`control.scripted.CLOSING_AXIS_SOURCES`. ``"auto"`` is resolved in the family's
    ``__post_init__``: ``"object"`` when the sheet declares **gel pads** and the approach is top-down, ``"free"``
    otherwise. A pad is what makes the difference, and it is the same argument :func:`pad_standoff` makes about the grip
    width one line over: a plate of elastomer meets a flat face *flat*, and a jaw whose closing axis is a few degrees off
    that face's normal meets it on an edge instead — measured on the 60 mm cube, a **4.4 deg** spin error makes the gap
    across the pad's own 40 mm vary by **2.7 mm** against a 2 mm press, so the object is pinched on one corner and
    squeezed out at control step 153. A *rigid* finger is not sensitive to this (an edge contact is still a two-point
    grasp), which is why the field is derived from the pads rather than shipped as a new default for every solid.
    """

    # ---- contact model ----------------------------------------------------------------------------------
    hydroelastic_grasp: bool = True
    """Whether the gripper pads and the objects collide through Newton's **hydroelastic SDF** model.

    The model this task's grasp needs, and the one it was missing. The pads' collider is a convex hull whose inner
    surface is flat over 17.4 x 17.6 mm, and the object is a box, so the pair *should* touch over an area. It does not:
    Newton's narrow phase routes a ``CONVEX_MESH`` against a ``BOX`` to GJK/MPR, which returns **the single deepest
    point** — measured, the pads closed on the cube with a 0.00 mm patch on both faces. A point cannot
    carry a moment, so the object pivots about it no matter what the friction is. Hydroelastic contact replaces that
    with a pressure distribution over the overlapping area, which is what a rubber pad does.

    On, ``deps.newton_contact`` flags the jaws' and the objects' colliders and gives the finger hull an SDF at scene
    build time; the pipeline is configured for it either way (:attr:`sim`), because a pipeline with no hydroelastic
    shape produces no hydroelastic pair and behaves exactly as before. Off, nothing is flagged and the run is the
    point-contact run every earlier measurement was taken on — which is what makes this field an experiment rather than
    a rewrite.
    """

    hydroelastic_kh: float = HYDROELASTIC_KH
    """Hydroelastic contact stiffness [N/m^3]; see :data:`deps.newton_contact.HYDROELASTIC_KH`.

    Set on the model but read by solvers this task does not use. Kept as a field rather than hard-coded so that a
    hardware-tier experiment can vary it without editing the contact module.
    """

    hydroelastic_max_resolution: int = HYDROELASTIC_MAX_RESOLUTION
    """Sparse SDF grid resolution along the longest axis [voxel]. Must be divisible by 8."""

    contact_condim: int = CONTACT_CONDIM
    """Contact dimension given to the objects' colliders [-]; ``3`` is MuJoCo's default and the old behaviour.

    A MuJoCo contact carries a normal force, two sliding forces, and — only at ``condim >= 4`` and ``>= 6`` — a
    **torsional** and two **rolling** moments. Two flat pads pinching an object fix the distance across the closing axis
    and nothing else, so rotation between them is what the friction terms exist for; the task's cube takes that
    freedom, leaning until a face diagonal (84.9 mm) instead of its side (60 mm) faces the pads and pushing the pads
    from 59.9-62.5 mm apart at the close to 67.8-81.1 mm during the carry. Six is the smallest dimension at which the
    whole ``friction`` triple the model already carries is live.

    Applied through ``deps.newton_contact``'s ``MODEL_INIT`` callback to the **family's** object list
    (``CONTACT_DIMENSION_BODIES`` in its asset module) — the objects, because Newton takes the **maximum** of the
    pair's dimensions, which makes the pads unnecessary. Set to 3 to reproduce the pre-change grasp exactly: the two
    coefficients below are then inert, which is what makes this a one-field experiment rather than a rewrite.
    """

    contact_mu_torsional: float = CONTACT_MU_TORSIONAL
    """Torsional friction lever arm [m] written to the objects; see :data:`deps.newton_contact.CONTACT_MU_TORSIONAL`.

    **The free axis' lever, and the field that fixes what a viewer sees as the object twisting in a closed grip.** Live
    for the first time at :attr:`contact_condim` 6 — MuJoCo reads ``friction[1]`` only at ``condim >= 4``, so before
    this field existed the model carried the value and the physics had no use for it. It shipped at Newton's own **5 mm**
    default, inherited rather than measured, while the rolling lever beside it was measured and raised; measured
    afterwards on the paired design it was the 5 mm that let the cube creep **0.95 deg** in the median cycle and up to
    **25.0**, and **40 mm** that holds it to **0.25** and **0.50 / 1.00**, better on 15 of 16 paired layouts. The free
    axis is this lever's alone: the blocked wedge is untouched at every lever tested, and the coefficient costs
    nothing measurable.
    """

    contact_mu_rolling: float = CONTACT_MU_ROLLING
    """Rolling friction lever arm [m] written to the objects; see :data:`deps.newton_contact.CONTACT_MU_ROLLING`.

    A 10 mm lever, which is the measured threshold: the paired design reads **47/48** here against **30/48** at Newton's
    0.1 mm default and **33/48** at 1 mm, on identical layouts. The *dimension* alone reads 26/48 to 30/48, i.e. nothing
    — so this field, not :attr:`contact_condim`, is the one that holds the object, and the dimension is what makes it
    readable by MuJoCo at all.
    """

    gripper_actuator: dict = {}
    """Optional gripper actuator gains and effort limit, keyed by profile name."""

    contact_materials: dict = {}
    """Shape-path material overrides; see docs/envs/README.md."""

    contact_ke: float = CONTACT_KE
    """Contact stiffness written to the objects and the table [N/m]; see :data:`deps.newton_contact.CONTACT_KE`.

    The support under a placed object: the object-table, plate-table and object-object pairs are single point contacts
    whose spring this is (the pad-object pairs are hydroelastic, so the grasp does not read it). Newton's own default is
    2500 N/m, under which the *static* sag of a 0.22 kg object is 0.85 mm and a placed cube sinks millimetres into its
    support before the solver pushes back — see the measurement in ``docs/envs/README.md``. **A family whose objects are
    not all boxes cannot use a point contact for their support at all** — a cylinder's narrow phase against the table
    returns one point that carries no moment, which is why the cube-in-plate family flags the table through
    :attr:`~tasks.cube_plate.assets.HYDROELASTIC_BODIES` and this spring does not reach its objects.
    """

    contact_kd: float = CONTACT_KD
    """Contact damping written to the objects and the table [N s/m]; see :data:`deps.newton_contact.CONTACT_KD`.

    Chosen *with* :attr:`contact_ke` rather than inherited, because the damping ratio is ``kd / (2 sqrt(ke m))``: raising
    the stiffness alone makes every one of these pairs less damped, which is the opposite of what a placement needs.
    """


    # ---- mdp groups -------------------------------------------------------------------------------------
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()

    # ---- placement --------------------------------------------------------------------------------------
    goal_gap: float = 0.10
    """Lateral offset of the goal from the reference object's axis [m].

    A "place it beside" task's goal is ``goal_gap`` to one side; a task whose goal *is* the reference object says
    ``0.0``. Read by the controller's place waypoints and by the goal the policy is handed, so the two cannot
    disagree about where the object is supposed to go.
    """
    place_z_offset: float = 0.0
    """How far above the reference object's **origin** the placed object's origin belongs [m].

    ``0.0`` for a task that sets its object down on the same surface as the reference, which is the reference's own
    height. A task whose goal is a *raised surface* states the difference: setting a 60 mm cube on an 8 mm plate that
    is centred on its own origin is ``4 + 30 = 34 mm``. The controller's place waypoints read it
    (:meth:`control.scripted.PickPlaceScriptedController._target_for`) and the environment writes the same point into
    the goal the policy is handed, so a task that got it wrong would be wrong in both places at once rather than
    quietly inconsistent.

    **This is not the release-versus-grasp separation the cup family measured and removed.** That one moved the
    *release* down to the pads' face while leaving the goal where it was, and it cost the cylinder 4 of 8 placements
    (``tests/tasks/test_move_cup_mode_geometry.py``); this one moves the whole goal — origin, release and retreat
    together — by the height of the surface the reference stands on, so the object's origin still ends up exactly
    ``grasp_z_offset`` below the tool and lands *on* the goal rather than inside it.
    """
    # ---- scene + physics --------------------------------------------------------------------------------
    scene: TaskSceneCfg = TaskSceneCfg(        # One environment, because that is what a *task* config describes. How many run at once is the instance's
        # decision (`sim.config.InstanceCfg.num_envs`, applied over this) and not a task's: the width is a property of
        # the GPU, and two tasks in one run cannot each own it.
        num_envs=1,
        env_spacing=2.5,
        replicate_physics=True,
        clone_in_fabric=False,
    )
    """The scene this task builds: the kit's robot, table, light, sensors and camera fields.

    A family overrides this field with its own scene class, which adds its objects; the *shape* of the environment — one
    environment, 2.5 m apart, replicated physics, no fabric cloning — is the same choice for every task and is why it is
    stated here rather than in each family.
    """

    sensors: SensorsCfg = SensorsCfg(
        entries=(
            SensorCfg(name=CONTACT_SENSOR, kind=CONTACT_KIND.name, bodies=FINGER_BODY_EXPR),
            SensorCfg(name=HAND_CONTACT_SENSOR, kind=CONTACT_KIND.name, bodies=HAND_BODY_EXPR),
        )
    )
    """Every sensor this task declares, and what each one is (`docs/envs/README.md`).

    **The two the shared MDP reads are declared here, and no camera is.** The privileged observation group carries
    ``gripper_contact_forces``, which reads the jaw forces off the scene, so a manipulation task whose block declared no
    ``contact`` entry would be a task that cannot run: the sensor is as much a contract of the shared half as the term
    that reads it, and **a bare task config has to be runnable** — every diagnostic and unit test in this repository
    builds one. The entries are the same :class:`~sensetwin.sensors.kinds.SensorCfg` data a sheet states, and the body
    expressions are the hardware tier's own.

    **A camera is never declared here.** This tier carries no camera, so every camera a run has is an entry in the task
    config file it is handed — the shipped sheets state the measured pair — and a block that declares none is a scene
    read by its controller alone, which is what ``--no-camera`` (§12) reaches from a sheet that does state them.

    **A sheet that states ``entries`` replaces this list**, so it states the sensors it wants *including* the contact
    ones (the shipped sheets do); a sheet that states only the block's other fields — ``renderer``, say — keeps these.
    The cameras among the entries are what a recording draws, in panel order, and the ones whose role is ``observe`` are
    an **observation group** a policy is handed (§3.5). Declaring a camera nobody observes costs nothing; observing one
    costs a float32 row per step and an uncaptured observation stage, which is why it is opt-in.
    """

    appearance: AppearanceCfg = AppearanceCfg(
        paint=paint_entries(TABLE_BODY), texture=texture_entries(VASE_BODY)
    )
    """What the scene *looks like*: the light rig it is lit by, and the paint and maps its bodies wear
    (``docs/envs/README.md``).

    Three statements, all inert until a config file states a range: the rig's ``enabled`` is off (so the renderer keeps
    its own single light and the frames are the ones every measurement here was taken under), and every paint range is
    zero and every map entry is held. What a run turns on is what an episode may vary — a light's position, its facing,
    whether it is on, an object's paint, an object's map — and the draw is a function of the trial's seed, like the
    object layout.

    **The shared half declares the table it builds**, and each family adds its own objects to this field: the keys of
    :attr:`~tasks.appearance.AppearanceCfg.paint` are shape-label substrings, and a config file merges into the keys a
    class body declares rather than adding one. Painted per (shape, environment), against one rig for the whole scene.

    ``texture`` declares the scene's painted object, and it is declared **held** — it asks for the map that object
    already has — because a scene carries that object only when a config puts it there
    (:attr:`tasks.kit.TaskSceneCfg.vase`). A held entry matches nothing and refuses nothing, so the key is here for a
    file to set whether or not the object is in the scene; a *stated* map on a scene with no surface to wear it is
    refused by name, which is the mistake worth catching.
    """
    physics_requirement: PhysicsRequirementCfg = PhysicsRequirementCfg(
        control_hz=CONTROL_HZ,
        contact_hz=CONTACT_FREQUENCY,
        min_contact_samples=6.0,
        max_solver_us=210.0,
    )
    """What this task needs from the simulation it is run in; the instance supplies it and checks it.

    Four numbers, each of which is a measurement rather than a preference, and the check that turns them into a
    constraint is :meth:`sim.config.InstanceCfg.verify`:

    * :attr:`~tasks.cfg.PhysicsRequirementCfg.control_hz` is :data:`CONTROL_HZ`, because the controller is written per
      control step;
    * ``contact_hz`` is :data:`CONTACT_FREQUENCY`, the gripped contact's own frequency;
    * ``min_contact_samples=6.0`` is the **reference example's own margin**: Newton's hydroelastic manipulation example
      runs ``frame_dt = 1/60`` with ``collide_substeps = 2``, i.e. 6.25 physics steps per period of this task's 48 Hz
      contact. Both shipped presets clear it — ``precise`` at 12.5 and ``approximate`` at 6.25 — and the cheaper
      **120 Hz** arm gives 2.5 and is refused. That is the point of writing the number down: the setting that was
      measured marginal can no longer be selected by name;
    * ``max_solver_us=210.0`` is the **top of the solver step's plateau**. It is an upper bound, so it refuses a step
      that is too *coarse*; both shipped presets take 166.7 us and pass, and the deliberately over-fine
      52.1 us arm passes too — the plateau is a floor on quality, not a window, and the reason not to go finer is cost
      and one placed object fewer rather than a requirement.
    """

    decimation: int = 20
    """Physics steps per control step [-]: **written by the instance**, not chosen by hand.

    Kept as a field because the environment's step loop reads it, but the value comes from
    :attr:`sim.config.PhysicsPreset.decimation` — ``round(physics_hz / control_hz)`` — so the control rate is held at
    :data:`CONTROL_HZ` by construction and cannot drift with the resolution. The original reasoning is worth keeping
    even though the number now follows from the preset: four was the point-contact model's decimation and it is not
    obviously the hydroelastic one's, because the number it has to resolve changed. This task's contact is a stiff
    manifold — **9.9 kN/m** median, against the point model's 3.6-4.3 — and at a 120 Hz simulation the per-step trace
    shows what under-sampling looks like: through the lift the two pads alternate in and out of contact step by step
    while the jaw force jumps 26 -> 457 -> 402 -> 903 -> 572 -> 1056 N. That trace is why :data:`CONTACT_FREQUENCY`
    exists, and why :attr:`physics_requirement` refuses anything that samples it fewer than six times per period.
    """
    sim: SimulationCfg = SimulationCfg(
        # The **"precise"** preset's values, i.e. what `InstanceCfg()` writes here in `__post_init__`. These literals
        # are the declaration a config carries before any instance is applied, not what it necessarily runs: the
        # resolution is chosen once, in `sim.config`, for the whole process.
        dt=1.0 / 600.0,
        render_interval=4,
        physics=NewtonCfg(
            # ``njmax``/``nconmax`` are sized for the *hydroelastic* contact set, not the point-contact one, and the
            # difference is not marginal: a hydroelastic pad-object pair writes a contact per pressure facet, so the
            # grasp alone contributes ~55 contacts where the point model contributed two, and a single pad against the
            # object has been measured at 118. MuJoCo reports an undersized buffer as
            # ``nefc overflow - please increase njmax to N`` and then **drops constraints**, which is silent in every
            # signal downstream. 200/150 was the point model's size and the first hydroelastic reading was taken with
            # the overflow present; 600/400 still overflowed — the live request reached 620 — so this is 1200/600,
            # chosen to sit well above the last complaint rather than just above it. Sizing the buffer properly is
            # worth doing whether or not it moves the outcome, and it does not — 0/8 either way.
            # ``update_data_interval`` stays at 2, and that is a *tested* null rather than an inherited default.
            # The case for 1 was specific: a hydroelastic manifold writes 40-120 contacts per pad whose positions,
            # normals and areas are re-derived every step, so at 2 the solver solves against the previous step's
            # manifold — where the point model had one contact per pad and almost nothing to go stale. It was tried
            # and it does not move the grasp: 0/8 either way, median carry 289.0 mm against 293.7 and 295.9 at 2, and
            # the same 8/8 close criterion. What it does change is the *stability* of the contact set (close contacts
            # never below 17 per step, against a minimum of 4 at 2) and the forces the pads put on the table during the
            # retreat (280 N against 6.8 kN) — worth knowing, not worth a slowdown without a result.
            # ``impratio``, ``iterations``, ``ls_iterations`` and ``ccd_iterations`` are **Newton's own manipulation
            # example's**, copied on the instruction to treat that example as the reference for using
            # Newton — and then *measured* rather than left as an inheritance. That example
            # (``newton/examples/robot/example_robot_panda_hydro.py``) runs this solver, this
            # ``use_mujoco_contacts=False`` pipeline and this elliptic cone at **1000.0**, **15**, **100** and the MJWarp
            # config's own default **35**.
            #
            # An earlier measurement had taken ``impratio`` 1000 and ``ls_iterations`` 100 *at one sub-step* and found
            # them worse — the one-sided load went from 23 of 79 held steps to 48 of 68, the peak jaw force from 7.2 to
            # 13.2 kN, the close criterion from 8/8 to 7/8 — concluding that a stiffer friction cone against a stiff
            # normal manifold and a *position*-commanded grip is a stick-slip oscillator. It was measuring the
            # integrator, not the cone. At the resolution this task ships, the whole block is the largest single
            # improvement measured on this task.
            #
            # **The measurement is split, because the two halves of a rotation in a grip are not the same defect.**
            # Rotation *perpendicular* to the jaws' closing axis tips an edge toward a pad and widens the grasp: that is
            # the wedge, and it is what a video shows. Rotation *about* the closing axis cannot be seen by the jaws at
            # all — on a cube it spins the gripped pair of faces in their own plane, the silhouette barely moves and the
            # span does not grow. **The blocked component is the one quoted here.** Shipped cube, 8 pinned layouts per
            # arm, live, in the hand frame: the wedge goes from **3.6 deg to 1.7**, the rate from 1.74 to **0.23 rad/s**,
            # the ride-up from **-1.12 mm worst to -0.82 with none of the 8 past a millimetre**, the clean whole-carry
            # count from **2/8 to 8/8**, and all 8 are placed. The axial spin goes 5.7 to 1.8: real, and not a defect
            # this task cares about.
            #
            # **A single "turn" scalar is the wrong headline, and using one was caught by watching the recordings.**
            # Reported as one number, the arm with this task's solver block at ten sub-steps reads **5.4 deg** — and was
            # described from the video as "not oscillating at all, perfect physics", because its 5.4 is 5.7 deg of
            # invisible axial spin and 3.6 of visible wedge. Quoting the scalar credits this block with 4.4 deg of a
            # defect that is mostly not there. On the blocked component it is worth **1.9 deg**, on the rate **4.8x**.
            #
            # **This is not the same lever as more sub-steps, and the two are not substitutes.** On the blocked
            # component, the 2x2 over the solver block and the sub-step count, contact settings held: 8/ours **3.7**,
            # 10/ours **3.6**, 8/reference **8.1**, 10/reference **1.7**. At the rate the spread is wider still:
            # 1.74 / 0.91 / **4.82** / 0.23 rad/s.
            #
            # **That table's *ordering* is not readable, and the spread is why.** Its four cells span 4.8x, which is
            # the run-to-run spread of a per-arm *maximum* at eight cycles: measured afterwards, one configuration read
            # **2.1, 8.7 and 4.1 deg** of wedge and **0.64, 4.73 and 2.08 rad/s** of rate on three layout samples, and
            # this same table already contains two arms that differ only in the run, at 6.1 and 1.8 deg. So "the block
            # at eight sub-steps is the worst cell" is not a finding. What *is* outside the noise is the gap to the
            # one-sub-step era below (18.0 deg against 1-4 for everything measured since), and the **cost**, which is
            # deterministic: a collision rebuild costs 2.8 solver sub-steps, so the collision pitch is the expensive
            # knob and the sub-step count is the cheap one. Five measured points on that plane are what the cost
            # model above is fitted to.
            #
            # **The design's missing cell says which of the two is the *gate*.** One sub-step with this same block gives
            # **18.0 deg** of tipping, against 3.6 for ten sub-steps with the task's block, so the integrator's step has
            # to be passed first and the example's solver tuning cannot be substituted for it — at one sub-step the block
            # buys almost nothing (the scalar goes 16.3 to **15.2**, the ride-up -6.99 to **-10.81** worst, the palm
            # 731.3 N). The block is the *margin*, measured only once the gate is passed.
            #
            # **The contact half of that example is measured and *not* copied.** Its shape config is
            # ``kh=1e11, gap=0.01, mu_torsional=0.0, mu_rolling=0.0`` — zero rotational friction — and this scene's
            # shape block already matched the first two. Zeroing the two levers costs the task **6 of 8 placements**,
            # whether the dimension is left at 6 (a direct measurement of the coefficients) or dropped to the example's
            # default 3 (which makes MuJoCo ignore them). One of the two arms also threw the object at **5.96 rad/s**.
            # The 10 mm rolling lever is therefore still load-bearing, and it is load-bearing for the *set-down*:
            # both arms carry cleanly in 7 of 8 and then drop the object.
            #
            # ``njmax``/``nconmax`` are deliberately *not* copied either, and that difference is the scene rather than
            # the solver: the reference carries **500/500** for one object, a table and two pads where a scene here may
            # carry several objects on the same table, and an undersized budget was measured to overflow — ``nefc
            # overflow`` at 600/400, reported once and then **silently dropped**.
            solver_cfg=MJWarpSolverCfg(
                solver="newton",
                integrator="implicitfast",
                njmax=1200,
                nconmax=600,
                impratio=1000.0,
                cone="elliptic",
                update_data_interval=2,
                iterations=15,
                ls_iterations=100,
                ls_parallel=False,
                use_mujoco_contacts=False,
                ccd_iterations=35,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(
                sdf_hydroelastic_config=HydroelasticSDFCfg(),
            ),
            default_shape_cfg=NewtonShapeCfg(),
            # **10, which is Newton's own count, and the 1 this shipped was under-resolving the contact by an order of
            # magnitude.** Sub-stepping divides the physics step *without* changing it or the control rate
            # (`_solver_dt = get_physics_dt() / num_substeps`, and the step advanced is `_solver_dt * num_substeps`), so
            # this is the integrator's own step and nothing else: at 10 the solver takes **167 us** steps inside the same
            # 1667 us physics step, with the collision pipeline still running once per step. Measured on the shipped
            # cube, 8 pinned layouts per arm: the contact sensor's own physics-rate load through the lift
            # falls from **75.8 N mean with 9.2 kN substep peaks at one sub-step to 6.9 N and 144 N at four** — and the
            # second of those agrees with the *deflection* instrument's 5.4-6.5 N grip, i.e. the kilonewton reading was
            # never a load — the object's ride-up in the hand from 5.63 mm median (7 cycles of 8 past a millimetre) to
            # **0.61 mm with none**, its turn in the grip from 16.3 deg median and 26.2 max to **5.1 and 6.9**, the palm
            # from 200.9 N peak to **0.0**, and the span it drives the pads open from +6.64 mm to **+0.00**. Every one
            # of those eight cycles was between 15 and 26 deg at one sub-step.
            #
            # **It is the count that is copied here, not the rate, and the difference is worth stating.** The
            # reference's `sim_substeps = 10` divides *its* 1/60 frame, so its solver step is **1667 us** — which is
            # exactly the step this task ran, broken, at `num_substeps = 1`. Copying the knob divides this task's
            # 1/600 physics step instead and lands **10x finer than the example it is named for**. So the number
            # matching is a coincidence, and the thing that buys the result is that the count is 10 rather than 1: in
            # the 2x2 over the two knobs, the block and the sub-steps are separable and both are needed.
            #
            # The cost is measured rather than assumed: 8 sub-steps is **+82 % per cycle** against one, 4 is **+21 %**
            # and gets most of it (6.2 deg median, one cycle of 8 still at 14.1), 2 is +6 % and gets a partial fix.
            # Both halves are needed: the count passes the integrator's step and the solver block is the margin on
            # top of it.
            num_substeps=10,
            debug_mode=False,
            use_cuda_graph=True,
        ),
    )
