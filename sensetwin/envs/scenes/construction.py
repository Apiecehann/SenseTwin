"""The scene build: the hooks registered before it, and the read-backs that say they landed.

:class:`~tasks.env.ManipulationTaskEnv` is assembled from the mixins beside it, and this is the one that runs first.
Its ``__init__`` resolves the pads, the contact model, the cameras' lenses, the sky and the appearance **before** the
base class builds the scene — the builder is reachable from nowhere else — then reads the built model back to refuse a
registration that never landed, and ends in a reset and the settle measurement, because the pose the plant actually
holds is not the pose a task names.
"""

from __future__ import annotations

from typing import Any
from copy import deepcopy
import math

import torch

from sensetwin.sim.backends.newton_contact import CONTACT_KD, CONTACT_KE, bind_contact_dimensions, bind_contact_stiffness, bind_hydroelastic, contact_dimensions, hydroelastic_shape_indices
from sensetwin.sensors.tactile.backends.newton_pad import bind_pads, pads, place_pads
from sensetwin.sim.backends.newton_sky import SKY_LABEL, bind_sky, sky_shape_indices
from sensetwin.sim.backends.scene_lifecycle import scene_construction
from sensetwin.sensors.vision.appearance import ShapeRow, map_rows, shape_rows, tracer_appearance
from sensetwin.sensors.vision.camera import camera_entity_name, install_level, install_stated_lens
from sensetwin.sensors.vision.renderers import APPEARANCE_STAGE, APPEARANCE_TRACER
from sensetwin.sensors.vision.stage_appearance import stage_appearance
from sensetwin.envs.appearance import paint_targets, texture_targets
from sensetwin.envs.cfg import CONTROL_HZ
from sensetwin.envs.kit import TABLE_BODY, bind_asset_paths, bind_sensors, frame_position


def _apply_robot_actuator_overrides(cfg, robot_name):
    """Apply declared task gains after the robot profile has supplied its assets."""
    settings = getattr(cfg, "robot_actuator_overrides", {}).get(robot_name, {})
    if not settings:
        return
    robot = deepcopy(cfg.scene.robot)
    for name, fields in settings.items():
        if name not in robot.actuators:
            raise ValueError(f"unknown robot actuator: {name}")
        for field, value in fields.items():
            if field not in ("stiffness", "damping"):
                raise ValueError(f"unsupported robot actuator field: {field}")
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid robot actuator {field}: {value}")
            setattr(robot.actuators[name], field, value)
    cfg.scene.robot = robot


def _size_contact_buffer(cfg: Any) -> None:
    """Sizes the shared rigid-contact buffer for the environment count."""
    from sensetwin.sensors.tactile.backends.newton_coupler import (
        rigid_entry_solver_cfg,
    )

    solver = cfg.sim.physics.solver_cfg
    rigid_solver = rigid_entry_solver_cfg(solver)
    contact_capacity = getattr(rigid_solver, "nconmax", 0)
    if contact_capacity is None or int(contact_capacity) <= 0:
        return

    num_envs = int(cfg.scene.num_envs)
    required_capacity = int(contact_capacity) * num_envs
    collision_cfg = cfg.sim.physics.collision_cfg
    configured_capacity = getattr(collision_cfg, "rigid_contact_max", None)
    should_scale = int(contact_capacity) >= 2048 or num_envs > 1
    too_small = configured_capacity is None or int(configured_capacity) < required_capacity
    if should_scale and too_small:
        collision_cfg.rigid_contact_max = required_capacity


class _SceneBuild:
    def __init__(self, cfg: Any, render_mode: str | None = None, **kwargs: Any):
        from sensetwin.sim.backends.newton_meshes import preserve_collision_meshes
        from sensetwin.sim.backends.spawn_mass import explicit_spawn_mass
        with scene_construction(self), explicit_spawn_mass(), preserve_collision_meshes(
            getattr(cfg, "preserve_collision_meshes", ())
        ):
            self._build_scene(cfg, render_mode, **kwargs)

    def _build_scene(self, cfg: Any, render_mode: str | None = None, **kwargs: Any):
        """Builds the task and the environment.

        Args:
            cfg: The family's task config.
            render_mode: Gymnasium render mode.
            **kwargs: Forwarded to the environment base class.
        """
        # The *observation* side of the same re-derivation `bind_sensors` does below, and it has to happen **before the
        # task is built**: the spec the environment validates itself against comes from the task, so an observation
        # group derived from cameras the caller changed after the config was built would otherwise be missing from the
        # spec, or present in the spec and not in the manager. `tools/run_task.py --camera-projection` and every test
        # that builds a variant this way is a caller that changes the sensors after `__post_init__` has run.
        from sensetwin.envs.scenes.scenery import bind_scenery
        bind_scenery(cfg)
        from sensetwin.envs.robot_binding import bind_robot
        self.robot_profile = bind_robot(cfg)
        if self.robot_profile.gripper_kind == "robotiq":
            mapping={"panda_leftfinger":"left_pad","panda_rightfinger":"right_pad","panda_hand":"base"}
            self.hydroelastic_bodies=tuple(mapping.get(n,n) for n in self.hydroelastic_bodies)
            self.contact_dimension_bodies = tuple(
                mapping.get(n, n) for n in self.contact_dimension_bodies
            )
        _size_contact_buffer(cfg)
        cfg.sensors.bind_observations(cfg.observations)
        self.task = self.task_class(cfg)
        self.episode_log: list[dict[str, Any]] = []
        """One dictionary per finished episode, drained by the run loop (see :mod:`logger.metrics`)."""
        self.arm_hold_joint_pos: torch.Tensor | None = None
        """The arm pose the plant's own servo holds, per environment, shape ``(num_envs, 7)`` [rad].

        ``None`` until :meth:`_settle_robot` has measured it, and left ``None`` when
        :attr:`~tasks.cfg.ManipulationTaskCfg.robot_settle_at_reset` is off.
        """
        self.arm_settle_steps: int = 0
        """Control steps the measurement took [-]; ``0`` when it was skipped."""
        self.arm_settle_deviation: float = float("inf")
        """Largest joint change over the settle window when the budget ran out [rad]; see
        :func:`hardware.robots.hold.settle_pose`."""
        bind_asset_paths(
            cfg.scene,
            robot=getattr(cfg, "robot", "franka_panda"),
            scripted=bool(getattr(cfg, "robot_high_pd", False)),
            gravity_compensated=bool(getattr(cfg, "robot_gravity_compensated", False)),
            joint_pos=getattr(cfg, "grasp_ready_joint_pos", None),
        )
        _apply_robot_actuator_overrides(cfg, self.robot_profile.name)
        gripper_settings=getattr(cfg,"gripper_actuator",{}).get(self.robot_profile.name,{})
        if gripper_settings:
            hand=[a for a in cfg.scene.robot.actuators.values()
                  if any("finger" in expr or "driver" in expr for expr in a.joint_names_expr)]
            if len(hand)!=1:
                raise ValueError("expected one gripper actuator for the selected robot")
            for key,value in gripper_settings.items():
                if key not in ("stiffness","damping","effort_limit_sim"):
                    raise ValueError(f"unsupported gripper actuator field: {key}")
                setattr(hand[0],key,value)
        # Re-bound here as well as in the config, and the reason is the same one `bind_asset_paths` is called here: a
        # config file applies its settings *after* `__post_init__` has run, so a file that declares a different set of
        # sensors would otherwise leave the scene carrying the class default's. This is the last moment before the scene
        # is built, so it is the last place a declared sensor can be honoured.
        bind_sensors(cfg.scene, cfg.sensors, update_period=1.0 / CONTROL_HZ)
        self._pad_specs = cfg.sensors.pads()
        """The gel pads this run declares [-], one per tactile entry, in panel order.

        Resolved before the scene is built, because a pad is **physics**: its body is added to the Newton model in the
        ``MODEL_INIT`` window (``deps.newton_pad``), which is a window the scene builder closes. A run with no tactile
        entry has none and registers nothing.
        """
        # The grasp width is a *task* number and the pads are a *run* declaration, so the two only meet here — and the
        # close's endpoint is what they decide together (``bind_grasp_width``). Before this, a run that installed its
        # own sensor sheet after building the config was commanded to the bare finger's width with 10 mm of gel in the
        # jaws.
        from sensetwin.envs.robot_binding import bind_grasp_width

        bind_grasp_width(cfg)
        if self._pad_specs:
            # Ensure the physics solver integrates VBD soft-body particles even when tactile entries were
            # configured after `cfg.__post_init__()` (e.g. via `lab_real2sim_entries(...)` in tools/scripts).
            from sensetwin.sensors.tactile.backends.newton_pad import (
                pad_physics_matches,
                pad_solver,
            )

            if not pad_physics_matches(cfg.sim.physics, cfg.sensors.pad_coupling):
                cfg.sim.physics = pad_solver(
                    cfg.sim.physics, coupling=cfg.sensors.pad_coupling
                )
            # Merge the active robot profile's open-jaw ready pose with any task override so Robotiq / Panda
            # jaws always start wide open before Newton VBD seats the soft elastomer pads.
            init_joints = dict(self.robot_profile.ready_pose(getattr(cfg, "grasp_approach", "top")))
            init_joints.update(dict(getattr(cfg, "grasp_ready_joint_pos", None) or {}))
            self._pad_handle = bind_pads(
                self._pad_specs,
                joint_positions=init_joints,
                coupling=cfg.sensors.pad_coupling,
            )
        self.hydroelastic = bool(getattr(cfg, "hydroelastic_grasp", False))
        """Whether this environment asked the pads and objects for a compliant contact model."""
        if self.hydroelastic:
            # Registered *before* the base class builds the scene, which is the last moment nothing has been built.
            # The contact model is a property of the builder, and the builder is only reachable from the
            # ``MODEL_INIT`` event (see ``deps.newton_contact``).
            self._hydroelastic_handle = bind_hydroelastic(
                self.hydroelastic_bodies,
                kh=float(getattr(cfg, "hydroelastic_kh", 1.0e11)),
                max_resolution=int(getattr(cfg, "hydroelastic_max_resolution", 64)),
            )
        self.contact_condim = int(getattr(cfg, "contact_condim", 3))
        """Contact dimension this environment asked the objects' colliders for [-]; see
        :attr:`~tasks.cfg.ManipulationTaskCfg.contact_condim`."""
        if self.contact_condim != 3:
            # Independent of the contact model above: a point contact has a dimension too, and the two are registered
            # separately so that a scene can vary one without the other. Left at 3 — MuJoCo's default — nothing is
            # registered, which is what keeps the pre-change grasp a config value rather than a code path.
            # Only the angular-contact override excludes Robotiq pads. Normal
            # stiffness/damping below still apply to the same declared bodies.
            dimension_bodies = self.contact_dimension_bodies
            if self.robot_profile.gripper_kind == "robotiq":
                dimension_bodies = tuple(
                    n for n in dimension_bodies if n not in self.robot_profile.finger_bodies
                )
            self._condim_handle = bind_contact_dimensions(
                dimension_bodies,
                condim=self.contact_condim,
                mu_torsional=float(getattr(cfg, "contact_mu_torsional", 0.005)),
                mu_rolling=float(getattr(cfg, "contact_mu_rolling", 0.0001)),
            )
        self.contact_ke = float(getattr(cfg, "contact_ke", CONTACT_KE))
        """Contact stiffness this environment asked the objects' and the table's colliders for [N/m]."""
        # Registered unconditionally, unlike the dimension above: the dimension is left at MuJoCo's default to keep the
        # pre-change grasp a config value rather than a code path, while this one is *always* written and is a no-op when
        # it equals Newton's own default. The table is included because it is half of the support an object rests on.
        self._stiffness_handle = bind_contact_stiffness(
            (*self.contact_dimension_bodies, TABLE_BODY),
            ke=self.contact_ke,
            kd=float(getattr(cfg, "contact_kd", CONTACT_KD)),
        )
        if getattr(cfg, "contact_materials", None):
            from sensetwin.sim.backends.newton_materials import bind_materials
            self._materials_handle=bind_materials(cfg.contact_materials)
        self._sky_cfg = getattr(getattr(cfg, "appearance", None), "sky", None)
        """The sky this task stated, or ``None`` for a scene with no environment behind it."""
        self._tracer_views = cfg.sensors.views_drawing(APPEARANCE_TRACER)
        """The cameras whose backend reads the **tracer's** appearance [-], in panel order.

        Resolved from the sensor block's own specs, once, before anything is built: an entry states its own backend and
        the block's is the fallback, so a run may carry cameras of two kinds at once and each mechanism is then live for
        the cameras that read it (``docs/sensors_and_calibration.md``). A run whose cameras all render with one backend reads
        exactly like the single-backend run it is.
        """
        self._stage_views = cfg.sensors.views_drawing(APPEARANCE_STAGE)
        """The cameras whose backend reads the **stage's** own lights and materials [-], in panel order.

        The other half of the pair, and the reason each of the two mechanisms below is asked for by *set*: an appearance
        is written into whichever the camera that reads it has (``docs/sensors_and_calibration.md``).
        """
        if self._sky_cfg is not None and self._tracer_views:
            # Registered here, before the base class builds the scene, for the same reason the contact hooks are: the
            # ball is a shape of the model, and the model is only reachable from the ``MODEL_INIT`` window
            # (``deps.newton_sky``). It is one shape for the whole scene and it does not collide with anything, so what
            # it costs the physics is nothing at all.
            self._sky_handle = bind_sky(
                radius=float(self._sky_cfg.radius),
                segments=int(self._sky_cfg.segments),
                image=self._sky_cfg.image,
                label=SKY_LABEL,
            )
        super().__init__(cfg, render_mode, **kwargs)
        if self._pad_specs:
            # Read back rather than trust the registration, on the pattern the hydroelastic flag is checked with below.
            # A pad is added in a window this class does not own, and a pad that never reached the model is *invisible*
            # afterwards: the sensor would read an empty slice, or the model would carry particles no solver integrates
            # and the gel would simply never move. Both are pictures rather than errors, so this is where they stop.
            landed = pads()
            missing = [spec.name for spec in self._pad_specs if not landed.get(spec.name)]
            if missing:
                raise RuntimeError(
                    f"pads {missing} are declared and the built model carries none of them; the pads are added in the "
                    f"MODEL_INIT window (`deps/newton_pad`), so the solver this task names has to be one a model with "
                    f"soft bodies can be built for (the model carries {sorted(landed) or 'no pad'})"
                )
            # **And seated where this run starts, not where the builder left them.** The base constructor ends in a
            # reset, which is the first moment the robot stands where the run will step from — and a pad's gel was
            # seated before that, at whatever pose the builder's joints stated. Between the two, a gel is dragged by its
            # stick vertices and left stretched, which is a pad whose rays are cast past its own coat: measured on the
            # shipped sheet with the call below missing, the left gel sits **16.66 mm** from the frame its rays are
            # stated in with 1,644 of its 4,096 rays missing, and the right sits **82.84 mm** away with every ray
            # missing — which the sensor reports as a pad at rest, i.e. a black panel (`deps.newton_pad.place_pads`).
            # Seating is verified, so a pad that does not land on its frame stops here.
            place_pads()
        if self._pad_specs and self._stage_views:
            # **The pads as geometry, which they were not.** A pad is a Warp soft body glued to a body: it has no prim,
            # so a stage renderer drew the fingers round a hole the size of the standoff plus the gel, and a grasp in
            # that frame is indistinguishable from an object floating between fingers that never touch it. Written
            # here rather than at a camera's first frame because a prim-reading backend exports the stage once and
            # draws that export (`sensetwin.sensors.vision.stage_reload`), so geometry authored after it is not in any
            # frame; written only for a run whose cameras read the stage, because the tracer's own frames never look at
            # a prim at all.
            from isaaclab.sim.utils import get_current_stage

            from sensetwin.sensors.tactile.pad_visual import author_pad_visuals

            self.pad_visual_paths = author_pad_visuals(get_current_stage(), self._pad_specs)
        # The cameras' lenses, installed *after* the scene built them and before anything renders. A camera's config
        # authors the prim; the lens is what the frames are actually drawn through, and the two are one decision split
        # across two moments, so this is where they are joined (`sensetwin.sensors.camera.install_stated_lens`). Resolved
        # from the config's own entries — each states its whole mount, so the lens installed is the one this run's sheet
        # asks for — and resolved once for both halves, because they are statements about *one* camera.
        #
        # **By whichever route the backend takes a lens**, asked of its spec and never of its name: a tracer is handed
        # the mount's rays as a grid, and a prim-reading backend that resamples is given the covering pinhole the prim
        # carries and a map into the mount's lens (`docs/sensors_and_calibration.md`). A backend that takes neither installs
        # nothing here, because a task config refuses a stated lens beside it before a scene is built. **Per camera**,
        # because the backend is: a run may draw one view through the tracer's rays and another through an RTX prim.
        from sensetwin.envs.scenes.scenery import install_scenery
        install_scenery(self)
        mounts = {mount.name: mount for mount in cfg.sensors.resolved_mounts()}
        for view in cfg.sensors.views:
            mount = mounts[view]
            sensor = self.scene[camera_entity_name(view)]
            backend = cfg.sensors.backend_of(view)
            # A camera whose placement is stated in the world's axes on a frame that moves is the one thing the prim
            # cannot carry: the mount and a reader of the frame's live position travel on the sensor, and the pose is
            # written where the frame is read (`install_level`, `level_camera`). A camera that is not levelled is left
            # untouched, so this costs every other run one attribute lookup per frame. Installed whatever the backend
            # is, because a pose is not a lens: a backend that draws the prim has the same problem.
            install_level(
                sensor,
                mount,
                frame_position=(
                    (lambda bind=mount.bind: frame_position(self, cfg.scene, bind)) if mount.bind else None
                ),
            )
            if backend.lens:
                install_stated_lens(sensor, mount, backend)
        if self.hydroelastic and not hydroelastic_shape_indices():
            # Read back rather than trust the registration. A hydroelastic shape needs an SDF, and a shape that took
            # the flag without one is not a missing feature — it is a *different contact model* that reports the same
            # forces, which is indistinguishable downstream. Failing here keeps that from being read as a grasp result.
            raise RuntimeError(
                f"hydroelastic_grasp is set but no shape of the built model carries the hydroelastic flag; the "
                f"callback did not reach the builder (bodies {self.hydroelastic_bodies})"
            )
        if self.contact_condim != 3 and int(contact_dimensions().max(initial=0)) < self.contact_condim:
            # Same read-back, for the same reason. A contact dimension that never reached the model is *invisible*
            # afterwards: the solver still builds a contact, still reports forces, and merely refuses every moment the
            # scene asked it to carry. Reading the finalized model is the only point where the difference exists.
            raise RuntimeError(
                f"contact_condim={self.contact_condim} is set but no shape of the built model carries it "
                f"(max is {int(contact_dimensions().max(initial=0))}); the callback did not reach the builder "
                f"(bodies {self.contact_dimension_bodies})"
            )
        self._allocate_task_state()
        # The appearance this run draws (`docs/envs/appearance.md`), resolved before the
        # first reset because the reset is what
        # draws it. The tracer state comes from a camera sensor — a task with no camera builds no renderer, so there is
        # nothing to draw into — and the paint's bodies are matched **here**, at construction, because that is the only
        # moment the refusal can be early: the scene's shapes exist and no episode has been drawn yet.
        self._appearance_cfg = getattr(cfg, "appearance", None)
        # The light rig, the per-shape paint and the maps are written into **whichever** appearance the backend reads:
        # the Warp tracer's own model and light arrays, or the stage's own lights and materials. Resolved from the
        # renderer's spec rather than by testing the name here: `tracer_appearance` raises for a camera whose render
        # data holds no Newton sensor, and that is the honest answer for the tracer's own callers — so the question
        # "which appearance does this backend draw?" is asked of the backend
        # (docs/sensors_and_calibration.md). A run that
        # states one beside a backend that draws none is refused where the task config is built, before a scene exists.
        # **Both are resolved when the run carries cameras of both kinds**, because each is what the cameras that read it
        # draw (`draw_appearance` writes to whichever of the two is not `None`), and a view whose backend reads a
        # mechanism nobody wrote would be a frame drawn with an appearance the run asked for and never got.
        self._appearance = tracer_appearance(self, views=self._tracer_views) if self._tracer_views else None
        self._stage = (
            stage_appearance(self, self._appearance_cfg.lighting)
            if self._stage_views and self._appearance_cfg is not None
            else None
        )
        self._paint_targets: dict[str, tuple[ShapeRow, ...]] = {}
        self._texture_targets: dict[str, tuple[ShapeRow, ...]] = {}
        self._sky_rows: tuple[ShapeRow, ...] = ()
        """The sky ball's rows, resolved once for the reason the paint's targets are; see :func:`_draw_appearance`."""
        self._lighting_drawn = False
        """Whether a rig has been written into this scene yet [-]; see :func:`tasks.appearance.draws_lighting`."""
        self._sky_drawn = False
        """Whether the stated sky has been written yet [-]: its values are the config's, not a draw."""
        if self._appearance_cfg is not None and self._appearance_cfg.stated() and (self._appearance or self._stage):
            # The rows are read **once** and held: a paint write rewrites them, so a reader that re-read them per
            # episode would draw about the colour it wrote last time and drift rather than draw about the authored one.
            # They come from the built scene either way — the model for the tracer, the stage for a prim-reading
            # backend — and in the same shape, so the matching and the refusals below are one implementation.
            rows = shape_rows(self._appearance) if self._appearance is not None else self._stage.rows
            self._paint_targets = paint_targets(self._appearance_cfg, rows)
            # A map needs a surface: the rows that carry a UV set are read off the built scene here too, so an entry
            # aimed at a flat body is refused while the environment is being constructed rather than at a reset.
            samplable = map_rows(self._appearance) if self._appearance is not None else self._stage.mappable
            self._texture_targets = texture_targets(self._appearance_cfg, rows, samplable=samplable)
            if self._stage is not None:
                self._stage_paint_targets = paint_targets(self._appearance_cfg, self._stage.rows)
                self._stage_texture_targets = texture_targets(
                    self._appearance_cfg, self._stage.rows, samplable=self._stage.mappable
                )
            # The ball is the one shape the *mechanism* named rather than the config, so it is found by that name.
            self._sky_rows = tuple(row for row in rows if SKY_LABEL.lower() in row.label.lower())
        if self._sky_cfg is not None and self._tracer_views and not self._sky_rows:
            # Read back rather than trust the registration, the way the contact model above is: the ball is added by a
            # callback on a window this class does not own, so "the scene has a sky" is a question for the built model.
            # A scene that answered no would leave every frame with the tracer's flat background and nothing to say why.
            raise RuntimeError(
                f"appearance.sky is stated but no shape of the built model is labelled {SKY_LABEL!r}, so no frame "
                f"carries a sky; the callback did not reach the builder ({len(sky_shape_indices())} shapes of the "
                f"finalized model carry that label)"
            )
        # Reset through the normal path, not just a task resample: the scene's default state (the robot's configured
        # grasp-ready pose, the objects' spawn poses) is written by the reset chain, and a scene that is never reset
        # starts with the arm at its USD default — every joint at zero, which is a singular configuration.
        self.reset()
        self._settle_robot()
