"""What a recording says about itself: the solver banner, the panel captions and the renderer notice.

The numbers a frame is annotated with are read off the configuration and the mounts rather than typed here, so a
recording cannot label a scene that is not the one built, and the notice names the backend a sheet asks for that this
tool's own rasteriser is not. ``hold_the_control_rate`` is the half of a resolution change the banner then reports.
"""

from __future__ import annotations

import math

import numpy as np

from hardware.kinematics import rotation_vector
from hardware.sensors.camera import FRAME_ABSOLUTE, CameraMount
from hardware.sensors.lens import MODE_ORTHOGRAPHIC, LensModel


def hold_the_control_rate(cfg: object, physics_dt: float | None) -> None:
    """Sets the physics timestep with the **control rate held**, by rescaling ``decimation`` in place.

    The half of "resolution" that moves the solver *and* the collision pipeline together: the pipeline rebuilds its
    manifold once per physics step, so ``sim.dt`` is the pitch the contacts are refreshed at as well as the step the
    integrator takes. Changing it without rescaling ``decimation`` would change the controller's own rate too, which is a
    recording of a different controller rather than a finer version of this one — the controller's pacing is per *control*
    step (``control.scripted.LIFT_SPEED`` is metres per control step at 30 Hz).

    Args:
        cfg: Any object with ``sim.dt`` and ``decimation`` — the task config, before the environment is built.
        physics_dt: The new physics timestep [s]; ``None`` leaves the configuration untouched.
    """
    if physics_dt is None:
        return
    control_dt = float(cfg.sim.dt) * int(cfg.decimation)
    cfg.sim.dt = float(physics_dt)
    cfg.decimation = max(1, round(control_dt / float(physics_dt)))


def rigid_solver_cfg(cfg: object) -> object:
    """Returns the solver block the **rigid** half of a task runs, which is what every number here is about.

    One hop, and it is not a detail: a task that carries gel pads names a **coupled** solver
    (``docs/04-hardware`` §14.5), and the MJWarp settings — ``impratio``, ``iterations``, the manifold reuse — then live
    on its ``rigid_solver_cfg`` rather than on the block itself. A tool that read them off the top would raise
    ``'CoupledMJWarpVBDSolverCfg' object has no attribute 'impratio'``, and one that silently defaulted them would
    annotate a frame with numbers the solver is not running. The coupling mode is *not* here: it belongs to the coupled
    block and the banner says so itself.
    """
    solver_cfg = cfg.sim.physics.solver_cfg
    return getattr(solver_cfg, "rigid_solver_cfg", solver_cfg)


def solver_banner(cfg: object) -> tuple[str, str]:
    """Returns the two annotation lines that say what resolution a recording was made at.

    Two lines rather than one, because they state two different questions. The first is the *rates*: the physics step,
    how many of them a control step holds, and — the number the sub-step count does **not** move — the pitch the
    collision pipeline rebuilds its manifold at. A claim like "ten sub-steps fixed the grasp" is only readable against
    that pitch; a label carrying the sub-step count alone lets a 120 Hz scene and a 600 Hz one look identical, which is
    exactly the confusion this banner exists to prevent.

    Args:
        cfg: Any object with the task's simulation configuration — ``sim.dt``, ``decimation``,
            ``sim.physics.num_substeps`` and ``sim.physics.solver_cfg``.

    Returns:
        ``(resolution, contact)``, both single lines.
    """
    solver_cfg = rigid_solver_cfg(cfg)
    substeps = int(cfg.sim.physics.num_substeps)
    base_dt = float(cfg.sim.dt)
    decimation = int(cfg.decimation)
    resolution = (
        f"{1.0 / base_dt:5.0f} Hz physics x{decimation:2d} -> {1.0 / (base_dt * decimation):5.1f} Hz control; "
        f"{substeps:3d} substeps of {base_dt / substeps * 1e6:6.1f} us; collision pitch {1.0 / base_dt:5.0f} Hz"
    )
    contact = (
        f"impratio {float(solver_cfg.impratio):.0f}   condim {int(cfg.contact_condim)}   "
        f"mu_rolling {float(cfg.contact_mu_rolling) * 1000:.1f} mm   "
        f"manifold reused x{int(solver_cfg.update_data_interval)}"
    )
    coupled = getattr(cfg.sim.physics.solver_cfg, "coupling_mode", "")
    if coupled:
        contact += f"   coupled {coupled} (a gel is in this run: docs/04-hardware section 14.5)"
    return resolution, contact


def decompose_in_hand(
    hand: np.ndarray,
    obj: np.ndarray,
    hand_at_grip: np.ndarray,
    obj_at_grip: np.ndarray,
    axis_at_grip: np.ndarray,
) -> tuple[float, float, float]:
    """Splits the object's rotation since the grip into the two axes the pads can and cannot block [deg].

    **Why a recording carries this.** The same rotation is two different defects, and this project has twice had a
    viewer and an instrument disagree about which one was on screen. Rotation *about* the jaws' closing axis cannot be
    seen by the jaws at all — the distance they span along that axis is unchanged — so it is resisted by friction over
    the pad's face and by nothing else, and on a cube it spins the gripped pair of faces in their own plane. Rotation
    *across* that axis tips an edge or a corner toward a pad and widens the grasp: that is the wedge. Annotating only
    the object's world-frame tilt reports the hand's own motion as the object's and cannot separate the two.

    The frame is the **hand's**, because that is the frame the pads live in: the hand's own motion appears in the
    object's world pose and not here.

    Args:
        hand: ``(3, 3)`` rotation of the hand in the world.
        obj: ``(3, 3)`` rotation of the object in the world, now.
        hand_at_grip: ``(3, 3)`` the hand's rotation at the instant the grip was taken.
        obj_at_grip: ``(3, 3)`` the object's rotation at that same instant.
        axis_at_grip: ``(3,)`` unit closing axis of the jaws in the **hand frame** at the grip.

    Returns:
        ``(total, free, blocked)`` in degrees — the whole rotation since the grip, the signed part about the closing
        axis (the free axis, which only friction resists), and the part across it (the wedge).
    """
    relative = hand.T @ obj
    relative_at_grip = hand_at_grip.T @ obj_at_grip
    vector = np.asarray(rotation_vector(relative @ relative_at_grip.T), dtype=float)
    total = math.degrees(float(np.linalg.norm(vector)))
    about = float(np.dot(vector, axis_at_grip))
    return total, math.degrees(about), math.degrees(float(np.linalg.norm(vector - about * axis_at_grip)))


def renderer_notice(sensors: object) -> str:
    """Returns the line that names the backends a sheet asks for and the rasteriser that draws these frames instead.

    **The field is not this tool's, and leaving that unsaid was read as a measurement once.** This tool paints with
    ``visualization.software`` -- collision meshes in pure numpy -- whatever a sheet's cameras state, so a sheet written
    to select ``ovrtx`` produces frames that are *not* that backend's however plausible they look: a 300-frame video made
    this way came back shaded, moving and full of colours, and was believed. Every difference a backend makes is silent,
    which is why the task config checks the ones it can while it is built; a tool that draws none of them has to say
    which ones it is not. A backend's own frames are what a run records (``tools/run_task.py --video``) and
    ``tools/video_from_recording.py`` writes (``docs/07-visualization`` §8).

    **Every backend the run's cameras render with**, because that is a per-entry statement
    (:meth:`tasks.cfg.SensorsCfg.backend_of`): a sheet whose two cameras name two renderers is drawn by neither here, so
    a notice naming the block's ``renderer`` alone would leave the other camera's backend unmentioned — which is the
    mistake this line exists to prevent, one camera over.

    Args:
        sensors: The sensor block a task config states, which is where the backends are named
            (:attr:`tasks.cfg.SensorsCfg.renderer`, and each camera entry's own ``renderer``).

    Returns:
        The notice, naming the backends the sheet's cameras render with and the rasteriser that draws in their place.
    """
    backends = sensors.renderer_backends()
    named = ", ".join(spec.name for spec in backends) if backends else sensors.renderer
    return (
        f"[video] the sheet's cameras render with: {named} (the block's sensors.renderer: {sensors.renderer}); these "
        f"frames are drawn by this tool's own software rasteriser (visualization.software), which reads no backend, so "
        f"they are not those renderers' own - a backend's own frames are what a run records (tools/run_task.py --video) "
        f"and tools/video_from_recording.py writes"
    )


def view_caption(mount: CameraMount, lens: LensModel | None = None) -> str:
    """Returns the one line that names a panel, read off the mount rather than written here.

    A still pulled out of a multi-panel video has to say which view it is, and the only thing that can say so is the
    mount the panel was drawn through. So the caption is derived from it — where it is fixed and across how many
    degrees — rather than typed out, which is how the old "50 mm behind the tool point" line could have drifted from
    the 50 mm the mount is actually at. The degrees come from the *lens the panel was drawn through* when one is given,
    which is the same lens unless ``--projection`` or ``--fov`` re-framed the panel; a re-framed panel says so, because
    a caption describing the mount's optics over a picture drawn at another projection would be the same mistake as a
    literal.

    Args:
        mount: The camera the panel is drawn through.
        lens: The lens the panel was drawn through, or ``None`` for the mount's own.

    Returns:
        The caption line.
    """
    optics = mount.lens if lens is None else lens
    if optics.mode == MODE_ORTHOGRAPHIC:
        # A parallel projection has no angle to quote: what it covers is metres, and how many pixels it spends on them.
        across_m, down_m = optics.orthographic_extent_m
        across = f"{across_m:.2f} x {down_m:.2f} m across at {optics.focal_px:.1f} px/m"
    else:
        across = f"{optics.horizontal_fov_deg:.2f} deg across"
    if mount.bind is None:
        x, y, z = mount.position
        where = f"fixed in the world at ({x:.2f}, {y:.2f}, {z:.2f}) m"
    elif mount.frame == FRAME_ABSOLUTE:
        # A levelled mount is bolted to the frame and stated in the world's axes, so its numbers are not the frame's.
        x, y, z = mount.position
        where = f"levelled on {mount.bind}, world-frame at ({x:.3f}, {y:.3f}, {z:.3f}) m"
    else:
        x, y, z = mount.position
        where = f"rigid on {mount.bind} at frame ({x:.3f}, {y:.3f}, {z:.3f}) m"
    reframed = "" if optics.mode == mount.lens.mode else f"  [{optics.mode}]"
    return f"{mount.name} view   {where}, {across}{reframed}"
