"""The recording loop: which frames are drawn, what each one is annotated with, and the video written from them.

Every control step is stepped whether or not it is drawn, because the instrument's maxima are over every step; a frame
that is drawn carries the same meshes for every panel, so two panels cannot show two different states. The loop stops
where its picture does and keeps the frames it drew rather than throwing them away for a frame number.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from hardware.kinematics import quat_to_matrix
from hardware.sensors.camera import CameraMount
from hardware.sensors.lens import LensModel
from hardware.sensors.pad import outward_faces
from hardware.sensors.tactile import pad_colour, pad_depth, pad_flow, pad_markers, tactile_entity_name
from tools.render_video_annotations import decompose_in_hand, view_caption
from tools.render_video_pads import pad_gel_mesh, pad_panel
from tools.render_video_panels import _mount_pose
from visualization.software import Camera, Mesh, Placed, Scene, render_frame, side_by_side


def output_paths(args: object, mode: str) -> tuple[Path, Path | None]:
    """Returns where the video and the opt-in stills are written, with their parents made.

    Args:
        args: The parsed arguments: ``out``, ``controller`` and ``frames_dir``.
        mode: The object's own spawn-mode name, for the default path.

    Returns:
        ``(the .mp4 path, the frames directory or None)``.
    """
    out_path = Path(args.out) if args.out else Path("runs/videos") / f"{args.controller}_{mode}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Still images are opt-in: a full cycle is several hundred frames and the video is the deliverable. `--frames-dir`
    # is for pulling a single moment out, which is often all a diagnosis needs.
    frames_dir = Path(args.frames_dir) if args.frames_dir else None
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)

    return out_path, frames_dir


def render_frames(
    args: object,
    controller: object,
    env: object,
    target: str,
    hand_row: int | None,
    finger_rows: list[int],
    robot_meshes: dict[str, Mesh],
    names: list[str],
    cup_mesh: Mesh | None,
    table_mesh: Mesh,
    finger_ids: list[int],
    resolution: str,
    contact: str,
    panels: list[tuple[CameraMount, int | None, LensModel]],
    full_panel: int,
    drawn_pads: tuple[str, ...],
    frames_dir: Path | None,
) -> tuple[list[object], int, tuple[np.ndarray, np.ndarray, np.ndarray] | None, float, float, float]:
    """Draws the frames of one recording and returns what the log needs.

    Args:
        args: The parsed arguments: ``frames``, ``stride``, ``episodes``, the panel size and the pad scale.
        controller: The controller driving the cycle.
        env: The environment being stepped.
        target: The name of the object the task is about.
        hand_row: The hand's row among the body rows, or ``None`` when it is not on the articulation.
        finger_rows: The two finger bodies' rows.
        robot_meshes: The robot's meshes by body name.
        names: The articulation's body names.
        cup_mesh: The object's mesh, or ``None``.
        table_mesh: The table's mesh.
        finger_ids: The finger joints' ids, for the jaw width.
        resolution: The solver banner's first line.
        contact: The solver banner's second line.
        panels: Each panel's mount, its articulation row and its lens.
        full_panel: The panel that carries the whole instrument block.
        drawn_pads: The pads to draw.
        frames_dir: Where the stills are written, or ``None``.

    Returns:
        ``(the drawn frames, the episodes that ended, the grip or None, and the three in-hand maxima)``.
    """
    images = []
    # Each drawn pad's **body boundary**, read once: which triangles the camera sees is a function of the asset, and only
    # the vertices are the simulator's (`pad_gel_mesh`). A rig is a file, so it is read here rather than per frame — and
    # read *outward*, because the cull below is a winding test and the asset's own boundary is wound both ways.
    pad_gels: dict[str, np.ndarray] = {}
    for name in drawn_pads:
        rig = env.scene[tactile_entity_name(name)].pad_rig()
        pad_gels[name] = outward_faces(rig.mesh.tets, rig.mesh.vertices)
    episodes = len(getattr(env, "episode_log", []))
    seen_close = False
    grip: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    in_hand: tuple[float, float, float] | None = None
    free_peak = blocked_peak = total_peak = 0.0
    for index in range(args.frames):
        try:
            action = controller.act(env)
            env.step(action)
        except torch._C._LinAlgError:
            # **A cycle's physics can leave the representable range, and the step it does that on moves between runs.**
            # It arrives as a singular-matrix report out of the damped solve, which is the *report* and not the cause: a
            # damped solve is positive definite for any finite Jacobian, so what is singular is the arm's own state
            # (`hardware.kinematics.solve_position_step` says so by name). Measured on this tool's own tactile cycle,
            # the failure landed anywhere from control step 129 to beyond 160 over eight runs of the same seed
            # (`examples/render-video-tactile/run.sh`). A *recording* stops
            # where its picture does: the frames already drawn are the run, and the alternative is a traceback that
            # throws all of them away for the sake of a frame number.
            print(
                f"[video] the controller could not solve control step {index + 1}: recording the {len(images)} frames "
                f"it drew instead of {args.frames}"
            )
            break
        # A terminated environment resets itself inside `step`, so the controller has to be told: it is a state machine and
        # a reset leaves it mid-cycle. Without this the video shows a second "episode" that no controller drove, and its
        # frames look like a grasp attempt that starts in the middle of one.
        if len(getattr(env, "episode_log", [])) > episodes:
            episodes = len(env.episode_log)
            ended = env.episode_log[-1]
            print(
                f"[video] episode {episodes} ended at step {index}: steps={ended['steps']} "
                f"success={ended['success']} terminated={ended['terminated']} truncated={ended['truncated']}"
            )
            controller.reset()
            # `step` has already reset the environment, so everything below this line belongs to the *next* episode.
            # Drawing it would append a frame that no controller drove, and for a one-run video it is exactly the frame a
            # viewer would read as the outcome — a fresh scene, next to a printed verdict about the run that just ended.
            # Stopping here instead leaves the last frame at the state the episode was judged on.
            if args.episodes is not None and episodes >= args.episodes:
                print(f"[video] stopping at the end of episode {episodes} (--episodes {args.episodes})")
                break
        # The free-axis instrument, advanced on **every** control step rather than on recorded ones: the instant the
        # grip is taken is a single step, and at `--stride 2` half the steps are not drawn. The reference is the first
        # step after the close, which is the step the object is handed over on.
        pose = env.scene["robot"].data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)[0]
        cup_pose = env.scene[target].data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)[0, 0]
        phase = str(getattr(controller, "last_phase", "-"))
        if phase == "close":
            seen_close = True
        hand_now = quat_to_matrix(pose[hand_row, 3:7][None])[0].cpu().numpy().astype(float) if hand_row is not None else None
        cup_now = quat_to_matrix(cup_pose[None, 3:7])[0].cpu().numpy().astype(float)
        if grip is None and seen_close and hand_now is not None and phase in ("lift", "move", "place"):
            axis_world = (pose[finger_rows[1], :3] - pose[finger_rows[0], :3]).cpu().numpy().astype(float)
            axis_world /= max(float(np.linalg.norm(axis_world)), 1e-9)
            grip = (hand_now.copy(), cup_now.copy(), hand_now.T @ axis_world)
        # Measured on every control step, and the maxima carried to the log at the end, so the number the frames
        # annotate and the number this tool reports are the same quantity at the same resolution the probe uses. A
        # recording that only *drew* the split would leave a viewer's verdict and the instrument's still uncheckable
        # against each other, which is the gap this whole annotation exists to close.
        if grip is not None and hand_now is not None:
            in_hand = decompose_in_hand(hand_now, cup_now, grip[0], grip[1], grip[2])
            free_peak = max(free_peak, abs(in_hand[1]))
            blocked_peak = max(blocked_peak, in_hand[2])
            total_peak = max(total_peak, in_hand[0])

        if index % max(1, args.stride):
            continue

        placed: list[Placed] = []
        for body, mesh in robot_meshes.items():
            if body not in names:
                continue
            link = pose[names.index(body)]
            placed.append(Placed(mesh, link[:3].cpu().numpy(),
                                 quat_to_matrix(link[None, 3:7])[0].cpu().numpy()))
        cup = env.scene[target].data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)[0, 0]
        cup_rot = quat_to_matrix(cup[None, 3:7])[0].cpu().numpy()
        placed.append(Placed(cup_mesh, cup[:3].cpu().numpy(), cup_rot))
        table = env.scene["table"].data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)[0, 0]
        placed.append(Placed(table_mesh, table[:3].cpu().numpy(), quat_to_matrix(table[None, 3:7])[0].cpu().numpy()))
        # **And the pads**, so that a camera panel shows what is pressing the object: a pad is a soft body and every other
        # mesh here is rigid, so without this the fingers press with bare metal, and the gel's 6.9 mm is exactly the gap a
        # viewer sees between a finger's face and the object (`PAD_GEL_COLOUR`). The mesh is already in the world and takes
        # no placement.
        for pad_name, triangles in pad_gels.items():
            placed.append(
                Placed(
                    pad_gel_mesh(env.scene[tactile_entity_name(pad_name)], triangles),
                    np.zeros(3, dtype=np.float64),
                    np.eye(3, dtype=np.float64),
                )
            )

        jaws = env.jaw_forces()[0]
        palm = float(env.hand_forces()[0, 0])
        fingers = env.scene["robot"].data.joint_pos.torch.reshape(env.num_envs, -1)[0, list(finger_ids)]
        # Where the lowest point of the drawn cup actually is, relative to the table top. The body origin is not a
        # height — it is at the cup's base, so a tipping cup's origin drops while the cup is still on the table, and a
        # fallen cup's origin sits at +radius. This is the number that means "in the ground", drawn from the same mesh
        # the picture draws, so the two cannot disagree.
        lowest = float((cup_mesh.points @ cup_rot.T + cup[:3].cpu().numpy())[:, 2].min())
        upright = float((cup_rot @ np.array([0.0, 0.0, 1.0]))[2])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, upright))))
        # The palm's own lowest drawn point against the cup's highest, from the same meshes the picture draws. The
        # *contact sensor* on the palm has no filter expression, so it reports the net force on `panda_hand` from
        # everything it touches and a single-substep impact can read hundreds of newtons; a force reading is therefore
        # not evidence that the palm is against the cup. This is. Positive = clear, 0 = touching.
        palm_clearance = float("nan")
        if "panda_hand" in names and "panda_hand" in robot_meshes:
            hand = pose[names.index("panda_hand")]
            hand_rot = quat_to_matrix(hand[None, 3:7])[0].cpu().numpy()
            palm_low = float((robot_meshes["panda_hand"].points @ hand_rot.T + hand[:3].cpu().numpy())[:, 2].min())
            palm_clearance = (palm_low - float((cup_mesh.points @ cup_rot.T + cup[:3].cpu().numpy())[:, 2].max())) * 1000
        line = [
            f"frame {index:4d}   phase {getattr(controller, 'last_phase', '-'):<9}   episode {episodes}",
            f"solver       {resolution}",
            f"contact      {contact}",
            f"jaw forces   {float(jaws[0]):8.1f} {float(jaws[1]):8.1f} N",
            f"palm force   {palm:8.1f} N   (net force on the palm, from anything)",
            f"palm clear   {palm_clearance:8.2f} mm   (palm's lowest point to the cup's highest; 0 = touching)",
            f"jaw width    {float(fingers.mean()) * 1000:8.2f} mm",
            f"cup origin z {float(cup[2]) * 1000:8.2f} mm",
            f"cup lowest z {lowest * 1000:8.2f} mm   (table top 0.00)",
            f"cup tilt     {tilt:8.2f} deg  (0 = upright, 90 = on its side)",
        ]
        # The free-axis instrument, in the hand frame, from the instant the close ended. **This is the line a viewer
        # judges and the probe measures**, and before it existed they were two different numbers on two different
        # cycles: the probe ran `cycle_seed` layouts while the recording is the deterministic `MoveCupPlayCfg` one, so
        # "it spins" and "the spin is 0.9 deg median" could both be true and neither was checkable against the other.
        if grip is None:
            line.append("in hand      not gripped yet   (the free axis is the one the jaws cannot block)")
        elif in_hand is not None:
            total, free, blocked = in_hand
            line.append(f"in hand      turned {total:6.2f} deg since the close ended")
            line.append(f"  free axis  {free:+7.2f} deg about the closing axis -- only friction resists this one")
            line.append(f"  blocked    {blocked:7.2f} deg across it -- an edge toward a pad, which widens the grasp")
        if getattr(controller, "frozen", False):
            line.insert(1, "arm          FROZEN at the end of the close: gravity and the pads only")
        # The whole instrument block, ready for whichever panel carries it; every panel then gets its own caption line
        # in front, so a still says which camera drew it whatever the recording's view list was.
        close_line = [
            f"frame {index:4d}   phase {getattr(controller, 'last_phase', '-'):<9}   episode {episodes}",
            f"jaw forces   {float(jaws[0]):8.1f} {float(jaws[1]):8.1f} N",
            f"jaw width    {float(fingers.mean()) * 1000:8.2f} mm",
            f"cup tilt     {tilt:8.2f} deg  (0 = upright, 90 = on its side)",
        ]
        if in_hand is not None:
            total, free, blocked = in_hand
            close_line.append(f"in hand      turned {total:6.2f} deg   free {free:+7.2f}   blocked {blocked:7.2f} deg")
        rendered: list[object] = []
        for position, (mount, row, lens) in enumerate(panels):
            # The same instant, the same meshes, every panel: `placed` is shared on purpose, so two panels cannot be
            # drawn from two different states. A body-mounted camera is placed by the body it declares as its parent,
            # and its `up` is carried through as that body's own axis — see `hardware.sensors.camera`.
            placed_camera = mount.pose() if row is None else _mount_pose(mount, pose[row])
            annotations = [view_caption(mount, lens), *(line if position == full_panel else close_line)]
            rendered.append(
                render_frame(
                    Scene(
                        placed=placed,
                        camera=Camera(
                            eye=placed_camera.eye,
                            lookat=placed_camera.lookat,
                            up=placed_camera.up,
                            width=args.width,
                            height=args.height,
                            lens=lens,
                        ),
                        annotations=annotations,
                    )
                )
            )
        for name in drawn_pads:
            # A pad panel is the sensor's own read, taken at this same instant: the colour frame the network makes of
            # the depth plane when the sheet gave it one, and the depth plane painted on a *stated* scale otherwise,
            # with the pad's own markers over either. `pad_colour`, `pad_depth`, `pad_markers` and `pad_flow` are the
            # tier's read protocol and the only things here that are not this tool's rasteriser — which is the point of
            # the panel (see `pad_panel`).
            sensor = env.scene[tactile_entity_name(name)]
            grid = sensor.cfg.grid()
            plane = pad_depth(sensor)
            colour = pad_colour(sensor)
            # The markers' own read, kept for the caption rather than drawn on the picture: how far a dot has been
            # carried is a number a reader can check, while a dot with a second dot where it used to be is a plot of one
            # (`pad_panel`). At this grid the motion is a fraction of a pixel, so the caption is the only place it reads.
            moved = pad_flow(sensor)
            furthest = float(np.abs(moved).max()) if len(moved) else 0.0
            # The grid's field of view, from the pixels it actually samples: `(width - 1) * pixel_size`, the span from
            # the first pixel's centre to the last. A pad panel that did not say this could be a 5 mm window on a 40 mm
            # gel — which is what the shipped sheet's first grid was, and it reads as a black panel rather than as a
            # narrow one (`docs/04-hardware` section 14.4).
            across = (plane.shape[1] - 1) * grid.pixel_size * 1e3
            # What the picture is, said in the one line it takes: a colour frame is the network's answer and has no
            # scale over it, and a depth plane is meters of indentation and has nothing else.
            painted = (
                "colour       Taccel n2rgb on the reference photograph   (a picture, not a plane: no scale)"
                if colour is not None
                else f"painted      {args.pad_scale_mm:.2f} mm = full scale   (saturated = deeper than that)"
            )
            captions = [
                f"pad {name}   {sensor.cfg.pad}   {plane.shape[1]}x{plane.shape[0]} px   {across:.2f} mm across",
                f"deepest      {float(plane.max()) * 1e3:8.4f} mm   (grid clip {grid.depth_clip * 1e3:.2f} mm)",
                f"camera       {grid.camera_level * 1e3:8.3f} mm above the face   furthest marker moved {furthest:7.4f} px",
                f"off rest     {100.0 * float((plane > 1e-6).mean()):8.2f} % of pixels",
                painted,
                *(close_line if name != drawn_pads[0] else line),
            ]
            # What the panel paints: the colour frame when the sheet gave this sensor a network, and the depth plane on
            # `--pad-scale-mm` when it did not. The plane is read either way, because the caption states the indentation
            # whichever picture is on the panel.
            picture = plane if colour is None else colour
            rendered.append(
                pad_panel(
                    picture,
                    args.pad_scale_mm * 1e-3,
                    (args.width, args.height),
                    captions,
                    markers=pad_markers(sensor),
                )
            )
        image = side_by_side(rendered) if len(rendered) > 1 else rendered[0]
        images.append(image)
        if frames_dir is not None:
            image.save(frames_dir / f"frame_{len(images) - 1:05d}.png")

    return images, episodes, grip, free_peak, blocked_peak, total_peak
