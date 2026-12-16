"""Isolated D04 grip experiment. Preserve the object, layouts and evaluator."""

from dataclasses import replace

GRIP_VARIANTS = (
    "gap6",
    "blend",
    "ramp4",
    "speed15",
    "pose28",
    "slew50",
    "relief",
    "hinge42",
    "tilt4",
    "taper",
    "glide96",
)


def limit_pull_increments(ctx, phases=("pull_73", "pull_96")):
    """Bound commanded joint increments in selected phases, with one factor for the entire arm."""
    arm = ctx.servo
    command = arm.command

    def bounded(position, rotation, half_width, **kwargs):
        if getattr(ctx, "phase", None) not in phases:
            return command(position, rotation, half_width, **kwargs)
        ids = arm.qids
        if len(ids) != 7:
            raise ValueError("Expected D04's seven FR3 joints")
        robot = arm.robot
        last = robot.data.joint_pos_target.torch[:, ids].clone()
        result = command(position, rotation, half_width, **kwargs)
        goal = robot.data.joint_pos_target.torch.clone()
        delta = goal[:, ids] - last
        magnitude = float(delta.abs().amax().item())
        # The servo bounds its IK step at 38 mrad, then adds arm lead.
        # Keep 50 mrad of travel per command including that lead.
        if magnitude > 0.05:
            goal[:, ids] = last + delta * (0.05 / magnitude)
            robot.set_joint_position_target(goal)
        return result

    arm.command = bounded


def smooth_pull_commands(ctx, ctrl, *, final_only=False):
    """Only filter commands, leaving original waypoint reach and dwell checks on the final goals."""
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp

    command = ctx.servo.command
    path = None
    targets = {"pull_96"} if final_only else {"pull_73", "pull_86", "pull_96"}
    # A 13-degree swing at a 240 mm radius spans 54 mm. A cubic profile
    # over 28 decisions peaks just below the original 3 mm/step cap.
    # The final 10-degree segment needs only 22 decisions at the same peak speed.
    duration = 22 if final_only else 28

    def synchronized(position, rotation, half_width, **kwargs):
        nonlocal path
        step = ctrl.phase_steps
        if getattr(ctx, "phase", None) in targets and step < duration - 1:
            if step == 0:
                start = ctx.servo.tool_pos()[0].detach().clone().reshape_as(position)
                hand = ctx.servo.hand_rot()[0].detach().cpu().numpy()
                path = ctx.phase, start, hand
            if path is None or path[0] != ctx.phase:
                raise ValueError("D04 pull did not begin at the first decision")
            _, start, hand = path
            # The wrist angle may change while transitioning. Use the current target.
            end = rotation.detach().cpu().numpy().reshape(3, 3)
            turn = Slerp([0, 1], Rotation.from_matrix(np.stack([hand, end])))
            u = (step + 1) / duration
            alpha = u * u * (3 - 2 * u)
            position = start + (position - start) * alpha
            rotation = rotation.new_tensor(turn(alpha).as_matrix()).reshape_as(rotation)
        return command(position, rotation, half_width, **kwargs)

    ctx.servo.command = synchronized


def hinge_pull(ctx, ctrl):
    """Track a circular handle path, finishing each pull before its original four-step hold."""
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp

    waypoints = {w.name: w for w in ctrl.wps}
    last = waypoints["pull_102"]
    if last.max_steps != 46 or last.dwell != 4:
        raise ValueError("Unexpected D04 pull timing")
    # Leave extra wrist clearance near the rim of the cabinet before ungripping.
    ctrl.wps[ctrl.wps.index(last)] = replace(last, pos=last.pos + np.array([0.0, 0.0, 0.004]))
    paths = {}
    angles = (48, 60, 73, 86, 96)
    for a, b in zip(angles, angles[1:]):
        prev, w = waypoints[f"pull_{a}"], waypoints[f"pull_{b}"]
        if w.max_steps != 46 or w.dwell != 4:
            raise ValueError("Unexpected D04 pull timing")
        # Recover the hinge from successive fixed handle positions and the signed sweep.
        start, end = np.asarray(prev.pos), np.asarray(w.pos)
        theta = np.deg2rad(b - a)
        chord = end - start
        pivot = (start + end) / 2 + np.array([-chord[1], chord[0], 0.0]) / (2 * np.tan(theta / 2))
        if abs(chord[2]) > 1e-6 or not 0.20 < np.linalg.norm(start - pivot) < 0.30:
            raise ValueError("Unexpected D04 handle arc")
        u = np.arange(1, 43) / 42
        alpha = u * u * (3 - 2 * u)
        positions = pivot + Rotation.from_euler("z", theta * alpha[:, None]).apply(start - pivot)
        orientations = Rotation.from_matrix(np.stack([p.rot.detach().cpu().numpy() for p in (prev, w)]))
        rotations = Slerp([0, 1], orientations)(alpha).as_matrix()
        paths[w.name] = (positions, rotations)
    command = ctx.servo.command

    def follow(position, rotation, half_width, **kwargs):
        step = ctrl.phase_steps
        if ctx.phase in paths and step < 41:
            positions, rotations = paths[ctx.phase]
            position = position.new_tensor(positions[step]).reshape_as(position)
            rotation = rotation.new_tensor(rotations[step]).reshape_as(rotation)
        return command(position, rotation, half_width, **kwargs)

    ctx.servo.command = follow


def clear_backplate(ctx, ctrl, *, transient=False):
    """Tilt the wrist away from the backplate around the horizontal axis along the door."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    cabinet = ctx.scene["cabinet"]
    idx = list(cabinet.body_names).index("Case")
    base = Rotation.from_quat(cabinet.data.body_link_pose_w.torch[0, idx, 3:].cpu().numpy())
    for i, w in enumerate(ctrl.wps):
        if not w.name.startswith("pull_"):
            continue
        deg = int(w.name.split("_")[1])
        if deg <= 36:
            continue
        # At a 90 mm lever arm a four-degree roll gives about 6 mm of extra clearance.
        leaf = base * Rotation.from_euler("z", deg, degrees=True)
        if transient:
            if deg < 60:
                continue
            if w.max_steps != 46 or w.dwell != 4:
                raise ValueError("Unexpected D04 pull timing")
            step = np.arange(46)
            if deg == 60:
                u = np.clip((step - 23) / 18, 0.0, 1.0)
            elif deg == 96:
                u = np.clip((41 - step) / 24, 0.0, 1.0)
            else:
                u = np.full(46, 0.0 if deg == 102 else 1.0)
            rest = 0.0 if deg == 60 else 0.5
            # Delay until the 60 degree entry has settled, then unload the
            # wrist after the 96 degree transition, retaining 0.5 degree for clearance.
            amounts = rest + (4.0 - rest) * (u * u * (3.0 - 2.0 * u))
            tilt = Rotation.from_euler("y", -amounts[:, None], degrees=True)
            delta = (leaf * tilt * leaf.inv()).as_matrix()
            rotations = w.rot.new_tensor(delta) @ w.rot

            def eased(ctx, values=rotations):
                return values[min(ctrl.phase_steps, len(values) - 1)]

            ctrl.wps[i] = replace(w, rot=eased)
            continue
        tilt = Rotation.from_euler("y", -min(4.0, (deg - 36) / 6), degrees=True)
        delta = (leaf * tilt * leaf.inv()).as_matrix()
        ctrl.wps[i] = replace(w, rot=w.rot.new_tensor(delta) @ w.rot)


def apply_grip_pilot(task, variant):
    if task.task_id != "3d_04_cabinet_door_place":
        raise ValueError("Grip experiment applies only to D04")
    factory = task.controller_factory

    def controller(ctx):
        ctrl = factory(ctx)
        phases = {"pinch_bar", *(f"pull_{a}" for a in (12, 24, 36, 48, 60, 73, 86, 96, 102))}
        selected = [w for w in ctrl.wps if w.name in phases]
        if {w.name for w in selected} != phases or any(w.width != 0.0002 for w in selected):
            raise ValueError("Unexpected current cabinet waypoints")
        # Width is half the gap. The recorded thin side spans about 8 mm.
        # Keep the arm path, original dwell, release and block commands.
        if variant == "gap6":
            ctrl.wps[:] = [replace(w, width=0.003) if w.name in phases else w for w in ctrl.wps]
        elif variant in ("tilt4", "taper", "glide96"):
            clear_backplate(ctx, ctrl, transient=variant != "tilt4")
            if variant == "glide96":
                smooth_pull_commands(ctx, ctrl, final_only=True)
        elif variant == "hinge42":
            hinge_pull(ctx, ctrl)
        elif variant == "relief":
            # The full-length gap6 grasp unloaded the 73-degree entry but
            # lost camera clearance. Restore the original squeeze before 86.
            for i, w in enumerate(ctrl.wps):
                if w.name not in ("pull_60", "pull_73"):
                    continue
                if w.max_steps != 46 or w.dwell != 4:
                    raise ValueError("Unexpected D04 pull timing")

                def grip(ctx, phase=w.name):
                    step = ctrl.phase_steps
                    # Smoothly unload during the 60-degree hold, then restore
                    # the grip after the next transition. Use only the phase clock.
                    u = (step - 29) / 12 if phase == "pull_60" else (22 - step) / 12
                    u = min(1.0, max(0.0, u))
                    return 0.0002 + 0.0028 * (u * u * (3 - 2 * u))

                ctrl.wps[i] = replace(w, width=grip)
            limit_pull_increments(ctx, phases=("pull_96",))
        elif variant == "slew50":
            limit_pull_increments(ctx)
        elif variant == "pose28":
            smooth_pull_commands(ctx, ctrl)
        elif variant == "speed15":
            # The original has one-step load spikes when entering the 73 and
            # 96 degree pulls. Isolate translation from grip and attitude.
            targets = {"pull_73", "pull_96"}
            if any(w.speed != 0.003 for w in selected if w.name in targets):
                raise ValueError("Unexpected D04 translation cap")
            ctrl.wps[:] = [replace(w, speed=0.0015) if w.name in targets else w for w in ctrl.wps]
        elif variant in ("blend", "ramp4"):
            # Smooth the orientation step at the start of each late pull.
            # Cartesian targets, original jaw settings, dwell and deadlines stay fixed.
            from scipy.spatial.transform import Rotation, Slerp
            import numpy as np

            original = tuple(ctrl.wps)
            # The original maximal load spikes coincide with entry into the
            # 73 and 96 degree phases. Limit only those discontinuities in ramp4.
            targets = {"pull_48", "pull_60", "pull_73", "pull_86", "pull_96", "pull_102"}
            alpha = np.linspace(0.0, 1.0, 18)
            if variant == "ramp4":
                targets = {"pull_73", "pull_96"}
                alpha = np.arange(1, 5) / 4
            for i, w in enumerate(original):
                if w.name not in targets:
                    continue
                matrices = np.stack([v.rot.detach().cpu().numpy() for v in original[i - 1 : i + 1]])
                interp = Slerp([0.0, 1.0], Rotation.from_matrix(matrices))
                rotations = w.rot.new_tensor(interp(alpha).as_matrix())

                def target(ctx, values=rotations):
                    return values[min(ctrl.phase_steps, len(values) - 1)]

                ctrl.wps[i] = replace(w, rot=target)
        else:
            raise ValueError("Unknown grip pilot")
        return ctrl

    task.controller_factory = controller
