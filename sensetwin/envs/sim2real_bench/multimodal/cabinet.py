"""Isolated D04 grip experiment. Preserve the object, layouts and evaluator."""

from dataclasses import replace

GRIP_VARIANTS = ("gap6", "blend", "ramp4")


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
