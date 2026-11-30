"""What the built environment is and what can be read back out of it.

``solver_stats`` reads the solver's own iteration and contact counts, ``report_plant`` prints what the *built* model
holds, and ``_Scene`` resolves the handles a press needs. The tool's own ``build`` stays in the face module, which is
where a test patches ``MoveCupEnv``.
"""

from __future__ import annotations

import numpy as np
import torch

from hardware.kinematics import finger_tool_point, quat_to_matrix
from tasks.move_cup.assets import CUP_RADIUS, CupSpawnMode, reference_cup_radius_at
from tasks.move_cup.env import MoveCupEnv

from tools.diag_grip_force_cycle import CloseEntry


def solver_stats(env: MoveCupEnv) -> dict[str, float]:
    """Reads the solver's own iteration and contact counts for the step that just ran.

    Both are *capacity* questions rather than accuracy ones, and each is a known way to make a contact solve depend on
    allocation order: a solve that stops on its iteration cap has a residual that depends on the order constraints were
    visited, and a contact budget that is being hit makes the result depend on which contacts fit. Neither is visible in
    the forces, which is why they are read from the solver rather than inferred from the trace.

    The manager is taken from the running simulation rather than from :mod:`deps`, because the symbol table's
    ``NewtonManager`` is the *base* class and the solver-specific methods (`_get_solver_convergence_steps`, `_solver`)
    live on the subclass ``MJWarpSolverCfg.class_type`` selects — which is what the simulation actually holds.

    Args:
        env: The environment.

    Returns:
        Whatever could be read, keyed ``niter_max``, ``niter_mean`` and ``ncon_max``. Missing keys mean the field is
        not available on this manager, which is reported rather than guessed at.
    """
    manager = env.sim.physics_manager
    out: dict[str, float] = {}
    convergence = getattr(manager, "_get_solver_convergence_steps", None)
    if callable(convergence):
        stats = convergence()
        out["niter_max"] = float(stats["max"])
        out["niter_mean"] = float(stats["mean"])
    data = getattr(getattr(manager, "_solver", None), "mjw_data", None)
    if data is not None and hasattr(data, "ncon"):
        values = _flat(data.ncon)
        if values.size:
            out["ncon_max"] = float(values.max())
    return out


def _flat(value: object) -> np.ndarray:
    """Returns a model quantity as a flat float array, whether it is a warp array or a scalar.

    Args:
        value: A warp array, a numpy array or a Python scalar.

    Returns:
        The values, flattened.
    """
    inner = value.numpy() if hasattr(value, "numpy") else value
    return np.asarray(inner, dtype=np.float64).reshape(-1)


def report_plant(env: MoveCupEnv) -> None:
    """Prints the contact and actuator parameters the *built* model holds.

    Args:
        env: The built environment.
    """
    from deps import NewtonManager

    robot = env.scene["robot"]
    finger_ids, finger_names = robot.find_joints(["panda_finger.*"], preserve_order=True)
    stiffness = robot.data.joint_stiffness.torch.reshape(env.num_envs, -1)[0, list(finger_ids)]
    damping = robot.data.joint_damping.torch.reshape(env.num_envs, -1)[0, list(finger_ids)]
    print(f"  finger joints    {list(finger_names)}")
    print(f"  joint stiffness  {[round(float(v), 4) for v in stiffness]} "
          f"damping {[round(float(v), 4) for v in damping]}")

    model = NewtonManager.get_model()
    labels = list(model.shape_label) if model.shape_label is not None else []
    for name in ("shape_material_ke", "shape_material_kd", "shape_material_mu", "shape_gap", "shape_margin"):
        if not hasattr(model, name):
            continue
        array = _flat(getattr(model, name))
        groups: dict[str, float] = {}
        for label, value in zip(labels, array, strict=False):
            key = "cup" if "Cup_" in label else "table" if "Table" in label else "jaw" if "finger" in label else "other"
            groups.setdefault(key, float(value))
        print(f"  {name:<17} cup={groups.get('cup')} table={groups.get('table')} jaw={groups.get('jaw')}")
    for name in ("soft_contact_ke", "soft_contact_kd", "soft_contact_mu", "soft_contact_restitution"):
        if hasattr(model, name):
            array = _flat(getattr(model, name))
            print(f"  {name:<17} {array.min():.6g} .. {array.max():.6g}")


class _Scene:
    """The handles the press needs, resolved once."""

    def __init__(self, env: MoveCupEnv) -> None:
        self.env = env
        self.robot = env.scene["robot"]
        self.tool = finger_tool_point(self.robot)
        self.finger_ids, _ = self.robot.find_joints(["panda_finger.*"], preserve_order=True)
        self.finger_body_ids, self.finger_body_names = self.robot.find_bodies(
            ["panda_leftfinger", "panda_rightfinger"], preserve_order=True
        )
        self.target_name = env.object_names[int(env.target_slot[0])]

    def entry(self, held: torch.Tensor) -> CloseEntry:
        """Reads where the jaws are relative to the object, at the instant the close begins.

        The closing axis comes from the two finger link origins, which are the points the tool point is the midpoint of,
        so there is no hand-frame convention to get wrong. Its **horizontal** projection is what the offsets use: the
        pads close in a plane, and the object's radius lives in it, so a tilt of the hand must not be allowed to enter
        through the vertical separation. See :class:`CloseEntry` for the measurement that forced that.

        The pads sit below and inboard of those origins, which is why the offsets are reported rather than converted
        into an expected radius: what this measures is *how the entry pose varies between presses*, and a constant pad
        offset cancels out of that comparison.

        Args:
            held: ``(7,)`` cup pose the approach left the object at.

        Returns:
            The close-entry geometry.
        """
        pose = self.robot.data.body_link_pose_w.torch.reshape(self.env.num_envs, -1, 7)
        origins = pose[:, list(self.finger_body_ids), :3][0]  # (2, 3)
        first, second = origins[0], origins[1]
        axis = second - first
        gap = float(torch.linalg.norm(axis))
        unit = axis / max(gap, 1e-9)
        relative = (held[:3].to(unit.dtype) - 0.5 * (first + second))
        flat = unit.clone()
        flat[2] = 0.0
        spread = torch.linalg.norm(flat)
        flat = flat / spread if float(spread) > 1e-6 else torch.tensor([1.0, 0.0, 0.0], dtype=unit.dtype, device=unit.device)
        along = float(torch.dot(relative, flat))
        across = float(relative[0] * flat[1] - relative[1] * flat[0])
        tilt = float(np.arcsin(np.clip(float(unit[2]), -1.0, 1.0)))
        height = float(relative[2])
        object_axis = quat_to_matrix(held[None, 3:7].to(unit.dtype))[0, :, 2]
        return CloseEntry(
            axis_offset=along,
            lateral_offset=abs(across),
            height=height,
            tilt=tilt,
            jaw_gap=gap,
            axis_world=(float(unit[0]), float(unit[1]), float(unit[2])),
            tilt_term=height * float(np.sin(tilt)),
            cup_tilt=float(torch.arccos(object_axis[2].clamp(-1.0, 1.0))),
            cup_lean=float(torch.dot(object_axis[:2], flat[:2])),
        )

    def jaw_force(self) -> float:
        """Largest jaw contact force magnitude this step [N]."""
        return float(env_jaw_max(self.env))

    def fingers(self) -> torch.Tensor:
        """Current finger joint positions [m]."""
        return self.robot.data.joint_pos.torch.reshape(self.env.num_envs, -1)[0, list(self.finger_ids)]
    def plate_radius(self) -> float:
        """Nominal radius of the object where the pads close [m]."""
        if CupSpawnMode(self.env.cfg.cup_spawn_mode) is CupSpawnMode.USD:
            return reference_cup_radius_at(float(self.env.cfg.grasp_z_offset))
        return CUP_RADIUS


def env_jaw_max(env: MoveCupEnv) -> float:
    """Largest jaw contact force magnitude across the jaws [N].

    Args:
        env: The environment.

    Returns:
        The largest magnitude [N].
    """
    return float(env.jaw_forces()[0].norm(dim=-1).max())
