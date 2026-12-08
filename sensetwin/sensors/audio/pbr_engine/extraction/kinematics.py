"""Joint, keyway, beam and articulation kinematics."""
from __future__ import annotations

import ast
import csv
import json
import math
import numpy as np
from numbers import Real

from ..core.observation import DiscreteStrikeEvent


def _joint_linear_velocity(velocity, unit, radius):
    if not isinstance(radius, Real) or not math.isfinite(radius) or radius <= 0:
        raise ValueError("Joint radius must be positive and finite")
    if unit == "rad/s":
        return velocity*radius
    if unit == "m/s":
        return velocity
    raise ValueError(f"Unknown joint velocity unit {unit!r}")

def _keyway_kinematics(trace_path, meta, times, linear, radius, reach, socket, mass):
    """Resolve surface travel and the available work when a gripper lets go."""
    speed = linear.copy()
    available = np.full(len(times), np.inf)
    rotation_speed = np.zeros_like(speed)
    if trace_path is None or socket is None or not meta.get("fps") or "first_row" not in meta:
        return speed, rotation_speed, available
    from scipy.spatial.transform import Rotation
    rows = json.loads(trace_path.read_bytes())
    previous = None
    kinetic = 0.
    for k, t in enumerate(times):
        index = int(meta["first_row"]) + math.floor(t*meta["fps"] + 1.e-9)
        row = rows[index] if isinstance(rows, list) and 0 <= index < len(rows) else {}
        pose = np.asarray(row.get("peg_pose", []) if isinstance(row, dict) else [], dtype=float).ravel()
        if pose.size != 7 or not np.all(np.isfinite(pose)) or np.linalg.norm(pose[3:]) == 0.:
            previous = None
            kinetic = 0.
            continue
        orientation = Rotation.from_quat(pose[3:])
        # The fixture origin can lie below the bore. Horizontal distance
        # alone suffices to reject contact while still at the pickup cradle.
        if np.linalg.norm(pose[:2] - socket[:2]) > reach:
            speed[k] = 0.
            kinetic = 0.
        elif previous is not None:
            dt = t-times[k-1]
            delta = pose[:3]-previous[:3]
            angular = (Rotation.from_quat(previous[3:]).inv()*orientation).as_rotvec()/dt
            omega = np.linalg.norm(angular)
            # The depth sidecar may already include rotation. When the measured
            # angular motion dominates, use its direction in body coordinates.
            if radius*omega > abs(linear[k]):
                speed[k] = math.copysign(radius*omega, angular[np.argmax(abs(angular))])
            # Upper bound the rotating key's inertia by its bounding radius.
            next_kinetic = .5*mass*(np.dot(delta, delta)/dt**2 + (reach*omega)**2)
            jaws = np.asarray(row.get("jaw_force_n", []))
            if jaws.size and np.any(jaws > 0.):
                rotation_speed[k] = radius*omega
            if jaws.size and np.all(jaws == 0.):
                available[k] = max(0., kinetic-next_kinetic-mass*9.81*delta[2])/dt
            kinetic = next_kinetic
        previous = pose
    return speed, rotation_speed, available

def _drawer_stops(times, velocity, mass, limits, positions=None, initial=0., tolerance=0.):
    if not len(times):
        return []
    dt = np.diff(times, prepend=times[0])
    if positions is None:
        positions = initial + np.cumsum(dt*velocity)
        # A held velocity packet leaves its transition time uncertain by one
        # frame. Accumulate independent quadrature errors from those changes.
        uncertainty = np.sqrt(np.cumsum((dt*np.diff(velocity, prepend=velocity[0]))**2))
    else:
        uncertainty = np.zeros_like(times)
    events = []
    for k in range(1, len(times)):
        before, now = velocity[k-1:k+1]
        if not (abs(before) > .0012 and (abs(now) <= .0012 or before*now < 0)):
            continue
        reach = abs(before)*dt[k] + tolerance + uncertainty[k]
        if limits is not None and abs(positions[k] - limits[int(before>0)]) > reach:
            continue
        # Only the incoming speed arrested on this step can supply stop work.
        approach = abs(before) if before*now < 0 else abs(before-now)
        events.append(DiscreteStrikeEvent(float(times[k]), .5*mass*approach**2,
                                          approach, event_role="drawer_stop"))
    return events

def _native_articulation(path, body, times, source_sha, video_sha):
    """Read delivery-clock joint and solver channels, verifying the capture identity."""
    if path is None or not path.is_file():
        return {}, None
    with np.load(path, allow_pickle=False) as capture:
        meta = json.loads(str(capture["meta"].item()))
        if not (video_sha and video_sha == meta.get("video_sha256")
                and (not source_sha or source_sha == meta.get("source_sha256"))):
            return {}, None
        fps = float(meta["fps"])
        state = capture["observation__privileged.scene_state"]
        joints = capture[f"scene__{body}__joint_position"]
        if not math.isfinite(fps) or fps <= 0 or len(state) != len(joints):
            raise ValueError("Invalid native articulation clock")
        # Round only clock representation error at an exact frame boundary.
        frame = np.floor(times*fps + 1.e-9).astype(int)
        if np.any(frame < 0) or np.any(frame >= len(state)):
            raise ValueError("Driver outside native capture window")
        physics = meta["physics"]
        names = physics.get("state_channels", physics.get("metric_fields", {}))
        channels = {name: state[frame, idx] for name, idx in names.items()}
        if joints.ndim != 2 or not np.all(np.isfinite(joints[frame])) or any(
                not np.all(np.isfinite(data)) for data in channels.values()):
            raise ValueError("Non-finite or invalid native joint/contact measurements")
        if "joint_names" in meta:
            channels["joint_names"] = tuple(meta["joint_names"])
        return channels, joints[frame]

def _motion_coordinate(evidence, field):
    path = evidence.get("motion_csv")
    if path:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            frames = list(csv.DictReader(stream))
    elif evidence.get("motion_json"):
        frames = json.loads(evidence["motion_json"].read_bytes()).get("frames", [])
    else:
        frames = []
    if not frames or field not in frames[0]:
        return np.empty(0), np.empty(0)
    clock = np.array([float(f["time_s"]) for f in frames])
    coordinate = np.array([float(f[field]) for f in frames])
    if not np.all(np.isfinite(coordinate)) or not np.all(np.isfinite(clock)) or np.any(np.diff(clock) <= 0):
        raise ValueError("Invalid motion coordinate or clock")
    return clock, coordinate

def _beam_parameters(protocol):
    """Read the free span and section from the recorded simulator model."""
    dims = protocol.get("beam_dims_m")
    if isinstance(dims, (list, tuple)) and len(dims) == 3 and all(isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x) and x > 0 for x in dims):
        damping = protocol.get("beam_damping_ns_m")
        if isinstance(damping, bool) or not isinstance(damping, (int, float)) or not math.isfinite(damping) or damping < 0:
            damping = None
        return tuple(float(x) for x in dims), (float(damping) if damping is not None else None)
    sources = protocol.get("protocol_source")
    if not isinstance(sources, dict):
        return None, None
    for source in sources.values():
        if not isinstance(source, str) or "THICKNESS" not in source or "EI" not in source:
            continue
        try:
            nodes = ast.parse(source).body
        except SyntaxError:
            continue
        values = {
            target.id: float(node.value.value)
            for node in nodes
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and not isinstance(node.value.value, bool)
            and isinstance(node.value.value, (int, float))
            and math.isfinite(node.value.value)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        dims = tuple(values.get(key, 0.0) for key in ("L", "WIDTH", "THICKNESS"))
        if all(math.isfinite(x) and x > 0 for x in dims):
            for call in (node for root in nodes for node in ast.walk(root) if isinstance(node, ast.Call)):
                callee = ""
                if isinstance(call.func, ast.Attribute):
                    callee = call.func.attr.lower()
                elif isinstance(call.func, ast.Name):
                    callee = call.func.id.lower()
                if not any(tok in callee for tok in ("drive", "joint", "prismatic", "bend")):
                    continue
                linear_bend = any(isinstance(arg, ast.Constant) and arg.value == "linear" for arg in call.args)
                if linear_bend:
                    for kw in call.keywords:
                        if (kw.arg == "damping" and isinstance(kw.value, ast.Constant)
                                and not isinstance(kw.value.value, bool)
                                and isinstance(kw.value.value, (float, int))
                                and math.isfinite(kw.value.value)):
                            return dims, max(0.0, float(kw.value.value))
            return dims, None
    return None, None
