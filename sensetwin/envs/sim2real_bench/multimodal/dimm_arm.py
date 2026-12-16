"""Current O02 socket with a driven FR3 carrying the original parallel contact pads.

Run in the pinned MuJoCo 3.3.7 worker. Only the reset sets qpos. All subsequent
motion is integrated, including the arm, two slide axes, DIMM and both latches.
"""

from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
import mujoco as mj
import plant

HZ = 4000
R = np.diag([1.0, -1.0, -1.0])
OFFSET = 0.148
ARM_Q = slice(17, 26)
ARM_V = slice(16, 25)


def fmt(values):
    return " ".join("%.15g" % x for x in values)


def assemble(p, arm_path):
    """Keep the socket, passive interactions, gravity and scoring coordinates in native SI."""
    root = ET.fromstring(plant.xml(p))
    source = ET.parse(arm_path).getroot()
    w = root.find("worldbody")
    arm = source.find(".//body[@name='fr3_link0']")
    arm.set("pos", "0 .4 .004")
    arm.set("quat", fmt([np.sqrt(0.5), 0.0, 0.0, -np.sqrt(0.5)]))
    mount = arm.find(".//body[@name='base']")
    # Replace the two prescribed Cartesian carriages by independent finger slides
    # at the flange. Lump each FR3 finger linkage's moving mass onto its slide.
    finger_mass = {}
    for side, prefix in ((-1, "left"), (1, "right")):
        bodies = [b for b in mount.iter("body") if b.get("name").startswith(prefix + "_")]
        finger_mass[side] = sum(
            float(b.find("inertial").get("mass")) for b in bodies if b.find("inertial") is not None
        )
        if not 0.05 < finger_mass[side] < 0.08:
            raise ValueError("Unexpected FR3 moving finger mass")
    for b in mount.findall("body"):
        mount.remove(b)
    for body in arm.iter("body"):
        body.set("gravcomp", "0")
    meshes = set()
    for g in arm.iter("geom"):
        g.set("contype", "4")
        g.set("conaffinity", "3")
        if g.get("mesh"):
            meshes.add(g.get("mesh"))
    for j in arm.iter("joint"):
        # O02 uses degrees in MJCF, unlike the FR3 input.
        j.set("range", fmt(np.rad2deg(np.fromstring(j.get("range"), sep=" "))))
    asset = ET.SubElement(root, "asset")
    for mesh in source.find("asset"):
        if mesh.get("name") in meshes:
            asset.append(mesh)
    for side in (-1, 1):
        jaw = w.find("body[@name='jaw%d']" % side)
        w.remove(jaw)
        for x in jaw.findall("joint"):
            jaw.remove(x)
        jaw.set("pos", fmt([0.0, 0.0, OFFSET]))
        jaw.set("quat", "0 1 0 0")
        jaw.set("gravcomp", "0")
        mass = finger_mass[side]
        # Finger carriage inertia approximated by a 16 x 6 x 76 mm beam.
        lengths = np.array([0.016, 0.006, 0.076])
        inertia = mass * (np.dot(lengths, lengths) - lengths**2) / 12
        jaw.find("inertial").attrib.update(mass=str(mass), pos="0 0 .039", diaginertia=fmt(inertia))
        ET.SubElement(
            jaw,
            "joint",
            name="slide%d" % side,
            type="slide",
            axis=fmt([0, side, 0]),
            range=".001 .0435",
            damping="1",
        )
        ET.SubElement(
            jaw,
            "geom",
            name="stem%d" % side,
            type="box",
            size=".008 .001 .026",
            pos="0 0 .0467",
            contype="4",
            conaffinity="3",
            rgba=".16 .19 .21 1",
        )
        mount.append(jaw)
    w.append(arm)
    actuators = ET.SubElement(root, "actuator")
    for i, key in enumerate([f"J{j}" for j in range(1, 8)] + ["slide-1", "slide1"]):
        cap = 87 if i < 4 else 12 if i < 7 else 40
        ET.SubElement(actuators, "motor", joint=key, ctrllimited="true", ctrlrange=fmt([-cap, cap]))
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if (
        (m.nq, m.nv, m.nu) != (26, 25, 9)
        or m.joint("J1").qposadr[0] != ARM_Q.start
        or m.joint("slide1").qposadr[0] != 25
    ):
        raise ValueError("Unexpected DIMM arm layout")
    return m


def schedule(case):
    # Derive commands from the locked teacher. No recorded object or arm states are inputs.
    t = plant.Trial(plant.scene(case))
    t.run(plant.BEGIN)
    t.align(t.p["dx"], t.p["dy"])
    goal = 4.979 + t.p["dz"]
    while t.n < plant.MAX_RELEASE and t.z > goal + 1e-7:
        t.feed(min(3.5, (t.z - goal) * 100))
    for _ in range(6):
        t.feed(0.0)
    t.release(True)
    if not t.evaluate()["passed"]:
        raise ValueError("Current O02 teacher failed")
    return t


def plan(m, cmd):
    """Solve IK on a separate planning state, then interpolate joint references at physics rate."""
    d = mj.MjData(m)
    q = d.qpos[17:24]
    q[:] = [0.0, -0.38, 0.0, -2.25, 0.0, 1.9, -0.77]
    base = m.body("base").id
    J = np.zeros((6, m.nv))
    eye = np.eye(6)
    times = np.unique(np.r_[np.arange(0, len(cmd), 20), len(cmd) - 1])
    waypoints = []
    for tick in times:
        goal = cmd[tick, :3] * 0.001 + np.array([0.0, 0.0, 0.024 + OFFSET])
        for _ in range(100):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            diff = goal - d.xpos[base]
            delta = Rotation.from_matrix(R @ d.xmat[base].reshape(3, 3).T).as_rotvec()
            if max(np.linalg.norm(diff), np.linalg.norm(delta)) < 1e-10:
                break
            mj.mj_jacBody(m, d, J[:3], J[3:], base)
            A = J[:, 16:23]
            u = A.T @ np.linalg.solve(A @ A.T + 1e-6 * eye, np.r_[diff, delta])
            q[:] += u / max(1.0, abs(u).max() / 0.1)
        else:
            raise ValueError(f"FK mismatch at {tick}")
        waypoints.append(q.copy())
    path = CubicSpline(times / HZ, waypoints, bc_type="clamped")
    t = np.arange(len(cmd)) / HZ
    target = path(t)
    limits = m.jnt_range[[m.joint(f"J{i+1}").id for i in range(7)]]
    if np.any((target < limits[:, 0]) | (target > limits[:, 1])):
        raise ValueError(f"FR3 joint limits {target.min(0)} {target.max(0)}")
    fingers = np.repeat((cmd[:, 3] * 0.0005 + 0.001)[:, None], 2, axis=1)
    velocity = np.gradient(fingers, 1 / HZ, axis=0)
    ref = np.c_[target, fingers]
    vel = np.c_[path(t, 1), velocity]
    acc = np.c_[path(t, 2), np.gradient(velocity, 1 / HZ, axis=0)]
    return ref, vel, acc


def pose_sample(d, jaw, k, entry, gap):
    # The original 39-column scorer requires pre-integration poses, then contact forces from this tick.
    left, right = d.xpos[jaw]
    x, y, z = (left + right) * 500
    entry[:4] = k / HZ, x, z - 24, gap
    entry[4:7] = d.xpos[1]
    entry[7:11] = d.xquat[1]
    entry[11:13] = np.rad2deg(d.qpos[7:9])
    entry[13:15] = 1000 * entry[6] + np.array([-60.0, 60.0]) * d.xmat[1, 6]
    entry[25] = 99
    entry[27:35] = 1000 * (d.qpos[9:17] if d.qpos.size == 26 else d.qpos[15:23])
    entry[38] = y


def load_sample(m, d, k, entry, names, env, wrench, pad_rows, arm_contacts):
    for i, c in enumerate(d.contact):
        a, b = c.geom
        if env[a] == 4 or env[b] == 4:
            pair = names[a] + "/" + names[b]
            arm_contacts[pair] = arm_contacts.get(pair, 0) + 1
        g = a if env[a] == 2 else b
        name = names[g]
        mj.mj_contactForce(m, d, i, wrench)
        normal = wrench[0]
        entry[23] = max(entry[23], -c.dist * 1000)
        axial = wrench[:3] @ c.frame[2:9:3]
        sign = 1 if env[b] == 1 else -1
        if name.startswith("bank"):
            entry[35] += normal
            entry[36] += sign * axial
        elif name.startswith("pad"):
            pad = 0 if name == "pad-1" else 1
            entry[37] -= sign * axial
            entry[15 + pad] += normal
            if normal > 0:
                local = d.geom_xmat[g].reshape(3, 3).T @ (c.pos - d.geom_xpos[g])
                pad_rows.append((k, pad, local[0] * 1000, local[2] * 1000, normal))
        elif name in ("bedL", "Lfoot"):
            entry[17] += normal * abs(c.frame[2])
        elif name in ("bedR", "Rfoot"):
            entry[18] += normal * abs(c.frame[2])
        elif name == "key":
            entry[19] += normal
        elif name == "obstruction":
            entry[20] += normal
        elif name.startswith(("rail", "end")):
            entry[21] += normal
        elif name[1:] == "tooth":
            entry[22] += normal
    entry[24] = entry[17:22].sum() + max(0.0, entry[36])


def integrate(m, teacher, plan_data, arm_rate=400.0, finger_rate=1800.0):
    """Inertia feedforward plus critically damped error feedback, with torque and force caps."""
    ref, vel, acc = plan_data
    d = mj.MjData(m)
    d.qpos[7:9] = np.deg2rad(24.0)
    d.qpos[ARM_Q] = ref[0]
    rate = np.r_[[arm_rate] * 7, [finger_rate] * 2]
    acc_goal = np.zeros(m.nv)
    effort = np.zeros(m.nv)
    states = np.empty((len(ref), m.nq))
    speeds = np.empty((len(ref), m.nv))
    commands = np.empty_like(ref)
    arm_contacts = {}
    trace = np.zeros_like(teacher.a)
    names = [m.geom(i).name for i in range(m.ngeom)]
    env = m.geom_contype
    jaw = [m.body("jaw-1").id, m.body("jaw1").id]
    wrench = np.empty(6)
    pad_rows = []
    for k, entry in enumerate(trace):
        states[k] = d.qpos
        speeds[k] = d.qvel
        mj.mj_step1(m, d)
        # Same passive hinge law as depth-v4-1/step.cpp.
        for side in range(2):
            d.qfrc_applied[6 + side] = teacher.k[side] * np.tanh(
                (d.qpos[7 + side] - teacher.k[side + 2]) / 0.035
            )
        acc_goal[ARM_V] = acc[k] + rate**2 * (ref[k] - d.qpos[ARM_Q]) + 2 * rate * (vel[k] - d.qvel[ARM_V])
        mj.mj_mulM(m, d, effort, acc_goal)
        torque = effort[ARM_V] + d.qfrc_bias[ARM_V] - d.qfrc_passive[ARM_V]
        d.ctrl[:] = np.clip(torque, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
        commands[k] = d.ctrl
        pose_sample(d, jaw, k, entry, (d.qpos[24] + d.qpos[25] - 0.002) * 1000)
        mj.mj_step2(m, d)
        load_sample(m, d, k, entry, names, env, wrench, pad_rows, arm_contacts)
    if any(w.number for w in d.warning) or abs(d.time - len(ref) / HZ) > 1e-8:
        raise ValueError("Simulator warning or clock drift")
    # Call the original scoring path, including the release-tail check and local offsets.
    score = plant.Trial(teacher.p)
    score.a = trace
    score.n = len(trace)
    metrics = score.evaluate()
    return (
        dict(
            trace=trace,
            state=states,
            velocity=speeds,
            reference=ref,
            actuation=commands,
            contacts=np.asarray(pad_rows).reshape(-1, 5),
        ),
        metrics,
        arm_contacts,
    )


def verify_score_extraction(teacher):
    """Recompute the 39 scored columns on the unmodified native fixture and compare with step.cpp."""
    import math

    test = plant.Trial(teacher.p)
    m, d = test.m, test.d
    names = [m.geom(i).name for i in range(m.ngeom)]
    jaw = [m.body("jaw-1").id, m.body("jaw1").id]
    samples = np.zeros_like(teacher.a)
    wrench = np.empty(6)
    x, y, z, g = teacher.cmd.T
    targets = np.column_stack((x, y - g / 2 - 1, z + 24, x, y + g / 2 + 1, z + 24)) * 0.001
    for k, u in enumerate(targets):
        d.qpos[9:15] = u
        d.qvel[8:14] = 0.0 if not k else (u - targets[k - 1]) * HZ
        for j in range(2):
            d.qfrc_applied[6 + j] = test.k[j] * math.tanh((d.qpos[7 + j] - test.k[2 + j]) / 0.035)
        mj.mj_step1(m, d)
        pose_sample(d, jaw, k, samples[k], (u[4] - u[1] - 0.002) * 1000)
        mj.mj_step2(m, d)
        load_sample(m, d, k, samples[k], names, m.geom_contype, wrench, [], {})
    residual = np.abs(samples - teacher.a).max(axis=0)
    if not np.all(np.isfinite(residual)) or residual.max() > 1e-8:
        raise ValueError(f"DIMM score extraction differs from native trace: {residual}")
    return residual.tolist()


def audit_torques(m, teacher, trace):
    """A second integration consumes the reset and applied torques only, with no arm targets."""
    d = mj.MjData(m)
    d.qpos[:] = trace["state"][0]
    d.qvel[:] = trace["velocity"][0]
    error = np.zeros(2)
    for k, torque in enumerate(trace["actuation"]):
        error = np.maximum(
            error, [abs(d.qpos - trace["state"][k]).max(), abs(d.qvel - trace["velocity"][k]).max()]
        )
        for j in range(2):
            d.qfrc_applied[6 + j] = teacher.k[j] * np.tanh((d.qpos[7 + j] - teacher.k[2 + j]) / 0.035)
        d.ctrl[:] = torque
        mj.mj_step(m, d)
    if not np.isfinite(error).all() or max(error) > 1e-9 or any(w.number for w in d.warning):
        raise ValueError(f"DIMM torque replay diverged: {error}")
    return error.tolist()


def produce(case, folder):
    import json
    import hashlib

    if not 0 <= case < plant.TRAIN or mj.__version__ != "3.3.7":
        raise ValueError("Only the current O02 training-design pilot is supported")
    arm = plant.ROOT.parents[1] / "arm-t01-t05/fr3.xml"
    teacher = schedule(case)
    residuals = verify_score_extraction(teacher)
    model = assemble(teacher.p, arm)
    command_plan = plan(model, teacher.cmd)
    arrays, score, extra = integrate(model, teacher, command_plan)
    arrays["teacher_cmd"] = teacher.cmd
    arrays["teacher_trace"] = teacher.a
    arrays["reference_vel"] = command_plan[1]
    arrays["reference_acc"] = command_plan[2]
    proof = audit_torques(model, teacher, arrays)
    arrays["ticks"] = np.arange(len(teacher.cmd) * 30 // HZ + 1) * HZ // 30
    with (folder / "arm.npz").open("xb") as h:
        np.savez_compressed(h, **arrays)
    evidence = dict(
        passed=bool(score["passed"] and not extra),
        version="depth-v4-1",
        arm_pilot="fr3-dimm",
        case=case,
        scene=teacher.p,
        native_score=score,
        unintended_contacts=extra,
        scoring_columns=plant.validate.COLS,
        reference_max_error_by_column=residuals,
        replay_max_error=proof,
        ticks=len(teacher.cmd),
        hz=HZ,
        arm_model_sha256=hashlib.sha256(arm.read_bytes()).hexdigest(),
        worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        solver=mj.__version__,
        peak_effort=np.abs(arrays["actuation"]).max(axis=0).tolist(),
        controller=dict(
            arm_rate=400.0, finger_rate=1800.0, effort_limits=model.actuator_ctrlrange[:, 1].tolist()
        ),
    )
    (folder / "metrics.json").write_text(json.dumps(evidence, allow_nan=False, indent=2), encoding="utf8")
    print("FR3 parallel tool", case, evidence["passed"], proof, flush=True)


def visualize(case, source, dest):
    from aligned import LabView
    from rose import prepare_lab, render
    from rig import FOV, WRIST_FOV, lab_pose
    from fr3_camera import verify_housing, wrist as wrist_pose

    with np.load(source, allow_pickle=False) as z:
        states = z["state"]
        ticks = z["ticks"][:-1]
        scored = z["trace"]
    if mj.__version__ != "3.3.7" or not 0 <= case < plant.TRAIN:
        raise ValueError("Unexpected DIMM replay environment")
    m = assemble(plant.scene(case), plant.ROOT.parents[1] / "arm-t01-t05/fr3.xml")
    d = mj.MjData(m)
    prepare_lab(m, "O02")
    for i in range(m.ngeom):
        g = m.geom(i)
        body = m.body(g.bodyid[0]).name
        if body == "memory":
            g.rgba[:3] = [0.13, 0.42, 0.25] if not g.name.startswith("ic") else [0.1, 0.14, 0.15]
        elif body.startswith("fr3_link"):
            g.rgba[:3] = [0.81, 0.82, 0.8]
        elif body.startswith("latch"):
            g.rgba[:3] = [0.82, 0.76, 0.55]
        elif body.startswith(("jaw", "base")):
            g.rgba[:3] = [0.12, 0.14, 0.17]
        else:
            g.rgba[:3] = [0.36, 0.4, 0.46]
    fixed = np.eye(4)
    fixed[:2, :2] = [[0, -1], [1, 0]]
    fixed[0, 3] = 0.4
    verify_housing(m, mj)
    fov = [FOV, WRIST_FOV]
    images, depths, poses, hand = [], [], [], []
    tool = m.body("base").id
    with mj.Renderer(m, height=224, width=224, max_geom=3000) as renderer:
        view = LabView(renderer, fixed)
        for tick in ticks:
            d.qpos[:] = states[tick]
            mj.mj_forward(m, d)
            if not np.array_equal(d.xpos[1], scored[tick, 4:7]) or not np.array_equal(
                d.xquat[1], scored[tick, 7:11]
            ):
                raise ValueError("Rendered board differs from coupled simulation")
            p, A = d.xpos[tool], d.xmat[tool].reshape(3, 3)
            wrist = wrist_pose(p, A)
            cameras = [lab_pose(), fixed @ wrist]
            pairs = [render(view, m, d, c, f) for c, f in zip(cameras, fov)]
            images.append(np.stack([v[0] for v in pairs]))
            depths.append(np.stack([v[1] for v in pairs]))
            poses.append(cameras)
            hand.append(np.c_[A, p])
    with dest.open("xb") as h:
        np.savez_compressed(
            h, rgb=images, depth_mm=depths, T=poses, hand=hand, fov=fov, ticks=ticks, lab_from_native=fixed
        )


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "simulate":
        produce(int(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "render":
        visualize(int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        raise ValueError("Unknown DIMM operation")
