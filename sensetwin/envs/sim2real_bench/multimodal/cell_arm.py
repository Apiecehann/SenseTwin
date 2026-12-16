"""O05 retry-v1, one continuous 4 kHz dual-PiPER press and retry.
The original free-finger trajectories are expert setpoints only.
"""

import hashlib, json
from scipy.interpolate import CubicSpline
import os, sys
import numpy as np
from scipy.spatial.transform import Rotation as R
import mujoco as mj
import xml.etree.ElementTree as ET
from pathlib import Path
import batch as b

if mj.__version__ != "3.12.0" or np.__version__ != "1.26.4" or b.CFG != (14.0, 0.0, 14.95, 2.7):
    raise ValueError("Unexpected O05 runtime or controller")

team = Path(os.environ["SENSETWIN_TASK_ROOT"]) / "team"
sys.path.insert(0, str(team / "piper"))
import inverse

scene, act, index, _ = next(b.schedule("train"))
p = b.draw(scene)
SPLIT = 13041
N = 24642
HZ = 4000
TICKS = np.arange(N * 30 // HZ) * HZ // 30
CAP = np.tile([30.0, 30.0, 22.0, 8.0, 8.0, 8.0, 10.0, 10.0], 2)
FREQ = np.tile([1000.0] * 6 + [1600.0] * 2, 2)
PADS = ("Lf0grip_pad", "Lf1grip_pad", "f1grip_pad", "f0grip_pad")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance():
    files = [
        *(b.P.glob("*")),
        team / "piper/T08/scene.xml",
        team / "piper/inverse.py",
        *(team / "tasks/D06/piper-neote").rglob("*"),
    ]
    return {
        f.relative_to(team.parent).as_posix(): digest(f)
        for f in files
        if f.is_file() and f.suffix not in (".pyc", ".so")
    }


def targets(u, j, sign):
    k = 14 * (1 - j)
    # O05 native finger frame has its origin 6.3 mm distal to the
    # symmetric pad center. The support wrist is rolled 180 degrees.
    r = R.from_quat(u[:, [k + 4, k + 5, k + 6, k + 3]]).as_matrix()
    tcp = (u[:, k : k + 3] + u[:, k + 7 : k + 10]) * 0.5 + 0.0063 * r[:, :, 2]
    rot = r[:, :, [2, 1, 0]] * [-1, sign, sign]
    gap = np.linalg.norm(u[:, k : k + 3] - u[:, k + 7 : k + 10], axis=1) * 0.5
    return tcp, rot, gap


def solve(u, j, base, sign):
    tcp, rot, gap = targets(u, j, sign)
    q, ok, _ = inverse.solve(tcp - base, rot)
    lo, hi = inverse.bounds.copy()
    lo[5], hi[5] = -1.745, 1.745
    margin = np.minimum(q - lo, hi - q).min(2)
    margin[~ok] = -9
    ids = margin.argmax(1)
    if margin.max(1).min() <= 0:
        raise ValueError("Unreachable PiPER target")
    return np.column_stack([q[np.arange(len(ids)), ids], gap, gap]), margin.max(1)


def fmt(a):
    return " ".join("%.14g" % x for x in a)


def model(bases, signs):
    root = ET.parse(b.P / "O05-v5.xml")
    w = root.find("worldbody")
    asset = root.find("asset")
    rig = ET.parse(team / "piper/T08/scene.xml")
    arms = rig.findall("worldbody/body")[:2]
    root.find("compiler").set("meshdir", str(team / "tasks/D06/piper-neote/model/meshes"))
    mesh = {g.get("mesh") for arm in arms for g in arm.iter("geom")}
    for e in rig.find("asset"):
        if e.tag == "material" or (e.tag == "mesh" and e.get("name") in mesh):
            asset.append(e)
    # Retain the O05 pad and housing contacts on the actual PiPER sliders.
    # Bit 64 adds the full arm hulls to native collision groups.
    for j, (arm, base, sign) in enumerate(zip(arms, bases, signs)):
        arm.set("pos", fmt(base))
        arm.set("quat", "1 0 0 0")
        for geo in arm.iter("geom"):
            if geo.get("contype") != "0":
                geo.attrib.update(contype="64", conaffinity="127")
        for k, name in enumerate(("hold", "hand")[j] + str(h) for h in (0, 1)):
            orig = w.find(f"body[@name='{name}']")
            w.remove(orig)
            side = ("right", "left")[k if sign == 1 else 1 - k]
            finger = arm.find(".//body[@name='%s/aloha_%s_finger_link']" % ("LR"[j], side))
            for g in list(finger.findall("geom")):
                if g.get("name").endswith(("housing_col", "grip_pad_col")):
                    finger.remove(g)
            r = np.array([[0, 0, -1], [0, sign, 0], [sign, 0, 0]]) @ np.diag([(-1) ** k, (-1) ** k, 1])
            for g in orig.iter("geom"):
                g.attrib.update(
                    pos=".0063 0 0",
                    quat=fmt(R.from_matrix(r).as_quat()[[3, 0, 1, 2]]),
                    group="3",
                    conaffinity=str(int(g.get("conaffinity")) | 64),
                )
                finger.append(g)
        w.append(arm)
        ET.SubElement(
            w,
            "geom",
            name="mount" + str(j),
            type="box",
            size=".052 .131 .01",
            pos=fmt(np.asarray(base) - [0, 0, 0.01]),
            rgba=".26 .28 .3 1",
            contype="0",
            conaffinity="0",
            group="2",
        )
    m = mj.MjModel.from_xml_string(ET.tostring(root.getroot(), encoding="unicode"))
    mo, do, _ = b.b.model(p)
    m.jnt_stiffness[m.joint("compression").id] = p[3]
    m.dof_damping[m.joint("compression").dofadr[0]] = p[4]
    for name in ("f0grip_pad", "f1grip_pad"):
        m.geom_friction[m.geom(name).id, 0] = p[5]
    d = mj.MjData(m)
    d.qpos[:22] = do.qpos[:22]
    d.qvel[:19] = do.qvel[:19]
    d.time = do.time
    if (m.nq, m.nv, m.opt.timestep) != (38, 35, 1 / HZ) or not np.allclose(
        do.qpos[22:], b.b.u[0, :28], atol=2e-7, rtol=0
    ):
        raise ValueError("Changed O05 start")
    return m, d


# Left wrist outboard. The other elbow branch collides with the active carriage.
bases = [[-0.4, -0.18, -0.00855], [0.19, 0.18, -0.00855]]
signs = [-1, 1]


def plan(u):
    ql, _ = solve(u[:1], 0, bases[0], -1)
    qr, _ = solve(u, 1, bases[1], 1)
    return np.hstack([np.tile(ql, (len(u), 1)), qr])


def planning(cmd):
    # Only height is variable during force feedback. Tabulate IK over Z,
    # never extrapolating outside the continuous branch.
    grid = np.linspace(0.006, 0.063, 117)
    ref = np.tile(cmd[SPLIT + 2480], (len(grid), 1))
    ref[:, 9] += grid - ref[:, 2]
    ref[:, 2] = grid
    lookup = CubicSpline(grid, plan(ref), axis=0, extrapolate=False)
    nominal = cmd.copy()
    nominal[SPLIT + 7200 :, [2, 9]] = cmd[SPLIT, [2, 9]]
    joints = np.empty((len(cmd), 16))
    for l, r in [(0, SPLIT + 2480), (SPLIT + 7200, len(cmd))]:
        idx = np.unique(np.r_[np.arange(l, r, 4), r - 1])
        joints[l:r] = CubicSpline(idx, plan(nominal[idx]), axis=0)(np.arange(l, r))
    return joints, lookup


def solve_contacts(m, d, tb, i, rows, arms, pads):
    f = np.zeros(12)
    w = np.empty(6)
    g = d.contact.geom
    if len(g):
        f[11] = max(0.0, -1000 * d.contact.dist.min())
        if arms[g].any():
            raise ValueError(f"Unexpected PiPER hull contact at {i}")
    for ci, key in enumerate(tb[g[:, 0], g[:, 1]]):
        if not key:
            continue
        mj.mj_contactForce(m, d, ci, w)
        f[key] += w[0]
        if 1 <= key <= 4 and w[0] > 0:
            side, body = pads[key]
            xyz = d.xmat[body].reshape(3, 3).T @ (d.contact[ci].pos - d.xpos[body])
            rows.append([i, side, 1000 * xyz[0], 1000 * xyz[2] * (-1 if side % 2 else 1), w[0]])
    return f


def integrate(replay=None):
    m, d = model(bases, signs)
    tb = b.b.table(m)
    pads = {key: (j, m.geom(name).bodyid[0]) for j, (key, name) in enumerate(zip([3, 4, 2, 1], PADS))}
    hull = m.geom_contype == 64
    if replay is None:
        cmd = np.vstack([b.command(p, act), b.path(p, *b.CFG[:3])])
        if cmd.shape != (N, 52) or np.ptp(cmd[:, 14:28], axis=0).any():
            raise ValueError("O05 command drift")
        reference, lookup = planning(cmd)
        prev = reference[0]
        d.qpos[22:] = prev
        M = np.empty((35, 35))
        z = rate = flt = 0.0
    else:
        # One initial condition and applied efforts. No tracking or state override.
        d.qpos[22:] = replay["state"][0, 22:]
    data = {key: np.empty((N, n)) for key, n in dict(state=38, velocity=35, actuation=16, force=12).items()}
    contacts = []
    for i in range(N):
        k = i - SPLIT
        data["state"][i] = d.qpos
        data["velocity"][i] = d.qvel
        mj.mj_step1(m, d)
        if replay is not None:
            tau = replay["actuation"][i]
        else:
            # Preserve the loop.cpp withdrawal, including both end ticks.
            if 2480 <= k <= 7200:
                u = cmd[i]
                if k == 2480:
                    z = u[2]
                elif k < 5680:
                    z = max(u[2], z + rate / HZ)
                else:
                    a = (k - 5680) / 1520
                    base = cmd[SPLIT + 5679, 2]
                    z = base + (cmd[SPLIT, 2] - base) * a * a * (3 - 2 * a)
                u[9] += z - u[2]
                u[2] = z
                reference[i] = lookup(z)
            elif k > 7200:
                cmd[i, [2, 9]] = cmd[SPLIT, [2, 9]]
            q = reference[i]
            mj.mj_fullM(m, d, M)
            acc = FREQ**2 * (q - d.qpos[22:]) + 2 * FREQ * ((q - prev) * HZ - d.qvel[19:])
            prev = q
            tau = d.qfrc_bias[19:] - d.qfrc_passive[19:] + M[19:, 19:] @ acc
            if not np.isfinite(tau).all():
                raise ValueError("PiPER target outside lookup")
        data["actuation"][i] = d.qfrc_applied[19:] = np.clip(tau, -CAP, CAP)
        mj.mj_step2(m, d)
        row = solve_contacts(m, d, tb, i, contacts, hull, pads)
        data["force"][i] = row
        if replay is None and 2480 <= k < 5680:
            flt = 0.88 * flt + 0.12 * (row[1] + row[2] + row[8])
            rate = np.clip((flt - b.CFG[3]) * 0.005, -0.007, 0.018)
        if i == b.b.ix(14.41):
            # Do not render the 440 ms auxiliary gate image at a later pose.
            gate = b.gate_observation(scene, act, m, d, data["force"][: i + 1])
            data.update({"gate_" + key: value for key, value in gate.items()})
    if d.warning.number.any():
        raise ValueError("Unstable dual PiPER")
    data.update(contacts=np.array(contacts), terminal=np.r_[d.qpos, d.qvel])
    if replay is None:
        data.update(reference=reference, commands=cmd[:, :28], ticks=TICKS, parameters=p)
    return data


def scores(a):
    track = np.vstack([a["state"][1:, :22], a["terminal"][:22]])
    first, retry = np.split(a["force"], [SPLIT])
    before = b.b.summary(first, track[:SPLIT:20])
    after = b.b.summary(retry, track[SPLIT::20])
    before[0] *= first[:, 8].max() < 70.0
    after[0] *= retry[:, 8].max() < 70.0
    return (
        before,
        np.r_[after, retry[:, 8].max(), a["commands"][SPLIT:, 2].min() * 1000, retry[:, 8].sum() / HZ],
    )


def produce(dest):
    a = integrate()
    first, retry = scores(a)
    errors = {}
    for key, v in integrate(a).items():
        errors[key] = float(np.max(abs(v.astype(float) - a[key])))
        if not np.array_equal(v, a[key]):
            raise ValueError(f"O05 effort replay drift {key}")
    with (dest / "arm.npz").open("xb") as file:
        np.savez_compressed(file, **a)
    meta = dict(
        case=0,
        version="retry-v1",
        arm_pilot="piper-cell",
        scene=int(scene),
        act=int(act),
        id=int(index),
        worker_sha256=digest(Path(__file__)),
        hz=HZ,
        ticks=N,
        split=SPLIT,
        base_m=bases,
        controller=dict(limits=CAP.tolist(), frequency=FREQ.tolist(), retry=list(b.CFG)),
        peak_effort=abs(a["actuation"]).max(0).tolist(),
        peak_velocity=abs(a["velocity"][:, 19:]).max(0).tolist(),
        peak_force=a["force"].max(0).tolist(),
        replay_max_error=errors,
        physics=dict(mujoco=mj.__version__, numpy=np.__version__, sha256=provenance()),
        first=first.tolist(),
        retry=retry.tolist(),
        passed=bool(retry[0]),
    )
    (dest / "metrics.json").write_text(json.dumps(meta, allow_nan=False, indent=2))


def visualize(path, dest):
    from aligned import LabView
    from rig import FOV, WRIST_FOV, lab_pose
    from tactile_replay import wrist
    from rose import render, prepare_lab

    with np.load(path, allow_pickle=False) as z:
        q = z["state"][TICKS]
        np.testing.assert_array_equal(z["ticks"], TICKS)
    m, d = model(bases, signs)
    transform = np.eye(4)
    transform[:3, 3] = [0.4, 0.0, 0.02855]
    prepare_lab(m, "O05")
    for j in range(m.ngeom):
        g = m.geom(j)
        if g.name == "outer":
            g.group[0] = 5
        elif g.name == "b_cell":
            g.rgba[:3] = [0.85, 0.65, 0.26]
        elif g.name in ("b_nipple", "b_endcap", "pos", "neg"):
            g.rgba[:3] = [0.67, 0.68, 0.70]
        elif "/" not in g.name and g.name != "table" and not g.name.startswith("mount"):
            g.rgba[:3] = [0.16, 0.21, 0.26]
    links = [m.body(a + "/aloha_gripper_link").id for a in "LR"]
    rgb, depth, poses, hands = [], [], [], []
    fov = [FOV, WRIST_FOV, WRIST_FOV]
    with mj.Renderer(m, height=224, width=224, max_geom=3000) as renderer:
        view = LabView(renderer, transform)
        for row in q:
            d.qpos[:] = row
            mj.mj_forward(m, d)
            cameras = [lab_pose(), *(transform @ wrist(d, k) for k in links)]
            pairs = [render(view, m, d, c, a) for c, a in zip(cameras, fov)]
            rgb.append([x[0] for x in pairs])
            depth.append([x[1] for x in pairs])
            poses.append(cameras)
            hands.append([np.c_[d.xmat[j].reshape(3, 3), d.xpos[j]] for j in links])
    with dest.open("xb") as out:
        np.savez_compressed(out, rgb=rgb, depth_mm=depth, T=poses, hand=hands, ticks=TICKS, fov=fov)


if __name__ == "__main__":
    if int(sys.argv[2]) != 0 or (int(scene), int(act), int(index)) != (12000, 2, 20000):
        raise ValueError("O05 supports only the current training case zero")
    if sys.argv[1] == "simulate":
        produce(Path(sys.argv[3]))
    elif sys.argv[1] == "render":
        visualize(Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        raise ValueError("Unknown O05 command")
