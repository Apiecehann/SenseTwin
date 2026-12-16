"""Native jaw fixtures. No arm angles are inferred from the object trajectories."""

from __future__ import annotations

from itertools import islice
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
import mujoco as mj

from aligned import LabView
from rose import prepare_lab, render
from rig import FOV, WRIST_FOV, lab_pose, look_at


class SocketView(LabView):
    def update_scene(self, state):
        super().update_scene(state)
        # The PDU rig ships with the socket assembly but no visible worktop.
        # Add a non-colliding tabletop to the render world at lab z=0.
        geoms = self.scene.geoms
        if self.scene.ngeom >= self.scene.maxgeom:
            raise RuntimeError("Scene capacity")
        g = geoms[self.scene.ngeom]
        mj.mjv_initGeom(
            g,
            mj.mjtGeom.mjGEOM_BOX,
            np.array([0.48, 0.675, 0.0127]),
            np.array([0.335, 0.0, -0.0127]),
            np.eye(3).ravel(),
            np.array([0.235, 0.25, 0.27, 1.0], dtype="f"),
        )
        g.objid = -1
        g.objtype = mj.mjtObj.mjOBJ_UNKNOWN
        g.segid = self.scene.ngeom
        self.scene.ngeom += 1


def contacts(m, d, ids, frame):
    for j, c in enumerate(d.contact):
        for geom in c.geom:
            if geom not in ids:
                continue
            w = np.empty(6)
            mj.mj_contactForce(m, d, j, w)
            if w[0] <= 0:
                continue
            local = d.geom_xmat[geom].reshape(3, 3).T @ (c.pos - d.geom_xpos[geom])
            yield [frame, ids[geom], local[0] * 1000, local[2] * 1000, w[0]]


def compare(path, arrays):
    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            if not np.array_equal(arrays[key], z[key]):
                raise ValueError(f"Fixture replay diverged in {key}")


def socket(case, path):
    import batch14 as b
    import bench14

    hz = 2000
    trial = b.Trial(next(islice(b.scenes(), case, None)))
    with np.load(path, allow_pickle=False) as z:
        n = len(z["q"]) * 30 // 100
    ticks = np.arange(n + 1) * hz // 30
    choose = {k: j for j, k in enumerate(ticks[:-1])}
    snapshots = []
    loads = []
    ctrl = []
    rotations = []
    tick = 0
    advance = mj.mj_step

    def step(m, d, nstep=1):
        nonlocal tick
        for _ in range(nstep):
            ids = {m.geom("leftpad").id: 0, m.geom("rightpad").id: 1}
            if m.nq not in (13, 19) or abs(m.opt.timestep - 1 / hz) > 1.0e-10:
                raise ValueError("PDU control layout changed")
            if tick in choose:
                snapshots.append((m, d.qpos.copy(), d.mocap_pos.copy(), d.mocap_quat.copy(), ids))
            # Both stages have XYZ motors on each pad. The second also has wrist rotations.
            u = d.ctrl.reshape(2, -1)
            ctrl.append(u[:, :3].ravel().copy())
            if u.shape[1] == 6:
                rotations.append([tick, *u[:, 3:].ravel()])
            advance(m, d)
            tick += 1
            if tick in choose:
                loads.extend(contacts(m, d, ids, choose[tick]))

    with patch.object(mj, "mj_step", step):
        _, arrays = b.record(trial.execute14("normal"))
    compare(path, arrays)
    if tick != len(arrays["q"]) * 20:
        raise ValueError("T02 tick count mismatch")
    G = bench14.wrist(trial.s)
    transform = np.eye(4)
    transform[:3, :3] = G
    transform[:3, 3] = 0.001 * (bench14.O - G @ bench14.O) + [0.4, 0, 0]
    state = np.array([q[7:].reshape(2, -1)[:, :3].ravel() for _, q, *_ in snapshots])
    extras = dict(
        rotation_controls=np.asarray(rotations), motor_controls=np.asarray(ctrl), decision_ticks=ticks
    )
    return snapshots, loads, state, np.asarray(ctrl)[ticks[:-1]], extras, transform, hz


def wipe(case, path):
    import batch6 as b

    hz = 1200
    scene, surface, level, _ = b.jobs6(path.parent)[case]
    probe = b.prepare(scene, surface, level, "one")
    choice = b.decision(b.cue(scene, level), probe.events[0])[0]
    with np.load(path, allow_pickle=False) as z:
        n = len(z["raw"]) // 40
    # Skip the reset command. It installs both jaw poses for the first time.
    # Each later decision uses the last completed 1200 Hz state and contact solve.
    snapshots = []
    loads = []
    cmd = []
    advance = mj.mj_step

    def step(m, d):
        if abs(m.opt.timestep - 1 / hz) > 1.0e-10:
            raise ValueError("Unrecognised eraser fixture clock")
        cmd.append(d.qpos[7:].copy())
        advance(m, d)
        if len(cmd) % 40 == 0 and len(cmd) < 40 * n:
            ids = {m.geom("L_pad").id: 0, m.geom("R_pad").id: 1}
            loads.extend(contacts(m, d, ids, len(snapshots)))
            snapshots.append((m, d.qpos.copy(), None, None, ids))

    with patch.object(mj, "mj_step", step):
        sim = (
            b.tilted(scene, surface, level)
            if b.path_id("full", choice) == "angled"
            else b.prepare(scene, surface, level, choice)
        )
        if probe.events[0] != sim.events[0]:
            raise ValueError("T03 probe mismatch")
        arrays, _ = b.regulated(sim, "event")
    compare(path, arrays)
    if len(cmd) != len(arrays["raw"]):
        raise ValueError("T03 replay tick mismatch")
    ticks = np.arange(1, n + 1) * 40
    state = np.array([q[7:] for _, q, *_ in snapshots])
    extras = dict(motor_controls=np.asarray(cmd), decision_ticks=ticks)
    return snapshots, loads, state, np.asarray(cmd)[ticks[:-1]], extras, np.eye(4), hz


def capture(code, case, path, dest):
    rows, forces, state, cmd, extra, transform, hz = (socket if code == "T02" else wipe)(case, path)
    if not forces or len(rows) != len(cmd):
        raise ValueError("Missing jaw trajectory or solved loads")
    print(code, len(rows), len(forces), np.asarray(forces)[:, 4].max(), flush=True)
    images, depth, poses = [], [], []
    fov = [FOV, WRIST_FOV]
    renderer = None
    active = None
    try:
        for i, (m, q, pos, quat, ids) in enumerate(rows):
            if m is not active:
                if renderer is not None:
                    renderer.close()
                active = m
                prepare_lab(m, code)
                for j in range(m.ngeom):
                    g = m.geom(j)
                    if g.name.startswith(("adapter_", "zone")):
                        g.rgba[:3] = [0.84, 0.83, 0.77]
                    elif g.name.startswith(("pdu_", "felt")):
                        g.rgba[:3] = [0.27, 0.34, 0.4]
                    elif j in ids:
                        g.rgba[:3] = [0.09, 0.1, 0.11]
                    elif g.name != "table":
                        g.rgba[:3] = [0.68, 0.44, 0.19]
                d = mj.MjData(m)
                renderer = mj.Renderer(m, height=224, width=224, max_geom=2000)
                view = SocketView(renderer, transform) if code == "T02" else renderer
            d.qpos[:] = q
            if pos is not None:
                d.mocap_pos[:] = pos
                d.mocap_quat[:] = quat
            mj.mj_forward(m, d)
            center = d.geom_xpos[list(ids)].mean(0)
            R = d.geom_xmat[next(iter(ids))].reshape(3, 3)
            sign = 1 if code == "T02" else -1
            # A virtual camera rigidly offset from the pair centre along the left pad axes.
            wrist = look_at(center + R @ [0.090, 0.0, sign * 0.155], center, R[:, 0])
            cameras = [lab_pose(), transform @ wrist]
            pairs = [render(view, m, d, t, a) for t, a in zip(cameras, fov)]
            images.append(np.stack([x[0] for x in pairs]))
            depth.append(np.stack([x[1] for x in pairs]))
            poses.append(cameras)
    finally:
        if renderer is not None:
            renderer.close()
    with dest.open("xb") as out:
        np.savez_compressed(
            out,
            rgb=images,
            depth_mm=depth,
            T=poses,
            fov=fov,
            contacts=forces,
            lab_from_native=transform,
            index=np.arange(len(cmd)),
            state=state,
            target=cmd,
            hz=hz,
            **extra,
        )


if __name__ == "__main__":
    capture(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
