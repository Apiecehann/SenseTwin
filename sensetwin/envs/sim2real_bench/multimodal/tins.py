"""Reintegrate A03 in its pinned audio environment and observe the two physical jaw proxies."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile
from rose import FOV, WRIST_FOV, lab_pose, look_at, prepare_lab, render

import sort

sort.setup()
import closed
import motion
import cans
import arm

mj = cans.mj


def solve(source):
    cans.locked()
    if mj.__version__ != "3.12.0" or cans.HZ != 1200 or cans.FPS != 30 or cans.R != 0.0275 or cans.H != 0.046:
        raise ValueError("Unexpected A03 mechanical parameters")
    row = json.loads(source.with_suffix(".json").read_text())
    original = mj.mj_step
    drive = cans.Trial.run
    poses, controls, contacts, surfaces = [], [], [], []
    tick = 0

    def commands(trial, x, tag):
        controls.append(cans.jaws(x))
        return drive(trial, x, tag)

    def step(model, state):
        nonlocal tick
        original(model, state)
        tick += 1
        if tick % 40:
            return
        i = len(poses)
        poses.append(state.qpos.copy())
        for j, c in enumerate(state.contact):
            a, b = sorted(c.geom)
            if a not in (1, 2) or b < 3:
                continue
            wrench = np.empty(6)
            mj.mj_contactForce(model, state, j, wrench)
            if wrench[0] <= 0:
                continue
            # The positive world-Y finger is the left Xense pad at R_x(pi).
            side = 2 - a
            pad = state.geom(a)
            point = (c.pos - pad.xpos) * 1000
            contacts.append([i, side, point[0], -point[2], wrench[0]])
            # geom_xpos/xmat retain the exact contact evaluation pose just before integration.
            body = state.body(f"tin{b-3}")
            surfaces.append([i, side, b - 3, *((body.xpos - pad.xpos) * 1000), *body.xmat])

    with patch.object(cans.Trial, "run", commands), patch.object(mj, "mj_step", step):
        replay = closed.episode(row["seed"], row["truth"], row["mode"])
    if row != json.loads(replay["report"]) or not row["passed"]:
        raise ValueError("Classifier or original acceptance checks changed")
    with np.load(source, allow_pickle=False) as z:
        if set(z.files) != set(replay) or any(not np.array_equal(z[k], replay[k]) for k in z.files):
            raise ValueError("A03 trace mismatch")
    wave = motion.mic(replay, row)
    sr, original_pcm = wavfile.read(source.with_name("mic.wav"))
    if sr != 48000 or not np.array_equal(wave, original_pcm):
        raise ValueError("A03 continuous audio mismatch")
    _, q, stats = motion.arm_track(replay, row, wave)
    controls = np.concatenate(controls)
    poses = np.asarray(poses)
    if (
        tick != len(poses) * 40
        or len(controls) != tick
        or not np.array_equal(controls[39::40], cans.jaws(replay["path"]))
        or not np.array_equal(poses[:, 6:].reshape(-1, 3, 7), replay["tins"])
    ):
        raise ValueError("A03 jaw control timing mismatch")
    contact_rows = np.asarray(contacts)
    if not len(contact_rows) or contact_rows[-1, 0] >= len(poses) - 1:
        raise ValueError("Unexpected tin contact at unpaired tail")
    return dict(
        full_pose=poses,
        contacts=contact_rows,
        surfaces=np.unique(surfaces, axis=0),
        motor_controls=controls,
        decision_ticks=np.arange(1, len(poses) + 1) * 40,
        ik=np.asarray(q),
        hz=1200,
        lab_from_native=np.eye(4),
    )


def capture(source, dest):
    data = solve(source)
    row = json.loads(source.with_suffix(".json").read_text())
    model = cans.Trial(row["seed"], row["truth"]).m
    prepare_lab(model, "A03")
    for i in (1, 2):
        model.geom(i).rgba[:3] = [0.16, 0.17, 0.19]
    # The classifier never receives a visual cue to the fill level.
    for i in range(3, 6):
        model.geom(i).rgba[:3] = [0.65, 0.69, 0.72]
    state = mj.MjData(model)
    images, depths, poses = [], [], []
    fov = [FOV, WRIST_FOV]
    with mj.Renderer(model, height=224, width=224, max_geom=2000) as renderer:
        for i, pose in enumerate(data["full_pose"][:-1]):
            state.qpos[:] = pose
            mj.mj_forward(model, state)
            hand = arm.fk(data["ik"][i])[-1]
            pos, R = hand[:3, 3], hand[:3, :3]
            wrist = look_at(pos + R @ [0.09, 0, 0.06], pos + R @ [0, 0, 0.215], R[:, 0])
            cameras = [lab_pose(), wrist]
            views = [render(renderer, model, state, p, f) for p, f in zip(cameras, fov)]
            images.append([x[0] for x in views])
            depths.append([x[1] for x in views])
            poses.append(cameras)
    ticks = data["decision_ticks"]
    # Retain the complete 1200 Hz command stream, exposing only the next commanded jaw pose.
    np.savez(
        dest,
        **data,
        rgb=images,
        depth_mm=depths,
        T=poses,
        fov=fov,
        index=np.arange(len(poses)),
        state=data["full_pose"][:-1, :6],
        target=data["motor_controls"][ticks[:-1]],
    )


if __name__ == "__main__":
    capture(*map(Path, sys.argv[1:]))
