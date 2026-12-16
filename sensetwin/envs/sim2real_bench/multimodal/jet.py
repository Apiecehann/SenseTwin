"""Render the A01 process only. All visible liquid comes from the current Jet integrator."""

import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import mujoco as mj
from scipy.io import wavfile
from rose import FOV, WRIST_FOV, lab_pose, look_at, prepare_lab, render
from scripts import audio_v2_continuous as task
from sensetwin.sensors.audio.v2.continuous import ContinuousWaterMeter

ORIGIN = np.array([0.4, 0.0, 0.0])


def observe(source, work):
    row = json.loads(source.with_name("trial.json").read_text())
    if (task.HZ, task.N, task.SUB) != (30, 1600, 8) or not row["passed"] or not row["active_stop"]:
        raise ValueError("A01 requires a verified active decision sequence")
    packets, decisions, air, trace = [], [], [], []
    advance = task.Jet.step
    listen = ContinuousWaterMeter.push

    def step(jet, k, slow, cut):
        result = advance(jet, k, slow, cut)
        now = (k + 1) / 30
        volume = jet.case.initial_ml + jet.received
        trace.append([jet.sent, jet.received, volume, task.depth(volume)])
        for emit, dm, speed in jet.air:
            age = now - emit
            x = jet.offset[0] + age * 0.005 * np.sin(10 * emit + jet.phi)
            y = jet.offset[1] - 0.002 + age * (0.018 + 0.005 * np.cos(12 * emit + jet.psi))
            z = 0.166 - 0.009 - speed * age - 9.81 * age**2 / 2
            # Finite-volume segments. Their cross section contracts as the jet accelerates.
            length = task.STEP * (speed + 9.81 * age)
            radius = np.sqrt(dm * 1e-6 / (np.pi * length))
            air.append([k, emit, dm, speed, x, y, z, length, radius])
        return result

    def push(meter, chunk):
        packets.append(chunk.copy())
        result = listen(meter, chunk)
        decisions.append([meter.slow, meter.cut])
        return result

    with tempfile.TemporaryDirectory(dir=work) as tmp:
        dest = Path(tmp) / "trace"
        with patch.object(task.Jet, "step", step), patch.object(ContinuousWaterMeter, "push", push):
            task.record_case(task.sample(row["seed"]), dest, calibrated=row["calibrated"])
        if json.loads((dest / "trial.json").read_text()) != row:
            raise ValueError("A01 original score mismatch")
        with (
            np.load(source, allow_pickle=False) as z,
            np.load(dest / "trace.npz", allow_pickle=False) as saved,
        ):
            if set(z.files) != set(saved.files) or any(not np.array_equal(v, saved[k]) for k, v in z.items()):
                raise ValueError("A01 fluid trace mismatch")
        sr, wave = wavfile.read(dest / "mic.wav")
        if (
            sr != 48000
            or (dest / "mic.wav").read_bytes() != source.with_name("mic.wav").read_bytes()
            or len(packets) != row["cut_frame"]
            or not np.array_equal(np.concatenate(packets), wave[: len(packets) * 1600])
        ):
            raise ValueError("A01 listener or continuous microphone mismatch")
    return dict(
        packets=np.asarray(packets),
        decisions=np.asarray(decisions),
        parcels=np.asarray(air),
        levels=np.asarray(trace),
    )


def fmt(x):
    return " ".join(map(str, np.asarray(x).ravel().tolist()))


def vessel():
    """Use ShallowPour's tapered inner wall, 4.2 mm wall thickness and 5 mm base."""
    xml = ET.Element("mujoco")
    assets = ET.SubElement(xml, "asset")
    world = ET.SubElement(xml, "worldbody")
    cup = ET.SubElement(world, "body", name="vessel", pos=fmt(ORIGIN))
    white = ".94 .93 .90 1"
    ET.SubElement(cup, "geom", type="cylinder", size=".0455 .0025", pos="0 0 .0025", rgba=white)
    count = 96
    wall = np.array(
        [
            [r * np.cos(a), r * np.sin(a), z]
            for a in (0, 2 * np.pi / count)
            for z, radius in ((0.005, 0.0413), (0.096, 0.0388))
            for r in (radius, radius + 0.0042)
        ]
    )
    ET.SubElement(assets, "mesh", name="wall", vertex=fmt(wall))
    for i in range(count):
        theta = np.pi * i / count
        ET.SubElement(
            cup, "geom", type="mesh", mesh="wall", rgba=white, quat=fmt([np.cos(theta), 0, 0, np.sin(theta)])
        )
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    prepare_lab(model, "A01")
    return model


def water(scene, center, radius, half_height):
    if scene.ngeom >= scene.maxgeom:
        raise ValueError("A01 liquid exceeds scene capacity")
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(
        geom,
        mj.mjtGeom.mjGEOM_CYLINDER,
        np.array([radius, half_height, 0.0]),
        ORIGIN + center,
        np.eye(3).ravel(),
        np.array([0.24, 0.62, 0.79, 1.0], dtype="f"),
    )
    geom.objtype = mj.mjtObj.mjOBJ_UNKNOWN
    geom.objid = -1
    geom.segid = scene.ngeom
    scene.ngeom += 1


class LiquidRenderer:
    """Inject the same solved parcels into both RGB and Z passes."""

    def __init__(self, renderer, levels, parcels):
        self.renderer, self.levels, self.parcels = renderer, levels, parcels

    def __getattr__(self, name):
        return getattr(self.renderer, name)

    def update_scene(self, state):
        self.renderer.update_scene(state)
        height = self.levels[self.index, 3]
        radius = 0.0413 + height * (0.0388 - 0.0413) / 0.091
        water(self.scene, [0.0, 0.0, 0.005 + height / 2], radius, height / 2)
        for _, _, _, _, x, y, z, length, r in self.parcels[self.parcels[:, 0] == self.index]:
            water(self.scene, [x, y, z], r, length / 2)


def capture(source, dest):
    saved = observe(source, dest.parent)
    model = vessel()
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    # The source has no robot. A fixed close-up observes the process without inventing a wrist.
    pair = [lab_pose(), look_at(ORIGIN + [0.071, -0.066, 0.209], ORIGIN + [0, 0, 0.065], [0, 0, 1])]
    fov = [FOV, WRIST_FOV]
    images, depth, poses = [], [], []
    with mj.Renderer(model, height=224, width=224, max_geom=2000) as renderer:
        liquid = LiquidRenderer(renderer, saved["levels"], saved["parcels"])
        for i in range(len(saved["decisions"])):
            liquid.index = i
            views = [render(liquid, model, d, p, f) for p, f in zip(pair, fov)]
            images.append([v[0] for v in views])
            depth.append([v[1] for v in views])
            poses.append(pair)
    np.savez(dest, **saved, rgb=images, depth_mm=depth, T=poses, fov=fov)


if __name__ == "__main__":
    capture(*map(Path, sys.argv[1:]))
