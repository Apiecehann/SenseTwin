"""Render only data verified in a single pilot file, including its original waveform."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import wave

import h5py
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from .geometry import CAMS, FLOW_CAMS
from ..current import digest


def panel(img, label, width=224):
    tile = Image.fromarray(img)
    if tile.size != (width, width):
        tile = tile.resize((width, width), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, 0, width, 16), fill="#132439")
    draw.text((6, 1), label, fill="#f1f5ff")
    return tile


def cloud(points):
    xyz = points[:, :3] - [0.4, 0.0, 0.12]
    uvz = xyz @ np.array([[0.72, 0.42, 0.54], [0.69, -0.44, -0.58], [0.0, -0.8, 0.60]])
    xy = (uvz[:, :2] * 195 + [112, 115]).round().astype(int)
    color = (points[:, 3:6] * 255).round().astype("u1")
    canvas = np.full((224, 224, 3), [21, 29, 42], dtype="u1")
    order = np.argsort(uvz[:, 2])
    u, v = xy[order].T
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        valid = (u + dx >= 0) & (v + dy >= 0) & (u + dx < 224) & (v + dy < 224)
        canvas[v[valid] + dy, u[valid] + dx] = color[order[valid]]
    return canvas


def geometry_frames(ep, code, names):
    """One RGB / axial depth column per camera and the recorded fused cloud."""
    sensors = ep["observation.sensors"]
    points = sensors["pointcloud_fused:workspace/values"]
    stamp = ep["timestamp"][:]
    width = 224 * len(names) + 448
    for i, time in enumerate(stamp):
        img = Image.new("RGB", (width, 496), "#0b1726")
        draw = ImageDraw.Draw(img)
        draw.text(
            (10, 6), f"{code}   |   3D   /   PILOT   |   {i+1} of {len(stamp)}   |   t = {time:.3f} s",
            fill="#c2eaff",
        )
        for j, name in enumerate(names):
            label = name.replace("_", " ").title()
            img.paste(panel(ep["observation.images." + name][i], label + "   /   RGB"), (224 * j, 24))
            z = sensors["depth:" + name + "/values"][i]
            gray = np.where(z > 0, np.clip(255.0 - z * 0.15, 0, 255), 0).astype("u1")
            tile = panel(np.repeat(gray[:, :, None], 3, axis=2), label + "   /   Depth")
            img.paste(tile, (224 * j, 248))
        img.paste(panel(cloud(points[i]), "Fused XYZ + RGB   /   2048 points", 448), (width - 448, 24))
        draw.text(
            (10, 477), "30 Hz   /   Pre-action     |     Axial depth in mm, lighter is nearer     |     Simulation",
            fill="#91aabe",
        )
        yield img


def frames(ep, code, names, pads):
    s = ep["observation.sensors"]
    flow = "flow:jet" in s
    tool = "force:tool" in s
    beads = "force:beads" in s
    cabinet = "normal_load_N" in ep["native"] and not pads
    indexed = ep.get("diagnostic_optics") if cabinet else None
    if indexed is not None:
        indices = {name: {int(k): j for j, k in enumerate(indexed[name]["step"][:])} for name in indexed}
    if pads or cabinet:
        load = ep["native/normal_load_N"][:]
        maximum = max(1.0, load.max())
    elif flow:
        series = s["flow:jet/values"][:]
        limits = np.full(2, max(0.001, series.max()))
    elif beads:
        series = s["force:beads/values"][:]
        limits = np.maximum(0.001, series.max(axis=0))
    elif tool:
        series = np.c_[s["force:tool/values"][:], ep["observation.state"][:, 0]]
        limits = np.maximum(1.0, series.max(axis=0))
    else:
        button = ep["native/mill/button"][1:-1]
        release = int(ep["native/mill/release_frame"][0])
    stamp = ep["timestamp"][:]
    pc = s["pointcloud_fused:workspace/values"]
    for i in range(len(stamp)):
        img = Image.new("RGB", (896, 496), "#0b1726")
        draw = ImageDraw.Draw(img)
        draw.text(
            (10, 6),
            f"{code}   |   PILOT   /   SIMULATION   |   {i+1} of {len(stamp)}   |   t = {stamp[i]:.3f} s   |   pre-action",
            fill="#c2eaff",
        )
        for j, name in enumerate(names):
            img.paste(panel(ep["observation.images." + name][i], name), (224 * j, 24))
        for j in range(len(names), 4):
            name = names[j - len(names)]
            z = s["depth:" + name + "/values"][i]
            intensity = np.clip(255.0 - z.astype(float) * 0.15, 0, 255)
            gray = np.where(z > 0, intensity, 0).astype("u1")
            img.paste(
                panel(np.repeat(gray[:, :, None], 3, axis=2), name + "  Z (lighter = nearer)"), (224 * j, 24)
            )
        if flow and pads:
            slow, cut = ep["native/jet/decisions"][i]
            outlet, arrival = s["flow:jet/values"][i]
            draw.text((455, 260), f"Outlet {outlet:.2f}   In {arrival:.2f} mL/s", fill="#75e6ca")
            draw.text((455, 278), f"Slow {int(slow)}    Cut {int(cut)}", fill="#ffce93")
            draw.text((455, 428), f"Total {ep['native/jet/levels'][i,2]:.2f} mL", fill="white")
        elif flow or tool or beads:
            if flow:
                title = "A01  /  WATER FLOW   |   OUTLET AND ARRIVAL   /   SAME SCALE"
                labels = ("Outlet (mL/s)", "Arrival (mL/s)")
                slow, cut = ep["action"][i]
                info = f"Received {ep['observation.state'][i,1]:.1f} mL    |    Slow {int(slow)}    |    Cut {int(cut)}    |    Native microphone"
            elif beads:
                title = "A02  /  MEAN BEAD CONTACT BY CONTAINER   |   RIGID GRASP    /    NO OPTICAL PADS"
                labels = ("Cup (N)", "Bottle (N)")
                info = "2 kHz bead dynamics   /   48 kHz native microphone   /   Independent vertical scales"
            else:
                title = "O01  /  LOCAL TOOL   |   AXIAL FORCE AND FEED   /   NO OPTICAL PADS"
                labels = ("Force (N)", "Feed (mm)")
                info = "100 Hz observed force   /   2 kHz solver   /   48 kHz native microphone"
            draw.text((12, 261), title, fill="#ffce93")
            for channel, label, color, y in [
                (0, labels[0], "#f6c374", 296),
                (1, labels[1], "#75e6ca", 375),
            ]:
                draw.text((12, y), label, fill=color)
                draw.text((12, y + 18), f"{series[i,channel]:.3f}", fill="white")
                xy = [
                    (115 + 531 * j / (len(stamp) - 1), y + 48 - 48 * v / limits[channel])
                    for j, v in enumerate(series[: i + 1, channel])
                ]
                if len(xy) > 1:
                    draw.line(xy, fill=color, width=2)
                x, b = xy[-1]
                draw.ellipse((x - 3, b - 3, x + 3, b + 3), fill=color)
                draw.line((115, y + 51, 646, y + 51), fill="#607185")
            draw.text((12, 448), info, fill="#e2e8f0")
        elif indexed is not None:
            for side, name in enumerate(("pad_left", "pad_right")):
                k = indices[name].get(i)
                if k is None:
                    draw.text(
                        (side * 224 + 10, 272), name + "   /   " + f"{load[i,side]:.2f} N", fill="#ffc085"
                    )
                    draw.text((side * 224 + 10, 324), "NO OPTICAL SAMPLE", fill="#ff977a")
                    draw.text((side * 224 + 10, 345), f"G1 outside model range at step {i}", fill="#ffc085")
                    continue
                pad = indexed[name]
                img.paste(panel(pad["values"][k], f"{name}  {load[i,side]:.2f} N"), (side * 224, 248))
                img.paste(panel(pad["diff"][k], name + " diff", 112), (448 + 112 * side, 318))
            draw.text((456, 257), "D04  /  DIAGNOSTIC ONLY", fill="#ffbe85")
            draw.text((456, 278), f"Step {i}  /  " + ep["native/phase"].asstr()[i], fill="#e2e8f0")
            draw.text((456, 449), "Missing steps have no image rows", fill="#abc3d4")
        elif cabinet:
            draw.text(
                (12, 261),
                "D04  /  DIAGNOSTIC ONLY   |   OPTICAL SOLVER FAILED   |   NO TACTILE IMAGES",
                fill="#ffbe85",
            )
            for channel, label, color, y in [
                (0, "Left pad (N)", "#67e4bc", 296),
                (1, "Right pad (N)", "#ffa557", 375),
            ]:
                draw.text((12, y), label, fill=color)
                draw.text((12, y + 18), f"{load[i,channel]:.3f}", fill="white")
                xy = [
                    (115 + 531 * j / (len(load) - 1), y + 48 - 48 * v / maximum)
                    for j, v in enumerate(load[: i + 1, channel])
                ]
                if len(xy) > 1:
                    draw.line(xy, fill=color, width=2)
                x, b = xy[-1]
                draw.ellipse((x - 3, b - 3, x + 3, b + 3), fill=color)
                draw.line((115, y + 51, 646, y + 51), fill="#607185")
            phase = ep["native/phase"].asstr()[i]
            draw.text(
                (12, 448),
                f"Step {i}   /   {phase}   /   Simulated impact audio from normal loads",
                fill="#e2e8f0",
            )
        elif not pads:
            draw.text(
                (12, 261),
                "A04   /   CURRENT LISTENER     |     BUTTON FORCE ONLY    /    NO OPTICAL CONTACT",
                fill="#ffce93",
            )
            for channel, label, color, y in [
                (2, "Load (N)", "#f6c374", 296),
                (1, "Travel (mm)", "#75e6ca", 375),
            ]:
                value = button[i, channel]
                draw.text((12, y), label, fill=color)
                draw.text((12, y + 18), f"{value:.3f}", fill="white")
                xy = [
                    (115 + 531 * j / (len(button) - 1), y + 48 - 11 * v)
                    for j, v in enumerate(button[: i + 1, channel])
                ]
                if len(xy) > 1:
                    draw.line(xy, fill=color, width=2)
                x, b = xy[-1]
                draw.ellipse((x - 3, b - 3, x + 3, b + 3), fill=color)
                draw.line((115, y + 51, 646, y + 51), fill="#607185")
            power = "ON" if button[i, 3] else "OFF"
            status = "RELEASE" if i + 1 >= release else "LISTENING"
            draw.text(
                (12, 448), f"Motor  {power}    /    {status}    /    Native 48 kHz microphone", fill="#e2e8f0"
            )
        for j, pad in enumerate(pads):
            raw = s["tactile_raw:" + pad + "/values"][i]
            size = 168 if len(pads) == 4 else 224
            tile = panel(raw, f"{pad}  {load[i,j]:.2f} N", size)
            img.paste(tile, (j * size, 248 + (224 - size) // 2))
        if len(pads) == 2:
            for j, pad in enumerate(pads):
                diff = s["tactile_diff:" + pad + "/values"][i]
                img.paste(panel(diff, pad + "  diff", 112), (448 + 112 * j, 304))
        img.paste(panel(cloud(pc[i]), "Fused XYZ + RGB  /  2048"), (672, 248))
        if pads:
            footer = "Optical response from simulated normal load    |    Audio from archived PCM    |    No hardware calibration"
        elif indexed is not None:
            footer = "Diagnostic only  |  G1 optics from original contact loads where solvable  |  Audio from archived PCM  |  No hardware calibration"
        elif cabinet:
            footer = "Newton  |  Same-source calibrated RGB-D and 2048 fused points  |  Original case and actuator history"
        elif flow:
            footer = "A01 fluid process only   |   Fixed close-up   |   No robot, wrist camera or pads"
        elif beads:
            footer = "Prescribed bottle velocity   |   Panda offline IK   |   No full-arm dynamics"
        elif tool:
            footer = "O01 geometry  |  Tool-relative inspection camera  |  No arm model"
        else:
            footer = "Mill-v2 shell and reconstructed Panda IK   |   Prescribed press profile   |   No per-finger forces"
        draw.text((10, 475), footer, fill="#91aabe")
        yield img


def render_preview(path, report, dest):
    dest.mkdir(parents=True, exist_ok=True)
    prefix = path.stem + "-" + report["sha256"][:12]
    marker = dest / (prefix + ".json")
    video, still = (dest / (prefix + ext) for ext in (".mp4", ".png"))
    if marker.exists():
        saved = json.loads(marker.read_text(encoding="utf8"))
        if saved["source_sha256"] == report["sha256"] and all(
            p.is_file() and digest(p) == saved[p.suffix[1:] + "_sha256"] for p in (video, still)
        ):
            return saved
    with tempfile.TemporaryDirectory(dir=dest) as temp, h5py.File(path, "r") as h:
        stage = Path(temp)
        ep = h["episode_0000"]
        geometry_only = report.get("modality_requirement") == "geometry_only"
        names = (
            FLOW_CAMS if report["code"] == "A01" and not report["contacts"]
            else CAMS[int(len(report["cameras"]) == 3)]
        )
        width = 224 * len(names) + 448 if geometry_only else 896
        gain = None
        if not geometry_only:
            mic = ep["observation.sensors/audio:mic"]
            pcm = mic["waveform"][:].astype(float)
            # Float WAV normalization for the listening copy only. HDF5 retains original units.
            gain = 0.9 / max(float(np.max(np.abs(pcm))), 1.0e-12)
            with wave.open(str(stage / "source.wav"), "wb") as out:
                out.setparams((1, 2, 48000, 0, "NONE", "NONE"))
                out.writeframes((pcm * gain * 32767).round().astype("<i2").tobytes())
        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-s",
            f"{width}x496",
            "-pix_fmt",
            "rgb24",
            "-framerate",
            "30",
            "-i",
            "pipe:0",
            *([] if geometry_only else ["-i", str(stage / "source.wav")]),
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "19",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            *(["-an"] if geometry_only else ["-c:a", "aac", "-b:a", "160k"]),
            "-movflags",
            "+faststart",
            str(stage / video.name),
        ]
        peak = report["peak_frame"]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            try:
                stream = (
                    geometry_frames(ep, path.stem, names)
                    if geometry_only else frames(ep, path.stem, names, tuple(report["contacts"]))
                )
                for i, frame in enumerate(stream):
                    if i == peak:
                        frame.save(stage / still.name)
                    proc.stdin.write(frame.tobytes())
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Preview encoder failed")
        for p in (video, still):
            (stage / p.name).replace(p)
        meta = dict(
            source_sha256=report["sha256"],
            mp4=video.name,
            png=still.name,
            mp4_sha256=digest(video),
            png_sha256=digest(still),
            gain=gain,
            peak_frame=peak,
        )
        (stage / marker.name).write_text(json.dumps(meta, indent=2))
        (stage / marker.name).replace(marker)
        return meta
