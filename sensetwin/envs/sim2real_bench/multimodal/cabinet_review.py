"""Inspect D04 pad overloads even if no tactile shard could be completed."""

from pathlib import Path
import tempfile

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from ..current import digest, read
from .signals import newton_contacts, organize


def movie(raw, stream, phase, loads, media, name):
    """The diagnostic contains raw RGB and normal force only. Never fabricate the missing taxels."""
    with np.load(raw, allow_pickle=False) as z:
        if (
            list(z["cameras"]) != ["scene", "wrist"]
            or not np.array_equal(z["timing"], stream["rgb_timing"])
            or not np.array_equal(z["index"], np.arange(len(phase)))
            or not np.allclose(np.diff(z["timing"][:, 0, 0]), 1 / 30, atol=1e-6)
        ):
            raise ValueError("D04 raw camera timing mismatch")
        rgb = z["rgb"]
    if rgb.shape != (len(phase), 2, 224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError("Invalid D04 camera capture")
    media.mkdir(exist_ok=True, parents=True)
    base = Image.new("RGB", (672, 480), "#0b1726")
    brush = ImageDraw.Draw(base)
    brush.text(
        (10, 5),
        f"D04 / {name}     DIAGNOSTIC ONLY   |   RAW RGB + PAD LOADS   |   NO OPTICAL REPLAY",
        fill="#ffbd73",
    )
    xs = np.linspace(14, 656, len(phase))
    lim = max(1, float(loads.max()))
    for j, color in enumerate(("#67e4bc", "#ffa557")):
        y = 465 - 60 * loads[:, j] / lim
        brush.line(list(zip(xs, y)), fill=color, width=2)
    peak = loads.max(1).argmax()
    dest = media / f"D04-{name}.mp4"
    poster = dest.with_suffix(".png")
    with tempfile.TemporaryDirectory(dir=media) as work:
        stage = Path(work) / dest.name
        frames = imageio_ffmpeg.write_frames(
            str(stage),
            (672, 480),
            fps=30,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            ffmpeg_log_level="error",
        )
        frames.send(None)
        try:
            for j, (u, f) in enumerate(zip(xs, loads)):
                frame = base.copy()
                frame.paste(Image.fromarray(np.hstack(rgb[j])).resize((672, 336)), (0, 24))
                brush = ImageDraw.Draw(frame)
                brush.text((10, 367), f"step {j:04d}  |  {j/30:6.2f} s  |  {phase[j]}", fill="white")
                brush.text((355, 367), f"left {f[0]:6.2f} N", fill="#67e4bc")
                brush.text((475, 367), f"right {f[1]:6.2f} N", fill="#ffa557")
                brush.text((10, 385), f"max {lim:.2f} N", fill="#91b0ca")
                brush.line((u, 401, u, 468), fill="white")
                if j == peak:
                    frame.save(poster)
                frames.send(frame.tobytes())
        finally:
            frames.close()
        if imageio_ffmpeg.count_frames_and_secs(str(stage))[0] != len(phase):
            raise ValueError("Incomplete D04 diagnostic")
        stage.replace(dest)
    return {e.suffix[1:]: dict(file=e.name, sha256=digest(e)) for e in (dest, poster)}


def load_snapshot(step, loads, contacts):
    """Peak pad and its centre of normal load in local pad coordinates."""
    pad = int(loads[step].argmax())
    samples = contacts[(contacts[:, 0] == step) & (contacts[:, 1] == pad)]
    total = float(samples[:, 4].sum(dtype=np.float64))
    if not np.isclose(total, loads[step, pad], rtol=1e-7, atol=1e-8):
        raise ValueError("D04 load does not match selected contact rows")
    center = None
    if total > 0:
        center = np.average(samples[:, 2:4].astype(float), weights=samples[:, 4], axis=0).tolist()
    return dict(
        step=step,
        loads_N=loads[step].tolist(),
        pad=("left", "right")[pad] if total else None,
        centroid_mm=center,
    )


def pull_events(phase, loads, contacts):
    """Use the phase that produced each pre-action observation, not the next command label."""
    events = {}
    for name in ("pull_73", "pull_96"):
        indices = np.flatnonzero(phase == name)
        if not len(indices):
            continue
        peak = int(indices[loads[indices].max(axis=1).argmax()])
        events[name] = dict(
            entry=load_snapshot(int(indices[0]), loads, contacts),
            peak=load_snapshot(peak, loads, contacts),
        )
    return events


def diagnose(base, record, output, *, video=False):
    raw = base / record["raw"]
    score = read(raw / "score.json")
    if (
        record["code"] != "D04"
        or score["task"] != "D04"
        or score["slot"] != record["case"]
        or score["accepted"] != record["expert"]["passed"]
        or "score.json" not in record["inventory"]
    ):
        raise ValueError("Unexpected cabinet case")
    rows = []
    for rel, result in zip(score["paths"], score["results"], strict=True):
        folder = (raw / rel).resolve()
        if not folder.is_relative_to(raw):
            raise ValueError("Invalid cabinet path")
        for name in ("pilot.npz", "contact_stream.npz"):
            if str(Path(rel) / name) not in record["inventory"]:
                raise ValueError("Unverified cabinet input")
        with np.load(folder / "contact_stream.npz", allow_pickle=False) as z:
            phase = z["phase"]
            if int(z["hz"]) != 30:
                raise ValueError("Unexpected cabinet clock")
            contacts, loads, _ = organize(newton_contacts(z, len(phase), False), len(phase), False)
            i = int(loads.max(axis=1).argmax())
            row = dict(
                name=folder.name,
                pull_events=pull_events(phase, loads, contacts),
                peak_N=float(loads.max()),
                step=i,
                phase=str(phase[i]),
                accepted=result["accepted"],
                failure=result["extra"]["failures"],
                camera=result["extra"]["camera_pair_steps"],
                routing=result["extra"]["routing_pair_steps"],
            )
            if video:
                row["preview"] = movie(
                    folder / "pilot.npz", z, phase, loads, output / "diagnostics", folder.name
                )
            rows.append(row)
    return rows
