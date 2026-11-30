"""Add measured physical traces to a native presentation video (docs/11-recording §15)."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from recording.reader import read_recording
from tools.video_from_recording_reader import recording_path

LABELS = {
    "push": ("FRICTION PUSH", "Contact push / release / settle"),
    "button": ("SPRING BUTTON", "Passive spring / press / hold / release / return"),
    "peg": ("PEG INSERTION", "Tabletop pickup / alignment / insertion / release"),
    "drawer": (
        "DRAWER CYCLE",
        "Fixed cabinet / passive guide / open / close / release",
    ),
    "thread": (
        "THREAD ADVANCE AND REMOVAL",
        "Original meshes / 2 mm per rev / no weld / released retention",
    ),
    "ikea": (
        "IKEA TABLE ASSEMBLY",
        "Four legs / measured seating enables a fixed constraint",
    ),
}

TASK_IDS = {
    "push": "OSL-PushBlock-Warp-v0",
    "button": "OSL-SpringButton-Warp-v0",
    "peg": "OSL-PegInsert-Warp-v0",
    "drawer": "OSL-DrawerCycle-Warp-v0",
    "thread": "OSL-ThreadCycle-Warp-v0",
    "ikea": "OSL-IkeaTable-Warp-v0",
}


def traces(recording, kind, start, end):
    """Return measured motion panels in physical units, with no commanded trajectory."""
    if kind in ("thread", "ikea"):
        a = recording.channel("observation/privileged.scene_state")[start:end, 0]
        if kind == "ikea":
            return [
                ("Connected legs", a[:, 65:69].sum(axis=1), "count"),
                (
                    "Actual accumulated turn, sum of legs",
                    a[:, 69:73].sum(axis=1) / (2 * np.pi),
                    "rev",
                ),
            ]
        leg = recording.channel("scene/leg_0/pose")[start:end, 0]
        top = recording.channel("scene/tabletop/pose")[start:end, 0]
        x, y, z, w = top[:, 3:].T
        axis = np.stack(
            (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), axis=1
        )
        height = np.sum((leg[:, :3] - top[:, :3]) * axis, axis=1)
        engaged_region = (a[:, 30] > 0) & (height < 0.04) & (height <= a[:, 27] + 0.001)
        advance = np.where(engaged_region, 1000 * (a[:, 27] - height), np.nan)
        turn = np.where(engaged_region, (a[:, 26] - a[:, 28]) / (2 * np.pi), np.nan)
        return [
            ("Axial advance after entry, near stud", advance, "mm"),
            ("Actual rotation after entry, near stud", turn, "rev"),
        ]
    a = recording.channel("observation/privileged.scene_state")[start:end, 0]
    if kind == "push":
        return [
            (
                "Distance to target",
                1000 * np.linalg.norm(a[:, :2] - a[:, 13:15], axis=1),
                "mm",
            ),
            ("Block speed", 1000 * np.linalg.norm(a[:, 7:10], axis=1), "mm/s"),
        ]
    if kind == "button":
        return [
            ("Button depression", -1000 * a[:, 3], "mm"),
            ("Spring + damper force", a[:, 5], "N"),
        ]
    if kind == "drawer":
        return [
            ("Drawer opening", -1000 * a[:, 3], "mm"),
            ("Drawer speed", 1000 * a[:, 4], "mm/s"),
        ]
    return [
        ("Peg axial height", 1000 * a[:, 15], "mm"),
        ("Radial alignment error", 1000 * np.linalg.norm(a[:, 13:15], axis=1), "mm"),
    ]


def annotate(args):
    """Keep all source video frames at original speed and overlay measured curves."""
    recording = read_recording(recording_path(Path(args.recording)))
    if recording.identity.get("task_id") != TASK_IDS[args.kind]:
        raise ValueError("trace kind does not match the recorded task")
    if not 0 <= args.episode < len(recording.events):
        raise ValueError("episode index is outside the recording")
    event = recording.events[args.episode]
    window = recording.episode_rows(event)
    start, end = window.start, window.stop
    if event.env_id != 0:
        raise ValueError("this single-scene annotation expects environment zero")
    source = Path(args.video)
    out = Path(args.output)
    if out.exists():
        raise ValueError(f"output already exists: {out}")
    reader = imageio_ffmpeg.read_frames(str(source))
    try:
        meta = next(reader)
    finally:
        reader.close()
    width, height = meta["size"]
    fps = float(recording.fps)
    duration = (end - start) / fps
    if max(width, height) < 2048 or abs(meta["fps"] - fps) > 0.01:
        raise ValueError("input must be native 2K and use the recording frame rate")
    if abs(meta["duration"] - duration) > 2 / fps:
        raise ValueError("input video must represent exactly the selected episode")
    work = Path("temp/physical-video") / out.stem
    work.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel_height = 240
    plt.rcParams.update(
        {
            "font.size": 12,
            "text.color": "#e6edf3",
            "axes.labelcolor": "#e6edf3",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "axes.edgecolor": "#475569",
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(width / 100, panel_height / 100), dpi=100, facecolor="#101923"
    )
    t = np.arange(end - start) / fps
    panels = traces(recording, args.kind, start, end)
    jaw = recording.channel("diagnostics/force/jaw")[start:end, 0]
    panels.append(("Largest finger contact resultant", np.max(jaw, axis=-1), "N"))
    for ax, (name, values, unit), color in zip(
        axes, panels, ("#4dd4ac", "#ffba69", "#90baff")
    ):
        ax.set_facecolor("#101923")
        ax.plot(t, values, color=color, lw=1.8)
        ax.set_title(name, color="#e6edf3", loc="left", fontsize=14)
        ax.set_xlabel("Simulation time [s]")
        ax.set_ylabel(unit)
        ax.set_xlim(0, duration)
        ax.grid(alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
        if args.kind == "thread" and ax is axes[0]:
            ax.text(
                0.02,
                0.06,
                "Thread zone: z <= entry + 1 mm",
                transform=ax.transAxes,
                color="#94a3b8",
                fontsize=10,
            )
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.26, top=0.82, wspace=0.28)
    plot = work / "traces.png"
    fig.savefig(plot, facecolor=fig.get_facecolor())
    bounds = [ax.get_position().bounds for ax in axes]
    plt.close(fig)
    title, note = LABELS[args.kind]
    budget = (
        recording.identity.get("spec", {}).get("metadata", {}).get("episode_length_s")
    )
    if args.kind == "ikea" and budget == 180:
        title = "IKEA TABLE / 180 s CHALLENGE"
    outcome = "PASS" if event.success else "TIMEOUT / INCOMPLETE"
    controller = str(recording.identity.get("controller", "unknown"))
    controller_label = (
        "Scripted reference"
        if controller.endswith("_scripted")
        else f"Controller: {controller}"
    )
    header = Image.new("RGB", (width, 112), "#101923")
    font = ImageFont.truetype(args.font, 25)
    clock_font = ImageFont.truetype(args.font, 28)
    value_font = ImageFont.truetype(args.font, 21)
    short_labels = {
        "push": ("goal", "speed"),
        "button": ("travel", "spring"),
        "peg": ("axial z", "offset"),
        "drawer": ("opening", "speed"),
        "thread": ("advance", "turn"),
        "ikea": ("attached", "total turn"),
    }[args.kind] + ("finger",)
    ImageDraw.Draw(header).multiline_text(
        (28, 12),
        f"{title}   |   {outcome}\n{note}\n"
        f"{controller_label}  |  1x simulation time  |  Native 2K replay",
        font=font,
        fill="white",
        spacing=9,
    )
    graph = "[0:v][1:v]overlay=0:H-h:shortest=1[base];"
    commands = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-loop",
        "1",
        "-i",
        str(plot),
    ]
    label = "base"
    if args.overview:
        overview_reader = imageio_ffmpeg.read_frames(args.overview)
        try:
            overview_meta = next(overview_reader)
        finally:
            overview_reader.close()
        if (
            abs(overview_meta["fps"] - fps) > 0.01
            or abs(overview_meta["duration"] - duration) > 2 / fps
        ):
            raise ValueError("overview must have the same rate and episode duration")
        commands += ["-i", args.overview]
        graph += "[2:v]scale=512:-2[overview];[base][overview]overlay=W-w-24:120:shortest=1[pip];"
        label = "pip"
    marker_height = round(bounds[0][3] * panel_height)
    graph += f"color=c=white@0.7:s=2x{marker_height}:r={fps},format=rgba,split=3[mark0][mark1][mark2];"
    for i, (x, y, w, h) in enumerate(bounds):
        xpos = f"{x*width:.3f}+{w*width:.3f}*min(t/{duration:.6f},1)"
        ypos = height - panel_height + round((1 - y - h) * panel_height)
        graph += f"[{label}][mark{i}]overlay=x='{xpos}':y={ypos}:shortest=1[cursor{i}];"
        label = f"cursor{i}"
    header_index = 3 if args.overview else 2
    commands += [
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x112",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
    ]
    graph += f"[{label}][{header_index}:v]overlay=0:0:shortest=1[v]"
    command = commands + [
        "-filter_complex",
        graph,
        "-map",
        "[v]",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        str(args.crf),
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-frames:v",
        str(end - start),
        "-movflags",
        "+faststart",
        str(out),
    ]
    milestones = (
        recording.channel("observation/privileged.scene_state")[start:end, 0]
        if args.kind == "thread"
        else None
    )
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            for frame in range(end - start):
                stamp = header.copy()
                seconds = frame / fps
                label = f"t = {seconds:07.2f} s"
                draw = ImageDraw.Draw(stamp)
                draw.text(
                    (width - 28, 28), label, anchor="ra", font=clock_font, fill="white"
                )
                if milestones is not None:
                    state = milestones[frame]
                    milestone = (
                        "Released retention verified"
                        if state[32] > 0
                        else (
                            "Thread advance verified"
                            if state[31] > 0
                            else (
                                "Entry observed"
                                if state[30] > 0
                                else "Approach / pickup"
                            )
                        )
                    )
                    draw.text(
                        (width - 28, 52),
                        milestone,
                        anchor="ra",
                        font=value_font,
                        fill="#69dabb",
                    )
                values = "   |   ".join(
                    (
                        f"{name}: {panel[1][frame]:.2f} {panel[2]}"
                        if np.isfinite(panel[1][frame])
                        else f"{name}: --"
                    )
                    for name, panel in zip(short_labels, panels)
                )
                draw.text(
                    (width - 28, 78),
                    values,
                    anchor="ra",
                    font=value_font,
                    fill="#b7dce8",
                )
                process.stdin.write(stamp.tobytes())
        except BrokenPipeError:
            pass
        finally:
            process.stdin.close()
            process.stdin = None
        returncode = process.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
    count, seconds = imageio_ffmpeg.count_frames_and_secs(str(out))
    if count != end - start:
        raise RuntimeError(f"encoded {count} frames, expected {end-start}")
    print(f"{out}: {count} frames, {seconds:.3f} s, {width}x{height}, {outcome}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recording", required=True, help="source recording file or run directory"
    )
    parser.add_argument(
        "--video", required=True, help="native 2K presentation MP4 for this episode"
    )
    parser.add_argument(
        "--overview", default=None, help="same-episode overview MP4 (default: none)"
    )
    parser.add_argument(
        "--kind",
        required=True,
        choices=tuple(LABELS),
        help="physical task trace schema",
    )
    parser.add_argument(
        "--output", required=True, help="new annotated MP4; existing files are refused"
    )
    parser.add_argument(
        "--episode", type=int, default=0, help="recorded episode index (default: 0)"
    )
    parser.add_argument(
        "--crf", type=int, default=16, help="H.264 quality (default: 16)"
    )
    parser.add_argument(
        "--font",
        default="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        help="caption font file (default: DejaVu Sans)",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.crf <= 51:
        parser.error("--crf must be in [0,51]")
    return annotate(args)


if __name__ == "__main__":
    raise SystemExit(main())
