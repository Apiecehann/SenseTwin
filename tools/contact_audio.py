"""Capture physical contacts and render an offline, seeded audio/video example."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
import newton
from newton.sensors import SensorContact, SensorTiledCamera
from newton.solvers import SolverMuJoCo
import warp as wp

from hardware.sensors.acoustics import ClatterImpact, ContactOnset, synthesize, write_wav
from hardware.sensors.camera import camera_orientation
from hardware.sensors.lens import LensModel
from hardware.sensors.rays import camera_rays

PHYSICS_HZ = 240
VIDEO_HZ = 30


def capture(*, duration_s=3., drop_height_m=.45, initial_speed_m_s=0., device="cuda:0",
            render=True, threshold_n=1.):
    """One actual dynamic cube/plane pair; no task labels or scripted contact times."""
    if duration_s <= 0 or drop_height_m <= .05 or initial_speed_m_s < 0:
        raise ValueError("duration and clearance must be positive; speed must be nonnegative")
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.density = 1000.
    builder.default_shape_cfg.mu = .5
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform((0., 0., drop_height_m), wp.quat_identity()),
                            label="cube")
    builder.add_shape_box(body, hx=.05, hy=.05, hz=.05)
    model = builder.finalize(device=device)
    mass = float(model.body_mass.numpy()[body])
    solver = SolverMuJoCo(model, njmax=200)
    contact = SensorContact(model, sensing_bodies=["cube"])
    contacts = newton.Contacts(solver.get_max_contact_count(), 0, device=model.device,
                              requested_attributes=model.get_requested_contact_attributes())
    state, output, control = model.state(), model.state(), model.control()
    velocity = state.body_qd.numpy()
    velocity[body, 2] = -initial_speed_m_s  # Newton spatial vector: linear, angular.
    state.body_qd.assign(velocity)
    detector = ContactOnset(threshold_n)
    frames, events, trace = [], [], []
    camera = None
    if render:
        camera = SensorTiledCamera(model, default_render_config=SensorTiledCamera.RenderConfig(
            enable_shadows=True))
        camera.utils.create_default_light(direction=wp.vec3(-1., -1., -2.))
        width, height = 480, 360
        lens = LensModel.from_focal_px(500., width=width, height=height)
        eye, look = np.array([.65, -.85, .65]), np.array([0., 0., .20])
        quat = camera_orientation(SimpleNamespace(name="audio", forward=look-eye, up=(0, 0, 1)))
        poses = wp.array(np.array([[list(eye)+list(quat)]], np.float32), dtype=wp.transform, device=device)
        rays = camera_rays(lens, device=device)
        color = camera.utils.create_color_image_output(width, height)

    def frame():
        model.bvh_refit_shapes(state)
        camera.update(state, poses, rays, color_image=color)
        packed = color.numpy()[0, 0]
        frames.append(np.stack([(packed >> (8*c)) & 255 for c in range(3)], -1).astype(np.uint8))

    steps = round(duration_s * PHYSICS_HZ)
    if steps % (PHYSICS_HZ // VIDEO_HZ):
        raise ValueError("duration must span an integer number of video frames")
    for step in range(steps):
        if render and step % (PHYSICS_HZ // VIDEO_HZ) == 0:
            frame()
        before_velocity = state.body_qd.numpy()[body, :3]
        solver.step(state, output, control, None, 1 / PHYSICS_HZ)
        solver.update_contacts(contacts, output)
        contact.update(output, contacts)
        state, output = output, state
        force = contact.total_force.numpy()[0]
        position = state.body_q.numpy()[body, :3]
        time_s = (step + 1) / PHYSICS_HZ
        event = detector.sample(time_s=time_s, pair=("cube", "ground"),
            position_world_m=(float(position[0]), float(position[1]), 0.),
            speed_m_s=max(0., -float(before_velocity[2])), force_world_n=force,
            physics_dt_s=1 / PHYSICS_HZ)
        if event is not None:
            events.append(event)
        trace.append((time_s, float(position[2]), float(before_velocity[2]), *force.tolist()))
    return events, frames, np.asarray(trace), mass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dotnet", type=Path, default=Path("dotnet"), help="dotnet host")
    parser.add_argument("--assembly", type=Path, default=Path("assets/tools/clatter/Clatter.Core.dll"), help="built seeded Clatter CLI")
    parser.add_argument("--output", type=Path, default=Path("runs/phase-one/contact-audio"), help="output directory")
    parser.add_argument("--seed", type=int, default=7, help="audio seed")
    parser.add_argument("--duration-s", type=float, default=3., help="simulation duration, including sound tails")
    parser.add_argument("--drop-height-m", type=float, default=.45, help="initial cube centre height")
    parser.add_argument("--initial-speed-m-s", type=float, default=0., help="initial downward speed")
    parser.add_argument("--primary", default="glass_1", help="cube acoustic material, independent of its appearance")
    parser.add_argument("--secondary", default="stone_4", help="ground acoustic material")
    parser.add_argument("--threshold-n", type=float, default=1., help="contact onset resultant threshold")
    parser.add_argument("--sample-rate", type=int, default=44100, help="PCM sample rate in Hz")
    parser.add_argument("--mix-gain", type=float, default=.25, help="fixed gain across comparisons")
    parser.add_argument("--device", default="cuda:0", help="Newton device")
    args = parser.parse_args(argv)
    capture_start = time.perf_counter()
    events, frames, trace, mass = capture(duration_s=args.duration_s, drop_height_m=args.drop_height_m,
        initial_speed_m_s=args.initial_speed_m_s, device=args.device, threshold_n=args.threshold_n)
    capture_wall_s = time.perf_counter() - capture_start
    generator = ClatterImpact(args.dotnet, args.assembly, primary=args.primary, secondary=args.secondary,
                              mass_kg=mass, sample_rate=args.sample_rate)
    synthesis_start = time.perf_counter()
    pcm, placements = synthesize(events, generator, duration_s=args.duration_s, sample_rate=args.sample_rate,
                                 seed=args.seed, mix_gain=args.mix_gain)
    synthesis_wall_s = time.perf_counter() - synthesis_start
    repeat, _ = synthesize(events, generator, duration_s=args.duration_s, sample_rate=args.sample_rate,
                           seed=args.seed, mix_gain=args.mix_gain)
    if not np.array_equal(pcm, repeat):
        raise RuntimeError("Clatter replay differs for the same events and seed")
    args.output.mkdir(parents=True, exist_ok=True)
    wav = args.output / "contact.wav"
    write_wav(wav, pcm, args.sample_rate)
    silent = args.output / "silent.mp4"
    with imageio.get_writer(silent, fps=VIDEO_HZ, codec="libx264", macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(silent),
                    "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
                    "-t", str(args.duration_s), str(args.output / "contact.mp4")], check=True)
    silent.unlink()
    np.save(args.output / "contact-trace.npy", trace)
    payload = {"events": [asdict(event) for event in events], "placements": placements,
        "seed": args.seed, "sample_rate_hz": args.sample_rate, "physics_hz": PHYSICS_HZ,
        "event_time_uncertainty_s": 1 / PHYSICS_HZ,
        "position_source": "cube centre projected onto ground z=0; geometric estimate",
        "video_fps": VIDEO_HZ, "duration_s": args.duration_s, "mass_kg": mass,
        "primary_acoustic_material": args.primary, "secondary_acoustic_material": args.secondary,
        "mix_gain": args.mix_gain, "threshold_n": args.threshold_n,
        "excitation": "Clatter PCM multiplied by closing_speed / (1 m/s)",
        "dotnet_sha256": hashlib.sha256(generator.executable.read_bytes()).hexdigest(),
        "capture_wall_s": capture_wall_s, "synthesis_wall_s": synthesis_wall_s,
        "clatter_assembly_sha256": hashlib.sha256(args.assembly.read_bytes()).hexdigest(),
        "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest(),
        "peak_fraction": float(np.max(np.abs(pcm.astype(float))) / 32768),
        "replay_identical": True, "trace_columns": ["time_s", "centre_z_m", "pre_step_vz_m_s", "fx_n", "fy_n", "fz_n"]}
    (args.output / "events.json").write_text(json.dumps(payload, indent=2)+"\n")
    print(json.dumps(payload), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
