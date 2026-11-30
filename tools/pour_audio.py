"""Validate online cup-action/liquid/audio feedback in the platform's Newton environment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def upright(t):
    return 0.


def pour(t):
    import numpy as np
    return float(np.deg2rad(100)*np.clip((t-.3)/.7, 0., 1.))


def stop(t):
    import numpy as np
    return float(np.deg2rad(100)*min(np.clip((t-.3)/.7, 0., 1.), np.clip((1.47-t)/.4, 0., 1.)))


CONTROLS = dict(upright=upright, pour=pour, stop=stop)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--output', type=Path, default=Path('runs/audio/pouring'), help='output directory')
    p.add_argument('--device', default='cuda:0', help='Newton MPM device; audio uses CPU')
    p.add_argument('--seed', type=int, default=7, help='scene and sub-grid acoustics seed')
    p.add_argument('--physics-hz', type=int, default=240, help='physics and observation steps per second')
    p.add_argument('--sample-rate', type=int, default=48000, help='audio sample rate in Hz')
    p.add_argument('--voxel-size', type=float, default=.01, help='MPM voxel width in m')
    p.add_argument('--duration', type=float, default=3., help='simulation seconds per control')
    p.add_argument('--threads', type=int, default=2, help='Torch CPU threads')
    p.add_argument('--controls', nargs='+', choices=tuple(CONTROLS), default=list(CONTROLS), help='control scenarios')
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if a.duration <= 0 or a.threads <= 0:
        p.error('duration and threads must be positive')
    import numpy as np
    import torch
    import warp as wp
    from scipy.io import wavfile
    from tasks.pour_audio.env import PourAudioEnv
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.set_num_threads(a.threads)
    wp.init()  # Scene sampling uses deterministic grids; radii use a local seeded Generator.
    a.output.mkdir(parents=True, exist_ok=True)
    steps = round(a.duration*a.physics_hz)
    if steps < 1:
        p.error('duration must include at least one physics step')
    metrics, waves = {}, {}
    for name in a.controls:
        start = time.perf_counter()
        env = PourAudioEnv(seed=a.seed, device=a.device, physics_hz=a.physics_hz,
                          sample_rate=a.sample_rate, voxel_size=a.voxel_size)
        init_wall = time.perf_counter()-start
        blocks, rows = [], []
        frames = [env.fluid.state.particle_q.numpy()]
        poses = [env.fluid.state.body_q.numpy()[env.fluid.cup]]
        frame_times = [0.]
        start = time.perf_counter()
        for step in range(steps):
            angle = CONTROLS[name]((step+1)/a.physics_hz)
            obs = env.step(angle)
            blocks.append(obs['audio'])
            rows.append([obs['time_s'], angle, obs['received_ml'], obs['new_arrivals']])
            if step % max(1, a.physics_hz//30) == 0:
                frames.append(obs['particle_position_m'])
                poses.append(obs['cup_pose'])
                frame_times.append(obs['time_s'])
        loop_wall = time.perf_counter()-start
        wave = np.concatenate(blocks)
        wave_start = np.flatnonzero(wave)
        arrivals = env.arrival_history
        energetic = [row for row in arrivals if row['incident_energy_j'] > 0]
        first_event = energetic[0]['time_s'] if energetic else None
        last_event = energetic[-1]['time_s'] if energetic else None
        first_audio = float(wave_start[0]/a.sample_rate) if len(wave_start) else None
        checks = dict(finite_audio=bool(np.isfinite(wave).all()),
                      causal_onset=first_audio is None or (first_event is not None and first_audio >= first_event),
                      particle_count_conserved=all(len(frame) == len(frames[0]) for frame in frames),
                      particles_above_floor=all(float(frame[:, 2].min()) > -.015 for frame in frames))
        if name == 'upright':
            checks['no_transfer'] = not arrivals
            checks['silent'] = not len(wave_start)
        elif a.duration >= 2.5:
            checks['liquid_transferred'] = len(arrivals) > 0
            checks['audio_generated'] = len(wave_start) > 0
            checks['quiet_after_transfer_ends'] = bool(last_event is not None and
                last_event < (steps/a.physics_hz)-.25 and
                np.max(np.abs(wave[-a.sample_rate//10:])) < max(1e-12, np.max(np.abs(wave))*1e-4))
        result = dict(checks=checks, control=name, sample_rate_hz=a.sample_rate,
            physics_hz=a.physics_hz, simulated_s=steps/a.physics_hz, init_wall_s=init_wall,
            loop_wall_s=loop_wall, physics_wall_s=env.physics_wall_s, audio_wall_s=env.audio_wall_s,
            loop_wall_s_per_sim_s=loop_wall/(steps/a.physics_hz), source_particles=env.fluid.source_count,
            pool_particles=env.fluid.pool_count, received_particles=len(arrivals),
            received_ml=obs['received_ml'], first_event_s=first_event, last_event_s=last_event,
            first_audio_s=first_audio, raw_peak=float(np.max(np.abs(wave))), seed=a.seed,
            acoustic_model='sub-grid uncoupled bubble bank; uncalibrated energy-weighted amplitude',
            physics_model='Newton SolverImplicitMPM water-like material; prescribed kinematic cup')
        folder = a.output/name
        folder.mkdir(exist_ok=True)
        np.save(folder/'audio_raw.npy', wave)
        np.savez_compressed(folder/'trajectory.npz', particle_position_m=np.asarray(frames),
                            cup_pose=np.asarray(poses), frame_time_s=np.asarray(frame_times),
                            step_rows=np.asarray(rows), source_count=env.fluid.source_count)
        (folder/'arrivals.json').write_text(json.dumps(arrivals, indent=2)+'\n')
        from hardware.sensors.audio_pouring import export_fluid_sound_bubbles
        export_fluid_sound_bubbles(arrivals, folder/'approximate_bubbles.txt', steps/a.physics_hz)
        metrics[name], waves[name] = result, wave
        print(json.dumps(result), flush=True)
        del env
    gain = .85/max((float(np.max(np.abs(w))) for w in waves.values()), default=1.) if any(w.any() for w in waves.values()) else 1.
    for name, wave in waves.items():
        wavfile.write(a.output/name/'preview.wav', a.sample_rate, (wave*gain).astype(np.float32))
        metrics[name]['shared_preview_gain'] = gain
        (a.output/name/'metrics.json').write_text(json.dumps(metrics[name], indent=2)+'\n')
    (a.output/'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
    comparisons = {}
    if set(CONTROLS).issubset(metrics) and a.duration >= 2.5:
        comparisons['tilt_back_reduces_transfer'] = 0 < metrics['stop']['received_ml'] < metrics['pour']['received_ml']
    (a.output/'comparisons.json').write_text(json.dumps(comparisons, indent=2)+'\n')
    from visualization.audio_validation import write_pouring_report
    write_pouring_report(a.output)
    if not all(all(row['checks'].values()) for row in metrics.values()) or not all(comparisons.values()):
        raise SystemExit('Online pouring checks failed; inspect metrics and particle trajectories.')


if __name__ == '__main__':
    main()
