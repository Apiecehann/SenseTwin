"""Reproduce FluidSound and measure bubble-to-audio controls (not a fluid solver)."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from hardware.sensors.audio_bubbles import FluidSoundAudio
from scipy.io import wavfile


def bubble_fixture(path, count=1, radius=.001, start=.05, duration=.25):
    """Independent entrainment events; SI radius/position/time, analytic input frequency."""
    f = math.sqrt(3 * 1.4 * 101325 / 998) / (2 * math.pi * radius)
    lines = []
    for i in range(count):
        x, y, z = (i % 8) * .01, ((i // 8) % 8) * .01, (i // 64) * .01
        lines += [f'Bub {i} {radius:.12g}', f'  Start: N {start:.12g}',
                  f'  {start:.12g} {f:.12g} {x} {y} {z}',
                  f'  {duration:.12g} {f:.12g} {x} {y} {z}',
                  f'  End: C {duration:.12g}']
    path.write_text('\n'.join(lines) + '\n')
    return f


def run_case(exe, input_file, root, name, scheme, sr, timeout):
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    command = [str(exe), str(input_file.resolve()), str(sr), str(scheme)]
    renderer = FluidSoundAudio(exe, sample_rate=sr, scheme=scheme)
    try:
        data, timing = renderer.render(input_file, out, timeout=timeout)
    except TimeoutError:
        result = dict(name=name, status='timeout', timeout_s=timeout, command=command)
        (out / 'metrics.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        return result, None
    peak = float(np.max(np.abs(data)))
    result = dict(name=name, status='ok' if peak > 0 else 'invalid', returncode=0, **timing,
                  input_sha256=hashlib.sha256(input_file.read_bytes()).hexdigest(), samples=len(data),
                  wall_s_per_audio_s=timing['wall_s']/timing['audio_s'], finite=True,
                  raw_peak=peak, raw_rms=float(np.sqrt(np.mean(data ** 2))),
                  first_nonzero_s=float(np.flatnonzero(np.abs(data)>peak*1e-8)[0]/sr) if peak else None,
                  raw_sha256=hashlib.sha256(data.tobytes()).hexdigest())
    if peak:
        wavfile.write(out / 'preview.wav', sr, (data * (.85 / peak)).astype(np.float32))
        np.save(out / 'raw.npy', data)
    (out / 'output.txt').unlink()
    (out / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    return result, data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--source', type=Path, default=Path('thrid-party/FluidSound'), help='pinned upstream source')
    p.add_argument('--executable', type=Path, default=Path('assets/tools/fluid-sound/runFluidSound'), help='unmodified official executable')
    p.add_argument('--output', type=Path, default=Path('runs/audio/liquid'), help='measurements and WAVs')
    p.add_argument('--sample-rate', type=int, default=48000, help='audio sampling rate in Hz')
    p.add_argument('--timeout', type=float, default=180, help='maximum wall seconds per case')
    p.add_argument('--stage', choices=['smoke', 'full'], default='smoke', help='single bubbles or official scene and size sweep')
    p.add_argument('--bubble-file', type=Path, default=None, help='replace built-in cases with this trajectory, in both schemes')
    a = p.parse_args(argv)
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    exe = a.executable.resolve()
    fixtures = root / 'inputs'
    fixtures.mkdir(exist_ok=True)
    cases, checks = [], {}
    if a.bubble_file is not None:
        for scheme in [0, 1]:
            metric, _ = run_case(exe, a.bubble_file, root, f'provided_scheme{scheme}', scheme, a.sample_rate, a.timeout)
            cases.append(metric)
        checks['both_schemes_finished_with_finite_nonzero_audio'] = all(c['status'] == 'ok' for c in cases)
    elif a.stage == 'smoke':
        signals = {}
        for radius in [.001, .002]:
            name = f'bubble_{round(radius * 1000)}mm'
            path = fixtures / (name + '.txt')
            expected = bubble_fixture(path, radius=radius)
            for scheme in [0, 1]:
                metric, data = run_case(exe, path, root, name + f'_scheme{scheme}', scheme, a.sample_rate, a.timeout)
                if data is not None:
                    segment = data[int(.051 * a.sample_rate):int(.1 * a.sample_rate)]
                    spectrum = abs(np.fft.rfft(segment * np.hanning(len(segment)), n=131072))
                    observed = float(np.argmax(spectrum) * a.sample_rate / 131072)
                    metric.update(input_frequency_hz=expected, measured_peak_hz=observed)
                    checks[name + f'_frequency_{scheme}'] = abs(observed / expected - 1) < .03
                    signals[name + str(scheme)] = data
                cases.append(metric)
        for radius in [1, 2]:
            k = f'bubble_{radius}mm'
            if k + '0' in signals and k + '1' in signals:
                relative = float(np.linalg.norm(signals[k+'0'] - signals[k+'1']) / np.linalg.norm(signals[k+'0']))
                checks[k + '_single_bubble_coupling_equivalence'] = relative < 1e-5
                cases.append(dict(name=k+'_equivalence', relative_l2=relative))
        shifted_path = fixtures / 'bubble_delayed.txt'
        bubble_fixture(shifted_path, start=.1)
        metric, shifted = run_case(exe, shifted_path, root, 'bubble_delayed', 1, a.sample_rate, a.timeout)
        cases.append(metric)
        if shifted is not None and 'bubble_1mm1' in signals:
            offset = round(.05 * a.sample_rate)
            baseline = signals['bubble_1mm1'][:-offset]
            error = float(np.linalg.norm(shifted[offset:] - baseline) / np.linalg.norm(baseline))
            metric['shift_relative_l2'] = error
            checks['event_delay_shifts_sound_by_50ms'] = error < .001
            checks['no_sound_before_bubble_birth'] = bool(np.count_nonzero(shifted[:round(.1*a.sample_rate)]) == 0)
        checks['all_smoke_cases_finished'] = len(signals) == 4 and shifted is not None
    else:
        scene = a.source / 'Scenes/GlassPour/trackedBubInfo.txt'
        for scheme in [0, 1]:
            metric, _ = run_case(exe, scene, root, f'glass_pour_scheme{scheme}', scheme, a.sample_rate, a.timeout)
            cases.append(metric)
        for count in [1, 16, 64, 128]:
            path = fixtures / f'bubbles_{count}.txt'
            bubble_fixture(path, count=count)
            for scheme in [0, 1]:
                metric, _ = run_case(exe, path, root, f'scale_{count}_scheme{scheme}', scheme, a.sample_rate, a.timeout)
                metric['simultaneous_bubbles'] = count
                cases.append(metric)
        checks['all_cases_finished_with_finite_nonzero_audio'] = all(c['status'] == 'ok' for c in cases)
    stage = 'provided' if a.bubble_file is not None else a.stage
    payload = dict(stage=stage, cases=cases, checks=checks, platform=platform.platform(),
                   cpu=platform.processor(), source_commit='10c8b0db45ac04038cb8b6ff625b52f169ff60f7',
                   numpy_version=np.__version__, threads={k: os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']},
                   limits=['Given bubble trajectories; no online liquid simulation or bubble tracker.',
                           'Single-bubble frequency is supplied from the analytic formula by this harness.',
                           'Wall time includes program startup and text output; not pure solver kernel time.',
                           'Official sum of volume accelerations, not calibrated microphone pressure.',
                           'WAV previews peak normalized; use raw.npy for amplitude comparisons.'])
    (root / (stage + '.json')).write_text(json.dumps(payload, indent=2) + '\n')
    if checks and not all(checks.values()):
        raise SystemExit('One or more validation checks failed; see saved metrics.')


if __name__ == '__main__':
    main()
