"""ObjectFolder audio-only reproduction, Newton mesh drops, and bounded CPU/GPU benchmarks."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time
import types

from importlib.metadata import version
import numpy as np
from scipy.io import wavfile
import torch

from hardware.sensors.audio_object import ObjectFolderAudio as AudioObject
from hardware.sensors.audio_modal import ModalStream
from tools.audio_validation.physics import drop

SR = 44100






def benchmark(obj, xyz, device):
    def sync():
        if device.startswith('cuda'):
            torch.cuda.synchronize()
    hop = 882
    t = torch.arange(hop, device=device) / SR
    basis = torch.exp((-obj.d[:, None] + 2j * math.pi * obj.f[:, None]) * t)
    advance = torch.exp((-obj.d + 2j * math.pi * obj.f) * (hop / SR))
    rows = []
    for n in [1, 32, 128, 512, 1024]:
        positions = np.repeat(xyz[:1], n, axis=0)
        forces = np.tile([0., 0., 1.], (n, 1))
        with torch.inference_mode():
            g = obj.gains(positions, forces)
            state = torch.zeros((n, len(obj.f)), dtype=torch.complex64, device=device)
            # Each chunk includes a fresh impact per environment: intentionally dense events.
            def chunk():
                nonlocal state
                state = state + g
                wave = (state @ basis).imag
                state = state * advance
                return wave
            for _ in range(5): chunk()
            sync()
            trials = []
            for _ in range(10):
                sync(); start = time.perf_counter(); chunk(); sync()
                trials.append(time.perf_counter() - start)
            gain_trials = []
            for _ in range(3):
                sync(); start = time.perf_counter(); obj.gains(positions, forces); sync()
                gain_trials.append(time.perf_counter() - start)
            stream = ModalStream(obj.f, obj.d, sample_rate=SR, num_envs=n, device=device)
            events = [(0, index, row) for index, row in enumerate(g)]
            for _ in range(3):
                stream.render(hop, events)
            stream_trials = []
            for _ in range(5):
                sync(); start = time.perf_counter(); stream.render(hop, events); sync()
                stream_trials.append(time.perf_counter()-start)
            batch_trials = []
            for _ in range(5):
                sync(); start = time.perf_counter(); stream.render_batch(hop, g); sync()
                batch_trials.append(time.perf_counter()-start)
        rows.append(dict(environments=n, modal_chunk_median_ms=float(np.median(trials) * 1000),
                         modal_chunk_p95_ms=float(np.percentile(trials, 95) * 1000),
                         audio_seconds_per_wall_second=float(n * .02 / np.median(trials)),
                         stream_api_chunk_median_ms=float(np.median(stream_trials)*1000),
                         batched_stream_api_chunk_median_ms=float(np.median(batch_trials)*1000),
                         gain_network_median_ms=float(np.median(gain_trials) * 1000)))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--source', type=Path, default=Path('thrid-party/ObjectFolder'), help='official pinned source and demo')
    p.add_argument('--output', type=Path, default=Path('runs/audio/rigid'), help='WAVs and measurements')
    p.add_argument('--device', default='cpu', help='torch device for audio')
    p.add_argument('--physics-device', default='cuda:0', help='Newton simulation device')
    p.add_argument('--seed', type=int, default=7, help='seed for Python, NumPy, Torch and Warp')
    p.add_argument('--threads', type=int, default=2, help='torch CPU threads')
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    import random, warp as wp
    random.seed(a.seed); torch.manual_seed(a.seed); np.random.seed(a.seed); wp.init()
    a.output.mkdir(parents=True, exist_ok=True)
    obj = AudioObject(a.source, a.device)
    xyz = np.load(a.source / 'demo/audio_demo_vertices.npy').reshape(-1, 3)
    force = np.load(a.source / 'demo/audio_demo_forces.npy').reshape(-1, 3)
    reference_gain = obj.gains(xyz, force)
    reference = obj.signal(reference_gain)
    ddsp = types.ModuleType('objectfolder_ddsp')
    ddsp.device = a.device
    ddsp_text = (a.source / 'ddsp_torch.py').read_text()
    # Device placement is the only adaptation to this upstream DSP implementation.
    exec(compile(ddsp_text.replace('.cuda()', '.to(device)'), str(a.source / 'ddsp_torch.py'), 'exec'), ddsp.__dict__)
    with torch.inference_mode():
        fir = ddsp.get_modal_fir(reference_gain, obj.f, obj.d).unsqueeze(1)
        impulse = torch.zeros((len(xyz), SR * 3), device=a.device)
        impulse[:, 0] = 1
        original = ddsp.fft_convolve(impulse, fir).cpu().numpy()
    # Upstream's automatic crop leaves two leading samples from its zero prefix.
    fft_error = float(np.linalg.norm(original[:, 2:2+reference.shape[1]] - reference) / np.linalg.norm(reference))
    g1 = obj.gains(xyz[:1], np.array([[0., 0., 1.]]))
    controls = {}
    for strength in [0., .5, 1., 2.]:
        controls[f'force_{strength:g}'] = obj.signal(obj.gains(xyz[:1], np.array([[0., 0., strength]])))[0]
    controls['direction_x'] = obj.signal(obj.gains(xyz[:1], np.array([[1., 0., 0.]])))[0]
    far_index = int(np.argmax(np.linalg.norm(obj.vertices - xyz[0], axis=1)))
    controls['position_far'] = obj.signal(obj.gains(obj.vertices[far_index:far_index+1], np.array([[0., 0., 1.]])))[0]
    base = controls['force_1']
    rel = lambda x, y: float(np.linalg.norm(x-y) / max(np.linalg.norm(y), 1e-30))
    checks = dict(upstream_fft_relative_l2_under_1e_3=fft_error < 1e-3,
                  zero_force_silent=bool(np.count_nonzero(controls['force_0']) == 0),
                  half_force_linear=rel(controls['force_0.5'], base * .5) < 1e-6,
                  double_force_linear=rel(controls['force_2'], base * 2) < 1e-6,
                  direction_changes_waveform=rel(controls['direction_x'], base) > .01,
                  position_changes_waveform=rel(controls['position_far'], base) > .01,
                  same_input_repeat_identical=bool(np.array_equal(reference, obj.signal(obj.gains(xyz, force)))))
    # Independent float64 scalar mode summation checks the vectorized float32 renderer.
    f, damping = obj.f.cpu().numpy(), obj.d.cpu().numpy()
    t = np.arange(len(base)) / SR
    scalar = sum(float(g) * np.exp(-float(d) * t) * np.sin(2 * np.pi * float(freq) * t)
                 for g, d, freq in zip(g1[0].cpu().numpy(), damping, f))
    scalar_error = rel(base, scalar)
    checks['float64_reference_relative_l2_under_1e_3'] = scalar_error < 1e-3
    events = []
    for clearance in [.08, .32]:
        stream = ModalStream(obj.f, obj.d, sample_rate=SR, device=a.device)
        blocks, pending = [], []

        def on_step(time_s, contact):
            nonlocal pending
            # No future-contact access: render the elapsed block, then schedule
            # the just-observed event at the next integer sample boundary.
            end = math.ceil(time_s*SR-1e-9)
            blocks.append(stream.render(end-stream.sample_cursor, pending)[0].cpu().numpy())
            pending = []
            if contact is not None:
                gain = obj.gains(np.array([contact['vertex_object_m']]),
                    np.array([contact['normal_object']])*contact['onset_step_impulse_ns'])[0]
                pending = [(0, 0, gain)]

        event, trace = drop(a.source, clearance, device=a.physics_device, on_step=on_step)
        episode = np.concatenate(blocks)
        onset = math.ceil(event['time_s']*SR-1e-9)
        name = f'drop_{round(clearance*100)}cm'
        controls[name] = episode
        np.save(a.output / (name + '_trace.npy'), trace)
        event['name'] = name
        event['first_audio_nonzero_s'] = float(np.flatnonzero(episode)[0] / SR)
        checks[name+'_silent_before_contact'] = bool(np.count_nonzero(episode[:onset]) == 0)
        checks[name+'_freefall_timing_within_5ms'] = abs(event['time_s']-event['ideal_freefall_time_s']) < .005
        events.append(event)
    group = lambda name: 'drop' if name.startswith('drop_') else 'controlled_excitation'
    peaks = {g: max(float(abs(x).max()) for n, x in controls.items() if group(n) == g)
             for g in ['drop', 'controlled_excitation']}
    for name, signal in controls.items():
        np.save(a.output / (name + '_raw.npy'), signal)
        wavfile.write(a.output / (name + '.wav'), SR, (signal * .85 / peaks[group(name)]).astype(np.float32))
    for i, signal in enumerate(original):
        wavfile.write(a.output / f'official_demo_{i+1}.wav', SR, (signal * .85 / max(abs(signal))).astype(np.float32))
    # Streaming state carry: two excitation times, compare with explicit shifted impulse responses.
    modes = (-obj.d + 2j * math.pi * obj.f).cpu().numpy().astype(np.complex128)
    state = np.zeros(len(modes), dtype=np.complex128)
    stream = []
    gain_np = g1[0].cpu().numpy()
    hop = 882
    basis = np.exp(modes[:, None] * (np.arange(hop) / SR))
    for frame in range(10):
        if frame in [0, 4]: state += gain_np
        stream.extend((state @ basis).imag)
        state *= np.exp(modes * hop / SR)
    expected = np.zeros(10 * hop)
    for frame in [0, 4]:
        dt = np.arange(len(expected) - frame * hop) / SR
        expected[frame*hop:] += sum(float(g) * np.exp(-float(d)*dt) * np.sin(2*np.pi*float(freq)*dt)
                                   for g, d, freq in zip(gain_np, damping, f))
    stream_error = rel(np.array(stream), expected)
    checks['streaming_relative_l2_under_1e_3'] = stream_error < 1e-3
    metrics = dict(checks=checks, checks_passed=sum(checks.values()), checks_total=len(checks), events=events,
                   sample_rate_hz=SR, modes=len(f), modal_frequency_range_hz=[float(min(f)),float(max(f))],
                   fixed_preview_gain_by_group={g: .85 / peak for g, peak in peaks.items()},
                   reference_relative_l2=scalar_error, upstream_fft_relative_l2=fft_error, streaming_relative_l2=stream_error,
                   direction_relative_l2=rel(controls['direction_x'], base), position_relative_l2=rel(controls['position_far'], base),
                   benchmark=benchmark(obj, xyz, a.device), device=a.device, threads=a.threads,
                   platform=platform.platform(), torch_version=torch.__version__, newton_version=version('newton'), physics_device=a.physics_device, seed=a.seed,
                   source_commit='3c6cd8930b2dcbadb6d94dadf2745c956bdcd236',
                   checkpoint_sha256=hashlib.sha256((a.source/'demo/ObjectFile.pth').read_bytes()).hexdigest(),
                   model_source_sha256=hashlib.sha256((a.source/'AudioNet_model.py').read_bytes()).hexdigest(),
                   limits=['One pretrained demo object; no new material/geometry model training.',
                           'Newton SolverMuJoCo mesh collision; lowest world vertex projected to ground estimates acoustic contact position.',
                           'First contact step force * dt mapped to excitation coefficient; not total collision impulse or calibrated SPL.',
                           'Drop audio is generated synchronously per physics step, with events available at the next sample boundary.',
                           'Official DSP runs with CPU device adaptation; direct streaming renderer compared after its 2-sample delay.',
                           'Fixed WAV gain within each comparison group, different gains between groups; raw arrays preserved.',
                           '20 ms streaming benchmark reuses one object modal basis, excludes physics, file I/O and sensors.',
                           'Public stream API timings include event validation; kernel, gain-network and API times are separate, not full-loop throughput.'])
    (a.output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics), flush=True)
    if not all(checks.values()):
        raise SystemExit('One or more validation checks failed; see metrics.')


if __name__ == '__main__':
    main()
