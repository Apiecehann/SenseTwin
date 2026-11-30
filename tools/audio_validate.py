"""Validate generated rigid-impact or bubble audio inside the platform."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SCENARIOS = {
    'rigid': 'tools.audio_validation.rigid',
    'liquid': 'tools.audio_validation.liquid',
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--scenario', choices=tuple(SCENARIOS), default='rigid', help='validation scenario')
    p.add_argument('--output', type=Path, default=Path('runs/audio'), help='output root; scenario is appended')
    p.add_argument('--device', default='cpu', help='rigid audio inference device')
    p.add_argument('--physics-device', default='cuda:0', help='Newton rigid simulation device')
    p.add_argument('--threads', type=int, default=2, help='Torch CPU threads')
    p.add_argument('--seed', type=int, default=7, help='rigid simulation/inference seed')
    p.add_argument('--stage', choices=['smoke', 'full'], default='smoke', help='liquid validation scope')
    p.add_argument('--sample-rate', type=int, default=48000, help='liquid sample rate; rigid demo uses 44100 Hz')
    p.add_argument('--timeout', type=float, default=180., help='maximum seconds per liquid solver invocation')
    p.add_argument('--bubble-file', type=Path, default=None, help='liquid only: replace built-in cases with this bubble trajectory, in both schemes')
    a = p.parse_args(argv)
    if a.bubble_file is not None and a.scenario != 'liquid':
        p.error('--bubble-file requires --scenario liquid')
    import importlib
    module = importlib.import_module(SCENARIOS[a.scenario])
    options = {
        'rigid': ['--output', str(a.output/'rigid'), '--device', a.device, '--physics-device', a.physics_device,
                  '--threads', str(a.threads), '--seed', str(a.seed)],
        'liquid': ['--output', str(a.output/'liquid'), '--stage', a.stage,
                   '--sample-rate', str(a.sample_rate), '--timeout', str(a.timeout)],
    }
    if a.bubble_file is not None:
        options['liquid'] += ['--bubble-file', str(a.bubble_file)]
    return module.main(options[a.scenario])


if __name__ == '__main__':
    main()
