"""Real Newton actions must change particle transfer and causal generated sound."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pytest


@pytest.mark.slow
def test_online_pour_and_tilt_back_against_upright_control(tmp_path):
    root = Path(__file__).resolve().parents[2]
    command = [sys.executable, 'tools/pour_audio.py', '--output', str(tmp_path),
               '--duration', '3', '--controls', 'upright', 'pour', 'stop']
    result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, (result.stdout+result.stderr)[-8000:]
    metrics = json.loads((tmp_path/'metrics.json').read_text())
    assert metrics['upright']['received_particles'] == 0
    assert 0 < metrics['stop']['received_ml'] < metrics['pour']['received_ml']
    for name in ['pour', 'stop']:
        row = metrics[name]
        assert row['first_event_s'] <= row['first_audio_s'] < row['first_event_s']+1/row['physics_hz']
        raw = np.load(tmp_path/name/'audio_raw.npy')
        assert np.isfinite(raw).all() and raw.any()
        assert not raw[:int(row['first_event_s']*row['sample_rate_hz'])].any()
    assert (tmp_path/'index.html').is_file()
