"""Every requested episode gets the catalogue's step allowance (tasks §22)."""

import json
from types import SimpleNamespace
from tools import audio_suite
from tasks.audio_physical.catalog import TaskDefinition


def test_multiple_episodes_can_all_finish_at_the_per_episode_limit(tmp_path, monkeypatch):
    task = TaskDefinition(5, 'slide', 'rigid', 'sliding', 'test-slide', 'scripted', max_steps=120)
    monkeypatch.setattr(audio_suite, 'ROOT', tmp_path)
    monkeypatch.setattr(audio_suite, 'TASKS', {'slide': task})
    monkeypatch.setattr(audio_suite.time, 'time', lambda: 0.0)

    def run(command, **kwargs):
        episodes = int(command[command.index('--episodes') + 1])
        allowance = int(command[command.index('--max-steps') + 1])
        completed = min(episodes, allowance // 120)
        run_root = command[command.index('--run-root') + 1]
        folder = tmp_path/run_root/'test-slide'/'trial'
        folder.mkdir(parents=True)
        (folder/'summary.json').write_text(json.dumps({'episodes': completed, 'successes': completed}))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(audio_suite.subprocess, 'run', run)
    assert audio_suite.main(['--task', 'slide', '--episodes', '3', '--run-root', str(tmp_path/'runs')]) == 0
    manifest = next((tmp_path/'runs/suite').glob('*/manifest.json'))
    assert json.loads(manifest.read_text())['tasks'][0]['episodes'] == 3
