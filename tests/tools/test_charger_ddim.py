"""Refuse silently mixing incompatible demonstration contracts."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from tools.charger_ddim import compatible


def dataset_contract():
    return SimpleNamespace(space='joint', representation='absolute', fps=30,
        state_layout=('policy.joint_pos',), action_layout=('arm.target',), robot='franka_panda',
        videos=('scene',), source={'spec_hash': 'charger', 'task_id': 'ChargerSocket',
                                   'observation_groups': ['policy', 'privileged']})


@pytest.mark.parametrize('field,value', [
    ('space', 'ee'), ('representation', 'delta'), ('fps', 20),
    ('state_layout', ('privileged.object_position',)), ('action_layout', ('arm.velocity',)),
    ('robot', 'another_robot'), ('videos', ('wrist',)),
])
def test_refuses_different_contract(field, value):
    first = dataset_contract()
    other = deepcopy(first)
    setattr(other, field, value)
    with pytest.raises(ValueError):
        compatible(first, other)


@pytest.mark.parametrize('field', ['spec_hash', 'task_id', 'observation_groups'])
def test_refuses_different_identity(field):
    first = dataset_contract()
    other = deepcopy(first)
    other.source[field] = 'wrong'
    with pytest.raises(ValueError, match=field):
        compatible(first, other)


def test_accepts_same_contract_with_distinct_provenance():
    first = dataset_contract()
    other = deepcopy(first)
    other.source['seed'] = 42
    compatible(first, other)


def test_collect_only_never_starts_training(tmp_path, monkeypatch):
    from tools import charger_ddim
    import json
    import export
    import yaml

    task = tmp_path / 'task.yml'
    task.write_text(yaml.safe_dump({'task': 'ChargerSocket'}))
    cfg = dict(output='study', task_config=str(task), demonstrations=2,
               max_attempts=2, collection_seed=100, initial_offset_m=.015,
               support_offset_m=0., initial_yaw_deg=5.)
    for index in range(2):
        attempt = tmp_path / 'study' / 'attempts' / f'{index:03d}'
        (attempt / 'runs').mkdir(parents=True)
        (attempt / 'runs' / 'expert.h5').touch()
        (attempt / 'collect-result.json').write_text(json.dumps({'returncode': 0}))
    monkeypatch.setattr(charger_ddim, 'ROOT', tmp_path)
    monkeypatch.setattr(export, 'read_dataset',
                        lambda path: SimpleNamespace(rows=[SimpleNamespace(success=True)]))
    monkeypatch.setattr(charger_ddim, 'merge_successes',
                        lambda paths, destination: destination / 'expert.h5')

    def reject_child(*args, **kwargs):
        pytest.fail('Collection-only execution started an unexpected subprocess')

    monkeypatch.setattr(charger_ddim, 'run_child', reject_child)
    statuses = []
    charger_ddim.execute(cfg, lambda **values: statuses.append(values), collect_only=True)
    assert statuses[-1]['stage'] == 'collected'
    assert statuses[-1]['demonstrations'] == 2
    assert statuses[-1]['training_started'] is False
