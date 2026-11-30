"""Exercise cross-dataset continuation through the training CLI and the original ODE normalizer."""
from pathlib import Path

import pytest
import torch
import yaml

from tools import train_charger_action_head as trainer


def test_parent_normalizers_and_fresh_dataset_epoch(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    parent = root/'runs/charger-action-heads/dinov3-ode-v5/policy.pt'
    archive = root/'temp/charger-action-heads/ode-policy-official.zip'
    if not parent.is_file() or not archive.is_file():
        pytest.skip('Requires the pinned source and the trained parent head')
    ck = torch.load(parent, weights_only=True, map_location='cpu')
    cfg = yaml.safe_load((root/'examples/charger-action-heads/dinov3-ode-v6.yml').read_text())
    cfg.update(expected_frames=1, total_updates=2, warmup_updates=1, tensorboard=False)
    config = tmp_path/'training.yml'
    config.write_text(yaml.safe_dump(cfg))

    class Features:
        # No states/commands to fit: the source action and state coordinates are inherited.
        def __init__(self, *args):
            self.times = torch.arange(1)
            self.encoder_sha256 = ck['encoder_sha256']

        def batch(self, indices, device):
            n = len(indices)
            return dict(obs=dict(features=torch.zeros(n,3,2,768,16,16), agent_pos=torch.zeros(n,3,23)),
                        action=torch.zeros(n,11,8), action_mask=torch.ones(n,8,dtype=torch.bool))

    real_training = trainer.TrainingState
    def checked_training(model, *args, **kwargs):
        state = real_training(model, *args, **kwargs)
        for net, name in ((model, 'raw_model'), (state.ema.averaged_model, 'model')):
            saved = {k.removeprefix('normalizer.'): v for k,v in ck[name].items() if k.startswith('normalizer.')}
            current = net.normalizer.state_dict()
            assert saved and current.keys() == saved.keys()
            assert all(torch.equal(tensor, saved[k]) for k, tensor in current.items())
            assert all(not p.requires_grad for p in net.normalizer.parameters())
        return state

    monkeypatch.setattr(trainer, 'ExpertBatches', Features)
    monkeypatch.setattr(trainer, 'TrainingState', checked_training)
    out = tmp_path/'training'
    trainer.main(['--config',str(config),'--head','ode','--archive',str(archive),'--device','cpu',
                  '--output',str(out),'--continue-from',str(parent),'--additional-updates','2'])
    result = torch.load(out/'policy.pt', weights_only=True, map_location='cpu')
    assert result['epoch'] == 2 and result['updates'] == ck['updates'] + 2
    assert result['training']['epoch_origin'] == result['training']['phase_start'] == ck['updates']
    for weights in ('model','raw_model'):
        assert all(torch.equal(v,result[weights][k]) for k,v in ck[weights].items() if k.startswith('normalizer.'))


def test_example_resolves_counts_from_verified_collection(tmp_path):
    import json
    from policy.charger_config import resolve_counts
    cfg=dict(action_mask_field='supervised_action_funnel', dataset_root='.', batch_size=64, minimum_epochs=200,
             expected_episodes=2, expected_frames=None)
    (tmp_path/'audit.json').write_text(json.dumps(dict(episodes=[{},{}], total_frames=82)))
    mask=tmp_path/'mask-audit.json'
    mask.write_text(json.dumps(dict(windows=65, frames=82, updates_per_epoch=2)))
    actual=resolve_counts(cfg,tmp_path)
    assert actual['total_updates']==400 and actual['expected_frames']==82
    assert cfg['expected_frames'] is None
    mask.write_text(json.dumps(dict(windows=65, frames=82, updates_per_epoch=1)))
    with pytest.raises(ValueError,match='counts'):
        resolve_counts(cfg,tmp_path)
