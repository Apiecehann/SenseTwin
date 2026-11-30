"""A new phase must restore trained weights and moments while restarting its LR."""
import copy
import json
from types import SimpleNamespace
import pytest
import torch
from policy.umi_warmstart import ARCHITECTURE, warmstart


def fixture(tmp_path):
    model = torch.nn.Linear(2,2)
    for name in ('action_scale','action_offset','state_scale','state_offset'):
        model.register_buffer(name,torch.ones(2))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0003)
    model(torch.ones(1,2)).sum().backward()
    optimizer.step()
    ema = copy.deepcopy(model)
    with torch.no_grad():ema.weight.add_(1)
    config = {k:'same' for k in ARCHITECTURE}
    config.update(learning_rate=.00003,input_perturbation=.1)
    path = tmp_path/'last-training.pt'
    torch.save(dict(config=config,model=model.state_dict(),ema=ema.state_dict(),
        optimizer=optimizer.state_dict(),ema_step=233700,epoch=150,updates=233700),path)
    (tmp_path/'provenance.json').write_text(json.dumps({'frozen_encoder_sha256':'fixed'}))
    target = copy.deepcopy(model)
    with torch.no_grad():target.weight.zero_()
    return path,model,ema,target,config


def test_weights_optimizer_ema_and_new_lr_are_preserved(tmp_path):
    path,source,averaged,target,config = fixture(tmp_path)
    target_ema = copy.deepcopy(target)
    optimizer = torch.optim.AdamW(target.parameters(),lr=.00003)
    age = SimpleNamespace(optimization_step=0)
    config['input_perturbation'] = 0.
    result = warmstart(path,config,{'encoder_sha256':'fixed'},target,target_ema,optimizer,age)
    assert torch.equal(target.weight,source.weight)
    assert torch.equal(target_ema.weight,averaged.weight)
    assert age.optimization_step == 233700
    assert optimizer.state and optimizer.param_groups[0]['lr'] == .00003
    assert result['origin_epochs'] == 150 and result['origin_updates'] == 233700
    assert result['input_perturbation_before'] == .1 and result['input_perturbation_after'] == 0.


@pytest.mark.parametrize('mismatch',['architecture','encoder','normalizer'])
def test_incompatible_sources_are_rejected(tmp_path,mismatch):
    path,_,_,target,config = fixture(tmp_path)
    metadata = {'encoder_sha256':'fixed'}
    if mismatch=='architecture':config['horizon']='different'
    if mismatch=='encoder':metadata['encoder_sha256']='other'
    if mismatch=='normalizer':target.action_scale.zero_()
    with pytest.raises(ValueError):
        warmstart(path,config,metadata,target,copy.deepcopy(target),
            torch.optim.AdamW(target.parameters()),SimpleNamespace(optimization_step=0))
