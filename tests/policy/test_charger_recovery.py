"""Proprioception, masked chunks and the two-camera recovery head."""
import numpy as np
import torch
from policy.charger_action_heads import make_projection, tracking_state
from policy.charger_data import ExpertBatches, device_batch


def test_applied_command_history_matches_offline_episode_with_reset():
    torch.manual_seed(12)
    measured=torch.rand(12,7)
    actions=torch.rand_like(measured)
    base=torch.rand(12,16)
    offline=tracking_state(base,measured,torch.cat([measured[:1],actions[:-1]]))
    live=torch.stack([tracking_state(base[i],measured[i],actions[i-1] if i else None) for i in range(12)])
    assert torch.equal(live,offline)
    assert torch.count_nonzero(live[0,16:])==0
    assert torch.equal(live[8,16:],actions[7]-measured[8])


def test_mask_uses_actual_command_rows_across_phase_boundary():
    data=ExpertBatches.__new__(ExpertBatches)
    data.method,data.history,data.chunk='ode',3,8
    data.times=torch.tensor([2])
    data.starts=data.episodes=torch.tensor([0])
    data.commands=torch.zeros(20,8)
    data.initial=torch.zeros(1,7)
    data.states=torch.zeros(20,23)
    data.features=torch.zeros(20,2,4)
    data.supervised=torch.arange(20)>=5
    batch=device_batch(data.host_batch(torch.tensor([0])),'cpu')
    assert batch['action_mask'].tolist()==[[False,False,False,True,True,True,True,True]]


def test_lite_neck_and_historical_neck_widths():
    cfg=dict(cameras=['scene','wrist'],projection_dim=192,feature_shape=[768,16,16],
             spatial_neck='lite_hybrid_spatial',state_dim=23)
    neck=make_projection(cfg)
    assert sum(p.numel() for p in neck.parameters())==902018
    obs=dict(features=torch.zeros(1,2,768,16,16),agent_pos=torch.zeros(1,23))
    assert neck(obs).shape==(1,*neck.output_shape())==(1,407)
    assert make_projection(dict(cameras=cfg['cameras'],projection_dim=16,feature_shape=cfg['feature_shape'],
                                spatial_neck='spatial_softmax')).output_shape()==(48,)
