"""Check the causal recovery window and the executed action history at deployment."""
import json
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from torch import nn

from policy import charger_action_heads as heads
from policy import charger_data


def test_training_uses_the_live_start_and_excludes_intervening_probe(tmp_path, monkeypatch):
    mask = np.array([True, True, False, True, True, False, True, True, True, True])
    action = np.zeros((len(mask), 8), dtype='float32')
    action[:, 0] = np.arange(len(mask)) * .1
    action[:, 7] = np.linspace(1, -1, len(mask))
    pos = np.zeros((len(mask), 25), dtype='float32')
    pos[0, :7] = .15
    (tmp_path / 'dataset').mkdir()
    with h5py.File(tmp_path / 'dataset/franka_panda.h5', 'w') as h:
        for i in range(2):
            grp = h.create_group(f'episode_{i:04d}')
            grp.attrs['meta'] = json.dumps({'seed': i})
            grp['observation.state'] = pos
            grp['action'] = action
            grp['supervised_action'] = mask
    episodes = [dict(seed=i, frames=len(mask)) for i in range(2)]
    (tmp_path / 'audit.json').write_text(json.dumps(dict(total_frames=2*len(mask), episodes=episodes)))
    meta = dict(encoder_sha256='test', image_mean=[], image_std=[], input_size=[],
                episodes=[dict(name=f'episode_{i:04d}', seed=i, length=len(mask)) for i in range(2)])
    monkeypatch.setattr(charger_data, 'load_spatial_cache', lambda *args: (tmp_path, meta))
    monkeypatch.setattr(charger_data.SpatialFeatureStore, '__init__',
                        lambda self, *args: setattr(self, 'shape', (2*len(mask), 2, 1)))
    monkeypatch.setattr(charger_data, 'spatial_host_batch', lambda store, rows, pinned: torch.zeros(*rows.shape, 2, 1))
    cfg = dict(dataset_root=str(tmp_path), expected_frames=2*len(mask), expected_episodes=2,
               spatial_neck='lite_hybrid_spatial', state_dim=25, grip_history_frames=4,
               history_frames=3, execute_steps=4, max_joint_lag=.08, action_mask=True,
               expert_prefix=True, align_ode_start=True)
    dataset = charger_data.ExpertBatches(cfg, 'ode')
    assert dataset.times.tolist() == [0, 1, 3, 4, 6] * 2
    for i, t in enumerate(dataset.times.tolist()):
        batch = dataset.host_batch(torch.tensor([i]))
        valid = mask[t:t+4].tolist()
        expected_mask = [all(valid[:j+1]) for j in range(4)]
        assert batch['action_mask'][0].tolist() == expected_mask
        prior = action[t-1, :7] if t else pos[0, :7]
        expected = pos[t, :7] + np.clip(prior - pos[t, :7], -.08, .08)
        np.testing.assert_allclose(batch['action'][0, 2, :7], expected, atol=1e-7)
        np.testing.assert_array_equal(batch['action'][0, 3:, :7], action[t:t+4, :7])
        np.testing.assert_array_equal(batch['action'][0, 2:6, 7], action[t:t+4, 7])
        history = ([1.] * 4 + action[:t, 7].tolist())[-4:]
        np.testing.assert_allclose(batch['obs']['agent_pos'][0, -1, -2:],
                                   [history[-1], np.mean(history)], atol=1e-7)


def test_replan_uses_issued_gripper_history_and_measured_arm_target(tmp_path, monkeypatch):
    from policy import actions, umi_vision

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.starts = []
            self.observations = []
            self.carry = 0

        def predict_action(self, obs, *, a0, n_steps, eps_center):
            self.starts.append(a0.clone())
            self.observations.append(obs['agent_pos'].clone())
            grip = torch.arange(self.carry, self.carry+n_steps)[None].float()/10
            self.carry += n_steps
            return dict(action=torch.ones(1, n_steps, 8), grip_state=grip)

        def reset(self):
            self.carry = 0

    class Vision(nn.Module):
        def __init__(self, name):
            super().__init__()

        def forward(self, x):
            return x.new_zeros(len(x), 2)

        def fingerprint(self):
            return 'fixed'

    monkeypatch.setattr(heads, 'make_policy', lambda *args: Head())
    monkeypatch.setattr(umi_vision, 'FrozenSpatialVision', Vision)
    monkeypatch.setattr(actions, 'in_channel', lambda a, *args, **kwargs: a)
    config = dict(cameras=['scene', 'wrist'], history_frames=3, execute_steps=8, vision_model='stub',
                  state_dim=25, grip_history_frames=4, max_joint_lag=.08, align_ode_start=True)
    file = tmp_path / 'policy.pt'
    torch.save(dict(format='charger-action-head-v1', config=config, method='ode', model={}, encoder_sha256='fixed'), file)
    ctl = heads.ChargerActionController(file, 'cpu', 123, image_transport=dict(encoding='raw'), replan_steps=4)
    q = torch.zeros(1, 7)
    target = torch.full_like(q, -.3)
    robot = SimpleNamespace(joint_pos=SimpleNamespace(torch=q), joint_pos_target=SimpleNamespace(torch=target))
    views = SimpleNamespace(name='camera', terms=['scene', 'wrist'], image_shape=(2, 2))
    pixels = torch.zeros(1, 2, 2, 2, 3, dtype=torch.uint8)
    env = SimpleNamespace(num_envs=1, arm_joint_ids=range(7), scene={'robot': SimpleNamespace(data=robot)},
                          spec=SimpleNamespace(observations=SimpleNamespace(groups=[views])),
                          observation_manager=SimpleNamespace(compute_group=lambda key: pixels if key=='camera' else torch.zeros(1,16)))
    issued = torch.stack([ctl.act(env)[0, -1] for _ in range(5)])
    torch.testing.assert_close(issued, torch.arange(5).float() / 10)
    torch.testing.assert_close(ctl.model.starts[0], q)
    torch.testing.assert_close(ctl.model.starts[1], torch.full_like(q, -.08))
    torch.testing.assert_close(ctl.model.observations[1][0,-1,-2:], torch.tensor([.3,.15]))
    ctl.reset()
    assert ctl.act(env)[0,-1] == 0
    torch.testing.assert_close(ctl.model.observations[-1][0,-1,-2:], torch.ones(2))
