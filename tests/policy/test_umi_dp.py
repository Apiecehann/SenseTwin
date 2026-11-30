"""Check action-time contracts, normalization and scheduling before a real run."""
from pathlib import Path
import numpy as np
import torch
from policy.umi_dp import range_parameters, learning_rate_multiplier, build_head
from policy.umi_data import ExpertWindows


def test_range_roundtrip_and_constant_channels():
    values = torch.tensor([[-2., 3., -1.], [4., 3., 1.]])
    scale, offset = range_parameters(values)
    normalized = values * scale + offset
    assert torch.isfinite(normalized).all()
    assert torch.allclose(normalized[:, 0], torch.tensor([-1., 1.]))
    assert torch.allclose(normalized[:, 1], torch.zeros(2))
    assert torch.allclose((normalized - offset) / scale, values)


def test_scheduler_has_warmup_peak_and_cosine_decay():
    f = lambda step: learning_rate_multiplier(step, warmup=2000, total=10000)
    assert f(0) == 0.
    assert f(1000) == .5
    assert f(2000) == 1.
    assert abs(f(6000) - .5) < 1e-7
    assert f(10000) == 0.


def test_history_action_alignment_and_episode_boundaries(tmp_path):
    metadata = {'episodes': []}
    for episode in range(2):
        base = 100 * episode
        features_path = tmp_path / f'{episode}.npy'
        vectors_path = tmp_path / f'{episode}.npz'
        np.save(features_path, (base + np.arange(8, dtype=np.float32))[:, None, None])
        np.savez(vectors_path, state=(base+np.arange(8, dtype=np.float32))[:, None],
                 action=(base+np.arange(8, dtype=np.float32))[:, None])
        metadata['episodes'].append(dict(feature_path=str(features_path), vectors_path=str(vectors_path)))
    data = ExpertWindows(metadata, history_frames=3, horizon=4)
    assert len(data) == 10
    assert data[0]['states'][:, 0].tolist() == [0., 0., 0.]
    assert data[2]['states'][:, 0].tolist() == [0., 1., 2.]
    assert data[2]['actions'][:, 0].tolist() == [2., 3., 4., 5.]
    assert data[4]['actions'][:, 0].tolist() == [4., 5., 6., 7.]
    assert data[5]['states'][:, 0].tolist() == [100., 100., 100.]


def test_head_loss_sampling_and_checkpoint_roundtrip(tmp_path):
    config = dict(model='siglip2_umi_dp', feature_dim=4, projection_dim=8,
        cameras=['scene','wrist'], history_frames=3, state_dim=2, action_dim=8,
        diffusion_step_embed_dim=16, down_dims=[16,32,64], kernel_size=5,
        n_groups=8, diffusion_steps=50, inference_steps=16, horizon=16, input_perturbation=.1)
    normalizer = dict(state_scale=torch.ones(2), state_offset=torch.zeros(2),
                      action_scale=torch.ones(8), action_offset=torch.zeros(8))
    model = build_head(config, normalizer)
    features, state, action = torch.randn(2,3,2,4), torch.randn(2,3,2), torch.randn(2,16,8)
    loss = model.loss(features, state, action)
    loss.backward()
    assert torch.isfinite(loss) and model.projectors[0].weight.grad is not None
    path = tmp_path/'policy.pt'
    torch.save(dict(model=model.state_dict(),config=config,normalizer=normalizer),path)
    restored = torch.load(path,weights_only=True)
    other = build_head(restored['config'], restored['normalizer'])
    other.load_state_dict(restored['model'])
    result = other.sample(features, state, torch.Generator().manual_seed(1))
    assert result.shape == (2,16,8) and torch.isfinite(result).all()
    assert result.abs().max() <= 1.00001


def test_runtime_history_advances_during_queued_actions(monkeypatch):
    from collections import deque
    from types import SimpleNamespace
    import policy.umi_controller as adapter
    snapshots = []
    class Model:
        def sample(self, features, states, generator):
            snapshots.append(states.clone())
            return torch.zeros(1,16,8)
    class Observations:
        step = 0
        def compute_group(self, name):
            return torch.full((1,6 if name=='camera' else 2), float(self.step))
    controller = adapter.UmiDiffusionController.__new__(adapter.UmiDiffusionController)
    controller.config = dict(history_frames=3, cameras=['scene','wrist'], state_dim=2, execute_steps=8)
    controller.model = Model()
    controller.vision = lambda frames: frames[:,0,0,:1]
    controller.history, controller.queue, controller.generator = deque(maxlen=3), deque(), None
    group = SimpleNamespace(name='camera',image_shape=(1,1),terms=('scene','wrist'))
    observations = Observations()
    env = SimpleNamespace(num_envs=1, spec=SimpleNamespace(observations=SimpleNamespace(groups=[group])),
                          observation_manager=observations)
    monkeypatch.setattr(adapter,'in_channel',lambda action,env,**kwargs:action)
    for step in range(9):
        observations.step = step
        assert controller.act(env).shape == (1,8)
    assert snapshots[0][0,:,0].tolist() == [0.,0.,0.]
    assert snapshots[1][0,:,0].tolist() == [6.,7.,8.]
    controller.reset()
    assert not controller.history and not controller.queue
