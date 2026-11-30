"""Resume must reproduce uninterrupted stochastic training, including EMA and batches."""
import csv
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from policy.charger_training import TrainingState, monitoring_loss
from tools import train_charger_action_head as trainer


class TinyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 8), nn.Dropout(0.25))
        self.normalizer = nn.Identity()

    def compute_loss(self, batch, return_components=False):
        error = (self.net(batch["obs"]["agent_pos"]) + torch.randn_like(batch["action"]) * .01
                 - batch["action"]).square()
        parts = dict(joints=error[:, :7].mean(), gripper=error[:, 7:].mean())
        return error.mean(), parts

    def predict_action(self, obs, **kwargs):
        return {"action": self.net(obs["agent_pos"])[:, None].expand(-1, 2, -1)}


class TinyData:
    encoder_sha256 = "fixture-frozen"

    def __init__(self, config, method):
        self.times = torch.arange(11)
        self.states = torch.arange(176).reshape(11, 16).float() / 176
        self.commands = torch.arange(88).reshape(11, 8).float() / 88

    def batch(self, indices, device):
        return dict(obs={"agent_pos": self.states[indices].to(device)}, action=self.commands[indices].to(device))


def assert_same(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_same(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_same(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("method", ["ode", "fm"])
def test_trainer_interruption_restores_same_updates_and_ema(tmp_path, monkeypatch, method):
    monkeypatch.setattr(trainer, "ExpertBatches", TinyData)
    monkeypatch.setattr(trainer, "make_policy", lambda *args: TinyHead())
    monkeypatch.setattr(trainer, "install_reference", lambda archive, output, config: output)
    config = dict(total_updates=8, warmup_updates=2, min_lr_ratio=.1, learning_rate=.001,
                  batch_size=4, gradient_clip=1., validation_episodes=0, checkpoint_every_epochs=1,
                  plateau_window=4, plateau_relative_improvement=.01, tensorboard=True,
                  upstream_commit="fixture", upstream_archive_sha256="fixture", dataset_root="fixture",
                  vision_model="fixture", cameras=["scene", "wrist"], history_frames=3,
                  execute_steps=2, projection_dim=4,
                  heads={method: dict(seed=13, options=dict(gripper_loss_weight=.1))})
    cfg = tmp_path / "training.yml"
    cfg.write_text(yaml.safe_dump(config))

    def run(name, extra=()):
        trainer.main(["--config", str(cfg), "--archive", "unused.zip", "--head", method,
                      "--device", "cpu", "--output", str(tmp_path / name), *map(str, extra)])

    run("whole")
    original_save = trainer.save

    def interrupt(path, payload):
        original_save(path, payload)
        if path.name == "latest.pt" and payload["updates"] == 3:
            raise InterruptedError("simulated process interruption")

    monkeypatch.setattr(trainer, "save", interrupt)
    with pytest.raises(InterruptedError):
        run("interrupted")
    monkeypatch.setattr(trainer, "save", original_save)
    run("resumed", ("--resume", tmp_path / "interrupted/latest.pt"))
    whole, resumed = [torch.load(tmp_path / name / "policy.pt", weights_only=True)
                      for name in ("whole", "resumed")]
    assert_same(whole, resumed)
    assert whole["training"]["complete"] is True
    interrupted = torch.load(tmp_path / "interrupted/latest.pt", weights_only=True)
    assert interrupted["training"]["complete"] is False
    with (tmp_path / "whole/loss.csv").open() as f:
        full_rows = list(csv.DictReader(f))
    with (tmp_path / "resumed/loss.csv").open() as f:
        resumed_rows = list(csv.DictReader(f))
    assert full_rows[3:] == resumed_rows
    rates = [float(row["learning_rate"]) for row in full_rows]
    assert rates[0] == .0005 and rates[1] == .001
    assert rates[-1] == pytest.approx(.0001)
    assert resumed["ema"]["optimization_step"] == 8
    assert any(not torch.equal(whole["model"][k], whole["raw_model"][k]) for k in whole["model"])
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events = EventAccumulator(str(tmp_path / "whole/tensorboard")).Reload()
    assert [e.step for e in events.Scalars("train/learning_rate")] == list(range(1, 9))
    assert [e.value for e in events.Scalars("train/learning_rate")] == pytest.approx(rates)
    with pytest.raises(SystemExit):
        run("complete", ("--resume", tmp_path / "whole/policy.pt"))


def test_monitor_excludes_diversity_without_changing_training_loss():
    config = {"heads": {"ode": {"options": {"gripper_loss_weight": .2}}}}
    for side in (-30., 10.):
        assert monitoring_loss("ode", dict(joints=2., gripper=3., diversity=side), config) == 2.6
    assert monitoring_loss("fm", dict(joints=2., gripper=10.), config) == 3.


def test_legacy_checkpoint_requires_warm_start_and_nonzero_warmup():
    config = dict(learning_rate=.001, warmup_updates=2)
    old = dict(model=TinyHead().state_dict())
    with pytest.raises(ValueError, match="Exact resume"):
        TrainingState(TinyHead(), config, 10, "cpu", old, resume=True)
    with pytest.warns(UserWarning, match="warm start"):
        state = TrainingState(TinyHead(), config, 10, "cpu", old)
    assert not any(state.restored.values())
    assert state.optimizer.param_groups[0]["lr"] == .0005


def test_continuation_preserves_moments_but_starts_new_schedule():
    model = TinyHead()
    state = TrainingState(model, dict(learning_rate=.001, warmup_updates=2), 8, "cpu")
    for _ in range(4):
        state.step(model.net(torch.ones(3, 16)).square().mean(), 1.)
    checkpoint = state.checkpoint()
    config = dict(learning_rate=.0002, warmup_updates=2)
    continued_model = TinyHead()
    continued_model.load_state_dict(checkpoint["raw_model"])
    continued = TrainingState(continued_model, config, 10, "cpu", checkpoint)
    assert continued.optimizer.param_groups[0]["lr"] == .0001
    assert_same(continued.optimizer.state_dict()["state"], checkpoint["optimizer"]["state"])
    assert continued.ema.optimization_step == 4
    assert_same(continued.ema.averaged_model.state_dict(), checkpoint["model"])


def test_optimizer_defaults_and_exact_resume_of_historical_hyperparameters():
    config = dict(learning_rate=.001, warmup_updates=2)
    fresh = TrainingState(TinyHead(), config, 10, 'cpu')
    assert fresh.optimizer.param_groups[0]['betas'] == (.95, .999)
    assert fresh.optimizer.param_groups[0]['weight_decay'] == 1e-6
    model = TinyHead()
    old = TrainingState(model, dict(config, betas=[.9, .999], weight_decay=.01), 10, 'cpu')
    old.step(model.net(torch.ones(3, 16)).square().mean(), 1.)
    checkpoint = dict(old.checkpoint(), training={})
    restored = TrainingState(TinyHead(), config, 10, 'cpu', checkpoint, resume=True)
    assert restored.optimizer.param_groups[0]['betas'] == (.9, .999)
    assert restored.optimizer.param_groups[0]['weight_decay'] == .01


@pytest.mark.parametrize('device', ['cpu', pytest.param(
    'cuda:0', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required'))])
def test_ema_restore_places_recreated_normalizer_on_training_device(device):
    class RecreatedNormalizer(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(2.), requires_grad=False)

        def _load_from_state_dict(self, state_dict, prefix, *args):
            # The upstream normalizer rebuilds its ParameterDict from checkpoint tensors.
            self.scale = nn.Parameter(state_dict[prefix + 'scale'].clone(), requires_grad=False)

        def forward(self, value):
            return value.to(self.scale) * self.scale

    original = TinyHead()
    original.normalizer = RecreatedNormalizer()
    config = dict(learning_rate=.001, warmup_updates=2)
    checkpoint = TrainingState(original, config, 8, 'cpu').checkpoint()
    model = TinyHead()
    model.normalizer = RecreatedNormalizer()
    model.load_state_dict(checkpoint['raw_model'])
    model.to(device)
    restored = TrainingState(model, config, 10, device, checkpoint)
    ema = restored.ema.averaged_model
    assert all(value.device == torch.device(device) for value in ema.parameters())
    assert all(not value.requires_grad for value in ema.parameters())
    obs = ema.normalizer(torch.ones(2, 16, device=device))
    output = ema.predict_action({'agent_pos': obs})['action']
    assert output.device == torch.device(device) and torch.isfinite(output).all()
    for key, value in ema.state_dict().items():
        assert torch.equal(value.cpu(), checkpoint['model'][key])
