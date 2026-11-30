"""Contracts for the pinned ODE gripper, likelihood, and recovery dataset."""
from pathlib import Path

import pytest
import torch
import yaml

from policy.charger_action_heads import make_policy
from policy.charger_data import ExpertBatches
from tools.train_charger_action_head import install_reference

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/charger-action-heads/dinov3-ode-v5.yml"


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    config = yaml.safe_load(CONFIG.read_text())
    archive = ROOT / "temp/charger-action-heads/ode-policy-official.zip"
    if not archive.is_file():
        pytest.skip("Pinned official ODE source archive is required")
    install_reference(archive, tmp_path_factory.mktemp("ode-reference"), config)


@pytest.fixture
def policy_batch(reference):
    config = yaml.safe_load(CONFIG.read_text())
    torch.manual_seed(config["heads"]["ode"]["seed"])
    config["heads"]["ode"]["options"]["perturb_prob"] = 0.
    states = torch.stack((-torch.ones(23), torch.ones(23)))
    actions = torch.stack((-torch.ones(8), torch.ones(8)))
    net = make_policy(config, "ode", states, actions).eval()
    with torch.no_grad():
        net.field.out.bias[-1] = -.09375
    batch = {"obs": {"features": torch.randn(2, 3, 2, 768, 16, 16),
                     "agent_pos": torch.randn(2, 3, 23)},
             "action": torch.randn(2, 11, 8) * .02}
    from policy.charger_masked_ode import MaskedODEImagePolicy
    assert type(net) is MaskedODEImagePolicy and net.side_k == 12 and net.grip_ode and not net.field_use_s
    return net, batch


def components(result):
    total, terms = result
    return [total, terms["joints"], terms["gripper"], terms["diversity"]]


@pytest.mark.parametrize("action_scale", [.02, 1.])
def test_masked_reference_agrees_with_all_supervised_steps(policy_batch, action_scale):
    from ode_policy.policies.ode.ode_image_policy import ODEImagePolicy
    net, batch = policy_batch
    batch["action"] = batch["action"] * (action_scale / .02)
    expected = components(ODEImagePolicy.compute_loss(net, batch, return_components=True))
    actual = components(net.compute_loss(dict(batch, action_mask=torch.ones(2, 8, dtype=torch.bool)),
                                         return_components=True))
    for value, baseline in zip(actual, expected, strict=True):
        assert (value - baseline).abs().item() < 1e-6


def test_excluded_joint_and_gripper_targets_cannot_change_losses(policy_batch):
    net, batch = policy_batch
    mask = torch.arange(8).expand(2, -1) < 4
    actual = components(net.compute_loss(dict(batch, action_mask=mask), return_components=True))
    changed = batch["action"].clone()
    obs_steps = net.n_obs_steps
    changed[:, obs_steps + 4:obs_steps + 8, :7] = 999.
    changed[:, obs_steps + 3:obs_steps + 7, 7] = 999.
    other = components(net.compute_loss(dict(batch, action=changed, action_mask=mask), return_components=True))
    assert all(torch.equal(x, y) for x, y in zip(actual, other, strict=True))
    actual[0].backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_gripper_carries_exact_executed_prefix(policy_batch):
    net, batch = policy_batch
    obs = {k: v[:1] for k, v in batch["obs"].items()}
    # Fixed mixture direction isolates the integrator's horizon from a new sample.
    args = dict(a0=torch.zeros(1, 7), eps=torch.zeros(1, 7))
    net.reset()
    full = net.predict_action(obs, n_steps=8, **args)
    net.reset()
    short = net.predict_action(obs, n_steps=4, **args)
    assert short["action"].shape == (1, 4, 8)
    assert torch.equal(short["action"], full["action"][:, :4])
    scale, offset = net._grip_norm()
    assert torch.equal(net._g_carry, full["grip_state"][:, 3:4] * scale + offset)
    assert not torch.equal(net._g_carry, full["grip_state"][:, 7:8] * scale + offset)


@pytest.mark.slow
def test_audited_v5_expert_windows():
    config = yaml.safe_load(CONFIG.read_text())
    if not (ROOT / config["feature_cache"] / "cache.json").is_file():
        pytest.skip("Requires audited DINOv3 recovery cache")
    data = ExpertBatches(config, "ode")
    assert len(data.times) == 93636
    assert (len(data.times) + config["batch_size"] - 1) // config["batch_size"] == 1464
