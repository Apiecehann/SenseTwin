"""Unit tests for MaskedDiffusionUnetImagePolicy and CombinedSpatialExpertBatches alignment."""
import sys
from pathlib import Path
import zipfile
import torch

from policy.charger_action_heads import make_policy


def _ensure_upstream(tmp_path):
    root = Path(__file__).resolve().parents[2]
    archive = root / "temp/charger-action-heads/ode-policy-official.zip"
    dest = tmp_path / "ref"
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest)
    src = next(dest.glob("ODE-POLICY-*"))
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def test_masked_dp_unet_policy_loss_and_ddim_inference(tmp_path):
    _ensure_upstream(tmp_path)
    cfg = dict(
        cameras=["scene", "wrist"],
        history_frames=2,
        execute_steps=8,
        horizon=16,
        projection_dim=256,
        feature_shape=[768, 16, 16],
        spatial_neck="hybrid_spatial",
        state_dim=23,
        action_mask=True,
        heads=dict(
            dp=dict(
                seed=62043,
                options=dict(
                    num_inference_steps=16,
                    obs_as_global_cond=True,
                    diffusion_step_embed_dim=128,
                    down_dims=[64, 128, 256],
                    kernel_size=5,
                    n_groups=8,
                    cond_predict_scale=True,
                    scheduler=dict(num_train_timesteps=100, clip_sample=True),
                ),
            )
        ),
    )
    states = torch.randn(64, 23)
    actions = torch.randn(64, 8).clamp(-1.0, 1.0)
    model = make_policy(cfg, "dp", states=states, actions=actions)

    batch = dict(
        obs=dict(
            features=torch.randn(4, 2, 2, 768, 16, 16),
            agent_pos=torch.randn(4, 2, 23),
        ),
        action=torch.randn(4, 16, 8).clamp(-1.0, 1.0),
        action_mask=torch.tensor(
            [
                [True] * 10 + [False] * 6,
                [True] * 16,
                [True] * 4 + [False] * 12,
                [True] * 8 + [False] * 8,
            ]
        ),
    )
    loss, parts = model.compute_loss(batch, return_components=True)
    assert loss.isfinite() and parts["joints"].isfinite() and parts["gripper"].isfinite()
    loss.backward()

    model.eval()
    with torch.no_grad():
        pred = model.predict_action(batch["obs"])
    assert pred["action"].shape == (4, 8, 8) and pred["action"].isfinite().all()
    assert pred["action_pred"].shape == (4, 16, 8)
    # Verify start index alignment: action == action_pred[:, To-1 : To-1+8] == action_pred[:, 1:9]
    assert torch.equal(pred["action"], pred["action_pred"][:, 1:9])
