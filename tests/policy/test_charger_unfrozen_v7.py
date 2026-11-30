"""Unit tests for grip_hold_latch and UnfrozenHybridObsEncoder."""
import torch
import timm

from policy.charger_action_heads import apply_grip_hold_latch
from policy.charger_unfrozen_vision import UnfrozenHybridObsEncoder


def test_grip_hold_latch_preserves_closing_ramp_and_prevents_partial_slip():
    # Closing ramp on table: +1.0 -> +0.4 -> -0.5 -> -0.82 (latches!)
    ramp = torch.tensor([[1.0, 0.4, -0.5, -0.82]])
    out1, latched = apply_grip_hold_latch(ramp, False)
    assert latched is True
    assert torch.allclose(out1, torch.tensor([[1.0, 0.4, -0.5, -1.0]]))

    # Panel contact drift (-0.3, +0.45, +0.79) must stay locked at -1.0
    drift = torch.tensor([[-0.3, 0.45, 0.79, -0.6]])
    out2, latched = apply_grip_hold_latch(drift, latched)
    assert latched is True
    assert torch.allclose(out2, torch.tensor([[-1.0, -1.0, -1.0, -1.0]]))

    # Decisive release (>= +0.80) unlocks to +1.0
    rel = torch.tensor([[-0.2, 0.85, 0.95, 1.0]])
    out3, latched = apply_grip_hold_latch(rel, latched)
    assert latched is False
    assert torch.allclose(out3, torch.tensor([[-1.0, 1.0, 0.95, 1.0]]))


def test_unfrozen_dino_split_matches_full_forward_and_coherent_crop():
    cfg = dict(
        vision_model="vit_base_patch16_dinov3.lvd1689m",
        cameras=["scene", "wrist"],
        history_frames=2,
        projection_dim=320,
        state_dim=23,
        raw_image_size=[240, 320],
        crop_size=[224, 304],
        unfreeze_dino_blocks=3,
        mid_dino_block=5,
        vision_bf16=False,
    )
    enc = UnfrozenHybridObsEncoder(cfg, pretrained=False).eval()
    assert not any(p.requires_grad for p in enc.dino_shared.parameters())
    assert all(p.requires_grad for p in enc.dino_top.parameters())

    # Verify split RoPE forward matches full timm Eva forward_features to < 1e-5
    full = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=False, num_classes=0, dynamic_img_size=True).eval()
    enc.dino_shared.patch_embed.load_state_dict(full.patch_embed.state_dict())
    enc.dino_shared.norm_pre.load_state_dict(full.norm_pre.state_dict())
    for i, blk in enumerate(enc.dino_shared.blocks):
        blk.load_state_dict(full.blocks[i].state_dict())
    for j, blk in enumerate(enc.dino_top[0].blocks):
        blk.load_state_dict(full.blocks[enc.split_index + j].state_dict())
    enc.dino_top[0].norm.load_state_dict(full.norm.state_dict())
    x_test = torch.randn(2, 3, 224, 304)
    with torch.no_grad():
        ref_tokens = full.forward_features(x_test)[:, full.num_prefix_tokens:]
        tok = enc.dino_shared.patch_embed(x_test)
        tok, r = enc.dino_shared._pos_embed(tok)
        tok = enc.dino_shared.norm_pre(tok)
        rm = bool(getattr(enc.dino_shared, "rope_mixed", False))
        for i, b in enumerate(enc.dino_shared.blocks):
            tok = b(tok, rope=r[i] if (rm and r is not None) else r)
        for j, b in enumerate(enc.dino_top[0].blocks):
            idx = enc.split_index + j
            tok = b(tok, rope=r[idx] if (rm and r is not None) else r)
        tok = enc.dino_top[0].norm(tok)[:, enc.num_prefix_tokens:]
    assert (ref_tokens - tok).abs().max().item() < 1e-5

    # Verify coherent crop across T=2 frames in train mode
    enc.train()
    assert not enc.dino_shared.training
    base_frame = torch.randint(0, 256, (2, 1, 2, 240, 320, 3), dtype=torch.uint8)
    two_identical = base_frame.expand(2, 2, 2, 240, 320, 3).reshape(4, 2, 240, 320, 3).float()
    cropped = enc._crop_cameras(two_identical)
    assert torch.equal(cropped[:, 0], cropped[:, 1])
    assert torch.equal(cropped[:, 2], cropped[:, 3])

    obs = {"rgb": two_identical, "agent_pos": torch.randn(4, 23)}
    feat = enc(obs)
    assert feat.shape == (4, 2 * 320 + 23) and feat.isfinite().all()


def test_effective_latch_bypasses_unfrozen_v7_while_preserving_v6(tmp_path):
    from types import SimpleNamespace
    from tools.eval_charger_action_head import _effective_latch

    v7_dir = tmp_path / "v7"
    v7_dir.mkdir()
    (v7_dir / "training.yml").write_text("spatial_neck: unfrozen_dinov3_hybrid\n")
    v6_dir = tmp_path / "v6"
    v6_dir.mkdir()
    (v6_dir / "training.yml").write_text("spatial_neck: lite_hybrid_spatial\n")

    assert _effective_latch(SimpleNamespace(grip_hold_latch=True, model_run=v7_dir)) is False
    assert _effective_latch(SimpleNamespace(grip_hold_latch=True, model_run=v6_dir)) is True
