"""Pretrained Multimodal Encoder Wrappers (Sparsh-DINO/MAE, AnyTouch, DINOv3/SigLIP2) & Archive Analyzer."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from sensetwin.learning.scaling.metrics import (
    ajive_decomposition,
    cca_shared_unique,
    cross_modal_probe_r2,
    evaluate_scaling_ladder,
    linear_cka,
    mutual_knn,
    top_pcs,
)


class SparshFourierPosEmbed(nn.Module):
    def __init__(self, num_bands: int = 192):
        super().__init__()
        self.register_buffer("frequency_bands", torch.ones(2, num_bands), persistent=True)

    def forward(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ys = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        fb = self.frequency_bands.float()
        ang_y = math.pi * yy.unsqueeze(-1) * fb[0]
        ang_x = math.pi * xx.unsqueeze(-1) * fb[1]
        pe = torch.cat([torch.sin(ang_y), torch.cos(ang_y), torch.sin(ang_x), torch.cos(ang_x)], dim=-1)
        return pe.reshape(1, h * w, -1).to(dtype=dtype)


class SparshViTBase(nn.Module):
    """6-channel (rest + contact RGB) tactile self-supervised ViT backbone (`facebook/sparsh-dino-base` / `mae`)."""

    def __init__(self, has_register: bool = True):
        super().__init__()
        import timm

        base = timm.create_model("vit_base_patch16_224", pretrained=False, in_chans=6, num_classes=0, init_values=1e-5)
        self.patch_embed = base.patch_embed
        self.pos_embed = SparshFourierPosEmbed(192)
        self.has_register = has_register
        if has_register:
            self.register_tokens = nn.Parameter(torch.zeros(1, 1, 768))
        self.blocks = base.blocks
        self.norm = base.norm

    def forward_spatial(self, x6: torch.Tensor) -> torch.Tensor:
        b = x6.shape[0]
        x = self.patch_embed.proj(x6)
        gh, gw = x.shape[-2], x.shape[-1]
        x = x.flatten(2).transpose(1, 2) + self.pos_embed(gh, gw, x.device, x.dtype)
        if self.has_register:
            x = torch.cat([x, self.register_tokens.expand(b, -1, -1)], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        if self.has_register:
            x = x[:, : gh * gw, :]
        return x.reshape(b, gh, gw, -1)


class AnyTouchViT(nn.Module):
    """Multi-sensor visuo-tactile ViT (`AnyTouch`) with sensor-specific prompt tokens."""

    def __init__(self, ckpt_path: str | Path | None = None):
        super().__init__()
        from transformers import CLIPVisionConfig, CLIPVisionModel

        cfg = CLIPVisionConfig(
            hidden_size=1024,
            intermediate_size=4096,
            num_hidden_layers=24,
            num_attention_heads=16,
            image_size=224,
            patch_size=14,
            projection_dim=768,
        )
        self.touch_model = CLIPVisionModel(cfg).vision_model
        self.sensor_token = nn.Parameter(torch.zeros(10, 5, 1024))
        self.touch_projection = nn.Linear(1024, 768, bias=False)
        if ckpt_path is not None:
            full_sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)["model"]
            tm_sd = {
                k.replace("touch_mae_model.touch_model.", ""): v
                for k, v in full_sd.items()
                if k.startswith("touch_mae_model.touch_model.")
            }
            self.touch_model.load_state_dict(tm_sd, strict=True)
            self.sensor_token.data.copy_(full_sd["touch_mae_model.sensor_token"])
            self.touch_projection.weight.data.copy_(full_sd["touch_mae_model.touch_projection.weight"])

    def forward_spatial(self, rgb: torch.Tensor, sensor_id: int = 0) -> torch.Tensor:
        b = rgb.shape[0]
        emb = self.touch_model.embeddings(rgb)
        sens = self.sensor_token[sensor_id].unsqueeze(0).expand(b, -1, -1).to(emb.dtype)
        h = torch.cat([emb[:, :1, :], sens, emb[:, 1:, :]], dim=1)
        h = self.touch_model.pre_layrnorm(h)
        h = self.touch_model.encoder(inputs_embeds=h).last_hidden_state
        h = self.touch_model.post_layernorm(h)
        return self.touch_projection(h[:, 6:, :]).reshape(b, 16, 16, 768)


class TimmViTGrid(nn.Module):
    """Generic dense spatial patch extractor for `timm` Vision Transformers (`DINOv3`, `SigLIP2`, `MAE`)."""

    def __init__(self, model_name: str, pretrained: bool = True, cache_dir: str | Path | None = None):
        super().__init__()
        import timm

        kw: dict[str, Any] = {"pretrained": pretrained, "num_classes": 0}
        if cache_dir is not None:
            kw["cache_dir"] = str(cache_dir)
        try:
            self.model = timm.create_model(model_name, dynamic_img_size=True, **kw)
        except TypeError:
            self.model = timm.create_model(model_name, **kw)

    def forward_spatial(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.model.forward_features(x)
        n_prefix = getattr(self.model, "num_prefix_tokens", 1)
        patches = feats[:, n_prefix:, :]
        n_tok = patches.shape[1]
        gh = int(round(math.sqrt(n_tok)))
        gw = max(1, n_tok // max(1, gh))
        return patches[:, : gh * gw, :].reshape(x.shape[0], gh, gw, -1)


def analyze_embedding_archive(npz_path: str | Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    """Run full CKA, Mutual k-NN, Cross-Modal R², AJIVE, and 4-Modality Scaling Law on an embedding archive."""
    dev = torch.device(device)
    with np.load(Path(npz_path), allow_pickle=False) as d:
        split_idx = int(d["split_sync"]) if "split_sync" in d.files else max(8, int(0.75 * len(d[d.files[0]])))
        rgb = top_pcs(torch.as_tensor(d["z_rgb"], dtype=torch.float32, device=dev), k=24, fit_idx=split_idx)
        pc = top_pcs(torch.as_tensor(d["z_3d"], dtype=torch.float32, device=dev), k=24, fit_idx=split_idx)
        tac = top_pcs(torch.as_tensor(d["z_tactile"], dtype=torch.float32, device=dev), k=24, fit_idx=split_idx)
        aud = top_pcs(torch.as_tensor(d["z_audio"], dtype=torch.float32, device=dev), k=24, fit_idx=split_idx)

        gt_targets = [
            ("3D Geometry", torch.as_tensor(d["gt_3d"], dtype=torch.float32, device=dev)),
            ("6D Jaw Force", torch.as_tensor(d["gt_force"], dtype=torch.float32, device=dev)),
            ("Tactile Depth", torch.as_tensor(d["gt_tactile"], dtype=torch.float32, device=dev)),
            ("Acoustic Impact", torch.as_tensor(d["gt_audio"], dtype=torch.float32, device=dev)),
        ]

    blocks = [rgb, pc, tac, aud]
    names = ["RGB", "3D_PC", "Tactile", "Audio"]
    k_m = len(blocks)
    cka = [[1.0 if i == j else round(linear_cka(blocks[i], blocks[j]), 4) for j in range(k_m)] for i in range(k_m)]
    mnn = [[1.0 if i == j else round(mutual_knn(blocks[i], blocks[j], k=10), 4) for j in range(k_m)] for i in range(k_m)]
    asym = [
        [1.0 if i == j else round(cross_modal_probe_r2(blocks[i], blocks[j], split_idx=split_idx), 4) for j in range(k_m)]
        for i in range(k_m)
    ]
    aj = ajive_decomposition(blocks)
    ladder = evaluate_scaling_ladder(blocks, gt_targets, split_idx=split_idx)
    cca_res = cca_shared_unique(rgb, tac, n_shared=3)

    return {
        "modalities": names,
        "cka_matrix": cka,
        "mutual_knn_matrix": mnn,
        "asymmetric_r2_matrix": asym,
        "cca_rgb_tactile_rhos": [round(float(v), 4) for v in cca_res["rhos"]],
        "ajive_joint_rank": aj["joint_rank"],
        "ajive_max_orthogonality_error": round(aj["max_orthogonality_error"], 7),
        "scaling_ladder": ladder,
    }
