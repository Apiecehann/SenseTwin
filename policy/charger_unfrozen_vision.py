"""End-to-end multi-scale DINOv3 (per-camera unfrozen top blocks) + high-res conv stem."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
import timm

from policy.charger_spatial import SpatialSoftmax


class CameraDinoTop(nn.Module):
    def __init__(self, blocks, norm):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.norm = norm


class HighResGeoStem(nn.Module):
    """Stride-8 GroupNorm early edge stem: (N, 3, 224, 304) -> (N, 128, 28, 38)."""
    def __init__(self, out_channels=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.net(x)


class CameraHybridReadout(nn.Module):
    """Fuse DINO mid+top (14x19) with HighResGeoStem (28x38) -> 64 keypoints + 4x4 local appearance."""
    def __init__(self, dino_dim=768, stem_dim=128, grid_hw=(28, 38), keypoints=64, app_dim=192, width=320):
        super().__init__()
        if width != 2 * keypoints + app_dim:
            raise ValueError("Camera width must equal 2 * keypoints + app_dim")
        self.grid_hw = tuple(grid_hw)
        self.dino_proj = nn.Sequential(
            nn.Conv2d(dino_dim * 2, stem_dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, stem_dim),
            nn.SiLU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(stem_dim, stem_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, stem_dim),
            nn.SiLU(),
        )
        self.keypoints = nn.Sequential(
            nn.Conv2d(stem_dim, keypoints, kernel_size=1),
            SpatialSoftmax(grid_hw[0], grid_hw[1], temperature=0.1, learn_temperature=True),
        )
        self.appearance = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(stem_dim * 16, app_dim),
            nn.LayerNorm(app_dim),
            nn.SiLU(),
        )

    def forward(self, hi_feat, dino_mid, dino_top):
        dino_cat = torch.cat((dino_mid, dino_top), dim=1)
        dino_up = F.interpolate(self.dino_proj(dino_cat), size=self.grid_hw, mode="bilinear", align_corners=False)
        fused = self.refine(hi_feat + dino_up)
        return torch.cat((self.keypoints(fused), self.appearance(fused)), dim=-1)


class UnfrozenHybridObsEncoder(nn.Module):
    """Per-camera unfrozen DINOv3 top blocks + stride-8 geometric conv stem + temporally coherent RandomCrop."""
    def __init__(self, config, *, pretrained=True):
        super().__init__()
        self.cameras = list(config["cameras"])
        self.camera_count = len(self.cameras)
        self.n_obs_steps = int(config["history_frames"])
        self.state_dim = int(config.get("state_dim", 23))
        self.width = int(config["projection_dim"])
        self.crop_h, self.crop_w = map(int, config.get("crop_size", (224, 304)))
        self.raw_h, self.raw_w = map(int, config.get("raw_image_size", (240, 320)))
        self.unfreeze_blocks = int(config.get("unfreeze_dino_blocks", 3))
        self.mid_block_index = int(config.get("mid_dino_block", 5))
        self.use_bf16 = bool(config.get("vision_bf16", True))

        if self.crop_h % 16 or self.crop_w % 16:
            raise ValueError("crop_size must be divisible by patch size 16")
        if self.crop_h > self.raw_h or self.crop_w > self.raw_w:
            raise ValueError("crop_size cannot exceed raw_image_size")

        base = timm.create_model(config["vision_model"], pretrained=pretrained, num_classes=0, dynamic_img_size=True)
        total_blocks = len(base.blocks)
        if not 1 <= self.unfreeze_blocks < total_blocks - 1:
            raise ValueError("unfreeze_dino_blocks must leave a non-empty frozen prefix")
        self.split_index = total_blocks - self.unfreeze_blocks
        if not 0 <= self.mid_block_index < self.split_index:
            raise ValueError("mid_dino_block must lie inside the frozen shared prefix")

        mean = torch.tensor(base.pretrained_cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(base.pretrained_cfg["std"], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("img_mean", mean, persistent=False)
        self.register_buffer("img_std", std, persistent=False)

        all_blocks = list(base.blocks)
        top_template = all_blocks[self.split_index:]
        norm_template = base.norm
        base.blocks = nn.ModuleList(all_blocks[:self.split_index])
        base.norm = nn.Identity()
        base.requires_grad_(False)
        base.eval()
        self.dino_shared = base
        self.num_prefix_tokens = int(base.num_prefix_tokens)
        dino_dim = int(base.num_features)

        self.dino_top = nn.ModuleList([
            CameraDinoTop([copy.deepcopy(b) for b in top_template], copy.deepcopy(norm_template))
            for _ in range(self.camera_count)
        ])
        self.dino_top.requires_grad_(True)

        patch_h, patch_w = self.crop_h // 16, self.crop_w // 16
        grid_hw = (self.crop_h // 8, self.crop_w // 8)
        self.patch_hw = (patch_h, patch_w)
        self.geo_stem = nn.ModuleList([HighResGeoStem(128) for _ in range(self.camera_count)])
        self.readout = nn.ModuleList([
            CameraHybridReadout(dino_dim=dino_dim, stem_dim=128, grid_hw=grid_hw,
                                keypoints=64, app_dim=self.width - 128, width=self.width)
            for _ in range(self.camera_count)
        ])

    def train(self, mode=True):
        super().train(mode)
        self.dino_shared.eval()
        return self

    def output_shape(self):
        return (self.camera_count * self.width + self.state_dim,)

    def _crop_cameras(self, rgb):
        n, cams, h, w, ch = rgb.shape
        if cams != self.camera_count or ch != 3:
            raise ValueError(f"Unexpected rgb shape {tuple(rgb.shape)}")
        if (h, w) == (self.crop_h, self.crop_w):
            cropped = rgb
        elif not self.training:
            top = (h - self.crop_h) // 2
            left = (w - self.crop_w) // 2
            cropped = rgb[:, :, top:top + self.crop_h, left:left + self.crop_w, :]
        else:
            steps = self.n_obs_steps if n % self.n_obs_steps == 0 else 1
            bsz = n // steps
            grouped = rgb.view(bsz, steps, cams, h, w, 3)
            max_top = h - self.crop_h
            max_left = w - self.crop_w
            tops = torch.randint(0, max_top + 1, (bsz, cams), device=rgb.device)
            lefts = torch.randint(0, max_left + 1, (bsz, cams), device=rgb.device)
            out = torch.empty((bsz, steps, cams, self.crop_h, self.crop_w, 3),
                              dtype=rgb.dtype, device=rgb.device)
            for b in range(bsz):
                for c in range(cams):
                    t0 = int(tops[b, c])
                    l0 = int(lefts[b, c])
                    out[b, :, c] = grouped[b, :, c, t0:t0 + self.crop_h, l0:l0 + self.crop_w, :]
            cropped = out.reshape(n, cams, self.crop_h, self.crop_w, 3)
        x = cropped.permute(1, 0, 4, 2, 3).contiguous().float()
        if x.max() > 1.5:
            x = x * (1.0 / 255.0)
        mean = self.img_mean.to(device=x.device, dtype=x.dtype)
        std = self.img_std.to(device=x.device, dtype=x.dtype)
        return (x - mean.unsqueeze(0)) / std.unsqueeze(0)

    @staticmethod
    def _slice_rope(rope, start, end, total):
        if rope is None:
            return None
        if torch.is_tensor(rope) and rope.ndim >= 2 and rope.shape[0] == total:
            return rope[start:end]
        return rope

    def _encode_visual(self, x_cams):
        cams, n, _, ch, cw = x_cams.shape
        flat = x_cams.reshape(cams * n, 3, ch, cw)
        rope_mixed = bool(getattr(self.dino_shared, "rope_mixed", False))
        with torch.no_grad():
            tok = self.dino_shared.patch_embed(flat)
            tok, rot_pos = self.dino_shared._pos_embed(tok)
            tok = self.dino_shared.norm_pre(tok)
            mid_tok = None
            for idx, blk in enumerate(self.dino_shared.blocks):
                r_i = rot_pos[idx] if (rope_mixed and rot_pos is not None) else rot_pos
                tok = blk(tok, rope=r_i)
                if idx == self.mid_block_index:
                    mid_tok = tok
        ph, pw = self.patch_hw
        p = self.num_prefix_tokens
        outputs = []
        for cam in range(cams):
            s0, s1 = cam * n, (cam + 1) * n
            hi = self.geo_stem[cam](x_cams[cam])
            t_cam = tok[s0:s1].detach()
            m_cam = mid_tok[s0:s1].detach()
            top_mod = self.dino_top[cam]
            for j, blk in enumerate(top_mod.blocks):
                layer_idx = self.split_index + j
                r_raw = rot_pos[layer_idx] if (rope_mixed and rot_pos is not None) else rot_pos
                r_j = self._slice_rope(r_raw, s0, s1, cams * n)
                t_cam = blk(t_cam, rope=r_j)
            t_cam = top_mod.norm(t_cam)
            f_mid = m_cam[:, p:, :].transpose(1, 2).reshape(n, -1, ph, pw)
            f_top = t_cam[:, p:, :].transpose(1, 2).reshape(n, -1, ph, pw)
            outputs.append(self.readout[cam](hi, f_mid, f_top))
        return torch.cat(outputs, dim=-1)

    def forward(self, obs):
        x_cams = self._crop_cameras(obs["rgb"])
        use_amp = self.use_bf16 and x_cams.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            vis = self._encode_visual(x_cams)
        return torch.cat((vis.float(), obs["agent_pos"].float()), dim=-1)
