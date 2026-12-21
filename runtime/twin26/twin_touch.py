"""Pinned, frozen AnyTouch 2 for native GelSight Mini RGB at 30 Hz."""
import runpy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from paths import file_sha256

CHECKPOINT = "4ad3d1518a6297e5aec32fd19d15478a1acd8930518942b1305523d9aa37cdb9"
REPO = "82c5677d9cf0176d97a1fe04745f63cd02dd6f54"
SOURCE = {"model/tactile_mae.py": "aa553851181f57e270119c0f1a7e14473ea7a071ea7ce53140ae4ec17057a7a4",
          "model/util/pos_embed.py": "b3033d063516c14c63889261ba2dcb6598958551e4aad3c9cd15eda416be5dd8",
          "CLIP-B-16/config.json": "2ff53c26dc1b7c88b126a689983ee06554ea64a31e43ed2c06edb946d1a2fd41"}
SENSOR = 3
OFFSETS = [-3, -2, -1, 0]


def load(root):
    from transformers import AutoConfig
    from transformers.models.clip.modeling_clip import CLIPVisionTransformer
    repo = root/"models/AnyTouch2"
    for name, sha in SOURCE.items():
        if file_sha256(repo/name) != sha:
            raise ValueError("Changed AnyTouch 2 source "+name)
    weight = root/"models/checkpoint-4frames.pth"
    if file_sha256(weight) != CHECKPOINT:
        raise ValueError("Wrong AnyTouch 2 checkpoint")
    # Transformers 4.53 no longer wildcard-exports the upstream docstring.
    sys.path.insert(0, str(repo))
    try:
        at = runpy.run_path(str(repo/"model/tactile_mae.py"), init_globals={
            "CLIP_VISION_INPUTS_DOCSTRING": "", "CLIPVisionTransformer": CLIPVisionTransformer})
    finally:
        sys.path.pop(0)
    conf = AutoConfig.from_pretrained(str(repo/"CLIP-B-16/config.json"), local_files_only=True)
    conf.vision_config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        model = at["TactileVideoMAE"](SimpleNamespace(mask_ratio=0.), conf, 4, 1)
    state = torch.load(weight, weights_only=True, map_location="cpu", mmap=True)
    target = model.state_dict()
    selected = {k: state["touch_mae_model."+k] for k in target}
    if not torch.equal(selected["new_position_ids"], target["new_position_ids"]):
        raise ValueError("Invalid temporal position IDs")
    for k, value in selected.items():
        if not torch.isfinite(value).all():
            raise ValueError("Nonfinite encoder parameter "+k)
    model.load_state_dict(selected, strict=True)
    print(f"AnyTouch 2 {len(selected)}/{len(target)} tensors, GelSight Mini id={SENSOR}", flush=True)
    return model.eval().requires_grad_(False).cuda()


def normalize(raw, blank):
    if raw.dtype != torch.uint8 or blank.dtype != torch.uint8 or raw.shape[1:] != blank.shape:
        raise ValueError("Require aligned raw RGB and per-sensor blank")
    if raw.ndim != 5 or raw.shape[2:] != (240, 320, 3):
        raise ValueError(raw.shape)
    v = (raw.float()-blank.float()+130.).clamp_(0, 255).div_(255)
    v = F.interpolate(v.flatten(0, 1).permute(0, 3, 1, 2), (224, 224),
                      mode="bilinear", align_corners=False, antialias=True)
    mean = v.new_tensor([.48145466, .4578275, .40821073])[None, :, None, None]
    std = v.new_tensor([.26862954, .26130258, .27577711])[None, :, None, None]
    return ((v-mean)/std).unflatten(0, raw.shape[:2])


def indices(times):
    return (times[:, None]+times.new_tensor(OFFSETS)).clamp(min=0)


@torch.inference_mode()
def encode(net, raw, blank, times):
    """Each endpoint and pad has its own causal four-frame clip."""
    t = torch.as_tensor(times, device="cuda", dtype=torch.long)
    frames = normalize(torch.as_tensor(raw, device="cuda"), torch.as_tensor(blank, device="cuda"))
    clips = frames[indices(t)].transpose(1, 2).flatten(0, 1)
    sensors = torch.full((len(clips),), SENSOR, dtype=torch.long, device="cuda")
    return forward_clips(net, clips, sensors).reshape(len(t), -1)


def forward_clips(net, clips, sensors):
    # Match cached batches and small online queries without BF16 rounding drift.
    precision = torch.get_float32_matmul_precision()
    conv_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        y = net(x=clips, sensor_type=sensors, get_cls=True).float()
    finally:
        torch.backends.cudnn.allow_tf32 = conv_tf32
        torch.set_float32_matmul_precision(precision)
    if y.shape != (len(clips), 512) or not torch.isfinite(y).all():
        raise ValueError("Invalid AnyTouch 2 CLS features")
    return y


def raw_sensors(ep, pads, lo, hi):
    groups = [ep["observation.sensors/tactile_raw:"+k] for k in pads]
    blank = np.stack([g["blank"][:] for g in groups])
    raw = np.stack([g["values"][lo:hi] for g in groups], axis=1)
    return raw, blank


def extract(ep, pads, net, lo, hi):
    # Up to three samples of overlap, never crossing the episode boundary.
    offset = max(0, lo-3)
    raw, blank = raw_sensors(ep, pads, offset, hi)
    return encode(net, raw, blank, np.arange(lo-offset, hi-offset))
