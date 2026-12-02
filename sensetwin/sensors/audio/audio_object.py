"""Pinned ObjectFolder audio inference (docs/04-hardware §17)."""
from __future__ import annotations

import hashlib
from pathlib import Path
import types

import numpy as np
import torch

from sensetwin.sim.install.pins import AUDIO_SOURCES
from sensetwin.sensors.audio.audio_modal import ModalStream


class ObjectFolderAudio:
    """Author network/normalization, with explicit object-frame coordinates."""

    def __init__(self, source="thrid-party/ObjectFolder", device="cpu"):
        source = Path(source)
        self.source, self.device, self.sample_rate = source, str(device), 44100
        pin = AUDIO_SOURCES["ObjectFolder"]
        for name in ["AudioNet_model.py", "ddsp_torch.py", "demo/ObjectFile.pth"]:
            path = source / name
            if not path.is_file():
                raise FileNotFoundError(f"{path}; run tools/audio_assets.py first")
            if hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"][name]:
                raise ValueError(f"ObjectFolder file differs from pinned source: {name}")
        text = (source / "AudioNet_model.py").read_text()
        if text.count("from AudioNet_utils import *") != 1:
            raise ValueError("unsupported upstream training import")
        module = types.ModuleType("objectfolder_audio_only")
        exec(compile(text.replace("from AudioNet_utils import *", ""), str(source / "AudioNet_model.py"), "exec"), module.__dict__)
        # The hash-verified official checkpoint carries NumPy metadata, so weights-only loading is insufficient.
        ckpt = torch.load(source / "demo/ObjectFile.pth", map_location="cpu", weights_only=False)["AudioNet"]
        self.norm = ckpt["normalizer"]
        self.f = torch.as_tensor(ckpt["frequencies"], dtype=torch.float32, device=device).flatten()
        self.d = torch.as_tensor(ckpt["dampings"], dtype=torch.float32, device=device).flatten().abs()
        self.embed, channels = module.get_embedder(10, 0)
        self.model = module.AudioNeRF(D=8, input_ch=channels, output_ch=len(self.f)).to(device).eval()
        self.model.load_state_dict({k.removeprefix("module."): v for k, v in ckpt["model_state_dict"].items()}, strict=True)
        self.vertices = np.array([list(map(float, line.split()[1:4]))
                                  for line in (source / "demo/model.obj").read_text().splitlines() if line.startswith("v ")])

    @torch.inference_mode()
    def gains(self, xyz, excitation):
        xyz, excitation = np.asarray(xyz), np.asarray(excitation)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or excitation.shape != xyz.shape:
            raise ValueError("positions and excitation must have matching [N,3] shapes")
        if not np.isfinite(xyz).all() or not np.isfinite(excitation).all():
            raise ValueError("positions and excitation must be finite")
        normalized = (xyz - self.norm["xyz_min"]) / (self.norm["xyz_max"] - self.norm["xyz_min"])
        embedded = self.embed(torch.as_tensor(normalized, dtype=torch.float32, device=self.device))
        outputs = self.model(embedded, embedded, embedded)
        result = []
        for axis, pred in enumerate(outputs, 1):
            lo = torch.as_tensor(self.norm[f"f{axis}_min"], device=self.device)
            hi = torch.as_tensor(self.norm[f"f{axis}_max"], device=self.device)
            result.append(pred * (hi - lo) + lo)
        return (torch.stack(result, dim=1) * torch.as_tensor(excitation, dtype=torch.float32, device=self.device)[..., None]).sum(dim=1)

    @torch.inference_mode()
    def signal(self, gains, seconds=.5):
        stream = ModalStream(self.f, self.d, sample_rate=self.sample_rate, num_envs=len(gains), device=self.device)
        events = [(0, index, row) for index, row in enumerate(gains)]
        return stream.render(round(seconds * self.sample_rate), events).cpu().numpy()
