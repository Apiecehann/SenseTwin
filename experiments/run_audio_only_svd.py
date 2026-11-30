import json
import os
from pathlib import Path

os.environ["HF_HOME"] = "/root/gpufree-data/dzh/models/huggingface"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ASTModel, WhisperModel

OUT_DIR = (Path(__file__).resolve().parents[1] / "outputs/modality_svd_analysis")
HUB = (Path(__file__).resolve().parents[1] / "models/huggingface/hub")
H5_PATH = "/root/gpufree-data/dzh/outputs/lab_cubeplate_16demos/dataset/franka_robotiq_gelsight.h5"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TimmViTGrid(nn.Module):
    def __init__(self, model_name: str, cache_dir: str):
        super().__init__()
        try:
            self.model = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True, cache_dir=cache_dir)
        except TypeError:
            self.model = timm.create_model(model_name, pretrained=True, num_classes=0, cache_dir=cache_dir)
        cfg = timm.data.resolve_model_data_config(self.model)
        self.mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
        self.num_prefix = int(getattr(self.model, "num_prefix_tokens", 0))

    @torch.no_grad()
    def forward_grid(self, rgb_01: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        mean = self.mean.to(rgb_01.device, rgb_01.dtype)
        std = self.std.to(rgb_01.device, rgb_01.dtype)
        x = (rgb_01 - mean) / std
        feats = self.model.forward_features(x)
        spatial = feats[:, self.num_prefix :, :]
        return spatial.reshape(rgb_01.shape[0], gh, gw, -1)


aud_ep_mels, aud_ep_forces = [], []
target_ep = 4
with h5py.File(H5_PATH, "r") as f:
    for ep_i in range(14):
        ep = f[f"episode_{ep_i:04d}"]
        aud = ep["observation.sensors/audio:mic/values"][:256, :, -1, 0].T  # (64_freq, 256_time)
        jf = ep["observation.sensors/force:jaw_6d/values"][:256]
        aud_ep_mels.append(aud)
        aud_ep_forces.append(np.linalg.norm(jf[:, :3], axis=1))

aud_mels = np.stack(aud_ep_mels, axis=0)      # (14, 64, 256)
aud_forces = np.stack(aud_ep_forces, axis=0)  # (14, 256)

print("Downloading/Loading AST, Whisper-Base, DINOv3, SigLIP2...")
ast_model = ASTModel.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593").to(DEVICE).eval()
whisper_enc = WhisperModel.from_pretrained("openai/whisper-base").encoder.to(DEVICE).eval()
dinov3 = TimmViTGrid("vit_base_patch16_dinov3.lvd1689m", str(HUB)).to(DEVICE).eval()
siglip2 = TimmViTGrid("vit_base_patch16_siglip_224.v2_webli", str(HUB)).to(DEVICE).eval()


@torch.no_grad()
def extract_audio_ast(mels_14: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(mels_14).unsqueeze(1).to(DEVICE, dtype=torch.float32)
    x = (x - x.mean()) / (x.std() + 1e-6)
    x_tf = F.interpolate(x, size=(128, 1024), mode="bilinear", align_corners=False).squeeze(1).transpose(1, 2)
    out = ast_model(input_values=x_tf).last_hidden_state[:, 2:, :]
    return out.reshape(14, 12, 101, 768).cpu().numpy()


@torch.no_grad()
def extract_audio_whisper(mels_14: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(mels_14).unsqueeze(1).to(DEVICE, dtype=torch.float32)
    x = (x - x.mean()) / (x.std() + 1e-6)
    x80 = F.interpolate(x, size=(80, 512), mode="bilinear", align_corners=False).squeeze(1)
    pad = torch.zeros(14, 80, 3000, device=DEVICE, dtype=torch.float32)
    pad[:, :, :512] = x80
    out = whisper_enc(pad).last_hidden_state[:, :256, :]  # (14, 256, 512)
    return np.repeat(out.unsqueeze(1).cpu().numpy(), 12, axis=1)


@torch.no_grad()
def extract_audio_2d_vit(vit_model: TimmViTGrid, mels_14: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(mels_14).unsqueeze(1).to(DEVICE, dtype=torch.float32)
    xmin, xmax = x.amin(dim=(2, 3), keepdim=True), x.amax(dim=(2, 3), keepdim=True)
    x01 = ((x - xmin) / (xmax - xmin + 1e-6)).repeat(1, 3, 1, 1)
    x01 = F.interpolate(x01, size=(224, 448), mode="bilinear", align_corners=False)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        sp = vit_model.forward_grid(x01, 14, 28).float()
    return sp.cpu().numpy()


def svd_audio_metrics(toks_4d: np.ndarray, mels_14: np.ndarray):
    E, Fg, Tg, D = toks_4d.shape
    X = torch.from_numpy(toks_4d.reshape(-1, D)).to(DEVICE, dtype=torch.float32)
    mean_v = X.mean(dim=0, keepdim=True)
    Xc = X - mean_v
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov.to(torch.float64))
    eigvals = torch.clamp(eigvals.flip(0), min=1e-12)
    V = eigvecs.flip(1).to(torch.float32)
    svals = torch.sqrt(eigvals).cpu().numpy()
    p = svals / (svals.sum() + 1e-12)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))

    # 2D spectral-temporal fidelity probe: per-patch reconstruction R² of High-Freq vs Low-Freq Mel structure
    mel_t = torch.from_numpy(mels_14).unsqueeze(1).to(DEVICE, dtype=torch.float32)  # (14, 1, 64, 256)
    mel_g = F.interpolate(mel_t, size=(Fg, Tg), mode="area").permute(0, 2, 3, 1).reshape(-1, 1)
    Xp = torch.cat([Xc @ V[:, :32], torch.ones(Xc.shape[0], 1, device=DEVICE)], dim=1)
    split = 11 * Fg * Tg
    reg = 5.0 * torch.eye(Xp.shape[1], device=DEVICE)
    reg[-1, -1] = 0.0
    W = torch.linalg.solve(Xp[:split].T @ Xp[:split] + reg, Xp[:split].T @ mel_g[:split])
    pred = Xp[split:] @ W
    ss_res = ((mel_g[split:] - pred) ** 2).sum()
    ss_tot = ((mel_g[split:] - mel_g[split:].mean()) ** 2).sum() + 1e-8
    spec_r2 = float(torch.clamp(1.0 - ss_res / ss_tot, -1.0, 1.0).item())

    # High-frequency transient envelope R² (bins 32..64 across 256 steps)
    tf_c = torch.from_numpy(toks_4d).to(DEVICE, dtype=torch.float32) - mean_v.view(1, 1, 1, D)
    t_pool = tf_c.mean(dim=1) @ V[:, :24]
    t_256 = F.interpolate(t_pool.permute(0, 2, 1), size=256, mode="linear", align_corners=False).permute(0, 2, 1)
    Z = torch.cat([t_256.reshape(-1, 24), torch.ones(14 * 256, 1, device=DEVICE)], dim=1)
    hf_energy = torch.from_numpy(mels_14[:, 32:, :].mean(axis=1).reshape(-1, 1)).to(DEVICE, dtype=torch.float32)
    split_t = 11 * 256
    reg_t = 5.0 * torch.eye(Z.shape[1], device=DEVICE)
    reg_t[-1, -1] = 0.0
    Wt = torch.linalg.solve(Z[:split_t].T @ Z[:split_t] + reg_t, Z[:split_t].T @ hf_energy[:split_t])
    pt = Z[split_t:] @ Wt
    hf_r2 = float(torch.clamp(1.0 - ((hf_energy[split_t:] - pt) ** 2).sum() / (((hf_energy[split_t:] - hf_energy[split_t:].mean()) ** 2).sum() + 1e-8), -1.0, 1.0).item())

    proj_ep = (tf_c[target_ep] @ V[:, :5]).cpu().numpy()
    return {
        "grid_shape": [Fg, Tg],
        "dim": D,
        "eff_rank": eff_rank,
        "spec_r2": spec_r2,
        "hf_transient_r2": hf_r2,
        "svals": svals[:64].tolist(),
        "proj5": proj_ep,
    }


aud_models = [
    ("AST (AudioSet Acoustic ViT)", lambda: extract_audio_ast(aud_mels)),
    ("Whisper-Base (Speech 1D Enc)", lambda: extract_audio_whisper(aud_mels)),
    ("DINOv3 (2D Vision on Mel)", lambda: extract_audio_2d_vit(dinov3, aud_mels)),
    ("SigLIP2 (2D VLM on Mel)", lambda: extract_audio_2d_vit(siglip2, aud_mels)),
]

aud_summary = {}
for name, fn in aud_models:
    toks = fn()
    res = svd_audio_metrics(toks, aud_mels)
    aud_summary[name] = res
    print(f"  [Audio · {name}] grid={res['grid_shape']} d={res['dim']} | EffRank={res['eff_rank']:.1f} | Spec_R2={res['spec_r2']:.3f} | HF_Impact_R2={res['hf_transient_r2']:.3f}")

# Plot FIGURE 4
fig = plt.figure(figsize=(18.0, 9.4), dpi=260, facecolor="white")
gs = gridspec.GridSpec(4, 9, width_ratios=[1.55, 0.12, 1, 1, 1, 1, 1, 0.36, 1.45], wspace=0.14, hspace=0.40)

fig.suptitle(
    "Observation Scaling Law — Part IV: Contact Audio Spectrogram Subspace  (Acoustic AST vs. Speech Whisper vs. 2D Vision)",
    fontsize=14, fontweight="bold", y=0.975, color="#0f172a"
)

ax_mel = fig.add_subplot(gs[0:2, 0])
ax_mel.imshow(aud_mels[target_ep], origin="lower", aspect="auto", cmap="magma")
ax_mel.set_title("Input Causal Log-Mel (64×256)\nEpisode 04 · Full Grasp-to-Place", fontsize=10, fontweight="bold")
ax_mel.set_ylabel("Mel Freq Bin", fontsize=9)
ax_mel.set_xticks([0, 128, 224])
ax_mel.set_xticklabels(["0s", "4.3s", "7.5s (Impact)"], fontsize=8)

ax_frc = fig.add_subplot(gs[2:4, 0])
t_sec = np.arange(256) / 30.0
ax_frc.plot(t_sec, aud_forces[target_ep], color="#ea580c", lw=1.8, label="|F_jaw| [N]")
ax_frc_tw = ax_frc.twinx()
ax_frc_tw.plot(t_sec, aud_mels[target_ep, 32:, :].mean(axis=0), color="#2563eb", lw=1.3, alpha=0.85, label="HF Mel")
ax_frc.set_title("Synchronized Contact Force &\nHigh-Freq Acoustic Transient", fontsize=9.5, fontweight="bold")
ax_frc.set_xlabel("Episode Time [s]", fontsize=9)
ax_frc.set_ylabel("Jaw Force [N]", color="#ea580c", fontsize=8.5)
ax_frc_tw.set_ylabel("HF Log-Mel", color="#2563eb", fontsize=8.5)
ax_frc.grid(True, alpha=0.25)

aud_names = [m[0] for m in aud_models]
for r_idx, name in enumerate(aud_names):
    res = aud_summary[name]
    proj5 = res["proj5"]
    t_col = "#0f766e" if r_idx == 0 else ("#b45309" if r_idx == 1 else "#b91c1c")
    for c_idx in range(5):
        ax = fig.add_subplot(gs[r_idx, c_idx + 2])
        g2 = proj5[:, :, c_idx]
        vm = np.percentile(np.abs(g2), 97) + 1e-6
        ax.imshow(g2, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-vm, vmax=vm, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(0.8)
        if c_idx == 2:
            ax.set_title(
                f"{name}  ({res['grid_shape'][0]}×{res['grid_shape'][1]}, d={res['dim']})  [Spec R²={res['spec_r2']:.2f} | HF Impact R²={res['hf_transient_r2']:.2f}]",
                fontsize=9.8, fontweight="bold", pad=5, color=t_col
            )
        if r_idx == 3:
            ax.set_xlabel(f"⟨x − x̄, v_{c_idx+1}⟩  (Time →)", fontsize=9.5, labelpad=4)

gs_ra = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[:, 8], hspace=0.42)
ax_ba = fig.add_subplot(gs_ra[0])
short_aud = ["AST\n(AudioSet)", "Whisper\n(Speech)", "DINOv3\n(2D Vis)", "SigLIP2\n(2D VLM)"]
ya = np.arange(len(aud_names))
ax_ba.barh(ya - 0.17, [max(0.0, aud_summary[n]["spec_r2"]) for n in aud_names], height=0.32, color="#0ea5e9", label="2D Time-Freq R²")
ax_ba.barh(ya + 0.17, [max(0.0, aud_summary[n]["hf_transient_r2"]) for n in aud_names], height=0.32, color="#f97316", label="HF Impact R²")
ax_ba.set_yticks(ya)
ax_ba.set_yticklabels(short_aud, fontsize=8.5)
ax_ba.invert_yaxis()
ax_ba.set_xlim(0, 1.04)
ax_ba.set_xlabel("Held-out Acoustic Probe R²", fontsize=9)
ax_ba.set_title("Acoustic Contact Fidelity", fontsize=10, fontweight="bold")
ax_ba.grid(axis="x", alpha=0.3)
ax_ba.legend(loc="lower right", fontsize=7.8)

ax_sa = fig.add_subplot(gs_ra[1])
ca = ["#0d9488", "#d97706", "#dc2626", "#9333ea"]
for idx_l, n in enumerate(aud_names):
    sv = np.array(aud_summary[n]["svals"][:32])
    sv = sv / sv[0]
    ax_sa.plot(np.arange(1, len(sv) + 1), sv, "-" if idx_l == 0 else "--", lw=1.8, color=ca[idx_l], label=short_aud[idx_l].replace("\n", " "))
ax_sa.set_yscale("log")
ax_sa.set_xlabel("Singular Vector Index k", fontsize=9)
ax_sa.set_ylabel("Normalized σ_k / σ_1", fontsize=9)
ax_sa.set_title("Spectrogram Singular Spectrum", fontsize=10, fontweight="bold")
ax_sa.grid(True, alpha=0.3)
ax_sa.legend(fontsize=7.5, loc="upper right")

fig.savefig(OUT_DIR / "fig4_contact_audio_svd.png", bbox_inches="tight", dpi=260)
plt.close(fig)
print("Saved fig4_contact_audio_svd.png")

clean_aud = {k: {kk: vv for kk, vv in v.items() if kk != "proj5"} for k, v in aud_summary.items()}
(OUT_DIR / "summary_audio.json").write_text(json.dumps(clean_aud, indent=2))
print("AUDIO_DONE")
