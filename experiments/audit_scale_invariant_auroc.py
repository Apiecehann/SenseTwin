"""5-second scale-invariant audit: Spatial AUROC & Top-10% FG Precision for Vision, Tactile (GelSight & XenseWS), and Contact Audio."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/root/gpufree-data/dzh/models/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from transformers import ASTModel, WhisperModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.osl_part1_single_modality import TimmViTGrid, load_sparsh

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
H5_PATH = (Path(__file__).resolve().parents[1] / "outputs/omni01_scarlett_xlr_8demos/dataset/omni01_scarlett_xlr_taxim.h5")


def roc_auc_np(scores: np.ndarray, labels_bool: np.ndarray) -> float:
    pos = scores[labels_bool]
    neg = scores[~labels_bool]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    # Exact Mann-Whitney U AUROC
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).mean() + 0.5 * (diff == 0).mean()))


def topk_fg_precision(scores: np.ndarray, labels_bool: np.ndarray, frac: float = 0.15) -> float:
    flat_s = scores.reshape(-1)
    flat_y = labels_bool.reshape(-1)
    k = max(1, int(round(frac * len(flat_s))))
    top_idx = np.argpartition(flat_s, -k)[-k:]
    return float(flat_y[top_idx].mean())


def dyn_delta(toks: np.ndarray) -> np.ndarray:
    X = F.normalize(torch.from_numpy(toks).to(DEVICE, dtype=torch.float32), dim=-1)
    return (1.0 - (X * X[0:1]).sum(dim=-1)).clamp(min=0.0).cpu().numpy()


def main():
    stride = 2
    with h5py.File(H5_PATH, "r") as f:
        ep = f["episode_0000"]
        sc_seq = ep["observation.images.scene"][::stride]
        gs_seq = ep["observation.sensors/tactile:pad_left/values"][::stride]
        gs_dep = ep["observation.sensors/tactile_depth:pad_left/values"][::stride, ..., 0] * 1000.0
        xs_seq = ep["observation.sensors/xense:pad_left/values"][::stride]
        xs_dep = ep["observation.sensors/xense_depth:pad_left/values"][::stride, ..., 0] * 1000.0
        aud_raw = ep["observation.sensors/audio:mic/values"][:, :, :, 0]  # (285, 64, 16)

    T = len(sc_seq)
    dinov3 = TimmViTGrid("vit_base_patch16_dinov3.lvd1689m").to(DEVICE).eval()
    siglip2 = TimmViTGrid("vit_base_patch16_siglip_224.v2_webli").to(DEVICE).eval()
    sparsh = load_sparsh("dino")

    @torch.no_grad()
    def run_vit(imgs, hw, m):
        gh, gw = hw[0] // 16, hw[1] // 16
        outs = []
        for i in range(0, len(imgs), 32):
            b = F.interpolate(torch.from_numpy(imgs[i:i+32]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0, size=hw, mode="bilinear", align_corners=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outs.append(m.forward_grid(b, gh, gw).float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    @torch.no_grad()
    def run_sp(imgs, hw):
        bg = torch.from_numpy(imgs[0:1]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
        outs = []
        for i in range(0, len(imgs), 32):
            c = torch.from_numpy(imgs[i:i+32]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
            p = torch.from_numpy(imgs[np.maximum(0, np.arange(i, min(len(imgs), i+32))-2)]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
            x6 = (F.interpolate(torch.cat([torch.clamp((c-bg)+0.5,0,1), torch.clamp((p-bg)+0.5,0,1)], dim=1), size=hw, mode="bilinear", align_corners=False) - 0.5) / 0.25
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outs.append(sparsh.forward_spatial(x6).float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    # 1) Vision Dynamic Change & Tracking AUROC (scale-invariant!)
    sc_dv, sc_sg = run_vit(sc_seq, (384, 512), dinov3), run_vit(sc_seq, (384, 512), siglip2)
    pix_diff = F.interpolate(torch.from_numpy(np.abs(sc_seq.astype(np.float32) - sc_seq[0:1].astype(np.float32)).mean(axis=-1)/255.0).unsqueeze(1), size=(24, 32), mode="area").squeeze(1).numpy()
    del_dv, del_sg = dyn_delta(sc_dv), dyn_delta(sc_sg)

    anchor_t = 56
    roi = np.zeros((24, 32), dtype=bool); roi[10:20, 12:24] = True
    sij = np.unravel_index(np.argmax(pix_diff[anchor_t] * roi), (24, 32))
    Xn_dv = F.normalize(torch.from_numpy(sc_dv).to(DEVICE), dim=-1)
    Xn_sg = F.normalize(torch.from_numpy(sc_sg).to(DEVICE), dim=-1)
    trk_dv = (Xn_dv * Xn_dv[anchor_t, sij[0], sij[1]].view(1,1,1,-1)).sum(-1).cpu().numpy()
    trk_sg = (Xn_sg * Xn_sg[anchor_t, sij[0], sij[1]].view(1,1,1,-1)).sum(-1).cpu().numpy()

    vis_del_auc_dv, vis_del_auc_sg = [], []
    vis_del_p10_dv, vis_del_p10_sg = [], []
    vis_trk_auc_dv, vis_trk_auc_sg = [], []
    vis_trk_p10_dv, vis_trk_p10_sg = [], []
    for t in range(T):
        fg = pix_diff[t] > 0.045
        bg = pix_diff[t] < 0.015
        if fg.sum() >= 10 and bg.sum() >= 50:
            m = fg | bg
            vis_del_auc_dv.append(roc_auc_np(del_dv[t][m], fg[m]))
            vis_del_auc_sg.append(roc_auc_np(del_sg[t][m], fg[m]))
            vis_del_p10_dv.append(topk_fg_precision(del_dv[t], fg, frac=0.10))
            vis_del_p10_sg.append(topk_fg_precision(del_sg[t], fg, frac=0.10))
            vis_trk_auc_dv.append(roc_auc_np(trk_dv[t][m], fg[m]))
            vis_trk_auc_sg.append(roc_auc_np(trk_sg[t][m], fg[m]))
            vis_trk_p10_dv.append(topk_fg_precision(trk_dv[t], fg, frac=0.10))
            vis_trk_p10_sg.append(topk_fg_precision(trk_sg[t], fg, frac=0.10))
    print("DEBUG t=56 fg_sum, bg_sum:", int((pix_diff[56]>0.045).sum()), int((pix_diff[56]<0.015).sum()),
          "del_dv fg/bg:", float(del_dv[56][pix_diff[56]>0.045].mean()), float(del_dv[56][pix_diff[56]<0.015].mean()),
          "del_sg fg/bg:", float(del_sg[56][pix_diff[56]>0.045].mean()), float(del_sg[56][pix_diff[56]<0.015].mean()),
          "del_p10 dv/sg:", float(np.mean(vis_del_p10_dv)), float(np.mean(vis_del_p10_sg)), flush=True)

    # 2) Tactile GelSight Mini & XenseWS Dynamic Change AUROC (scale-invariant!)
    def eval_tac_auroc(imgs, dep, hw):
        gh, gw = hw[0] // 16, hw[1] // 16
        d_sp = dyn_delta(run_sp(imgs, hw))
        d_dv = dyn_delta(run_vit(imgs, hw, dinov3))
        d_sg = dyn_delta(run_vit(imgs, hw, siglip2))
        dg = F.interpolate(torch.from_numpy(dep).unsqueeze(1), size=(gh, gw), mode="area").squeeze(1).numpy()
        aucs = [[], [], []]
        p20s = [[], [], []]
        for t in range(T):
            fg = dg[t] > 0.45
            bg = dg[t] < 0.04
            if fg.sum() >= 8 and bg.sum() >= 15:
                m = fg | bg
                for idx_m, dl in enumerate((d_sp, d_dv, d_sg)):
                    aucs[idx_m].append(roc_auc_np(dl[t][m], fg[m]))
                    p20s[idx_m].append(topk_fg_precision(dl[t], fg, frac=0.20))
        return {
            "auroc": {"sparsh_dino": float(np.mean(aucs[0])), "dinov3": float(np.mean(aucs[1])), "siglip2": float(np.mean(aucs[2]))},
            "top20_prec": {"sparsh_dino": float(np.mean(p20s[0])), "dinov3": float(np.mean(p20s[1])), "siglip2": float(np.mean(p20s[2]))},
        }

    gs_res = eval_tac_auroc(gs_seq, gs_dep, (240, 320))
    xs_res = eval_tac_auroc(xs_seq, xs_dep, (336, 192))

    # 3) Audio Temporal Impact Detection AUROC (AST vs Whisper vs DINOv3 vs SigLIP2 along the 284-step episode!)
    ast_m = ASTModel.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593").to(DEVICE).eval()
    wh_m = WhisperModel.from_pretrained("openai/whisper-base").encoder.to(DEVICE).eval()
    L = 284
    mel_ep = aud_raw[:L, :, -1].T  # (64, 284)
    hf_en = mel_ep[32:, :].mean(axis=0)  # (284,)
    imp_mask = hf_en > (hf_en.min() + 0.20 * np.ptp(hf_en))  # true metallic impact frames
    sil_mask = hf_en < (hf_en.min() + 0.02 * np.ptp(hf_en))  # true silent frames

    with torch.no_grad():
        x = torch.from_numpy(mel_ep)[None, None].to(DEVICE, dtype=torch.float32)
        xn = (x - x.mean()) / (x.std() + 1e-6)
        x_ast = F.interpolate(xn, size=(128, 1024), mode="bilinear", align_corners=False).squeeze(1).transpose(1, 2)
        f_ast = ast_m(input_values=x_ast).last_hidden_state[:, 2:, :].reshape(1, 12, 101, 768).mean(dim=1)[0]  # (101, 768)
        f_ast_t = F.interpolate(f_ast.T[None], size=L, mode="linear", align_corners=False)[0].T  # (284, 768)

        x_w = F.interpolate(xn, size=(80, L * 2), mode="bilinear", align_corners=False).squeeze(1)
        pad = torch.zeros(1, 80, 3000, device=DEVICE); pad[:, :, : L * 2] = x_w
        f_wh_t = wh_m(pad).last_hidden_state[0, :L, :]  # (284, 512)

        x01 = F.interpolate(((x - x.amin()) / (x.amax() - x.amin() + 1e-6)).repeat(1, 3, 1, 1), size=(224, 448), mode="bilinear", align_corners=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f_dv_t = F.interpolate(dinov3.forward_grid(x01, 14, 28).float().mean(dim=1)[0].T[None], size=L, mode="linear", align_corners=False)[0].T
            f_sg_t = F.interpolate(siglip2.forward_grid(x01, 14, 28).float().mean(dim=1)[0].T[None], size=L, mode="linear", align_corners=False)[0].T

    aud_aucs = {}
    for name, ft in [("AST", f_ast_t), ("Whisper", f_wh_t), ("DINOv3_2D", f_dv_t), ("SigLIP2_2D", f_sg_t)]:
        fn = F.normalize(ft, dim=-1)
        ref_sil = F.normalize(fn[torch.from_numpy(sil_mask).to(DEVICE)].mean(dim=0, keepdim=True), dim=-1)
        dist = (1.0 - (fn * ref_sil).sum(dim=-1)).cpu().numpy()
        m = imp_mask | sil_mask
        aud_aucs[name] = roc_auc_np(dist[m], imp_mask[m])

    out = {
        "vision_motion_delta_auroc": {"dinov3": float(np.mean(vis_del_auc_dv)), "siglip2": float(np.mean(vis_del_auc_sg))},
        "vision_tracking_auroc": {"dinov3": float(np.mean(vis_trk_auc_dv)), "siglip2": float(np.mean(vis_trk_auc_sg))},
        "vision_tracking_top10_prec": {"dinov3": float(np.mean(vis_trk_p10_dv)), "siglip2": float(np.mean(vis_trk_p10_sg))},
        "gelsight_mini_contact": gs_res,
        "xense_ws_contact": xs_res,
        "audio_impact_detection_auroc": aud_aucs,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
