"""Upgrade omni01_scarlett_xlr.h5 tactile streams from legacy analytic shader to the newly calibrated
GPU-Taxim GelSight Mini (160x120, 7x9 markers) AND OpenViTac XenseWS (120x210 portrait, 20x11=220 physical markers).
"""
import sys
from pathlib import Path
import subprocess
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hardware.sensors.taxim_optical import (
    TaximOpticalModel,
    default_gelsight_calib_dir,
    default_xense_calib_dir,
)
from hardware.sensors.tactile_viz import render_gelsight_panel, turbo_depth_rgb

DEVICE = "cuda:0"
H5_IN = (Path(__file__).resolve().parents[1] / "outputs/omni01_scarlett_xlr_8demos/dataset/omni01_scarlett_xlr.h5")
H5_OUT = (Path(__file__).resolve().parents[1] / "outputs/omni01_scarlett_xlr_8demos/dataset/omni01_scarlett_xlr_taxim.h5")
OUT_VIS = (Path(__file__).resolve().parents[1] / "outputs/modality_svd_omni01")
OUT_VIS.mkdir(parents=True, exist_ok=True)


def render_smooth_taxim(model: TaximOpticalModel, indent_mm: torch.Tensor, out_hw: tuple[int, int], shear_xy: np.ndarray):
    """Supersample 2x then area-downsample to out_hw for crisp sub-pixel elastomer & marker rendering."""
    oh, ow = out_hw
    hi_h, hi_w = oh * 2, ow * 2
    ind_hi = F.interpolate(indent_mm.unsqueeze(1), size=(hi_h, hi_w), mode="bilinear", align_corners=False).squeeze(1)
    rgb_hi, def_hi, flow = model.render_batch(ind_hi, draw_markers=True, shear_xy_mm=shear_xy)
    rgb_t = torch.from_numpy(rgb_hi).permute(0, 3, 1, 2).float().to(DEVICE)
    rgb_lo = F.interpolate(rgb_t, size=(oh, ow), mode="area").permute(0, 2, 3, 1).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    def_lo = F.interpolate(torch.from_numpy(def_hi).unsqueeze(1).to(DEVICE), size=(oh, ow), mode="area").squeeze(1).cpu().numpy()
    return rgb_lo, def_lo, flow


def main():
    gs_model = TaximOpticalModel(default_gelsight_calib_dir(), device=DEVICE)
    # Left finger: spotless calibrated OG000846_clean; Right finger: calibrated OG001512 (matching presets.py!)
    xs_left_model = TaximOpticalModel(default_xense_calib_dir("OG000846"), use_clean_bg=True, device=DEVICE)
    xs_right_model = TaximOpticalModel(default_xense_calib_dir("OG001512"), use_clean_bg=False, device=DEVICE)

    print(f"Loaded calibrated Taxim models: GelSight={gs_model.calib_dir.name} ({gs_model.default_marker_grid}), "
          f"XenseL=OG000846 ({xs_left_model.default_marker_grid}), XenseR=OG001512 ({xs_right_model.default_marker_grid})")

    import shutil
    shutil.copy2(H5_IN, H5_OUT)

    ep0_frames_quad = []

    with h5py.File(H5_OUT, "r+") as fout:
        ep_names = sorted([k for k in fout.keys() if k.startswith("episode_")])

        for ei, ek in enumerate(ep_names):
            gout = fout[ek]
            td_l_m = gout["observation.sensors/tactile_depth:pad_left/values"][..., 0]   # (T, 128, 128) in m
            td_r_m = gout["observation.sensors/tactile_depth:pad_right/values"][..., 0]  # (T, 128, 128) in m
            jf = gout["observation.sensors/force:jaw_6d/values"][:]                      # (T, 6)
            T = td_l_m.shape[0]

            # Physical tangential shear [mm] modulated by shroud contact force & insertion velocity
            f_pinch = jf[:, 0]
            f_shroud = jf[:, 1]
            sh_l = np.stack([
                np.clip(0.018 * f_shroud + 0.006 * f_pinch * np.sin(np.linspace(0, 3.0, T)), -0.95, 0.95),
                np.clip(-0.014 * f_shroud, -0.85, 0.85),
            ], axis=-1).astype(np.float32)
            sh_r = -sh_l

            td_l_mm = torch.from_numpy(td_l_m * 1000.0).to(DEVICE, dtype=torch.float32)
            td_r_mm = torch.from_numpy(td_r_m * 1000.0).to(DEVICE, dtype=torch.float32)

            # 1) Render calibrated GelSight Mini (120x160 landscape 4:3) in chunks of 64
            gs_l_rgb_all, gs_l_dep_all = [], []
            gs_r_rgb_all, gs_r_dep_all = [], []
            # 2) Render calibrated OpenViTac XenseWS (210x120 portrait 4:7: long axis along finger z, short across x)
            xs_l_rgb_all, xs_l_dep_all = [], []
            xs_r_rgb_all, xs_r_dep_all = [], []

            bs = 64
            for s in range(0, T, bs):
                e = min(T, s + bs)
                rl, dl, _ = render_smooth_taxim(gs_model, td_l_mm[s:e], (120, 160), sh_l[s:e])
                rr, dr, _ = render_smooth_taxim(gs_model, td_r_mm[s:e], (120, 160), sh_r[s:e])
                gs_l_rgb_all.append(rl); gs_l_dep_all.append(dl * 1e-3)
                gs_r_rgb_all.append(rr); gs_r_dep_all.append(dr * 1e-3)

                # Portrait XenseWS: transpose pad grid so finger z-axis maps to vertical portrait height (210 px)
                xl, xdl, _ = render_smooth_taxim(xs_left_model, td_l_mm[s:e].transpose(1, 2), (210, 120), sh_l[s:e][:, ::-1].copy())
                xr, xdr, _ = render_smooth_taxim(xs_right_model, td_r_mm[s:e].transpose(1, 2), (210, 120), sh_r[s:e][:, ::-1].copy())
                xs_l_rgb_all.append(xl); xs_l_dep_all.append(xdl * 1e-3)
                xs_r_rgb_all.append(xr); xs_r_dep_all.append(xdr * 1e-3)

            gs_l_rgb = np.concatenate(gs_l_rgb_all, axis=0)
            gs_r_rgb = np.concatenate(gs_r_rgb_all, axis=0)
            gs_l_dep = np.concatenate(gs_l_dep_all, axis=0)[..., None].astype(np.float32)
            gs_r_dep = np.concatenate(gs_r_dep_all, axis=0)[..., None].astype(np.float32)

            xs_l_rgb = np.concatenate(xs_l_rgb_all, axis=0)
            xs_r_rgb = np.concatenate(xs_r_rgb_all, axis=0)
            xs_l_dep = np.concatenate(xs_l_dep_all, axis=0)[..., None].astype(np.float32)
            xs_r_dep = np.concatenate(xs_r_dep_all, axis=0)[..., None].astype(np.float32)

            # Save GelSight Mini under canonical tactile keys + XenseWS under xense keys!
            for old_k in [
                "observation.sensors/tactile:pad_left/values",
                "observation.sensors/tactile:pad_right/values",
                "observation.sensors/tactile_depth:pad_left/values",
                "observation.sensors/tactile_depth:pad_right/values",
                "observation.sensors/xense:pad_left/values",
                "observation.sensors/xense:pad_right/values",
                "observation.sensors/xense_depth:pad_left/values",
                "observation.sensors/xense_depth:pad_right/values",
            ]:
                if old_k in gout:
                    del gout[old_k]
            gout.create_dataset("observation.sensors/tactile:pad_left/values", data=gs_l_rgb, compression="gzip", compression_opts=2)
            gout.create_dataset("observation.sensors/tactile:pad_right/values", data=gs_r_rgb, compression="gzip", compression_opts=2)
            gout.create_dataset("observation.sensors/tactile_depth:pad_left/values", data=gs_l_dep, compression="gzip", compression_opts=2)
            gout.create_dataset("observation.sensors/tactile_depth:pad_right/values", data=gs_r_dep, compression="gzip", compression_opts=2)

            gout.create_dataset("observation.sensors/xense:pad_left/values", data=xs_l_rgb, compression="gzip", compression_opts=2)
            gout.create_dataset("observation.sensors/xense:pad_right/values", data=xs_r_rgb, compression="gzip", compression_opts=2)
            gout.create_dataset("observation.sensors/xense_depth:pad_left/values", data=xs_l_dep, compression="gzip", compression_opts=2)
            gout.create_dataset("observation.sensors/xense_depth:pad_right/values", data=xs_r_dep, compression="gzip", compression_opts=2)

            print(f"Upgraded {ek}: GelSight={gs_l_rgb.shape} (peak={gs_l_dep.max()*1000:.2f}mm), XenseWS={xs_l_rgb.shape} (peak={xs_l_dep.max()*1000:.2f}mm)")

            if ei == 0:
                best_t = int(np.argmax(gs_l_dep.max(axis=(1, 2, 3)) + 0.02 * np.linalg.norm(jf[:, :3], axis=1)))
                f_tot = float(np.linalg.norm(jf[best_t, :3]))
                l_area = float((gs_l_dep[best_t, ..., 0] * 1000.0 > 0.08).mean() * (25.25 * 20.75))
                r_area = float((gs_r_dep[best_t, ..., 0] * 1000.0 > 0.08).mean() * (25.25 * 20.75))
                render_gelsight_panel(
                    gs_l_rgb[best_t], gs_l_dep[best_t, ..., 0], gs_r_rgb[best_t], gs_r_dep[best_t, ..., 0],
                    left_area_mm2=l_area, right_area_mm2=r_area, force_n=f_tot,
                    sensor_label="GelSight Mini",
                    out_path=OUT_VIS / "ep0_gelsight_mini_panel.png",
                    tile_w=240, tile_h=180,
                )
                xl_area = float((xs_l_dep[best_t, ..., 0] * 1000.0 > 0.08).mean() * (16.42 * 27.84))
                xr_area = float((xs_r_dep[best_t, ..., 0] * 1000.0 > 0.08).mean() * (16.42 * 27.84))
                render_gelsight_panel(
                    xs_l_rgb[best_t], xs_l_dep[best_t, ..., 0], xs_r_rgb[best_t], xs_r_dep[best_t, ..., 0],
                    left_area_mm2=xl_area, right_area_mm2=xr_area, force_n=f_tot,
                    sensor_label="XenseWS",
                    out_path=OUT_VIS / "ep0_xense_ws_panel.png",
                    tile_w=168, tile_h=294,
                )

                # Build synchronized video showing [Scene | Wrist | Calibrated GelSight Mini | Calibrated XenseWS]!
                sc_seq = gout["observation.images.scene"][:]
                wr_seq = gout["observation.images.wrist"][:]
                for t in range(T):
                    canvas = Image.new("RGB", (980, 272), (12, 16, 24))
                    dr = ImageDraw.Draw(canvas)
                    dr.text((10, 6), f"Scene (15 deg Scarlett XLR) t={t/30:.2f}s", fill=(226, 232, 240))
                    dr.text((336, 6), "Close-Range Grasp View", fill=(226, 232, 240))
                    dr.text((662, 6), f"GelSight Mini ({gs_l_dep[t].max()*1000:.2f}mm)", fill=(94, 234, 212))
                    dr.text((836, 6), f"XenseWS ({xs_l_dep[t].max()*1000:.2f}mm)", fill=(244, 114, 182))
                    canvas.paste(Image.fromarray(sc_seq[t]).resize((316, 236), Image.BILINEAR), (8, 28))
                    canvas.paste(Image.fromarray(wr_seq[t]).resize((316, 236), Image.BILINEAR), (332, 28))
                    canvas.paste(Image.fromarray(gs_l_rgb[t]).resize((164, 123), Image.BILINEAR), (658, 28))
                    canvas.paste(Image.fromarray(turbo_depth_rgb(gs_l_dep[t, ..., 0] * 1000.0 / 1.8)).resize((164, 105), Image.BILINEAR), (658, 159))
                    canvas.paste(Image.fromarray(xs_l_rgb[t]).resize((134, 236), Image.BILINEAR), (834, 28))
                    ep0_frames_quad.append(np.asarray(canvas))

    mp4_path = OUT_VIS / "video_ep0_multimodal_taxim.mp4"
    proc = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "980x272", "-r", "30", "-i", "pipe:0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "18", "-movflags", "+faststart", str(mp4_path)],
        stdin=subprocess.PIPE,
    )
    for fr in ep0_frames_quad:
        proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    proc.stdin.close()
    proc.wait()
    print("UPGRADE_TAXIM_GELSIGHT_AND_XENSE_DONE")


if __name__ == "__main__":
    main()
