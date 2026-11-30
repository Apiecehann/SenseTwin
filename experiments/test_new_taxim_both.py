import sys
from pathlib import Path
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hardware.sensors.taxim_optical import (
    TaximOpticalModel,
    default_gelsight_calib_dir,
    default_xense_calib_dir,
)
from hardware.sensors.tactile_viz import render_gelsight_panel

h5_p = (Path(__file__).resolve().parents[1] / "outputs/omni01_scarlett_xlr_8demos/dataset/omni01_scarlett_xlr.h5")
with h5py.File(h5_p, "r") as f:
    ep_k = sorted([k for k in f.keys() if k.startswith("episode_")])[0]
    ep = f[ep_k]
    td_l = ep["observation.sensors/tactile_depth:pad_left/values"][112, ..., 0] * 1000.0  # (128, 128) mm
    td_r = ep["observation.sensors/tactile_depth:pad_right/values"][112, ..., 0] * 1000.0

# 1) New Calibrated GelSight Mini (160x120 landscape 4:3, polycalib + 7x9 soft dots)
gs_model = TaximOpticalModel(default_gelsight_calib_dir(), device="cuda:0")
td_l_gs = F.interpolate(torch.from_numpy(td_l)[None, None], size=(120, 160), mode="bilinear", align_corners=False)[0]
td_r_gs = F.interpolate(torch.from_numpy(td_r)[None, None], size=(120, 160), mode="bilinear", align_corners=False)[0]
gs_l_rgb, gs_l_def, _ = gs_model.render_batch(td_l_gs, shear_xy_mm=np.array([[0.35, -0.20]], dtype=np.float32))
gs_r_rgb, gs_r_def, _ = gs_model.render_batch(td_r_gs, shear_xy_mm=np.array([[-0.30, 0.20]], dtype=np.float32))

out_dir = (Path(__file__).resolve().parents[1] / "outputs/modality_svd_omni01")
render_gelsight_panel(
    gs_l_rgb[0], gs_l_def[0], gs_r_rgb[0], gs_r_def[0],
    left_area_mm2=148.0, right_area_mm2=89.0, force_n=35.2,
    sensor_label="GelSight Mini",
    out_path=out_dir / "preview_new_gelsight_mini.png",
    tile_w=240, tile_h=180,
)

# 2) New Calibrated OpenViTac XenseWS (120x210 portrait 4:7, OG000846 clean + OG001512, 20x11 = 220 physical dots!)
xs_left_model = TaximOpticalModel(default_xense_calib_dir("OG000846"), use_clean_bg=True, device="cuda:0")
xs_right_model = TaximOpticalModel(default_xense_calib_dir("OG001512"), use_clean_bg=False, device="cuda:0")
# In portrait XenseWS (long axis along finger z = vertical v, short axis across x = horizontal u), transpose cylinder axis appropriately or test!
td_l_xs = F.interpolate(torch.from_numpy(td_l.T)[None, None], size=(210, 120), mode="bilinear", align_corners=False)[0]
td_r_xs = F.interpolate(torch.from_numpy(td_r.T)[None, None], size=(210, 120), mode="bilinear", align_corners=False)[0]
xs_l_rgb, xs_l_def, _ = xs_left_model.render_batch(td_l_xs, shear_xy_mm=np.array([[0.25, -0.35]], dtype=np.float32))
xs_r_rgb, xs_r_def, _ = xs_right_model.render_batch(td_r_xs, shear_xy_mm=np.array([[-0.25, 0.35]], dtype=np.float32))

render_gelsight_panel(
    xs_l_rgb[0], xs_l_def[0], xs_r_rgb[0], xs_r_def[0],
    left_area_mm2=132.0, right_area_mm2=84.0, force_n=35.2,
    sensor_label="XenseWS",
    out_path=out_dir / "preview_new_xense_ws.png",
    tile_w=160, tile_h=280,
)
print("PREVIEW_DONE")
