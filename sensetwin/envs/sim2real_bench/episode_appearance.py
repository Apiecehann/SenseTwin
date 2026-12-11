"""Seeded studio materials, lighting, and calibrated scene-camera jitter."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from pxr import Sdf, Usd

from sensetwin.sensors.vision.camera_mount import camera_orientation
from sensetwin.sensors.vision.camera_resolve import camera_mounts
from sensetwin.sensors.vision.stage_reload import refresh_stage_views


def prepare_episode_views(env, spec):
    from isaaclab.sim.utils import get_current_stage

    stage = get_current_stage()
    layer = getattr(env, "_episode_appearance_layer", None)
    changed = spec.light_scale != 1.0 or any(
        key in spec.params for key in ("light_color_rgb", "table_rgb", "table_texture_path")
    )
    if changed or layer is not None:
        if layer is None:
            layer = Sdf.Layer.CreateAnonymous("episode_appearance.usda")
            stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier)
            env._episode_appearance_layer = layer
        layer.Clear()
        with Usd.EditContext(stage, layer):
            _apply_episode_appearance(stage, spec)
    # The studio and task geometry were installed after the first stage export.
    if changed or layer is not None or not getattr(env, "_studio_exported", False):
        refresh_stage_views(env)
        env._studio_exported = True

    jitter = any(spec.cam_eye_jitter) or any(spec.cam_lookat_jitter)
    if jitter or getattr(env, "_camera_was_jittered", False):
        entry = next(e for e in env.cfg.sensors.entries if e.name == "scene" and e.kind == "camera")
        eye = tuple(np.add(entry.eye, spec.cam_eye_jitter))
        lookat = tuple(np.add(entry.lookat, spec.cam_lookat_jitter))
        mount, = camera_mounts([replace(entry, eye=eye, lookat=lookat)])
        env.scene["camera_scene"].set_world_poses(
            torch.tensor([eye], dtype=torch.float32, device=env.device),
            torch.tensor([camera_orientation(mount)], dtype=torch.float32, device=env.device),
            convention="opengl",
        )
    env._camera_was_jittered = jitter


def _apply_episode_appearance(stage, spec):
    """Author render overrides (lighting, tabletop texture, or solid tone) after studio install."""
    from pxr import Gf, Sdf, UsdLux, UsdShade

    color = spec.params.get("light_color_rgb")
    if color is not None or spec.light_scale != 1.0:
        dome = UsdLux.DomeLight.Get(stage, "/World/Light")
        if dome:
            intensity = dome.GetIntensityAttr()
            intensity.Set(float(intensity.Get()) * spec.light_scale)
            if color is not None:
                dome.GetColorAttr().Set(Gf.Vec3f(*color))

    tex_path = spec.params.get("table_texture_path")
    tone = spec.params.get("table_rgb")
    if tex_path is None and tone is None:
        return
    for path in ("/World/envs/env_0/LabStudio/FeltTop", "/World/envs/env_0/Table"):
        prim = stage.GetPrimAtPath(path)
        if not prim:
            continue
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not mat:
            continue
        shader, _, _ = mat.ComputeSurfaceSource()
        diffuse = shader.GetInput("diffuseColor") if shader else None
        if not diffuse:
            continue
        if tex_path and Path(str(tex_path)).is_file():
            mat_path = str(mat.GetPath())
            st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/EpStReader")
            st_reader.CreateIdAttr("UsdPrimvarReader_float2")
            st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            uv_tex = UsdShade.Shader.Define(stage, f"{mat_path}/EpTableTex")
            uv_tex.CreateIdAttr("UsdUVTexture")
            uv_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex_path)))
            uv_tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            uv_tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            uv_tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            if tone is not None:
                uv_tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                    Gf.Vec4f(float(tone[0]), float(tone[1]), float(tone[2]), 1.0)
                )
            else:
                uv_tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(1.0, 1.0, 1.0, 1.0))
            uv_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
            uv_tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            diffuse.ConnectToSource(uv_tex.ConnectableAPI(), "rgb")
            if "table_roughness" in spec.params:
                rough_in = shader.GetInput("roughness")
                if rough_in:
                    rough_in.DisconnectSource()
                    rough_in.Set(float(spec.params["table_roughness"]))
        elif tone is not None:
            diffuse.DisconnectSource()
            diffuse.Set(Gf.Vec3f(*tone))
