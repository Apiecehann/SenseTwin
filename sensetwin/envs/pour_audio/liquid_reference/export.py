"""Export the actual rigid trajectory; do not copy MPM outcomes to a new fluid (tasks §22.1)."""
from pathlib import Path
from dataclasses import asdict
import hashlib
import json
import numpy as np
from pxr import UsdGeom, Gf
from sensetwin.sim.backends import resolve_symbol
from sensetwin.sim.install.pins import BLENDER_LIQUID_MIN_VERSION


def export_scene(recording_path, config_path, out, voxel_mm, samples, surface='native', solver='flip'):
    from sensetwin.learning.recording import read_recording
    from sensetwin.learning.recording.reader import recording_path as resolve_recording
    from sensetwin.sim.config import InstanceCfg
    from sensetwin.envs.config_file import read_task_config
    from sensetwin.envs.registry import load_env
    from sensetwin.content.audio_geometry.contents import funnel_panels
    from sensetwin.learning.visualization.replay_presentation import presentation_source_views, presentation_cameras, episode_rows
    from sensetwin.learning.visualization.replay_render_reader import pose_bodies
    from sensetwin.learning.visualization.replay_render_scene import _write_poses
    import imageio_ffmpeg

    source = resolve_recording(Path(recording_path)).resolve()
    recording = read_recording(source)
    sheet = read_task_config(config_path)
    cfg = sheet.build()
    if cfg.interaction not in ('pour','fill','stir','slosh'):
        raise ValueError('liquid refinement requires pour, fill, stir or slosh')
    if solver == 'pbf' and cfg.interaction == 'stir':
        raise ValueError('PBF reference does not implement paddle contacts; use FLIP for stirring')
    episodes = episode_rows(recording, recording.rows)
    if not episodes:
        raise ValueError('source has no complete episode')
    start, end, event, _ = episodes[0]
    seed = int(event.extra.get('seed', 1043))
    InstanceCfg(num_envs=1, seed=seed, physics_preset='precise').apply(cfg)
    env_type = load_env(sheet.task_id)
    presentation_source_views(recording, cfg, env_type.task_class)
    presentation_cameras(cfg, 1280)
    manager = resolve_symbol('NewtonManager')[0]
    env = env_type(cfg)
    try:
        stage = env.content_visual.backend._stage
        env.content_visual.close()
        env.content_visual = None
        stage.RemovePrim('/World/envs/env_0/AudioDeformable')
        labels = list(manager.get_model().body_label)
        poses = []
        for row in range(start, end):
            _write_poses(env, recording, row, pose_bodies(recording))
            manager.forward()
            poses.append(manager.get_state_0().body_q.numpy().copy())
        poses = np.asarray(poses)
        if not np.isfinite(poses).all():
            raise ValueError('nonfinite source rigid poses')
        for index, label in enumerate(labels):
            prim = stage.GetPrimAtPath(label)
            if not prim:
                continue
            xform = UsdGeom.Xformable(prim)
            xform.ClearXformOpOrder()
            xform.SetResetXformStack(True)
            p = poses[0,index]
            matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(float(p[6]), Gf.Vec3d(*map(float,p[3:6]))))
            matrix.SetTranslateOnly(Gf.Vec3d(*map(float,p[:3])))
            xform.AddTransformOp().Set(matrix)
        stage.Flatten().Export(str(out / 'scene.usdc'))
        np.savez_compressed(out / 'rigid.npz', poses=poses, labels=np.array(labels))
        job = dict(task=cfg.interaction, frames=len(poses), fps=30, seed=seed,
                   source_recording=str(source), source_rows=[start,end],
                   source_recording_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   cameras=[asdict(e) for e in cfg.sensors.entries if e.kind=='camera' and e.name=='scene'],
                   funnel_panels=funnel_panels() if cfg.interaction=='fill' else [],
                   voxel_mm=voxel_mm, samples=samples, surface=surface, solver=solver.upper(),
                   blender_min_version=BLENDER_LIQUID_MIN_VERSION,
                   ffmpeg=imageio_ffmpeg.get_ffmpeg_exe(),
                   note=f'New one-way {solver.upper()} liquid on recorded rigid motion; not original MPM states or outcomes.')
        (out / 'job.json').write_text(json.dumps(job,indent=2)+'\n',encoding='utf8')
    finally:
        env.close()
