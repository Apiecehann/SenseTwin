"""Audit and package one independent daily trajectory (§52)."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import shutil
import h5py
import numpy as np
from PIL import Image
from recording import read_recording
from runtime.daily_diagnostics import PHASES


def sha256(path):
    digest=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def audit(path,terminal_dir):
    recording=read_recording(path)
    errors=[]
    physical=len(recording.events)==1 and recording.events[0].success
    if not np.array_equal(recording.steps,np.arange(recording.rows)):
        errors.append('noncontiguous_control_steps')
    if any(not np.isfinite(value).all() for value in recording.channels.values()):
        errors.append('nonfinite_numeric_channel')
    for view in ('scene','wrist'):
        frames=recording.images.get(view,())
        if len(frames)!=1 or len(frames[0])!=recording.rows:
            errors.append(f'{view}:missing_frames');continue
        for index,encoded in enumerate(frames[0]):
            try:
                with Image.open(io.BytesIO(encoded)) as decoded:
                    size=decoded.size
                    # Decode every JPEG, using the decoder's reduced DCT scale
                    # for blank-frame statistics instead of huge float arrays.
                    decoded.draft('RGB',(120,90))
                    frame=np.asarray(decoded.convert('RGB'))
            except (OSError,ValueError):
                errors.append(f'{view}:unreadable_frame:{index}');continue
            if size!=(960,720) or frame.std()<5 or np.mean(frame.max(2)<6)>.95:
                errors.append(f'{view}:invalid_frame:{index}')
        timing=recording.channels.get(f'diagnostics/daily/camera/{view}/timing')
        pose=recording.channels.get(f'diagnostics/daily/camera/{view}/pose')
        if timing is None or pose is None:
            errors.append(f'{view}:missing_calibration_or_timing')
        elif (not (timing[...,3]==1).all() or (timing[...,0]>timing[...,1]+1e-5).any()
              or (timing[...,1]>timing[...,2]+1e-5).any()
              or (timing[...,2]-timing[...,0]>1/recording.fps+1e-5).any()
              or (np.diff(timing[:,0,0]) < -1e-5).any()
              or not np.allclose(np.linalg.norm(pose[...,3:],axis=-1),1.,atol=1e-3)):
            errors.append(f'{view}:invalid_calibration_or_timing')
    terminal_path=Path(terminal_dir)/'terminal-state.npz'
    if not terminal_path.is_file():errors.append('missing_terminal_state')
    else:
        with np.load(terminal_path) as terminal:
            if any(not np.isfinite(terminal[key]).all() for key in terminal.files):
                errors.append('nonfinite_terminal_state')
            for view in ('scene','wrist'):
                key=f'camera_{view}_rgb'
                if key not in terminal or terminal[key].shape!=(1,720,960,3):
                    errors.append(f'{view}:missing_terminal_frame')
                elif terminal[key].std()<5 or np.mean(terminal[key].max(-1)<6)>.95:
                    errors.append(f'{view}:invalid_terminal_frame')
                clock=f'camera_{view}_timing'
                if clock not in terminal or not np.isclose(terminal[clock][0,2],terminal['physics_time'],atol=1e-5):
                    errors.append(f'{view}:terminal_clock_mismatch')
    coverage={}
    draw_path=Path(terminal_dir)/'draw.json'
    if (draw_path.is_file() and 'diagnostics/daily/camera/scene/pose' in recording.channels
            and 'nonfinite_numeric_channel' not in errors):
        from tools.daily_visibility import scene_coverage
        coverage=scene_coverage(recording,json.loads(draw_path.read_text()))
        if coverage['cropped_frames']:errors.append(f'scene:cropped_workpiece:{coverage["cropped_frames"]}')
    return recording,{'physical_success':bool(physical),'data_quality_pass':not errors,'errors':errors,
                      'scene_coverage':coverage}


def calibration(camera):
    eye=np.asarray(camera['eye']);forward=np.asarray(camera['lookat'])-eye
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,camera['up']);right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    transform=np.eye(4);transform[:3,:3]=np.stack([right,up,-forward],axis=1);transform[:3,3]=eye
    focal=camera['width']/2/np.tan(np.radians(camera['fov_deg']/2))
    return dict(K=[[focal,0,camera['width']/2],[0,focal,camera['height']/2],[0,0,1]],
                distortion=[0,0,0,0,0],T_parent_camera_opengl=transform.tolist(),parent=camera['bind'],
                camera_opengl_from_opencv=np.diag([1,-1,-1,1]).tolist())


def video(frames,path,fps):
    process=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','image2pipe','-vcodec','mjpeg',
        '-framerate',str(fps),'-i','pipe:0','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(path)],stdin=subprocess.PIPE)
    try:
        for frame in frames:process.stdin.write(frame)
        process.stdin.close()
    except BaseException:
        process.terminate();process.wait();raise
    if process.wait()!=0:raise RuntimeError(f'Video encoding failed: {path}')


def package(recording,attempt_dir,episode_dir,draw,quality):
    attempt_dir,episode_dir=Path(attempt_dir),Path(episode_dir)
    episode_dir.mkdir(parents=True,exist_ok=True)
    source_marker=episode_dir/'source.json'
    source_identity={'recording':str(recording.path.resolve()),'seed':draw['seed']}
    if source_marker.exists():
        if json.loads(source_marker.read_text())!=source_identity:
            raise ValueError('Episode directory belongs to a different physical trajectory')
    elif any(episode_dir.iterdir()):
        raise ValueError('Refusing to overwrite an episode without its source marker')
    else:source_marker.write_text(json.dumps(source_identity),encoding='utf-8')
    metadata={**draw,**quality,'frames':recording.rows,'control_hz':recording.fps,
        'units':{'length':'m','time':'s','angle':'rad','force':'N','mass':'kg',
                 'config/initial_yaw':'degree','cameras/fov_deg':'degree',
                 'config/trajectory_angle':'rad',
                 'robot/action/gripper':'dimensionless: +1 open, -1 close',
                 'robot/state/gripper_position':'m per finger',
                 'robot/state/joint_position':'rad for arm joints',
                 'diagnostics/daily/joint_velocity':'arm rad/s followed by fingers m/s',
                 'diagnostics/daily/cloth_hand_wrench':'world force N and torque Nm about hand COM, last physics substep after action',
                 'robot/action/joint_targets':'rad for arm joints'},
        'quaternion':'xyzw','timing_contract':'obs_t -> action_t -> obs_t+1',
        'camera_calibration':{c['name']:calibration(c) for c in draw['cameras']},
        'phase_codes':PHASES,'source_recording':str(recording.path.resolve()),
        'source_sha256':sha256(recording.path),'terminal_rgb_present':True,
        'path_reference':'object/world for rigid tasks; grip point/world for towel',
        'joint_velocity_timing':'before action',
        'contact_force_timing':'diagnostics/force and daily/contact_count: after action; observation/privileged.scene_state: before action',
        'path_reference_semantics':'nominal + perturbation is the Cartesian reference; measured motion is in robot/state and observation/privileged.scene_state',
        'action_pose_semantics':'robot/action/ee_pose is forward kinematics of joint targets; diagnostics/daily/tool_target is the Cartesian reference when its valid field is 1'}
    metadata['terminal_metrics']=json.loads((attempt_dir/'terminal-metrics.json').read_text())
    labels=attempt_dir/'physics-labels.json'
    if labels.is_file():
        metadata['physics_labels']=json.loads(labels.read_text())
        metadata['phase_codes']=metadata['physics_labels'].get('phase_codes',PHASES)
    provenance=attempt_dir/'provenance.json'
    if provenance.is_file():
        metadata['provenance_sha256']=sha256(provenance)
        shutil.copy2(provenance,episode_dir/'provenance.json')
    with h5py.File(episode_dir/'episode.h5','w') as out:
        out.attrs['metadata_json']=json.dumps(metadata)
        out.create_dataset('step_index',data=recording.steps)
        out.create_dataset('episode_time',data=recording.steps/recording.fps)
        out.create_dataset('sim_time',data=recording.channels['diagnostics/daily/camera/scene/timing'][:,0,2])
        out.create_dataset('dt',data=np.full(recording.rows,1/recording.fps))
        for key,value in recording.channels.items():
            out.create_dataset('channels/'+key,data=value[:,0],compression='gzip',shuffle=True)
        with np.load(attempt_dir/'terminal-state.npz') as terminal:
            for key in terminal.files:
                out.create_dataset('terminal/'+key,data=terminal[key],compression='gzip' if terminal[key].ndim else None)
                if key.startswith('camera_') and key.endswith('_rgb'):
                    Image.fromarray(terminal[key][0]).save(episode_dir/(key.replace('_rgb','')+'-terminal.png'))
    for view in ('scene','wrist'):video(recording.images[view][0],episode_dir/f'{view}.mp4',recording.fps)
    # Hard-link the original archive: portable episode folders without duplicating its bytes.
    linked=episode_dir/'recording.rrd'
    if linked.exists():
        if not os.path.samefile(recording.path,linked):
            raise ValueError('Episode archive differs from its physical recording')
    else:os.link(recording.path,linked)
    for name in ('config.json','task_config.json','spec.json','run.json'):
        source=recording.path.parent/name
        if source.is_file():shutil.copy2(source,episode_dir/name)
    (episode_dir/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return metadata
