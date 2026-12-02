"""Capture the final physical state before automatic reset (§52)."""
import json
from pathlib import Path
import numpy as np


def prepare_step(env):
    ids=list(env.arm_joint_ids)+list(env.finger_joint_ids)
    env.daily_joint_velocity=env.scene['robot'].data.joint_vel.torch[:,ids].clone()
    # Reuse the same pre-action camera sample as the JPEG read, without writing
    # millions of RGB values again as float64 scalar channels.
    from sensetwin.sensors.vision.camera import camera_entity_name
    from sensetwin.sensors.vision.camera_metadata import recorded_camera_metadata
    from sensetwin.envs.sensed import simulation_time
    env.daily_camera_meta={}
    for mount in env.cfg.sensors.resolved_mounts():
        env.daily_camera_meta[mount.name]=recorded_camera_metadata(
            env.scene[camera_entity_name(mount.name)],simulation_time(env))


def terminal(env):
    if (not getattr(env.cfg,'collection_metadata_dir','') or not hasattr(env,'_step_count_torch')
            or not bool((env._step_count_torch>0).any())):
        return
    def host(x):return x.detach().cpu().numpy().copy()
    robot=env.scene['robot'].data
    values={'joint_position':host(robot.joint_pos.torch),'joint_velocity':host(robot.joint_vel.torch),
            'robot_body_pose':host(robot.body_link_pose_w.torch),
            'physics_time':np.array(float(env.sim.get_physics_step_count())*env.cfg.sim.dt)}
    for name,body in env.scene.rigid_objects.items():
        values[name+'_pose']=host(body.data.root_link_pose_w.torch)
        values[name+'_velocity']=host(body.data.root_com_vel_w.torch)
    model=env.sim.physics_manager.get_model()
    env.daily_physics_labels={name:list(map(str,getattr(model,name)))
                              for name in ('body_label','shape_label') if getattr(model,name,None) is not None}
    env.daily_physics_labels['joint_names']=list(env.scene['robot'].joint_names)
    names=env.daily_physics_labels['joint_names']
    env.daily_physics_labels['arm_joint_names']=[names[i] for i in env.arm_joint_ids]
    env.daily_physics_labels['finger_joint_names']=[names[i] for i in env.finger_joint_ids]
    from sensetwin.envs.daily_manipulation.phases import PHASES
    env.daily_physics_labels['phase_codes']=list(PHASES)
    for name in ('body_mass','body_inertia','shape_body','shape_material_mu','shape_material_ke','shape_material_kd'):
        array=getattr(model,name,None)
        if array is not None:values['physics_'+name]=array.numpy().copy()
    if hasattr(env,'soft'):
        values.update(particle_position=env.soft.state().particle_q.numpy().copy(),
                      particle_velocity=env.soft.state().particle_qd.numpy().copy(),
                      rest_position=env.soft.rest.copy(),triangles=env.soft.triangles.copy())
        for name in ('particle_mass','particle_radius','tri_materials','edge_bending_properties'):
            values['physics_'+name]=getattr(model,name).numpy().copy()
        for name in ('soft_contact_ke','soft_contact_kd','soft_contact_mu'):
            values['physics_'+name]=np.array(float(getattr(model,name)))
        metrics=dict(env.cloth_values)
    else:
        from sensetwin.envs.daily_manipulation.rigid_mdp import measurements
        metrics={k:float(v[0]) for k,v in measurements(env).items()}
    if env.cfg.sensors.views:
        from sensetwin.sensors.vision.camera import camera_entity_name
        from sensetwin.sensors.vision.camera_sample import sample_camera
        from sensetwin.envs.sensed import simulation_time
        if hasattr(env,'update_particle_visual'):env.update_particle_visual()
        env.scene.sim.render_context.reset_transform_cadence()
        for mount in env.cfg.sensors.resolved_mounts():
            sensor=env.scene[camera_entity_name(mount.name)]
            sensor.update(0.)
            sample=sample_camera(sensor,mount.lens,simulation_time(env))
            for field in ('rgb','pose','timing'):
                values[f'camera_{mount.name}_{field}']=getattr(sample,field).copy()
    env.daily_terminal=(values,metrics)


def save_terminal(env):
    directory=getattr(env.cfg,'collection_metadata_dir','')
    if directory and hasattr(env,'daily_terminal'):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        arrays,metrics=env.daily_terminal
        np.savez_compressed(directory/'terminal-state.npz',**arrays)
        (directory/'terminal-metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
        (directory/'physics-labels.json').write_text(json.dumps(env.daily_physics_labels,indent=2),encoding='utf-8')
