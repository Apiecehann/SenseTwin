"""Free single-layer 37 cm square and two diagonal folds (tasks §52)."""
import numpy as np
import torch
import warp as wp
from sensetwin.sim.backends import configclass, ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg, generic_io_descriptor_warp, warp_capturable, warp_mdp
from sensetwin.envs.daily_manipulation.cloth_physics import ClothBinding, cloth_physics, cloth_mesh_material, cloth_contact_material, COUNT, NX
from sensetwin.envs.audio_physical.cfg import AudioPhysicalCfg, ObservationsCfg, box
from sensetwin.content.audio_geometry.sheet import mesh_edges
from sensetwin.envs.cfg import TaskMetaCfg, EpisodeCfg
from sensetwin.envs.env import ManipulationTaskEnv
from sensetwin.envs.interfaces import Task
from sensetwin.envs.kit import TaskSceneCfg
from sensetwin.envs.workbench_common import workbench_spec, Conditions, finish_when_held
from sensetwin.robots.kinematics import finger_tool_point

FIELDS = ('span_y','span_x','height','rms_speed','max_stretch','overlay_error','shape_error','layer_coverage','captures',
          'attached','first_lift','second_lift','diagonal_seen','tool_clearance','invalid')
OFFSET = len(FIELDS)
DIM = OFFSET+6*COUNT


def measure(env):
    q=env.soft.state().particle_q.numpy()
    v=env.soft.state().particle_qd.numpy()
    grid=q.reshape(env.cfg.cloth_grid_size,env.cfg.cloth_grid_size,3)
    finite=np.isfinite(q).all() and np.isfinite(v).all()
    if not finite:
        env.cloth_invalid=True
        result={name:float(env.cloth_values.get(name,0.)) for name in FIELDS}
        result.update(invalid=True,overlay_error=float('inf'),shape_error=float('inf'),rms_speed=float('inf'))
        return result
    lengths=np.linalg.norm(q[env.edges[:,0]]-q[env.edges[:,1]],axis=1)
    from sensetwin.content.daily_towel_geometry import overlay_error
    overlay,shape=overlay_error(q,*env.fold_correspondences[1])
    stacks=q[env.stack_groups,2]
    gaps=np.diff(np.sort(stacks,axis=1),axis=1)
    layer_coverage=float(((gaps>.002)&(gaps<.009)).all(axis=1).mean())
    point=env.release_tool.position(env.scene['robot'].data.body_link_pose_w.torch)[0].detach().cpu().numpy()
    env.first_lift |= bool(grid[-1,0,2]>.08 and env.soft.captured and not env.fold_seen[0])
    env.second_lift |= bool(grid[-1,-1,2]>.08 and env.soft.captured and env.fold_seen[0])
    if not env.soft.captured:
        # A capture counter cannot substitute for the released first triangle.
        e,s=overlay_error(q,*env.fold_correspondences[0])
        env.fold_seen[0] |= env.first_lift and e<.025 and s<.025
    stretch=float((lengths/env.rest_lengths).max())
    env.cloth_invalid |= not finite or stretch>1.35 or float(q[:,2].min())<.015
    return dict(span_y=float(np.ptp(q[:,1])),span_x=float(np.ptp(q[:,0])),
        height=float(np.ptp(q[:,2])),rms_speed=float(np.sqrt((v*v).sum(1).mean())),
        max_stretch=stretch,overlay_error=overlay,shape_error=shape,layer_coverage=layer_coverage,captures=env.soft.capture_count,
        attached=env.soft.captured,first_lift=env.first_lift,second_lift=env.second_lift,
        diagonal_seen=env.fold_seen[0],
        tool_clearance=float(point[2]-q[:,2].max()),invalid=env.cloth_invalid)


def cloth_conditions(v):
    result=dict(shape=v['shape_error']<.020 and v['height']<.05,
        overlay=v['overlay_error']<.018,four_layers=v['layer_coverage']>.80,settled=v['rms_speed']<.015,
        fold_grasps=v['captures']>=2,released=not v['attached'],
        stretch=v['max_stretch']<1.20,diagonal_fold=bool(v['diagonal_seen']),
        first_lift=bool(v['first_lift']),second_lift=bool(v['second_lift']),
        withdrawn=v['tool_clearance']>.13,valid=not v['invalid'])
    return result


@warp_capturable(False)
def cloth_success(env,out):
    if not hasattr(env,'edges'):
        wp.to_torch(out).fill_(False)
        return
    v=measure(env)
    env.cloth_values=v
    finish_when_held(env,out,torch.tensor([all(cloth_conditions(v).values())],device=env.device))


@warp_capturable(False)
def cloth_failure(env,out):
    wp.to_torch(out).fill_(getattr(env,'cloth_invalid',False))


@generic_io_descriptor_warp(observation_type='FreeClothQuarterFold')
@warp_capturable(False)
def cloth_state(env,out,term_dim=DIM):
    row=wp.to_torch(out)
    row.zero_()
    if not hasattr(env,'edges'):
        return
    count=env.soft.count
    if row.shape[1]!=term_dim or term_dim!=OFFSET+6*count:
        raise ValueError('Cloth observation width does not match the configured particle count')
    row[0,:OFFSET]=torch.tensor([env.cloth_values.get(k,0.) for k in FIELDS],device=env.device)
    row[0,OFFSET:OFFSET+3*count]=wp.to_torch(env.soft.state().particle_q).flatten()
    row[0,OFFSET+3*count:]=wp.to_torch(env.soft.state().particle_qd).flatten()
    env.update_particle_visual()


@configclass
class ClothSceneCfg(TaskSceneCfg):
    support=box('AudioSupport',(.80,1.15,.02),10.,(.50,0,.01),(.16,.22,.28))


@configclass
class ClothStateCfg(ObservationGroupCfg):
    scene_state=ObservationTermCfg(func=cloth_state,params={'term_dim':DIM})
    enable_corruption: bool=False


@configclass
class ClothObsCfg(ObservationsCfg):
    privileged: ClothStateCfg=ClothStateCfg()


@configclass
class ClothDoneCfg:
    time_out=TerminationTermCfg(func=warp_mdp().time_out,time_out=True)
    success=TerminationTermCfg(func=cloth_success)
    failure=TerminationTermCfg(func=cloth_failure)


@configclass
class ClothCfg(AudioPhysicalCfg):
    interaction: str='cloth_quarter_fold'
    scene: ClothSceneCfg=ClothSceneCfg(num_envs=1,env_spacing=2.5,replicate_physics=True,clone_in_fabric=False)
    observations: ClothObsCfg=ClothObsCfg()
    terminations: ClothDoneCfg=ClothDoneCfg()
    episode: EpisodeCfg=EpisodeCfg(length_s=240.,success_hold_s=3.)
    gripper_closed_q: float=.002
    cloth_second_grip_q: float=.006
    surface_friction: float=.8
    # The Panda collision finger extends 53.849 mm beyond its link origin.
    cloth_grip_offset: float=.054
    # Measured collision-free first-grasp hover: fingertip at (0.679,-0.179,0.085) m.
    # This is a reset pose, not a joint/cloth teleport during the episode.
    grasp_ready_joint_pos: dict={
        'panda_joint1':2.111614,'panda_joint2':-1.163902,'panda_joint3':-2.059682,
        'panda_joint4':-1.493173,'panda_joint5':-1.085024,'panda_joint6':1.981624,
        'panda_joint7':-1.313499,'panda_finger_joint.*':.014}
    cloth_approach_clearance: float=.06
    cloth_fold_heights: tuple=(.14,.10)
    approved_products: bool=True
    initial_xy: tuple=()
    initial_yaw: float=0.
    mass_multiplier: float=1.
    friction_multiplier: float=1.
    cloth_stiffness_multiplier: float=1.
    cloth_damping_multiplier: float=1.
    # VBD membrane and hinge coefficients are separate from display thickness.
    cloth_stretch_stiffness: float=500.
    cloth_area_stiffness: float=500.
    cloth_bend_stiffness: float=.001
    cloth_stretch_damping: float=.02
    cloth_bend_damping: float=.0005
    cloth_contact_damping: float=10.
    cloth_triangulation: str='uniform'
    cloth_grid_size: int=NX
    trajectory_amplitude: float=0.
    trajectory_angle: float=0.
    trajectory_speed: float=1.
    background_id: str='15_Electronics_Lab'
    tabletop_id: str='Wood002'
    curtain_id: str=''
    collection_metadata_dir: str=''
    physics_substeps: int=4
    initial_fold: str='flat'
    def __post_init__(self):
        super().__post_init__()
        cloth_mesh_material(self)
        cloth_contact_material(self)
        if self.cloth_triangulation not in ('uniform','alternating'):
            raise ValueError('Cloth triangulation must be uniform or alternating')
        if type(self.cloth_grid_size) is not int or self.cloth_grid_size not in (33,65):
            raise ValueError('Cloth grid size must be 33 or 65 vertices per side')
        self.observations.privileged.scene_state.params['term_dim']=OFFSET+6*self.cloth_grid_size**2
        if not self.gripper_closed_q<=self.cloth_second_grip_q<.009:
            raise ValueError('Second cloth grasp must be within the closed limit and below 0.009 m per finger')
        # Generic joint noise can put the fingers beside/below this close hover.
        # Cloth placement and path disturbances still use their own task settings.
        self.events.reset_robot.params.update(position_range=(0.,0.),velocity_range=(0.,0.))
        if len(self.cloth_fold_heights)!=2 or any(not .02<h<.35 for h in self.cloth_fold_heights):
            raise ValueError('Two cloth fold heights between 0.02 and 0.35 m are required')
        if not .02<=self.cloth_approach_clearance<=.20:
            raise ValueError('Cloth approach clearance must be between 0.02 and 0.20 m')
        # The folding board must resist the same fingertip loads as the table.
        self.contact_materials['*/AudioSupport/*'].update(ke=self.contact_ke)
        self.meta=TaskMetaCfg(task_id='OSL-ClothQuarterFold-Warp-v0',version='0.4.0',workflow='manager',
            description='Fold a single-layer square towel twice diagonally into four layers and release it.',
            tags=('daily_living','free_cloth','diagonal_folds'),requires=('newton.mjwarp','env.warp.manager'))
        self.scene.support.spawn.rigid_props.kinematic_enabled=True
        self.sim.physics=cloth_physics(self.sim.physics)
        self.episode_length_s=float(self.episode.length_s)


class ClothTask(Task):
    def __init__(self,cfg):
        if cfg.initial_fold!='flat':raise ValueError('The single-layer square towel must start flat')
        self.cfg=cfg
        count=cfg.cloth_grid_size**2;dimension=OFFSET+6*count
        self.spec=workbench_spec(cfg,state_dim=dimension,state_terms=('scene_state',),success_kind='cloth_quarter_fold',objects=('support',),
            extra={'metric_fields':{name:i for i,name in enumerate(FIELDS)},'particle_count':count,
                'particle_position_slice':[OFFSET,OFFSET+3*count],'particle_velocity_slice':[OFFSET+3*count,dimension],
                'grasp_model':'proximity-gated reacting spring attachment; opening releases it',
                'fixed_material_vertices':0,'rest_size_m':[.37,.37],'mesh_grid':[cfg.cloth_grid_size]*2,
                'initial_fold':cfg.initial_fold,'initial_layers':1,
                'initial_footprint_m':[.37,.37],
                'fold_order':['diagonal','diagonal'],'final_layers':4,
                **({'mesh_triangulation':'alternating'} if cfg.cloth_triangulation=='alternating' else {})})
    def success_check(self,state):
        return Conditions(cloth_conditions(state.task_values))


class ClothEnv(ManipulationTaskEnv):
    task_class=ClothTask
    object_names=('support',)
    object_slots=('support','support','support')
    hydroelastic_bodies=('panda_leftfinger','panda_rightfinger')
    contact_dimension_bodies=hydroelastic_bodies
    def __init__(self,cfg,**kwargs):
        if cfg.initial_fold!='flat':raise ValueError('The single-layer square towel must start flat')
        cfg.sim.physics.num_substeps=cfg.physics_substeps
        cfg.scene.table.spawn.size=(1.2,1.2,cfg.scene.table.spawn.size[2])
        self.soft=ClothBinding(cfg)
        self.soft_visual=None
        super().__init__(cfg,**kwargs)
        if cfg.sensors.views:
            from sensetwin.content.daily_towel_visual import DailyTowelVisual
            from sensetwin.sensors.vision.camera_frames import (
                camera_sensors,
                draw_frames,
            )
            from sensetwin.sensors.vision.stage_reload import (
                refresh_stage_views,
                stage_renderer,
            )

            renderer=stage_renderer(self,cfg.sensors.views)
            if renderer is None:
                raise ValueError(
                    'the approved terry towel requires the ovrtx renderer')
            self.soft_visual=DailyTowelVisual(
                self,renderer,self.soft.rest,self.soft.triangles)
            refresh_stage_views(self)
            sensors=camera_sensors(self,cfg.sensors.views)
            draw_frames(self,sensors,{name:('rgb',) for name in sensors})
            # Cloth textures and scene assets stream after the first RTX step.
            # Wait for usable frames before the recorder can observe the scene.
            stable=0
            for warmup in range(48):
                frames=draw_frames(self,sensors,{name:('rgb',) for name in sensors})
                ready=all(
                    np.asarray(frame["rgb"]).std() > 5
                    for frame in frames.values()
                )
                stable=stable+1 if ready else 0
                if warmup>=11 and stable>=4:break
            else:raise RuntimeError('Towel cameras did not finish loading visible geometry')
            self.soft_visual.bind()
    def _allocate_task_state(self):
        super()._allocate_task_state()
        self.release_tool=finger_tool_point(self.scene['robot'])
        self.edges=mesh_edges(self.soft.triangles)
        self.rest_lengths=np.linalg.norm(self.soft.rest[self.edges[:,0]]-self.soft.rest[self.edges[:,1]],axis=1)
        from sensetwin.content.daily_towel_geometry import correspondence
        self.fold_correspondences=[correspondence(stage,self.cfg.cloth_grid_size) for stage in (1,2)]
        inverse=self.fold_correspondences[1][1]
        self.stack_groups=np.array([np.flatnonzero(inverse==i) for i,c in enumerate(np.bincount(inverse)) if c==4])
        self.first_lift=self.second_lift=self.cloth_invalid=False
        self.fold_seen=[False]
        self.cloth_values={}
        self._grasp_close_ticks=0
    def _park_poses(self):
        return torch.tensor([self.cfg.scene.support.init_state.pos],device=self.device)
    def _resample_task(self,env_ids):
        self.soft.reset()
        self.first_lift=self.second_lift=self.cloth_invalid=False
        self.fold_seen=[False]
        self.cloth_values={}
        self._grasp_close_ticks=0
        self._hold_torch.zero_();self._first_success_torch.fill_(-1);self._step_count_torch.zero_()
        self._reference_pos_torch[:]=torch.tensor((.50,.09,.03),device=self.device)
    def step(self,action):
        from sensetwin.envs.daily_manipulation.capture import prepare_step
        prepare_step(self)
        robot=self.scene['robot'].data
        from sensetwin.envs.daily_manipulation.cloth_physics import finger_tip
        from scipy.spatial.transform import Rotation
        hand=robot.body_link_pose_w.torch[0,self.ee_body_id].detach().cpu().numpy()
        point=finger_tip(self.release_tool.position(robot.body_link_pose_w.torch)[0].detach().cpu().numpy(),
                         Rotation.from_quat(hand[3:]).as_matrix(),self.cfg.cloth_grip_offset)
        width=float(robot.joint_pos.torch[0,self.finger_joint_ids].max())
        # Establish no-slip anchors only after the physical jaws finish closing.
        # Capturing while they still travel makes the attachment oppose closure.
        from sensetwin.envs.daily_manipulation.cloth_physics import grasp_ready
        requested=self.cfg.gripper_closed_q+(float(action[0,-1])+1.)*.5*(self.cfg.gripper_open_q-self.cfg.gripper_closed_q)
        ready=grasp_ready(requested,robot.joint_pos.torch[0,self.finger_joint_ids].detach().cpu().numpy(),
                         robot.joint_vel.torch[0,self.finger_joint_ids].detach().cpu().numpy())
        self._grasp_close_ticks=self._grasp_close_ticks+1 if ready else 0
        self.soft.update_grasp(hand,point,width,allow_capture=self._grasp_close_ticks>=6)
        return super().step(action)
    def _reset_idx(self,env_ids=None,*,env_mask=None):
        from sensetwin.envs.daily_manipulation.capture import terminal
        terminal(self)
        return super()._reset_idx(env_ids,env_mask=env_mask)
    def update_particle_visual(self):
        if self.soft_visual is not None:
            self.soft_visual.update(self.soft.state().particle_q.numpy())
    def restore_recorded_observations(self,recording,row):
        from sensetwin.learning.recording.schema import observation_path
        values=recording.channel(observation_path('privileged.scene_state'))[row,0]
        count=self.soft.count
        if len(values)!=OFFSET+6*count:
            raise ValueError('Recorded cloth particle count does not match the replay mesh')
        for array,start in ((self.soft.state().particle_q,OFFSET),(self.soft.state().particle_qd,OFFSET+3*count)):
            array.assign(np.asarray(values[start:start+3*count],np.float32).reshape(count,3))
        self.update_particle_visual()
    def close(self):
        from sensetwin.envs.daily_manipulation.capture import save_terminal
        save_terminal(self)
        if self.soft_visual is not None:self.soft_visual.close()
        super().close()
