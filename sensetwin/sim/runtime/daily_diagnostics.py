"""Executed path references and measured velocities for daily collections (§52)."""
import numpy as np
from sensetwin.learning.recording.schema import ChannelSpec, ROLE_DIAGNOSTIC, SCOPE_ENVIRONMENT

PHASES=tuple(['approach','descend','close','lift','move','transport','place','release','retreat',
              'pickup','lift_upright','align_above','insert','withdraw','release_withdraw']
             +[f'waypoint_{i}' for i in range(5)]
             +[f'hang_waypoint_{i}' for i in range(4)]
             +['hang_load_rod','hang_release','hang_withdraw','hang_grip_settle']
             +[f'{i}_{p}' for i in range(1,6) for p in
               ('orient','approach','descend','close','fold','release','retreat','settle')])


def channels(reading):
    env=reading.env
    if not getattr(getattr(env,'cfg',None),'approved_products',False):
        return ()
    definitions={
        'path': tuple(f'{kind}_{axis}' for kind in ('nominal','perturbation','executed','rotation_vector') for axis in 'xyz')+('progress','valid'),
        'tool_target': ('x','y','z')+tuple(f'R{i}{j}' for i in range(3) for j in range(3))+('valid',),
        'joint_velocity':tuple(f'joint_{i}' for i in range(len(env.arm_joint_ids)+len(env.finger_joint_ids))),
        'phase':('code',), 'contact_count':('rigid_contacts_after_action',),
    }
    if hasattr(env,'soft'):
        definitions['cloth_hand_wrench']=('fx','fy','fz','tx','ty','tz')
        definitions['cloth_grasp']=('active_particles','max_anchor_error_m')
    for view in env.cfg.sensors.views:
        definitions[f'camera/{view}/timing']=('acquired','available','decision','valid')
        definitions[f'camera/{view}/pose']=('x','y','z','qx','qy','qz','qw')
    return tuple(ChannelSpec(path='diagnostics/daily/'+name,name='daily.'+name,
        role=ROLE_DIAGNOSTIC,width=len(fields),names=fields,scope=SCOPE_ENVIRONMENT)
        for name,fields in definitions.items())


def read(reading):
    env=reading.env
    if not getattr(getattr(env,'cfg',None),'approved_products',False):
        return {}
    n=env.num_envs
    def host(x):return x.detach().cpu().numpy()
    path=np.zeros((n,14));tool=np.zeros((n,13))
    if getattr(env,'daily_path_valid',False):
        path[:,:13]=host(env.daily_path_trace);path[:,-1]=1.
    if getattr(env,'daily_tool_target_valid',False):
        tool[:,:3]=host(env.daily_tool_target)
        tool[:,3:12]=host(env.daily_tool_rotation).reshape(n,9);tool[:,-1]=1.
    phase=getattr(reading.controller,'last_phase','')
    if phase not in PHASES:
        raise ValueError(f'Undeclared daily controller phase: {phase!r}')
    contacts=env.sim.physics_manager.get_contacts()
    count=int(contacts.rigid_contact_count.numpy()[0])
    solver=env.cfg.sim.physics.solver_cfg
    solver=getattr(solver,'rigid_solver_cfg',solver)
    limit=min(contacts.rigid_contact_max,int(solver.nconmax))
    if count>=limit:
        raise RuntimeError('Contact buffer reached capacity; this episode cannot be accepted')
    values=dict(path=path,tool_target=tool,joint_velocity=host(env.daily_joint_velocity),
                phase=np.full((n,1),PHASES.index(phase)),contact_count=np.full((n,1),count))
    if hasattr(env,'soft'):
        values['cloth_hand_wrench']=env.soft.wrench.numpy()[env.soft.clip_body][None].copy()
        values['cloth_grasp']=np.array([[np.count_nonzero(env.soft.active.numpy()),env.soft.grip_error()]])
    for view in env.cfg.sensors.views:
        timing,pose=env.daily_camera_meta[view]
        values[f'camera/{view}/timing']=timing
        values[f'camera/{view}/pose']=pose
    return {'diagnostics/daily/'+key:value for key,value in values.items()}
