"""Observed completion: goal geometry, contact, history and release (tasks §52)."""
import math
import torch
import warp as wp
from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable
from sensetwin.robots.kinematics import quat_to_matrix
from sensetwin.envs.workbench_common import finish_when_held
from sensetwin.content.charger_assets import PIN_SIZE, PIN_X, PIN_CENTRE_Z, PIN_CORNER_RADIUS, SLOT_SIZE

FIELDS = ('position_error', 'upright', 'yaw_cosine', 'speed', 'angular_speed', 'support_force',
          'jaw_force', 'palm_force', 'open_ratio', 'tool_clearance', 'lifted', 'entry_seen',
          'route_seen', 'barrier_force', 'distractor_displacement', 'invalid', 'geometry_valid')
STATE_DIM = 26 + len(FIELDS)


def charger_pins_fit(rotation, displacement, margin=0., *, corner_radius=0.):
    """Whether both complete prong envelopes fit the physical slots in XY."""
    half=rotation.new_tensor(PIN_SIZE)/2
    # A rounded box projects as its inner box plus the corner radius.
    extent = (rotation.abs() * (half - corner_radius)).sum(dim=2) + corner_radius
    valid=torch.ones(rotation.shape[0],device=rotation.device,dtype=torch.bool)
    for x in PIN_X:
        pin=rotation.new_tensor((x,0.,PIN_CENTRE_Z))
        offset=displacement+torch.einsum('nij,j->ni',rotation,pin)-pin
        valid &= (offset[:,0].abs()+extent[:,0]<SLOT_SIZE[0]/2-margin)
        valid &= (offset[:,1].abs()+extent[:,1]<SLOT_SIZE[1]/2-margin)
    return valid


def detour_side(cfg, position, rotation):
    """Observed low crossing beside either wall end: -1 left, +1 right, 0 neither."""
    centre = position.new_tensor(cfg.scene.barrier.init_state.pos)
    size = position.new_tensor(cfg.scene.barrier.spawn.size)
    half = position.new_tensor((.031725, .031725, .03) if cfg.approved_products else (.02, .02, .02))
    extent = (rotation.abs()*half[None, None, :]).sum(dim=2)
    crossing = ((position[:, 1]-centre[1]).abs() < size[1]/2+.005) & (position[:, 2] < .14)
    left = position[:, 0]+extent[:, 0] < centre[0]-size[0]/2-.005
    right = position[:, 0]-extent[:, 0] > centre[0]+size[0]/2+.005
    return crossing.float()*(right.float()-left.float())


def measurements(env):
    obj = env.scene['specimen'].data
    pose = obj.root_link_pose_w.torch
    rotation = quat_to_matrix(pose[:, 3:])
    velocity = obj.root_com_vel_w.torch
    robot = env.scene['robot'].data
    goal = torch.tensor(env.cfg.goal_position, device=env.device) + env.scene.env_origins
    width = robot.joint_pos.torch[:, env.finger_joint_ids].min(1).values
    zero = torch.zeros(env.num_envs, device=env.device)
    result = dict(position_error=(pose[:, :3] - goal).norm(dim=1), upright=rotation[:, 2, 2],
        yaw_cosine=rotation[:, 0, 0], speed=velocity[:, :3].norm(dim=1),
        angular_speed=velocity[:, 3:].norm(dim=1),
        support_force=env.daily_support.read() if hasattr(env, 'daily_support') else zero,
        jaw_force=env.jaw_forces().max(1).values, palm_force=env.hand_forces().max(1).values,
        open_ratio=(width-env.cfg.gripper_closed_q)/(env.cfg.gripper_open_q-env.cfg.gripper_closed_q),
        tool_clearance=(env.release_tool.position(robot.body_link_pose_w.torch)-pose[:, :3]).norm(dim=1),
        lifted=getattr(env, 'daily_lifted', zero), entry_seen=getattr(env, 'daily_entry', zero),
        route_seen=getattr(env, 'daily_route', zero), invalid=getattr(env, 'daily_invalid', zero),
        barrier_force=env.daily_barrier.read() if hasattr(env, 'daily_barrier') else zero,
        distractor_displacement=zero, geometry_valid=zero+1)
    if env.cfg.interaction == 'charger':
        from sensetwin.envs.daily_manipulation.charger_geometry import socket_frame
        support = env.scene['support'].data.root_link_pose_w.torch
        rotation, displacement = socket_frame(support, rotation, pose[:, :3] - goal)
        result['yaw_cosine'] = rotation[:, 0, 0]
        entry_geometry = charger_pins_fit(rotation, displacement)
        result['entry_geometry_valid'] = entry_geometry
        result['geometry_valid'] = (
            charger_pins_fit(rotation, displacement, corner_radius=PIN_CORNER_RADIUS)
            if getattr(env.cfg, 'charger_success_by_seating', False) else entry_geometry
        )
    elif env.cfg.interaction == 'mug' and not env.cfg.approved_products:
        # Test the physical hook axis through the handle opening in mug coordinates.
        hook=pose[:,:3].clone()
        hook[:,0]=env.scene.env_origins[:,0]+.48
        hook[:,2]=env.scene.env_origins[:,2]+.16
        local=torch.einsum('nij,nj->ni',rotation.transpose(1,2),hook-pose[:,:3])
        valid=(local[:,0]>.027)&(local[:,0]<.102)&(local[:,2]>-.012)&(local[:,2]<.032)&(local[:,1].abs()<.012)
        p=pose[:,:3]-env.scene.env_origins
        valid &= (p[:,2]>.07)&(p[:,1]>.105)&(p[:,1]<.19)
        result['geometry_valid']=valid
    if env.cfg.interaction == 'pick_place':
        distractor = env.scene['distractor'].data.root_link_pose_w.torch[:, :3]-env.scene.env_origins
        result['distractor_displacement'] = (distractor-torch.tensor((.52,-.17,.03),device=env.device)).norm(dim=1)
    if env.cfg.approved_products:
        from sensetwin.envs.daily_manipulation.product_metrics import extend_measurements
        result = extend_measurements(env, pose, rotation, result)
    return result


def conditions(cfg, v):
    result = dict(goal=v['position_error'] < cfg.success_position_tolerance,
        upright=v['upright'] > math.cos(math.radians(5)),
        supported=v['support_force'] > .2,
        settled=(v['speed'] < cfg.success_max_object_speed) & (v['angular_speed'] < .12),
        released=(v['open_ratio'] > .9) & (v['jaw_force'] < .2) & (v['palm_force'] < .2),
        withdrawn=v['tool_clearance'] > .13,
        lifted=v['lifted'] > .5, valid=v['invalid'] < .5, geometry=v['geometry_valid']>.5)
    if cfg.interaction in ('charger', 'mug'):
        if cfg.interaction == 'mug' or not getattr(cfg, 'charger_success_by_seating', False):
            result['entered'] = v['entry_seen'] > .5
        result['yaw'] = v['yaw_cosine'] > math.cos(math.radians(4))
        if cfg.interaction == 'mug':
            # A freely hanging mug tilts until its mass lies under the hook.
            # Its handle/hook containment and pair force define hanging.
            for name in ('goal','upright','yaw'):
                del result[name]
    else:
        result['route'] = v['route_seen'] > .5
        result['distractor_untouched'] = v['distractor_displacement'] < .003
    return result


@warp_capturable(False)
def success(env, out):
    if not hasattr(env, 'daily_lifted'):
        wp.to_torch(out).fill_(False)
        return
    p = env.scene['specimen'].data.root_link_pose_w.torch[:, :3] - env.scene.env_origins
    v = measurements(env)
    env.daily_lifted |= p[:, 2] > env.cfg.scene.specimen.init_state.pos[2] + .045
    if env.cfg.interaction == 'charger':
        env.daily_entry |= v['entry_geometry_valid'] & (p[:, 2] > .105) & (v['upright'] > .995) & (v['yaw_cosine'] > .995)
    elif env.cfg.interaction == 'mug':
        if env.cfg.approved_products:
            env.daily_entry |= v['handle_threaded']
        else:
            env.daily_entry |= (p[:, 1] > .12) & (p[:, 2] > .200) & (abs(p[:, 0]-env.cfg.goal_position[0]) < .01)
    else:
        orientation = quat_to_matrix(env.scene['specimen'].data.root_link_pose_w.torch[:, 3:])
        observed = detour_side(env.cfg, p, orientation)
        first = (observed != 0) & ~env.daily_route
        env.daily_route_direction[first] = observed[first]
        env.daily_route |= observed != 0
        env.daily_invalid |= (v['barrier_force'] > .3) | (v['distractor_displacement'] > .003)
    values = torch.stack([v[name].float() for name in FIELDS], dim=1)
    env.daily_invalid |= ~torch.isfinite(values).all(dim=1) | (p[:, 2] < -.002)
    v.update(lifted=env.daily_lifted, entry_seen=env.daily_entry, route_seen=env.daily_route, invalid=env.daily_invalid)
    good = torch.stack(list(conditions(env.cfg, v).values()), dim=1).all(dim=1)
    finish_when_held(env, out, good)


@warp_capturable(False)
def failure(env, out):
    wp.to_torch(out).reshape(-1).copy_(getattr(env, 'daily_invalid', torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)))


@generic_io_descriptor_warp(out_dim=STATE_DIM, observation_type='DailyManipulationState')
@warp_capturable(False)
def state(env, out):
    values = []
    for name in ('specimen', 'support'):
        data = env.scene[name].data
        pose = data.root_link_pose_w.torch.clone()
        pose[:, :3] -= env.scene.env_origins
        values.extend((pose, data.root_com_vel_w.torch))
    v = measurements(env)
    values.append(torch.stack([v[name].float() for name in FIELDS], dim=1))
    wp.to_torch(out).copy_(torch.cat(values, dim=1))
