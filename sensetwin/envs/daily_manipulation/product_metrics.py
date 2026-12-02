"""Containment in approved handle apertures and plate wells (tasks §52)."""
import torch
from sensetwin.content.daily_product_assets import mug_geometry, peg_geometry

EXTRA_FIELDS = ('actual_peg_id', 'plate_margin', 'table_force', 'peg_0_force', 'peg_1_force',
                'peg_2_force', 'peg_3_force', 'peg_4_force', 'peg_5_force', 'actual_route_side')


def extra_fields(cfg):
    # Preserve the previously collected charger/mug observation layout.
    return EXTRA_FIELDS if cfg.interaction=='pick_place' else EXTRA_FIELDS[:-1]


def extend_measurements(env, pose, rotation, result):
    zero = pose[:, 0]*0
    result.update({name: zero.clone() for name in EXTRA_FIELDS})
    result['actual_peg_id'] = zero-1
    result['table_force'] = env.daily_table.read() if hasattr(env, 'daily_table') else zero
    if env.cfg.interaction == 'pick_place':
        result['actual_route_side'] = getattr(env, 'daily_route_direction', zero)
        goal = pose.new_tensor(env.cfg.goal_position)+env.scene.env_origins
        # The visible relief extends beyond the cube's body; include its envelope.
        corners = pose.new_tensor([[x, y, z] for x in (-.031725, .031725)
                                  for y in (-.031725, .031725) for z in (-.03, .03)])
        world = torch.einsum('nij,kj->nki', rotation, corners)+pose[:, None, :3]
        margin = .0576-(world[:, :, :2]-goal[:, None, :2]).norm(dim=-1).max(dim=1).values
        result['plate_margin'] = margin
        result['geometry_valid'] = (margin > .001)&((pose[:, 2]-goal[:, 2]).abs() < .003)
        return result
    if env.cfg.interaction != 'mug':
        return result
    if not hasattr(env, 'peg_forces'):
        result['handle_threaded'] = zero.bool()
        result['geometry_valid'] = zero.bool()
        return result
    info = mug_geometry(env.cfg.mug_variant)
    curve = pose.new_tensor(info['handle_curve'])[:, [0, 2]]
    poles = pose.new_tensor(peg_geometry())
    support = env.scene['support'].data.root_link_pose_w.torch[:, :3]
    local = torch.einsum('nij,nklj->nkli', rotation.transpose(1, 2),
                        poles[None]+support[:, None, None]-pose[:, None, None, :3])
    direction = local[:, :, 1]-local[:, :, 0]
    denom = direction[:, :, 1]
    fraction = -local[:, :, 0, 1]/torch.where(denom.abs() > 1e-6, denom, torch.ones_like(denom))
    point = local[:, :, 0]+fraction[:, :, None]*direction
    p = point[:, :, [0, 2]]
    # Winding test plus distance to all tube segments; the cup wall closes the aperture.
    a, b = curve, torch.roll(curve, -1, 0)
    x, z = p[..., 0, None], p[..., 1, None]
    cross = ((a[:, 1] > z) != (b[:, 1] > z)) & (
        x < (b[:, 0]-a[:, 0])*(z-a[:, 1])/(b[:, 1]-a[:, 1]+1e-12)+a[:, 0])
    inside = (cross.sum(dim=-1)%2) == 1
    ab = b-a
    t = ((p[..., None, :]-a)*ab).sum(-1)/(ab.square().sum(-1).clamp(min=1e-10))
    nearest = a+t.clamp(0, 1)[..., None]*ab
    clearance = (p[..., None, :]-nearest).norm(dim=-1).min(dim=-1).values-info['tube']
    threaded = inside & (clearance > .0037) & (fraction > .08) & (fraction < .96) & (denom.abs() > .01)
    forces = torch.stack([pair.read() for pair in env.peg_forces], dim=1)
    for i in range(6):
        result[f'peg_{i}_force'] = forces[:, i]
    supported = threaded & (forces > .2)
    best = torch.where(supported, forces, -torch.ones_like(forces)).argmax(dim=1)
    result['actual_peg_id'] = torch.where(supported.any(dim=1), best, -torch.ones_like(best)).float()
    result['support_force'] = (forces*threaded).sum(dim=1)
    lower_body=pose[:,2]-rotation[:,2,:2].norm(dim=1)*float(max(info['profile_r']))-rotation[:,2,2].abs()*info['height']/2
    handle_world=torch.einsum('nij,kj->nki',rotation,pose.new_tensor(info['handle_curve']))+pose[:,None,:3]
    lower_handle=handle_world[:,:,2].min(dim=1).values-info['tube']
    floor_clear = torch.minimum(lower_body,lower_handle) > .006
    result['geometry_valid'] = threaded.any(dim=1) & floor_clear & (result['table_force'] < .05)
    result['handle_threaded'] = threaded.any(dim=1)
    return result


def _collection_state(env, out):
    from sensetwin.robots.kinematics import quat_to_matrix
    from sensetwin.envs.daily_manipulation.rigid_mdp import measurements, FIELDS
    import warp as wp
    values = []
    for name in ('specimen', 'support'):
        data = env.scene[name].data
        pose = data.root_link_pose_w.torch.clone(); pose[:, :3] -= env.scene.env_origins
        values.extend((pose, data.root_com_vel_w.torch))
    v = measurements(env)
    values.append(torch.stack([v[name].float() for name in FIELDS+extra_fields(env.cfg)], dim=1))
    wp.to_torch(out).copy_(torch.cat(values, dim=1))


from sensetwin.sim.backends import generic_io_descriptor_warp, warp_capturable
from sensetwin.envs.daily_manipulation.rigid_mdp import STATE_DIM


@generic_io_descriptor_warp(out_dim=STATE_DIM+len(EXTRA_FIELDS)-1, observation_type='DailyProductState')
@warp_capturable(False)
def collection_state(env,out):
    _collection_state(env,out)


@generic_io_descriptor_warp(out_dim=STATE_DIM+len(EXTRA_FIELDS), observation_type='DailyProductState')
@warp_capturable(False)
def pick_collection_state(env,out):
    _collection_state(env,out)
