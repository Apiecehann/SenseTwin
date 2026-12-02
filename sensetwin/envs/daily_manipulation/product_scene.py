"""Bind approved products after configuration overrides are resolved (tasks §52)."""
import math
import numpy as np
from sensetwin.sim.backends import RigidObjectCfg, RigidBodyPropertiesCfg, UsdFileCfg, MassPropertiesCfg
from sensetwin.content.daily_product_assets import build_product, mug_geometry, peg_geometry


def product(name, kind, variant, position, fixed, mass_multiplier):
    return RigidObjectCfg(prim_path='{ENV_REGEX_NS}/'+name,
        spawn=UsdFileCfg(usd_path=build_product(kind, variant, mass_multiplier),
                        rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=fixed)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(position)))


def mug_target(cfg):
    info = mug_geometry(cfg.mug_variant)
    a, b = peg_geometry()[cfg.peg_id]
    outward = b-a; outward[2] = 0.; outward /= np.linalg.norm(outward)
    yaw = math.atan2(outward[1], outward[0])-math.pi/2
    yaw = (yaw+math.pi/2) % math.pi-math.pi/2
    if outward[0] < -.5:
        # Present the handle from the front of the near-side rod. The opposite
        # orientation twists the low approach into Panda's seventh-joint limit.
        yaw = math.pi/2
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    # Tilt the body below its handle; the palm then clears the next tier's rods.
    # The front middle approach needs less tilt to stay within wrist joint 6.
    angle=math.radians(-45. if cfg.peg_id==2 else -60.)
    ca,sa=math.cos(angle),math.sin(angle)
    rotation=rotation@np.array([[ca,0,sa],[0,1,0],[-sa,0,ca]])
    origin = np.array(cfg.scene.support.init_state.pos)
    centre = origin + a + .7*(b-a) - rotation@info['aperture']
    return centre, rotation, outward, origin+a, origin+b


def bind_charger_socket(cfg):
    from sensetwin.envs.daily_manipulation.charger_geometry import yaw_quaternion
    xy = tuple(cfg.support_xy) if cfg.support_xy else (.42, .14)
    cfg.scene.support.init_state.pos = (*xy, 0.)
    cfg.scene.support.init_state.rot = yaw_quaternion(cfg.support_yaw)
    cfg.goal_position = (*xy, .0595)


def bind_products(cfg):
    if not cfg.approved_products:
        if getattr(cfg, 'interaction', None) == 'charger' and (cfg.support_xy or cfg.support_yaw):
            bind_charger_socket(cfg)
        return
    from sensetwin.sim.backends import ObservationTermCfg
    from sensetwin.envs.daily_manipulation.product_metrics import collection_state, pick_collection_state
    cfg.observations.privileged.scene_state = ObservationTermCfg(
        func=pick_collection_state if cfg.interaction=='pick_place' else collection_state)
    xy = tuple(cfg.initial_xy) if cfg.initial_xy else (.43, -.17)
    if cfg.interaction == 'mug':
        if not 0 <= cfg.peg_id < 6:
            raise ValueError('peg_id must name one of the six physical rods')
        info = mug_geometry(cfg.mug_variant)
        support = tuple(cfg.support_xy) if cfg.support_xy else (.48, .10)
        cfg.scene.specimen = product('AudioSpecimen', 'mug', cfg.mug_variant,
                                     (*xy, info['height']/2+.001), False, cfg.mass_multiplier)
        cfg.scene.support = product('AudioSupport', 'rack', 'wood', (*support, 0.), True, 1.)
        cfg.goal_position = tuple(map(float, mug_target(cfg)[0]))
        # Tall mugs need a higher grip so the palm clears the rim.
        cfg.grasp_z_offset = max(.044, info['height']/2+.010)
        cfg.gripper_closed_q = .027
        cfg.grasp_press = .001
    elif cfg.interaction == 'pick_place':
        support = tuple(cfg.support_xy) if cfg.support_xy else (.48, .15)
        cfg.scene.specimen = product('AudioSpecimen', 'block', 'question', (*xy, .031), False, cfg.mass_multiplier)
        cfg.scene.support = product('AudioSupport', 'plate', cfg.plate_pattern, (*support, 0.), True, 1.)
        floor = .0024 if cfg.plate_pattern.startswith('rings-') else .0032
        cfg.goal_position = (*support, .03+floor)
        cfg.grasp_z_offset = .044
        cfg.gripper_closed_q = .028
        cfg.grasp_press = .001
        if cfg.route_side not in ('left', 'right'):
            raise ValueError('route_side must be left or right')
        barrier = cfg.scene.barrier.init_state.pos
        # The same 180 mm centre offset leaves the whole cube and hand clear at either end.
        sign = -1 if cfg.route_side == 'left' else 1
        cfg.route_position = (barrier[0]+sign*.18, barrier[1], .11)
    else:
        cfg.scene.specimen.init_state.pos = (*xy, .0495)
        cfg.scene.specimen.spawn.mass_props = MassPropertiesCfg(mass=.10*cfg.mass_multiplier)
        bind_charger_socket(cfg)
    cfg.episode.success_hold_s = 2.
    cfg.episode.length_s = max(cfg.episode.length_s, 150. if cfg.interaction=='mug' else 100.)
    cfg.episode_length_s = float(cfg.episode.length_s)
    cfg.sim.physics.num_substeps = cfg.physics_substeps
    cfg.sim.physics.solver_cfg.nconmax = 2048
    cfg.sim.physics.solver_cfg.njmax = 8192
    cfg.contact_materials = {**cfg.contact_materials,
        '*/AudioSpecimen/*': dict(priority=4, mu=.8*cfg.friction_multiplier, condim=6, ke=250000., kd=320.),
        '*/AudioSupport/*': dict(priority=3, mu=.4*cfg.friction_multiplier, condim=3, point_contact=True)}
