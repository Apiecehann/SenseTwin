"""Three task scenes with separate goals and collision geometry (tasks §52)."""
from sensetwin.sim.backends import configclass, RigidObjectCfg, RigidBodyPropertiesCfg, UsdFileCfg, ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg, warp_mdp
from sensetwin.envs.audio_physical.cfg import AudioPhysicalCfg, ObservationsCfg, box
from sensetwin.envs.cfg import TaskMetaCfg, EpisodeCfg
from sensetwin.envs.daily_manipulation.rigid_mdp import state, success, failure


@configclass
class StateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=state)
    enable_corruption: bool = False


@configclass
class ObsCfg(ObservationsCfg):
    privileged: StateCfg = StateCfg()


@configclass
class DoneCfg:
    time_out = TerminationTermCfg(func=warp_mdp().time_out, time_out=True)
    success = TerminationTermCfg(func=success)
    failure = TerminationTermCfg(func=failure)


def asset(name, kind, position, fixed=False):
    from sensetwin.content.daily_manipulation_assets import build_asset
    return RigidObjectCfg(prim_path='{ENV_REGEX_NS}/' + name,
        spawn=UsdFileCfg(usd_path=build_asset(kind), rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=fixed)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=position))


@configclass
class DailyCfg(AudioPhysicalCfg):
    interaction: str = 'charger'
    observations: ObsCfg = ObsCfg()
    terminations: DoneCfg = DoneCfg()
    episode: EpisodeCfg = EpisodeCfg(length_s=60., success_hold_s=1.)
    gripper_closed_q: float = .014
    grasp_press: float = .001
    scenery: str = ''
    workpiece_finish: str = ''
    goal_position: tuple = (.48, .14, .0725)
    route_position: tuple = (.62, -.02, .11)
    route_side: str = 'right'
    success_position_tolerance: float = .004
    success_max_object_speed: float = .01
    charger_start: str = 'upright'
    approved_products: bool = False
    mug_variant: str = 'white'
    plate_pattern: str = 'blue'
    peg_id: int = 0
    initial_xy: tuple = ()
    initial_yaw: float = 0.
    support_xy: tuple = ()
    support_yaw: float = 0.
    grasp_offset_x: float = 0.
    mass_multiplier: float = 1.
    friction_multiplier: float = 1.
    trajectory_amplitude: float = 0.
    trajectory_angle: float = 0.
    trajectory_speed: float = 1.
    background_id: str = '15_Electronics_Lab'
    tabletop_id: str = 'Wood002'
    curtain_id: str = ''
    collection_metadata_dir: str = ''
    physics_substeps: int = 2

    def __post_init__(self):
        super().__post_init__()
        names = {'charger': 'ChargerSocket', 'mug': 'HangMug', 'pick_place': 'ObstaclePickPlace'}
        self.meta = TaskMetaCfg(task_id=f'OSL-{names[self.interaction]}-Warp-v0', version='0.1.0',
            workflow='manager', description={'charger': 'Pick up a two-pin charger and seat both pins in an outlet.',
                'mug': 'Pass a mug handle over a hook and release the mug to hang.',
                'pick_place': 'Carry the selected object around a barrier into its target tray.'}[self.interaction],
            tags=('daily_living', self.interaction), requires=('newton.mjwarp', 'env.warp.manager'))
        if self.interaction == 'charger':
            if self.charger_start not in ('side','upright'):
                raise ValueError('charger_start must be side or upright')
            self.scene.specimen = asset('AudioSpecimen', 'charger', (.43, -.17, .024 if self.charger_start=='side' else .0495))
            self.scene.support = asset('AudioSupport', 'power_strip', (.42, .14, 0), True)
            self.goal_position = (.42, .14, .0595)
            self.success_position_tolerance = .0004
            self.episode.length_s = 75.
        elif self.interaction == 'mug':
            self.scene.specimen = asset('AudioSpecimen', 'mug', (.43, -.17, .035))
            self.scene.support = asset('AudioSupport', 'hook', (.48, .10, 0), True)
            self.goal_position = (.395, .135, .137)
            self.gripper_closed_q = .023
            self.sim.physics.solver_cfg.nconmax = 1600
            self.sim.physics.solver_cfg.njmax = 4800
        else:
            if self.route_side not in ('left', 'right'):
                raise ValueError('route_side must be left or right')
            self.scene.specimen = box('AudioSpecimen', (.04, .04, .04), .08, (.43, -.17, .020), (.78, .34, .12))
            self.scene.support = box('AudioSupport', (.12, .12, .01), 1., (.48, .15, .005), (.14, .42, .29))
            self.scene.support.spawn.rigid_props.kinematic_enabled = True
            self.scene.barrier = box('DailyBarrier', (.16, .025, .16), 2., (.48, -.015, .08), (.3, .34, .38))
            self.scene.barrier.spawn.rigid_props.kinematic_enabled = True
            self.scene.distractor = box('DailyDistractor', (.04, .04, .06), .10, (.52, -.17, .03), (.12, .35, .7))
            self.goal_position = (.48, .15, .03)
            self.gripper_closed_q = .018
            self.success_position_tolerance = .012
        self.contact_materials = {**self.contact_materials,
            '*/AudioSpecimen/*': dict(priority=4, mu=.8, condim=6, ke=250000., kd=320.),
            '*/AudioSupport/*': dict(priority=3, mu=.4, condim=3, point_contact=True)}


@configclass
class ChargerCfg(DailyCfg):
    interaction: str = 'charger'
    charger_success_by_seating: bool = False
    grasp_z_offset: float = .044
    gripper_closed_q: float = .012
    grasp_press: float = .002


@configclass
class MugCfg(DailyCfg):
    interaction: str = 'mug'
    peg_id: int = 2


@configclass
class PickPlaceCfg(DailyCfg):
    interaction: str = 'pick_place'
    physics_substeps: int = 4
